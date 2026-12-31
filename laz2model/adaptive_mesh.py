"""Point-driven adaptive surface reconstruction for classified LAS/LAZ data.

Unlike raster meshing, this module keeps selected *observed points* as vertices,
uses a median-split spatial tree to refine locally complex regions, and triangulates
those vertices with a 2-D Delaunay triangulation. Geometry is checked before any
size-based subdivision; point-support tests leave material no-data gaps open while
allowing small interpolation-scale holes to fill.

This produces 2.5-D surface layers (z=f(x,y)), which are appropriate for terrain,
road, water and roof envelopes. It is not a watertight volumetric reconstruction of
vertical facades or multiple surfaces at the same XY coordinate.
"""
from __future__ import annotations

from dataclasses import dataclass
import math
from typing import Optional

import numpy as np
from scipy.spatial import ConvexHull, Delaunay, QhullError, cKDTree
from scipy.sparse import coo_matrix
from scipy.sparse.csgraph import connected_components

from .geometry import Mesh

try:  # Numba is an optional accelerator; the NumPy implementation remains supported.
    from numba import njit as _njit
    _NUMBA_AVAILABLE = True
except Exception:  # pragma: no cover - exercised on installations without Numba
    _njit = None
    _NUMBA_AVAILABLE = False


if _NUMBA_AVAILABLE:
    @_njit(cache=True, nogil=True)
    def _fit_plane_kernel(xx, yy, zz):
        n = len(xx)
        residual = np.empty(n, dtype=np.float64)
        if n == 0:
            return residual, 0.0, np.zeros(3, dtype=np.float64), False
        sum_x = 0.0
        sum_y = 0.0
        sum_z = 0.0
        min_x = max_x = xx[0]
        min_y = max_y = yy[0]
        for i in range(n):
            xi, yi, zi = xx[i], yy[i], zz[i]
            sum_x += xi
            sum_y += yi
            sum_z += zi
            if xi < min_x: min_x = xi
            if xi > max_x: max_x = xi
            if yi < min_y: min_y = yi
            if yi > max_y: max_y = yi
        xc, yc, zc = sum_x / n, sum_y / n, sum_z / n
        scale = max(max_x - min_x, max_y - min_y, 1e-9)
        uu = uv = vv = uz = vz = 0.0
        for i in range(n):
            u = (xx[i] - xc) / scale
            v = (yy[i] - yc) / scale
            dz = zz[i] - zc
            uu += u * u
            uv += u * v
            vv += v * v
            uz += u * dz
            vz += v * dz
        det = uu * vv - uv * uv
        if det <= max(uu * vv, 1.0) * 1e-13:
            return residual, 0.0, np.array([xc, yc, scale]), True
        slope_u = (vv * uz - uv * vz) / det
        slope_v = (uu * vz - uv * uz) / det
        max_residual = 0.0
        for i in range(n):
            u = (xx[i] - xc) / scale
            v = (yy[i] - yc) / scale
            err = abs(zz[i] - (slope_u * u + slope_v * v + zc))
            residual[i] = err
            if err > max_residual:
                max_residual = err
        return residual, max_residual, np.array([xc, yc, scale]), False

    @_njit(cache=True, nogil=True)
    def _color_plane_kernel(xx, yy, cc):
        n = len(xx)
        if n < 6:
            if n == 0:
                return 0.0, False
            max_range = 0.0
            for ch in range(cc.shape[1]):
                mn = cc[0, ch]
                mx = cc[0, ch]
                for i in range(1, n):
                    if cc[i, ch] < mn: mn = cc[i, ch]
                    if cc[i, ch] > mx: mx = cc[i, ch]
                if mx - mn > max_range: max_range = mx - mn
            return max_range, False
        sum_x = sum_y = 0.0
        sum_c = np.zeros(3, dtype=np.float64)
        min_x = max_x = xx[0]
        min_y = max_y = yy[0]
        for i in range(n):
            xi, yi = xx[i], yy[i]
            sum_x += xi
            sum_y += yi
            if xi < min_x: min_x = xi
            if xi > max_x: max_x = xi
            if yi < min_y: min_y = yi
            if yi > max_y: max_y = yi
            for ch in range(3): sum_c[ch] += cc[i, ch]
        xc, yc = sum_x / n, sum_y / n
        scale = max(max_x - min_x, max_y - min_y, 1e-9)
        for ch in range(3): sum_c[ch] /= n
        uu = uv = vv = 0.0
        uz = np.zeros(3, dtype=np.float64)
        vz = np.zeros(3, dtype=np.float64)
        for i in range(n):
            u = (xx[i] - xc) / scale
            v = (yy[i] - yc) / scale
            uu += u * u
            uv += u * v
            vv += v * v
            for ch in range(3):
                dc = cc[i, ch] - sum_c[ch]
                uz[ch] += u * dc
                vz[ch] += v * dc
        det = uu * vv - uv * uv
        if det <= max(uu * vv, 1.0) * 1e-13:
            return 0.0, True
        slope_u = (vv * uz - uv * vz) / det
        slope_v = (uu * vz - uv * uz) / det
        errors = np.empty(n, dtype=np.float64)
        for i in range(n):
            u = (xx[i] - xc) / scale
            v = (yy[i] - yc) / scale
            err = 0.0
            for ch in range(3):
                predicted = sum_c[ch] + u * slope_u[ch] + v * slope_v[ch]
                channel_error = abs(cc[i, ch] - predicted)
                if channel_error > err: err = channel_error
            errors[i] = err
        errors.sort()
        kth = min(n - 1, max(0, int(math.ceil(0.95 * n)) - 1))
        return float(errors[kth]), False


@dataclass
class _Triangulated:
    mesh: Mesh
    triangulation: Optional[Delaunay]
    kept_simplices: Optional[np.ndarray]
    sampled_points: np.ndarray
    sampled_colors: np.ndarray
    selected_point_count: int
    prefilter_faces: int
    filter_reason_counts: dict[str, int]


class _VertexBudgetExceeded(RuntimeError):
    """Internal signal that an adaptive leaf policy exceeded the vertex budget."""


def _empty_mesh() -> Mesh:
    return Mesh(np.empty((0, 3), dtype=np.float64),
                np.empty((0, 3), dtype=np.uint8),
                np.empty((0, 3), dtype=np.uint32))


def _fit_plane_residual_numpy(xx: np.ndarray, yy: np.ndarray,
                              zz: np.ndarray) -> tuple[np.ndarray, float, np.ndarray]:
    """Return absolute plane residuals using a centered, explicit 2×2 solve.

    This is in a very hot path: a terrain with moderately high curvature can create
    thousands of nodes. ``lstsq`` on a 3×3 normal-equation matrix per node and a
    second extraction of ``x[idx]``/``y[idx]``/``z[idx]`` added substantial overhead.
    Centering z also improves conditioning for projected coordinates/altitudes.
    ``lstsq`` remains as a rare fallback for near-collinear nodes.
    """
    xx = np.asarray(xx, dtype=np.float64)
    yy = np.asarray(yy, dtype=np.float64)
    zz = np.asarray(zz, dtype=np.float64)
    xc, yc = float(np.mean(xx)), float(np.mean(yy))
    scale = max(float(np.ptp(xx)), float(np.ptp(yy)), 1e-9)
    u = (xx - xc) / scale
    v = (yy - yc) / scale
    zc = float(np.mean(zz))
    dz = zz - zc
    uu, uv, vv = float(np.dot(u, u)), float(np.dot(u, v)), float(np.dot(v, v))
    uz, vz = float(np.dot(u, dz)), float(np.dot(v, dz))
    det = uu * vv - uv * uv
    if det > max(uu * vv, 1.0) * 1e-13:
        slope_u = (vv * uz - uv * vz) / det
        slope_v = (uu * vz - uv * uz) / det
    else:
        # Near-collinear patches have an ill-conditioned 2-D fit. This fallback is
        # rare and deliberately retains the robust SVD-based solution.
        gram = np.array([[uu, uv], [uv, vv]], dtype=np.float64)
        rhs = np.array([uz, vz], dtype=np.float64)
        coeff, *_ = np.linalg.lstsq(gram, rhs, rcond=1e-12)
        slope_u, slope_v = float(coeff[0]), float(coeff[1])
    predicted = slope_u * u + slope_v * v + zc
    residual = np.abs(zz - predicted)
    return residual, float(residual.max(initial=0.0)), np.array([xc, yc, scale], dtype=np.float64)


def _fit_plane_residual_values(xx: np.ndarray, yy: np.ndarray,
                               zz: np.ndarray) -> tuple[np.ndarray, float, np.ndarray]:
    """Use the compiled hot-path kernel when installed, otherwise NumPy."""
    global _NUMBA_AVAILABLE
    xx = np.ascontiguousarray(xx, dtype=np.float64)
    yy = np.ascontiguousarray(yy, dtype=np.float64)
    zz = np.ascontiguousarray(zz, dtype=np.float64)
    if _NUMBA_AVAILABLE:
        try:
            residual, max_error, params, ill_conditioned = _fit_plane_kernel(xx, yy, zz)
            if not ill_conditioned:
                return residual, float(max_error), params
        except Exception:  # compiler/cache/platform issue: preserve functionality
            _NUMBA_AVAILABLE = False
    return _fit_plane_residual_numpy(xx, yy, zz)


def _fit_plane_residual(x: np.ndarray, y: np.ndarray, z: np.ndarray,
                        idx: np.ndarray) -> tuple[np.ndarray, float, np.ndarray]:
    """Compatibility wrapper for callers that hold source arrays plus indices."""
    return _fit_plane_residual_values(x[idx], y[idx], z[idx])


def _color_plane_residual_numpy(xx: np.ndarray, yy: np.ndarray,
                                cc: np.ndarray) -> float:
    """Return the P95 RGB/intensity residual after fitting a smooth color plane.

    A plain P95-P05 color range mistakes a continuous lighting or color gradient for
    detail and subdivides the whole surface. Residual-from-plane instead targets sharp
    boundaries and texture that a vertex-color interpolation would visibly smear.
    """
    if len(cc) < 6:
        c = np.asarray(cc, dtype=np.float64)
        return float(np.max(np.ptp(c, axis=0))) if len(c) else 0.0
    xx = np.asarray(xx, dtype=np.float64)
    yy = np.asarray(yy, dtype=np.float64)
    cc = np.asarray(cc, dtype=np.float64)
    xc, yc = float(np.mean(xx)), float(np.mean(yy))
    scale = max(float(np.ptp(xx)), float(np.ptp(yy)), 1e-9)
    u, v = (xx - xc) / scale, (yy - yc) / scale
    cc_mean = np.mean(cc, axis=0)
    centered = cc - cc_mean
    uu, uv, vv = float(np.dot(u, u)), float(np.dot(u, v)), float(np.dot(v, v))
    uz, vz = u @ centered, v @ centered
    det = uu * vv - uv * uv
    if det > max(uu * vv, 1.0) * 1e-13:
        slope_u = (vv * uz - uv * vz) / det
        slope_v = (uu * vz - uv * uz) / det
    else:
        gram = np.array([[uu, uv], [uv, vv]], dtype=np.float64)
        rhs = np.vstack((uz, vz))
        coeff, *_ = np.linalg.lstsq(gram, rhs, rcond=1e-12)
        slope_u, slope_v = coeff[0], coeff[1]
    predicted = u[:, None] * slope_u + v[:, None] * slope_v + cc_mean
    per_point = np.max(np.abs(cc - predicted), axis=1)
    # np.percentile dispatches through several general-purpose array routines. The
    # nearest-rank P95 is sufficient for a split trigger and needs only one partition.
    kth = min(len(per_point) - 1, max(0, int(math.ceil(0.95 * len(per_point))) - 1))
    return float(np.partition(per_point, kth)[kth])


def _color_plane_residual_values(xx: np.ndarray, yy: np.ndarray,
                                 cc: np.ndarray) -> float:
    """Compiled RGB fit, with the NumPy SVD fallback for near-collinear patches."""
    global _NUMBA_AVAILABLE
    xx = np.ascontiguousarray(xx, dtype=np.float64)
    yy = np.ascontiguousarray(yy, dtype=np.float64)
    cc = np.ascontiguousarray(cc, dtype=np.float64)
    if _NUMBA_AVAILABLE:
        try:
            error, ill_conditioned = _color_plane_kernel(xx, yy, cc)
            if not ill_conditioned:
                return float(error)
        except Exception:  # compiler/cache/platform issue: preserve functionality
            _NUMBA_AVAILABLE = False
    return _color_plane_residual_numpy(xx, yy, cc)


def _tree_query(tree: cKDTree, points: np.ndarray, k: int = 1):
    """Query spatial trees without starting a thread pool for tiny batches.

    SciPy's ``workers=-1`` has measurable thread-start/teardown costs. Adaptive
    recursion issues hundreds of 25–50 point queries; parallelizing those batches
    made threading overhead dominate the actual KD-tree search. Large batched queries
    still use all available workers.
    """
    n_query = len(points)
    workers = -1 if n_query >= 50_000 else 1
    return tree.query(points, k=k, workers=workers)


def performance_backend() -> str:
    """Return the active numeric kernel backend for reports and diagnostics."""
    return "numba_jit" if _NUMBA_AVAILABLE else "numpy_fallback"


def _estimate_node_spacing(xy: np.ndarray, source_tree: cKDTree,
                           max_samples: int = 1024) -> float:
    """Estimate local XY sample spacing, ignoring coincident LiDAR returns."""
    if len(xy) < 2 or source_tree.n < 2:
        return float('inf')
    take = min(len(xy), max_samples)
    positions = np.linspace(0, len(xy) - 1, take, dtype=np.int64)
    sample = np.asarray(xy[positions], dtype=np.float64)
    k = min(8, int(source_tree.n))
    distances, _ = _tree_query(source_tree, sample, k=k)
    if distances.ndim == 1:
        distances = distances[:, None]
    positive = distances > 1e-9
    has_positive = positive.any(axis=1)
    first_positive = np.argmax(positive, axis=1)
    rows = np.arange(len(sample))
    nearest = distances[rows, first_positive]
    nearest = nearest[has_positive & np.isfinite(nearest) & (nearest > 1e-9)]
    return float(np.median(nearest)) if len(nearest) else float('inf')


def _support_gap_needs_split(xy: np.ndarray, source_tree: cKDTree,
                             min_extent_factor: float,
                             probe_count: int = 5,
                             hole_spacing_factor: float = 3.25) -> tuple[bool, float, float]:
    """Detect material internal no-data regions before collapsing a smooth node.

    A multi-scale probe lattice is used only as a *diagnostic*, never as a mesh grid.
    Nodes with full support pass immediately; nodes with an unsupported interior probe
    are subdivided so their boundaries can be represented. Gaps smaller than roughly
    three sample spacings may be filled; larger holes are left open by triangulation.
    """
    if len(xy) < 12:
        return False, 0.0, float('inf')
    sx = float(np.ptp(xy[:, 0]))
    sy = float(np.ptp(xy[:, 1]))
    extent = max(sx, sy)
    if sx <= 1e-12 or sy <= 1e-12:
        return False, 0.0, float('inf')
    spacing = _estimate_node_spacing(xy, source_tree)
    if not np.isfinite(spacing) or spacing <= 1e-9 or extent <= min_extent_factor * spacing:
        return False, 0.0, spacing
    probe_count = max(3, int(probe_count))
    fractions = np.linspace(0.20, 0.80, probe_count, dtype=np.float64)
    px = float(np.min(xy[:, 0])) + fractions * sx
    py = float(np.min(xy[:, 1])) + fractions * sy
    gx, gy = np.meshgrid(px, py)
    probes = np.column_stack((gx.ravel(), gy.ravel()))
    nearest, _ = _tree_query(source_tree, probes, k=1)
    max_probe_distance = float(np.max(nearest, initial=0.0))
    return bool(max_probe_distance > hole_spacing_factor * spacing), max_probe_distance, spacing

def _leaf_representative_positions(xy: np.ndarray, z: np.ndarray,
                                   colors: np.ndarray, residual: np.ndarray,
                                   preserve_color_detail: bool) -> np.ndarray:
    """Select boundary, height and residual extrema from a smooth patch.

    Small/medium patches use the exact convex hull. Very large smooth patches use
    directional support points instead of asking Qhull to hold a massive copy of all
    source XY coordinates. This is a geometric support sample, not a regular grid.
    """
    n = len(xy)
    if n <= 4:
        return np.arange(n, dtype=np.int64)
    chosen: list[np.ndarray] = []
    if n <= 200_000:
        try:
            hull = ConvexHull(xy)
            chosen.append(np.asarray(hull.vertices, dtype=np.int64))
        except QhullError:
            sx, sy = float(np.ptp(xy[:, 0])), float(np.ptp(xy[:, 1]))
            axis = 0 if sx >= sy else 1
            chosen.append(np.array([int(np.argmin(xy[:, axis])),
                                    int(np.argmax(xy[:, axis]))], dtype=np.int64))
    else:
        # Directional extrema preserve the support boundary without an enormous hull.
        centered = xy - np.mean(xy, axis=0)
        chosen.append(np.array([int(np.argmin(centered[:, 0])),
                                int(np.argmax(centered[:, 0])),
                                int(np.argmin(centered[:, 1])),
                                int(np.argmax(centered[:, 1]))], dtype=np.int64))
        for angle in np.linspace(0.0, 2.0 * np.pi, 32, endpoint=False):
            projection = centered[:, 0] * math.cos(float(angle)) + centered[:, 1] * math.sin(float(angle))
            chosen.append(np.array([int(np.argmax(projection))], dtype=np.int64))

    zlocal = np.asarray(z, dtype=np.float64)
    chosen.append(np.asarray([int(np.argmin(zlocal)), int(np.argmax(zlocal)),
                              int(np.argmax(residual))], dtype=np.int64))
    if preserve_color_detail and len(colors):
        clocal = np.asarray(colors, dtype=np.int16)
        for channel in range(min(3, clocal.shape[1])):
            chosen.append(np.asarray([int(np.argmin(clocal[:, channel])),
                                      int(np.argmax(clocal[:, channel]))], dtype=np.int64))
    return np.unique(np.concatenate(chosen).astype(np.int64, copy=False))

def _local_spacing(xy: np.ndarray) -> np.ndarray:
    """Estimate local support from the third-nearest point, not a wide k-NN radius.

    A 6th-neighbor radius is too large along partition boundaries: it can make a
    sparse-looking leaf bridge a real hole. The third-nearest distance is more
    sensitive to local sample spacing while remaining more robust than the single
    nearest neighbor in non-uniform LiDAR returns.
    """
    n = len(xy)
    if n <= 1:
        return np.full(n, np.inf, dtype=np.float64)
    k = min(4, n)  # includes the query point itself
    tree = cKDTree(xy)
    distances, _ = _tree_query(tree, xy, k=k)
    if distances.ndim == 1:
        return np.asarray(distances, dtype=np.float64)
    return np.asarray(distances[:, -1], dtype=np.float64)


def _query_source_support_spacing(source_tree: cKDTree, query_xy: np.ndarray) -> np.ndarray:
    """Measure representative support against the entire original class point set.

    This is distinct from leaf-local spacing: spatial partition boundaries must not
    inflate the allowed triangle size. Coincident XY returns are ignored when choosing
    the third positive neighbor so multiple LiDAR returns do not imply zero spacing.
    """
    query_xy = np.asarray(query_xy, dtype=np.float64)
    if len(query_xy) == 0:
        return np.empty(0, dtype=np.float64)
    n_source = int(source_tree.n)
    if n_source <= 1:
        return np.full(len(query_xy), np.inf, dtype=np.float64)
    k = min(8, n_source)
    distances, _ = _tree_query(source_tree, query_xy, k=k)
    if distances.ndim == 1:
        distances = distances[:, None]
    positive = distances > 1e-9
    count = positive.sum(axis=1)
    cumulative = np.cumsum(positive, axis=1)
    third_positive = np.argmax(cumulative >= 3, axis=1)
    rows = np.arange(len(query_xy))
    spacing = distances[rows, third_positive]
    fallback = np.max(np.where(positive, distances, 0.0), axis=1)
    spacing = np.where(count >= 3, spacing, fallback)
    spacing[spacing <= 1e-9] = np.inf
    return spacing.astype(np.float64, copy=False)


def _adaptive_select_points(x: np.ndarray, y: np.ndarray, z: np.ndarray,
                            colors: np.ndarray, tolerance_m: float,
                            class_id: int, max_leaf_points: int,
                            min_leaf_points: int, max_vertices: int,
                            preserve_color_detail: bool,
                            color_split_threshold: float,
                            max_leaf_extent_factor: float,
                            source_tree: cKDTree,
                            force_keep_all: bool = False,
                            max_depth: int = 48) -> tuple[np.ndarray, np.ndarray, dict]:
    """Select a geometry-adaptive sample using plane error, color residual and support gaps.

    Crucial behavior: a node is evaluated geometrically *before* its point count is
    considered. A million-point flat patch can collapse to its boundary/extrema, while
    a small but curved node subdivides. Point count controls the resolution of support
    diagnostics, not a command to split every dense flat region. Small holes are treated
    as interpolation-scale gaps; material holes force local subdivision and remain open.
    """
    n = len(x)
    if force_keep_all:
        if n > max_vertices:
            raise ValueError(
                f"La clase {class_id} requiere {n:,} vértices sin simplificar, por encima de "
                f"--max-adaptive-points={max_vertices:,}. Aumenta ese límite o usa una tolerancia > 0%."
            )
        idx = np.arange(n, dtype=np.int64)
        # Actual support distances are queried once after duplicate-XY collapse.
        return idx, np.zeros(n, dtype=np.float64), {
            "adaptive_leaves": 1, "adaptive_splits": 0, "max_leaf_plane_error_m": 0.0,
            "selected_before_xy_dedup": int(n), "color_driven_splits": 0,
            "support_driven_splits": 0, "support_gap_probe_splits": 0,
            "max_leaf_extent_factor": float(max_leaf_extent_factor),
        }

    selected: list[np.ndarray] = []
    selected_spacing_parts: list[np.ndarray] = []
    leaves = 0
    splits = 0
    color_splits = 0
    support_splits = 0
    max_leaf_error = 0.0
    selected_count = 0
    max_probe_distance_seen = 0.0
    min_node_spacing_seen = float('inf')

    def split_node(idx: np.ndarray, depth: int, xx: np.ndarray,
                   yy: np.ndarray) -> Optional[tuple[np.ndarray, np.ndarray]]:
        nonlocal splits
        if len(idx) <= min_leaf_points or depth >= max_depth:
            return None
        sx = float(np.ptp(xx))
        sy = float(np.ptp(yy))
        axis_values = xx if sx >= sy else yy
        if max(sx, sy) <= 1e-12:
            return None
        cut = len(idx) // 2
        if cut <= 0 or cut >= len(idx):
            return None
        partition = np.argpartition(axis_values, cut)
        left = idx[partition[:cut]]
        right = idx[partition[cut:]]
        if not len(left) or not len(right):
            return None
        splits += 1
        # Release large temporary arrays before descending the tree.
        del xx, yy, axis_values, partition
        return left, right

    def retain(idx: np.ndarray, spacing: np.ndarray) -> None:
        nonlocal selected_count
        selected.append(idx)
        selected_spacing_parts.append(spacing)
        selected_count += len(idx)
        if selected_count > max_vertices:
            raise _VertexBudgetExceeded(
                f"La simplificación adaptativa de la clase {class_id} necesita más de "
                f"{max_vertices:,} vértices con la tolerancia actual."
            )

    sample_fit_threshold = 512
    sample_fit_points = 256

    def visit(idx: np.ndarray, depth: int) -> None:
        nonlocal leaves, color_splits, support_splits, max_leaf_error
        nonlocal max_probe_distance_seen, min_node_spacing_seen
        n_local = len(idx)
        xx = np.asarray(x[idx], dtype=np.float64)
        yy = np.asarray(y[idx], dtype=np.float64)
        zz = np.asarray(z[idx], dtype=np.float64)
        # Fast conservative rejection for large, clearly non-planar nodes. The
        # sample is used only to decide that a node MUST split; if it looks smooth,
        # every point is still checked exactly, so a narrow ridge/peak cannot vanish
        # because it was not chosen in the probe sample. This avoids scanning all
        # points at every tree depth on curved/noisy clouds while retaining the
        # exact full-node check before any node is collapsed.
        residual = None
        sampled_split = False
        if (n_local > sample_fit_threshold and n_local > min_leaf_points
                and depth < max_depth and tolerance_m > 0.0):
            sample_positions = np.linspace(
                0, n_local - 1, min(sample_fit_points, n_local), dtype=np.int64
            )
            _, sampled_error, _ = _fit_plane_residual_values(
                xx[sample_positions], yy[sample_positions], zz[sample_positions]
            )
            # The margin prevents the sampled fit from causing needless refinement
            # merely because its least-squares plane differs slightly from the full
            # node fit. At/below this margin an exact full-node fit is still required.
            if sampled_error > tolerance_m * 1.25:
                local_error = sampled_error
                geometry_needs_split = True
                sampled_split = True
        if not sampled_split:
            residual, local_error, _ = _fit_plane_residual_values(xx, yy, zz)
            geometry_needs_split = local_error > tolerance_m

        color_error = 0.0
        color_needs_split = False
        if preserve_color_detail and n_local > min_leaf_points:
            color_error = _color_plane_residual_values(xx, yy, colors[idx])
            color_needs_split = color_error > color_split_threshold

        support_needs_split = False
        # If the surface/color already requires refinement, do that first. The costly
        # support probe is reserved for nodes that would otherwise be collapsed.
        local_xy = None
        if not geometry_needs_split and not color_needs_split and n_local > min_leaf_points:
            local_xy = np.column_stack((xx, yy))
            probes = 7 if n_local > max_leaf_points else 5
            support_needs_split, probe_distance, node_spacing = _support_gap_needs_split(
                local_xy, source_tree, max_leaf_extent_factor, probe_count=probes
            )
            max_probe_distance_seen = max(max_probe_distance_seen, probe_distance)
            if np.isfinite(node_spacing):
                min_node_spacing_seen = min(min_node_spacing_seen, node_spacing)

        should_split = geometry_needs_split or color_needs_split or support_needs_split
        children = split_node(idx, depth, xx, yy) if should_split else None
        if children is not None:
            if color_needs_split:
                color_splits += 1
            if support_needs_split:
                support_splits += 1
            # Parent coordinate/fit arrays are potentially large. Drop them before
            # processing either child to keep peak RAM bounded during recursion.
            del idx, xx, yy, zz, local_xy, residual
            left, right = children
            del children
            visit(left, depth + 1)
            del left
            visit(right, depth + 1)
            del right
            return

        max_leaf_error = max(max_leaf_error, local_error)
        # If the node is not representable within tolerance and cannot be split any
        # further, keep its observed samples rather than smoothing a peak or ditch.
        leaves += 1
        if geometry_needs_split:
            representative_positions = np.arange(n_local, dtype=np.int64)
        else:
            if local_xy is None:
                local_xy = np.column_stack((xx, yy))
            assert residual is not None
            representative_positions = _leaf_representative_positions(
                local_xy, zz, np.asarray(colors[idx]), residual, preserve_color_detail
            )
        # These values are placeholders. Source spacing is recomputed once, globally,
        # after selected vertices are collapsed at duplicate XY coordinates.
        retain(idx[representative_positions], np.zeros(len(representative_positions), dtype=np.float64))

    visit(np.arange(n, dtype=np.int64), 0)
    selected_idx = np.concatenate(selected) if selected else np.empty(0, dtype=np.int64)
    selected_spacing = np.concatenate(selected_spacing_parts) if selected_spacing_parts else np.empty(0, np.float64)
    if len(selected_idx) > max_vertices:
        raise _VertexBudgetExceeded(
            f"La clase {class_id} necesita {len(selected_idx):,} vértices, por encima de "
            f"--max-adaptive-points={max_vertices:,}."
        )
    return selected_idx, selected_spacing, {
        "adaptive_leaves": int(leaves), "adaptive_splits": int(splits),
        "max_leaf_plane_error_m": float(max_leaf_error),
        "selected_before_xy_dedup": int(len(selected_idx)),
        "color_driven_splits": int(color_splits),
        "support_driven_splits": int(support_splits),
        "support_gap_probe_splits": int(support_splits),
        "max_probe_distance_m": float(max_probe_distance_seen),
        "min_estimated_node_spacing_m": (float(min_node_spacing_seen)
                                           if np.isfinite(min_node_spacing_seen) else None),
        "max_leaf_extent_factor": float(max_leaf_extent_factor),
    }

def _collapse_duplicate_xy(x: np.ndarray, y: np.ndarray, z: np.ndarray,
                           colors: np.ndarray, selected: np.ndarray,
                           selected_spacing: np.ndarray,
                           class_id: int) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Collapse exact duplicate XY samples to a single surface height per class.

    Ground uses the median return at coincident XY. Other classes use the upper
    envelope, which is more useful for roof/vegetation canopy surfaces.
    """
    if not len(selected):
        return (np.empty((0, 3), np.float64), np.empty((0, 3), np.uint8),
                np.empty(0, np.float64))
    sx, sy, sz = np.asarray(x[selected]), np.asarray(y[selected]), np.asarray(z[selected])
    order = np.lexsort((sz, sy, sx))
    ordered = selected[order]
    ordered_spacing = selected_spacing[order]
    ox, oy = np.asarray(x[ordered]), np.asarray(y[ordered])
    starts = np.r_[0, np.flatnonzero((ox[1:] != ox[:-1]) | (oy[1:] != oy[:-1])) + 1]
    ends = np.r_[starts[1:], len(ordered)]
    if class_id == 2:
        chosen_pos = (starts + ends - 1) // 2
    else:
        chosen_pos = ends - 1  # sorted by Z, therefore the highest coincident return
    chosen = ordered[chosen_pos]
    points = np.column_stack((np.asarray(x[chosen], dtype=np.float64),
                              np.asarray(y[chosen], dtype=np.float64),
                              np.asarray(z[chosen], dtype=np.float64)))
    chosen_colors = np.asarray(colors[chosen], dtype=np.uint8)
    chosen_spacing = np.asarray(ordered_spacing[chosen_pos], dtype=np.float64)
    return points, chosen_colors, chosen_spacing


def _probe_triangle_source_support(tri_pts: np.ndarray, triangle_spacing: np.ndarray,
                                   source_tree: cKDTree, max_edge_factor: float,
                                   chunk_faces: int = 100_000,
                                   candidate_mask: Optional[np.ndarray] = None) -> np.ndarray:
    """Check triangle interiors/edges against the original point cloud.

    Seven initial probes quickly classify ordinary faces. They are intentionally not
    the final word for very long triangles: seven points can miss a hole that lies on
    one long edge, while a strict seven-of-seven rule can punch pinholes in irregular
    LiDAR scanlines. Long faces get an adaptive barycentric probe lattice whose spacing
    follows the local source spacing. Such a face is retained only when the interior
    and all three edges have consistent source support. This detects a real void along
    a long edge and tolerates isolated missing probes. Probe queries are chunked to
    bound temporary RAM.
    """
    n_faces = len(tri_pts)
    if n_faces == 0:
        return np.empty(0, dtype=bool)
    # Most Delaunay faces normally pass the inexpensive edge/alpha checks. Querying
    # seven nearest neighbors for every one of those faces is wasted work: only faces
    # rejected by the cheap filters need source-support probes. Direct callers may
    # omit the mask to request the historical full check.
    candidate_ids = (np.arange(n_faces, dtype=np.int64) if candidate_mask is None
                     else np.flatnonzero(np.asarray(candidate_mask, dtype=bool)))
    if not len(candidate_ids):
        return np.zeros(n_faces, dtype=bool)
    support_factor = 2.5  # local source-spacing scale used by barycentric support probes
    supported = np.zeros(n_faces, dtype=bool)
    for start in range(0, len(candidate_ids), chunk_faces):
        face_ids = candidate_ids[start:start + chunk_faces]
        batch = tri_pts[face_ids]
        a, b, c = batch[:, 0, :2], batch[:, 1, :2], batch[:, 2, :2]
        centroid = (a + b + c) / 3.0
        ab = (a + b) * 0.5
        bc = (b + c) * 0.5
        ca = (c + a) * 0.5
        near_a = (2.0 * a + b + c) * 0.25
        near_b = (a + 2.0 * b + c) * 0.25
        near_c = (a + b + 2.0 * c) * 0.25
        probes = np.stack((centroid, ab, bc, ca, near_a, near_b, near_c), axis=1)
        qxy = probes.reshape(-1, 2)
        distances, _ = _tree_query(source_tree, qxy, k=1)
        distances = distances.reshape(len(face_ids), 7)
        allowed = triangle_spacing[face_ids, None] * support_factor
        probe_ok = distances <= allowed
        # Probe order: centroid, three edge midpoints, then three interior points
        # biased toward each vertex. A single scanline/density outlier should not
        # punch a hole into a surface supported on all its other sides.
        centroid_soft_ok = distances[:, 0] <= allowed[:, 0] * 1.5
        vertex_interior_count = (probe_ok[:, [4, 5, 6]]).sum(axis=1)
        edge_count = probe_ok[:, [1, 2, 3]].sum(axis=1)
        supported[face_ids] = centroid_soft_ok & (vertex_interior_count >= 2) & (edge_count >= 1)

    # The seven-point stencil can miss an unsupported segment between its samples,
    # particularly where a long Delaunay edge runs right through a no-data void. For
    # those faces, test a denser barycentric lattice with a step tied to the source
    # spacing. Per-edge support matters as well as overall support: a hole cut along
    # one long edge must not be hidden by well-supported corners elsewhere in the face.
    xy = np.asarray(tri_pts[candidate_ids, :, :2], dtype=np.float64)
    edge01 = np.linalg.norm(xy[:, 1] - xy[:, 0], axis=1)
    edge12 = np.linalg.norm(xy[:, 2] - xy[:, 1], axis=1)
    edge20 = np.linalg.norm(xy[:, 0] - xy[:, 2], axis=1)
    longest_edge = np.maximum.reduce((edge01, edge12, edge20))
    safe_spacing = np.maximum(np.asarray(triangle_spacing[candidate_ids], dtype=np.float64), 1e-9)
    local_long_ids = np.flatnonzero(longest_edge / safe_spacing > max(4.0, float(max_edge_factor)))
    if len(local_long_ids):
        long_ids = candidate_ids[local_long_ids]
        # Sample at roughly one source spacing, not one support-radius. Coarser
        # probing can skip an entire 4–6 spacing void and see only supported points
        # immediately beside its boundary.
        divisions = np.ceil(longest_edge[local_long_ids] / safe_spacing[local_long_ids])
        divisions = np.clip(divisions.astype(np.int32), 4, 24)
        for div in np.unique(divisions):
            face_ids = long_ids[divisions == div]
            weights = []
            for i in range(int(div) + 1):
                for j in range(int(div) + 1 - i):
                    k = int(div) - i - j
                    weights.append((i / int(div), j / int(div), k / int(div)))
            bary = np.asarray(weights, dtype=np.float64)
            interior_mask = np.all(bary > 0.0, axis=1)
            edge_masks = (bary[:, 0] == 0.0, bary[:, 1] == 0.0, bary[:, 2] == 0.0)
            # Keep each query batch modest even for maximum-resolution probes (325
            # samples/face at div=24); this path only runs for long candidate faces.
            for batch_start in range(0, len(face_ids), 256):
                batch_ids = face_ids[batch_start:batch_start + 256]
                tri_batch = np.asarray(tri_pts[batch_ids, :, :2], dtype=np.float64)
                probe_xy = (bary[None, :, 0, None] * tri_batch[:, None, 0, :]
                            + bary[None, :, 1, None] * tri_batch[:, None, 1, :]
                            + bary[None, :, 2, None] * tri_batch[:, None, 2, :])
                probe_xy = probe_xy.reshape(-1, 2)
                nearest, _ = _tree_query(source_tree, probe_xy, k=1)
                nearest = nearest.reshape(len(batch_ids), len(bary))
                limit = np.maximum(triangle_spacing[batch_ids], 1e-9)[:, None] * support_factor
                lattice_ok = nearest <= limit
                overall_fraction = lattice_ok.mean(axis=1)
                interior_fraction = (lattice_ok[:, interior_mask].mean(axis=1)
                                     if np.any(interior_mask) else overall_fraction)
                edge_fractions = [lattice_ok[:, mask].mean(axis=1) for mask in edge_masks]
                dense_ok = ((overall_fraction >= 0.90) & (interior_fraction >= 0.90)
                            & (edge_fractions[0] >= 0.90)
                            & (edge_fractions[1] >= 0.90)
                            & (edge_fractions[2] >= 0.90))
                # Dense support can overrule a single-probe miss, but unsupported long
                # faces are removed even if their centroid happened to be supported.
                supported[batch_ids] = dense_ok
    return supported


def _restore_enclosed_rejected_faces(triangulation: Delaunay, keep: np.ndarray,
                                     repairable_mask: Optional[np.ndarray] = None
                                     ) -> tuple[np.ndarray, dict[str, int]]:
    """Restore rejected Delaunay faces in enclosed regions, but never extend the hull.

    Face filters can cut several adjacent triangles out of an otherwise valid 2.5D
    surface. A post-process that only fills closed boundary loops cannot repair such
    regions when a filter leaves a branched or non-simple boundary. This routine uses
    Delaunay face adjacency to find rejected, non-degenerate faces and components.
    Every rejected face that is not itself incident to a convex-hull edge is restored,
    including the interior portion of a rejected region that opens to the hull. Only
    hull-adjacent rejected faces remain as a one-face guard. This repairs interior
    holes while leaving the outer tile boundary/notches open instead of capping them.

    It adds no vertices and no triangles outside the source XY convex hull. Large
    internal no-data regions are deliberately interpolated because the configured
    product requirement is a continuous interior surface. Their count is surfaced in
    metadata, so this trade-off is explicit rather than hidden in a final hole fan.
    """
    keep = np.asarray(keep, dtype=bool)
    neighbors = np.asarray(triangulation.neighbors, dtype=np.int64)
    if keep.ndim != 1 or len(keep) != len(neighbors):
        raise ValueError("keep debe tener una entrada por simplex Delaunay.")
    eligible = (~keep if repairable_mask is None
                else (~keep & np.asarray(repairable_mask, dtype=bool)))
    rejected_ids = np.flatnonzero(eligible)
    if len(rejected_ids) == 0:
        return keep.copy(), {
            "rejected_faces_eligible": 0,
            "rejected_components_enclosed": 0,
            "rejected_components_touching_hull": 0,
            "interior_rejected_faces_restored": 0,
            "hull_connected_rejected_faces_preserved": int(np.count_nonzero(~keep)),
        }

    local_index = np.full(len(keep), -1, dtype=np.int64)
    local_index[rejected_ids] = np.arange(len(rejected_ids), dtype=np.int64)
    local_neighbors = neighbors[rejected_ids]
    touches_hull = np.any(local_neighbors < 0, axis=1)

    # Build the rejected-face adjacency graph, in compact local indexing. Delaunay
    # provides at most three neighbors per triangle, so the graph stays linear-size.
    src = np.repeat(np.arange(len(rejected_ids), dtype=np.int64), local_neighbors.shape[1])
    dst_global = local_neighbors.reshape(-1)
    valid_neighbor = dst_global >= 0
    src = src[valid_neighbor]
    dst_global = dst_global[valid_neighbor]
    dst = local_index[dst_global]
    connected = (dst >= 0) & (src != dst)
    src, dst = src[connected], dst[connected]
    if len(src):
        ones = np.ones(len(src) * 2, dtype=np.uint8)
        graph = coo_matrix(
            (ones, (np.concatenate((src, dst)), np.concatenate((dst, src)))),
            shape=(len(rejected_ids), len(rejected_ids)),
        ).tocsr()
        graph.data[:] = 1
    else:
        graph = coo_matrix((len(rejected_ids), len(rejected_ids)), dtype=np.uint8).tocsr()
    n_components, labels = connected_components(graph, directed=False, return_labels=True)
    component_touches_hull = np.zeros(n_components, dtype=bool)
    if np.any(touches_hull):
        component_touches_hull[labels[touches_hull]] = True
    # Restore face-by-face rather than rejecting an entire component because it has
    # a one-triangle connection to the hull. Only faces with an actual convex-hull
    # edge are kept open; this prevents long interior gaps from surviving merely
    # because the support filter connected them to the edge of the tile.
    enclosed_local = ~touches_hull
    restored_ids = rejected_ids[enclosed_local]

    result = keep.copy()
    result[restored_ids] = True
    return result, {
        "rejected_faces_eligible": int(len(rejected_ids)),
        "rejected_components_enclosed": int(np.count_nonzero(~component_touches_hull)),
        "rejected_components_touching_hull": int(np.count_nonzero(component_touches_hull)),
        "interior_rejected_faces_restored": int(len(restored_ids)),
        "hull_adjacent_rejected_faces_preserved": int(np.count_nonzero(touches_hull)),
        "hull_connected_rejected_faces_preserved": int(np.count_nonzero(~result)),
    }


def _triangulate_adaptive(points: np.ndarray, colors: np.ndarray,
                          source_spacing: np.ndarray, source_tree: cKDTree,
                          class_id: int,
                          max_edge_height: float, max_edge_factor: float,
                          max_error_percent: float, allowed_error_m: float,
                          source_points_count: int, max_vertices: int) -> _Triangulated:
    if len(points) < 3:
        return _Triangulated(_empty_mesh(), None, None, points, colors,
                             len(points), 0, {"height_jump": 0, "edge_gap": 0, "degenerate": 0})

    xy = points[:, :2]
    origin = np.mean(xy, axis=0)
    xy_local = xy - origin
    try:
        tri = Delaunay(xy_local)
    except QhullError as exc:
        empty = _empty_mesh()
        empty.simplification = {
            "method": "adaptive_kd_tree_delaunay", "status": "degenerate_xy",
            "message": str(exc).splitlines()[0], "input_points": int(source_points_count),
            "selected_points": int(len(points)), "faces_before": 0, "faces_after": 0,
            "face_reduction_percent": 0.0, "max_error_percent": float(max_error_percent),
            "allowed_error_m": float(allowed_error_m),
        }
        return _Triangulated(empty, None, None, points, colors, len(points), 0,
                             {"height_jump": 0, "edge_gap": 0, "degenerate": 0})

    simplices = np.asarray(tri.simplices, dtype=np.int64)
    tri_pts = points[simplices]
    p0, p1, p2 = tri_pts[:, 0, :2], tri_pts[:, 1, :2], tri_pts[:, 2, :2]
    e01 = np.linalg.norm(p1 - p0, axis=1)
    e12 = np.linalg.norm(p2 - p1, axis=1)
    e20 = np.linalg.norm(p0 - p2, axis=1)
    max_edge = np.maximum.reduce((e01, e12, e20))

    # Spacing is measured from the entire original source class, not the simplified
    # vertices or an isolated leaf. Partition boundaries therefore cannot inflate it.
    local_spacing = np.asarray(source_spacing, dtype=np.float64)
    positive_spacing = local_spacing[np.isfinite(local_spacing) & (local_spacing > 1e-12)]
    triangle_spacing = np.median(local_spacing[simplices], axis=1)
    global_floor = float(np.median(positive_spacing)) if len(positive_spacing) else 1e-6
    triangle_spacing = np.maximum(triangle_spacing, global_floor * 0.25)
    edge_ok = max_edge <= max_edge_factor * triangle_spacing

    # Do not reject a face merely because its vertices span >max_edge_height in Z.
    # That old rule removed legitimate peaks and steep-but-observed terrain. Geometry
    # refinement preserves the feature; support probes reject faces that bridge no-data.
    height_jump_ok = np.ones(len(simplices), dtype=bool)
    cross = ((p1[:, 0] - p0[:, 0]) * (p2[:, 1] - p0[:, 1])
             - (p1[:, 1] - p0[:, 1]) * (p2[:, 0] - p0[:, 0]))
    area2 = np.abs(cross)
    degenerate_ok = area2 > np.maximum(max_edge * max_edge * 1e-10, 1e-18)

    # The circumradius test complements the longest-edge condition around sparse
    # holes; this is a local alpha-shape style support criterion, not a fixed global alpha.
    twice_area = np.maximum(area2, 1e-18)
    circumradius = (e01 * e12 * e20) / (2.0 * twice_area)
    alpha_factor = max(1.25, 0.60 * max_edge_factor)
    alpha_ok = circumradius <= alpha_factor * triangle_spacing
    short_face_ok = edge_ok & alpha_ok
    # Long edges are permitted in smooth, densely observed areas only when several
    # samples across the triangle are supported by the original points. This preserves
    # flat surfaces without bridging a large unobserved void.
    probe_supported = _probe_triangle_source_support(
        tri_pts, triangle_spacing, source_tree, max_edge_factor,
        candidate_mask=~short_face_ok,
    )
    gap_ok = short_face_ok | probe_supported
    keep_before_interior_repair = gap_ok & height_jump_ok & degenerate_ok
    # Repair support-filter holes before mesh compaction. Interior components of
    # rejected, non-degenerate Delaunay faces are restored as interpolated surface;
    # components that connect to the convex hull stay rejected so the outer tile
    # boundary is not capped or extended.
    keep, interior_restore = _restore_enclosed_rejected_faces(
        tri, keep_before_interior_repair,
        repairable_mask=(~gap_ok) & degenerate_ok & height_jump_ok,
    )

    reasons = {
        "height_jump": 0,
        "height_jump_filter_applied": 0,
        "edge_gap": int(np.count_nonzero(~gap_ok)),
        "probe_supported_long_faces": int(np.count_nonzero(probe_supported & ~short_face_ok)),
        "unsupported_probe_faces": int(np.count_nonzero(~probe_supported)),
        "degenerate": int(np.count_nonzero(~degenerate_ok)),
        **interior_restore,
    }
    faces = simplices[keep].astype(np.uint32, copy=False)
    if not len(faces):
        mesh = _empty_mesh()
    else:
        used = np.zeros(len(points), dtype=bool)
        used[faces.reshape(-1)] = True
        used_idx = np.flatnonzero(used)
        remap = np.full(len(points), -1, dtype=np.int64)
        remap[used_idx] = np.arange(len(used_idx), dtype=np.int64)
        compact_faces = remap[faces].astype(np.uint32, copy=False)
        mesh = Mesh(points[used_idx].astype(np.float64, copy=False),
                    colors[used_idx].astype(np.uint8, copy=False), compact_faces)

    faces_before = int(len(simplices))
    faces_after = int(len(faces))
    filter_rejection_percent = 100.0 * (1.0 - faces_after / max(faces_before, 1))
    full_triangulation_estimate = max(2 * source_points_count - 2, 1)
    reduction = 100.0 * (1.0 - faces_after / full_triangulation_estimate)
    mesh.simplification = {
        "method": "adaptive_kd_tree_delaunay",
        "status": "ok" if faces_after else "no_supported_triangles",
        "max_error_percent": float(max_error_percent),
        "height_range_m": float(np.ptp(points[:, 2])) if len(points) else 0.0,
        "allowed_error_m": float(allowed_error_m),
        "input_points": int(source_points_count),
        "selected_points": int(len(points)),
        "vertices_after": int(len(mesh.vertices)),
        "faces_before_filter": faces_before,
        "faces_after": faces_after,
        "face_reduction_percent": float(max(0.0, reduction)),
        "triangle_reduction_vs_input_estimate_percent": float(max(0.0, reduction)),
        "face_filter_rejection_percent": float(max(0.0, filter_rejection_percent)),
        "interior_rejected_faces_restored": int(interior_restore["interior_rejected_faces_restored"]),
        "interior_rejected_components_restored": int(interior_restore["rejected_components_enclosed"]),
        "hull_connected_rejected_faces_preserved": int(interior_restore["hull_connected_rejected_faces_preserved"]),
        "point_reduction_percent": float(max(0.0, 100.0 * (1.0 - len(points) / max(source_points_count, 1)))),
        "max_edge_factor": float(max_edge_factor),
        "source_support_spacing_median_m": float(global_floor),
        "local_alpha_factor": float(max(1.25, 0.60 * max_edge_factor)),
        "max_edge_height_m": float(max_edge_height),
        "height_jump_filter": "disabled in adaptive mode to preserve observed peaks and steep features; grid mode retains its local height filter",
        "filter_rejections": reasons,
        "vertices_cap": int(max_vertices),
        "interpretation": "2.5D Delaunay surface; separate LAS classification layer",
    }
    return _Triangulated(mesh, tri, keep, points, colors, len(points), faces_before, reasons)


def _validate_sampled_surface(triangulated: _Triangulated,
                              x: np.ndarray, y: np.ndarray, z: np.ndarray,
                              sample_indices: np.ndarray) -> dict:
    """Estimate vertical surface error and coverage on a deterministic point sample."""
    tri = triangulated.triangulation
    keep = triangulated.kept_simplices
    if tri is None or keep is None or not len(sample_indices):
        return {"sample_count": int(len(sample_indices)), "covered_count": 0,
                "coverage_percent": None, "max_vertical_error_m": None,
                "p95_vertical_error_m": None}

    sample_xy = np.column_stack((np.asarray(x[sample_indices], dtype=np.float64),
                                 np.asarray(y[sample_indices], dtype=np.float64)))
    sample_xy -= np.mean(triangulated.sampled_points[:, :2], axis=0)
    simplex_id = tri.find_simplex(sample_xy)
    inside = simplex_id >= 0
    covered = inside.copy()
    covered[inside] &= keep[simplex_id[inside]]
    valid_pos = np.flatnonzero(covered)
    errors = np.empty(0, dtype=np.float64)
    if len(valid_pos):
        sids = simplex_id[valid_pos]
        transform = tri.transform[sids]
        delta = sample_xy[valid_pos] - transform[:, 2, :]
        bary12 = np.einsum("nij,nj->ni", transform[:, :2, :], delta)
        bary3 = 1.0 - np.sum(bary12, axis=1)
        bary = np.column_stack((bary12, bary3))
        tri_vertices = tri.simplices[sids]
        predicted_z = np.sum(triangulated.sampled_points[tri_vertices, 2] * bary, axis=1)
        errors = np.abs(predicted_z - np.asarray(z[sample_indices[valid_pos]], dtype=np.float64))
    return {
        "sample_count": int(len(sample_indices)),
        "covered_count": int(len(valid_pos)),
        "coverage_percent": float(100.0 * len(valid_pos) / max(len(sample_indices), 1)),
        "max_vertical_error_m": float(errors.max()) if len(errors) else None,
        "p95_vertical_error_m": float(np.percentile(errors, 95)) if len(errors) else None,
    }


def build_adaptive_point_mesh(x: np.ndarray, y: np.ndarray, z: np.ndarray,
                              colors: np.ndarray, class_id: int = 0,
                              max_error_percent: float = 5.0,
                              max_edge_height: float = 3.0,
                              max_edge_factor: float = 5.0,
                              max_vertices: int = 250_000,
                              max_leaf_points: int = 2048,
                              min_leaf_points: int = 24,
                              preserve_color_detail: bool = True,
                              color_split_threshold: float = 40.0,
                              validation_samples: int = 20_000,
                              max_leaf_extent_factor: Optional[float] = None) -> Mesh:
    """Create an adaptive, non-raster triangular surface from observed LAS points.

    The percentage tolerance determines the vertical plane-fit tolerance as a
    percentage of the layer's own Z range. The resulting mesh is then checked
    against a deterministic sample of original points. This validation is empirical
    (sample-based), not a formal global error guarantee for the whole cloud.
    """
    x, y, z = np.asarray(x), np.asarray(y), np.asarray(z)
    colors = np.asarray(colors, dtype=np.uint8)
    if x.ndim != 1 or y.shape != x.shape or z.shape != x.shape:
        raise ValueError("x, y y z deben ser vectores de igual longitud.")
    if colors.shape != (len(x), 3):
        raise ValueError("colors debe tener forma (N, 3).")
    if not 0 <= max_error_percent <= 100 or not math.isfinite(max_error_percent):
        raise ValueError("max_error_percent debe estar entre 0 y 100.")
    if max_edge_height <= 0 or not math.isfinite(max_edge_height):
        raise ValueError("max_edge_height debe ser positivo y finito.")
    if max_edge_factor <= 0 or not math.isfinite(max_edge_factor):
        raise ValueError("max_edge_factor debe ser positivo y finito.")
    if max_vertices < 3 or max_leaf_points < 4 or min_leaf_points < 4:
        raise ValueError("Los límites de puntos adaptativos son demasiado pequeños.")
    if min_leaf_points >= max_leaf_points:
        raise ValueError("min_leaf_points debe ser inferior a max_leaf_points.")
    if validation_samples < 0:
        raise ValueError("validation_samples no puede ser negativo.")
    if max_leaf_extent_factor is None:
        # Inspect large smooth nodes for no-data holes once they span several local
        # point spacings. Dense, fully supported planes are not split for size alone.
        max_leaf_extent_factor = max(4.0, float(max_edge_factor))
    if not math.isfinite(max_leaf_extent_factor) or max_leaf_extent_factor <= 0:
        raise ValueError("max_leaf_extent_factor debe ser positivo y finito.")

    original_count = len(x)
    finite = np.isfinite(x) & np.isfinite(y) & np.isfinite(z)
    if not finite.all():
        x, y, z, colors = x[finite], y[finite], z[finite], colors[finite]
    n = len(x)
    if n < 3:
        mesh = _empty_mesh()
        mesh.simplification = {"method": "adaptive_kd_tree_delaunay", "status": "too_few_points",
                               "input_points": int(original_count), "selected_points": int(n),
                               "faces_after": 0}
        return mesh

    # One spatial index of the original class is used only for the final selected
    # vertices. It keeps gap detection independent of how the adaptive tree partitions
    # the cloud, including points around irregular holes and density transitions.
    source_xy = np.column_stack((np.asarray(x, dtype=np.float64),
                                 np.asarray(y, dtype=np.float64)))
    source_tree = cKDTree(source_xy)

    z_min, z_max = float(np.min(z)), float(np.max(z))
    z_range = z_max - z_min
    allowed_error = z_range * max_error_percent / 100.0
    # Give the sampler a 25% safety margin; the empirical mesh check below can
    # tighten this further for a difficult cloud/layer.
    selection_tolerance = max(allowed_error * 0.75, 1e-8) if max_error_percent > 0 else 0.0

    if validation_samples == 0:
        # CLI contract: zero disables the empirical point-to-mesh validation.
        # The previous branch used ``arange(n)`` here, unintentionally validating
        # every point (potentially millions) and making the documented fast mode
        # unexpectedly expensive.
        validation_idx = np.empty(0, dtype=np.int64)
    elif n > validation_samples:
        rng = np.random.default_rng(20240517)
        validation_idx = np.sort(rng.choice(n, size=validation_samples, replace=False))
    else:
        validation_idx = np.arange(n, dtype=np.int64)

    last_mesh: Optional[Mesh] = None
    last_stats: dict = {}
    max_attempts = 4 if max_error_percent > 0 else 1
    effective_extent_factor = float(max_leaf_extent_factor)
    effective_selection_tolerance = float(selection_tolerance)
    for attempt in range(max_attempts):
        budget_retries = 0
        while True:
            try:
                selected_idx, selected_spacing, tree_stats = _adaptive_select_points(
                    x, y, z, colors, effective_selection_tolerance, int(class_id), int(max_leaf_points),
                    int(min_leaf_points), int(max_vertices), bool(preserve_color_detail),
                    float(color_split_threshold), effective_extent_factor, source_tree,
                    force_keep_all=(max_error_percent == 0),
                )
                break
            except _VertexBudgetExceeded as exc:
                if max_error_percent == 0 or budget_retries >= 4:
                    raise ValueError(
                        f"{exc} No se pudo respetar el presupuesto tras {budget_retries} ajustes. "
                        "Aumenta --max-adaptive-points, relaja --max-error-percent o reduce el detalle RGB."
                    ) from exc
                # Relax the plane tolerance only up to the configured error budget.
                # This helps a dense surface meet its vertex cap without silently
                # exceeding the user's max-error-percent setting.
                previous_tolerance = effective_selection_tolerance
                effective_selection_tolerance = min(
                    allowed_error, max(effective_selection_tolerance * 1.5, effective_selection_tolerance + 1e-8)
                )
                tolerance_changed = effective_selection_tolerance > previous_tolerance + 1e-12
                # Do not rerun an identical full point-tree traversal. If geometry
                # already uses the maximum allowed error, a retry is useful only when
                # RGB detail is actively driving splits. In that case relax its split
                # threshold immediately; per-vertex colors remain on the mesh.
                if not tolerance_changed and preserve_color_detail:
                    color_split_threshold = float(color_split_threshold) * 1.5
                elif not tolerance_changed:
                    raise ValueError(
                        f"{exc} Se alcanzó la tolerancia máxima permitida y otra pasada no cambiaría los parámetros. "
                        "Aumenta --max-adaptive-points o relaja --max-error-percent."
                    ) from exc
                budget_retries += 1

        point_array, color_array, support_spacing = _collapse_duplicate_xy(
            x, y, z, colors, selected_idx, selected_spacing, int(class_id)
        )
        if len(point_array):
            support_spacing = _query_source_support_spacing(source_tree, point_array[:, :2])
        if len(point_array) > max_vertices:
            raise ValueError(
                f"La clase {class_id} conserva {len(point_array):,} puntos representativos; "
                f"supera --max-adaptive-points={max_vertices:,}."
            )
        triangulated = _triangulate_adaptive(
            point_array, color_array, support_spacing, source_tree, int(class_id),
            float(max_edge_height), float(max_edge_factor),
            float(max_error_percent), float(allowed_error), int(original_count), int(max_vertices),
        )
        validation = _validate_sampled_surface(triangulated, x, y, z, validation_idx)
        max_sampled_error = validation["max_vertical_error_m"]
        last_mesh = triangulated.mesh
        last_stats = {
            **tree_stats,
            "attempts": attempt + 1,
            "vertex_budget_retries": int(budget_retries),
            "selected_points_after_xy_dedup": int(len(point_array)),
            "xy_duplicates_collapsed": int(len(selected_idx) - len(point_array)),
            "effective_plane_tolerance_m": float(effective_selection_tolerance),
            "validation": validation,
            "validation_tolerance_met": bool(
                max_error_percent == 0 or max_sampled_error is None or max_sampled_error <= allowed_error + 1e-9
            ),
            "validation_coverage_met": (None if validation_samples == 0 else
                                         bool(validation.get("coverage_percent", 0.0) >= 95.0)),
        }
        if last_mesh.simplification is None:
            last_mesh.simplification = {}
        last_mesh.simplification.update(last_stats)
        coverage_value = validation.get("coverage_percent")
        coverage = 100.0 if coverage_value is None else float(coverage_value)
        error_ok = (max_error_percent == 0 or max_sampled_error is None
                    or max_sampled_error <= allowed_error + 1e-9)
        # Retry if either the measured vertical error is too high or too many source
        # samples fall outside accepted faces. If error is already within tolerance
        # but coverage is low, look for smaller support gaps on the next pass so that
        # the sampler adds vertices around unsupported faces. Previously the loop
        # repeated the same settings on every coverage-only retry.
        if error_ok and (coverage >= 95.0 or validation_samples == 0 or len(selected_idx) >= n):
            break
        if not error_ok:
            effective_selection_tolerance *= 0.5
        elif validation_samples > 0 and coverage < 95.0:
            effective_extent_factor = max(1.25, effective_extent_factor * 0.70)

    assert last_mesh is not None
    if last_mesh.simplification is None:
        last_mesh.simplification = {}
    last_mesh.simplification.update({
        "max_error_percent": float(max_error_percent),
        "height_range_m": float(z_range),
        "allowed_error_m": float(allowed_error),
        "method": "adaptive_kd_tree_delaunay",
        "input_points": int(original_count),
        "model_contains_points": False,
        "error_note": ("Empirical validation disabled by --validation-samples 0."
                       if validation_samples == 0 else
                       "Error measured on a deterministic sample of source points; not a formal global bound."),
        "support_spacing_source": "third positive nearest-neighbor spacing queried against the full original class point set",
        "source_support_filters": "full-source local edge length, circumradius and barycentric support probes; rejected non-degenerate Delaunay faces away from the convex hull are restored as interior interpolation, while hull-adjacent rejected faces stay open to protect the tile edge",
        "validation_coverage_met": (None if validation_samples == 0 else
                                    bool(last_stats.get("validation", {}).get("coverage_percent", 0.0) >= 95.0)),
        "adaptive_strategy": "evaluate geometry before splitting by point count; smooth nodes collapse globally; support-gap probes split internally unsupported regions",
        "performance_backend": performance_backend(),
    })
    return last_mesh
