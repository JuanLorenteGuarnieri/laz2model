"""Rasterization, vertex colors, binary PLY, and a dependency-light GLB writer."""
from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Optional
import json
import struct
import numpy as np
from scipy import ndimage

from . import __version__

@dataclass
class Mesh:
    vertices: np.ndarray  # (N,3) absolute coordinates in float64
    colors: np.ndarray    # (N,3) uint8 (used by PLY and GLB fallback)
    faces: np.ndarray     # (M,3) uint32
    simplification: Optional[dict] = None
    uvs: Optional[np.ndarray] = None          # (N,2) float32, normalized glTF UVs
    texture_webp: Optional[bytes] = None      # Embedded in GLB via EXT_texture_webp
    texture_info: Optional[dict] = None
    texture_orm_webp: Optional[bytes] = None  # Packed occlusion-roughness-metallic (R/G/B)
    texture_normal_webp: Optional[bytes] = None  # Tangent-space normal map


def _cross2(a: np.ndarray, b: np.ndarray, c: np.ndarray) -> float:
    """Signed doubled area of triangle (a, b, c) in XY."""
    return float((b[0] - a[0]) * (c[1] - a[1]) - (b[1] - a[1]) * (c[0] - a[0]))


def _polygon_signed_area(xy: np.ndarray) -> float:
    # Translate to the first point before the shoelace sum. LAZ coordinates are often
    # large UTM eastings/northings, and this avoids subtracting near-equal 1e12 terms.
    relative = np.asarray(xy, dtype=np.float64) - np.asarray(xy[0], dtype=np.float64)
    return float(0.5 * np.sum(
        relative[:, 0] * np.roll(relative[:, 1], -1)
        - relative[:, 1] * np.roll(relative[:, 0], -1),
        dtype=np.float64,
    ))


def _point_in_polygon(point: np.ndarray, polygon: np.ndarray) -> bool:
    """Ray-cast one XY point into a simple polygon."""
    x, y = float(point[0]), float(point[1])
    inside = False
    xj, yj = float(polygon[-1, 0]), float(polygon[-1, 1])
    for i in range(len(polygon)):
        xi, yi = float(polygon[i, 0]), float(polygon[i, 1])
        if (yi > y) != (yj > y):
            cross_x = (xj - xi) * (y - yi) / (yj - yi) + xi
            if x < cross_x:
                inside = not inside
        xj, yj = xi, yi
    return inside


def _ear_clip_ccw(loop_ids: list[int], vertices: np.ndarray, eps: float) -> list[list[int]] | None:
    """Triangulate a simple concave polygon. Returns CCW triangles or None on failure."""
    if len(loop_ids) < 3:
        return []
    xy = vertices[np.asarray(loop_ids, dtype=np.int64), :2]
    if _polygon_signed_area(xy) < 0:
        loop_ids = list(reversed(loop_ids))
        xy = xy[::-1].copy()
    if len(loop_ids) == 3:
        return [list(loop_ids)] if _cross2(xy[0], xy[1], xy[2]) > eps else None

    # Linked-list ear clipping. Only reflex vertices need to be tested against a
    # candidate ear; this is substantially faster than checking every vertex.
    n = len(loop_ids)
    prev = np.arange(n, dtype=np.int64) - 1
    prev[0] = n - 1
    nxt = np.arange(n, dtype=np.int64) + 1
    nxt[-1] = 0
    active = np.ones(n, dtype=bool)
    reflex = np.zeros(n, dtype=bool)

    def update_reflex(i: int) -> None:
        if not active[i]:
            reflex[i] = False
            return
        a, b, c = xy[prev[i]], xy[i], xy[nxt[i]]
        reflex[i] = _cross2(a, b, c) <= eps

    for i in range(n):
        update_reflex(i)

    triangles: list[list[int]] = []
    remaining = n
    cursor = 0
    failed_passes = 0
    while remaining > 3:
        if not active[cursor]:
            cursor = int(nxt[cursor])
            continue
        a_idx, b_idx, c_idx = int(prev[cursor]), int(cursor), int(nxt[cursor])
        a, b, c = xy[a_idx], xy[b_idx], xy[c_idx]
        convex = _cross2(a, b, c) > eps
        is_ear = convex
        if is_ear:
            lo = np.minimum(np.minimum(a, b), c) - 1e-12
            hi = np.maximum(np.maximum(a, b), c) + 1e-12
            for k in np.flatnonzero(reflex & active):
                kk = int(k)
                if kk in (a_idx, b_idx, c_idx):
                    continue
                p = xy[kk]
                if np.any(p < lo) or np.any(p > hi):
                    continue
                c1 = _cross2(a, b, p)
                c2 = _cross2(b, c, p)
                c3 = _cross2(c, a, p)
                # Include points on a proposed diagonal: clipping through such a
                # boundary point would leave a T-junction instead of a filled edge.
                if c1 >= -eps and c2 >= -eps and c3 >= -eps:
                    is_ear = False
                    break
        if is_ear:
            triangles.append([loop_ids[a_idx], loop_ids[b_idx], loop_ids[c_idx]])
            active[b_idx] = False
            nxt[a_idx] = c_idx
            prev[c_idx] = a_idx
            remaining -= 1
            update_reflex(a_idx)
            update_reflex(c_idx)
            cursor = c_idx
            failed_passes = 0
            continue
        cursor = int(nxt[cursor])
        failed_passes += 1
        if failed_passes > remaining * 2:
            return None

    last = np.flatnonzero(active)
    if len(last) == 3:
        a = int(last[0])
        b = int(nxt[a])
        c = int(nxt[b])
        if int(nxt[c]) != a:
            return None
        if _cross2(xy[a], xy[b], xy[c]) > eps:
            triangles.append([loop_ids[a], loop_ids[b], loop_ids[c]])
        else:
            return None
    return triangles if len(triangles) == n - 2 else None


def fill_interior_mesh_holes(mesh: Mesh,
                             outer_bounds_xy: Optional[tuple[float, float, float, float]] = None,
                             boundary_margin_m: float = 0.0) -> dict[str, int | float | str | list[float]]:
    """Fill every closed *interior* boundary loop in a 2.5D triangle mesh.

    The outer perimeter of each surface remains open. Faces are first oriented CCW
    in XY, making boundary loops around holes clockwise; this distinguishes actual
    interior holes from disconnected components' exterior outlines. Small triangular
    pinholes are filled with one triangle. Convex polygons are triangulated with a
    boundary fan (or an interior center when collinear boundary samples prevent a
    clean fan); concave polygons use ear clipping.

    This repairs surface holes, not watertight *solids*: vertical side walls and a
    bottom cap are intentionally not generated.
    """
    margin = float(boundary_margin_m)
    if not np.isfinite(margin) or margin < 0:
        raise ValueError("boundary_margin_m debe ser finito y no negativo.")
    if outer_bounds_xy is not None:
        if len(outer_bounds_xy) != 4:
            raise ValueError("outer_bounds_xy debe ser (xmin, ymin, xmax, ymax).")
        outer_bounds_xy = tuple(map(float, outer_bounds_xy))
        xmin, ymin, xmax, ymax = outer_bounds_xy
        if not np.isfinite(outer_bounds_xy).all() or xmax < xmin or ymax < ymin:
            raise ValueError("outer_bounds_xy no define límites XY válidos.")
    boundary_policy: dict[str, int | float | str | list[float]] = {
        "outer_boundary_policy": "keep_open_no_edge_caps_or_side_walls",
        "source_tile_bounds_xy": (list(outer_bounds_xy) if outer_bounds_xy is not None else []),
        "source_tile_edge_margin_m": margin,
    }
    if mesh.faces is None or len(mesh.faces) == 0 or len(mesh.vertices) < 3:
        return {"enabled": True, "boundary_loops_detected": 0, "interior_holes_filled": 0,
                "triangles_added": 0, "vertices_added": 0, "method": "oriented_boundary_loop_fill_v3",
                **boundary_policy}

    vertices = np.asarray(mesh.vertices, dtype=np.float64)
    faces = np.asarray(mesh.faces, dtype=np.uint32)
    face_count = len(faces)
    n_vertices = len(vertices)

    # Normalize face winding so a normal surface has consistent boundary direction.
    f32 = np.asarray(mesh.faces, dtype=np.uint32)
    # Keep temporary coordinate arrays chunked: grid mode can contain millions of faces.
    chunk_faces = 250_000
    for start in range(0, face_count, chunk_faces):
        stop = min(face_count, start + chunk_faces)
        fc = f32[start:stop]
        p0 = vertices[fc[:, 0], :2]
        p1 = vertices[fc[:, 1], :2]
        p2 = vertices[fc[:, 2], :2]
        cross = ((p1[:, 0] - p0[:, 0]) * (p2[:, 1] - p0[:, 1])
                 - (p1[:, 1] - p0[:, 1]) * (p2[:, 0] - p0[:, 0]))
        negative = cross < 0.0
        if np.any(negative):
            tmp = fc[negative, 1].copy()
            fc[negative, 1] = fc[negative, 2]
            fc[negative, 2] = tmp
    mesh.faces = f32

    # Encode undirected edges into one integer, sort in-place, and detect edges that
    # occur exactly once. This avoids a large (3F,2) unique-array allocation.
    f = np.asarray(mesh.faces, dtype=np.uint32)
    keys = np.empty(face_count * 3, dtype=np.int64)
    for edge_i, (col_a, col_b) in enumerate(((0, 1), (1, 2), (2, 0))):
        lo_out = edge_i * face_count
        for start in range(0, face_count, chunk_faces):
            stop = min(face_count, start + chunk_faces)
            a = f[start:stop, col_a].astype(np.int64, copy=False)
            b = f[start:stop, col_b].astype(np.int64, copy=False)
            lo, hi = np.minimum(a, b), np.maximum(a, b)
            keys[lo_out + start:lo_out + stop] = lo * n_vertices + hi
    keys.sort()
    singleton = np.ones(len(keys), dtype=bool)
    if len(keys) > 1:
        singleton[1:] &= keys[1:] != keys[:-1]
        singleton[:-1] &= keys[:-1] != keys[1:]
    boundary_keys = keys[singleton]
    del keys, singleton
    if not len(boundary_keys):
        return {"enabled": True, "boundary_loops_detected": 0, "interior_holes_filled": 0,
                "triangles_added": 0, "vertices_added": 0, "method": "oriented_boundary_loop_fill_v3",
                **boundary_policy}

    # Recover the directed version of each boundary edge. Processing face chunks
    # bounds temporary memory even for multi-million-triangle grid meshes.
    boundary_edges = np.empty((len(boundary_keys), 2), dtype=np.int64)
    edge_found = np.zeros(len(boundary_keys), dtype=bool)
    for start in range(0, face_count, chunk_faces):
        stop = min(face_count, start + chunk_faces)
        fc = f[start:stop]
        for col_a, col_b in ((0, 1), (1, 2), (2, 0)):
            a = fc[:, col_a].astype(np.int64, copy=False)
            b = fc[:, col_b].astype(np.int64, copy=False)
            lo, hi = np.minimum(a, b), np.maximum(a, b)
            ek = lo * n_vertices + hi
            at = np.searchsorted(boundary_keys, ek)
            valid_at = at < len(boundary_keys)
            hit = np.zeros(len(ek), dtype=bool)
            hit[valid_at] = boundary_keys[at[valid_at]] == ek[valid_at]
            if np.any(hit):
                indices = at[hit]
                boundary_edges[indices, 0] = a[hit]
                boundary_edges[indices, 1] = b[hit]
                edge_found[indices] = True
    boundary_edges = boundary_edges[edge_found]

    outgoing: dict[int, list[int]] = {}
    for edge_i, (a, _) in enumerate(boundary_edges):
        outgoing.setdefault(int(a), []).append(edge_i)
    visited = np.zeros(len(boundary_edges), dtype=bool)
    loops: list[list[int]] = []
    for seed in range(len(boundary_edges)):
        if visited[seed]:
            continue
        start_vertex = int(boundary_edges[seed, 0])
        current_edge = seed
        loop = [start_vertex]
        seen_vertices = {start_vertex}
        closed = False
        for _ in range(len(boundary_edges) + 1):
            if visited[current_edge]:
                break
            visited[current_edge] = True
            next_vertex = int(boundary_edges[current_edge, 1])
            if next_vertex == start_vertex:
                closed = True
                break
            if next_vertex in seen_vertices:
                break
            loop.append(next_vertex)
            seen_vertices.add(next_vertex)
            candidates = outgoing.get(next_vertex, [])
            if len(candidates) != 1:
                break
            current_edge = candidates[0]
        if closed and len(loop) >= 3:
            area = _polygon_signed_area(vertices[np.asarray(loop, dtype=np.int64), :2])
            if area < -1e-12:
                loops.append(loop)  # clockwise boundary = an interior hole

    if not loops:
        return {"enabled": True, "boundary_loops_detected": 0, "interior_holes_filled": 0,
                "triangles_added": 0, "vertices_added": 0, "method": "oriented_boundary_loop_fill_v3",
                **boundary_policy}

    added_vertices: list[np.ndarray] = []
    added_colors: list[np.ndarray] = []
    added_faces: list[np.ndarray] = []
    filled_holes = 0
    fallback_triangulations = 0
    skipped_outer_boundary_loops = 0
    skipped_unsafe_loops = 0
    original_colors = np.asarray(mesh.colors, dtype=np.uint8)
    mesh_lo = np.min(vertices[:, :2], axis=0)
    mesh_hi = np.max(vertices[:, :2], axis=0)
    if outer_bounds_xy is None:
        tile_lo, tile_hi = mesh_lo, mesh_hi
    else:
        tile_lo = np.array([outer_bounds_xy[0], outer_bounds_xy[1]], dtype=np.float64)
        tile_hi = np.array([outer_bounds_xy[2], outer_bounds_xy[3]], dtype=np.float64)
    scale_xy = float(max(np.max(tile_hi - tile_lo), np.max(mesh_hi - mesh_lo), 1.0))
    eps = max(scale_xy * scale_xy * 1e-12, 1e-14)
    # Do not cap the tile perimeter or a loop that tracks along its near-edge band.
    # A classification can be inset from the full LAS footprint; using only the
    # selected mesh bbox could mistake that cut for an interior void and create a
    # large, sloped cap. A true interior hole close to an edge is conservatively
    # left open only when the loop actually runs parallel to that edge.
    boundary_tol = max(scale_xy * 1e-8, 1e-6)
    edge_band = max(boundary_tol, margin)

    def loop_attaches_to_tile_edge(loop_xy: np.ndarray) -> bool:
        # Exact contact with the mesh or source footprint is always exterior.
        exact_edges = ((np.abs(loop_xy[:, 0] - tile_lo[0]) <= boundary_tol) |
                       (np.abs(loop_xy[:, 0] - tile_hi[0]) <= boundary_tol) |
                       (np.abs(loop_xy[:, 1] - tile_lo[1]) <= boundary_tol) |
                       (np.abs(loop_xy[:, 1] - tile_hi[1]) <= boundary_tol) |
                       (np.abs(loop_xy[:, 0] - mesh_lo[0]) <= boundary_tol) |
                       (np.abs(loop_xy[:, 0] - mesh_hi[0]) <= boundary_tol) |
                       (np.abs(loop_xy[:, 1] - mesh_lo[1]) <= boundary_tol) |
                       (np.abs(loop_xy[:, 1] - mesh_hi[1]) <= boundary_tol))
        if np.any(exact_edges):
            return True
        if edge_band <= boundary_tol:
            return False
        following = np.roll(loop_xy, -1, axis=0)
        along_threshold = max(boundary_tol, edge_band * 0.25)
        for axis, edge_values in ((0, (tile_lo[0], tile_hi[0])),
                                  (1, (tile_lo[1], tile_hi[1]))):
            other = 1 - axis
            segment_length = np.abs(following[:, other] - loop_xy[:, other])
            for edge_value in edge_values:
                near_a = np.abs(loop_xy[:, axis] - edge_value) <= edge_band
                near_b = np.abs(following[:, axis] - edge_value) <= edge_band
                if np.any(near_a & near_b & (segment_length >= along_threshold)):
                    return True
        return False

    for raw_loop in loops:
        loop_ids = list(raw_loop)
        xy = vertices[np.asarray(loop_ids, dtype=np.int64), :2]
        if loop_attaches_to_tile_edge(xy):
            skipped_outer_boundary_loops += 1
            continue
        area = _polygon_signed_area(xy)
        if area < 0:
            loop_ids.reverse()
            xy = xy[::-1].copy()
        if len(loop_ids) < 3 or abs(_polygon_signed_area(xy)) <= eps:
            continue

        n = len(loop_ids)
        crosses = np.array([_cross2(xy[i - 1], xy[i], xy[(i + 1) % n]) for i in range(n)])
        convex = bool(np.all(crosses >= -eps))
        new_vertex: np.ndarray | None = None
        new_color: np.ndarray | None = None
        fill_faces: list[list[int]] | None = None

        if n == 3:
            fill_faces = [loop_ids]
        elif convex:
            # Use a minimal boundary fan when no triangle is degenerate.
            fan = [[loop_ids[0], loop_ids[i], loop_ids[i + 1]] for i in range(1, n - 1)]
            fan_ok = True
            for tri_ids in fan:
                txy = vertices[np.asarray(tri_ids, dtype=np.int64), :2]
                if _cross2(txy[0], txy[1], txy[2]) <= eps:
                    fan_ok = False
                    break
            if fan_ok:
                fill_faces = fan
            else:
                # Collinear boundary samples make a corner fan degenerate; a center
                # fan is valid for every non-degenerate convex polygon.
                center_xy = np.mean(xy, axis=0)
                centered_xy = xy - center_xy
                design = np.column_stack((centered_xy, np.ones(n, dtype=np.float64)))
                z_fit = np.linalg.lstsq(design, vertices[np.asarray(loop_ids), 2], rcond=None)[0]
                new_vertex = np.array([center_xy[0], center_xy[1], z_fit[2]], dtype=np.float64)
                new_color = np.rint(np.mean(original_colors[np.asarray(loop_ids)], axis=0)).clip(0, 255).astype(np.uint8)
                center_idx = n_vertices + len(added_vertices)
                fill_faces = [[center_idx, loop_ids[i], loop_ids[(i + 1) % n]] for i in range(n)]
        else:
            fill_faces = _ear_clip_ccw(loop_ids, vertices, eps)
            if fill_faces is None:
                # A center fan is used only if the polygon is star-shaped with respect
                # to its mean point; otherwise skip safely rather than emitting faces
                # outside a concavity. A skipped case is reported in metadata.
                center_xy = np.mean(xy, axis=0)
                center_inside = _point_in_polygon(center_xy, xy)
                fractions = np.array([0.25, 0.5, 0.75], dtype=np.float64)
                probes = center_xy[None, None, :] + fractions[None, :, None] * (xy[:, None, :] - center_xy[None, None, :])
                star_visible = center_inside and all(
                    _point_in_polygon(point, xy) for point in probes.reshape(-1, 2)
                )
                if star_visible:
                    centered_xy = xy - center_xy
                    design = np.column_stack((centered_xy, np.ones(n, dtype=np.float64)))
                    z_fit = np.linalg.lstsq(design, vertices[np.asarray(loop_ids), 2], rcond=None)[0]
                    new_vertex = np.array([center_xy[0], center_xy[1], z_fit[2]], dtype=np.float64)
                    new_color = np.rint(np.mean(original_colors[np.asarray(loop_ids)], axis=0)).clip(0, 255).astype(np.uint8)
                    center_idx = n_vertices + len(added_vertices)
                    fill_faces = [[center_idx, loop_ids[i], loop_ids[(i + 1) % n]] for i in range(n)]
                else:
                    # Do not fan-triangulate a boundary that failed both ear clipping
                    # and the star-shaped test: that can cross concavities and create
                    # large artificial panels. Keep the loop open and report it for
                    # diagnosis rather than silently inventing geometry.
                    skipped_unsafe_loops += 1
                    continue

        if new_vertex is not None:
            added_vertices.append(new_vertex)
            added_colors.append(new_color if new_color is not None else np.zeros(3, dtype=np.uint8))
        if fill_faces:
            arr = np.asarray(fill_faces, dtype=np.uint32)
            # Enforce upward-facing XY normals for inserted triangles.
            if np.max(arr) >= n_vertices:
                combined_for_orientation = np.vstack((vertices, *added_vertices))
                tri_xyz = combined_for_orientation[arr, :2]
            else:
                tri_xyz = vertices[arr, :2]
            p0, p1, p2 = tri_xyz[:, 0], tri_xyz[:, 1], tri_xyz[:, 2]
            cross_arr = ((p1[:, 0] - p0[:, 0]) * (p2[:, 1] - p0[:, 1])
                         - (p1[:, 1] - p0[:, 1]) * (p2[:, 0] - p0[:, 0]))
            negative_arr = cross_arr < 0
            if np.any(negative_arr):
                tmp = arr[negative_arr, 1].copy()
                arr[negative_arr, 1] = arr[negative_arr, 2]
                arr[negative_arr, 2] = tmp
            added_faces.append(arr)
            filled_holes += 1

    vertices_added = len(added_vertices)
    triangles_added = int(sum(len(f) for f in added_faces))
    if vertices_added:
        mesh.vertices = np.vstack((vertices, np.asarray(added_vertices, dtype=np.float64)))
        mesh.colors = np.vstack((original_colors, np.asarray(added_colors, dtype=np.uint8)))
    if triangles_added:
        mesh.faces = np.vstack((np.asarray(mesh.faces, dtype=np.uint32), *added_faces)).astype(np.uint32, copy=False)

    if isinstance(mesh.simplification, dict):
        mesh.simplification["vertices_before_hole_repair"] = int(n_vertices)
        mesh.simplification["vertices_after"] = int(len(mesh.vertices))
        mesh.simplification["faces_before_hole_repair"] = int(face_count)
        mesh.simplification["faces_after"] = int(len(mesh.faces))
        baseline_faces = mesh.simplification.get("faces_before_filter", mesh.simplification.get("faces_before"))
        if baseline_faces:
            mesh.simplification["face_reduction_percent"] = float(max(0.0, 100.0 * (1.0 - len(mesh.faces) / baseline_faces)))

    return {
        "enabled": True, "boundary_loops_detected": int(len(loops)),
        "interior_holes_filled": int(filled_holes), "triangles_added": triangles_added,
        "vertices_added": int(vertices_added), "fallback_triangulations": int(fallback_triangulations),
        "outer_boundary_loops_skipped": int(skipped_outer_boundary_loops),
        "unsafe_loops_skipped": int(skipped_unsafe_loops),
        "outer_boundary_tolerance_xy": float(boundary_tol),
        "outer_boundary_margin_m": float(edge_band),
        "method": "oriented_boundary_loop_fill_v3",
        "guarantee_scope": "closed interior loops away from source tile-edge safety band are interpolated; outer edges stay open",
        **boundary_policy,
    }


def _mesh_boundary_edges(mesh: Mesh) -> np.ndarray:
    """Return undirected boundary edges (each used by exactly one triangle)."""
    faces = np.asarray(mesh.faces, dtype=np.int64)
    if len(faces) == 0:
        return np.empty((0, 2), dtype=np.int64)
    n_vertices = len(mesh.vertices)
    keys = np.empty(len(faces) * 3, dtype=np.int64)
    for edge_i, (ca, cb) in enumerate(((0, 1), (1, 2), (2, 0))):
        start = edge_i * len(faces)
        a, b = faces[:, ca], faces[:, cb]
        keys[start:start + len(faces)] = np.minimum(a, b) * n_vertices + np.maximum(a, b)
    keys.sort()
    singleton = np.ones(len(keys), dtype=bool)
    if len(keys) > 1:
        singleton[1:] &= keys[1:] != keys[:-1]
        singleton[:-1] &= keys[:-1] != keys[1:]
    boundary_keys = keys[singleton]
    if not len(boundary_keys):
        return np.empty((0, 2), dtype=np.int64)
    return np.column_stack((boundary_keys // n_vertices, boundary_keys % n_vertices)).astype(np.int64)


def _empty_tile_edge_profiles() -> dict[str, dict[str, int | float | None]]:
    return {
        side: {"boundary_edge_segments": 0, "boundary_vertices": 0,
               "coordinate_min": None, "coordinate_max": None,
               "z_min_m": None, "z_max_m": None, "z_range_m": None,
               "max_abs_z_step_m": None, "p95_abs_z_step_m": None}
        for side in ("west", "east", "south", "north")
    }




def remove_edge_faldon_faces(mesh: Mesh,
                             outer_bounds_xy: tuple[float, float, float, float] | None = None,
                             edge_band_m: float = 1.0,
                             max_normal_deviation_deg: float = 75.0,
                             enabled: bool = True) -> dict:
    """Remove edge-band faces whose normals are nearly perpendicular to the
    dominant mean surface normal. This targets skirt/faldon triangles without
    deleting similarly steep faces in the interior.

    Face normals are oriented consistently upward where possible. The reference
    normal is an area-weighted mean of non-edge, reasonably upward-facing faces,
    so the suspected faldon does not dominate its own reference frame.
    """
    faces = np.asarray(mesh.faces, dtype=np.int64)
    vertices = np.asarray(mesh.vertices, dtype=np.float64)
    report = {
        "method": "edge_band_mean_normal_perpendicular_filter_v1",
        "enabled": bool(enabled),
        "input_faces": int(len(faces)),
        "removed_faces": 0,
        "remaining_faces": int(len(faces)),
        "edge_band_m": float(edge_band_m),
        "max_normal_deviation_deg": float(max_normal_deviation_deg),
        "reference_normal": None,
        "candidate_edge_faces": 0,
        "perpendicular_edge_faces": 0,
        "status": "not_applied",
    }
    if not enabled:
        report["status"] = "disabled"
        return report
    if len(faces) == 0 or len(vertices) == 0:
        report["status"] = "empty_mesh"
        return report
    if not np.isfinite(edge_band_m) or edge_band_m < 0:
        raise ValueError("edge_band_m debe ser finito y no negativo.")
    if not np.isfinite(max_normal_deviation_deg) or not (0.0 < max_normal_deviation_deg < 90.0):
        raise ValueError("max_normal_deviation_deg debe estar entre 0 y 90 grados.")

    tri = vertices[faces]
    cross = np.cross(tri[:, 1] - tri[:, 0], tri[:, 2] - tri[:, 0])
    double_area = np.linalg.norm(cross, axis=1)
    valid = np.isfinite(double_area) & (double_area > 1e-12)
    normals = np.zeros_like(cross, dtype=np.float64)
    normals[valid] = cross[valid] / double_area[valid, None]
    # Winding can vary between mesh builders; orient normals upward to make the
    # mean stable. The absolute dot test below remains winding-independent.
    flip = normals[:, 2] < 0
    normals[flip] *= -1.0

    if outer_bounds_xy is None:
        xmin, ymin = np.min(vertices[:, :2], axis=0)
        xmax, ymax = np.max(vertices[:, :2], axis=0)
    else:
        xmin, ymin, xmax, ymax = map(float, outer_bounds_xy)
    vertex_xy = vertices[:, :2]
    near_vertex = (
        (np.abs(vertex_xy[:, 0] - xmin) <= edge_band_m) |
        (np.abs(vertex_xy[:, 0] - xmax) <= edge_band_m) |
        (np.abs(vertex_xy[:, 1] - ymin) <= edge_band_m) |
        (np.abs(vertex_xy[:, 1] - ymax) <= edge_band_m)
    )
    edge_face = np.any(near_vertex[faces], axis=1)
    report["candidate_edge_faces"] = int(np.count_nonzero(edge_face & valid))

    # Use interior, mostly upward-facing faces to estimate the typical surface
    # orientation. If too few exist, fall back to all valid faces.
    reference_mask = valid & ~edge_face & (normals[:, 2] >= 0.5)
    if np.count_nonzero(reference_mask) < 3:
        reference_mask = valid & (normals[:, 2] >= 0.5)
    if not np.any(reference_mask):
        reference_mask = valid
    weights = double_area[reference_mask]
    mean_normal = np.sum(normals[reference_mask] * weights[:, None], axis=0)
    mean_length = float(np.linalg.norm(mean_normal))
    if not np.isfinite(mean_length) or mean_length <= 1e-12:
        report["status"] = "reference_normal_undefined"
        return report
    mean_normal /= mean_length
    report["reference_normal"] = [float(v) for v in mean_normal]

    threshold = float(np.cos(np.deg2rad(max_normal_deviation_deg)))
    alignment = np.abs(normals @ mean_normal)
    remove = edge_face & valid & (alignment < threshold)
    # Do not let degenerate faces be removed by this targeted filter; their
    # handling belongs to the triangulation validity checks.
    removed = int(np.count_nonzero(remove))
    report["perpendicular_edge_faces"] = removed
    if removed:
        mesh.faces = np.asarray(faces[~remove], dtype=np.uint32)
    report["removed_faces"] = removed
    report["remaining_faces"] = int(len(mesh.faces))
    report["status"] = "faces_removed" if removed else "no_matching_faces"
    return report


def mesh_topology_diagnostics(mesh: Mesh,
                              outer_bounds_xy: Optional[tuple[float, float, float, float]] = None,
                              boundary_margin_m: float = 0.0) -> dict[str, object]:
    """Report topology and per-side profiles against the original tile footprint.

    The optional bounds are ``(xmin, ymin, xmax, ymax)`` from the complete source
    LAS/LAZ header, not just the selected classification. A nonzero margin reports
    boundary edges near the tile edge even if class filtering left their vertices a
    little inset. Diagnostics never modify geometry or create side walls.
    """
    vertices = np.asarray(mesh.vertices, dtype=np.float64)
    margin = float(boundary_margin_m)
    if not np.isfinite(margin) or margin < 0:
        raise ValueError("boundary_margin_m debe ser finito y no negativo.")
    if outer_bounds_xy is not None:
        if len(outer_bounds_xy) != 4:
            raise ValueError("outer_bounds_xy debe ser (xmin, ymin, xmax, ymax).")
        outer_bounds_xy = tuple(map(float, outer_bounds_xy))
        xmin, ymin, xmax, ymax = outer_bounds_xy
        if not np.isfinite(outer_bounds_xy).all() or xmax < xmin or ymax < ymin:
            raise ValueError("outer_bounds_xy no define límites XY válidos.")
        lo, hi = np.array([xmin, ymin]), np.array([xmax, ymax])
        bounds_source = "source_tile_header"
        bounds_report = [float(v) for v in outer_bounds_xy]
    else:
        lo = hi = None
        bounds_source = "mesh_xy_envelope"
        bounds_report = []
    boundary = _mesh_boundary_edges(mesh)
    if len(vertices) == 0 or len(boundary) == 0:
        return {"faces": int(len(mesh.faces)), "boundary_edges": int(len(boundary)),
                "boundary_vertices": int(np.unique(boundary).size) if len(boundary) else 0,
                "boundary_vertices_on_xy_envelope": 0, "boundary_vertices_near_tile_envelope": 0,
                "boundary_edges_on_tile_envelope": 0, "boundary_edges_near_tile_envelope": 0,
                "boundary_edges_not_on_axis_envelope": int(len(boundary)),
                "boundary_edges_large_z_jump": 0,
                "max_boundary_edge_dz_m": 0.0 if len(boundary) == 0 else None,
                "boundary_edge_p95_dz_m": 0.0 if len(boundary) == 0 else None,
                "xy_envelope_tolerance_m": None, "tile_edge_margin_m": margin,
                "tile_bounds_source": bounds_source, "tile_bounds_xy": bounds_report,
                "tile_edge_profiles": _empty_tile_edge_profiles()}

    xy = vertices[:, :2]
    mesh_lo = np.min(xy, axis=0)
    mesh_hi = np.max(xy, axis=0)
    if outer_bounds_xy is None:
        lo, hi = mesh_lo, mesh_hi
    span = max(float(np.max(hi - lo)), float(np.max(mesh_hi - mesh_lo)), 1.0)
    tol = max(span * 1e-8, 1e-6)
    edge_tol = max(tol, margin)
    bverts = np.unique(boundary.reshape(-1))
    bxy = xy[bverts]
    on_envelope = ((np.abs(bxy[:, 0] - lo[0]) <= edge_tol) |
                   (np.abs(bxy[:, 0] - hi[0]) <= edge_tol) |
                   (np.abs(bxy[:, 1] - lo[1]) <= edge_tol) |
                   (np.abs(bxy[:, 1] - hi[1]) <= edge_tol))

    a, b = boundary[:, 0], boundary[:, 1]
    pa, pb = xy[a], xy[b]
    za, zb = vertices[a, 2], vertices[b, 2]
    dz = np.abs(za - zb)
    west = (np.abs(pa[:, 0] - lo[0]) <= edge_tol) & (np.abs(pb[:, 0] - lo[0]) <= edge_tol)
    east = (np.abs(pa[:, 0] - hi[0]) <= edge_tol) & (np.abs(pb[:, 0] - hi[0]) <= edge_tol)
    south = (np.abs(pa[:, 1] - lo[1]) <= edge_tol) & (np.abs(pb[:, 1] - lo[1]) <= edge_tol)
    north = (np.abs(pa[:, 1] - hi[1]) <= edge_tol) & (np.abs(pb[:, 1] - hi[1]) <= edge_tol)
    side_masks = {"west": west, "east": east, "south": south, "north": north}
    on_tile_edge = west | east | south | north
    side_profiles: dict[str, dict[str, int | float | None]] = {}
    for side, mask in side_masks.items():
        if not np.any(mask):
            side_profiles[side] = _empty_tile_edge_profiles()[side]
            continue
        ids = np.unique(boundary[mask].reshape(-1))
        coordinate_axis = 1 if side in ("west", "east") else 0
        coordinate = vertices[ids, coordinate_axis]
        z_profile = vertices[ids, 2]
        edge_dz = dz[mask]
        side_profiles[side] = {
            "boundary_edge_segments": int(np.count_nonzero(mask)),
            "boundary_vertices": int(len(ids)),
            "coordinate_min": float(np.min(coordinate)),
            "coordinate_max": float(np.max(coordinate)),
            "z_min_m": float(np.min(z_profile)),
            "z_max_m": float(np.max(z_profile)),
            "z_range_m": float(np.ptp(z_profile)),
            "max_abs_z_step_m": float(np.max(edge_dz)) if len(edge_dz) else 0.0,
            "p95_abs_z_step_m": float(np.percentile(edge_dz, 95)) if len(edge_dz) else 0.0,
        }

    threshold = max(1.0, float(np.ptp(vertices[:, 2])) * 0.1)
    return {"faces": int(len(mesh.faces)), "boundary_edges": int(len(boundary)),
            "boundary_vertices": int(len(bverts)),
            "boundary_vertices_on_xy_envelope": int(np.count_nonzero(on_envelope)),
            "boundary_vertices_near_tile_envelope": int(np.count_nonzero(on_envelope)),
            "boundary_edges_on_tile_envelope": int(np.count_nonzero(on_tile_edge)),
            "boundary_edges_near_tile_envelope": int(np.count_nonzero(on_tile_edge)),
            "boundary_edges_not_on_axis_envelope": int(np.count_nonzero(~on_tile_edge)),
            "boundary_edges_large_z_jump": int(np.count_nonzero(dz > threshold)),
            "max_boundary_edge_dz_m": float(np.max(dz)) if len(dz) else 0.0,
            "boundary_edge_p95_dz_m": float(np.percentile(dz, 95)) if len(dz) else 0.0,
            "large_z_jump_threshold_m": float(threshold),
            "xy_envelope_tolerance_m": float(tol),
            "tile_edge_margin_m": float(margin),
            "tile_bounds_source": bounds_source,
            "tile_bounds_xy": [float(lo[0]), float(lo[1]), float(hi[0]), float(hi[1])],
            "tile_edge_profiles": side_profiles}


def compare_adjacent_tile_edges(mesh_a: Mesh, mesh_b: Mesh,
                                side_a: str = "east", side_b: str = "west",
                                coordinate_tolerance: Optional[float] = None,
                                bounds_a: Optional[tuple[float, float, float, float]] = None,
                                bounds_b: Optional[tuple[float, float, float, float]] = None) -> dict[str, object]:
    """Compare interpolated Z profiles along two neighboring open mesh edges.

    The meshes remain separate; this routine measures seam consistency but does not
    weld vertices or create side faces. Side names are west/east/south/north. Optional
    bounds use each source tile's ``(xmin, ymin, xmax, ymax)`` rather than the possibly
    inset mesh bounds. ``coordinate_tolerance`` is the tolerance in metres used to
    find edge vertices near the requested source side.
    """
    valid_sides = {"west", "east", "south", "north"}
    if side_a not in valid_sides or side_b not in valid_sides:
        raise ValueError("Los lados deben ser west, east, south o north.")

    def profile(mesh: Mesh, side: str,
                bounds: Optional[tuple[float, float, float, float]]) -> tuple[np.ndarray, np.ndarray]:
        vertices = np.asarray(mesh.vertices, dtype=np.float64)
        if len(vertices) == 0:
            return np.empty(0), np.empty(0)
        edges = _mesh_boundary_edges(mesh)
        if len(edges) == 0:
            return np.empty(0), np.empty(0)
        xy = vertices[:, :2]
        mesh_lo, mesh_hi = np.min(xy, axis=0), np.max(xy, axis=0)
        if bounds is None:
            lo, hi = mesh_lo, mesh_hi
        else:
            if len(bounds) != 4:
                raise ValueError("Los límites de cada tile deben ser (xmin, ymin, xmax, ymax).")
            bxmin, bymin, bxmax, bymax = map(float, bounds)
            if not np.isfinite(bounds).all() or bxmax < bxmin or bymax < bymin:
                raise ValueError("Los límites del tile no son válidos.")
            lo, hi = np.array([bxmin, bymin]), np.array([bxmax, bymax])
        span = max(float(np.max(hi - lo)), float(np.max(mesh_hi - mesh_lo)), 1.0)
        tol = (max(span * 1e-8, 1e-6) if coordinate_tolerance is None
               else max(float(coordinate_tolerance), 0.0))
        a, b = edges[:, 0], edges[:, 1]
        if side == "west":
            target = lo[0]
            mask = (np.abs(xy[a, 0] - target) <= tol) & (np.abs(xy[b, 0] - target) <= tol)
            axis = 1
        elif side == "east":
            target = hi[0]
            mask = (np.abs(xy[a, 0] - target) <= tol) & (np.abs(xy[b, 0] - target) <= tol)
            axis = 1
        elif side == "south":
            target = lo[1]
            mask = (np.abs(xy[a, 1] - target) <= tol) & (np.abs(xy[b, 1] - target) <= tol)
            axis = 0
        else:
            target = hi[1]
            mask = (np.abs(xy[a, 1] - target) <= tol) & (np.abs(xy[b, 1] - target) <= tol)
            axis = 0
        if not np.any(mask):
            return np.empty(0), np.empty(0)
        ids = np.unique(edges[mask].reshape(-1))
        q = vertices[ids, axis]
        z = vertices[ids, 2]
        order = np.argsort(q, kind="mergesort")
        q, z = q[order], z[order]
        uq, inverse = np.unique(q, return_inverse=True)
        if len(uq) != len(q):
            zsum = np.bincount(inverse, weights=z)
            zcount = np.bincount(inverse)
            z = zsum / np.maximum(zcount, 1)
            q = uq
        return q, z

    qa, za = profile(mesh_a, side_a, bounds_a)
    qb, zb = profile(mesh_b, side_b, bounds_b)
    empty = {"status": "insufficient_edge_profile", "sample_count": 0,
             "overlap_length_m": 0.0, "max_abs_z_difference_m": None,
             "p95_abs_z_difference_m": None, "mean_abs_z_difference_m": None,
             "side_a": side_a, "side_b": side_b}
    if len(qa) < 2 or len(qb) < 2:
        return empty
    qmin = max(float(qa[0]), float(qb[0]))
    qmax = min(float(qa[-1]), float(qb[-1]))
    if qmax < qmin:
        return {**empty, "status": "no_edge_overlap"}
    sample_q = np.unique(np.concatenate((qa[(qa >= qmin) & (qa <= qmax)],
                                        qb[(qb >= qmin) & (qb <= qmax)],
                                        np.array([qmin, qmax]))))
    if len(sample_q) > 100_000:
        selected = np.linspace(0, len(sample_q) - 1, 100_000, dtype=np.int64)
        sample_q = sample_q[selected]
    za_interp = np.interp(sample_q, qa, za)
    zb_interp = np.interp(sample_q, qb, zb)
    delta = np.abs(za_interp - zb_interp)
    return {"status": "ok", "sample_count": int(len(delta)),
            "overlap_length_m": float(max(0.0, qmax - qmin)),
            "max_abs_z_difference_m": float(np.max(delta)),
            "p95_abs_z_difference_m": float(np.percentile(delta, 95)),
            "mean_abs_z_difference_m": float(np.mean(delta)),
            "side_a": side_a, "side_b": side_b}


def class_palette(classes: np.ndarray) -> np.ndarray:
    """Readable LAS classification palette; unknown classes get deterministic colors."""
    c = np.asarray(classes, dtype=np.uint8)
    palette = np.array([
        [180, 180, 180],  # 0 never classified
        [155, 155, 155],  # 1 unclassified
        [150, 112, 72],   # 2 ground
        [160, 210, 105],  # 3 low vegetation
        [75, 170, 80],    # 4 medium vegetation
        [20, 115, 48],    # 5 high vegetation
        [210, 65, 55],    # 6 building
        [235, 0, 235],    # 7 low point/noise
        [220, 180, 40],   # 8 key point / reserved
        [35, 115, 235],   # 9 water
        [180, 180, 180],  # 10 rail / reserved
        [90, 90, 90],     # 11 road surface
        [245, 125, 35],   # 12 overlap
        [220, 220, 30],   # 13 wire guard
        [150, 80, 190],   # 14 conductor
        [130, 75, 40],    # 15 transmission tower
        [220, 150, 190],  # 16 wire-structure connector
        [140, 120, 100],  # 17 bridge deck
        [255, 0, 100],    # 18 high noise
    ], dtype=np.uint8)
    out = np.empty((len(c), 3), dtype=np.uint8)
    known = c < len(palette)
    out[known] = palette[c[known]]
    if np.any(~known):
        u = c[~known].astype(np.uint32)
        out[~known, 0] = ((u * 73 + 53) % 206 + 25).astype(np.uint8)
        out[~known, 1] = ((u * 151 + 97) % 206 + 25).astype(np.uint8)
        out[~known, 2] = ((u * 199 + 19) % 206 + 25).astype(np.uint8)
    return out


def rgb16_to_rgb8(rgb: Optional[np.ndarray], n: int, intensity: np.ndarray,
                  classification: np.ndarray, z: np.ndarray, color_by: str,
                  intensity_low: float = 0, intensity_high: float = 65535,
                  z_low: Optional[float] = None, z_high: Optional[float] = None,
                  nir: Optional[np.ndarray] = None, nir_low: float = 0,
                  nir_high: float = 65535) -> np.ndarray:
    if color_by == "rgb" and rgb is not None:
        a = np.asarray(rgb, dtype=np.uint16)
        # LAS RGB is normally stored normalized to 16 bits, including 8-bit imagery * 256.
        mx = int(a.max()) if a.size else 0
        if mx <= 255:
            return a.astype(np.uint8)
        return (a >> 8).astype(np.uint8)
    if color_by == "classification":
        return class_palette(classification)
    if color_by == "height":
        lo = float(np.min(z)) if z_low is None and len(z) else float(z_low or 0)
        hi = float(np.max(z)) if z_high is None and len(z) else float(z_high or 1)
        t = np.clip((np.asarray(z, dtype=np.float64) - lo) / max(hi - lo, 1e-9), 0, 1)
        # Blue -> cyan -> yellow -> red elevation ramp.
        stops = np.array([[35, 55, 180], [30, 190, 210], [230, 220, 55], [190, 35, 25]], dtype=np.float64)
        q = t * (len(stops) - 1)
        i = np.minimum(q.astype(np.int32), len(stops) - 2)
        frac = (q - i)[:, None]
        return np.rint(stops[i] * (1 - frac) + stops[i + 1] * frac).astype(np.uint8)
    # intensity mode, and fallback if RGB was not present.
    if color_by not in ("rgb", "intensity", "nir"):
        raise ValueError(f"color_by no reconocido: {color_by}")
    if color_by == "nir" and nir is not None:
        i = np.asarray(nir, dtype=np.float64)
        low, high = nir_low, nir_high
    else:
        i = np.asarray(intensity, dtype=np.float64)
        low, high = intensity_low, intensity_high
    t = np.clip((i - low) / max(high - low, 1), 0, 1)
    grey = np.rint(t * 255).astype(np.uint8)
    return np.repeat(grey.reshape(-1, 1), 3, axis=1)


def histogram_percentile(hist: np.ndarray, percentile: float) -> float:
    total = int(hist.sum())
    if total == 0:
        return 0.0
    target = max(0, min(total - 1, int(round((percentile / 100.0) * (total - 1)))))
    return float(np.searchsorted(np.cumsum(hist), target + 1))


def _coarse_patch_error(grid: np.ndarray, r0: int, r1: int,
                        c0: int, c1: int) -> float:
    """Maximum vertex residual from the two-triangle corner approximation of a patch."""
    h, w = r1 - r0, c1 - c0
    if h < 1 or w < 1:
        return 0.0
    za = float(grid[r0, c0])
    zb = float(grid[r0, c1])
    zc = float(grid[r1, c0])
    zd = float(grid[r1, c1])
    fr = np.arange(h + 1, dtype=np.float64)[:, None] / h
    fc = np.arange(w + 1, dtype=np.float64)[None, :] / w
    # Same diagonal as the source mesh: top-left -> bottom-right.
    estimate = np.where(
        fc >= fr,
        za * (1.0 - fc) + zb * (fc - fr) + zd * fr,
        za * (1.0 - fr) + zd * fc + zc * (fr - fc),
    )
    patch = grid[r0:r1 + 1, c0:c1 + 1].astype(np.float64, copy=False)
    return float(np.max(np.abs(patch - estimate)))


def _adaptive_simplify_grid(grid: np.ndarray, valid: np.ndarray,
                            colors_grid: np.ndarray, x_min: float, y_min: float,
                            resolution: float, max_edge_height: float,
                            max_error_percent: float) -> Mesh:
    """Build an adaptive, conforming 2.5D mesh with a bounded vertical error.

    Square patches are replaced by a center fan only when all original quads
    are present and a two-triangle patch differs from every source-grid vertex
    by at most half the allowed error. Square patches keep the coarse diagonal
    aligned with the source grid's diagonals; shared patch boundaries retain
    common breakpoint vertices.
    This gives a conservative full-surface vertical error bound of twice the
    measured corner-fit residual, including patch boundaries.
    """
    rows, cols = grid.shape
    empty = Mesh(np.empty((0, 3), np.float64), np.empty((0, 3), np.uint8),
                 np.empty((0, 3), np.uint32))
    if rows < 2 or cols < 2 or not valid.any():
        empty.simplification = {
            "method": "adaptive_grid", "max_error_percent": float(max_error_percent),
            "height_range_m": 0.0, "allowed_error_m": 0.0, "error_bound_m": 0.0,
            "vertices_before": int(valid.sum()), "vertices_after": 0,
            "faces_before": 0, "faces_after": 0, "face_reduction_percent": 0.0,
            "adaptive_patches": 0, "coarse_fit_error_max_m": 0.0,
        }
        return empty

    zvals = grid[valid].astype(np.float64, copy=False)
    height_range = float(np.max(zvals) - np.min(zvals))
    allowed_error = height_range * (float(max_error_percent) / 100.0)
    fit_limit = allowed_error / 2.0

    quad_valid = (valid[:-1, :-1] & valid[:-1, 1:] &
                  valid[1:, :-1] & valid[1:, 1:])
    qz0, qz1 = grid[:-1, :-1], grid[:-1, 1:]
    qz2, qz3 = grid[1:, :-1], grid[1:, 1:]
    qmax = np.maximum.reduce((qz0, qz1, qz2, qz3))
    qmin = np.minimum.reduce((qz0, qz1, qz2, qz3))
    # Large local height changes are not deleted: doing so punches holes through
    # cliffs and ridges. They only prohibit coarse-patch simplification, preserving
    # the source-cell triangulation in those areas.
    quad_coarsenable = quad_valid & ((qmax - qmin) <= max_edge_height)
    faces_before = int(np.count_nonzero(quad_valid)) * 2
    vertices_before = int(np.count_nonzero(valid))
    if not faces_before:
        empty.simplification = {
            "method": "adaptive_grid", "max_error_percent": float(max_error_percent),
            "height_range_m": height_range, "allowed_error_m": allowed_error,
            "error_bound_m": 0.0, "vertices_before": vertices_before,
            "vertices_after": 0, "faces_before": 0, "faces_after": 0,
            "face_reduction_percent": 0.0, "adaptive_patches": 0,
            "coarse_fit_error_max_m": 0.0,
            "high_variation_quads_preserved": int(np.count_nonzero(quad_valid & ~quad_coarsenable)),
        }
        return empty

    # Integral image lets a recursive region test topological validity in O(1).
    bad = (~quad_coarsenable).astype(np.int32)
    bad_prefix = np.zeros((rows, cols), dtype=np.int32)
    bad_prefix[1:, 1:] = np.cumsum(np.cumsum(bad, axis=0, dtype=np.int32),
                                    axis=1, dtype=np.int32)
    covered = np.zeros(quad_valid.shape, dtype=bool)
    # Stored rectangles are only the coarsened patches; original cells are emitted vectorially.
    patches: list[tuple[int, int, int, int, float]] = []
    coarse_fit_error_max = 0.0

    def has_only_good_quads(r0: int, r1: int, c0: int, c1: int) -> bool:
        bad_count = (bad_prefix[r1, c1] - bad_prefix[r0, c1]
                     - bad_prefix[r1, c0] + bad_prefix[r0, c0])
        return int(bad_count) == 0

    def visit(r0: int, r1: int, c0: int, c1: int) -> None:
        nonlocal coarse_fit_error_max
        h, w = r1 - r0, c1 - c0
        if h < 1 or w < 1:
            return
        region_good = has_only_good_quads(r0, r1, c0, c1)
        # Square patches keep the main diagonal aligned with all source-cell
        # diagonals it crosses, so the vertex residual also bounds the interior.
        # A fan has 4*h faces for square patches, versus 2*h*h originally.
        useful_reduction = h >= 2 and w >= 2 and (2 * (h + w) - 2) < (2 * h * w)
        if h == w and region_good and useful_reduction:
            fit_error = _coarse_patch_error(grid, r0, r1, c0, c1)
            if fit_error <= fit_limit:
                patches.append((r0, r1, c0, c1, fit_error))
                covered[r0:r1, c0:c1] = True
                coarse_fit_error_max = max(coarse_fit_error_max, fit_error)
                return
        if h == 1 and w == 1:
            return
        if h > w:
            rm = (r0 + r1) // 2
            visit(r0, rm, c0, c1)
            visit(rm, r1, c0, c1)
        elif w > h:
            cm = (c0 + c1) // 2
            visit(r0, r1, c0, cm)
            visit(r0, r1, cm, c1)
        else:
            rm, cm = (r0 + r1) // 2, (c0 + c1) // 2
            visit(r0, rm, c0, cm)
            visit(r0, rm, cm, c1)
            visit(rm, r1, c0, cm)
            visit(rm, r1, cm, c1)

    visit(0, rows - 1, 0, cols - 1)

    # A vertex on an accepted patch edge is needed only if it's also a corner of
    # a neighboring leaf. This removes needless border polygons on a uniform patch.
    base_good = quad_valid & ~covered
    leaf_corners = np.zeros((rows, cols), dtype=bool)
    leaf_corners[:-1, :-1] |= base_good
    leaf_corners[:-1, 1:] |= base_good
    leaf_corners[1:, :-1] |= base_good
    leaf_corners[1:, 1:] |= base_good
    for r0, r1, c0, c1, _ in patches:
        leaf_corners[r0, c0] = True
        leaf_corners[r0, c1] = True
        leaf_corners[r1, c0] = True
        leaf_corners[r1, c1] = True

    def patch_boundary(r0: int, r1: int, c0: int, c1: int) -> tuple[np.ndarray, np.ndarray]:
        top = np.flatnonzero(leaf_corners[r0, c0:c1 + 1]).astype(np.int64) + c0
        right = np.flatnonzero(leaf_corners[r0 + 1:r1 + 1, c1]).astype(np.int64) + (r0 + 1)
        bottom = (np.flatnonzero(leaf_corners[r1, c0:c1]).astype(np.int64) + c0)[::-1]
        left = (np.flatnonzero(leaf_corners[r0 + 1:r1, c0]).astype(np.int64) + (r0 + 1))[::-1]
        br = np.concatenate((np.full(len(top), r0, dtype=np.int64), right,
                             np.full(len(bottom), r1, dtype=np.int64), left))
        bc = np.concatenate((top, np.full(len(right), c1, dtype=np.int64), bottom,
                             np.full(len(left), c0, dtype=np.int64)))
        return br, bc

    base_quad_count = int(np.count_nonzero(base_good))
    patch_boundaries = [patch_boundary(r0, r1, c0, c1) for r0, r1, c0, c1, _ in patches]
    # Four-corner patches can use their two original-style triangles directly;
    # patches with hanging breakpoints need a center fan to remain conforming.
    center_patch_count = sum(len(br) > 4 for br, _ in patch_boundaries)
    face_count = 2 * base_quad_count + sum(2 if len(br) == 4 else len(br) for br, _ in patch_boundaries)
    if face_count == 0:
        empty.simplification = {
            "method": "adaptive_grid", "max_error_percent": float(max_error_percent),
            "height_range_m": height_range, "allowed_error_m": allowed_error,
            "error_bound_m": 2.0 * coarse_fit_error_max,
            "vertices_before": vertices_before, "vertices_after": 0,
            "faces_before": faces_before, "faces_after": 0,
            "face_reduction_percent": 100.0, "adaptive_patches": len(patches),
            "coarse_fit_error_max_m": coarse_fit_error_max,
        }
        return empty

    valid_r, valid_c = np.nonzero(valid)
    n_source_vertices = len(valid_r)
    vertex_id = np.full((rows, cols), -1, dtype=np.int32)
    vertex_id[valid_r, valid_c] = np.arange(n_source_vertices, dtype=np.int32)
    n_vertices_alloc = n_source_vertices + center_patch_count
    vertices = np.empty((n_vertices_alloc, 3), dtype=np.float64)
    colors = np.empty((n_vertices_alloc, 3), dtype=np.uint8)
    vertices[:n_source_vertices, 0] = x_min + (valid_c + 0.5) * resolution
    vertices[:n_source_vertices, 1] = y_min + (valid_r + 0.5) * resolution
    vertices[:n_source_vertices, 2] = grid[valid_r, valid_c]
    colors[:n_source_vertices] = colors_grid[valid_r, valid_c]
    faces = np.empty((face_count, 3), dtype=np.uint32)

    # Uncoarsened cells remain exactly the original two triangles.
    base_r, base_c = np.nonzero(base_good)
    base_count = len(base_r)
    if base_count:
        a = vertex_id[base_r, base_c].astype(np.uint32)
        b = vertex_id[base_r, base_c + 1].astype(np.uint32)
        c = vertex_id[base_r + 1, base_c].astype(np.uint32)
        d = vertex_id[base_r + 1, base_c + 1].astype(np.uint32)
        base_faces = np.empty((base_count * 2, 3), dtype=np.uint32)
        base_faces[0::2] = np.column_stack((a, b, d))
        base_faces[1::2] = np.column_stack((a, d, c))
        faces[:len(base_faces)] = base_faces
        face_cursor = len(base_faces)
    else:
        face_cursor = 0

    center_cursor = 0
    for (r0, r1, c0, c1, _), (br, bc) in zip(patches, patch_boundaries):
        boundary_ids = vertex_id[br, bc].astype(np.uint32)
        n_boundary = len(boundary_ids)
        if n_boundary == 4:
            # No T-junctions touch this patch edge, so the exact two-triangle
            # corner approximation is both smaller and geometrically sufficient.
            a = vertex_id[r0, c0]
            b = vertex_id[r0, c1]
            c = vertex_id[r1, c0]
            d = vertex_id[r1, c1]
            faces[face_cursor] = (a, b, d)
            faces[face_cursor + 1] = (a, d, c)
            face_cursor += 2
            continue

        center_id = n_source_vertices + center_cursor
        center_cursor += 1
        # Center lies on the source-compatible corner diagonal.
        center_r, center_c = (r0 + r1) / 2.0, (c0 + c1) / 2.0
        za, zd = float(grid[r0, c0]), float(grid[r1, c1])
        vertices[center_id] = (
            x_min + (center_c + 0.5) * resolution,
            y_min + (center_r + 0.5) * resolution,
            (za + zd) / 2.0,
        )
        corner_colors = np.asarray([colors_grid[r0, c0], colors_grid[r0, c1],
                                    colors_grid[r1, c0], colors_grid[r1, c1]], dtype=np.float64)
        colors[center_id] = np.rint(corner_colors.mean(axis=0)).clip(0, 255).astype(np.uint8)
        faces[face_cursor:face_cursor + n_boundary, 0] = center_id
        faces[face_cursor:face_cursor + n_boundary, 1] = boundary_ids
        faces[face_cursor:face_cursor + n_boundary, 2] = np.roll(boundary_ids, -1)
        face_cursor += n_boundary

    if face_cursor != face_count:
        raise RuntimeError(f"Error interno de simplificación: {face_cursor} caras generadas, se esperaban {face_count}.")

    # Remove valid-but-isolated raster vertices and compact the indices for smaller GLB/PLY files.
    used = np.zeros(n_vertices_alloc, dtype=bool)
    used[faces.reshape(-1)] = True
    used_ids = np.flatnonzero(used)
    remap = np.full(n_vertices_alloc, -1, dtype=np.int32)
    remap[used_ids] = np.arange(len(used_ids), dtype=np.int32)
    faces = remap[faces].astype(np.uint32, copy=False)
    vertices = vertices[used_ids]
    colors = colors[used_ids]

    reduction = 100.0 * (1.0 - len(faces) / max(faces_before, 1))
    error_bound = 2.0 * coarse_fit_error_max
    stats = {
        "method": "adaptive_grid_center_fan",
        "max_error_percent": float(max_error_percent),
        "height_range_m": height_range,
        "allowed_error_m": allowed_error,
        "coarse_fit_error_max_m": coarse_fit_error_max,
        "error_bound_m": error_bound,
        "vertices_before": vertices_before,
        "vertices_after": int(len(vertices)),
        "faces_before": faces_before,
        "faces_after": int(len(faces)),
        "face_reduction_percent": float(max(0.0, reduction)),
        "adaptive_patches": len(patches),
        "unchanged_cells": base_quad_count,
        "high_variation_quads_preserved": int(np.count_nonzero(quad_valid & ~quad_coarsenable)),
    }
    if error_bound > allowed_error + max(1e-8, allowed_error * 1e-8):
        raise RuntimeError("La simplificación excedió el límite geométrico configurado.")
    return Mesh(vertices=vertices, colors=colors, faces=faces, simplification=stats)


def _fill_enclosed_grid_holes(grid: np.ndarray, valid: np.ndarray,
                               interior_domain: Optional[np.ndarray] = None
                               ) -> tuple[np.ndarray, np.ndarray, dict[str, int | str]]:
    """Interpolate missing cells enclosed by observed data, never extend the edge.

    ``binary_fill_holes`` classifies the enclosed domain using 8-connected exterior
    connectivity. Missing cells connected to the raster border (including diagonal
    connections) are deliberately left as no-data, preventing nearest-neighbor fill
    from growing a tile's footprint and creating edge panels. Interior holes are
    filled by averaging row-wise and column-wise linear interpolation estimates.
    For a planar surface this exactly recovers the plane; unusual shapes fall back to
    the nearest source cell only where directional interpolation has no support.
    """
    source_grid = np.asarray(grid, dtype=np.float32)
    source_valid = np.asarray(valid, dtype=bool)
    if source_grid.ndim != 2 or source_valid.shape != source_grid.shape:
        raise ValueError("grid y valid deben tener la misma forma bidimensional.")
    domain = (ndimage.binary_fill_holes(source_valid, structure=np.ones((3, 3), dtype=bool))
              if interior_domain is None else np.asarray(interior_domain, dtype=bool))
    if domain.shape != source_valid.shape:
        raise ValueError("interior_domain debe tener la misma forma que grid.")
    holes = domain & ~source_valid
    count = int(np.count_nonzero(holes))
    outside_missing = int(np.count_nonzero(~source_valid & ~domain))
    if count == 0:
        return source_grid.copy(), source_valid.copy(), {
            "method": "enclosed_row_column_linear_v2", "interior_hole_cells_filled": 0,
            "outside_domain_missing_cells_preserved": outside_missing,
            "fallback_nearest_cells": 0,
        }

    rows, cols = source_grid.shape
    estimate_sum = np.zeros((rows, cols), dtype=np.float32)
    estimate_votes = np.zeros((rows, cols), dtype=np.uint8)
    cols_axis = np.arange(cols, dtype=np.float64)
    for r in np.flatnonzero(np.any(holes, axis=1)):
        target_cols = np.flatnonzero(holes[r])
        source_cols = np.flatnonzero(source_valid[r])
        if len(target_cols) and len(source_cols):
            values = np.interp(cols_axis[target_cols], source_cols, source_grid[r, source_cols])
            estimate_sum[r, target_cols] += values.astype(np.float32)
            estimate_votes[r, target_cols] += 1

    rows_axis = np.arange(rows, dtype=np.float64)
    for c in np.flatnonzero(np.any(holes, axis=0)):
        target_rows = np.flatnonzero(holes[:, c])
        source_rows = np.flatnonzero(source_valid[:, c])
        if len(target_rows) and len(source_rows):
            values = np.interp(rows_axis[target_rows], source_rows, source_grid[source_rows, c])
            estimate_sum[target_rows, c] += values.astype(np.float32)
            estimate_votes[target_rows, c] += 1

    missing_estimate = holes & (estimate_votes == 0)
    fallback_count = int(np.count_nonzero(missing_estimate))
    if fallback_count:
        _, nearest_indices = ndimage.distance_transform_edt(~source_valid, return_indices=True)
        rr, cc = np.nonzero(missing_estimate)
        estimate_sum[rr, cc] = source_grid[nearest_indices[0, rr, cc], nearest_indices[1, rr, cc]]
        estimate_votes[rr, cc] = 1

    filled = source_grid.copy()
    filled[holes] = estimate_sum[holes] / np.maximum(estimate_votes[holes], 1)
    result_valid = source_valid | holes
    return filled, result_valid, {
        "method": "enclosed_row_column_linear_v2",
        "interior_hole_cells_filled": count,
        "outside_domain_missing_cells_preserved": outside_missing,
        "fallback_nearest_cells": fallback_count,
    }


def create_mesh(grid: np.ndarray, x_min: float, y_min: float, resolution: float,
                colors_grid: Optional[np.ndarray] = None, interpolate_distance: float = 1.5,
                max_edge_height: float = 3.0, max_error_percent: float = 0.0) -> Mesh:
    """Triangulate a height grid; optionally adaptively reduce faces within an error bound."""
    if not 0.0 <= float(max_error_percent) <= 100.0:
        raise ValueError("max_error_percent debe estar entre 0 y 100.")
    grid = np.asarray(grid, dtype=np.float32)
    if grid.ndim != 2 or not np.isfinite(grid).any():
        return Mesh(np.empty((0, 3), np.float64), np.empty((0, 3), np.uint8), np.empty((0, 3), np.uint32))
    valid = np.isfinite(grid)
    original_valid = valid.copy()
    # The source support domain is the occupancy mask with enclosed voids filled.
    # Missing cells connected to the raster edge remain exterior no-data, not holes.
    # Every enclosed hole is interpolated before triangulation. We deliberately avoid
    # nearest-neighbor Z filling for small holes: it can create flat patches on a
    # slope. ``interpolate_distance`` remains accepted for command-line compatibility
    # and is recorded, but interior-hole policy is now consistent at every size.
    interior_domain = ndimage.binary_fill_holes(valid, structure=np.ones((3, 3), dtype=bool))
    filled, valid, grid_hole_fill = _fill_enclosed_grid_holes(grid, valid, interior_domain)
    interpolated_count = int(grid_hole_fill["interior_hole_cells_filled"])
    grid_hole_fill["legacy_interpolate_distance_m"] = float(interpolate_distance)
    grid_hole_fill["nearby_nearest_cells_filled"] = 0
    grid_hole_fill["row_column_interpolated_cells_filled"] = max(
        0, interpolated_count - int(grid_hole_fill.get("fallback_nearest_cells", 0)))
    grid_hole_fill["holes_filled_regardless_of_size"] = True
    grid_filled_cells = (~original_valid) & valid
    indices = None
    if colors_grid is not None and np.any(grid_filled_cells):
        # Fill invented height cells with the nearest observed RGB at the same
        # class only. Geometry interpolation remains independent of color values.
        _, indices = ndimage.distance_transform_edt(~original_valid, return_indices=True)
    rows, cols = grid.shape

    if max_error_percent > 0 and rows >= 2 and cols >= 2:
        # The adaptive mesher uses source boundary colors and a representative color
        # at each patch center. Avoid allocating this dense color raster in exact mode.
        if colors_grid is None:
            full_colors = np.zeros((rows, cols, 3), dtype=np.uint8)
            z_valid = filled[valid].astype(np.float64, copy=False)
            lo, hi = float(np.min(z_valid)), float(np.max(z_valid))
            t = (z_valid - lo) / max(hi - lo, 1e-9)
            default_colors = np.column_stack((70 + 100*t, 90 + 75*t, 55 + 35*t)).clip(0, 255).astype(np.uint8)
            color_r, color_c = np.nonzero(valid)
            full_colors[color_r, color_c] = default_colors
        else:
            source_colors = np.asarray(colors_grid, dtype=np.uint8)
            if source_colors.shape != (*grid.shape, 3):
                raise ValueError("colors_grid debe tener forma (filas, columnas, 3).")
            full_colors = source_colors
            if np.any(grid_filled_cells):
                full_colors = source_colors.copy()
                full_colors[grid_filled_cells] = source_colors[tuple(indices[:, grid_filled_cells])]
        simplified = _adaptive_simplify_grid(filled, valid, full_colors, x_min, y_min,
                                             resolution, max_edge_height, max_error_percent)
        if simplified.simplification is None:
            simplified.simplification = {}
        simplified.simplification["interior_grid_fill"] = grid_hole_fill
        return simplified

    # Exact, non-simplified reference mesh.
    vertex_id = np.full((rows, cols), -1, dtype=np.int64)
    rr, cc = np.nonzero(valid)
    n = len(rr)
    if n == 0:
        return Mesh(np.empty((0, 3), np.float64), np.empty((0, 3), np.uint8), np.empty((0, 3), np.uint32))
    vertex_id[rr, cc] = np.arange(n, dtype=np.int64)
    z = filled[rr, cc].astype(np.float64)
    x = x_min + (cc + 0.5) * resolution
    y = y_min + (rr + 0.5) * resolution
    vertices = np.column_stack((x, y, z))
    if colors_grid is None:
        lo, hi = float(np.min(z)), float(np.max(z))
        t = (z - lo) / max(hi - lo, 1e-9)
        colors = np.column_stack((70 + 100*t, 90 + 75*t, 55 + 35*t)).clip(0, 255).astype(np.uint8)
    else:
        source_colors = np.asarray(colors_grid, dtype=np.uint8)
        if source_colors.shape != (*grid.shape, 3):
            raise ValueError("colors_grid debe tener forma (filas, columnas, 3).")
        if np.any(grid_filled_cells):
            filled_colors = source_colors.copy()
            filled_colors[grid_filled_cells] = source_colors[tuple(indices[:, grid_filled_cells])]
            colors = filled_colors[rr, cc]
        else:
            colors = source_colors[rr, cc]

    if rows < 2 or cols < 2:
        faces = np.empty((0, 3), dtype=np.uint32)
    else:
        a = vertex_id[:-1, :-1]
        b = vertex_id[:-1, 1:]
        c = vertex_id[1:, :-1]
        d = vertex_id[1:, 1:]
        za, zb, zc, zd = filled[:-1, :-1], filled[:-1, 1:], filled[1:, :-1], filled[1:, 1:]
        # A quad with four observed/interpolated corners is a valid surface cell even
        # if it spans a steep height change. Dropping it would create a mesh hole.
        # In simplified mode the same threshold is used only to prohibit coarsening.
        good = (a >= 0) & (b >= 0) & (c >= 0) & (d >= 0)
        if np.any(good):
            aa, bb, cc2, dd = a[good], b[good], c[good], d[good]
            f1 = np.column_stack((aa, bb, dd))
            f2 = np.column_stack((aa, dd, cc2))
            faces = np.vstack((f1, f2)).astype(np.uint32, copy=False)
        else:
            faces = np.empty((0, 3), dtype=np.uint32)
    mesh = Mesh(vertices=vertices, colors=colors, faces=faces)
    mesh.simplification = {
        "method": "grid_regular_triangulation",
        "interior_grid_fill": grid_hole_fill,
        "high_variation_cells_preserved": int(np.count_nonzero(
            (valid[:-1, :-1] & valid[:-1, 1:] & valid[1:, :-1] & valid[1:, 1:])
            & ((np.maximum.reduce([filled[:-1, :-1], filled[:-1, 1:], filled[1:, :-1], filled[1:, 1:]])
                - np.minimum.reduce([filled[:-1, :-1], filled[:-1, 1:], filled[1:, :-1], filled[1:, 1:]])) > max_edge_height)
        )) if rows >= 2 and cols >= 2 else 0,
    }
    return mesh


def write_ply_mesh(path: str | Path, mesh: Mesh, crs: Optional[str] = None) -> None:
    path = Path(path)
    dtype = np.dtype([("x", "<f8"), ("y", "<f8"), ("z", "<f8"),
                      ("red", "u1"), ("green", "u1"), ("blue", "u1")], align=False)
    out = np.empty(len(mesh.vertices), dtype=dtype)
    if len(out):
        out["x"], out["y"], out["z"] = mesh.vertices[:, 0], mesh.vertices[:, 1], mesh.vertices[:, 2]
        out["red"], out["green"], out["blue"] = mesh.colors[:, 0], mesh.colors[:, 1], mesh.colors[:, 2]
    header = ["ply", "format binary_little_endian 1.0", "comment generated by laz2model"]
    if crs:
        header.append("comment crs_wkt " + crs.replace("\n", " ")[:700])
    header += [f"element vertex {len(mesh.vertices)}", "property double x", "property double y", "property double z",
               "property uchar red", "property uchar green", "property uchar blue",
               f"element face {len(mesh.faces)}", "property list uchar uint vertex_indices", "end_header"]
    with path.open("wb") as f:
        f.write(("\n".join(header) + "\n").encode("ascii", errors="replace"))
        out.tofile(f)
        if len(mesh.faces):
            face_dtype = np.dtype([("count", "u1"), ("a", "<u4"), ("b", "<u4"), ("c", "<u4")], align=False)
            faces = np.empty(len(mesh.faces), dtype=face_dtype)
            faces["count"] = 3
            faces["a"], faces["b"], faces["c"] = mesh.faces[:, 0], mesh.faces[:, 1], mesh.faces[:, 2]
            faces.tofile(f)


class _GlbBuilder:
    def __init__(self) -> None:
        self.binary = bytearray()
        self.buffer_views: list[dict] = []
        self.accessors: list[dict] = []

    def _align_binary(self) -> None:
        pad = (-len(self.binary)) % 4
        if pad:
            self.binary.extend(b"\0" * pad)

    def _append(self, arr: np.ndarray, target: int) -> int:
        self._align_binary()
        offset = len(self.binary)
        contiguous = np.ascontiguousarray(arr)
        payload = contiguous.tobytes(order="C")
        self.binary.extend(payload)
        view_index = len(self.buffer_views)
        self.buffer_views.append({"buffer": 0, "byteOffset": offset,
                                  "byteLength": len(payload), "target": target})
        return view_index

    def append_blob(self, payload: bytes) -> int:
        """Append an embedded image without ARRAY_BUFFER/ELEMENT_ARRAY_BUFFER target."""
        self._align_binary()
        offset = len(self.binary)
        self.binary.extend(payload)
        view_index = len(self.buffer_views)
        self.buffer_views.append({"buffer": 0, "byteOffset": offset,
                                  "byteLength": len(payload)})
        return view_index

    def accessor(self, arr: np.ndarray, gltf_component: int, gltf_type: str,
                 target: int, normalized: bool = False, bounds: bool = False) -> int:
        arr = np.ascontiguousarray(arr)
        view = self._append(arr, target)
        count = int(arr.shape[0]) if arr.ndim > 1 else int(arr.size)
        d = {"bufferView": view, "componentType": gltf_component, "count": count, "type": gltf_type}
        if normalized:
            d["normalized"] = True
        if bounds and gltf_type == "VEC3" and count:
            v = arr.astype(np.float64)
            d["min"] = v.min(axis=0).tolist()
            d["max"] = v.max(axis=0).tolist()
        index = len(self.accessors)
        self.accessors.append(d)
        return index


def write_glb(path: str | Path, named_meshes: list[tuple[str, Mesh]],
              origin: tuple[float, float, float], crs: Optional[str] = None,
              metadata: Optional[dict] = None) -> None:
    """Write a mesh-only glTF 2.0 scene with embedded albedo, ORM and normal maps.

    Data maps use lossless WebP and EXT_texture_webp. The packed ORM convention is
    R=ambient occlusion, G=roughness, B=metalness, as expected by glTF 2.0.
    """
    b = _GlbBuilder()
    meshes: list[dict] = []
    nodes: list[dict] = []
    materials: list[dict] = []
    textures: list[dict] = []
    images: list[dict] = []
    origin_arr = np.asarray(origin, dtype=np.float64)
    vertex_color_material: Optional[int] = None
    has_webp = False

    def add_webp_texture(name: str, payload: bytes) -> int:
        nonlocal has_webp
        image_view = b.append_blob(payload)
        image_index = len(images)
        images.append({"name": name, "bufferView": image_view, "mimeType": "image/webp"})
        texture_index = len(textures)
        textures.append({"name": name, "sampler": 0,
                         "extensions": {"EXT_texture_webp": {"source": image_index}}})
        has_webp = True
        return texture_index

    for name, surface in named_meshes:
        if not len(surface.vertices) or not len(surface.faces):
            continue
        pos = (surface.vertices - origin_arr).astype(np.float32)
        faces = np.asarray(surface.faces, dtype=np.uint32)
        pa = b.accessor(pos, 5126, "VEC3", 34962, bounds=True)
        attrs = {"POSITION": pa}
        texture_payload = surface.texture_webp
        uv_values = surface.uvs
        if texture_payload and uv_values is not None and len(uv_values) == len(surface.vertices):
            uv = np.asarray(uv_values, dtype=np.float32)
            if not np.isfinite(uv).all():
                raise ValueError(f"La capa '{name}' contiene coordenadas UV no finitas.")
            if np.any(uv < -1e-5) or np.any(uv > 1.00001):
                raise ValueError(f"La capa '{name}' contiene coordenadas UV fuera del intervalo [0,1].")
            attrs["TEXCOORD_0"] = b.accessor(uv, 5126, "VEC2", 34962)
            albedo_index = add_webp_texture(f"{name} albedo", texture_payload)
            orm_index = (add_webp_texture(f"{name} ORM", surface.texture_orm_webp)
                         if surface.texture_orm_webp else None)
            normal_index = (add_webp_texture(f"{name} normal", surface.texture_normal_webp)
                            if surface.texture_normal_webp else None)
            pbr = {"baseColorFactor": [1, 1, 1, 1],
                   "baseColorTexture": {"index": albedo_index, "texCoord": 0},
                   "metallicFactor": 1.0 if orm_index is not None else 0.0,
                   "roughnessFactor": 1.0}
            if orm_index is not None:
                pbr["metallicRoughnessTexture"] = {"index": orm_index, "texCoord": 0}
            material = {"name": f"{name} PBR material", "pbrMetallicRoughness": pbr,
                        "doubleSided": True}
            if orm_index is not None:
                material["occlusionTexture"] = {"index": orm_index, "texCoord": 0, "strength": 1.0}
            if normal_index is not None:
                material["normalTexture"] = {"index": normal_index, "texCoord": 0, "scale": 1.0}
            material_index = len(materials)
            materials.append(material)
        else:
            color = np.asarray(surface.colors, dtype=np.uint8)
            ca = b.accessor(color, 5121, "VEC3", 34962, normalized=True)
            attrs["COLOR_0"] = ca
            if vertex_color_material is None:
                vertex_color_material = len(materials)
                materials.append({"name": "Per-vertex layer colors", "pbrMetallicRoughness": {
                    "baseColorFactor": [1, 1, 1, 1], "metallicFactor": 0, "roughnessFactor": 1},
                    "doubleSided": True})
            material_index = vertex_color_material
        ia = b.accessor(faces.reshape(-1), 5125, "SCALAR", 34963)
        primitive = {"attributes": attrs, "indices": ia, "mode": 4, "material": material_index}
        meshes.append({"name": name, "primitives": [primitive]})
        nodes.append({"name": name, "mesh": len(meshes) - 1})

    if not meshes:
        raise ValueError("Ninguna de las clases seleccionadas ha producido una malla triangular. "
                         "Prueba otras clases o aumenta --resolution.")

    doc = {
        "asset": {"version": "2.0", "generator": f"laz2model {__version__}", "extras": {
            "crsWkt": crs,
            "coordinateOrigin": {"x": origin[0], "y": origin[1], "z": origin[2]},
            "note": "Only classified triangular meshes are included. Vertices are relative to coordinateOrigin; add it to recover source coordinates.",
            "metadata": metadata or {},
        }},
        "scene": 0, "scenes": [{"nodes": list(range(len(nodes)))}],
        "nodes": nodes, "meshes": meshes, "materials": materials,
        "buffers": [{"byteLength": len(b.binary)}],
        "bufferViews": b.buffer_views, "accessors": b.accessors,
    }
    if has_webp:
        doc["extensionsUsed"] = ["EXT_texture_webp"]
        doc["extensionsRequired"] = ["EXT_texture_webp"]
        doc["images"] = images
        doc["textures"] = textures
        doc["samplers"] = [{"magFilter": 9729, "minFilter": 9729,
                            "wrapS": 33071, "wrapT": 33071}]

    json_bytes = json.dumps(doc, separators=(",", ":"), ensure_ascii=False).encode("utf-8")
    json_bytes += b" " * ((-len(json_bytes)) % 4)
    bin_bytes = bytes(b.binary) + b"\0" * ((-len(b.binary)) % 4)
    total_length = 12 + 8 + len(json_bytes) + 8 + len(bin_bytes)
    with Path(path).open("wb") as f:
        f.write(struct.pack("<4sII", b"glTF", 2, total_length))
        f.write(struct.pack("<I4s", len(json_bytes), b"JSON")); f.write(json_bytes)
        f.write(struct.pack("<I4s", len(bin_bytes), b"BIN\0")); f.write(bin_bytes)
