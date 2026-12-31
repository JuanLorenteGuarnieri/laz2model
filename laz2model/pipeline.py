"""End-to-end LAS/LAZ -> simplified triangular meshes split by classification."""
from __future__ import annotations

from pathlib import Path
from typing import Optional, Iterable
import json
import math
import time
import tempfile
import numpy as np

from . import __version__
from .lasio import LasHeader, PointChunk, iter_chunks, read_header
from .geometry import (
    Mesh, create_mesh, class_palette, rgb16_to_rgb8, write_glb,
    write_ply_mesh, fill_interior_mesh_holes, mesh_topology_diagnostics,
    remove_edge_faldon_faces,
)
from .adaptive_mesh import build_adaptive_point_mesh, performance_backend
from .textures import create_projected_webp_texture

CLASS_NAMES = {
    0: "never_classified", 1: "unclassified", 2: "ground", 3: "low_vegetation",
    4: "medium_vegetation", 5: "high_vegetation", 6: "building", 7: "low_point_noise",
    8: "key_point_or_reserved", 9: "water", 10: "rail_or_reserved", 11: "road_surface",
    12: "overlap", 13: "wire_guard", 14: "conductor", 15: "transmission_tower",
    16: "wire_structure_connector", 17: "bridge_deck", 18: "high_noise",
}
RGB_FORMATS = {2, 3, 5, 7, 8, 10}
DEFAULT_MESH_CLASSES = "2,3,4,5,6,9,11,17"
ADAPTIVE_POINT_DTYPE = np.dtype([("x", "<f8"), ("y", "<f8"), ("z", "<f8"),
                                 ("red", "u1"), ("green", "u1"), ("blue", "u1")], align=False)
COLOR_MODES = ("rgb", "intensity", "classification", "height", "nir")


def _grid_indices(chunk: PointChunk, x0: float, y0: float, resolution: float,
                  ncols: int, nrows: int) -> np.ndarray:
    col = np.floor((chunk.x - x0) / resolution).astype(np.int64)
    row = np.floor((chunk.y - y0) / resolution).astype(np.int64)
    # Header bounds can differ by one scale unit; clip just these rounding outliers.
    np.clip(col, 0, ncols - 1, out=col)
    np.clip(row, 0, nrows - 1, out=row)
    return row * ncols + col


def _mesh_color_grid(height: np.ndarray) -> np.ndarray:
    """Generate a per-cell elevation ramp for one classified layer."""
    valid = np.isfinite(height)
    out = np.zeros((*height.shape, 3), dtype=np.uint8)
    if np.any(valid):
        z = height[valid]
        dummy = np.zeros(len(z), dtype=np.uint16)
        cc = np.zeros(len(z), dtype=np.uint8)
        out[valid] = rgb16_to_rgb8(None, len(z), dummy, cc, z, "height",
                                   z_low=float(z.min()), z_high=float(z.max()))
    return out


def _parse_mesh_classes(value: str | Iterable[int] | None) -> set[int] | None:
    """Return a set of requested classes, or None when all classes are requested."""
    if value is None:
        return None
    if isinstance(value, str):
        stripped = value.strip().lower()
        if stripped == "all":
            return None
        tokens = [x.strip() for x in stripped.split(",") if x.strip()]
        if not tokens:
            raise ValueError("--mesh-classes debe ser 'all' o una lista como '2,3,6,9'.")
        try:
            classes = {int(x) for x in tokens}
        except ValueError as exc:
            raise ValueError("--mesh-classes solo admite IDs numéricos separados por comas o 'all'.") from exc
    else:
        classes = {int(x) for x in value}
        if not classes:
            raise ValueError("Debe indicarse al menos una clase o 'all'.")
    invalid = sorted(c for c in classes if c < 0 or c > 255)
    if invalid:
        raise ValueError(f"Los IDs de clasificación LAS deben estar entre 0 y 255: {invalid}.")
    return classes


def _parse_class_error_overrides(value: str | dict[int, float] | None) -> dict[int, float]:
    """Parse per-class tolerances such as '2:1,6:0' (percent of the class Z range)."""
    if value is None or value == "":
        return {}
    if isinstance(value, dict):
        pairs = value.items()
    else:
        parsed: list[tuple[int, float]] = []
        for item in value.split(","):
            item = item.strip()
            if not item:
                continue
            if ":" not in item:
                raise ValueError("--class-error-percent debe usar el formato clase:porcentaje, por ejemplo '2:1,6:0'.")
            left, right = item.split(":", 1)
            try:
                parsed.append((int(left.strip()), float(right.strip())))
            except ValueError as exc:
                raise ValueError(f"Override de clase inválido: {item!r}.") from exc
        pairs = parsed
    overrides: dict[int, float] = {}
    for raw_cls, raw_pct in pairs:
        cls, pct = int(raw_cls), float(raw_pct)
        if not 0 <= cls <= 255:
            raise ValueError(f"El ID de clase de una tolerancia debe estar entre 0 y 255: {cls}.")
        if not math.isfinite(pct) or not 0 <= pct <= 100:
            raise ValueError(f"La tolerancia para clase {cls} debe estar entre 0 y 100%.")
        overrides[cls] = pct
    return overrides


def _assign_cell_colors(target: np.ndarray, flat: np.ndarray, colors: np.ndarray) -> None:
    """Keep the last point color per occupied grid cell in this chunk."""
    if len(flat) == 0:
        return
    order = np.argsort(flat, kind="stable")
    sorted_cells = flat[order]
    last = np.r_[sorted_cells[1:] != sorted_cells[:-1], True]
    chosen = order[last]
    target[flat[chosen]] = colors[chosen]


def _update_max_grid(grid: np.ndarray, flat: np.ndarray, z: np.ndarray,
                     color_grid: Optional[np.ndarray], point_colors: Optional[np.ndarray]) -> None:
    """Update per-cell maximum heights, aligning cell color to the highest point."""
    if not len(flat):
        return
    if color_grid is None or point_colors is None:
        np.maximum.at(grid, flat, z)
        return
    # Sort cell then height. Each chosen point is the highest in that cell/chunk.
    order = np.lexsort((z, flat))
    sorted_cells = flat[order]
    last = np.r_[sorted_cells[1:] != sorted_cells[:-1], True]
    chosen = order[last]
    cells = flat[chosen]
    heights = z[chosen]
    old = grid[cells].copy()
    improved = heights >= old
    grid[cells] = np.maximum(old, heights)
    color_grid[cells[improved]] = point_colors[chosen[improved]]


def _class_label(cls: int) -> str:
    return CLASS_NAMES.get(int(cls), "class")


def _class_mesh_filename(cls: int) -> str:
    return f"class_{int(cls):02d}_{_class_label(cls)}_mesh.ply"


def _build_adaptive_mesh_from_spool(
    path: Path,
    point_count: int,
    *,
    class_id: int,
    max_error_percent: float,
    max_edge_height: float,
    max_edge_factor: float,
    max_vertices: int,
    max_leaf_points: int,
    min_leaf_points: int,
    preserve_color_detail: bool,
    color_split_threshold: float,
    validation_samples: int,
) -> Mesh:
    """Build one layer from a temporary structured binary file, always closing its mmap.

    This function intentionally owns the memmap lifetime. On Windows, an exception
    during meshing must not leave the mapped ``class_XXX.bin`` open while
    ``TemporaryDirectory`` tries to remove it. Otherwise WinError 32 masks the real
    meshing exception and leaves the user without the actionable root cause.
    """
    records = np.memmap(path, dtype=ADAPTIVE_POINT_DTYPE, mode="r", shape=(point_count,))
    mapping = records._mmap
    x_view = y_view = z_view = None
    colors = None
    try:
        # Structured-field views avoid copying three full float64 coordinate arrays.
        x_view = records["x"]
        y_view = records["y"]
        z_view = records["z"]
        # RGB is intentionally made contiguous; the mesher expects an N×3 array.
        colors = np.empty((point_count, 3), dtype=np.uint8)
        colors[:, 0] = records["red"]
        colors[:, 1] = records["green"]
        colors[:, 2] = records["blue"]
        return build_adaptive_point_mesh(
            x_view, y_view, z_view, colors,
            class_id=class_id,
            max_error_percent=max_error_percent,
            max_edge_height=max_edge_height,
            max_edge_factor=max_edge_factor,
            max_vertices=max_vertices,
            max_leaf_points=max_leaf_points,
            min_leaf_points=min_leaf_points,
            preserve_color_detail=preserve_color_detail,
            color_split_threshold=color_split_threshold,
            validation_samples=validation_samples,
        )
    finally:
        # Drop all field views before closing the mapping. The explicit mmap close is
        # required on Windows even when the exception traceback still references this
        # helper's local frame.
        x_view = y_view = z_view = None
        colors = None
        try:
            if not mapping.closed:
                mapping.close()
        finally:
            records = None


def _rgb_mean_grid(rgb_sum: np.ndarray, count: np.ndarray,
                   rows: int, cols: int) -> np.ndarray:
    occupied = count > 0
    mean_rgb16 = np.zeros((3, len(count)), dtype=np.float64)
    mean_rgb16[:, occupied] = rgb_sum[:, occupied] / count[occupied]
    peak = float(np.max(mean_rgb16)) if mean_rgb16.size else 0.0
    mean_rgb8 = (np.rint(mean_rgb16 / 256.0).clip(0, 255) if peak > 255
                 else np.rint(mean_rgb16).clip(0, 255)).astype(np.uint8)
    grid = np.moveaxis(mean_rgb8.reshape(3, rows, cols), 0, -1)
    grid[~occupied.reshape(rows, cols)] = 0
    return grid



def _clear_old_outputs(output: Path, class_dir: Path) -> None:
    """Remove stale exports from previous versions before generating a new model."""
    for legacy_name in ("point_cloud_sampled.ply", "point_cloud_full.ply", "surface_mesh_dsm.ply",
                        "terrain_mesh.ply", "building_roofs_mesh.ply"):
        legacy = output / legacy_name
        if legacy.exists() and legacy.is_file():
            legacy.unlink()
    for existing in class_dir.glob("*.ply"):
        if existing.is_file():
            existing.unlink()
    texture_dir = output / "textures"
    if texture_dir.exists():
        for existing in texture_dir.glob("*.webp"):
            if existing.is_file():
                existing.unlink()



def _iter_pipeline_chunks(source: Path, header: LasHeader, chunk_size: int,
                         selected_classes: set[int] | None, color_by: str):
    """Use the reader's early class filter and materialize only needed attributes.

    This is especially important when producing just class 2 from a large RGB LAZ:
    unselected points still contribute to source counts, but their scaled XYZ and
    RGB/NIR arrays are never allocated.
    """
    has_rgb = header.point_format in RGB_FORMATS
    has_nir = header.point_format in (8, 10)
    include_rgb = color_by == "rgb" and has_rgb
    include_nir = color_by == "nir" and has_nir
    # Intensity is only required by the intensity palette or as a fallback where a
    # requested RGB/NIR dimension is absent in this point format.
    include_intensity = (
        color_by == "intensity"
        or (color_by == "rgb" and not has_rgb)
        or (color_by == "nir" and not has_nir)
    )
    return iter_chunks(
        source, header, chunk_size,
        selected_classes=selected_classes,
        include_rgb=include_rgb, include_nir=include_nir,
        include_intensity=include_intensity, include_returns=False,
    )


def _source_tile_bounds_xy(header: LasHeader) -> tuple[float, float, float, float]:
    """Return the complete source LAS footprint as xmin, ymin, xmax, ymax."""
    return (float(header.mins[0]), float(header.mins[1]),
            float(header.maxs[0]), float(header.maxs[1]))


def _effective_tile_edge_margin(mesh: Mesh, mesh_method: str, resolution: float,
                                max_edge_factor: float,
                                requested_margin_m: Optional[float],
                                bounds_xy: tuple[float, float, float, float]) -> float:
    """Estimate a conservative band in which closed loops are not capped.

    Adaptive mode derives the band from point spacing used by the support filter;
    grid mode derives it from the cell resolution. This is intentionally a small
    fraction of tile width and is only used to classify possible edge-attached loops,
    never to expand the footprint or alter vertices.
    """
    if requested_margin_m is not None:
        return float(requested_margin_m)
    xmin, ymin, xmax, ymax = bounds_xy
    smaller_span = min(max(0.0, xmax - xmin), max(0.0, ymax - ymin))
    stats = mesh.simplification if isinstance(mesh.simplification, dict) else {}
    if mesh_method == "adaptive":
        spacing = stats.get("source_support_spacing_median_m")
        if spacing is not None and np.isfinite(float(spacing)) and float(spacing) > 0:
            margin = max(0.5, max_edge_factor * float(spacing))
        else:
            margin = max(0.5, resolution)
    else:
        margin = max(0.5, 1.5 * resolution)
    if smaller_span > 0:
        margin = min(margin, smaller_span * 0.02)
    return float(max(0.0, margin))


def _convert_las_to_adaptive_model(source: Path, output: Path, header: LasHeader,
                                   chunk_size: int, color_by: str,
                                   max_error_percent: float,
                                   selected_classes: set[int] | None,
                                   class_error_overrides: dict[int, float],
                                   max_edge_height: float,
                                   max_edge_factor: float,
                                   max_adaptive_points: int,
                                   adaptive_max_leaf_points: int,
                                   adaptive_min_leaf_points: int,
                                   color_split_threshold: float,
                                   validation_samples: int,
                                   preserve_color_detail: bool,
                                   texture_enabled: bool,
                                   texture_size: int,
                                   texture_quality: int,
                                   tile_edge_margin_m: Optional[float] = None,
                                   edge_faldon_angle_deg: float = 75.0,
                                   edge_faldon_band_m: Optional[float] = None,
                                   edge_faldon_filter_enabled: bool = True) -> dict:
    """Stream points to temporary per-class files, then mesh one class at a time.

    Temporary disk spooling keeps RAM bounded by the current LAS chunk plus the
    class currently being meshed. Unlike the legacy raster route, no fixed XY grid
    is created and each class is reconstructed from adaptively selected observed
    points with a local Delaunay triangulation.
    """
    started = time.time()
    started_perf = time.perf_counter()
    tile_bounds_xy = _source_tile_bounds_xy(header)
    output.mkdir(parents=True, exist_ok=True)
    class_dir = output / "classes"
    class_dir.mkdir(exist_ok=True)
    _clear_old_outputs(output, class_dir)
    texture_dir = output / "textures"
    if texture_enabled and color_by == "rgb" and header.point_format in RGB_FORMATS:
        texture_dir.mkdir(parents=True, exist_ok=True)
    has_rgb = header.point_format in RGB_FORMATS
    class_counts = np.zeros(256, dtype=np.int64)
    actual_total = 0
    chunks = 0
    temp_root = output

    print(f"[1/3] Cabecera: {header.point_count:,} puntos; LAS {header.version}; formato {header.point_format}.")
    print("      Método: muestreo adaptativo por geometría + triangulación Delaunay, sin rejilla fija.")
    print(f"[2/3] Preparando capas {('todas' if selected_classes is None else ','.join(map(str, sorted(selected_classes))))}; "
          f"tolerancia base {max_error_percent:g}% del rango Z de cada clase.")

    spooling_perf = time.perf_counter()
    with tempfile.TemporaryDirectory(prefix=".laz2model-work-", dir=temp_root) as work_dir:
        work = Path(work_dir)
        point_files: dict[int, Path] = {}
        for chunk in _iter_pipeline_chunks(source, header, chunk_size, selected_classes, color_by):
            chunks += 1
            # PointChunk can hold only selected-class geometry while retaining complete
            # source counts. This preserves report statistics while avoiding feature
            # extraction for classes that will not be meshed.
            n = len(chunk.x)
            actual_total += int(chunk.source_point_count or n)
            if chunk.source_class_counts is not None:
                class_counts += chunk.source_class_counts
            else:  # compatibility with PointChunk objects constructed by third parties
                class_counts += np.bincount(chunk.classification, minlength=256)[:256]

            colors = rgb16_to_rgb8(
                chunk.rgb, n, chunk.intensity, chunk.classification, chunk.z, color_by,
                z_low=header.mins[2], z_high=header.maxs[2], nir=chunk.nir,
            )
            process_classification = chunk.classification
            chunk_classes = np.unique(process_classification)
            # Very common fast path: after early class filtering, a chunk contains a
            # single requested class. Spool its fields directly, avoiding a full-size
            # boolean mask and the temporary XYZ/RGB arrays that boolean indexing makes.
            if len(chunk_classes) == 1:
                cls = int(chunk_classes[0])
                if selected_classes is None or cls in selected_classes:
                    count = len(chunk.x)
                    if count:
                        record = np.empty(count, dtype=ADAPTIVE_POINT_DTYPE)
                        record["x"] = chunk.x
                        record["y"] = chunk.y
                        record["z"] = chunk.z
                        record["red"] = colors[:, 0]
                        record["green"] = colors[:, 1]
                        record["blue"] = colors[:, 2]
                        path = point_files.get(cls)
                        if path is None:
                            path = work / f"class_{cls:03d}.bin"
                            point_files[cls] = path
                        with path.open("ab") as fp:
                            record.tofile(fp)
            else:
                for cls_raw in chunk_classes:
                    cls = int(cls_raw)
                    if selected_classes is not None and cls not in selected_classes:
                        continue
                    mask = process_classification == cls
                    count = int(np.count_nonzero(mask))
                    if count == 0:
                        continue
                    record = np.empty(count, dtype=ADAPTIVE_POINT_DTYPE)
                    record["x"] = chunk.x[mask]
                    record["y"] = chunk.y[mask]
                    record["z"] = chunk.z[mask]
                    record["red"] = colors[mask, 0]
                    record["green"] = colors[mask, 1]
                    record["blue"] = colors[mask, 2]
                    path = point_files.get(cls)
                    if path is None:
                        path = work / f"class_{cls:03d}.bin"
                        point_files[cls] = path
                    with path.open("ab") as fp:
                        record.tofile(fp)
            if chunks % 5 == 0:
                print(f"      {actual_total:,}/{header.point_count:,} puntos leídos y clasificados...")

        if actual_total == 0:
            raise ValueError("No se pudieron leer puntos del archivo.")
        if actual_total != header.point_count:
            print(f"[aviso] La cabecera indica {header.point_count:,} puntos, pero se procesaron {actual_total:,}.")
        read_spool_seconds = time.perf_counter() - spooling_perf
        print(f"      Lectura/descompresión y clasificación: {read_spool_seconds:.2f} s.")

        layer_meshes: list[tuple[str, Mesh]] = []
        layer_records: list[dict] = []
        mesh_summary: dict[str, dict] = {}
        selected_present = [int(c) for c in np.flatnonzero(class_counts)
                            if (selected_classes is None or int(c) in selected_classes)]
        mesh_phase_perf = time.perf_counter()
        mesh_build_seconds = 0.0
        ply_export_seconds = 0.0
        texture_generation_seconds = 0.0

        for cls in selected_present:
            path = point_files.get(cls)
            if path is None or not path.exists() or path.stat().st_size < 3 * ADAPTIVE_POINT_DTYPE.itemsize:
                layer_records.append({"classification": cls, "name": _class_label(cls),
                                      "points": int(class_counts[cls]), "status": "too_few_points",
                                      "vertices": 0, "triangles": 0, "output": None})
                continue
            point_count = path.stat().st_size // ADAPTIVE_POINT_DTYPE.itemsize
            error_pct = class_error_overrides.get(cls, max_error_percent)
            class_mesh_started = time.perf_counter()
            mesh = _build_adaptive_mesh_from_spool(
                path, point_count,
                class_id=cls,
                max_error_percent=error_pct,
                max_edge_height=max_edge_height,
                max_edge_factor=max_edge_factor,
                max_vertices=max_adaptive_points,
                max_leaf_points=adaptive_max_leaf_points,
                min_leaf_points=adaptive_min_leaf_points,
                preserve_color_detail=bool(preserve_color_detail and color_by in ("rgb", "intensity", "nir")),
                color_split_threshold=color_split_threshold,
                validation_samples=validation_samples,
            )
            edge_margin = _effective_tile_edge_margin(
                mesh, "adaptive", 1.0, max_edge_factor, tile_edge_margin_m, tile_bounds_xy,
            )
            effective_faldon_band = (float(edge_faldon_band_m) if edge_faldon_band_m is not None
                                     else max(edge_margin, 2.0))
            edge_faldon_filter = remove_edge_faldon_faces(
                mesh, outer_bounds_xy=tile_bounds_xy, edge_band_m=effective_faldon_band,
                max_normal_deviation_deg=edge_faldon_angle_deg,
                enabled=edge_faldon_filter_enabled,
            )
            topology_before_repair = mesh_topology_diagnostics(
                mesh, outer_bounds_xy=tile_bounds_xy, boundary_margin_m=edge_margin,
            )
            hole_repair = fill_interior_mesh_holes(
                mesh, outer_bounds_xy=tile_bounds_xy, boundary_margin_m=edge_margin,
            )
            topology_after_repair = mesh_topology_diagnostics(
                mesh, outer_bounds_xy=tile_bounds_xy, boundary_margin_m=edge_margin,
            )
            class_mesh_seconds = time.perf_counter() - class_mesh_started
            mesh_build_seconds += class_mesh_seconds
            if color_by == "classification" and len(mesh.colors):
                mesh.colors[:] = class_palette(np.asarray([cls], dtype=np.uint8))[0]
            texture_info = None
            if (texture_enabled and color_by == "rgb" and has_rgb and len(mesh.faces)
                    and point_count > 0):
                texture_path = texture_dir / f"class_{cls:02d}_{_class_label(cls)}.webp"
                texture_started = time.perf_counter()
                texture_info = create_projected_webp_texture(
                    path, point_count, ADAPTIVE_POINT_DTYPE, mesh, texture_path,
                    max_size=texture_size, quality=texture_quality,
                )
                texture_generation_seconds += time.perf_counter() - texture_started
                texture_info["file"] = texture_path.relative_to(output).as_posix()
                for map_key in ("orm", "normal_map"):
                    if texture_info.get(map_key, {}).get("file"):
                        texture_info[map_key]["file"] = (texture_path.parent / texture_info[map_key]["file"]).relative_to(output).as_posix()
            simp = mesh.simplification or {}
            mesh_filename = _class_mesh_filename(cls)
            mesh_key = f"class_{cls:02d}_{_class_label(cls)}"
            stats = {
                "classification": cls, "name": _class_label(cls),
                "points": int(class_counts[cls]),
                "vertices": int(len(mesh.vertices)), "triangles": int(len(mesh.faces)),
                "max_error_percent": float(error_pct),
                "simplification": simp,
                "hole_repair": hole_repair,
                "edge_faldon_filter": edge_faldon_filter,
                "topology_before_repair": topology_before_repair,
                "topology_after_repair": topology_after_repair,
                "tile_edge_policy": {
                    "source_bounds_xy": list(tile_bounds_xy),
                    "effective_margin_m": float(edge_margin),
                    "custom_margin_requested_m": tile_edge_margin_m,
                    "faldon_filter_angle_deg": float(edge_faldon_angle_deg),
                    "faldon_filter_band_m": float(effective_faldon_band),
                    "outer_surface_stays_open": True,
                    "side_walls_or_bottom_created": False,
                },
            }
            if texture_info is not None:
                stats["texture"] = texture_info
            if len(mesh.faces):
                ply_started = time.perf_counter()
                write_ply_mesh(class_dir / mesh_filename, mesh, header.crs_wkt)
                ply_seconds = time.perf_counter() - ply_started
                ply_export_seconds += ply_seconds
                mesh_name = f"Class {cls:02d} — {_class_label(cls).replace('_', ' ')}"
                layer_meshes.append((mesh_name, mesh))
                stats["status"] = "exported"
                stats["output"] = f"classes/{mesh_filename}"
            else:
                ply_seconds = 0.0
                stats["status"] = simp.get("status", "no_triangles")
                stats["output"] = None
            stats["mesh_build_seconds"] = round(class_mesh_seconds, 3)
            stats["ply_export_seconds"] = round(ply_seconds, 3)
            print(f"      Clase {cls}: {point_count:,} puntos -> {len(mesh.faces):,} caras; "
                  f"huecos interiores rellenados {hole_repair.get('interior_holes_filled', 0)}; "
                  f"aristas de borde {topology_after_repair.get('boundary_edges', 0)} "
                  f"(antes {topology_before_repair.get('boundary_edges', 0)}); "
                  f"mallado {class_mesh_seconds:.2f} s.")
            mesh_summary[mesh_key] = stats
            layer_records.append(stats)

        if not layer_meshes:
            raise ValueError(
                "Ninguna de las clases seleccionadas ha producido una malla triangular. "
                "Comprueba --mesh-classes, --max-edge-factor y la densidad de puntos."
            )

        mesh_phase_seconds = time.perf_counter() - mesh_phase_perf
        origin = ((header.mins[0] + header.maxs[0]) / 2.0,
                  (header.mins[1] + header.maxs[1]) / 2.0, header.mins[2])
        glb_layer_meta = [{"classification": int(r["classification"]),
                           "name": r["name"], "triangles": int(r["triangles"]),
                           "texture": r.get("texture")}
                          for r in layer_records if r.get("status") == "exported"]
        glb_started = time.perf_counter()
        write_glb(output / "model.glb", layer_meshes, origin, header.crs_wkt,
                  metadata={"layers": glb_layer_meta, "only_triangles": True,
                            "reconstruction_method": "adaptive_kd_tree_delaunay"})
        glb_export_seconds = time.perf_counter() - glb_started

        class_summary = [
            {"classification": int(cls), "name": _class_label(int(cls)), "points": int(class_counts[cls]),
             "meshed": bool(int(cls) in selected_present and any(
                 r["classification"] == int(cls) and r.get("status") == "exported" for r in layer_records))}
            for cls in np.flatnonzero(class_counts)
        ]
        outputs = ["model.glb", "metadata.json", "report.txt"] + [
            str(record["output"]) for record in layer_records if record.get("output")
        ] + [
            path for record in layer_records if record.get("texture")
        for path in (record["texture"].get("file"),
                     record["texture"].get("orm", {}).get("file"),
                     record["texture"].get("normal_map", {}).get("file")) if path
        ]
        metadata = {
            "application": "laz2model", "version": __version__, "input": str(source),
            "input_size_bytes": source.stat().st_size, "header": header.to_dict(),
            "actual_points_read": int(actual_total), "chunk_count": int(chunks),
            "color_mode": color_by,
            "performance": {
                "numeric_backend": performance_backend(),
                "numba_acceleration_enabled": performance_backend() == "numba_jit",
                "read_decode_and_spool_seconds": round(read_spool_seconds, 3),
                "mesh_build_seconds": round(mesh_build_seconds, 3),
                "ply_export_seconds": round(ply_export_seconds, 3),
                "texture_generation_seconds": round(texture_generation_seconds, 3),
                "mesh_phase_total_seconds": round(mesh_phase_seconds, 3),
                "glb_export_seconds": round(glb_export_seconds, 3),
                "total_elapsed_seconds": round(time.perf_counter() - started_perf, 3),
            },
            "reconstruction": {
                "method": "adaptive_kd_tree_delaunay",
                "description": "Evaluates geometric plane residual first; smooth high-density nodes collapse globally, while curvature, sharp color residuals and multiscale no-data probes trigger local subdivision before Delaunay triangulation.",
                "fixed_xy_grid_used": False,
                "max_edge_factor": float(max_edge_factor),
                "initial_support_probe_extent_factor": float(max(4.0, max_edge_factor)),
                "max_edge_height_m": float(max_edge_height),
                "max_adaptive_points_per_class": int(max_adaptive_points),
                "adaptive_vertex_budget": "increase plane tolerance only up to the configured per-layer error; after repeated retries color-driven split threshold is relaxed, while per-vertex colors remain",
                "triangle_support_probes": 7,
                "long_face_support_probes": "adaptive barycentric lattice with independent interior and per-edge coverage checks",
                "max_leaf_points": int(adaptive_max_leaf_points),
                "max_leaf_points_role": "smooth nodes are not split only because of size; larger nodes use a denser support-gap probe pattern",
                "min_leaf_points": int(adaptive_min_leaf_points),
                "color_split_threshold": float(color_split_threshold),
                "preserve_color_detail": bool(preserve_color_detail and color_by in ("rgb", "intensity", "nir")),
                "validation_samples": int(validation_samples),
                "validation": ("Disabled by --validation-samples 0." if validation_samples == 0 else
                               "A deterministic sample of source points is checked against the final triangulated surfaces; error values are empirical, not a formal global guarantee."),
                "surface_model": "2.5D per classification (z=f(x,y)); not a watertight solid or vertical-facade reconstruction.",
                "interior_hole_repair": {"enabled": True, "method": "oriented_boundary_loop_fill_v3 plus interior Delaunay support-face restoration",
                                         "scope": "closed interior safe loops are filled; interior nondegenerate support-rejected faces may be restored; convex-hull/tile edges stay open"},
            },
            "classification_meshes": {"selection": "all" if selected_classes is None else sorted(selected_classes),
                                       "layers": layer_records},
            "textures": {
                "enabled": bool(texture_enabled and color_by == "rgb" and has_rgb),
                "source": "original selected-class point RGB",
                "format": "WEBP", "embedded_in_glb": True,
                "max_dimension": int(texture_size), "quality": int(texture_quality),
                "projection": "planar_xy_per_class", "layers": [
                    {"classification": int(r["classification"]), **r["texture"]}
                    for r in layer_records if r.get("texture")
                ],
            },
            "simplification": {
                "max_error_percent": float(max_error_percent),
                "per_class_overrides_percent": {str(cls): pct for cls, pct in sorted(class_error_overrides.items())},
                "definition": "local plane-fit tolerance as a fraction of each layer's Z range, tightened if sampled validation exceeds the configured tolerance",
                "method": "geometry-adaptive k-d tree sampling plus local Delaunay/alpha support filtering",
                "measured_error": ("not measured because --validation-samples is 0" if validation_samples == 0 else
                                   "max and p95 vertical error on a deterministic sample; coverage reports points that fall inside retained triangles"),
                "zero_disables_simplification_for_the_layer": True,
            },
            "tile_edge_policy": {
                "source_bounds_xy": list(tile_bounds_xy),
                "custom_margin_requested_m": tile_edge_margin_m,
                "automatic_margin_rule": "max(0.5 m, max-edge-factor × median original point support spacing), capped at 2% of the smaller source-tile span",
                "surface_edges_remain_open": True,
                "vertical_side_walls_created": False,
            },
            "classification_counts": class_summary, "meshes": mesh_summary,
            "glb_local_origin": {"x": origin[0], "y": origin[1], "z": origin[2]},
            "model_contains_points": False, "outputs": outputs,
            "elapsed_seconds": round(time.time() - started, 2),
            "caveats": [
                "model.glb contains only indexed triangular surfaces; no original point-cloud primitives are embedded.",
                "This adaptive path uses no fixed XY raster grid; the grid path remains selectable with --method grid and may outperform adaptive sampling on regular or mostly planar clouds.",
                "One surface height is modeled per XY within each LAS classification. Multiple overlapping surfaces at the same XY and vertical facades are not represented as a watertight solid.",
                "Mesh topology is measured before/after repair against the full source-tile bounds. Interior holes are filled by interpolation; closed loops that track along the tile-edge safety band, open chains, and exterior notches remain open to avoid artificial edge panels. No vertical side walls or bottom cap are generated.",
                ("Empirical point-to-mesh error validation was disabled by --validation-samples 0." if validation_samples == 0 else
                 "The measured vertical error is estimated on a deterministic source-point sample, not a mathematical global guarantee for every unsampled point."),
                "Class 2 coincident XY returns use a median height; other classes use the upper envelope.",
            ],
        }
        (output / "metadata.json").write_text(json.dumps(metadata, ensure_ascii=False, indent=2), encoding="utf-8")

        report = [
            f"LAZ2MODEL {__version__} — informe de reconstrucción adaptativa", "=" * 58,
            f"Archivo: {source.name}", f"Puntos procesados: {actual_total:,}",
            f"Formato LAS: {header.version}, point format {header.point_format}",
            f"CRS: {header.crs_wkt or 'No disponible en WKT; revisar VLR/GeoTIFF del original'}",
            f"Método: k-d tree adaptativo + triangulación Delaunay; sin rejilla fija",
            f"Modo de color: {color_by}",
            f"Backend numérico: {performance_backend()}",
            f"Lectura/descompresión: {read_spool_seconds:.2f} s; mallado: {mesh_build_seconds:.2f} s; "
            f"PLY: {ply_export_seconds:.2f} s; GLB: {glb_export_seconds:.2f} s.",
            f"Tolerancia base: {max_error_percent:g}% del rango vertical propio de cada clase",
            "Modelo GLB: solo caras triangulares; no contiene puntos originales.", "",
            "Capas generadas:",
        ]
        for record in layer_records:
            simp = record.get("simplification") or {}
            status = "generada" if record.get("status") == "exported" else "sin triángulos"
            line = (f"  Clase {record['classification']:>3} {record['name']}: {record['points']:,} puntos; "
                    f"{record['vertices']:,} vértices, {record['triangles']:,} triángulos; "
                    f"tolerancia {record['max_error_percent']:g}% ({status})")
            validation = simp.get("validation", {})
            if validation and validation.get("sample_count", 0) > 0:
                line += (f"; error máx. muestreado {validation.get('max_vertical_error_m')} m; "
                         f"P95 {validation.get('p95_vertical_error_m')} m; "
                         f"cobertura {validation.get('coverage_percent', 0):.1f}%")
            else:
                line += "; validación empírica desactivada"
            if "point_reduction_percent" in simp:
                line += f"; puntos reducidos {simp['point_reduction_percent']:.1f}%"
            repair = record.get("hole_repair", {})
            line += f"; huecos interiores rellenados {repair.get('interior_holes_filled', 0)} (+{repair.get('triangles_added', 0)} caras)"
            report.append(line)
        report += ["", f"Duración: {metadata['elapsed_seconds']} s", "Consulta metadata.json para todos los detalles."]
        (output / "report.txt").write_text("\n".join(report) + "\n", encoding="utf-8")

        total_triangles = sum(len(mesh.faces) for _, mesh in layer_meshes)
        print(f"[3/3] Listo. GLB con {len(layer_meshes)} capas de malla y {total_triangles:,} triángulos: {output / 'model.glb'}")
        print("      No se han exportado puntos originales ni usado una rejilla XY fija.")
        for record in layer_records:
            if record.get("status") != "exported":
                continue
            simp = record.get("simplification", {})
            validation = simp.get("validation", {})
            validation_text = (
                f"error muestreado {validation.get('max_vertical_error_m')} m; "
                f"cobertura {validation.get('coverage_percent', 0):.1f}%"
                if validation.get("sample_count", 0) > 0 else "validación empírica desactivada"
            )
            print(f"      Clase {record['classification']:>3}: {record['triangles']:,} triángulos; "
                  f"{simp.get('selected_points_after_xy_dedup', 0):,} vértices candidatos; "
                  f"{validation_text}.")
        return metadata


def convert_las_to_model(input_path: str | Path, output_dir: str | Path = "output",
                         resolution: float = 1.0, chunk_size: int = 1_000_000,
                         color_by: str = "rgb", interpolate_distance: float = 1.5,
                         max_edge_height: float = 3.0, max_grid_cells: int = 3_000_000,
                         max_error_percent: float = 5.0,
                         mesh_classes: str | Iterable[int] | None = DEFAULT_MESH_CLASSES,
                         class_error_percent: str | dict[int, float] | None = None,
                         max_class_grid_mb: float = 512.0,
                         mesh_method: str = "adaptive",
                         max_edge_factor: float = 5.0,
                         max_adaptive_points: int = 250_000,
                         adaptive_max_leaf_points: int = 2048,
                         adaptive_min_leaf_points: int = 24,
                         color_split_threshold: float = 40.0,
                         validation_samples: int = 20_000,
                         preserve_color_detail: bool = False,
                         texture_enabled: bool = True,
                         texture_size: int = 1024,
                         texture_quality: int = 78,
                         tile_edge_margin_m: Optional[float] = None,
                         edge_faldon_angle_deg: float = 75.0,
                         edge_faldon_band_m: Optional[float] = None,
                         edge_faldon_filter_enabled: bool = True) -> dict:
    """Convert a LAS/LAZ into a mesh-only GLB plus one PLY mesh per LAS class.

    By default, points are spooled to temporary per-class files, adaptively sampled
    with a point-driven k-d tree and triangulated with Delaunay. ``mesh_method="grid"``
    retains the legacy raster path. The GLB contains triangles only, never raw points.
    """
    started = time.time()
    source = Path(input_path).expanduser().resolve()
    output = Path(output_dir).expanduser().resolve()
    if not source.is_file():
        raise FileNotFoundError(f"No existe el archivo de entrada: {source}")
    if resolution <= 0 or not math.isfinite(resolution):
        raise ValueError("La resolución debe ser un número positivo, en metros.")
    if chunk_size < 1:
        raise ValueError("chunk_size debe ser al menos 1.")
    if not math.isfinite(max_error_percent) or not 0.0 <= max_error_percent <= 100.0:
        raise ValueError("max_error_percent debe estar entre 0 y 100.")
    if color_by not in COLOR_MODES:
        raise ValueError("color_by debe ser rgb, intensity, classification, height o nir.")
    if interpolate_distance < 0 or not math.isfinite(interpolate_distance):
        raise ValueError("interpolate_distance debe ser finito y no negativo.")
    if max_edge_height <= 0 or not math.isfinite(max_edge_height):
        raise ValueError("max_edge_height debe ser finito y positivo.")
    if max_grid_cells < 1:
        raise ValueError("max_grid_cells debe ser al menos 1.")
    if not math.isfinite(max_class_grid_mb) or max_class_grid_mb <= 0:
        raise ValueError("max_class_grid_mb debe ser un número positivo.")
    if mesh_method not in ("adaptive", "grid"):
        raise ValueError("mesh_method debe ser 'adaptive' o 'grid'.")
    if not math.isfinite(max_edge_factor) or max_edge_factor <= 0:
        raise ValueError("max_edge_factor debe ser positivo y finito.")
    if max_adaptive_points < 3:
        raise ValueError("max_adaptive_points debe ser al menos 3.")
    if adaptive_max_leaf_points < 4 or adaptive_min_leaf_points < 4 or adaptive_min_leaf_points >= adaptive_max_leaf_points:
        raise ValueError("Los límites de puntos adaptativos deben cumplir 4 <= min < max.")
    if not math.isfinite(color_split_threshold) or color_split_threshold < 0:
        raise ValueError("color_split_threshold debe ser finito y no negativo.")
    if validation_samples < 0:
        raise ValueError("validation_samples no puede ser negativo.")
    if not 16 <= texture_size <= 4096:
        raise ValueError("texture_size debe estar entre 16 y 4096 píxeles.")
    if not 1 <= texture_quality <= 100:
        raise ValueError("texture_quality debe estar entre 1 y 100.")
    if tile_edge_margin_m is not None and (not math.isfinite(tile_edge_margin_m) or tile_edge_margin_m < 0):
        raise ValueError("tile_edge_margin_m debe ser finito y no negativo.")
    if not math.isfinite(edge_faldon_angle_deg) or not (0.0 < edge_faldon_angle_deg < 90.0):
        raise ValueError("edge_faldon_angle_deg debe estar entre 0 y 90 grados.")
    if edge_faldon_band_m is not None and (not math.isfinite(edge_faldon_band_m) or edge_faldon_band_m < 0):
        raise ValueError("edge_faldon_band_m debe ser finito y no negativo.")

    selected_classes = _parse_mesh_classes(mesh_classes)
    class_error_overrides = _parse_class_error_overrides(class_error_percent)
    header = read_header(source)
    tile_bounds_xy = _source_tile_bounds_xy(header)
    if header.point_count == 0:
        raise ValueError("El archivo no contiene puntos.")
    if mesh_method == "adaptive":
        return _convert_las_to_adaptive_model(
            source, output, header, chunk_size, color_by, max_error_percent,
            selected_classes, class_error_overrides, max_edge_height, max_edge_factor,
            max_adaptive_points, adaptive_max_leaf_points, adaptive_min_leaf_points,
            color_split_threshold, validation_samples, preserve_color_detail,
            texture_enabled, texture_size, texture_quality, tile_edge_margin_m,
            edge_faldon_angle_deg, edge_faldon_band_m, edge_faldon_filter_enabled,
        )
    output.mkdir(parents=True, exist_ok=True)
    class_dir = output / "classes"
    class_dir.mkdir(exist_ok=True)
    _clear_old_outputs(output, class_dir)
    texture_dir = output / "textures"
    need_rgb_texture = bool(texture_enabled and color_by == "rgb" and header.point_format in RGB_FORMATS)
    if need_rgb_texture:
        texture_dir.mkdir(parents=True, exist_ok=True)
    texture_work_ctx = (tempfile.TemporaryDirectory(prefix=".laz2model-texture-work-", dir=output)
                        if need_rgb_texture else None)
    texture_work_dir = Path(texture_work_ctx.name) if texture_work_ctx is not None else None
    texture_point_files: dict[int, Path] = {}

    x0 = math.floor(header.mins[0] / resolution) * resolution
    y0 = math.floor(header.mins[1] / resolution) * resolution
    ncols = max(1, int(math.floor((header.maxs[0] - x0) / resolution)) + 1)
    nrows = max(1, int(math.floor((header.maxs[1] - y0) / resolution)) + 1)
    n_cells = ncols * nrows
    if n_cells > max_grid_cells:
        raise ValueError(
            f"La rejilla requiere {n_cells:,} celdas ({ncols}×{nrows}), por encima del límite de {max_grid_cells:,}. "
            "Aumenta --resolution o --max-grid-cells."
        )

    has_rgb = header.point_format in RGB_FORMATS
    need_ground = selected_classes is None or 2 in selected_classes
    ground_sum = np.zeros(n_cells, dtype=np.float64) if need_ground else None
    ground_count = np.zeros(n_cells, dtype=np.uint32) if need_ground else None
    ground_rgb_sum = (np.zeros((3, n_cells), dtype=np.float32)
                      if need_ground and color_by == "rgb" and has_rgb else None)
    class_max_grids: dict[int, np.ndarray] = {}
    class_color_grids: dict[int, np.ndarray] = {}
    storage_bytes = 0
    grid_budget = int(max_class_grid_mb * 1024 * 1024)
    has_cell_color_mode = color_by in ("rgb", "intensity", "nir")
    ground_color_uses_rgb_mean = color_by == "rgb" and has_rgb

    def is_selected(cls: int) -> bool:
        return selected_classes is None or cls in selected_classes

    def ensure_class_storage(cls: int) -> None:
        nonlocal storage_bytes
        needs_height = cls != 2
        needs_color = has_cell_color_mode and not (cls == 2 and ground_color_uses_rgb_mean)
        add_bytes = (n_cells * np.dtype(np.float32).itemsize if needs_height and cls not in class_max_grids else 0)
        add_bytes += (n_cells * 3 * np.dtype(np.uint8).itemsize if needs_color and cls not in class_color_grids else 0)
        if storage_bytes + add_bytes > grid_budget:
            raise ValueError(
                f"Las rejillas de capas por clasificación superarían --max-class-grid-mb {max_class_grid_mb:g} MB. "
                "Selecciona menos clases con --mesh-classes (por ejemplo 2,6) o aumenta el límite con suficiente RAM."
            )
        if needs_height and cls not in class_max_grids:
            class_max_grids[cls] = np.full(n_cells, -np.inf, dtype=np.float32)
            storage_bytes += class_max_grids[cls].nbytes
        if needs_color and cls not in class_color_grids:
            class_color_grids[cls] = np.zeros((n_cells, 3), dtype=np.uint8)
            storage_bytes += class_color_grids[cls].nbytes

    print(f"[1/3] Cabecera: {header.point_count:,} puntos; LAS {header.version}; formato {header.point_format}; "
          f"resolución {resolution:g} m; rejilla {ncols}×{nrows}.")
    print(f"[2/3] Rasterizando capas seleccionadas ({'todas' if selected_classes is None else ','.join(map(str, sorted(selected_classes)))}); "
          f"simplificación base {max_error_percent:g}%.")
    class_counts = np.zeros(256, dtype=np.int64)
    actual_total = 0
    chunks = 0

    for chunk in _iter_pipeline_chunks(source, header, chunk_size, selected_classes, color_by):
        chunks += 1
        n = len(chunk.x)
        actual_total += int(chunk.source_point_count or n)
        if chunk.source_class_counts is not None:
            class_counts += chunk.source_class_counts
        else:
            class_counts += np.bincount(chunk.classification, minlength=256)[:256]
        flat = _grid_indices(chunk, x0, y0, resolution, ncols, nrows)
        z32 = chunk.z.astype(np.float32, copy=False)
        chunk_colors: Optional[np.ndarray] = None
        if has_cell_color_mode:
            chunk_colors = rgb16_to_rgb8(
                chunk.rgb, n, chunk.intensity, chunk.classification, chunk.z, color_by,
                z_low=header.mins[2], z_high=header.maxs[2], nir=chunk.nir,
            )

        # Keep a compact temporary copy of original selected-class XYZ/RGB so the
        # texture uses the source points rather than the coarser grid's vertex colors.
        if texture_work_dir is not None and chunk_colors is not None:
            for cls0 in np.unique(chunk.classification):
                cls_texture = int(cls0)
                if not is_selected(cls_texture):
                    continue
                tex_mask = chunk.classification == cls_texture
                tex_count = int(np.count_nonzero(tex_mask))
                if not tex_count:
                    continue
                tex_records = np.empty(tex_count, dtype=ADAPTIVE_POINT_DTYPE)
                tex_records["x"] = chunk.x[tex_mask]
                tex_records["y"] = chunk.y[tex_mask]
                tex_records["z"] = chunk.z[tex_mask]
                tex_records["red"] = chunk_colors[tex_mask, 0]
                tex_records["green"] = chunk_colors[tex_mask, 1]
                tex_records["blue"] = chunk_colors[tex_mask, 2]
                tex_path = texture_point_files.get(cls_texture)
                if tex_path is None:
                    tex_path = texture_work_dir / f"class_{cls_texture:03d}.bin"
                    texture_point_files[cls_texture] = tex_path
                with tex_path.open("ab") as fp:
                    tex_records.tofile(fp)

        for cls0 in np.unique(chunk.classification):
            cls = int(cls0)
            if not is_selected(cls):
                continue
            ensure_class_storage(cls)
            mask = chunk.classification == cls
            cls_flat = flat[mask]
            cls_z = z32[mask]

            if cls == 2:
                if ground_sum is not None and ground_count is not None:
                    ground_sum += np.bincount(cls_flat, weights=chunk.z[mask], minlength=n_cells)
                    ground_count += np.bincount(cls_flat, minlength=n_cells).astype(np.uint32, copy=False)
                    if ground_rgb_sum is not None and chunk.rgb is not None:
                        for channel in range(3):
                            ground_rgb_sum[channel] += np.bincount(
                                cls_flat, weights=chunk.rgb[mask, channel].astype(np.float64),
                                minlength=n_cells).astype(np.float32, copy=False)
                if cls in class_color_grids and chunk_colors is not None:
                    _assign_cell_colors(class_color_grids[cls], cls_flat, chunk_colors[mask])
            else:
                color_grid = class_color_grids.get(cls)
                point_colors = chunk_colors[mask] if chunk_colors is not None else None
                _update_max_grid(class_max_grids[cls], cls_flat, cls_z, color_grid, point_colors)

        if chunks % 5 == 0:
            print(f"      {actual_total:,}/{header.point_count:,} puntos procesados...")

    if actual_total == 0:
        raise ValueError("No se pudieron leer puntos del archivo.")
    if actual_total != header.point_count:
        print(f"[aviso] La cabecera indica {header.point_count:,} puntos, pero se procesaron {actual_total:,}.")

    ground_grid: Optional[np.ndarray] = None
    ground_rgb_grid: Optional[np.ndarray] = None
    if need_ground and ground_count is not None and ground_sum is not None and class_counts[2] > 0:
        ground_grid_flat = np.full(n_cells, np.nan, dtype=np.float32)
        occupied = ground_count > 0
        ground_grid_flat[occupied] = (ground_sum[occupied] / ground_count[occupied]).astype(np.float32)
        ground_grid = ground_grid_flat.reshape(nrows, ncols)
        if ground_rgb_sum is not None:
            ground_rgb_grid = _rgb_mean_grid(ground_rgb_sum, ground_count, nrows, ncols)

    layer_meshes: list[tuple[str, Mesh]] = []
    layer_records: list[dict] = []
    mesh_summary: dict[str, dict] = {}
    selected_present = [int(c) for c in np.flatnonzero(class_counts) if is_selected(int(c))]
    texture_generation_seconds = 0.0

    for cls in selected_present:
        if cls == 2:
            grid = ground_grid
            if grid is None:
                layer_records.append({"classification": cls, "name": _class_label(cls),
                                      "points": int(class_counts[cls]), "status": "no_ground_grid",
                                      "vertices": 0, "triangles": 0, "output": None})
                continue
            interp = interpolate_distance
            colors_grid = ground_rgb_grid if ground_rgb_grid is not None else None
            if colors_grid is None and cls in class_color_grids:
                colors_grid = class_color_grids[cls].reshape(nrows, ncols, 3)
        else:
            flat_grid = class_max_grids.get(cls)
            if flat_grid is None:
                continue
            grid = flat_grid.reshape(nrows, ncols).copy()
            grid[~np.isfinite(grid)] = np.nan
            interp = 0.0  # don't invent connections between sparse non-ground classes
            colors_grid = (class_color_grids[cls].reshape(nrows, ncols, 3)
                           if cls in class_color_grids else None)

        if color_by == "height":
            colors_grid = _mesh_color_grid(grid)
        if color_by == "classification":
            colors_grid = None

        error_pct = class_error_overrides.get(cls, max_error_percent)
        mesh = create_mesh(grid, x0, y0, resolution, colors_grid,
                           interp, max_edge_height, error_pct)
        edge_margin = _effective_tile_edge_margin(
            mesh, "grid", resolution, max_edge_factor, tile_edge_margin_m, tile_bounds_xy,
        )
        effective_faldon_band = (float(edge_faldon_band_m) if edge_faldon_band_m is not None
                                 else max(edge_margin, 2.0 * resolution))
        edge_faldon_filter = remove_edge_faldon_faces(
            mesh, outer_bounds_xy=tile_bounds_xy, edge_band_m=effective_faldon_band,
            max_normal_deviation_deg=edge_faldon_angle_deg,
            enabled=edge_faldon_filter_enabled,
        )
        topology_before_repair = mesh_topology_diagnostics(
            mesh, outer_bounds_xy=tile_bounds_xy, boundary_margin_m=edge_margin,
        )
        hole_repair = fill_interior_mesh_holes(
            mesh, outer_bounds_xy=tile_bounds_xy, boundary_margin_m=edge_margin,
        )
        topology_after_repair = mesh_topology_diagnostics(
            mesh, outer_bounds_xy=tile_bounds_xy, boundary_margin_m=edge_margin,
        )
        if color_by == "classification" and len(mesh.colors):
            mesh.colors[:] = class_palette(np.asarray([cls], dtype=np.uint8))[0]
        texture_info = None
        texture_spool = texture_point_files.get(cls)
        if need_rgb_texture and texture_spool is not None and len(mesh.faces):
            texture_point_count = texture_spool.stat().st_size // ADAPTIVE_POINT_DTYPE.itemsize
            texture_path = texture_dir / f"class_{cls:02d}_{_class_label(cls)}.webp"
            texture_started = time.perf_counter()
            texture_info = create_projected_webp_texture(
                texture_spool, texture_point_count, ADAPTIVE_POINT_DTYPE, mesh, texture_path,
                max_size=texture_size, quality=texture_quality,
            )
            texture_generation_seconds += time.perf_counter() - texture_started
            texture_info["file"] = texture_path.relative_to(output).as_posix()
            for map_key in ("orm", "normal_map"):
                if texture_info.get(map_key, {}).get("file"):
                    texture_info[map_key]["file"] = (texture_path.parent / texture_info[map_key]["file"]).relative_to(output).as_posix()

        mesh_key = f"class_{cls:02d}_{_class_label(cls)}"
        stats: dict = {
            "classification": cls, "name": _class_label(cls),
            "points": int(class_counts[cls]), "vertices": int(len(mesh.vertices)),
            "triangles": int(len(mesh.faces)), "max_error_percent": float(error_pct),
            "hole_repair": hole_repair,
            "edge_faldon_filter": edge_faldon_filter,
            "topology_before_repair": topology_before_repair,
            "topology_after_repair": topology_after_repair,
            "tile_edge_policy": {
                "source_bounds_xy": list(tile_bounds_xy),
                "effective_margin_m": float(edge_margin),
                "custom_margin_requested_m": tile_edge_margin_m,
                "faldon_filter_angle_deg": float(edge_faldon_angle_deg),
                "faldon_filter_band_m": float(effective_faldon_band),
                "outer_surface_stays_open": True,
                "side_walls_or_bottom_created": False,
            },
        }
        if mesh.simplification is not None:
            stats["simplification"] = mesh.simplification
        if texture_info is not None:
            stats["texture"] = texture_info
        if len(mesh.faces):
            mesh_filename = _class_mesh_filename(cls)
            write_ply_mesh(class_dir / mesh_filename, mesh, header.crs_wkt)
            mesh_name = f"Class {cls:02d} — {_class_label(cls).replace('_', ' ')}"
            layer_meshes.append((mesh_name, mesh))
            stats["status"] = "exported"
            stats["output"] = f"classes/{mesh_filename}"
        else:
            stats["status"] = "no_triangles"
            stats["output"] = None
        mesh_summary[mesh_key] = stats
        layer_records.append(stats)

    if not layer_meshes:
        raise ValueError(
            "Ninguna de las clases seleccionadas ha producido una malla triangular. "
            "Comprueba --mesh-classes y --resolution. Las clases muy dispersas pueden no formar caras."
        )

    origin = ((header.mins[0] + header.maxs[0]) / 2.0,
              (header.mins[1] + header.maxs[1]) / 2.0, header.mins[2])
    glb_layer_meta = [{"classification": int(record["classification"]),
                       "name": record["name"], "triangles": int(record["triangles"]),
                       "texture": record.get("texture")}
                      for record in layer_records if record.get("status") == "exported"]
    write_glb(output / "model.glb", layer_meshes, origin, header.crs_wkt,
              metadata={"layers": glb_layer_meta, "only_triangles": True,
                        "textures_embedded": bool(need_rgb_texture),
                        "pbr_textures": {"albedo": "baseColorTexture", "orm_channels": {"R": "occlusion", "G": "roughness", "B": "metalness"}, "normal": "normalTexture"}})
    if texture_work_ctx is not None:
        texture_work_ctx.cleanup()
        texture_work_ctx = None

    class_summary = [
        {"classification": int(cls), "name": _class_label(int(cls)), "points": int(class_counts[cls]),
         "meshed": bool(int(cls) in selected_present and any(
             r["classification"] == int(cls) and r.get("status") == "exported" for r in layer_records))}
        for cls in np.flatnonzero(class_counts)
    ]
    outputs = ["model.glb", "metadata.json", "report.txt"] + [
        str(record["output"]) for record in layer_records if record.get("output")
    ] + [
        path for record in layer_records if record.get("texture")
        for path in (record["texture"].get("file"),
                     record["texture"].get("orm", {}).get("file"),
                     record["texture"].get("normal_map", {}).get("file")) if path
    ]
    metadata = {
        "application": "laz2model", "version": __version__, "input": str(source),
        "input_size_bytes": source.stat().st_size, "header": header.to_dict(),
        "actual_points_read": int(actual_total), "resolution_m": float(resolution),
        "grid": {"rows": int(nrows), "columns": int(ncols), "cells": int(n_cells),
                 "origin_x": float(x0), "origin_y": float(y0)},
        "color_mode": color_by,
        "performance": {
            "texture_generation_seconds": round(texture_generation_seconds, 3),
            "total_elapsed_seconds": round(time.perf_counter() - started, 3),
        },
        "tile_edge_policy": {
            "source_bounds_xy": list(tile_bounds_xy),
            "custom_margin_requested_m": tile_edge_margin_m,
            "automatic_margin_rule": "max(0.5 m, 1.5 × grid resolution), capped at 2% of the smaller source-tile span",
            "surface_edges_remain_open": True,
            "vertical_side_walls_created": False,
        },
        "classification_meshes": {"selection": "all" if selected_classes is None else sorted(selected_classes),
                                   "layers": layer_records},
        "textures": {
            "enabled": bool(need_rgb_texture), "source": "original selected-class point RGB",
            "format": "WEBP", "embedded_in_glb": True,
            "max_dimension": int(texture_size), "quality": int(texture_quality),
            "projection": "planar_xy_per_class", "layers": [
                {"classification": int(r["classification"]), **r["texture"]}
                for r in layer_records if r.get("texture")
            ],
        },
        "simplification": {
            "max_error_percent": float(max_error_percent),
            "per_class_overrides_percent": {str(cls): pct for cls, pct in sorted(class_error_overrides.items())},
            "definition": "maximum vertical deviation as a fraction of each classification layer's own Z range",
            "zero_disables_simplification_for_the_layer_unless_overridden": True,
            "method": "adaptive grid patches independently per LAS classification followed by interior-loop hole repair",
            "interior_hole_repair": {"enabled": True, "method": "oriented_boundary_loop_fill_v3 plus enclosed-grid interpolation",
                                     "scope": "interior grid gaps and safe closed loops are filled; cells connected to raster exterior and tile-edge loops stay open"},
            "guarantee": "each accepted patch has a computed vertical error bound no greater than the tolerance configured for that class; hole-fill faces are interpolated from the hole boundary",
        },
        "class_grid_storage": {"allocated_bytes": int(storage_bytes),
                                "limit_mb": float(max_class_grid_mb)},
        "classification_counts": class_summary, "meshes": mesh_summary,
        "glb_local_origin": {"x": origin[0], "y": origin[1], "z": origin[2]},
        "model_contains_points": False,
        "outputs": outputs,
        "elapsed_seconds": round(time.time() - started, 2),
        "caveats": [
            "model.glb contains only indexed triangular surfaces; no original points are embedded.",
            "Each LAS class is rasterized and simplified separately. Class 2 uses mean Z per cell; other classes use maximum Z per cell.",
            "Only classes selected by --mesh-classes are modeled; the default is 2,3,4,5,6,9,11,17. Use 'all' for every classification ID present.",
            "Mesh topology is measured before and after repair; enclosed interior holes are interpolated, while open chains, raster exterior notches and source tile-edge loops remain uncapped to avoid artificial side panels.",
            "Each error percentage is relative to that mesh layer's own vertical range, not absolute altitude or XY extent.",
        ],
    }
    (output / "metadata.json").write_text(json.dumps(metadata, ensure_ascii=False, indent=2), encoding="utf-8")

    report = [
        f"LAZ2MODEL {__version__} — informe de mallas por clasificación (modo grid)", "=" * 48,
        f"Archivo: {source.name}", f"Puntos procesados: {actual_total:,}",
        f"Formato LAS: {header.version}, point format {header.point_format}",
        f"CRS: {header.crs_wkt or 'No disponible en WKT; revisar VLR/GeoTIFF del original'}",
        f"Modo de color: {color_by}; resolución XY: {resolution:g} m",
        f"Clases solicitadas: {'todas' if selected_classes is None else ', '.join(map(str, sorted(selected_classes)))}",
        f"Tolerancia base: {max_error_percent:g}% del rango vertical propio de cada malla",
        "Modelo GLB: solo caras triangulares; no contiene puntos originales.", "",
        "Capas generadas:",
    ]
    for record in layer_records:
        status = "generada" if record.get("status") == "exported" else "sin triángulos"
        line = (f"  Clase {record['classification']:>3} {record['name']}: {record['points']:,} puntos; "
                f"{record['vertices']:,} vértices, {record['triangles']:,} triángulos; "
                f"tolerancia {record['max_error_percent']:g}% ({status})")
        simplification = record.get("simplification")
        if simplification:
            line += (f"; reducción {simplification.get('face_reduction_percent', 0):.1f}%; "
                     f"cota de error {simplification.get('error_bound_m', 0):.4g} m / "
                     f"{simplification.get('allowed_error_m', 0):.4g} m")
        repair = record.get("hole_repair", {})
        line += f"; huecos interiores rellenados {repair.get('interior_holes_filled', 0)} (+{repair.get('triangles_added', 0)} caras)"
        report.append(line)
    report += ["", f"Duración: {metadata['elapsed_seconds']} s", "Consulta metadata.json para todos los detalles."]
    (output / "report.txt").write_text("\n".join(report) + "\n", encoding="utf-8")

    total_triangles = sum(len(mesh.faces) for _, mesh in layer_meshes)
    print(f"[3/3] Listo. GLB con {len(layer_meshes)} capas de malla y {total_triangles:,} triángulos: {output / 'model.glb'}")
    print(f"      No se han exportado puntos originales. Mallas PLY clasificadas: {class_dir}")
    for record in layer_records:
        if record.get("status") != "exported":
            continue
        simp = record.get("simplification")
        repair = record.get("hole_repair", {})
        if simp:
            print(f"      Clase {record['classification']:>3}: {record['triangles']:,} triángulos; "
                  f"huecos interiores rellenados {repair.get('interior_holes_filled', 0)}; "
                  f"reducción {simp.get('face_reduction_percent', 0):.1f}%; "
                  f"error {simp.get('error_bound_m', 0):.4g}/{simp.get('allowed_error_m', 0):.4g} m.")
        else:
            print(f"      Clase {record['classification']:>3}: {record['triangles']:,} triángulos; "
                  f"huecos interiores rellenados {repair.get('interior_holes_filled', 0)}; simplificación desactivada.")
    return metadata
