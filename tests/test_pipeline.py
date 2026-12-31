import json
import struct
from pathlib import Path

import numpy as np
import pytest
from PIL import Image

from laz2model.lasio import read_header, iter_chunks
from laz2model.pipeline import (
    convert_las_to_model, _parse_class_error_overrides, _parse_mesh_classes,
)


def make_synthetic_las(path: Path, skip_ground_center: bool = False) -> int:
    """Create a tiny, uncompressed LAS 1.4 / point-format-8 file without laspy."""
    points = []
    grid_n = 5 if skip_ground_center else 4
    for row in range(grid_n):
        for col in range(grid_n):
            if skip_ground_center and (row, col) == (grid_n // 2, grid_n // 2):
                continue
            xraw = col * 1000 + 200
            yraw = row * 1000 + 200
            zraw = 100_000 + (row + col) * 100
            points.append((xraw, yraw, zraw, 2, (80, 150, 70)))
    for row, col in [(1, 1), (1, 2), (2, 1), (2, 2)]:
        xraw = col * 1000 + 300
        yraw = row * 1000 + 300
        zraw = 100_000 + (row + col) * 100 + 5000
        points.append((xraw, yraw, zraw, 6, (200, 80, 70)))
    xs = [500_000 + p[0] * 0.001 for p in points]
    ys = [4_610_000 + p[1] * 0.001 for p in points]
    zs = [p[2] * 0.001 for p in points]

    h = bytearray(375)
    h[0:4] = b"LASF"
    struct.pack_into("<H", h, 6, 0)  # global encoding
    h[24], h[25] = 1, 4
    h[26:58] = b"laz2model synthetic test".ljust(32, b"\0")
    struct.pack_into("<H", h, 94, 375)  # header size
    struct.pack_into("<I", h, 96, 375)  # point data offset
    struct.pack_into("<I", h, 100, 0)   # VLR count
    h[104] = 8
    struct.pack_into("<H", h, 105, 38)
    struct.pack_into("<I", h, 107, 0)  # legacy point count for extended formats
    struct.pack_into("<3d", h, 131, 0.001, 0.001, 0.001)
    struct.pack_into("<3d", h, 155, 500_000.0, 4_610_000.0, 0.0)
    struct.pack_into("<6d", h, 179, max(xs), min(xs), max(ys), min(ys), max(zs), min(zs))
    struct.pack_into("<Q", h, 247, len(points))

    with path.open("wb") as f:
        f.write(h)
        for i, (xraw, yraw, zraw, cls, rgb) in enumerate(points):
            rec = bytearray(38)
            struct.pack_into("<iiiH", rec, 0, xraw, yraw, zraw, 1000 + i)
            rec[14] = 0x11  # first return / one return
            rec[15] = 0
            rec[16] = cls
            rec[17] = 0
            struct.pack_into("<hH", rec, 18, 0, 1)
            struct.pack_into("<d", rec, 22, float(i))
            struct.pack_into("<H", rec, 30, 0)  # NIR
            struct.pack_into("<HHH", rec, 32, *(v * 257 for v in rgb))
            f.write(rec)
    return len(points)


def _read_glb_json(path: Path) -> dict:
    data = path.read_bytes()
    magic, version, total_length = struct.unpack_from("<4sII", data, 0)
    assert magic == b"glTF" and version == 2 and total_length == len(data)
    json_len, json_type = struct.unpack_from("<I4s", data, 12)
    assert json_type == b"JSON"
    return json.loads(data[20:20 + json_len].decode("utf-8"))


def _read_glb(path: Path) -> tuple[dict, bytes]:
    data = path.read_bytes()
    magic, version, total_length = struct.unpack_from("<4sII", data, 0)
    assert magic == b"glTF" and version == 2 and total_length == len(data)
    json_len, json_type = struct.unpack_from("<I4s", data, 12)
    assert json_type == b"JSON"
    doc = json.loads(data[20:20 + json_len].decode("utf-8"))
    bin_header_offset = 20 + json_len
    bin_len, bin_type = struct.unpack_from("<I4s", data, bin_header_offset)
    assert bin_type == b"BIN\0"
    bin_data = data[bin_header_offset + 8:bin_header_offset + 8 + bin_len]
    return doc, bin_data


def test_header_and_chunk_reader(tmp_path):
    src = tmp_path / "tiny.las"
    count = make_synthetic_las(src)
    hdr = read_header(src)
    assert hdr.point_format == 8
    assert hdr.point_count == count
    assert not hdr.compressed
    chunks = list(iter_chunks(src, hdr, chunk_size=7))
    assert sum(len(c.x) for c in chunks) == count
    assert chunks[0].rgb.shape == (7, 3)
    assert chunks[0].nir is not None and len(chunks[0].nir) == 7
    assert np.all(chunks[0].return_number == 1)
    assert np.all(chunks[0].number_of_returns == 1)
    assert set(np.concatenate([c.classification for c in chunks])) == {2, 6}
    assert np.isclose(chunks[0].x[0], 500000.2)



def test_chunk_reader_filters_requested_classes_before_coordinate_and_attribute_materialization(tmp_path):
    src = tmp_path / "filtered.las"
    make_synthetic_las(src)
    header = read_header(src)
    chunks = list(iter_chunks(
        src, header, chunk_size=100,
        selected_classes={2}, include_rgb=False, include_nir=False,
        include_intensity=False, include_returns=False,
    ))
    assert len(chunks) == 1
    chunk = chunks[0]
    # The source contains 20 returns, but only 16 class-2 coordinates are materialized.
    assert chunk.source_point_count == 20
    assert chunk.source_class_counts[2] == 16
    assert chunk.source_class_counts[6] == 4
    assert chunk.filtered_to_selected_classes is True
    assert len(chunk.x) == len(chunk.y) == len(chunk.z) == 16
    assert set(chunk.classification.tolist()) == {2}
    assert chunk.rgb is None and chunk.nir is None and chunk.intensity is None
    assert chunk.return_number is None and chunk.number_of_returns is None

    # The optimized reader must preserve the exact source records and ordering when
    # the caller asks for attributes; only unselected classes should be removed.
    full = next(iter_chunks(src, header, chunk_size=100))
    filtered_with_attributes = next(iter_chunks(
        src, header, chunk_size=100, selected_classes={2}, include_rgb=True,
        include_nir=True, include_intensity=True, include_returns=True,
    ))
    mask = full.classification == 2
    for field in ("x", "y", "z", "classification", "intensity", "rgb", "nir",
                  "return_number", "number_of_returns"):
        assert np.array_equal(getattr(filtered_with_attributes, field), getattr(full, field)[mask]), field


def test_pipeline_early_filter_preserves_full_source_statistics_and_reports_perf(tmp_path):
    src = tmp_path / "tiny.las"
    count = make_synthetic_las(src)
    out = tmp_path / "early_filtered"
    metadata = convert_las_to_model(
        src, out, chunk_size=100, mesh_classes="2", color_by="classification",
        validation_samples=0,
    )
    assert metadata["actual_points_read"] == count
    assert metadata["classification_counts"]
    counts = {row["classification"]: row["points"] for row in metadata["classification_counts"]}
    assert counts[2] == 16 and counts[6] == 4
    perf = metadata["performance"]
    assert perf["read_decode_and_spool_seconds"] >= 0
    assert perf["mesh_build_seconds"] >= 0
    assert perf["numeric_backend"] in ("numba_jit", "numpy_fallback")
    assert perf["numba_acceleration_enabled"] == (perf["numeric_backend"] == "numba_jit")


def test_glb_contains_only_triangular_class_meshes_and_no_original_points(tmp_path):
    src = tmp_path / "tiny.las"
    count = make_synthetic_las(src)
    out = tmp_path / "out"
    report = convert_las_to_model(src, out, resolution=1.0, chunk_size=7, color_by="rgb")

    assert report["actual_points_read"] == count
    assert report["model_contains_points"] is False
    assert (out / "model.glb").is_file() and (out / "model.glb").stat().st_size > 100
    assert (out / "metadata.json").is_file()
    assert (out / "report.txt").is_file()
    assert (out / "classes" / "class_02_ground_mesh.ply").exists()
    assert (out / "classes" / "class_06_building_mesh.ply").exists()
    for forbidden in ("point_cloud_sampled.ply", "point_cloud_full.ply", "surface_mesh_dsm.ply"):
        assert not (out / forbidden).exists()
    meta = json.loads((out / "metadata.json").read_text(encoding="utf-8"))
    assert meta["meshes"]["class_02_ground"]["triangles"] > 0
    assert meta["meshes"]["class_06_building"]["triangles"] > 0
    assert meta["simplification"]["max_error_percent"] == 5.0

    doc = _read_glb_json(out / "model.glb")
    modes = [p["mode"] for m in doc["meshes"] for p in m["primitives"]]
    assert modes and set(modes) == {4}
    names = {m["name"] for m in doc["meshes"]}
    assert any("Class 02" in name for name in names)
    assert any("Class 06" in name for name in names)
    assert all("point" not in name.lower() for name in names)
    assert doc["asset"]["extras"]["metadata"]["only_triangles"] is True


def test_class_layer_selection_and_per_class_tolerance_overrides(tmp_path):
    src = tmp_path / "tiny.las"
    make_synthetic_las(src)
    out = tmp_path / "selected"
    result = convert_las_to_model(
        src, out, resolution=1.0, chunk_size=8, mesh_classes="2,6",
        max_error_percent=5, class_error_percent="2:1,6:0", mesh_method="grid",
    )
    metadata = json.loads((out / "metadata.json").read_text(encoding="utf-8"))
    assert set(metadata["meshes"]) == {"class_02_ground", "class_06_building"}
    assert metadata["meshes"]["class_02_ground"]["max_error_percent"] == 1.0
    assert metadata["meshes"]["class_06_building"]["max_error_percent"] == 0.0
    assert metadata["meshes"]["class_06_building"]["simplification"]["method"] == "grid_regular_triangulation"
    assert metadata["meshes"]["class_06_building"]["max_error_percent"] == 0.0
    assert metadata["simplification"]["per_class_overrides_percent"] == {"2": 1.0, "6": 0.0}
    doc = _read_glb_json(out / "model.glb")
    assert len(doc["meshes"]) == 2
    assert all(p["mode"] == 4 for m in doc["meshes"] for p in m["primitives"])
    assert result["classification_meshes"]["selection"] == [2, 6]


def test_all_class_selection_is_supported(tmp_path):
    src = tmp_path / "tiny.las"
    make_synthetic_las(src)
    out = tmp_path / "all"
    result = convert_las_to_model(src, out, resolution=1, mesh_classes="all", color_by="classification")
    assert result["classification_meshes"]["selection"] == "all"
    doc = _read_glb_json(out / "model.glb")
    assert len(doc["meshes"]) == 2
    assert {record["classification"] for record in result["classification_meshes"]["layers"]} == {2, 6}



def test_removes_legacy_point_cloud_exports_from_reused_output_folder(tmp_path):
    src = tmp_path / "tiny.las"
    make_synthetic_las(src)
    out = tmp_path / "reused"
    class_dir = out / "classes"
    class_dir.mkdir(parents=True)
    (out / "point_cloud_sampled.ply").write_bytes(b"old point cloud")
    (out / "point_cloud_full.ply").write_bytes(b"old full point cloud")
    (class_dir / "class_02_ground.ply").write_bytes(b"old class points")
    convert_las_to_model(src, out, resolution=1.0, chunk_size=7)
    assert not (out / "point_cloud_sampled.ply").exists()
    assert not (out / "point_cloud_full.ply").exists()
    assert not (class_dir / "class_02_ground.ply").exists()
    assert (class_dir / "class_02_ground_mesh.ply").exists()



def test_class_grid_memory_budget_fails_with_actionable_error(tmp_path):
    src = tmp_path / "tiny.las"
    make_synthetic_las(src)
    with pytest.raises(ValueError, match="--max-class-grid-mb"):
        convert_las_to_model(src, tmp_path / "budget", resolution=1.0, max_class_grid_mb=0.00001,
                             mesh_method="grid")


def test_class_selection_and_tolerance_parsers():
    assert _parse_mesh_classes("2,6,9") == {2, 6, 9}
    assert _parse_mesh_classes("all") is None
    assert _parse_class_error_overrides("2:1.5,6:0") == {2: 1.5, 6: 0.0}
    with pytest.raises(ValueError):
        _parse_mesh_classes("2,300")
    with pytest.raises(ValueError):
        _parse_class_error_overrides("6:101")


def test_rgb_16bit_normalization_and_nir_display():
    from laz2model.geometry import rgb16_to_rgb8
    rgb = np.array([[255 * 256, 128 * 256, 0]], dtype=np.uint16)
    rgb_color = rgb16_to_rgb8(rgb, 1, np.array([0], dtype=np.uint16),
                              np.array([2], dtype=np.uint8), np.array([10.0]), "rgb")
    assert rgb_color.tolist() == [[255, 128, 0]]
    nir_color = rgb16_to_rgb8(None, 2, np.array([99, 99], dtype=np.uint16),
                              np.array([3, 3], dtype=np.uint8), np.array([10.0, 11.0]),
                              "nir", nir=np.array([0, 40000], dtype=np.uint16), nir_low=0, nir_high=40000)
    assert nir_color.tolist() == [[0, 0, 0], [255, 255, 255]]


def test_adaptive_simplification_strongly_reduces_planar_mesh_with_zero_error():
    from laz2model.geometry import create_mesh

    row, col = np.mgrid[0:33, 0:33]
    grid = (0.15 * col + 0.08 * row).astype(np.float32)
    exact = create_mesh(grid, 0, 0, 1, interpolate_distance=0,
                        max_edge_height=100, max_error_percent=0)
    compact = create_mesh(grid, 0, 0, 1, interpolate_distance=0,
                          max_edge_height=100, max_error_percent=5)

    assert len(exact.faces) == 2048
    assert len(compact.faces) <= len(exact.faces) * 0.05
    assert compact.simplification["face_reduction_percent"] > 95
    assert compact.simplification["error_bound_m"] <= compact.simplification["allowed_error_m"]
    assert compact.simplification["error_bound_m"] < 1e-4


def test_adaptive_simplification_respects_configured_error_bound_on_curved_surface():
    from laz2model.geometry import create_mesh

    row, col = np.mgrid[0:33, 0:33]
    grid = (0.15 * col + 0.08 * row + 0.01 * (col - 16) ** 2
            + 0.004 * (row - 16) ** 2).astype(np.float32)
    exact = create_mesh(grid, 0, 0, 1, interpolate_distance=0,
                        max_edge_height=100, max_error_percent=0)
    compact = create_mesh(grid, 0, 0, 1, interpolate_distance=0,
                          max_edge_height=100, max_error_percent=5)

    stats = compact.simplification
    assert 0 < len(compact.faces) < len(exact.faces)
    assert stats["error_bound_m"] <= stats["allowed_error_m"] + 1e-8
    assert stats["coarse_fit_error_max_m"] * 2 <= stats["allowed_error_m"] + 1e-8
    actual_node_error = _max_vertical_error_on_grid_nodes(grid, compact)
    assert actual_node_error <= stats["allowed_error_m"] + 1e-5
    assert stats["face_reduction_percent"] > 50


def test_grid_fills_internal_holes_and_preserves_steep_height_transitions():
    from laz2model.geometry import create_mesh

    row, col = np.mgrid[0:25, 0:25]
    grid = (0.02 * col + 0.01 * row).astype(np.float32)
    grid[10:13, 10:13] = np.nan
    grid[:, 17:] += 20.0
    mesh = create_mesh(grid, 0, 0, 1, interpolate_distance=0,
                       max_edge_height=3, max_error_percent=5)
    assert len(mesh.faces) > 0
    assert mesh.simplification["error_bound_m"] <= mesh.simplification["allowed_error_m"] + 1e-8
    triangles = mesh.vertices[mesh.faces]
    # Interior missing cells are interpolated and included in the surface.
    assert _mesh_contains_xy(mesh, (11.0, 11.0))
    assert mesh.simplification["interior_grid_fill"]["interior_hole_cells_filled"] >= 9
    # The 20 m height transition is retained as adjacent surface cells, rather than
    # deleting the quads and creating a slot in the mesh.
    z_left = np.median(mesh.vertices[np.isclose(mesh.vertices[:, 0], 16.5), 2])
    z_right = np.median(mesh.vertices[np.isclose(mesh.vertices[:, 0], 17.5), 2])
    assert z_right - z_left > 15.0
    assert np.isfinite(triangles).all()


def test_cli_exposes_mesh_layers_and_configurable_simplification_tolerance():
    from laz2model.cli import build_parser

    parser = build_parser()
    defaults = parser.parse_args(["convert", "input.laz"])
    assert defaults.max_error_percent == 5.0
    assert defaults.mesh_classes == "2,3,4,5,6,9,11,17"
    assert defaults.method == "adaptive"
    assert defaults.tile_edge_margin is None
    edge_override = parser.parse_args(["convert", "input.laz", "--tile-edge-margin", "2.5"])
    assert edge_override.tile_edge_margin == 2.5
    assert defaults.preserve_color_detail is False
    configured = parser.parse_args([
        "convert", "input.laz", "--max-error-percent", "1.25",
        "--mesh-classes", "2,6", "--class-error-percent", "2:0.5,6:0",
        "--method", "adaptive", "--max-edge-factor", "4.0", "--preserve-color-detail",
    ])
    assert configured.max_error_percent == 1.25
    assert configured.mesh_classes == "2,6"
    assert configured.class_error_percent == "2:0.5,6:0"
    assert configured.method == "adaptive"
    assert configured.max_edge_factor == 4.0
    assert configured.preserve_color_detail is True



def test_adaptive_point_mesher_uses_irregular_points_and_has_no_raster_requirement():
    from laz2model.adaptive_mesh import build_adaptive_point_mesh

    rng = np.random.default_rng(2026)
    x = rng.uniform(0, 100, 1200)
    y = rng.uniform(0, 100, 1200)
    z = 0.12 * x - 0.08 * y + 4.0
    colors = np.tile(np.array([[120, 150, 100]], dtype=np.uint8), (len(x), 1))
    mesh = build_adaptive_point_mesh(
        x, y, z, colors, class_id=2, max_error_percent=5,
        max_edge_height=100, max_edge_factor=6, validation_samples=5000,
    )
    assert len(mesh.vertices) >= 3
    assert len(mesh.faces) > 0
    assert mesh.simplification["method"] == "adaptive_kd_tree_delaunay"
    assert mesh.simplification["validation"]["coverage_percent"] > 95
    assert mesh.simplification["validation"]["max_vertical_error_m"] < 1e-6
    assert mesh.simplification["point_reduction_percent"] > 50




def test_adaptive_flat_dense_surface_coarsens_far_beyond_fixed_grid():
    from laz2model.adaptive_mesh import build_adaptive_point_mesh

    row, col = np.mgrid[0:80, 0:80]
    x, y = col.ravel().astype(float), row.ravel().astype(float)
    z = 0.015 * x - 0.01 * y
    colors = np.tile(np.array([[120, 140, 110]], dtype=np.uint8), (len(x), 1))
    mesh = build_adaptive_point_mesh(
        x, y, z, colors, class_id=2, max_error_percent=5,
        max_edge_height=100, max_edge_factor=5, validation_samples=1000,
    )
    stats = mesh.simplification
    assert stats["selected_points_after_xy_dedup"] < len(x) * 0.10
    assert stats["validation"]["coverage_percent"] > 95
    assert stats["validation"]["max_vertical_error_m"] < 1e-6
    assert stats["max_leaf_extent_factor"] == 5.0
    assert len(mesh.faces) <= 8  # a globally planar dense cloud should not fragment per point-count leaf


def test_adaptive_flat_surface_does_not_spend_budget_on_unnecessary_subdivision():
    from laz2model.adaptive_mesh import build_adaptive_point_mesh

    row, col = np.mgrid[0:50, 0:50]
    x, y = col.ravel().astype(float), row.ravel().astype(float)
    z = np.zeros_like(x)
    colors = np.tile(np.array([[120, 120, 120]], dtype=np.uint8), (len(x), 1))
    mesh = build_adaptive_point_mesh(
        x, y, z, colors, class_id=2, max_error_percent=5,
        max_edge_height=100, max_edge_factor=5, max_vertices=100,
        validation_samples=100,
    )
    stats = mesh.simplification
    assert stats["selected_points_after_xy_dedup"] <= 100
    assert stats["vertex_budget_retries"] == 0
    assert len(mesh.faces) > 0


def test_adaptive_budget_retry_stays_within_configured_error_tolerance():
    from laz2model.adaptive_mesh import build_adaptive_point_mesh

    row, col = np.mgrid[0:50, 0:50]
    x, y = col.ravel().astype(float), row.ravel().astype(float)
    z = 5.0 * np.sin(x / 6.0) * np.cos(y / 9.0)
    colors = np.tile(np.array([[120, 120, 120]], dtype=np.uint8), (len(x), 1))
    mesh = build_adaptive_point_mesh(
        x, y, z, colors, class_id=2, max_error_percent=40,
        max_edge_height=100, max_edge_factor=5, max_vertices=100,
        validation_samples=500,
    )
    stats = mesh.simplification
    assert stats["selected_points_after_xy_dedup"] <= 100
    assert stats["vertex_budget_retries"] >= 1
    assert stats["effective_plane_tolerance_m"] <= stats["allowed_error_m"] + 1e-9
    assert stats["validation"]["max_vertical_error_m"] <= stats["allowed_error_m"] + 1e-9


def test_adaptive_sampler_subdivides_at_strong_rgb_boundaries():
    from laz2model.adaptive_mesh import build_adaptive_point_mesh

    row, col = np.mgrid[0:40, 0:40]
    x, y = col.ravel().astype(float), row.ravel().astype(float)
    z = 0.1 * np.sin(x / 8.0) + 0.02 * y
    colors = np.tile(np.array([[120, 120, 120]], dtype=np.uint8), (len(x), 1))
    colors[x < 20] = [10, 40, 230]
    colors[x >= 20] = [230, 50, 20]
    mesh = build_adaptive_point_mesh(
        x, y, z, colors, class_id=2, max_error_percent=5,
        max_edge_height=100, max_edge_factor=5, validation_samples=1000,
    )
    assert len(mesh.faces) > 0
    assert mesh.simplification["color_driven_splits"] > 0
    assert mesh.simplification["validation"]["coverage_percent"] > 95


def test_adaptive_sampler_keeps_more_points_for_curvature_than_for_a_plane():
    from laz2model.adaptive_mesh import build_adaptive_point_mesh

    rng = np.random.default_rng(44)
    x = rng.uniform(0, 40, 900)
    y = rng.uniform(0, 40, 900)
    colors = np.tile(np.array([[130, 130, 130]], dtype=np.uint8), (len(x), 1))
    plane = 0.05 * x + 0.03 * y
    hill = plane + 5.0 * np.exp(-((x - 20) ** 2 + (y - 20) ** 2) / 80.0)
    kwargs = dict(class_id=2, max_error_percent=1, max_edge_height=100,
                  max_edge_factor=6, validation_samples=5000)
    plane_mesh = build_adaptive_point_mesh(x, y, plane, colors, **kwargs)
    hill_mesh = build_adaptive_point_mesh(x, y, hill, colors, **kwargs)
    plane_selected = plane_mesh.simplification["selected_points_after_xy_dedup"]
    hill_selected = hill_mesh.simplification["selected_points_after_xy_dedup"]
    assert hill_selected > plane_selected * 1.5
    assert hill_mesh.simplification["validation"]["max_vertical_error_m"] <= hill_mesh.simplification["allowed_error_m"] + 1e-8


def test_adaptive_pipeline_is_default_and_records_geometry_validation(tmp_path):
    src = tmp_path / "tiny.las"
    make_synthetic_las(src)
    out = tmp_path / "adaptive"
    metadata = convert_las_to_model(src, out, chunk_size=7, mesh_classes="2,6")
    assert metadata["version"] == "2.11.0"
    assert metadata["reconstruction"]["fixed_xy_grid_used"] is False
    assert metadata["reconstruction"]["method"] == "adaptive_kd_tree_delaunay"
    assert metadata["model_contains_points"] is False
    for layer in metadata["classification_meshes"]["layers"]:
        if layer.get("status") == "exported":
            validation = layer["simplification"]["validation"]
            assert "coverage_percent" in validation
            assert "max_vertical_error_m" in validation
    doc = _read_glb_json(out / "model.glb")
    assert doc["asset"]["extras"]["metadata"]["reconstruction_method"] == "adaptive_kd_tree_delaunay"
    assert all(p["mode"] == 4 for m in doc["meshes"] for p in m["primitives"])


def test_pipeline_reports_validation_disabled_without_a_fake_zero_coverage(tmp_path):
    src = tmp_path / "tiny.las"
    make_synthetic_las(src)
    out = tmp_path / "no_validation"
    metadata = convert_las_to_model(
        src, out, chunk_size=7, mesh_classes="2", validation_samples=0,
    )
    layer = next(layer for layer in metadata["classification_meshes"]["layers"]
                 if layer.get("status") == "exported")
    validation = layer["simplification"]["validation"]
    assert validation["sample_count"] == 0
    assert validation["coverage_percent"] is None
    assert "Disabled by --validation-samples 0" in metadata["reconstruction"]["validation"]
    report = (out / "report.txt").read_text(encoding="utf-8")
    assert "validación empírica desactivada" in report
    assert "cobertura 0.0%" not in report


def test_adaptive_interior_void_has_no_mesh_hole_after_support_filtering():
    from laz2model.adaptive_mesh import build_adaptive_point_mesh

    row, col = np.mgrid[0:15, 0:15]
    x1, y1 = col.ravel().astype(float), row.ravel().astype(float)
    keep = ~((x1 > 4) & (x1 < 10) & (y1 > 4) & (y1 < 10))
    x, y = x1[keep], y1[keep]
    z = np.zeros_like(x)
    colors = np.tile(np.array([[140, 150, 120]], dtype=np.uint8), (len(x), 1))
    mesh = build_adaptive_point_mesh(
        x, y, z, colors, class_id=2, max_error_percent=5,
        max_edge_height=100, max_edge_factor=2.5, validation_samples=0,
    )
    assert len(mesh.faces) > 0
    # Internal components rejected by support filters are restored. This is a
    # deliberate 2.5D interpolation policy: no face is added beyond the convex hull.
    assert _mesh_contains_xy(mesh, (7.0, 7.0))
    source_hull = np.column_stack((x, y))
    assert mesh.vertices[:, 0].min() >= source_hull[:, 0].min()
    assert mesh.vertices[:, 0].max() <= source_hull[:, 0].max()
    assert mesh.vertices[:, 1].min() >= source_hull[:, 1].min()
    assert mesh.vertices[:, 1].max() <= source_hull[:, 1].max()


def _mesh_contains_xy(mesh, point, epsilon=1e-8):
    """Return whether any final triangle covers an XY point (2.5D face test)."""
    for tri in mesh.vertices[mesh.faces]:
        a, b, c = tri[:, :2]
        den = ((b[1] - c[1]) * (a[0] - c[0])
               + (c[0] - b[0]) * (a[1] - c[1]))
        if abs(den) < 1e-12:
            continue
        u = ((b[1] - c[1]) * (point[0] - c[0])
             + (c[0] - b[0]) * (point[1] - c[1])) / den
        v = ((c[1] - a[1]) * (point[0] - c[0])
             + (a[0] - c[0]) * (point[1] - c[1])) / den
        w = 1.0 - u - v
        if min(u, v, w) >= -epsilon:
            return True
    return False


def test_adaptive_smooth_rgb_gradient_does_not_trigger_false_color_refinement():
    from laz2model.adaptive_mesh import build_adaptive_point_mesh

    row, col = np.mgrid[0:80, 0:80]
    x, y = col.ravel().astype(float), row.ravel().astype(float)
    z = 0.015 * x - 0.01 * y
    colors = np.column_stack((x / 79 * 255, y / 79 * 255, (x + y) / 158 * 255)).astype(np.uint8)
    mesh = build_adaptive_point_mesh(
        x, y, z, colors, class_id=2, max_error_percent=5,
        max_edge_height=100, max_edge_factor=5, validation_samples=1000,
    )
    assert mesh.simplification["color_driven_splits"] == 0
    assert mesh.simplification["selected_points_after_xy_dedup"] < 20
    assert mesh.simplification["validation"]["coverage_percent"] == 100.0


def test_adaptive_preserves_a_real_peak_above_legacy_height_jump_limit():
    from laz2model.adaptive_mesh import build_adaptive_point_mesh

    row, col = np.mgrid[0:80, 0:80]
    x, y = col.ravel().astype(float), row.ravel().astype(float)
    z = np.zeros_like(x)
    peak = int(np.argmin((x - 40) ** 2 + (y - 40) ** 2))
    z[peak] = 10.0
    colors = np.tile(np.array([[120, 140, 110]], dtype=np.uint8), (len(x), 1))
    mesh = build_adaptive_point_mesh(
        x, y, z, colors, class_id=2, max_error_percent=1,
        max_edge_height=3, max_edge_factor=5, validation_samples=1000,
    )
    peak_vertices = np.flatnonzero(mesh.vertices[:, 2] >= 10.0 - 1e-9)
    assert len(peak_vertices) >= 1
    assert np.any(np.isin(mesh.faces, peak_vertices))
    assert mesh.simplification["filter_rejections"]["height_jump"] == 0
    assert mesh.simplification["validation"]["coverage_percent"] > 95.0


def test_adaptive_fills_enclosed_voids_of_multiple_sizes():
    from laz2model.adaptive_mesh import build_adaptive_point_mesh

    row, col = np.mgrid[0:31, 0:31]
    xx, yy = col.ravel().astype(float), row.ravel().astype(float)
    colors_all = np.tile(np.array([[140, 150, 120]], dtype=np.uint8), (len(xx), 1))
    meshes = {}
    for radius in (1, 3):
        keep = ~((xx >= 15 - radius) & (xx <= 15 + radius)
                 & (yy >= 15 - radius) & (yy <= 15 + radius))
        x, y = xx[keep], yy[keep]
        z = np.zeros_like(x)
        colors = colors_all[keep]
        meshes[radius] = build_adaptive_point_mesh(
            x, y, z, colors, class_id=2, max_error_percent=5,
            max_edge_height=100, max_edge_factor=2.5, validation_samples=0,
        )
    assert _mesh_contains_xy(meshes[1], (15, 15))
    assert _mesh_contains_xy(meshes[3], (15, 15))  # larger enclosed voids are interpolated too
    assert meshes[3].simplification["interior_rejected_faces_restored"] >= 1


def test_enclosed_rejected_delaunay_faces_are_restored_but_hull_openings_remain_open():
    from scipy.spatial import Delaunay
    from laz2model.adaptive_mesh import _restore_enclosed_rejected_faces

    row, col = np.mgrid[0:7, 0:7]
    points = np.column_stack((col.ravel().astype(float), row.ravel().astype(float)))
    tri = Delaunay(points)

    keep = np.ones(len(tri.simplices), dtype=bool)
    eligible = np.zeros(len(keep), dtype=bool)
    enclosed = next(i for i, neigh in enumerate(tri.neighbors) if np.all(neigh >= 0))
    keep[enclosed] = False
    eligible[enclosed] = True
    repaired, report = _restore_enclosed_rejected_faces(tri, keep, eligible)
    assert repaired[enclosed]
    assert report["interior_rejected_faces_restored"] == 1
    assert report["rejected_components_enclosed"] == 1

    keep = np.ones(len(tri.simplices), dtype=bool)
    eligible = np.zeros(len(keep), dtype=bool)
    hull_face = next(i for i, neigh in enumerate(tri.neighbors) if np.any(neigh < 0))
    keep[hull_face] = False
    eligible[hull_face] = True
    repaired, report = _restore_enclosed_rejected_faces(tri, keep, eligible)
    assert not repaired[hull_face]
    assert report["interior_rejected_faces_restored"] == 0
    assert report["hull_connected_rejected_faces_preserved"] >= 1


def test_grid_does_not_extrapolate_or_fill_missing_cells_connected_to_tile_edge():
    from laz2model.geometry import create_mesh

    rows, cols = np.mgrid[0:8, 0:8]
    grid = (0.25 * cols + 0.5 * rows).astype(np.float32)
    grid[:1, :] = np.nan
    grid[-1:, :] = np.nan
    grid[:, :1] = np.nan
    grid[:, -1:] = np.nan
    # An actual enclosed hole should fill, but the missing perimeter remains no-data.
    grid[3:5, 3:5] = np.nan
    mesh = create_mesh(grid, 100.0, 200.0, 1.0, interpolate_distance=2.0,
                       max_edge_height=1.0, max_error_percent=0.0)

    assert mesh.simplification["interior_grid_fill"]["interior_hole_cells_filled"] >= 4
    assert mesh.simplification["interior_grid_fill"]["outside_domain_missing_cells_preserved"] > 0
    assert np.min(mesh.vertices[:, 0]) >= 101.5
    assert np.max(mesh.vertices[:, 0]) <= 106.5
    assert np.min(mesh.vertices[:, 1]) >= 201.5
    assert np.max(mesh.vertices[:, 1]) <= 206.5
    assert np.isfinite(mesh.vertices).all()


def test_grid_preserves_steep_cells_instead_of_deleting_them():
    from laz2model.geometry import create_mesh

    rows, cols = np.mgrid[0:6, 0:6]
    grid = (0.1 * rows + 0.1 * cols).astype(np.float32)
    grid[:, 3:] += 40.0
    mesh = create_mesh(grid, 0.0, 0.0, 1.0, interpolate_distance=0,
                       max_edge_height=2.0, max_error_percent=0.0)
    assert len(mesh.faces) == 2 * 5 * 5
    assert mesh.simplification["high_variation_cells_preserved"] > 0
    assert np.isfinite(mesh.vertices[mesh.faces]).all()


def test_tile_edge_profiles_and_adjacent_tile_height_comparison():
    from laz2model.geometry import Mesh, compare_adjacent_tile_edges, mesh_topology_diagnostics

    colors = np.full((4, 3), 120, dtype=np.uint8)
    left_vertices = np.array([[0, 0, 0], [1, 0, 0], [1, 1, 1], [0, 1, 0]], dtype=np.float64)
    right_vertices = np.array([[1, 0, 0], [2, 0, 0], [2, 1, 1], [1, 1, 1]], dtype=np.float64)
    faces = np.array([[0, 1, 2], [0, 2, 3]], dtype=np.uint32)
    left = Mesh(left_vertices, colors.copy(), faces.copy())
    right = Mesh(right_vertices, colors.copy(), faces.copy())
    left_diag = mesh_topology_diagnostics(left)
    assert left_diag["tile_edge_profiles"]["east"]["boundary_edge_segments"] == 1
    seam = compare_adjacent_tile_edges(left, right, "east", "west")
    assert seam["status"] == "ok"
    assert seam["sample_count"] == 2
    assert seam["max_abs_z_difference_m"] == 0.0

    offset_vertices = right_vertices.copy()
    offset_vertices[[0, 3], 2] += 0.75
    offset = Mesh(offset_vertices, colors.copy(), faces.copy())
    seam_offset = compare_adjacent_tile_edges(left, offset, "east", "west")
    assert seam_offset["status"] == "ok"
    assert abs(seam_offset["max_abs_z_difference_m"] - 0.75) < 1e-9
    # The mesher represents surfaces with XY-area triangles only; it does not add
    # vertical side faces to hide the seam mismatch.
    a = left.vertices[left.faces]
    cross = ((a[:, 1, 0] - a[:, 0, 0]) * (a[:, 2, 1] - a[:, 0, 1])
             - (a[:, 1, 1] - a[:, 0, 1]) * (a[:, 2, 0] - a[:, 0, 0]))
    assert np.all(np.abs(cross) > 1e-12)


def test_adaptive_long_face_support_ignores_one_bad_probe_but_checks_dense_edge_support():
    from laz2model.adaptive_mesh import _probe_triangle_source_support

    class OneProbeMissTree:
        """Simulate a single scanline outlier followed by densely supported lattice probes."""
        def __init__(self):
            self.calls = 0

        def query(self, points, k=1, workers=-1):
            distances = np.zeros(len(points), dtype=np.float64)
            if self.calls == 0:
                # The first of the seven coarse probes is unsupported. All dense
                # barycentric probes are supported, so this must not create a pinhole.
                distances[0] = 10.0
            self.calls += 1
            return distances, np.zeros(len(points), dtype=np.int64)

    triangle = np.array([[[0.0, 0.0, 0.0], [20.0, 0.0, 0.0], [0.0, 20.0, 0.0]]])
    supported = _probe_triangle_source_support(
        triangle, np.array([1.0]), OneProbeMissTree(), max_edge_factor=2.5
    )
    assert supported.tolist() == [True]


def test_validation_samples_zero_really_disables_empirical_validation():
    from laz2model.adaptive_mesh import build_adaptive_point_mesh

    row, col = np.mgrid[0:20, 0:20]
    x, y = col.ravel().astype(float), row.ravel().astype(float)
    z = 0.02 * x + 0.01 * y
    colors = np.full((len(x), 3), 120, dtype=np.uint8)
    mesh = build_adaptive_point_mesh(x, y, z, colors, class_id=2, validation_samples=0)
    assert mesh.simplification["validation"]["sample_count"] == 0
    assert mesh.simplification["validation"]["coverage_percent"] is None
    assert mesh.simplification["validation_coverage_met"] is None


def test_adaptive_coverage_retry_uses_stricter_support_extent(monkeypatch):
    import laz2model.adaptive_mesh as adaptive_module

    row, col = np.mgrid[0:25, 0:25]
    x, y = col.ravel().astype(float), row.ravel().astype(float)
    z = 0.01 * x + 0.02 * y
    colors = np.full((len(x), 3), 120, dtype=np.uint8)
    original_select = adaptive_module._adaptive_select_points
    factors = []
    calls = {"validation": 0}

    def tracking_select(*args, **kwargs):
        # max_leaf_extent_factor is the 12th positional argument in this private API.
        factors.append(float(args[11]))
        return original_select(*args, **kwargs)

    def staged_validation(triangulated, sx, sy, sz, sample_indices):
        calls["validation"] += 1
        coverage = 80.0 if calls["validation"] == 1 else 100.0
        return {
            "sample_count": int(len(sample_indices)),
            "covered_count": int(round(len(sample_indices) * coverage / 100.0)),
            "coverage_percent": coverage,
            "max_vertical_error_m": 0.0,
            "p95_vertical_error_m": 0.0,
        }

    monkeypatch.setattr(adaptive_module, "_adaptive_select_points", tracking_select)
    monkeypatch.setattr(adaptive_module, "_validate_sampled_surface", staged_validation)
    mesh = adaptive_module.build_adaptive_point_mesh(
        x, y, z, colors, class_id=2, max_error_percent=5,
        max_edge_height=100, max_edge_factor=5, validation_samples=100,
    )
    assert len(mesh.faces) > 0
    assert calls["validation"] >= 2
    assert factors[1] < factors[0]


def test_adaptive_spool_memmap_closes_even_if_meshing_raises(tmp_path, monkeypatch):
    import laz2model.pipeline as pipeline_module

    path = tmp_path / "class_002.bin"
    records = np.zeros(4, dtype=pipeline_module.ADAPTIVE_POINT_DTYPE)
    records["x"] = [0.0, 1.0, 0.0, 1.0]
    records["y"] = [0.0, 0.0, 1.0, 1.0]
    records["z"] = [0.0, 0.0, 0.0, 0.0]
    records["red"] = records["green"] = records["blue"] = 128
    records.tofile(path)

    original_memmap = np.memmap
    tracked = {}

    def tracking_memmap(*args, **kwargs):
        mapped = original_memmap(*args, **kwargs)
        tracked["mapping"] = mapped._mmap
        return mapped

    def raise_meshing_error(*args, **kwargs):
        raise RuntimeError("root meshing failure")

    monkeypatch.setattr(pipeline_module.np, "memmap", tracking_memmap)
    monkeypatch.setattr(pipeline_module, "build_adaptive_point_mesh", raise_meshing_error)
    with pytest.raises(RuntimeError, match="root meshing failure"):
        pipeline_module._build_adaptive_mesh_from_spool(
            path, len(records), class_id=2, max_error_percent=1,
            max_edge_height=3, max_edge_factor=5, max_vertices=100,
            max_leaf_points=100, min_leaf_points=4, preserve_color_detail=False,
            color_split_threshold=40, validation_samples=0,
        )

    assert tracked["mapping"].closed is True
    # This unlink would fail on Windows if the mmap handle remained open.
    path.unlink()
    assert not path.exists()


def _max_vertical_error_on_grid_nodes(grid, mesh, x_min=0.0, y_min=0.0, resolution=1.0):
    """Independent brute-force surface check for small, complete raster test cases."""
    if len(mesh.faces) == 0:
        return float("inf")
    tri = mesh.vertices[mesh.faces]
    xy = tri[:, :, :2]
    z = tri[:, :, 2]
    x0, y0 = xy[:, 0, 0], xy[:, 0, 1]
    x1, y1 = xy[:, 1, 0], xy[:, 1, 1]
    x2, y2 = xy[:, 2, 0], xy[:, 2, 1]
    den = (y1 - y2) * (x0 - x2) + (x2 - x1) * (y0 - y2)
    max_error = 0.0
    rows, cols = grid.shape
    for r in range(rows):
        y = y_min + (r + 0.5) * resolution
        for c in range(cols):
            x = x_min + (c + 0.5) * resolution
            a = ((y1 - y2) * (x - x2) + (x2 - x1) * (y - y2)) / den
            b = ((y2 - y0) * (x - x2) + (x0 - x2) * (y - y2)) / den
            d = 1.0 - a - b
            hit = (a >= -1e-8) & (b >= -1e-8) & (d >= -1e-8)
            if not np.any(hit):
                continue
            j = int(np.flatnonzero(hit)[0])
            predicted_z = a[j] * z[j, 0] + b[j] * z[j, 1] + d[j] * z[j, 2]
            max_error = max(max_error, abs(float(grid[r, c]) - float(predicted_z)))
    return max_error


def test_compiled_plane_and_color_kernels_match_numpy_reference():
    from laz2model import adaptive_mesh as adaptive_module

    rng = np.random.default_rng(20261231)
    x = rng.uniform(-20, 20, 777)
    y = rng.uniform(-20, 20, 777)
    z = 0.3 * x - 0.12 * y + 0.4 * np.sin(x / 4.0) * np.cos(y / 5.0)
    colors = np.column_stack((x * 3 + 120, y * 2 + 120, (x + y) + 120)).clip(0, 255)
    ref_residual, ref_max, _ = adaptive_module._fit_plane_residual_numpy(x, y, z)
    got_residual, got_max, _ = adaptive_module._fit_plane_residual_values(x, y, z)
    assert np.allclose(got_residual, ref_residual, atol=1e-10, rtol=1e-10)
    assert abs(got_max - ref_max) < 1e-10
    ref_color = adaptive_module._color_plane_residual_numpy(x, y, colors)
    got_color = adaptive_module._color_plane_residual_values(x, y, colors)
    assert abs(got_color - ref_color) < 1e-8


def test_triangle_support_queries_only_faces_rejected_by_fast_filters():
    from laz2model.adaptive_mesh import _probe_triangle_source_support

    class RecordingTree:
        def __init__(self):
            self.queried = 0

        def query(self, points, k=1, workers=1):
            self.queried += len(points)
            return np.zeros(len(points), dtype=np.float64), np.zeros(len(points), dtype=np.int64)

    triangles = np.array([
        [[0.0, 0.0, 0.0], [1.0, 0.0, 0.0], [0.0, 1.0, 0.0]],
        [[10.0, 0.0, 0.0], [11.0, 0.0, 0.0], [10.0, 1.0, 0.0]],
    ])
    tree = RecordingTree()
    result = _probe_triangle_source_support(
        triangles, np.array([1.0, 1.0]), tree, max_edge_factor=2.5,
        candidate_mask=np.array([False, True]),
    )
    assert result.tolist() == [False, True]
    assert tree.queried == 7  # only the candidate triangle's seven quick probes


def test_vertex_budget_does_not_repeat_an_identical_full_tree_pass(monkeypatch):
    from laz2model import adaptive_mesh as adaptive_module
    from laz2model.adaptive_mesh import build_adaptive_point_mesh

    calls = []

    def always_exceed(*args, **kwargs):
        calls.append(1)
        raise adaptive_module._VertexBudgetExceeded("synthetic budget overflow")

    monkeypatch.setattr(adaptive_module, "_adaptive_select_points", always_exceed)
    x = np.arange(10, dtype=np.float64)
    y = np.arange(10, dtype=np.float64) ** 2
    z = np.linspace(0, 1, 10)
    colors = np.full((10, 3), 120, dtype=np.uint8)
    with pytest.raises(ValueError, match="otra pasada no cambiaría los parámetros"):
        build_adaptive_point_mesh(
            x, y, z, colors, class_id=2, max_error_percent=5,
            max_vertices=5, preserve_color_detail=False, validation_samples=0,
        )
    assert len(calls) == 2


def test_numpy_fallback_works_when_numba_is_unavailable(monkeypatch):
    from laz2model import adaptive_mesh as adaptive_module
    from laz2model.adaptive_mesh import build_adaptive_point_mesh

    monkeypatch.setattr(adaptive_module, "_NUMBA_AVAILABLE", False)
    row, col = np.mgrid[0:12, 0:12]
    x, y = col.ravel().astype(float), row.ravel().astype(float)
    z = 0.02 * x + 0.01 * y
    colors = np.full((len(x), 3), 120, dtype=np.uint8)
    mesh = build_adaptive_point_mesh(
        x, y, z, colors, class_id=2, max_error_percent=5,
        validation_samples=50, preserve_color_detail=False,
    )
    assert len(mesh.faces) > 0
    assert adaptive_module.performance_backend() == "numpy_fallback"



def test_rgb_textures_are_webp_embedded_and_have_planar_uvs(tmp_path):
    src = tmp_path / "texture_source.las"
    make_synthetic_las(src)
    out = tmp_path / "textured"
    metadata = convert_las_to_model(
        src, out, chunk_size=7, mesh_classes="2,6", color_by="rgb",
        texture_size=64, texture_quality=90,
    )

    doc, binary = _read_glb(out / "model.glb")
    assert doc["extensionsUsed"] == ["EXT_texture_webp"]
    assert doc["extensionsRequired"] == ["EXT_texture_webp"]
    assert len(doc["images"]) == len(doc["textures"]) == 6
    assert all(image["mimeType"] == "image/webp" and "bufferView" in image
               and "uri" not in image for image in doc["images"])
    assert all("EXT_texture_webp" in texture["extensions"] for texture in doc["textures"])

    for image_doc in doc["images"]:
        view = doc["bufferViews"][image_doc["bufferView"]]
        embedded = binary[view["byteOffset"]:view["byteOffset"] + view["byteLength"]]
        assert embedded.startswith(b"RIFF") and embedded[8:12] == b"WEBP"
        # All three maps are embedded. Albedo should reproduce the constant source RGB.
        if image_doc["name"].endswith("albedo"):
            class_id = int(image_doc["name"].split()[1])
            layer = next(layer for layer in metadata["textures"]["layers"]
                         if layer["classification"] == class_id)
            sidecar = out / layer["file"]
            assert sidecar.read_bytes() == embedded
            with Image.open(sidecar) as image:
                assert image.format == "WEBP"
                assert max(image.size) <= 64
                assert min(image.size) >= 2
                colors = np.asarray(image.convert("RGB"), dtype=np.float64)
                expected = np.array([80, 150, 70] if layer["classification"] == 2 else [200, 80, 70])
                assert np.max(np.abs(colors.mean(axis=(0, 1)) - expected)) < 8

    for mesh_doc in doc["meshes"]:
        primitive = mesh_doc["primitives"][0]
        attrs = primitive["attributes"]
        assert "TEXCOORD_0" in attrs
        assert "COLOR_0" not in attrs  # avoid multiplying source RGB texture by vertex colors
        uv_accessor = doc["accessors"][attrs["TEXCOORD_0"]]
        assert uv_accessor["type"] == "VEC2"
        pos_accessor = doc["accessors"][attrs["POSITION"]]
        assert uv_accessor["count"] == pos_accessor["count"]
        view = doc["bufferViews"][uv_accessor["bufferView"]]
        uv = np.frombuffer(
            binary,
            dtype="<f4",
            count=uv_accessor["count"] * 2,
            offset=view["byteOffset"] + uv_accessor.get("byteOffset", 0),
        ).reshape(-1, 2)
        assert np.isfinite(uv).all()
        assert float(uv.min()) >= 0.0
        assert float(uv.max()) <= 1.0
    assert metadata["textures"]["enabled"] is True
    assert metadata["textures"]["embedded_in_glb"] is True
    for material in doc["materials"]:
        assert "baseColorTexture" in material["pbrMetallicRoughness"]
        assert "metallicRoughnessTexture" in material["pbrMetallicRoughness"]
        assert "occlusionTexture" in material
        assert "normalTexture" in material
    for layer in metadata["textures"]["layers"]:
        with Image.open(out / layer["file"]) as albedo_image:
            expected_size = albedo_image.size
        orm_path = out / layer["orm"]["file"]
        normal_path = out / layer["normal_map"]["file"]
        assert orm_path.is_file() and normal_path.is_file()
        with Image.open(orm_path) as image:
            assert image.format == "WEBP" and image.size == expected_size
            orm = np.asarray(image.convert("RGB"))
            assert np.all(orm[..., 1] == 220)  # roughness 0.86
            assert np.all(orm[..., 2] == 0)    # metalness 0
        with Image.open(normal_path) as image:
            assert image.format == "WEBP" and image.size == expected_size
            normal = np.asarray(image.convert("RGB"), dtype=np.int16)
            assert normal.shape[-1] == 3
            assert np.all(normal[..., 2] >= 127)  # +Z component is encoded in blue


def test_rgb_texture_uvs_match_source_xy_projection(tmp_path):
    src = tmp_path / "texture_uvs.las"
    make_synthetic_las(src)
    out = tmp_path / "texture_uvs_output"
    metadata = convert_las_to_model(src, out, chunk_size=8, mesh_classes="2",
                                    texture_size=64, validation_samples=0)
    doc, binary = _read_glb(out / "model.glb")
    primitive = doc["meshes"][0]["primitives"][0]
    pos_accessor = doc["accessors"][primitive["attributes"]["POSITION"]]
    uv_accessor = doc["accessors"][primitive["attributes"]["TEXCOORD_0"]]
    pos_view = doc["bufferViews"][pos_accessor["bufferView"]]
    uv_view = doc["bufferViews"][uv_accessor["bufferView"]]
    positions = np.frombuffer(binary, dtype="<f4", count=pos_accessor["count"] * 3,
                              offset=pos_view["byteOffset"] + pos_accessor.get("byteOffset", 0)).reshape(-1, 3)
    uvs = np.frombuffer(binary, dtype="<f4", count=uv_accessor["count"] * 2,
                        offset=uv_view["byteOffset"] + uv_accessor.get("byteOffset", 0)).reshape(-1, 2)
    origin = doc["asset"]["extras"]["coordinateOrigin"]
    actual_x = positions[:, 0] + origin["x"]
    actual_y = positions[:, 1] + origin["y"]
    bounds = metadata["textures"]["layers"][0]["source_bounds_xy"]
    expected_u = (actual_x - bounds["min_x"]) / (bounds["max_x"] - bounds["min_x"])
    expected_v = (bounds["max_y"] - actual_y) / (bounds["max_y"] - bounds["min_y"])
    np.testing.assert_allclose(uvs[:, 0], np.clip(expected_u, 0, 1), atol=1e-5)
    np.testing.assert_allclose(uvs[:, 1], np.clip(expected_v, 0, 1), atol=1e-5)


def test_no_texture_option_retains_vertex_rgb_and_removes_stale_webp(tmp_path):
    src = tmp_path / "no_texture_source.las"
    make_synthetic_las(src)
    out = tmp_path / "no_texture"
    convert_las_to_model(src, out, chunk_size=10, mesh_classes="2", texture_size=32)
    assert list((out / "textures").glob("*.webp"))
    convert_las_to_model(src, out, chunk_size=10, mesh_classes="2", texture_enabled=False)
    assert not list((out / "textures").glob("*.webp"))
    doc = _read_glb_json(out / "model.glb")
    assert "EXT_texture_webp" not in doc.get("extensionsUsed", [])
    attrs = doc["meshes"][0]["primitives"][0]["attributes"]
    assert "COLOR_0" in attrs and "TEXCOORD_0" not in attrs


def test_texture_size_and_quality_are_validated(tmp_path):
    src = tmp_path / "invalid_texture_args.las"
    make_synthetic_las(src)
    with pytest.raises(ValueError, match="texture_size"):
        convert_las_to_model(src, tmp_path / "bad_size", texture_size=8192)

    # The upper supported resolution can be configured independently of whether a
    # texture will be emitted in this particular conversion.
    result = convert_las_to_model(
        src, tmp_path / "texture_4096_config", texture_size=4096,
        texture_enabled=False, mesh_classes="2",
    )
    assert result["textures"]["max_dimension"] == 4096
    with pytest.raises(ValueError, match="texture_quality"):
        convert_las_to_model(src, tmp_path / "bad_quality", texture_quality=101)



def test_grid_mode_also_embeds_original_rgb_texture_and_cleans_spool(tmp_path):
    src = tmp_path / "grid_texture_source.las"
    make_synthetic_las(src)
    out = tmp_path / "grid_texture_output"
    result = convert_las_to_model(
        src, out, mesh_method="grid", resolution=1.0, chunk_size=7,
        mesh_classes="2,6", texture_size=32, color_by="rgb",
    )
    assert result["textures"]["enabled"] is True
    assert len(result["textures"]["layers"]) == 2
    doc, binary = _read_glb(out / "model.glb")
    assert len(doc["images"]) == 6
    assert all("TEXCOORD_0" in mesh["primitives"][0]["attributes"] for mesh in doc["meshes"])
    assert not list(out.glob(".laz2model-texture-work-*"))
    assert all((out / layer["file"]).exists() for layer in result["textures"]["layers"])
    assert all((out / layer[map_key]["file"]).exists()
               for layer in result["textures"]["layers"] for map_key in ("orm", "normal_map"))


def test_texture_uv_orientation_matches_north_south_east_west_rgb_corners(tmp_path):
    """The WebP's top-left/right and bottom-left/right must align with XY and UVs."""
    from laz2model.geometry import Mesh
    from laz2model.pipeline import ADAPTIVE_POINT_DTYPE
    from laz2model.textures import create_projected_webp_texture

    # Texture origin is upper-left. In map coordinates, larger Y is north/top.
    source = np.zeros(4, dtype=ADAPTIVE_POINT_DTYPE)
    source["x"] = [0.0, 10.0, 0.0, 10.0]
    source["y"] = [10.0, 10.0, 0.0, 0.0]
    source["z"] = 0.0
    source["red"] = [255, 0, 0, 255]       # NW red, NE green, SW blue, SE yellow
    source["green"] = [0, 255, 0, 255]
    source["blue"] = [0, 0, 255, 0]
    point_file = tmp_path / "texture_points.bin"
    source.tofile(point_file)

    vertices = np.array([
        [0.0, 10.0, 0.0],  # north-west
        [10.0, 10.0, 0.0], # north-east
        [0.0, 0.0, 0.0],   # south-west
        [10.0, 0.0, 0.0],  # south-east
    ], dtype=np.float64)
    mesh = Mesh(
        vertices=vertices,
        colors=np.zeros((4, 3), dtype=np.uint8),
        faces=np.array([[0, 1, 2], [1, 3, 2]], dtype=np.uint32),
    )
    output = tmp_path / "orientation.webp"
    info = create_projected_webp_texture(
        point_file, len(source), ADAPTIVE_POINT_DTYPE, mesh, output,
        max_size=64, quality=100,
    )

    np.testing.assert_allclose(
        mesh.uvs,
        np.array([[0, 0], [1, 0], [0, 1], [1, 1]], dtype=np.float32),
        atol=1e-6,
    )
    with Image.open(output) as image:
        image = image.convert("RGB")
        assert image.size == (64, 64)
        corners = np.array([
            image.getpixel((0, 0)),
            image.getpixel((63, 0)),
            image.getpixel((0, 63)),
            image.getpixel((63, 63)),
        ], dtype=np.int16)
    expected = np.array([
        [255, 0, 0],    # top-left = north-west
        [0, 255, 0],    # top-right = north-east
        [0, 0, 255],    # bottom-left = south-west
        [255, 255, 0],  # bottom-right = south-east
    ], dtype=np.int16)
    assert np.max(np.abs(corners - expected)) <= 8
    assert info["uv_origin"].startswith("upper_left")


def _boundary_edge_count(mesh) -> int:
    faces = np.asarray(mesh.faces, dtype=np.int64)
    if len(faces) == 0:
        return 0
    edges = np.concatenate((faces[:, [0, 1]], faces[:, [1, 2]], faces[:, [2, 0]]), axis=0)
    edges.sort(axis=1)
    _, counts = np.unique(edges, axis=0, return_counts=True)
    return int(np.count_nonzero(counts == 1))


def test_interior_missing_cell_is_filled_but_outer_perimeter_stays_open():
    from laz2model.geometry import Mesh, fill_interior_mesh_holes

    # 4x4 vertices / 3x3 quads with the center quad entirely absent.
    vertices = np.array([[float(x), float(y), 0.1 * x + 0.2 * y]
                         for y in range(4) for x in range(4)], dtype=np.float64)
    colors = np.tile(np.array([[120, 140, 160]], dtype=np.uint8), (len(vertices), 1))
    faces = []
    for row in range(3):
        for col in range(3):
            if (row, col) == (1, 1):
                continue
            a = row * 4 + col
            b, c, d = a + 1, a + 4, a + 5
            faces.extend(((a, b, d), (a, d, c)))
    mesh = Mesh(vertices, colors, np.asarray(faces, dtype=np.uint32))
    report = fill_interior_mesh_holes(mesh)

    assert report["interior_holes_filled"] == 1
    assert report["triangles_added"] == 2
    assert _boundary_edge_count(mesh) == 12  # only the original outer perimeter remains


def test_single_missing_triangle_pinhole_is_filled():
    from laz2model.geometry import Mesh, fill_interior_mesh_holes

    vertices = np.array([[x, y, 0.0] for y in range(4) for x in range(4)], dtype=np.float64)
    colors = np.full((len(vertices), 3), 100, dtype=np.uint8)
    faces = []
    for row in range(3):
        for col in range(3):
            a = row * 4 + col
            b, c, d = a + 1, a + 4, a + 5
            pair = [(a, b, d), (a, d, c)]
            if (row, col) == (1, 1):
                pair = pair[:1]  # remove one triangle from an internal quad
            faces.extend(pair)
    mesh = Mesh(vertices, colors, np.asarray(faces, dtype=np.uint32))
    before = len(mesh.faces)
    report = fill_interior_mesh_holes(mesh)

    assert report["interior_holes_filled"] == 1
    assert report["triangles_added"] == 1
    assert len(mesh.faces) == before + 1
    assert _boundary_edge_count(mesh) == 12  # only the outer perimeter remains

def test_concave_interior_hole_is_triangulated_without_leaving_boundary_edges():
    from laz2model.geometry import Mesh, fill_interior_mesh_holes

    n = 7
    vertices = np.array([[float(x), float(y), 0.05 * x + 0.03 * y]
                         for y in range(n) for x in range(n)], dtype=np.float64)
    colors = np.tile(np.array([[80, 110, 140]], dtype=np.uint8), (len(vertices), 1))
    missing_cells = {(2, 2), (2, 3), (3, 2)}  # one concave L-shaped interior hole
    faces = []
    for row in range(n - 1):
        for col in range(n - 1):
            if (row, col) in missing_cells:
                continue
            a = row * n + col
            b, c, d = a + 1, a + n, a + n + 1
            faces.extend(((a, b, d), (a, d, c)))
    mesh = Mesh(vertices, colors, np.asarray(faces, dtype=np.uint32))
    report = fill_interior_mesh_holes(mesh)
    assert report["interior_holes_filled"] == 1
    assert report["fallback_triangulations"] == 0
    assert _boundary_edge_count(mesh) == 4 * (n - 1)


def test_hole_fill_does_not_cap_disconnected_component_exterior_boundaries():
    from laz2model.geometry import Mesh, fill_interior_mesh_holes

    vertices = np.array([[0, 0, 0], [1, 0, 0], [0, 1, 0],
                         [10, 10, 0], [11, 10, 0], [10, 11, 0]], dtype=np.float64)
    colors = np.full((6, 3), 100, dtype=np.uint8)
    mesh = Mesh(vertices, colors, np.array([[0, 1, 2], [3, 4, 5]], dtype=np.uint32))
    report = fill_interior_mesh_holes(mesh)
    assert report["interior_holes_filled"] == 0
    assert len(mesh.faces) == 2


def test_grid_interior_hole_interpolation_exactly_recovers_a_plane():
    from scipy import ndimage
    from laz2model.geometry import _fill_enclosed_grid_holes

    row, col = np.mgrid[0:13, 0:13]
    expected = (7.0 + 0.3 * col - 0.45 * row).astype(np.float32)
    source = expected.copy()
    source[4:9, 4:9] = np.nan
    valid = np.isfinite(source)
    domain = ndimage.binary_fill_holes(valid, structure=np.ones((3, 3), dtype=bool))
    filled, output_valid, report = _fill_enclosed_grid_holes(source, valid, domain)
    missing = ~valid
    assert np.all(output_valid[missing])
    assert np.max(np.abs(filled[missing] - expected[missing])) < 1e-5
    assert report["interior_hole_cells_filled"] == 25
    assert report["outside_domain_missing_cells_preserved"] == 0


def test_hole_fill_leaves_loop_near_original_tile_edge_open_to_avoid_panel():
    from laz2model.geometry import Mesh, fill_interior_mesh_holes

    n = 7
    vertices = np.array([[float(x), float(y), 0.4 * x + 0.1 * y + (3.0 if x == 0 else 0.0)]
                         for y in range(n) for x in range(n)], dtype=np.float64)
    colors = np.full((len(vertices), 3), 110, dtype=np.uint8)
    faces = []
    # Closed one-cell hole one unit from the left mesh edge, while the full-source
    # footprint extends one metre further west. Treat it as edge-adjacent, not as a
    # cavity to cap; this protects neighboring tiles from artificial sloped panels.
    for row in range(n - 1):
        for col in range(n - 1):
            if (row, col) == (2, 1):
                continue
            a = row * n + col
            b, c, d = a + 1, a + n, a + n + 1
            faces.extend(((a, b, d), (a, d, c)))
    mesh = Mesh(vertices, colors, np.asarray(faces, dtype=np.uint32))
    before = len(mesh.faces)
    report = fill_interior_mesh_holes(
        mesh, outer_bounds_xy=(-0.5, 0.0, 6.0, 6.0), boundary_margin_m=1.6,
    )
    assert len(mesh.faces) == before
    assert report["interior_holes_filled"] == 0
    assert report["outer_boundary_loops_skipped"] >= 1
    assert report["outer_boundary_policy"] == "keep_open_no_edge_caps_or_side_walls"


def test_adaptive_and_grid_pipeline_report_interior_hole_repair(tmp_path):
    src = tmp_path / "hole_repair_pipeline.las"
    make_synthetic_las(src)
    for method in ("adaptive", "grid"):
        output = tmp_path / f"result_{method}"
        meta = convert_las_to_model(
            src, output, mesh_method=method, resolution=1.0, chunk_size=7,
            mesh_classes="2", texture_enabled=False, validation_samples=0,
            tile_edge_margin_m=(0.75 if method == "grid" else None),
        )
        layer = meta["classification_meshes"]["layers"][0]
        assert layer["hole_repair"]["enabled"] is True
        assert layer["hole_repair"]["method"] == "oriented_boundary_loop_fill_v3"
        assert layer["topology_before_repair"]["boundary_edges"] >= 0
        assert layer["topology_after_repair"]["boundary_edges"] >= 0
        assert "boundary_edges_large_z_jump" in layer["topology_after_repair"]
        assert layer["tile_edge_policy"]["outer_surface_stays_open"] is True
        assert layer["tile_edge_policy"]["side_walls_or_bottom_created"] is False
        assert layer["tile_edge_policy"]["source_bounds_xy"] == meta["tile_edge_policy"]["source_bounds_xy"]
        assert layer["hole_repair"]["source_tile_bounds_xy"] == meta["tile_edge_policy"]["source_bounds_xy"]
        assert layer["topology_after_repair"]["tile_edge_margin_m"] == layer["tile_edge_policy"]["effective_margin_m"]
        if method == "grid":
            assert layer["tile_edge_policy"]["effective_margin_m"] == 0.75

def test_grid_fills_internal_gap_caused_by_ground_classification_separation(tmp_path):
    src = tmp_path / "ground_class_hole.las"
    make_synthetic_las(src, skip_ground_center=True)
    out = tmp_path / "ground_class_hole_grid"
    meta = convert_las_to_model(
        src, out, mesh_method="grid", resolution=1.0, chunk_size=7,
        mesh_classes="2", interpolate_distance=0.0, texture_enabled=False,
    )
    layer = meta["classification_meshes"]["layers"][0]
    assert layer["hole_repair"]["enabled"] is True
    # Interior raster holes are filled before triangulation; the common topological
    # repair remains as a last line of defense for any cycles left after meshing.
    grid_fill = layer["simplification"]["interior_grid_fill"]
    assert grid_fill["interior_hole_cells_filled"] >= 1
    assert (out / layer["output"]).exists()



def test_tile_seam_qa_script_compares_exported_ply_meshes(tmp_path):
    import subprocess
    import sys
    from laz2model.geometry import Mesh, write_ply_mesh

    colors = np.full((4, 3), 100, dtype=np.uint8)
    left_vertices = np.array([[0, 0, 0], [1, 0, 0], [1, 1, 1], [0, 1, 0]], dtype=np.float64)
    right_vertices = np.array([[1, 0, 0.75], [2, 0, 0.75], [2, 1, 1.75], [1, 1, 1.75]], dtype=np.float64)
    faces = np.array([[0, 1, 2], [0, 2, 3]], dtype=np.uint32)
    left, right = Mesh(left_vertices, colors.copy(), faces.copy()), Mesh(right_vertices, colors.copy(), faces.copy())
    left_path, right_path = tmp_path / "left.ply", tmp_path / "right.ply"
    write_ply_mesh(left_path, left)
    write_ply_mesh(right_path, right)
    report_path = tmp_path / "seam.json"
    script = Path(__file__).resolve().parents[1] / "benchmarks" / "compare_tile_seams.py"
    result = subprocess.run([
        sys.executable, str(script), str(left_path), str(right_path),
        "--bounds-a", "0", "0", "1", "1", "--bounds-b", "1", "0", "2", "1",
        "--edge-tolerance", "0.01", "--max-z-difference", "0.5", "--json-out", str(report_path),
    ], capture_output=True, text=True, check=False)
    assert result.returncode == 2, result.stderr
    report = json.loads(report_path.read_text(encoding="utf-8"))
    assert report["seam"]["status"] == "ok"
    assert report["seam"]["max_abs_z_difference_m"] == pytest.approx(0.75)
    assert report["topology_a"]["tile_bounds_source"] == "source_tile_header"


def test_texture_webp_accepts_4096_max_dimension(tmp_path):
    from PIL import Image
    from laz2model.geometry import Mesh
    from laz2model.pipeline import ADAPTIVE_POINT_DTYPE
    from laz2model.textures import create_projected_webp_texture

    # Extreme aspect ratio keeps the image small in memory while exercising the 4096 cap.
    source = np.zeros(4, dtype=ADAPTIVE_POINT_DTYPE)
    source["x"] = [0.0, 10000.0, 0.0, 10000.0]
    source["y"] = [2.0, 2.0, 0.0, 0.0]
    source["z"] = 0.0
    source["red"] = [255, 0, 0, 255]
    source["green"] = [0, 255, 0, 255]
    source["blue"] = [0, 0, 255, 0]
    point_file = tmp_path / "texture_4096_points.bin"
    source.tofile(point_file)
    vertices = np.array([[0, 2, 0], [10000, 2, 0], [0, 0, 0], [10000, 0, 0]], dtype=np.float64)
    mesh = Mesh(vertices, np.zeros((4, 3), dtype=np.uint8),
                np.array([[0, 1, 2], [1, 3, 2]], dtype=np.uint32))
    output = tmp_path / "texture_4096.webp"
    info = create_projected_webp_texture(
        point_file, 4, ADAPTIVE_POINT_DTYPE, mesh, output, max_size=4096, quality=80,
    )
    assert info["max_dimension"] == 4096
    assert max(info["width"], info["height"]) == 4096
    assert output.exists() and output.stat().st_size > 0
    with Image.open(output) as image:
        assert max(image.size) == 4096
    assert mesh.uvs is not None and np.isfinite(mesh.uvs).all()


def test_boundary_notch_is_not_capped_and_topology_is_reported():
    from laz2model.geometry import Mesh, fill_interior_mesh_holes, mesh_topology_diagnostics

    n = 5
    vertices = np.array([[float(x), float(y), 0.3 * x + 0.1 * y + (2.0 if x == 0 else 0.0)]
                         for y in range(n) for x in range(n)], dtype=np.float64)
    colors = np.full((len(vertices), 3), 120, dtype=np.uint8)
    faces = []
    # Build a continuous regular surface except one missing quad on the outer edge.
    for row in range(n - 1):
        for col in range(n - 1):
            if (row, col) == (0, 1):
                continue
            a = row * n + col
            b, c, d = a + 1, a + n, a + n + 1
            faces.extend(((a, b, d), (a, d, c)))
    mesh = Mesh(vertices, colors, np.asarray(faces, dtype=np.uint32))
    before_faces = len(mesh.faces)
    before = mesh_topology_diagnostics(mesh)
    repair = fill_interior_mesh_holes(mesh)
    after = mesh_topology_diagnostics(mesh)

    # An open notch connected to the outside is not an interior hole and must not
    # be capped with a triangle fan (which can become a tile-edge panel).
    assert len(mesh.faces) == before_faces
    assert repair["interior_holes_filled"] == 0
    assert before["boundary_edges"] > 4 * (n - 1)
    assert after["boundary_edges"] == before["boundary_edges"]
    assert after["boundary_vertices_on_xy_envelope"] > 0


def test_topology_diagnostics_measure_closed_pinhole_before_and_after_repair():
    from laz2model.geometry import Mesh, fill_interior_mesh_holes, mesh_topology_diagnostics

    n = 5
    vertices = np.array([[float(x), float(y), 0.02 * x + 0.04 * y]
                         for y in range(n) for x in range(n)], dtype=np.float64)
    colors = np.full((len(vertices), 3), 100, dtype=np.uint8)
    faces = []
    for row in range(n - 1):
        for col in range(n - 1):
            a = row * n + col
            b, c, d = a + 1, a + n, a + n + 1
            pair = [(a, b, d), (a, d, c)]
            if (row, col) == (1, 1):
                pair = pair[:1]
            faces.extend(pair)
    mesh = Mesh(vertices, colors, np.asarray(faces, dtype=np.uint32))
    before = mesh_topology_diagnostics(mesh)
    report = fill_interior_mesh_holes(mesh)
    after = mesh_topology_diagnostics(mesh)
    assert before["boundary_edges"] == 4 * (n - 1) + 3
    assert report["interior_holes_filled"] == 1
    assert after["boundary_edges"] == 4 * (n - 1)


def test_edge_faldon_filter_removes_perpendicular_edge_face_but_keeps_interior_face():
    from laz2model.geometry import Mesh, remove_edge_faldon_faces

    # Flat interior surface provides a stable mean normal near +Z.
    vertices = np.array([
        [0.0, 0.0, 0.0], [1.0, 0.0, 0.0], [1.0, 1.0, 0.0], [0.0, 1.0, 0.0],
        [2.0, 0.0, 0.0], [2.0, 1.0, 10.0], [1.0, 1.0, 0.0],
        [0.8, 0.8, 0.0], [1.2, 0.8, 10.0], [1.0, 1.2, 0.0],
    ], dtype=np.float64)
    faces = np.array([
        [0, 1, 2], [0, 2, 3],  # interior flat
        [4, 5, 6],             # steep face touching east edge: faldon candidate
        [7, 8, 9],             # steep interior face: must be preserved
    ], dtype=np.uint32)
    mesh = Mesh(vertices=vertices, colors=np.zeros((len(vertices), 3), dtype=np.uint8), faces=faces)
    report = remove_edge_faldon_faces(
        mesh, outer_bounds_xy=(0.0, 0.0, 2.0, 2.0), edge_band_m=0.05,
        max_normal_deviation_deg=75.0,
    )
    assert report["removed_faces"] == 1
    assert report["remaining_faces"] == 3
    assert report["reference_normal"][2] > 0.99
    assert [7, 8, 9] in mesh.faces.tolist()
    assert [4, 5, 6] not in mesh.faces.tolist()


def test_edge_faldon_filter_noop_on_flat_mesh():
    from laz2model.geometry import Mesh, remove_edge_faldon_faces
    vertices = np.array([[0, 0, 0], [1, 0, 0], [1, 1, 0], [0, 1, 0]], dtype=np.float64)
    mesh = Mesh(vertices, np.zeros((4, 3), dtype=np.uint8), np.array([[0, 1, 2], [0, 2, 3]], dtype=np.uint32))
    report = remove_edge_faldon_faces(mesh, (0.0, 0.0, 1.0, 1.0), 0.1, 75.0)
    assert report["removed_faces"] == 0
    assert len(mesh.faces) == 2
