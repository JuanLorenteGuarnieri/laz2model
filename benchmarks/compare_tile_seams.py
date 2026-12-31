#!/usr/bin/env python3
"""Compare Z profiles along matching edges of two laz2model binary PLY meshes.

This QA utility does not weld meshes or add geometry. It reports whether the two
surface edges overlap and the maximum/P95/mean vertical discrepancy. For a useful
comparison, pass the original tile extents recorded in each metadata.json and a
coordinate tolerance large enough to reach the output mesh's edge vertices.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path
import struct
import sys

import numpy as np

# Permit direct execution from the project root without requiring an editable install.
PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from laz2model.geometry import Mesh, compare_adjacent_tile_edges, mesh_topology_diagnostics


def read_binary_triangle_ply(path: Path) -> Mesh:
    """Read the binary little-endian triangular PLY files emitted by laz2model."""
    with path.open("rb") as stream:
        header_lines: list[str] = []
        while True:
            raw = stream.readline()
            if not raw:
                raise ValueError(f"Cabecera PLY incompleta: {path}")
            try:
                line = raw.decode("ascii").strip()
            except UnicodeDecodeError as exc:
                raise ValueError(f"Cabecera PLY no ASCII: {path}") from exc
            header_lines.append(line)
            if line == "end_header":
                break

        if not header_lines or header_lines[0] != "ply":
            raise ValueError(f"No es PLY: {path}")
        if "format binary_little_endian 1.0" not in header_lines:
            raise ValueError("Solo se admiten PLY binary_little_endian 1.0 exportados por laz2model.")
        vertex_count = face_count = None
        current_element = None
        vertex_properties: list[tuple[str, str]] = []
        for line in header_lines:
            parts = line.split()
            if len(parts) == 3 and parts[:2] == ["element", "vertex"]:
                vertex_count, current_element = int(parts[2]), "vertex"
            elif len(parts) == 3 and parts[:2] == ["element", "face"]:
                face_count, current_element = int(parts[2]), "face"
            elif len(parts) == 3 and parts[0] == "property" and current_element == "vertex":
                vertex_properties.append((parts[1], parts[2]))
        if vertex_count is None or face_count is None:
            raise ValueError("Faltan los elementos vertex/face en la cabecera PLY.")
        expected = [("double", "x"), ("double", "y"), ("double", "z"),
                    ("uchar", "red"), ("uchar", "green"), ("uchar", "blue")]
        if vertex_properties != expected:
            raise ValueError("El PLY no tiene el esquema XYZ double + RGB uchar de laz2model.")

        vertex_dtype = np.dtype([
            ("x", "<f8"), ("y", "<f8"), ("z", "<f8"),
            ("red", "u1"), ("green", "u1"), ("blue", "u1"),
        ], align=False)
        vertices_raw = np.fromfile(stream, dtype=vertex_dtype, count=vertex_count)
        if len(vertices_raw) != vertex_count:
            raise ValueError(f"PLY truncado al leer vértices: {path}")
        # laz2model always writes triangles as uchar count=3 followed by 3 uint32 ids.
        face_dtype = np.dtype([("n", "u1"), ("ids", "<u4", (3,))], align=False)
        faces_raw = np.fromfile(stream, dtype=face_dtype, count=face_count)
        if len(faces_raw) != face_count or np.any(faces_raw["n"] != 3):
            raise ValueError(f"Se esperaban {face_count} caras triangulares completas: {path}")

    vertices = np.column_stack((vertices_raw["x"], vertices_raw["y"], vertices_raw["z"]))
    colors = np.column_stack((vertices_raw["red"], vertices_raw["green"], vertices_raw["blue"])).astype(np.uint8)
    faces = np.asarray(faces_raw["ids"], dtype=np.uint32)
    if len(faces) and int(faces.max()) >= len(vertices):
        raise ValueError(f"El PLY contiene índices de vértice fuera de rango: {path}")
    return Mesh(vertices, colors, faces)


def _load_bounds(value: list[float] | None, label: str) -> tuple[float, float, float, float] | None:
    if value is None:
        return None
    if len(value) != 4:
        raise ValueError(f"{label} requiere xmin ymin xmax ymax.")
    bounds = tuple(float(v) for v in value)
    if not np.isfinite(bounds).all() or bounds[2] < bounds[0] or bounds[3] < bounds[1]:
        raise ValueError(f"Límites inválidos para {label}.")
    return bounds


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("tile_a", type=Path, help="PLY del primer tile (normalmente el oeste/norte)")
    parser.add_argument("tile_b", type=Path, help="PLY del tile vecino")
    parser.add_argument("--side-a", choices=("west", "east", "south", "north"), default="east")
    parser.add_argument("--side-b", choices=("west", "east", "south", "north"), default="west")
    parser.add_argument("--bounds-a", type=float, nargs=4, metavar=("XMIN", "YMIN", "XMAX", "YMAX"),
                        help="Extensión XY del primer LAS original, obtenida de metadata.json/header")
    parser.add_argument("--bounds-b", type=float, nargs=4, metavar=("XMIN", "YMIN", "XMAX", "YMAX"),
                        help="Extensión XY del segundo LAS original")
    parser.add_argument("--edge-tolerance", type=float, default=1.0,
                        help="Tolerancia en metros para encontrar los vértices del borde (default: 1 m)")
    parser.add_argument("--max-z-difference", type=float, default=None,
                        help="Umbral opcional de discrepancia máxima en metros; salida 2 si se supera")
    parser.add_argument("--json-out", type=Path, default=None, help="Guardar el informe JSON en este archivo")
    return parser


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    try:
        if args.edge_tolerance < 0 or not np.isfinite(args.edge_tolerance):
            raise ValueError("--edge-tolerance debe ser finito y no negativo.")
        if args.max_z_difference is not None and (args.max_z_difference < 0 or not np.isfinite(args.max_z_difference)):
            raise ValueError("--max-z-difference debe ser finito y no negativo.")
        bounds_a = _load_bounds(args.bounds_a, "--bounds-a")
        bounds_b = _load_bounds(args.bounds_b, "--bounds-b")
        mesh_a = read_binary_triangle_ply(args.tile_a)
        mesh_b = read_binary_triangle_ply(args.tile_b)
        report = {
            "tile_a": str(args.tile_a),
            "tile_b": str(args.tile_b),
            "topology_a": mesh_topology_diagnostics(
                mesh_a, bounds_a, args.edge_tolerance,
            ),
            "topology_b": mesh_topology_diagnostics(
                mesh_b, bounds_b, args.edge_tolerance,
            ),
            "seam": compare_adjacent_tile_edges(
                mesh_a, mesh_b, side_a=args.side_a, side_b=args.side_b,
                coordinate_tolerance=args.edge_tolerance, bounds_a=bounds_a, bounds_b=bounds_b,
            ),
        }
        text = json.dumps(report, ensure_ascii=False, indent=2)
        print(text)
        if args.json_out is not None:
            args.json_out.parent.mkdir(parents=True, exist_ok=True)
            args.json_out.write_text(text + "\n", encoding="utf-8")
        seam = report["seam"]
        if seam["status"] != "ok":
            return 3
        if args.max_z_difference is not None and seam["max_abs_z_difference_m"] > args.max_z_difference:
            return 2
        return 0
    except (OSError, ValueError, KeyError) as exc:
        print(f"ERROR: {exc}", file=sys.stderr)
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
