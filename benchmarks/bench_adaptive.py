#!/usr/bin/env python3
"""Reproducible adaptive-mesh microbenchmark (no LAS/LAZ file required).

Examples:
  python benchmarks/bench_adaptive.py --nside 140 --case curved --repeat 3
  python benchmarks/bench_adaptive.py --nside 140 --case rough --compare-backends

The first invocation of the Numba backend warms its JIT/cache before timed runs.
This measures the mesh-building phase only, not LAZ decompression or file export.
"""
from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
import sys
import time

import numpy as np

# Permit direct execution from a source checkout without requiring pip install -e .
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import laz2model.adaptive_mesh as adaptive  # noqa: E402

NUMBA_AVAILABLE_AT_IMPORT = adaptive.performance_backend() == "numba_jit"


def make_cloud(nside: int, case: str):
    row, col = np.mgrid[0:nside, 0:nside]
    x = col.ravel().astype(np.float64)
    y = row.ravel().astype(np.float64)
    if case == "smooth":
        z = np.zeros_like(x)
    elif case == "curved":
        z = 2.0 * np.sin(x / 12.0) * np.cos(y / 16.0)
    elif case == "rough":
        rng = np.random.default_rng(42)
        z = 1.5 * np.sin(x / 8.0) * np.cos(y / 11.0) + 0.05 * rng.normal(size=x.size)
    else:  # argparse prevents this
        raise ValueError(f"Unknown test case: {case}")
    colors = np.full((len(x), 3), 120, dtype=np.uint8)
    return x, y, z, colors


def mesh_fingerprint(mesh) -> dict[str, str]:
    out = {}
    for key in ("vertices", "faces", "colors"):
        arr = np.ascontiguousarray(getattr(mesh, key))
        out[key] = hashlib.sha256(arr.view(np.uint8)).hexdigest()
    return out


def run_backend(x, y, z, colors, *, use_numba: bool, repeat: int) -> dict:
    if use_numba and not NUMBA_AVAILABLE_AT_IMPORT:
        raise RuntimeError("Numba no está disponible en este entorno; instala requirements.txt.")
    original_flag = adaptive._NUMBA_AVAILABLE
    adaptive._NUMBA_AVAILABLE = bool(use_numba and NUMBA_AVAILABLE_AT_IMPORT)
    kwargs = dict(
        class_id=2,
        max_error_percent=1.0,
        max_edge_height=100.0,
        max_edge_factor=5.0,
        max_vertices=max(250_000, len(x)),
        max_leaf_points=8190,
        min_leaf_points=24,
        preserve_color_detail=False,
        validation_samples=0,
    )
    try:
        # Compile and populate the function cache before measuring the steady state.
        adaptive.build_adaptive_point_mesh(x, y, z, colors, **kwargs)
        durations = []
        result = None
        for _ in range(repeat):
            started = time.perf_counter()
            result = adaptive.build_adaptive_point_mesh(x, y, z, colors, **kwargs)
            durations.append(time.perf_counter() - started)
        assert result is not None
        return {
            "backend": "numba_jit" if adaptive.performance_backend() == "numba_jit" else "numpy_fallback",
            "runs_seconds": [round(x, 6) for x in durations],
            "median_seconds": round(float(np.median(durations)), 6),
            "points_in": int(len(x)),
            "vertices_out": int(len(result.vertices)),
            "triangles_out": int(len(result.faces)),
            "adaptive_splits": int((result.simplification or {}).get("adaptive_splits", 0)),
            "mesh_sha256": mesh_fingerprint(result),
        }
    finally:
        adaptive._NUMBA_AVAILABLE = original_flag


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--nside", type=int, default=140, help="Lado de la nube regular sintética (default: 140).")
    parser.add_argument("--case", choices=("smooth", "curved", "rough"), default="curved")
    parser.add_argument("--repeat", type=int, default=3, help="Repeticiones medidas tras una pasada de calentamiento.")
    parser.add_argument("--compare-backends", action="store_true", help="Mide NumPy y Numba y compara hashes de geometría.")
    args = parser.parse_args()
    if args.nside < 8 or args.repeat < 1:
        parser.error("--nside debe ser >= 8 y --repeat >= 1")

    x, y, z, colors = make_cloud(args.nside, args.case)
    backends = [False, True] if args.compare_backends and NUMBA_AVAILABLE_AT_IMPORT else [NUMBA_AVAILABLE_AT_IMPORT]
    results = [run_backend(x, y, z, colors, use_numba=use_numba, repeat=args.repeat) for use_numba in backends]
    output = {"benchmark": "laz2model_adaptive_microbenchmark", "case": args.case,
              "nside": args.nside, "repeat": args.repeat,
              "includes_laz_decode_or_export": False, "results": results}
    if len(results) == 2:
        output["same_mesh_hashes"] = results[0]["mesh_sha256"] == results[1]["mesh_sha256"]
        output["speedup_numpy_over_numba"] = round(
            results[0]["median_seconds"] / max(results[1]["median_seconds"], 1e-12), 3)
    print(json.dumps(output, ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
