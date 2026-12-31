#!/usr/bin/env python3
"""Benchmark full-attribute reading vs class/attribute-aware LAS/LAZ reading.

Example on the user's own compressed input:
  python benchmarks/bench_reader.py nube.laz --classes 2 --color-by rgb --chunk-size 2000000 --repeat 3

This measures the reader/materialization phase only; it does not build or export a mesh.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path
import statistics
import sys
import time

import numpy as np
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from laz2model.lasio import iter_chunks, read_header  # noqa: E402
from laz2model.pipeline import RGB_FORMATS  # noqa: E402


def parse_classes(value: str):
    if value.strip().lower() == "all":
        return None
    try:
        classes = {int(part.strip()) for part in value.split(",") if part.strip()}
    except ValueError as exc:
        raise argparse.ArgumentTypeError("Usa IDs separados por comas o 'all'.") from exc
    if any(value < 0 or value > 255 for value in classes):
        raise argparse.ArgumentTypeError("Los IDs de clase tienen que estar entre 0 y 255.")
    if not classes:
        raise argparse.ArgumentTypeError("Debes indicar al menos una clase o 'all'.")
    return classes


def run(path: Path, header, chunk_size: int, selected_classes, color_by: str,
        optimized: bool) -> dict:
    if optimized:
        has_rgb = header.point_format in RGB_FORMATS
        has_nir = header.point_format in (8, 10)
        include_rgb = color_by == "rgb" and has_rgb
        include_nir = color_by == "nir" and has_nir
        include_intensity = (color_by == "intensity"
                             or (color_by == "rgb" and not has_rgb)
                             or (color_by == "nir" and not has_nir))
        iterator = iter_chunks(
            path, header, chunk_size, selected_classes=selected_classes,
            include_rgb=include_rgb, include_nir=include_nir,
            include_intensity=include_intensity, include_returns=False,
        )
    else:
        iterator = iter_chunks(path, header, chunk_size)
    started = time.perf_counter()
    source_points = materialized_points = 0
    class_counts = np.zeros(256, dtype=np.int64)
    for chunk in iterator:
        source_points += int(chunk.source_point_count or len(chunk.x))
        materialized_points += len(chunk.x)
        if chunk.source_class_counts is not None:
            class_counts += chunk.source_class_counts
        else:
            class_counts += np.bincount(chunk.classification, minlength=256)[:256]
    return {
        "mode": "class_and_attribute_aware" if optimized else "all_points_all_attributes",
        "seconds": round(time.perf_counter() - started, 6),
        "source_points": source_points,
        "materialized_points": materialized_points,
        "histogram": class_counts.tolist(),
    }


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("input", type=Path, help="Archivo LAS o LAZ que quieres perfilar.")
    parser.add_argument("--classes", default="2", help="IDs de clase separados por comas o 'all' (default: 2).")
    parser.add_argument("--color-by", choices=("rgb", "intensity", "classification", "height", "nir"), default="rgb")
    parser.add_argument("--chunk-size", type=int, default=1_000_000)
    parser.add_argument("--repeat", type=int, default=3)
    args = parser.parse_args()
    if args.chunk_size < 1 or args.repeat < 1:
        parser.error("--chunk-size y --repeat deben ser positivos")
    if not args.input.is_file():
        parser.error(f"No existe el archivo: {args.input}")
    selected_classes = parse_classes(args.classes)
    header = read_header(args.input)
    # Warm both paths once, then alternate measurement order. This reduces bias from
    # operating-system file caching and LAZ decoder initialization.
    run(args.input, header, args.chunk_size, selected_classes, args.color_by, False)
    run(args.input, header, args.chunk_size, selected_classes, args.color_by, True)
    baseline = []
    optimized = []
    for i in range(args.repeat):
        if i % 2 == 0:
            baseline.append(run(args.input, header, args.chunk_size, selected_classes, args.color_by, False))
            optimized.append(run(args.input, header, args.chunk_size, selected_classes, args.color_by, True))
        else:
            optimized.append(run(args.input, header, args.chunk_size, selected_classes, args.color_by, True))
            baseline.append(run(args.input, header, args.chunk_size, selected_classes, args.color_by, False))
    base_hist = baseline[-1]["histogram"]
    if any(item["histogram"] != base_hist for item in baseline + optimized):
        raise RuntimeError("Los recuentos por clasificación no coinciden entre modos; no se puede comparar la medición.")
    base_median = statistics.median(item["seconds"] for item in baseline)
    opt_median = statistics.median(item["seconds"] for item in optimized)
    print(json.dumps({
        "benchmark": "laz2model_reader_materialization",
        "input": str(args.input), "compressed": header.compressed,
        "chunk_size": args.chunk_size, "repeat": args.repeat,
        "selected_classes": "all" if selected_classes is None else sorted(selected_classes),
        "color_by": args.color_by,
        "baseline": {"median_seconds": round(base_median, 6),
                     "materialized_points": baseline[-1]["materialized_points"],
                     "runs_seconds": [round(item["seconds"], 6) for item in baseline]},
        "optimized": {"median_seconds": round(opt_median, 6),
                      "materialized_points": optimized[-1]["materialized_points"],
                      "runs_seconds": [round(item["seconds"], 6) for item in optimized]},
        "speedup": round(base_median / max(opt_median, 1e-12), 3),
        "histograms_identical": True,
        "note": "Only reading/materialization is measured; mesh and PLY/GLB export are excluded.",
    }, ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
