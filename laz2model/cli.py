from __future__ import annotations
import argparse
import json
import sys
from pathlib import Path

from .lasio import read_header
from .pipeline import (
    DEFAULT_MESH_CLASSES, convert_las_to_model,
)


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="laz2model",
        description="Reconstruye superficies LAS/LAZ en mallas adaptativas por clasificación; el GLB no incluye puntos originales.",
    )
    sub = parser.add_subparsers(dest="command")
    inspect = sub.add_parser("inspect", help="Inspecciona la cabecera sin descomprimir la nube.")
    inspect.add_argument("input", type=Path, help="Archivo .las o .laz")
    convert = sub.add_parser("convert", help="Convierte una nube LAS/LAZ en mallas clasificadas simplificadas.")
    convert.add_argument("input", type=Path, help="Archivo .las o .laz")
    convert.add_argument("-o", "--output", type=Path, default=Path("output"), help="Carpeta de resultados (default: output)")
    convert.add_argument("--method", choices=("adaptive", "grid"), default="adaptive",
                         help="Reconstrucción adaptativa basada en puntos (default) o método raster legado (grid).")
    convert.add_argument("--resolution", type=float, default=1.0, help="Resolución XY del método grid en metros (default: 1.0)")
    convert.add_argument("--chunk-size", type=int, default=1_000_000, help="Puntos leídos por bloque (default: 1000000)")
    convert.add_argument("--color-by", choices=("rgb", "intensity", "classification", "height", "nir"), default="rgb",
                         help="Color de cada capa (rgb, intensity, classification, height o nir; default: rgb)")
    convert.add_argument("--mesh-classes", default=DEFAULT_MESH_CLASSES,
                         help="IDs de clasificación que se modelarán, separados por comas, o 'all' (default: 2,3,4,5,6,9,11,17)")
    convert.add_argument("--interpolate-distance", type=float, default=1.5,
                         help="Parámetro legado conservado por compatibilidad; los huecos interiores de grid se interpolan todos sin extrapolar el borde (default: 1.5)")
    convert.add_argument("--max-edge-height", type=float, default=3.0,
                         help="Umbral que solo limita el coarsening de celdas grid; no elimina celdas de altura variable (default: 3 m)")
    convert.add_argument("--tile-edge-margin", type=float, default=None,
                         help="Banda en metros para tratar bucles cercanos al borde del tile como borde exterior y dejarlos abiertos; auto por defecto, 0 solo protege el borde exacto")
    convert.add_argument("--edge-faldon-angle", type=float, default=75.0,
                         help="Elimina caras en la banda del borde cuya normal se desvía al menos este ángulo de la normal media de la superficie (grados; default: 75)")
    convert.add_argument("--edge-faldon-band", type=float, default=None,
                         help="Anchura en metros de la banda donde eliminar faldones; auto por defecto según método/resolución")
    convert.add_argument("--no-edge-faldon-filter", action="store_true",
                         help="Desactiva el filtro angular de caras en el perímetro")
    convert.add_argument("--max-error-percent", type=float, default=5.0,
                         help="Error vertical máximo de simplificación como %% del rango Z de cada capa (0 desactiva; default: 5)")
    convert.add_argument("--class-error-percent", default="",
                         help="Sobrescribir tolerancia por clase; formato clase:porcentaje, ej. '2:1,6:0' (0 desactiva simplificación de esa clase)")
    convert.add_argument("--max-grid-cells", type=int, default=3_000_000,
                         help="Límite de celdas del raster (default: 3M)")
    convert.add_argument("--max-class-grid-mb", type=float, default=512.0,
                         help="RAM máxima estimada para rejillas de capas por clasificación en MB (solo grid; default: 512)")
    convert.add_argument("--max-edge-factor", type=float, default=5.0,
                         help="Factor local para subdivisión, soporte de caras y detección de huecos (adaptive; default: 5)")
    convert.add_argument("--max-adaptive-points", type=int, default=250_000,
                         help="Presupuesto de vértices candidatos por clase; amplía hojas suaves si hace falta (default: 250000)")
    convert.add_argument("--adaptive-max-leaf-points", type=int, default=2048,
                         help="Nodos adaptativos grandes usan más sondas para detectar huecos; el tamaño por sí solo no divide un plano (default: 2048)")
    convert.add_argument("--adaptive-min-leaf-points", type=int, default=24,
                         help="Resolución mínima de puntos en regiones rugosas (default: 24)")
    convert.add_argument("--preserve-color-detail", action="store_true",
                         help="Permite que bordes/textura RGB-NIR intensos subdividan la malla (más caras; desactivado por defecto)")
    convert.add_argument("--color-split-threshold", type=float, default=40.0,
                         help="Residuo P95 de color respecto a un gradiente espacial suave que activa subdivisión local con --preserve-color-detail (default: 40)")
    convert.add_argument("--validation-samples", type=int, default=20_000,
                         help="Puntos originales comprobados contra la malla final por clase (0 desactiva; default: 20000)")
    convert.add_argument("--texture-size", type=int, default=1024,
                         help="Dimensión máxima de textura RGB WebP en píxeles (16–4096; default: 1024)")
    convert.add_argument("--texture-quality", type=int, default=78,
                         help="Calidad de compresión WebP, 1–100 (menor ocupa menos; default: 78)")
    convert.add_argument("--no-texture", action="store_true",
                         help="Desactiva la textura WebP y conserva colores por vértice en el GLB")
    return parser


def main(argv: list[str] | None = None) -> int:
    parser = build_parser()
    raw_argv = list(sys.argv[1:] if argv is None else argv)
    # Optional command name: `laz2model input.laz -o result` is shorthand for convert.
    if raw_argv and raw_argv[0] not in {"convert", "inspect", "-h", "--help"}:
        raw_argv = ["convert"] + raw_argv
    args = parser.parse_args(raw_argv)
    if args.command == "convert":
        try:
            convert_las_to_model(
                args.input, output_dir=args.output, resolution=args.resolution,
                chunk_size=args.chunk_size, color_by=args.color_by,
                interpolate_distance=args.interpolate_distance, max_edge_height=args.max_edge_height,
                max_grid_cells=args.max_grid_cells, max_error_percent=args.max_error_percent,
                mesh_classes=args.mesh_classes, class_error_percent=args.class_error_percent,
                max_class_grid_mb=args.max_class_grid_mb,
                mesh_method=args.method,
                max_edge_factor=args.max_edge_factor,
                max_adaptive_points=args.max_adaptive_points,
                adaptive_max_leaf_points=args.adaptive_max_leaf_points,
                adaptive_min_leaf_points=args.adaptive_min_leaf_points,
                color_split_threshold=args.color_split_threshold,
                validation_samples=args.validation_samples,
                preserve_color_detail=args.preserve_color_detail,
                texture_enabled=not args.no_texture,
                texture_size=args.texture_size,
                texture_quality=args.texture_quality,
                tile_edge_margin_m=args.tile_edge_margin,
                edge_faldon_angle_deg=args.edge_faldon_angle,
                edge_faldon_band_m=args.edge_faldon_band,
                edge_faldon_filter_enabled=not args.no_edge_faldon_filter,
            )
            return 0
        except Exception as exc:
            print(f"ERROR: {exc}", file=sys.stderr)
            return 2
    if args.command == "inspect":
        try:
            print(json.dumps(read_header(args.input).to_dict(), ensure_ascii=False, indent=2))
            return 0
        except Exception as exc:
            print(f"ERROR: {exc}", file=sys.stderr)
            return 2
    parser.print_help()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
