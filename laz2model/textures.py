"""Compact RGB orthophoto textures generated from source LAS/LAZ point RGB."""
from __future__ import annotations

from pathlib import Path
from typing import Any
import math

import numpy as np
from scipy import ndimage

from .geometry import Mesh


def create_projected_webp_texture(
    point_file: str | Path,
    point_count: int,
    point_dtype: np.dtype,
    mesh: Mesh,
    output_path: str | Path,
    *,
    max_size: int = 1024,
    quality: int = 78,
    chunk_size: int = 500_000,
) -> dict[str, Any]:
    """Rasterize source point RGB into a compact ortho texture and assign planar UVs.

    ``max_size`` is the maximum dimension (not necessarily both dimensions); the
    aspect ratio follows the source points' XY extent. Points in a texel are averaged.
    Empty texels are nearest-filled so they do not render as black speckles; geometry
    topology is independent, so this does not create mesh faces over geometric holes.

    The resulting WebP bytes are saved to ``output_path`` and attached to ``mesh`` so
    ``write_glb`` can embed the exact same bytes in the GLB binary chunk.
    """
    if not 16 <= int(max_size) <= 4096:
        raise ValueError("El tamaño de textura debe estar entre 16 y 4096 píxeles.")
    if not 1 <= int(quality) <= 100:
        raise ValueError("La calidad WebP debe estar entre 1 y 100.")
    if point_count < 1:
        raise ValueError("No hay puntos RGB de origen para generar la textura.")
    if not len(mesh.vertices):
        raise ValueError("No se puede asignar textura a una malla vacía.")
    try:
        from PIL import Image, features
    except Exception as exc:  # pragma: no cover - requirements install Pillow
        raise RuntimeError("Falta Pillow para generar la textura WebP. Instala Pillow>=10.") from exc
    if not features.check("webp"):
        raise RuntimeError("La instalación de Pillow no tiene soporte WebP habilitado.")

    source = Path(point_file)
    expected_size = int(point_count) * np.dtype(point_dtype).itemsize
    if source.stat().st_size < expected_size:
        raise ValueError(f"El archivo temporal RGB está incompleto: {source}")

    records = np.memmap(source, dtype=point_dtype, mode="r", shape=(int(point_count),))
    xs_view = ys_view = None
    try:
        xs_view = records["x"]
        ys_view = records["y"]
        x_min, x_max = float(np.min(xs_view)), float(np.max(xs_view))
        y_min, y_max = float(np.min(ys_view)), float(np.max(ys_view))
        dx, dy = x_max - x_min, y_max - y_min
        eps = 1e-12

        if dx > eps and dy > eps:
            if dx >= dy:
                width = int(max_size)
                height = max(2, min(int(max_size), int(round(max_size * dy / dx))))
            else:
                height = int(max_size)
                width = max(2, min(int(max_size), int(round(max_size * dx / dy))))
        elif dx > eps:
            width, height = int(max_size), 2
        elif dy > eps:
            width, height = 2, int(max_size)
        else:
            width, height = 2, 2

        pixel_count = width * height
        # 32-bit sums are safe for ordinary LAS tiles (<16 million source points).
        # Switch to 64-bit for unusually large files to make accumulation overflow-safe.
        sum_dtype = np.uint64 if point_count > 16_000_000 else np.uint32
        count_dtype = np.uint64 if point_count > np.iinfo(np.uint32).max else np.uint32
        rgb_sums = np.zeros((3, pixel_count), dtype=sum_dtype)
        counts = np.zeros(pixel_count, dtype=count_dtype)

        for start in range(0, int(point_count), int(chunk_size)):
            stop = min(int(point_count), start + int(chunk_size))
            x = np.asarray(xs_view[start:stop])
            y = np.asarray(ys_view[start:stop])
            finite = np.isfinite(x) & np.isfinite(y)
            if not np.any(finite):
                continue
            x = x[finite]
            y = y[finite]
            if dx > eps:
                px = np.floor((x - x_min) * (width / dx)).astype(np.int64)
                np.clip(px, 0, width - 1, out=px)
            else:
                px = np.full(len(x), width // 2, dtype=np.int64)
            if dy > eps:
                # glTF texture origin (u,v)=(0,0) is top-left; row zero is y_max.
                py = np.floor((y_max - y) * (height / dy)).astype(np.int64)
                np.clip(py, 0, height - 1, out=py)
            else:
                py = np.full(len(y), height // 2, dtype=np.int64)
            flat = py * width + px
            counts += np.bincount(flat, minlength=pixel_count).astype(count_dtype, copy=False)

            rows = records[start:stop]
            for channel, field in enumerate(("red", "green", "blue")):
                values = np.asarray(rows[field])[finite].astype(np.float64, copy=False)
                summed = np.bincount(flat, weights=values, minlength=pixel_count)
                rgb_sums[channel] += summed.astype(sum_dtype, copy=False)

        occupied = counts > 0
        occupied_texels = int(np.count_nonzero(occupied))
        if occupied_texels == 0:
            raise ValueError("Los puntos RGB no contienen coordenadas XY válidas para texturizar.")
        empty_texels = int(pixel_count - occupied_texels)
        image_array = np.zeros((height, width, 3), dtype=np.uint8)
        image_pixels = image_array.reshape(pixel_count, 3)
        # Divide conversion into bounded chunks. A full 4096² float64 temporary for
        # each channel would be hundreds of MB; chunking keeps working memory modest.
        conversion_chunk = 1_000_000
        for start in range(0, pixel_count, conversion_chunk):
            stop = min(pixel_count, start + conversion_chunk)
            count_slice = counts[start:stop]
            valid_slice = count_slice > 0
            if not np.any(valid_slice):
                continue
            for channel in range(3):
                mean = np.zeros(stop - start, dtype=np.float64)
                np.divide(rgb_sums[channel, start:stop], count_slice, out=mean, where=valid_slice)
                np.rint(mean, out=mean)
                np.clip(mean, 0, 255, out=mean)
                image_pixels[start:stop, channel] = mean.astype(np.uint8)
                del mean
        # Release large accumulation buffers before nearest-fill. At 4096x4096 these
        # arrays otherwise compete with EDT's two index planes for several hundred MB.
        del rgb_sums, counts, image_pixels
        if empty_texels:
            empty = ~occupied.reshape(height, width)
            del occupied
            nearest = ndimage.distance_transform_edt(
                empty, return_distances=False, return_indices=True
            )
            # Fill one row at a time: boolean-indexing the entire image would create
            # multiple large index arrays at 4096² resolution.
            for row_i in range(height):
                row_empty = empty[row_i]
                if np.any(row_empty):
                    nr = nearest[0, row_i, row_empty]
                    nc = nearest[1, row_i, row_empty]
                    image_array[row_i, row_empty] = image_array[nr, nc]
            del nearest, empty
        else:
            del occupied

        # Project every mesh vertex into the exact source-point XY extent used by the
        # texture. V increases downwards in glTF, so V=0 maps to north/top (y_max).
        vertices = np.asarray(mesh.vertices, dtype=np.float64)
        if dx > eps:
            u = (vertices[:, 0] - x_min) / dx
        else:
            u = np.full(len(vertices), 0.5, dtype=np.float64)
        if dy > eps:
            v = (y_max - vertices[:, 1]) / dy
        else:
            v = np.full(len(vertices), 0.5, dtype=np.float64)
        uv = np.column_stack((u, v))
        # Grid meshes can extend half a cell beyond observed point extents; clamp these
        # boundary vertices to the edge texels rather than wrapping around the texture.
        mesh.uvs = np.clip(uv, 0.0, 1.0).astype(np.float32)

        output = Path(output_path)
        output.parent.mkdir(parents=True, exist_ok=True)
        image = Image.fromarray(image_array)
        image.save(output, format="WEBP", quality=int(quality), method=6,
                   lossless=False, exact=False)
        webp_payload = output.read_bytes()
        mesh.texture_webp = webp_payload

        # Bake data textures in the same planar XY UV space as albedo. Height is
        # averaged per texel from source points, then nearest-filled for stable
        # derivatives. ORM uses glTF's conventional packed channels: R=AO, G=roughness,
        # B=metalness. Since LAS has no measured material properties, metalness is 0
        # and roughness is a neutral 0.86; AO is an explicitly approximate relief-based
        # cavity term, not a physically traced ray-occlusion solution.
        height_sum = np.zeros(pixel_count, dtype=np.float64)
        height_count = np.zeros(pixel_count, dtype=np.uint32)
        for start in range(0, int(point_count), int(chunk_size)):
            stop = min(int(point_count), start + int(chunk_size))
            x = np.asarray(xs_view[start:stop])
            y = np.asarray(ys_view[start:stop])
            z = np.asarray(records["z"][start:stop], dtype=np.float64)
            finite = np.isfinite(x) & np.isfinite(y) & np.isfinite(z)
            if not np.any(finite):
                continue
            x, y, z = x[finite], y[finite], z[finite]
            if dx > eps:
                px = np.floor((x - x_min) * (width / dx)).astype(np.int64)
                np.clip(px, 0, width - 1, out=px)
            else:
                px = np.full(len(x), width // 2, dtype=np.int64)
            if dy > eps:
                py = np.floor((y_max - y) * (height / dy)).astype(np.int64)
                np.clip(py, 0, height - 1, out=py)
            else:
                py = np.full(len(y), height // 2, dtype=np.int64)
            flat = py * width + px
            height_sum += np.bincount(flat, weights=z, minlength=pixel_count)
            height_count += np.bincount(flat, minlength=pixel_count).astype(np.uint32, copy=False)
        height_valid = height_count > 0
        height_map = np.zeros(pixel_count, dtype=np.float32)
        np.divide(height_sum, height_count, out=height_map, where=height_valid)
        height_map = height_map.reshape(height, width)
        if np.any(~height_valid):
            nearest = ndimage.distance_transform_edt(
                ~height_valid.reshape(height, width), return_distances=False, return_indices=True
            )
            missing = ~height_valid.reshape(height, width)
            height_map[missing] = height_map[nearest[0, missing], nearest[1, missing]]
            del nearest, missing
        del height_sum, height_count, height_valid

        # Pixel dimensions in metres. Rows run from north to south (negative Y).
        sx = max(dx / max(width - 1, 1), 1e-9)
        sy = max(dy / max(height - 1, 1), 1e-9)
        dz_drow, dz_dcol = np.gradient(height_map.astype(np.float32), sy, sx)
        # Convert the height derivatives to tangent-space normals for planar XY UVs.
        nx = -dz_dcol
        ny = dz_drow  # row direction is -Y
        nz = np.ones_like(height_map, dtype=np.float32)
        norm = np.sqrt(nx * nx + ny * ny + nz * nz)
        normal_rgb = np.stack((nx / norm, ny / norm, nz / norm), axis=-1)
        normal_rgb = np.rint(np.clip(normal_rgb * 0.5 + 0.5, 0, 1) * 255).astype(np.uint8)

        # Approximate AO from local depressions relative to a smooth neighborhood.
        # It is deliberately conservative; flat terrain stays near white.
        smooth = ndimage.gaussian_filter(height_map, sigma=max(1.0, min(width, height) / 128.0))
        depression = np.maximum(smooth - height_map, 0.0)
        relief_scale = float(np.percentile(depression, 99.0)) if depression.size else 0.0
        if relief_scale > 1e-6:
            ao = np.rint(255.0 - 100.0 * np.clip(depression / relief_scale, 0.0, 1.0)).astype(np.uint8)
        else:
            ao = np.full((height, width), 255, dtype=np.uint8)
        orm = np.empty((height, width, 3), dtype=np.uint8)
        orm[..., 0] = ao
        orm[..., 1] = 220  # roughness 0.86; LAS does not encode measured roughness
        orm[..., 2] = 0    # metalness 0 for natural surfaces by default

        orm_path = output.with_name(output.stem + "_orm.webp")
        normal_path = output.with_name(output.stem + "_normal.webp")
        Image.fromarray(orm, mode="RGB").save(orm_path, format="WEBP", lossless=True, method=6)
        Image.fromarray(normal_rgb, mode="RGB").save(normal_path, format="WEBP", lossless=True, method=6)
        mesh.texture_orm_webp = orm_path.read_bytes()
        mesh.texture_normal_webp = normal_path.read_bytes()
        info = {
            "format": "WEBP", "embedded_in_glb": True,
            "file": str(output), "width": int(width), "height": int(height),
            "max_dimension": int(max(width, height)), "quality": int(quality),
            "bytes": int(len(webp_payload)), "source_points": int(point_count),
            "occupied_texels": occupied_texels,
            "filled_empty_texels": empty_texels,
            "uv_projection": "planar_xy",
            "uv_origin": "upper_left; U increases with X, V increases as Y decreases",
            "source_bounds_xy": {"min_x": x_min, "max_x": x_max,
                                  "min_y": y_min, "max_y": y_max},
            "uv_range": [0.0, 1.0],
            "orm": {"file": orm_path.name, "format": "WEBP", "embedded_in_glb": True,
                    "channels": {"R": "ambient_occlusion_approximate", "G": "roughness", "B": "metalness"},
                    "roughness_factor": 0.86, "metalness_factor": 0.0,
                    "ao_method": "approximate_heightfield_local_depression"},
            "normal_map": {"file": normal_path.name, "format": "WEBP", "embedded_in_glb": True,
                           "space": "tangent", "method": "source_point_heightfield_gradient"},
        }
        mesh.texture_info = info
        return info
    finally:
        # Explicit close matters on Windows: the texture spool sits in a temporary
        # directory that must be removable immediately after conversion.
        xs_view = ys_view = rows = x = y = z = finite = px = py = flat = values = summed = None
        try:
            if not getattr(records._mmap, "closed", True):
                records._mmap.close()
        finally:
            records = None
