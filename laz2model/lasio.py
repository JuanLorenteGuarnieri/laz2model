"""Minimal LAS header/reader utilities; compressed LAZ is decoded by laspy+lazrs."""
from __future__ import annotations

from dataclasses import dataclass, asdict
from pathlib import Path
from typing import Iterator, Optional
import struct
import numpy as np


@dataclass(frozen=True)
class LasHeader:
    path: str
    version: str
    point_format: int
    record_length: int
    point_count: int
    point_data_offset: int
    vlr_count: int
    compressed: bool
    scale: tuple[float, float, float]
    offset: tuple[float, float, float]
    mins: tuple[float, float, float]
    maxs: tuple[float, float, float]
    crs_wkt: Optional[str] = None

    def to_dict(self) -> dict:
        return asdict(self)


@dataclass
class PointChunk:
    x: np.ndarray
    y: np.ndarray
    z: np.ndarray
    intensity: Optional[np.ndarray]
    classification: np.ndarray
    return_number: Optional[np.ndarray]
    number_of_returns: Optional[np.ndarray]
    rgb: Optional[np.ndarray]
    nir: Optional[np.ndarray]
    # Full source-chunk statistics remain available when coordinates/attributes
    # are filtered early to just the classifications the user asked to mesh.
    source_point_count: int = 0
    source_class_counts: Optional[np.ndarray] = None
    filtered_to_selected_classes: bool = False


def _trim_cstr(b: bytes) -> str:
    return b.split(b"\0", 1)[0].decode("ascii", errors="replace").strip()


def read_header(path: str | Path) -> LasHeader:
    """Read LAS 1.0–1.4 metadata without decoding point records (also works on LAZ)."""
    path = Path(path)
    with path.open("rb") as f:
        h = f.read(375)
        if len(h) < 227 or h[:4] != b"LASF":
            raise ValueError(f"'{path}' no parece un archivo LAS/LAZ válido (firma LASF ausente).")
        major, minor = h[24], h[25]
        header_size = struct.unpack_from("<H", h, 94)[0]
        point_data_offset = struct.unpack_from("<I", h, 96)[0]
        vlr_count = struct.unpack_from("<I", h, 100)[0]
        raw_pf = h[104]
        point_format = raw_pf & 0x3F
        compressed = bool(raw_pf & 0x80) or path.suffix.lower() == ".laz"
        record_length = struct.unpack_from("<H", h, 105)[0]
        legacy_count = struct.unpack_from("<I", h, 107)[0]
        scale = struct.unpack_from("<3d", h, 131)
        offset = struct.unpack_from("<3d", h, 155)
        max_x, min_x, max_y, min_y, max_z, min_z = struct.unpack_from("<6d", h, 179)
        if minor >= 4 and len(h) >= 255:
            extended_count = struct.unpack_from("<Q", h, 247)[0]
            point_count = extended_count or legacy_count
        else:
            point_count = legacy_count
        # WKT CRS is typically carried in VLR record 2112 or EVLR record 2112.
        crs_wkt = None
        f.seek(header_size)
        for _ in range(vlr_count):
            vh = f.read(54)
            if len(vh) != 54:
                break
            _reserved, user_raw, record_id, length, _description = struct.unpack("<H16sHH32s", vh)
            payload = f.read(length)
            user = _trim_cstr(user_raw)
            if user == "LASF_Projection" and record_id == 2112 and payload:
                crs_wkt = payload.rstrip(b"\0").decode("utf-8", errors="replace")
        # If the header points at EVLRs, look for WKT there too.
        if crs_wkt is None and minor >= 4 and len(h) >= 255:
            evlr_offset = struct.unpack_from("<Q", h, 235)[0]
            evlr_count = struct.unpack_from("<I", h, 243)[0]
            if evlr_offset and evlr_count:
                f.seek(evlr_offset)
                for _ in range(min(evlr_count, 10000)):
                    vh = f.read(60)
                    if len(vh) != 60:
                        break
                    _reserved, user_raw, record_id = struct.unpack_from("<H16sH", vh, 0)
                    length = struct.unpack_from("<Q", vh, 20)[0]
                    _description = vh[28:60]
                    if length > 128 * 1024 * 1024:
                        break
                    payload = f.read(length)
                    if _trim_cstr(user_raw) == "LASF_Projection" and record_id == 2112 and payload:
                        crs_wkt = payload.rstrip(b"\0").decode("utf-8", errors="replace")
        if point_format > 10:
            raise ValueError(f"Formato de punto LAS {point_format} no compatible (se admiten 0–10).")
        if point_count < 0 or record_length <= 0 or point_data_offset < header_size:
            raise ValueError("La cabecera LAS contiene valores incoherentes.")
    return LasHeader(
        path=str(path), version=f"{major}.{minor}", point_format=point_format,
        record_length=record_length, point_count=int(point_count),
        point_data_offset=int(point_data_offset), vlr_count=int(vlr_count),
        compressed=compressed, scale=tuple(scale), offset=tuple(offset),
        mins=(min_x, min_y, min_z), maxs=(max_x, max_y, max_z), crs_wkt=crs_wkt,
    )


def _uncompressed_dtype(header: LasHeader) -> np.dtype:
    """Build a packed numpy dtype for the common LAS fields using spec byte offsets."""
    pf = header.point_format
    # LAS 0–5 have an 8-bit classification at byte 15; LAS 6–10 at byte 16.
    class_offset = 15 if pf <= 5 else 16
    fields: list[tuple] = [
        ("X", "<i4", 0), ("Y", "<i4", 4), ("Z", "<i4", 8),
        ("intensity", "<u2", 12), ("return_byte", "u1", 14),
        ("classification", "u1", class_offset),
    ]
    # Point formats carrying RGB; offsets follow LAS 1.4 PDRF layouts.
    rgb_offsets = {2: 20, 3: 28, 5: 28, 7: 30, 8: 32, 10: 30}
    if pf in rgb_offsets:
        ro = rgb_offsets[pf]
        fields += [("red", "<u2", ro), ("green", "<u2", ro + 2), ("blue", "<u2", ro + 4)]
    nir_offsets = {8: 30, 10: 36}
    if pf in nir_offsets:
        fields += [("nir", "<u2", nir_offsets[pf])]
    return np.dtype({"names": [f[0] for f in fields], "formats": [f[1] for f in fields],
                     "offsets": [f[2] for f in fields], "itemsize": header.record_length})


def iter_chunks(path: str | Path, header: Optional[LasHeader] = None,
                chunk_size: int = 1_000_000, *,
                selected_classes: Optional[set[int] | list[int] | tuple[int, ...]] = None,
                include_rgb: bool = True, include_nir: bool = True,
                include_intensity: bool = True, include_returns: bool = True) -> Iterator[PointChunk]:
    """Stream LAS/LAZ points in bounded chunks, avoiding unneeded large arrays.

    If a requested class subset covers less than 90% of a chunk, filter by the
    classification attribute *before* scaling coordinates or materializing RGB/NIR.
    Original point count and class histogram are still reported, so metadata remains
    about the complete source file. Feature flags let the mesh pipeline avoid reading
    color/return dimensions that cannot affect the requested output.

    Defaults preserve the public reader's historical behavior for callers who need
    every point and attribute. The LAZ path uses laspy+lazrs; uncompressed LAS is read
    by the in-project NumPy reader.
    """
    path = Path(path)
    header = header or read_header(path)
    if chunk_size < 1:
        raise ValueError("chunk_size debe ser mayor que cero")
    if selected_classes is None:
        selected_values = None
    else:
        selected_ids = sorted({int(c) for c in selected_classes})
        invalid_ids = [cls for cls in selected_ids if cls < 0 or cls > 255]
        if invalid_ids:
            raise ValueError(f"Los IDs de clasificación LAS deben estar entre 0 y 255: {invalid_ids}.")
        selected_values = np.asarray(selected_ids, dtype=np.uint8)

    def select_chunk_classes(classification: np.ndarray):
        source_counts = np.bincount(classification, minlength=256)[:256].astype(np.int64, copy=False)
        n_source = len(classification)
        selected_indices = None
        if selected_values is not None:
            count_selected = int(source_counts[selected_values].sum()) if len(selected_values) else 0
            # Avoid allocating an index vector when nearly all records are retained.
            if n_source and count_selected < 0.90 * n_source:
                if len(selected_values) == 1:
                    selected_mask = classification == selected_values[0]
                else:
                    selected_mask = np.isin(classification, selected_values)
                # Compute indices once. Integer-array indexing is materially faster
                # than repeatedly applying a boolean mask to XYZ/RGB/NIR fields.
                selected_indices = np.flatnonzero(selected_mask)
        return selected_indices, source_counts, n_source

    def selected_array(values: np.ndarray, indices: Optional[np.ndarray]):
        return values if indices is None else values[indices]

    if header.compressed:
        try:
            import laspy  # type: ignore
        except ImportError as exc:
            raise RuntimeError(
                "Para leer LAZ comprimido instala las dependencias del proyecto: "
                "python -m pip install -r requirements.txt (incluye laspy[lazrs])."
            ) from exc
        scale = np.asarray(header.scale, dtype=np.float64)
        offset = np.asarray(header.offset, dtype=np.float64)
        nir_supported = header.point_format in (8, 10)
        rgb_supported = header.point_format in (2, 3, 5, 7, 8, 10)
        try:
            with laspy.open(str(path)) as reader:
                for points in reader.chunk_iterator(chunk_size):
                    all_classification = np.asarray(points.classification, dtype=np.uint8)
                    selected_indices, source_counts, n_source = select_chunk_classes(all_classification)
                    # Use raw integer dimensions, filtering first, so non-selected
                    # returns never need scaled float64 XYZ arrays.
                    raw_x = selected_array(np.asarray(points.X), selected_indices)
                    raw_y = selected_array(np.asarray(points.Y), selected_indices)
                    raw_z = selected_array(np.asarray(points.Z), selected_indices)
                    x = raw_x.astype(np.float64) * scale[0] + offset[0]
                    y = raw_y.astype(np.float64) * scale[1] + offset[1]
                    z = raw_z.astype(np.float64) * scale[2] + offset[2]
                    classification = selected_array(all_classification, selected_indices)

                    intensity = None
                    if include_intensity:
                        intensity = np.asarray(selected_array(np.asarray(points.intensity, dtype=np.uint16), selected_indices),
                                               dtype=np.uint16)
                    rgb = None
                    if include_rgb and rgb_supported and all(hasattr(points, n) for n in ("red", "green", "blue")):
                        rgb = np.column_stack((selected_array(np.asarray(points.red), selected_indices),
                                               selected_array(np.asarray(points.green), selected_indices),
                                               selected_array(np.asarray(points.blue), selected_indices))).astype(np.uint16, copy=False)
                    nir = None
                    if include_nir and nir_supported and hasattr(points, "nir"):
                        nir = np.asarray(selected_array(np.asarray(points.nir, dtype=np.uint16), selected_indices),
                                         dtype=np.uint16)
                    return_number = number_of_returns = None
                    if include_returns:
                        return_number = np.asarray(selected_array(np.asarray(points.return_number, dtype=np.uint8), selected_indices),
                                                   dtype=np.uint8)
                        number_of_returns = np.asarray(selected_array(np.asarray(points.number_of_returns, dtype=np.uint8), selected_indices),
                                                       dtype=np.uint8)
                    yield PointChunk(
                        x=x, y=y, z=z, intensity=intensity,
                        classification=np.asarray(classification, dtype=np.uint8),
                        return_number=return_number, number_of_returns=number_of_returns,
                        rgb=rgb, nir=nir, source_point_count=n_source,
                        source_class_counts=source_counts,
                        filtered_to_selected_classes=selected_indices is not None,
                    )
        except Exception as exc:
            if isinstance(exc, RuntimeError) and str(exc).startswith("No se pudo decodificar"):
                raise
            raise RuntimeError(f"No se pudo decodificar '{path}'. Comprueba que lazrs esté instalado y el LAZ íntegro. Detalle: {exc}") from exc
        return

    dtype = _uncompressed_dtype(header)
    scale = np.asarray(header.scale, dtype=np.float64)
    offset = np.asarray(header.offset, dtype=np.float64)
    rgb_fields = ("red", "green", "blue")
    with path.open("rb") as f:
        f.seek(header.point_data_offset)
        remaining = header.point_count
        while remaining:
            n_source = min(chunk_size, remaining)
            raw = f.read(n_source * header.record_length)
            if len(raw) != n_source * header.record_length:
                raise ValueError(f"Archivo LAS truncado: se esperaban {n_source} registros y se leyeron {len(raw) // header.record_length}.")
            records = np.frombuffer(raw, dtype=dtype, count=n_source)
            all_classification = records["classification"]
            selected_indices, source_counts, _ = select_chunk_classes(all_classification)
            # Apply class selection before allocating/scaling XYZ float arrays.
            raw_x = selected_array(records["X"], selected_indices)
            raw_y = selected_array(records["Y"], selected_indices)
            raw_z = selected_array(records["Z"], selected_indices)
            x = raw_x.astype(np.float64) * scale[0] + offset[0]
            y = raw_y.astype(np.float64) * scale[1] + offset[1]
            z = raw_z.astype(np.float64) * scale[2] + offset[2]
            classification = selected_array(all_classification, selected_indices)
            intensity = (np.asarray(selected_array(records["intensity"], selected_indices), dtype=np.uint16)
                         if include_intensity else None)
            return_number = number_of_returns = None
            if include_returns:
                raw_returns = selected_array(records["return_byte"], selected_indices)
                if header.point_format <= 5:
                    return_number = (raw_returns & 0x07).astype(np.uint8)
                    number_of_returns = ((raw_returns >> 3) & 0x07).astype(np.uint8)
                else:
                    return_number = (raw_returns & 0x0F).astype(np.uint8)
                    number_of_returns = ((raw_returns >> 4) & 0x0F).astype(np.uint8)
            rgb = None
            if include_rgb and all(name in records.dtype.names for name in rgb_fields):
                rgb = np.column_stack(tuple(selected_array(records[name], selected_indices) for name in rgb_fields)).astype(np.uint16, copy=False)
            nir = (np.asarray(selected_array(records["nir"], selected_indices), dtype=np.uint16)
                   if include_nir and "nir" in records.dtype.names else None)
            yield PointChunk(
                x=x, y=y, z=z, intensity=intensity,
                classification=np.asarray(classification, dtype=np.uint8),
                return_number=return_number, number_of_returns=number_of_returns,
                rgb=rgb, nir=nir, source_point_count=n_source,
                source_class_counts=source_counts,
                filtered_to_selected_classes=selected_indices is not None,
            )
            remaining -= n_source
