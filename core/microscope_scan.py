"""Camera-aligned microscope coordinates, bounded Z fusion and calibrated TIFF."""
from dataclasses import dataclass, replace
import csv
import json
import math
import os
from pathlib import Path
import tempfile

import numpy as np

from core.frame_storage import (create_frame, frame_region, is_mapped_frame, require_disk_space,
                                scratch_directory, select_scratch, store_frame)
from core.mosaic import MosaicFrame, _render_tiles, make_frame
from core.registration import RegistrationCancelled
from core.resource_policy import heavy_job, require_memory
from utils.file_modes import apply_destination_mode
from utils.image_utils import quantize_fuse_output
from utils.memory import scoped_opencv_threads


CSV_COLUMNS = ('file', 'x_um', 'y_um', 'z_um', 'pixel_size_x_um', 'pixel_size_y_um')
_TIFF_TILE = 512
_TIFF_CLASSIC_LIMIT = 2**32 - 2**25


class ScanInputError(ValueError):
    def __init__(self, key, **values):
        self.key, self.values = key, values
        super().__init__(key)

    def __str__(self):
        from locales import trans
        return trans.t(self.key).format(**self.values)


@dataclass(frozen=True)
class ScanPlane:
    z_um: float
    path: str
    available: bool


@dataclass(frozen=True)
class ScanView:
    x_um: float
    y_um: float
    planes: tuple[ScanPlane, ...]

    @property
    def available_count(self):
        return sum(plane.available for plane in self.planes)


@dataclass(frozen=True)
class ScanManifest:
    path: str
    views: tuple[ScanView, ...]
    pixel_size_um: tuple[float, float]

    @property
    def source_paths(self):
        return (self.path, *(plane.path for view in self.views for plane in view.planes if plane.path))

    @property
    def expected_planes(self):
        return max(len(view.planes) for view in self.views)


@dataclass(frozen=True)
class ScanCalibration:
    origin_um: tuple[float, float]
    pixel_size_um: tuple[float, float]
    missing_bounds: tuple[float, ...] = ()

    def output_spec(self, output):
        return replace(output, canvas_bounds=self.missing_bounds,
                       alpha='on' if output.alpha == 'auto' else output.alpha)


@dataclass(frozen=True)
class FusedScan:
    frames: tuple[MosaicFrame, ...]
    transforms: tuple[np.ndarray, ...]
    calibration: ScanCalibration


def _cancel(should_cancel):
    if should_cancel is not None and should_cancel():
        raise RegistrationCancelled()


def _coordinate(value, line, column):
    try:
        number = float(value)
    except ValueError:
        number = math.nan
    if not math.isfinite(number):
        raise ScanInputError('microscope_invalid_number', row=line, column=column)
    return number


def read_scan_csv(path, *, should_cancel=None):
    """Read UTF-8 CSV with one source file per Z plane, relative to the CSV.

    XY is the specimen position at the top-left pixel center after the image's
    orientation has been applied. X increases right, Y down; coordinates and
    pixel sizes are in µm. Convert instrument stage axes to this system before
    writing CSV. Both pixel sizes are required together, and may be omitted on
    rows that reuse the scan's calibration. Empty file plus numeric Z declares
    one missing plane. Empty file and Z declares an entirely missing XY view.
    """
    path = Path(os.path.abspath(path))
    groups, seen, spacing = {}, set(), None
    _cancel(should_cancel)
    try:
        with path.open(encoding='utf-8-sig', newline='') as stream:
            reader = csv.DictReader(stream, strict=True)
            columns = reader.fieldnames or ()
            if len(set(columns)) != len(columns) or not set(CSV_COLUMNS).issubset(columns):
                raise ScanInputError('microscope_csv_columns', columns=', '.join(CSV_COLUMNS))
            for raw in reader:
                _cancel(should_cancel)
                line = reader.line_num
                if None in raw or any(raw.get(column) is None for column in CSV_COLUMNS):
                    raise ScanInputError('microscope_csv_row', row=line)
                file, x, y, z, px_x, px_y = (raw[column].strip() for column in CSV_COLUMNS)
                xy = (_coordinate(x, line, 'x_um'), _coordinate(y, line, 'y_um'))
                if px_x or px_y:
                    pair = (_coordinate(px_x, line, 'pixel_size_x_um'),
                            _coordinate(px_y, line, 'pixel_size_y_um'))
                    if min(pair) <= 0 or any(not math.isfinite(1e4 / size) for size in pair):
                        raise ScanInputError('microscope_bad_spacing', row=line)
                    if spacing is not None and pair != spacing:
                        raise ScanInputError('microscope_changed_spacing', row=line)
                    spacing = pair
                if not file and not z:
                    if xy in groups:
                        raise ScanInputError('microscope_duplicate_z', row=line)
                    groups[xy] = None
                    continue
                z_um = _coordinate(z, line, 'z_um')
                planes = groups.setdefault(xy, {})
                if planes is None or z_um in planes:
                    raise ScanInputError('microscope_duplicate_z', row=line)
                if file:
                    source = os.path.abspath(path.parent / file)
                    identity = os.path.normcase(source)
                    if identity in seen:
                        raise ScanInputError('microscope_duplicate_file', row=line, path=file)
                    seen.add(identity)
                    if '\x00' in source:
                        raise ScanInputError('microscope_csv_row', row=line)
                    available = os.path.isfile(source)
                else:
                    source, available = '', False
                planes[z_um] = ScanPlane(z_um, source, available)
    except (csv.Error, UnicodeError) as exc:
        raise ScanInputError('microscope_csv_row', row=max(1, reader.line_num)) from exc
    if spacing is None or not groups:
        raise ScanInputError('microscope_csv_empty')
    views = tuple(ScanView(x, y, tuple(planes[z] for z in sorted(planes)) if planes else ())
                  for (x, y), planes in sorted(groups.items(), key=lambda item: item[0][::-1]))
    _cancel(should_cancel)
    return ScanManifest(str(path), views, spacing)


def _pixel_offset(position, origin, spacing):
    offset = (position - origin) / spacing
    if not math.isfinite(offset) or abs(offset) > 1e9:
        raise ScanInputError('microscope_extent_error')
    integral = round(offset)
    return float(integral) if abs(offset - integral) <= 1e-8 else offset


def _view_sources(view, should_cancel):
    from core.source_frames import scan_source

    sources = []
    profile = None
    for plane in view.planes:
        _cancel(should_cancel)
        if not plane.available:
            continue
        metadata = []
        headers = scan_source(plane.path, header_only=True, metadata_out=metadata,
                              should_cancel=should_cancel)
        if (len(headers) != 1 or headers[0].dtype not in (np.uint8, np.uint16)
                or headers[0].shape[-1] != 3):
            raise ScanInputError('microscope_plane_type', path=plane.path)
        header = headers[0]
        if sources and (header.shape != sources[0].shape or header.dtype != sources[0].dtype):
            raise ScanInputError('microscope_plane_mismatch', path=plane.path)
        current = metadata[0][1] if metadata else b''
        if profile is not None and current != profile:
            raise ScanInputError('microscope_profile_mismatch', path=plane.path)
        profile = current
        sources.append(header)
    return sources, profile


def _quantize_view(image, dtype, should_cancel):
    """Restore native pixel codes directly into a disk-backed mosaic source."""
    result = create_frame(image.shape, dtype)
    row_bytes = math.prod(image.shape[1:]) * image.dtype.itemsize
    rows = max(1, min(128, (2 << 20) // row_bytes))
    for y in range(0, image.shape[0], rows):
        _cancel(should_cancel)
        key = np.s_[y:y + rows]
        with frame_region(image, key) as source, frame_region(result, key, write=True) as target:
            target[:] = quantize_fuse_output(source, dtype == np.uint16)
    _cancel(should_cancel)
    result.flush()
    return result


def _fuse_view(sources, fuser, should_cancel):
    from core.frame_resolution_cache import render_scope
    from core.source_frames import resolve_frame, without_source_cache_growth

    with without_source_cache_growth():
        if len(sources) == 1:
            image = resolve_frame(sources[0], should_cancel=should_cancel)
        else:
            with render_scope(sources, should_cancel=should_cancel):
                image = fuser.fuse(sources, should_cancel=should_cancel)
        _cancel(should_cancel)
        native_dtype = sources[0].dtype
        if image.dtype != native_dtype:
            image = _quantize_view(image, native_dtype, should_cancel)
        elif len(sources) == 1 or not is_mapped_frame(image):
            image = store_frame(image, prefer_ram=False)
    image.flags.writeable = False
    return image


def fuse_scan(scan, *, should_cancel=None, progress=None, use_gpu=True):
    """Fuse one Z group at a time; retain only mapped results and thumbnails."""
    from core.algorithms import FUSION_DEFAULT
    from core.multi_focus_fusion import MultiFocusFusion

    usable_count = sum(bool(view.available_count) for view in scan.views)
    if not usable_count:
        raise ScanInputError('microscope_no_planes')
    origin_x = min(view.x_um for view in scan.views)
    origin_y = min(view.y_um for view in scan.views)
    pixel_x, pixel_y = scan.pixel_size_um
    # Budget thumbnail and Qt pixels together. A large scan should not keep one
    # megapixel of display pixels for every view regardless of viewport size.
    preview_size = min(1024, max(1, math.isqrt((16 << 20) // usable_count)))
    preview_pixels = preview_size**2
    require_memory(usable_count * preview_pixels * 7 + preview_pixels * 16)
    fuser = MultiFocusFusion(FUSION_DEFAULT, use_gpu=use_gpu, sort_mode='off',
                            exposure_match=False, resource_preference='responsive')
    frames, transforms, missing = [], [], []
    shape = None
    with heavy_job(should_cancel), scratch_directory():
        for view in scan.views:
            _cancel(should_cancel)
            x = _pixel_offset(view.x_um, origin_x, pixel_x)
            y = _pixel_offset(view.y_um, origin_y, pixel_y)
            if not view.available_count:
                missing.append((x, y))
                continue
            sources, profile = _view_sources(view, should_cancel)
            source_shape = sources[0].shape[:2]
            if shape is None:
                shape = source_shape
                tile_bytes = math.prod(shape) * 3
                select_scratch(tile_bytes * usable_count, (scan.path, sources[0].path),
                               preferred_size=tile_bytes * (2 * usable_count + 16)
                               + sum(source.nbytes for source in sources))
            elif source_shape != shape:
                raise ScanInputError('microscope_view_mismatch', x=view.x_um, y=view.y_um)
            image = _fuse_view(sources, fuser, should_cancel)
            transform = np.eye(3)
            transform[:2, 2] = (x, y)
            name = f'X {view.x_um:.12g} µm, Y {view.y_um:.12g} µm'
            frames.append(make_frame(name, image, preview_size=preview_size, icc_profile=profile))
            transforms.append(transform)
            if progress is not None:
                progress(len(frames), usable_count)
        _cancel(should_cancel)
    height, width = shape
    missing_bounds = (min(x for x, _ in missing), min(y for _, y in missing),
                      max(x for x, _ in missing) + width,
                      max(y for _, y in missing) + height) if missing else ()
    calibration = ScanCalibration((origin_x, origin_y), scan.pixel_size_um, missing_bounds)
    return FusedScan(tuple(frames), tuple(transforms), calibration)


def write_microscope_tiff(path, plan, calibration, *, should_cancel=None, progress=None):
    """Render directly to a tiled TIFF, atomically publishing the completed file."""
    import tifffile

    if plan.projection is not None:
        raise ValueError('Physical TIFF requires a planar mosaic')
    _cancel(should_cancel)
    path = os.path.abspath(path)
    directory = os.path.dirname(path)
    width, height = plan.size
    channels = 4 if plan.has_alpha else 3
    tile = _TIFF_TILE
    count = math.ceil(width / tile) * math.ceil(height / tile)
    size = count * (tile**2 * channels * plan.dtype.itemsize + 16) + len(plan.icc_profile) + (64 << 10)
    require_disk_space(size, directory)
    spacing = tuple(value / plan.spec.output.scale for value in calibration.pixel_size_um)
    resolution = tuple(1e4 / value for value in spacing)
    # TIFF rational components are unsigned 32-bit integers. These bounds
    # prevent extreme requested scales from silently becoming 0 or infinity.
    if any(not 1 / (2**32 - 1) <= value <= 2**32 - 1 for value in resolution):
        raise ScanInputError('microscope_tiff_spacing')
    origin = [start + index * step for start, index, step in zip(
        calibration.origin_um, plan.origin, spacing)]
    description = json.dumps({'openfocus': {'pixel_size_um': spacing, 'origin_um': origin}},
                             ensure_ascii=True, allow_nan=False)

    def tiles():
        # Each tile is consumed by the uncompressed single-writer iterator before
        # this buffer is reused. TIFF pads the right and bottom edge tiles.
        buffer = np.empty((tile, tile, channels), dtype=plan.dtype)
        blank = None
        for _, _, w, h, colors, opacity in _render_tiles(plan, tile, should_cancel, progress):
            if colors is None:
                if blank is None:
                    blank = np.zeros_like(buffer)
                yield blank
                continue
            if h < tile or w < tile:
                buffer.fill(0)
            buffer[:h, :w, :3] = colors[:, :, ::-1]
            if opacity is not None:
                buffer[:h, :w, 3] = opacity
            yield buffer

    descriptor, temporary = tempfile.mkstemp(prefix='.openfocus-mosaic-', suffix='.tif', dir=directory)
    os.close(descriptor)
    try:
        # Halos make each block large enough for vectorized kernels, while
        # scheduling a full OpenCV pool on every pyramid level adds overhead.
        with scoped_opencv_threads(2):
            tifffile.imwrite(temporary, tiles(), shape=(height, width, channels), dtype=plan.dtype,
                             tile=(tile, tile), photometric='rgb', planarconfig='contig',
                             extrasamples=('unassalpha',) if plan.has_alpha else None,
                             bigtiff=size >= _TIFF_CLASSIC_LIMIT, maxworkers=1, metadata=None,
                             iccprofile=plan.icc_profile or None, description=description,
                             resolution=resolution, resolutionunit='CENTIMETER')
        _cancel(should_cancel)
        apply_destination_mode(temporary, path)
        os.replace(temporary, path)
    finally:
        if os.path.lexists(temporary):
            os.unlink(temporary)
