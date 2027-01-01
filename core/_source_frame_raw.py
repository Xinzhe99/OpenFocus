"""Bounded RAW embedded preview extraction, linear calibration, and RAW scanning."""
from collections import OrderedDict
from contextlib import contextmanager
from io import BytesIO
import os
import struct
import threading

import cv2
import numpy as np
from PIL import Image

from utils.logging_setup import get_logger

logger = get_logger(__name__)
_RAW_CALIBRATION_CACHE_LIMIT = 2048
_raw_calibrations = OrderedDict()
_raw_calibration_lock = threading.Lock()


def _tiff_page_subfiletype(page):
    value = getattr(page, 'subfiletype', None)
    if value is None:
        tags = getattr(page, 'tags', None)
        if tags is not None:
            for key in (254, 'NewSubfileType'):
                try:
                    tag = tags.get(key)
                except (AttributeError, KeyError, TypeError, ValueError):
                    tag = None
                if tag is not None:
                    value = getattr(tag, 'value', tag)
                    break
    if isinstance(value, np.ndarray):
        value = value.reshape(-1).tolist()
    if isinstance(value, (tuple, list)):
        value = value[0] if value else None
    try:
        return int(value) if value is not None else None
    except (TypeError, ValueError):
        return None


def _is_auxiliary_tiff_page(page):
    """Whether a TIFF page is a mask, depth map, gainmap or other non-reduced auxiliary IFD."""
    if page is None or getattr(page, 'is_mask', False):
        return True
    subfiletype = _tiff_page_subfiletype(page)
    return subfiletype is not None and (subfiletype & ~1) != 0


def _tiff_preview_is_rgb(page):
    try:
        photometric = int(getattr(page, 'photometric', 0) or 0)
    except (TypeError, ValueError):
        photometric = 0
    try:
        samples = int(getattr(page, 'samplesperpixel', 0) or 0)
    except (TypeError, ValueError):
        samples = 0
    return photometric in (2, 6) or samples >= 3


def _sort_preview_pages_rgb_first(pages):
    from core import source_frames as _sf
    _sf._sort_preview_pages(pages)
    pages.sort(key=lambda page: not _tiff_preview_is_rgb(page))


def scan_raw_preview(frame, should_cancel=None):
    """Extract a bounded RAW preview directly from container offsets without rescanning."""
    from core import source_frames as _sf
    _sf._check_preview_cancel(should_cancel)
    _sf._ensure_unchanged(frame.path, frame.fingerprint, 'Source changed since it was opened')
    h, w = (frame.native_shape or frame.shape)[:2]
    with _sf._contextvar_scope(_sf._raw_preview_fallback_shape, _sf._orient_dims(h, w, frame.orientation)):
        preview = _sf._raw_preview(None, frame.orientation, frame.path, should_cancel)
    _sf._check_preview_cancel(should_cancel)
    _sf._ensure_unchanged(frame.path, frame.fingerprint, 'Source changed since it was opened')
    preview = _sf._apply_preview_transforms(preview, frame.transforms)
    _sf._check_preview_cancel(should_cancel)
    object.__setattr__(frame, 'preview', _sf.store_preview(preview))
    object.__setattr__(frame, 'preview_is_available', not isinstance(preview, _sf._UnavailablePreview))
    object.__setattr__(frame, 'preview_is_display', True)
    object.__setattr__(frame, '_preview_is_embedded', frame.preview_is_available)
    return frame.preview.get() if isinstance(frame.preview, _sf.PreviewPixels) else frame.preview


def _decode_raw_preview(frame, should_cancel, *, develop):
    """Recover bounded RAW pixels, keeping camera-linear codes for replay when needed."""
    from core import source_frames as _sf
    from core.image_loader import decode_image, is_raw_source, linear_raw_metadata_matches
    if not is_raw_source(frame.path):
        return None
    _sf._check_preview_cancel(should_cancel)
    _sf._ensure_unchanged(frame.path, frame.fingerprint, 'Source changed since it was opened')
    import rawpy
    from core.resource_policy import raw_decode_bytes, raw_sensor_shape, require_memory
    if frame.raw_sensor_shape:
        height, width = frame.raw_sensor_shape
    else:
        with rawpy.RawPy() as raw:
            raw.open_file(frame.path)
            height, width = raw_sensor_shape(raw.sizes)
    require_memory(raw_decode_bytes(width, height, _sf.PREVIEW_DECODE_BUDGET, cfa=(frame._raw_kind == 'cfa'), linear_direct=(frame._raw_kind == 'linear_direct')))
    _sf._check_preview_cancel(should_cancel)
    scale = min(frame.scale, _sf.PREVIEW_EDGE / max(frame.native_shape or frame.shape))
    if frame.linear_metadata is not None:
        from utils.linear_dng import develop_linear, load_linear_raw
        image, metadata = load_linear_raw(frame.path, scale_factor=scale)
        _sf._check_preview_cancel(should_cancel)
        if not linear_raw_metadata_matches(metadata, frame.linear_metadata):
            raise ValueError(f'Camera calibration changed: {frame.path}')
        if develop:
            import inspect
            kw = {'develop_settings': _sf._active_raw_develop_settings()} if 'develop_settings' in inspect.signature(develop_linear).parameters else {}
            image = develop_linear(_sf._small(image), metadata, **kw)
    elif develop and getattr(frame, '_raw_develop_dirty', False):
        from core.raw_develop import render_raw_develop_preview
        image = render_raw_develop_preview(frame.path, _sf._active_raw_develop_settings(), max_side=_sf.PREVIEW_EDGE)
        _sf._check_preview_cancel(should_cancel)
    else:
        image = decode_image(frame.path, allow_transparent_png=True, scale_factor=scale, raw_develop_settings=_sf._active_raw_develop_settings())
        _sf._check_preview_cancel(should_cancel)
        if image is None:
            raise ValueError(f'Could not decode source display: {frame.path}')
    image = _sf._apply_preview_transforms(_sf._small(image), frame.transforms)
    _sf._check_preview_cancel(should_cancel)
    _sf._ensure_unchanged(frame.path, frame.fingerprint, 'Source changed while decoding its display')
    return image


def _raw_lzw_preview(page, should_cancel=None):
    from itertools import accumulate
    from PIL import TiffImagePlugin
    from core import source_frames as _sf
    from core.resource_policy import require_memory
    working = (page.imagewidth * page.imagelength * max(3, page.samplesperpixel)
               * np.dtype(page.dtype).itemsize * 4 + sum(page.databytecounts) * 4 + len(page.dataoffsets) * 32 + 65536)
    if working > _sf.PREVIEW_DECODE_BUDGET or page.planarconfig != 1:
        return _sf._unavailable_preview(page.imagewidth, page.imagelength)
    require_memory(working)
    stream = page.parent.filehandle
    header = b'II*\x00\x08\x00\x00\x00' if page.parent.byteorder == '<' else b'MM\x00*\x00\x00\x00\x08'
    ifd = TiffImagePlugin.ImageFileDirectory_v2(ifh=header)
    for tag, value in ((256, page.imagewidth), (257, page.imagelength), (258, (np.dtype(page.dtype).itemsize * 8,) * page.samplesperpixel),
                       (259, 5), (262, int(page.photometric)), (266, page.fillorder), (274, _sf._tiff_orientation(page)),
                       (277, page.samplesperpixel), (284, 1), (317, page.predictor)):
        ifd[tag] = value
    offsets_tag, counts_tag = (324, 325) if page.is_tiled else (273, 279)
    if page.is_tiled:
        ifd[322], ifd[323] = page.tilewidth, page.tilelength
    else:
        ifd[278] = page.rowsperstrip
    if page.extrasamples:
        ifd[338] = tuple(map(int, page.extrasamples))
    ifd.tagtype[offsets_tag] = ifd.tagtype[counts_tag] = 4
    ifd[offsets_tag], ifd[counts_tag] = (0,) * len(page.dataoffsets), tuple(page.databytecounts)
    position = len(header) + len(ifd.tobytes(offset=8)) if page.is_tiled else 0
    ifd[offsets_tag] = tuple(accumulate((position, *page.databytecounts[:-1])))
    with BytesIO() as encoded:
        encoded.write(header)
        encoded.write(ifd.tobytes(offset=8))
        for offset, length in zip(page.dataoffsets, page.databytecounts):
            _sf._check_preview_cancel(should_cancel)
            if offset < 0 or length < 0 or offset + length > stream.size:
                raise ValueError('Invalid embedded TIFF preview range')
            stream.seek(offset)
            if len(data := stream.read(length)) != length:
                raise ValueError('Truncated embedded TIFF preview')
            encoded.write(data)
        _sf._check_preview_cancel(should_cancel)
        image = cv2.imdecode(np.frombuffer(encoded.getbuffer(), dtype=np.uint8), cv2.IMREAD_UNCHANGED)
    if image is None:
        raise ValueError('Unsupported embedded TIFF preview codec')
    return _sf._normalize_preview_bgr(image, 'RAW previews')


def _try_page_preview(page, orientation, should_cancel, *, allow_lzw=False, use_page_orientation=False):
    from core import source_frames as _sf
    try:
        preview = _sf._raw_lzw_preview(page, should_cancel) if (allow_lzw and int(page.compression) == 5) else _sf._tiff_preview(page, should_cancel=should_cancel)
    except InterruptedError:
        raise
    except (ImportError, OSError, ValueError, MemoryError):
        _sf._check_preview_cancel(should_cancel)
        return None
    if isinstance(preview, _sf._UnavailablePreview):
        return None
    if use_page_orientation:
        return preview if 'Orientation' in page.tags else _sf._orient(preview, orientation)
    return _sf._reorient_page_preview(preview, page, orientation)


def _raw_bitmap_preview(path, orientation, should_cancel=None, *, tif=None):
    import tifffile
    from core import source_frames as _sf
    from core.batch_converter import _raw_preview_pages
    close_tif = False
    try:
        if tif is None:
            tif, close_tif = tifffile.TiffFile(path), True
        candidates = [
            p for p in _raw_preview_pages(tif, should_cancel)
            if not _is_auxiliary_tiff_page(p)
            and int(p.photometric) in (0, 1, 2, 6)
            and (int(p.photometric) in (2, 6) or p.is_reduced)
            and p.samplesperpixel in (1, 3, 4) and np.dtype(p.dtype) in (np.dtype(np.uint8), np.dtype(np.uint16))
            and p.imagewidth * p.imagelength <= 4_000_000 and not p.tags.get('CFARepeatPatternDim')
        ]
        _sort_preview_pages_rgb_first(candidates)
        for page in candidates:
            _sf._check_preview_cancel(should_cancel)
            if (preview := _try_page_preview(page, orientation, should_cancel, allow_lzw=True)) is not None:
                return preview
    except InterruptedError:
        raise
    except (OSError, ValueError, struct.error, tifffile.TiffFileError):
        pass
    finally:
        if close_tif and tif is not None:
            tif.close()
    return None


def _decode_jpeg_ranges(stream, ranges, file_size, orientation, should_cancel, seen=None):
    from core import resource_policy, source_frames as _sf
    for offset, length in ranges:
        if seen is not None:
            if (offset, length) in seen:
                continue
            seen.add((offset, length))
        _sf._check_preview_cancel(should_cancel)
        if not (0 < length <= 32 * 1024 * 1024 and 0 <= offset <= file_size - length):
            continue
        stream.seek(offset)
        if stream.read(2) != b'\xff\xd8':
            continue
        try:
            resource_policy.require_memory(length * 2)
        except MemoryError:
            continue
        stream.seek(offset)
        encoded = stream.read(length)
        if len(encoded) == length and (preview := _sf._decode_pil_preview_bytes(encoded, orientation, should_cancel)) is not None:
            return preview
    return None


def _raw_rw2_preview(path, orientation, should_cancel=None):
    from core import raw_container_previews as containers
    try:
        with open(path, 'rb') as stream:
            if stream.read(4) != containers.RW2_MAGIC:
                return None
            file_size = os.fstat(stream.fileno()).st_size
            return _decode_jpeg_ranges(stream, containers.rw2_jpeg_ranges(stream, file_size, should_cancel),
                                       file_size, orientation, should_cancel)
    except InterruptedError:
        raise
    except OSError:
        return None


def _raw_tiff_jpeg_preview(tif, path, orientation, should_cancel=None):
    from core import source_frames as _sf
    from core.batch_converter import _raw_preview_pages, _tiff_tag_integers
    pages = [p for p in _raw_preview_pages(tif, should_cancel) if not _is_auxiliary_tiff_page(p)]
    _sort_preview_pages_rgb_first(pages)
    file_size = getattr(tif.filehandle, 'size', None)
    if file_size is None:
        try:
            file_size = os.path.getsize(path)
        except OSError:
            return None
    fh, seen_ranges = tif.filehandle, set()
    for page in pages:
        _sf._check_preview_cancel(should_cancel)
        offsets, lengths = _tiff_tag_integers(page.tags.get(513)), _tiff_tag_integers(page.tags.get(514))
        ranges = list(zip(offsets, lengths)) if (offsets is not None and lengths is not None and len(offsets) == len(lengths)) else []
        is_jpeg_ifd = int(page.photometric) in (2, 6) and int(page.compression) in (6, 7)
        if is_jpeg_ifd and len(page.dataoffsets) == 1:
            ranges.append((int(page.dataoffsets[0]), int(page.databytecounts[0])))
        if (preview := _decode_jpeg_ranges(fh, ranges, file_size, orientation, should_cancel, seen_ranges)) is not None:
            return preview
        if (is_jpeg_ifd and 1 < len(page.dataoffsets) == len(page.databytecounts)
                and 0 < sum(int(c) for c in page.databytecounts) <= 32 * 1024 * 1024
                and max(page.imagewidth, page.imagelength) <= 4096 and page.imagewidth * page.imagelength <= 12_000_000):
            if (preview := _try_page_preview(page, orientation, should_cancel)) is not None:
                return preview
    return None


@contextmanager
def _open_rawpy(raw, path):
    if raw is not None:
        yield raw
        return
    import rawpy
    with rawpy.RawPy() as opened:
        opened.open_file(path)
        yield opened


def _raw_preview(raw, orientation, path, should_cancel=None):
    """Read bounded embedded display pixels without unpacking the sensor."""
    import rawpy
    import tifffile
    from core import source_frames as _sf
    from core.batch_converter import _embedded_raw_jpegs
    _sf._check_preview_cancel(should_cancel)
    tif, fallback_shape = _sf._raw_preview_open_tif.get(), _sf._raw_preview_fallback_shape.get()
    if (preview := _sf._raw_rw2_preview(path, orientation, should_cancel)) is not None:
        return preview
    if not (tif is not None and getattr(_embedded_raw_jpegs, '__module__', '') == 'core.batch_converter'):
        for encoded in _embedded_raw_jpegs(path, should_cancel=should_cancel):
            preview = _sf._decode_pil_preview_bytes(encoded, orientation, should_cancel)
            _sf._check_preview_cancel(should_cancel)
            if preview is not None:
                return preview
    owned_tif = None
    try:
        if tif is None:
            from core.image_loader import _RAW_TIFF_MAGICS
            try:
                with open(path, 'rb') as stream:
                    if stream.read(4) in _RAW_TIFF_MAGICS:
                        owned_tif = tif = tifffile.TiffFile(path)
            except (OSError, ValueError, struct.error, tifffile.TiffFileError):
                tif = None
        if tif is not None and (preview := _raw_tiff_jpeg_preview(tif, path, orientation, should_cancel)) is not None:
            return preview
        if (preview := _sf._raw_bitmap_preview(path, orientation, should_cancel, tif=tif)) is not None:
            return preview
    finally:
        if owned_tif is not None:
            owned_tif.close()
    from core.resource_policy import require_memory
    require_memory(_sf.PREVIEW_DECODE_BUDGET)
    _sf._check_preview_cancel(should_cancel)
    try:
        with _open_rawpy(raw, path) as raw_obj:
            _sf._check_preview_cancel(should_cancel)
            sizes = getattr(raw_obj, 'sizes', None)
            raw_pixels = (max(int(getattr(sizes, 'width', 0) or 0) * int(getattr(sizes, 'height', 0) or 0),
                              int(getattr(sizes, 'raw_width', 0) or 0) * int(getattr(sizes, 'raw_height', 0) or 0))
                          if sizes is not None else 0)
            if raw_pixels <= 500_000_000:
                thumb = raw_obj.extract_thumb()
                _sf._check_preview_cancel(should_cancel)
                if thumb.format == rawpy.ThumbFormat.JPEG and len(thumb.data) <= 32 * 1024 * 1024:
                    with Image.open(BytesIO(thumb.data)) as image:
                        return _sf._orient(_sf._pil_preview(image, should_cancel=should_cancel), orientation)
                if (thumb.format == rawpy.ThumbFormat.BITMAP and thumb.data.ndim == 3
                        and thumb.data.shape[2] == 3 and thumb.data.nbytes * 4 <= _sf.PREVIEW_DECODE_BUDGET):
                    return _sf._orient(_sf._small(cv2.cvtColor(thumb.data, cv2.COLOR_RGB2BGR)), orientation)
    except (rawpy.LibRawError, rawpy.LibRawNoThumbnailError, rawpy.LibRawUnsupportedThumbnailError, OSError):
        pass
    w, h = ((raw.sizes.width, raw.sizes.height) if raw is not None
            else (fallback_shape[1], fallback_shape[0]) if fallback_shape is not None else (_sf.PREVIEW_EDGE, _sf.PREVIEW_EDGE))
    logger.warning('RAW preview unavailable without sensor decode path=%s', path)
    return _sf._orient(_sf._unavailable_preview(w, h), orientation)


def _raw_file_generation(path):
    from core import source_frames as _sf
    try:
        with open(path, 'rb') as stream:
            return _sf._file_generation(stream)
    except OSError:
        return None


def _scan_linear_raw_calibration(path, raw, generation, tiff_source, should_cancel):
    from core import source_frames as _sf
    from utils.linear_dng import _camera_raw_calibration, _linear_dng_calibration, _validate_metadata, is_dng_file
    if tiff_source:
        metadata = _linear_dng_calibration(path)
        _validate_metadata(metadata)
        return metadata
    metadata = None
    if generation is not None:
        with _raw_calibration_lock:
            entry = _raw_calibrations.get(path)
            if entry is not None and entry[0] == generation:
                metadata = entry[1]
    if metadata is None:
        if is_dng_file(path):
            metadata = _linear_dng_calibration(path)
            _validate_metadata(metadata)
            return metadata
        metadata = _camera_raw_calibration(path, raw)
    _sf._check_preview_cancel(should_cancel)
    if generation is not None:
        if _sf._raw_file_generation(path) != generation:
            raise OSError(f'Source changed while reading RAW calibration: {path}')
        with _raw_calibration_lock:
            _raw_calibrations[path] = generation, metadata
            _raw_calibrations.move_to_end(path)
            if len(_raw_calibrations) > _RAW_CALIBRATION_CACHE_LIMIT:
                _raw_calibrations.popitem(last=False)
    return metadata


def _raw_embedded_fallback(path, tif, header_only, should_cancel):
    """Embedded-preview scan result when LibRaw cannot open the RAW file.

    Returns (preview, sensor_shape, width, height, orientation); width/height
    are 0 when no usable embedded representation exists. Header-only scans
    read dimensions from TIFF pages without decoding pixels.
    """
    from core import source_frames as _sf
    if not header_only:
        try:
            with _sf._contextvar_scope(_sf._raw_preview_open_tif, tif):
                preview = _sf._raw_preview(None, 1, path, should_cancel)
        except (InterruptedError, MemoryError):
            raise
        except Exception:
            logger.debug('Embedded RAW preview decode failed', exc_info=True)
            return None, (), 0, 0, 1
        if preview is None or isinstance(preview, _sf._UnavailablePreview):
            return None, (), 0, 0, 1
        return preview, (), int(preview.shape[1]), int(preview.shape[0]), 1
    import tifffile
    from core.batch_converter import _raw_preview_pages
    close_tif = False
    try:
        if tif is None:
            tif, close_tif = tifffile.TiffFile(path), True
        pages = [p for p in _raw_preview_pages(tif, should_cancel) if not _is_auxiliary_tiff_page(p)]
        if not pages:
            return None, (), 0, 0, 1
        pages.sort(key=lambda p: (bool(getattr(p, 'is_reduced', False)),
                                   -int(p.imagewidth) * int(p.imagelength)))
        page = pages[0]
        width, height = _sf._orient_dims(int(page.imagewidth), int(page.imagelength), 1)
        return None, (), width, height, 1
    except (InterruptedError, MemoryError):
        raise
    except Exception:
        logger.debug('Embedded RAW header scan failed', exc_info=True)
        return None, (), 0, 0, 1
    finally:
        if close_tif and tif is not None:
            tif.close()


def _inspect_dng_linear_fallback(path, tif=None):
    """Inspect the primary non-auxiliary LinearRaw DNG page for LibRaw-independent geometry."""
    import tifffile
    from core.batch_converter import _raw_preview_pages
    from core.raw_develop import _read_dng_tag_floats
    close_tif = False
    try:
        if tif is None:
            tif, close_tif = tifffile.TiffFile(path), True
        if not getattr(tif, 'is_dng', False):
            return None
        pages = [
            p for p in _raw_preview_pages(tif)
            if not _is_auxiliary_tiff_page(p)
            and int(getattr(p, 'photometric', 0) or 0) == 34892
            and int(getattr(p, 'samplesperpixel', 0) or 0) == 3
            and np.dtype(p.dtype) in (np.dtype(np.uint8), np.dtype(np.uint16))
        ]
        if not pages:
            return None
        pages.sort(key=lambda p: (bool(getattr(p, 'is_reduced', False)),
                                   -int(p.imagewidth) * int(p.imagelength)))
        raw_page = pages[0]
        top_pages = [p for p in tif.pages if not _is_auxiliary_tiff_page(p)]
        full_top = [p for p in top_pages if not getattr(p, 'is_reduced', False)]
        root = next((p for p in (full_top or top_pages) if 50706 in p.tags),
                    (full_top or top_pages or [None])[0])

        def tag(code):
            found = raw_page.tags.get(code)
            if found is None and root is not None:
                found = root.tags.get(code)
            return found

        width, height = int(raw_page.imagewidth), int(raw_page.imagelength)
        y0, x0, y1, x1 = 0, 0, height, width
        if (area_tag := tag(50829)) is not None:
            values = _read_dng_tag_floats(area_tag, signed=False)
            if values is None or values.size != 4:
                return None
            area = [int(round(float(v))) for v in values]
            if not (0 <= area[0] < area[2] <= height and 0 <= area[1] < area[3] <= width):
                return None
            y0, x0, y1, x1 = area
        origin_tag, size_tag = tag(50719), tag(50720)
        if origin_tag is not None or size_tag is not None:
            if origin_tag is not None:
                origin = _read_dng_tag_floats(origin_tag, signed=False)
                if origin is None or origin.size < 2:
                    return None
                ox, oy = int(round(float(origin[0]))), int(round(float(origin[1])))
            else:
                ox = oy = 0
            if size_tag is not None:
                size = _read_dng_tag_floats(size_tag, signed=False)
                if size is None or size.size < 2:
                    return None
                crop_width, crop_height = int(round(float(size[0]))), int(round(float(size[1])))
            else:
                crop_width, crop_height = (x1 - x0) - ox, (y1 - y0) - oy
            nx0, ny0, nx1, ny1 = x0 + ox, y0 + oy, x0 + ox + crop_width, y0 + oy + crop_height
            if not (x0 <= nx0 < nx1 <= x1 and y0 <= ny0 < ny1 <= y1):
                return None
            x0, y0, x1, y1 = nx0, ny0, nx1, ny1
        crop_height, crop_width = y1 - y0, x1 - x0
        if crop_height <= 0 or crop_width <= 0:
            return None
        orientation = 1
        if (orient_tag := tag(274)) is not None:
            orient = _read_dng_tag_floats(orient_tag, signed=False)
            if orient is None or orient.size != 1:
                return None
            orientation = int(round(float(orient[0])))
            if orientation not in range(1, 9):
                return None
        post_width, post_height = (crop_height, crop_width) if orientation in (5, 6, 7, 8) else (crop_width, crop_height)
        return post_width, post_height, orientation, (crop_height, crop_width)
    except InterruptedError:
        raise
    except (OSError, ValueError, struct.error, tifffile.TiffFileError):
        logger.debug('Linear DNG fallback inspection failed path=%s', path, exc_info=True)
        return None
    finally:
        if close_tif and tif is not None:
            tif.close()


def _scan_dng_linear_fallback(path, tif, linear, metadata, direct_info, header_only, should_cancel):
    from core import source_frames as _sf
    if direct_info is not None:
        width, height = int(direct_info.width), int(direct_info.height)
        orientation = int(direct_info.orientation)
        sensor_shape = (int(direct_info.height), int(direct_info.width))
        if orientation in (5, 6, 7, 8):
            width, height = height, width
    else:
        info = _inspect_dng_linear_fallback(path, tif)
        if info is None:
            return None
        width, height, orientation, sensor_shape = info
    if metadata is None:
        try:
            if tif is not None and bool(getattr(tif, 'is_dng', False)):
                from utils.linear_dng import _read_linear_dng_header_from_tif
                metadata, direct_info = _read_linear_dng_header_from_tif(tif)
            else:
                from utils.linear_dng import _read_linear_dng_header_from_tif
                import tifffile
                with tifffile.TiffFile(path) as opened:
                    metadata, direct_info = _read_linear_dng_header_from_tif(opened)
        except InterruptedError:
            raise
        except Exception:
            logger.debug('Linear DNG fallback calibration unavailable path=%s', path, exc_info=True)
            metadata = None
    if metadata is None:
        return None
    raw_kind = 'linear_direct' if direct_info is not None else 'cfa'
    preview = None
    if not header_only:
        with _sf._contextvar_scope(_sf._raw_preview_open_tif, tif):
            preview = _sf._raw_preview(None, orientation, path, should_cancel)
    return preview, sensor_shape, width, height, orientation, metadata, raw_kind, np.dtype(np.uint16)


def _scan_raw_source(tif, path, stamp, scale, linear, header_only, tiff_source, should_cancel, metadata_out, px_size_out, profiles_out):
    import rawpy
    from core import source_frames as _sf
    from core.image_loader import _raw_oriented_size, _read_safe_exif, _safe_exif_bytes
    from core.raw_look import raw_source_profile
    from core.resource_policy import raw_sensor_shape
    from utils.image_utils import SourceExifTooLarge
    generation = _sf._raw_file_generation(path) if linear and not tiff_source else None
    metadata, raw_kind = None, 'cfa'
    direct_info = None
    if linear and tif is not None and bool(getattr(tif, 'is_dng', False)):
        from utils.linear_dng import _read_linear_dng_header_from_tif
        metadata, direct_info = _read_linear_dng_header_from_tif(tif)
        raw_kind = 'linear_direct' if direct_info is not None else 'cfa'
    frame_dtype = np.dtype(np.uint16)
    try:
        with rawpy.RawPy() as raw:
            raw.open_file(path)
            _sf._check_preview_cancel(should_cancel)
            sensor_shape = raw_sensor_shape(raw.sizes)
            width, height = _raw_oriented_size(raw.sizes)
            orientation = (1, 2, 4, 3, 5, 8, 6, 7)[raw.sizes.flip] if raw.sizes.flip in range(8) else 1
            if linear and metadata is None:
                metadata = _scan_linear_raw_calibration(path, raw, generation, tiff_source, should_cancel)
            _sf._check_preview_cancel(should_cancel)
            with _sf._contextvar_scope(_sf._raw_preview_open_tif, tif):
                preview = None if header_only else _sf._raw_preview(raw, orientation, path, should_cancel)
    except InterruptedError:
        raise
    except (rawpy.LibRawError, OSError, ValueError) as exc:
        fallback = (_scan_dng_linear_fallback(path, tif, linear, metadata, direct_info, header_only, should_cancel)
                    if os.path.splitext(path)[1].lower() == '.dng' else None)
        if fallback is not None:
            preview, sensor_shape, width, height, orientation, metadata, raw_kind, frame_dtype = fallback
        elif linear:
            raise exc
        else:
            # The bundled LibRaw cannot unpack this RAW variant, but the file may
            # still carry a displayable embedded preview. Linear sensor scans stay
            # strict above because a preview is not sensor data.
            preview, sensor_shape, width, height, orientation = _raw_embedded_fallback(
                path, tif, header_only, should_cancel)
            if width <= 0 or height <= 0 or (not header_only and preview is None):
                raise exc
            if preview is not None:
                frame_dtype = preview.dtype
    _sf._check_preview_cancel(should_cancel)
    _sf._append_tiff_px_size(tif, px_size_out, append_none=True)
    if metadata_out is not None or profiles_out is not None:
        raw_profile = b'' if linear else raw_source_profile()
        raw_exif = b''
        if metadata_out is not None:
            if tif is not None and getattr(tif, 'filehandle', None) is not None:
                try:
                    from utils.raw_exif import read_tiff_raw_exif_from_stream
                    fh = tif.filehandle
                    fh.seek(0)
                    raw_exif = _safe_exif_bytes(path, read_tiff_raw_exif_from_stream(fh, fh.read(4)))
                except SourceExifTooLarge:
                    raise
                except Exception:
                    raw_exif = _read_safe_exif(path)
            else:
                raw_exif = _read_safe_exif(path)
        _sf._record_scan_metadata(metadata_out, profiles_out, raw_exif, raw_profile)
    return _sf._make_source_frame(path, 0, height, width, 3, frame_dtype, preview, stamp, scale, orientation,
                                  linear_metadata=metadata, preview_is_display=True, raw_sensor_shape=sensor_shape, _raw_kind=raw_kind,
                                  _preview_is_embedded=preview is not None and not isinstance(preview, _sf._UnavailablePreview))
