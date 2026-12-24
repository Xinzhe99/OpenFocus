"""Region cropping, direct mmap TIFF/linear-DNG reads, and active-tile resolution."""
from contextlib import contextmanager
from functools import partial
import mmap
import os

import numpy as np

from core.fusion_color import FusionColorTransform


def _fits_region(shape, x, y, width, height):
    return x >= 0 and y >= 0 and width >= 0 and height >= 0 and x + width <= shape[1] and y + height <= shape[0]


def _crop_array(image, x, y, width, height, channels=None):
    crop = image[y:y + height, x:x + width]
    return crop[:, :, :channels] if channels is not None and crop.ndim == 3 else crop


def _crop_pixels(image, *, x, y, width, height, channels):
    return _crop_array(image, x, y, width, height, channels)


def crop_frame(frame, x, y, width, height, *, channels=None, should_cancel=None, store_source=None):
    from core import source_frames as _sf
    if store_source is None:
        store_source = not (isinstance(frame, (_sf.SourceFrame, _sf.ProcessedFrame))
                            and not isinstance(frame, (_sf.RetainedFrame, _sf.PreparedFrame)))
    shape = (height, width, channels) if (channels is not None and frame.ndim == 3) else (height, width) + frame.shape[2:]
    return _sf.process_frame(frame, partial(_crop_pixels, x=x, y=y, width=width, height=height, channels=channels),
                             shape=shape, should_cancel=should_cancel, scratch_bytes=0, store_source=store_source)


def is_direct_rgb_tiff(frame):
    from core import source_frames as _sf
    return bool(isinstance(frame, _sf.SourceFrame) and frame._rgb_tiff_offset is not None)


def _mmap_region_spec(frame_shape, dtype, width, height, channels):
    src_ch = frame_shape[2] if len(frame_shape) == 3 else 1
    out_ch = src_ch if channels is None or len(frame_shape) != 3 else channels
    out_shape = (height, width) if len(frame_shape) == 2 else (height, width, out_ch)
    return src_ch, out_ch, out_shape


def _read_mmap_rgb_region(stream, offset, frame_shape, dtype, x, y, width, height, channels, should_cancel, *, admit=True):
    from core import _alignment_kernels as _native_kernels
    from core.openfocus_alignment import _run_row_bands
    from core.registration import _warp_thread_budget
    from core.resource_policy import require_memory
    src_ch, out_ch, out_shape = _mmap_region_spec(frame_shape, dtype, width, height, channels)
    if width == 0 or height == 0:
        return np.empty(out_shape, dtype=dtype)
    if admit:
        require_memory(height * width * out_ch * dtype.itemsize)
    output = np.empty(out_shape, dtype=dtype)
    with mmap.mmap(stream.fileno(), 0, access=mmap.ACCESS_READ) as mm:
        rgb_full = np.ndarray(frame_shape, dtype=dtype, buffer=mm, offset=offset)
        try:
            rgb_crop = rgb_full[y:y + height, x:x + width]
            if len(frame_shape) == 3 and src_ch == 3 and out_ch == 3 and _native_kernels.available() and dtype in (np.uint8, np.uint16):
                swap_fn = _native_kernels.swap_rgb_to_bgr_rows_u8 if dtype == np.uint8 else _native_kernels.swap_rgb_to_bgr_rows_u16
                _run_row_bands(height, 128, should_cancel, swap_fn, rgb_crop, output,
                               parallel_pixels=height * width, workers=_warp_thread_budget())
            else:
                bgr_crop = rgb_crop[..., ::-1] if rgb_crop.ndim == 3 else rgb_crop
                output[...] = bgr_crop[:, :, :channels] if (channels is not None and bgr_crop.ndim == 3) else bgr_crop
            del rgb_crop
        finally:
            del rgb_full
    return output


def _read_direct_rgb_tiff_region(frame, x, y, width, height, *, channels=None, should_cancel=None):
    from core import source_frames as _sf
    from core.resource_policy import require_memory
    _sf._check_resolution_cancel(should_cancel)
    if not is_direct_rgb_tiff(frame):
        raise TypeError('_read_direct_rgb_tiff_region requires a direct-mapped RGB SourceFrame')
    if not _fits_region(frame.shape, x, y, width, height):
        raise ValueError('Requested region does not fit the frame')
    dtype = np.dtype(frame.dtype)
    _, out_ch, out_shape = _mmap_region_spec(frame.shape, dtype, width, height, channels)
    if width == 0 or height == 0:
        return np.empty(out_shape, dtype=dtype)
    require_memory(height * width * out_ch * dtype.itemsize)
    with frame._open_direct_tiff() as stream:
        output = _read_mmap_rgb_region(stream, frame._rgb_tiff_offset, frame.shape, dtype,
                                       x, y, width, height, channels, should_cancel, admit=False)
    _sf._check_resolution_cancel(should_cancel)
    return output


def _is_uncompressed_contiguous_linear_dng(frame):
    from core import source_frames as _sf
    return bool(
        isinstance(frame, _sf.SourceFrame) and frame.linear_metadata is not None
        and frame._raw_kind == 'linear_direct' and frame.scale == 1 and not frame.transforms
        and frame.orientation == 1 and frame.ndim == 3 and frame.shape[2] == 3
        and frame.dtype == np.dtype(np.uint16)
        and os.path.splitext(frame.path)[1].lower() in ('.dng', '.tif', '.tiff')
    )


@contextmanager
def _open_verified_tiff_stream(frame, *, linear_dng=False):
    import tifffile
    from core import source_frames as _sf
    with open(frame.path, 'rb') as stream:
        generation = _sf._file_generation(stream)
        if (generation[:2] if generation is not None else _sf._fingerprint(frame.path)) != frame.fingerprint:
            raise OSError(f'Source changed since it was opened; reopen the stack: {frame.path}')
        info = None
        if linear_dng or generation is not None:
            with tifffile.TiffFile(stream) as tif:
                if linear_dng:
                    from core.image_loader import linear_raw_metadata_matches
                    from utils.linear_dng import _read_linear_dng_header_from_tif
                    metadata, direct_info = _read_linear_dng_header_from_tif(tif)
                    if not linear_raw_metadata_matches(metadata, frame.linear_metadata):
                        raise ValueError(f'Camera calibration changed: {frame.path}')
                    if (direct_info is not None and direct_info.is_memmappable
                            and direct_info.samplesperpixel == 3
                            and (direct_info.height, direct_info.width, 3) == frame.shape):
                        info = direct_info
                else:
                    page = tif.pages[frame.page]
                    if (page.is_memmappable and int(page.photometric) == 2 and page.axes == 'YXS'
                            and page.shape == frame.shape and page.samplesperpixel == 3
                            and page.dtype == frame.dtype and frame.dtype in (np.uint8, np.uint16)
                            and frame.dtype.newbyteorder(tif.byteorder).isnative
                            and page.bitspersample == frame.dtype.itemsize * 8):
                        info = page.dataoffsets[0]
        if generation is not None and _sf._file_generation(stream) != generation:
            raise OSError(f'Source changed while opening the {"DNG" if linear_dng else "TIFF"}: {frame.path}')
        yield stream, generation, info


def _read_direct_linear_dng_region(frame, x, y, width, height, *, channels=None, should_cancel=None):
    from core import source_frames as _sf
    from core.resource_policy import require_memory
    _sf._check_resolution_cancel(should_cancel)
    if not _fits_region(frame.shape, x, y, width, height):
        return None
    dtype = np.dtype(np.uint16)
    _, out_ch, out_shape = _mmap_region_spec(frame.shape, dtype, width, height, channels)
    if width == 0 or height == 0:
        return np.empty(out_shape, dtype=dtype)
    require_memory(height * width * out_ch * dtype.itemsize)
    with _open_verified_tiff_stream(frame, linear_dng=True) as (stream, _, direct_info):
        if direct_info is None:
            return None
        output = _read_mmap_rgb_region(stream, direct_info.dataoffsets[0], frame.shape, dtype,
                                       x, y, width, height, channels, should_cancel, admit=False)
        _sf._ensure_unchanged(frame.path, frame.fingerprint, 'Source changed while reading DNG region')
    _sf._check_resolution_cancel(should_cancel)
    return output


def _unwrap_region_target(frame, x, y, width, height, channels, should_cancel):
    from core import source_frames as _sf
    from core.registration import _merge_cancel_callbacks
    target, rx, ry, rw, rh, rc = frame, int(x), int(y), int(width), int(height), channels
    while type(target) is _sf.ProcessedFrame and isinstance(target.processor, partial) and target.processor.func is _crop_pixels:
        kw = target.processor.keywords
        if not _fits_region((kw['height'], kw['width']), rx, ry, rw, rh):
            return None
        left, top, inner_c, src_shape = kw['x'], kw['y'], kw.get('channels'), target.source.shape
        if not _fits_region(src_shape, left, top, kw['width'], kw['height']) or (
                inner_c is not None and len(src_shape) == 3 and not 0 <= inner_c <= src_shape[2]):
            return None
        rx, ry = rx + int(left), ry + int(top)
        rc = inner_c if rc is None else (min(rc, inner_c) if inner_c is not None else rc)
        target = target.source
        if isinstance(target, _sf.ProcessedFrame):
            should_cancel = _merge_cancel_callbacks(should_cancel, target.should_cancel)
    return target, rx, ry, rw, rh, rc, should_cancel


def _copy_region_pixels(crop, should_cancel):
    from core import source_frames as _sf
    from core.resource_policy import require_memory
    require_memory(crop.nbytes)
    pixels = np.array(crop, copy=True, order='C')
    _sf._check_resolution_cancel(should_cancel)
    return pixels


def _crop_cached_frame(cache, target_frame, x, y, width, height, channels, borrow, should_cancel):
    from core import source_frames as _sf
    if cache is None or not isinstance(target_frame, (_sf.SourceFrame, _sf.ProcessedFrame)):
        return None
    if (hit := cache.get(target_frame, should_cancel=should_cancel)) is None:
        return None
    crop = _crop_array(hit, x, y, width, height, channels)
    return crop if borrow else _copy_region_pixels(crop, should_cancel)


def _try_resolve_region_direct(frame, x, y, width, height, *, channels=None, should_cancel=None, borrow=False,
                               tile_mask=None):
    from core import frame_resolution_cache as _resolution_cache
    from core import openfocus_alignment as _oa
    from core import source_frames as _sf
    from core.registration import _merge_cancel_callbacks
    if isinstance(frame, _sf.ProcessedFrame):
        should_cancel = _merge_cancel_callbacks(should_cancel, frame.should_cancel)
    _sf._check_resolution_cancel(should_cancel)
    if frame.ndim < 2 or not _fits_region(frame.shape, x, y, width, height):
        return None
    cache = _resolution_cache.current()
    if (cached := _crop_cached_frame(cache, frame, x, y, width, height, channels, borrow, should_cancel)) is not None:
        return cached
    if (unwrapped := _unwrap_region_target(frame, x, y, width, height, channels, should_cancel)) is None:
        return None
    target, tx, ty, tw, th, tc, should_cancel = unwrapped
    _sf._check_resolution_cancel(should_cancel)
    if target is not frame and (cached := _crop_cached_frame(cache, target, tx, ty, tw, th, tc, borrow, should_cancel)) is not None:
        return cached
    if tile_mask is not None and not (
            type(target) is _sf.ProcessedFrame and isinstance(target.processor, partial)
            and target.processor.func is _oa._ORIGINAL_APPLY_ALIGNMENT
            and target.processor.keywords.get('interpolation') == 'lanczos'):
        return None
    if is_direct_rgb_tiff(target):
        return _read_direct_rgb_tiff_region(target, tx, ty, tw, th, channels=tc, should_cancel=should_cancel)
    if _is_uncompressed_contiguous_linear_dng(target) and (
            direct_linear := _read_direct_linear_dng_region(target, tx, ty, tw, th, channels=tc, should_cancel=should_cancel)) is not None:
        return direct_linear
    if type(target) is not _sf.ProcessedFrame:
        return None
    processor, inner = target.processor, (getattr(cache, '_cache', cache) if cache is not None else None)
    if (borrow and cache is not None and getattr(cache, 'enabled', True)
            and not getattr(cache, 'degraded', False) and not getattr(cache, 'read_only', False)
            and not getattr(cache, 'closed', False)
            and (inner is None or inner._used + target.nbytes <= inner.max_bytes)):
        return None
    if isinstance(processor, FusionColorTransform):
        if isinstance(target.source, np.ndarray):
            from core.frame_storage import frame_region
            with frame_region(target.source, (slice(ty, ty + th), slice(tx, tx + tw))) as pixels:
                region = processor(pixels, should_cancel=should_cancel)
        else:
            pixels = _try_resolve_region_direct(target.source, tx, ty, tw, th, should_cancel=should_cancel, borrow=borrow)
            if pixels is None:
                return None
            region = processor(pixels, should_cancel=should_cancel)
        return region if tc is None else region[..., :tc]
    if isinstance(processor, partial) and processor.func is _oa.apply_alignment_region:
        kw = processor.keywords
        target_obj = kw.get('transform')
        if isinstance(target_obj, _oa.AlignmentTransform) and 'x' in kw and 'y' in kw:
            region = _oa.apply_alignment_region(
                target.source, target_obj, int(kw['x']) + tx, int(kw['y']) + ty, tw, th,
                channels=tc, interpolation=kw.get('interpolation'),
                should_cancel=_merge_cancel_callbacks(should_cancel, kw.get('should_cancel')),
                canvas_shape=kw.get('canvas_shape'),
            )
            _sf._check_resolution_cancel(should_cancel)
            return region
    if (warp := _sf._match_alignment_processor(processor)) is None:
        return None
    kind, target_obj, interp, proc_cancel = warp
    if kind == 'perspective':
        region = target_obj.warp_region(target.source, tx, ty, tw, th, channels=tc, should_cancel=should_cancel)
    elif kind == 'alignment' and processor.func is _oa.apply_alignment and _oa.apply_alignment is _oa._ORIGINAL_APPLY_ALIGNMENT:
        region = _oa.apply_alignment_region(target.source, target_obj, tx, ty, tw, th, channels=tc, interpolation=interp,
                                            should_cancel=_merge_cancel_callbacks(should_cancel, proc_cancel),
                                            tile_mask=tile_mask)
    elif kind == 'translation' and processor.func is _oa.apply_translation and _oa.apply_translation is _oa._ORIGINAL_APPLY_TRANSLATION:
        region = _oa.apply_translation_region(target.source, target_obj, tx, ty, tw, th, channels=tc,
                                              should_cancel=_merge_cancel_callbacks(should_cancel, proc_cancel))
    else:
        return None
    _sf._check_resolution_cancel(should_cancel)
    return region


def resolve_active_tiles(frame, tiles, tile_size, should_cancel):
    """Borrow cached pixels or resample contributing tiles without caching a partial frame."""
    from core import frame_resolution_cache, source_frames as _sf
    from core.registration import _merge_cancel_callbacks

    cache = frame_resolution_cache.current()
    if (type(frame) is not _sf.ProcessedFrame or not getattr(cache, 'read_only', False)
            or frame.shape[0] < 16 or frame.shape[2:] != (3,)
            or frame.dtype not in (np.uint8, np.uint16) or tiles.all()):
        return None
    should_cancel = _merge_cancel_callbacks(should_cancel, frame.should_cancel)
    exposure = frame.processor if type(frame.processor) is _sf._ExposureGain else None
    if exposure is not None:
        if (hit := cache.get(frame, should_cancel=should_cancel)) is not None:
            return hit
        # The depth pass must already have measured the entire aligned frame.
        if exposure.gain is None or exposure.normalize:
            return None
        frame = frame.source
    h, w = frame.shape[:2]
    mask = np.ascontiguousarray(tiles, dtype=np.bool_).view(np.uint8)
    pixels = _sf._try_resolve_region_direct(frame, 0, 0, w, h, should_cancel=should_cancel,
                                            borrow=True, tile_mask=(mask, tile_size))
    if pixels is None or exposure is None:
        return pixels
    from core.resource_policy import require_memory
    require_memory(pixels.nbytes + _sf._exposure_workspace_bytes(frame))
    return exposure._apply(pixels, should_cancel)


def read_rgb_tiff_rows(frame, y0, y1, dest_buf, *, should_cancel=None):
    from core import source_frames as _sf
    _sf._check_resolution_cancel(should_cancel)
    if not is_direct_rgb_tiff(frame):
        raise TypeError('read_rgb_tiff_rows requires a direct-mapped RGB SourceFrame')
    row_count = int(y1) - int(y0)
    if row_count <= 0:
        return dest_buf[:0]
    row_bytes = frame.shape[1] * frame.shape[2] * frame.dtype.itemsize
    expected_bytes = row_count * row_bytes
    view = memoryview(dest_buf[:row_count]).cast('B')
    with frame._open_direct_tiff() as stream:
        stream.seek(frame._rgb_tiff_offset + int(y0) * row_bytes)
        offset = 0
        while offset < expected_bytes:
            _sf._check_resolution_cancel(should_cancel)
            n = stream.readinto(view[offset:expected_bytes])
            if not n:
                raise OSError(f'Truncated RGB TIFF row read from {frame.path}')
            offset += n
    _sf._check_resolution_cancel(should_cancel)
    return dest_buf[:row_count]


@contextmanager
def borrow_frame_region(frame, key, *, should_cancel=None):
    from core import source_frames as _sf
    from core.frame_storage import frame_region
    if (isinstance(frame, _sf.ProcessedFrame) and not isinstance(frame, (_sf.PreparedFrame, _sf.RetainedFrame))
            and isinstance(key, tuple) and len(key) == 2
            and all(isinstance(s, slice) and s.step in (None, 1) and s.start is not None and s.stop is not None for s in key)):
        sy, sx = key
        direct = _sf._try_resolve_region_direct(
            frame, int(sx.start), int(sy.start), int(sx.stop) - int(sx.start), int(sy.stop) - int(sy.start),
            should_cancel=should_cancel, borrow=True)
        if direct is not None:
            with frame_region(direct) as region:
                yield region
            return
    image = _sf.resolve_frame(frame, should_cancel=should_cancel)
    if isinstance(frame, _sf.SourceFrame) and frame._rgb_tiff_offset is not None:
        yield image[key]
    else:
        with frame_region(image, key) as region:
            yield region


def resolve_region(frame, x, y, width, height, *, channels=None, should_cancel=None):
    from core import source_frames as _sf
    from core.frame_storage import scratch_directory
    _sf._check_resolution_cancel(should_cancel)
    region = _sf.crop_frame(frame, x, y, width, height, channels=channels)
    if (direct := _sf._try_resolve_region_direct(frame, x, y, width, height, channels=channels, should_cancel=should_cancel)) is not None:
        if direct.shape != region.shape:
            raise ValueError('Requested region does not fit the frame')
        return direct if (direct.flags.owndata and direct.flags.c_contiguous) else _copy_region_pixels(direct, should_cancel)
    with scratch_directory():
        _sf.select_frame_scratch((frame,), should_cancel=should_cancel)
        crop = region.processor(_sf.resolve_frame(frame, should_cancel=should_cancel))
    if crop.shape != region.shape:
        raise ValueError('Requested region does not fit the frame')
    return _copy_region_pixels(crop, should_cancel)
