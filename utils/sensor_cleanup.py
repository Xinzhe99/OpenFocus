"""Opt-in sensor-coordinate defect correction and mild spatial denoising."""
from concurrent.futures import ThreadPoolExecutor
from contextlib import ExitStack, contextmanager
from dataclasses import dataclass, field
from functools import partial
from io import BytesIO
import math
import os
import sys
from typing import Optional
import warnings

from PIL import Image
import cv2
import numpy as np

from core.registration import RegistrationCancelled
from utils.image_utils import read_image_exif
from utils.logging_setup import get_logger

_LOG = get_logger(__name__)

_AUTO_DEFECT_SAMPLES = 9
_DEFECT_TILE = 256
_DEFECT_BATCH = 4096
_VERIFY_CHUNK = 2048
_SPARSE_DEFECT_LIMIT = 32768
_NATIVE_SPARSE_DEFECT_FACTOR = 4
_MAX_DEFECT_CLUSTER_SPAN = 5
_MAX_DEFECT_CLUSTER_AREA = 20
_NEIGHBOR_OFFSETS = ((-1, -1), (-1, 0), (-1, 1), (0, -1), (0, 1), (1, -1), (1, 0), (1, 1))
_MEDIAN7_OFFSETS = tuple((dy, dx) for dy in range(-3, 4) for dx in range(-3, 4))
_NEIGHBORS = np.array([[1, 1, 1], [1, 0, 1], [1, 1, 1]], dtype=np.uint8)
_RING_KERNEL = np.ones((3, 3), dtype=np.uint8)


def _native_threads():
    return min(16, os.cpu_count() or 1)


class SensorCleanupCancelled(RegistrationCancelled):
    """Sensor cleanup was cancelled by its caller."""


def _check_cancel(callback):
    if callback is not None and callback():
        raise SensorCleanupCancelled()


@contextmanager
def _open_frame_3d(frame, should_cancel):
    from core.frame_storage import frame_region
    from core.source_frames import resolve_frame
    with frame_region(resolve_frame(frame, should_cancel=should_cancel)) as image:
        yield image[..., None] if image.ndim == 2 else image

_NATIVE_VERIFY_UNAVAILABLE = object()


def _native_verify_candidates():
    from core._native import load_native
    native = load_native()
    return None if native is None else getattr(native, 'sensor_verify_candidates_cpp', None)


def _verify_candidates_native(sites, samples, height, width, color_channels,
                              use_median7, min_votes, should_cancel, preopened=None):
    """One batched native verification, or a sentinel when the Python path must run."""
    verify = _native_verify_candidates()
    if verify is None or not sites.size or not samples:
        return _NATIVE_VERIFY_UNAVAILABLE
    with ExitStack() as stack:
        images = [preopened[i] if preopened is not None and i < len(preopened)
                  else stack.enter_context(_open_frame_3d(frame, should_cancel))
                  for i, frame in enumerate(samples)]
        channel_set = {_sensor_channels(image) for image in images}
        if len(channel_set) != 1 or any(image.shape[:2] != (height, width) for image in images):
            return _NATIVE_VERIFY_UNAVAILABLE
        prepared = [image if image.flags.c_contiguous else np.ascontiguousarray(image)
                    for image in images]
        isolated, cluster = verify(
            prepared, np.ascontiguousarray(sites, dtype=np.intp), channel_set.pop(),
            color_channels, use_median7, min_votes, _native_threads())
    _check_cancel(should_cancel)
    isolated = np.asarray(isolated, dtype=np.intp)
    cluster = np.asarray(cluster, dtype=np.intp)
    if not isolated.size and not cluster.size:
        return None
    all_arr = (np.sort(np.concatenate([isolated, cluster])) if isolated.size and cluster.size
               else (cluster if cluster.size else isolated))
    return all_arr, isolated, cluster


def _native_verify_ready(samples):
    """True when the native verifier can carry the whole sample stack."""
    if _native_verify_candidates() is None or not samples:
        return False
    try:
        return len({_sensor_channels(frame) for frame in samples}) == 1
    except (TypeError, ValueError):
        return False


def validate_sensor_source_orientation(paths, cancel_callback=None):
    """Require inspectable, sensor-oriented still images for defect masking."""
    from core.image_loader import RAW_FORMATS

    guidance = ("Use sensor-oriented still images with neutral EXIF orientation "
                "and a mask made for those pixels, or disable the defect mask.")
    inspectable = {'JPEG', 'PNG', 'TIFF', 'BMP', 'WEBP'}
    for path in paths:
        _check_cancel(cancel_callback)
        if os.path.splitext(os.fspath(path))[1].lower() in RAW_FORMATS:
            raise ValueError(f"Cannot use a sensor defect mask with RAW source {path}: "
                             f"the RAW decoder may orient pixels. {guidance}")
        try:
            with warnings.catch_warnings():
                warnings.simplefilter('error')
                with Image.open(path) as image:
                    if image.format not in inspectable:
                        raise ValueError(f"unsupported image format {image.format}")
                    page = 0
                    while True:
                        _check_cancel(cancel_callback)
                        try:
                            image.seek(page)
                        except EOFError:
                            break
                        orientation = read_image_exif(image).get(274, 1)
                        if type(orientation) is not int or orientation != 1:
                            raise ValueError(f"EXIF orientation {orientation!r} on page {page + 1}")
                        if image.format != 'TIFF':
                            break
                        page += 1
        except SensorCleanupCancelled:
            raise
        except Exception as exc:
            raise ValueError(f"Cannot use a sensor defect mask with source {path}: "
                             f"orientation is non-neutral or cannot be inspected ({exc}). {guidance}") from exc
    _check_cancel(cancel_callback)


def _mask_decode_bytes(path, encoded=None):
    try:
        encoded_bytes = os.path.getsize(path) if encoded is None else len(encoded)
        with Image.open(path if encoded is None else BytesIO(encoded)) as header:
            width, height = header.size
        if width <= 0 or height <= 0:
            raise ValueError("Invalid mask dimensions")
    except (OSError, ValueError, SyntaxError) as exc:
        raise ValueError(f"Cannot inspect sensor defect mask: {path}") from exc
    return encoded_bytes + width * height * 16


def _denoise_band_rows(height: int, width: int) -> int:
    return max(16, min(height, 256, 262_144 // max(1, width)))


def _cleanup_temporary_bytes(image, sensor_denoise):
    height, width = image.shape[:2]
    temporary = min(height, 256) * min(width, 256) * 20
    if sensor_denoise:
        temporary = max(temporary, min(height, _denoise_band_rows(height, width) + 2) * width * 41)
    return temporary


def require_sensor_cleanup_stack(images, defect_mask_path=None, sensor_denoise=False, *, disk_backed=False):
    """Admit cleaned copies, mask decode and peak per-image buffers."""
    if not defect_mask_path and not sensor_denoise:
        return
    from core.resource_policy import require_memory
    copies = (2 * max((image.nbytes for image in images), default=0) if disk_backed
              else sum(image.nbytes for image in images))
    temporary = max((_cleanup_temporary_bytes(image, sensor_denoise) for image in images), default=0)
    mask_bytes = (_mask_decode_bytes(defect_mask_path)
                  if defect_mask_path and not isinstance(defect_mask_path, SensorDefectMask) else 0)
    require_memory(copies + temporary + mask_bytes)


@dataclass(frozen=True, eq=False)
class SensorDefectMask:
    """Validated sensor mask and its inspection metadata."""

    width: int
    height: int
    coverage: float
    _pixels: np.ndarray = field(repr=False)


@dataclass(frozen=True, eq=False)
class DefectRepairReport:
    """Exact repaired sites in the input grid, before alignment or ROI cropping."""

    width: int
    height: int
    count: int
    site_indices: bytes = field(default=b'', repr=False)
    packed_mask: np.ndarray | None = field(default=None, repr=False)


def load_sensor_defect_mask(path, cancel_callback=None, *, encoded=None):
    """Decode and validate a binary mask once for reuse across a stack."""
    _check_cancel(cancel_callback)
    from core.resource_policy import require_memory
    require_memory(_mask_decode_bytes(path, encoded))
    _check_cancel(cancel_callback)
    if encoded is None:
        try:
            encoded = np.fromfile(path, dtype=np.uint8)
        except (OSError, ValueError) as exc:
            raise ValueError(f"Cannot read sensor defect mask: {path}") from exc
    else:
        encoded = np.frombuffer(encoded, dtype=np.uint8)
    _check_cancel(cancel_callback)
    mask = cv2.imdecode(encoded, cv2.IMREAD_UNCHANGED) if encoded.size else None
    del encoded
    if mask is None:
        raise ValueError(f"Cannot decode sensor defect mask: {path}")
    if mask.ndim != 2 or mask.dtype not in (np.uint8, np.uint16):
        raise ValueError("Sensor defect mask must be a single-channel 8-bit or 16-bit image")
    height, width = mask.shape
    if not height or not width:
        raise ValueError("Sensor defect mask is empty")
    maximum = np.iinfo(mask.dtype).max
    count, has_one, has_max = 0, False, False
    for y in range(0, height, 256):
        for x in range(0, width, 256):
            _check_cancel(cancel_callback)
            tile = mask[y:y + 256, x:x + 256]
            if np.any((tile != 0) & (tile != 1) & (tile != maximum)):
                raise ValueError("Sensor defect mask must contain only binary values")
            has_one |= bool(np.any(tile == 1))
            has_max |= bool(np.any(tile == maximum))
            count += int(np.count_nonzero(tile))
    if has_one and has_max:
        raise ValueError("Sensor defect mask must use one nonzero binary value")
    coverage = count / (height * width)
    if coverage > 0.10:
        raise ValueError("Sensor defect mask covers more than 10% of the image")
    mask.flags.writeable = False
    return SensorDefectMask(width, height, coverage, mask)


def _sensor_channels(image):
    if image.dtype not in (np.uint8, np.uint16):
        raise ValueError("Sensor cleanup requires an 8-bit or 16-bit unsigned image")
    if (image.ndim not in (2, 3) or not image.shape[0] or not image.shape[1]
            or (image.ndim == 3 and image.shape[2] not in (1, 2, 3, 4))):
        raise ValueError("Sensor cleanup requires a nonempty grayscale, color, or alpha image")
    return 1 if (image.shape[2] if image.ndim == 3 else 1) in (1, 2) else 3


def _tile_bounds(start, stop, halo, limit, use_median7):
    if use_median7:
        span = 2 * halo + 1
        return min(max(0, start - halo), limit - span), max(min(limit, stop + halo), span)
    return max(0, start - halo), min(limit, stop + halo)


def _median7_tile(src, rows, cols):
    med7 = cv2.medianBlur(src, 7).reshape(src.shape)
    max_r, max_c = src.shape[0] - 4, src.shape[1] - 4
    if rows.start >= 3 and rows.stop - 1 <= max_r:
        if cols.start >= 3 and cols.stop - 1 <= max_c:
            return med7[rows, cols]
        if cols.start == 0 and cols.stop == src.shape[1] and src.shape[1] > 6:
            out = med7[rows]
            out[:, :3], out[:, -3:] = out[:, 3:4], out[:, -4:-3]
            return out
    return med7[np.ix_(np.clip(np.arange(rows.start, rows.stop), 3, max_r),
                       np.clip(np.arange(cols.start, cols.stop), 3, max_c))]


def _neighbor_sites(rows, cols, height, width):
    for dy, dx in _NEIGHBOR_OFFSETS:
        y, x = rows + dy, cols + dx
        valid = (y >= 0) & (y < height) & (x >= 0) & (x < width)
        np.clip(y, 0, height - 1, out=y)
        np.clip(x, 0, width - 1, out=x)
        yield y, x, valid


def _nbr3_extrema(rows, cols, image, height, width, channels, ceiling):
    center = image[rows, cols, :channels]
    max_nbr, min_nbr = np.zeros_like(center), np.full_like(center, ceiling)
    for y, x, valid in _neighbor_sites(rows, cols, height, width):
        pixels = image[y, x, :channels]
        np.maximum(max_nbr, pixels, out=max_nbr, where=valid[:, None])
        np.minimum(min_nbr, pixels, out=min_nbr, where=valid[:, None])
    return center, max_nbr, min_nbr


def _nbr3_hot_cold(center, max_nbr, min_nbr, is_uint16, *, high_byte_diff=True):
    if is_uint16:
        hot = np.subtract(center, max_nbr, dtype=np.int32) >= 32 * 257
        cold = np.subtract(min_nbr, center, dtype=np.int32) >= 32 * 257
        if high_byte_diff:
            c_u8 = np.right_shift(center, 8).astype(np.int16)
            hot |= (c_u8 - np.right_shift(max_nbr, 8)) >= 32
            cold |= (np.right_shift(min_nbr, 8).astype(np.int16) - c_u8) >= 32
        return hot, cold
    c16 = center.astype(np.int16)
    return (c16 - max_nbr) >= 32, (min_nbr.astype(np.int16) - center) >= 32


def _dilate_erode_diff(src, rows, threshold):
    above = cv2.dilate(src, _NEIGHBORS).reshape(src.shape)
    below = cv2.erode(src, _NEIGHBORS).reshape(src.shape)
    cv2.subtract(src, above, dst=above)
    cv2.subtract(below, src, dst=below)
    return above[rows] >= threshold, below[rows] >= threshold


def _outlier_bits(hot, cold, channels, color_channels):
    flags = np.zeros(hot.shape[:-1], dtype=np.uint8)
    for channel in range(channels):
        flags |= np.left_shift(hot[..., channel], 2 * channel, dtype=np.uint8)
        flags |= np.left_shift(cold[..., channel], 2 * channel + 1, dtype=np.uint8)
    if channels == 1 and color_channels == 3:
        flags *= 0b010101
    return flags


def _tile_outlier_flags(tile, rows, cols, channels, color_channels, *, is_uint16, use_median7):
    from core._native import load_native
    scan = getattr(load_native(), 'sensor_scan_seed_votes_cpp', None)
    if scan is not None:
        src = tile if tile.flags.c_contiguous else np.ascontiguousarray(tile)
        return scan(src, rows.start, rows.stop, cols.start, cols.stop, channels,
                    color_channels, use_median7, _native_threads())
    src = np.ascontiguousarray(tile[..., :channels])
    if use_median7:
        if is_uint16 and sys.byteorder == 'little' and src.flags.c_contiguous:
            src_med = np.ascontiguousarray(src.view(np.uint8).reshape(*src.shape, 2)[..., 1])
        else:
            src_med = np.right_shift(src, 8).astype(np.uint8) if is_uint16 else src
        diff = src_med[rows, cols].astype(np.int16) - _median7_tile(src_med, rows, cols).astype(np.int16)
        hot, cold = diff >= 32, diff <= -32
        if is_uint16:
            h_nbr, c_nbr = _dilate_erode_diff(src, rows, 32 * 257)
            hot |= h_nbr[:, cols]
            cold |= c_nbr[:, cols]
        return _outlier_bits(hot, cold, channels, color_channels)
    hot, cold = _dilate_erode_diff(src, rows, 32 * 257 if is_uint16 else 32)
    return _outlier_bits(hot[:, cols], cold[:, cols], channels, color_channels)


def _eval_sites_flags(sites, image, channels, color_channels, use_median7, should_cancel,
                      *, high_byte_diff=False):
    if not sites.size:
        return np.empty(0, dtype=np.uint8)
    from core._native import load_native
    evaluate = getattr(load_native(), 'sensor_eval_sites_flags_cpp', None)
    if evaluate is not None:
        _check_cancel(should_cancel)
        src = image if image.flags.c_contiguous else np.ascontiguousarray(image)
        return evaluate(src, np.ascontiguousarray(sites, dtype=np.intp), channels,
                        color_channels, use_median7, high_byte_diff, _native_threads())
    height, width = image.shape[:2]
    is_uint16 = image.dtype == np.uint16
    ceiling = 65535 if is_uint16 else 255
    flags = np.empty(sites.size, dtype=np.uint8)
    for start in range(0, sites.size, _DEFECT_BATCH):
        _check_cancel(should_cancel)
        band = slice(start, start + _DEFECT_BATCH)
        rows, cols = np.divmod(sites[band], width)
        center = image[rows, cols, :channels]
        if use_median7:
            c_rows, c_cols = np.clip(rows, 3, height - 4), np.clip(cols, 3, width - 4)
            offsets = np.asarray(_MEDIAN7_OFFSETS, dtype=np.intp)
            patches = image[c_rows[:, None] + offsets[:, 0], c_cols[:, None] + offsets[:, 1], :channels]
            p_src = np.right_shift(patches, 8).astype(np.uint8) if is_uint16 else patches
            med7 = np.partition(p_src, 24, axis=1)[:, 24].astype(np.int16)
            diff = (np.right_shift(center, 8) if is_uint16 else center).astype(np.int16) - med7
            hot, cold = diff >= 32, diff <= -32
            if is_uint16:
                _, max_nbr, min_nbr = _nbr3_extrema(rows, cols, image, height, width, channels, ceiling)
                h_nbr, c_nbr = _nbr3_hot_cold(center, max_nbr, min_nbr, True, high_byte_diff=False)
                hot |= h_nbr
                cold |= c_nbr
        else:
            _, max_nbr, min_nbr = _nbr3_extrema(rows, cols, image, height, width, channels, ceiling)
            hot, cold = _nbr3_hot_cold(center, max_nbr, min_nbr, is_uint16, high_byte_diff=high_byte_diff)
        flags[band] = _outlier_bits(hot, cold, channels, color_channels)
    return flags


_GPU_SCAN_UNAVAILABLE = object()


def _gpu_scan_candidates(image, channels, color_channels, use_median7, should_cancel, limit=None):
    """GPU seed scan, ``None`` for an over-limit scan, or the unavailable sentinel."""
    from core._native import load_native
    if load_native() is None:
        return _GPU_SCAN_UNAVAILABLE
    try:
        from core import _sensor_cleanup_gpu
        if not _sensor_cleanup_gpu.gpu_available():
            return _GPU_SCAN_UNAVAILABLE
        _check_cancel(should_cancel)
        return _sensor_cleanup_gpu.scan_seed_candidates(
            image, channels, color_channels, use_median7,
            _SPARSE_DEFECT_LIMIT if limit is None else limit)
    except Exception:
        _LOG.debug('GPU seed scan unavailable; using the CPU path', exc_info=True)
        return _GPU_SCAN_UNAVAILABLE


def _scan_seed_candidates(image, height, width, channels, color_channels, use_median7,
                          should_cancel, limit=None):
    limit = _SPARSE_DEFECT_LIMIT if limit is None else limit
    scanned = _gpu_scan_candidates(image, channels, color_channels, use_median7, should_cancel, limit)
    if scanned is not _GPU_SCAN_UNAVAILABLE:
        return scanned
    is_uint16, halo = image.dtype == np.uint16, 3 if use_median7 else 1
    band_sites, band_flags, total_found, cols = [], [], 0, slice(0, width)
    for y in range(0, height, _DEFECT_TILE):
        _check_cancel(should_cancel)
        bottom = min(y + _DEFECT_TILE, height)
        top, b_pad = _tile_bounds(y, bottom, halo, height, use_median7)
        flags = _tile_outlier_flags(
            image[top:b_pad, 0:width], slice(y - top, bottom - top), cols,
            channels, color_channels, is_uint16=is_uint16, use_median7=use_median7)
        dy, dx = np.nonzero(flags)
        if dy.size:
            total_found += int(dy.size)
            if total_found > limit:
                return None
            band_sites.append((y + dy.astype(np.intp)) * width + dx.astype(np.intp))
            band_flags.append(flags[dy, dx])
    if not band_sites:
        return np.empty(0, dtype=np.intp), np.empty(0, dtype=np.uint8)
    all_sites, all_flags = np.concatenate(band_sites), np.concatenate(band_flags)
    order = np.argsort(all_sites)
    return all_sites[order], all_flags[order]


def _defect_sample_workers(samples, max_count, held=0, each=0):
    """Photos to read at once where ``held`` bytes stay in use and a worker needs ``each`` besides its photo."""
    if max_count <= 1:
        return 1
    from core import resource_policy
    from core.source_frames import PreparedFrame, RetainedFrame, frame_resolution_bytes
    lazy = [f for f in samples if not isinstance(f, (np.ndarray, PreparedFrame, RetainedFrame))]
    cores = os.cpu_count() or 1
    cpu_cap = min(max_count, max(min(4, cores), cores // 2))
    if not lazy and not each:
        return cpu_cap
    snap = resource_policy.probe_memory()
    if not snap.ram_known:
        return min(2, cpu_cap)
    per_frame = max((frame_resolution_bytes(f) for f in lazy), default=0) + each
    return cpu_cap if per_frame <= 0 else min(cpu_cap, max(1, int((resource_policy.ram_ceiling(snap) - held) // per_frame)))


def _map_sample_indices(indices, samples, fn, should_cancel, prefix, workers=None):
    from core.frame_storage import capture_scratch, run_with_scratch
    workers = workers or _defect_sample_workers([samples[i] for i in indices], len(indices))
    if workers <= 1:
        for i in indices:
            yield fn(i)
        return
    scratch = capture_scratch()
    with ThreadPoolExecutor(max_workers=workers, thread_name_prefix=prefix) as pool:
        futures = [pool.submit(run_with_scratch, scratch, fn, i) for i in indices]
        try:
            for fut in futures:
                _check_cancel(should_cancel)
                yield fut.result()
        finally:
            for fut in futures:
                fut.cancel()


def _add_bit_votes(votes, row_selector, flags):
    for bit in range(6):
        has_bit = (flags & (1 << bit)) != 0
        if np.any(has_bit):
            votes[has_bit if row_selector is None else row_selector[has_bit], bit] += 1


def _accumulate_seed_votes(samples, seed_frames, height, width, color_channels,
                           use_median7, should_cancel, *, return_nbr3=False, site_limit=None,
                           collect_votes=True, preopened=None):
    site_limit = _SPARSE_DEFECT_LIMIT if site_limit is None else site_limit
    def _scan_image(image, channels):
        scanned = _scan_seed_candidates(
            image, height, width, channels, color_channels, use_median7, should_cancel,
            site_limit)
        if scanned is None:
            return None
        s_idx, s_flags = scanned
        s_nbr3 = (_eval_sites_flags(s_idx, image, channels, color_channels, False,
                                    should_cancel, high_byte_diff=True)
                  if return_nbr3 else None)
        return s_idx, s_flags, s_nbr3

    def _scan_one(index):
        _check_cancel(should_cancel)
        frame = samples[index]
        channels = _sensor_channels(frame)
        if preopened is not None and index < len(preopened):
            return _scan_image(preopened[index], channels)
        with _open_frame_3d(frame, should_cancel) as image:
            return _scan_image(image, channels)

    seed_records, seed_nbr3, site_blocks = [], [], []
    # Few seed frames: each scan already saturates the native thread pool, so a
    # Python worker pool only adds startup cost.
    results = ((_scan_one(index) for index in range(seed_frames)) if seed_frames <= 4
               else _map_sample_indices(range(seed_frames), samples, _scan_one,
                                        should_cancel, 'openfocus-defect-seed'))
    for res in results:
        if res is None:
            return None
        s_idx, s_flags, s_nbr3 = res
        if collect_votes:
            seed_records.append((s_idx, s_flags))
        seed_nbr3.append((s_idx, s_nbr3))
        site_blocks.append(s_idx)
    if not site_blocks:
        empty = (np.empty(0, dtype=np.intp), np.empty((0, 6), dtype=np.uint8))
        return (*empty, []) if return_nbr3 else empty
    # Deduplicate once at the end: the union is what bounds the sparse path,
    # and sort plus an adjacent-difference mask beats set/sorted or unique.
    all_sites = np.concatenate(site_blocks).astype(np.intp, copy=False)
    all_sites.sort()
    if all_sites.size > 1:
        keep = np.empty(all_sites.size, dtype=bool)
        keep[0] = True
        np.not_equal(all_sites[1:], all_sites[:-1], out=keep[1:])
        sites = all_sites[keep]
    else:
        sites = all_sites
    if sites.size > site_limit:
        return None
    if not collect_votes:
        return (sites, None, seed_nbr3) if return_nbr3 else (sites, None)
    votes = np.zeros((sites.size, 6), dtype=np.uint8)
    for s_idx, s_flags in seed_records:
        if s_idx.size:
            _add_bit_votes(votes, np.searchsorted(sites, s_idx), s_flags)
    return (sites, votes, seed_nbr3) if return_nbr3 else (sites, votes)


def _tally_polarity_votes(votes, rows_sel, hot_bits, cold_bits, s_flags):
    for ch in range(3):
        votes[rows_sel, 2 * ch] += (((hot_bits >> ch) & 1) != 0) & (((s_flags >> (2 * ch)) & 1) != 0)
        votes[rows_sel, 2 * ch + 1] += (((cold_bits >> ch) & 1) != 0) & (((s_flags >> (2 * ch + 1)) & 1) != 0)


def _verify_isolated_singles(rows, cols, hot_bits, cold_bits, samples, height, width,
                             min_votes, should_cancel, *, pre_seed_nbr3=None,
                             pre_rest_nbr3=None, pre_sites=None, seed_frames=0):
    count = rows.size
    if not count:
        return np.empty(0, dtype=bool)
    votes = np.zeros((count, 6), dtype=np.uint8)
    single_sites = rows * width + cols
    has_pre = pre_seed_nbr3 is not None and pre_rest_nbr3 is not None and pre_sites is not None
    if has_pre:
        rest_pos = np.searchsorted(pre_sites, single_sites)
        for flags in pre_rest_nbr3:
            _tally_polarity_votes(votes, slice(None), hot_bits, cold_bits, flags[rest_pos])
        missing_seed_mask = np.zeros((seed_frames, count), dtype=bool)
        for f_idx, (s_idx, s_nbr3) in enumerate(pre_seed_nbr3):
            if s_idx.size:
                pos = np.minimum(np.searchsorted(s_idx, single_sites), s_idx.size - 1)
                found = s_idx[pos] == single_sites
                missing_seed_mask[f_idx] = ~found
                if np.any(found):
                    _tally_polarity_votes(votes, found, hot_bits[found], cold_bits[found], s_nbr3[pos[found]])
            else:
                missing_seed_mask[f_idx] = True
        best_so_far = votes.max(axis=1)
        uncertain = (best_so_far < min_votes) & ((best_so_far + missing_seed_mask.sum(axis=0)) >= min_votes)
        frames_to_resolve = [f for f in range(seed_frames) if np.any(uncertain & missing_seed_mask[f])]
        if not frames_to_resolve:
            return best_so_far >= min_votes
        active = np.flatnonzero(uncertain).astype(np.int32)
    else:
        frames_to_resolve, active = list(range(len(samples))), np.arange(count, dtype=np.int32)

    for step_idx, frame_idx in enumerate(frames_to_resolve):
        _check_cancel(should_cancel)
        if not active.size:
            break
        need = active[missing_seed_mask[frame_idx, active]] if has_pre else active
        if need.size:
            frame = samples[frame_idx]
            channels = _sensor_channels(frame)
            with _open_frame_3d(frame, should_cancel) as image:
                s_flags = _eval_sites_flags(single_sites[need], image, channels, 3, False,
                                            should_cancel, high_byte_diff=True)
                _tally_polarity_votes(votes, need, hot_bits[need], cold_bits[need], s_flags)
        remaining_after = (len(frames_to_resolve) - 1) - step_idx
        reachable = (votes[active].max(axis=1) + remaining_after) >= min_votes
        if not np.all(reachable):
            active = active[reachable]
    return votes.max(axis=1) >= min_votes


def _verify_isolated_components_chunk(comps, samples, height, width, min_votes, should_cancel,
                                      *, pre_rest_patches=None, seed_frames=0):
    if not comps:
        return []
    prepared = []
    for y, x, bh, bw, sub_c, hot_mask, cold_mask, payload in comps:
        y0, y1, x0, x1 = max(0, y - 1), min(height, y + bh + 1), max(0, x - 1), min(width, x + bw + 1)
        sub_pad = np.zeros((y1 - y0, x1 - x0), dtype=np.uint8)
        sub_pad[y - y0 : y + bh - y0, x - x0 : x + bw - x0] = sub_c
        comp_mask = sub_pad != 0
        ring = (cv2.dilate(sub_pad, _RING_KERNEL) > 0) & (~comp_mask)
        active_modes = [(ch, True) for ch in range(3) if hot_mask[ch]] + [
            (ch, False) for ch in range(3) if cold_mask[ch]]
        if np.any(ring) and active_modes:
            prepared.append((y0, y1, x0, x1, comp_mask, ring, active_modes, payload))
    if not prepared:
        return []
    vote_table = [[0] * len(entry[6]) for entry in prepared]
    active_ids, sample_count = list(range(len(prepared))), len(samples)

    def _vote_patch(idx, patch, channels, is_uint16):
        _, _, _, _, comp_mask, ring, active_modes, _ = prepared[idx]
        counts = vote_table[idx]
        for mode_i, (ch, is_hot) in enumerate(active_modes):
            plane = patch[..., 0 if channels == 1 else ch]
            a_val = int(plane[comp_mask].max() if is_hot else plane[ring].min())
            b_val = int(plane[ring].max() if is_hot else plane[comp_mask].min())
            if ((a_val - b_val >= 32 * 257 or ((a_val >> 8) - (b_val >> 8) >= 32))
                    if is_uint16 else (a_val - b_val >= 32)):
                counts[mode_i] += 1
        return max(counts)

    frame_indices = list(range(sample_count))
    if pre_rest_patches is not None and len(pre_rest_patches) == sample_count - seed_frames:
        frame_indices = list(range(seed_frames))
        for rest_i, (p_dict, p_channels, p_u16) in enumerate(pre_rest_patches):
            remaining_after = (sample_count - 1) - rest_i
            next_active: Optional[list[int]] = []
            for idx in active_ids:
                y0, y1, x0, x1 = prepared[idx][:4]
                if (patch := p_dict.get((y0, y1, x0, x1))) is None:
                    for (sy0, sy1, sx0, sx1), spatch in p_dict.items():
                        if sy0 <= y0 and y1 <= sy1 and sx0 <= x0 and x1 <= sx1:
                            patch = spatch[y0 - sy0 : y1 - sy0, x0 - sx0 : x1 - sx0]
                            break
                if patch is None:
                    next_active = None
                    break
                if _vote_patch(idx, patch, p_channels, p_u16) + remaining_after >= min_votes:
                    next_active.append(idx)
            if next_active is None:
                vote_table = [[0] * len(entry[6]) for entry in prepared]
                active_ids, frame_indices = list(range(len(prepared))), list(range(sample_count))
                break
            active_ids = next_active
            if not active_ids:
                break
        else:
            active_ids = [idx for idx in active_ids if max(vote_table[idx]) < min_votes]

    for step_idx, frame_idx in enumerate(frame_indices):
        _check_cancel(should_cancel)
        if not active_ids:
            break
        frame = samples[frame_idx]
        remaining_after = (len(frame_indices) - 1) - step_idx
        channels, is_uint16 = _sensor_channels(frame), frame.dtype == np.uint16
        with _open_frame_3d(frame, should_cancel) as image:
            active_ids = [
                idx for idx in active_ids
                if _vote_patch(idx, image[prepared[idx][0]:prepared[idx][1],
                                          prepared[idx][2]:prepared[idx][3]],
                               channels, is_uint16) + remaining_after >= min_votes
            ]
    return [prepared[idx][7] for idx, counts in enumerate(vote_table) if max(counts) >= min_votes]


def _iter_site_components(sites, height, width, should_cancel=None):
    from core._native import load_native
    split = getattr(load_native(), 'sensor_filter_components_cpp', None)
    if split is not None:
        _check_cancel(should_cancel)
        offsets, indices, min_r, max_r, min_c, max_c = split(
            np.ascontiguousarray(sites, dtype=np.intp), height, width)
        for index in range(int(min_r.size)):
            yield (indices[offsets[index]:offsets[index + 1]].tolist(), int(min_r[index]),
                   int(max_r[index]), int(min_c[index]), int(max_c[index]))
        return
    site_to_pos = {int(s): idx for idx, s in enumerate(sites)}
    visited = bytearray(sites.size)
    for start_idx in range(sites.size):
        if should_cancel is not None and start_idx % 256 == 0:
            _check_cancel(should_cancel)
        if visited[start_idx]:
            continue
        visited[start_idx] = 1
        stack, comp = [start_idx], []
        min_r, max_r, min_c, max_c = height, -1, width, -1
        while stack:
            cur = stack.pop()
            comp.append(cur)
            r, c = divmod(int(sites[cur]), width)
            min_r, max_r, min_c, max_c = min(min_r, r), max(max_r, r), min(min_c, c), max(max_c, c)
            for dy, dx in _NEIGHBOR_OFFSETS:
                ny, nx = r + dy, c + dx
                if 0 <= ny < height and 0 <= nx < width:
                    nbr = site_to_pos.get(ny * width + nx)
                    if nbr is not None and not visited[nbr]:
                        visited[nbr] = 1
                        stack.append(nbr)
        if (max_c - min_c + 1 <= _MAX_DEFECT_CLUSTER_SPAN and max_r - min_r + 1 <= _MAX_DEFECT_CLUSTER_SPAN
                and len(comp) <= _MAX_DEFECT_CLUSTER_AREA):
            yield comp, min_r, max_r, min_c, max_c


def _filter_sparse_components(sites, votes, samples, height, width, min_votes, should_cancel,
                              *, pre_seed_nbr3=None, pre_rest_nbr3=None, pre_sites=None,
                              pre_rest_patches=None, seed_frames=0):
    ch_hot, ch_cold = votes[:, 0::2] >= min_votes, votes[:, 1::2] >= min_votes
    active = ch_hot.any(axis=1) | ch_cold.any(axis=1)
    if not np.any(active):
        return None
    sites, ch_hot, ch_cold = sites[active], ch_hot[active], ch_cold[active]
    max_total, raw_limit, raw_total = max(1, (height * width) // 10), max(1, (height * width) // 2), 0
    single_rows, single_cols, single_hot, single_cold, single_sites, cluster_comps = [], [], [], [], [], []
    for comp, min_r, max_r, min_c, max_c in _iter_site_components(sites, height, width, should_cancel):
        comp_idx = np.array(comp, dtype=np.intp)
        hot_vec, cold_vec = np.any(ch_hot[comp_idx], axis=0), np.any(ch_cold[comp_idx], axis=0)
        if np.any(hot_vec & cold_vec):
            continue
        raw_total += len(comp)
        if raw_total > raw_limit:
            return None
        comp_sites = sites[comp_idx]
        if len(comp) == 1:
            single_rows.append(min_r)
            single_cols.append(min_c)
            single_hot.append(int(hot_vec[0]) | (int(hot_vec[1]) << 1) | (int(hot_vec[2]) << 2))
            single_cold.append(int(cold_vec[0]) | (int(cold_vec[1]) << 1) | (int(cold_vec[2]) << 2))
            single_sites.append(int(comp_sites[0]))
        else:
            bh, bw = max_r - min_r + 1, max_c - min_c + 1
            sub_c = np.zeros((bh, bw), dtype=bool)
            sub_c[(comp_sites // width) - min_r, (comp_sites % width) - min_c] = True
            cluster_comps.append((min_r, min_c, bh, bw, sub_c,
                                  tuple(bool(v) for v in hot_vec), tuple(bool(v) for v in cold_vec), comp_sites))
    isolated = []
    if single_sites:
        passed = _verify_isolated_singles(
            np.asarray(single_rows, dtype=np.intp), np.asarray(single_cols, dtype=np.intp),
            np.asarray(single_hot, dtype=np.uint8), np.asarray(single_cold, dtype=np.uint8),
            samples, height, width, min_votes, should_cancel,
            pre_seed_nbr3=pre_seed_nbr3, pre_rest_nbr3=pre_rest_nbr3,
            pre_sites=pre_sites, seed_frames=seed_frames)
        isolated = [site for site, keep in zip(single_sites, passed) if keep]
    verified_clusters = []
    for start in range(0, len(cluster_comps), _VERIFY_CHUNK):
        verified_clusters.extend(_verify_isolated_components_chunk(
            cluster_comps[start : start + _VERIFY_CHUNK], samples, height, width, min_votes,
            should_cancel, pre_rest_patches=pre_rest_patches, seed_frames=seed_frames))
    if not isolated and not verified_clusters:
        return None
    if len(isolated) + sum(int(arr.size) for arr in verified_clusters) > max_total:
        return None
    iso_arr = np.array(sorted(isolated), dtype=np.intp)
    clu_arr = np.array(sorted(int(s) for cs in verified_clusters for s in cs), dtype=np.intp)
    all_arr = (np.sort(np.concatenate([iso_arr, clu_arr])) if (iso_arr.size and clu_arr.size)
               else (clu_arr if clu_arr.size else iso_arr))
    return all_arr, iso_arr, clu_arr


def _filter_dense_components(ch_hot, ch_cold, samples, height, width, min_votes, should_cancel):
    from core.resource_policy import require_memory
    raw_u8 = np.bitwise_or(ch_hot, ch_cold)
    raw_count = int(np.count_nonzero(raw_u8))
    if not raw_count:
        return None
    pixels = height * width
    max_labels = min(raw_count, ((height + 1) // 2) * ((width + 1) // 2)) + 1
    require_memory(pixels * 12 + max_labels * 80)
    num_labels, labels = cv2.connectedComponents(raw_u8, connectivity=8, ltype=cv2.CV_32S)
    del raw_u8
    if num_labels <= 1:
        return None
    area = np.zeros(num_labels, dtype=np.int32)
    min_y, max_y = np.full(num_labels, height, dtype=np.int32), np.full(num_labels, -1, dtype=np.int32)
    min_x, max_x = np.full(num_labels, width, dtype=np.int32), np.full(num_labels, -1, dtype=np.int32)
    lbl_hot, lbl_cold = np.zeros(num_labels, dtype=np.uint8), np.zeros(num_labels, dtype=np.uint8)
    for y in range(0, height, _DEFECT_TILE):
        _check_cancel(should_cancel)
        bottom = min(y + _DEFECT_TILE, height)
        band_lbl = labels[y:bottom, 0:width]
        ty, tx = np.nonzero(band_lbl)
        if not ty.size:
            continue
        tl = band_lbl[ty, tx]
        y_abs, x_abs = (y + ty).astype(np.int32, copy=False), tx.astype(np.int32, copy=False)
        np.add.at(area, tl, 1)
        np.minimum.at(min_y, tl, y_abs)
        np.maximum.at(max_y, tl, y_abs)
        np.minimum.at(min_x, tl, x_abs)
        np.maximum.at(max_x, tl, x_abs)
        np.bitwise_or.at(lbl_hot, tl, ch_hot[y:bottom, 0:width][ty, tx])
        np.bitwise_or.at(lbl_cold, tl, ch_cold[y:bottom, 0:width][ty, tx])
    valid_lbl = np.zeros(num_labels, dtype=bool)
    valid_lbl[1:] = (
        ((max_x[1:] - min_x[1:] + 1) <= _MAX_DEFECT_CLUSTER_SPAN)
        & ((max_y[1:] - min_y[1:] + 1) <= _MAX_DEFECT_CLUSTER_SPAN)
        & (area[1:] <= _MAX_DEFECT_CLUSTER_AREA)
        & ((lbl_hot[1:] & lbl_cold[1:]) == 0) & ((lbl_hot[1:] | lbl_cold[1:]) != 0)
    )
    if not np.any(valid_lbl) or int(area[valid_lbl].sum()) > max(1, pixels // 2):
        return None
    is_single = valid_lbl & (area == 1)
    iso_lbls, clu_lbls = np.flatnonzero(is_single), np.flatnonzero(valid_lbl & ~is_single)
    if not clu_lbls.size:
        del max_y, max_x
    kept_lbl = np.zeros(num_labels, dtype=bool)
    if iso_lbls.size:
        iso_pass = _verify_isolated_singles(
            min_y[iso_lbls].astype(np.intp), min_x[iso_lbls].astype(np.intp),
            lbl_hot[iso_lbls], lbl_cold[iso_lbls], samples, height, width, min_votes, should_cancel)
        kept_lbl[iso_lbls[iso_pass]] = True
    for start in range(0, clu_lbls.size, _VERIFY_CHUNK):
        _check_cancel(should_cancel)
        comps = []
        for lbl_i in clu_lbls[start : start + _VERIFY_CHUNK].tolist():
            x, y = int(min_x[lbl_i]), int(min_y[lbl_i])
            bw, bh = int(max_x[lbl_i]) - x + 1, int(max_y[lbl_i]) - y + 1
            h_or, c_or = int(lbl_hot[lbl_i]), int(lbl_cold[lbl_i])
            comps.append((y, x, bh, bw, labels[y : y + bh, x : x + bw] == lbl_i,
                          tuple(bool(h_or & (1 << b)) for b in range(3)),
                          tuple(bool(c_or & (1 << b)) for b in range(3)), lbl_i))
        if (survived := _verify_isolated_components_chunk(
                comps, samples, height, width, min_votes, should_cancel)):
            kept_lbl[survived] = True
    if not np.any(kept_lbl):
        return None
    kept_total = int(area[kept_lbl].sum())
    if kept_total > max(1, pixels // 10):
        return None
    clean_all = kept_lbl[labels].astype(np.uint8)
    clu_kept = kept_lbl & (area > 1)
    clean_clusters = clu_kept[labels].astype(np.uint8) if np.any(clu_kept) else None
    return clean_all, clean_clusters, kept_total


def _find_dense_defects(samples, height, width, color_channels, min_votes, use_median7, should_cancel):
    from core.resource_policy import require_memory
    pixels, halo, cols = height * width, (3 if use_median7 else 1), slice(0, width)
    all_agree = (min_votes == len(samples))
    if all_agree:
        candidates = np.empty((height, width), dtype=np.uint8)
    else:
        require_memory(pixels * 6)
        votes = np.zeros((height, width, 6), dtype=np.uint8)
    for index, frame in enumerate(samples):
        _check_cancel(should_cancel)
        channels, is_uint16 = _sensor_channels(frame), frame.dtype == np.uint16
        with _open_frame_3d(frame, should_cancel) as image:
            for y in range(0, height, _DEFECT_TILE):
                _check_cancel(should_cancel)
                bottom = min(y + _DEFECT_TILE, height)
                if all_agree and index > 0 and not candidates[y:bottom, 0:width].any():
                    continue
                top, b_pad = _tile_bounds(y, bottom, halo, height, use_median7)
                flags = _tile_outlier_flags(
                    image[top:b_pad, 0:width], slice(y - top, bottom - top), cols,
                    channels, color_channels, is_uint16=is_uint16, use_median7=use_median7)
                if all_agree:
                    if index == 0:
                        candidates[y:bottom, 0:width] = flags
                    else:
                        candidates[y:bottom, 0:width] &= flags
                else:
                    for bit in range(6):
                        votes[y:bottom, 0:width, bit] += (flags >> bit) & 1
        if all_agree and not np.any(candidates):
            return None
    if all_agree:
        planes = [((candidates & (1 << b)) != 0).astype(np.uint8) for b in range(6)]
        del candidates
    else:
        planes = [(votes[..., b] >= min_votes).astype(np.uint8) for b in range(6)]
        del votes
    ch_hot = planes[0] | (planes[2] << 1) | (planes[4] << 2)
    ch_cold = planes[1] | (planes[3] << 1) | (planes[5] << 2)
    del planes
    filtered = _filter_dense_components(ch_hot, ch_cold, samples, height, width, min_votes, should_cancel)
    if filtered is None:
        return None
    clean_all, clean_clusters, count = filtered
    clean_all.flags.writeable = False
    if clean_clusters is not None:
        clean_clusters.flags.writeable = False
    return SensorDefectMask(width, height, count / pixels, clean_all), clean_clusters, count


def _find_persistent_defects(frames, should_cancel):
    from core.resource_policy import ResourceLimitError, require_memory
    from core.source_frames import frame_resolution_bytes

    _check_cancel(should_cancel)
    if len(frames) < 2:
        return None
    height, width = frames[0].shape[:2]
    if height * width <= 1:
        return None
    if any(frame.shape[:2] != (height, width) for frame in frames):
        raise ValueError("Automatic defect repair requires frames with matching dimensions")
    sample_count = min(len(frames), _AUTO_DEFECT_SAMPLES)
    samples = [frames[i * (len(frames) - 1) // (sample_count - 1)] for i in range(sample_count)]
    color_channels = max(_sensor_channels(frame) for frame in samples)
    min_votes = sample_count if len(frames) <= 3 else int(math.ceil(0.75 * sample_count))
    seed_frames = (sample_count - min_votes) + 1
    use_median7 = min(height, width) >= 7
    halo = 3 if use_median7 else 1
    halo_pixels = min(height, _DEFECT_TILE + 2 * halo) * min(width, _DEFECT_TILE + 2 * halo)
    pixels = height * width
    decode_peaks = tuple(frame_resolution_bytes(frame) for frame in samples)
    decode_peak = max(decode_peaks)
    batch_bytes = 128 * min(pixels, _DEFECT_BATCH)
    native_ready = _native_verify_ready(samples)
    if native_ready:
        site_limit = _SPARSE_DEFECT_LIMIT * _NATIVE_SPARSE_DEFECT_FACTOR
        # The native verifier keeps flat per-site arrays (votes are uint32 there),
        # so its admission is wider per candidate than the pure-Python filter.
        sparse_bytes = 96 * min(pixels, site_limit) + batch_bytes
        retained_bytes = sum(frame.nbytes for frame, peak in zip(samples, decode_peaks) if peak)
        copy_bytes = sum(frame.nbytes for frame in samples
                         if not isinstance(frame, np.ndarray) or not frame.flags.c_contiguous)
        try:
            require_memory(pixels + max(40 * halo_pixels, sparse_bytes)
                           + decode_peak + retained_bytes + copy_bytes)
        except ResourceLimitError:
            native_ready = False
    if not native_ready:
        site_limit = _SPARSE_DEFECT_LIMIT
        sparse_bytes = 24 * min(pixels, site_limit) + batch_bytes
        require_memory(pixels + max(40 * halo_pixels, sparse_bytes) + decode_peak)
    if native_ready:
        with ExitStack() as held:
            preopened = [held.enter_context(_open_frame_3d(frame, should_cancel))
                         for frame in samples[:seed_frames]]
            seeded = _accumulate_seed_votes(
                samples, seed_frames, height, width, color_channels, use_median7,
                should_cancel, site_limit=site_limit, collect_votes=False,
                preopened=preopened)
            if seeded is None:
                held.close()
                return _find_dense_defects(
                    samples, height, width, color_channels, min_votes, use_median7, should_cancel)
            sites = seeded[0]
            if not sites.size:
                return None
            native = _verify_candidates_native(
                sites, samples, height, width, color_channels, use_median7, min_votes,
                should_cancel, preopened=preopened)
            if native is not _NATIVE_VERIFY_UNAVAILABLE:
                if native is None:
                    return None
                for arr in native:
                    arr.flags.writeable = False
                return native, native[0].size
            # A mixed-channel or mismatched stack fell back: rebuild the aggregate
            # votes for every frame and finish with the Python filter.
            votes = np.zeros((sites.size, 6), dtype=np.uint8)
            for index in range(sample_count):
                channels = _sensor_channels(samples[index])
                if index < len(preopened):
                    flags = _eval_sites_flags(
                        sites, preopened[index], channels, color_channels, use_median7,
                        should_cancel)
                else:
                    with _open_frame_3d(samples[index], should_cancel) as image:
                        flags = _eval_sites_flags(
                            sites, image, channels, color_channels, use_median7, should_cancel)
                _add_bit_votes(votes, None, flags)
            reachable = votes.max(axis=1) >= min_votes
            if not np.any(reachable):
                return None
            if not np.all(reachable):
                sites, votes = sites[reachable], votes[reachable]
            filtered = _filter_sparse_components(sites, votes, samples, height, width, min_votes, should_cancel)
            if filtered is None:
                return None
            for arr in filtered:
                arr.flags.writeable = False
            return filtered, filtered[0].size
    seeded = _accumulate_seed_votes(
        samples, seed_frames, height, width, color_channels, use_median7, should_cancel,
        return_nbr3=True, site_limit=site_limit, collect_votes=True)
    if seeded is None:
        return _find_dense_defects(
            samples, height, width, color_channels, min_votes, use_median7, should_cancel)
    sites, votes, seed_nbr3 = seeded
    if not sites.size:
        return None
    pre_sites = sites
    cluster_boxes = [
        (max(0, min_r - 1), min(height, max_r + 2), max(0, min_c - 1), min(width, max_c + 2))
        for comp, min_r, max_r, min_c, max_c in _iter_site_components(pre_sites, height, width)
        if len(comp) > 1
    ]

    def _eval_one_rest(index):
        _check_cancel(should_cancel)
        frame = samples[index]
        channels, is_u16 = _sensor_channels(frame), frame.dtype == np.uint16
        with _open_frame_3d(frame, should_cancel) as image:
            flags = _eval_sites_flags(pre_sites, image, channels, color_channels, use_median7, should_cancel)
            nbr3 = _eval_sites_flags(pre_sites, image, channels, color_channels, False,
                                     should_cancel, high_byte_diff=True)
            patches = {box: image[box[0]:box[1], box[2]:box[3]].copy() for box in cluster_boxes}
        return flags, nbr3, patches, channels, is_u16

    rest_nbr3, rest_patches = [], []
    if sample_count > seed_frames:
        for flags, nbr3, patches, channels, is_u16 in _map_sample_indices(
            range(seed_frames, sample_count), samples, _eval_one_rest, should_cancel, 'openfocus-defect-eval',
        ):
            _add_bit_votes(votes, None, flags)
            rest_nbr3.append(nbr3)
            rest_patches.append((patches, channels, is_u16))
        reachable = votes.max(axis=1) >= min_votes
        if not np.any(reachable):
            return None
        if not np.all(reachable):
            sites, votes = pre_sites[reachable], votes[reachable]
    _check_cancel(should_cancel)
    filtered = _filter_sparse_components(
        sites, votes, samples, height, width, min_votes, should_cancel,
        pre_seed_nbr3=seed_nbr3, pre_rest_nbr3=rest_nbr3, pre_sites=pre_sites,
        pre_rest_patches=rest_patches, seed_frames=seed_frames)
    if filtered is None:
        return None
    for arr in filtered:
        arr.flags.writeable = False
    return filtered, filtered[0].size


def _repair_isolated_coords(rows, cols, source, output, height, width, channels, ceiling, should_cancel):
    offsets = np.asarray(_NEIGHBOR_OFFSETS, dtype=np.intp)
    for start in range(0, rows.size, _DEFECT_BATCH):
        _check_cancel(should_cancel)
        br, bc = rows[start : start + _DEFECT_BATCH], cols[start : start + _DEFECT_BATCH]
        y, x = br[:, None] + offsets[:, 0], bc[:, None] + offsets[:, 1]
        valid = (y >= 0) & (y < height) & (x >= 0) & (x < width)
        np.clip(y, 0, height - 1, out=y)
        np.clip(x, 0, width - 1, out=x)
        neighbors = np.where(valid[:, :, None], source[y, x, :channels], ceiling)
        count = valid.sum(axis=1)
        neighbors.sort(axis=1)
        indices = np.arange(br.size, dtype=np.intp)
        lower = neighbors[indices, (count - 1) // 2].astype(np.float32)
        output[br, bc, :channels] = np.rint((lower + neighbors[indices, count // 2]) * 0.5)


def _repair_window_median_chunk(rows, cols, bad_mask, source, output, height, width, channels, dtype,
                                *, radius, empty_error):
    span = 2 * radius + 1
    offsets = np.arange(-radius, radius + 1)
    if radius == 1:
        y, x = rows[:, None] + offsets, cols[:, None] + offsets
        valid = ((y >= 0) & (y < height))[:, :, None] & ((x >= 0) & (x < width))[:, None, :]
        np.clip(y, 0, height - 1, out=y)
        np.clip(x, 0, width - 1, out=x)
        center_y = center_x = np.full(rows.size, radius, dtype=np.intp)
    else:
        ylen, xlen = min(height, span), min(width, span)
        y = np.clip(rows - radius, 0, height - ylen)[:, None] + np.arange(ylen)
        x = np.clip(cols - radius, 0, width - xlen)[:, None] + np.arange(xlen)
        valid = np.ones((rows.size, ylen, xlen), dtype=bool)
        center_y, center_x = rows - y[:, 0], cols - x[:, 0]
    good = valid.copy()
    if bad_mask is not None:
        good &= bad_mask[y[:, :, None], x[:, None, :]] == 0
    else:
        good[np.arange(rows.size), center_y, center_x] = False
    values = source[y[:, :, None], x[:, None, :], :channels]
    flat_good = good.reshape(rows.size, -1)
    counts = flat_good.sum(axis=1)
    if empty_error is not None and np.any(counts == 0):
        raise ValueError(empty_error)
    active = np.flatnonzero(counts)
    if not active.size:
        return
    selected = np.where(flat_good[:, :, None], values.reshape(rows.size, -1, channels),
                        np.iinfo(dtype).max)
    selected.sort(axis=1)
    lower = selected[active, (counts[active] - 1) // 2].astype(np.float64)
    upper = selected[active, counts[active] // 2].astype(np.float64)
    output[rows[active], cols[active], :channels] = np.rint((lower + upper) * 0.5).astype(dtype)


def _repair_window_median(rows, cols, bad_mask, source, output, height, width, channels, dtype,
                          *, radius=3, empty_error=None):
    rows, cols = np.asarray(rows, dtype=np.intp).ravel(), np.asarray(cols, dtype=np.intp).ravel()
    for start in range(0, rows.size, _DEFECT_BATCH):
        _repair_window_median_chunk(
            rows[start : start + _DEFECT_BATCH], cols[start : start + _DEFECT_BATCH], bad_mask,
            source, output, height, width, channels, dtype, radius=radius, empty_error=empty_error)


def _repair_persistent_sites(image, *, isolated_sites=None, cluster_sites=None,
                             cluster_bad_mask=None, isolated_mask=None, should_cancel=None):
    _check_cancel(should_cancel)
    height, width = image.shape[:2]
    channels, result, ceiling = _sensor_channels(image), image.copy(), np.iinfo(image.dtype).max
    source = image[..., None] if image.ndim == 2 else image
    output = result[..., None] if image.ndim == 2 else result
    from core._native import load_native
    repair = getattr(load_native(), 'sensor_repair_frame_cpp', None)
    if (repair is not None and source.flags.c_contiguous and output.flags.c_contiguous
            and output.flags.writeable):
        repair(
            source, output,
            None if isolated_sites is None else np.ascontiguousarray(isolated_sites, dtype=np.intp),
            None if cluster_sites is None else np.ascontiguousarray(cluster_sites, dtype=np.intp),
            cluster_bad_mask, 3, _native_threads(),
            None if isolated_mask is None else isolated_mask._pixels)
        _check_cancel(should_cancel)
        return result
    if isolated_sites is not None and isolated_sites.size:
        for start in range(0, isolated_sites.size, _DEFECT_BATCH):
            rows, cols = np.divmod(isolated_sites[start : start + _DEFECT_BATCH], width)
            _repair_isolated_coords(rows, cols, source, output, height, width, channels, ceiling, should_cancel)
    if cluster_sites is not None and cluster_sites.size:
        for start in range(0, cluster_sites.size, _DEFECT_BATCH):
            _check_cancel(should_cancel)
            rows, cols = np.divmod(cluster_sites[start : start + _DEFECT_BATCH], width)
            _repair_window_median(rows, cols, cluster_bad_mask, source, output, height, width,
                                  channels, image.dtype)
    if isolated_mask is not None:
        all_bad = isolated_mask._pixels
        for y in range(0, height, _DEFECT_TILE):
            for x in range(0, width, _DEFECT_TILE):
                _check_cancel(should_cancel)
                tile_bad = all_bad[y : y + _DEFECT_TILE, x : x + _DEFECT_TILE]
                if not np.any(tile_bad):
                    continue
                if cluster_bad_mask is not None:
                    tile_clu = (tile_bad != 0) & (cluster_bad_mask[y : y + _DEFECT_TILE, x : x + _DEFECT_TILE] != 0)
                    iso_dy, iso_dx = np.nonzero((tile_bad != 0) & (~tile_clu))
                    clu_dy, clu_dx = np.nonzero(tile_clu)
                else:
                    iso_dy, iso_dx = np.nonzero(tile_bad)
                    clu_dy = clu_dx = ()
                if iso_dy.size:
                    _repair_isolated_coords(
                        y + iso_dy.astype(np.intp), x + iso_dx.astype(np.intp),
                        source, output, height, width, channels, ceiling, should_cancel)
                clu_rows = y + np.asarray(clu_dy, dtype=np.intp)
                clu_cols = x + np.asarray(clu_dx, dtype=np.intp)
                for start in range(0, clu_rows.size, _DEFECT_BATCH):
                    _check_cancel(should_cancel)
                    _repair_window_median(clu_rows[start : start + _DEFECT_BATCH],
                                          clu_cols[start : start + _DEFECT_BATCH],
                                          all_bad, source, output, height, width, channels, image.dtype)
    _check_cancel(should_cancel)
    return result


def repair_persistent_defects(frames, should_cancel=None, *, return_report=False):
    """Repair recurring defects, optionally returning the sites actually used."""
    from core._known_defects import note_no_defects
    from core.resource_policy import require_memory
    from core.source_frames import process_frame
    from utils.fixed_marks import add_marks, find_fixed_marks, samples_decoded
    with samples_decoded(frames, should_cancel) as samples:
        found = _find_persistent_defects(samples, should_cancel)
        marks = find_fixed_marks(samples, should_cancel)
        del samples
    height, width = frames[0].shape[:2] if len(frames) else (0, 0)
    if found is None and marks is None:
        return (note_no_defects(frames), DefectRepairReport(width, height, 0)) if return_report else note_no_defects(frames)
    all_mask, all_sites, count, workspace, repair = None, None, 0, 0, None
    if found is not None and isinstance(found[0], SensorDefectMask):
        all_mask, clu_mask, count = found
        workspace = _cleanup_temporary_bytes(frames[0], False)
        repair = partial(_repair_persistent_sites, isolated_mask=all_mask, cluster_bad_mask=clu_mask, should_cancel=should_cancel)
    elif found is not None:
        (all_sites, iso_sites, clu_sites), count = found
        clu_bad = None
        if clu_sites.size:
            require_memory(height * width)
            clu_bad = np.zeros((height, width), dtype=np.uint8)
            clu_bad.ravel()[all_sites] = 1
            clu_bad.flags.writeable = False
        workspace = min(all_sites.size, _DEFECT_BATCH) * 128
        repair = partial(_repair_persistent_sites, isolated_sites=iso_sites,
                         cluster_sites=clu_sites, cluster_bad_mask=clu_bad, should_cancel=should_cancel)
    pixels = None if all_mask is None else all_mask._pixels
    if marks is not None:
        repair, all_sites, pixels, count, extra = add_marks(
            repair, marks, all_sites, pixels, (height, width), should_cancel)
        workspace += extra
    require_memory(max(frame.nbytes for frame in frames) + workspace)
    repaired = [process_frame(frame, repair, should_cancel=should_cancel, store_source=False,
                              scratch_bytes=frame.nbytes + workspace) for frame in frames]
    if not return_report:
        return repaired
    if all_sites is None:
        require_memory((height * width + 7) // 8)
        packed = np.packbits(pixels)
        packed.flags.writeable = False
        return repaired, DefectRepairReport(width, height, int(count), packed_mask=packed)
    return repaired, DefectRepairReport(width, height, int(count), site_indices=all_sites.tobytes())


def visualize_defect_map(report: DefectRepairReport) -> np.ndarray:
    """Return a grayscale map whose white centers identify exact repaired pixels."""
    from core.resource_policy import require_memory
    width, height = report.width, report.height
    pixels = width * height
    require_memory(pixels)
    if report.packed_mask is None:
        image = np.zeros((height, width), np.uint8)
        sites = np.frombuffer(report.site_indices, dtype=np.intp)
    else:
        image = np.unpackbits(report.packed_mask, count=pixels).reshape(height, width)
        if report.count > _SPARSE_DEFECT_LIMIT:
            image *= 255
            return image
        sites = np.flatnonzero(image)
        image.fill(0)
    radius = max(2, (max(width, height) + 799) // 800)
    for site in sites:
        y, x = divmod(int(site), width)
        cv2.drawMarker(image, (x, y), 144, cv2.MARKER_CROSS,
                       markerSize=2 * radius + 1, thickness=max(1, radius // 2))
    image.ravel()[sites] = 255
    return image


def cleanup_sensor_image(image, defect_mask_path=None, sensor_denoise=False, cancel_callback=None):
    """Return a cleaned copy of an unsigned 8/16-bit image."""
    _check_cancel(cancel_callback)
    if not defect_mask_path and not sensor_denoise:
        return image
    if not isinstance(image, np.ndarray):
        raise ValueError("Sensor cleanup requires an 8-bit or 16-bit unsigned image")
    color_channels = _sensor_channels(image)
    mask = (defect_mask_path if isinstance(defect_mask_path, SensorDefectMask)
            else load_sensor_defect_mask(defect_mask_path, cancel_callback) if defect_mask_path else None)
    height, width = image.shape[:2]
    if mask is not None and (mask.height, mask.width) != (height, width):
        raise ValueError("Sensor defect mask dimensions do not match the image")
    from core.resource_policy import require_memory
    require_memory(image.nbytes + _cleanup_temporary_bytes(image, sensor_denoise))
    _check_cancel(cancel_callback)
    if mask is not None:
        result = image.copy()
    else:
        result = np.empty_like(image)
        if image.ndim == 3 and image.shape[2] in (2, 4):
            result[..., -1] = image[..., -1]
    source = image[..., None] if image.ndim == 2 else image
    output = result[..., None] if image.ndim == 2 else result
    if mask is not None:
        pixels = mask._pixels
        for y in range(0, height, 256):
            _check_cancel(cancel_callback)
            ys, xs = np.nonzero(pixels[y:y + 256, 0:width])
            if ys.size:
                _repair_window_median(
                    y + ys, xs, pixels, source, output, height, width,
                    color_channels, image.dtype, radius=1,
                    empty_error="A sensor defect has no unmasked neighbor in its 3x3 neighborhood")
    if sensor_denoise:
        threshold, half = np.float32(4.0 if image.dtype == np.uint8 else 1028.0), np.float32(0.5)
        band_rows = _denoise_band_rows(height, width)
        sub_rows, max_band_h = max(1, (band_rows + 1) // 2), min(height, band_rows + 2)
        band_buf = np.empty((max_band_h, width, color_channels), dtype=np.float32)
        blur_buf = np.empty((max_band_h, width, color_channels), dtype=np.float32)
        diff_buf = np.empty((sub_rows, width, color_channels), dtype=np.float32)
        cond_buf = np.empty((sub_rows, width, color_channels), dtype=bool)
        inv_buf = np.empty((sub_rows, width, color_channels), dtype=bool)
        prev_row = None
        for y in range(0, height, band_rows):
            _check_cancel(cancel_callback)
            y1 = min(y + band_rows, height)
            cur_h, top, bottom = y1 - y, max(y - 1, 0), min(y1 + 1, height)
            band, blurred = band_buf[:bottom - top], blur_buf[:bottom - top]
            if mask is None:
                np.copyto(band, source[top:bottom, :, :color_channels])
            else:
                if y > 0:
                    band[0] = prev_row
                    np.copyto(band[1:], output[y:bottom, :, :color_channels])
                else:
                    np.copyto(band, output[top:bottom, :, :color_channels])
                if y1 < height:
                    prev_row = output[y1 - 1, :, :color_channels].copy()
            cv2.GaussianBlur(band[:, :, 0] if color_channels == 1 else band, (3, 3), 0,
                             dst=blurred[:, :, 0] if color_channels == 1 else blurred)
            region_full, average_full = band[y - top:y1 - top], blurred[y - top:y1 - top]
            for sy in range(0, cur_h, sub_rows):
                sy1 = min(cur_h, sy + sub_rows)
                region, average = region_full[sy:sy1], average_full[sy:sy1]
                work, cond, inv = diff_buf[:sy1 - sy], cond_buf[:sy1 - sy], inv_buf[:sy1 - sy]
                np.subtract(region, average, out=work)
                np.abs(work, out=work)
                np.less_equal(work, threshold, out=cond)
                np.add(region, average, out=work)
                work *= half
                np.logical_not(cond, out=inv)
                np.copyto(work, region, where=inv)
                np.rint(work, out=work)
                np.copyto(output[y + sy:y + sy1, :, :color_channels], work, casting='unsafe')
        del band_buf, blur_buf, diff_buf, cond_buf, inv_buf
    _check_cancel(cancel_callback)
    return result


def denoise_fused_frame(frame, *, is_16bit, should_cancel):
    """Denoise one fused output frame after quantization and before output sharpening."""
    if frame.dtype not in (np.uint8, np.uint16):
        from utils.image_utils import quantize_fuse_output
        frame = quantize_fuse_output(frame, is_16bit)
    if not isinstance(frame, np.ndarray):
        from core.source_frames import resolve_frame
        frame = resolve_frame(frame)
    return cleanup_sensor_image(frame, sensor_denoise=True, cancel_callback=should_cancel)
