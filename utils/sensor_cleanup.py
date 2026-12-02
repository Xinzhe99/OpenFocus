"""Opt-in sensor-coordinate defect correction and mild spatial denoising.

Defect masks are single-channel uint8/uint16 binary images. Zero means good;
1 or the dtype maximum means defective. At most 10% may be marked. A defect
is replaced by the per-channel median of the original, unmarked pixels in
its 3x3 neighborhood; alpha is never changed. Mask objects can be loaded once
and shared across all frames in a stack.

Denoising blends each color sample halfway toward a 3x3 Gaussian average only
when their difference is at most 4 (8-bit) or 1028 (16-bit) levels. Calculations
stay in the source's native intensity range, including 16-bit low-order bits.
"""
from concurrent.futures import ThreadPoolExecutor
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

_AUTO_DEFECT_SAMPLES = 9
_DEFECT_TILE = 256
_DEFECT_BATCH = 4096
_VERIFY_CHUNK = 2048
_SPARSE_DEFECT_LIMIT = 32768
_MAX_DEFECT_CLUSTER_SPAN = 5
_MAX_DEFECT_CLUSTER_AREA = 20
_NEIGHBOR_OFFSETS = ((-1, -1), (-1, 0), (-1, 1), (0, -1), (0, 1),
                     (1, -1), (1, 0), (1, 1))
_MEDIAN7_OFFSETS = tuple((dy, dx) for dy in range(-3, 4) for dx in range(-3, 4))
_NEIGHBORS = np.array([[1, 1, 1], [1, 0, 1], [1, 1, 1]], dtype=np.uint8)
_RING_KERNEL = np.ones((3, 3), dtype=np.uint8)


class SensorCleanupCancelled(RegistrationCancelled):
    """Sensor cleanup was cancelled by its caller."""


def _check_cancel(callback):
    if callback is not None and callback():
        raise SensorCleanupCancelled()


def validate_sensor_source_orientation(paths, cancel_callback=None):
    """Require inspectable, sensor-oriented still images for defect masking.

    The image loader applies orientation transforms, so a sensor-coordinate
    mask cannot safely be applied when a source requests such a transform.
    """
    from core.image_loader import RAW_FORMATS

    guidance = ("Use sensor-oriented still images with neutral EXIF orientation "
                "and a mask made for those pixels, or disable the defect mask.")
    inspectable_formats = {'JPEG', 'PNG', 'TIFF', 'BMP', 'WEBP'}
    for path in paths:
        _check_cancel(cancel_callback)
        if os.path.splitext(os.fspath(path))[1].lower() in RAW_FORMATS:
            raise ValueError(f"Cannot use a sensor defect mask with RAW source {path}: "
                             f"the RAW decoder may orient pixels. {guidance}")
        try:
            with warnings.catch_warnings():
                warnings.simplefilter('error')
                with Image.open(path) as image:
                    if image.format not in inspectable_formats:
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
                             f"orientation is non-neutral or cannot be inspected ({exc}). "
                             f"{guidance}") from exc
    _check_cancel(cancel_callback)


def _mask_decode_bytes(path, encoded=None):
    """Estimate encoded data and worst-case decoder buffers from the header."""
    try:
        encoded_bytes = os.path.getsize(path) if encoded is None else len(encoded)
        with Image.open(path if encoded is None else BytesIO(encoded)) as header:
            width, height = header.size
        if width <= 0 or height <= 0:
            raise ValueError("Invalid mask dimensions")
    except (OSError, ValueError, SyntaxError) as exc:
        raise ValueError(f"Cannot inspect sensor defect mask: {path}") from exc
    # OpenCV can decode four 16-bit channels even though validation later
    # rejects them; allow an additional decoder-sized working buffer.
    return encoded_bytes + width * height * 16


def _denoise_band_rows(height: int, width: int) -> int:
    """Choose a row-band height keeping denoise scratch strictly bounded within budget."""
    return max(16, min(height, 256, 262_144 // max(1, width)))


def _cleanup_temporary_bytes(image, sensor_denoise):
    height, width = image.shape[:2]
    tile_pixels = min(height, 256) * min(width, 256)
    # Nonzero coordinates and validation/selection arrays for a mask tile.
    temporary = tile_pixels * 20
    if sensor_denoise:
        band_rows = _denoise_band_rows(height, width)
        halo_pixels = min(height, band_rows + 2) * width
        # Pre-allocated float band/blur, mask, and uint16 slice for one row band.
        temporary = max(temporary, halo_pixels * 41)
    return temporary


def require_sensor_cleanup_stack(images, defect_mask_path=None, sensor_denoise=False,
                                 *, disk_backed=False):
    """Admit cleaned copies, mask decode and peak per-image buffers."""
    if not defect_mask_path and not sensor_denoise:
        return
    from core.resource_policy import require_memory

    copies = (2 * max((image.nbytes for image in images), default=0) if disk_backed
              else sum(image.nbytes for image in images))
    temporary = max((_cleanup_temporary_bytes(image, sensor_denoise)
                     for image in images), default=0)
    mask_bytes = (_mask_decode_bytes(defect_mask_path)
                  if defect_mask_path and not isinstance(defect_mask_path, SensorDefectMask)
                  else 0)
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
    # Sparse native indices fit in the result message without a scratch file.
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
    count = 0
    has_one = False
    has_max = False
    # Limit validation temporaries and provide cancellation points for large masks.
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
    channels = image.shape[2] if image.ndim == 3 else 1
    return 1 if channels in (1, 2) else 3


def _inbounds_window(center, radius, limit):
    """Return an in-bounds window of width 2*radius+1 around *center* (clamped inside [0, limit))."""
    span = 2 * radius + 1
    if limit <= span:
        return 0, limit
    start = min(max(0, center - radius), limit - span)
    return start, start + span


def _tile_bounds(start, stop, halo, limit, use_median7):
    """Return padded tile bounds covering all in-bounds 7x7 windows for [start, stop)."""
    if use_median7:
        span = 2 * halo + 1
        return min(max(0, start - halo), limit - span), max(min(limit, stop + halo), span)
    return max(0, start - halo), min(limit, stop + halo)


def _median7_tile(src, rows, cols):
    """Compute a 7x7 median over *rows* x *cols* using in-bounds 7x7 windows at image borders."""
    med7 = cv2.medianBlur(src, 7).reshape(src.shape)
    max_r = src.shape[0] - 4
    max_c = src.shape[1] - 4
    if rows.start >= 3 and rows.stop - 1 <= max_r:
        if cols.start >= 3 and cols.stop - 1 <= max_c:
            return med7[rows, cols]
        if cols.start == 0 and cols.stop == src.shape[1] and src.shape[1] > 6:
            # Row-band fast path: clamp border columns in place to avoid np.ix_ copy.
            out = med7[rows]
            out[:, :3] = out[:, 3:4]
            out[:, -3:] = out[:, -4:-3]
            return out
    r_idx = np.clip(np.arange(rows.start, rows.stop), 3, max_r)
    c_idx = np.clip(np.arange(cols.start, cols.stop), 3, max_c)
    return med7[np.ix_(r_idx, c_idx)]


def _u16_high_bytes(src):
    if sys.byteorder == 'little' and src.dtype == np.uint16 and src.flags.c_contiguous:
        return np.ascontiguousarray(src.view(np.uint8).reshape(*src.shape, 2)[..., 1])
    return np.right_shift(src, 8).astype(np.uint8)


def _tile_outlier_flags(tile, rows, cols, channels, color_channels, *, is_uint16, use_median7):
    src = np.ascontiguousarray(tile[..., :channels])
    if use_median7:
        if is_uint16:
            src_u8 = _u16_high_bytes(src)
            med7 = _median7_tile(src_u8, rows, cols)
            diff = src_u8[rows, cols].astype(np.int16) - med7.astype(np.int16)
            hot = diff >= 32
            cold = diff <= -32
            # Preserve exact native 16-bit precision for isolated 1x1 sites.
            above = cv2.dilate(src, _NEIGHBORS).reshape(src.shape)
            below = cv2.erode(src, _NEIGHBORS).reshape(src.shape)
            cv2.subtract(src, above, dst=above)
            cv2.subtract(below, src, dst=below)
            hot |= above[rows, cols] >= 32 * 257
            cold |= below[rows, cols] >= 32 * 257
            return _outlier_bits(hot, cold, channels, color_channels)
        med7 = _median7_tile(src, rows, cols)
        diff = src[rows, cols].astype(np.int16) - med7.astype(np.int16)
        return _outlier_bits(diff >= 32, diff <= -32, channels, color_channels)
    threshold = 32 * 257 if is_uint16 else 32
    above = cv2.dilate(src, _NEIGHBORS).reshape(src.shape)
    below = cv2.erode(src, _NEIGHBORS).reshape(src.shape)
    cv2.subtract(src, above, dst=above)
    cv2.subtract(below, src, dst=below)
    return _outlier_bits(above[rows, cols] >= threshold, below[rows, cols] >= threshold,
                         channels, color_channels)


def _eval_nbr3_flags(sites, image, channels, color_channels, should_cancel):
    """Evaluate exact 3x3 exterior-ring isolation flags for candidate sites."""
    if not sites.size:
        return np.empty(0, dtype=np.uint8)
    height, width = image.shape[:2]
    is_uint16 = image.dtype == np.uint16
    ceiling = 65535 if is_uint16 else 255
    flags = np.empty(sites.size, dtype=np.uint8)
    for start in range(0, sites.size, _DEFECT_BATCH):
        _check_cancel(should_cancel)
        band = slice(start, start + _DEFECT_BATCH)
        rows, cols = np.divmod(sites[band], width)
        center = image[rows, cols, :channels]
        max_nbr = np.zeros_like(center)
        min_nbr = np.full_like(center, ceiling)
        for y, x, valid in _neighbor_sites(rows, cols, height, width):
            pixels = image[y, x, :channels]
            np.maximum(max_nbr, pixels, out=max_nbr, where=valid[:, None])
            np.minimum(min_nbr, pixels, out=min_nbr, where=valid[:, None])
        if is_uint16:
            c32 = center.astype(np.int32)
            c_u8 = np.right_shift(center, 8).astype(np.int16)
            hot = (c32 - max_nbr >= 32 * 257) | (c_u8 - np.right_shift(max_nbr, 8) >= 32)
            cold = (min_nbr.astype(np.int32) - center >= 32 * 257) | (np.right_shift(min_nbr, 8).astype(np.int16) - c_u8 >= 32)
        else:
            c16 = center.astype(np.int16)
            hot = (c16 - max_nbr) >= 32
            cold = (min_nbr.astype(np.int16) - center) >= 32
        flags[band] = _outlier_bits(hot, cold, channels, color_channels)
    return flags


def _eval_sites_flags(sites, image, channels, color_channels, use_median7, should_cancel):
    height, width = image.shape[:2]
    is_uint16 = image.dtype == np.uint16
    flags = np.empty(sites.size, dtype=np.uint8)
    for start in range(0, sites.size, _DEFECT_BATCH):
        _check_cancel(should_cancel)
        band = slice(start, start + _DEFECT_BATCH)
        rows, cols = np.divmod(sites[band], width)
        center = image[rows, cols, :channels]
        if use_median7:
            c_rows = np.clip(rows, 3, height - 4)
            c_cols = np.clip(cols, 3, width - 4)
            patches = np.empty((rows.size, len(_MEDIAN7_OFFSETS), channels), dtype=image.dtype)
            for idx, (dy, dx) in enumerate(_MEDIAN7_OFFSETS):
                patches[:, idx] = image[c_rows + dy, c_cols + dx, :channels]
            if is_uint16:
                patches_u8 = np.right_shift(patches, 8).astype(np.uint8)
                med7 = np.partition(patches_u8, 24, axis=1)[:, 24].astype(np.int16)
                center_u8 = np.right_shift(center, 8).astype(np.int16)
                hot = (center_u8 - med7) >= 32
                cold = (med7 - center_u8) >= 32
                # Exact 3x3 uint16 check for 1x1 sites.
                maximum = np.zeros_like(center)
                minimum = np.full_like(center, 65535)
                for y, x, valid in _neighbor_sites(rows, cols, height, width):
                    pixels = image[y, x, :channels]
                    np.maximum(maximum, pixels, out=maximum, where=valid[:, None])
                    np.minimum(minimum, pixels, out=minimum, where=valid[:, None])
                hot |= np.subtract(center, maximum, dtype=np.int32) >= 32 * 257
                cold |= np.subtract(minimum, center, dtype=np.int32) >= 32 * 257
            else:
                med7 = np.partition(patches, 24, axis=1)[:, 24].astype(np.int16)
                diff = center.astype(np.int16) - med7
                hot = diff >= 32
                cold = diff <= -32
        else:
            threshold = 32 * 257 if is_uint16 else 32
            maximum = np.zeros_like(center)
            minimum = np.full_like(center, np.iinfo(image.dtype).max)
            for y, x, valid in _neighbor_sites(rows, cols, height, width):
                pixels = image[y, x, :channels]
                np.maximum(maximum, pixels, out=maximum, where=valid[:, None])
                np.minimum(minimum, pixels, out=minimum, where=valid[:, None])
            hot = np.subtract(center, maximum, dtype=np.int32) >= threshold
            cold = np.subtract(minimum, center, dtype=np.int32) >= threshold
        flags[band] = _outlier_bits(hot, cold, channels, color_channels)
    return flags


def _scan_seed_candidates(image, height, width, channels, color_channels, use_median7, should_cancel):
    is_uint16 = image.dtype == np.uint16
    halo = 3 if use_median7 else 1
    band_sites = []
    band_flags = []
    total_found = 0
    cols = slice(0, width)
    for y in range(0, height, _DEFECT_TILE):
        _check_cancel(should_cancel)
        bottom = min(y + _DEFECT_TILE, height)
        top, b_pad = _tile_bounds(y, bottom, halo, height, use_median7)
        rows = slice(y - top, bottom - top)
        band = image[top:b_pad, 0:width]
        flags = _tile_outlier_flags(
            band, rows, cols, channels, color_channels,
            is_uint16=is_uint16, use_median7=use_median7,
        )
        dy, dx = np.nonzero(flags)
        if dy.size:
            total_found += int(dy.size)
            if total_found > _SPARSE_DEFECT_LIMIT:
                return None
            flat = (y + dy.astype(np.intp)) * width + dx.astype(np.intp)
            band_sites.append(flat)
            band_flags.append(flags[dy, dx])
    if not band_sites:
        return np.empty(0, dtype=np.intp), np.empty(0, dtype=np.uint8)
    all_sites = np.concatenate(band_sites)
    all_flags = np.concatenate(band_flags)
    order = np.argsort(all_sites)
    return all_sites[order], all_flags[order]


def _defect_sample_workers(samples, max_count):
    if max_count <= 1:
        return 1
    from core import resource_policy
    from core.source_frames import PreparedFrame, RetainedFrame, SourceFrame, frame_resolution_bytes

    # In-memory arrays / already-mapped frames are fast enough to scan with up
    # to 4 threads without heavy memory pressure; lazy files obey RAM ceiling.
    lazy = [f for f in samples if not isinstance(f, (np.ndarray, PreparedFrame, RetainedFrame))]
    cpu_cap = min(4, max_count, max(1, os.cpu_count() or 1))
    if not lazy:
        return cpu_cap
    snap = resource_policy.probe_memory()
    if not snap.ram_known:
        return min(2, cpu_cap)
    ceiling = resource_policy.ram_ceiling(snap)
    per_frame = max((frame_resolution_bytes(f) for f in lazy), default=0)
    if per_frame <= 0:
        return cpu_cap
    admitted = max(1, int(ceiling // per_frame))
    return min(cpu_cap, admitted)


def _accumulate_seed_votes(samples, seed_frames, height, width, color_channels,
                           use_median7, should_cancel, *, return_nbr3=False):
    from core.frame_storage import capture_scratch, frame_region, run_with_scratch
    from core.source_frames import resolve_frame

    def _scan_one(index):
        _check_cancel(should_cancel)
        frame = samples[index]
        channels = _sensor_channels(frame)
        with frame_region(resolve_frame(frame, should_cancel=should_cancel)) as image:
            if image.ndim == 2:
                image = image[..., None]
            scanned = _scan_seed_candidates(
                image, height, width, channels, color_channels, use_median7, should_cancel,
            )
            if scanned is None:
                return None
            s_idx, s_flags = scanned
            s_nbr3 = (_eval_nbr3_flags(s_idx, image, channels, color_channels, should_cancel)
                      if return_nbr3 else None)
        del image
        return s_idx, s_flags, s_nbr3

    workers = _defect_sample_workers(samples[:seed_frames], seed_frames)
    seed_records = []
    seed_nbr3 = []
    seen = set()
    exceeded = False
    if workers > 1:
        scratch = capture_scratch()
        with ThreadPoolExecutor(max_workers=workers, thread_name_prefix='openfocus-defect-seed') as pool:
            futures = [pool.submit(run_with_scratch, scratch, _scan_one, i) for i in range(seed_frames)]
            try:
                for fut in futures:
                    _check_cancel(should_cancel)
                    res = fut.result()
                    if res is None:
                        exceeded = True
                        break
                    s_idx, s_flags, s_nbr3 = res
                    seed_records.append((s_idx, s_flags))
                    seed_nbr3.append((s_idx, s_nbr3))
                    seen.update(s_idx.tolist())
                    if len(seen) > _SPARSE_DEFECT_LIMIT:
                        exceeded = True
                        break
            finally:
                for fut in futures:
                    fut.cancel()
    else:
        for index in range(seed_frames):
            res = _scan_one(index)
            if res is None:
                exceeded = True
                break
            s_idx, s_flags, s_nbr3 = res
            seed_records.append((s_idx, s_flags))
            seed_nbr3.append((s_idx, s_nbr3))
            seen.update(s_idx.tolist())
            if len(seen) > _SPARSE_DEFECT_LIMIT:
                exceeded = True
                break

    if exceeded:
        return None
    if not seen:
        empty = (np.empty(0, dtype=np.intp), np.empty((0, 6), dtype=np.uint8))
        return (*empty, []) if return_nbr3 else empty
    sites = np.array(sorted(seen), dtype=np.intp)
    votes = np.zeros((sites.size, 6), dtype=np.uint8)
    for s_idx, s_flags in seed_records:
        if not s_idx.size:
            continue
        pos = np.searchsorted(sites, s_idx)
        for bit in range(6):
            has_bit = (s_flags & (1 << bit)) != 0
            if np.any(has_bit):
                votes[pos[has_bit], bit] += 1
    if return_nbr3:
        return sites, votes, seed_nbr3
    return sites, votes


def _verify_isolated_singles(rows, cols, hot_bits, cold_bits, samples, height, width,
                             min_votes, should_cancel, *, pre_seed_nbr3=None,
                             pre_rest_nbr3=None, pre_sites=None, seed_frames=0):
    """Vectorized 3x3 exterior-ring isolation verification for 1x1 defect candidates."""
    count = rows.size
    if not count:
        return np.empty(0, dtype=bool)

    from core.frame_storage import frame_region
    from core.source_frames import resolve_frame

    votes = np.zeros((count, 6), dtype=np.uint8)
    sample_count = len(samples)
    single_sites = rows * width + cols
    frames_to_resolve = list(range(sample_count))

    if pre_seed_nbr3 is not None and pre_rest_nbr3 is not None and pre_sites is not None:
        # Tally precomputed Pass 2 (all sites) and Pass 1 (seeded sites) votes first.
        rest_pos = np.searchsorted(pre_sites, single_sites)
        for flags in pre_rest_nbr3:
            s_flags = flags[rest_pos]
            for ch in range(3):
                votes[:, 2 * ch] += (((hot_bits >> ch) & 1) != 0) & (((s_flags >> (2 * ch)) & 1) != 0)
                votes[:, 2 * ch + 1] += (((cold_bits >> ch) & 1) != 0) & (((s_flags >> (2 * ch + 1)) & 1) != 0)

        missing_seed_mask = np.zeros((seed_frames, count), dtype=bool)
        for f_idx, (s_idx, s_nbr3) in enumerate(pre_seed_nbr3):
            if s_idx.size:
                pos = np.searchsorted(s_idx, single_sites)
                clamped = np.minimum(pos, s_idx.size - 1)
                found = s_idx[clamped] == single_sites
                missing_seed_mask[f_idx] = ~found
                if np.any(found):
                    f_flags = s_nbr3[clamped[found]]
                    for ch in range(3):
                        votes[found, 2 * ch] += (((hot_bits[found] >> ch) & 1) != 0) & (((f_flags >> (2 * ch)) & 1) != 0)
                        votes[found, 2 * ch + 1] += (((cold_bits[found] >> ch) & 1) != 0) & (((f_flags >> (2 * ch + 1)) & 1) != 0)
            else:
                missing_seed_mask[f_idx] = True

        # Only resolve a seed frame if any site lacking a precomputed record on
        # that frame still has an uncertain pass/fail outcome.
        frames_to_resolve = []
        best_so_far = votes.max(axis=1)
        remaining_missing = missing_seed_mask.sum(axis=0)
        uncertain = (best_so_far < min_votes) & ((best_so_far + remaining_missing) >= min_votes)
        if np.any(uncertain):
            for f_idx in range(seed_frames):
                if np.any(uncertain & missing_seed_mask[f_idx]):
                    frames_to_resolve.append(f_idx)
        if not frames_to_resolve:
            return best_so_far >= min_votes

    active = np.arange(count, dtype=np.int32)
    if pre_seed_nbr3 is not None and pre_rest_nbr3 is not None and pre_sites is not None:
        active = np.flatnonzero(uncertain).astype(np.int32)

    for step_idx, frame_idx in enumerate(frames_to_resolve):
        _check_cancel(should_cancel)
        if not active.size:
            break
        frame = samples[frame_idx]
        remaining_after = (len(frames_to_resolve) - 1) - step_idx
        channels = _sensor_channels(frame)
        is_uint16 = frame.dtype == np.uint16
        ceiling = 65535 if is_uint16 else 255
        with frame_region(resolve_frame(frame, should_cancel=should_cancel)) as image:
            if image.ndim == 2:
                image = image[..., None]
            for start in range(0, active.size, _DEFECT_BATCH):
                _check_cancel(should_cancel)
                batch_idx = active[start : start + _DEFECT_BATCH]
                if pre_seed_nbr3 is not None and pre_rest_nbr3 is not None:
                    need_here = missing_seed_mask[frame_idx, batch_idx]
                    batch_idx = batch_idx[need_here]
                    if not batch_idx.size:
                        continue
                br = rows[batch_idx]
                bc = cols[batch_idx]
                center = image[br, bc, :channels]
                max_nbr = np.zeros_like(center)
                min_nbr = np.full_like(center, ceiling)
                for y, x, valid in _neighbor_sites(br, bc, height, width):
                    pixels = image[y, x, :channels]
                    np.maximum(max_nbr, pixels, out=max_nbr, where=valid[:, None])
                    np.minimum(min_nbr, pixels, out=min_nbr, where=valid[:, None])
                if is_uint16:
                    c32 = center.astype(np.int32)
                    c_u8 = np.right_shift(center, 8).astype(np.int16)
                    hot_hit = (c32 - max_nbr >= 32 * 257) | (c_u8 - np.right_shift(max_nbr, 8) >= 32)
                    cold_hit = (min_nbr.astype(np.int32) - center >= 32 * 257) | (np.right_shift(min_nbr, 8).astype(np.int16) - c_u8 >= 32)
                else:
                    c16 = center.astype(np.int16)
                    hot_hit = (c16 - max_nbr) >= 32
                    cold_hit = (min_nbr.astype(np.int16) - center) >= 32
                if channels == 1:
                    hot_hit = np.broadcast_to(hot_hit[:, :1], (br.size, 3))
                    cold_hit = np.broadcast_to(cold_hit[:, :1], (br.size, 3))
                bh_bits = hot_bits[batch_idx]
                bc_bits = cold_bits[batch_idx]
                for ch in range(3):
                    votes[batch_idx, 2 * ch] += (((bh_bits >> ch) & 1) != 0) & hot_hit[:, ch]
                    votes[batch_idx, 2 * ch + 1] += (((bc_bits >> ch) & 1) != 0) & cold_hit[:, ch]
        del image
        best = votes[active].max(axis=1)
        reachable = (best + remaining_after) >= min_votes
        if not np.all(reachable):
            active = active[reachable]

    return votes.max(axis=1) >= min_votes


def _verify_isolated_components_chunk(comps, samples, height, width, min_votes, should_cancel,
                                      *, pre_rest_patches=None, seed_frames=0):
    """Keep only components that stand out cleanly from their 1-px exterior ring."""
    if not comps:
        return []

    from core.frame_storage import frame_region
    from core.source_frames import resolve_frame

    prepared = []
    for comp_id, (y, x, bh, bw, sub_c, hot_mask, cold_mask, payload) in enumerate(comps):
        y0, y1 = max(0, y - 1), min(height, y + bh + 1)
        x0, x1 = max(0, x - 1), min(width, x + bw + 1)
        sub_pad = np.zeros((y1 - y0, x1 - x0), dtype=np.uint8)
        sub_pad[y - y0 : y + bh - y0, x - x0 : x + bw - x0] = sub_c
        comp_mask = sub_pad != 0
        ring = (cv2.dilate(sub_pad, _RING_KERNEL) > 0) & (~comp_mask)
        if not np.any(ring):
            continue
        active_modes = (
            [(ch, True) for ch in range(3) if hot_mask[ch]]
            + [(ch, False) for ch in range(3) if cold_mask[ch]]
        )
        if active_modes:
            prepared.append((y0, y1, x0, x1, comp_mask, ring, active_modes, payload))

    if not prepared:
        return []

    vote_table = [[0] * len(entry[6]) for entry in prepared]
    active_ids = list(range(len(prepared)))
    sample_count = len(samples)

    def _vote_patch(idx, patch, channels, is_uint16):
        _y0, _y1, _x0, _x1, comp_mask, ring, active_modes, _payload = prepared[idx]
        counts = vote_table[idx]
        best = 0
        for mode_i, (ch, is_hot) in enumerate(active_modes):
            plane = patch[..., 0 if channels == 1 else ch]
            comp_vals = plane[comp_mask]
            ring_vals = plane[ring]
            if is_hot:
                c_val = int(comp_vals.max())
                r_val = int(ring_vals.max())
                hit = (c_val - r_val >= 32 * 257 or ((c_val >> 8) - (r_val >> 8) >= 32)) if is_uint16 else (c_val - r_val >= 32)
            else:
                r_val = int(ring_vals.min())
                c_val = int(comp_vals.min())
                hit = (r_val - c_val >= 32 * 257 or ((r_val >> 8) - (c_val >> 8) >= 32)) if is_uint16 else (r_val - c_val >= 32)
            if hit:
                counts[mode_i] += 1
            if counts[mode_i] > best:
                best = counts[mode_i]
        return best

    if pre_rest_patches is not None and len(pre_rest_patches) == sample_count - seed_frames:
        # Score Pass 2 frames first using tiny pre-extracted cluster patches.
        frame_indices = list(range(seed_frames))
        for rest_i, (p_dict, p_channels, p_u16) in enumerate(pre_rest_patches):
            remaining_after = (sample_count - 1) - rest_i
            next_active: Optional[list[int]] = []
            for idx in active_ids:
                y0, y1, x0, x1 = prepared[idx][:4]
                patch = p_dict.get((y0, y1, x0, x1))
                if patch is None:
                    for (sy0, sy1, sx0, sx1), spatch in p_dict.items():
                        if sy0 <= y0 and y1 <= sy1 and sx0 <= x0 and x1 <= sx1:
                            patch = spatch[y0 - sy0 : y1 - sy0, x0 - sx0 : x1 - sx0]
                            break
                if patch is None:
                    next_active = None
                    break
                best = _vote_patch(idx, patch, p_channels, p_u16)
                if best + remaining_after >= min_votes:
                    next_active.append(idx)
            if next_active is None:
                # Unexpected missing patch: fall back to full sample loop.
                vote_table = [[0] * len(entry[6]) for entry in prepared]
                active_ids = list(range(len(prepared)))
                frame_indices = list(range(sample_count))
                break
            active_ids = next_active
            if not active_ids:
                break
        else:
            # Drop components already decided without needing seed frames.
            active_ids = [idx for idx in active_ids if max(vote_table[idx]) < min_votes]
    else:
        frame_indices = list(range(sample_count))

    for step_idx, frame_idx in enumerate(frame_indices):
        _check_cancel(should_cancel)
        if not active_ids:
            break
        frame = samples[frame_idx]
        remaining_after = (len(frame_indices) - 1) - step_idx
        channels = _sensor_channels(frame)
        is_uint16 = frame.dtype == np.uint16
        with frame_region(resolve_frame(frame, should_cancel=should_cancel)) as image:
            if image.ndim == 2:
                image = image[..., None]
            next_active = []
            for idx in active_ids:
                y0, y1, x0, x1 = prepared[idx][:4]
                best = _vote_patch(idx, image[y0:y1, x0:x1], channels, is_uint16)
                if best + remaining_after >= min_votes:
                    next_active.append(idx)
            active_ids = next_active
        del image

    return [
        prepared[idx][7]
        for idx, counts in enumerate(vote_table)
        if max(counts) >= min_votes
    ]


def _verify_isolated_components(comps, samples, height, width, min_votes, should_cancel,
                                *, pre_rest_patches=None, seed_frames=0):
    """Verify components in bounded chunks to keep per-component working memory O(1)."""
    if not comps:
        return []
    if len(comps) <= _VERIFY_CHUNK:
        return _verify_isolated_components_chunk(
            comps, samples, height, width, min_votes, should_cancel,
            pre_rest_patches=pre_rest_patches, seed_frames=seed_frames,
        )
    verified = []
    for start in range(0, len(comps), _VERIFY_CHUNK):
        verified.extend(_verify_isolated_components_chunk(
            comps[start : start + _VERIFY_CHUNK],
            samples, height, width, min_votes, should_cancel,
            pre_rest_patches=pre_rest_patches, seed_frames=seed_frames,
        ))
    return verified


def _filter_sparse_components(sites, votes, samples, height, width, min_votes, should_cancel,
                              *, pre_seed_nbr3=None, pre_rest_nbr3=None, pre_sites=None,
                              pre_rest_patches=None, seed_frames=0):
    """Group surviving pixels into 8-connected components and filter compact pure defects."""
    ch_hot = votes[:, 0::2] >= min_votes
    ch_cold = votes[:, 1::2] >= min_votes
    active = ch_hot.any(axis=1) | ch_cold.any(axis=1)
    if not np.any(active):
        return None
    sites = sites[active]
    ch_hot = ch_hot[active]
    ch_cold = ch_cold[active]
    site_to_pos = {int(s): idx for idx, s in enumerate(sites)}
    visited = bytearray(sites.size)
    max_total = max(1, (height * width) // 10)
    raw_limit = max(1, (height * width) // 2)
    raw_total = 0
    single_rows = []
    single_cols = []
    single_hot = []
    single_cold = []
    single_sites = []
    cluster_comps = []

    for start_idx in range(sites.size):
        if start_idx % 256 == 0:
            _check_cancel(should_cancel)
        if visited[start_idx]:
            continue
        visited[start_idx] = 1
        stack = [start_idx]
        comp = []
        min_r = height
        max_r = -1
        min_c = width
        max_c = -1
        while stack:
            cur = stack.pop()
            comp.append(cur)
            r, c = divmod(int(sites[cur]), width)
            if r < min_r:
                min_r = r
            if r > max_r:
                max_r = r
            if c < min_c:
                min_c = c
            if c > max_c:
                max_c = c
            for dy, dx in _NEIGHBOR_OFFSETS:
                ny, nx = r + dy, c + dx
                if 0 <= ny < height and 0 <= nx < width:
                    nbr = site_to_pos.get(ny * width + nx)
                    if nbr is not None and not visited[nbr]:
                        visited[nbr] = 1
                        stack.append(nbr)
        bw = max_c - min_c + 1
        bh = max_r - min_r + 1
        area = len(comp)
        if bw > _MAX_DEFECT_CLUSTER_SPAN or bh > _MAX_DEFECT_CLUSTER_SPAN or area > _MAX_DEFECT_CLUSTER_AREA:
            continue
        comp_idx = np.array(comp, dtype=np.intp)
        hot_vec = np.any(ch_hot[comp_idx], axis=0)
        cold_vec = np.any(ch_cold[comp_idx], axis=0)
        if np.any(hot_vec & cold_vec):
            continue
        raw_total += area
        if raw_total > raw_limit:
            return None
        comp_sites = sites[comp_idx]
        if area == 1:
            single_rows.append(min_r)
            single_cols.append(min_c)
            single_hot.append((int(hot_vec[0]) | (int(hot_vec[1]) << 1) | (int(hot_vec[2]) << 2)))
            single_cold.append((int(cold_vec[0]) | (int(cold_vec[1]) << 1) | (int(cold_vec[2]) << 2)))
            single_sites.append(int(comp_sites[0]))
        else:
            sub_c = np.zeros((bh, bw), dtype=bool)
            sub_c[(comp_sites // width) - min_r, (comp_sites % width) - min_c] = True
            cluster_comps.append((
                min_r, min_c, bh, bw, sub_c,
                tuple(bool(v) for v in hot_vec),
                tuple(bool(v) for v in cold_vec),
                comp_sites,
            ))

    isolated = []
    if single_sites:
        passed = _verify_isolated_singles(
            np.asarray(single_rows, dtype=np.intp),
            np.asarray(single_cols, dtype=np.intp),
            np.asarray(single_hot, dtype=np.uint8),
            np.asarray(single_cold, dtype=np.uint8),
            samples, height, width, min_votes, should_cancel,
            pre_seed_nbr3=pre_seed_nbr3,
            pre_rest_nbr3=pre_rest_nbr3,
            pre_sites=pre_sites,
            seed_frames=seed_frames,
        )
        isolated = [site for site, keep in zip(single_sites, passed) if keep]

    verified_clusters = _verify_isolated_components(
        cluster_comps, samples, height, width, min_votes, should_cancel,
        pre_rest_patches=pre_rest_patches, seed_frames=seed_frames,
    )
    if not isolated and not verified_clusters:
        return None
    kept_total = len(isolated) + sum(int(arr.size) for arr in verified_clusters)
    if kept_total > max_total:
        return None

    clusters = [int(s) for comp_sites in verified_clusters for s in comp_sites]
    iso_arr = np.array(sorted(isolated), dtype=np.intp)
    clu_arr = np.array(sorted(clusters), dtype=np.intp)
    all_arr = np.sort(np.concatenate([iso_arr, clu_arr])) if (iso_arr.size and clu_arr.size) else (
        clu_arr if clu_arr.size else iso_arr
    )
    return all_arr, iso_arr, clu_arr


def _filter_dense_components(ch_hot, ch_cold, samples, height, width, min_votes, should_cancel):
    """Filter dense per-pixel polarity bitmasks via bounded-memory CCL and tiled aggregation."""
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

    max_total = max(1, pixels // 10)
    raw_limit = max(1, pixels // 2)

    area = np.zeros(num_labels, dtype=np.int32)
    min_y = np.full(num_labels, height, dtype=np.int32)
    max_y = np.full(num_labels, -1, dtype=np.int32)
    min_x = np.full(num_labels, width, dtype=np.int32)
    max_x = np.full(num_labels, -1, dtype=np.int32)
    lbl_hot = np.zeros(num_labels, dtype=np.uint8)
    lbl_cold = np.zeros(num_labels, dtype=np.uint8)

    for y in range(0, height, _DEFECT_TILE):
        _check_cancel(should_cancel)
        bottom = min(y + _DEFECT_TILE, height)
        band_lbl = labels[y:bottom, 0:width]
        ty, tx = np.nonzero(band_lbl)
        if not ty.size:
            continue
        tl = band_lbl[ty, tx]
        y_abs = (y + ty).astype(np.int32, copy=False)
        x_abs = tx.astype(np.int32, copy=False)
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
        & ((lbl_hot[1:] & lbl_cold[1:]) == 0)
        & ((lbl_hot[1:] | lbl_cold[1:]) != 0)
    )
    if not np.any(valid_lbl):
        return None
    if int(area[valid_lbl].sum()) > raw_limit:
        return None

    is_single = valid_lbl & (area == 1)
    iso_lbls = np.flatnonzero(is_single)
    clu_lbls = np.flatnonzero(valid_lbl & ~is_single)
    if not clu_lbls.size:
        del max_y, max_x
    kept_lbl = np.zeros(num_labels, dtype=bool)

    if iso_lbls.size:
        iso_pass = _verify_isolated_singles(
            min_y[iso_lbls].astype(np.intp),
            min_x[iso_lbls].astype(np.intp),
            lbl_hot[iso_lbls],
            lbl_cold[iso_lbls],
            samples, height, width, min_votes, should_cancel,
        )
        kept_lbl[iso_lbls[iso_pass]] = True

    if clu_lbls.size:
        for start in range(0, clu_lbls.size, _VERIFY_CHUNK):
            _check_cancel(should_cancel)
            chunk = clu_lbls[start : start + _VERIFY_CHUNK]
            comps = []
            for lbl_val in chunk:
                lbl_i = int(lbl_val)
                x = int(min_x[lbl_i])
                y = int(min_y[lbl_i])
                bw = int(max_x[lbl_i]) - x + 1
                bh = int(max_y[lbl_i]) - y + 1
                sub = labels[y : y + bh, x : x + bw] == lbl_i
                h_or = int(lbl_hot[lbl_i])
                c_or = int(lbl_cold[lbl_i])
                comps.append((
                    y, x, bh, bw, sub,
                    tuple(bool(h_or & (1 << bit)) for bit in range(3)),
                    tuple(bool(c_or & (1 << bit)) for bit in range(3)),
                    lbl_i,
                ))
            survived = _verify_isolated_components_chunk(
                comps, samples, height, width, min_votes, should_cancel,
            )
            if survived:
                kept_lbl[survived] = True

    if not np.any(kept_lbl):
        return None
    kept_total = int(area[kept_lbl].sum())
    if kept_total > max_total:
        return None

    clean_all = kept_lbl[labels].astype(np.uint8)
    clu_kept = kept_lbl & (area > 1)
    clean_clusters = clu_kept[labels].astype(np.uint8) if np.any(clu_kept) else None
    return clean_all, clean_clusters, kept_total


def _find_dense_defects(samples, height, width, color_channels, min_votes, use_median7, should_cancel):
    from core.frame_storage import frame_region
    from core.resource_policy import require_memory
    from core.source_frames import resolve_frame

    sample_count = len(samples)
    pixels = height * width
    halo = 3 if use_median7 else 1

    # Strict-all-frames fast path (N <= 3 or min_votes == sample_count) fits in 1 byte/px.
    cols = slice(0, width)
    if min_votes == sample_count:
        candidates = np.empty((height, width), dtype=np.uint8)
        for index, frame in enumerate(samples):
            _check_cancel(should_cancel)
            channels = _sensor_channels(frame)
            is_uint16 = frame.dtype == np.uint16
            seed = (index == 0)
            with frame_region(resolve_frame(frame, should_cancel=should_cancel)) as image:
                if image.ndim == 2:
                    image = image[..., None]
                for y in range(0, height, _DEFECT_TILE):
                    _check_cancel(should_cancel)
                    bottom = min(y + _DEFECT_TILE, height)
                    active = candidates[y:bottom, 0:width]
                    if not seed and not active.any():
                        continue
                    top, b_pad = _tile_bounds(y, bottom, halo, height, use_median7)
                    flags = _tile_outlier_flags(
                        image[top:b_pad, 0:width],
                        slice(y - top, bottom - top),
                        cols,
                        channels, color_channels,
                        is_uint16=is_uint16, use_median7=use_median7,
                    )
                    if seed:
                        active[:] = flags
                    else:
                        active &= flags
            del image
            if not np.any(candidates):
                return None
        ch_hot = ((candidates & 0x01) != 0).astype(np.uint8)
        ch_hot |= (((candidates & 0x04) != 0).astype(np.uint8) << 1)
        ch_hot |= (((candidates & 0x10) != 0).astype(np.uint8) << 2)
        ch_cold = ((candidates & 0x02) != 0).astype(np.uint8)
        ch_cold |= (((candidates & 0x08) != 0).astype(np.uint8) << 1)
        ch_cold |= (((candidates & 0x20) != 0).astype(np.uint8) << 2)
        del candidates
        filtered = _filter_dense_components(
            ch_hot, ch_cold, samples, height, width, min_votes, should_cancel,
        )
    else:
        require_memory(pixels * 6)
        votes = np.zeros((height, width, 6), dtype=np.uint8)
        for frame in samples:
            _check_cancel(should_cancel)
            channels = _sensor_channels(frame)
            is_uint16 = frame.dtype == np.uint16
            with frame_region(resolve_frame(frame, should_cancel=should_cancel)) as image:
                if image.ndim == 2:
                    image = image[..., None]
                for y in range(0, height, _DEFECT_TILE):
                    _check_cancel(should_cancel)
                    bottom = min(y + _DEFECT_TILE, height)
                    top, b_pad = _tile_bounds(y, bottom, halo, height, use_median7)
                    flags = _tile_outlier_flags(
                        image[top:b_pad, 0:width],
                        slice(y - top, bottom - top),
                        cols,
                        channels, color_channels,
                        is_uint16=is_uint16, use_median7=use_median7,
                    )
                    for bit in range(6):
                        votes[y:bottom, 0:width, bit] += (flags >> bit) & 1
            del image
        ch_hot = ((votes[..., 0] >= min_votes).astype(np.uint8)
                  | ((votes[..., 2] >= min_votes).astype(np.uint8) << 1)
                  | ((votes[..., 4] >= min_votes).astype(np.uint8) << 2))
        ch_cold = ((votes[..., 1] >= min_votes).astype(np.uint8)
                   | ((votes[..., 3] >= min_votes).astype(np.uint8) << 1)
                   | ((votes[..., 5] >= min_votes).astype(np.uint8) << 2))
        del votes
        filtered = _filter_dense_components(
            ch_hot, ch_cold, samples, height, width, min_votes, should_cancel,
        )

    if filtered is None:
        return None
    clean_all, clean_clusters, count = filtered
    clean_all.flags.writeable = False
    if clean_clusters is not None:
        clean_clusters.flags.writeable = False
    return SensorDefectMask(width, height, count / pixels, clean_all), clean_clusters, count


def _cluster_bboxes_for_sites(sites, votes, min_votes, height, width):
    """Find exterior-padded bounding boxes of any potential multi-pixel clusters."""
    # Scan all seeded sites in `sites` so Pass 2 captures every candidate
    # component's bounding box before final vote pruning.
    site_to_pos = {int(s): idx for idx, s in enumerate(sites)}
    visited = bytearray(sites.size)
    boxes = []
    for start_idx in range(sites.size):
        if visited[start_idx]:
            continue
        visited[start_idx] = 1
        stack = [start_idx]
        comp_len = 0
        min_r, max_r = height, -1
        min_c, max_c = width, -1
        while stack:
            cur = stack.pop()
            comp_len += 1
            r, c = divmod(int(sites[cur]), width)
            if r < min_r:
                min_r = r
            if r > max_r:
                max_r = r
            if c < min_c:
                min_c = c
            if c > max_c:
                max_c = c
            for dy, dx in _NEIGHBOR_OFFSETS:
                ny, nx = r + dy, c + dx
                if 0 <= ny < height and 0 <= nx < width:
                    nbr = site_to_pos.get(ny * width + nx)
                    if nbr is not None and not visited[nbr]:
                        visited[nbr] = 1
                        stack.append(nbr)
        if comp_len > 1:
            bw = max_c - min_c + 1
            bh = max_r - min_r + 1
            if bw <= _MAX_DEFECT_CLUSTER_SPAN and bh <= _MAX_DEFECT_CLUSTER_SPAN and comp_len <= _MAX_DEFECT_CLUSTER_AREA:
                boxes.append((max(0, min_r - 1), min(height, max_r + 2),
                              max(0, min_c - 1), min(width, max_c + 2)))
    return boxes


def _find_persistent_defects(frames, should_cancel):
    """Find same-channel isolated or compact Bayer-cluster outliers persisting across frames."""
    from core.frame_storage import capture_scratch, frame_region, run_with_scratch
    from core.resource_policy import require_memory
    from core.source_frames import frame_resolution_bytes, resolve_frame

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
    sparse_bytes = 24 * min(pixels, _SPARSE_DEFECT_LIMIT) + 128 * min(pixels, _DEFECT_BATCH)
    require_memory(pixels + max(40 * halo_pixels, sparse_bytes)
                   + max(frame_resolution_bytes(frame) for frame in samples))

    seeded = _accumulate_seed_votes(
        samples, seed_frames, height, width, color_channels, use_median7, should_cancel,
        return_nbr3=True,
    )
    if seeded is None:
        return _find_dense_defects(
            samples, height, width, color_channels, min_votes, use_median7, should_cancel,
        )
    sites, votes, seed_nbr3 = seeded
    if not sites.size:
        return None

    pre_sites = sites
    rest_count = sample_count - seed_frames
    cluster_boxes = _cluster_bboxes_for_sites(pre_sites, votes, min_votes, height, width)

    def _eval_one_rest(index):
        _check_cancel(should_cancel)
        frame = samples[index]
        channels = _sensor_channels(frame)
        is_u16 = frame.dtype == np.uint16
        with frame_region(resolve_frame(frame, should_cancel=should_cancel)) as image:
            if image.ndim == 2:
                image = image[..., None]
            flags = _eval_sites_flags(
                pre_sites, image, channels, color_channels, use_median7, should_cancel,
            )
            nbr3 = _eval_nbr3_flags(pre_sites, image, channels, color_channels, should_cancel)
            patches = {}
            for y0, y1, x0, x1 in cluster_boxes:
                patches[(y0, y1, x0, x1)] = image[y0:y1, x0:x1].copy()
        del image
        return flags, nbr3, patches, channels, is_u16

    rest_nbr3 = []
    rest_patches = []
    if rest_count > 0:
        workers = _defect_sample_workers(samples[seed_frames:], rest_count)
        if workers > 1:
            scratch = capture_scratch()
            with ThreadPoolExecutor(max_workers=workers, thread_name_prefix='openfocus-defect-eval') as pool:
                futures = [pool.submit(run_with_scratch, scratch, _eval_one_rest, i)
                           for i in range(seed_frames, sample_count)]
                try:
                    rest_results = []
                    for fut in futures:
                        _check_cancel(should_cancel)
                        rest_results.append(fut.result())
                finally:
                    for fut in futures:
                        fut.cancel()
        else:
            rest_results = [_eval_one_rest(i) for i in range(seed_frames, sample_count)]

        for flags, nbr3, patches, channels, is_u16 in rest_results:
            for bit in range(6):
                has_bit = (flags & (1 << bit)) != 0
                if np.any(has_bit):
                    votes[has_bit, bit] += 1
            rest_nbr3.append(nbr3)
            rest_patches.append((patches, channels, is_u16))

        reachable = votes.max(axis=1) >= min_votes
        if not np.any(reachable):
            return None
        if not np.all(reachable):
            sites = pre_sites[reachable]
            votes = votes[reachable]

    _check_cancel(should_cancel)
    filtered = _filter_sparse_components(
        sites, votes, samples, height, width, min_votes, should_cancel,
        pre_seed_nbr3=seed_nbr3,
        pre_rest_nbr3=rest_nbr3,
        pre_sites=pre_sites,
        pre_rest_patches=rest_patches,
        seed_frames=seed_frames,
    )
    if filtered is None:
        return None
    all_sites, iso_sites, clu_sites = filtered
    all_sites.flags.writeable = False
    iso_sites.flags.writeable = False
    clu_sites.flags.writeable = False
    return (all_sites, iso_sites, clu_sites), all_sites.size


def _outlier_bits(hot, cold, channels, color_channels):
    flags = np.zeros(hot.shape[:-1], dtype=np.uint8)
    for channel in range(channels):
        flags |= np.left_shift(hot[..., channel], 2 * channel, dtype=np.uint8)
        flags |= np.left_shift(cold[..., channel], 2 * channel + 1, dtype=np.uint8)
    if channels == 1 and color_channels == 3:
        flags *= 0b010101  # Grayscale provides the same evidence for all channels.
    return flags


def _neighbor_sites(rows, cols, height, width):
    for dy, dx in _NEIGHBOR_OFFSETS:
        y, x = rows + dy, cols + dx
        valid = (y >= 0) & (y < height) & (x >= 0) & (x < width)
        np.clip(y, 0, height - 1, out=y)
        np.clip(x, 0, width - 1, out=x)
        yield y, x, valid


def _repair_isolated_coords(rows, cols, source, output, height, width, channels, ceiling, should_cancel):
    """Replace 1x1 isolated defects using the vectorized median of valid 3x3 neighbors."""
    for start in range(0, rows.size, _DEFECT_BATCH):
        _check_cancel(should_cancel)
        br = rows[start : start + _DEFECT_BATCH]
        bc = cols[start : start + _DEFECT_BATCH]
        neighbors = np.empty((br.size, len(_NEIGHBOR_OFFSETS), channels), dtype=source.dtype)
        count = np.zeros(br.size, dtype=np.intp)
        for index, (y, x, valid) in enumerate(_neighbor_sites(br, bc, height, width)):
            pixels = source[y, x, :channels]
            neighbors[:, index] = np.where(valid[:, None], pixels, ceiling)
            count += valid
        neighbors.sort(axis=1)
        indices = np.arange(br.size, dtype=np.intp)
        lower = neighbors[indices, (count - 1) // 2].astype(np.float32)
        upper = neighbors[indices, count // 2]
        output[br, bc, :channels] = np.rint((lower + upper) * 0.5)


def _repair_persistent_sites(image, *, isolated_sites=None, cluster_sites=None,
                             cluster_bad_mask=None, isolated_mask=None, should_cancel=None):
    _check_cancel(should_cancel)
    height, width = image.shape[:2]
    channels = _sensor_channels(image)
    result = image.copy()
    source = image[..., None] if image.ndim == 2 else image
    output = result[..., None] if image.ndim == 2 else result
    ceiling = np.iinfo(image.dtype).max

    if isolated_sites is not None and isolated_sites.size:
        for start in range(0, isolated_sites.size, _DEFECT_BATCH):
            rows, cols = np.divmod(isolated_sites[start : start + _DEFECT_BATCH], width)
            _repair_isolated_coords(
                rows, cols, source, output, height, width, channels, ceiling, should_cancel,
            )

    if cluster_sites is not None and cluster_sites.size:
        bad = cluster_bad_mask
        for index, site in enumerate(cluster_sites):
            if index % 256 == 0:
                _check_cancel(should_cancel)
            row, col = divmod(int(site), width)
            y0, y1 = _inbounds_window(row, 3, height)
            x0, x1 = _inbounds_window(col, 3, width)
            good = (bad[y0:y1, x0:x1] == 0) if bad is not None else np.ones((y1 - y0, x1 - x0), dtype=bool)
            if bad is None:
                good[row - y0, col - x0] = False
            if np.any(good):
                neighbors = source[y0:y1, x0:x1, :channels][good]
                output[row, col, :channels] = np.rint(np.median(neighbors, axis=0)).astype(image.dtype)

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
                        y + iso_dy.astype(np.intp),
                        x + iso_dx.astype(np.intp),
                        source, output, height, width, channels, ceiling, should_cancel,
                    )
                for idx, (dy, dx) in enumerate(zip(clu_dy, clu_dx)):
                    if idx % 256 == 0:
                        _check_cancel(should_cancel)
                    row, col = y + int(dy), x + int(dx)
                    y0, y1 = _inbounds_window(row, 3, height)
                    x0, x1 = _inbounds_window(col, 3, width)
                    good = all_bad[y0:y1, x0:x1] == 0
                    if np.any(good):
                        neighbors = source[y0:y1, x0:x1, :channels][good]
                        output[row, col, :channels] = np.rint(np.median(neighbors, axis=0)).astype(image.dtype)

    _check_cancel(should_cancel)
    return result


def repair_persistent_defects(frames, should_cancel=None, *, return_report=False):
    """Repair recurring defects, optionally returning the sites actually used."""
    found = _find_persistent_defects(frames, should_cancel)
    if found is None:
        if return_report:
            height, width = frames[0].shape[:2] if len(frames) else (0, 0)
            return frames, DefectRepairReport(width, height, 0)
        return frames
    from core.resource_policy import require_memory
    from core.source_frames import process_frame

    height, width = frames[0].shape[:2]
    if isinstance(found[0], SensorDefectMask):
        all_mask, clu_mask, count = found
        workspace = _cleanup_temporary_bytes(frames[0], False)
        repair = partial(
            _repair_persistent_sites,
            isolated_mask=all_mask,
            cluster_bad_mask=clu_mask,
            should_cancel=should_cancel,
        )
        all_sites = None
    else:
        (all_sites, iso_sites, clu_sites), count = found
        clu_bad = None
        if clu_sites.size:
            require_memory(height * width)
            clu_bad = np.zeros((height, width), dtype=np.uint8)
            clu_bad.ravel()[all_sites] = 1
            clu_bad.flags.writeable = False
        workspace = min(all_sites.size, _DEFECT_BATCH) * 128
        repair = partial(
            _repair_persistent_sites,
            isolated_sites=iso_sites,
            cluster_sites=clu_sites,
            cluster_bad_mask=clu_bad,
            should_cancel=should_cancel,
        )
    require_memory(max(frame.nbytes for frame in frames) + workspace)
    repaired = [process_frame(frame, repair, should_cancel=should_cancel,
                              scratch_bytes=frame.nbytes + workspace) for frame in frames]
    if not return_report:
        return repaired
    if all_sites is None:
        require_memory((height * width + 7) // 8)
        packed = np.packbits(all_mask._pixels)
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
            # The high density is already visible at overview scale.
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


def cleanup_sensor_image(image, defect_mask_path=None, sensor_denoise=False,
                         cancel_callback=None):
    """Return a cleaned copy of an unsigned 8/16-bit image.

    ``defect_mask_path`` accepts a mask path or a previously loaded
    :class:`SensorDefectMask`. No processing returns the original image.
    ``cancel_callback``, when supplied, returns true to cancel processing.
    """
    _check_cancel(cancel_callback)
    if not defect_mask_path and not sensor_denoise:
        return image
    if not isinstance(image, np.ndarray):
        raise ValueError("Sensor cleanup requires an 8-bit or 16-bit unsigned image")
    color_channels = _sensor_channels(image)
    mask = (defect_mask_path if isinstance(defect_mask_path, SensorDefectMask)
            else load_sensor_defect_mask(defect_mask_path, cancel_callback)
            if defect_mask_path else None)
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
    # Alpha is preserved because sensor correction only writes color channels.
    source = image[..., None] if image.ndim == 2 else image
    output = result[..., None] if image.ndim == 2 else result
    if mask is not None:
        pixels = mask._pixels
        for y in range(0, height, 256):
            _check_cancel(cancel_callback)
            ys, xs = np.nonzero(pixels[y:y + 256, 0:width])
            for index, (dy, dx) in enumerate(zip(ys, xs)):
                if index % 256 == 0:
                    _check_cancel(cancel_callback)
                row, col = y + int(dy), int(dx)
                y0, y1 = max(0, row - 1), min(height, row + 2)
                x0, x1 = max(0, col - 1), min(width, col + 2)
                good = pixels[y0:y1, x0:x1] == 0
                if not np.any(good):
                    raise ValueError("A sensor defect has no unmasked neighbor in its 3x3 neighborhood")
                neighbors = source[y0:y1, x0:x1, :color_channels][good]
                output[row, col, :color_channels] = np.rint(np.median(neighbors, axis=0)).astype(image.dtype)
    if sensor_denoise:
        # Row bands carry a 1-pixel vertical halo and reuse bounded scratch buffers so
        # GaussianBlur matches the full-frame filter identically within ProcessBudget.
        threshold = np.float32(4.0 if image.dtype == np.uint8 else 1028.0)
        half = np.float32(0.5)
        band_rows = _denoise_band_rows(height, width)
        sub_rows = max(1, (band_rows + 1) // 2)
        max_band_h = min(height, band_rows + 2)
        band_buf = np.empty((max_band_h, width, color_channels), dtype=np.float32)
        blur_buf = np.empty((max_band_h, width, color_channels), dtype=np.float32)
        diff_buf = np.empty((sub_rows, width, color_channels), dtype=np.float32)
        cond_buf = np.empty((sub_rows, width, color_channels), dtype=bool)
        prev_row = None
        for y in range(0, height, band_rows):
            _check_cancel(cancel_callback)
            y1 = min(y + band_rows, height)
            cur_h = y1 - y
            top = max(y - 1, 0)
            bottom = min(y1 + 1, height)
            band_h = bottom - top
            band = band_buf[:band_h]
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
            blurred = blur_buf[:band_h]
            if color_channels == 1:
                cv2.GaussianBlur(band[:, :, 0], (3, 3), 0, dst=blurred[:, :, 0])
            else:
                cv2.GaussianBlur(band, (3, 3), 0, dst=blurred)
            region_full = band[y - top:y1 - top]
            average_full = blurred[y - top:y1 - top]
            for sy in range(0, cur_h, sub_rows):
                sy1 = min(cur_h, sy + sub_rows)
                sh = sy1 - sy
                region = region_full[sy:sy1]
                average = average_full[sy:sy1]
                work = diff_buf[:sh]
                cond = cond_buf[:sh]
                np.subtract(region, average, out=work)
                np.abs(work, out=work)
                np.less_equal(work, threshold, out=cond)
                np.add(region, average, out=work)
                work *= half
                np.copyto(work, region, where=~cond)
                np.rint(work, out=work)
                np.copyto(output[y + sy:y + sy1, :, :color_channels], work, casting='unsafe')
        del band_buf, blur_buf, diff_buf, cond_buf
    _check_cancel(cancel_callback)
    return result
