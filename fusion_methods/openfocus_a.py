"""OpenFocus A: Burt response with low-detail background blending."""
import contextvars
import math
import os

import cv2
import numpy as np

from core.frame_storage import (
    create_frame as create_disk_frame, create_transient_frame as create_frame,
    flush_mapped_frame, frame_region, is_mapped_frame,
)
from fusion_methods._cpu_common import monotonic_progress, resolve_uncached, try_gpu_fuse
from fusion_methods._openfocus_execution import configure_rows, execution_job, run_bands
from fusion_methods._openfocus_pixels import frame_codes, gray_codes, output_codes
from fusion_methods.openfocus_depth import _as_nd

_DEFAULT_BACKGROUND_RAM_LIMIT = 32 * 1024 * 1024
_BACKGROUND_RAM_LIMIT_BYTES = _DEFAULT_BACKGROUND_RAM_LIMIT
_A_BACKGROUND = 2
_pf_window_open = contextvars.ContextVar("openfocus_a_pf_window", default=False)

def _down2(gray, should_cancel, check_cancel):
    height, width = gray.shape
    result = create_frame(((height + 1) // 2, (width + 1) // 2), np.int32)
    left = 2 * np.arange(result.shape[1])
    right = np.minimum(left + 1, width - 1)

    def reduce_rows(start, stop):
        check_cancel(should_cancel)
        top = (2 * np.arange(start, stop))[:, None]
        bottom = np.minimum(top + 1, height - 1)
        result[start:stop] = (gray[top, left] + gray[top, right] + gray[bottom, left] + gray[bottom, right]) >> 2

    run_bands(result.shape[0], 128, reduce_rows, scratch_bytes=min(128, result.shape[0]) * result.shape[1] * 24)
    return result

def _expand_burt(gray, shape, should_cancel, check_cancel):
    result = create_frame(shape, np.float64)
    sx = (np.arange(shape[1], dtype=np.float64) + 0.5) / 2.0 - 0.5
    x0 = np.floor(sx).astype(np.int32)
    fx = sx - x0
    x1, x0 = np.clip(x0 + 1, 0, gray.shape[1] - 1), np.clip(x0, 0, gray.shape[1] - 1)

    def expand_rows(start, stop):
        check_cancel(should_cancel)
        sy = (np.arange(start, stop, dtype=np.float64) + 0.5) / 2.0 - 0.5
        y0 = np.floor(sy).astype(np.int32)
        fy = (sy - y0)[:, None]
        y1, y0 = np.clip(y0 + 1, 0, gray.shape[0] - 1)[:, None], np.clip(y0, 0, gray.shape[0] - 1)[:, None]
        result[start:stop] = (gray[y0, x0] * (1.0 - fx) + gray[y0, x1] * fx) * (1.0 - fy) + (gray[y1, x0] * (1.0 - fx) + gray[y1, x1] * fx) * fy

    run_bands(shape[0], 128, expand_rows, scratch_bytes=min(128, shape[0]) * shape[1] * 64)
    return result

def _response(code, radius, should_cancel, check_cancel, *, u8=False):
    gray = gray_codes(code, should_cancel, u8=u8)
    height, width = gray.shape
    response = create_frame((height, width), np.float64)
    response[...] = 0
    shapes, last_weight = _pyramid_plan(gray.shape, radius)
    for level in range(len(shapes) - 1):
        check_cancel(should_cancel)
        reduced = _down2(gray, should_cancel, check_cancel)
        laplacian = _expand_burt(reduced, gray.shape, should_cancel, check_cancel)

        def difference(start, stop, laplacian=laplacian):
            check_cancel(should_cancel)
            rows = slice(start, stop)
            np.subtract(gray[rows], laplacian[rows], out=laplacian[rows])
            np.abs(laplacian[rows], out=laplacian[rows])

        run_bands(gray.shape[0], 128, difference)
        if level == len(shapes) - 2 and last_weight != 2048:
            # Float fallback scales without Q11 rounding; integer/native/GPU paths round (v * w + 1024) >> 11.
            laplacian *= last_weight / 2048
        factor = 1 << level
        columns = np.arange(width) // factor

        def add_level(start, stop, laplacian=laplacian):
            check_cancel(should_cancel)
            response[start:stop] += laplacian[(np.arange(start, stop) // factor)[:, None], columns]

        run_bands(height, 128, add_level, scratch_bytes=min(128, height) * width * 8)
        gray = reduced
        del difference, add_level, laplacian
    run_bands(height, 128, lambda s, e: (check_cancel(should_cancel), np.minimum(response[s:e], 65535, out=response[s:e])))
    return response

def _pyramid_plan(shape, radius):
    """Weight only the extra octave. Q11 keeps a weighted Q4 sample in int32."""
    octaves = math.log2(max(1, radius))
    full = int(octaves) + 3
    fraction = round((octaves - int(octaves)) * 2048)
    shapes = [shape]
    for _ in range(full + bool(fraction)):
        h, w = shapes[-1]
        reduced = ((h + 1) // 2, (w + 1) // 2)
        shapes.append(reduced)
        if reduced == (1, 1):
            break
    return shapes, fraction if len(shapes) - 1 > full else 2048

def _hard_pyramid(gray, radius, should_cancel, check_cancel):
    from fusion_methods._openfocus_kernels import burt_laplacian_rows, down2_rows
    shapes, last_weight = _pyramid_plan(gray.shape, radius)
    lap_size = sum(h * w for h, w in shapes[1:-1])
    laplacians = create_frame((lap_size,), np.int32) if lap_size else np.empty(0, np.int32)
    offset, current = 0, gray
    for level, shape in enumerate(shapes[1:]):
        check_cancel(should_cancel)
        reduced = create_frame(shape, np.int32)
        run_bands(shape[0], 128, lambda s, e: (check_cancel(should_cancel), down2_rows(current, reduced, s, e)), width=shape[1])
        if level == 0:
            half_gray = reduced
        else:
            end = offset + current.size
            laplacian = laplacians[offset:end].reshape(current.shape)
            run_bands(current.shape[0], 128, lambda s, e: (check_cancel(should_cancel), burt_laplacian_rows(current, reduced, laplacian, s, e)), width=current.shape[1])
            if level == len(shapes) - 2 and last_weight != 2048:
                laplacian *= last_weight
                laplacian += 1024
                laplacian >>= 11
            offset = end
        current = reduced
    return half_gray, laplacians, len(shapes) - 1

def _a_smooth_radius(height, width, blend_smoothing):
    """Resolution-scaled box radius for the spatial smoothing of the response."""
    scale = max(1.0, max(height, width) / 2000.0)
    radius = int(round((1.5 + 1.5 * float(blend_smoothing)) * scale))
    return max(1, min(radius, max(1, min(height, width) // 4)))


def _a_iir_smooth_f32(score, radius):
    """In-place bidirectional separable exponential IIR smoothing of a float32 plane.

    Infinite-support analogue of the old box filter: each axis runs a forward
    then a backward exponential recursion with a = exp(-1 / max(1, radius)),
    mirroring the a_iir_h_f32 / a_iir_v_f32 GPU kernels operation for operation
    (horizontal pass before vertical pass).
    """
    a = np.float32(math.exp(-1.0 / max(1.0, float(radius))))
    b = np.float32(1.0 - float(a))
    height, width = score.shape
    transposed = np.ascontiguousarray(score.T)
    for x in range(1, width):
        transposed[x] = b * transposed[x] + a * transposed[x - 1]
    for x in range(width - 2, -1, -1):
        transposed[x] = b * transposed[x] + a * transposed[x + 1]
    score[...] = transposed.T
    del transposed
    for y in range(1, height):
        score[y] = b * score[y] + a * score[y - 1]
    for y in range(height - 2, -1, -1):
        score[y] = b * score[y] + a * score[y + 1]
    return score


def _a_gray_f32(frame):
    """Grayscale [0, 255] float32 plane mirroring the GPU gray kernels."""
    if frame.ndim == 2:
        return frame
    count = frame.shape[2]
    if count == 1:
        return frame[:, :, 0]
    gray = np.empty(frame.shape[:2], np.float32)
    channels = frame[:, :, :min(3, count)]
    np.add(channels[:, :, 0], channels[:, :, 1], out=gray)
    if count >= 3:
        gray += channels[:, :, 2]
    gray *= np.float32(1.0 / 3.0)
    return gray


def _a_down2_f32(gray):
    """Exact 2x2 box downsample with edge clamping, mirroring the GPU kernel."""
    height, width = gray.shape
    pad_y, pad_x = height & 1, width & 1
    src = np.pad(gray, ((0, pad_y), (0, pad_x)), mode='edge') if (pad_y or pad_x) else gray
    out = np.add(src[0::2, 0::2], src[0::2, 1::2], dtype=np.float32)
    out += src[1::2, 0::2]
    out += src[1::2, 1::2]
    out *= np.float32(0.25)
    return out


def _a_bilinear_up(plane, shape):
    """Portable center-aligned bilinear resample matching the native Weber kernel bit-for-bit."""
    height, width = shape
    if plane.shape == (height, width):
        return plane.copy()
    sh, sw = plane.shape
    sy = np.clip((np.arange(height, dtype=np.float64) + 0.5) * (sh / height) - 0.5, 0.0, sh - 1.0)
    sx = np.clip((np.arange(width, dtype=np.float64) + 0.5) * (sw / width) - 0.5, 0.0, sw - 1.0)
    y0 = np.floor(sy).astype(np.intp)
    x0 = np.floor(sx).astype(np.intp)
    y1, x1 = np.minimum(y0 + 1, sh - 1), np.minimum(x0 + 1, sw - 1)
    fy = (sy - y0).astype(np.float32)[:, None]
    fx = (sx - x0).astype(np.float32)[None, :]
    p00, p01 = plane[y0[:, None], x0[None, :]], plane[y0[:, None], x1[None, :]]
    p10, p11 = plane[y1[:, None], x0[None, :]], plane[y1[:, None], x1[None, :]]
    top = (p01 - p00) * fx + p00
    bottom = (p11 - p10) * fx + p10
    return (bottom - top) * fy + top


def _a_gamma_curve(blend_smoothing: float, size: int = 1000) -> np.ndarray:
    """Power-law relative-opacity weighting LUT with exponent (11 - smoothing)."""
    s = max(0.0, min(10.0, float(blend_smoothing)))
    exponent = 11.0 - s
    x = np.arange(size, dtype=np.float64) / float(size - 1)
    return np.power(x, exponent).astype(np.float32)


def _a_interp_curve(curve: np.ndarray, x: np.ndarray) -> np.ndarray:
    xf = np.clip(np.asarray(x, dtype=np.float32), np.float32(0.0), np.float32(1.0))
    last = curve.size - 1
    pos = xf * np.float32(last)
    ix = np.clip(pos.astype(np.int32), 0, last)
    ix1 = np.minimum(ix + 1, last)
    delta = pos - ix.astype(np.float32)
    return np.where(delta == np.float32(0.0), curve[ix],
                    (np.float32(1.0) - delta) * curve[ix] + delta * curve[ix1]).astype(np.float32)


def _a_gray16_from_f32(frame: np.ndarray, *, from_u8: bool = False) -> np.ndarray:
    """Convert float32 [0, 255] frame to equal-channel uint16 luminance."""
    scale = np.float32(256.0 if from_u8 else 257.0)
    arr = np.clip(np.rint(np.asarray(frame, dtype=np.float32) * scale), 0.0, 65535.0).astype(np.uint16)
    if arr.ndim == 2:
        return arr
    if arr.shape[2] == 1:
        return arr[:, :, 0]
    total = arr[:, :, 0].astype(np.uint32) + arr[:, :, 1].astype(np.uint32) + arr[:, :, 2].astype(np.uint32)
    return (total // np.uint32(3)).astype(np.uint16)


def _a_weber_gray16(frame, source_dtype, use_half=True):
    """Full-res uint16 gray plane matching the Weber C++ gray formulas."""
    frame = np.asarray(frame, dtype=np.float32)
    dtype = np.dtype(source_dtype) if source_dtype is not None else frame.dtype
    if dtype == np.uint8:
        raw = np.clip(np.rint(frame), 0.0, 255.0).astype(np.uint16)
        if raw.ndim == 2:
            return (raw.astype(np.uint32) << 8).astype(np.uint16)
        count = raw.shape[2]
        if count == 1:
            return (raw[:, :, 0].astype(np.uint32) << 8).astype(np.uint16)
        total = raw[:, :, 0].astype(np.uint32) + raw[:, :, 1].astype(np.uint32)
        if count == 2:
            return ((total // np.uint32(3)) * np.uint32(256)).astype(np.uint16)
        total += raw[:, :, 2].astype(np.uint32)
        if use_half:
            return (total * np.uint32(85)).astype(np.uint16)
        return ((total * np.uint32(256)) // np.uint32(3)).astype(np.uint16)
    if dtype == np.uint16:
        raw = np.clip(np.rint(frame * np.float32(257.0)), 0.0, 65535.0).astype(np.uint16)
        if raw.ndim == 2:
            return raw
        count = raw.shape[2]
        if count == 1:
            return raw[:, :, 0]
        total = raw[:, :, 0].astype(np.uint32) + raw[:, :, 1].astype(np.uint32)
        if count == 2:
            return (total // np.uint32(3)).astype(np.uint16)
        total += raw[:, :, 2].astype(np.uint32)
        if use_half:
            return ((total * np.uint32(85)) >> 8).astype(np.uint16)
        return (total // np.uint32(3)).astype(np.uint16)
    arr = np.clip(np.rint(frame * np.float32(257.0)), 0.0, 65535.0).astype(np.uint16)
    if arr.ndim == 2:
        return arr
    count = arr.shape[2]
    if count == 1:
        return arr[:, :, 0]
    total = arr[:, :, 0].astype(np.uint32) + arr[:, :, 1].astype(np.uint32)
    if count >= 3:
        total += arr[:, :, 2].astype(np.uint32)
    return (total // np.uint32(3)).astype(np.uint16)

def _a_q8_up(plane, shape):
    """Q8 corner-aligned bilinear upsample of a uint16 half-res opacity plane."""
    height, width = shape
    if plane.shape == (height, width):
        return plane.astype(np.float32)
    hh, hw = plane.shape
    ys = np.arange(height, dtype=np.float32) * np.float32(0.5)
    ys = np.minimum(ys, np.float32(hh) - np.float32(1.001))
    ys = np.maximum(ys, np.float32(0.0))
    iy = ys.astype(np.int32)
    iy1 = np.minimum(iy + 1, hh - 1)
    dy = ((ys - iy.astype(np.float32)) * np.float32(256.0)).astype(np.int32)
    idy = 256 - dy
    xs = np.arange(width, dtype=np.float32) * np.float32(0.5)
    xs = np.minimum(xs, np.float32(hw) - np.float32(1.001))
    xs = np.maximum(xs, np.float32(0.0))
    ix = xs.astype(np.int32)
    ix1 = np.minimum(ix + 1, hw - 1)
    dx = ((xs - ix.astype(np.float32)) * np.float32(256.0)).astype(np.int32)
    idx = 256 - dx
    out = np.empty((height, width), np.float32)

    def sample_rows(start, stop):
        rows = slice(start, stop)
        y0, y1 = iy[rows], iy1[rows]
        dyb, idyb = dy[rows], idy[rows]
        v00 = plane[y0[:, None], ix[None, :]].astype(np.int64)
        v01 = plane[y0[:, None], ix1[None, :]].astype(np.int64)
        v10 = plane[y1[:, None], ix[None, :]].astype(np.int64)
        v11 = plane[y1[:, None], ix1[None, :]].astype(np.int64)
        top = v00 * idx[None, :].astype(np.int64) + v01 * dx[None, :].astype(np.int64)
        bot = v10 * idx[None, :].astype(np.int64) + v11 * dx[None, :].astype(np.int64)
        out[rows] = (((top * idyb[:, None].astype(np.int64)) + (bot * dyb[:, None].astype(np.int64))) >> 16).astype(np.float32)

    for start in range(0, height, 128):
        sample_rows(start, min(start + 128, height))
    return out

def _weber_burt_response(gray, radius, blend_smoothing, should_cancel, check_cancel):
    """Single-scale normalized-difference opacity plane, sampled full-res float32."""
    from fusion_methods._openfocus_axes import half_gray_axes
    from fusion_methods._openfocus_depth_rows import activity_rows
    from fusion_methods._openfocus_resample import half_gray
    from fusion_methods.openfocus_depth import _filter

    def _cancel():
        check_cancel(should_cancel)

    if gray.dtype == np.uint16:
        gray16 = gray
    else:
        gray16 = np.clip(np.rint(np.asarray(gray, dtype=np.float32) * np.float32(257.0)), 0.0, 65535.0).astype(np.uint16)
    height, width = gray16.shape
    use_half = min(height, width) >= 2
    if use_half:
        gray_half = half_gray(gray16, should_cancel, axes=half_gray_axes(height, width))
    else:
        gray_half = gray16
    extent = np.float32(max(gray_half.shape))
    param = float(np.float64(max(1, int(radius))) * np.float64(np.float32(0.075)))
    fine_px = np.float32(extent * np.float32(param * 0.5) / np.float32(100.0))
    coarse_px = np.float32(extent * np.float32(param * 2.0) / np.float32(100.0))
    fine = _filter(gray_half, fine_px, _cancel)
    diff = create_frame(gray_half.shape, np.uint16)
    h = gray_half.shape[0]
    for start in range(0, h, 128):
        _cancel()
        activity_rows(gray_half, fine, diff, start, min(start + 128, h))
    del fine
    opacity = _filter(diff, coarse_px, _cancel, overwrite=True)
    if use_half:
        return _a_q8_up(opacity, gray16.shape)
    return opacity.astype(np.float32)

# Hook-safety baselines: the native path bypasses the Python kernel seams, so
# _weber_native dispatches only while these module-level symbols are pristine.
_ORIGINAL_RUN_BANDS = run_bands
_ORIGINAL_WEBER_BURT_RESPONSE = _weber_burt_response

def _peak_decode_bytes(frames):
    from core.source_frames import frame_resolution_bytes
    return max(frame_resolution_bytes(frame, metadata_only=True) for frame in frames)

def _ram_background_plane(shape, nbytes, decode_bytes, *, working_bytes=0):
    from core import resource_policy as policy
    from core.frame_storage import _try_ram_frame, ram_snapshot_bytes
    limit = _BACKGROUND_RAM_LIMIT_BYTES
    if limit != _DEFAULT_BACKGROUND_RAM_LIMIT and nbytes > limit:
        return None
    snapshot = policy.probe_memory()
    if nbytes + working_bytes + decode_bytes > policy.ram_ceiling(snapshot):
        return None
    try:
        if nbytes <= policy.frame_ram_budget(snapshot) - ram_snapshot_bytes():
            return _try_ram_frame(shape, np.float32)
        if limit == _DEFAULT_BACKGROUND_RAM_LIMIT and nbytes + decode_bytes <= policy.ram_budget(snapshot) // 2:
            return np.empty(shape, np.float32)
    except MemoryError:
        pass
    return None

def _selection_bytes(height, width, channels):
    return height * width * (2 * channels + 4)

def _hard_selection_factory(frames, frame):
    """RAM-or-disk factory for the float32 hard-mode selection planes.

    The planes stay resident until the weighted mean resolves, so they may
    only occupy RAM while the next frame's decode still fits under the RAM
    ceiling beside them; otherwise they spill to a disk frame.
    """
    from core import resource_policy as policy
    channels = 1 if frame.ndim == 2 else frame.shape[2]
    working_bytes = frame.shape[0] * frame.shape[1] * (8 + 4 * channels)
    if working_bytes + _peak_decode_bytes(frames) > policy.ram_ceiling(policy.probe_memory()):
        return create_disk_frame
    return create_frame

def _hard_preview_rgb(weight_sum, accum, u8_domain=False):
    """uint8 running weighted mean, matching the hard-mode finalization exit."""
    rgb = np.empty(accum.shape, np.uint8)

    def rows(start, stop):
        band = slice(start, stop)
        denominator = np.maximum(weight_sum[band], np.float32(1e-12))
        values = accum[band] / (denominator[:, :, None] if accum.ndim == 3 else denominator)
        if u8_domain:
            rgb[band] = ((np.clip(values, 0.0, 65535.0).astype(np.uint16)) >> 8).astype(np.uint8)
        else:
            rgb[band] = np.clip(np.rint(values), 0, 255).astype(np.uint8)

    run_bands(accum.shape[0], 128, rows,
              scratch_bytes=min(128, accum.shape[0]) * accum.shape[1] * (8 + 4 * accum.ndim + (2 * accum.ndim if u8_domain else 0)))
    return rgb

def _writeback_selection(*planes):
    if os.name != 'nt' or not any(is_mapped_frame(plane) for plane in planes):
        return
    from core import resource_policy as policy
    if policy._detected_ram_ceiling(policy.probe_memory()) < 256 * 1024 * 1024:
        for plane in planes:
            flush_mapped_frame(plane)

def _weber_native(frames):
    """Native module when every frame streams through the C++ Weber kernels as-is."""
    if (run_bands is not _ORIGINAL_RUN_BANDS
            or _weber_burt_response is not _ORIGINAL_WEBER_BURT_RESPONSE):
        return None
    from core._native import load_native
    native = load_native()
    if native is None or not (hasattr(native, 'of_a_weber_process_frame')
                              and hasattr(native, 'of_a_weber_finalize')):
        return None
    for frame in frames:
        ndim = len(frame.shape)
        if ndim not in (2, 3) or (ndim == 3 and frame.shape[2] not in (1, 3, 4)) \
                or frame.dtype not in (np.uint8, np.uint16, np.float32):
            return None
    return native

def _try_native_hard_a(frames, radius, band, n_threads, decode_peak,
                       should_cancel, progress_callback, live_preview, device_callback):
    from core._native import load_native
    from core.source_frames import SOURCE_CACHE
    from fusion_methods.openfocus_ab import _check_cancel

    native = load_native()
    shape = frames[0].shape
    if native is None or len(shape) not in (2, 3):
        return None
    height, width = shape[:2]
    channels = 1 if len(shape) == 2 else shape[2]
    shapes, last_weight = _pyramid_plan((height, width), radius)
    levels, (half_height, half_width), lap_size = len(shapes) - 1, shapes[1], sum(h * w for h, w in shapes[1:-1])
    h1, w1 = shapes[2] if levels > 1 else (1, 1)
    coarse_size, band_count = max(1, 2 * h1 * w1), (height + band - 1) // band
    row_workers = min(n_threads, band_count) if height * width >= 512 * 512 else 1
    row_bytes = width * (2 * min(band, height) + 6) + (4 * (16 * half_width + 26) if levels >= 6 else 0)
    working_bytes = (_selection_bytes(height, width, channels)
                     + 4 * (half_height * half_width + max(1, lap_size) + coarse_size + band_count)
                     + row_workers * row_bytes)
    background = _ram_background_plane((height, width, channels + 2), height * width * (channels + 2) * 4, decode_peak, working_bytes=working_bytes)
    if background is None:
        return None

    output, best = create_frame(shape, np.uint16), create_frame((height, width), np.int32)
    half_gray, lap_alloc = np.empty(shapes[1], np.int32), np.empty((max(1, lap_size),), np.int32)
    coarse_scratch, band_state_arr = np.empty((coarse_size,), np.int32), np.full((band_count,), _A_BACKGROUND, dtype=np.int32)
    out_nd, best_nd, bg_nd = _as_nd(output), _as_nd(best), _as_nd(background)

    # Reserve the consumer's current frame separately from in-flight decodes.
    pf_slots, pf_gen = 0, None
    if row_workers >= 3 and not _pf_window_open.get():
        from core import resource_policy as policy
        from core.multi_focus_fusion import memory_budget_bytes
        from core.raw_proxy import raw_decode_openmp_scope
        from core.registration import deferred_warp_threads
        from core.source_frames import ProcessedFrame, SourceFrame, source_tiff_workers
        from fusion_methods import _frame_prefetch

        pending = [i for i, frame in enumerate(frames) if isinstance(frame, (SourceFrame, ProcessedFrame))]
        if len(pending) >= 3 and not _frame_prefetch._row_parallel_warp(frames):
            frame_bytes = max(frames[i].nbytes for i in pending)
            slots = _frame_prefetch.prefetch_window(
                host_budget=min(memory_budget_bytes(), policy.ram_ceiling(policy.probe_memory())),
                host_staging=working_bytes + background.nbytes + frame_bytes,
                frame_bytes=decode_peak + frame_bytes, count=len(pending), max_slots=2, thread_count=n_threads)
            if slots >= 2:
                pf_slots = slots

                def prepare(index, cancelled):
                    with deferred_warp_threads(1), source_tiff_workers(1), raw_decode_openmp_scope(1):
                        return resolve_uncached(frames[index], should_cancel=cancelled)

                pf_gen = _frame_prefetch._iter_prefetched_indices(
                    pending, prepare, slots=slots, should_cancel=should_cancel)
    pf_consumer_threads = n_threads - pf_slots
    pf_token = _pf_window_open.set(True) if pf_gen is not None else None

    try:
        for index, source in enumerate(frames):
            _check_cancel(should_cancel)
            if pf_gen is not None and isinstance(source, (SourceFrame, ProcessedFrame)):
                frame = next(pf_gen)[1]
            else:
                frame = resolve_uncached(source, should_cancel=should_cancel)
            _check_cancel(should_cancel)
            if frame.shape != output.shape:
                raise ValueError("OpenFocus A requires frames with matching shapes")
            with frame_region(frame) as pixels:
                native.of_a_process_frame(_as_nd(pixels), half_gray, lap_alloc[:lap_size], coarse_scratch,
                                          levels, last_weight, best_nd, out_nd, bg_nd, band_state_arr,
                                          int(band), 256 if frame.dtype == np.uint8 else 1, bool(index == 0), int(pf_consumer_threads))
            del frame, pixels
            if live_preview is not None:
                _check_cancel(should_cancel)
                if not live_preview.show_rgb(output, index, len(frames)):
                    live_preview.update_best(best, index, len(frames))
            _writeback_selection(best, output)
            if progress_callback is not None:
                progress_callback(index + 1, len(frames))
            _check_cancel(should_cancel)
    finally:
        if pf_gen is not None:
            pf_gen.close()
        if pf_token is not None:
            _pf_window_open.reset(pf_token)
        del half_gray, lap_alloc, coarse_scratch
    if bool((band_state_arr == _A_BACKGROUND).any()):
        native.of_a_blend_background_parallel(out_nd, best_nd, bg_nd, band_state_arr, int(band), int(pf_consumer_threads))
        _writeback_selection(output)
    del best, best_nd, background, bg_nd, band_state_arr, out_nd
    SOURCE_CACHE.clear()
    result = output_codes(output, frames, should_cancel, e37=True)
    if device_callback is not None:
        device_callback('CPU')
    return result

@execution_job
def openfocus_a_impl(input_source, img_resize=None, kernel_size: int = 17, thread_count: int = None,
                     blend_smoothing: float = 4.0, blend_mode: str = 'hard', soft_gamma: float = 1.0,
                     feather_theta: float = 0.9, should_cancel=None, progress_callback=None,
                     use_gpu: bool = True, device_callback=None, *, live_preview=None,
                     device_ingest=None, device_epilogue=None):
    """Fuse with the Weber-normalized Burt-pyramid focus response."""
    from core.source_frames import without_source_cache_growth, without_storing_resolved_frames
    from fusion_methods import openfocus_ab
    from fusion_methods.openfocus_ab import _check_cancel, _collect_images, _frame_pass_workers, _ordered_frame_results

    frames = _collect_images(input_source, normalize=False, should_cancel=should_cancel)
    configure_rows(frames, img_resize, 'openfocus_a', thread_count, should_cancel)
    radius, hard = max(1, int(kernel_size) // 2), blend_mode not in ('soft', 'feather')
    progress_callback = monotonic_progress(progress_callback)
    if hard and use_gpu:
        from fusion_methods._openfocus_gpu_a import GpuA
        kw = {'live_preview': live_preview} if live_preview is not None else {}
        if device_ingest is not None:
            kw['device_ingest'] = device_ingest
        if device_epilogue is not None:
            kw['device_epilogue'] = device_epilogue
        if (gpu_res := try_gpu_fuse(GpuA, frames, img_resize, radius, should_cancel, progress_callback,
                                    device_callback=device_callback, blend_smoothing=blend_smoothing,
                                    **kw)) is not None:
            return gpu_res
    from fusion_methods._gpu_ingest_helper import require_streaming_device_path
    require_streaming_device_path(device_ingest, False, 'OpenFocus A')

    workers = _frame_pass_workers(frames, img_resize, 'openfocus_a', thread_count)
    if progress_callback is not None:
        progress_callback(0, len(frames))
    _check_cancel(should_cancel)

    soft, feather, _soft_gamma = blend_mode == 'soft', blend_mode == 'feather', float(soft_gamma)
    native = _weber_native(frames) if hard else None
    if (hard and not feather and not soft and native is not None
            and hasattr(native, 'of_fuse_openfocus_a_tiff_ring')
            and live_preview is None and img_resize is None):
        from core.source_frames import SOURCE_CACHE
        from fusion_methods._openfocus_execution import _current
        from fusion_methods._cpp_tiff_ring import extract_tiff_ring_plan, run_tiff_ring
        ring_plan = extract_tiff_ring_plan(frames, frames[0].shape)
        if ring_plan is not None:
            output = create_frame((ring_plan.out_h, ring_plan.out_w, 3),
                                  np.uint8 if ring_plan.dtype == np.uint8 else np.float32)
            job = _current.get()
            n_threads = job.workers if (job is not None and job.row_mode) else 1
            _check_cancel(should_cancel)
            if run_tiff_ring(
                native, 'of_fuse_openfocus_a_tiff_ring', ring_plan, output, n_threads,
                int(radius), float(blend_smoothing),
                progress_callback=progress_callback, should_cancel=should_cancel,
            ):
                _check_cancel(should_cancel)
                _writeback_selection(output)
                SOURCE_CACHE.clear()
                if device_callback is not None:
                    device_callback('CPU')
                return output
            del output

    is_8bit = all(getattr(frame, 'dtype', None) == np.uint8 for frame in frames)

    def produce_response(index, cancelled):
        source = frames[index]
        with without_source_cache_growth(), without_storing_resolved_frames():
            code = frame_codes(source, img_resize, cancelled)
        return _response(code, radius, cancelled, _check_cancel, u8=source.dtype == np.uint8)

    def produce_hard(index, cancelled):
        source = frames[index]
        with without_source_cache_growth(), without_storing_resolved_frames():
            frame = openfocus_ab._prepare_frame(source, img_resize, cancelled)
        use_half = min(frame.shape[0], frame.shape[1]) >= 2
        gray16 = _a_weber_gray16(frame, getattr(source, 'dtype', None), use_half)
        return frame, _weber_burt_response(gray16, radius, blend_smoothing, cancelled, _check_cancel)

    def produce(index, cancelled):
        source = frames[index]
        with without_source_cache_growth(), without_storing_resolved_frames():
            code = frame_codes(source, img_resize, cancelled)
        response = _response(code, radius, cancelled, _check_cancel, u8=source.dtype == np.uint8)
        with without_source_cache_growth(), without_storing_resolved_frames():
            return openfocus_ab._prepare_frame(source, img_resize, cancelled), response

    def prepare(index, cancelled):
        with without_source_cache_growth(), without_storing_resolved_frames():
            return openfocus_ab._prepare_frame(frames[index], img_resize, cancelled)

    def produce_raw(index, cancelled):
        """Raw-dtype frame for the C++ Weber kernels; the score slot stays empty."""
        source = frames[index]
        frame = resolve_uncached(source, should_cancel=cancelled)
        if img_resize is not None:
            w, h = img_resize
            frame = cv2.resize(frame, (int(w), int(h)), interpolation=cv2.INTER_AREA)
        return frame, None

    total_steps, step, output = len(frames) * (2 if feather else 1), 0, None
    producer = produce_raw if native is not None else produce_hard if hard else produce if soft else produce_response
    produced = _ordered_frame_results(len(frames), producer, workers, should_cancel)
    weber_ws = native.of_a_weber_workspace() if native is not None and hasattr(native, 'of_a_weber_workspace') else None

    def _tick():
        nonlocal step
        step += 1
        if progress_callback is not None:
            progress_callback(step, total_steps)

    def _accumulate_frames(source_iter, prep_fn, row_fn):
        accumulated = height = width = None
        for index, item in source_iter:
            _check_cancel(should_cancel)
            frame, payload = prep_fn(index, item)
            del item
            if accumulated is None:
                accumulated = np.zeros(frame.shape, np.float32)
                height, width = accumulated.shape[:2]
            run_bands(height, 128, lambda s, e, _idx=index, _f=frame, _p=payload, _acc=accumulated: (
                _check_cancel(should_cancel), row_fn(_idx, _f, _p, s, e, _acc)),
                scratch_bytes=min(128, height) * width * 64)
            del frame, payload
            _tick()
        return accumulated

    try:
        if feather:
            i1 = i2 = v1 = v2 = None
            for index, response in produced:
                _check_cancel(should_cancel)
                if i1 is None:
                    i1, v1, i2, v2 = np.full(response.shape, index, np.int32), response.copy(), None, np.full_like(response, -np.inf)
                    i2 = i1.copy()
                else:
                    def select_top_two(start, stop):
                        _check_cancel(should_cancel)
                        rows = slice(start, stop)
                        a, b, ia, r = v1[rows], v2[rows], i1[rows], response[rows]
                        take1 = r > a
                        np.copyto(v2[rows], a, where=take1)
                        np.copyto(i2[rows], ia, where=take1)
                        np.copyto(v1[rows], r, where=take1)
                        np.copyto(i1[rows], np.full(r.shape, index, np.int32), where=take1)
                        take2 = (~take1) & (r > b)
                        np.copyto(v2[rows], r, where=take2)
                        np.copyto(i2[rows], np.full(r.shape, index, np.int32), where=take2)

                    run_bands(response.shape[0], 128, select_top_two, scratch_bytes=min(128, response.shape[0]) * response.shape[1] * 8)
                if live_preview is not None:
                    live_preview.show_positions(i1, index, len(frames), len(frames) - 1)
                del response
                _tick()
            _check_cancel(should_cancel)
            produced.close()
            blend2 = np.where(v1 > 0, v2 / np.where(v1 > 0, v1, 1.0), 0.0) >= float(feather_theta)
            produced = _ordered_frame_results(len(frames), prepare, workers, should_cancel)

            def _feather_step(index, frame, _p, s, e, acc):
                rows = slice(s, e)
                b2 = blend2[rows, :, None] if frame.ndim == 3 else blend2[rows]
                is1 = (i1[rows] == index)[:, :, None] if frame.ndim == 3 else (i1[rows] == index)
                is2 = b2 & ((i2[rows] == index)[:, :, None] if frame.ndim == 3 else (i2[rows] == index))
                acc[rows] += np.where(is1, 1.0 - 0.5 * b2, 0.0) * frame[rows] + np.where(is2, 0.5, 0.0) * frame[rows]

            output = _accumulate_frames(produced, lambda _idx, frame: (frame, None), _feather_step)
        elif soft:
            def _soft_band(start, stop, frame, response, first):
                _check_cancel(should_cancel)
                rows = slice(start, stop)
                floor = np.asarray(1e-12, dtype=response.dtype)
                lr = np.log(np.maximum(response[rows], floor))
                if first:
                    np.copyto(log_max[rows], lr)
                    np.copyto(output[rows], frame[rows], casting='unsafe')
                    return
                cur_max = log_max[rows]
                new_max = np.maximum(cur_max, lr)
                rescale = np.exp(_soft_gamma * (cur_max - new_max))
                w = np.exp(_soft_gamma * (lr - new_max))
                denom[rows] = denom[rows] * rescale + w
                if frame.ndim == 3:
                    output[rows] *= rescale[:, :, None]
                    output[rows] += w[:, :, None] * frame[rows]
                else:
                    output[rows] *= rescale
                    output[rows] += w * frame[rows]
                np.copyto(cur_max, new_max)

            log_max = denom = None
            for index, (frame, response) in produced:
                _check_cancel(should_cancel)
                first_frame = log_max is None
                if first_frame:
                    log_max = np.empty_like(response)
                    denom = np.ones_like(response)
                    output = np.empty(frame.shape, np.float32)
                run_bands(
                    response.shape[0], 128,
                    lambda s, e, _f=frame, _r=response, _first=first_frame: _soft_band(s, e, _f, _r, _first),
                    scratch_bytes=min(128, response.shape[0]) * response.shape[1] * (8 if first_frame else 32),
                )
                if live_preview is not None:
                    live_preview.update_best(log_max, index, len(frames))
                del frame, response
                _tick()
            _check_cancel(should_cancel)
            produced.close()
            if output is not None and denom is not None:
                def _norm_soft(start, stop):
                    _check_cancel(should_cancel)
                    d = np.where(denom[start:stop] > 0, denom[start:stop], np.asarray(1.0, dtype=denom.dtype))
                    output[start:stop] /= (d[:, :, None] if output.ndim == 3 else d)

                run_bands(output.shape[0], 128, _norm_soft,
                          scratch_bytes=min(128, output.shape[0]) * output.shape[1] * 8)
                del _norm_soft
            del log_max, denom
        else:
            gamma_lut = _a_gamma_curve(blend_smoothing)

            def accumulate(start, stop, frame, score, first):
                _check_cancel(should_cancel)
                rows = slice(start, stop)
                current, weights, values = max_score[rows], weight_sum[rows], accum[rows]
                cur = score[rows]
                pixels = frame[rows]
                if is_8bit:
                    pixels = pixels * np.float32(256.0)
                if first:
                    np.copyto(current, cur)
                    weights[...] = np.float32(1.0)
                    np.copyto(values, pixels)
                    return
                weaker = cur < current
                ratio_w = np.zeros_like(cur)
                np.divide(cur, current, out=ratio_w, where=weaker & (current > 0))
                w_weaker = _a_interp_curve(gamma_lut, ratio_w)
                ratio_s = np.zeros_like(cur)
                np.divide(current, cur, out=ratio_s, where=(~weaker) & (cur > 0))
                decay_s = np.where(cur == 0, np.float32(1.0), _a_interp_curve(gamma_lut, ratio_s))
                scale = np.where(weaker, np.float32(1.0), decay_s)
                weight = np.where(weaker, w_weaker, np.float32(1.0))
                weights *= scale
                weights += weight
                if frame.ndim == 3:
                    values *= scale[:, :, None]
                    values += weight[:, :, None] * pixels
                else:
                    values *= scale
                    values += weight * pixels
                np.maximum(current, cur, out=current)

            max_score = weight_sum = accum = None
            for index, (frame, score) in produced:
                _check_cancel(should_cancel)
                if max_score is None:
                    factory = _hard_selection_factory(frames, frame)
                    max_score = factory(frame.shape[:2], np.float32)
                    weight_sum = factory(frame.shape[:2], np.float32)
                    accum = factory(frame.shape, np.float32)
                if frame.shape != accum.shape:
                    raise ValueError("OpenFocus A requires frames with matching shapes")
                if native is not None:
                    native.of_a_weber_process_frame(np.ascontiguousarray(frame), _as_nd(max_score),
                                                    _as_nd(weight_sum), _as_nd(accum), int(radius),
                                                    float(blend_smoothing), bool(index == 0),
                                                    int(thread_count or 0), weber_ws,
                                                    u8_domain=bool(is_8bit))
                else:
                    run_bands(frame.shape[0], 128, lambda s, e, _f=frame, _sc=score, _first=(index == 0): accumulate(s, e, _f, _sc, _first),
                              scratch_bytes=min(128, frame.shape[0]) * frame.shape[1] * (32 + (4 * (frame.shape[2] if frame.ndim == 3 else 1) if is_8bit else 0)))
                if live_preview is not None:
                    _check_cancel(should_cancel)
                    if live_preview.ready() and live_preview.publishes_rgb:
                        published = live_preview.show_rgb(_hard_preview_rgb(weight_sum, accum, u8_domain=is_8bit), index, len(frames))
                    else:
                        published = False
                    if not published:
                        live_preview.update_best(max_score, index, len(frames))
                del frame, score
                _writeback_selection(max_score, weight_sum, accum)
                if progress_callback is not None:
                    progress_callback(index + 1, len(frames))
                _check_cancel(should_cancel)
    finally:
        if weber_ws is not None:
            weber_ws.release()
        produced.close()

    _check_cancel(should_cancel)
    if hard:
        from core.source_frames import SOURCE_CACHE

        result = create_frame(accum.shape, np.uint8 if is_8bit else np.float32)
        if native is not None:
            native.of_a_weber_finalize(_as_nd(accum), _as_nd(weight_sum), _as_nd(result),
                                       int(thread_count or 0), u8_domain=bool(is_8bit))
        else:
            def finalize(start, stop):
                _check_cancel(should_cancel)
                rows = slice(start, stop)
                denominator = np.maximum(weight_sum[rows], np.float32(1e-12))
                values = accum[rows] / (denominator[:, :, None] if accum.ndim == 3 else denominator)
                if is_8bit:
                    result[rows] = ((np.clip(values, 0.0, 65535.0).astype(np.uint16)) >> 8).astype(np.uint8)
                else:
                    result[rows] = np.clip(values, 0.0, 255.0)

            run_bands(accum.shape[0], 128, finalize,
                      scratch_bytes=min(128, accum.shape[0]) * accum.shape[1] * (8 + 4 * accum.ndim + (2 * accum.ndim if is_8bit else 0)))
        _writeback_selection(result)
        del max_score, weight_sum, accum
        SOURCE_CACHE.clear()
    else:
        np.clip(output, 0, 255, out=output)
        if all(frame.dtype == np.uint8 for frame in frames):
            result = create_frame(output.shape, np.uint8)

            def _copy_u8(s, e):
                _check_cancel(should_cancel)
                result[s:e] = output[s:e]

            run_bands(output.shape[0], 128, _copy_u8)
        else:
            result = output
    if device_callback is not None:
        device_callback('CPU')
    return result
