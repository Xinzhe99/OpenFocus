"""Streaming depth estimation returning a continuous frame index."""
import ctypes
from functools import lru_cache
import numpy as np
from core.frame_storage import create_transient_frame as create_frame
from core.frame_storage import frame_region
from fusion_methods._openfocus_execution import (
    execution_job, configure_rows, run_bands, cancellation_check,
)


@lru_cache(maxsize=1)
def _powf_function():
    for name in ('ucrtbase.dll', 'msvcrt.dll', 'libm.so.6', 'libSystem.B.dylib'):
        try:
            function = ctypes.CDLL(name).powf
            function.restype = ctypes.c_float
            function.argtypes = (ctypes.c_float, ctypes.c_float)
            return function
        except (OSError, AttributeError):
            continue
    return None


def _powf32(value, exponent):
    function = _powf_function()
    if function is None:
        return np.float32(np.power(np.float32(value), np.float32(exponent)))
    return np.float32(function(np.float32(value), np.float32(exponent)))


@lru_cache(maxsize=128)
def _weight(radius):
    r = np.float32(max(float(radius), 1e-6))
    half = np.float32(r / np.float32(3.0))
    exponent = np.float32(np.float32(1.0) / np.float32(half + half))
    value = np.float32(_powf32(np.float32(0.045999825), exponent) * np.float32(4096))
    weight = max(1, int(value)) & ~1
    return max(weight, 2)


def _validate_feather(feather):
    if isinstance(feather, (bool, np.bool_)) or not isinstance(feather, (int, np.integer)) or not 0 <= feather <= 10:
        raise ValueError('feather must be an integer between 0 and 10')


@lru_cache(maxsize=128)
def _snap_lut(feather=0):
    exponent = np.float32((np.float32(13) - np.float32(feather)) / np.float32(3))
    return np.array([int(np.float32(_powf32(np.float32(k) / np.float32(1024),
                                          exponent) * np.float32(1024)))
                     for k in range(1025)], dtype=np.int64)


@lru_cache(maxsize=128)
def _snap_lut_i32(feather=0):
    return np.ascontiguousarray(_snap_lut(feather), dtype=np.int32)


def _as_nd(arr):
    return None if arr is None else (arr if type(arr) is np.ndarray else arr.view(np.ndarray))


def _depth_native_hooks_default():
    import sys
    dk = sys.modules.get('fusion_methods._depth_kernel')
    if dk is not None:
        if not (dk.axis_block is getattr(dk, '_DEFAULT_AXIS_BLOCK', None)
                and dk._pack_rows_T is getattr(dk, '_DEFAULT_PACK_ROWS', None)
                and dk._unpack_rows_T is getattr(dk, '_DEFAULT_UNPACK_ROWS', None)):
            return False
    km = sys.modules.get('fusion_methods._openfocus_kernels')
    if km is not None:
        if km.gray_rows is not getattr(km, '_DEFAULT_GRAY_ROWS', None):
            return False
    dm = sys.modules.get('fusion_methods._openfocus_depth_rows')
    if dm is not None:
        for attr, def_attr in (
            ('activity_rows', '_DEFAULT_ACTIVITY_ROWS'),
            ('detail_rows', '_DEFAULT_DETAIL_ROWS'),
            ('smooth_detail_rows', '_DEFAULT_SMOOTH_DETAIL_ROWS'),
            ('initialize_detail_rows', '_DEFAULT_INITIALIZE_DETAIL_ROWS'),
            ('select_detail_rows', '_DEFAULT_SELECT_DETAIL_ROWS'),
            ('detail_confidence_rows', '_DEFAULT_DETAIL_CONFIDENCE_ROWS'),
            ('apply_detail_rows', '_DEFAULT_APPLY_DETAIL_ROWS'),
            ('initialize_activity_rows', '_DEFAULT_INITIALIZE_ACTIVITY_ROWS'),
            ('select_activity_rows', '_DEFAULT_SELECT_ACTIVITY_ROWS'),
            ('confidence_hist_rows', '_DEFAULT_CONFIDENCE_HIST_ROWS'),
            ('guide_rows', '_DEFAULT_GUIDE_ROWS'),
            ('snap_rows', '_DEFAULT_SNAP_ROWS'),
        ):
            if getattr(dm, attr, None) is not getattr(dm, def_attr, object()):
                return False
    rm = sys.modules.get('fusion_methods._openfocus_resample')
    if rm is not None:
        if not (rm._resample_rows is getattr(rm, '_DEFAULT_RESAMPLE_ROWS', None)
                and rm._fill_half_axis is getattr(rm, '_DEFAULT_FILL_HALF_AXIS', None)
                and rm._fill_linear_axis is getattr(rm, '_DEFAULT_FILL_LINEAR_AXIS', None)):
            return False
    return True


def _native_axis_plan_i32(native, source_length, target_length, linear=False):
    taps = 2 if linear else 8
    indices_i64 = np.zeros((target_length, taps), dtype=np.int64)
    weights = np.zeros((target_length, taps), dtype=np.float32)
    counts_i64 = np.empty(target_length, dtype=np.int64)
    if linear:
        native.of_fill_linear_axis(int(source_length), indices_i64, weights, counts_i64)
    else:
        native.of_fill_half_axis(int(source_length), indices_i64, weights, counts_i64)
    return (
        np.ascontiguousarray(indices_i64, dtype=np.int32),
        weights,
        np.ascontiguousarray(counts_i64, dtype=np.int32),
    )


def _fast_depth_map_half_native(
    native, frames, kernel_size, smoothing, feather, should_cancel,
    progress_callback, thread_count, return_codes, preserve_detail,
    gpu, device_callback, live_preview, cancel,
):
    from core.registration import _deferred_ecc_gpu
    from core.source_frames import resolve_frame, without_source_cache_growth
    from fusion_methods.openfocus_ab import _frame_pass_workers
    from fusion_methods._openfocus_execution import _current

    shape = frames[0].shape[:2]
    gh, gw = int(shape[0]), int(shape[1])
    if gh <= 0 or gw <= 0:
        raise ValueError('Gray source dimensions must be positive')
    hh, hw = max(1, gh // 2), max(1, gw // 2)

    workers = _frame_pass_workers(frames, None, 'openfocus_b', thread_count, activity_only=True)
    job = _current.get()
    n_threads = max(1, int(job.workers if (job is not None and job.row_mode) else workers))

    v_half = _native_axis_plan_i32(native, gh, hh, linear=False)
    h_half = _native_axis_plan_i32(native, gw, hw, linear=False)

    radius = max(1, int(kernel_size or 17) // 2)
    parameter = float(np.float64(radius) * np.float64(np.float32(0.075)))
    fine_parameter = np.float32(parameter * 0.5)
    coarse_parameter = np.float32(parameter * 2.0)
    extent = np.float32(max(hh, hw))
    fine_radius = np.float32(extent * fine_parameter / np.float32(100))
    coarse_radius = np.float32(extent * coarse_parameter / np.float32(100))
    r_fine = int(fine_radius) if fine_radius != 0 else 0
    q_fine = int(_weight(fine_radius)) if fine_radius != 0 else 0
    t_fine = (4096 - q_fine) >> 1 if fine_radius != 0 else 0
    r_coarse = int(coarse_radius) if coarse_radius != 0 else 0
    q_coarse = int(_weight(coarse_radius)) if coarse_radius != 0 else 0
    t_coarse = (4096 - q_coarse) >> 1 if coarse_radius != 0 else 0

    smooth = np.float32(np.float32(smoothing) * np.float32(0.75) * np.float32(0.03125))
    scale = np.float32(extent * smooth / np.float32(100))
    step = 65535 // (len(frames) - 1)
    count = len(frames)
    reciprocal = ((1 << 32) + count - 1) // count

    half_buf = np.empty((hh, hw), dtype=np.uint16)
    work_buf = np.empty((hh, hw), dtype=np.uint16)
    best = create_frame((hh, hw), np.uint16)
    depth = create_frame((hh, hw), np.uint16)
    votes = create_frame((hh, hw), np.uint16) if scale != 0 else None
    if preserve_detail:
        detail_buf = np.empty((hh, hw), dtype=np.uint16)
        detail_best = create_frame((hh, hw), np.uint16)
        detail_second = create_frame((hh, hw), np.uint16)
        detail_winner = create_frame((hh, hw), np.uint16)
    else:
        detail_buf = detail_best = detail_second = detail_winner = None

    best_nd = _as_nd(best)
    depth_nd = _as_nd(depth)
    votes_nd = _as_nd(votes)
    db_nd = _as_nd(detail_best)
    ds_nd = _as_nd(detail_second)
    dw_nd = _as_nd(detail_winner)

    warp = _deferred_ecc_gpu.get()
    for index in range(count):
        cancel()
        with without_source_cache_growth():
            token = _deferred_ecc_gpu.set(warp)
            try:
                pixels = resolve_frame(frames[index], should_cancel=should_cancel)
            finally:
                _deferred_ecc_gpu.reset(token)
        cancel()
        if pixels.shape[:2] != shape:
            raise ValueError('OpenFocus depth requires frames with matching shapes')
        if pixels.dtype not in (np.uint8, np.uint16) or pixels.ndim not in (2, 3):
            raise TypeError('Unsupported pixel format for native fast depth')
        src_scale = 256 if pixels.dtype == np.uint8 else 1
        first = index == 0
        det_target = (db_nd if first else detail_buf) if preserve_detail else None
        act_target = best_nd if first else work_buf
        with frame_region(pixels) as source:
            native.of_b_prepare_half_and_detail(
                _as_nd(source), half_buf, det_target,
                v_half[0], v_half[1], v_half[2],
                h_half[0], h_half[1], h_half[2],
                int(src_scale), n_threads,
            )
        del pixels
        cancel()
        native.of_b_activity_and_select(
            half_buf, act_target, det_target,
            best_nd, depth_nd, votes_nd,
            db_nd, ds_nd, dw_nd,
            int(q_fine), int(t_fine), int(r_fine),
            int(q_coarse), int(t_coarse), int(r_coarse),
            int(index * step), int(reciprocal),
            first, bool(preserve_detail), n_threads,
        )
        if live_preview is not None:
            live_preview.show_positions(depth, index, count, step * (count - 1))
        if progress_callback is not None:
            progress_callback(index, count)

    del half_buf, work_buf, detail_buf
    cancel()

    hist = np.zeros(65536, np.int64) if votes is not None else None
    if preserve_detail or votes is not None:
        native.of_depth_post_confidence_and_hist(
            best_nd, votes_nd, db_nd, ds_nd, hist, n_threads,
        )
    del detail_best, db_nd, votes, votes_nd
    cancel()

    if hist is not None:
        threshold = int(np.float32(np.float32(best_nd.size) * np.float32(0.009999999776482582)))
        lo = int(np.searchsorted(np.cumsum(hist), threshold)) if threshold else 0
        hi = (65535 - int(np.searchsorted(np.cumsum(hist[::-1]), threshold))
              if threshold else 65535)
        del hist
        positions = np.arange(4096, dtype=np.float64) * 65535.0 / 4095.0
        span = max(hi - lo, 1)
        guide_lut = np.ascontiguousarray(
            65535.0 * np.sqrt(np.clip((positions - lo) / span, 0, 1)), dtype=np.float32,
        )
        native.of_depth_guide_parallel(best_nd, guide_lut, n_threads)
        cancel()
        low = np.float32(extent * np.float32(smooth * np.float32(64)) / np.float32(100))
        tm = (4096 - _weight(scale)) >> 1
        tl = (4096 - _weight(low)) >> 1
        r_guide = int(scale)
        t_x = _axis_threads(hh * hw, 1, n_threads)
        t_y = _axis_threads(hh * hw, 0, n_threads)
        guided_tmp = np.empty((hh, hw), dtype=np.uint16)
        for _ in range(2):
            native.of_depth_axis_iir(depth_nd, best_nd, guided_tmp, 0, 0, tm, tl, r_guide, 1, t_x)
            cancel()
            native.of_depth_axis_iir(guided_tmp, best_nd, depth_nd, 0, 0, tm, tl, r_guide, 0, t_y)
            cancel()
        del guided_tmp
    del best, best_nd

    snap_lut = _snap_lut_i32(feather) if (step >> 1) else None
    if snap_lut is not None or preserve_detail:
        native.of_depth_snap_and_detail_parallel(
            depth_nd, snap_lut, int(step), ds_nd, dw_nd, n_threads,
        )
    del detail_second, detail_winner, ds_nd, dw_nd
    cancel()

    v_lin = _native_axis_plan_i32(native, hh, gh, linear=True)
    h_lin = _native_axis_plan_i32(native, hw, gw, linear=True)
    full_depth = create_frame((gh, gw), np.uint16)
    native.of_resample_u16_parallel(
        depth_nd, _as_nd(full_depth),
        v_lin[0], v_lin[1], v_lin[2],
        h_lin[0], h_lin[1], h_lin[2],
        n_threads,
    )
    del depth, depth_nd
    cancel()

    if device_callback is not None:
        from fusion_methods._openfocus_gpu import device_status
        device_callback(device_status(gpu))
    if return_codes:
        return full_depth
    result = create_frame(full_depth.shape, np.float32)
    inv_step = np.float32(step)
    def convert(start, stop):
        cancel()
        result[start:stop] = full_depth[start:stop].astype(np.float32) / inv_step
    run_bands(full_depth.shape[0], 128, convert,
              scratch_bytes=min(128, full_depth.shape[0]) * full_depth.shape[1] * 8)
    return result


# Rows advanced per native call in one 64-column strip. Each call takes the
# GIL for dispatch and a cancel check; 128-row calls (about 8k samples) made
# that the bottleneck with several workers. A 2048-row call still lasts only
# a fraction of a millisecond, so cancellation stays prompt.
_AXIS_BLOCK_ROWS = 2048

# Native recurrence threads wake a persistent pool. Below these per-thread
# plane sizes synchronization still outweighs the rows/columns they run.
_AXIS_COLUMN_PIXELS_PER_THREAD = 128 * 1024
_AXIS_COLUMN_SERIAL_PIXELS = 256 * 1024
_AXIS_ROW_PIXELS_PER_THREAD = 128 * 1024


def _axis_threads(pixels, axis, limit):
    """Native threads for one recurrence pass; results do not depend on it."""
    if axis:
        wanted = pixels // _AXIS_ROW_PIXELS_PER_THREAD
    elif pixels < _AXIS_COLUMN_SERIAL_PIXELS:
        wanted = 1
    else:
        wanted = pixels // _AXIS_COLUMN_PIXELS_PER_THREAD
    return max(1, min(int(limit), int(wanted)))


def _axis(src, guide, main, low, count, axis, cancel, allocate, *, output=None):
    import sys
    from core._native import load_native
    from fusion_methods._openfocus_execution import _current
    cancel = cancellation_check(cancel)

    src_arr = np.asarray(src)
    if type(src_arr) is not np.ndarray:
        src_arr = src_arr.view(np.ndarray)
    guide_arr = None if guide is None else np.asarray(guide)
    if guide_arr is not None and type(guide_arr) is not np.ndarray:
        guide_arr = guide_arr.view(np.ndarray)
    dk_mod = sys.modules.get('fusion_methods._depth_kernel')
    axis_is_default = (
        dk_mod is None
        or dk_mod.axis_block is getattr(dk_mod, '_DEFAULT_AXIS_BLOCK', dk_mod.axis_block)
    )
    native = load_native() if axis_is_default else None
    if (native is not None and hasattr(native, 'of_depth_axis_iir')
            and src_arr.ndim == 2 and src_arr.dtype == np.uint16 and src_arr.flags.c_contiguous
            and (guide_arr is None or (guide_arr.ndim == 2 and guide_arr.dtype == np.uint16
                                       and guide_arr.flags.c_contiguous))):
        h, w = src_arr.shape
        out_arr = allocate((h, w), np.uint16) if output is None else output
        out_pixels = np.asarray(out_arr)
        if type(out_pixels) is not np.ndarray:
            out_pixels = out_pixels.view(np.ndarray)
        if out_pixels.ndim == 2 and out_pixels.dtype == np.uint16 and out_pixels.flags.c_contiguous:
            q = t = tm = tl = 0
            if guide_arr is None:
                q = _weight(main)
                t = (4096 - q) >> 1
            else:
                tm = (4096 - _weight(main)) >> 1
                tl = (4096 - _weight(low)) >> 1
            job = _current.get()
            n_threads = job.workers if (job is not None and job.row_mode) else 1
            n_threads = _axis_threads(h * w, axis, n_threads)
            cancel()
            native.of_depth_axis_iir(src_arr, guide_arr, out_pixels, q, t, tm, tl,
                                     int(count), 1 if axis else 0, max(1, int(n_threads)))
            cancel()
            return out_arr

    from fusion_methods._depth_kernel import axis_block, _pack_rows_T, _unpack_rows_T
    src = src_arr
    guide = guide_arr
    if axis:
        orig_src = src
        orig_guide = guide
        src = src.T
        if guide is not None:
            guide = guide.T
    else:
        orig_src = None
        orig_guide = None
    h, w = src.shape
    count = max(1, min(int(count), h))
    # Pack horizontal strips into contiguous scratch so both recurrence sweeps
    # stay vectorizable and avoid cache-set thrashing on wide power-of-two rows.
    pack = bool(axis)
    if output is None:
        out = allocate((h, w), np.uint16)
    else:
        out = output.T if axis else output
    out_pixels = np.asarray(out)
    orig_out = out_pixels.T if axis else None
    fast_pack_src = bool(
        pack and orig_src is not None and orig_out is not None
        and orig_src.dtype == np.uint16 and orig_out.dtype == np.uint16
        and orig_src.flags.c_contiguous and orig_out.flags.c_contiguous
    )
    fast_pack_guide = bool(
        pack and orig_guide is not None
        and orig_guide.dtype == np.uint16 and orig_guide.flags.c_contiguous
    )
    q = t = tm = tl = 0
    if guide is None:
        q = _weight(main)
        t = (4096 - q) >> 1
    else:
        tm = (4096 - _weight(main)) >> 1
        tl = (4096 - _weight(low)) >> 1
    # Both recurrence directions stay ordered inside each independent strip.
    # Each worker reuses its history plane for all its assigned columns.
    def columns(left, right, workspace):
        first, packed_src, packed_guide, packed_out = workspace
        first = np.asarray(first)
        strip_cols = right - left
        if pack:
            source = np.asarray(packed_src)
            if fast_pack_src:
                _pack_rows_T(orig_src, source, left, right)
            else:
                source[:, :strip_cols] = src[:, left:right]
            if guide is not None:
                strip_guide = np.asarray(packed_guide)
                if fast_pack_guide:
                    _pack_rows_T(orig_guide, strip_guide, left, right)
                else:
                    strip_guide[:, :strip_cols] = guide[:, left:right]
                destination = np.asarray(packed_out)
            else:
                strip_guide = None
                destination = source
            begin, end = 0, strip_cols
        else:
            source, strip_guide, destination = src, guide, out_pixels
            begin, end = left, right
        initial = ((source[:count, begin:end].sum(axis=0, dtype=np.uint64) << 4)
                   // count)
        if strip_guide is None:
            initial *= t + q
        acc = (initial & 0xffffffff).astype(np.uint32)
        for start in range(0, h, _AXIS_BLOCK_ROWS):
            cancel()
            axis_block(source, strip_guide, first, destination, acc, q, t, tm, tl,
                       start, min(h, start + _AXIS_BLOCK_ROWS), begin, end, False)
        acc = first[-1, :end - begin].astype(np.uint32) << 4
        if strip_guide is None:
            acc *= t + q
        for stop in range(h, 0, -_AXIS_BLOCK_ROWS):
            cancel()
            axis_block(source, strip_guide, first, destination, acc, q, t, tm, tl,
                       max(0, stop - _AXIS_BLOCK_ROWS), stop, begin, end, True)
        if pack:
            if fast_pack_src:
                _unpack_rows_T(destination, orig_out, left, right)
            else:
                out_pixels[:, left:right] = destination[:, :strip_cols]

    strip_shape = h, min(w, 64)
    history_dtype = np.uint16 if guide is None else np.uint32
    packed_planes = (3 if guide is not None else 1) if pack else 0
    strip_bytes = h * strip_shape[1] * ((2 if guide is None else 4) + 2 * packed_planes)
    # The row planner admits this bounded workspace independently of the
    # transient-frame cap, which may already be full of long-lived planes.
    scratch = np.empty if allocate is create_frame else allocate
    run_bands(w, 64, columns,
              scratch_bytes=strip_bytes + count * strip_shape[1] * 8 + strip_shape[1] * 32,
              workspace=lambda: (scratch(strip_shape, history_dtype),
                                 scratch(strip_shape, np.uint16) if pack else None,
                                 scratch(strip_shape, np.uint16) if (pack and guide is not None) else None,
                                 scratch(strip_shape, np.uint16) if (pack and guide is not None) else None))
    return out.T if axis else out


def _rows(image, cancel):
    for start in range(0, image.shape[0], 128):
        cancel()
        yield slice(start, min(image.shape[0], start + 128))


def _mapped_cast(image, dtype, cancel, allocate):
    if image.dtype == dtype:
        return image
    result = allocate(image.shape, dtype)
    def cast(start, stop):
        cancel()
        result[start:stop] = image[start:stop]
    run_bands(image.shape[0], 128, cast)
    return result


def _filter(src, radius, cancel, guide=None, low=None, *, allocate=None, overwrite=False):
    low = radius if low is None else low
    allocate = create_frame if allocate is None else allocate
    # Code planes contain only final 16-bit values. Q12 state and guided
    # forward history remain uint32 inside _axis/axis_block.
    result = _mapped_cast(src, np.uint16, cancel, allocate)
    if radius == 0:
        return result
    if guide is None:
        output = result if overwrite else allocate(src.shape, np.uint16)
        _axis(result, None, radius, low, radius, 1, cancel, allocate, output=output)
        return _axis(output, None, radius, low, radius, 0, cancel, allocate, output=output)
    guide = _mapped_cast(guide, np.uint16, cancel, allocate)
    for axis in (1, 0):
        result = _axis(result, guide, radius, low, radius, axis, cancel, allocate)
    return result


def _activity_frames(frames, img_resize, kernel_size, thread_count, should_cancel,
                     *, half_resolution=False, preserve_detail=False, gpu=None):
    """Return ordered activity planes from the admitted source window."""
    from core.registration import _deferred_ecc_gpu
    from core.source_frames import resolve_frame, without_source_cache_growth
    from fusion_methods.openfocus_ab import (
        _check_cancel, _frame_pass_workers, _ordered_frame_results)
    from fusion_methods._openfocus_pixels import frame_gray_codes
    from fusion_methods._openfocus_depth_rows import activity_rows, detail_rows, smooth_detail_rows

    if not 2 <= len(frames) <= 65536:
        raise ValueError('OpenFocus depth requires between 2 and 65536 source frames')
    workers = _frame_pass_workers(frames, img_resize, 'openfocus_b', thread_count,
                                  activity_only=True)
    if gpu is not None and not gpu.failed:
        workers = 1
    warp = _deferred_ecc_gpu.get()
    shape = (frames[0].shape[:2] if img_resize is None
             else (int(img_resize[1]), int(img_resize[0])))
    axes = None
    if half_resolution:
        from fusion_methods._openfocus_resample import half_gray_axes
        axes = half_gray_axes(*shape)
    radius = max(1, int(kernel_size or 17) // 2)
    parameter = float(np.float64(radius) * np.float64(np.float32(0.075)))
    fine_parameter = np.float32(parameter * 0.5)
    coarse_parameter = np.float32(parameter * 2.0)

    def produce(index, cancelled):
        def cancel():
            _check_cancel(cancelled)

        # Activity workers inherit scratch alone. Lend the accelerator without
        # lending the owning job's native threads or its row executor.
        with without_source_cache_growth():
            token = _deferred_ecc_gpu.set(warp)
            try:
                pixels = resolve_frame(frames[index], should_cancel=cancelled)
            finally:
                _deferred_ecc_gpu.reset(token)
        with frame_region(pixels) as source:
            gray = frame_gray_codes(source, img_resize, cancelled, depth_color=True)
        del pixels
        if gray.shape != shape:
            raise ValueError('OpenFocus depth requires frames with matching shapes')
        detail = None
        if preserve_detail:
            from core._native import load_native
            from fusion_methods import _openfocus_resample as _resamp

            height, width = max(1, shape[0] // 2), max(1, shape[1] // 2)
            detail = create_frame((height, width), np.uint16)
            band = 64
            scratch_rows = min(height, band + 4)

            fuse_half = (
                half_resolution and axes is not None
                and _resamp._resample_rows is _resamp._DEFAULT_RESAMPLE_ROWS
                and gray.dtype == np.uint16 and gray.ndim == 2 and gray.strides[1] == 2
            )
            native = load_native() if fuse_half else None
            fuse_half = bool(native is not None and hasattr(native, 'of_resample_rows_u16'))

            if fuse_half:
                vertical, horizontal = axes
                half_out = create_frame((height, width), np.uint16)
                gray_nd = gray if type(gray) is np.ndarray else gray.view(np.ndarray)
                half_nd = half_out if type(half_out) is np.ndarray else half_out.view(np.ndarray)

                def measure_detail_and_half(start, stop, workspace):
                    cancel()
                    pooled, columns = workspace
                    first = max(0, start - 2)
                    last = min(height, stop + 2)
                    pooled = pooled[:last - first]
                    detail_rows(gray, pooled, first)
                    cancel()
                    smooth_detail_rows(pooled, detail[first:stop], start - first,
                                       stop - first, columns)
                    cancel()
                    native.of_resample_rows_u16(
                        gray_nd, half_nd,
                        vertical.indices, vertical.weights, vertical.counts,
                        horizontal.indices, horizontal.weights, horizontal.counts,
                        start, stop,
                    )

                run_bands(height, band, measure_detail_and_half,
                          scratch_bytes=width * (2 * scratch_rows + 8) + gray.shape[1] * 4,
                          workspace=lambda: (create_frame((scratch_rows, width), np.uint16),
                                             np.empty(width, np.int32)),
                          width=width)
                gray = half_out
            else:
                def measure_detail(start, stop, workspace):
                    cancel()
                    pooled, columns = workspace
                    # Reflect only at image boundaries. Interior bands include
                    # the two pooled rows needed on each side by the 5x5 mean.
                    first = max(0, start - 2)
                    last = min(height, stop + 2)
                    pooled = pooled[:last - first]
                    detail_rows(gray, pooled, first)
                    cancel()
                    smooth_detail_rows(pooled, detail[first:stop], start - first,
                                       stop - first, columns)

                run_bands(height, band, measure_detail,
                          scratch_bytes=width * (2 * scratch_rows + 4),
                          workspace=lambda: (create_frame((scratch_rows, width), np.uint16),
                                             np.empty(width, np.int32)),
                          width=width)
                if half_resolution:
                    gray = _resamp.half_gray(gray, cancelled, axes=axes)
        elif half_resolution:
            from fusion_methods._openfocus_resample import half_gray
            gray = half_gray(gray, cancelled, axes=axes)
        extent = np.float32(max(gray.shape))
        fine_radius = np.float32(extent * fine_parameter / np.float32(100))
        coarse_radius = np.float32(extent * coarse_parameter / np.float32(100))
        fine = _filter(gray, fine_radius, cancel)
        # The pointwise difference can replace the fine filter's result.
        diff = fine
        if gpu is not None and not gpu.failed:
            from fusion_methods._openfocus_gpu import GpuError, log_fallback
            for start in range(0, gray.shape[0], gpu.rows):
                cancel()
                stop = min(start + gpu.rows, gray.shape[0])
                if not gpu.failed:
                    gpu.acquire(cancelled)
                    try:
                        try:
                            gpu.activity(gray[start:stop], fine[start:stop], diff[start:stop])
                            gpu.used = True
                            continue
                        except GpuError as exc:
                            gpu.failed = True
                            log_fallback(exc)
                    finally:
                        gpu.release()
                activity_rows(gray, fine, diff, start, stop)
        else:
            def activity(start, stop):
                cancel()
                activity_rows(gray, fine, diff, start, stop)
            run_bands(gray.shape[0], 128, activity)
        del gray, fine
        activity = _filter(diff, coarse_radius, cancel, overwrite=True)
        return activity, detail

    return _ordered_frame_results(len(frames), produce, workers, should_cancel)


@execution_job
def depth_map(frames, img_resize, kernel_size, smoothing, should_cancel,
              progress_callback=None, thread_count=1, *, return_codes=False,
              half_resolution=False, preserve_detail=False, feather: int = 0,
              use_gpu=True, device_callback=None, _gpu=None, _live_preview=None):
    """Estimate depth with the specified integer feather, defaulting to F0."""
    _validate_feather(feather)
    from fusion_methods.openfocus_ab import _check_cancel

    if not 2 <= len(frames) <= 65536:
        raise ValueError('OpenFocus depth requires between 2 and 65536 source frames')
    if preserve_detail and not half_resolution:
        raise ValueError('Detail preservation requires half-resolution depth')
    algorithm = 'openfocus_c' if half_resolution else 'openfocus_b'
    configure_rows(frames, img_resize, algorithm, thread_count, should_cancel)

    def cancel():
        _check_cancel(should_cancel)
    gpu = _gpu
    if gpu is None and use_gpu:
        from fusion_methods._openfocus_gpu import Merge, GpuError, log_fallback
        width = frames[0].shape[1] if img_resize is None else int(img_resize[0])
        try:
            gpu = Merge(width, 1)
        except GpuError as exc:
            log_fallback(exc)
    if progress_callback is not None:
        callback = progress_callback
        reported = -1
        def progress_callback(index, total):
            nonlocal reported
            if index > reported:
                callback(index, total)
                reported = index

    if gpu is not None and half_resolution:
        from fusion_methods._openfocus_gpu import GpuError, log_fallback, device_status
        shape = (frames[0].shape[:2] if img_resize is None
                 else (int(img_resize[1]), int(img_resize[0])))
        try:
            full_depth_kwargs = {'live_preview': _live_preview}
            if not preserve_detail:
                full_depth_kwargs['preserve_detail'] = False
            accelerated = gpu.full_depth(frames, shape, img_resize, kernel_size,
                                         smoothing, feather, should_cancel,
                                         progress_callback, **full_depth_kwargs)
        except GpuError as exc:
            gpu.failed = True
            log_fallback(exc)
            accelerated = None
        if accelerated is not None:
            cancel()
            if device_callback is not None:
                device_callback(device_status(gpu))
            if return_codes:
                return accelerated
            step = 65535 // (len(frames) - 1)
            result = create_frame(accelerated.shape, np.float32)
            def convert_gpu(start, stop):
                cancel()
                result[start:stop] = accelerated[start:stop].astype(np.float32) / np.float32(step)
            run_bands(accelerated.shape[0], 128, convert_gpu,
                      scratch_bytes=min(128, accelerated.shape[0]) * accelerated.shape[1] * 8)
            return result


    smooth = np.float32(np.float32(smoothing) * np.float32(0.75) * np.float32(0.03125))
    if _depth_native_hooks_default():
        from core._native import load_native
        native = load_native()
    else:
        native = None

    if (native is not None and half_resolution and img_resize is None
            and (gpu is None or gpu.failed)
            and hasattr(native, 'of_b_prepare_half_and_detail')
            and all(getattr(f, 'dtype', None) in (np.uint8, np.uint16)
                    and getattr(f, 'ndim', 3) in (2, 3) for f in frames)):
        return _fast_depth_map_half_native(
            native, frames, kernel_size, smoothing, feather, should_cancel,
            progress_callback, thread_count, return_codes, preserve_detail,
            gpu, device_callback, _live_preview, cancel,
        )

    if not (native is not None and hasattr(native, 'of_depth_axis_iir')):
        from fusion_methods._depth_kernel import prepare_depth_kernel
        prepare_depth_kernel(guided=smooth != 0, should_cancel=should_cancel)

    from fusion_methods._openfocus_depth_rows import (
        apply_detail_rows, confidence_hist_rows, detail_confidence_rows,
        guide_rows, initialize_activity_rows, initialize_detail_rows, reciprocal32,
        select_activity_rows, select_detail_rows, snap_rows,
    )

    step = 65535 // (len(frames) - 1)
    reciprocal = reciprocal32(len(frames))
    best = depth = votes = None
    detail_best = detail_second = detail_winner = None
    produced = _activity_frames(frames, img_resize, kernel_size, thread_count,
                                should_cancel, half_resolution=half_resolution,
                                preserve_detail=preserve_detail, gpu=gpu)
    try:
        for index, (activity, detail) in produced:
            cancel()
            if best is None:
                best = activity
                depth = create_frame(activity.shape, np.uint16)
                extent = np.float32(max(depth.shape))
                # Activity votes are used only to build the smoothing guide.
                scale = np.float32(extent * smooth / np.float32(100))
                if scale != 0:
                    votes = create_frame(activity.shape, np.uint16)
                if preserve_detail:
                    detail_best = detail
                    detail_second = create_frame(detail.shape, np.uint16)
                    detail_winner = create_frame(detail.shape, np.uint16)
                if preserve_detail and detail.shape == activity.shape:
                    def initialize_both(start, stop):
                        cancel()
                        initialize_detail_rows(detail_second, detail_winner, start, stop)
                        initialize_activity_rows(activity, depth, votes, reciprocal,
                                                 start, stop)
                    run_bands(activity.shape[0], 128, initialize_both)
                else:
                    if preserve_detail:
                        def initialize_detail(start, stop):
                            cancel()
                            initialize_detail_rows(detail_second, detail_winner, start, stop)
                        run_bands(detail.shape[0], 128, initialize_detail)
                    def initialize(start, stop):
                        cancel()
                        initialize_activity_rows(activity, depth, votes, reciprocal,
                                                 start, stop)
                    run_bands(activity.shape[0], 128, initialize)
                if preserve_detail:
                    del detail
            else:
                if activity.shape != best.shape:
                    raise ValueError('OpenFocus depth requires frames with matching shapes')
                code = index * step
                if preserve_detail and detail.shape == activity.shape:
                    def select_both(start, stop):
                        cancel()
                        select_detail_rows(detail, detail_best, detail_second,
                                           detail_winner, code, start, stop)
                        select_activity_rows(activity, best, depth, votes, code,
                                             reciprocal, start, stop)
                    run_bands(activity.shape[0], 128, select_both)
                    del detail
                else:
                    if preserve_detail:
                        def select_detail(start, stop):
                            cancel()
                            select_detail_rows(detail, detail_best, detail_second,
                                               detail_winner, code, start, stop)
                        run_bands(detail.shape[0], 128, select_detail)
                        del detail
                    def select(start, stop):
                        cancel()
                        select_activity_rows(activity, best, depth, votes, code,
                                             reciprocal, start, stop)
                    run_bands(activity.shape[0], 128, select)
            if _live_preview is not None:
                _live_preview.show_positions(depth, index, len(frames), step * (len(frames) - 1))
            if progress_callback is not None:
                progress_callback(index, len(frames))
            del activity
    finally:
        produced.close()
    cancel()
    if preserve_detail:
        # Only replace low-frequency choices when the full-size signal has a
        # clear, strong winner; smoothing each score rejects isolated noise.
        def detail_confidence(start, stop):
            cancel()
            detail_confidence_rows(best, detail_best, detail_second, start, stop)
        run_bands(best.shape[0], 128, detail_confidence)
        del detail_best
    if votes is not None:
        hist = np.zeros(65536, np.int64)
        for rows in _rows(best, cancel):
            confidence_hist_rows(best, votes, hist, rows.start, rows.stop)
        del votes
        threshold = int(np.float32(np.float32(best.size) * np.float32(0.009999999776482582)))
        lo = int(np.searchsorted(np.cumsum(hist), threshold)) if threshold else 0
        hi = (65535 - int(np.searchsorted(np.cumsum(hist[::-1]), threshold))
              if threshold else 65535)
        positions = np.arange(4096, dtype=np.float64) * 65535.0 / 4095.0
        span = max(hi - lo, 1)
        guide_lut = (65535.0 * np.sqrt(np.clip((positions - lo) / span, 0, 1))).astype(np.float32)
        # Reuse the confidence plane for the pointwise guide transform.
        def make_guide(start, stop):
            cancel()
            guide_rows(best, guide_lut, start, stop)
        run_bands(best.shape[0], 128, make_guide)
        low = np.float32(extent * np.float32(smooth * np.float32(64)) / np.float32(100))
        for _ in range(2):
            depth = _filter(depth, scale, cancel, best, low)
    del best
    half = step >> 1
    if half:
        lut = _snap_lut(feather)
        def snap(start, stop):
            cancel()
            snap_rows(depth, lut, step, start, stop)
        run_bands(depth.shape[0], 128, snap)
    if preserve_detail:
        def apply_detail(start, stop):
            cancel()
            apply_detail_rows(depth, detail_second, detail_winner, start, stop)
        run_bands(depth.shape[0], 128, apply_detail)
        del detail_second, detail_winner
    if half_resolution:
        from fusion_methods._openfocus_resample import expand_depth
        shape = (frames[0].shape[:2] if img_resize is None
                 else (int(img_resize[1]), int(img_resize[0])))
        depth = expand_depth(depth, shape, should_cancel)
    if device_callback is not None:
        cancel()
        from fusion_methods._openfocus_gpu import device_status
        device_callback(device_status(gpu))
    if return_codes:
        return depth
    result = create_frame(depth.shape, np.float32)
    def convert(start, stop):
        cancel()
        result[start:stop] = depth[start:stop].astype(np.float32) / np.float32(step)
    run_bands(depth.shape[0], 128, convert,
              scratch_bytes=min(128, depth.shape[0]) * depth.shape[1] * 8)
    return result
