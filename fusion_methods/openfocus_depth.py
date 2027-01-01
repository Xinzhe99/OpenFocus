"""Streaming depth estimation returning a continuous frame index."""
import ctypes
from functools import lru_cache
import sys

import numpy as np

from core.frame_storage import create_transient_frame as create_frame, frame_region
from fusion_methods._cpu_common import monotonic_progress
from fusion_methods._openfocus_execution import cancellation_check, configure_rows, execution_job, run_bands

_AXIS_BLOCK_ROWS = 2048
_AXIS_COLUMN_PIXELS_PER_THREAD = 128 * 1024
_AXIS_COLUMN_SERIAL_PIXELS = 256 * 1024
_AXIS_ROW_PIXELS_PER_THREAD = 128 * 1024

_DEPTH_HOOKS = (
    ('fusion_methods._depth_kernel', (
        ('axis_block', '_DEFAULT_AXIS_BLOCK'),
        ('_pack_rows_T', '_DEFAULT_PACK_ROWS'),
        ('_unpack_rows_T', '_DEFAULT_UNPACK_ROWS'),
    )),
    ('fusion_methods._openfocus_kernels', (('gray_rows', '_DEFAULT_GRAY_ROWS'),)),
    ('fusion_methods._openfocus_depth_rows', tuple(
        (name, f'_DEFAULT_{name.upper()}') for name in (
            'activity_rows', 'detail_rows', 'smooth_detail_rows',
            'initialize_detail_rows', 'select_detail_rows', 'detail_confidence_rows',
            'apply_detail_rows', 'initialize_activity_rows', 'select_activity_rows',
            'confidence_hist_rows', 'guide_rows', 'snap_rows',
        )
    )),
    ('fusion_methods._openfocus_resample', (
        ('_resample_rows', '_DEFAULT_RESAMPLE_ROWS'),
    )),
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
    return max(max(1, int(value)) & ~1, 2)


def _validate_feather(feather):
    if isinstance(feather, (bool, np.bool_)) or not isinstance(feather, (int, np.integer)) or not 0 <= feather <= 10:
        raise ValueError('feather must be an integer between 0 and 10')


@lru_cache(maxsize=128)
def _snap_lut(feather=0):
    exponent = np.float32((np.float32(13) - np.float32(feather)) / np.float32(3))
    return np.array([int(np.float32(_powf32(np.float32(k) / np.float32(1024), exponent) * np.float32(1024)))
                     for k in range(1025)], dtype=np.int64)


@lru_cache(maxsize=128)
def _snap_lut_i32(feather=0):
    return np.ascontiguousarray(_snap_lut(feather), dtype=np.int32)


def _as_nd(arr):
    return None if arr is None else (arr if type(arr) is np.ndarray else arr.view(np.ndarray))


def _depth_native_hooks_default():
    for mod_name, pairs in _DEPTH_HOOKS:
        mod = sys.modules.get(mod_name)
        if mod is not None and any(getattr(mod, attr, None) is not getattr(mod, def_attr, object())
                                   for attr, def_attr in pairs):
            return False
    return True


def _native_axis_plan_i32(source_length, target_length, linear=False):
    from fusion_methods._openfocus_axes import _axis_plan
    plan = _axis_plan(source_length, target_length, linear)
    return plan.indices.astype(np.int32), plan.weights, plan.counts.astype(np.int32)


def _codes_to_depth(codes, step, cancel):
    result = create_frame(codes.shape, np.float32)
    inv_step = np.float32(step)

    def convert(start, stop):
        cancel()
        result[start:stop] = codes[start:stop].astype(np.float32) / inv_step

    run_bands(codes.shape[0], 128, convert, scratch_bytes=min(128, codes.shape[0]) * codes.shape[1] * 8)
    return result


def _finish_depth_output(depth_codes, step, cancel, gpu, device_callback, return_codes, background=None):
    if background is not None:
        depth_codes = background.apply(depth_codes, step, cancel)
        if background.surfaces is not None:
            depth_codes = background.surfaces.repair(depth_codes, step, cancel)
    if device_callback is not None:
        cancel()
        from fusion_methods._openfocus_gpu import device_status
        device_callback(device_status(gpu))
    return depth_codes if return_codes else _codes_to_depth(depth_codes, step, cancel)


def _resolve_with_warp(frame, warp, should_cancel):
    from core.registration import _deferred_ecc_gpu
    from core.source_frames import resolve_frame, without_source_cache_growth
    with without_source_cache_growth():
        token = _deferred_ecc_gpu.set(warp)
        try:
            return resolve_frame(frame, should_cancel=should_cancel)
        finally:
            _deferred_ecc_gpu.reset(token)


OPENFOCUS_B_HALF_DEPTH_MIN_PIXELS = 0


def openfocus_b_use_half_depth(height: int, width: int, img_resize=None) -> bool:
    """Use half-resolution focus estimation whenever both axes support 2x decimation."""
    if img_resize is not None:
        return min(int(img_resize[0]), int(img_resize[1])) >= 2
    return min(int(height), int(width)) >= 2


def _build_guide_lut(hist, size):
    threshold = int(np.float32(np.float32(size) * np.float32(0.009999999776482582)))
    lo = int(np.searchsorted(np.cumsum(hist), threshold)) if threshold else 0
    hi = (65535 - int(np.searchsorted(np.cumsum(hist[::-1]), threshold))) if threshold else 65535
    positions = np.arange(4096, dtype=np.float64) * 65535.0 / 4095.0
    span = max(hi - lo, 1)
    return np.ascontiguousarray(65535.0 * np.sqrt(np.clip((positions - lo) / span, 0, 1)), dtype=np.float32)


def _depth_radii(kernel_size):
    radius = max(1, int(kernel_size or 17) // 2)
    parameter = float(np.float64(radius) * np.float64(np.float32(0.075)))
    return np.float32(parameter * 0.5), np.float32(parameter * 2.0)


def _smooth_param(smoothing):
    return np.float32(np.float32(smoothing) * np.float32(0.75) * np.float32(0.03125))


def _radius_iir_params(extent, param):
    r = np.float32(extent * param / np.float32(100))
    if r == 0:
        return 0, 0, 0
    q = int(_weight(r))
    return int(r), q, (4096 - q) >> 1


def _fast_depth_map_half_native(
    native, frames, kernel_size, smoothing, feather, should_cancel,
    progress_callback, thread_count, return_codes, preserve_detail,
    gpu, device_callback, live_preview, cancel, background=None,
):
    from core.registration import _deferred_ecc_gpu
    from fusion_methods._openfocus_execution import _current
    from fusion_methods.openfocus_ab import _frame_pass_workers

    shape = frames[0].shape[:2]
    gh, gw = int(shape[0]), int(shape[1])
    if gh <= 0 or gw <= 0:
        raise ValueError('Gray source dimensions must be positive')
    hh, hw = max(1, gh // 2), max(1, gw // 2)
    workers = _frame_pass_workers(frames, None, 'openfocus_b', thread_count, activity_only=True)
    job = _current.get()
    n_threads = max(1, int(job.workers if (job is not None and job.row_mode) else workers))
    v_half = _native_axis_plan_i32(gh, hh)
    h_half = _native_axis_plan_i32(gw, hw)

    fine_parameter, coarse_parameter = _depth_radii(kernel_size)
    extent = np.float32(max(hh, hw))
    r_fine, q_fine, t_fine = _radius_iir_params(extent, fine_parameter)
    r_coarse, q_coarse, t_coarse = _radius_iir_params(extent, coarse_parameter)
    smooth = _smooth_param(smoothing)
    scale = np.float32(extent * smooth / np.float32(100))
    count = len(frames)
    step = 65535 // (count - 1)
    reciprocal = ((1 << 32) + count - 1) // count

    work_buf = np.empty((hh, hw), dtype=np.uint16)
    best, depth = create_frame((hh, hw), np.uint16), create_frame((hh, hw), np.uint16)
    votes = create_frame((hh, hw), np.uint16) if scale != 0 else None
    detail_best = create_frame((hh, hw), np.uint16) if preserve_detail else None
    detail_second = create_frame((hh, hw), np.uint16) if preserve_detail else None
    detail_winner = create_frame((hh, hw), np.uint16) if preserve_detail else None

    best_nd, depth_nd, votes_nd = _as_nd(best), _as_nd(depth), _as_nd(votes)
    db_nd, ds_nd, dw_nd = _as_nd(detail_best), _as_nd(detail_second), _as_nd(detail_winner)
    warp = _deferred_ecc_gpu.get()

    from core import resource_policy, source_frames
    from core.multi_focus_fusion import memory_budget_bytes
    from fusion_methods import _frame_prefetch

    half_plane_bytes = hh * hw * 2
    per_frame_bytes = (
        max(source_frames.frame_resolution_bytes(f, metadata_only=True) for f in frames)
        + (2 if preserve_detail else 1) * half_plane_bytes
        + (background.measure_bytes if background is not None else 0)
    )
    fixed_host = (
        work_buf.nbytes + best.nbytes + depth.nbytes
        + (votes.nbytes if votes is not None else 0)
        + ((detail_best.nbytes + detail_second.nbytes + detail_winner.nbytes) if preserve_detail else 0)
        + (background.nbytes if background is not None else 0)
    )
    if background is not None:
        background.begin()
    host_budget = min(memory_budget_bytes(), resource_policy.ram_ceiling(resource_policy.probe_memory()))
    slots = 0
    if n_threads >= 2 and count >= 2 and warp is None and not _frame_prefetch._row_parallel_warp(frames):
        slots = _frame_prefetch.prefetch_window(
            host_budget, fixed_host, per_frame_bytes, count,
            max_slots=8 if n_threads >= 20 else min(4, max(2, n_threads // 4)), thread_count=thread_count,
        )
    prep_threads = max(1, n_threads // max(1, min(slots, 4))) if slots > 0 else n_threads

    if slots > 0:
        def _prepare_depth_item(_pos, frame, cancelled):
            pixels = _resolve_with_warp(frame, warp, cancelled)
            if cancelled is not None and cancelled():
                from core.registration import RegistrationCancelled
                raise RegistrationCancelled()
            if pixels.shape[:2] != shape:
                raise ValueError('OpenFocus depth requires frames with matching shapes')
            if pixels.dtype not in (np.uint8, np.uint16) or pixels.ndim not in (2, 3):
                raise TypeError('Unsupported pixel format for native fast depth')
            src_scale = 256 if pixels.dtype == np.uint8 else 1
            h_out = np.empty((hh, hw), dtype=np.uint16)
            d_out = np.empty((hh, hw), dtype=np.uint16) if preserve_detail else None
            with frame_region(pixels) as source:
                native.of_b_prepare_half_and_detail(
                    _as_nd(source), h_out, d_out, *v_half, *h_half, int(src_scale), prep_threads)
            del pixels, source
            if background is not None:
                background.measure(_pos, h_out)
            return h_out, d_out

        prepared_stream = _frame_prefetch._iter_prefetched_pool(
            frames, _prepare_depth_item, slots=slots, max_workers=slots,
            should_cancel=should_cancel, item_bytes=per_frame_bytes,
        )
        try:
            for index, (_frame, (half_out, det_out)) in enumerate(prepared_stream):
                cancel()
                first = index == 0
                if first and preserve_detail:
                    db_nd[...] = det_out
                    det_target = db_nd
                else:
                    det_target = det_out
                native.of_b_activity_and_select(
                    half_out, best_nd if first else work_buf, det_target, best_nd, depth_nd, votes_nd,
                    db_nd, ds_nd, dw_nd, int(q_fine), int(t_fine), int(r_fine),
                    int(q_coarse), int(t_coarse), int(r_coarse), int(index * step), int(reciprocal),
                    first, bool(preserve_detail), n_threads)
                del half_out, det_out
                if live_preview is not None:
                    live_preview.show_positions(depth, index, count, step * (count - 1))
                if progress_callback is not None:
                    progress_callback(index, count)
        finally:
            prepared_stream.close()
    else:
        half_buf = np.empty((hh, hw), dtype=np.uint16)
        detail_buf = np.empty((hh, hw), dtype=np.uint16) if preserve_detail else None
        for index in range(count):
            cancel()
            first = index == 0
            det_target = (db_nd if first else detail_buf) if preserve_detail else None
            pixels = _resolve_with_warp(frames[index], warp, should_cancel)
            cancel()
            if pixels.shape[:2] != shape:
                raise ValueError('OpenFocus depth requires frames with matching shapes')
            if pixels.dtype not in (np.uint8, np.uint16) or pixels.ndim not in (2, 3):
                raise TypeError('Unsupported pixel format for native fast depth')
            src_scale = 256 if pixels.dtype == np.uint8 else 1
            with frame_region(pixels) as source:
                native.of_b_prepare_half_and_detail(
                    _as_nd(source), half_buf, det_target, *v_half, *h_half, int(src_scale), n_threads)
            del pixels, source
            cancel()
            if background is not None:
                background.measure(index, half_buf)
            native.of_b_activity_and_select(
                half_buf, best_nd if first else work_buf, det_target, best_nd, depth_nd, votes_nd,
                db_nd, ds_nd, dw_nd, int(q_fine), int(t_fine), int(r_fine),
                int(q_coarse), int(t_coarse), int(r_coarse), int(index * step), int(reciprocal),
                first, bool(preserve_detail), n_threads)
            if live_preview is not None:
                live_preview.show_positions(depth, index, count, step * (count - 1))
            if progress_callback is not None:
                progress_callback(index, count)
        del half_buf, detail_buf

    del work_buf
    cancel()
    hist = np.zeros(65536, np.int64) if votes is not None else None
    if preserve_detail or votes is not None:
        native.of_depth_post_confidence_and_hist(best_nd, votes_nd, db_nd, ds_nd, hist, n_threads)
    del detail_best, db_nd, votes, votes_nd
    cancel()
    if hist is not None:
        guide_lut = _build_guide_lut(hist, best_nd.size)
        del hist
        native.of_depth_guide_parallel(best_nd, guide_lut, n_threads)
        cancel()
        low = np.float32(extent * np.float32(smooth * np.float32(64)) / np.float32(100))
        tm, tl, r_guide = (4096 - _weight(scale)) >> 1, (4096 - _weight(low)) >> 1, int(scale)
        t_x, t_y = _axis_threads(hh * hw, 1, n_threads), _axis_threads(hh * hw, 0, n_threads)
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
        native.of_depth_snap_and_detail_parallel(depth_nd, snap_lut, int(step), ds_nd, dw_nd, n_threads)
    del detail_second, detail_winner, ds_nd, dw_nd
    cancel()
    full_depth = create_frame((gh, gw), np.uint16)
    native.of_resample_u16_parallel(
        depth_nd, _as_nd(full_depth), *_native_axis_plan_i32(hh, gh, linear=True),
        *_native_axis_plan_i32(hw, gw, linear=True), n_threads)
    del depth, depth_nd
    return _finish_depth_output(full_depth, step, cancel, gpu, device_callback, return_codes, background)


def _axis_threads(pixels, axis, limit):
    """Native threads for one recurrence pass; results do not depend on it."""
    if axis:
        wanted = pixels // _AXIS_ROW_PIXELS_PER_THREAD
    elif pixels < _AXIS_COLUMN_SERIAL_PIXELS:
        wanted = 1
    else:
        wanted = pixels // _AXIS_COLUMN_PIXELS_PER_THREAD
    return max(1, min(int(limit), int(wanted)))


def _iir_coeffs(has_guide, main, low):
    if not has_guide:
        q = _weight(main)
        return q, (4096 - q) >> 1, 0, 0
    return 0, 0, (4096 - _weight(main)) >> 1, (4096 - _weight(low)) >> 1


def _axis(src, guide, main, low, count, axis, cancel, allocate, *, output=None):
    from core._native import load_native
    from fusion_methods._openfocus_execution import _current
    cancel = cancellation_check(cancel)
    src_arr = _as_nd(np.asarray(src))
    guide_arr = _as_nd(None if guide is None else np.asarray(guide))
    dk_mod = sys.modules.get('fusion_methods._depth_kernel')
    axis_is_default = (dk_mod is None or dk_mod.axis_block is getattr(dk_mod, '_DEFAULT_AXIS_BLOCK', dk_mod.axis_block))
    native = load_native() if axis_is_default else None
    if (native is not None and hasattr(native, 'of_depth_axis_iir')
            and src_arr.ndim == 2 and src_arr.dtype == np.uint16 and src_arr.flags.c_contiguous
            and (guide_arr is None or (guide_arr.ndim == 2 and guide_arr.dtype == np.uint16 and guide_arr.flags.c_contiguous))):
        h, w = src_arr.shape
        out_arr = allocate((h, w), np.uint16) if output is None else output
        out_pixels = _as_nd(np.asarray(out_arr))
        if out_pixels.ndim == 2 and out_pixels.dtype == np.uint16 and out_pixels.flags.c_contiguous:
            q, t, tm, tl = _iir_coeffs(guide_arr is not None, main, low)
            job = _current.get()
            n_threads = _axis_threads(h * w, axis, job.workers if (job is not None and job.row_mode) else 1)
            cancel()
            native.of_depth_axis_iir(src_arr, guide_arr, out_pixels, q, t, tm, tl,
                                     int(count), 1 if axis else 0, max(1, int(n_threads)))
            cancel()
            return out_arr

    from fusion_methods._depth_kernel import _pack_rows_T, _unpack_rows_T, axis_block
    src, guide = (src_arr.T, None if guide_arr is None else guide_arr.T) if axis else (src_arr, guide_arr)
    orig_src, orig_guide = (src_arr, guide_arr) if axis else (None, None)
    h, w = src.shape
    count = max(1, min(int(count), h))
    pack = bool(axis)
    out = allocate((h, w), np.uint16) if output is None else (output.T if axis else output)
    out_pixels = np.asarray(out)
    orig_out = out_pixels.T if axis else None
    fast_pack_src = bool(pack and orig_src is not None and orig_out is not None
                         and orig_src.dtype == np.uint16 and orig_out.dtype == np.uint16
                         and orig_src.flags.c_contiguous and orig_out.flags.c_contiguous)
    fast_pack_guide = bool(pack and orig_guide is not None and orig_guide.dtype == np.uint16 and orig_guide.flags.c_contiguous)
    q, t, tm, tl = _iir_coeffs(guide is not None, main, low)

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
                strip_guide, destination = None, source
            begin, end = 0, strip_cols
        else:
            source, strip_guide, destination, begin, end = src, guide, out_pixels, left, right
        initial = (source[:count, begin:end].sum(axis=0, dtype=np.uint64) << 4) // count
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
    scratch = np.empty if allocate is create_frame else allocate
    run_bands(w, 64, columns,
              scratch_bytes=(h * strip_shape[1] * ((2 if guide is None else 4) + 2 * ((3 if guide is not None else 1) if pack else 0))
                             + count * strip_shape[1] * 8 + strip_shape[1] * 32),
              workspace=lambda: (scratch(strip_shape, np.uint16 if guide is None else np.uint32),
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
                     *, half_resolution=False, preserve_detail=False, gpu=None, background=None):
    """Return ordered activity planes from the admitted source window."""
    from core.registration import _deferred_ecc_gpu
    from fusion_methods._openfocus_depth_rows import activity_rows, detail_rows, smooth_detail_rows
    from fusion_methods._openfocus_pixels import frame_gray_codes
    from fusion_methods.openfocus_ab import _check_cancel, _frame_pass_workers, _ordered_frame_results

    if not 2 <= len(frames) <= 65536:
        raise ValueError('OpenFocus depth requires between 2 and 65536 source frames')
    workers = _frame_pass_workers(frames, img_resize, 'openfocus_b', thread_count, activity_only=True)
    if gpu is not None and not gpu.failed:
        workers = 1
    warp = _deferred_ecc_gpu.get()
    shape = frames[0].shape[:2] if img_resize is None else (int(img_resize[1]), int(img_resize[0]))
    axes = None
    if half_resolution:
        from fusion_methods._openfocus_axes import half_gray_axes
        axes = half_gray_axes(*shape)
    fine_parameter, coarse_parameter = _depth_radii(kernel_size)

    def produce(index, cancelled):
        def cancel():
            _check_cancel(cancelled)

        pixels = _resolve_with_warp(frames[index], warp, cancelled)
        with frame_region(pixels) as source:
            gray = frame_gray_codes(source, img_resize, cancelled, depth_color=True)
        del pixels
        if gray.shape != shape:
            raise ValueError('OpenFocus depth requires frames with matching shapes')
        if half_resolution and not preserve_detail:
            from fusion_methods._openfocus_resample import half_gray
            gray = half_gray(gray, cancelled, axes=axes)
        detail = None
        if preserve_detail:
            from core._native import load_native
            from fusion_methods import _openfocus_resample as _resamp

            height, width = max(1, shape[0] // 2), max(1, shape[1] // 2)
            detail = create_frame((height, width), np.uint16)
            band = 64
            scratch_rows = min(height, band + 4)
            fuse_half = (half_resolution and axes is not None
                         and _resamp._resample_rows is _resamp._DEFAULT_RESAMPLE_ROWS
                         and gray.dtype == np.uint16 and gray.ndim == 2 and gray.strides[1] == 2)
            native = load_native() if fuse_half else None
            fuse_half = bool(native is not None and hasattr(native, 'of_resample_rows_u16'))
            half_out = create_frame((height, width), np.uint16) if fuse_half else None
            gray_nd, half_nd = (_as_nd(gray), _as_nd(half_out)) if fuse_half else (None, None)

            def measure_detail(start, stop, workspace, gray=gray):
                cancel()
                pooled, columns = workspace
                first, last = max(0, start - 2), min(height, stop + 2)
                pooled = pooled[:last - first]
                detail_rows(gray, pooled, first)
                cancel()
                smooth_detail_rows(pooled, detail[first:stop], start - first, stop - first, columns)
                if fuse_half:
                    cancel()
                    vertical, horizontal = axes
                    native.of_resample_rows_u16(
                        gray_nd, half_nd, vertical.indices, vertical.weights, vertical.counts,
                        horizontal.indices, horizontal.weights, horizontal.counts, start, stop)

            run_bands(height, band, measure_detail,
                      scratch_bytes=width * (2 * scratch_rows + (8 if fuse_half else 4)) + (gray.shape[1] * 4 if fuse_half else 0),
                      workspace=lambda: (create_frame((scratch_rows, width), np.uint16), np.empty(width, np.int32)),
                      width=width)
            del measure_detail
            gray = half_out if fuse_half else (_resamp.half_gray(gray, cancelled, axes=axes) if half_resolution else gray)
        if background is not None:
            background.measure(index, gray)
        extent = np.float32(max(gray.shape))
        fine = _filter(gray, np.float32(extent * fine_parameter / np.float32(100)), cancel)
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
            run_bands(gray.shape[0], 128, lambda s, e, gray=gray, fine=fine: (cancel(), activity_rows(gray, fine, diff, s, e)))
        del gray, fine
        return _filter(diff, np.float32(extent * coarse_parameter / np.float32(100)), cancel, overwrite=True), detail

    return _ordered_frame_results(len(frames), produce, workers, should_cancel)


@execution_job
def depth_map(frames, img_resize, kernel_size, smoothing, should_cancel,
              progress_callback=None, thread_count=1, *, return_codes=False,
              half_resolution=False, preserve_detail=False, feather: int = 0,
              use_gpu=True, device_callback=None, _gpu=None, _live_preview=None, _background=False,
              _blend=None, _files=None):
    """Estimate depth with the specified integer feather, defaulting to F0.

    ``_background`` settles out-of-focus areas on one photo and keeps near surfaces in
    front (OpenFocus B). A list in ``_blend`` receives the grids for blending the merge.
    ``_files`` are the frames that know the focus direction and whether the photos are
    camera-linear, by default ``frames``.
    """
    _validate_feather(feather)
    from fusion_methods.openfocus_ab import _check_cancel

    if not 2 <= len(frames) <= 65536:
        raise ValueError('OpenFocus depth requires between 2 and 65536 source frames')
    if preserve_detail and not half_resolution:
        raise ValueError('Detail preservation requires half-resolution depth')
    configure_rows(frames, img_resize, 'openfocus_c' if half_resolution else 'openfocus_b',
                   thread_count, should_cancel)
    cancel = lambda: _check_cancel(should_cancel)  # noqa: E731
    gpu = _gpu
    if gpu is None and use_gpu:
        from fusion_methods._openfocus_gpu import GpuError, Merge, log_fallback
        try:
            gpu = Merge(frames[0].shape[1] if img_resize is None else int(img_resize[0]), 1)
        except GpuError as exc:
            log_fallback(exc)
    progress_callback = monotonic_progress(progress_callback)
    shape = frames[0].shape[:2] if img_resize is None else (int(img_resize[1]), int(img_resize[0]))
    step = 65535 // (len(frames) - 1)
    background = None
    if _background:
        from fusion_methods._openfocus_background import BackgroundPick
        plane = (max(1, shape[0] // 2), max(1, shape[1] // 2)) if half_resolution else shape
        background = BackgroundPick.for_stack(len(frames), plane)
        if background is not None:
            from core.focus_order import FocusProbeCancelled, frames_near_last
            from core.registration import RegistrationCancelled
            from fusion_methods._openfocus_blend import WideBlend
            from fusion_methods._openfocus_surfaces import FrontSurfaces, whole_extent
            from utils._linear_tones import gray_look, linear_metadata
            files = frames if _files is None else _files
            if frames[0].dtype != np.uint8 and linear_metadata(files[0]) is not None:
                background.look = gray_look()
            try:
                near_last = frames_near_last(files, cancelled=should_cancel)
            except FocusProbeCancelled as exc:
                raise RegistrationCancelled() from exc
            background.surfaces = FrontSurfaces.for_stack(
                len(frames), plane, near_last,
                whole_extent(files) * max(plane) / max(files[0].shape[:2]), thread_count)
            if _blend is not None:
                background.blend = WideBlend.for_stack(len(frames), plane, thread_count)
                _blend.append(background.blend)

    if gpu is not None:
        import inspect
        from fusion_methods._openfocus_gpu import GpuError, log_fallback
        streaming_gpu = bool(getattr(getattr(gpu, 'device_ingest', None), 'is_streaming', False))
        gpu.background, accelerated = background, None
        try:
            params = inspect.signature(gpu.full_depth).parameters
            has_varkw = any(p.kind is inspect.Parameter.VAR_KEYWORD for p in params.values())
            kw = {'live_preview': _live_preview}
            if not preserve_detail and ('preserve_detail' in params or has_varkw):
                kw['preserve_detail'] = False
            if not half_resolution and ('half_resolution' in params or has_varkw):
                kw['half_resolution'] = False
            accelerated = gpu.full_depth(frames, shape, img_resize, kernel_size, smoothing, feather,
                                         should_cancel, progress_callback, **kw)
        except GpuError as exc:
            if streaming_gpu:
                raise
            gpu.failed = True
            log_fallback(exc)
            accelerated = None
        finally:
            gpu.background = None
            if accelerated is None and background is not None:
                background.close()
        if accelerated is not None:
            return _finish_depth_output(accelerated, step, cancel, gpu, device_callback, return_codes, background)
        if streaming_gpu:
            raise GpuError('OpenFocus B streaming device ingest requires GPU full-depth workspace')

    smooth = _smooth_param(smoothing)
    native = __import__('core._native', fromlist=['load_native']).load_native() if _depth_native_hooks_default() else None
    if (native is not None and half_resolution and img_resize is None and (gpu is None or gpu.failed)
            and hasattr(native, 'of_b_prepare_half_and_detail')
            and all(getattr(f, 'dtype', None) in (np.uint8, np.uint16) and getattr(f, 'ndim', 3) in (2, 3) for f in frames)):
        return _fast_depth_map_half_native(
            native, frames, kernel_size, smoothing, feather, should_cancel, progress_callback,
            thread_count, return_codes, preserve_detail, gpu, device_callback, _live_preview, cancel, background)

    from fusion_methods._openfocus_depth_rows import (
        apply_detail_rows, confidence_hist_rows, detail_confidence_rows, guide_rows,
        initialize_activity_rows, initialize_detail_rows, reciprocal32,
        select_activity_rows, select_detail_rows, snap_rows,
    )

    reciprocal = reciprocal32(len(frames))
    if background is not None:
        background.begin()
    best = depth = votes = detail_best = detail_second = detail_winner = None
    produced = _activity_frames(frames, img_resize, kernel_size, thread_count, should_cancel,
                                half_resolution=half_resolution, preserve_detail=preserve_detail, gpu=gpu,
                                background=background)
    try:
        for index, (activity, detail) in produced:
            cancel()
            if best is None:
                best = activity
                depth = create_frame(activity.shape, np.uint16)
                extent = np.float32(max(depth.shape))
                scale = np.float32(extent * smooth / np.float32(100))
                if scale != 0:
                    votes = create_frame(activity.shape, np.uint16)
                if preserve_detail:
                    detail_best = detail
                    detail_second = create_frame(detail.shape, np.uint16)
                    detail_winner = create_frame(detail.shape, np.uint16)
                    if detail.shape != activity.shape:
                        run_bands(detail.shape[0], 128,
                                  lambda s, e: (cancel(), initialize_detail_rows(detail_second, detail_winner, s, e)))
                run_bands(activity.shape[0], 128, lambda s, e, activity=activity: (
                    cancel(),
                    initialize_detail_rows(detail_second, detail_winner, s, e) if (preserve_detail and detail.shape == activity.shape) else None,
                    initialize_activity_rows(activity, depth, votes, reciprocal, s, e)))
            else:
                if activity.shape != best.shape:
                    raise ValueError('OpenFocus depth requires frames with matching shapes')
                code = index * step
                same_det = preserve_detail and detail.shape == activity.shape
                if preserve_detail and not same_det:
                    run_bands(detail.shape[0], 128,
                              lambda s, e: (cancel(), select_detail_rows(detail, detail_best, detail_second, detail_winner, code, s, e)))
                run_bands(activity.shape[0], 128, lambda s, e, activity=activity, best=best: (
                    cancel(),
                    select_detail_rows(detail, detail_best, detail_second, detail_winner, code, s, e) if same_det else None,
                    select_activity_rows(activity, best, depth, votes, code, reciprocal, s, e)))
            if preserve_detail:
                del detail
            if _live_preview is not None:
                _live_preview.show_positions(depth, index, len(frames), step * (len(frames) - 1))
            if progress_callback is not None:
                progress_callback(index, len(frames))
            del activity
    finally:
        produced.close()
    cancel()
    if preserve_detail:
        run_bands(best.shape[0], 128, lambda s, e, best=best: (cancel(), detail_confidence_rows(best, detail_best, detail_second, s, e)))
        del detail_best
    if votes is not None:
        hist = np.zeros(65536, np.int64)
        for rows in _rows(best, cancel):
            confidence_hist_rows(best, votes, hist, rows.start, rows.stop)
        del votes
        guide_lut = _build_guide_lut(hist, best.size)
        run_bands(best.shape[0], 128, lambda s, e, best=best: (cancel(), guide_rows(best, guide_lut, s, e)))
        low = np.float32(extent * np.float32(smooth * np.float32(64)) / np.float32(100))
        for _ in range(2):
            depth = _filter(depth, scale, cancel, best, low)
    del best
    if step >> 1:
        lut = _snap_lut(feather)
        run_bands(depth.shape[0], 128, lambda s, e: (cancel(), snap_rows(depth, lut, step, s, e)))
    if preserve_detail:
        run_bands(depth.shape[0], 128, lambda s, e: (cancel(), apply_detail_rows(depth, detail_second, detail_winner, s, e)))
        del detail_second, detail_winner
    if half_resolution:
        from fusion_methods._openfocus_resample import expand_depth
        depth = expand_depth(depth, shape, should_cancel)
    return _finish_depth_output(depth, step, cancel, gpu, device_callback, return_codes, background)
