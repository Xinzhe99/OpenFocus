import concurrent.futures
from functools import partial

import cv2
import numpy as np

from core.frame_storage import capture_scratch, create_frame, frame_region, run_with_scratch, store_frame
from fusion_methods._cpu_common import (
    EMPTY_F32_LUT,
    ROW_PARALLEL_PIXELS as _ROW_PARALLEL_PIXELS,
    U8_NORM_LUT as _U8_NORM_LUT,
    check_cancel as _check_cancel_fn,
    compute_prefetch_slots,
    dispatch_strips as _dispatch_strips,
    gf_bounds as _gf_bounds,
    iter_prefetched_indices,
    monotonic_progress,
    norm_mode_and_array,
    reduce_active_bboxes,
    reflect_span,
    resolve_workers,
    try_gpu_fuse,
    valid_raw_channels as _valid_raw_channels,
)
from fusion_methods.dct import _ensure_color_image
from utils.image_utils import fuse_output_dtype
from utils.logging_setup import get_logger

# Reference: Li S, Kang X, Hu J. Image fusion with guided filtering[J]. IEEE TIP, 2013, 22(7): 2864-2875.


_SALIENCY_DOWNSAMPLE_MIN_PIXELS = 16_000_000
_SALIENCY_BAND_H = 512
_FULL_BAND_H = 512
_LARGE_FRAME_BYTES = 32 * 1024 * 1024
_SERIAL_FRAME_PIXELS = 1_000_000


def _stack_decode_bytes(frames):
    from core.source_frames import frame_resolution_bytes
    return max((frame_resolution_bytes(f, metadata_only=True) for f in frames), default=0)


def needs_serial_frames(frames, pixels):
    """True when frames decode large lazy parents or the image is at least 1 MPix,
    so per-frame full-resolution work must stream one frame at a time."""
    return pixels >= _SERIAL_FRAME_PIXELS or _stack_decode_bytes(frames) >= _LARGE_FRAME_BYTES


def memory_bounded_frame_workers(frames, pixels, workers):
    """Cap concurrent full-frame workers by the RAM ceiling and per-frame decode cost.

    Each worker decodes a full parent frame and builds float32 intermediates, so
    for large or lazy sources the worker count is bounded by the process RAM
    ceiling over a per-worker slot (decode peak plus 32 B/px), hard-capped at 2
    when any source decodes to at least 32 MiB.
    """
    if workers <= 1:
        return 1
    decode = _stack_decode_bytes(frames)
    large = decode >= _LARGE_FRAME_BYTES
    if not (large or pixels >= _SERIAL_FRAME_PIXELS):
        return workers
    from core import resource_policy
    slot = decode + pixels * 32
    budget = resource_policy.ram_ceiling(resource_policy.probe_memory())
    workers = max(1, min(workers, budget // max(1, slot)))
    return min(workers, 2) if large else workers


def _band_x_span(band_active, ax0_b, ax1_b, rad, g1_x0, g1_x1, cols):
    """Tighten the guided-filter x window to the active band columns plus halo."""
    if not band_active.any():
        return ax0_b, ax1_b
    idx = np.flatnonzero(band_active)
    lo = max(ax0_b, min(int(idx[0]) - rad, ax1_b))
    hi = max(lo, min(int(idx[-1]) + rad + 1, ax1_b))
    return lo, hi


_FUSED_SALIENCY_DTYPES = (np.uint8, np.uint16, np.float32)


def _resolve_fused_saliency():
    """The fused C++ saliency+argmax entry point, or ``None``.

    The native engine consumes raw uint8/uint16/float32 frames at full
    resolution in cache-resident bands -- no full-frame float32 temporaries
    and no >=16 MP saliency downsample -- and updates the running
    best-saliency and winner maps in place with the same strict-``>`` tie
    semantics as the ``argmax_update_rows`` kernel. An upscaled stack
    feeds the engine the resized pixels, so the fused and NumPy entry points
    agree bit for bit.
    """
    from core._native import load_native
    native = load_native()
    entry = getattr(native, 'of_gff_fused_saliency_argmax', None) if native is not None else None
    return entry if callable(entry) else None

def _load_kernels():
    """Load cached native kernels when the startup compiler budget allows."""
    from core.resource_policy import ResourceLimitError
    try:
        from fusion_methods import _gff_kernels
        return _gff_kernels
    except (ImportError, ResourceLimitError) as error:
        get_logger(__name__).warning('guided_filter: native kernels unavailable (%s); '
                                     'falling back to single-threaded OpenCV bands', error)
        return None


_DEFAULT_R1, _DEFAULT_R2, _DEFAULT_EPS1, _DEFAULT_EPS2, _DEFAULT_SIGMA_R = 45, 7, 0.3, 10e-6, 5


def _prep_color_strip(pixels, py0, py1):
    strip = _ensure_color_image(np.ascontiguousarray(pixels[py0:py1]))
    if strip.dtype == np.uint16:
        strip = strip.astype(np.float32) * (255.0 / 65535.0)
    return strip.astype(np.float32) / 255.0


class _GffRunner:
    """Cohesive streaming CPU runner for guided-filter focus stack fusion."""

    __slots__ = (
        'stack_ori', 'img_resize', 'average_filter_size', 'should_cancel', 'progress_callback',
        'scratch', 'max_workers', 'out_dtype', 'kernels', 'fused_saliency', 'num_images',
        'total_steps', 'rows', 'cols', 'channels', 'pixels', 'row_parallel', 'frame_workers',
        'row_workers', 'prefetch_slots', '_resolve_raw', 'strip_pool', 'max_indices',
        'wins', 'ymin', 'ymax', 'xmin', 'xmax',
        'fused_base_numerator', 'fused_base_denominator',
        'fused_detail_numerator', 'fused_detail_denominator',
    )

    def __init__(self, stack_ori, img_resize, average_filter_size, max_workers,
                 scratch, should_cancel, progress_callback):
        from core.registration import carry_warp_accelerator
        from core.source_frames import resolve_frame, without_source_cache_growth

        self.stack_ori = stack_ori
        self.img_resize = img_resize
        self.average_filter_size = average_filter_size
        self.max_workers = max_workers
        self.scratch = scratch
        self.should_cancel = should_cancel
        self.progress_callback = progress_callback
        self.out_dtype = fuse_output_dtype(stack_ori)
        self.kernels = _load_kernels()
        self.fused_saliency = _resolve_fused_saliency()
        self.num_images = len(stack_ori)
        self.total_steps = self.num_images * 2

        @carry_warp_accelerator
        def _resolve_raw(index, cancel_fn=None):
            cancel = cancel_fn if cancel_fn is not None else should_cancel
            _check_cancel_fn(cancel)
            with without_source_cache_growth():
                raw = resolve_frame(stack_ori[index], should_cancel=cancel)
            _check_cancel_fn(cancel)
            return raw

        self._resolve_raw = _resolve_raw
        if self.progress_callback is not None:
            self.progress_callback(0, self.total_steps)

        if img_resize is not None:
            rows, cols, channels = int(img_resize[1]), int(img_resize[0]), 3
        else:
            first_shape = stack_ori[0].shape
            if len(first_shape) == 2 or (len(first_shape) == 3 and first_shape[2] in (3, 4)):
                rows, cols, channels = int(first_shape[0]), int(first_shape[1]), 3
            else:
                first = self._prepare_frame(self._resolve_raw(0))
                rows, cols, channels = first.shape
                del first

        self.rows, self.cols, self.channels = rows, cols, channels
        self.pixels = rows * cols
        self.row_parallel = self.kernels is not None and self.pixels >= _ROW_PARALLEL_PIXELS and max_workers > 1
        frame_workers = 1 if (self.row_parallel or self.pixels >= 4_000_000) else min(max_workers, 8)
        self.frame_workers = memory_bounded_frame_workers(stack_ori, self.pixels, frame_workers)
        self.row_workers = max_workers if self.row_parallel else 1
        self.prefetch_slots = (compute_prefetch_slots(self.num_images, self.pixels, 24, max_workers, max_slots=2)
                               if (self.row_parallel and self.num_images >= 2) else 0)
        self.strip_pool = None
        self.max_indices = None
        self.wins = self.ymin = self.ymax = self.xmin = self.xmax = None
        self.fused_base_numerator = self.fused_base_denominator = None
        self.fused_detail_numerator = self.fused_detail_denominator = None

    def _check_cancel(self):
        _check_cancel_fn(self.should_cancel)

    def _fusable_saliency(self, raw):
        return (self.fused_saliency is not None and raw.dtype in _FUSED_SALIENCY_DTYPES
                and (raw.ndim == 2 or (raw.ndim == 3 and raw.shape[2] in (3, 4)))
                and raw.flags.c_contiguous)

    def _saliency_pixels(self, raw):
        if self.img_resize is None:
            return raw
        return cv2.resize(_ensure_color_image(np.ascontiguousarray(raw)), self.img_resize)

    def _prepare_frame(self, raw):
        image = _ensure_color_image(np.ascontiguousarray(raw))
        del raw
        if image.dtype == np.uint16:
            image = image.astype(np.float32) * (255.0 / 65535.0)
        if self.img_resize:
            image = cv2.resize(image, self.img_resize)
        return image.astype(np.float32) / 255.0

    def _check_shape(self, shape):
        if shape[:2] != (self.rows, self.cols):
            raise ValueError("Guided Filter requires frames with matching shapes")

    def _can_use_native_raw(self, raw):
        return (self.kernels is not None and self.img_resize is None and _valid_raw_channels(raw)
                and raw.dtype in (np.uint8, np.uint16, np.float32, np.float64))

    def _run_128_bands(self, fn):
        for row in range(0, self.rows, 128):
            self._check_cancel()
            fn(row, min(self.rows, row + 128))

    def _compute_saliency_from_raw(self, raw, strip_exec):
        rows, cols, kernels = self.rows, self.cols, self.kernels
        with frame_region(raw) as pixels:
            if self._can_use_native_raw(pixels):
                self._check_shape(pixels.shape)
                mode, arr = norm_mode_and_array(pixels)
                lut = _U8_NORM_LUT if mode == 0 else EMPTY_F32_LUT
                img_sum = np.empty((rows, cols), dtype=np.float32)
                _dispatch_strips(strip_exec, self.row_workers, 0, rows,
                                 lambda s, e, c=arr, m=mode, lt=lut, o=img_sum:
                                     kernels.sum_to_f32_rows(c, lt, m, o, s, e),
                                 self._check_cancel)
                del arr
            else:
                img = self._prepare_frame(pixels)
                self._check_shape(img.shape)
                img_sum = np.sum(img, axis=2)
                del img
        del raw
        if rows * cols >= _SALIENCY_DOWNSAMPLE_MIN_PIXELS and self.num_images <= 65535:
            sal = cv2.resize(img_sum, (cols // 2, rows // 2), interpolation=cv2.INTER_AREA)
            lap = np.abs(cv2.Laplacian(sal, cv2.CV_32F, ksize=1, borderType=cv2.BORDER_REFLECT))
            del img_sum, sal
            sal = cv2.GaussianBlur(lap, (0, 0), sigmaX=_DEFAULT_SIGMA_R * 0.5, sigmaY=_DEFAULT_SIGMA_R * 0.5,
                                   borderType=cv2.BORDER_REFLECT)
            del lap
            return sal
        lap = np.abs(cv2.Laplacian(img_sum, cv2.CV_32F, ksize=1, borderType=cv2.BORDER_REFLECT))
        del img_sum
        sal = cv2.GaussianBlur(lap, (0, 0), sigmaX=_DEFAULT_SIGMA_R, sigmaY=_DEFAULT_SIGMA_R,
                               borderType=cv2.BORDER_REFLECT)
        del lap
        return sal

    def _pass1_winner_map(self):
        rows, cols, kernels = self.rows, self.cols, self.kernels
        max_indices = self.max_indices
        best_saliency = None
        downsampled = (self.fused_saliency is None and rows * cols >= _SALIENCY_DOWNSAMPLE_MIN_PIXELS
                       and self.num_images <= 65535)
        if self.row_parallel:
            for k, raw in iter_prefetched_indices(
                list(range(self.num_images)), self.stack_ori, self.prefetch_slots, self.scratch,
                self._resolve_raw, self.should_cancel, progress_callback=self.progress_callback,
                progress_offset=0, total_steps=self.total_steps, total_items=self.num_images,
            ):
                if self._fusable_saliency(raw):
                    if best_saliency is None:
                        best_saliency = create_frame((rows, cols), np.float32)
                    self.fused_saliency(self._saliency_pixels(raw), best_saliency, max_indices, k)
                    del raw
                    self._check_cancel()
                    continue
                sal = self._compute_saliency_from_raw(raw, self.strip_pool)
                del raw
                self._check_cancel()
                if downsampled:
                    if best_saliency is None:
                        best_saliency = store_frame(sal)
                        max_indices_half = np.zeros((rows // 2, cols // 2), np.uint16)
                    else:
                        _dispatch_strips(self.strip_pool, self.row_workers, 0, rows // 2,
                                         lambda s, e, sl=sal, bs=best_saliency, mi=max_indices_half, fk=k:
                                             kernels.argmax_update_rows(sl, bs, mi, fk, s, e),
                                         self._check_cancel, min_rows=64)
                elif best_saliency is None:
                    best_saliency = store_frame(sal)
                else:
                    _dispatch_strips(self.strip_pool, self.row_workers, 0, rows,
                                     lambda s, e, sl=sal, bs=best_saliency, mi=max_indices, fk=k:
                                         kernels.argmax_update_rows(sl, bs, mi, fk, s, e),
                                     self._check_cancel, min_rows=64)
                del sal
        else:
            def _pass1_item(idx):
                raw = self._resolve_raw(idx)
                if self._fusable_saliency(raw):
                    return None, self._saliency_pixels(raw)
                return self._compute_saliency_from_raw(raw, None), None

            with concurrent.futures.ThreadPoolExecutor(max_workers=self.frame_workers) as executor:
                for start in range(0, self.num_images, self.frame_workers):
                    self._check_cancel()
                    stop = min(self.num_images, start + self.frame_workers)
                    for k, (sal, raw) in zip(range(start, stop), executor.map(
                            partial(run_with_scratch, self.scratch, _pass1_item),
                            range(start, stop))):
                        self._check_cancel()
                        if raw is not None:
                            if best_saliency is None:
                                best_saliency = create_frame((rows, cols), np.float32)
                            self.fused_saliency(raw, best_saliency, max_indices, k)
                            del raw
                        elif downsampled and best_saliency is None:
                            best_saliency = store_frame(sal)
                            max_indices_half = np.zeros((rows // 2, cols // 2), np.uint16)
                        elif best_saliency is None:
                            best_saliency = store_frame(sal)
                        elif downsampled:
                            arg_rows = rows // 2
                            if kernels is not None:
                                for row in range(0, arg_rows, 128):
                                    kernels.argmax_update_rows(sal, best_saliency, max_indices_half, k,
                                                               row, min(arg_rows, row + 128))
                            else:
                                block = slice(0, arg_rows)
                                win = sal[block] > best_saliency[block]
                                np.copyto(best_saliency[block], sal[block], where=win)
                                np.copyto(max_indices_half[block], k, where=win)
                        elif kernels is not None:
                            self._run_128_bands(
                                lambda s, e, sl=sal, bs=best_saliency, fk=k:
                                    kernels.argmax_update_rows(sl, bs, max_indices, fk, s, e))
                        else:
                            def _np_argmax(s, e, sl=sal, bs=best_saliency, fk=k):
                                block = slice(s, e)
                                win = sl[block] > bs[block]
                                np.copyto(bs[block], sl[block], where=win)
                                np.copyto(max_indices[block], fk, where=win)

                            self._run_128_bands(_np_argmax)
                            del _np_argmax
                        del sal
                        if self.progress_callback is not None:
                            self.progress_callback(k + 1, self.total_steps)
        if downsampled:
            max_indices[...] = cv2.resize(max_indices_half, (cols, rows), interpolation=cv2.INTER_NEAREST)
            del max_indices_half
        del best_saliency

    def _contributes(self, k):
        if self.wins[k]:
            return True
        source = self.stack_ori[k]
        dtype = getattr(source, 'dtype', None)
        if dtype is None:
            dtype = source.dtype
        if dtype in (np.uint8, np.uint16):
            return False
        frame = self._resolve_raw(k)
        if frame.dtype in (np.uint8, np.uint16):
            return False
        if frame.dtype.kind == 'f':
            return not (-255.0 <= np.min(frame) and np.max(frame) <= 255.0)
        return True

    def _prep_bgr_roi(self, raw, roi_y0, roi_y1, roi_x0, roi_x1, strip_exec):
        rh, rw = roi_y1 - roi_y0, roi_x1 - roi_x0
        with frame_region(raw) as pixels:
            if self._can_use_native_raw(pixels):
                self._check_shape(pixels.shape)
                mode, arr = norm_mode_and_array(pixels)
                lut = _U8_NORM_LUT if mode == 0 else EMPTY_F32_LUT
                out_bgr = np.empty((rh, rw, 3), dtype=np.float32)
                _dispatch_strips(strip_exec, self.row_workers, 0, rh,
                                 lambda s, e, c=arr, m=mode, lt=lut, o=out_bgr:
                                     self.kernels.prep_bgr_roi_rows(c, lt, m, o, roi_y0, roi_x0, s, e),
                                 self._check_cancel)
                del arr
                return out_bgr
            return np.ascontiguousarray(self._prepare_frame(pixels)[roi_y0:roi_y1, roi_x0:roi_x1])

    def _full_opencv_bands(self, k, raw):
        """Yield ('full', y0, y1, base_num, base_den, detail_num, detail_den) row bands."""
        halo = max(2 * _DEFAULT_R1, self.average_filter_size // 2)
        resolved = None
        if raw is None:
            raw = resolved = self._resolve_raw(k)
        try:
            with frame_region(raw) as pixels:
                prepared = self._prepare_frame(pixels) if self.img_resize is not None else None
                try:
                    skip_bands = self.wins[k] > 0 and np.dtype(pixels.dtype).kind != 'f'
                    for y0 in range(0, self.rows, _FULL_BAND_H):
                        self._check_cancel()
                        y1 = min(self.rows, y0 + _FULL_BAND_H)
                        if skip_bands and not (self.max_indices[max(0, y0 - 2 * _DEFAULT_R1):
                                                                min(self.rows, y1 + 2 * _DEFAULT_R1)] == k).any():
                            continue
                        py0, py1 = max(0, y0 - halo), min(self.rows, y1 + halo)
                        img_k = prepared[py0:py1] if prepared is not None else _prep_color_strip(pixels, py0, py1)
                        base = cv2.blur(img_k, (self.average_filter_size, self.average_filter_size),
                                        borderType=cv2.BORDER_REFLECT)
                        detail = img_k - base
                        I = cv2.cvtColor(img_k, cv2.COLOR_BGR2GRAY)
                        p = (self.max_indices[py0:py1] == k).astype(np.float32)
                        Ip, I2 = I * p, I * I

                        def run_gf(r, eps, _I=I, _p=p, _Ip=Ip, _I2=I2):
                            ksize = (2 * r + 1, 2 * r + 1)
                            mean_I = cv2.boxFilter(_I, cv2.CV_32F, ksize)
                            mean_p = cv2.boxFilter(_p, cv2.CV_32F, ksize)
                            cov_Ip = cv2.boxFilter(_Ip, cv2.CV_32F, ksize) - mean_I * mean_p
                            var_I = cv2.boxFilter(_I2, cv2.CV_32F, ksize) - mean_I * mean_I
                            a = cov_Ip / (var_I + eps)
                            return (cv2.boxFilter(a, cv2.CV_32F, ksize) * _I
                                    + cv2.boxFilter(mean_p - a * mean_I, cv2.CV_32F, ksize))

                        iy0, iy1 = y0 - py0, y1 - py0
                        wb = run_gf(_DEFAULT_R1, _DEFAULT_EPS1)[iy0:iy1]
                        self._check_cancel()
                        wd = run_gf(_DEFAULT_R2, _DEFAULT_EPS2)[iy0:iy1]
                        yield ('full', y0, y1, base[iy0:iy1] * wb[:, :, np.newaxis], wb,
                               detail[iy0:iy1] * wd[:, :, np.newaxis], wd)
                        del base, detail, I, p, Ip, I2, img_k
                finally:
                    del prepared
        finally:
            del resolved

    def _run_gf_roi(self, gray_roi, k, roi_y0, roi_x0, rad, eps,
                    ay0, ay1, ax0, ax1, qy0, qy1, qx0, qx1, strip_exec):
        ah, aw = ay1 - ay0, ax1 - ax0
        qh, qw = qy1 - qy0, qx1 - qx0
        a_buf, b_buf = np.empty((ah, aw), np.float32), np.empty((ah, aw), np.float32)
        _dispatch_strips(
            strip_exec, self.row_workers, 0, ah,
            lambda s, e: self.kernels.gf_stage1_roi_rows(
                gray_roi, self.max_indices, k, rad, eps, self.rows, self.cols, roi_y0, roi_x0,
                ay0, ax0, aw, a_buf, b_buf, s, e),
            self._check_cancel)
        q_out = np.empty((qh, qw), np.float32)
        _dispatch_strips(
            strip_exec, self.row_workers, 0, qh,
            lambda s, e: self.kernels.gf_stage2_roi_rows(
                gray_roi, a_buf, b_buf, rad, self.rows, self.cols, roi_y0, roi_x0,
                ay0, ay1, ax0, ax1, qy0, qx0, qw, q_out, s, e),
            self._check_cancel)
        return q_out

    def _accumulate_region_items(self, items):
        for it in items:
            if it[0] == 'region':
                (_, bgr_roi, roi_y0, roi_x0, base_patch, base_y0, base_x0,
                 wb, by0, by1, bx0, bx1, wd, dy0, dy1, dx0, dx1) = it
                _dispatch_strips(
                    self.strip_pool if self.row_parallel else None, self.row_workers,
                    min(by0, dy0), max(by1, dy1),
                    lambda s, e: self.kernels.accumulate_frame_region_roi_rows(
                        bgr_roi, roi_y0, roi_x0, base_patch, base_y0, base_x0,
                        wb, by0, by1, bx0, bx1, wd, dy0, dy1, dx0, dx1,
                        self.fused_base_numerator, self.fused_base_denominator,
                        self.fused_detail_numerator, self.fused_detail_denominator, s, e),
                    self._check_cancel, min_rows=64)
            else:
                _, y0, y1, bn, bd, dn, dd = it
                block = slice(y0, y1)
                np.add(self.fused_base_numerator[block], bn, out=self.fused_base_numerator[block])
                np.add(self.fused_base_denominator[block], bd, out=self.fused_base_denominator[block])
                np.add(self.fused_detail_numerator[block], dn, out=self.fused_detail_numerator[block])
                np.add(self.fused_detail_denominator[block], dd, out=self.fused_detail_denominator[block])

    def _process_region_segmented(self, k, raw, strip_exec):
        self._check_cancel()
        rows, cols = self.rows, self.cols
        y0_k, y1_k, x0_k, x1_k = int(self.ymin[k]), int(self.ymax[k]), int(self.xmin[k]), int(self.xmax[k])
        ay0_b, ay1_b, by0, by1 = _gf_bounds(y0_k, y1_k, _DEFAULT_R1, rows)
        ax0_b, ax1_b, bx0, bx1 = _gf_bounds(x0_k, x1_k, _DEFAULT_R1, cols)
        ay0_d, ay1_d, dy0, dy1 = _gf_bounds(y0_k, y1_k, _DEFAULT_R2, rows)
        ax0_d, ax1_d, dx0, dx1 = _gf_bounds(x0_k, x1_k, _DEFAULT_R2, cols)
        base_y0, base_y1 = min(by0, dy0), max(by1, dy1)
        base_x0, base_x1 = min(bx0, dx0), max(bx1, dx1)
        rad_avg = self.average_filter_size // 2
        bw, wb_w, wd_w = base_x1 - base_x0, bx1 - bx0, dx1 - dx0
        g1_x0, g1_x1 = reflect_span(ax0_b, ax1_b, _DEFAULT_R1, cols, reflect101=True)
        b_x0, b_x1 = reflect_span(base_x0, base_x1, rad_avg, cols)
        roi_x0, roi_x1 = min(g1_x0, b_x0, base_x0), max(g1_x1, b_x1, base_x1)

        band_h = _SALIENCY_BAND_H if (self.row_parallel and (base_y1 - base_y0) > _SALIENCY_BAND_H) else (base_y1 - base_y0)
        band_active = np.zeros(cols, np.int32)
        for seg_y0 in range(base_y0, base_y1, band_h):
            self._check_cancel()
            seg_y1 = min(base_y1, seg_y0 + band_h)
            seg_h = seg_y1 - seg_y0
            sb_y0, sb_y1 = reflect_span(seg_y0, seg_y1, _DEFAULT_R1, rows, reflect101=True)
            ab_y0, ab_y1 = max(ay0_b, sb_y0), min(ay1_b, sb_y1)
            g1_y0, g1_y1 = (reflect_span(ab_y0, ab_y1, _DEFAULT_R1, rows, reflect101=True)
                            if ab_y0 < ab_y1 else (seg_y0, seg_y1))
            db_y0, db_y1 = max(seg_y0, dy0), min(seg_y1, dy1)
            has_detail = db_y0 < db_y1
            dab_y0 = dab_y1 = dg_y0 = dg_y1 = seg_y0
            if has_detail:
                sd_y0, sd_y1 = reflect_span(db_y0, db_y1, _DEFAULT_R2, rows, reflect101=True)
                dab_y0, dab_y1 = max(ay0_d, sd_y0), min(ay1_d, sd_y1)
                if dab_y0 < dab_y1:
                    dg_y0, dg_y1 = reflect_span(dab_y0, dab_y1, _DEFAULT_R2, rows, reflect101=True)
                else:
                    dg_y0, dg_y1, has_detail = db_y0, db_y1, False
            bl_y0, bl_y1 = reflect_span(seg_y0, seg_y1, rad_avg, rows)
            roi_y0, roi_y1 = min(g1_y0, dg_y0, bl_y0, seg_y0), max(g1_y1, dg_y1, bl_y1, seg_y1)

            band_active[:] = 0
            if g1_y0 < g1_y1:
                band_cols = np.flatnonzero((self.max_indices[g1_y0:g1_y1, x0_k:x1_k + 1] == k).any(axis=0))
            else:
                band_cols = np.empty(0, np.int32)
            if band_cols.size == 0:
                continue
            bx_lo = x0_k + int(band_cols[0])
            bx_hi = x0_k + int(band_cols[-1]) + 1
            band_active[bx_lo:bx_hi] = 1
            band_roi_x0 = max(roi_x0, min(bx_lo - 2 * _DEFAULT_R1, base_x0 - rad_avg))
            band_roi_x1 = min(roi_x1, max(bx_hi + 2 * _DEFAULT_R1 + 1, base_x1 + rad_avg))

            bx0_s, bx1_s = _band_x_span(band_active, ax0_b, ax1_b, _DEFAULT_R1, g1_x0, g1_x1, cols)
            bdx0_s, bdx1_s = _band_x_span(band_active, ax0_d, ax1_d, _DEFAULT_R2, g1_x0, g1_x1, cols)
            bgr_roi = self._prep_bgr_roi(raw, roi_y0, roi_y1, band_roi_x0, band_roi_x1, strip_exec)
            gray_roi = cv2.cvtColor(bgr_roi, cv2.COLOR_BGR2GRAY)
            if ab_y0 < ab_y1:
                wb = self._run_gf_roi(gray_roi, k, roi_y0, band_roi_x0, _DEFAULT_R1, _DEFAULT_EPS1,
                                      ab_y0, ab_y1, bx0_s, bx1_s, seg_y0, seg_y1, bx0, bx1, strip_exec)
                wb_y0, wb_y1 = seg_y0, seg_y1
            else:
                wb, wb_y0, wb_y1 = np.empty((0, wb_w), np.float32), seg_y0, seg_y0
            self._check_cancel()
            if has_detail:
                wd = self._run_gf_roi(gray_roi, k, roi_y0, band_roi_x0, _DEFAULT_R2, _DEFAULT_EPS2,
                                      dab_y0, dab_y1, bdx0_s, bdx1_s, db_y0, db_y1, dx0, dx1, strip_exec)
                wd_y0, wd_y1 = db_y0, db_y1
            else:
                wd, wd_y0, wd_y1 = np.empty((0, wd_w), np.float32), seg_y0, seg_y0
            del gray_roi

            base_patch = np.empty((seg_h, bw, 3), np.float32)
            _dispatch_strips(
                strip_exec, self.row_workers, 0, seg_h,
                lambda s, e, bgr=bgr_roi, ry0=roi_y0, rx0=band_roi_x0, sy0=seg_y0, bp=base_patch:
                    self.kernels.box3_exact_region_roi_rows(
                        bgr, rows, cols, ry0, rx0, rad_avg, sy0, base_x0, bw, bp, s, e),
                self._check_cancel)
            item = ('region', bgr_roi, roi_y0, band_roi_x0, base_patch, seg_y0, base_x0,
                    wb, wb_y0, wb_y1, bx0, bx1, wd, wd_y0, wd_y1, dx0, dx1)
            if self.row_parallel:
                self._accumulate_region_items((item,))
            else:
                return item
        return None

    def _pass2_accumulate(self):
        if self.row_parallel:
            active_k = [k for k in range(self.num_images) if self._contributes(k)]
            act_slots = (compute_prefetch_slots(len(active_k), min(self.rows, 692) * self.cols, 48,
                                                self.max_workers, max_slots=1)
                         if active_k else 0)
            for k, raw in iter_prefetched_indices(
                active_k, self.stack_ori, act_slots, self.scratch, self._resolve_raw, self.should_cancel,
                progress_callback=self.progress_callback, progress_offset=self.num_images,
                total_steps=self.total_steps, total_items=self.num_images,
            ):
                if self.kernels is not None and self.wins[k] > 0:
                    self._process_region_segmented(k, raw, self.strip_pool)
                else:
                    for item in self._full_opencv_bands(k, raw):
                        self._accumulate_region_items((item,))
                        del item
            return

        def _weight_fusion_items(k):
            raw = self._resolve_raw(k)
            try:
                if self.kernels is None or self.wins[k] == 0:
                    yield from self._full_opencv_bands(k, raw)
                else:
                    item = self._process_region_segmented(k, raw, None)
                    if item is not None:
                        yield item
            finally:
                del raw

        if needs_serial_frames(self.stack_ori, self.pixels):
            for k in range(self.num_images):
                self._check_cancel()
                if self._contributes(k):
                    for item in _weight_fusion_items(k):
                        self._accumulate_region_items((item,))
                        del item
                if self.progress_callback is not None:
                    self.progress_callback(self.num_images + k + 1, self.total_steps)
            return

        def process_weight_fusion(k):
            return list(_weight_fusion_items(k))

        with concurrent.futures.ThreadPoolExecutor(max_workers=self.frame_workers) as executor:
            for start in range(0, self.num_images, self.frame_workers):
                self._check_cancel()
                stop = min(self.num_images, start + self.frame_workers)
                batch = [k for k in range(start, stop) if self._contributes(k)]
                for items in executor.map(partial(run_with_scratch, self.scratch, process_weight_fusion), batch):
                    self._check_cancel()
                    for item in items:
                        self._accumulate_region_items((item,))
                        del item
                    del items
                if self.progress_callback is not None:
                    self.progress_callback(self.num_images + stop, self.total_steps)

    def _reconstruct(self):
        self._check_cancel()
        fused_img = create_frame((self.rows, self.cols, self.channels), self.out_dtype)

        def _reconstruct_band(s, e):
            if self.kernels is not None:
                self.kernels.reconstruct_rows(
                    self.fused_base_numerator, self.fused_base_denominator,
                    self.fused_detail_numerator, self.fused_detail_denominator, fused_img, s, e)
            else:
                block = slice(s, e)
                bd, dd = self.fused_base_denominator[block], self.fused_detail_denominator[block]
                bd[bd < 1e-6] = 1e-6
                dd[dd < 1e-6] = 1e-6
                fused_img[block] = np.clip(
                    (self.fused_base_numerator[block] / bd[:, :, None]
                     + self.fused_detail_numerator[block] / dd[:, :, None]) * 255, 0, 255)

        if self.kernels is not None and self.row_parallel:
            _dispatch_strips(self.strip_pool, self.row_workers, 0, self.rows,
                             _reconstruct_band, self._check_cancel, min_rows=64)
        else:
            self._run_128_bands(_reconstruct_band)
        return fused_img

    def run(self):
        # int32, not uint16: the full-resolution winner map feeds active_bboxes_i32_rows.
        self.max_indices = create_frame((self.rows, self.cols), np.int32)
        self.max_indices[...] = 0
        self.strip_pool = concurrent.futures.ThreadPoolExecutor(max_workers=self.row_workers) if self.row_parallel else None
        try:
            self._pass1_winner_map()
            self.fused_base_numerator = create_frame((self.rows, self.cols, self.channels), np.float32)
            self.fused_base_denominator = create_frame((self.rows, self.cols), np.float32)
            self.fused_detail_numerator = create_frame((self.rows, self.cols, self.channels), np.float32)
            self.fused_detail_denominator = create_frame((self.rows, self.cols), np.float32)
            for buf in (self.fused_base_numerator, self.fused_base_denominator,
                        self.fused_detail_numerator, self.fused_detail_denominator):
                buf[...] = 0
            self._check_cancel()
            if self.kernels is not None:
                self.wins, self.ymin, self.ymax, self.xmin, self.xmax = reduce_active_bboxes(
                    self.row_parallel, self.strip_pool, self.row_workers, self.rows, self.cols,
                    self.num_images, self.kernels.active_bboxes_rows, self.max_indices)
            else:
                self.wins = np.bincount(self.max_indices.ravel(), minlength=self.num_images)
            self._pass2_accumulate()
            return self._reconstruct()
        finally:
            if self.strip_pool is not None:
                self.strip_pool.shutdown(wait=True, cancel_futures=True)


def gff_impl(input_source, img_resize, kernel_size=31, thread_count: int = None,
             should_cancel=None, progress_callback=None, use_gpu: bool = False,
             device_callback=None, device_ingest=None, device_epilogue=None):
    """Guided-filter focus stack fusion (OpenCL GPU with multi-core streaming CPU fallback)."""
    _check_cancel_fn(should_cancel)
    scratch = capture_scratch()
    max_workers = resolve_workers(thread_count)
    average_filter_size = kernel_size if kernel_size is not None and kernel_size > 0 else 31
    if average_filter_size % 2 == 0:
        average_filter_size += 1

    from fusion_methods.openfocus_ab import _collect_directory_sources, _require_fusion_frames
    stack_ori = _collect_directory_sources(input_source, should_cancel)[0] if isinstance(input_source, str) else input_source
    _require_fusion_frames(stack_ori)
    progress_callback = monotonic_progress(progress_callback)

    if use_gpu:
        from fusion_methods._openfocus_gpu_gff import GpuGff
        kw = {'device_ingest': device_ingest} if device_ingest is not None else {}
        result = try_gpu_fuse(GpuGff, stack_ori, img_resize, average_filter_size,
                              should_cancel=should_cancel, progress_callback=progress_callback,
                              device_callback=device_callback, **kw)
        if result is not None:
            return result
    from fusion_methods._gpu_ingest_helper import require_streaming_device_path
    require_streaming_device_path(device_ingest, False, 'Guided Filter')

    if len(stack_ori) == 0:
        return None
    fused_img = _GffRunner(
        stack_ori, img_resize, average_filter_size, max_workers,
        scratch, should_cancel, progress_callback,
    ).run()
    _check_cancel_fn(should_cancel)
    if progress_callback is not None:
        progress_callback(len(stack_ori) * 2, len(stack_ori) * 2)
    if device_callback is not None:
        device_callback('CPU')
    return fused_img
