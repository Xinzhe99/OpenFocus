from concurrent.futures import ThreadPoolExecutor
from dataclasses import replace as _dc_replace
from functools import partial
import os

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
    normalized_pixels,
    reduce_active_bboxes,
    reflect_span,
    resolve_workers,
    try_gpu_fuse,
    valid_raw_channels as _valid_raw_channels,
)
from fusion_methods.dct import _ensure_color_image
from fusion_methods.gff import memory_bounded_frame_workers, needs_serial_frames
from utils.image_utils import fuse_output_dtype
from utils.logging_setup import get_logger


def _load_kernels():
    """Load cached native kernels when the startup compiler budget allows."""
    from core.resource_policy import ResourceLimitError
    try:
        from fusion_methods import _gfg_kernels
        return _gfg_kernels
    except (ImportError, ResourceLimitError) as error:
        get_logger(__name__).warning('GFG-FGF: native kernels unavailable (%s); '
                                     'falling back to single-threaded OpenCV bands', error)
        return None


def _fast_guided_filter_impl(I, p, r, eps, s=4):
    """Python implementation of Fast Guided Filter (He et al. 2015)."""
    h, w = I.shape[:2]
    h_sub, w_sub = int(h / s), int(w / s)
    if h_sub < 1 or w_sub < 1:
        I_sub, p_sub, r_sub = I, p, r
    else:
        I_sub = cv2.resize(I, (w_sub, h_sub), interpolation=cv2.INTER_AREA)
        p_sub = cv2.resize(p, (w_sub, h_sub), interpolation=cv2.INTER_AREA)
        r_sub = max(1, int(r / s))

    kernels = _load_kernels()
    if kernels is not None and I_sub.dtype == np.float32 and p_sub.dtype == np.float32 and I.dtype == np.float32:
        mean_a, mean_b = kernels.fgf_coeffs_exact(I_sub, p_sub, r_sub, eps)
        if h_sub >= 1 and w_sub >= 1:
            mean_a = cv2.resize(mean_a, (w, h), interpolation=cv2.INTER_LINEAR)
            mean_b = cv2.resize(mean_b, (w, h), interpolation=cv2.INTER_LINEAR)
        return kernels.fgf_apply_q(mean_a, I, mean_b)

    ksize = (2 * r_sub + 1, 2 * r_sub + 1)
    mean_I, mean_p = cv2.boxFilter(I_sub, cv2.CV_32F, ksize), cv2.boxFilter(p_sub, cv2.CV_32F, ksize)
    mean_Ip = cv2.boxFilter(I_sub * p_sub, cv2.CV_32F, ksize)
    mean_II = cv2.boxFilter(I_sub * I_sub, cv2.CV_32F, ksize)
    a = (mean_Ip - mean_I * mean_p) / ((mean_II - mean_I * mean_I) + eps)
    b = mean_p - a * mean_I
    mean_a, mean_b = cv2.boxFilter(a, cv2.CV_32F, ksize), cv2.boxFilter(b, cv2.CV_32F, ksize)
    if h_sub >= 1 and w_sub >= 1:
        mean_a = cv2.resize(mean_a, (w, h), interpolation=cv2.INTER_LINEAR)
        mean_b = cv2.resize(mean_b, (w, h), interpolation=cv2.INTER_LINEAR)
    return mean_a * I + mean_b


try:
    _cv_guided_filter = cv2.ximgproc.guidedFilter
    _HAS_XIMGPROC = True

    def _run_guided_filter(guide, src, radius, eps):
        return _cv_guided_filter(guide, src, radius, eps)
except AttributeError:
    _HAS_XIMGPROC = False

    def _run_guided_filter(guide, src, radius, eps):
        return _fast_guided_filter_impl(guide, src, radius, eps, s=4)

_DEFAULT_RUN_GUIDED_FILTER = _run_guided_filter

_GFG_TEMPLATE = np.array([[1, 2, 1], [2, 4, 2], [1, 2, 1]], dtype=np.float32) / 16.0
_SHIFT_KERNELS = [np.zeros((3, 3), np.float32) for _ in range(4)]
for _k, (_r, _c) in zip(_SHIFT_KERNELS, ((1, 2), (1, 0), (2, 1), (0, 1))):
    _k[_r, _c] = 1.0
GFG_THRESHOLD = 0.005


def gfg_gradient(gray):
    """Gaussian-like four-neighborhood gradient (GFG) operator."""
    kernels = _load_kernels()
    if kernels is not None and gray.dtype == np.float32:
        return kernels.gfg_gradient_exact(gray, GFG_THRESHOLD)
    p = cv2.filter2D(gray, cv2.CV_32F, _GFG_TEMPLATE, borderType=cv2.BORDER_REFLECT)
    g = np.zeros_like(p)
    for k in _SHIFT_KERNELS:
        g += np.abs(cv2.filter2D(gray, cv2.CV_32F, k, borderType=cv2.BORDER_REFLECT) - p)
    g *= 0.5
    g[g < GFG_THRESHOLD] = 0.0
    return g


def gfg_focus_map(gray, mean_ksize, gf_radius=5, gf_eps=0.3):
    """Compute final per-frame focus map IF."""
    kernels = _load_kernels()
    if kernels is not None and gray.dtype == np.float32 and (mean_ksize <= 1 or mean_ksize % 2 == 1):
        ia = kernels.gfg_focus_ia_exact(gray, int(mean_ksize), GFG_THRESHOLD)
        return _run_guided_filter(gray, ia, gf_radius, gf_eps)
    ia = cv2.absdiff(gray, cv2.blur(gray, (mean_ksize, mean_ksize)))
    g = gfg_gradient(gray)
    edge = g > 0
    ia[edge] = g[edge]
    return _run_guided_filter(gray, ia, gf_radius, gf_eps)


_DEFAULT_GFG_FOCUS_MAP = gfg_focus_map


class GfgDecision:
    """Streaming per-pixel winner selection with 3x3 Sobel tie-breaking."""

    def __init__(self, tie_eps=1e-6):
        self.tie_eps = float(tie_eps)
        self.val = self.idx = self.sob = None

    def update(self, i, afm):
        kernels = _load_kernels()
        if kernels is not None and afm.dtype == np.float32:
            afm_c = np.ascontiguousarray(afm)
            first = self.val is None
            if first:
                self.val = create_frame(afm_c.shape, np.float32)
                self.sob = create_frame(afm_c.shape, np.float32)
                self.idx = create_frame(afm_c.shape, np.int32)
            kernels.gfg_sobel_decision_rows(afm_c, self.val, self.sob, self.idx,
                                            int(i), self.tie_eps, first, 0, afm_c.shape[0])
            return

        gx = cv2.Sobel(afm, cv2.CV_32F, 1, 0, ksize=3)
        gy = cv2.Sobel(afm, cv2.CV_32F, 0, 1, ksize=3)
        sob = np.abs(gx) + np.abs(gy)
        if self.val is None:
            self.val = store_frame(afm.astype(np.float32, copy=False))
            self.idx = create_frame(afm.shape, np.int32)
            self.idx[...] = i
            self.sob = store_frame(sob)
            return
        diff = afm - self.val
        win = (diff > self.tie_eps) | ((np.abs(diff) <= self.tie_eps) & (sob > self.sob))
        self.val[win], self.sob[win], self.idx[win] = afm[win], sob[win], i


_DEFAULT_GFG_DECISION_UPDATE = GfgDecision.update


def gfg_decision_index(afms, tie_eps=1e-6):
    """Return per-pixel focus decision index map across ``afms``."""
    dec = GfgDecision(tie_eps)
    for i, afm in enumerate(afms):
        dec.update(i, afm)
    return dec.idx


def _norm_lut(raw):
    mode, arr = norm_mode_and_array(raw)
    return mode, arr, (_U8_NORM_LUT if mode == 0 else EMPTY_F32_LUT)


def _select_focus_channel(first_raw) -> int:
    with frame_region(first_raw) as pixels:
        if pixels.ndim == 2:
            return 0
        if pixels.ndim == 3 and pixels.shape[2] >= 3 and pixels.dtype in (np.uint8, np.uint16):
            return int(np.argmax([int(pixels[:, :, c].sum(dtype=np.uint64)) for c in range(3)]))
        if pixels.ndim == 3 and pixels.shape[2] >= 3 and np.issubdtype(pixels.dtype, np.floating):
            return int(np.argmax([float(pixels[:, :, c].sum(dtype=np.float64)) for c in range(3)]))
        first_norm = normalized_pixels(_ensure_color_image(pixels))
        return int(np.argmax(first_norm.sum(axis=(0, 1), dtype=np.float64)))


class _GfgRunner:
    """Cohesive streaming CPU runner for GFG-FGF focus stack fusion."""

    __slots__ = (
        'stack_ori', 'kernel_size', 'min_frame_focus', 'should_cancel', 'progress_callback',
        'scratch', 'focus_only', 'num_imgs', 'total_steps', 'h', 'w', 'out_dtype', 'kernels',
        'max_workers', 'pixels', 'hooks_unpatched', 'h_sub', 'w_sub', 'exact_div4',
        'odd_or_one_ksize', 'row_parallel', 'row_workers', 'frame_workers', 'stream_serial',
        'prefetch_slots', '_resolve_raw', 'channel_idx', 'g_msz', 'g_gsz', 'g_eps', 'r_sub',
        'strip_pool', 'idm_map', 'sum_fdms', 'imfu_result', 'wins', 'ymin', 'ymax', 'xmin', 'xmax',
    )

    def __init__(self, stack_ori, kernel_size, thread_count, min_frame_focus,
                 scratch, should_cancel, progress_callback, *, focus_only=False):
        from core.registration import carry_warp_accelerator
        from core.source_frames import resolve_frame, without_source_cache_growth

        self.stack_ori = stack_ori
        self.kernel_size = kernel_size
        self.min_frame_focus = min_frame_focus
        self.scratch = scratch
        self.should_cancel = should_cancel
        self.progress_callback = progress_callback
        self.focus_only = focus_only
        self.num_imgs = len(stack_ori)
        self.total_steps = self.num_imgs if focus_only else self.num_imgs * 2
        if self.progress_callback is not None:
            self.progress_callback(0, self.total_steps)

        self.h, self.w = stack_ori[0].shape[:2]
        self.out_dtype = fuse_output_dtype(stack_ori)
        self.kernels = _load_kernels()
        self.max_workers = resolve_workers(thread_count)
        self.pixels = self.h * self.w
        self.hooks_unpatched = (
            gfg_focus_map is _DEFAULT_GFG_FOCUS_MAP
            and GfgDecision.update is _DEFAULT_GFG_DECISION_UPDATE
            and _run_guided_filter is _DEFAULT_RUN_GUIDED_FILTER
            and not _HAS_XIMGPROC
        )
        self.h_sub, self.w_sub = self.h // 4, self.w // 4
        self.exact_div4 = self.h_sub >= 1 and self.w_sub >= 1 and (self.h % 4 == 0) and (self.w % 4 == 0)
        self.odd_or_one_ksize = kernel_size <= 1 or kernel_size % 2 == 1

        self.row_parallel = self.kernels is not None and self.pixels >= _ROW_PARALLEL_PIXELS and self.max_workers > 1
        self.row_workers = self.max_workers if self.row_parallel else 1
        frame_workers = 1 if (self.row_parallel or self.pixels >= 4_000_000) else min(self.max_workers, 8)
        self.frame_workers = memory_bounded_frame_workers(stack_ori, self.pixels, frame_workers)
        self.stream_serial = needs_serial_frames(stack_ori, self.pixels)
        self.prefetch_slots = (compute_prefetch_slots(self.num_imgs, self.pixels, 20, self.max_workers, max_slots=2)
                               if (self.row_parallel and self.num_imgs >= 2) else 0)
        self.g_msz, self.g_gsz, self.g_eps = int(kernel_size), 5, 0.3
        self.r_sub = max(1, int(self.g_gsz / 4))

        @carry_warp_accelerator
        def _resolve_raw(index, cancel_fn=None):
            cancel = cancel_fn if cancel_fn is not None else should_cancel
            _check_cancel_fn(cancel)
            with without_source_cache_growth():
                raw = resolve_frame(stack_ori[index], should_cancel=cancel)
            _check_cancel_fn(cancel)
            return raw

        self._resolve_raw = _resolve_raw
        first_raw = self._resolve_raw(0)
        self.channel_idx = _select_focus_channel(first_raw)
        del first_raw
        self.strip_pool = None
        self.idm_map = self.sum_fdms = self.imfu_result = None
        self.wins = self.ymin = self.ymax = self.xmin = self.xmax = None

    def _check_cancel(self):
        _check_cancel_fn(self.should_cancel)

    def _extract_channel(self, raw, out_buf=None, strip_exec=None):
        if self.kernels is not None and _valid_raw_channels(raw):
            if raw.shape[:2] != (self.h, self.w):
                raise ValueError("GFG-FGF requires frames with matching shapes")
            mode, arr, lut = _norm_lut(raw)
            out = out_buf if out_buf is not None else np.empty((self.h, self.w), dtype=np.float32)
            _dispatch_strips(strip_exec, self.row_workers, 0, self.h,
                             lambda s, e, c=arr, m=mode, lt=lut, o=out:
                                 self.kernels.extract_channel_rows(c, self.channel_idx, lt, m, o, s, e),
                             self._check_cancel)
            return out
        res = normalized_pixels(_ensure_color_image(raw), self.channel_idx)
        if out_buf is not None:
            out_buf[...] = res
            return out_buf
        return res

    def _compute_focus_scores(self):
        focus_vals = np.zeros(self.num_imgs, dtype=np.float32)
        if self.min_frame_focus <= 0:
            return focus_vals
        h, w = self.h, self.w
        if self.row_parallel:
            gray_scratch = np.empty((h, w), dtype=np.float32)
            for idx in range(self.num_imgs):
                raw = self._resolve_raw(idx)
                with frame_region(raw) as pixels:
                    self._extract_channel(pixels, gray_scratch, self.strip_pool)
                del raw
                if h > 2 and w > 2:
                    step = max(64, (h - 2 + self.row_workers - 1) // self.row_workers)
                    futs = [self.strip_pool.submit(self.kernels.scharr_focus_score_rows,
                                                   gray_scratch, y, min(h - 1, y + step))
                            for y in range(1, h - 1, step)]
                    focus_vals[idx] = np.float32(sum(f.result() for f in futs) / ((h - 2) * (w - 2)))
            del gray_scratch
            return focus_vals

        kx = np.array([[-3, -10, -3], [0, 0, 0], [3, 10, 3]], dtype=np.float32)
        ky = kx.T.copy()

        def compute_focus_score(idx):
            self._check_cancel()
            raw = self._resolve_raw(idx)
            try:
                with frame_region(raw) as pixels:
                    gray_img = self._extract_channel(pixels)
                    if self.kernels is not None:
                        return idx, float(self.kernels.scharr_focus_score_exact(gray_img))
                    gx = cv2.filter2D(gray_img, cv2.CV_32F, kx, borderType=cv2.BORDER_REFLECT)
                    gy = cv2.filter2D(gray_img, cv2.CV_32F, ky, borderType=cv2.BORDER_REFLECT)
                    return idx, np.mean(gx[1:-1, 1:-1] ** 2 + gy[1:-1, 1:-1] ** 2)
            finally:
                del raw

        with ThreadPoolExecutor(max_workers=self.frame_workers) as executor:
            for start in range(0, self.num_imgs, self.frame_workers):
                self._check_cancel()
                for i, val in executor.map(partial(run_with_scratch, self.scratch, compute_focus_score),
                                           range(start, min(self.num_imgs, start + self.frame_workers))):
                    self._check_cancel()
                    focus_vals[i] = val
        return focus_vals

    def _build_decision_map(self, focus_vals):
        h, w = self.h, self.w
        max_focus = (np.max(focus_vals) if self.num_imgs > 0 else 1.0) or 1.0
        scale = float(self.min_frame_focus)
        decision = GfgDecision()
        use_fused_pass2 = (self.kernels is not None and self.hooks_unpatched and self.exact_div4
                           and self.odd_or_one_ksize and self.row_parallel and self.out_dtype == np.uint8)

        if self.row_parallel and self.hooks_unpatched and self.odd_or_one_ksize:
            gray_buf = np.empty((h, w), dtype=np.float32)
            sub_or_ia = ((np.empty((self.h_sub, self.w_sub), dtype=np.float32),
                          np.empty((self.h_sub, self.w_sub), dtype=np.float32))
                         if use_fused_pass2 else np.empty((h, w), dtype=np.float32))
            val_buf, sob_buf, idx_buf = (
                create_frame((h, w), np.float32), create_frame((h, w), np.float32), create_frame((h, w), np.int32)
            )
            valid_k = [i for i in range(self.num_imgs) if not (scale > 0 and focus_vals[i] < scale * max_focus)]
            first_valid = True
            for i, raw in iter_prefetched_indices(
                valid_k, self.stack_ori, self.prefetch_slots, self.scratch, self._resolve_raw,
                self.should_cancel, progress_callback=self.progress_callback, progress_offset=0,
                total_steps=self.total_steps, total_items=self.num_imgs,
            ):
                with frame_region(raw) as pixels:
                    self._extract_channel(pixels, gray_buf, self.strip_pool)
                del raw
                fv = first_valid
                if use_fused_pass2:
                    I_sub, p_sub = sub_or_ia
                    _dispatch_strips(self.strip_pool, self.row_workers, 0, self.h_sub,
                                     lambda s, e, i_s=I_sub, p_s=p_sub: self.kernels.gfg_focus_ia_area4_rows(
                                         gray_buf, self.g_msz, GFG_THRESHOLD, i_s, p_s, s, e),
                                     self._check_cancel, min_rows=16)
                    ma, mb = self.kernels.fgf_coeffs_exact(I_sub, p_sub, self.r_sub, self.g_eps)
                    _dispatch_strips(self.strip_pool, self.row_workers, 0, h,
                                     lambda s, e, a=ma, b=mb, fi=i, f=fv:
                                         self.kernels.fgf_upsample4_sobel_decision_rows(
                                             a, b, gray_buf, val_buf, sob_buf, idx_buf,
                                             fi, decision.tie_eps, f, s, e),
                                     self._check_cancel, min_rows=64)
                    del ma, mb
                else:
                    _dispatch_strips(self.strip_pool, self.row_workers, 0, h,
                                     lambda s, e: self.kernels.gfg_focus_ia_rows(
                                         gray_buf, self.g_msz, GFG_THRESHOLD, sub_or_ia, s, e),
                                     self._check_cancel, min_rows=64)
                    afm = _run_guided_filter(gray_buf, sub_or_ia, self.g_gsz, self.g_eps)
                    _dispatch_strips(self.strip_pool, self.row_workers, 0, h,
                                     lambda s, e, a=afm, fi=i, f=fv:
                                         self.kernels.gfg_sobel_decision_rows(
                                             a, val_buf, sob_buf, idx_buf, fi, decision.tie_eps, f, s, e),
                                     self._check_cancel, min_rows=64)
                    del afm
                first_valid = False
            del gray_buf, sub_or_ia, val_buf, sob_buf
            if first_valid:
                idx_buf[...] = 0
            return idx_buf

        def compute_afm_map(i):
            self._check_cancel()
            if scale > 0 and focus_vals[i] < scale * max_focus:
                return i, None
            raw = self._resolve_raw(i)
            try:
                with frame_region(raw) as pixels:
                    gray_img = self._extract_channel(pixels)
                    afm = gfg_focus_map(gray_img, self.g_msz, self.g_gsz, self.g_eps)
                    del gray_img
            finally:
                del raw
            return i, afm

        with ThreadPoolExecutor(max_workers=self.frame_workers) as executor:
            for start in range(0, self.num_imgs, self.frame_workers):
                self._check_cancel()
                for i, res in executor.map(partial(run_with_scratch, self.scratch, compute_afm_map),
                                           range(start, min(self.num_imgs, start + self.frame_workers))):
                    self._check_cancel()
                    if res is not None:
                        decision.update(i, res)
                    del res
                    if self.progress_callback is not None:
                        self.progress_callback(i + 1, self.total_steps)
        if decision.idx is None:
            decision.update(0, np.zeros((h, w), np.float32))
        return decision.idx

    def _accumulate_raw(self, raw, fdm_weight):
        if self.kernels is not None and _valid_raw_channels(raw):
            mode, arr, lut = _norm_lut(raw)
            self.kernels.accumulate_gfg(arr, lut, mode, fdm_weight, self.imfu_result, self.sum_fdms)
            return
        np.add(self.sum_fdms, fdm_weight, out=self.sum_fdms)
        image = _ensure_color_image(raw)
        for row_s in range(0, self.h, 128):
            self._check_cancel()
            rows_sl = slice(row_s, min(self.h, row_s + 128))
            self.imfu_result[rows_sl] += normalized_pixels(image, rows=rows_sl) * fdm_weight[rows_sl, :, None]

    def _fuse_active_roi_frame(self, i, raw, strip_exec):
        if not (_valid_raw_channels(raw) and raw.dtype in (np.uint8, np.uint16, np.float32, np.float64)):
            guide = self._extract_channel(raw, strip_exec=strip_exec)
            fdm = _run_guided_filter(guide, (self.idm_map == i).astype(np.float32), self.g_gsz, self.g_eps)
            del guide
            self._accumulate_raw(raw, fdm)
            del fdm
            return
        mode, arr, lut = _norm_lut(raw)
        win_sy0, win_sy1 = int(self.ymin[i]) >> 2, (int(self.ymax[i]) >> 2) + 1
        win_sx0, win_sx1 = int(self.xmin[i]) >> 2, (int(self.xmax[i]) >> 2) + 1
        say0, say1, smy0, smy1 = _gf_bounds(win_sy0, win_sy1 - 1, self.r_sub, self.h_sub)
        sax0, sax1, smx0, smx1 = _gf_bounds(win_sx0, win_sx1 - 1, self.r_sub, self.w_sub)
        sub_y0, sub_y1 = reflect_span(say0, say1, self.r_sub, self.h_sub, reflect101=True)
        sub_x0, sub_x1 = reflect_span(sax0, sax1, self.r_sub, self.w_sub, reflect101=True)
        sub_h, sub_w = sub_y1 - sub_y0, sub_x1 - sub_x0
        I_sub, p_sub = np.empty((sub_h, sub_w), dtype=np.float32), np.empty((sub_h, sub_w), dtype=np.float32)
        _dispatch_strips(strip_exec, self.row_workers, 0, sub_h,
                         lambda s, e, arr=arr, I_sub=I_sub, p_sub=p_sub: self.kernels.area4_channel_and_mask_roi(
                             arr, lut, mode, self.channel_idx, self.idm_map, i,
                             sub_y0, sub_x0, sub_h, sub_w, I_sub, p_sub, s, e),
                         self._check_cancel, min_rows=16)
        mean_a, mean_b = self.kernels.fgf_coeffs_exact_roi(
            I_sub, p_sub, self.h_sub, self.w_sub, sub_y0, sub_x0, say0, say1, sax0, sax1,
            smy0, smy1, smx0, smx1, self.r_sub, self.g_eps,
        )
        del I_sub, p_sub
        out_y0, out_y1 = max(0, smy0 * 4 - 4), min(self.h, smy1 * 4 + 4)
        out_x0, out_x1 = max(0, smx0 * 4 - 4), min(self.w, smx1 * 4 + 4)
        _dispatch_strips(strip_exec, self.row_workers, out_y0, out_y1,
                         lambda s, e, arr=arr, mean_a=mean_a, mean_b=mean_b: self.kernels.upsample4_accum_roi_rows(
                             arr, lut, mode, self.channel_idx, mean_a, mean_b, self.h_sub, self.w_sub,
                             smy0, smy1, smx0, smx1, out_x0, out_x1, self.imfu_result, self.sum_fdms, s, e),
                         self._check_cancel, min_rows=64)
        del arr, mean_a, mean_b

    def _pass3_accumulate(self):
        use_fast_roi_pass3 = (self.kernels is not None and not _HAS_XIMGPROC
                              and _run_guided_filter is _DEFAULT_RUN_GUIDED_FILTER
                              and self.exact_div4 and self.out_dtype == np.uint8)
        if use_fast_roi_pass3:
            active_k = [i for i in range(self.num_imgs) if self.wins[i]]
            for i, raw in iter_prefetched_indices(
                active_k, self.stack_ori, self.prefetch_slots, self.scratch, self._resolve_raw,
                self.should_cancel, progress_callback=self.progress_callback, progress_offset=self.num_imgs,
                total_steps=self.total_steps, total_items=self.num_imgs,
            ):
                with frame_region(raw) as pixels:
                    self._fuse_active_roi_frame(i, pixels, self.strip_pool)
                del raw
            return
        if self.stream_serial:
            for i in range(self.num_imgs):
                self._check_cancel()
                if self.wins[i]:
                    raw = self._resolve_raw(i)
                    fdm = None
                    try:
                        with frame_region(raw) as pixels:
                            guide = self._extract_channel(pixels)
                            fdm = _run_guided_filter(guide, (self.idm_map == i).astype(np.float32), self.g_gsz, self.g_eps)
                            del guide
                            self._accumulate_raw(pixels, fdm)
                    finally:
                        del raw, fdm
                if self.progress_callback is not None:
                    self.progress_callback(self.num_imgs + i + 1, self.total_steps)
            return

        def compute_fusion_component(i):
            self._check_cancel()
            if not self.wins[i]:
                return None
            raw = self._resolve_raw(i)
            with frame_region(raw) as pixels:
                guide = self._extract_channel(pixels)
                fdm = _run_guided_filter(guide, (self.idm_map == i).astype(np.float32), self.g_gsz, self.g_eps)
                del guide
            return i, raw, fdm

        with ThreadPoolExecutor(max_workers=self.frame_workers) as executor:
            for start in range(0, self.num_imgs, self.frame_workers):
                self._check_cancel()
                stop = min(self.num_imgs, start + self.frame_workers)
                active = [i for i in range(start, stop) if self.wins[i]]
                for res in executor.map(partial(run_with_scratch, self.scratch, compute_fusion_component), active):
                    self._check_cancel()
                    if res is None:
                        continue
                    _i, raw, fdm_weight = res
                    try:
                        with frame_region(raw) as pixels:
                            self._accumulate_raw(pixels, fdm_weight)
                    finally:
                        del raw, res, fdm_weight
                if self.progress_callback is not None:
                    self.progress_callback(self.num_imgs + stop, self.total_steps)

    def _fill_zero_fallback(self, zero_mask, i, raw):
        image = _ensure_color_image(raw)
        for row_s in range(0, self.h, 128):
            self._check_cancel()
            rows_sl = slice(row_s, min(self.h, row_s + 128))
            sel = zero_mask[rows_sl] & (self.idm_map[rows_sl] == i)
            np.copyto(self.imfu_result[rows_sl], normalized_pixels(image, rows=rows_sl), where=sel[:, :, None])

    def _normalize_and_quantize(self):
        h, w = self.h, self.w
        out = create_frame((h, w, 3), self.out_dtype)
        if self.kernels is not None:
            if self.row_parallel:
                step = max(64, (h + self.row_workers - 1) // self.row_workers)
                futs = [self.strip_pool.submit(self.kernels.normalize_gfg_rows,
                                               self.imfu_result, self.sum_fdms, y, min(h, y + step))
                        for y in range(0, h, step)]
                has_zero = any(f.result() for f in futs)
            else:
                has_zero = False
                for row_s in range(0, h, 128):
                    self._check_cancel()
                    has_zero |= self.kernels.normalize_gfg_rows(self.imfu_result, self.sum_fdms, row_s, min(h, row_s + 128))
            if has_zero:
                zero_mask = self.sum_fdms <= 1e-6
                for i in np.unique(self.idm_map[zero_mask]):
                    raw = self._resolve_raw(int(i))
                    try:
                        with frame_region(raw) as pixels:
                            if _valid_raw_channels(pixels):
                                mode, arr, lut = _norm_lut(pixels)
                                for row_s in range(0, h, 128):
                                    self._check_cancel()
                                    self.kernels.fill_zero_weight_rows(arr, lut, mode, self.idm_map, self.sum_fdms, int(i),
                                                                       self.imfu_result, row_s, min(h, row_s + 128))
                            else:
                                self._fill_zero_fallback(zero_mask, i, pixels)
                    finally:
                        del raw
            if self.row_parallel:
                _dispatch_strips(self.strip_pool, self.row_workers, 0, h,
                                 lambda s, e: self.kernels.quantize_gfg_rows(self.imfu_result, out, s, e),
                                 self._check_cancel, min_rows=64)
            else:
                for row_s in range(0, h, 128):
                    self._check_cancel()
                    self.kernels.quantize_gfg_rows(self.imfu_result, out, row_s, min(h, row_s + 128))
            return out

        nonzero_mask = create_frame((h, w), np.bool_)
        for row_s in range(0, h, 128):
            self._check_cancel()
            rows_sl = slice(row_s, min(h, row_s + 128))
            nonzero_mask[rows_sl] = self.sum_fdms[rows_sl] > 1e-6
        for c in range(3):
            self._check_cancel()
            ch_data = self.imfu_result[:, :, c]
            np.divide(ch_data, self.sum_fdms, out=ch_data, where=nonzero_mask)
        if not nonzero_mask.all():
            zero_mask = ~nonzero_mask
            for i in np.unique(self.idm_map[zero_mask]):
                raw = self._resolve_raw(int(i))
                try:
                    with frame_region(raw) as pixels:
                        self._fill_zero_fallback(zero_mask, i, pixels)
                finally:
                    del raw
        for c in range(3):
            ch_data = self.imfu_result[:, :, c]
            for row_s in range(0, h, 128):
                self._check_cancel()
                rows_sl = slice(row_s, min(h, row_s + 128))
                np.multiply(ch_data[rows_sl], 255.0, out=ch_data[rows_sl])
                np.clip(ch_data[rows_sl], 0, 255, out=ch_data[rows_sl])
                out[rows_sl, :, c] = ch_data[rows_sl]
        return out

    def run(self):
        self.strip_pool = ThreadPoolExecutor(max_workers=self.row_workers) if self.row_parallel else None
        try:
            focus_vals = self._compute_focus_scores()
            self.idm_map = self._build_decision_map(focus_vals)
            if self.focus_only:
                self._check_cancel()
                return self.idm_map
            self.sum_fdms = create_frame((self.h, self.w), np.float32)
            self.imfu_result = create_frame((self.h, self.w, 3), np.float32)
            self.sum_fdms[...], self.imfu_result[...] = 0, 0
            if self.kernels is not None:
                self.wins, self.ymin, self.ymax, self.xmin, self.xmax = reduce_active_bboxes(
                    self.row_parallel, self.strip_pool, self.row_workers, self.h, self.w, self.num_imgs,
                    self.kernels.active_bboxes_i32_rows, self.idm_map,
                )
            else:
                self.wins = np.bincount(self.idm_map.ravel(), minlength=self.num_imgs)
            self._pass3_accumulate()
            return self._normalize_and_quantize()
        finally:
            if self.strip_pool is not None:
                self.strip_pool.shutdown(wait=True, cancel_futures=True)


def gfgfgf_impl(input_source, img_resize=None, kernel_size=7, thread_count: int = None,
                min_frame_focus=0.0, should_cancel=None, progress_callback=None,
                use_gpu: bool = False, device_callback=None, device_ingest=None, device_epilogue=None,
                *, _focus_only=False):
    """GFG-FGF focus stack fusion (OpenCL GPU with multi-core streaming CPU fallback)."""
    _check_cancel_fn(should_cancel)
    from fusion_methods.openfocus_ab import _collect_directory_sources, _require_fusion_frames

    scratch = capture_scratch()
    if isinstance(input_source, str):
        if not os.path.exists(input_source):
            raise ValueError(f"Path not found: {input_source}")
        stack_ori, _ = _collect_directory_sources(input_source, should_cancel)
    else:
        stack_ori = input_source

    _require_fusion_frames(stack_ori)
    progress_callback = monotonic_progress(progress_callback)

    if use_gpu and not _focus_only:
        from fusion_methods._openfocus_gpu_gfg import GpuGfg
        kw = {'device_ingest': device_ingest} if device_ingest is not None else {}
        result = try_gpu_fuse(GpuGfg, stack_ori, img_resize, kernel_size, min_frame_focus,
                              should_cancel=should_cancel, progress_callback=progress_callback,
                              device_callback=device_callback, **kw)
        if result is not None:
            return result
    from fusion_methods._gpu_ingest_helper import require_streaming_device_path
    require_streaming_device_path(device_ingest, False, 'GFG-FGF')

    if img_resize is not None and (stack_ori[0].shape[1], stack_ori[0].shape[0]) != img_resize:
        from core.source_frames import process_frame
        source_frames = stack_ori
        shape = (img_resize[1], img_resize[0], 3)
        stack_ori = [
            (_check_cancel_fn(should_cancel), process_frame(
                img, lambda image: cv2.resize(_ensure_color_image(image), img_resize),
                shape=shape, should_cancel=should_cancel,
            ))[1]
            for img in stack_ori
        ]
        for pos, (frame, source) in enumerate(zip(stack_ori, source_frames)):
            stack_ori[pos] = _dc_replace(frame, source=source)

    out = _GfgRunner(
        stack_ori, kernel_size, thread_count, min_frame_focus,
        scratch, should_cancel, progress_callback, focus_only=_focus_only,
    ).run()
    _check_cancel_fn(should_cancel)
    if _focus_only:
        return out
    if progress_callback is not None:
        progress_callback(len(stack_ori) * 2, len(stack_ori) * 2)
    if device_callback is not None:
        device_callback('CPU')
    return out
