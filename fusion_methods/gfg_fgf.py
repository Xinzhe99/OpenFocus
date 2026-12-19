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


def gfgfgf_impl(input_source, img_resize=None, kernel_size=7, thread_count: int = None,
                min_frame_focus=0.0, should_cancel=None, progress_callback=None,
                use_gpu: bool = False, device_callback=None, device_ingest=None, device_epilogue=None,
                *, _focus_only=False):
    """GFG-FGF focus stack fusion (OpenCL GPU with multi-core streaming CPU fallback)."""
    check_cancel = lambda: _check_cancel_fn(should_cancel)
    check_cancel()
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

    from core.registration import carry_warp_accelerator
    from core.source_frames import process_frame, resolve_frame, without_source_cache_growth

    if img_resize is not None and (stack_ori[0].shape[1], stack_ori[0].shape[0]) != img_resize:
        source_frames = stack_ori
        shape = (img_resize[1], img_resize[0], 3)
        stack_ori = [
            (check_cancel(), process_frame(
                img, lambda image: cv2.resize(_ensure_color_image(image), img_resize),
                shape=shape, should_cancel=should_cancel,
            ))[1]
            for img in stack_ori
        ]
        for pos, (frame, source) in enumerate(zip(stack_ori, source_frames)):
            stack_ori[pos] = _dc_replace(frame, source=source)

    num_imgs = len(stack_ori)
    total_steps = num_imgs if _focus_only else num_imgs * 2
    if progress_callback is not None:
        progress_callback(0, total_steps)

    h, w = stack_ori[0].shape[:2]
    out_dtype = fuse_output_dtype(stack_ori)
    kernels = _load_kernels()
    max_workers = resolve_workers(thread_count)
    pixels = h * w
    hooks_unpatched = (
        gfg_focus_map is _DEFAULT_GFG_FOCUS_MAP
        and GfgDecision.update is _DEFAULT_GFG_DECISION_UPDATE
        and _run_guided_filter is _DEFAULT_RUN_GUIDED_FILTER
        and not _HAS_XIMGPROC
    )
    h_sub, w_sub = h // 4, w // 4
    exact_div4 = h_sub >= 1 and w_sub >= 1 and (h % 4 == 0) and (w % 4 == 0)
    odd_or_one_ksize = kernel_size <= 1 or kernel_size % 2 == 1

    row_parallel = kernels is not None and pixels >= _ROW_PARALLEL_PIXELS and max_workers > 1
    row_workers = max_workers if row_parallel else 1
    frame_workers = 1 if (row_parallel or pixels >= 4_000_000) else min(max_workers, 8)
    frame_workers = memory_bounded_frame_workers(stack_ori, pixels, frame_workers)
    # ``pixels`` is rebound to a borrowed image region below; capture the flag now.
    stream_serial = needs_serial_frames(stack_ori, pixels)
    prefetch_slots = (compute_prefetch_slots(num_imgs, pixels, 20, max_workers, max_slots=2)
                      if (row_parallel and num_imgs >= 2) else 0)

    @carry_warp_accelerator
    def _resolve_raw(index, cancel_fn=None):
        cancel = cancel_fn if cancel_fn is not None else should_cancel
        _check_cancel_fn(cancel)
        with without_source_cache_growth():
            raw = resolve_frame(stack_ori[index], should_cancel=cancel)
        _check_cancel_fn(cancel)
        return raw

    def _extract_channel_from_raw(raw, ch, out_buf=None, strip_exec=None):
        if kernels is not None and _valid_raw_channels(raw):
            if raw.shape[:2] != (h, w):
                raise ValueError("GFG-FGF requires frames with matching shapes")
            mode, arr, lut = _norm_lut(raw)
            out = out_buf if out_buf is not None else np.empty((h, w), dtype=np.float32)
            _dispatch_strips(strip_exec, row_workers, 0, h,
                             lambda s, e, c=arr, m=mode, lt=lut, o=out:
                                 kernels.extract_channel_rows(c, ch, lt, m, o, s, e),
                             check_cancel)
            return out
        res = normalized_pixels(_ensure_color_image(raw), ch)
        if out_buf is not None:
            out_buf[...] = res
            return out_buf
        return res

    first_raw = _resolve_raw(0)
    with frame_region(first_raw) as pixels:
        if pixels.ndim == 2:
            channel_idx = 0
        elif pixels.ndim == 3 and pixels.shape[2] >= 3 and pixels.dtype in (np.uint8, np.uint16):
            channel_idx = int(np.argmax([int(pixels[:, :, c].sum(dtype=np.uint64)) for c in range(3)]))
        elif pixels.ndim == 3 and pixels.shape[2] >= 3 and np.issubdtype(pixels.dtype, np.floating):
            channel_idx = int(np.argmax([float(pixels[:, :, c].sum(dtype=np.float64)) for c in range(3)]))
        else:
            first_norm = normalized_pixels(_ensure_color_image(pixels))
            channel_idx = int(np.argmax(first_norm.sum(axis=(0, 1), dtype=np.float64)))
            del first_norm
    del first_raw

    strip_pool = ThreadPoolExecutor(max_workers=row_workers) if row_parallel else None
    try:
        kx = np.array([[-3, -10, -3], [0, 0, 0], [3, 10, 3]], dtype=np.float32)
        ky = kx.T.copy()
        focus_vals = np.zeros(num_imgs, dtype=np.float32)

        def compute_focus_score(idx):
            check_cancel()
            raw = _resolve_raw(idx)
            try:
                with frame_region(raw) as pixels:
                    gray_img = _extract_channel_from_raw(pixels, channel_idx)
                    if kernels is not None:
                        return idx, float(kernels.scharr_focus_score_exact(gray_img))
                    gx = cv2.filter2D(gray_img, cv2.CV_32F, kx, borderType=cv2.BORDER_REFLECT)
                    gy = cv2.filter2D(gray_img, cv2.CV_32F, ky, borderType=cv2.BORDER_REFLECT)
                    return idx, np.mean(gx[1:-1, 1:-1] ** 2 + gy[1:-1, 1:-1] ** 2)
            finally:
                del raw

        if min_frame_focus > 0:
            if row_parallel:
                gray_scratch = np.empty((h, w), dtype=np.float32)
                for idx in range(num_imgs):
                    raw = _resolve_raw(idx)
                    with frame_region(raw) as pixels:
                        _extract_channel_from_raw(pixels, channel_idx, gray_scratch, strip_pool)
                    del raw
                    if h > 2 and w > 2:
                        step = max(64, (h - 2 + row_workers - 1) // row_workers)
                        futs = [strip_pool.submit(kernels.scharr_focus_score_rows, gray_scratch, y, min(h - 1, y + step))
                                for y in range(1, h - 1, step)]
                        focus_vals[idx] = np.float32(sum(f.result() for f in futs) / ((h - 2) * (w - 2)))
                del gray_scratch
            else:
                with ThreadPoolExecutor(max_workers=frame_workers) as executor:
                    for start in range(0, num_imgs, frame_workers):
                        check_cancel()
                        for i, val in executor.map(partial(run_with_scratch, scratch, compute_focus_score),
                                                   range(start, min(num_imgs, start + frame_workers))):
                            check_cancel()
                            focus_vals[i] = val

        max_focus = (np.max(focus_vals) if num_imgs > 0 else 1.0) or 1.0
        scale = float(min_frame_focus)
        g_msz, g_gsz, g_eps = int(kernel_size), 5, 0.3
        r_sub = max(1, int(g_gsz / 4))

        decision = GfgDecision()
        use_fused_pass2 = (kernels is not None and hooks_unpatched and exact_div4
                           and odd_or_one_ksize and row_parallel and out_dtype == np.uint8)

        if row_parallel and hooks_unpatched and odd_or_one_ksize:
            gray_buf = np.empty((h, w), dtype=np.float32)
            sub_or_ia = ((np.empty((h_sub, w_sub), dtype=np.float32), np.empty((h_sub, w_sub), dtype=np.float32))
                         if use_fused_pass2 else np.empty((h, w), dtype=np.float32))
            val_buf, sob_buf, idx_buf = (
                create_frame((h, w), np.float32), create_frame((h, w), np.float32), create_frame((h, w), np.int32)
            )
            valid_k = [i for i in range(num_imgs) if not (scale > 0 and focus_vals[i] < scale * max_focus)]
            first_valid = True
            for i, raw in iter_prefetched_indices(
                valid_k, stack_ori, prefetch_slots, scratch, _resolve_raw, should_cancel,
                progress_callback=progress_callback, progress_offset=0,
                total_steps=total_steps, total_items=num_imgs,
            ):
                with frame_region(raw) as pixels:
                    _extract_channel_from_raw(pixels, channel_idx, gray_buf, strip_pool)
                del raw
                fv = first_valid
                if use_fused_pass2:
                    I_sub, p_sub = sub_or_ia
                    _dispatch_strips(strip_pool, row_workers, 0, h_sub,
                                     lambda s, e: kernels.gfg_focus_ia_area4_rows(
                                         gray_buf, g_msz, GFG_THRESHOLD, I_sub, p_sub, s, e),
                                     check_cancel, min_rows=16)
                    ma, mb = kernels.fgf_coeffs_exact(I_sub, p_sub, r_sub, g_eps)
                    _dispatch_strips(strip_pool, row_workers, 0, h,
                                     lambda s, e, a=ma, b=mb, fi=i, f=fv:
                                         kernels.fgf_upsample4_sobel_decision_rows(
                                             a, b, gray_buf, val_buf, sob_buf, idx_buf,
                                             fi, decision.tie_eps, f, s, e),
                                     check_cancel, min_rows=64)
                    del ma, mb
                else:
                    _dispatch_strips(strip_pool, row_workers, 0, h,
                                     lambda s, e: kernels.gfg_focus_ia_rows(
                                         gray_buf, g_msz, GFG_THRESHOLD, sub_or_ia, s, e),
                                     check_cancel, min_rows=64)
                    afm = _run_guided_filter(gray_buf, sub_or_ia, g_gsz, g_eps)
                    _dispatch_strips(strip_pool, row_workers, 0, h,
                                     lambda s, e, a=afm, fi=i, f=fv:
                                         kernels.gfg_sobel_decision_rows(
                                             a, val_buf, sob_buf, idx_buf, fi, decision.tie_eps, f, s, e),
                                     check_cancel, min_rows=64)
                    del afm
                first_valid = False
            del gray_buf, sub_or_ia, val_buf, sob_buf
            if first_valid:
                idx_buf[...] = 0
            idm_map = idx_buf
            del decision
        else:
            def compute_afm_map(i):
                check_cancel()
                if scale > 0 and focus_vals[i] < scale * max_focus:
                    return i, None
                raw = _resolve_raw(i)
                try:
                    with frame_region(raw) as pixels:
                        gray_img = _extract_channel_from_raw(pixels, channel_idx)
                        afm = gfg_focus_map(gray_img, g_msz, g_gsz, g_eps)
                        del gray_img
                finally:
                    del raw
                return i, afm

            with ThreadPoolExecutor(max_workers=frame_workers) as executor:
                for start in range(0, num_imgs, frame_workers):
                    check_cancel()
                    for i, res in executor.map(partial(run_with_scratch, scratch, compute_afm_map),
                                               range(start, min(num_imgs, start + frame_workers))):
                        check_cancel()
                        if res is not None:
                            decision.update(i, res)
                        del res
                        if progress_callback is not None:
                            progress_callback(i + 1, total_steps)
            if decision.idx is None:
                decision.update(0, np.zeros((h, w), np.float32))
            idm_map = decision.idx
            del decision

        if _focus_only:
            check_cancel()
            return idm_map

        sum_fdms, imfu_result = create_frame((h, w), np.float32), create_frame((h, w, 3), np.float32)
        sum_fdms[...], imfu_result[...] = 0, 0
        if kernels is not None:
            wins, ymin, ymax, xmin, xmax = reduce_active_bboxes(
                row_parallel, strip_pool, row_workers, h, w, num_imgs,
                kernels.active_bboxes_i32_rows, idm_map,
            )
        else:
            wins = np.bincount(idm_map.ravel(), minlength=num_imgs)

        use_fast_roi_pass3 = (kernels is not None and not _HAS_XIMGPROC
                              and _run_guided_filter is _DEFAULT_RUN_GUIDED_FILTER
                              and exact_div4 and out_dtype == np.uint8)

        def _accumulate_raw(raw, fdm_weight):
            if kernels is not None and _valid_raw_channels(raw):
                mode, arr, lut = _norm_lut(raw)
                kernels.accumulate_gfg(arr, lut, mode, fdm_weight, imfu_result, sum_fdms)
                return
            np.add(sum_fdms, fdm_weight, out=sum_fdms)
            image = _ensure_color_image(raw)
            for row_s in range(0, h, 128):
                check_cancel()
                rows_sl = slice(row_s, min(h, row_s + 128))
                imfu_result[rows_sl] += normalized_pixels(image, rows=rows_sl) * fdm_weight[rows_sl, :, None]

        def _fuse_active_roi_frame(i, raw, strip_exec):
            if not (_valid_raw_channels(raw) and raw.dtype in (np.uint8, np.uint16, np.float32, np.float64)):
                guide = _extract_channel_from_raw(raw, channel_idx, strip_exec=strip_exec)
                fdm = _run_guided_filter(guide, (idm_map == i).astype(np.float32), g_gsz, g_eps)
                del guide
                _accumulate_raw(raw, fdm)
                del fdm
                return
            mode, arr, lut = _norm_lut(raw)
            win_sy0, win_sy1 = int(ymin[i]) >> 2, (int(ymax[i]) >> 2) + 1
            win_sx0, win_sx1 = int(xmin[i]) >> 2, (int(xmax[i]) >> 2) + 1
            say0, say1, smy0, smy1 = _gf_bounds(win_sy0, win_sy1 - 1, r_sub, h_sub)
            sax0, sax1, smx0, smx1 = _gf_bounds(win_sx0, win_sx1 - 1, r_sub, w_sub)
            sub_y0, sub_y1 = reflect_span(say0, say1, r_sub, h_sub, reflect101=True)
            sub_x0, sub_x1 = reflect_span(sax0, sax1, r_sub, w_sub, reflect101=True)
            sub_h, sub_w = sub_y1 - sub_y0, sub_x1 - sub_x0
            I_sub, p_sub = np.empty((sub_h, sub_w), dtype=np.float32), np.empty((sub_h, sub_w), dtype=np.float32)
            _dispatch_strips(strip_exec, row_workers, 0, sub_h,
                             lambda s, e, arr=arr, I_sub=I_sub, p_sub=p_sub: kernels.area4_channel_and_mask_roi(
                                 arr, lut, mode, channel_idx, idm_map, i,
                                 sub_y0, sub_x0, sub_h, sub_w, I_sub, p_sub, s, e),
                             check_cancel, min_rows=16)
            mean_a, mean_b = kernels.fgf_coeffs_exact_roi(
                I_sub, p_sub, h_sub, w_sub, sub_y0, sub_x0, say0, say1, sax0, sax1,
                smy0, smy1, smx0, smx1, r_sub, g_eps,
            )
            del I_sub, p_sub
            out_y0, out_y1 = max(0, smy0 * 4 - 4), min(h, smy1 * 4 + 4)
            out_x0, out_x1 = max(0, smx0 * 4 - 4), min(w, smx1 * 4 + 4)
            _dispatch_strips(strip_exec, row_workers, out_y0, out_y1,
                             lambda s, e, arr=arr, mean_a=mean_a, mean_b=mean_b: kernels.upsample4_accum_roi_rows(
                                 arr, lut, mode, channel_idx, mean_a, mean_b, h_sub, w_sub,
                                 smy0, smy1, smx0, smx1, out_x0, out_x1, imfu_result, sum_fdms, s, e),
                             check_cancel, min_rows=64)
            del arr, mean_a, mean_b

        if use_fast_roi_pass3:
            active_k = [i for i in range(num_imgs) if wins[i]]
            for i, raw in iter_prefetched_indices(
                active_k, stack_ori, prefetch_slots, scratch, _resolve_raw, should_cancel,
                progress_callback=progress_callback, progress_offset=num_imgs,
                total_steps=total_steps, total_items=num_imgs,
            ):
                with frame_region(raw) as pixels:
                    _fuse_active_roi_frame(i, pixels, strip_pool)
                del raw
        else:
            if stream_serial:
                # Stream one frame at a time so peak RAM stays O(frame), never O(stack).
                for i in range(num_imgs):
                    check_cancel()
                    if wins[i]:
                        raw = _resolve_raw(i)
                        fdm = None
                        try:
                            with frame_region(raw) as pixels:
                                guide = _extract_channel_from_raw(pixels, channel_idx)
                                fdm = _run_guided_filter(guide, (idm_map == i).astype(np.float32), g_gsz, g_eps)
                                del guide
                                _accumulate_raw(pixels, fdm)
                        finally:
                            del raw, fdm
                    if progress_callback is not None:
                        progress_callback(num_imgs + i + 1, total_steps)
            else:
                def compute_fusion_component(i):
                    check_cancel()
                    if not wins[i]:
                        return None
                    raw = _resolve_raw(i)
                    with frame_region(raw) as pixels:
                        guide = _extract_channel_from_raw(pixels, channel_idx)
                        fdm = _run_guided_filter(guide, (idm_map == i).astype(np.float32), g_gsz, g_eps)
                        del guide
                    return i, raw, fdm

                with ThreadPoolExecutor(max_workers=frame_workers) as executor:
                    for start in range(0, num_imgs, frame_workers):
                        check_cancel()
                        stop = min(num_imgs, start + frame_workers)
                        active = [i for i in range(start, stop) if wins[i]]
                        for res in executor.map(partial(run_with_scratch, scratch, compute_fusion_component), active):
                            check_cancel()
                            if res is None:
                                continue
                            _i, raw, fdm_weight = res
                            try:
                                with frame_region(raw) as pixels:
                                    _accumulate_raw(pixels, fdm_weight)
                            finally:
                                del raw, res, fdm_weight
                        if progress_callback is not None:
                            progress_callback(num_imgs + stop, total_steps)

        def _fill_zero_fallback(zero_mask, i, raw):
            image = _ensure_color_image(raw)
            for row_s in range(0, h, 128):
                check_cancel()
                rows_sl = slice(row_s, min(h, row_s + 128))
                sel = zero_mask[rows_sl] & (idm_map[rows_sl] == i)
                np.copyto(imfu_result[rows_sl], normalized_pixels(image, rows=rows_sl), where=sel[:, :, None])

        out = create_frame((h, w, 3), out_dtype)
        if kernels is not None:
            if row_parallel:
                step = max(64, (h + row_workers - 1) // row_workers)
                futs = [strip_pool.submit(kernels.normalize_gfg_rows, imfu_result, sum_fdms, y, min(h, y + step))
                        for y in range(0, h, step)]
                has_zero = any(f.result() for f in futs)
            else:
                has_zero = False
                for row_s in range(0, h, 128):
                    check_cancel()
                    has_zero |= kernels.normalize_gfg_rows(imfu_result, sum_fdms, row_s, min(h, row_s + 128))
            if has_zero:
                zero_mask = sum_fdms <= 1e-6
                for i in np.unique(idm_map[zero_mask]):
                    raw = _resolve_raw(int(i))
                    try:
                        with frame_region(raw) as pixels:
                            if _valid_raw_channels(pixels):
                                mode, arr, lut = _norm_lut(pixels)
                                for row_s in range(0, h, 128):
                                    check_cancel()
                                    kernels.fill_zero_weight_rows(arr, lut, mode, idm_map, sum_fdms, int(i),
                                                                  imfu_result, row_s, min(h, row_s + 128))
                            else:
                                _fill_zero_fallback(zero_mask, i, pixels)
                    finally:
                        del raw
            if row_parallel:
                _dispatch_strips(strip_pool, row_workers, 0, h,
                                 lambda s, e: kernels.quantize_gfg_rows(imfu_result, out, s, e),
                                 check_cancel, min_rows=64)
            else:
                for row_s in range(0, h, 128):
                    check_cancel()
                    kernels.quantize_gfg_rows(imfu_result, out, row_s, min(h, row_s + 128))
        else:
            nonzero_mask = create_frame((h, w), np.bool_)
            for row_s in range(0, h, 128):
                check_cancel()
                rows_sl = slice(row_s, min(h, row_s + 128))
                nonzero_mask[rows_sl] = sum_fdms[rows_sl] > 1e-6
            for c in range(3):
                check_cancel()
                ch_data = imfu_result[:, :, c]
                np.divide(ch_data, sum_fdms, out=ch_data, where=nonzero_mask)
            if not nonzero_mask.all():
                zero_mask = ~nonzero_mask
                for i in np.unique(idm_map[zero_mask]):
                    raw = _resolve_raw(int(i))
                    try:
                        with frame_region(raw) as pixels:
                            _fill_zero_fallback(zero_mask, i, pixels)
                    finally:
                        del raw
            for c in range(3):
                ch_data = imfu_result[:, :, c]
                for row_s in range(0, h, 128):
                    check_cancel()
                    rows_sl = slice(row_s, min(h, row_s + 128))
                    np.multiply(ch_data[rows_sl], 255.0, out=ch_data[rows_sl])
                    np.clip(ch_data[rows_sl], 0, 255, out=ch_data[rows_sl])
                    out[rows_sl, :, c] = ch_data[rows_sl]
    finally:
        if strip_pool is not None:
            strip_pool.shutdown(wait=True, cancel_futures=True)

    check_cancel()
    if progress_callback is not None:
        progress_callback(total_steps, total_steps)
    if device_callback is not None:
        device_callback('CPU')
    return out
