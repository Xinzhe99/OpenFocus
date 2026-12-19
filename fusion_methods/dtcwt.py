from constants import RESOURCE_PREFERENCE_DEFAULT
import concurrent.futures
import math
import os
from typing import List, Optional, Tuple, Union

import cv2
import numpy as np

from core.frame_storage import (
    capture_scratch, create_frame, create_transient_frame, frame_region, run_with_scratch, store_frame,
)
from fusion_methods._cpu_common import check_cancel, normalized_pixels, resolve_uncached, try_gpu_fuse
from fusion_methods._dtcwt_kernels import _magnitude_scratch
from fusion_methods.dct import _ensure_color_image
from utils.image_utils import fuse_output_dtype
from utils.logging_setup import get_logger
from utils.ndimage import convolve_2d as convolve, maximum_filter_3x3_reflect

logger = get_logger(__name__)

if not hasattr(np, "asfarray"):
    def _asfarray_compat(arr, dtype=None):
        target = dtype or np.float64
        return np.asarray(arr, dtype=(target if np.dtype(target).kind in ("f", "c") else np.float64))
    np.asfarray = _asfarray_compat

if not hasattr(np, "issubsctype"):
    def _issubsctype_compat(arg1, arg2):
        try:
            d1 = arg1 if isinstance(arg1, np.dtype) else np.dtype(arg1)
        except TypeError:
            d1 = np.asarray(arg1).dtype
        return np.issubdtype(d1, arg2 if isinstance(arg2, np.dtype) else np.dtype(arg2))
    np.issubsctype = _issubsctype_compat

try:
    import dtcwt
except ImportError:
    dtcwt = None


def maximum_filter(arr, size=3, mode="reflect"):
    if size == 3 and mode == "reflect":
        return maximum_filter_3x3_reflect(arr)
    raise ValueError(f"unsupported maximum_filter parameters: size={size}, mode={mode}")

_ORIGINAL_DTCWT_FORWARD = dtcwt.Transform2d.forward if dtcwt is not None else None
_ORIGINAL_DTCWT_INVERSE = dtcwt.Transform2d.inverse if dtcwt is not None else None
_EMPTY_PACKED_HP = np.empty((0, 1, 6), dtype=np.complex64)
_DTCWT_MAX_WORKERS = min(8, max(1, (os.cpu_count() or 4) - 1))
_DTCWT_ACTIVITY_WORKERS = 2


def _focus_activity(highpass):
    absolute = _magnitude_scratch(highpass.size, highpass.real.dtype).reshape(highpass.shape)
    np.abs(highpass, out=absolute)
    return absolute.sum(axis=2).astype(np.float32, copy=False)


class _MonotonicProgress:
    def __init__(self, callback):
        self._cb, self._best_frac, self._best_done = callback, -1.0, 0

    def __call__(self, done, total):
        if self._cb is None:
            return
        total = max(1, int(total))
        done = max(0, min(int(done), total))
        frac = float(done) / float(total)
        if frac < self._best_frac:
            return
        done = max(done, self._best_done)
        self._best_frac, self._best_done = frac, done
        self._cb(done, total)


def pyramid_shape_envelope(height: int, width: int, nlevels: int) -> tuple:
    height, width, levels = max(1, int(height)), max(1, int(width)), max(1, int(nlevels))
    even_h, even_w = height + (height % 2), width + (width % 2)
    shapes = tuple((math.ceil(even_h / 2 ** lv) + 2, math.ceil(even_w / 2 ** lv) + 2) for lv in range(1, levels + 1))
    return shapes, (2 * shapes[-1][0], 2 * shapes[-1][1])


def estimate_working_set(height: int, width: int, nlevels: int, n_frames: int, channels: int = 3,
                         new_source_bytes: int = 0) -> tuple:
    height, width, channels = max(1, int(height)), max(1, int(width)), max(1, int(channels))
    shapes, (low_h, low_w) = pyramid_shape_envelope(height, width, nlevels)
    plane = height * width * 4
    activity = sum(rh * rw * 4 for rh, rw in shapes)
    pyramid = sum(rh * rw * 6 * 8 for rh, rw in shapes) + low_h * low_w * 4
    fixed = int(new_source_bytes) + 2 * activity + 3 * (low_h * low_w * 4) + pyramid + (3 + channels) * plane
    return int(fixed), int(2 * plane + activity)


def _iter_ordered(worker_fn, items, workers=None, should_cancel=None):
    workers = max(1, int(_DTCWT_MAX_WORKERS if workers is None else workers))
    if workers == 1:
        for item in items:
            check_cancel(should_cancel)
            yield worker_fn(item)
        return
    from collections import deque
    from threading import local
    from core.registration import carry_warp_accelerator

    state, scratch = local(), capture_scratch()

    @carry_warp_accelerator
    def run_item(item):
        check_cancel(should_cancel)
        return worker_fn(item, state)

    with concurrent.futures.ThreadPoolExecutor(max_workers=workers) as pool:
        window, it = deque(), iter(items)
        try:
            for _ in range(workers):
                check_cancel(should_cancel)
                if (item := next(it, None)) is None:
                    break
                window.append(pool.submit(run_with_scratch, scratch, run_item, item))
            while window:
                check_cancel(should_cancel)
                future = window[0]
                for pending in window:
                    if pending.done() and pending.exception() is not None:
                        pending.result()
                if not future.done():
                    concurrent.futures.wait((future,), timeout=0.05)
                    continue
                window.popleft()
                result = future.result()
                del future
                check_cancel(should_cancel)
                yield result
                del result
                check_cancel(should_cancel)
                if (item := next(it, None)) is not None:
                    window.append(pool.submit(run_with_scratch, scratch, run_item, item))
        finally:
            for future in window:
                future.cancel()
            window.clear()


def _iter_forward(transform, planes, nlevels, workers=None, should_cancel=None, transform_factory=None, prepare=None):
    workers = max(1, int(_DTCWT_MAX_WORKERS if workers is None else workers))
    if workers == 1:
        yield from _iter_ordered(
            lambda item: transform.forward(prepare(item) if prepare is not None else item, nlevels=nlevels),
            planes, workers=1, should_cancel=should_cancel,
        )
        return

    def parallel_fn(item, state):
        if not hasattr(state, "transform"):
            state.transform = transform_factory() if transform_factory else transform
        return state.transform.forward(prepare(item) if prepare is not None else item, nlevels=nlevels)

    yield from _iter_ordered(parallel_fn, planes, workers=workers, should_cancel=should_cancel)


def _dtcwt_impl(input_source, img_resize, N, use_gpu, thread_count=None,
                should_cancel=None, execution_plan=None, progress_callback=None, device_callback=None,
                device_ingest=None, device_epilogue=None):
    progress = (progress_callback if isinstance(progress_callback, _MonotonicProgress)
                else (_MonotonicProgress(progress_callback) if progress_callback is not None else None))
    if execution_plan is not None:
        check_cancel(should_cancel)
        return _dtcwt_impl_planned(_load_images(input_source, img_resize, should_cancel), N, thread_count,
                                   should_cancel, execution_plan, use_gpu=use_gpu,
                                   progress_callback=progress, device_callback=device_callback, device_ingest=device_ingest)
    from core import resource_policy as policy

    with policy.heavy_job(should_cancel):
        check_cancel(should_cancel)
        images = _load_images(input_source, img_resize, should_cancel)
        if use_gpu and dtcwt is not None and (res := _try_gpu(images, N, should_cancel, progress, device_callback,
                                                              device_ingest=device_ingest)) is not None:
            return res
        from fusion_methods._gpu_ingest_helper import require_streaming_device_path
        require_streaming_device_path(device_ingest, False, 'DTCWT')
        height, width = images[0].shape[:2]
        frames = len(images)
        fixed, per_worker = estimate_working_set(height, width, N, frames)
        from core.source_frames import frame_resolution_bytes, source_cache_growth_bytes
        fixed += source_cache_growth_bytes(images)
        per_worker += max(frame_resolution_bytes(frame) for frame in images)
        plan = policy.plan_execution(
            policy.Workload(algorithm="dtcwt", frames=frames, height=height, width=width, channels=3, itemsize=1,
                            fixed_bytes=fixed, per_worker_bytes=per_worker, outer_tasks=frames),
            preference=RESOURCE_PREFERENCE_DEFAULT, user_threads=thread_count,
        )
        for reason in plan.reasons:
            logger.info("resource plan: %s", reason)
        check_cancel(should_cancel)
        return _dtcwt_impl_planned(images, N, thread_count, should_cancel, plan,
                                   use_gpu=False, progress_callback=progress, device_callback=device_callback)


def _try_gpu(images, nlevels, should_cancel, progress, device_callback, device_ingest=None, device_epilogue=None):
    from fusion_methods._openfocus_gpu_dtcwt import GpuDtcwt
    check_cancel(should_cancel)
    kw = {'device_ingest': device_ingest} if device_ingest is not None else {}
    result = try_gpu_fuse(GpuDtcwt, images, nlevels, should_cancel, progress, device_callback=device_callback, **kw)
    check_cancel(should_cancel)
    return result


def _use_native_cpu(nlevels: int):
    if nlevels < 1 or dtcwt is None or dtcwt.Transform2d.forward is not _ORIGINAL_DTCWT_FORWARD or dtcwt.Transform2d.inverse is not _ORIGINAL_DTCWT_INVERSE:
        return None
    from fusion_methods._dtcwt_kernels import get_native_dtcwt
    return get_native_dtcwt()


def _choose_channel_groups(all_gray: bool, plans, execution_plan, has_lazy: bool = False, single_workspace: bool = False):
    if all_gray:
        return ((0,),)
    extra_2ch = 2 * (sum(sp.hp_h * sp.hp_w * 6 * 8 for sp in plans) + plans[-1].lolo_r * plans[-1].lolo_c * 4)
    from core import resource_policy as policy
    budget = int(getattr(execution_plan, "ram_budget", 0) or 0)
    if budget <= 0:
        snap = policy.probe_memory()
        budget = policy.ram_ceiling(snap) if snap.ram_known else 0
    if has_lazy and single_workspace:
        cap = min(900 * 1024 * 1024, max(0, (budget * 2) // 5))
    elif has_lazy:
        cap = min(768 * 1024 * 1024, max(0, budget // 3))
    else:
        cap = min(96 * 1024 * 1024, max(0, budget // 6))
    return ((0, 1, 2),) if extra_2ch <= cap else ((0,), (1,), (2,))


def _extract_legacy_luma(image):
    if image.ndim == 3 and image.shape[2] == 1:
        image = image[:, :, 0]
    image = _ensure_color_image(image)
    if image.dtype == np.uint16:
        image = image.astype(np.float32) * (255.0 / 65535.0)
    rgb = cv2.cvtColor(image, cv2.COLOR_BGR2RGB).astype(np.float32) / 255.0
    return 0.299 * rgb[:, :, 0] + 0.587 * rgb[:, :, 1] + 0.114 * rgb[:, :, 2]


def _extract_legacy_channel(image, channel):
    if image.ndim == 2:
        ch = None
    elif image.ndim == 3 and image.shape[2] in (1, 3, 4):
        ch = 0 if image.shape[2] == 1 else 2 - channel
    else:
        raise ValueError(f"Unsupported image shape: {image.shape}")
    return normalized_pixels(image, channel=ch)


def _legacy_group_pyramids(image, group, nlevels: int):
    tr = dtcwt.Transform2d()
    return [tr.forward(_extract_legacy_channel(image, ch), nlevels=nlevels) for ch in group]


def _dtcwt_prefetch_slots(images, has_lazy: bool, execution_plan) -> int:
    if not has_lazy or len(images) < 2:
        return 0
    from core import resource_policy as policy
    snap = policy.probe_memory()
    avail = policy.ram_ceiling(snap) if snap.ram_known else int(getattr(execution_plan, "ram_budget", 0) or 0)
    if avail <= 0:
        return 0
    h, w = images[0].shape[:2]
    ch = images[0].shape[2] if images[0].ndim == 3 else 1
    return max(0, min(4, min(avail // 4, 512 * 1024 * 1024) // max(1, h * w * ch * np.dtype(images[0].dtype).itemsize)))


def _iter_prefetched_frames(images, indices, slots: int, should_cancel):
    from core.registration import carry_warp_accelerator
    from fusion_methods import _frame_prefetch
    scratch = capture_scratch()

    @carry_warp_accelerator
    def _decode(pos, _item, cancelled):
        check_cancel(cancelled)
        return run_with_scratch(scratch, resolve_uncached, images[indices[pos]], cancelled)

    pref = _frame_prefetch._iter_prefetched(indices, _decode, enabled=slots > 0 and len(indices) > 1,
                                            should_cancel=should_cancel, max_in_flight=max(1, min(4, slots)))
    try:
        for pos, image in pref:
            yield indices[pos], image
    finally:
        pref.close()


def _legacy_activity_maps(image, nlevels: int):
    pyr = dtcwt.Transform2d().forward(_extract_legacy_luma(image), nlevels=nlevels)
    return [maximum_filter_3x3_reflect(_focus_activity(pyr.highpasses[lvl])) for lvl in range(nlevels)]


def _update_max_idx(act, best, idx_map, frame_idx: int):
    if frame_idx == 0:
        np.copyto(best, act)
        idx_map[...] = 0
    else:
        win = act > best
        best[win], idx_map[win] = act[win], frame_idx
        del win


def _vote_levels(frame_indices, nlevels: int, should_cancel, *, row_pool=None, row_workers: int = 1,
                 engine=None, n_frames: int = 0, transient: bool = False):
    from fusion_methods._dtcwt_kernels import consistent_vote

    vote, frame_fn = consistent_vote(), (create_transient_frame if transient else create_frame)
    decisions = []
    win_counts = np.zeros((n_frames, nlevels), dtype=np.int32) if engine is not None else None
    counts_col = np.empty(n_frames, dtype=np.int32) if engine is not None else None
    for lvl in range(nlevels):
        check_cancel(should_cancel)
        labels = np.asarray(frame_indices[lvl])
        decision = frame_fn(labels.shape, np.int32)
        output = np.asarray(decision)
        if row_pool is not None and row_workers > 1 and labels.shape[0] >= 256:
            chunk = max(64, (labels.shape[0] + row_workers - 1) // row_workers)
            for fut in [row_pool.submit(vote, labels, output, s, min(s + chunk, labels.shape[0]))
                        for s in range(0, labels.shape[0], chunk)]:
                fut.result()
        else:
            for start in range(0, labels.shape[0], 128):
                check_cancel(should_cancel)
                vote(labels, output, start, min(start + 128, labels.shape[0]))
        if engine is not None:
            counts_col.fill(0)
            engine.scan_count_decisions(output, counts_col)
            win_counts[:, lvl] = counts_col
        del labels, output
        decisions.append(decision)
        frame_indices[lvl] = None
    return decisions, win_counts


class _LazyLpWeights:
    """O(1)-in-frame-count normalized lowpass weights for the fusion passes.

    Only the summed weight plane is retained. Each consumer recomputes one
    frame's blurred decision mask on the fly - a fraction of a millisecond at
    lowpass resolution - and normalizes it by the retained sum, so no
    per-frame weight plane or mapped file is held across the whole of Pass 2.
    """

    __slots__ = ("coarse_idx", "lp_size", "active_lp", "total_weight")

    def __init__(self, coarse_idx, lp_size, active_lp, total_weight):
        self.coarse_idx, self.lp_size = coarse_idx, lp_size
        self.active_lp, self.total_weight = active_lp, total_weight

    def __getitem__(self, k):
        if self.active_lp is not None and not self.active_lp[k]:
            return None
        m = cv2.resize((self.coarse_idx == k).astype(np.float32), self.lp_size,
                       interpolation=cv2.INTER_LINEAR)
        weight = cv2.GaussianBlur(m, (0, 0), 1.5)
        del m
        np.divide(weight, np.asarray(self.total_weight), out=weight)
        return weight


def _compute_lp_weights(coarse_idx, n_frames: int, lp_shape, active_lp, should_cancel, *, transient: bool = False):
    frame_fn, lp_size = (create_transient_frame if transient else create_frame), (lp_shape[1], lp_shape[0])
    total_weight = frame_fn(lp_shape, np.float32)
    total_w_arr = np.asarray(total_weight)
    total_w_arr[...] = 0
    for k in range(n_frames):
        if active_lp is not None and not active_lp[k]:
            continue
        check_cancel(should_cancel)
        m = cv2.resize((coarse_idx == k).astype(np.float32), lp_size, interpolation=cv2.INTER_LINEAR)
        weight = cv2.GaussianBlur(m, (0, 0), 1.5)
        del m
        total_w_arr += weight
        del weight
    np.maximum(total_w_arr, 1e-6, out=total_w_arr)
    return _LazyLpWeights(coarse_idx, lp_size, active_lp, total_weight)


def _apply_legacy_pyr(pyr, decisions, idx: int, w_i, fused_hi, lp, nlevels: int, should_cancel):
    for lvl in range(nlevels):
        check_cancel(should_cancel)
        sel = decisions[lvl] == idx
        fused_hi[lvl][sel] = pyr.highpasses[lvl][sel]
        del sel
    if w_i is not None:
        lp += w_i * pyr.lowpass


def _write_reconstructed(fused_img, rec, h: int, w: int, ch: int, all_gray: bool, should_cancel):
    # The uint8 exit rounds to nearest (a constant stack must not floor a level
    # below); the float32 [0, 255] exit for uint16 stacks keeps full precision.
    u8_exit = fused_img.dtype == np.uint8
    for start in range(0, h, 128):
        check_cancel(should_cancel)
        rows = slice(start, min(h, start + 128))
        vals = np.clip(rec[rows, :w] * 255.0, 0, 255)
        if u8_exit:
            vals = np.rint(vals)
        if all_gray:
            for c in range(3):
                fused_img[rows, :, c] = vals
        else:
            fused_img[rows, :, 2 - ch] = vals


def _report_pass2_progress(progress, n_frames: int, g_idx: int, n_groups: int, idx: int, total_steps: int):
    if progress is not None:
        progress(n_frames + idx + 1 if n_groups == 1
                 else n_frames + ((g_idx * n_frames + idx + 1) * n_frames) // (3 * n_frames), total_steps)


def _get_thread_ws(engine, h: int, w: int, nlevels: int, for_pass2: bool, state=None, serial_ws=None):
    if state is None:
        return serial_ws
    if (ws_loc := getattr(state, "ws", None)) is None:
        ws_loc = engine.make_workspace(h, w, nlevels, for_pass2=for_pass2)
        state.ws = ws_loc
    return ws_loc


def _finish_dtcwt(progress, total_steps: int, device_callback, should_cancel, fused_img):
    if progress is not None:
        progress(total_steps, total_steps)
    if device_callback is not None:
        device_callback('CPU')
    check_cancel(should_cancel)
    return fused_img


def _dtcwt_native_cpu(engine, images, N, workers, should_cancel, execution_plan,
                      progress, device_callback, row_workers: int = 1):
    out_dtype, (h, w), n_frames = fuse_output_dtype(images), images[0].shape[:2], len(images)
    plans = engine.build_level_plans(h, w, N)
    has_lazy = any(not isinstance(img, np.ndarray) for img in images)
    seen_sigs, all_gray = set(), True
    for img in images:
        is_gray = img.ndim == 2 or (img.ndim == 3 and img.shape[2] == 1)
        all_gray = all_gray and is_gray
        is_bgra = img.ndim == 3 and img.shape[2] == 4
        sig = (np.dtype(img.dtype).name, 2 if is_gray else 3, is_bgra)
        if sig not in seen_sigs:
            seen_sigs.add(sig)
            engine.warmup(img.dtype, sig[1], is_bgra=is_bgra)

    total_steps = 2 * n_frames + 1
    if progress is not None:
        progress(0, total_steps)
    use_row_parallel = row_workers > 1 and h * w >= 512 * 512
    row_pool = concurrent.futures.ThreadPoolExecutor(max_workers=row_workers) if use_row_parallel else None

    try:
        best_activity = [create_transient_frame((sp.hp_h, sp.hp_w), np.float32) for sp in plans]
        frame_indices = [create_transient_frame((sp.hp_h, sp.hp_w), np.int32) for sp in plans]
        frame_nonfinite = [False] * n_frames

        if use_row_parallel:
            ws = engine.make_workspace(h, w, N, for_pass2=True)
            p1_scratches = engine.make_pass1_scratches(h, w, N, row_workers, strip_pairs=16)
            frame_iter = _iter_prefetched_frames(images, list(range(n_frames)),
                                                 _dtcwt_prefetch_slots(images, has_lazy, execution_plan), should_cancel)

            def _pass1_stream():
                for i, image in frame_iter:
                    check_cancel(should_cancel)
                    with frame_region(image) as pixels:
                        nonfinite = engine.extract_luma_parallel(pixels, ws.buf_a, row_pool, row_workers)
                        maps = _legacy_activity_maps(pixels, N) if nonfinite else engine.forward_activity_parallel(
                            ws, N, row_pool, row_workers, p1_scratches)
                    del image
                    yield i, nonfinite, maps
        else:
            serial_ws = engine.make_workspace(h, w, N) if workers == 1 else None

            def _pass1_worker(index, state=None):
                check_cancel(should_cancel)
                ws_loc = _get_thread_ws(engine, h, w, N, False, state, serial_ws)
                image = resolve_uncached(images[index], should_cancel=should_cancel)
                with frame_region(image) as pixels:
                    nonfinite = engine.extract_luma(pixels, ws_loc.buf_a)
                    maps = _legacy_activity_maps(pixels, N) if nonfinite else engine.forward_activity_into(ws_loc, N)
                del image
                return index, nonfinite, maps

            frame_iter = _iter_ordered(_pass1_worker, range(n_frames), workers=workers, should_cancel=should_cancel)
            _pass1_stream = lambda: frame_iter  # noqa: E731

        try:
            for i, nonfinite, maps in _pass1_stream():
                frame_nonfinite[i] = nonfinite
                for lvl in range(N):
                    check_cancel(should_cancel)
                    if nonfinite:
                        _update_max_idx(maps[lvl], best_activity[lvl], frame_indices[lvl], i)
                    elif use_row_parallel:
                        engine.max3x3_update_parallel(maps[lvl], best_activity[lvl], frame_indices[lvl], i, i == 0, row_pool, row_workers)
                    else:
                        engine.max3x3_update(maps[lvl], best_activity[lvl], frame_indices[lvl], i, i == 0)
                del maps
                if progress is not None:
                    progress(i + 1, total_steps)
        finally:
            frame_iter.close()
            if use_row_parallel:
                del p1_scratches, ws
            else:
                del serial_ws

        del best_activity
        has_nonfinite = any(frame_nonfinite)
        decisions, win_counts = _vote_levels(frame_indices, N, should_cancel, row_pool=row_pool,
                                             row_workers=row_workers, engine=engine, n_frames=n_frames, transient=True)
        del frame_indices

        active_lp = [bool(win_counts[k, N - 1] > 0) or frame_nonfinite[k] for k in range(n_frames)]
        max_level = [
            N if (frame_nonfinite[k] or active_lp[k]) else next((lvl + 1 for lvl in range(N - 1, -1, -1) if win_counts[k, lvl] > 0), 0)
            for k in range(n_frames)
        ]
        lp_h, lp_w = plans[-1].lolo_r, plans[-1].lolo_c
        lp_weights = _compute_lp_weights(decisions[-1], n_frames, (lp_h, lp_w), active_lp, should_cancel, transient=True)
        channel_groups = _choose_channel_groups(all_gray, plans, execution_plan, has_lazy, use_row_parallel)
        active_indices = [i for i in range(n_frames) if max_level[i] > 0 or frame_nonfinite[i]]
        is_packed = (not use_row_parallel) and (workers > 1)
        fused_img = create_frame((h, w, 3), out_dtype)
        n_groups = len(channel_groups)

        for g_idx, group in enumerate(channel_groups):
            check_cancel(should_cancel)
            fused_highs = [[np.zeros((sp.hp_h, sp.hp_w, 6), dtype=np.complex64) for sp in plans] for _ in group]
            lps = [np.zeros((lp_h, lp_w), dtype=np.float32) for _ in group]
            if active_indices:
                if use_row_parallel:
                    ws = engine.make_workspace(h, w, N, for_pass2=True)
                    p2_scratches = engine.make_pass2_scratches(h, w, N, row_workers)
                    pass2_iter = _iter_prefetched_frames(images, active_indices,
                                                         _dtcwt_prefetch_slots(images, has_lazy, execution_plan), should_cancel)

                    def _pass2_stream():
                        for idx, image in pass2_iter:
                            check_cancel(should_cancel)
                            if frame_nonfinite[idx]:
                                with frame_region(image) as pixels:
                                    payload = _legacy_group_pyramids(pixels, group, N)
                                del image
                                yield idx, True, payload
                            else:
                                lp_curs = []
                                with frame_region(image) as pixels:
                                    for c_pos, ch in enumerate(group):
                                        check_cancel(should_cancel)
                                        engine.extract_channel_parallel(pixels, ch, ws.buf_a, row_pool, row_workers)
                                        lp_curs.append(engine.forward_select_parallel(
                                            ws, N, max_level[idx], active_lp[idx], win_counts[idx], decisions, idx,
                                            fused_highs[c_pos], row_pool, row_workers, p2_scratches))
                                del image
                                yield idx, False, lp_curs
                else:
                    pass2_ws = engine.make_workspace(h, w, N, for_pass2=True) if workers == 1 else None

                    def _pass2_worker(index, state=None, _group=group):
                        check_cancel(should_cancel)
                        image = resolve_uncached(images[index], should_cancel=should_cancel)
                        with frame_region(image) as pixels:
                            if frame_nonfinite[index]:
                                result = (index, True, _legacy_group_pyramids(pixels, _group, N))
                            else:
                                ws_loc = _get_thread_ws(engine, h, w, N, True, state, pass2_ws)
                                active_row, need_lp_i, max_lvl_i, results = win_counts[index], active_lp[index], max_level[index], []
                                for c_pos, ch in enumerate(_group):
                                    check_cancel(should_cancel)
                                    engine.extract_channel(pixels, ch, ws_loc.buf_a)
                                    if is_packed:
                                        targets = [np.empty((win_counts[index, lvl], 1, 6), dtype=np.complex64)
                                                   if win_counts[index, lvl] > 0 else _EMPTY_PACKED_HP for lvl in range(N)]
                                        results.append((targets, engine.forward_select_into(
                                            ws_loc, N, max_lvl_i, need_lp_i, active_row, decisions, index, targets, is_packed=True)))
                                    else:
                                        results.append(engine.forward_select_into(
                                            ws_loc, N, max_lvl_i, need_lp_i, active_row, decisions, index, fused_highs[c_pos], is_packed=False))
                                result = (index, False, results)
                        del image
                        return result

                    pass2_iter = _iter_ordered(_pass2_worker, active_indices, workers=workers, should_cancel=should_cancel)
                    _pass2_stream = lambda: pass2_iter  # noqa: E731

                try:
                    for idx, nonfinite, payload in _pass2_stream():
                        check_cancel(should_cancel)
                        w_i = lp_weights[idx]
                        if nonfinite:
                            for c_pos, pyr in enumerate(payload):
                                _apply_legacy_pyr(pyr, decisions, idx, w_i, fused_highs[c_pos], lps[c_pos], N, should_cancel)
                        elif not is_packed:
                            for c_pos, lp_cur in enumerate(payload):
                                if lp_cur is not None and w_i is not None:
                                    engine.acc_weighted_lp(lps[c_pos], w_i, lp_cur)
                        else:
                            for c_pos, (targets, lp_cur) in enumerate(payload):
                                for lvl in range(N):
                                    if win_counts[idx, lvl] > 0:
                                        engine.scatter_hp(decisions[lvl], idx, targets[lvl], fused_highs[c_pos][lvl])
                                if lp_cur is not None and w_i is not None:
                                    engine.acc_weighted_lp(lps[c_pos], w_i, lp_cur)
                        del payload
                        _report_pass2_progress(progress, n_frames, g_idx, n_groups, idx, total_steps)
                finally:
                    pass2_iter.close()
                    if use_row_parallel:
                        del p2_scratches, ws
                    else:
                        del pass2_ws

            if g_idx == n_groups - 1:
                decisions = lp_weights = None
            for c_pos, ch in enumerate(group):
                check_cancel(should_cancel)
                fused_hi, lp_c = fused_highs[c_pos], lps[c_pos]
                fused_highs[c_pos] = lps[c_pos] = None
                if has_nonfinite:
                    rec = dtcwt.Transform2d().inverse(dtcwt.Pyramid(lp_c, tuple(fused_hi)))
                elif use_row_parallel:
                    rec = engine.inverse_parallel(lp_c, fused_hi, plans, row_pool, row_workers)
                else:
                    rec = engine.inverse(lp_c, fused_hi, plans)
                del lp_c, fused_hi
                _write_reconstructed(fused_img, rec, h, w, ch, all_gray, should_cancel)
                del rec
    finally:
        if row_pool is not None:
            row_pool.shutdown(wait=True)

    return _finish_dtcwt(progress, total_steps, device_callback, should_cancel, fused_img)


def _resolve_native_row_workers(h: int, w: int, cap: int, execution_plan, thread_count) -> int:
    if h * w < 512 * 512:
        return 1
    cpu_cap = min(12, max(2, (os.cpu_count() or 4) // 2))
    if execution_plan is None:
        return cpu_cap if thread_count is None else max(1, min(12, cap))
    reasons = tuple(getattr(execution_plan, "reasons", ()) or ())
    if "tiled child" in reasons:
        return 1
    if thread_count == 1:
        return 1
    plan_workers, plan_nt = int(getattr(execution_plan, "workers", 1) or 1), int(getattr(execution_plan, "native_threads", 1) or 1)
    memory_capped = any(str(r).startswith("memory:") for r in reasons)
    if not (plan_workers > 1 or plan_nt > 1 or memory_capped or h * w >= 1024 * 1024):
        return 1
    if thread_count is not None and not memory_capped and cap > 1:
        return max(1, min(cpu_cap, max(cap, plan_nt)))
    return max(1, cpu_cap)


def _dtcwt_impl_planned(images, N, thread_count, should_cancel, execution_plan,
                        use_gpu=False, progress_callback=None, device_callback=None, device_ingest=None):
    if dtcwt is None or maximum_filter is None or convolve is None:
        raise RuntimeError(
            "DTCWT fusion requires dtcwt, scipy and six. On Python 3.13+ "
            "install six, then install dtcwt==0.14.0 with --no-deps; "
            "see the user manual for the upstream NumPy constraint."
        )
    progress = progress_callback
    check_cancel(should_cancel)
    if use_gpu and (res := _try_gpu(images, N, should_cancel, progress, device_callback, device_ingest=device_ingest)) is not None:
        return res
    from fusion_methods._gpu_ingest_helper import require_streaming_device_path
    require_streaming_device_path(device_ingest, False, 'DTCWT')

    out_dtype, (h, w), n_frames = fuse_output_dtype(images), images[0].shape[:2], len(images)
    try:
        cap = max(1, int(thread_count)) if thread_count is not None else _DTCWT_MAX_WORKERS
    except (TypeError, ValueError):
        cap = 1
    if execution_plan is not None:
        cap = max(1, min(cap, int(execution_plan.workers)))

    if (engine := _use_native_cpu(N)) is not None:
        return _dtcwt_native_cpu(engine, images, N, max(1, min(_DTCWT_MAX_WORKERS, cap, n_frames)),
                                 should_cancel, execution_plan, progress, device_callback,
                                 row_workers=_resolve_native_row_workers(h, w, cap, execution_plan, thread_count))

    activity_workers, channel_workers = max(1, min(_DTCWT_ACTIVITY_WORKERS, _DTCWT_MAX_WORKERS, cap)), max(1, min(_DTCWT_MAX_WORKERS, cap, n_frames))
    # The legacy path keeps one float64/complex128 pyramid per in-flight frame,
    # so cap concurrency by the plan budget before 8K frames blow the ceiling.
    shapes, (low_h, low_w) = pyramid_shape_envelope(h, w, N)
    legacy_pyr_bytes = sum(rh * rw * 6 * 16 for rh, rw in shapes) + low_h * low_w * 8 + h * w * 8
    budget = int(getattr(execution_plan, "ram_budget", 0) or 0)
    if budget <= 0:
        from core import resource_policy as policy
        snap = policy.probe_memory()
        budget = policy.ram_ceiling(snap) if snap.ram_known else 0
    if budget > 0:
        mem_workers = max(1, (budget // 3) // max(1, legacy_pyr_bytes))
        activity_workers = min(activity_workers, mem_workers)
        channel_workers = min(channel_workers, mem_workers)
    total_steps = 2 * n_frames + 1
    if progress is not None:
        progress(0, total_steps)
    _resolve = lambda index: (check_cancel(should_cancel), resolve_uncached(images[index], should_cancel=should_cancel))[1]  # noqa: E731

    def _legacy_luma(index):
        image = _resolve(index)
        with frame_region(image) as pixels:
            return _extract_legacy_luma(pixels)

    def _legacy_channel(index, ch):
        image = _resolve(index)
        with frame_region(image) as pixels:
            return _extract_legacy_channel(pixels, ch)

    transform = dtcwt.Transform2d()
    best_activity, frame_indices = [None] * N, [None] * N
    pyramids = _iter_forward(transform, (_legacy_luma(i) for i in range(n_frames)), N,
                             workers=activity_workers, should_cancel=should_cancel, transform_factory=dtcwt.Transform2d)
    try:
        for i, pyr in enumerate(pyramids):
            for level in range(N):
                check_cancel(should_cancel)
                activity = maximum_filter_3x3_reflect(_focus_activity(pyr.highpasses[level]))
                if best_activity[level] is None:
                    best_activity[level], frame_indices[level] = store_frame(activity), create_frame(activity.shape, np.int32)
                    frame_indices[level][...] = 0
                else:
                    _update_max_idx(activity, best_activity[level], frame_indices[level], i)
                del activity
            del pyr
            if progress is not None:
                progress(i + 1, total_steps)
    finally:
        pyramids.close()
    del best_activity

    decisions, _ = _vote_levels(frame_indices, N, should_cancel, transient=False)
    del frame_indices

    lp_weights, fused_img = None, create_frame((h, w, 3), out_dtype)
    for c in range(3):
        fused_high = lp = None
        check_cancel(should_cancel)
        channel_pyramids = _iter_forward(
            transform, range(n_frames), N, workers=channel_workers, should_cancel=should_cancel,
            transform_factory=dtcwt.Transform2d, prepare=lambda index, _c=c: _legacy_channel(index, _c),
        )
        try:
            for i, pyr in enumerate(channel_pyramids):
                check_cancel(should_cancel)
                if fused_high is None:
                    fused_high, lp = [np.zeros_like(hp) for hp in pyr.highpasses], np.zeros_like(pyr.lowpass)
                    if lp_weights is None:
                        lp_weights = _compute_lp_weights(decisions[-1], n_frames, pyr.lowpass.shape, None, should_cancel, transient=False)
                _apply_legacy_pyr(pyr, decisions, i, lp_weights[i], fused_high, lp, N, should_cancel)
                del pyr
                _report_pass2_progress(progress, n_frames, c, 3, i, total_steps)
        finally:
            channel_pyramids.close()
        check_cancel(should_cancel)
        rec = transform.inverse(dtcwt.Pyramid(lp, tuple(fused_high)))
        _write_reconstructed(fused_img, rec, h, w, c, False, should_cancel)
        del fused_high, lp, rec

    return _finish_dtcwt(progress, total_steps, device_callback, should_cancel, fused_img)


def _check_spatial_shapes(images):
    shape = images[0].shape[:2]
    if min(shape) < 1:
        raise ValueError('Empty image dimensions')
    if any(image.shape[:2] != shape for image in images):
        raise ValueError('DTCWT requires frames with matching spatial shapes')


def _load_images(input_source: Union[str, List[np.ndarray]], img_resize: Optional[Tuple[int, int]], should_cancel=None) -> List[np.ndarray]:
    from core.source_frames import process_frame
    from fusion_methods.openfocus_ab import _collect_directory_sources, _require_fusion_frames

    if isinstance(input_source, str):
        if not os.path.exists(input_source):
            raise ValueError(f"Input path does not exist: {input_source}")
        images, _ = _collect_directory_sources(input_source, should_cancel)
    else:
        images = [img for img in input_source if not check_cancel(should_cancel)]
    _require_fusion_frames(images)
    if img_resize:
        images = [
            process_frame(img, lambda image: cv2.resize(image, img_resize),
                          shape=(img_resize[1], img_resize[0]) + (img.shape[2:] if img.ndim != 3 or img.shape[2] != 1 else ()),
                          should_cancel=should_cancel)
            for img in images
        ]
    _check_spatial_shapes(images)
    return images
