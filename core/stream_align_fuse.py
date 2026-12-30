"""Single-pass streaming align + fuse: GPU fusion starts before alignment ends.

The classic pipeline solves every transform, bakes the warps on the host, and
only then ingests.  This module overlaps the passes for the single-reference,
ascending, full-frame OpenFocus A/C case: a background thread runs the
alignment planner and publishes each solved dst->src inverse
(:meth:`StreamingDeviceIngest.publish`); the main thread immediately calls
``fusion.fuse(frames, ..., _streaming_device_ingest=ingest)`` on the *raw*
frames, and :meth:`StreamingDeviceIngest.matrix` blocks only until that one
frame's transform lands (0s alignment wait once frame 0 has published).

Exposure matching keeps its exact semantics: gains are measured up-front via
the cheap 1/8-JPEG / RAW proxies (:mod:`core.exposure_proxy`) and applied by
the device ingest (``ingest.gain(index)``); ``None`` gains (proxy unavailable
or mixed dtypes) mean the fuser must keep its host-side two-pass exposure
path.  With ``auto_crop`` on, the exact common valid box from the completed
plan crops the fused result once (mirroring ``apply_alignment_plan``).  The
returned ``(result, completed_plan)`` lets callers cache the plan for instant
reuse by later fusion runs.
"""
from __future__ import annotations

import inspect
import threading
from dataclasses import dataclass, replace
from typing import Callable, Optional

import numpy as np

from core.algorithms import classical_opencl_fusion_ids, resolve_fusion_parameters
from core.registration import RegistrationCancelled

_MIN_STREAM_PIXELS = 1_000_000  # below this the streaming overhead is not worth it
_STREAM_ALGORITHMS = classical_opencl_fusion_ids()  # streaming GPU pipelines
_STREAM_INTERPOLATION = (None, 'lanczos', 'cubic', 'linear')  # GPU-ingest supported
_CANCEL_POLL_SECONDS = 0.05


@dataclass(frozen=True, slots=True)
class StreamingEligibility:
    eligible: bool
    reason: str = ''
    tiling: bool = False

    def __bool__(self) -> bool:
        return self.eligible


def resolve_streaming_tiling(algorithm: str, frames, *, tile_enabled: bool = True,
                             tile_threshold: int | None = None) -> bool:
    """Whether this algorithm/stack combination requires external tiling to fuse."""
    from constants import TILE_THRESHOLD
    from core.algorithms import get_fusion
    from core.multi_focus_fusion import _DEFAULT_TILE_THRESHOLD
    spec = get_fusion(algorithm)
    if not (tile_enabled and spec.external_tiling_supported and frames):
        return False
    threshold = TILE_THRESHOLD if tile_threshold is None else tile_threshold
    h, w = int(frames[0].shape[0]), int(frames[0].shape[1])
    if spec.tile_decider is not None:
        return threshold != _DEFAULT_TILE_THRESHOLD and max(h, w) > threshold
    return (max(h, w) > threshold
            if (spec.external_tiling_default or threshold != _DEFAULT_TILE_THRESHOLD) else False)


def check_streaming_eligibility(steps, algorithm, use_gpu, frames, *,
                                reg_params=None, sort_mode='asc', base_frame='none', tiling=None,
                                tile_enabled=True, tile_threshold=None, mask_regions=None,
                                img_resize=None, save_aligned=False, alignment_roi=None,
                                exposure_match=True, exposure_match_rgb=False,
                                exposure_reference_index=None, transparent=False,
                                auto_defect_repair=False, defect_mask_path=None,
                                flat_field_path=None, dust_map=None, fusion_color=None,
                                preview=False, need_fusion=True, roi_rect=None,
                                manual_cleanup=False, reverse_registration=False,
                                alignment_report=None, allow_uint16=True,
                                allow_exposure_match_rgb=True, allow_alignment_roi=True,
                                fusion_parameters=None) -> StreamingEligibility:
    """Classify a stack for the single-pass streaming path.

    Guards run in a deterministic order and the first failure becomes the
    ``reason``.  ``tiling=None`` resolves the tiling decision internally via
    :func:`resolve_streaming_tiling`; an explicit boolean wins.  The
    ``allow_*`` flags relax gates already covered by a caller's own
    pre-filters.
    """
    if preview:
        return StreamingEligibility(False, 'preview')
    if not need_fusion or not algorithm or algorithm == 'none':
        return StreamingEligibility(False, 'no_fusion')
    if roi_rect is not None:
        return StreamingEligibility(False, 'roi')
    if not allow_alignment_roi and alignment_roi is not None:
        return StreamingEligibility(False, 'alignment_roi')
    if reverse_registration:
        return StreamingEligibility(False, 'reverse_registration')
    if alignment_report is not None:
        return StreamingEligibility(False, 'alignment_report')
    if fusion_color is not None:
        return StreamingEligibility(False, 'fusion_color')
    if transparent:
        return StreamingEligibility(False, 'transparent')
    if manual_cleanup or auto_defect_repair or defect_mask_path or flat_field_path or dust_map:
        return StreamingEligibility(False, 'sensor_cleanup')
    if not allow_exposure_match_rgb and exposure_match_rgb:
        return StreamingEligibility(False, 'exposure_match_rgb')
    if exposure_match and exposure_reference_index not in (None, 0):
        return StreamingEligibility(False, 'exposure_reference_non_zero')
    if mask_regions:
        return StreamingEligibility(False, 'mask_regions')
    if algorithm in _STREAM_ALGORITHMS and resolve_fusion_parameters(algorithm, fusion_parameters).get('edge_detail'):
        return StreamingEligibility(False, 'edge_detail')       # it reads the photos a second time
    if img_resize is not None:
        return StreamingEligibility(False, 'img_resize')
    if save_aligned:
        return StreamingEligibility(False, 'save_aligned')
    if tuple(steps or ()) != ('openfocus',):
        return StreamingEligibility(False, 'unsupported_alignment')
    if algorithm not in _STREAM_ALGORITHMS:
        return StreamingEligibility(False, 'unsupported_algorithm')
    frames = list(frames)
    if len(frames) < 2:
        return StreamingEligibility(False, 'too_few_frames')
    if not allow_uint16 and any(getattr(f, 'dtype', None) == np.uint16 for f in frames):
        return StreamingEligibility(False, 'uint16_disallowed')
    if not all(getattr(f, 'dtype', None) in (np.uint8, np.uint16) for f in frames):
        return StreamingEligibility(False, 'unsupported_dtype')
    resolved_tiling = (bool(tiling) if tiling is not None else resolve_streaming_tiling(
        algorithm, frames, tile_enabled=tile_enabled, tile_threshold=tile_threshold))
    if resolved_tiling:
        return StreamingEligibility(False, 'tiling', tiling=True)
    reg_params = reg_params or {}
    # Chain order must equal fusion order (0..N-1) anchored at frame 1.
    if int(reg_params.get('reference_frame', 1)) != 1:
        return StreamingEligibility(False, 'reference_frame_non_first')
    if str(sort_mode or 'asc') != 'asc' or str(base_frame or 'none') not in ('none', 'first'):
        return StreamingEligibility(False, 'sort_or_base_unsupported')
    if reg_params.get('interpolation', 'lanczos') not in _STREAM_INTERPOLATION:
        return StreamingEligibility(False, 'unsupported_interpolation')
    first = frames[0]
    if int(first.shape[0]) * int(first.shape[1]) < _MIN_STREAM_PIXELS:
        return StreamingEligibility(False, 'below_min_pixels')
    from core.multi_focus_fusion import ensure_openfocus_gpu_available
    if not use_gpu:
        return StreamingEligibility(False, 'gpu_disabled')
    if not ensure_openfocus_gpu_available():
        return StreamingEligibility(False, 'gpu_unavailable')
    return StreamingEligibility(True, 'ok')


def can_stream_align_and_fuse(*, steps, algorithm, use_gpu, tiling, mask_regions, img_resize,
                              reg_params, sort_mode, base_frame, save_aligned, frames,
                              alignment_roi=None, exposure_match=True, fusion_parameters=None) -> bool:
    """Whether this stack may take the single-pass streaming path.

    ``alignment_roi`` passes through to the planner; ``exposure_match`` only
    selects the proxy gain measurement (``None`` gains fall back to the
    fuser's host-side matching), so neither restricts the gate.
    """
    return bool(check_streaming_eligibility(
        steps=steps, algorithm=algorithm, use_gpu=use_gpu, frames=frames,
        reg_params=reg_params, sort_mode=sort_mode, base_frame=base_frame, tiling=tiling, fusion_parameters=fusion_parameters,
        mask_regions=mask_regions, img_resize=img_resize, save_aligned=save_aligned,
        alignment_roi=alignment_roi, exposure_match=exposure_match))


class StreamingDeviceIngest:
    """``fusion_methods._openfocus_gpu_post.DeviceIngestPlan``-compatible ingest
    (``chain``, ``interpolation``, ``passthrough``, ``crop_rect``, ``dst_shape``,
    ``matrix``, ``gain``) whose matrices stream in as the alignment solves.
    """

    def __init__(self, count: int, *, chain=None, interpolation: str = 'lanczos',
                 exposure_gains: Optional[list] = None, should_cancel: Optional[Callable[[], bool]] = None,
                 handles_exposure: bool = False, async_rgb_gains: bool = False,
                 border_replicate: bool = False):
        self._cond = threading.Condition()
        self._finished = False
        self.chain = chain
        self.interpolation = interpolation
        self.passthrough = True
        self.is_streaming = True
        self.border_replicate = bool(border_replicate)
        self.crop_rect = None
        self.should_cancel = should_cancel
        self.inverse_matrices: list[Optional[np.ndarray]] = [None] * int(count)
        self.solved_count = 0
        self.error: Optional[BaseException] = None
        self.exposure_gains = list(exposure_gains) if exposure_gains else None
        self.handles_exposure = bool(handles_exposure)
        self._async_rgb_gains = bool(async_rgb_gains)
        self._gains: list = [None] * int(count)
        self._gains_finished = False
        self._luma_means: list[Optional[float]] = [None] * int(count)
        self._ref_mean: Optional[float] = None

    @property
    def matrices(self) -> list:
        return self.inverse_matrices

    def dst_shape(self, height: int, width: int) -> tuple:
        # No crop rectangle: the fused canvas is the full frame.
        return int(height), int(width)

    def publish(self, index: int, transform, luma_mean: Optional[float] = None) -> None:
        """Store ``transform.inverse_matrix`` (dst->src, fp64) for ``index`` and wake waiters."""
        inverse = np.asarray(transform.inverse_matrix, np.float64).reshape(3, 3)
        with self._cond:
            if self.inverse_matrices[index] is None:
                self.solved_count += 1
            self.inverse_matrices[index] = inverse
            if self.handles_exposure and not self._async_rgb_gains and luma_mean is not None:
                mean_val = float(luma_mean)
                self._luma_means[index] = mean_val
                if index == 0:
                    self._ref_mean = mean_val
                    self._gains[0] = 1.0
                elif self._ref_mean is not None:
                    from utils.image_utils import _exposure_gain_for_means
                    self._gains[index] = _exposure_gain_for_means(mean_val, self._ref_mean)
            self._cond.notify_all()

    def fail(self, exc: BaseException) -> None:
        """Record an alignment failure and wake every waiter so nothing deadlocks."""
        with self._cond:
            if self.error is None:
                self.error = exc
            self._cond.notify_all()

    def publish_gain(self, index: int, gain) -> None:
        """Publish an asynchronous per-frame exposure gain (scalar or RGB tuple)."""
        with self._cond:
            self._gains[index] = gain
            self._cond.notify_all()

    def finish_gains(self) -> None:
        """Mark asynchronous gain publication complete and wake waiters."""
        with self._cond:
            self._gains_finished = True
            self._cond.notify_all()

    def finish(self) -> None:
        """Mark the stream complete and wake every waiter."""
        with self._cond:
            self._finished = True
            self._cond.notify_all()

    def matrix(self, index: int) -> np.ndarray:
        """Wait until frame ``index`` is published; raise error/cancellation first."""
        with self._cond:
            while self.inverse_matrices[index] is None:
                if self.should_cancel is not None and self.should_cancel():
                    raise RegistrationCancelled()
                if self.error is not None:
                    raise self.error
                if self._finished:
                    raise RegistrationCancelled(
                        f'streaming alignment ended before frame {index} was published')
                self._cond.wait(_CANCEL_POLL_SECONDS)
            return self.inverse_matrices[index]

    def gain(self, index: int):
        if not self.handles_exposure:
            if not self.exposure_gains:
                return None
            return self.exposure_gains[index]
        # Deferred exposure: gains land with each published matrix or async RGB proxy worker.
        self.matrix(index)
        if not self._async_rgb_gains and index != 0 and self._ref_mean is None and self._gains[index] is None:
            self.matrix(0)
        with self._cond:
            while self._gains[index] is None:
                if not self._async_rgb_gains and self._luma_means[index] is not None and self._ref_mean is not None:
                    from utils.image_utils import _exposure_gain_for_means
                    self._gains[index] = _exposure_gain_for_means(self._luma_means[index], self._ref_mean)
                    break
                if self.should_cancel is not None and self.should_cancel():
                    raise RegistrationCancelled()
                if self.error is not None:
                    raise self.error
                if (self._async_rgb_gains and self._gains_finished) or (not self._async_rgb_gains and self._finished):
                    break
                self._cond.wait(_CANCEL_POLL_SECONDS)
            return self._gains[index]


def _alignment_kwargs(reg_params: dict) -> dict:
    """Map registration parameters onto ``estimate_alignment_plan`` keywords."""
    rx = float(reg_params.get('max_shift_x_ratio', 0.03))
    ry = float(reg_params.get('max_shift_y_ratio', 0.03))
    return dict(
        max_shift_ratio=max(rx, ry), max_shift_x_ratio=rx, max_shift_y_ratio=ry,
        rotation=float(reg_params.get('rotation', 0.)),
        magnification=float(reg_params.get('magnification', 5.)),
        failure_policy=reg_params.get('failure_policy', 'continue'),
        reference_frame=int(reg_params.get('reference_frame', 1)),
        auto_crop=bool(reg_params.get('auto_crop', True)),
        interpolation=reg_params.get('interpolation', 'lanczos'),
    )


def _proxy_exposure_gains(frames: list, *, should_cancel, match_rgb: bool, thread_count: int = 0) -> Optional[list]:
    """Proxy gains targeting frame 0, or ``None`` (full decode / mixed dtypes)
    so exposure matching stays on the fuser's host-side two-pass path.
    """
    import concurrent.futures
    import contextvars
    import os
    from core import exposure_proxy, resource_policy as policy
    from core.frame_storage import capture_scratch, run_with_scratch
    from core.registration import _check_cancel
    from utils.image_utils import _exposure_gain_for_means

    dtypes = {np.dtype(f.dtype) for f in frames}
    if len(dtypes) != 1:
        return None
    normalize_uint16 = dtypes == {np.uint16}
    stop = threading.Event()

    def _cancelled() -> bool:
        return stop.is_set() or (should_cancel is not None and bool(should_cancel()))

    def _measure(frame):
        from utils.memory import scoped_opencv_threads
        _check_cancel(_cancelled)
        with scoped_opencv_threads(1):
            mean = exposure_proxy.fast_proxy_exposure_mean(
                frame, _cancelled, normalize_uint16=normalize_uint16, match_rgb=match_rgb)
            if mean is None:
                mean = exposure_proxy.raw_proxy_exposure_mean(
                    frame, _cancelled, normalize_uint16=normalize_uint16, match_rgb=match_rgb)
        if mean is None:
            stop.set()
        return mean

    try:
        req = int(thread_count or 0)
    except (TypeError, ValueError):
        req = 0
    cpu = max(1, os.cpu_count() or 1)
    all_fast_proxy = all(
        exposure_proxy.is_jpeg_exposure_proxy(f) or exposure_proxy.is_direct_tiff_exposure_proxy(f)
        for f in frames
    )
    cap = min(16, max(4, cpu // 2)) if all_fast_proxy else min(4, cpu)
    workers = 1 if (len(frames) <= 1 or req == 1) else min(cap, len(frames), cpu)
    if workers > 1 and req > 0:
        workers = min(workers, req)
    if workers > 1:
        wb = max((
            exposure_proxy.estimate_proxy_decode_bytes(f, match_rgb=match_rgb)
            or exposure_proxy.estimate_direct_tiff_proxy_bytes(f)
            or (4 * 1024 * 1024)
            for f in frames
        ), default=0)
        if wb > 0 and (snap := policy.probe_memory()).ram_known:
            workers = max(1, min(workers, int(policy.ram_ceiling(snap) // max(1, wb))))

    if workers <= 1:
        means = []
        for frame in frames:
            mean = _measure(frame)
            if mean is None:
                return None
            means.append(mean)
    else:
        scratch = capture_scratch()
        with concurrent.futures.ThreadPoolExecutor(max_workers=workers, thread_name_prefix='openfocus-s-exp') as pool:
            futures = [pool.submit(run_with_scratch, scratch, contextvars.copy_context().run, _measure, f)
                       for f in frames]
            means = []
            try:
                for fut in futures:
                    _check_cancel(should_cancel)
                    mean = fut.result()
                    if mean is None:
                        stop.set()
                        return None
                    means.append(mean)
            finally:
                stop.set()
                for fut in futures:
                    fut.cancel()
    return [_exposure_gain_for_means(mean, means[0]) for mean in means]


def _auto_crop_box(plan) -> tuple:
    """The common valid ``(top, bottom, left, right)`` box, mirroring ``apply_alignment_plan``."""
    bounds = [t.valid_bounds for t in plan.transforms]
    left, top = max(b[0] for b in bounds), max(b[1] for b in bounds)
    right, bottom = min(b[2] for b in bounds), min(b[3] for b in bounds)
    return top, bottom, left, right


def stream_align_and_fuse(frames, *, fusion, reg_params, exposure_match=True, thread_count=0,
                          should_cancel=None, progress_callback=None, live_preview=None,
                          fusion_kwargs=None, cache_plan=True):
    """Align in the background while the GPU fuser ingests raw frames.

    Returns ``(result, completed_plan)`` for session-cache reuse; alignment
    exceptions propagate after the fusion side is cancelled, and cancellation
    stops both sides without deadlock.
    """
    from core.openfocus_alignment import estimate_alignment_plan
    from fusion_methods._openfocus_gpu_base import GpuError
    from fusion_methods._openfocus_gpu_post import GpuPostChain

    frames = list(frames)
    reg_params = dict(reg_params or {})
    align_kwargs = _alignment_kwargs(reg_params)
    alignment_roi = reg_params.get('alignment_roi')
    extra = dict(fusion_kwargs or {})
    try:
        chain = GpuPostChain()
    except GpuError:
        chain = None

    def _run_two_pass(existing_plan=None):
        # No device post chain (or streaming GPU fallback): two-pass alignment + fusion
        # with deferred warps when the fusion algorithm streams, avoiding full-stack RAM staging.
        from core.registration import _align_openfocus_impl, apply_alignment_plan, deferred_warp_threads
        from core.storage_preflight import defers_warps
        defer = defers_warps(('openfocus',), False, True, getattr(fusion, 'algorithm', None))
        captured = {}

        def _capture(plan):
            captured['plan'] = plan

        with deferred_warp_threads(thread_count if thread_count > 0 else None):
            if existing_plan is not None:
                aligned = apply_alignment_plan(
                    frames, existing_plan, defer_warps=defer, should_cancel=should_cancel)
                captured['plan'] = existing_plan
            else:
                aligned = _align_openfocus_impl(
                    frames, should_cancel=should_cancel, alignment_roi=alignment_roi,
                    defer_warps=defer, plan_callback=_capture,
                    progress_callback=progress_callback, **align_kwargs)
        result = fusion.fuse(aligned, None, should_cancel=should_cancel, progress_callback=progress_callback,
                             live_preview=live_preview, thread_count=thread_count, **extra)
        return result, captured.get('plan')

    if chain is None:
        return _run_two_pass()

    gains = None
    handles_exposure = False
    async_rgb_ref = None
    if exposure_match and getattr(fusion, 'exposure_match', False):
        if getattr(fusion, 'exposure_match_rgb', False):
            from core import exposure_proxy
            dtypes = {np.dtype(f.dtype) for f in frames}
            if (len(dtypes) == 1 and all(exposure_proxy.is_fast_exposure_proxy(f) for f in frames)):
                ref_mean = exposure_proxy.fast_proxy_exposure_mean(
                    frames[0], should_cancel, normalize_uint16=(dtypes == {np.uint16}), match_rgb=True)
                if ref_mean is not None:
                    async_rgb_ref = (ref_mean, dtypes == {np.uint16})
                    handles_exposure = True
            if not handles_exposure:
                gains = _proxy_exposure_gains(
                    frames, should_cancel=should_cancel, match_rgb=True, thread_count=thread_count)
        else:
            # Per-frame gains stream in with each published matrix; no serial proxy pass.
            handles_exposure = True
    ingest = StreamingDeviceIngest(
        len(frames), chain=chain, interpolation=align_kwargs['interpolation'] or 'lanczos',
        exposure_gains=gains, should_cancel=should_cancel, handles_exposure=handles_exposure,
        async_rgb_gains=(async_rgb_ref is not None),
        border_replicate=bool(reg_params.get('auto_crop', True)))
    if async_rgb_ref is not None:
        ref_mean = async_rgb_ref[0]
        ingest.publish_gain(0, (1.0,) * len(ref_mean) if isinstance(ref_mean, tuple) else 1.0)
    stop = threading.Event()

    def _cancelled() -> bool:
        return stop.is_set() or (should_cancel is not None and bool(should_cancel()))

    ingest.should_cancel = _cancelled
    outcome: dict = {}

    import contextvars
    from core.frame_storage import capture_scratch, run_with_scratch

    parent_scratch = capture_scratch()
    rgb_worker = None
    rgb_stop = threading.Event()
    if async_rgb_ref is not None:
        ref_mean, norm_u16 = async_rgb_ref
        import concurrent.futures
        import os
        rgb_ctx = contextvars.copy_context()

        def _rgb_cancelled() -> bool:
            return rgb_stop.is_set() or _cancelled()

        def _run_rgb_proxy() -> None:
            from core import exposure_proxy
            from utils.image_utils import _exposure_gain_for_means
            from utils.memory import scoped_opencv_threads

            def _one(idx):
                if _rgb_cancelled():
                    return
                with scoped_opencv_threads(1):
                    m = exposure_proxy.fast_proxy_exposure_mean(
                        frames[idx], _rgb_cancelled, normalize_uint16=norm_u16, match_rgb=True)
                if m is None:
                    raise GpuError(f'RGB exposure proxy unavailable for frame {idx}')
                ingest.publish_gain(idx, _exposure_gain_for_means(m, ref_mean))

            try:
                cpu = max(1, os.cpu_count() or 1)
                req = int(thread_count or 0)
                w_n = 1 if req == 1 else min(8, max(2, cpu // 4), max(1, len(frames) - 1))
                if w_n > 1 and req > 0:
                    w_n = min(w_n, req)
                if w_n <= 1:
                    for idx in range(1, len(frames)):
                        _one(idx)
                else:
                    with concurrent.futures.ThreadPoolExecutor(max_workers=w_n, thread_name_prefix='stream-rgb-exp') as pool:
                        futs = [pool.submit(run_with_scratch, parent_scratch, rgb_ctx.copy().run, _one, idx)
                                for idx in range(1, len(frames))]
                        try:
                            for fut in futs:
                                fut.result()
                        except BaseException as exc:
                            rgb_stop.set()
                            ingest.fail(exc)
                            for fut in futs:
                                fut.cancel()
                            raise
                        finally:
                            for fut in futs:
                                fut.cancel()
            except BaseException as exc:
                rgb_stop.set()
                ingest.fail(exc)
            finally:
                ingest.finish_gains()

        rgb_worker = threading.Thread(
            target=lambda: run_with_scratch(parent_scratch, rgb_ctx.run, _run_rgb_proxy),
            name='stream-rgb-exp-coord', daemon=True,
        )
        rgb_worker.start()

    align_ctx = contextvars.copy_context()

    def _run_alignment() -> None:
        from core.registration import deferred_warp_threads
        try:
            with deferred_warp_threads(thread_count if thread_count > 0 else None):
                kwargs = dict(align_kwargs, alignment_roi=alignment_roi,
                              should_cancel=_cancelled, progress_callback=None)
                params = inspect.signature(estimate_alignment_plan).parameters
                if 'on_frame_solved' in params:
                    kwargs['on_frame_solved'] = ingest.publish
                if not cache_plan and 'compute_digest' in params:
                    kwargs['compute_digest'] = False
                plan = estimate_alignment_plan(frames, **kwargs)
            for transform in plan.transforms:
                ingest.publish(transform.source_index, transform)
            outcome['plan'] = plan
        except BaseException as exc:
            ingest.fail(exc)
            outcome['error'] = exc
        finally:
            ingest.finish()

    worker = threading.Thread(
        target=lambda: run_with_scratch(parent_scratch, align_ctx.run, _run_alignment),
        name='stream-align', daemon=True,
    )
    worker.start()
    caller_focus_cb = extra.get('focus_callback')
    captured_focus = None
    stream_extra = extra
    if caller_focus_cb is not None:
        def _capture_focus(positions, scale):
            nonlocal captured_focus
            captured_focus = (positions, scale)
        stream_extra = {**extra, 'focus_callback': _capture_focus}
    try:
        result = fusion.fuse(frames, None, should_cancel=_cancelled, progress_callback=progress_callback,
                             live_preview=live_preview, thread_count=thread_count,
                             _streaming_device_ingest=ingest, **stream_extra)
    except GpuError:
        rgb_stop.set()
        if rgb_worker is not None:
            rgb_worker.join()
        # Let the in-flight alignment planner finish (respecting user cancel) so
        # two-pass fallback reuses the solved plan instead of restarting from frame 0.
        worker.join()
        if 'error' in outcome:
            raise outcome['error'] from None
        return _run_two_pass(existing_plan=outcome.get('plan'))
    except BaseException:
        stop.set()
        worker.join()
        if rgb_worker is not None:
            rgb_worker.join()
        raise
    worker.join()
    if rgb_worker is not None:
        rgb_worker.join()
    if 'error' in outcome:
        raise outcome['error']
    if ingest.error is not None:
        if isinstance(ingest.error, GpuError):
            return _run_two_pass(existing_plan=outcome.get('plan'))
        raise ingest.error
    plan = outcome['plan']
    if (handles_exposure or ingest.exposure_gains) and (details := getattr(fusion, 'fusion_details', None)) is not None:
        # Measured on the photos before alignment, so a tool cannot measure them again from the aligned ones.
        used = (ingest.gain(index) for index in range(len(frames)))
        fusion.fusion_details = replace(details, exposure_gains=tuple(1.0 if gain is None else gain for gain in used))
    crop_box = None
    if reg_params.get('auto_crop', True):
        top, bottom, left, right = _auto_crop_box(plan)
        if top >= bottom or left >= right:
            raise ValueError('Registration transforms have no common valid crop')
        if (top, bottom, left, right) != (0, result.shape[0], 0, result.shape[1]):
            result = result[top:bottom, left:right]
            crop_box = (top, bottom, left, right)
    if caller_focus_cb is not None and captured_focus is not None:
        positions, scale = captured_focus
        if crop_box is not None:
            top, bottom, left, right = crop_box
            positions = positions[top:bottom, left:right]
        caller_focus_cb(positions, scale)
    return result, plan


__all__ = ['StreamingEligibility', 'resolve_streaming_tiling', 'check_streaming_eligibility',
           'can_stream_align_and_fuse', 'stream_align_and_fuse', 'StreamingDeviceIngest']
