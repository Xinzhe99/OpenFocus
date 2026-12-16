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
from typing import Callable, Optional

import numpy as np

from core.registration import RegistrationCancelled

_MIN_STREAM_PIXELS = 1_000_000  # below this the streaming overhead is not worth it
_STREAM_ALGORITHMS = ('openfocus_a', 'openfocus_b', 'openfocus_c', 'guided_filter', 'gfgfgf', 'dct', 'dtcwt')  # streaming GPU pipelines
_STREAM_INTERPOLATION = (None, 'lanczos', 'cubic', 'linear')  # GPU-ingest supported
_CANCEL_POLL_SECONDS = 0.05


def can_stream_align_and_fuse(*, steps, algorithm, use_gpu, tiling, mask_regions, img_resize,
                              reg_params, sort_mode, base_frame, save_aligned, frames,
                              alignment_roi=None, exposure_match=True) -> bool:
    """Whether this stack may take the single-pass streaming path.

    ``alignment_roi`` passes through to the planner; ``exposure_match`` only
    selects the proxy gain measurement (``None`` gains fall back to the
    fuser's host-side matching), so neither restricts the gate.
    """
    from core.multi_focus_fusion import ensure_openfocus_gpu_available
    from core.precision import is_fast
    if not (is_fast() and use_gpu and ensure_openfocus_gpu_available()):
        return False
    if tuple(steps) != ('openfocus',) or algorithm not in _STREAM_ALGORITHMS:
        return False
    if tiling or mask_regions or img_resize is not None or save_aligned:
        return False
    if len(frames) < 2 or not all(getattr(f, 'dtype', None) in (np.uint8, np.uint16) for f in frames):
        return False
    reg_params = reg_params or {}
    # Chain order must equal fusion order (0..N-1) anchored at frame 1.
    if int(reg_params.get('reference_frame', 1)) != 1:
        return False
    if str(sort_mode or 'asc') != 'asc' or str(base_frame or 'none') not in ('none', 'first'):
        return False
    if reg_params.get('interpolation', 'lanczos') not in _STREAM_INTERPOLATION:
        return False
    first = frames[0]
    return int(first.shape[0]) * int(first.shape[1]) >= _MIN_STREAM_PIXELS


class StreamingDeviceIngest:
    """``fusion_methods._openfocus_gpu_post.DeviceIngestPlan``-compatible ingest
    (``chain``, ``interpolation``, ``passthrough``, ``crop_rect``, ``dst_shape``,
    ``matrix``, ``gain``) whose matrices stream in as the alignment solves.
    """

    def __init__(self, count: int, *, chain=None, interpolation: str = 'lanczos',
                 exposure_gains: Optional[list] = None, should_cancel: Optional[Callable[[], bool]] = None,
                 handles_exposure: bool = False):
        self._cond = threading.Condition()
        self._finished = False
        self.chain = chain
        self.interpolation = interpolation
        self.passthrough = True
        self.is_streaming = True
        self.crop_rect = None
        self.should_cancel = should_cancel
        self.inverse_matrices: list[Optional[np.ndarray]] = [None] * int(count)
        self.solved_count = 0
        self.error: Optional[BaseException] = None
        self.exposure_gains = list(exposure_gains) if exposure_gains else None
        self.handles_exposure = bool(handles_exposure)
        self._gains: list[Optional[float]] = [None] * int(count)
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
            if self.handles_exposure and luma_mean is not None:
                if index == 0:
                    self._ref_mean = float(luma_mean)
                    self._gains[0] = 1.0
                elif self._ref_mean is not None:
                    from utils.image_utils import _exposure_gain_for_means
                    self._gains[index] = _exposure_gain_for_means(float(luma_mean), self._ref_mean)
            self._cond.notify_all()

    def fail(self, exc: BaseException) -> None:
        """Record an alignment failure and wake every waiter so nothing deadlocks."""
        with self._cond:
            if self.error is None:
                self.error = exc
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
        # Deferred exposure: gains land with each published matrix under the same lock.
        self.matrix(index)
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


def _proxy_exposure_gains(frames: list, *, should_cancel, match_rgb: bool) -> Optional[list]:
    """Proxy gains targeting frame 0, or ``None`` (full decode / mixed dtypes)
    so exposure matching stays on the fuser's host-side two-pass path.
    """
    from core import exposure_proxy
    from utils.image_utils import _exposure_gain_for_means
    dtypes = {np.dtype(f.dtype) for f in frames}
    if len(dtypes) != 1:
        return None
    normalize_uint16 = dtypes == {np.uint16}
    means = []
    for frame in frames:
        mean = exposure_proxy.fast_proxy_exposure_mean(
            frame, should_cancel, normalize_uint16=normalize_uint16, match_rgb=match_rgb)
        if mean is None:
            mean = exposure_proxy.raw_proxy_exposure_mean(
                frame, should_cancel, normalize_uint16=normalize_uint16, match_rgb=match_rgb)
        if mean is None:
            return None
        means.append(mean)
    return [_exposure_gain_for_means(mean, means[0]) for mean in means]


def _auto_crop_box(plan) -> tuple:
    """The common valid ``(top, bottom, left, right)`` box, mirroring ``apply_alignment_plan``."""
    bounds = [t.valid_bounds for t in plan.transforms]
    left, top = max(b[0] for b in bounds), max(b[1] for b in bounds)
    right, bottom = min(b[2] for b in bounds), min(b[3] for b in bounds)
    return top, bottom, left, right


def stream_align_and_fuse(frames, *, fusion, reg_params, exposure_match=True, thread_count=0,
                          should_cancel=None, progress_callback=None, live_preview=None,
                          fusion_kwargs=None):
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

    def _run_two_pass():
        # No device post chain: classic two-pass alignment + fusion.
        from core.registration import _align_openfocus_impl, deferred_warp_threads
        captured = {}

        def _capture(plan):
            captured['plan'] = plan

        with deferred_warp_threads(thread_count if thread_count > 0 else None):
            aligned = _align_openfocus_impl(
                frames, should_cancel=should_cancel, alignment_roi=alignment_roi,
                plan_callback=_capture, progress_callback=progress_callback, **align_kwargs)
        result = fusion.fuse(aligned, None, should_cancel=should_cancel, progress_callback=progress_callback,
                             live_preview=live_preview, thread_count=thread_count, **extra)
        return result, captured.get('plan')

    if chain is None:
        return _run_two_pass()

    gains = None
    handles_exposure = False
    if exposure_match and getattr(fusion, 'exposure_match', False):
        if getattr(fusion, 'exposure_match_rgb', False):
            gains = _proxy_exposure_gains(frames, should_cancel=should_cancel, match_rgb=True)
        else:
            # Per-frame gains stream in with each published matrix; no serial proxy pass.
            handles_exposure = True
    ingest = StreamingDeviceIngest(
        len(frames), chain=chain, interpolation=align_kwargs['interpolation'] or 'lanczos',
        exposure_gains=gains, should_cancel=should_cancel, handles_exposure=handles_exposure)
    stop = threading.Event()

    def _cancelled() -> bool:
        return stop.is_set() or (should_cancel is not None and bool(should_cancel()))

    ingest.should_cancel = _cancelled
    outcome: dict = {}

    def _run_alignment() -> None:
        from core.registration import deferred_warp_threads
        try:
            with deferred_warp_threads(thread_count if thread_count > 0 else None):
                kwargs = dict(align_kwargs, alignment_roi=alignment_roi,
                              should_cancel=_cancelled, progress_callback=None)
                if 'on_frame_solved' in inspect.signature(estimate_alignment_plan).parameters:
                    kwargs['on_frame_solved'] = ingest.publish
                plan = estimate_alignment_plan(frames, **kwargs)
            for transform in plan.transforms:
                ingest.publish(transform.source_index, transform)
            outcome['plan'] = plan
        except BaseException as exc:
            ingest.fail(exc)
            outcome['error'] = exc
        finally:
            ingest.finish()

    worker = threading.Thread(target=_run_alignment, name='stream-align', daemon=True)
    worker.start()
    try:
        result = fusion.fuse(frames, None, should_cancel=_cancelled, progress_callback=progress_callback,
                             live_preview=live_preview, thread_count=thread_count,
                             _streaming_device_ingest=ingest, **extra)
    except GpuError:
        stop.set()
        worker.join()
        return _run_two_pass()
    except BaseException:
        stop.set()
        worker.join()
        raise
    worker.join()
    if 'error' in outcome:
        raise outcome['error']
    plan = outcome['plan']
    if reg_params.get('auto_crop', True):
        top, bottom, left, right = _auto_crop_box(plan)
        if top >= bottom or left >= right:
            raise ValueError('Registration transforms have no common valid crop')
        if (top, bottom, left, right) != (0, result.shape[0], 0, result.shape[1]):
            result = result[top:bottom, left:right]
    return result, plan


__all__ = ['can_stream_align_and_fuse', 'stream_align_and_fuse', 'StreamingDeviceIngest']
