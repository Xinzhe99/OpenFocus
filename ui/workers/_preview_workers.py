from ui.workers._base import _BaseWorker, pyqtSignal
"""Preview-thread workers: render context, ROI frame preview, ROI alignment and aligned previews."""

import os, time
import cv2
import numpy as np

from copy import deepcopy
from constants import DEFAULT_THREAD_COUNT, RESOURCE_PREFERENCE_DEFAULT
from core.algorithms import alignment_steps, desktop_registration_parameters
from core.frame_storage import scratch_directory
from core.registration import ImageRegistration
from core.render_context import RegistrationDetails
from core.resource_policy import heavy_job
from utils.logging_setup import frame_details

from core.workers import (
    _align_ordered, _scale_roi
)


class RenderContextWorker(_BaseWorker):
    ready = pyqtSignal(object)
    failed = pyqtSignal(str)

    def __init__(self, processed_images, result, **context_kwargs):
        super().__init__()
        self.processed_images, self.result, self.context_kwargs = tuple(processed_images), result, deepcopy(context_kwargs)

    def run(self):
        from core.render_context import build_render_context
        def _exec():
            ctx = build_render_context(self.processed_images, self.result, should_cancel=lambda: self.is_cancelled, **self.context_kwargs)
            self._raise_if_cancelled()
            self.ready.emit(ctx)
        self._run_guard(
            _exec, on_cancel=lambda: self.failed.emit('CANCELLED: render context cancelled'),
            on_error=lambda exc: self.failed.emit(str(exc)),
            on_finally=lambda: setattr(self, 'processed_images', ()) or setattr(self, 'result', None) or setattr(self, 'context_kwargs', {}))


class ROIFramePreviewWorker(_BaseWorker):
    ready = pyqtSignal(object, object, object, object)
    failed = pyqtSignal(object, str)

    def __init__(self, frame, key, request, *, metadata=None, icc_profile=b""):
        super().__init__()
        self.frame, self.key, self.request, self.metadata = frame, key, request, metadata
        self.icc_profile = icc_profile if metadata is None else b""
        self.next_request = None

    def run(self):
        from core.source_previews import render_source_region
        def _exec():
            from core.workers import resolve_frame
            image = resolve_frame(self.frame)
            self._raise_if_cancelled()
            pixels, rect = render_source_region(image, self.request[2], self.request[3], self.metadata,
                                                icc_profile=self.icc_profile)
            if not self.is_cancelled:
                self.ready.emit(self.key, self.request, pixels, rect)
        self._run_guard(_exec, on_error=lambda exc: self.failed.emit(self.key, str(exc)),
                        on_finally=lambda: setattr(self, 'frame', None))


class ROIAlignmentWorker(_BaseWorker):
    finished_signal = pyqtSignal(object, float)
    error_signal = pyqtSignal(str)

    def __init__(self, raw_images, reg_downscale_width=None, thread_count: int = DEFAULT_THREAD_COUNT,
                 resource_preference=RESOURCE_PREFERENCE_DEFAULT, alignment="ecc", registration_parameters=None,
                 exposure_match=True, reverse_registration=False, use_gpu=True,
                 alignment_roi=None, *, auto_defect_repair=False):
        super().__init__()
        self.raw_images, self.reg_downscale_width = raw_images, reg_downscale_width
        self.resource_preference, self.alignment = resource_preference, alignment
        self.registration_parameters = desktop_registration_parameters(alignment, registration_parameters)
        self.exposure_match, self.auto_defect_repair = bool(exposure_match), bool(auto_defect_repair)
        self.defect_repair, self.reverse_registration, self.use_gpu = None, bool(reverse_registration), bool(use_gpu)
        self.alignment_roi = tuple(int(v) for v in alignment_roi) if alignment_roi is not None else None
        self.thread_count = self._clamp_thread_count(thread_count)

    def run(self):
        def _exec(_op):
            with heavy_job(lambda: self.is_cancelled), scratch_directory():
                self._run_admitted()
        self._run_logged_job(
            "roi_alignment",
            dict(method=self.alignment, reg_downscale_width=self.reg_downscale_width,
                 thread_count=self.thread_count, resource_preference=self.resource_preference, **frame_details(self.raw_images)),
            _exec, on_cancel=lambda: self.error_signal.emit("CANCELLED: alignment cancelled"),
            on_error=lambda e: self.error_signal.emit(str(e)))

    def _run_admitted(self):
        started, inputs = time.time(), self.raw_images
        if self.auto_defect_repair:
            from utils.sensor_cleanup import repair_persistent_defects
            inputs, self.defect_repair = repair_persistent_defects(inputs, lambda: self.is_cancelled, return_report=True)
        if not alignment_steps(self.alignment):
            self._raise_if_cancelled()
            self.registration_details = RegistrationDetails()
            self.finished_signal.emit(inputs, time.time() - started)
            return
        if self.reverse_registration:
            inputs = list(reversed(inputs))
        aligned_images, registration = _align_ordered(
            inputs, method=self.alignment, parameters=self.registration_parameters,
            downscale_width=self.reg_downscale_width, exposure_match=self.exposure_match,
            use_gpu=self.use_gpu, defer_warps=True, reversed_inputs=self.reverse_registration,
            alignment_roi=self.alignment_roi, output_path=None, thread_count=self.thread_count,
            resource_preference=self.resource_preference, should_cancel=lambda: self.is_cancelled)
        self._raise_if_cancelled()
        self.registration_details = RegistrationDetails(getattr(registration, 'dispatch', ()))
        if self.reverse_registration:
            aligned_images = list(reversed(aligned_images))
        self.finished_signal.emit(aligned_images, time.time() - started)


class AlignedPreviewWorker(_BaseWorker):
    finished_signal = pyqtSignal(object, object)
    error_signal = pyqtSignal(object, str)

    def __init__(self, frames, *, alignment="ecc", registration_parameters=None, alignment_roi=None,
                 max_edge: int = 640, thread_count: int = DEFAULT_THREAD_COUNT, cache_key=None):
        super().__init__()
        self.frames, self.alignment = list(frames), alignment
        self.registration_parameters = (
            desktop_registration_parameters(alignment, registration_parameters) if alignment and alignment != "none" else {})
        self.alignment_roi = tuple(int(v) for v in alignment_roi) if alignment_roi is not None else None
        self.max_edge, self.cache_key = max(128, int(max_edge)), cache_key
        self.thread_count = self._clamp_thread_count(thread_count or min(8, os.cpu_count() or 4), minimum=1, maximum=8)

    def run(self):
        def publish():
            aligned = self._compute()
            self._raise_if_cancelled()
            self.finished_signal.emit(self.cache_key, aligned)

        self._run_guard(publish, heavy=False, on_error=lambda exc: self.error_signal.emit(self.cache_key, str(exc)))

    def _compute(self):
        from core.workers import resolve_frame
        from core.source_frames import _small, display_image, ensure_preview
        self._raise_if_cancelled()
        if not self.frames:
            return []
        src_h, src_w = self.frames[0].shape[:2]
        proxies = []
        for frame in self.frames:
            self._raise_if_cancelled()
            preview = ensure_preview(frame, should_cancel=lambda: self.is_cancelled)
            if preview is None:
                preview = resolve_frame(frame, should_cancel=lambda: self.is_cancelled)
            proxies.append(np.ascontiguousarray(_small(display_image(preview), self.max_edge)))
        if len(proxies) < 2 or not self.alignment or self.alignment == "none":
            return proxies
        ph, pw = proxies[0].shape[:2]
        proxies = [p if p.shape[:2] == (ph, pw) else cv2.resize(p, (pw, ph), interpolation=cv2.INTER_AREA) for p in proxies]
        aligned = ImageRegistration(
            method=self.alignment, parameters=dict(self.registration_parameters), downscale_width=min(512, pw),
            accelerate_ecc=True, defer_warps=False,
            alignment_roi=_scale_roi(self.alignment_roi, (src_h, src_w), (ph, pw), clip_to_origin=True),
        ).process(proxies, thread_count=self.thread_count, should_cancel=lambda: self.is_cancelled)
        self._raise_if_cancelled()
        return [np.ascontiguousarray(resolve_frame(img, should_cancel=lambda: self.is_cancelled)) for img in aligned]
