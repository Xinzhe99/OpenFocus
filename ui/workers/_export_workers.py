from ui.workers._base import _BaseWorker, pyqtSignal
"""GIF and video export workers for registered stacks."""

import os
import time
import cv2

from core import source_frames
from core.registration import RegistrationCancelled
from utils.image_utils import to_display_uint8
from utils.logging_setup import frame_details

from core.workers import (
    _burn_frame_annotations, _downscale_max_edge,
    _raise_if_alpha_disallowed
)


class _ExportMediaWorker(_BaseWorker):
    """Shared metadata state for animated GIF and video export workers."""

    def __init__(self, images, file_path: str, label_manager, target_type: str,
                 scale_cfg, watermark_cfg, watermark_context, linear_dng_metadata):
        super().__init__()
        self.images, self.file_path = tuple(images), file_path
        self.label_manager, self.target_type = label_manager, target_type
        self.scale_cfg, self.watermark_cfg, self.watermark_context = scale_cfg, watermark_cfg, watermark_context
        self.linear_dng_metadata = linear_dng_metadata


class GifSaverWorker(_ExportMediaWorker):
    """后台保存GIF的线程"""
    finished_signal = pyqtSignal(bool, str)

    def __init__(self, images, file_path, duration_sec, label_manager, target_type, scale_cfg=None,
                 linear_dng_metadata=None, watermark_cfg=None, *, watermark_context=None, resolution='original'):
        super().__init__(images, file_path, label_manager, target_type, scale_cfg, watermark_cfg, watermark_context, linear_dng_metadata)
        self.duration_sec, self.resolution = duration_sec, resolution

    def run(self):
        import tempfile
        from PIL import GifImagePlugin, Image
        from core.stack_video_export import RESOLUTION_PRESETS, _try_fast_reduced_jpeg
        temporary = None
        def _exec(_op):
            from core.workers import resolve_frame
            nonlocal temporary
            max_edge = RESOLUTION_PRESETS[self.resolution]
            if not self.images:
                raise ValueError('Cannot save a GIF without frames')
            duration_ms = round(self.duration_sec * 1000)
            handle, temporary = tempfile.mkstemp(suffix='.gif', prefix='.openfocus-', dir=os.path.dirname(os.path.abspath(self.file_path)))
            os.close(handle)
            with source_frames.without_source_cache_growth(), open(temporary, 'wb') as writer:
                for index, frame in enumerate(self.images):
                    self._raise_if_cancelled()
                    image = resolve_frame(frame) if (image := _try_fast_reduced_jpeg(frame, max_edge, max_edge, has_annotations=bool(self.scale_cfg or self.watermark_cfg or self.label_manager), linear_dng_metadata=self.linear_dng_metadata)) is None else image
                    self._raise_if_cancelled()
                    _raise_if_alpha_disallowed((image,), True)
                    if self.linear_dng_metadata is not None:
                        from utils.linear_dng import develop_linear
                        image = develop_linear(image, self.linear_dng_metadata)
                    if self.label_manager is not None:
                        image = self.label_manager.prepare_bgr_image(self.target_type, image, index)
                    exif, value = self.watermark_context(index) if self.watermark_cfg and self.watermark_context else (None, None)
                    image = _downscale_max_edge(to_display_uint8(_burn_frame_annotations(
                        image, scale_cfg=self.scale_cfg, watermark_cfg=self.watermark_cfg,
                        exif_meta=exif, value=value, should_cancel=lambda: self.is_cancelled)), max_edge)
                    image = cv2.cvtColor(image, cv2.COLOR_GRAY2RGB if image.ndim == 2 else cv2.COLOR_BGR2RGB)
                    self._raise_if_cancelled()
                    with Image.fromarray(image) as rgb, rgb.quantize(colors=256) as paletted:
                        if index == 0:
                            writer.write(b''.join(GifImagePlugin.getheader(paletted, info={'loop': 0})[0]))
                        writer.write(b''.join(GifImagePlugin.getdata(paletted, duration=duration_ms, disposal=2, include_color_table=index > 0)))
                    del image
                writer.write(b';')
            self._raise_if_cancelled()
            from utils.file_modes import apply_destination_mode
            apply_destination_mode(temporary, self.file_path)
            os.replace(temporary, self.file_path)
            temporary = None
            self.finished_signal.emit(True, self.file_path)
        try:
            self._run_logged_job(
                "gif_save",
                dict(file_path=self.file_path, duration_sec=self.duration_sec, target_type=self.target_type,
                     scale_cfg=self.scale_cfg, resolution=self.resolution, **frame_details(self.images)),
                _exec, on_cancel=lambda: self.finished_signal.emit(False, 'CANCELLED'),
                on_error=lambda exc: self.finished_signal.emit(False, str(exc)))
        finally:
            if temporary and os.path.exists(temporary):
                os.remove(temporary)


class VideoSaverWorker(_ExportMediaWorker):
    progress_signal = pyqtSignal(int, int)
    finished_signal = pyqtSignal(bool, str, object)

    def __init__(self, images, file_path: str, options, label_manager=None, target_type: str = "registered", *,
                 scale_cfg=None, watermark_cfg=None, watermark_context=None, linear_dng_metadata=None,
                 prefer_ffmpeg: bool = True, checked_indices=None, frame_names=None):
        super().__init__(images, file_path, label_manager, target_type, scale_cfg, watermark_cfg, watermark_context, linear_dng_metadata)
        self.options, self.prefer_ffmpeg = options, bool(prefer_ffmpeg)
        self.checked_indices = None if checked_indices is None else tuple(checked_indices)
        self.frame_names = None if frame_names is None else tuple(frame_names)

    def run(self):
        from core.stack_video_export import VideoExportCancelled, VideoExportOptions, export_stack_video
        opts = self.options.normalized() if isinstance(self.options, VideoExportOptions) else VideoExportOptions().normalized()
        last_update = 0.0
        def report_progress(done, total):
            nonlocal last_update
            now = time.monotonic()
            if not self.is_cancelled and (done in (0, total) or now - last_update >= 0.04):
                self.progress_signal.emit(done, total)
                last_update = now
        def _exec(_op):
            result = export_stack_video(
                self.images, self.file_path, opts, target_type=self.target_type, label_manager=self.label_manager,
                scale_cfg=self.scale_cfg, watermark_cfg=self.watermark_cfg, watermark_context=self.watermark_context,
                linear_dng_metadata=self.linear_dng_metadata, progress_callback=report_progress,
                should_cancel=lambda: self.is_cancelled, prefer_ffmpeg=self.prefer_ffmpeg,
                checked_indices=self.checked_indices, frame_names=self.frame_names)
            self.finished_signal.emit(True, result.output_path, result)
        self._run_logged_job(
            "video_save",
            dict(file_path=self.file_path, fps=opts.fps, container=opts.container, quality=opts.quality,
                 resolution=opts.resolution, playback_mode=opts.playback_mode, stride=opts.stride, loops=opts.loops,
                 codec=opts.codec, target_type=self.target_type, scale_cfg=self.scale_cfg, **frame_details(self.images)),
            _exec, cancel_excs=(VideoExportCancelled, RegistrationCancelled),
            on_cancel=lambda: self.finished_signal.emit(False, "CANCELLED", None),
            on_error=lambda exc: self.finished_signal.emit(False, str(exc) or type(exc).__name__, None),
            check_cancelled_on_exc=True)
