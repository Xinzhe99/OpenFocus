import datetime
import os
import re
import shutil
import threading
from dataclasses import replace
from time import monotonic
from typing import Any, Optional

from PyQt6.QtCore import Qt, QThread, pyqtSignal
from PyQt6.QtWidgets import QInputDialog, QMessageBox, QProgressDialog

from controllers._export_helpers import (
    _SelectedFrameLabels,
    _finished_stack_frames,
    _match_registered_record,
    _read_image_any,
    _read_layered_exif,
    _stack_checked_indices,
    _stack_frame_metadata,
)


def _elapsed_ms(started):
    return round((monotonic() - started) * 1000) if started is not None else None
from core.raw_look import finish, finish_frame, finish_layers, finished_profile, pixel_look
from locales import trans
from ui import styles as ui_styles
from ui.progress import show_waiting
from ui.ui_utils import show_error_box, show_message_box, show_warning_box
from utils.export_paths import create_stack_directory, frame_export_name
from ui.file_dialogs import FileDialog
from ui.frame_pixels import PixelProgress, is_qobject_alive, run_pixel_worker, window_unavailable
from utils.image_utils import ImageWriteError, get_imwrite_params, imwrite_auto  # noqa: F401
from utils.platform_utils import configure_native_worker_stack
from ui.ui_utils import style_message_box

_LAZY_IMPORTS = {
    'GifSaverWorker': ('ui.workers', 'GifSaverWorker'),
    'VideoSaverWorker': ('ui.workers', 'VideoSaverWorker'),
    'DurationDialog': ('dialogs', 'DurationDialog'),
    'HtmlAnimationDialog': ('dialogs.html_animation', 'HtmlAnimationDialog'),
    'StackVideoExportDialog': ('dialogs.stack_video_export', 'StackVideoExportDialog'),
    'resolve_frame': ('core.source_frames', 'resolve_frame'), 'materialize_frames': ('core.source_frames', 'materialize_frames'),
    'scalebar': ('utils', 'scalebar'), '_export_guards': ('utils', '_export_guards'),
}


def _resolve_lazy(name: str):
    value = globals().get(name)
    if value is not None:
        return value
    module_name, attr = _LAZY_IMPORTS[name]
    value = getattr(__import__(module_name, fromlist=[attr]), attr)
    globals()[name] = value
    return value


def __getattr__(name: str):
    if name in _LAZY_IMPORTS:
        return _resolve_lazy(name)
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")


_IMAGE_WRITE_MESSAGE_KEYS = {
    "exif_too_large": "image_write_exif_too_large",
    "icc_too_large": "image_write_icc_too_large",
    "tiff_too_large": "image_write_tiff_too_large",
    "jp2_unavailable": "image_write_jp2_unavailable",
}

ALLOWED_EXPORT_EXTENSION_MAP = {
    ext: ext for ext in (".png", ".jpg", ".bmp", ".tif", ".tiff", ".webp", ".jp2", ".psd", ".dng")
}
EXPORT_EXTENSION_ALIASES = {".jpeg": ".jpg", ".jpe": ".jpg", ".jfif": ".jpg"}
DEFAULT_EXPORT_EXTENSION = ".png"
_TIFF_COMPRESSION_NONE = 1


def image_write_error_text(exc: Exception) -> str:
    """Localize a metadata write failure without importing PyQt in the CLI."""
    if isinstance(exc, ImageWriteError):
        key = _IMAGE_WRITE_MESSAGE_KEYS.get(getattr(exc, "code", ""))
        if key:
            return trans.t(key)
    return str(exc)


def extension_from_filter(selected_filter: str) -> str:
    """First extension offered by a QFileDialog filter string."""
    match = re.search(r"\(([^)]*)\)", selected_filter or "")
    if not match:
        return ""
    for token in match.group(1).split():
        token = token.strip().lstrip("*").lower()
        if token.startswith(".") and token in ALLOWED_EXPORT_EXTENSION_MAP:
            return ALLOWED_EXPORT_EXTENSION_MAP[token]
    return ""


def _record_telemetry(feature: str, outcome: str, *, frames=None, profile_even_if_disabled: bool = False, **kwargs) -> None:
    from utils.feature_telemetry import is_feature_telemetry_enabled, profile_stack_inputs, record_feature_event

    if frames is not None:
        if is_feature_telemetry_enabled():
            kwargs = {**profile_stack_inputs(frames=frames), **kwargs}
        elif not profile_even_if_disabled:
            return
    record_feature_event(feature=feature, outcome=outcome, source="gui", **kwargs)


def _protect_sources(dest_path, extra_sources, context):
    from utils.layered_tiff import protect_sources, source_paths

    frozen = source_paths(
        extra_sources,
        getattr(context, "source_paths", ()) if context is not None else (),
        (name for f in (getattr(context, "frames", ()) or ()) if (name := getattr(f, "name", None)) and os.path.isabs(name)),
    )
    protect_sources((dest_path,), frozen)
    return frozen


def _format_bytes(count):
    return f"{count / 1024 ** 3:.1f} GB" if count >= 1024 ** 3 else f"{max(1, round(count / 1024 ** 2))} MB"


def layered_tiff_too_large_message(needed, limit):
    """Explain a layered TIFF refusal: what the format holds and why it needs memory."""
    return trans.t("layered_tiff_too_large").format(needed=_format_bytes(needed), limit=_format_bytes(limit))


def _develop_linear_image_and_frames(image, context, metadata, cancelled, *, materialize_lazy: bool):
    from utils.image_utils import srgb_icc_profile
    from utils.linear_dng import develop_linear

    profile = srgb_icc_profile()
    image = develop_linear(image, metadata)
    if context is not None and getattr(context, "frames", None):
        if materialize_lazy:
            developed = _resolve_lazy("materialize_frames")((develop_linear(f.image, metadata) for f in context.frames), should_cancel=cancelled)
        else:
            developed = []
            for frame in context.frames:
                if cancelled():
                    raise ValueError("Layered PSD export cancelled")
                developed.append(develop_linear(_resolve_lazy("resolve_frame")(frame.image, should_cancel=cancelled), metadata))
        context = replace(
            context,
            frames=tuple(replace(f, image=px) for f, px in zip(context.frames, developed)),
            linear_dng_metadata=None,
        )
    return image, context, profile


class LayeredTiffWorker(QThread):
    completed = pyqtSignal(bool, str)

    def __init__(self, path, image, context, icc_profile, *, exif=b""):
        super().__init__()
        configure_native_worker_stack(self)
        self.path, self.image, self.context, self.icc_profile = path, image, context, icc_profile
        self.exif = exif
        self.source_paths = ()
        self._cancelled = threading.Event()

    def cancel(self):
        self._cancelled.set()

    def run(self):
        try:
            from core.source_frames import ProcessedFrame, SourceFrame
            from utils.layered_tiff import (
                MAX_WORKING_BYTES, LayeredExportTooLarge, _cancelled,
                _preflight, _preflight_structure, export_layered_tiff,
            )

            cancelled = self._cancelled.is_set
            _cancelled(cancelled)
            sources_to_protect = _protect_sources(self.path, self.source_paths, self.context)
            _preflight_structure(self.image, self.context, self.icc_profile, cancelled)
            metadata = getattr(self.context, "linear_dng_metadata", None)
            if metadata is None:
                self.image, self.context, self.icc_profile = finish_layers(self.image, self.context, self.icc_profile)
            sources = [self.image, *(frame.image for frame in self.context.frames)]
            from core.resource_policy import ResourceLimitError, probe_resources, ram_ceiling, require_memory

            developed_bytes = sum(s.nbytes for s in sources) if metadata is not None else 0
            pixels = self.image.shape[0] * self.image.shape[1]
            largest = max(s.shape[0] * s.shape[1] for s in sources)
            layers = pixels * 6 * self.image.dtype.itemsize + sum(
                f.image.shape[0] * f.image.shape[1] * 4 * self.image.dtype.itemsize for f in self.context.frames
            )
            strips = max(min(128, s.shape[0]) * s.shape[1] * 80 for s in sources)
            needed = developed_bytes + layers * 8 + largest * 24 + strips + len(self.icc_profile) * 2 + 16 * 1024 * 1024
            try:
                require_memory(needed, user_limit=MAX_WORKING_BYTES)
            except ResourceLimitError as exc:
                raise LayeredExportTooLarge(needed, min(MAX_WORKING_BYTES, ram_ceiling(probe_resources()))) from exc

            image = _resolve_lazy("resolve_frame")(self.image, should_cancel=cancelled)
            _cancelled(cancelled)
            if image.shape != self.image.shape or image.dtype != self.image.dtype:
                raise ValueError("Resolved result does not match its descriptor")
            lazy = [f.image for f in self.context.frames if isinstance(f.image, (SourceFrame, ProcessedFrame))]
            originals = iter(_resolve_lazy("materialize_frames")(lazy, should_cancel=cancelled, staging_bytes=developed_bytes) if lazy else ())
            frames = []
            for frame in self.context.frames:
                _cancelled(cancelled)
                pixels = next(originals) if isinstance(frame.image, (SourceFrame, ProcessedFrame)) else frame.image
                if pixels.shape != frame.image.shape or pixels.dtype != frame.image.dtype:
                    raise ValueError("Resolved source does not match its descriptor")
                frames.append(replace(frame, image=pixels))
            context = replace(self.context, frames=tuple(frames))
            profile = self.icc_profile
            if metadata is not None:
                _preflight(image, context, profile, cancelled)
                _cancelled(cancelled)
                image, context, profile = _develop_linear_image_and_frames(image, context, metadata, cancelled, materialize_lazy=True)
                _cancelled(cancelled)
            export_layered_tiff(
                self.path, image, context, icc_profile=profile, cancelled=cancelled, protected_sources=sources_to_protect,
                exif=_read_layered_exif(self.exif),
            )
        except Exception as exc:
            if self._cancelled.is_set():
                self.completed.emit(False, "")
            elif isinstance(exc, LayeredExportTooLarge):
                self.completed.emit(False, layered_tiff_too_large_message(exc.needed, exc.limit))
            else:
                self.completed.emit(False, str(exc) or type(exc).__name__)
        else:
            self.completed.emit(True, os.fsdecode(self.path))


class LayeredPsdWorker(QThread):
    completed = pyqtSignal(bool, str)
    progress_changed = pyqtSignal(int, int, str, str)

    def __init__(self, path, image, context, icc_profile, *, labels=None,
                 output_id=None, annotations=None, watermark_exif=None, exif=b"",
                 linear_dng_metadata=None, icc_source_path: str = ""):
        super().__init__()
        configure_native_worker_stack(self)
        self.path, self.image, self.context, self.icc_profile = path, image, context, icc_profile
        self.exif, self.linear_dng_metadata, self.icc_source_path = exif, linear_dng_metadata, icc_source_path
        self.source_paths = ()
        self.labels, self.output_id = labels, output_id
        self.annotations = annotations or {"labels": [], "scale": None, "watermark": None}
        self.watermark_exif = watermark_exif
        self._cancelled = threading.Event()

    def cancel(self):
        self._cancelled.set()

    def _emit_progress(self, current: int, total: int, stage: str, detail: str = "") -> None:
        if not self._cancelled.is_set():
            self.progress_changed.emit(int(current), int(total), str(stage), str(detail))

    def run(self):
        try:
            from core.psd_export import export_layered_psd

            cancelled = self._cancelled.is_set
            sources_to_protect = _protect_sources(self.path, self.source_paths, self.context)
            image = _resolve_lazy("resolve_frame")(self.image, should_cancel=cancelled)
            metadata = (getattr(self.context, "linear_dng_metadata", None) if self.context is not None else None) or self.linear_dng_metadata
            profile = self.icc_profile or b""
            if not profile and self.icc_source_path:
                from core.image_loader import _read_icc_profile
                profile = _read_icc_profile(self.icc_source_path)
            context = self.context
            if metadata is not None:
                image, context, profile = _develop_linear_image_and_frames(image, context, metadata, cancelled, materialize_lazy=False)
            else:
                image, context, profile = finish_layers(image, context, profile)
                image = _resolve_lazy("resolve_frame")(image, should_cancel=cancelled)

            def prepare_result(pixels):
                if self.annotations["labels"]:
                    pixels = self.labels.prepare_bgr_image("output", pixels, 0, output_id=self.output_id)
                pixels = _resolve_lazy("scalebar").burn(pixels, self.annotations["scale"], strict=True)
                if self.annotations["watermark"]:
                    from utils import watermark
                    pixels = watermark.burn(
                        pixels, self.annotations["watermark"], exif_meta=self.watermark_exif, value=1, should_cancel=cancelled,
                    )
                return pixels

            export_layered_psd(
                self.path, image, context, icc_profile=profile, cancelled=cancelled,
                progress=self._emit_progress, protected_sources=sources_to_protect,
                prepare_result=prepare_result if any(self.annotations.values()) else None,
                exif=_read_layered_exif(self.exif),
            )
        except Exception as exc:
            self.completed.emit(False, "" if self._cancelled.is_set() else (str(exc) or type(exc).__name__))
        else:
            self.completed.emit(True, os.fsdecode(self.path))


class HtmlAnimationWorker(QThread):
    progress = pyqtSignal(int, int)
    completed = pyqtSignal(bool, str, int)

    def __init__(self, path, frames, labels, fused_image, options, linear_dng_metadata=None,
                 annotations=None, fused_annotations=None, *, fused_linear_dng_metadata=None):
        super().__init__()
        configure_native_worker_stack(self)
        self.path, self.frames, self.labels = path, tuple(frames), tuple(labels) if labels is not None else ()
        self.fused_image, self.options, self.linear_dng_metadata = fused_image, options, linear_dng_metadata
        self.fused_linear_dng_metadata = fused_linear_dng_metadata
        self.annotations, self.fused_annotations, self._cancelled = annotations, fused_annotations, threading.Event()

    def cancel(self):
        self._cancelled.set()

    def run(self):
        from core.html_animation_export import HtmlAnimationExportCancelled, export_html_animation
        from core.resource_policy import ResourceLimitError
        try:
            written = export_html_animation(
                self.path, self.frames, labels=self.labels, fused_image=self.fused_image,
                options=self.options, progress_callback=lambda i, n: self.progress.emit(i, n),
                should_cancel=self._cancelled.is_set, linear_dng_metadata=self.linear_dng_metadata,
                fused_linear_dng_metadata=self.fused_linear_dng_metadata,
                annotations=self.annotations, fused_annotations=self.fused_annotations,
            )
            selected = self.options.frame_range
            count = selected[1] - selected[0] if selected is not None else len(self.frames)
            self.completed.emit(True, written, count)
        except HtmlAnimationExportCancelled:
            self.completed.emit(False, "CANCELLED", 0)
        except ResourceLimitError:
            self.completed.emit(False, "CANCELLED" if self._cancelled.is_set() else trans.t("render_memory_warning"), 0)
        except Exception as exc:
            self.completed.emit(False, "CANCELLED" if self._cancelled.is_set() else (str(exc) or type(exc).__name__), 0)


def _window_unavailable(window: Any) -> bool:
    """True when the host window is torn down or closing."""
    return window_unavailable(window)


class ExportManager:
    """Handles save and export workflows for the main window."""

    def __init__(self, window: Any) -> None:
        self.window = window
        for attr in (
            "gif_progress_dialog", "gif_worker", "video_progress_dialog", "video_worker",
            "layered_worker", "layered_progress_dialog", "_layered_record",
            "psd_worker", "psd_progress_dialog", "_psd_record",
            "html_anim_worker", "html_anim_progress_dialog",
        ):
            setattr(self, attr, None)

    def active_workers(self):
        return tuple(w for w in (self.gif_worker, self.video_worker, self.layered_worker, self.psd_worker, self.html_anim_worker) if w is not None)

    def cancel_active_exports(self):
        for attr, cancel_fn in (
            ("gif_worker", self._cancel_gif), ("video_worker", self._cancel_video),
            ("layered_worker", self._cancel_layered_tiff), ("psd_worker", self._cancel_layered_psd),
            ("html_anim_worker", self._cancel_html_animation),
        ):
            if getattr(self, attr, None) is not None:
                cancel_fn()

    def _start_layered_progress(self, attr: str, title_key: str, text_key: str, cancel_slot) -> QProgressDialog:
        progress = QProgressDialog(trans.t(text_key), trans.t("btn_cancel"), 0, 0, self.window)
        show_waiting(progress)
        progress.setWindowTitle(trans.t(title_key))
        progress.setStyleSheet(ui_styles.PROGRESS_DIALOG_STYLE)
        progress.setWindowModality(Qt.WindowModality.WindowModal)
        progress.setMinimumDuration(0)
        progress.canceled.connect(cancel_slot)
        setattr(self, attr, progress)
        progress.show()
        return progress

    def _start_pixel_progress(self, attr: str, title_key: str, text_key: str, cancel_slot):
        from ui.frame_pixels import _PixelProgress
        dlg = _PixelProgress(self.window, trans.t(text_key), cancellable=True)
        dlg.setWindowTitle(trans.t(title_key))
        dlg.setWindowModality(Qt.WindowModality.WindowModal)
        dlg.canceled.connect(cancel_slot)
        setattr(self, attr, dlg)
        dlg.show()
        return dlg

    def _cancel_export(self, worker_attr: str, dialog_attr: str, *, pixel: bool = False) -> None:
        if (worker := getattr(self, worker_attr, None)) is not None:
            worker.cancel()
        dialog = getattr(self, dialog_attr, None)
        if pixel:
            if is_qobject_alive(dialog):
                dialog.mark_cancelling()
        elif dialog is not None:
            dialog.setLabelText(trans.t("depth_cancelling"))
            dialog.setCancelButton(None)
            dialog.show()

    def _finish_worker(self, worker_attr: str) -> None:
        worker = getattr(self, worker_attr, None)
        setattr(self, worker_attr, None)
        if worker is not None:
            worker.deleteLater()

    def _close_progress(self, dialog_attr: str, *, pixel: bool = False):
        dialog = getattr(self, dialog_attr, None)
        setattr(self, dialog_attr, None)
        if is_qobject_alive(dialog):
            if pixel:
                dialog.finish()
            else:
                dialog.close()
            dialog.deleteLater()

    def _complete_async_export(
        self, *, feature: str, success: bool, message: str, started_at=None,
        layer_count=None, frames=None, profile_even_if_disabled: bool = False,
        cancelled_token: str | None = "CANCELLED", use_saved_box: bool = False,
        saved_text_key: str = "msg_success", saved_info: str = "",
        error_title_key: str = "msg_save_failed_title", error_text_key: str = "msg_save_failed_text",
        error_detail: str = "", record_attr: str | None = None, worker=None,
        mark_annotations=None, remember_filter_key: str | None = None,
    ) -> None:
        window = self.window
        if _window_unavailable(window):
            return
        elapsed_ms = _elapsed_ms(started_at)
        if cancelled_token is not None and message == cancelled_token:
            _record_telemetry(feature, "cancelled", frames=frames, profile_even_if_disabled=profile_even_if_disabled, duration_ms=elapsed_ms)
            if cancelled_token == "CANCELLED":
                window.statusBar().showMessage(trans.t("compare_cancelled"), 8000)
            return
        if success:
            _record_telemetry(
                feature, "success", frames=frames, profile_even_if_disabled=profile_even_if_disabled,
                duration_ms=elapsed_ms, layer_count=layer_count if layer_count else None,
            )
            if record_attr and (rec := getattr(self, record_attr, None)) is not None and worker is not None:
                window.output_manager._mark_record_exported(rec, worker.image, message, mark_annotations)
            if remember_filter_key:
                from utils.settings_store import remember_image_save
                remember_image_save(message, trans.t(remember_filter_key))
            if use_saved_box:
                _show_saved_box_with_open_folder(
                    window, trans.t("msg_success"), trans.t(saved_text_key), saved_info, message, elapsed_ms=elapsed_ms,
                )
            else:
                from ui.output_share import notify_saved_path
                notify_saved_path(window, message, elapsed_ms=elapsed_ms)
        else:
            _record_telemetry(
                feature, "failed", frames=frames, profile_even_if_disabled=profile_even_if_disabled,
                duration_ms=elapsed_ms, error_code=message,
            )
            if error_detail:
                show_message_box(window, trans.t(error_title_key), trans.t(error_text_key), error_detail, QMessageBox.Icon.Critical)
            elif error_title_key != "msg_save_failed_title":
                show_error_box(window, trans.t(error_title_key), f"{trans.t(error_text_key)}\n{message}")
            else:
                show_error_box(window, trans.t(error_title_key), trans.t(error_text_key), message)

    def normalize_export_path(self, file_path: str, fallback_extension: str = DEFAULT_EXPORT_EXTENSION, selected_filter: str = "") -> str:
        """Map a user supplied path onto a supported export extension."""
        root, ext = os.path.splitext(file_path)
        ext_lower = ext.lower()
        fallback = (fallback_extension or DEFAULT_EXPORT_EXTENSION).lower()
        if fallback not in ALLOWED_EXPORT_EXTENSION_MAP:
            fallback = DEFAULT_EXPORT_EXTENSION
        if not ext:
            return self._safe_export_path(root + (extension_from_filter(selected_filter) or fallback))
        if ext_lower in ALLOWED_EXPORT_EXTENSION_MAP or ext_lower in EXPORT_EXTENSION_ALIASES:
            return self._safe_export_path(file_path)
        raise ValueError(f'{trans.t("msg_save_failed_info_write")} {ext} · PNG / TIFF / JPG / BMP / WebP')

    def _safe_export_path(self, path, extra_sources=()):
        sources = [
            *(getattr(self.window, "image_source_paths", ()) or ()),
            *(getattr(getattr(self.window, "image_loader", None), "image_paths", ()) or ()),
            *(getattr(self.window, "_standalone_retouch_paths", ()) or ()),
            *extra_sources,
        ]
        target = os.path.normcase(os.path.realpath(path))
        checked = set()
        for source in sources:
            if not source:
                continue
            source = os.fspath(source)
            if source in checked:
                continue
            checked.add(source)
            same = target == os.path.normcase(os.path.realpath(source))
            if not same and os.path.exists(path) and os.path.exists(source):
                same = os.path.samefile(path, source)
            if same:
                raise ValueError(f'{trans.t("msg_save_failed_text")}\n{source}')
        return path

    def _fusion_tag(self, method: str | None = None) -> str:
        from core.algorithms import get_fusion
        method = self.window.current_fusion_method() if method is None else method
        return "None" if method == "none" else get_fusion(method).file_tag

    def _align_tag(self, method: str | None = None) -> str:
        from core.algorithms import get_registration
        method = self.window.current_alignment_method() if method is None else method
        return "NoAlign" if method == "none" else get_registration(method).file_tag

    def generate_default_filename(
        self, *, fusion_method: str | None = None, alignment_method: str | None = None,
        context: Optional[dict[str, Any]] = None,
    ) -> str:
        now = datetime.datetime.now()
        w = self.window
        f_tag, a_tag = self._fusion_tag(fusion_method), self._align_tag(alignment_method)
        method_id = fusion_method if fusion_method is not None else w.current_fusion_method()
        params_getter = getattr(w, "fusion_parameters_for", None)
        fusion_params = params_getter(method_id) if callable(params_getter) and method_id and method_id != "none" else {}
        from core.filename_template import apply_output_naming, build_default_output_filename, build_template_context
        default_name = build_default_output_filename(now, f_tag, a_tag, method_id=method_id, fusion_params=fusion_params)
        prefix = getattr(w, "output_name_prefix", "")
        template = (getattr(w, "output_filename_template", "") or "").strip()
        if not template:
            from utils.export_paths import prefix_output_name
            return prefix_output_name(prefix, default_name)

        filenames = (context or {}).get("source_files")
        if filenames is None:
            filenames = getattr(w, "image_filenames", None) or getattr(w, "image_source_paths", None) or ()
        fusion_img = getattr(w, "fusion_result", None)
        width = height = None
        if fusion_img is not None and len(getattr(fusion_img, "shape", ())) >= 2:
            height, width = int(fusion_img.shape[0]), int(fusion_img.shape[1])
        else:
            raw = getattr(w, "raw_images", None) or ()
            if raw and len(getattr(raw[0], "shape", ())) >= 2:
                height, width = int(raw[0].shape[0]), int(raw[0].shape[1])

        ctx = build_template_context(
            filenames=filenames, folder_path=str(getattr(w, "current_folder_path", "") or ""),
            method=f_tag, align=a_tag, frame_count=len(getattr(w, "raw_images", None) or filenames),
            width=width, height=height, fusion_params=fusion_params, now=now,
        )
        if context:
            ctx.update(context)
        return apply_output_naming(default_name, template=template, prefix=prefix, context=ctx)

    def _input_stack_filename(self, frames, indices, *, stride: int = 1) -> str:
        w = self.window
        if not (getattr(w, "output_filename_template", "") or "").strip():
            return f"Input_Stack_{datetime.datetime.now().strftime('%Y%m%d_%H%M%S')}"
        selected = indices if indices is not None else range(len(frames))
        last_step = (len(selected) - 1) // stride
        first, last = selected[0], selected[last_step * stride]
        paths, names = getattr(w, "image_source_paths", None) or (), getattr(w, "image_filenames", None) or ()
        source_path = lambda idx: paths[idx] if idx < len(paths) else ""
        frame_name = lambda idx: (names[idx] if idx < len(names) else "") or source_path(idx)
        shape = getattr(frames[first], "shape", ())
        width, height = (int(shape[1]), int(shape[0])) if len(shape) >= 2 else ("", "")
        return self.generate_default_filename(
            fusion_method="none", alignment_method="none",
            context={
                "source_files": (frame_name(first), frame_name(last)),
                "source_file_name": source_path(first), "frames": last_step + 1, "width": width, "height": height,
            },
        )

    def _current_output_record(self, item=None):
        window = self.window
        output_manager, output_list = getattr(window, "output_manager", None), getattr(window, "output_list", None)
        target_item = item if item is not None else (output_list.currentItem() if output_list is not None else None)
        return output_manager.record_for_item(target_item) if output_manager is not None and target_item is not None else None

    def selected_output(self):
        """(image, default filename) of the output selected in the output list, or None."""
        window = self.window
        lst, results = getattr(window, "output_list", None), getattr(window, "fusion_results", None) or []
        if lst is None or window.fusion_result is None or not 0 <= (row := lst.currentRow()) < len(results):
            return None
        item = lst.item(row)
        manager = getattr(window, "output_manager", None)
        record = manager.record_for_item(item) if manager is not None else None
        name = record.label if record is not None else (item.text() if item is not None else "")
        return results[row], self.filename_from_label(name)

    @staticmethod
    def filename_from_label(label: str) -> str:
        """Convert an output-list label into a safe default filename."""
        return re.sub(r'[\\/:*?"<>|\s]+', "_", (label or "").replace(" — ", "_").strip()) or "OpenFocus_result"

    def generate_default_foldername(self) -> str:
        timestamp = datetime.datetime.now().strftime("%Y%m%d_%H%M%S")
        folder_path = getattr(self.window, "current_folder_path", None)
        return f"{os.path.basename(folder_path) if folder_path else 'OpenFocus_Stack'}_{timestamp}_{self._fusion_tag()}_{self._align_tag()}"

    def _selected_aligned_dir(self):
        """Folder of the selected align-only result, or None."""
        lst = getattr(self.window, "output_list", None)
        item = lst.currentItem() if lst is not None else None
        if item is None:
            return None
        from controllers.output_manager import ALIGNED_DIR_ROLE
        folder = item.data(ALIGNED_DIR_ROLE)
        return folder if folder and os.path.isdir(folder) else None

    def _prepare_layered_export(
        self, worker_attr: str, record, path: str, *, action_key: str, missing_key: str,
        exts: tuple[str, ...], default_ext: str, ext_err_key: str, require_retouchable: bool = False,
    ):
        window = self.window
        if getattr(self, worker_attr, None) is not None:
            return None
        if record is None or (not record.retouchable if require_retouchable else getattr(record, "image", None) is None):
            show_warning_box(window, trans.t(action_key), trans.t(missing_key))
            return None
        if require_retouchable:
            from utils import watermark
            if watermark.any_active(window, record):
                show_warning_box(window, trans.t(action_key), trans.t("watermark_layered_blocked"))
                return None
        root, ext = os.path.splitext(path)
        if not ext:
            path = root + default_ext
        elif ext.lower() not in exts:
            show_error_box(window, trans.t("msg_save_failed_title"), trans.t(ext_err_key))
            return None
        context = getattr(record, "context", None)
        try:
            from utils.layered_tiff import source_paths
            frozen_sources = source_paths(
                getattr(record, "source_paths", ()),
                getattr(context, "source_paths", ()) if context is not None else (),
                (name for f in (getattr(context, "frames", ()) or ()) if (name := getattr(f, "name", None)) and os.path.isabs(name)),
            )
            self._safe_export_path(path, frozen_sources)
            if context is not None and "source_paths" in getattr(context, "__dataclass_fields__", {}):
                context = replace(context, source_paths=frozen_sources)
        except (ValueError, OSError) as exc:
            show_error_box(window, trans.t("msg_save_failed_title"), str(exc))
            return None
        return path, context, frozen_sources

    def _layered_export_exif(self, record) -> bytes | str:
        if getattr(self.window, "strip_exif_on_export", False):
            return b""
        if getattr(record, "annotations_baked", False) and (path := getattr(record, "export_path", "")):
            return os.fsdecode(path)
        context = getattr(record, "context", None)
        return getattr(context, "source_exif", b"") or getattr(record, "source_exif", b"") or b""

    def export_layered_tiff(self, record, original, path) -> None:
        prepared = self._prepare_layered_export(
            "layered_worker", record, path,
            action_key="action_export_layered_tiff", missing_key="layered_tiff_no_source",
            exts=(".tif", ".tiff"), default_ext=".tif", ext_err_key="layered_tiff_extension", require_retouchable=True,
        )
        if prepared is None:
            return
        path, context, frozen_sources = prepared
        self._start_layered_progress("layered_progress_dialog", "action_export_layered_tiff", "layered_tiff_exporting", self._cancel_layered_tiff)
        worker = LayeredTiffWorker(path, record.image, context, record.icc_profile or context.icc_profile,
                                   exif=self._layered_export_exif(record))
        worker.source_paths = frozen_sources
        self.layered_worker, self._layered_record = worker, original
        worker.completed.connect(self._layered_tiff_completed)
        worker.finished.connect(self._layered_tiff_finished)
        self._layered_started_at = monotonic()
        worker.start()

    def _cancel_layered_tiff(self):
        self._cancel_export("layered_worker", "layered_progress_dialog")

    def _layered_tiff_completed(self, success, message):
        worker = self.layered_worker
        img = getattr(worker, "image", None)
        self._complete_async_export(
            feature="export_layered_tiff", success=success, message=message,
            started_at=getattr(self, "_layered_started_at", None),
            frames=[img] if img is not None else (), profile_even_if_disabled=True,
            cancelled_token="", error_title_key="action_export_layered_tiff",
            record_attr="_layered_record", worker=worker,
            mark_annotations={"labels": [], "scale": None, "watermark": None}, remember_filter_key="layered_tiff_filter",
        )

    def _layered_tiff_finished(self):
        self._close_progress("layered_progress_dialog")
        self.layered_worker = self._layered_record = None

    def export_layered_psd(self, record, original, path) -> None:
        """Export the selected output (plus aligned source layers and masks) as PSD v1."""
        prepared = self._prepare_layered_export(
            "psd_worker", record, path,
            action_key="action_export_layered_psd", missing_key="layered_psd_no_result",
            exts=(".psd", ".psb"), default_ext=".psd", ext_err_key="layered_psd_extension",
        )
        if prepared is None:
            return
        path, context, frozen_sources = prepared
        window = self.window
        try:
            from utils import watermark
            labels = window.label_manager.snapshot()
            annotations = window.output_manager._annotation_state(record, labels)
            watermark_exif = watermark.context_exif_meta(window, target="output", record=record) if annotations["watermark"] else None
        except (ValueError, OSError) as exc:
            show_error_box(window, trans.t("msg_save_failed_title"), str(exc))
            return

        self._start_layered_progress("psd_progress_dialog", "action_export_layered_psd", "layered_psd_exporting", self._cancel_layered_psd)
        profile = getattr(record, "icc_profile", b"") or (getattr(context, "icc_profile", b"") if context is not None else b"")
        icc_src = os.fsdecode(record.export_path) if (not profile and getattr(record, "annotations_baked", False) and getattr(record, "export_path", "")) else ""
        worker = LayeredPsdWorker(
            path, record.image, context, profile, labels=labels,
            output_id=record.output_id, annotations=annotations, watermark_exif=watermark_exif,
            exif=self._layered_export_exif(record),
            linear_dng_metadata=getattr(record, "linear_dng_metadata", None), icc_source_path=icc_src,
        )
        worker.source_paths = frozen_sources
        self.psd_worker, self._psd_record = worker, original
        worker.progress_changed.connect(self._layered_psd_progress)
        worker.completed.connect(self._layered_psd_completed)
        worker.finished.connect(self._layered_psd_finished)
        self._psd_started_at = monotonic()
        worker.start()

    def _layered_psd_progress(self, current: int, total: int, stage: str, detail: str) -> None:
        dialog = self.psd_progress_dialog
        if not is_qobject_alive(dialog) or (self.psd_worker is not None and self.psd_worker._cancelled.is_set()):
            return
        if total > 0:
            if dialog.maximum() != total:
                dialog.setRange(0, total)
            dialog.setValue(max(0, min(total, current)))
        if stage == "masks":
            base = trans.t("layered_psd_progress_masks")
            dialog.setLabelText(f"{base} ({detail})" if detail else base)
        elif stage == "layer":
            ctx = getattr(self.psd_worker, "context", None) if self.psd_worker is not None else None
            n_sources = len(getattr(ctx, "frames", ()) or ()) if ctx is not None else 0
            n_layers = n_sources + 1 if n_sources > 0 else (max(1, total - 2) if total >= 3 else max(1, total - 1))
            mask_steps = (max(0, total - n_layers - 1) if total > n_layers else 0) if n_sources > 0 else (1 if total >= 3 else 0)
            base = trans.t("layered_psd_progress_layer").format(current=max(1, min(n_layers, current - mask_steps)), total=n_layers)
            if detail:
                short_name = detail if len(detail) <= 32 else detail[:29] + "..."
                dialog.setLabelText(f"{base} ({short_name})")
            else:
                dialog.setLabelText(base)
        elif stage == "composite":
            dialog.setLabelText(trans.t("layered_psd_progress_composite"))

    def _cancel_layered_psd(self):
        self._cancel_export("psd_worker", "psd_progress_dialog")

    def _layered_psd_completed(self, success, message):
        worker = self.psd_worker
        img = getattr(worker, "image", None)
        self._complete_async_export(
            feature="export", success=success, message=message,
            started_at=getattr(self, "_psd_started_at", None),
            frames=[img] if img is not None else (), profile_even_if_disabled=True,
            cancelled_token="", error_title_key="action_export_layered_psd",
            record_attr="_psd_record", worker=worker, mark_annotations=getattr(worker, "annotations", None),
        )

    def _layered_psd_finished(self):
        self._close_progress("psd_progress_dialog")
        self.psd_worker = self._psd_record = None

    def export_layered_psd_dialog(self, item=None) -> None:
        """Prompt for a .psd destination and export the selected output as a layered PSD."""
        window = self.window
        original = self._current_output_record(item)
        if original is None and getattr(window, "fusion_result", None) is not None:
            from controllers.output_manager import OutputRecord
            original = OutputRecord.create(
                window.fusion_result, self.generate_default_filename(), context=getattr(window, "last_render_context", None),
            )
        if original is None or getattr(original, "image", None) is None:
            show_warning_box(window, trans.t("action_export_layered_psd"), trans.t("layered_psd_no_result"))
            return
        record = original.snapshot_for_export()
        from utils.settings_store import image_save_default, remember_image_save
        file_path, _ = FileDialog.getSaveFileName(
            window, trans.t("action_export_layered_psd"),
            image_save_default(self.filename_from_label(record.label) + ".psd"), trans.t("layered_psd_filter"),
        )
        if file_path:
            remember_image_save(file_path)
            self.export_layered_psd(record, original, file_path)

    def _contrast_target(self, item=None):
        """Return (image, default_stem, source_paths) for contrast map export."""
        window = self.window
        record = self._current_output_record(item)
        if record is not None and getattr(record, "image", None) is not None:
            return record.image, self.filename_from_label(record.label) + "_contrast", getattr(record, "source_paths", ())
        if getattr(window, "fusion_result", None) is not None:
            return window.fusion_result, self.generate_default_filename() + "_contrast", ()
        raw = getattr(window, "raw_images", None) or ()
        if raw:
            idx = max(0, min(len(raw) - 1, int(getattr(window, "current_display_index", 0) or 0)))
            names = getattr(window, "image_filenames", None) or ()
            stem = os.path.splitext(names[idx])[0] if idx < len(names) else f"frame_{idx + 1}"
            return raw[idx], self.filename_from_label(stem) + "_contrast", ()
        return None, "", ()

    def _run_single_image_dialog(
        self, *, title: str, default_name: str, filters: str, extra_sources,
        resolve_path, writer, progress=None, cancellable: bool = False,
        remember_mode: str = "on_success", telemetry_feature: str | None = None,
        telemetry_kwargs: dict | None = None,
    ) -> None:
        from utils.settings_store import image_save_default, remember_image_save
        window = self.window
        path, selected_filter = FileDialog.getSaveFileName(window, title, image_save_default(default_name), filters)
        if not path:
            return
        if remember_mode == "before":
            remember_image_save(path)
        try:
            path, extra = resolve_path(path, selected_filter)
            self._safe_export_path(path, extra_sources)
            if remember_mode == "validated":
                remember_image_save(path)
            started = monotonic()
            ok = run_pixel_worker(
                window, title, lambda: writer(path, extra),
                **({"progress": progress, "cancellable": True} if cancellable else {}),
            )
            if not ok:
                if cancellable and progress is not None and progress.cancelled:
                    if telemetry_feature:
                        _record_telemetry(telemetry_feature, "cancelled")
                    return
                if remember_mode == "on_success" or remember_mode == "validated":
                    raise OSError(trans.t("msg_save_failed_info_write"))
                show_error_box(window, trans.t("msg_save_failed_title"), trans.t("msg_save_failed_text"), trans.t("msg_save_failed_info_write"))
                return
            if remember_mode == "on_success":
                remember_image_save(path)
            if telemetry_feature:
                _record_telemetry(telemetry_feature, "success", **(telemetry_kwargs or {}))
            from ui.output_share import notify_saved_path
            notify_saved_path(window, path, elapsed_ms=_elapsed_ms(started))
        except Exception as exc:
            if telemetry_feature:
                if type(exc).__name__ == "DepthMapCancelled":
                    _record_telemetry(telemetry_feature, "cancelled")
                    return
                _record_telemetry(telemetry_feature, "failed", error_code=exc)
            show_error_box(window, trans.t("msg_save_failed_title"), trans.t("msg_save_failed_text"), image_write_error_text(exc))

    def export_contrast_map_dialog(self, item=None) -> None:
        """Compute and save a 16-bit grayscale or 8-bit colorized contrast map."""
        target_image, default_stem, extra_sources = self._contrast_target(item=item)
        if target_image is None:
            show_warning_box(self.window, trans.t("contrast_map_title"), trans.t("contrast_map_no_image"))
            return
        formats = {
            trans.t("contrast_map_filter_png16"): (".png", 16, None),
            trans.t("contrast_map_filter_tiff16"): (".tif", 16, None),
            trans.t("contrast_map_filter_png8_color"): (".png", 8, "turbo"),
        }
        from core.depth_products import export_contrast_map

        def resolve_path(path, selected_filter):
            ext, bit_depth, colormap = formats.get(selected_filter, (".png", 16, None))
            return (path if os.path.splitext(path)[1] else path + ext), (bit_depth, colormap)

        self._run_single_image_dialog(
            title=trans.t("contrast_map_title"), default_name=default_stem + ".png",
            filters=";;".join(formats), extra_sources=extra_sources,
            resolve_path=resolve_path,
            writer=lambda p, opts: export_contrast_map(p, _resolve_lazy("resolve_frame")(target_image), bit_depth=opts[0], colormap=opts[1]),
            remember_mode="before",
        )

    def export_defect_map_dialog(self, record) -> None:
        report = record.defect_repair_report
        if report is None:
            return
        from utils.layered_tiff import source_paths
        from utils.sensor_cleanup import visualize_defect_map

        png_filter = trans.t("defect_map_png_filter")

        def resolve_path(path, _sel):
            root, ext = os.path.splitext(path)
            if ext and ext.lower() != ".png":
                raise ValueError(f'{trans.t("msg_save_failed_info_write")} {ext} · {png_filter}')
            return (path if ext else root + ".png"), None

        self._run_single_image_dialog(
            title=trans.t("action_export_defect_map"),
            default_name=self.filename_from_label(record.label) + "_defects.png",
            filters=png_filter,
            extra_sources=source_paths(record.source_paths, getattr(record.context, "source_paths", ())),
            resolve_path=resolve_path,
            writer=lambda p, _e: imwrite_auto(p, visualize_defect_map(report), strip_exif=True, raise_on_error=True),
            remember_mode="validated",
        )

    def export_rendered_depth_dialog(self, record, *, colorized: bool) -> None:
        from core.depth_map import DepthMapCancelled
        from core.depth_products import export_rendered_depth
        from core.resource_policy import heavy_job
        from ui.frame_pixels import PixelProgress
        from utils.layered_tiff import source_paths

        context = record.context
        if context is None or context.rendered_depth is None:
            return
        suffix, filters = (".png", "PNG (*.png)") if colorized else (".tif", "TIFF Float32 (*.tif *.tiff)")
        allowed = (".png",) if colorized else (".tif", ".tiff")
        progress = PixelProgress()

        def resolve_path(path, _sel):
            _, ext = os.path.splitext(path)
            if ext and ext.lower() not in allowed:
                raise ValueError(f'{trans.t("msg_save_failed_info_write")} {ext} · {filters}')
            return (path if ext else path + suffix), None

        def write_map(path, _extra):
            from core.registration import RegistrationCancelled
            try:
                with heavy_job(lambda: progress.cancelled):
                    return export_rendered_depth(path, context, colorized=colorized, should_cancel=lambda: progress.cancelled)
            except RegistrationCancelled:
                raise DepthMapCancelled() from None

        self._run_single_image_dialog(
            title=trans.t("output_depth_color" if colorized else "output_depth_values"),
            default_name=self.filename_from_label(record.label) + ("_depth_color" if colorized else "_depth") + suffix,
            filters=filters, extra_sources=source_paths(record.source_paths, context.source_paths),
            resolve_path=resolve_path, writer=write_map, progress=progress, cancellable=True,
            telemetry_feature="depth_map", telemetry_kwargs={"fusion_method": getattr(context, "method", None)},
        )

    def save_result(self) -> None:
        window = self.window
        output_list, output_manager = getattr(window, "output_list", None), getattr(window, "output_manager", None)
        if output_list is not None and output_manager is not None and output_list.currentItem() is not None:
            output_manager.save_output_image_as(output_list.currentItem())
            return
        if getattr(window, "preview_result", None) is not None:
            show_warning_box(window, trans.t("info_preview_quality"), trans.t("preview_draft_export_hint"))
            return

        aligned_dir = self._selected_aligned_dir()
        if aligned_dir is None and window.fusion_result is None:
            staged = getattr(window, "aligned_stack_dir", None)
            if staged and os.path.isdir(staged):
                aligned_dir = staged
        if aligned_dir is not None:
            item = output_list.currentItem() if output_list is not None else None
            self._save_aligned_dir(
                aligned_dir,
                record=output_manager.record_for_item(item) if output_manager is not None and item is not None else None,
            )
            return

        selected = self.selected_output()
        default_filename = None
        if selected is not None:
            result_to_save, default_filename = selected
        elif window.fusion_result is not None:
            result_to_save = window.fusion_result
        elif window.registration_results:
            self.save_result_stack()
            return
        else:
            show_warning_box(window, trans.t("msg_no_result_title"), trans.t("msg_no_result_text"))
            return

        labels = window.label_manager.snapshot()
        record = output_manager.record_for_image(result_to_save) if output_manager is not None else None
        baked = bool(record is not None and record.annotations_baked)
        preview_record = getattr(window, "_wipe_preview_record", None)
        metadata = record.linear_dng_metadata if record is not None else None
        if metadata is None and preview_record is not None and preview_record.image is result_to_save:
            metadata = preview_record.linear_dng_metadata
        if metadata is None and result_to_save is window.fusion_result:
            metadata = (getattr(getattr(window, "render_manager", None), "_render_context", None) or {}).get("linear_dng_metadata")

        cfg = _resolve_lazy("scalebar").export_cfg(window, target="output", record=record)
        from utils import watermark
        wm_cfg = watermark.export_cfg(window, target="output", record=record)
        default_filename = default_filename or self.generate_default_filename()
        tiff32_filter, psd_filter = trans.t("export_filter_tiff32"), trans.t("layered_psd_filter")
        from core.registration import RegistrationCancelled
        filters = ";;".join(("PNG 8/16-bit (*.png)", "TIFF 8/16-bit (*.tif *.tiff)", tiff32_filter, "JPG 8-bit (*.jpg)", trans.t("export_filter_jp2"), "BMP 8-bit (*.bmp)", "WebP 8-bit (*.webp)", trans.t("linear_dng_filter"), psd_filter))
        from utils.settings_store import image_save_default, image_save_filter, remember_image_save
        file_path, selected_filter = FileDialog.getSaveFileName(
            window, trans.t("action_save"),
            image_save_default(default_filename, filters), filters, image_save_filter(filters),
        )
        if not file_path:
            return
        remember_image_save(file_path, selected_filter)

        progress = None
        try:
            if selected_filter == psd_filter or os.path.splitext(file_path)[1].lower() in (".psd", ".psb"):
                self._export_psd_result(result_to_save, record, default_filename, file_path)
                return
            file_path = self.normalize_export_path(file_path, selected_filter=selected_filter)
            from utils.logging_setup import log_action, log_operation
            log_action("export_image", path=file_path)
            if os.path.splitext(file_path)[1].lower() == ".dng":
                self._export_dng_result(result_to_save, record, default_filename, metadata, wm_cfg, file_path, labels)
                return
            render_context = getattr(record, "context", None) if record is not None else None
            if render_context is None and result_to_save is window.fusion_result:
                render_context = getattr(window, "last_render_context", None)
            strip_exif = bool(getattr(window, "strip_exif_on_export", False))
            source_exif = b"" if strip_exif else (getattr(render_context, "source_exif", b"") if render_context is not None else getattr(record, "source_exif", b"") if record is not None else b"")
            profile = getattr(render_context, "icc_profile", b"") or getattr(record, "icc_profile", b"")
            float32_tiff = selected_filter == tiff32_filter
            wm_exif_meta = watermark.context_exif_meta(window, target="output", record=record) if wm_cfg else None
            progress = PixelProgress()

            def write_result():
                image, icc = _resolve_lazy("resolve_frame")(result_to_save), profile
                _resolve_lazy("_export_guards").admit_export_pipeline(image, has_scalebar=not baked, has_labels=not baked, has_linear_meta=metadata is not None)
                if metadata is not None:
                    from utils.image_utils import srgb_icc_profile
                    from utils.linear_dng import develop_linear
                    image, icc = develop_linear(image, metadata, should_cancel=lambda: progress.cancelled), srgb_icc_profile()
                elif not baked:
                    image, icc = finish(image, icc, lambda: progress.cancelled)
                ext = os.path.splitext(file_path)[1].lower()
                if image.ndim == 3 and image.shape[2] == 4 and ext != ".png":
                    raise ValueError(trans.t("transparent_desktop_unsupported").format(path=file_path))
                if not baked:
                    image = _resolve_lazy("scalebar").burn(labels.prepare_bgr_image("output", image, 0, output_id=record.output_id if record else None), cfg, strict=True)
                if wm_cfg:
                    image = watermark.burn(image, wm_cfg, exif_meta=wm_exif_meta, value=1, should_cancel=lambda: progress.cancelled)
                with log_operation("export_image_write", path=file_path, extension=ext, shape=image.shape, dtype=str(image.dtype)) as op:
                    written = imwrite_auto(file_path, image, get_imwrite_params(ext), exif=source_exif, icc_profile=icc, strip_exif=strip_exif, should_cancel=lambda: progress.cancelled, float32_output=float32_tiff and ext in (".tif", ".tiff"))
                    if not written:
                        op.fail()
                    return written

            self._safe_export_path(file_path, record.source_paths if record is not None else ())
            started = monotonic()
            if run_pixel_worker(window, trans.t("action_save"), write_result, progress=progress, cancellable=True):
                _record_telemetry("export_image", "success", frames=[result_to_save])
                if not _window_unavailable(window):
                    from ui.output_share import notify_saved_path
                    notify_saved_path(window, file_path, elapsed_ms=_elapsed_ms(started))
            elif progress.cancelled:
                raise RegistrationCancelled()
            else:
                _record_telemetry("export_image", "failed", error_code="io_error")
                if not _window_unavailable(window):
                    show_message_box(window, trans.t("msg_save_failed_title"), trans.t("msg_save_failed_text"), trans.t("msg_save_failed_info_write"), QMessageBox.Icon.Critical)
        except Exception as exc:
            if (progress is not None and progress.cancelled) or isinstance(exc, RegistrationCancelled):
                _record_telemetry("export_image", "cancelled", frames=[result_to_save])
                if not _window_unavailable(window):
                    window.statusBar().showMessage(trans.t("compare_cancelled"), 8000)
                return
            _record_telemetry("export_image", "failed", error_code=exc)
            import cv2
            from utils.logging_setup import get_logger
            get_logger(__name__).exception("Image export metadata error: %s" if isinstance(exc, ImageWriteError) else "Image export failed: %s", file_path)
            if _window_unavailable(window):
                return
            detail = image_write_error_text(exc) if isinstance(exc, ImageWriteError) else trans.t("msg_save_failed_info_opencv").format(error=str(exc)) if isinstance(exc, cv2.error) else trans.t("msg_save_failed_info_unexpected").format(error=image_write_error_text(exc))
            show_message_box(window, trans.t("msg_save_failed_title"), trans.t("msg_save_failed_text"), detail, QMessageBox.Icon.Critical)

    def _export_psd_result(self, result_to_save, record, default_filename: str, file_path: str) -> None:
        from controllers.output_manager import OutputRecord
        export_record = (
            record.snapshot_for_export() if record is not None
            else OutputRecord.create(result_to_save, default_filename, context=getattr(self.window, "last_render_context", None))
        )
        self.export_layered_psd(export_record, record, file_path)

    def _export_dng_result(self, result_to_save, record, default_filename: str, metadata, wm_cfg, file_path: str, labels) -> None:
        window = self.window
        if metadata is None or (record is not None and (record.annotations_baked or record.watermark_baked)):
            show_warning_box(window, trans.t("linear_dng_filter"), trans.t("linear_dng_requires_raw"))
            return
        from controllers.output_manager import OutputRecord
        if record is not None:
            export_record = record.snapshot_for_export()
            if export_record.linear_dng_metadata is None:
                export_record.linear_dng_metadata = metadata
        else:
            export_record = OutputRecord.create(result_to_save, default_filename)
            export_record.linear_dng_metadata = metadata
            export_record.source_paths = tuple(getattr(window, "image_source_paths", ()) or ())
        if wm_cfg and not export_record.watermark_initialized:
            export_record.watermark_config = dict(wm_cfg)
            export_record.watermark_initialized = True
        window.output_manager.start_linear_dng_export(
            export_record, record, file_path, labels,
            px_size_um=(None if record is not None else _resolve_lazy("scalebar").effective_px_um(window)),
        )

    def save_aligned_frames_as(self, frames, filenames, label: str = "", *, destination=None,
                               extension=None, record=None, labels_snapshot=None, progress=None,
                               show_status=True, outcomes=None):
        """Export in-memory aligned pixels once, into one chosen stack folder."""
        return self._save_frames_as(
            tuple(frames), tuple(filenames), "registered", label,
            destination=destination, extension=extension, record=record,
            labels_snapshot=labels_snapshot, progress=progress, show_status=show_status, outcomes=outcomes,
        )

    def save_aligned_stack_as(self, source_dir: str, label: str = "", *, destination=None,
                              extension=None, record=None, progress=None, show_status=True, outcomes=None):
        return self._save_aligned_dir(
            source_dir, label, destination=destination, extension=extension,
            record=record, progress=progress, show_status=show_status, outcomes=outcomes,
        )

    def _save_aligned_dir(self, source_dir: str, label: str = "", *, destination=None,
                          extension=None, record=None, progress=None, show_status=True, outcomes=None):
        """Already exported stacks retain their pixels without reburning annotations."""
        from utils.sorting import natural_sort_key
        names = sorted(
            (n for n in os.listdir(source_dir)
             if os.path.isfile(os.path.join(source_dir, n))
             and os.path.splitext(n)[1].lower() in ALLOWED_EXPORT_EXTENSION_MAP),
            key=natural_sort_key,
        )
        return self._save_frames_as(
            (os.path.join(source_dir, n) for n in names), names,
            "registered", os.path.basename(source_dir), baked=True,
            destination=destination, extension=extension, record=record,
            progress=progress, show_status=show_status, outcomes=outcomes,
        )

    def _save_frames_as(self, frames, filenames, target, label="", *, baked=False, destination=None,
                        extension=None, record=None, labels_snapshot=None, progress=None,
                        show_status=True, outcomes=None):
        window = self.window
        frames, filenames = tuple(frames), tuple(filenames)
        checked_indices = _stack_checked_indices(window, frames, target) if target == "input" else None
        if checked_indices == ():
            show_warning_box(window, trans.t("action_save_folder"), trans.t("video_export_no_frames"))
            return None
        source_indices = range(len(frames)) if checked_indices is None else checked_indices
        total = len(source_indices)
        annotate = not baked and not getattr(record, "annotations_baked", False)
        labels = (labels_snapshot or window.label_manager.snapshot()) if annotate else None
        if labels is not None and getattr(record, "kind", None) == "aligned":
            identities = tuple(getattr(record, "aligned_frame_ids", ()) or ())
            if (len(identities) != len(frames) and
                    any(item.enabled and item.target == "registered" and item.config.frame_ids is not None for item in labels.labels)):
                message = f"Missing frame identities for aligned record: {label or getattr(record, 'label', '')}"
                if destination is None:
                    show_message_box(window, trans.t("msg_save_failed_title"), message, message, QMessageBox.Icon.Warning)
                    return None
                raise ValueError(message)
            labels = labels.snapshot(frame_ids_override={"registered": identities})
        cfg = _resolve_lazy("scalebar").export_cfg(window, target="source" if target == "input" else target, record=record) if annotate else None
        from utils import watermark
        wm_cfg = None if getattr(record, "watermark_baked", False) else watermark.export_cfg(
            window, target="source" if target == "input" else target, record=record
        )
        base = destination
        if base is None:
            base = FileDialog.getExistingDirectory(
                window, trans.t("output_save_aligned_title"),
                getattr(window, "current_folder_path", "") or "", FileDialog.Option.ShowDirsOnly,
            )
            if not base:
                return None
            extension, accepted = QInputDialog.getItem(
                window, trans.t("action_save"),
                trans.t("batch_format_label") + "\n" + trans.t("export_depth_hint"),
                ["PNG", "TIFF", "JPG", "BMP"], 0, False,
            )
            if not accepted:
                return None
        extension = (extension or ("" if baked else "png")).lstrip(".").lower()
        strip_exif = bool(getattr(window, "strip_exif_on_export", False))
        target_suffix = ".tif" if extension == "tiff" else f".{extension}"
        if baked and not extension and wm_cfg:
            first_suffix = os.path.splitext(frames[0])[1].lower() if frames else ""
            extension = first_suffix.lstrip(".") if first_suffix in ALLOWED_EXPORT_EXTENSION_MAP else "png"
        folder_name = label or os.path.basename(getattr(window, "current_folder_path", "") or "Stack")
        if not folder_name.endswith("_aligned") and target == "registered":
            folder_name += "_aligned"
        if target == "input":
            folder_name += "_processed"
        started = monotonic() if show_status else None
        directory = create_stack_directory(base, self.filename_from_label(folder_name))
        failures, published = [], ([] if show_status or outcomes is not None else None)
        stored_frame_exif, stored_frame_icc, stored_source_exif = _stack_frame_metadata(window, record, target, len(frames))
        metadata = getattr(record, "linear_dng_metadata", None) if record is not None else getattr(window, "linear_dng_metadata", None)
        wm_target = "source" if target == "input" else target
        wm_metas = (
            {i: watermark.context_exif_meta(window, target=wm_target, record=record, frame_index=i) for i in source_indices}
            if wm_cfg and watermark.has_exif_macros(wm_cfg["text"]) else {}
        )
        from ui.frame_pixels import PixelProgress, invoke_pixel_worker
        cancellable = total > 1
        if progress is None and cancellable:
            progress = PixelProgress()
        should_cancel = (lambda: progress.cancelled) if progress is not None else None

        def write_frames():
            from utils.export_paths import publish_unique
            saved = 0
            for done, index in enumerate(source_indices, start=1):
                frame = frames[index]
                if progress is not None and progress.cancelled:
                    break
                path = os.path.join(directory, frame_export_name(filenames[index] if index < len(filenames) else "", index, extension))
                try:
                    copy_original = False
                    if baked and not wm_cfg:
                        raw_ext = os.path.splitext(frame)[1].lower()
                        src_ext = ".tif" if EXPORT_EXTENSION_ALIASES.get(raw_ext, raw_ext) == ".tiff" else EXPORT_EXTENSION_ALIASES.get(raw_ext, raw_ext)
                        copy_original = not strip_exif and (not extension or src_ext == target_suffix)
                    if copy_original:
                        path = publish_unique(
                            path, lambda staging: shutil.copy2(frame, staging),
                            should_cancel=should_cancel, preserve_writer_permissions=True,
                        )
                    else:
                        write_ext = extension or os.path.splitext(path)[1].lstrip(".").lower() or "png"
                        image = _read_image_any(frame) if baked else _resolve_lazy("resolve_frame")(frame, should_cancel=should_cancel)
                        if image is None:
                            raise OSError(f"Cannot read {frame}")
                        if metadata is not None and not baked:
                            from utils.linear_dng import develop_linear
                            image = develop_linear(image, metadata, should_cancel=should_cancel)
                        frame_profile = stored_frame_icc[index] if index < len(stored_frame_icc) else b""
                        if metadata is None and not baked:
                            image, frame_profile = finish(image, frame_profile, should_cancel)
                        if image.ndim == 3 and image.shape[2] == 4 and write_ext != "png":
                            raise ValueError(trans.t("transparent_desktop_unsupported").format(path=path))
                        if labels is not None:
                            image = _resolve_lazy("scalebar").burn(labels.prepare_bgr_image(target, image, index), cfg, strict=True)
                        if wm_cfg:
                            image = watermark.burn(
                                image, wm_cfg, exif_meta=wm_metas.get(index), value=index + 1, should_cancel=should_cancel,
                            )
                        frame_exif = b""
                        if metadata is not None and not baked:
                            from utils.image_utils import srgb_icc_profile
                            frame_profile = srgb_icc_profile()
                        if not strip_exif:
                            if baked:
                                from core.image_loader import _read_exif_bytes, _read_icc_profile
                                frame_exif, frame_profile = _read_exif_bytes(frame), _read_icc_profile(frame)
                            elif index < len(stored_frame_exif):
                                frame_exif = stored_frame_exif[index]
                            elif index == 0:
                                frame_exif = stored_source_exif
                        elif baked:
                            from core.image_loader import _read_icc_profile
                            frame_profile = _read_icc_profile(frame)
                        path = publish_unique(
                            path, lambda staging: imwrite_auto(
                                staging, image, get_imwrite_params("." + write_ext),
                                exif=frame_exif, icc_profile=frame_profile, strip_exif=strip_exif,
                            ),
                            should_cancel=should_cancel,
                        )
                    saved += 1
                    if published is not None:
                        published.append(path)
                except Exception as exc:
                    if progress is not None and progress.cancelled:
                        break
                    failures.append((path, image_write_error_text(exc)))
                if progress is not None:
                    progress.update(done, total)
            return saved

        saved = invoke_pixel_worker(run_pixel_worker, window, trans.t("action_save"), write_frames, progress=progress, cancellable=cancellable)
        cancelled = progress is not None and progress.cancelled and saved < total
        if cancelled and not saved:
            try:
                os.rmdir(directory)
            except OSError:
                pass
        if _window_unavailable(window):
            return None
        from ui.output_share import report_export_cancelled, report_export_saved
        if outcomes is not None:
            outcomes[0].extend(published)
            outcomes[1].extend(failures)
        elapsed_ms = _elapsed_ms(started)
        if cancelled:
            _record_telemetry("export", "cancelled", frames=frames)
            if show_status:
                report_export_cancelled(window, published, directory, elapsed_ms)
            return None
        if failures:
            _record_telemetry("export", "failed", frames=frames, error_code=failures[0][1])
            if outcomes is None:
                title = trans.t("msg_save_failed_title")
                text = trans.t("msg_stack_saved_info").format(saved=saved, total=total, folder=directory)
                detail = "\n".join(f"{path}: {error}" for path, error in failures)
                if published:
                    report_export_saved(
                        window, published, reveal_path=directory, elapsed_ms=elapsed_ms,
                        title=title, text=text, detail=detail, icon=QMessageBox.Icon.Warning,
                    )
                else:
                    show_message_box(window, title, text, detail, QMessageBox.Icon.Warning)
        else:
            _record_telemetry("export", "success", frames=frames)
            if show_status and published:
                report_export_saved(window, published, reveal_path=directory, elapsed_ms=elapsed_ms, text=trans.t("msg_success"), timeout=9000)
        return directory if saved == total and saved else None

    def _registered_record(self):
        return _match_registered_record(self.window, self._current_output_record())

    def _resolve_stack_target(self, target_type: str, *, no_raw_text_key: str = "msg_no_input_images_text",
                              no_raw_title_key: str = "msg_no_input_images_title"):
        window = self.window
        if str(target_type).strip().lower() == "registered":
            if not window.registration_results:
                show_warning_box(window, trans.t("msg_no_registered_images_title"), trans.t("msg_no_registered_images_text"))
                return None
            images, label_target, record = tuple(window.registration_results), "registered", self._registered_record()
        else:
            if not window.raw_images:
                show_warning_box(window, trans.t(no_raw_title_key), trans.t(no_raw_text_key))
                return None
            images, label_target, record = tuple(window.raw_images), "input", None
        checked_indices = _stack_checked_indices(window, images, label_target, record)
        metadata = getattr(record, "linear_dng_metadata", None) if record is not None else getattr(window, "linear_dng_metadata", None)
        images = _finished_stack_frames(window, record, label_target, images, metadata)
        return images, label_target, record, checked_indices, metadata

    def _prompt_guarded_dest(self, title: str, default_name: str, filters: str, worker_attr: str,
                             allowed_exts: tuple[str, ...], default_ext: str, record=None):
        window = self.window
        from utils.settings_store import image_save_default, remember_image_save
        file_path, _ = FileDialog.getSaveFileName(window, title, image_save_default(default_name), filters)
        if not file_path or getattr(self, worker_attr, None) is not None or _window_unavailable(window):
            return None
        if os.path.splitext(file_path)[1].lower() not in allowed_exts:
            file_path = os.path.splitext(file_path)[0] + default_ext
        try:
            self._safe_export_path(file_path, record.source_paths if record is not None else ())
        except ValueError as exc:
            show_error_box(window, trans.t("msg_save_failed_title"), trans.t("msg_save_failed_text"), str(exc))
            return None
        remember_image_save(file_path)
        return file_path

    def save_result_stack(self) -> None:
        window = self.window
        if not window.registration_results:
            show_warning_box(window, trans.t("msg_no_stack_title"), trans.t("msg_no_stack_text"))
            return
        self.save_aligned_frames_as(
            window.registration_results, getattr(window, "registration_filenames", window.image_filenames),
            record=self._registered_record(),
        )

    def save_as_gif(self, target_type: str = "registered") -> None:
        window = self.window
        if self.gif_worker is not None or (resolved := self._resolve_stack_target(target_type)) is None:
            return
        images_to_save, label_target, record, checked_indices, metadata = resolved
        if checked_indices == ():
            show_warning_box(window, trans.t("action_save_gif"), trans.t("video_export_no_frames"))
            return
        if checked_indices is not None:
            images_to_save = tuple(images_to_save[i] for i in checked_indices)
        labels, scale_cfg, wm_cfg, wm_context = _stack_export_annotations(window, label_target, record, checked_indices)

        gif_dialog = _resolve_lazy("DurationDialog")(window)
        if not gif_dialog.exec():
            return
        file_path = self._prompt_guarded_dest(
            trans.t("action_save") + " GIF · 8-bit", self.generate_default_filename() + ".gif",
            "GIF Files (*.gif);;All Files (*)", "gif_worker", (".gif",), ".gif", record,
        )
        if not file_path:
            return
        duration_ms, resolution = gif_dialog.get_duration(), gif_dialog.get_resolution()
        gif_dialog.save_preferences()

        self._start_pixel_progress("gif_progress_dialog", "msg_gif_processing_title", "msg_gif_saving_text", self._cancel_gif)
        self.gif_worker = _resolve_lazy("GifSaverWorker")(
            images_to_save, file_path, duration_ms / 1000.0, labels, label_target,
            scale_cfg=scale_cfg, watermark_cfg=wm_cfg, linear_dng_metadata=metadata,
            watermark_context=wm_context, resolution=resolution,
        )
        self.gif_worker.finished_signal.connect(lambda success, msg: self.on_gif_saved(success, msg, duration_ms))
        self.gif_worker.finished.connect(self._gif_thread_finished)
        self._gif_export_started_at = monotonic()
        self.gif_worker.start()

    def _cancel_gif(self):
        self._cancel_export("gif_worker", "gif_progress_dialog", pixel=True)

    def _gif_thread_finished(self):
        self._finish_worker("gif_worker")

    def on_gif_saved(self, success: bool, message: str, duration_ms: int) -> None:
        self._close_progress("gif_progress_dialog", pixel=True)
        started = getattr(self, "_gif_export_started_at", None)
        self._gif_export_started_at = None
        self._complete_async_export(
            feature="export_gif", success=success, message=message, started_at=started,
            use_saved_box=True, saved_text_key="msg_gif_saved_text",
            saved_info=trans.t("msg_gif_saved_info").format(message=message, duration=duration_ms),
            error_title_key="msg_error", error_text_key="msg_gif_save_failed_text",
            error_detail=trans.t("msg_gif_save_failed_info").format(message=message),
        )

    def save_as_video(self, target_type: str = "registered") -> None:
        """Export the registered or input image stack as a video file."""
        window = self.window
        if self.video_worker is not None or (resolved := self._resolve_stack_target(target_type)) is None:
            return
        images_to_save, label_target, record, checked_indices, metadata = resolved
        frame_names = tuple(
            getattr(window, "image_filenames", ()) if label_target == "input"
            else (getattr(window, "registration_filenames", ()) or getattr(record, "aligned_names", ()))
        )
        labels, scale_cfg, wm_cfg, wm_context = _stack_export_annotations(window, label_target, record)

        from core.stack_video_export import VIDEO_FORMAT_ORDER, VIDEO_FORMAT_SPECS, infer_source_dimensions
        video_dialog = _resolve_lazy("StackVideoExportDialog")(
            window, target_type=label_target, frame_count=len(images_to_save),
            source_size=infer_source_dimensions(images_to_save),
            checked_frame_count=None if checked_indices is None else len(checked_indices),
            checked_source_size=infer_source_dimensions((images_to_save[checked_indices[0]],)) if checked_indices else None,
        )
        if not video_dialog.exec():
            return
        options = video_dialog.options()
        if options.skip_unchecked and checked_indices == ():
            show_warning_box(window, trans.t("action_save_video"), trans.t("video_export_no_frames"))
            return
        lock_container = options.codec != "auto" or options.custom_crf is not None or options.bitrate_kbps is not None
        spec = options.format_spec
        default_filename = (
            self.generate_default_filename() if label_target == "registered"
            else self._input_stack_filename(images_to_save, checked_indices if options.skip_unchecked else None, stride=options.stride)
        ) + spec.extension
        ordered_specs = [spec] + ([] if lock_container else [VIDEO_FORMAT_SPECS[fmt] for fmt in VIDEO_FORMAT_ORDER if fmt != spec.id])
        filters = ";;".join(s.file_filter for s in ordered_specs) + ";;All Files (*)"

        from utils.settings_store import image_save_default, remember_image_save
        file_path, selected_filter = FileDialog.getSaveFileName(
            window, trans.t("action_save_video"), image_save_default(default_filename), filters,
        )
        if not file_path or self.video_worker is not None or _window_unavailable(window):
            return

        root, ext = os.path.splitext(file_path)
        if ext:
            ext_container = ext.lower().lstrip(".")
            if ext_container not in VIDEO_FORMAT_SPECS:
                supported = " / ".join(fmt_id.upper() for fmt_id in VIDEO_FORMAT_ORDER)
                show_error_box(
                    window, trans.t("msg_save_failed_title"), trans.t("msg_save_failed_text"),
                    f'{trans.t("msg_save_failed_info_write")} {ext} · {supported}',
                )
                return
            if lock_container and ext_container != spec.id:
                show_error_box(
                    window, trans.t("msg_save_failed_title"), trans.t("msg_save_failed_text"),
                    trans.t("video_export_extension_mismatch").format(extension=spec.extension),
                )
                return
            options = replace(options, container=ext_container).normalized()
        else:
            chosen_spec = next((c for c in ordered_specs if selected_filter and c.file_filter == selected_filter), spec)
            options = replace(options, container=chosen_spec.id).normalized()
            file_path = root + chosen_spec.extension
            if os.path.exists(file_path):
                confirm = QMessageBox(window)
                confirm.setWindowTitle(trans.t("action_save_video"))
                confirm.setIcon(QMessageBox.Icon.Question)
                confirm.setText(trans.t("video_export_overwrite_confirm").format(name=os.path.basename(file_path)))
                confirm.setInformativeText(file_path)
                confirm.setStandardButtons(QMessageBox.StandardButton.Yes | QMessageBox.StandardButton.No)
                confirm.setDefaultButton(QMessageBox.StandardButton.No)
                style_message_box(confirm)
                if confirm.exec() != QMessageBox.StandardButton.Yes:
                    return

        remember_image_save(file_path)
        try:
            self._safe_export_path(file_path, record.source_paths if record is not None else ())
        except ValueError as exc:
            show_error_box(window, trans.t("msg_save_failed_title"), trans.t("msg_save_failed_text"), str(exc))
            return

        self._start_pixel_progress("video_progress_dialog", "msg_video_processing_title", "msg_video_saving_text", self._cancel_video)
        self.video_worker = _resolve_lazy("VideoSaverWorker")(
            images_to_save, file_path, options, labels, label_target,
            scale_cfg=scale_cfg, watermark_cfg=wm_cfg, watermark_context=wm_context,
            linear_dng_metadata=metadata, checked_indices=checked_indices,
            frame_names=frame_names if options.filename_timestamp else None,
        )
        self.video_worker.progress_signal.connect(self._on_video_progress)
        self.video_worker.finished_signal.connect(self.on_video_saved)
        self.video_worker.finished.connect(self._video_thread_finished)
        self._video_export_started_at = monotonic()
        self.video_worker.start()

    def _on_video_progress(self, done: int, total: int) -> None:
        dialog = self.video_progress_dialog
        if is_qobject_alive(dialog) and not (self.video_worker is not None and getattr(self.video_worker, "is_cancelled", False)):
            dialog.set_progress(done, total)

    def _cancel_video(self) -> None:
        self._cancel_export("video_worker", "video_progress_dialog", pixel=True)

    def _video_thread_finished(self) -> None:
        self._finish_worker("video_worker")

    def on_video_saved(self, success: bool, message: str, result: Any = None) -> None:
        self._close_progress("video_progress_dialog", pixel=True)
        frames = getattr(result, "frame_count", 0) if result is not None else 0
        fps_val = getattr(result, "fps", 0.0) if result is not None else 0.0
        duration_val = getattr(result, "duration_sec", 0.0) if result is not None else 0.0
        self._complete_async_export(
            feature="export_video", success=success, message=message,
            started_at=getattr(self, "_video_export_started_at", None), layer_count=frames,
            use_saved_box=True, saved_text_key="msg_video_saved_text",
            saved_info=trans.t("msg_video_saved_info").format(
                path=message, frames=frames, fps=f"{float(fps_val):.1f}", duration=f"{float(duration_val):.1f}",
            ),
            error_title_key="msg_error", error_text_key="msg_video_save_failed_text",
            error_detail=trans.t("msg_video_save_failed_info").format(message=message),
        )

    def save_stack_as_multipage_tiff(self, target_type: str = "registered") -> None:
        """Save checked stack frames as one multi-page TIFF (16-bit preserved)."""
        window = self.window
        resolved = self._resolve_stack_target(
            target_type, no_raw_title_key="msg_no_images_title", no_raw_text_key="msg_no_images_save_stack_text",
        )
        if resolved is None:
            return
        images, label_target, record, checked_indices, metadata = resolved
        source_count = len(images)
        if checked_indices == ():
            show_warning_box(window, trans.t("action_save_multipage_tiff"), trans.t("video_export_no_frames"))
            return
        default_name = (self.generate_default_filename() if label_target == "registered"
                        else self._input_stack_filename(images, checked_indices)) + ".tif"
        if checked_indices is not None:
            images = tuple(images[i] for i in checked_indices)
        labels, cfg, wm_cfg, wm_context = _stack_export_annotations(window, label_target, record, checked_indices)

        from utils.settings_store import image_save_default, remember_image_save
        file_path, _ = FileDialog.getSaveFileName(
            window, trans.t("action_save_multipage_tiff"), image_save_default(default_name), "Multi-page TIFF (*.tif *.tiff)",
        )
        if not file_path:
            return
        if os.path.splitext(file_path)[1].lower() not in (".tif", ".tiff"):
            file_path = os.path.splitext(file_path)[0] + ".tif"
        remember_image_save(file_path)

        from ui.frame_pixels import PixelProgress, invoke_pixel_worker
        progress = PixelProgress() if len(images) > 1 else None
        try:
            self._safe_export_path(file_path, record.source_paths if record is not None else ())
            from utils.image_utils import srgb_icc_profile
            frame_exif, frame_icc, source_exif = _stack_frame_metadata(window, record, label_target, source_count)
            profile = (
                srgb_icc_profile() if metadata is not None else
                getattr(record, "icc_profile", b"") or getattr(getattr(record, "context", None), "icc_profile", b"") or b""
            )
            page_metadata = tuple(
                ((frame_exif[idx] or b"") if idx < len(frame_exif) else source_exif if idx == 0 else b"",
                 finished_profile(profile if metadata is not None or idx >= len(frame_icc) else frame_icc[idx] or b""))
                for idx in (range(source_count) if checked_indices is None else checked_indices)
            )
            strip_exif = bool(getattr(window, "strip_exif_on_export", False))
            started = monotonic()
            saved = invoke_pixel_worker(
                run_pixel_worker, window, trans.t("action_save_multipage_tiff"),
                lambda: _write_lazy_multipage_tiff(
                    file_path, images, labels, label_target, cfg, metadata,
                    watermark_cfg=wm_cfg, progress=progress, page_metadata=page_metadata,
                    watermark_context=wm_context, strip_exif=strip_exif,
                    should_cancel=(lambda: progress.cancelled) if progress is not None else None,
                ),
                progress=progress, cancellable=len(images) > 1,
            )
            if _window_unavailable(window):
                return
            if saved:
                _record_telemetry("export_layered_tiff", "success", frames=images)
                _show_saved_box_with_open_folder(
                    window, trans.t("msg_success"), trans.t("msg_multipage_saved_text"),
                    trans.t("msg_multipage_saved_info").format(count=len(images), path=file_path),
                    file_path, elapsed_ms=_elapsed_ms(started),
                )
            else:
                _record_telemetry("export_layered_tiff", "failed", frames=images, error_code="io_error")
                show_error_box(window, trans.t("msg_save_failed_title"), trans.t("msg_save_failed_text"), trans.t("msg_save_failed_info_write"))
        except Exception as exc:
            if progress is not None and progress.cancelled:
                _record_telemetry("export_layered_tiff", "cancelled", frames=images)
                window.statusBar().showMessage(trans.t("compare_cancelled"), 8000)
                return
            _record_telemetry("export_layered_tiff", "failed", frames=images, error_code=exc)
            if not _window_unavailable(window):
                show_error_box(window, trans.t("msg_error"), trans.t("msg_save_failed_text"), image_write_error_text(exc))

    def save_processed_input_stack(self) -> None:
        window = self.window
        if not window.raw_images:
            show_warning_box(window, trans.t("msg_no_images_title"), trans.t("msg_no_images_save_stack_text"))
            return
        self._save_frames_as(window.raw_images, window.image_filenames, "input")

    def export_html_animation(self) -> None:
        """Export a self-contained single-file HTML5 interactive focus-stack viewer."""
        window = self.window
        if self.html_anim_worker is not None:
            return
        reg_frames = tuple(getattr(window, "registration_results", ()) or ())
        raw_frames = tuple(getattr(window, "raw_images", ()) or ())
        if not reg_frames and not raw_frames:
            show_warning_box(window, trans.t("action_export_html_animation"), trans.t("html_anim_no_frames"))
            return

        selected_out = self.selected_output()
        fused_img = selected_out[0] if selected_out is not None else getattr(window, "fusion_result", None)
        default_title = os.path.basename(getattr(window, "current_folder_path", "") or "").strip() or "OpenFocus Interactive Focus Stack"
        record = self._registered_record() if reg_frames else None
        metadata = getattr(window, "linear_dng_metadata", None)
        names = getattr(window, "image_filenames", ())
        sources, checked_by_source = {}, {}
        if reg_frames:
            reg_names = tuple(getattr(window, "registration_filenames", names) or ())
            reg_checked = _stack_checked_indices(window, reg_frames, "registered", record)
            if reg_checked != ():
                checked_by_source["registered"] = reg_checked
                reg_frames = _finished_stack_frames(window, record, "registered", reg_frames, getattr(record, "linear_dng_metadata", None) if record is not None else metadata)
                r_frames = tuple(reg_frames[i] for i in reg_checked) if reg_checked is not None else reg_frames
                r_names = tuple(reg_names[i] if i < len(reg_names) else "" for i in reg_checked) if reg_checked is not None else reg_names
                sources["registered"] = (r_frames, r_names, getattr(record, "linear_dng_metadata", None) if record is not None else metadata)
        if raw_frames:
            raw_checked = _stack_checked_indices(window, raw_frames, "input")
            if raw_checked != ():
                checked_by_source["input"] = raw_checked
                raw_frames = _finished_stack_frames(window, None, "input", raw_frames, metadata)
                i_frames = tuple(raw_frames[i] for i in raw_checked) if raw_checked is not None else raw_frames
                i_names = tuple(names[i] if i < len(names) else "" for i in raw_checked) if raw_checked is not None else tuple(names or ())
                sources["input"] = (i_frames, i_names, metadata)
        if not sources:
            show_warning_box(window, trans.t("action_export_html_animation"), trans.t("video_export_no_frames"))
            return

        dlg = _resolve_lazy("HtmlAnimationDialog")(window, sources=sources, fused_image=fused_img, default_title=default_title)
        try:
            if not dlg.exec() or _window_unavailable(window):
                return
            options, source_choice = dlg.options(), dlg.selected_source()
        finally:
            if is_qobject_alive(dlg):
                dlg.deleteLater()

        frames, names, metadata = sources[source_choice]
        if source_choice != "registered":
            record = None

        file_path = self._prompt_guarded_dest(
            trans.t("action_export_html_animation"), self.generate_default_filename() + "_interactive.html",
            "Interactive HTML (*.html);;All Files (*)", "html_anim_worker", (".html", ".htm"), ".html", record,
        )
        if not file_path:
            return

        self._start_pixel_progress("html_anim_progress_dialog", "action_export_html_animation", "html_anim_exporting", self._cancel_html_animation)
        from core.html_animation_export import build_fused_html_annotations
        labels_mgr, sc_cfg, wm_cfg, wm_ctx = _stack_export_annotations(window, source_choice, record, checked_by_source.get(source_choice))
        ann = {"label_manager": labels_mgr, "target_type": source_choice, "scale_cfg": sc_cfg, "watermark_cfg": wm_cfg, "watermark_context": wm_ctx}
        om = getattr(window, "output_manager", None)
        fused_rec = om.record_for_image(fused_img) if (fused_img is not None and om is not None) else None
        fused_meta = getattr(fused_rec, "linear_dng_metadata", None) if fused_rec is not None else (
            (getattr(getattr(window, "render_manager", None), "_render_context", None) or {}).get("linear_dng_metadata")
            if fused_img is not None and fused_img is getattr(window, "fusion_result", None)
            else getattr(fused_img, "linear_metadata", None)
        )
        fused_ann = build_fused_html_annotations(window, fused_img) if options.include_fused_frame and fused_img is not None else None
        if fused_img is not None and fused_meta is None and not getattr(fused_rec, "annotations_baked", False):
            fused_ctx = getattr(getattr(window, "render_manager", None), "_render_context", None) or {}
            fused_img = finish_frame(fused_img, pixel_look(fused_img, getattr(fused_rec, "icc_profile", b"") if fused_rec is not None else fused_ctx.get("icc_profile", b"")))
        self.html_anim_worker = HtmlAnimationWorker(
            file_path, frames, names, fused_img if options.include_fused_frame else None, options,
            linear_dng_metadata=metadata, annotations=ann, fused_annotations=fused_ann,
            fused_linear_dng_metadata=fused_meta,
        )
        self.html_anim_worker.progress.connect(lambda d, t: (dlg := self.html_anim_progress_dialog) is not None and is_qobject_alive(dlg) and dlg.set_progress(d, t))
        self.html_anim_worker.completed.connect(self._on_html_animation_saved)
        self.html_anim_worker.finished.connect(self._html_animation_thread_finished)
        self._html_export_started_at = monotonic()
        self.html_anim_worker.start()

    def _cancel_html_animation(self):
        self._cancel_export("html_anim_worker", "html_anim_progress_dialog", pixel=True)

    def _html_animation_thread_finished(self):
        self._finish_worker("html_anim_worker")

    def _on_html_animation_saved(self, success: bool, message: str, count: int) -> None:
        self._close_progress("html_anim_progress_dialog", pixel=True)
        self._complete_async_export(
            feature="export_html_anim", success=success, message=message,
            started_at=getattr(self, "_html_export_started_at", None), layer_count=count,
            use_saved_box=True, saved_text_key="html_anim_saved_text",
            saved_info=trans.t("html_anim_saved_info").format(count=count, path=message),
        )


def _show_saved_box_with_open_folder(window, title: str, text: str, info: str, path: str, *, elapsed_ms=None) -> None:
    from ui.output_share import report_export_saved
    report_export_saved(window, (path,), title=title, text=text, detail=info, elapsed_ms=elapsed_ms)


def _stack_export_annotations(window, target, record, checked_indices=None):
    from utils import watermark

    annotation_target = "source" if target == "input" else target
    baked = bool(record and record.annotations_baked)
    scale = None if baked else _resolve_lazy("scalebar").export_cfg(window, target=annotation_target, record=record)
    wm_cfg = watermark.export_cfg(window, target=annotation_target, record=record)
    dynamic_watermark = wm_cfg and watermark.has_exif_macros(wm_cfg["text"])
    label_manager = getattr(window, "label_manager", None)
    snapshot = label_manager.snapshot() if label_manager is not None and (not baked or dynamic_watermark) else None
    labels = None if baked else snapshot
    if labels is not None and getattr(record, "kind", None) == "aligned" and callable(getattr(labels, "snapshot", None)) and (identities := tuple(getattr(record, "aligned_frame_ids", ()) or ())):
        labels = labels.snapshot(frame_ids_override={"registered": identities})
    if labels is not None and checked_indices is not None:
        labels = _SelectedFrameLabels(labels, checked_indices)

    def watermark_context(index):
        source_index = index if checked_indices is None else checked_indices[index]
        return (snapshot._exif_meta_for(target, source_index) if snapshot is not None else None), source_index + 1

    return labels, scale, wm_cfg, watermark_context if dynamic_watermark else None


def _write_lazy_multipage_tiff(path, frames, labels, target, cfg, metadata=None, profile=b"",
                               watermark_cfg=None, progress=None, should_cancel=None, *, page_metadata=None,
                               strip_exif=False, watermark_context=None,
                               compression: int = _TIFF_COMPRESSION_NONE):
    """Resolve one source at a time; the unified TIFF writer converts bands."""
    import cv2
    from core.image_loader import _has_transparency

    page_specs = None
    if isinstance(frames, (list, tuple)):
        known = []
        for frame in frames:
            shape, dtype = getattr(frame, "shape", None), getattr(frame, "dtype", None)
            if shape is None or dtype is None:
                break
            known.append((tuple(shape[:2]) + (4,) if labels is not None else tuple(shape), dtype))
        else:
            page_specs = known

    total = len(frames) if isinstance(frames, (list, tuple)) else 0

    def pages():
        for index, frame in enumerate(frames):
            image = _resolve_lazy("resolve_frame")(frame, should_cancel=should_cancel)
            if metadata is not None:
                from utils.linear_dng import develop_linear
                image = develop_linear(image, metadata, should_cancel=should_cancel)
            if _has_transparency(image):
                raise ValueError(trans.t("transparent_desktop_unsupported").format(path=path))
            if labels is not None:
                image = _resolve_lazy("scalebar").burn(labels.prepare_bgr_image(target, image, index), cfg, strict=True)
            if watermark_cfg:
                from utils import watermark
                exif, value = watermark_context(index) if watermark_context else (None, None)
                try:
                    image = watermark.burn(image, watermark_cfg, exif_meta=exif, value=value, should_cancel=should_cancel)
                except watermark.WatermarkCancelled as exc:
                    from core.registration import RegistrationCancelled
                    raise RegistrationCancelled() from exc
            yield image
            if progress is not None and total > 0:
                progress.update(index + 1, total)
            del image

    return imwrite_auto(
        path, pages=pages(), params=[cv2.IMWRITE_TIFF_COMPRESSION, compression],
        exif=b"", icc_profile=profile, page_specs=page_specs,
        page_metadata=page_metadata, strip_exif=strip_exif, should_cancel=should_cancel,
    )
