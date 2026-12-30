"""Shared lightweight hooks and UI helpers for OpenFocus main-window mixins.

Resolves monkeypatchable module attributes from ``main`` when loaded so tests
that patch ``main.show_warning_box`` (or similar module hooks) continue to
intercept calls made from extracted UI mixin modules without introducing
circular imports.
"""
import sys

from PyQt6 import QtWidgets as _qt_widgets
from PyQt6.QtCore import QObject, QSignalBlocker
from PyQt6.QtWidgets import QMessageBox, QWidget

from locales import trans
from ui.ui_utils import (
    ask_confirmation as _default_ask_confirmation,
    show_error_box as _default_show_error_box,
    show_message_box as _default_show_message_box,
    show_warning_box as _default_show_warning_box,
    style_message_box as _default_style_message_box,
)
from utils.logging_setup import get_logger
from utils.settings_store import (
    save_window_layout as _default_save_window_layout,
    save_window_settings as _default_save_window_settings,
)

_ORIG_QMESSAGEBOX = QMessageBox
_FALLBACK_ORPHAN_THREADS: list = []


_FALLBACK_LAZY_IMPORTS = {
    "cv2": ("cv2", None),
    "ImageStackLoader": ("core", "ImageStackLoader"),
    "is_ai_fusion_available": ("core", "is_ai_fusion_available"),
    "RenderManager": ("controllers.render_manager", "RenderManager"),
    "BatchManager": ("controllers.batch_manager", "BatchManager"),
    "UpdateManager": ("controllers.update_manager", "UpdateManager"),
    "ExportManager": ("controllers.export_manager", "ExportManager"),
    "LabelManager": ("controllers.label_manager", "LabelManager"),
    "OutputManager": ("controllers.output_manager", "OutputManager"),
    "SourceManager": ("controllers.source_manager", "SourceManager"),
    "TransformManager": ("controllers.transform_manager", "TransformManager"),
    "STATE_DOWNLOADING": ("controllers.update_manager", "STATE_DOWNLOADING"),
    "STATE_FAILED": ("controllers.update_manager", "STATE_FAILED"),
    "STATE_READY": ("controllers.update_manager", "STATE_READY"),
    "STATE_STAGING": ("controllers.update_manager", "STATE_STAGING"),
    "STATE_CANCELLING": ("controllers.update_manager", "STATE_CANCELLING"),
    "STATE_CANCELLED": ("controllers.update_manager", "STATE_CANCELLED"),
}


def _main_attr(name: str, default):
    for mod_name in ("main", "__main__"):
        mod = sys.modules.get(mod_name)
        if mod is not None and name in mod.__dict__:
            if mod_name == "main" or "_LAZY_IMPORTS" in mod.__dict__ or "OpenFocus" in mod.__dict__:
                return mod.__dict__[name]
    return default


def show_warning_box(*args, **kwargs):
    return _main_attr("show_warning_box", _default_show_warning_box)(*args, **kwargs)


def show_message_box(*args, **kwargs):
    return _main_attr("show_message_box", _default_show_message_box)(*args, **kwargs)


def show_error_box(*args, **kwargs):
    return _main_attr("show_error_box", _default_show_error_box)(*args, **kwargs)


def style_message_box(*args, **kwargs):
    return _main_attr("style_message_box", _default_style_message_box)(*args, **kwargs)


def ask_confirmation(*args, **kwargs):
    return _main_attr("ask_confirmation", _default_ask_confirmation)(*args, **kwargs)


def save_window_layout(*args, **kwargs):
    return _main_attr("save_window_layout", _default_save_window_layout)(*args, **kwargs)


def save_window_settings(*args, **kwargs):
    return _main_attr("save_window_settings", _default_save_window_settings)(*args, **kwargs)


def configure_storage_directory(*args, **kwargs):
    fn = _main_attr("configure_storage_directory", None)
    if fn is not None:
        return fn(*args, **kwargs)
    from core.frame_storage import configure_storage_directory as _default_cfg
    return _default_cfg(*args, **kwargs)


def cv2_to_pixmap(*args, **kwargs):
    fn = _main_attr("cv2_to_pixmap", None)
    if fn is not None:
        return fn(*args, **kwargs)
    from ui.qt_image_utils import cv2_to_pixmap as _default_cv2_to_pixmap
    return _default_cv2_to_pixmap(*args, **kwargs)


def record_feature_event(*args, **kwargs):
    fn = _main_attr("record_feature_event", None)
    if fn is not None:
        return fn(*args, **kwargs)
    from utils.feature_telemetry import record_feature_event as _default_record
    return _default_record(*args, **kwargs)


def get_roi_alignment_worker():
    getter = _main_attr("_get_roi_alignment_worker", None)
    if getter is not None:
        return getter()
    from ui.workers import ROIAlignmentWorker
    return ROIAlignmentWorker


def orphan_threads() -> list:
    return _main_attr("_ORPHAN_THREADS", _FALLBACK_ORPHAN_THREADS)


def resolve_lazy(name: str):
    resolver = _main_attr("_resolve_lazy", None)
    if resolver is not None:
        return resolver(name)
    module_name, attr = _FALLBACK_LAZY_IMPORTS[name]
    mod = __import__(module_name, fromlist=[attr] if attr else [])
    return mod if attr is None else getattr(mod, attr)


def peek_lazy_attr(window, attr: str, private_attr: str):
    if isinstance(getattr(type(window), attr, None), property):
        return window.__dict__.get(private_attr)
    if private_attr in getattr(window, "__dict__", ()):
        return window.__dict__.get(private_attr)
    return getattr(window, attr, None)


def update_manager_for(window):
    getter = _main_attr("update_manager_for", None)
    if getter is not None:
        return getter(window)
    from controllers.update_manager import UpdateManager
    if (manager := getattr(window, "update_manager", None)) is None:
        manager = UpdateManager(window)
        window.update_manager = manager
    return manager


def log_suppressed(context: str) -> None:
    get_logger(__name__).debug("%s suppressed", context, exc_info=True)


def set_checked_quiet(widget, checked: bool) -> None:
    if widget is not None:
        if isinstance(widget, QObject):
            with QSignalBlocker(widget):
                widget.setChecked(bool(checked))
        else:
            widget.setChecked(bool(checked))


def raise_and_focus(widget) -> None:
    widget.show()
    widget.raise_()
    widget.activateWindow()


def reject_if_rgba(host, images) -> bool:
    if any(image.ndim == 3 and image.shape[2] == 4 for image in images):
        show_warning_box(host, trans.t("msg_warning"), trans.t("transparent_desktop_unsupported").format(path=""))
        return True
    return False


def wire_region_worker(worker, accept, failed, finished) -> None:
    worker.ready.connect(accept)
    worker.failed.connect(failed)
    worker.finished.connect(finished)


def ask_choice_box(
    parent, title: str, text: str, buttons: tuple[tuple[str, QMessageBox.ButtonRole], ...],
    *, icon=QMessageBox.Icon.Question, default_idx: int | None = None,
    escape_idx: int | None = None, detailed_text: str = "",
):
    """Display a styled QMessageBox and return the clicked button and button list."""
    main_qmb = _main_attr("QMessageBox", _ORIG_QMESSAGEBOX)
    msg_cls = main_qmb if main_qmb is not _ORIG_QMESSAGEBOX else _qt_widgets.QMessageBox
    box = msg_cls(parent if isinstance(parent, QWidget) else None)
    box.setIcon(icon)
    box.setWindowTitle(title)
    box.setText(text)
    if detailed_text:
        box.setDetailedText(detailed_text)
    created = [box.addButton(label, role) for label, role in buttons]
    if default_idx is not None and -len(created) <= default_idx < len(created):
        box.setDefaultButton(created[default_idx])
    if escape_idx is not None and -len(created) <= escape_idx < len(created):
        box.setEscapeButton(created[escape_idx])
    style_message_box(box)
    box.exec()
    clicked = box.clickedButton()
    if hasattr(box, "deleteLater"):
        box.deleteLater()
    return clicked, created


def open_modal_dialog(parent, module_path: str, class_name: str, *args, **kwargs):
    cls = getattr(__import__(module_path, fromlist=[class_name]), class_name)
    dialog = cls(parent, *args, **kwargs)
    dialog.finished.connect(dialog.deleteLater)
    dialog.exec()


def push_undo_entry(host, entry: dict, *, mark_dirty: bool = True) -> None:
    if mark_dirty and hasattr(host, "_mark_project_dirty"):
        if entry.get("parameters_only"):
            host._mark_project_dirty(settings_only=True)
        else:
            host._mark_project_dirty()
    host._undo_stack.append(entry)
    if len(host._undo_stack) > getattr(host, "UNDO_LIMIT", 20):
        host._undo_stack.pop(0)
    host._redo_stack.clear()
    if callable(refresh := getattr(host, "_refresh_undo_actions", None)):
        refresh()
