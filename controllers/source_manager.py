from constants import RESOURCE_PREFERENCE_DEFAULT
from bisect import bisect_left, bisect_right
from dataclasses import dataclass
from functools import partial
from itertools import groupby
import math
import os
from typing import Any

from PyQt6.QtCore import QEvent, QItemSelection, QItemSelectionModel, QObject, QPoint, QThread, QTimer, Qt
from PyQt6.QtGui import QAction, QDragEnterEvent, QDropEvent, QFont, QIcon, QKeySequence
from PyQt6.QtWidgets import (
    QAbstractSpinBox, QApplication, QDialog, QLabel, QLineEdit, QListWidgetItem,
    QMenu, QMessageBox, QPlainTextEdit, QProgressBar, QPushButton, QTextEdit,
)

from core.algorithms import get_fusion, get_fusion_or_none
from core.raw_look import current_profiles
from locales import trans
from ui._main_hooks import peek_lazy_attr
from ui.ui_utils import show_message_box, show_warning_box
from ui.file_dialogs import FileDialog
from utils.logging_setup import get_logger

_logger = get_logger(__name__)


OPEN_FRAMES_FILTER_KEY = "ui/open_frames_filter"
OPEN_VIDEO_FILTER_KEY = "ui/open_video_filter"

_OPEN_FRAMES_TYPE_FILTERS = (
    ("JPEG", (".jpg", ".jpeg", ".jpe", ".jfif")),
    ("TIFF", (".tif", ".tiff", ".tf2", ".tf8", ".btf")),
    ("PNG", (".png",)),
    ("HEIF", (".heic", ".heif")),
    ("WebP", (".webp",)),
    ("BMP", (".bmp",)),
)


def _name_filter(name: str, suffixes) -> str:
    return f"{name} ({' '.join(f'*{ext}' for ext in suffixes)})"


def open_frames_filters(label: str, formats) -> list:
    """Name filters for the frame picker."""
    from core.image_loader import RAW_FORMATS

    formats = {ext.lower() for ext in formats}
    filters = [_name_filter(label, sorted(formats))]
    for name, suffixes in _OPEN_FRAMES_TYPE_FILTERS:
        if matched := sorted(formats & set(suffixes)):
            filters.append(_name_filter(name, matched))
    if raw := sorted(formats & set(RAW_FORMATS)):
        filters.append(_name_filter("All RAW", raw))
        filters.extend(_name_filter(ext[1:].upper(), (ext,)) for ext in raw)
    filters.append("All Files (*)")
    return filters


_LAZY_IMPORTS = {
    'StackLoadWorker': ('ui.workers', 'StackLoadWorker'),
    'DownsampleDialog': ('dialogs', 'DownsampleDialog'),
    'block_signals': ('ui.frame_pixels', 'block_signals'), 'window_unavailable': ('ui.frame_pixels', 'window_unavailable'),
    'MESSAGE_BOX_STYLE': ('ui.styles', 'MESSAGE_BOX_STYLE'),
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


class _StackFolderPicker(FileDialog):
    """Show the image count for the directory the user is about to accept."""

    def show_folder_summary(self, scan):
        self._scan, self.import_paths = scan, None
        self._summary = QLabel(self)
        self._summary.setObjectName("mutedLabel")
        self._summary.setWordWrap(True)
        layout = self.layout()
        layout.addWidget(self._summary, layout.rowCount(), 0, 1, layout.columnCount())
        self._preview = QTimer(self)
        self._preview.setSingleShot(True)
        self._preview.setInterval(75)
        self._preview.timeout.connect(self._update_summary)
        self.currentChanged.connect(self._schedule_summary)
        self.directoryEntered.connect(self._schedule_summary)
        if (filename := self.findChild(QLineEdit, "fileNameEdit")) is not None:
            filename.textEdited.connect(self._schedule_summary)
        self._preview.start(0)

    def setDirectory(self, directory):
        super().setDirectory(directory)
        if hasattr(self, "_preview"):
            self._schedule_summary()

    def _schedule_summary(self, _path=None):
        self._summary.clear()
        self._preview.start()

    def _update_summary(self):
        selected = self.selectedFiles()
        paths, has_subfolder = self._scan(selected[0]) if selected else (None, False)
        nested_only = paths == [] and has_subfolder
        text = "" if paths is None else trans.t("single_stack_folder_count").format(count=len(paths))
        if nested_only:
            text += "\n" + trans.t("single_stack_folder_nested")
        self._summary.setText(text)
        return paths, nested_only

    def accept(self):
        self._preview.stop()
        self.import_paths, nested_only = self._update_summary()
        if not nested_only:
            super().accept()


class StackReviewWorker(QThread):
    """Analyze a snapshot without touching widgets from the worker thread."""

    def __init__(self, frames):
        super().__init__()
        self.frames = tuple(frames)
        self.results, self.error, self._cancelled = None, None, False

    def cancel(self):
        self._cancelled = True

    def run(self):
        try:
            from core.stack_review import analyze_frames
            self.results = analyze_frames(self.frames, cancel=lambda: self._cancelled)
        except InterruptedError:
            self._cancelled = True
        except Exception as exc:
            self.error = str(exc)


@dataclass
class LoadOptions:
    scale_factor: float
    filenames: list[str]
    base_images: list[Any]
    working_images: list[Any]
    reset_scale_factor: float | None = None
    source_exifs: list[bytes] | None = None
    source_icc_profiles: list[bytes] | None = None
    excluded_frames: set[int] | None = None
    initial_index: int = 0


def _is_output_list_drag(event) -> bool:
    """True for a drag started from OpenFocus's own output list."""
    source = getattr(event, "source", None)
    if not callable(source):
        return False
    from widgets.output_list import OutputListWidget
    return isinstance(source(), OutputListWidget)


def _call_if(obj, attr: str, *args, **kwargs):
    fn = getattr(obj, attr, None)
    return fn(*args, **kwargs) if callable(fn) else None


def _show_status(window, text: str, timeout: int = 5000) -> None:
    if (bar := _call_if(window, "statusBar")) is not None:
        bar.showMessage(text, timeout)


def _pad_seq(values, count: int, fill=b"") -> list:
    seq = list(values or ())
    return (seq + [fill] * count)[:count]


def _confirm_dialog(
    window, title: str, text: str, informative: str = "", *,
    no_button=QMessageBox.StandardButton.Cancel, yes_text: str | None = None,
    no_text: str | None = None, default_cancel: bool = False, apply_style: bool = False,
) -> bool:
    from ui.ui_utils import style_message_box

    box = QMessageBox(window)
    box.setIcon(QMessageBox.Icon.Warning)
    box.setWindowTitle(title)
    box.setText(text)
    if informative:
        box.setInformativeText(informative)
    box.setStandardButtons(QMessageBox.StandardButton.Yes | no_button)
    if yes_text and (yes_btn := box.button(QMessageBox.StandardButton.Yes)):
        yes_btn.setText(yes_text)
    if no_text and (no_btn := box.button(no_button)):
        no_btn.setText(no_text)
    if default_cancel:
        box.setDefaultButton(no_button)
    style_message_box(box)
    if apply_style:
        box.setStyleSheet(_resolve_lazy("MESSAGE_BOX_STYLE"))
    return box.exec() == QMessageBox.StandardButton.Yes


def _stack_identity_matches(window, revision: int, raw, frames: tuple) -> bool:
    current = getattr(window, "raw_images", None)
    return (
        getattr(window, "source_revision", 0) == revision
        and current is raw and len(current) == len(frames)
        and all(a is b for a, b in zip(current, frames))
    )


def _reset_stack_metadata(window, *, excluded=None, reset_scale_bar: bool = False, reset_wipe: bool = False) -> None:
    window.excluded_frames = set() if excluded is None else excluded
    window.fusion_masks, window.exposure_reference_index, window.source_transforms, window.unrecoverable_source_changes = {}, None, [], []
    if hasattr(window, "_fusion_parameters_by_method"):
        window._fusion_parameters_by_method = {}
        _call_if(window, "refresh_algorithm_parameters")
    if reset_scale_bar and getattr(window, "scale_bar_enabled", False):
        window.scale_bar_enabled = False
    from utils import watermark
    watermark.reset_for_new_stack(window)
    if reset_wipe:
        if getattr(window, "wipe_active", False) and hasattr(window, "btn_wipe"):
            window.btn_wipe.setChecked(False)
        if hasattr(window, "_wipe_source_cache"):
            window._wipe_source_cache = None
    _call_if(window, "invalidate_annotation_caches")
    window.label_manager.reset_labels()


_MISSING = object()


def _snapshot_window_load_state(window) -> dict[str, Any]:
    from utils import watermark
    watermark.stack_lineage(window)
    fields = (
        "current_folder_path", "source_px_um", "linear_dng_metadata",
        "base_images", "raw_images", "image_filenames", "image_source_paths",
        "image_source_exifs", "image_icc_profiles", "current_scale_factor", "base_scale_factor",
        "excluded_frames", "_fusion_parameters_by_method", "source_transforms", "unrecoverable_source_changes", "exposure_reference_index",
        *(attr for attr, _ in watermark.ATTRS.values()),
        *(attr for attr, _ in watermark.SCOPE_ATTRS.values()),
        *watermark.TARGET_CONFIG_ATTRS.values(), watermark.STACK_LINEAGE_ATTR,
    )
    return {name: getattr(window, name, _MISSING) for name in fields}


def _restore_window_load_state(window, previous_state: dict[str, Any]) -> None:
    for name, value in previous_state.items():
        if value is not _MISSING:
            setattr(window, name, value)
        elif hasattr(window, name):
            delattr(window, name)


def _abort_queued_render(render, *, compare: bool = False) -> None:
    render._render_after_load = None
    render.last_state = "cancelled"
    render._hide_progress_bar()
    render.refresh_action_labels()
    if compare:
        render._abort_compare_run()


class SourceManager(QObject):
    """Handles source list interactions and bookkeeping for the main window."""

    def __init__(self, window: Any):
        super().__init__()
        self.window = window
        self._preview_rows = self._review_worker = self._review_action = self._review_status_key = None
        self._retiring_review_workers, self._review_frames, self._review_results = set(), (), []
        self._review_notice_timer = QTimer(self)
        self._review_notice_timer.setSingleShot(True)
        self._review_notice_timer.setInterval(5000)
        self._review_notice_timer.timeout.connect(self._expire_review_notice)
        self._render_prewarm_timer = QTimer(self)
        self._render_prewarm_timer.setSingleShot(True)
        self._render_prewarm_timer.setInterval(400)
        self._render_prewarm_timer.timeout.connect(self._start_render_prewarm)
        self._render_prewarm_stack = self._stack_baseline = self._source_hover = None
        window.linear_dng_metadata = None
        self._review_error = ""

    def _clear_history(self):
        for name in ("_undo_stack", "_redo_stack"):
            if (history := getattr(self.window, name, None)) is not None:
                history.clear()
        _call_if(self.window, "_refresh_undo_actions")

    def _reset_busy(self):
        window = self.window
        render, batch = getattr(window, "render_manager", None), getattr(window, "batch_manager", None)
        return (
            getattr(self, "_load_worker", None) is not None or getattr(render, "worker", None) is not None
            or bool(getattr(render, "_compare_mode", False)) or bool(getattr(render, "_substack_mode", False))
            or getattr(window, "roi_alignment_worker", None) is not None
            or getattr(batch, "_worker", None) is not None or getattr(batch, "_thread", None) is not None
        )

    def _render_blocks_load(self):
        render = peek_lazy_attr(self.window, "render_manager", "_render_manager_instance")
        return (
            getattr(render, "worker", None) is not None
            or getattr(render, "_pending_storage", None) is not None
            or bool(getattr(render, "_substack_mode", False))
            or (getattr(render, "_compare_mode", False) and getattr(render, "_render_after_load", None) is None)
        )

    def reset_current_stack(self):
        window, baseline = self.window, self._stack_baseline
        if not baseline or not getattr(window, "raw_images", None):
            show_warning_box(window, trans.t("reset_stack_title"), trans.t("reset_stack_empty"))
            return
        if self._reset_busy():
            show_warning_box(window, trans.t("reset_stack_title"), trans.t("reset_stack_busy"))
            return
        if not _confirm_dialog(
            window, trans.t("reset_stack_title"), trans.t("reset_stack_warning"),
            yes_text=trans.t("btn_continue"), no_text=trans.t("btn_cancel_generic"), default_cancel=True,
        ):
            return
        if self._reset_busy() or self._stack_baseline is not baseline:
            show_warning_box(window, trans.t("reset_stack_title"), trans.t("reset_stack_busy"))
            return
        self._load_generation = getattr(self, "_load_generation", 0) + 1
        self._cancel_render_prewarm()
        self._clear_review()
        window.raw_images = list(baseline["images"])
        window.base_images = list(baseline["images"])
        window.image_filenames = list(baseline["filenames"])
        window.image_source_paths = list(baseline["paths"])
        window.image_source_exifs = list(baseline.get("exifs", ()))
        window.image_icc_profiles = current_profiles(window.raw_images, baseline["profiles"])
        window.current_folder_path = baseline["folder"]
        window.current_scale_factor = window.base_scale_factor = baseline["scale"]
        window.source_px_um = baseline["source_px_um"]
        window.linear_dng_metadata = baseline.get("linear_dng_metadata")
        _reset_stack_metadata(window, reset_scale_bar=True, reset_wipe=True)
        window.transform_manager.invalidate_processing_results(clear_output_view=True)
        self._clear_history()
        window.transform_manager.reload_image_stack(initial_index=0)
        _call_if(window, "_mark_project_dirty")
        _call_if(window, "persist_settings")
        from utils import recovery
        recovery.write_snapshot(window)
        window._show_status_message(trans.t("reset_stack_done"), 5000)

    def _review_matches_stack(self, frames):
        current = self.window.raw_images
        return len(frames) == len(current) and all(before is after for before, after in zip(frames, current))

    def toggle_stack_review(self):
        if self._review_worker is not None:
            self._review_worker.cancel()
            self._review_status_key = "stack_review_cancelling"
            self.refresh_review_text()
            return
        frames = tuple(self.window.raw_images)
        if len(frames) < 2:
            return
        self._review_frames, self._review_results, self._review_error = frames, [], ""
        self._review_status_key = "stack_review_working"
        worker = StackReviewWorker(frames)
        self._review_worker = worker
        worker.finished.connect(lambda: self._finish_stack_review(worker))
        self.decorate_source_items()
        worker.start()

    def _finish_stack_review(self, worker=None):
        worker = worker if worker is not None else self._review_worker
        if worker is None:
            return
        if worker is not self._review_worker:
            self._retiring_review_workers.discard(worker)
            worker.deleteLater()
            return
        self._review_worker = None
        if _resolve_lazy("window_unavailable")(self.window):
            self._review_frames, self._review_results, self._review_status_key = (), [], None
            worker.deleteLater()
            return
        if not self._review_matches_stack(worker.frames):
            self._review_status_key = "stack_review_stale"
        elif worker._cancelled:
            self._review_status_key = "stack_review_cancelled"
            self._review_notice_timer.start()
        elif worker.error is not None:
            self._review_error, self._review_status_key = worker.error, "stack_review_error"
        else:
            self._review_frames, self._review_results = worker.frames, worker.results or []
            self._review_status_key = "stack_review_found" if self._review_results else "stack_review_none"
        if self._review_status_key not in ("stack_review_found", "stack_review_none"):
            self._review_frames, self._review_results = (), []
        worker.deleteLater()
        self.decorate_source_items()

    def _expire_review_notice(self):
        if not _resolve_lazy("window_unavailable")(self.window) and self._review_status_key == "stack_review_cancelled":
            self._review_status_key = None
            self.refresh_review_text()

    def _visible_review_results(self):
        excluded = getattr(self.window, "excluded_frames", set())
        return [e for e in self._review_results if e["index"] not in excluded and e["reference_index"] not in excluded]

    def bind_source_actions(self, view):
        def add_action(keys, callback):
            action = QAction(view)
            action.setShortcut(QKeySequence(keys))
            action.setShortcutContext(Qt.ShortcutContext.WidgetShortcut)
            action.setAutoRepeat(False)
            action.setShortcutVisibleInContextMenu(True)
            action.triggered.connect(callback)
            view.addAction(action)
            return action

        def invert_selection():
            model = view.model()
            view.selectionModel().select(
                QItemSelection(model.index(0, 0), model.index(view.count() - 1, 0)),
                QItemSelectionModel.SelectionFlag.Toggle,
            )

        self._review_action = add_action("Ctrl+Shift+F", self.toggle_stack_review)
        self._include_all_action = add_action("Ctrl+Shift+I", lambda: self._set_frame_participation(set(range(len(self.window.raw_images))), included=True))
        self._exclude_all_action = add_action("Ctrl+Shift+X", lambda: self._set_frame_participation(set(range(len(self.window.raw_images))), included=False))
        self._invert_selection_action = add_action("Ctrl+I", invert_selection)
        self._delete_selection_action = add_action("Delete", self.delete_selected_source_images)
        self._refresh_source_actions()

    def _refresh_source_actions(self):
        busy = self._review_worker is not None
        total, excluded = len(self.window.raw_images), len(self.window.excluded_frames)
        self._review_action.setText(trans.t("stack_review_cancel" if busy else "stack_review_action"))
        self._review_action.setToolTip(trans.t("stack_review_hint"))
        self._review_action.setEnabled(busy or total >= 2)
        for action, key, enabled in (
            (self._include_all_action, "source_include_all", excluded > 0),
            (self._exclude_all_action, "source_exclude_all", excluded < total),
            (self._invert_selection_action, "source_invert_selection", total > 0),
            (self._delete_selection_action, "source_remove_selected", total > 0),
        ):
            action.setText(trans.t(key))
            action.setEnabled(enabled)
        actions = (
            self._invert_selection_action, self._delete_selection_action,
            self._include_all_action, self._exclude_all_action, self._review_action,
        )
        hint = "\n".join(line for line in [
            trans.t("source_list_interaction_hint"),
            *(f"{a.shortcut().toString(QKeySequence.SequenceFormat.NativeText)}  {a.text()}" for a in actions),
        ] if line)
        self.window.source_images_label.setToolTip(hint)
        self.window.file_list.setToolTip(hint)
        self.window.file_list.setAccessibleDescription(hint)

    def refresh_review_text(self):
        if self._review_action is not None:
            self._refresh_source_actions()
        status_key, visible = self._review_status_key, self._visible_review_results()
        if status_key in ("stack_review_found", "stack_review_none"):
            status_key = "stack_review_found" if visible else "stack_review_none"
        if (set_status := getattr(self.window, "_set_review_status", None)) is not None:
            set_status((trans.t(status_key) if status_key else "").format(count=len(visible), error=self._review_error))

    def _invalidate_stale_review(self):
        if self._review_frames and not self._review_matches_stack(self._review_frames):
            if self._review_worker is not None:
                self._review_worker.cancel()
            self._review_frames, self._review_results, self._review_status_key = (), [], "stack_review_stale"

    def _cancel_render_prewarm(self) -> None:
        self._render_prewarm_timer.stop()
        self._render_prewarm_stack = None

    def _clear_review(self):
        self._review_notice_timer.stop()
        if (worker := self._review_worker) is not None:
            worker.cancel()
            self.__dict__.setdefault("_retiring_review_workers", set()).add(worker)
            self._review_worker = None
        self._review_frames, self._review_results, self._review_status_key, self._review_error = (), [], None, ""
        if not _resolve_lazy("window_unavailable")(self.window):
            self.refresh_review_text()

    def update_source_images_count(self) -> None:
        self._refresh_source_count()

    def _source_count_text(self, total: int = None) -> str:
        """Header text: plain count, or '11 of 13 participating'."""
        window = self.window
        total = len(getattr(window, "raw_images", None) or []) if total is None else total
        try:
            included = len(window.included_indices())
        except Exception:
            included = total
        if included == total:
            return trans.t("label_source_images").format(total)
        return trans.t("label_source_images_included").format(included=included, total=total)

    def _refresh_source_count(self) -> None:
        if (label := getattr(self.window, "source_images_label", None)) is not None:
            label.setText(self._source_count_text())

    def _is_non_interactive_modal_env(self) -> bool:
        """Return True when blocking confirmation modals cannot be answered by a user."""
        if os.environ.get("QT_QPA_PLATFORM", "").strip().lower() == "offscreen":
            return True
        app = QApplication.instance()
        return app is not None and app.platformName().strip().lower() == "offscreen"

    def _confirm_size_mismatch(self, text: str, informative_text: str) -> bool:
        self._last_size_mismatch_error = None
        if getattr(self, "_non_interactive_confirm", False) or self._is_non_interactive_modal_env():
            self._last_size_mismatch_error = text
            return False
        return _confirm_dialog(
            self.window, trans.t("msg_size_mismatch_title"), text, informative_text,
            no_button=QMessageBox.StandardButton.No,
            yes_text=trans.t("btn_continue"), no_text=trans.t("btn_cancel_generic"), apply_style=True,
        )

    def _confirm_mixed_sizes(self, images) -> bool:
        """Ask whether to continue when a dropped set contains mixed dimensions."""
        if len({(img.shape[0], img.shape[1]) for img in images}) <= 1:
            return True
        return self._confirm_size_mismatch(trans.t("msg_size_mismatch_stack_text"), trans.t("msg_size_mismatch_open_info"))

    def _show_linear_profile_notice(self, metadata) -> None:
        if getattr(metadata, "profile_tags", None):
            show_message_box(
                self.window, trans.t("linear_raw_caption"), trans.t("linear_raw_profile_hint"), "", QMessageBox.Icon.Information,
            )

    def _append_source_paths(self):
        return getattr(self.window, "image_source_paths", ()) or tuple(
            getattr(frame, "path", "") for frame in getattr(self.window, "raw_images", ()) or ()
        )

    @staticmethod
    def _new_append_paths(paths, existing):
        from utils.path_identity import file_identity, path_key
        identity = lambda path: file_identity(path) or path_key(path)
        spellings = set(existing)
        seen = {identity(path) for path in spellings if path}
        unique = []
        for path in paths:
            if path in spellings:
                continue
            spellings.add(path)
            if (key := identity(path)) not in seen:
                seen.add(key)
                unique.append(path)
        return unique, len(paths) - len(unique)

    def _show_load_issues_notice(self, worker=None, loaded_count: int = 0,
                                 skipped_drop_items: int = 0, duplicate_sources: int = 0) -> None:
        loader = getattr(self.window, "image_loader", None) if worker is not None and not getattr(worker, "video", None) else None
        failed = int(getattr(loader, "failed_count", 0) or 0)
        skipped = int(getattr(loader, "skipped_derived_count", 0) or 0)
        if not ((focus_sorted := getattr(worker, "focus_sorted", False)) or skipped_drop_items or duplicate_sources or failed or skipped):
            return
        notices = [trans.t("msg_load_frames_focus_sorted")] if focus_sorted else []
        if skipped_drop_items:
            notices.append(trans.t("msg_drop_skipped_items").format(count=skipped_drop_items))
        if duplicate_sources:
            notices.append(trans.t("msg_append_duplicate_sources").format(count=duplicate_sources))
        if failed > 0 and skipped > 0:
            notices.append(trans.t("msg_load_frames_partial").format(loaded=loaded_count, failed=failed, skipped=skipped))
        elif failed > 0:
            notices.append(trans.t("msg_load_frames_failed").format(loaded=loaded_count, failed=failed))
        elif skipped > 0:
            notices.append(trans.t("msg_load_frames_skipped_derived").format(loaded=loaded_count, skipped=skipped))
        _show_status(self.window, " · ".join(notices), 9000)

    def _validate_load_inputs(self, folder, video, filepaths, append, linear_raw,
                              prepare_options, skipped_drop_items, duplicate_sources, on_error, on_finished):
        window = self.window

        def reject(message):
            if on_error is not None:
                on_error(message)
            else:
                show_warning_box(window, trans.t("msg_load_failed"), message)
            if on_finished is not None:
                on_finished(message)

        if append and duplicate_sources is None and (filepaths or video):
            fresh_paths, duplicate_sources = self._new_append_paths(filepaths or [video], self._append_source_paths())
            if not fresh_paths:
                self._show_load_issues_notice(skipped_drop_items=skipped_drop_items, duplicate_sources=duplicate_sources)
                if on_finished is not None:
                    on_finished(None)
                return False, filepaths, linear_raw, duplicate_sources
            if filepaths:
                filepaths = fresh_paths

        current_metadata = getattr(window, "linear_dng_metadata", None)
        if append and getattr(window, "raw_images", None):
            if current_metadata is not None:
                linear_raw = True
            elif linear_raw:
                reject(trans.t("linear_raw_mismatch"))
                return False, filepaths, linear_raw, duplicate_sources
        if linear_raw and folder and append:
            from core.image_loader import ImageStackLoader, drop_companion_jpegs, is_raw_source
            from utils.path_identity import same_path
            excluded = getattr(window, "defect_mask_path", "") if prepare_options is None else ""
            try:
                with os.scandir(folder) as entries:
                    candidates = [
                        (e.name, e.path) for e in entries
                        if e.is_file() and os.path.splitext(e.name)[1].lower() in ImageStackLoader.SUPPORTED_FORMATS
                        and not (excluded and same_path(e.path, excluded))
                    ]
                mixed = any(not is_raw_source(p) for _, p in drop_companion_jpegs(candidates))
            except OSError:
                mixed = False
            if mixed:
                reject(trans.t("linear_raw_invalid"))
                return False, filepaths, linear_raw, duplicate_sources
        if linear_raw and filepaths:
            from core.image_loader import drop_companion_jpeg_paths, is_raw_source
            filepaths = drop_companion_jpeg_paths(list(filepaths))
            if not filepaths or not all(is_raw_source(p) for p in filepaths):
                reject(trans.t("linear_raw_invalid"))
                return False, filepaths, linear_raw, duplicate_sources
        return True, filepaths, linear_raw, duplicate_sources

    def _confirm_load_sizes(self, images, append: bool, non_interactive: bool,
                            check_current, reject_changed, on_error) -> tuple[bool, str | None]:
        prev = getattr(self, "_non_interactive_confirm", False)
        self._non_interactive_confirm, self._last_size_mismatch_error = bool(non_interactive), None
        try:
            for check_ok in (lambda: self._confirm_mixed_sizes(images), lambda: not append or self._confirm_append_dimensions(images)):
                passed = check_ok()
                if not check_current() or reject_changed():
                    return False, None
                if not passed:
                    err = getattr(self, "_last_size_mismatch_error", None) or "CANCELLED"
                    self._last_size_mismatch_error = None
                    if on_error is not None:
                        on_error(err)
                    return False, err
            return True, None
        finally:
            self._non_interactive_confirm = prev

    def _record_load_telemetry(self, *, demo: bool, video, accepted: bool, worker,
                               images, filepaths, result_error, load_started_at) -> None:
        import time as _time
        from utils.feature_telemetry import is_feature_telemetry_enabled, profile_stack_inputs, record_feature_event
        if not is_feature_telemetry_enabled():
            return
        dur_ms = int(round((_time.monotonic() - load_started_at) * 1000)) if load_started_at is not None else None
        is_video_load, feature = bool(video), ("demo_stack" if demo else "import")
        if worker._load_applied if demo else accepted:
            profile = profile_stack_inputs(frames=images, paths=worker.filepaths if demo else filepaths, is_video=is_video_load)
            record_feature_event(feature=feature, outcome="success", source="gui", duration_ms=dur_ms, **profile)
        elif getattr(worker, "is_cancelled", False) or str(result_error or "").startswith("CANCELLED"):
            record_feature_event(
                feature=feature, outcome="cancelled", source="gui",
                input_format="video" if is_video_load else "unknown", duration_ms=dur_ms,
            )
        else:
            record_feature_event(
                feature=feature, outcome="failed", source="gui",
                input_format="video" if is_video_load else "unknown", duration_ms=dur_ms, error_code=result_error,
            )

    def _apply_load_px_um(self, folder, video, filepaths, append: bool, scale: float, working_scale: float, worker) -> None:
        window = self.window
        load_folder = folder or (os.path.dirname(video) if video else os.path.dirname(filepaths[0]) if filepaths else "")
        if not append or not window.raw_images:
            window.current_folder_path = load_folder
        metadata = getattr(window.image_loader, "px_size_um", None) if not video else None
        if not append or not window.raw_images:
            window.source_px_um = metadata / scale if metadata else None
            window.linear_dng_metadata = worker.linear_dng_metadata
        else:
            incoming_px = metadata / working_scale if metadata else None
            if getattr(window, "source_px_um", None) != incoming_px:
                window.source_px_um = None
            if self._stack_baseline and self._stack_baseline["source_px_um"] != (metadata / scale if metadata else None):
                self._stack_baseline = {**self._stack_baseline, "source_px_um": None}

    def _start_load_worker(self, folder=None, video=None, filepaths=None, scale=1.0, append=False,
                           on_success=None, accept_event=None, prepare_options=None, on_error=None,
                           linear_raw=False, on_finished=None, crash_restore=False, non_interactive: bool = False,
                           skipped_drop_items: int = 0, required_frame_paths=(),
                           duplicate_sources: int | None = None, demo: bool = False, focus_order: bool = False) -> None:
        """Run the loader on a background thread and apply results on the UI thread."""
        window = self.window
        if getattr(self, "_load_worker", None) is not None:
            show_warning_box(window, trans.t("msg_warning"), trans.t("msg_load_in_progress"))
            if on_error is not None:
                on_error(trans.t("msg_load_in_progress"))
            return
        if self._render_blocks_load():
            message = trans.t("load_render_busy")
            if on_error is not None:
                on_error(message)
            else:
                window.statusBar().showMessage(message, 5000)
            if on_finished is not None:
                on_finished(message)
            return

        ok_start, filepaths, linear_raw, duplicate_sources = self._validate_load_inputs(
            folder, video, filepaths, append, linear_raw, prepare_options,
            skipped_drop_items, duplicate_sources, on_error, on_finished,
        )
        if not ok_start:
            return

        current_metadata = getattr(window, "linear_dng_metadata", None)
        working_scale = scale
        append_target = None
        if append and getattr(window, "raw_images", None):
            working_scale = float(getattr(window, "current_scale_factor", 1.0) or 1.0)
            scale = self._stack_baseline["scale"] if self._stack_baseline else working_scale
            append_target = (
                getattr(window, "source_revision", 0), window.raw_images, tuple(window.raw_images),
                getattr(window, "current_scale_factor", 1.0), getattr(window, "base_scale_factor", 1.0),
                getattr(window, "base_images", None), self._stack_baseline, current_metadata,
            )

        def append_target_is_current():
            if append_target is None:
                return True
            rev, raw, frames, cur_s, base_s, base, baseline, meta = append_target
            return (
                _stack_identity_matches(window, rev, raw, frames)
                and getattr(window, "current_scale_factor", 1.0) == cur_s
                and getattr(window, "base_scale_factor", 1.0) == base_s
                and getattr(window, "base_images", None) is base
                and self._stack_baseline is baseline
                and getattr(window, "linear_dng_metadata", None) is meta
            )

        result_error = "CANCELLED"
        import time as _time
        from utils.feature_telemetry import is_feature_telemetry_enabled
        load_started_at = _time.monotonic() if not crash_restore and is_feature_telemetry_enabled() else None

        def reject_changed_append():
            nonlocal result_error
            if append_target_is_current():
                return False
            result_error = trans.t("msg_append_target_changed")
            if on_error is not None:
                on_error(result_error)
            else:
                show_warning_box(window, trans.t("msg_load_failed"), result_error)
            return True

        worker_options = {"demo": True} if demo else {"focus_order": True} if focus_order else {}
        if append and folder:
            worker_options["filter_append_paths"] = partial(self._new_append_paths, existing=self._append_source_paths())

        worker = _resolve_lazy("StackLoadWorker")(
            window.image_loader, folder=folder, video=video, filepaths=filepaths, scale=scale,
            thread_count=getattr(window, "thread_count", 0),
            exclude_paths=([window.defect_mask_path] if not demo and prepare_options is None
                           and getattr(window, "defect_mask_path", "") else []),
            resource_preference=getattr(window, "resource_preference", RESOURCE_PREFERENCE_DEFAULT),
            linear_raw=linear_raw,
            expected_metadata=current_metadata if append and window.raw_images else None,
            **worker_options,
        )
        self._load_worker = worker
        worker._load_applied = False
        self._load_accept_event = accept_event
        self._load_source = (folder, video, filepaths)
        self._load_generation = getattr(self, "_load_generation", 0) + 1
        generation = self._load_generation

        def load_is_current():
            return (
                not _resolve_lazy("window_unavailable")(window) and not getattr(worker, "is_cancelled", False)
                and generation == getattr(self, "_load_generation", -1)
            )

        result_handled = thread_finished = False

        def on_thread_finished():
            nonlocal thread_finished
            thread_finished = True
            if result_handled:
                self._finish_load_worker(worker)

        def on_done(ok: bool, message: str, images, filenames) -> None:
            nonlocal folder, result_error, result_handled
            accepted, previous_window_state, previous_baseline = False, None, None
            try:
                if not load_is_current():
                    return
                skipped_duplicates = (duplicate_sources or 0) + getattr(worker, "duplicate_sources", 0)
                if getattr(worker, "duplicates_only", False):
                    if not reject_changed_append():
                        result_error = None
                        self._show_load_issues_notice(duplicate_sources=skipped_duplicates)
                    return
                if not ok:
                    result_error = message or "Load failed"
                    if on_error is not None:
                        on_error(message)
                    elif not message.startswith("CANCELLED") and accept_event is None:
                        show_warning_box(window, trans.t("msg_load_failed"), trans.t("msg_load_stack_failed_text"), message)
                    if not message.startswith("CANCELLED"):
                        self._show_load_issues_notice(skipped_drop_items=skipped_drop_items, duplicate_sources=skipped_duplicates)
                    return
                if reject_changed_append():
                    return
                if required_paths := (worker.filepaths if demo else required_frame_paths):
                    loaded = set(window.image_loader.image_paths)
                    if (missing_path := next((p for p in required_paths if p not in loaded), None)) is not None:
                        result_error = trans.t("msg_demo_download_failed" if demo else "msg_recent_frame_set_unavailable")
                        if on_error is not None:
                            on_error(result_error)
                        else:
                            show_warning_box(window, trans.t("msg_load_failed"), result_error, missing_path)
                        return
                if demo:
                    if (getattr(window, "_close_confirmation_active", False)
                            or not window._confirm_discard_project_changes("msg_discard_unsaved_project_demo")
                            or not load_is_current()):
                        return
                    folder = os.path.dirname(worker.filepaths[0])
                load_options = worker.prepared_options if crash_restore else self._build_load_options(images, filenames, scale)
                if append and window.raw_images and working_scale != scale:
                    from core.image_loader import UnsupportedTransparency, _has_transparency
                    from core.source_frames import transform_frame
                    if any(_has_transparency(img) for img in images):
                        raise UnsupportedTransparency("Transparent images cannot be downsampled during loading")
                    factor = working_scale / scale
                    load_options.working_images = [
                        transform_frame(img, "resize", width=max(1, int(img.shape[1] * factor)), height=max(1, int(img.shape[0] * factor)))
                        for img in images
                    ]
                sizes_ok, size_err = self._confirm_load_sizes(
                    images if crash_restore else load_options.working_images,
                    append, non_interactive, load_is_current, reject_changed_append, on_error,
                )
                if not sizes_ok:
                    if size_err is not None:
                        result_error = size_err
                    return
                if prepare_options is not None and not crash_restore:
                    load_options = prepare_options(load_options)
                if not load_is_current() or reject_changed_append():
                    return
                if crash_restore:
                    self._load_cancel_button.setEnabled(False)

                previous_window_state = _snapshot_window_load_state(window)
                previous_baseline = self._stack_baseline
                self._apply_load_px_um(folder, video, filepaths, append, scale, working_scale, worker)
                if not append:
                    from utils import watermark
                    watermark.reset_for_new_stack(window)
                    _call_if(window, "invalidate_annotation_caches")
                self._apply_load_options(load_options, append=append, profile_map=getattr(worker, "source_icc_profiles", ()))
                if not append:
                    if (history := getattr(window, "output_list", None)) is not None:
                        history.setCurrentRow(-1)
                    for target, attr in ((window, "persist_settings"), (getattr(window, "output_manager", None), "refresh_annotation_export_state")):
                        if callable(fn := getattr(target, attr, None)):
                            try:
                                fn()
                            except Exception:
                                _logger.debug("post-load refresh hook failed: %s", attr, exc_info=True)
                accepted = True
                worker._load_stack = window.raw_images
                worker._load_revision = getattr(window, "source_revision", 0)
                if on_success is not None:
                    on_success()
                if load_is_current() and getattr(window, "fusion_result", None) is None \
                        and not getattr(window, "fusion_results", None):
                    _call_if(window, "_focus_canvas_for_state", result=False)
                    _call_if(getattr(window, "right_panel_components", None),
                             "schedule_fit_configuration", output_changed=True)
                self._remember_last_stack(folder, video, appended=append_target is not None)
                from utils.image_utils import set_source_exif
                set_source_exif(getattr(window.image_loader, "source_exif", b""))
                if not crash_restore:
                    from utils import recovery
                    recovery.write_snapshot(window)
                self._show_linear_profile_notice(getattr(window, "linear_dng_metadata", None))
                if load_is_current():
                    self._show_load_issues_notice(worker, len(images), skipped_drop_items, skipped_duplicates)
                worker._load_applied = load_is_current()
            except Exception as exc:
                result_error = str(exc) or "Load failed"
                if not accepted and previous_window_state is not None:
                    _restore_window_load_state(window, previous_window_state)
                    self._stack_baseline = previous_baseline
                    if callable(persist := getattr(window, "persist_settings", None)):
                        try:
                            persist()
                        except Exception:
                            _logger.debug("settings persist after load error failed", exc_info=True)
                if on_error is not None:
                    on_error(str(exc))
                    return
                show_message_box(
                    window, trans.t("msg_load_error"), trans.t("msg_load_stack_error_text"),
                    f"Error: {str(exc)}", QMessageBox.Icon.Critical,
                )
            finally:
                if ok and not accepted:
                    _call_if(worker, "restore_loader_state", images)
                if accepted and (prev_state := getattr(worker, "_previous_loader_state", None)) is not None:
                    prev_state.clear()
                if on_finished is not None:
                    on_finished(None if worker._load_applied else result_error)
                if not crash_restore and result_error is not None:
                    self._record_load_telemetry(
                        demo=demo, video=video, accepted=accepted, worker=worker, images=images,
                        filepaths=filepaths, result_error=result_error, load_started_at=load_started_at,
                    )
                result_handled = True
                if thread_finished:
                    self._finish_load_worker(worker)

        if crash_restore:
            worker.prepare_result = lambda images, names: prepare_options(
                self._build_load_options(images, names, scale), lambda: worker.is_cancelled
            )
            worker.preparing.connect(self._show_restore_progress)
        worker.progress.connect(self._on_load_progress)
        if demo:
            worker.demo_download_progress.connect(self._on_demo_download_progress)
        worker.finished_load.connect(on_done)
        worker.finished.connect(on_thread_finished)
        self._show_load_status()
        worker.start()

    def _wants_v4_cuda(self):
        combo = getattr(self.window, "combo_fusion", None)
        return bool(getattr(self.window, "use_gpu", False) and combo is not None and (spec := get_fusion_or_none(combo.currentData())) is not None and spec.linear_neural)

    def schedule_v4_prewarm(self) -> None:
        window = self.window
        if not _resolve_lazy("window_unavailable")(window) and self._wants_v4_cuda() and len(window.raw_images) >= 2:
            self._schedule_render_prewarm(window.raw_images, window.source_revision)

    def _schedule_render_prewarm(self, stack, revision):
        if os.environ.get("QT_QPA_PLATFORM") == "offscreen" or os.environ.get("OPENFOCUS_DISABLE_PERSISTENT_RENDER_WORKER"):
            return
        self._render_prewarm_stack = (getattr(self, "_load_generation", 0), id(stack), revision)
        self._render_prewarm_timer.start()

    def _start_render_prewarm(self) -> None:
        window = self.window
        stack, self._render_prewarm_stack = self._render_prewarm_stack, None
        if (_resolve_lazy("window_unavailable")(window) or os.environ.get("QT_QPA_PLATFORM") == "offscreen"
                or os.environ.get("OPENFOCUS_DISABLE_PERSISTENT_RENDER_WORKER")):
            return
        render = peek_lazy_attr(window, "render_manager", "_render_manager_instance")
        if render is None or getattr(render, "_closing", False) or self._reset_busy() or getattr(render, "_pending_storage", None) is not None:
            return
        if stack != (getattr(self, "_load_generation", 0), id(window.raw_images), getattr(window, "source_revision", 0)):
            return
        from core.render_process import prewarm_persistent_worker
        prewarm_persistent_worker(warm_v4_cuda=self._wants_v4_cuda())

    def _finish_load_worker(self, worker) -> None:
        if self._load_worker is worker:
            self._load_worker = None
            for name in ("_load_cancel_button", "_load_status_label", "_load_progress_bar"):
                if (widget := getattr(self, name, None)) is not None:
                    widget.hide()
            self._start_queued_render(worker)
            _call_if(peek_lazy_attr(self.window, "render_manager", "_render_manager_instance"), "_notify_queue_idle", defer=False)
            if getattr(worker, "_load_applied", False):
                self._schedule_render_prewarm(worker._load_stack, worker._load_revision)
        worker.deleteLater()

    def _start_queued_render(self, worker) -> None:
        """Start the render the user asked for while this load was running."""
        render = peek_lazy_attr(self.window, "render_manager", "_render_manager_instance")
        request = getattr(render, "_render_after_load", None) if render is not None else None
        if request is None:
            return
        try:
            ready = (
                request.get("load_worker") is worker
                and request.get("load_generation") == getattr(self, "_load_generation", 0)
                and bool(getattr(worker, "_load_applied", False))
                and not getattr(worker, "is_cancelled", False)
                and getattr(worker, "_load_stack", None) is self.window.raw_images
                and getattr(worker, "_load_revision", None) == getattr(self.window, "source_revision", 0)
                and len(self.window.effective_stack()[0]) >= 2
            )
        except Exception:
            ready = False
        if request.get("compare", False) and not getattr(render, "_compare_mode", False):
            ready = False
        if not ready:
            _abort_queued_render(render, compare=request.get("compare", False))
            self.window.statusBar().showMessage(trans.t("msg_render_queue_cancelled"), 5000)
            return

        source_ref, revision, included = self.window.raw_images, getattr(self.window, "source_revision", 0), list(self.window.effective_stack()[2])

        def start():
            if render._render_after_load is not request:
                return
            render._render_after_load = None
            try:
                if _resolve_lazy("window_unavailable")(self.window):
                    return
                render._hide_progress_bar()
                render.refresh_action_labels()
                current = (
                    getattr(self, "_load_worker", None) is None
                    and request["load_generation"] == getattr(self, "_load_generation", 0)
                    and self.window.raw_images is source_ref
                    and getattr(self.window, "source_revision", 0) == revision
                    and list(self.window.effective_stack()[2]) == included
                )
                compare = request.get("compare", False)
                if compare:
                    current = (
                        current and render._compare_mode
                        and request["compare_token"] is render._compare_token
                        and not render._stack_changed_since(render._compare_context)
                    )
                if not current:
                    _abort_queued_render(render, compare=compare and request["compare_token"] is render._compare_token)
                    self.window.statusBar().showMessage(trans.t("msg_render_queue_cancelled"), 5000)
                    return
                render.start_render(force_algorithm=request.get("force_algorithm"), preview=request["preview"])
            finally:
                _call_if(render, "_notify_queue_idle")

        QTimer.singleShot(0, start)
        render.refresh_action_labels()

    def _show_load_status(self) -> None:
        from ui.progress import show_waiting
        button = getattr(self, "_load_cancel_button", None)
        if button is None:
            self._load_status_label = QLabel()
            self._load_progress_bar = QProgressBar()
            self._load_progress_bar.setMaximumWidth(140)
            self._load_progress_bar.setFormat("%p%")
            button = QPushButton(trans.t("btn_cancel_generic"))
            button.clicked.connect(self.cancel_load)
            for widget in (self._load_status_label, self._load_progress_bar, button):
                self.window.statusBar().add_activity(widget)
            self._load_cancel_button = button
        show_waiting(self._load_progress_bar)
        button.setEnabled(True)
        button.show()
        self._load_status_label.setMinimumWidth(0)
        self._load_status_label.setText(trans.t("msg_loading_stack"))
        self._load_status_label.show(); self._load_progress_bar.show()

    def _show_restore_progress(self) -> None:
        worker = self.sender()
        if worker is not None and worker is getattr(self, "_load_worker", None) and not worker.is_cancelled:
            from ui.progress import show_waiting
            self._load_status_label.setText(trans.t("update_restore_running"))
            show_waiting(self._load_progress_bar)

    def _on_load_progress(self, done: int, total: int) -> None:
        worker = self.sender()
        if worker is None or worker is not getattr(self, "_load_worker", None) or worker.is_cancelled:
            return
        text, bar, label = trans.t("msg_loading_stack"), self._load_progress_bar, self._load_status_label
        if total > 0:
            total = max(total, done)
            if (bar.minimum(), bar.maximum()) != (0, total): bar.setRange(0, total)
            if bar.value() != done: bar.setValue(done)
            text = f"{text} ({done}/{total})"
        else:
            from ui.progress import show_waiting
            show_waiting(bar); text = f"{text} ({done})"
        label.setText(text)
        if (hint_w := label.sizeHint().width()) > label.minimumWidth(): label.setMinimumWidth(hint_w)

    def _on_demo_download_progress(self, done: int, total: int) -> None:
        worker = self.sender()
        if worker is not None and worker is self._load_worker and not worker.is_cancelled:
            self._load_progress_bar.setRange(0, total)
            self._load_progress_bar.setValue(done)
            self._load_status_label.setText(trans.t("msg_demo_downloading"))

    def cancel_load(self) -> None:
        if (worker := getattr(self, "_load_worker", None)) is not None:
            worker.request_cancel()
            self._load_cancel_button.setEnabled(False)
            self._load_status_label.setText(trans.t("depth_cancelling"))

    def _remember_last_stack(self, folder, video, *, appended) -> None:
        from core.video_import import is_video_file
        from utils.settings_store import LAST_STACK_KEY, get_settings

        window = self.window
        if not appended and (folder or video):
            source = {"kind": "folder" if folder else "video", "path": os.path.abspath(folder or video)}
        else:
            paths = [path for path, _ in groupby(window.image_source_paths)]
            if not paths or not all(paths) or any(is_video_file(p) for p in paths):
                return
            source = {"kind": "frames", "paths": paths}
        get_settings().setValue(LAST_STACK_KEY, {
            **source, "scale": window.current_scale_factor,
            "linear_raw": getattr(window, "linear_dng_metadata", None) is not None,
        })

    def restore_last_stack(self, *, manual=False) -> None:
        """Replay the saved import without opening its mode or scale pickers."""
        from utils.settings_store import load_last_stack

        window = self.window

        def busy():
            render, queue = peek_lazy_attr(window, "render_manager", "_render_manager_instance"), peek_lazy_attr(window, "render_queue", "_render_queue_instance")
            return (
                self._reset_busy() or self._render_blocks_load()
                or getattr(render, "_render_pending", False) or (queue is not None and queue.is_running())
            )

        if (_resolve_lazy("window_unavailable")(window) or getattr(window, "_close_confirmation_active", False)
                or (not manual and (getattr(window, "raw_images", None)
                                    or getattr(window, "_project_dirty", False)
                                    or QApplication.activeModalWidget() is not None))):
            return
        if not (snapshot := load_last_stack()):
            return
        if busy():
            if manual:
                window.statusBar().showMessage(trans.t("msg_restore_last_stack_busy"), 5000)
            return
        kind, paths = snapshot["kind"], snapshot.get("paths", ())
        if kind == "frames":
            missing = next((p for p in paths if not os.path.isfile(p)), None)
            source = {"filepaths": paths, "required_frame_paths": paths}
        else:
            path = snapshot["path"]
            missing = None if (os.path.isdir if kind == "folder" else os.path.isfile)(path) else path
            source = {kind: path}
        if missing is not None:
            if manual:
                msg = "msg_recent_frame_set_unavailable" if paths else "msg_recent_missing_text"
                show_warning_box(window, trans.t("msg_recent_missing_title"), trans.t(msg), missing)
            return
        if manual and (not window._confirm_discard_project_changes("msg_discard_unsaved_project_restore")
                       or _resolve_lazy("window_unavailable")(window) or busy()):
            return
        fallback_scale = getattr(window, "load_scale_default", 1.0)
        scale = snapshot.get("scale", fallback_scale)
        if not isinstance(scale, (float, int)) or not math.isfinite(scale) or scale <= 0:
            scale = fallback_scale

        def log_startup_failure(message):
            _logger.debug("Startup stack restore: %s", message)

        self._start_load_worker(
            **source, scale=scale, linear_raw=snapshot.get("linear_raw") is True,
            non_interactive=not manual, on_error=None if manual else log_startup_failure,
        )

    def _ask_load_scale(self, *, paths=(), folder=None, video=None, linear_raw=False):
        """Loading scale for a new import, or None if the user cancelled."""
        window = self.window
        if not getattr(window, "ask_load_scale", True):
            return float(getattr(window, "load_scale_default", 1.0) or 1.0)
        dlg = _resolve_lazy("DownsampleDialog")(
            window, initial_scale=getattr(window, "current_scale_factor", 1.0),
            show_dont_ask=True, source_paths=paths, source_folder=folder, source_video=video, linear_raw=linear_raw,
        )
        if not dlg.exec():
            return None
        window.load_scale_default = scale = dlg.get_scale_factor()
        if _call_if(dlg, "dont_ask_again"):
            window.ask_load_scale = False
        _call_if(window, "persist_settings")
        return scale

    def _choose_raw_import_mode(self, paths, append=False):
        """Return the import mode, or None when the user cancels."""
        if append and getattr(self.window, "raw_images", None):
            return getattr(self.window, "linear_dng_metadata", None) is not None
        from core.image_loader import drop_companion_jpeg_paths, is_raw_source
        filtered = drop_companion_jpeg_paths(list(paths)) if paths else []
        if not filtered or not all(is_raw_source(path) for path in filtered):
            return False
        from ui.ui_utils import style_message_box
        box = QMessageBox(self.window)
        box.setWindowTitle(trans.t("raw_import_mode_title"))
        box.setText(trans.t("raw_import_mode_prompt"))
        box.setInformativeText(trans.t("raw_import_mode_explanation"))
        box.setIcon(QMessageBox.Icon.Question)
        linear = box.addButton(trans.t("raw_import_mode_linear"), QMessageBox.ButtonRole.AcceptRole)
        standard = box.addButton(trans.t("raw_import_mode_standard"), QMessageBox.ButtonRole.ActionRole)
        cancel = box.addButton(trans.t("btn_cancel_generic"), QMessageBox.ButtonRole.RejectRole)
        box.setDefaultButton(cancel)
        style_message_box(box)
        box.exec()
        return True if box.clickedButton() is linear else (False if box.clickedButton() is standard else None)

    def _folder_import_paths(self, folder, *, strict=False):
        """Match the ordinary folder loader's supported and excluded sources."""
        try:
            paths, _ = self._scan_stack_folder(folder)
            return paths
        except OSError:
            if strict:
                raise
            return []

    def _scan_stack_folder(self, folder, *, inspect_subfolders=False):
        from core.image_loader import ImageStackLoader, drop_companion_jpegs
        from utils.path_identity import same_path
        loader = ImageStackLoader()
        excluded = getattr(self.window, "defect_mask_path", "")
        files, has_subfolder = [], False
        with os.scandir(folder) as entries:
            for entry in entries:
                if os.path.splitext(entry.name)[1].lower() in loader.SUPPORTED_FORMATS and entry.is_file():
                    if not (excluded and same_path(entry.path, excluded)):
                        files.append((entry.name, entry.path))
                elif inspect_subfolders and not has_subfolder:
                    has_subfolder = entry.is_dir()
        return [p for _, p in drop_companion_jpegs(loader._drop_derived_aligned_copies(files))], has_subfolder

    def load_image_stack(self, folder_path: str, append: bool = False, *, folder_paths=None) -> None:
        window = self.window
        from utils.logging_setup import log_action
        log_action("load_stack", folder=folder_path, append=append)

        current_folder = getattr(window, "current_folder_path", "") or ""
        same_folder = bool(current_folder) and (
            os.path.normcase(os.path.abspath(folder_path)) == os.path.normcase(os.path.abspath(current_folder))
        )
        if same_folder and getattr(window, "linear_dng_metadata", None) is not None:
            linear_raw = True
        else:
            paths = () if (append and getattr(window, "raw_images", None)) else (
                self._folder_import_paths(folder_path) if folder_paths is None else folder_paths
            )
            if self._offer_ome_import(paths):
                return
            linear_raw = self._choose_raw_import_mode(paths, append=append)
        if linear_raw is None:
            return
        if append and same_folder:
            append = False
        if (scale_factor := self._ask_load_scale(folder=folder_path, linear_raw=linear_raw)) is None:
            return
        self._start_load_worker(
            folder=folder_path, scale=scale_factor, append=append, linear_raw=linear_raw,
            on_success=lambda: _call_if(window, "add_recent_file", folder_path),
        )

    def load_video_stack(self, video_path: str, append: bool = False) -> None:
        """Load image stack from a video file."""
        window = self.window
        if append:
            _, duplicate_sources = self._new_append_paths([video_path], self._append_source_paths())
            if duplicate_sources:
                self._show_load_issues_notice(duplicate_sources=duplicate_sources)
                return
        source_revision = getattr(window, "source_revision", 0)
        scale_factor = self._ask_load_scale(video=video_path)
        if scale_factor is None or (append and self._append_prompt_target_changed(source_revision)):
            return
        self._start_load_worker(
            video=video_path, scale=scale_factor, append=append, duplicate_sources=0,
            on_success=lambda: _call_if(window, "add_recent_file", video_path),
        )

    def _scan_stack_selection(self, folder):
        try:
            return self._scan_stack_folder(folder, inspect_subfolders=True)
        except OSError:
            return None, False

    def prompt_and_load_stack(self) -> None:
        from utils.settings_store import get_last_dialog_dir, set_last_dialog_dir
        window, title = self.window, trans.t("single_stack_folder_title")
        dialog = _StackFolderPicker.for_directories(window, title, get_last_dialog_dir())
        qt_picker = isinstance(dialog, _StackFolderPicker)
        if qt_picker:
            dialog.show_folder_summary(self._scan_stack_selection)
        try:
            if dialog.exec() != QDialog.DialogCode.Accepted or not (selected := dialog.selectedFiles()):
                return
            folder = selected[0]
            set_last_dialog_dir(folder)
            if qt_picker:
                paths = dialog.import_paths
            else:
                paths, has_subfolder = self._scan_stack_selection(folder)
                if paths == [] and has_subfolder:
                    show_message_box(
                        window, title, trans.t("single_stack_folder_count").format(count=0),
                        trans.t("single_stack_folder_nested"), QMessageBox.Icon.Information,
                    )
                    return
            self.load_image_stack(folder, folder_paths=paths)
        finally:
            if qt_picker:
                dialog.deleteLater()

    def _offer_ome_import(self, paths, *, skipped_drop_items: int = 0, duplicate_sources: int = 0) -> bool:
        """Route OME file opens to the same confirmation screen as OME batch jobs."""
        from core.ome_tiff import OME_TIFF_SUFFIXES, is_ome_tiff
        tiffs = [p for p in paths if os.path.splitext(p)[1].lower() in OME_TIFF_SUFFIXES]
        if not tiffs:
            return False
        from ui.frame_pixels import run_pixel_worker
        ome_paths = run_pixel_worker(self.window, trans.t("batch_ome_reading"), lambda: [
            p for p in tiffs if os.path.splitext(p)[0].lower().endswith(".ome") or is_ome_tiff(p)
        ])
        if not ome_paths:
            return False
        if len(ome_paths) != len(paths):
            show_warning_box(self.window, trans.t("msg_warning"), trans.t("ome_open_separately"))
            return True

        from dialogs import BatchProcessingDialog
        dialog = BatchProcessingDialog(self.window)
        try:
            dialog.preload_ome_tiffs(ome_paths, focused=True)
            if dialog.exec() == QDialog.DialogCode.Accepted:
                self.window._start_batch_from_dialog(dialog)
                self._show_load_issues_notice(skipped_drop_items=skipped_drop_items, duplicate_sources=duplicate_sources)
                return True
            return not dialog.ome_open_as_regular
        finally:
            dialog.deleteLater()

    def prompt_and_load_frames(self) -> None:
        """Select image files and load them together as a new stack."""
        from core.image_loader import ImageStackLoader
        from core.ome_tiff import OME_TIFF_SUFFIXES
        from utils.settings_store import get_last_dialog_dir, get_settings, set_last_dialog_dir
        from utils.sorting import natural_sort_key

        filters = open_frames_filters(trans.t("action_open_frames"), ImageStackLoader.SUPPORTED_FORMATS | OME_TIFF_SUFFIXES)
        remembered = str(get_settings().value(OPEN_FRAMES_FILTER_KEY, "") or "")
        paths, chosen = FileDialog.getOpenFileNames(
            self.window, trans.t("action_open_frames"), get_last_dialog_dir(),
            ";;".join(filters), remembered if remembered in filters else "", FileDialog.Option.HideNameFilterDetails,
        )
        if not paths:
            return
        set_last_dialog_dir(paths[0])
        if chosen in filters:
            get_settings().setValue(OPEN_FRAMES_FILTER_KEY, chosen)
        self.load_frame_files(sorted(paths, key=lambda p: natural_sort_key(os.path.basename(p))))

    def load_frame_files(self, paths: list[str], *, linear_raw: bool | None = None) -> None:
        """Open explicit files as a new stack, reusing the saved mode when supplied."""
        from utils.settings_store import add_recent_frame_set
        replay = linear_raw is not None
        if replay:
            if (missing := next((p for p in paths if not os.path.isfile(p)), None)) is not None:
                show_warning_box(
                    self.window, trans.t("msg_recent_missing_title"), trans.t("msg_recent_frame_set_unavailable"), missing,
                )
                return
        else:
            if self._offer_ome_import(paths):
                return
            if (linear_raw := self._choose_raw_import_mode(paths, append=False)) is None:
                return
        if (scale := self._ask_load_scale(paths=paths, linear_raw=linear_raw)) is None:
            return

        def remember_frames():
            if replay:
                add_recent_frame_set(self.window, paths, linear_raw=linear_raw)
            else:
                # In the order they were loaded, which a replay keeps.
                add_recent_frame_set(self.window, (p for p, _ in groupby(self.window.image_source_paths)), linear_raw=linear_raw)

        self._start_load_worker(
            filepaths=paths, scale=scale, append=False, linear_raw=linear_raw,
            on_success=remember_frames, required_frame_paths=paths if replay else (), focus_order=not replay,
        )

    def prompt_and_load_video(self) -> None:
        """Open a file dialog to select a video file and load it as image stack."""
        from core.video_import import video_file_dialog_filter
        from utils.settings_store import get_last_dialog_dir, get_settings, set_last_dialog_dir

        filters = {
            "video": video_file_dialog_filter(trans.t("open_video_files_filter")),
            "all": f"{trans.t('open_all_files_filter')} (*)",
        }
        settings = get_settings()
        remembered = str(settings.value(OPEN_VIDEO_FILTER_KEY, "") or "")
        video_path, chosen = FileDialog.getOpenFileName(
            self.window, trans.t("action_open_video"), get_last_dialog_dir(),
            ";;".join(filters.values()), filters.get(remembered, filters["video"]),
        )
        if not video_path:
            return
        set_last_dialog_dir(video_path)
        for key, name_filter in filters.items():
            if chosen == name_filter:
                settings.setValue(OPEN_VIDEO_FILTER_KEY, key)
                break
        self.load_video_stack(video_path)

    def can_accept_drag(self, event: QDragEnterEvent) -> bool:
        return not _is_output_list_drag(event) and event.mimeData().hasUrls() and bool(event.mimeData().urls())

    def _preload_dropped_batch(self, paths: list[str], first_path: str, *, is_video: bool, event: QDropEvent) -> None:
        scale = self._ask_load_scale(video=first_path) if is_video else self._ask_load_scale(folder=first_path)
        if scale is None:
            event.ignore()
            return
        self.window.show_batch_processing_dialog(preload_folder_paths=paths, scale_factor=scale)
        event.acceptProposedAction()

    def handle_drop_event(self, event: QDropEvent) -> None:
        if _is_output_list_drag(event):
            event.ignore()
            return
        if not (urls := event.mimeData().urls()):
            return
        paths = [u.toLocalFile() for u in urls]
        from ui.app import dispatch_project_open
        if dispatch_project_open(self.window, paths):
            event.acceptProposedAction()
            return

        from core.video_import import expand_batch_video_folders, is_video_file
        if len(paths) == 1 and os.path.isdir(paths[0]):
            if (expanded := expand_batch_video_folders(paths)) != paths:
                self._preload_dropped_batch(expanded, expanded[0], is_video=True, event=event)
                return
            from dialogs import FolderImportDialog
            dialog = FolderImportDialog(paths[0], self.window)
            if dialog.exec() == QDialog.DialogCode.Accepted:
                if dialog.is_single_stack():
                    self.load_image_stack(paths[0], append=True)
                    event.acceptProposedAction()
                else:
                    self._preload_dropped_batch([paths[0]], paths[0], is_video=False, event=event)
            else:
                event.ignore()
            return

        if len(paths) > 1 and all(os.path.isdir(p) or (os.path.isfile(p) and is_video_file(p)) for p in paths):
            first = paths[0]
            self._preload_dropped_batch(paths, first, is_video=os.path.isfile(first) and is_video_file(first), event=event)
            return

        if len(paths) == 1 and os.path.isfile(paths[0]) and is_video_file(paths[0]) and getattr(self.window, "linear_dng_metadata", None) is None:
            self.load_video_stack(paths[0], append=True)
            event.acceptProposedAction()
            return

        filepaths = [p for p in paths if os.path.isfile(p)]
        if not filepaths:
            show_warning_box(self.window, trans.t("msg_warning"), trans.t("msg_drop_no_valid_files_text"))
            event.ignore()
            return

        from core.image_loader import ImageStackLoader
        from core.ome_tiff import OME_TIFF_SUFFIXES
        supported = ImageStackLoader.SUPPORTED_FORMATS | OME_TIFF_SUFFIXES
        valid_paths = [p for p in filepaths if os.path.splitext(p)[1].lower() in supported]
        if not valid_paths:
            show_warning_box(self.window, trans.t("msg_warning"), trans.t("msg_drop_no_supported_images_text"))
            event.ignore()
            return

        try:
            invalid_linear_drop = False
            if getattr(self.window, "linear_dng_metadata", None) is not None:
                from core.image_loader import is_raw_source
                invalid_linear_drop = len(filepaths) != len(paths) or any(not is_raw_source(p) for p in paths)
            if self._load_appended_image_files(
                valid_paths, skipped_drop_items=len(paths) - len(valid_paths), invalid_linear_drop=invalid_linear_drop,
            ):
                event.acceptProposedAction()
            else:
                event.ignore()
        except Exception as exc:
            show_message_box(
                self.window, trans.t("msg_load_error"), trans.t("msg_load_dropped_error_text"),
                f"Error: {str(exc)}", QMessageBox.Icon.Critical,
            )
            event.ignore()

    def _build_load_options(self, full_res_images: list[Any], filenames: list[str], scale_factor: float) -> LoadOptions:
        loader, count = self.window.image_loader, len(full_res_images)
        return LoadOptions(
            scale_factor=scale_factor, filenames=list(filenames),
            base_images=list(full_res_images), working_images=list(full_res_images),
            source_exifs=_pad_seq(getattr(loader, "source_exifs", ()), count),
            source_icc_profiles=_pad_seq(getattr(loader, "source_icc_profiles", ()), count),
        )

    def _source_paths_for(self, filenames: list[str]) -> list[str]:
        """Full path of every freshly loaded frame, aligned with `filenames`."""
        recorded = list(getattr(getattr(self.window, "image_loader", None), "image_paths", []) or [])
        if len(recorded) == len(filenames):
            return recorded
        folder, video, filepaths = getattr(self, "_load_source", (None, None, None))
        if video:
            return [video] * len(filenames)
        if folder:
            from utils.project_file import _multipage_container_for
            return [_multipage_container_for(name, folder) or os.path.join(folder, name) for name in filenames]
        return list(filepaths) if filepaths and len(filepaths) == len(filenames) else []

    def _apply_load_options(self, options: LoadOptions, append: bool = False, profile_map=None) -> None:
        window = self.window
        paths = self._source_paths_for(options.filenames)
        previous_paths = list(getattr(window, "image_source_paths", None) or [])
        previous_count = len(window.image_filenames or [])
        option_profiles = getattr(options, "source_icc_profiles", None)
        if option_profiles is not None:
            profile_map = option_profiles
        elif profile_map is None:
            profile_map = getattr(getattr(window, "image_loader", None), "source_icc_profiles", ())

        n_working, n_raw = len(options.working_images), len(window.raw_images or [])
        profiles = current_profiles(options.working_images, _pad_seq(profile_map, n_working))
        exifs = _pad_seq(getattr(options, "source_exifs", ()), n_working)
        previous_profiles = _pad_seq(getattr(window, "image_icc_profiles", ()), n_raw)
        previous_exifs = _pad_seq(getattr(window, "image_source_exifs", ()), n_raw)
        if (not append or not window.raw_images) and hasattr(options, "source_px_um"):
            window.source_px_um = options.source_px_um
        reset_scale = getattr(options, "reset_scale_factor", None) or options.scale_factor
        source_px_um = getattr(window, "source_px_um", None)
        reset_px_um = source_px_um * options.scale_factor / reset_scale if source_px_um is not None else None
        if append and window.raw_images:
            if getattr(window, "source_transforms", None):
                window.unrecoverable_source_changes = list(dict.fromkeys([
                    *getattr(window, "unrecoverable_source_changes", []),
                    "Frames appended after source transformations",
                ]))
            window.base_images = list(window.raw_images) + list(options.working_images)
            window.base_scale_factor = window.current_scale_factor
            window.raw_images = (window.raw_images or []) + options.working_images
            window.image_icc_profiles = previous_profiles + profiles
            window.image_source_exifs = previous_exifs + exifs if len(exifs) == n_working else []
            window.image_filenames = (window.image_filenames or []) + options.filenames
            window.image_source_paths = previous_paths + paths if paths and len(previous_paths) == previous_count else []
            initial_index = window.current_display_index if window.current_display_index >= 0 else 0
            if (baseline := self._stack_baseline) is not None:
                self._stack_baseline = {
                    **baseline,
                    "images": baseline["images"] + list(getattr(options, "reset_images", options.base_images)),
                    "filenames": baseline["filenames"] + list(options.filenames),
                    "profiles": baseline["profiles"] + profiles,
                    "exifs": baseline.get("exifs", []) + exifs,
                    "paths": (
                        baseline["paths"] + paths
                        if len(baseline["paths"]) == len(baseline["images"]) and len(paths) == len(options.filenames)
                        else []
                    ),
                }
        else:
            window.base_images, window._stack_edited = options.base_images, False
            window.current_scale_factor = window.base_scale_factor = options.scale_factor
            window.raw_images, window.image_filenames, window.image_source_paths = options.working_images, options.filenames, paths
            window.image_source_exifs, window.image_icc_profiles = exifs, profiles
            _reset_stack_metadata(window, excluded=options.excluded_frames or set())
            self._stack_baseline = {
                "images": list(getattr(options, "reset_images", options.working_images)),
                "filenames": list(options.filenames), "paths": list(getattr(options, "reset_paths", paths)),
                "profiles": list(profiles), "exifs": list(exifs), "folder": window.current_folder_path,
                "scale": reset_scale, "source_px_um": reset_px_um,
                "linear_dng_metadata": getattr(window, "linear_dng_metadata", None),
            }
            initial_index = options.initial_index

        window.transform_manager.invalidate_processing_results(clear_output_view=True, preserve_outputs=True)
        window.transform_manager.reload_image_stack(initial_index=initial_index)
        if getattr(window, "project_path", None):
            window._mark_project_dirty()

    def _confirm_append_dimensions(self, new_images: list[Any]) -> bool:
        window = self.window
        if not window.raw_images:
            return True
        try:
            existing_shape = window.raw_images[0].shape[:2]
            new_shapes = {(img.shape[0], img.shape[1]) for img in new_images}
            if len(new_shapes) == 1 and existing_shape in new_shapes:
                return True
        except Exception:
            _logger.debug("dimension pre-check failed; assuming match", exc_info=True)
            return True
        return self._confirm_size_mismatch(trans.t("msg_size_mismatch_text"), trans.t("msg_size_mismatch_info"))

    def clear_image_stack(self) -> None:
        window = self.window
        self._cancel_render_prewarm()
        _call_if(getattr(self, "_load_worker", None), "request_cancel")
        render = peek_lazy_attr(window, "render_manager", "_render_manager_instance")
        if render is not None and render._render_after_load is not None:
            _abort_queued_render(render, compare=True)
        from core.image_loader import ImageStackLoader
        window.image_loader = ImageStackLoader()
        self._stack_baseline = None
        window.transform_manager.invalidate_processing_results(clear_output_view=True)

        for attr in ("raw_images", "base_images", "stack_images", "image_filenames",
                     "image_source_paths", "image_source_exifs", "image_icc_profiles"):
            setattr(window, attr, [])
        window.linear_dng_metadata = window.source_px_um = None
        self._load_generation = getattr(self, "_load_generation", 0) + 1
        window.base_scale_factor, window.current_display_index = 1.0, -1
        self._clear_review()
        was_scale_bar = getattr(window, "scale_bar_enabled", False)
        _reset_stack_metadata(window, reset_scale_bar=True, reset_wipe=True)
        if was_scale_bar:
            window.persist_settings()

        _call_if(getattr(window, "sharpness_curve", None), "clear")
        window.transform_manager.reload_image_stack(initial_index=None)
        if getattr(window, "project_path", None):
            window._mark_project_dirty()
        from utils import recovery
        recovery.write_snapshot(window)

    def bind_preview_stepping(self) -> None:
        window = self.window
        self._preview_wheel_widget, self._preview_wheel_remainder = None, 0
        for widget in (window.stack_slider, window.file_list, window.file_list.viewport()):
            widget.installEventFilter(self)

    def eventFilter(self, watched, event):  # noqa: N802
        kind = event.type()
        if kind not in (QEvent.Type.KeyPress, QEvent.Type.Wheel):
            return False
        if kind == QEvent.Type.KeyPress:
            if not watched.hasFocus() or event.modifiers() != Qt.KeyboardModifier.NoModifier:
                return False
            steps = -1 if event.key() in (Qt.Key.Key_Left, Qt.Key.Key_Up) else (
                1 if event.key() in (Qt.Key.Key_Right, Qt.Key.Key_Down) else 0
            )
            if not steps:
                return False
        else:
            if isinstance(QApplication.focusWidget(), (QLineEdit, QTextEdit, QPlainTextEdit, QAbstractSpinBox)):
                return watched is self.window.stack_slider
            if event.modifiers() != Qt.KeyboardModifier.NoModifier:
                return False
            delta = event.angleDelta().y()
            if self._preview_wheel_widget is not watched or event.phase() in (Qt.ScrollPhase.ScrollBegin, Qt.ScrollPhase.ScrollEnd):
                self._preview_wheel_widget, self._preview_wheel_remainder = watched, 0
            if not delta:
                return False
            total = self._preview_wheel_remainder + delta
            notches, remainder = divmod(abs(total), 120)
            self._preview_wheel_remainder = remainder if total >= 0 else -remainder
            steps = -notches if total >= 0 else notches
        if steps:
            self._step_preview(steps)
        event.accept()
        return True

    def _step_preview(self, steps: int) -> None:
        if not (rows := self._preview_rows):
            return
        direction = 1 if steps > 0 else -1
        current = self.window.current_display_index
        position = bisect_right(rows, current) if steps > 0 else bisect_left(rows, current) - 1
        file_list, target = self.window.file_list, current
        while steps and 0 <= position < len(rows):
            row = rows[position]
            if not file_list.isRowHidden(row):
                target = row
                steps -= direction
            position += direction
        if target != current:
            self.show_preview_row(target)

    def update_slider_range(self) -> None:
        window = self.window
        self._preview_rows = window.included_indices() if window.stack_images else []
        with _resolve_lazy("block_signals")(window.stack_slider):
            window.stack_slider.setRange(0, max(0, len(self._preview_rows) - 1))
            window.stack_slider.setEnabled(bool(self._preview_rows))

    def sync_preview_navigation(self, row: int, *, preserve_selection: bool = False) -> None:
        """Rebuild the scrubber and keep the current row when it is still included."""
        self.update_slider_range()
        if not (rows := self._preview_rows):
            self.window.update_source_view(-1)
            return
        pos = min(bisect_left(rows, row), len(rows) - 1)
        if preserve_selection:
            self.window.update_source_view(rows[pos])
        else:
            self.show_preview_row(rows[pos])

    def sync_list_from_slider(self, position: int) -> None:
        rows = self._preview_rows
        if rows is not None and 0 <= position < len(rows):
            self.show_preview_row(rows[position])

    def show_preview_row(self, row: int) -> None:
        """Navigate from a source row without treating it as a scrubber position."""
        if not self._is_included_row(row):
            return
        window = self.window
        if window.file_list.currentRow() != row:
            with _resolve_lazy("block_signals")(window.file_list):
                window.file_list.setCurrentRow(row)
        window.update_source_view(row)

    def sync_preview_position(self, row: int) -> None:
        window = self.window
        rows = window.included_indices() if self._preview_rows is None else self._preview_rows
        pos = bisect_left(rows, row)
        if pos < len(rows) and rows[pos] == row:
            with _resolve_lazy("block_signals")(window.stack_slider):
                window.stack_slider.setValue(pos)
            window.lbl_stack_info.setText(f"{pos + 1} / {len(rows)}")

    def update_file_list(self, filenames, thumbnails) -> None:
        if self._source_hover is None or self._source_hover.view is not self.window.file_list:
            from controllers.source_hover import SourceHover
            self._source_hover = SourceHover(self, self.window.file_list)
        self._source_hover.invalidate()
        window, file_list = self.window, self.window.file_list
        pause = hasattr(file_list, "setUpdatesEnabled") and getattr(file_list, "updatesEnabled", lambda: True)()
        if pause:
            file_list.setUpdatesEnabled(False)
        signals_blocked = bool(file_list.blockSignals(True))
        try:
            file_list.clear()
            for filename, thumbnail in zip(filenames, thumbnails):
                file_list.addItem(QListWidgetItem(QIcon(thumbnail), filename))
        except Exception as exc:
            show_message_box(
                window, trans.t("msg_update_error_title"), trans.t("msg_update_file_list_text"),
                f"Error: {str(exc)}", QMessageBox.Icon.Critical,
            )
        finally:
            try:
                self.decorate_source_items()
            finally:
                file_list.blockSignals(signals_blocked)
                if pause:
                    file_list.setUpdatesEnabled(True)
        self.update_source_images_count()
        self.refresh_exposure_reference_badge()

    def sync_slider_from_list(self, row: int) -> None:
        if self._is_included_row(row):
            rows = self.window.included_indices() if self._preview_rows is None else self._preview_rows
            self.window.stack_slider.setValue(bisect_left(rows, row))

    def _selected_source_rows(self) -> set[int]:
        file_list, count = self.window.file_list, len(self.window.raw_images)
        if (sel := file_list.selectionModel() if hasattr(file_list, "selectionModel") else None) is None:
            return {row for item in file_list.selectedItems() if 0 <= (row := file_list.row(item)) < count}
        return ({r for rng in sel.selection() for r in range(max(0, rng.top()), min(count, rng.bottom() + 1))} if hasattr(sel, "selection")
                else {row for idx in sel.selectedIndexes() if idx.isValid() and 0 <= (row := idx.row()) < count})

    def _exposure_reference_editable(self) -> bool:
        button = getattr(getattr(self.window, "right_panel_components", None), "btn_render_settings", None)
        return button is None or button.isEnabled()

    def _is_included_row(self, row: int) -> bool:
        return 0 <= row < len(self.window.raw_images) and row not in getattr(self.window, "excluded_frames", ())

    def _effective_exposure_reference(self) -> int | None:
        window = self.window
        is_crop_only = getattr(window, "is_crop_only_selected", None)
        if not window.raw_images or (callable(is_crop_only) and is_crop_only()):
            return None
        method = window.current_fusion_method()
        if (selected := window.exposure_reference_index) is not None and self._is_included_row(selected):
            return selected
        rows = range(len(window.raw_images))
        if method != "none" and window.stack_reverse_order and get_fusion(method).sort_frames:
            rows = reversed(rows)
        return next((row for row in rows if row not in window.excluded_frames), None)

    def refresh_exposure_reference_badge(self) -> None:
        window = self.window
        if (badge := getattr(window, "exposure_reference_badge", None)) is not None:
            reference = self._effective_exposure_reference() if window.exposure_match else None
            badge.set_active(reference is not None and reference == window.current_display_index)

    def _add_exposure_reference_actions(self, menu: QMenu, row: int) -> None:
        window, frames = self.window, self.window.raw_images
        editable = self._exposure_reference_editable()
        selected, included = getattr(window, "exposure_reference_index", None), self._is_included_row(row)
        frame = frames[row] if included else None

        def set_reference(reference):
            if not self._exposure_reference_editable() or window.raw_images is not frames:
                return
            if reference is not None and (not self._is_included_row(reference) or frames[reference] is not frame):
                return
            if reference == getattr(window, "exposure_reference_index", None):
                return
            window.push_undo()
            window.exposure_reference_index = reference
            _call_if(getattr(window, "transform_manager", None), "invalidate_processing_results", clear_output_view=False, preserve_outputs=True)
            _call_if(window, "_mark_project_dirty"); self.refresh_exposure_reference_badge()

        for key, enabled, target_ref in (
            ("source_set_exposure_reference", editable and included and row != selected, row),
            ("source_reset_exposure_reference", editable and selected is not None, None),
        ):
            act = menu.addAction(trans.t(key))
            act.setEnabled(enabled)
            act.triggered.connect(lambda _c=False, r=target_ref: set_reference(r))

    def show_canvas_context_menu(self, position: QPoint) -> None:
        window = self.window
        row = window.current_display_index
        if not 0 <= row < len(window.raw_images) or not self._exposure_reference_editable():
            return
        menu = QMenu(window.lbl_source_img)
        self._add_exposure_reference_actions(menu, row)
        try:
            menu.exec(window.lbl_source_img.mapToGlobal(position))
        finally:
            menu.deleteLater()

    def _source_file_path_for_row(self, row: int) -> str:
        """Return the normalized backing file path for a source row, or empty."""
        if row < 0:
            return ""
        window = self.window
        paths = getattr(window, "image_source_paths", None)
        has_explicit = bool(paths is not None and row < len(paths))
        if has_explicit and paths[row]:
            return os.path.normpath(os.fspath(paths[row]))
        for attr in ("raw_images", "base_images"):
            frames = getattr(window, attr, None) or ()
            if row < len(frames) and (frame_path := getattr(frames[row], "path", None)):
                return os.path.normpath(os.fspath(frame_path))
        if has_explicit:
            return ""
        names = getattr(window, "image_filenames", None) or ()
        if row < len(names) and names[row]:
            name = os.fspath(names[row])
            if os.path.isabs(name):
                return os.path.normpath(name)
            if folder := (getattr(window, "current_folder_path", "") or ""):
                try:
                    from utils.project_file import _multipage_container_for
                    container = _multipage_container_for(name, folder)
                except (ImportError, OSError, ValueError):
                    container = None
                candidate = os.path.normpath(container or os.path.join(folder, name))
                if os.path.isfile(candidate):
                    return candidate
        return ""

    def _source_file_paths_for_rows(self, rows: set[int]) -> list[str]:
        return [p for row in sorted(rows) if (p := self._source_file_path_for_row(row))]

    @staticmethod
    def _reveal_target_for_path(path: str) -> str:
        if not path:
            return ""
        normalized = os.path.normpath(path)
        return normalized if os.path.isfile(normalized) else ""

    def copy_source_file_paths(self, rows: set[int] | None = None) -> list[str]:
        paths = self._source_file_paths_for_rows(self._selected_source_rows() if rows is None else set(rows))
        if not paths:
            return []
        if (clipboard := QApplication.clipboard()) is not None:
            clipboard.setText("\n".join(paths))
        _show_status(self.window, trans.t("source_file_path_copied"), 4000)
        return paths

    def open_source_in_folder(self, row: int) -> bool:
        if not (reveal_target := self._reveal_target_for_path(self._source_file_path_for_row(row))):
            return False
        from ui.file_manager import select_in_file_manager
        select_in_file_manager(reveal_target, parent=self.window, on_finished=lambda _ok: None)
        return True

    def _build_source_context_menu(self, rows: set[int], clicked_row: int = -1) -> QMenu:
        window, excluded = self.window, getattr(self.window, "excluded_frames", set())
        menu = QMenu(window.file_list)
        menu.setToolTipsVisible(True)
        if self._review_action is not None:
            menu.addAction(self._review_action)

        def add_item(key, slot, *, enabled=None, tooltip=None, control_id=None):
            act = menu.addAction(trans.t(key))
            if tooltip:
                act.setToolTip(tooltip)
            if control_id:
                act.setProperty("controlId", control_id)
            if enabled is not None:
                act.setEnabled(bool(enabled))
            act.triggered.connect(slot)

        add_item("source_include_selected", lambda: self._set_frame_participation(self._selected_source_rows(), included=True),
                 enabled=not rows.isdisjoint(excluded))
        add_item("source_exclude_selected", lambda: self._set_frame_participation(self._selected_source_rows(), included=False),
                 enabled=not rows.issubset(excluded))
        menu.addSeparator()
        self._add_exposure_reference_actions(menu, next(iter(rows)) if clicked_row == -1 and len(rows) == 1 else clicked_row)
        menu.addSeparator()
        try:
            active_count = len(window.included_indices())
        except Exception:
            active_count = len(getattr(window, "raw_images", ()) or ())
        crop_only = bool((getattr(window, "is_stack_crop_selected", None) or getattr(window, "is_crop_only_selected", lambda: False))())
        add_item(
            "action_render_substacks",
            lambda: getattr(window, "show_render_substacks_dialog", lambda *_a, **_k: None)(),
            enabled=active_count >= 4 and not crop_only, tooltip=trans.t("action_render_substacks_hint"),
        )
        menu.addSeparator()
        add_item(
            "source_copy_file_path",
            lambda: self.copy_source_file_paths(self._selected_source_rows() or rows),
            enabled=bool(self._source_file_paths_for_rows(rows)), control_id="source_copy_file_path",
        )
        active_row = clicked_row if clicked_row >= 0 else (min(rows) if rows else -1)
        add_item(
            "source_open_in_folder",
            lambda _checked=False, row=active_row: self.open_source_in_folder(row),
            enabled=bool(self._reveal_target_for_path(self._source_file_path_for_row(active_row))),
            control_id="source_open_in_folder",
        )
        menu.addSeparator()
        menu.addAction(trans.t("action_delete"), self.delete_selected_source_images)
        return menu

    def show_source_context_menu(self, position: QPoint) -> None:
        view = self.window.file_list
        if (target := view.itemAt(position)) is None:
            return
        if not target.isSelected():
            view.setCurrentItem(target, QItemSelectionModel.SelectionFlag.ClearAndSelect)
        if not (rows := self._selected_source_rows()):
            return
        menu = self._build_source_context_menu(rows, view.row(target))
        try:
            menu.exec(view.viewport().mapToGlobal(position))
        finally:
            menu.deleteLater()

    def _finalize_frame_deletion(self, removed_rows: list[int], target_index: int) -> None:
        window = self.window
        window.transform_manager.invalidate_processing_results(clear_output_view=False, preserve_outputs=True)
        for row in sorted(removed_rows, reverse=True):
            self._pop_frame_at(row)
        self.remap_source_rows_after_delete(removed_rows)
        if window.raw_images:
            window.transform_manager.reload_image_stack(initial_index=min(target_index, len(window.raw_images) - 1))
        else:
            self.clear_image_stack()

    def delete_source_image(self, item: QListWidgetItem) -> None:
        window, row = self.window, self.window.file_list.row(item)
        if not 0 <= row < len(window.raw_images):
            return
        window.push_undo()
        if len(window.raw_images) <= 1:
            self.clear_image_stack()
        else:
            self._finalize_frame_deletion([row], row)

    def delete_selected_source_images(self) -> None:
        window = self.window
        if not (rows := sorted(self._selected_source_rows())):
            return
        raw, revision, frames = window.raw_images, getattr(window, "source_revision", 0), tuple(window.raw_images)
        if not _confirm_dialog(
            window, trans.t("msg_confirm_delete_title"),
            trans.t("msg_confirm_delete_source_text").format(count=len(rows)),
        ):
            return
        if not _stack_identity_matches(window, revision, raw, frames):
            window.statusBar().showMessage(trans.t("msg_delete_source_changed"), 5000)
            return
        window.push_undo()
        if len(window.raw_images) - len(rows) <= 0:
            self.clear_image_stack()
        else:
            self._finalize_frame_deletion(rows, min(rows))

    def _pop_frame_at(self, row: int) -> None:
        for attr in ("image_filenames", "raw_images", "base_images",
                     "image_source_paths", "image_source_exifs", "image_icc_profiles"):
            self._pop_sequence(getattr(self.window, attr, None), row)

    def remap_source_rows_after_delete(self, rows) -> None:
        removed = set(rows)
        removed_rows = sorted(removed)
        self.window.excluded_frames = {
            i - bisect_left(removed_rows, i)
            for i in getattr(self.window, "excluded_frames", set()) if i not in removed
        }
        if masks := getattr(self.window, "fusion_masks", {}):
            self.window.fusion_masks = {
                i - bisect_left(removed_rows, i): strokes for i, strokes in masks.items() if i not in removed
            }
        if (selected := getattr(self.window, "exposure_reference_index", None)) is not None:
            self.window.exposure_reference_index = (
                None if selected in removed else selected - bisect_left(removed_rows, selected)
            )

    def _pop_sequence(self, sequence: list[Any] | None, index: int) -> None:
        if sequence is not None and 0 <= index < len(sequence):
            sequence.pop(index)

    def _update_list_items(self, rows, updater, *, roles=None) -> bool:
        file_list = self.window.file_list
        model = file_list.model() if hasattr(file_list, "model") else None
        pause = hasattr(file_list, "setUpdatesEnabled") and getattr(file_list, "updatesEnabled", lambda: True)()
        if pause:
            file_list.setUpdatesEnabled(False)
        blocked = file_list.blockSignals(True)
        model_blocked = model.blockSignals(True) if model is not None else False
        normal_font = strike_font = None
        if hasattr(file_list, "font") and (base_font := file_list.font()) is not None:
            normal_font, strike_font = QFont(base_font), QFont(base_font)
            normal_font.setStrikeOut(False)
            strike_font.setStrikeOut(True)
        first_changed, last_changed, extra_flag = -1, -1, False
        try:
            for row in rows:
                if (item := file_list.item(row)) is None:
                    continue
                changed, flagged = updater(row, item, normal_font, strike_font)
                extra_flag = extra_flag or flagged
                if changed:
                    if first_changed < 0:
                        first_changed = row
                    last_changed = row
        finally:
            if model is not None:
                model.blockSignals(model_blocked)
                if first_changed >= 0:
                    top_idx, bot_idx = model.index(first_changed, 0), model.index(last_changed, 0)
                    if top_idx.isValid() and bot_idx.isValid():
                        model.dataChanged.emit(top_idx, bot_idx) if roles is None else model.dataChanged.emit(top_idx, bot_idx, roles)
            file_list.blockSignals(blocked)
            if pause:
                file_list.setUpdatesEnabled(True)
        return extra_flag

    @staticmethod
    def _sync_item_check_and_strike(item, is_excluded: bool, normal_font, strike_font) -> bool:
        changed = False
        target_state = Qt.CheckState.Unchecked if is_excluded else Qt.CheckState.Checked
        if item.checkState() != target_state:
            item.setCheckState(target_state)
            changed = True
        font = item.font()
        if font.strikeOut() != is_excluded:
            if strike_font is not None and normal_font is not None:
                item.setFont(strike_font if is_excluded else normal_font)
            else:
                font.setStrikeOut(is_excluded)
                item.setFont(font)
            changed = True
        return changed

    def decorate_source_items(self) -> None:
        """Give every list row its checkable 'included' state and original position tag."""
        window = self.window
        self._invalidate_stale_review()
        findings = {entry["index"]: entry for entry in self._visible_review_results()}
        excluded, names = getattr(window, "excluded_frames", set()), getattr(window, "image_filenames", ())

        def update_row(row, item, normal_font, strike_font):
            changed = review_changed = False
            if item.data(Qt.ItemDataRole.UserRole) != row:
                item.setData(Qt.ItemDataRole.UserRole, row)
                changed = True
            if not ((flags := item.flags()) & Qt.ItemFlag.ItemIsUserCheckable):
                item.setFlags(flags | Qt.ItemFlag.ItemIsUserCheckable)
                changed = True
            if self._sync_item_check_and_strike(item, row in excluded, normal_font, strike_font):
                changed = True
            if row < len(names):
                name = names[row]
                if (finding := findings.get(row) if findings else None) is not None:
                    expected_tip = trans.t("stack_review_row").format(
                        reference=finding["reference_index"] + 1, difference=finding["difference"],
                    )
                    expected_text = f"{name} — {expected_tip}"
                else:
                    expected_text, expected_tip = name, ""
                if item.text() != expected_text:
                    item.setText(expected_text)
                    changed = True
                if item.toolTip() != expected_tip:
                    item.setToolTip(expected_tip)
                    review_changed = changed = True
            return changed, review_changed

        review_changed = self._update_list_items(range(window.file_list.count()), update_row)
        if review_changed and self._source_hover is not None:
            self._source_hover.invalidate()
        self.refresh_review_text()

    def _restore_selected_rows(self, selected_rows: set[int]) -> None:
        file_list = self.window.file_list
        if not selected_rows or not hasattr(file_list, "selectionModel") or self._selected_source_rows() == selected_rows:
            return
        sel_model = file_list.selectionModel()
        model = file_list.model() if hasattr(file_list, "model") else None
        sorted_rows = sorted(r for r in selected_rows if 0 <= r < file_list.count())
        if sel_model is None or model is None or not sorted_rows:
            return
        selection = QItemSelection()
        start = prev = sorted_rows[0]
        for r in sorted_rows[1:]:
            if r == prev + 1:
                prev = r
            else:
                selection.select(model.index(start, 0), model.index(prev, 0))
                start = prev = r
        selection.select(model.index(start, 0), model.index(prev, 0))
        sel_model.select(selection, QItemSelectionModel.SelectionFlag.ClearAndSelect | QItemSelectionModel.SelectionFlag.Rows)

    def on_item_changed(self, item: QListWidgetItem) -> None:
        """Update preview and processing participation after a checkbox change."""
        row = self.window.file_list.row(item)
        if 0 <= row < len(self.window.raw_images):
            self._set_frame_participation({row}, included=item.checkState() == Qt.CheckState.Checked)

    def on_batch_check_requested(self, rows: list[int], state: Qt.CheckState) -> None:
        """Handle batch checkbox toggling for multi-selected source rows."""
        self.set_rows_checked(rows, state == Qt.CheckState.Checked)

    def set_rows_checked(self, rows, checked: bool) -> None:
        """Include or exclude *rows* in one undo step while preserving multi-selection."""
        window = self.window
        total = len(getattr(window, "raw_images", ()) or ())
        if not (valid_rows := sorted({int(r) for r in rows if 0 <= int(r) < total})):
            return
        if (excluded := getattr(window, "excluded_frames", None)) is None:
            excluded = window.excluded_frames = set()
        row_set = set(valid_rows)
        if row_set.isdisjoint(excluded) if checked else row_set.issubset(excluded):
            return
        selected_rows = self._selected_source_rows()
        window.push_undo()
        (excluded.difference_update if checked else excluded.update)(row_set)
        window.excluded_frames = excluded

        self._update_list_items(
            valid_rows,
            lambda _row, item, nf, sf: (self._sync_item_check_and_strike(item, not checked, nf, sf), False),
            roles=[int(Qt.ItemDataRole.CheckStateRole), int(Qt.ItemDataRole.FontRole)],
        )
        self.processing_selection_changed(decorate=bool(self._review_results or self._review_frames))
        if selected_rows:
            self._restore_selected_rows(selected_rows)

    def _set_frame_participation(self, rows: set[int], *, included: bool) -> None:
        self.set_rows_checked(rows, included)

    def processing_selection_changed(self, *, decorate: bool = True) -> None:
        window = self.window
        window.source_revision = getattr(window, "source_revision", 0) + 1
        _call_if(getattr(window, "render_manager", None), "clear_prepared_cache")
        if (key := getattr(window, "alignment_request_key", None)) is None:
            window.aligned_images, window.last_alignment_options, window.alignment_defect_repair = [], None, None
        window.is_images_aligned = bool(key and tuple(window.included_indices()) == key[1])
        window.transform_manager.reset_roi_selection()
        _call_if(window, "_invalidate_aligned_preview", refresh=True)
        if hasattr(window, "update_source_view") and hasattr(window, "stack_slider"):
            self.sync_preview_navigation(window.current_display_index, preserve_selection=True)
        self._refresh_source_count()
        self.decorate_source_items() if decorate else self.refresh_review_text()
        self.refresh_exposure_reference_badge()
        _call_if(window, "_sync_substack_actions")
        from controllers.transform_manager import TransformManager
        TransformManager._update_sharpness_curve(window)
        if hasattr(window, "_start_source_previews"):
            window._skip_redundant_sharpness_sync = True
            try:
                window._start_source_previews()
            finally:
                window._skip_redundant_sharpness_sync = False
        if (revision_changed := getattr(window, "source_revision_changed", None)) is not None:
            revision_changed.emit()
        _call_if(window, "_mark_project_dirty")

    def apply_list_order(self) -> None:
        """Reorder the underlying stacks to match a drag-drop in the list."""
        window, n = self.window, len(self.window.raw_images)
        if window.file_list.count() != n:
            return
        new_order = []
        for row in range(n):
            old = window.file_list.item(row).data(Qt.ItemDataRole.UserRole)
            if not isinstance(old, int) or not 0 <= old < n:
                return
            new_order.append(old)
        if len(set(new_order)) != n or new_order == list(range(n)):
            return

        selected_rows = self._selected_source_rows()
        kept = getattr(window, "current_display_index", 0)
        new_pos = new_order.index(kept if isinstance(kept, int) and 0 <= kept < n else 0)
        window.push_undo()

        reorder = lambda seq: [seq[i] for i in new_order]
        window.raw_images, window.image_filenames = reorder(window.raw_images), reorder(window.image_filenames)
        for attr, require_len in (("base_images", False), ("image_source_paths", False),
                                  ("image_source_exifs", True), ("image_icc_profiles", True)):
            if (seq := getattr(window, attr, None)) and (not require_len or len(seq) == n):
                setattr(window, attr, reorder(seq))
        if excluded := getattr(window, "excluded_frames", None):
            window.excluded_frames = {row for row, old in enumerate(new_order) if old in excluded}
        if masks := getattr(window, "fusion_masks", {}):
            window.fusion_masks = {row: masks[old] for row, old in enumerate(new_order) if old in masks}
        if (selected := getattr(window, "exposure_reference_index", None)) is not None:
            window.exposure_reference_index = new_order.index(selected)

        window.transform_manager.invalidate_processing_results(clear_output_view=False, preserve_outputs=True)
        if window.transform_manager.reload_image_stack(initial_index=new_pos):
            for row in range(n):
                window.file_list.item(row).setSelected(row in selected_rows)

    def load_image_stack_from_icon(self, folder_path: str) -> None:
        """Load a folder dropped on the app icon or passed on the command line."""
        self.load_image_stack(folder_path, append=bool(getattr(self.window, "raw_images", None)))

    def load_multiple_folders_from_icon(self, folder_paths: list[str]) -> None:
        """Load multiple folders dropped on app icon."""
        if (scale := self._ask_load_scale(folder=folder_paths[0] if folder_paths else None)) is not None:
            self.window.show_batch_processing_dialog(preload_folder_paths=folder_paths, scale_factor=scale)

    def load_video_stack_from_icon(self, video_path: str) -> None:
        """Load video file dropped on app icon."""
        self.load_video_stack(video_path)

    def _append_prompt_target_changed(self, source_revision: int) -> bool:
        if getattr(self.window, "source_revision", 0) == source_revision:
            return False
        self.window.statusBar().showMessage(trans.t("msg_append_target_changed"), 9000)
        return True

    def _load_appended_image_files(self, paths, *, skipped_drop_items=0, invalid_linear_drop=False) -> bool:
        source_revision = getattr(self.window, "source_revision", 0)
        paths, duplicate_sources = self._new_append_paths(paths, self._append_source_paths())
        if not paths:
            self._show_load_issues_notice(skipped_drop_items=skipped_drop_items, duplicate_sources=duplicate_sources)
            return True
        if self._offer_ome_import(paths, skipped_drop_items=skipped_drop_items, duplicate_sources=duplicate_sources):
            return True
        if invalid_linear_drop:
            show_warning_box(self.window, trans.t("msg_load_failed"), trans.t("linear_raw_invalid"))
            return False
        if (linear_raw := self._choose_raw_import_mode(paths, append=True)) is None:
            return False
        scale = self._ask_load_scale(paths=paths, linear_raw=linear_raw)
        if scale is None or self._append_prompt_target_changed(source_revision):
            return False
        self._start_load_worker(
            filepaths=paths, scale=scale, append=True, linear_raw=linear_raw,
            skipped_drop_items=skipped_drop_items, duplicate_sources=duplicate_sources, focus_order=True,
        )
        return True

    def load_image_files_from_icon(self, file_paths: list[str]) -> None:
        """Append image files dropped on the app icon or passed on the command line."""
        self._load_appended_image_files(file_paths)
