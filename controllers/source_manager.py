from bisect import bisect_left, bisect_right
from dataclasses import dataclass
from itertools import groupby
import logging
import math
from typing import Any

import cv2
import os
from PyQt6.QtCore import QEvent, QItemSelection, QItemSelectionModel, QObject, QPoint, QThread, QTimer, Qt
from PyQt6.QtGui import QAction, QIcon, QKeySequence, QDragEnterEvent, QDropEvent
from utils.file_dialogs import FileDialog
from PyQt6.QtWidgets import (
    QAbstractSpinBox, QApplication, QDialog, QLabel, QLineEdit, QListWidgetItem,
    QMenu, QMessageBox, QPlainTextEdit, QTextEdit,
)

from utils import show_message_box, show_warning_box
from utils.frame_pixels import block_signals, window_unavailable
from ui import styles as ui_styles
from locales import trans
from core.algorithms import get_fusion


OPEN_FRAMES_FILTER_KEY = "ui/open_frames_filter"
OPEN_VIDEO_FILTER_KEY = "ui/open_video_filter"

# File types offered on their own in the Open Image Frames picker. A folder
# holding camera JPEGs next to their raw files can then show one kind only:
# desktop pickers often describe both as just "Image". Raw files get an entry
# for all raw formats and one per raw format (ORF, CR2, ...).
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
    """Name filters for the frame picker: every supported format, one entry
    per supported file type, all raw formats, each raw format, all files."""
    from core.image_loader import RAW_FORMATS

    formats = {ext.lower() for ext in formats}
    filters = [_name_filter(label, sorted(formats))]
    for name, suffixes in _OPEN_FRAMES_TYPE_FILTERS:
        suffixes = sorted(formats & set(suffixes))
        if suffixes:
            filters.append(_name_filter(name, suffixes))
    raw = sorted(formats & set(RAW_FORMATS))
    if raw:
        filters.append(_name_filter("All RAW", raw))
        filters.extend(_name_filter(ext[1:].upper(), (ext,)) for ext in raw)
    filters.append("All Files (*)")
    return filters


_LAZY_IMPORTS = {
    'StackLoadWorker': ('core.workers', 'StackLoadWorker'),
    'DownsampleDialog': ('dialogs', 'DownsampleDialog'),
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
        self._scan = scan
        self.import_paths = None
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
        filename = self.findChild(QLineEdit, "fileNameEdit")
        if filename is not None:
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
        self.results = None
        self.error = None
        self._cancelled = False

    def cancel(self):
        self._cancelled = True

    def run(self):
        try:
            from core.stack_review import analyze_frames
            self.results = analyze_frames(self.frames, cancel=lambda: self._cancelled)
        except InterruptedError:
            self._cancelled = True
        except Exception as exc:  # report failures on the UI thread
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
    """True for a drag started from OpenFocus's own output list.

    Those drags hand result files to other applications. Dropping one back on
    the main window used to start an import, and the import dialogs opened
    inside the drag's own nested event loop."""
    source = getattr(event, 'source', None)
    if not callable(source):
        return False
    from widgets.output_list import OutputListWidget
    return isinstance(source(), OutputListWidget)


class SourceManager(QObject):
    """Handles source list interactions and bookkeeping for the main window."""

    def __init__(self, window: Any):
        super().__init__()
        self.window = window
        self._preview_rows = None
        self._review_worker = None
        self._retiring_review_workers = set()
        self._review_action = None
        self._review_frames = ()
        self._review_results = []
        self._review_status_key = None
        self._review_notice_timer = QTimer(self)
        self._review_notice_timer.setSingleShot(True)
        self._review_notice_timer.setInterval(5000)
        self._review_notice_timer.timeout.connect(self._expire_review_notice)
        self._render_prewarm_timer = QTimer(self)
        self._render_prewarm_timer.setSingleShot(True)
        self._render_prewarm_timer.setInterval(400)
        self._render_prewarm_timer.timeout.connect(self._start_render_prewarm)
        self._render_prewarm_stack = None
        self._stack_baseline = None
        window.linear_dng_metadata = None
        self._review_error = ""

        self._source_hover = None

    def _clear_history(self):
        window = self.window
        for name in ("_undo_stack", "_redo_stack"):
            history = getattr(window, name, None)
            if history is not None:
                history.clear()
        refresh = getattr(window, "_refresh_undo_actions", None)
        if callable(refresh):
            refresh()

    def _reset_busy(self):
        window = self.window
        render = getattr(window, "render_manager", None)
        batch = getattr(window, "batch_manager", None)
        return (getattr(self, "_load_worker", None) is not None
                or getattr(render, "worker", None) is not None
                or bool(getattr(render, "_compare_mode", False))
                or bool(getattr(render, "_substack_mode", False))
                or getattr(window, "roi_alignment_worker", None) is not None
                or getattr(batch, "_worker", None) is not None
                or getattr(batch, "_thread", None) is not None)

    def _render_blocks_load(self):
        render = getattr(self.window, "render_manager", None)
        return (getattr(render, "worker", None) is not None
                or getattr(render, "_pending_storage", None) is not None
                or bool(getattr(render, "_substack_mode", False))
                or (getattr(render, "_compare_mode", False)
                    and getattr(render, "_render_after_load", None) is None))

    def reset_current_stack(self):
        window = self.window
        baseline = self._stack_baseline
        if not baseline or not getattr(window, "raw_images", None):
            show_warning_box(window, trans.t("reset_stack_title"), trans.t("reset_stack_empty"))
            return
        if self._reset_busy():
            show_warning_box(window, trans.t("reset_stack_title"), trans.t("reset_stack_busy"))
            return
        box = QMessageBox(window)
        from utils.ui_utils import style_message_box
        style_message_box(box)
        box.setIcon(QMessageBox.Icon.Warning)
        box.setWindowTitle(trans.t("reset_stack_title"))
        box.setText(trans.t("reset_stack_warning"))
        box.setStandardButtons(QMessageBox.StandardButton.Yes | QMessageBox.StandardButton.Cancel)
        box.button(QMessageBox.StandardButton.Yes).setText(trans.t("btn_continue"))
        box.button(QMessageBox.StandardButton.Cancel).setText(trans.t("btn_cancel_generic"))
        box.setDefaultButton(QMessageBox.StandardButton.Cancel)
        if box.exec() != QMessageBox.StandardButton.Yes:
            return
        # A nested event loop in the confirmation can start a new operation.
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
        window.image_icc_profiles = list(baseline["profiles"])
        window.current_folder_path = baseline["folder"]
        window.current_scale_factor = baseline["scale"]
        window.base_scale_factor = baseline["scale"]
        window.source_px_um = baseline["source_px_um"]
        window.linear_dng_metadata = baseline.get("linear_dng_metadata")
        window.excluded_frames = set()
        window.fusion_masks = {}
        window.exposure_reference_index = None
        window.source_transforms = []
        window.unrecoverable_source_changes = []
        window.scale_bar_enabled = False
        from utils import watermark
        watermark.reset_for_new_stack(window)
        if getattr(window, "wipe_active", False):
            window.btn_wipe.setChecked(False)
        if hasattr(window, "_wipe_source_cache"):
            window._wipe_source_cache = None
        window.transform_manager.invalidate_processing_results(clear_output_view=True)
        window.label_manager.reset_labels()
        self._clear_history()
        invalidate = getattr(window, "invalidate_annotation_caches", None)
        if callable(invalidate):
            invalidate()
        window.transform_manager.reload_image_stack(initial_index=0)
        mark = getattr(window, "_mark_project_dirty", None)
        if callable(mark):
            mark()
        persist = getattr(window, "persist_settings", None)
        if callable(persist):
            persist()
        from utils import recovery
        recovery.write_snapshot(window)
        window._show_status_message(trans.t("reset_stack_done"), 5000)

    def _review_matches_stack(self, frames):
        current = self.window.raw_images
        return len(frames) == len(current) and all(
            before is after for before, after in zip(frames, current))

    def toggle_stack_review(self):
        if self._review_worker is not None:
            self._review_worker.cancel()
            self._review_status_key = "stack_review_cancelling"
            self.refresh_review_text()
            return
        frames = tuple(self.window.raw_images)
        if len(frames) < 2:
            return
        self._review_frames = frames
        self._review_results = []
        self._review_error = ""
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
        if window_unavailable(self.window):
            self._review_frames = ()
            self._review_results = []
            self._review_status_key = None
            worker.deleteLater()
            return
        if not self._review_matches_stack(worker.frames):
            self._review_status_key = "stack_review_stale"
        elif worker._cancelled:
            self._review_status_key = "stack_review_cancelled"
            self._review_notice_timer.start()
        elif worker.error is not None:
            self._review_error = worker.error
            self._review_status_key = "stack_review_error"
        else:
            self._review_frames = worker.frames
            self._review_results = worker.results or []
            self._review_status_key = ("stack_review_found" if self._review_results
                                       else "stack_review_none")
        if self._review_status_key not in ("stack_review_found", "stack_review_none"):
            self._review_frames = ()
            self._review_results = []
        worker.deleteLater()
        self.decorate_source_items()

    def _expire_review_notice(self):
        if window_unavailable(self.window):
            return
        if self._review_status_key == 'stack_review_cancelled':
            self._review_status_key = None
            self.refresh_review_text()

    def _visible_review_results(self):
        excluded = getattr(self.window, "excluded_frames", set())
        return [entry for entry in self._review_results
                if entry["index"] not in excluded
                and entry["reference_index"] not in excluded]

    def bind_source_actions(self, view):
        # Qt maps Ctrl in portable key sequences to Command on macOS. Keep
        # Ctrl+A for ordinary multi-row selection, independently of inclusion.
        def add_action(keys, callback):
            action = QAction(view)
            action.setShortcut(QKeySequence(keys))
            action.setShortcutContext(Qt.ShortcutContext.WidgetShortcut)
            action.setAutoRepeat(False)
            action.setShortcutVisibleInContextMenu(True)
            action.triggered.connect(callback)
            view.addAction(action)
            return action

        def set_all(included):
            rows = set(range(len(self.window.raw_images)))
            self._set_frame_participation(rows, included=included)

        def invert_selection():
            model = view.model()
            selected_range = QItemSelection(model.index(0, 0), model.index(view.count() - 1, 0))
            view.selectionModel().select(selected_range, QItemSelectionModel.SelectionFlag.Toggle)

        self._review_action = add_action('Ctrl+Shift+F', self.toggle_stack_review)
        self._include_all_action = add_action('Ctrl+Shift+I', lambda: set_all(True))
        self._exclude_all_action = add_action('Ctrl+Shift+X', lambda: set_all(False))
        self._invert_selection_action = add_action('Ctrl+I', invert_selection)
        self._delete_selection_action = add_action('Delete', self.delete_selected_source_images)
        self._refresh_source_actions()

    def _refresh_source_actions(self):
        busy = self._review_worker is not None
        total = len(self.window.raw_images)
        excluded = len(self.window.excluded_frames)
        self._review_action.setText(trans.t('stack_review_cancel' if busy else 'stack_review_action'))
        self._review_action.setToolTip(trans.t('stack_review_hint'))
        self._review_action.setEnabled(busy or total >= 2)
        self._include_all_action.setText(trans.t('source_include_all'))
        self._include_all_action.setEnabled(excluded > 0)
        self._exclude_all_action.setText(trans.t('source_exclude_all'))
        self._exclude_all_action.setEnabled(excluded < total)
        self._invert_selection_action.setText(trans.t('source_invert_selection'))
        self._invert_selection_action.setEnabled(total > 0)
        self._delete_selection_action.setText(trans.t('source_remove_selected'))
        self._delete_selection_action.setEnabled(total > 0)
        actions = (self._invert_selection_action, self._delete_selection_action,
                   self._include_all_action, self._exclude_all_action, self._review_action)
        lines = [trans.t('source_list_interaction_hint')]
        lines.extend(
            f'{action.shortcut().toString(QKeySequence.SequenceFormat.NativeText)}  {action.text()}'
            for action in actions)
        hint = '\n'.join(line for line in lines if line)
        self.window.source_images_label.setToolTip(hint)
        self.window.file_list.setToolTip(hint)
        self.window.file_list.setAccessibleDescription(hint)

    def refresh_review_text(self):
        if self._review_action is not None:
            self._refresh_source_actions()
        status_key = self._review_status_key
        visible = self._visible_review_results()
        if status_key in ("stack_review_found", "stack_review_none"):
            status_key = "stack_review_found" if visible else "stack_review_none"
        status = trans.t(status_key) if status_key else ""
        set_status = getattr(self.window, "_set_review_status", None)
        if set_status is not None:
            set_status(status.format(count=len(visible), error=self._review_error))

    def _invalidate_stale_review(self):
        if self._review_frames and not self._review_matches_stack(self._review_frames):
            if self._review_worker is not None:
                self._review_worker.cancel()
            self._review_frames = ()
            self._review_results = []
            self._review_status_key = "stack_review_stale"

    def _cancel_render_prewarm(self) -> None:
        self._render_prewarm_timer.stop()
        self._render_prewarm_stack = None

    def _clear_review(self):
        self._review_notice_timer.stop()
        worker = self._review_worker
        if worker is not None:
            worker.cancel()
            retired = self.__dict__.setdefault('_retiring_review_workers', set())
            retired.add(worker)
            self._review_worker = None
        self._review_frames = ()
        self._review_results = []
        self._review_status_key = None
        self._review_error = ''
        if not window_unavailable(self.window):
            self.refresh_review_text()

    # ------------------------------------------------------------------
    # UI helpers
    # ------------------------------------------------------------------
    def update_source_images_count(self) -> None:
        count = self.window.file_list.count()
        self._refresh_source_count()

    def _source_count_text(self, total: int = None) -> str:
        """Header text: plain count, or "11 of 13 participating"."""
        window = self.window
        if total is None:
            total = len(getattr(window, "raw_images", None) or [])
        try:
            included = len(window.included_indices())
        except Exception:
            included = total
        if included == total:
            return trans.t("label_source_images").format(total)
        return trans.t("label_source_images_included").format(
            included=included, total=total)

    def _refresh_source_count(self) -> None:
        label = getattr(self.window, "source_images_label", None)
        if label is not None:
            label.setText(self._source_count_text())

    def _is_non_interactive_modal_env(self) -> bool:
        """Return True when blocking confirmation modals cannot be answered by a user."""
        if os.environ.get("QT_QPA_PLATFORM", "").strip().lower() == "offscreen":
            return True
        from PyQt6.QtWidgets import QApplication
        app = QApplication.instance()
        return app is not None and app.platformName().strip().lower() == "offscreen"

    def _confirm_size_mismatch(self, text: str, informative_text: str) -> bool:
        self._last_size_mismatch_error = None
        if getattr(self, "_non_interactive_confirm", False) or self._is_non_interactive_modal_env():
            self._last_size_mismatch_error = text
            return False
        msg = QMessageBox(self.window)
        from utils.ui_utils import style_message_box
        style_message_box(msg)
        msg.setWindowTitle(trans.t("msg_size_mismatch_title"))
        msg.setText(text)
        msg.setInformativeText(informative_text)
        msg.setIcon(QMessageBox.Icon.Warning)
        msg.setStandardButtons(QMessageBox.StandardButton.Yes | QMessageBox.StandardButton.No)
        yes_btn = msg.button(QMessageBox.StandardButton.Yes)
        no_btn = msg.button(QMessageBox.StandardButton.No)
        if yes_btn:
            yes_btn.setText(trans.t("btn_continue"))
        if no_btn:
            no_btn.setText(trans.t("btn_cancel_generic"))
        msg.setStyleSheet(ui_styles.MESSAGE_BOX_STYLE)
        return msg.exec() == QMessageBox.StandardButton.Yes

    def _confirm_mixed_sizes(self, images) -> bool:
        """Frames of different sizes in one dropped file set: ask whether to
        continue (fusion needs one size; the user may resize afterwards)."""
        shapes = {(img.shape[0], img.shape[1]) for img in images}
        if len(shapes) <= 1:
            return True
        return self._confirm_size_mismatch(
            trans.t("msg_size_mismatch_stack_text"),
            trans.t("msg_size_mismatch_open_info"),
        )

    def _show_linear_profile_notice(self, metadata) -> None:
        if getattr(metadata, "profile_tags", None):
            show_message_box(self.window, trans.t("linear_raw_caption"),
                             trans.t("linear_raw_profile_hint"), "",
                             QMessageBox.Icon.Information)

    def _append_source_paths(self):
        return getattr(self.window, "image_source_paths", ()) or tuple(
            getattr(frame, "path", "") for frame in getattr(self.window, "raw_images", ()) or ())

    @staticmethod
    def _new_append_paths(paths, existing):
        from utils.path_identity import file_identity, path_key

        def identity(path):
            return file_identity(path) or path_key(path)

        # A container can contribute many rows. Probe each recorded spelling once.
        spellings = set(existing)
        seen = {identity(path) for path in spellings if path}
        unique = []
        for path in paths:
            if path in spellings:
                continue
            spellings.add(path)
            key = identity(path)
            if key not in seen:
                seen.add(key)
                unique.append(path)
        return unique, len(paths) - len(unique)

    def _show_load_issues_notice(self, worker=None, loaded_count: int = 0,
                                 skipped_drop_items: int = 0, duplicate_sources: int = 0) -> None:
        loader = (getattr(self.window, "image_loader", None)
                  if worker is not None and not getattr(worker, "video", None) else None)
        failed = int(getattr(loader, "failed_count", 0) or 0)
        skipped = int(getattr(loader, "skipped_derived_count", 0) or 0)
        if not (skipped_drop_items or duplicate_sources or failed or skipped):
            return
        notices = []
        if skipped_drop_items:
            notices.append(trans.t("msg_drop_skipped_items").format(count=skipped_drop_items))
        if duplicate_sources:
            notices.append(trans.t("msg_append_duplicate_sources").format(count=duplicate_sources))
        if failed > 0 and skipped > 0:
            notices.append(trans.t("msg_load_frames_partial").format(
                loaded=loaded_count, failed=failed, skipped=skipped))
        elif failed > 0:
            notices.append(trans.t("msg_load_frames_failed").format(
                loaded=loaded_count, failed=failed))
        elif skipped > 0:
            notices.append(trans.t("msg_load_frames_skipped_derived").format(
                loaded=loaded_count, skipped=skipped))
        status_bar = getattr(self.window, "statusBar", None)
        bar = status_bar() if callable(status_bar) else None
        if bar is not None:
            bar.showMessage(" · ".join(notices), 9000)

    def _start_load_worker(self, folder=None, video=None, filepaths=None,
                           scale=1.0, append=False, on_success=None,
                           accept_event=None, prepare_options=None, on_error=None,
                           linear_raw=False, on_finished=None, crash_restore=False,
                           non_interactive: bool = False, skipped_drop_items: int = 0,
                           required_frame_paths=(), duplicate_sources: int | None = None) -> None:
        """Run the loader on a background thread and apply results on the
        UI thread when it finishes."""
        window = self.window
        worker = getattr(self, "_load_worker", None)
        if worker is not None:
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

        def reject_start(message):
            if on_error is not None:
                on_error(message)
            else:
                show_warning_box(window, trans.t("msg_load_failed"), message)
            if on_finished is not None:
                on_finished(message)

        if append and duplicate_sources is None and (filepaths or video):
            fresh_paths, duplicate_sources = self._new_append_paths(filepaths or [video],
                                                                    self._append_source_paths())
            if not fresh_paths:
                self._show_load_issues_notice(skipped_drop_items=skipped_drop_items,
                                              duplicate_sources=duplicate_sources)
                if on_finished is not None:
                    on_finished(None)
                return
            if filepaths:
                filepaths = fresh_paths

        current_metadata = getattr(window, "linear_dng_metadata", None)
        if append and getattr(window, "raw_images", None):
            if current_metadata is not None:
                linear_raw = True
            elif linear_raw:
                reject_start(trans.t("linear_raw_mismatch"))
                return
        if linear_raw and folder and append:
            from core.image_loader import ImageStackLoader, drop_companion_jpegs, is_raw_source
            from utils.path_identity import same_path
            excluded = getattr(window, "defect_mask_path", "") if prepare_options is None else ""
            try:
                with os.scandir(folder) as entries:
                    candidates = [
                        (entry.name, entry.path)
                        for entry in entries
                        if entry.is_file()
                        and os.path.splitext(entry.name)[1].lower() in ImageStackLoader.SUPPORTED_FORMATS
                        and not (excluded and same_path(entry.path, excluded))
                    ]
                candidates = drop_companion_jpegs(candidates)
                mixed = any(not is_raw_source(entry_path) for _, entry_path in candidates)
            except OSError:
                mixed = False  # The worker reports directory errors without changing the stack.
            if mixed:
                reject_start(trans.t("linear_raw_invalid"))
                return
        if linear_raw and filepaths:
            from core.image_loader import drop_companion_jpeg_paths, is_raw_source
            filepaths = drop_companion_jpeg_paths(list(filepaths))
            if not filepaths or not all(is_raw_source(path) for path in filepaths):
                reject_start(trans.t("linear_raw_invalid"))
                return
        working_scale = scale
        if append and getattr(window, "raw_images", None):
            working_scale = float(getattr(window, "current_scale_factor", 1.0) or 1.0)
            baseline = self._stack_baseline
            scale = baseline["scale"] if baseline else working_scale
        append_target = None
        if append and getattr(window, "raw_images", None):
            append_target = (getattr(window, "source_revision", 0), window.raw_images,
                             tuple(window.raw_images), getattr(window, "current_scale_factor", 1.0),
                             getattr(window, "base_scale_factor", 1.0),
                             getattr(window, "base_images", None), self._stack_baseline,
                             getattr(window, "linear_dng_metadata", None))

        def append_target_is_current():
            if append_target is None:
                return True
            revision, raw, frames, current_scale, base_scale, base, baseline, metadata = append_target
            current = getattr(window, "raw_images", None)
            return (getattr(window, "source_revision", 0) == revision and current is raw
                    and len(current) == len(frames)
                    and all(a is b for a, b in zip(current, frames))
                    and getattr(window, "current_scale_factor", 1.0) == current_scale
                    and getattr(window, "base_scale_factor", 1.0) == base_scale
                    and getattr(window, "base_images", None) is base
                    and self._stack_baseline is baseline
                    and getattr(window, "linear_dng_metadata", None) is metadata)

        # A discarded generation never reaches the publication point.
        result_error = "CANCELLED"
        import time as _time
        load_started_at = _time.monotonic()
        is_video_load = bool(video)

        def reject_changed_append():
            nonlocal result_error
            if append_target_is_current():
                return False
            message = trans.t("msg_append_target_changed")
            result_error = message
            if on_error is not None:
                on_error(message)
            else:
                show_warning_box(window, trans.t("msg_load_failed"), message)
            return True

        folder_filter = {}
        if append and folder:
            from functools import partial
            folder_filter["filter_append_paths"] = partial(
                self._new_append_paths, existing=self._append_source_paths())

        self._load_worker = _resolve_lazy('StackLoadWorker')(
            window.image_loader, folder=folder, video=video,
            filepaths=filepaths, scale=scale,
            thread_count=getattr(window, "thread_count", 0),
            exclude_paths=([window.defect_mask_path] if prepare_options is None
                           and getattr(window, 'defect_mask_path', '') else []),
            resource_preference=getattr(window, "resource_preference", "balanced"),
            linear_raw=linear_raw,
            expected_metadata=current_metadata if append and window.raw_images else None,
            **folder_filter,
        )
        self._load_worker._load_applied = False
        self._load_accept_event = accept_event
        # Remembered so the frames just decoded can be traced back to the files
        # they came from (project files need that to round-trip).
        self._load_source = (folder, video, filepaths)
        # Load-identity token: a slow in-flight load whose result arrives
        # after the user swapped the stack (e.g. via drag-drop) is discarded
        # instead of silently replacing what they see.
        self._load_generation = getattr(self, "_load_generation", 0) + 1
        generation = self._load_generation

        def load_is_current():
            return (not window_unavailable(window)
                    and not getattr(worker, "is_cancelled", False)
                    and generation == getattr(self, "_load_generation", -1))

        # Preparing or displaying frames may run a nested Qt event loop. Keep
        # the loader busy until both its thread and its GUI transaction finish.
        result_handled = thread_finished = False
        missing = object()

        def on_thread_finished():
            nonlocal thread_finished
            thread_finished = True
            if result_handled:
                self._finish_load_worker(worker)

        def on_done(ok: bool, message: str, images, filenames) -> None:
            nonlocal result_error, result_handled
            accepted = False
            previous_window_state = None
            previous_baseline = None
            try:
                if not load_is_current():
                    return  # superseded by a newer load request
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
                        show_warning_box(window, trans.t("msg_load_failed"),
                                         trans.t("msg_load_stack_failed_text"), message)
                    if not message.startswith("CANCELLED"):
                        self._show_load_issues_notice(skipped_drop_items=skipped_drop_items,
                                                      duplicate_sources=skipped_duplicates)
                    return
                if reject_changed_append():
                    return
                if required_frame_paths:
                    loaded = set(window.image_loader.image_paths)
                    missing_path = next((path for path in required_frame_paths if path not in loaded), None)
                    if missing_path is not None:
                        result_error = trans.t("msg_recent_frame_set_unavailable")
                        if on_error is not None:
                            on_error(result_error)
                        else:
                            show_warning_box(window, trans.t("msg_load_failed"), result_error, missing_path)
                        return
                load_options = (worker.prepared_options if crash_restore else
                                self._build_load_options(images, filenames, scale))
                if append and window.raw_images and working_scale != scale:
                    from core.image_loader import UnsupportedTransparency, _has_transparency
                    if any(_has_transparency(image) for image in images):
                        raise UnsupportedTransparency("Transparent images cannot be downsampled during loading")
                    factor = working_scale / scale
                    from core.source_frames import transform_frame
                    load_options.working_images = [
                        transform_frame(image, 'resize', width=max(1, int(image.shape[1] * factor)),
                                        height=max(1, int(image.shape[0] * factor)))
                        for image in images]
                prev_non_interactive = getattr(self, "_non_interactive_confirm", False)
                self._non_interactive_confirm = bool(non_interactive)
                self._last_size_mismatch_error = None
                try:
                    mixed_ok = self._confirm_mixed_sizes(images if crash_restore else load_options.working_images)
                    if not load_is_current():
                        return
                    if reject_changed_append():
                        return
                    if not mixed_ok:
                        mismatch_err = getattr(self, "_last_size_mismatch_error", None)
                        self._last_size_mismatch_error = None
                        result_error = mismatch_err or "CANCELLED"
                        if on_error is not None:
                            on_error(result_error)
                        return
                    append_ok = not append or self._confirm_append_dimensions(load_options.working_images)
                    if not load_is_current():
                        return
                    if reject_changed_append():
                        return
                    if not append_ok:
                        mismatch_err = getattr(self, "_last_size_mismatch_error", None)
                        self._last_size_mismatch_error = None
                        result_error = mismatch_err or "CANCELLED"
                        if on_error is not None:
                            on_error(result_error)
                        return
                finally:
                    self._non_interactive_confirm = prev_non_interactive
                if prepare_options is not None and not crash_restore:
                    load_options = prepare_options(load_options)
                if not load_is_current():
                    return
                if reject_changed_append():
                    return
                if crash_restore:
                    # Cancellation applies to decode and replay, before Qt
                    # publishes the stack and applies the project settings.
                    self._load_cancel_button.setEnabled(False)
                from utils import watermark
                state_fields = ("current_folder_path", "source_px_um", "linear_dng_metadata",
                                "base_images", "raw_images", "image_filenames", "image_source_paths",
                                "image_source_exifs", "image_icc_profiles", "current_scale_factor", "base_scale_factor",
                                "excluded_frames", "source_transforms", "unrecoverable_source_changes",
                                "exposure_reference_index",
                                *(attr for attr, _ in watermark.ATTRS.values()),
                                *(attr for attr, _ in watermark.SCOPE_ATTRS.values()),
                                *watermark.TARGET_CONFIG_ATTRS.values(), watermark.STACK_LINEAGE_ATTR)
                # Rotating the lineage is what isolates the replaced stack's
                # outputs; a rolled-back load must restore the old one.
                watermark.stack_lineage(window)
                previous_window_state = {name: getattr(window, name, missing)
                                         for name in state_fields}
                previous_baseline = self._stack_baseline
                load_folder = folder or (os.path.dirname(video) if video else
                                        os.path.dirname(filepaths[0]) if filepaths else "")
                if not append or not window.raw_images:
                    window.current_folder_path = load_folder
                metadata = getattr(window.image_loader, "px_size_um", None) if not video else None
                if not append or not window.raw_images:
                    window.source_px_um = metadata / scale if metadata else None
                else:
                    incoming_px = metadata / working_scale if metadata else None
                    if getattr(window, "source_px_um", None) != incoming_px:
                        window.source_px_um = None
                    baseline = self._stack_baseline
                    if baseline and baseline["source_px_um"] != (metadata / scale if metadata else None):
                        self._stack_baseline = {**baseline, "source_px_um": None}
                if not append or not window.raw_images:
                    window.linear_dng_metadata = worker.linear_dng_metadata
                if not append:
                    # First paint runs inside _apply_load_options. A watermark
                    # validated for the outgoing stack may fail on the incoming
                    # canvas and open a modal before the load can finish.
                    watermark.reset_for_new_stack(window)
                    invalidate = getattr(window, "invalidate_annotation_caches", None)
                    if callable(invalidate):
                        invalidate()
                self._apply_load_options(load_options, append=append,
                                         profile_map=getattr(worker, "source_icc_profiles", ()))
                if not append:
                    history = getattr(window, "output_list", None)
                    if history is not None:
                        history.setCurrentRow(-1)
                    # A project load restores its own settings in on_success.
                    persist = getattr(window, "persist_settings", None)
                    if callable(persist):
                        try:
                            persist()
                        except Exception:
                            pass
                    # Update history metadata without repainting the old result
                    # the stack replacement just cleared from the result view.
                    refresh = getattr(getattr(window, "output_manager", None),
                                      "refresh_annotation_export_state", None)
                    if callable(refresh):
                        try:
                            refresh()
                        except Exception:
                            pass
                accepted = True
                worker._load_stack = window.raw_images
                worker._load_revision = getattr(window, "source_revision", 0)
                if on_success is not None:
                    on_success()
                self._remember_last_stack(folder, video, appended=append_target is not None)
                # Exports inherit the source metadata from now on
                from utils.image_utils import set_source_exif
                set_source_exif(getattr(window.image_loader, "source_exif", b""))

                # Recovery already has a validated snapshot of this exact
                # session. Avoid probing its sources again on the GUI thread.
                if not crash_restore:
                    from utils import recovery
                    recovery.write_snapshot(window)
                self._show_linear_profile_notice(getattr(window, "linear_dng_metadata", None))
                if load_is_current():
                    self._show_load_issues_notice(worker, len(images), skipped_drop_items,
                                                  skipped_duplicates)
                worker._load_applied = load_is_current()
            except Exception as exc:  # pylint: disable=broad-except
                result_error = str(exc) or "Load failed"
                if not accepted and previous_window_state is not None:
                    for name, value in previous_window_state.items():
                        if value is not missing:
                            setattr(window, name, value)
                        elif hasattr(window, name):
                            delattr(window, name)
                    self._stack_baseline = previous_baseline
                    persist = getattr(window, "persist_settings", None)
                    if callable(persist):
                        try:
                            persist()
                        except Exception:
                            pass
                if on_error is not None:
                    on_error(str(exc))
                    return
                show_message_box(
                    window,
                    trans.t("msg_load_error"),
                    trans.t("msg_load_stack_error_text"),
                    f"Error: {str(exc)}",
                    QMessageBox.Icon.Critical,
                )
            finally:
                if ok and not accepted:
                    restore = getattr(worker, "restore_loader_state", None)
                    if restore is not None:
                        restore(images)
                if accepted:
                    previous_state = getattr(worker, "_previous_loader_state", None)
                    if previous_state is not None:
                        previous_state.clear()
                if on_finished is not None:
                    on_finished(None if worker._load_applied else result_error)
                if not crash_restore and result_error is not None:
                    from utils.feature_telemetry import (
                        is_feature_telemetry_enabled,
                        profile_stack_inputs,
                        record_feature_event,
                    )
                    if is_feature_telemetry_enabled():
                        dur_ms = int(round((_time.monotonic() - load_started_at) * 1000))
                        was_cancelled = (
                            getattr(worker, "is_cancelled", False)
                            or str(result_error or "").startswith("CANCELLED")
                        )
                        if accepted:
                            profile = profile_stack_inputs(
                                frames=images,
                                paths=filepaths,
                                is_video=is_video_load,
                            )
                            record_feature_event(
                                feature="import",
                                outcome="success",
                                source="gui",
                                duration_ms=dur_ms,
                                **profile,
                            )
                        elif was_cancelled:
                            record_feature_event(
                                feature="import",
                                outcome="cancelled",
                                source="gui",
                                input_format="video" if is_video_load else "unknown",
                                duration_ms=dur_ms,
                            )
                        else:
                            record_feature_event(
                                feature="import",
                                outcome="failed",
                                source="gui",
                                input_format="video" if is_video_load else "unknown",
                                duration_ms=dur_ms,
                                error_code=result_error,
                            )
                result_handled = True
                if thread_finished:
                    self._finish_load_worker(worker)

        worker = self._load_worker
        if crash_restore:
            worker.prepare_result = lambda images, names: prepare_options(
                self._build_load_options(images, names, scale), lambda: worker.is_cancelled)
            worker.preparing.connect(self._show_restore_progress)
        worker.progress.connect(self._on_load_progress)
        worker.finished_load.connect(on_done)
        worker.finished.connect(on_thread_finished)
        self._show_load_status()
        worker.start()

    def _wants_v4_cuda(self):
        combo = getattr(self.window, 'combo_fusion', None)
        return (getattr(self.window, 'use_gpu', False) and combo is not None
                and combo.currentData() == 'stackmffv4')

    def schedule_v4_prewarm(self) -> None:
        window = self.window
        if not window_unavailable(window) and self._wants_v4_cuda() and len(window.raw_images) >= 2:
            self._schedule_render_prewarm(window.raw_images, window.source_revision)

    def _schedule_render_prewarm(self, stack, revision):
        if (os.environ.get('QT_QPA_PLATFORM') == 'offscreen'
                or os.environ.get('OPENFOCUS_DISABLE_PERSISTENT_RENDER_WORKER')):
            return
        self._render_prewarm_stack = (getattr(self, '_load_generation', 0), id(stack), revision)
        self._render_prewarm_timer.start()

    def _start_render_prewarm(self) -> None:
        window = self.window
        stack = self._render_prewarm_stack
        self._render_prewarm_stack = None
        if window_unavailable(window):
            return
        if (os.environ.get("QT_QPA_PLATFORM") == "offscreen"
                or os.environ.get("OPENFOCUS_DISABLE_PERSISTENT_RENDER_WORKER")):
            return
        render = getattr(window, "render_manager", None)
        if (render is None or getattr(render, "_closing", False) or self._reset_busy()
                or getattr(render, "_pending_storage", None) is not None):
            return
        if stack != (getattr(self, "_load_generation", 0), id(window.raw_images),
                     getattr(window, "source_revision", 0)):
            return
        from core.render_process import prewarm_persistent_worker
        prewarm_persistent_worker(warm_v4_cuda=self._wants_v4_cuda())

    def _finish_load_worker(self, worker) -> None:
        if self._load_worker is worker:
            self._load_worker = None
            for name in ("_load_cancel_button", "_load_status_label", "_load_progress_bar"):
                widget = getattr(self, name, None)
                if widget is not None:
                    widget.hide()
            self._start_queued_render(worker)
            notify_queue = getattr(getattr(self.window, 'render_manager', None), '_notify_queue_idle', None)
            if notify_queue is not None:
                notify_queue()
            if getattr(worker, '_load_applied', False):
                self._schedule_render_prewarm(worker._load_stack, worker._load_revision)
        worker.deleteLater()

    def _start_queued_render(self, worker) -> None:
        """Start the render the user asked for while this load was running."""
        render = getattr(self.window, "render_manager", None)
        request = getattr(render, "_render_after_load", None) if render is not None else None
        if request is None:
            return
        try:
            ready = (request.get("load_worker") is worker
                     and request.get("load_generation") == getattr(self, "_load_generation", 0)
                     and bool(getattr(worker, "_load_applied", False))
                     and not getattr(worker, "is_cancelled", False)
                     and getattr(worker, "_load_stack", None) is self.window.raw_images
                     and getattr(worker, "_load_revision", None) == getattr(self.window, "source_revision", 0)
                     and len(self.window.effective_stack()[0]) >= 2)
        except Exception:
            ready = False
        if request.get("compare", False) and not getattr(render, "_compare_mode", False):
            ready = False
        if ready:
            from PyQt6.QtCore import QTimer
            source_ref = self.window.raw_images
            revision = getattr(self.window, "source_revision", 0)
            included = list(self.window.effective_stack()[2])

            def start():
                # Keep the request cancellable until this event-loop turn;
                # replacing the stack or starting a new load invalidates it.
                if render._render_after_load is not request:
                    return
                render._render_after_load = None
                try:
                    if window_unavailable(self.window):
                        return
                    render._hide_progress_bar()
                    render.refresh_action_labels()
                    current = (getattr(self, "_load_worker", None) is None
                               and request["load_generation"] == getattr(self, "_load_generation", 0)
                               and self.window.raw_images is source_ref
                               and getattr(self.window, "source_revision", 0) == revision
                               and list(self.window.effective_stack()[2]) == included)
                    compare = request.get("compare", False)
                    if compare:
                        current = (current and render._compare_mode
                                   and request["compare_token"] is render._compare_token
                                   and not render._stack_changed_since(render._compare_context))
                    if not current:
                        if compare and request["compare_token"] is render._compare_token:
                            render._abort_compare_run()
                        render.last_state = 'cancelled'
                        self.window.statusBar().showMessage(trans.t("msg_render_queue_cancelled"), 5000)
                        return
                    render.start_render(force_algorithm=request.get("force_algorithm"),
                                        preview=request["preview"])
                finally:
                    notify_queue = getattr(render, '_notify_queue_idle', None)
                    if notify_queue is not None:
                        notify_queue()

            QTimer.singleShot(0, start)
            render.refresh_action_labels()
        else:
            render._render_after_load = None
            render.last_state = 'cancelled'
            render._hide_progress_bar()
            render.refresh_action_labels()
            if request.get("compare", False):
                render._abort_compare_run()
            self.window.statusBar().showMessage(trans.t("msg_render_queue_cancelled"), 5000)

    def _show_load_status(self) -> None:
        from PyQt6.QtWidgets import QPushButton, QLabel, QProgressBar
        from ui.progress import show_waiting
        window = self.window
        button = getattr(self, "_load_cancel_button", None)
        if button is None:
            self._load_status_label = QLabel()
            self._load_progress_bar = QProgressBar()
            self._load_progress_bar.setMaximumWidth(140)
            self._load_progress_bar.setFormat("%p%")
            window.statusBar().add_activity(self._load_status_label)
            window.statusBar().add_activity(self._load_progress_bar)
            button = QPushButton(trans.t("btn_cancel_generic"))
            button.clicked.connect(self.cancel_load)
            window.statusBar().add_activity(button)
            self._load_cancel_button = button
        show_waiting(self._load_progress_bar)
        button.setEnabled(True)
        button.show()
        self._load_status_label.setText(trans.t("msg_loading_stack"))
        self._load_status_label.show()
        self._load_progress_bar.show()

    def _show_restore_progress(self) -> None:
        worker = self.sender()
        if worker is not None and worker is getattr(self, '_load_worker', None) and not worker.is_cancelled:
            from ui.progress import show_waiting
            self._load_status_label.setText(trans.t('update_restore_running'))
            show_waiting(self._load_progress_bar)

    def _on_load_progress(self, done: int, total: int) -> None:
        worker = self.sender()
        if (worker is None or worker is not getattr(self, "_load_worker", None)
                or worker.is_cancelled):
            return
        text = trans.t("msg_loading_stack")
        if total > 0:
            total = max(total, done)
            self._load_progress_bar.setRange(0, total)
            self._load_progress_bar.setValue(done)
            text = f"{text} ({done}/{total})"
        else:
            from ui.progress import show_waiting
            show_waiting(self._load_progress_bar)
            text = f"{text} ({done})"
        self._load_status_label.setText(text)

    def cancel_load(self) -> None:
        worker = getattr(self, "_load_worker", None)
        if worker is not None:
            worker.request_cancel()
            self._load_cancel_button.setEnabled(False)
            self._load_status_label.setText(trans.t("depth_cancelling"))

    def _remember_last_stack(self, folder, video, *, appended) -> None:
        from core.image_loader import ImageStackLoader
        from utils.settings_store import get_settings, LAST_STACK_KEY

        window = self.window
        if not appended and (folder or video):
            source = {"kind": "folder" if folder else "video", "path": os.path.abspath(folder or video)}
        else:
            # Each page of a multipage file records the same source path.
            paths = [path for path, _ in groupby(window.image_source_paths)]
            if not paths or not all(paths) or any(
                    os.path.splitext(path)[1].lower() in ImageStackLoader.SUPPORTED_VIDEO_FORMATS
                    for path in paths):
                return  # The usual loaders cannot replay a mixed video and image stack.
            source = {"kind": "frames", "paths": paths}
        get_settings().setValue(LAST_STACK_KEY, {
            **source,
            "scale": window.current_scale_factor,
            "linear_raw": getattr(window, "linear_dng_metadata", None) is not None,
        })

    def restore_last_stack(self, *, manual=False) -> None:
        """Replay the saved import without opening its mode or scale pickers."""
        from utils.settings_store import load_last_stack

        window = self.window

        def busy():
            render = getattr(window, "render_manager", None)
            queue = getattr(window, "render_queue", None)
            return (self._reset_busy() or self._render_blocks_load()
                    or getattr(render, "_render_pending", False)
                    or (queue is not None and queue.is_running()))

        if (window_unavailable(window) or getattr(window, "_close_confirmation_active", False)
                or (not manual and (getattr(window, "raw_images", None)
                                    or getattr(window, "_project_dirty", False)
                                    or QApplication.activeModalWidget() is not None))):
            return
        snapshot = load_last_stack()
        if not snapshot:
            return
        if busy():
            if manual:
                window.statusBar().showMessage(trans.t("msg_restore_last_stack_busy"), 5000)
            return
        kind = snapshot["kind"]
        paths = snapshot.get("paths", ())
        if kind == "frames":
            missing = next((path for path in paths if not os.path.isfile(path)), None)
            source = {"filepaths": paths, "required_frame_paths": paths}
        else:
            path = snapshot["path"]
            exists = os.path.isdir if kind == "folder" else os.path.isfile
            missing = None if exists(path) else path
            source = {kind: path}
        if missing is not None:
            if manual:
                message = "msg_recent_frame_set_unavailable" if paths else "msg_recent_missing_text"
                show_warning_box(window, trans.t("msg_recent_missing_title"), trans.t(message), missing)
            return
        if manual and (not window._confirm_discard_project_changes("msg_discard_unsaved_project_restore")
                       or window_unavailable(window) or busy()):
            return
        fallback_scale = getattr(window, "load_scale_default", 1.0)
        scale = snapshot.get("scale", fallback_scale)
        if not isinstance(scale, (float, int)) or not math.isfinite(scale) or scale <= 0:
            scale = fallback_scale

        def log_startup_failure(message):
            logging.getLogger(__name__).debug("Startup stack restore: %s", message)

        self._start_load_worker(**source, scale=scale, linear_raw=snapshot.get("linear_raw") is True,
                                non_interactive=not manual, on_error=None if manual else log_startup_failure)

    def _ask_load_scale(self, *, paths=(), folder=None, video=None, linear_raw=False):
        """Loading scale for a new import, or None if the user cancelled.

        The scale prompt used to appear before *every* load; users who always
        load at full size can now tick "don't ask again" (re-enable under
        Settings), after which their last choice is applied silently."""
        window = self.window
        if not getattr(window, "ask_load_scale", True):
            return float(getattr(window, "load_scale_default", 1.0) or 1.0)
        current_scale = getattr(window, "current_scale_factor", 1.0)
        dlg = _resolve_lazy('DownsampleDialog')(window, initial_scale=current_scale,
                               show_dont_ask=True, source_paths=paths,
                               source_folder=folder, source_video=video,
                               linear_raw=linear_raw)
        if not dlg.exec():
            return None
        scale = dlg.get_scale_factor()
        window.load_scale_default = scale
        dont_ask = getattr(dlg, "dont_ask_again", None)
        if callable(dont_ask) and dont_ask():
            window.ask_load_scale = False
        persist = getattr(window, "persist_settings", None)
        if callable(persist):
            persist()
        return scale

    def _choose_raw_import_mode(self, paths, append=False):
        """Return the import mode, or None when the user cancels."""
        if append and getattr(self.window, "raw_images", None):
            return getattr(self.window, "linear_dng_metadata", None) is not None
        from core.image_loader import drop_companion_jpeg_paths, is_raw_source
        filtered = drop_companion_jpeg_paths(list(paths)) if paths else []
        if not filtered or not all(is_raw_source(path) for path in filtered):
            return False
        from utils.ui_utils import style_message_box
        box = QMessageBox(self.window)
        style_message_box(box)
        box.setWindowTitle(trans.t("raw_import_mode_title"))
        box.setText(trans.t("raw_import_mode_prompt"))
        box.setInformativeText(trans.t("raw_import_mode_explanation"))
        box.setIcon(QMessageBox.Icon.Question)
        linear = box.addButton(trans.t("raw_import_mode_linear"), QMessageBox.ButtonRole.AcceptRole)
        standard = box.addButton(trans.t("raw_import_mode_standard"), QMessageBox.ButtonRole.ActionRole)
        cancel = box.addButton(trans.t("btn_cancel_generic"), QMessageBox.ButtonRole.RejectRole)
        box.setDefaultButton(cancel)
        box.exec()
        if box.clickedButton() is linear:
            return True
        if box.clickedButton() is standard:
            return False
        return None

    def _folder_import_paths(self, folder, *, strict=False):
        """Match the ordinary folder loader's supported and excluded sources."""
        try:
            paths, _ = self._scan_stack_folder(folder)
            return paths
        except OSError:
            if strict:
                raise
            return []  # Let the worker report inaccessible folders.

    def _scan_stack_folder(self, folder, *, inspect_subfolders=False):
        from core.image_loader import ImageStackLoader, drop_companion_jpegs
        from utils.path_identity import same_path
        loader = ImageStackLoader()
        excluded = getattr(self.window, "defect_mask_path", "")
        files = []
        has_subfolder = False
        with os.scandir(folder) as entries:
            for entry in entries:
                if os.path.splitext(entry.name)[1].lower() in loader.SUPPORTED_FORMATS and entry.is_file():
                    if not (excluded and same_path(entry.path, excluded)):
                        files.append((entry.name, entry.path))
                elif inspect_subfolders and not has_subfolder:
                    has_subfolder = entry.is_dir()
        paths = [path for _, path in drop_companion_jpegs(loader._drop_derived_aligned_copies(files))]
        return paths, has_subfolder

    def load_image_stack(self, folder_path: str, append: bool = False, *, folder_paths=None) -> None:
        window = self.window
        from utils.logging_setup import log_action
        log_action("load_stack", folder=folder_path, append=append)

        # 同一文件夹再次导入按"重新加载"处理：追加只会得到帧数翻倍的
        # 重复栈（恢复会话后再导入、拖同一文件夹两次都触发过）
        current_folder = getattr(window, "current_folder_path", "") or ""
        same_folder = bool(current_folder) and (
            os.path.normcase(os.path.abspath(folder_path))
            == os.path.normcase(os.path.abspath(current_folder))
        )
        if same_folder and getattr(window, "linear_dng_metadata", None) is not None:
            linear_raw = True
        else:
            # Appending to a stack inherits its import mode regardless of the folder contents.
            if append and getattr(window, 'raw_images', None):
                paths = ()
            else:
                paths = self._folder_import_paths(folder_path) if folder_paths is None else folder_paths
            if self._offer_ome_import(paths):
                return
            linear_raw = self._choose_raw_import_mode(paths, append=append)
        if linear_raw is None:
            return
        if append and same_folder:
            append = False

        scale_factor = self._ask_load_scale(folder=folder_path, linear_raw=linear_raw)
        if scale_factor is None:
            return

        # Decode on a background thread so the window stays responsive on
        # large stacks; the continuation runs on the UI thread via the signal.
        self._start_load_worker(
            folder=folder_path, scale=scale_factor, append=append, linear_raw=linear_raw,
            on_success=lambda: window.add_recent_file(folder_path) if hasattr(window, "add_recent_file") else None,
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
        if scale_factor is None:
            return
        if append and self._append_prompt_target_changed(source_revision):
            return

        self._start_load_worker(
            video=video_path, scale=scale_factor, append=append, duplicate_sources=0,
            on_success=lambda: window.add_recent_file(video_path) if hasattr(window, "add_recent_file") else None,
        )

    def _scan_stack_selection(self, folder):
        try:
            return self._scan_stack_folder(folder, inspect_subfolders=True)
        except OSError:
            return None, False  # Let the existing folder loader report inaccessible folders.

    def prompt_and_load_stack(self) -> None:
        from utils.settings_store import get_last_dialog_dir, set_last_dialog_dir
        window = self.window
        title = trans.t("single_stack_folder_title")
        dialog = _StackFolderPicker.for_directories(window, title, get_last_dialog_dir())
        qt_picker = isinstance(dialog, _StackFolderPicker)
        if qt_picker:
            dialog.show_folder_summary(self._scan_stack_selection)
        try:
            if dialog.exec() != QDialog.DialogCode.Accepted:
                return
            selected = dialog.selectedFiles()
            if not selected:
                return
            folder = selected[0]
            set_last_dialog_dir(folder)
            if qt_picker:
                paths = dialog.import_paths
            else:
                paths, has_subfolder = self._scan_stack_selection(folder)
                if paths == [] and has_subfolder:
                    show_message_box(window, title,
                                     trans.t("single_stack_folder_count").format(count=0),
                                     trans.t("single_stack_folder_nested"), QMessageBox.Icon.Information)
                    return
            self.load_image_stack(folder, folder_paths=paths)
        finally:
            if qt_picker:
                dialog.deleteLater()

    def _offer_ome_import(self, paths, *, skipped_drop_items: int = 0,
                          duplicate_sources: int = 0) -> bool:
        """Route OME file opens to the same confirmation screen as OME batch jobs."""
        from core.ome_tiff import OME_TIFF_SUFFIXES, is_ome_tiff

        tiffs = [path for path in paths if os.path.splitext(path)[1].lower() in OME_TIFF_SUFFIXES]
        if not tiffs:
            return False
        from utils.frame_pixels import run_pixel_worker

        ome_paths = run_pixel_worker(self.window, trans.t('batch_ome_reading'), lambda: [
            path for path in tiffs
            if os.path.splitext(path)[0].lower().endswith('.ome') or is_ome_tiff(path)
        ])
        if not ome_paths:
            return False
        if len(ome_paths) != len(paths):
            show_warning_box(self.window, trans.t('msg_warning'), trans.t('ome_open_separately'))
            return True

        from dialogs import BatchProcessingDialog

        dialog = BatchProcessingDialog(self.window)
        try:
            dialog.preload_ome_tiffs(ome_paths, focused=True)
            if dialog.exec() == QDialog.DialogCode.Accepted:
                self.window._start_batch_from_dialog(dialog)
                self._show_load_issues_notice(skipped_drop_items=skipped_drop_items,
                                              duplicate_sources=duplicate_sources)
                return True
            return not dialog.ome_open_as_regular
        finally:
            dialog.deleteLater()

    def prompt_and_load_frames(self) -> None:
        """Select image files and load them together as a new stack."""
        from core.image_loader import ImageStackLoader
        from core.ome_tiff import OME_TIFF_SUFFIXES
        from utils.settings_store import get_last_dialog_dir, set_last_dialog_dir
        from utils.sorting import natural_sort_key

        from utils.settings_store import get_settings

        filters = open_frames_filters(trans.t("action_open_frames"),
                                      ImageStackLoader.SUPPORTED_FORMATS | OME_TIFF_SUFFIXES)
        remembered = str(get_settings().value(OPEN_FRAMES_FILTER_KEY, "") or "")
        paths, chosen = FileDialog.getOpenFileNames(
            self.window, trans.t("action_open_frames"), get_last_dialog_dir(),
            ";;".join(filters), remembered if remembered in filters else "",
            FileDialog.Option.HideNameFilterDetails,
        )
        if not paths:
            return
        set_last_dialog_dir(paths[0])
        if chosen in filters:
            get_settings().setValue(OPEN_FRAMES_FILTER_KEY, chosen)
        self.load_frame_files(sorted(paths, key=lambda path: natural_sort_key(os.path.basename(path))))

    def load_frame_files(self, paths: list[str], *, linear_raw: bool | None = None) -> None:
        """Open explicit files as a new stack, reusing the saved mode when supplied."""
        from utils.settings_store import add_recent_frame_set

        replay = linear_raw is not None
        if replay:
            missing = next((path for path in paths if not os.path.isfile(path)), None)
            if missing is not None:
                show_warning_box(self.window, trans.t("msg_recent_missing_title"),
                                 trans.t("msg_recent_frame_set_unavailable"), missing)
                return
        else:
            if self._offer_ome_import(paths):
                return
            linear_raw = self._choose_raw_import_mode(paths, append=False)
            if linear_raw is None:
                return
        scale = self._ask_load_scale(paths=paths, linear_raw=linear_raw)
        if scale is None:
            return

        def remember_frames():
            if replay:
                add_recent_frame_set(self.window, paths, linear_raw=linear_raw)
                return
            # The loader can skip invalid sources or RAW companion JPEGs.
            # Keep the original file order, with each multipage file as one input.
            loaded = set(self.window.image_source_paths)
            add_recent_frame_set(self.window, (path for path in paths if path in loaded), linear_raw=linear_raw)

        self._start_load_worker(filepaths=paths, scale=scale, append=False, linear_raw=linear_raw,
                                on_success=remember_frames, required_frame_paths=paths if replay else ())

    def prompt_and_load_video(self) -> None:
        """Open a file dialog to select a video file and load it as image stack."""
        from core.image_loader import ImageStackLoader
        from utils.settings_store import get_last_dialog_dir, get_settings, set_last_dialog_dir

        filters = {
            "video": _name_filter(trans.t("open_video_files_filter"),
                                  sorted(ImageStackLoader.SUPPORTED_VIDEO_FORMATS)),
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
        if _is_output_list_drag(event):
            return False
        if not event.mimeData().hasUrls():
            return False

        urls = event.mimeData().urls()
        if not urls:
            return False

        # Accept if single directory, or one-or-more files
        # We will further validate on drop
        return True

    def handle_drop_event(self, event: QDropEvent) -> None:
        if _is_output_list_drag(event):
            event.ignore()
            return
        urls = event.mimeData().urls()
        if not urls:
            return
        paths = [u.toLocalFile() for u in urls]
        from core.app import dispatch_project_open
        if dispatch_project_open(self.window, paths):
            event.acceptProposedAction()
            return

        # If a single directory was dropped, ask user how to import
        if len(paths) == 1 and os.path.isdir(paths[0]):
            from dialogs import FolderImportDialog
            dialog = FolderImportDialog(paths[0], self.window)
            if dialog.exec() == QDialog.DialogCode.Accepted:
                if dialog.is_single_stack():
                    self.load_image_stack(paths[0], append=True)
                    event.acceptProposedAction()
                else:
                    # 多组图像栈 - 先弹出下采样设置
                    scale = self._ask_load_scale(folder=paths[0])
                    if scale is None:
                        event.ignore()
                        return

                    # 打开批处理对话框并预加载文件夹
                    self.window.show_batch_processing_dialog(preload_folder_paths=[paths[0]], scale_factor=scale)
                    event.acceptProposedAction()
            else:
                event.ignore()
            return

        # If multiple directories and/or video files were dropped, open batch dialog
        from core.video_import import is_video_file
        if len(paths) > 1 and all(
            os.path.isdir(p) or (os.path.isfile(p) and is_video_file(p))
            for p in paths
        ):
            first = paths[0]
            scale = (
                self._ask_load_scale(video=first)
                if os.path.isfile(first) and is_video_file(first)
                else self._ask_load_scale(folder=first)
            )
            if scale is None:
                event.ignore()
                return

            self.window.show_batch_processing_dialog(preload_folder_paths=paths, scale_factor=scale)
            event.acceptProposedAction()
            return

        # Check if a single video file was dropped
        from core.image_loader import ImageStackLoader
        if len(paths) == 1 and os.path.isfile(paths[0]):
            ext = os.path.splitext(paths[0])[1].lower()
            if (ext in ImageStackLoader.SUPPORTED_VIDEO_FORMATS
                    and getattr(self.window, "linear_dng_metadata", None) is None):
                self.load_video_stack(paths[0], append=True)
                event.acceptProposedAction()
                return

        # Otherwise treat dropped items as a list of files
        filepaths = [p for p in paths if os.path.isfile(p)]
        if not filepaths:
            show_warning_box(self.window, trans.t("msg_warning"), trans.t("msg_drop_no_valid_files_text"))
            event.ignore()
            return

        # Filter by supported image extensions (use ImageStackLoader.SUPPORTED_FORMATS)
        from core.ome_tiff import OME_TIFF_SUFFIXES

        supported = ImageStackLoader.SUPPORTED_FORMATS | OME_TIFF_SUFFIXES
        valid_paths = []
        for p in filepaths:
            ext = os.path.splitext(p)[1].lower()
            if ext in supported:
                valid_paths.append(p)

        if not valid_paths:
            show_warning_box(self.window, trans.t("msg_warning"), trans.t("msg_drop_no_supported_images_text"))
            event.ignore()
            return
        skipped_drop_items = len(paths) - len(valid_paths)

        try:
            invalid_linear_drop = False
            if getattr(self.window, 'linear_dng_metadata', None) is not None:
                from core.image_loader import is_raw_source
                invalid_linear_drop = (len(filepaths) != len(paths)
                                       or any(not is_raw_source(path) for path in paths))
            if self._load_appended_image_files(valid_paths, skipped_drop_items=skipped_drop_items,
                                               invalid_linear_drop=invalid_linear_drop):
                event.acceptProposedAction()
            else:
                event.ignore()
        except Exception as exc:  # pylint: disable=broad-except
            show_message_box(
                self.window,
                trans.t("msg_load_error"),
                trans.t("msg_load_dropped_error_text"),
                f"Error: {str(exc)}",
                QMessageBox.Icon.Critical,
            )
            event.ignore()

    def _build_load_options(
        self,
        full_res_images: list[Any],
        filenames: list[str],
        scale_factor: float,
    ) -> LoadOptions:
        # Sources retain paths and bounded previews rather than original pixel
        # arrays. Share those immutable frames across base/working stacks, while
        # keeping separate lists so delete/reorder cannot mutate both at once.
        source_exifs = list(getattr(self.window.image_loader, "source_exifs", ()) or ())
        if len(source_exifs) != len(full_res_images):
            source_exifs = [b""] * len(full_res_images)
        profiles = list(getattr(self.window.image_loader, "source_icc_profiles", ()) or ())
        if len(profiles) != len(full_res_images):
            profiles = [b""] * len(full_res_images)
        return LoadOptions(
            scale_factor=scale_factor,
            filenames=list(filenames),
            base_images=list(full_res_images),
            working_images=list(full_res_images),
            source_exifs=source_exifs,
            source_icc_profiles=profiles,
        )

    def _source_paths_for(self, filenames: list[str]) -> list[str]:
        """Full path of every freshly loaded frame, aligned with `filenames`.

        Empty when the origin cannot be mapped back to files (video stacks
        decode to synthetic frame names that have no file on disk).
        """
        recorded = list(getattr(getattr(self.window, "image_loader", None), "image_paths", []) or [])
        if len(recorded) == len(filenames):
            return recorded
        folder, video, filepaths = getattr(self, "_load_source", (None, None, None))
        if video:
            return [video] * len(filenames)
        if folder:
            from utils.project_file import _multipage_container_for
            return [_multipage_container_for(name, folder) or os.path.join(folder, name)
                    for name in filenames]
        if filepaths and len(filepaths) == len(filenames):
            return list(filepaths)
        return []

    def _apply_load_options(self, options: LoadOptions, append: bool = False,
                            profile_map=None) -> None:
        window = self.window
        paths = self._source_paths_for(options.filenames)
        previous_paths = list(getattr(window, "image_source_paths", None) or [])
        previous_count = len(window.image_filenames or [])
        option_profiles = getattr(options, "source_icc_profiles", None)
        if option_profiles is not None:
            profile_map = option_profiles
        elif profile_map is None:
            profile_map = getattr(getattr(window, "image_loader", None), "source_icc_profiles", ())
        profiles = list(profile_map or ())
        if len(profiles) != len(options.working_images):
            profiles = [b""] * len(options.working_images)
        exifs = list(getattr(options, "source_exifs", ()) or ())
        if len(exifs) != len(options.working_images):
            exifs = [b""] * len(options.working_images)
        previous_profiles = list(getattr(window, "image_icc_profiles", ()) or ())
        if len(previous_profiles) != len(window.raw_images or []):
            previous_profiles = [b""] * len(window.raw_images or [])
        previous_exifs = list(getattr(window, "image_source_exifs", ()) or ())
        if len(previous_exifs) != len(window.raw_images or []):
            previous_exifs = [b""] * len(window.raw_images or [])
        if (not append or not window.raw_images) and hasattr(options, "source_px_um"):
            window.source_px_um = options.source_px_um
        reset_scale = getattr(options, "reset_scale_factor", None) or options.scale_factor
        source_px_um = getattr(window, "source_px_um", None)
        reset_px_um = (source_px_um * options.scale_factor / reset_scale
                       if source_px_um is not None else None)

        if append and window.raw_images:
            if getattr(window, "source_transforms", None):
                window.unrecoverable_source_changes = list(dict.fromkeys(
                    list(getattr(window, "unrecoverable_source_changes", [])) + [
                        "Frames appended after source transformations"]))
            window.base_images = list(window.raw_images) + list(options.working_images)
            window.base_scale_factor = window.current_scale_factor
            window.raw_images = (window.raw_images or []) + options.working_images
            window.image_icc_profiles = previous_profiles + profiles
            window.image_source_exifs = (previous_exifs + exifs
                                         if len(exifs) == len(options.working_images)
                                         else [])
            window.image_filenames = (window.image_filenames or []) + options.filenames
            # Keep the paths aligned with the names; anything else is better
            # dropped than left pointing at the wrong frame.
            window.image_source_paths = (
                previous_paths + paths
                if paths and len(previous_paths) == previous_count
                else []
            )
            initial_index = window.current_display_index if window.current_display_index >= 0 else 0
            baseline = self._stack_baseline
            if baseline is not None:
                self._stack_baseline = {
                    **baseline,
                    "images": baseline["images"] + list(getattr(options, "reset_images", options.base_images)),
                    "filenames": baseline["filenames"] + list(options.filenames),
                    "profiles": baseline["profiles"] + profiles,
                    "exifs": baseline.get("exifs", []) + exifs,
                    "paths": (baseline["paths"] + paths
                              if len(baseline["paths"]) == len(baseline["images"])
                              and len(paths) == len(options.filenames) else []),
                }
        else:
            window.base_images = options.base_images
            window.current_scale_factor = options.scale_factor
            # The loader already decoded at this scale, so base_images is the
            # sharpest copy available until the source is read again.
            window.base_scale_factor = options.scale_factor
            window.raw_images = options.working_images
            window.image_filenames = options.filenames
            window.image_source_paths = paths
            window.image_source_exifs = exifs
            window.image_icc_profiles = profiles
            window.excluded_frames = options.excluded_frames or set()
            window.fusion_masks = {}
            window.exposure_reference_index = None
            window.source_transforms = []
            window.unrecoverable_source_changes = []
            window.label_manager.reset_labels()
            self._stack_baseline = {
                "images": list(getattr(options, "reset_images", options.working_images)),
                "filenames": list(options.filenames),
                "paths": list(getattr(options, "reset_paths", paths)),
                "profiles": list(profiles),
                "exifs": list(exifs),
                "folder": window.current_folder_path,
                "scale": reset_scale,
                "source_px_um": reset_px_um,
                "linear_dng_metadata": getattr(window, "linear_dng_metadata", None),
            }
            initial_index = options.initial_index

        window.transform_manager.invalidate_processing_results(
            clear_output_view=True,
            preserve_outputs=True,
        )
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
            return True

        return self._confirm_size_mismatch(
            trans.t("msg_size_mismatch_text"),
            trans.t("msg_size_mismatch_info"),
        )

    def clear_image_stack(self) -> None:
        window = self.window
        self._cancel_render_prewarm()
        worker = getattr(self, "_load_worker", None)
        if worker is not None:
            worker.request_cancel()
        render = getattr(window, 'render_manager', None)
        if render is not None and render._render_after_load is not None:
            render._render_after_load = None
            render.last_state = 'cancelled'
            render._abort_compare_run()
            render._hide_progress_bar()
            render.refresh_action_labels()
        # A cancelled load can still roll its own loader back after this call.
        # Give the empty workspace a fresh loader so neither that rollback nor
        # the last decoded stack can keep cleared source frames alive here.
        from core.image_loader import ImageStackLoader
        window.image_loader = ImageStackLoader()
        self._stack_baseline = None
        if hasattr(window, "_wipe_source_cache"):
            window._wipe_source_cache = None

        # Also drops the ROI stack, rect and tool button (see reset_roi_selection)
        window.transform_manager.invalidate_processing_results(clear_output_view=True)

        window.raw_images = []
        window.base_images = []
        window.stack_images = []
        window.image_filenames = []
        window.image_source_paths = []
        window.image_source_exifs = []
        window.linear_dng_metadata = None
        window.image_icc_profiles = []
        window.excluded_frames = set()
        window.fusion_masks = {}
        window.exposure_reference_index = None
        window.source_transforms = []
        window.unrecoverable_source_changes = []
        window.source_px_um = None
        self._load_generation = getattr(self, "_load_generation", 0) + 1
        window.base_scale_factor = 1.0
        window.current_display_index = -1
        self._clear_review()

        if getattr(window, "scale_bar_enabled", False):
            window.scale_bar_enabled = False
            window.persist_settings()

        window.label_manager.reset_labels()

        # The sharpness strip belongs to the stack that was just dropped; left
        # alone it kept drawing the old frame count's bars and highlight under
        # an empty source list.
        curve = getattr(window, "sharpness_curve", None)
        if curve is not None:
            curve.clear()

        window.transform_manager.reload_image_stack(initial_index=None)
        if getattr(window, "project_path", None):
            window._mark_project_dirty()
        from utils import recovery
        recovery.write_snapshot(window)

        # No source frames left to compare against: exit wipe mode cleanly
        if getattr(window, "wipe_active", False) and hasattr(window, "btn_wipe"):
            window.btn_wipe.setChecked(False)

    def bind_preview_stepping(self) -> None:
        window = self.window
        self._preview_wheel_widget = None
        self._preview_wheel_remainder = 0
        for widget in (window.stack_slider, window.file_list, window.file_list.viewport()):
            widget.installEventFilter(self)

    def eventFilter(self, watched, event):  # noqa: N802
        kind = event.type()
        if kind not in (QEvent.Type.KeyPress, QEvent.Type.Wheel):
            return False
        if kind == QEvent.Type.KeyPress:
            if not watched.hasFocus() or event.modifiers() != Qt.KeyboardModifier.NoModifier:
                return False
            key = event.key()
            if key in (Qt.Key.Key_Left, Qt.Key.Key_Up):
                steps = -1
            elif key in (Qt.Key.Key_Right, Qt.Key.Key_Down):
                steps = 1
            else:
                return False
        else:
            if isinstance(QApplication.focusWidget(), (QLineEdit, QTextEdit, QPlainTextEdit, QAbstractSpinBox)):
                return watched is self.window.stack_slider
            if event.modifiers() != Qt.KeyboardModifier.NoModifier:
                return False
            delta = event.angleDelta().y()
            if self._preview_wheel_widget is not watched or event.phase() in (
                Qt.ScrollPhase.ScrollBegin, Qt.ScrollPhase.ScrollEnd,
            ):
                self._preview_wheel_widget = watched
                self._preview_wheel_remainder = 0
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
        rows = self._preview_rows
        if not rows:
            return
        direction = 1 if steps > 0 else -1
        current = self.window.current_display_index
        position = bisect_right(rows, current) if steps > 0 else bisect_left(rows, current) - 1
        file_list = self.window.file_list
        target = current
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
        with block_signals(window.stack_slider):
            window.stack_slider.setRange(0, max(0, len(self._preview_rows) - 1))
            window.stack_slider.setEnabled(bool(self._preview_rows))

    def sync_preview_navigation(self, row: int, *, preserve_selection: bool = False) -> None:
        """Rebuild the scrubber and keep the current row when it is still included."""
        self.update_slider_range()
        rows = self._preview_rows
        if not rows:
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
        file_list = window.file_list
        if file_list.currentRow() != row:
            with block_signals(file_list):
                file_list.setCurrentRow(row)
        window.update_source_view(row)

    def sync_preview_position(self, row: int) -> None:
        window = self.window
        rows = self._preview_rows
        if rows is None:
            rows = window.included_indices()
        pos = bisect_left(rows, row)
        if pos < len(rows) and rows[pos] == row:
            with block_signals(window.stack_slider):
                window.stack_slider.setValue(pos)
            window.lbl_stack_info.setText(f"{pos + 1} / {len(rows)}")

    def update_file_list(self, filenames, thumbnails) -> None:
        if self._source_hover is None or self._source_hover.view is not self.window.file_list:
            from controllers.source_hover import SourceHover
            self._source_hover = SourceHover(self, self.window.file_list)
        self._source_hover.invalidate()
        window = self.window
        file_list = window.file_list
        pause_updates = (hasattr(file_list, 'setUpdatesEnabled')
                         and getattr(file_list, 'updatesEnabled', lambda: True)())
        if pause_updates:
            file_list.setUpdatesEnabled(False)
        signals_blocked = bool(file_list.blockSignals(True))
        try:
            file_list.clear()
            for filename, thumbnail in zip(filenames, thumbnails):
                item = QListWidgetItem(QIcon(thumbnail), filename)
                file_list.addItem(item)
        except Exception as exc:  # pylint: disable=broad-exception-caught
            show_message_box(
                window,
                trans.t("msg_update_error_title"),
                trans.t("msg_update_file_list_text"),
                f"Error: {str(exc)}",
                QMessageBox.Icon.Critical,
            )
        finally:
            try:
                self.decorate_source_items()
            finally:
                file_list.blockSignals(signals_blocked)
                if pause_updates:
                    file_list.setUpdatesEnabled(True)

        self.update_source_images_count()
        self.refresh_exposure_reference_badge()

    def sync_slider_from_list(self, row: int) -> None:
        if self._is_included_row(row):
            rows = self._preview_rows
            if rows is None:
                rows = self.window.included_indices()
            self.window.stack_slider.setValue(bisect_left(rows, row))

    # ------------------------------------------------------------------
    # Context menu & deletions
    # ------------------------------------------------------------------
    def _selected_source_rows(self) -> set[int]:
        window = self.window
        count = len(window.raw_images)
        file_list = window.file_list
        sel_model = file_list.selectionModel() if hasattr(file_list, "selectionModel") else None
        if sel_model is not None:
            return {
                row
                for idx in sel_model.selectedIndexes()
                if idx.isValid() and 0 <= (row := idx.row()) < count
            }
        return {row for item in file_list.selectedItems()
                if 0 <= (row := file_list.row(item)) < count}

    def _exposure_reference_editable(self) -> bool:
        controls = getattr(self.window, "right_panel_components", None)
        button = getattr(controls, "btn_render_settings", None)
        return button is None or button.isEnabled()

    def _is_included_row(self, row: int) -> bool:
        window = self.window
        return 0 <= row < len(window.raw_images) and row not in getattr(window, "excluded_frames", ())

    def _effective_exposure_reference(self) -> int | None:
        window = self.window
        method = window.current_fusion_method()
        if not window.raw_images or method == "none":
            return None
        selected = window.exposure_reference_index
        if selected is not None and self._is_included_row(selected):
            return selected
        rows = range(len(window.raw_images))
        if window.stack_reverse_order and get_fusion(method).sort_frames:
            rows = reversed(rows)
        return next((row for row in rows if row not in window.excluded_frames), None)

    def refresh_exposure_reference_badge(self) -> None:
        window = self.window
        badge = getattr(window, "exposure_reference_badge", None)
        if badge is None:
            return
        reference = self._effective_exposure_reference() if window.exposure_match else None
        badge.set_active(reference is not None and reference == window.current_display_index)

    def _add_exposure_reference_actions(self, menu: QMenu, row: int) -> None:
        window = self.window
        frames = window.raw_images
        editable = self._exposure_reference_editable()
        selected = getattr(window, "exposure_reference_index", None)
        included = self._is_included_row(row)
        frame = frames[row] if included else None

        def set_reference(reference):
            if not self._exposure_reference_editable() or window.raw_images is not frames:
                return
            if reference is not None and (not self._is_included_row(reference)
                                          or frames[reference] is not frame):
                return
            if reference == getattr(window, "exposure_reference_index", None):
                return
            window.push_undo()
            window.exposure_reference_index = reference
            self.refresh_exposure_reference_badge()

        pick_action = menu.addAction(trans.t("source_set_exposure_reference"))
        pick_action.setEnabled(editable and included and row != selected)
        pick_action.triggered.connect(lambda: set_reference(row))
        auto_action = menu.addAction(trans.t("source_reset_exposure_reference"))
        auto_action.setEnabled(editable and selected is not None)
        auto_action.triggered.connect(lambda: set_reference(None))

    def show_canvas_context_menu(self, position: QPoint) -> None:
        window = self.window
        row = window.current_display_index
        if not 0 <= row < len(window.raw_images) or not self._exposure_reference_editable():
            return
        canvas = window.lbl_source_img
        menu = QMenu(canvas)
        self._add_exposure_reference_actions(menu, row)
        try:
            menu.exec(canvas.mapToGlobal(position))
        finally:
            menu.deleteLater()

    def _source_file_path_for_row(self, row: int) -> str:
        """Return the normalized backing file path for a source row, or empty."""
        if row < 0:
            return ""
        window = self.window
        paths = getattr(window, "image_source_paths", None)
        has_explicit_entry = bool(paths is not None and row < len(paths))
        if has_explicit_entry:
            entry = paths[row]
            if entry:
                return os.path.normpath(os.fspath(entry))
        for attr in ("raw_images", "base_images"):
            frames = getattr(window, attr, None) or ()
            if row < len(frames):
                frame_path = getattr(frames[row], "path", None)
                if frame_path:
                    return os.path.normpath(os.fspath(frame_path))
        if has_explicit_entry:
            # An explicit empty backing path (e.g. in-memory/virtual frame) must
            # never be synthesized from current_folder_path + display name.
            return ""
        names = getattr(window, "image_filenames", None) or ()
        if row < len(names) and names[row]:
            name = os.fspath(names[row])
            if os.path.isabs(name):
                return os.path.normpath(name)
            folder = getattr(window, "current_folder_path", "") or ""
            if folder:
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
        result = []
        for row in sorted(rows):
            path = self._source_file_path_for_row(row)
            if path:
                result.append(path)
        return result

    @staticmethod
    def _reveal_target_for_path(path: str) -> str:
        if not path:
            return ""
        normalized = os.path.normpath(path)
        if os.path.isfile(normalized):
            return normalized
        return ""

    def copy_source_file_paths(self, rows: set[int] | None = None) -> list[str]:
        target_rows = self._selected_source_rows() if rows is None else set(rows)
        paths = self._source_file_paths_for_rows(target_rows)
        if not paths:
            return []
        clipboard = QApplication.clipboard()
        if clipboard is not None:
            clipboard.setText("\n".join(paths))
        status_bar_fn = getattr(self.window, "statusBar", None)
        bar = status_bar_fn() if callable(status_bar_fn) else None
        if bar is not None:
            bar.showMessage(trans.t("source_file_path_copied"), 4000)
        return paths

    def open_source_in_folder(self, row: int) -> bool:
        reveal_target = self._reveal_target_for_path(self._source_file_path_for_row(row))
        if not reveal_target:
            return False
        from utils.file_manager import select_in_file_manager
        select_in_file_manager(
            reveal_target,
            parent=self.window,
            on_finished=lambda _ok: None,
        )
        return True

    def _build_source_context_menu(self, rows: set[int], clicked_row: int = -1) -> QMenu:
        window = self.window
        view = window.file_list
        excluded = getattr(window, "excluded_frames", set())
        menu = QMenu(view)
        menu.setToolTipsVisible(True)
        if self._review_action is not None:
            menu.addAction(self._review_action)
        include_action = menu.addAction(trans.t("source_include_selected"))
        include_action.setEnabled(not rows.isdisjoint(excluded))
        include_action.triggered.connect(lambda: self._set_frame_participation(
            self._selected_source_rows(), included=True))
        exclude_action = menu.addAction(trans.t("source_exclude_selected"))
        exclude_action.setEnabled(not rows.issubset(excluded))
        exclude_action.triggered.connect(lambda: self._set_frame_participation(
            self._selected_source_rows(), included=False))
        menu.addSeparator()
        if clicked_row == -1 and len(rows) == 1:
            clicked_row = next(iter(rows))
        self._add_exposure_reference_actions(menu, clicked_row)
        menu.addSeparator()

        substack_action = menu.addAction(trans.t("action_render_substacks"))
        substack_action.setToolTip(trans.t("action_render_substacks_hint"))
        try:
            active_count = len(window.included_indices())
        except Exception:
            active_count = len(getattr(window, "raw_images", ()) or ())
        crop_only = bool(getattr(window, "is_crop_only_selected", lambda: False)())
        substack_action.setEnabled(active_count >= 4 and not crop_only)
        substack_action.triggered.connect(
            lambda: getattr(window, "show_render_substacks_dialog", lambda *_a, **_k: None)()
        )
        menu.addSeparator()

        selected_paths = self._source_file_paths_for_rows(rows)
        copy_path_action = menu.addAction(trans.t("source_copy_file_path"))
        copy_path_action.setProperty("controlId", "source_copy_file_path")
        copy_path_action.setEnabled(bool(selected_paths))
        copy_path_action.triggered.connect(
            lambda: self.copy_source_file_paths(self._selected_source_rows() or rows)
        )

        active_row = clicked_row if clicked_row >= 0 else (min(rows) if rows else -1)
        can_reveal = bool(self._reveal_target_for_path(self._source_file_path_for_row(active_row)))
        open_folder_action = menu.addAction(trans.t("source_open_in_folder"))
        open_folder_action.setProperty("controlId", "source_open_in_folder")
        open_folder_action.setEnabled(can_reveal)
        open_folder_action.triggered.connect(
            lambda _checked=False, row=active_row: self.open_source_in_folder(row)
        )
        menu.addSeparator()

        menu.addAction(trans.t("action_delete"), self.delete_selected_source_images)
        return menu

    def show_source_context_menu(self, position: QPoint) -> None:
        window = self.window
        view = window.file_list
        target = view.itemAt(position)
        if target is None:
            return
        if not target.isSelected():
            view.setCurrentItem(target, QItemSelectionModel.SelectionFlag.ClearAndSelect)
        rows = self._selected_source_rows()
        if not rows:
            return
        menu = self._build_source_context_menu(rows, view.row(target))
        try:
            menu.exec(view.viewport().mapToGlobal(position))
        finally:
            menu.deleteLater()

    def delete_source_image(self, item: QListWidgetItem) -> None:
        window = self.window
        row = window.file_list.row(item)
        if row < 0 or row >= len(window.raw_images):
            return
        window.push_undo()

        if len(window.raw_images) <= 1:
            self.clear_image_stack()
            return

        window.transform_manager.invalidate_processing_results(clear_output_view=False, preserve_outputs=True)

        self._pop_frame_at(row)
        self.remap_source_rows_after_delete([row])

        if window.raw_images:
            new_index = min(row, len(window.raw_images) - 1)
            window.transform_manager.reload_image_stack(initial_index=new_index)
        else:
            self.clear_image_stack()

    def delete_selected_source_images(self) -> None:
        window = self.window
        rows = sorted(self._selected_source_rows())
        if not rows:
            return

        raw = window.raw_images
        revision = getattr(window, "source_revision", 0)
        frames = tuple(raw)

        confirm = QMessageBox(window)
        from utils.ui_utils import style_message_box
        style_message_box(confirm)
        confirm.setIcon(QMessageBox.Icon.Warning)
        confirm.setWindowTitle(trans.t("msg_confirm_delete_title"))
        confirm.setText(trans.t("msg_confirm_delete_source_text").format(count=len(rows)))
        confirm.setStandardButtons(QMessageBox.StandardButton.Yes | QMessageBox.StandardButton.Cancel)
        if confirm.exec() != QMessageBox.StandardButton.Yes:
            return
        current = window.raw_images
        if (getattr(window, "source_revision", 0) != revision or current is not raw
                or len(current) != len(frames)
                or any(a is not b for a, b in zip(current, frames))):
            window.statusBar().showMessage(trans.t("msg_delete_source_changed"), 5000)
            return
        window.push_undo()

        remaining = len(window.raw_images) - len(rows)
        if remaining <= 0:
            self.clear_image_stack()
            return

        window.transform_manager.invalidate_processing_results(clear_output_view=False, preserve_outputs=True)

        rows.sort(reverse=True)

        for row in rows:
            self._pop_frame_at(row)
        self.remap_source_rows_after_delete(rows)

        if window.raw_images:
            target_index = min(min(rows), len(window.raw_images) - 1)
            window.transform_manager.reload_image_stack(initial_index=target_index)
        else:
            self.clear_image_stack()

    def _pop_frame_at(self, row: int) -> None:
        window = self.window
        for attr in ("image_filenames", "raw_images", "base_images",
                     "image_source_paths", "image_source_exifs", "image_icc_profiles"):
            self._pop_sequence(getattr(window, attr, None), row)

    def remap_source_rows_after_delete(self, rows) -> None:
        removed = set(rows)
        removed_rows = sorted(removed)
        self.window.excluded_frames = {
            i - bisect_left(removed_rows, i)
            for i in getattr(self.window, "excluded_frames", set()) if i not in removed}
        masks = getattr(self.window, 'fusion_masks', {})
        if masks:
            self.window.fusion_masks = {i - bisect_left(removed_rows, i): strokes
                                        for i, strokes in masks.items() if i not in removed}
        selected = getattr(self.window, "exposure_reference_index", None)
        if selected is not None:
            self.window.exposure_reference_index = (
                None if selected in removed else selected - bisect_left(removed_rows, selected))

    def _pop_sequence(self, sequence: list[Any] | None, index: int) -> None:
        if sequence is not None and 0 <= index < len(sequence):
            sequence.pop(index)

    # ------------------------------------------------------------------
    # Per-frame exclusion + drag reordering
    # ------------------------------------------------------------------
    def decorate_source_items(self) -> None:
        """Give every list row its checkable "included" state and its original
        position tag (UserRole), so a drag-drop can be mapped back to data."""
        window = self.window
        self._invalidate_stale_review()
        findings = {entry["index"]: entry for entry in self._visible_review_results()}
        excluded = getattr(window, "excluded_frames", set())
        names = getattr(window, "image_filenames", ())
        file_list = window.file_list
        model = file_list.model() if hasattr(file_list, "model") else None
        pause_updates = (
            hasattr(file_list, "setUpdatesEnabled")
            and getattr(file_list, "updatesEnabled", lambda: True)()
        )
        if pause_updates:
            file_list.setUpdatesEnabled(False)
        blocked = file_list.blockSignals(True)
        model_blocked = model.blockSignals(True) if model is not None else False
        base_font = file_list.font() if hasattr(file_list, "font") else None
        normal_font = None
        strike_font = None
        if base_font is not None:
            from PyQt6.QtGui import QFont
            normal_font = QFont(base_font)
            normal_font.setStrikeOut(False)
            strike_font = QFont(base_font)
            strike_font.setStrikeOut(True)
        first_changed = -1
        last_changed = -1
        review_changed = False
        try:
            for row in range(file_list.count()):
                item = file_list.item(row)
                if item is None:
                    continue
                changed = False
                if item.data(Qt.ItemDataRole.UserRole) != row:
                    item.setData(Qt.ItemDataRole.UserRole, row)
                    changed = True
                flags = item.flags()
                if not (flags & Qt.ItemFlag.ItemIsUserCheckable):
                    item.setFlags(flags | Qt.ItemFlag.ItemIsUserCheckable)
                    changed = True
                is_excluded = row in excluded
                target_state = (
                    Qt.CheckState.Unchecked if is_excluded else Qt.CheckState.Checked
                )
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
                if row < len(names):
                    name = names[row]
                    finding = findings.get(row) if findings else None
                    if finding is not None:
                        label = trans.t("stack_review_row").format(
                            reference=finding["reference_index"] + 1,
                            difference=finding["difference"])
                        expected_text = f"{name} — {label}"
                        expected_tip = label
                    else:
                        expected_text = name
                        expected_tip = ""
                    if item.text() != expected_text:
                        item.setText(expected_text)
                        changed = True
                    if item.toolTip() != expected_tip:
                        item.setToolTip(expected_tip)
                        review_changed = True
                        changed = True
                if changed:
                    if first_changed < 0:
                        first_changed = row
                    last_changed = row
        finally:
            if model is not None:
                model.blockSignals(model_blocked)
                if first_changed >= 0:
                    top_idx = model.index(first_changed, 0)
                    bot_idx = model.index(last_changed, 0)
                    if top_idx.isValid() and bot_idx.isValid():
                        model.dataChanged.emit(top_idx, bot_idx)
            file_list.blockSignals(blocked)
            if pause_updates:
                file_list.setUpdatesEnabled(True)
        if review_changed and self._source_hover is not None:
            self._source_hover.invalidate()
        self.refresh_review_text()

    def _restore_selected_rows(self, selected_rows: set[int]) -> None:
        file_list = self.window.file_list
        if not selected_rows or not hasattr(file_list, "selectionModel"):
            return
        if self._selected_source_rows() == selected_rows:
            return
        sel_model = file_list.selectionModel()
        model = file_list.model() if hasattr(file_list, "model") else None
        if sel_model is None or model is None:
            return
        from PyQt6.QtCore import QItemSelection
        selection = QItemSelection()
        sorted_rows = sorted(r for r in selected_rows if 0 <= r < file_list.count())
        if not sorted_rows:
            return
        start = prev = sorted_rows[0]
        for r in sorted_rows[1:]:
            if r == prev + 1:
                prev = r
            else:
                selection.select(model.index(start, 0), model.index(prev, 0))
                start = prev = r
        selection.select(model.index(start, 0), model.index(prev, 0))
        sel_model.select(
            selection,
            QItemSelectionModel.SelectionFlag.ClearAndSelect
            | QItemSelectionModel.SelectionFlag.Rows,
        )

    def on_item_changed(self, item: QListWidgetItem) -> None:
        """Update preview and processing participation after a checkbox change."""
        window = self.window
        row = window.file_list.row(item)
        if row < 0 or row >= len(window.raw_images):
            return
        self._set_frame_participation({row}, included=item.checkState() == Qt.CheckState.Checked)

    def on_batch_check_requested(self, rows: list[int], state: Qt.CheckState) -> None:
        """Handle batch checkbox toggling for multi-selected source rows."""
        self.set_rows_checked(rows, state == Qt.CheckState.Checked)

    def set_rows_checked(self, rows, checked: bool) -> None:
        """Include or exclude *rows* in one undo step while preserving multi-selection."""
        window = self.window
        total = len(getattr(window, "raw_images", ()) or ())
        valid_rows = sorted({int(r) for r in rows if 0 <= int(r) < total})
        if not valid_rows:
            return
        excluded = getattr(window, "excluded_frames", None)
        if excluded is None:
            excluded = set()
            window.excluded_frames = excluded
        row_set = set(valid_rows)
        if row_set.isdisjoint(excluded) if checked else row_set.issubset(excluded):
            return
        selected_rows = self._selected_source_rows()
        window.push_undo()
        if checked:
            excluded.difference_update(row_set)
        else:
            excluded.update(row_set)
        window.excluded_frames = excluded

        file_list = window.file_list
        model = file_list.model() if hasattr(file_list, "model") else None
        target_state = Qt.CheckState.Checked if checked else Qt.CheckState.Unchecked
        strike = not checked
        pause_updates = (
            hasattr(file_list, "setUpdatesEnabled")
            and getattr(file_list, "updatesEnabled", lambda: True)()
        )
        if pause_updates:
            file_list.setUpdatesEnabled(False)
        was_blocked = file_list.blockSignals(True)
        model_blocked = model.blockSignals(True) if model is not None else False
        target_font = None
        if hasattr(file_list, "font"):
            from PyQt6.QtGui import QFont
            target_font = QFont(file_list.font())
            target_font.setStrikeOut(strike)
        first_changed = -1
        last_changed = -1
        try:
            for row in valid_rows:
                item = file_list.item(row)
                if item is None:
                    continue
                changed = False
                if item.checkState() != target_state:
                    item.setCheckState(target_state)
                    changed = True
                font = item.font()
                if font.strikeOut() != strike:
                    if target_font is not None:
                        item.setFont(target_font)
                    else:
                        font.setStrikeOut(strike)
                        item.setFont(font)
                    changed = True
                if changed:
                    if first_changed < 0:
                        first_changed = row
                    last_changed = row
        finally:
            if model is not None:
                model.blockSignals(model_blocked)
                if first_changed >= 0:
                    top_idx = model.index(first_changed, 0)
                    bot_idx = model.index(last_changed, 0)
                    if top_idx.isValid() and bot_idx.isValid():
                        model.dataChanged.emit(
                            top_idx,
                            bot_idx,
                            [int(Qt.ItemDataRole.CheckStateRole), int(Qt.ItemDataRole.FontRole)],
                        )
            file_list.blockSignals(was_blocked)
            if pause_updates:
                file_list.setUpdatesEnabled(True)

        needs_decorate = bool(self._review_results or self._review_frames)
        self.processing_selection_changed(decorate=needs_decorate)
        if selected_rows:
            self._restore_selected_rows(selected_rows)

    def _set_frame_participation(self, rows: set[int], *, included: bool) -> None:
        self.set_rows_checked(rows, included)

    def processing_selection_changed(self, *, decorate: bool = True) -> None:
        window = self.window
        window.source_revision = getattr(window, "source_revision", 0) + 1
        # Prepared fusion inputs belong to the old selection. Dropping the
        # manager's reference leaves any in-flight reader's snapshots alive.
        clear_prepared = getattr(getattr(window, 'render_manager', None),
                                 'clear_prepared_cache', None)
        if callable(clear_prepared):
            clear_prepared()
        # The last completed alignment still belongs to its original ordered
        # selection. Restore it if those same frames are checked again.
        key = getattr(window, 'alignment_request_key', None)
        if key is None:
            window.aligned_images = []
            window.last_alignment_options = None
            window.alignment_defect_repair = None
        window.is_images_aligned = bool(key and tuple(window.included_indices()) == key[1])
        window.transform_manager.reset_roi_selection()
        invalidate_aligned = getattr(window, "_invalidate_aligned_preview", None)
        if callable(invalidate_aligned):
            invalidate_aligned(refresh=True)
        if hasattr(window, "update_source_view") and hasattr(window, "stack_slider"):
            self.sync_preview_navigation(window.current_display_index, preserve_selection=True)
        self._refresh_source_count()
        if decorate:
            self.decorate_source_items()
        else:
            self.refresh_review_text()
        self.refresh_exposure_reference_badge()
        sync_substack = getattr(window, "_sync_substack_actions", None)
        if callable(sync_substack):
            sync_substack()
        # Pending previews belong to the previous revision. Refresh scores from
        # included previews immediately, then schedule anything still missing.
        from controllers.transform_manager import TransformManager
        TransformManager._update_sharpness_curve(window)
        if hasattr(window, '_start_source_previews'):
            window._skip_redundant_sharpness_sync = True
            try:
                window._start_source_previews()
            finally:
                window._skip_redundant_sharpness_sync = False
        revision_changed = getattr(window, 'source_revision_changed', None)
        if revision_changed is not None:
            revision_changed.emit()
        if hasattr(window, "_mark_project_dirty"):
            window._mark_project_dirty()

    def apply_list_order(self) -> None:
        """Reorder the underlying stacks to match a drag-drop in the list.

        Items carry their original index in UserRole; after an InternalMove
        the widget order IS the wanted order.
        """
        window = self.window
        n = len(window.raw_images)
        if window.file_list.count() != n:
            return
        new_order = []
        for row in range(window.file_list.count()):
            item = window.file_list.item(row)
            old = item.data(Qt.ItemDataRole.UserRole)
            if not isinstance(old, int) or not (0 <= old < n):
                return  # unmappable: leave the data alone
            new_order.append(old)
        if len(set(new_order)) != n:
            return
        if new_order == list(range(n)):
            return

        selected_rows = self._selected_source_rows()
        kept = getattr(window, "current_display_index", 0)
        kept = kept if isinstance(kept, int) and 0 <= kept < n else 0
        new_pos = new_order.index(kept)

        window.push_undo()

        def _reorder(seq):
            return [seq[i] for i in new_order]

        window.raw_images = _reorder(window.raw_images)
        window.image_filenames = _reorder(window.image_filenames)
        if getattr(window, "base_images", None):
            window.base_images = _reorder(window.base_images)
        if getattr(window, "image_source_paths", None):
            window.image_source_paths = _reorder(window.image_source_paths)
        if len(getattr(window, "image_source_exifs", ()) or ()) == n:
            window.image_source_exifs = _reorder(window.image_source_exifs)
        if len(getattr(window, "image_icc_profiles", ()) or ()) == n:
            window.image_icc_profiles = _reorder(window.image_icc_profiles)
        excluded = getattr(window, "excluded_frames", None)
        if excluded:
            window.excluded_frames = {row for row, old in enumerate(new_order) if old in excluded}
        masks = getattr(window, 'fusion_masks', {})
        if masks:
            window.fusion_masks = {row: masks[old] for row, old in enumerate(new_order) if old in masks}
        selected = getattr(window, "exposure_reference_index", None)
        if selected is not None:
            window.exposure_reference_index = new_order.index(selected)

        # The remapped exclusion set survives cache invalidation.
        window.transform_manager.invalidate_processing_results(
            clear_output_view=False, preserve_outputs=True)
        if window.transform_manager.reload_image_stack(initial_index=new_pos):
            for row in range(n):
                window.file_list.item(row).setSelected(row in selected_rows)

    # === Icon Drag-and-Drop Support Methods ===
    # These methods handle files dropped on app icon/taskbar/dock

    def load_image_stack_from_icon(self, folder_path: str) -> None:
        """Load a folder dropped on the app icon or passed on the command line."""
        self.load_image_stack(folder_path, append=bool(getattr(self.window, "raw_images", None)))

    def load_multiple_folders_from_icon(self, folder_paths: list[str]) -> None:
        """Load multiple folders dropped on app icon."""
        scale = self._ask_load_scale(folder=folder_paths[0] if folder_paths else None)
        if scale is not None:
            self.window.show_batch_processing_dialog(
                preload_folder_paths=folder_paths,
                scale_factor=scale
            )

    def load_video_stack_from_icon(self, video_path: str) -> None:
        """Load video file dropped on app icon."""
        self.load_video_stack(video_path)

    def _append_prompt_target_changed(self, source_revision: int) -> bool:
        if getattr(self.window, "source_revision", 0) == source_revision:
            return False
        self.window.statusBar().showMessage(trans.t("msg_append_target_changed"), 9000)
        return True

    def _load_appended_image_files(self, paths, *, skipped_drop_items=0,
                                   invalid_linear_drop=False) -> bool:
        source_revision = getattr(self.window, "source_revision", 0)
        paths, duplicate_sources = self._new_append_paths(paths, self._append_source_paths())
        if not paths:
            self._show_load_issues_notice(skipped_drop_items=skipped_drop_items,
                                          duplicate_sources=duplicate_sources)
            return True
        if self._offer_ome_import(paths, skipped_drop_items=skipped_drop_items,
                                  duplicate_sources=duplicate_sources):
            return True
        if invalid_linear_drop:
            show_warning_box(self.window, trans.t('msg_load_failed'), trans.t('linear_raw_invalid'))
            return False
        linear_raw = self._choose_raw_import_mode(paths, append=True)
        if linear_raw is None:
            return False
        scale = self._ask_load_scale(paths=paths, linear_raw=linear_raw)
        if scale is None or self._append_prompt_target_changed(source_revision):
            return False

        self._start_load_worker(filepaths=paths, scale=scale, append=True,
                                linear_raw=linear_raw, skipped_drop_items=skipped_drop_items,
                                duplicate_sources=duplicate_sources)
        return True

    def load_image_files_from_icon(self, file_paths: list[str]) -> None:
        """Append image files dropped on the app icon or passed on the command line."""
        self._load_appended_image_files(file_paths)
