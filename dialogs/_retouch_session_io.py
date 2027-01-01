"""Modal edit actions, missing-data export, checkpoint and resumable project I/O mixin for RetouchDialog."""
from __future__ import annotations

from functools import partial
import os
import re

from PyQt6.QtCore import Qt
from PyQt6.QtWidgets import QDialog, QMessageBox

from dialogs._retouch_ui import _retouch_attr
from dialogs._retouch_workers import (
    _AutoBackgroundDialog,
    _CheckpointDialog,
    _RetouchProgressDialog,
    _RetouchProjectWorker,
    _ToneDialog,
)
from locales import trans
from ui.file_dialogs import FileDialog
from ui.ui_utils import ask_confirmation, style_message_box
from utils.path_identity import same_path


class _RetouchSessionIOMixin:
    """Tones, auto-background, restore-all, missing-data export, checkpoints, and resumable project I/O."""

    def _exec_modal_child(self, attr: str, dialog, *, lock_controls: bool = False) -> bool:
        setattr(self, attr, dialog)
        if lock_controls:
            self._update_controls()
        try:
            return dialog.exec() == QDialog.DialogCode.Accepted
        finally:
            setattr(self, attr, None)
            if lock_controls:
                self._update_controls()
            dialog.deleteLater()

    def _adjust_tones(self) -> None:
        tone_cls = _retouch_attr("_ToneDialog", _ToneDialog)
        if not self._action_blocked() and self._exec_modal_child("_edit_dialog", tone_cls(self.doc, self)):
            self._refresh_result_display()
            self._update_dirty_ui()
            self._update_controls()

    def _auto_background(self) -> None:
        if self._action_blocked():
            return
        dialog = _retouch_attr("_AutoBackgroundDialog", _AutoBackgroundDialog)(self.doc, self)
        if self._exec_modal_child("_edit_dialog", dialog):
            self._refresh_result_display()
            fill = self.doc.background_fill
            if dialog.status == "empty" or (fill is not None and not fill.changed):
                self._set_notice(trans.t("retouch_auto_bg_unchanged"))
            elif fill is not None and dialog.preset == "auto":
                self._set_notice(trans.t("retouch_auto_bg_used_sharp" if fill.preset_used == "sharp"
                                         else "retouch_auto_bg_used_soft"))
            self._update_dirty_ui()
            self._update_controls()

    def _save_missing(self) -> None:
        fill = self.doc.background_fill
        if fill is None or self._action_blocked():
            return
        from utils.settings_store import image_save_default, remember_image_save
        path, _ = _retouch_attr("FileDialog", FileDialog).getSaveFileName(
            self, trans.t("retouch_missing_save"), image_save_default("missing-data.png"), "PNG (*.png)")
        if not path:
            return
        remember_image_save(path)
        selected_path = path
        if not path.lower().endswith(".png"):
            path += ".png"
        stem = path[:-4]
        targets = [path, *(f"{stem}-{name}.png" for name, _layer, _c in fill.missing.layers())]
        try:
            sources = self._checkpoint_sources()
            for target in targets:
                if any(same_path(target, source) for source in sources):
                    raise ValueError(trans.t("retouch_missing_input"))
            existing = [t for t in targets[1:] if os.path.exists(t)]
            if selected_path != path and os.path.exists(path):
                existing.insert(0, path)
            if existing and not _retouch_attr("ask_confirmation", ask_confirmation)(
                    self, trans.t("retouch_missing_save"),
                    trans.t("retouch_missing_replace").format(files="\n".join(existing))):
                return
            from dialogs.retouch_export import MissingDataExportDialog
            dialog = MissingDataExportDialog(
                self.doc.working, fill.missing, targets, self,
                linear_dng_metadata=getattr(getattr(self.doc, "context", None), "linear_dng_metadata", None),
                icc_profile=getattr(getattr(self.doc, "context", None), "icc_profile", b""))
            accepted = self._exec_modal_child("_edit_dialog", dialog, lock_controls=True)
            if dialog.worker.error is not None:
                raise dialog.worker.error
            if not accepted:
                return
            if getattr(dialog.worker, 'warning', None):
                QMessageBox.warning(self, trans.t('msg_warning'), str(dialog.worker.warning))
        except Exception as exc:
            QMessageBox.critical(self, trans.t("msg_error"), str(exc))
            return
        self._set_notice(trans.t("retouch_missing_saved"))

    def _restore_all(self) -> None:
        if self._action_blocked() or not self.doc.is_dirty:
            return
        box = QMessageBox(self)
        box.setIcon(QMessageBox.Icon.Warning)
        box.setWindowTitle(trans.t("retouch_restore_all"))
        box.setText(trans.t("retouch_restore_all_confirm"))
        box.setStandardButtons(QMessageBox.StandardButton.Yes | QMessageBox.StandardButton.Cancel)
        style_message_box(box)
        if box.exec() != QMessageBox.StandardButton.Yes:
            return
        if self.doc.restore_all():
            self._refresh_result_display()
        elif self.doc.last_status == "record_limit":
            self._show_record_limit()
        elif self.doc.last_status == "oversize":
            QMessageBox.warning(self, trans.t("msg_warning"), trans.t("retouch_stroke_too_large"))
        self._update_dirty_ui()
        self._update_controls()

    def _show_record_limit(self) -> None:
        QMessageBox.warning(self, trans.t("msg_warning"), trans.t("retouch_checkpoint_record_limit"))

    def _checkpoint_sources(self):
        window, paths = self.window_main, list(self.input_paths)
        for seq in (
            getattr(self.record, "source_paths", ()),
            getattr(getattr(self.record, "context", None), "source_paths", ()),
            getattr(window, "image_source_paths", ()),
            getattr(getattr(window, "image_loader", None), "image_paths", ()),
            getattr(window, "_standalone_retouch_paths", ()),
        ):
            paths.extend(seq or ())
        paths.extend(frame.name for frame in self.doc.frames if os.path.isabs(frame.name))
        return paths

    def _retouch_file_directory(self):
        from utils.settings_store import get_last_dialog_dir
        return os.path.dirname(self.input_paths[0]) if self.input_paths else (get_last_dialog_dir() or "")

    def _suggested_retouch_stem(self) -> str:
        from controllers.export_manager import ExportManager
        return ExportManager.filename_from_label(os.path.splitext(self.record.label)[0])

    def _run_progress_task(self, dialog):
        self._checkpoint_dialog = dialog
        worker = dialog.worker
        try:
            dialog.start()
            return worker.result, worker.error, worker.cancelled
        finally:
            self._checkpoint_dialog = None
            worker.deleteLater()
            dialog.deleteLater()

    def _save_resumable_project(self) -> None:
        if self._action_blocked() or self._source_loading:
            return
        from utils.project_file import PROJECT_SUFFIX
        from utils.retouch_project import save_retouch_project
        from utils.settings_store import set_last_dialog_dir

        suggested = self._resumable_project_path or os.path.join(
            self._retouch_file_directory(), self._suggested_retouch_stem() + "-retouch" + PROJECT_SUFFIX)
        title = trans.t("retouch_project_save")
        path, _ = _retouch_attr("FileDialog", FileDialog).getSaveFileName(
            self, title, suggested, f"OpenFocus Project (*{PROJECT_SUFFIX})")
        if not path:
            return
        if not path.casefold().endswith(PROJECT_SUFFIX):
            path += PROJECT_SUFFIX
        worker_cls = _retouch_attr("_RetouchProjectWorker", _RetouchProjectWorker)
        progress_cls = _retouch_attr("_RetouchProgressDialog", _RetouchProgressDialog)
        worker = worker_cls(partial(save_retouch_project, self.doc, self.record, path,
                                    protected_paths=self._checkpoint_sources()))
        _result, error, cancelled = self._run_progress_task(
            progress_cls(title, trans.t("retouch_project_saving"), worker, self))
        if cancelled:
            return
        if error is not None:
            QMessageBox.critical(self, trans.t("msg_error"), trans.t("retouch_project_save_failed") + "\n\n" + error)
            return
        self._resumable_project_path, self._project_saved_operations = path, self.doc._operations
        set_last_dialog_dir(path)
        add_recent = getattr(self.window_main, "add_recent_project", None)
        if callable(add_recent):
            add_recent(path)
        self._update_dirty_ui()
        self._set_notice(trans.t("retouch_project_saved"))

    def _save_checkpoint(self) -> None:
        if self._action_blocked() or self._source_loading:
            return
        # Dots can leave a reserved Windows device name before the extension.
        stem = re.sub(r"[.\x00-\x1f]", "_", self._suggested_retouch_stem())[:58]
        suggested = os.path.join(self._retouch_file_directory(), stem + "-retouch.ofretouch")
        path, _ = _retouch_attr("FileDialog", FileDialog).getSaveFileName(
            self, trans.t("retouch_checkpoint_save"), suggested, trans.t("retouch_checkpoint_filter"))
        if not path:
            return
        if not os.path.splitext(path)[1]:
            path += ".ofretouch"
        try:
            if any(same_path(path, source) for source in self._checkpoint_sources()):
                raise ValueError(trans.t("retouch_checkpoint_input"))
        except (ValueError, OSError) as exc:
            QMessageBox.critical(self, trans.t("msg_error"), str(exc))
            return
        self._run_checkpoint_dialog(path, "save")

    def _load_checkpoint(self) -> None:
        if self._action_blocked() or self._source_loading:
            return
        path, _ = _retouch_attr("FileDialog", FileDialog).getOpenFileName(
            self, trans.t("retouch_checkpoint_load"), "", trans.t("retouch_checkpoint_filter"))
        if not path:
            return
        summary = self._run_checkpoint_dialog(path, "summary")
        if summary is None:
            return
        (count, undo, redo, matches), approved = summary
        status = trans.t("retouch_checkpoint_sources_match" if matches else "retouch_checkpoint_sources_differ")
        text = trans.t("retouch_checkpoint_summary").format(operations=count, undo=undo, redo=redo) + "\n\n" + status
        if self.doc.is_dirty or self._has_unsaved_changes():
            text += "\n\n" + trans.t("retouch_checkpoint_replace")
        confirm = QMessageBox(QMessageBox.Icon.Question, trans.t("retouch_checkpoint_load"),
                              text, QMessageBox.StandardButton.Cancel, self)
        confirm.setTextFormat(Qt.TextFormat.PlainText)
        restore = confirm.addButton(trans.t("retouch_checkpoint_restore"), QMessageBox.ButtonRole.AcceptRole)
        confirm.setDefaultButton(QMessageBox.StandardButton.Cancel)
        style_message_box(confirm)
        self._checkpoint_dialog = confirm
        try:
            confirm.exec()
            accepted = confirm.clickedButton() == restore
        finally:
            self._checkpoint_dialog = None
            confirm.deleteLater()
        if accepted and self._run_checkpoint_dialog(path, "load", approved=approved):
            self._refresh_result_display()
            self._update_dirty_ui()
            self._update_controls()
            self._update_status()

    def _run_checkpoint_dialog(self, path, operation, *, approved=None):
        from utils.retouch_checkpoint import CheckpointChangedError

        ckpt_cls = _retouch_attr("_CheckpointDialog", _CheckpointDialog)
        result, error, cancelled = self._run_progress_task(
            ckpt_cls(self.doc, path, self, operation=operation, approved=approved))
        if error is not None and not cancelled:
            msg = (trans.t("retouch_checkpoint_changed") if isinstance(error, CheckpointChangedError)
                   else trans.t("retouch_checkpoint_save_failed" if operation == "save"
                                else "retouch_checkpoint_load_failed") + "\n\n" + str(error))
            QMessageBox.critical(self, trans.t("msg_error"), msg)
        return result if not cancelled else None
