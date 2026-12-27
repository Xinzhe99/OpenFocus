"""Project/template file workflows, demo stack loader, and recent-files menu mixin."""
import os

from PyQt6.QtWidgets import QMessageBox

from locales import trans
from ui._main_hooks import (
    ask_choice_box,
    record_feature_event,
    show_message_box,
    show_warning_box,
)
from ui._qt_builders import add_actions
from utils.settings_store import get_last_dialog_dir, set_last_dialog_dir


class ProjectSessionMixin:
    """Project/template open & save dialogs, demo stack loading, and recent menus."""

    def open_new_window(self) -> None:
        from ui.app_bootstrap import spawn_new_window
        from utils.logging_setup import log_action
        ok = spawn_new_window()
        log_action("new_window", launched=ok)
        if not ok:
            show_warning_box(self, trans.t("msg_error"), trans.t("new_window_launch_failed"))

    def open_project_dialog(self) -> None:
        from ui.file_dialogs import FileDialog
        from utils.project_file import PROJECT_SUFFIX
        if not self._confirm_discard_project_changes("msg_discard_unsaved_project"):
            return
        path, _ = FileDialog.getOpenFileName(
            self, trans.t("menu_open_project"), get_last_dialog_dir(), f"OpenFocus Project (*{PROJECT_SUFFIX})")
        if path:
            self._load_project_path(path, remember_directory=True)

    def open_project_path(self, path: str) -> None:
        if self._confirm_discard_project_changes("msg_discard_unsaved_project"):
            self._load_project_path(path)

    def _load_project_path(self, path: str, *, remember_directory: bool = False) -> None:
        from ui.project_dialogs import validate_project_for_open
        from utils.project_file import apply_project
        ok, err, state = validate_project_for_open(self, path)
        if not ok:
            if err:
                record_feature_event(feature="project_open", outcome="failed", source="gui")
                show_warning_box(self, trans.t("msg_error"), err)
            return
        if remember_directory:
            set_last_dialog_dir(path)
        if "retouch_session" in state:
            self._open_resumable_retouch_project(path, state)
            return

        def loaded():
            self.project_path = path
            self._clear_project_dirty()
            if state.get("sources_relocated"):
                self._mark_project_dirty()
            self.add_recent_project(path)

        def finished(error):
            outcome = "success" if error is None else ("cancelled" if error.startswith("CANCELLED") else "failed")
            record_feature_event(feature="project_open", outcome=outcome, source="gui",
                                 error_code="io_error" if outcome == "failed" else None)

        try:
            apply_project(self, state, on_loaded=loaded, on_finished=finished)
        except Exception as exc:
            record_feature_event(feature="project_open", outcome="failed", source="gui", error_code=exc)
            raise

    def _open_resumable_retouch_project(self, path, state) -> None:
        if getattr(self, "_standalone_retouch_load_dialog", None) is not None:
            return
        from controllers.output_manager import OutputRecord
        from dialogs.retouch import RetouchDialog, RetouchProjectLoadDialog
        loader = RetouchProjectLoadDialog(path, state, self)
        self._standalone_retouch_load_dialog = loader
        try:
            loader.start()
            error = loader.worker.error
            cancelled = loader.cancel_requested or loader.worker.cancelled
            loaded = loader.worker.result
            loader.worker.result = None
        finally:
            self._standalone_retouch_load_dialog = None
            loader.worker.deleteLater()
            loader.deleteLater()
        if cancelled or getattr(self, "_shutting_down", False):
            record_feature_event(feature="project_open", outcome="cancelled", source="gui")
            return
        if error or loaded is None:
            record_feature_event(feature="project_open", outcome="failed", source="gui",
                                 error_code="io_error" if error else None)
            if error:
                show_message_box(self, trans.t("msg_error"), trans.t("retouch_project_open_failed"),
                                 error, QMessageBox.Icon.Critical)
            return
        document, context, label, displays = loaded
        record = OutputRecord.create(document.base, label, context=context)
        record.display_name = state["retouch_session"].get("display_name", "")
        try:
            dialog = RetouchDialog(self, record=record, document=document, project_path=path,
                                   initial_displays=displays, apply_callback=self._apply_retouch_output)
        except Exception as exc:
            record_feature_event(feature="project_open", outcome="failed", source="gui", error_code=exc)
            show_message_box(self, trans.t("msg_error"), trans.t("retouch_project_open_failed"),
                             str(exc), QMessageBox.Icon.Critical)
            return
        del document, context, record, displays, loaded
        self.add_recent_project(path)
        record_feature_event(feature="project_open", outcome="success", source="gui")
        dialog.exec()

    def save_project_dialog(self, save_as: bool = False) -> None:
        from ui.file_dialogs import FileDialog
        from utils.project_file import PROJECT_SUFFIX, save_project, suggest_project_path
        target = getattr(self, "project_path", None)
        if save_as or not target:
            suggested = suggest_project_path(self) or os.path.join(
                get_last_dialog_dir() or os.path.expanduser("~"), "OpenFocus" + PROJECT_SUFFIX)
            path, _ = FileDialog.getSaveFileName(
                self, trans.t("menu_save_project"), suggested, f"OpenFocus Project (*{PROJECT_SUFFIX})")
            if not path:
                return
            if not path.endswith(PROJECT_SUFFIX):
                path += PROJECT_SUFFIX
            set_last_dialog_dir(path)
            target = path
        ok, err = save_project(self, target)
        record_feature_event(feature="project_save", outcome="success" if ok else "failed",
                             source="gui", error_code=None if ok else "io_error")
        if ok:
            self.project_path = target
            self._clear_project_dirty()
            message = trans.t("msg_project_saved_config").format(path=target)
            try:
                pending = len(self.output_manager.protected_records())
            except Exception:
                pending = 0
            if pending:
                message += " " + trans.t("msg_project_unexported_note").format(n=pending)
            self._show_status_message(message, 8000)
        else:
            show_warning_box(self, trans.t("msg_error"), trans.t("msg_project_save_failed").format(err=err))

    def save_template_dialog(self) -> None:
        from ui.file_dialogs import FileDialog
        from utils.project_file import TEMPLATE_SUFFIX, save_template
        path, _ = FileDialog.getSaveFileName(
            self, trans.t("menu_save_template"), get_last_dialog_dir(), f"OpenFocus Template (*{TEMPLATE_SUFFIX})")
        if not path:
            return
        if not path.lower().endswith(TEMPLATE_SUFFIX):
            path += TEMPLATE_SUFFIX
        try:
            save_template(self, path)
            set_last_dialog_dir(path)
            self._show_status_message(trans.t("msg_template_saved"), 8000)
        except (OSError, ValueError, TypeError) as exc:
            show_warning_box(self, trans.t("msg_error"), str(exc))

    def open_template_dialog(self) -> None:
        from ui.file_dialogs import FileDialog
        from utils.project_file import TEMPLATE_SUFFIX, apply_template, load_template
        path, _ = FileDialog.getOpenFileName(
            self, trans.t("menu_open_template"), get_last_dialog_dir(),
            f"OpenFocus Template, Recipe or Project (*{TEMPLATE_SUFFIX} *.json *.ofproj)")
        if not path:
            return
        try:
            apply_template(self, load_template(path))
            set_last_dialog_dir(path)
            self._show_status_message(trans.t("msg_template_applied"), 8000)
        except (OSError, ValueError, TypeError) as exc:
            show_warning_box(self, trans.t("msg_error"), str(exc))

    def _confirm_discard_project_changes(self, action_key: str) -> bool:
        if not getattr(self, "_project_dirty", False):
            return True
        clicked, (save_button, discard, _cancel) = ask_choice_box(
            self, trans.t("msg_warning"), trans.t(action_key),
            ((trans.t("menu_save_project"), QMessageBox.ButtonRole.AcceptRole),
             (trans.t("btn_discard_changes"), QMessageBox.ButtonRole.DestructiveRole),
             (trans.t("btn_cancel"), QMessageBox.ButtonRole.RejectRole)),
            default_idx=2,
        )
        if clicked is save_button:
            self.save_project_dialog(save_as=False)
            return not getattr(self, "_project_dirty", False)
        return clicked is discard

    def load_demo_stack(self, *, on_loaded=None) -> None:
        if getattr(self, "_shutting_down", False) or getattr(self, "_close_confirmation_active", False):
            return

        def _after_demo():
            if getattr(self, "_shutting_down", False):
                return
            if hasattr(self, "add_recent_file"):
                self.add_recent_file(self.current_folder_path)
            if callable(on_loaded):
                on_loaded()

        self.source_manager._start_load_worker(demo=True, scale=1.0, append=False, on_success=_after_demo)

    def add_recent_file(self, path: str) -> None:
        from utils.settings_store import add_recent_file as _store_add
        _store_add(self, path)

    def add_recent_project(self, path: str) -> None:
        from utils.settings_store import add_recent_project as _store_add
        _store_add(self, path)

    def rebuild_recent_projects_menu(self) -> None:
        menu = self.ui_objs.get("menu_recent_projects") if hasattr(self, "ui_objs") else None
        if menu is None:
            return
        menu.clear()
        recent = list(getattr(self, "recent_projects", []))
        if not recent:
            add_actions(menu, menu, [(trans.t("menu_recent_projects_empty"), None, {"enabled": False})])
            return
        specs = [(path, lambda checked=False, p=path: self._open_recent_project(p)) for path in recent]
        specs.extend([None, (trans.t("menu_recent_projects_clear"), self._clear_recent_projects)])
        add_actions(menu, menu, specs)

    def _open_recent_project(self, path: str) -> None:
        if not os.path.exists(path):
            show_warning_box(self, trans.t("msg_recent_missing_title"), trans.t("msg_recent_project_missing"))
            if path in getattr(self, "recent_projects", []):
                self.recent_projects.remove(path)
                self.persist_settings()
                self.rebuild_recent_projects_menu()
            return
        self.open_project_path(path)

    def _clear_recent_projects(self) -> None:
        self.recent_projects = []
        self.persist_settings()
        self.rebuild_recent_projects_menu()

    def rebuild_recent_menu(self) -> None:
        menu = self.ui_objs.get("menu_recent") if hasattr(self, "ui_objs") else None
        if menu is None:
            return
        menu.clear()
        restore = add_actions(menu, menu, [(trans.t("action_restore_last_stack_now"),
                                            lambda: self.source_manager.restore_last_stack(manual=True), {"enabled": False}),
                                           None])[0]
        self.ui_objs["action_restore_last_stack_now"] = restore
        recent = list(getattr(self, "recent_files", []))
        if not recent:
            add_actions(menu, menu, [(trans.t("menu_recent_empty"), None, {"enabled": False})])
            return
        specs = []
        for i, entry in enumerate(recent):
            label = entry
            if isinstance(entry, dict):
                paths = entry["paths"]
                label = paths[0] if len(paths) == 1 else trans.t("menu_recent_frame_set").format(
                    path=paths[0], count=len(paths))
            label = label.replace("&", "&&")
            specs.append((f"&{i + 1}  {label}" if i < 9 else label,
                          lambda checked=False, row=entry: self._open_recent_path(row)))
        specs.extend([None, (trans.t("menu_recent_clear"), self._clear_recent_files)])
        add_actions(menu, menu, specs)

    def _refresh_last_stack_action(self) -> None:
        from utils.settings_store import has_last_stack
        self.ui_objs["action_restore_last_stack_now"].setEnabled(has_last_stack())

    def _open_recent_path(self, entry: str | dict) -> None:
        if isinstance(entry, dict):
            self.source_manager.load_frame_files(entry["paths"], linear_raw=entry["linear_raw"])
            return
        if not os.path.exists(entry):
            show_warning_box(self, trans.t("msg_recent_missing_title"), trans.t("msg_recent_missing_text"), entry)
            return
        from core.video_import import is_video_file
        if os.path.isdir(entry):
            self.source_manager.load_image_stack(entry)
        elif is_video_file(entry):
            self.source_manager.load_video_stack(entry)
        else:
            self.source_manager.load_frame_files([entry])

    def _clear_recent_files(self) -> None:
        self.recent_files = []
        self.persist_settings()
        self.rebuild_recent_menu()
