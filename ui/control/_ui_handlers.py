"""Dialog, batch, and generic widget/UI inspection control command handlers."""
import os

from PyQt6 import sip
from PyQt6.QtCore import QTimer
from PyQt6.QtGui import QColor
from PyQt6.QtWidgets import QApplication, QColorDialog, QFileDialog, QLineEdit, QMenu

from core.control.protocol import ControlError
from core.experimental import experimental_enabled
from locales import trans
from ui.control._helpers import (
    MAX_MOUSE_STEPS,
    _boolean,
    _dialog_candidate,
    _integer,
    _invoke,
    _number,
    _path_list,
    _render_state,
    _stack_info,
    _view_state,
    _string,
)
from utils.logging_setup import get_logger

_log = get_logger(__name__)


def _has_rgba(images) -> bool:
    return any(getattr(image, "ndim", 0) == 3 and image.shape[2] == 4 for image in (images or ()))


def _assert_no_crop_or_rgba(window, images) -> None:
    if callable(crop := getattr(window, "_stack_crop_active", None)) and crop():
        raise ControlError("invalid_argument", "Unavailable while stack crop mode is active")
    if _has_rgba(images):
        raise ControlError("invalid_argument", trans.t("transparent_desktop_unsupported").format(path="").strip())


class _UIHandlersMixin:
    """Command handlers for dialogs, batch status, and generic UI automation."""

    @staticmethod
    def _dialog_busy(dialog):
        importing_stack = (getattr(dialog, "_import_busy", False)
                           and getattr(dialog, "_import_mode", None) != "thumbnails")
        if any(getattr(dialog, attr, False) for attr in ("_source_loading", "_busy", "_close_pending")) or importing_stack:
            return True
        if getattr(dialog, "_closing", False) and (
            getattr(dialog, "_pixel_worker", None) is not None or getattr(dialog, "_region_worker", None) is not None
        ):
            return True
        if getattr(getattr(dialog, "sensor_cleanup", None), "_pending", False): return True
        return any(
            getattr(getattr(dialog, attr, None), "isRunning", lambda: False)()
            for attr in ("_worker", "worker", "_export_worker")
        )

    def _window_entries(self):
        return [(name, widget) for name, widget in self._roots().items() if name != "main"]

    def _dialog_list(self):
        managed = {id(d) for d in self._dialogs.values()}
        active_modal, active_window = QApplication.activeModalWidget(), QApplication.activeWindow()
        return [{
            "index": index, "root": name,
            "title": dialog.windowTitle() or dialog.objectName() or type(dialog).__name__,
            "class": "QFileDialog" if isinstance(dialog, QFileDialog) else type(dialog).__name__,
            "visible": True, "modal": bool(dialog.isModal()),
            "popup": name.startswith("popup["), "managed": id(dialog) in managed,
            "active": dialog is active_modal or dialog is active_window,
            "busy": self._dialog_busy(dialog),
        } for index, (name, dialog) in enumerate(self._window_entries())]

    def _existing_dialog(self, name):
        existing = self._dialogs.get(name)
        if existing is not None and not sip.isdeleted(existing):
            if existing.isVisible():
                existing.raise_()
                existing.activateWindow()
                return {"opened": True, "title": existing.windowTitle(), "existing": True}
            self._dialogs.pop(name, None)
            existing.close()
        return None

    def _open_dialog(self, name, dialog):
        if (reused := self._existing_dialog(name)) is not None:
            return reused
        dialog.setModal(False)

        def forget(*_args):
            if self._dialogs.get(name) is dialog:
                self._dialogs.pop(name, None)

        dialog.finished.connect(forget)
        dialog.destroyed.connect(forget)
        if name == "batch":
            dialog.accepted.connect(lambda d=dialog: self._start_batch(d))
        if name in ('settings', 'batch', 'feedback', 'scalebar', 'watermark', 'converter', 'mosaic', 'render_settings', 'welcome'):
            dialog.finished.connect(dialog.deleteLater)
        self._dialogs[name] = dialog
        dialog.show()
        dialog.raise_()
        dialog.activateWindow()
        return {"opened": True, "title": dialog.windowTitle()}

    def _start_batch(self, dialog):
        try:
            self.window._start_batch_from_dialog(dialog)
        except Exception:
            _log.exception("control: batch start failed")

    def _cmd_dialog_open(self, args):
        import importlib

        name = _string(args, "name")
        window = self.window
        if name == "mosaic" and not experimental_enabled(window):
            raise ControlError("invalid_argument", trans.t("experimental_locked_hint"))
        if name in ("depth", "compare"):
            _assert_no_crop_or_rgba(window, getattr(window, "raw_images", None))
        if (reused := self._existing_dialog(name)) is not None:
            return reused
        if name in self._SIMPLE_DIALOGS:
            mod_name, cls_name = self._SIMPLE_DIALOGS[name]
            dialog = getattr(importlib.import_module(mod_name), cls_name)(window)
        elif name == "batch":
            from dialogs.batch import BatchProcessingDialog
            folders = _path_list(args, "folders")
            output_dir = args.get("output_dir")
            if output_dir is not None and (not isinstance(output_dir, str) or not output_dir):
                raise ControlError("invalid_argument", "output_dir must be a path")
            dialog = BatchProcessingDialog(window)
            if folders is not None:
                dialog.add_folders_to_list(folders)
            if output_dir is not None:
                dialog.rb_custom_folder.setChecked(True)
                dialog.custom_folder_path.setText(output_dir)
        elif name == "compare":
            if len(getattr(window, "raw_images", []) or []) < 2:
                raise ControlError("invalid_argument", "Comparison needs at least two loaded frames")
            from dialogs.compare import CompareDialog
            dialog = CompareDialog(window)
        elif name == 'dust':
            raise ControlError('invalid_argument', trans.t('development_unavailable_hint'))
        elif name == "retouch":
            dialog = self._retouch_dialog()
        elif name == "welcome":
            from dialogs.welcome import WelcomeDialog
            dialog = WelcomeDialog(window, main_window=window)
        else:
            raise ControlError("invalid_argument", f"Unknown dialog: {name}")
        return self._open_dialog(name, dialog)

    def _retouch_dialog(self):
        window = self.window
        item = window.output_list.currentItem()
        if item is None and window.output_list.count() == 1:
            item = window.output_list.item(0)
        if item is None:
            raise ControlError("invalid_argument", "Select an output first")
        record = window.output_manager.record_for_item(item)
        if record is not None and record.image is not None and _has_rgba((record.image,)):
            raise ControlError("invalid_argument", trans.t("transparent_desktop_unsupported").format(path="").strip())
        if record is None or not record.retouchable:
            raise ControlError("invalid_argument", "The selected output has no retouchable source")
        from dialogs.retouch import RetouchDialog
        return RetouchDialog(window, record=record, apply_callback=window._apply_retouch_output)

    def _cmd_dialog_list(self, args):
        return {"dialogs": self._dialog_list()}

    def _find_dialog(self, args):
        index = _integer(args, "index", required=False, default=None, minimum=0)
        title = _string(args, "title", required=False)
        root_name = _string(args, "root", required=False)
        entries = self._window_entries()
        if root_name is not None:
            for name, dialog in entries:
                if name == root_name:
                    return dialog
            raise ControlError("not_found", f"No window root: {root_name}")
        if index is not None:
            if index >= len(entries):
                raise ControlError("not_found", f"No window at index {index}")
            return entries[index][1]
        if title is None:
            if len(entries) == 1:
                return entries[0][1]
            if not entries:
                raise ControlError("not_found", "No dialog or popup is open")
            raise ControlError("invalid_argument", "Several windows are open; provide index or title")
        matches = [d for _n, d in entries if title.casefold() in (d.windowTitle() or "").casefold()]
        if not matches:
            raise ControlError("not_found", f"No dialog titled {title!r}")
        if len(matches) > 1:
            raise ControlError("invalid_argument", f"Several dialogs match {title!r}; provide index")
        return matches[0]

    def _cmd_dialog_close(self, args):
        return {"closed": self._find_dialog(args).close()}

    def _cmd_dialog_accept(self, args):
        from PyQt6.QtWidgets import QDialog, QDialogButtonBox, QPushButton
        from dialogs.batch_converter import BatchConverterDialog
        dialog = self._find_dialog(args)
        title = dialog.windowTitle()
        if self._dialog_busy(dialog):
            raise ControlError("busy", "The dialog is still working", "Poll dialog.list until busy is false, then retry.")
        if isinstance(dialog, BatchConverterDialog):
            raise ControlError("unsupported", "The converter has no OK action",
                               "Use ui.click on Convert, or close it with dialog.close.")
        if not hasattr(dialog, "accept"):
            raise ControlError("unsupported", f"{type(dialog).__name__} has no accept()")
        apply_button = getattr(dialog, "btn_apply", None)
        ok_button = getattr(dialog, "btn_start", None)
        if not isinstance(ok_button, QPushButton):
            ok_button = getattr(dialog, "btn_ok", None)
        if not isinstance(ok_button, QPushButton):
            ok_button = next((b.button(QDialogButtonBox.StandardButton.Ok)
                              for b in dialog.findChildren(QDialogButtonBox)
                              if b.button(QDialogButtonBox.StandardButton.Ok) is not None), None)
        has_apply = isinstance(apply_button, QPushButton)
        has_ok = isinstance(ok_button, QPushButton)
        if has_apply:
            if not apply_button.isEnabled():
                if not has_ok:
                    raise ControlError("invalid_argument", "The dialog's Apply action is disabled",
                                       "Complete the dialog's inputs (see ui.tree), then retry.")
            else:
                apply_button.click()
        if has_ok:
            if not has_apply or (not sip.isdeleted(dialog) and dialog.isVisible()):
                if not ok_button.isEnabled():
                    raise ControlError("invalid_argument", "The dialog's OK action is disabled",
                                       "Complete the dialog's inputs (see ui.tree), then retry.")
                ok_button.click()
        elif not has_apply:
            dialog.accept()
        try:
            still_open = dialog.isVisible()
        except RuntimeError:
            still_open = False
        if still_open:
            if getattr(dialog, "_close_result", None) == QDialog.DialogCode.Accepted:
                return {"accepted": True, "title": title}
            if self._dialog_busy(dialog):
                raise ControlError("busy", "The dialog is still working", "Poll dialog.list until busy is false, then retry.")
            raise ControlError("invalid_argument", "The dialog did not accept its inputs",
                               "Check the dialog for invalid inputs or required confirmation.")
        return {"accepted": True, "title": title}

    def _cmd_dialog_reject(self, args):
        dialog = self._find_dialog(args)
        if not hasattr(dialog, "reject"):
            raise ControlError("unsupported", f"{type(dialog).__name__} has no reject()")
        title = dialog.windowTitle()
        dialog.reject()
        return {"rejected": sip.isdeleted(dialog) or not dialog.isVisible(), "title": title}

    def _find_typed_dialog(self, args, cls, not_found_msg, wrong_type_msg, hint=None, *, prefer_active=False):
        index = _integer(args, "index", required=False, default=None, minimum=0)
        title = _string(args, "title", required=False)
        candidates = [w for w in QApplication.topLevelWidgets() if isinstance(w, cls) and _dialog_candidate(w)]
        if prefer_active and not candidates:
            active = QApplication.activeModalWidget()
            if isinstance(active, cls):
                candidates = [active]
        if prefer_active and not candidates:
            raise ControlError("not_found", not_found_msg, hint)
        if index is not None or title is not None:
            dialog = self._find_dialog({"index": index, "title": title})
            if not isinstance(dialog, cls):
                raise ControlError("invalid_argument", wrong_type_msg)
            return dialog
        if not candidates:
            raise ControlError("not_found", not_found_msg, hint)
        if prefer_active:
            active = QApplication.activeModalWidget()
            return active if active in candidates else candidates[-1]
        return candidates[-1]

    def _cmd_dialog_color(self, args):
        value = _string(args, "color")
        color = QColor(value)
        if not color.isValid():
            raise ControlError("invalid_argument", f"Not a color: {value}")
        dialog = self._find_typed_dialog(args, QColorDialog, "No color dialog is open",
                                         "The selected window is not a color dialog")
        dialog.setCurrentColor(color)
        dialog.accept()
        return {"accepted": True, "color": color.name()}

    def _cmd_dialog_file(self, args):
        """Answer a file/directory picker opened by a menu action or dialog."""
        from ui.file_dialogs import native_picker_active
        if native_picker_active():
            raise ControlError("busy", "A native file picker is open")
        path = _string(args, "path", required=False)
        cancel = _boolean(args, "cancel", default=False)
        dialog = self._find_typed_dialog(
            args, QFileDialog, "No file dialog is open",
            "The selected window is not a file dialog",
            "Trigger the action, then poll dialog.list for a QFileDialog entry.",
            prefer_active=True,
        )
        if cancel:
            _invoke(dialog, "reject")
            return {"cancelled": True}
        if not path:
            raise ControlError("invalid_argument", "path is required unless cancel")
        path = os.path.abspath(os.path.expanduser(path))
        try:
            mode = dialog.fileMode()
        except RuntimeError:
            mode = QFileDialog.FileMode.Directory if os.path.isdir(path) else QFileDialog.FileMode.ExistingFile
        if mode == QFileDialog.FileMode.Directory:
            if not os.path.isdir(path):
                raise ControlError("invalid_argument", f"Not a directory: {path}")
            _invoke(dialog, "setDirectory", path)
        else:
            try:
                edit = dialog.findChild(QLineEdit, "fileNameEdit")
            except RuntimeError:
                edit = None
            if edit is not None:
                try:
                    edit.setText(path)
                except RuntimeError:
                    _invoke(dialog, "selectFile", path)
            else:
                _invoke(dialog, "selectFile", path)
        _invoke(dialog, "accept")
        try:
            selected = list(dialog.selectedFiles())
        except RuntimeError:
            selected = [path]
        return {"accepted": True, "path": path, "mode": str(mode.name), "selected": selected}

    def _cmd_batch_state(self, args):
        manager = getattr(self.window, "batch_manager", None)
        thread = getattr(manager, "_thread", None)
        busy = bool(manager is not None and getattr(manager, "_worker", None) is not None
                    and thread is not None and thread.isRunning())
        return {"busy": busy, "results": getattr(manager, "last_results", None),
                "error": getattr(manager, "last_error", None)}

    def _cmd_batch_cancel(self, args):
        worker = getattr(getattr(self.window, "batch_manager", None), "_worker", None)
        if worker is not None:
            worker.cancel()
            return {"cancelling": True}
        return {"cancelling": False}

    def _roots(self):
        from ui.control_surface import window_roots
        return window_roots(self.window)

    def _select_roots(self, window_name):
        roots = self._roots()
        if window_name:
            if window_name not in roots:
                raise ControlError("not_found", f"Unknown window: {window_name}")
            return {window_name: roots[window_name]}
        return roots

    def _resolve_target(self, args, *, required=True, allow_focus=False):
        from ui.control_surface import resolve_path
        path = _string(args, "path", required=required)
        if path:
            return path, resolve_path(self._roots(), path)
        if allow_focus:
            widget = QApplication.focusWidget()
            if widget is None:
                raise ControlError("not_found", "No widget has focus")
            return None, widget
        return None, self._roots()["main"]

    def _schedule_trigger(self, action, *, retry_on_picker=False):
        from ui.file_dialogs import control_picker_context, native_picker_active

        def fire():
            if sip.isdeleted(action) or sip.isdeleted(self.window) or getattr(self.window, '_shutting_down', False):
                return
            if retry_on_picker and (native_picker_active() or isinstance(QApplication.activeModalWidget(), QFileDialog)):
                QTimer.singleShot(100, fire)
                return
            with control_picker_context():
                action.trigger()

        QTimer.singleShot(100, fire)

    def _cmd_ui_actions(self, args):
        from ui.control_surface import action_catalog
        return {"actions": action_catalog(self.window)}

    def _cmd_ui_trigger(self, args):
        from ui.control_surface import find_action
        from ui.file_dialogs import native_picker_active
        key = _string(args, "key")
        if native_picker_active() or isinstance(QApplication.activeModalWidget(), QFileDialog):
            raise ControlError("busy", "A file picker is open")
        action = find_action(self.window, key)
        if action is None or not hasattr(action, "trigger"):
            raise ControlError("not_found", f"Unknown action: {key}")
        if not action.isEnabled():
            raise ControlError("busy", f"Action is disabled: {key}")
        self._schedule_trigger(action, retry_on_picker=True)
        return {"scheduled": True, "key": key}

    def _cmd_ui_tree(self, args):
        from ui.control_surface import widget_tree
        window = _string(args, "window", required=False)
        depth = _integer(args, "depth", required=False, default=8)
        roots = self._select_roots(window)
        if window:
            return widget_tree(roots[window], depth, window)
        return [widget_tree(root, depth, name) for name, root in roots.items()]

    def _cmd_ui_find(self, args):
        from ui.control_surface import find_widgets
        object_name = _string(args, "control_id", required=False) or _string(args, "object_name", required=False)
        return {"matches": find_widgets(
            self._select_roots(_string(args, "window", required=False)),
            object_name, _string(args, "class", required=False), _string(args, "text", required=False),
        )}

    def _cmd_ui_click(self, args):
        from ui.control_surface import click_widget
        _, widget = self._resolve_target(args)
        return click_widget(widget, asynchronous=_boolean(args, "async", default=False))

    def _cmd_ui_set(self, args):
        from ui.control_surface import set_widget_value
        path, widget = self._resolve_target(args)
        if "value" not in args:
            raise ControlError("invalid_argument", "value is required")
        return {"path": path, "value": set_widget_value(widget, args["value"])}

    def _cmd_ui_grab(self, args):
        from ui.control_surface import grab_widget
        output = _string(args, "output")
        _, widget = self._resolve_target(args, required=False)
        return grab_widget(widget, output)

    def _cmd_ui_context(self, args):
        from ui.control_surface import root_context
        return {
            **root_context(self.window),
            "view": _view_state(self.window),
            "stack": _stack_info(self.window),
            "render": _render_state(self.window),
            "dialogs": self._dialog_list(),
        }

    def _cmd_ui_focus(self, args):
        from ui.control_surface import focus_widget
        path, widget = self._resolve_target(args)
        return {"path": path, **focus_widget(widget)}

    def _cmd_ui_menu(self, args):
        """List or trigger actions in the open context menu."""
        menu = QApplication.activePopupWidget()
        if not isinstance(menu, QMenu):
            candidates = [w for w in QApplication.topLevelWidgets() if isinstance(w, QMenu) and w.isVisible()]
            menu = candidates[-1] if candidates else None
        if menu is None:
            raise ControlError("not_found", "No context menu is open")
        menu_actions = menu.actions()
        actions = [{
            "index": i, "text": a.text(), "enabled": bool(a.isEnabled()),
            "separator": bool(a.isSeparator()), "checkable": bool(a.isCheckable()),
            "checked": bool(a.isChecked()), "submenu": a.menu() is not None,
            "shortcut": a.shortcut().toString(),
        } for i, a in enumerate(menu_actions)]
        if "action" not in args and "index" not in args:
            return {"title": menu.title(), "actions": actions}
        action = args.get("action")
        if action is not None:
            selected = next((a for a in menu_actions if a.text().casefold() == str(action).casefold()), None)
            if selected is None:
                raise ControlError("not_found", f"No menu action: {action}")
        else:
            index = _integer(args, "index", required=True, minimum=0)
            if index >= len(menu_actions):
                raise ControlError("not_found", f"No menu action at {index}")
            selected = menu_actions[index]
        if not selected.isEnabled() or selected.isSeparator():
            raise ControlError("busy", "Menu action is not usable")
        idx = menu_actions.index(selected)
        if selected.menu() is not None:
            menu.setActiveAction(selected)
            return {"opened": selected.text(), "index": idx}
        self._schedule_trigger(selected)
        return {"scheduled": True, "triggered": selected.text(), "index": idx}

    def _cmd_ui_mouse(self, args):
        from ui.control_surface import send_mouse
        steps = _integer(args, "steps", required=True, default=12, minimum=1)
        if steps > MAX_MOUSE_STEPS:
            raise ControlError("invalid_argument", f"steps must be between 1 and {MAX_MOUSE_STEPS}")
        action = _string(args, "action", choices=(
            "click", "double_click", "right_click", "middle_click",
            "press", "release", "move", "drag", "wheel"))
        _, widget = self._resolve_target(args)
        return send_mouse(
            widget, action, x=_number(args, "x", default=0), y=_number(args, "y", default=0),
            to_x=_number(args, "to_x"), to_y=_number(args, "to_y"), steps=steps,
            button=args.get("button", "left"), modifiers=args.get("modifiers"),
            delta=_number(args, "delta", default=-120),
        )

    def _cmd_ui_key(self, args):
        from ui.control_surface import send_key
        _, widget = self._resolve_target(args, required=False, allow_focus=True)
        action = _string(args, "action", required=False, default="click", choices=("click", "press", "release"))
        key, text = args.get("key"), args.get("text")
        if key is None and text is None:
            raise ControlError("invalid_argument", "Provide key or text")
        return send_key(widget, key=key, text=text, action=action, modifiers=args.get("modifiers"))

    def _cmd_ui_type(self, args):
        from ui.control_surface import send_key
        text = _string(args, "text", required=False)
        if text is None or not isinstance(text, str):
            raise ControlError("invalid_argument", "text is required")
        _, widget = self._resolve_target(args, required=False, allow_focus=True)
        result = send_key(widget, text=text)
        if _boolean(args, "submit", default=False):
            send_key(widget, key="Enter")
            result["submitted"] = True
        return result
