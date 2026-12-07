"""Addressable widget tree and generic interactions for the control channel."""
from PyQt6.QtCore import QEvent, QPoint, QPointF, QTimer, Qt
from PyQt6.QtGui import QAction, QContextMenuEvent, QKeyEvent, QKeySequence, QMouseEvent, QWheelEvent
from PyQt6.QtTest import QTest
from PyQt6.QtWidgets import (
    QAbstractButton, QAbstractItemView, QAbstractScrollArea, QApplication, QComboBox,
    QDoubleSpinBox, QLineEdit, QListWidget, QPlainTextEdit, QSlider, QSpinBox,
    QStackedWidget, QTabWidget, QTextEdit, QWidget,
)


def _clean(text):
    return " ".join(str(text or "").split())


def _text_of(widget):
    for attr in ("text", "title", "windowTitle"):
        val = getattr(widget, attr, None)
        if callable(val):
            try:
                val = val()
            except TypeError:
                continue
        if isinstance(val, str) and val:
            return _clean(val)
    return _clean(widget.currentText()) if isinstance(widget, QComboBox) else ""


def _json_safe(value):
    if isinstance(value, (str, int, float, bool)) or value is None:
        return value
    if isinstance(value, (list, tuple)):
        return [_json_safe(item) for item in value]
    if isinstance(value, dict):
        return {str(k): _json_safe(v) for k, v in value.items()}
    return str(value)


def _value_of(widget):
    if isinstance(widget, QAbstractButton):
        return bool(widget.isChecked())
    if isinstance(widget, QComboBox):
        return _json_safe(widget.currentData())
    if isinstance(widget, QDoubleSpinBox):
        return float(widget.value())
    if isinstance(widget, (QSpinBox, QSlider)):
        return int(widget.value())
    if isinstance(widget, QLineEdit):
        return widget.text()
    if isinstance(widget, (QPlainTextEdit, QTextEdit)):
        return {"text_length": len(widget.toPlainText())}
    if isinstance(widget, (QTabWidget, QStackedWidget)):
        return int(widget.currentIndex())
    if isinstance(widget, QListWidget):
        return {"row": int(widget.currentRow()), "count": int(widget.count())}
    return None


def _widget_children(widget):
    return [c for c in widget.children() if isinstance(c, QWidget) and not c.isWindow()]


def control_id(widget):
    value = widget.property("controlId")
    return value if isinstance(value, str) and value else ""


def _segment(widget, index):
    name = control_id(widget) or widget.objectName()
    return name.replace("/", "_") if name else f"{type(widget).__name__}[{index}]"


def _summary(widget, path):
    origin = widget.mapToGlobal(QPoint(0, 0))
    node = {
        "path": path, "class": type(widget).__name__, "object_name": widget.objectName() or None,
        "control_id": control_id(widget) or None, "text": _text_of(widget),
        "enabled": bool(widget.isEnabled()), "visible": bool(widget.isVisible()),
        "focus": bool(widget.hasFocus()), "value": _value_of(widget),
        "geometry": {"x": int(widget.x()), "y": int(widget.y()),
                     "width": int(widget.width()), "height": int(widget.height())},
        "global_origin": [int(origin.x()), int(origin.y())],
    }
    if isinstance(widget, QAbstractButton) and widget.isCheckable():
        node["checkable"] = True
        node["checked"] = bool(widget.isChecked())
    if isinstance(widget, QTabWidget):
        node["tabs"] = [{"text": widget.tabText(i), "enabled": widget.isTabEnabled(i),
                         "visible": widget.isTabVisible(i)} for i in range(widget.count())]
    return node


def _menu_leaf_actions(window):
    leaves = []

    def walk(menu, path):
        for action in menu.actions():
            if action.isSeparator():
                continue
            submenu = action.menu()
            if submenu is not None:
                walk(submenu, path + [action.text()])
            else:
                leaves.append((action, path))

    menu_bar = window.menuBar() if hasattr(window, "menuBar") else None
    if menu_bar is not None:
        walk(menu_bar, [])
    return leaves


def _action_entry(key, action, source, menu=None):
    return {
        "key": key, "text": _clean(action.text()), "enabled": bool(action.isEnabled()),
        "checkable": bool(action.isCheckable()), "checked": bool(action.isChecked()),
        "shortcut": action.shortcut().toString(), "source": source, "menu": menu,
    }


def action_catalog(window):
    """Every menu action: stable ``ui_objs`` keys plus dynamic menu leaves."""
    actions, seen = [], set()
    for key, value in (getattr(window, "ui_objs", None) or {}).items():
        if isinstance(value, QAction):
            seen.add(id(value))
            actions.append(_action_entry(key, value, "catalog"))
    for index, (action, path) in enumerate(_menu_leaf_actions(window)):
        if id(action) not in seen:
            parts = [_clean(p).replace("&", "") for p in path if _clean(p)]
            actions.append(_action_entry(f"menu_action_{index}", action, "menu", " / ".join(parts)))
    return sorted(actions, key=lambda item: item["key"])


def find_action(window, key):
    """Resolve a catalog key to its QAction (including dynamic menu leaves)."""
    action = (getattr(window, "ui_objs", None) or {}).get(key)
    if isinstance(action, QAction):
        return action
    if key.startswith("menu_action_"):
        try:
            index = int(key.rsplit("_", 1)[1])
        except ValueError:
            return None
        leaves = _menu_leaf_actions(window)
        if 0 <= index < len(leaves):
            return leaves[index][0]
    return None


def window_roots(window):
    """Main window plus every visible top-level dialog and popup."""
    roots = {"main": window}
    dialogs, popups = [], []
    dialog_types = (Qt.WindowType.Dialog, Qt.WindowType.Window, Qt.WindowType.Tool)
    for widget in QApplication.topLevelWidgets():
        if isinstance(widget, QWidget) and widget is not window and widget.isVisible():
            wtype = widget.windowType()
            if wtype in dialog_types:
                dialogs.append(widget)
            elif wtype == Qt.WindowType.Popup:
                popups.append(widget)
    dialogs.sort(key=lambda w: (_clean(w.windowTitle()), id(w)))
    popups.sort(key=lambda w: (_clean(w.objectName()), _clean(w.windowTitle()), id(w)))
    for i, dialog in enumerate(dialogs):
        roots[f"dialog[{i}]"] = dialog
    for i, popup in enumerate(popups):
        roots[f"popup[{i}]"] = popup
    return roots


def path_for(roots, widget):
    """Path of *widget* from a known root, or ``None`` if it is not exposed."""
    if widget is None:
        return None

    def search(root, path):
        if root is widget:
            return path
        for child, segment in _child_segments(root):
            if found := search(child, f"{path}/{segment}"):
                return found
        return None

    for name, root in roots.items():
        if found := search(root, name):
            return found
    return None


def root_context(window):
    """Where the agent currently is: active window, modal, focus, roots."""
    roots = window_roots(window)
    active = QApplication.activeModalWidget()
    level = "modal" if active is not None else "main"
    if active is None:
        active = QApplication.activePopupWidget()
        if active is not None:
            level = "popup"
        else:
            active = QApplication.activeWindow() or window
            if active is not window:
                level = "dialog"
    focus = QApplication.focusWidget() or window.focusWidget()
    dialogs = [
        {"root": name, "title": _clean(root.windowTitle()), "class": type(root).__name__,
         "modal": bool(root.isModal())}
        for name, root in roots.items() if name != "main"
    ]
    return {
        "level": level,
        "active": {
            "root": next((n for n, r in roots.items() if r is active), None),
            "path": path_for(roots, active),
            "title": _clean(active.windowTitle()) if active else "",
            "class": type(active).__name__ if active else None,
        },
        "focus": {
            "path": path_for(roots, focus),
            "class": type(focus).__name__ if focus else None,
            "object_name": focus.objectName() if focus else None,
            "control_id": control_id(focus) if focus else None,
            "text": _text_of(focus) if focus else "",
        },
        "roots": list(roots),
        "dialogs": dialogs,
    }


def widget_tree(root, max_depth=6, path="root"):
    def build(widget, cur_path, depth):
        node = _summary(widget, cur_path)
        node["children"] = (
            [build(child, f"{cur_path}/{seg}", depth - 1) for child, seg in _child_segments(widget)]
            if depth > 0 else []
        )
        return node

    return build(root, path, max_depth)


def _child_segments(widget):
    counts, base_segments = {}, []
    for child in _widget_children(widget):
        cls_name = type(child).__name__
        idx = counts.get(cls_name, 0)
        counts[cls_name] = idx + 1
        base_segments.append((child, _segment(child, idx)))
    totals, seen = {}, {}
    for _, seg in base_segments:
        totals[seg] = totals.get(seg, 0) + 1
    for child, seg in base_segments:
        if totals[seg] == 1:
            yield child, seg
        else:
            occ = seen.get(seg, 0)
            seen[seg] = occ + 1
            yield child, f"{seg}[{occ}]"


def resolve_path(roots, path):
    if not isinstance(path, str) or not path.strip():
        raise ValueError("Widget path is required")
    parts = [part for part in path.strip("/").split("/") if part]
    if not parts:
        raise ValueError("Widget path is required")
    widget = roots.get(parts[0])
    if widget is None:
        raise KeyError(f"Unknown window root: {parts[0]}")
    for part in parts[1:]:
        widget = next((c for c, seg in _child_segments(widget) if seg == part), None)
        if widget is None:
            raise KeyError(f"Widget not found: {part}")
    return widget


def find_widgets(roots, object_name=None, class_name=None, text=None):
    matches = []

    def walk(widget, path, depth):
        node = _summary(widget, path)
        if ((not object_name or node["object_name"] == object_name or node["control_id"] == object_name)
                and (not class_name or node["class"] == class_name)
                and (not text or text.casefold() in (node["text"] or "").casefold())):
            matches.append(node)
        if depth > 0:
            for child, seg in _child_segments(widget):
                walk(child, f"{path}/{seg}", depth - 1)

    for name, root in roots.items():
        walk(root, name, 24)
    return matches


def set_widget_value(widget, value):
    if isinstance(widget, QComboBox):
        index = widget.findData(value)
        if index < 0:
            index = widget.findText(str(value))
        if index < 0:
            raise ValueError(f"Value not in combo; options: {[widget.itemText(i) for i in range(widget.count())]}")
        widget.setCurrentIndex(index)
        return _json_safe(widget.currentData())
    if isinstance(widget, QAbstractButton):
        if not widget.isCheckable():
            raise ValueError("Button is not checkable; use ui.click")
        widget.setChecked(bool(value))
        return bool(widget.isChecked())
    if isinstance(widget, QDoubleSpinBox):
        widget.setValue(float(value))
        return float(widget.value())
    if isinstance(widget, (QSpinBox, QSlider)):
        widget.setValue(int(value))
        return int(widget.value())
    if isinstance(widget, QLineEdit):
        widget.setText(str(value))
        return widget.text()
    if isinstance(widget, (QPlainTextEdit, QTextEdit)):
        widget.setPlainText(str(value))
        return {"text_length": len(widget.toPlainText())}
    if isinstance(widget, QTabWidget):
        if isinstance(value, bool) or (isinstance(value, float) and not value.is_integer()):
            raise ValueError("Tab index must be an integer")
        index = int(value)
        if not 0 <= index < widget.count():
            raise ValueError(f"Tab index out of range: {index}")
        if not widget.isTabEnabled(index) or not widget.isTabVisible(index):
            raise ValueError(f"Tab is unavailable: {index}")
        widget.setCurrentIndex(index)
        return int(widget.currentIndex())
    if isinstance(widget, QStackedWidget):
        widget.setCurrentIndex(int(value))
        return int(widget.currentIndex())
    if isinstance(widget, QListWidget):
        widget.setCurrentRow(int(value))
        return {"row": int(widget.currentRow()), "count": int(widget.count())}
    raise TypeError(f"Cannot set a value on {type(widget).__name__}")


def _item_view_columns(view, model):
    try:
        return int(model.columnCount(view.rootIndex()))
    except (TypeError, AttributeError):
        counter = getattr(view, "columnCount", None)
        try:
            return int(counter()) if callable(counter) else 1
        except TypeError:
            return 1


def _scroll_item_view(view, model, widget):
    columns = max(1, _item_view_columns(view, model))
    pending = [view.rootIndex()]
    while pending:
        root = pending.pop()
        for row in range(model.rowCount(root)):
            for col in range(columns):
                index = model.index(row, col, root)
                iw = view.indexWidget(index)
                if iw is not None and (iw is widget or iw.isAncestorOf(widget)):
                    view.scrollTo(index)
                    return
                if model.hasChildren(index):
                    pending.append(index)


def ensure_visible(widget):
    """Scroll a widget into view so synthetic mouse coordinates hit it."""
    parent = widget.parentWidget()
    while parent is not None:
        if isinstance(parent, QAbstractItemView):
            if (model := parent.model()) is not None:
                _scroll_item_view(parent, model, widget)
        elif isinstance(parent, QAbstractScrollArea):
            if callable(scroller := getattr(parent, "ensureWidgetVisible", None)):
                scroller(widget)
        parent = parent.parentWidget()


_MODIFIERS = {
    "ctrl": "ControlModifier", "control": "ControlModifier", "shift": "ShiftModifier",
    "alt": "AltModifier", "meta": "MetaModifier", "win": "MetaModifier",
}
_MOUSE_BUTTONS = {
    "left": Qt.MouseButton.LeftButton,
    "right": Qt.MouseButton.RightButton,
    "middle": Qt.MouseButton.MiddleButton,
}


def _modifiers(value):
    if value is None:
        return Qt.KeyboardModifier.NoModifier
    result = Qt.KeyboardModifier.NoModifier
    for item in (value.split("+") if isinstance(value, str) else list(value)):
        name = str(item).strip().casefold()
        if name:
            attr = _MODIFIERS.get(name)
            if attr is None:
                raise ValueError(f"Unknown modifier: {item}")
            result |= getattr(Qt.KeyboardModifier, attr)
    return result


def _button(value):
    name = str(value or "left").casefold()
    if name not in _MOUSE_BUTTONS:
        raise ValueError(f"Unknown mouse button: {value}")
    return _MOUSE_BUTTONS[name]


def _global_point(widget, point):
    return QPointF(widget.mapToGlobal(point))


def _send_mouse_event(widget, kind, point, btn, buttons, modifiers):
    QApplication.sendEvent(
        widget, QMouseEvent(kind, QPointF(point), _global_point(widget, point), btn, buttons, modifiers)
    )


def send_mouse(widget, action, x=0, y=0, to_x=None, to_y=None,
               steps=12, button="left", modifiers=None, delta=-120):
    """Send real Qt mouse events to *widget* (coordinates are widget-local)."""
    ensure_visible(widget)
    modifiers = _modifiers(modifiers)
    mouse_button = _button(button)
    start = QPoint(int(x), int(y))
    widget.setFocus(Qt.FocusReason.MouseFocusReason)
    if action in ("click", "right_click", "middle_click"):
        if action == "right_click":
            mouse_button = Qt.MouseButton.RightButton
        elif action == "middle_click":
            mouse_button = Qt.MouseButton.MiddleButton
        QTest.mouseClick(widget, mouse_button, modifiers, start)
        if mouse_button == Qt.MouseButton.RightButton:
            target, pos = widget, start
            if isinstance(widget, QAbstractScrollArea):
                viewport = widget.viewport()
                vp_pos = viewport.mapFrom(widget, start)
                if viewport.rect().contains(vp_pos):
                    target, pos = viewport, vp_pos
            QApplication.postEvent(target, QContextMenuEvent(
                QContextMenuEvent.Reason.Mouse, pos, target.mapToGlobal(pos), modifiers))
        return {"action": action, "x": start.x(), "y": start.y()}
    if action == "double_click":
        QTest.mouseDClick(widget, mouse_button, modifiers, start)
        return {"action": action, "x": start.x(), "y": start.y()}
    if action in ("press", "release"):
        fn = QTest.mousePress if action == "press" else QTest.mouseRelease
        fn(widget, mouse_button, modifiers, start)
        return {"action": action, "x": start.x(), "y": start.y()}
    if action == "move":
        _send_mouse_event(widget, QEvent.Type.MouseMove, start,
                          Qt.MouseButton.NoButton, Qt.MouseButton.NoButton, modifiers)
        return {"action": action, "x": start.x(), "y": start.y()}
    if action == "drag":
        if to_x is None or to_y is None:
            raise ValueError("drag requires to_x and to_y")
        end, steps = QPoint(int(to_x), int(to_y)), max(1, int(steps))
        _send_mouse_event(widget, QEvent.Type.MouseButtonPress, start, mouse_button, mouse_button, modifiers)
        for i in range(1, steps + 1):
            pt = QPoint(round(start.x() + (end.x() - start.x()) * i / steps),
                        round(start.y() + (end.y() - start.y()) * i / steps))
            _send_mouse_event(widget, QEvent.Type.MouseMove, pt, Qt.MouseButton.NoButton, mouse_button, modifiers)
        _send_mouse_event(widget, QEvent.Type.MouseButtonRelease, end,
                          mouse_button, Qt.MouseButton.NoButton, modifiers)
        return {"action": action, "from": [start.x(), start.y()], "to": [end.x(), end.y()], "steps": steps}
    if action == "wheel":
        QApplication.sendEvent(widget, QWheelEvent(
            QPointF(start), _global_point(widget, start), QPoint(0, 0), QPoint(0, int(delta)),
            Qt.MouseButton.NoButton, modifiers, Qt.ScrollPhase.NoScrollPhase, False))
        return {"action": action, "x": start.x(), "y": start.y(), "delta": int(delta)}
    raise ValueError(f"Unknown mouse action: {action}")


_KEY_ALIASES = {
    "enter": Qt.Key.Key_Return, "return": Qt.Key.Key_Return,
    "esc": Qt.Key.Key_Escape, "escape": Qt.Key.Key_Escape,
    "space": Qt.Key.Key_Space, "tab": Qt.Key.Key_Tab, "backtab": Qt.Key.Key_Backtab,
    "backspace": Qt.Key.Key_Backspace, "delete": Qt.Key.Key_Delete,
    "up": Qt.Key.Key_Up, "down": Qt.Key.Key_Down, "left": Qt.Key.Key_Left, "right": Qt.Key.Key_Right,
    "home": Qt.Key.Key_Home, "end": Qt.Key.Key_End,
    "pageup": Qt.Key.Key_PageUp, "pagedown": Qt.Key.Key_PageDown,
}
_KEY_ACTIONS = {"click": QTest.keyClick, "press": QTest.keyPress, "release": QTest.keyRelease}


def _key(key_value):
    name = str(key_value).strip()
    if not name:
        raise ValueError("key is required")
    if (alias := _KEY_ALIASES.get(name.casefold())) is not None:
        return alias, Qt.KeyboardModifier.NoModifier
    seq = QKeySequence(name)
    if len(seq):
        return seq[0].key(), seq[0].keyboardModifiers()
    if (candidate := getattr(Qt.Key, f"Key_{name}", None)) is None:
        raise ValueError(f"Unknown key: {key_value}")
    return candidate, Qt.KeyboardModifier.NoModifier


def _type_text(widget, text):
    pending = []

    def flush():
        if pending:
            QTest.keyClicks(widget, "".join(pending))
            pending.clear()

    index = 0
    while index < len(text):
        char = text[index]
        if 0x20 <= ord(char) <= 0x7e:
            pending.append(char)
        elif char in "\r\n\t":
            flush()
            if char == "\r" and index + 1 < len(text) and text[index + 1] == "\n":
                index += 1
            QTest.keyClick(widget, Qt.Key.Key_Tab if char == "\t" else Qt.Key.Key_Return)
        else:
            flush()
            for kind in (QEvent.Type.KeyPress, QEvent.Type.KeyRelease):
                QApplication.sendEvent(widget, QKeyEvent(kind, Qt.Key.Key_unknown, Qt.KeyboardModifier.NoModifier, char))
        index += 1
    flush()


def send_key(widget, key=None, text=None, action="click", modifiers=None):
    """Send a key press/click/release or type *text* into *widget*."""
    if text is not None:
        if not isinstance(text, str):
            raise ValueError("text must be a string")
        for char in text:
            code = ord(char)
            if (code < 0x20 and char not in "\r\n\t") or code == 0x7f:
                raise ValueError(f"Unsupported text character U+{code:04X}")
        ensure_visible(widget)
        widget.setFocus(Qt.FocusReason.OtherFocusReason)
        _type_text(widget, text)
        return {"typed": text}
    key_code, key_modifiers = _key(key)
    key_modifiers |= _modifiers(modifiers)
    if (fn := _KEY_ACTIONS.get(action)) is None:
        raise ValueError(f"Unknown key action: {action}")
    ensure_visible(widget)
    widget.setFocus(Qt.FocusReason.OtherFocusReason)
    fn(widget, key_code, key_modifiers)
    return {"key": str(key), "action": action, "modifiers": int(key_modifiers.value)}


def focus_widget(widget):
    ensure_visible(widget)
    window = widget.window()
    if window is not None:
        window.raise_()
        window.activateWindow()
    widget.setFocus(Qt.FocusReason.OtherFocusReason)
    focused = bool(widget.hasFocus()) or (window is not None and window.focusWidget() is widget)
    return {"focused": focused}


def click_widget(widget, asynchronous=False):
    if isinstance(widget, QAbstractButton):
        if asynchronous:
            from PyQt6 import sip

            def fire():
                if not sip.isdeleted(widget) and widget.isVisible():
                    from utils.file_dialogs import control_picker_context
                    with control_picker_context():
                        widget.click()

            QTimer.singleShot(100, fire)
            return {"scheduled": True}
        widget.click()
        return {"clicked": True}
    if isinstance(widget, QComboBox):
        widget.showPopup()
        return {"clicked": True, "popup": True}
    if isinstance(widget, QAbstractItemView):
        raise TypeError("Use ui.set to choose a row")
    raise TypeError(f"Cannot click {type(widget).__name__}")


def grab_widget(widget, output):
    pixmap = widget.grab()
    if pixmap.isNull():
        raise ValueError("Widget produced an empty image")
    if not pixmap.save(str(output)):
        raise OSError(f"Could not write screenshot: {output}")
    return {"path": str(output), "width": pixmap.width(), "height": pixmap.height()}
