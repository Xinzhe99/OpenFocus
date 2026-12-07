"""Record committed GUI actions without collecting user-entered content."""
import re
import weakref

from PyQt6 import sip
from PyQt6.QtCore import QEvent, QObject, QTimer, Qt
from PyQt6.QtGui import QAction
from PyQt6.QtWidgets import (
    QAbstractButton, QAbstractItemView, QAbstractSlider, QAbstractSpinBox, QApplication,
    QComboBox, QDoubleSpinBox, QLineEdit, QMenu, QMenuBar, QSpinBox, QTabBar,
)

from utils.logging_setup import log_action

_NAME = re.compile(r'^[A-Za-z_][A-Za-z_0-9]*$')
_INPUT_EVENTS = frozenset((
    QEvent.Type.MouseButtonPress, QEvent.Type.MouseButtonRelease, QEvent.Type.MouseButtonDblClick,
    QEvent.Type.KeyPress, QEvent.Type.KeyRelease, QEvent.Type.Shortcut, QEvent.Type.Wheel,
))
_MOUSE_MOVE = QEvent.Type.MouseMove
_FILTERED_EVENTS = _INPUT_EVENTS | frozenset((_MOUSE_MOVE,))
_CANVAS_GESTURE_EVENTS = frozenset((
    QEvent.Type.MouseButtonPress, QEvent.Type.MouseMove,
    QEvent.Type.MouseButtonRelease, QEvent.Type.Wheel,
))
_CANVAS_MODULES = frozenset((
    'widgets.magnifier_label', 'widgets.wipe_compare',
    'widgets.compare_canvas', 'widgets.depth_surface',
))
_BUCKET_NAMES = ('actions', 'menu_actions', 'buttons', 'tabs', 'combos', 'views')
_ARM_RULES = (
    (QAbstractButton, (QEvent.Type.KeyPress, QEvent.Type.KeyRelease, QEvent.Type.Shortcut), 'buttons'),
    (QTabBar, (QEvent.Type.MouseButtonPress, QEvent.Type.MouseButtonRelease, QEvent.Type.KeyPress), 'tabs'),
    (QComboBox, None, 'combos'),
    (QAbstractItemView, (QEvent.Type.MouseButtonRelease, QEvent.Type.MouseButtonDblClick), 'views'),
)


def _is_canvas(widget):
    cls = type(widget)
    return cls.__module__ in _CANVAS_MODULES or (
        cls.__module__ == 'dialogs.retouch' and cls.__name__ == '_RetouchCanvas')


def _identifier(obj):
    parts, current = [], obj
    while current is not None:
        parent = current.parent()
        if parent is None:
            parts.append(type(current).__name__)
            break
        name = None
        for key, value in vars(parent).items():
            if _NAME.fullmatch(key) and value is current:
                name = key
                break
            if key == 'ui_objs' and isinstance(value, dict):
                for item_key, item in value.items():
                    if item is current and isinstance(item_key, str) and _NAME.fullmatch(item_key):
                        name = f'{key}.{item_key}'
                        break
            if name:
                break
        if name is None:
            siblings = [c for c in parent.children() if type(c) is type(current)]
            name = f'{type(current).__name__}{siblings.index(current)}'
        parts.append(name)
        current = parent
        if isinstance(current, QApplication):
            break
    return '.'.join(reversed(parts))


class _ActivityLogger(QObject):
    def __init__(self, window):
        super().__init__(window)
        self._input_depth = 0
        self._connected = set()
        self._connections = {}
        self._spin_start = {}
        self._slider_start = {}
        self._text_dirty = set()
        self._prelogged = set()
        self._pressed = set()
        self._armed_by_level = {}
        self._app_thread = QApplication.instance().thread()
        self._disarm_timer = QTimer(self, singleShot=True, interval=0)
        self._disarm_timer.timeout.connect(self._clear_armed)
        self._gestures = weakref.WeakKeyDictionary()
        self._identifier_cache = weakref.WeakKeyDictionary()
        self._connect_tree(window)
        QApplication.instance().installEventFilter(self)

    def begin_input(self, event):
        if event.type() in _INPUT_EVENTS:
            self._input_depth += 1
            return True
        return False

    def end_input(self):
        self._input_depth -= 1

    def _level_buckets(self, level: int):
        buckets = self._armed_by_level.get(level)
        if buckets is None:
            buckets = {name: set() for name in _BUCKET_NAMES}
            self._armed_by_level[level] = buckets
        return buckets

    def _arm(self, bucket_name: str, obj):
        self._level_buckets(self._app_thread.loopLevel())[bucket_name].add(obj)
        self._disarm_timer.start()

    def _consume_armed(self, bucket_name: str, obj) -> bool:
        for level in sorted(self._armed_by_level, reverse=True):
            bucket = self._armed_by_level[level][bucket_name]
            if obj in bucket:
                bucket.clear() if bucket_name == 'menu_actions' else bucket.discard(obj)
                return True
        return False

    def _clear_armed(self, force: bool = False):
        if force:
            self._armed_by_level.clear()
            return
        cur = self._app_thread.loopLevel()
        for level in [lv for lv in self._armed_by_level if lv >= cur]:
            self._armed_by_level.pop(level, None)

    def _cached_identifier(self, widget):
        try:
            parent = widget.parent()
            cached = self._identifier_cache.get(widget)
            if cached is not None and cached[0] is parent:
                return cached[1]
            ident = _identifier(widget)
            self._identifier_cache[widget] = (parent, ident)
            return ident
        except TypeError:
            return _identifier(widget)

    def _record(self, widget, **details):
        log_action('ui.action', control=self._cached_identifier(widget), **details)

    def _connect_tree(self, root):
        self._connect(root)
        for child in root.findChildren(QObject):
            self._connect(child)

    def _connect(self, obj):
        if obj in self._connected:
            return
        extra = None
        if isinstance(obj, QAction):
            signal, handler = obj.triggered, lambda checked=False, a=obj: self._triggered(a, checked, 'actions', 'menu_actions')
        elif isinstance(obj, QAbstractButton):
            signal, handler = obj.clicked, lambda checked=False, b=obj: self._triggered(b, checked, 'buttons')
        elif isinstance(obj, QComboBox):
            signal, handler = obj.activated, lambda idx, c=obj: self._combo(c, idx)
        elif isinstance(obj, (QSpinBox, QDoubleSpinBox)):
            signal, handler = obj.editingFinished, lambda s=obj: self._range_finished(s, self._spin_start)
        elif (isinstance(obj, QLineEdit) and obj.echoMode() == QLineEdit.EchoMode.Normal
              and not isinstance(obj.parent(), QAbstractSpinBox)):
            signal, handler = obj.editingFinished, lambda e=obj: self._text_finished(e)
            extra_handler = lambda _t, e=obj: self._text_dirty.add(e)
            obj.textEdited.connect(extra_handler)
            extra = (obj.textEdited, extra_handler)
        elif isinstance(obj, QAbstractItemView):
            signal, handler = obj.clicked, lambda idx, v=obj: self._item_clicked(v, idx)
        elif isinstance(obj, QTabBar):
            signal, handler = obj.currentChanged, lambda idx, t=obj: self._tab_changed(t, idx)
        elif isinstance(obj, QAbstractSlider):
            signal, handler = obj.sliderReleased, lambda s=obj: self._range_finished(s, self._slider_start)
        else:
            return
        logger_ref = weakref.ref(self)

        def destroyed(_obj=None):
            if (logger := logger_ref()) is not None:
                logger._forget(obj)

        signal.connect(handler)
        obj.destroyed.connect(destroyed)
        self._connected.add(obj)
        self._connections[obj] = (signal, handler, destroyed, extra)

    def _forget(self, obj):
        self._connections.pop(obj, None)
        for store in (self._spin_start, self._slider_start):
            store.pop(obj, None)
        for s in (self._connected, self._prelogged, self._text_dirty, self._pressed):
            s.discard(obj)
        for buckets in self._armed_by_level.values():
            for bucket in buckets.values():
                bucket.discard(obj)

    def stop(self):
        self._disarm_timer.stop()
        self._clear_armed(force=True)
        if (app := QApplication.instance()) is not None:
            app.removeEventFilter(self)
        for obj, (signal, handler, destroyed, extra) in tuple(self._connections.items()):
            if sip.isdeleted(obj):
                continue
            try:
                signal.disconnect(handler)
                if extra is not None:
                    extra[0].disconnect(extra[1])
                obj.destroyed.disconnect(destroyed)
            except (TypeError, RuntimeError):
                pass
        for name in ('_connections', '_connected', '_spin_start', '_slider_start',
                     '_text_dirty', '_prelogged', '_pressed', '_gestures', '_identifier_cache'):
            getattr(self, name).clear()

    def _text_finished(self, edit):
        if edit in self._text_dirty:
            self._text_dirty.discard(edit)
            self._record(edit)

    def _item_clicked(self, view, index):
        if (self._input_depth or self._consume_armed('views', view)) and index.isValid():
            self._record(view, index=index.row(), column=index.column())

    def _tab_changed(self, tabs, index):
        if self._input_depth or self._consume_armed('tabs', tabs):
            self._record(tabs, index=int(index))

    def _triggered(self, obj, checked, *buckets):
        if obj in self._prelogged:
            self._prelogged.discard(obj)
        elif self._input_depth or any(self._consume_armed(b, obj) for b in buckets):
            self._record(obj, **({'value': bool(checked)} if obj.isCheckable() else {}))

    def _combo(self, combo, index):
        if self._input_depth or self._consume_armed('combos', combo):
            self._record(combo, index=int(index))

    def _range_finished(self, widget, store):
        start = store.pop(widget, None)
        if start is not None and widget.value() != start:
            self._record(widget, value=widget.value())

    def _finish_slider_later(self, slider):
        ref = weakref.ref(slider)

        def finish():
            if (widget := ref()) is not None and not sip.isdeleted(widget):
                self._range_finished(widget, self._slider_start)

        QTimer.singleShot(0, finish)

    def _canvas_event(self, widget, event):
        kind = event.type()
        if kind == QEvent.Type.Wheel:
            angle, pixel = event.angleDelta(), event.pixelDelta()
            log_action('ui.gesture', control=self._cached_identifier(widget), action='scroll',
                       angle_dx=angle.x(), angle_dy=angle.y(), pixel_dx=pixel.x(), pixel_dy=pixel.y())
            return
        point = event.position().toPoint()
        if kind == QEvent.Type.MouseButtonPress:
            self._gestures[widget] = []
            log_action('ui.gesture', control=self._cached_identifier(widget), action='press',
                       button=event.button().value, points=[[point.x(), point.y()]])
        elif kind in (QEvent.Type.MouseMove, QEvent.Type.MouseButtonRelease) and widget in self._gestures:
            points = self._gestures[widget]
            points.append([point.x(), point.y()])
            if len(points) >= 128 or kind == QEvent.Type.MouseButtonRelease:
                log_action('ui.gesture', control=self._cached_identifier(widget),
                           action='release' if kind == QEvent.Type.MouseButtonRelease else 'move', points=points)
                self._gestures[widget] = []
            if kind == QEvent.Type.MouseButtonRelease:
                self._gestures.pop(widget, None)

    def _record_toggle(self, obj, exclusive: bool):
        self._connect(obj)
        self._prelogged.add(obj)
        checked = obj.isChecked()
        value = checked if checked and exclusive else not checked
        self._record(obj, **({'value': value} if obj.isCheckable() else {}))

    def eventFilter(self, obj, event):
        kind = event.type()
        if kind not in _FILTERED_EVENTS:
            return False
        if (self._armed_by_level and not self._disarm_timer.isActive()
                and self._app_thread.loopLevel() <= min(self._armed_by_level)):
            self._disarm_timer.start()
        if kind == _MOUSE_MOVE:
            if self._gestures and obj in self._gestures and _is_canvas(obj):
                self._canvas_event(obj, event)
            return False
        if kind in _CANVAS_GESTURE_EVENTS and _is_canvas(obj):
            self._canvas_event(obj, event)
        if kind == QEvent.Type.Shortcut and isinstance(obj, QAction):
            self._connect(obj)
            self._arm('actions', obj)
        if isinstance(obj, (QMenu, QMenuBar)):
            for action in obj.actions():
                self._connect(action)
            if kind == QEvent.Type.KeyPress:
                if (active := obj.activeAction()) is not None:
                    self._connect(active)
                    self._arm('actions', active)
                for action in obj.actions():
                    if action.isEnabled() and not action.isSeparator():
                        self._arm('menu_actions', action)
        if isinstance(obj, QMenu) and kind == QEvent.Type.MouseButtonRelease:
            action = obj.actionAt(event.position().toPoint())
            if action is not None and action.isEnabled() and not action.isSeparator() and action.menu() is None:
                group = action.actionGroup()
                self._record_toggle(action, group is not None and group.isExclusive())
        if isinstance(obj, QAbstractButton):
            if kind == QEvent.Type.MouseButtonPress and event.button() == Qt.MouseButton.LeftButton:
                self._pressed.add(obj)
            elif kind == QEvent.Type.MouseButtonRelease and event.button() == Qt.MouseButton.LeftButton:
                pressed = obj in self._pressed
                self._pressed.discard(obj)
                pos = event.position().toPoint()
                try:
                    hit = obj.hitButton(pos)
                except RuntimeError:
                    hit = obj.rect().contains(pos)
                if pressed and obj.isEnabled() and hit:
                    self._record_toggle(obj, obj.autoExclusive())
        current = obj
        while current is not None:
            self._connect(current)
            for cls, kinds, bucket in _ARM_RULES:
                if isinstance(current, cls) and (kinds is None or kind in kinds):
                    self._arm(bucket, current)
                    break
            if isinstance(current, (QSpinBox, QDoubleSpinBox)):
                if kind in (QEvent.Type.MouseButtonPress, QEvent.Type.KeyPress):
                    self._spin_start.setdefault(current, current.value())
                break
            if isinstance(current, QAbstractSlider):
                if kind in (QEvent.Type.MouseButtonPress, QEvent.Type.KeyPress):
                    self._slider_start.setdefault(current, current.value())
                if kind in (QEvent.Type.MouseButtonRelease, QEvent.Type.KeyPress):
                    self._finish_slider_later(current)
                break
            current = current.parent()
        return False


def install_activity_logging(window):
    """Install once after initial settings have been restored."""
    if getattr(window, '_activity_logger', None) is None:
        window._activity_logger = _ActivityLogger(window)
