"""Fit two-pane workspace dialogs to the screen, controls, and fullscreen mode."""
from PyQt6.QtCore import QEvent, QObject, QTimer, Qt
from PyQt6.QtWidgets import QDialog, QPushButton, QScrollArea, QSplitter, QStyle, QTabWidget, QWidget

from locales import trans


def _pane_width(pane):
    pane.ensurePolished()
    if isinstance(pane, QScrollArea):
        content = pane.widget()
        content.ensurePolished()
        cw = max(content.minimumWidth(), content.minimumSizeHint().width())
        return max(pane.minimumWidth(), cw + pane.verticalScrollBar().sizeHint().width() + 2 * pane.frameWidth())
    if isinstance(pane, QTabWidget):
        pages = max(_pane_width(pane.widget(i)) for i in range(pane.count()))
        frame = pane.style().pixelMetric(QStyle.PixelMetric.PM_DefaultFrameWidth, None, pane)
        return max(pane.minimumSizeHint().width(), pane.tabBar().sizeHint().width(), pages + 2 * frame)
    return max(pane.minimumWidth(), pane.minimumSizeHint().width())


class _WorkspaceWindowController(QObject):
    """Enable minimize/maximize chrome, F11 fullscreen toggle, and Esc exit."""

    def __init__(self, window: QWidget):
        super().__init__(window)
        self._window, self._was_maximized, self._normal_geometry = window, False, None
        self._buttons, self._callbacks = [], []
        flags = window.windowFlags()
        wanted = flags | Qt.WindowType.WindowMaximizeButtonHint | Qt.WindowType.WindowMinimizeButtonHint
        if flags != wanted:
            was_visible = window.isVisible()
            window.setWindowFlags(wanted)
            if was_visible:
                window.show()
        if isinstance(window, QDialog):
            window.setSizeGripEnabled(True)
        window.installEventFilter(self)

    def add_callback(self, callback) -> None:
        if callback is not None and callback not in self._callbacks:
            self._callbacks.append(callback)

    def bind_button(self, button: QPushButton) -> None:
        button.setObjectName("secondaryButton")
        button.setAutoDefault(False)
        if button not in self._buttons:
            self._buttons.append(button)
            button.clicked.connect(self.toggle_fullscreen)
        self.sync_buttons()

    def sync_buttons(self) -> None:
        text = trans.t("compare_exit_fullscreen" if self._window.isFullScreen() else "compare_fullscreen")
        for button in self._buttons:
            button.setText(text)

    def _notify_state_changed(self) -> None:
        self.sync_buttons()
        for callback in list(self._callbacks):
            callback()

    def toggle_fullscreen(self) -> None:
        self.set_fullscreen(not self._window.isFullScreen())

    def set_fullscreen(self, enabled: bool) -> None:
        enabled, window = bool(enabled), self._window
        if enabled and not window.isFullScreen():
            self._was_maximized = window.isMaximized()
            self._normal_geometry = window.normalGeometry() if self._was_maximized else window.geometry()
            window.showFullScreen()
        elif not enabled and window.isFullScreen():
            window.showMaximized() if self._was_maximized else window.showNormal()
            if not self._was_maximized and self._normal_geometry is not None and self._normal_geometry.isValid():
                window.setGeometry(self._normal_geometry)
            self._normal_geometry, self._was_maximized = None, False
        self.sync_buttons()
        QTimer.singleShot(0, self._notify_state_changed)

    def eventFilter(self, watched, event):  # noqa: N802
        # The window and this controller refer to each other. Garbage
        # collection can clear this controller's attributes before it deletes
        # the window, whose destructor still sends events through this filter.
        if watched is getattr(self, "_window", None):
            etype = event.type()
            if etype == QEvent.Type.KeyPress:
                if event.key() == Qt.Key.Key_F11:
                    self.toggle_fullscreen()
                elif event.key() == Qt.Key.Key_Escape and self._window.isFullScreen():
                    self.set_fullscreen(False)
                else:
                    return super().eventFilter(watched, event)
                event.accept()
                return True
            if etype == QEvent.Type.WindowStateChange:
                self.sync_buttons()
                QTimer.singleShot(0, self._notify_state_changed)
        return super().eventFilter(watched, event)


def enable_workspace_window(window: QWidget, *, on_state_changed=None) -> _WorkspaceWindowController:
    ctl = getattr(window, "_workspace_window_ctl", None)
    if ctl is None:
        ctl = _WorkspaceWindowController(window)
        setattr(window, "_workspace_window_ctl", ctl)
    ctl.add_callback(on_state_changed)
    return ctl


def bind_fullscreen_button(window: QWidget, button: QPushButton, *, on_state_changed=None) -> _WorkspaceWindowController:
    ctl = enable_workspace_window(window, on_state_changed=on_state_changed)
    ctl.bind_button(button)
    return ctl


class WorkspaceSplitter(QSplitter):
    """Keep both panes reachable when there is no room to show them side by side."""

    def __init__(self):
        super().__init__(Qt.Orientation.Horizontal)
        self.setChildrenCollapsible(False)
        self._horizontal_sizes, self._preferred_pane_width, self._user_moved = None, 0, False
        self._reflow_timer = QTimer(self, singleShot=True, interval=0)
        self._reflow_timer.timeout.connect(self._reflow)
        self.splitterMoved.connect(lambda _pos, _idx: setattr(self, "_user_moved", True))

    def _stretch(self, index: int) -> int:
        return max(0, self.widget(index).sizePolicy().horizontalStretch())

    def _initial_horizontal_sizes(self, pane_width: int, left: int, right: int) -> list[int]:
        s0, s1 = self._stretch(0), self._stretch(1)
        if (s0 > 0) != (s1 > 0):
            ratio, fixed, flex = (0.34, right, left) if s0 > 0 else (0.36, left, right)
            fixed_w = min(max(fixed, min(380, int(pane_width * ratio))), max(fixed, pane_width - flex))
            flex_w = max(flex, pane_width - fixed_w)
            sizes = [flex_w, max(fixed, pane_width - flex_w)]
            return sizes if s0 > 0 else [sizes[1], sizes[0]]
        extra = max(0, (pane_width - left - right) // 2)
        return [left + extra, right + extra]

    def fit_dialog(self, width, height):
        dialog = self.window()
        enable_workspace_window(dialog)
        parent = dialog.parentWidget()
        screen = parent.window().screen() if parent is not None else dialog.screen()
        dialog.ensurePolished()
        handle = self.handleWidth()
        left, right = (_pane_width(self.widget(i)) for i in range(2))
        margins = dialog.layout().contentsMargins()
        side_margins = margins.left() + margins.right()
        self._preferred_pane_width = width - side_margins - handle
        if screen is not None:
            avail = screen.availableGeometry()
            width, height = min(width, avail.width() - 24), min(height, avail.height() - 48)
        pane_width = width - side_margins - handle
        self._horizontal_sizes = self._initial_horizontal_sizes(pane_width, left, right)
        if pane_width < min(left + right, self._preferred_pane_width):
            self.setOrientation(Qt.Orientation.Vertical)
            self.setSizes([height // 2, height // 2])
        else:
            self.setSizes(self._horizontal_sizes)
        dialog.resize(width, height)
        for i in range(self.count()):
            pane = self.widget(i)
            if isinstance(pane, QTabWidget):
                pane.currentChanged.connect(self._schedule_reflow)
                for j in range(pane.count()):
                    pane.widget(j).widget().installEventFilter(self)
            else:
                pane.widget().installEventFilter(self)

    def eventFilter(self, watched, event):
        if event.type() == QEvent.Type.LayoutRequest:
            self._schedule_reflow()
        return super().eventFilter(watched, event)

    def _schedule_reflow(self):
        self._reflow_timer.start()

    def showEvent(self, event):
        super().showEvent(event)
        self._schedule_reflow()

    def resizeEvent(self, event):
        super().resizeEvent(event)
        self._reflow()

    def _reflow(self):
        if self.count() != 2 or not self.isVisible() or not self.widget(0).isVisible() or not self.widget(1).isVisible():
            return
        width = self.width() - self.handleWidth()
        left, right = (_pane_width(self.widget(i)) for i in range(2))
        minimum_width = left + right
        horizontal = width >= min(minimum_width, self._preferred_pane_width or minimum_width)
        direction = Qt.Orientation.Horizontal if horizontal else Qt.Orientation.Vertical
        changed = direction != self.orientation()
        if changed:
            if not horizontal:
                self._horizontal_sizes = self.sizes()
            self.setOrientation(direction)
        if horizontal:
            if changed:
                if not self._user_moved and self._stretch(0) != self._stretch(1):
                    self._horizontal_sizes = self._initial_horizontal_sizes(width, left, right)
                self.setSizes(self._horizontal_sizes)
            if width >= minimum_width and (first := self.sizes()[0]) != (usable := min(max(left, first), width - right)):
                self.setSizes([usable, width - usable])
        elif changed:
            half_height = (self.height() - self.handleWidth()) // 2
            self.setSizes([half_height, half_height])
