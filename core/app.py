"""Cross-platform file drag-and-drop and application lifecycle support."""
import os
import sys
from typing import List

from PyQt6 import sip
from PyQt6.QtCore import QEvent, QObject, QPointF, QTimer, Qt, QUrl
from PyQt6.QtGui import QWheelEvent
from PyQt6.QtWidgets import QAbstractSpinBox, QApplication, QComboBox, QMenu, QSystemTrayIcon, QWidget

from utils.file_dialogs import native_picker_active

def _warn(window, title_key: str, text: str) -> None:
    from locales import trans
    from utils import show_warning_box
    show_warning_box(window, trans.t(title_key), text)

class PlatformFileHandler:
    """Normalizes and classifies file paths from different platform sources."""

    @staticmethod
    def normalize(path: str) -> str:
        """Turn a file:// URI (or a mac-style /// path) into a local path."""
        from urllib.parse import unquote

        if not path:
            return ""
        if path.startswith('file://'):
            return QUrl(path).toLocalFile() or ('/' + unquote(path[7:]).lstrip('/'))
        return ('/' + unquote(path).lstrip('/')) if path.startswith('///') else path

    @staticmethod
    def is_video(path: str) -> bool:
        from core.image_loader import ImageStackLoader
        return os.path.splitext(path)[1].lower() in ImageStackLoader.SUPPORTED_VIDEO_FORMATS

    @staticmethod
    def is_image(path: str) -> bool:
        from core.image_loader import ImageStackLoader
        from core.ome_tiff import OME_TIFF_SUFFIXES
        ext = os.path.splitext(path)[1].lower()
        return ext in ImageStackLoader.SUPPORTED_FORMATS or ext in OME_TIFF_SUFFIXES

    @staticmethod
    def classify(paths: List[str]) -> dict:
        result = {'dirs': [], 'videos': [], 'images': [], 'other': []}
        for p in paths:
            if not os.path.exists(norm := PlatformFileHandler.normalize(p)):
                continue
            key = ('dirs' if os.path.isdir(norm) else 'videos' if PlatformFileHandler.is_video(norm)
                   else 'images' if PlatformFileHandler.is_image(norm) else 'other')
            result[key].append(norm)
        return result

def _process_explorer_import(window, paths):
    src = window.source_manager
    if len(paths) == 1 and os.path.isdir(paths[0]):
        src.load_image_stack_from_icon(paths[0])
        return
    from locales import trans
    from utils.sorting import natural_sort_key
    files = []
    for path in paths:
        path = PlatformFileHandler.normalize(path)
        if os.path.isdir(path):
            try:
                with os.scandir(path):
                    pass
                files.extend(sorted(src._folder_import_paths(path, strict=True), key=natural_sort_key))
            except OSError as exc:
                _warn(window, 'msg_load_failed', str(exc))
                return
        elif os.path.isfile(path) and PlatformFileHandler.is_image(path):
            files.append(path)
        else:
            _warn(window, 'msg_load_failed', path)
            return
    src.load_image_files_from_icon(files) if files else _warn(window, 'msg_no_valid_files_title',
                                                             trans.t('msg_no_valid_files_text'))

def dispatch_project_open(window, local_paths) -> bool:
    """Handle a project document in an external file selection."""
    from locales import trans
    from utils.project_file import PROJECT_SUFFIX
    for path in local_paths:
        if path.lower().endswith(PROJECT_SUFFIX) and not os.path.isdir(path):
            window.open_project_path(path) if len(local_paths) == 1 else _warn(
                window, 'msg_load_failed', trans.t('msg_external_import_project_single'))
            return True
    return False

def _dispatch_external_import(window, paths):
    from locales import trans
    paths = [PlatformFileHandler.normalize(path) for path in paths]
    if dispatch_project_open(window, paths):
        return
    src, c = window.source_manager, PlatformFileHandler.classify(paths)
    if c['videos'] and (len(c['videos']) > 1 or c['dirs'] or c['images'] or c['other']):
        _warn(window, 'msg_load_failed', trans.t('msg_external_import_video_combination') + '\n\n'
              + '\n'.join(c['dirs'] + c['videos'] + c['images'] + c['other']))
    elif c['dirs'] and c['images']:
        selected = set(c['dirs'] + c['images'])
        _process_explorer_import(window, [path for path in paths if path in selected])
    elif c['dirs']:
        (src.load_image_stack_from_icon(c['dirs'][0]) if len(c['dirs']) == 1 and not c['other']
         else src.load_multiple_folders_from_icon(c['dirs']))
    elif c['videos']:
        src.load_video_stack_from_icon(c['videos'][0])
    elif c['images']:
        src.load_image_files_from_icon(c['images'])
    else:
        _warn(window, 'msg_no_valid_files_title', trans.t('msg_no_valid_files_text'))

_WHEEL_EVENT = QEvent.Type.Wheel

class _WheelGuardFilter(QObject):
    def __init__(self, parent=None):
        super().__init__(parent)
        self._forwarding = False

    def eventFilter(self, receiver, event):  # noqa: N802
        if self._forwarding or event.type() != _WHEEL_EVENT or not isinstance(receiver, QWidget):
            return False
        widget, window = receiver, receiver.window()
        while widget is not None and widget.window() == window:
            if isinstance(widget, (QAbstractSpinBox, QComboBox)):
                parent, self._forwarding = widget.parentWidget(), True
                try:
                    while parent is not None:
                        forwarded = QWheelEvent(
                            QPointF(parent.mapFromGlobal(event.globalPosition().toPoint())),
                            event.globalPosition(), event.pixelDelta(), event.angleDelta(), event.buttons(),
                            event.modifiers(), event.phase(), event.inverted(), device=event.pointingDevice())
                        QApplication.sendEvent(parent, forwarded)
                        if forwarded.isAccepted() or parent.isWindow():
                            break
                        parent = parent.parentWidget()
                finally:
                    self._forwarding = False
                event.accept()
                return True
            widget = widget.parentWidget()
        return False

class OpenFocusApplication(QApplication):
    """QApplication subclass handling file open events from platform sources."""

    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self.main_window = self._tray_icon = None
        self._pending: List[str] = []
        self._ready = self._import_processing = False
        self._import_queue = []
        self._import_timer = QTimer(self, singleShot=True)
        self._import_timer.timeout.connect(self._drain_import_queue)
        self._wheel_guard = _WheelGuardFilter(self)
        self.installEventFilter(self._wheel_guard)

    def set_main_window(self, window):
        self.main_window, self._ready = window, True
        if self._pending:
            QTimer.singleShot(100, self._queue_file_open_paths)

    def show_tray_icon(self) -> None:
        """Register the notification icon for the admitted Windows workspace."""
        if self._tray_icon is not None or sys.platform != 'win32' or not QSystemTrayIcon.isSystemTrayAvailable():
            return
        if (window := self._tray_window()) is None or window.windowIcon().isNull():
            return
        tray = self._tray_icon = QSystemTrayIcon(window.windowIcon(), self)
        tray.setToolTip('OpenFocus')
        tray.setContextMenu(self._create_tray_menu(window))
        tray.activated.connect(self._activate_from_tray)
        self.aboutToQuit.connect(tray.hide)
        self._tray_previous_quit = self.quitOnLastWindowClosed()
        self.setQuitOnLastWindowClosed(False)
        tray.show()

    def close_tray_icon(self) -> bool:
        """Release the tray after the main window commits to closing."""
        tray, self._tray_icon = self._tray_icon, None
        if tray is None:
            return False
        tray.hide()
        tray.deleteLater()
        self.setQuitOnLastWindowClosed(self._tray_previous_quit)
        return True

    def _create_tray_menu(self, window):
        from locales import trans
        menu = QMenu(window)
        visibility = menu.addAction('')
        visibility.triggered.connect(self._toggle_tray_window)
        menu.addSeparator()
        open_actions = []
        for name in ('action_open_frames', 'action_open_folder'):
            source = window.ui_objs[name]
            action = menu.addAction(source.text())
            action.triggered.connect(lambda _checked, entry=source: self._open_from_tray(entry))
            open_actions.append((action, source))
        menu.addSeparator()
        exit_source = window.ui_objs['action_exit']
        exit_action = menu.addAction(exit_source.text())
        exit_action.triggered.connect(lambda: exit_source.trigger() if (
            self._tray_window() is window and not native_picker_active() and self.activeModalWidget() is None) else None)

        def refresh():
            live, native_modal = self._tray_window() is window, native_picker_active()
            ready = live and not native_modal and self.activeModalWidget() is None
            workspace = ready and self._tray_workspace_available(window)
            hide = workspace and window.isVisible() and not window.isMinimized()
            visibility.setText(trans.t('tray_hide_window' if hide else 'tray_show_window'))
            visibility.setEnabled(live and not native_modal)
            for action, source in open_actions:
                action.setText(source.text())
                action.setEnabled(workspace and source.isEnabled())
            exit_action.setText(exit_source.text())
            exit_action.setEnabled(ready and exit_source.isEnabled())

        menu.aboutToShow.connect(refresh)
        refresh()
        return menu

    def _tray_window(self):
        w = self.main_window
        return w if w is not None and not sip.isdeleted(w) and not getattr(w, '_shutting_down', False) else None

    @staticmethod
    def _tray_workspace_available(window) -> bool:
        access = getattr(window, '_desktop_access', None)
        return access is None or access.workspace_available()

    def _toggle_tray_window(self) -> None:
        if native_picker_active():
            return
        window = self._tray_window()
        if (window is not None and window.isVisible() and not window.isMinimized()
                and self.activeModalWidget() is None and self._tray_workspace_available(window)):
            window.hide()
        else:
            self._restore_from_tray()

    def _open_from_tray(self, action) -> None:
        if action.isEnabled() and self._restore_from_tray():
            action.trigger()

    def _activate_from_tray(self, reason) -> None:
        if reason in (QSystemTrayIcon.ActivationReason.Trigger, QSystemTrayIcon.ActivationReason.DoubleClick):
            self._restore_from_tray()

    def _restore_from_tray(self) -> bool:
        if native_picker_active() or (window := self._tray_window()) is None:
            return False
        modal = self.activeModalWidget()
        if modal is None and not self._tray_workspace_available(window):
            return False
        target = modal or window
        if target.isMinimized():
            target.setWindowState(target.windowState() & ~Qt.WindowState.WindowMinimized)
        if not target.isVisible():
            target.show()
        target.raise_()
        target.activateWindow()
        return target is window

    def event(self, event) -> bool:
        if event.type() == QEvent.Type.FileOpen:
            if path := (event.file() or event.url().toLocalFile()):
                first = not self._pending
                self._pending.append(path)
                if first and self._ready:
                    QTimer.singleShot(100, self._queue_file_open_paths)
            return True
        return super().event(event)

    def _queue_file_open_paths(self):
        paths, self._pending = self._pending, []
        self.queue_import(paths)

    def queue_import(self, paths, *, explorer=False, request_path=None):
        """Serialize external imports, including their modal prompts and workers."""
        if paths:
            self._import_queue.append((list(paths), explorer, request_path))
            if not self._import_timer.isActive():
                self._import_timer.start(100)

    def _drain_import_queue(self):
        window = self.main_window
        if not self._import_queue or not window or getattr(window, '_shutting_down', False):
            return
        if (access := getattr(window, '_desktop_access', None)) is not None and not access.workspace_available():
            self._import_timer.start(1000)
            return
        src = getattr(window, 'source_manager', None)
        if (not src or self._import_processing or QApplication.activeModalWidget()
                or (hasattr(src, '_reset_busy') and src._reset_busy())):
            self._import_timer.start(250)
            return
        paths, explorer, request_path = self._import_queue.pop(0)
        self._import_processing = True
        try:
            _process_explorer_import(window, paths) if explorer else self._process(paths)
            if request_path:
                try:
                    os.unlink(request_path)
                except OSError:
                    from utils.logging_setup import get_logger
                    get_logger(__name__).exception("Could not remove Explorer request file")
        finally:
            self._import_processing = False
            if self._import_queue:
                self._import_timer.start(250)

    def _process(self, paths: List[str]):
        if (self._ready and self.main_window and not getattr(self.main_window, '_shutting_down', False)
                and hasattr(self.main_window, 'source_manager')):
            _dispatch_external_import(self.main_window, paths)

def _serve_instance_request(connection, handle_request):
    def receive():
        if not connection.canReadLine():
            return
        connection.readyRead.disconnect(receive)
        try:
            request = bytes(connection.readLine()).decode('utf-8', 'strict')
        except UnicodeDecodeError:
            connection.disconnectFromServer()
            return
        connection.write(b'OK\n') if handle_request(request) else connection.disconnectFromServer()

    timeout = QTimer(connection, singleShot=True, interval=60_000)
    timeout.timeout.connect(connection.abort)
    connection.disconnected.connect(connection.deleteLater)
    connection.readyRead.connect(receive)
    timeout.start()
    receive()

def process_command_line_args(main_window, args: List[str]):
    """Handle files passed via command-line (drag-to-EXE, desktop file %U, etc.)."""
    if not (file_paths := [a for a in (args or ()) if not a.startswith('-')]):
        return
    app = QApplication.instance()
    if isinstance(app, OpenFocusApplication) and app.main_window is main_window:
        app.queue_import(file_paths)
        return
    QTimer.singleShot(100, lambda: (
        _dispatch_external_import(main_window, file_paths)
        if not getattr(main_window, '_shutting_down', False) and hasattr(main_window, 'source_manager') else None))
