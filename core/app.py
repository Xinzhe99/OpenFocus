"""
Cross-platform file drag-and-drop support for OpenFocus.

Supports:
- macOS: Dock drag-and-drop via QFileOpenEvent
- Linux: Desktop file drag-and-drop via command-line arguments
- Windows: EXE/shortcut drag-and-drop via command-line arguments
"""

import sys
import os
from typing import List, Optional
from urllib.parse import unquote

from PyQt6 import sip
from PyQt6.QtWidgets import QApplication, QAbstractSpinBox, QComboBox, QMenu, QSystemTrayIcon, QWidget
from PyQt6.QtGui import QWheelEvent
from PyQt6.QtCore import QEvent, QObject, QPointF, QTimer, Qt, QUrl

from utils.file_dialogs import native_picker_active


class PlatformFileHandler:
    """Normalizes and classifies file paths from different platform sources."""

    @staticmethod
    def normalize(path: str) -> str:
        """Turn a file:// URI (or a mac-style /// path) into a local path.

        QUrl.toLocalFile() does the platform-correct job: hand-stripping the
        scheme leaves the URI's leading slash on Windows, so 'file:///C:/stack'
        became '/C:/stack' and the file was never found. Percent-decoding also
        belongs to URI syntax only — a plain command-line path may contain a
        literal '%', so it must not be unquoted here.
        """
        if not path:
            return ""

        if path.startswith('file://'):
            local = QUrl(path).toLocalFile()
            if local:
                return local
            return '/' + unquote(path[7:]).lstrip('/')   # malformed URI fallback

        if path.startswith('///'):
            # Extra leading slashes in front of an absolute POSIX path
            return '/' + unquote(path).lstrip('/')

        return path

    @staticmethod
    def is_video(path: str) -> bool:
        from core.image_loader import ImageStackLoader
        return os.path.splitext(path)[1].lower() in ImageStackLoader.SUPPORTED_VIDEO_FORMATS

    @staticmethod
    def is_image(path: str) -> bool:
        from core.image_loader import ImageStackLoader
        extension = os.path.splitext(path)[1].lower()
        if extension in ImageStackLoader.SUPPORTED_FORMATS:
            return True
        from core.ome_tiff import OME_TIFF_SUFFIXES

        return extension in OME_TIFF_SUFFIXES

    @staticmethod
    def classify(paths: List[str]) -> dict:
        result = {'dirs': [], 'videos': [], 'images': [], 'other': []}
        for p in paths:
            normalized = PlatformFileHandler.normalize(p)
            if not os.path.exists(normalized):
                continue
            if os.path.isdir(normalized):
                result['dirs'].append(normalized)
            elif PlatformFileHandler.is_video(normalized):
                result['videos'].append(normalized)
            elif PlatformFileHandler.is_image(normalized):
                result['images'].append(normalized)
            else:
                result['other'].append(normalized)
        return result


def _process_explorer_import(window, paths):
    """Import a strict selection of folders and images as one stack."""
    src = window.source_manager
    if len(paths) == 1 and os.path.isdir(paths[0]):
        src.load_image_stack_from_icon(paths[0])
        return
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
                from utils import show_warning_box
                from locales import trans
                show_warning_box(window, trans.t('msg_load_failed'), str(exc))
                return
        elif os.path.isfile(path) and PlatformFileHandler.is_image(path):
            files.append(path)
        else:
            from utils import show_warning_box
            from locales import trans
            show_warning_box(window, trans.t('msg_load_failed'), path)
            return
    if files:
        src.load_image_files_from_icon(files)
    else:
        from utils import show_warning_box
        from locales import trans
        show_warning_box(window, trans.t('msg_no_valid_files_title'),
                         trans.t('msg_no_valid_files_text'))


def dispatch_project_open(window, local_paths) -> bool:
    """Handle a project document in an external file selection."""
    from utils.project_file import PROJECT_SUFFIX

    for path in local_paths:
        if not path.lower().endswith(PROJECT_SUFFIX) or os.path.isdir(path):
            continue
        if len(local_paths) == 1:
            window.open_project_path(path)
        else:
            from locales import trans
            from utils import show_warning_box
            show_warning_box(window, trans.t('msg_load_failed'),
                             trans.t('msg_external_import_project_single'))
        return True
    return False


def _dispatch_external_import(window, paths):
    """Dispatch a complete external selection without dropping media."""
    paths = [PlatformFileHandler.normalize(path) for path in paths]
    if dispatch_project_open(window, paths):
        return
    src = window.source_manager
    c = PlatformFileHandler.classify(paths)
    if c['videos'] and (len(c['videos']) > 1 or c['dirs'] or c['images'] or c['other']):
        from utils import show_warning_box
        from locales import trans
        involved = c['dirs'] + c['videos'] + c['images'] + c['other']
        show_warning_box(window, trans.t('msg_load_failed'),
                         trans.t('msg_external_import_video_combination') + '\n\n'
                         + '\n'.join(involved))
    elif c['dirs'] and c['images']:
        selected = set(c['dirs'] + c['images'])
        _process_explorer_import(window, [path for path in paths if path in selected])
    elif c['dirs']:
        if len(c['dirs']) == 1 and not c['other']:
            src.load_image_stack_from_icon(c['dirs'][0])
        else:
            src.load_multiple_folders_from_icon(c['dirs'])
    elif c['videos']:
        src.load_video_stack_from_icon(c['videos'][0])
    elif c['images']:
        src.load_image_files_from_icon(c['images'])
    else:
        from utils import show_warning_box
        from locales import trans
        show_warning_box(window, trans.t('msg_no_valid_files_title'),
                         trans.t('msg_no_valid_files_text'))


_WHEEL_EVENT = QEvent.Type.Wheel


class _WheelGuardFilter(QObject):
    """Redirect accidental wheel scrolls over spin boxes and combos to ancestors."""

    def __init__(self, parent=None):
        super().__init__(parent)
        self._forwarding = False

    def eventFilter(self, receiver, event):  # noqa: N802
        if self._forwarding or event.type() != _WHEEL_EVENT or not isinstance(receiver, QWidget):
            return False
        return self._guard_wheel(receiver, event)

    def _guard_wheel(self, receiver, event):
        widget = receiver
        window = receiver.window()
        while widget is not None and widget.window() == window:
            if isinstance(widget, (QAbstractSpinBox, QComboBox)):
                # sendEvent does not propagate ignored wheel events, so
                # deliver a copy to each ancestor until one handles it.
                parent = widget.parentWidget()
                self._forwarding = True
                try:
                    while parent is not None:
                        forwarded = QWheelEvent(
                            QPointF(parent.mapFromGlobal(event.globalPosition().toPoint())),
                            event.globalPosition(), event.pixelDelta(), event.angleDelta(),
                            event.buttons(), event.modifiers(), event.phase(),
                            event.inverted(), device=event.pointingDevice(),
                        )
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
        self.main_window = None
        self._tray_icon = None
        self._pending: List[str] = []
        self._ready = False
        self._import_queue = []
        self._import_processing = False
        self._import_timer = QTimer(self)
        self._import_timer.setSingleShot(True)
        self._import_timer.timeout.connect(self._drain_import_queue)
        self._wheel_guard = _WheelGuardFilter(self)
        self.installEventFilter(self._wheel_guard)

    def set_main_window(self, window):
        self.main_window = window
        self._ready = True
        if self._pending:
            QTimer.singleShot(100, self._queue_file_open_paths)

    def show_tray_icon(self) -> None:
        """Register the notification icon for the admitted Windows workspace."""
        if (self._tray_icon is not None or sys.platform != 'win32'
                or not QSystemTrayIcon.isSystemTrayAvailable()):
            return
        window = self._tray_window()
        if window is None:
            return
        icon = window.windowIcon()
        if icon.isNull():
            return
        tray = self._tray_icon = QSystemTrayIcon(icon, self)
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

        def exit_workspace():
            if (self._tray_window() is window and not native_picker_active()
                    and self.activeModalWidget() is None):
                exit_source.trigger()

        def refresh():
            live = self._tray_window() is window
            native_modal = native_picker_active()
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

        exit_action.triggered.connect(exit_workspace)
        menu.aboutToShow.connect(refresh)
        refresh()
        return menu

    def _tray_window(self):
        window = self.main_window
        if window is not None and not sip.isdeleted(window) and not getattr(window, '_shutting_down', False):
            return window
        return None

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
        if native_picker_active():
            return False
        window = self._tray_window()
        if window is None:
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
            path = event.file()
            if not path:
                path = event.url().toLocalFile()
            if path:
                first = not self._pending
                self._pending.append(path)
                if first and self._ready:
                    QTimer.singleShot(100, self._queue_file_open_paths)
            return True
        return super().event(event)

    def _queue_file_open_paths(self):
        # macOS can deliver one event per file in the same Finder selection.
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
        access = getattr(window, '_desktop_access', None)
        if access is not None and not access.workspace_available():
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
            if explorer:
                self._process_explorer(paths)
            else:
                self._process(paths)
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

    def _process_explorer(self, paths):
        """Import all selected folders and image files as one stack."""
        _process_explorer_import(self.main_window, paths)

    def _process(self, paths: List[str]):
        if (not self._ready or not self.main_window
                or getattr(self.main_window, '_shutting_down', False)):
            return
        if not hasattr(self.main_window, 'source_manager'):
            return

        _dispatch_external_import(self.main_window, paths)


def _serve_instance_request(connection, handle_request):
    """Reply to one startup request and let the client close after reading."""
    def receive():
        if not connection.canReadLine():
            return
        connection.readyRead.disconnect(receive)
        try:
            request = bytes(connection.readLine()).decode('utf-8', 'strict')
        except UnicodeDecodeError:
            connection.disconnectFromServer()
            return
        if handle_request(request):
            connection.write(b'OK\n')
            # On Windows, disconnecting now can discard the unread reply.
        else:
            connection.disconnectFromServer()

    timeout = QTimer(connection, singleShot=True, interval=60_000)
    timeout.timeout.connect(connection.abort)
    connection.disconnected.connect(connection.deleteLater)
    connection.readyRead.connect(receive)
    timeout.start()
    receive()


def process_command_line_args(main_window, args: List[str]):
    """Handle files passed via command-line (drag-to-EXE, desktop file %U, etc.)."""
    if not args:
        return

    file_paths = [a for a in args if not a.startswith('-')]
    if not file_paths:
        return
    app = QApplication.instance()
    if isinstance(app, OpenFocusApplication) and app.main_window is main_window:
        app.queue_import(file_paths)
        return

    def _delayed():
        if (getattr(main_window, '_shutting_down', False)
                or not hasattr(main_window, 'source_manager')):
            return
        _dispatch_external_import(main_window, file_paths)

    QTimer.singleShot(100, _delayed)
