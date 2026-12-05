"""Exercise notification area actions in the real desktop application."""
from pathlib import Path
import subprocess
import sys

import pytest

from tests.process_isolation import sandbox_env


@pytest.mark.parametrize('close_from', ['tray', 'window'])
def test_windows_tray_workspace_survives_hiding_and_uses_normal_close(tmp_path, close_from):
    pytest.importorskip('PyQt6')
    env = sandbox_env(tmp_path, {'QT_QPA_PLATFORM': 'offscreen', 'OPENFOCUS_TEST_QT_PLATFORM': 'offscreen'})
    result = subprocess.run([sys.executable, '-m', 'tests.test_windows_system_tray', close_from],
                            cwd=Path(__file__).resolve().parents[1], env=env,
                            capture_output=True, text=True, encoding='utf-8', errors='replace', timeout=25)
    assert result.returncode == 0, result.stdout + result.stderr


def _exercise_tray(close_from):
    from types import SimpleNamespace
    from unittest.mock import patch

    from PyQt6.QtCore import QPoint, QTimer
    from PyQt6.QtWidgets import QDialog, QSystemTrayIcon

    from core import app as desktop_app
    from tests.process_isolation import install_test_account, install_usage_sender

    install_test_account()
    install_usage_sender()
    app = desktop_app.OpenFocusApplication([])
    from main import OpenFocus
    from locales import trans
    from utils.settings_store import get_settings

    settings = get_settings()
    settings.setValue('ui/first_run_done', '1')
    settings.setValue('rendering/use_gpu', False)
    window = OpenFocus()
    window.set_language('en')
    assert window._require_account()
    app.set_main_window(window)
    with patch.object(desktop_app, 'sys', SimpleNamespace(platform='win32')):
        with patch.object(QSystemTrayIcon, 'isSystemTrayAvailable', return_value=False):
            app.show_tray_icon()
            assert app.findChild(QSystemTrayIcon) is None
            assert app.quitOnLastWindowClosed()
        with patch.object(QSystemTrayIcon, 'isSystemTrayAvailable', return_value=True):
            app.show_tray_icon()
            app.show_tray_icon()
    tray, = app.findChildren(QSystemTrayIcon)
    assert tray.isVisible()
    menu = tray.contextMenu()
    visibility, frames, folder, quit_action = (action for action in menu.actions() if not action.isSeparator())

    def refresh_menu():
        menu.popup(QPoint(12, 12))
        app.processEvents()
        menu.close()

    window.showMaximized()
    refresh_menu()
    assert visibility.text() == trans.t('tray_hide_window')
    visibility.trigger()
    assert not window.isVisible() and tray.isVisible()
    window.set_language('zh')
    refresh_menu()
    assert visibility.text() == '显示主窗口'
    assert frames.text() == trans.t('action_open_frames')
    tray.activated.emit(QSystemTrayIcon.ActivationReason.DoubleClick)
    assert window.isVisible() and window.isMaximized()
    window.showMinimized()
    tray.activated.emit(QSystemTrayIcon.ActivationReason.Trigger)
    assert window.isVisible() and window.isMaximized() and not window.isMinimized()

    from controllers.source_manager import FileDialog

    visibility.trigger()
    with patch.object(FileDialog, 'getOpenFileNames', return_value=([], '')) as open_frames:
        frames.trigger()
    assert window.isVisible() and open_frames.call_args.args[0] is window
    visibility.trigger()
    folder_picker = SimpleNamespace(exec=lambda: QDialog.DialogCode.Rejected)
    with patch.object(FileDialog, 'for_directories', return_value=folder_picker) as open_folder:
        folder.trigger()
    assert window.isVisible() and open_folder.call_args.args[0] is window

    dialog = QDialog(window)
    dialog.setModal(True)
    dialog.show()
    refresh_menu()
    assert not frames.isEnabled() and not folder.isEnabled() and not quit_action.isEnabled()
    visibility.trigger()
    assert dialog.isVisible() and window.isVisible()
    dialog.reject()

    from PyQt6.QtCore import QEventLoop
    from utils import file_dialogs

    actions = (visibility, frames, folder, quit_action)
    native_results = []
    loop = QEventLoop()

    def during_native_picker():
        try:
            assert file_dialogs.native_picker_active()
            assert app.activeModalWidget() is None
            visibility.trigger()
            visible = window.isVisible()
            for action in actions[1:]:
                action.trigger()
            window.showMinimized()
            tray.activated.emit(QSystemTrayIcon.ActivationReason.DoubleClick)
            minimized = window.isMinimized()
            window.showMaximized()
            refresh_menu()
            native_results.append((visible, minimized, tuple(action.isEnabled() for action in actions)))
        finally:
            loop.quit()

    def native_backend(*_args):
        QTimer.singleShot(0, during_native_picker)
        loop.exec()
        return []

    refresh_menu()
    assert all(action.isEnabled() for action in actions)
    with (patch.object(file_dialogs, '_use_native_folder_dialog', return_value=True),
          patch.object(file_dialogs, '_native_folder_paths', side_effect=native_backend),
          patch.object(FileDialog, 'getOpenFileNames', return_value=([], '')) as open_frames,
          patch.object(FileDialog, 'for_directories', wraps=FileDialog.for_directories) as open_folder,
          patch.object(window.output_manager, 'confirm_unexported_on_exit', return_value=False) as confirm_close):
        assert FileDialog.for_directories(window).exec() == QDialog.DialogCode.Rejected
        open_frames.assert_not_called()
        open_folder.assert_called_once_with(window)
        confirm_close.assert_not_called()
    assert native_results == [(True, True, (False, False, False, False))]
    refresh_menu()
    assert all(action.isEnabled() for action in actions)

    visibility.trigger()
    with patch.object(window._desktop_access, 'workspace_available', return_value=False):
        refresh_menu()
        assert not frames.isEnabled() and not folder.isEnabled()
        tray.activated.emit(QSystemTrayIcon.ActivationReason.DoubleClick)
        assert not window.isVisible()
    refresh_menu()
    with patch.object(window.output_manager, 'confirm_unexported_on_exit', return_value=False) as confirm_close:
        quit_action.trigger()
        confirm_close.assert_called_once_with()
        assert tray.isVisible() and not window.isVisible()

    if close_from == 'window':
        visibility.trigger()
        assert window.isVisible()
        request_close = window.close
    else:
        request_close = quit_action.trigger
    QTimer.singleShot(0, request_close)
    QTimer.singleShot(4000, lambda: app.exit(71))
    assert app.exec() == 0
    assert window._shutdown_complete and app.findChild(QSystemTrayIcon) is None
    window.deleteLater()
    app.processEvents()


if __name__ == '__main__':
    _exercise_tray(sys.argv[1])
