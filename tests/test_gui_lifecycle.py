"""Process-level regressions for desktop startup and close."""
import json
import os
from pathlib import Path
import site
import subprocess
import sys
import time

import pytest
from tests._support import wait_until as _support_wait_until
from tests.process_isolation import sandbox_env

pytest.importorskip("PyQt6")


def test_close_does_not_open_overdue_first_run_dialog(tmp_path, monkeypatch):
    """A slow cooperative stop must not let first-run UI consume Qt's quit."""
    root = Path(__file__).resolve().parents[1]
    discovery = tmp_path / "control.json"
    sentinel = tmp_path / "inherited-data"
    sentinel.mkdir()
    (sentinel / "settings.ini").write_bytes(b"sentinel settings\n")
    monkeypatch.setenv("OPENFOCUS_DATA_DIR", str(sentinel))
    env = sandbox_env(tmp_path, {"QT_QPA_PLATFORM": "offscreen"},
                      instance_name=f"OpenFocus-lifecycle-{os.getpid()}-{tmp_path.name}")
    if os.name != 'nt':
        # Exercise the real instance listener when even its short name would
        # exceed the Unix socket pathname limit under an isolated TMPDIR.
        long_tmp = tmp_path / ('tmp-' + 'x' * 100)
        long_tmp.mkdir()
        env.update({name: str(long_tmp) for name in ('TMPDIR', 'TMP', 'TEMP')})
    env["PYTHONPATH"] = os.pathsep.join(filter(None, (
        site.getusersitepackages(), env.get("PYTHONPATH"),
    )))
    bootstrap = '''
import faulthandler, runpy, sys, time
from PyQt6.QtCore import QSettings, QTimer
from PyQt6.QtWidgets import QApplication, QMainWindow, QMessageBox
from tests.process_isolation import install_test_account, install_usage_sender
install_test_account()
sender, reporters, calls = install_usage_sender()
from ui.usage_analytics import UsageAnalytics
from dialogs.account import AccountDialog
from dialogs.welcome import WelcomeDialog
import webbrowser
browser_calls = []
webbrowser.open = lambda *args, **kwargs: browser_calls.append((args, kwargs)) or False


def fail_warning(parent, title, text, *args, **kwargs):
    raise RuntimeError(f"Unexpected startup warning: {title}: {text}")
QMessageBox.warning = staticmethod(fail_warning)

welcome_events = []
original_single_shot = QTimer.singleShot
def track_first_run_timer(interval, callback):
    if getattr(callback, '__name__', '') == '_show_welcome':
        welcome_events.append('scheduled')
        def dispatch():
            welcome_events.append('dispatched')
            callback()
        return original_single_shot(interval, dispatch)
    return original_single_shot(interval, callback)
QTimer.singleShot = staticmethod(track_first_run_timer)

def record_welcome(dialog):
    welcome_events.append('opened')
    return 0
WelcomeDialog.exec = record_welcome

faulthandler.dump_traceback_later(15, repeat=False)

QSettings.setDefaultFormat(QSettings.Format.IniFormat)
QSettings.setPath(QSettings.Format.IniFormat, QSettings.Scope.UserScope, sys.argv[2])
original_shutdown = UsageAnalytics.shutdown
original_exec = QApplication.exec

def slow_shutdown(self, **kwargs):
    original_shutdown(self, **kwargs)
    # Keep the GUI thread busy until the real first-run timer is overdue.
    time.sleep(2)
    # Dispatch the overdue callback while closeEvent is still in progress.
    QApplication.processEvents()

def close_main_window():
    windows = [window for window in QApplication.topLevelWidgets()
               if isinstance(window, QMainWindow)]
    assert len(windows) == 1
    # Materialize the lazy reporter so shutdown exercises its slow flush.
    windows[0].usage_analytics.enabled()
    windows[0].close()

def run_event_loop():
    QTimer.singleShot(0, close_main_window)
    return original_exec()

UsageAnalytics.shutdown = slow_shutdown
QApplication.exec = staticmethod(run_event_loop)
sys.argv = [sys.argv[1]]
try:
    runpy.run_path(sys.argv[0], run_name="__main__")
except SystemExit as stopped:
    assert stopped.code == 0
else:
    raise AssertionError("GUI entry point did not exit")
assert reporters and all(captured is sender for captured in reporters)
assert welcome_events == ['scheduled', 'dispatched'], welcome_events
assert not browser_calls, browser_calls
'''
    try:
        result = subprocess.run(
            [sys.executable, "-c", bootstrap, str(root / "main.py"),
             str(tmp_path / "settings")],
            cwd=root, env=env, capture_output=True, text=True, timeout=30,
        )
    except subprocess.TimeoutExpired as exc:
        pytest.fail((exc.stderr or b'').decode('utf-8', 'replace'))
    assert result.returncode == 0, result.stdout + result.stderr
    assert not discovery.exists()
    assert {path.name: path.read_bytes() for path in sentinel.iterdir()} == {
        "settings.ini": b"sentinel settings\n"
    }


def test_control_launch_timeout_reaps_its_child(tmp_path):
    from core.control.client import launch_gui
    from core.control.protocol import ControlError

    env = sandbox_env(tmp_path, {"QT_QPA_PLATFORM": "offscreen"})
    gui = None

    def start(command, **kwargs):
        nonlocal gui
        gui = subprocess.Popen([command[0], "-c", "import time; time.sleep(60)"], **kwargs)
        return gui

    try:
        with pytest.raises(ControlError, match="did not open the control channel") as error:
            launch_gui(env=env, timeout=0.25, process_factory=start)
        assert "signing in" in error.value.hint
        assert gui.poll() is not None
    finally:
        if gui is not None and gui.poll() is None:
            gui.kill()
            gui.wait(timeout=5)


def test_update_restart_restores_frames_without_a_warning(qapp, tmp_path):
    from core.control.client import launch_gui, request, require_ok, wait_for
    from utils import recovery

    root = Path(__file__).resolve().parents[1]
    source = root / "tests" / "golden" / "offline_stack" / "frame_01.jpg"
    env = sandbox_env(tmp_path, {"QT_QPA_PLATFORM": "offscreen"})
    env["PYTHONPATH"] = os.pathsep.join(filter(None, (site.getusersitepackages(), env.get("PYTHONPATH"))))
    profile = Path(env["OPENFOCUS_DATA_DIR"])
    snapshots = profile / recovery.RECOVERY_DIR_NAME
    snapshots.mkdir(parents=True)
    (profile / "settings.ini").write_text("[ui]\nfirst_run_done=1\n", encoding="utf-8")
    (snapshots / recovery.SESSION_FILE).write_text(json.dumps({
        "openfocus_project": 1, "sources": [str(source)],
        "recovery_document": {"version": 1, "project_path": "", "dirty": True},
    }), encoding="utf-8")
    marker = snapshots / recovery.PENDING_RESTORE_FILE
    marker.touch()
    bootstrap = """
import runpy, sys
from tests.process_isolation import install_test_account, install_usage_sender
install_test_account()
install_usage_sender()
sys.argv = sys.argv[1:]
runpy.run_path(sys.argv[0], run_name="__main__")
"""
    gui = None

    def start(command, **kwargs):
        nonlocal gui
        gui = subprocess.Popen([command[0], "-c", bootstrap, *command[1:], "--restore-session"], **kwargs)
        return gui

    try:
        access = launch_gui(env=env, process_factory=start)
        # Generation zero describes the idle desktop before the restore starts.
        frames = wait_for("stack.frames", lambda state: state["load"]["id"] > 0
                          and state["load"]["finished"], timeout=20, discovery=access)
        assert frames["load"]["error"] is None, frames["load"]
        assert frames["names"] == [source.name]
        assert not marker.exists()
        dialogs = require_ok(request("dialog.list", discovery=access))["dialogs"]
        assert not [dialog for dialog in dialogs if dialog["class"] == "QMessageBox"]
        require_ok(request("app.quit", {"force": True}, discovery=access))
        assert gui.wait(timeout=15) == 0
    finally:
        if gui is not None and gui.poll() is None:
            gui.kill()
            gui.wait(timeout=10)


def test_close_waits_for_account_worker(qapp, tmp_path, monkeypatch):
    from threading import Event
    import time
    from PyQt6.QtTest import QTest
    from dialogs.account import AccountDialog
    from tests.test_control_channel import _new_main_window

    started, release = Event(), Event()

    class Account:
        def current_user(self):
            return None

        def is_signed_in(self):
            return False

        def terms(self):
            started.set()
            assert release.wait(5)
            return {'version': '2026-11-08', 'url': 'https://account.openfocus.top/terms',
                    'draft': True, 'required': False}

    window = _new_main_window(qapp, tmp_path, monkeypatch)
    window._account_client = Account()
    dialog = AccountDialog(window)
    dialog.show()
    try:
        dialog.terms.setChecked(True)
        dialog.github_button.click()
        assert started.wait(5)
        window._force_quit = True
        assert not window.close()
        assert window.isVisible()
        release.set()
        assert _support_wait_until(lambda: not window.isVisible(), timeout=5.0, qapp=qapp)
    finally:
        release.set()
        window._force_quit = True
        window.close()
        window.deleteLater()
        qapp.processEvents()


def test_close_does_not_wait_for_another_windows_account_job(qapp, tmp_path, monkeypatch):
    from threading import Event
    from PyQt6.QtWidgets import QWidget
    from dialogs.account import _AccountJob
    from tests.test_control_channel import _destroy_main_window, _new_main_window, wait_until

    window = _new_main_window(qapp, tmp_path, monkeypatch)
    assert wait_until(lambda: window._account_load_job is None)
    owner = QWidget()
    started, release = Event(), Event()
    def work(_started):
        started.set()
        release.wait(5)
    job = _AccountJob(work, owner)
    job.finished.connect(job._release)
    job.start()
    try:
        assert started.wait(5)
        window._force_quit = True
        assert window.close()
        assert not window.isVisible()
    finally:
        release.set()
        job._thread.join(5)
        qapp.processEvents()
        _destroy_main_window(qapp, window)
        owner.deleteLater()


def test_close_waits_for_control_converter_thumbnail(qapp, tmp_path, monkeypatch):
    from threading import Event
    from PIL import Image
    from ui.control.server import ControlServer
    from dialogs import batch_converter
    from tests.test_control_channel import _destroy_main_window, _new_main_window, wait_until

    started, release = Event(), Event()
    decode_thumbnail = batch_converter.thumbnail_rgb

    def blocked_thumbnail(path):
        started.set()
        assert release.wait(5)
        return decode_thumbnail(path)

    monkeypatch.setattr(batch_converter, 'thumbnail_rgb', blocked_thumbnail)
    source = tmp_path / 'source.png'
    Image.new('RGB', (32, 24), 'red').save(source)
    window = _new_main_window(qapp, tmp_path, monkeypatch)
    assert wait_until(lambda: window._account_load_job is None)
    server = ControlServer(window, socket_name=f'openfocus-convert-close-{id(window)}')
    worker = None
    try:
        assert server._cmd_dialog_open({'name': 'converter'})['opened']
        dialog = window.findChild(batch_converter.BatchConverterDialog)
        dialog._append([source])
        worker = dialog.thumbnail_worker
        assert started.wait(5)

        window._force_quit = True
        assert not window.close()
        assert window.isVisible() and worker.isInterruptionRequested()
        release.set()
        assert wait_until(lambda: not window.isVisible())
    finally:
        release.set()
        if worker is not None and window.isVisible():
            worker.stop()
            assert worker.wait(5000)
        server.close()
        _destroy_main_window(qapp, window)


def _blocking_worker(parent=None):
    from threading import Event
    from PyQt6.QtCore import QThread

    started, release, cancelled = Event(), Event(), Event()

    class _Worker(QThread):
        def run(self):
            started.set()
            release.wait(5)

        def cancel(self):
            cancelled.set()

    return _Worker(parent), started, release, cancelled


def test_close_cancels_active_render_without_waiting_on_gui_thread(qapp, tmp_path, monkeypatch):
    from PyQt6.QtCore import QTimer
    from tests.test_control_channel import _destroy_main_window, _new_main_window, wait_until
    from utils import recovery

    window = _new_main_window(qapp, tmp_path, monkeypatch)
    worker, started, release, cancelled = _blocking_worker(window)
    window.render_manager.worker = worker
    try:
        assert wait_until(lambda: window._account_load_job is None)
        recovery.init_lock()
        worker.start()
        assert started.wait(5)
        window._force_quit = True
        assert not window.close()
        assert cancelled.is_set() and worker.isRunning() and window.isVisible()
        QTimer.singleShot(0, release.set)
        assert wait_until(lambda: not window.isVisible())
        assert not worker.isRunning() and not Path(recovery.lock_path()).exists()
    finally:
        release.set()
        assert worker.wait(5000)
        _destroy_main_window(qapp, window)


@pytest.mark.parametrize('worker_name', ['psd_worker', 'html_anim_worker'])
def test_control_force_quit_cancels_export_before_marking_clean(qapp, tmp_path, monkeypatch, worker_name):
    from ui.control.server import ControlServer
    from tests.test_control_channel import _destroy_main_window, _new_main_window, call, wait_until
    from utils import recovery

    window = _new_main_window(qapp, tmp_path, monkeypatch)
    server = ControlServer(window, socket_name=f'openfocus-export-close-{id(window)}')
    worker, started, release, cancelled = _blocking_worker()
    setattr(window.export_manager, worker_name, worker)
    try:
        assert wait_until(lambda: window._account_load_job is None)
        recovery.init_lock()
        worker.start()
        assert started.wait(2)
        assert window._has_work_in_flight()
        assert call(server, 'app.quit', force=True)['ok']
        assert wait_until(cancelled.is_set)
        assert window.isVisible() and not window.isEnabled()
        assert worker.isRunning() and Path(recovery.lock_path()).exists()
        reply = call(server, 'option.set', name='reverse_order', value=True)
        assert reply['error']['code'] == 'busy'
        assert not window.stack_reverse_order
        release.set()
        assert wait_until(lambda: not window.isVisible())
        assert not worker.isRunning() and not Path(recovery.lock_path()).exists()
    finally:
        release.set()
        assert worker.wait(5000)
        server.close()
        _destroy_main_window(qapp, window)


def test_zero_telemetry_shutdown_timeout_never_blocks_close(qapp, tmp_path, monkeypatch):
    """GUI close must not wait out the default 2s telemetry flush join."""
    from PyQt6.QtCore import QSettings

    from ui import usage_analytics

    class BlockingTelemetry:
        def __init__(self):
            self.timeouts = []

        def set_enabled(self, enabled, reopen=False):
            pass

        def shutdown(self, timeout=None):
            self.timeouts.append(timeout)
            if timeout is None or timeout > 0.0:
                time.sleep(5.0)  # Stands in for the blocking HTTPS flush join.

    telemetry = BlockingTelemetry()
    monkeypatch.setattr(usage_analytics, "get_feature_telemetry", lambda: telemetry)
    settings = QSettings(str(tmp_path / "settings.ini"), QSettings.Format.IniFormat)
    reporter = usage_analytics.UsageAnalytics(settings=settings, sender=lambda payload: True)

    started = time.monotonic()
    reporter.shutdown(telemetry_timeout=0.0)
    assert time.monotonic() - started < 0.1
    assert telemetry.timeouts == [0.0]


def test_main_module_stays_within_close_line_budget():
    source = (Path(__file__).resolve().parents[1] / "main.py").read_text(encoding="utf-8")
    assert len(source.splitlines()) <= 5648


def test_closed_main_window_exits_cleanly_without_explicit_delete_later(tmp_path):
    """Closing OpenFocus without explicit deleteLater must not crash during Qt exit."""
    script = """
import gc, os
from PyQt6.QtCore import QSettings
from PyQt6.QtWidgets import QApplication
from ui.qt_runtime import install_qt_bridges
install_qt_bridges()
scratch = os.environ["OPENFOCUS_DATA_DIR"]
QSettings.setPath(QSettings.Format.IniFormat, QSettings.Scope.UserScope, scratch)
app = QApplication([])
from main import OpenFocus
from ui.control import server as control_server
window = OpenFocus()
srv = control_server.ControlServer(window, socket_name=f"OpenFocus-exit-{os.getpid()}")
for dlg_name in ("watermark", "converter"):
    srv._cmd_dialog_open({"name": dlg_name})
    srv._cmd_dialog_close({})
srv.close()
window.close()
del window
gc.collect()
app.processEvents()
"""
    root = Path(__file__).resolve().parents[1]
    env = dict(
        os.environ,
        QT_QPA_PLATFORM="offscreen",
        OPENFOCUS_DISABLE_TELEMETRY="1",
        OPENFOCUS_DATA_DIR=str(tmp_path / "data"),
        OPENFOCUS_LOG_DIR=str(tmp_path / "logs"),
        PYTHONPATH=str(root),
    )
    for _ in range(3):
        result = subprocess.run(
            [sys.executable, "-c", script],
            cwd=root,
            env=env,
            capture_output=True,
            text=True,
            timeout=60,
            check=False,
        )
        assert result.returncode == 0, f"rc={result.returncode}\nstderr={result.stderr}"
