"""Anonymous-first desktop access and the optional account dialog."""
from contextlib import contextmanager
from threading import Event
import time
from types import SimpleNamespace
from unittest import mock

from PyQt6.QtCore import QTimer
from PyQt6.QtTest import QTest
from PyQt6.QtWidgets import QApplication

from ui.control.server import ControlServer
from locales import trans
from tests.test_control_channel import _destroy_main_window, _new_main_window, call
from utils.account_client import AccountClient, AccountError, TokenStore

_SESSION = {"token": "synthetic-test-token", "token_type": "Bearer", "expires_at": 1,
            "user": {"id": "synthetic-test-user"}}


def _wait(predicate):
    deadline = time.monotonic() + 5
    while not predicate():
        assert time.monotonic() < deadline, "account operation timed out"
        QTest.qWait(5)


def _drive_modal(action):
    """Run an assertion/action once a modal dialog appears, with a deadline."""
    done, errors, deadline = Event(), [], time.monotonic() + 5

    def drive():
        dialog = QApplication.activeModalWidget()
        if dialog is None:
            if time.monotonic() < deadline:
                QTimer.singleShot(5, drive)
            else:
                errors.append(AssertionError("account dialog did not appear"))
                done.set()
            return
        try:
            action(dialog)
        except BaseException as exc:
            errors.append(exc)
            dialog.reject()
        finally:
            done.set()

    QTimer.singleShot(0, drive)
    return done, errors


@contextmanager
def _window_ctx(qapp, tmp_path, monkeypatch, *, hide=False, wait_for_account=True):
    window = _new_main_window(qapp, tmp_path, monkeypatch)
    if hide:
        window.hide()
    try:
        if wait_for_account:    # it loads in the background
            _wait(lambda: window._account_load_job is None)
        yield window
    finally:
        _destroy_main_window(qapp, window)


def test_workspace_admits_anonymous_users_without_a_dialog(qapp, tmp_path, monkeypatch):
    with _window_ctx(qapp, tmp_path, monkeypatch, hide=True) as window:
        assert window._desktop_access.admit() is True
        assert window._desktop_access.workspace_available() is True
        assert not QApplication.activeModalWidget()
        assert not window._account_client.is_signed_in()
        assert window.render_queue.is_paused() is False


def test_control_channel_never_requires_an_account(qapp, tmp_path, monkeypatch):
    with _window_ctx(qapp, tmp_path, monkeypatch) as window:
        server = ControlServer(window)
        try:
            assert not window._account_client.is_signed_in()
            assert call(server, "ping")["ok"]
            assert call(server, "app.state")["ok"]
            assert call(server, "stack.clear")["ok"]
            assert call(server, "stack.frames")["ok"]
        finally:
            server.close()


def test_optional_account_dialog_opens_from_the_menu_and_closes(qapp, tmp_path, monkeypatch):
    with _window_ctx(qapp, tmp_path, monkeypatch) as window:
        assert window._require_account() is True
        assert not QApplication.activeModalWidget()

        def close_dialog(dialog):
            assert dialog.client is not None and not dialog.client.is_signed_in()
            assert dialog.form.isVisible() and dialog.close_button.text() == trans.t("btn_close")
            dialog.close_button.click()

        done, errors = _drive_modal(close_dialog)
        window.show_account_dialog()
        _wait(lambda: done.is_set() and QApplication.activeModalWidget() is None)
        assert not errors
        assert window._account_client is not None and not window._account_client.is_signed_in()


def test_persisted_session_restores_without_blocking(qapp, tmp_path, monkeypatch):
    from utils.settings_store import automatic_reports_allowed, get_settings

    TokenStore(path=tmp_path / "account-session").save({**_SESSION, "terms": {"accepted_at": 1, "version": "2026-11-11"}})
    load, may_load = TokenStore.load, Event()

    def slow_load(store):
        assert may_load.wait(10)
        return load(store)

    monkeypatch.setattr(TokenStore, "load", slow_load)
    with _window_ctx(qapp, tmp_path, monkeypatch, hide=True, wait_for_account=False) as window:
        try:
            assert window._require_account() is True
            assert window._account_load_job is not None     # slow storage does not hold up the start
        finally:
            may_load.set()
        _wait(lambda: window._account_load_job is None)
        assert window._account_client.current_user()["id"] == "synthetic-test-user"
        assert automatic_reports_allowed(get_settings())
        assert get_settings().value("reports/auto_send_choice") == "account_default"


def test_sign_out_leaves_the_anonymous_workspace_intact(qapp, tmp_path, monkeypatch):
    from dialogs.account import AccountDialog

    TokenStore(path=tmp_path / "account-session").save(_SESSION)
    with _window_ctx(qapp, tmp_path, monkeypatch) as window:
        _wait(lambda: getattr(window, "_account_load_job", None) is None)
        window._account_client._request = lambda *_a, **_kw: {"ok": True}
        dialog = AccountDialog(window)
        dialog.show()
        qapp.processEvents()
        try:
            _wait(lambda: dialog.client is not None and dialog.logout_button.isVisible())
            dialog.logout_button.click()
            _wait(lambda: dialog._job is None)
            assert not window._account_client.is_signed_in()
            assert TokenStore(path=tmp_path / "account-session").load() is None
            assert not dialog.logout_button.isVisible() and dialog.form.isVisible()
            assert dialog.close_button.text() == trans.t("btn_close")
            dialog.close_button.click()
        finally:
            dialog.reject()
        assert window.isVisible() and window._desktop_access.workspace_available()


def test_account_storage_initialization_failure_can_be_retried(qapp, tmp_path, monkeypatch):
    from dialogs import account as account_dialog
    from utils import account_client

    attempts, entered, release = [], Event(), Event()
    store = TokenStore(path=tmp_path / "account-session")

    def create_client():
        attempts.append(None)
        if len(attempts) == 1:
            entered.set()
            assert release.wait(5)
            raise AccountError("storage")
        return AccountClient(store=store, request=lambda *_a, **_kw: {})

    monkeypatch.setattr(account_client, "AccountClient", create_client)
    monkeypatch.setattr(account_dialog, "AccountClient", create_client)
    with _window_ctx(qapp, tmp_path, monkeypatch, wait_for_account=False) as window:
        assert entered.wait(5)
        window.hide()
        try:
            def retry_then_close(dialog):
                release.set()
                _wait(lambda: dialog._job is None)
                assert dialog.retry_button.isVisible() and not window.isVisible()
                dialog.retry_button.click()
                _wait(lambda: dialog.client is not None)
                assert len(attempts) == 2 and dialog.form.isEnabled()
                dialog.close_button.click()

            done, errors = _drive_modal(retry_then_close)
            window.show_account_dialog()
            _wait(lambda: done.is_set() and QApplication.activeModalWidget() is None)
            assert not errors
        finally:
            release.set()


def test_app_exits_when_its_window_closes_before_the_event_loop_starts(tmp_path):
    """Cancelling sign-in from a dialog shown during startup must not leave the process running."""
    import os
    import subprocess
    import sys
    from pathlib import Path

    root = Path(__file__).resolve().parents[1]
    code = r"""
import runpy, sys
import time
from PyQt6.QtWidgets import QApplication
import dialogs.account as account
import ui.crash_report as crash_report
import ui.desktop_access as desktop_access
desktop_access.DesktopAccess.admit = lambda self: True
def close_during_startup(window):
    # Stands in for a required sign-in dialog cancelled while startup still runs.
    # The window defers closing while its account check runs: let that finish.
    deadline = time.monotonic() + 20
    while any(job.owner is window for job in account._ACTIVE_JOBS) and time.monotonic() < deadline:
        QApplication.processEvents()
        time.sleep(0.01)
    window._force_quit = True
    assert window.close() and window._shutdown_complete
    print('window closed', flush=True)
crash_report.offer_previous_crash = close_during_startup
sys.argv = ['main.py']
runpy.run_path('main.py', run_name='__main__')
"""
    environment = dict(os.environ, PYTHONPATH=str(root), PYTHONIOENCODING="utf-8", QT_QPA_PLATFORM="offscreen",
                       OPENFOCUS_DATA_DIR=str(tmp_path / "data"), OPENFOCUS_LOG_DIR=str(tmp_path / "logs"),
                       OPENFOCUS_INSTANCE_NAME=f"OpenFocus-test-startup-close-{os.getpid()}",
                       OPENFOCUS_CONTROL_FILE=str(tmp_path / "control.json"))
    try:
        result = subprocess.run([sys.executable, "-c", code], cwd=root, env=environment, capture_output=True,
                                text=True, encoding="utf-8", timeout=60)
    except subprocess.TimeoutExpired as exc:
        raise AssertionError(f"OpenFocus kept running after its window closed during startup: {exc.stdout}") from None
    assert "window closed" in result.stdout, result.stderr[-2000:]
    assert result.returncode == 0, result.stderr[-2000:]


def test_report_delivery_keeps_its_own_quit_after_an_early_close():
    """An early close leaves quitting to the queued-report delivery it started."""
    from ui import shutdown_reports

    assert not shutdown_reports.shutdown_reports_active()
    scheduled = []
    app, closed = SimpleNamespace(quit=object()), SimpleNamespace(_shutdown_complete=True)
    marker = object()
    with mock.patch.object(shutdown_reports.QTimer, "singleShot", lambda delay, slot: scheduled.append(slot)):
        shutdown_reports._ACTIVE_JOBS.add(marker)
        try:
            assert shutdown_reports.shutdown_reports_active()
            shutdown_reports.quit_if_closed_before_loop(app, closed)
            assert scheduled == []
        finally:
            shutdown_reports._ACTIVE_JOBS.discard(marker)
        shutdown_reports.quit_if_closed_before_loop(app, SimpleNamespace(_shutdown_complete=False))
        assert scheduled == []
        shutdown_reports.quit_if_closed_before_loop(app, closed)
        assert scheduled == [app.quit]
