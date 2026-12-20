"""Desktop trial and account behavior with isolated synthetic sessions."""
from contextlib import contextmanager
from threading import Event
import time
from types import SimpleNamespace
from unittest import mock

from PyQt6.QtCore import QTimer
from PyQt6.QtTest import QTest
from PyQt6.QtWidgets import QApplication

from core.control.server import ControlServer
from locales import trans
from tests.test_control_channel import _destroy_main_window, _new_main_window, call
from ui import desktop_trial
from ui.desktop_trial import DesktopTrial, TrialStatus
from utils.account_client import AccountClient, AccountError, TokenStore

_SESSION = {"token": "synthetic-test-token", "token_type": "Bearer", "expires_at": 1, "user": {"id": "synthetic-test-user"}}


def _wait(predicate):
    deadline = time.monotonic() + 5
    while not predicate():
        assert time.monotonic() < deadline, "account operation timed out"
        QTest.qWait(5)


def _drive_modal(action):
    """Run an assertion/action once a modal dialog appears, with a deadline."""
    errors, deadline = [], time.monotonic() + 5

    def drive():
        dialog = QApplication.activeModalWidget()
        if dialog is None:
            if time.monotonic() < deadline:
                QTimer.singleShot(5, drive)
            else:
                errors.append(AssertionError("account dialog did not appear"))
            return
        try:
            action(dialog)
        except BaseException as exc:
            errors.append(exc)
            dialog.reject()

    QTimer.singleShot(0, drive)
    return errors


@contextmanager
def _window_ctx(qapp, tmp_path, monkeypatch, *, hide=False):
    window = _new_main_window(qapp, tmp_path, monkeypatch)
    if hide:
        window.hide()
    try:
        yield window
    finally:
        _destroy_main_window(qapp, window)


def test_dismissing_first_launch_and_trial_expiry_cycle(qapp, tmp_path, monkeypatch):
    with _window_ctx(qapp, tmp_path, monkeypatch, hide=True) as window:
        def close_login(dialog):
            _wait(lambda: dialog.client is not None)
            assert not dialog.client.is_signed_in() and dialog.form.isVisible() and dialog.trial_button.isVisible()
            assert not window.isVisible()
            dialog.close_button.click()

        errors = _drive_modal(close_login)
        assert window._require_account() is False and not errors
        assert DesktopTrial().status() is TrialStatus.AVAILABLE and not window.isVisible()

    wall_ms = 1_800_000_000_000
    monkeypatch.setattr(desktop_trial, "_wall_ms", lambda: wall_ms)
    with _window_ctx(qapp, tmp_path, monkeypatch, hide=True) as window:
        def select_trial(dialog):
            _wait(lambda: dialog.trial_button.isEnabled())
            assert not dialog.terms.isChecked()
            dialog.trial_button.click()

        errors = _drive_modal(select_trial)
        assert window._require_account() and not errors and not window._account_client.is_signed_in()

    wall_ms += 72 * 60 * 60 * 1000 - 60_000
    with _window_ctx(qapp, tmp_path, monkeypatch, hide=True) as window:
        assert window._require_account() and not window._account_client.is_signed_in()
        assert QApplication.activeModalWidget() is None and 0 < DesktopTrial().remaining_ms() <= 60_000

    wall_ms += 60_000
    with _window_ctx(qapp, tmp_path, monkeypatch, hide=True) as window:
        def check_reg(dialog):
            assert not dialog.trial_button.isVisible() and dialog.browser_button.isEnabled()
            assert dialog.subtitle.text() == trans.t("account_trial_expired")
            dialog.close_button.click()

        errors = _drive_modal(check_reg)
        assert not window._require_account() and not errors


def test_running_trial_pauses_at_expiry_and_sign_in_restores_access(qapp, tmp_path, monkeypatch):
    from tests.test_account_client import EMAIL_PREPARED
    from utils import account_client

    wall_ms = 1_800_000_000_000
    monkeypatch.setattr(desktop_trial, "_wall_ms", lambda: wall_ms)
    monkeypatch.setattr(account_client.webbrowser, "open", lambda _url: True)
    session = dict(_SESSION, expires_at=4_000_000_000)

    def request(_method, url, body=None, **_kwargs):
        if url.endswith("/terms"):
            return {"version": "2026-11-11", "url": "https://account.openfocus.top/terms", "draft": False, "required": True}
        if url.endswith("/prepare"):
            return EMAIL_PREPARED
        if url.endswith("/poll"):
            return {"status": "approved", "code": "approved-code"}
        assert url.endswith("/exchange") and body["code"] == "approved-code"
        return session

    with _window_ctx(qapp, tmp_path, monkeypatch) as window:
        _wait(lambda: window._account_load_job is None)
        assert DesktopTrial().start()
        wall_ms += 72 * 60 * 60 * 1000 - 60
        assert window._require_account()
        window._account_client._request = request
        server = ControlServer(window)
        try:
            assert call(server, "stack.frames")["ok"]

            def sign_in(dialog):
                assert not dialog.trial_button.isVisible() and dialog.subtitle.text() == trans.t("account_trial_expired")
                assert call(server, "stack.clear")["error"]["code"] == "account_required" and call(server, "ping")["ok"]
                assert window.render_queue.is_paused()
                dialog.terms.setChecked(True)
                dialog.email.setText("new-user@example.test")
                dialog.email_button.click()

            def elapse():
                nonlocal wall_ms
                wall_ms += 60
            QTimer.singleShot(20, elapse)
            errors = _drive_modal(sign_in)
            _wait(lambda: not window.isVisible() or bool(errors) or window._account_client.is_signed_in())
            assert not errors
            _wait(lambda: QApplication.activeModalWidget() is None and not window.render_queue.is_paused())
            assert TokenStore(path=tmp_path / "account-session").load() == session
            assert DesktopTrial().status() is TrialStatus.ACCOUNT and window.isVisible() and call(server, "stack.frames")["ok"]
        finally:
            server.close()


def test_watch_folder_checks_trial_at_worker_completion(qapp, tmp_path, monkeypatch):
    from pathlib import Path
    from PIL import Image
    from core import watch_folder
    from dialogs.watch_folder import WatchFolderDialog

    wall_ms = 1_800_000_000_000
    first_started, release_first, second_started = Event(), Event(), Event()
    monkeypatch.setattr(desktop_trial, "_wall_ms", lambda: wall_ms)

    def render(candidate, config, cancelled):
        if candidate.name == "first":
            first_started.set()
            assert release_first.wait(5) and not cancelled()
        else:
            second_started.set()
        output = Path(config.output_dir) / f"{candidate.name}.png"
        output.write_bytes(b"rendered")
        return str(output)

    monkeypatch.setattr(watch_folder, "_default_render_stack", render)
    incoming, output = tmp_path / "incoming", tmp_path / "output"
    incoming.mkdir()
    with _window_ctx(qapp, tmp_path, monkeypatch) as window:
        engine = WatchFolderDialog(window).engine
        try:
            assert DesktopTrial().start()
            wall_ms += 72 * 60 * 60 * 1000 - 10_000
            assert window._require_account()
            engine.start(watch_folder.WatchFolderConfig(
                str(incoming), str(output), settle_seconds=0, poll_interval_ms=60_000,
                play_sound=False, ledger_path=str(tmp_path / "watch-ledger.json")))
            for name in ("first", "second"):
                stack = incoming / name
                stack.mkdir()
                for index in range(2):
                    Image.new("RGB", (8, 8)).save(stack / f"{index}.png")
            assert len(engine.scan_once()) == 2 and first_started.wait(3)

            def check_prompt(account_dialog):
                assert account_dialog.subtitle.text() == trans.t("account_trial_expired")
                assert (output / "first.png").read_bytes() == b"rendered"
                assert not second_started.is_set() and engine.is_paused
                store = TokenStore(path=tmp_path / "account-session")
                store.save(_SESSION)
                window._account_client = AccountClient(store=store)
                account_dialog.accept()

            window._desktop_access._timer.stop()
            wall_ms += 10_000
            errors = _drive_modal(check_prompt)
            release_first.set()
            _wait(lambda: bool(errors) or engine.processed_count == 2)
            assert not errors and second_started.is_set() and (output / "second.png").is_file()
        finally:
            release_first.set()
            engine.shutdown()


def test_persisted_session_terms_and_sign_out(qapp, tmp_path, monkeypatch):
    from utils.settings_store import automatic_reports_allowed, get_settings

    TokenStore(path=tmp_path / "account-session").save({**_SESSION, "terms": {"accepted_at": 1, "version": "2026-11-11"}})
    with _window_ctx(qapp, tmp_path, monkeypatch, hide=True) as window:
        assert window._require_account() is True
        assert window._account_client.current_user()["id"] == "synthetic-test-user"
        _wait(lambda: window._account_load_job is None)
        assert automatic_reports_allowed(get_settings())
        assert get_settings().value("reports/auto_send_choice") == "account_default"

    TokenStore(path=tmp_path / "account-session").save(_SESSION)
    with _window_ctx(qapp, tmp_path, monkeypatch) as window:
        _wait(lambda: getattr(window, "_account_load_job", None) is None)
        window._account_client._request = lambda *_a, **_kw: {"ok": True}
        seen = []

        def open_gate():
            def close_gate(dialog):
                seen.append("gate")
                assert not dialog.client.is_signed_in() and dialog.form.isVisible() and not dialog.trial_button.isVisible()
                dialog.close_button.click()
            seen.append(_drive_modal(close_gate))

        def sign_out(dialog):
            dialog.logout_button.click()
            _wait(lambda: dialog._job is None)
            assert not window._account_client.is_signed_in()
            assert TokenStore(path=tmp_path / "account-session").load() is None
            QTimer.singleShot(0, open_gate)
            dialog.close_button.click()

        errors = _drive_modal(sign_out)
        window.show_account_dialog()
        assert not errors and seen and seen[-1] == "gate" and not seen[0] and not window.isVisible()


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
    with _window_ctx(qapp, tmp_path, monkeypatch) as window:
        assert entered.wait(5)
        window.hide()
        try:
            def retry_then_close(dialog):
                release.set()
                _wait(lambda: dialog._job is None)
                assert dialog.retry_button.isVisible() and dialog.trial_button.isEnabled() and not window.isVisible()
                dialog.retry_button.click()
                _wait(lambda: dialog.client is not None)
                assert len(attempts) == 2 and dialog.form.isEnabled()
                dialog.close_button.click()

            errors = _drive_modal(retry_then_close)
            assert window._require_account() is False and not errors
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
