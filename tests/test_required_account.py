"""Desktop trial and account behavior with isolated synthetic sessions."""
import time
from threading import Event

from PyQt6.QtCore import QTimer
from PyQt6.QtTest import QTest
from PyQt6.QtWidgets import QApplication

from core.control.server import ControlServer
from locales import trans
from tests.test_control_channel import _destroy_main_window, _new_main_window, call
from ui import desktop_trial
from ui.desktop_trial import DesktopTrial, TrialStatus
from utils.account_client import AccountClient, AccountError, TokenStore


_SESSION = {
    'token': 'synthetic-test-token', 'token_type': 'Bearer',
    'expires_at': 1, 'user': {'id': 'synthetic-test-user'},
}


def _wait(predicate):
    deadline = time.monotonic() + 5
    while not predicate():
        assert time.monotonic() < deadline, 'account operation timed out'
        QTest.qWait(5)


def _drive_modal(action):
    """Run an assertion/action once a modal dialog appears, with a deadline."""
    errors = []
    deadline = time.monotonic() + 5

    def drive():
        dialog = QApplication.activeModalWidget()
        if dialog is None:
            if time.monotonic() < deadline:
                QTimer.singleShot(5, drive)
            else:
                errors.append(AssertionError('account dialog did not appear'))
            return
        try:
            action(dialog)
        except BaseException as exc:
            errors.append(exc)
            dialog.reject()

    QTimer.singleShot(0, drive)
    return errors


def test_dismissing_first_launch_does_not_start_the_trial(qapp, tmp_path, monkeypatch):
    window = _new_main_window(qapp, tmp_path, monkeypatch)
    window.hide()
    try:
        def close_login(dialog):
            _wait(lambda: dialog.client is not None)
            assert not dialog.client.is_signed_in()
            assert dialog.form.isVisible()
            assert dialog.trial_button.isVisible()
            assert not window.isVisible()
            dialog.close_button.click()

        errors = _drive_modal(close_login)
        assert window._require_account() is False
        assert not errors
        assert DesktopTrial().status() is TrialStatus.AVAILABLE
        assert not window.isVisible()
    finally:
        _destroy_main_window(qapp, window)


def _start_trial(window):
    def select_trial(dialog):
        _wait(lambda: dialog.trial_button.isEnabled())
        assert not dialog.terms.isChecked()
        dialog.trial_button.click()

    errors = _drive_modal(select_trial)
    assert window._require_account()
    assert not errors
    assert not window._account_client.is_signed_in()


def test_trial_survives_restart_and_then_requires_registration(qapp, tmp_path, monkeypatch):
    wall_ms = 1_800_000_000_000
    monkeypatch.setattr(desktop_trial, '_wall_ms', lambda: wall_ms)
    with monkeypatch.context() as launch:
        window = _new_main_window(qapp, tmp_path, launch)
        window.hide()
        try:
            _start_trial(window)
        finally:
            _destroy_main_window(qapp, window)

    wall_ms += 72 * 60 * 60 * 1000 - 60_000
    with monkeypatch.context() as launch:
        window = _new_main_window(qapp, tmp_path, launch)
        window.hide()
        try:
            assert window._require_account()
            assert not window._account_client.is_signed_in()
            assert QApplication.activeModalWidget() is None
            assert 0 < DesktopTrial().remaining_ms() <= 60_000
        finally:
            _destroy_main_window(qapp, window)

    wall_ms += 60_000
    window = _new_main_window(qapp, tmp_path, monkeypatch)
    window.hide()
    try:
        def check_registration(dialog):
            assert not dialog.trial_button.isVisible()
            assert dialog.subtitle.text() == trans.t('account_trial_expired')
            assert dialog.browser_button.isEnabled()
            dialog.close_button.click()

        errors = _drive_modal(check_registration)
        assert not window._require_account()
        assert not errors
    finally:
        _destroy_main_window(qapp, window)


def test_running_trial_pauses_at_expiry_and_sign_in_restores_access(qapp, tmp_path, monkeypatch):
    from tests.test_account_client import EMAIL_PREPARED
    from utils import account_client

    wall_ms = 1_800_000_000_000
    monkeypatch.setattr(desktop_trial, '_wall_ms', lambda: wall_ms)
    monkeypatch.setattr(account_client.webbrowser, 'open', lambda url: True)
    session = dict(_SESSION, expires_at=4_000_000_000)

    def request(method, url, body=None, **kwargs):
        if url.endswith('/terms'):
            return {'version': '2026-11-11', 'url': 'https://account.openfocus.top/terms',
                    'draft': False, 'required': True}
        if url.endswith('/prepare'):
            return EMAIL_PREPARED
        if url.endswith('/poll'):
            return {'status': 'approved', 'code': 'approved-code'}
        assert url.endswith('/exchange') and body['code'] == 'approved-code'
        return session

    window = _new_main_window(qapp, tmp_path, monkeypatch)
    try:
        _wait(lambda: window._account_load_job is None)
        assert DesktopTrial().start()
        wall_ms += 72 * 60 * 60 * 1000 - 60
        assert window._require_account()
        window._account_client._request = request
        server = ControlServer(window)
        try:
            assert call(server, 'stack.frames')['ok']

            def elapse():
                nonlocal wall_ms
                wall_ms += 60

            def sign_in(dialog):
                assert not dialog.trial_button.isVisible()
                assert dialog.subtitle.text() == trans.t('account_trial_expired')
                assert call(server, 'stack.clear')['error']['code'] == 'account_required'
                assert call(server, 'ping')['ok']
                assert window.render_queue.is_paused()
                dialog.terms.setChecked(True)
                dialog.email.setText('new-user@example.test')
                dialog.email_button.click()

            QTimer.singleShot(20, elapse)
            errors = _drive_modal(sign_in)
            _wait(lambda: not window.isVisible() or bool(errors) or window._account_client.is_signed_in())
            assert not errors
            _wait(lambda: QApplication.activeModalWidget() is None and not window.render_queue.is_paused())
            assert TokenStore(path=tmp_path / 'account-session').load() == session
            assert DesktopTrial().status() is TrialStatus.ACCOUNT
            assert window.isVisible()
            assert call(server, 'stack.frames')['ok']
        finally:
            server.close()
    finally:
        _destroy_main_window(qapp, window)


def test_watch_folder_checks_trial_at_worker_completion(qapp, tmp_path, monkeypatch):
    from pathlib import Path

    from PIL import Image

    from core import watch_folder
    from dialogs.watch_folder import WatchFolderDialog

    wall_ms = 1_800_000_000_000
    first_started, release_first, second_started = Event(), Event(), Event()
    monkeypatch.setattr(desktop_trial, '_wall_ms', lambda: wall_ms)

    def render(candidate, config, cancelled):
        if candidate.name == 'first':
            first_started.set()
            assert release_first.wait(5) and not cancelled()
        else:
            second_started.set()
        output = Path(config.output_dir) / f'{candidate.name}.png'
        output.write_bytes(b'rendered')
        return str(output)

    monkeypatch.setattr(watch_folder, '_default_render_stack', render)
    incoming, output = tmp_path / 'incoming', tmp_path / 'output'
    incoming.mkdir()
    window = _new_main_window(qapp, tmp_path, monkeypatch)
    dialog = WatchFolderDialog(window)
    engine = dialog.engine
    try:
        assert DesktopTrial().start()
        wall_ms += 72 * 60 * 60 * 1000 - 10_000
        assert window._require_account()
        engine.start(watch_folder.WatchFolderConfig(
            str(incoming), str(output), settle_seconds=0, poll_interval_ms=60_000,
            play_sound=False, ledger_path=str(tmp_path / 'watch-ledger.json')))
        for name in ('first', 'second'):
            stack = incoming / name
            stack.mkdir()
            for index in range(2):
                Image.new('RGB', (8, 8)).save(stack / f'{index}.png')
        assert len(engine.scan_once()) == 2
        assert first_started.wait(3)

        def check_prompt_and_sign_in(account_dialog):
            assert account_dialog.subtitle.text() == trans.t('account_trial_expired')
            assert (output / 'first.png').read_bytes() == b'rendered'
            assert not second_started.is_set() and engine.is_paused
            store = TokenStore(path=tmp_path / 'account-session')
            store.save(_SESSION)
            window._account_client = AccountClient(store=store)
            account_dialog.accept()

        # Deliver the worker's completion before any expiry timer can run.
        window._desktop_access._timer.stop()
        wall_ms += 10_000
        errors = _drive_modal(check_prompt_and_sign_in)
        release_first.set()
        _wait(lambda: bool(errors) or engine.processed_count == 2)
        assert not errors
        assert second_started.is_set() and (output / 'second.png').is_file()
    finally:
        release_first.set()
        engine.shutdown()
        _destroy_main_window(qapp, window)


def test_persisted_session_allows_offline_startup_even_after_expiry(qapp, tmp_path, monkeypatch):
    store = TokenStore(path=tmp_path / 'account-session')
    store.save(_SESSION)
    window = _new_main_window(qapp, tmp_path, monkeypatch)
    window.hide()
    try:
        # The window fixture's account client raises on every network request.
        assert window._require_account() is True
        assert window._account_client.current_user()['id'] == 'synthetic-test-user'
    finally:
        _destroy_main_window(qapp, window)


def test_restored_session_applies_accepted_reporting_terms_offline(qapp, tmp_path, monkeypatch):
    from utils.settings_store import automatic_reports_allowed, get_settings

    TokenStore(path=tmp_path / 'account-session').save({
        **_SESSION, 'terms': {'accepted_at': 1, 'version': '2026-11-11'},
    })
    window = _new_main_window(qapp, tmp_path, monkeypatch)
    try:
        _wait(lambda: window._account_load_job is None)
        assert automatic_reports_allowed(get_settings())
        assert get_settings().value('reports/auto_send_choice') == 'account_default'
    finally:
        _destroy_main_window(qapp, window)


def test_sign_out_requires_login_again(qapp, tmp_path, monkeypatch):
    TokenStore(path=tmp_path / 'account-session').save(_SESSION)
    window = _new_main_window(qapp, tmp_path, monkeypatch)
    try:
        _wait(lambda: getattr(window, '_account_load_job', None) is None)
        # Sign-out succeeds locally without a real service.
        window._account_client._request = lambda *args, **kwargs: {'ok': True}
        seen = []

        def open_gate():
            def close_gate(dialog):
                seen.append('gate')
                assert not dialog.client.is_signed_in()
                assert dialog.form.isVisible()
                assert not dialog.trial_button.isVisible()
                dialog.close_button.click()
            seen.append(_drive_modal(close_gate))

        def sign_out(dialog):
            dialog.logout_button.click()
            _wait(lambda: dialog._job is None)
            assert not window._account_client.is_signed_in()
            assert TokenStore(path=tmp_path / 'account-session').load() is None
            QTimer.singleShot(0, open_gate)
            dialog.close_button.click()

        errors = _drive_modal(sign_out)
        window.show_account_dialog()
        assert not errors
        assert seen and seen[-1] == 'gate'
        assert not seen[0]
        assert not window.isVisible()
    finally:
        _destroy_main_window(qapp, window)


def test_account_storage_initialization_failure_can_be_retried(qapp, tmp_path, monkeypatch):
    from utils import account_client

    attempts = []
    entered, release = Event(), Event()
    from dialogs import account as account_dialog
    store = TokenStore(path=tmp_path / 'account-session')

    def create_client():
        attempts.append(None)
        if len(attempts) == 1:
            entered.set()
            assert release.wait(5)
            raise AccountError('storage')
        return AccountClient(store=store, request=lambda *args, **kwargs: {})

    monkeypatch.setattr(account_client, 'AccountClient', create_client)
    monkeypatch.setattr(account_dialog, 'AccountClient', create_client)
    window = _new_main_window(qapp, tmp_path, monkeypatch)
    assert entered.wait(5)
    window.hide()
    try:
        def retry_then_close(dialog):
            release.set()
            _wait(lambda: dialog._job is None)
            assert dialog.retry_button.isVisible()
            assert dialog.trial_button.isEnabled()
            assert not window.isVisible()
            dialog.retry_button.click()
            _wait(lambda: dialog.client is not None)
            assert len(attempts) == 2
            assert dialog.form.isEnabled()
            dialog.close_button.click()

        errors = _drive_modal(retry_then_close)
        assert window._require_account() is False
        assert not errors
    finally:
        release.set()
        _destroy_main_window(qapp, window)
