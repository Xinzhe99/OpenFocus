"""Isolated tests for the anonymous-first installation identity and reporting.

No external requests are made: the sender and heartbeat seams are injected.
"""
import hashlib
import re
import time

import pytest
from PyQt6.QtCore import QSettings

from constants import APP_VERSION
import secrets
from ui import usage_analytics as ui_usage
from ui.usage_analytics import UsageAnalytics
from utils import usage_analytics as usage

_SEED_RE = re.compile(r"^[0-9a-f]{64}$")


class DeferredThread:
    instances = []

    def __init__(self, *, target, daemon, name):
        assert daemon
        self.target = target
        self.instances.append(self)

    def start(self):
        pass

    def run(self):
        self.target()


@pytest.fixture
def setup(qapp, tmp_path, monkeypatch):
    DeferredThread.instances = []
    monkeypatch.setattr(ui_usage.threading, "Thread", DeferredThread)
    monkeypatch.setattr(ui_usage, "_platform", lambda: "linux")
    monkeypatch.setattr(usage, "is_feature_telemetry_enabled", lambda: True)
    monkeypatch.delenv("OPENFOCUS_DISABLE_TELEMETRY", raising=False)
    settings = QSettings(str(tmp_path / "settings.ini"), QSettings.Format.IniFormat)
    calls, heartbeats = [], []
    now = [1_000_000.0]
    reporter = UsageAnalytics(
        settings=settings,
        sender=lambda payload: calls.append(payload) or True,
        heartbeat_sender=lambda payload: heartbeats.append(payload) or True,
        clock=lambda: now[0])
    return reporter, settings, calls, now, heartbeats


def test_seed_is_random_256_bit_hex_and_hashes_are_domain_separated(setup):
    reporter, settings, _calls, _now, _heartbeats = setup
    seed = reporter.install_seed()
    assert _SEED_RE.fullmatch(seed)
    assert settings.value(usage.SEED_KEY) == seed
    assert not settings.contains(usage.LEGACY_ID_KEY)
    assert usage.heartbeat_install_hash(seed) == hashlib.sha256(
        f"OpenFocus/heartbeat/v1/{seed}".encode()).hexdigest()
    assert usage.client_config_install_id(seed) == hashlib.sha256(
        f"OpenFocus/client-config/v1/{seed}".encode()).hexdigest()
    assert usage.heartbeat_install_hash(seed) != usage.client_config_install_id(seed)
    assert reporter.install_seed() == seed


@pytest.mark.parametrize('previous', [None, True, False])
def test_window_startup_respects_saved_reporting_preference(qapp, tmp_path, monkeypatch, previous):
    from PyQt6.QtWidgets import QPushButton

    from main import OpenFocus
    from utils import settings_store, usage_analytics

    settings = QSettings(str(tmp_path / "window-settings.ini"), QSettings.Format.IniFormat)
    monkeypatch.setattr(settings_store, "_settings_singleton", settings)
    monkeypatch.setattr(ui_usage, "_platform", lambda: "linux")
    monkeypatch.setattr(usage, "is_feature_telemetry_enabled", lambda: True)
    monkeypatch.delenv("OPENFOCUS_DISABLE_TELEMETRY", raising=False)
    if previous is not None:
        settings.setValue(usage.ENABLED_KEY, previous)
    calls, heartbeats = [], []
    monkeypatch.setattr(usage, "_send", lambda payload: calls.append(payload) or True)
    monkeypatch.setattr(usage_analytics, "_send_heartbeat", lambda payload: heartbeats.append(payload) or True)
    window = OpenFocus()
    try:
        qapp.processEvents()
        expected_enabled = previous is not False
        assert window.usage_analytics.enabled() is expected_enabled
        assert 'usage_opt_in' not in window.ui_objs
        assert not hasattr(window, '_usage_disclosure_button')
        assert not any(
            btn.property('controlId') == 'usage_disclosure'
            for btn in window.statusBar().findChildren(QPushButton)
        )
        if expected_enabled:
            _wait_for(qapp, lambda: len(calls) == 1 and len(heartbeats) == 1, timeout=3.5)
            assert settings.contains(usage.SEED_KEY) is True
        else:
            assert not settings.contains(usage.SEED_KEY)
            assert not calls and not heartbeats
    finally:
        window._force_quit = True
        window.close()
        window.deleteLater()
        qapp.processEvents()


def test_upgraded_profile_without_welcome_reports_default_on_without_status_button(qapp, tmp_path, monkeypatch):
    from PyQt6.QtWidgets import QPushButton

    from main import OpenFocus
    from utils import settings_store

    settings = QSettings(str(tmp_path / 'upgraded-profile.ini'), QSettings.Format.IniFormat)
    settings.setValue('ui/first_run_done', '1')
    monkeypatch.setattr(settings_store, '_settings_singleton', settings)
    monkeypatch.setattr(ui_usage, '_platform', lambda: 'linux')
    calls = []
    monkeypatch.setattr(usage, '_send', lambda payload: calls.append(payload) or True)
    monkeypatch.setattr(usage, '_send_heartbeat', lambda payload: True)
    monkeypatch.delenv('OPENFOCUS_DISABLE_TELEMETRY', raising=False)
    window = OpenFocus()
    try:
        window.show()
        qapp.processEvents()
        assert not hasattr(window, '_usage_disclosure_button')
        assert not any(
            btn.property('controlId') == 'usage_disclosure'
            for btn in window.statusBar().findChildren(QPushButton)
        )
        assert window.usage_analytics.enabled() is True
        _wait_for(qapp, lambda: len(calls) == 1, timeout=3.5)
        assert settings.contains(usage.SEED_KEY)
    finally:
        window._force_quit = True
        window.close()
        window.deleteLater()
        qapp.processEvents()


def test_welcome_dialog_does_not_gate_usage_reporting(setup):
    from PyQt6.QtWidgets import QWidget

    from dialogs.welcome import WelcomeDialog

    reporter, _settings, _calls, _now, _heartbeats = setup
    host = QWidget()
    host.usage_analytics = reporter
    welcome = WelcomeDialog(host, main_window=host)
    try:
        assert not hasattr(welcome, 'chk_usage')
        assert reporter.enabled() is True
    finally:
        welcome.close()
        reporter.shutdown()
        host.deleteLater()


def test_default_on_persists_identity_and_payload_is_minimal(setup):
    reporter, settings, calls, now, _heartbeats = setup
    reporter.start()
    seed = settings.value(usage.SEED_KEY)
    assert _SEED_RE.fullmatch(str(seed))
    assert len(DeferredThread.instances) == 1
    reporter.start()
    assert len(DeferredThread.instances) == 1
    DeferredThread.instances[-1].run()
    assert calls == [{"installation_id": usage.client_config_install_id(str(seed)),
                      "version": APP_VERSION, "platform": "linux"}]
    assert str(seed) not in repr(calls)
    assert float(settings.value(usage.LAST_SENT_KEY)) == now[0]
    reporter.start()
    assert len(DeferredThread.instances) == 1
    now[0] += usage.INTERVAL_SECONDS
    reporter.start()
    assert len(DeferredThread.instances) == 2
    assert settings.value(usage.SEED_KEY) == seed


def test_heartbeat_posts_domain_separated_hash_off_the_gui_thread(setup, monkeypatch):
    reporter, settings, _calls, _now, heartbeats = setup
    reporter.start_heartbeat(new_run=False)
    assert len(DeferredThread.instances) == 1
    DeferredThread.instances[-1].run()
    assert heartbeats == [{
        "install_hash": usage.heartbeat_install_hash(str(settings.value(usage.SEED_KEY))),
        "app_version": APP_VERSION,
        "platform": usage._detect_platform(),
        "channel": "stable",
        "locale": usage._service_language(),
        "new_run": False,
    }]
    assert str(settings.value(usage.SEED_KEY)) not in repr(heartbeats)
    assert not settings.contains(usage.LAST_SENT_KEY)


def test_heartbeat_respects_consent_environment_and_remote_gate(setup, monkeypatch):
    reporter, settings, _calls, _now, heartbeats = setup
    reporter.start_heartbeat()
    assert len(DeferredThread.instances) == 1
    DeferredThread.instances[-1].run()
    assert len(heartbeats) == 1

    monkeypatch.setattr(usage, "is_feature_telemetry_enabled", lambda: False)
    reporter.start_heartbeat()
    assert len(DeferredThread.instances) == 1
    monkeypatch.setattr(usage, "is_feature_telemetry_enabled", lambda: True)
    with monkeypatch.context() as env:
        env.setenv("OPENFOCUS_DISABLE_TELEMETRY", "1")
        reporter.start_heartbeat()
    assert len(DeferredThread.instances) == 1

    reporter.set_enabled(False)
    monkeypatch.setattr(usage, "is_feature_telemetry_enabled", lambda: True)
    reporter.start_heartbeat()
    assert len(DeferredThread.instances) == 1
    assert not settings.contains(usage.SEED_KEY)


@pytest.mark.parametrize("value", ["1", "true", " YES "])
def test_daily_report_respects_the_environment_switch(setup, monkeypatch, value):
    reporter, settings, calls, _now, _heartbeats = setup
    with monkeypatch.context() as env:
        env.setenv("OPENFOCUS_DISABLE_TELEMETRY", value)
        reporter.start()
        reporter.set_enabled(True)
        assert not DeferredThread.instances and not calls
        assert not reporter._timer.isActive()
        assert not settings.contains(usage.LAST_SENT_KEY)
    reporter.start()
    DeferredThread.instances[-1].run()
    assert len(calls) == 1


def test_window_closed_before_the_first_report_never_reports(qapp, tmp_path, monkeypatch):
    """The delayed start must not create a reporter that nothing shuts down."""
    from PyQt6.QtTest import QTest

    from main import OpenFocus
    from utils import settings_store

    settings = QSettings(str(tmp_path / "closed-early.ini"), QSettings.Format.IniFormat)
    monkeypatch.setattr(settings_store, "_settings_singleton", settings)
    monkeypatch.setattr(ui_usage, "_platform", lambda: "linux")
    monkeypatch.setattr(usage, "is_feature_telemetry_enabled", lambda: True)
    monkeypatch.delenv("OPENFOCUS_DISABLE_TELEMETRY", raising=False)
    calls, heartbeats = [], []
    monkeypatch.setattr(usage, "_send", lambda payload: calls.append(payload) or True)
    monkeypatch.setattr(usage, "_send_heartbeat", lambda payload: heartbeats.append(payload) or True)
    window = OpenFocus()
    analytics = window.usage_analytics
    try:
        assert analytics._impl is None, "the window took too long to open for this test"
        window._force_quit = True
        window.close()
        QTest.qWait(2200)  # Both delayed starts, at 1.5 and 2 seconds, are due by now.
        assert analytics._impl is None
        assert not calls and not heartbeats
    finally:
        window.deleteLater()
        qapp.processEvents()


def test_opt_out_cancels_queued_request_and_removes_identity(setup):
    reporter, settings, calls, _now, heartbeats = setup
    reporter.set_enabled(True)
    old_seed = settings.value(usage.SEED_KEY)
    reporter.set_enabled(False)
    DeferredThread.instances[-1].run()
    assert not calls
    assert not settings.contains(usage.SEED_KEY)
    assert not settings.contains(usage.LEGACY_ID_KEY)
    assert not settings.contains(usage.LAST_SENT_KEY)
    reporter.set_enabled(True)
    assert settings.value(usage.SEED_KEY) != old_seed
    DeferredThread.instances[-1].run()
    assert len(calls) == 1


def test_legacy_installation_id_migrates_into_the_seed(setup):
    reporter, settings, calls, _now, _heartbeats = setup
    legacy = "legacy-installation-id"
    settings.setValue(usage.LEGACY_ID_KEY, legacy)
    settings.setValue(usage.LAST_SENT_KEY, 1.0)
    reporter.start()
    assert settings.value(usage.SEED_KEY) == legacy
    assert not settings.contains(usage.LEGACY_ID_KEY)
    DeferredThread.instances[-1].run()
    assert calls == [{"installation_id": usage.client_config_install_id(legacy),
                      "version": APP_VERSION, "platform": "linux"}]


def test_failed_send_retries_and_never_marks_success(setup):
    reporter, settings, calls, _now, _heartbeats = setup
    def offline(payload):
        calls.append(payload)
        raise OSError("offline")
    reporter.sender = offline
    reporter.set_enabled(True)
    DeferredThread.instances[-1].run()
    assert not settings.contains(usage.LAST_SENT_KEY)
    reporter.start()
    DeferredThread.instances[-1].run()
    assert len(calls) == 2
    assert not settings.contains(usage.LAST_SENT_KEY)


def test_opt_out_ignores_inflight_success(setup):
    reporter, settings, calls, _now, _heartbeats = setup
    reporter.set_enabled(True)
    old_seed = settings.value(usage.SEED_KEY)
    reporter.set_enabled(False)
    reporter._on_finished(usage.client_config_install_id(str(old_seed)), True)
    assert not settings.contains(usage.SEED_KEY)
    assert not settings.contains(usage.LAST_SENT_KEY)
    assert not calls


@pytest.mark.parametrize("stored", [False, "false", "0"])
def test_existing_explicit_opt_out_remains_disabled(setup, stored):
    reporter, settings, calls, _now, _heartbeats = setup
    settings.setValue(usage.ENABLED_KEY, stored)
    reporter.start()
    assert not reporter.enabled()
    assert not DeferredThread.instances and not calls
    assert not settings.contains(usage.SEED_KEY)


def test_shutdown_cancels_queued_and_future_reports(setup):
    reporter, settings, calls, _now, _heartbeats = setup
    reporter.start()
    seed = settings.value(usage.SEED_KEY)
    reporter.shutdown()
    DeferredThread.instances[-1].run()
    reporter.start()
    assert not calls
    assert not reporter._timer.isActive()
    assert not settings.contains(usage.LAST_SENT_KEY)
    assert settings.value(usage.SEED_KEY) == seed


def test_startup_preserves_existing_identity_and_daily_schedule(setup):
    reporter, settings, calls, now, _heartbeats = setup
    seed = secrets.token_hex(32)
    settings.setValue(usage.SEED_KEY, seed)
    settings.setValue(usage.LAST_SENT_KEY, now[0])
    reporter.start()
    assert not DeferredThread.instances and not calls
    assert reporter._timer.isActive()
    assert settings.value(usage.SEED_KEY) == seed
    reporter.shutdown()


def _wait_for(qapp, predicate, timeout=2.0):
    from PyQt6.QtTest import QTest
    deadline = time.monotonic() + timeout
    while not predicate() and time.monotonic() < deadline:
        QTest.qWait(5)
    assert predicate()


def test_running_application_reports_again_and_opt_out_stops_it(qapp, tmp_path, monkeypatch):
    from PyQt6.QtTest import QTest
    monkeypatch.setattr(usage, 'INTERVAL_SECONDS', 0.08)
    monkeypatch.delenv('OPENFOCUS_DISABLE_TELEMETRY', raising=False)
    settings = QSettings(str(tmp_path / 'running.ini'), QSettings.Format.IniFormat)
    settings.setValue(usage.ENABLED_KEY, True)
    settings.setValue(usage.SEED_KEY, secrets.token_hex(32))
    settings.setValue(usage.LAST_SENT_KEY, time.time())
    calls = []
    reporter = UsageAnalytics(settings=settings, sender=lambda payload: calls.append(payload) or True)
    try:
        reporter.start()
        assert not calls
        _wait_for(qapp, lambda: len(calls) >= 2)
        reporter.set_enabled(False)
        count = len(calls)
        QTest.qWait(200)
        assert len(calls) == count
        assert not settings.contains(usage.SEED_KEY)
    finally:
        reporter.shutdown()


def test_failed_report_retries_while_application_remains_open(qapp, tmp_path, monkeypatch):
    monkeypatch.setattr(usage, 'RETRY_INTERVAL_SECONDS', 0.05, raising=False)
    monkeypatch.delenv('OPENFOCUS_DISABLE_TELEMETRY', raising=False)
    settings = QSettings(str(tmp_path / 'offline.ini'), QSettings.Format.IniFormat)
    attempts = []
    def send(payload):
        attempts.append(payload)
        if len(attempts) == 1:
            raise OSError('offline')
        return True
    reporter = UsageAnalytics(settings=settings, sender=send)
    try:
        reporter.set_enabled(True)
        _wait_for(qapp, lambda: len(attempts) >= 2)
        _wait_for(qapp, lambda: settings.contains(usage.LAST_SENT_KEY))
    finally:
        reporter.set_enabled(False)
        reporter.shutdown()


def test_inflight_report_does_not_signal_after_shutdown(qapp, tmp_path, monkeypatch):
    from threading import Event

    monkeypatch.delenv('OPENFOCUS_DISABLE_TELEMETRY', raising=False)
    started, release = Event(), Event()
    notifications = []
    settings = QSettings(str(tmp_path / 'shutdown.ini'), QSettings.Format.IniFormat)

    def blocked_send(_payload):
        started.set()
        assert release.wait(5)
        return True

    reporter = UsageAnalytics(settings=settings, sender=blocked_send)
    reporter._finished.connect(lambda *args: notifications.append(args))
    reporter.start()
    worker = reporter._thread
    try:
        assert started.wait(5)
        reporter.shutdown()
        release.set()
        worker.join(5)
        assert not worker.is_alive()
        qapp.processEvents()
        assert notifications == []
    finally:
        release.set()
        worker.join(5)
        reporter.shutdown()


def test_http_reporting_survives_default_python_agent_block(monkeypatch):
    from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
    from threading import Thread

    class Handler(BaseHTTPRequestHandler):
        def do_POST(self):
            self.rfile.read(int(self.headers['Content-Length']))
            agent = self.headers.get('User-Agent', '')
            self.send_response(403 if agent.startswith('Python-urllib/') else 204)
            self.end_headers()

        def log_message(self, *args):
            pass

    server = ThreadingHTTPServer(('127.0.0.1', 0), Handler)
    thread = Thread(target=server.serve_forever, daemon=True)
    thread.start()
    try:
        monkeypatch.setattr(usage, 'ENDPOINT', f'http://127.0.0.1:{server.server_port}/api/usage')
        assert usage._send({'installation_id': secrets.token_hex(32),
                            'version': APP_VERSION, 'platform': 'linux'})
    finally:
        server.shutdown()
        thread.join(timeout=5)
        server.server_close()


def test_heartbeat_http_posts_the_documented_payload(monkeypatch):
    from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
    from threading import Thread
    import json

    received = []

    class Handler(BaseHTTPRequestHandler):
        def do_POST(self):
            received.append((self.path, json.loads(self.rfile.read(int(self.headers['Content-Length'])))))
            self.send_response(204)
            self.end_headers()

        def log_message(self, *args):
            pass

    server = ThreadingHTTPServer(('127.0.0.1', 0), Handler)
    thread = Thread(target=server.serve_forever, daemon=True)
    thread.start()
    try:
        monkeypatch.setenv('OPENFOCUS_ACCOUNT_BASE_URL', f'http://127.0.0.1:{server.server_port}')
        assert usage._send_heartbeat({'install_hash': 'f' * 64})
        path, payload = received[-1]
        assert path == usage.HEARTBEAT_PATH and payload == {'install_hash': 'f' * 64}
    finally:
        server.shutdown()
        thread.join(timeout=5)
        server.server_close()
