"""Qt timer/signal driver for desktop usage analytics and heartbeats."""
from __future__ import annotations

import math
import secrets
import threading
import time

from PyQt6.QtCore import QObject, QTimer, pyqtSignal

from constants import APP_VERSION
from utils import usage_analytics as _ua
from utils._http_client import detect_platform as _platform
from utils.feature_telemetry import get_feature_telemetry
from utils.logging_setup import get_logger
from utils.settings_store import get_settings

_logger = get_logger(__name__)


class UsageAnalytics(QObject):
    _finished = pyqtSignal(str, bool)

    def __init__(self, parent=None, settings=None, sender=None, clock=None, heartbeat_sender=None):
        super().__init__(parent)
        self.settings = settings if settings is not None else get_settings()
        self._cancel = self._thread = None
        self.sender = sender if sender is not None else _ua._send
        self.heartbeat_sender = heartbeat_sender if heartbeat_sender is not None else _ua._send_heartbeat
        self.clock = clock if clock is not None else time.time
        self._closed = False
        self._signal_gate = threading.RLock()
        self._completion_allowed = threading.Event()
        self._completion_allowed.set()
        self._timer = QTimer(self)
        self._timer.setSingleShot(True)
        self._timer.timeout.connect(self.start)
        self._finished.connect(self._on_finished)
        get_feature_telemetry().set_enabled(self.enabled(), reopen=True)

    def enabled(self):
        return str(self.settings.value(_ua.ENABLED_KEY, True)).lower() in ("true", "1", "yes", "on")

    def _persist_seed(self, seed):
        self.settings.setValue(_ua.SEED_KEY, seed)
        self.settings.remove(_ua.LEGACY_ID_KEY)
        self.settings.remove(_ua.LAST_SENT_KEY)

    def _forget_identity(self):
        self.settings.remove(_ua.SEED_KEY)
        self.settings.remove(_ua.LEGACY_ID_KEY)
        self.settings.remove(_ua.LAST_SENT_KEY)

    def install_seed(self):
        """Return the stored seed, migrating a legacy installation ID once."""
        if seed := str(self.settings.value(_ua.SEED_KEY, "") or ""):
            return seed
        seed = str(self.settings.value(_ua.LEGACY_ID_KEY, "") or "") or secrets.token_hex(32)
        self._persist_seed(seed)
        self.settings.sync()
        return seed

    def set_enabled(self, enabled):
        if enabled:
            if not self.enabled():
                self._persist_seed(secrets.token_hex(32))
            elif not self.settings.value(_ua.SEED_KEY, ""):
                self.install_seed()
            self.settings.setValue(_ua.ENABLED_KEY, True)
            self.settings.sync()
            get_feature_telemetry().set_enabled(True, reopen=True)
            self.start()
            return
        self._timer.stop()
        if self._cancel is not None:
            self._cancel.set()
        self.settings.setValue(_ua.ENABLED_KEY, False)
        self._forget_identity()
        self.settings.sync()
        get_feature_telemetry().set_enabled(False)

    def _schedule(self, delay):
        if not self._closed and self.enabled():
            self._timer.start(math.ceil(max(0.001, min(delay, _ua.INTERVAL_SECONDS)) * 1000))

    def start_heartbeat(self, *, new_run=True):
        """Post one anonymous heartbeat off the GUI thread; silent when offline."""
        if self._closed or not self.enabled() or not _ua._telemetry_allowed():
            return
        payload = {
            "install_hash": _ua.heartbeat_install_hash(self.install_seed()),
            "app_version": APP_VERSION,
            "platform": _ua._detect_platform(),
            "channel": _ua._resolve_channel(),
            "locale": _ua._service_language(),
            "new_run": bool(new_run),
        }
        sender = self.heartbeat_sender
        finished, allowed, gate, completion = self._finished, _ua._telemetry_allowed, self._signal_gate, self._completion_allowed

        def run():
            try:
                ok = allowed() and bool(sender(payload))
            except Exception as exc:
                _logger.debug("usage heartbeat dropped (%s)", type(exc).__name__)
                ok = False
            with gate:
                if completion.is_set():
                    try:
                        finished.emit("", ok)
                    except RuntimeError:
                        pass

        try:
            threading.Thread(target=run, daemon=True, name="usage-heartbeat").start()
        except RuntimeError as exc:
            _logger.debug("usage heartbeat thread failed (%s)", type(exc).__name__)

    def start(self):
        is_enabled = self.enabled()
        get_feature_telemetry().set_enabled(is_enabled, reopen=not self._closed)
        if self._closed or not is_enabled or self._thread is not None:
            if self._closed or not is_enabled:
                self._timer.stop()
            return
        self._timer.stop()
        if _ua.disabled_by_environment() or (platform := _platform()) is None:
            return
        installation_id = _ua.client_config_install_id(self.install_seed())
        try:
            last_sent = float(self.settings.value(_ua.LAST_SENT_KEY, 0) or 0)
        except (TypeError, ValueError):
            last_sent = 0
        if last_sent and (remaining := last_sent + _ua.INTERVAL_SECONDS - self.clock()) > 0:
            self._schedule(remaining)
            return
        cancel = self._cancel = threading.Event()
        payload = {"installation_id": installation_id, "version": APP_VERSION, "platform": platform}
        sender, finished, gate, allowed = self.sender, self._finished, self._signal_gate, self._completion_allowed

        def run():
            try:
                success = not cancel.is_set() and bool(sender(payload))
            except Exception:
                success = False
            with gate:
                if allowed.is_set():
                    try:
                        finished.emit(installation_id, success)
                    except RuntimeError:
                        pass

        try:
            self._thread = threading.Thread(target=run, daemon=True, name="usage-analytics")
            self._thread.start()
        except RuntimeError:
            self._thread = self._cancel = None
            self._schedule(_ua.RETRY_INTERVAL_SECONDS)

    def _on_finished(self, installation_id, success):
        if not installation_id:  # A heartbeat completion carries no installation identity.
            return
        self._thread = self._cancel = None
        if self._closed or not self.enabled():
            return
        if _ua.client_config_install_id(str(self.settings.value(_ua.SEED_KEY, "") or "")) != installation_id:
            self.settings.remove(_ua.LAST_SENT_KEY)
            self.start()
        elif success:
            self.settings.setValue(_ua.LAST_SENT_KEY, self.clock())
            self.settings.sync()
            self._schedule(_ua.INTERVAL_SECONDS)
        else:
            self._schedule(_ua.RETRY_INTERVAL_SECONDS)

    def shutdown(self, *, telemetry_timeout: float | None = None):
        self._closed = True
        with self._signal_gate:
            self._completion_allowed.clear()
        self._timer.stop()
        if self._cancel is not None:
            self._cancel.set()
        if telemetry_timeout is None:
            get_feature_telemetry().shutdown()
        else:
            get_feature_telemetry().shutdown(timeout=telemetry_timeout)
