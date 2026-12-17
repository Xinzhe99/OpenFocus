"""Default-on, best-effort reporting of active installations.

QSettings is accessed only on the Qt thread; the daemon only performs HTTP.
"""
import json
import math
import threading
import time
import uuid

from PyQt6.QtCore import QObject, QTimer, pyqtSignal

from constants import app_display_version
from utils._http_client import detect_platform as _platform, user_agent
from utils.feature_telemetry import get_feature_telemetry
from utils.settings_store import get_settings

ENABLED_KEY = "usage/enabled"
ID_KEY = "usage/installation_id"
LAST_SENT_KEY = "usage/last_sent_epoch"
ENDPOINT = "https://openfocus.top/api/usage"
INTERVAL_SECONDS = 24 * 60 * 60
RETRY_INTERVAL_SECONDS = 60 * 60


def __getattr__(name):
    """Serve the deferred urllib seam lazily; importing this module stays network-free."""
    if name == "urllib":
        import urllib.request
        globals()["urllib"] = urllib
        return urllib
    raise AttributeError(name)


def _send(payload):
    import urllib.request
    from utils._http_client import user_agent
    from utils.tls import open_url

    request = urllib.request.Request(
        ENDPOINT, data=json.dumps(payload).encode("utf-8"),
        headers={"Content-Type": "application/json", "User-Agent": user_agent()}, method="POST",
    )
    with open_url(urllib.request.urlopen, request, timeout=5) as response:
        return response.status == 204


class UsageAnalytics(QObject):
    _finished = pyqtSignal(str, bool)

    def __init__(self, parent=None, settings=None, sender=None, clock=None):
        super().__init__(parent)
        self.settings = settings if settings is not None else get_settings()
        self._cancel = self._thread = None
        self.sender = sender if sender is not None else _send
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
        return str(self.settings.value(ENABLED_KEY, True)).lower() in ("true", "1", "yes", "on")

    def set_enabled(self, enabled):
        if enabled:
            if not self.enabled() or not self.settings.value(ID_KEY, ""):
                self.settings.setValue(ID_KEY, str(uuid.uuid4()))
                self.settings.remove(LAST_SENT_KEY)
            self.settings.setValue(ENABLED_KEY, True)
            self.settings.sync()
            get_feature_telemetry().set_enabled(True, reopen=True)
            self.start()
            return
        self._timer.stop()
        if self._cancel is not None:
            self._cancel.set()
        self.settings.setValue(ENABLED_KEY, False)
        self.settings.remove(ID_KEY)
        self.settings.remove(LAST_SENT_KEY)
        self.settings.sync()
        get_feature_telemetry().set_enabled(False)

    def _schedule(self, delay):
        if not self._closed and self.enabled():
            self._timer.start(math.ceil(max(0.001, min(delay, INTERVAL_SECONDS)) * 1000))

    def start(self):
        is_enabled = self.enabled()
        get_feature_telemetry().set_enabled(is_enabled, reopen=not self._closed)
        if self._closed or not is_enabled or self._thread is not None:
            if self._closed or not is_enabled:
                self._timer.stop()
            return
        self._timer.stop()
        if (platform := _platform()) is None:
            return
        installation_id = str(self.settings.value(ID_KEY, "") or "")
        if not installation_id:
            installation_id = str(uuid.uuid4())
            self.settings.setValue(ID_KEY, installation_id)
            self.settings.remove(LAST_SENT_KEY)
            self.settings.sync()
        try:
            last_sent = float(self.settings.value(LAST_SENT_KEY, 0) or 0)
        except (TypeError, ValueError):
            last_sent = 0
        if last_sent and (remaining := last_sent + INTERVAL_SECONDS - self.clock()) > 0:
            self._schedule(remaining)
            return
        cancel = self._cancel = threading.Event()
        payload = {"installation_id": installation_id, "version": app_display_version(), "platform": platform}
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
            self._schedule(RETRY_INTERVAL_SECONDS)

    def _on_finished(self, installation_id, success):
        self._thread = self._cancel = None
        if self._closed or not self.enabled():
            return
        if self.settings.value(ID_KEY, "") != installation_id:
            self.start()
        elif success:
            self.settings.setValue(LAST_SENT_KEY, self.clock())
            self.settings.sync()
            self._schedule(INTERVAL_SECONDS)
        else:
            self._schedule(RETRY_INTERVAL_SECONDS)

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
