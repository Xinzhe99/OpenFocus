"""Default-on, best-effort reporting of active installations.

QSettings is accessed only on the Qt thread; the daemon only performs HTTP.

The installation identity is a random 256-bit seed stored under
``usage/install_seed``. It is never sent raw: every service receives its own
domain-separated SHA-256 hash, so no two endpoints can correlate an install.
"""
import hashlib
import json
import math
import os
import secrets
import sys
import threading
import time

from PyQt6.QtCore import QObject, QTimer, pyqtSignal

from constants import APP_VERSION, app_display_version
from utils._http_client import detect_platform as _platform, user_agent
from utils.feature_telemetry import get_feature_telemetry, is_feature_telemetry_enabled
from utils.logging_setup import get_logger
from utils.settings_store import get_settings

_logger = get_logger(__name__)

ENABLED_KEY = "usage/enabled"
SEED_KEY = "usage/install_seed"
LEGACY_ID_KEY = "usage/installation_id"
LAST_SENT_KEY = "usage/last_sent_epoch"
ENDPOINT = "https://openfocus.top/api/usage"
HEARTBEAT_PATH = "/v1/telemetry/heartbeat"
HEARTBEAT_TIMEOUT_SECONDS = 5.0
INTERVAL_SECONDS = 24 * 60 * 60
RETRY_INTERVAL_SECONDS = 60 * 60
_CLIENT_CONFIG_DOMAIN = "OpenFocus/client-config/v1"
_PLATFORMS = {"win32": "windows", "darwin": "macos", "linux": "linux"}
_HEARTBEAT_DOMAIN = "OpenFocus/heartbeat/v1"
DISABLE_ENV_VAR = "OPENFOCUS_DISABLE_TELEMETRY"


def __getattr__(name):
    """Serve the deferred urllib seam lazily; importing this module stays network-free."""
    if name == "urllib":
        import urllib.request
        globals()["urllib"] = urllib
        return urllib
    raise AttributeError(name)


def _hash_install(seed, domain):
    return hashlib.sha256(f"{domain}/{seed}".encode()).hexdigest()


def heartbeat_install_hash(seed):
    """The seed hashed only for ``POST /v1/telemetry/heartbeat``."""
    return _hash_install(seed, _HEARTBEAT_DOMAIN)


def client_config_install_id(seed):
    """The seed hashed only for ``GET /v1/client-config`` and usage reporting."""
    return _hash_install(seed, _CLIENT_CONFIG_DOMAIN)


def _resolve_channel():
    from build_identity import BETA_SUFFIX
    from utils.updater import is_beta

    return "beta" if is_beta(app_display_version()) or str(BETA_SUFFIX).strip() else "stable"


def _service_language():
    from locales import trans

    lang = str(getattr(trans, "current_lang", "") or "en")[:2].lower()
    return lang if len(lang) == 2 and lang.isalpha() else "en"


def _detect_platform():
    """The canonical platform name for the heartbeat, never a raw ``sys.platform``."""
    return _PLATFORMS.get(sys.platform)


def _telemetry_allowed() -> bool:
    """Local usage consent, the environment kill switch and the remote gate together."""
    if (raw := os.environ.get(DISABLE_ENV_VAR)) is not None and raw.strip().lower() in ("1", "true", "yes", "on"):
        return False
    return is_feature_telemetry_enabled()


def _send(payload):
    import urllib.request
    from utils.tls import open_url

    request = urllib.request.Request(
        ENDPOINT, data=json.dumps(payload).encode("utf-8"),
        headers={"Content-Type": "application/json", "User-Agent": user_agent()}, method="POST",
    )
    with open_url(urllib.request.urlopen, request, timeout=5) as response:
        return response.status == 204


def _send_heartbeat(payload):
    import urllib.request
    from utils import account_client
    from utils.tls import open_url

    base = (os.environ.get("OPENFOCUS_ACCOUNT_BASE_URL") or "").strip() or account_client.BASE_URL
    request = urllib.request.Request(
        base.rstrip("/") + HEARTBEAT_PATH, data=json.dumps(payload).encode("utf-8"),
        headers={"Content-Type": "application/json", "User-Agent": user_agent()}, method="POST",
    )
    with open_url(urllib.request.urlopen, request, timeout=HEARTBEAT_TIMEOUT_SECONDS) as response:
        return response.status in (200, 201, 204)


class UsageAnalytics(QObject):
    _finished = pyqtSignal(str, bool)

    def __init__(self, parent=None, settings=None, sender=None, clock=None, heartbeat_sender=None):
        super().__init__(parent)
        self.settings = settings if settings is not None else get_settings()
        self._cancel = self._thread = None
        self.sender = sender if sender is not None else _send
        self.heartbeat_sender = heartbeat_sender if heartbeat_sender is not None else _send_heartbeat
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

    def _persist_seed(self, seed):
        self.settings.setValue(SEED_KEY, seed)
        self.settings.remove(LEGACY_ID_KEY)
        self.settings.remove(LAST_SENT_KEY)

    def _forget_identity(self):
        self.settings.remove(SEED_KEY)
        self.settings.remove(LEGACY_ID_KEY)
        self.settings.remove(LAST_SENT_KEY)

    def install_seed(self):
        """Return the stored seed, migrating a legacy installation ID once."""
        if seed := str(self.settings.value(SEED_KEY, "") or ""):
            return seed
        seed = str(self.settings.value(LEGACY_ID_KEY, "") or "") or secrets.token_hex(32)
        self._persist_seed(seed)
        self.settings.sync()
        return seed

    def set_enabled(self, enabled):
        if enabled:
            if not self.enabled():
                self._persist_seed(secrets.token_hex(32))
            elif not self.settings.value(SEED_KEY, ""):
                self.install_seed()
            self.settings.setValue(ENABLED_KEY, True)
            self.settings.sync()
            get_feature_telemetry().set_enabled(True, reopen=True)
            self.start()
            return
        self._timer.stop()
        if self._cancel is not None:
            self._cancel.set()
        self.settings.setValue(ENABLED_KEY, False)
        self._forget_identity()
        self.settings.sync()
        get_feature_telemetry().set_enabled(False)

    def _schedule(self, delay):
        if not self._closed and self.enabled():
            self._timer.start(math.ceil(max(0.001, min(delay, INTERVAL_SECONDS)) * 1000))

    def start_heartbeat(self, *, new_run=True):
        """Post one anonymous heartbeat off the GUI thread; silent when offline."""
        if self._closed or not self.enabled() or not _telemetry_allowed():
            return
        payload = {
            "install_hash": heartbeat_install_hash(self.install_seed()),
            "app_version": APP_VERSION,
            "platform": _detect_platform(),
            "channel": _resolve_channel(),
            "locale": _service_language(),
            "new_run": bool(new_run),
        }
        sender = self.heartbeat_sender
        finished, allowed, gate, completion = self._finished, _telemetry_allowed, self._signal_gate, self._completion_allowed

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
        if (platform := _platform()) is None:
            return
        installation_id = client_config_install_id(self.install_seed())
        try:
            last_sent = float(self.settings.value(LAST_SENT_KEY, 0) or 0)
        except (TypeError, ValueError):
            last_sent = 0
        if last_sent and (remaining := last_sent + INTERVAL_SECONDS - self.clock()) > 0:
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
            self._schedule(RETRY_INTERVAL_SECONDS)

    def _on_finished(self, installation_id, success):
        if not installation_id:  # A heartbeat completion carries no installation identity.
            return
        self._thread = self._cancel = None
        if self._closed or not self.enabled():
            return
        if client_config_install_id(str(self.settings.value(SEED_KEY, "") or "")) != installation_id:
            self.settings.remove(LAST_SENT_KEY)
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
