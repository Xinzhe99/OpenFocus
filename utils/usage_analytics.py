"""Default-on, best-effort reporting of active installations.

QSettings is accessed only on the Qt thread; the daemon only performs HTTP.

The installation identity is a random 256-bit seed stored under
``usage/install_seed``. It is never sent raw: every service receives its own
domain-separated SHA-256 hash, so no two endpoints can correlate an install.
"""
import hashlib
import json
import os
import sys

from constants import app_display_version
from utils._http_client import user_agent
from utils.feature_telemetry import is_feature_telemetry_enabled
from utils.logging_setup import get_logger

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


def disabled_by_environment() -> bool:
    """Whether the environment turns reporting off for this process."""
    return os.environ.get(DISABLE_ENV_VAR, "").strip().lower() in ("1", "true", "yes", "on")


def _telemetry_allowed() -> bool:
    """Local usage consent, the environment kill switch and the remote gate together."""
    return not disabled_by_environment() and is_feature_telemetry_enabled()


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
