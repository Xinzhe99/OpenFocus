"""Developer Options key verification, local grant persistence, and feature gating."""
from __future__ import annotations

from dataclasses import dataclass, field
from datetime import datetime, timezone
import json
import socket
import sys
from typing import TYPE_CHECKING, Any, Callable, Mapping, Optional

from constants import app_display_version
from utils import account_client as _account_client
from utils.logging_setup import get_logger
from utils.settings_store import get_settings

if TYPE_CHECKING:
    from utils.gallery_client import HttpResponse

_logger = get_logger(__name__)
FEATURE_COMMUNITY: str = "community"
KNOWN_DEVELOPER_FEATURES: tuple[str, ...] = (FEATURE_COMMUNITY,)
DEVELOPER_VERIFY_ROUTE: str = "/api/v1/developer/verify-key"
DEFAULT_TIMEOUT_SEC: float = 5.0
MAX_RESPONSE_BYTES: int = 64 * 1024
DEVELOPER_GRANT_KEY: str = "developer/grant"
DEVELOPER_SECRET_KEY: str = "developer/key_secret"
DEVELOPER_FEATURE_PREFIX: str = "developer/feature/"
_LOOPBACK_HOSTS = frozenset({"127.0.0.1", "localhost", "::1"})
_REVOKED_ERROR_CODES = frozenset({
    "invalid_key", "key_revoked", "revoked", "key_expired", "expired", "unauthorized", "forbidden",
})

def _utc_now_iso() -> str:
    return datetime.now(timezone.utc).replace(microsecond=0).isoformat().replace("+00:00", "Z")

def _parse_iso_datetime(value: Optional[str]) -> Optional[datetime]:
    if not isinstance(value, str) or not (text := value.strip()):
        return None
    if text.endswith(("Z", "z")):
        text = text[:-1] + "+00:00"
    try:
        dt = datetime.fromisoformat(text)
    except ValueError:
        return None
    return (dt.replace(tzinfo=timezone.utc) if dt.tzinfo is None else dt).astimezone(timezone.utc)

def _normalize_features(raw: Any) -> list[str]:
    if not isinstance(raw, (list, tuple, set)):
        return []
    seen: list[str] = []
    for item in raw:
        if isinstance(item, str) and (code := item.strip().lower()) and code not in seen:
            seen.append(code)
    return seen

def mask_key_prefix(key: str) -> str:
    """Return a non-sensitive display prefix for a developer key."""
    if not (cleaned := (key or "").strip()):
        return ""
    return f"{cleaned[:2 if len(cleaned) <= 6 else (4 if len(cleaned) <= 10 else 8)]}..."

def _validate_base_url(url: str) -> str:
    import urllib.parse

    parsed = urllib.parse.urlsplit(url)
    if (not parsed.netloc or parsed.username or parsed.password or parsed.query
            or parsed.fragment or parsed.path not in ("", "/")):
        raise ValueError("Developer API base URL must be a valid origin")
    if parsed.scheme == "https" or (parsed.scheme == "http" and parsed.hostname in _LOOPBACK_HOSTS):
        return url.rstrip("/")
    raise ValueError("Developer API base URL must use HTTPS (or loopback HTTP for tests)")

def _default_headers(bearer_token: Optional[str] = None) -> dict[str, str]:
    headers = {
        "Accept": "application/json", "Content-Type": "application/json",
        "User-Agent": f"OpenFocus/{app_display_version()}",
        "X-OpenFocus-Platform": {"win32": "windows", "darwin": "macos"}.get(sys.platform, "linux"),
        "X-OpenFocus-Run": _account_client._RUN_ID,
        "X-OpenFocus-Run-Started": str(_account_client._RUN_STARTED),
    }
    if isinstance(bearer_token, str) and bearer_token.strip():
        headers["Authorization"] = f"Bearer {bearer_token.strip()}"
    return headers

def _default_transport(method: str, url: str, headers: Mapping[str, str],
                       body: Optional[bytes], timeout: float) -> HttpResponse:
    import urllib.error
    import urllib.request
    from urllib.request import HTTPRedirectHandler
    from utils.gallery_client import HttpResponse
    from utils.tls import https_handlers

    class _NoRedirect(HTTPRedirectHandler):
        def redirect_request(self, req, fp, code, msg, headers, newurl):
            return None

    req = urllib.request.Request(url, data=body, headers=dict(headers), method=method)
    try:
        with urllib.request.build_opener(_NoRedirect(), *https_handlers()).open(req, timeout=timeout) as resp:
            if len(data := resp.read(MAX_RESPONSE_BYTES + 1)) > MAX_RESPONSE_BYTES:
                raise ValueError("Developer verification response too large")
            return HttpResponse(status=int(getattr(resp, "status", 200)),
                                headers=dict(resp.headers.items()), body=data)
    except urllib.error.HTTPError as err:
        resp_headers = dict(err.headers.items()) if err.headers else {}
        try:
            data = err.read(MAX_RESPONSE_BYTES)
        except Exception:
            data = b""
        return HttpResponse(status=int(err.code), headers=resp_headers, body=data)

@dataclass
class DeveloperGrant:
    """Server-verified developer unlock grant stored locally."""

    key_prefix: str = ""
    label: str = ""
    features: list[str] = field(default_factory=list)
    verified_at: str = ""
    expires_at: Optional[str] = None
    server_validated: bool = False

    def __post_init__(self) -> None:
        self.key_prefix, self.label = str(self.key_prefix or "").strip(), str(self.label or "").strip()
        self.features, self.verified_at = _normalize_features(self.features), str(self.verified_at or "").strip()
        self.expires_at = (str(self.expires_at).strip()
                           if isinstance(self.expires_at, str) and self.expires_at.strip() else None)
        self.server_validated = bool(self.server_validated)

    def is_expired(self, *, now: Optional[datetime] = None) -> bool:
        if not self.expires_at:
            return False
        if (expiry := _parse_iso_datetime(self.expires_at)) is None:
            return True
        return (now.astimezone(timezone.utc) if now is not None else datetime.now(timezone.utc)) >= expiry

    def is_active(self, *, now: Optional[datetime] = None) -> bool:
        return bool(self.server_validated and self.features and not self.is_expired(now=now))

    def has_feature(self, feature: str, *, now: Optional[datetime] = None) -> bool:
        return bool((code := (feature or "").strip().lower()) and self.is_active(now=now) and code in self.features)

    def to_dict(self) -> dict[str, Any]:
        return {"key_prefix": self.key_prefix, "label": self.label, "features": list(self.features),
                "verified_at": self.verified_at, "expires_at": self.expires_at,
                "server_validated": self.server_validated}

    @classmethod
    def from_dict(cls, data: Mapping[str, Any]) -> "DeveloperGrant":
        if not isinstance(data, Mapping):
            return cls()
        return cls(key_prefix=str(data.get("key_prefix") or ""), label=str(data.get("label") or ""),
                   features=_normalize_features(data.get("features")), verified_at=str(data.get("verified_at") or ""),
                   expires_at=data.get("expires_at") if isinstance(data.get("expires_at"), str) else None,
                   server_validated=bool(data.get("server_validated", False)))

@dataclass(frozen=True)
class DeveloperKeyVerificationResult:
    """Outcome of remote developer-key verification."""

    ok: bool
    valid: bool
    status: str
    grant: Optional[DeveloperGrant] = None
    error_code: str = ""
    revoked: bool = False
    network_error: bool = False

def _fail(status: str, error_code: str, *, ok: bool = False,
          revoked: bool = False, network_error: bool = False) -> DeveloperKeyVerificationResult:
    return DeveloperKeyVerificationResult(ok=ok, valid=False, status=status, error_code=error_code,
                                          revoked=revoked, network_error=network_error)

def _rejected_result(err_code: str) -> DeveloperKeyVerificationResult:
    code = err_code or "invalid_key"
    return _fail("expired" if "expired" in code else ("revoked" if "revoked" in code else "invalid"),
                 code, ok=True, revoked=True)

def verify_developer_key_remote(
    key: str, *, base_url: Optional[str] = None, transport: Optional[Callable[..., HttpResponse]] = None,
    timeout: float = DEFAULT_TIMEOUT_SEC, bearer_token: Optional[str] = None,
) -> DeveloperKeyVerificationResult:
    """Verify an admin-issued developer key via ``POST /api/v1/developer/verify-key``."""
    import urllib.error
    from http.client import HTTPException
    from utils.tls import classify_network_error

    if not (cleaned := (key or "").strip()):
        return _fail("invalid", "empty_key")
    url = f"{_validate_base_url(base_url or _account_client.BASE_URL)}{DEVELOPER_VERIFY_ROUTE}"
    body = json.dumps({"key": cleaned}, separators=(",", ":")).encode("utf-8")
    try:
        resp = (transport or _default_transport)("POST", url, _default_headers(bearer_token), body, float(timeout))
    except (urllib.error.URLError, socket.timeout, TimeoutError, OSError, HTTPException) as exc:
        err_kind = classify_network_error(exc) or "network_error"
        _logger.debug("Developer key verification unreachable: %s", err_kind)
        return _fail("unreachable", err_kind, network_error=True)
    except Exception:
        _logger.debug("Developer key verification failed unexpectedly", exc_info=True)
        return _fail("unreachable", "network_error", network_error=True)
    payload: dict[str, Any] = {}
    if resp.body:
        try:
            if isinstance(decoded := json.loads(resp.body.decode("utf-8")), dict):
                payload = decoded
        except (UnicodeDecodeError, ValueError):
            payload = {}
    if resp.status == 429:
        return _fail("rate_limited", "rate_limited")
    if resp.status in (401, 403):
        return _rejected_result(str(payload.get("error") or "invalid_key").strip().lower())
    if resp.status >= 500 or resp.status in (404, 408):
        return _fail("unreachable", f"http_{resp.status}", network_error=True)
    if resp.status != 200:
        err_code = str(payload.get("error") or f"http_{resp.status}").strip().lower()
        revoked = err_code in _REVOKED_ERROR_CODES
        return _fail("invalid" if revoked else "unreachable", err_code, ok=revoked,
                     revoked=revoked, network_error=not revoked)
    if not (payload.get("valid") is True and payload.get("ok", True) is not False):
        return _rejected_result(str(payload.get("error") or "invalid_key").strip().lower())
    expires_raw, prefix_raw = payload.get("expires_at"), payload.get("key_prefix")
    grant = DeveloperGrant(
        key_prefix=prefix_raw.strip() if isinstance(prefix_raw, str) and prefix_raw.strip() else mask_key_prefix(cleaned),
        label=str(payload.get("label") or "").strip(), features=_normalize_features(payload.get("features")),
        verified_at=_utc_now_iso(),
        expires_at=expires_raw.strip() if isinstance(expires_raw, str) and expires_raw.strip() else None,
        server_validated=True,
    )
    if grant.is_expired():
        return _fail("expired", "key_expired", ok=True, revoked=True)
    if not grant.features:
        return _fail("invalid", "no_features", ok=True, revoked=True)
    return DeveloperKeyVerificationResult(ok=True, valid=True, status="valid", grant=grant)

def _settings_store(settings: Any = None) -> Any:
    return settings if settings is not None else get_settings()

def _feature_settings_key(feature: str) -> str:
    return f"{DEVELOPER_FEATURE_PREFIX}{(feature or '').strip().lower()}"

def _read_bool(store: Any, key: str, default: bool = False) -> bool:
    try:
        if not store.contains(key):
            return default
        raw = store.value(key, default)
        return raw if isinstance(raw, bool) else str(raw).strip().lower() in ("true", "1", "yes", "on")
    except Exception:
        _logger.debug("Developer option %s read failed", key, exc_info=True)
        return default

def _read_str(store: Any, key: str) -> str:
    try:
        if not store.contains(key):
            return ""
        return raw.strip() if isinstance(raw := store.value(key, ""), str) else ""
    except Exception:
        _logger.debug("Developer option %s read failed", key, exc_info=True)
        return ""

def load_developer_grant(*, settings: Any = None) -> Optional[DeveloperGrant]:
    """Load the persisted DeveloperGrant, or None if absent or malformed."""
    if not (raw := _read_str(_settings_store(settings), DEVELOPER_GRANT_KEY)):
        return None
    try:
        if not isinstance(data := json.loads(raw), Mapping):
            return None
        grant = DeveloperGrant.from_dict(data)
        return grant if grant.server_validated and grant.features else None
    except Exception:
        _logger.debug("Persisted developer grant rejected", exc_info=True)
        return None

def load_developer_key_secret(*, settings: Any = None) -> str:
    """Return the saved developer key used for background revalidation, or ''."""
    return _read_str(_settings_store(settings), DEVELOPER_SECRET_KEY)

def save_developer_grant(grant: DeveloperGrant, *, key: Optional[str] = None,
                         settings: Any = None) -> DeveloperGrant:
    """Persist a verified DeveloperGrant (and optional key for startup revalidation)."""
    store = _settings_store(settings)
    store.setValue(DEVELOPER_GRANT_KEY, json.dumps(grant.to_dict(), sort_keys=True))
    if key is not None:
        store.setValue(DEVELOPER_SECRET_KEY, cleaned) if (cleaned := key.strip()) else store.remove(DEVELOPER_SECRET_KEY)
    for feat in KNOWN_DEVELOPER_FEATURES:
        if not grant.has_feature(feat):
            store.setValue(_feature_settings_key(feat), False)
    store.sync()
    return grant

def clear_developer_grant(*, settings: Any = None) -> None:
    """Clear the persisted developer grant, key secret, and all feature toggles."""
    store = _settings_store(settings)
    for key in (DEVELOPER_GRANT_KEY, DEVELOPER_SECRET_KEY, *(_feature_settings_key(f) for f in KNOWN_DEVELOPER_FEATURES)):
        store.remove(key)
    store.sync()

def has_developer_grant(feature: Optional[str] = None, *, settings: Any = None,
                        now: Optional[datetime] = None) -> bool:
    """Return True when an active, non-expired developer grant exists (and covers *feature*)."""
    if (grant := load_developer_grant(settings=settings)) is None:
        return False
    return grant.is_active(now=now) if feature is None else grant.has_feature(feature, now=now)

def is_developer_feature_enabled(feature: str, *, settings: Any = None,
                                 now: Optional[datetime] = None) -> bool:
    """Return True strictly when *feature* is both granted AND toggled ON locally."""
    if not (code := (feature or "").strip().lower()):
        return False
    store = _settings_store(settings)
    return has_developer_grant(code, settings=store, now=now) and _read_bool(store, _feature_settings_key(code))

def set_developer_feature_enabled(feature: str, enabled: bool, *, settings: Any = None,
                                  now: Optional[datetime] = None) -> bool:
    """Persist a developer feature toggle; refuses to enable without an active grant."""
    if not (code := (feature or "").strip().lower()):
        return False
    store = _settings_store(settings)
    target = bool(enabled) and has_developer_grant(code, settings=store, now=now)
    store.setValue(_feature_settings_key(code), target)
    store.sync()
    return target

def is_community_enabled(*, settings: Any = None, now: Optional[datetime] = None) -> bool:
    """True strictly when Developer Options has unlocked and enabled Community."""
    return is_developer_feature_enabled(FEATURE_COMMUNITY, settings=settings, now=now)

def revalidate_saved_developer_grant(
    *, base_url: Optional[str] = None, transport: Optional[Callable[..., HttpResponse]] = None,
    timeout: float = DEFAULT_TIMEOUT_SEC, bearer_token: Optional[str] = None,
    settings: Any = None, now: Optional[datetime] = None,
) -> Optional[DeveloperKeyVerificationResult]:
    """Revalidate any locally saved developer grant against the server."""
    store = _settings_store(settings)
    if (grant := load_developer_grant(settings=store)) is None:
        return None
    if grant.is_expired(now=now):
        clear_developer_grant(settings=store)
        return _fail("expired", "key_expired", ok=True, revoked=True)
    if not (saved_key := load_developer_key_secret(settings=store)):
        return None
    result = verify_developer_key_remote(saved_key, base_url=base_url, transport=transport,
                                         timeout=timeout, bearer_token=bearer_token)
    if result.valid and result.grant is not None:
        save_developer_grant(result.grant, key=saved_key, settings=store)
    elif result.revoked:
        clear_developer_grant(settings=store)
    return result
