"""OpenFocus Gallery & Light Community network client (/api/v1/).

All network operations are synchronous and MUST be invoked from worker threads,
never from the Qt UI thread. No network access occurs at construction.
"""
from __future__ import annotations

import copy
import ctypes
from http.client import HTTPException
import inspect
import json
import math
import os
import re
import secrets
import socket
import subprocess
import sys
import threading
import time
from typing import Any, Callable, Mapping, Optional, Sequence, Union
import urllib.error
import urllib.parse
import urllib.request
import uuid

from locales.gallery_i18n import normalize_lang_code
from utils import account_client as _account_client
from utils._http_client import (
    EDGE_REQUEST_ID_PATTERN as _EDGE_REQUEST_ID_PATTERN, ExponentialBackoff, HttpResponse,
    LOOPBACK_HOSTS as _LOOPBACK_HOSTS, build_opener_for_url, openfocus_headers,
    parse_cache_control_ttl as _parse_cc_ttl, parse_edge_request_id as _parse_edge_request_id,
    parse_retry_after_int as _parse_retry_after, read_bounded, validate_origin_url,
)
from utils.logging_setup import get_logger, log_action
from utils.tls import classify_network_error, https_handlers

_logger = get_logger(__name__)

BASE_URL: str = _account_client.BASE_URL
API_PREFIX: str = "/api/v1"
DEFAULT_TIMEOUT_SEC: float = 5.0
MAX_RESPONSE_BYTES: int = 2 * 1024 * 1024
MAX_ERROR_RESPONSE_BYTES: int = 32 * 1024
MAX_THUMB_BYTES: int = 256 * 1024
DEFAULT_BACKOFF_INITIAL_SEC: float = 1.0
DEFAULT_BACKOFF_MAX_SEC: float = 300.0
DEFAULT_BACKOFF_MULTIPLIER: float = 2.0
DEFAULT_CONFIG_TTL_SEC: float = 300.0
MAX_CONFIG_TTL_SEC: float = 86400.0

ROUTES: dict[str, str] = {
    "config": f"{API_PREFIX}/config", "me": f"{API_PREFIX}/account/me", "profile": f"{API_PREFIX}/account/profile",
    "honor_card_ack": f"{API_PREFIX}/account/honor-cards/{{card_id}}/ack",
    "redeem": f"{API_PREFIX}/credits/redeem", "checkout": f"{API_PREFIX}/credits/checkout",
    "my_likes": f"{API_PREFIX}/account/likes", "my_comments": f"{API_PREFIX}/account/comments",
    "notifications": f"{API_PREFIX}/account/notifications",
    "notifications_read": f"{API_PREFIX}/account/notifications/read",
    "following": f"{API_PREFIX}/account/following", "followers": f"{API_PREFIX}/account/followers",
    "feed": f"{API_PREFIX}/gallery/feed", "leaderboard": f"{API_PREFIX}/gallery/leaderboard",
    "work_detail": f"{API_PREFIX}/gallery/works/{{work_id}}",
    "user_works": f"{API_PREFIX}/gallery/users/{{user_id}}/works",
    "user_following": f"{API_PREFIX}/gallery/users/{{user_id}}/following",
    "user_followers": f"{API_PREFIX}/gallery/users/{{user_id}}/followers",
    "my_works": f"{API_PREFIX}/gallery/my/works", "upload_inspect": f"{API_PREFIX}/gallery/uploads/inspect",
    "upload_confirm": f"{API_PREFIX}/gallery/uploads/{{upload_id}}/confirm",
    "work_like": f"{API_PREFIX}/gallery/works/{{work_id}}/like",
    "work_boost": f"{API_PREFIX}/works/{{work_id}}/boost",
    "work_download": f"{API_PREFIX}/gallery/works/{{work_id}}/download",
    "work_report": f"{API_PREFIX}/gallery/works/{{work_id}}/report",
    "work_comments": f"{API_PREFIX}/gallery/works/{{work_id}}/comments",
    "comment_detail": f"{API_PREFIX}/gallery/comments/{{comment_id}}",
    "comment_vote": f"{API_PREFIX}/gallery/comments/{{comment_id}}/vote",
    "comment_report": f"{API_PREFIX}/gallery/comments/{{comment_id}}/report",
    "user_follow": f"{API_PREFIX}/users/{{user_id}}/follow",
}
FIELDS: dict[str, str] = {
    "checkout_pack": "pack_id", "redeem_code": "code",
    "upload_thumb_part": "thumb", "upload_meta_part": "meta", "idempotency_header": "Idempotency-Key",
}
CHECKOUT_TIERS: tuple[str, ...] = ("pack_500", "pack_1200", "pack_5000")
LEADERBOARD_PERIODS: tuple[str, ...] = ("7d", "1m", "6m", "1y", "3y", "5y")
COMMENT_VOTES: tuple[str, ...] = ("up", "down", "none")
INTEREST_KEYS: tuple[str, ...] = (
    "insects", "arachnids", "botanical", "fungi", "minerals", "microscopy",
    "watches_jewelry", "electronics", "wildlife", "water_ice", "product_still_life", "abstract_texture",
)
AI_TAG_KEYS: tuple[str, ...] = (*INTEREST_KEYS, "other")
REPORT_REASONS: tuple[str, ...] = (
    "nsfw_explicit", "spam_advertising", "harassment_hate",
    "copyright_plagiarism", "off_topic_low_quality", "privacy_violation", "other",
)
NOTIFICATION_TYPES: tuple[str, ...] = (
    "work_liked", "work_commented", "comment_replied", "comment_upvoted", "work_downloaded",
    "user_followed", "work_featured", "leaderboard_ranked", "honor_card_awarded",
    "points_granted", "points_recharged", "work_removed", "comment_removed", "system_announcement",
)
BADGE_KEYS: tuple[str, ...] = (
    "pioneer_creator", "top_7d", "top_1m", "top_6m", "top_1y", "top_3y", "top_5y", "featured_work", "pro_supporter",
)
CONTENT_REJECTED_REASONS: tuple[str, ...] = (
    "nsfw_explicit", "violence_gore", "hate_symbol", "spam_watermark", "policy_violation",
)
CANONICAL_ERROR_CODES: frozenset[str] = frozenset({
    "unauthorized", "account_disabled", "gallery_disabled", "gallery_terms_required",
    "privacy_restricted", "forbidden", "not_found", "invalid_request", "invalid_nickname",
    "nickname_taken", "invalid_media", "file_too_large", "danmaku_too_long", "comment_too_long",
    "danmaku_reply_not_allowed", "cannot_follow_self", "download_disabled", "content_rejected",
    "already_reported", "report_limit_reached", "danmaku_cooldown", "rate_limited",
    "insufficient_points", "upload_not_found", "upload_expired", "upload_incomplete",
    "batch_limit_exceeded", "invalid_redeem_code", "redeem_code_used", "redeem_code_expired",
    "invalid_pack", "payments_unavailable", "moderation_unavailable", "provider_error", "internal_error",
})
LOCAL_ERROR_CODES: frozenset[str] = frozenset({
    "network_error", "timeout", "invalid_response", "http_error", "backoff_active",
    "not_signed_in", "upload_put_failed", "boost_unavailable", "cancelled",
})
_TRANSIENT_ERROR_CODES: frozenset[str] = frozenset({
    "network_error", "timeout", "rate_limited", "moderation_unavailable", "provider_error", "internal_error",
})
_TRANSIENT_HTTP_STATUSES: frozenset[int] = frozenset({408, 429, 500, 502, 503, 504})
_STATUS_FALLBACK_CODES: dict[int, str] = {401: "unauthorized", 403: "forbidden", 404: "not_found", 429: "rate_limited"}
_REPORT_REASON_SLUG_RE = re.compile(r"^[a-z0-9][a-z0-9_.-]{0,63}$")
_FORBIDDEN_PRESIGNED_HEADERS = frozenset({"authorization", "cookie"})


def _merge_presigned_headers(base: Mapping[str, str], extra: Mapping[str, Any], *,
                             protected_lower: frozenset[str] = frozenset()) -> dict[str, str]:
    merged, key_by_lower = dict(base), {k.lower(): k for k in base}
    for key, val in extra.items():
        if not isinstance(key, str) or not isinstance(val, str):
            continue
        low = key.lower()
        if (low in _FORBIDDEN_PRESIGNED_HEADERS or low.startswith("x-openfocus-")
                or low in protected_lower or any(ch in key or ch in val for ch in ("\r", "\n"))):
            continue
        if (existing := key_by_lower.get(low)) is not None:
            merged[existing] = val
        else:
            merged[key], key_by_lower[low] = val, low
    return merged


class GalleryClientError(Exception):
    """Structured silent-degradation error with a canonical English key."""

    def __init__(self, code: str, message: str = "", *, status: Optional[int] = None,
                 details: Optional[dict[str, Any]] = None, retry_after: Optional[int] = None,
                 edge_request_id: Optional[str] = None, stage: Optional[str] = None,
                 points_deducted: bool = False) -> None:
        self.code = code if (code in CANONICAL_ERROR_CODES or code in LOCAL_ERROR_CODES) else "http_error"
        self.message = message if isinstance(message, str) else ""
        self.status, self.retry_after = status, retry_after
        self.details = copy.deepcopy(details) if isinstance(details, dict) else {}
        self.edge_request_id = (edge_request_id if isinstance(edge_request_id, str)
                                and _EDGE_REQUEST_ID_PATTERN.fullmatch(edge_request_id) else None)
        self.stage, self.points_deducted = stage, bool(points_deducted)
        super().__init__(self.code)

    @property
    def is_transient(self) -> bool:
        return self.code in _TRANSIENT_ERROR_CODES or (self.status is not None and self.status in _TRANSIENT_HTTP_STATUSES)


UNMETERED_CACHE_TTL_SEC: float = 60.0
_unmetered_network_override: Optional[Callable[[], bool]] = None
_network_override_lock, _network_cache_lock, _win_connectivity_lock = threading.Lock(), threading.Lock(), threading.Lock()
_network_cache_value: Optional[bool] = None
_network_cache_expires_at: float = 0.0
_win_connectivity_init = False
_win_connectivity_fn: Any = None
_win_connectivity_hint_cls: Any = None


def set_unmetered_network_checker(checker: Optional[Callable[[], bool]]) -> None:
    """Inject or clear a custom unmetered-network checker (intended for tests)."""
    global _unmetered_network_override
    with _network_override_lock:
        _unmetered_network_override = checker
    clear_unmetered_network_cache()


def clear_unmetered_network_cache() -> None:
    """Clear the cached unmetered-network verdict."""
    global _network_cache_value, _network_cache_expires_at
    with _network_cache_lock:
        _network_cache_value, _network_cache_expires_at = None, 0.0


def _get_windows_connectivity_hint():
    global _win_connectivity_init, _win_connectivity_fn, _win_connectivity_hint_cls
    if _win_connectivity_init:
        return _win_connectivity_fn, _win_connectivity_hint_cls
    with _win_connectivity_lock:
        if _win_connectivity_init:
            return _win_connectivity_fn, _win_connectivity_hint_cls
        try:
            if (func := getattr(ctypes.WinDLL("iphlpapi"), "GetNetworkConnectivityHint", None)) is not None:
                class _ConnectivityHint(ctypes.Structure):
                    _fields_ = [("ConnectivityLevel", ctypes.c_int), ("ConnectivityCost", ctypes.c_int),
                                ("ApproachingDataLimit", ctypes.c_ubyte), ("OverDataLimit", ctypes.c_ubyte),
                                ("Roaming", ctypes.c_ubyte)]
                func.argtypes, func.restype = [ctypes.POINTER(_ConnectivityHint)], ctypes.c_uint32
                _win_connectivity_fn, _win_connectivity_hint_cls = func, _ConnectivityHint
        except Exception:
            _win_connectivity_fn = _win_connectivity_hint_cls = None
        _win_connectivity_init = True
        return _win_connectivity_fn, _win_connectivity_hint_cls


def _is_unmetered_windows() -> Optional[bool]:
    try:
        func, hint_cls = _get_windows_connectivity_hint()
        if func is None or hint_cls is None or func(ctypes.byref(hint := hint_cls())) != 0:
            return None
        if hint.OverDataLimit or hint.ApproachingDataLimit or hint.Roaming or hint.ConnectivityCost in (2, 3):
            return False
        return True if hint.ConnectivityCost == 1 else None
    except Exception:
        _logger.debug("Windows connectivity probe failed", exc_info=True)
        return None


def _is_unmetered_macos() -> Optional[bool]:
    try:
        res = subprocess.run(["/sbin/route", "-n", "get", "default"], capture_output=True, text=True, timeout=1.0, check=False)
        if res.returncode == 0:
            for line in res.stdout.splitlines():
                if (s := line.strip()).startswith("interface:") and (iface := s.split(":", 1)[1].strip().lower()):
                    return not iface.startswith(("pdp_ip", "ipsec", "utun", "ppp"))
    except Exception:
        _logger.debug("macOS default-route probe failed", exc_info=True)
    return None


def _is_unmetered_linux() -> Optional[bool]:
    try:
        if os.path.isfile("/proc/net/route"):
            with open("/proc/net/route", "r", encoding="ascii", errors="ignore") as stream:
                next(stream, None)
                for line in stream:
                    if len(parts := line.split()) >= 2 and parts[1] == "00000000":
                        if parts[0].strip().lower().startswith(("wwan", "rmnet", "ccmni", "ppp", "usb", "cdc_")):
                            return False
                        break
    except Exception:
        _logger.debug("Linux route table probe failed", exc_info=True)
    try:
        res = subprocess.run(["nmcli", "-t", "-f", "METERED", "general"], capture_output=True, text=True, timeout=1.0, check=False)
        if res.returncode == 0:
            if "yes" in (val := res.stdout.strip().lower()):
                return False
            if "no" in val:
                return True
    except Exception:
        _logger.debug("nmcli metered probe failed", exc_info=True)
    return None


def is_unmetered_network() -> bool:
    """Return True if the active network appears unmetered (WiFi/Ethernet)."""
    global _network_cache_value, _network_cache_expires_at
    with _network_override_lock:
        override = _unmetered_network_override
    if override is not None:
        try:
            return bool(override())
        except Exception:
            _logger.debug("unmetered network override failed", exc_info=True)
            return True
    now = time.monotonic()
    with _network_cache_lock:
        if _network_cache_value is not None and now < _network_cache_expires_at:
            return _network_cache_value
    probe = {"win32": _is_unmetered_windows, "darwin": _is_unmetered_macos}.get(
        sys.platform, _is_unmetered_linux if sys.platform.startswith("linux") else None)
    result = True if (verdict := probe() if probe is not None else None) is None else bool(verdict)
    with _network_cache_lock:
        _network_cache_value, _network_cache_expires_at = result, time.monotonic() + UNMETERED_CACHE_TTL_SEC
    return result


def _validate_presigned_url(url: str, *, allow_loopback_http: bool = True) -> str:
    if not isinstance(url, str) or not url.strip():
        raise GalleryClientError("invalid_response", "Missing presigned upload URL", points_deducted=False)
    parsed = urllib.parse.urlsplit(url)
    if (not parsed.netloc or parsed.username or parsed.password
            or not (parsed.scheme == "https"
                    or (allow_loopback_http and parsed.scheme == "http" and parsed.hostname in _LOOPBACK_HOSTS))):
        raise GalleryClientError("invalid_response", "Invalid presigned upload URL", points_deducted=False)
    return url


def _require_str(value: Any, code: str, message: str) -> str:
    if not isinstance(value, str) or not value.strip():
        raise GalleryClientError(code, message)
    return value.strip()


def _require_webp_bytes(data: Any, empty_msg: str, *, stage: str = "inspect", max_bytes: Optional[int] = None) -> bytes:
    if not isinstance(data, (bytes, bytearray)) or not data:
        raise GalleryClientError("invalid_media", empty_msg, stage=stage, points_deducted=False)
    raw = bytes(data)
    if max_bytes is not None and len(raw) > max_bytes:
        raise GalleryClientError("file_too_large", f"Thumbnail exceeds {max_bytes} bytes", stage=stage, points_deducted=False)
    return raw


def _encode_multipart_form_data(thumb_bytes: bytes, metadata: Mapping[str, Any]) -> tuple[bytes, str]:
    boundary = "----OpenFocusGallery" + secrets.token_hex(16)
    meta_bytes = json.dumps(dict(metadata), separators=(",", ":"), ensure_ascii=False).encode("utf-8")
    b_bound = boundary.encode("ascii")
    body = b"".join([
        b"--" + b_bound + b"\r\n"
        + f'Content-Disposition: form-data; name="{FIELDS["upload_thumb_part"]}"; filename="thumb.webp"\r\n'.encode("ascii")
        + b"Content-Type: image/webp\r\n\r\n" + thumb_bytes + b"\r\n",
        b"--" + b_bound + b"\r\n"
        + f'Content-Disposition: form-data; name="{FIELDS["upload_meta_part"]}"\r\n'.encode("ascii")
        + b"Content-Type: application/json; charset=utf-8\r\n\r\n" + meta_bytes + b"\r\n",
        b"--" + b_bound + b"--\r\n",
    ])
    return body, f"multipart/form-data; boundary={boundary}"


def _default_transport(method: str, url: str, headers: dict[str, str], body: Optional[bytes], timeout: float,
                       *, handlers_provider: Optional[Callable[[], tuple[Any, ...]]] = None) -> HttpResponse:
    request = urllib.request.Request(url, data=body, headers=headers, method=method)
    opener = build_opener_for_url(url, handlers_provider=handlers_provider or https_handlers,
                                  opener_factory=urllib.request.build_opener)
    try:
        with opener.open(request, timeout=timeout) as response:
            if (raw := read_bounded(response, MAX_RESPONSE_BYTES)) is None:
                raise GalleryClientError("invalid_response", "Response exceeded size limit")
            return HttpResponse(status=int(response.status), body=raw,
                                headers={k.lower(): v for k, v in response.headers.items()} if response.headers else {})
    except urllib.error.HTTPError as exc:
        try:
            raw_err = read_bounded(exc, MAX_ERROR_RESPONSE_BYTES) or b""
        except (OSError, HTTPException):
            raw_err = b""
        finally:
            try:
                exc.close()
            except Exception:
                _logger.debug("HTTP error response close failed", exc_info=True)
        return HttpResponse(status=int(exc.code), body=raw_err,
                            headers={k.lower(): v for k, v in exc.headers.items()} if exc.headers else {})
    except (urllib.error.URLError, TimeoutError, socket.timeout, OSError, HTTPException) as exc:
        kind = classify_network_error(exc)
        log_action("gallery_network_error", reason=kind)
        if kind == "timeout" or isinstance(getattr(exc, "reason", exc), (TimeoutError, socket.timeout)):
            raise GalleryClientError("timeout", "Request timed out") from None
        raise GalleryClientError("network_error", f"Network failure ({kind})") from None


def _extract_upload_target(payload: Mapping[str, Any], kind: str) -> tuple[str, dict[str, str]]:
    """Extract (url, safe_headers) for 'full' or 'thumb' from inspect response."""
    upload_urls, entry = payload.get("upload_urls"), None
    if isinstance(upload_urls, Mapping):
        entry = upload_urls.get("main" if kind == "full" and upload_urls.get(kind) is None else kind)
    if entry is None:
        entry = payload.get(f"{kind}_upload_url", payload.get(kind))
    url, raw_headers = "", {}
    if isinstance(entry, str):
        url = entry
    elif isinstance(entry, Mapping):
        if (mv := entry.get("method")) is not None and (not isinstance(mv, str) or mv.strip().upper() != "PUT"):
            raise GalleryClientError("invalid_response", f"Unsupported presigned upload method for {kind}",
                                     stage="inspect", points_deducted=False)
        if isinstance(entry.get("url"), str):
            url = entry["url"]
        if isinstance(entry.get("headers"), Mapping):
            raw_headers = entry["headers"]
    return url, _merge_presigned_headers({"Content-Type": "image/webp"}, raw_headers)


class GalleryClient:
    """Thread-safe OpenFocus Gallery & Community HTTP client (/api/v1/)."""

    def __init__(self, *, account_client: Optional[_account_client.AccountClient] = None,
                 token_provider: Optional[Callable[[], Optional[str]]] = None,
                 token: Optional[str] = None, base_url: str = BASE_URL, timeout: float = DEFAULT_TIMEOUT_SEC,
                 transport: Optional[Callable[[str, str, dict[str, str], Optional[bytes], float], HttpResponse]] = None,
                 backoff: Optional[ExponentialBackoff] = None, clock: Callable[[], float] = time.monotonic,
                 network_checker: Optional[Callable[[], bool]] = None, allow_loopback_http: bool = True,
                 on_session_invalidated: Optional[Callable[[], None]] = None) -> None:
        if timeout <= 0:
            raise ValueError("timeout must be positive")
        self.base_url = validate_origin_url(base_url, allow_loopback_http=allow_loopback_http,
                                            message="Gallery base URL must be a valid HTTPS origin")
        self._allow_loopback_http = bool(allow_loopback_http)
        self._account_client, self._token_provider, self._static_token = account_client, token_provider, token
        self.timeout, self._clock = float(timeout), clock
        self._tls_lock, self._config_lock = threading.Lock(), threading.Lock()
        self._cached_https_handlers: Optional[tuple[Any, ...]] = None
        self._transport = transport if transport is not None else self._run_default_transport
        self.backoff = backoff or ExponentialBackoff(clock=clock)
        self._network_checker = network_checker or is_unmetered_network
        self._on_session_invalidated = on_session_invalidated
        self._config_cache: Optional[dict[str, Any]] = None
        self._config_expires_at, self._config_etag = 0.0, None
        self._dynamic_report_reasons: frozenset[str] = frozenset()

    def _get_https_handlers(self) -> tuple[Any, ...]:
        with self._tls_lock:
            if self._cached_https_handlers is None:
                self._cached_https_handlers = tuple(https_handlers())
            return self._cached_https_handlers

    def _run_default_transport(self, method: str, url: str, headers: dict[str, str],
                               body: Optional[bytes], timeout: float) -> HttpResponse:
        return _default_transport(method, url, headers, body, timeout, handlers_provider=self._get_https_handlers)

    def is_unmetered_network(self) -> bool:
        try:
            return bool(self._network_checker())
        except Exception:
            _logger.debug("unmetered network checker failed", exc_info=True)
            return True

    def has_session(self) -> bool:
        if self._static_token:
            return True
        if self._account_client is not None and hasattr(self._account_client, "is_signed_in"):
            try:
                return bool(self._account_client.is_signed_in())
            except Exception:
                _logger.debug("account sign-in probe failed", exc_info=True)
                return False
        return self._token_provider is not None

    def bind_account_operation(self, operation):
        bind = getattr(self._account_client, "bind_operation", None)
        return bind(operation) if bind is not None else operation

    def set_session_invalidated_callback(self, callback: Optional[Callable[[], None]]) -> None:
        self._on_session_invalidated = callback

    def _notify_session_invalidated(self) -> None:
        if self._on_session_invalidated is not None:
            try:
                self._on_session_invalidated()
            except Exception:
                _logger.debug("Session invalidation callback failed", exc_info=True)

    @staticmethod
    def _map_account_error(exc: _account_client.AccountError) -> GalleryClientError:
        if exc.category in ("network", "timeout"):
            code = "network_error" if exc.category == "network" else "timeout"
        elif exc.status in _TRANSIENT_HTTP_STATUSES:
            code = "rate_limited" if exc.status == 429 else "http_error"
        else:
            code = "unauthorized"
        return GalleryClientError(code, "Could not renew the account session", status=exc.status,
                                  retry_after=exc.retry_after, edge_request_id=exc.edge_request_id)

    def _refresh_account_session(self, expected_token: Optional[str], deadline: Optional[float]) -> bool:
        refresh_fn = getattr(self._account_client, "refresh", None)
        if not callable(refresh_fn):
            return False
        try:
            return bool(refresh_fn(**_accepted_kwargs(refresh_fn, {"_expected_token": expected_token, "_deadline": deadline})))
        except _account_client.AccountError as exc:
            if exc.status in (401, 403) or not self.has_session():
                self._notify_session_invalidated()
                raise GalleryClientError("unauthorized", "Could not renew the account session", status=exc.status,
                                         retry_after=exc.retry_after, edge_request_id=exc.edge_request_id) from None
            mapped = self._map_account_error(exc)
            if mapped.is_transient:
                self.backoff.record_failure(mapped.code, retry_after=mapped.retry_after)
            raise mapped from None
        except Exception:
            _logger.debug("account session refresh failed", exc_info=True)
            return False

    def _resolve_token(self, *, required: bool, deadline: Optional[float]) -> Optional[str]:
        token = self._static_token
        try:
            if not token and self._token_provider is not None:
                token = self._token_provider()
            elif not token and self._account_client is not None:
                token = self._account_client.token(deadline=deadline)
        except _account_client.AccountError as exc:
            mapped = self._map_account_error(exc)
            if mapped.code == "unauthorized" and not required:
                return None
            raise mapped from None
        except Exception:
            if required:
                raise GalleryClientError("unauthorized", "Session token unavailable") from None
            return None
        if isinstance(token, str) and token.strip():
            return token.strip()
        if required:
            raise GalleryClientError("not_signed_in", "Sign in required")
        return None

    def _parse_error_response(self, response: HttpResponse, *, stage: Optional[str] = None,
                              points_deducted: bool = False) -> GalleryClientError:
        code, message, details = "http_error", "", {}
        if response.body:
            try:
                if isinstance(parsed := json.loads(response.body.decode("utf-8")), dict):
                    if isinstance(parsed.get("error"), str) and parsed["error"] in CANONICAL_ERROR_CODES:
                        code = parsed["error"]
                    if isinstance(parsed.get("message"), str) and len(parsed["message"]) <= 512:
                        message = parsed["message"]
                    if isinstance(parsed.get("details"), dict):
                        details = parsed["details"]
            except (ValueError, UnicodeError):
                pass
        if code == "http_error":
            code = _STATUS_FALLBACK_CODES.get(response.status, "http_error")
        return GalleryClientError(
            code, message, status=response.status, details=details,
            retry_after=_parse_retry_after(response.headers),
            edge_request_id=_parse_edge_request_id(response.headers),
            stage=stage, points_deducted=points_deducted,
        )

    def _request_json(self, method: str, path: str, *, query: Optional[Mapping[str, Any]] = None,
                      json_body: Optional[Mapping[str, Any]] = None, raw_body: Optional[bytes] = None,
                      content_type: Optional[str] = None, extra_headers: Optional[Mapping[str, str]] = None,
                      auth_required: bool = False, auth_optional: bool = False,
                      idempotency_key: Optional[str] = None, respect_backoff: bool = False,
                      timeout: Optional[float] = None, stage: Optional[str] = None,
                      points_deducted: bool = False) -> tuple[dict[str, Any], HttpResponse]:
        if respect_backoff and self.backoff.is_backed_off():
            rem = max(1, int(math.ceil(self.backoff.remaining_sec())))
            raise GalleryClientError("backoff_active", "Client is in exponential backoff window",
                                     retry_after=rem, stage=stage, points_deducted=points_deducted)
        eff_timeout = self.timeout if timeout is None else float(timeout)
        authenticated = auth_required or auth_optional
        resolves_session = authenticated and not self._static_token and (
            self._account_client is not None or self._token_provider is not None)
        deadline = time.monotonic() + eff_timeout if resolves_session else None
        url = self.base_url + path
        if query and (pairs := [(k, str(v)) for k, v in query.items() if v is not None and str(v) != ""]):
            url += "?" + urllib.parse.urlencode(pairs)
        headers = openfocus_headers(_account_client._RUN_ID, _account_client._RUN_STARTED)
        if extra_headers:
            headers.update(extra_headers)
        if idempotency_key:
            headers[FIELDS["idempotency_header"]] = idempotency_key
        payload = raw_body
        if json_body is not None:
            payload = json.dumps(dict(json_body), separators=(",", ":"), ensure_ascii=False).encode("utf-8")
            headers["Content-Type"] = "application/json"
        elif content_type:
            headers["Content-Type"] = content_type

        def _budget() -> float:
            if deadline is None:
                return eff_timeout
            if (rem_t := deadline - time.monotonic()) <= 0:
                raise GalleryClientError("timeout", "Gallery request deadline expired")
            return rem_t

        sent_token: Optional[str] = None
        try:
            if authenticated and (token := self._resolve_token(required=auth_required, deadline=deadline)):
                sent_token, headers["Authorization"] = token, f"Bearer {token}"
            response = self._transport(method, url, headers, payload, _budget())
            if (response.status == 401 and sent_token is not None
                    and resolves_session and self._account_client is not None):
                if self._refresh_account_session(sent_token, deadline):
                    new_token = self._resolve_token(required=auth_required, deadline=deadline)
                    if new_token and new_token != sent_token:
                        headers["Authorization"] = f"Bearer {new_token}"
                        response = self._transport(method, url, headers, payload, _budget())
                if response.status == 401 and not self.has_session():
                    self._notify_session_invalidated()
        except GalleryClientError as exc:
            if exc.is_transient:
                self.backoff.record_failure(exc.code, retry_after=exc.retry_after)
            raise GalleryClientError(exc.code, exc.message, status=exc.status, details=exc.details,
                                     retry_after=exc.retry_after, edge_request_id=exc.edge_request_id,
                                     stage=stage or exc.stage, points_deducted=points_deducted) from None

        if response.status == 304:
            self.backoff.record_success()
            return {}, response
        if not (200 <= response.status < 300):
            err = self._parse_error_response(response, stage=stage, points_deducted=points_deducted)
            if err.is_transient:
                self.backoff.record_failure(err.code, retry_after=err.retry_after)
            log_action("gallery_request_failed", method=method, endpoint=path, code=err.code, status=err.status)
            raise err
        self.backoff.record_success()
        if not response.body:
            return {}, response
        try:
            decoded = json.loads(response.body.decode("utf-8"))
        except (ValueError, UnicodeError):
            raise GalleryClientError("invalid_response", "Invalid JSON response",
                                     status=response.status, stage=stage, points_deducted=points_deducted) from None
        if not isinstance(decoded, dict):
            raise GalleryClientError("invalid_response", "Expected JSON object response",
                                     status=response.status, stage=stage, points_deducted=points_deducted)
        return decoded, response

    def _call(self, method: str, route_key: str, *, path_params: Optional[Mapping[str, str]] = None,
              query: Optional[Mapping[str, Any]] = None, json_body: Optional[Mapping[str, Any]] = None,
              auth_required: bool = False, auth_optional: bool = False, bypass_backoff: bool = False,
              idempotency_key: Optional[str] = None, stage: Optional[str] = None) -> dict[str, Any]:
        path = ROUTES[route_key]
        if path_params:
            path = path.format(**{k: _require_str(v, "invalid_request", f"Invalid {k}") and urllib.parse.quote(v.strip(), safe="")
                                  for k, v in path_params.items()})
        return self._request_json(
            method, path, query=query, json_body=json_body, auth_required=auth_required,
            auth_optional=auth_optional, idempotency_key=idempotency_key,
            respect_backoff=not bypass_backoff, stage=stage,
        )[0]

    def _paged(self, route_key: str, *, user_id: Optional[str] = None, cursor: Optional[str] = None,
               limit: Optional[int] = None, auth_required: bool = True,
               bypass_backoff: bool = False) -> dict[str, Any]:
        return self._call(
            "GET", route_key, path_params={"user_id": user_id} if user_id is not None else None,
            query={"cursor": cursor, "limit": limit}, auth_required=auth_required,
            auth_optional=not auth_required, bypass_backoff=bypass_backoff,
        )

    def clear_config_cache(self) -> None:
        with self._config_lock:
            self._config_cache, self._config_expires_at, self._config_etag = None, 0.0, None

    def get_config(self, *, force_refresh: bool = False, bypass_backoff: bool = False) -> dict[str, Any]:
        """GET /api/v1/config with Cache-Control / local TTL caching."""
        now = self._clock()
        with self._config_lock:
            if not force_refresh and self._config_cache is not None and now < self._config_expires_at:
                return copy.deepcopy(self._config_cache)
            etag = None if force_refresh else self._config_etag
        data, response = self._request_json(
            "GET", ROUTES["config"], extra_headers={"If-None-Match": etag} if etag else None,
            respect_backoff=not bypass_backoff,
        )
        ttl = _parse_cc_ttl(response.headers, DEFAULT_CONFIG_TTL_SEC, MAX_CONFIG_TTL_SEC)
        new_etag, now_after, refetch = response.headers.get("etag"), self._clock(), False
        with self._config_lock:
            if response.status == 304:
                if not etag or self._config_etag != etag:
                    if self._config_cache is not None and now_after < self._config_expires_at:
                        return copy.deepcopy(self._config_cache)
                elif self._config_cache is not None:
                    self._config_expires_at = now_after + ttl
                    if new_etag:
                        self._config_etag = new_etag
                    return copy.deepcopy(self._config_cache)
                refetch = True
        if refetch:
            data, response = self._request_json("GET", ROUTES["config"], respect_backoff=not bypass_backoff)
            if response.status == 304:
                raise GalleryClientError("invalid_response", "Unexpected 304 without cached config", status=304)
            ttl = _parse_cc_ttl(response.headers, DEFAULT_CONFIG_TTL_SEC, MAX_CONFIG_TTL_SEC)
            new_etag, now_after = response.headers.get("etag"), self._clock()
        with self._config_lock:
            self._config_cache, self._config_expires_at, self._config_etag = (
                (copy.deepcopy(data), now_after + ttl, new_etag) if ttl > 0 else (None, 0.0, None))
        self._sync_report_reasons_from_config(data)
        return data

    @staticmethod
    def _extract_valid_report_reasons(raw: Any) -> frozenset[str]:
        if not isinstance(raw, (list, tuple, set, frozenset)):
            return frozenset()
        parsed: set[str] = set()
        for item in raw:
            if isinstance(item, Mapping):
                if item.get("enabled") is False:
                    continue
                key = item.get("key") or item.get("id")
            else:
                key = item if isinstance(item, str) else getattr(item, "key", None)
            if isinstance(key, str) and (cleaned := key.strip()) and _REPORT_REASON_SLUG_RE.fullmatch(cleaned):
                parsed.add(cleaned)
        return frozenset(parsed)

    def set_allowed_report_reasons(self, reasons: Sequence[Any]) -> None:
        parsed = self._extract_valid_report_reasons(reasons)
        with self._config_lock:
            self._dynamic_report_reasons = parsed

    def _sync_report_reasons_from_config(self, config_data: Any) -> None:
        if not isinstance(config_data, Mapping) or (
                "report_reasons" not in config_data and "report_reason_catalog" not in config_data):
            return
        parsed = (self._extract_valid_report_reasons(config_data.get("report_reasons"))
                  | self._extract_valid_report_reasons(config_data.get("report_reason_catalog")))
        with self._config_lock:
            self._dynamic_report_reasons = parsed

    def _validate_report_reason(self, reason: Any) -> str:
        if not isinstance(reason, str):
            raise GalleryClientError("invalid_request", f"Unknown report reason: {reason}")
        cleaned = _require_str(reason, "invalid_request", "Report reason is empty")
        with self._config_lock:
            allowed = self._dynamic_report_reasons
        if (cleaned in allowed and _REPORT_REASON_SLUG_RE.fullmatch(cleaned)) or (not allowed and cleaned in REPORT_REASONS):
            return cleaned
        raise GalleryClientError("invalid_request", f"Unknown report reason: {reason}")

    def get_me(self, *, bypass_backoff: bool = False) -> dict[str, Any]:
        return self._call("GET", "me", auth_required=True, bypass_backoff=bypass_backoff)

    def update_profile(self, *, nickname: Optional[str] = None, interests: Optional[Sequence[str]] = None,
                       privacy: Optional[Mapping[str, bool]] = None,
                       accept_gallery_terms_version: Optional[str] = None) -> dict[str, Any]:
        body: dict[str, Any] = {}
        if nickname is not None:
            body["nickname"] = str(nickname)
        if interests is not None:
            body["interests"] = [str(item) for item in interests]
        if privacy is not None:
            body["privacy"] = {str(k): bool(v) for k, v in privacy.items()}
        if accept_gallery_terms_version is not None:
            body["accept_gallery_terms_version"] = str(accept_gallery_terms_version)
        if not body:
            raise GalleryClientError("invalid_request", "No profile fields provided")
        return self._call("PATCH", "profile", json_body=body, auth_required=True)

    def ack_honor_card(self, card_id: str) -> dict[str, Any]:
        return self._call("POST", "honor_card_ack", path_params={"card_id": card_id}, auth_required=True)

    def redeem_code(self, code: str, *, idempotency_key: Optional[str] = None) -> dict[str, Any]:
        cleaned = _require_str(code, "invalid_redeem_code", "Redeem code is empty")
        return self._call("POST", "redeem", json_body={FIELDS["redeem_code"]: cleaned},
                          auth_required=True, idempotency_key=idempotency_key or str(uuid.uuid4()))

    def create_checkout(self, tier: str, *, idempotency_key: Optional[str] = None) -> dict[str, Any]:
        if tier not in CHECKOUT_TIERS:
            raise GalleryClientError("invalid_pack", f"Unknown credit pack: {tier}")
        return self._call("POST", "checkout", json_body={FIELDS["checkout_pack"]: tier},
                          auth_required=True, idempotency_key=idempotency_key or str(uuid.uuid4()))

    def get_my_likes(self, *, cursor: Optional[str] = None, limit: Optional[int] = None) -> dict[str, Any]:
        return self._paged("my_likes", cursor=cursor, limit=limit)

    def get_my_comments(self, *, cursor: Optional[str] = None, limit: Optional[int] = None) -> dict[str, Any]:
        return self._paged("my_comments", cursor=cursor, limit=limit)

    def get_notifications(self, *, cursor: Optional[str] = None, limit: Optional[int] = None,
                          bypass_backoff: bool = False) -> dict[str, Any]:
        return self._paged("notifications", cursor=cursor, limit=limit, bypass_backoff=bypass_backoff)

    def mark_notifications_read(self, *, ids: Optional[Sequence[str]] = None, all: bool = False) -> dict[str, Any]:
        if all:
            body: dict[str, Any] = {"all": True}
        elif ids is not None:
            if not (id_list := [str(item) for item in ids if str(item).strip()]):
                raise GalleryClientError("invalid_request", "Notification ids list is empty")
            body = {"ids": id_list}
        else:
            raise GalleryClientError("invalid_request", "Specify ids or all=True")
        return self._call("POST", "notifications_read", json_body=body, auth_required=True)

    def get_following(self, *, cursor: Optional[str] = None, limit: Optional[int] = None) -> dict[str, Any]:
        return self._paged("following", cursor=cursor, limit=limit)

    def get_followers(self, *, cursor: Optional[str] = None, limit: Optional[int] = None) -> dict[str, Any]:
        return self._paged("followers", cursor=cursor, limit=limit)

    def get_feed(self, *, cursor: Optional[str] = None, limit: Optional[int] = None, tag: Optional[str] = None,
                 sort: Optional[str] = None, source: Optional[str] = None, q: Optional[str] = None,
                 bypass_backoff: bool = False) -> dict[str, Any]:
        query: dict[str, Any] = {"cursor": cursor, "limit": limit, "tag": tag, "sort": sort, "source": source}
        if isinstance(q, str) and q.strip():
            query["q"] = q.strip()
        return self._call("GET", "feed", query=query, auth_optional=True, bypass_backoff=bypass_backoff)

    def get_leaderboard(self, *, period: str = "7d", cursor: Optional[str] = None, limit: Optional[int] = None,
                        bypass_backoff: bool = False) -> dict[str, Any]:
        if period not in LEADERBOARD_PERIODS:
            raise GalleryClientError("invalid_request", f"Invalid leaderboard period: {period}")
        return self._call("GET", "leaderboard", query={"period": period, "cursor": cursor, "limit": limit},
                          auth_optional=True, bypass_backoff=bypass_backoff)

    def get_work(self, work_id: str, *, bypass_backoff: bool = False) -> dict[str, Any]:
        return self._call("GET", "work_detail", path_params={"work_id": work_id},
                          auth_optional=True, bypass_backoff=bypass_backoff)

    def get_user_works(self, user_id: str, *, cursor: Optional[str] = None, limit: Optional[int] = None) -> dict[str, Any]:
        return self._paged("user_works", user_id=user_id, cursor=cursor, limit=limit, auth_required=False)

    def get_user_following(self, user_id: str, *, cursor: Optional[str] = None, limit: Optional[int] = None) -> dict[str, Any]:
        return self._paged("user_following", user_id=user_id, cursor=cursor, limit=limit, auth_required=False)

    def get_user_followers(self, user_id: str, *, cursor: Optional[str] = None, limit: Optional[int] = None) -> dict[str, Any]:
        return self._paged("user_followers", user_id=user_id, cursor=cursor, limit=limit, auth_required=False)

    def get_my_works(self, *, cursor: Optional[str] = None, limit: Optional[int] = None) -> dict[str, Any]:
        return self._paged("my_works", cursor=cursor, limit=limit)

    def update_work(self, work_id: str, allow_download: bool) -> dict[str, Any]:
        return self._call("PATCH", "work_detail", path_params={"work_id": work_id},
                          json_body={"allow_download": bool(allow_download)}, auth_required=True)

    def delete_work(self, work_id: str) -> dict[str, Any]:
        return self._call("DELETE", "work_detail", path_params={"work_id": work_id}, auth_required=True)

    def inspect_upload(self, thumb_webp: bytes, metadata: Mapping[str, Any]) -> dict[str, Any]:
        thumb_bytes = _require_webp_bytes(thumb_webp, "Thumbnail WebP bytes are required", max_bytes=MAX_THUMB_BYTES)
        body, content_type = _encode_multipart_form_data(thumb_bytes, metadata)
        return self._request_json("POST", ROUTES["upload_inspect"], raw_body=body, content_type=content_type,
                                  auth_required=True, stage="inspect", points_deducted=False)[0]

    def put_presigned_webp(self, url: str, webp_bytes: bytes, *, headers: Optional[Mapping[str, str]] = None,
                           stage: str = "uploading", timeout: Optional[float] = None) -> None:
        safe_url = _validate_presigned_url(url, allow_loopback_http=self._allow_loopback_http)
        payload = _require_webp_bytes(webp_bytes, "WebP payload is empty", stage=stage)
        put_headers = _merge_presigned_headers(
            {"Content-Type": "image/webp", "Content-Length": str(len(payload))},
            headers or {}, protected_lower=frozenset({"content-length"}),
        )
        try:
            response = self._transport("PUT", safe_url, put_headers, payload, self.timeout if timeout is None else float(timeout))
        except GalleryClientError as exc:
            raise GalleryClientError(exc.code if exc.code == "timeout" else "upload_put_failed",
                                     exc.message, status=exc.status, stage=stage, points_deducted=False) from None
        if not (200 <= response.status < 300):
            raise GalleryClientError("upload_put_failed", f"Presigned upload PUT failed with status {response.status}",
                                     status=response.status, stage=stage, points_deducted=False)

    def confirm_upload(self, upload_id: str, *, idempotency_key: Optional[str] = None) -> dict[str, Any]:
        data = self._call("POST", "upload_confirm", path_params={"upload_id": upload_id},
                          auth_required=True, idempotency_key=idempotency_key or str(uuid.uuid4()), stage="confirm")
        work = data.get("work", data)
        work_id = (work.get("id") or work.get("work_id")) if isinstance(work, dict) else None
        if not isinstance(work_id, str) or not work_id.strip():
            raise GalleryClientError("invalid_response", "Missing published work ID in confirm response", stage="confirm")
        return data

    def upload_work_atomic(self, thumb_webp: bytes, main_webp: bytes, metadata: Mapping[str, Any], *,
                           on_stage: Optional[Callable[[str], None]] = None,
                           idempotency_key: Optional[str] = None) -> dict[str, Any]:
        main_bytes = _require_webp_bytes(main_webp, "Main WebP bytes are required")
        thumb_bytes = _require_webp_bytes(thumb_webp, "Thumbnail WebP bytes are required")
        meta = {**metadata}
        meta.setdefault("thumb_bytes", len(thumb_bytes))
        meta.setdefault("full_bytes", len(main_bytes))
        if on_stage is not None:
            on_stage("inspecting")
        inspect_res = self.inspect_upload(thumb_bytes, meta)
        upload_id = inspect_res.get("upload_id")
        if not isinstance(upload_id, str) or not upload_id.strip():
            raise GalleryClientError("invalid_response", "Missing upload_id in inspect response",
                                     stage="inspect", points_deducted=False)
        full_url, full_headers = _extract_upload_target(inspect_res, "full")
        thumb_url, thumb_headers = _extract_upload_target(inspect_res, "thumb")
        if not full_url or not thumb_url:
            raise GalleryClientError("invalid_response", "Missing presigned upload URLs in inspect response",
                                     stage="inspect", points_deducted=False)
        if on_stage is not None:
            on_stage("uploading")
        self.put_presigned_webp(full_url, main_bytes, headers=full_headers, stage="uploading")
        self.put_presigned_webp(thumb_url, thumb_bytes, headers=thumb_headers, stage="uploading")
        if on_stage is not None:
            on_stage("confirming")
        confirmed = self.confirm_upload(upload_id, idempotency_key=idempotency_key)
        work = confirmed.get("work", confirmed)
        if "ai_tags" not in work and isinstance(inspect_res.get("ai_tags"), list):
            work["ai_tags"] = list(inspect_res["ai_tags"])
        if on_stage is not None:
            on_stage("done")
        return confirmed

    def like_work(self, work_id: str) -> dict[str, Any]:
        return self._call("POST", "work_like", path_params={"work_id": work_id}, auth_required=True)

    def boost_work(self, work_id: str, *, package_id: Optional[str] = None, impressions: Optional[int] = None,
                   points: Optional[int] = None, idempotency_key: Optional[str] = None) -> dict[str, Any]:
        body: dict[str, Any] = {}
        if isinstance(package_id, str) and package_id.strip():
            body["package_id"] = package_id.strip()
        for key, val, min_val, msg in (
            ("impressions", impressions, 1, "Boost impressions must be positive"),
            ("points", points, 0, "Boost points must be non-negative"),
        ):
            if val is not None:
                if isinstance(val, bool) or int(val) < min_val:
                    raise GalleryClientError("invalid_request", msg)
                body[key] = int(val)
        if not body:
            raise GalleryClientError("invalid_request", "Boost package_id or impressions is required")
        try:
            return self._call("POST", "work_boost", path_params={"work_id": work_id}, json_body=body,
                              auth_required=True, idempotency_key=idempotency_key or str(uuid.uuid4()), stage="boost")
        except GalleryClientError as exc:
            if exc.status in (404, 405, 501) and exc.code in ("not_found", "http_error"):
                raise GalleryClientError(
                    "boost_unavailable", "Fusion-showcase boost endpoint is not yet enabled on the server",
                    status=exc.status, edge_request_id=exc.edge_request_id, stage="boost", points_deducted=False,
                ) from None
            raise

    def unlike_work(self, work_id: str) -> dict[str, Any]:
        return self._call("DELETE", "work_like", path_params={"work_id": work_id}, auth_required=True)

    def record_download(self, work_id: str) -> dict[str, Any]:
        return self._call("POST", "work_download", path_params={"work_id": work_id}, auth_optional=True)

    def _submit_report(self, route_key: str, id_key: str, item_id: str, reason: str, detail: Optional[str]) -> dict[str, Any]:
        body: dict[str, Any] = {"reason": self._validate_report_reason(reason)}
        if detail is not None and str(detail).strip():
            body["detail"] = str(detail).strip()
        return self._call("POST", route_key, path_params={id_key: item_id}, json_body=body, auth_required=True)

    def report_work(self, work_id: str, reason: str, *, detail: Optional[str] = None) -> dict[str, Any]:
        return self._submit_report("work_report", "work_id", work_id, reason, detail)

    def get_comments(self, work_id: str, *, cursor: Optional[str] = None, limit: Optional[int] = None,
                     lang: Optional[str] = None, danmaku: Optional[bool] = None) -> dict[str, Any]:
        query: dict[str, Any] = {"cursor": cursor, "limit": limit}
        if norm_lang := normalize_lang_code(lang):
            query["lang"] = norm_lang
        if danmaku is not None:
            query["danmaku"] = "1" if danmaku else "0"
        return self._call("GET", "work_comments", path_params={"work_id": work_id}, query=query, auth_optional=True)

    def post_comment(self, work_id: str, content: str, parent_id: Optional[str] = None, *,
                     is_danmaku: Optional[bool] = None, client_lang: Optional[str] = None) -> dict[str, Any]:
        cleaned = _require_str(content, "invalid_request", "Comment content is empty")
        if parent_id is not None and str(parent_id).strip():
            if is_danmaku is True:
                raise GalleryClientError("danmaku_reply_not_allowed", "Replies cannot be posted as floating danmaku")
            body: dict[str, Any] = {"content": cleaned, "is_danmaku": False, "parent_id": str(parent_id).strip()}
        else:
            body = {"content": cleaned, "is_danmaku": True if is_danmaku is None else bool(is_danmaku)}
        if norm_lang := normalize_lang_code(client_lang):
            body["client_lang"] = norm_lang
        return self._call("POST", "work_comments", path_params={"work_id": work_id}, json_body=body, auth_required=True)

    def delete_comment(self, comment_id: str) -> dict[str, Any]:
        return self._call("DELETE", "comment_detail", path_params={"comment_id": comment_id}, auth_required=True)

    def vote_comment(self, comment_id: str, vote: Union[str, int]) -> dict[str, Any]:
        normalized: Optional[str] = None
        if isinstance(vote, int) and not isinstance(vote, bool):
            normalized = {1: "up", -1: "down", 0: "none"}.get(vote)
        elif isinstance(vote, str):
            normalized = vote.strip().lower()
        if normalized not in COMMENT_VOTES:
            raise GalleryClientError("invalid_request", f"Invalid comment vote: {vote}")
        return self._call("POST", "comment_vote", path_params={"comment_id": comment_id},
                          json_body={"vote": normalized}, auth_required=True)

    def report_comment(self, comment_id: str, reason: str, *, detail: Optional[str] = None) -> dict[str, Any]:
        return self._submit_report("comment_report", "comment_id", comment_id, reason, detail)

    def follow_user(self, user_id: str) -> dict[str, Any]:
        return self._call("POST", "user_follow", path_params={"user_id": user_id}, auth_required=True)

    def unfollow_user(self, user_id: str) -> dict[str, Any]:
        return self._call("DELETE", "user_follow", path_params={"user_id": user_id}, auth_required=True)


def _accepted_kwargs(fn: Any, candidates: Mapping[str, Any]) -> dict[str, Any]:
    if not (non_empty := {k: v for k, v in candidates.items() if v is not None}):
        return {}
    try:
        sig = inspect.signature(fn)
    except (TypeError, ValueError):
        return {}
    if any(p.kind == inspect.Parameter.VAR_KEYWORD for p in sig.parameters.values()):
        return non_empty
    return {k: v for k, v in non_empty.items() if k in sig.parameters and sig.parameters[k].kind in (
        inspect.Parameter.POSITIONAL_OR_KEYWORD, inspect.Parameter.KEYWORD_ONLY)}


def call_get_comments(client: Any, work_id: str, *, lang: Optional[str] = None, danmaku: Optional[bool] = None) -> Any:
    norm_lang = normalize_lang_code(lang)
    return client.get_comments(work_id, **_accepted_kwargs(client.get_comments, {"lang": norm_lang or None, "danmaku": danmaku}))


def call_post_comment(client: Any, work_id: str, content: str, *, parent_id: Optional[str] = None,
                      is_danmaku: Optional[bool] = None, client_lang: Optional[str] = None) -> Any:
    norm_lang = normalize_lang_code(client_lang)
    return client.post_comment(work_id, content, **_accepted_kwargs(
        client.post_comment, {"parent_id": parent_id, "is_danmaku": is_danmaku, "client_lang": norm_lang or None}))
