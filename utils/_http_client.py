"""Shared HTTP, TLS, header, retry, and atomic persistence helpers for OpenFocus clients."""
from __future__ import annotations

from dataclasses import dataclass
import os
from pathlib import Path
import re
import secrets
import sys
import tempfile
import threading
import time
from typing import Any, Callable, Mapping, Optional
import urllib.parse
import urllib.request

from constants import app_display_version
from utils.tls import https_handlers

LOOPBACK_HOSTS = frozenset({"127.0.0.1", "localhost", "::1"})
RUN_ID: str = secrets.token_urlsafe(16)
RUN_STARTED: int = int(time.time())
EDGE_REQUEST_ID_PATTERN = re.compile(r"[0-9a-f]{16}-[A-Z]{3}")
_MAX_AGE_RE = re.compile(r"(?:^|,)\s*max-age\s*=\s*(\d+)", re.IGNORECASE)


def detect_platform() -> Optional[str]:
    """Return canonical platform name ('windows', 'macos', 'linux') or None."""
    if sys.platform == "win32":
        return "windows"
    if sys.platform == "darwin":
        return "macos"
    return "linux" if sys.platform.startswith("linux") else None


def user_agent() -> str:
    return f"OpenFocus/{app_display_version()}"


def openfocus_headers(run_id: str = RUN_ID, run_started: int = RUN_STARTED, *, accept_json: bool = True) -> dict[str, str]:
    """Build standard OpenFocus client headers."""
    headers = {
        "User-Agent": user_agent(),
        "X-OpenFocus-Platform": detect_platform() or "linux",
        "X-OpenFocus-Run": run_id,
        "X-OpenFocus-Run-Started": str(run_started),
    }
    if accept_json:
        headers["Accept"] = "application/json"
    return headers


def validate_origin_url(url: str, *, allow_loopback_http: bool = True,
                        message: str = "Base URL must be a valid origin") -> str:
    parsed = urllib.parse.urlsplit(url)
    if (not parsed.netloc or parsed.username or parsed.password or parsed.query
            or parsed.fragment or parsed.path not in ("", "/")):
        raise ValueError(message)
    if parsed.scheme == "https" or (allow_loopback_http and parsed.scheme == "http" and parsed.hostname in LOOPBACK_HOSTS):
        return url.rstrip("/")
    raise ValueError(message)


def header_ci(headers: Mapping[str, str], name: str) -> Optional[str]:
    low = name.lower()
    return next((val for key, val in headers.items() if key.lower() == low), None)


def parse_retry_after_int(headers: Mapping[str, str]) -> Optional[int]:
    val = header_ci(headers, "retry-after")
    raw = val.strip() if val is not None else ""
    return int(raw) if raw.isascii() and raw.isdigit() and len(raw) <= 8 else None


def parse_edge_request_id(headers: Mapping[str, str]) -> Optional[str]:
    val = header_ci(headers, "cf-ray")
    return val.strip() if val is not None else None


def parse_cache_control_ttl(headers: Mapping[str, str], default_ttl: float, max_ttl: float) -> float:
    cc = header_ci(headers, "cache-control") or ""
    if not cc:
        return float(default_ttl)
    lowered = cc.lower()
    if "no-store" in lowered or "no-cache" in lowered:
        return 0.0
    match = _MAX_AGE_RE.search(cc)
    return float(max(0, min(int(match.group(1)), int(max_ttl)))) if match else float(default_ttl)


class NoRedirectHandler(urllib.request.HTTPRedirectHandler):
    """Disable automatic HTTP redirects for OpenFocus API clients."""

    def redirect_request(self, req, fp, code, msg, headers, newurl):
        return None


@dataclass(frozen=True)
class HttpResponse:
    """Normalized low-level HTTP transport response."""

    status: int
    headers: dict[str, str]
    body: bytes


class ExponentialBackoff:
    """Thread-safe exponential backoff state with injectable monotonic clock."""

    def __init__(self, *, initial_delay: float = 1.0, max_delay: float = 300.0,
                 multiplier: float = 2.0, clock: Callable[[], float] = time.monotonic) -> None:
        if initial_delay <= 0 or max_delay < initial_delay or multiplier < 1.0:
            raise ValueError("Invalid exponential backoff parameters")
        self.initial_delay = float(initial_delay)
        self.max_delay = float(max_delay)
        self.multiplier = float(multiplier)
        self._clock = clock
        self._lock = threading.Lock()
        self._failure_count = 0
        self._exponential_delay = 0.0
        self._current_delay = 0.0
        self._next_allowed_at = 0.0
        self._last_error_code: Optional[str] = None

    def record_success(self) -> None:
        with self._lock:
            self._failure_count = 0
            self._exponential_delay = 0.0
            self._current_delay = 0.0
            self._next_allowed_at = 0.0
            self._last_error_code = None

    def record_failure(self, error_code: Optional[str] = None, *,
                       retry_after: Optional[int] = None, now: Optional[float] = None) -> float:
        ts = self._clock() if now is None else float(now)
        with self._lock:
            self._failure_count += 1
            self._exponential_delay = min(self.max_delay, max(self.initial_delay, self._exponential_delay * self.multiplier))
            delay = self._exponential_delay
            if retry_after is not None and retry_after > 0:
                delay = min(self.max_delay, max(delay, float(retry_after)))
            self._current_delay = delay
            self._next_allowed_at = ts + delay
            self._last_error_code = error_code
            return delay

    def remaining_sec(self, now: Optional[float] = None) -> float:
        ts = self._clock() if now is None else float(now)
        with self._lock:
            return max(0.0, self._next_allowed_at - ts) if self._next_allowed_at > 0.0 else 0.0

    def is_backed_off(self, now: Optional[float] = None) -> bool:
        return self.remaining_sec(now=now) > 0.0

    def reset(self) -> None:
        self.record_success()

    def snapshot(self, now: Optional[float] = None) -> dict[str, Any]:
        ts = self._clock() if now is None else float(now)
        with self._lock:
            remaining = max(0.0, self._next_allowed_at - ts) if self._next_allowed_at > 0.0 else 0.0
            return {
                "failure_count": self._failure_count, "current_delay": self._current_delay,
                "next_allowed_at": self._next_allowed_at, "remaining_sec": remaining,
                "last_error_code": self._last_error_code,
            }


def build_opener_for_url(url: str, *, no_redirect: bool = True,
                         handlers_provider: Optional[Callable[[], tuple[Any, ...]]] = None,
                         opener_factory: Optional[Callable[..., Any]] = None):
    """Build an urllib opener with OpenFocus TLS or loopback proxy bypass."""
    factory = opener_factory or urllib.request.build_opener
    parsed = urllib.parse.urlsplit(url)
    handlers: list[Any] = [NoRedirectHandler()] if no_redirect else []
    if parsed.scheme == "http" and parsed.hostname in LOOPBACK_HOSTS:
        handlers.append(urllib.request.ProxyHandler({}))
    else:
        handlers.extend(handlers_provider() if handlers_provider is not None else https_handlers())
    return factory(*handlers)


def read_bounded(stream: Any, max_bytes: int) -> Optional[bytes]:
    """Read up to max_bytes from stream; return None if stream exceeds max_bytes."""
    raw = stream.read(max_bytes + 1)
    return None if len(raw) > max_bytes else raw


def atomic_write_bytes(path: Path, data: bytes, *, prefix: str = ".tmp-", suffix: str = "",
                       dir_mode: Optional[int] = None, fsync: bool = False) -> None:
    """Atomically write bytes to *path* via temp file + os.replace."""
    target = Path(path)
    if dir_mode is not None:
        target.parent.mkdir(mode=dir_mode, parents=True, exist_ok=True)
    else:
        target.parent.mkdir(parents=True, exist_ok=True)
    fd, temp_name = tempfile.mkstemp(prefix=prefix, suffix=suffix, dir=str(target.parent))
    try:
        with os.fdopen(fd, "wb") as stream:
            stream.write(data)
            if fsync:
                stream.flush()
                os.fsync(stream.fileno())
        os.replace(temp_name, target)
    finally:
        if os.path.exists(temp_name):
            try:
                os.unlink(temp_name)
            except OSError:
                pass
