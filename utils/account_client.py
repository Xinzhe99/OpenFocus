"""Optional account access. Call network methods from a worker, not the UI thread.

No network access occurs at construction. AccountError carries limited diagnostic
metadata; response bodies and credentials are never included in errors.
"""
import base64
from contextvars import ContextVar
import copy
import ctypes
import hashlib
import http.server
import json
import math
import os
from pathlib import Path
import platform
import re
import secrets
import socket
import socketserver
import string
import subprocess
import sys
import threading
import time
import urllib.error
import urllib.parse
import urllib.request
import webbrowser
from http.client import HTTPException

from utils._http_client import (
    EDGE_REQUEST_ID_PATTERN as _EDGE_REQUEST_ID_PATTERN,
    RUN_ID as _RUN_ID,
    RUN_STARTED as _RUN_STARTED,
    atomic_write_bytes,
    build_opener_for_url,
    openfocus_headers,
    parse_edge_request_id,
    parse_retry_after_int,
    read_bounded,
    validate_origin_url,
)
from utils.app_paths import legacy_windows_account_dirs, shared_account_device_dir, user_data_dir
from utils.logging_setup import get_logger, log_action
from utils.report_client import ReportError, _file_lock
from utils.tls import classify_network_error, https_handlers

_logger = get_logger(__name__)

BASE_URL = "https://account.openfocus.top"
_SESSION_FILENAME = "account-session"
_DEVICE_FILENAME = "account-device"
_MAX_DEVICE_RECORD = 4096
_MAX_LEGACY_DEVICE_IDS = 16
_MACHINE_KEY_DOMAIN = b"OpenFocus/account/windows-machine-key/v1\0"
_FALLBACK_DEVICE_DOMAIN = b"OpenFocus/account/windows-device-id/v1\0"
_GUID_PATTERN = re.compile(r"(?:[0-9a-f]{32}|[0-9a-f]{8}(?:-[0-9a-f]{4}){3}-[0-9a-f]{12})", re.IGNORECASE | re.ASCII)
_LEGACY_DEVICE_PATTERN = re.compile(r"[A-Za-z0-9_-]{42}[AEIMQUYcgkosw048]")
_TERMS_VERSION_PATTERN = re.compile(r"[A-Za-z0-9._~-]{1,128}")
_MAX_RESPONSE = 1024 * 1024
_MAX_ERROR_RESPONSE = 16 * 1024
_EMAIL_POLL_INTERVAL = 2
_ERROR_CODES = frozenset({
    "verified_email_required", "email_required", "invalid_code", "invalid_verifier",
    "terms_required", "invalid_terms_version", "account_disabled", "invalid_email",
    "rate_limited", "provider_error", "email_not_configured", "email_delivery_failed",
    "device_limit_reached", "email_verification_unavailable",
})
_SIGN_IN_METHODS = frozenset({"email", "github", "google", "browser", "restore"})
_SIGN_IN_STAGES = frozenset({
    "terms", "email_prepare", "email_poll", "browser_launch",
    "browser_callback", "exchange", "session_save", "session_restore", "unknown",
})
_SIGN_IN_CATEGORIES = _ERROR_CODES | {
    "http", "network", "invalid_response", "terms_unavailable", "loopback",
    "browser", "timeout", "sign_in_expired", "not_signed_in", "storage", "unknown",
}
_RUN_ID_PATTERN = re.compile(r"[A-Za-z0-9_-]{21}[AQgw]")
_sign_in_stage = ContextVar("account_sign_in_stage", default="unknown")


def safe_sign_in_evidence(fields):
    """Copy only recognized sign-in fields with independently validated values."""
    if not isinstance(fields, dict):
        return {}
    safe = {}
    for key, allowed in (("method", _SIGN_IN_METHODS), ("stage", _SIGN_IN_STAGES), ("category", _SIGN_IN_CATEGORIES)):
        if type(value := fields.get(key)) is str and value in allowed:
            safe[key] = value
    for key, pattern in (("run_id", _RUN_ID_PATTERN), ("edge_request_id", _EDGE_REQUEST_ID_PATTERN)):
        if type(value := fields.get(key)) is str and pattern.fullmatch(value):
            safe[key] = value
    if type(status := fields.get("status")) is int and 100 <= status <= 599:
        safe["status"] = status
    if type(elapsed_ms := fields.get("elapsed_ms")) is int and 0 <= elapsed_ms <= 2**31 - 1:
        safe["elapsed_ms"] = elapsed_ms
    return safe


def log_sign_in_failure(method, error, elapsed_ms=None):
    """Log a completed sign-in failure using only allowlisted evidence."""
    if error.category in ("cancelled", "sign_in_cancelled"):
        return
    fields = safe_sign_in_evidence({
        "method": method, "stage": "session_restore" if method == "restore" else _sign_in_stage.get(),
        "category": error.category, "status": error.status, "run_id": _RUN_ID,
        "elapsed_ms": elapsed_ms, "edge_request_id": error.edge_request_id,
    })
    fields.setdefault("category", "unknown")
    _logger.error("event=%s %s", "account_sign_in.failed", json.dumps(fields, separators=(",", ":")),
                  extra={"event": "account_sign_in.failed", "report_sign_in": fields})


class AccountError(Exception):
    def __init__(self, category, status=None, retry_after=None, *, edge_request_id=None, reason=None):
        self.category, self.status, self.retry_after = category, status, retry_after
        self.edge_request_id = (
            edge_request_id if type(edge_request_id) is str and _EDGE_REQUEST_ID_PATTERN.fullmatch(edge_request_id) else None
        )
        self.reason = reason if type(reason) is str else None
        super().__init__(category)


def _retryable_login_request(error):
    return (error.category == "network" and getattr(error, "reason", None) != "tls") or (
        error.category == "http" and error.status in (408, 502, 503, 504))


def pkce_pair():
    verifier = secrets.token_urlsafe(64)
    challenge = base64.urlsafe_b64encode(hashlib.sha256(verifier.encode("ascii")).digest()).rstrip(b"=").decode("ascii")
    return verifier, challenge


def _valid_session(value):
    if not isinstance(value, dict):
        return False
    token, expiry, user = value.get("token"), value.get("expires_at"), value.get("user")
    return (isinstance(token, str) and bool(token) and len(token) <= 8192 and all(33 <= ord(c) <= 126 for c in token)
            and value.get("token_type", "Bearer") == "Bearer"
            and isinstance(expiry, (int, float)) and not isinstance(expiry, bool)
            and 0 < expiry < 10**20 and math.isfinite(expiry)
            and isinstance(user, dict) and isinstance(user.get("id"), str) and bool(user["id"]) and len(user["id"]) <= 512)


def _valid_terms_version(value):
    return isinstance(value, str) and _TERMS_VERSION_PATTERN.fullmatch(value) is not None


def _accepted_terms_version(terms):
    if not isinstance(terms, dict):
        return None
    accepted_at = terms.get("accepted_at")
    if (not isinstance(accepted_at, (int, float)) or isinstance(accepted_at, bool)
            or not 0 < accepted_at < 10**20):
        return None
    version = terms.get("version")
    return version if _valid_terms_version(version) else None


def _valid_device_id(value):
    return (isinstance(value, str) and 8 <= len(value) <= 128
            and all(c in string.ascii_letters + string.digits + "-_" for c in value))


def _windows_machine_key():
    if sys.platform != "win32":
        return None
    try:
        import winreg
        with winreg.OpenKey(winreg.HKEY_LOCAL_MACHINE, r"SOFTWARE\Microsoft\Cryptography",
                            0, winreg.KEY_READ | winreg.KEY_WOW64_64KEY) as key:
            value, kind = winreg.QueryValueEx(key, "MachineGuid")
    except (ImportError, OSError):
        return None
    if kind != winreg.REG_SZ or not isinstance(value, str):
        return None
    value = value.strip()
    if value.startswith("{") and value.endswith("}"):
        value = value[1:-1]
    if _GUID_PATTERN.fullmatch(value) is None:
        return None
    normalized = value.replace("-", "").lower()
    if normalized in ("0" * 32, "f" * 32):
        return None
    return hashlib.sha256(_MACHINE_KEY_DOMAIN + normalized.encode("ascii")).hexdigest()


def _default_device_name():
    # platform.node() calls platform.uname(), which on Windows runs a WMI
    # query (~73 ms holding the GIL at startup); COMPUTERNAME and
    # socket.gethostname() answer the same question without WMI.
    raw = os.environ.get("COMPUTERNAME", "") if os.name == "nt" else ""
    if not raw:
        try:
            raw = socket.gethostname()
        except OSError:
            raw = ""
    if not raw:
        raw = platform.node()
    name = "".join(c for c in raw if c.isprintable() and c != '"')
    return name.strip()[:80] or "OpenFocus desktop"


def _load_device_identity(path):
    try:
        with path.open("rb") as stream:
            raw = stream.read(_MAX_DEVICE_RECORD + 1)
        if len(raw) > _MAX_DEVICE_RECORD:
            raise AccountError("storage")
        value = json.loads(raw.decode("utf-8"))
    except FileNotFoundError:
        return None
    except (OSError, ValueError, RecursionError):
        raise AccountError("storage") from None
    if not isinstance(value, dict) or not _valid_device_id(value.get("device_id")):
        raise AccountError("storage")
    device_name = value.get("device_name")
    if not isinstance(device_name, str) or not device_name.strip():
        device_name = _default_device_name()
    return value["device_id"], device_name.strip()[:80]


def _legacy_device_identity(profile, shared_dir):
    fallback, invalid = None, False
    for directory in legacy_windows_account_dirs(profile, shared_dir):
        try:
            identity = _load_device_identity(directory / _DEVICE_FILENAME)
        except AccountError:
            invalid = True
            continue
        if identity is None:
            continue
        if (directory / _SESSION_FILENAME).is_file():
            return identity
        if fallback is None:
            fallback = identity
    if fallback is None and invalid:
        raise AccountError("storage")
    return fallback


def _legacy_device_ids(profile, shared_dir, cancel):
    ids = {}
    for directory in (shared_dir, *legacy_windows_account_dirs(profile, shared_dir)):
        if cancel is not None and cancel.is_set():
            raise AccountError("cancelled")
        try:
            identity = _load_device_identity(directory / _DEVICE_FILENAME)
        except AccountError:
            continue
        if identity is not None and _LEGACY_DEVICE_PATTERN.fullmatch(identity[0]) and len(set(identity[0])) >= 16:
            ids[identity[0]] = None
            if len(ids) == _MAX_LEGACY_DEVICE_IDS:
                break
    return list(ids)


def _device_identity(store, device_name, fallback_id=None, cancel=None, *, migrate_only=False):
    session_path = getattr(store, "path", None)
    if session_path is None:
        return secrets.token_urlsafe(32), device_name
    profile = Path(session_path).parent
    shared_dir = getattr(store, "_shared_device_dir", None)
    path = (shared_dir or profile) / _DEVICE_FILENAME
    if (loaded := _load_device_identity(path)) is not None:
        return loaded
    identity = _load_device_identity(profile / _DEVICE_FILENAME) if migrate_only else None
    if migrate_only and identity is None:
        return None
    try:
        with _file_lock(path.parent, ".account-device.lock", cancel=cancel, deadline=time.monotonic() + 15):
            if (loaded := _load_device_identity(path)) is not None:
                return loaded
            if identity is None and shared_dir is not None:
                identity = _legacy_device_identity(profile, shared_dir)
            if identity is None:
                identity = (fallback_id or secrets.token_urlsafe(32), device_name)
            payload = json.dumps({"device_id": identity[0], "device_name": identity[1]},
                                 separators=(",", ":"), ensure_ascii=False).encode("utf-8")
            if cancel is not None and cancel.is_set():
                raise AccountError("cancelled")
            atomic_write_bytes(path, payload, prefix=".account-device-", fsync=True)
            return identity
    except (OSError, ReportError):
        raise AccountError("storage") from None


def _dpapi(data, decrypt=False):
    from ctypes import wintypes

    class Blob(ctypes.Structure):
        _fields_ = [("size", wintypes.DWORD), ("data", ctypes.POINTER(ctypes.c_ubyte))]

    source = Blob(len(data), (ctypes.c_ubyte * len(data)).from_buffer_copy(data))
    result = Blob()
    fn = ctypes.windll.crypt32.CryptUnprotectData if decrypt else ctypes.windll.crypt32.CryptProtectData
    if not fn(ctypes.byref(source), None, None, None, None, 1, ctypes.byref(result)):
        raise OSError("Credential protection failed")
    try:
        return ctypes.string_at(result.data, result.size)
    finally:
        ctypes.windll.kernel32.LocalFree(ctypes.cast(result.data, ctypes.c_void_p))


class TokenStore:
    """Persist a session with DPAPI, macOS Keychain, or a private Linux file."""

    def __init__(self, path=None, *, profile=None):
        if path is not None and profile is not None:
            raise TypeError("pass path or profile, not both")
        self._keychain = sys.platform == "darwin" and path is None
        self._shared_device_dir = None
        if path is None:
            root = user_data_dir() if profile is None else Path(profile).expanduser().absolute()
            path = root / _SESSION_FILENAME
            self._shared_device_dir = shared_account_device_dir()
            norm_root = os.path.normcase(os.path.realpath(os.fspath(root)))
            self._keychain_account = "session-" + hashlib.sha256(os.fsencode(norm_root)).hexdigest()
        self.path = Path(path)

    def load(self):
        try:
            if self._keychain:
                result = subprocess.run(
                    ["/usr/bin/security", "find-generic-password", "-s", "OpenFocus Account", "-a", self._keychain_account, "-w"],
                    capture_output=True, timeout=10, check=True,
                )
                raw = base64.b64decode(result.stdout.strip(), validate=True)
            else:
                raw = self.path.read_bytes()
                if os.name == "nt":
                    raw = _dpapi(raw, True)
            value = json.loads(raw.decode("utf-8"))
            return value if _valid_session(value) else None
        except (OSError, ValueError, UnicodeError, subprocess.SubprocessError):
            return None

    def _write_keychain(self, raw):
        encoded = base64.b64encode(raw).decode("ascii")
        command = f'add-generic-password -U -s "OpenFocus Account" -a {self._keychain_account} -w {encoded}\n'
        try:
            subprocess.run(["/usr/bin/security", "-i"], input=command.encode(), capture_output=True, timeout=10, check=True)
        except (OSError, subprocess.SubprocessError):
            raise AccountError("storage") from None

    def save(self, session):
        if not _valid_session(session):
            raise AccountError("invalid_response")
        raw = json.dumps(session, separators=(",", ":"), allow_nan=False).encode("utf-8")
        if self._keychain:
            self._write_keychain(raw)
            previous = self.load()
            if previous == session:
                return
            if previous is None:
                raise AccountError("storage")
            try:
                previous_raw = json.dumps(previous, separators=(",", ":"), allow_nan=False).encode("utf-8")
            except (ValueError, UnicodeError):
                raise AccountError("storage") from None
            self.clear()
            try:
                self._write_keychain(raw)
                if self.load() != session:
                    raise AccountError("storage")
            except AccountError:
                try:
                    self._write_keychain(previous_raw)
                except AccountError:
                    pass
                raise
            return
        try:
            if os.name == "nt":
                raw = _dpapi(raw)
            atomic_write_bytes(self.path, raw, prefix=".account-", dir_mode=0o700)
        except OSError:
            raise AccountError("storage") from None

    def clear(self):
        try:
            if self._keychain:
                res = subprocess.run(
                    ["/usr/bin/security", "delete-generic-password", "-s", "OpenFocus Account", "-a", self._keychain_account],
                    capture_output=True, timeout=10,
                )
                if res.returncode not in (0, 44):
                    raise OSError("Keychain delete failed")
            else:
                self.path.unlink(missing_ok=True)
        except (OSError, subprocess.SubprocessError):
            raise AccountError("storage") from None


def _http(method, url, body=None, token=None, timeout=15):
    headers = openfocus_headers(_RUN_ID, _RUN_STARTED)
    if body is not None:
        body = json.dumps(body, separators=(",", ":")).encode("utf-8")
        headers["Content-Type"] = "application/json"
    if token:
        headers["Authorization"] = "Bearer " + token
    request = urllib.request.Request(url, data=body, headers=headers, method=method)
    opener = build_opener_for_url(url, handlers_provider=https_handlers, opener_factory=urllib.request.build_opener)
    try:
        with opener.open(request, timeout=timeout) as response:
            raw = read_bounded(response, _MAX_RESPONSE)
        if raw is None or not isinstance(value := json.loads(raw.decode("utf-8")), dict):
            raise AccountError("invalid_response")
        return value
    except urllib.error.HTTPError as exc:
        err_headers = exc.headers or {}
        edge_request_id, retry, category = parse_edge_request_id(err_headers), parse_retry_after_int(err_headers), "http"
        try:
            if (raw := read_bounded(exc, _MAX_ERROR_RESPONSE)) is not None:
                value = json.loads(raw.decode("utf-8"))
                code = value.get("error") if isinstance(value, dict) else None
                if isinstance(code, str) and code in _ERROR_CODES:
                    category = code
        except (OSError, HTTPException, ValueError, UnicodeError, RecursionError):
            pass
        finally:
            exc.close()
        raise AccountError(category, exc.code, retry, edge_request_id=edge_request_id) from None
    except (urllib.error.URLError, TimeoutError, OSError, HTTPException) as exc:
        reason = classify_network_error(exc)
        _logger.debug("account_http_failed endpoint=%s category=network reason=%s exc=%s",
                      urllib.parse.urlsplit(url).path, reason, type(exc).__name__)
        log_action("account_network_error", reason=reason)
        raise AccountError("network", reason=reason) from None
    except (ValueError, UnicodeError):
        raise AccountError("invalid_response") from None


class _CallbackServer(http.server.ThreadingHTTPServer):
    allow_reuse_address = False
    daemon_threads = True
    block_on_close = False

    def __init__(self, server_address, handler, bind_and_activate=True):
        self.result_lock = threading.Lock()
        super().__init__(server_address, handler, bind_and_activate)

    def server_bind(self):
        socketserver.TCPServer.server_bind(self)
        self.server_name, self.server_port = self.server_address[:2]

    def get_request(self):
        connection, address = super().get_request()
        connection.settimeout(1)
        return connection, address

    def handle_error(self, request, client_address):
        pass


class _SilentRequestHandler(http.server.BaseHTTPRequestHandler):
    def log_message(self, format, *args):
        pass

    def _send_response_bytes(self, status, body, *, content_type=None, headers=()):
        self.send_response(status)
        for key, value in headers:
            self.send_header(key, value)
        if content_type:
            self.send_header("Content-Type", content_type)
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        if body:
            self.wfile.write(body)


class _HandoffHandler(_SilentRequestHandler):
    """Release the one-use proof only to the account origin with the matching state."""

    def _allowed(self):
        parsed = urllib.parse.urlsplit(self.path)
        if (parsed.scheme or parsed.netloc or parsed.fragment or parsed.path != "/account-handoff"
                or self.headers.get_all("Host") != [f"127.0.0.1:{self.server.server_port}"]
                or self.headers.get_all("Origin") != [self.server.allowed_origin]):
            return False
        try:
            values = urllib.parse.parse_qs(parsed.query, keep_blank_values=True, max_num_fields=2)
        except ValueError:
            return False
        states = values.get("state", [])
        if not (len(values) == 1 and len(states) == 1
                and secrets.compare_digest(states[0].encode("utf-8"), self.server.handoff_state.encode("ascii"))):
            return False
        try:
            self.server.check_handoff()
            return True
        except AccountError:
            return False

    def _cors_headers(self):
        return (("Access-Control-Allow-Origin", self.server.allowed_origin), ("Vary", "Origin"), ("Cache-Control", "no-store"))

    def do_OPTIONS(self):
        if (not self._allowed() or self.server.proof_served
                or self.headers.get_all("Access-Control-Request-Method") != ["GET"]):
            self.send_error(403)
            return
        self._send_response_bytes(204, b"", headers=(
            *self._cors_headers(), ("Access-Control-Allow-Methods", "GET"), ("Access-Control-Allow-Private-Network", "true")))

    def do_GET(self):
        if not self._allowed():
            self.send_error(403)
            return
        with self.server.result_lock:
            proof = self.server.handoff_proof
            self.server.handoff_proof = None
            if proof is not None:
                self.server.proof_served = True
        if proof is None:
            self.send_error(403)
            return
        self._send_response_bytes(200, json.dumps({"proof": proof}, separators=(",", ":")).encode("ascii"),
                                  content_type="application/json", headers=self._cors_headers())


class _CallbackHandler(_SilentRequestHandler):
    def do_GET(self):
        parsed = urllib.parse.urlsplit(self.path)
        if (parsed.path != "/callback" or parsed.scheme or parsed.netloc
                or self.headers.get("Host") != f"127.0.0.1:{self.server.server_port}"):
            self.send_error(404)
            return
        try:
            values = urllib.parse.parse_qs(parsed.query, keep_blank_values=True, max_num_fields=8)
        except ValueError:
            self.send_error(400)
            return
        expected_state = getattr(self.server, "expected_state", None)
        if expected_state is not None:
            states = values.get("state", [])
            if len(states) != 1 or not secrets.compare_digest(states[0].encode("utf-8"), expected_state.encode("ascii")):
                self.send_error(400)
                return
        codes, errors = values.get("code", []), values.get("error", [])
        if errors:
            allowed = ("terms_required", "invalid_terms_version", "verified_email_required",
                       "email_required", "account_disabled", "sign_in_cancelled", "sign_in_expired")
            if expected_state is not None:
                allowed += ("not_signed_in",)
            error = errors[0] if not codes and len(errors) == 1 and errors[0] in allowed else "provider_error"
            code, outcome = None, "not_signed_in" if error == "not_signed_in" else "error"
        elif len(codes) == 1 and codes[0] and len(codes[0]) <= 4096:
            code, error, outcome = codes[0], None, "received"
        else:
            self.send_error(400)
            return
        with self.server.result_lock:
            accepted = self.server.code is None and self.server.error is None
            if accepted:
                self.server.code, self.server.error = code, error
        if not accepted:
            self.send_error(409)
            return
        from utils._account_callback_page import render
        self._send_response_bytes(200, render(outcome, getattr(self.server, "language", None)),
                                  content_type="text/html; charset=utf-8", headers=(
            ("Cache-Control", "no-store"), ("Referrer-Policy", "no-referrer"),
            ("Content-Security-Policy", "default-src 'none'; img-src data:; style-src 'unsafe-inline'; frame-ancestors 'none'; base-uri 'none'"),
        ))


class AccountClient:
    """Thread-safe session client; all network operations are synchronous."""

    def __init__(self, store=None, *, base_url=BASE_URL, request=None, clock=time.time,
                 device_id=None, device_name=None):
        self.base_url = validate_origin_url(
            base_url, allow_loopback_http=False, message="Account base URL must be an HTTPS origin")
        self.store = store if store is not None else TokenStore()
        self._request, self._clock = request or _http, clock
        if device_id is not None and not _valid_device_id(device_id):
            raise ValueError("Invalid device id")
        self.device_name = (device_name or _default_device_name()).strip()[:80] or _default_device_name()
        self.device_id = device_id
        self._use_windows_device_evidence = (
            device_id is None and self.base_url == BASE_URL and getattr(self.store, "_shared_device_dir", None) is not None
        )
        self._session = copy.deepcopy(self.store.load())
        if not _valid_session(self._session):
            self._session = None
        if device_id is None:
            try:
                if getattr(self.store, "_shared_device_dir", None) is None:
                    self._device_fields()
                elif self._session is not None:
                    if (identity := _device_identity(self.store, self.device_name, migrate_only=True)) is not None:
                        self.device_id, self.device_name = identity
            except AccountError:
                pass
        self._condition = threading.Condition(threading.RLock())
        self._generation = self._account_generation = self._login_epoch = 0
        self._refreshing = self._logout_cleanup_pending = self._logout_in_progress = False
        self._last_refresh_error = self._pending_logout_token = None

    def _device_fields(self, fallback_id=None, cancel=None):
        if self.device_id is None:
            try:
                self.device_id, self.device_name = _device_identity(self.store, self.device_name, fallback_id, cancel)
            except AccountError as exc:
                if fallback_id is None or exc.category != "storage":
                    raise
                return {"device_id": fallback_id, "device_name": self.device_name}
        return {"device_id": self.device_id, "device_name": self.device_name}

    def _exchange_login(self, generation, code, verifier, cancel):
        self._check_login(generation, cancel)
        evidence, fallback_id = {}, None
        try:
            if self._use_windows_device_evidence:
                if (machine_key := _windows_machine_key()) is not None:
                    evidence["machine_key"] = machine_key
                    digest = hashlib.sha256(_FALLBACK_DEVICE_DOMAIN + bytes.fromhex(machine_key)).digest()
                    fallback_id = base64.urlsafe_b64encode(digest).rstrip(b"=").decode("ascii")
                evidence["legacy_device_ids"] = _legacy_device_ids(
                    self.store.path.parent, self.store._shared_device_dir, cancel)
            self._check_login(generation, cancel)
            device = self._device_fields(fallback_id, cancel)
        except AccountError:
            self._check_login(generation, cancel)
            raise
        return self._login_call(generation, "POST", "/v1/auth/exchange",
                                {"code": code, "code_verifier": verifier, **device, **evidence},
                                cancel=cancel, retry_transient=True)

    def _call(self, method, path, body=None, token=None, timeout=15):
        try:
            result = self._request(method, self.base_url + path, body=body, token=token, timeout=timeout)
        except AccountError as exc:
            log_action("account_request_failed", method=method, endpoint=path, category=exc.category, status=exc.status)
            raise
        if not isinstance(result, dict):
            raise AccountError("invalid_response")
        return result

    def _replace(self, session, *, renewing=False):
        if not _valid_session(session) or session["expires_at"] <= self._clock():
            raise AccountError("invalid_response")
        if renewing:
            if session["user"]["id"] != self._session["user"]["id"]:
                raise AccountError("invalid_response")
            # Token rotation can omit acceptance metadata for the same account.
            if "terms" in self._session and "terms" not in session:
                session = {**session, "terms": self._session["terms"]}
        self.store.save(session)
        self._session = copy.deepcopy(session)
        self._generation += 1
        if not renewing:
            self._account_generation += 1

    def _invalidate_session(self):
        self._session = None
        self._generation += 1
        self._account_generation += 1
        self._logout_cleanup_pending = True
        self._condition.notify_all()

    def _clear_storage(self):
        self.store.clear()
        self._logout_cleanup_pending = False
        self._pending_logout_token = None

    def _reset_session(self):
        self._invalidate_session()
        self._clear_storage()

    def _invalidate_if_generation(self, expected_generation):
        with self._condition:
            if expected_generation == self._generation:
                self._reset_session()

    @property
    def logout_cleanup_pending(self):
        with self._condition:
            return self._logout_cleanup_pending

    def _begin_login(self, cancel):
        with self._condition:
            self._check_login((self._generation, self._login_epoch), cancel)
            self._login_epoch += 1
            self._condition.notify_all()
            return self._generation, self._login_epoch

    def _check_login(self, generation, cancel):
        with self._condition:
            if generation != (self._generation, self._login_epoch) or (cancel is not None and cancel.is_set()):
                raise AccountError("cancelled")
            if self._logout_cleanup_pending or self._logout_in_progress:
                raise AccountError("storage")

    def _login_call(self, generation, method, path, body=None, *, cancel=None, timeout=15,
                    check_after=True, retry_transient=False):
        for attempt in range(2 if retry_transient else 1):
            self._check_login(generation, cancel)
            try:
                result = self._call(method, path, body, timeout=timeout)
            except AccountError as exc:
                with self._condition:
                    self._check_login(generation, cancel)
                    if exc.category == "account_disabled":
                        self._reset_session()
                if retry_transient and attempt == 0 and _retryable_login_request(exc):
                    continue
                raise
            if check_after:
                self._check_login(generation, cancel)
            return result

    def _open_browser(self, url, generation, cancel):
        try:
            opened = webbrowser.open(url)
        except (OSError, webbrowser.Error):
            self._check_login(generation, cancel)
            raise AccountError("browser") from None
        self._check_login(generation, cancel)
        if not opened:
            raise AccountError("browser")

    def _wait_loopback_server(self, server, generation, cancel, timeout, done_pred):
        deadline = time.monotonic() + timeout
        while not done_pred(server):
            self._check_login(generation, cancel)
            if (remaining := deadline - time.monotonic()) <= 0:
                raise AccountError("timeout")
            server.timeout = min(0.2, remaining)
            server.handle_request()
        self._check_login(generation, cancel)

    def _poll_email(self, generation, cancel, body, deadline):
        failures = 0
        while True:
            self._check_login(generation, cancel)
            if (remaining := deadline - time.monotonic()) <= 0:
                raise AccountError("timeout")
            try:
                result = self._login_call(generation, "POST", "/v1/auth/email/poll", body,
                                          cancel=cancel, timeout=min(15, remaining))
            except AccountError as exc:
                if failures >= 2 or not _retryable_login_request(exc):
                    raise
                failures += 1
            else:
                failures = 0
                if time.monotonic() >= deadline:
                    raise AccountError("timeout")
                status = result.get("status")
                if status == "approved":
                    code = result.get("code")
                    if (not isinstance(code, str) or not 1 <= len(code) <= 4096
                            or any(ord(c) <= 32 or ord(c) >= 127 for c in code)):
                        raise AccountError("invalid_response")
                    return code
                if status == "expired":
                    raise AccountError("sign_in_expired")
                if status != "pending":
                    raise AccountError("invalid_response")
            next_poll = min(deadline, time.monotonic() + _EMAIL_POLL_INTERVAL)
            while time.monotonic() < next_poll:
                self._check_login(generation, cancel)
                with self._condition:
                    self._condition.wait(timeout=min(0.2, max(0, next_poll - time.monotonic())))

    def _complete_login(self, generation, code, verifier, cancel):
        _sign_in_stage.set("exchange")
        session = self._exchange_login(generation, code, verifier, cancel)
        with self._condition:
            self._check_login(generation, cancel)
            _sign_in_stage.set("session_save")
            self._replace(session)
            return self.current_user()

    def _login_email(self, generation, email, cancel, on_started, timeout, parameters, verifier):
        deadline = time.monotonic() + timeout
        _sign_in_stage.set("email_prepare")
        try:
            result = self._login_call(generation, "POST", "/v1/auth/email/prepare", {"email": email, **parameters},
                                      cancel=cancel, timeout=min(15, timeout), check_after=False)
        except AccountError as exc:
            if exc.category == "http" and exc.status in (404, 405):
                raise AccountError("email_verification_unavailable", exc.status,
                                   edge_request_id=exc.edge_request_id) from None
            raise
        flow_id, poll_token = result.get("flow_id"), result.get("poll_token")
        if (not isinstance(flow_id, str)
                or not re.fullmatch(r"[0-9a-fA-F]{8}(?:-[0-9a-fA-F]{4}){3}-[0-9a-fA-F]{12}", flow_id)
                or not isinstance(poll_token, str) or not re.fullmatch(r"[A-Za-z0-9_-]{43}", poll_token)):
            raise AccountError("invalid_response")
        completed = False
        try:
            self._check_login(generation, cancel)
            ticket = result.get("verification_ticket")
            if not isinstance(ticket, str) or not re.fullmatch(r"[A-Za-z0-9_-]{43}", ticket):
                raise AccountError("invalid_response")
            if time.monotonic() >= deadline:
                raise AccountError("timeout")
            _sign_in_stage.set("browser_launch")
            query = urllib.parse.urlencode({"ticket": ticket, "lang": parameters.get("lang", "en")})
            self._open_browser(self.base_url + "/account/desktop-email?" + query, generation, cancel)
            if on_started:
                on_started()
            _sign_in_stage.set("email_poll")
            code = self._poll_email(generation, cancel,
                                    {"flow_id": flow_id, "poll_token": poll_token, "code_verifier": verifier}, deadline)
            user = self._complete_login(generation, code, verifier, cancel)
            completed = True
            return user
        finally:
            if not completed:
                try:
                    self._call("POST", "/v1/auth/email/cancel", {"flow_id": flow_id, "poll_token": poll_token}, timeout=2)
                except AccountError:
                    pass

    def _run_browser_oauth(self, generation, path, parameters, verifier, cancel, on_started, timeout, language,
                           *, expected_state=None):
        try:
            server = _CallbackServer(("127.0.0.1", 0), _CallbackHandler)
        except OSError:
            raise AccountError("loopback") from None
        with server:
            server.code = server.error = None
            if expected_state is not None:
                server.expected_state = expected_state
            server.language, server.timeout = language, 0.2
            parameters["redirect_uri"] = f"http://127.0.0.1:{server.server_port}/callback"
            self._check_login(generation, cancel)
            _sign_in_stage.set("browser_launch")
            self._open_browser(f"{self.base_url}{path}?{urllib.parse.urlencode(parameters)}", generation, cancel)
            _sign_in_stage.set("browser_callback")
            if on_started:
                on_started()
            self._wait_loopback_server(server, generation, cancel, timeout, lambda s: s.code or s.error)
            if server.error:
                if server.error == "account_disabled":
                    with self._condition:
                        self._check_login(generation, cancel)
                        self._reset_session()
                raise AccountError(server.error)
            return self._complete_login(generation, server.code, verifier, cancel)

    def login(self, provider, email=None, *, cancel=None, on_started=None, timeout=None,
              terms_version=None, language=None):
        if provider not in ("email", "github", "google") or (provider == "email" and (not isinstance(email, str) or not email.strip())):
            raise ValueError("Invalid sign-in method")
        if terms_version is not None and not isinstance(terms_version, str):
            raise ValueError("Invalid terms version")
        if language is not None and language not in ("en", "zh"):
            raise ValueError("Invalid language")
        if timeout is None:
            timeout = 900 if provider == "email" else 300
        if timeout <= 0:
            raise AccountError("timeout")
        generation = self._begin_login(cancel)
        verifier, challenge = pkce_pair()
        parameters = {"code_challenge": challenge}
        if terms_version and terms_version.strip():
            parameters["terms_version"] = terms_version
        if language is not None:
            parameters["lang"] = language
        if provider == "email":
            return self._login_email(generation, email.strip(), cancel, on_started, timeout, parameters, verifier)
        _sign_in_stage.set("browser_callback")
        return self._run_browser_oauth(generation, f"/v1/auth/{provider}/start", parameters,
                                       verifier, cancel, on_started, timeout, language)

    def login_with_browser(self, *, cancel=None, on_started=None, timeout=900, language=None):
        """Complete sign-in in the browser and return the local user snapshot."""
        _sign_in_stage.set("browser_callback")
        if language is not None and language not in ("en", "zh"):
            raise ValueError("Invalid language")
        if timeout <= 0:
            raise AccountError("timeout")
        generation = self._begin_login(cancel)
        verifier, challenge = pkce_pair()
        state = secrets.token_urlsafe(32)
        parameters = {"code_challenge": challenge, "state": state, "interactive": "1"}
        if language is not None:
            parameters["lang"] = language
        return self._run_browser_oauth(generation, "/v1/auth/browser/start", parameters,
                                       verifier, cancel, on_started, timeout, language, expected_state=state)

    def open_web_handoff(self, cancel=None, *, timeout=120):
        """Open the account center and serve its one-time desktop proof in this worker."""
        if timeout <= 0:
            raise AccountError("timeout")
        if cancel is not None and cancel.is_set():
            raise AccountError("cancelled")
        with self._condition:
            owner = self._session["user"]["id"] if self._session else None
        if owner is None or not (token := self.token(expected_owner=owner)):
            return None
        with self._condition:
            if not self._session or self._session["token"] != token or self._session["user"]["id"] != owner:
                return None
            generation = (self._generation, self._login_epoch)
        self._check_login(generation, cancel)
        proof, state = secrets.token_urlsafe(32), secrets.token_urlsafe(32)
        try:
            server = _CallbackServer(("127.0.0.1", 0), _HandoffHandler)
        except OSError:
            raise AccountError("loopback") from None
        with server:
            if not 1024 <= server.server_port <= 65535:
                raise AccountError("loopback")
            server.allowed_origin, server.handoff_state, server.handoff_proof = self.base_url, state, proof
            server.check_handoff = lambda: self._check_login(generation, cancel)
            server.proof_served, server.timeout = False, 0.2
            self._check_login(generation, cancel)
            try:
                result = self._call(
                    "POST", "/v1/auth/web-handoff",
                    {"proof_hash": hashlib.sha256(proof.encode("ascii")).hexdigest(),
                     "port": server.server_port, "state": state},
                    token=token,
                )
            except AccountError as exc:
                self._check_login(generation, cancel)
                if exc.status in (401, 403):
                    with self._condition:
                        if generation == (self._generation, self._login_epoch):
                            self._reset_session()
                raise
            self._check_login(generation, cancel)
            url, prefix = result.get("url"), self.base_url + "/account/desktop-bridge#"
            if not isinstance(url, str) or not url.startswith(prefix) or token in url or proof in url:
                raise AccountError("invalid_response")
            pairs = url[len(prefix):].split("&")
            if len(pairs) != 3 or any(pair.count("=") != 1 for pair in pairs):
                raise AccountError("invalid_response")
            fragment = dict(pair.split("=", 1) for pair in pairs)
            ticket = fragment.get("ticket", "")
            if (set(fragment) != {"ticket", "port", "state"} or fragment["port"] != str(server.server_port)
                    or fragment["state"] != state or not 1 <= len(ticket) <= 4096
                    or any(not (c.isascii() and (c.isalnum() or c in "_-")) for c in ticket)):
                raise AccountError("invalid_response")
            self._check_login(generation, cancel)
            self._open_browser(url, generation, cancel)
            self._wait_loopback_server(server, generation, cancel, timeout, lambda s: s.proof_served)
            return True

    def accepted_terms_version(self):
        with self._condition:
            terms = self._session.get("terms") if self._session else None
            return _accepted_terms_version(terms)

    def current_user(self):
        with self._condition:
            user = self._session.get("user") if self._session else None
            return copy.deepcopy(user) if isinstance(user, dict) else None

    def is_signed_in(self):
        with self._condition:
            return self._session is not None

    def token(self, *, expected_owner=None, deadline=None):
        def _matching():
            session = None if self._logout_in_progress else self._session
            return session if session and (expected_owner is None or session["user"].get("id") == expected_owner) else None

        with self._condition:
            if not (session := _matching()):
                return None
            needs_refresh = session["expires_at"] <= self._clock() + 86400
        if needs_refresh:
            self.refresh(_expected_token=session["token"], _deadline=deadline)
        with self._condition:
            session = _matching()
            return session["token"] if session else None

    def refresh(self, *, _expected_token=None, _deadline=None):
        """Rotate once; concurrent callers share the same result or error."""
        with self._condition:
            if self._logout_in_progress:
                return False
            if self._refreshing:
                while self._refreshing:
                    remaining = None if _deadline is None else _deadline - time.monotonic()
                    if remaining is not None and remaining <= 0:
                        raise AccountError("timeout")
                    self._condition.wait(remaining)
                if self._last_refresh_error:
                    raise self._last_refresh_error
                return not self._logout_in_progress and bool(self._session)
            if not self._session:
                return False
            if _expected_token is not None and self._session["token"] != _expected_token:
                return True
            timeout = 15 if _deadline is None else min(15, _deadline - time.monotonic())
            if timeout <= 0:
                raise AccountError("timeout")
            token, generation = self._session["token"], self._generation
            self._refreshing, self._last_refresh_error = True, None
        try:
            session = self._call("POST", "/v1/auth/refresh", token=token, timeout=timeout)
            with self._condition:
                if generation != self._generation:
                    return False
                self._replace(session, renewing=True)
                return True
        except AccountError as exc:
            with self._condition:
                try:
                    if exc.status in (401, 403):
                        self._invalidate_if_generation(generation)
                except AccountError as storage_error:
                    self._last_refresh_error = storage_error
                    raise
                self._last_refresh_error = exc
            raise
        finally:
            with self._condition:
                self._refreshing = False
                self._condition.notify_all()

    def _authorized(self, method, path, *, return_generation=False):
        if not (token := self.token()):
            return (None, None) if return_generation else None
        with self._condition:
            if not self._session or self._session["token"] != token:
                return (None, None) if return_generation else None
            generation = self._generation
        result = self._authorized_call(method, path, token, generation)
        return (result, generation) if return_generation else result

    def _authorized_call(self, method, path, token, generation, *, body=None):
        try:
            return self._call(method, path, body=body, token=token)
        except AccountError as exc:
            if exc.status in (401, 403):
                self._invalidate_if_generation(generation)
            raise

    def terms(self):
        """Fetch and validate the official terms metadata; call from a worker."""
        for attempt in range(2):
            try:
                result = self._call("GET", "/v1/terms")
                break
            except AccountError as exc:
                if exc.status in (404, 405):
                    raise AccountError("terms_unavailable", exc.status, edge_request_id=exc.edge_request_id) from None
                if attempt == 0 and _retryable_login_request(exc):
                    continue
                raise
        version, url = result.get("version"), result.get("url")
        if (not _valid_terms_version(version)
                or not isinstance(url, str) or not 1 <= len(url) <= 2048
                or any(ord(c) <= 32 or ord(c) == 127 for c in url)
                or not isinstance(result.get("draft"), bool)
                or not isinstance(result.get("required"), bool)
                or not isinstance(result.get("reconsent_required", False), bool)):
            raise AccountError("invalid_response")
        try:
            parsed = urllib.parse.urlsplit(url)
            if (parsed.scheme != "https" or parsed.hostname != "account.openfocus.top"
                    or parsed.port not in (None, 443) or parsed.username is not None or parsed.password is not None):
                raise AccountError("invalid_response")
        except ValueError:
            raise AccountError("invalid_response") from None
        return result

    def accept_terms(self, version, *, expected_user_id=None) -> dict:
        """Record explicitly confirmed terms for the active account from a worker."""
        if not _valid_terms_version(version):
            raise ValueError("Invalid terms version")
        with self._condition:
            if self._session is None or self._logout_in_progress:
                raise AccountError("not_signed_in")
            owner = self._session["user"]["id"]
            if expected_user_id is not None and owner != expected_user_id:
                raise AccountError("cancelled")
            account_generation = self._account_generation

        token = self.token(expected_owner=owner)
        with self._condition:
            if (account_generation != self._account_generation or self._logout_in_progress
                    or token is None or self._session["token"] != token):
                raise AccountError("cancelled")
            generation = self._generation
        result = self._authorized_call("POST", "/v1/terms/accept", token, generation,
                                       body={"terms_version": version})

        with self._condition:
            if account_generation != self._account_generation or self._logout_in_progress:
                raise AccountError("cancelled")
            terms = result.get("terms")
            if (result.get("ok") is not True or _accepted_terms_version(terms) != version
                    or terms.get("current_version") != version or terms.get("up_to_date") is not True):
                raise AccountError("invalid_response")
            confirmed = {key: terms[key] for key in ("version", "accepted_at", "current_version", "up_to_date")}
            updated = {**self._session, "terms": confirmed}
            self.store.save(updated)
            self._session = updated
        return result

    def me(self):
        return self._authorized("GET", "/v1/me")

    def entitlements(self):
        return self._authorized("GET", "/v1/entitlements")

    def clear_local_session(self):
        with self._condition:
            self._login_epoch += 1
            if self._session is None and not self._logout_cleanup_pending:
                return
            if self._session is not None:
                self._invalidate_session()
            self._clear_storage()

    def logout(self):
        with self._condition:
            self._login_epoch += 1
            while self._logout_in_progress:
                self._condition.wait()
            self._logout_in_progress = True
            self._condition.notify_all()
            try:
                owner = self._session["user"].get("id") if self._session else None
                while self._refreshing:
                    self._condition.wait()
                token = self._pending_logout_token
                if self._session and self._session["user"].get("id") == owner:
                    token = self._session["token"]
                    self._invalidate_session()
                if not self._logout_cleanup_pending:
                    self._logout_in_progress = False
                    self._condition.notify_all()
                    return
                storage_error = None
                try:
                    self._clear_storage()
                except AccountError as exc:
                    storage_error, self._pending_logout_token = exc, token
            except BaseException:
                self._logout_in_progress = False
                self._condition.notify_all()
                raise
        remote_error = None
        try:
            if token:
                if self._call("POST", "/v1/auth/logout", token=token).get("ok") is not True:
                    raise AccountError("invalid_response")
        except AccountError as exc:
            remote_error = exc
        finally:
            with self._condition:
                if remote_error is None:
                    self._pending_logout_token = None
                self._logout_in_progress = False
                self._condition.notify_all()
        if storage_error:
            raise storage_error
        if remote_error:
            raise remote_error

    def delete_account(self):
        result, generation = self._authorized("DELETE", "/v1/me", return_generation=True)
        if result is None:
            return False
        if result.get("ok") is not True:
            raise AccountError("invalid_response")
        self._invalidate_if_generation(generation)
        return True
