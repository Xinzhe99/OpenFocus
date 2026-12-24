"""Shared TLS trust-root configuration for frozen desktop HTTPS clients."""
import errno
import http.client
from http.client import HTTPException
import os
import socket
import ssl
import sys
import threading
import time
from typing import Optional
import urllib.request

from utils.logging_setup import get_logger

_logger = get_logger(__name__)

_REAL_STDLIB_URLOPEN = (
    urllib.request.urlopen
    if getattr(urllib.request.urlopen, "__module__", None) == "urllib.request"
    else None
)
_STDLIB_URLOPEN = _REAL_STDLIB_URLOPEN
_STDLIB_HTTPS_OPEN = urllib.request.HTTPSHandler.https_open
_ORIG_CREATE_DEFAULT_CONTEXT = ssl.create_default_context
_SSL_CONTEXT_LOCK = threading.Lock()
_SSL_CONTEXT_CACHE: dict[tuple[str, str, str, str], ssl.SSLContext] = {}
_IPV6_PROBE_TIMEOUT_S = 3.0
_IPV4_FALLBACK_TTL_S = 300.0
_IPV4_FALLBACK_LOCK = threading.Lock()
_IPV4_FALLBACK_UNTIL: dict[tuple[str, int], float] = {}
_SYSTEM_CA_FILES = (
    "/etc/ssl/cert.pem", "/etc/ssl/certs/ca-certificates.crt",
    "/etc/pki/tls/certs/ca-bundle.crt", "/etc/ssl/ca-bundle.pem",
)


def ca_bundle_path() -> Optional[str]:
    """Return an explicit CA PEM bundle path (env override, certifi, then OS fallbacks)."""
    for env_var in ("REQUESTS_CA_BUNDLE", "CURL_CA_BUNDLE"):
        if (env_path := os.environ.get(env_var)) and os.path.isfile(env_path):
            return env_path
    try:
        import certifi
        if (path := certifi.where()) and os.path.isfile(path):
            return path
    except Exception:
        _logger.debug("certifi CA bundle unavailable", exc_info=True)
    return next((c for c in _SYSTEM_CA_FILES if os.path.isfile(c)), None)


def _has_explicit_env_ca() -> bool:
    cf, cd = os.environ.get("SSL_CERT_FILE"), os.environ.get("SSL_CERT_DIR")
    return bool((cf and os.path.isfile(cf)) or (cd and os.path.isdir(cd)))


def clear_ssl_context_cache() -> None:
    with _SSL_CONTEXT_LOCK:
        _SSL_CONTEXT_CACHE.clear()


def clear_ipv4_fallback_cache() -> None:
    with _IPV4_FALLBACK_LOCK:
        _IPV4_FALLBACK_UNTIL.clear()


def _prefer_ipv4(host: str, port: int) -> bool:
    key = (host.lower(), int(port))
    now = time.monotonic()
    with _IPV4_FALLBACK_LOCK:
        until = _IPV4_FALLBACK_UNTIL.get(key)
        if until is None:
            return False
        if until <= now:
            _IPV4_FALLBACK_UNTIL.pop(key, None)
            return False
        return True


def _remember_ipv4_fallback(host: str, port: int) -> None:
    key = (host.lower(), int(port))
    now = time.monotonic()
    with _IPV4_FALLBACK_LOCK:
        if len(_IPV4_FALLBACK_UNTIL) >= 64:
            for expired in [k for k, v in _IPV4_FALLBACK_UNTIL.items() if v <= now]:
                _IPV4_FALLBACK_UNTIL.pop(expired, None)
            if len(_IPV4_FALLBACK_UNTIL) >= 64:
                _IPV4_FALLBACK_UNTIL.clear()
        _IPV4_FALLBACK_UNTIL[key] = now + _IPV4_FALLBACK_TTL_S


def _forget_ipv4_fallback(host: str, port: int) -> None:
    key = (host.lower(), int(port))
    with _IPV4_FALLBACK_LOCK:
        _IPV4_FALLBACK_UNTIL.pop(key, None)


def _build_ssl_context() -> ssl.SSLContext:
    ctx = ssl.create_default_context()
    if not _has_explicit_env_ca() and (bundle := ca_bundle_path()):
        try:
            ctx.load_verify_locations(cafile=bundle)
        except (OSError, ssl.SSLError):
            if ctx.cert_store_stats().get("x509_ca", 0) == 0:
                raise
    return ctx


def create_ssl_context() -> ssl.SSLContext:
    """Build (or reuse cached) default TLS context backed by bundled CA roots."""
    use_cache = ssl.create_default_context is _ORIG_CREATE_DEFAULT_CONTEXT
    env_key = tuple(os.environ.get(k) or "" for k in (
        "SSL_CERT_FILE", "SSL_CERT_DIR", "REQUESTS_CA_BUNDLE", "CURL_CA_BUNDLE"))
    if use_cache:
        with _SSL_CONTEXT_LOCK:
            if (cached := _SSL_CONTEXT_CACHE.get(env_key)) is not None:
                return cached
            ctx = _build_ssl_context()
            if len(_SSL_CONTEXT_CACHE) >= 16:
                _SSL_CONTEXT_CACHE.clear()
            _SSL_CONTEXT_CACHE[env_key] = ctx
            return ctx
    return _build_ssl_context()


def _is_supported_http_proxy(value: str) -> bool:
    stripped = value.strip()
    if not stripped:
        return False
    return stripped.split("://", 1)[0].strip().lower() in ("http", "https") if "://" in stripped else True


def _proxy_routes(proxies: dict) -> dict:
    raw = {key.lower(): value for key, value in proxies.items() if isinstance(key, str)}
    if "all" in raw:
        for scheme in ("http", "https"):
            raw.setdefault(scheme, raw["all"])
    elif raw.get("socks"):
        for scheme in ("http", "https"):
            raw.setdefault(scheme, "socks://")
    return {key: value for key, value in raw.items() if key in ("http", "https")}


class _HTTPProxyHandler(urllib.request.ProxyHandler):
    def proxy_open(self, request, proxy, scheme):
        if isinstance(proxy, str) and _is_supported_http_proxy(proxy):
            return super().proxy_open(request, proxy.strip(), scheme)
        if request.host and urllib.request.proxy_bypass(request.host):
            return None
        raise urllib.error.URLError("Unsupported proxy configuration. Use an HTTP proxy for OpenFocus requests.")


class NoRedirectHandler(urllib.request.HTTPRedirectHandler):
    """Disable automatic HTTP redirects for OpenFocus API clients."""

    def redirect_request(self, req, fp, code, msg, headers, newurl):
        return None


class _DualStackHTTPSConnection(http.client.HTTPSConnection):
    """HTTPSConnection that falls back across IPv6/IPv4 on TCP or TLS handshake failures."""

    def _connect_and_wrap(self, addrinfo, attempt_timeout):
        af, socktype, proto, _canonname, sockaddr = addrinfo
        sock = None
        try:
            sock = socket.socket(af, socktype, proto)
            if attempt_timeout is not socket._GLOBAL_DEFAULT_TIMEOUT:
                sock.settimeout(attempt_timeout)
            if self.source_address:
                sock.bind(self.source_address)
            sock.connect(sockaddr)
            try:
                sock.setsockopt(socket.IPPROTO_TCP, socket.TCP_NODELAY, 1)
            except OSError as exc:
                if exc.errno != errno.ENOPROTOOPT:
                    raise
            sock = self._context.wrap_socket(sock, server_hostname=self.host)
            if self.timeout is not socket._GLOBAL_DEFAULT_TIMEOUT:
                sock.settimeout(self.timeout)
            else:
                sock.settimeout(socket.getdefaulttimeout())
            return sock
        except BaseException:
            if sock is not None:
                try:
                    sock.close()
                except OSError:
                    pass
            raise

    def connect(self):
        if self._tunnel_host or self._create_connection is not socket.create_connection:
            return super().connect()
        sys.audit("http.client.connect", self, self.host, self.port)
        infos = socket.getaddrinfo(self.host, self.port, 0, socket.SOCK_STREAM)
        if not infos:
            raise OSError("getaddrinfo returns an empty list")

        v6 = [info for info in infos if info[0] == socket.AF_INET6]
        v4 = [info for info in infos if info[0] == socket.AF_INET]
        dual_stack = bool(v6 and v4)
        cached_v4 = dual_stack and _prefer_ipv4(self.host, self.port)

        if dual_stack and cached_v4:
            candidates = v4 + v6
        elif dual_stack and infos[0][0] == socket.AF_INET6:
            candidates = [v6[0]] + v4 + v6[1:]
        else:
            candidates = infos

        has_numeric_timeout = isinstance(self.timeout, (int, float)) and self.timeout > 0
        deadline = (time.monotonic() + float(self.timeout)) if has_numeric_timeout else None
        first_v6_error: Optional[OSError] = None
        last_error: Optional[OSError] = None

        for idx, info in enumerate(candidates):
            if idx > 0 and deadline is not None:
                remaining = deadline - time.monotonic()
                if remaining <= 0:
                    break
                attempt_timeout = remaining
            elif idx == 0 and dual_stack and not cached_v4 and info[0] == socket.AF_INET6:
                if has_numeric_timeout:
                    attempt_timeout = min(
                        float(self.timeout),
                        max(0.5, min(float(self.timeout) * 0.5, _IPV6_PROBE_TIMEOUT_S)),
                    )
                elif self.timeout is None or self.timeout is socket._GLOBAL_DEFAULT_TIMEOUT:
                    attempt_timeout = _IPV6_PROBE_TIMEOUT_S
                else:
                    attempt_timeout = self.timeout
            else:
                attempt_timeout = self.timeout

            try:
                self.sock = self._connect_and_wrap(info, attempt_timeout)
            except ssl.SSLCertVerificationError:
                raise
            except OSError as exc:
                last_error = exc
                if info[0] == socket.AF_INET6 and first_v6_error is None:
                    first_v6_error = exc
                continue

            if dual_stack:
                if info[0] == socket.AF_INET and first_v6_error is not None:
                    _remember_ipv4_fallback(self.host, self.port)
                    _logger.info(
                        "HTTPS connection to %s:%s fell back from IPv6 to IPv4 (%s)",
                        self.host, self.port, type(first_v6_error).__name__,
                    )
                elif info[0] == socket.AF_INET6 and cached_v4:
                    _forget_ipv4_fallback(self.host, self.port)
            return

        if last_error is not None:
            raise last_error
        raise OSError("getaddrinfo returns an empty list")


class _DualStackHTTPSHandler(urllib.request.HTTPSHandler):
    def https_open(self, req):
        if urllib.request.HTTPSHandler.https_open is not _STDLIB_HTTPS_OPEN:
            return urllib.request.HTTPSHandler.https_open(self, req)
        return self.do_open(_DualStackHTTPSConnection, req, context=self._context)


def proxy_handler(proxies=None) -> urllib.request.ProxyHandler:
    return _HTTPProxyHandler(_proxy_routes(urllib.request.getproxies() if proxies is None else proxies))


def https_handler(context: Optional[ssl.SSLContext] = None) -> urllib.request.HTTPSHandler:
    return _DualStackHTTPSHandler(context=create_ssl_context() if context is None else context)


def https_handlers() -> tuple:
    return (proxy_handler(), https_handler())


def open_url(opener_fn, request, *, timeout):
    """Open a Request with the configured proxy routes and bundled TLS context."""
    global _STDLIB_URLOPEN
    if _STDLIB_URLOPEN is None and getattr(opener_fn, "__module__", None) == "urllib.request":
        _STDLIB_URLOPEN = opener_fn
    if opener_fn is _STDLIB_URLOPEN:
        raw = urllib.request.getproxies()
        routes = _proxy_routes(raw)
        if (opener_fn is _REAL_STDLIB_URLOPEN
                or "all" in raw or "socks" in raw
                or any(not isinstance(v, str) or not _is_supported_http_proxy(v) for v in routes.values())):
            return urllib.request.build_opener(_HTTPProxyHandler(routes), https_handler()).open(request, timeout=timeout)
        return opener_fn(request, timeout=timeout, context=create_ssl_context())
    return opener_fn(request, timeout=timeout)


def classify_network_error(exc: BaseException) -> str:
    """Map a network/HTTP client exception to a safe allowlisted category string."""
    reason = getattr(exc, "reason", exc)
    for typ, name in (
        (ssl.SSLError, "tls"), ((TimeoutError, socket.timeout), "timeout"),
        (socket.gaierror, "dns"), (ConnectionError, "connection"),
    ):
        if isinstance(reason, typ) or (typ is not socket.gaierror and isinstance(exc, typ)):
            return name
    if isinstance(exc, HTTPException):
        return "http_protocol"
    if isinstance(reason, OSError) or isinstance(exc, OSError):
        return "os"
    return "unknown"
