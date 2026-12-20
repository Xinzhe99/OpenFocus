"""Shared TLS trust-root configuration for frozen desktop HTTPS clients."""
from http.client import HTTPException
import os
import socket
import ssl
import threading
from typing import Optional
import urllib.request

from utils.logging_setup import get_logger

_logger = get_logger(__name__)

_STDLIB_URLOPEN = (
    urllib.request.urlopen
    if getattr(urllib.request.urlopen, "__module__", None) == "urllib.request"
    else None
)
_ORIG_CREATE_DEFAULT_CONTEXT = ssl.create_default_context
_SSL_CONTEXT_LOCK = threading.Lock()
_SSL_CONTEXT_CACHE: dict[tuple[str, str, str, str], ssl.SSLContext] = {}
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


def proxy_handler(proxies=None) -> urllib.request.ProxyHandler:
    return _HTTPProxyHandler(_proxy_routes(urllib.request.getproxies() if proxies is None else proxies))


def https_handler() -> urllib.request.HTTPSHandler:
    return urllib.request.HTTPSHandler(context=create_ssl_context())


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
        if ("all" in raw or "socks" in raw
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
