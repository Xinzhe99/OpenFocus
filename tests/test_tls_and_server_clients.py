"""Tests for bundled CA TLS context setup and all HTTPS server clients."""
import runpy
import socket
import ssl
import urllib.error
import urllib.request
from http.client import HTTPException
from pathlib import Path
from types import SimpleNamespace

import certifi
import pytest

from core import inference_pack
from dialogs import _community_download
from utils import account_client, report_client, tls, updater, usage_analytics


def test_create_ssl_context_loads_certifi_when_default_store_empty(monkeypatch, tmp_path):
    loaded = []

    class FakeContext:
        def cert_store_stats(self):
            return {"x509_ca": 0}

        def load_verify_locations(self, cafile=None, capath=None, cadata=None):
            loaded.append((cafile, capath, cadata))

    monkeypatch.delenv("SSL_CERT_FILE", raising=False)
    monkeypatch.delenv("SSL_CERT_DIR", raising=False)
    monkeypatch.delenv("REQUESTS_CA_BUNDLE", raising=False)
    monkeypatch.delenv("CURL_CA_BUNDLE", raising=False)
    monkeypatch.setattr(ssl, "create_default_context", lambda: FakeContext())

    ctx = tls.create_ssl_context()
    assert isinstance(ctx, FakeContext)
    assert loaded == [(certifi.where(), None, None)]


def test_create_ssl_context_respects_explicit_env_ca(monkeypatch, tmp_path):
    ca_file = tmp_path / "custom-ca.pem"
    ca_file.write_text("dummy", encoding="utf-8")
    loaded = []

    class FakeContext:
        def cert_store_stats(self):
            return {"x509_ca": 12}

        def load_verify_locations(self, cafile=None, capath=None, cadata=None):
            loaded.append(cafile)

    monkeypatch.setenv("SSL_CERT_FILE", str(ca_file))
    monkeypatch.setattr(ssl, "create_default_context", lambda: FakeContext())

    tls.create_ssl_context()
    assert loaded == []


def test_create_ssl_context_preserves_lazy_ca_directory(monkeypatch, tmp_path):
    ctx = ssl.SSLContext(ssl.PROTOCOL_TLS_CLIENT)
    ctx.load_verify_locations(capath=str(tmp_path))
    monkeypatch.delenv("SSL_CERT_FILE", raising=False)
    monkeypatch.setenv("SSL_CERT_DIR", str(tmp_path))
    monkeypatch.setattr(ssl, "create_default_context", lambda: ctx)

    assert tls.create_ssl_context().get_ca_certs() == []


def test_classify_network_error_allowlisted_categories():
    ssl_err = urllib.error.URLError(ssl.SSLCertVerificationError(1, "unable to get local issuer"))
    dns_err = urllib.error.URLError(socket.gaierror(-2, "name not resolved"))
    timeout_err = urllib.error.URLError(TimeoutError("timed out"))
    proto_err = HTTPException("bad status line")

    assert tls.classify_network_error(ssl_err) == "tls"
    assert tls.classify_network_error(dns_err) == "dns"
    assert tls.classify_network_error(timeout_err) == "timeout"
    assert tls.classify_network_error(TimeoutError("t")) == "timeout"
    assert tls.classify_network_error(proto_err) == "http_protocol"
    assert tls.classify_network_error(ConnectionRefusedError()) == "connection"
    assert tls.classify_network_error(OSError("io")) == "os"
    assert tls.classify_network_error(ValueError("x")) == "unknown"


def test_account_http_uses_https_handler_and_logs_safe_tls_reason(monkeypatch):
    seen_handlers = []
    actions = []

    class Opener:
        def open(self, request, timeout=None):
            raise urllib.error.URLError(ssl.SSLCertVerificationError(1, "secret-token-never-logged"))

    monkeypatch.setattr(
        account_client.urllib.request,
        "build_opener",
        lambda *handlers: seen_handlers.extend(handlers) or Opener(),
    )
    monkeypatch.setattr(account_client, "log_action", lambda event, **kw: actions.append((event, kw)))

    with pytest.raises(account_client.AccountError) as exc_info:
        account_client._http("POST", "https://account.openfocus.top/v1/auth/exchange",
                             body={"code": "secret"}, token="top-secret")

    assert exc_info.value.category == "network"
    assert any(isinstance(h, urllib.request.HTTPSHandler) for h in seen_handlers)
    assert actions == [("account_network_error", {"reason": "tls"})]


def test_all_other_server_clients_attach_https_context(monkeypatch, tmp_path):
    monkeypatch.setattr(tls.urllib.request, "getproxies", lambda: {})
    report_handlers = []
    monkeypatch.setattr(
        report_client.urllib.request,
        "build_opener",
        lambda *handlers: report_handlers.extend(handlers) or SimpleNamespace(),
    )
    report_client.ReportClient(tmp_path)
    assert any(isinstance(h, urllib.request.HTTPSHandler) for h in report_handlers)

    inference_pack._opener.cache_clear()
    pack_handlers = []
    monkeypatch.setattr(
        inference_pack,
        "build_opener",
        lambda *handlers: pack_handlers.extend(handlers) or SimpleNamespace(),
    )
    inference_pack._opener()
    inference_pack._opener.cache_clear()
    assert any(isinstance(h, urllib.request.HTTPSHandler) for h in pack_handlers)

    class FakeReply:
        status = 204

        def read(self, size=-1):
            return b'{"ok": true}'

        def __enter__(self):
            return self

        def __exit__(self, *args):
            return False

    community_handlers = []
    monkeypatch.setattr(
        _community_download,
        "build_opener",
        lambda *handlers: community_handlers.extend(handlers) or SimpleNamespace(
            open=lambda request, timeout: FakeReply(),
        ),
    )
    monkeypatch.setattr(_community_download, "monotonic", lambda: 0.0)
    fetch = _community_download._Fetch("https://account.openfocus.top/v1/qr/wechat-group", "image/png", 1024, 1.0)
    fetch.run()
    assert fetch.status == 204
    assert any(isinstance(h, urllib.request.HTTPSHandler) for h in community_handlers)

    contexts = []

    def fake_stdlib_urlopen(request, timeout=None, context=None):
        contexts.append(context)
        return FakeReply()

    monkeypatch.setattr(tls, "_STDLIB_URLOPEN", fake_stdlib_urlopen)
    monkeypatch.setattr(updater.urllib.request, "urlopen", fake_stdlib_urlopen)
    monkeypatch.setattr(usage_analytics.urllib.request, "urlopen", fake_stdlib_urlopen)

    assert updater._api_get("https://openfocus.top/api/updates") == {"ok": True}
    assert usage_analytics._send({"installation_id": "1", "version": "2.0.0", "platform": "macos"}) is True
    assert len(contexts) == 2 and all(isinstance(c, ssl.SSLContext) for c in contexts)


def test_hook_utils_collects_certifi_bundle_and_tls_module(monkeypatch):
    import sys
    import types

    data_calls = []
    meta_calls = []
    hooks_mod = types.ModuleType("PyInstaller.utils.hooks")
    hooks_mod.collect_dynamic_libs = lambda pkg: []
    hooks_mod.collect_data_files = lambda pkg: data_calls.append(pkg) or (
        [(certifi.where(), "certifi")] if pkg == "certifi" else []
    )
    hooks_mod.copy_metadata = lambda dist: meta_calls.append(dist) or []
    pyinstaller_pkg = types.ModuleType("PyInstaller")
    utils_pkg = types.ModuleType("PyInstaller.utils")
    pyinstaller_pkg.utils = utils_pkg
    utils_pkg.hooks = hooks_mod
    monkeypatch.setitem(sys.modules, "PyInstaller", pyinstaller_pkg)
    monkeypatch.setitem(sys.modules, "PyInstaller.utils", utils_pkg)
    monkeypatch.setitem(sys.modules, "PyInstaller.utils.hooks", hooks_mod)

    hook_path = Path(__file__).resolve().parents[1] / "hooks" / "hook-utils.py"
    ns = runpy.run_path(str(hook_path))
    assert "certifi" in data_calls
    assert "certifi" in ns["hiddenimports"]
    assert "utils.tls" in ns["hiddenimports"]
    assert any(Path(src).name == "cacert.pem" and "certifi" in dest for src, dest in ns["datas"])


def test_verify_ca_bundle_checks_bundle_and_macos_contents(tmp_path):
    from tools.verify_frozen_resources import verify_ca_bundle

    flat = tmp_path / "flat"
    flat.mkdir()
    assert verify_ca_bundle(flat) == ["missing certifi/cacert.pem"]
    (flat / "certifi").mkdir()
    (flat / "certifi" / "cacert.pem").write_text("ca", encoding="utf-8")
    assert verify_ca_bundle(flat) == []

    app_contents = tmp_path / "OpenFocus.app" / "Contents"
    resources = app_contents / "Resources"
    frameworks_ca = app_contents / "Frameworks" / "certifi"
    resources.mkdir(parents=True)
    frameworks_ca.mkdir(parents=True)
    (frameworks_ca / "cacert.pem").write_text("ca", encoding="utf-8")
    assert verify_ca_bundle(resources) == []


@pytest.mark.parametrize('settings,bypass,proxy', [
    ({'https': 'http://127.0.0.1:8080'}, False, '127.0.0.1:8080'),
    ({'https': '127.0.0.1:8080'}, False, '127.0.0.1:8080'),
    ({'all': 'http://127.0.0.1:8080'}, False, '127.0.0.1:8080'),
    ({'https': 'http://127.0.0.1:8080', 'all': 'socks5://127.0.0.1:1080'}, False, '127.0.0.1:8080'),
    ({'https': 'socks5://127.0.0.1:1080'}, True, 'openfocus.top'),
    ({'https': 'socks5h://127.0.0.1:1080'}, False, None),
    ({'all': 'socks5://127.0.0.1:1080'}, False, None),
    ({'socks': '127.0.0.1:1080'}, False, None),
])
def test_proxy_handler_routes_or_rejects_without_direct_fallback(monkeypatch, settings, bypass, proxy):
    connected = []

    def connect(self, request):
        connected.append(request.host)
        return SimpleNamespace(code=200, msg='OK', info=lambda: {})

    monkeypatch.setattr(urllib.request, 'getproxies', lambda: settings)
    monkeypatch.setattr(urllib.request, 'proxy_bypass', lambda host: bypass)
    monkeypatch.setattr(urllib.request.HTTPSHandler, 'https_open', connect)
    opener = urllib.request.build_opener(*tls.https_handlers())
    request = urllib.request.Request('https://openfocus.top/api/latest')

    if proxy is None:
        with pytest.raises(urllib.error.URLError, match='Unsupported proxy'):
            opener.open(request, timeout=5)
        assert connected == []
    else:
        opener.open(request, timeout=5)
        assert connected == [proxy]


def test_stdlib_open_url_rejects_all_proxy_without_connecting(monkeypatch):
    def forbidden(*args, **kwargs):
        raise AssertionError('A rejected proxy route must never open a connection')

    monkeypatch.setattr(tls, '_STDLIB_URLOPEN', forbidden)
    monkeypatch.setattr(urllib.request, 'getproxies', lambda: {'all': 'socks5://127.0.0.1:1080'})
    monkeypatch.setattr(urllib.request, 'proxy_bypass', lambda host: False)
    monkeypatch.setattr(urllib.request.HTTPSHandler, 'https_open', forbidden)
    with pytest.raises(urllib.error.URLError, match='Unsupported proxy'):
        tls.open_url(forbidden, urllib.request.Request('https://openfocus.top/api/latest'), timeout=5)


@pytest.mark.parametrize("replacement_succeeds", [True, False])
def test_keychain_recovers_stale_updates(monkeypatch, tmp_path, replacement_succeeds):
    import base64
    import json
    import shlex
    import subprocess

    stale_session = {"token": "old-token", "token_type": "Bearer", "expires_at": 9999999999, "user": {"id": "user"}}
    new_session = {"token": "new-token", "token_type": "Bearer", "expires_at": 9999999999, "user": {"id": "user"}}
    stale_encoded = base64.b64encode(json.dumps(stale_session, separators=(",", ":")).encode("utf-8")).decode("ascii")

    state = {"encoded": stale_encoded, "deleted": False}
    commands = []

    def fake_run(args, **kwargs):
        commands.append(args)
        if args[-1] == "-i":
            parsed = shlex.split(kwargs["input"].decode("utf-8"))
            encoded = parsed[parsed.index("-w") + 1]
            assert "new-token" not in " ".join(args)
            if state["deleted"]:
                if not replacement_succeeds and encoded != stale_encoded:
                    raise subprocess.TimeoutExpired(args, 10)
                state["encoded"] = encoded
            return SimpleNamespace(returncode=0, stdout=b"")
        if "find-generic-password" in args:
            return SimpleNamespace(returncode=0, stdout=(state["encoded"] + "\n").encode("ascii"))
        if "delete-generic-password" in args:
            state["deleted"] = True
            state["encoded"] = ""
            return SimpleNamespace(returncode=0, stdout=b"")
        raise AssertionError(f"unexpected security command: {args}")

    monkeypatch.setattr(account_client.sys, "platform", "darwin")
    monkeypatch.setattr(account_client.subprocess, "run", fake_run)
    monkeypatch.setenv("OPENFOCUS_DATA_DIR", str(tmp_path))

    store = account_client.TokenStore()
    if replacement_succeeds:
        store.save(new_session)
        assert store.load() == new_session
    else:
        with pytest.raises(account_client.AccountError, match="storage"):
            store.save(new_session)
        assert store.load() == stale_session
    assert state["deleted"] is True
    assert any("delete-generic-password" in cmd for cmd in commands)


@pytest.mark.parametrize("failure", ["write", "readback"])
def test_keychain_timeout_preserves_existing_session(monkeypatch, tmp_path, failure):
    import base64
    import json
    import subprocess

    old = {"token": "old-token", "token_type": "Bearer", "expires_at": 9999999999, "user": {"id": "user"}}
    new = {**old, "token": "new-token"}
    failed = False

    def security(args, **kwargs):
        nonlocal failed
        if args[-1] == "-i" and failure == "readback":
            return SimpleNamespace(returncode=0)
        if "find-generic-password" in args and failed:
            return SimpleNamespace(stdout=base64.b64encode(json.dumps(old).encode("utf-8")))
        assert "delete-generic-password" not in args
        failed = True
        raise subprocess.TimeoutExpired(args, 10)

    monkeypatch.setattr(account_client.sys, "platform", "darwin")
    monkeypatch.setattr(account_client.subprocess, "run", security)
    monkeypatch.setenv("OPENFOCUS_DATA_DIR", str(tmp_path))
    store = account_client.TokenStore()
    with pytest.raises(account_client.AccountError, match="storage"):
        store.save(new)
    assert store.load() == old


def test_callback_server_handles_callback_while_idle_preconnect_open():
    import threading

    first_accepted = threading.Event()

    class Listener(account_client._CallbackServer):
        def get_request(self):
            connection, address = super().get_request()
            connection.settimeout(10)
            first_accepted.set()
            return connection, address


    with Listener(("127.0.0.1", 0), account_client._CallbackHandler) as server:
        server.code = None
        server.error = None
        server.timeout = 0.2
        stop = threading.Event()

        def serve():
            while not stop.is_set() and not server.code and not server.error:
                server.handle_request()

        thread = threading.Thread(target=serve, daemon=True)
        thread.start()
        idle_preconnect = socket.create_connection(("127.0.0.1", server.server_port), timeout=2)
        try:
            assert first_accepted.wait(timeout=4)
            opener = urllib.request.build_opener(urllib.request.ProxyHandler({}))
            with opener.open(f"http://127.0.0.1:{server.server_port}/callback?code=concurrent-ok", timeout=4) as response:
                assert response.status == 200
            assert server.code == "concurrent-ok"
        finally:
            stop.set()
            idle_preconnect.close()
            thread.join(timeout=2)


def test_account_login_wraps_webbrowser_exception_as_browser_error(monkeypatch, tmp_path):
    monkeypatch.setenv("OPENFOCUS_DATA_DIR", str(tmp_path))

    class DummyListener:
        server_port = 41234

        def __init__(self, *_args):
            self.code = None
            self.error = None

        def __enter__(self):
            return self

        def __exit__(self, *_args):
            return False

    monkeypatch.setattr(account_client, "_CallbackServer", DummyListener)
    client = account_client.AccountClient()

    monkeypatch.setattr(
        account_client.webbrowser,
        "open",
        lambda *_a, **_k: (_ for _ in ()).throw(account_client.webbrowser.Error("no browser")),
    )
    with pytest.raises(account_client.AccountError) as exc_info:
        client.login("github")
    assert exc_info.value.category == "browser"

    monkeypatch.setattr(
        account_client.webbrowser,
        "open",
        lambda *_a, **_k: (_ for _ in ()).throw(OSError("spawn failed")),
    )
    with pytest.raises(account_client.AccountError) as exc_info:
        client.login("google")
    assert exc_info.value.category == "browser"


def test_account_terms_retries_once_on_transient_error_and_not_on_404(monkeypatch, tmp_path):
    monkeypatch.setenv("OPENFOCUS_DATA_DIR", str(tmp_path))
    valid_terms = {
        "version": "2026-11-11",
        "url": "https://account.openfocus.top/terms",
        "draft": False,
        "required": True,
    }
    responses = [account_client.AccountError("network"), valid_terms]
    calls = []

    def fake_request(method, url, body=None, token=None, timeout=10):
        calls.append((method, url))
        nxt = responses.pop(0)
        if isinstance(nxt, Exception):
            raise nxt
        return nxt

    client = account_client.AccountClient(request=fake_request)
    assert client.terms() == valid_terms
    assert len(calls) == 2

    responses[:] = [account_client.AccountError("http", 503), valid_terms]
    calls.clear()
    assert client.terms() == valid_terms
    assert len(calls) == 2

    responses[:] = [account_client.AccountError("http", 404)]
    calls.clear()
    with pytest.raises(account_client.AccountError) as exc_info:
        client.terms()
    assert exc_info.value.category == "terms_unavailable"
    assert exc_info.value.status == 404
    assert len(calls) == 1


@pytest.mark.parametrize("env_var", ["REQUESTS_CA_BUNDLE", "CURL_CA_BUNDLE"])
def test_create_ssl_context_honors_common_ca_bundle_env_vars(monkeypatch, tmp_path, env_var):
    ca_file = tmp_path / "custom-bundle.pem"
    ca_file.write_text("dummy", encoding="utf-8")
    loaded = []

    class FakeContext:
        def cert_store_stats(self):
            return {"x509_ca": 0}

        def load_verify_locations(self, cafile=None, capath=None, cadata=None):
            loaded.append(cafile)

    for key in ("SSL_CERT_FILE", "SSL_CERT_DIR", "REQUESTS_CA_BUNDLE", "CURL_CA_BUNDLE"):
        monkeypatch.delenv(key, raising=False)
    monkeypatch.setenv(env_var, str(ca_file))
    monkeypatch.setattr(ssl, "create_default_context", lambda: FakeContext())

    tls.create_ssl_context()
    assert loaded == [str(ca_file)]


def test_gallery_media_fetch_uses_tls_open_url(monkeypatch):
    from controllers.gallery_controller import GalleryController

    class FakeReply:
        def read(self, size=-1):
            return b"media-bytes"

        def __enter__(self):
            return self

        def __exit__(self, *args):
            return False

    contexts = []

    def fake_stdlib_urlopen(request, timeout=None, context=None):
        contexts.append(context)
        return FakeReply()

    monkeypatch.setattr(tls, "_STDLIB_URLOPEN", fake_stdlib_urlopen)
    monkeypatch.setattr(urllib.request, "urlopen", fake_stdlib_urlopen)

    data = GalleryController._default_fetch_media("https://account.openfocus.top/gallery/sample.webp")
    assert data == b"media-bytes"
    assert len(contexts) == 1 and isinstance(contexts[0], ssl.SSLContext)


def test_account_tls_error_preserves_reason_and_maps_friendly_message(monkeypatch):
    from dialogs.account import AccountDialog
    from locales import trans

    class Opener:
        def open(self, request, timeout=None):
            raise urllib.error.URLError(ssl.SSLCertVerificationError(1, "unable to get local issuer"))

    monkeypatch.setattr(
        account_client.urllib.request,
        "build_opener",
        lambda *_handlers: Opener(),
    )
    with pytest.raises(account_client.AccountError) as exc_info:
        account_client._http("GET", "https://account.openfocus.top/v1/terms")

    assert exc_info.value.category == "network"
    assert exc_info.value.reason == "tls"
    assert not account_client._retryable_login_request(exc_info.value)
    assert AccountDialog._error_text(exc_info.value) == trans.t("account_tls_error")


def test_create_ssl_context_builds_once_under_concurrent_calls(monkeypatch):
    import threading
    import time

    tls.clear_ssl_context_cache()
    monkeypatch.delenv("SSL_CERT_FILE", raising=False)
    monkeypatch.delenv("SSL_CERT_DIR", raising=False)
    monkeypatch.delenv("REQUESTS_CA_BUNDLE", raising=False)
    monkeypatch.delenv("CURL_CA_BUNDLE", raising=False)

    builds = 0
    sentinel = object()
    barrier = threading.Barrier(4)

    def slow_build():
        nonlocal builds
        builds += 1
        time.sleep(0.05)
        return sentinel

    monkeypatch.setattr(tls, "_build_ssl_context", slow_build)
    results = []
    errors = []

    def worker():
        try:
            barrier.wait(timeout=2.0)
            results.append(tls.create_ssl_context())
        except BaseException as exc:  # pragma: no cover - surfaced by assertion
            errors.append(exc)

    threads = [threading.Thread(target=worker) for _ in range(4)]
    try:
        for t in threads:
            t.start()
        for t in threads:
            t.join(timeout=5.0)
    finally:
        tls.clear_ssl_context_cache()
    assert not errors
    assert builds == 1
    assert len(results) == 4 and all(item is sentinel for item in results)


def _dual_stack_infos():
    return [
        (socket.AF_INET6, socket.SOCK_STREAM, 6, "", ("2606:4700:3033::6815:9cf", 443, 0, 0)),
        (socket.AF_INET6, socket.SOCK_STREAM, 6, "", ("2606:4700:3032::ac43:8307", 443, 0, 0)),
        (socket.AF_INET, socket.SOCK_STREAM, 6, "", ("104.21.9.207", 443)),
    ]


def test_dual_stack_falls_back_from_ipv6_tls_eof_to_ipv4_and_caches_preference(monkeypatch):
    tls.clear_ipv4_fallback_cache()
    attempts = []
    closed_sockets = []

    class FakeSocket:
        def __init__(self, family, socktype, proto):
            self.family = family
            self.timeouts = []
            self.peer = None
            self.closed = False

        def settimeout(self, value):
            self.timeouts.append(value)

        def setsockopt(self, level, optname, value):
            pass

        def connect(self, sockaddr):
            self.peer = sockaddr

        def close(self):
            self.closed = True
            closed_sockets.append(self)

    class FakeContext:
        def wrap_socket(self, sock, server_hostname=None):
            assert server_hostname == "openfocus.top"
            attempts.append((sock.family, sock.peer, list(sock.timeouts)))
            if sock.family == socket.AF_INET6:
                raise ssl.SSLEOFError(8, "EOF occurred in violation of protocol")
            return sock

    monkeypatch.setattr(socket, "getaddrinfo", lambda *a, **k: _dual_stack_infos())
    monkeypatch.setattr(socket, "socket", FakeSocket)
    try:
        conn1 = tls._DualStackHTTPSConnection("openfocus.top", 443, timeout=10.0, context=FakeContext())
        conn1.connect()
        assert [a[0] for a in attempts] == [socket.AF_INET6, socket.AF_INET]
        assert attempts[0][2] == [tls._IPV6_PROBE_TIMEOUT_S]
        assert conn1.sock.timeouts[-1] == 10.0
        assert len(closed_sockets) == 1 and closed_sockets[0].family == socket.AF_INET6

        attempts.clear()
        conn2 = tls._DualStackHTTPSConnection("openfocus.top", 443, timeout=10.0, context=FakeContext())
        conn2.connect()
        assert [a[0] for a in attempts] == [socket.AF_INET]
    finally:
        tls.clear_ipv4_fallback_cache()


def test_dual_stack_does_not_fallback_on_cert_verification_error(monkeypatch):
    tls.clear_ipv4_fallback_cache()
    attempts = []
    closed = []

    class FakeSocket:
        def __init__(self, family, socktype, proto):
            self.family = family

        def settimeout(self, value):
            pass

        def setsockopt(self, level, optname, value):
            pass

        def connect(self, sockaddr):
            pass

        def close(self):
            closed.append(self.family)

    class FakeContext:
        def wrap_socket(self, sock, server_hostname=None):
            attempts.append(sock.family)
            raise ssl.SSLCertVerificationError(1, "unable to get local issuer")

    monkeypatch.setattr(socket, "getaddrinfo", lambda *a, **k: _dual_stack_infos())
    monkeypatch.setattr(socket, "socket", FakeSocket)
    try:
        conn = tls._DualStackHTTPSConnection("openfocus.top", 443, timeout=10.0, context=FakeContext())
        with pytest.raises(ssl.SSLCertVerificationError):
            conn.connect()
        assert attempts == [socket.AF_INET6]
        assert closed == [socket.AF_INET6]
        assert not tls._prefer_ipv4("openfocus.top", 443)
    finally:
        tls.clear_ipv4_fallback_cache()


def test_dual_stack_cached_ipv4_falls_back_to_ipv6_and_clears_cache(monkeypatch):
    tls.clear_ipv4_fallback_cache()
    tls._remember_ipv4_fallback("openfocus.top", 443)
    attempts = []

    class FakeSocket:
        def __init__(self, family, socktype, proto):
            self.family = family

        def settimeout(self, value):
            pass

        def setsockopt(self, level, optname, value):
            pass

        def connect(self, sockaddr):
            attempts.append(self.family)
            if self.family == socket.AF_INET:
                raise ConnectionRefusedError("ipv4 down")

        def close(self):
            pass

    class FakeContext:
        def wrap_socket(self, sock, server_hostname=None):
            return sock

    monkeypatch.setattr(socket, "getaddrinfo", lambda *a, **k: _dual_stack_infos())
    monkeypatch.setattr(socket, "socket", FakeSocket)
    try:
        conn = tls._DualStackHTTPSConnection("openfocus.top", 443, timeout=5.0, context=FakeContext())
        conn.connect()
        assert attempts == [socket.AF_INET, socket.AF_INET6]
        assert conn.sock.family == socket.AF_INET6
        assert not tls._prefer_ipv4("openfocus.top", 443)
    finally:
        tls.clear_ipv4_fallback_cache()


def test_dual_stack_stops_retrying_when_timeout_budget_exhausted(monkeypatch):
    tls.clear_ipv4_fallback_cache()
    clock = [100.0]
    attempts = []

    class FakeSocket:
        def __init__(self, family, socktype, proto):
            self.family = family

        def settimeout(self, value):
            pass

        def setsockopt(self, level, optname, value):
            pass

        def connect(self, sockaddr):
            attempts.append(self.family)
            clock[0] += 6.0
            raise TimeoutError("timed out")

        def close(self):
            pass

    monkeypatch.setattr(socket, "getaddrinfo", lambda *a, **k: _dual_stack_infos())
    monkeypatch.setattr(socket, "socket", FakeSocket)
    monkeypatch.setattr(tls.time, "monotonic", lambda: clock[0])
    try:
        conn = tls._DualStackHTTPSConnection("openfocus.top", 443, timeout=5.0, context=SimpleNamespace())
        with pytest.raises(TimeoutError):
            conn.connect()
        assert attempts == [socket.AF_INET6]
    finally:
        tls.clear_ipv4_fallback_cache()


def test_open_url_with_real_stdlib_urlopen_uses_dual_stack_https_handler(monkeypatch):
    seen_handlers = []

    class FakeOpener:
        def open(self, request, timeout=None):
            return SimpleNamespace(status=200)

    monkeypatch.setattr(urllib.request, "getproxies", lambda: {})
    monkeypatch.setattr(
        urllib.request,
        "build_opener",
        lambda *handlers: seen_handlers.extend(handlers) or FakeOpener(),
    )
    req = urllib.request.Request("https://openfocus.top/api/updates")
    resp = tls.open_url(tls._REAL_STDLIB_URLOPEN, req, timeout=5)
    assert resp.status == 200
    assert any(isinstance(h, tls._DualStackHTTPSHandler) for h in seen_handlers)
    assert any(isinstance(h, tls._HTTPProxyHandler) for h in seen_handlers)
