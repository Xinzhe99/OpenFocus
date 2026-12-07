"""Isolated account security and session tests; no external network is used."""
import base64
import hashlib
import io
import json
import logging
import os
import sys
import threading
import urllib.error
from http.client import IncompleteRead
from concurrent.futures import ThreadPoolExecutor
from contextlib import nullcontext
from types import SimpleNamespace

import pytest

from utils import account_client as account, app_paths


def session(token="private-token", expiry=9999999999):
    return {"token": token, "token_type": "Bearer", "expires_at": expiry,
            "user": {"id": "user"}}


class MemoryStore:
    def __init__(self, value=None):
        self.value = value

    def load(self):
        return self.value

    def save(self, value):
        self.value = dict(value)

    def clear(self):
        self.value = None


def test_pkce_s256():
    verifier, challenge = account.pkce_pair()
    assert 43 <= len(verifier) <= 128
    assert set(verifier) <= set("abcdefghijklmnopqrstuvwxyzABCDEFGHIJKLMNOPQRSTUVWXYZ0123456789-._~")
    assert challenge == base64.urlsafe_b64encode(hashlib.sha256(verifier.encode()).digest()).rstrip(b"=").decode()


def test_file_store_round_trip_and_permissions(tmp_path):
    store = account.TokenStore(tmp_path / "private" / "session")
    store.save(session())
    assert store.load() == session()
    if os.name != "nt":
        assert store.path.stat().st_mode & 0o077 == 0
    store.clear()
    assert store.load() is None


def test_store_rejects_corrupt_session(tmp_path):
    store = account.TokenStore(tmp_path / "session")
    store.path.write_text('{"token": "secret", "expires_at": NaN}')
    assert store.load() is None
    with pytest.raises(account.AccountError):
        store.save(session("bad\ntoken"))


def test_default_store_uses_data_directory_override(monkeypatch, tmp_path):
    monkeypatch.setenv("OPENFOCUS_DATA_DIR", str(tmp_path / "profile"))
    assert account.TokenStore().path == tmp_path / "profile" / "account-session"


def test_macos_keychain_sessions_are_isolated_by_data_directory(monkeypatch, tmp_path):
    import shlex
    from types import SimpleNamespace

    entries = {}
    def security(args, **kwargs):
        if args[-1] == "-i":
            command = shlex.split(kwargs["input"].decode())
            entries[command[command.index("-a") + 1]] = command[command.index("-w") + 1].encode()
            assert "private-token" not in " ".join(args)
            return SimpleNamespace(returncode=0, stdout=b"")
        key = args[args.index("-a") + 1]
        if "find-generic-password" in args:
            return SimpleNamespace(returncode=0, stdout=entries.get(key, b""))
        entries.pop(key, None)
        return SimpleNamespace(returncode=0, stdout=b"")

    monkeypatch.setattr(account.sys, "platform", "darwin")
    monkeypatch.setattr(account.subprocess, "run", security)
    monkeypatch.setenv("OPENFOCUS_DATA_DIR", str(tmp_path / "first"))
    first = account.TokenStore()
    first.save(session())
    monkeypatch.setenv("OPENFOCUS_DATA_DIR", str(tmp_path / "second"))
    second = account.TokenStore()
    assert second.load() is None
    second.save(session("second-token"))
    first.clear()
    assert second.load() == session("second-token")
    assert first._keychain_account != second._keychain_account


class FakeSocket:
    def __init__(self, request):
        self.input = io.BytesIO(request)
        self.output = io.BytesIO()

    def makefile(self, mode, *args, **kwargs):
        return self.input if "r" in mode else self.output

    def sendall(self, data):
        self.output.write(data)


class FakeServer:
    server_port = 41234
    code = None
    error = None

    def __init__(self):
        self.result_lock = threading.Lock()


def callback(path, host="127.0.0.1:41234", expected_state=None, language=None, *, server=None):
    sock = FakeSocket(("GET " + path + " HTTP/1.1\r\nHost: " + host + "\r\n\r\n").encode())
    server = FakeServer() if server is None else server
    server.language = language
    if expected_state is not None:
        server.expected_state = expected_state
    account._CallbackHandler(sock, ("127.0.0.1", 1234), server)
    return server.code, sock.output.getvalue(), server.error


def test_callback_only_accepts_exact_path_host_and_single_code(caplog):
    with caplog.at_level(logging.DEBUG):
        assert callback("/callback?code=exchange-secret")[0] == "exchange-secret"
        assert callback("/other?code=exchange-secret")[0] is None
        assert callback("/callback?code=a&code=b")[0] is None
        assert callback("/callback?code=a", "evil.example")[0] is None
    assert "exchange-secret" not in caplog.text


def test_callback_keeps_first_result_when_browser_repeats_request():
    server = FakeServer()
    code, response, error = callback("/callback?code=first", server=server)
    assert code == "first" and error is None and response.startswith(b"HTTP/1.0 200 ")
    code, response, error = callback("/callback?error=sign_in_cancelled", server=server)
    assert code == "first" and error is None and response.startswith(b"HTTP/1.0 409 ")


def test_loopback_callback_does_not_require_reverse_dns(monkeypatch):
    import socket
    import urllib.request

    def unavailable_dns(*_args):
        raise AssertionError('loopback login must not use reverse DNS')
    monkeypatch.setattr(socket, 'getfqdn', unavailable_dns)
    with account._CallbackServer(('127.0.0.1', 0), account._CallbackHandler) as server:
        server.code = None
        server.error = None
        server.timeout = 2
        thread = threading.Thread(target=server.handle_request, daemon=True)
        thread.start()
        with urllib.request.urlopen(f'http://127.0.0.1:{server.server_port}/callback?code=example', timeout=2) as response:
            assert response.status == 200
        thread.join(2)
        assert server.code == 'example'


class DummyListener:
    server_port = 41234
    def __init__(self, *args):
        self.code = None
    def __enter__(self):
        return self
    def __exit__(self, *args):
        pass
    def handle_request(self):
        pass


def test_login_cancellation_and_timeout_stay_anonymous(monkeypatch):
    monkeypatch.setattr(account, "_CallbackServer", DummyListener)
    monkeypatch.setattr(account.webbrowser, "open", lambda url: True)
    client = account.AccountClient(store=MemoryStore())
    cancel = threading.Event()
    cancel.set()
    with pytest.raises(account.AccountError, match="cancelled"):
        client.login("github", cancel=cancel)
    with pytest.raises(account.AccountError, match="timeout"):
        client.login("google", timeout=0.001)
    assert client.token() is None


def test_login_exchange_uses_pkce_and_does_not_log_secrets(monkeypatch, caplog):
    class Listener(DummyListener):
        def handle_request(self):
            self.code = "exchange-secret"
    monkeypatch.setattr(account, "_CallbackServer", Listener)
    monkeypatch.setattr(account.webbrowser, "open", lambda url: True)
    calls = []
    def request(method, url, body=None, token=None, timeout=None):
        calls.append((url, body))
        return session()
    store = MemoryStore()
    client = account.AccountClient(store=store, request=request)
    with caplog.at_level(logging.DEBUG):
        assert client.login("github") == {"id": "user"}
    assert calls[0][0].endswith("/v1/auth/exchange")
    assert calls[0][1]["code"] == "exchange-secret"
    assert 43 <= len(calls[0][1]["code_verifier"]) <= 128
    assert store.value == session()
    assert "exchange-secret" not in caplog.text
    assert "private-token" not in caplog.text


def test_switching_login_discards_inflight_exchange(monkeypatch):
    class Listener(DummyListener):
        def handle_request(self):
            self.code = 'exchange-secret'

    monkeypatch.setattr(account, '_CallbackServer', Listener)
    monkeypatch.setattr(account.webbrowser, 'open', lambda url: True)
    entered, release = threading.Event(), threading.Event()
    first_cancel = threading.Event()
    calls = []

    def request(method, url, body=None, token=None, timeout=None):
        calls.append(url)
        if len(calls) == 1:
            entered.set()
            assert release.wait(5)
            return session('obsolete-token')
        return session('current-token')

    store = MemoryStore()
    client = account.AccountClient(store=store, request=request,
                                   device_id='test-device-123', device_name='Test PC')
    with ThreadPoolExecutor(max_workers=2) as pool:
        first = pool.submit(client.login, 'github', cancel=first_cancel)
        try:
            assert entered.wait(5)
            first_cancel.set()
            assert client.login('google', cancel=threading.Event()) == {'id': 'user'}
            release.set()
            with pytest.raises(account.AccountError, match='cancelled'):
                first.result(timeout=5)
        finally:
            release.set()
    assert store.value == session('current-token')


def test_unauthorized_me_clears_persisted_token():
    store = MemoryStore(session())
    def request(*args, **kwargs):
        raise account.AccountError("http", 401)
    client = account.AccountClient(store=store, request=request)
    with pytest.raises(account.AccountError) as exc:
        client.me()
    assert exc.value.status == 401
    assert client.token() is None and store.value is None


def test_refresh_is_single_flight_and_rotates():
    store = MemoryStore(session())
    entered = threading.Event()
    release = threading.Event()
    calls = []
    def request(method, url, body=None, token=None, timeout=None):
        calls.append(token)
        entered.set()
        assert release.wait(5)
        return session("rotated-token")
    client = account.AccountClient(store=store, request=request)
    waiting = threading.Event()
    class ObservedCondition(threading.Condition):
        def wait(self, timeout=None):
            waiting.set()
            return super().wait(timeout)
    client._condition = ObservedCondition(threading.RLock())
    with ThreadPoolExecutor(max_workers=2) as pool:
        first = pool.submit(client.refresh)
        assert entered.wait(5)
        second = pool.submit(client.refresh)
        assert waiting.wait(5)
        with client._condition:
            assert client._refreshing
        release.set()
        assert first.result() and second.result()
    assert calls == ["private-token"]
    assert client.token() == "rotated-token"
    assert store.value["token"] == "rotated-token"


def test_logout_revokes_the_token_rotated_by_inflight_refresh():
    entered, release = threading.Event(), threading.Event()
    calls = []
    def request(method, url, body=None, token=None, timeout=None):
        calls.append((url.rsplit('/', 1)[-1], token))
        if url.endswith('/refresh'):
            entered.set()
            assert release.wait(5)
            return session('rotated')
        return {'ok': True}
    store = MemoryStore(session())
    client = account.AccountClient(store=store, request=request)
    waiting = threading.Event()
    class ObservedCondition(threading.Condition):
        def wait(self, timeout=None):
            waiting.set()
            return super().wait(timeout)
    client._condition = ObservedCondition(threading.RLock())
    with ThreadPoolExecutor(max_workers=2) as pool:
        refresh = pool.submit(client.refresh)
        assert entered.wait(5)
        logout = pool.submit(client.logout)
        assert waiting.wait(5)
        release.set()
        assert refresh.result()
        logout.result()
    assert calls == [('refresh', 'private-token'), ('logout', 'rotated')]
    assert store.value is None and client.token() is None


def test_token_for_account_does_not_switch_owner_during_refresh():
    entered, release = threading.Event(), threading.Event()
    def request(method, url, body=None, token=None, timeout=None):
        entered.set()
        assert release.wait(5)
        return session('rotated')
    client = account.AccountClient(store=MemoryStore(session(expiry=100)), request=request, clock=lambda: 1)
    with ThreadPoolExecutor(max_workers=1) as pool:
        future = pool.submit(client.token, expected_owner='user')
        assert entered.wait(5)
        replacement = session('other-token')
        replacement['user'] = {'id': 'other'}
        with client._condition:
            client._replace(replacement)
        release.set()
        assert future.result() is None


def test_session_refreshes_before_expiration():
    calls = []
    def request(method, url, body=None, token=None, timeout=None):
        calls.append(token)
        return session('rotated')
    client = account.AccountClient(store=MemoryStore(session(expiry=100000)), request=request, clock=lambda: 50000)
    assert client.token() == 'rotated'
    assert calls == ['private-token']


def test_expired_session_refreshes_and_delete_clears():
    store = MemoryStore(session(expiry=1))
    calls = []
    def request(method, url, body=None, token=None, timeout=None):
        calls.append((method, url, token))
        return session("new") if url.endswith("/refresh") else {"ok": True}
    client = account.AccountClient(store=store, request=request, clock=lambda: 2)
    assert client.token() == "new"
    assert client.delete_account()
    assert [call[0] for call in calls] == ["POST", "DELETE"]
    assert store.value is None


def test_malformed_and_http_errors_do_not_disclose_response(monkeypatch):
    class Opener:
        def open(self, request, timeout):
            raise urllib.error.HTTPError(request.full_url, 429, "token in server message", {"Retry-After": "12"}, io.BytesIO(b"private-token"))
    monkeypatch.setattr(account.urllib.request, "build_opener", lambda *args: Opener())
    with pytest.raises(account.AccountError) as exc:
        account._http("GET", "https://account.example/v1/me", token="private-token")
    assert (exc.value.status, exc.value.retry_after) == (429, 12)
    assert "private-token" not in str(exc.value)
    client = account.AccountClient(store=MemoryStore(session()), request=lambda *a, **kw: [])
    with pytest.raises(account.AccountError, match="invalid_response"):
        client.me()


def test_construction_never_requests_network():
    def forbidden(*args, **kwargs):
        pytest.fail("constructor requested network")
    client = account.AccountClient(store=MemoryStore(session()), request=forbidden)
    assert client.token() == "private-token"


def test_delete_failure_keeps_session_and_logout_failure_clears_it():
    store = MemoryStore(session())
    def request(*args, **kwargs):
        raise account.AccountError("network")
    client = account.AccountClient(store=store, request=request)
    with pytest.raises(account.AccountError):
        client.delete_account()
    assert store.value == session()
    with pytest.raises(account.AccountError):
        client.logout()
    assert store.value is None


class FailingClearStore(MemoryStore):
    def __init__(self, value):
        super().__init__(value)
        self.fail = True

    def clear(self):
        if self.fail:
            raise account.AccountError('storage')
        super().clear()


@pytest.mark.parametrize('remote_failure', [None, 'network'])
def test_logout_storage_failure_revokes_and_allows_cleanup_retry(remote_failure):
    store = FailingClearStore(session())
    calls = []
    def request(method, url, body=None, token=None, timeout=None):
        calls.append((url.rsplit('/', 1)[-1], token))
        if remote_failure:
            raise account.AccountError(remote_failure)
        return {'ok': True}
    client = account.AccountClient(store=store, request=request)
    with pytest.raises(account.AccountError) as exc:
        client.logout()
    assert exc.value.category == 'storage' and 'private-token' not in str(exc.value)
    assert calls == [('logout', 'private-token')]
    assert client.logout_cleanup_pending and store.value == session()
    assert not client.is_signed_in() and client.current_user() is None
    assert client.token() is None and client.refresh() is False and client.me() is None
    with pytest.raises(account.AccountError, match='storage'):
        client.login_with_browser()
    assert account.AccountClient(store=store).is_signed_in()
    store.fail = False
    if remote_failure:
        with pytest.raises(account.AccountError, match='network'):
            client.logout()
        assert len(calls) == 2
    else:
        client.logout()
        assert len(calls) == 1
    assert not client.logout_cleanup_pending and store.value is None
    assert not account.AccountClient(store=store).is_signed_in()


@pytest.mark.parametrize('failure,status', [('network', None), ('http', 401)])
def test_logout_remote_failure_still_removes_local_credentials(failure, status):
    store = MemoryStore(session())
    def request(*args, **kwargs):
        raise account.AccountError(failure, status)
    client = account.AccountClient(store=store, request=request)
    with pytest.raises(account.AccountError):
        client.logout()
    assert client.token() is None and not client.logout_cleanup_pending
    assert store.value is None and not account.AccountClient(store=store).is_signed_in()


@pytest.mark.parametrize('operation,status', [('me', 401), ('me', 403), ('refresh', 401), ('delete_account', None)])
def test_invalidated_session_stays_inaccessible_when_storage_fails(operation, status):
    store = FailingClearStore(session())
    def request(*args, **kwargs):
        if status:
            raise account.AccountError('http', status)
        return {'ok': True}
    client = account.AccountClient(store=store, request=request)
    with pytest.raises(account.AccountError, match='storage'):
        getattr(client, operation)()
    assert client.logout_cleanup_pending and client.token() is None
    assert client.refresh() is False and client.me() is None
    store.fail = False
    client.logout()
    assert not client.logout_cleanup_pending and store.value is None


def test_refresh_storage_failure_notifies_waiters():
    entered, release, waiting = threading.Event(), threading.Event(), threading.Event()
    store = FailingClearStore(session())
    def request(*args, **kwargs):
        entered.set()
        assert release.wait(5)
        raise account.AccountError('http', 401)
    client = account.AccountClient(store=store, request=request)
    class ObservedCondition(threading.Condition):
        def wait(self, timeout=None):
            waiting.set()
            return super().wait(timeout)
    client._condition = ObservedCondition(threading.RLock())
    with ThreadPoolExecutor(max_workers=2) as pool:
        first = pool.submit(client.refresh)
        assert entered.wait(5)
        second = pool.submit(client.refresh)
        assert waiting.wait(5)
        release.set()
        for future in (first, second):
            with pytest.raises(account.AccountError, match='storage'):
                future.result(timeout=5)
    assert client.token() is None and client.logout_cleanup_pending


def test_malformed_refresh_does_not_replace_token():
    store = MemoryStore(session())
    client = account.AccountClient(store=store, request=lambda *a, **kw: {"token": "replacement", "expires_at": True})
    with pytest.raises(account.AccountError, match="invalid_response"):
        client.refresh()
    assert store.value == session()


def test_local_user_snapshot_is_detached_and_never_requests_network():
    saved = session()
    saved["user"]["details"] = {"name": "Original"}
    def forbidden(*args, **kwargs):
        pytest.fail("local state requested network")
    client = account.AccountClient(store=MemoryStore(saved), request=forbidden)
    saved["user"]["details"]["name"] = "External"
    user = client.current_user()
    user["details"]["name"] = "Changed"
    assert client.current_user()["details"]["name"] == "Original"
    assert client.is_signed_in()
    assert not account.AccountClient(store=MemoryStore()).is_signed_in()


@pytest.mark.parametrize("provider,terms", [("github", "2026-01"), ("google", None)])
def test_optional_terms_are_forwarded(monkeypatch, provider, terms):
    class Listener(DummyListener):
        def handle_request(self):
            self.code = "exchange"
    monkeypatch.setattr(account, "_CallbackServer", Listener)
    opened = []
    monkeypatch.setattr(account.webbrowser, "open", lambda url: opened.append(url) or True)
    client = account.AccountClient(store=MemoryStore(), request=lambda *args, **kwargs: session())
    client.login(provider, terms_version=terms, language="zh")
    from urllib.parse import parse_qs, urlsplit
    query = parse_qs(urlsplit(opened[0]).query)
    assert query.get("terms_version") == ([terms] if terms else None)
    assert query["lang"] == ["zh"]


def test_callback_accepts_only_known_terms_errors():
    assert callback("/callback?error=terms_required")[2] == "terms_required"
    assert callback("/callback?error=invalid_terms_version")[2] == "invalid_terms_version"
    assert callback("/callback?error=verified_email_required")[2] == "verified_email_required"
    assert callback("/callback?error=email_required")[2] == "email_required"
    assert callback("/callback?error=account_disabled")[2] == "account_disabled"
    assert callback("/callback?error=sign_in_cancelled")[2] == "sign_in_cancelled"
    assert callback("/callback?error=sign_in_expired")[2] == "sign_in_expired"
    assert callback("/callback?error=provider-secret")[2] == "provider_error"
    assert callback("/callback?error=terms_required&code=secret")[2] == "provider_error"


@pytest.mark.parametrize("error", ["terms_required", "invalid_terms_version", "verified_email_required", "email_required", "account_disabled", "sign_in_cancelled", "sign_in_expired", "provider_error"])
def test_login_surfaces_safe_callback_error_without_exchange(monkeypatch, error):
    class Listener(DummyListener):
        def handle_request(self):
            self.error = error
    monkeypatch.setattr(account, "_CallbackServer", Listener)
    monkeypatch.setattr(account.webbrowser, "open", lambda url: True)
    def forbidden(*args, **kwargs):
        pytest.fail("unexpected exchange")
    client = account.AccountClient(store=MemoryStore(), request=forbidden)
    with pytest.raises(account.AccountError) as exc:
        client.login("github")
    assert exc.value.category == error
    assert not client.is_signed_in()


def test_disabled_login_clears_existing_session(monkeypatch):
    class Listener(DummyListener):
        def handle_request(self):
            self.error = "account_disabled"
    monkeypatch.setattr(account, "_CallbackServer", Listener)
    monkeypatch.setattr(account.webbrowser, "open", lambda url: True)
    store = MemoryStore(session())
    client = account.AccountClient(store=store)
    with pytest.raises(account.AccountError, match="account_disabled"):
        client.login("github")
    assert not client.is_signed_in()
    assert store.value is None


def test_disabled_email_prepare_clears_existing_session():
    def request(method, url, **kwargs):
        assert url.endswith("/email/prepare")
        raise account.AccountError("account_disabled", 403)
    store = MemoryStore(session())
    client = account.AccountClient(store=store, request=request)
    with pytest.raises(account.AccountError, match="account_disabled"):
        client.login("email", email="user@example.test")
    assert not client.is_signed_in()
    assert store.value is None


@pytest.mark.parametrize("reconsent_required", [None, False, True])
def test_terms_returns_valid_official_metadata(reconsent_required):
    value = {"version": "2026-11-08", "url": "https://account.openfocus.top/terms", "draft": True, "required": True}
    if reconsent_required is not None:
        value["reconsent_required"] = reconsent_required
    client = account.AccountClient(store=MemoryStore(), request=lambda *a, **kw: value)
    assert client.terms() == value


@pytest.mark.parametrize("key,value", [
    ("url", "http://account.openfocus.top/terms"),
    ("url", "https://account.openfocus.top.evil.test/terms"),
    ("url", "https://account.openfocus.top@evil.test/terms"),
    ("url", "https://account.openfocus.top:444/terms"),
    ("version", "unsafe version"),
    ("version", "a" * 129),
    ("required", "true"),
    ("reconsent_required", "true"),
    ("reconsent_required", 1),
    ("reconsent_required", None),
])
def test_terms_rejects_untrusted_metadata(key, value):
    response = {"version": "2026-11-08", "url": "https://account.openfocus.top/terms", "draft": True, "required": True}
    response[key] = value
    client = account.AccountClient(store=MemoryStore(), request=lambda *a, **kw: response)
    with pytest.raises(account.AccountError, match="invalid_response"):
        client.terms()


def test_missing_terms_endpoint_has_no_fallback():
    def request(*args, **kwargs):
        raise account.AccountError("http", 404)
    with pytest.raises(account.AccountError) as exc:
        account.AccountClient(store=MemoryStore(), request=request).terms()
    assert exc.value.category == "terms_unavailable"


TERMS_VERSION = "2026-11-13"


def terms_acceptance():
    return {"ok": True, "terms": {"version": TERMS_VERSION, "accepted_at": 1234,
                                  "current_version": TERMS_VERSION, "up_to_date": True}}


def test_accept_terms_posts_exact_json_with_bearer_and_persists_acceptance(monkeypatch):
    store = MemoryStore(session())
    store.value["terms"] = {"version": "2026-11-08", "accepted_at": 1000}
    confirmed = terms_acceptance()
    calls = []

    class Opener:
        def open(self, request, timeout):
            calls.append((request.get_method(), request.full_url, request.get_header("Authorization"),
                          request.get_header("Content-type"), json.loads(request.data)))
            return io.BytesIO(json.dumps(confirmed).encode())

    monkeypatch.setattr(account.urllib.request, "build_opener", lambda *args: Opener())
    client = account.AccountClient(store=store)
    expected_session = {**store.value, "terms": confirmed["terms"]}
    for _ in range(2):
        result = client.accept_terms(TERMS_VERSION, expected_user_id="user")
        assert result == confirmed
        result["terms"]["version"] = "changed-by-caller"
        assert client.accepted_terms_version() == TERMS_VERSION
        assert store.value == expected_session
    assert calls == [("POST", account.BASE_URL + "/v1/terms/accept", "Bearer private-token",
                      "application/json", {"terms_version": TERMS_VERSION})] * 2
    assert account.AccountClient(store=store).accepted_terms_version() == TERMS_VERSION


@pytest.mark.parametrize("version", [None, 1, True, "", "x" * 129, "\n2026-11-13", "2026 11", "２０２６"])
def test_accept_terms_rejects_invalid_version_before_request(version):
    store = MemoryStore(session())
    client = account.AccountClient(store=store, request=lambda *a, **kw: pytest.fail("unexpected request"))
    with pytest.raises(ValueError, match="terms version"):
        client.accept_terms(version)
    assert store.value == session()


@pytest.mark.parametrize("saved,expected_owner,error", [
    (None, "user", "not_signed_in"),
    (session(expiry=1), "other", "cancelled"),
])
def test_accept_terms_rejects_inactive_account_before_request(saved, expected_owner, error):
    store = MemoryStore(saved)
    client = account.AccountClient(store=store, request=lambda *a, **kw: pytest.fail("unexpected request"))
    with pytest.raises(account.AccountError, match=error):
        client.accept_terms(TERMS_VERSION, expected_user_id=expected_owner)
    assert store.value == saved


@pytest.mark.parametrize("key,value", [
    ("ok", 1), ("terms", None), ("version", None), ("version", "2026-11-08"),
    ("accepted_at", None), ("accepted_at", True), ("accepted_at", "1234"),
    ("accepted_at", float("inf")), ("current_version", "2026-11-14"),
    ("up_to_date", False), ("up_to_date", 1),
])
def test_accept_terms_rejects_unconfirmed_or_malformed_response(key, value):
    response = terms_acceptance()
    target = response if key in response else response["terms"]
    target[key] = value
    saved = {**session(), "terms": {"version": "2026-11-08", "accepted_at": 1000}}
    store = MemoryStore(saved)
    client = account.AccountClient(store=store, request=lambda *a, **kw: response)
    with pytest.raises(account.AccountError, match="invalid_response"):
        client.accept_terms(TERMS_VERSION)
    assert store.value == saved
    assert client.accepted_terms_version() == "2026-11-08"


@pytest.mark.parametrize("category,status", [("invalid_terms_version", 400), ("http", 401),
                                            ("account_disabled", 403)])
def test_accept_terms_uses_authorized_error_handling(category, status):
    def request(*args, **kwargs):
        raise account.AccountError(category, status)

    store = MemoryStore(session())
    client = account.AccountClient(store=store, request=request)
    with pytest.raises(account.AccountError, match=category) as exc:
        client.accept_terms(TERMS_VERSION)
    assert exc.value.status == status
    assert store.value == (session() if status == 400 else None)
    assert client.is_signed_in() is (status == 400)


def test_accept_terms_keeps_current_session_when_local_save_fails():
    class FailingSaveStore(MemoryStore):
        def save(self, value):
            raise account.AccountError("storage")

    saved = {**session(), "terms": {"version": "2026-11-08", "accepted_at": 1000}}
    store = FailingSaveStore(saved)
    client = account.AccountClient(store=store, request=lambda *a, **kw: terms_acceptance())
    with pytest.raises(account.AccountError, match="storage"):
        client.accept_terms(TERMS_VERSION)
    assert store.value == saved
    assert client.token() == "private-token"
    assert client.accepted_terms_version() == "2026-11-08"


@pytest.mark.parametrize("replacement_owner", [None, "other", "user"])
def test_accept_terms_discards_inflight_result_for_replaced_session(replacement_owner):
    entered, release = threading.Event(), threading.Event()

    def request(method, url, body=None, token=None, timeout=None):
        if url.endswith("/logout"):
            return {"ok": True}
        assert token == "private-token"
        entered.set()
        assert release.wait(5)
        return terms_acceptance()

    store = MemoryStore(session())
    client = account.AccountClient(store=store, request=request)
    replacement = None
    with ThreadPoolExecutor(max_workers=1) as executor:
        future = executor.submit(client.accept_terms, TERMS_VERSION, expected_user_id="user")
        assert entered.wait(5)
        try:
            if replacement_owner is None:
                client.logout()
            else:
                replacement = {**session("replacement-token"), "user": {"id": replacement_owner}}
                with client._condition:
                    client._replace(replacement)
        finally:
            release.set()
        with pytest.raises(account.AccountError, match="cancelled"):
            future.result()
    assert store.value == replacement
    assert client.accepted_terms_version() is None


def test_accept_terms_does_not_post_after_session_changes_during_renewal():
    entered, release = threading.Event(), threading.Event()

    def request(method, url, body=None, token=None, timeout=None):
        assert url == account.BASE_URL + "/v1/auth/refresh"
        assert token == "private-token"
        entered.set()
        assert release.wait(5)
        return session("rotated-token")

    store = MemoryStore(session(expiry=100))
    client = account.AccountClient(store=store, request=request, clock=lambda: 1)
    replacement = session("new-session-for-same-user")
    with ThreadPoolExecutor(max_workers=1) as executor:
        future = executor.submit(client.accept_terms, TERMS_VERSION, expected_user_id="user")
        assert entered.wait(5)
        try:
            with client._condition:
                client._replace(replacement)
        finally:
            release.set()
        with pytest.raises(account.AccountError, match="cancelled"):
            future.result()
    assert store.value == replacement


@pytest.mark.parametrize("refresh_first", [False, True])
def test_accept_terms_survives_token_rotation_for_same_account(refresh_first):
    entered, release = threading.Event(), threading.Event()

    def request(method, url, body=None, token=None, timeout=None):
        accepting = url.endswith("/terms/accept")
        if accepting == refresh_first:
            entered.set()
            assert release.wait(5)
        return terms_acceptance() if accepting else session("rotated-token")

    store = MemoryStore(session())
    client = account.AccountClient(store=store, request=request)

    def accept():
        return client.accept_terms(TERMS_VERSION)

    first, second = (accept, client.refresh) if refresh_first else (client.refresh, accept)
    with ThreadPoolExecutor(max_workers=1) as executor:
        future = executor.submit(first)
        assert entered.wait(5)
        try:
            second()
        finally:
            release.set()
        future.result()
    assert store.value == {**session("rotated-token"), "terms": terms_acceptance()["terms"]}
    assert client.accepted_terms_version() == TERMS_VERSION


@pytest.mark.parametrize("body,expected", [
    (b'{"error":"verified_email_required","message":"private provider detail"}', "verified_email_required"),
    (b'{"error":"invalid_code"}', "invalid_code"),
    (b'{"error":"invalid_verifier"}', "invalid_verifier"),
    (b'{"error":"terms_required"}', "terms_required"),
    (b'{"error":"invalid_terms_version"}', "invalid_terms_version"),
    (b'{"error":"private-token"}', "http"),
    (b'{"error":["invalid_code"]}', "http"),
    (b'{"error":"invalid_code"' + b' ' * (16 * 1024) + b'}', "http"),
    (b'not json', "http"),
])
def test_http_error_only_exposes_allowlisted_bounded_codes(monkeypatch, body, expected):
    class Opener:
        def open(self, request, timeout):
            raise urllib.error.HTTPError(request.full_url, 400, "private", {}, io.BytesIO(body))
    monkeypatch.setattr(account.urllib.request, "build_opener", lambda *args: Opener())
    with pytest.raises(account.AccountError) as exc:
        account._http("GET", "https://account.example/v1/me", token="private-token")
    assert exc.value.category == expected
    assert exc.value.status == 400
    assert "private" not in str(exc.value)


def test_incomplete_http_body_is_a_network_failure(monkeypatch):
    class Response:
        def read(self, size):
            raise IncompleteRead(b'{"private":"partial')

    opener = SimpleNamespace(open=lambda *args, **kwargs: nullcontext(Response()))
    monkeypatch.setattr(account.urllib.request, "build_opener", lambda *args: opener)
    with pytest.raises(account.AccountError, match="network"):
        account._http("POST", "https://account.example/v1/auth/email/poll")


def test_login_rejects_unrecognized_language():
    client = account.AccountClient(store=MemoryStore())
    with pytest.raises(ValueError, match="language"):
        client.login("github", language="fr")

EMAIL_FLOW = {"flow_id": "624dea5b-d17e-4b08-8faf-f241384227ab", "poll_token": "p" * 43}
EMAIL_PREPARED = {**EMAIL_FLOW, "verification_ticket": "t" * 43}


@pytest.fixture
def email_browser(monkeypatch):
    def forbidden_listener(*args):
        pytest.fail("email sign-in must not open a loopback listener")

    opened = []
    monkeypatch.setattr(account, "_CallbackServer", forbidden_listener)
    monkeypatch.setattr(account.webbrowser, "open", lambda url: opened.append(url) or True)
    return opened


def test_phone_handoff_exchanges_pkce_code_without_exposing_secrets(email_browser, caplog):
    from urllib.parse import parse_qs, urlsplit

    calls = []
    def request(method, url, body=None, **kwargs):
        assert method == "POST"
        calls.append((url.rsplit("/", 1)[-1], body))
        if url.endswith("/prepare"):
            return EMAIL_PREPARED
        if url.endswith("/poll"):
            assert email_browser
            return {"status": "approved", "code": "code-secret"}
        if url.endswith("/exchange"):
            return session()
        pytest.fail("unexpected request")

    store = MemoryStore()
    client = account.AccountClient(store=store, request=request)
    started = []
    with caplog.at_level(logging.DEBUG):
        assert client.login("email", " user@example.test ", terms_version="2026-01", language="zh",
                            on_started=lambda: started.append(len(email_browser))) == {"id": "user"}
    assert started == [1]
    assert len(email_browser) == 1
    url = urlsplit(email_browser[0])
    assert f"{url.scheme}://{url.netloc}" == client.base_url
    assert url.path == "/account/desktop-email"
    assert parse_qs(url.query) == {"ticket": [EMAIL_PREPARED["verification_ticket"]], "lang": ["zh"]}
    assert [name for name, _ in calls] == ["prepare", "poll", "exchange"]
    prepare, poll, exchange = (body for _, body in calls)
    verifier = exchange["code_verifier"]
    challenge = base64.urlsafe_b64encode(hashlib.sha256(verifier.encode()).digest()).rstrip(b"=").decode()
    assert prepare == {"email": "user@example.test", "terms_version": "2026-01", "lang": "zh",
                       "code_challenge": challenge}
    assert poll == {**EMAIL_FLOW, "code_verifier": verifier}
    assert exchange["code"] == "code-secret"
    assert store.load() == session()
    assert all(secret not in caplog.text for secret in (*EMAIL_PREPARED.values(), "code-secret", "private-token"))


def test_email_recovers_lost_poll_and_retries_same_exchange(email_browser, monkeypatch, caplog):
    monkeypatch.setattr(account, "_EMAIL_POLL_INTERVAL", 0)
    steps = iter([
        ("prepare", EMAIL_PREPARED),
        ("poll", account.AccountError("network")),
        ("poll", {"status": "pending"}),
        ("poll", {"status": "approved", "code": "code-secret"}),
        ("exchange", account.AccountError("http", 502)),
        ("exchange", session()),
    ])
    sent = {}

    def request(method, url, body=None, **kwargs):
        path, response = next(steps)
        assert url.endswith("/" + path)
        sent.setdefault(path, []).append(body)
        if isinstance(response, Exception):
            raise response
        return response

    store = MemoryStore()
    client = account.AccountClient(store=store, request=request)
    with caplog.at_level(logging.INFO, logger="openfocus"):
        assert client.login("email", "user@example.test") == {"id": "user"}
    assert store.load() == session()
    assert sent["exchange"][0] == sent["exchange"][1]
    verifier = sent["exchange"][0]["code_verifier"]
    assert sent["poll"] == [{**EMAIL_FLOW, "code_verifier": verifier}] * 3
    assert all(secret not in caplog.text for secret in ("user@example.test", *EMAIL_PREPARED.values(),
                                                       "code-secret", verifier, "private-token"))
    assert '"endpoint": "/v1/auth/email/poll"' in caplog.text


@pytest.mark.parametrize("error", [account.AccountError("network"), account.AccountError("http", 404),
                                   account.AccountError("http", 405),
                                   account.AccountError("email_verification_unavailable", 503)])
def test_email_prepare_error_does_not_retry_or_fallback(email_browser, error):
    calls = []

    def request(method, url, **kwargs):
        calls.append(url)
        raise error

    client = account.AccountClient(store=MemoryStore(), request=request)
    category = "network" if error.category == "network" else "email_verification_unavailable"
    with pytest.raises(account.AccountError, match=category):
        client.login("email", "user@example.test")
    assert calls == [client.base_url + "/v1/auth/email/prepare"]
    assert not email_browser and not client.is_signed_in()


@pytest.mark.parametrize("result,cancelled", [
    ({}, False),
    ({**EMAIL_PREPARED, "flow_id": "not-a-uuid"}, False),
    ({**EMAIL_PREPARED, "poll_token": "short"}, False),
    ({**EMAIL_PREPARED, "verification_ticket": "t" * 42 + "&"}, True),
])
def test_email_rejects_invalid_prepare_response(email_browser, result, cancelled):
    calls = []

    def request(method, url, body=None, **kwargs):
        endpoint = url.rsplit("/", 1)[-1]
        calls.append(endpoint)
        if endpoint == "prepare":
            return result
        assert endpoint == "cancel" and body == EMAIL_FLOW
        return {}

    client = account.AccountClient(store=MemoryStore(), request=request)
    with pytest.raises(account.AccountError, match="invalid_response"):
        client.login("email", "user@example.test")
    assert calls == (["prepare", "cancel"] if cancelled else ["prepare"])
    assert not email_browser and not client.is_signed_in()


@pytest.mark.parametrize("raises", [False, True])
def test_email_browser_failure_cancels_prepare_and_can_retry(email_browser, monkeypatch, raises):
    calls = []
    def request(method, url, body=None, **kwargs):
        endpoint = url.rsplit("/", 1)[-1]
        calls.append(endpoint)
        if endpoint == "prepare":
            return EMAIL_PREPARED
        if endpoint == "cancel":
            assert body == EMAIL_FLOW
            return {}
        if endpoint == "poll":
            return {"status": "approved", "code": "code"}
        assert endpoint == "exchange"
        return session()

    def open_browser(url):
        if raises:
            raise OSError("private launch detail")
        return False

    client = account.AccountClient(store=MemoryStore(), request=request)
    with monkeypatch.context() as patch_browser:
        patch_browser.setattr(account.webbrowser, "open", open_browser)
        with pytest.raises(account.AccountError, match="browser"):
            client.login("email", "user@example.test")
    assert calls == ["prepare", "cancel"]
    assert not client.is_signed_in()
    assert client.login("email", "user@example.test") == {"id": "user"}
    assert calls == ["prepare", "cancel", "prepare", "poll", "exchange"]


@pytest.mark.parametrize("result,error", [
    ({"status": "expired"}, "sign_in_expired"),
    ({"status": "approved"}, "invalid_response"),
    ({"status": "approved", "code": "bad\ncode"}, "invalid_response"),
    ({"status": "replayed"}, "invalid_response"),
    ({}, "invalid_response"),
])
def test_email_poll_expiry_and_invalid_results_do_not_exchange(email_browser, result, error):
    def request(method, url, **kwargs):
        if url.endswith("/prepare"):
            return EMAIL_PREPARED
        if url.endswith("/cancel"):
            return {}
        if url.endswith("/poll"):
            return result
        pytest.fail("unexpected request")
    client = account.AccountClient(store=MemoryStore(), request=request)
    with pytest.raises(account.AccountError, match=error):
        client.login("email", "user@example.test")
    assert not client.is_signed_in()


def test_email_exchange_replay_error_does_not_sign_in(email_browser):
    def request(method, url, **kwargs):
        if url.endswith("/prepare"):
            return EMAIL_PREPARED
        if url.endswith("/cancel"):
            return {}
        if url.endswith("/poll"):
            return {"status": "approved", "code": "already-used"}
        raise account.AccountError("invalid_code", 400)
    client = account.AccountClient(store=MemoryStore(), request=request)
    with pytest.raises(account.AccountError, match="invalid_code"):
        client.login("email", "user@example.test")
    assert not client.is_signed_in()


@pytest.mark.parametrize("stage,action", [
    ("prepare", "cancel"), ("poll", "cancel"), ("exchange", "cancel"),
    ("poll", "logout"), ("exchange", "logout"), ("exchange", "switch"),
])
def test_email_cancellation_discards_inflight_result_and_revokes_handoff(email_browser, stage, action):
    entered, release, cancel = threading.Event(), threading.Event(), threading.Event()
    calls = []
    def request(method, url, body=None, timeout=None, **kwargs):
        endpoint = url.rsplit("/", 1)[-1]
        calls.append((endpoint, body, timeout))
        if endpoint == stage:
            entered.set()
            assert release.wait(5)
        if endpoint == "prepare":
            return EMAIL_PREPARED
        if endpoint == "poll":
            return {"status": "approved", "code": "code"}
        if endpoint == "exchange":
            return session()
        if endpoint == "cancel":
            raise account.AccountError("network")
        pytest.fail("unexpected request")
    store = MemoryStore()
    client = account.AccountClient(store=store, request=request)
    def expired():
        raise account.AccountError("sign_in_expired")

    with ThreadPoolExecutor(max_workers=1) as pool:
        future = pool.submit(client.login, "email", "user@example.test", cancel=cancel)
        assert entered.wait(5)
        if action == "cancel":
            cancel.set()
        elif action == "logout":
            client.logout()
        else:
            # Invalidate the exchange with an independent attempt, even without a cancel event.
            with pytest.raises(account.AccountError, match="sign_in_expired"):
                client.login("email", "different@example.test", on_started=expired)
        release.set()
        with pytest.raises(account.AccountError, match="cancelled"):
            future.result(timeout=5)
    assert store.value is None and not client.is_signed_in()
    assert calls[-1] == ("cancel", EMAIL_FLOW, 2)
    if stage != "exchange":
        assert not any(call[0] == "exchange" for call in calls)


def test_email_pending_timeout_cancels_handoff(email_browser, monkeypatch):
    now = [100.0]
    monkeypatch.setattr(account.time, "monotonic", lambda: now[0])
    calls = []
    def request(method, url, body=None, timeout=None, **kwargs):
        endpoint = url.rsplit("/", 1)[-1]
        calls.append((endpoint, body, timeout))
        if endpoint == "prepare":
            return EMAIL_PREPARED
        if endpoint == "poll":
            now[0] += 15
            return {"status": "pending"}
        if endpoint == "cancel":
            return {"ok": True}
        pytest.fail("unexpected request")
    client = account.AccountClient(store=MemoryStore(), request=request)
    with pytest.raises(account.AccountError, match="timeout"):
        client.login("email", "user@example.test", timeout=15)
    assert calls[-1] == ("cancel", EMAIL_FLOW, 2)
    assert [endpoint for endpoint, _, _ in calls] == ["prepare", "poll", "cancel"]
    assert not client.is_signed_in()


def test_email_default_timeout_matches_service_lifetime(email_browser, monkeypatch):
    monkeypatch.setattr(account.time, "monotonic", lambda: 100.0)
    deadlines = []
    def poll(self, generation, cancel, body, deadline):
        deadlines.append(deadline)
        raise account.AccountError("sign_in_expired")
    monkeypatch.setattr(account.AccountClient, "_poll_email", poll)
    def request(method, url, **kwargs):
        assert url.endswith("/prepare") or url.endswith("/cancel")
        return EMAIL_PREPARED if url.endswith("/prepare") else {}
    client = account.AccountClient(store=MemoryStore(), request=request)
    with pytest.raises(account.AccountError, match="sign_in_expired"):
        client.login("email", "user@example.test")
    assert deadlines == [1000.0]


def test_email_poll_error_is_surfaced_without_exchange(email_browser):
    def request(method, url, **kwargs):
        if url.endswith("/prepare"):
            return EMAIL_PREPARED
        if url.endswith("/cancel"):
            return {}
        if url.endswith("/poll"):
            raise account.AccountError("rate_limited", 429, 30)
        pytest.fail("unexpected request")
    client = account.AccountClient(store=MemoryStore(), request=request)
    with pytest.raises(account.AccountError) as exc:
        client.login("email", "user@example.test")
    assert exc.value.category == "rate_limited" and exc.value.retry_after == 30
    assert not client.is_signed_in()


def test_social_default_timeout_remains_five_minutes(monkeypatch):
    now = [100.0]
    class Listener(DummyListener):
        def handle_request(self):
            now[0] += 301
    monkeypatch.setattr(account, "_CallbackServer", Listener)
    monkeypatch.setattr(account.webbrowser, "open", lambda url: True)
    monkeypatch.setattr(account.time, "monotonic", lambda: now[0])
    client = account.AccountClient(store=MemoryStore())
    with pytest.raises(account.AccountError, match="timeout"):
        client.login("github")
    assert now[0] == 401.0


def handoff_url(body, ticket="one-time_ticket"):
    return (account.BASE_URL + "/account/desktop-bridge#ticket=" + ticket
            + "&port=" + str(body["port"]) + "&state=" + body["state"])


class HandoffListener(DummyListener):
    def handle_request(self):
        self.proof_served = True


def test_web_handoff_binds_proof_and_preserves_session(monkeypatch, caplog):
    calls, opened, proofs = [], [], []
    class Listener(HandoffListener):
        def handle_request(self):
            proofs.append(self.handoff_proof)
            assert hashlib.sha256(self.handoff_proof.encode("ascii")).hexdigest() == calls[0][2]["proof_hash"]
            super().handle_request()
    monkeypatch.setattr(account, "_CallbackServer", Listener)
    def request(method, target, body=None, token=None, timeout=None):
        calls.append((method, target, body, token))
        return {"url": handoff_url(body)}
    monkeypatch.setattr(account.webbrowser, "open", lambda url: opened.append(url) or True)
    store = MemoryStore(session())
    client = account.AccountClient(store=store, request=request)
    with caplog.at_level(logging.DEBUG):
        assert client.open_web_handoff() is True
    method, target, body, token = calls[0]
    assert (method, target, token) == ("POST", account.BASE_URL + "/v1/auth/web-handoff", "private-token")
    assert body["port"] == 41234 and len(body["state"]) >= 32
    assert len(body["proof_hash"]) == 64 and set(body["proof_hash"]) <= set("0123456789abcdef")
    assert opened == [handoff_url(body)] and "private-token" not in opened[0] and proofs[0] not in opened[0]
    assert store.value == session()
    assert all(secret not in caplog.text for secret in (body["state"], "private-token", proofs[0]))


def test_web_handoff_signed_out_does_not_request_network():
    client = account.AccountClient(store=MemoryStore(), request=lambda *args, **kwargs: pytest.fail("unexpected request"))
    assert client.open_web_handoff() is None


@pytest.mark.parametrize("mutation", ["missing", "http", "host", "userinfo", "query", "extra",
                                     "empty_ticket", "bearer", "escaped", "path", "port", "state", "duplicate"])
def test_web_handoff_rejects_untrusted_urls(monkeypatch, mutation):
    monkeypatch.setattr(account, "_CallbackServer", HandoffListener)
    monkeypatch.setattr(account.webbrowser, "open", lambda url: pytest.fail("unexpected browser open"))
    def request(method, target, body=None, token=None, timeout=None):
        valid = handoff_url(body)
        urls = {
            "missing": None,
            "http": valid.replace("https://", "http://"),
            "host": valid.replace("account.openfocus.top", "account.openfocus.top.evil.test"),
            "userinfo": valid.replace("account.openfocus.top", "account.openfocus.top@evil.test"),
            "query": valid.replace("#", "?next=evil#"),
            "extra": valid + "&next=evil",
            "empty_ticket": valid.replace("ticket=one-time_ticket", "ticket="),
            "bearer": valid.replace("ticket=one-time_ticket", "ticket=private-token"),
            "escaped": valid.replace("ticket=one-time_ticket", "ticket=abc%0d%0a"),
            "path": valid.replace("desktop-bridge#", "desktop-bridge/#"),
            "port": valid.replace("port=41234", "port=41235"),
            "state": valid.replace(body["state"], "wrong"),
            "duplicate": valid + "&state=" + body["state"],
        }
        return {"url": urls[mutation]}
    client = account.AccountClient(store=MemoryStore(session()), request=request)
    with pytest.raises(account.AccountError, match="invalid_response"):
        client.open_web_handoff()


def test_web_handoff_discards_result_after_logout(monkeypatch):
    monkeypatch.setattr(account, "_CallbackServer", HandoffListener)
    entered, release = threading.Event(), threading.Event()
    def request(method, url, body=None, token=None, timeout=None):
        if url.endswith("/web-handoff"):
            entered.set()
            assert release.wait(5)
            return {"url": handoff_url(body)}
        return {"ok": True}
    client = account.AccountClient(store=MemoryStore(session()), request=request)
    with ThreadPoolExecutor(max_workers=1) as executor:
        result = executor.submit(client.open_web_handoff)
        assert entered.wait(5)
        client.logout()
        release.set()
        with pytest.raises(account.AccountError, match="cancelled"):
            result.result()


def handoff_request(server, method="GET", path="/account-handoff?state=state-secret", origin=account.BASE_URL,
                    host="127.0.0.1:41234", extra_headers=""):
    request = (method + " " + path + " HTTP/1.1\r\nHost: " + host + "\r\nOrigin: " + origin
               + "\r\n" + extra_headers + "\r\n").encode()
    sock = FakeSocket(request)
    account._HandoffHandler(sock, ("127.0.0.1", 1234), server)
    return sock.output.getvalue()


def handoff_server():
    server = FakeServer()
    server.allowed_origin = account.BASE_URL
    server.handoff_state = "state-secret"
    server.handoff_proof = "proof-secret"
    server.proof_served = False
    server.check_handoff = lambda: None
    return server


def test_handoff_proof_requires_origin_state_and_is_one_time(caplog):
    server = handoff_server()
    with caplog.at_level(logging.DEBUG):
        for kwargs in ({"origin": "https://evil.test"}, {"host": "evil.test"},
                       {"path": "/account-handoff?state=wrong"},
                       {"path": "/account-handoff?state=state-secret&state=state-secret"},
                       {"path": "/other?state=state-secret"}):
            response = handoff_request(server, **kwargs)
            assert b"403" in response and b"proof-secret" not in response
        response = handoff_request(server)
        assert b'"proof":"proof-secret"' in response
        assert b"Access-Control-Allow-Origin: https://account.openfocus.top" in response
        assert b"Cache-Control: no-store" in response
        assert b"403" in handoff_request(server)
    assert "proof-secret" not in caplog.text and "state-secret" not in caplog.text


def test_handoff_preflight_allows_private_network_only_for_expected_origin():
    server = handoff_server()
    headers = "Access-Control-Request-Method: GET\r\nAccess-Control-Request-Private-Network: true\r\n"
    rejected = handoff_request(server, "OPTIONS", origin="https://evil.test", extra_headers=headers)
    assert b"403" in rejected and b"Access-Control-Allow-Private-Network" not in rejected
    allowed = handoff_request(server, "OPTIONS", extra_headers=headers)
    assert b"204" in allowed and b"Access-Control-Allow-Private-Network: true" in allowed
    assert b"Access-Control-Allow-Origin: https://account.openfocus.top" in allowed
    assert server.proof_served is False


def test_handoff_does_not_release_proof_after_cancellation():
    server = handoff_server()
    def cancelled():
        raise account.AccountError("cancelled")
    server.check_handoff = cancelled
    response = handoff_request(server)
    assert b"403" in response and b"proof-secret" not in response
    assert server.proof_served is False


@pytest.mark.parametrize("failure", ["cancel", "browser", "timeout"])
def test_handoff_failures_preserve_session(monkeypatch, failure):
    monkeypatch.setattr(account, "_CallbackServer", DummyListener)
    monkeypatch.setattr(account.webbrowser, "open", lambda url: failure != "browser")
    cancel = threading.Event()
    if failure == "cancel":
        cancel.set()
    store = MemoryStore(session())
    client = account.AccountClient(store=store, request=lambda method, target, body=None, **kwargs: {"url": handoff_url(body)})
    with pytest.raises(account.AccountError, match={"cancel": "cancelled", "browser": "browser", "timeout": "timeout"}[failure]):
        client.open_web_handoff(cancel, timeout=0.001)
    assert store.value == session()


def test_browser_callback_requires_exact_single_state_and_valid_host(caplog):
    state = "unpredictable-state"
    with caplog.at_level(logging.DEBUG):
        assert callback("/callback?code=secret&state=" + state, expected_state=state)[0] == "secret"
        for path in ("/callback?code=secret", "/callback?code=secret&state=wrong",
                     "/callback?code=secret&state=" + state + "&state=" + state,
                     "/callback?error=not_signed_in&state=wrong"):
            code, _, error = callback(path, expected_state=state)
            assert code is None and error is None
        assert callback("/callback?code=secret&state=" + state, host="evil.test", expected_state=state)[0] is None
        assert callback("/callback?error=not_signed_in&state=" + state, expected_state=state)[2] == "not_signed_in"
    assert "secret" not in caplog.text and state not in caplog.text


@pytest.mark.parametrize("language,html_language", [(None, b"en"), ("zh", b"zh")])
@pytest.mark.parametrize("query,expected", [
    ("code=exchange-receipt-secret", ("exchange-receipt-secret", None)),
    ("error=not_signed_in", (None, "not_signed_in")),
    ("error=opaque-provider-error", (None, "provider_error")),
])
def test_browser_callback_receipt_is_localized_and_keeps_auth_values_private(language, html_language, query, expected):
    code, response, error = callback(f"/callback?{query}&state=private-state",
                                     expected_state="private-state", language=language)
    assert (code, error) == expected
    headers, body = response.split(b"\r\n\r\n", 1)
    assert b"200 OK" in headers
    assert b"Content-Type: text/html; charset=utf-8" in headers
    assert b"Cache-Control: no-store" in headers
    assert b"Referrer-Policy: no-referrer" in headers
    assert b'<html lang="' + html_language + b'">' in body
    for value in (b"exchange-receipt-secret", b"opaque-provider-error", b"private-state"):
        assert value not in body


def test_browser_login_exchanges_pkce_and_persists_terms(monkeypatch, caplog):
    from urllib.parse import parse_qs, urlsplit
    opened, calls, started = [], [], []
    class Listener(DummyListener):
        def handle_request(self):
            self.code = "exchange-secret"
    monkeypatch.setattr(account, "_CallbackServer", Listener)
    monkeypatch.setattr(account.webbrowser, "open", lambda url: opened.append(url) or True)
    saved = session()
    saved["terms"] = {"version": "2026-11-11", "accepted_at": 1234}
    def request(method, url, body=None, token=None, timeout=None):
        calls.append((method, url, body, token))
        return saved
    store = MemoryStore()
    client = account.AccountClient(store=store, request=request)
    with caplog.at_level(logging.DEBUG):
        assert client.login_with_browser(language="zh", on_started=lambda: started.append(True)) == {"id": "user"}
    parts = urlsplit(opened[0])
    query = parse_qs(parts.query)
    assert (parts.scheme, parts.netloc, parts.path) == ("https", "account.openfocus.top", "/v1/auth/browser/start")
    assert query["redirect_uri"] == ["http://127.0.0.1:41234/callback"]
    assert query["interactive"] == ["1"]
    assert query["lang"] == ["zh"] and len(query["state"][0]) >= 32
    assert len(calls) == 1 and calls[0][0:2] == ("POST", account.BASE_URL + "/v1/auth/exchange")
    body = calls[0][2]
    assert calls[0][3] is None and body["code"] == "exchange-secret"
    expected = base64.urlsafe_b64encode(hashlib.sha256(body["code_verifier"].encode()).digest()).rstrip(b"=").decode()
    assert query["code_challenge"] == [expected]
    assert store.value == saved and started == [True]
    assert client.accepted_terms_version() == "2026-11-11"
    assert all(secret not in caplog.text for secret in ("exchange-secret", "private-token", body["code_verifier"], query["state"][0]))


@pytest.mark.parametrize("terms", [None, {}, {"version": "2026-11-11"},
                                   {"version": "bad\n", "accepted_at": 1},
                                   {"version": "2026-11-11", "accepted_at": True},
                                   {"version": "2026-11-11", "accepted_at": "1234"},
                                   {"version": "2026-11-11", "accepted_at": -1},
                                   {"version": "2026-11-11", "accepted_at": float("nan")}])
def test_accepted_terms_version_requires_explicit_metadata(terms):
    saved = session()
    saved["terms"] = terms
    assert account.AccountClient(store=MemoryStore(saved)).accepted_terms_version() is None


def test_browser_login_reports_unsigned_browser_without_exchange(monkeypatch):
    class Listener(DummyListener):
        def handle_request(self):
            self.error = "not_signed_in"
    monkeypatch.setattr(account, "_CallbackServer", Listener)
    monkeypatch.setattr(account.webbrowser, "open", lambda url: True)
    store = MemoryStore(session())
    client = account.AccountClient(store=store, request=lambda *args, **kwargs: pytest.fail("unexpected exchange"))
    with pytest.raises(account.AccountError, match="not_signed_in"):
        client.login_with_browser()
    assert store.value == session()


@pytest.mark.parametrize("failure", ["cancel", "browser", "timeout"])
def test_browser_login_failure_preserves_session(monkeypatch, failure):
    monkeypatch.setattr(account, "_CallbackServer", DummyListener)
    cancel = threading.Event()
    if failure == "cancel":
        cancel.set()
    monkeypatch.setattr(account.webbrowser, "open", lambda url: failure != "browser")
    store = MemoryStore(session())
    client = account.AccountClient(store=store, request=lambda *args, **kwargs: pytest.fail("unexpected exchange"))
    with pytest.raises(account.AccountError, match={"cancel": "cancelled", "browser": "browser", "timeout": "timeout"}[failure]):
        client.login_with_browser(cancel=cancel, timeout=0.001)
    assert store.value == session()


def test_browser_login_cancellation_discards_exchange_result(monkeypatch):
    class Listener(DummyListener):
        def handle_request(self):
            self.code = "exchange-secret"
    monkeypatch.setattr(account, "_CallbackServer", Listener)
    monkeypatch.setattr(account.webbrowser, "open", lambda url: True)
    cancel = threading.Event()
    def request(method, url, body=None, token=None, timeout=None):
        cancel.set()
        return session("new-token")
    store = MemoryStore(session())
    client = account.AccountClient(store=store, request=request)
    with pytest.raises(account.AccountError, match="cancelled"):
        client.login_with_browser(cancel=cancel)
    assert store.value == session()


_TEST_MACHINE_GUID = "6cf17fd3-51ac-41e1-a71d-6a70de6e7baa"
_TEST_MACHINE_KEY = hashlib.sha256(
    b"OpenFocus/account/windows-machine-key/v1\0" + _TEST_MACHINE_GUID.replace("-", "").encode("ascii")
).hexdigest()


@pytest.fixture
def machine_registry(monkeypatch):
    registry = SimpleNamespace(HKEY_LOCAL_MACHINE=object(), KEY_READ=0x20019,
                               KEY_WOW64_64KEY=0x100, REG_SZ=1, value=(_TEST_MACHINE_GUID, 1))

    def open_key(root, path, reserved, access):
        assert (root, path, reserved, access) == (
            registry.HKEY_LOCAL_MACHINE, r"SOFTWARE\Microsoft\Cryptography", 0, 0x20119)
        return nullcontext(registry)

    def query_value(key, name):
        assert key is registry and name == "MachineGuid"
        return registry.value

    registry.OpenKey = open_key
    registry.QueryValueEx = query_value
    monkeypatch.setitem(sys.modules, "winreg", registry)
    return registry


@pytest.fixture
def windows_account_dirs(monkeypatch, tmp_path, machine_registry):
    local = tmp_path / "local"
    roaming = tmp_path / "roaming"
    windows = SimpleNamespace(platform="win32")
    monkeypatch.setattr(app_paths, "sys", windows)
    monkeypatch.setattr(account, "sys", windows)
    monkeypatch.setattr(app_paths, "is_portable_mode", lambda: False)
    monkeypatch.setenv("LOCALAPPDATA", str(local))
    monkeypatch.setenv("APPDATA", str(roaming))
    monkeypatch.delenv("OPENFOCUS_DATA_DIR", raising=False)
    return local, roaming / "OpenFocus"


@pytest.fixture
def windows_browser_flow(monkeypatch, windows_account_dirs):
    class Listener(DummyListener):
        def handle_request(self):
            self.code = "exchange-code"

    urls = []
    monkeypatch.setattr(account, "_CallbackServer", Listener)
    monkeypatch.setattr(account.webbrowser, "open", lambda url: urls.append(url) or True)
    return urls


@pytest.mark.parametrize("value,kind,expected", [
    ("  {" + _TEST_MACHINE_GUID.upper() + "}  ", 1, _TEST_MACHINE_KEY),
    (_TEST_MACHINE_GUID.replace("-", ""), 1, _TEST_MACHINE_KEY),
    (_TEST_MACHINE_GUID, 2, None),
    (_TEST_MACHINE_GUID.encode("ascii"), 1, None),
    ("{" + _TEST_MACHINE_GUID, 1, None),
    (_TEST_MACHINE_GUID.replace("-", "", 1) + "-", 1, None),
    ("00000000-0000-0000-0000-000000000000", 1, None),
])
def test_windows_machine_key_normalizes_valid_registry_strings(
        windows_account_dirs, machine_registry, value, kind, expected):
    machine_registry.value = (value, kind)
    assert account._windows_machine_key() == expected


def test_windows_release_adopts_device_from_signed_in_preview(monkeypatch, windows_account_dirs, caplog):
    local, roaming = windows_account_dirs
    preview = local / "OpenFocus Preview" / "6c66f5b9-render" / "profile"
    preview_store = account.TokenStore(preview / "account-session")
    preview_store.save(session("preview-token"))
    legacy = account.AccountClient(store=preview_store)._device_fields()
    unused = account.AccountClient(store=account.TokenStore(roaming / "account-session"))
    assert unused.device_id != legacy["device_id"]

    class Listener(DummyListener):
        def handle_request(self):
            self.code = "exchange-code"

    exchanges = []
    bodies = []
    revocations = []

    def request(method, url, body=None, token=None, **kwargs):
        if url.endswith("/logout"):
            revocations.append(token)
            return {"ok": True}
        assert (method, url.rsplit("/", 1)[-1]) == ("POST", "exchange")
        exchanges.append({key: body[key] for key in legacy})
        bodies.append(body)
        return session("release-token")

    monkeypatch.setattr(account, "_CallbackServer", Listener)
    monkeypatch.setattr(account.webbrowser, "open", lambda _url: True)
    stable = account.AccountClient(request=request)
    assert stable.token() is None
    with monkeypatch.context() as preview_env:
        preview_env.setenv("OPENFOCUS_DATA_DIR", str(preview))
        upgraded_preview = account.AccountClient()
        assert upgraded_preview.token() == "preview-token"
    with caplog.at_level(logging.DEBUG):
        stable.login("github")
    assert exchanges == [legacy]
    assert bodies[0]["machine_key"] == _TEST_MACHINE_KEY
    assert set(bodies[0]["legacy_device_ids"]) == {unused.device_id, legacy["device_id"]}
    assert _TEST_MACHINE_GUID not in json.dumps(bodies)
    assert all(value not in caplog.text for value in (
        _TEST_MACHINE_GUID, _TEST_MACHINE_KEY, legacy["device_id"], "exchange-code", "release-token"))
    assert stable.token() == "release-token"
    assert (local / "OpenFocus" / "account-device").is_file()
    assert upgraded_preview._device_fields() == legacy

    stable.logout()
    assert revocations == ["release-token"]
    assert account.AccountClient().token() is None
    assert account.AccountClient()._device_fields() == legacy
    assert preview_store.load() == session("preview-token")


def test_windows_portable_adopts_legacy_device_and_old_release_session_can_refresh(
        monkeypatch, tmp_path, windows_account_dirs):
    local, roaming = windows_account_dirs
    old_store = account.TokenStore(roaming / "account-session")
    old_store.save(session("old-release-token"))
    old_device = account.AccountClient(store=old_store)._device_fields()

    def request(method, url, body=None, token=None, **kwargs):
        assert (method, url.rsplit("/", 1)[-1]) == ("POST", "refresh")
        assert body is None and token == "old-release-token"
        return session("refreshed-release-token")

    portable = tmp_path / "portable" / "OpenFocusData"
    portable_store = account.TokenStore(portable / "account-session")
    portable_store.save(session("portable-token"))
    legacy = account.AccountClient(store=portable_store)._device_fields()
    assert legacy != old_device

    with monkeypatch.context() as portable_env:
        portable_env.setattr(app_paths, "is_portable_mode", lambda: True)
        portable_env.setattr(app_paths, "portable_data_dir", lambda: str(portable))
        client = account.AccountClient()
        assert client.token() == "portable-token"

    stable = account.AccountClient(request=request)
    assert stable._device_fields() == legacy
    assert client._device_fields() == legacy
    assert stable.refresh()
    assert old_store.load() == session("refreshed-release-token")


def test_windows_trial_sign_in_reuses_installed_device(monkeypatch, tmp_path, windows_account_dirs):
    _, roaming = windows_account_dirs
    installed = account.AccountClient()
    registered = installed._device_fields()
    installed.store.save(session("installed-session"))

    profile = tmp_path / "worktrees" / "source-trial" / "profile"
    legacy_store = account.TokenStore(profile / "account-session")
    legacy = account.AccountClient(store=legacy_store)._device_fields()
    assert legacy["device_id"] != registered["device_id"]

    class Listener(DummyListener):
        def handle_request(self):
            self.code = "browser-code"

    def request(method, url, body=None, **kwargs):
        assert (method, url) == ("POST", account.BASE_URL + "/v1/auth/exchange")
        assert body["device_id"] == registered["device_id"]
        assert body["machine_key"] == _TEST_MACHINE_KEY
        assert body["legacy_device_ids"] == [registered["device_id"], legacy["device_id"]]
        return session("trial-session")

    monkeypatch.setattr(account, "_CallbackServer", Listener)
    monkeypatch.setattr(account.webbrowser, "open", lambda _url: True)
    monkeypatch.setenv("OPENFOCUS_DATA_DIR", str(profile))
    trial = account.AccountClient(request=request)
    assert not trial.is_signed_in()
    trial.login_with_browser()
    assert legacy_store.load() == session("trial-session")
    assert account.TokenStore(roaming / "account-session").load() == session("installed-session")


def test_windows_explicit_stores_do_not_share_devices(tmp_path, windows_account_dirs):
    local, _ = windows_account_dirs
    first = account.AccountClient(store=account.TokenStore(tmp_path / "first" / "account-session"))
    second = account.AccountClient(store=account.TokenStore(tmp_path / "second" / "account-session"))
    assert first.device_id != second.device_id
    assert not (local / "OpenFocus" / "account-device").exists()


@pytest.mark.parametrize("operation", ["email", "browser"])
def test_windows_exchange_limits_legacy_evidence_to_existing_random_ids(
        windows_account_dirs, windows_browser_flow, operation):
    local, roaming = windows_account_dirs

    def write_device(profile, device_id):
        profile.mkdir(parents=True, exist_ok=True)
        (profile / "account-device").write_text(json.dumps({"device_id": device_id}), encoding="utf-8")

    ids = [base64.urlsafe_b64encode(hashlib.sha256(str(index).encode()).digest()).decode()[:-1]
           for index in range(20)]
    write_device(local / "OpenFocus", ids[0])
    write_device(roaming, ids[1])
    previews = local / "OpenFocus Preview"
    write_device(previews / "00000000-weak" / "profile", "A" * 43)
    write_device(previews / "00000001-short" / "profile", "short-device")
    write_device(previews / "00000002-copy" / "profile", ids[0])
    for index, device_id in enumerate(ids[2:], 3):
        write_device(previews / f"{index:08x}-preview" / "profile", device_id)
    write_device(local / "some-other-profile", ids[-1])

    def request(method, url, body=None, **kwargs):
        if operation == "email":
            if url.endswith("/prepare"):
                return EMAIL_PREPARED
            if url.endswith("/poll"):
                return {"status": "approved", "code": "exchange-code"}
        assert (method, url) == ("POST", account.BASE_URL + "/v1/auth/exchange")
        assert body["device_id"] == ids[0]
        assert body["machine_key"] == _TEST_MACHINE_KEY
        assert body["legacy_device_ids"] == ids[:16]
        return session()

    client = account.AccountClient(request=request)
    if operation == "email":
        assert client.login("email", "user@example.test") == {"id": "user"}
    else:
        assert client.login_with_browser() == {"id": "user"}


@pytest.mark.parametrize("state", ["missing", "unwritable", "corrupt"])
def test_windows_machine_key_supplies_repeatable_legacy_compatible_device_id(
        monkeypatch, windows_account_dirs, windows_browser_flow, state):
    local, _ = windows_account_dirs
    path = local / "OpenFocus" / "account-device"
    if state == "corrupt":
        path.parent.mkdir(parents=True)
        path.write_text("corrupt", encoding="utf-8")
    if state == "unwritable":
        original_replace = account.os.replace

        def replace(source, destination):
            if destination == path:
                raise PermissionError("private path")
            return original_replace(source, destination)

        monkeypatch.setattr(account.os, "replace", replace)

    ids = []
    def request(method, url, body=None, **kwargs):
        assert (method, url) == ("POST", account.BASE_URL + "/v1/auth/exchange")
        assert body["machine_key"] == _TEST_MACHINE_KEY
        assert body["legacy_device_ids"] == (ids[:1] if state == "missing" else [])
        ids.append(body["device_id"])
        return session()

    for _ in range(2):
        assert account.AccountClient(request=request).login_with_browser() == {"id": "user"}
    assert ids[0] == ids[1] and account._valid_device_id(ids[0])
    assert ids[0] not in (_TEST_MACHINE_GUID, _TEST_MACHINE_KEY)
    assert len(windows_browser_flow) == 2
    assert all(url.startswith(account.BASE_URL + "/v1/auth/browser/start?")
               and all(value not in url for value in (_TEST_MACHINE_GUID, _TEST_MACHINE_KEY, ids[0]))
               for url in windows_browser_flow)
    if state == "corrupt":
        assert path.read_text(encoding="utf-8") == "corrupt"
    else:
        assert path.exists() == (state == "missing")


def test_windows_missing_registry_keeps_old_exchange_fields(
        monkeypatch, machine_registry, windows_account_dirs, windows_browser_flow):
    def denied(*args):
        raise PermissionError("private registry detail")

    monkeypatch.setattr(machine_registry, "OpenKey", denied)
    client = account.AccountClient()
    device = client._device_fields()

    def request(method, url, body=None, **kwargs):
        assert (method, url) == ("POST", account.BASE_URL + "/v1/auth/exchange")
        assert "machine_key" not in body
        assert body["legacy_device_ids"] == [device["device_id"]]
        assert {key: body[key] for key in device} == device
        return session()

    account.AccountClient(request=request).login_with_browser()


def test_windows_cancelled_during_machine_lookup_does_not_exchange_or_create_device(
        monkeypatch, machine_registry, windows_account_dirs, windows_browser_flow):
    local, _ = windows_account_dirs
    cancel = threading.Event()

    def query(*args):
        cancel.set()
        return machine_registry.value

    monkeypatch.setattr(machine_registry, "QueryValueEx", query)
    client = account.AccountClient(request=lambda *args, **kwargs: pytest.fail("unexpected exchange"))
    with pytest.raises(account.AccountError, match="cancelled"):
        client.login_with_browser(cancel=cancel)
    assert not (local / "OpenFocus" / "account-device").exists()
    assert not client.is_signed_in()


def test_explicit_windows_store_does_not_read_or_send_machine_evidence(
        tmp_path, monkeypatch, machine_registry, windows_account_dirs, windows_browser_flow):
    monkeypatch.setattr(machine_registry, "OpenKey", lambda *args: pytest.fail("unexpected registry read"))

    def request(method, url, body=None, **kwargs):
        assert (method, url) == ("POST", account.BASE_URL + "/v1/auth/exchange")
        assert "machine_key" not in body and "legacy_device_ids" not in body
        return session()

    store = account.TokenStore(tmp_path / "profile" / "account-session")
    account.AccountClient(store=store, request=request).login_with_browser()


def test_device_identity_is_stable_and_private(tmp_path):
    store = account.TokenStore(tmp_path / "private" / "session")
    first = account.AccountClient(store=store)
    assert account._valid_device_id(first.device_id)
    assert first.device_name
    second = account.AccountClient(store=store)
    assert second.device_id == first.device_id
    assert second.device_name == first.device_name
    device_path = tmp_path / "private" / "account-device"
    assert device_path.is_file()
    if os.name != "nt":
        assert device_path.stat().st_mode & 0o077 == 0


def test_device_identity_can_be_injected_for_tests():
    client = account.AccountClient(store=MemoryStore(), device_id="test-device-123", device_name="Test PC")
    assert client._device_fields() == {"device_id": "test-device-123", "device_name": "Test PC"}
    with pytest.raises(ValueError):
        account.AccountClient(store=MemoryStore(), device_id="bad id")


def test_exchange_sends_device_identity(email_browser):
    bodies = []
    def request(method, url, body=None, **kwargs):
        if url.endswith("/prepare"):
            return EMAIL_PREPARED
        if url.endswith("/poll"):
            return {"status": "approved", "code": "code"}
        if url.endswith("/exchange"):
            bodies.append(body)
            return session()
        pytest.fail("unexpected request")
    client = account.AccountClient(
        store=MemoryStore(), request=request,
        device_id="test-device-123", device_name="Test PC",
    )
    client.login("email", "user@example.test")
    assert bodies[0]["device_id"] == "test-device-123"
    assert bodies[0]["device_name"] == "Test PC"
    assert "machine_key" not in bodies[0] and "legacy_device_ids" not in bodies[0]


def test_http_sends_run_and_platform_headers(monkeypatch):
    captured = {}
    class Reply:
        def __enter__(self):
            return self
        def __exit__(self, *args):
            pass
        def read(self, limit):
            return b'{"ok": true}'
    class Opener:
        def open(self, request, timeout):
            captured.update({key.lower(): value for key, value in request.header_items()})
            return Reply()
    monkeypatch.setattr(account.urllib.request, "build_opener", lambda *args: Opener())
    assert account._http("GET", "https://account.example/v1/me", token="private-token") == {"ok": True}
    assert 8 <= len(captured["x-openfocus-run"]) <= 64
    assert all(char in "abcdefghijklmnopqrstuvwxyzABCDEFGHIJKLMNOPQRSTUVWXYZ0123456789-_"
               for char in captured["x-openfocus-run"])
    assert captured["x-openfocus-run-started"].isdigit()
    assert captured["x-openfocus-platform"] in ("windows", "macos", "linux")
    assert captured["user-agent"].startswith("OpenFocus/")
    assert captured["authorization"] == "Bearer private-token"
    assert all("private-token" not in value for key, value in captured.items() if key != "authorization")


def _identity_in_process(path, barrier):
    # Simulate a filesystem where hard links are unavailable in every process.
    original_link = account.os.link
    def no_link(*args, **kwargs):
        raise OSError("hard links unsupported")
    account.os.link = no_link
    try:
        barrier.wait(timeout=30)
        return account.AccountClient(store=account.TokenStore(path)).device_id
    finally:
        account.os.link = original_link


def test_device_identity_concurrent_processes_share_one_id(tmp_path):
    import multiprocessing
    from concurrent.futures import ProcessPoolExecutor

    path = str(tmp_path / "profile" / "session")
    context = multiprocessing.get_context("spawn")
    with context.Manager() as manager:
        barrier = manager.Barrier(4)
        with ProcessPoolExecutor(max_workers=4, mp_context=context) as pool:
            ids = list(pool.map(_identity_in_process, [path] * 4, [barrier] * 4))
    assert len(set(ids)) == 1
    assert account._valid_device_id(ids[0])
    assert account.AccountClient(store=account.TokenStore(path)).device_id == ids[0]


def test_device_storage_failure_blocks_exchange_and_can_retry(monkeypatch, tmp_path):
    store = account.TokenStore(tmp_path / "profile" / "session")
    original_replace = account.os.replace
    def fail_replace(*args):
        raise OSError("private path")
    monkeypatch.setattr(account.os, "replace", fail_replace)
    client = account.AccountClient(store=store)
    with pytest.raises(account.AccountError, match="storage"):
        client._device_fields()
    assert not (tmp_path / "profile" / "account-device").exists()
    monkeypatch.setattr(account.os, "replace", original_replace)
    first = client._device_fields()
    assert account.AccountClient(store=store)._device_fields() == first


def test_device_identity_persists_without_hard_links(monkeypatch, tmp_path):
    def no_link(*args, **kwargs):
        raise OSError("hard links unsupported")
    monkeypatch.setattr(account.os, "link", no_link)
    store = account.TokenStore(tmp_path / "session")
    first = account.AccountClient(store=store)._device_fields()
    assert account.AccountClient(store=store)._device_fields() == first


def test_corrupt_device_identity_does_not_generate_new_seat(tmp_path):
    path = tmp_path / "account-device"
    path.write_text("corrupt", encoding="utf-8")
    client = account.AccountClient(store=account.TokenStore(tmp_path / "session"))
    with pytest.raises(account.AccountError, match="storage"):
        client._device_fields()
    assert path.read_text(encoding="utf-8") == "corrupt"


def test_clear_local_session_clears_without_network():
    def forbidden(*args, **kwargs):
        pytest.fail("clear_local_session must not perform network requests")

    store = MemoryStore(session())
    client = account.AccountClient(store=store, request=forbidden)
    assert client.is_signed_in()
    client.clear_local_session()
    assert not client.is_signed_in()
    assert client.current_user() is None
    assert store.value is None
    # Idempotent when already signed out.
    client.clear_local_session()
    assert not client.is_signed_in()
