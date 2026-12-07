"""Tests for utils.gallery_client (/api/v1/ HTTP client, backoff, atomic upload)."""
from __future__ import annotations

from contextlib import contextmanager
import http.server
import json
import socketserver
import sys
import threading
import time
from types import SimpleNamespace
from typing import Any
import urllib.parse

import pytest

from tests._support import FakeClock
from utils import account_client, gallery_client as gc, tls


class _LoopbackServer(http.server.ThreadingHTTPServer):
    allow_reuse_address = True
    daemon_threads = True
    block_on_close = False

    def server_bind(self) -> None:
        socketserver.TCPServer.server_bind(self)
        self.server_name, self.server_port = self.server_address[:2]

    def handle_error(self, request, client_address) -> None:
        pass


@contextmanager
def _loopback_server(handler_cls):
    server = _LoopbackServer(("127.0.0.1", 0), handler_cls)
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    try:
        yield server, f"http://127.0.0.1:{server.server_port}"
    finally:
        server.shutdown()
        server.server_close()
        thread.join(timeout=2)


def _json_response(data: dict[str, Any], status: int = 200, headers: dict[str, str] | None = None) -> gc.HttpResponse:
    return gc.HttpResponse(
        status=status,
        headers={k.lower(): v for k, v in (headers or {}).items()},
        body=json.dumps(data).encode("utf-8"),
    )


def _send_json(handler, status: int, data: dict[str, Any], extra_headers: dict[str, str] | None = None) -> None:
    payload = json.dumps(data).encode("utf-8")
    handler.send_response(status)
    handler.send_header("Content-Type", "application/json")
    for k, v in (extra_headers or {}).items():
        handler.send_header(k, v)
    handler.send_header("Content-Length", str(len(payload)))
    handler.end_headers()
    handler.wfile.write(payload)


# ---------------------------------------------------------------------------
# Canonical contract & origin validation
# ---------------------------------------------------------------------------

def test_canonical_contract_constants_and_origin_validation():
    assert gc.BASE_URL == account_client.BASE_URL == "https://account.openfocus.top"
    assert gc.DEFAULT_TIMEOUT_SEC == 5.0 and gc.MAX_THUMB_BYTES == 256 * 1024
    assert len(gc.AI_TAG_KEYS) == 13 and len(gc.INTEREST_KEYS) == 12
    assert set(gc.INTEREST_KEYS) == set(gc.AI_TAG_KEYS) - {"other"}
    assert len(gc.REPORT_REASONS) == 7 and len(gc.NOTIFICATION_TYPES) == 14
    assert "work_downloaded" in gc.NOTIFICATION_TYPES
    assert len(gc.BADGE_KEYS) == 9 and len(gc.CONTENT_REJECTED_REASONS) == 5
    assert len(gc.CANONICAL_ERROR_CODES) == 35
    assert gc.CHECKOUT_TIERS == ("pack_500", "pack_1200", "pack_5000")
    assert gc.LEADERBOARD_PERIODS == ("7d", "1m", "6m", "1y", "3y", "5y")

    with pytest.raises(ValueError):
        gc.GalleryClient(base_url="http://account.openfocus.top")
    assert gc.GalleryClient(base_url="https://account.openfocus.top").base_url == "https://account.openfocus.top"


# ---------------------------------------------------------------------------
# Real loopback HTTP integration: headers, Cache-Control, timeout, atomic upload
# ---------------------------------------------------------------------------

def test_loopback_headers_and_config_cache_control():
    recorded: list[dict[str, Any]] = []
    clock = FakeClock(500.0)

    class Handler(http.server.BaseHTTPRequestHandler):
        def log_message(self, fmt, *args):
            pass

        def do_GET(self):
            recorded.append({"path": self.path, "headers": {k.lower(): v for k, v in self.headers.items()}})
            if self.headers.get("If-None-Match") == '"cfg-v1"':
                self.send_response(304)
                self.send_header("Cache-Control", "public, max-age=120")
                self.send_header("ETag", '"cfg-v1"')
                self.end_headers()
                return
            _send_json(self, 200, {"gallery_enabled": True, "slide_interval_sec": 5, "payment_region": "global"},
                       {"Cache-Control": "public, max-age=60", "ETag": '"cfg-v1"'})

    with _loopback_server(Handler) as (_, base_url):
        client = gc.GalleryClient(base_url=base_url, token="secret-bearer-token", clock=clock)
        cfg1 = client.get_config()
        assert cfg1["gallery_enabled"] is True and len(recorded) == 1
        hdrs = recorded[0]["headers"]
        assert "authorization" not in hdrs
        assert hdrs["x-openfocus-platform"] in ("windows", "macos", "linux")
        assert hdrs["x-openfocus-run"] == account_client._RUN_ID
        assert hdrs["x-openfocus-run-started"] == str(account_client._RUN_STARTED)

        clock.advance(30.0)
        assert client.get_config() == cfg1 and len(recorded) == 1

        clock.advance(35.0)
        assert client.get_config() == cfg1 and len(recorded) == 2
        assert recorded[1]["headers"]["if-none-match"] == '"cfg-v1"'

        clock.advance(60.0)
        assert client.get_config() == cfg1 and len(recorded) == 2


def test_loopback_short_timeout_and_backoff():
    gate = threading.Event()
    clock = FakeClock(100.0)

    class SlowHandler(http.server.BaseHTTPRequestHandler):
        def log_message(self, fmt, *args):
            pass

        def do_GET(self):
            gate.wait(timeout=2.0)
            _send_json(self, 200, {"items": []})

    try:
        with _loopback_server(SlowHandler) as (_, base_url):
            client = gc.GalleryClient(base_url=base_url, timeout=0.15, clock=clock)
            t0 = time.monotonic()
            with pytest.raises(gc.GalleryClientError) as exc:
                client.get_feed()
            assert time.monotonic() - t0 < 1.5
            assert exc.value.code == "timeout" and client.backoff.is_backed_off()
            snap = client.backoff.snapshot()
            assert snap["failure_count"] == 1 and snap["current_delay"] == 1.0

            with pytest.raises(gc.GalleryClientError) as exc2:
                client.get_feed()
            assert exc2.value.code == "backoff_active"
    finally:
        gate.set()


def test_loopback_atomic_upload_happy_path_and_no_bearer_to_r2():
    api_calls: list[dict[str, Any]] = []
    r2_calls: list[dict[str, Any]] = []

    class R2Handler(http.server.BaseHTTPRequestHandler):
        def log_message(self, fmt, *args):
            pass

        def do_PUT(self):
            body = self.rfile.read(int(self.headers.get("Content-Length", "0")))
            r2_calls.append({"path": self.path, "headers": {k.lower(): v for k, v in self.headers.items()}, "body": body})
            self.send_response(200)
            self.send_header("ETag", '"r2-etag"')
            self.end_headers()

    with _loopback_server(R2Handler) as (_, r2_origin):
        class ApiHandler(http.server.BaseHTTPRequestHandler):
            def log_message(self, fmt, *args):
                pass

            def do_POST(self):
                body = self.rfile.read(int(self.headers.get("Content-Length", "0")))
                headers = {k.lower(): v for k, v in self.headers.items()}
                api_calls.append({"path": self.path, "headers": headers, "body": body})
                if self.path == "/api/v1/gallery/uploads/inspect":
                    _send_json(self, 200, {
                        "upload_id": "upl_12345",
                        "expires_at": "2026-11-26T10:00:00Z",
                        "ai_tags": ["insects", "microscopy"],
                        "upload_urls": {
                            "full": {
                                "url": f"{r2_origin}/bucket/full/upl_12345.webp?sig=abc",
                                "method": "PUT",
                                "headers": {"Content-Type": "image/webp",
                                            "Authorization": "Bearer SHOULD_NEVER_PASS",
                                            "x-amz-meta-test": "ok"},
                            },
                            "thumb": {
                                "url": f"{r2_origin}/bucket/thumb/upl_12345.webp?sig=def",
                                "method": "PUT",
                                "headers": {"Content-Type": "image/webp"},
                            },
                        },
                    })
                elif self.path == "/api/v1/gallery/uploads/upl_12345/confirm":
                    _send_json(self, 200, {"work": {"id": "wrk_999"}, "points_balance": 400})
                else:
                    self.send_response(404)
                    self.end_headers()

        with _loopback_server(ApiHandler) as (_, api_origin):
            client = gc.GalleryClient(base_url=api_origin, token="top-secret-bearer")
            stages: list[str] = []
            thumb_bytes = b"RIFF\x00\x00\x00\x00WEBPthumb"
            main_bytes = b"RIFF\x00\x00\x00\x00WEBPmain2kdata"
            result = client.upload_work_atomic(
                thumb_bytes, main_bytes,
                {"width": 2048, "height": 1365, "title": "Beetle Stack", "allow_download": True,
                 "openfocus_badge": True, "watermark_enabled": True, "terms_version": "2026-11"},
                on_stage=stages.append, idempotency_key="idem-upload-1",
            )
            assert stages == ["inspecting", "uploading", "confirming", "done"]
            assert result["work"]["id"] == "wrk_999" and result["work"]["ai_tags"] == ["insects", "microscopy"]
            assert len(api_calls) == 2 and api_calls[0]["path"] == "/api/v1/gallery/uploads/inspect"
            assert api_calls[0]["headers"]["authorization"] == "Bearer top-secret-bearer"
            assert api_calls[0]["headers"]["content-type"].startswith("multipart/form-data; boundary=")
            assert b'name="thumb"; filename="thumb.webp"' in api_calls[0]["body"]
            assert b'name="meta"' in api_calls[0]["body"] and thumb_bytes in api_calls[0]["body"]
            assert b'"openfocus_badge":true' in api_calls[0]["body"]

            assert len(r2_calls) == 2
            assert r2_calls[0]["path"].startswith("/bucket/full/upl_12345.webp") and r2_calls[0]["body"] == main_bytes
            assert r2_calls[1]["path"].startswith("/bucket/thumb/upl_12345.webp") and r2_calls[1]["body"] == thumb_bytes
            for r2_call in r2_calls:
                assert "authorization" not in r2_call["headers"]
                assert "x-openfocus-run" not in r2_call["headers"]
                assert "x-openfocus-platform" not in r2_call["headers"]
                assert r2_call["headers"]["content-type"] == "image/webp"
            assert r2_calls[0]["headers"].get("x-amz-meta-test") == "ok"
            assert api_calls[1]["path"] == "/api/v1/gallery/uploads/upl_12345/confirm"
            assert api_calls[1]["headers"]["authorization"] == "Bearer top-secret-bearer"
            assert api_calls[1]["headers"]["idempotency-key"] == "idem-upload-1"


# ---------------------------------------------------------------------------
# Atomic upload abort guarantees & presigned header checks
# ---------------------------------------------------------------------------

def test_atomic_upload_aborts_before_confirm_on_inspect_put_or_oversized():
    seen: list[tuple[str, str]] = []

    def inspect_reject(method, url, _h, _b, _t):
        seen.append((method, url))
        return _json_response({"error": "content_rejected", "message": "Moderation rejected image",
                               "details": {"reason": "nsfw_explicit"}}, status=422)

    stages: list[str] = []
    with pytest.raises(gc.GalleryClientError) as exc:
        gc.GalleryClient(token="tok", transport=inspect_reject).upload_work_atomic(
            b"WEBPthumb", b"WEBPmain", {"width": 100, "height": 100}, on_stage=stages.append)
    assert (exc.value.code, exc.value.details, exc.value.stage, exc.value.points_deducted) == (
        "content_rejected", {"reason": "nsfw_explicit"}, "inspect", False)
    assert stages == ["inspecting"] and len(seen) == 1 and seen[0][1].endswith("/api/v1/gallery/uploads/inspect")

    seen.clear()
    stages.clear()

    def put_fail(method, url, headers, _b, _t):
        seen.append((method, url))
        if url.endswith("/inspect"):
            return _json_response({
                "upload_id": "upl_fail", "expires_at": "2026-11-26T10:00:00Z", "ai_tags": ["botanical"],
                "upload_urls": {
                    "full": {"url": "https://r2.example.com/full.webp", "method": "PUT", "headers": {"Content-Type": "image/webp"}},
                    "thumb": {"url": "https://r2.example.com/thumb.webp", "method": "PUT", "headers": {"Content-Type": "image/webp"}},
                },
            })
        if method == "PUT" and "full.webp" in url:
            assert "Authorization" not in headers
            return gc.HttpResponse(status=500, headers={}, body=b"R2 error")
        pytest.fail(f"Unexpected call after R2 PUT failure: {method} {url}")

    with pytest.raises(gc.GalleryClientError) as exc2:
        gc.GalleryClient(token="tok", transport=put_fail).upload_work_atomic(
            b"WEBPthumb", b"WEBPmain", {"width": 100, "height": 100}, on_stage=stages.append)
    assert (exc2.value.code, exc2.value.status, exc2.value.stage, exc2.value.points_deducted) == (
        "upload_put_failed", 500, "uploading", False)
    assert stages == ["inspecting", "uploading"] and all("/confirm" not in url for _, url in seen)

    no_net = gc.GalleryClient(token="tok", transport=lambda *_: pytest.fail("hit network for oversized thumb"))
    with pytest.raises(gc.GalleryClientError) as exc3:
        no_net.upload_work_atomic(b"\x00" * (gc.MAX_THUMB_BYTES + 1), b"WEBPmain", {"width": 100, "height": 100})
    assert exc3.value.code == "file_too_large" and exc3.value.points_deducted is False


def test_presigned_upload_strips_openfocus_headers_dedupes_ct_and_validates_method():
    seen_put_headers: list[dict[str, str]] = []

    def transport(method, url, headers, _b, _t):
        if method == "PUT":
            seen_put_headers.append(dict(headers))
            return gc.HttpResponse(status=200, headers={}, body=b"")
        if url.endswith("/confirm"):
            return _json_response({"work": {"id": "published-header-test"}})
        return _json_response({
            "upload_id": "upl_hdr", "expires_at": "2026-11-26T10:00:00Z", "ai_tags": ["other"],
            "upload_urls": {
                "full": {
                    "url": "https://r2.example.com/full.webp", "method": "PUT",
                    "headers": {"content-type": "image/webp", "X-OpenFocus-Custom-Secret": "leak",
                                "Authorization": "Bearer leak", "Cookie": "sid=leak", "x-amz-checksum": "abc"},
                },
                "thumb": {"url": "https://r2.example.com/thumb.webp", "method": "PUT",
                          "headers": {"CONTENT-TYPE": "image/webp"}},
            },
        })

    gc.GalleryClient(token="tok", transport=transport).upload_work_atomic(b"WEBPt", b"WEBPm", {"width": 10, "height": 10})
    assert len(seen_put_headers) == 2
    for hdrs in seen_put_headers:
        lower_keys = [k.lower() for k in hdrs]
        assert lower_keys.count("content-type") == 1
        assert not any(k.startswith("x-openfocus-") for k in lower_keys)
        assert "authorization" not in lower_keys and "cookie" not in lower_keys
    assert seen_put_headers[0]["x-amz-checksum"] == "abc"

    bad_calls: list[tuple[str, str]] = []

    def bad_method(method, url, *_a):
        bad_calls.append((method, url))
        return _json_response({
            "upload_id": "upl_bad_method",
            "upload_urls": {
                "full": {"url": "https://r2.example.com/full.webp", "method": "POST", "headers": {}},
                "thumb": {"url": "https://r2.example.com/thumb.webp", "method": "PUT", "headers": {}},
            },
        })

    with pytest.raises(gc.GalleryClientError) as exc:
        gc.GalleryClient(token="tok", transport=bad_method).upload_work_atomic(b"WEBPt", b"WEBPm", {"width": 10, "height": 10})
    assert exc.value.code == "invalid_response" and exc.value.stage == "inspect"
    assert exc.value.points_deducted is False and len(bad_calls) == 1


# ---------------------------------------------------------------------------
# Backoff, auth budget, 401 retry, and config validator races
# ---------------------------------------------------------------------------

def test_exponential_backoff_progression_bound_and_retry_after():
    clock = FakeClock(0.0)
    calls = 0

    def transport(*_a):
        nonlocal calls
        calls += 1
        return _json_response({"error": "internal_error"}, status=503) if calls <= 3 else _json_response(
            {"items": [], "next_cursor": None}, status=200)

    backoff = gc.ExponentialBackoff(initial_delay=1.0, max_delay=10.0, multiplier=2.0, clock=clock)
    client = gc.GalleryClient(transport=transport, backoff=backoff, clock=clock)

    for expected_calls, expected_delay, advance in ((1, 1.0, 0.0), (2, 2.0, 1.1), (3, 4.0, 2.1)):
        if advance:
            clock.advance(advance)
        with pytest.raises(gc.GalleryClientError) as err:
            client.get_feed()
        assert err.value.code == "internal_error" and backoff.snapshot()["current_delay"] == expected_delay
        assert calls == expected_calls
        if expected_calls == 1:
            with pytest.raises(gc.GalleryClientError) as blocked:
                client.get_feed()
            assert blocked.value.code == "backoff_active" and calls == 1

    clock.advance(4.1)
    assert client.get_feed() == {"items": [], "next_cursor": None}
    assert backoff.snapshot()["failure_count"] == 0 and not backoff.is_backed_off()

    # Prolonged outage stays bounded
    long_backoff = gc.ExponentialBackoff(clock=clock)
    for _ in range(1500):
        long_backoff.record_failure("network_error")
        clock.advance(long_backoff.remaining_sec())
    assert long_backoff.record_failure("network_error") == gc.DEFAULT_BACKOFF_MAX_SEC

    # 4xx does not backoff; 429 Retry-After sets delay
    responses = iter([
        _json_response({"error": "privacy_restricted", "message": "Gallery is hidden",
                        "details": {"profile": {"user_id": "u2", "nickname": "PrivateAuthor"}, "viewer_following": True}},
                       status=403),
        _json_response({"error": "rate_limited"}, status=429, headers={"Retry-After": "15"}),
    ])
    rl_client = gc.GalleryClient(transport=lambda *a: next(responses), clock=clock)
    with pytest.raises(gc.GalleryClientError) as exc:
        rl_client.get_user_works("u2")
    assert exc.value.code == "privacy_restricted" and exc.value.details["profile"]["nickname"] == "PrivateAuthor"
    assert exc.value.details["viewer_following"] is True and not rl_client.backoff.is_backed_off()
    with pytest.raises(gc.GalleryClientError) as rl:
        rl_client.get_feed()
    assert rl.value.code == "rate_limited" and rl.value.retry_after == 15
    assert rl_client.backoff.snapshot()["current_delay"] == 15.0


@pytest.mark.parametrize("renewal_fails", [False, True])
def test_gallery_authentication_shares_the_request_budget(monkeypatch, renewal_fails):
    clock = FakeClock()
    monotonic_time = SimpleNamespace(monotonic=clock)
    monkeypatch.setattr(account_client, "time", monotonic_time)
    monkeypatch.setattr(gc, "time", monotonic_time)
    user = {"id": "gallery-test-user"}
    session = {"token": "before-renewal", "expires_at": 100, "user": user}
    saved, remaining = [], []
    store = SimpleNamespace(load=lambda: session, save=saved.append)

    def renew(method, url, body=None, token=None, timeout=None):
        assert url.endswith("/v1/auth/refresh") and timeout == 5.0
        clock.advance(2.0)
        if renewal_fails:
            raise account_client.AccountError("http", 429, retry_after=12)
        return {**session, "token": "after-renewal", "expires_at": 100_000}

    def transport(method, url, headers, body, timeout):
        assert headers["Authorization"] == "Bearer after-renewal"
        remaining.append(timeout)
        return _json_response({"user_id": user["id"]})

    account = account_client.AccountClient(store=store, request=renew, clock=lambda: 1, device_id="gallery-device")
    client = gc.GalleryClient(account_client=account, transport=transport, clock=clock)
    if renewal_fails:
        with pytest.raises(gc.GalleryClientError, match="rate_limited") as caught:
            client.get_me()
        assert caught.value.retry_after == 12 and client.backoff.remaining_sec() == 12
        assert remaining == [] and saved == []
    else:
        assert client.get_me() == {"user_id": user["id"]}
        assert remaining == [3.0] and [s["token"] for s in saved] == ["after-renewal"]


def test_get_config_304_concurrency_and_confirm_receipt():
    clock = FakeClock(100.0)
    calls: list[dict[str, str]] = []
    holder: list[gc.GalleryClient] = []

    def transport(method, url, headers, body, timeout):
        calls.append(dict(headers))
        if len(calls) == 1:
            return _json_response({"gallery_enabled": True, "slide_interval_sec": 5},
                                  headers={"Cache-Control": "max-age=10", "ETag": '"v1"'})
        if len(calls) == 2:
            assert headers.get("If-None-Match") == '"v1"'
            holder[0].clear_config_cache()
            return gc.HttpResponse(status=304, headers={"Cache-Control": "max-age=60", "ETag": '"v1"'}, body=b"")
        assert "If-None-Match" not in headers
        return _json_response({"gallery_enabled": True, "slide_interval_sec": 8},
                              headers={"Cache-Control": "max-age=60", "ETag": '"v2"'})

    client = gc.GalleryClient(transport=transport, clock=clock)
    holder.append(client)
    assert client.get_config()["slide_interval_sec"] == 5
    clock.advance(15.0)
    assert client.get_config() == {"gallery_enabled": True, "slide_interval_sec": 8} and len(calls) == 3
    clock.advance(10.0)
    assert client.get_config() == {"gallery_enabled": True, "slide_interval_sec": 8} and len(calls) == 3

    # Late 304 leaves replacement validator intact
    clock2 = FakeClock()
    validators = []

    def t2(method, url, headers, body, timeout):
        validators.append(headers.get("If-None-Match"))
        if len(validators) == 1:
            return _json_response({"gallery_enabled": True}, headers={"ETag": '"v1"', "Cache-Control": "max-age=10"})
        if len(validators) == 2:
            assert c2.get_config(force_refresh=True) == {"gallery_enabled": False}
            return gc.HttpResponse(304, {"etag": '"v1"', "cache-control": "max-age=60"}, b"")
        if len(validators) == 3:
            return _json_response({"gallery_enabled": False}, headers={"ETag": '"v2"', "Cache-Control": "max-age=10"})
        return gc.HttpResponse(304, {"etag": '"v2"', "cache-control": "max-age=10"}, b"")

    c2 = gc.GalleryClient(transport=t2, clock=clock2)
    assert c2.get_config() == {"gallery_enabled": True}
    clock2.advance(11)
    assert c2.get_config() == {"gallery_enabled": False}
    clock2.advance(11)
    assert c2.get_config() == {"gallery_enabled": False}
    assert validators == [None, '"v1"', None, '"v2"']

    bad = gc.GalleryClient(token="tok", transport=lambda *_a: _json_response({"points_balance": 300}))
    with pytest.raises(gc.GalleryClientError, match="invalid_response") as err:
        bad.confirm_upload("waiting", idempotency_key="same-receipt")
    assert err.value.stage == "confirm"


# ---------------------------------------------------------------------------
# Full /api/v1/ endpoint surface, validation, TLS, and dynamic catalogs
# ---------------------------------------------------------------------------

def test_all_api_endpoints_and_idempotency_headers():
    log: list[tuple[str, str, dict[str, str], dict[str, Any] | None]] = []

    def transport(method, url, headers, body, timeout):
        assert timeout == 5.0
        log.append((method, url, dict(headers), json.loads(body.decode("utf-8")) if body else None))
        return _json_response({"ok": True, "items": [], "next_cursor": None})

    client = gc.GalleryClient(token="tok-123", transport=transport)
    client.get_me()
    client.update_profile(
        nickname="MacroPro", interests=["insects", "botanical"],
        privacy={"show_gallery": True, "show_following": False, "show_followers": True},
        accept_gallery_terms_version="2026-11",
    )
    client.ack_honor_card("hc_1")
    client.redeem_code("PROMO-2026", idempotency_key="idem-redeem")
    client.create_checkout("pack_1200", idempotency_key="idem-checkout")
    client.get_my_likes(cursor="c1", limit=20)
    client.get_my_comments(cursor="c2", limit=10)
    client.get_notifications(cursor="c3", limit=30)
    client.mark_notifications_read(ids=["n1", "n2"])
    client.mark_notifications_read(all=True)
    client.get_following(limit=25)
    client.get_followers(limit=25)
    client.get_feed(cursor="fc1", limit=12, tag="insects", sort="hot", source="following")
    client.get_leaderboard(period="1m", limit=50)
    client.get_work("wrk_42")
    client.get_user_works("usr_7", cursor="uc1", limit=15)
    client.get_user_following("usr_7", limit=10)
    client.get_user_followers("usr_7", limit=10)
    client.get_my_works(limit=20)
    client.update_work("wrk_42", allow_download=False)
    client.delete_work("wrk_42")
    client.like_work("wrk_42")
    client.unlike_work("wrk_42")
    client.record_download("wrk_42")
    client.report_work("wrk_42", "spam_advertising", detail="Repeated link")
    client.get_comments("wrk_42", limit=50)
    client.post_comment("wrk_42", "Crisp focus!")
    client.post_comment("wrk_42", "Thanks!", parent_id="cmt_1")
    client.delete_comment("cmt_1")
    client.vote_comment("cmt_2", "up")
    client.vote_comment("cmt_2", -1)
    client.vote_comment("cmt_2", 0)
    client.report_comment("cmt_2", "harassment_hate")
    client.follow_user("usr_7")
    client.unfollow_user("usr_7")

    by_path = [(m, urllib.parse.urlsplit(u).path, h, b) for m, u, h, b in log]
    assert [(m, p) for m, p, _, _ in by_path] == [
        ("GET", "/api/v1/account/me"), ("PATCH", "/api/v1/account/profile"),
        ("POST", "/api/v1/account/honor-cards/hc_1/ack"),
        ("POST", "/api/v1/credits/redeem"), ("POST", "/api/v1/credits/checkout"),
        ("GET", "/api/v1/account/likes"), ("GET", "/api/v1/account/comments"),
        ("GET", "/api/v1/account/notifications"),
        ("POST", "/api/v1/account/notifications/read"), ("POST", "/api/v1/account/notifications/read"),
        ("GET", "/api/v1/account/following"), ("GET", "/api/v1/account/followers"),
        ("GET", "/api/v1/gallery/feed"), ("GET", "/api/v1/gallery/leaderboard"),
        ("GET", "/api/v1/gallery/works/wrk_42"), ("GET", "/api/v1/gallery/users/usr_7/works"),
        ("GET", "/api/v1/gallery/users/usr_7/following"), ("GET", "/api/v1/gallery/users/usr_7/followers"),
        ("GET", "/api/v1/gallery/my/works"), ("PATCH", "/api/v1/gallery/works/wrk_42"),
        ("DELETE", "/api/v1/gallery/works/wrk_42"), ("POST", "/api/v1/gallery/works/wrk_42/like"),
        ("DELETE", "/api/v1/gallery/works/wrk_42/like"), ("POST", "/api/v1/gallery/works/wrk_42/download"),
        ("POST", "/api/v1/gallery/works/wrk_42/report"), ("GET", "/api/v1/gallery/works/wrk_42/comments"),
        ("POST", "/api/v1/gallery/works/wrk_42/comments"), ("POST", "/api/v1/gallery/works/wrk_42/comments"),
        ("DELETE", "/api/v1/gallery/comments/cmt_1"), ("POST", "/api/v1/gallery/comments/cmt_2/vote"),
        ("POST", "/api/v1/gallery/comments/cmt_2/vote"), ("POST", "/api/v1/gallery/comments/cmt_2/vote"),
        ("POST", "/api/v1/gallery/comments/cmt_2/report"),
        ("POST", "/api/v1/users/usr_7/follow"), ("DELETE", "/api/v1/users/usr_7/follow"),
    ]
    assert by_path[3][2]["Idempotency-Key"] == "idem-redeem"
    assert by_path[4][2]["Idempotency-Key"] == "idem-checkout"
    assert by_path[4][3] == {"pack_id": "pack_1200"}
    assert by_path[26][3] == {"content": "Crisp focus!", "is_danmaku": True}
    assert by_path[27][3] == {"content": "Thanks!", "is_danmaku": False, "parent_id": "cmt_1"}
    assert [by_path[i][3] for i in (29, 30, 31)] == [{"vote": "up"}, {"vote": "down"}, {"vote": "none"}]


@pytest.mark.parametrize("token,call,expected_code", [
    (None, lambda c: c.get_me(), "not_signed_in"),
    ("tok", lambda c: c.create_checkout("pack_invalid"), "invalid_pack"),
    ("tok", lambda c: c.post_comment("w1", "hi", parent_id="c1", is_danmaku=True), "danmaku_reply_not_allowed"),
    ("tok", lambda c: c.report_work("w1", "not_a_canonical_reason"), "invalid_request"),
    ("tok", lambda c: c.vote_comment("c1", "sideways"), "invalid_request"),
])
def test_client_side_request_validation_and_token_requirements(token, call, expected_code):
    client = gc.GalleryClient(token=token, transport=lambda *a: _json_response({}))
    with pytest.raises(gc.GalleryClientError) as exc:
        call(client)
    assert exc.value.code == expected_code


def test_is_unmetered_network_override_safe_fallback_and_ttl(monkeypatch):
    try:
        gc.set_unmetered_network_checker(lambda: False)
        assert gc.is_unmetered_network() is False
        gc.set_unmetered_network_checker(lambda: True)
        assert gc.is_unmetered_network() is True
        gc.set_unmetered_network_checker(lambda: (_ for _ in ()).throw(RuntimeError("OS query failed")))
        assert gc.is_unmetered_network() is True
    finally:
        gc.set_unmetered_network_checker(None)
    assert isinstance(gc.is_unmetered_network(), bool)

    clock = FakeClock(100.0)
    probes, verdict = [], {"value": True}
    gc.clear_unmetered_network_cache()
    monkeypatch.setattr(gc.time, "monotonic", clock)
    attr = {"win32": "_is_unmetered_windows", "darwin": "_is_unmetered_macos"}.get(sys.platform, "_is_unmetered_linux")
    monkeypatch.setattr(gc, attr, lambda: probes.append(clock.now) or verdict["value"])
    try:
        assert gc.is_unmetered_network() is True and len(probes) == 1
        verdict["value"] = False
        clock.advance(gc.UNMETERED_CACHE_TTL_SEC - 1.0)
        assert gc.is_unmetered_network() is True and len(probes) == 1
        clock.advance(2.0)
        assert gc.is_unmetered_network() is False and len(probes) == 2
    finally:
        gc.clear_unmetered_network_cache()


def test_https_requests_and_tls_ssl_context_caching(monkeypatch, tmp_path):
    tls_calls, captured = 0, []

    def fake_https_handlers():
        nonlocal tls_calls
        tls_calls += 1
        return ("fake_proxy", "fake_https")

    class _FakeResp:
        status, headers = 200, {"Content-Type": "application/json"}

        def __enter__(self):
            return self

        def __exit__(self, *args):
            return False

        def read(self, limit=-1):
            return b'{"gallery_enabled":true}'

    class _FakeOpener:
        def open(self, req, timeout=None):
            captured.append((req.full_url, timeout))
            return _FakeResp()

    with monkeypatch.context() as patch:
        patch.setattr(gc, "https_handlers", fake_https_handlers)
        patch.setattr(gc.urllib.request, "build_opener", lambda *handlers: _FakeOpener())
        client = gc.GalleryClient(base_url="https://account.openfocus.top")
        assert client.get_config(force_refresh=True) == {"gallery_enabled": True}
        assert client.get_config(force_refresh=True) == {"gallery_enabled": True}
    assert tls_calls == 1
    assert captured == [("https://account.openfocus.top/api/v1/config", 5.0)] * 2

    for key in ("SSL_CERT_FILE", "SSL_CERT_DIR", "REQUESTS_CA_BUNDLE", "CURL_CA_BUNDLE"):
        monkeypatch.delenv(key, raising=False)
    tls.clear_ssl_context_cache()
    try:
        ctx1 = tls.create_ssl_context()
        assert tls.create_ssl_context() is ctx1
        ca_file = tmp_path / "custom.pem"
        ca_file.write_text("dummy", encoding="utf-8")
        monkeypatch.setenv("SSL_CERT_FILE", str(ca_file))
        ctx3 = tls.create_ssl_context()
        assert ctx3 is not ctx1 and tls.create_ssl_context() is ctx3
    finally:
        tls.clear_ssl_context_cache()


def test_comments_feed_query_and_boost_endpoint():
    calls = []

    def comment_transport(method, url, _h, body, _t):
        calls.append((method, url, body))
        if method == "GET":
            return _json_response({"items": [{"id": "c1", "content": "Hello", "translated_content": "你好", "translated_lang": "zh"}]})
        return _json_response({"comment": {"id": "c2"}}, status=201)

    c_client = gc.GalleryClient(token="tok", transport=comment_transport)
    c_client.get_comments("w1")
    c_client.get_comments("w1", lang="zh-CN", danmaku=True)
    c_client.post_comment("w1", "Nice focus stack!", is_danmaku=True, client_lang="en_US")
    assert "lang=" not in urllib.parse.urlparse(calls[0][1]).query
    q2 = urllib.parse.parse_qs(urllib.parse.urlparse(calls[1][1]).query)
    assert q2["lang"] == ["zh"] and q2["danmaku"] == ["1"]
    posted_body = json.loads(calls[2][2].decode("utf-8"))
    assert posted_body["client_lang"] == "en" and posted_body["is_danmaku"] is True

    urls: list[str] = []
    f_client = gc.GalleryClient(transport=lambda _m, u, *_a: urls.append(u) or _json_response({"items": [], "next_cursor": None}))
    f_client.get_feed(tag="insects", q="jumping spider")
    f_client.get_feed(tag="insects", q="   ")
    assert urllib.parse.parse_qs(urllib.parse.urlsplit(urls[0]).query)["q"] == ["jumping spider"]
    assert "q" not in urllib.parse.parse_qs(urllib.parse.urlsplit(urls[1]).query)

    recorded = []
    boost_client = gc.GalleryClient(
        token="tok-boost",
        transport=lambda m, u, h, b, _t: recorded.append((m, u, dict(h), json.loads(b.decode("utf-8"))))
        or _json_response({"work_id": "wrk_boost_1", "showcase_impressions_remaining": 500, "points_balance": 300}),
    )
    res = boost_client.boost_work("wrk_boost_1", package_id="boost_500", impressions=500, points=200,
                                  idempotency_key="idem-boost-1")
    assert res["showcase_impressions_remaining"] == 500 and len(recorded) == 1
    assert recorded[0][0] == "POST" and urllib.parse.urlsplit(recorded[0][1]).path == "/api/v1/works/wrk_boost_1/boost"
    assert recorded[0][2]["Idempotency-Key"] == "idem-boost-1" and recorded[0][2]["Authorization"] == "Bearer tok-boost"
    assert recorded[0][3] == {"package_id": "boost_500", "impressions": 500, "points": 200}

    with pytest.raises(gc.GalleryClientError) as bad_exc:
        boost_client.boost_work("wrk_boost_1")
    assert bad_exc.value.code == "invalid_request"

    not_deployed = gc.GalleryClient(
        token="tok-boost",
        transport=lambda *_a: gc.HttpResponse(status=404, headers={}, body=b'{"error":"not_found"}'),
    )
    with pytest.raises(gc.GalleryClientError) as unavail_exc:
        not_deployed.boost_work("wrk_boost_1", package_id="boost_100", impressions=100, points=50)
    assert unavail_exc.value.code == "boost_unavailable" and unavail_exc.value.points_deducted is False


def test_gallery_client_retries_once_on_401_and_notifies_on_session_expiry():
    state = {"token": "expired-tok", "signed_in": True, "refresh_calls": 0}
    seen_auth, invalidated = [], []

    class FakeAccount:
        def is_signed_in(self):
            return state["signed_in"]

        def token(self, *, deadline=None):
            return state["token"] if state["signed_in"] else None

        def refresh(self, *, _expected_token=None, _deadline=None):
            state["refresh_calls"] += 1
            state["token"] = "fresh-tok"
            return True

    def transport(method, url, headers, body, timeout):
        seen_auth.append(headers.get("Authorization"))
        if headers.get("Authorization") == "Bearer expired-tok":
            return _json_response({"error": "unauthorized"}, status=401)
        return _json_response({"user_id": "u1", "points_balance": 100})

    client = gc.GalleryClient(account_client=FakeAccount(), transport=transport,
                              on_session_invalidated=lambda: invalidated.append(True))
    assert client.get_me()["user_id"] == "u1"
    assert state["refresh_calls"] == 1 and seen_auth == ["Bearer expired-tok", "Bearer fresh-tok"] and invalidated == []

    class ExpiringAccount(FakeAccount):
        def token(self, *, deadline=None):
            return "dead-tok" if state["signed_in"] else None

        def refresh(self, *, _expected_token=None, _deadline=None):
            state["signed_in"] = False
            raise account_client.AccountError("http", status=401)

    state["signed_in"] = True
    expiring = gc.GalleryClient(account_client=ExpiringAccount(),
                                transport=lambda *_a: _json_response({"error": "unauthorized"}, status=401),
                                on_session_invalidated=lambda: invalidated.append("expired"))
    with pytest.raises(gc.GalleryClientError) as exc:
        expiring.get_me()
    assert exc.value.code == "unauthorized" and invalidated == ["expired"]


def test_dynamic_server_report_reasons_accepted_while_malformed_and_unlisted_rejected():
    submitted: list[tuple[str, dict[str, Any]]] = []

    def transport(method, url, headers, body, timeout):
        path = urllib.parse.urlsplit(url).path
        if path.endswith("/api/v1/config"):
            return _json_response({
                "report_reasons": ["misleading_caption", "bad reason!"],
                "report_reason_catalog": [
                    {"key": "ai_unlabeled", "labels": {"en": "Unlabeled AI"}},
                    {"key": "disabled_reason", "enabled": False},
                ],
            })
        submitted.append((path, json.loads(body.decode("utf-8"))))
        return _json_response({"ok": True})

    client = gc.GalleryClient(token="tok", transport=transport)
    with pytest.raises(gc.GalleryClientError) as pre:
        client.report_work("w1", "misleading_caption")
    assert pre.value.code == "invalid_request"

    client.get_config(force_refresh=True)
    client.report_work("w1", "misleading_caption", detail="Wrong lens metadata")
    client.report_comment("c1", "ai_unlabeled")
    assert submitted == [
        ("/api/v1/gallery/works/w1/report", {"reason": "misleading_caption", "detail": "Wrong lens metadata"}),
        ("/api/v1/gallery/comments/c1/report", {"reason": "ai_unlabeled"}),
    ]

    for invalid in ("bad reason!", "disabled_reason", "", "   ", "not_in_catalog", "spam_advertising"):
        for call in (lambda inv=invalid: client.report_work("w1", inv),
                     lambda inv=invalid: client.report_comment("c1", inv)):
            with pytest.raises(gc.GalleryClientError) as err:
                call()
            assert err.value.code == "invalid_request"
    assert len(submitted) == 2

    client.set_allowed_report_reasons([])
    client.report_work("w1", "spam_advertising")
    assert submitted[-1] == ("/api/v1/gallery/works/w1/report", {"reason": "spam_advertising"})
