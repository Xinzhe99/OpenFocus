"""Tests for ReportClient protocol, bundle sanitization, lock ownership, and concurrency."""
from concurrent.futures import ThreadPoolExecutor
from contextlib import contextmanager
import errno
import io
import json
import logging
import multiprocessing
import os
import stat
import sys
import threading
import time
from types import SimpleNamespace
from unittest.mock import patch
import urllib.parse
import zipfile

import pytest

from tests._support import FakeClock
from utils import report_bundle, report_client, reporting
from utils.report_client import MAX_BUNDLE_BYTES, ReportClient, ReportError, automatic_snapshot, revoke_automatic


class Response:
    def __init__(self, status, data):
        self.status, self.data = status, json.dumps(data).encode()

    def __enter__(self):
        return self

    def __exit__(self, *args):
        pass

    def read(self, limit):
        return self.data[:limit]


class Server:
    def __init__(self, fail_uploads=0, *, block=None, entered=None, release=None):
        self.requests, self.fail_uploads, self.creations = [], fail_uploads, 0
        self.block, self.entered, self.release = block, entered, release

    def open(self, request, timeout):
        self.requests.append((request, timeout))
        if not request.get_header("User-agent", "").startswith("OpenFocus/"):
            raise OSError("gateway rejected unknown client")
        if request.method == self.block:
            self.entered.set()
            if not self.release.wait(5):
                raise AssertionError("request barrier timed out")
        if request.method == "POST":
            self.creations += 1
            return Response(201, {"id": f"report-{self.creations}", "upload_token": f"one-use-{self.creations}"})
        if self.fail_uploads:
            self.fail_uploads -= 1
            raise OSError("private URL and secret")
        return Response(200, {"ok": True, "bytes": len(request.data)})


def _posts(server):
    return [req for req, _ in server.requests if req.method == "POST"]


def _event(name, fields):
    return f"2026-11-10 10:11:12,123 INFO pid=1 thread=Main session=x operation=x openfocus: event={name} {json.dumps(fields)}\n"


def _contents(bundle):
    with zipfile.ZipFile(io.BytesIO(bundle.data)) as archive:
        return {name: json.loads(archive.read(name)) for name in archive.namelist()}


def _build_bundle(log_text="", crash_text="", facts=None, **kwargs):
    return report_bundle.build_report_bundle(log_text=log_text, crash_text=crash_text, facts=facts or {}, **kwargs)


def _bundle(log_text="", crash_text="", facts=None, **kwargs):
    return _contents(_build_bundle(log_text, crash_text, facts, **kwargs))


def _public(bundle, contents):
    return repr(contents) + bundle.subject + bundle.summary + bundle.log_excerpt


def _queue_state(directory):
    return json.loads((directory / "reports.json").read_text(encoding="utf-8"))


def _native_report(title, frames, directory="/home/alice", address="0x123"):
    crash = (f"{title}\nThread 0x999:\n  File \"/secret/registration.py\", line 99 in align\n"
             f"Current thread {address} (most recent call first):\n"
             + "".join(f'  File "{directory}/{name}", line {line} in {fn}\n' for name, line, fn in frames)
             + '  File "/private/token-xyz.py", line 2 in privateperson@example.com\nExtension modules: token-xyz\n')
    old = 'Traceback (most recent call last):\n  File "x", line 2, in x\nValueError: old secret\n'
    return _build_bundle(old, crash)


class _WindowsOS:
    name = "nt"

    def __getattr__(self, name):
        return getattr(os, name)


def _start_together(ready, start):
    ready.put(True)
    if not start.wait(10):
        raise RuntimeError("start barrier timed out")


def _enqueue_process(directory, ready, start, result, marker):
    try:
        client = ReportClient(directory)
        _start_together(ready, start)
        client.enqueue({"source": "manual", "subject": marker}, marker.encode())
        result.put(("ok", client.installation_id))
    except Exception as exc:
        result.put(("error", repr(exc)))


def _retry_process(directory, ready, start, result, requests, entered=None, release=None):
    class ProcessServer(Server):
        def open(self, request, timeout):
            requests.put(request.method)
            return super().open(request, timeout)

    try:
        client = ReportClient(directory)
        client._opener = ProcessServer(block="POST" if entered else None, entered=entered, release=release)
        if ready is not None:
            _start_together(ready, start)
        result.put(("ok", client.retry_pending()))
    except Exception as exc:
        result.put(("error", repr(exc)))


def _hold_delivery(directory, acquired, release):
    with ReportClient(directory)._delivery_lock():
        acquired.set()
        release.wait(10)


def _join(processes):
    for process in processes:
        process.join(10)
        if process.is_alive():
            process.terminate()
            process.join(5)
            pytest.fail("report worker did not finish")
        assert process.exitcode == 0


def _run_process_pair(ctx, directory, target, worker_args):
    ready, start, result = ctx.Queue(), ctx.Event(), ctx.Queue()
    workers = [ctx.Process(target=target, args=(str(directory), ready, start, result, *args))
               for args in worker_args]
    for worker in workers:
        worker.start()
    try:
        for _ in workers:
            assert ready.get(timeout=10)
        start.set()
        outcomes = [result.get(timeout=10) for _ in workers]
    finally:
        start.set()
        _join(workers)
    assert all(status == "ok" for status, _ in outcomes), outcomes
    return [value for _, value in outcomes]


@contextmanager
def _paused_retry(client, entered, release, **kwargs):
    with ThreadPoolExecutor(max_workers=2) as pool:
        retry = pool.submit(client.retry_pending, **kwargs)
        try:
            assert entered.wait(5)
            yield pool
        finally:
            release.set()
        assert retry.result(timeout=5) == 0


def test_protocol_and_no_network_on_construction(tmp_path):
    with patch("urllib.request.OpenerDirector.open", side_effect=AssertionError("unexpected network")):
        client = ReportClient(tmp_path)
        installation_id = client.installation_id
    server = client._opener = Server()
    assert client.submit({"source": "manual"}, b"zip data", "account-secret", owner_id="user-a") == "sent"
    assert client.pending_count == 0
    post, put = (item[0] for item in server.requests)
    assert post.method == "POST" and json.loads(post.data) == {"source": "manual", "installation_id": installation_id}
    assert post.get_header("Authorization") == "Bearer account-secret"
    assert put.method == "PUT" and put.data == b"zip data" and put.get_header("Authorization") is None
    assert put.get_header("Content-type") == "application/zip"
    assert urllib.parse.parse_qs(urllib.parse.urlsplit(put.full_url).query) == {"token": ["one-use-1"]}
    assert all(0 < t <= 5 for _, t in server.requests) and ReportClient(tmp_path).installation_id == installation_id


def test_failed_upload_backoff_caps_and_manual_priority(tmp_path):
    clock = FakeClock(1000)
    client, server = ReportClient(tmp_path, clock=clock), Server(fail_uploads=2)
    client._opener = server
    assert client.submit({"source": "manual"}, b"bundle", "account-secret", owner_id="user-a") == "queued"
    state = (tmp_path / "reports.json").read_text()
    assert "account-secret" not in state and "one-use-1" not in state
    client = ReportClient(tmp_path, clock=clock)
    client._opener = server
    for dt, ret, creations in ((0, 0, 1), (60, 0, 2), (119, 0, 2), (1, 1, 3)):
        clock.advance(dt)
        assert client.retry_pending("account-secret", owner_id="user-a") == ret and server.creations == creations
    assert client.pending_count == 0 and len({r.full_url for r, _ in server.requests if r.method == "PUT"}) == 3

    cap_dir, cap_clock = tmp_path / "cap", FakeClock(0)
    cap_c = ReportClient(cap_dir, clock=cap_clock)
    cap_c._opener = Server(fail_uploads=100)
    for subject in ("first", "second", "third", "fourth"):
        assert cap_c.submit({"subject": subject}, b"zip") == "queued"
    assert [entry["metadata"]["subject"] for entry in _queue_state(cap_dir)["pending"]] == ["second", "third", "fourth"]
    cap_clock.now = 60
    assert cap_c.retry_pending() == 0
    cap_clock.now = 180
    assert cap_c.retry_pending() == 0 and cap_c.pending_count == 0 and cap_c._opener.creations == 10

    prio = ReportClient(tmp_path / "prio")
    for name in ("first", "second", "third"):
        prio.enqueue({"source": "manual", "subject": name}, b"manual")
    assert prio.enqueue({"source": "auto", "subject": "background"}, b"auto") == "dropped"
    prio._opener = Server()
    assert prio.retry_pending() == 3
    assert [json.loads(r.data)["subject"] for r in _posts(prio._opener)] == ["first", "second", "third"]


def test_bounds_private_storage_interrupted_and_owner_validation(tmp_path):
    client = ReportClient(tmp_path / "private", timeout=100)
    with pytest.raises(ReportError, match="2 MiB"):
        client.submit({}, b"x" * (MAX_BUNDLE_BYTES + 1))
    for meta in ({"token": "secret"}, {"summary": "x" * 16384}):
        with pytest.raises(ReportError, match="metadata"):
            client.submit(meta, b"zip")
    with pytest.raises(ReportError):
        client.submit({}, b"zip", "token")
    with pytest.raises(ReportError):
        client.retry_pending(owner_id="user-a")
    assert client.pending_count == 0
    client._opener = Server(fail_uploads=1)
    assert client.submit({}, b"zip", "account-secret", owner_id="user-a") == "queued"
    if os.name != "nt":
        assert stat.S_IMODE((tmp_path / "private" / "reports.json").stat().st_mode) == 0o600
        assert stat.S_IMODE((tmp_path / "private").stat().st_mode) == 0o700
    assert client._opener.requests[0][1] == 5

    int_dir, clock = tmp_path / "int", FakeClock(0)
    int_c = ReportClient(int_dir, clock=clock)
    int_c._opener = Server(fail_uploads=10)
    int_c.submit({}, b"zip")
    p = int_dir / "reports.json"
    st = _queue_state(int_dir)
    st["pending"][0]["attempts"] = 3
    p.write_text(json.dumps(st))
    clock.now = 1000
    assert int_c.retry_pending() == 0 and int_c.pending_count == 0 and int_c._opener.creations == 1


def test_owner_scope_offline_queue_and_auto_filters(tmp_path):
    clock = FakeClock(0)
    client = ReportClient(tmp_path / "owners", clock=clock)
    server = client._opener = Server(fail_uploads=2)
    assert client.submit({"subject": "anonymous"}, b"zip") == "queued"
    assert client.submit({"subject": "account"}, b"zip", "token-a", owner_id="user-a") == "queued"
    clock.now = 60
    assert client.retry_pending("token-b", owner_id="user-b") == 1
    assert json.loads(_posts(server)[-1].data)["subject"] == "anonymous" and _posts(server)[-1].get_header("Authorization") is None
    assert client.pending_count == 1 and client.retry_pending() == 0 and client.pending_count == 1
    assert client.retry_pending("new-token-a", owner_id="user-a") == 1
    assert _posts(server)[-1].get_header("Authorization") == "Bearer new-token-a" and client.pending_count == 0

    off = ReportClient(tmp_path / "offline")
    with patch("urllib.request.OpenerDirector.open", side_effect=AssertionError("unexpected network")):
        assert off.enqueue({"subject": "offline"}, b"zip", owner_id="user-a") == "queued"
    st = _queue_state(tmp_path / "offline")
    assert st["pending"][0]["owner_id"] == "user-a" and st["pending"][0]["attempts"] == 0
    off._opener = Server()
    assert off.retry_pending() == 0 and off.retry_pending("token-b", owner_id="user-b") == 0 and not off._opener.requests
    assert off.retry_pending("token-a", owner_id="user-a") == 1
    assert off._opener.requests[0][0].get_header("Authorization") == "Bearer token-a"
    assert off.pending_count == 0

    auto = ReportClient(tmp_path / "auto")
    auto.enqueue({"source": "auto"}, b"auto")
    auto.enqueue({"source": "manual"}, b"manual")
    auto._opener = Server()
    assert auto.retry_pending(include_auto=False) == 1
    assert [json.loads(r.data)["source"] for r in _posts(auto._opener)] == ["manual"]
    pend = _queue_state(tmp_path / "auto")["pending"]
    assert len(pend) == 1 and pend[0]["metadata"]["source"] == "auto" and pend[0]["attempts"] == 0
    assert auto.retry_pending(include_auto=True) == 1 and auto.pending_count == 0


def test_discard_automatic_and_enqueue_and_submit_variants(tmp_path):
    c1 = ReportClient(tmp_path / "discard")
    c1.enqueue({"source": "auto"}, b"auto", owner_id="user-a")
    c1.enqueue({"source": "manual"}, b"manual")
    c1.enqueue({"source": "auto"}, b"auto-anonymous")
    with patch("urllib.request.OpenerDirector.open", side_effect=AssertionError("unexpected network")):
        assert c1.discard_automatic() == 2 and c1.discard_automatic() == 0
    assert ReportClient(tmp_path / "discard").pending_count == 1
    assert [entry["metadata"]["source"] for entry in _queue_state(tmp_path / "discard")["pending"]] == ["manual"]
    c1._opener = Server()
    assert c1.retry_pending() == 1 and json.loads(c1._opener.requests[0][0].data)["source"] == "manual"

    c2 = ReportClient(tmp_path / "fail_res")
    c2._opener, observed = Server(), []

    def unavailable():
        observed.append(_queue_state(tmp_path / "fail_res")["pending"][0]["owner_id"])
        raise OSError("private token response")

    assert c2.enqueue_and_submit({"source": "auto"}, b"zip", owner_id="user-a", token_resolver=unavailable) == "queued"
    assert not c2._opener.requests and observed == ["user-a"]
    assert c2.retry_pending("other-token", owner_id="user-b") == 0 and c2.retry_pending("token-a", owner_id="user-a") == 1

    c3 = ReportClient(tmp_path / "opt_out")
    c3._opener = Server()
    started, release = threading.Event(), threading.Event()

    def resolve():
        started.set()
        assert release.wait(5)
        return "token-a"

    with ThreadPoolExecutor(max_workers=2) as pool:
        worker = pool.submit(c3.enqueue_and_submit, {"source": "auto"}, b"zip",
                             owner_id="user-a", token_resolver=resolve)
        try:
            assert started.wait(5)
            assert pool.submit(c3.discard_automatic).result(timeout=2) == 1
        finally:
            release.set()
        assert worker.result(timeout=5) == "dropped"
    assert not c3._opener.requests

    c4 = ReportClient(tmp_path / "send")
    c4._opener = Server()
    assert c4.enqueue_and_submit({}, b"zip", owner_id="user-a", token_resolver=lambda: "token-a") == "sent"
    assert c4.enqueue_and_submit({}, b"zip") == "sent"
    posts = _posts(c4._opener)
    assert posts[0].get_header("Authorization") == "Bearer token-a" and posts[1].get_header("Authorization") is None


@pytest.mark.parametrize("signed_in,token", [(False, None), (True, None), (True, "invalid"), (True, "token-a")])
def test_account_default_retry_never_sends_anonymous_automatic(reporting_client, signed_in, token):
    client = reporting_client
    client.enqueue({"source": "auto", "subject": "anonymous"}, b"auto")
    client.enqueue({"source": "manual", "subject": "manual"}, b"manual")
    client.enqueue({"source": "auto", "subject": "account"}, b"account", owner_id="user-a")

    class Account:
        def current_user(self):
            return {"id": "user-a"} if signed_in else None

        def token(self, *, expected_owner):
            if token == "invalid":
                from utils.account_client import AccountError
                raise AccountError("invalid_session")
            assert expected_owner == "user-a"
            return token

    reporting.retry_reports(Account(), include_auto=True, account_only_auto=True)
    subjects = [json.loads(req.data)["subject"] for req in _posts(client._opener)]
    assert "manual" in subjects and "anonymous" not in subjects
    assert ("account" in subjects) == (signed_in and token == "token-a")
    assert client.pending_count == (1 if signed_in and token == "token-a" else 2)


@pytest.fixture
def reporting_client(tmp_path, monkeypatch):
    client = ReportClient(tmp_path / "reports")
    client._opener = Server()
    monkeypatch.setattr(reporting, "ReportClient", lambda _path: client)
    return client


def test_explicit_opt_in_retries_anonymous_automatic(reporting_client):
    reporting_client.enqueue({"source": "auto"}, b"auto")
    reporting.retry_reports(SimpleNamespace(current_user=lambda: None), include_auto=True)
    post, = _posts(reporting_client._opener)
    assert json.loads(post.data)["source"] == "auto"
    assert post.get_header("Authorization") is None
    assert reporting_client.pending_count == 0


def test_account_default_send_rejects_signed_out_session(reporting_client):
    account = SimpleNamespace(current_user=lambda: None, is_signed_in=lambda: False)
    with pytest.raises(ReportError):
        reporting.send_bundle(None, source="auto", locale="en", account=account, require_account=True)
    assert not reporting_client._opener.requests
    assert reporting_client.pending_count == 0


def test_source_run_automatic_reports_are_skipped(reporting_client, monkeypatch):
    monkeypatch.setattr(reporting, "build_channel", lambda: "development")
    account = SimpleNamespace(current_user=lambda: None, is_signed_in=lambda: False)
    assert reporting.send_bundle(None, source="auto", locale="en", account=account) is None
    assert not reporting_client._opener.requests
    assert reporting_client.pending_count == 0


def test_report_metadata_marks_development(reporting_client, monkeypatch):
    monkeypatch.setattr(reporting, "build_channel", lambda: "development")
    bundle = SimpleNamespace(fingerprint="f" * 64, platform="windows", subject="s", summary="m", log_excerpt="l", occurred_at=1)
    metadata = reporting.report_metadata(bundle, source="manual", locale="en")
    assert metadata["build_channel"] == "development"
    assert reporting_client.submit(metadata, b"zip") == "sent"
    post, = _posts(reporting_client._opener)
    assert json.loads(post.data)["build_channel"] == "development"
    with pytest.raises(ReportError, match="metadata"):
        reporting_client.enqueue({"build_channel": "secret"}, b"zip")


def test_logged_failure_queues_sanitized_evidence_without_replacing_exception(qapp, tmp_path, monkeypatch):
    from PyQt6.QtCore import QSettings
    from core.registration import RegistrationCancelled
    from core.resource_policy import ResourceLimitError
    from ui import report_retry
    from utils import logging_setup
    from utils.settings_store import REPORTS_AUTO_SEND_KEY, REPORTS_CHOICE_KEY

    settings = QSettings(str(tmp_path / "settings.ini"), QSettings.Format.IniFormat)
    settings.setValue(REPORTS_AUTO_SEND_KEY, True)
    settings.setValue(REPORTS_CHOICE_KEY, "explicit")
    settings.sync()
    monkeypatch.setattr(report_retry, "user_data_dir", lambda: tmp_path)
    monkeypatch.setattr(report_retry.diagnostics, "system_facts", lambda: {})
    monkeypatch.setattr(logging_setup, "session_log_excerpt", lambda _limit: "")
    handler = report_retry._FailureReports(SimpleNamespace(window=lambda: None, queued=SimpleNamespace(emit=lambda: None)), settings)
    logger = logging_setup.get_logger()
    logger.addHandler(handler)
    try:
        with pytest.raises(RegistrationCancelled):
            with logging_setup.log_operation("source_decode", cancel_on=(RegistrationCancelled,)):
                raise RegistrationCancelled()
        client = ReportClient(tmp_path / "reports")
        assert client.pending_count == 0
        failure = ResourceLimitError("private photo path", admission={"required_bytes": 1024})
        with pytest.raises(ResourceLimitError, match="private photo path") as raised:
            with logging_setup.log_operation("render"):
                raise failure
        assert raised.value is failure
    finally:
        logger.removeHandler(handler)
        handler.close()
    client._opener = Server()
    assert client.retry_pending() == 1
    post, = _posts(client._opener)
    metadata = json.loads(post.data)
    assert "private photo path" not in repr(metadata)
    event, = json.loads(metadata["log_excerpt"])
    assert event["parameters"]["error"]["kind"] == "ResourceLimitError"
    assert event["parameters"]["admission"]["required_bytes"] == 1024


@pytest.mark.parametrize("signed_in,account_only,expected", [(False, True, False), (True, True, True), (False, False, True)])
def test_shutdown_delivers_already_queued_errors_under_original_scope(qapp, tmp_path, monkeypatch, reporting_client,
                                                                     signed_in, account_only, expected):
    from ui import shutdown_reports

    owner = "user-a" if signed_in else None
    reporting_client.enqueue({"source": "auto"}, b"zip", owner_id=owner)
    account = SimpleNamespace(is_signed_in=lambda: signed_in,
                              current_user=lambda: {"id": owner} if owner else None, token=lambda **_kw: "test-token")
    monkeypatch.setattr(shutdown_reports, "AccountClient", lambda: account)
    monkeypatch.setattr(shutdown_reports, "user_data_dir", lambda: tmp_path)
    shutdown_reports._ShutdownReport(None, True, account_only, opted_out=False)._run()
    assert bool(reporting_client._opener.requests) == expected
    assert reporting_client.pending_count == (0 if expected else 1)
    if expected:
        post, = _posts(reporting_client._opener)
        assert post.get_header("Authorization") == ("Bearer test-token" if owner else None)


@pytest.mark.parametrize("opted_out", [False, True])
def test_shutdown_retains_staged_sign_in_report_until_explicit_opt_out(qapp, tmp_path, monkeypatch, reporting_client, opted_out):
    from ui import shutdown_reports

    assert reporting_client.enqueue({"source": "auto"}, b"zip", sign_in=True) == "queued"
    monkeypatch.setattr(shutdown_reports, "user_data_dir", lambda: tmp_path)
    shutdown_reports._ShutdownReport(SimpleNamespace(current_user=lambda: None), False, False, opted_out=opted_out)._run()
    assert not reporting_client._opener.requests
    assert reporting_client.pending_count == (0 if opted_out else 1)


def test_bundle_allowlists_events_facts_and_all_metadata():
    secret = "privateperson@example.com token-xyz /home/private/photo.png"
    valid_shape = {"shape": [100, 200, 3], "count": 3, "dtype": "uint8"}
    fields = {
        "path": secret, "sha256": secret, "parameters": {"radius": 4, "path": secret}, "shape": [100, 200, 3],
        "frame_count": 3, "total_bytes": 60000, "first_dtype": secret, "message": secret,
        "frame_shapes": [valid_shape, {"shape": [4, 5], "count": 1, "dtype": secret}],
    }
    trace = ('Traceback (most recent call last):\n  File "/home/private/secret_photo.py", line 31, in secret_function\n'
             f'    secret_source_code()\nValueError: {secret}\n')
    facts = {"OpenFocus": "1.77.0", "python": "3.12.1", "cpu_count": 8, "machine": "x86_64",
             "platform": secret, "log": secret, "numpy": "1.2" + secret}
    bundle = _build_bundle(_event("render.started", fields) + _event(secret, fields) + trace, facts=facts)
    contents = _contents(bundle)
    public = _public(bundle, contents)
    assert all(p not in public for p in (secret, "privateperson", "token-xyz", "photo.png",
                                         "secret_photo.py", "secret_function", "secret_source_code", "sha256"))
    assert contents["system.json"]["OpenFocus"] == "1.77.0"
    assert "numpy" not in contents["system.json"]
    assert contents["events.json"] == [{
        "timestamp": "2026-11-10T10:11:12.123", "event": "render.started",
        "parameters": {"parameters": {"radius": 4}, "shape": [100, 200, 3], "frame_count": 3,
                       "total_bytes": 60000, "frame_shapes": [valid_shape]},
    }]
    assert contents["error.json"] == {"kind": "ValueError", "stack_lines": [31]}
    assert bundle.has_error


@pytest.mark.parametrize("log_text,crash_text,expected", [
    (_event("render.completed", {}), "", False),
    (_event("new_stage.failed", {}), "", True),
    ("Traceback (most recent call last):\nValueError: secret\n", "", True),
    ("", "native crash text", True),
], ids=["completed", "failed", "traceback", "crash"])
def test_error_detection_for_failed_unhandled_and_crash(log_text, crash_text, expected):
    assert report_bundle.session_has_error(log_text, crash_text) is expected


def test_general_report_excludes_sign_in_evidence():
    evidence = {"method": "email", "stage": "exchange", "category": "network",
                "run_id": "A" * 22, "edge_request_id": "0123456789abcdef-IAD"}
    bundle = _build_bundle(_event("account_sign_in.failed", evidence))
    contents = _contents(bundle)
    assert contents["events.json"] == []
    public = _public(bundle, contents)
    assert all(value not in public for value in ("account_sign_in.failed", evidence["run_id"], evidence["edge_request_id"]))
    assert not bundle.has_error


def test_fingerprint_normalizes_and_excludes_version():
    def trace(path, message, kind="ValueError"):
        return f'Traceback (most recent call last):\n  File "{path}/engine.py", line 12, in render\n{kind}: {message}\n'

    first = _build_bundle(trace("/home/alice", "bad 123 /tmp/a"), facts={"OpenFocus": "1.0"})
    same = _build_bundle(trace("/home/bob", "BAD 456 /tmp/b"), facts={"OpenFocus": "9.0"})
    other = _build_bundle(trace("/home/bob", "BAD 456 /tmp/b", "TypeError"))
    assert first.fingerprint == same.fingerprint != other.fingerprint
    assert len(first.fingerprint) == 64


def test_numeric_values_shapes_and_version_fields_are_bounded():
    contents = _bundle(_event("render.started", {
        "shape": [1, 2, 3, 4, 5], "first_shape": [1, "secret"], "frame_count": float("nan"), "frames": True,
        "seconds": 10**30, "frame_shapes": [{"shape": [1, 2], "count": True, "dtype": "uint8"}],
    }), facts={"python": "3.12.1secret", "cpu_count": True})
    assert contents["events.json"][0]["parameters"] == {}
    assert "python" not in contents["system.json"] and "cpu_count" not in contents["system.json"]


def test_rejects_oversized_archive(monkeypatch):
    monkeypatch.setattr(report_bundle, "MAX_BUNDLE_BYTES", 1)
    with pytest.raises(ValueError, match="2 MiB"):
        _build_bundle()


def test_bundle_events_overflow_fusion_history_and_hardware(monkeypatch):
    shapes = [{"shape": [i + 1, 20, 3], "count": 1, "dtype": "uint8"} for i in range(35)]
    events = _bundle(
        _event("stack_load.decoded", {"frame_count": 35, "frame_shapes": shapes})
        + _event("render.started", {"method": "stackmffv3", "registration": ["homography", "ecc"], "preview": True,
                                    "use_gpu": False, "cancelled": True, "parameters": {"smoothing": 4.0, "N": 3}})
        + _event("ui.action", {"control": "quick_preview", "value": True})
        + _event("ui.action", {"control": "private@example.com", "value": "private/path"})
    )["events.json"]
    assert events[0]["parameters"]["frame_count"] == 35 and len(events[0]["parameters"]["frame_shapes"]) == 32
    assert events[0]["parameters"]["frame_shapes_overflow"] == 3
    assert events[1]["parameters"] == {"method": "stackmffv3", "registration": ["homography", "ecc"], "preview": True,
                                       "use_gpu": False, "cancelled": True, "parameters": {"smoothing": 4.0, "N": 3}}
    assert events[2]["parameters"] == {"control": "quick_preview", "value": True} and events[3]["parameters"] == {}

    fevents = _bundle(
        _event("fusion.effective", {
            "origin": "render", "thread_count": 4, "exposure_reference_index": 1, "fusion_order": [0, 1], "registration": ["ecc"],
            "settings": {"algorithm": "stackmffv3", "exposure_match": True, "sharpen_output": True, "sharpen_strength": 160,
                         "sort_mode": "asc", "base_frame": "none", "tile_enabled": True, "tile_block_size": 1024,
                         "fusion_parameters": {"mode": "soft", "inference_scale": "dual", "path": "/private/photo.jpg"}},
            "sources": [{"index": 0, "shape": [10, 20, 3], "dtype": "uint8", "path": "/private/photo.jpg"},
                        {"index": 1, "shape": [10, 20, 3], "dtype": "uint8"}],
            "path": "/private/photo.jpg",
        })
        + _event("ui.action", {"control": "OpenFocus.ui_objs.action_save", "value": True})
        + _event("ui.gesture", {"control": "OpenFocus.preview", "action": "release", "points": [[1, 2], [3, 4]], "path": "/private/photo.jpg"})
    )["events.json"]
    s0 = fevents[0]["parameters"]["settings"]
    assert s0["exposure_match"] is True and s0["sharpen_output"] is True and s0["sharpen_strength"] == 160
    assert s0["fusion_parameters"] == {"mode": "soft", "inference_scale": "dual"}
    assert fevents[0]["parameters"]["fusion_order"] == [0, 1] and fevents[0]["parameters"]["sources"][1]["shape"] == [10, 20, 3]
    assert fevents[1]["parameters"]["control"] == "OpenFocus.ui_objs.action_save" and fevents[2]["parameters"]["points"] == [[1, 2], [3, 4]]
    assert "/private/photo.jpg" not in repr(fevents)
    assert all(report_bundle._numeric_fields(d) == {} for d in (
        {"sharpen_strength": 201}, {"sharpen_strength": True}, {"inference_scale": "/private/photo.jpg"}))

    with monkeypatch.context() as m:
        m.setattr(report_bundle, "_MAX_EVENTS", 2)
        c_trim = _bundle("...(older lines trimmed; export recent log tails for more context)...\n"
                         + "".join(_event("ui.action", {"control": "render", "index": i}) for i in range(3)))
        assert [ev["parameters"]["index"] for ev in c_trim["events.json"]] == [1, 2]
        assert c_trim["capture.json"] == {"events_omitted": 1, "log_tail_trimmed": True}

    hw = _bundle(
        'Traceback (most recent call last):\n  File "/private/workers.py", line 42, in run\n'
        '  File "/private/workers.py", line 43, in secret_function\n'
        '  File "/private/photo.png", line 44, in run\nValueError: private@example.com\n',
        facts={"ram": "16.0 GB total, 8.5 GB free", "gpu": "NVIDIA GeForce RTX 4090", "gpu (neural acceleration)": True})
    system = hw["system.json"]
    assert (system["ram_total_gib"], system["ram_free_gib"], system["gpu_model"]) == (16.0, 8.5, "NVIDIA GeForce RTX 4090")
    assert system["gpu_accelerated"] is True
    assert hw["error.json"]["stack"] == [{"file": "workers.py", "line": 42, "function": "run"}] and "private" not in repr(hw)
    safe = _bundle(facts={"ram": "16.0 GB total, private free", "gpu": "NVIDIA GeForce RTX 4090 private"})["system.json"]
    assert "gpu_model" not in safe and "ram_total_gib" not in safe


def test_live_session_error_survives_missing_log_and_isolated_inputs(monkeypatch):
    monkeypatch.setattr(report_bundle.logging_setup, "session_had_error", lambda: True)
    monkeypatch.setattr(report_bundle.logging_setup, "session_log_excerpt", lambda _limit: "")
    assert report_bundle.session_has_error(crash_text="")
    bundle = report_bundle.build_report_bundle(crash_text="", facts={})
    assert bundle.has_error
    assert bundle.subject == "Error: diagnostic report"
    assert _contents(bundle)["error.json"]["kind"] == "Error"
    assert not report_bundle.session_has_error(log_text="", crash_text="")
    assert not _build_bundle().has_error
    assert report_bundle.session_has_error(log_text="", crash_text="native crash")


def test_native_crash_safe_frames_and_fingerprint():
    frames = [("workers.py", 42, "run"), ("registration.py", 99, "align")]
    first = _native_report("Fatal Python error: Segmentation fault", frames)
    same = _native_report("Fatal Python error: Segmentation fault", frames, "C:\\Users\\bob", "0x777")
    other = _native_report("Windows fatal exception: access violation", frames)
    assert first.fingerprint == same.fingerprint != other.fingerprint
    contents = _contents(first)
    assert contents["error.json"] == {
        "kind": "Crash", "native_kind": "segmentation_fault", "stack_lines": [99, 42],
        "stack": [{"file": "registration.py", "line": 99, "function": "align"}, {"file": "workers.py", "line": 42, "function": "run"}],
    }
    assert "segmentation_fault" in first.summary
    public = _public(first, contents)
    assert all(secret not in public for secret in ("alice", "privateperson", "token-xyz", "0x123", "/secret", "old secret"))


def test_native_top_frames_and_selection_precedence():
    frames = [("workers.py", n, "run") for n in range(1, 16)]
    title = "Fatal Python error: Aborted"
    top = _native_report(title, frames)
    changed_top = _native_report(title, [("workers.py", 44, "run")] + frames[1:])
    changed_tail = _native_report(title, frames[:12] + [("workers.py", 80, "run")])
    assert changed_top.fingerprint != top.fingerprint == changed_tail.fingerprint
    assert _contents(top)["error.json"]["stack_lines"] == list(range(12, 0, -1))
    crash = 'Fatal Python error: Bus error\nThread 0x1:\n  File "workers.py", line 1 in run\n'
    assert _bundle(crash_text=crash)["error.json"] == {"kind": "Crash", "native_kind": "bus_error", "stack_lines": []}
    assert _bundle(crash_text="Fatal Python error: secret\n")["error.json"]["native_kind"] == "unknown"
    explicit = _bundle(crash_text=crash, exc=ValueError("private"))["error.json"]
    assert explicit["kind"] == "ValueError" and "native_kind" not in explicit
    assert _bundle(crash_text=title + "\nCurrent thread 0x")["error.json"]["stack_lines"] == []


def test_traceback_timestamp_requires_adjacent_error_header():
    trace = "Traceback (most recent call last):\nValueError: private\n"
    header = "2026-11-10 10:11:12,123 ERROR pid=1 thread=Main session=x operation=x openfocus: private\n"
    assert _bundle(header + trace)["error.json"]["timestamp"] == "2026-11-10T10:11:12.123"
    for text in (header + "intervening line\n" + trace, header.replace("ERROR", "INFO") + trace,
                 header.replace("2026-11-10", "2026-99-99") + trace, header + trace + trace):
        assert "timestamp" not in _bundle(text)["error.json"]


def test_child_and_admission_diagnostics_are_strictly_sanitized():
    secret = "privateperson@example.com /home/private/photo.png token-xyz"
    child = {"error_category": "resource_limit", "error_origin": "child_worker", "render_stage": "prepare"}
    admission = {"resource_status": "insufficient", "required_bytes": 3000, "available_ram_bytes": 2000,
                 "total_ram_bytes": 4000, "ram_ceiling": 500}
    frames = [("render_process.py", "run"), ("render_process.py", "_run_process"),
              ("render_process.py", "_render_child"), ("image_loader.py", "load_linear_raw_stack"),
              ("resource_policy.py", "plan_execution"), ("resource_policy.py", "require_memory")]
    trace = ("Traceback (most recent call last):\n"
             + "".join(f'  File "/home/private/{file}", line {line}, in {function}\n'
                       for line, (file, function) in enumerate(frames, start=10))
             + f"core.resource_policy.ResourceLimitError: {secret}\n")
    text = (_event("render_child_error", dict(child, message=secret, control="secret_identifier", required_bytes=42))
            + _event("resource_admission", dict(admission, error_category="memory", message=secret)))
    bundle = _build_bundle(text + trace)
    contents = _contents(bundle)
    assert [event["parameters"] for event in contents["events.json"]] == [child, admission]
    assert contents["error.json"]["kind"] == "ResourceLimitError"
    assert [item["function"] for item in contents["error.json"]["stack"]] == [function for _, function in frames]
    public = _public(bundle, contents)
    assert all(value not in public for value in ("privateperson", "/home/private", "photo.png", "token-xyz", "secret_identifier"))


def test_new_events_reject_untrusted_values_and_do_not_mark_session_failed():
    bundle = _build_bundle(
        _event("render_child_error", {"error_category": "private", "error_origin": "private", "render_stage": "private"})
        + _event("resource_admission", {"resource_status": "unknown", "required_bytes": -1, "available_ram_bytes": 10**16,
                                       "total_ram_bytes": True, "ram_ceiling": 1.5})
    )
    assert [event["parameters"] for event in _contents(bundle)["events.json"]] == [{}, {"resource_status": "unknown"}]
    assert not bundle.has_error


def test_load_outcome_snapshot_sanitizes_and_fingerprints_by_outcome(monkeypatch):
    monkeypatch.setattr(report_bundle.logging_setup, "session_log_excerpt", lambda _limit: "")

    def snapshot(outcome, source="files", **extra):
        record = logging.LogRecord("openfocus", logging.ERROR, __file__, 123, "event=stack_load.failed {}", (), None)
        record.event = "stack_load.failed"
        record.report_event_details = {"load_outcome": outcome, "source": source, **extra}
        return report_bundle.snapshot_failure(record, {})

    no_images = snapshot("no_images_loaded", message="/private/photo.png")
    partial = snapshot("partial_decode", source="folder", failed_count=2)
    untrusted = snapshot("/private/outcome", source="/private/src")
    no_images_contents, partial_contents, untrusted_contents = map(_contents, (no_images, partial, untrusted))
    assert no_images_contents["error.json"]["kind"] == "StackLoadError"
    assert no_images_contents["error.json"]["outcome"] == "no_images_loaded"
    assert no_images_contents["error.json"]["stack_lines"] == [] and "no_images_loaded" in no_images.summary
    assert no_images_contents["events.json"][-1]["parameters"]["load_outcome"] == "no_images_loaded"
    assert no_images_contents["events.json"][-1]["parameters"]["failed_event"] == "stack_load.failed"
    assert "/private/photo.png" not in _public(no_images, no_images_contents)
    assert partial_contents["error.json"]["kind"] == "StackLoadError"
    assert partial_contents["error.json"]["outcome"] == "partial_decode"
    assert partial_contents["events.json"][-1]["parameters"]["failed_count"] == 2
    assert partial_contents["events.json"][-1]["parameters"]["source"] == "folder"
    assert no_images.fingerprint != partial.fingerprint
    assert {"load_outcome", "source"}.isdisjoint(untrusted_contents["events.json"][-1]["parameters"])
    assert "/private/" not in _public(untrusted, untrusted_contents)
    assert untrusted_contents["error.json"]["kind"] == "Error"


def test_build_report_bundle_allowlists_stack_load_outcome_fields():
    safe = {"elapsed_ms": 12.5, "load_outcome": "unsupported_transparency", "source": "files", "failed_count": 1}
    events = _bundle(
        _event("stack_load.failed", dict(safe, path="/private/alpha.png"))
        + _event("stack_load.failed", {"elapsed_ms": 1.0, "load_outcome": "/private/secret", "source": "/private/src"})
    )["events.json"]
    assert [event["parameters"] for event in events] == [safe, {"elapsed_ms": 1.0}]
    assert "/private/" not in repr(events)


@pytest.mark.parametrize("category", ["resource_limit", "memory", "os", "value", "runtime", "other"])
@pytest.mark.parametrize("origin", ["child_worker", "child_setup_or_transfer"])
@pytest.mark.parametrize("stage", ["prepare", "align", "fuse", "finish", "unknown"])
def test_child_error_taxonomy_survives_bundle(category, origin, stage):
    fields = {"error_category": category, "error_origin": origin, "render_stage": stage}
    assert _bundle(_event("render_child_error", fields))["events.json"][0]["parameters"] == fields


def _revoke_during_request(client, directory, method, *, fail_put=False, preserve_manual=False):
    permission = automatic_snapshot(directory)
    for subject in ("first", "second"):
        client.enqueue({"source": "auto", "subject": subject}, subject.encode(), permission=permission)
    entered, release = threading.Event(), threading.Event()
    server = client._opener = Server(int(fail_put), block=method, entered=entered, release=release)
    with _paused_retry(client, entered, release, permission=permission) as pool:
        revoke_automatic(directory)
        assert pool.submit(client.discard_automatic).result(timeout=2) == 2
        if preserve_manual:
            client.enqueue({"source": "manual"}, b"manual")
    return server


def test_revoke_during_post_prevents_put_and_preserves_manual(tmp_path):
    client = ReportClient(tmp_path)
    server = _revoke_during_request(client, tmp_path, "POST", preserve_manual=True)
    assert [request.method for request, _ in server.requests] == ["POST"]
    assert client.retry_pending() == 1
    assert [request.method for request, _ in server.requests] == ["POST", "POST", "PUT"]
    assert client.pending_count == 0


@pytest.mark.parametrize("fail_put", [False, True])
def test_revoke_during_started_put_never_restores_entry(tmp_path, fail_put):
    client = ReportClient(tmp_path)
    server = _revoke_during_request(client, tmp_path, "PUT", fail_put=fail_put)
    assert [request.method for request, _ in server.requests] == ["POST", "PUT"]
    assert client.pending_count == 0


def test_revoke_between_post_response_and_put_permission(tmp_path, monkeypatch):
    client = ReportClient(tmp_path)
    permission = automatic_snapshot(tmp_path)
    server = client._opener = Server()
    client.enqueue({"source": "auto"}, b"zip", permission=permission)
    entered, release = threading.Event(), threading.Event()
    eligible = client._eligible
    checks = 0

    def pause_before_put(*args):
        nonlocal checks
        checks += 1
        if checks == 2:
            entered.set()
            assert release.wait(5)
        return eligible(*args)

    monkeypatch.setattr(client, "_eligible", pause_before_put)
    with _paused_retry(client, entered, release, permission=permission) as pool:
        revoke_automatic(tmp_path)
        assert pool.submit(client.discard_automatic).result(timeout=2) == 1
    assert [request.method for request, _ in server.requests] == ["POST"]


def test_reenable_requires_successful_cleanup_and_rejects_old_snapshot(tmp_path, monkeypatch):
    client = ReportClient(tmp_path)
    old = automatic_snapshot(tmp_path)
    client.enqueue({"source": "auto"}, b"old", permission=old)
    revoke_automatic(tmp_path)

    def fail_save(_state):
        raise ReportError("Could not store report queue")

    with monkeypatch.context() as patcher:
        patcher.setattr(client, "_save", fail_save)
        for operation in (client.discard_automatic, client.enable_automatic):
            with pytest.raises(ReportError):
                operation()
        assert client.enqueue({"source": "auto"}, b"blocked", permission=old) == "dropped"
    new = client.enable_automatic()
    assert client.pending_count == 0
    assert client.enqueue({"source": "auto"}, b"stale", permission=old) == "dropped"
    assert client.enqueue({"source": "auto"}, b"new", permission=new) == "queued"


def test_two_processes_enqueue_without_losing_state(tmp_path):
    ctx = multiprocessing.get_context("spawn")
    installation_ids = _run_process_pair(ctx, tmp_path, _enqueue_process, [("one",), ("two",)])
    state = _queue_state(tmp_path)
    assert installation_ids[0] == installation_ids[1] == state["installation_id"]
    assert {entry["metadata"]["subject"] for entry in state["pending"]} == {"one", "two"}
    assert len({entry["id"] for entry in state["pending"]}) == 2
    if os.name != "nt":
        assert (tmp_path / "reports.json").stat().st_mode & 0o077 == 0


def test_two_processes_retry_same_entry_only_once(tmp_path):
    client = ReportClient(tmp_path)
    client.enqueue({"source": "manual"}, b"zip")
    ctx = multiprocessing.get_context("spawn")
    requests = ctx.Queue()
    attempts = _run_process_pair(ctx, tmp_path, _retry_process, [(requests,)] * 2)
    assert sorted(attempts) == [0, 1]
    assert [requests.get(timeout=5), requests.get(timeout=5)] == ["POST", "PUT"]
    assert requests.empty()
    assert client.pending_count == 0


def test_other_process_can_revoke_while_post_is_blocked(tmp_path):
    client = ReportClient(tmp_path)
    client.enqueue({"source": "auto"}, b"auto")
    ctx = multiprocessing.get_context("spawn")
    entered, release, requests, result = ctx.Event(), ctx.Event(), ctx.Queue(), ctx.Queue()
    worker = ctx.Process(target=_retry_process, args=(str(tmp_path), None, None, result, requests, entered, release))
    worker.start()

    def enqueue_and_discard():
        client.enqueue({"source": "manual"}, b"manual")
        return client.discard_automatic()

    with ThreadPoolExecutor(max_workers=1) as pool:
        try:
            assert entered.wait(10)
            assert pool.submit(enqueue_and_discard).result(timeout=2) == 1
        finally:
            release.set()
            _join([worker])
    assert result.get(timeout=5) == ("ok", 0)
    assert requests.get(timeout=5) == "POST" and requests.empty()
    assert [entry["metadata"]["source"] for entry in _queue_state(tmp_path)["pending"]] == ["manual"]


def test_deadline_after_post_prevents_upload(tmp_path, monkeypatch):
    client = ReportClient(tmp_path)
    client.enqueue({"source": "manual"}, b"zip")
    entered, release = threading.Event(), threading.Event()
    server = client._opener = Server(block="POST", entered=entered, release=release)
    clock = FakeClock(0)
    monkeypatch.setattr(report_client, "time", SimpleNamespace(monotonic=clock.monotonic, sleep=time.sleep))
    with _paused_retry(client, entered, release, deadline=1):
        clock.advance(2)
    assert [request.method for request, _ in server.requests] == ["POST"]
    assert client.pending_count == 1


def test_delivery_lock_released_after_process_termination(tmp_path):
    client = ReportClient(tmp_path)
    client.enqueue({"source": "manual"}, b"zip")
    client._opener = Server()
    ctx = multiprocessing.get_context("spawn")
    acquired, release = ctx.Event(), ctx.Event()
    holder = ctx.Process(target=_hold_delivery, args=(str(tmp_path), acquired, release))
    holder.start()
    try:
        assert acquired.wait(10)
        holder.terminate()
        holder.join(10)
        assert not holder.is_alive()
        assert client.retry_pending(deadline=time.monotonic() + 5) == 1
    finally:
        if holder.is_alive():
            holder.terminate()
            holder.join(5)


@pytest.mark.parametrize("stop", ["cancel", "deadline"])
def test_waiting_for_process_delivery_lock_can_be_cancelled(tmp_path, monkeypatch, stop):
    client = ReportClient(tmp_path)
    client.enqueue({"source": "manual"}, b"zip")
    server = client._opener = Server()
    ctx = multiprocessing.get_context("spawn")
    acquired, release = ctx.Event(), ctx.Event()
    holder = ctx.Process(target=_hold_delivery, args=(str(tmp_path), acquired, release))
    cancel, blocked = threading.Event(), threading.Event()
    clock = FakeClock(0)
    flock = report_client._flock_byte

    def observe_contention(stream, unlock=False):
        try:
            flock(stream, unlock=unlock)
        except OSError:
            blocked.set()
            raise

    monkeypatch.setattr(report_client, "_flock_byte", observe_contention)
    monkeypatch.setattr(report_client, "time", SimpleNamespace(monotonic=clock.monotonic, sleep=time.sleep))
    holder.start()
    try:
        assert acquired.wait(10)
        with ThreadPoolExecutor(max_workers=1) as pool:
            retry = pool.submit(client.retry_pending, cancel=cancel, deadline=1 if stop == "deadline" else None)
            try:
                assert blocked.wait(5)
                if stop == "cancel":
                    cancel.set()
                else:
                    clock.advance(2)
                try:
                    assert retry.result(timeout=5) == 0
                except ReportError as error:
                    assert "cancelled" in str(error)
            finally:
                release.set()
        assert not server.requests
        assert client.pending_count == 1
    finally:
        release.set()
        _join([holder])
    assert client.retry_pending() == 1


@pytest.fixture
def windows_lock(monkeypatch):
    platform_os = _WindowsOS()
    modes = []

    def locking(_fd, mode, length):
        assert length == 1
        modes.append(mode)

    monkeypatch.setattr(report_client, "os", platform_os)
    monkeypatch.setitem(sys.modules, "msvcrt", SimpleNamespace(LK_NBLCK=1, LK_UNLCK=2, locking=locking))
    monkeypatch.setattr(report_client, "time", SimpleNamespace(monotonic=time.monotonic, sleep=lambda _: None))
    return platform_os, modes


def test_lock_retries_first_creation_and_initializes_under_lock(tmp_path, monkeypatch, windows_lock):
    platform_os, modes = windows_lock
    directory = tmp_path / "state"
    real_mkdir = type(directory).mkdir
    attempts = {"mkdir": 0, "open": 0}

    def fail_first(stage):
        attempts[stage] += 1
        if attempts[stage] == 1:
            raise PermissionError(errno.EACCES, "creation race")

    def mkdir(path, *args, **kwargs):
        if path == directory:
            fail_first("mkdir")
        return real_mkdir(path, *args, **kwargs)

    def open_file(*args):
        fail_first("open")
        return os.open(*args)

    def fstat(fd):
        assert modes == [1]
        return os.fstat(fd)

    monkeypatch.setattr(type(directory), "mkdir", mkdir)
    platform_os.open = open_file
    platform_os.fstat = fstat
    with report_client._file_lock(directory, "queue.lock"):
        assert modes == [1]
    assert modes == [1, 2]
    assert attempts == {"mkdir": 2, "open": 2}
    assert (directory / "queue.lock").read_bytes() == b"\0"


@pytest.mark.parametrize("stage", ["mkdir", "open"])
def test_creation_retry_honors_cancellation(tmp_path, monkeypatch, windows_lock, stage):
    platform_os, modes = windows_lock
    cancelled = threading.Event()
    calls = []

    def fail(*args, **kwargs):
        calls.append(True)
        cancelled.set()
        raise PermissionError(errno.EACCES, "creation race")

    if stage == "mkdir":
        monkeypatch.setattr(type(tmp_path), "mkdir", fail)
    else:
        platform_os.open = fail
    with pytest.raises(ReportError, match="cancelled"), report_client._file_lock(tmp_path, "queue.lock", cancel=cancelled):
        pytest.fail("cancelled operation acquired the lock")
    assert len(calls) == 1
    assert not modes


def test_creation_permission_failure_is_bounded(tmp_path, windows_lock):
    platform_os, modes = windows_lock
    calls = []

    def fail(*_args):
        calls.append(True)
        raise PermissionError(errno.EACCES, "permission denied")

    platform_os.open = fail
    with pytest.raises(ReportError, match="Could not lock"), report_client._file_lock(tmp_path, "queue.lock"):
        pytest.fail("unavailable lock was acquired")
    assert len(calls) == 11
    assert not modes


def test_creation_retry_honors_deadline(tmp_path, monkeypatch, windows_lock):
    platform_os, modes = windows_lock
    clock = FakeClock(0)

    def fail(*_args):
        clock.advance(2)
        raise PermissionError(errno.EACCES, "creation race")

    platform_os.open = fail
    monkeypatch.setattr(report_client, "time", SimpleNamespace(
        monotonic=clock.monotonic, sleep=lambda _: pytest.fail("deadline expired")))
    with pytest.raises(ReportError, match="cancelled"), report_client._file_lock(tmp_path, "queue.lock", deadline=1):
        pytest.fail("expired operation acquired the lock")
    assert not modes


def test_initialization_failure_releases_file_and_local_locks(tmp_path, windows_lock):
    platform_os, modes = windows_lock
    streams = []

    def fdopen(*args, **kwargs):
        stream = os.fdopen(*args, **kwargs)
        streams.append(stream)
        return stream

    def fstat(fd):
        if len(streams) == 1:
            raise OSError(errno.EIO, "initialization failed")
        return os.fstat(fd)

    platform_os.fdopen = fdopen
    platform_os.fstat = fstat
    with pytest.raises(ReportError, match="Could not lock"), report_client._file_lock(tmp_path, "queue.lock"):
        pytest.fail("initialization failed")
    assert modes == [1, 2] and streams[0].closed
    with report_client._file_lock(tmp_path, "queue.lock", deadline=time.monotonic() + 2):
        assert modes == [1, 2, 1]
    assert modes == [1, 2, 1, 2] and streams[1].closed
