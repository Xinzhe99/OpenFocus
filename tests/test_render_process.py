"""Consumer-visible guarantees of crash-isolated rendering, ROI context ownership, and depth export."""
from ui.workers import render_process as _ui_rp
from contextlib import nullcontext
from functools import partial
import gc
import json
import logging
import os
from pathlib import Path
from threading import Event
import time
from types import SimpleNamespace
import weakref

import cv2
import numpy as np
from PIL import Image
import pytest

pytest.importorskip("PyQt6")
from PyQt6.QtCore import QCoreApplication, QEvent, QRect, QRectF, Qt, QTimer
from PyQt6.QtTest import QTest
from PyQt6.QtWidgets import QLabel, QListWidget

from core import algorithms, frame_resolution_cache as cache, frame_storage as storage, render_process, resource_policy, source_frames
from core.depth_map import DepthMapCancelled
from core.depth_products import export_rendered_depth
from core.registration import RegistrationCancelled
from core.render_context import RegistrationDetails, RegistrationDispatch, build_render_context
from core.resource_policy import ProcessBudget, ResourceLimitError, ResourceSnapshot, require_memory
from ui.workers import ROIAlignmentWorker, RenderContextWorker, RenderWorker
from locales import trans
from tests._support import DummySignal, wait_until
from utils import image_utils


def _crash_child(connection, cancel_event, request, budget, directory, language):
    from core.render_process import _Relay
    storage.restore_storage_directory(directory)
    relay = _Relay(connection, cancel_event)
    relay.stage("fuse")
    with storage.observe_temp_files(relay.temporary_file), storage.scratch_directory():
        frame = storage.create_frame((8, 9), np.uint16)
        frame[0] = 1001
        os._exit(23)


def _abort_child(connection, cancel_event, request, budget, directory, language):
    if os.name == "nt":
        import ctypes
        ctypes.windll.kernel32.SetErrorMode(3)
    os.abort()


def _silent_child(connection, cancel_event, request, budget, directory, language):
    connection.send(("stage", "align"))
    connection.close()


def _diagnostic_error_child(connection, cancel_event, request, budget, directory, language):
    connection.send(("error", "user-visible private detail", None, ("value", "child_setup_or_transfer", "unknown")))
    connection.close()


def _runtime_error_child(connection, cancel_event, request, budget, directory, language):
    render_process._ChildRenderWorker._run_admitted_body = lambda _s: (_ for _ in ()).throw(
        RuntimeError("fixture private detail synthetic/source.tif"))
    render_process._render_child(connection, cancel_event, request, budget, directory, language)


def _ecc_rejection_child(connection, cancel_event, request, budget, directory, language):
    from core import workers
    from core.registration_errors import RejectedAlignmentFrame

    def _ecc_reject(*_args, **_kwargs):
        cause = cv2.error('OpenCV(4.10.0) error: (modules/imgproc/src/template.cpp, 6167)')
        cause.code = cv2.Error.StsNoConv
        raise RejectedAlignmentFrame('ECC', 11, 'ECC failed to converge') from cause

    workers._align_ordered = _ecc_reject
    render_process._render_child(connection, cancel_event, request, budget, directory, language)


def _transport_failure_child(connection, cancel_event, request, budget, directory, language, *, operation):
    fail = lambda *_a, **_kw: (_ for _ in ()).throw(ValueError("private transfer detail"))
    setattr(render_process.FrameDecoder if operation == "decode" else render_process.FrameEncoder, operation, fail)
    render_process._render_child(connection, cancel_event, request, budget, directory, language)


def _diagnostic_cancel_child(connection, cancel_event, request, budget, directory, language):
    connection.send(("error", "CANCELLED: render cancelled", None, None))
    connection.close()


def _legacy_source_child(connection, cancel_event, request, budget, directory, language):
    from core.frame_transport import FrameDecoder
    try:
        FrameDecoder().decode(request)
    except ValueError as exc:
        connection.send(("error", str(exc), None, ("value", "child_setup_or_transfer", "prepare")))
    finally:
        connection.close()


def _changed_source_child(connection, cancel_event, request, budget, directory, language):
    render_process._windows_source_run = lambda: True
    render_process._LOADED_SOURCE_REVISION = b"new worker revision"
    render_process._render_child(connection, cancel_event, request, budget, directory, language)


def _render_with_prepared_cache(connection, cancel_event, request, budget, directory, language, failure):
    from core.multi_focus_fusion import MultiFocusFusion
    from utils import output_sharpen

    fuse, run = MultiFocusFusion.fuse, render_process._ChildRenderWorker.run

    def fuse_with_cache(self, *args, **kwargs):
        result = fuse(self, *args, **kwargs)
        self.prepared_cache = [storage.store_frame(np.full((8, 9), 231, np.uint16), prefer_ram=False)]
        if failure == "store":
            storage.create_transient_frame = lambda *_a, **_kw: (_ for _ in ()).throw(OSError("injected output store failure"))
        return result

    def run_with_diagnostics(self):
        run(self)
        self.alignment_report = [{"probe": "alignment diagnostic"}]
        self.alignment_report_provenance = {"probe": "child"}

    def fail_sharpen(image, should_cancel=None, *, strength, thread_count=None):
        assert (strength, thread_count) == (175, 1)
        snap = ResourceSnapshot(available_ram=8 * 1024**3, total_ram=16 * 1024**3,
                                commit_headroom=9 * 1024**2, process_commit_headroom=5 * 1024**2)
        require_memory(6 * 1024**2, snap, user_limit=3 * 1024**2)

    MultiFocusFusion.fuse = fuse_with_cache
    render_process._ChildRenderWorker.run = run_with_diagnostics
    if failure == "sharpen":
        output_sharpen.sharpen_output = fail_sharpen
    render_process._render_child(connection, cancel_event, request, None if failure == "sharpen" else budget, directory, language)


def _sharpen_failure_child(*args):
    _render_with_prepared_cache(*args, "sharpen")


def _store_failure_child(*args):
    _render_with_prepared_cache(*args, "store")


def _successful_cache_child(*args):
    _render_with_prepared_cache(*args, None)


def _wait(worker, qapp):
    deadline = time.monotonic() + 35
    while worker.isRunning() and time.monotonic() < deadline:
        QTest.qWait(10)
    if worker.isRunning():
        worker.cancel()
        worker.wait(6000)
        pytest.fail("Isolated render did not finish within 35 seconds")
    worker.wait(1000)
    qapp.processEvents()


def _start(worker):
    results, errors = [], []
    worker.finished_signal.connect(lambda *value: results.append(value))
    worker.error_signal.connect(errors.append)
    worker.start()
    return results, errors


@pytest.fixture
def scratch(tmp_path, monkeypatch, isolated_render_workers):
    directory = tmp_path / "scratch"
    directory.mkdir()
    monkeypatch.setattr(storage, "_storage_directory", str(directory))
    yield directory
    gc.collect()


def _sources(tmp_path):
    from tests.conftest import make_two_focus_stack
    from utils.image_utils import imwrite_auto

    tmp_path.mkdir(parents=True, exist_ok=True)
    frames = []
    for index, image in enumerate(make_two_focus_stack((48, 64))):
        path = tmp_path / f"source-{index}.tif"
        assert imwrite_auto(str(path), image.astype(np.uint16) * 211 + 1003)
        frames.append(source_frames.scan_source(str(path))[0])
    return frames


def _child_evidence(caplog):
    records = dict.fromkeys(caplog.records)
    event, = [r for r in records if getattr(r, "event", None) == "render_child_error"]
    failure, = [r for r in records if hasattr(r, "report_child_evidence")]
    fields = json.loads(event.getMessage().split(" ", 1)[1])
    assert fields == failure.report_child_evidence and failure.exc_info[0] is RuntimeError
    return fields


def _setup_openfocus_caplog(caplog, monkeypatch):
    caplog.set_level(logging.INFO, logger="openfocus")
    monkeypatch.setattr(logging.getLogger("openfocus"), "propagate", True)


def test_isolated_render_reports_preparation_after_admission(qapp, monkeypatch):
    worker = _ui_rp.RenderProcessWorker([], algorithm="openfocus_a")
    stages = []
    worker.stage_signal.connect(stages.append)

    def run_process():
        assert stages == ["waiting", "prepare"]

    monkeypatch.setattr(worker, "_run_process", run_process)
    worker.run()
    assert stages == ["waiting", "prepare"]


def test_relay_keeps_stage_order_and_first_progress_per_stage(monkeypatch):
    m1, r1 = [], render_process._Relay(None, None)
    with monkeypatch.context() as m:
        m.setattr(r1, "send", m1.append)
        m.setattr(render_process.time, "monotonic", lambda: 10.0)
        r1.stage("waiting")
        r1.stage("prepare")
        assert m1 == [("stage", "prepare")]
        m1.clear()
        for fn, a in ((r1.stage, ("prepare",)), (r1.progress, (1, 4)), (r1.progress, (2, 4)),
                      (r1.stage, ("align",)), (r1.stage, ("fuse",)), (r1.progress, (1, 3)),
                      (r1.progress, (3, 3)), (r1.stage, ("finish",))):
            fn(*a)
        assert m1 == [("stage", "prepare"), ("progress", 1, 4), ("stage", "align"),
                      ("stage", "fuse"), ("progress", 1, 3), ("progress", 3, 3), ("stage", "finish")]
        r1.stage("align")
        assert r1.last_stage == "align"
        r1.stage("private stage")
        assert r1.last_stage == "unknown"
        r1.stage("waiting")
        assert r1.last_stage == "unknown"


def test_spawn_failure_reports_pending_dispatch_and_releases_worker(qapp, scratch, monkeypatch, caplog):
    _setup_openfocus_caplog(caplog, monkeypatch)
    real_ctx = render_process.multiprocessing.get_context("spawn")
    entered, release, closed, private_detail = Event(), Event(), [], "private/source-video.mp4"

    class BlockedProcess:
        pid = None
        def start(self):
            entered.set()
            release.wait()
            raise OSError(private_detail)
        def close(self):
            closed.append(True)

    with monkeypatch.context() as m:
        m.setattr(render_process.multiprocessing, "get_context",
                  lambda _m: SimpleNamespace(Event=real_ctx.Event, Pipe=real_ctx.Pipe, Process=lambda **_kw: BlockedProcess()))
        w_sp = _ui_rp.RenderProcessWorker([], algorithm=None, need_fusion=False)
        res_sp, err_sp = _start(w_sp)
        try:
            assert entered.wait(5)
            dispatch = [r for r in caplog.records if getattr(r, "event", "").startswith("render_dispatch.")]
            assert any(r.event == "render_dispatch.spawn_started" for r in dispatch)
            assert not any(r.event == "render_dispatch.spawn_completed" for r in dispatch) and w_sp.isRunning()
        finally:
            release.set()
            _wait(w_sp, qapp)
        assert not res_sp and err_sp == [private_detail] and closed and not w_sp.isRunning()
        dispatch = [r for r in caplog.records if getattr(r, "event", "").startswith("render_dispatch.")]
        assert not any(r.event == "render_dispatch.spawn_completed" for r in dispatch)
        assert all(r.getMessage().endswith(" {}") and private_detail not in r.getMessage() for r in dispatch)


def test_changed_render_source_reports_restart_before_spawn(qapp, tmp_path, monkeypatch):
    source_file = tmp_path / "source_frames.py"
    source_file.write_text("revision = 1\n", encoding="utf-8")
    with monkeypatch.context() as m:
        m.setattr(render_process, "_windows_source_run", lambda: True)
        m.setattr(render_process, "_RENDER_SOURCE_FILES", (source_file,))
        m.setattr(render_process, "_LOADED_SOURCE_REVISION", render_process._render_source_revision())
        m.setattr(render_process.trans, "current_lang", "en")
        m.setattr(render_process.multiprocessing, "get_context", lambda _m: pytest.fail("Spawn attempted with changed source code"))
        source_file.write_text("revision = 2\n", encoding="utf-8")
        w_src = _ui_rp.RenderProcessWorker([], algorithm=None, need_fusion=False)
        e_src = []
        w_src.error_signal.connect(e_src.append)
        w_src.run()
        assert e_src == [render_process.trans.t("render_source_changed")] and "Restart OpenFocus" in e_src[0] and w_src.child_pid is None


@pytest.mark.parametrize(("exception", "category"), [
    (MemoryError("allocation failed"), "memory"),
    (ResourceLimitError("render limit exceeded"), "resource_limit"),
])
def test_render_process_classifies_parent_memory_failure(qapp, monkeypatch, exception, category):
    worker = _ui_rp.RenderProcessWorker([], algorithm=None, need_fusion=False)
    errors = []
    worker.error_signal.connect(errors.append)

    def fail():
        raise exception

    monkeypatch.setattr(worker, "_run_process", fail)
    worker.run()
    assert errors == [str(exception)] and worker.failure_category == category


@pytest.mark.parametrize(("exception", "category"), [
    (ResourceLimitError, "resource_limit"), (MemoryError, "memory"), (OSError, "os"),
    (ValueError, "value"), (RuntimeError, "runtime"), (TypeError, "other"),
    (RegistrationCancelled, None),
])
def test_worker_captures_exception_type_without_changing_error(qapp, monkeypatch, exception, category):
    worker = RenderWorker([], algorithm=None, need_fusion=False)
    errors = []
    worker.error_signal.connect(errors.append)

    def fail():
        raise exception("private") if category is not None else exception()

    monkeypatch.setattr(worker, "_run_admitted", fail)
    worker.run()
    expected_message = "CANCELLED: render cancelled" if category is None else "private"
    assert errors == [expected_message] and worker._render_error_category == category


def test_fusion_preparation_progress_transitions_to_tile_progress():
    events = []
    fake_w = SimpleNamespace(stage_signal=SimpleNamespace(emit=lambda s: events.append(("stage", s))),
                             progress_signal=SimpleNamespace(emit=lambda d, t: events.append(("progress", d, t))))
    prog = RenderWorker._fusion_progress(fake_w)
    prog.preparation(1, 92)
    prog.preparation(92, 92)
    prog(0, 228)
    prog(1, 228)
    assert events == [("stage", "prepare"), ("progress", 1, 92), ("progress", 92, 92),
                      ("stage", "fuse"), ("progress", 0, 228), ("progress", 1, 228)]


def test_child_setup_legacy_rejection_packets_and_exchange_filtering(monkeypatch):
    from utils import diagnostics, logging_setup

    request = render_process.FrameEncoder().encode({"args": []})
    receiver, sender = render_process.multiprocessing.Pipe(duplex=False)
    with monkeypatch.context() as m:
        m.setattr(logging_setup, "setup_logging", lambda: None)
        m.setattr(diagnostics, "install_exception_hooks", lambda: None)
        m.setattr(render_process, "_windows_source_run", lambda: True)
        m.setattr(render_process, "_LOADED_SOURCE_REVISION", b"worker revision")
        m.setattr(render_process.multiprocessing, "parent_process", object)
        m.setattr(render_process.trans, "current_lang", "en")
        m.setattr(render_process, "FrameDecoder", lambda **_kw: pytest.fail("Legacy descriptors reached the decoder"))
        with receiver, sender:
            render_process._render_child(sender, Event(), request, None, None, "zh")
            assert receiver.poll()
            kind, msg, state, meta, details = receiver.recv()
            assert (kind, msg, state, meta) == ("error", render_process.trans.t("render_source_changed"),
                                                None, ("runtime", "child_setup_or_transfer", "prepare"))
            error = details["error"]
            assert error["kind"] == "RuntimeError" and error["stack"][0]["file"] == "render_process.py"
            assert "重启 OpenFocus" in render_process.trans.t("render_source_changed")

    class Conn:
        def __init__(self):
            self.messages = []
        def send(self, m):
            self.messages.append(m)
        def close(self):
            pass

    class Decoder:
        def __init__(self, **_kw):
            pass
        def decode(self, req):
            raise req

    for frozen in (False, True):
        with monkeypatch.context() as m:
            m.setattr(render_process, "sys", SimpleNamespace(platform="win32", frozen=frozen))
            m.setattr(render_process.multiprocessing, "parent_process", lambda f=frozen: f or None)
            m.setattr(logging_setup, "setup_logging", lambda: None)
            m.setattr(diagnostics, "install_exception_hooks", lambda: None)
            m.setattr(render_process.storage, "restore_storage_directory", lambda _d: None)
            m.setattr(render_process, "process_budget", lambda _b: nullcontext())
            m.setattr(render_process.storage, "observe_temp_files", lambda _cb: nullcontext())
            m.setattr(render_process, "FrameDecoder", Decoder)
            c1 = Conn()
            render_process._render_child(c1, Event(), ValueError("private detail C:\\vault\\frame.tif"), None, None, "en")
            (k, msg, st, meta, det), = c1.messages
            assert (k, msg, st, meta) == ("error", "private detail C:\\vault\\frame.tif", None,
                                          ("value", "child_setup_or_transfer", "prepare"))
            error = det["error"]
            assert error["kind"] == "ValueError" and error["stack"][0]["file"] == "render_process.py"
            assert "message" not in error and "vault" not in repr(det)
            c2 = Conn()
            render_process._render_child(c2, Event(), RegistrationCancelled(), None, None, "en")
            assert c2.messages == [("error", "CANCELLED: render cancelled", None, None)]

    exchange = render_process._RenderExchange(None)
    exchange.receive(("error", "fixture UI message", None, ("resource_limit", "child_worker", "finish"), {
        "error": {"kind": "RuntimeError", "stack_lines": [4], "stack": [{"file": "synthetic/workers.py", "line": 4, "function": "run"}]},
        "admission": {"resource_status": "insufficient", "required_bytes": 8, "ram_ceiling": True,
                      "available_ram_bytes": 10**16, "available_commit_bytes": -1, "message": "fixture private detail"},
        "exit_code": 12,
    }), None)
    assert exchange.error == "fixture UI message" and exchange.error_metadata == {
        "error_category": "resource_limit", "error_origin": "child_worker", "render_stage": "finish",
        "admission": {"resource_status": "insufficient", "required_bytes": 8},
    }


@pytest.mark.parametrize(("platform", "code", "expected"), [
    ("nt", -1073741819, 0xC0000005), ("nt", 0xFFFFFFFF, 0xFFFFFFFF), ("nt", 2**32, None),
    ("posix", -6, -6), ("posix", 2**31, None), ("posix", True, None),
])
def test_exit_evidence_bounds(platform, code, expected, monkeypatch):
    monkeypatch.setattr(render_process, "os", SimpleNamespace(name=platform))
    assert render_process._bounded_exit_code(code) == expected


@pytest.mark.parametrize("target, expected_event, expected_error", [
    (_diagnostic_error_child, {"error_category": "value", "error_origin": "child_setup_or_transfer", "render_stage": "unknown"},
     "user-visible private detail"),
    (_diagnostic_cancel_child, None, "CANCELLED: render cancelled"),
])
def test_child_error_event_and_user_message(qapp, scratch, monkeypatch, target, expected_event, expected_error):
    events = []
    monkeypatch.setattr(render_process, "_render_child", target)
    monkeypatch.setattr(render_process, "log_action", lambda ev, **fields:
                        events.append((ev, fields)) if ev == "render_child_error" else None)
    worker = _ui_rp.RenderProcessWorker([], algorithm=None, need_fusion=False)
    results, errors = _start(worker)
    _wait(worker, qapp)
    assert not results and errors == [expected_error]
    assert events == ([] if expected_event is None else [("render_child_error", expected_event)])
    assert worker.failure_category == (expected_event["error_category"] if expected_event else None)


def test_worker_error_reports_original_stack_through_ipc(qapp, scratch, monkeypatch, caplog):
    _setup_openfocus_caplog(caplog, monkeypatch)
    monkeypatch.setattr(render_process, "_render_child", _runtime_error_child)
    worker = _ui_rp.RenderProcessWorker([], algorithm=None, need_fusion=False)
    results, errors = _start(worker)
    _wait(worker, qapp)
    assert not results and errors == ["fixture private detail synthetic/source.tif"]
    fields = _child_evidence(caplog)
    assert (fields["error_category"], fields["error_origin"], fields["render_stage"], fields["error"]["kind"]) == (
        "runtime", "child_worker", "prepare", "RuntimeError")
    assert [(f["file"], f["function"]) for f in fields["error"]["stack"]] == [("_render_runner.py", "run"), ("_render_runner.py", "_run_admitted")]
    assert all(type(line) is int and line > 0 for line in fields["error"]["stack_lines"])
    assert "synthetic/source.tif" not in json.dumps(fields)


def test_ecc_rejection_reports_qualified_kind_message_cause_and_stack(qapp, scratch, monkeypatch, caplog):
    _setup_openfocus_caplog(caplog, monkeypatch)
    monkeypatch.setattr(render_process, "_render_child", _ecc_rejection_child)
    worker = _ui_rp.RenderProcessWorker([], algorithm=None, need_fusion=False, alignment="ecc")
    results, errors = _start(worker)
    _wait(worker, qapp)
    assert not results and errors == ["ECC alignment failed at frame 12: ECC failed to converge"]
    fields = _child_evidence(caplog)
    assert (fields["error_category"], fields["error_origin"], fields["render_stage"]) == (
        "value", "child_worker", "align")
    error = fields["error"]
    assert error["kind"] == "core.registration_errors.RejectedAlignmentFrame"
    assert "message" not in error
    assert error["cause"] == {"kind": "cv2.error", "code": cv2.Error.StsNoConv}
    assert [(f["file"], f["function"]) for f in error["stack"]] == [
        ("_render_runner.py", "run"), ("_render_runner.py", "_run_admitted"), ("_render_runner.py", "_run_admitted_body"),
        ("_render_runner.py", "_prepare_render_sources"), ("_render_runner.py", "_execute_alignment_with_report"),
        ("_render_runner.py", "_run_registration")]


def test_safe_exception_bounds_names_messages_and_causes():
    from utils import report_bundle
    frames = [("core/workers.py", 802, "_run_admitted")]
    assert report_bundle._exception_name("core.registration_errors.RejectedAlignmentFrame") == \
        "core.registration_errors.RejectedAlignmentFrame"
    assert report_bundle._exception_name("cv2.error") == "cv2.error"
    assert report_bundle._exception_name("ValueError") == "ValueError"
    assert report_bundle._exception_name("core.resource_policy.ResourceLimitError") == "ResourceLimitError"
    assert report_bundle._exception_name("a b") is None
    assert report_bundle._exception_name("core/a") is None
    assert report_bundle._exception_name("x" * 65) is None
    assert report_bundle._exception_name(123) is None
    assert report_bundle._safe_error_message("bad C:\\vault\\f.tif at frame 12 of 23") == "bad <path> at frame 12 of 23"
    assert report_bundle._safe_error_message(
        "0x7ff6abcde123 281474976710656 3f2504e0-4f89-11d3-9a0c-0305e82c3301 kept 12") == "kept 12"
    assert report_bundle._safe_error_message("synthetic/source.tif relative") == "<path> relative"
    assert len(report_bundle._safe_error_message("w " * 300)) == 200
    assert "message" not in report_bundle.safe_exception("ValueError", frames, message="private detail")
    assert "message" not in report_bundle.safe_exception("ValueError", frames)
    assert "message" not in report_bundle.safe_exception("ValueError", frames, message=123)
    once = report_bundle._safe_error_message("private detail <path> synthetic")
    assert report_bundle._safe_error_message(once) == once
    safe = report_bundle.safe_exception("core.registration_errors.RejectedAlignmentFrame", frames,
                                        cause={"kind": "cv2.error", "code": -7})
    assert safe["cause"] == {"kind": "cv2.error", "code": -7}
    safe = report_bundle.safe_exception("ValueError", frames, cause={"kind": "cv2.error", "code": "x"})
    assert safe["cause"] == {"kind": "cv2.error"}
    assert "cause" not in report_bundle.safe_exception("ValueError", frames, cause={"kind": "x/y", "code": 3})
    assert report_bundle.safe_exception("ValueError", frames, cause={"kind": "cv2.error", "code": True})["cause"] == {
        "kind": "cv2.error"}
    assert "cause" not in report_bundle.safe_exception("ValueError", frames, cause=None)
    assert "cause" not in report_bundle.safe_exception("ValueError", frames, cause=[1])
    wide = report_bundle.safe_exception("RuntimeError", [("core/workers.py", 700 + index, "run") for index in range(13)])
    assert wide["stack_lines"][0] == 701 and len(wide["stack_lines"]) == 12
    evidence = report_bundle._safe_child_failure({
        "error_category": "value", "error_origin": "child_worker", "render_stage": "align",
        "error": {"kind": "core.registration_errors.RejectedAlignmentFrame", "stack_lines": [802],
                  "stack": [{"file": "workers.py", "line": 802, "function": "_run_admitted"}],
                  "message": "ECC alignment failed at frame 12: ECC failed to converge",
                  "cause": {"kind": "cv2.error", "code": -7}}})
    assert "message" not in evidence["error"]
    assert evidence["error"]["cause"] == {"kind": "cv2.error", "code": -7}


def test_validated_error_passes_and_bounds_message_and_cause():
    good = {"kind": "core.registration_errors.RejectedAlignmentFrame", "stack_lines": [802, 2218],
            "stack": [{"file": "workers.py", "line": 802, "function": "_run_admitted"},
                      {"file": "registration.py", "line": 2218, "function": "_compute_pair_transform"}],
            "message": "ECC alignment failed at frame 12: ECC failed to converge",
            "cause": {"kind": "cv2.error", "code": -7}}
    safe = render_process._validated_error(good)
    assert safe["kind"] == good["kind"] and "message" not in safe
    assert safe["cause"] == good["cause"] and safe["stack"] == good["stack"]
    legacy = {"kind": "RuntimeError", "stack_lines": [4],
              "stack": [{"file": "workers.py", "line": 4, "function": "run"}]}
    assert render_process._validated_error(legacy) == legacy
    malformed = dict(good, message=12345, cause={"kind": "x/y", "code": True})
    safe = render_process._validated_error(malformed)
    assert safe["kind"] == good["kind"] and "message" not in safe and "cause" not in safe


def test_child_diagnostics_distinguish_request_decode_from_result_encode(qapp, scratch, monkeypatch, caplog):
    from utils.report_bundle import snapshot_failure

    _setup_openfocus_caplog(caplog, monkeypatch)
    fingerprints, lines = [], []
    for operation in ("decode", "encode"):
        monkeypatch.setattr(render_process, "_render_child", partial(_transport_failure_child, operation=operation))
        w = _ui_rp.RenderProcessWorker([np.zeros((8, 8, 3), dtype=np.uint8)], algorithm=None,
                                               need_fusion=False, thread_count=1, use_gpu=False)
        res, err = _start(w)
        _wait(w, qapp)
        assert not res and err == ["private transfer detail"]
        failure, = {r for r in caplog.records if hasattr(r, "report_child_evidence")}
        ev = failure.report_child_evidence
        assert ev["error_origin"] == "child_setup_or_transfer"
        assert ev["render_stage"] == ("prepare" if operation == "decode" else "publish")
        assert ev["error"]["stack"][-1]["function"] == "_run_decoded_render_job"
        lines.append(ev["error"]["stack"][-1]["line"])
        fingerprints.append(snapshot_failure(failure, {}).fingerprint)
        caplog.clear()
    assert lines[0] != lines[1] and fingerprints[0] != fingerprints[1]


@pytest.mark.parametrize("persistent", [False, True])
def test_invalidated_mapped_result_is_discarded_before_acceptance(qapp, scratch, monkeypatch, persistent):
    render_process.shutdown_persistent_worker()
    if persistent:
        monkeypatch.delenv("OPENFOCUS_DISABLE_PERSISTENT_RENDER_WORKER", raising=False)
    else:
        monkeypatch.setenv("OPENFOCUS_DISABLE_PERSISTENT_RENDER_WORKER", "1")
    image = np.arange(48 * 64 * 3, dtype=np.uint16).reshape(48, 64, 3)
    options = dict(algorithm="openfocus_a", thread_count=1, use_gpu=False, tile_enabled=False, exposure_match=False)
    stale = _ui_rp.RenderProcessWorker([image, image], **options)
    current = Event()
    current.set()
    stale.disk_cache = {"is_current": current.is_set}
    receive = render_process._RenderExchange.receive
    pending_files, adopted = [], []

    def invalidate_before_acceptance(exchange, packet, connection):
        if exchange.worker is stale and packet[0] == "completed":
            pending_files.extend(Path(p) for p in packet[2] if Path(p).is_file())
            current.clear()
            receive(exchange, packet, connection)
            if exchange.packet is not None:
                adopted.append(exchange.packet)
        else:
            receive(exchange, packet, connection)

    monkeypatch.setattr(render_process._RenderExchange, "receive", invalidate_before_acceptance)
    try:
        results, errors = _start(stale)
        _wait(stale, qapp)
        assert not results and len(errors) == 1 and errors[0].startswith("CANCELLED:")
        assert pending_files and all(not p.exists() for p in pending_files) and not adopted
        fresh = _ui_rp.RenderProcessWorker([image, image], **options)
        r2, e2 = _start(fresh)
        _wait(fresh, qapp)
        assert len(r2) == 1 and not e2
        np.testing.assert_array_equal(r2[0][1], image)
        assert (render_process._PERSISTENT_HANDLE is not None) == persistent
    finally:
        render_process.shutdown_persistent_worker()


@pytest.mark.parametrize("target", [_legacy_source_child, _changed_source_child])
@pytest.mark.parametrize("live_preview", [False, True])
def test_spawn_revision_mismatch_relays_restart(qapp, scratch, monkeypatch, target, live_preview):
    monkeypatch.setattr(render_process, "_windows_source_run", lambda: True)
    monkeypatch.setattr(render_process, "_LOADED_SOURCE_REVISION", render_process._render_source_revision())
    monkeypatch.setattr(render_process, "_render_child", target)
    monkeypatch.setattr(render_process.trans, "current_lang", "en")
    worker = _ui_rp.RenderProcessWorker([], algorithm=None, need_fusion=False)
    worker.live_preview_requested = live_preview
    results, errors = _start(worker)
    _wait(worker, qapp)
    assert worker.child_pid is not None and not results and errors == [render_process.trans.t("render_source_changed")]
    assert not list(scratch.glob("openfocus-frame-*"))


@pytest.mark.parametrize("target, message, category", [
    (_sharpen_failure_child, "Insufficient memory: need 6 MB", "resource_limit"),
    (_store_failure_child, "injected output store failure", "os"),
])
def test_failed_render_preserves_parent_cache_and_cleans_child_scratch(
        qapp, tmp_path, scratch, monkeypatch, caplog, target, message, category):
    monkeypatch.setattr(render_process.trans, "current_lang", "en")
    parent_cache = [storage.store_frame(np.full((8, 9), 137, np.uint16), prefer_ram=False)]
    parent_path = Path(storage.describe_frame(parent_cache[0])["path"])
    opened, cleaned, directories, warnings = [], set(), set(), []
    open_frame, cleanup, warning = storage.open_frame, render_process._cleanup_files, render_process.logger.warning
    monkeypatch.setattr(storage, "open_frame", lambda d, **kw: (opened.append(Path(d["path"])), open_frame(d, **kw))[1])
    monkeypatch.setattr(render_process, "_cleanup_files",
                        lambda p, f: (cleaned.update(map(Path, p)), directories.update(map(Path, f)), cleanup(p, f))[2])
    _setup_openfocus_caplog(caplog, monkeypatch)
    monkeypatch.setattr(render_process.logger, "warning", lambda m, *a, **kw: (warnings.append(m), warning(m, *a, **kw))[1])
    frames = _sources(tmp_path)
    with monkeypatch.context() as m:
        m.setattr(render_process, "_render_child", target)
        worker = _ui_rp.RenderProcessWorker(
            frames, algorithm="guided_filter", thread_count=1, use_gpu=False, tile_enabled=False,
            exposure_match=False, prepared_cache=parent_cache, retain_preparation=True,
            sharpen_output=(target is _sharpen_failure_child), sharpen_strength=175,
            collect_alignment_report=True, profile_performance=True)
        results, errors = _start(worker)
        _wait(worker, qapp)

    assert not results and len(errors) == 1 and message in errors[0]
    fields = _child_evidence(caplog)
    assert fields["error_category"] == category and fields["error_origin"] == "child_worker"
    assert fields["render_stage"] in ("prepare", "align", "fuse", "finalize")
    if target is _sharpen_failure_child:
        assert fields["error"]["kind"] == "ResourceLimitError"
        assert any(f["function"] == "require_memory" for f in fields["error"]["stack"])
        assert fields["admission"] == {
            "resource_status": "insufficient", "required_bytes": 6 * 1024**2, "ram_ceiling": 3 * 1024**2,
            "available_ram_bytes": 8 * 1024**3, "total_ram_bytes": 16 * 1024**3,
            "available_commit_bytes": 9 * 1024**2, "process_commit_headroom_bytes": 5 * 1024**2,
        }
    assert worker.prepared_cache is parent_cache and worker.alignment_report == [{"probe": "alignment diagnostic"}]
    assert worker.alignment_report_provenance == {"probe": "child"} and worker.performance_report["outcome"] == "failed"
    assert cleaned and not (cleaned & set(opened)) and all(not p.exists() for p in (*cleaned, *directories))
    assert not any("could not remove render scratch file" in t for t in warnings) and parent_path.exists()
    np.testing.assert_array_equal(parent_cache[0], np.full((8, 9), 137, np.uint16))
    parent_cache.clear()
    gc.collect()
    assert not parent_path.exists()

    retry = _ui_rp.RenderProcessWorker(frames, algorithm="guided_filter", thread_count=1, use_gpu=False,
                                               tile_enabled=False, exposure_match=False)
    retried, retry_errors = _start(retry)
    _wait(retry, qapp)
    assert not retry_errors and len(retried) == 1


def test_successful_render_adopts_prepared_cache(qapp, tmp_path, scratch, monkeypatch):
    monkeypatch.setattr(render_process, "_render_child", _successful_cache_child)
    worker = _ui_rp.RenderProcessWorker(
        _sources(tmp_path), algorithm="guided_filter", thread_count=1, use_gpu=False,
        tile_enabled=False, exposure_match=False, retain_preparation=True,
    )
    results, errors = _start(worker)
    _wait(worker, qapp)
    assert not errors and len(results) == 1 and len(worker.prepared_cache) == 1
    path = Path(storage.describe_frame(worker.prepared_cache[0])["path"])
    assert path.exists()
    np.testing.assert_array_equal(worker.prepared_cache[0], np.full((8, 9), 231, np.uint16))
    worker.prepared_cache.clear()
    worker.prepared_cache = None
    gc.collect()
    assert not path.exists()


@pytest.mark.parametrize("change", ["selection", "transform", "close"])
def test_prepared_cache_invalidation_preserves_inflight_reader(qapp, scratch, change):
    from controllers.render_manager import RenderManager
    from controllers.source_manager import SourceManager
    from controllers.transform_manager import TransformManager

    controls = SimpleNamespace(**{name: (lambda *_args: None) for name in (
        "setEnabled", "setText", "setRange", "setValue", "setVisible", "clear",
    )})
    window = SimpleNamespace(destroyed=DummySignal(), add_label_action=controls, resize_action=controls,
                             result_slider=controls, result_control_bar=controls, lbl_result_info=controls, raw_images=[])
    manager = window.render_manager = RenderManager(window)
    window.transform_manager = TransformManager(window)
    reader = [storage.store_frame(np.ones((8, 9), np.uint8), prefer_ram=False)]
    path = Path(storage.describe_frame(reader[0])["path"])
    manager._prepared_cache = list(reader)
    manager._prepared_cache_key = ("old",)
    manager._prepared_cache_source = window.raw_images
    if change == "selection":
        source = SourceManager(window)
        source._refresh_source_count = source.decorate_source_items = lambda: None
        source.processing_selection_changed()
    elif change == "transform":
        window.transform_manager.invalidate_processing_results()
    else:
        window.destroyed.emit()
    assert manager._prepared_cache is None
    assert manager._prepared_cache_key is None
    assert manager._prepared_cache_source is None
    assert path.exists()
    np.testing.assert_array_equal(reader[0], np.ones((8, 9), np.uint8))
    reader.clear()
    gc.collect()
    assert not path.exists()


def test_openfocus_b_reuses_prepared_images_after_a_and_c(qapp, tmp_path, scratch, monkeypatch):
    from controllers import render_manager
    from core import multi_focus_fusion
    from tests.test_control_channel import _destroy_main_window, _new_main_window

    MiB = 1024**2
    estimate = source_frames.frame_resolution_bytes
    with monkeypatch.context() as m:
        m.setattr(render_manager, "RenderProcessWorker", RenderWorker)
        m.setattr(multi_focus_fusion, "memory_budget_bytes", lambda: 512 * MiB)
        m.setattr(source_frames, "frame_resolution_bytes",
                  lambda f, **kw: max(160 * MiB, estimate(f, **kw)) if isinstance(f, source_frames.SourceFrame) else estimate(f, **kw))
        frames = _sources(tmp_path / "reuse_b")
        window = _new_main_window(qapp, tmp_path / "win", monkeypatch, use_gpu=False)
        try:
            window.set_alignment_method("none")
            window.align_cache_enabled = False
            window.thread_count = 1
            m.setattr(storage, "automatic_preflight_may_block", lambda: False)
            window.profile_performance = True
            window.source_manager._start_load_worker(filepaths=[f.path for f in frames])
            assert wait_until(lambda: window.source_manager._load_worker is None, qapp=qapp, timeout=30)
            assert len(window.raw_images) == len(frames)
            rmgr = window.render_manager

            def run_m(method):
                window.set_fusion_method(method)
                assert rmgr.start_render(interactive=False, confirmed=True) == "started"
                assert rmgr.worker.wait(40_000)
                assert wait_until(lambda: rmgr.worker is None, qapp=qapp, timeout=40)
                assert rmgr.last_state == "done", rmgr.last_error
                return rmgr.performance_report

            snap_key = "render/fusion/fuse/snapshot_openfocus_b"
            assert snap_key in run_m("openfocus_b")["stages"]
            expected = window.fusion_result.copy()
            run_m("openfocus_a")
            run_m("openfocus_c")
            second = run_m("openfocus_b")
            assert snap_key not in second["stages"] and "source_decode" not in second["concurrent"]
            assert not any(name.endswith("/source_decode") for name in second["stages"])
            np.testing.assert_array_equal(window.fusion_result, expected)
        finally:
            _destroy_main_window(qapp, window)


def test_tooltips_empty_array_transport_and_defect_coordinates(qapp, tmp_path, scratch, monkeypatch):
    from controllers.output_manager import OutputManager, OutputRecord, _fusion_tooltip_lines
    from core.frame_transport import FrameDecoder, FrameEncoder
    from core.multi_focus_fusion import MultiFocusFusion
    from fusion_methods import neural_runtime as runtime
    from fusion_methods.inference_client import WorkerError
    from utils.sensor_cleanup import _repair_persistent_sites, visualize_defect_map

    monkeypatch.setattr(trans, "current_lang", "en")
    parameters = {"kernel_size": 9}
    worker = _ui_rp.RenderProcessWorker(
        _sources(tmp_path), algorithm="guided_filter", fusion_parameters=parameters,
        tile_enabled=True, tile_threshold=32, tile_block_size=100, tile_overlap=64, thread_count=1, use_gpu=False)
    results, errors = _start(worker)
    _wait(worker, qapp)
    assert not errors and len(results) == 1 and worker.performance_report is None
    details = worker.fusion_details
    assert (details.input_size, details.tile_grid, details.tile_request) == ((64, 48), (48, 24, 2), (100, 64))
    assert details.device == "CPU" and not details.cpu_fallback and dict(details.parameters) == {"kernel_size": 9}

    frames, image, *_ = results[0]
    ctx = build_render_context(frames, image, algorithm="guided_filter", parameters=parameters, fusion_details=details)
    panel = SimpleNamespace(output_list=QListWidget(), output_label=QLabel(), fusion_results=[], fusion_result=image)
    manager = OutputManager(panel)
    manager.update_output_list_for_fusion("result", context=ctx)
    parameters["kernel_size"] = 31
    manager._refresh_output_tooltip(0)
    tooltip = panel.output_list.item(0).toolTip()
    assert "spatial tiles (64 × 48 px input)" in tooltip
    assert "Block: 48 × 48 px · Grid overlap setting: 24 px · Tile passes: 2" in tooltip
    assert "Configured block limit: 100 px · Configured overlap: 64 px" in tooltip
    assert f'{trans.t("label_kernel_guided").rstrip(":： ")} 9' in tooltip
    assert trans.t("info_fusion_device").format("CPU") in tooltip and trans.t("retouch_unexported") in tooltip

    # Empty array transport
    sites = np.array([3, 7], np.int64)
    encoder = FrameEncoder(allow_shared_memory=False)
    decoded = FrameDecoder().decode(encoder.encode({
        "repair": partial(_repair_persistent_sites, isolated_sites=sites,
                          cluster_sites=np.empty(0, np.int64), cluster_bad_mask=None),
        "mask": np.zeros((0, 5), np.uint8),
    }))
    assert decoded["repair"].func is _repair_persistent_sites
    np.testing.assert_array_equal(decoded["repair"].keywords["isolated_sites"], sites)
    cluster_sites = decoded["repair"].keywords["cluster_sites"]
    assert cluster_sites.shape == (0,) and cluster_sites.dtype == np.int64
    assert decoded["mask"].shape == (0, 5) and decoded["mask"].dtype == np.uint8
    encoder.close()

    # Defect repair coordinates in full and prepared ROI
    for prepared_roi in (False, True):
        d_frames = [np.full((64, 88, 3), value, np.uint8) for value in (96, 120)]
        for f in d_frames:
            f[12, 16], f[61, 84] = 255, 0
        opts = {}
        if prepared_roi:
            prep = ROIAlignmentWorker(d_frames, alignment="none", auto_defect_repair=True)
            al, err = _start(prep)
            _wait(prep, qapp)
            assert not err and len(al) == 1
            d_frames = al[0][0]
            opts = {"roi_rect": QRectF(8, 8, 48, 40), "roi_preprocessed": True, "roi_defect_repair": prep.defect_repair}
        dw = _ui_rp.RenderProcessWorker(d_frames, algorithm="openfocus_b", auto_defect_repair=True,
                                                thread_count=1, use_gpu=False, **opts)
        dres, derr = _start(dw)
        _wait(dw, qapp)
        assert not derr and len(dres) == 1
        assert dres[0][1].shape[:2] == ((40, 48) if prepared_roi else (64, 88))
        assert dw.fusion_details.defect_repair.count == 2
        dimg = visualize_defect_map(dw.fusion_details.defect_repair)
        assert dimg.shape == (64, 88)
        np.testing.assert_array_equal(np.argwhere(dimg == 255), [[12, 16], [61, 84]])

    # Legacy tooltip, V4 backends, and registration accelerator/reuse tooltips
    with monkeypatch.context() as m:
        m.setattr(trans, "current_lang", "zh")
        l_ctx = SimpleNamespace(algorithm="stackmffv3", parameters={
            "fusion_parameters": {"mode": "hard"}, "tile_enabled": True,
            "tile_block_size": 1024, "defect_mask_path": "private/location.tif"})
        ltip = "\n".join(_fusion_tooltip_lines(OutputRecord.create(None, "archived", context=l_ctx)))
        assert trans.t("radio_ai_hard") in ltip and trans.t("sensor_mask") in ltip
        assert "1024" not in ltip and "private" not in ltip
        assert trans.t("output_fusion_whole").split("（")[0] not in ltip and trans.t("output_fusion_tiled").split("（")[0] not in ltip

    for gpu_tiles, backend in ((0, "CPU"), (1, "CPU + PyTorch CUDA (test GPU)"), (2, "PyTorch CUDA (test GPU)")):
        rem = gpu_tiles
        with monkeypatch.context() as m:
            m.setattr(runtime, "_PACK", (("TENSORRT", "TORCH_CUDA"), (), "test GPU"))
            m.setattr(runtime, "_DEVICE", "CPU")
            m.setattr(runtime, "_AVAILABLE_PROVIDERS", ())
            m.setattr(resource_policy, "probe_resources", lambda kind="CPU": ResourceSnapshot(
                available_ram=8 << 30, total_ram=16 << 30, physical_cores=2, logical_cpus=2,
                device_kind=kind, free_vram=4 << 30, total_vram=8 << 30))

            def run_native(planes, _model, device, *_):
                nonlocal rem
                assert device == "TORCH_CUDA"
                if not rem:
                    raise WorkerError("test device rejected the tile")
                rem -= 1
                return planes * 2, device

            m.setattr(runtime, "_run_native", run_native)
            v4_frames = [np.full((64, 128, 3), v, np.uint8) for v in (80, 160)]
            fusion = MultiFocusFusion("stackmffv4", tile_block_size=64, tile_overlap=0, tile_threshold=64, exposure_match=False)
            v4_img = fusion.fuse(v4_frames, thread_count=1)
            assert fusion.fusion_details.tile_grid == (64, 0, 2)
            p2 = SimpleNamespace(output_list=QListWidget(), output_label=QLabel(), fusion_results=[], fusion_result=v4_img)
            OutputManager(p2).update_output_list_for_fusion("result", fusion_details=fusion.fusion_details)
            v4_tip = p2.output_list.item(0).toolTip()
            assert f"Inference backend: {backend}\n" in v4_tip
            assert ("test device rejected the tile" in v4_tip) == ("CPU" in backend)

    p3 = SimpleNamespace(output_list=QListWidget(), output_label=QLabel(), fusion_results=[])
    m3 = OutputManager(p3)
    dispatch = RegistrationDispatch("ecc", "CPU", "CPU", "OpenCL: Test GPU", True)
    for kind in ("fusion", "aligned"):
        img = np.zeros((8, 9), np.uint8) if kind == "fusion" else None
        rec = OutputRecord.create(img, "result", kind=kind, registration_details=RegistrationDetails((dispatch,)))
        if kind == "fusion":
            rec.tooltip_details = ("Fusion Device: OpenCL: Test GPU",)
        tip = m3._insert_output(img, "result", rec).toolTip().splitlines()
        assert {"Registration Device: CPU", "ECC Resize Accelerator: OpenCL: Test GPU", "ECC Resize: CPU fallback used"} <= set(tip)
        assert ("Fusion Device: OpenCL: Test GPU" in tip) == (kind == "fusion")
        leg = m3._insert_output(img, "cached", OutputRecord.create(
            img, "cached", kind=kind, registration_details=RegistrationDetails(reuse="disk_plan"))).toolTip().splitlines()
        assert "Registration: reused cached transforms (applied on CPU)" in leg
        assert "Original Registration Device: unavailable" in leg and "Original Registration Device: CPU" not in leg
        rep = m3._insert_output(img, "replayed", OutputRecord.create(
            img, "replayed", kind=kind, registration_details=RegistrationDetails((dispatch,), "disk_plan", "OpenCL: Test GPU"))).toolTip().splitlines()
        assert "Registration: reused cached transforms (applied on OpenCL: Test GPU)" in rep and "Original Registration Device: CPU" in rep


@pytest.mark.parametrize("alignment", ["none", "openfocus"])
def test_spawned_render_preserves_uint16_and_lazy_alignment(qapp, tmp_path, scratch, alignment):
    frames = _sources(tmp_path)
    options = dict(algorithm="openfocus_a", alignment=alignment, tile_enabled=True, tile_threshold=1,
                   thread_count=1, use_gpu=False, exposure_match=False, collect_alignment_report=True)
    baseline, baseline_errors = [], []
    reference = RenderWorker(frames, **options)
    reference.finished_signal.connect(lambda *v: baseline.append(v))
    reference.error_signal.connect(baseline_errors.append)
    reference.run()
    assert not baseline_errors
    worker = _ui_rp.RenderProcessWorker(frames, **options)
    results, errors = _start(worker)
    _wait(worker, qapp)
    assert not errors and worker.child_pid is not None and worker.child_pid != os.getpid()
    assert list((tmp_path / "logs").glob("openfocus-*.log"))
    processed, fused, registered, *_ = results[0]
    assert fused.dtype == np.uint16 and np.any(fused % 257 != 0) and not fused.flags.writeable
    np.testing.assert_array_equal(fused, baseline[0][1])
    expected_type = source_frames.SourceFrame if alignment == "none" else source_frames.ProcessedFrame
    assert all(isinstance(frame, expected_type) for frame in processed)
    for frame, exp in zip(processed, baseline[0][0]):
        np.testing.assert_array_equal(source_frames.resolve_frame(frame), source_frames.resolve_frame(exp))
    assert registered == (alignment != "none") and worker.alignment_report == reference.alignment_report
    expected_dispatch = None if alignment == "none" else RegistrationDetails((RegistrationDispatch("openfocus", "CPU", "CPU"),))
    assert worker.registration_details == reference.registration_details == expected_dispatch
    assert worker.fusion_details == reference.fusion_details and worker.fusion_details.tile_grid is None
    assert worker.fusion_details.input_size == tuple(processed[0].shape[1::-1])
    root, path = fused, None
    while getattr(root, "base", None) is not None:
        if isinstance(root, np.memmap):
            path = Path(root.filename)
        root = root.base
    assert path.exists()
    view = fused[1:-1, 1:-1]
    del fused
    results.clear()
    assert path.exists()
    del view
    gc.collect()
    assert not path.exists()


@pytest.mark.parametrize("target", [_crash_child, _abort_child])
def test_native_child_failure_keeps_application_alive_and_allows_retry(qapp, tmp_path, scratch, monkeypatch, caplog, target):
    _setup_openfocus_caplog(caplog, monkeypatch)
    frames = _sources(tmp_path)
    with monkeypatch.context() as m:
        m.setattr(render_process, "_render_child", target)
        worker = _ui_rp.RenderProcessWorker(frames, algorithm="openfocus_a", thread_count=1, use_gpu=False)
        results, errors = _start(worker)
        _wait(worker, qapp)
    assert not results and len(errors) == 1
    fields = _child_evidence(caplog)
    assert fields["error_origin"] == "child_exit" and fields["error_category"] == worker.failure_category == "runtime"
    assert "error" not in fields
    if target is _crash_child:
        assert fields["render_stage"] == "fuse" and fields["exit_code"] == 23
    else:
        assert fields["render_stage"] == "prepare" and fields["exit_code"] != 0
    assert qapp is not None and not qapp.closingDown() and not list(scratch.glob("openfocus-frame-*"))
    retry = _ui_rp.RenderProcessWorker(frames, algorithm="openfocus_a", tile_enabled=False, thread_count=1,
                                               use_gpu=False, exposure_match=False)
    r2, e2 = _start(retry)
    _wait(retry, qapp)
    assert not e2 and r2[0][1].dtype == np.uint16


def test_child_exit_without_terminal_packet_still_reports_failure(qapp, scratch, monkeypatch, caplog):
    _setup_openfocus_caplog(caplog, monkeypatch)
    with monkeypatch.context() as m:
        m.setattr(render_process, "_render_child", _silent_child)
        w_sil = _ui_rp.RenderProcessWorker([], algorithm=None, need_fusion=False)
        res, err = _start(w_sil)
        _wait(w_sil, qapp)
        assert not res and len(err) == 1
        assert _child_evidence(caplog) == {"error_category": "runtime", "error_origin": "child_exit",
                                           "render_stage": "align", "exit_code": 0}


def test_cancel_during_child_startup_publishes_no_result(qapp, tmp_path, scratch, monkeypatch, caplog):
    _setup_openfocus_caplog(caplog, monkeypatch)
    frames = _sources(tmp_path)
    w_can = _ui_rp.RenderProcessWorker(frames, algorithm="openfocus_a", thread_count=1, use_gpu=False)
    res_c, err_c = _start(w_can)
    timer = QTimer()
    timer.timeout.connect(lambda: (setattr(w_can, "is_cancelled", True), timer.stop()) if w_can.child_pid is not None else None)
    timer.start(10)
    _wait(w_can, qapp)
    timer.stop()
    assert not res_c and w_can.fusion_details is None and len(err_c) == 1 and err_c[0].startswith("CANCELLED:")
    assert all(getattr(r, "event", None) != "render_child_error" and not hasattr(r, "report_child_evidence") for r in caplog.records)
    assert not list(scratch.glob("openfocus-frame-*"))


def test_changed_source_is_reported_without_publishing_stale_pixels(qapp, tmp_path, scratch):
    frames = _sources(tmp_path)
    path = frames[0].path
    assert image_utils.imwrite_auto(path, np.full((48, 64, 3), 1777, dtype=np.uint16))
    worker = _ui_rp.RenderProcessWorker(
        frames, algorithm="openfocus_a", tile_enabled=False, thread_count=1, use_gpu=False)
    results, errors = _start(worker)
    _wait(worker, qapp)
    assert not results and len(errors) == 1 and path in errors[0]


def test_registered_extension_and_composite_alignment_execute_in_child(qapp, scratch, monkeypatch):
    with monkeypatch.context() as m:
        m.setattr(algorithms, "_FUSION", dict(algorithms._FUSION))
        m.setattr(algorithms, "_REGISTRATION", dict(algorithms._REGISTRATION))
        params = (algorithms.ParameterSpec("fraction", "test_fraction", .25, 0, 1, .05, 2),
                  algorithms.ParameterSpec("direction", "test_direction", "forward", choices=("forward", "reverse")))
        algorithms.register_fusion(algorithms.FusionAlgorithm(
            "isolated_extension", "test_extension", "Extension", "Extension", "tests.test_algorithms:Extension.blend", params))
        algorithms.register_registration(algorithms.RegistrationAlgorithm(
            "isolated_shift", "test_shift", "Shift", "tests.test_algorithms:Extension.shift",
            (algorithms.ParameterSpec("delta", "test_delta", 3, -20, 20),)))
        algorithms.register_registration(algorithms.RegistrationAlgorithm(
            "isolated_double", "test_double", "Double", "tests.test_algorithms:Extension.double"))
        algorithms.register_registration(algorithms.RegistrationAlgorithm(
            "isolated_composite", "test_composite", "Composite", steps=("isolated_shift", "isolated_double")))
        imgs = [np.full((16, 20, 3), v, np.uint8) for v in (20, 100)]
        w_ext = _ui_rp.RenderProcessWorker(
            imgs, algorithm="isolated_extension", alignment="isolated_composite", registration_parameters={"delta": 7},
            fusion_parameters={"fraction": .25, "direction": "reverse"}, roi_rect=QRect(4, 3, 5, 6),
            thread_count=1, use_gpu=False, tile_enabled=False, exposure_match=False)
        res_ext, err_ext = _start(w_ext)
        _wait(w_ext, qapp)
        assert not err_ext
        np.testing.assert_array_equal(res_ext[0][1], np.full((6, 5, 3), 174, np.uint8))
        assert w_ext.fusion_details.input_size == (20, 16) and w_ext.fusion_details.tile_grid is None
        assert dict(w_ext.fusion_details.parameters) == {"fraction": .25, "direction": "reverse"}


@pytest.mark.parametrize("persistent", [False, True])
def test_heap_input_snapshot_survives_parent_staging_release(qapp, scratch, monkeypatch, persistent):
    from multiprocessing.shared_memory import SharedMemory
    from core import frame_transport

    if persistent:
        monkeypatch.delenv("OPENFOCUS_DISABLE_PERSISTENT_RENDER_WORKER", raising=False)
    else:
        monkeypatch.setenv("OPENFOCUS_DISABLE_PERSISTENT_RENDER_WORKER", "1")
    monkeypatch.setattr(resource_policy, "probe_memory", lambda: ResourceSnapshot(available_ram=8 << 30, total_ram=16 << 30))
    image = (np.arange(256 * 384 * 3, dtype=np.uint32).reshape(256, 384, 3) * 7 + 1003).astype(np.uint16)
    source = image[::-1, ::2]
    expected = source.copy()
    staged, published = [], []
    encode, decode_shared = frame_transport.FrameEncoder.encode, frame_transport._shm_decode

    def record_encode(encoder, value):
        token = encode(encoder, value)
        if value is source and token[0] == "value":
            assert token[2] == "shm"
            staged.append(token[3][0])
        return token

    monkeypatch.setattr(frame_transport.FrameEncoder, "encode", record_encode)
    monkeypatch.setattr(frame_transport, "_shm_decode", lambda tok: (published.append(tok[0]), decode_shared(tok))[1])
    worker = _ui_rp.RenderProcessWorker([source, source], algorithm="openfocus_a",
                                                thread_count=1, use_gpu=False, tile_enabled=False, exposure_match=False)
    results, errors = _start(worker)
    _wait(worker, qapp)
    assert not errors and len(results) == 1 and len(staged) == 1 and published
    for name in [*staged, *published]:
        with pytest.raises(FileNotFoundError):
            SharedMemory(name=name)
    image.fill(0)
    for frame in results[0][0]:
        np.testing.assert_array_equal(frame, expected)
        assert not frame.flags.writeable
    np.testing.assert_array_equal(results[0][1], expected)


@pytest.mark.parametrize("isolated", [False, True])
def test_nonstreaming_reuse_preserves_provenance_and_releases_history(qapp, tmp_path, isolated_process_env, monkeypatch, isolated):
    scratch = tmp_path / "scratch"
    scratch.mkdir()
    monkeypatch.setattr(storage, "_storage_directory", str(scratch))
    monkeypatch.setattr(algorithms, "_FUSION", dict(algorithms._FUSION))
    algorithms.register_fusion(algorithms.FusionAlgorithm(
        "retention_extension", "test_extension", "Extension", "Extension", "tests.test_algorithms:Extension.blend"))
    frames = _sources(tmp_path)
    options = dict(alignment="openfocus", thread_count=1, tile_enabled=False, use_gpu=False, sort_mode="off", exposure_match=False)
    first = _ui_rp.RenderProcessWorker(frames, algorithm="openfocus_a", **options)
    initial, errors = _start(first)
    _wait(first, qapp)
    assert not errors and len(initial) == 1
    aligned = initial[0][0]
    assert all(isinstance(f, source_frames.RetainedFrame) for f in aligned)
    paths = [Path(storage.describe_frame(f.pixels)["path"]) for f in aligned]
    cls = _ui_rp.RenderProcessWorker if isolated else RenderWorker
    second = cls(frames, aligned_images=aligned, is_images_aligned=True,
                 last_alignment_options=(first.alignment, first.registration_parameters, first._reverse_registration),
                 algorithm="retention_extension", **options)
    results, errors = [], []
    second.finished_signal.connect(lambda *v: results.append(v))
    second.error_signal.connect(errors.append)
    if isolated:
        second.start()
        _wait(second, qapp)
    else:
        second.run()
    assert not errors and len(results) == 1 and second.alignment_reused
    assert all(isinstance(f, source_frames.RetainedFrame) for f in results[0][0])
    context = build_render_context(results[0][0], results[0][1])
    assert context is not None
    Path(frames[0].path).write_bytes(b"changed source")
    with pytest.raises(OSError, match="Source changed"):
        source_frames.resolve_frame(results[0][0][0])
    initial.clear()
    results.clear()
    del aligned
    first.deleteLater()
    second.deleteLater()
    del first, second
    QCoreApplication.sendPostedEvents(None, QEvent.Type.DeferredDelete)
    qapp.processEvents()
    source_frames.SOURCE_CACHE.clear()
    gc.collect()
    assert all(not p.exists() for p in paths) and not any(isinstance(f.image, source_frames.RetainedFrame) for f in context.frames)


@pytest.mark.parametrize("existing", [False, True])
@pytest.mark.parametrize("fits", [False, True])
def test_aligned_and_prepared_caches_share_retention_budget(qapp, tmp_path, scratch, monkeypatch, existing, fits):
    frames = _sources(tmp_path)
    aligned = [source_frames.crop_frame(f, 0, 0, f.shape[1], f.shape[0]) for f in frames]
    if existing:
        with cache.render_scope(frames):
            for f in aligned:
                source_frames.resolve_frame(f)
            aligned = cache.retain_aligned_frames(aligned)
        assert all(isinstance(f, source_frames.RetainedFrame) for f in aligned)
    prepared = [np.zeros((16,), np.uint8)]
    monkeypatch.setattr(cache, "RETAINED_FRAME_LIMIT_BYTES",
                        sum(f.nbytes for f in aligned) + prepared[0].nbytes - (0 if fits else 1))
    worker = RenderWorker(frames, aligned_images=aligned if existing else None, is_images_aligned=existing,
                          algorithm="openfocus_a", alignment="openfocus", thread_count=1,
                          tile_enabled=False, use_gpu=False, sort_mode="off", exposure_match=False, retain_aligned_pixels=True)
    worker.last_alignment_options = (worker.alignment, worker.registration_parameters, worker._reverse_registration)
    if not existing:
        monkeypatch.setattr(worker, "_run_registration", lambda images, should_cancel=None: (aligned, 0.0))

    def fuse(images, **_kw):
        for img in images:
            source_frames.resolve_frame(img)
        worker.prepared_cache = prepared
        return np.zeros(frames[0].shape, frames[0].dtype), "CPU", 0.0

    monkeypatch.setattr(worker, "_run_fusion", fuse)
    results = []
    worker.finished_signal.connect(lambda *v: results.append(v))
    worker._run_admitted()
    output = results[0][0]
    assert all(isinstance(f, source_frames.RetainedFrame) == (existing or fits) for f in output)
    assert (worker.prepared_cache is None) == (existing and not fits)
    retained_bytes = sum(f.nbytes for f in output if isinstance(f, source_frames.RetainedFrame))
    assert retained_bytes + sum(f.nbytes for f in worker.prepared_cache or ()) <= cache.RETAINED_FRAME_LIMIT_BYTES


def test_nonstreaming_mixed_positions_and_readonly_focus_map(qapp, tmp_path, scratch, monkeypatch):
    with monkeypatch.context() as m:
        m.setattr(algorithms, "_FUSION", dict(algorithms._FUSION))
        algorithms.register_fusion(algorithms.FusionAlgorithm(
            "mixed_extension", "test_extension", "Extension", "Extension", "tests.test_algorithms:Extension.blend"))
        frames = _sources(tmp_path)
        desc = source_frames.crop_frame(frames[0], 0, 0, frames[0].shape[1], frames[0].shape[0])
        with cache.render_scope(frames):
            source_frames.resolve_frame(desc)
            retained = cache.retain_aligned_frames([desc])[0]
        assert isinstance(retained, source_frames.RetainedFrame)
        ordinary = np.full(frames[0].shape, 321, frames[0].dtype)
        worker = RenderWorker(frames, aligned_images=[ordinary, retained], is_images_aligned=True,
                              algorithm="mixed_extension", alignment="openfocus", thread_count=1,
                              tile_enabled=False, use_gpu=False, sort_mode="off", exposure_match=False)
        worker.last_alignment_options = (worker.alignment, worker.registration_parameters, worker._reverse_registration)
        results = []
        worker.finished_signal.connect(lambda *v: results.append(v))
        worker._run_admitted()
        np.testing.assert_array_equal(results[0][0][0], ordinary)
        assert results[0][0][1] is retained

    shape = (32, 39)
    sharp = (np.indices(shape).sum(axis=0) % 2 * 240 + 8).astype(np.uint8)
    flat = np.full(shape, 128, np.uint8)
    fw = _ui_rp.RenderProcessWorker([sharp, flat], algorithm="openfocus_c", use_gpu=False,
                                            sort_mode="desc", fusion_parameters={"smoothing": 1}, thread_count=1, exposure_match=False)
    stages = []
    fw.stage_signal.connect(stages.append)
    fres, ferr = _start(fw)
    _wait(fw, qapp)
    assert len(fres) == 1 and not ferr and stages[-2:] == ["finalize", "publish"]
    ret = fw.rendered_depth
    idx = ret["index"]
    assert ret["frame_count"] == 2 and ret["reverse_order"] and ret["valid_rect"] == (0, 0, shape[1], shape[0])
    assert idx.dtype == np.float32 and not idx.flags.writeable
    mapping = storage.describe_frame(idx)
    assert Path(mapping["path"]).parent.is_relative_to(scratch) and storage.owns_temp_file(mapping["path"])
    np.testing.assert_array_equal(idx[1:-1, 1:-1], 1)


def test_persistent_render_worker_reuses_pid_recovers_crash_and_tracks_scratch(qapp, tmp_path, scratch, monkeypatch):
    frames = _sources(tmp_path)
    opts = dict(algorithm="openfocus_b", use_gpu=False, sort_mode="off", thread_count=1, exposure_match=False)
    try:
        render_process.shutdown_persistent_worker()
        first = _ui_rp.RenderProcessWorker(frames, **opts)
        first.live_preview_requested = True
        r1, e1 = _start(first)
        _wait(first, qapp)
        assert len(r1) == 1 and not e1 and first.child_pid is not None
        pid1 = first.child_pid

        second = _ui_rp.RenderProcessWorker(frames, **opts)
        second.live_preview_requested = True
        r2, e2 = _start(second)
        _wait(second, qapp)
        assert len(r2) == 1 and not e2 and second.child_pid == pid1

        handle = render_process._PERSISTENT_HANDLE
        assert handle is not None and handle.process is not None
        handle.process.kill()
        handle.process.join()

        third = _ui_rp.RenderProcessWorker(frames, **opts)
        r3, e3 = _start(third)
        _wait(third, qapp)
        assert len(r3) == 1 and not e3 and third.child_pid is not None and third.child_pid != pid1
        pid3 = third.child_pid

        other_scratch = tmp_path / "scratch_other"
        other_scratch.mkdir()
        monkeypatch.setattr(storage, "_storage_directory", str(other_scratch))
        fourth = _ui_rp.RenderProcessWorker(frames, **opts)
        r4, e4 = _start(fourth)
        _wait(fourth, qapp)
        assert len(r4) == 1 and not e4 and fourth.child_pid is not None and fourth.child_pid != pid3

    finally:
        render_process.shutdown_persistent_worker()


def _raw_stack(tmp_path):
    from utils.linear_dng import LinearDNGMetadata, write_linear_dng
    noise = np.random.default_rng(3).integers(3000, 20000, (128, 128, 3)).astype(np.uint16)
    meta = LinearDNGMetadata(
        ((0.8293, -0.1611, -0.1132), (-0.4759, 1.2711, 0.2275), (-0.1013, 0.2415, 0.5509)),
        (1024 / 1853, 1.0, 1024 / 1667), "Example", "Example Camera")
    paths = [str(tmp_path / f"{i}.dng") for i in range(2)]
    for path in paths:
        write_linear_dng(path, cv2.GaussianBlur(noise, (5, 5), 0), meta)
    return paths


def _assert_developed(image, path, develop):
    from core.image_loader import _read_raw
    expected = _read_raw(path, settings=develop)
    top, left = ((whole - kept) // 2 for whole, kept in zip(expected.shape, image.shape[:2]))  # alignment may trim the border
    expected = expected[top:top + image.shape[0], left:left + image.shape[1]]
    assert np.abs(image.astype(int) - expected).mean() < 250, develop


def _profile_when_loaded(path, develop):
    from core.image_loader import _read_icc_profile
    from core.raw_develop import override_raw_develop_settings
    with override_raw_develop_settings(develop):
        return _read_icc_profile(path)


def test_reused_render_process_follows_changed_raw_settings(qapp, tmp_path, scratch):
    pytest.importorskip("rawpy")
    from core.image_loader import ImageStackLoader
    from core.raw_develop import RawDevelopSettings, load_raw_develop_settings, save_raw_develop_settings
    paths = _raw_stack(tmp_path)
    opts = dict(algorithm="openfocus_b", use_gpu=False, sort_mode="off", thread_count=1, exposure_match=False)
    before, pids = load_raw_develop_settings(), set()
    try:
        render_process.shutdown_persistent_worker()
        for develop in (RawDevelopSettings(), RawDevelopSettings(auto_bright=True), RawDevelopSettings(exposure_ev=-1.0),
                        RawDevelopSettings(output_color="prophoto"), RawDevelopSettings()):
            save_raw_develop_settings(develop)
            source_frames.SOURCE_CACHE.clear()
            loader = ImageStackLoader()
            assert loader.load_from_filepaths(paths)[0]
            worker = _ui_rp.RenderProcessWorker(loader.images, **opts)
            results, errors = _start(worker)
            _wait(worker, qapp)
            assert len(results) == 1 and not errors
            pids.add(worker.child_pid)
            _assert_developed(results[0][1], paths[0], develop)
        assert len(pids) == 1, "the settings must reach a process that is reused"
    finally:
        render_process.shutdown_persistent_worker()
        save_raw_develop_settings(before)


@pytest.fixture
def raw_window(qapp, tmp_path, monkeypatch):
    pytest.importorskip("rawpy")
    from core.raw_develop import RawDevelopSettings, save_raw_develop_settings
    from tests.test_control_channel import _destroy_main_window, _new_main_window
    paths = _raw_stack(tmp_path)
    window = _new_main_window(qapp, tmp_path, monkeypatch)
    monkeypatch.setattr("controllers.source_manager._confirm_dialog", lambda *_a, **_k: True)
    try:
        render_process.shutdown_persistent_worker()
        window.source_manager._start_load_worker(filepaths=paths)
        assert wait_until(lambda: window.source_manager._load_worker is None and len(window.raw_images) == 2, timeout=20, qapp=qapp)
        window.set_fusion_method("guided_filter")
        yield window, paths
    finally:
        render_process.shutdown_persistent_worker()
        save_raw_develop_settings(RawDevelopSettings())
        _destroy_main_window(qapp, window)


def _develop_with(window, settings):
    from dialogs.raw_develop import RawDevelopDialog
    dialog = RawDevelopDialog(window, initial_settings=settings)
    dialog._apply()
    assert dialog.result()


def _render_in(window, qapp, start=None):
    manager = window.render_manager
    window.fusion_result = None
    assert (start or (lambda: manager.start_render(interactive=False)))() == "started"
    worker = manager.worker
    assert wait_until(lambda: manager.worker is None, timeout=60, qapp=qapp)
    assert window.fusion_result is not None, manager.last_error
    return worker


@pytest.mark.parametrize("alignment", ["none", "openfocus"])
def test_window_render_after_a_raw_settings_change_uses_the_new_settings(qapp, raw_window, alignment):
    from core.raw_develop import RawDevelopSettings
    window, paths = raw_window
    window.set_alignment_method(alignment)
    manager, pids = window.render_manager, set()
    for develop in (RawDevelopSettings(), RawDevelopSettings(auto_bright=True),
                    RawDevelopSettings(output_color="prophoto"), RawDevelopSettings()):
        _develop_with(window, develop)
        pids.add(_render_in(window, qapp).child_pid)
        _assert_developed(window.fusion_result, paths[0], develop)
        profile = _profile_when_loaded(paths[0], develop)
        record = next(row for _, _, row in window.output_manager._iter_rows())
        assert record.icc_profile == profile and set(record.context.frame_icc_profiles) == {profile}
        assert window.image_icc_profiles == [profile] * 2
    assert len(pids) == 1
    key = manager._alignment_key([0, 1])
    _develop_with(window, develop)
    assert manager._alignment_key([0, 1]) == key, "unchanged settings keep the alignment"


def test_render_labels_its_colors_when_the_window_still_has_old_profiles(qapp, raw_window):
    from core.raw_develop import RawDevelopSettings
    window, paths = raw_window
    loaded, develop = list(window.image_icc_profiles), RawDevelopSettings(output_color="prophoto")
    _develop_with(window, develop)
    window.image_icc_profiles = loaded  # as after Reset Stack or an undo
    _render_in(window, qapp)
    _assert_developed(window.fusion_result, paths[0], develop)
    record = next(row for _, _, row in window.output_manager._iter_rows())
    assert record.icc_profile == _profile_when_loaded(paths[0], develop) != loaded[0]


def test_profiles_follow_the_settings_only_where_pixels_are_still_to_be_developed(tmp_path):
    pytest.importorskip("rawpy")
    from core.image_loader import ImageStackLoader, _raw_output_icc_profile
    from core.raw_develop import RawDevelopSettings, developed_profiles
    from core.source_frames import ProcessedFrame, RetainedFrame
    loader = ImageStackLoader()
    assert loader.load_from_filepaths(_raw_stack(tmp_path))[0]
    photo = loader.images[0]
    options = dict(source=photo, processor=None, shape=photo.shape, dtype=photo.dtype, should_cancel=None, scratch_bytes=0)
    kept = RetainedFrame(**options, pixels=np.zeros(photo.shape, photo.dtype))
    frames = [photo, ProcessedFrame(**options), kept, np.zeros((4, 4, 3), np.uint8)]
    new = _raw_output_icc_profile("prophoto")
    assert developed_profiles(frames, [b"old"] * 4, RawDevelopSettings(output_color="prophoto")) == (new, new, b"old", b"old")


@pytest.mark.parametrize("aligned_before", [True, False])
@pytest.mark.parametrize("alignment", ["ecc", "openfocus"])
def test_queued_render_keeps_its_raw_settings_after_a_change(qapp, raw_window, monkeypatch, alignment, aligned_before):
    from core.raw_develop import RawDevelopSettings
    from core.source_frames import resolve_frame
    window, paths = raw_window
    process_worker = _ui_rp.RenderProcessWorker
    # A stack above the retention limit keeps descriptors of its aligned photos, not their pixels.
    monkeypatch.setattr("controllers.render_manager.RenderProcessWorker",
                        lambda *a, **k: process_worker(*a, **{**k, "retain_aligned_pixels": False}), raising=False)
    window.set_fusion_method("openfocus_b")
    window.set_alignment_method(alignment)
    queued, changed = RawDevelopSettings(), RawDevelopSettings(exposure_ev=-2.0, output_color="prophoto")
    _develop_with(window, queued)
    if aligned_before:
        _render_in(window, qapp)
    item = window.render_queue.get_job(window.enqueue_render_job())
    _develop_with(window, changed)
    _render_in(window, qapp, lambda: window.render_manager.start_queued_render(item))
    _assert_developed(window.fusion_result, paths[0], queued)
    record = next(row for _, _, row in window.output_manager._iter_rows())
    assert record.icc_profile == _profile_when_loaded(paths[0], queued)
    if not aligned_before:
        _assert_developed(resolve_frame(window.aligned_images[0]), paths[0], queued)
    _render_in(window, qapp)
    _assert_developed(window.fusion_result, paths[0], changed)


def test_queued_crop_keeps_its_color_profile_after_a_change(qapp, raw_window):
    from core.algorithms import CROP_ONLY_ALIGNMENT
    from core.raw_develop import RawDevelopSettings
    from core.source_frames import resolve_frame
    window, paths = raw_window
    window.set_fusion_method("none")
    item = window.render_queue.get_job(window.enqueue_render_job(align_method=CROP_ONLY_ALIGNMENT))
    _develop_with(window, RawDevelopSettings(output_color="prophoto"))
    window.render_manager.start_queued_render(item)
    record = next(row for _, _, row in window.output_manager._iter_rows())
    assert record.icc_profile == _profile_when_loaded(paths[0], RawDevelopSettings())
    _assert_developed(resolve_frame(record.aligned_frames[0]), paths[0], RawDevelopSettings())


def test_window_render_ignores_the_raw_settings_of_a_running_watch_folder(qapp, raw_window):
    from core.raw_develop import RawDevelopSettings, override_raw_develop_settings
    window, paths = raw_window
    own = RawDevelopSettings(exposure_ev=-1.0)
    _develop_with(window, own)
    key = window.render_manager._alignment_key([0, 1])
    with override_raw_develop_settings(RawDevelopSettings(exposure_ev=-3.0, output_color="prophoto")):
        assert window.render_manager._alignment_key([0, 1]) == key
        item = window.render_queue.get_job(window.enqueue_render_job())
        _render_in(window, qapp)
    assert item.options["raw_develop"]["exposure_ev"] == -1.0
    _assert_developed(window.fusion_result, paths[0], own)


def test_render_retry_after_memory_rejection_starts_new_child(qapp, tmp_path, scratch, monkeypatch):
    frames = _sources(tmp_path)
    opts = dict(algorithm="openfocus_b", use_gpu=False, sort_mode="off", thread_count=1, exposure_match=False)
    try:
        render_process.shutdown_persistent_worker()
        with monkeypatch.context() as limited:
            limited.setattr(render_process, "make_process_budget", lambda _s: ProcessBudget(1, 1))
            failed = _ui_rp.RenderProcessWorker(frames, **opts)
            rf, ef = _start(failed)
            _wait(failed, qapp)
        assert not rf and ef and failed.failure_category == "resource_limit"
        retry = _ui_rp.RenderProcessWorker(frames, **opts)
        rr, er = _start(retry)
        _wait(retry, qapp)
        assert len(rr) == 1 and not er and retry.child_pid != failed.child_pid
    finally:
        render_process.shutdown_persistent_worker()


def test_prewarm_shutdown_heavy_job_preemption_and_v4_cuda_warmup(tmp_path, monkeypatch):
    from fusion_methods import neural_runtime

    with monkeypatch.context() as m:
        m.setattr(neural_runtime, "refresh_accelerator_pack", lambda: None)
        m.setattr(neural_runtime, "_PACK", (("TORCH_CUDA",), ("python",), "NVIDIA"))
        m.setattr(neural_runtime, "_vram_snapshot", lambda _k: None)
        with neural_runtime.reuse_v4_cuda_worker(lambda: False, None):
            pass

    monkeypatch.delenv("OPENFOCUS_DISABLE_PERSISTENT_RENDER_WORKER", raising=False)
    monkeypatch.setattr(resource_policy, "probe_memory", lambda: None)
    monkeypatch.setattr(resource_policy, "ram_budget", lambda _: 1024**3)

    # 1. Shutdown cancels prewarm while starting
    entered_s, release_s, closed_s = Event(), Event(), []
    handle_s = SimpleNamespace(process=SimpleNamespace(start=lambda: (entered_s.set(), release_s.wait(10))),
                               close=lambda *, bounded: closed_s.append(("handle", bounded)))
    child_s = SimpleNamespace(close=lambda: closed_s.append(("child", True)))
    with monkeypatch.context() as m:
        m.setattr(render_process, "_create_persistent_worker", lambda *_: (handle_s, child_s))
        render_process.shutdown_persistent_worker()
        try:
            assert render_process.prewarm_persistent_worker(tmp_path)
            _, finished = render_process._PREWARM
            assert entered_s.wait(5)
            render_process.shutdown_persistent_worker()
            assert not finished.is_set() and render_process._PERSISTENT_HANDLE is None
        finally:
            release_s.set()
            render_process.shutdown_persistent_worker()
        assert finished.is_set() and closed_s == [("child", True), ("handle", True)] and render_process._PERSISTENT_HANDLE is None

    # 2. Heavy job preempts prewarm & already-warm handle is noop
    ent_h, cancel_h, closed_h = Event(), Event(), []
    poll_conn = SimpleNamespace(send=lambda _m: None, poll=lambda t: (ent_h.set(), cancel_h.wait(t), False)[-1], close=lambda: None)
    handle_h = SimpleNamespace(process=SimpleNamespace(start=lambda: None, is_alive=lambda: True), parent_conn=poll_conn,
                               cancel_event=Event(), close=lambda *, bounded: closed_h.append(("handle", bounded)), v4_cuda_warm=False)
    with monkeypatch.context() as m:
        m.setattr(render_process, "_create_persistent_worker", lambda *_: (handle_h, SimpleNamespace(close=lambda: None)))
        render_process.shutdown_persistent_worker()
        try:
            assert render_process.prewarm_persistent_worker(tmp_path, warm_v4_cuda=True)
            _, finished_h = render_process._PREWARM
            assert ent_h.wait(5)
            with resource_policy.heavy_job():
                assert finished_h.is_set()
            assert closed_h == [("handle", True)]
        finally:
            cancel_h.set()
            render_process.shutdown_persistent_worker()

    warm_h = SimpleNamespace(process=SimpleNamespace(is_alive=lambda: True), close=lambda *, bounded=False: None, v4_cuda_warm=True)
    with render_process._PERSISTENT_LOCK:
        render_process._PERSISTENT_HANDLE = warm_h
    try:
        assert render_process.prewarm_persistent_worker(tmp_path, warm_v4_cuda=True) is False
    finally:
        with render_process._PERSISTENT_LOCK:
            render_process._PERSISTENT_HANDLE = None

    # 3. Warm v4 cuda requires confirmed child status
    replies, sent = iter([("idle", {"v4_cuda_warm": False}), ("idle", {"v4_cuda_warm": True})]), []
    reply_conn = SimpleNamespace(send=sent.append, poll=lambda _t: True, recv=lambda: next(replies), close=lambda: None)
    handle_c = SimpleNamespace(process=SimpleNamespace(start=lambda: None, is_alive=lambda: True), parent_conn=reply_conn,
                               cancel_event=Event(), compatible=lambda _d, _r: True, generation=0,
                               close=lambda *, bounded=False: None, v4_cuda_warm=False)
    with monkeypatch.context() as m:
        m.setattr(render_process, "_create_persistent_worker", lambda *_: (handle_c, SimpleNamespace(close=lambda: None)))
        render_process.shutdown_persistent_worker()
        handle_c.generation = render_process._PERSISTENT_GENERATION
        try:
            assert render_process.prewarm_persistent_worker(tmp_path, block=True, warm_v4_cuda=True) is False
            assert handle_c.v4_cuda_warm is False and sent == ["warmup_v4_cuda"]
            assert render_process.prewarm_persistent_worker(tmp_path, block=True, warm_v4_cuda=True) is True
            assert handle_c.v4_cuda_warm is True and sent == ["warmup_v4_cuda", "warmup_v4_cuda"]
            assert render_process.prewarm_persistent_worker(tmp_path, block=True, warm_v4_cuda=True) is False
            assert sent == ["warmup_v4_cuda", "warmup_v4_cuda"]
        finally:
            render_process.shutdown_persistent_worker()


@pytest.mark.parametrize("child_idle_warm", [False, True])
def test_persistent_render_v4_cuda_warm_tracks_child_idle_and_expires(tmp_path, monkeypatch, child_idle_warm):
    clock, sent, q = [100.0], [], []
    monkeypatch.setattr(render_process.time, "monotonic", lambda: clock[0])

    class FakeConn:
        def send(self, msg):
            sent.append(msg[0] if isinstance(msg, tuple) else msg)
            if isinstance(msg, tuple) and msg[0] == "run":
                q.extend([("completed", b"packet", (), ()), ("idle", {"v4_cuda_warm": child_idle_warm})])
            elif msg == "warmup_v4_cuda":
                q.append(("idle", {"v4_cuda_warm": False}))
        def poll(self, _timeout):
            return bool(q)
        def recv(self):
            return q.pop(0)
        def close(self):
            pass

    rev = render_process._LOADED_SOURCE_REVISION if render_process._windows_source_run() else None
    handle = render_process._PersistentWorkerHandle(
        process=SimpleNamespace(pid=4321, start=lambda: None, is_alive=lambda: True, join=lambda *a: None,
                                terminate=lambda: None, kill=lambda: None, close=lambda: None, exitcode=0),
        parent_conn=FakeConn(), cancel_event=Event(), directory=None, source_revision=rev,
        mailbox=SimpleNamespace(reset=lambda: None, shared=None), generation=0,
    )
    monkeypatch.delenv("OPENFOCUS_DISABLE_PERSISTENT_RENDER_WORKER", raising=False)
    monkeypatch.setattr(render_process, "_create_persistent_worker", lambda *_: (handle, SimpleNamespace(close=lambda: None)))
    monkeypatch.setattr(render_process, "make_process_budget", lambda _snap: {})
    monkeypatch.setattr(resource_policy, "probe_memory", lambda: None)
    monkeypatch.setattr(resource_policy, "ram_budget", lambda _: 1024**3)
    monkeypatch.setattr(render_process.storage, "capture_scratch", lambda: None)
    monkeypatch.setattr(render_process.storage, "_storage_directory", None)
    monkeypatch.setattr(render_process.FrameEncoder, "encode", lambda _s, _p: b"encoded")
    monkeypatch.setattr(render_process.FrameEncoder, "close", lambda _s, unlink=True: None)
    monkeypatch.setattr(render_process.FrameDecoder, "decode", lambda _s, _r: {"result": np.zeros((2, 2, 3), np.uint8)})
    worker = _ui_rp.RenderProcessWorker([], algorithm="stackmffv4", use_gpu=True, tile_block_size=None, need_fusion=True)
    monkeypatch.setattr(worker, "_finalize_exchange_result", lambda _ex, _rev: ("ok", set()))
    render_process.shutdown_persistent_worker()
    handle.generation = render_process._PERSISTENT_GENERATION
    try:
        assert worker._run_persistent_process(rev) == "ok" and handle.v4_cuda_warm is child_idle_warm
        if not child_idle_warm:
            assert render_process.prewarm_persistent_worker(block=True, warm_v4_cuda=True) is False
            assert "warmup_v4_cuda" in sent and "shutdown" not in sent
        else:
            assert render_process.prewarm_persistent_worker(block=True, warm_v4_cuda=True) is False
            assert "warmup_v4_cuda" not in sent
            clock[0] += render_process._V4_CUDA_IDLE_SECONDS + 1.0
            assert render_process.prewarm_persistent_worker(block=True, warm_v4_cuda=True) is False
            assert "warmup_v4_cuda" in sent and "shutdown" not in sent
    finally:
        render_process.shutdown_persistent_worker()


@pytest.mark.parametrize("mapped", [False, True], ids=["in-memory", "mapped"])
def test_roi_render_context_owns_crops_and_releases_full_frames(mapped):
    shape = (200, 300, 3)
    dtype = np.uint8 if mapped else np.uint16
    sources = [storage.create_frame(shape, dtype) if mapped else np.empty(shape, dtype) for _ in range(3)]
    paths = [source.filename for source in sources] if mapped else []
    for index, source in enumerate(sources):
        source.fill(40 * (index + 1))
    context = build_render_context(
        sources, np.array(sources[0][50:150, 60:260]), filenames=["a", "b", "c"],
        algorithm="test", roi_rect=(60, 50, 200, 100), roi_mode="crop",
    )
    assert context is not None
    for frame, source in zip(context.frames, sources):
        assert frame.image.shape == (100, 200, 3) and frame.image.dtype == dtype
        assert not np.shares_memory(frame.image, source)
        np.testing.assert_array_equal(frame.image, source[50:150, 60:260])
    del sources, source
    if mapped:
        gc.collect()
        assert not any(os.path.exists(path) for path in paths)


@pytest.mark.parametrize("mapped", [False, True])
def test_trimmed_context_releases_full_source_storage(mapped):
    shape = (200, 300, 3)
    source = storage.create_frame(shape, np.uint16) if mapped else np.empty(shape, np.uint16)
    source[...] = np.arange(shape[1], dtype=np.uint16)[None, :, None] + 12001
    expected = source[:192, :288].copy()
    path = source.filename if mapped else None
    reference = weakref.ref(source)
    context = build_render_context([source], expected.copy(), algorithm="dct")
    np.testing.assert_array_equal(context.frames[0].image, expected)
    del source
    gc.collect()
    assert reference() is None
    if mapped:
        assert not os.path.exists(path)
    np.testing.assert_array_equal(context.frames[0].image, expected)


def test_reopened_strided_roi_owns_an_admitted_crop_after_sources_release(tmp_path, monkeypatch):
    monkeypatch.setattr(storage, "_storage_directory", None)
    storage.configure_storage_directory(tmp_path)
    monkeypatch.setattr(resource_policy, "frame_ram_budget", lambda _snapshot: 0)
    source = storage.store_frame(np.arange(48 * 64 * 3, dtype=np.uint16).reshape(48, 64, 3), prefer_ram=False)
    path = source.filename
    reopened = storage.open_frame(storage.describe_frame(source[::-1]), owned=True)
    expected = np.array(reopened[8:24, 12:36])
    context = build_render_context([reopened], expected.copy(), algorithm="test",
                                   roi_rect=(12, 8, 24, 16), roi_mode="crop")
    description = storage.describe_frame(context.frames[0].image)
    assert description is not None and description["path"] != path
    del source, reopened
    gc.collect()
    assert not os.path.exists(path)
    np.testing.assert_array_equal(context.frames[0].image, expected)
    del context
    gc.collect()
    assert not os.path.exists(description["path"])


@pytest.mark.parametrize("dtype", [np.uint8, np.uint16])
@pytest.mark.parametrize("pattern", ["nonzero", "border", "interior", "black"])
def test_aligned_grayscale_processed_mask_matches_array(dtype, pattern):
    image = np.ones((5, 6), dtype=dtype)
    if pattern == "border":
        image[:, 0] = 0
    elif pattern == "interior":
        image[2, 3] = 0
    elif pattern == "black":
        image[:] = 0
    deferred = source_frames.ProcessedFrame(image, np.copy, image.shape, image.dtype)
    expected = build_render_context([image], image, aligned=True).frames[0].valid_mask()
    actual = build_render_context([deferred], image, aligned=True).frames[0].valid_mask()
    if expected is None:
        assert actual is None
    else:
        assert actual.dtype == bool
        np.testing.assert_array_equal(actual, expected)


def test_aligned_mask_cancellation_after_flood_fill(monkeypatch):
    image = np.ones((5, 6), np.uint8)
    image[:, 0] = 0
    cancelled = Event()
    flood_fill = cv2.floodFill

    def cancel_after_fill(*args, **kwargs):
        result = flood_fill(*args, **kwargs)
        cancelled.set()
        return result

    monkeypatch.setattr(cv2, "floodFill", cancel_after_fill)
    context = build_render_context([image], image, aligned=True)
    with pytest.raises(RegistrationCancelled):
        context.frames[0].valid_mask(should_cancel=cancelled.is_set)


def _run_context_worker(worker):
    ready, failed = [], []
    worker.ready.connect(ready.append, Qt.ConnectionType.DirectConnection)
    worker.failed.connect(failed.append, Qt.ConnectionType.DirectConnection)
    worker.run()
    return ready, failed


@pytest.mark.parametrize("mapped", [False, True])
def test_context_worker_owns_roi_crop(qapp, mapped):
    source = storage.create_frame((12, 16), np.uint16) if mapped else np.empty((12, 16), np.uint16)
    source[:] = np.arange(16, dtype=np.uint16)
    expected = source[2:8, 3:11].copy()
    worker = RenderContextWorker([source], expected, roi_rect=(3, 2, 8, 6), roi_mode="crop")
    ready, failed = _run_context_worker(worker)
    assert not failed and len(ready) == 1
    crop = ready[0].frames[0].image
    assert not np.shares_memory(crop, source)
    np.testing.assert_array_equal(crop, expected)


def test_context_worker_cancelled_before_build(qapp):
    image = np.ones((4, 4), np.uint8)
    worker = RenderContextWorker([image], image)
    worker.cancel()
    ready, failed = _run_context_worker(worker)
    assert not ready and failed == ["CANCELLED: render context cancelled"]


def _depth_context(index, *, roi_mode=None, reverse_order=False, valid_rect=None, valid_mask=None):
    names, indices, params = ("near.png", "中.png", "far.png"), (3, 8, 14), {"radius": 5, "smoothing": 1.25}
    h, w = index.shape
    roi = (2, 126, w, h) if roi_mode else None
    source = np.zeros((*((h + 129, w + 4) if roi else index.shape), 3), dtype=np.uint8)
    result = source if roi_mode == "paste" else np.zeros((*index.shape, 3), dtype=np.uint8)
    index.flags.writeable = False
    ctx = build_render_context(
        [source] * 3, result, filenames=names, source_indices=indices, algorithm="openfocus_b",
        roi_rect=roi, roi_mode=roi_mode, rendered_depth={
            "method": "openfocus_b", "frame_count": 3, "roi_rect": roi, "index": index,
            "valid_rect": valid_rect if valid_rect is not None else (0, 0, w, h),
            "valid_mask": valid_mask, "reverse_order": reverse_order, "parameters": params,
        })
    assert ctx.rendered_depth.index is index
    return ctx


@pytest.mark.parametrize(("roi_mode", "reverse_order"), [("crop", False), ("paste", True)])
def test_rendered_depth_products_preserve_output_grid_and_processing_order(tmp_path, monkeypatch, roi_mode, reverse_order):
    index = np.array([[0.75, 0.125, 0.4, 0.99, 0.5],
                      [0.875, -0.0, 0.123456789, np.inf, 1.0],
                      [0.33, 0.0, 0.7, np.nan, 0.9876543]], dtype=np.float32)
    original_bits = index.view(np.uint32).copy()
    mask = np.ones(index.shape, dtype=bool)
    mask[2, 2] = False
    rect = (1, 1, 4, 2)
    ctx = _depth_context(index, roi_mode=roi_mode, reverse_order=reverse_order, valid_rect=rect, valid_mask=mask)
    exif = Image.Exif()
    exif[271] = "Source Camera"
    monkeypatch.setattr(image_utils, "SOURCE_EXIF", exif.tobytes())
    x, y = (2, 126) if roi_mode == "paste" else (0, 0)
    if roi_mode == "paste":
        monkeypatch.setattr(storage, "create_transient_frame",
                            lambda shape, dtype: storage.create_frame(shape, dtype, directory=tmp_path))
    expected = np.full((ctx.height, ctx.width), np.nan, dtype=np.float32)
    expected[y + 1, x + 1:x + 5] = [-0.0, 0.123456789, np.nan, 1.0]
    expected[y + 2, x + 1:x + 5] = [0.0, np.nan, np.nan, 0.9876543]
    valid = np.isfinite(expected)

    numeric = tmp_path / "位置.tiff"
    assert export_rendered_depth(numeric, ctx, colorized=False)
    with Image.open(numeric) as loaded:
        assert loaded.format == "TIFF" and loaded.mode == "F" and loaded.n_frames == 1
        actual = np.asarray(loaded)
        assert actual.shape == expected.shape and actual.dtype == np.float32
        np.testing.assert_array_equal(np.isnan(actual), ~valid)
        np.testing.assert_array_equal(actual[valid].view(np.uint32), expected[valid].view(np.uint32))
        metadata = json.loads(loaded.tag_v2[270])
    step = -1 if reverse_order else 1
    assert metadata["description"] == "Normalized focus positions 0..1 (first to last in processing order)."
    assert metadata["method"] == "openfocus_b" and metadata["parameters"] == {"radius": 5, "smoothing": 1.25}
    assert metadata["source_indices"] == [3, 8, 14][::step] and metadata["frame_names"] == ["near.png", "中.png", "far.png"][::step]
    assert metadata["roi_mode"] == roi_mode and metadata["roi_rect"] == [2, 126, 5, 3]
    expected_mapping = {
        "frame_position": "value * (frame_count - 1), zero-based in processing order",
        "frame_count": 3, "invalid": "NaN",
        "output_size_wh": [ctx.width, ctx.height], "focus_map_size_wh": [5, 3],
        "focus_map_offset_xy": [x, y], "valid_rect_xywh": list(rect),
    }
    assert all(metadata["mapping"][key] == value for key, value in expected_mapping.items())
    assert metadata["mapping"]["reverse_order"] is reverse_order

    visual = tmp_path / "位置.png"
    assert export_rendered_depth(visual, ctx, colorized=True)
    colors = cv2.applyColorMap((np.where(valid, expected, 0) * 255).astype(np.uint8), cv2.COLORMAP_TURBO)[..., ::-1]
    colors[~valid] = 0
    with Image.open(visual) as loaded:
        assert loaded.format == "PNG" and loaded.mode == "RGB" and not loaded.getexif()
        np.testing.assert_array_equal(np.asarray(loaded), colors)
    np.testing.assert_array_equal(index.view(np.uint32), original_bits)
    assert not index.flags.writeable


@pytest.mark.parametrize("second_value", [0.123456789, -np.inf], ids=["finite", "nonfinite"])
def test_numeric_export_reuses_an_all_finite_map_and_nan_fills_nonfinite_values(tmp_path, monkeypatch, second_value):
    index = np.array([[0.0, second_value]], dtype=np.float32)
    context = _depth_context(index)
    if np.isfinite(second_value):
        monkeypatch.setattr(storage, "create_transient_frame",
                            lambda *_args: pytest.fail("Finite, full-grid numeric export allocated an output buffer"))
    path = tmp_path / "depth.tif"
    assert export_rendered_depth(path, context, colorized=False)
    with Image.open(path) as loaded:
        np.testing.assert_array_equal(np.asarray(loaded), np.where(np.isfinite(index), index, np.nan))


@pytest.mark.parametrize(("suffix", "colorized"), [(".tif", False), (".png", True)])
def test_cancelling_a_depth_write_preserves_the_existing_destination(tmp_path, suffix, colorized):
    context = _depth_context(np.array([[0.25, 0.75]], dtype=np.float32))
    path = tmp_path / ("depth" + suffix)
    path.write_bytes(b"existing output")

    def cancel_after_write_starts():
        return any(item != path for item in tmp_path.iterdir())

    with pytest.raises(DepthMapCancelled):
        export_rendered_depth(path, context, colorized=colorized, should_cancel=cancel_after_write_starts)
    assert path.read_bytes() == b"existing output"
    assert set(tmp_path.iterdir()) == {path}
