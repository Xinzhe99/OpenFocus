"""Regression coverage for single automatic failure reporting (Issue #517)."""
import base64
import io
import json
import logging
from types import SimpleNamespace
import zipfile

import numpy as np
import pytest

pytest.importorskip("PyQt6")

from PyQt6.QtCore import QSettings

from controllers.render_manager import RenderManager
from core.image_loader import ImageStackLoader
from core.render_process import RenderProcessWorker
from core.workers import RenderWorker, StackLoadWorker
from ui import report_retry
from utils import logging_setup
from utils.image_utils import imwrite_auto
from utils.report_client import ReportClient
from utils.settings_store import REPORTS_AUTO_SEND_KEY, REPORTS_CHOICE_KEY


@pytest.fixture
def auto_report_harness(qapp, tmp_path, monkeypatch):
    """Install the real automatic failure handler backed by an isolated report queue."""
    logging_setup.shutdown_logging()
    monkeypatch.setenv("OPENFOCUS_LOG_DIR", str(tmp_path / "logs"))
    monkeypatch.delenv("OPENFOCUS_LOG_LEVEL", raising=False)
    logging_setup.setup_logging()

    settings = QSettings(str(tmp_path / "settings.ini"), QSettings.Format.IniFormat)
    settings.setValue(REPORTS_AUTO_SEND_KEY, True)
    settings.setValue(REPORTS_CHOICE_KEY, "explicit")
    settings.sync()

    monkeypatch.setattr(report_retry, "user_data_dir", lambda: tmp_path)
    monkeypatch.setattr(report_retry.diagnostics, "system_facts", lambda: {})
    trigger = SimpleNamespace(window=lambda: None, queued=SimpleNamespace(emit=lambda: None))
    handler = report_retry._FailureReports(trigger, settings)

    records = []

    class RecordCapture(logging.Handler):
        def emit(self, record):
            records.append(record)

    capture = RecordCapture()
    logger = logging_setup.get_logger()
    logger.addHandler(handler)
    logger.addHandler(capture)
    queue_path = tmp_path / "reports" / "reports.json"

    def pending_entries():
        if not queue_path.exists():
            return []
        return json.loads(queue_path.read_text(encoding="utf-8"))["pending"]

    def decode_bundle(entry):
        raw = base64.b64decode(entry["bundle"])
        with zipfile.ZipFile(io.BytesIO(raw)) as archive:
            return {name: json.loads(archive.read(name)) for name in archive.namelist()}

    try:
        yield SimpleNamespace(
            client=ReportClient(tmp_path / "reports"),
            pending=pending_entries,
            decode=decode_bundle,
            records=records,
        )
    finally:
        logger.removeHandler(capture)
        logger.removeHandler(handler)
        capture.close()
        handler.close()
        logging_setup.shutdown_logging()


def _make_render_manager(monkeypatch):
    window = SimpleNamespace(statusBar=lambda: SimpleNamespace(showMessage=lambda *args: None))
    manager = RenderManager(window)
    shown = []
    monkeypatch.setattr(
        "controllers.render_manager.show_message_box",
        lambda _window, title, message, details, icon: shown.append((title, message, details)),
    )
    manager._restore_ui_controls = lambda: None
    manager._dispose_worker = lambda: None
    manager._hide_progress_bar = lambda: None
    manager._render_context = {"filenames": ["frame_a.tif"], "included": [0]}
    return manager, shown


def test_stack_loader_unsuccessful_outcome_submits_one_report_with_allowlisted_outcome(
        tmp_path, auto_report_harness):
    empty_folder = tmp_path / "private_empty_shoot"
    empty_folder.mkdir()

    loader = ImageStackLoader()
    worker = StackLoadWorker(loader, folder=str(empty_folder), thread_count=1)
    finished = []
    worker.finished_load.connect(lambda *args: finished.append(args))
    worker.run()

    assert len(finished) == 1 and finished[0][0] is False
    entries = auto_report_harness.pending()
    assert len(entries) == 1

    entry = entries[0]
    bundle = auto_report_harness.decode(entry)
    assert bundle["error.json"]["kind"] == "StackLoadError"
    assert bundle["error.json"]["outcome"] == "no_supported_files"
    assert bundle["error.json"]["stack_lines"] == []
    assert "no_supported_files" in entry["metadata"]["summary"]

    failure_event = bundle["events.json"][-1]
    assert failure_event["event"] == "diagnostic_failure"
    assert failure_event["parameters"]["failed_event"] == "stack_load.failed"
    assert failure_event["parameters"]["load_outcome"] == "no_supported_files"
    assert failure_event["parameters"]["source"] == "folder"

    serialized = json.dumps(entry["metadata"]) + json.dumps(bundle)
    assert "private_empty_shoot" not in serialized

    # Local diagnostics retain the human-readable failure message at WARNING level.
    assert any(
        record.levelno == logging.WARNING and "stack load failed" in record.getMessage()
        for record in auto_report_harness.records
    )


def test_stack_loader_partial_decode_submits_one_report_with_partial_outcome(
        tmp_path, auto_report_harness):
    good = tmp_path / "good.png"
    broken = tmp_path / "private_corrupt.png"
    assert imwrite_auto(str(good), np.full((24, 32, 3), 80, np.uint8), exif=b"")
    broken.write_bytes(b"not a valid image")

    loader = ImageStackLoader()
    worker = StackLoadWorker(loader, filepaths=[str(good), str(broken)], thread_count=1)
    finished = []
    worker.finished_load.connect(lambda *args: finished.append(args))
    worker.run()

    assert len(finished) == 1 and finished[0][0] is True
    assert loader.failed_count == 1
    entries = auto_report_harness.pending()
    assert len(entries) == 1

    bundle = auto_report_harness.decode(entries[0])
    assert bundle["error.json"]["kind"] == "StackLoadError"
    assert bundle["error.json"]["outcome"] == "partial_decode"
    failure_params = bundle["events.json"][-1]["parameters"]
    assert failure_params["failed_event"] == "stack_load.failed"
    assert failure_params["load_outcome"] == "partial_decode"
    assert failure_params["failed_count"] == 1
    assert failure_params["source"] == "files"
    assert "private_corrupt.png" not in json.dumps(bundle) + json.dumps(entries[0]["metadata"])

    StackLoadWorker(loader, filepaths=[], thread_count=1).run()
    entries = auto_report_harness.pending()
    assert len(entries) == 2
    retry_params = auto_report_harness.decode(entries[-1])["events.json"][-1]["parameters"]
    assert retry_params["load_outcome"] == "no_file_paths"
    assert "failed_count" not in retry_params


def test_stack_loader_exception_submits_one_report_retaining_sanitized_exception(
        tmp_path, monkeypatch, auto_report_harness):
    loader = ImageStackLoader()

    def boom(*_args, **_kwargs):
        raise OSError("cannot read /private/client/stack_001.tif")

    monkeypatch.setattr(loader, "load_from_filepaths", boom)
    worker = StackLoadWorker(loader, filepaths=[str(tmp_path / "a.tif")], thread_count=1)
    finished = []
    worker.finished_load.connect(lambda *args: finished.append(args))
    worker.run()

    assert len(finished) == 1 and finished[0][0] is False
    entries = auto_report_harness.pending()
    assert len(entries) == 1

    bundle = auto_report_harness.decode(entries[0])
    assert bundle["error.json"]["kind"] == "OSError"
    assert bundle["events.json"][-1]["parameters"]["failed_event"] == "stack_load.failed"
    serialized = json.dumps(entries[0]["metadata"]) + json.dumps(bundle)
    assert "/private/client/stack_001.tif" not in serialized


def test_render_process_worker_failure_shown_by_ui_submits_one_categorized_report(
        monkeypatch, auto_report_harness):
    manager, shown = _make_render_manager(monkeypatch)
    frames = [np.zeros((16, 16, 3), dtype=np.uint8) for _ in range(2)]
    worker = RenderProcessWorker(frames, algorithm="dtcwt", alignment="none", use_gpu=False)
    manager.worker = worker
    worker.error_signal.connect(manager.on_render_error)

    evidence = {
        "error_category": "memory",
        "error_origin": "child_worker",
        "render_stage": "fuse",
        "error": {
            "kind": "MemoryError",
            "stack_lines": [101],
            "stack": [{"file": "multi_focus_fusion.py", "line": 101, "function": "fuse"}],
        },
    }

    def fail_isolated():
        worker._child_error_evidence = evidence
        raise RuntimeError("private allocation path /Users/alice/secret.tif")

    monkeypatch.setattr(worker, "_run_process", fail_isolated)
    worker.run()

    assert manager.last_state == "error"
    assert len(shown) == 1
    entries = auto_report_harness.pending()
    assert len(entries) == 1

    bundle = auto_report_harness.decode(entries[0])
    assert bundle["error.json"]["kind"] == "MemoryError"
    params = bundle["events.json"][-1]["parameters"]
    assert params["error_category"] == "memory"
    assert params["error_origin"] == "child_worker"
    assert params["render_stage"] == "fuse"
    assert params["method"] == "dtcwt"
    serialized = json.dumps(entries[0]["metadata"]) + json.dumps(bundle)
    assert "/Users/alice/secret.tif" not in serialized
    assert any(
        record.levelno == logging.WARNING and "render failed:" in record.getMessage()
        for record in auto_report_harness.records
    )


def test_in_process_render_worker_failure_shown_by_ui_submits_one_report_with_exception(
        monkeypatch, auto_report_harness):
    manager, shown = _make_render_manager(monkeypatch)
    frames = [np.full((8, 12, 3), val, np.uint8) for val in (40, 120)]
    worker = RenderWorker(
        frames, algorithm="openfocus_a", alignment="none",
        fusion_parameters={"radius": 2}, use_gpu=False, tile_enabled=False, thread_count=1,
    )
    manager.worker = worker
    worker.error_signal.connect(manager.on_render_error)

    def fail_fusion(*_args, **_kwargs):
        raise RuntimeError("private backend failure /secret/frame.png")

    monkeypatch.setattr(worker, "_run_fusion", fail_fusion)
    worker.run()

    assert manager.last_state == "error"
    assert len(shown) == 1
    entries = auto_report_harness.pending()
    assert len(entries) == 1

    bundle = auto_report_harness.decode(entries[0])
    assert bundle["error.json"]["kind"] == "RuntimeError"
    assert bundle["events.json"][-1]["parameters"]["failed_event"] == "render.failed"
    serialized = json.dumps(entries[0]["metadata"]) + json.dumps(bundle)
    assert "/secret/frame.png" not in serialized


def test_separate_retry_attempts_each_produce_one_report(
        tmp_path, monkeypatch, auto_report_harness):
    empty_folder = tmp_path / "retry_empty_folder"
    empty_folder.mkdir()

    for _ in range(2):
        loader = ImageStackLoader()
        worker = StackLoadWorker(loader, folder=str(empty_folder), thread_count=1)
        worker.run()

    entries = auto_report_harness.pending()
    assert len(entries) == 2
    for entry in entries:
        bundle = auto_report_harness.decode(entry)
        assert bundle["error.json"]["kind"] == "StackLoadError"
        assert bundle["error.json"]["outcome"] == "no_supported_files"


def test_separate_render_retry_attempts_each_produce_one_report(
        monkeypatch, auto_report_harness):
    manager, shown = _make_render_manager(monkeypatch)
    frames = [np.zeros((16, 16, 3), dtype=np.uint8) for _ in range(2)]

    for stage in ("align", "fuse"):
        worker = RenderProcessWorker(frames, algorithm="openfocus_b", alignment="ecc", use_gpu=False)
        manager.worker = worker
        worker.error_signal.connect(manager.on_render_error)
        evidence = {
            "error_category": "runtime",
            "error_origin": "child_exit",
            "render_stage": stage,
            "exit_code": -11,
        }

        def fail_isolated(ev=evidence, w=worker):
            w._child_error_evidence = ev
            raise RuntimeError("worker crashed")

        monkeypatch.setattr(worker, "_run_process", fail_isolated)
        worker.run()

    assert len(shown) == 2
    entries = auto_report_harness.pending()
    assert len(entries) == 2
    stages = [auto_report_harness.decode(entry)["events.json"][-1]["parameters"]["render_stage"]
              for entry in entries]
    categories = [auto_report_harness.decode(entry)["events.json"][-1]["parameters"]["error_category"]
                  for entry in entries]
    assert stages == ["align", "fuse"]
    assert categories == ["runtime", "runtime"]


def test_video_import_failure_outcome_submits_one_report_with_allowlisted_outcome(
        tmp_path, monkeypatch, auto_report_harness):
    import core.video_import as video_import

    monkeypatch.setattr(
        video_import, "load_video",
        lambda *_args, **_kwargs: (False, "Failed to open video file", []),
    )
    loader = ImageStackLoader()
    worker = StackLoadWorker(loader, video=str(tmp_path / "private_clip.mp4"))
    finished = []
    worker.finished_load.connect(lambda *args: finished.append(args))
    worker.run()

    assert len(finished) == 1 and finished[0][0] is False
    entries = auto_report_harness.pending()
    assert len(entries) == 1

    bundle = auto_report_harness.decode(entries[0])
    assert bundle["error.json"]["kind"] == "StackLoadError"
    assert bundle["error.json"]["outcome"] == "video_open_failed"
    params = bundle["events.json"][-1]["parameters"]
    assert params["failed_event"] == "stack_load.failed"
    assert params["load_outcome"] == "video_open_failed"
    assert params["source"] == "video"
    assert "private_clip.mp4" not in json.dumps(bundle) + json.dumps(entries[0]["metadata"])


def test_stack_loader_nested_operation_exception_submits_one_report(
        tmp_path, monkeypatch, auto_report_harness):
    import core.image_loader as image_loader

    source = tmp_path / "private_frame.png"
    assert imwrite_auto(str(source), np.full((16, 16, 3), 50, np.uint8), exif=b"")

    def fail_scan(*_args, **_kwargs):
        raise image_loader.SourceExifTooLarge(str(source), 999999, 1024)

    monkeypatch.setattr("core.source_frames.scan_source", fail_scan)
    loader = ImageStackLoader()
    worker = StackLoadWorker(loader, filepaths=[str(source)], thread_count=1)
    finished = []
    worker.finished_load.connect(lambda *args: finished.append(args))
    worker.run()

    assert len(finished) == 1 and finished[0][0] is False
    entries = auto_report_harness.pending()
    assert len(entries) == 1
    assert "private_frame.png" not in json.dumps(entries[0]["metadata"]) + json.dumps(
        auto_report_harness.decode(entries[0])
    )


def test_batch_import_unsuccessful_outcome_submits_one_report(tmp_path, auto_report_harness):
    from core.workers import BatchImportWorker

    empty_folder = tmp_path / "private_batch_empty"
    empty_folder.mkdir()
    worker = BatchImportWorker("stack", folder_path=str(empty_folder), thread_count=1)
    worker.run()

    entries = auto_report_harness.pending()
    assert len(entries) == 1
    bundle = auto_report_harness.decode(entries[0])
    assert bundle["error.json"]["kind"] == "StackLoadError"
    assert bundle["error.json"]["outcome"] == "no_supported_files"
    params = bundle["events.json"][-1]["parameters"]
    assert params["failed_event"] == "batch_import.failed"
    assert params["load_outcome"] == "no_supported_files"
    assert "private_batch_empty" not in json.dumps(bundle) + json.dumps(entries[0]["metadata"])


def test_missing_batch_thumbnail_folder_reports_once_with_original_exception(tmp_path, auto_report_harness):
    from core.workers import BatchImportWorker

    folder = tmp_path / "private_vanished_folder"
    worker = BatchImportWorker("thumbnails", folder_paths=[str(folder)], thread_count=1)
    results = []
    worker.folders_loaded.connect(results.extend)
    worker.run()

    assert results == [(str(folder), None)]
    entries = auto_report_harness.pending()
    assert len(entries) == 1
    bundle = auto_report_harness.decode(entries[0])
    assert bundle["error.json"]["kind"] == "FileNotFoundError"
    params = bundle["events.json"][-1]["parameters"]
    assert params["failed_event"] == "batch_import.failed"
    assert params["load_outcome"] == "preview_failed"
    assert params["source"] == "folder"
    assert params["failed_count"] == 1
    assert folder.name not in json.dumps(bundle) + json.dumps(entries[0]["metadata"])


@pytest.mark.parametrize("has_readable_image", [False, True])
def test_unreadable_batch_thumbnail_reports_only_when_folder_fails(tmp_path, auto_report_harness, has_readable_image):
    from core.workers import BatchImportWorker

    folder = tmp_path / "batch_frames"
    folder.mkdir()
    (folder / "01_broken.png").write_bytes(b"not a valid image")
    if has_readable_image:
        assert imwrite_auto(str(folder / "02_readable.png"), np.full((24, 32, 3), 80, np.uint8), exif=b"")
    worker = BatchImportWorker("thumbnails", folder_paths=[str(folder)], thread_count=1)
    results = []
    worker.folders_loaded.connect(results.extend)
    worker.run()

    assert len(results) == 1
    assert (results[0][1] is not None) == has_readable_image
    entries = auto_report_harness.pending()
    if has_readable_image:
        assert entries == []
    else:
        assert len(entries) == 1
        params = auto_report_harness.decode(entries[0])["events.json"][-1]["parameters"]
        assert params["load_outcome"] == "preview_failed"
