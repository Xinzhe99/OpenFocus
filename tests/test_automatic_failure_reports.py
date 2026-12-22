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
from ui.workers.render_process import RenderProcessWorker
from ui.workers import BatchImportWorker, BatchWorker, RenderWorker, StackLoadWorker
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


def _run_stack_load(loader, **kwargs):
    worker = StackLoadWorker(loader, **kwargs)
    finished = []
    worker.finished_load.connect(lambda *args: finished.append(args))
    worker.run()
    return finished


def _assert_report(harness, *, count=1, index=-1, kind=None, outcome=None,
                   failed_event=None, secret=None):
    entries = harness.pending()
    assert len(entries) == count
    entry = entries[index]
    bundle = harness.decode(entry)
    if kind is not None:
        assert bundle["error.json"]["kind"] == kind
    if outcome is not None:
        assert bundle["error.json"]["outcome"] == outcome
    params = bundle["events.json"][-1]["parameters"]
    if failed_event is not None:
        assert params["failed_event"] == failed_event
    if secret is not None:
        serialized = json.dumps(entry["metadata"]) + json.dumps(bundle)
        assert secret not in serialized
    return entry, bundle, params


def test_stack_loader_unsuccessful_outcome_submits_one_report_with_allowlisted_outcome(
        tmp_path, auto_report_harness):
    empty_folder = tmp_path / "private_empty_shoot"
    empty_folder.mkdir()

    finished = _run_stack_load(ImageStackLoader(), folder=str(empty_folder), thread_count=1)
    assert len(finished) == 1 and finished[0][0] is False

    entry, bundle, params = _assert_report(
        auto_report_harness, kind="StackLoadError", outcome="no_supported_files",
        failed_event="stack_load.failed", secret="private_empty_shoot",
    )
    assert bundle["error.json"]["stack_lines"] == []
    assert "no_supported_files" in entry["metadata"]["summary"]
    assert bundle["events.json"][-1]["event"] == "diagnostic_failure"
    assert params["load_outcome"] == "no_supported_files"
    assert params["source"] == "folder"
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
    finished = _run_stack_load(loader, filepaths=[str(good), str(broken)], thread_count=1)
    assert len(finished) == 1 and finished[0][0] is True
    assert loader.failed_count == 1

    _, _, failure_params = _assert_report(
        auto_report_harness, kind="StackLoadError", outcome="partial_decode",
        failed_event="stack_load.failed", secret="private_corrupt.png",
    )
    assert failure_params["load_outcome"] == "partial_decode"
    assert failure_params["failed_count"] == 1
    assert failure_params["source"] == "files"

    StackLoadWorker(loader, filepaths=[], thread_count=1).run()
    _, _, retry_params = _assert_report(auto_report_harness, count=2)
    assert retry_params["load_outcome"] == "no_file_paths"
    assert "failed_count" not in retry_params


def test_stack_loader_exception_submits_one_report_retaining_sanitized_exception(
        tmp_path, monkeypatch, auto_report_harness):
    loader = ImageStackLoader()

    def boom(*_args, **_kwargs):
        raise OSError("cannot read /private/client/stack_001.tif")

    monkeypatch.setattr(loader, "load_from_filepaths", boom)
    finished = _run_stack_load(loader, filepaths=[str(tmp_path / "a.tif")], thread_count=1)
    assert len(finished) == 1 and finished[0][0] is False
    _assert_report(
        auto_report_harness, kind="OSError", failed_event="stack_load.failed",
        secret="/private/client/stack_001.tif",
    )


def test_linear_raw_mismatch_failure_report_carries_sanitized_diagnostics(tmp_path, monkeypatch, auto_report_harness):
    from core import source_frames
    from utils.linear_dng import LinearDNGMetadata

    def inspect(path, scale, *, linear, header_only, should_cancel=None):
        model = 'Camera' if 'frame_a' in path else 'Different'
        return [SimpleNamespace(linear_metadata=LinearDNGMetadata(
            ((1.0, 0.0, 0.0), (0.0, 1.0, 0.0), (0.0, 0.0, 1.0)), (0.5, 1.0, 0.7), 'Maker', model))]
    monkeypatch.setattr(source_frames, 'scan_source', inspect)

    finished = _run_stack_load(ImageStackLoader(), filepaths=[
        str(tmp_path / 'private_frame_a.cr3'), str(tmp_path / 'private_frame_b.cr3')],
        thread_count=1, linear_raw=True)
    assert len(finished) == 1 and finished[0][0] is False

    _, bundle, params = _assert_report(
        auto_report_harness, kind='StackLoadError', outcome='linear_raw_mismatch',
        failed_event='stack_load.failed', secret='private_frame')
    assert params['mismatch_fields'] == 'camera_model'
    assert params['matched_frames'] == 1
    assert params['total_frames'] == 2
    assert params['file_index'] == 1
    assert params['file_ext'] == '.cr3'
    failed = [event for event in bundle['events.json'] if event['event'] == 'stack_load.failed']
    assert failed and failed[-1]['parameters']['mismatch_fields'] == 'camera_model'


def _run_process_failure(manager, monkeypatch, frames, *, algorithm, alignment, evidence, message):
    worker = RenderProcessWorker(frames, algorithm=algorithm, alignment=alignment, use_gpu=False)
    manager.worker = worker
    worker.error_signal.connect(manager.on_render_error)

    def fail_isolated():
        worker._child_error_evidence = evidence
        raise RuntimeError(message)

    monkeypatch.setattr(worker, "_run_process", fail_isolated)
    worker.run()


def test_render_process_worker_failure_shown_by_ui_submits_one_categorized_report(
        monkeypatch, auto_report_harness):
    manager, shown = _make_render_manager(monkeypatch)
    frames = [np.zeros((16, 16, 3), dtype=np.uint8) for _ in range(2)]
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
    _run_process_failure(
        manager, monkeypatch, frames, algorithm="dtcwt", alignment="none",
        evidence=evidence, message="private allocation path /Users/alice/secret.tif",
    )

    assert manager.last_state == "error"
    assert len(shown) == 1
    _, _, params = _assert_report(
        auto_report_harness, kind="MemoryError", secret="/Users/alice/secret.tif",
    )
    assert params["error_category"] == "memory"
    assert params["error_origin"] == "child_worker"
    assert params["render_stage"] == "fuse"
    assert params["method"] == "dtcwt"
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
    monkeypatch.setattr(
        worker, "_run_fusion",
        lambda *_a, **_kw: (_ for _ in ()).throw(RuntimeError("private backend failure /secret/frame.png")),
    )
    worker.run()

    assert manager.last_state == "error"
    assert len(shown) == 1
    _assert_report(
        auto_report_harness, kind="RuntimeError", failed_event="render.failed",
        secret="/secret/frame.png",
    )


def test_separate_retry_attempts_each_produce_one_report(tmp_path, auto_report_harness):
    empty_folder = tmp_path / "retry_empty_folder"
    empty_folder.mkdir()

    for _ in range(2):
        StackLoadWorker(ImageStackLoader(), folder=str(empty_folder), thread_count=1).run()

    entries = auto_report_harness.pending()
    assert len(entries) == 2
    for entry in entries:
        bundle = auto_report_harness.decode(entry)
        assert bundle["error.json"]["kind"] == "StackLoadError"
        assert bundle["error.json"]["outcome"] == "no_supported_files"


def test_separate_render_retry_attempts_each_produce_one_report(monkeypatch, auto_report_harness):
    manager, shown = _make_render_manager(monkeypatch)
    frames = [np.zeros((16, 16, 3), dtype=np.uint8) for _ in range(2)]

    for stage in ("align", "fuse"):
        _run_process_failure(
            manager, monkeypatch, frames, algorithm="openfocus_b", alignment="ecc",
            evidence={
                "error_category": "runtime",
                "error_origin": "child_exit",
                "render_stage": stage,
                "exit_code": -11,
            },
            message="worker crashed",
        )

    assert len(shown) == 2
    entries = auto_report_harness.pending()
    assert len(entries) == 2
    params = [auto_report_harness.decode(entry)["events.json"][-1]["parameters"] for entry in entries]
    assert [p["render_stage"] for p in params] == ["align", "fuse"]
    assert [p["error_category"] for p in params] == ["runtime", "runtime"]


def test_video_import_failure_outcome_submits_one_report_with_allowlisted_outcome(
        tmp_path, monkeypatch, auto_report_harness):
    import core.video_import as video_import

    monkeypatch.setattr(
        video_import, "load_video",
        lambda *_args, **_kwargs: (False, "Failed to open video file", []),
    )
    finished = _run_stack_load(ImageStackLoader(), video=str(tmp_path / "private_clip.mp4"))
    assert len(finished) == 1 and finished[0][0] is False
    _, _, params = _assert_report(
        auto_report_harness, kind="StackLoadError", outcome="video_open_failed",
        failed_event="stack_load.failed", secret="private_clip.mp4",
    )
    assert params["load_outcome"] == "video_open_failed"
    assert params["source"] == "video"


def test_stack_loader_nested_operation_exception_submits_one_report(
        tmp_path, monkeypatch, auto_report_harness):
    import core.image_loader as image_loader

    source = tmp_path / "private_frame.png"
    assert imwrite_auto(str(source), np.full((16, 16, 3), 50, np.uint8), exif=b"")

    def fail_scan(*_args, **_kwargs):
        raise image_loader.SourceExifTooLarge(str(source), 999999, 1024)

    monkeypatch.setattr("core.source_frames.scan_source", fail_scan)
    finished = _run_stack_load(ImageStackLoader(), filepaths=[str(source)], thread_count=1)
    assert len(finished) == 1 and finished[0][0] is False
    _assert_report(auto_report_harness, secret="private_frame.png")


def test_batch_import_empty_folder_selection_suppresses_automatic_report(tmp_path, auto_report_harness):
    empty_folder = tmp_path / "private_batch_empty"
    empty_folder.mkdir()
    worker = BatchImportWorker("stack", folder_path=str(empty_folder), thread_count=1)
    loaded = []
    worker.stack_loaded.connect(lambda folder, entries, message: loaded.append((folder, entries, message)))
    worker.run()

    assert loaded == [(str(empty_folder), [], "No supported image files found in the folder")]
    assert auto_report_harness.pending() == []


def test_missing_batch_thumbnail_folder_reports_once_with_original_exception(tmp_path, auto_report_harness):
    folder = tmp_path / "private_vanished_folder"
    worker = BatchImportWorker("thumbnails", folder_paths=[str(folder)], thread_count=1)
    results = []
    worker.folders_loaded.connect(results.extend)
    worker.run()

    assert results == [(str(folder), None)]
    _, _, params = _assert_report(
        auto_report_harness, kind="FileNotFoundError", failed_event="batch_import.failed",
        secret=folder.name,
    )
    assert params["load_outcome"] == "preview_failed"
    assert params["source"] == "folder"
    assert params["failed_count"] == 1


@pytest.mark.parametrize("has_readable_image", [False, True])
def test_unreadable_batch_thumbnail_reports_only_when_folder_fails(
        tmp_path, auto_report_harness, has_readable_image):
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
    if has_readable_image:
        assert auto_report_harness.pending() == []
    else:
        _, bundle, params = _assert_report(auto_report_harness)
        assert params["load_outcome"] == "preview_failed"
        assert params["file_count"] == 1
        assert "message" not in bundle["error.json"]


def test_empty_folder_thumbnail_import_suppresses_automatic_report(tmp_path, auto_report_harness):
    folder = tmp_path / "private_batch_empty_thumbs"
    folder.mkdir()
    worker = BatchImportWorker("thumbnails", folder_paths=[str(folder)], thread_count=1)
    results = []
    worker.folders_loaded.connect(results.extend)
    worker.run()

    assert results == [(str(folder), None)]
    assert auto_report_harness.pending() == []


def test_empty_folder_batch_selection_fails_the_task_without_automatic_reports(tmp_path, auto_report_harness):
    folder = tmp_path / "private_batch_empty_run"
    folder.mkdir()
    worker = BatchWorker([str(folder)], "custom", str(tmp_path / "out"),
                         {"format": "png", "fusion_method": "none", "reg_methods": []},
                         use_gpu=False, thread_count=1)
    results = []
    worker.finished.connect(results.append)
    worker.run()

    task, = results[0]["tasks"]
    assert task["status"] == "failed"
    assert task["error"] == "No supported image files found in the folder"
    assert results[0]["failed"] == [f"{folder.name}: {task['error']}"]
    failed = [record for record in auto_report_harness.records
              if getattr(record, "event", None) == "batch_folder.failed"]
    assert len(failed) == 1
    assert failed[0].exc_info[0] is ValueError
    assert failed[0].report_event_details["load_outcome"] == "no_supported_files"
    assert auto_report_harness.pending() == []


def test_batch_folder_load_failure_report_retains_message_and_outcome(tmp_path, auto_report_harness):
    folder = tmp_path / "private_batch_broken"
    folder.mkdir()
    (folder / "01_corrupt.png").write_bytes(b"not a valid image")
    worker = BatchWorker([str(folder)], "custom", str(tmp_path / "out"),
                         {"format": "png", "fusion_method": "none", "reg_methods": []},
                         use_gpu=False, thread_count=1)
    results = []
    worker.finished.connect(results.append)
    worker.run()

    assert [task["status"] for task in results[0]["tasks"]] == ["failed"]
    _, bundle, params = _assert_report(
        auto_report_harness, kind="ValueError", failed_event="batch_folder.failed",
        secret=folder.name)
    assert params["load_outcome"] == "no_images_loaded"
    assert params["failed_count"] == 1
    assert "message" not in bundle["error.json"]
