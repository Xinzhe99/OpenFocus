"""Tests for Background Render Queue, render-after-load orchestration, setting locks, and preview export."""
from __future__ import annotations

import os
from functools import partial
from types import SimpleNamespace

import numpy as np
import pytest

pytest.importorskip("PyQt6")

from PyQt6.QtCore import QObject, QPoint, QRectF, QTimer, pyqtSignal
from PyQt6.QtWidgets import QApplication, QLabel, QListWidget, QMessageBox, QPushButton

from core.render_queue import RenderQueueItem, STATUS_CANCELLED, STATUS_COMPLETED, STATUS_FAILED, STATUS_QUEUED, STATUS_RUNNING, format_queue_job_label
from ui.render_queue_manager import RenderQueueManager
from dialogs.render_queue import RenderQueueDialog
from locales import trans
from tests._support import DummyStatusBar, wait_until as poll_until


class _FakeAsyncRunner:
    """Controllable async runner to test non-blocking FIFO execution deterministically."""

    def __init__(self, queue: RenderQueueManager):
        self.queue, self.started, self.cancelled, self.active = queue, [], [], None

    def start(self, item: RenderQueueItem) -> str:
        self.started.append(item)
        self.active = item
        return "started"

    def cancel(self, item: RenderQueueItem) -> None:
        self.cancelled.append(item.job_id)
        if self.active is item:
            self.active = None
            self.queue.notify_job_cancelled(item.job_id)

    def finish_active(self, *, result_name: str = "out.png", output_id: str = ""):
        assert self.active is not None
        job, self.active = self.active, None
        self.queue.notify_job_completed(job.job_id, result_name=result_name, result_output_id=output_id or f"id-{job.job_id}")

    def fail_active(self, error: str):
        assert self.active is not None
        job, self.active = self.active, None
        self.queue.notify_job_failed(job.job_id, error)


class _DummyWidget:
    def __init__(self):
        self.enabled, self.text, self.tooltip = True, "", ""

    def setEnabled(self, enabled):
        self.enabled = bool(enabled)

    def setText(self, text):
        self.text = text

    def setToolTip(self, text):
        self.tooltip = text


def _setup_after_load(frames=0):
    from controllers.render_manager import RenderManager
    from controllers.source_manager import SourceManager

    raw = [object() for _ in range(frames)]
    bar = DummyStatusBar()
    win = SimpleNamespace(
        experimental_features=True, _bar=bar, frames=frames, raw_images=raw,
        source_revision=0, excluded_frames=set(), btn_render=_DummyWidget(),
    )

    def effective_stack():
        included = [index for index in range(len(win.raw_images)) if index not in win.excluded_frames]
        return [win.raw_images[index] for index in included], [], included

    win.statusBar = lambda: win._bar
    win.effective_stack = effective_stack
    render, source = RenderManager(win), SourceManager(win)
    source._load_worker = SimpleNamespace(is_cancelled=False, _load_applied=False, deleteLater=lambda: None)
    win.source_manager, win.render_manager = source, render
    return win, render, source


def _apply_and_finish_load(source):
    worker = source._load_worker
    worker._load_applied = True
    worker._load_stack = source.window.raw_images
    worker._load_revision = source.window.source_revision
    source._load_worker = None
    source._start_queued_render(worker)


@pytest.fixture
def async_queue(qapp):
    queue = RenderQueueManager()
    runner = _FakeAsyncRunner(queue)
    queue.set_handlers(runner=runner.start, cancel_runner=runner.cancel)
    return queue, runner


def test_fifo_execution_with_distinct_methods_params_and_subsets(async_queue):
    queue, runner = async_queue
    events: list[tuple] = []
    queue.job_started.connect(lambda jid: events.append(("started", jid)))
    queue.job_completed.connect(lambda jid, it: events.append(("completed", jid, it.result_name)))
    queue.all_jobs_finished.connect(lambda: events.append(("all_done",)))

    params_b = {"radius": 8, "smoothing": 4}
    opts = {"exposure_match": True, "base_correct": False, "reverse_order": False,
            "sharpen_output": False, "sharpen_strength": 50, "preview": False}
    id1 = queue.enqueue(RenderQueueItem(method="openfocus_a", align_method="ecc", method_params={}, align_params={},
                                        frame_indices=(0, 1, 2, 3), options=opts))
    assert queue.is_running() and queue.active_job().job_id == id1 and queue.pending_count() == 0
    id2 = queue.enqueue(RenderQueueItem(method="openfocus_b", align_method="ecc", method_params=params_b, align_params={},
                                        frame_indices=(0, 2, 3), options=opts))
    params_b["radius"], opts["reverse_order"] = 99, True
    id3 = queue.enqueue(RenderQueueItem(method="openfocus_c", align_method="none", method_params={"smoothing": 2},
                                        align_params={}, frame_indices=(1, 2), options={"exposure_match": False, "reverse_order": True}))
    assert queue.pending_count() == 2 and queue.active_and_pending_count() == 3
    assert queue.get_job(id2).method_params["radius"] == 8 and queue.get_job(id2).options["reverse_order"] is False
    assert queue.get_job(id2).frame_indices == (0, 2, 3) and queue.get_job(id3).frame_indices == (1, 2)

    progress_seen = []
    queue.job_progress.connect(lambda jid, pct, txt: progress_seen.append((jid, pct, txt)))
    queue.notify_job_progress(id1, 45, "Fusing 45%")
    assert progress_seen == [(id1, 45, "Fusing 45%")] and queue.get_job(id1).progress == 45

    runner.finish_active(result_name="OpenFocus_A_001.png")
    assert queue.get_job(id1).status == STATUS_COMPLETED and queue.get_job(id1).result_name == "OpenFocus_A_001.png"
    assert queue.active_job().job_id == id2 and queue.pending_count() == 1
    runner.finish_active(result_name="OpenFocus_B_002.png")
    assert queue.active_job().job_id == id3 and queue.pending_count() == 0
    runner.finish_active(result_name="OpenFocus_C_003.png")
    assert not queue.is_running() and queue.pending_count() == 0
    assert [it.job_id for it in runner.started] == [id1, id2, id3] and events[-1] == ("all_done",)


def test_reorder_queued_jobs_changes_execution_order(async_queue):
    queue, runner = async_queue
    first, second, third, fourth = (queue.enqueue(RenderQueueItem(method=method, align_method="none"))
                                   for method in ("openfocus_a", "openfocus_b", "openfocus_c", "guided_filter"))
    assert not queue.move_job(first, 1)
    assert queue.move_job(fourth, -1)
    assert queue.move_job(fourth, -1)
    assert not queue.move_job(fourth, -1)
    assert [item.job_id for item in queue.items()] == [first, fourth, second, third]
    assert queue.move_job(second, 1)
    expected_order = [first, fourth, third, second]
    assert [item.job_id for item in queue.items()] == expected_order
    for _ in expected_order:
        runner.finish_active()
    assert [item.job_id for item in runner.started] == expected_order


def test_cancel_queued_vs_cancel_running_job(async_queue):
    queue, runner = async_queue
    cancelled = []
    queue.job_cancelled.connect(cancelled.append)
    first, second, third = (queue.enqueue(RenderQueueItem(method=method, align_method="none"))
                            for method in ("openfocus_a", "openfocus_b", "openfocus_c"))
    assert queue.cancel_job(second)
    assert queue.get_job(second).status == STATUS_CANCELLED and cancelled == [second]
    assert queue.active_job().job_id == first and queue.pending_count() == 1
    assert queue.cancel_job(first)
    assert runner.cancelled == [first] and queue.get_job(first).status == STATUS_CANCELLED
    assert queue.active_job().job_id == third
    runner.finish_active()
    assert queue.get_job(third).status == STATUS_COMPLETED
    assert [item.job_id for item in runner.started] == [first, third]


def test_failure_isolation_continues_to_subsequent_jobs(async_queue):
    queue, runner = async_queue
    failures, all_done = [], []
    queue.job_failed.connect(lambda job_id, error: failures.append((job_id, error)))
    queue.all_jobs_finished.connect(lambda: all_done.append(True))
    _, failed, last = (queue.enqueue(RenderQueueItem(method=method, align_method="none"))
                       for method in ("openfocus_a", "openfocus_b", "openfocus_c"))
    runner.finish_active()
    runner.fail_active("Simulated fusion error")
    assert queue.get_job(failed).status == STATUS_FAILED
    assert queue.get_job(failed).error_message == "Simulated fusion error"
    assert failures == [(failed, "Simulated fusion error")]
    assert queue.active_job().job_id == last
    runner.finish_active()
    assert queue.get_job(last).status == STATUS_COMPLETED
    assert not queue.is_running() and all_done == [True]


def test_pause_resume_remove_and_clear_finished(async_queue):
    queue, runner = async_queue
    queue.enqueue(RenderQueueItem(method="openfocus_a", align_method="none"))
    pending = queue.enqueue(RenderQueueItem(method="openfocus_b", align_method="none"))
    queue.pause()
    assert queue.is_paused()
    runner.finish_active()
    assert not queue.is_running() and queue.get_job(pending).status == STATUS_QUEUED
    assert queue.clear_finished() == 1
    assert [item.job_id for item in queue.items()] == [pending]
    queue.resume()
    assert not queue.is_paused() and queue.active_job().job_id == pending
    assert not queue.remove_job(pending)
    runner.finish_active()
    assert queue.remove_job(pending) and queue.items() == []


def test_loading_start_returns_to_pending_and_can_be_cancelled(qapp):
    queue = RenderQueueManager(runner=lambda _item: "loading")
    job_id = queue.enqueue(RenderQueueItem())
    job = queue.get_job(job_id)
    assert queue.active_job() is None and job.status == STATUS_QUEUED and job.started_at is None
    assert queue.cancel_job(job_id)
    queue.notify_job_completed(job_id, result_output_id="late")
    assert job.status == STATUS_CANCELLED


def test_label_formatting_includes_params_and_frames():
    label = format_queue_job_label("openfocus_b", {"radius": 8, "smoothing": 4}, align_method="ecc", frame_count=92)
    assert "r=8" in label and "s=4" in label and "92" in label


def test_label_names_detail_at_edges_only_when_it_is_off():
    assert "edges" not in format_queue_job_label("openfocus_b", {"radius": 8, "edge_detail": True})
    assert "edges=False" in format_queue_job_label("openfocus_b", {"radius": 8, "edge_detail": False})


@pytest.mark.parametrize("transition", ["compare_cancel", "compare_stale", "preflight_cancel", "preflight_stale", "pending_start_cancel"])
def test_abort_retries_pending_queue(qapp, monkeypatch, transition):
    from controllers.render_manager import RenderManager

    window = SimpleNamespace(statusBar=lambda: DummyStatusBar())
    render = RenderManager(window)
    starts = []
    window.render_queue = queue = RenderQueueManager(
        runner=lambda item: starts.append(item.job_id) or "started", is_pipeline_busy=render.is_pipeline_busy)
    for attr in ("_restore_ui_controls", "_hide_progress_bar", "refresh_action_labels"):
        monkeypatch.setattr(render, attr, lambda *_a, **_kw: None)
    if transition.startswith("compare"):
        render._compare_mode, render._compare_queue = True, ["openfocus_b"]
        monkeypatch.setattr(render, "_stack_changed_since", lambda _ctx: True)
    elif transition.startswith("preflight"):
        request = {"completion": None, "identity": object(), "probe": SimpleNamespace(deleteLater=lambda: None)}
        render._pending_storage = request
        monkeypatch.setattr(render, "_storage_request_identity", object)
    else:
        render._render_after_load = {"compare": False}
    job_id = queue.enqueue(RenderQueueItem())
    assert queue.get_job(job_id).status == STATUS_QUEUED and starts == []

    if transition == "compare_cancel":
        render.start_compare_all()
    elif transition == "compare_stale":
        render._start_next_compare()
    elif transition == "preflight_cancel":
        render.cancel_storage_preflight()
    elif transition == "preflight_stale":
        render._finish_storage_preflight(request, {})
    else:
        render.cancel_pending_start()

    qapp.processEvents()
    assert starts == [job_id] and queue.get_job(job_id).status == STATUS_RUNNING
    queue.notify_job_cancelled(job_id)


@pytest.mark.parametrize("theme", ["light", "dark", "gray"])
def test_render_queue_dialog_interactions_and_themes(qapp, theme):
    queue = RenderQueueManager()
    runner = _FakeAsyncRunner(queue)
    queue.set_handlers(runner=runner.start, cancel_runner=runner.cancel)
    id1 = queue.enqueue(RenderQueueItem(label="OpenFocus - A · 24 frames", method="openfocus_a", align_method="ecc",
                                        options={"exposure_match": True}))
    id2 = queue.enqueue(RenderQueueItem(label="OpenFocus - B (r=8, s=4) · 92 frames", method="openfocus_b", align_method="ecc",
                                        method_params={"radius": 8, "smoothing": 4}, options={"exposure_match": True}))
    id3 = queue.enqueue(RenderQueueItem(label="OpenFocus - C (s=2) · 45 frames", method="openfocus_c", align_method="none",
                                        method_params={"smoothing": 2}))
    runner.finish_active(result_name="OpenFocus_A_001.png")
    queue.notify_job_progress(id2, 45, "Fusing 45% (41/92)")

    dialog = RenderQueueDialog(queue, theme=theme)
    viewed, enqueued_clicks = [], []
    dialog.view_result_requested.connect(viewed.append)
    dialog.enqueue_current_requested.connect(lambda: enqueued_clicks.append(True))
    try:
        dialog.show()
        qapp.processEvents()
        c1, c2, c3 = dialog.card_for(id1), dialog.card_for(id2), dialog.card_for(id3)
        assert c1 is not None and c1.btn_view is not None
        assert c2 is not None and c2.progress_bar.value() == 45 and "45%" in c2.status_pill.text()
        assert c3 is not None and c3.btn_cancel is not None
        assert "radio_no_align" not in c3.subtitle_label.text() and trans.t("check_align_none") in c3.subtitle_label.text()
        queue.notify_job_progress(id2, 72, "Fusing 72% (66/92)")
        assert c2.progress_bar.value() == 72 and "72%" in c2.status_pill.text()
        c1.btn_view.click()
        assert viewed == [id1]
        dialog.btn_pause_resume.click()
        assert queue.is_paused()
        dialog.btn_pause_resume.click()
        assert not queue.is_paused()
        dialog.btn_enqueue_current.click()
        assert enqueued_clicks == [True]
        dialog.btn_clear_finished.click()
        assert dialog.card_for(id1) is None and dialog.card_for(id2) is not None
    finally:
        dialog.close()
        dialog.deleteLater()
        qapp.processEvents()


def test_main_window_enqueue_render_job_non_blocking_e2e(qapp, tmp_path, monkeypatch, wait_until):
    from tests.test_control_channel import _destroy_main_window, _new_main_window
    import controllers.render_manager as rm_mod

    created_workers = []

    class _MockRenderWorker(QObject):
        finished_signal = pyqtSignal(object, object, bool, float, float, str)
        error_signal = pyqtSignal(str)
        progress_signal = pyqtSignal(int, int)
        stage_signal = pyqtSignal(str)
        cpu_fallback_signal = pyqtSignal(tuple)

        def __init__(self, source_images, *args, **kwargs):
            super().__init__()
            self.source_images = list(source_images)
            self.algorithm, self.alignment = kwargs.get("algorithm"), kwargs.get("alignment")
            self.fusion_parameters = dict(kwargs.get("fusion_parameters") or {})
            self.is_cancelled, self._running, self.alignment_reused = False, False, False
            self.registration_details = self.fusion_details = self.rendered_depth = self.performance_report = self.prepared_cache = None
            self.alignment_report = []
            created_workers.append(self)

        def isRunning(self):
            return self._running

        def start(self):
            self._running = True
            self.stage_signal.emit("fuse")
            self.progress_signal.emit(1, 2)

        def cancel(self):
            self.is_cancelled, self._running = True, False
            self.error_signal.emit("CANCELLED: render cancelled")

        def complete(self, fill_value: int):
            self._running = False
            h, w = self.source_images[0].shape[:2]
            self.finished_signal.emit(self.source_images, np.full((h, w, 3), fill_value, dtype=np.uint8), False, 0.0, 0.12, "CPU")

        def fail(self, msg: str):
            self._running = False
            self.error_signal.emit(msg)

    monkeypatch.setattr(rm_mod, "RenderProcessWorker", _MockRenderWorker)
    window = _new_main_window(qapp, tmp_path, monkeypatch, use_gpu=False)
    try:
        assert wait_until(lambda: not window.render_queue.restoring)
        frames = [np.full((32, 32, 3), 20 * (i + 1), dtype=np.uint8) for i in range(4)]
        window.raw_images = frames
        window.image_filenames = [f"img_{i}.png" for i in range(4)]
        window.source_content_revision = window.source_revision = 1
        window.set_alignment_method("none")
        window.set_fusion_method("openfocus_a")

        load = SimpleNamespace(deleteLater=lambda: None)
        window.source_manager._load_worker = load
        job1 = window.enqueue_render_job()
        assert job1 is not None and window.render_queue.get_job(job1).status == STATUS_QUEUED and not created_workers
        cancelled = window.enqueue_render_job()
        assert window.render_queue.cancel_job(cancelled) and window.render_queue.get_job(cancelled).status == STATUS_CANCELLED
        window.source_manager._finish_load_worker(load)
        qapp.processEvents()
        assert len(created_workers) == 1 and created_workers[0].algorithm == "openfocus_a" and len(created_workers[0].source_images) == 4
        assert all(w.isEnabled() for w in (window.combo_fusion, window.combo_align, window.fusion_parameter_panel,
                                           window.btn_reset, window.btn_enqueue, window.btn_render_queue))
        assert "1" in window.btn_render_queue.full_text()

        window.set_fusion_method("openfocus_b")
        window.set_fusion_parameters("openfocus_b", {"radius": 8, "smoothing": 4})
        window.excluded_frames = {3}
        window.source_revision += 1
        job2 = window.enqueue_render_job()
        assert job2 is not None and "2" in window.btn_render_queue.full_text()
        job3 = window.enqueue_render_job(method="openfocus_c", align_method="none", method_params={"smoothing": 2}, frame_indices=(1, 2, 3))
        assert job3 is not None and "3" in window.btn_render_queue.full_text() and len(created_workers) == 1

        created_workers[0].complete(111)
        qapp.processEvents()
        assert window.render_queue.get_job(job1).status == STATUS_COMPLETED and window.output_list.count() == 1 and len(created_workers) == 2
        assert created_workers[1].algorithm == "openfocus_b" and created_workers[1].fusion_parameters["radius"] == 8
        assert created_workers[1].fusion_parameters["smoothing"] == 4 and len(created_workers[1].source_images) == 3

        created_workers[1].fail("Job 2 failure test")
        qapp.processEvents()
        assert window.render_queue.get_job(job2).status == STATUS_FAILED and len(created_workers) == 3
        assert created_workers[2].algorithm == "openfocus_c" and len(created_workers[2].source_images) == 3

        created_workers[2].complete(222)
        qapp.processEvents()
        assert window.render_queue.get_job(job3).status == STATUS_COMPLETED and window.output_list.count() == 2
        assert window.btn_render_queue.full_text() == trans.t("btn_render_queue")

        assert window.output_list.currentRow() == 0 and window._view_queue_result(job1)
        assert window.output_list.currentRow() == 1 and int(window.fusion_result[0, 0, 0]) == 111
        job1_label = window.render_queue.get_job(job1).result_name
        window.output_manager._remove_row(1)
        window.output_list.item(0).setText(job1_label)
        assert not window._view_queue_result(job1) and window.statusBar().currentMessage() == trans.t("render_queue_result_missing")

        queue = window.render_queue
        queue.pause()
        stale_rev = window.enqueue_render_job()
        window.source_content_revision += 1
        queue.resume()
        assert queue.get_job(stale_rev).status == STATUS_FAILED and queue.get_job(stale_rev).error_message == trans.t("msg_render_stack_changed")
        queue.pause()
        stale_frames = window.enqueue_render_job()
        window.raw_images = [f.copy() for f in frames]
        current = window.enqueue_render_job()
        queue.resume()
        assert queue.get_job(stale_frames).status == STATUS_FAILED and queue.get_job(stale_frames).error_message == trans.t("msg_render_stack_changed")
        assert queue.active_job().job_id == current and len(created_workers) == 4
        created_workers[-1].complete(133)
        qapp.processEvents()
        assert queue.get_job(current).status == STATUS_COMPLETED

        assert "action_render_queue" in window.ui_objs
        window.ui_objs["action_render_queue"].trigger()
        qapp.processEvents()
        assert window._render_queue_dialog is not None and window._render_queue_dialog.isVisible() and not window._render_queue_dialog.isModal()
    finally:
        _destroy_main_window(qapp, window)


@pytest.fixture
def wait_until(qapp):
    return partial(poll_until, qapp=qapp, timeout=5.0)


def _png_queue_sources(directory, count):
    from PIL import Image
    from controllers.render_queue_store import FrameReference
    from core.source_frames import scan_source

    paths = [directory / f"{index}.png" for index in range(count)]
    refs = []
    for index, path in enumerate(paths):
        Image.new("RGB", (8, 8), (index * 25, 50, 100)).save(path)
        frame, = scan_source(path, header_only=True)
        refs.append(FrameReference(frame.path, frame.page, path.name, frame.scale, (), frame.fingerprint))
    return paths, refs


def test_queue_store_drops_background_results_once_the_queue_is_deleted(tmp_path, wait_until):
    """A storage or source-check result that lands after the window destroyed the queue
    is dropped; raising in the queued slot would abort the application."""
    from PyQt6 import sip
    from controllers.render_queue_store import RenderQueueStore

    queue = RenderQueueManager(runner=lambda _item: "started")
    store = RenderQueueStore(queue, tmp_path / "render-queue.json")
    assert wait_until(lambda: not queue.restoring)
    store.restoring = True
    sip.delete(queue)
    store._storage_done([], None)
    store._input_done("gone", False, None, None)


def test_pending_queue_restores_order_settings_and_tiff_pages(tmp_path, wait_until):
    import tifffile
    from controllers.render_queue_store import FrameReference, QueueSource, RenderQueueStore
    from core.source_frames import resolve_frame, scan_source

    path = tmp_path / "source.tif"
    samples = [np.arange(48, dtype=np.uint8).reshape(4, 4, 3) + offset for offset in (0, 50, 100)]
    with tifffile.TiffWriter(path) as output:
        for pixels in samples:
            output.write(pixels, photometric="rgb")
    frames = scan_source(path, header_only=True)
    chosen = (2, 0)
    source = QueueSource(tuple(FrameReference(f.path, f.page, f"page-{f.page}", f.scale,
                                              ({"operation": "flip", "code": 1},), f.fingerprint)
                               for f in (frames[i] for i in chosen)),
                         1.0, 1.25, 1.25, False, str(tmp_path / "source.ofproj"))
    options = {"reverse_order": True, "exposure_reference_index": 2, "alignment_roi": (0, 0, 4, 4)}
    snapshot_path = tmp_path / "profile" / "render-queue.json"
    queue = RenderQueueManager(runner=lambda _item: "started")
    store = RenderQueueStore(queue, snapshot_path)
    assert wait_until(lambda: not queue.restoring)
    running = queue.enqueue(RenderQueueItem())
    first = queue.enqueue(RenderQueueItem(label="First", frame_indices=chosen, align_method="none",
                                          method_params={"radius": 5}, options=options, source_reference=source))
    second = queue.enqueue(RenderQueueItem(label="Second", frame_indices=chosen, align_method="ecc",
                                           align_params={"interpolation": "lanczos"}, source_reference=source))
    cancelled = queue.enqueue(RenderQueueItem(frame_indices=chosen, source_reference=source))
    assert queue.cancel_job(cancelled) and queue.move_job(second, -1) and wait_until(lambda: not store.flush())

    launched = []
    restored = RenderQueueManager(runner=lambda item: launched.append((
        item.job_id, item.resolved_source.names, [resolve_frame(f) for f in item.resolved_source.frames])) or "started")
    restored_store = RenderQueueStore(restored, snapshot_path)
    restored.resume()
    assert wait_until(lambda: not restored.restoring)
    assert restored.is_paused() and not launched and [it.job_id for it in restored.items()] == [second, first]
    assert restored.get_job(running) is None and restored.get_job(cancelled) is None
    assert restored.get_job(first).frame_indices == chosen and restored.get_job(first).options == options
    assert restored.get_job(first).method_params == {"radius": 5, "edge_detail": False} and restored.get_job(second).align_params == {"interpolation": "lanczos"}
    assert restored.get_job(first).source_reference.project == source.project
    restored.resume()
    assert wait_until(lambda: bool(launched))
    jid, names, pixels = launched[0]
    assert jid == second and names == ("page-2", "page-0")
    for row, actual in zip(chosen, pixels):
        np.testing.assert_array_equal(actual, samples[row][:, ::-1, ::-1])
    restored.notify_job_completed(second)
    assert wait_until(lambda: len(launched) == 2) and launched[1][0] == first
    assert wait_until(lambda: not restored_store.flush()) and not snapshot_path.exists()


def test_changed_and_missing_restore_requires_confirmed_queue_actions(qapp, tmp_path, wait_until):
    from controllers.render_queue_store import QueueSource, RenderQueueStore

    paths, refs = _png_queue_sources(tmp_path, 3)
    val_snap = tmp_path / "render-queue.json"
    old = RenderQueueManager()
    old_store = RenderQueueStore(old, val_snap)
    assert wait_until(lambda: not old.restoring)
    missing = old.enqueue(RenderQueueItem(frame_indices=(0, 1), source_reference=QueueSource((refs[0], refs[1]), 1.0, None, None, False, None)))
    changed = old.enqueue(RenderQueueItem(frame_indices=(1, 2), source_reference=QueueSource((refs[1], refs[2]), 1.0, None, None, False, None)))
    assert wait_until(lambda: not old_store.flush())
    paths[0].unlink()
    stamp = paths[2].stat()
    os.utime(paths[2], ns=(stamp.st_atime_ns, stamp.st_mtime_ns + 2_000_000_000))

    launched_v = []
    q_val = RenderQueueManager(runner=lambda item: launched_v.append(item.job_id) or "started")
    s_val = RenderQueueStore(q_val, val_snap)
    dlg = RenderQueueDialog(q_val, store=s_val)
    dlg.show()
    try:
        assert wait_until(lambda: not q_val.restoring)
        assert q_val.is_paused() and not launched_v and not dlg.btn_pause_resume.isEnabled()
        assert str(paths[0]) in dlg.card_for(missing).subtitle_label.text()
        assert trans.t("render_queue_source_changed") in dlg.card_for(changed).subtitle_label.text()

        def click_confirm(button, role):
            def acknowledge():
                box = QApplication.activeModalWidget()
                assert isinstance(box, QMessageBox)
                next(option for option in box.buttons() if box.buttonRole(option) == role).click()

            QTimer.singleShot(0, acknowledge)
            button.click()

        click_confirm(dlg.card_for(missing).btn_remove, QMessageBox.ButtonRole.RejectRole)
        assert q_val.get_job(missing).source_issue == ("missing", str(paths[0]))
        click_confirm(dlg.card_for(missing).btn_remove, QMessageBox.ButtonRole.DestructiveRole)
        assert q_val.get_job(missing) is None
        click_confirm(dlg.card_for(changed).btn_reconfirm, QMessageBox.ButtonRole.AcceptRole)
        assert wait_until(lambda: q_val.get_job(changed).source_issue is None) and q_val.is_paused() and not launched_v
        assert wait_until(lambda: not s_val.flush())

        r_val = RenderQueueManager(runner=lambda item: launched_v.append(item.job_id) or "started")
        rs_val = RenderQueueStore(r_val, val_snap)
        assert wait_until(lambda: not r_val.restoring)
        assert [it.job_id for it in r_val.items()] == [changed] and r_val.get_job(changed).source_issue is None
        os.utime(paths[2], ns=(stamp.st_atime_ns, stamp.st_mtime_ns + 4_000_000_000))
        r_val.resume()
        assert wait_until(lambda: r_val.get_job(changed).source_issue == ("changed", str(paths[2])))
        assert r_val.is_paused() and not launched_v
        rs_val.reconfirm(changed)
        assert wait_until(lambda: r_val.get_job(changed).source_issue is None)
        r_val.resume()
        assert wait_until(lambda: launched_v == [changed]) and wait_until(lambda: not rs_val.flush())
    finally:
        dlg.close()
        dlg.deleteLater()
        qapp.processEvents()


def test_incompatible_queue_snapshot_stays_on_disk_until_discarded(tmp_path, wait_until):
    from controllers.render_queue_store import RenderQueueStore

    inc_path = tmp_path / "render-queue.json"
    future = b'{"version": 2, "jobs": [{"id": "upgrade-first"}]}'
    inc_path.write_bytes(future)
    q_inc = RenderQueueManager(runner=lambda _item: pytest.fail("Invalid queue was run"))
    s_inc = RenderQueueStore(q_inc, inc_path)
    assert wait_until(lambda: not q_inc.restoring)
    q_inc.resume()
    assert s_inc.blocked_storage and q_inc.is_paused()
    job_inc, = q_inc.items()
    assert job_inc.source_issue == ("incompatible", str(inc_path)) and inc_path.read_bytes() == future
    assert q_inc.remove_job(job_inc.job_id) and wait_until(lambda: not s_inc.flush()) and not inc_path.exists()


def test_session_only_and_non_serializable_jobs_excluded_from_persistence(tmp_path, wait_until):
    from controllers.render_queue_store import QueueSource, RenderQueueStore, _write_pending

    _, refs = _png_queue_sources(tmp_path, 2)
    sess_snap = tmp_path / "render-queue.json"
    q_s = RenderQueueManager()
    s_s = RenderQueueStore(q_s, sess_snap)
    assert wait_until(lambda: not q_s.restoring)
    valid_src = QueueSource(tuple(refs), 1.0, None, None, False, None)
    sj = q_s.enqueue(RenderQueueItem(label="ROI Session", frame_indices=(0, 1), session_only=True, source_reference=None))
    bj = q_s.enqueue(RenderQueueItem(label="Bad Opt", frame_indices=(0, 1), options={"non_json": object()}, source_reference=valid_src))
    gj = q_s.enqueue(RenderQueueItem(label="Persistable", frame_indices=(0, 1), source_reference=valid_src))
    assert wait_until(lambda: not s_s.flush())
    q_s2 = RenderQueueManager()
    s_s2 = RenderQueueStore(q_s2, sess_snap)
    assert wait_until(lambda: not q_s2.restoring)
    assert [it.job_id for it in q_s2.items()] == [gj] and q_s2.get_job(gj).source_issue is None
    assert q_s2.get_job(sj) is None and q_s2.get_job(bj) is None
    s_s2.closed = True
    _write_pending(sess_snap, [RenderQueueItem(session_only=True, source_reference=None)], {})
    assert not sess_snap.exists()


def test_capture_source_freezes_roi_rect_and_crop_only_guards_substacks(qapp):
    from controllers.render_manager import RenderManager
    from controllers.render_queue_store import capture_source
    from controllers.source_manager import SourceManager

    frames = [np.zeros((16, 16, 3), dtype=np.uint8) for _ in range(4)]
    live_roi = QRectF(2.0, 3.0, 10.0, 12.0)
    window = SimpleNamespace(
        raw_images=frames, image_filenames=[f"{i}.png" for i in range(4)], roi_mode_active=True,
        roi_aligned_images=frames, lbl_result_img=SimpleNamespace(get_roi_rect=lambda: live_roi),
        current_scale_factor=1.0, included_indices=lambda: [0, 1, 2, 3],
        effective_stack=lambda: (frames, [f"{i}.png" for i in range(4)], [0, 1, 2, 3]),
        is_crop_only_selected=lambda: True, current_fusion_method=lambda: "openfocus_b",
        file_list=QListWidget(), excluded_frames=set(), statusBar=lambda: DummyStatusBar(),
    )
    opts = {}
    assert capture_source(window, (0, 1, 2, 3), opts) is None and opts["roi_rect"] == (2.0, 3.0, 10.0, 12.0)
    assert RenderManager(window).start_substack_render([(0, 2), (2, 4)], interactive=False) == "no_fusion_method"
    menu = SourceManager(window)._build_source_context_menu({0, 1}, clicked_row=0)
    substack_actions = [a for a in menu.actions() if a.text() == trans.t("action_render_substacks")]
    assert len(substack_actions) == 1 and not substack_actions[0].isEnabled()
    window.file_list.deleteLater()


@pytest.mark.parametrize("exit_preview", [False, True])
def test_queued_roi_renders_frozen_rectangle(qapp, tmp_path, monkeypatch, exit_preview, wait_until):
    from tests.test_control_channel import _destroy_main_window, _new_main_window
    from tests.test_substacks_and_stack_outputs import _load_synthetic_stack, _make_focus_stack, _set_combo_by_data

    window = _new_main_window(qapp, tmp_path, monkeypatch)
    try:
        _load_synthetic_stack(window, _make_focus_stack(4, height=64, width=80))
        _set_combo_by_data(window.combo_align, "none")
        _set_combo_by_data(window.combo_fusion, "dct")
        window.use_gpu = False
        window.render_queue.pause()
        window.btn_preview_roi.click()
        assert wait_until(lambda: window.roi_mode_active and window.roi_alignment_worker is None)
        window.lbl_result_img.set_roi_rect(QRectF(8, 10, 32, 28), edited=True)
        job_id = window.enqueue_render_job(interactive=False)
        window.lbl_result_img.set_roi_rect(QRectF(20, 20, 36, 34), edited=True)
        if exit_preview:
            window.btn_preview_roi.click()
            assert not window.roi_mode_active and not window.roi_aligned_images
        window.render_queue.resume()
        job = window.render_queue.get_job(job_id)
        assert wait_until(lambda: job.status in (STATUS_COMPLETED, STATUS_FAILED), timeout=35)
        assert job.status == STATUS_COMPLETED, job.error_message
        assert window.output_manager.record_for_row(0).image.shape[:2] == (28, 32) and job.roi_snapshot is None
    finally:
        _destroy_main_window(qapp, window, shutdown_timeout=12)


def test_render_during_load_is_queued_and_cancellable(qapp):
    _, render, _ = _setup_after_load()
    assert render.start_render() == "loading" and render._render_after_load
    assert render.start_render() == "loading" and render._render_after_load is None
    assert render.start_render(interactive=False) == "loading" and render._render_after_load is None


@pytest.fixture
def deferred_render_callbacks(monkeypatch):
    callbacks = []
    monkeypatch.setattr(QTimer, "singleShot", lambda _ms, callback: callbacks.append(callback))
    return callbacks


@pytest.mark.parametrize(("preview", "method"), [(False, None), (True, None), (False, "dct")],
                         ids=["full", "preview", "compare"])
def test_queued_render_starts_when_frames_arrive(qapp, deferred_render_callbacks, preview, method):
    _, render, source = _setup_after_load(frames=3)
    if method:
        render._compare_mode, render._compare_current = True, method
    assert render.start_render(preview=preview, force_algorithm=method) == "loading"
    _apply_and_finish_load(source)
    assert len(deferred_render_callbacks) == 1
    if method is None:
        assert render.start_render(interactive=False) == "loading"
    called = []
    render.start_render = lambda **kwargs: called.append(kwargs)
    deferred_render_callbacks[0]()
    assert called == [{"force_algorithm": method, "preview": preview}]
    assert render._render_after_load is None


@pytest.mark.parametrize(("frames", "cancelled"), [(0, True), (3, False)], ids=["cancelled", "old-stack"])
def test_queued_render_is_dropped_when_the_load_fails(qapp, deferred_render_callbacks, frames, cancelled):
    _, render, source = _setup_after_load(frames=frames)
    render.start_render()
    source._load_worker.is_cancelled = cancelled
    source._finish_load_worker(source._load_worker)
    assert not deferred_render_callbacks and render._render_after_load is None


def test_replaced_load_cannot_satisfy_an_older_render_request(qapp, deferred_render_callbacks):
    _, render, source = _setup_after_load(frames=3)
    render.start_render()
    obsolete = source._load_worker
    replacement = SimpleNamespace(is_cancelled=False, _load_applied=False, deleteLater=lambda: None)
    source._load_worker = replacement
    source._finish_load_worker(obsolete)
    assert source._load_worker is replacement
    assert not deferred_render_callbacks and render._render_after_load is not None
    _apply_and_finish_load(source)
    assert not deferred_render_callbacks and render._render_after_load is None


@pytest.mark.parametrize("action", ["compare", "render"])
def test_cancelling_a_queued_compare_request_ends_the_run(qapp, action):
    _, render, _ = _setup_after_load(frames=3)
    render._compare_mode, render._compare_current = True, "dct"
    render._compare_queue, render._compare_total = ["openfocus_a"], 2
    render.start_render(force_algorithm="dct")
    if action == "compare":
        render.start_compare_all()
    else:
        render.start_render()
    assert render._render_after_load is None and not render._compare_mode and render._compare_queue == []


@pytest.mark.parametrize("restart", [False, True], ids=["cancelled", "restarted"])
def test_deferred_compare_render_does_not_join_another_run(qapp, deferred_render_callbacks, restart):
    _, render, source = _setup_after_load(frames=3)
    render._compare_mode, render._compare_current = True, "dct"
    render.start_render(force_algorithm="dct")
    _apply_and_finish_load(source)
    if restart:
        render._compare_token = object()
    else:
        render._compare_mode = False
    called = []
    render.start_render = lambda **kwargs: called.append(kwargs)
    deferred_render_callbacks[0]()
    assert not called and render._compare_mode is restart


@pytest.mark.parametrize("change", ["cancel", "source", "revision", "selection", "load", "shutdown"])
def test_deferred_render_does_not_outlive_its_loaded_stack(qapp, deferred_render_callbacks, change):
    window, render, source = _setup_after_load(frames=3)
    render.start_render()
    _apply_and_finish_load(source)
    assert len(deferred_render_callbacks) == 1
    if change == "cancel":
        assert render.start_render() == "cancelled"
    elif change == "source":
        window.raw_images = list(window.raw_images)
    elif change == "revision":
        window.source_revision += 1
    elif change == "selection":
        window.excluded_frames.add(0)
    elif change == "load":
        source._load_worker = SimpleNamespace(is_cancelled=False, _load_applied=False, deleteLater=lambda: None)
        source._load_generation = 1
    else:
        window._shutting_down = True
    called = []
    render.start_render = lambda **kwargs: called.append(kwargs)
    deferred_render_callbacks[0]()
    assert called == [] and render._render_after_load is None


@pytest.fixture
def prewarm_calls(monkeypatch):
    from core import render_process

    monkeypatch.delenv("QT_QPA_PLATFORM", raising=False)
    monkeypatch.delenv("OPENFOCUS_DISABLE_PERSISTENT_RENDER_WORKER", raising=False)
    calls = []
    monkeypatch.setattr(render_process, "prewarm_persistent_worker", lambda *, warm_v4_cuda: calls.append(warm_v4_cuda))
    return calls


@pytest.mark.parametrize("change", [None, "replace", "new_load", "render", "close"])
def test_post_load_prewarm_requires_current_idle_stack(qapp, prewarm_calls, change):
    window, render, source = _setup_after_load(frames=3)
    worker = source._load_worker
    worker._load_applied, worker._load_stack, worker._load_revision = True, window.raw_images, window.source_revision
    source._finish_load_worker(worker)
    timer = source._render_prewarm_timer
    assert timer.isActive()
    if change == "replace":
        window.raw_images = list(window.raw_images)
    elif change == "new_load":
        source._load_worker = SimpleNamespace(deleteLater=lambda: None)
    elif change == "render":
        render.worker = object()
    elif change == "close":
        window._shutting_down = True
    timer.stop()
    timer.timeout.emit()
    assert prewarm_calls == ([False] if change is None else [])


def test_selecting_v4_after_import_schedules_cuda_warmup(qapp, prewarm_calls):
    window, _, source = _setup_after_load(frames=3)
    source._load_worker = None
    window.use_gpu = True
    window.combo_fusion = SimpleNamespace(currentData=lambda: "stackmffv4")
    source.schedule_v4_prewarm()
    timer = source._render_prewarm_timer
    assert timer.isActive()
    timer.stop()
    timer.timeout.emit()
    assert prewarm_calls == [True]


def test_render_status_bar_captions_stages_and_left_progress(qapp, deferred_render_callbacks):
    from ui.progress import is_waiting
    from ui.status_bar import WorkspaceStatusBar

    window, render, source = _setup_after_load(frames=3)
    window._bar = status = WorkspaceStatusBar()
    window.btn_render = QPushButton()
    try:
        assert render.start_render() == "loading"
        assert render.worker is None and render.last_state == "queued"
        assert render._status_bar_label.text() == trans.t("render_stage_loading") and not render._status_bar_label.isHidden()
        assert window.btn_render.text() == trans.t("btn_cancel_render")
        render.refresh_action_labels()
        assert window.btn_render.text() == trans.t("btn_cancel_render")
        _apply_and_finish_load(source)
        assert len(deferred_render_callbacks) == 1 and render.start_render() == "cancelled"
        assert render._status_bar_label.isHidden() and window.btn_render.text() == trans.t("btn_render")
        called = []
        render.start_render = lambda **kw: called.append(kw)
        deferred_render_callbacks[0]()
        assert called == [] and render.last_state == "cancelled"

        status.clearMessage()
        render.worker = SimpleNamespace(is_cancelled=False)
        for stage, key in (("waiting", "render_stage_waiting"), ("prepare", "render_stage_prepare"),
                           ("align", "render_stage_align"), ("fuse", "render_stage_fuse"),
                           ("finalize", "render_stage_finalize"), ("publish", "render_stage_publish")):
            render.on_render_stage(stage)
            assert render._status_bar_label.text() == trans.t(key) and not window.statusBar().currentMessage()
        render.on_render_stage("prepare")
        render.on_render_progress(1, 2)
        assert render._status_bar_label.text().startswith(trans.t("render_stage_prepare")) and render._control_progress == (1, 2)
        render.on_render_stage("fuse")
        assert render._control_progress is None
        render.on_render_progress(1, 3)
        assert render._status_bar_label.text().startswith(trans.t("render_stage_fuse"))
        render.on_render_progress(3, 3)
        assert render._status_bar_label.text().endswith("100% (3/3)")
        render.on_render_stage("finalize")
        assert render._control_progress is None and is_waiting(render._status_bar_progress)
        assert render._status_bar_label.text() == trans.t("render_stage_finalize")
        render.on_render_stage("publish")
        assert render._status_bar_label.text() == trans.t("render_stage_publish")
        render.worker.is_cancelled = True
        render.on_render_stage("fuse")
        render.on_render_progress(1, 10)
        assert render._status_bar_label.text() == trans.t("depth_cancelling") and not window.statusBar().currentMessage()

        render.worker.is_cancelled = False
        status.resize(960, 30)
        status.show()
        render.on_render_stage("fuse")
        render.on_render_progress(1, 228)
        assert render._status_bar_progress.maximum() == 228 and render._status_bar_progress.value() == 1
        assert render._status_bar_label.text().startswith(trans.t("render_stage_fuse")) and "(1/228)" in render._status_bar_label.text()
        qapp.processEvents()
        assert render._status_bar_progress.mapTo(status, QPoint()).x() < status.width() // 2
        assert [lbl for lbl in status.findChildren(QLabel) if "(1/228)" in lbl.text() and lbl.isVisible()] == [render._status_bar_label]
        status.showMessage("Background notice", 5000)
        assert render._status_bar_progress.isVisible() and render._status_bar_label.isVisible()
        window.statusBar().clearMessage()
        assert "(1/228)" in render._status_bar_label.text()
        render.on_render_stage("publish")
        assert render._status_bar_label.text() == trans.t("render_stage_publish")
    finally:
        status.deleteLater()
        window.btn_render.deleteLater()


@pytest.fixture
def render_controls():
    from controllers.render_manager import RenderManager

    window = SimpleNamespace(**{name: _DummyWidget() for name in (
        "chk_exposure_match", "chk_base_correct", "chk_reverse_order", "chk_sharpen_output",
        "btn_render_settings", "btn_render", "btn_reset", "combo_align",
    )})
    return RenderManager(window)


def test_render_setting_widgets_lock_and_restore(render_controls):
    render_controls._set_render_settings_enabled(False)
    assert all(not widget.enabled for widget in render_controls._render_setting_widgets())
    render_controls._restore_ui_controls()
    assert all(widget.enabled for widget in render_controls._render_setting_widgets())


def test_compare_mode_keeps_render_settings_locked(render_controls):
    render_controls._compare_mode, render_controls._compare_total = True, 2
    render_controls._compare_queue = ["dct"]
    render_controls._restore_ui_controls()
    assert all(not widget.enabled for widget in render_controls._render_setting_widgets())

@pytest.mark.parametrize("kind", ["fusion", "registration"])
@pytest.mark.parametrize("selected", [False, True], ids=["draft", "historical-result"])
def test_preview_draft_export_respects_historical_selection(monkeypatch, kind, selected):
    import controllers.export_manager as export_manager

    item = object() if selected else None
    image = np.zeros((2, 2), np.uint8)
    saved, warnings = [], []
    window = SimpleNamespace(
        output_list=SimpleNamespace(currentItem=lambda: item),
        output_manager=SimpleNamespace(save_output_image_as=saved.append),
        aligned_stack_dir="old-aligned-stack",
        fusion_result=image,
        preview_result={"kind": kind, "image": image},
    )
    monkeypatch.setattr(export_manager, "show_warning_box", lambda *args, **kwargs: warnings.append(args))
    monkeypatch.setattr(export_manager.FileDialog, "getSaveFileName",
                        lambda *args, **kwargs: pytest.fail("Preview opened an export dialog"))
    export_manager.ExportManager(window).save_result()
    if selected:
        assert saved == [item]
    else:
        assert warnings and not saved
