"""Regression tests for alignment vs fusion timing across fresh, cached, and streaming renders."""
from __future__ import annotations
from ui import workers as _ui_workers

import threading
import time
from types import SimpleNamespace

import cv2
import numpy as np
import pytest

from core import openfocus_alignment, registration, source_frames, workers
from core.render_context import RegistrationDetails, RegistrationDispatch
from locales import trans
from tests._support import wait_until
from utils import align_cache


def _textured_stack(tmp_path, count: int = 3, shape=(96, 128)):
    """Create a small shifted textured stack backed by real files on disk."""
    h, w = shape
    base = np.random.default_rng(20261127).integers(30, 225, (h, w, 3), dtype=np.uint8)
    cv2.circle(base, (w // 3, h // 2), 18, (240, 60, 40), -1)
    cv2.rectangle(base, (w // 2, h // 4), (w // 2 + 28, h // 4 + 28), (40, 220, 90), -1)
    cv2.putText(base, "OF", (w // 4, h - 18), cv2.FONT_HERSHEY_SIMPLEX, 0.9, (255, 255, 255), 2)
    paths, sources = [], []
    for i in range(count):
        path = tmp_path / f"frame_{i:02d}.png"
        assert cv2.imwrite(str(path), np.roll(np.roll(base, i * 2, axis=1), i, axis=0))
        paths.append(path)
        sources.extend(source_frames.scan_source(str(path)))
    return sources, [p.name for p in paths]


def test_deferred_alignment_timer_handles_concurrency_nesting_and_errors():
    """Concurrent threads measure wall-clock union; nesting and errors never double-count or leak."""
    with registration.deferred_alignment_timer() as timer:
        t0 = time.monotonic()
        with registration.measure_deferred_alignment():
            time.sleep(0.03)
            with registration.measure_deferred_alignment():
                time.sleep(0.03)
        wall = time.monotonic() - t0
    assert timer.warps == 2 and 0.04 <= timer.elapsed <= wall + 0.015

    barrier, worker_times = threading.Barrier(3), []

    def worker():
        barrier.wait()
        wt0 = time.monotonic()
        with registration.measure_deferred_alignment():
            time.sleep(0.15)
        worker_times.append(time.monotonic() - wt0)

    with registration.deferred_alignment_timer() as timer:
        t0 = time.monotonic()
        threads = [threading.Thread(target=worker) for _ in range(3)]
        for t in threads:
            t.start()
        for t in threads:
            t.join()
        wall = time.monotonic() - t0
    assert timer.warps == 3 and 0.12 <= timer.elapsed <= wall + 0.015 and timer.elapsed < sum(worker_times) * 0.85

    with registration.deferred_alignment_timer() as timer:
        with pytest.raises(RuntimeError, match="boom"):
            with registration.measure_deferred_alignment():
                time.sleep(0.02)
                raise RuntimeError("boom")
        after_exc = timer.elapsed
        time.sleep(0.03)
        assert timer.elapsed == pytest.approx(after_exc, abs=1e-6)


def _delay_call(call, delay, before=None):
    def delayed(*args, **kwargs):
        if before is not None:
            before()
        time.sleep(delay)
        return call(*args, **kwargs)

    return delayed


def _timed_render(source, *, algorithm, alignment, **options):
    worker = _ui_workers.RenderWorker(source, algorithm=algorithm, alignment=alignment, tile_enabled=False,
                                  thread_count=1, exposure_match=False, use_gpu=False, **options)
    results, errors = [], []
    worker.finished_signal.connect(lambda *args: results.append(args))
    worker.error_signal.connect(errors.append)
    started = time.monotonic()
    worker.run()
    wall = time.monotonic() - started
    assert not errors and len(results) == 1, errors
    return worker, results[0], wall


@pytest.mark.parametrize("algorithm", ["openfocus_b", "openfocus_a"])
@pytest.mark.parametrize("alignment", ["ecc", "openfocus"])
def test_fresh_and_cached_plan_timing_attributes_deferred_warps_to_alignment(tmp_path, monkeypatch, algorithm, alignment):
    sources, names = _textured_stack(tmp_path, count=3)
    monkeypatch.setattr(align_cache, "cache_dir", lambda: str(tmp_path / "align_cache"))
    warp_sleep, warp_calls = 0.04, []
    if alignment == "ecc":
        delays = [(registration.PerspectiveWarp, "_apply_to_image")]
    else:
        delays = [(openfocus_alignment, "_warp_alignment"), (openfocus_alignment, "_apply_alignment_region_resolved")]
    for target, name in delays:
        monkeypatch.setattr(target, name, _delay_call(getattr(target, name), warp_sleep,
                                                    lambda name=name: warp_calls.append(name)))

    request = {"mode": "load", "save": True, "folder": str(tmp_path), "filenames": names, "identity": {"source_revision": 1}}

    cold_w, cold_out, cold_wall = _timed_render(sources, algorithm=algorithm, alignment=alignment, disk_cache=request)
    _, cold_fused, cold_reg, cold_align_s, cold_fuse_s, _ = cold_out
    expected_min_warp = warp_sleep * len(sources) * 0.75
    assert cold_reg is True and cold_w.alignment_computed and not cold_w.alignment_reused
    assert len(warp_calls) >= len(sources) and cold_align_s >= expected_min_warp and cold_align_s + cold_fuse_s <= cold_wall + 0.05

    def reject_warm_estimation(*_args, **_kwargs):
        pytest.fail("Warm disk_plan render must not re-run estimation")

    monkeypatch.setattr(registration.ImageRegistration, "process", reject_warm_estimation)
    warp_calls.clear()
    warm_w, warm_out, warm_wall = _timed_render(sources, algorithm=algorithm, alignment=alignment, disk_cache=request)
    _, warm_fused, warm_reg, warm_align_s, warm_fuse_s, _ = warm_out
    assert warm_reg is True and warm_w.alignment_reused and not warm_w.alignment_computed
    assert warm_w.registration_details.reuse == "disk_plan" and len(warp_calls) >= len(sources)
    assert warm_align_s >= expected_min_warp and warm_fuse_s <= warm_wall - expected_min_warp + 0.05
    assert warm_align_s + warm_fuse_s <= warm_wall + 0.05
    np.testing.assert_array_equal(warm_fused, cold_fused)


@pytest.mark.parametrize(("materialize", "algorithm"), [
    (True, "openfocus_a"), (False, "openfocus_a"), (False, "guided_filter"),
], ids=["retained-pixels", "streamed-warps", "materialized-warps"])
def test_session_reuse_timing_distinguishes_retained_pixels_from_deferred_warps(
        tmp_path, monkeypatch, materialize, algorithm):
    from core.algorithms import desktop_registration_parameters

    sources, _ = _textured_stack(tmp_path, count=2)
    reg = registration.ImageRegistration(method="ecc", accelerate_ecc=False, defer_warps=True)
    aligned = reg.process(sources, thread_count=1)
    if materialize:
        aligned = [source_frames.resolve_frame(frame).copy() for frame in aligned]
    align_opts = (("ecc",), desktop_registration_parameters("ecc", None))
    warp_sleep = 0.04
    monkeypatch.setattr(registration.PerspectiveWarp, "_apply_to_image",
                        _delay_call(registration.PerspectiveWarp._apply_to_image, warp_sleep))
    worker, output, wall = _timed_render(
        sources, algorithm=algorithm, alignment="ecc", aligned_images=aligned,
        is_images_aligned=True, last_alignment_options=align_opts,
    )
    assert worker.alignment_reused and not worker.alignment_computed
    alignment_seconds, fusion_seconds = output[3:5]
    if materialize:
        assert alignment_seconds == 0.0
    else:
        assert alignment_seconds >= warp_sleep * len(sources) * 0.75
        assert alignment_seconds + fusion_seconds <= wall + 0.05


def test_warp_region_timing_excludes_source_decode(tmp_path, monkeypatch):
    sources, _ = _textured_stack(tmp_path, count=2)
    reg = registration.ImageRegistration(method="ecc", accelerate_ecc=False, defer_warps=True)
    target = reg.process(sources, thread_count=1)[1]
    assert isinstance(target, source_frames.ProcessedFrame) and isinstance(target.processor, registration.PerspectiveWarp)
    target.processor.warp_region(target.source, 4, 4, 32, 32)
    monkeypatch.setattr(source_frames.SourceFrame, "full_resolution",
                        _delay_call(source_frames.SourceFrame.full_resolution, 0.06))
    monkeypatch.setattr(registration.PerspectiveWarp, "_run_cv_warp",
                        _delay_call(registration.PerspectiveWarp._run_cv_warp, 0.03))
    source_frames.SOURCE_CACHE.clear()
    with registration.deferred_alignment_timer() as timer:
        t0 = time.monotonic()
        patch = target.processor.warp_region(target.source, 4, 4, 32, 32)
        total = time.monotonic() - t0
    assert patch.shape == (32, 32, 3) and total >= 0.08 and timer.elapsed >= 0.02 and total - timer.elapsed >= 0.045


@pytest.mark.parametrize("lang,expected_align,expected_zero,expected_reuse,expected_fuse", [
    ("en", "Alignment Time: 18.42s", "Alignment Time: 0.00s",
     "Registration: reused cached transforms (applied on OpenCL: Test GPU)", "Fusion Time: 52.72s"),
    ("zh", "配准耗时: 18.42s", "配准耗时: 0.00s",
     "配准: 复用缓存变换（由 OpenCL: Test GPU 应用）", "融合耗时: 52.72s"),
])
def test_cached_transform_tooltip_and_log_show_nonzero_alignment_time(
        qapp, monkeypatch, lang, expected_align, expected_zero, expected_reuse, expected_fuse):
    from PyQt6.QtWidgets import QApplication, QLabel
    from controllers import render_manager
    from controllers.output_manager import OutputManager
    from tests.test_gui_units import _patched_render_manager, _render_window
    from utils import recovery

    monkeypatch.setattr(trans, "current_lang", lang)
    monkeypatch.setattr(recovery, "write_snapshot", lambda _w: None)
    monkeypatch.setattr(QApplication, "alert", lambda *_a, **_k: None)
    frames = [np.full((48, 64, 3), i * 50, np.uint8) for i in range(2)]
    window = _render_window(frames)
    window.output_label, window.fusion_results = QLabel(), []
    window.output_manager = OutputManager(window)
    window.output_manager.display_specific_fusion_result = lambda _img: True
    window.export_manager = SimpleNamespace(generate_default_filename=lambda fusion_method=None: "result.png")
    window.set_alignment_method("ecc")
    window.set_fusion_method("openfocus_b")
    manager, _ = _patched_render_manager(monkeypatch, window)
    logged_actions = []
    monkeypatch.setattr(render_manager, "log_action", lambda ev, **d: logged_actions.append((ev, d)))

    assert manager.start_render() == "started"
    manager.worker.alignment_reused = True
    manager.worker.registration_details = RegistrationDetails(
        (RegistrationDispatch("ecc", "CPU", "OpenCL: Test GPU"),), "disk_plan", "OpenCL: Test GPU")
    manager.on_render_finished(frames, np.full((48, 64, 3), 120, np.uint8), True, 18.42, 52.72, "OpenCL: Test GPU")
    assert manager.last_state == "done"
    assert manager.last_result["alignment_seconds"] == pytest.approx(18.42, abs=1e-3)
    assert manager.last_result["fusion_seconds"] == pytest.approx(52.72, abs=1e-3)
    record = window.output_manager.record_for_row(0)
    assert record.elapsed_seconds == pytest.approx(manager.last_result["elapsed_seconds"], abs=0.001)
    assert trans.t("info_total_time").format(record.elapsed_seconds) in window.lbl_result_info.text()
    tooltip = window.output_list.item(0).toolTip()
    assert expected_align in tooltip and expected_zero not in tooltip and expected_reuse in tooltip and expected_fuse in tooltip
    finished = [d for e, d in logged_actions if e == "render_finished"]
    assert finished and finished[-1]["alignment_seconds"] == pytest.approx(18.42, abs=0.01)
    assert finished[-1]["fusion_seconds"] == pytest.approx(52.72, abs=0.01)


def test_session_reuses_scale_relaxed_ecc_with_diagnostics_for_fusion_only(qapp, monkeypatch):
    from PyQt6.QtWidgets import QApplication, QLabel
    from controllers.output_manager import OutputManager
    from tests.test_gui_units import _patched_render_manager, _render_window
    from utils import recovery

    monkeypatch.setattr(recovery, "write_snapshot", lambda _w: None)
    monkeypatch.setattr(QApplication, "alert", lambda *_a: None)
    frames = [np.full((48, 64, 3), level, np.uint8) for level in (60, 140)]
    window = _render_window(frames)
    window.output_label, window.fusion_results = QLabel(), []
    window.output_manager = OutputManager(window)
    window.output_manager.display_specific_fusion_result = lambda _img: True
    window.export_manager = SimpleNamespace(generate_default_filename=lambda **_kw: "result.png")
    window.set_alignment_method("ecc")
    window.set_fusion_method("openfocus_b")
    manager, _ = _patched_render_manager(monkeypatch, window)

    recovery_entry = dict(method="ecc", status="aligned", scale_limit_relaxed=True, frame_index=1)
    assert manager.start_render() == "started"
    manager.worker.alignment_report = [recovery_entry]
    manager.on_render_finished(frames, frames[0].copy(), True, 1.0, 0.1, "CPU")
    assert manager.last_state == "done" and manager.start_render() == "started"
    assert manager._render_context["aligned"] and manager.worker.args[1] is window.aligned_images
    manager.worker.alignment_reused = True
    manager.on_render_finished(frames, frames[0].copy(), True, 0.0, 0.1, "CPU")
    assert manager.last_result["alignment_reuse"] == "session" and manager.alignment_diagnostics[0] == [recovery_entry]
    window.set_fusion_method("none")
    assert manager.start_render() == "started" and not manager._render_context["aligned"] and manager.worker.kwargs["alignment"] == "ecc"
    manager.on_render_error("CANCELLED: test finished")


def test_pipelined_deferred_alignment_preserves_overlapped_fusion_time():
    from concurrent.futures import ThreadPoolExecutor, wait as wait_futures
    from fusion_methods.openfocus_ab import _ordered_frame_results

    # 1. Consumer-bound overlapped pipeline
    with registration.deferred_alignment_timer() as timer:
        t0 = time.monotonic()
        with registration.deferred_alignment_pipeline() as pipeline:
            def producer(idx):
                time.sleep(0.02)
                with registration.measure_deferred_alignment():
                    time.sleep(0.04)
                return idx
            wrapped = pipeline.wrap_producer(producer)
            with ThreadPoolExecutor(max_workers=3) as pool:
                for fut in [pool.submit(wrapped, i) for i in range(8)]:
                    while not fut.done():
                        with pipeline.wait_scope():
                            wait_futures((fut,), timeout=0.02)
                    fut.result()
                    time.sleep(0.05)
        raw_wall = time.monotonic() - t0
    assert timer.warps == 8 and timer.elapsed < raw_wall and (raw_wall - timer.elapsed) >= 8 * 0.05 * 0.70

    # 2. Producer-bound pipeline with 0s consumer compute
    with registration.deferred_alignment_timer() as timer_pb:
        t0 = time.monotonic()
        with registration.deferred_alignment_pipeline() as pipeline:
            def producer_mixed(idx):
                time.sleep(0.03)
                with registration.measure_deferred_alignment():
                    time.sleep(0.06)
                return idx
            wrapped = pipeline.wrap_producer(producer_mixed)
            with ThreadPoolExecutor(max_workers=1) as pool:
                for fut in [pool.submit(wrapped, i) for i in range(4)]:
                    while not fut.done():
                        with pipeline.wait_scope():
                            wait_futures((fut,), timeout=0.02)
                    fut.result()
        wall_pb = time.monotonic() - t0
    assert timer_pb.warps == 4 and 0.35 * wall_pb <= timer_pb.elapsed <= 0.85 * wall_pb

    # 3. End-to-end _ordered_frame_results
    def ordered_producer(index, _cancelled):
        time.sleep(0.015)
        with registration.measure_deferred_alignment():
            time.sleep(0.035)
        return index

    seen = []
    with registration.deferred_alignment_timer() as timer_ord:
        t0 = time.monotonic()
        for idx, val in _ordered_frame_results(6, ordered_producer, 2, None):
            seen.append((idx, val))
            time.sleep(0.04)
        wall_ord = time.monotonic() - t0
    assert seen == [(i, i) for i in range(6)] and timer_ord.warps == 6 and (wall_ord - timer_ord.elapsed) >= 6 * 0.04 * 0.70


def test_desktop_reuses_ecc_after_switching_fusion_with_defect_repair(qapp, tmp_path, monkeypatch):
    from tests.test_control_channel import _destroy_main_window, _new_main_window

    _textured_stack(tmp_path, count=3)
    window = _new_main_window(qapp, tmp_path, monkeypatch, use_gpu=False)
    monkeypatch.setattr(trans, "current_lang", "en")
    try:
        window.source_manager._start_load_worker(folder=str(tmp_path), non_interactive=True)
        assert wait_until(lambda: len(window.raw_images) == 3 and window.source_manager._load_worker is None,
                          qapp=qapp, timeout=15)
        window.set_alignment_method("ecc")
        window.chk_auto_defect_repair.setChecked(True)
        manager = window.render_manager
        for method in ("openfocus_b", "openfocus_a"):
            window.set_fusion_method(method)
            status = manager.start_render(interactive=False, confirmed=True)
            assert status in ("started", "preflight"), status
            assert wait_until(lambda: manager.last_state in ("done", "error", "discarded", "cancelled")
                              and manager._pending_storage is None, qapp=qapp, timeout=40)
            assert manager.last_state == "done", manager.last_error
            result = manager.last_result
            fields = ("preparation_seconds", "alignment_seconds", "fusion_seconds",
                      "finalization_seconds", "dispatch_display_seconds")
            assert sum(result[f] for f in fields) == pytest.approx(result["elapsed_seconds"], abs=0.008)
            if method == "openfocus_b":
                assert result["registration_stage_seconds"] > 0
            else:
                assert result["alignment_reuse"] == "session" and result["registration_stage_seconds"] == 0
                assert trans.t("output_registration_reuse_session") in window.output_list.item(0).toolTip()
            assert result["method"] == method
    finally:
        _destroy_main_window(qapp, window)
