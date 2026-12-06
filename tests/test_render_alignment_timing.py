"""Regression tests for alignment vs fusion timing across fresh, cached, and streaming renders."""
from __future__ import annotations

import threading
import time
from types import SimpleNamespace

import cv2
import numpy as np
import pytest

from core import openfocus_alignment, registration, source_frames, workers
from core.render_context import RegistrationDetails, RegistrationDispatch
from locales import trans
from utils import align_cache


def _textured_stack(tmp_path, count: int = 3, shape=(96, 128)):
    """Create a small shifted textured stack backed by real files on disk."""
    rng = np.random.default_rng(20261127)
    h, w = shape
    base = rng.integers(30, 225, (h, w, 3), dtype=np.uint8)
    cv2.circle(base, (w // 3, h // 2), 18, (240, 60, 40), -1)
    cv2.rectangle(base, (w // 2, h // 4), (w // 2 + 28, h // 4 + 28), (40, 220, 90), -1)
    cv2.putText(base, "OF", (w // 4, h - 18), cv2.FONT_HERSHEY_SIMPLEX, 0.9, (255, 255, 255), 2)

    paths = []
    sources = []
    for i in range(count):
        shifted = np.roll(np.roll(base, i * 2, axis=1), i, axis=0)
        path = tmp_path / f"frame_{i:02d}.png"
        assert cv2.imwrite(str(path), shifted)
        paths.append(path)
        sources.extend(source_frames.scan_source(str(path)))
    return sources, [p.name for p in paths]


def test_deferred_alignment_timer_handles_concurrency_nesting_and_errors():
    """Concurrent threads measure wall-clock union; nesting and errors never double-count or leak."""
    # 1. Nested calls on one thread must not double-count.
    with registration.deferred_alignment_timer() as timer:
        t0 = time.monotonic()
        with registration.measure_deferred_alignment():
            time.sleep(0.03)
            with registration.measure_deferred_alignment():
                time.sleep(0.03)
        wall = time.monotonic() - t0
    assert timer.warps == 2
    assert 0.04 <= timer.elapsed <= wall + 0.015

    # 2. Overlapping threads measure wall-clock union, never exceeding elapsed wall time.
    barrier = threading.Barrier(3)
    worker_times = []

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
    assert timer.warps == 3
    assert 0.12 <= timer.elapsed <= wall + 0.015
    assert timer.elapsed < sum(worker_times) * 0.85  # Must measure union, not thread sum

    # 3. Exceptions inside measure_deferred_alignment must release active depth cleanly.
    with registration.deferred_alignment_timer() as timer:
        with pytest.raises(RuntimeError, match="boom"):
            with registration.measure_deferred_alignment():
                time.sleep(0.02)
                raise RuntimeError("boom")
        after_exc = timer.elapsed
        time.sleep(0.03)
        assert timer.elapsed == pytest.approx(after_exc, abs=1e-6)


@pytest.mark.parametrize("algorithm", ["openfocus_b", "openfocus_a"])
@pytest.mark.parametrize("alignment", ["ecc", "openfocus"])
def test_fresh_and_cached_plan_timing_attributes_deferred_warps_to_alignment(
    tmp_path, monkeypatch, algorithm, alignment
):
    """Both fresh deferred runs and disk_plan cache replays charge warp time to alignment_time, not fusion_time."""
    sources, names = _textured_stack(tmp_path, count=3)
    cache_dir = tmp_path / "align_cache"
    monkeypatch.setattr(align_cache, "cache_dir", lambda: str(cache_dir))

    warp_sleep = 0.04
    warp_calls = []

    if alignment == "ecc":
        orig_apply = registration.PerspectiveWarp._apply_to_image

        def slow_apply(self, image, *args, **kwargs):
            warp_calls.append("perspective")
            time.sleep(warp_sleep)
            return orig_apply(self, image, *args, **kwargs)

        monkeypatch.setattr(registration.PerspectiveWarp, "_apply_to_image", slow_apply)
    else:
        orig_warp = openfocus_alignment._warp_alignment
        orig_region = openfocus_alignment._apply_alignment_region_resolved

        def slow_warp(image, f8, should_cancel, *args, **kwargs):
            warp_calls.append("openfocus_full")
            time.sleep(warp_sleep)
            return orig_warp(image, f8, should_cancel, *args, **kwargs)

        def slow_region(*args, **kwargs):
            warp_calls.append("openfocus_region")
            time.sleep(warp_sleep)
            return orig_region(*args, **kwargs)

        monkeypatch.setattr(openfocus_alignment, "_warp_alignment", slow_warp)
        monkeypatch.setattr(
            openfocus_alignment, "_apply_alignment_region_resolved", slow_region
        )

    request = {
        "mode": "load",
        "save": True,
        "folder": str(tmp_path),
        "filenames": names,
        "identity": {"source_revision": 1},
    }

    def run_render():
        worker = workers.RenderWorker(
            sources,
            algorithm=algorithm,
            alignment=alignment,
            tile_enabled=False,
            thread_count=1,
            exposure_match=False,
            use_gpu=False,
            disk_cache=request,
        )
        results = []
        errors = []
        worker.finished_signal.connect(lambda *args: results.append(args))
        worker.error_signal.connect(errors.append)
        t0 = time.monotonic()
        worker.run()
        wall = time.monotonic() - t0
        assert not errors, f"Render failed: {errors}"
        assert len(results) == 1
        return worker, results[0], wall

    # 1. Cold run: estimates transforms AND executes deferred warps during fusion.
    warp_calls.clear()
    cold_worker, cold_out, cold_wall = run_render()
    _cold_frames, cold_fused, cold_reg, cold_align_s, cold_fuse_s, _cold_dev = cold_out
    assert cold_reg is True
    assert cold_worker.alignment_computed and not cold_worker.alignment_reused
    assert len(warp_calls) >= len(sources)
    expected_min_warp = warp_sleep * len(sources) * 0.75
    assert cold_align_s >= expected_min_warp
    assert cold_align_s + cold_fuse_s <= cold_wall + 0.05

    # 2. Warm run: hits cached transform plan (disk_plan) and replays deferred warps.
    def forbid_estimation(*args, **kwargs):
        raise AssertionError("Warm disk_plan render must not re-run transform estimation")

    monkeypatch.setattr(registration.ImageRegistration, "process", forbid_estimation)
    warp_calls.clear()
    warm_worker, warm_out, warm_wall = run_render()
    _warm_frames, warm_fused, warm_reg, warm_align_s, warm_fuse_s, _warm_dev = warm_out
    assert warm_reg is True
    assert warm_worker.alignment_reused and not warm_worker.alignment_computed
    assert warm_worker.registration_details.reuse == "disk_plan"
    assert len(warp_calls) >= len(sources)
    assert warm_align_s >= expected_min_warp
    # Fusion time must NOT include the deferred warp time.
    assert warm_fuse_s <= warm_wall - expected_min_warp + 0.05
    assert warm_align_s + warm_fuse_s <= warm_wall + 0.05
    np.testing.assert_array_equal(warm_fused, cold_fused)


def test_session_reuse_timing_distinguishes_retained_pixels_from_deferred_warps(tmp_path, monkeypatch):
    """Session reuse reports 0.0s when pixels are already materialized, and >0s when deferred warps execute."""
    from core.algorithms import desktop_registration_parameters

    sources, _names = _textured_stack(tmp_path, count=2)
    reg = registration.ImageRegistration(method="ecc", accelerate_ecc=False, defer_warps=True)
    deferred_frames = reg.process(sources, thread_count=1)
    materialized_frames = [source_frames.resolve_frame(f).copy() for f in deferred_frames]
    align_opts = (("ecc",), desktop_registration_parameters("ecc", None))

    warp_sleep = 0.04
    orig_apply = registration.PerspectiveWarp._apply_to_image

    def slow_apply(self, image, *args, **kwargs):
        time.sleep(warp_sleep)
        return orig_apply(self, image, *args, **kwargs)

    monkeypatch.setattr(registration.PerspectiveWarp, "_apply_to_image", slow_apply)

    def run_session_reuse(aligned_input, algorithm):
        worker = workers.RenderWorker(
            sources,
            aligned_images=aligned_input,
            is_images_aligned=True,
            last_alignment_options=align_opts,
            algorithm=algorithm,
            alignment="ecc",
            tile_enabled=False,
            thread_count=1,
            exposure_match=False,
            use_gpu=False,
        )
        results, errors = [], []
        worker.finished_signal.connect(lambda *args: results.append(args))
        worker.error_signal.connect(errors.append)
        t0 = time.monotonic()
        worker.run()
        wall = time.monotonic() - t0
        assert not errors and len(results) == 1
        assert worker.alignment_reused and not worker.alignment_computed
        return results[0], wall

    # Case A: Already materialized pixels -> zero warps executed -> alignment_time == 0.0.
    out_mat, _ = run_session_reuse(materialized_frames, "openfocus_a")
    assert out_mat[3] == 0.0

    # Case B: Deferred session frames consumed by streaming fusion -> warp time charged to alignment_time.
    out_lazy, wall_lazy = run_session_reuse(deferred_frames, "openfocus_a")
    assert out_lazy[3] >= warp_sleep * len(sources) * 0.75
    assert out_lazy[3] + out_lazy[4] <= wall_lazy + 0.05

    # Case C: Deferred session frames materialized for non-streaming fusion -> warp time charged to alignment_time.
    out_mat_deferred, wall_mat = run_session_reuse(deferred_frames, "guided_filter")
    assert out_mat_deferred[3] >= warp_sleep * len(sources) * 0.75
    assert out_mat_deferred[3] + out_mat_deferred[4] <= wall_mat + 0.05


def test_warp_region_timing_excludes_source_decode(tmp_path, monkeypatch):
    """Region-direct deferred warps charge only the warp itself, not source decoding from disk."""
    sources, _names = _textured_stack(tmp_path, count=2)
    reg = registration.ImageRegistration(method="ecc", accelerate_ecc=False, defer_warps=True)
    deferred = reg.process(sources, thread_count=1)
    target = deferred[1]
    assert isinstance(target, source_frames.ProcessedFrame)
    assert isinstance(target.processor, registration.PerspectiveWarp)

    # Warm up any one-time native/JIT kernel compilation before measuring.
    target.processor.warp_region(target.source, 4, 4, 32, 32)

    orig_full_res = source_frames.SourceFrame.full_resolution

    def slow_decode(self, *args, **kwargs):
        time.sleep(0.06)
        return orig_full_res(self, *args, **kwargs)

    orig_cv_warp = registration.PerspectiveWarp._run_cv_warp

    def slow_warp(self, *args, **kwargs):
        time.sleep(0.03)
        return orig_cv_warp(self, *args, **kwargs)

    monkeypatch.setattr(source_frames.SourceFrame, "full_resolution", slow_decode)
    monkeypatch.setattr(registration.PerspectiveWarp, "_run_cv_warp", slow_warp)
    source_frames.SOURCE_CACHE.clear()

    with registration.deferred_alignment_timer() as timer:
        t0 = time.monotonic()
        patch = target.processor.warp_region(target.source, 4, 4, 32, 32)
        total = time.monotonic() - t0
    assert patch.shape == (32, 32, 3)
    assert total >= 0.08
    # Warp timer must capture the 0.03s warp without swallowing the 0.06s source decode.
    assert timer.elapsed >= 0.02
    assert total - timer.elapsed >= 0.045


@pytest.mark.parametrize(
    "lang,expected_align,expected_zero,expected_reuse,expected_fuse",
    [
        (
            "en",
            "Alignment Time: 18.42s",
            "Alignment Time: 0.00s",
            "Registration: reused cached transforms (applied on OpenCL: Test GPU)",
            "Fusion Time: 52.72s",
        ),
        (
            "zh",
            "配准耗时: 18.42s",
            "配准耗时: 0.00s",
            "配准: 复用缓存变换（由 OpenCL: Test GPU 应用）",
            "融合耗时: 52.72s",
        ),
    ],
)
def test_cached_transform_tooltip_and_log_show_nonzero_alignment_time(
    qapp, monkeypatch, lang, expected_align, expected_zero, expected_reuse, expected_fuse
):
    """Reused cached transforms (disk_plan) display their actual apply time instead of hardcoded 0.00s."""
    from PyQt6.QtWidgets import QApplication, QLabel
    from controllers.output_manager import OutputManager
    from tests.test_gui_units import _patched_render_manager, _render_window
    from utils import logging_setup, recovery

    monkeypatch.setattr(trans, "current_lang", lang)
    monkeypatch.setattr(recovery, "write_snapshot", lambda _w: None)
    monkeypatch.setattr(QApplication, "alert", lambda *_a, **_k: None)
    frames = [np.full((48, 64, 3), i * 50, np.uint8) for i in range(2)]
    window = _render_window(frames)
    window.output_label = QLabel()
    window.fusion_results = []
    window.output_manager = OutputManager(window)
    window.output_manager.display_specific_fusion_result = lambda _img: True
    window.export_manager = SimpleNamespace(
        generate_default_filename=lambda fusion_method=None: "result.png"
    )
    window.set_alignment_method("ecc")
    window.set_fusion_method("openfocus_b")
    manager, _ = _patched_render_manager(monkeypatch, window)

    logged_actions = []
    monkeypatch.setattr(
        logging_setup,
        "log_action",
        lambda event, **details: logged_actions.append((event, details)),
    )

    assert manager.start_render() == "started"
    dispatch = (RegistrationDispatch("ecc", "CPU", "OpenCL: Test GPU"),)
    manager.worker.alignment_reused = True
    manager.worker.registration_details = RegistrationDetails(
        dispatch, "disk_plan", "OpenCL: Test GPU"
    )
    fused = np.full((48, 64, 3), 120, np.uint8)
    manager.on_render_finished(frames, fused, True, 18.42, 52.72, "OpenCL: Test GPU")

    assert manager.last_state == "done"
    assert manager.last_result["alignment_seconds"] == pytest.approx(18.42, abs=1e-3)
    assert manager.last_result["fusion_seconds"] == pytest.approx(52.72, abs=1e-3)
    record = window.output_manager.record_for_row(0)
    assert record.elapsed_seconds == pytest.approx(manager.last_result['elapsed_seconds'], abs=0.001)
    assert trans.t('info_total_time').format(record.elapsed_seconds) in window.lbl_result_info.text()

    tooltip = window.output_list.item(0).toolTip()
    assert expected_align in tooltip
    assert expected_zero not in tooltip
    assert expected_reuse in tooltip
    assert expected_fuse in tooltip

    finished_events = [d for e, d in logged_actions if e == "render_finished"]
    assert finished_events
    assert finished_events[-1]["alignment_seconds"] == pytest.approx(18.42, abs=0.01)
    assert finished_events[-1]["fusion_seconds"] == pytest.approx(52.72, abs=0.01)


def test_session_reuses_scale_relaxed_ecc_with_diagnostics_for_fusion_only(qapp, monkeypatch):
    from PyQt6.QtWidgets import QApplication, QLabel
    from controllers.output_manager import OutputManager
    from tests.test_gui_units import _patched_render_manager, _render_window
    from utils import recovery

    monkeypatch.setattr(recovery, 'write_snapshot', lambda _window: None)
    monkeypatch.setattr(QApplication, 'alert', lambda *_args: None)
    frames = [np.full((48, 64, 3), level, np.uint8) for level in (60, 140)]
    window = _render_window(frames)
    window.output_label = QLabel()
    window.fusion_results = []
    window.output_manager = OutputManager(window)
    window.output_manager.display_specific_fusion_result = lambda _image: True
    window.export_manager = SimpleNamespace(generate_default_filename=lambda **_kwargs: 'result.png')
    window.set_alignment_method('ecc')
    window.set_fusion_method('openfocus_b')
    manager, _ = _patched_render_manager(monkeypatch, window)

    recovery_entry = dict(method='ecc', status='aligned', scale_limit_relaxed=True, frame_index=1)
    assert manager.start_render() == 'started'
    manager.worker.alignment_report = [recovery_entry]
    manager.on_render_finished(frames, frames[0].copy(), True, 1.0, .1, 'CPU')
    assert manager.last_state == 'done'

    assert manager.start_render() == 'started'
    assert manager._render_context['aligned']
    assert manager.worker.args[1] is window.aligned_images
    manager.worker.alignment_reused = True
    manager.on_render_finished(frames, frames[0].copy(), True, 0.0, .1, 'CPU')
    assert manager.last_result['alignment_reuse'] == 'session'
    assert manager.alignment_diagnostics[0] == [recovery_entry]

    window.set_fusion_method('none')
    assert manager.start_render() == 'started'
    assert not manager._render_context['aligned']
    assert manager.worker.kwargs['alignment'] == 'ecc'
    manager.on_render_error('CANCELLED: test finished')


def test_pipelined_deferred_alignment_preserves_overlapped_fusion_time():
    """Overlapped background producer warps must not erase consumer fusion time."""
    from concurrent.futures import ThreadPoolExecutor, wait as wait_futures
    from fusion_methods.openfocus_ab import _ordered_frame_results

    # 1. Consumer-bound overlapped pipeline: consumer spends 0.05s per frame while
    # background producers run 0.02s decode + 0.04s warp concurrently.
    count = 8
    consumer_per_frame = 0.05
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
                futures = [pool.submit(wrapped, i) for i in range(count)]
                for fut in futures:
                    while not fut.done():
                        with pipeline.wait_scope():
                            wait_futures((fut,), timeout=0.02)
                    fut.result()
                    time.sleep(consumer_per_frame)
        raw_wall = time.monotonic() - t0
    fusion_time = raw_wall - timer.elapsed
    assert timer.warps == count
    assert timer.elapsed < raw_wall
    assert fusion_time >= count * consumer_per_frame * 0.70

    # 2. Producer-bound pipeline with 0s consumer compute and mixed decode + warp:
    # alignment attribution captures only the warp share of blocking wait time.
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
                futures = [pool.submit(wrapped, i) for i in range(4)]
                for fut in futures:
                    while not fut.done():
                        with pipeline.wait_scope():
                            wait_futures((fut,), timeout=0.02)
                    fut.result()
        wall_pb = time.monotonic() - t0
    assert timer_pb.warps == 4
    assert 0.35 * wall_pb <= timer_pb.elapsed <= 0.85 * wall_pb

    # 3. End-to-end _ordered_frame_results(..., workers=2) preserves overlapped consumer time.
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
    assert seen == [(i, i) for i in range(6)]
    assert timer_ord.warps == 6
    assert (wall_ord - timer_ord.elapsed) >= 6 * 0.04 * 0.70


def test_desktop_reuses_ecc_after_switching_fusion_with_defect_repair(qapp, tmp_path, monkeypatch):
    from tests.test_control_channel import _destroy_main_window, _new_main_window, wait_until

    _textured_stack(tmp_path, count=3)
    window = _new_main_window(qapp, tmp_path, monkeypatch, use_gpu=False)
    monkeypatch.setattr(trans, 'current_lang', 'en')
    try:
        window.source_manager._start_load_worker(folder=str(tmp_path), non_interactive=True)
        assert wait_until(lambda: len(window.raw_images) == 3
                          and window.source_manager._load_worker is None, timeout=15)
        window.set_alignment_method('ecc')
        window.chk_auto_defect_repair.setChecked(True)
        manager = window.render_manager
        for method in ('openfocus_b', 'openfocus_a'):
            window.set_fusion_method(method)
            status = manager.start_render(interactive=False, confirmed=True)
            assert status in ('started', 'preflight'), status
            assert wait_until(lambda: manager.last_state in ('done', 'error', 'discarded', 'cancelled')
                              and manager._pending_storage is None, timeout=40)
            assert manager.last_state == 'done', manager.last_error
            result = manager.last_result
            fields = ('preparation_seconds', 'alignment_seconds', 'fusion_seconds',
                      'finalization_seconds', 'dispatch_display_seconds')
            assert sum(result[field] for field in fields) == pytest.approx(result['elapsed_seconds'], abs=.008)
            if method == 'openfocus_b':
                assert result['registration_stage_seconds'] > 0
            else:
                assert result['alignment_reuse'] == 'session'
                assert result['registration_stage_seconds'] == 0
                tooltip = window.output_list.item(0).toolTip()
                assert trans.t('output_registration_reuse_session') in tooltip
            assert result['method'] == method
    finally:
        _destroy_main_window(qapp, window)
