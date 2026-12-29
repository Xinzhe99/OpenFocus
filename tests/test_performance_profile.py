"""Opt-in performance profile: semantics, bounds, fusion, render, and classical CLI profiling."""
from ui.workers import render_process as _ui_rp
from collections import OrderedDict
import importlib.util
import json
import os
import subprocess
import sys
import threading
import time

import numpy as np
import pytest

from conftest import make_two_focus_stack
from core.multi_focus_fusion import MultiFocusFusion, _ai_effective_tiling, is_ai_fusion_available
from utils import performance_profile as pp
from utils.image_utils import imwrite_auto

WEIGHTS = "weights/stackmff_v3_final.onnx"
PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
_AI_MARK = pytest.mark.skipif(not is_ai_fusion_available(), reason="ONNX Runtime not installed")
_ORT_MARK = pytest.mark.skipif(importlib.util.find_spec('onnxruntime') is None,
                              reason="ONNX Runtime not installed")
_ISO_ENV = pytest.mark.usefixtures("isolated_process_env")


class _NanoClock:
    """Deterministic nanosecond clock for profile unit tests."""

    def __init__(self) -> None:
        self.now = 0

    def __call__(self) -> int:
        return self.now

    def advance(self, ms: float) -> None:
        self.now += int(ms * 1e6)


def _stack(count: int = 3, size: tuple[int, int] = (150, 110)) -> list[np.ndarray]:
    first, second = make_two_focus_stack(size)
    frames = [first, second]
    while len(frames) < count:
        frames.append(((first.astype(np.uint16) + second) // 2).astype(np.uint8))
    return frames


def _write_png_stack(directory, count: int = 3) -> list[np.ndarray]:
    directory.mkdir(exist_ok=True)
    frames = _stack(count=count)
    for idx, image in enumerate(frames):
        assert imwrite_auto(str(directory / f"f{idx}.png"), image)
    return frames


def _tiled_fuse(algorithm: str, profile, *, threads: int = 1, **kwargs):
    fusion = MultiFocusFusion(
        algorithm=algorithm, use_gpu=False, tile_enabled=True,
        tile_block_size=64, tile_overlap=16, tile_threshold=32, **kwargs,
    )
    with pp.active(profile):
        image = fusion.fuse(input_source=_stack(), img_resize=None, thread_count=threads,
                            **({"model_path": WEIGHTS} if algorithm == "stackmffv3" else {}))
        return image, fusion.fusion_details


def _render_worker(frames, **options):
    from ui.workers import RenderWorker
    return RenderWorker(
        frames, algorithm="stackmffv3", use_gpu=False, thread_count=1, exposure_match=False,
        tile_enabled=True, tile_block_size=64, tile_overlap=16, tile_threshold=32, **options,
    )


def _wait_worker(worker, qapp) -> None:
    from PyQt6.QtTest import QTest
    deadline = time.monotonic() + 60
    while worker.isRunning() and time.monotonic() < deadline:
        QTest.qWait(10)
    assert not worker.isRunning()
    worker.wait(1000)
    qapp.processEvents()


def _crash_child(*_args) -> None:
    os._exit(23)


@pytest.fixture
def scratch(tmp_path, monkeypatch, isolated_render_workers):
    from core import frame_storage
    directory = tmp_path / "scratch"
    directory.mkdir()
    monkeypatch.setattr(frame_storage, "_storage_directory", str(directory))
    return directory


def test_disabled_profile_is_a_shared_no_op():
    assert pp.current() is pp.NULL_PROFILE
    assert not pp.current().enabled
    first = pp.NULL_PROFILE.stage("a")
    assert first is pp.NULL_PROFILE.stage("b", resources=True)
    assert first is pp.NULL_PROFILE.tile(0, (0, 0, 1, 1), 2)
    with first:
        pass
    assert pp.NULL_PROFILE.session_lookup(("m", (1,), "CPU", 1), False) is None
    assert pp.NULL_PROFILE.cache_event("crop", "put", 10) is None


def test_activation_is_scoped_and_restored():
    profile = pp.PerformanceProfile()
    with pp.active(profile):
        assert pp.current() is profile
        inner = pp.PerformanceProfile()
        with pp.active(inner):
            assert pp.current() is inner
        assert pp.current() is profile
    assert pp.current() is pp.NULL_PROFILE


def test_nested_stages_report_inclusive_and_exclusive_time():
    clock = _NanoClock()
    profile = pp.PerformanceProfile(clock=clock, cpu_clock=clock)
    with profile.stage("render"):
        clock.advance(5)
        for _ in range(2):
            with profile.stage("tile"):
                clock.advance(10)
                with profile.stage("infer"):
                    clock.advance(30)
        clock.advance(5)
    stages = profile.report("completed")["stages"]
    assert (stages["render"]["total_ms"], stages["render"]["self_ms"], stages["render"]["parent"]) == (90, 10, None)
    assert stages["render/tile"] == {
        "count": 2, "total_ms": 80, "self_ms": 20, "mean_ms": 40, "min_ms": 40,
        "max_ms": 40, "order": 1, "parent": "render", "pct_of_parent": 88.89,
    }
    assert (stages["render/tile/infer"]["total_ms"], stages["render/tile/infer"]["pct_of_parent"]) == (60, 75.0)
    assert sum(item["self_ms"] for item in stages.values()) == stages["render"]["total_ms"]


def test_min_max_mean_and_optional_cpu_time():
    clock, cpu = _NanoClock(), _NanoClock()
    profile = pp.PerformanceProfile(clock=clock, cpu_clock=cpu)
    for ms in (1, 4, 7):
        with profile.stage("step", resources=True):
            clock.advance(ms)
            cpu.advance(ms * 3)
    with profile.stage("wall_only"):
        clock.advance(1)
    stages = profile.report("completed")["stages"]
    assert (stages["step"]["min_ms"], stages["step"]["max_ms"], stages["step"]["mean_ms"]) == (1, 7, 4)
    assert stages["step"]["process_cpu_ms"] == 36
    assert "process_cpu_ms" not in stages["wall_only"]


def test_major_stages_report_peak_memory_and_ignore_unreadable():
    peak = [100]
    profile = pp.PerformanceProfile(peak_rss=lambda: peak[0])
    with profile.stage("render", resources=True):
        with profile.stage("registration", resources=True):
            peak[0] = 400
        with profile.stage("fusion", resources=True):
            pass
        with profile.stage("detail"):
            peak[0] = 450
    report = profile.report("completed")
    stages = report["stages"]
    assert (stages["render/registration"]["peak_rss_growth_bytes"], stages["render/registration"]["peak_rss_bytes"]) == (300, 400)
    assert (stages["render/fusion"]["peak_rss_growth_bytes"], stages["render"]["peak_rss_growth_bytes"]) == (0, 350)
    assert "peak_rss_bytes" not in stages["render/detail"]
    assert report["render"]["peak_rss_bytes"] == 450
    assert "peak memory +300 B" in pp.summary(report)

    zero_profile = pp.PerformanceProfile(peak_rss=lambda: 0)
    with zero_profile.stage("render", resources=True):
        pass
    zero_report = zero_profile.report("completed")
    assert "peak_rss_bytes" not in zero_report["stages"]["render"]
    assert zero_report["render"]["peak_rss_bytes"] is None


def test_stage_order_follows_execution_not_names():
    clock = _NanoClock()
    profile = pp.PerformanceProfile(clock=clock, cpu_clock=clock)
    with profile.stage("render"):
        for name in ("registration", "fusion", "alignment_cache_save"):
            with profile.stage(name):
                clock.advance(1)
        with profile.stage("fusion"):
            clock.advance(1)
    report = profile.report("completed")
    ordered = sorted(report["stages"], key=lambda path: report["stages"][path]["order"])
    assert ordered == ["render", "render/registration", "render/fusion", "render/alignment_cache_save"]
    text = pp.summary(report)
    positions = [text.index(f"{name}: x") for name in ("registration", "fusion", "alignment_cache_save")]
    assert positions == sorted(positions)


def test_stages_from_other_threads_are_reported_as_concurrent():
    profile = pp.PerformanceProfile()
    with pp.active(profile), profile.stage("registration"):
        def decode():
            with pp.current().stage("source_decode"):
                pass
        threads = [threading.Thread(target=decode) for _ in range(4)]
        for thread in threads:
            thread.start()
        for thread in threads:
            thread.join()
    report = profile.report("completed")
    decode = report["concurrent"]["source_decode"]
    assert decode["count"] == 4 and decode["max_ms"] <= decode["total_ms"]
    assert set(report["stages"]) == {"registration"}


def test_exception_and_bookkeeping_failure_isolation(monkeypatch):
    profile = pp.PerformanceProfile()
    error = RuntimeError("original")
    with pytest.raises(RuntimeError) as raised:
        with profile.stage("fusion"):
            with profile.stage("tile"):
                raise error
    assert raised.value is error
    report = profile.report("failed")
    assert report["outcome"] == "failed" and report["stages"]["fusion/tile"]["count"] == 1

    broken = pp.PerformanceProfile()
    monkeypatch.setattr(broken, "_record", lambda *args: 1 / 0)
    with broken.stage("render"):
        pass
    assert broken.errors == 1 and broken.report("completed")["profiler_errors"] == 1


def test_memory_is_bounded_for_many_tiles_and_slowest_keeps_breakdown():
    clock = _NanoClock()
    profile = pp.PerformanceProfile(clock=clock, cpu_clock=clock)
    coords = [(x, 0, x + 8, 8) for x in range(0, 80000, 8)]
    profile.tiling(height=8, width=80000, coords=coords, overlap_requested=0, overlap_effective=0, block_effective=8)
    for index, coord in enumerate(coords):
        with profile.tile(index, coord, 3):
            with profile.stage("runner"):
                clock.advance(1 + index % 97)
    report = profile.report("completed")
    assert len(coords) == 10000 and len(report["slowest_tiles"]) == pp.SLOWEST_TILES
    assert all(tile["total_ms"] == 97 for tile in report["slowest_tiles"])
    assert report["tiling"]["count"] == 10000 and len(report["tiling"]["coords"]) == pp.MAX_TILE_COORDS
    assert report["tiling"]["coords_truncated"] is True and report["stages"]["tile"]["count"] == 10000
    assert len(pp.dumps(report)) < 64 * 1024
    assert "coords" not in pp.compact(report)["tiling"] and "coords" in report["tiling"]

    detail_clock = _NanoClock()
    detail_prof = pp.PerformanceProfile(clock=detail_clock, cpu_clock=detail_clock)
    with detail_prof.tile(0, (0, 0, 4, 2), 5):
        with detail_prof.stage("runner"):
            detail_clock.advance(2)
            with detail_prof.stage("session.acquire"):
                detail_prof.session_lookup(("m.onnx", (5, 64, 64), "CPU", 2), False)
                detail_clock.advance(3)
    tile = detail_prof.report("completed")["slowest_tiles"][0]
    assert tile["coords"] == [0, 0, 4, 2]
    assert (tile["width"], tile["height"], tile["frames"], tile["sessions_created"]) == (4, 2, 5, 1)
    assert tile["stages_self_ms"] == {"runner": 2, "session.acquire": 3}


def test_report_serialization_is_stable_and_versioned():
    def build():
        clock = _NanoClock()
        profile = pp.PerformanceProfile(clock=clock, cpu_clock=clock)
        profile.add("threads", "session_intra_op", 4)
        profile.add("threads", "session_intra_op", 2)
        profile.set("render", frames=3)
        with profile.stage("b"):
            clock.advance(1)
        with profile.stage("a"):
            clock.advance(2)
        report = profile.report("completed")
        report["render"].pop("peak_rss_bytes")
        return report

    first, second = build(), build()
    assert pp.dumps(first) == pp.dumps(second)
    decoded = json.loads(pp.dumps(first))
    assert decoded["schema_version"] == pp.SCHEMA_VERSION
    assert decoded["threads"]["session_intra_op"] == [2, 4]
    assert list(decoded["stages"]) == ["a", "b"]


def test_session_miss_reasons_and_cache_counters():
    profile = pp.PerformanceProfile()
    a, b, c = ("m.onnx", (82, 448, 448), "CPU", 2), ("m.onnx", (82, 384, 384), "CPU", 2), ("m.onnx", (82, 448, 384), "CPU", 2)
    a4 = ("m.onnx", (82, 448, 448), "CPU", 4)
    for args in [(a, False), (b, False), (a, True)]:
        profile.session_lookup(*args)
    profile.session_run(a)
    profile.session_evicted(a)
    profile.session_lookup(c, False)
    profile.session_lookup(a, False)
    profile.sessions_cleared([b])
    profile.session_lookup(b, False)
    profile.session_lookup(a4, False)
    sessions = profile.report("completed")["sessions"]
    assert (sessions["created"], sessions["hits"], sessions["evictions"], sessions["clears"]) == (6, 1, 1, 1)
    reasons = {(tuple(k["shape"]), k["threads"]): k["miss_reasons"] for k in sessions["keys"]}
    assert reasons[((82, 448, 448), 2)] == {"evicted": 1, "first_use": 1}
    assert reasons[((82, 384, 384), 2)] == {"cleared": 1, "new_shape": 1}
    assert reasons[((82, 448, 384), 2)] == {"new_shape": 1}
    assert reasons[((82, 448, 448), 4)] == {"new_key_same_shape": 1}
    assert {(tuple(k["shape"]), k["threads"]): k["runs"] for k in sessions["keys"]}[((82, 448, 448), 2)] == 1

    profile.cache_event("crop", "miss")
    profile.cache_event("crop", "put", 100, 2_000_000)
    profile.cache_event("source", "hit")
    profile.cache_state(retained_bytes=100)
    profile.cache_state(retained_bytes=50, degraded=True)
    cache = profile.report("completed")["cache"]
    assert cache["by_kind"]["crop"] == {
        "lookups": 1, "hits": 0, "misses": 1, "puts": 1, "bytes_written": 100, "put_ms": 2.0,
    }
    assert (cache["by_kind"]["source"]["hits"], cache["peak_retained_bytes"], cache["degraded_events"]) == (1, 100, 1)


def test_tiling_metadata_matches_real_grid_and_unpadded_fallback():
    block, _, coords = _ai_effective_tiling(82, 389, 1040, 778, 256, 1)
    profile = pp.PerformanceProfile()
    profile.tiling(
        height=1040, width=778, coords=coords, overlap_requested=256,
        overlap_effective=min(256, block // 2), block_effective=block, pad_alignment=64,
    )
    tiling = profile.report("completed")["tiling"]
    assert tiling["count"] == len(coords) == 20 and tiling["coords"] == [list(c) for c in coords]
    assert tiling["overlap_effective"] == 194
    clipped = sum((x1 - x0) * (y1 - y0) for x0, y0, x1, y1 in coords)
    padded = sum((-(-(x1 - x0) // 64) * 64) * (-(-(y1 - y0) // 64) * 64) for x0, y0, x1, y1 in coords)
    assert tiling["clipped_area_ratio"] == round(clipped / (1040 * 778), 4)
    assert tiling["padded_inference_area_ratio"] == round(padded / (1040 * 778), 4)
    assert tiling["redundancy"] == round(tiling["clipped_area_ratio"] - 1, 4)

    unpadded = pp.PerformanceProfile()
    unpadded.tiling(height=100, width=100, coords=[(0, 0, 60, 100), (40, 0, 100, 100)],
                    overlap_requested=20, overlap_effective=20, block_effective=60)
    ut = unpadded.report("completed")["tiling"]
    assert ut["clipped_area_ratio"] == 1.2
    assert ut["padded_inference_area_ratio"] is None and ut["pad_alignment"] is None


def test_summary_reads_ranks_and_tolerates_partial_reports():
    p1 = pp.PerformanceProfile()
    with p1.stage("render"):
        pass
    text1 = pp.summary(p1.report("cancelled"))
    assert "Outcome: cancelled" in text1 and "render" in text1 and pp.summary(None) == ""

    clock = _NanoClock()
    p2 = pp.PerformanceProfile(clock=clock, cpu_clock=clock)
    with p2.stage("render"):
        clock.advance(1000)
        with p2.stage("registration"):
            clock.advance(3000)
        with p2.stage("fusion"):
            clock.advance(2000)
            with p2.stage("session.run"):
                clock.advance(94_000)
    text2 = pp.summary(p2.report("completed"))
    ranking = text2.split("Where the time went")[1].split("Stages in execution order")[0]
    rows = [line.split()[-2] for line in ranking.splitlines()[1:] if line.strip()]
    assert rows == ["render/fusion/session.run", "render/registration", "render/fusion", "render"]
    assert "94.0%" in ranking and "1 min 34 s" in ranking and "wall time: 1 min 40 s" in text2

    partial = {
        "outcome": "failed", "wall_ms": 10.0,
        "stages": {"render/fusion": {"count": 1, "total_ms": 4.0, "self_ms": 4.0, "parent": "render"}},
        "concurrent": {"source_decode": {"count": 2, "total_ms": 3.0}},
    }
    text3 = pp.summary(partial)
    assert "fusion: x1 4.0 ms / 4.0 ms" in text3 and "source_decode: x2 3.0 ms" in text3


@_ORT_MARK
@pytest.mark.parametrize("mode", ["soft", "hard"])
@pytest.mark.parametrize("scale", [None, "dual"], ids=["default", "dual"])
def test_tiled_output_is_identical_and_geometry_matches_the_grid(mode, scale, monkeypatch):
    monkeypatch.setenv("OPENFOCUS_DISABLE_NATIVE_STACKMFF", "1")
    params = {"mode": mode, **({"inference_scale": scale} if scale is not None else {})}
    reference, details = _tiled_fuse("stackmffv3", pp.NULL_PROFILE, fusion_parameters=params)
    from fusion_methods._stackmff_focus_cache import clear_focus_cache
    clear_focus_cache()
    profile = pp.PerformanceProfile()
    profiled, profiled_details = _tiled_fuse("stackmffv3", profile, fusion_parameters=params)
    np.testing.assert_array_equal(profiled, reference)
    assert profiled.dtype == reference.dtype and details == profiled_details
    report = profile.report("completed")
    _, _, coords = _ai_effective_tiling(3, 64, 150, 110, 16, 1)
    assert details.input_size == (110, 150) and details.tile_grid == (64, 16, len(coords))
    assert dict(details.parameters) == {"mode": mode, "inference_scale": scale or "single", "smoothing": 0.0}
    assert report["tiling"]["count"] == len(coords) and report["tiling"]["coords"] == [list(c) for c in coords]
    assert (report["tiling"]["block_requested"], report["tiling"]["block_effective"]) == (64, 64)
    stages = report["stages"]
    assert stages["tiled/tile"]["count"] == len(coords)
    probs = "tiled/tile/runner/probabilities"
    for name in ("logits.full", "softmax.full", "logits.full/session.run"):
        assert stages[f"{probs}/{name}"]["count"] == len(coords)
    for name in ("resize.0.75", "logits.reduced", "softmax.reduced", "upsample_combine"):
        stage = stages.get(f"{probs}/{name}")
        assert (stage["count"] if stage else 0) == (len(coords) if scale == "dual" else 0)
    assert (f"{probs}/gaussian" in stages) == (mode == "soft")
    assert report["threads"]["plan_neural_tiles"] == [1]
    assert report["threads"]["plan_attention_inference"] == [1]
    assert report["threads"]["session_intra_op"] == [1]
    num_scales = 2 if scale == "dual" else 1
    assert report["sessions"]["hits"] + report["sessions"]["created"] == num_scales * len(coords)
    assert all(key["model"] == "stackmff_v3_final.onnx" for key in report["sessions"]["keys"])
    assert PROJECT_ROOT not in pp.dumps(report)


@_AI_MARK
@pytest.mark.parametrize("mode", ["soft", "hard"])
def test_full_frame_output_is_identical(mode):
    from fusion_methods.stackmffv3 import _stackmffv3_impl
    frames = _stack(size=(70, 90))
    reference = _stackmffv3_impl(frames, None, WEIGHTS, False, mode=mode, thread_count=1)
    profile = pp.PerformanceProfile()
    with pp.active(profile):
        profiled = _stackmffv3_impl(frames, None, WEIGHTS, False, mode=mode, thread_count=1)
    np.testing.assert_array_equal(profiled, reference)
    stages = profile.report("completed")["stages"]
    assert stages["stage_gray"]["count"] == 1 and stages["blend_tile"]["count"] == 1
    assert not any(path.startswith("tiled") for path in stages)


@_ORT_MARK
def test_session_cache_churn_is_attributed(monkeypatch):
    from fusion_methods import neural_runtime
    monkeypatch.setattr(neural_runtime, "_SESSIONS", OrderedDict())
    path = os.path.join(PROJECT_ROOT, WEIGHTS)
    profile = pp.PerformanceProfile()
    with pp.active(profile):
        for shape in [(2, 64, 64), (2, 64, 128), (2, 128, 64), (2, 64, 64), (2, 128, 64)]:
            neural_runtime._session(path, shape, "CPU", 1)
        neural_runtime._clear_sessions()
        neural_runtime._session(path, (2, 64, 64), "CPU", 1)
    sessions = profile.report("completed")["sessions"]
    reasons = {tuple(key["shape"]): key["miss_reasons"] for key in sessions["keys"]}
    assert reasons[(2, 64, 64)] == {"first_use": 1, "evicted": 1, "cleared": 1}
    assert reasons[(2, 64, 128)] == {"new_shape": 1} and reasons[(2, 128, 64)] == {"new_shape": 1}
    assert (sessions["created"], sessions["hits"], sessions["evictions"], sessions["clears"]) == (5, 1, 2, 1)
    assert sessions["construct_ms"] > 0 and sessions["hash_ms"] > 0


@_AI_MARK
def test_one_use_tile_regions_reuse_decodes_without_cache_writes(tmp_path, monkeypatch):
    from core import frame_storage
    from core.frame_resolution_cache import render_scope
    from core.source_frames import crop_frame, resolve_frame, resolve_region, scan_source
    monkeypatch.setattr(frame_storage, "_storage_directory", str(tmp_path))
    stack = _stack()
    frames = []
    for idx, image in enumerate(stack):
        path = tmp_path / f"f{idx}.png"
        assert imwrite_auto(str(path), image)
        frames.append(scan_source(str(path))[0])
    profile = pp.PerformanceProfile()
    with pp.active(profile), frame_storage.scratch_directory():
        frame_storage.select_scratch(1, [])
        with render_scope(frames):
            for x in (0, 40):
                for frame, image in zip(frames, stack):
                    region = resolve_region(frame, x, 0, 40, 30)
                    assert region.flags.owndata and region.flags.writeable
                    np.testing.assert_array_equal(region, image[:30, x:x + 40])
            retained = crop_frame(frames[0], 0, 0, 40, 30)
            for _ in range(2):
                np.testing.assert_array_equal(resolve_frame(retained), stack[0][:30, :40])
    cache = profile.report("completed")["cache"]["by_kind"]
    assert cache["source"]["puts"] == len(frames) and cache["source"]["hits"] == len(frames) + 1
    assert cache["crop"] == {
        "lookups": 2, "hits": 1, "misses": 1, "puts": 1,
        "bytes_written": 40 * 30 * 3, "put_ms": cache["crop"]["put_ms"],
    }


@_AI_MARK
def test_render_worker_keeps_report_and_logs_compact_event(monkeypatch):
    from core import workers
    events = []
    monkeypatch.setattr(workers, "log_action", lambda event, **details: events.append((event, details)))
    frames = _stack()
    reference, profiled = _render_worker(frames), _render_worker(frames, profile_performance=True)
    results = {}
    for name, worker in (("off", reference), ("on", profiled)):
        worker.finished_signal.connect(lambda *value, name=name: results.__setitem__(name, value))
        worker.run()
    np.testing.assert_array_equal(results["on"][1], results["off"][1])
    assert reference.performance_report is None
    report = profiled.performance_report
    assert report["outcome"] == "completed" and report["operation_id"]
    assert f"Finished: {report['finished_at']}" in pp.summary(report)
    assert report["threads"]["requested"] == 1 and report["render"]["algorithm"] == "stackmffv3"
    assert report["stages"]["render"]["peak_rss_bytes"] > 0
    assert report["render"]["output_shape"] == list(results["on"][1].shape)
    assert {"commit", "versions", "physical_cores", "automatic_threads"} <= set(report["runtime"])
    assert any("saving/encoding" in note for note in report["unmeasured"])
    assert "render/fusion/fuse/tiled/tile" in report["stages"]
    (_event, details), = [item for item in events if item[0] == "render.performance"]
    assert "coords" not in details["tiling"] and len(details["slowest_tiles"]) <= pp.SLOWEST_TILES
    json.dumps(details)


@_AI_MARK
def test_cancelled_and_failed_render_worker_reports(monkeypatch):
    cancelled = _render_worker(_stack(), profile_performance=True)
    cancel_errors = []
    cancelled.error_signal.connect(cancel_errors.append)
    cancelled.progress_signal.connect(lambda done, _total: setattr(cancelled, "is_cancelled", done >= 1))
    cancelled.run()
    assert cancel_errors == ["CANCELLED: render cancelled"]
    assert cancelled.performance_report["outcome"] == "cancelled"
    assert cancelled.performance_report["stages"]["render/fusion/fuse/tiled/tile"]["count"] >= 1

    failed = _render_worker(_stack(), profile_performance=True)
    monkeypatch.setattr(failed, "_run_fusion", lambda *args, **kwargs: (_ for _ in ()).throw(ValueError("original failure")))
    fail_errors = []
    failed.error_signal.connect(fail_errors.append)
    failed.run()
    assert fail_errors == ["original failure"] and failed.performance_report["outcome"] == "failed"


@_AI_MARK
def test_spawned_render_relays_report_and_crashed_child_drops_it(qapp, scratch, monkeypatch):
    pytest.importorskip("PyQt6")
    from core import render_process
    worker = _ui_rp.RenderProcessWorker(
        _stack(), algorithm="stackmffv3", use_gpu=False, thread_count=1, exposure_match=False,
        tile_enabled=True, tile_block_size=64, tile_overlap=16, tile_threshold=32, profile_performance=True,
    )
    results, errors = [], []
    worker.finished_signal.connect(lambda *value: results.append(value))
    worker.error_signal.connect(errors.append)
    worker.start()
    _wait_worker(worker, qapp)
    assert list((scratch.parent / "logs").glob("openfocus-*.log")) and not errors and results
    report = worker.performance_report
    assert report["outcome"] == "completed" and report["threads"]["requested"] == 1
    assert report["tiling"]["count"] == len(_ai_effective_tiling(3, 64, 150, 110, 16, 1)[2])

    monkeypatch.setattr(render_process, "_render_child", _crash_child)
    crashed = _ui_rp.RenderProcessWorker(
        _stack(), algorithm="stackmffv3", use_gpu=False, thread_count=1, profile_performance=True,
    )
    crash_errors = []
    crashed.error_signal.connect(crash_errors.append)
    crashed.start()
    _wait_worker(crashed, qapp)
    assert len(crash_errors) == 1 and "exit code 23" in crash_errors[0]
    assert crashed.performance_report is None


@_ISO_ENV
@pytest.mark.parametrize("algorithm", ["guided_filter", "dct"])
def test_tiled_classical_fusion_reports_geometry_and_pool_work(algorithm):
    reference, _ = _tiled_fuse(algorithm, pp.NULL_PROFILE, threads=2)
    profile = pp.PerformanceProfile()
    profiled, _ = _tiled_fuse(algorithm, profile, threads=2)
    np.testing.assert_array_equal(profiled, reference)
    report = profile.report("completed")
    tiling = report["tiling"]
    assert tiling["count"] == len(tiling["coords"]) > 1
    assert (tiling["block_requested"], tiling["overlap_requested"]) == (64, 16)
    assert tiling["clipped_area_ratio"] > 1 and tiling["padded_inference_area_ratio"] is None
    assert 1 <= report["threads"]["tile_workers"] <= 2
    for name in ("tile.crop", "tile.fuse"):
        assert report["concurrent"][name]["count"] == tiling["count"]
    stages = report["stages"]
    assert 1 <= stages["tiled/wait_for_tile"]["count"] <= tiling["count"]
    assert stages["tiled/accumulate"]["count"] == tiling["count"]
    assert stages["tiled/normalize"]["count"] == 1
    assert not any(path.endswith("tile.fuse") for path in stages)


@_ISO_ENV
def test_cli_profiles_classical_method_and_works_without_pyqt6(tmp_path):
    stack = tmp_path / "stack"
    _write_png_stack(stack)
    report = tmp_path / "reports" / "profile.json"
    result = subprocess.run(
        [sys.executable, os.path.join(PROJECT_ROOT, "main.py"), "--input", str(stack),
         "--output", str(tmp_path / "out.png"), "--experimental", "--method", "guided_filter", "--threads", "1",
         "--tile-size", "64", "--tile-overlap", "16", "--tile-threshold", "32",
         "--align", "ecc", "--profile-performance", str(report)],
        capture_output=True, text=True, cwd=PROJECT_ROOT, timeout=300,
    )
    assert result.returncode == 0, result.stderr
    written = json.loads(report.read_text(encoding="utf-8"))
    stages = written["stages"]
    assert written["render"]["algorithm"] == "guided_filter" and stages["render/fusion/tiled/normalize"]["count"] == 1
    assert stages["render"]["order"] < stages["render/registration"]["order"] < stages["render/fusion"]["order"]
    assert stages["render/registration/step.ecc"]["count"] == 1
    assert stages["render/registration/step.ecc/registration.estimate"]["count"] == 2
    assert stages["render/registration/step.ecc/registration.prepare"]["count"] == 3
    assert "Where the time went" in result.stderr

    headless_report = tmp_path / "profile.json"
    argv = ["--input", str(stack), "--output", str(tmp_path / "out_headless.png"), "--experimental",
            "--method", "guided_filter", "--threads", "1", "--log-level", "debug", "--profile-performance", str(headless_report)]
    code = f"import sys; sys.modules['PyQt6'] = None\nfrom core.cli import run_cli\nsys.exit(run_cli({argv!r}))\n"
    headless = subprocess.run(
        [sys.executable, "-c", code], capture_output=True, text=True, cwd=PROJECT_ROOT, timeout=300,
        env={**os.environ, "OPENFOCUS_LOG_DIR": str(tmp_path / "logs")},
    )
    assert headless.returncode == 0, headless.stderr
    assert "warning: --profile-performance" not in headless.stderr
    assert json.loads(headless_report.read_text(encoding="utf-8"))["runtime"]["automatic_threads"]["maximum"] >= 1
    assert "event=render_resources " in next((tmp_path / "logs").glob("openfocus-*.log")).read_text(encoding="utf-8")


@_ISO_ENV
@pytest.mark.parametrize("target", ["frame", "output", "depth"])
def test_cli_refuses_a_profile_file_that_is_an_input_or_another_output(tmp_path, capsys, target):
    from core.cli import EXIT_USAGE, run_cli
    stack = tmp_path / "stack"
    _write_png_stack(stack)
    output = tmp_path / "out.png"
    destination = {"frame": stack / "f1.png", "output": output, "depth": tmp_path / "out_depth.png"}[target]
    before = (stack / "f1.png").read_bytes()
    code = run_cli(["--input", str(stack), "--output", str(output), "--experimental", "--method", "dct",
                    "--threads", "1", "--depth-map", "--profile-performance", str(destination)])
    assert code == EXIT_USAGE
    message = capsys.readouterr().err
    assert "--profile-performance" in message
    assert ("overwrite an input image" in message) == (target == "frame")
    assert (stack / "f1.png").read_bytes() == before and not output.exists()
