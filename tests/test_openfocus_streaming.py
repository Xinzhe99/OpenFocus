"""Bounded streaming, row execution, GPU parity, admission, and producer lifecycle tests."""
from ui import workers as _ui_workers
from collections import Counter
from contextlib import contextmanager
from contextvars import ContextVar
from dataclasses import replace
import gc
import os
from pathlib import Path
import subprocess
import sys
import textwrap
import threading
import time
from types import SimpleNamespace
import weakref

import cv2
import numpy as np
import pytest

from core import frame_storage, resource_policy, source_frames
from core.image_loader import ImageStackLoader
from core.multi_focus_fusion import MultiFocusFusion
from core.registration import RegistrationCancelled
from fusion_methods import _openfocus_execution as execution
from fusion_methods import _frame_prefetch, _openfocus_gpu, _openfocus_gpu_c, openfocus_a, openfocus_ab, openfocus_bc, openfocus_depth
from fusion_methods._openfocus_execution import execution_job
from fusion_methods.openfocus_bc import openfocus_c_impl

MiB, GiB = 1024 * 1024, 1024 * 1024 * 1024
_CONTEXT_VAR = ContextVar("openfocus_gpu_deep_test_var", default="unset")


def _source(tmp_path: Path, name: str, value: int, dtype=np.uint16, alpha: bool = False):
    image = np.full((12, 16, 4 if alpha else 3), value, dtype)
    if alpha:
        image[:, :, 3] = 0
        image[2:10, 3:13, 3] = np.iinfo(dtype).max
    ok, encoded = cv2.imencode(".png", image)
    assert ok
    path = tmp_path / name
    encoded.tofile(str(path))
    return source_frames.scan_source(str(path), header_only=True)[0], image


def _original_source(frame):
    while isinstance(frame, source_frames.ProcessedFrame):
        frame = frame.source
    return frame


def _forbidden(msg: str):
    return lambda *a, **k: pytest.fail(msg)


def _require_gpu():
    if not _openfocus_gpu.gpu_available():
        pytest.skip("PyOpenCL GPU device not available")
    return _openfocus_gpu.probe_device_name()


def _checker_stack(rng, count: int, height: int, width: int, channels: int, dtype):
    hi = 256 if dtype == np.uint8 else 65536
    base = rng.integers(0, hi, size=(count, height, width, channels), dtype=dtype)
    checker = ((np.arange(height)[:, None] + np.arange(width)[None, :]) & 1).astype(np.int32)
    band_h = max(1, height // count)
    for idx in range(count):
        y0 = (idx * band_h) % height
        y1 = min(height, y0 + max(4, band_h))
        mod = checker[y0:y1, :, None] * (140 if dtype == np.uint8 else 36000) + (40 if dtype == np.uint8 else 8000)
        base[idx, y0:y1] = np.clip((base[idx, y0:y1].astype(np.int32) // 4) + mod, 0, hi - 1).astype(dtype)
    return [base[i] for i in range(count)]


def _stack(dtype, height: int = 513, width: int = 515):
    rng = np.random.default_rng(5306)
    hi = 256 if dtype == np.uint8 else 65536
    first = rng.integers(0, hi, (height, width, 3), dtype=dtype)
    return [first, first.copy(), rng.integers(0, hi, first.shape, dtype=dtype)]


@pytest.fixture
def resources(monkeypatch):
    from core import multi_focus_fusion
    snap = resource_policy.ResourceSnapshot(
        available_ram=4 * GiB, total_ram=8 * GiB, physical_cores=4, logical_cpus=8, cpu_limit=4, physical_cores_known=True,
    )
    monkeypatch.setattr(resource_policy, "probe_resources", lambda *a, **k: snap)
    monkeypatch.setattr(multi_focus_fusion, "memory_budget_bytes", lambda: 512 * MiB)
    monkeypatch.setattr(source_frames, "SOURCE_CACHE", source_frames.FrameCache(0))
    return snap


def test_collect_exposure_and_transparent_lazy_sources(tmp_path, monkeypatch):
    from core import image_loader
    first, _ = _source(tmp_path, "原图8.png", 73, np.uint8)
    last, _ = _source(tmp_path, "原图16.png", 19001)
    calls, decode = [], image_loader.decode_image
    monkeypatch.setattr(image_loader, "decode_image", lambda path, **kw: (calls.append(path), decode(path, **kw))[1])
    assert openfocus_ab._collect_images([first, last], normalize=False) == [first, last] and calls == []
    matched = source_frames.match_exposure_frames([first, last])
    assert calls == [first.path] and [f.dtype for f in matched] == [np.uint8, np.uint16]
    assert matched[0].source is first and matched[1].source is last
    initial = source_frames.resolve_frame(matched[1]).copy()
    np.testing.assert_array_equal(source_frames.resolve_frame(matched[1]), initial)
    assert calls == [first.path, last.path]
    monkeypatch.setattr(source_frames, "_fingerprint", lambda path: (0, 0))
    with pytest.raises(OSError, match="Source changed"):
        source_frames.resolve_frame(matched[0])

    low, high = np.full((8, 9, 3), 64, np.uint8), np.full((8, 9, 3), 40000, np.uint16)
    low.flags.writeable = high.flags.writeable = False
    gain_frames = source_frames.match_exposure_frames([low, high])
    adjusted = source_frames.resolve_frame(gain_frames[1])
    assert adjusted.dtype == np.uint16 and np.all(adjusted < high) and not np.shares_memory(adjusted, high)
    assert np.all(low == 64) and np.all(high == 40000) and source_frames.resolve_frame(gain_frames[0]).dtype == np.uint8

    t1, pixels = _source(tmp_path, "透明1.png", 17000, alpha=True)
    t2, _ = _source(tmp_path, "透明2.png", 21000, alpha=True)
    cropped, region = source_frames.crop_transparent_frames([t1, t2])
    assert all(isinstance(f, source_frames.ProcessedFrame) for f in cropped)
    assert cropped[0].source is t1 and cropped[1].source is t2
    assert cropped[0].dtype == np.uint16 and cropped[0].shape == (8, 10, 3) and region[:2] == (pixels.shape, pixels.dtype)
    np.testing.assert_array_equal(source_frames.resolve_frame(cropped[0]), pixels[2:10, 3:13, :3])
    wrong = pixels.copy()
    wrong[2, 3, 3] = 0
    with pytest.raises(ValueError, match="alpha masks"):
        source_frames.crop_transparent_frames([t1, wrong])


def test_ordered_producers_overlap_lazy_resolution_and_join_on_cancel():
    second_started, release_second, second_finished, cancelled = (threading.Event() for _ in range(4))
    admitted = []

    def prepare(index):
        def process(image):
            admitted.append(index)
            if index == 0:
                assert second_started.wait(5)
            elif index == 1:
                second_started.set()
                try:
                    assert release_second.wait(5)
                finally:
                    second_finished.set()
            return image.copy()
        return process

    frames = [source_frames.process_frame(np.full((8, 9, 3), i, np.uint8), prepare(i)) for i in range(5)]

    def produce(index, should_cancel):
        openfocus_ab._check_cancel(should_cancel)
        image = source_frames.resolve_frame(frames[index])
        openfocus_ab._check_cancel(should_cancel)
        return image

    results = openfocus_ab._ordered_frame_results(len(frames), produce, 2, cancelled.is_set)
    index, image = next(results)
    assert index == 0 and np.all(image == 0)
    cancelled.set()
    exited, failures = threading.Event(), []

    def cancel_consumer():
        try:
            next(results)
        except RegistrationCancelled:
            failures.append("cancelled")
        finally:
            exited.set()

    consumer = threading.Thread(target=cancel_consumer)
    consumer.start()
    try:
        assert not exited.wait(0.05) and not second_finished.is_set()
    finally:
        release_second.set()
        consumer.join(5)
    assert not consumer.is_alive() and failures == ["cancelled"] and second_finished.is_set() and sorted(admitted) == [0, 1]


@pytest.mark.parametrize("ceiling", ["available_ram", "shared_limit"])
def test_transient_ram_cap_counts_views_and_disk_fallback(tmp_path, monkeypatch, ceiling):
    gc.collect()
    baseline = frame_storage._ram_live_bytes
    monkeypatch.setattr(resource_policy, "probe_memory", lambda: SimpleNamespace(ram_known=True))
    monkeypatch.setattr(resource_policy, "ram_budget", lambda _s: (1024**4 if ceiling == "shared_limit" else 2 * (baseline + 32)))
    if ceiling == "shared_limit":
        monkeypatch.setattr(resource_policy, "FRAME_RAM_BUDGET_BYTES", baseline + 32)
    monkeypatch.setattr(resource_policy, "require_memory", lambda *a, **k: 1024)
    monkeypatch.setattr(frame_storage, "_storage_directory", str(tmp_path))
    first, second = frame_storage.create_transient_frame((16,), np.uint8), frame_storage.create_transient_frame((16,), np.uint8)
    view = first[2:]
    assert not isinstance(first, np.memmap) and not isinstance(second, np.memmap)
    overflow = frame_storage.create_transient_frame((1,), np.uint8)
    assert isinstance(overflow, np.memmap)
    del first
    gc.collect()
    assert frame_storage._ram_live_bytes == baseline + 32
    del view
    gc.collect()
    assert frame_storage._ram_live_bytes == baseline + 16
    third = frame_storage.create_transient_frame((16,), np.uint8)
    assert not isinstance(third, np.memmap)
    del second, third, overflow
    gc.collect()
    assert frame_storage._ram_live_bytes == baseline


def test_ram_snapshot_and_openfocus_b_mapped_budget(tmp_path, monkeypatch):
    with monkeypatch.context() as patch:
        patch.setattr(frame_storage, "_storage_directory", str(tmp_path))
        source = np.arange(36, dtype=np.uint16).reshape(6, 6)[:, ::-1]
        snapshot = frame_storage.store_frame(source, prefer_ram=True)
        expected_arr = source.copy()
        source[:] = 0
        np.testing.assert_array_equal(snapshot, expected_arr)
        assert not np.shares_memory(snapshot, source)
        persistent = frame_storage.store_frame(snapshot, prefer_ram=False)
        assert isinstance(persistent, np.memmap)
        snapshot[:] = 1
        np.testing.assert_array_equal(persistent, expected_arr)

    frames = [np.random.default_rng(311).integers(0, 256, (1024, 1024, 3), dtype=np.uint8) for _ in range(2)]
    options = dict(algorithm="openfocus_b", use_gpu=False, exposure_match=False, tile_enabled=False, sort_mode="off")
    with frame_storage.scratch_directory(explicit_directory=str(tmp_path)):
        expected = MultiFocusFusion(**options).fuse(frames, thread_count=1)
        mapped = [frame_storage.store_frame(frame, prefer_ram=False) for frame in frames]
        with resource_policy.process_budget(resource_policy.ProcessBudget(44 * MiB, 44 * MiB, frame_ram=8 * MiB)):
            actual = MultiFocusFusion(**options).fuse(mapped, thread_count=1)
        np.testing.assert_array_equal(actual, expected)


@pytest.mark.parametrize("method", ["openfocus_a", "openfocus_b", "openfocus_c"])
def test_native_fusion_rejects_pre_materialization_and_preserves_sources(tmp_path, monkeypatch, method):
    first, pixels = _source(tmp_path, f"{method}-8.png", 61, np.uint8)
    last, _ = _source(tmp_path, f"{method}-16.png", 16003)
    monkeypatch.setattr(source_frames, "materialize_frames", _forbidden("eagerly materialized"))
    result = MultiFocusFusion(algorithm=method, tile_enabled=False, exposure_match=True).fuse([first, last], thread_count=1)
    assert result.shape == first.shape and result.dtype == np.float32
    np.testing.assert_array_equal(source_frames.resolve_frame(first), pixels)


def test_cli_gui_compare_and_roi_lazy_contracts(qapp, tmp_path, monkeypatch):
    from PyQt6.QtCore import QRect
    from core import cli, image_loader, workers
    from ui import compare_worker

    first, _ = _source(tmp_path, "命令行1.png", 33, np.uint8)
    last, _ = _source(tmp_path, "命令行2.png", 37001)
    with monkeypatch.context() as patch:
        patch.setattr(image_loader, "iter_decoded_sources", _forbidden("CLI eagerly decoded"))
        frames = cli._load_images([first.path, last.path], lazy=True)
        assert [f.path for f in frames] == [first.path, last.path] and [f.dtype for f in frames] == [np.uint8, np.uint16]

    g1, g1_px = _source(tmp_path, "GUI原图1.png", 73, np.uint8)
    g2, _ = _source(tmp_path, "GUI原图2.png", 19001)
    forbid = _forbidden("eagerly materialized")
    with monkeypatch.context() as patch:
        patch.setattr(workers, "materialize_frames", forbid)
        patch.setattr(source_frames, "materialize_frames", forbid)
        patch.setattr(compare_worker, "materialize_frames", forbid)
        worker = _ui_workers.RenderWorker([g1, g2], algorithm="openfocus_a", alignment="none", tile_enabled=False, thread_count=1, sensor_denoise=True)
        published = []
        worker.finished_signal.connect(lambda *args: published.append(args))
        worker._run_admitted()
        sources, result = published[0][:2]
        assert sources == [g1, g2]
        assert [f.dtype for f in sources] == [np.uint8, np.uint16]
        assert result.dtype == np.uint16
        np.testing.assert_array_equal(source_frames.resolve_frame(g1), g1_px)
        assert compare_worker.align_frames([first, last], "none", {}, lambda: False) == [first, last]

    roi_src, roi_px = _source(tmp_path, "ROI原图.png", 7101)
    decode = image_loader.decode_image
    monkeypatch.setattr(image_loader, "decode_image", _forbidden("ROI decoded pixels"))
    roi_w = _ui_workers.RenderWorker([roi_src], algorithm="openfocus_a", roi_rect=QRect(3, 2, 10, 8))
    cropped, base, bounds = roi_w._apply_roi_cropping([roi_src])
    assert base is None and bounds == (3, 2, 10, 8) and cropped[0].source is roi_src and cropped[0].dtype == np.uint16
    monkeypatch.setattr(image_loader, "decode_image", decode)
    np.testing.assert_array_equal(source_frames.resolve_frame(cropped[0]), roi_px[2:10, 3:13])


@pytest.mark.parametrize("method", ["openfocus_a", "openfocus_b", "openfocus_c"])
def test_gui_openfocus_plan_cache_cold_warm_keeps_originals(qapp, tmp_path, monkeypatch, method):
    from core import workers
    from utils import align_cache

    monkeypatch.setattr(frame_storage, "_storage_directory", str(tmp_path))
    first, original = _source(tmp_path, f"{method}-first.png", 19001)
    last, _ = _source(tmp_path, f"{method}-last.png", 19001)
    frames = [first, last]
    request = dict(mode="load", save=True, folder=str(tmp_path), filenames=[f"{method}-first.png", f"{method}-last.png"], identity={"source_revision": 3})
    forbid = _forbidden("Deferred alignment staged or cached")
    for mod, attr in [(workers, "materialize_frames"), (source_frames, "materialize_frames"), (align_cache, "load_aligned"), (align_cache, "save_aligned")]:
        monkeypatch.setattr(mod, attr, forbid)

    def render():
        w = _ui_workers.RenderWorker(frames, algorithm=method, alignment="openfocus", disk_cache=request, tile_enabled=False, thread_count=1)
        pub = []
        w.finished_signal.connect(lambda *args: pub.append(args))
        w._run_admitted()
        aligned, res = pub[0][:2]
        assert all(isinstance(f, source_frames.ProcessedFrame) for f in aligned) and [_original_source(f) for f in aligned] == frames
        assert [f.dtype for f in aligned] == [np.dtype("uint16")] * 2 and res.dtype == np.uint16
        return w, aligned, res

    cold, cold_frames, cold_res = render()
    assert cold.alignment_computed and not cold.alignment_reused and cold._alignment_plan is not None
    assert not list(Path(align_cache.cache_dir()).rglob("*.png"))
    monkeypatch.setattr(workers.ImageRegistration, "process", forbid)
    warm, warm_frames, warm_res = render()
    assert warm.alignment_reused and not warm.alignment_computed
    np.testing.assert_array_equal(warm_res, cold_res)
    for frame in (warm_frames[0], cold_frames[0], first):
        np.testing.assert_array_equal(source_frames.resolve_frame(frame), original)


def test_gui_plan_cache_invalidation_corruption_and_alignment_only(qapp, tmp_path, monkeypatch):
    from core import workers
    from utils import align_cache

    first, original = _source(tmp_path, "cache-first.png", 17001)
    last, _ = _source(tmp_path, "cache-last.png", 17001)
    req = dict(mode="load", save=True, folder=str(tmp_path), filenames=["cache-first.png", "cache-last.png"])
    _ui_workers.RenderWorker([first, last], algorithm="openfocus_a", alignment="openfocus", disk_cache=req, tile_enabled=False, thread_count=1)._run_admitted()
    assert _ui_workers.RenderWorker([first, last], algorithm="openfocus_a", alignment="openfocus", registration_parameters={"reference_frame": 2}, disk_cache=req)._load_cached_alignment() is None
    assert _ui_workers.RenderWorker([first, last], algorithm="openfocus_a", alignment="openfocus", disk_cache=dict(req, identity={"source_revision": 7}))._load_cached_alignment() is None
    for path in Path(align_cache.cache_dir()).rglob("*.json"):
        path.write_text("{invalid-json", encoding="utf-8")
    retry = _ui_workers.RenderWorker([first, last], algorithm="openfocus_a", alignment="openfocus", disk_cache=req, tile_enabled=False, thread_count=1)
    retry._run_admitted()
    assert retry.alignment_computed and not retry.alignment_reused

    with open(first.path, "ab") as stream:
        stream.write(b"changed-source")
    assert _ui_workers.RenderWorker([first, last], algorithm="openfocus_a", alignment="openfocus", disk_cache=req)._load_cached_alignment() is None
    with pytest.raises(OSError, match="Source changed"):
        source_frames.resolve_frame(first)

    a1, a1_orig = _source(tmp_path, "align-only-first.png", 19001)
    a2, _ = _source(tmp_path, "align-only-last.png", 19001)
    forbid = _forbidden("staged the source stack")
    monkeypatch.setattr(workers, "materialize_frames", forbid)
    monkeypatch.setattr(source_frames, "materialize_frames", forbid)
    w_only = _ui_workers.RenderWorker([a1, a2], algorithm=None, need_fusion=False, alignment="openfocus", thread_count=1)
    pub = []
    w_only.finished_signal.connect(lambda *args: pub.append(args))
    w_only._run_admitted()
    assert len(pub) == 1 and pub[0][1] is None and [_original_source(f) for f in pub[0][0]] == [a1, a2]
    for f in pub[0][0]:
        np.testing.assert_array_equal(source_frames.resolve_frame(f), a1_orig)


@pytest.mark.parametrize("method", ["openfocus_a", "openfocus_b", "openfocus_c"])
@pytest.mark.parametrize("dtype", [np.uint8, np.uint16])
def test_cli_openfocus_registration_keeps_descriptors_through_depth(tmp_path, monkeypatch, method, dtype):
    from core import cli
    first, original = _source(tmp_path, "cli-aligned-first.png", 73, dtype)
    last, _ = _source(tmp_path, "cli-aligned-last.png", 73, dtype)
    args = cli.build_parser().parse_args([
        "--input", first.path, last.path, "--output", str(tmp_path / "fused.png"),
        "--method", method, "--align", "openfocus", "--threads", "1", "--cpu", "--no-exposure-match", "--no-tile-enabled",
    ])
    monkeypatch.setattr(source_frames, "materialize_frames", _forbidden("CLI materialized"))
    result = cli._fuse_stack_admitted([first, last], args)
    assert result.dtype == dtype and result.shape == original.shape
    assert all(isinstance(f, source_frames.ProcessedFrame) for f in args._depth_frames)
    assert [_original_source(f) for f in args._depth_frames] == [first, last]
    np.testing.assert_array_equal(source_frames.resolve_frame(args._depth_frames[0]), original)


def test_comparison_batch_cleanup_and_lifetime_contracts(qapp, tmp_path, monkeypatch):
    from PyQt6 import sip
    from core import workers
    from ui import compare_worker
    from utils import align_cache

    c1, c1_orig = _source(tmp_path, "compare-aligned-first.png", 18001)
    c2, _ = _source(tmp_path, "compare-aligned-last.png", 18001)
    forbid = _forbidden("Comparison staged")
    with monkeypatch.context() as patch:
        patch.setattr(compare_worker, "materialize_frames", forbid)
        patch.setattr(source_frames, "materialize_frames", forbid)
        aligned = compare_worker.align_frames([c1, c2], "openfocus", {"thread_count": 1}, lambda: False)
        assert [_original_source(f) for f in aligned] == [c1, c2]
        cropped = source_frames.crop_frame(aligned[0], 3, 2, 10, 8)
        assert _original_source(cropped) is c1 and cropped.shape == (8, 10, 3) and cropped.dtype == np.uint16
        np.testing.assert_array_equal(source_frames.resolve_frame(cropped), c1_orig[2:10, 3:13])

    aw = compare_worker.AlignmentWorker([c1, c2], "openfocus", {"thread_count": 1})
    pub = []
    aw.ready.connect(pub.append)
    aw.run()
    sip.delete(aw)
    assert sip.isdeleted(aw) and len(pub) == 1
    for frame in pub[0]:
        np.testing.assert_array_equal(source_frames.resolve_frame(frame), c1_orig)

    for mod, attr in [(workers, "materialize_frames"), (source_frames, "materialize_frames"),
                      (align_cache, "load_aligned"), (align_cache, "save_aligned")]:
        monkeypatch.setattr(mod, attr, forbid)
    rw = _ui_workers.RenderWorker(
        [c1, c2], algorithm="openfocus_a", alignment="openfocus", sensor_denoise=True, tile_enabled=False,
        thread_count=1, disk_cache=dict(mode="load", save=True, folder=str(tmp_path), filenames=["compare-aligned-first.png", "compare-aligned-last.png"]),
    )
    rw_pub = []
    rw.finished_signal.connect(lambda *args: rw_pub.append(args))
    rw._run_admitted()
    assert [_original_source(f) for f in rw_pub[0][0]] == [c1, c2] and rw._alignment_plan is not None and rw.alignment_computed
    np.testing.assert_array_equal(source_frames.resolve_frame(c1), c1_orig)


@pytest.mark.parametrize("method", ["openfocus_a", "openfocus_b", "openfocus_c"])
def test_batch_openfocus_registration_exports_without_staging(qapp, tmp_path, monkeypatch, method):
    from core import workers
    folder, output = tmp_path / "batch-sources", tmp_path / "batch-output"
    folder.mkdir()
    output.mkdir()
    first, original = _source(folder, "first.png", 19001)
    last, _ = _source(folder, "last.png", 19001)
    worker = _ui_workers.BatchWorker(
        [], "custom", str(output), {"format": "png", "fusion_method": method, "alignment": "openfocus", "save_aligned": True},
        thread_count=1, tile_enabled=True, tile_threshold=8, use_gpu=False,
    )
    forbid = _forbidden("Batch staged all aligned frames")
    monkeypatch.setattr(workers, "materialize_frames", forbid)
    monkeypatch.setattr(source_frames, "materialize_frames", forbid)
    seen, fuse = [], worker._fuse_one_stack
    monkeypatch.setattr(worker, "_fuse_one_stack", lambda fu, alg, fr, pr: (seen.extend(fr), fuse(fu, alg, fr, pr))[1] if not fu.tile_enabled else pytest.fail("tile_enabled"))
    worker._process_single_stack([(first.path, first), (last.path, last)], str(output), "aligned-batch", 0)
    assert [_original_source(f) for f in seen] == [first, last]
    assert worker._task_failures == [] and len(worker.written_paths) == 1 and len(worker.aligned_stacks[0]["files"]) == 2
    for path in worker.aligned_stacks[0]["files"]:
        np.testing.assert_array_equal(cv2.imdecode(np.fromfile(path, np.uint8), cv2.IMREAD_UNCHANGED), original)


@pytest.mark.parametrize("warp_dominates", [False, True], ids=["decode-peak", "warp-peak"])
def test_nested_resolution_admits_peak_workspace_and_cancels_cleanly(tmp_path, monkeypatch, warp_dominates):
    first, original = _source(tmp_path, "charged.png", 18001)
    decode_bytes = source_frames.frame_resolution_bytes(first)
    warp_bytes = decode_bytes if warp_dominates else first.nbytes + first.shape[1] * 64
    aligned = source_frames.process_frame(first, lambda pixels: pixels.copy(), scratch_bytes=warp_bytes)
    roi = source_frames.crop_frame(aligned, 3, 2, 10, 8)
    expected = first.nbytes + warp_bytes if warp_dominates else decode_bytes
    assert source_frames.frame_resolution_bytes(roi) == expected
    admitted = []
    with monkeypatch.context() as patch:
        patch.setattr(resource_policy, "require_memory", lambda size, *a, **k: admitted.append(size))
        np.testing.assert_array_equal(source_frames.resolve_frame(roi), original[2:10, 3:13])
    assert max(admitted) == expected and expected > roi.nbytes

    cancelled, warped = threading.Event(), []
    monkeypatch.setattr(source_frames.SourceFrame, "full_resolution", lambda self, *, should_cancel=None: (cancelled.set(), original)[1])
    p_aligned = source_frames.process_frame(first, lambda img: warped.append(img) or img, should_cancel=cancelled.is_set)
    with pytest.raises(RegistrationCancelled):
        source_frames.resolve_frame(p_aligned)
    assert warped == []


def test_deferred_nonidentity_plan_matches_eager_and_owns_sources(tmp_path):
    from core.registration import ImageRegistration, apply_alignment_plan
    y, x = np.indices((96, 128))
    texture = ((x * 1037 + y * 2291 + (x * y % 97) * 239) % 60000).astype(np.uint16)
    original = np.stack((texture, np.roll(texture, 3, axis=0), np.roll(texture, 5, axis=1)), axis=2)
    frames = []
    for idx, img in enumerate((original, np.roll(original, 2, axis=1))):
        ok, enc = cv2.imencode(".png", img)
        assert ok
        path = tmp_path / f"warped-{idx}.png"
        enc.tofile(str(path))
        frames.append(source_frames.scan_source(str(path), header_only=True)[0])
    retained = weakref.ref(frames[1])
    reg = ImageRegistration(method="openfocus", defer_warps=True)
    deferred = reg.process(frames, thread_count=1)
    expected = [np.array(img, copy=True) for img in apply_alignment_plan(frames, reg.alignment_plan, defer_warps=False)]
    del frames, reg
    gc.collect()
    assert retained() is not None
    for frame, pixels in zip(deferred, expected):
        assert isinstance(frame, source_frames.ProcessedFrame) and frame.dtype == np.uint16
        np.testing.assert_array_equal(source_frames.resolve_frame(frame), pixels)
        np.testing.assert_array_equal(source_frames.resolve_frame(frame), pixels)
    with open(retained().path, "ab") as stream:
        stream.write(b"changed-after-render")
    with pytest.raises(OSError, match="Source changed"):
        source_frames.resolve_frame(deferred[1])


def test_source_cache_charge_admission_and_producer_bounds(tmp_path, monkeypatch):
    from core import multi_focus_fusion
    from core.algorithm_adapters import openfocus_a_resources

    first, pixels = _source(tmp_path, "resident-first.png", 18001)
    last, _ = _source(tmp_path, "resident-last.png", 19001)
    aligned = source_frames.process_frame(first, lambda p: p, scratch_bytes=64)
    roi = source_frames.crop_frame(aligned, 3, 2, 2, 2)
    assert source_frames.frame_source_cache_bytes(roi) == first.nbytes > roi.nbytes
    assert source_frames.frame_source_cache_bytes(source_frames.process_frame(np.zeros((12, 16, 3), np.uint16), lambda p: p.copy())) == 0

    rois = [source_frames.crop_frame(f, 1, 1, 2, 2) for f in (first, last)]
    cache = source_frames.FrameCache(first.nbytes * 2)
    with monkeypatch.context() as patch:
        patch.setattr(source_frames, "SOURCE_CACHE", cache)
        assert source_frames.source_cache_growth_bytes(rois) == first.nbytes * 2
        cache.put("first", pixels)
        assert source_frames.source_cache_growth_bytes(rois) == first.nbytes
        cache.put("last", pixels.copy())
        assert source_frames.source_cache_growth_bytes(rois) == 0 and source_frames.source_cache_growth_bytes([pixels]) == 0

    sources, raw_px = zip(*[_source(tmp_path, f"a-{v}.png", v, np.uint8) for v in (73, 151)])
    opts = dict(algorithm="openfocus_a", use_gpu=False, exposure_match=False, tile_enabled=False, sort_mode="off")
    expected = multi_focus_fusion.MultiFocusFusion(**opts).fuse(list(raw_px), thread_count=1)
    fixed, worker = openfocus_a_resources(*sources[0].shape[:2], {}, len(sources))
    budget = fixed + worker + max(map(source_frames.frame_resolution_bytes, sources))
    with monkeypatch.context() as patch:
        patch.setattr(source_frames, "SOURCE_CACHE", source_frames.FrameCache(MiB))
        patch.setattr(multi_focus_fusion, "memory_budget_bytes", lambda: budget)
        assert source_frames.source_cache_growth_bytes(sources) > 0
        patch.setattr(source_frames, "materialize_for_repeated_access", lambda *a, **k: (_ for _ in ()).throw(frame_storage.ScratchSpaceError(str(tmp_path), 4096, 0)))
        np.testing.assert_array_equal(multi_focus_fusion.MultiFocusFusion(**opts).fuse(list(sources), thread_count=1), expected)

    for dtype in (np.uint8, np.uint16):
        f_res, _ = _source(tmp_path, f"resize-{dtype.__name__}.png", 73, dtype)
        reqs = []
        with monkeypatch.context() as patch:
            patch.setattr(source_frames, "SOURCE_CACHE", source_frames.FrameCache(0))
            patch.setattr(multi_focus_fusion, "memory_budget_bytes", lambda: GiB)
            patch.setattr(resource_policy, "plan_execution", lambda wl, **kw: (reqs.append(wl), SimpleNamespace(workers=2))[1])
            assert openfocus_ab._frame_pass_workers([f_res, f_res], (2, 2), "openfocus_a", 2) == 2
            assert reqs[0].per_worker_bytes >= (f_res.shape[0] * f_res.shape[1] + 4) * 24 + source_frames.frame_resolution_bytes(f_res)

    cache2 = source_frames.FrameCache(first.nbytes)
    cache2.put("already-resident", pixels)
    reqs2 = []
    monkeypatch.setattr(source_frames, "SOURCE_CACHE", cache2)
    monkeypatch.setattr(multi_focus_fusion, "memory_budget_bytes", lambda: GiB)
    monkeypatch.setattr(resource_policy, "plan_execution", lambda wl, **kw: (reqs2.append(wl), SimpleNamespace(workers=2))[1])
    openfocus_ab._frame_pass_workers([first, first], None, "openfocus_a", 2)
    assert reqs2[0].fixed_bytes == 4 * MiB + first.shape[0] * first.shape[1] * 16

    monkeypatch.setattr(resource_policy, "cpu_capacity", lambda *a: 8)
    monkeypatch.setattr(multi_focus_fusion, "memory_budget_bytes", lambda: 1024**4)
    stub = SimpleNamespace(shape=(512, 512, 3), dtype=np.dtype(np.uint8))
    assert openfocus_ab._frame_pass_workers([stub] * 4, None, "openfocus_a", 8) == openfocus_ab._frame_pass_workers([stub] * 64, None, "openfocus_a", 8) == 2


@pytest.mark.parametrize("exposure", [False, True])
@pytest.mark.parametrize("space,budget_mib", [("available", 129), ("available", 256), ("full", 256), ("fills-during-stage", 256)])
def test_large_tiff_b_runs_real_ecc_warps_with_or_without_snapshots(tmp_path, monkeypatch, exposure, space, budget_mib):
    from core import multi_focus_fusion, registration

    rng = np.random.default_rng(301)
    descriptors, eager, deferred = [], [], []
    for idx in range(3):
        image = rng.integers(0, 65536, (32, 40, 3), dtype=np.uint16)
        ok, encoded = cv2.imencode(".tif", image)
        assert ok
        path = tmp_path / f"ecc-{idx}.tif"
        encoded.tofile(str(path))
        source = source_frames.scan_source(str(path), header_only=True)[0]
        pixels = source_frames.resolve_frame(source)
        matrix = np.float32([[1, 0, idx * 0.5], [0, 1, -0.25 * idx], [0, 0, 1]])
        warp = registration.PerspectiveWarp(registration._perspective_source(source, pixels, None), tuple(matrix.ravel()), matrix.dtype.str, (40, 32))
        eager.append(warp(pixels))
        deferred.append(source_frames.process_frame(source, warp, scratch_bytes=source.nbytes * 2))
        descriptors.append(source)

    opts = dict(algorithm="openfocus_b", tile_enabled=False, sort_mode="off", exposure_match=exposure, use_gpu=False)
    expected = multi_focus_fusion.MultiFocusFusion(**opts).fuse(eager, thread_count=1)
    monkeypatch.setattr(source_frames, "SOURCE_CACHE", source_frames.FrameCache(0))
    monkeypatch.setattr(multi_focus_fusion, "memory_budget_bytes", lambda: budget_mib * MiB)
    orig_cost = source_frames.frame_resolution_bytes
    monkeypatch.setattr(source_frames, "frame_resolution_bytes", lambda f, *, metadata_only=False: 129 * MiB if (isinstance(f, source_frames.ProcessedFrame) and not isinstance(f.source, np.ndarray)) else orig_cost(f, metadata_only=metadata_only))
    snapshots, snapshot_failed = [], False
    if space == "full":
        sel = frame_storage.select_scratch
        monkeypatch.setattr(frame_storage, "select_scratch", lambda sz, *a, **k: (_ for _ in ()).throw(frame_storage.ScratchSpaceError(str(tmp_path), sz, 32 * 40 * 48)) if sz > 32 * 40 * 48 else sel(sz, *a, **k))
    elif space == "fills-during-stage":
        sf = source_frames.store_frame

        def fail_after_first(img, *, prefer_ram=True):
            nonlocal snapshot_failed
            if prefer_ram:
                return sf(img)
            if snapshots:
                snapshot_failed = True
                raise frame_storage.ScratchSpaceError(str(tmp_path), img.nbytes, 0)
            stored = sf(img, prefer_ram=False)
            snapshots.append(Path(stored.filename))
            return stored

        monkeypatch.setattr(source_frames, "store_frame", fail_after_first)
    orig_warp, calls = registration.PerspectiveWarp.__call__, Counter()

    def counted(warp, img):
        if snapshot_failed:
            assert not snapshots[0].exists()
        calls[warp.source.path] += 1
        return orig_warp(warp, img)

    monkeypatch.setattr(registration.PerspectiveWarp, "__call__", counted)
    prep = []
    progress = lambda d, t: None
    progress.preparation = lambda d, t: prep.append((d, t))
    actual = multi_focus_fusion.MultiFocusFusion(**opts).fuse(deferred, thread_count=1, progress_callback=progress)
    np.testing.assert_array_equal(actual, expected)
    if space == "available":
        assert prep == [(0, 3), (1, 3), (2, 3), (3, 3)] and [calls[s.path] for s in descriptors] == [2 if exposure else 1, 1, 1]
    elif space == "full":
        assert prep == []
    else:
        assert prep == [(0, 3), (1, 3)] and snapshot_failed and not snapshots[0].exists()


def test_snapshot_failures_and_source_identity_checks(tmp_path, monkeypatch):
    sources = [_source(tmp_path, f"tile-{i}.png", 17001 + i)[0] for i in range(2)]
    err = frame_storage.ScratchSpaceError(str(tmp_path), sources[0].nbytes, 0)
    with monkeypatch.context() as patch:
        patch.setattr(source_frames, "store_frame", lambda img, *, prefer_ram=True: (_ for _ in ()).throw(err) if not prefer_ram else None)
        with pytest.raises(frame_storage.ScratchSpaceError) as caught:
            MultiFocusFusion(algorithm="openfocus_b", tile_enabled=True, tile_threshold=8, sort_mode="off", exposure_match=False, use_gpu=False).fuse(sources, thread_count=1)
        assert caught.value is err

    src, _ = _source(tmp_path, "no-scratch.png", 17001)
    err2 = frame_storage.ScratchSpaceError(str(tmp_path), src.nbytes + 4096, 0)
    with monkeypatch.context() as patch:
        patch.setattr(frame_storage, "select_scratch", lambda sz, *a, **k: (_ for _ in ()).throw(err2) if sz == src.nbytes + 4096 else None)
        patch.setattr(source_frames, "materialize_frames", _forbidden("snapshot writing started"))
        with pytest.raises(frame_storage.ScratchSpaceError) as caught2:
            source_frames.materialize_for_repeated_access([src], required=True, staging_bytes=4096)
        assert caught2.value is err2

    staged = source_frames.materialize_for_repeated_access([src], required=True)
    with open(src.path, "ab") as stream:
        stream.write(b"changed")
    with pytest.raises(OSError, match="Source changed"):
        source_frames.resolve_frame(staged[0])


def _strip_reference(image, gain):
    from utils.image_utils import apply_exposure_gain, normalize_fuse_input, quantize_fuse_output
    output = np.empty_like(image)
    for y in range(0, image.shape[0], 128):
        strip = image[y:y + 128]
        if image.dtype == np.uint16:
            output[y:y + 128] = quantize_fuse_output(apply_exposure_gain(normalize_fuse_input([strip])[0][0], gain), True)
        else:
            values = strip.astype(np.float32)
            color = values[..., :3] if values.ndim == 3 else values
            color *= np.float32(gain)
            output[y:y + 128] = np.rint(np.clip(values, 0, 255))
    return output


@pytest.mark.parametrize('side', [8, 64])
def test_matched_exposure_preserves_subcode_changes_and_rounds_ties(side):
    from core.live_preview import _apply_proxy_exposure

    pixels = np.full((side, side, 4), (127, 129, 200, 71), dtype=np.uint8)
    for gain, expected in ((0.9999, pixels), (1.0001, pixels),
                           ((0.5, 0.5, 1.5), np.full_like(pixels, (64, 64, 255, 71)))):
        match = source_frames._ExposureGain(gain, 128., None)
        np.testing.assert_array_equal(match(pixels), expected)
        np.testing.assert_array_equal(_apply_proxy_exposure(pixels, match, is_linear=False), expected)


def _every_code(dtype, shape):
    rows = np.resize(np.arange(np.iinfo(dtype).max + 1, dtype=dtype), int(np.prod(shape[:2]))).reshape(shape[:2])
    return rows if len(shape) == 2 else np.ascontiguousarray(np.stack([np.roll(rows, 977 * c) for c in range(shape[2])], axis=2))


def _matched_and_gain(reference, image):
    from utils.image_utils import _exposure_mean
    frames = source_frames.match_exposure_frames([reference, image], reference_index=0)
    return source_frames.resolve_frame(frames[1]), _exposure_mean(reference, normalize_uint16=True) / _exposure_mean(image, normalize_uint16=True)


@pytest.mark.parametrize("dtype,shape", [
    (np.uint16, (512, 512)), (np.uint16, (512, 512, 3)), (np.uint16, (521, 509, 4)),
    (np.uint8, (61, 67)), (np.uint8, (61, 67, 3)), (np.uint8, (61, 67, 4)),
])
@pytest.mark.parametrize("level", [0.11, 0.47, 0.5003, 0.93])
def test_exposure_table_matches_strip_path_for_every_code(dtype, shape, level):
    image = _every_code(dtype, shape)
    matched, gain = _matched_and_gain(np.full(shape, int(level * np.iinfo(dtype).max), dtype), image)
    assert gain != 1.0 and matched.dtype == dtype
    np.testing.assert_array_equal(matched, _strip_reference(image, gain))
    if len(shape) == 3 and shape[2] == 4:
        np.testing.assert_array_equal(matched[:, :, 3], image[:, :, 3])


def test_exposure_table_strided_rgb_small_and_b_parity(monkeypatch):
    from fusion_methods import _openfocus_kernels
    calls, orig = [], _openfocus_kernels.table_rows
    with monkeypatch.context() as patch:
        patch.setattr(_openfocus_kernels, "table_rows", lambda img, tbl, *a: (calls.append((img.ndim, tbl.shape[1])), orig(img, tbl, *a))[1])
        strided = _every_code(np.uint16, (512, 512, 4))[:, :, :3]
        assert not strided.flags.c_contiguous
        matched, gain = _matched_and_gain(np.full(strided.shape, 30000, np.uint16), strided)
        assert set(calls) == {(3, 3)}
        np.testing.assert_array_equal(matched, _strip_reference(strided, gain))

        calls.clear()
        rgba = _every_code(np.uint8, (61, 67, 4))
        ref = np.full_like(rgba, (35, 80, 120, 0))
        resolved = source_frames.resolve_frame(source_frames.match_exposure_frames([ref, rgba], match_rgb=True)[1])
        gains = np.array([35, 80, 120]) / rgba[:, :, :3].mean(axis=(0, 1))
        np.testing.assert_array_equal(resolved, _strip_reference(rgba, tuple(gains)))
        np.testing.assert_array_equal(resolved[:, :, 3], rgba[:, :, 3])
        assert set(calls) == {(3, 4)}

    with monkeypatch.context() as patch:
        patch.setattr(_openfocus_kernels, "table_rows", _forbidden("small frames must not build a table"))
        small = np.random.default_rng(5).integers(0, 65536, (37, 41, 3), dtype=np.uint16)
        m_small, g_small = _matched_and_gain(np.full(small.shape, 30000, np.uint16), small)
        np.testing.assert_array_equal(m_small, _strip_reference(small, g_small))

    base = np.random.default_rng(73).integers(2000, 50000, (523, 517, 3)).astype(np.float64)
    frames = [np.clip(base * s + np.random.default_rng(73).normal(0, 900, base.shape), 0, 65535).astype(np.uint16) for s in (1.0, 0.83, 1.17)]
    opts = dict(algorithm="openfocus_b", use_gpu=False, exposure_match=True, base_frame="none", sort_mode="off", tile_enabled=False)
    for tc in (1, 2):
        with_tbl = MultiFocusFusion(**opts).fuse(list(frames), thread_count=tc)
        with monkeypatch.context() as patch:
            patch.setattr(source_frames, "_EXPOSURE_TABLE_MIN_RATIO", 1 << 40)
            strips = MultiFocusFusion(**opts).fuse(list(frames), thread_count=tc)
        np.testing.assert_array_equal(np.asarray(with_tbl), np.asarray(strips))


@pytest.mark.parametrize("dtype,shape,table", [
    (np.uint16, (4096, 64, 3), True), (np.uint16, (4096, 256), True), (np.uint8, (64, 64, 4), True),
    (np.uint16, (128, 64, 3), False), (np.uint16, (130, 1000, 3), False), (np.uint8, (8, 9, 3), False),
])
def test_exposure_matching_admits_the_workspace_of_the_path_it_takes(dtype, shape, table):
    frame = np.zeros(shape, dtype)
    matched = source_frames.match_exposure_frames([frame, frame], reference_index=0)[1]
    assert source_frames._uses_exposure_table(shape, dtype) == table
    ch = shape[2] if len(shape) == 3 else 1
    strip = min(shape[0], 128) * int(np.prod(shape[1:])) * (12 if dtype == np.uint16 else 5)
    assert matched.scratch_bytes == frame.nbytes + (max(strip, (np.iinfo(dtype).max + 1) * ch * 16) if table else strip)


@pytest.mark.parametrize("dtype", [np.uint8, np.uint16])
@pytest.mark.parametrize("method", ["a", "b", "depth"])
def test_native_parallel_result_matches_serial_with_odd_edges(resources, monkeypatch, dtype, method):
    from fusion_methods import _openfocus_depth_rows, _openfocus_kernels
    frames = _stack(dtype)
    before = [f.copy() for f in frames]
    fuse = lambda t: (openfocus_depth.depth_map(frames, None, 17, 6, None, thread_count=t, return_codes=True, use_gpu=False)
                      if method == "depth" else {"a": openfocus_a.openfocus_a_impl, "b": openfocus_bc.openfocus_b_impl}[method](frames, thread_count=t, use_gpu=False))
    serial = fuse(1)
    lock, barrier, arrivals, ids = threading.Lock(), threading.Barrier(4), 0, set()

    def note():
        nonlocal arrivals
        with lock:
            slot, arrivals = arrivals, arrivals + 1
            ids.add(threading.get_ident())
        if slot < 4:
            barrier.wait(timeout=5)

    if method == "b":
        np.testing.assert_array_equal(fuse(4), serial)
        mod, name = _openfocus_kernels, "merge_rows"
        orig = getattr(mod, name)
        track = False

        def native(*args):
            if track:
                note()
            return orig(*args)

        monkeypatch.setattr(mod, name, native)
        serial_hooked = openfocus_bc.openfocus_b_impl(frames, thread_count=1, use_gpu=False)
        track = True
        np.testing.assert_array_equal(fuse(4), serial_hooked)
    else:
        if method == "a":
            # The fixed A hard path selects on the consumer thread and dispatches
            # only its finalize bands through run_bands across the row pool.
            orig_run_bands = openfocus_a.run_bands

            def run_bands(length, band, function, **kwargs):
                def band_fn(start, stop):
                    note()
                    return function(start, stop)
                return orig_run_bands(length, band, band_fn, **kwargs)

            monkeypatch.setattr(openfocus_a, "run_bands", run_bands)
        else:
            mod, name = _openfocus_depth_rows, "select_activity_rows"
            orig = getattr(mod, name)

            def native(*args):
                note()
                return orig(*args)

            monkeypatch.setattr(mod, name, native)
        np.testing.assert_array_equal(fuse(4), serial)
    assert len(ids) == 4
    for a, b in zip(frames, before):
        np.testing.assert_array_equal(a, b)


@pytest.mark.parametrize("dtype", [np.uint8, np.uint16])
@pytest.mark.parametrize("depth_color", [False, True])
def test_gray_codes_share_rows_among_job_workers(resources, monkeypatch, dtype, depth_color):
    from fusion_methods import _openfocus_kernels, _openfocus_pixels
    frame = _stack(dtype)[0]
    serial = np.array(_openfocus_pixels.frame_gray_codes(frame, None, None, depth_color=depth_color))
    orig, lock, barrier, ids, bands = _openfocus_kernels.gray_rows, threading.Lock(), threading.Barrier(4), set(), []

    def native(image, gray, start, stop, *args):
        with lock:
            first = threading.get_ident() not in ids
            ids.add(threading.get_ident())
            bands.append((start, stop))
        if first:
            barrier.wait(timeout=5)
        return orig(image, gray, start, stop, *args)

    monkeypatch.setattr(_openfocus_kernels, "gray_rows", native)

    @execution_job
    def convert():
        execution.configure_rows([frame, frame], None, "openfocus_b", 4, None)
        return np.array(_openfocus_pixels.frame_gray_codes(frame, None, None, depth_color=depth_color))

    np.testing.assert_array_equal(convert(), serial)
    assert len(ids) == 4 and sorted(bands) == [(s, min(513, s + 128)) for s in range(0, 513, 128)]


@pytest.mark.parametrize("dtype", [np.uint8, np.uint16])
def test_c_parallel_matches_serial_and_flat_ties(resources, dtype):
    frames = _stack(dtype)
    originals = [f.copy() for f in frames]
    np.testing.assert_array_equal(openfocus_c_impl(frames, thread_count=4), openfocus_c_impl(frames, thread_count=1))
    for a, b in zip(frames, originals):
        np.testing.assert_array_equal(a, b)
    if dtype == np.uint8:
        tie_frames = [np.full((513, 515, 3), v, np.uint8) for v in (17, 201, 88)]
        for method, runner in [("a", openfocus_a.openfocus_a_impl), ("b", openfocus_bc.openfocus_b_impl), ("c", openfocus_c_impl)]:
            fwd, rev = runner(tie_frames, thread_count=4), runner(tie_frames[::-1], thread_count=4)
            if method in ("a", "c"):
                # Tied flat responses carry equal weights in A and C, yielding the mean.
                ef = er = np.rint(np.asarray(tie_frames, np.float32).mean(axis=0)).astype(np.uint8)
                assert int(np.abs(fwd.astype(np.int16) - ef.astype(np.int16)).max()) <= 1
                assert int(np.abs(rev.astype(np.int16) - er.astype(np.int16)).max()) <= 1
                np.testing.assert_array_equal(fwd, rev)
            else:
                # Method B uses >= tie-breaking so flat ties select the last frame.
                ef, er = tie_frames[-1], tie_frames[0]
                np.testing.assert_array_equal(fwd, ef)
                np.testing.assert_array_equal(rev, er)


@pytest.mark.parametrize("thread_count,expected", [(0, 2), (1, 1), (2, 2), (9, 2)])
def test_passes_obey_affinity_and_keep_scratch(resources, monkeypatch, thread_count, expected):
    monkeypatch.setattr(resource_policy, "probe_resources", lambda *a, **k: replace(resources, cpu_limit=2.75))
    frame, output, observed, prev_cv = np.zeros((512, 512), np.uint8), np.zeros((512, 2), np.int32), [], cv2.getNumThreads()

    @execution_job
    def compute():
        execution.configure_rows([frame, frame], None, "openfocus_b", thread_count, None)
        scratch = frame_storage.capture_scratch()
        for phase in range(2):
            barrier, ids, lock = threading.Barrier(expected), set(), threading.Lock()

            def workspace():
                assert frame_storage.capture_scratch() is scratch
                with lock:
                    ids.add(threading.get_ident())
                barrier.wait(timeout=5)
                return np.empty(1024, np.uint8)

            execution.run_bands(512, 64, lambda s, e, loc: (loc.fill(phase + 1), output.__setitem__((slice(s, e), phase), int(loc[0]))), scratch_bytes=1024, workspace=workspace)
            observed.append(ids)

    compute()
    np.testing.assert_array_equal(output, np.tile([1, 2], (512, 1)))
    assert [len(ids) for ids in observed] == [expected, expected] and observed[0] == observed[1] and cv2.getNumThreads() == prev_cv


@pytest.mark.parametrize("budget,expected", [(2 * MiB - 1, 1), (2 * MiB, 2)])
def test_fresh_pass_ram_admission_at_worker_boundary(resources, monkeypatch, budget, expected):
    from core import multi_focus_fusion
    frame, output, ids, lock, barrier = np.zeros((512, 512), np.uint8), np.zeros(512, np.int32), set(), threading.Lock(), threading.Barrier(expected)

    @execution_job
    def compute():
        execution.configure_rows([frame, frame], None, "openfocus_b", 4, None)
        monkeypatch.setattr(multi_focus_fusion, "memory_budget_bytes", lambda: budget)
        execution.run_bands(
            512, 64, lambda s, e, loc: (loc.fill(7), output.__setitem__(slice(s, e), loc[0])),
            scratch_bytes=MiB, workspace=lambda: (lock.acquire(), ids.add(threading.get_ident()), lock.release(), barrier.wait(timeout=5), np.empty(MiB, np.uint8))[-1],
        )

    compute()
    assert len(ids) == expected
    np.testing.assert_array_equal(output, np.full(512, 7))


@pytest.mark.parametrize("phase", ["merge", "iir"])
@pytest.mark.parametrize("failure", ["cancel", "error"])
def test_native_workers_join_before_cancel_or_error_escapes(resources, monkeypatch, phase, failure):
    from fusion_methods import _depth_kernel, _openfocus_kernels
    frames = _stack(np.uint16)
    originals = [f.copy() for f in frames]
    barrier, stop, lock = threading.Barrier(2), threading.Event(), threading.Lock()
    active = entered = finished = 0
    scratch_states = []
    mod, name = (_openfocus_kernels, "merge_rows") if phase == "merge" else (_depth_kernel, "axis_block")
    orig = getattr(mod, name)

    def native(*args, **kwargs):
        nonlocal active, entered, finished
        with lock:
            slot, entered, active = entered, entered + 1, active + 1
            scratch_states.append(frame_storage.capture_scratch())
        try:
            if slot < 2:
                barrier.wait(timeout=5)
                if slot == 0:
                    stop.set()
                    if failure == "error":
                        raise RuntimeError("injected native failure")
                else:
                    assert stop.wait(timeout=5)
            return orig(*args, **kwargs)
        finally:
            with lock:
                active -= 1
                finished += 1

    monkeypatch.setattr(mod, name, native)
    cancelled = stop.is_set if failure == "cancel" else lambda: False
    with pytest.raises(RegistrationCancelled if failure == "cancel" else RuntimeError):
        if phase == "merge":
            openfocus_bc.openfocus_b_impl(frames, thread_count=2, depth_override=np.zeros(frames[0].shape[:2], np.float32), should_cancel=cancelled, use_gpu=False)
        else:
            openfocus_depth.depth_map(frames, None, 17, 6, cancelled, thread_count=2, use_gpu=False)
    assert entered >= 2 and active == 0 and finished == entered and scratch_states and scratch_states[0] is not None
    assert all(s is scratch_states[0] for s in scratch_states)
    for a, b in zip(frames, originals):
        np.testing.assert_array_equal(a, b)


def test_small_and_medium_fusion_thread_placement(resources, monkeypatch):
    small = _stack(np.uint8, 65, 67)
    orig_run_bands, ids = openfocus_a.run_bands, set()

    def small_run_bands(length, band, function, **kwargs):
        def band_fn(start, stop):
            ids.add(threading.get_ident())
            return function(start, stop)
        return orig_run_bands(length, band, band_fn, **kwargs)

    with monkeypatch.context() as patch:
        patch.setattr(openfocus_a, "run_bands", small_run_bands)
        assert openfocus_a.openfocus_a_impl(small, thread_count=4, use_gpu=False).shape == small[0].shape
    assert ids == {threading.get_ident()}

    med = _stack(np.uint16, 257, 259)
    expected = openfocus_a.openfocus_a_impl(med, thread_count=1, use_gpu=False)
    orig_response, barrier, lock, arrivals, prod, cons = openfocus_a._weber_burt_response, threading.Barrier(2), threading.Lock(), 0, set(), set()

    def response(*args):
        nonlocal arrivals
        with lock:
            slot, arrivals = arrivals, arrivals + 1
            prod.add(threading.get_ident())
        if slot < 2:
            barrier.wait(timeout=5)
        return orig_response(*args)

    def med_run_bands(length, band, function, **kwargs):
        def band_fn(start, stop):
            cons.add(threading.get_ident())
            return function(start, stop)
        return orig_run_bands(length, band, band_fn, **kwargs)

    monkeypatch.setattr(openfocus_a, "_weber_burt_response", response)
    monkeypatch.setattr(openfocus_a, "run_bands", med_run_bands)
    np.testing.assert_array_equal(openfocus_a.openfocus_a_impl(med, thread_count=4, use_gpu=False), expected)
    assert len(prod) == 2 and cons == {threading.get_ident()} and prod.isdisjoint(cons)


def _run_isolated_native(code: str, *args: str) -> None:
    env = dict(os.environ, **{v: "3" for v in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS", "BLIS_NUM_THREADS", "VECLIB_MAXIMUM_THREADS")})
    res = subprocess.run([sys.executable, "-c", textwrap.dedent(code), *args], cwd=Path(__file__).resolve().parents[1], env=env, capture_output=True, text=True, timeout=120)
    assert res.returncode == 0, res.stdout + res.stderr


@pytest.mark.parametrize("method", ["openfocus_a", "openfocus_b"])
def test_real_explicit_tiles_finish_with_serial_and_parallel_workers(method):
    _run_isolated_native("""
        import sys, threading, numpy as np
        from core import resource_policy as policy
        from core.multi_focus_fusion import MultiFocusFusion
        snapshot = policy.ResourceSnapshot(available_ram=4*1024**3, total_ram=8*1024**3, physical_cores=2, logical_cpus=2, cpu_limit=2, physical_cores_known=True)
        policy.probe_resources = lambda *a, **k: snapshot
        method = sys.argv[1]
        frame = np.full((64, 80, 3), 17, np.uint8)
        frames = [frame, np.full_like(frame, 201)]
        render = lambda t: MultiFocusFusion(method, use_gpu=False, exposure_match=False, resource_preference='maximum', tile_enabled=True, tile_threshold=32, tile_block_size=48, tile_overlap=16).fuse(frames, thread_count=t)
        serial = render(1)
        from fusion_methods import _openfocus_kernels as kernels
        import fusion_methods.openfocus_a as openfocus_a
        barrier, lock, entered, ids = threading.Barrier(2), threading.Lock(), 0, set()
        def note():
            global entered
            with lock:
                slot = entered; entered += 1; ids.add(threading.get_ident())
            if slot < 2: barrier.wait(timeout=10)
        if method == 'openfocus_a':
            # The fixed A hard path selects on the consumer thread and
            # dispatches only its finalize bands through run_bands.
            orig_run_bands = openfocus_a.run_bands
            def run_bands(length, band, function, **kwargs):
                def band_fn(start, stop):
                    note()
                    return function(start, stop)
                return orig_run_bands(length, band, band_fn, **kwargs)
            openfocus_a.run_bands = run_bands
        else:
            orig = getattr(kernels, 'merge_rows')
            def native(*args):
                note()
                return orig(*args)
            setattr(kernels, 'merge_rows', native)
        parallel = render(2)
        np.testing.assert_array_equal(parallel, serial)
        assert parallel.shape == frame.shape and parallel.dtype == np.uint8 and parallel.mean() > 0 and len(ids) == 2
    """, method)


@pytest.mark.parametrize("cancel", ["normal", "cancel"])
def test_direct_cold_import_restores_existing_and_new_native_pools(cancel):
    _run_isolated_native("""
        import sys, cv2, numpy as np, threadpoolctl
        from threadpoolctl import threadpool_info
        from core import resource_policy as policy
        from fusion_methods.openfocus_a import openfocus_a_impl
        assert 'core.multi_focus_fusion' not in sys.modules
        snapshot = policy.ResourceSnapshot(available_ram=4*1024**3, total_ram=8*1024**3, physical_cores=2, logical_cpus=2, cpu_limit=2, physical_cores_known=True)
        policy.probe_resources = lambda *a, **k: snapshot
        cv2.setNumThreads(3)
        before = {p['filepath']: p['num_threads'] for p in threadpool_info()}
        snapshots, orig_limits = [], threadpoolctl.threadpool_limits
        def rec(*a, **kw):
            if kw.get('user_api') is None: snapshots.append({p['filepath']: p['num_threads'] for p in threadpool_info()})
            return orig_limits(*a, **kw)
        threadpoolctl.threadpool_limits = rec
        prev_cv, frame, stopped = cv2.getNumThreads(), np.full((513, 515, 3), 17, np.uint8), [False]
        def progress(done, total):
            active = {p['filepath']: p['num_threads'] for p in threadpool_info()}
            assert all(active[path] == 1 for path in snapshots[0]) and cv2.getNumThreads() <= 1
            import importlib.util
            if importlib.util.find_spec('scipy') is not None:
                import scipy.linalg
            if done and sys.argv[1] == 'cancel': stopped[0] = True
        caught = False
        try:
            openfocus_a_impl([frame, frame.copy()], thread_count=2, should_cancel=lambda: stopped[0], progress_callback=progress)
        except Exception as err:
            from core.registration import RegistrationCancelled
            assert isinstance(err, RegistrationCancelled), repr(err)
            caught = True
        import importlib.util
        assert caught == (sys.argv[1] == 'cancel') and len(snapshots) == 1
        if importlib.util.find_spec('scipy') is not None:
            assert 'scipy.linalg' in sys.modules
        after = {p['filepath']: p['num_threads'] for p in threadpool_info()}
        assert all(after[k] == v for k, v in before.items()) and all(after[k] == v for k, v in snapshots[0].items())
        for p in threadpool_info():
            if p['filepath'] not in snapshots[0] and p['user_api'] == 'blas':
                assert p['num_threads'] == 3, p
        assert cv2.getNumThreads() == prev_cv
    """, cancel)


def test_cold_planning_import_failure_and_late_initializer_join(resources, monkeypatch):
    _run_isolated_native("""
        import builtins, cv2
        from fusion_methods.openfocus_a import openfocus_a_impl
        orig = builtins.__import__
        def fail(name, globals=None, locals=None, fromlist=(), level=0):
            mod = orig(name, globals, locals, fromlist, level)
            if name == 'core' and fromlist and 'multi_focus_fusion' in fromlist:
                raise RuntimeError('planning import failed')
            return mod
        builtins.__import__ = fail
        cv2.setNumThreads(3)
        prev = cv2.getNumThreads()
        try: openfocus_a_impl([]); raise AssertionError('should fail')
        except RuntimeError as e: assert str(e) == 'planning import failed'
        assert cv2.getNumThreads() == prev
    """)

    late_entered, close_started, finished, restore_started, scope_finished = (threading.Event() for _ in range(5))
    lock, arrivals = threading.Lock(), 0
    orig_init, orig_close, orig_scope = execution._worker_native_limit, execution._Execution.close, execution.native_execution_scope

    def initialize():
        nonlocal arrivals
        with lock:
            slot, arrivals = arrivals, arrivals + 1
        if slot == 1:
            late_entered.set()
            assert close_started.wait(timeout=10) and not restore_started.is_set()
        orig_init()
        if slot == 1:
            finished.set()

    @contextmanager
    def observe_scope():
        with orig_scope():
            try:
                yield
            finally:
                assert finished.is_set()
                restore_started.set()
        scope_finished.set()

    monkeypatch.setattr(execution, "_worker_native_limit", initialize)
    monkeypatch.setattr(execution._Execution, "close", lambda j: (close_started.set(), orig_close(j))[1])
    monkeypatch.setattr(execution, "native_execution_scope", observe_scope)
    frame, output = np.zeros((512, 512), np.uint8), np.zeros(512, np.uint8)

    @execution_job
    def compute():
        execution.configure_rows([frame, frame], None, "openfocus_b", 2, None)

        def write(start, stop):
            assert late_entered.wait(timeout=10)
            output[start:stop] = 7

        execution.run_bands(512, 64, write)

    compute()
    assert finished.is_set() and scope_finished.is_set()
    np.testing.assert_array_equal(output, np.full(512, 7, np.uint8))


def _make_stub_frame(height: int, width: int, channels: int = 3, dtype=np.uint16):
    dt = np.dtype(dtype)
    return SimpleNamespace(shape=(height, width, channels), ndim=3, dtype=dt, size=height * width * channels, nbytes=height * width * channels * dt.itemsize)


def _make_fake_merge(monkeypatch, width, channels):
    ev = SimpleNamespace(wait=lambda: None)

    def kern(*args, **kwargs):
        return ev

    def enqueue_copy(queue, dst, src, **kwargs):
        if isinstance(dst, np.ndarray):
            dst.fill(0)
        return ev

    cl_mod = SimpleNamespace(
        mem_flags=SimpleNamespace(READ_ONLY=1, READ_WRITE=2, WRITE_ONLY=4, COPY_HOST_PTR=8),
        Error=RuntimeError,
        Buffer=lambda ctx, flags, size=0, hostbuf=None: SimpleNamespace(size=int(size if size else hostbuf.nbytes), release=lambda: None),
        enqueue_copy=enqueue_copy,
    )
    device = SimpleNamespace(host_unified_memory=False, max_work_group_size=256, global_mem_size=8 * GiB, max_mem_alloc_size=2 * GiB)
    queue = SimpleNamespace(finish=lambda: None)
    kernels = {name: kern for _, name in _openfocus_gpu._MERGE_KERNEL_ATTRS}
    with monkeypatch.context() as patch:
        patch.setitem(sys.modules, "pyopencl", cl_mod)
        patch.setattr(_openfocus_gpu, "_device", lambda cl: device)
        patch.setattr(_openfocus_gpu, "_get_or_build_merge_program", lambda cl, dev: (object(), queue, object(), kernels))
        patch.setattr(_openfocus_gpu, "_get_transfer_queue", lambda cl, dev, ctx: None)
        return _openfocus_gpu.Merge(width, channels)


def test_prepare_gpu_upload_zero_copy_and_fallback(tmp_path):
    c_u8 = np.arange(4 * 5 * 3, dtype=np.uint8).reshape(4, 5, 3)
    buf, rev = _openfocus_gpu._prepare_gpu_upload(c_u8)
    assert rev is False and buf.flags.c_contiguous and np.shares_memory(buf, c_u8)

    for dtype in (np.uint8, np.uint16):
        rgb = np.arange(6 * 7 * 3, dtype=dtype).reshape(6, 7, 3)
        buf, rev = _openfocus_gpu._prepare_gpu_upload(rgb[..., ::-1])
        assert rev is True and buf.flags.c_contiguous and np.shares_memory(buf, rgb)
        np.testing.assert_array_equal(buf, rgb)

        mm_path = tmp_path / f"mm_{np.dtype(dtype).name}.dat"
        mm = np.memmap(mm_path, dtype=dtype, mode="w+", shape=(6, 7, 3))
        mm[:] = rgb
        mm.flush()
        del mm
        mm_ro = np.memmap(mm_path, dtype=dtype, mode="r", shape=(6, 7, 3))
        mm_bgr = mm_ro[..., ::-1]
        assert not mm_bgr.flags.writeable and not mm_bgr.flags.c_contiguous
        buf_mm, rev_mm = _openfocus_gpu._prepare_gpu_upload(mm_bgr)
        assert rev_mm is True and buf_mm.flags.c_contiguous and np.shares_memory(buf_mm, mm_ro)
        np.testing.assert_array_equal(buf_mm, rgb)
        del mm_bgr, mm_ro, buf_mm

    non_contig = np.arange(8 * 8 * 3, dtype=np.uint16).reshape(8, 8, 3)[::2, :, ::-1]
    buf_nc, rev_nc = _openfocus_gpu._prepare_gpu_upload(non_contig)
    assert rev_nc is False and buf_nc.flags.c_contiguous
    np.testing.assert_array_equal(buf_nc, non_contig)


@pytest.mark.parametrize("alg", ["openfocus_a", "openfocus_b", "openfocus_c"])
@pytest.mark.parametrize("dtype", [np.uint8, np.uint16])
def test_gpu_zero_copy_bgr_rev_parity_vs_cpu_and_contig(tmp_path, alg, dtype):
    _require_gpu()
    rgb_frames = _checker_stack(np.random.default_rng(101 + (0 if dtype == np.uint8 else 17)), 4, 48, 64, 3, dtype)
    refs, bgr_views = [], []
    try:
        for idx, rgb in enumerate(rgb_frames):
            path = tmp_path / f"{alg}_{np.dtype(dtype).name}_{idx}.dat"
            mm = np.memmap(path, dtype=dtype, mode="w+", shape=rgb.shape)
            mm[:] = rgb[..., ::-1]
            mm.flush()
            del mm
            mm_ro = np.memmap(path, dtype=dtype, mode="r", shape=rgb.shape)
            refs.append(mm_ro)
            view = mm_ro[..., ::-1]
            assert not view.flags.c_contiguous and not view.flags.writeable
            bgr_views.append(view)

        opts = dict(algorithm=alg, exposure_match=False, base_frame="none", sort_mode="off")
        out_cpu = MultiFocusFusion(use_gpu=False, **opts).fuse([f.copy() for f in rgb_frames])
        f_gpu_c = MultiFocusFusion(use_gpu=True, **opts)
        out_gpu_c = f_gpu_c.fuse([f.copy() for f in rgb_frames])
        f_gpu_r = MultiFocusFusion(use_gpu=True, **opts)
        out_gpu_r = f_gpu_r.fuse(bgr_views)
        assert f_gpu_c.get_info()["device"].startswith("OpenCL: ") and f_gpu_r.get_info()["device"].startswith("OpenCL: ")
        np.testing.assert_array_equal(out_gpu_r, out_gpu_c)
        if out_cpu.dtype in (np.uint8, np.uint16):
            assert int(np.max(np.abs(out_gpu_r.astype(np.int64) - out_cpu.astype(np.int64)))) <= (1 if alg == "openfocus_c" else 0)
        else:
            # OpenFocus A's uint16 stacks exit in the float32 [0, 255] domain,
            # where the NumPy response mirror and the OpenCL kernels may differ
            # by a few float32 ulps.
            bound = {"openfocus_a": 1e-3, "openfocus_c": 2e-2}.get(alg, 1e-4)
            assert float(np.max(np.abs(out_gpu_r.astype(np.float64) - out_cpu.astype(np.float64)))) <= bound
    finally:
        bgr_views.clear()
        refs.clear()


@pytest.mark.parametrize("shape", [(1, 1), (1, 17), (17, 1), (15, 17), (16, 16), (33, 65), (129, 257)])
def test_tiled_transpose_u16_parity(shape):
    _require_gpu()
    import pyopencl as cl
    device = _openfocus_gpu._device(cl)
    ctx, q = _openfocus_gpu._get_or_build_merge_program(cl, device)[:2]
    mf = cl.mem_flags
    prg_t, tiled = _openfocus_gpu._build_filter_program(cl, device, ctx, "")
    prg_n, tiled_n = _openfocus_gpu._build_filter_program(cl, SimpleNamespace(max_work_group_size=256, max_work_item_sizes=(8, 32, 8), local_mem_size=32 * 1024), ctx, "")
    assert not tiled_n
    flt_t, flt_n = _openfocus_gpu._Filter(cl, ctx, q, mf, prg_t, tiled_transpose=tiled), _openfocus_gpu._Filter(cl, ctx, q, mf, prg_n, tiled_transpose=tiled_n)
    arr = np.random.default_rng(700 + shape[0] * 31 + shape[1]).integers(0, 65536, size=shape, dtype=np.uint16)
    src_buf = cl.Buffer(ctx, mf.READ_ONLY | mf.COPY_HOST_PTR, hostbuf=arr)
    dst_t = cl.Buffer(ctx, mf.READ_WRITE, arr.nbytes)
    dst_n = cl.Buffer(ctx, mf.READ_WRITE, arr.nbytes)
    try:
        flt_t._transpose(src_buf, dst_t, shape[1], shape[0])
        flt_n._transpose(src_buf, dst_n, shape[1], shape[0])
        q.finish()
        expected = np.ascontiguousarray(arr.T)
        np.testing.assert_array_equal(flt_t._download(dst_t, shape[::-1]), expected)
        np.testing.assert_array_equal(flt_n._download(dst_n, shape[::-1]), expected)
    finally:
        src_buf.release(), dst_t.release(), dst_n.release()


@pytest.mark.parametrize("shape", [(2160, 3840, 3), (4320, 7680, 3)])
def test_merge_full_depth_and_begin_merge_4k_8k_admission(monkeypatch, shape):
    h, w, c = shape
    frames = [_make_stub_frame(h, w, c, np.uint16) for _ in range(5)]
    snap = resource_policy.ResourceSnapshot(available_ram=12 * GiB, total_ram=16 * GiB, process_rss=300 * MiB, physical_cores=8, logical_cpus=16, free_vram=7 * GiB, total_vram=8 * GiB, device_kind="GPU")
    monkeypatch.setattr(resource_policy, "probe_resources", lambda *a, **k: snap)
    monkeypatch.setattr(resource_policy, "probe_memory", lambda *a, **k: snap)
    monkeypatch.setattr(_openfocus_gpu, "_free_vram", lambda _d: (7 * GiB, 8 * GiB))
    monkeypatch.setattr(_openfocus_gpu, "_get_or_build_depth_program", lambda cl, dev, ctx: (object(), {}, {}, {}, False))
    m, called = _make_fake_merge(monkeypatch, w, c), []
    monkeypatch.setattr(_openfocus_gpu._GpuB, "depth", lambda self, *a, **k: (called.append(True), np.zeros((h, w), np.uint16))[1])
    depth = np.zeros((h, w), np.uint16)
    with resource_policy.process_budget(resource_policy.ProcessBudget(512 * MiB, 6 * GiB, frame_ram=64 * MiB)):
        assert m.begin_merge(depth, (h, w, c), None) is True
        m.end_merge()
        monkeypatch.setattr(_openfocus_gpu, "_free_vram", lambda _d: (16 * MiB, 8 * GiB))
        assert m.begin_merge(depth, (h, w, c), None) is False and m.full_depth(frames, (h, w, c), None, 17, 1.44, 0, None, None) is None
        monkeypatch.setattr(_openfocus_gpu, "_free_vram", lambda _d: (7 * GiB, 8 * GiB))
        with resource_policy.process_budget(resource_policy.ProcessBudget(32 * MiB, 32 * MiB, frame_ram=32 * MiB)):
            assert m.begin_merge(depth, (h, w, c), None) is False and m.full_depth(frames, (h, w, c), None, 17, 1.44, 0, None, None) is None
        called.clear()
        res = m.full_depth(frames, (h, w, c), None, 17, 1.44, 0, None, None)
        assert len(called) == 1 and res.shape == (h, w)


def test_unified_memory_prefetch_and_resident_upload_charging(monkeypatch):
    from core.source_frames import frame_resolution_bytes
    snap = resource_policy.ResourceSnapshot(available_ram=12 * GiB, total_ram=16 * GiB)
    monkeypatch.setattr(resource_policy, "probe_resources", lambda *a, **k: snap)
    monkeypatch.setattr(resource_policy, "probe_memory", lambda *a, **k: snap)
    monkeypatch.setattr(_openfocus_gpu, "_get_or_build_depth_program", lambda *a: (object(), {}, {}, {}, False))

    shape = (1024, 1024, 3)
    frame = np.zeros(shape, np.uint16)
    merge, modes = _make_fake_merge(monkeypatch, shape[1], shape[2]), []
    merge.device.host_unified_memory = True
    monkeypatch.setattr(_openfocus_gpu._GpuB, "depth", lambda self, *a, prefetch, live_preview=None: (modes.append(prefetch), frame[..., 0])[1])
    for limits in (71 * MiB, 80 * MiB):
        with resource_policy.process_budget(resource_policy.ProcessBudget(limits, limits)):
            assert merge.full_depth([frame, frame], shape, None, 17, 1.44, 0, None, None).shape == shape[:2]
    assert modes == [False, True]

    s2 = (64, 96, 3)
    frames = [np.full(s2, lvl, np.uint16) for lvl in (1000, 30000, 60000)]
    depth = np.zeros(s2[:2], np.float32)
    depth[:, 48:] = 2
    monkeypatch.setattr(_openfocus_gpu, "_free_vram", lambda _d: (7 * GiB, 8 * GiB))
    pw, charged, merges, fixed = _frame_prefetch.prefetch_window, [], [], {}
    monkeypatch.setattr(_frame_prefetch, "prefetch_window", lambda hb, hs, *a, **kw: (charged.append((hs, merges[-1]._merge_ping_pong)), pw(hb, hs, *a, **kw))[1])
    for unified in (False, True):
        m = _make_fake_merge(monkeypatch, s2[1], s2[2])
        m.device.host_unified_memory = unified
        merges.append(m)
        charged.clear()
        with monkeypatch.context() as patch, resource_policy.process_budget(resource_policy.ProcessBudget(4 * GiB, 4 * GiB)):
            patch.setattr(_openfocus_gpu, "Merge", lambda *a: m)
            openfocus_bc.openfocus_b_impl(frames, depth_override=depth, use_gpu=True)
        assert m.used and not m.failed and len(charged) == 1 and charged[0][1]
        fixed[unified] = charged[0][0]
    per_slot = frame_resolution_bytes(frames[0], metadata_only=True) + 2 * frames[0].nbytes
    assert fixed[False] == 2 * per_slot + int(np.prod(s2)) * 2
    assert fixed[True] == fixed[False] + 2 * int(np.prod(s2)) * 2


def test_iter_prefetched_order_context_serial_and_cancel():
    token = _CONTEXT_VAR.set("inherited_ok")
    try:
        worker_threads, seen_ctx = set(), []

        def prepare_ordered(idx, item, cancelled):
            assert not cancelled()
            worker_threads.add(threading.get_ident())
            seen_ctx.append(_CONTEXT_VAR.get())
            if idx in (0, 2):
                time.sleep(0.03 if idx == 0 else 0.02)
            return f"item-{item}"

        assert list(_frame_prefetch._iter_prefetched(range(5), prepare_ordered, enabled=True)) == [(i, f"item-{i}") for i in range(5)]
        assert seen_ctx == ["inherited_ok"] * 5 and len(worker_threads) == 1 and threading.get_ident() not in worker_threads
    finally:
        _CONTEXT_VAR.reset(token)

    inline_threads = []
    assert list(_frame_prefetch._iter_prefetched([10, 20, 30, 40], lambda i, x, _c: (inline_threads.append(threading.get_ident()), x + i)[1], enabled=False)) == [(0, 10), (1, 21), (2, 32), (3, 43)]
    assert set(inline_threads) == {threading.get_ident()}

    serial_threads = []

    @execution_job
    def _serial_job():
        execution._current.get().thread_count = 1
        return list(_frame_prefetch._iter_prefetched(range(4), lambda i, x, _c: (serial_threads.append(threading.get_ident()), x)[1], enabled=True))

    assert _serial_job() == [(i, i) for i in range(4)] and set(serial_threads) == {threading.get_ident()}

    cancel_flag = False
    with pytest.raises(RegistrationCancelled):
        it = _frame_prefetch._iter_prefetched(range(10), lambda i, x, _c: (time.sleep(0.05) if i == 1 else None, x)[1], enabled=True, should_cancel=lambda: cancel_flag)
        assert next(it) == (0, 0)
        cancel_flag = True
        next(it)

    with pytest.raises(RuntimeError, match="boom-2"):
        list(_frame_prefetch._iter_prefetched(range(5), lambda i, x, _c: (_ for _ in ()).throw(RuntimeError("boom-2")) if i == 2 else x, enabled=True))

    it_early = _frame_prefetch._iter_prefetched(range(6), lambda i, x, _c: x, enabled=True)
    assert next(it_early) == (0, 0)
    it_early.close()


@pytest.mark.parametrize("free_mib,max_alloc,error", [
    (5681, 2_146_304_000, None),
    (4300, 2_146_304_000, r"need 3,465,655,780 bytes, limit .*verified free VRAM"),
    (5681, 1_221_083_135, r"needs a 1,221,083,136-byte buffer.*1,221,083,135 bytes"),
    (None, 2_146_304_000, r"free memory is unknown.*need 3,465,655,780 bytes"),
])
def test_gpu_c_full_resolution_admission(monkeypatch, free_mib, max_alloc, error):
    class AllocationReached(Exception):
        pass

    shape = (8736, 11648, 3)
    gpu = _openfocus_gpu_c.GpuC.__new__(_openfocus_gpu_c.GpuC)
    gpu.cl = SimpleNamespace(Buffer=lambda *a: (_ for _ in ()).throw(AllocationReached()))
    gpu.ctx, gpu.mf = None, SimpleNamespace(READ_WRITE=1)
    gpu.device = SimpleNamespace(global_mem_size=8_585_216_000, max_mem_alloc_size=max_alloc, host_unified_memory=False)
    monkeypatch.setattr(resource_policy, "probe_resources", lambda: resource_policy.ResourceSnapshot(available_ram=8 * GiB, total_ram=16 * GiB))
    monkeypatch.setattr(_openfocus_gpu, "_free_vram", lambda _: None if free_mib is None else (free_mib * MiB, 8188 * MiB))
    with pytest.raises(AllocationReached if error is None else _openfocus_gpu.GpuError, match=error):
        gpu._fuse_locked([_make_stub_frame(*shape, dtype=np.uint8)] * 29, shape, None, 4.0, None, None, lambda *_: None)


def test_gpu_c_fallback_logging_and_cancel_before_focus(monkeypatch, caplog):
    from utils.logging_setup import get_logger
    Refused = type("RefusedGpu", (), {"device_name": "OpenCL: test device", "fuse": lambda self, *a, **kw: (_ for _ in ()).throw(_openfocus_gpu.GpuError("need 400 bytes, limit 300 bytes"))})
    frames = [np.full((23, 31, 3), lvl, dtype=np.uint8) for lvl in (42, 82)]
    expected = openfocus_c_impl(frames, thread_count=1, use_gpu=False)
    real_gpu_c = _openfocus_gpu_c.GpuC
    monkeypatch.setattr(_openfocus_gpu_c, "GpuC", Refused)
    monkeypatch.setattr(get_logger(), "propagate", True)
    devices = []
    with caplog.at_level("WARNING", logger="openfocus.fusion_methods.openfocus_bc"):
        actual = openfocus_c_impl(frames, thread_count=1, use_gpu=True, device_callback=devices.append)
    np.testing.assert_array_equal(actual, expected)
    assert devices == ["CPU"]
    (record,) = {e for e in caplog.records if e.name == "openfocus.fusion_methods.openfocus_bc"}
    assert all(s in record.getMessage() for s in ("GPU fallback to CPU", "shape=(23, 31, 3) device=OpenCL: test device", "need 400 bytes, limit 300 bytes"))

    _require_gpu()
    c_frames = _checker_stack(np.random.default_rng(829), 2, 33, 39, 2, np.uint16)
    cancelled, published = False, []
    def progress(done, total):
        nonlocal cancelled
        cancelled = done == total
    with pytest.raises(RegistrationCancelled):
        real_gpu_c().fuse(c_frames, c_frames[0].shape, None, 4.0, should_cancel=lambda: cancelled, progress_callback=progress, focus_callback=lambda *a: published.append(a))
    assert cancelled and not published


@pytest.mark.parametrize("shape", [(1, 1), (23, 31, 3), (67, 99, 3)])
def test_gpu_c_unsmoothed_packed_level_matches_cpu(shape):
    dev_name = _require_gpu()
    rng = np.random.default_rng(451)
    frames = [rng.integers(0, 256, shape, dtype=np.uint8) for _ in range(3)]
    pos_gpu, pos_cpu, devices = [], [], []
    expected = openfocus_c_impl(frames, thread_count=1, blend_smoothing=0.0, use_gpu=False,
                                focus_callback=lambda p, s: pos_cpu.append((p.copy(), s)))
    actual = openfocus_c_impl(frames, thread_count=1, blend_smoothing=0.0, use_gpu=True, device_callback=devices.append, focus_callback=lambda p, s: pos_gpu.append((p.copy(), s)))
    assert devices == [dev_name] and pos_cpu[0][1] == pos_gpu[0][1] == len(frames) - 1
    np.testing.assert_array_equal(actual, expected)
    np.testing.assert_array_equal(pos_gpu[0][0], pos_cpu[0][0])


@pytest.mark.parametrize("dtype", [np.uint8, np.uint16])
@pytest.mark.parametrize("channels", [3, 4])
def test_gpu_c_chunked_readback_parity_and_focus_callback(monkeypatch, dtype, channels):
    _require_gpu()
    frames = _checker_stack(np.random.default_rng(4242 + channels + (0 if dtype == np.uint8 else 99)), 4, 48, 63, channels, dtype)
    cpu_f, gpu_d, gpu_c, devices = [], [], [], []
    out_cpu = openfocus_c_impl([f.copy() for f in frames], use_gpu=False, focus_callback=lambda p, s: cpu_f.append((p.copy(), s)))
    out_def = openfocus_c_impl([f.copy() for f in frames], use_gpu=True, device_callback=devices.append, focus_callback=lambda p, s: gpu_d.append((p.copy(), s)))
    monkeypatch.setattr(_openfocus_gpu_c, "_READBACK_BUFFER_BYTES", 509)
    out_chk = openfocus_c_impl([f.copy() for f in frames], use_gpu=True, device_callback=devices.append, focus_callback=lambda p, s: gpu_c.append((p.copy(), s)))
    assert len(devices) == 2 and all(d.startswith("OpenCL: ") for d in devices)
    np.testing.assert_array_equal(out_chk, out_def)
    assert len(gpu_c) == len(gpu_d) == len(cpu_f) == 1 and gpu_c[0][1] == gpu_d[0][1] == cpu_f[0][1] == len(frames) - 1
    np.testing.assert_array_equal(gpu_c[0][0], gpu_d[0][0])
    np.testing.assert_array_equal(gpu_c[0][0], cpu_f[0][0])
    assert float(np.max(np.abs(out_chk.astype(np.float64) - out_cpu.astype(np.float64)))) <= (1e-2 if dtype == np.uint16 else 1.0)


@pytest.mark.parametrize("alg", ["openfocus_a", "openfocus_b", "openfocus_c"])
@pytest.mark.parametrize("exposure_match", [False, True])
def test_multithread_single_strip_tiff_gpu_vs_cpu_parity(tmp_path, alg, exposure_match):
    _require_gpu()
    tifffile = pytest.importorskip("tifffile")
    frames = _checker_stack(np.random.default_rng(9001 if exposure_match else 9000), 4, 64, 80, 3, np.uint16)
    paths = []
    for idx, frame in enumerate(frames):
        p = str(tmp_path / f"frame_{idx:03d}.tif")
        tifffile.imwrite(p, frame, photometric="rgb", compression=None, rowsperstrip=frame.shape[0])
        paths.append(p)
    loader = ImageStackLoader()
    ok1, m1, loaded_gpu, _ = loader.load_from_filepaths(paths)
    ok2, m2, loaded_cpu, _ = loader.load_from_filepaths(paths)
    assert ok1 and ok2, (m1, m2)
    f_gpu = MultiFocusFusion(algorithm=alg, use_gpu=True, exposure_match=exposure_match, base_frame="none", sort_mode="off")
    out_gpu = f_gpu.fuse(loaded_gpu)
    out_cpu = MultiFocusFusion(algorithm=alg, use_gpu=False, exposure_match=exposure_match, base_frame="none", sort_mode="off").fuse(loaded_cpu)
    assert f_gpu.get_info()["device"].startswith("OpenCL: ") and out_gpu.shape == out_cpu.shape
    # OpenFocus A's float32 [0, 255] exit may differ from the OpenCL kernels by
    # a few float32 ulps (the NumPy response mirror is not bit-identical).
    bound = {"openfocus_a": 1e-3, "openfocus_c": 2e-2}.get(alg, 1e-4)
    assert float(np.max(np.abs(out_gpu.astype(np.float64) - out_cpu.astype(np.float64)))) <= bound
