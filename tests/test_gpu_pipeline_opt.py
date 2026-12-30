"""GPU-first defaults, OpenCL device ranking, binary cache, and adaptive resource-scheduling tests."""
from __future__ import annotations

from dataclasses import replace
import hashlib
import inspect
import os
import threading
from types import SimpleNamespace

import cv2
import numpy as np
import pytest

from constants import FRAME_RAM_BUDGET_BYTES
from core import openfocus_alignment, registration, resource_policy
from core.multi_focus_fusion import MultiFocusFusion
from core.render_preflight import estimate_render_memory
from core.source_frames import SourceFrame, process_frame, scan_source, without_source_cache_growth
from fusion_methods import _frame_prefetch, _openfocus_gpu
from fusion_methods._openfocus_execution import serial_execution_scope
from fusion_methods.openfocus_a import openfocus_a_impl
from fusion_methods.openfocus_bc import openfocus_b_impl, openfocus_c_impl
from tests._support import FakeClock

_GIB = 1024 ** 3
_MIB = 1024 ** 2


def _require_opencl_gpu():
    device_name = _openfocus_gpu.probe_device_name()
    if not device_name:
        pytest.skip("OpenCL GPU unavailable")
    return device_name


def _snap(available_gib_or_bytes, total_gib_or_bytes=16 * _GIB, cores=8, threads=16, **kw):
    return resource_policy.ResourceSnapshot(
        available_ram=available_gib_or_bytes,
        total_ram=total_gib_or_bytes,
        physical_cores=cores,
        logical_cpus=threads,
        **kw,
    )


def _reserve(total_ram):
    return max(
        resource_policy.RESERVE_BYTES,
        min(int(resource_policy.RESERVE_RATIO * total_ram), resource_policy.RESERVE_CAP_BYTES),
    )


def _write_images(tmp_path, prefix, arrays):
    paths = []
    for idx, arr in enumerate(arrays):
        path = tmp_path / f"{prefix}_{idx}.png"
        assert cv2.imwrite(str(path), arr)
        paths.append(path)
    return paths


def _fake_opencl(*devices):
    return SimpleNamespace(
        get_platforms=lambda: [SimpleNamespace(get_devices=lambda device_type: list(devices))],
        device_type=SimpleNamespace(GPU=4),
        Error=RuntimeError,
    )


def _fake_gpu(name, gib, *, unified=False, compute_units=32):
    return SimpleNamespace(
        type=4,
        available=True,
        compiler_available=True,
        host_unified_memory=unified,
        global_mem_size=gib * _GIB,
        max_compute_units=compute_units,
        name=name,
    )


def _record_free_vram(monkeypatch, readings):
    queried = []

    def free_vram(device):
        queried.append(device.name)
        reading = readings[device.name]
        if isinstance(reading, Exception):
            raise reading
        return reading

    monkeypatch.setattr(_openfocus_gpu, "_free_vram", free_vram)
    return queried


# --- GPU defaults, OpenCL device ranking, buffer release, and tiled pool cap --

def test_opencl_device_ranking_and_edge_cases(monkeypatch):
    from fusion_methods._openfocus_gpu import _device

    integrated = _fake_gpu("Integrated GPU", 8, unified=True)
    discrete_small = _fake_gpu("Discrete Small", 4, compute_units=16)
    discrete_large = _fake_gpu("Discrete Large", 8, compute_units=24)
    platforms = [
        SimpleNamespace(get_devices=lambda device_type: [integrated]),
        SimpleNamespace(get_devices=lambda device_type: [discrete_small, discrete_large]),
    ]
    cl = SimpleNamespace(get_platforms=lambda: platforms, device_type=SimpleNamespace(GPU=4), Error=RuntimeError)
    assert _device(cl) is discrete_large

    minimal = SimpleNamespace(type=4, available=True, compiler_available=True, name="Minimal")
    assert _device(_fake_opencl(minimal)) is minimal

    class PlatformError(RuntimeError):
        code = -1001

    cl_none = SimpleNamespace(
        get_platforms=lambda: (_ for _ in ()).throw(PlatformError("PLATFORM_NOT_FOUND_KHR")),
        Error=PlatformError,
        status_code=SimpleNamespace(PLATFORM_NOT_FOUND_KHR=-1001),
    )
    assert _device(cl_none) is None

    unread = _fake_gpu("Discrete 16 GB", 16)
    readable = _fake_gpu("Discrete 12 GB", 12)
    igpu = _fake_gpu("Integrated", 32, unified=True)
    queried = _record_free_vram(monkeypatch, {unread.name: None, readable.name: (6 * _GIB, 12 * _GIB)})
    assert _device(_fake_opencl(igpu, unread, readable)) is readable
    assert queried == [unread.name, readable.name]

    small = _fake_gpu("Discrete 8 GB", 8)
    large = _fake_gpu("Discrete 12 GB", 12)
    readings = {small.name: (4 * _GIB, 8 * _GIB), large.name: (1 * _GIB, 12 * _GIB)}
    _record_free_vram(monkeypatch, readings)
    assert _device(_fake_opencl(small, large)) is small
    readings[large.name] = (7 * _GIB, 12 * _GIB)
    assert _device(_fake_opencl(small, large)) is large

    large16 = _fake_gpu("Discrete 16 GB", 16)
    q_err = _record_free_vram(monkeypatch, {small.name: None, large16.name: RuntimeError("driver query failed")})
    assert _device(_fake_opencl(small, large16)) is large16 and len(q_err) == len(set(q_err))

    q_single = _record_free_vram(monkeypatch, {large16.name: None, igpu.name: None})
    assert _device(_fake_opencl(large16)) is large16
    assert _device(_fake_opencl(igpu, large16)) is large16
    assert q_single == []


def test_switching_adapters_releases_idle_buffers_but_preserves_active_ones(monkeypatch):
    from fusion_methods import _openfocus_gpu_base as base

    released = []
    cl = _fake_opencl()
    cl.Context = lambda devices: object()
    cl.Buffer = lambda context, flags, size: SimpleNamespace(size=size, release=lambda: released.append(size))
    monkeypatch.setattr(_openfocus_gpu, '_SHARED_CONTEXT', None)
    monkeypatch.setattr(_openfocus_gpu, '_BUFFER_POOLS', {}, raising=False)
    first, second = _fake_gpu('First', 8), _fake_gpu('Second', 8)
    _record_free_vram(monkeypatch, {first.name: (4 * _GIB, 8 * _GIB)})
    ctx = base._get_shared_context(cl, first)
    pool = base._get_buffer_pool(cl, ctx, first)
    active = pool.acquire(ctx, 1, 1024)
    pool.release(pool.acquire(ctx, 1, 2048))
    assert released == []
    base._get_shared_context(cl, second)
    assert released == [2048]
    pool.release(active)
    assert released == [2048, 1024]
    assert base._get_buffer_pool(cl, ctx, first) is None


def test_gpu_first_api_defaults():
    from core.background_fill import _replace_background, focus_measures
    from core.depth_map import compute_focus_index
    from core.multi_focus_fusion import fuse_images
    from core.registration import ImageRegistration, _align_ecc_impl, _align_homography_impl
    from fusion_methods.openfocus_depth import depth_map
    from utils.retouch import RetouchDocument

    assert MultiFocusFusion().use_gpu is True
    reg = ImageRegistration("ecc")
    assert reg.accelerate_ecc is True and reg.use_gpu is False

    for fn, param in (
        (fuse_images, "use_gpu"), (openfocus_a_impl, "use_gpu"),
        (openfocus_b_impl, "use_gpu"), (openfocus_c_impl, "use_gpu"),
        (depth_map, "use_gpu"), (compute_focus_index, "use_gpu"),
        (_align_ecc_impl, "accelerate_ecc"), (_align_homography_impl, "accelerate_warp"),
        (focus_measures, "use_gpu"), (_replace_background, "use_gpu"),
        (RetouchDocument.auto_background, "use_gpu"),
    ):
        assert inspect.signature(fn).parameters[param].default is True, f"{fn.__name__}.{param}"


def test_release_buffers_handles_nested_duplicates_and_errors():
    from fusion_methods._openfocus_gpu import _PreviewPlaneReader, _release_buffers

    calls = []

    class DummyBuffer:
        def __init__(self, fail=False):
            self.fail = fail

        def release(self):
            calls.append(id(self))
            if self.fail:
                raise RuntimeError("already released")

    shared, broken = DummyBuffer(), DummyBuffer(fail=True)
    _release_buffers([shared, (shared, broken), {"a": shared, "b": None}])
    assert len(calls) == 2

    reader = _PreviewPlaneReader(None, None, None, None, (8, 8), np.uint16)
    reader._buffer = DummyBuffer()
    reader.close()
    assert reader._buffer is None and len(calls) == 3


def test_tiled_openfocus_b_forwards_use_gpu_and_caps_worker_pool(monkeypatch):
    from concurrent import futures
    from core import multi_focus_fusion as mff
    from fusion_methods import openfocus_a, openfocus_depth

    seen = {}

    def fake_depth_map(images, *args, **kwargs):
        seen["use_gpu"] = kwargs.get("use_gpu")
        seen["device_callback"] = kwargs.get("device_callback")
        return np.zeros(images[0].shape[:2], dtype=np.uint16)

    monkeypatch.setattr(openfocus_depth, "depth_map", fake_depth_map)
    frames = [np.full((48, 48, 3), 100 + i * 10, dtype=np.uint8) for i in range(3)]
    out_b = mff.MultiFocusFusion(
        algorithm="openfocus_b", use_gpu=True, exposure_match=False,
        tile_enabled=True, tile_block_size=32, tile_overlap=8, tile_threshold=16,
    ).fuse(frames, thread_count=1)
    assert out_b.shape == (48, 48, 3) and seen["use_gpu"] is True and callable(seen["device_callback"])

    worker_counts = []
    monkeypatch.setattr(mff, "ensure_openfocus_gpu_available", lambda: True)
    monkeypatch.setattr(openfocus_a, "openfocus_a_impl", lambda crops, *a, **kw: np.zeros(crops[0].shape, dtype=np.uint8))
    orig_pool = futures.ThreadPoolExecutor

    class TrackingPool(orig_pool):
        def __init__(self, max_workers=None, *args, **kwargs):
            worker_counts.append(max_workers)
            super().__init__(max_workers=max_workers, *args, **kwargs)

    monkeypatch.setattr(futures, "ThreadPoolExecutor", TrackingPool)
    frames64 = [np.full((64, 64, 3), 80 + i * 5, dtype=np.uint8) for i in range(3)]
    fusion_a = mff.MultiFocusFusion(
        algorithm="openfocus_a", use_gpu=True, exposure_match=False,
        tile_enabled=True, tile_block_size=24, tile_overlap=4, tile_threshold=16,
    )
    fusion_a._calculate_optimal_thread_count = lambda *a, **kw: 8
    assert fusion_a.fuse(frames64, thread_count=8).shape == (64, 64, 3)
    assert worker_counts and max(worker_counts) <= 2


# --- Prefetching, weak iGPU filter, and OpenCL binary cache ------------------

def test_prefetch_window_and_multi_worker_order(monkeypatch):
    monkeypatch.setattr(os, "cpu_count", lambda: 8)
    assert _frame_prefetch.prefetch_window(1000, 950, 100, 10) == 0
    assert _frame_prefetch.prefetch_window(1000, 500, 100, 10, thread_count=1) == 0
    assert _frame_prefetch.prefetch_window(1000, 500, 100, 10, thread_count=2) == 1
    assert _frame_prefetch.prefetch_window(1000, 500, 100, 3) == 2
    assert _frame_prefetch.prefetch_window(2000, 100, 100, 12, max_slots=3) <= 3
    # max_slots=6 stays thread-constrained
    assert _frame_prefetch.prefetch_window(2000, 100, 100, 12, max_slots=6, thread_count=1) == 0
    assert _frame_prefetch.prefetch_window(2000, 100, 100, 12, max_slots=6, thread_count=2) == 1
    # memory boundary: exactly one frame fits, one byte short
    assert _frame_prefetch.prefetch_window(600, 500, 100, 10) == 1
    assert _frame_prefetch.prefetch_window(599, 500, 100, 10) == 0

    active, peak_active = 0, 0
    lock, barrier = threading.Lock(), threading.Event()

    def prepare(index, item, cancelled):
        nonlocal active, peak_active
        assert not cancelled()
        with lock:
            active += 1
            peak_active = max(peak_active, active)
            if peak_active >= 2:
                barrier.set()
        barrier.wait(timeout=1.0)
        with lock:
            active -= 1
        return index, item * 10

    items = list(range(6))
    seen = list(_frame_prefetch._iter_prefetched(items, prepare, enabled=True, max_in_flight=3))
    assert seen == [(i, (i, i * 10)) for i in items] and peak_active >= 2

    with serial_execution_scope(None):
        single = list(_frame_prefetch._iter_prefetched([1, 2, 3], lambda idx, val, _c: val + 1, enabled=True, max_in_flight=3))
    assert single == [(0, 2), (1, 3), (2, 4)]


def test_weak_integrated_gpu_filter(monkeypatch):
    weak = _fake_gpu("Weak iGPU", 4, unified=True, compute_units=8)
    strong_igpu = _fake_gpu("Strong iGPU", 4, unified=True, compute_units=24)
    discrete = _fake_gpu("Discrete GPU", 8, unified=False, compute_units=4)
    mock_default = SimpleNamespace(host_unified_memory=True, max_compute_units=0)

    apple_m1 = _fake_gpu("Apple M1", 16, unified=True, compute_units=8)
    monkeypatch.setattr(os, "cpu_count", lambda: 16)
    monkeypatch.setattr("core._native.native_available", lambda: True)
    assert _openfocus_gpu._is_weak_integrated_gpu(weak) is True
    assert _openfocus_gpu._is_weak_integrated_gpu(apple_m1) is False
    assert _openfocus_gpu._is_weak_integrated_gpu(strong_igpu) is False
    assert _openfocus_gpu._is_weak_integrated_gpu(discrete) is False
    assert _openfocus_gpu._is_weak_integrated_gpu(mock_default) is False

    monkeypatch.setattr(os, "cpu_count", lambda: 4)
    assert _openfocus_gpu._is_weak_integrated_gpu(weak) is False


def test_darwin_free_vram_clamped_by_available_ram(monkeypatch):
    from core import resource_policy
    from fusion_methods import _openfocus_gpu_base as gb
    dev = SimpleNamespace(vendor_id=0x1027F00, global_mem_size=16 * 1024 ** 3, name="Apple M2")
    monkeypatch.setattr(gb.sys, "platform", "darwin")
    monkeypatch.setattr(resource_policy, "probe_memory", lambda: SimpleNamespace(available_ram=6 * 1024 ** 3))
    free, total = gb._free_vram_impl(dev)
    assert total == 16 * 1024 ** 3
    assert free == 6 * 1024 ** 3


def test_opencl_binary_disk_cache_hit_miss_and_corrupt_recovery(tmp_path, monkeypatch):
    monkeypatch.setenv("OPENFOCUS_OPENCL_CACHE_DIR", str(tmp_path))
    monkeypatch.delenv("PYOPENCL_BUILD_OPTIONS", raising=False)
    builds = []

    class FakeProgram:
        def __init__(self, ctx, *args):
            self.args = args

        def build(self, options=None):
            builds.append(("source", self.args[0]) if len(self.args) == 1 else ("binary", self.args[1]))
            return self

        def get_info(self, info_key):
            assert info_key == "BINARIES"
            return [b"compiled-opencl-binary"]

    class CorruptFallbackProgram(FakeProgram):
        def build(self, options=None):
            if len(self.args) == 2:
                raise RuntimeError("corrupt binary")
            return super().build(options=options)

    fake_cl = SimpleNamespace(Program=FakeProgram, program_info=SimpleNamespace(BINARIES="BINARIES"))
    device = SimpleNamespace(name="TestGPU", vendor="TestVendor", driver_version="1.0", version="OpenCL 3.0")

    prog1 = _openfocus_gpu._build_cached_program(fake_cl, device, "ctx", "__kernel void k() {}")
    cached_files = list(tmp_path.glob("*.clbin"))
    assert builds == [("source", "__kernel void k() {}")] and len(cached_files) == 1
    assert prog1.args == ("__kernel void k() {}",)

    prog2 = _openfocus_gpu._build_cached_program(fake_cl, device, "ctx", "__kernel void k() {}")
    assert builds[-1] == ("binary", [b"compiled-opencl-binary"])
    assert prog2.args == ([device], [b"compiled-opencl-binary"])

    cached_files[0].write_bytes(b"corrupt")
    fake_cl.Program = CorruptFallbackProgram
    _openfocus_gpu._build_cached_program(fake_cl, device, "ctx", "__kernel void k() {}")
    assert builds[-1] == ("source", "__kernel void k() {}") and cached_files[0].read_bytes() == b"compiled-opencl-binary"

    fake_cl.Program = FakeProgram
    monkeypatch.setenv("PYOPENCL_BUILD_OPTIONS", "-D CACHE_VARIANT=1")
    _openfocus_gpu._build_cached_program(fake_cl, device, "ctx", "__kernel void k() {}")
    assert builds[-1] == ("source", "__kernel void k() {}") and len(list(tmp_path.glob("*.clbin"))) == 2

    device.platform = SimpleNamespace(name="Second OpenCL platform", vendor="TestVendor", version="OpenCL 3.0")
    _openfocus_gpu._build_cached_program(fake_cl, device, "ctx", "__kernel void k() {}")
    assert builds[-1] == ("source", "__kernel void k() {}") and len(list(tmp_path.glob("*.clbin"))) == 3


# --- Alignment digest validation & Perspective GPU VRAM TTL ------------------

def test_file_backed_alignment_rejects_changed_pixels_with_same_stamp(tmp_path):
    path = tmp_path / "source.bmp"
    pixels = np.random.default_rng(7).integers(0, 256, (512, 512, 3), dtype=np.uint8)
    assert cv2.imwrite(str(path), pixels)
    source = scan_source(str(path), header_only=True)[0]
    stat = path.stat()
    with without_source_cache_growth():
        transform = openfocus_alignment.estimate_alignment_plan([source]).transforms[0]
        assert transform.source.digest_kind == "file"
        assert transform.source.sha256 == hashlib.sha256(path.read_bytes()).hexdigest()
        np.testing.assert_array_equal(
            openfocus_alignment.apply_alignment_region(source, transform, 128, 128, 16, 16),
            pixels[128:144, 128:144],
        )
        pixels[128, 128] ^= 255
        assert cv2.imwrite(str(path), pixels)
        os.utime(path, ns=(stat.st_atime_ns, stat.st_mtime_ns))
        assert (path.stat().st_size, path.stat().st_mtime_ns) == source.fingerprint
        with pytest.raises(ValueError, match="Alignment source pixels changed"):
            openfocus_alignment.apply_alignment_region(source, transform, 128, 128, 16, 16)


@pytest.mark.parametrize("replace_file", [False, True])
def test_scope_remembers_an_unchanged_source_digest_and_rejects_same_stamp_changes(tmp_path, monkeypatch, replace_file):
    from core import frame_resolution_cache, source_frames

    path = tmp_path / "source.bmp"
    pixels = np.random.default_rng(7).integers(0, 256, (512, 512, 3), dtype=np.uint8)
    assert cv2.imwrite(str(path), pixels)
    source = scan_source(str(path), header_only=True)[0]
    if source_frames._file_generation_at(source.path) is None:
        pytest.skip("requires a file identity with a change time")
    hashes = []
    real_digest = openfocus_alignment._file_digest
    monkeypatch.setattr(openfocus_alignment, "_file_digest", lambda t, sc: (hashes.append(t), real_digest(t, sc))[1])
    with frame_resolution_cache.render_scope([source]):
        transform = openfocus_alignment.estimate_alignment_plan([source]).transforms[0]
        assert transform.source.digest_kind == "file" and len(hashes) == 1
        for left, top in ((128, 128), (64, 64), (300, 200)):
            region = openfocus_alignment.apply_alignment_region(source, transform, left, top, 16, 16)
            np.testing.assert_array_equal(region, pixels[top : top + 16, left : left + 16])
        assert len(hashes) == 1

        stamp = os.stat(path)
        modified = pixels.copy()
        modified[0, 0] ^= 255
        target = tmp_path / "replacement.bmp" if replace_file else path
        assert cv2.imwrite(str(target), modified)
        os.utime(target, ns=(stamp.st_atime_ns, stamp.st_mtime_ns))
        if replace_file:
            os.replace(target, path)
        assert (os.stat(path).st_size, os.stat(path).st_mtime_ns) == source.fingerprint
        with pytest.raises(ValueError, match="Alignment source pixels changed"):
            openfocus_alignment.apply_alignment_region(source, transform, 128, 128, 16, 16)
        assert len(hashes) == 2
    with pytest.raises(ValueError, match="Alignment source pixels changed"):
        openfocus_alignment.apply_alignment_region(source, transform, 128, 128, 16, 16)
    assert len(hashes) == 3


def test_perspective_gpu_vram_ttl_and_missing_read_retry(monkeypatch):
    from core import _perspective_gpu

    clock = FakeClock(100.0)
    available = [1024]
    reads = []

    def query(_device):
        reads.append(available[0])
        return available[0], 8 << 30

    monkeypatch.setattr(_perspective_gpu.time, "monotonic", clock.monotonic)
    monkeypatch.setattr(_perspective_gpu, "_free_vram", query)
    monkeypatch.setattr(resource_policy, "vram_budget", lambda snapshot: snapshot.free_vram)

    gpu = _perspective_gpu.ExactPerspectiveGpu()
    gpu._device = SimpleNamespace(max_mem_alloc_size=1 << 30)
    inverse = np.eye(3, dtype=np.float64)
    plan = lambda side: gpu._plan_bands(inverse, (0, 0, side, side), (512, 512), 3, 1, 0)  # noqa: E731

    assert plan(8) is not None
    clock.advance(1.0)
    assert plan(8) is not None and reads == [1024]

    available[0] = 2 * _MIB
    bands, *_ = plan(512)
    assert sum(band[1] for band in bands) == 512 and reads == [1024, available[0]]

    clock.advance(2.5)
    assert plan(512) is not None and reads == [1024, available[0], available[0]]
    gpu.close()
    assert gpu._vram_cache is None

    clock2 = FakeClock(10.0)
    readings = iter([None, None, (2 << 30, 4 << 30)])
    monkeypatch.setattr(_perspective_gpu.time, "monotonic", clock2.monotonic)
    monkeypatch.setattr(_perspective_gpu, "_MIN_PIXELS", 0)
    monkeypatch.setattr(_perspective_gpu, "_free_vram", lambda _dev: next(readings))
    monkeypatch.setattr(
        _perspective_gpu,
        "_verified_program",
        lambda cl, device, *, inverse_map=False: (None, None, {}, SimpleNamespace(size=0), SimpleNamespace(size=0)),
    )
    gpu2 = _perspective_gpu.ExactPerspectiveGpu()
    gpu2._cl = object()
    gpu2._device = SimpleNamespace(max_mem_alloc_size=1 << 30)
    gpu2._round_mode = lambda: 0
    image = np.zeros((32, 32), np.uint8)
    for dt in (1.0, 2.0):
        assert gpu2.warp(image, inverse, (32, 32), None) is None
        clock2.advance(dt)
    assert gpu2.warp(image, inverse, (32, 32), None) is None
    assert next(readings) == (2 << 30, 4 << 30)


# --- Streaming, staging, preflight, and low-RAM degradation ------------------

def test_openfocus_b_processed_disk_stack_stages_once_and_skips_when_tight(tmp_path, monkeypatch):
    from core import frame_storage, source_frames

    rng = np.random.default_rng(11)
    paths = _write_images(tmp_path, "stack", [rng.integers(0, 255, (1800, 1800, 3), dtype=np.uint8) for _ in range(4)])
    resolve_counts = [0] * len(paths)

    def make_op(idx):
        def op(arr):
            resolve_counts[idx] += 1
            return arr
        return op

    sources = [process_frame(scan_source(str(p), header_only=True)[0], make_op(i)) for i, p in enumerate(paths)]
    merger = MultiFocusFusion(algorithm="openfocus_b", use_gpu=False, tile_enabled=False, exposure_match=False,
                              fusion_parameters={"edge_detail": False})      # it looks for hot pixels in the files
    merger.align_images = lambda *args, **kwargs: None
    assert merger.fuse(sources).shape == (1800, 1800, 3)
    assert all(c == 1 for c in resolve_counts)

    tight_paths = _write_images(tmp_path, "tight", [np.zeros((1800, 1800, 3), dtype=np.uint8)] * 2)
    s0, s1 = (scan_source(str(p), header_only=True)[0] for p in tight_paths)
    tight_sources = [process_frame(s, lambda x: x) for s in (s0, s1, s0, s1)]
    staged = []
    monkeypatch.setattr(source_frames, "materialize_for_repeated_access", lambda srcs, *a, **kw: staged.append(len(srcs)) or srcs)
    monkeypatch.setattr(frame_storage, "assess_scratch", lambda *a, **kw: {"status": "advisory"})
    merger2 = MultiFocusFusion(algorithm="openfocus_b", use_gpu=False, tile_enabled=False)
    merger2.align_images = lambda *args, **kwargs: None
    merger2.fuse(tight_sources)
    assert staged == []


def test_preflight_8k_300_frames_no_false_ram_warning(monkeypatch):
    snapshot = _snap(6 * _GIB, 16 * _GIB)
    monkeypatch.setattr(resource_policy, "probe_resources", lambda kind="CPU": snapshot)
    frame_8k = SourceFrame("frame_000.png", 0, (4320, 7680, 3), np.dtype("uint8"), None, (12 * _MIB, 0))

    est_10 = estimate_render_memory([frame_8k] * 10, "openfocus_b", {}, register=True, alignment="ecc")
    est_300 = estimate_render_memory([frame_8k] * 300, "openfocus_b", {}, register=True, alignment="ecc")
    assert not est_300.ram_short and est_300.registration_ram < _GIB
    # Only the contrast grids grow with the photo count, up to the shared RAM cap.
    assert 0 <= est_300.fusion_ram - est_10.fusion_ram <= FRAME_RAM_BUDGET_BYTES

    for width in (1024, 7680):
        ecc, homography, both = (
            estimate_render_memory([frame_8k] * 300, "openfocus_b", {}, register=True, alignment=al, downscale_width=width)
            for al in ("ecc", "homography", "both")
        )
        assert both.registration_ram == max(ecc.registration_ram, homography.registration_ram)
        if width == 1024:
            assert ecc.registration_ram == est_300.registration_ram
        else:
            assert not both.ram_short and both.registration_ram == ecc.registration_ram > est_300.registration_ram

    for algo in ("openfocus_a", "openfocus_c"):
        assert not estimate_render_memory([frame_8k] * 300, algo, {}, register=True, alignment="openfocus").ram_short


@pytest.mark.parametrize("alignment", ["ecc", "both", "openfocus"])
def test_preflight_uses_imported_jpeg_metadata(monkeypatch, tmp_path, alignment):
    from PIL import Image

    path = str(tmp_path / "imported.jpg")
    frame = SourceFrame(path, 0, (4320, 7680, 3), np.dtype("uint8"), None, (12 * _MIB, 0), _jpeg_components=3, _jpeg_single_scan=True)
    orig_getsize = os.path.getsize
    monkeypatch.setattr(os.path, "getsize", lambda c: pytest.fail("queried JPEG") if c == path else orig_getsize(c))
    monkeypatch.setattr(Image, "open", lambda *a, **kw: pytest.fail("opened JPEG"))
    estimate = estimate_render_memory([frame] * 300, "openfocus_b", {}, register=True, alignment=alignment)
    assert 0 < estimate.registration_ram < _GIB


def test_openfocus_low_ram_retry_keeps_rejection_for_resized_and_degrades_serial(monkeypatch):
    from core import multi_focus_fusion as mff
    from core.algorithm_adapters import openfocus_b_resources

    frames = [np.full((64, 64, 3), 20 + i * 30, np.uint8) for i in range(4)]
    fixed, per_worker = openfocus_b_resources(128, 128, {}, len(frames))
    floor = fixed + min(per_worker, 128 * 128 * 64)
    resize_bytes = (64 * 64 + 128 * 128) * 3 * 8
    monkeypatch.setattr(mff, "memory_budget_bytes", lambda: floor + resize_bytes // 2)
    events, calls = [], []
    monkeypatch.setattr(mff, "log_action", lambda event, **kw: events.append(event))
    original_plan = resource_policy.plan_execution
    rejection = resource_policy.ResourceLimitError("first plan rejected")

    def first_plan_rejects(workload, **kwargs):
        if workload.algorithm == "openfocus_b":
            calls.append(kwargs.get("user_threads"))
            if len(calls) == 1:
                raise rejection
        return original_plan(workload, **kwargs)

    monkeypatch.setattr(resource_policy, "plan_execution", first_plan_rejects)
    fusion = MultiFocusFusion("openfocus_b", use_gpu=False, tile_enabled=False, exposure_match=False)
    with pytest.raises(resource_policy.ResourceLimitError) as rejected:
        fusion.fuse(frames, img_resize=(128, 128))
    assert rejected.value is rejection and len(calls) == 1 and "openfocus_low_ram_degrade" not in events

    calls.clear()
    assert fusion.fuse(frames, thread_count=4).shape == (64, 64, 3)
    assert calls[1] == 1 and "openfocus_low_ram_degrade" in events

    monkeypatch.setattr(mff, "memory_budget_bytes", lambda: 0)
    with pytest.raises(resource_policy.ResourceLimitError):
        fusion.fuse(frames, thread_count=4)


def test_openfocus_low_ram_retry_releases_source_cache_before_rejecting(monkeypatch):
    from core import multi_focus_fusion as mff, source_frames

    rng = np.random.default_rng(43)
    frames = [rng.integers(0, 256, (64, 64, 3), dtype=np.uint8) for _ in range(4)]
    roomy = _snap(6 * _GIB, 8 * _GIB, cores=4, threads=8)
    squeezed = replace(roomy, commit_headroom=0)
    assert squeezed.ram_known and resource_policy.ram_ceiling(squeezed) == 0
    pressure, released = [], []
    clear = source_frames.SOURCE_CACHE.clear

    def release():
        if pressure:
            released.append(True)
        clear()

    monkeypatch.setattr(source_frames.SOURCE_CACHE, "clear", release)
    probe = lambda *a, **kw: squeezed if pressure and not released else roomy  # noqa: E731
    monkeypatch.setattr(resource_policy, "probe_resources", probe)
    monkeypatch.setattr(resource_policy, "probe_memory", probe)
    fusion = MultiFocusFusion("openfocus_b", use_gpu=False, tile_enabled=False, exposure_match=False)
    expected = fusion.fuse(frames, thread_count=4)

    original_plan = resource_policy.plan_execution
    threads = []

    def tight_plan(workload, **kwargs):
        if workload.algorithm == "openfocus_b":
            threads.append(kwargs.get("user_threads"))
            if len(threads) == 1:
                pressure.append(True)
                raise resource_policy.ResourceLimitError("tight memory simulation")
        return original_plan(workload, **kwargs)

    monkeypatch.setattr(resource_policy, "plan_execution", tight_plan)
    events = []
    monkeypatch.setattr(mff, "log_action", lambda event, **kw: events.append(event))
    result = fusion.fuse(frames, thread_count=4)
    assert released and len(threads) >= 2 and threads[1] == 1 and "openfocus_low_ram_degrade" in events
    np.testing.assert_array_equal(result, expected)

    pressure.clear()
    released.clear()
    threads.clear()
    squeezed = resource_policy.ResourceSnapshot()
    with pytest.raises(resource_policy.ResourceLimitError):
        fusion.fuse(frames, thread_count=4)
    assert not released


def test_ecc_plan_fallbacks(monkeypatch):
    frames = [np.broadcast_to(np.zeros((1, 1, 3), np.uint8), (4320, 7680, 3))] * 4
    native_snap = _snap(4 * _GIB, 16 * _GIB)
    monkeypatch.setattr(resource_policy, "probe_resources", lambda *a, **kw: native_snap)
    gpu = registration._plan_deferred_ecc(frames, 1024, True, "balanced", None, None)
    cpu_only = registration._plan_deferred_ecc(frames, 1024, False, "balanced", None, None)
    assert cpu_only.accelerate_ecc is False and gpu.prepare_bytes > cpu_only.prepare_bytes
    min_cpu = 2 * 6 * (576 * 1024) + max(cpu_only.prepare_bytes, cpu_only.solve_bytes)
    # The issue-808 clamp keeps the free-RAM reserve at half of 1.5 GiB + min_cpu, so the
    # commit headroom pins the ceiling at min_cpu + 4 MiB like the old reserve-minus did.
    tight_snap = replace(native_snap, available_ram=_reserve(native_snap.total_ram) + min_cpu + 4 * _MIB,
                         commit_headroom=min_cpu + 4 * _MIB)
    monkeypatch.setattr(resource_policy, "probe_resources", lambda *a, **kw: tight_snap)
    assert registration._plan_deferred_ecc(frames, 1024, True, "balanced", None, None).accelerate_ecc is False

    frame = np.zeros((576, 1024, 3), np.uint8)
    monkeypatch.setattr(resource_policy, "probe_resources",
                        lambda: _snap(_GIB + 48 * _MIB, 4 * _GIB, commit_headroom=48 * _MIB))
    monkeypatch.setattr(registration, "_load_ecc_native", lambda: object())
    with pytest.raises(resource_policy.ResourceLimitError):
        registration._plan_deferred_ecc([frame, frame], 1024, False, "balanced", None, None)


# --- OpenFocus A/B/C OpenCL parity, cancellation, and spill ------------------

@pytest.mark.parametrize("algo", ["a", "b", "c"])
def test_openfocus_abc_gpu_ping_pong_matches_cpu(algo):
    device_name = _require_opencl_gpu()
    rng = np.random.default_rng(101)
    base = rng.integers(20, 235, (128, 128, 3), dtype=np.uint8)
    frames = []
    for k in range(6):
        shifted = base.copy()
        y0, x0 = 16 + k * 8, 16 + k * 8
        shifted[y0 : y0 + 32, x0 : x0 + 32] = rng.integers(0, 255, (32, 32, 3), dtype=np.uint8)
        frames.append(shifted)

    fuse = {"a": openfocus_a_impl, "b": openfocus_b_impl, "c": openfocus_c_impl}[algo]
    cpu = fuse(frames, use_gpu=False)
    devices = []
    gpu = fuse(frames, use_gpu=True, device_callback=devices.append)
    assert devices == [device_name]
    assert int(np.abs(cpu.astype(np.int32) - gpu.astype(np.int32)).max()) <= 1


def test_openfocus_b_gpu_direct_u8_readback_and_cancellation(monkeypatch):
    _require_opencl_gpu()
    from fusion_methods import openfocus_bc

    frames = [np.random.default_rng(202).integers(0, 255, (96, 128, 3), dtype=np.uint8) for _ in range(8)]
    readback_calls = []
    orig_u8 = _openfocus_gpu.Merge.finish_merge_u8
    monkeypatch.setattr(
        _openfocus_gpu.Merge,
        "finish_merge_u8",
        lambda self, output: (readback_calls.append(output.dtype), orig_u8(self, output))[1],
    )
    cpu, gpu = openfocus_b_impl(frames, use_gpu=False), openfocus_b_impl(frames, use_gpu=True)
    assert readback_calls == [np.dtype(np.uint8)]
    assert int(np.abs(cpu.astype(np.int32) - gpu.astype(np.int32)).max()) <= 1

    stop = threading.Event()
    active_sources = openfocus_bc._active_sources
    begin_merge = _openfocus_gpu.Merge.begin_merge
    active_merges = []

    def begin(merge, *args):
        admitted = begin_merge(merge, *args)
        if admitted:
            active_merges.append(merge)
        return admitted

    def cancel_scan(*args, **kwargs):
        assert active_merges, "Resident OpenCL merge was not admitted"
        stop.set()
        return active_sources(*args, **kwargs)

    monkeypatch.setattr(_openfocus_gpu.Merge, "begin_merge", begin)
    monkeypatch.setattr(openfocus_bc, "_active_sources", cancel_scan)
    lock = _openfocus_gpu._device_lock
    try:
        with pytest.raises(registration.RegistrationCancelled):
            openfocus_b_impl(
                [np.full((96, 128, 3), level, np.uint8) for level in (32, 128)],
                depth_override=np.zeros((96, 128), dtype=np.float32),
                use_gpu=True,
                should_cancel=stop.is_set,
            )
        assert lock.acquire(blocking=False)
        lock.release()
    finally:
        if lock.locked() and active_merges:
            active_merges[-1].end_merge()


def test_active_sources_parallel_matches_tiled():
    from fusion_methods.openfocus_bc import _MERGE_TILE, _active_sources

    count = 16
    depth = (np.random.default_rng(303).integers(0, count, (300, 300), dtype=np.uint16) * (65535 // (count - 1))).astype(np.uint16)
    bands = (depth.shape[0] + _MERGE_TILE - 1) // _MERGE_TILE
    cols = (depth.shape[1] + _MERGE_TILE - 1) // _MERGE_TILE
    tiled = _active_sources(depth, count, None, tiles=np.zeros((bands, cols, count), dtype=bool))
    np.testing.assert_array_equal(_active_sources(depth, count, None, tiles=None), tiled)


def test_adaptive_frame_ram_budget_and_source_cache_trimming(monkeypatch):
    from core.source_frames import FrameCache

    assert resource_policy.frame_ram_budget(_snap(1600 * _MIB, 8 * _GIB, 4, 8)) < 384 * _MIB
    assert resource_policy.frame_ram_budget(_snap(10 * _GIB, 16 * _GIB)) == 384 * _MIB
    assert resource_policy.frame_ram_budget(_snap(20 * _GIB, 32 * _GIB, 12, 24)) == 1024 * _MIB
    snap_64g = _snap(48 * _GIB, 64 * _GIB, 16, 32)
    assert resource_policy.frame_ram_budget(snap_64g) == 2048 * _MIB
    assert resource_policy.frame_ram_budget(_snap(96 * _GIB, 128 * _GIB, 32, 64)) == 2048 * _MIB
    monkeypatch.setattr(resource_policy, "probe_memory", lambda: snap_64g)
    assert resource_policy.make_process_budget(snapshot=snap_64g).frame_ram == 2048 * _MIB
    monkeypatch.setattr(resource_policy, "FRAME_RAM_BUDGET_BYTES", 256 * _MIB)
    assert resource_policy.frame_ram_budget(snap_64g) == 256 * _MIB

    cache = FrameCache()
    for idx in range(2):
        cache.put(("frame", idx), np.empty((40, 1024, 1024), dtype=np.uint8))
    assert cache.bytes == 80 * _MIB
    low_snap = _snap(600 * _MIB, 8 * _GIB, 4, 8)
    assert cache.adapt_to_memory(low_snap) == 64 * _MIB and cache.max_bytes == 64 * _MIB and cache.bytes <= 64 * _MIB
    assert cache.adapt_to_memory(replace(low_snap, commit_headroom=0)) == 0 and cache.bytes == 0
    assert cache.adapt_to_memory(snap_64g) == _GIB and cache.max_bytes == _GIB
    assert FrameCache(0).adapt_to_memory(snap_64g) == 0
    cache.max_bytes = 128 * _MIB
    assert cache.adapt_to_memory(snap_64g) == 128 * _MIB


def test_openfocus_alignment_low_ram_spill_and_cache_release(monkeypatch, tmp_path):
    from core import frame_storage, source_frames
    from utils import logging_setup

    first = np.random.default_rng(37).integers(0, 256, size=(1500, 1500), dtype=np.uint8)
    sources = [first, np.roll(first, 2, axis=1)]
    params = {"max_shift_ratio": 0.01, "magnification": 0.0}
    expected = openfocus_alignment.estimate_alignment_plan(sources, **params)
    monkeypatch.setattr(resource_policy, "FRAME_RAM_BUDGET_BYTES", 1 * _MIB)
    tight_snap = _snap(_reserve(16 * _GIB) + 40 * _MIB, 16 * _GIB, commit_headroom=40 * _MIB)
    monkeypatch.setattr(resource_policy, "probe_resources", lambda kind="CPU": tight_snap)
    monkeypatch.setattr(resource_policy, "probe_memory", lambda: tight_snap)

    mapped_shapes = set()
    create_transient = frame_storage.create_transient_frame

    def capture_mapping(shape, dtype):
        plane = create_transient(shape, dtype)
        if frame_storage.is_mapped_frame(plane):
            mapped_shapes.add(shape)
        return plane

    monkeypatch.setattr(frame_storage, "create_transient_frame", capture_mapping)
    with frame_storage.scratch_directory(explicit_directory=tmp_path):
        assert openfocus_alignment.estimate_alignment_plan(sources, **params) == expected
    assert {(1500, 1500), (750, 750)} <= mapped_shapes

    zero_snap = _snap(0, 16 * _GIB, commit_headroom=0)
    monkeypatch.setattr(resource_policy, "probe_resources", lambda kind="CPU": zero_snap)
    monkeypatch.setattr(resource_policy, "probe_memory", lambda: zero_snap)
    with pytest.raises(resource_policy.ResourceLimitError):
        openfocus_alignment.estimate_alignment_plan(sources)

    snap_ok = _snap(6 * _GIB, 16 * _GIB)
    monkeypatch.setattr(resource_policy, "probe_resources", lambda kind="CPU": snap_ok)
    monkeypatch.setattr(resource_policy, "probe_memory", lambda: snap_ok)
    frame_12k = SourceFrame("frame_12k.png", 0, (6480, 11520, 3), np.dtype("uint8"), None, (18 * _MIB, 0))
    assert not estimate_render_memory([frame_12k] * 100, "openfocus_b", {}, register=True, alignment="openfocus").ram_short

    # Cache release retry before rejecting low RAM
    squeezed = replace(snap_ok, commit_headroom=0)
    released, events = [], []
    clear = source_frames.SOURCE_CACHE.clear
    monkeypatch.setattr(source_frames.SOURCE_CACHE, "clear", lambda: (released.append(True), clear()))
    probe = lambda *a, **kw: snap_ok if released else squeezed  # noqa: E731
    monkeypatch.setattr(resource_policy, "probe_resources", probe)
    monkeypatch.setattr(resource_policy, "probe_memory", probe)
    monkeypatch.setattr(logging_setup, "log_action", lambda event, **kw: events.append(event))
    small = np.random.default_rng(41).integers(0, 256, size=(384, 384), dtype=np.uint8)
    small_sources = [small, np.roll(small, 2, axis=1)]
    small_params = {"max_shift_ratio": 0.02, "magnification": 0.0}
    small_expected = openfocus_alignment.estimate_alignment_plan(small_sources, **small_params)
    with frame_storage.scratch_directory(explicit_directory=tmp_path):
        assert openfocus_alignment.estimate_alignment_plan(small_sources, **small_params) == small_expected
    assert released and "openfocus_alignment_low_ram_degrade" in events

    released.clear()
    squeezed = resource_policy.ResourceSnapshot()
    with pytest.raises(resource_policy.ResourceLimitError):
        openfocus_alignment.estimate_alignment_plan(small_sources, **small_params)
    assert not released


def test_openfocus_b_unmapped_source_admits_first_pass_without_degrade(tmp_path, monkeypatch):
    from core import multi_focus_fusion as mff, source_frames
    from core.algorithm_adapters import openfocus_b_resources

    paths = _write_images(tmp_path, "u", [np.zeros((2000, 2000, 3), dtype=np.uint8)] * 2)
    sources = [scan_source(str(p), header_only=True)[0] for p in paths]
    cap = 16 * _MIB
    monkeypatch.setattr(resource_policy, "FRAME_RAM_BUDGET_BYTES", cap)
    fixed, _ = openfocus_b_resources(2000, 2000, {}, len(sources))
    decode = max(source_frames.frame_resolution_bytes(source) for source in sources)
    snap = _snap(6 * _GIB, 8 * _GIB, 4, 8, commit_headroom=fixed + cap + decode + _MIB)
    monkeypatch.setattr(resource_policy, "probe_resources", lambda kind="CPU": snap)
    monkeypatch.setattr(resource_policy, "probe_memory", lambda: snap)
    monkeypatch.setattr(source_frames, "materialize_for_repeated_access", lambda *a, **kw: pytest.fail("unexpected staging"))
    events, calls = [], []
    monkeypatch.setattr(mff, "log_action", lambda event, **kw: events.append(event))
    orig_plan = resource_policy.plan_execution
    monkeypatch.setattr(
        resource_policy,
        "plan_execution",
        lambda w, **kw: (calls.append(w.per_worker_bytes) if w.algorithm == "openfocus_b" else None, orig_plan(w, **kw))[1],
    )
    fusion = MultiFocusFusion(algorithm="openfocus_b", use_gpu=False, tile_enabled=False, exposure_match=False)
    fusion.align_images = lambda *args, **kwargs: None
    assert fusion.fuse(sources, thread_count=1).shape == (2000, 2000, 3)
    assert calls == [cap + decode] and "openfocus_low_ram_degrade" not in events


@pytest.mark.parametrize("decode_headroom_per_pixel", [20, 5])
def test_openfocus_a_spills_background_to_admit_next_decode(monkeypatch, tmp_path, decode_headroom_per_pixel):
    from core import frame_storage, source_frames

    first = np.full((128, 128, 3), 88, np.uint8)
    second = first.copy()
    first[::2, ::2], second[:, 1::2] = 91, 90
    expected = openfocus_a_impl([first, second], use_gpu=False, thread_count=1).copy()
    ceiling = 64 * _MIB
    decode_peak = ceiling - first.shape[0] * first.shape[1] * decode_headroom_per_pixel
    baseline_ram = frame_storage.ram_snapshot_bytes()

    def probe(kind="CPU"):
        return _snap(6 * _GIB, 8 * _GIB, commit_headroom=ceiling - (frame_storage.ram_snapshot_bytes() - baseline_ram))

    def decode(frame, *, should_cancel=None):
        if frame is second:
            resource_policy.require_memory(decode_peak, probe())
        return frame

    monkeypatch.setattr(resource_policy, "probe_memory", probe)
    monkeypatch.setattr(resource_policy, "probe_resources", probe)
    monkeypatch.setattr(source_frames, "frame_resolution_bytes", lambda frame, **kwargs: decode_peak)
    monkeypatch.setattr(source_frames, "resolve_frame", decode)
    with frame_storage.scratch_directory(explicit_directory=tmp_path):
        actual = openfocus_a_impl([first, second], use_gpu=False, thread_count=1)
    np.testing.assert_array_equal(actual, expected)
    assert not list(tmp_path.rglob("openfocus-frame-*"))


def test_perspective_overlap_bands_are_byte_identical(monkeypatch):
    """L6a: the double-buffered band schedule writes the same bytes as the
    single-buffer schedule, so the warped result must be identical."""
    from core import _perspective_gpu
    if not _openfocus_gpu.gpu_available():
        pytest.skip('No OpenCL GPU is available')
    worker = _perspective_gpu.ExactPerspectiveGpu()
    if not worker._initialize():
        worker.close()
        pytest.skip('ExactPerspectiveGpu declined the CPU/OpenCL contract')
    # The warp's output admission reads available RAM; a machine sitting near
    # the desktop reserve would decline it for memory reasons, not geometry.
    real_probe = resource_policy.probe_memory

    def _roomy():
        snapshot = real_probe()
        return replace(snapshot, available_ram=max(snapshot.available_ram, 6 * 1024 ** 3))

    monkeypatch.setattr(resource_policy, 'probe_memory', _roomy)
    rng = np.random.default_rng(5)
    size = 1088  # the warp gate declines regions below _MIN_PIXELS (1024 ** 2)
    image = (rng.random((size, size, 3)) * 255).astype(np.uint8)
    theta = np.deg2rad(6.0)
    cosine, sine = np.cos(theta), np.sin(theta)
    matrix = np.array([[cosine, -sine, size * (1 - cosine) + size * sine],
                       [sine, cosine, size * (1 - sine) - size * cosine],
                       [0.0, 0.0, 1.0]], np.float64)
    cancel = lambda: False
    # Force several bands and bypass the machine-level OpenCV-exactness gates so
    # the test exercises the band schedule, not the cv2-parity self-check.
    monkeypatch.setattr(_perspective_gpu, '_BAND_ROWS', (128,))
    monkeypatch.setattr(_perspective_gpu, '_self_check', lambda *args, **kwargs: None)
    monkeypatch.setattr(cv2.ipp, 'useIPP_NotExact', lambda: False)
    overlapped = worker.warp(image, matrix, (size, size), cancel)
    monkeypatch.setattr(_perspective_gpu.ExactPerspectiveGpu, '_overlap_bands', False)
    single = worker.warp(image, matrix, (size, size), cancel)
    worker.close()
    assert overlapped is not None and single is not None, 'warp declined the geometry'
    np.testing.assert_array_equal(overlapped, single)
