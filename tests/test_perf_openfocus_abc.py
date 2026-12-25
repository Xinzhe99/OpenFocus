"""Regression and parity tests for OpenFocus A/B/C native, OpenCL, execution, alignment, prep, and post-fusion."""
from concurrent.futures import ThreadPoolExecutor
from functools import partial
import gc
import os
import sys
from types import SimpleNamespace

import cv2
import numpy as np
import pytest
import tifffile

from core import _native, frame_storage, frame_transport, openfocus_alignment, registration
from core.image_loader import _peek_source_size, iter_decoded_sources
from core.multi_focus_fusion import MultiFocusFusion
from core.render_context import RenderAlignmentMask, _alignment_valid_mask
from core.resource_policy import ResourceSnapshot
from core.source_frames import ProcessedFrame, scan_source
from fusion_methods import _openfocus_depth_rows, _openfocus_execution, _openfocus_gpu, openfocus_a, openfocus_bc
from utils.image_utils import to_display_uint8
from utils.output_sharpen import sharpen_output


def _mock_resources(monkeypatch, avail_gib: int = 16, total_gib: int = 32):
    from core import resource_policy as rp

    snap = ResourceSnapshot(
        available_ram=avail_gib << 30, total_ram=total_gib << 30,
        physical_cores=4, logical_cpus=8, physical_cores_known=True, commit_headroom=avail_gib << 30,
    )
    monkeypatch.setattr(rp, "probe_resources", lambda *a, **kw: snap)
    monkeypatch.setattr(rp, "probe_memory", lambda *a, **kw: snap)
    return snap


def _require_avx2():
    mod = _native.load_native()
    if mod is None:
        pytest.skip("native extension not built")
    mod.set_force_scalar(False)
    if mod.simd_info() not in ("AVX2", "AVX2+FMA"):
        pytest.skip(f"Host CPU/OS reports {mod.simd_info()}, not AVX2")
    return mod


def _assert_avx2_matches_scalar(mod, run):
    try:
        mod.set_force_scalar(False)
        simd = run()
        mod.set_force_scalar(True)
        scalar = run()
    finally:
        mod.set_force_scalar(False)
    for a, b in zip(simd, scalar):
        assert np.array_equal(np.ascontiguousarray(a).view(np.uint8), np.ascontiguousarray(b).view(np.uint8))
    return simd, scalar


def _background_frames(rng, h: int, w: int, dtype, count: int, sharp_only: bool = False):
    top = np.iinfo(dtype).max
    if sharp_only:
        return [rng.integers(0, top + 1, (h, w, 3), dtype=dtype) for _ in range(count)]
    yy, xx = np.mgrid[0:h, 0:w]
    band = (xx * 9 // w) % 5
    frames = []
    for i in range(count):
        f = np.full((h, w, 3), top * 0.4)
        f = np.where((band == 1)[:, :, None], f + rng.normal(0, top * 0.01 * (1 + i), (h, w, 3)), f)
        f = np.where((band == 2)[:, :, None], rng.uniform(0, top, (h, w, 3)), f)
        checker = ((yy + xx + i) % 2)[:, :, None] * top
        f = np.where(((band == 3) & (yy % 5 < 2 + i % 3))[:, :, None], checker, f)
        if i == 0:
            f = np.where((band == 4)[:, :, None], f + rng.normal(0, top * 0.02, (h, w, 3)), f)
        frames.append(np.clip(f, 0, top).astype(dtype))
    return frames


def _a_inputs(image):
    from fusion_methods._openfocus_pixels import frame_gray_codes
    gray = frame_gray_codes(np.ascontiguousarray(image), None, None)
    return (gray, *openfocus_a._hard_pyramid(gray, 8, None, lambda cancelled: None))


def test_persistent_thread_pool_reuse_and_concurrent_calls():
    mod = _native.load_native()
    if mod is None:
        pytest.skip("native extension not built")
    arr = np.random.default_rng(4201).random((256, 512), dtype=np.float32)
    expected = mod.parallel_sum_smoke(arr, 1)
    for threads in (2, 4, 8, 2, 1, 4):
        assert mod.parallel_sum_smoke(arr, threads) == pytest.approx(expected, rel=1e-6, abs=1e-4)
    with ThreadPoolExecutor(max_workers=4) as pool:
        for fut in [pool.submit(mod.parallel_sum_smoke, arr, 4) for _ in range(12)]:
            assert fut.result() == pytest.approx(expected, rel=1e-6, abs=1e-4)


@pytest.mark.parametrize("guided", [False, True])
@pytest.mark.parametrize("axis", [0, 1])
@pytest.mark.parametrize("shape", [(1, 1), (7, 9), (8, 17), (9, 33), (15, 65), (33, 129)])
@pytest.mark.parametrize("threads", [1, 4])
def test_depth_axis_iir_horizontal_and_vertical_avx2_vs_scalar(guided, axis, shape, threads):
    mod = _require_avx2()
    h, w = shape
    rng = np.random.default_rng(7100 + h * 31 + w + axis * 1000 + (500 if guided else 0))
    src = rng.integers(0, 65536, (h, w), dtype=np.uint16)
    guide = rng.integers(0, 65536, (h, w), dtype=np.uint16) if guided else None

    def run():
        out = np.empty_like(src)
        mod.of_depth_axis_iir(src, guide, out, 3072, 1024, 3840, 256, 3, axis, threads)
        return (out,)

    _assert_avx2_matches_scalar(mod, run)


@pytest.mark.parametrize("shape", [(2, 1), (3, 7), (4, 8), (5, 9), (17, 15), (18, 16), (33, 129)])
def test_burt_laplacian_rows_avx2_vs_scalar(shape):
    mod = _require_avx2()
    h, w = shape
    ch, cw = (h + 1) // 2, (w + 1) // 2
    rng = np.random.default_rng(7200 + h * 19 + w)
    fine = rng.integers(0, 65536, (h, w), dtype=np.int32)
    coarse = rng.integers(1, 65536, (ch, cw), dtype=np.int32)
    if w >= 65:
        fine[:, w // 2] = (1 << 28) + 1
        coarse[-1, -4] = -(1 << 30) + 1

    def run():
        out = np.empty((h, w), dtype=np.int32)
        mod.of_burt_laplacian_rows(fine, coarse, out, 0, h)
        return (out,)

    _assert_avx2_matches_scalar(mod, run)


@pytest.mark.parametrize("dtype", [np.uint8, np.uint16])
@pytest.mark.parametrize("has_bg", [False, True])
@pytest.mark.parametrize("first", [True, False])
@pytest.mark.parametrize("w", [1, 7, 8, 9, 15, 16, 17, 65, 129])
def test_select_rows_a_avx2_vs_scalar_boundary_scores(dtype, has_bg, first, w):
    mod = _require_avx2()
    h = 19
    ch, cw = (h + 1) // 2, (w + 1) // 2
    rng = np.random.default_rng(7300 + w + (100 if dtype == np.uint16 else 0))
    hi, scale = (256, 256) if dtype == np.uint8 else (65536, 1)
    gray = rng.integers(0, 65536, (h, w), dtype=np.int32)
    half_gray = rng.integers(0, 65536, (ch, cw), dtype=np.int32)
    sh2 = ((ch + 1) // 2, (cw + 1) // 2)
    lap = rng.integers(-50000, 50000, ch * cw + sh2[0] * sh2[1], dtype=np.int32)
    source = rng.integers(0, hi, (h, w, 3), dtype=dtype)
    best_init = rng.choice(np.array([0, 1000, 65535, 65536, 120000, 500000, 65535 * 16], dtype=np.int32), size=(h, w))
    out_init = rng.integers(0, 65536, (h, w, 3), dtype=np.uint16)
    bg_init = rng.uniform(0.0, 1000.0, (h, w, 5)).astype(np.float32) if has_bg else np.empty((0, 0, 0), np.float32)

    def run():
        best, out, bg = best_init.copy(), out_init.copy(), bg_init.copy()
        state = mod.of_select_rows_a(source, gray, half_gray, lap, 3, best, out, 0, h, scale, first, bg)
        return np.asarray([state], dtype=np.int32), best, out, bg

    simd, _ = _assert_avx2_matches_scalar(mod, run)
    if not has_bg and first:
        np.testing.assert_array_equal(simd[2], source.astype(np.uint16) * scale)
        assert int(simd[0][0]) == (0 if np.all(simd[1] == 65535 * 16) else 1)


@pytest.mark.parametrize("w", [8, 9, 17, 64, 131, 1029])
@pytest.mark.parametrize("dtype", [np.uint8, np.uint16])
@pytest.mark.parametrize("sharp_only", [False, True])
def test_select_rows_a_background_lanes_avx2_vs_scalar(w, dtype, sharp_only):
    from fusion_methods._openfocus_kernels import select_rows
    mod = _require_avx2()
    h = 7
    rng = np.random.default_rng(4500 + w + np.dtype(dtype).itemsize + sharp_only)
    frames = _background_frames(rng, h, w, dtype, 4, sharp_only)
    scale = 256 if dtype == np.uint8 else 1
    inputs = [(layout, *_a_inputs(layout)) for f in frames for layout in (f, np.ascontiguousarray(f[:, :, ::-1])[:, :, ::-1])]

    def run():
        results = []
        for rev in (0, 1):
            out, best, bg, states = np.full((h, w, 3), 3, np.uint16), np.zeros((h, w), np.int32), np.full((h, w, 5), 0.25, np.float32), []
            for idx, (image, gray, half_gray, laps, levels) in enumerate(inputs[rev::2]):
                resp = np.empty(w, np.int32)
                for y in range(h):
                    states.append(select_rows(image, gray, half_gray, laps, levels, resp, best, out, y, y + 1, scale, idx == 0, bg[y:y + 1]))
            results += [out, best, bg, np.asarray(states)]
        return results

    _assert_avx2_matches_scalar(mod, run)


@pytest.mark.parametrize("w", [8, 9, 17, 64, 131])
@pytest.mark.parametrize("dtype", [np.uint8, np.uint16])
@pytest.mark.parametrize("reversed_view", [False, True])
def test_openfocus_a_background_rows_avx2_vs_scalar(monkeypatch, w, dtype, reversed_view):
    _mock_resources(monkeypatch)
    mod = _require_avx2()
    frames = _background_frames(np.random.default_rng(4400 + w + np.dtype(dtype).itemsize), 13, w, dtype, 4)
    if reversed_view:
        frames = [np.ascontiguousarray(f[:, :, ::-1])[:, :, ::-1] for f in frames]
    _assert_avx2_matches_scalar(mod, lambda: [openfocus_a.openfocus_a_impl(frames, thread_count=2, use_gpu=False)])


@pytest.mark.parametrize("w", [8, 17, 131, 1029])
@pytest.mark.parametrize("dtype", [np.uint8, np.uint16])
def test_select_rows_a_background_lanes_seeded_best_avx2_vs_scalar(w, dtype):
    from fusion_methods._openfocus_kernels import select_rows
    mod = _require_avx2()
    h = 6
    rng = np.random.default_rng(4800 + w + np.dtype(dtype).itemsize)
    frame = _background_frames(rng, h, w, dtype, 1)[0]
    scale, top = (256 if dtype == np.uint8 else 1), 65535 * 16
    best_init = rng.choice(np.array([-5, 0, 1, 4095, 65535, 65536, top - 1, top], np.int32), size=(h, w)).astype(np.int32)
    best_init[0], best_init[1], best_init[1, w // 2] = top, top, 3
    out_init = rng.integers(0, 65536, (h, w, 3), dtype=np.uint16)
    bg_init = rng.uniform(0.0, 1000.0, (h, w, 5)).astype(np.float32)
    inputs = [(layout, *_a_inputs(layout)) for layout in (frame, np.ascontiguousarray(frame[:, :, ::-1])[:, :, ::-1])]

    def run():
        results = []
        for image, gray, half_gray, laps, levels in inputs:
            best, out, bg, resp = best_init.copy(), out_init.copy(), bg_init.copy(), np.empty(w, np.int32)
            states = [select_rows(image, gray, half_gray, laps, levels, resp, best, out, y, y + 1, scale, False, bg[y:y + 1]) for y in range(h)]
            results += [out, best, bg, np.asarray(states)]
        return results

    _assert_avx2_matches_scalar(mod, run)


@pytest.mark.parametrize("dtype", [np.uint8, np.uint16])
def test_select_rows_a_background_keeps_overlapping_buffers_exact(dtype):
    from fusion_methods._openfocus_kernels import select_rows
    mod = _require_avx2()
    h, w = 5, 24
    frames = _background_frames(np.random.default_rng(4700 + np.dtype(dtype).itemsize), h, w, dtype, 3)
    scale, item, row = (256 if dtype == np.uint8 else 1), np.dtype(dtype).itemsize, (w + 2) * 6 * 4

    def run():
        results = []
        for place in ("best over source", "best over output", "best over background", "background over output", "output over source"):
            if place == "output over source" and dtype != np.uint16:
                continue
            buf = np.zeros(3 * h * row + 64, np.uint8)
            best = np.ndarray((h, w), np.int32, buf, 0, (row, 4))
            output = np.ndarray((h, w, 3), np.uint16, buf, h * row, (row, 6, 2))
            background = np.ndarray((h, w, 5), np.float32, buf, 2 * h * row, (row, 20, 4))
            source_at = 0 if place == "best over source" else (h * row + 6 if place == "output over source" else None)
            if place == "best over output":
                best = np.ndarray((h, w), np.int32, buf, h * row + 4, (row, 4))
            elif place == "best over background":
                best = np.ndarray((h, w), np.int32, buf, 2 * h * row + 8, (row, 4))
            elif place == "background over output":
                background = np.ndarray((h, w, 5), np.float32, buf, h * row + 8, (row, 20, 4))
            states = []
            for idx, frame in enumerate(frames):
                image = frame if source_at is None else np.ndarray((h, w, 3), dtype, buf, source_at, (row, 3 * item, item))
                if source_at is not None:
                    image[:] = frame
                gray, half_gray, laps, levels = _a_inputs(image)
                states.append(select_rows(image, gray, half_gray, laps, levels, np.empty(w, np.int32), best, output, 0, h, scale, idx == 0, background))
            results += [buf.copy(), np.asarray(states)]
        return results

    _assert_avx2_matches_scalar(mod, run)


@pytest.mark.parametrize("dtype", [np.uint8, np.uint16])
@pytest.mark.parametrize("w", [3, 7, 8, 9, 15, 16, 17, 65, 129])
def test_pyr_down_and_level0_merge_from_raw_avx2_vs_scalar(dtype, w):
    mod = _require_avx2()
    h = 25
    ch, cw = (h + 1) // 2, (w + 1) // 2
    rng = np.random.default_rng(7400 + w + (100 if dtype == np.uint16 else 0))
    hi = 256 if dtype == np.uint8 else 65536
    scale = 1.0 / (hi - 1)
    raw = rng.integers(0, hi, (h, w, 3), dtype=dtype)
    weight = rng.integers(0, 65535, (h, w), dtype=np.uint16)

    def run():
        coarse, sc_down = np.empty((ch, cw, 3), np.float32), np.empty((h, cw, 3), np.float32)
        mod.of_pyr_down_from_raw(raw, coarse, sc_down, scale, 0, ch)
        sc_up, acc_first = np.empty((ch, w, 3), np.float32), np.empty((h, w, 3), np.float32)
        best_first, win_first = np.empty((h, w), np.uint16), np.full((h, w), 7, np.uint16)
        mod.of_pyr_level0_merge_from_raw(coarse, raw, weight, acc_first, best_first, win_first, sc_up, scale, True, 0, 0, h)
        acc_next, best_next, win_next = acc_first.copy(), np.full((h, w), 30000, np.uint16), np.zeros((h, w), np.uint16)
        mod.of_pyr_level0_merge_from_raw(coarse, raw, weight, acc_next, best_next, win_next, sc_up, scale, False, 1, 0, h)
        return coarse, acc_first, best_first, win_first, acc_next, best_next, win_next

    _assert_avx2_matches_scalar(mod, run)


def test_pinned_uploader_mock_and_transfer_queue():
    events_waited, flushed, copy_calls = [], [], []

    class FakeEvent:
        def __init__(self, tag):
            self.tag = tag

        def wait(self):
            events_waited.append(self.tag)

    class FakeQueue:
        def __init__(self, name):
            self.name = name

        def flush(self):
            flushed.append(self.name)

    class FakeCL:
        def __init__(self, reject_wait_for=False):
            self.reject_wait_for = reject_wait_for

        def enqueue_copy(self, queue, dst, src, is_blocking=False, wait_for=None):
            if self.reject_wait_for and wait_for is not None:
                raise TypeError("wait_for unsupported")
            copy_calls.append((queue.name, is_blocking, wait_for))
            return FakeEvent(f"dma-{len(copy_calls)}")

    compute_q, transfer_q, dep = FakeQueue("compute"), FakeQueue("transfer"), FakeEvent("prev-compute")
    uploader = _openfocus_gpu._PinnedUploader(FakeCL(False), object(), compute_q, transfer_q, 2, 1024)
    assert uploader.separate_queue is True
    assert uploader.upload(0, object(), np.zeros(8, np.uint8), wait_for=[dep]).tag == "dma-1"
    assert copy_calls[-1] == ("transfer", False, [dep]) and flushed == ["transfer"]
    cancel_checks = []
    assert uploader.upload(1, object(), np.zeros(8, np.uint8)).tag == "dma-2" and "dma-1" not in events_waited
    assert uploader.upload(0, object(), np.zeros(8, np.uint8), wait_for=[dep], cancel=lambda: cancel_checks.append(True)).tag == "dma-3"
    assert "dma-1" in events_waited and "dma-2" not in events_waited and len(cancel_checks) >= 2
    uploader.finish()
    assert "dma-2" in events_waited and "dma-3" in events_waited

    uploader2 = _openfocus_gpu._PinnedUploader(FakeCL(True), object(), compute_q, transfer_q, 2, 1024)
    assert uploader2.upload(0, object(), np.zeros(8, np.uint8), wait_for=[dep]).tag == "dma-4" and "prev-compute" in events_waited
    uploader2.close()
    assert "dma-4" in events_waited

    uploader3 = _openfocus_gpu._PinnedUploader(FakeCL(False), object(), compute_q, None, 1, 1024)
    assert uploader3.separate_queue is False
    uploader3.upload(0, object(), np.zeros(8, np.uint8), wait_for=[dep])
    assert copy_calls[-1] == ("compute", False, None)

    created = []
    dev = SimpleNamespace(int_ptr=999999, name="MockGPU", vendor="MockVendor", driver_version="1.0", global_mem_size=4 << 30)
    ctx = object()
    cl_mod = SimpleNamespace(CommandQueue=lambda c, device=None: (q := object(), created.append((c, device, q)))[0])
    _openfocus_gpu._invalidate_program_cache(ctx)
    try:
        q1 = _openfocus_gpu._get_transfer_queue(cl_mod, dev, ctx)
        assert _openfocus_gpu._get_transfer_queue(cl_mod, dev, ctx) is q1 and len(created) == 1
        _openfocus_gpu._invalidate_shared_context(ctx)
        assert _openfocus_gpu._get_transfer_queue(cl_mod, dev, ctx) is not q1 and len(created) == 2
    finally:
        _openfocus_gpu._invalidate_program_cache(ctx)


def test_gpu_b_growing_source_slot_waits_for_old_compute():
    ops = []
    engine = _openfocus_gpu._GpuB.__new__(_openfocus_gpu._GpuB)
    engine.cl = SimpleNamespace(Buffer=lambda _c, _f, sz: ops.append(("allocate", sz)) or object())
    engine.ctx, engine.mf, engine.q = object(), SimpleNamespace(READ_ONLY=1), object()
    engine.gpu, engine._cbuf = SimpleNamespace(used=False), {}
    engine.kernels = dict.fromkeys(("gray_u8", "gray_u16"), lambda *args: None)
    uploader = SimpleNamespace(separate_queue=True, upload=lambda *a, **k: None)
    prev = SimpleNamespace(wait=lambda: ops.append(("wait", 0)))
    u8, u16 = (True, np.zeros((4, 4), np.uint8), 1, True), (True, np.zeros((4, 4), np.uint16), 1, False)
    engine._gray_into(u8, object(), 4, 4, uploader=uploader)
    engine._gray_into(u8, object(), 4, 4, uploader=uploader, wait_for=[prev])
    assert ops == [("allocate", 16)]
    engine._gray_into(u16, object(), 4, 4, uploader=uploader, wait_for=[prev])
    assert ops == [("allocate", 16), ("wait", 0), ("allocate", 32)]


def test_gpu_separable_detail_smooth_and_confidence_hist_bit_exact():
    if not _openfocus_gpu.gpu_available():
        pytest.skip("No OpenCL GPU is available")
    import pyopencl as cl
    device = _openfocus_gpu._device(cl)
    ctx, queue, _, _ = _openfocus_gpu._get_or_build_merge_program(cl, device)
    _, dk, _, _, _ = _openfocus_gpu._get_or_build_depth_program(cl, device, ctx)
    rng = np.random.default_rng(7501)
    h, w = 137, 211
    detail, best, votes = (rng.integers(0, 65536, (h, w), dtype=np.uint16) for _ in range(3))
    mf = cl.mem_flags
    bufs = (
        cl.Buffer(ctx, mf.READ_ONLY | mf.COPY_HOST_PTR, hostbuf=detail),
        cl.Buffer(ctx, mf.READ_WRITE, detail.size * 4),
        cl.Buffer(ctx, mf.WRITE_ONLY, detail.nbytes),
        cl.Buffer(ctx, mf.WRITE_ONLY, detail.nbytes),
        cl.Buffer(ctx, mf.READ_WRITE | mf.COPY_HOST_PTR, hostbuf=best),
        cl.Buffer(ctx, mf.READ_WRITE | mf.COPY_HOST_PTR, hostbuf=best),
        cl.Buffer(ctx, mf.READ_ONLY | mf.COPY_HOST_PTR, hostbuf=votes),
        cl.Buffer(ctx, mf.READ_WRITE, 65536 * 4),
    )
    detail_buf, tmp_buf, sep_out_buf, ref_out_buf, best_ref_buf, best_hist_buf, votes_buf, hist_buf = bufs
    try:
        dk["detail_smooth"](queue, (w, h), None, detail_buf, ref_out_buf, np.int32(h), np.int32(w))
        dk["detail_smooth_h"](queue, (w, h), None, detail_buf, tmp_buf, np.int32(h), np.int32(w))
        dk["detail_smooth_v"](queue, (w, h), None, tmp_buf, sep_out_buf, np.int32(h), np.int32(w))
        ref_out, sep_out = np.empty_like(detail), np.empty_like(detail)
        cl.enqueue_copy(queue, ref_out, ref_out_buf, is_blocking=True)
        cl.enqueue_copy(queue, sep_out, sep_out_buf, is_blocking=True)
        np.testing.assert_array_equal(sep_out, ref_out)

        n = np.int32(h * w)
        dk["confidence"](queue, (h * w,), None, best_ref_buf, votes_buf, n)
        dk["zero_u32"](queue, (65536,), None, hist_buf, np.int32(65536))
        dk["confidence_hist"](queue, (h * w,), None, best_hist_buf, votes_buf, hist_buf, n)
        ref_conf, hist_conf, gpu_hist = np.empty_like(best), np.empty_like(best), np.empty(65536, dtype=np.uint32)
        cl.enqueue_copy(queue, ref_conf, best_ref_buf, is_blocking=True)
        cl.enqueue_copy(queue, hist_conf, best_hist_buf, is_blocking=True)
        cl.enqueue_copy(queue, gpu_hist, hist_buf, is_blocking=True)
        np.testing.assert_array_equal(hist_conf, ref_conf)
        np.testing.assert_array_equal(gpu_hist, np.bincount(ref_conf.ravel(), minlength=65536).astype(np.uint32))
    finally:
        _openfocus_gpu._release_buffers(*bufs)


def test_execution_plan_serial_bands_and_smooth_detail(monkeypatch):
    from core import multi_focus_fusion as mff
    from core import resource_policy as rp

    snap = ResourceSnapshot(available_ram=8 << 30, total_ram=16 << 30, physical_cores=4,
                            logical_cpus=8, physical_cores_known=True, commit_headroom=8 << 30)
    calls = {"resources": 0, "memory": 0}
    monkeypatch.setattr(rp, "probe_resources", lambda *a, **kw: (calls.__setitem__("resources", calls["resources"] + 1), snap)[1])
    monkeypatch.setattr(rp, "probe_memory", lambda *a, **kw: (calls.__setitem__("memory", calls["memory"] + 1), snap)[1])

    job = _openfocus_execution._Execution()
    job.height, job.width, job.algorithm, job.thread_count = 1024, 1024, "openfocus_a", 4
    job.plan(16, 1024 * 1024)
    assert calls == {"resources": 1, "memory": 0}
    job.plan(16, 1024 * 1024)
    assert calls == {"resources": 1, "memory": 1}
    custom_called = []
    monkeypatch.setattr(mff, "memory_budget_bytes", lambda: (custom_called.append(True), 2 << 30)[1])
    job.plan(16, 1024 * 1024)
    assert custom_called == [True]

    _mock_resources(monkeypatch)
    band_job = _openfocus_execution._Execution()
    band_job.configured, band_job.row_mode, band_job.workers = True, True, 4
    band_job.height, band_job.width, band_job.algorithm, band_job.thread_count = 2048, 2048, "openfocus_a", 4
    token = _openfocus_execution._current.set(band_job)
    try:
        visited = []
        _openfocus_execution.run_bands(64, 16, lambda s, e: visited.append((s, e)), width=64)
        assert visited == [(0, 16), (16, 32), (32, 48), (48, 64)] and band_job.pool is None
    finally:
        band_job.close()
        _openfocus_execution._current.reset(token)

    native_calls = []

    class FakeNative:
        def of_smooth_detail_rows(self, detail, out, start, stop):
            native_calls.append((start, stop))
            out[start:stop] = detail[start:stop]

    monkeypatch.setattr(_native, "load_native", lambda: FakeNative())
    detail = np.arange(32 * 40, dtype=np.uint16).reshape(32, 40)
    out = np.empty_like(detail)
    _openfocus_depth_rows.smooth_detail_rows(detail, out, 0, 32, columns=np.empty((32, 40), np.uint64))
    assert native_calls == [(0, 32)]
    np.testing.assert_array_equal(out, detail)


@pytest.mark.parametrize("shape", [(65, 97, 3), (64, 96, 3), (259, 97, 3)])
@pytest.mark.parametrize("dtype", [np.uint8, np.uint16])
def test_openfocus_b_strip_fused_native_matches_numba_bit_exact(monkeypatch, shape, dtype):
    if _native.load_native() is None:
        pytest.skip("native extension not built")
    _mock_resources(monkeypatch)
    rng = np.random.default_rng(7600 + shape[0] + (100 if dtype == np.uint16 else 0))
    frames = [rng.integers(0, 256 if dtype == np.uint8 else 65536, shape, dtype=dtype) for _ in range(4)]
    out_native = openfocus_bc.openfocus_b_impl(frames, thread_count=2, depth_smoothing=2.4, use_gpu=False)
    monkeypatch.setattr(_native, "load_native", lambda: None)
    monkeypatch.setattr(_native, "native_available", lambda: False)
    out_numba = openfocus_bc.openfocus_b_impl(frames, thread_count=2, depth_smoothing=2.4, use_gpu=False)
    np.testing.assert_array_equal(out_native, out_numba)


def test_base_correction_and_native_display_bgr_conversions():
    rng = np.random.default_rng(7)
    h, w = 256, 320
    yy, xx = np.mgrid[0:h, 0:w].astype(np.float32)
    base = np.stack([
        80.0 + 40.0 * np.sin(xx / 45.0) + rng.normal(0, 12.0, (h, w)),
        110.0 + 35.0 * np.cos(yy / 50.0) + rng.normal(0, 12.0, (h, w)),
        130.0 + 30.0 * np.sin((xx + yy) / 60.0) + rng.normal(0, 12.0, (h, w)),
    ], axis=-1).clip(0, 255).astype(np.float32)
    fused = np.clip(base * 0.92 + 12.0 + rng.normal(0, 3.0, base.shape), 0, 255).astype(np.float32)
    mff = MultiFocusFusion(algorithm="openfocus_b", base_frame="first")
    actual = mff._apply_base_correction(fused.copy(), [base])
    sigma = float(mff.BASE_CORRECTION_SIGMA)
    expected = np.clip(fused + (cv2.GaussianBlur(base, (0, 0), sigma) - cv2.GaussianBlur(fused, (0, 0), sigma)), 0, 255).astype(np.float32)
    diff = np.abs(actual - expected)
    assert float(np.mean(diff)) < 0.05 and float(np.percentile(diff, 99)) < 0.2 and float(np.max(diff)) < 0.5

    gray_res = mff._apply_base_correction(fused[:128, :160].copy(), [base[:128, :160, 0]])
    assert gray_res.shape == (128, 160, 3) and gray_res.dtype == fused.dtype

    vals = np.arange(65536, dtype=np.uint16).reshape(128, 512)
    img3 = np.tile(np.stack([vals, vals[::-1], vals[:, ::-1]], axis=-1), (2, 1, 1))
    exp3 = ((img3.astype(np.uint32) + 128) // 257).astype(np.uint8)
    np.testing.assert_array_equal(to_display_uint8(img3), exp3)
    np.testing.assert_array_equal(to_display_uint8(np.ascontiguousarray(img3[..., ::-1])[..., ::-1]), exp3)
    big2d = np.tile(vals, (2, 2))
    exp2d = ((big2d.astype(np.uint32) + 128) // 257).astype(np.uint8)
    np.testing.assert_array_equal(to_display_uint8(big2d), exp2d)
    strided_bgra = np.concatenate((img3, img3[..., :1] ^ 0xFFFF), axis=2)[::-1, ::-2]
    np.testing.assert_array_equal(to_display_uint8(strided_bgra), ((strided_bgra.astype(np.uint32) + 128) // 257).astype(np.uint8))
    unaligned = np.ndarray(big2d.shape, dtype=np.uint16, buffer=bytearray(big2d.nbytes + 1), offset=1)
    unaligned[:] = big2d
    np.testing.assert_array_equal(to_display_uint8(unaligned), exp2d)

    mod = _native.load_native()
    if mod is not None and hasattr(mod, "of_bgr_to_rgb"):
        for arr in (exp3.copy(), img3):
            dst = np.empty_like(arr)
            mod.of_bgr_to_rgb(arr, dst, 4)
            np.testing.assert_array_equal(dst, arr[..., ::-1])
        src_s = img3[::-1, ::2, ::-1]
        dst_s = np.empty_like(img3)[::-1, ::2]
        mod.of_bgr_to_rgb(src_s, dst_s, 4)
        np.testing.assert_array_equal(dst_s, src_s[..., ::-1])


def test_analytic_render_alignment_masks_and_rotated_subpixel_alignment():
    h, w = 120, 160
    src = np.random.default_rng(11).integers(20, 230, (h, w, 3), dtype=np.uint8)
    fp = registration._perspective_source(src, src, None)
    M_id = np.eye(3, dtype=np.float64)
    pf_id = ProcessedFrame(src, registration.PerspectiveWarp(fp, tuple(M_id.ravel()), "float64", (w, h), method="ecc"), (h, w, 3), np.dtype(np.uint8), None)
    mask_id, failed_id = RenderAlignmentMask([pf_id], None, None).complete()
    assert not failed_id and mask_id is _alignment_valid_mask(pf_id) is None

    M_shift = np.array([[1.0, 0.0, 12.0], [0.0, 1.0, -8.0], [0.0, 0.0, 1.0]], dtype=np.float64)
    pf_s = ProcessedFrame(src, registration.PerspectiveWarp(fp, tuple(M_shift.ravel()), "float64", (w, h), method="ecc"), (h, w, 3), np.dtype(np.uint8), None)
    mask_an, failed_s = RenderAlignmentMask([pf_s], None, None).complete()
    assert not failed_s and mask_an is not None
    np.testing.assert_array_equal(mask_an, _alignment_valid_mask(cv2.warpPerspective(src, M_shift, (w, h), flags=cv2.INTER_LANCZOS4)))

    oa_fp = openfocus_alignment._build_source_fingerprint(src, src, None)
    tr_align = openfocus_alignment.AlignmentTransform(1, (88.0, 60.0, 80.0, 64.0, 4.0, 1.04, 1.04, 1.0), (88.0, 60.0, 80.0, 64.0, 4.0, 1.04, 1.04, 1.0), oa_fp, 0, 1, "")
    tr_trans = openfocus_alignment.TranslationTransform(1, 10.0, -6.0, 10.0, -6.0, oa_fp)
    for fn, warped in [
        (partial(openfocus_alignment.apply_alignment, transform=tr_align), openfocus_alignment.apply_alignment(src, tr_align)),
        (partial(openfocus_alignment.apply_translation, transform=tr_trans), openfocus_alignment.apply_translation(src, tr_trans)),
    ]:
        mask, failed = RenderAlignmentMask([ProcessedFrame(src, fn, (h, w, 3), np.dtype(np.uint8), None)], None, None).complete()
        assert not failed and mask is not None
        np.testing.assert_array_equal(mask, _alignment_valid_mask(warped))

    rh, rw = 256, 320
    base = cv2.GaussianBlur(np.random.default_rng(99).integers(20, 235, (rh, rw, 3), dtype=np.uint8), (0, 0), 1.4)
    center = ((rw - 1) / 2.0, (rh - 1) / 2.0)
    rot_frames = [base]
    for i in range(1, 5):
        M = cv2.getRotationMatrix2D(center, 0.4 * i, 1.0 + 0.008 * i)
        M[0, 2] += 1.5 * i
        M[1, 2] -= 1.0 * i
        rot_frames.append(cv2.warpAffine(base, M, (rw, rh), flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_REFLECT))
    plan = openfocus_alignment.estimate_alignment_plan(rot_frames, max_shift_ratio=0.05, rotation=2.0, magnification=5.0)
    for i in range(1, 5):
        aligned = openfocus_alignment.apply_alignment(rot_frames[i], plan.transforms[i])
        roi_ref = base[32:-32, 32:-32].astype(np.float32)
        assert float(np.mean(np.abs(roi_ref - aligned[32:-32, 32:-32]))) < float(np.mean(np.abs(roi_ref - rot_frames[i][32:-32, 32:-32]))) * 0.25


@pytest.mark.parametrize("workers", [1, 4])
def test_ecc_progress_callback_and_cancel_before_fallback(workers, monkeypatch):
    base = cv2.GaussianBlur(np.random.default_rng(33).integers(0, 255, (160, 200, 3), dtype=np.uint8), (0, 0), 1.0)
    frames = [base, np.roll(base, 2, axis=1), np.roll(base, 4, axis=1), np.roll(base, 6, axis=1)]
    seen = []
    registration.ImageRegistration(method="ecc", defer_warps=True).process(frames, thread_count=workers, progress_callback=lambda d, t: seen.append((d, t)))
    assert [d for d, _ in seen] == [1, 2, 3] and all(t == 3 for _, t in seen)

    cancelled = [False]
    fail = lambda *a, **k: (_ for _ in ()).throw(AssertionError("cv2.findTransformECC should not run when cancelled"))
    monkeypatch.setattr(registration, "_ecc_native_loaded", True)
    monkeypatch.setattr(cv2, "findTransformECC", fail)
    monkeypatch.setattr(registration, "_ORIGINAL_FIND_TRANSFORM_ECC", fail)
    monkeypatch.setattr(registration, "_ecc_native_solver", lambda *a, **k: (cancelled.__setitem__(0, True), (None, None))[1])
    with pytest.raises(registration.RegistrationCancelled):
        registration._align_ecc_impl(frames[:2], thread_count=1, should_cancel=lambda: cancelled[0])


def test_frame_transport_shm_budget_and_disk_fallback(tmp_path, monkeypatch):
    from core import resource_policy
    _mock_resources(monkeypatch, 8, 16)
    frame_storage.configure_storage_directory(tmp_path)
    arr = np.arange(512 * 512 * 3, dtype=np.uint8).reshape(512, 512, 3)

    enc = frame_transport.FrameEncoder()
    payload = enc.encode(arr)
    assert payload[2] == "shm" and len(enc.owned_paths) == 0
    with pytest.raises(registration.RegistrationCancelled):
        frame_transport.FrameDecoder(should_cancel=lambda: True).decode(payload)
    out = frame_transport.FrameDecoder().decode(payload)
    np.testing.assert_array_equal(out, arr)
    assert not out.flags.writeable
    enc.close(unlink=True)

    with monkeypatch.context() as patch:
        patch.setattr(frame_transport, "_try_shm_encode", lambda _a, **_k: None)
        enc2 = frame_transport.FrameEncoder()
        payload2 = enc2.encode(arr)
        assert payload2[2] == "frame" and len(enc2.owned_paths) == 1
        dec2 = frame_transport.FrameDecoder(owned_paths=enc2.owned_paths)
        out2 = dec2.decode(payload2)
        np.testing.assert_array_equal(out2, arr)
        frame_storage.disown_temp_files(enc2.owned_paths)
        del out2, enc2, dec2

    arr1, arr2 = np.zeros((512, 512, 3), np.uint8), np.ones((512, 512, 3), np.uint8)
    monkeypatch.setattr(resource_policy, "ram_ceiling", lambda _snap: 2 * arr1.nbytes + 1024)
    enc3 = frame_transport.FrameEncoder()
    p1, p2 = enc3.encode(arr1), enc3.encode(arr2)
    assert p1[2] == "shm" and p2[2] == "frame" and enc3._shm_bytes == arr1.nbytes and len(enc3.owned_paths) == 1
    dec3 = frame_transport.FrameDecoder(owned_paths=enc3.owned_paths)
    np.testing.assert_array_equal(dec3.decode(p1), arr1)
    np.testing.assert_array_equal(dec3.decode(p2), arr2)
    frame_storage.disown_temp_files(enc3.owned_paths)
    enc3.close(unlink=True)
    del dec3, enc3
    gc.collect()


@pytest.mark.skipif(not sys.platform.startswith("linux"), reason="Requires Linux tmpfs")
def test_shared_memory_capacity_falls_back_to_disk(tmp_path, monkeypatch):
    from errno import ENOSPC
    from multiprocessing.shared_memory import SharedMemory
    _mock_resources(monkeypatch, 8, 16)
    frame_storage.configure_storage_directory(tmp_path)
    monkeypatch.setattr(os, "posix_fallocate", lambda *_a: (_ for _ in ()).throw(OSError(ENOSPC, "Shared-memory filesystem is full")))
    names = []
    encoder = frame_transport.FrameEncoder(on_shared_memory=names.append)
    pixels = np.zeros((512, 512), dtype=np.uint8)
    token = encoder.encode(pixels)
    assert token[2] == "frame" and len(names) == 1 and len(encoder.owned_paths) == 1
    with pytest.raises(FileNotFoundError):
        SharedMemory(name=names[0])
    np.testing.assert_array_equal(frame_transport.FrameDecoder().decode(token), pixels)


@pytest.mark.skipif(os.name == "nt", reason="Windows releases the segment with its last handle")
def test_render_exchange_discards_unaccepted_child_shared_memory(monkeypatch):
    from multiprocessing.shared_memory import SharedMemory
    from core.render_process import _RenderExchange
    _mock_resources(monkeypatch, 8, 16)
    exchange = _RenderExchange(None)
    encoder = frame_transport.FrameEncoder(on_shared_memory=lambda name: exchange.receive(("shm", name), None))
    token = encoder.encode(np.zeros((512, 512), dtype=np.uint8))
    assert token[2] == "shm"
    name = token[3][0]
    try:
        encoder.close()
        exchange.discard_shared_memory()
        with pytest.raises(FileNotFoundError):
            SharedMemory(name=name)
    finally:
        encoder.close(unlink=True)
        frame_transport.discard_shared_memory(name)


def test_tiff_parallel_decode_planar_size_and_sharpen_threads(tmp_path, monkeypatch):
    from core import image_loader, resource_policy
    from utils import platform_utils

    real_decode, calls, paths = image_loader.decode_tiff_page, [], []
    for i in range(6):
        p = str(tmp_path / f"frame_{i:02d}.tif")
        tifffile.imwrite(p, np.full((64, 80, 3), 20 + i * 30, dtype=np.uint8), photometric="rgb")
        paths.append(p)
    bad = tmp_path / "broken.tif"
    bad.write_bytes(b"invalid TIFF")
    sources = [*paths[:2], str(bad), *paths[2:]]
    with monkeypatch.context() as patch:
        patch.setattr(image_loader, "decode_tiff_page", lambda path, *a, **kw: (calls.append((path, kw.get("maxworkers"))), real_decode(path, *a, **kw))[1])
        patch.setattr(resource_policy, "plan_execution", lambda *a, **kw: SimpleNamespace(workers=2))
        decoded = list(iter_decoded_sources(sources, thread_count=2))
    assert [d.path for d in decoded] == sources and isinstance(decoded[2].error, tifffile.TiffFileError)
    assert [int(d.pages[0][0, 0, 2]) for d in decoded if d.pages] == [20 + i * 30 for i in range(6)]
    assert sorted(calls) == [(path, 1) for path in paths]

    sfs = [scan_source(p, header_only=True)[0] for p in paths[:3]]
    assert all(t.source.digest_kind == "file" for t in openfocus_alignment.estimate_alignment_plan(sfs, max_shift_ratio=0.03, magnification=0.0).transforms)

    planar_path = str(tmp_path / "planar.tif")
    tifffile.imwrite(planar_path, np.zeros((3, 96, 144), dtype=np.uint16), photometric="rgb", planarconfig="separate")
    assert _peek_source_size(planar_path) == (144, 96, 3, 2)

    img = np.random.default_rng(77).integers(0, 65535, (600, 600, 3), dtype=np.uint16)
    cv2.setNumThreads(0)
    with monkeypatch.context() as patch:
        patch.setattr(registration, "_active_backend_bounds_threads", lambda: True)
        patch.setattr(platform_utils, "physical_core_count", lambda: 4)
        patch.setattr(cv2, "setNumThreads", lambda _: pytest.fail("Changed OpenCV thread count"))
        serial = sharpen_output(img, strength=100, thread_count=1)
        expected = cv2.addWeighted(img, 1.5, cv2.GaussianBlur(img, (0, 0), 1.0), -0.5, 0)
    sharpened = sharpen_output(img, strength=100)
    assert sharpened.shape == expected.shape
    assert int(np.abs(sharpened.astype(np.int32) - expected.astype(np.int32)).max()) <= 1
    assert int(np.abs(serial.astype(np.int32) - expected.astype(np.int32)).max()) <= 1
