"""ECC area GPU resizing, native ECC solver, and parallel pair preparation tests."""
from __future__ import annotations

import concurrent.futures
import hashlib
import math
import subprocess
import sys
import threading
import time
from types import SimpleNamespace
import weakref

import cv2
import numpy as np
import pytest

from core import _ecc_area_gpu as area, registration as reg_mod, source_frames
from core._ecc_native import find_transform_ecc_homography
from core.registration import (
    ImageRegistration,
    RegistrationCancelled,
    RejectedAlignmentFrame,
    _align_ecc_impl,
    _prepare_and_estimate_pairs,
    alignment_report,
)
from core.source_frames import resolve_frame
from tests._support import FakeClock

_AUDITED_BUILD = (
    "\n"
    "  Version control:               {version}\n"
    "  Host:                          Windows 10.0.17763 AMD64\n"
    "  Baseline:                      SSE SSE2 SSE3\n"
    "  C++ Compiler:                  C:/Program Files (x86)/Microsoft Visual Studio 14.0/VC/bin/x86_amd64/cl.exe  (ver 19.0.24247.2)\n"
    "  C++ flags (Release):           /DWIN32 /D_WINDOWS /W4 /GR  /Gy /bigobj /Oi  /fp:precise    /EHa  /O2 /Ob2\n"
    "  Custom HAL:                    NO\n"
)


def _make_textured_gray(h: int, w: int, seed: int = 17) -> np.ndarray:
    rng = np.random.default_rng(seed)
    yy, xx = np.mgrid[0:h, 0:w].astype(np.float32)
    base = (
        122.0
        + 40.0 * np.sin(xx * (2.0 * math.pi / 71.0)) * np.cos(yy * (2.0 * math.pi / 61.0))
        + 26.0 * np.cos((xx * 0.8 + yy * 1.1) * (2.0 * math.pi / 31.0))
    )
    noise_lo = cv2.GaussianBlur(rng.normal(0.0, 24.0, (h, w)).astype(np.float32), (0, 0), 4.0)
    noise_hi = cv2.GaussianBlur(rng.normal(0.0, 12.0, (h, w)).astype(np.float32), (0, 0), 1.2)
    img = base + noise_lo + noise_hi
    for _ in range(18):
        cx = int(rng.integers(max(2, w // 10), max(3, (9 * w) // 10)))
        cy = int(rng.integers(max(2, h // 10), max(3, (9 * h) // 10)))
        rx = int(rng.integers(max(2, w // 60), max(4, w // 20)))
        ry = int(rng.integers(max(2, h // 60), max(4, h // 20)))
        cv2.ellipse(img, (cx, cy), (rx, ry), float(rng.uniform(0, 180)), 0, 360, float(rng.uniform(35, 220)), -1)
    return np.clip(img, 0.0, 255.0).astype(np.uint8).astype(np.float32) / 255.0


def _build_homography(
    w: int,
    h: int,
    tx: float,
    ty: float,
    scale: float = 1.0,
    angle_deg: float = 0.0,
    px: float = 0.0,
    py: float = 0.0,
) -> np.ndarray:
    cx, cy = (w - 1) * 0.5, (h - 1) * 0.5
    th = math.radians(angle_deg)
    c, s = math.cos(th) * scale, math.sin(th) * scale
    mat = np.array([
        [c, -s, tx + cx - (c * cx - s * cy)],
        [s, c, ty + cy - (s * cx + c * cy)],
        [px, py, 1.0],
    ], dtype=np.float64)
    mat /= mat[2, 2]
    return mat.astype(np.float32)


def _corner_error(h_est: np.ndarray, h_true: np.ndarray, w: int, h: int) -> float:
    corners = np.array(
        [[0.0, 0.0, 1.0], [w - 1.0, 0.0, 1.0], [w - 1.0, h - 1.0, 1.0], [0.0, h - 1.0, 1.0]],
        dtype=np.float64,
    )
    pe = corners @ h_est.astype(np.float64).T
    pe = pe[:, :2] / pe[:, 2:3]
    pt = corners @ h_true.astype(np.float64).T
    pt = pt[:, :2] / pt[:, 2:3]
    return float(np.sqrt(np.sum((pe - pt) ** 2, axis=1)).max())


# ---------------------------------------------------------------------------
# 1. ExactAreaGpu Contract, Admission & Hardware Parity
# ---------------------------------------------------------------------------

def test_area_table_preserves_opencv_small_edge_cutoff():
    table = area._axis_table(2049, 2048)
    assert (table["start"][0], table["count"][0]) == (0, 1)
    assert table["weight"][0, 0] == np.float32(2048 / 2049)
    np.testing.assert_array_equal(table["start"][-1:], [2048])
    assert table["count"][-1] == 1
    assert table["weight"][-1, 0] == np.float32(2048 / 2049)


@pytest.mark.parametrize("version", ["4.11.0", "5.0.0"])
def test_cpu_contract_admits_each_audited_windows_build(monkeypatch, version):
    monkeypatch.setattr(sys, "platform", "win32")
    monkeypatch.setattr(cv2, "__version__", version)
    monkeypatch.setattr(cv2, "getBuildInformation", lambda: _AUDITED_BUILD.format(version=version))
    assert area._cpu_contract()


@pytest.mark.parametrize("platform,version,build", [
    ("linux", "4.11.0", _AUDITED_BUILD),
    ("win32", "5.1.0", _AUDITED_BUILD),
    ("win32", "4.12.0", _AUDITED_BUILD),
    ("win32", "4.11.0", _AUDITED_BUILD.replace("/fp:precise", "/fp:fast")),
    ("win32", "4.11.0", _AUDITED_BUILD.replace("SSE SSE2 SSE3", "SSE SSE2 SSE3 SSE4.1 AVX")),
    ("win32", "4.11.0", _AUDITED_BUILD.replace("Custom HAL:                    NO",
                                               "Custom HAL:                    YES (opencl (ver 0.0.1))")),
    ("win32", "4.11.0", _AUDITED_BUILD.replace("{version}", "4.10.0")),
])
def test_cpu_contract_rejects_unaudited_builds_and_platforms(monkeypatch, platform, version, build):
    monkeypatch.setattr(sys, "platform", platform)
    monkeypatch.setattr(cv2, "__version__", version)
    monkeypatch.setattr(cv2, "getBuildInformation", lambda: build.format(version=version))
    assert not area._cpu_contract()


@pytest.mark.parametrize("image,dsize", [
    (np.empty((16, 16, 3), np.uint8), (5, 5)),
    (np.empty((256, 256), np.float32), (95, 93)),
    (np.empty((256, 256, 2), np.uint8), (95, 93)),
    (np.empty((256, 256), np.uint8)[:, ::2], (72, 93)),
    (np.empty((256, 256), np.uint8), (128, 128)),
    (np.empty((256, 256), np.uint8), (128, 31)),
    (np.empty((256, 256), np.uint8), (300, 121)),
])
def test_ineligible_input_does_not_probe_gpu(image, dsize, monkeypatch):
    if image.shape[:2] != (16, 16):
        monkeypatch.setattr(area, "_MIN_SOURCE_BYTES", 0)
    gpu = area.ExactAreaGpu()
    monkeypatch.setattr(gpu, "_select_device", lambda: pytest.fail("unexpected device probe"))
    assert gpu.resize(image, dsize) is None
    assert gpu.frames_resized == 0 and gpu.device_name == "" and not gpu.fell_back


@pytest.mark.parametrize("memory", [None, (8 * 1024**2, 4 * 1024**3)])
def test_missing_or_low_vram_never_creates_context(memory, monkeypatch):
    from fusion_methods import _openfocus_gpu

    gpu = area.ExactAreaGpu()
    gpu._device = SimpleNamespace(max_mem_alloc_size=1024**3)
    monkeypatch.setattr(_openfocus_gpu, "_free_vram", lambda device: memory)
    assert not gpu._workspace(np.zeros((182, 182), np.uint16), 64, 64, 1, None)
    assert gpu._context is None and gpu._buffers is None


def test_area_gpu_retries_vram_admission_after_missing_read(monkeypatch):
    from fusion_methods import _openfocus_gpu

    clock = FakeClock(10.0)
    readings = iter([None, None, (2 << 30, 4 << 30)])
    monkeypatch.setattr(area.time, "monotonic", clock)
    monkeypatch.setattr(area, "_MIN_SOURCE_BYTES", 0)
    monkeypatch.setattr(_openfocus_gpu, "_free_vram", lambda device: next(readings))
    gpu = area.ExactAreaGpu()
    gpu._cl = object()
    gpu._device = SimpleNamespace(max_mem_alloc_size=1 << 30)
    gpu._round_mode = lambda: 0
    image = np.zeros((182, 182), np.uint16)

    assert gpu.resize(image, (64, 64)) is None
    clock.advance(1.0)
    assert gpu.resize(image, (64, 64)) is None
    clock.advance(2.0)
    assert gpu.resize(image, (64, 64)) is None
    assert next(readings) == (2 << 30, 4 << 30)


def test_opencl_failure_falls_back_once_per_job(monkeypatch):
    gpu = area.ExactAreaGpu()
    calls = []

    def unavailable():
        calls.append(1)
        raise ImportError("OpenCL is optional")

    monkeypatch.setattr(area, "_MIN_SOURCE_BYTES", 0)
    monkeypatch.setattr(gpu, "_select_device", unavailable)
    for _ in range(2):
        assert gpu.resize(np.zeros((182, 182), np.uint8), (64, 64)) is None
    assert calls == [1] and gpu.frames_resized == 0 and gpu.fell_back


@pytest.fixture
def hardware_gpu(monkeypatch):
    from fusion_methods import _openfocus_gpu

    if not area._cpu_contract() or cv2.ipp.useIPP_NotExact():
        pytest.skip("requires the audited Windows OpenCV CPU resize path")
    cl = pytest.importorskip("pyopencl")
    if not _openfocus_gpu.gpu_available():
        pytest.skip("requires a real OpenCL GPU")
    device = _openfocus_gpu._device(cl)
    if not _openfocus_gpu._free_vram(device):
        pytest.skip("requires free VRAM measurement on the selected GPU")
    monkeypatch.setattr(area, "_MIN_SOURCE_BYTES", 0)
    return area.ExactAreaGpu()


def test_hardware_preserves_cpu_rounding_at_a_contraction_boundary(hardware_gpu):
    image = np.zeros((182, 182), np.uint16)
    image[45:49, 150:154] = [
        [28550, 21772, 24199, 20825],
        [42214, 5662, 52825, 53770],
        [42571, 22251, 4893, 49935],
        [64960, 24948, 45040, 56335],
    ]
    expected = cv2.resize(image, (64, 64), interpolation=cv2.INTER_AREA)
    assert expected[16, 53] == 29912
    np.testing.assert_array_equal(hardware_gpu.resize(image, (64, 64)), expected)


@pytest.mark.parametrize("dtype,channels", [
    (np.uint8, 1), (np.uint8, 3), (np.uint16, 4), (np.uint16, None),
])
def test_hardware_stripes_reuse_and_return_independent_outputs(hardware_gpu, dtype, channels):
    rng = np.random.default_rng(92)
    shape = (528, 2049) + ((channels,) if channels is not None else ())
    dsize = (2048, 293)
    results = []
    for _ in range(2):
        image = rng.integers(0, np.iinfo(dtype).max + 1, shape, dtype=dtype)
        results.append((hardware_gpu.resize(image, dsize), cv2.resize(image, dsize, interpolation=cv2.INTER_AREA)))
    for actual, expected in results:
        np.testing.assert_array_equal(actual, expected)
    assert hardware_gpu.frames_resized == 2
    assert hardware_gpu.device_name.startswith("OpenCL")


def test_hardware_fractional_eightfold_area_matches_cpu(hardware_gpu):
    rng = np.random.default_rng(170)
    image = rng.integers(0, 65536, (1530, 1965, 3), dtype=np.uint16)
    dsize = (262, 204)
    np.testing.assert_array_equal(
        hardware_gpu.resize(image, dsize),
        cv2.resize(image, dsize, interpolation=cv2.INTER_AREA),
    )


@pytest.mark.parametrize("dtype,channels,reverse,block,base,rounded", [
    (np.uint8, 3, True, (8, 8), (4, 5), (4, 6)),
    (np.uint16, 1, False, (8, 8), (40000, 40001), (40000, 40002)),
    (np.uint16, 4, False, (5, 6), (6, 7), (7, 8)),
])
def test_hardware_whole_block_area_matches_cpu(hardware_gpu, dtype, channels, reverse, block, base, rounded):
    rng = np.random.default_rng(171)
    width, height = 67, 131
    sx, sy = block
    image = rng.integers(0, np.iinfo(dtype).max + 1, (height * sy, width * sx, channels), dtype=dtype)
    stripe_rows = area._TILE_ROWS * 4 // sy
    positions = ((stripe_rows - 1, 0), (stripe_rows, width - 1))
    for (y, x), value in zip(positions, base):
        tile = image[y * sy:(y + 1) * sy, x * sx:(x + 1) * sx]
        tile[:] = value
        tile[:sy // 2] = value + 1
    if reverse:
        image = image[..., ::-1]
    expected = cv2.resize(image, (width, height), interpolation=cv2.INTER_AREA)
    for (y, x), value in zip(positions, rounded):
        assert np.all(expected[y, x] == value)
    np.testing.assert_array_equal(hardware_gpu.resize(image, (width, height)), expected)
    assert hardware_gpu.frames_resized == 1


@pytest.mark.parametrize("outcome", ["device_lost", "drain_failed", "cancelled"])
def test_ecc_area_program_cache_failure_recovery(monkeypatch, outcome):
    from fusion_methods import _openfocus_gpu

    drain_fails = outcome == "drain_failed"
    builds, events, gpu_holder = [], [], []
    fail_copy = [False]
    cancelled_readbacks = []

    class FakeError(Exception):
        pass

    class FakeProgram:
        def __init__(self, ctx, _src):
            self.ctx = ctx

        def build(self):
            builds.append(self.ctx)
            return self

    class FakeQueue:
        def finish(self):
            events.append(("finish", gpu_holder[-1]._buffers is not None))
            if drain_fails:
                raise FakeError("queue could not drain")

    def fake_enqueue_copy(queue, dst, src, is_blocking=True):
        if fail_copy[0] and is_blocking:
            if outcome == "cancelled":
                cancelled_readbacks.append(dst.shape[0])
                return
            raise ValueError("host readback failed") if drain_fails else FakeError("queue lost")

    fake_cl = SimpleNamespace(
        Error=FakeError,
        device_fp_config=SimpleNamespace(ROUND_TO_NEAREST=1),
        mem_flags=SimpleNamespace(READ_ONLY=1, WRITE_ONLY=2, COPY_HOST_PTR=4),
        Context=lambda devs: ("ctx", len(builds)),
        CommandQueue=lambda ctx, device=None: FakeQueue(),
        Program=FakeProgram,
        Kernel=lambda prg, name: (lambda *args, **kwargs: None),
        Buffer=lambda *args, **kwargs: object(),
        enqueue_copy=fake_enqueue_copy,
    )
    fake_dev = SimpleNamespace(
        int_ptr=999, name="Fake GPU", vendor="FakeVendor", driver_version="1.0",
        global_mem_size=8 * 1024**3, max_mem_alloc_size=2 * 1024**3,
        endian_little=True, single_fp_config=1,
    )

    area._invalidate_program_cache()
    monkeypatch.setitem(sys.modules, "pyopencl", fake_cl)
    monkeypatch.setattr(area, "_cpu_contract", lambda: True)
    monkeypatch.setattr(area, "_MIN_SOURCE_BYTES", 0)
    monkeypatch.setattr(area, "_TILE_ROWS", 32)
    monkeypatch.setattr(cv2.ipp, "useIPP_NotExact", lambda: False)
    monkeypatch.setattr(_openfocus_gpu, "_device", lambda cl: fake_dev)
    monkeypatch.setattr(_openfocus_gpu, "_free_vram", lambda dev: (4 * 1024**3, 8 * 1024**3))

    def fake_select(self):
        self._round_mode = lambda: 0
        self._device = fake_dev
        self._cl = fake_cl
        return True

    image = np.zeros((182, 182, 3), np.uint8)[..., ::-1]
    try:
        g1 = area.ExactAreaGpu()
        gpu_holder.append(g1)
        monkeypatch.setattr(g1, "_select_device", lambda: fake_select(g1))
        assert g1.resize(image, (64, 64)) is not None

        g2 = area.ExactAreaGpu(should_cancel=lambda: bool(cancelled_readbacks))
        gpu_holder.append(g2)
        monkeypatch.setattr(g2, "_select_device", lambda: fake_select(g2))
        assert g2.resize(image, (64, 64)) is not None
        assert len(builds) == 1 and g1._context is g2._context and g1._queue is g2._queue

        fail_copy[0] = True
        if outcome == "cancelled":
            with pytest.raises(RegistrationCancelled):
                g2.resize(image, (64, 64))
            assert len(cancelled_readbacks) == 1 and not events and g2.frames_resized == 1
            fail_copy[0] = False
            cancelled_readbacks.clear()
            assert g2.resize(image, (64, 64)) is not None
            assert len(builds) == 1
            return

        assert g2.resize(image, (64, 64)) is None
        assert events == [("finish", True)]
        assert g2._disabled is True and g2._buffers is None and area._PROGRAM_CACHE is None

        fail_copy[0] = False
        g3 = area.ExactAreaGpu()
        monkeypatch.setattr(g3, "_select_device", lambda: fake_select(g3))
        assert g3.resize(image, (64, 64)) is not None
        assert len(builds) == 2 and g3._queue is not g1._queue
    finally:
        area._invalidate_program_cache()


# ---------------------------------------------------------------------------
# 2. Native ECC Homography Solver & Registration Integration
# ---------------------------------------------------------------------------

def test_ecc_native_identity_and_fallback_conditions():
    tpl = _make_textured_gray(256, 384, seed=1)
    cc, warp = find_transform_ecc_homography(tpl, tpl.copy())
    assert cc == pytest.approx(1.0, abs=1e-6)
    assert warp is not None and np.allclose(warp, np.eye(3, dtype=np.float32), atol=1e-6)

    tiny = np.zeros((10, 10), dtype=np.float32)
    assert find_transform_ecc_homography(tiny, tiny) == (None, None)

    flat = np.full((64, 64), 0.5, dtype=np.float32)
    tex = _make_textured_gray(64, 64, seed=5)
    assert find_transform_ecc_homography(flat, tex) == (None, None)
    assert find_transform_ecc_homography(tex, flat) == (None, None)

    bad = tex.copy()
    bad[5, 5] = np.nan
    assert find_transform_ecc_homography(tex, bad) == (None, None)
    assert find_transform_ecc_homography(tex, np.zeros((64, 63), dtype=np.float32)) == (None, None)


@pytest.mark.parametrize("name,tx,ty,scale,angle,px,py,blur,gain,bias,tol_px", [
    ("small_shift", 1.7, -1.1, 1.0, 0.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.03),
    ("breathing_rot", 1.3, -0.9, 1.008, 0.4, 0.0, 0.0, 0.0, 1.0, 0.0, 0.04),
    ("perspective", 0.8, 0.6, 1.004, 0.2, 8e-6, -6e-6, 0.0, 1.0, 0.0, 0.06),
    ("large_shift", 12.6, -8.4, 1.0, 0.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.05),
    ("huge_shift", 24.5, -16.8, 1.0, 0.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.08),
    ("defocus_breathing", 1.8, -1.3, 1.006, 0.15, 0.0, 0.0, 2.0, 1.0, 0.0, 0.15),
    ("exposure_shift", 2.1, -1.4, 1.005, 0.25, 0.0, 0.0, 0.0, 1.35, 0.08, 0.05),
])
def test_ecc_native_motion_regimes(name, tx, ty, scale, angle, px, py, blur, gain, bias, tol_px):
    h, w = 360, 640
    tpl = _make_textured_gray(h, w, seed=42)
    m_true = _build_homography(w, h, tx, ty, scale, angle, px, py)
    src = cv2.warpPerspective(tpl, m_true, (w, h), flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_REFLECT)
    if blur > 0.0:
        src = cv2.GaussianBlur(src, (0, 0), blur)
    if gain != 1.0 or bias != 0.0:
        src = np.clip(src * gain + bias, 0.0, 1.0).astype(np.float32)

    cc, warp = find_transform_ecc_homography(tpl, src, max_iter=50, eps=1e-4)
    assert cc is not None and warp is not None
    assert cc > (0.94 if blur > 0.0 else 0.995)
    err = _corner_error(warp, m_true, w, h)
    assert err < tol_px, f"{name}: corner error {err:.4f} >= {tol_px}"


@pytest.mark.parametrize("shape", [(24, 32), (63, 127), (576, 1024)])
def test_ecc_native_edge_shapes_and_strided_input(shape):
    h, w = shape
    tpl = _make_textured_gray(h + 6, w + 8, seed=9)
    m_true = _build_homography(w, h, 1.25, -0.85, scale=1.003, angle_deg=0.2)
    tpl_view = tpl[2:2 + h, 3:3 + w]
    assert not tpl_view.flags.c_contiguous
    src_view = cv2.warpPerspective(
        np.ascontiguousarray(tpl_view), m_true, (w, h), flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_REFLECT,
    )
    cc, warp = find_transform_ecc_homography(tpl_view, src_view)
    assert cc is not None and warp is not None
    assert _corner_error(warp, m_true, w, h) < (0.22 if min(h, w) < 48 else 0.12)


def test_registration_flat_frame_and_monkeypatch_hooks(monkeypatch):
    tex_u8 = np.clip(_make_textured_gray(128, 160, seed=11) * 255.0, 0, 255).astype(np.uint8)
    tex_bgr = np.stack([tex_u8, tex_u8, tex_u8], axis=2)
    flat_bgr = np.full_like(tex_bgr, 128)

    with pytest.raises(RejectedAlignmentFrame) as rejected:
        _align_ecc_impl([tex_bgr, flat_bgr], thread_count=1, failure_policy="fail")
    assert str(rejected.value) == "ECC alignment failed at frame 2: ECC failed to converge"

    report = []
    token = alignment_report.set(report)
    try:
        out = _align_ecc_impl([tex_bgr, flat_bgr], thread_count=1, failure_policy="continue")
    finally:
        alignment_report.reset(token)
    assert len(out) == 2 and report[-1]["status"] == "fallback"

    tpl_g = _make_textured_gray(128, 160, seed=12)
    src_g = cv2.warpPerspective(
        tpl_g, _build_homography(160, 128, 1.5, -1.0), (160, 128),
        flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_REFLECT,
    )
    f0 = np.repeat((tpl_g * 255.0).astype(np.uint8)[:, :, None], 3, axis=2)
    f1 = np.repeat((src_g * 255.0).astype(np.uint8)[:, :, None], 3, axis=2)

    calls = []
    monkeypatch.setattr(
        reg_mod.cv2, "findTransformECC",
        lambda t, s, warp, mode, criteria, mask=None, gauss=1: calls.append((t.shape, mode))
        or (0.9123, np.eye(3, dtype=np.float32)),
    )
    report = []
    token = alignment_report.set(report)
    try:
        _align_ecc_impl([f0, f1], thread_count=1)
    finally:
        alignment_report.reset(token)
    assert len(calls) == 1 and report[-1]["quality"] == pytest.approx(0.9123, rel=1e-5)

    monkeypatch.setattr(reg_mod.cv2, "findTransformECC", reg_mod._ORIGINAL_FIND_TRANSFORM_ECC)
    monkeypatch.setattr(reg_mod, "_load_ecc_native", lambda: None)
    out_cv = ImageRegistration(method="ecc", downscale_width=160).process([f0, f1], thread_count=1)
    assert len(out_cv) == 2

    monkeypatch.setattr(reg_mod, "_load_ecc_native", lambda: (lambda *a, **kw: (None, None)))
    out_fb = ImageRegistration(method="ecc", downscale_width=160).process([f0, f1], thread_count=1)
    assert len(out_fb) == 2 and np.allclose(out_fb[1], out_cv[1])


@pytest.mark.parametrize("dtype_name", ["uint8", "uint16"])
@pytest.mark.parametrize("defer_warps", [False, True])
def test_registration_multithread_determinism(dtype_name, defer_warps):
    h, w = 240, 320
    tpl_f = _make_textured_gray(h, w, seed=21)
    frames = []
    for i in range(4):
        m = _build_homography(w, h, 0.8 * i, -0.5 * i, scale=1.002 ** i, angle_deg=0.08 * i)
        g = cv2.warpPerspective(tpl_f, m, (w, h), flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_REFLECT)
        bgr = np.stack([g, np.roll(g, 1, axis=1), np.roll(g, 1, axis=0)], axis=2)
        if dtype_name == "uint8":
            frames.append(np.clip(np.rint(bgr * 255.0), 0, 255).astype(np.uint8))
        else:
            frames.append(np.clip(np.rint(bgr * 65535.0), 0, 65535).astype(np.uint16))

    ref_pixels = ref_transforms = None
    for tc in (1, 2, 4):
        report = []
        token = alignment_report.set(report)
        try:
            reg = ImageRegistration(method="ecc", downscale_width=320, use_gpu=False, defer_warps=defer_warps)
            aligned = reg.process(frames, output_path=None, thread_count=tc)
        finally:
            alignment_report.reset(token)
        mats = [entry["transform"] for entry in report if "transform" in entry]
        resolved = [np.asarray(resolve_frame(item)) for item in aligned]
        if ref_pixels is None:
            ref_pixels, ref_transforms = resolved, mats
        else:
            assert len(mats) == len(ref_transforms)
            for a, b in zip(mats, ref_transforms):
                assert np.allclose(a, b, atol=1e-5, rtol=1e-5)
            for p_cur, p_ref in zip(resolved, ref_pixels):
                assert np.array_equal(p_cur, p_ref)


def test_ecc_cpp_matches_numba_fallback_and_pyramid_api(monkeypatch):
    from core import _ecc_native, _native

    assert _native.native_available()
    tpl = _make_textured_gray(320, 480, seed=77)
    m_true = _build_homography(480, 320, 4.2, -3.1, scale=1.007, angle_deg=0.35, px=4e-6, py=-3e-6)
    src = cv2.warpPerspective(tpl, m_true, (480, 320), flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_REFLECT)

    cc_cpp, w_cpp = _ecc_native.find_transform_ecc_homography(tpl, src, num_threads=2)
    cc_pyr, w_pyr = _ecc_native.find_transform_ecc_homography_pyramids(
        _ecc_native.build_ecc_pyramid(tpl), _ecc_native.build_ecc_pyramid(src), num_threads=1,
    )
    assert cc_cpp is not None and w_cpp is not None and w_pyr is not None
    assert cc_cpp == pytest.approx(cc_pyr, abs=1e-6)
    assert _corner_error(w_cpp, w_pyr, 480, 320) < 1e-4

    monkeypatch.setattr(_native, "load_native", lambda: None)
    cc_nb, w_nb = _ecc_native.find_transform_ecc_homography(tpl, src)
    assert cc_nb is not None and w_nb is not None
    assert cc_cpp == pytest.approx(cc_nb, abs=1e-5)
    assert _corner_error(w_cpp, w_nb, 480, 320) < 0.01


def test_fast_ecc_refine_failure_falls_back_to_exact_solver(monkeypatch):
    from core import _ecc_native

    matrix = np.eye(3, dtype=np.float64)
    matrix[0, 2] = 1.25

    class FakeNative:
        def __init__(self):
            self.calls = []

        def simd_info(self):
            return "Scalar"

        def ecc_refine_pyramids_fast(self, *args):
            self.calls.append("fast")
            return False, 0.0, matrix

        def ecc_refine_pyramids(self, *args):
            self.calls.append("exact")
            return True, 0.99, matrix

    fake_native = FakeNative()
    monkeypatch.setattr(_ecc_native, "_coarsest_initial_warp",
                        lambda *args, **kwargs: np.eye(3, dtype=np.float64))
    plane = np.zeros((32, 32), dtype=np.float32)
    cc, warp = _ecc_native.find_transform_ecc_homography_pyramids(
        [plane], [plane], _prechecked=(fake_native, (True, True, False, 0.5)), fast=True)
    assert fake_native.calls == ["fast", "exact"]
    assert cc == 0.99
    np.testing.assert_array_equal(warp, matrix.astype(np.float32))


@pytest.mark.parametrize("accelerate_ecc", [False, True])
def test_jpeg_ecc_dct_fast_path_and_file_fingerprint_roundtrip(tmp_path, monkeypatch, accelerate_ecc):
    from PIL import Image
    from core import frame_resolution_cache, frame_storage

    scratch = tmp_path / "scratch"
    scratch.mkdir()
    monkeypatch.setattr(frame_storage, "_storage_directory", str(scratch))
    tpl = _make_textured_gray(1500, 2000, seed=31)
    m_true = _build_homography(2000, 1500, 3.5, -2.5, scale=1.003, angle_deg=0.15)
    src = cv2.warpPerspective(tpl, m_true, (2000, 1500), flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_REFLECT)
    frames = []
    for idx, plane in enumerate((tpl, src)):
        rgb = np.repeat(np.clip(np.rint(plane * 255.0), 0, 255).astype(np.uint8)[:, :, None], 3, axis=2)
        p = tmp_path / f"frame_{idx}.jpg"
        Image.fromarray(rgb, "RGB").save(p, format="JPEG", quality=95)
        frames.append(source_frames.scan_source(str(p), header_only=True)[0])

    source_frames.SOURCE_CACHE.clear()
    report = []
    token = alignment_report.set(report)
    registration = ImageRegistration(
        method="ecc", downscale_width=1000, defer_warps=True, accelerate_ecc=accelerate_ecc,
    )
    try:
        with frame_storage.scratch_directory(), frame_resolution_cache.render_scope(frames):
            out = registration.process(frames, thread_count=2)
            cache_entries = len(list(scratch.glob("*")))
    finally:
        alignment_report.reset(token)

    plan = registration.alignment_plan
    assert len(out) == 2 and len(plan.stages) == 1 and cache_entries == 0
    assert all(src_fp.digest_kind == "file" for src_fp in plan.stages[0].sources)
    for frame, identity in zip(frames, plan.stages[0].sources, strict=True):
        with open(frame.path, "rb") as stream:
            assert identity.sha256 == hashlib.sha256(stream.read()).hexdigest()
    assert report[1]["status"] == "aligned"
    assert _corner_error(np.linalg.inv(report[1]["transform"]), m_true, 2000, 1500) < 0.25

    restored = type(plan).from_dict(plan.to_dict())
    assert restored == plan
    dummy_arr = np.empty(frames[0].shape, dtype=frames[0].dtype)
    restored.stages[0].sources[0].validate_pixels(dummy_arr, source=frames[0])
    with open(frames[0].path, "ab") as fh:
        fh.write(b"x")
    with pytest.raises((OSError, ValueError)):
        restored.stages[0].sources[0].validate_pixels(dummy_arr, source=frames[0])


# ---------------------------------------------------------------------------
# 3. Parallel Frame Preparation & Pair Estimation
# ---------------------------------------------------------------------------

class _Recorder:
    def __init__(self, prepare_delay: float = 0.02, estimate_delay: float = 0.005):
        self.lock = threading.Lock()
        self.running = self.peak = self.prepares_running = self.peak_prepares = self.peak_retained = 0
        self.retained: set[int] = set()
        self.prepare_delay = prepare_delay
        self.estimate_delay = estimate_delay
        self.pairs: list[int] = []

    def _track(self, prepare: bool, delta: int) -> None:
        with self.lock:
            self.running += delta
            if delta > 0:
                self.peak = max(self.peak, self.running)
            if prepare:
                self.prepares_running += delta
                if delta > 0:
                    self.peak_prepares = max(self.peak_prepares, self.prepares_running)

    def prepare(self, value: int):
        self._track(True, 1)
        try:
            time.sleep(self.prepare_delay * (1 + value % 3))
            with self.lock:
                self.retained.add(value)
                self.peak_retained = max(self.peak_retained, len(self.retained))
            return (value * 10, f"id-{value}")
        finally:
            self._track(True, -1)

    def estimate(self, index: int, previous, current):
        self._track(False, 1)
        try:
            time.sleep(self.estimate_delay)
            with self.lock:
                self.retained.discard(index - 1)
                self.pairs.append(index)
            return (index, previous[0], current[0])
        finally:
            self._track(False, -1)


@pytest.mark.parametrize("workers", [2, 3, 6])
def test_results_keep_pair_order_and_identities_keep_frame_order(workers):
    recorder = _Recorder()
    values = list(range(11))
    results, identities = _prepare_and_estimate_pairs(values, recorder.prepare, recorder.estimate, workers)
    assert results == [(index, (index - 1) * 10, index * 10) for index in range(1, 11)]
    assert identities == [f"id-{value}" for value in values]
    assert sorted(recorder.pairs) == list(range(1, 11))


@pytest.mark.parametrize("workers", [2, 4])
def test_never_more_tasks_than_the_thread_budget_and_preparation_overlaps(workers):
    recorder = _Recorder()
    _prepare_and_estimate_pairs(list(range(12)), recorder.prepare, recorder.estimate, workers)
    assert recorder.peak <= workers and recorder.peak_prepares >= 2


def test_prepared_frames_ahead_of_the_estimates_stay_within_the_window():
    recorder = _Recorder(prepare_delay=0.002, estimate_delay=0.02)
    _prepare_and_estimate_pairs(list(range(16)), recorder.prepare, recorder.estimate, 3, window=4)
    assert recorder.peak_retained <= 4


@pytest.mark.parametrize("stall_first", [False, True])
def test_prepared_pixel_owners_release_within_window(stall_first):
    class Pixels:
        pass

    live = weakref.WeakSet()
    lock = threading.Lock()
    peak = 0
    release = threading.Event()
    timer = threading.Timer(0.3, release.set) if stall_first else None

    def prepare(value):
        nonlocal peak
        pixels = Pixels()
        with lock:
            live.add(pixels)
            peak = max(peak, len(live))
        return pixels, value

    def estimate(index, _prev, _cur):
        if stall_first and index == 1:
            release.wait(5)
        elif not stall_first:
            time.sleep(0.002)
        return index

    if timer is not None:
        timer.start()
    try:
        results, _ = _prepare_and_estimate_pairs(
            list(range(12 if stall_first else 40)), prepare, estimate, 3, window=4,
        )
    finally:
        if timer is not None:
            timer.cancel()
        release.set()
    assert peak <= 4
    if stall_first:
        assert results == list(range(1, 12))
    else:
        assert not live


def test_on_prepared_sees_each_frame_once_and_rejects_under_two_values():
    seen = []
    lock = threading.Lock()
    recorder = _Recorder(prepare_delay=0.001, estimate_delay=0.001)
    _prepare_and_estimate_pairs(
        list(range(6)), recorder.prepare, recorder.estimate, 2,
        on_prepared=lambda index, prepared: lock.__enter__() and (
            seen.append((index, prepared[0])), lock.__exit__(None, None, None),
        ),
    )
    assert sorted(seen) == [(index, index * 10) for index in range(6)]
    with pytest.raises(ValueError):
        _prepare_and_estimate_pairs([1], lambda v: (v, v), lambda i, p, c: i, 2)


def test_a_failed_preparation_stops_the_run_and_running_calls_finish_first():
    finished = []

    def prepare(value):
        if value == 3:
            raise ValueError("decode failed")
        time.sleep(0.03)
        finished.append(value)
        return (value, value)

    started = time.perf_counter()
    with pytest.raises(ValueError, match="decode failed"):
        _prepare_and_estimate_pairs(list(range(40)), prepare, lambda i, p, c: i, 3)
    assert time.perf_counter() - started < 5
    snapshot = list(finished)
    time.sleep(0.1)
    assert finished == snapshot and max(snapshot) < 10


@pytest.mark.parametrize("error_type", [ValueError, RegistrationCancelled])
def test_late_preparation_failure_preserves_the_original_error(monkeypatch, error_type):
    release = threading.Event()
    futures = []
    real_executor = concurrent.futures.ThreadPoolExecutor
    real_exception = concurrent.futures.Future.exception

    class TrackingExecutor(real_executor):
        def submit(self, *args, **kwargs):
            future = super().submit(*args, **kwargs)
            if len(futures) < 2:
                futures.append(future)
            return future

    def exception_after_failure(future, timeout=None):
        if len(futures) == 2 and future is futures[1] and not release.is_set():
            release.set()
            with pytest.raises(error_type, match="late preparation failure"):
                futures[0].result(timeout=5)
        return real_exception(future, timeout)

    def prepare(value):
        if value == 0:
            assert release.wait(5)
            raise error_type("late preparation failure")
        return value, value

    monkeypatch.setattr(concurrent.futures, "ThreadPoolExecutor", TrackingExecutor)
    monkeypatch.setattr(concurrent.futures.Future, "exception", exception_after_failure)
    try:
        with pytest.raises(error_type, match="late preparation failure"):
            _prepare_and_estimate_pairs([0, 1], prepare, lambda i, p, c: i, 2)
    finally:
        release.set()


def test_cancellation_is_raised_and_leaves_no_running_task():
    cancel = threading.Event()
    running = []

    def prepare(value):
        running.append(value)
        time.sleep(0.02)
        if value == 4:
            cancel.set()
        running.remove(value)
        return (value, value)

    with pytest.raises(RegistrationCancelled):
        _prepare_and_estimate_pairs(
            list(range(50)), prepare, lambda i, p, c: i, 3, should_cancel=cancel.is_set,
        )
    assert running == []


@pytest.mark.parametrize("outcome", ["success", "prepare_error", "estimate_error", "cancel"])
def test_worker_openmp_pools_are_serial_and_owner_limit_is_preserved(outcome):
    from threadpoolctl import threadpool_info, threadpool_limits

    def limits():
        return {
            pool["filepath"]: pool["num_threads"]
            for pool in threadpool_info() if pool["user_api"] == "openmp"
        }

    if not limits():
        pytest.skip("No OpenMP runtime installed")
    cancelled = threading.Event()
    with threadpool_limits(limits=3, user_api="openmp"):
        before = limits()

        def prepare(value):
            assert limits() and set(limits().values()) == {1}
            if value == 1 and outcome == "prepare_error":
                raise ValueError("decode failed")
            if value == 1 and outcome == "cancel":
                cancelled.set()
            return value, value

        def estimate(index, _prev, _cur):
            if outcome == "estimate_error":
                raise RuntimeError("estimation failed")
            return index

        if outcome == "success":
            _prepare_and_estimate_pairs(list(range(8)), prepare, estimate, 3, should_cancel=cancelled.is_set)
        else:
            error = {"prepare_error": ValueError, "estimate_error": RuntimeError, "cancel": RegistrationCancelled}[outcome]
            with pytest.raises(error):
                _prepare_and_estimate_pairs(list(range(8)), prepare, estimate, 3, should_cancel=cancelled.is_set)
        assert limits() == before


def test_ecc_openmp_scope_preserves_concurrent_blas_change():
    script = """
import sys
from threadpoolctl import ThreadpoolController
from core.registration import _prepare_and_estimate_pairs

controller = ThreadpoolController()
libraries = [item for item in controller.select(user_api="blas").info()
             if item.get("internal_api") == "openblas"
             and item.get("threading_layer") in ("pthreads", "windows")]
if not libraries:
    sys.exit(77)
target = controller.select(filepath=libraries[0]["filepath"])
before = target.info()[0]["num_threads"]
if before is None:
    sys.exit(77)
desired = 1 if before != 1 else 2
observed = []

def prepare(value):
    if value == 0:
        target.limit(limits=desired)
        observed.append(target.info()[0]["num_threads"])
    return value, value

_prepare_and_estimate_pairs([0, 1], prepare, lambda i, previous, current: i, 2)
if observed != [desired]:
    sys.exit(77)
assert target.info()[0]["num_threads"] == desired
"""
    result = subprocess.run([sys.executable, "-c", script], capture_output=True, text=True, timeout=30)
    if result.returncode == 77:
        pytest.skip("No independently adjustable process-wide OpenBLAS runtime")
    assert result.returncode == 0, result.stdout + result.stderr


def test_failed_estimate_drains_preparation_before_returning():
    started, finished = threading.Event(), threading.Event()

    def prepare(value):
        if value == 2:
            started.set()
            time.sleep(0.05)
            finished.set()
        return value, value

    def estimate(_index, _prev, _cur):
        assert started.wait(2)
        raise ValueError("estimation failed")

    with pytest.raises(ValueError, match="estimation failed"):
        _prepare_and_estimate_pairs(list(range(10)), prepare, estimate, 3)
    assert finished.is_set()


def _source_stack(tmp_path, count: int = 5):
    rng = np.random.default_rng(5)
    base = cv2.GaussianBlur(rng.integers(0, 65535, (220, 260)).astype(np.float32), (0, 0), 4)
    base = cv2.normalize(base, None, 2000, 60000, cv2.NORM_MINMAX)
    sources = []
    for index in range(count):
        shift = np.float32([[1.0 + 0.002 * index, 0, 1.5 * index], [0, 1.0 + 0.002 * index, -1.0 * index]])
        frame = cv2.warpAffine(base, shift, (260, 220), flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_REFLECT)
        frame = np.dstack([frame, frame * 0.9, frame * 0.8]).astype(np.uint16)
        path = tmp_path / f"frame-{index}.png"
        assert cv2.imwrite(str(path), frame)
        sources.append(source_frames.scan_source(str(path), header_only=True)[0])
    return sources


@pytest.mark.parametrize("defer", [False, True])
def test_ecc_gives_identical_frames_at_every_thread_count(tmp_path, defer):
    sources = _source_stack(tmp_path)
    outputs = {}
    for threads in (1, 2, 4):
        source_frames.SOURCE_CACHE.clear()
        engine = ImageRegistration("ecc", downscale_width=120, defer_warps=defer)
        frames = engine.process(sources, thread_count=threads)
        outputs[threads] = [np.array(resolve_frame(frame)) for frame in frames]
    for threads in (2, 4):
        assert len(outputs[threads]) == len(outputs[1])
        for expected, actual in zip(outputs[1], outputs[threads]):
            np.testing.assert_array_equal(actual, expected)


def test_ecc_prepares_on_pool_threads_when_given_several(tmp_path, monkeypatch):
    from core import resource_policy

    sources = _source_stack(tmp_path, count=6)
    snapshot = resource_policy.ResourceSnapshot(
        available_ram=4 * 1024**3, total_ram=8 * 1024**3,
        physical_cores=4, logical_cpus=4, physical_cores_known=True,
    )
    monkeypatch.setattr(resource_policy, "probe_resources", lambda *args, **kwargs: snapshot)
    barrier = threading.Barrier(2)
    lock = threading.Lock()
    state = {"running": 0, "peak": 0, "threads": set(), "calls": 0}
    original = source_frames.resolve_frame

    def slow_resolve(frame, *args, **kwargs):
        with lock:
            state["running"] += 1
            state["peak"] = max(state["peak"], state["running"])
            state["threads"].add(threading.get_ident())
            state["calls"] += 1
            first_pair = state["calls"] <= 2
        try:
            if first_pair:
                barrier.wait(timeout=5)
            return original(frame, *args, **kwargs)
        finally:
            with lock:
                state["running"] -= 1

    monkeypatch.setattr(source_frames, "resolve_frame", slow_resolve)
    source_frames.SOURCE_CACHE.clear()
    ImageRegistration("ecc", downscale_width=120, defer_warps=True).process(sources, thread_count=3)
    assert state["peak"] >= 2 and threading.get_ident() not in state["threads"]


@pytest.mark.parametrize("dtype", [np.uint8, np.uint16])
def test_ecc_blur5_norm_cpp_matches_cv2(dtype):
    from core import _native

    assert _native.native_available()
    native = _native.load_native()
    blur = native.of_ecc_blur5_norm_f32
    rng = np.random.default_rng(2026)
    src = rng.integers(0, np.iinfo(dtype).max + 1, (37, 53), dtype=dtype)
    out = np.empty(src.shape, dtype=np.float32)
    assert blur(src, out, 2) == 0
    expected = cv2.GaussianBlur(src, (5, 5), 0).astype(np.float32)
    expected /= 65535.0 if dtype == np.uint16 else 255.0
    assert float(np.max(np.abs(out - expected))) < 1e-5
