"""Parity and transfer-count gates for the OpenCL ingest/post-epilogue chain.

The device kernels in ``fusion_methods._openfocus_gpu_post`` are compared
against their CPU references (OpenCV warp/resize/blur + the exposure helpers):

* ingest: warped + exposure-multiplied frame vs ``cv2.warpPerspective``,
* exposure mean: device workgroup reduction vs the CPU frame mean,
* epilogue: ``base_correct`` + ``sharpen_output`` + quantization vs OpenCV,
* transfer accounting: one upload per ingested frame and exactly one readback
  of the fused output.

Every test skips cleanly when OpenCL is unavailable.
"""
import numpy as np
import pytest

from fusion_methods import _openfocus_gpu_post

_HEIGHT, _WIDTH, _FRAMES = 64, 80, 3


def _gpu_available() -> bool:
    from fusion_methods import _openfocus_gpu
    return bool(_openfocus_gpu.gpu_available())


pytestmark = pytest.mark.skipif(not _gpu_available(), reason="OpenCL GPU is unavailable")


def _stack(dtype, count=_FRAMES, height=_HEIGHT, width=_WIDTH):
    rng = np.random.default_rng(1234)
    peak = 255 if dtype == np.uint8 else (65535 if dtype == np.uint16 else 255.0)
    return [(rng.random((height, width, 3)) * peak).astype(dtype) for _ in range(count)]


def _warp_matrix() -> np.ndarray:
    theta, scale = np.deg2rad(3.0), 1.02
    return np.array([[scale * np.cos(theta), -scale * np.sin(theta), 4.0],
                     [scale * np.sin(theta), scale * np.cos(theta), -2.0],
                     [3e-4, 1e-4, 1.0]], np.float32)


def _psnr(reference, actual, data_range):
    mse = float(np.mean((reference.astype(np.float64) - actual.astype(np.float64)) ** 2))
    return 99.0 if mse <= 1e-12 else float(10.0 * np.log10(data_range ** 2 / mse))


def _cpu_warp_expose(frame, matrix, gain):
    import cv2
    warped = cv2.warpPerspective(frame.astype(np.float32), matrix, (frame.shape[1], frame.shape[0]),
                                flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_CONSTANT)
    return np.clip(warped * gain, 0.0, 65535.0 if frame.dtype == np.uint16 else 255.0)


@pytest.mark.parametrize("dtype", [np.uint8, np.uint16], ids=["8bit", "16bit"])
@pytest.mark.parametrize("interpolation", ["linear", "cubic"])
def test_ingest_warps_and_exposes_like_opencv(dtype, interpolation):
    frame = _stack(dtype, count=1)[0]
    matrix = _warp_matrix()
    gain = 1.25
    chain = _openfocus_gpu_post.GpuPostChain()
    out = chain.ingest_one(frame, np.linalg.inv(matrix).reshape(-1), gain, interpolation=interpolation,
                           clamp_max=65535.0 if dtype == np.uint16 else 255.0)
    import cv2
    flag = cv2.INTER_LINEAR if interpolation == "linear" else cv2.INTER_CUBIC
    warped = cv2.warpPerspective(frame.astype(np.float32), matrix, (frame.shape[1], frame.shape[0]),
                                flags=flag, borderMode=cv2.BORDER_CONSTANT)
    reference = np.clip(warped * gain, 0.0, 65535.0 if dtype == np.uint16 else 255.0)
    psnr = _psnr(reference, out, 65535.0 if dtype == np.uint16 else 255.0)
    floor = 60.0 if dtype == np.uint16 else 50.0
    assert psnr >= floor, f"ingest PSNR {psnr:.2f} dB below {floor} dB"


def test_exposure_mean_matches_cpu():
    frames, matrix = _stack(np.uint8), _warp_matrix()
    gains = [1.0, 1.2, 0.8]
    chain = _openfocus_gpu_post.GpuPostChain()
    means, _ = chain.run(frames, matrices=[np.linalg.inv(matrix).reshape(-1)] * len(frames), gains=gains)
    expected = [float(_cpu_warp_expose(frame, matrix, gain).mean()) for frame, gain in zip(frames, gains)]
    assert means.shape == (len(frames),)
    for got, want in zip(means, expected):
        assert abs(float(got) - want) <= max(1e-3, 1e-5 * want), (got, want)


def _cpu_base_correction(fused, base, sigma=32.0, scale=8):
    import cv2
    height, width = fused.shape[:2]
    small = (max(1, width // scale), max(1, height // scale))
    low_out = cv2.GaussianBlur(cv2.resize(fused, small, interpolation=cv2.INTER_AREA), (0, 0), sigma / scale)
    low_base = cv2.GaussianBlur(cv2.resize(base, small, interpolation=cv2.INTER_AREA), (0, 0), sigma / scale)
    diff = low_base - low_out
    corrected = cv2.resize(diff, (width, height), interpolation=cv2.INTER_LINEAR)
    if corrected.ndim == 2 and fused.ndim == 3:
        corrected = corrected[..., None]
    return np.clip(fused + corrected, 0, 255)


def test_post_epilogue_matches_cpu_base_and_sharpen():
    rng = np.random.default_rng(7)
    fused = (rng.random((_HEIGHT, _WIDTH, 3)) * 255).astype(np.float32)
    base = (rng.random((_HEIGHT, _WIDTH, 3)) * 255).astype(np.float32)
    chain = _openfocus_gpu_post.GpuPostChain()

    corrected = chain.run(fused=fused, base=base, sigma=32.0, scale=8, out_dtype=np.float32)[1]
    reference = _cpu_base_correction(fused, base)
    assert _psnr(reference, corrected, 255.0) >= 60.0

    sharpened = chain.run(fused=fused, base=base, sharpen_strength=100, out_dtype=np.float32)[1]
    import cv2
    sharpen_reference = reference + 0.5 * (reference - cv2.GaussianBlur(reference.astype(np.float32), (0, 0), 1.0))
    assert _psnr(sharpen_reference, sharpened, 255.0) >= 60.0

    quantized = chain.run(fused=fused, base=base, sharpen_strength=100, out_dtype=np.uint8)[1]
    expected = np.rint(np.clip(sharpen_reference, 0, 255)).astype(np.uint8)
    assert quantized.dtype == np.uint8
    assert np.max(np.abs(quantized.astype(np.int16) - expected.astype(np.int16))) <= 1


def test_one_upload_per_frame_and_one_readback_of_fused_output():
    frames = _stack(np.uint8)
    rng = np.random.default_rng(3)
    fused = (rng.random((_HEIGHT, _WIDTH, 3)) * 255).astype(np.float32)
    base = (rng.random((_HEIGHT, _WIDTH, 3)) * 255).astype(np.float32)
    chain = _openfocus_gpu_post.GpuPostChain()
    means, output = chain.run(frames, gains=[1.0, 1.1, 0.9], fused=fused, base=base,
                              sharpen_strength=100, out_dtype=np.uint8)
    assert output is not None and means.shape == (len(frames),)
    assert chain.frame_uploads == len(frames), "each frame must be uploaded exactly once"
    assert chain.readbacks == 1, "the fused output must be read back exactly once"


def test_bit_exact_and_unsupported_paths_keep_the_cpu_path():
    from core.precision import BIT_EXACT, precision_scope
    from core.multi_focus_fusion import MultiFocusFusion
    rng = np.random.default_rng(11)
    frame = (rng.random((_HEIGHT, _WIDTH, 3)) * 255).astype(np.uint8)
    fusion = MultiFocusFusion(algorithm='openfocus_a', sort_mode='off', tile_enabled=False, base_frame='first')
    with precision_scope(BIT_EXACT):
        assert fusion._gpu_base_correction(frame.astype(np.float32), frame.astype(np.float32),
                                          out_dtype=np.float32,
                                          should_cancel=None) is None


@pytest.mark.parametrize("algorithm", ["openfocus_a", "openfocus_b", "openfocus_c"])
def test_fast_render_ingests_each_frame_once_and_reads_back_once(algorithm):
    """ECC-prepared A/B/C render with exposure, base correction and sharpen."""
    from core.multi_focus_fusion import MultiFocusFusion
    from core.resource_policy import ResourceLimitError

    rng = np.random.default_rng(29)
    height, width = 256, 320
    frames = [np.roll((rng.random((height, width, 3)) * 255).astype(np.uint8), i * 3, axis=1)
              for i in range(3)]
    fusion = MultiFocusFusion(algorithm=algorithm, base_frame="first", exposure_match=True,
                              sort_mode="off", tile_enabled=False, use_gpu=True)
    from core.precision import FAST, precision_scope
    try:
        with precision_scope(FAST):
            output = fusion.fuse(frames, thread_count=1, sharpen_output=True)
    except (ResourceLimitError, MemoryError) as exc:
        pytest.skip(f"not enough memory for the zero-roundtrip render: {exc}")
    assert output.shape == (height, width, 3)
    counts = fusion.device_transfer_counts
    assert counts is not None and counts["epilogue_applied"]
    assert counts["gpu_upload_count_per_frame"] == 1, counts
    assert counts["gpu_readback_count"] == 1, counts
    assert counts["frame_uploads"] == counts["frames"] == len(frames), counts


@pytest.mark.parametrize("algorithm", ["openfocus_a", "openfocus_b", "openfocus_c"])
def test_base_frame_none_device_epilogue_matches_cpu(algorithm):
    """L3: base_frame='none' keeps the chain on, so the device epilogue (sharpen
    + quantize, no base delta) must reproduce the CPU quantize+sharpen path."""
    from core.multi_focus_fusion import MultiFocusFusion
    from core.precision import FAST, precision_scope
    from core.resource_policy import ResourceLimitError

    rng = np.random.default_rng(31)
    height, width = 256, 320
    frames = [np.roll((rng.random((height, width, 3)) * 255).astype(np.uint8), i * 3, axis=1)
              for i in range(3)]
    options = dict(algorithm=algorithm, base_frame="none", sort_mode="off", tile_enabled=False)
    cpu = MultiFocusFusion(use_gpu=False, **options)
    gpu = MultiFocusFusion(use_gpu=True, **options)
    try:
        with precision_scope(FAST):
            expected = cpu.fuse([frame.copy() for frame in frames], thread_count=1, sharpen_output=True)
            actual = gpu.fuse([frame.copy() for frame in frames], thread_count=1, sharpen_output=True)
    except (ResourceLimitError, MemoryError) as exc:
        pytest.skip(f"not enough memory for the zero-roundtrip render: {exc}")
    counts = gpu.device_transfer_counts
    assert counts is not None and counts["epilogue_applied"], counts
    assert counts["gpu_readback_count"] == 1, counts
    # The device epilogue quantizes the float32 accumulator (codes / 257); the
    # CPU path quantizes u16 codes (native /257 with the .so, python >>8
    # without).  0.5-strength sharpening amplifies that sub-LSB domain offset to
    # at most 2 - the established device-epilogue tolerance.
    delta = np.max(np.abs(actual.astype(np.int16) - expected.astype(np.int16)))
    assert delta <= 2, f"device epilogue differs from CPU by {delta}"


# ---------------------------------------------------------------------------
# Device workspace boundaries.  Admission is decided from metadata before any
# OpenCL buffer is created, so a fake device plus an allocating stub exercises
# the same code path the real render uses.
# ---------------------------------------------------------------------------

class _AllocationReached(Exception):
    """Raised by the fake buffer factory once the workspace is admitted."""


def _stub_frame(height, width, channels=3, dtype=np.uint8):
    class _HeaderStub:
        shape = (height, width, channels)
        ndim = 3

        def __init__(self):
            self.dtype = np.dtype(dtype)
            self.nbytes = height * width * channels * self.dtype.itemsize
            self.size = height * width * channels

    return _HeaderStub()


def _fake_gpu(cls, max_allocation):
    from types import SimpleNamespace

    def allocate(*args, **kwargs):
        raise _AllocationReached()

    gpu = cls.__new__(cls)
    gpu.cl = SimpleNamespace(Buffer=allocate)
    gpu.ctx = None
    gpu.mf = SimpleNamespace(READ_ONLY=1, READ_WRITE=2, WRITE_ONLY=4, COPY_HOST_PTR=8)
    gpu.device = SimpleNamespace(global_mem_size=16 * 1024 ** 3,
                                 max_mem_alloc_size=max_allocation,
                                 host_unified_memory=False)
    return gpu


def _patch_workspace_env(monkeypatch, free_mib):
    from core import resource_policy
    from fusion_methods import _openfocus_gpu

    def snapshot():
        return resource_policy.ResourceSnapshot(available_ram=8 * 1024 ** 3,
                                                total_ram=16 * 1024 ** 3)

    monkeypatch.setattr(resource_policy, 'probe_memory', snapshot)
    monkeypatch.setattr(resource_policy, 'probe_resources', snapshot)
    monkeypatch.setattr('core.precision.is_fast', lambda: True)
    monkeypatch.setattr(_openfocus_gpu, '_free_vram',
                        lambda _: (free_mib * 1024 ** 2, 8188 * 1024 ** 2))


def test_device_workspace_sizes_layout():
    from fusion_methods._openfocus_gpu_post import (
        DeviceEpiloguePlan, DeviceIngestPlan, device_workspace_sizes)

    n = _HEIGHT * _WIDTH * 3
    small = (_HEIGHT // 8) * (_WIDTH // 8) * 3 * 4
    chain = object()
    assert device_workspace_sizes(None, None, _HEIGHT, _WIDTH, 3, 2) == ()
    assert device_workspace_sizes(DeviceIngestPlan(chain=None), None,
                                  _HEIGHT, _WIDTH, 3, 2) == ()
    ingest = DeviceIngestPlan(chain=chain)
    assert device_workspace_sizes(ingest, None, _HEIGHT, _WIDTH, 3, 2) == (n * 4, n * 2)
    plain = DeviceEpiloguePlan(base_frame_index=None, out_dtype=np.dtype(np.float32), chain=chain)
    assert device_workspace_sizes(ingest, plain, _HEIGHT, _WIDTH, 3, 2) == (n * 4, n * 2, n * 4)
    based = DeviceEpiloguePlan(base_frame_index=0, out_dtype=np.dtype(np.uint8), chain=chain)
    assert device_workspace_sizes(ingest, based, _HEIGHT, _WIDTH, 3, 1) == \
        (n * 4, n, n, small, small, small)


@pytest.mark.parametrize("max_allocation,free_mib,error", [
    # The ~0.9 GiB sum exceeds the 250 MiB cap while every single buffer
    # (largest 192 MiB) fits it: admitted — the sum is not one allocation.
    (250 * 1024 ** 2, 7000, None),
    # A single buffer above the cap: refused.
    (150 * 1024 ** 2, 7000, r"exceeds the device budget"),
    # Low VRAM: the need exceeds the policy limit.
    (250 * 1024 ** 2, 800, r"exceeds the device budget"),
])
def test_gpu_a_workspace_sum_is_not_a_single_allocation(monkeypatch, max_allocation, free_mib, error):
    from fusion_methods import _openfocus_gpu_a
    from fusion_methods._openfocus_gpu_post import DeviceEpiloguePlan, DeviceIngestPlan

    _patch_workspace_env(monkeypatch, free_mib)
    gpu = _fake_gpu(_openfocus_gpu_a.GpuA, max_allocation)
    frames = [_stub_frame(4096, 4096)] * 8
    ingest = DeviceIngestPlan(chain=object())
    epilogue = DeviceEpiloguePlan(base_frame_index=7, out_dtype=np.dtype(np.uint8), chain=object())
    with pytest.raises(_AllocationReached if error is None else _openfocus_gpu_a.GpuError,
                       match=error):
        gpu._fuse_locked(frames, None, 8, None, None,
                         device_ingest=ingest, device_epilogue=epilogue)


@pytest.mark.parametrize("max_allocation,free_mib,error", [
    # Device buffers now enter the budget individually: the 1,221,083,136-byte
    # working plane fits the 1300 MiB cap while the ~3.25 GiB sum does not.
    (1300 * 1024 ** 2, 7000, None),
    (1100 * 1024 ** 2, 7000, r"needs a 1,221,083,136-byte buffer"),
    (1300 * 1024 ** 2, 2000, r"verified free VRAM"),
])
def test_gpu_c_workspace_sum_is_not_a_single_allocation(monkeypatch, max_allocation, free_mib, error):
    from fusion_methods import _openfocus_gpu_c
    from fusion_methods._openfocus_gpu_post import DeviceEpiloguePlan, DeviceIngestPlan

    _patch_workspace_env(monkeypatch, free_mib)
    gpu = _fake_gpu(_openfocus_gpu_c.GpuC, max_allocation)
    shape = (8736, 11648, 3)
    frames = [_stub_frame(*shape)] * 29
    ingest = DeviceIngestPlan(chain=object())
    epilogue = DeviceEpiloguePlan(base_frame_index=28, out_dtype=np.dtype(np.uint8), chain=object())
    with pytest.raises(_AllocationReached if error is None else _openfocus_gpu_c.GpuError,
                       match=error):
        gpu._fuse_locked(frames, shape, None, 4.0, None, None,
                         device_ingest=ingest, device_epilogue=epilogue)
