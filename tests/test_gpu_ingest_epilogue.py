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
from functools import partial

import cv2
import numpy as np
import pytest

from core.openfocus_alignment import apply_alignment
from fusion_methods import _openfocus_gpu_post
from tests._support import opencl_gpu_has_exact_fp64

_HEIGHT, _WIDTH, _FRAMES = 64, 80, 3


def _gpu_available() -> bool:
    from fusion_methods import _openfocus_gpu
    return bool(_openfocus_gpu.gpu_available())


pytestmark = pytest.mark.skipif(not _gpu_available(), reason="OpenCL GPU is unavailable")

# OpenCV before 5 rounds warp sample positions to 1/32 pixel, so its output sits
# about 45 dB from the exact positions the device kernels use.
_OPENCV_EXACT_WARP = pytest.mark.skipif(
    int(cv2.__version__.split(".")[0]) < 5,
    reason="OpenCV before 5 rounds warp positions to 1/32 pixel")

# Device Lanczos4 needs fp64 with round-to-nearest; other GPUs warp on the host.
_EXACT_LANCZOS = _gpu_available() and opencl_gpu_has_exact_fp64()


def _assert_device_lanczos(calls, frames, *, at_least=False, label=""):
    """Device Lanczos4 ingested every frame, or none on a GPU without exact fp64."""
    if not _EXACT_LANCZOS:
        assert calls['n'] == 0, f"{label}device lanczos ran {calls['n']} times without exact fp64"
        return
    ran = calls['n'] >= frames if at_least else calls['n'] == frames
    assert ran, f"{label}device lanczos ran {calls['n']} times for {frames} frames"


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
@_OPENCV_EXACT_WARP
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


@_OPENCV_EXACT_WARP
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


def _alignment_stack(count=3, height=256, width=256):
    """ProcessedFrames carrying a real rotation+scale alignment processor."""
    from core.openfocus_alignment import _pixel_digest, AlignmentTransform, SourceFingerprint
    from core.source_frames import process_frame, resolve_frame

    rng = np.random.default_rng(31)
    sources = [(rng.random((height, width, 3)) * 255).astype(np.uint8) for _ in range(count)]
    frames, matrices = [], []
    for source in sources:
        tx, ty, cx, cy, rot, mx, my = width / 2 + 0.75, height / 2 - 0.4, width / 2, height / 2, 3.5, 1.04, 0.98
        fingerprint = SourceFingerprint(source.shape, source.dtype.str, _pixel_digest(source, None))
        transform = AlignmentTransform(1, (tx, ty, cx, cy, rot, mx, my, 1.0),
                                       (tx, ty, cx, cy, rot, mx, my, 1.0), fingerprint, 0)
        frames.append(process_frame(source, partial(apply_alignment, transform=transform,
                                                     interpolation='lanczos')))
        matrices.append(np.asarray(transform.inverse_matrix, np.float64))
    return frames, matrices, sources, resolve_frame


def test_device_ingest_handoff_geometry_and_fallback():
    """L5a: alignment / perspective geometry extraction and safe fallback."""
    from types import SimpleNamespace

    from core._device_ingest_handoff import (
        build_device_ingest_plan, extract_frame_geometry, extract_frame_geometry_safe, raw_source_shape)
    from core.openfocus_alignment import _pixel_digest, AlignmentTransform, SourceFingerprint
    from core.registration import PerspectiveWarp
    from core.source_frames import process_frame

    rng = np.random.default_rng(7)
    source = (rng.random((256, 256, 3)) * 255).astype(np.uint8)
    fingerprint = SourceFingerprint(source.shape, source.dtype.str, _pixel_digest(source, None))

    def transform(f8):
        return AlignmentTransform(1, f8, f8, fingerprint, 0)

    full = (128.75, 127.6, 128, 128, 3.5, 1.04, 0.98, 1.0)
    # 'alignment': inverse_matrix is taken directly.
    aligned = process_frame(source, partial(apply_alignment, transform=transform(full),
                                            interpolation='lanczos'))
    raw, inverse, interpolation, _top, has_alignment, _no_crop = extract_frame_geometry(aligned)
    assert raw is source and interpolation == 'lanczos' and has_alignment and _no_crop == (0, 0)
    np.testing.assert_allclose(inverse, transform(full).inverse_matrix, atol=1e-12)

    # 'perspective': warp.matrix is src->dst and gets inverted.
    src_to_dst = np.array([[1.04, 0.05, 2.0], [-0.03, 0.98, -1.0], [0.0, 0.0, 1.0]], np.float64)
    persp = process_frame(source, PerspectiveWarp(source=source, matrix=tuple(src_to_dst.reshape(-1)),
                                                  matrix_dtype='float64', dsize=(256, 256)))
    _raw, p_inv, p_interp, _p_aligned, _p_rect = extract_frame_geometry_safe(persp)
    assert p_interp == 'lanczos' and _p_aligned and _p_rect is None
    np.testing.assert_allclose(p_inv, np.linalg.inv(src_to_dst), atol=1e-12)

    # float32 source -> passthrough off.
    f16 = process_frame(source.astype(np.float32), partial(apply_alignment, transform=transform(full),
                                                            interpolation='lanczos'))
    assert extract_frame_geometry_safe(f16) is None

    # An unknown (ROI/tile/color) processor -> passthrough off.
    roi = process_frame(source, lambda image: image)
    assert extract_frame_geometry_safe(roi) is None

    # raw_source_shape reports the un-cropped raw size behind the frame.
    assert raw_source_shape(aligned) == (256, 256)

    # L5b: a leading _crop_pixels insets the output; the (left, top) offset is
    # composed into the inverse and the plan records the crop rectangle.
    from core.source_frames import crop_frame
    cropped = crop_frame(aligned, 2, 3, 200, 180, channels=3, store_source=False)
    _raw_c, c_inv, _c_interp, _c_top, _c_aligned, c_off = extract_frame_geometry(cropped)
    t_offset = np.array([[1, 0, 2], [0, 1, 3], [0, 0, 1]], np.float64)
    np.testing.assert_allclose(c_inv, transform(full).inverse_matrix @ t_offset, atol=1e-9)
    assert c_off == (2, 3)  # the (left, top) inset the safe guard turns into a crop_rect
    _raw_s, _s_inv, _s_interp, _s_aligned, s_rect = extract_frame_geometry_safe(cropped)
    assert s_rect == (0, 0, 200, 180)
    assert raw_source_shape(cropped) == (256, 256)  # the un-cropped raw, not the 200x180 crop

    # An aligned stack (no exposure) enables passthrough on a lanczos-capable device
    # and keeps the host warp on any other.
    import pyopencl as _cl
    from fusion_methods._openfocus_gpu_lanczos import supports_exact_lanczos
    _device = _cl.get_platforms()[0].get_devices(_cl.device_type.GPU)[0]
    plan = build_device_ingest_plan(SimpleNamespace(device=_device), [aligned, aligned])
    assert plan.passthrough is supports_exact_lanczos(_device), plan
    assert not plan.passthrough or (plan.crop_rect is None and plan.matrices)

    # A bare source (no alignment processor) is still full-frame but not aligned,
    # so the stack keeps passthrough off.
    assert not build_device_ingest_plan(SimpleNamespace(device=_device),
                                        [source, source]).passthrough


def _roomy_probe(monkeypatch):
    """Lift the desktop reserve floor so the tiny 128x128 stack is admitted even
    on a host that is otherwise low on free RAM."""
    from dataclasses import replace

    from core import resource_policy

    real_probe = resource_policy.probe_memory
    monkeypatch.setattr(resource_policy, 'probe_memory',
                        lambda: replace(real_probe(), available_ram=6 * 1024 ** 3))


def _auto_crop_stack(count=3, src_h=280, src_w=260, crop_h=256, crop_w=256):
    """ProcessedFrames: rotation+scale alignment then a real ``_crop_pixels``
    auto_crop inset, reproducing the deferred-warp alignment path."""
    from core.openfocus_alignment import _pixel_digest, AlignmentTransform, SourceFingerprint
    from core.source_frames import crop_frame, process_frame, resolve_frame

    rng = np.random.default_rng(41)
    sources = [(rng.random((src_h, src_w, 3)) * 255).astype(np.uint8) for _ in range(count)]
    frames, matrices = [], []
    for source in sources:
        tx, ty, cx, cy, rot, mx, my = src_w / 2 + 0.75, src_h / 2 - 0.4, src_w / 2, src_h / 2, 3.5, 1.04, 0.98
        fingerprint = SourceFingerprint(source.shape, source.dtype.str, _pixel_digest(source, None))
        transform = AlignmentTransform(1, (tx, ty, cx, cy, rot, mx, my, 1.0),
                                       (tx, ty, cx, cy, rot, mx, my, 1.0), fingerprint, 0)
        aligned = process_frame(source, partial(apply_alignment, transform=transform,
                                                interpolation='lanczos'))
        cropped = crop_frame(aligned, 2, 2, crop_w, crop_h, channels=3, store_source=False)
        frames.append(cropped)
        matrices.append(np.asarray(transform.inverse_matrix, np.float64))
    return frames, matrices, sources, resolve_frame


def _count_lanczos_ingest(monkeypatch):
    """Wrap ``run_lanczos_ingest`` at its module so the resident chain's lazy
    import picks up the counter; the baked fallback path never calls it."""
    from fusion_methods import _openfocus_gpu_lanczos

    real = _openfocus_gpu_lanczos.run_lanczos_ingest
    calls = {'n': 0}

    real_merge = _openfocus_gpu_lanczos.try_lanczos_merge

    def counted(*args, **kwargs):
        calls['n'] += 1
        return real(*args, **kwargs)

    def counted_merge(*args, **kwargs):
        event = real_merge(*args, **kwargs)
        if event is not None:
            calls['n'] += 1
        return event

    monkeypatch.setattr(_openfocus_gpu_lanczos, 'run_lanczos_ingest', counted)
    monkeypatch.setattr(_openfocus_gpu_lanczos, 'try_lanczos_merge', counted_merge)
    return calls


@pytest.mark.parametrize("algorithm", ["guided_filter", "gfgfgf", "dct", "dtcwt"])
def test_gpu_lanczos_zero_copy_passthrough_classical(algorithm, monkeypatch):
    """Classical GPU methods run zero-copy Lanczos4 device ingest and match baked output."""
    from core.multi_focus_fusion import MultiFocusFusion
    from core.precision import FAST, precision_scope
    from core.resource_policy import ResourceLimitError

    _roomy_probe(monkeypatch)
    lanczos = _count_lanczos_ingest(monkeypatch)
    frames, _matrices, _sources, resolve_frame = _alignment_stack()
    options = dict(algorithm=algorithm, base_frame="none", sort_mode="off", tile_enabled=False,
                   exposure_match=False, use_gpu=True)
    gpu = MultiFocusFusion(**options)
    baked = MultiFocusFusion(algorithm=algorithm, base_frame="none", sort_mode="off",
                             tile_enabled=False, exposure_match=False, use_gpu=False)
    try:
        with precision_scope(FAST):
            actual = gpu.fuse(frames, thread_count=1)
            expected = baked.fuse([resolve_frame(f) for f in frames], thread_count=1)
    except (ResourceLimitError, MemoryError) as exc:
        pytest.skip(f"not enough memory for the zero-copy render: {exc}")
    _assert_device_lanczos(lanczos, len(frames), at_least=True, label=f"{algorithm}: ")
    delta = int(np.max(np.abs(actual.astype(np.int16) - expected.astype(np.int16))))
    assert delta <= 4, f"{algorithm} passthrough differs by {delta}"


@pytest.mark.parametrize("algorithm", ["openfocus_a", "openfocus_c"])
def test_gpu_lanczos_zero_copy_passthrough_a_and_c(algorithm, monkeypatch):
    """L5a: the raw aligned frame is uploaded once and warped on the device;
    the output matches the classic baked path within 1 code."""
    from core.multi_focus_fusion import MultiFocusFusion
    from core.precision import FAST, precision_scope
    from core.resource_policy import ResourceLimitError

    _roomy_probe(monkeypatch)
    lanczos = _count_lanczos_ingest(monkeypatch)
    frames, _matrices, sources, resolve_frame = _alignment_stack()
    options = dict(algorithm=algorithm, base_frame="none", sort_mode="off", tile_enabled=False,
                   exposure_match=False, use_gpu=True)
    gpu = MultiFocusFusion(**options)
    baked = MultiFocusFusion(algorithm=algorithm, base_frame="none", sort_mode="off",
                             tile_enabled=False, exposure_match=False, use_gpu=False)
    try:
        with precision_scope(FAST):
            actual = gpu.fuse(frames, thread_count=1)
            expected = baked.fuse([resolve_frame(f) for f in frames], thread_count=1)
    except (ResourceLimitError, MemoryError) as exc:
        pytest.skip(f"not enough memory for the zero-copy render: {exc}")
    counts = gpu.device_transfer_counts
    assert counts is not None and counts["gpu_upload_count_per_frame"] == 1.0, counts
    assert counts["gpu_readback_count"] == 1, counts
    _assert_device_lanczos(lanczos, len(frames))
    delta = np.max(np.abs(actual.astype(np.int16) - expected.astype(np.int16)))
    print(f"\nL5a {algorithm}: upload/frame={counts['gpu_upload_count_per_frame']} "
          f"readback={counts['gpu_readback_count']} lanczos_calls={lanczos['n']} max|diff|={delta}")
    assert delta <= 1, f"{algorithm} passthrough differs by {delta}"


@pytest.mark.parametrize("algorithm", ["openfocus_b"])
def test_gpu_lanczos_zero_copy_passthrough_b(algorithm, monkeypatch):
    """L5a: OpenFocus B uploads each raw frame once with one whole-stack readback."""
    from core.multi_focus_fusion import MultiFocusFusion
    from core.precision import FAST, precision_scope
    from core.resource_policy import ResourceLimitError

    _roomy_probe(monkeypatch)
    lanczos = _count_lanczos_ingest(monkeypatch)
    frames, _matrices, _sources, _resolve = _alignment_stack()
    options = dict(algorithm=algorithm, base_frame="none", sort_mode="off", tile_enabled=False,
                   exposure_match=False, use_gpu=True)
    gpu = MultiFocusFusion(**options)
    try:
        with precision_scope(FAST):
            actual = gpu.fuse(frames, thread_count=1)
    except (ResourceLimitError, MemoryError) as exc:
        pytest.skip(f"not enough memory for the zero-copy render: {exc}")
    counts = gpu.device_transfer_counts
    assert counts is not None and counts["gpu_upload_count_per_frame"] == 1.0, counts
    assert counts["gpu_readback_count"] == 1, counts
    _assert_device_lanczos(lanczos, len(frames))
    print(f"\nL5a {algorithm}: upload/frame={counts['gpu_upload_count_per_frame']} "
          f"readback={counts['gpu_readback_count']} lanczos_calls={lanczos['n']} shape={actual.shape}")


@pytest.mark.parametrize("algorithm", ["openfocus_a", "openfocus_c"])
def test_gpu_lanczos_zero_copy_auto_crop_a_and_c(algorithm, monkeypatch):
    """L5b: an aligned+auto-cropped stack takes the device passthrough; the raw
    frame uploads once, is warped on the device into the crop, and the output
    matches the classic baked path within 1 code."""
    from core.multi_focus_fusion import MultiFocusFusion
    from core.precision import FAST, precision_scope
    from core.resource_policy import ResourceLimitError

    _roomy_probe(monkeypatch)
    lanczos = _count_lanczos_ingest(monkeypatch)
    frames, _matrices, _sources, resolve_frame = _auto_crop_stack()
    options = dict(algorithm=algorithm, base_frame="none", sort_mode="off", tile_enabled=False,
                   exposure_match=False, use_gpu=True)
    gpu = MultiFocusFusion(**options)
    baked = MultiFocusFusion(algorithm=algorithm, base_frame="none", sort_mode="off",
                             tile_enabled=False, exposure_match=False, use_gpu=False)
    try:
        with precision_scope(FAST):
            actual = gpu.fuse(frames, thread_count=1)
            expected = baked.fuse([resolve_frame(f) for f in frames], thread_count=1)
    except (ResourceLimitError, MemoryError) as exc:
        pytest.skip(f"not enough memory for the auto-crop zero-copy render: {exc}")
    counts = gpu.device_transfer_counts
    assert counts is not None and counts["gpu_upload_count_per_frame"] == 1.0, counts
    assert counts["gpu_readback_count"] == 1, counts
    assert actual.shape[:2] == (256, 256), actual.shape
    _assert_device_lanczos(lanczos, len(frames))
    delta = np.max(np.abs(actual.astype(np.int16) - expected.astype(np.int16)))
    print(f"\nL5b {algorithm}: upload/frame={counts['gpu_upload_count_per_frame']} "
          f"readback={counts['gpu_readback_count']} shape={actual.shape} "
          f"lanczos_calls={lanczos['n']} max|diff|={delta}")
    assert delta <= 1, f"{algorithm} auto-crop passthrough differs by {delta}"


@pytest.mark.parametrize("algorithm", ["openfocus_b"])
def test_gpu_lanczos_zero_copy_auto_crop_b(algorithm, monkeypatch):
    """L5b: OpenFocus B uploads each raw frame once and reads the cropped
    output back once, matching the baked path within 1 code."""
    from core.multi_focus_fusion import MultiFocusFusion
    from core.precision import FAST, precision_scope
    from core.resource_policy import ResourceLimitError

    _roomy_probe(monkeypatch)
    lanczos = _count_lanczos_ingest(monkeypatch)
    frames, _matrices, _sources, resolve_frame = _auto_crop_stack()
    options = dict(algorithm=algorithm, base_frame="none", sort_mode="off", tile_enabled=False,
                   exposure_match=False, use_gpu=True)
    gpu = MultiFocusFusion(**options)
    baked = MultiFocusFusion(algorithm=algorithm, base_frame="none", sort_mode="off",
                             tile_enabled=False, exposure_match=False, use_gpu=False)
    try:
        with precision_scope(FAST):
            actual = gpu.fuse(frames, thread_count=1)
            expected = baked.fuse([resolve_frame(f) for f in frames], thread_count=1)
    except (ResourceLimitError, MemoryError) as exc:
        pytest.skip(f"not enough memory for the auto-crop zero-copy render: {exc}")
    counts = gpu.device_transfer_counts
    assert counts is not None and counts["gpu_upload_count_per_frame"] == 1.0, counts
    assert counts["gpu_readback_count"] == 1, counts
    assert actual.shape[:2] == (256, 256), actual.shape
    _assert_device_lanczos(lanczos, len(frames))
    delta = np.max(np.abs(actual.astype(np.int16) - expected.astype(np.int16)))
    print(f"\nL5b {algorithm}: upload/frame={counts['gpu_upload_count_per_frame']} "
          f"readback={counts['gpu_readback_count']} shape={actual.shape} "
          f"lanczos_calls={lanczos['n']} max|diff|={delta}")
    assert delta <= 1, f"{algorithm} auto-crop passthrough differs by {delta}"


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
