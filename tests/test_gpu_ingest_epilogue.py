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


def test_unsupported_paths_keep_the_cpu_path():
    from core.multi_focus_fusion import MultiFocusFusion
    rng = np.random.default_rng(11)
    frame = (rng.random((_HEIGHT, _WIDTH, 3)) * 255).astype(np.uint8)
    fusion = MultiFocusFusion(algorithm='openfocus_a', sort_mode='off', tile_enabled=False,
                              base_frame='first', use_gpu=False)
    assert fusion._gpu_base_correction(frame.astype(np.float32), frame.astype(np.float32),
                                       out_dtype=np.float32,
                                       should_cancel=None) is None


def _single_pass(algorithm):
    """Parameters without the step for which OpenFocus B merges the photos a second time."""
    return {"edge_detail": False} if algorithm == "openfocus_b" else None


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
                              sort_mode="off", tile_enabled=False, use_gpu=True,
                              fusion_parameters=_single_pass(algorithm))
    try:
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
    from core.resource_policy import ResourceLimitError

    rng = np.random.default_rng(31)
    height, width = 256, 320
    frames = [np.roll((rng.random((height, width, 3)) * 255).astype(np.uint8), i * 3, axis=1)
              for i in range(3)]
    options = dict(algorithm=algorithm, base_frame="none", sort_mode="off", tile_enabled=False,
                   fusion_parameters=_single_pass(algorithm))
    cpu = MultiFocusFusion(use_gpu=False, **options)
    gpu = MultiFocusFusion(use_gpu=True, **options)
    try:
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
    from core.resource_policy import ResourceLimitError

    _roomy_probe(monkeypatch)
    lanczos = _count_lanczos_ingest(monkeypatch)
    frames, _matrices, _sources, _resolve = _alignment_stack()
    options = dict(algorithm=algorithm, base_frame="none", sort_mode="off", tile_enabled=False,
                   exposure_match=False, use_gpu=True, fusion_parameters=_single_pass(algorithm))
    gpu = MultiFocusFusion(**options)
    try:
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
    from core.resource_policy import ResourceLimitError

    _roomy_probe(monkeypatch)
    lanczos = _count_lanczos_ingest(monkeypatch)
    frames, _matrices, _sources, resolve_frame = _auto_crop_stack()
    options = dict(algorithm=algorithm, base_frame="none", sort_mode="off", tile_enabled=False,
                   exposure_match=False, use_gpu=True, fusion_parameters=_single_pass(algorithm))
    gpu = MultiFocusFusion(**options)
    baked = MultiFocusFusion(algorithm=algorithm, base_frame="none", sort_mode="off",
                             tile_enabled=False, exposure_match=False, use_gpu=False,
                             fusion_parameters=_single_pass(algorithm))
    try:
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


def _photos_to_match(tmp_path, dtype=np.uint16, count=3, repaired=False):
    """Aligned photos of different brightness on disk, whose exposure gains are measured while they are read."""
    from core.openfocus_alignment import AlignmentTransform, SourceFingerprint, _pixel_digest
    from core.source_frames import match_exposure_frames, process_frame, resolve_frame, scan_source
    from utils import fixed_marks

    rng, frames = np.random.default_rng(17), []
    scene = cv2.GaussianBlur(rng.random((280, 300, 3)).astype(np.float32), (0, 0), 1.5)
    scene = (scene - scene.min()) / (scene.max() - scene.min())
    for index in range(count):
        path = str(tmp_path / f'{index}.png')
        assert cv2.imwrite(path, (scene * (.9 - .12 * index) * np.iinfo(dtype).max).astype(dtype))
        source = scan_source(path)[0]
        photo = source
        if repaired:
            marks, bad = np.array([300 * 140 + 150]), np.zeros((280, 300), np.uint8)
            bad.ravel()[marks] = 1
            photo = process_frame(source, partial(fixed_marks._repair_and_fill, repair=None, marks=marks, bad=bad, should_cancel=None),
                                  store_source=False)
        f8 = (150 + 1.5 * index, 140 - .8 * index, 150, 140, .4 * index, 1.01, 1.01, 1.)
        fingerprint = SourceFingerprint(source.shape, source.dtype.str, _pixel_digest(np.array(resolve_frame(photo)), None))
        transform = AlignmentTransform(1, f8, f8, fingerprint, 0)
        frames.append(process_frame(photo, partial(apply_alignment, transform=transform, interpolation='lanczos'), store_source=False))
    return match_exposure_frames(frames, target=110., store_source=False)


def _device_chain():
    from types import SimpleNamespace

    import pyopencl
    return SimpleNamespace(device=pyopencl.get_platforms()[0].get_devices(pyopencl.device_type.GPU)[0])


@pytest.mark.parametrize('dtype', [np.uint8, np.uint16])
@pytest.mark.parametrize('repaired', [False, True])
def test_a_gain_that_is_still_open_is_measured_on_the_raw_pixels(dtype, repaired, tmp_path):
    from core._device_ingest_handoff import build_device_ingest_plan, raw_source_pixels, raw_source_pixels_band
    from core.source_frames import resolve_frame

    frames = _photos_to_match(tmp_path, dtype, repaired=repaired)
    assert not build_device_ingest_plan(_device_chain(), frames).passthrough            # unless the caller reads before it asks
    assert [frame.processor.gain for frame in frames[1:]] == [None, None]
    plan = build_device_ingest_plan(_device_chain(), frames, measure_gains=True)
    assert plan.passthrough is _EXACT_LANCZOS
    if not plan.passthrough:
        return
    with pytest.raises(RuntimeError):
        plan.gain(1)
    raw_source_pixels(frames[1])
    raw_source_pixels_band(frames[2], 40, 120)
    usual = _photos_to_match(tmp_path, dtype, repaired=repaired)
    for index in (1, 2):
        resolve_frame(usual[index])
        assert plan.gain(index) == pytest.approx(usual[index].processor.gain, rel=1e-3)
    assert plan.gain(1) < .98 * plan.gain(2)


def test_a_gain_stays_open_only_where_the_raw_pixels_settle_it(tmp_path):
    from core._device_ingest_handoff import _open_gain
    from core.source_frames import crop_frame, exposure_frames, process_frame, resolve_frame

    frames = _photos_to_match(tmp_path)
    assert _open_gain(frames[1]) is frames[1].processor and _open_gain(frames[0]) is None     # the reference has gain 1
    plain = frames[1].source
    others = [plain, crop_frame(frames[1], 0, 0, 200, 200, channels=3, store_source=False), process_frame(frames[1], np.copy),
              exposure_frames([frames[1]], [1.1])[0], process_frame(resolve_frame(plain), frames[1].processor)]
    assert [_open_gain(frame) for frame in others] == [None] * len(others)


@pytest.mark.parametrize('algorithm', ['openfocus_a', 'openfocus_b', 'openfocus_c', 'guided_filter', 'dct', 'dtcwt', 'gfgfgf'])
@pytest.mark.parametrize('repaired', [False, True])
def test_photos_with_open_gains_are_aligned_on_the_gpu(algorithm, repaired, tmp_path, monkeypatch):
    from core.multi_focus_fusion import MultiFocusFusion
    from core.resource_policy import ResourceLimitError
    from core.source_frames import resolve_frame

    _roomy_probe(monkeypatch)
    lanczos = _count_lanczos_ingest(monkeypatch)
    options = dict(algorithm=algorithm, base_frame='none', sort_mode='off', tile_enabled=False, exposure_match=False)
    try:
        actual = MultiFocusFusion(**options, use_gpu=True).fuse(_photos_to_match(tmp_path, repaired=repaired), thread_count=1)
        expected = MultiFocusFusion(**options, use_gpu=False).fuse(
            [np.array(resolve_frame(frame)) for frame in _photos_to_match(tmp_path, repaired=repaired)], thread_count=1)
    except (ResourceLimitError, MemoryError) as exc:
        pytest.skip(f'not enough memory for the zero-copy render: {exc}')
    _assert_device_lanczos(lanczos, 3, at_least=True, label=f'{algorithm}: ')
    difference = np.abs(actual.astype(np.float32) - expected)
    assert difference.mean() < 257 * .1 and np.percentile(difference, 99.9) < 257 * 4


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

def test_is_identity_ingest_edge_cases():
    from fusion_methods._openfocus_gpu_post import is_identity_ingest

    eye3 = np.eye(3, dtype=np.float32)
    eye2x3 = np.array([[1.0, 0.0, 0.0], [0.0, 1.0, 0.0]], np.float32)
    assert is_identity_ingest((16, 20, 3), (16, 20), None, None)
    assert is_identity_ingest((16, 20), (16, 20, 4), eye3, 1.0)
    assert is_identity_ingest((16, 20, 3), (16, 20, 3), eye2x3, (1.0, 1.0, 1.0))
    assert is_identity_ingest((16, 20, 3), (16, 20), 2.0 * eye3, (1.0 + 5e-8) * np.ones(3))
    assert is_identity_ingest((16, 20, 3), (16, 20), eye3, ())

    assert not is_identity_ingest((16, 20, 3), (16, 21), None, None)
    assert not is_identity_ingest((16, 20, 3), (15, 20), eye3, 1.0)
    assert not is_identity_ingest((16, 20, 3), (16, 20), eye3, 1.0 + 2e-7)
    assert not is_identity_ingest((16, 20, 3), (16, 20), eye3, (1.0, 1.0, 0.999))
    assert not is_identity_ingest((16, 20, 3), (16, 20), eye3, np.nan)
    assert not is_identity_ingest((16, 20, 3), (16, 20), eye3, (1.0, 1.0, 1.0, 1.0, 1.0))
    tiny = eye3.copy()
    tiny[0, 2] = 5e-8
    assert is_identity_ingest((16, 20, 3), (16, 20), tiny, None)
    tiny[0, 2] = 2e-7
    assert not is_identity_ingest((16, 20, 3), (16, 20), tiny, None)
    perspective = eye3.copy()
    perspective[2, 0] = 1e-4
    assert not is_identity_ingest((16, 20, 3), (16, 20), perspective, None)
    assert not is_identity_ingest((16, 20, 3), (16, 20), np.eye(4), None)
    assert not is_identity_ingest((16, 20, 3), (16, 20), np.array([1.0, 0.0, 1.0]), None)


def _run_ac_gpu(algorithm, frames, *, force_full_ingest=False, matrices=None,
                gains=None, base_index=None, out_dtype=None, monkeypatch=None):
    chain = _openfocus_gpu_post.GpuPostChain()
    counts = {'ingest': 0, 'upload': 0}
    original_ingest = chain.ingest_and_capture_base
    original_upload = chain.note_frame_upload

    def ingest_and_capture_base(*args, **kwargs):
        counts['ingest'] += 1
        return original_ingest(*args, **kwargs)

    def note_frame_upload(*args, **kwargs):
        counts['upload'] += 1
        return original_upload(*args, **kwargs)

    chain.ingest_and_capture_base = ingest_and_capture_base
    chain.note_frame_upload = note_frame_upload
    plan = _openfocus_gpu_post.DeviceIngestPlan(
        chain=chain,
        matrices=list(matrices or ()),
        exposure_gains=list(gains or ()),
    )
    epilogue = None
    if base_index is not None:
        epilogue = _openfocus_gpu_post.DeviceEpiloguePlan(
            base_frame_index=base_index, chain=chain,
            out_dtype=np.dtype(out_dtype or (np.uint8 if frames[0].dtype == np.uint8 else np.float32)))
    context = monkeypatch.context() if (force_full_ingest and monkeypatch is not None) else None
    if context is not None:
        context.__enter__()
        monkeypatch.setattr(_openfocus_gpu_post, 'is_identity_ingest', lambda *_: False)
    try:
        if algorithm == 'openfocus_a':
            from fusion_methods._openfocus_gpu_a import GpuA
            output = GpuA().fuse(frames, None, 8, device_ingest=plan, device_epilogue=epilogue)
        else:
            from fusion_methods._openfocus_gpu_c import GpuC
            output = GpuC().fuse(frames, frames[0].shape, None, 4.0,
                                 device_ingest=plan, device_epilogue=epilogue)
    finally:
        if context is not None:
            context.__exit__(None, None, None)
    return output, counts, chain


@pytest.mark.parametrize("algorithm", ["openfocus_a", "openfocus_c"])
@pytest.mark.parametrize("dtype", [np.uint8, np.uint16], ids=["8bit", "16bit"])
@pytest.mark.parametrize("base_index", [None, 0], ids=["no_base", "base_first"])
def test_identity_ingest_fastpath_skips_and_matches_full_ingest(
        algorithm, dtype, base_index, monkeypatch):
    frames = _stack(dtype)
    actual, counts, chain = _run_ac_gpu(
        algorithm, frames, base_index=base_index, monkeypatch=monkeypatch)
    expected, full_counts, full_chain = _run_ac_gpu(
        algorithm, frames, force_full_ingest=True, base_index=base_index, monkeypatch=monkeypatch)
    expected_ingests = 1 if base_index is not None else 0
    assert counts == {'ingest': expected_ingests, 'upload': len(frames)}, counts
    assert full_counts['ingest'] == len(frames), full_counts
    assert full_counts['upload'] == len(frames), full_counts
    assert chain.frame_uploads == len(frames)
    assert chain.frames_seen == len(frames)
    assert full_chain.frame_uploads == len(frames)
    assert full_chain.frames_seen == len(frames)
    delta = np.max(np.abs(actual.astype(np.float64) - expected.astype(np.float64)))
    assert delta == 0.0, f"identity fastpath differs by {delta}"


@pytest.mark.parametrize("algorithm", ["openfocus_a", "openfocus_c"])
@pytest.mark.parametrize("variant", ["warped", "gained", "base_capture"])
def test_non_identity_or_base_frames_keep_full_ingest(algorithm, variant):
    frames = _stack(np.uint8)
    kwargs = {}
    if variant == 'warped':
        matrix = np.array([[1.0, 0.0, 1.5], [0.0, 1.0, -0.5], [0.0, 0.0, 1.0]], np.float32)
        kwargs['matrices'] = [matrix] * len(frames)
        expected_ingests = len(frames)
    elif variant == 'gained':
        kwargs['gains'] = [1.05] * len(frames)
        expected_ingests = len(frames)
    else:
        kwargs['base_index'] = 0
        expected_ingests = 1
    _output, counts, chain = _run_ac_gpu(algorithm, frames, **kwargs)
    assert counts == {'ingest': expected_ingests, 'upload': len(frames)}, counts
    assert chain.frames_seen == len(frames)


@pytest.mark.parametrize('columns', [1180, 1181, 1183])
def test_the_last_rows_and_columns_count_for_an_open_gain(columns, monkeypatch):
    from types import SimpleNamespace

    from core import _device_ingest_handoff as handoff
    from utils.image_utils import _exposure_gain_for_means, _exposure_mean

    pixels = np.full((902, columns, 3), 1000, np.uint16)
    pixels[:, -3:] = pixels[-2:] = 60000
    step = SimpleNamespace(target=110., gain=None)
    monkeypatch.setattr(handoff, '_open_gain', lambda frame: step)
    handoff._settle_gain(SimpleNamespace(shape=pixels.shape), (None, np.eye(3), 'lanczos'), pixels, None)
    assert step.gain == pytest.approx(_exposure_gain_for_means(_exposure_mean(pixels, normalize_uint16=True), 110.), rel=2e-3)


@pytest.mark.parametrize('dark', [1, 101])
def test_an_open_gain_of_a_dark_8_bit_photo_is_not_rounded(dark, monkeypatch):
    from types import SimpleNamespace

    from core import _device_ingest_handoff as handoff

    pixels = np.full((600, 700, 3), dark, np.uint8)
    pixels[:, ::2] = dark + 1
    step = SimpleNamespace(target=110., gain=None)
    monkeypatch.setattr(handoff, '_open_gain', lambda frame: step)
    handoff._settle_gain(SimpleNamespace(shape=pixels.shape), (None, np.eye(3), 'lanczos'), pixels, None)
    assert step.gain == pytest.approx(110 / (dark + .5), rel=2e-3)


@pytest.mark.parametrize('surround', (0, 255))
def test_what_lies_beside_a_crop_does_not_change_its_exposure(monkeypatch, surround):
    from types import SimpleNamespace
    from core import _device_ingest_handoff as handoff
    from utils.image_utils import _exposure_mean
    photo = np.full((264, 264, 3), surround, np.uint8)
    photo[2:258, 2:258] = 100
    step = SimpleNamespace(target=_exposure_mean(photo[2:258, 2:258], None, normalize_uint16=True, match_rgb=False), gain=None)
    monkeypatch.setattr(handoff, '_open_gain', lambda _frame: step)
    offset = np.array([[1, 0, 2], [0, 1, 2], [0, 0, 1]], np.float64)
    handoff._settle_gain(SimpleNamespace(shape=(256, 256, 3)), (None, offset, 'lanczos'), photo, None)
    assert step.gain == pytest.approx(1, abs=1e-4)


@pytest.mark.parametrize('offset', (4, 4.125, 4.5))
@pytest.mark.parametrize('column', (3, 128, 260))
@pytest.mark.parametrize('interpolation', ('lanczos', 'cubic', 'linear'))
def test_a_bright_line_counts_as_much_as_in_the_aligned_crop(monkeypatch, offset, column, interpolation):
    from types import SimpleNamespace
    from core import _device_ingest_handoff as handoff
    from core.registration import interpolation_flag
    from utils.image_utils import _exposure_mean
    photo = np.full((264, 264, 3), 257, np.uint16)
    photo[:, column] = 65535
    photo[:, 20::4] = 65535
    matrix = np.array([[1, 0, offset], [0, 1, 4], [0, 0, 1]], np.float64)
    aligned = cv2.warpPerspective(photo, matrix, (256, 256), flags=interpolation_flag(interpolation) | cv2.WARP_INVERSE_MAP)
    step = SimpleNamespace(target=_exposure_mean(aligned, None, normalize_uint16=True, match_rgb=False), gain=None)
    monkeypatch.setattr(handoff, '_open_gain', lambda _frame: step)
    handoff._settle_gain(SimpleNamespace(shape=(256, 256, 3)), (None, matrix, interpolation), photo, None)
    assert step.gain == pytest.approx(1, abs=1e-3)


@pytest.mark.parametrize('shape', ((128, 32768), (32768, 128), (100, 70000)))
def test_a_photo_longer_than_opencv_warps_still_gets_its_gain(monkeypatch, shape):
    from types import SimpleNamespace
    from core import _device_ingest_handoff as handoff
    photo = np.full((*shape, 3), 1000, np.uint16)
    step = SimpleNamespace(target=110., gain=None)
    monkeypatch.setattr(handoff, '_open_gain', lambda _frame: step)
    handoff._settle_gain(SimpleNamespace(shape=photo.shape), (None, np.eye(3), 'lanczos'), photo, None)
    assert step.gain == pytest.approx(110 * 257 / 1000, rel=2e-3)
