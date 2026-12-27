"""Parity and zero-Numba-JIT tests for OpenFocus A/B/C and pipeline C++17 kernels."""
import json
import math
from pathlib import Path
import subprocess
import sys
import textwrap

import numpy as np
import pytest

from core import _native

_REPO_ROOT = Path(__file__).resolve().parents[1]


def _require_native():
    mod = _native.load_native()
    if mod is None:
        pytest.skip('Native module not built')
    return mod


def _run_py_subprocess(code, *, extra_flags=(), timeout=60):
    return subprocess.run(
        [sys.executable, *extra_flags, '-c', textwrap.dedent(code)],
        cwd=_REPO_ROOT, capture_output=True, text=True, encoding='utf-8', timeout=timeout,
    )


def _synthetic_stack(shape, dtype, *, count=4, bgr_rev=False, seed=42):
    rng = np.random.default_rng(seed)
    h, w = shape[:2]
    yy, xx = np.mgrid[0:h, 0:w].astype(np.float32)
    frames = []
    for idx in range(count):
        base = 0.30 + 0.25 * np.sin(yy * 0.06 + idx * 0.3) * np.cos(xx * 0.05)
        cx = (idx + 0.5) * (w / count)
        env = np.exp(-((xx - cx) ** 2) / (2.0 * (max(w, 8) / (2.5 * count)) ** 2))
        detail = 0.35 * np.sin(xx * (1.1 + 0.12 * idx)) * np.cos(yy * 0.9) * env
        noise = rng.normal(0.0, 0.015, size=(h, w)).astype(np.float32)
        plane = np.clip(base + detail + noise, 0.0, 1.0)
        if len(shape) == 3:
            c = shape[2]
            arr = np.empty((h, w, c), dtype=np.float32)
            arr[:, :, 0] = plane
            if c > 1:
                arr[:, :, 1] = np.clip(plane * 0.85 + 0.08 * np.sin(yy * 0.2), 0.0, 1.0)
            if c > 2:
                arr[:, :, 2] = np.clip(plane * 0.70 + 0.12 * np.cos(xx * 0.15), 0.0, 1.0)
            if c > 3:
                arr[:, :, 3] = 0.5 + 0.5 * np.sin(xx * 0.3 + yy * 0.1 + idx)
        else:
            arr = plane
        top = 255.0 if dtype == np.uint8 else 65535.0
        q = np.rint(arr * top).clip(0, int(top)).astype(dtype)
        if bgr_rev and q.ndim == 3 and q.shape[2] >= 3:
            q = q[:, :, ::-1].copy()[:, :, ::-1]
        frames.append(q)
    return frames


@pytest.mark.parametrize('shape,bgr_rev', [
    ((64, 64, 3), False),
    ((97, 83, 3), True),
    ((73, 101), False),
])
@pytest.mark.parametrize('dtype', [np.uint8, np.uint16])
@pytest.mark.parametrize('radius', [7, 8, 9])
def test_cpp_openfocus_a_matches_numba(monkeypatch, shape, bgr_rev, dtype, radius):
    from fusion_methods import openfocus_a

    _require_native()
    frames = _synthetic_stack(shape, dtype, count=4, bgr_rev=bgr_rev, seed=101)
    options = dict(kernel_size=2 * radius + 1, thread_count=2, use_gpu=False)
    out_cpp = openfocus_a.openfocus_a_impl(frames, **options)
    monkeypatch.setattr(_native, 'load_native', lambda: None)
    out_nb = openfocus_a.openfocus_a_impl(frames, **options)
    assert out_cpp.dtype == out_nb.dtype and out_cpp.shape == out_nb.shape
    assert int(np.abs(out_cpp.astype(np.int64) - out_nb.astype(np.int64)).max()) <= 1


def test_parallel_openfocus_a_preserves_pixels_and_exits_cleanly():
    _require_native()
    result = _run_py_subprocess('''
        import numpy as np
        from core._native import load_native
        from core.multi_focus_fusion import MultiFocusFusion

        rng = np.random.default_rng(511)
        frames = [rng.integers(0, 65536, (520, 1024, 3), dtype=np.uint16) for _ in range(6)]

        def render(stack, thread_count):
            fusion = MultiFocusFusion(algorithm='openfocus_a', use_gpu=False,
                                      exposure_match=False, base_frame='none', sort_mode='off')
            return fusion.fuse(stack, thread_count=thread_count)

        expected = render(frames, 1)
        render([frame[:160, :192].copy() for frame in frames], 2)
        for _ in range(3):
            np.testing.assert_array_equal(render(frames, 2), expected)
        load_native()._shutdown_thread_pool()
    ''', extra_flags=('-B', '-X', 'faulthandler'), timeout=30)
    assert result.returncode == 0, result.stderr
    assert 'Windows fatal exception' not in result.stderr, result.stderr


@pytest.mark.parametrize('shape,bgr_rev', [
    ((64, 64, 3), False),
    ((97, 83, 3), True),
    ((73, 101), False),
])
@pytest.mark.parametrize('dtype', [np.uint8, np.uint16])
@pytest.mark.parametrize('smoothing,feather', [(0.0, 0), (4.0 * 0.24, 3)])
def test_cpp_openfocus_b_matches_numba(monkeypatch, shape, bgr_rev, dtype, smoothing, feather):
    from fusion_methods import openfocus_bc

    _require_native()
    frames = _synthetic_stack(shape, dtype, count=5, bgr_rev=bgr_rev, seed=202)
    kwargs = dict(thread_count=2, kernel_size=7, depth_smoothing=smoothing, feather=feather, use_gpu=False)
    out_cpp = openfocus_bc.openfocus_b_impl(frames, **kwargs)
    monkeypatch.setattr(_native, 'load_native', lambda: None)
    out_nb = openfocus_bc.openfocus_b_impl(frames, **kwargs)
    assert out_cpp.dtype == out_nb.dtype and out_cpp.shape == out_nb.shape
    assert int(np.abs(out_cpp.astype(np.int64) - out_nb.astype(np.int64)).max()) == 0


@pytest.mark.parametrize('src_shape,target_half', [((64, 64), (32, 32)), ((97, 83), (48, 41))])
def test_cpp_resample_matches_numba_exact(monkeypatch, src_shape, target_half):
    from fusion_methods import _openfocus_resample as resample

    _require_native()
    gray = np.random.default_rng(303).integers(0, 65536, size=src_shape, dtype=np.uint16)
    half_cpp = resample.half_gray(gray)
    full_cpp = resample.expand_depth(half_cpp, src_shape)
    assert half_cpp.shape == target_half and full_cpp.shape == src_shape

    monkeypatch.setattr(_native, 'load_native', lambda: None)
    np.testing.assert_array_equal(half_cpp, resample.half_gray(gray))
    np.testing.assert_array_equal(full_cpp, resample.expand_depth(half_cpp, src_shape))


@pytest.mark.parametrize('shape', [(65, 79), (128, 128)])
@pytest.mark.parametrize('guided', [False, True])
def test_cpp_depth_iir_matches_numba_exact(monkeypatch, shape, guided):
    from fusion_methods import openfocus_depth

    _require_native()
    rng = np.random.default_rng(404)
    src = rng.integers(0, 65536, size=shape, dtype=np.uint16)
    guide = rng.integers(0, 65536, size=shape, dtype=np.uint16) if guided else None

    def run_pair():
        out = np.empty(shape, dtype=np.uint16)
        openfocus_depth._axis(src, guide, 2.5, 2.5, 2.5, 1, lambda: None, np.empty, output=out)
        out0 = np.empty(shape, dtype=np.uint16)
        openfocus_depth._axis(out, guide, 2.5, 2.5, 2.5, 0, lambda: None, np.empty, output=out0)
        return out, out0

    out_cpp, out0_cpp = run_pair()
    monkeypatch.setattr(_native, 'load_native', lambda: None)
    out_nb, out0_nb = run_pair()
    np.testing.assert_array_equal(out_cpp, out_nb)
    np.testing.assert_array_equal(out0_cpp, out0_nb)


@pytest.mark.parametrize('shape,bgr_rev', [
    ((64, 64, 3), False),
    ((97, 83, 3), True),
    ((73, 101), False),
    ((131, 67, 4), False),
    ((20, 22, 3), False),
    ((12, 14, 3), False),
])
@pytest.mark.parametrize('dtype', [np.uint8, np.uint16])
@pytest.mark.parametrize('smoothing', [0.0, 2.4, 4.0])
def test_cpp_openfocus_c_matches_numba(monkeypatch, shape, bgr_rev, dtype, smoothing):
    from fusion_methods import openfocus_bc

    _require_native()
    frames = _synthetic_stack(shape, dtype, count=4, bgr_rev=bgr_rev, seed=77)
    winners_cpp, winners_nb = [], []
    out_cpp = openfocus_bc.openfocus_c_impl(
        frames, thread_count=2, blend_smoothing=smoothing, use_gpu=False,
        focus_callback=lambda w, mx: winners_cpp.append(w.copy()),
    )
    monkeypatch.setattr(_native, 'load_native', lambda: None)
    out_nb = openfocus_bc.openfocus_c_impl(
        frames, thread_count=2, blend_smoothing=smoothing, use_gpu=False,
        focus_callback=lambda w, mx: winners_nb.append(w.copy()),
    )
    assert out_cpp.dtype == out_nb.dtype and out_cpp.shape == out_nb.shape
    if dtype == np.uint8:
        diff = np.abs(out_cpp.astype(np.int64) - out_nb.astype(np.int64))
        assert int(diff.max()) <= 1
        mse = float(np.mean((out_cpp.astype(np.float64) - out_nb.astype(np.float64)) ** 2))
        if mse > 0:
            assert 10.0 * math.log10((255.0 * 255.0) / mse) > 55.0
    else:
        diff = np.abs(out_cpp.astype(np.float64) - out_nb.astype(np.float64))
        assert float(diff.max()) <= (1.0 / 257.0) + 1e-4
        mse = float(np.mean(diff * diff))
        if mse > 0:
            assert 10.0 * math.log10((255.0 * 255.0) / mse) > 70.0
    assert len(winners_cpp) == len(winners_nb) == 1
    np.testing.assert_array_equal(winners_cpp[0], winners_nb[0])


@pytest.mark.parametrize('shape,bgr_rev', [
    ((1, 1, 3), False),
    ((1, 19, 3), False),
    ((19, 1, 3), False),
    ((17, 31, 3), False),
    ((65, 129, 3), False),
    ((67, 131, 3), True),
    ((65, 97), False),
    ((49, 73, 4), False),
])
@pytest.mark.parametrize('dtype', [np.uint8, np.uint16])
@pytest.mark.parametrize('smoothing', [0.0, 2.4])
def test_cpp_openfocus_c_fused_avx2_matches_scalar_and_band_path_bit_exact(
    monkeypatch, shape, bgr_rev, dtype, smoothing
):
    from fusion_methods import openfocus_bc

    mod = _require_native()
    frames = _synthetic_stack(shape, dtype, count=4, bgr_rev=bgr_rev, seed=193)

    def run_once(threads):
        winners = []
        out = openfocus_bc.openfocus_c_impl(
            frames, thread_count=threads, blend_smoothing=smoothing, use_gpu=False,
            focus_callback=lambda w, mx: winners.append((w.copy(), mx)),
        )
        return np.ascontiguousarray(out), winners[0]

    try:
        mod.set_force_scalar(False)
        out_avx_t4, win_avx_t4 = run_once(4)
        out_avx_t1, win_avx_t1 = run_once(1)
        mod.set_force_scalar(True)
        out_sca_t2, win_sca_t2 = run_once(2)
    finally:
        mod.set_force_scalar(False)

    for out_other, win_other in ((out_avx_t1, win_avx_t1), (out_sca_t2, win_sca_t2)):
        np.testing.assert_array_equal(out_avx_t4.view(np.uint8), out_other.view(np.uint8))
        np.testing.assert_array_equal(win_avx_t4[0], win_other[0])
    assert win_avx_t4[1] == len(frames) - 1

    class LegacyBandNativeProxy:
        def __getattr__(self, name):
            if name == 'of_pyr_process_level0_raw':
                raise AttributeError(name)
            return getattr(mod, name)

    monkeypatch.setattr(_native, 'load_native', lambda: LegacyBandNativeProxy())
    out_legacy, win_legacy = run_once(2)
    np.testing.assert_array_equal(out_avx_t4.view(np.uint8), out_legacy.view(np.uint8))
    np.testing.assert_array_equal(win_avx_t4[0], win_legacy[0])


def test_cpp_openfocus_c_resized_and_float_inputs_avx2_vs_scalar():
    from fusion_methods import openfocus_bc

    mod = _require_native()
    u16_frames = _synthetic_stack((84, 110, 3), np.uint16, count=3, seed=307)
    f32_frames = [(f.astype(np.float32) * (255.0 / 65535.0)) for f in u16_frames]

    try:
        mod.set_force_scalar(False)
        out_res_avx = openfocus_bc.openfocus_c_impl(
            u16_frames, img_resize=(77, 55), thread_count=2, blend_smoothing=2.4, use_gpu=False)
        out_u16_avx = openfocus_bc.openfocus_c_impl(
            u16_frames, thread_count=2, blend_smoothing=0.0, use_gpu=False)
        out_f32_avx = openfocus_bc.openfocus_c_impl(
            f32_frames, thread_count=2, blend_smoothing=0.0, use_gpu=False)
        mod.set_force_scalar(True)
        out_res_sca = openfocus_bc.openfocus_c_impl(
            u16_frames, img_resize=(77, 55), thread_count=2, blend_smoothing=2.4, use_gpu=False)
        out_f32_sca = openfocus_bc.openfocus_c_impl(
            f32_frames, thread_count=2, blend_smoothing=0.0, use_gpu=False)
    finally:
        mod.set_force_scalar(False)

    np.testing.assert_array_equal(out_f32_avx, out_u16_avx)
    for a, b in ((out_res_avx, out_res_sca), (out_f32_avx, out_f32_sca)):
        np.testing.assert_array_equal(np.ascontiguousarray(a).view(np.uint8),
                                      np.ascontiguousarray(b).view(np.uint8))


def test_cpp_openfocus_c_does_not_import_numba_in_fresh_process():
    _require_native()
    res = _run_py_subprocess('''
        import sys
        import numpy as np
        from fusion_methods.openfocus_bc import openfocus_c_impl
        f = [np.zeros((64, 64, 3), np.uint16), np.full((64, 64, 3), 40000, np.uint16)]
        out = openfocus_c_impl(f, thread_count=2, blend_smoothing=2.4, use_gpu=False)
        assert out.shape == (64, 64, 3) and out.dtype == np.float32
        assert 'numba' not in sys.modules, 'numba eagerly imported despite native C++'
    ''', timeout=30)
    assert res.returncode == 0, res.stdout + res.stderr


@pytest.mark.parametrize('dtype', [np.uint8, np.uint16])
@pytest.mark.parametrize('shape,bgr_rev', [
    ((37, 43), False),
    ((41, 53, 3), False),
    ((41, 53, 3), True),
    ((29, 31, 4), False),
])
def test_cpp_table_rows_matches_numba(monkeypatch, dtype, shape, bgr_rev):
    from fusion_methods import _openfocus_kernels as kernels

    _require_native()
    rng = np.random.default_rng(11)
    hi = 256 if dtype == np.uint8 else 65536
    image = rng.integers(0, hi, size=shape, dtype=dtype)
    if bgr_rev and image.ndim == 3:
        image = image[:, :, ::-1].copy()[:, :, ::-1]
    tcols = 1 if len(shape) == 2 else shape[2]
    table = rng.integers(0, hi, size=(hi, tcols), dtype=dtype)

    out_cpp = np.empty(shape, dtype=dtype)
    kernels.table_rows(image, table, out_cpp, 0, shape[0])
    monkeypatch.setattr(_native, 'load_native', lambda: None)
    out_nb = np.empty(shape, dtype=dtype)
    kernels.table_rows(image, table, out_nb, 0, shape[0])
    np.testing.assert_array_equal(out_cpp, out_nb)


@pytest.mark.parametrize('src_len,dst_len,linear', [
    (64, 32, False), (97, 48, False), (129, 64, False),
    (32, 64, True), (48, 97, True), (50, 101, True),
])
def test_cpp_axis_plan_fill_matches_numba_exact(monkeypatch, src_len, dst_len, linear):
    from fusion_methods import _openfocus_axes as resample

    _require_native()
    plan_cpp = resample._axis_plan(src_len, dst_len, linear=linear)
    monkeypatch.setattr(_native, 'load_native', lambda: None)
    plan_nb = resample._axis_plan(src_len, dst_len, linear=linear)
    np.testing.assert_array_equal(plan_cpp.indices, plan_nb.indices)
    np.testing.assert_array_equal(plan_cpp.weights, plan_nb.weights)
    np.testing.assert_array_equal(plan_cpp.counts, plan_nb.counts)


@pytest.mark.parametrize('dtype,norm', [(np.uint8, False), (np.uint16, False), (np.uint16, True)])
@pytest.mark.parametrize('shape,bgr_rev', [
    ((257, 400, 3), False), ((256, 300, 3), True), ((200, 220, 4), False),
])
def test_cpp_exposure_mean_matches_fallback(monkeypatch, dtype, norm, shape, bgr_rev):
    from utils import image_utils

    _require_native()
    hi = 256 if dtype == np.uint8 else 65536
    img = np.random.default_rng(22).integers(0, hi, size=shape, dtype=dtype)
    if bgr_rev:
        img = img[:, :, ::-1].copy()[:, :, ::-1]
    mean_cpp = image_utils._exposure_mean(img, normalize_uint16=norm)
    mean_cancellable = image_utils._exposure_mean(img, lambda: False, normalize_uint16=norm)
    monkeypatch.setattr(_native, 'load_native', lambda: None)
    monkeypatch.setattr(image_utils, '_load_image_kernels', lambda: None)
    mean_fb = image_utils._exposure_mean(img, normalize_uint16=norm)
    assert mean_cpp == pytest.approx(mean_fb, rel=1e-13)
    assert mean_cancellable == pytest.approx(mean_fb, rel=1e-13)


@pytest.mark.parametrize('layout', ['packed', 'reversed', 'strided', 'alpha'])
def test_normalized_rgb_means_keep_independent_channel_gains(monkeypatch, layout):
    from core.source_frames import match_exposure_frames, resolve_frame
    from utils import image_utils

    native = _require_native()
    if not hasattr(native, 'of_exposure_u16_rgb_sums'):
        pytest.skip('Native RGB statistics not built')
    shape = (261, 527, 4 if layout in ('strided', 'alpha') else 3)
    image = np.random.default_rng(23).integers(0, 65536, size=shape, dtype=np.uint16)
    if layout == 'reversed':
        image = image[::-1, :, ::-1]
    elif layout == 'strided':
        image = image[:, ::2, :3]
    reference = np.empty_like(image)
    reference[..., :3] = (10031, 32771, 52301)
    if layout == 'alpha':
        reference[..., 3] = 0

    def reduce_and_match():
        mean = image_utils._exposure_mean(image, lambda: False, normalize_uint16=True, match_rgb=True)
        matched = match_exposure_frames([image, reference], reference_index=1, match_rgb=True)
        return mean, resolve_frame(matched[0])

    native_mean, native_pixels = reduce_and_match()
    try:
        native.set_force_scalar(True)
        scalar_mean, scalar_pixels = reduce_and_match()
    finally:
        native.set_force_scalar(False)
    assert scalar_mean == native_mean
    np.testing.assert_array_equal(scalar_pixels, native_pixels)
    monkeypatch.setattr(_native, 'load_native', lambda: None)
    fallback_mean, fallback_pixels = reduce_and_match()
    assert native_mean == pytest.approx(fallback_mean, rel=1e-13)
    np.testing.assert_array_equal(native_pixels, fallback_pixels)


@pytest.mark.parametrize('dtype', [np.uint8, np.uint16])
def test_cpp_exposure_mean_cancels_between_strips(monkeypatch, dtype):
    from core.multi_focus_fusion import MultiFocusFusion
    from core.registration import RegistrationCancelled

    native = _require_native()
    frame = np.full((1025, 31, 3), 120, dtype)
    original = native.of_exposure_mean
    reduced = []

    def exposure_mean(strip, normalize_uint16, num_threads):
        mean = original(strip, normalize_uint16, num_threads)
        reduced.append(strip.shape[0])
        return mean

    monkeypatch.setattr(native, 'of_exposure_mean', exposure_mean)
    with pytest.raises(RegistrationCancelled):
        MultiFocusFusion('dct')._exposure_gains_for_source(
            [frame], lambda: bool(reduced), normalize_uint16=True)
    assert reduced == [128]
    assert np.all(frame == 120)


@pytest.mark.parametrize('dtype', [np.uint8, np.uint16, np.float32])
@pytest.mark.parametrize('shape', [(64, 80), (64, 80, 3), (64, 80, 4)])
def test_cpp_apply_exposure_gain_matches_fallback(monkeypatch, dtype, shape):
    from utils import image_utils

    _require_native()
    rng = np.random.default_rng(33)
    if dtype == np.float32:
        img = rng.uniform(0.0, 255.0, size=shape).astype(np.float32)
    else:
        img = rng.integers(0, 256 if dtype == np.uint8 else 65536, size=shape, dtype=dtype)

    out_cpp = image_utils.apply_exposure_gain(img, 1.35)
    monkeypatch.setattr(_native, 'load_native', lambda: None)
    out_fb = image_utils.apply_exposure_gain(img, 1.35)
    if dtype == np.float32:
        np.testing.assert_allclose(out_cpp, out_fb, rtol=1e-6, atol=1e-4)
    else:
        np.testing.assert_array_equal(out_cpp, out_fb)


def test_cpp_parallel_exposure_preserves_shifted_row_aliases():
    native = _require_native()
    values = np.zeros((258, 512), dtype=np.float32)
    values[0] = 1
    gain = np.float32(1.003)
    native.of_apply_exposure_gain(values[:-1], values[1:], float(gain), 0, 257, 4)
    expected = np.full(258, gain, dtype=np.float32)
    expected[0] = 1
    np.multiply.accumulate(expected, out=expected)
    np.testing.assert_array_equal(values, np.broadcast_to(expected[:, None], values.shape))


def test_cpp_exposure_reads_alpha_in_source_type():
    native = _require_native()
    image = np.array([[[37, 62, 100, 201]]], dtype=np.uint8)
    output = np.empty(image.shape, dtype=np.float32)
    native.of_apply_exposure_gain(image, output, 2.0, 0, 1)
    np.testing.assert_array_equal(output, [[[74.0, 124.0, 200.0, 201.0]]])


@pytest.mark.parametrize('src_dtype', [np.float32, np.float64])
@pytest.mark.parametrize('is_16', [False, True])
def test_cpp_quantize_output_matches_fallback(monkeypatch, src_dtype, is_16):
    from utils import image_utils

    _require_native()
    arr = np.random.default_rng(44).uniform(-5.0, 260.0, size=(300, 300, 3)).astype(src_dtype)
    out_cpp = image_utils.quantize_fuse_output(arr, is_16)
    monkeypatch.setattr(_native, 'load_native', lambda: None)
    np.testing.assert_array_equal(out_cpp, image_utils.quantize_fuse_output(arr, is_16))


@pytest.mark.parametrize('tile_dtype', [np.uint8, np.float32])
def test_cpp_tile_reduce_and_finalize_matches_fallback(monkeypatch, tile_dtype):
    from core import resource_policy as policy
    from core.multi_focus_fusion import MultiFocusFusion

    _require_native()
    snapshot = policy.ResourceSnapshot(
        available_ram=4 * 1024 ** 3, total_ram=8 * 1024 ** 3,
        physical_cores=4, logical_cpus=4, cpu_limit=4, physical_cores_known=True,
    )
    monkeypatch.setattr(policy, 'probe_resources', lambda *a, **k: snapshot)
    rng = np.random.default_rng(55)
    frames = [
        rng.integers(0, 256 if tile_dtype == np.uint8 else 65536, size=(96, 112, 3),
                     dtype=np.uint8 if tile_dtype == np.uint8 else np.uint16)
        for _ in range(3)
    ]
    fusion = MultiFocusFusion(
        algorithm='openfocus_b', use_gpu=False,
        tile_enabled=True, tile_threshold=32, tile_block_size=48, tile_overlap=16,
    )
    out_cpp = fusion.fuse(frames, thread_count=2)
    monkeypatch.setattr(_native, 'load_native', lambda: None)
    out_fb = fusion.fuse(frames, thread_count=2)
    if tile_dtype == np.uint8:
        assert int(np.abs(out_cpp.astype(np.int64) - out_fb.astype(np.int64)).max()) <= 1
    else:
        np.testing.assert_allclose(out_cpp, out_fb, rtol=1e-5, atol=1e-3)


def test_native_fusion_under_compiler_startup_budget():
    _require_native()
    result = _run_py_subprocess('''
        import json
        import sys
        import numpy as np
        from core._native import load_native
        assert load_native() is not None

        from core import resource_policy as policy
        policy.probe_resources = lambda *a, **k: policy.ResourceSnapshot(
            available_ram=4 * 1024 ** 3, total_ram=8 * 1024 ** 3,
            physical_cores=4, logical_cpus=4, cpu_limit=4, physical_cores_known=True,
            process_commit_headroom=128 * 1024 ** 2,
        )

        from core.multi_focus_fusion import MultiFocusFusion
        from fusion_methods._openfocus_axes import half_gray_axes
        rng = np.random.default_rng(99)
        frames = [rng.integers(0, 256, size=(64, 64, 3), dtype=np.uint8) for _ in range(3)]
        assert half_gray_axes(65, 67)[1].indices.shape == (33, 8)
        for algo in ('openfocus_a', 'openfocus_b', 'openfocus_c'):
            out = MultiFocusFusion(algorithm=algo, use_gpu=False, exposure_match=True).fuse(frames, thread_count=2)
            assert out.shape == (64, 64, 3) and out.std() > 1
        print(json.dumps([name for name in ('numba', 'fusion_methods._depth_kernel', 'utils._image_kernels')
                          if name in sys.modules]))
    ''')
    assert result.returncode == 0, result.stdout + result.stderr
    assert json.loads(result.stdout.splitlines()[-1]) == []


def test_import_openfocus_kernels_defers_numba_and_depth_kernel():
    _require_native()
    result = _run_py_subprocess('''
        import sys
        from fusion_methods import _openfocus_kernels
        assert 'numba' not in sys.modules
        assert 'fusion_methods._depth_kernel' not in sys.modules
    ''')
    assert result.returncode == 0, result.stdout + result.stderr


def test_openfocus_depth_rows_merge_active_works_without_native(monkeypatch):
    monkeypatch.setattr(_native, 'load_native', lambda: None)
    from fusion_methods._openfocus_depth_rows import merge_active_rows

    acc = np.zeros((4, 8, 3), dtype=np.uint16)
    img = np.full((4, 8, 3), 120, dtype=np.uint8)
    depth = np.zeros((4, 8), dtype=np.uint16)
    merge_active_rows(acc, img, depth, 0, 1, 1, np.array([1], dtype=np.uint8), 8)
    assert int(acc[0, 0, 0]) == 120


def test_openfocus_depth_rows_merge_active_runs_match_fallback(monkeypatch):
    _require_native()
    from fusion_methods import _openfocus_kernels as kernels
    from fusion_methods._openfocus_depth_rows import merge_active_rows

    rng = np.random.default_rng(211)
    image = rng.integers(0, 256, (6, 20, 3), dtype=np.uint8)
    depth = rng.integers(0, 400, (6, 20), dtype=np.uint16)
    active = np.array([1, 0, 1, 1, 0], dtype=np.uint8)

    native_acc = np.zeros((6, 20, 3), dtype=np.uint16)
    fallback_nb = kernels._nb_merge_rows
    monkeypatch.setattr(kernels, '_nb_merge_rows',
                        lambda *a, **k: pytest.fail('native merge path used Python fallback'))
    merge_active_rows(native_acc, image, depth, 3, 50, 1, active, 4)
    monkeypatch.setattr(kernels, '_nb_merge_rows', fallback_nb)

    monkeypatch.setattr(_native, 'load_native', lambda: None)
    fallback_acc = np.zeros((6, 20, 3), dtype=np.uint16)
    merge_active_rows(fallback_acc, image, depth, 3, 50, 1, active, 4)

    np.testing.assert_array_equal(native_acc, fallback_acc)
    assert not native_acc[:, [4, 16], :].any()
    assert native_acc[:, 0:4, :].any()
