"""Verification for the fused GFF saliency kernels (cpp/fused_saliency_simd.*).

Structural checks pin the export surface, the OpenCV-compatible Gaussian
kernel math, and the fusion-critical algorithm markers. The runtime parity
suite compares the native kernels against the OpenCV Laplacian + GaussianBlur
reference that fusion_methods/gff.py uses; it runs automatically whenever the
kernels are registered in ``core._native`` and skips cleanly while the native
extension is not built.
"""
import re
from pathlib import Path

import cv2
import numpy as np
import pytest

from core import _native

_REPO_ROOT = Path(__file__).resolve().parents[1]
_HPP_PATH = _REPO_ROOT / "cpp" / "fused_saliency_simd.hpp"
_CPP_PATH = _REPO_ROOT / "cpp" / "fused_saliency_simd.cpp"
_PY_HPP_PATH = _REPO_ROOT / "cpp" / "fused_saliency_simd_py.hpp"
_PY_CPP_PATH = _REPO_ROOT / "cpp" / "fused_saliency_simd_py.cpp"

# Mirrors fusion_methods._cpu_common.U8_NORM_LUT bit for bit.
_U8_NORM_LUT = np.arange(256, dtype=np.float32) / np.float32(255.0)
_SCALE_U16 = np.float32(255.0 / 65535.0)

_PARITY_SHAPES = [(1, 1), (2, 3), (17, 5), (32, 32), (63, 95), (129, 131)]
_PARITY_DTYPES = [np.uint8, np.uint16, np.float32]
_TINY_SHAPES = [(1, 1), (1, 9), (9, 1), (2, 2), (3, 1), (1, 3), (2, 1), (1, 2), (5, 7)]


def _read_cpp():
    return _CPP_PATH.read_text(encoding="utf-8")


def _read_hpp():
    return _HPP_PATH.read_text(encoding="utf-8")


def _read_py_cpp():
    return _PY_CPP_PATH.read_text(encoding="utf-8")


def _read_py_hpp():
    return _PY_HPP_PATH.read_text(encoding="utf-8")


def _seed_for(*parts):
    seed = 0
    for part in parts:
        seed = (seed * 131 + int(part)) % 1_000_003
    return seed


def _require_kernel(name):
    mod = _native.load_native()
    if mod is None:
        pytest.skip("Native extension not built")
    fn = getattr(mod, name, None)
    if fn is None:
        pytest.skip(f"{name} is not registered in the native extension yet")
    return fn


# --------------------------------------------------------------------------
# Pure-Python references for the fused engine.
# --------------------------------------------------------------------------

def _normalize(raw):
    """Replicates fusion_methods._gfg_kernels._norm_px for u8/u16/f32."""
    if raw.dtype == np.uint8:
        return _U8_NORM_LUT[raw.astype(np.intp)]
    if raw.dtype == np.uint16:
        return (raw.astype(np.float32) * _SCALE_U16) / np.float32(255.0)
    return raw.astype(np.float32) / np.float32(255.0)


def _channel_sum(raw):
    """Replicates the Numba sum_to_f32_rows addition order (alpha ignored)."""
    v = _normalize(raw)
    if v.ndim == 2:
        return (v + v) + v
    return (v[:, :, 0] + v[:, :, 1]) + v[:, :, 2]


def _reference_saliency(raw, sigma, downsample):
    """gff.py Pass 1: channel sums, optional INTER_AREA 2x reduction,
    |Laplacian(ksize=1)|, separable GaussianBlur, all BORDER_REFLECT."""
    img_sum = _channel_sum(raw)
    if downsample:
        img_sum = cv2.resize(
            img_sum, (raw.shape[1] // 2, raw.shape[0] // 2),
            interpolation=cv2.INTER_AREA,
        )
        eff_sigma = sigma * 0.5
    else:
        eff_sigma = sigma
    lap = np.abs(cv2.Laplacian(
        img_sum, cv2.CV_32F, ksize=1, borderType=cv2.BORDER_REFLECT))
    return cv2.GaussianBlur(
        lap, (0, 0), sigmaX=eff_sigma, sigmaY=eff_sigma,
        borderType=cv2.BORDER_REFLECT)


def _engine_radius(sigma):
    """The cpp gaussian_radius formula: floor(4 * sigma + 0.5)."""
    return int(np.floor(sigma * 4.0 + 0.5))


def _engine_weights(radius, sigma):
    """Replicates make_gaussian_weights (double exp kernel, normalized)."""
    ksize = 2 * radius + 1
    s2 = 2.0 * sigma * sigma
    x = np.arange(ksize, dtype=np.float64) - radius
    g = np.exp(-(x * x) / s2)
    return g / g.sum()


def _make_raw(shape, dtype, seed, channels=None):
    rng = np.random.default_rng(seed)
    dims = shape if channels is None else shape + (channels,)
    if dtype == np.uint8:
        return rng.integers(0, 256, size=dims, dtype=np.uint16).astype(np.uint8)
    if dtype == np.uint16:
        return rng.integers(0, 65536, size=dims, dtype=np.uint16)
    return (rng.random(dims) * 255.0).astype(np.float32)


# --------------------------------------------------------------------------
# Structural checks on the C++ sources.
# --------------------------------------------------------------------------

def test_header_declares_registration():
    text = _read_py_hpp()
    assert "#include <nanobind/nanobind.h>" in text
    assert "namespace openfocus" in text
    assert "void register_fused_saliency_kernels(nanobind::module_& m);" in text


def test_cpp_registers_both_kernels_with_openfocus_defaults():
    text = _read_py_cpp()
    assert "void register_fused_saliency_kernels(nb::module_& m)" in text
    assert 'm.def("of_gff_fused_saliency_argmax"' in text
    assert 'm.def("of_gff_fused_saliency_map"' in text
    for arg in ('nb::arg("raw")', 'nb::arg("best_saliency")',
                'nb::arg("max_indices")', 'nb::arg("frame_k")',
                'nb::arg("out_sal")', 'nb::arg("sigma")',
                'nb::arg("downsample_2x")', 'nb::arg("num_threads")'):
        assert arg in text
    assert 'nb::arg("sigma") = 5.0f' in text
    assert 'nb::arg("downsample_2x") = false' in text
    assert 'nb::arg("num_threads") = 0' in text


def test_cpp_uses_banded_thread_pool_with_thread_local_scratch():
    text = _read_cpp()
    assert '#include "thread_pool.hpp"' in text
    assert "parallel_bands(" in text
    assert re.search(r"kBandH\s*=\s*64\b", text), "band height must be 64"
    assert "thread_scratch<BandScratch>" in text
    # The ring scratch follows the (band_h + 2 * radius + 2) * out_w formula.
    assert "(kBandH + 2 * rad + 2) * n" in text
    # GIL released around the parallel passes.
    assert "nb::gil_scoped_release" in _read_py_cpp()


def test_cpp_matches_opencv_border_and_kernel_semantics():
    text = _read_cpp()
    # BORDER_REFLECT loop folding: -1 -> 0 and n -> n - 1 (OpenCV/Numba).
    assert "p = -p - 1" in text
    assert "n - 1 - (p - n)" in text
    # OpenCV GaussianBlur ksize formula for ksize = 0.
    assert re.search(r"floor\(sigma \* 4\.0 \+ 0\.5\)", text)
    # The downsampled path blurs with sigma * 0.5 (gff.py:163).
    assert re.search(r"static_cast<double>\(sigma\) \* 0\.5", text)
    # Bit-exact Laplacian accumulation order (up, left, -4c, right, down).
    assert "acc -= 4.0f * c" in text
    # Symmetric kernel halves the multiplies.
    assert "e[d] + e[-d]" in text
    assert "mid[x - d * n] + mid[x + d * n]" in text
    # Strict `>` argmax keeps first-frame ties; frame 0 initializes.
    assert "if (val > brow[x])" in text
    assert "frame_k == 0" in text


def test_gaussian_kernel_formula_matches_opencv():
    # Radius formula and weights must match the installed OpenCV to < 1e-5.
    for sigma in (5.0, 2.5, 3.7, 1.0, 0.5):
        radius = _engine_radius(sigma)
        weights = _engine_weights(radius, sigma)
        ksize = 2 * radius + 1
        ref = cv2.getGaussianKernel(ksize, sigma, cv2.CV_64F).ravel()
        assert np.abs(weights - ref).max() < 1e-5
        # The engine stores float32 weights; the cast must stay close too.
        assert np.abs(weights.astype(np.float32) - ref.astype(np.float32)).max() < 1e-5


def test_gaussian_kernel_radius_matches_blur_support():
    # GaussianBlur((0, 0), sigma) support width must equal 2 * radius + 1.
    for sigma in (5.0, 2.5, 3.7, 1.0):
        img = np.zeros((1, 400), np.float32)
        img[0, 200] = 1.0
        out = cv2.GaussianBlur(
            img, (0, 0), sigmaX=sigma, sigmaY=sigma,
            borderType=cv2.BORDER_REFLECT)[0]
        nonzero = np.flatnonzero(out > 0)
        assert len(nonzero) == 2 * _engine_radius(sigma) + 1


def test_blur_impulse_profile_matches_engine_weights():
    # Interior impulse response of GaussianBlur equals the engine weights.
    for sigma in (5.0, 2.5):
        radius = _engine_radius(sigma)
        img = np.zeros((1, 400), np.float32)
        img[0, 200] = 1.0
        out = cv2.GaussianBlur(
            img, (0, 0), sigmaX=sigma, sigmaY=sigma,
            borderType=cv2.BORDER_REFLECT)[0]
        profile = out[200 - radius:200 + radius + 1]
        np.testing.assert_allclose(
            profile, _engine_weights(radius, sigma).astype(np.float32), atol=1e-5)


# --------------------------------------------------------------------------
# Runtime parity against the OpenCV reference (skipped until built).
# --------------------------------------------------------------------------

@pytest.mark.parametrize("shape", _PARITY_SHAPES)
@pytest.mark.parametrize("dtype", _PARITY_DTYPES)
@pytest.mark.parametrize("downsample", [False, True])
def test_map_matches_opencv_reference(shape, dtype, downsample):
    fn = _require_kernel("of_gff_fused_saliency_map")
    if downsample and (shape[0] < 2 or shape[1] < 2):
        pytest.skip("downsample_2x needs at least 2 rows and 2 columns")
    raw = _make_raw(shape, dtype, _seed_for(*shape, np.dtype(dtype).itemsize,
                                           int(downsample)))
    out_h = shape[0] // 2 if downsample else shape[0]
    out_w = shape[1] // 2 if downsample else shape[1]
    sal = np.zeros((out_h, out_w), np.float32)
    fn(raw, sal, 5.0, downsample, 2)
    ref = _reference_saliency(raw, 5.0, downsample)
    np.testing.assert_allclose(sal, ref, atol=1e-4, rtol=0)


@pytest.mark.parametrize("channels", [3, 4])
@pytest.mark.parametrize("dtype", [np.uint8, np.float32])
@pytest.mark.parametrize("shape", [(17, 19), (63, 65)])
def test_map_color_channels_match_reference(shape, dtype, channels):
    fn = _require_kernel("of_gff_fused_saliency_map")
    raw = _make_raw(shape, dtype, _seed_for(*shape, channels), channels=channels)
    sal = np.zeros(shape, np.float32)
    fn(raw, sal, 5.0, False, 3)
    np.testing.assert_allclose(sal, _reference_saliency(raw, 5.0, False),
                               atol=1e-4, rtol=0)


def test_map_ignores_fourth_channel():
    # sum_to_f32_rows sums only channels 0..2, so alpha must not matter.
    fn = _require_kernel("of_gff_fused_saliency_map")
    rng = np.random.default_rng(11)
    bgr = rng.integers(0, 256, size=(23, 29, 3), dtype=np.uint16).astype(np.uint8)
    bgra = np.concatenate([bgr, rng.integers(0, 256, size=(23, 29, 1),
                                             dtype=np.uint16).astype(np.uint8)], axis=2)
    sal3 = np.zeros((23, 29), np.float32)
    sal4 = np.zeros((23, 29), np.float32)
    fn(bgr, sal3, 5.0, False, 2)
    fn(bgra, sal4, 5.0, False, 2)
    np.testing.assert_array_equal(sal3, sal4)


@pytest.mark.parametrize("shape", _TINY_SHAPES)
def test_map_tiny_shapes_match_reference(shape):
    # Kernels wider than the image exercise the BORDER_REFLECT fold heavily.
    fn = _require_kernel("of_gff_fused_saliency_map")
    raw = _make_raw(shape, np.uint8, _seed_for(*shape))
    sal = np.zeros(shape, np.float32)
    fn(raw, sal, 5.0, False, 1)
    np.testing.assert_allclose(sal, _reference_saliency(raw, 5.0, False),
                               atol=1e-4, rtol=0)


def test_map_downsample_single_output_row():
    fn = _require_kernel("of_gff_fused_saliency_map")
    raw = _make_raw((2, 37), np.uint8, 5)
    sal = np.zeros((1, 18), np.float32)
    fn(raw, sal, 5.0, True, 2)
    np.testing.assert_allclose(sal, _reference_saliency(raw, 5.0, True),
                               atol=1e-4, rtol=0)


@pytest.mark.parametrize("num_threads", [-1, 0, 1, 2, 5])
def test_map_thread_count_bit_invariance(num_threads):
    # Banding must not change any output pixel: identical bits per thread count.
    fn = _require_kernel("of_gff_fused_saliency_map")
    raw = _make_raw((130, 131), np.uint8, 7, channels=3)
    ref = np.zeros((130, 131), np.float32)
    fn(raw, ref, 5.0, False, 1)
    sal = np.zeros((130, 131), np.float32)
    fn(raw, sal, 5.0, False, num_threads)
    np.testing.assert_array_equal(sal.view(np.uint32), ref.view(np.uint32))


def test_argmax_sequence_matches_kernel_saliencies():
    fn_map = _require_kernel("of_gff_fused_saliency_map")
    fn_arg = _require_kernel("of_gff_fused_saliency_argmax")
    h, w = 37, 41
    rng = np.random.default_rng(3)
    frames = [_make_raw((h, w), np.uint8, 100 + k, channels=3) for k in range(4)]
    sals = []
    for raw in frames:
        sal = np.zeros((h, w), np.float32)
        fn_map(raw, sal, 5.0, False, 2)
        sals.append(sal)
    best_ref = sals[0].copy()
    idx_ref = np.zeros((h, w), np.int32)
    for k in range(1, len(frames)):
        win = sals[k] > best_ref
        best_ref = np.where(win, sals[k], best_ref)
        idx_ref = np.where(win, k, idx_ref)
    best = np.zeros((h, w), np.float32)
    idx = np.full((h, w), -1, np.int32)
    for k, raw in enumerate(frames):
        fn_arg(raw, best, idx, k, 5.0, False, 2)
    np.testing.assert_array_equal(best.view(np.uint32), best_ref.view(np.uint32))
    np.testing.assert_array_equal(idx, idx_ref)


def test_argmax_uint16_indices_and_first_frame_init():
    fn_arg = _require_kernel("of_gff_fused_saliency_argmax")
    fn_map = _require_kernel("of_gff_fused_saliency_map")
    h, w = 23, 29
    raw = _make_raw((h, w), np.uint16, 21)
    sal = np.zeros((h, w), np.float32)
    fn_map(raw, sal, 5.0, False, 1)
    best = np.full((h, w), np.nan, np.float32)
    idx = np.full((h, w), 65535, np.uint16)
    fn_arg(raw, best, idx, 0, 5.0, False, 1)
    np.testing.assert_array_equal(best.view(np.uint32), sal.view(np.uint32))
    np.testing.assert_array_equal(idx, np.zeros((h, w), np.uint16))
    # An identical later frame must not steal ties (strict >).
    fn_arg(raw, best, idx, 7, 5.0, False, 1)
    np.testing.assert_array_equal(idx, np.zeros((h, w), np.uint16))


def test_argmax_downsample_matches_half_res_reference():
    fn_arg = _require_kernel("of_gff_fused_saliency_argmax")
    fn_map = _require_kernel("of_gff_fused_saliency_map")
    h, w = 40, 52
    best = np.zeros((h // 2, w // 2), np.float32)
    idx = np.zeros((h // 2, w // 2), np.int32)
    sals = []
    for k in range(3):
        raw = _make_raw((h, w), np.uint8, 40 + k, channels=3)
        fn_arg(raw, best, idx, k, 5.0, True, 2)
        sal = np.zeros((h // 2, w // 2), np.float32)
        fn_map(raw, sal, 5.0, True, 2)
        sals.append(sal)
    # Indices must match the strict-> reduction over the kernel's own
    # saliencies bit for bit (the argmax and map paths share the same math).
    best_ref = sals[0].copy()
    idx_ref = np.zeros((h // 2, w // 2), np.int32)
    for k in range(1, len(sals)):
        win = sals[k] > best_ref
        best_ref = np.where(win, sals[k], best_ref)
        idx_ref = np.where(win, k, idx_ref)
    np.testing.assert_array_equal(best.view(np.uint32), best_ref.view(np.uint32))
    np.testing.assert_array_equal(idx, idx_ref)
    # And the winner values must track the OpenCV reference saliencies.
    ref_max = _reference_saliency(_make_raw((h, w), np.uint8, 40, channels=3), 5.0, True)
    for k in range(1, 3):
        ref_max = np.maximum(ref_max,
                             _reference_saliency(_make_raw((h, w), np.uint8, 40 + k,
                                                           channels=3), 5.0, True))
    np.testing.assert_allclose(best, ref_max, atol=1e-4, rtol=0)


def test_validation_errors():
    fn_map = _require_kernel("of_gff_fused_saliency_map")
    fn_arg = _require_kernel("of_gff_fused_saliency_argmax")
    h, w = 12, 14
    raw = _make_raw((h, w), np.uint8, 1)
    sal = np.zeros((h, w), np.float32)
    idx = np.zeros((h, w), np.int32)

    with pytest.raises(ValueError):
        fn_map(raw.astype(np.float64), sal, 5.0, False, 1)
    with pytest.raises(ValueError):
        fn_map(raw.reshape(-1), sal, 5.0, False, 1)
    with pytest.raises(ValueError):
        fn_map(raw[:, ::2], sal, 5.0, False, 1)  # non-contiguous
    with pytest.raises(ValueError):
        fn_map(_make_raw((h, w), np.uint8, 2, channels=2), sal, 5.0, False, 1)
    with pytest.raises(ValueError):
        fn_map(raw, np.zeros((h, w), np.float64), 5.0, False, 1)
    with pytest.raises(ValueError):
        fn_map(raw, np.zeros((h + 1, w), np.float32), 5.0, False, 1)
    with pytest.raises(ValueError):
        fn_map(raw, np.asfortranarray(np.zeros((h, w), np.float32)), 5.0, False, 1)
    with pytest.raises(ValueError):
        fn_map(raw, sal, 0.0, False, 1)
    with pytest.raises(ValueError):
        fn_map(raw, sal, -1.0, False, 1)
    with pytest.raises(ValueError):
        fn_map(raw, sal, float("nan"), False, 1)
    # downsample_2x needs at least 2 rows and 2 columns
    with pytest.raises(ValueError):
        fn_map(_make_raw((1, 7), np.uint8, 3), np.zeros((1, 4), np.float32),
               5.0, True, 1)
    with pytest.raises(ValueError):
        fn_map(_make_raw((7, 1), np.uint8, 4), np.zeros((4, 1), np.float32),
               5.0, True, 1)
    # A valid (12, 14) reduction must not raise.
    fn_map(raw, np.zeros((6, 7), np.float32), 5.0, True, 1)

    with pytest.raises(ValueError):
        fn_arg(raw, sal, idx.astype(np.int64), 0, 5.0, False, 1)
    with pytest.raises(ValueError):
        fn_arg(raw, sal, np.zeros((h, w), np.uint8), 0, 5.0, False, 1)
    with pytest.raises(ValueError):
        fn_arg(raw, sal, np.zeros((h + 1, w), np.int32), 0, 5.0, False, 1)
    # frame_k beyond uint16 must be rejected for uint16 indices only.
    with pytest.raises(ValueError):
        fn_arg(raw, sal, np.zeros((h, w), np.uint16), 70000, 5.0, False, 1)
    # int32 indices accept any frame number, and 65535 fits uint16.
    fn_arg(raw, sal, idx, 70000, 5.0, False, 1)
    fn_arg(raw, sal, np.zeros((h, w), np.uint16), 65535, 5.0, False, 1)


def test_sigma_scaling_matches_half_sigma_reference():
    # downsample_2x must blur with sigma * 0.5, matching gff.py line 163.
    fn = _require_kernel("of_gff_fused_saliency_map")
    raw = _make_raw((48, 60), np.uint8, 9)
    sal = np.zeros((24, 30), np.float32)
    fn(raw, sal, 5.0, True, 2)
    np.testing.assert_allclose(sal, _reference_saliency(raw, 5.0, True),
                               atol=1e-4, rtol=0)
    # Full-resolution sigma must NOT be used on the downsampled grid.
    wrong = _reference_saliency(raw, 5.0, False)[::2, ::2]
    assert np.abs(sal - wrong).max() > 1e-3