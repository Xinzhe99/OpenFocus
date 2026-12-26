"""Parity and edge-case tests for the Wave-1 native C++17 kernels."""
from __future__ import annotations

import numpy as np
import pytest


def _disable_native(monkeypatch):
    import core._native as native_mod
    monkeypatch.setattr(native_mod, "load_native", lambda: None)


def _rng(seed=20261226):
    return np.random.default_rng(seed)


# --- Retouch tone/brush/similarity/dab kernels --------------------------------

@pytest.mark.parametrize("dtype", [np.uint8, np.uint16, np.float32])
@pytest.mark.parametrize("shape", [(24, 31), (24, 31, 3), (24, 31, 4)])
def test_retouch_adjust_tones_matches_fallback(monkeypatch, dtype, shape):
    from utils.retouch import adjust_tones
    rng = _rng()
    peak = 65535.0 if dtype == np.uint16 else 255.0
    img = rng.uniform(0.0, peak, shape).astype(dtype)
    if shape[-1] == 4:
        img[..., 3] = rng.uniform(0.0, peak, shape[:2])
    native = adjust_tones(img, 0.35, -0.2, highlights=0.4, shadows=-0.3, saturation=0.5, temperature=-0.25)
    _disable_native(monkeypatch)
    fallback = adjust_tones(img, 0.35, -0.2, highlights=0.4, shadows=-0.3, saturation=0.5, temperature=-0.25)
    assert np.array_equal(native, fallback)


@pytest.mark.parametrize("diameter,hardness", [(1, 0.5), (7, 0.0), (9, 0.8), (12, 1.0)])
def test_retouch_brush_mask_matches_fallback(monkeypatch, diameter, hardness):
    from utils.retouch import brush_mask
    native = brush_mask(diameter, hardness)
    _disable_native(monkeypatch)
    fallback = brush_mask(diameter, hardness)
    assert native.dtype == fallback.dtype == np.float32
    assert native.flags.writeable and fallback.flags.writeable
    assert np.allclose(native, fallback, rtol=0.0, atol=1e-6)


@pytest.mark.parametrize("dtype", [np.uint8, np.uint16, np.float32])
@pytest.mark.parametrize("shape", [(19, 23), (19, 23, 3)])
def test_retouch_color_similarity_mask_matches_fallback(monkeypatch, dtype, shape):
    from utils.retouch import _color_similarity_mask
    rng = _rng()
    peak = 65535.0 if dtype == np.uint16 else 255.0
    patch = rng.uniform(0.0, peak, shape).astype(dtype)
    ref = (35.0, 80.0, 120.0)
    native = _color_similarity_mask(ref, patch, peak, 25)
    _disable_native(monkeypatch)
    fallback = _color_similarity_mask(ref, patch, peak, 25)
    assert np.allclose(native, fallback, rtol=0.0, atol=1e-6)


@pytest.mark.parametrize("dtype", [np.uint8, np.uint16])
@pytest.mark.parametrize("shape", [(21, 27), (21, 27, 3)])
def test_retouch_apply_dab_gain_matches_fallback(monkeypatch, dtype, shape):
    import cv2
    import core._native as native_mod
    from utils.retouch import _F32_ZERO
    rng = _rng()
    peak = 65535.0 if dtype == np.uint16 else 255.0
    target = rng.uniform(0.0, peak, shape).astype(dtype)
    src = rng.uniform(0.0, peak, shape).astype(dtype)
    blend = rng.uniform(0.0, 1.0, shape[:2]).astype(np.float32)
    channels = 1 if len(shape) == 2 else 3
    mod = native_mod.load_native()
    native_target = target.copy()
    assert mod.of_retouch_apply_dab_gain(
        native_target, src, blend, channels, channels, 1.0, 0, 1.0) == 0
    cur = target.astype(np.float32)
    s = src.astype(np.float32)
    if cur.ndim == 2 and s.ndim == 3:
        s = cv2.cvtColor(src, cv2.COLOR_BGR2GRAY).astype(np.float32)
    s -= cur
    s *= blend[..., None] if cur.ndim == 3 else blend
    cur += s
    if dtype in (np.uint8, np.uint16):
        np.rint(cur, out=cur)
        np.clip(cur, _F32_ZERO, peak, out=cur)
    fallback = cur.astype(dtype)
    assert np.array_equal(native_target, fallback)


# --- Compositing: watermark, checkerboard alpha, unsharp ------------

@pytest.mark.parametrize("dtype", [np.uint8, np.uint16, np.float32])
@pytest.mark.parametrize("shape", [(16, 21), (16, 21, 3), (16, 21, 4)])
@pytest.mark.parametrize("color", ["white", "black"])
def test_watermark_blend_patch_matches_fallback(monkeypatch, dtype, shape, color):
    from utils.watermark import WatermarkConfig, _blend_patch
    rng = _rng()
    peak = 65535.0 if dtype == np.uint16 else 255.0
    base = rng.uniform(0.0, peak, shape).astype(dtype)
    ring = rng.integers(0, 256, shape[:2], dtype=np.uint8)
    fill = rng.integers(0, 256, shape[:2], dtype=np.uint8)
    config = WatermarkConfig(text="OF", opacity=0.6, color=color)
    native_base = base.copy()
    _blend_patch(native_base, ring, fill, config, maximum=peak)
    _disable_native(monkeypatch)
    fallback_base = base.copy()
    _blend_patch(fallback_base, ring, fill, config, maximum=peak)
    if dtype == np.uint16:
        assert np.abs(native_base.astype(np.int64) - fallback_base.astype(np.int64)).max() <= 1
    elif dtype == np.float32:
        assert np.allclose(native_base, fallback_base, rtol=0.0, atol=1e-4)
    else:
        assert np.array_equal(native_base, fallback_base)


@pytest.mark.parametrize("shape", [(24, 31, 4), (24, 31, 3)])
def test_composite_checkerboard_alpha_matches_fallback(monkeypatch, shape):
    from utils.image_utils import composite_transparent_for_display
    rng = _rng()
    img = rng.integers(0, 256, shape, dtype=np.uint8)
    origin, scale = (7.0, -3.0), (2.0, 3.0)
    native = composite_transparent_for_display(img, origin=origin, scale=scale)
    _disable_native(monkeypatch)
    fallback = composite_transparent_for_display(img, origin=origin, scale=scale)
    assert np.array_equal(native, fallback)


@pytest.mark.parametrize("dtype", [np.uint8, np.uint16, np.float32])
@pytest.mark.parametrize("shape", [(23, 29), (23, 29, 3)])
@pytest.mark.parametrize("strength", [40, 100, 200])
def test_unsharp_sharpen_matches_fallback(monkeypatch, dtype, shape, strength):
    from utils.output_sharpen import sharpen_output
    rng = _rng()
    peak = 65535.0 if dtype == np.uint16 else 255.0
    img = rng.uniform(0.0, peak, shape).astype(dtype)
    native = sharpen_output(img, strength=strength, thread_count=2)
    _disable_native(monkeypatch)
    fallback = sharpen_output(img, strength=strength, thread_count=2)
    if dtype == np.uint8:
        assert np.max(np.abs(native.astype(np.int16) - fallback.astype(np.int16))) <= 1
    elif dtype == np.uint16:
        assert np.max(np.abs(native.astype(np.int32) - fallback.astype(np.int32))) <= 2
    else:
        assert np.allclose(native, fallback, rtol=0.0, atol=1e-3)


# --- Image post: flat field, colormap, depth indices ---------------

@pytest.mark.parametrize("dtype", [np.uint8, np.uint16, np.float32])
@pytest.mark.parametrize("shape", [(21, 27), (21, 27, 3), (21, 27, 4)])
@pytest.mark.parametrize("gain_ch", [1, 3])
def test_apply_flat_field_matches_fallback(monkeypatch, dtype, shape, gain_ch):
    from utils.dust_map import apply_flat_field
    rng = _rng()
    peak = 65535.0 if dtype == np.uint16 else 255.0
    frame = rng.uniform(0.0, peak, shape).astype(dtype)
    gain = rng.uniform(0.5, 1.5, (*shape[:2], gain_ch)).astype(np.float32)
    native = apply_flat_field(frame, gain)
    _disable_native(monkeypatch)
    fallback = apply_flat_field(frame, gain)
    assert native.dtype == fallback.dtype == dtype
    assert np.allclose(native, fallback, rtol=0.0, atol=1e-6)


@pytest.mark.parametrize("invert", [False, True])
@pytest.mark.parametrize("gamma", [1.0, 1.7])
def test_colormap_colorize_matches_fallback(monkeypatch, invert, gamma):
    from utils import colormap
    rng = _rng()
    index01 = rng.uniform(-0.2, 1.2, (18, 25)).astype(np.float32)
    native = colormap.colorize(index01, "turbo", invert=invert, gamma=gamma)
    _disable_native(monkeypatch)
    fallback = colormap.colorize(index01, "turbo", invert=invert, gamma=gamma)
    assert np.array_equal(native, fallback)


@pytest.mark.parametrize("count", [2, 17, 65535])
def test_depth_estimate_indices_matches_fallback(monkeypatch, count):
    from core.depth_products import estimate_indices
    rng = _rng()
    index = rng.uniform(-0.3, 1.3, (17, 23)).astype(np.float32)
    index[2, 3] = np.nan
    mask = rng.uniform(0.5, 1.0, (17, 23)) > 0.5
    native = estimate_indices(index, count, valid_mask=mask)
    _disable_native(monkeypatch)
    fallback = estimate_indices(index, count, valid_mask=mask)
    assert np.array_equal(native, fallback)


@pytest.mark.parametrize("dtype", [np.uint8, np.uint16])
def test_depth_render_indices_matches_fallback(monkeypatch, dtype):
    from core.depth_products import render_indices
    rng = _rng()
    peak = 256 if dtype == np.uint8 else 65536
    frames = [rng.integers(0, peak, (37, 53, 3), dtype=dtype) for _ in range(5)]
    indices = rng.integers(0, len(frames) + 1, (37, 53), dtype=np.uint16)
    native = render_indices(indices, frames)
    assert native.dtype == dtype
    _disable_native(monkeypatch)
    fallback = render_indices(indices, frames)
    assert np.array_equal(native, fallback)


def test_depth_render_indices_mixed_and_strided_match_fallback(monkeypatch):
    from core.depth_products import render_indices
    rng = _rng()
    frames = [
        rng.integers(0, 256, (33, 46, 4), dtype=np.uint8)[:, ::2],
        *(rng.integers(0, 65536, (33, 23, 4), dtype=np.uint16) for _ in range(3)),
    ]
    indices = rng.integers(0, len(frames) + 1, (33, 46), dtype=np.uint16)[:, ::2]
    assert not frames[0].flags.c_contiguous and not indices.flags.c_contiguous
    native = render_indices(indices, frames)
    assert native.dtype == np.uint16
    _disable_native(monkeypatch)
    fallback = render_indices(indices, frames)
    assert np.array_equal(native, fallback)


# --- Background fill: composite replacement background -----------------

@pytest.mark.parametrize("dtype", [np.uint8, np.uint16, np.float32, np.float64])
@pytest.mark.parametrize("channels", [3, 4])
@pytest.mark.parametrize("onto", [False, True])
@pytest.mark.parametrize("shift_kind", ["none", "mask", "front"])
def test_background_composite_matches_fallback(monkeypatch, dtype, channels, onto, shift_kind):
    import core._background_composite as bc
    import core.background_fill as bf
    rng = _rng(20261227)
    h, w = 19, 23
    shape = (h, w, channels)
    if dtype == np.uint8:
        fused = rng.integers(0, 256, shape, dtype=dtype)
    elif dtype == np.uint16:
        fused = rng.integers(0, 65536, shape, dtype=dtype)
    else:
        fused = rng.uniform(-3.0, 258.0, shape).astype(dtype)
    fz = bf._u16(fused).astype(np.float32)
    composite_onto = None
    if onto:
        composite_onto = fused.copy()
        composite_onto[2:6, 3:9] = 0
        composite_onto[-3:, :4] = 1
    bgf = rng.uniform(0.0, 65535.0, (h, w, 3)).astype(np.float32)
    bgf[0, 0] = (0.0, 65535.0, 128.5)
    alpha = rng.uniform(0.0, 1.0, (h, w)).astype(np.float32)
    alpha[2:6, 3:9] = 0.0
    sub = rng.uniform(0.0, 1.0, (h, w)) > 0.5
    shift = valid_bg = keep_front = None
    if shift_kind != "none":
        shift = rng.uniform(-8.0, 8.0, (h, w, 3)).astype(np.float32)
        shift[2:6, 3:9] = 0.0
        valid_bg = rng.uniform(0.0, 1.0, (h, w)) > 0.3
        alpha[~valid_bg] = 0.0
        if shift_kind == "front":
            keep_front = rng.uniform(0.0, 1.0, (h, w)).astype(np.float32)
    args = (fused, composite_onto, fz, bgf, alpha, sub, valid_bg, keep_front, shift, None)

    calls = []
    real_helper = bc._native_background_composite
    monkeypatch.setattr(bc, "_native_background_composite", lambda: calls.append(1) or real_helper())
    native = bf._composite_background_image(*args)
    assert calls
    _disable_native(monkeypatch)
    fallback = bf._composite_background_image(*args)
    assert native.dtype == fallback.dtype == dtype
    assert native.tobytes() == fallback.tobytes()


def test_background_composite_quantization_edges_match_fallback(monkeypatch):
    from core import background_fill as bf
    rng = _rng(17)
    h, w = 256, 256
    original = np.zeros((h, w, 3), np.uint8)
    fz = np.zeros((h, w, 3), np.float32)
    bgf = np.repeat(np.arange(65536, dtype=np.float32).reshape(h, w, 1), 3, axis=2)
    alpha = np.ones((h, w), np.float32)
    sub = np.zeros((h, w), bool)
    # A fractional second row exercises the uint16 truncation before the
    # round(out16 / 257) 8-bit conversion; extra channels cover clipping.
    bgf[1, :, :] = np.linspace(-10.0, 65545.0, w, dtype=np.float32)[:, None]
    args = (original, None, fz, bgf, alpha, sub, None, None, None, None)
    native = bf._composite_background_image(*args)
    _disable_native(monkeypatch)
    fallback = bf._composite_background_image(*args)
    assert np.array_equal(native, fallback)


def test_background_composite_non_contiguous_falls_back(monkeypatch):
    import core._background_composite as bc
    from core import background_fill as bf
    rng = _rng(23)
    base = rng.integers(0, 256, (20, 35, 3), dtype=np.uint8)
    original = base[:, 1:31]
    assert not original.flags.c_contiguous
    fz = bf._u16(original).astype(np.float32)
    bgf = rng.uniform(0.0, 65535.0, (20, 30, 3)).astype(np.float32)
    alpha = rng.uniform(0.0, 1.0, (20, 30)).astype(np.float32)
    sub = rng.uniform(0.0, 1.0, (20, 30)) > 0.5
    args = (original, None, fz, bgf, alpha, sub, None, None, None, None)
    assert bc._composite_background_image_native(
        original, bgf, alpha, sub, None, None, None, None, bf._check_cancel) is None
    native = bf._composite_background_image(*args)
    _disable_native(monkeypatch)
    fallback = bf._composite_background_image(*args)
    assert native.tobytes() == fallback.tobytes()


# --- Fusion input normalization ---------------------------------------

@pytest.mark.parametrize("dtype", [np.uint8, np.uint16, np.float32, np.float64])
@pytest.mark.parametrize("shape", [(21, 27), (21, 27, 1), (21, 27, 3), (21, 27, 4), (11, 13, 2)])
def test_normalize_fuse_input_matches_fallback(monkeypatch, dtype, shape):
    from utils.image_utils import normalize_fuse_input
    rng = _rng(101)
    if dtype == np.uint8:
        frame = rng.integers(0, 256, shape, dtype=dtype)
    elif dtype == np.uint16:
        frame = rng.integers(0, 65536, shape, dtype=dtype)
    elif dtype == np.float32:
        frame = rng.uniform(-10.0, 300.0, shape).astype(dtype)
    else:
        frame = rng.uniform(-1e5, 1e5, shape).astype(dtype)
    partner = rng.integers(0, 65536, shape, dtype=np.uint16)
    frames = [frame, partner]
    native, is_16 = normalize_fuse_input(frames)
    assert is_16
    assert native[1] is not partner and native[1].dtype == np.float32
    if dtype == np.float32:
        assert native[0] is frame
    _disable_native(monkeypatch)
    fallback, fallback_16 = normalize_fuse_input(frames)
    assert fallback_16 == is_16
    for got, want in zip(native, fallback):
        assert got.dtype == want.dtype == np.float32
        assert np.array_equal(got, want)
        assert got.tobytes() == want.tobytes()


@pytest.mark.parametrize("dtype", [np.uint8, np.uint16, np.float64])
def test_normalize_float_frame_strided_matches_fallback(monkeypatch, dtype):
    import core._fusion_helpers as fh
    rng = _rng(102)
    if dtype == np.uint8:
        base = rng.integers(0, 256, (25, 31, 3), dtype=dtype)
    elif dtype == np.uint16:
        base = rng.integers(0, 65536, (25, 31, 3), dtype=dtype)
    else:
        base = rng.uniform(-1000.0, 1000.0, (25, 31, 3)).astype(dtype)
    for frame in (base, base[:, ::-1], base[::2, ::2], base[:, :, ::-1]):
        native, owned = fh._normalize_float_frame(frame, None)
        _disable_native(monkeypatch)
        fallback, fallback_owned = fh._normalize_float_frame(frame, None)
        assert owned == fallback_owned
        assert native.dtype == fallback.dtype == np.float32
        assert np.array_equal(native, fallback)
        assert native.tobytes() == fallback.tobytes()


def test_normalize_f32_rows_direct_edges_and_row_range():
    import core._native as native_mod
    mod = native_mod.load_native()
    values = np.arange(65536, dtype=np.uint16).reshape(256, 256)
    out = np.empty(values.shape, np.float32)
    assert mod.of_normalize_f32_rows(values, out, 0, values.shape[0], 255.0 / 65535.0, 0) == 0
    expected = values.astype(np.float32) * (255.0 / 65535.0)
    assert out.tobytes() == expected.tobytes()

    rng = _rng(103)
    source = rng.uniform(-1e5, 1e5, (301, 19, 3)).astype(np.float64)
    view = source[::-1, ::-1, ::-1]
    dst = np.full(view.shape, -999.0, np.float32)
    assert mod.of_normalize_f32_rows(view, dst, 127, 259, 1.0, 1) == 0
    rows = slice(127, 259)
    assert dst[rows].tobytes() == view[rows].astype(np.float32).tobytes()
    assert np.all(dst[:127] == -999.0) and np.all(dst[259:] == -999.0)
    with pytest.raises((ValueError, RuntimeError)):
        mod.of_normalize_f32_rows(source, np.empty(source.shape, np.float32), -1, 10, 1.0, 0)
    empty = np.empty((0, 5, 3), np.uint16)
    empty_out = np.empty(empty.shape, np.float32)
    assert mod.of_normalize_f32_rows(empty, empty_out, 0, 0, 255.0 / 65535.0, 0) == 0


# --- Mosaic: seam DP and blend accumulation ----------------------------

def test_mosaic_seam_path_matches_fallback(monkeypatch):
    from core import mosaic_seam
    rng = _rng()
    cost = rng.uniform(0.0, 1.0, (11, 17)).astype(np.float32)
    cost[3, :] = np.inf
    native = mosaic_seam._path(cost, None)
    _disable_native(monkeypatch)
    fallback = mosaic_seam._path(cost, None)
    assert native.dtype == fallback.dtype == np.int32
    assert np.array_equal(native, fallback)


@pytest.mark.parametrize("mode", ["feather", "hard", "multiband"])
def test_mosaic_blend_tiles_matches_fallback(monkeypatch, mode):
    from core import mosaic_blend
    rng = _rng()
    shape = (22, 27)
    samples = []
    for scale in (0.2, 0.55, 0.9):
        colors = rng.uniform(0.0, 1.0, (*shape, 3)).astype(np.float32)
        alpha = rng.uniform(0.0, 1.0, shape).astype(np.float32)
        weight = rng.uniform(0.0, 1.0, shape).astype(np.float32)
        samples.append((colors, alpha, weight))
    levels = 3
    native, native_cov = mosaic_blend.blend_tiles(samples, shape=shape, mode=mode, levels=levels)
    _disable_native(monkeypatch)
    fallback, fallback_cov = mosaic_blend.blend_tiles(samples, shape=shape, mode=mode, levels=levels)
    assert np.allclose(native, fallback, rtol=0.0, atol=1e-5)
    assert np.allclose(native_cov, fallback_cov, rtol=0.0, atol=1e-5)


# --- Adaptive split: descriptor histogram and pair similarity ----------

def test_adaptive_split_descriptor_and_similarity_match_fallback(monkeypatch):
    from core import adaptive_split
    rng = _rng()
    first_img = rng.integers(0, 256, (64, 80, 3), dtype=np.uint8)
    second_img = rng.integers(0, 256, (64, 80, 3), dtype=np.uint8)
    d1 = adaptive_split.descriptor_from_bgr(first_img)
    d2 = adaptive_split.descriptor_from_bgr(second_img)
    assert d1 is not None and d2 is not None
    native_hist = np.array(d1.histogram, copy=True)
    native_sim = adaptive_split.pair_similarity(d1, d2)
    _disable_native(monkeypatch)
    f1 = adaptive_split.descriptor_from_bgr(first_img)
    f2 = adaptive_split.descriptor_from_bgr(second_img)
    fallback_sim = adaptive_split.pair_similarity(f1, f2)
    assert np.allclose(native_hist, f1.histogram, rtol=0.0, atol=1e-6)
    assert 0.0 <= native_sim <= 1.0 and abs(native_sim - fallback_sim) <= 1e-5


# --- Stack review diff ------------------------------------------------

@pytest.mark.parametrize("dtype", [np.uint8, np.uint16])
def test_stack_review_difference_matches_fallback(monkeypatch, dtype):
    from core import stack_review
    rng = _rng()
    peak = 65535.0 if dtype == np.uint16 else 255.0
    first = rng.integers(0, 256, (20, 28), dtype=dtype)
    second = first.copy()
    second[4:7, 5:9] = np.clip(second[4:7, 5:9].astype(np.int64) + 2, 0, int(peak)).astype(dtype)
    native = stack_review._difference(first, second, None)
    _disable_native(monkeypatch)
    fallback = stack_review._difference(first, second, None)
    assert native is not None and fallback is not None
    assert abs(native - fallback) <= 1e-6


# --- Surface smooth: Gaussian, despike, confidence blend ----------

@pytest.mark.parametrize("sigma", [0.5, 1.5, 3.5])
def test_surface_gaussian_matches_fallback(monkeypatch, sigma):
    from core import _surface_smooth
    rng = _rng()
    arr = rng.uniform(0.0, 1.0, (19, 27)).astype(np.float32)
    native = _surface_smooth._fast_gaussian(arr, sigma)
    _disable_native(monkeypatch)
    fallback = _surface_smooth._fast_gaussian(arr, sigma)
    assert np.allclose(native, fallback, rtol=0.0, atol=1e-5)


def test_surface_sparse_invalid_fill_matches_full_native(monkeypatch):
    from core import _surface_smooth as surface
    rng = _rng()
    cases = []
    # Sparse isolated holes, including image boundaries: native sparse fast path.
    arr = rng.uniform(0.0, 1.0, (97, 131)).astype(np.float32)
    mask = rng.random(arr.shape) < 0.002
    mask[0, :] = True
    mask[-1, -1] = True
    mask[::29, -1] = True
    arr[mask] = np.nan
    cases.append((arr, ~mask))
    # Dense border mask: skipped by the sparse-size guard and handled by the full loop.
    arr = rng.uniform(0.0, 1.0, (97, 131)).astype(np.float32)
    mask = np.zeros(arr.shape, dtype=bool)
    mask[15:75, 20:110] = True
    arr[mask] = np.nan
    cases.append((arr, ~mask))
    # Compact hole under the coordinate limit but not ready at sigma=2: native returns 1
    # and the slow multi-scale path must produce the same result.
    arr = rng.uniform(0.0, 1.0, (128, 128)).astype(np.float32)
    mask = np.zeros(arr.shape, dtype=bool)
    mask[53:75, 53:75] = True
    arr[mask] = np.nan
    cases.append((arr, ~mask))
    original_kernel = surface._native_kernel

    def without_sparse(name):
        if name == "of_surface_sparse_fill_invalid_sigma2":
            return None
        return original_kernel(name)

    for arr, valid in cases:
        sparse = surface._fill_invalid_for_filter(arr.copy(), valid.copy())
        with monkeypatch.context() as patch:
            patch.setattr(surface, "_native_kernel", without_sparse)
            full = surface._fill_invalid_for_filter(arr.copy(), valid.copy())
        assert np.array_equal(sparse, full, equal_nan=True)


def test_surface_sparse_invalid_fill_fallback_matches(monkeypatch):
    from core import _surface_smooth as surface
    rng = _rng()
    arr = rng.uniform(0.0, 1.0, (83, 109)).astype(np.float32)
    mask = rng.random(arr.shape) < 0.003
    mask[0, :] = True
    arr[mask] = np.nan
    valid = ~mask
    native = surface._fill_invalid_for_filter(arr.copy(), valid.copy())
    _disable_native(monkeypatch)
    fallback = surface._fill_invalid_for_filter(arr.copy(), valid.copy())
    assert np.allclose(native, fallback, rtol=0.0, atol=1e-5)
    reversed_input = arr[:, ::-1]
    assert np.allclose(
        native[:, ::-1],
        surface._fill_invalid_for_filter(reversed_input, valid[:, ::-1]),
        rtol=0.0,
        atol=1e-5,
    )


# --- Stereo 3D: heightfield normals and eye warp --------------

@pytest.mark.parametrize("relief", [0.4, 1.2])
def test_heightfield_normals_match_fallback(monkeypatch, relief):
    from core import stereo_3d_export
    rng = _rng()
    z = rng.uniform(0.0, 1.0, (16, 22)).astype(np.float32)
    native = stereo_3d_export.compute_heightfield_normals(z, relief)
    _disable_native(monkeypatch)
    fallback = stereo_3d_export.compute_heightfield_normals(z, relief)
    for a, b in zip(native, fallback):
        assert a.dtype == b.dtype == np.float32
        assert np.allclose(a, b, rtol=0.0, atol=1e-5)


@pytest.mark.parametrize("sep", [0.02, 0.06])
def test_stereo_views_match_fallback(monkeypatch, sep):
    from core import stereo_3d_export
    rng = _rng()
    img = rng.integers(0, 256, (23, 31, 3), dtype=np.uint8)
    depth = rng.uniform(0.0, 1.0, (23, 31)).astype(np.float32)
    native = stereo_3d_export.synthesize_stereo_views(img, depth, separation=sep, convergence=0.55)
    _disable_native(monkeypatch)
    fallback = stereo_3d_export.synthesize_stereo_views(img, depth, separation=sep, convergence=0.55)
    assert np.array_equal(native[0], fallback[0])
    assert np.array_equal(native[1], fallback[1])


# --- Timeseries: compose and to_bgr8 -----------------------------

@pytest.mark.parametrize("layout", ["side_by_side", "top_bottom", "wipe", "raw_only", "fused_only"])
@pytest.mark.parametrize("swap", [False, True])
def test_timeseries_compose_matches_fallback(monkeypatch, layout, swap):
    from core import _timeseries_render
    rng = _rng()
    raw = rng.integers(0, 256, (28, 36, 3), dtype=np.uint8)
    fused = rng.integers(0, 256, (28, 36, 3), dtype=np.uint8)
    if layout == "raw_only":
        fused = None
    elif layout == "fused_only":
        raw = None
    native = _timeseries_render.compose(layout, raw, fused, split=0.37, swap_sides=swap)
    _disable_native(monkeypatch)
    fallback = _timeseries_render.compose(layout, raw, fused, split=0.37, swap_sides=swap)
    assert np.array_equal(native, fallback)


@pytest.mark.parametrize("dtype", [np.uint8, np.uint16])
@pytest.mark.parametrize("shape", [(17, 23), (17, 23, 1), (17, 23, 3), (17, 23, 4)])
def test_timeseries_to_bgr8_native_matches_fallback(dtype, shape):
    import core._native as native_mod
    from core import _timeseries_scan
    rng = _rng()
    arr = rng.integers(0, 65536 if dtype == np.uint16 else 256, shape, dtype=dtype)
    fallback = _timeseries_scan.to_bgr8(arr)
    out = np.empty((shape[0], shape[1], 3), dtype=np.uint8)
    mod = native_mod.load_native()
    assert mod.of_timeseries_to_bgr8(arr, out, 0) == 0
    assert np.array_equal(out, fallback)


# --- Pyramid pool and coarsest selection ------------------

@pytest.mark.parametrize("dtype", [np.uint16, np.float32])
@pytest.mark.parametrize("shape,out_shape", [((7, 9), (4, 5)), ((8, 10), (4, 5)), ((7, 9), (3, 4))])
def test_pyramid_pool_weight_2x2_matches_fallback(monkeypatch, dtype, shape, out_shape):
    from fusion_methods import _openfocus_pyramid as pyr
    rng = _rng()
    prev = (rng.integers(0, 65536, shape, dtype=np.uint16) if dtype == np.uint16
            else rng.random(shape, dtype=np.float32))
    native = pyr._pool_weight_2x2(prev, np.empty(out_shape, dtype=np.float32))
    _disable_native(monkeypatch)
    fallback = pyr._pool_weight_2x2(prev, np.empty(out_shape, dtype=np.float32))
    assert np.array_equal(native, fallback)


@pytest.mark.parametrize("dtype", [np.uint16, np.float32])
@pytest.mark.parametrize("first", [True, False])
def test_pyramid_select_coarsest_matches_fallback(monkeypatch, dtype, first):
    from fusion_methods import _openfocus_pyramid as pyr
    rng = _rng()
    shape = (8, 10)
    out_shape = (4, 5)
    fine = rng.integers(0, 65536, shape, dtype=np.uint16) if dtype == np.uint16 else rng.random(shape, dtype=np.float32)
    coarse = rng.random((*out_shape, 3), dtype=np.float32)
    coarsest = rng.random((*out_shape, 3), dtype=np.float32)
    coarsest_w = rng.random(out_shape, dtype=np.float32)
    if not first:
        fine = np.full(shape, 32000, dtype=dtype)  # tie path; strict > must not overwrite
        coarsest_w = rng.random(out_shape, dtype=np.float32)
    native_coarsest, native_w = coarsest.copy(), coarsest_w.copy()
    fallback_coarsest, fallback_w = coarsest.copy(), coarsest_w.copy()
    pyr._select_coarsest(coarse, fine, native_coarsest, native_w, first)
    _disable_native(monkeypatch)
    pyr._select_coarsest(coarse, fine, fallback_coarsest, fallback_w, first)
    assert np.array_equal(native_coarsest, fallback_coarsest)
    assert np.array_equal(native_w, fallback_w)


# --- Exposure normalization and matched strip ------------

@pytest.mark.parametrize("dtype", [np.uint8, np.uint16])
@pytest.mark.parametrize("shape", [(17, 23), (17, 23, 1), (17, 23, 3), (17, 23, 4)])
def test_exposure_matched_strip_matches_fallback(monkeypatch, dtype, shape):
    from core import _source_frame_exposure
    rng = _rng()
    peak = 65535.0 if dtype == np.uint16 else 255.0
    strip = rng.integers(0, 65536 if dtype == np.uint16 else 256, shape, dtype=dtype)
    gain = 0.62 if len(shape) == 2 or (len(shape) == 3 and shape[2] == 1) else (0.37, 0.81, 1.23)
    native = _source_frame_exposure._matched_strip(strip, gain)
    destination = np.empty_like(strip)
    native_out = _source_frame_exposure._matched_strip(strip, gain, out=destination)
    assert native_out is destination and np.array_equal(native_out, native)
    _disable_native(monkeypatch)
    fallback = _source_frame_exposure._matched_strip(strip, gain)
    assert np.array_equal(native, fallback)
    if shape[-1] == 4:
        assert np.array_equal(native[..., 3], strip[..., 3])


@pytest.mark.parametrize("shape", [(17, 23), (17, 23, 1), (17, 23, 2), (17, 23, 3), (17, 23, 4)])
@pytest.mark.parametrize("gain", [0.37, 1.37, 2.9])
def test_exposure_matched_strip_float32_matches_fallback(monkeypatch, shape, gain):
    from core import _source_frame_exposure
    rng = _rng(shape[-1] * 17 + int(gain * 10))
    strip = rng.uniform(-40.0, 420.0, shape).astype(np.float32)
    if len(shape) == 3 and shape[-1] == 4:
        strip[..., 3] = rng.uniform(-10.0, 300.0, shape[:2]).astype(np.float32)
    native = _source_frame_exposure._matched_strip(strip, gain)
    destination = np.empty_like(strip)
    native_out = _source_frame_exposure._matched_strip(strip, gain, out=destination)
    assert native_out is destination and np.array_equal(native_out, native)
    _disable_native(monkeypatch)
    fallback = _source_frame_exposure._matched_strip(strip, gain)
    assert np.array_equal(native, fallback)
    if len(shape) == 3 and shape[-1] == 4:
        assert np.array_equal(native[..., 3], strip[..., 3])


@pytest.mark.parametrize("dtype,shape", [
    (np.uint16, (260, 37, 3)), (np.uint8, (130, 7, 4)), (np.float32, (260, 37, 3)),
])
def test_exposure_matched_gain_bands_match_fallback(monkeypatch, dtype, shape):
    from core import _source_frame_exposure
    rng = _rng(91 + shape[1])
    if dtype == np.float32:
        image = rng.uniform(-10.0, 300.0, shape).astype(dtype)
    else:
        image = rng.integers(0, np.iinfo(dtype).max + 1, shape, dtype=dtype)
    if shape[-1] == 4:
        image[..., 3] = rng.integers(0, np.iinfo(dtype).max + 1, shape[:2], dtype=dtype)
    assert not _source_frame_exposure._uses_exposure_table(shape, dtype)
    job = _source_frame_exposure._ExposureGain(1.23, 50.0, None, False)
    native = job._apply(image, None)
    _disable_native(monkeypatch)
    fallback = job._apply(image, None)
    assert np.array_equal(native, fallback)
    if shape[-1] == 4:
        assert np.array_equal(native[..., 3], image[..., 3])


def test_exposure_matched_strip_layouts_and_cancel_bands(monkeypatch):
    from core import _source_frame_exposure, source_frames
    from core.registration import RegistrationCancelled
    rng = _rng(1234)
    base = rng.integers(0, 65536, (37, 53, 3), dtype=np.uint16)
    destination = np.empty_like(base)
    assert _source_frame_exposure._matched_strip(base, 1.23, out=destination) is destination
    with monkeypatch.context() as patch:
        _disable_native(patch)
        assert np.array_equal(destination, _source_frame_exposure._matched_strip(base, 1.23))

    strided = base[:, ::-1]
    native = _source_frame_exposure._matched_strip(strided, 1.23)
    with monkeypatch.context() as patch:
        _disable_native(patch)
        fallback = _source_frame_exposure._matched_strip(strided, 1.23)
    assert np.array_equal(native, fallback)

    padded = np.empty((37, 53, 6), dtype=np.uint16)
    view = padded[:, :, :3]
    _source_frame_exposure._matched_strip(base, 1.23, out=view)
    np.testing.assert_array_equal(view, destination)

    checks = []

    def cancelled():
        checks.append(None)
        return len(checks) > 1

    job = _source_frame_exposure._ExposureGain(1.23, 50.0, cancelled, False)
    image = np.zeros((260, 37, 3), dtype=np.uint16)
    with pytest.raises(RegistrationCancelled):
        job._apply(image, cancelled)
    assert len(checks) > 1


@pytest.mark.parametrize("dtype", [np.uint8, np.uint16, np.float32])
@pytest.mark.parametrize("gain", [(0.41, 0.93, 1.07), 0.62])
def test_exposure_normalize_frame_matches_fallback(monkeypatch, dtype, gain):
    from core import _source_frame_exposure
    rng = _rng()
    peak = 65535.0 if dtype == np.uint16 else 255.0
    img = rng.uniform(0.0, peak, (15, 21, 3)).astype(dtype)
    native = _source_frame_exposure._normalize_frame(img, should_cancel=lambda: False, gain=gain)
    _disable_native(monkeypatch)
    fallback = _source_frame_exposure._normalize_frame(img, should_cancel=lambda: False, gain=gain)
    assert native.dtype == fallback.dtype == np.float32
    if dtype == np.float32:
        assert np.allclose(native, fallback, rtol=0.0, atol=1e-4)
    else:
        assert np.array_equal(native, fallback)


# --- Live preview: Weber response ---------------------------------------------

@pytest.mark.parametrize("dtype", [np.uint8, np.uint16])
def test_live_preview_weber_response_matches_fallback(monkeypatch, dtype):
    from core._live_preview_helpers import weber_laplacian_response
    rng = _rng()
    peak = 256 if dtype == np.uint8 else 65536
    gray = rng.integers(0, peak, (37, 53), dtype=dtype)
    expected = rng.integers(0, peak, (37, 53), dtype=dtype)
    native = weber_laplacian_response(gray, expected)
    assert native.dtype == np.uint8
    _disable_native(monkeypatch)
    fallback = weber_laplacian_response(gray, expected)
    assert np.array_equal(native, fallback)


def test_live_preview_weber_response_ties_and_strided_match_fallback(monkeypatch):
    from core._live_preview_helpers import weber_laplacian_response
    rng = _rng()
    # Every uint8 pair covers exact half-way rounding ties across denominators.
    gray = np.repeat(np.arange(256, dtype=np.uint8)[None, :], 256, axis=0)
    expected = np.repeat(np.arange(256, dtype=np.uint8)[:, None], 256, axis=1)
    native = weber_laplacian_response(gray, expected)
    g16 = rng.integers(0, 65536, (41, 58), dtype=np.uint16)[:, ::-2]
    e16 = rng.integers(0, 65536, (41, 58), dtype=np.uint16)[::-1, ::-2]
    assert not g16.flags.c_contiguous and not e16.flags.c_contiguous
    native16 = weber_laplacian_response(g16, e16)
    _disable_native(monkeypatch)
    assert np.array_equal(native, weber_laplacian_response(gray, expected))
    assert np.array_equal(native16, weber_laplacian_response(g16, e16))


# --- Live preview: half-resolution detail energy -----------------------------

@pytest.mark.parametrize("shape", [(1, 1), (1, 7), (7, 1), (2, 3), (37, 53), (64, 65)])
def test_live_preview_detail_energy_half_matches_fallback(monkeypatch, shape):
    from core.live_preview import _detail_energy_half
    rng = _rng()
    gray = rng.integers(0, 256, shape, dtype=np.uint8)
    native = _detail_energy_half(gray)
    assert native.dtype == np.uint16
    _disable_native(monkeypatch)
    fallback = _detail_energy_half(gray)
    assert np.array_equal(native, fallback)


def test_live_preview_detail_energy_half_plane_and_strided_match(monkeypatch):
    import core._native as native_mod
    from core.live_preview import _detail_energy_half
    rng = _rng()
    gray = rng.integers(0, 256, (65, 129), dtype=np.uint8)[:, ::-1]
    assert not gray.flags.c_contiguous
    h, w = gray.shape
    hh, hw = max(1, h // 2), max(1, w // 2)
    y0, x0 = np.arange(hh) * 2, np.arange(hw) * 2
    y1, x1 = np.minimum(y0 + 1, h - 1), np.minimum(x0 + 1, w - 1)
    gf = gray.astype(np.float32)
    samples = (gf[y0[:, None], x0[None, :]], gf[y0[:, None], x1[None, :]],
               gf[y1[:, None], x0[None, :]], gf[y1[:, None], x1[None, :]])
    mean = sum(samples) * np.float32(0.25)
    expected_energy = sum(np.abs(v - mean) / (np.maximum(v, mean) + np.float32(25.5))
                          for v in samples) * np.float32(0.25)
    energy = np.empty((hh, hw), np.float32)
    native_mod.load_native().of_lp_detail_energy_half(gray, energy)
    assert np.array_equal(energy, expected_energy)
    native = _detail_energy_half(gray)
    _disable_native(monkeypatch)
    assert np.array_equal(native, _detail_energy_half(gray))


# --- Edge cases: invalid args and non-contiguous fallback --------------------

def test_direct_kernel_invalid_arguments_raise():
    import core._native as native_mod
    mod = native_mod.load_native()
    assert mod is not None
    with pytest.raises((ValueError, RuntimeError)):
        mod.of_colormap_colorize(
            np.zeros((8, 9), np.float32),
            np.zeros((10, 3), np.uint8),
            np.empty((8, 9, 3), np.uint8),
        )
    with pytest.raises((ValueError, RuntimeError)):
        mod.of_mosaic_seam_dp(np.zeros((4, 4), np.float64), np.empty(4, np.int32))
    with pytest.raises((ValueError, RuntimeError)):
        mod.of_timeseries_to_bgr8(np.zeros((4, 4, 2), np.uint8), np.empty((4, 4, 3), np.uint8))


def test_non_contiguous_inputs_fall_back_safely(monkeypatch):
    from utils import dust_map, colormap
    from utils.output_sharpen import sharpen_output
    from core import stereo_3d_export
    rng = _rng()
    base = rng.integers(0, 256, (24, 32, 3), dtype=np.uint8)
    strided = base[:, ::-1]  # reversed channel view is non-contiguous
    assert not strided.flags.c_contiguous
    gain = rng.uniform(0.6, 1.4, (24, 32, 1)).astype(np.float32)
    assert dust_map.apply_flat_field(strided, gain).shape == strided.shape
    index01 = rng.uniform(0.0, 1.0, (18, 25)).astype(np.float32)[:, ::-1]
    assert colormap.colorize(index01, "turbo").shape == (*index01.shape, 3)
    sharped = sharpen_output(strided, strength=120)
    assert sharped.shape == strided.shape and sharped.dtype == strided.dtype
    depth = rng.uniform(0.0, 1.0, (23, 31)).astype(np.float32)
    left, right = stereo_3d_export.synthesize_stereo_views(strided, depth, separation=0.05)
    assert left.shape == right.shape == strided.shape


def test_depth_estimate_indices_cancellation_matches(monkeypatch):
    from core.depth_products import estimate_indices
    rng = _rng()
    index = rng.uniform(0.0, 1.0, (129, 67)).astype(np.float32)
    native = estimate_indices(index, 31, should_cancel=lambda: False)
    _disable_native(monkeypatch)
    fallback = estimate_indices(index, 31, should_cancel=lambda: False)
    assert np.array_equal(native, fallback)
    calls = iter([0])
    def cancel():
        return next(calls, 1) > 1
    assert estimate_indices(index, 31, should_cancel=cancel).shape == index.shape
