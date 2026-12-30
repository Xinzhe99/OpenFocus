"""Parity and allocation checks for the native add_offsets kernel."""
import numpy as np
import pytest

from core import _background_smooth as smooth
from core import _native


def _require_kernel():
    kernel = _native.misc_kernel("background_add_offsets")
    if kernel is None:
        pytest.skip("requires the native background_add_offsets kernel")
    return kernel


def _inputs(shape, small_shape, real_shape):
    height, width = shape
    small_h, small_w = small_shape
    real_h, real_w = real_shape
    rng = np.random.default_rng(height * 131 + width * 17 + real_h * 7 + real_w)
    return (
        rng.uniform(0, 255, (height, width, 3)).astype(np.float32),
        rng.uniform(0, 255, (small_h, small_w, 3)).astype(np.float32),
        rng.uniform(-25, 25, (small_h, small_w, 3)).astype(np.float32),
        rng.uniform(-25, 25, (real_h, real_w, 3)).astype(np.float32),
        rng.uniform(0, 255, (small_h, small_w, 3)).astype(np.float32),
        rng.uniform(-0.5, 1.5, (height, width)).astype(np.float32),
        rng.uniform(0.2, 2.0, (height, width)).astype(np.float32),
        rng.uniform(0.5, 2.0, (height, width)).astype(np.float32),
    )


@pytest.mark.parametrize(("shape", "small_shape", "real_shape"), [
    ((23, 31), (7, 11), (9, 13)),
    ((24, 32), (6, 8), (8, 10)),
    ((17, 19), (5, 7), (9, 5)),
    ((18, 22), (6, 9), (6, 8)),
])
def test_native_matches_python_fallback(monkeypatch, shape, small_shape, real_shape):
    _require_kernel()
    args = _inputs(shape, small_shape, real_shape)
    expected = None
    with monkeypatch.context() as patch:
        patch.setattr(smooth._native, "misc_kernel", lambda name: None)
        expected = smooth.add_offsets(*args)
    actual = smooth.add_offsets(*args)
    assert actual.dtype == np.float32
    assert actual.shape == (shape[0], shape[1], 3)
    # ARM rounds the resizes differently: up to 0.0007 of 255 levels in larger pictures.
    np.testing.assert_allclose(actual, expected, atol=1e-3, rtol=0)


def test_native_path_avoids_full_resolution_intermediates(monkeypatch):
    _require_kernel()
    height, width = 65, 97
    args = _inputs((height, width), (17, 25), (41, 49))
    original_empty = np.empty
    empties = []

    def guarded_empty(shape, *args, **kwargs):
        empties.append(tuple(shape))
        return original_empty(shape, *args, **kwargs)

    original_resize = smooth.cv2.resize

    def guarded_resize(src, dsize, *args, **kwargs):
        if isinstance(dsize, (tuple, list)) and len(dsize) == 2:
            assert int(dsize[0]) * int(dsize[1]) < height * width, "full-resolution resize allocated"
        return original_resize(src, dsize, *args, **kwargs)

    monkeypatch.setattr(smooth.np, "empty", guarded_empty)
    monkeypatch.setattr(smooth.cv2, "resize", guarded_resize)
    out = smooth.add_offsets(*args)
    assert out.shape == (height, width, 3)
    assert empties == [(height, width, 3)]


def _peel_inputs(shape):
    height, width = shape
    rng = np.random.default_rng(height * 131 + width * 17 + 5)
    yy, xx = np.mgrid[0:height, 0:width]
    mask = (rng.random((height, width)) < 0.58) & ((xx + 2 * yy) % 7 != 0)
    known = (rng.random((height, width)) < 0.34) | ((xx - 1) ** 2 + (yy - 1) ** 2 < max(1, min(height, width) // 3) ** 2)
    mask[0, ::2] = True
    mask[-1, 1::3] = False
    known[0, 1::3] = True
    known[-1, ::2] = False
    return mask, known


@pytest.mark.parametrize("depth", [0, 1, 2, 3, 7, 20])
@pytest.mark.parametrize("shape", [(1, 1), (2, 2), (9, 11), (23, 31), (37, 29)])
def test_native_background_peel_matches_python(monkeypatch, shape, depth):
    if _native.misc_kernel("background_peel") is None:
        pytest.skip("requires the native background_peel kernel")
    mask, known = _peel_inputs(shape)
    with monkeypatch.context() as patch:
        patch.setattr(smooth._native, "misc_kernel", lambda name: None)
        expected = smooth._peel(mask, known, depth)
    actual = smooth._peel(mask, known, depth)
    assert actual.dtype == np.bool_
    np.testing.assert_array_equal(actual, expected)
