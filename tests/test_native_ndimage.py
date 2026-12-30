"""Parity tests for native C++17 ndimage filters (utils.ndimage)."""
import numpy as np
import pytest

from utils import ndimage


def _ref_median_nearest(arr: np.ndarray, ksize: int) -> np.ndarray:
    """Reference implementation using pure-NumPy sliding window (exact scipy mode='nearest')."""
    return ndimage._median_filter_numpy(arr, ksize)


@pytest.mark.parametrize("dtype", [np.uint8, np.uint16, np.int32, np.int64, np.float32, np.float64])
@pytest.mark.parametrize("ksize", [1, 2, 3, 5, 7])
@pytest.mark.parametrize("shape", [(1, 1), (1, 9), (9, 1), (7, 11), (65, 97)])
def test_median_filter_nearest_matches_reference(dtype, ksize, shape):
    rng = np.random.default_rng(12345 + ksize)
    if np.issubdtype(dtype, np.floating):
        arr = rng.uniform(-50.0, 50.0, size=shape).astype(dtype)
    elif dtype == np.uint8:
        arr = rng.integers(0, 256, size=shape, dtype=dtype)
    elif dtype == np.uint16:
        arr = rng.integers(0, 65536, size=shape, dtype=dtype)
    else:
        arr = rng.integers(-1000, 1000, size=shape, dtype=dtype)

    got = ndimage.median_filter_nearest(arr, ksize)
    expected = _ref_median_nearest(arr, ksize)
    assert got.dtype == arr.dtype
    assert got.shape == arr.shape
    np.testing.assert_array_equal(got, expected)

    # Also verify strided (non-contiguous) input matches bit-for-bit.
    if shape[0] > 2 and shape[1] > 2:
        sub = arr[::-1, ::2]
        np.testing.assert_array_equal(
            ndimage.median_filter_nearest(sub, ksize),
            _ref_median_nearest(sub, ksize),
        )


def test_median_filter_nearest_handles_nans_and_large_multithreaded():
    rng = np.random.default_rng(99)
    arr = rng.uniform(0.0, 1.0, size=(200, 200)).astype(np.float32)
    arr[10, 10] = np.nan
    arr[0, 0] = np.nan
    got = ndimage.median_filter_nearest(arr, 5, num_threads=4)
    got_st = ndimage.median_filter_nearest(arr, 5, num_threads=1)
    np.testing.assert_array_equal(got, got_st)
    assert np.isfinite(got[10, 10])


@pytest.mark.parametrize("dtype", [np.float32, np.float64])
@pytest.mark.parametrize("shape", [(1, 1), (1, 7), (7, 1), (13, 19), (200, 220)])
def test_maximum_filter_3x3_reflect_matches_reference(dtype, shape):
    rng = np.random.default_rng(777)
    arr = rng.uniform(-10.0, 10.0, size=shape).astype(dtype)
    padded = np.pad(arr, ((1, 1), (1, 1)), mode="edge")
    hmax = np.maximum(np.maximum(padded[:, :-2], padded[:, 1:-1]), padded[:, 2:])
    expected = np.maximum(np.maximum(hmax[:-2], hmax[1:-1]), hmax[2:]).astype(dtype)

    got = ndimage.maximum_filter_3x3_reflect(arr)
    assert got.dtype == arr.dtype
    np.testing.assert_array_equal(got, expected)


def _ref_convolve_2d(arr: np.ndarray, weights: np.ndarray, mode: str) -> np.ndarray:
    kernel = np.asarray(weights, dtype=np.float64)[::-1, ::-1]
    kh, kw = kernel.shape
    py0, px0 = kh >> 1, kw >> 1
    py1, px1 = kh - 1 - py0, kw - 1 - px0
    pad_mode = {"nearest": "edge", "reflect": "symmetric", "mirror": "reflect", "constant": "constant"}[mode]
    padded = np.pad(arr.astype(np.float64, copy=False), ((py0, py1), (px0, px1)), mode=pad_mode)
    win = np.lib.stride_tricks.sliding_window_view(padded, (kh, kw))
    return np.einsum("ijkl,kl->ij", win, kernel).astype(arr.dtype, copy=False)


@pytest.mark.parametrize("mode", ["nearest", "reflect", "mirror", "constant"])
@pytest.mark.parametrize("dtype", [np.uint8, np.uint16, np.float32, np.float64])
@pytest.mark.parametrize("kshape", [(1, 1), (3, 3), (2, 2), (4, 5), (5, 2)])
@pytest.mark.parametrize("shape", [(1, 1), (3, 7), (17, 19), (33, 65)])
def test_convolve_2d_matches_reference(mode, dtype, kshape, shape):
    rng = np.random.default_rng(2024 + sum(kshape) + sum(shape))
    if dtype == np.uint8:
        arr = rng.integers(0, 256, size=shape, dtype=dtype)
    elif dtype == np.uint16:
        arr = rng.integers(0, 65536, size=shape, dtype=dtype)
    else:
        arr = rng.uniform(-20.0, 20.0, size=shape).astype(dtype)
    if np.issubdtype(dtype, np.integer):
        weights = rng.uniform(0.0, 1.0, size=kshape)
        weights /= weights.sum()
    else:
        weights = rng.normal(0.0, 0.5, size=kshape)

    got = ndimage.convolve_2d(arr, weights, mode=mode)
    expected = _ref_convolve_2d(arr, weights, mode)
    assert got.dtype == arr.dtype
    assert got.shape == arr.shape
    if np.issubdtype(dtype, np.integer):
        assert int(np.max(np.abs(got.astype(np.int64) - expected.astype(np.int64)))) <= 1
    elif dtype == np.float32:
        np.testing.assert_allclose(got, expected, rtol=1e-5, atol=1e-5)
    else:
        np.testing.assert_allclose(got, expected, rtol=1e-12, atol=1e-12)


@pytest.mark.parametrize("mode", ["nearest", "reflect", "mirror", "constant"])
@pytest.mark.parametrize("dtype", [np.uint8, np.uint16])
def test_convolve_2d_exact_binary_weights_integer(mode, dtype):
    rng = np.random.default_rng(77)
    arr = rng.integers(0, 200, size=(17, 19), dtype=dtype)
    weights = np.array([[0.0625, 0.125, 0.0625],
                        [0.125,  0.25,  0.125],
                        [0.0625, 0.125, 0.0625]], dtype=np.float64)
    np.testing.assert_array_equal(
        ndimage.convolve_2d(arr, weights, mode=mode),
        _ref_convolve_2d(arr, weights, mode),
    )
