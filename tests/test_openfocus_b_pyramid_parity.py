"""Parity regression for the native OpenFocus B pyramid session band buffers."""
import numpy as np
import pytest

from core._native import native_available
from fusion_methods.openfocus_bc import openfocus_b_impl


@pytest.mark.parametrize("dtype", [np.uint8, np.uint16], ids=["8bit", "16bit"])
def test_native_pyramid_session_matches_across_thread_bands(dtype):
    if not native_available():
        pytest.skip("native extension is not built")
    rng = np.random.default_rng(23)
    high = np.iinfo(dtype).max + 1
    frames = [rng.integers(0, high, (260, 300, 3), dtype=dtype) for _ in range(3)]

    single = openfocus_b_impl(frames, use_gpu=False, thread_count=1)
    parallel = openfocus_b_impl(frames, use_gpu=False, thread_count=4)

    assert parallel.shape == single.shape
    assert parallel.dtype == single.dtype
    np.testing.assert_array_equal(parallel, single)
