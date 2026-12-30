"""Parity and SciPy-import-audit tests for core.mosaic_hdr._logsumexp."""
import os
import subprocess
import sys
import warnings

import numpy as np
import pytest

from core.mosaic_hdr import _logsumexp

try:
    from scipy.special import logsumexp as scipy_logsumexp
except ImportError:
    scipy_logsumexp = None

PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
NEG_INF = -np.inf


def _rng():
    return np.random.default_rng(20261214)


def _assert_identical(got, want):
    """Exact elementwise equality, treating aligned NaN positions as equal."""
    np.testing.assert_allclose(np.asarray(got, dtype=np.float64),
                               np.asarray(want, dtype=np.float64),
                               rtol=0.0, atol=0.0, equal_nan=True)


def _parity_cases():
    rng = _rng()
    yield pytest.param(rng.normal(-5.0, 10.0, 64), None, False, id="1d-negative-mixed")
    yield pytest.param(np.array([NEG_INF, -745.0, -700.0, -0.5, 0.0, 0.5,
                                 700.0, 709.0, 710.0, 1000.0, np.inf]),
                       None, False, id="1d-extremes-plus-minus-inf")
    yield pytest.param(rng.normal(0.0, 3.0, (7, 5)), 0, False, id="2d-axis0")
    yield pytest.param(rng.normal(0.0, 3.0, (7, 5)), 1, True, id="2d-axis1-keepdims")
    yield pytest.param(rng.normal(-2.0, 8.0, (3, 4, 5)), 2, False, id="3d-axis2-call-site-shape")
    yield pytest.param(rng.normal(-2.0, 8.0, (3, 4, 5)), None, False, id="3d-axis-none")
    yield pytest.param(np.array([[NEG_INF] * 3, [1.0, 2.0, 3.0],
                                 [-700.0, 700.0, 0.0], [np.inf, NEG_INF, 2.0]]),
                       1, False, id="2d-inf-rows")
    yield pytest.param(np.array([[1.0, NEG_INF], [2.0, 3.0], [NEG_INF, NEG_INF]]),
                       0, True, id="2d-inf-columns-keepdims")
    yield pytest.param(np.full((2, 3), NEG_INF), 1, False, id="2d-all-inf-rows")
    yield pytest.param(np.array([[np.nan, 1.0], [2.0, 3.0]]), 1, False, id="2d-nan-row-propagates")
    yield pytest.param(rng.normal(0.0, 2.0, (2, 3, 4, 5)), (1, 3), False, id="4d-tuple-axes")
    yield pytest.param(np.array([[1.5, 2.5], [3.5, 4.5]], dtype=np.float32), 1, False, id="float32-axis1")
    yield pytest.param(np.array([3, 4, 5]), None, False, id="ints-promote-to-float64")


@pytest.mark.skipif(scipy_logsumexp is None, reason="scipy not installed")
@pytest.mark.parametrize("array,axis,keepdims", _parity_cases())
def test_logsumexp_matches_scipy_bit_for_bit(array, axis, keepdims):
    got = np.asarray(_logsumexp(array, axis=axis, keepdims=keepdims))
    want = np.asarray(scipy_logsumexp(array, axis=axis, keepdims=keepdims))
    assert got.dtype == want.dtype
    assert got.shape == want.shape
    _assert_identical(got, want)


def test_logsumexp_overflow_and_underflow_stay_finite():
    arrays = (np.array([710.0, 710.0, 710.0]),           # exp() would overflow
              np.array([-1080.0, -1075.0, -1070.0]),     # exp() would underflow
              np.array([1e308, 1e308]),
              -np.array([1e308, 1e308]))
    for array in arrays:
        got = _logsumexp(array)
        assert np.isfinite(got), f"unstable result for {array}"
        if scipy_logsumexp is not None:
            np.testing.assert_array_equal(got, scipy_logsumexp(array))
    np.testing.assert_allclose(float(_logsumexp(arrays[0])), 710.0 + np.log(3.0), rtol=0.0, atol=1e-12)
    np.testing.assert_allclose(float(_logsumexp(arrays[1])),
                               -1070.0 + np.log1p(np.exp(-5.0) + np.exp(-10.0)), rtol=0.0, atol=1e-12)


def test_logsumexp_all_negative_inf_slices_return_minus_inf_without_nan():
    array = np.array([[NEG_INF, NEG_INF, NEG_INF],
                      [1.0, NEG_INF, 2.0],
                      [NEG_INF, NEG_INF, NEG_INF]])
    for axis, keepdims in ((1, False), (1, True), (0, False), (None, False)):
        with warnings.catch_warnings():
            warnings.simplefilter("error")
            got = np.asarray(_logsumexp(array, axis=axis, keepdims=keepdims))
        if scipy_logsumexp is not None:
            _assert_identical(got, np.asarray(scipy_logsumexp(array, axis=axis, keepdims=keepdims)))
        assert not np.isnan(got).any()


def test_logsumexp_empty_reductions_are_safe():
    for shape, axis in (((2, 0), 0), ((0, 3), 1), ((2, 3, 0), 1), ((2, 3, 0), -1)):
        array = np.zeros(shape)
        with warnings.catch_warnings():
            warnings.simplefilter("error")
            got = np.asarray(_logsumexp(array, axis=axis))
        if scipy_logsumexp is not None:
            want = np.asarray(scipy_logsumexp(array, axis=axis))
            assert got.shape == want.shape
            np.testing.assert_array_equal(got, want)
        else:
            assert np.all(got == NEG_INF)
    assert _logsumexp(np.zeros(0)) == NEG_INF
    # scipy raises IndexError for axis=None over a >=2-D empty array; the pure
    # NumPy helper instead collapses every axis to a -inf scalar.
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        assert _logsumexp(np.zeros((2, 3, 0))) == NEG_INF
        assert _logsumexp(np.zeros((2, 3, 0)), keepdims=True).shape == (1, 1, 1)


def test_mosaic_hdr_imports_without_scipy_special():
    """A clean interpreter must be able to import the module without scipy.special."""
    script = (
        "import sys\n"
        "import numpy as np\n"
        "import core.mosaic_hdr\n"
        "left = sorted(m for m in sys.modules if m.startswith('scipy.special'))\n"
        "assert not left, 'scipy.special was imported: ' + repr(left)\n"
        "assert core.mosaic_hdr._logsumexp(np.array([0.0, 0.0])) == np.log(2.0)\n"
    )
    proc = subprocess.run([sys.executable, "-c", script], cwd=PROJECT_ROOT,
                          capture_output=True, text=True, timeout=300)
    assert proc.returncode == 0, proc.stderr


def test_hdr_exposure_weight_native_matches_numpy_with_partial_alpha():
    from types import SimpleNamespace

    import core.mosaic_hdr as hdr_mod

    native = hdr_mod._hdr_exposure_weight_native()
    if native is None:
        pytest.skip("native HDR exposure-weight kernel unavailable")
    rng = _rng()
    height, width = 37, 53
    image = rng.normal(0.25, 0.9, (height, width, 3)).astype(np.float32)
    cov = rng.uniform(0.0, 1.0, (height, width)).astype(np.float32)
    cov[::7, :] = 0.0
    cov[:, ::11] = 0.0
    cov[:4, :] = 0.0
    spec = SimpleNamespace(contrast_weight=0.7, saturation_weight=0.5,
                           exposure_weight=0.9, exposure_sigma=0.35,
                           exposure_target=0.4)
    want = hdr_mod._hdr_exposure_weight_numpy(image, cov, spec)
    got = np.empty((height, width), dtype=np.float64)
    acc = np.zeros((height, width), dtype=np.float64)
    rc = native(np.ascontiguousarray(image, dtype=np.float32),
                np.ascontiguousarray(cov, dtype=np.float32), got, acc,
                spec.contrast_weight, spec.saturation_weight,
                spec.exposure_weight, spec.exposure_sigma, spec.exposure_target)
    assert rc == 0
    np.testing.assert_allclose(got, want, rtol=1e-5, atol=1e-6)
    np.testing.assert_allclose(acc, want, rtol=1e-5, atol=1e-6)
    second = rng.normal(-0.1, 0.6, (height, width, 3)).astype(np.float32)
    cov2 = np.where(cov > 0.0, 0.5, 0.0).astype(np.float32)
    want2 = hdr_mod._hdr_exposure_weight_numpy(second, cov2, spec)
    got2 = np.empty((height, width), dtype=np.float64)
    rc2 = native(np.ascontiguousarray(second, dtype=np.float32),
                 np.ascontiguousarray(cov2, dtype=np.float32), got2, acc,
                 spec.contrast_weight, spec.saturation_weight,
                 spec.exposure_weight, spec.exposure_sigma, spec.exposure_target)
    assert rc2 == 0
    np.testing.assert_allclose(got2, want2, rtol=1e-5, atol=1e-6)
    np.testing.assert_allclose(acc, want + want2, rtol=1e-5, atol=1e-6)