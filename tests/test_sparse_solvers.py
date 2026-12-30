"""Unit tests for self-contained sparse linear & nonlinear solvers (utils.sparse_solvers)."""
import numpy as np
import pytest

from core import _native
from utils.sparse_solvers import (
    LinearOperator,
    coo_matrix,
    diags,
    least_squares_bounded,
    lsmr,
    lsqr,
    vstack,
)


def test_sparse_matrix_operations_match_dense():
    rng = np.random.default_rng(7)
    rows = np.array([0, 0, 1, 2, 2, 3, 3], dtype=np.intp)
    cols = np.array([0, 2, 1, 0, 2, 1, 2], dtype=np.intp)
    vals = rng.normal(size=len(rows))
    A = coo_matrix((vals, (rows, cols)), shape=(4, 3))
    D = A.toarray()
    v = rng.normal(size=3)
    u = rng.normal(size=4)
    np.testing.assert_allclose(A @ v, D @ v, atol=1e-12)
    np.testing.assert_allclose(A.T @ u, D.T @ u, atol=1e-12)
    scale = np.array([[2.0], [0.5], [-1.0], [3.0]])
    np.testing.assert_allclose(A.multiply(scale).toarray(), D * scale, atol=1e-12)
    reg = diags(np.array([1.0, 2.0, 3.0]))
    stacked = vstack((A, reg))
    np.testing.assert_allclose(stacked.toarray(), np.vstack((D, np.diag([1.0, 2.0, 3.0]))), atol=1e-12)
    np.testing.assert_allclose((A.T @ A).toarray(), D.T @ D, atol=1e-12)


@pytest.mark.parametrize("solver", [lsqr, lsmr])
def test_lsqr_and_lsmr_match_numpy_lstsq(solver):
    rng = np.random.default_rng(42)
    m, n = 40, 12
    D = rng.normal(size=(m, n))
    D[np.abs(D) < 0.8] = 0.0
    D += np.vstack((np.eye(n), np.zeros((m - n, n))))
    x_true = rng.normal(size=n)
    b = D @ x_true + 1e-3 * rng.normal(size=m)
    r, c = np.nonzero(D)
    S = coo_matrix((D[r, c], (r, c)), shape=(m, n))
    op = LinearOperator(S.shape, matvec=lambda v: S @ v, rmatvec=lambda u: S.T @ u)
    res = solver(op, b, atol=1e-12, btol=1e-12)
    ref = np.linalg.lstsq(D, b, rcond=None)[0]
    assert res[1] in (0, 1, 2, 4, 5)
    np.testing.assert_allclose(res[0], ref, atol=1e-8)


@pytest.mark.parametrize("loss", ["linear", "soft_l1", "huber", "cauchy"])
def test_least_squares_bounded_converges_with_bounds_and_sparsity(loss):
    target = np.array([1.5, -2.0, 0.25, 3.0])

    def fun(x):
        return np.array([
            x[0] - target[0],
            2.0 * (x[1] - target[1]),
            (x[2] - target[2]) + 0.1 * (x[0] - target[0]),
            x[3] - target[3],
            x[0] * x[0] - target[0] * target[0],
        ])

    sparsity = np.array([
        [1, 0, 0, 0],
        [0, 1, 0, 0],
        [1, 0, 1, 0],
        [0, 0, 0, 1],
        [1, 0, 0, 0],
    ], dtype=bool)
    lb = np.array([-5.0, -1.0, -5.0, -5.0])  # clamps x[1] at -1.0
    ub = np.array([5.0, 5.0, 5.0, 2.0])      # clamps x[3] at 2.0
    res = least_squares_bounded(
        fun, np.zeros(4), bounds=(lb, ub), jac_sparsity=sparsity, loss=loss, f_scale=1.0,
    )
    assert res.success
    np.testing.assert_allclose(res.x, np.array([1.5, -1.0, 0.25, 2.0]), atol=1e-5)
    jtj = (res.jac.T @ res.jac).toarray()
    assert jtj.shape == (4, 4)
    assert np.all(np.linalg.eigvalsh(jtj) > 0)


def _require_native_lsqr():
    kernel = _native.misc_kernel("of_sparse_lsqr_f64")
    if kernel is None:
        if _native.native_available():
            pytest.fail("native extension is built but sparse_lsqr_f64 is unavailable")
        pytest.skip("native extension is not built")
    return kernel


def _lsqr_case(case):
    rng = np.random.default_rng(123)
    if case == "overdetermined":
        m, n, damp = 30, 9, 0.0
    elif case == "underdetermined":
        m, n, damp = 8, 24, 0.0
    elif case == "damped":
        m, n, damp = 25, 11, 0.1
    elif case == "zero_rhs":
        m, n, damp = 12, 7, 0.0
    elif case == "empty":
        m, n, damp = 6, 4, 0.0
    else:
        raise AssertionError(case)
    if case == "empty":
        empty = np.empty(0, dtype=np.intp)
        A = coo_matrix((np.empty(0, dtype=np.float64), (empty, empty)), shape=(m, n))
    else:
        D = rng.normal(size=(m, n))
        D[np.abs(D) < 0.4] = 0.0
        D[:min(m, n), :min(m, n)] += np.eye(min(m, n))
        rows, cols = np.nonzero(D)
        A = coo_matrix((D[rows, cols], (rows, cols)), shape=(m, n))
    if case == "zero_rhs":
        b = np.zeros(m, dtype=np.float64)
    else:
        b = rng.normal(size=m)
    return A, b, damp


@pytest.mark.parametrize("case", ["overdetermined", "underdetermined", "damped", "zero_rhs", "empty"])
def test_lsqr_native_matches_fallback(monkeypatch, case):
    _require_native_lsqr()
    A, b, damp = _lsqr_case(case)
    tol = 1e-9      # far from what the last two steps reach, so rounding cannot add a step
    native = lsqr(A, b, damp=damp, atol=tol, btol=tol)
    with monkeypatch.context() as mp:
        mp.setattr(_native, "misc_kernel", lambda name: None)
        fallback = lsqr(A, b, damp=damp, atol=tol, btol=tol)
    assert native[1] == fallback[1]
    assert native[2] == fallback[2]
    np.testing.assert_allclose(native[0], fallback[0], rtol=1e-10, atol=1e-10)
    np.testing.assert_allclose((native[3], native[4], native[8]),
                               (fallback[3], fallback[4], fallback[8]),
                               rtol=1e-10, atol=1e-11)
    # Below the stop limit, arnorm is only rounding and differs from one processor to the next.
    np.testing.assert_allclose(native[7], fallback[7], rtol=1e-10,
                               atol=max(1e-11, tol * fallback[5] * fallback[4]))
    est_rtol = 5e-2 if damp > 0 else 1e-10
    np.testing.assert_allclose((native[5], native[6]), (fallback[5], fallback[6]),
                               rtol=est_rtol, atol=1e-12)
    np.testing.assert_allclose(native[9], fallback[9], atol=0.0)


@pytest.mark.parametrize("native", [True, False])
@pytest.mark.parametrize("case", ["overdetermined", "underdetermined", "damped"])
def test_lsqr_reports_the_residuals_of_its_solution(monkeypatch, case, native):
    if native:
        _require_native_lsqr()
    else:
        monkeypatch.setattr(_native, "misc_kernel", lambda name: None)
    A, b, damp = _lsqr_case(case)
    result = lsqr(A, b, damp=damp, atol=1e-12, btol=1e-12)
    residual, size = np.linalg.norm(b - A @ result[0]), np.linalg.norm(result[0])
    np.testing.assert_allclose((result[3], result[4], result[8]),
                               (residual, np.hypot(residual, damp * size), size), rtol=1e-9, atol=1e-9)


def test_sparse_lsqr_native_rejects_out_of_bounds_indices():
    kernel = _require_native_lsqr()
    rows = np.array([0, 2], dtype=np.int64)
    cols = np.array([0, 1], dtype=np.int64)
    data = np.array([1.0, 2.0], dtype=np.float64)
    b = np.zeros(2, dtype=np.float64)
    x_out = np.zeros(2, dtype=np.float64)
    with pytest.raises(ValueError):
        kernel(rows, cols, data, 2, 2, b, 0.0, 1e-8, 1e-8, 1e8, 10, x_out)
