"""Unit tests for self-contained sparse linear & nonlinear solvers (utils.sparse_solvers)."""
import numpy as np
import pytest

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
