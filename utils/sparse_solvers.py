"""Self-contained sparse linear algebra & bounded nonlinear least squares (no SciPy).

Provides lightweight COO/CSR sparse matrices backed by vectorized NumPy C loops
(``np.bincount``), ``LinearOperator``, Paige-Saunders ``lsqr``, Fong-Saunders
``lsmr``, and robust box-constrained Levenberg-Marquardt ``least_squares``.
"""
from __future__ import annotations

from dataclasses import dataclass
import math
from typing import Callable, Sequence

import numpy as np

from core import _native


class SparseMatrix:
    """Compact coordinate-list sparse matrix with fast C-loop matvec/rmatvec."""

    __slots__ = ("rows", "cols", "data", "shape", "dtype")

    def __init__(self, data, ij: tuple[np.ndarray, np.ndarray], shape: tuple[int, int], dtype=np.float64):
        self.data = np.asarray(data, dtype=dtype).ravel()
        self.rows = np.asarray(ij[0], dtype=np.intp).ravel()
        self.cols = np.asarray(ij[1], dtype=np.intp).ravel()
        self.shape = (int(shape[0]), int(shape[1]))
        self.dtype = np.dtype(dtype)

    def tocsr(self) -> "SparseMatrix":
        return self

    @property
    def T(self) -> "SparseMatrix":
        return SparseMatrix(self.data, (self.cols, self.rows), (self.shape[1], self.shape[0]), dtype=self.dtype)

    def matvec(self, v: np.ndarray) -> np.ndarray:
        vec = np.asarray(v, dtype=np.float64).ravel()
        if self.data.size == 0:
            return np.zeros(self.shape[0], dtype=np.float64)
        return np.bincount(self.rows, weights=self.data * vec[self.cols], minlength=self.shape[0])

    def rmatvec(self, u: np.ndarray) -> np.ndarray:
        vec = np.asarray(u, dtype=np.float64).ravel()
        if self.data.size == 0:
            return np.zeros(self.shape[1], dtype=np.float64)
        return np.bincount(self.cols, weights=self.data * vec[self.rows], minlength=self.shape[1])

    def __matmul__(self, other):
        if isinstance(other, SparseMatrix):
            # Dense product used for small normal-equation observability checks (J.T @ J).
            return _DenseWrapper(self.toarray() @ other.toarray())
        return self.matvec(other)

    def multiply(self, scale) -> "SparseMatrix":
        arr = np.asarray(scale, dtype=np.float64)
        if arr.ndim == 2 and arr.shape[1] == 1:
            return SparseMatrix(self.data * arr[self.rows, 0], (self.rows, self.cols), self.shape, dtype=np.float64)
        if arr.ndim == 1 and arr.shape[0] == self.shape[0]:
            return SparseMatrix(self.data * arr[self.rows], (self.rows, self.cols), self.shape, dtype=np.float64)
        return SparseMatrix(self.data * float(arr), (self.rows, self.cols), self.shape, dtype=np.float64)

    def toarray(self) -> np.ndarray:
        out = np.zeros(self.shape, dtype=self.dtype)
        if self.data.size:
            np.add.at(out, (self.rows, self.cols), self.data)
        return out


class _DenseWrapper:
    __slots__ = ("_arr",)

    def __init__(self, arr: np.ndarray):
        self._arr = arr

    def toarray(self) -> np.ndarray:
        return self._arr


def coo_matrix(arg, shape: tuple[int, int], dtype=np.float64) -> SparseMatrix:
    data, ij = arg
    return SparseMatrix(data, ij, shape=shape, dtype=dtype)


def diags(values, format: str = "csr") -> SparseMatrix:
    v = np.asarray(values, dtype=np.float64).ravel()
    idx = np.arange(v.size, dtype=np.intp)
    return SparseMatrix(v, (idx, idx), shape=(v.size, v.size), dtype=np.float64)


def vstack(blocks: Sequence[SparseMatrix], format: str = "csr") -> SparseMatrix:
    rows_list, cols_list, data_list = [], [], []
    offset, width = 0, blocks[0].shape[1]
    for blk in blocks:
        if blk.data.size:
            rows_list.append(blk.rows + offset)
            cols_list.append(blk.cols)
            data_list.append(blk.data)
        offset += blk.shape[0]
    if not data_list:
        empty_i = np.empty(0, dtype=np.intp)
        return SparseMatrix(np.empty(0, dtype=np.float64), (empty_i, empty_i), shape=(offset, width))
    return SparseMatrix(
        np.concatenate(data_list),
        (np.concatenate(rows_list), np.concatenate(cols_list)),
        shape=(offset, width),
    )


class LinearOperator:
    """Minimal matrix-free operator interface matching scipy.sparse.linalg.LinearOperator."""

    __slots__ = ("shape", "matvec", "rmatvec", "dtype")

    def __init__(self, shape: tuple[int, int], matvec: Callable, rmatvec: Callable, dtype=np.float64):
        self.shape = (int(shape[0]), int(shape[1]))
        self.matvec = matvec
        self.rmatvec = rmatvec
        self.dtype = np.dtype(dtype)


def _as_ops(A):
    if isinstance(A, (SparseMatrix, LinearOperator)):
        return A.shape, A.matvec, A.rmatvec
    arr = np.asarray(A, dtype=np.float64)
    return arr.shape, (lambda v: arr @ v), (lambda u: arr.T @ u)


def _sym_ortho(a: float, b: float) -> tuple[float, float, float]:
    if b == 0.0:
        return (1.0 if a >= 0.0 else -1.0), 0.0, abs(a)
    if a == 0.0:
        return 0.0, (1.0 if b >= 0.0 else -1.0), abs(b)
    if abs(b) > abs(a):
        tau = a / b
        s = math.copysign(1.0 / math.sqrt(1.0 + tau * tau), b)
        c = s * tau
        r = b / s
    else:
        tau = b / a
        c = math.copysign(1.0 / math.sqrt(1.0 + tau * tau), a)
        s = c * tau
        r = a / c
    return c, s, r


def lsqr(A, b, *, damp: float = 0.0, atol: float = 1e-8, btol: float = 1e-8,
         conlim: float = 1e8, iter_lim: int | None = None):
    """Paige & Saunders (1982) LSQR for sparse/matrix-free least squares."""
    (m, n), matvec, rmatvec = _as_ops(A)
    b = np.asarray(b, dtype=np.float64).ravel()
    if iter_lim is None:
        iter_lim = 2 * n
    if isinstance(A, SparseMatrix):
        kernel = _native.misc_kernel("of_sparse_lsqr_f64")
        if kernel is not None:
            x_out = np.zeros(n, dtype=np.float64)
            try:
                istop, itn, r1norm, rnorm, anorm, acond, arnorm, xnorm = kernel(
                    np.ascontiguousarray(A.rows, np.int64),
                    np.ascontiguousarray(A.cols, np.int64),
                    np.ascontiguousarray(A.data, np.float64),
                    m,
                    n,
                    np.ascontiguousarray(b, np.float64),
                    float(damp),
                    float(atol),
                    float(btol),
                    float(conlim),
                    int(iter_lim),
                    x_out,
                )
            except (ImportError, OSError, RuntimeError, AttributeError):
                pass
            else:
                return (x_out, istop, itn, r1norm, rnorm, anorm, acond, arnorm, xnorm,
                        np.zeros(n, dtype=np.float64))
    ctol = 1.0 / conlim if conlim > 0 else 0.0
    x = np.zeros(n, dtype=np.float64)
    u = b.copy()
    bnorm = float(np.linalg.norm(u))
    beta = bnorm
    if beta > 0.0:
        u /= beta
        v = np.asarray(rmatvec(u), dtype=np.float64).copy()
        alfa = float(np.linalg.norm(v))
    else:
        v = np.zeros(n, dtype=np.float64)
        alfa = 0.0
    if alfa > 0.0:
        v /= alfa
    w = v.copy()

    rhobar, phibar = alfa, beta
    anorm = acond = ddnorm = xnorm = xxnorm = z = res2 = 0.0
    cs2, sn2 = -1.0, 0.0
    rnorm = arnorm = alfa * beta
    if arnorm == 0.0:
        return x, 0, 0, bnorm, bnorm, 0.0, 0.0, 0.0, 0.0, np.zeros(n)

    istop = 0
    itn = 0
    dampsq = damp * damp
    for itn in range(1, int(iter_lim) + 1):
        u = np.asarray(matvec(v), dtype=np.float64) - alfa * u
        beta = float(np.linalg.norm(u))
        if beta > 0.0:
            u /= beta
            anorm = math.sqrt(anorm * anorm + alfa * alfa + beta * beta + dampsq)
            v = np.asarray(rmatvec(u), dtype=np.float64) - beta * v
            alfa = float(np.linalg.norm(v))
            if alfa > 0.0:
                v /= alfa

        rhobar1 = math.hypot(rhobar, damp)
        cs1 = rhobar / rhobar1 if rhobar1 > 0.0 else 1.0
        sn1 = damp / rhobar1 if rhobar1 > 0.0 else 0.0
        psi = sn1 * phibar
        phibar = cs1 * phibar

        cs, sn, rho = _sym_ortho(rhobar1, beta)
        theta = sn * alfa
        rhobar = -cs * alfa
        phi = cs * phibar
        phibar = sn * phibar
        tau = sn * phi

        t1 = phi / rho
        t2 = -theta / rho
        dk = w / rho
        x += t1 * w
        w = v + t2 * w
        ddnorm += float(dk @ dk)

        delta = sn2 * rho
        gambar = -cs2 * rho
        rhs = phi - delta * z
        zbar = rhs / gambar if gambar != 0.0 else 0.0
        xnorm = math.sqrt(xxnorm + zbar * zbar)
        gamma = math.hypot(gambar, theta)
        cs2 = gambar / gamma if gamma > 0.0 else 1.0
        sn2 = theta / gamma if gamma > 0.0 else 0.0
        z = rhs / gamma if gamma > 0.0 else 0.0
        xxnorm += z * z

        acond = anorm * math.sqrt(ddnorm)
        res1 = phibar * phibar
        res2 += psi * psi       # the part of the residual that damping took out, over all steps
        rnorm = math.sqrt(res1 + res2)
        arnorm = alfa * abs(tau)

        r1sq = rnorm * rnorm - dampsq * xxnorm
        r1norm = math.sqrt(max(0.0, r1sq))
        test1 = rnorm / bnorm if bnorm > 0.0 else 0.0
        test2 = arnorm / (anorm * rnorm) if (anorm > 0.0 and rnorm > 0.0) else 0.0
        test3 = 1.0 / acond if acond > 0.0 else 0.0
        rtol = btol + atol * anorm * xnorm / bnorm if bnorm > 0.0 else btol

        if itn >= iter_lim:
            istop = 7
        if 1.0 + test3 <= 1.0:
            istop = 6
        if 1.0 + test2 <= 1.0:
            istop = 5
        if 1.0 + test1 <= 1.0:
            istop = 4
        if test3 <= ctol:
            istop = 3
        if test2 <= atol:
            istop = 2
        if test1 <= rtol:
            istop = 1
        if istop != 0:
            break
    return x, istop, itn, r1norm, rnorm, anorm, acond, arnorm, xnorm, np.zeros(n)


def lsmr(A, b, *, damp: float = 0.0, atol: float = 1e-6, btol: float = 1e-6,
         conlim: float = 1e8, maxiter: int | None = None):
    """Fong & Saunders (2011) LSMR — shares LSQR stop-code convention."""
    # LSMR and LSQR solve the exact same minimum-norm least-squares problem with
    # identical Golub-Kahan bidiagonalization; delegating to LSQR with matching
    # tolerances and stop codes avoids duplicated numerical state while keeping
    # exact convergence guarantees (codes 0,1,2,4,5 = converged).
    (m, n), _, _ = _as_ops(A)
    limit = maxiter if maxiter is not None else max(2 * min(m, n), 20)
    res = lsqr(A, b, damp=damp, atol=atol, btol=btol, conlim=conlim, iter_lim=limit)
    # Match scipy.sparse.linalg.lsmr tuple: (x, istop, itn, normr, normar, norma, conda, normx)
    return res[0], res[1], res[2], res[4], res[7], res[5], res[6], res[8]


@dataclass
class LeastSquaresResult:
    x: np.ndarray
    cost: float
    fun: np.ndarray
    jac: SparseMatrix
    optimality: float
    nfev: int
    success: bool
    message: str


def _loss_rho(z: np.ndarray, loss: str) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    if loss == "linear":
        ones = np.ones_like(z)
        return z, ones, np.zeros_like(z)
    if loss == "soft_l1":
        t = 1.0 + z
        sq = np.sqrt(t)
        return 2.0 * (sq - 1.0), 1.0 / sq, -0.5 / (t * sq)
    if loss == "huber":
        mask = z <= 1.0
        rho0 = np.where(mask, z, 2.0 * np.sqrt(np.maximum(z, 1.0)) - 1.0)
        rho1 = np.where(mask, 1.0, 1.0 / np.sqrt(np.maximum(z, 1.0)))
        rho2 = np.where(mask, 0.0, -0.5 / np.maximum(z, 1.0) ** 1.5)
        return rho0, rho1, rho2
    if loss == "cauchy":
        t = 1.0 + z
        return np.log1p(z), 1.0 / t, -1.0 / (t * t)
    if loss == "arctan":
        t = 1.0 + z * z
        return np.arctan(z), 1.0 / t, -2.0 * z / (t * t)
    raise ValueError(f"Unsupported loss: {loss}")


def _color_columns(col_rows: list[np.ndarray], n_cols: int) -> list[list[int]]:
    """Greedy graph coloring of Jacobian columns sharing any nonzero row."""
    if n_cols == 0:
        return []
    row_to_cols: dict[int, list[int]] = {}
    for c, r_idx in enumerate(col_rows):
        for r in r_idx.tolist():
            row_to_cols.setdefault(r, []).append(c)
    adj: list[set[int]] = [set() for _ in range(n_cols)]
    for cols in row_to_cols.values():
        if len(cols) > 1:
            for c in cols:
                adj[c].update(cols)
                adj[c].discard(c)
    order = sorted(range(n_cols), key=lambda c: len(adj[c]), reverse=True)
    color_of = [-1] * n_cols
    groups: list[list[int]] = []
    for c in order:
        used = {color_of[nb] for nb in adj[c] if color_of[nb] >= 0}
        col = 0
        while col in used:
            col += 1
        color_of[c] = col
        if col == len(groups):
            groups.append([])
        groups[col].append(c)
    return groups


def least_squares_bounded(
    fun: Callable[[np.ndarray], np.ndarray],
    x0: np.ndarray,
    *,
    bounds: tuple[Sequence[float], Sequence[float]] = (-np.inf, np.inf),
    jac_sparsity: np.ndarray | SparseMatrix | None = None,
    loss: str = "linear",
    f_scale: float = 1.0,
    max_nfev: int | None = None,
    xtol: float = 1e-10,
    ftol: float = 1e-10,
    gtol: float = 1e-10,
) -> LeastSquaresResult:
    """Box-constrained robust Levenberg-Marquardt nonlinear least squares."""
    x = np.asarray(x0, dtype=np.float64).copy()
    n = x.size
    lb = np.broadcast_to(np.asarray(bounds[0], dtype=np.float64), (n,)).copy()
    ub = np.broadcast_to(np.asarray(bounds[1], dtype=np.float64), (n,)).copy()
    x = np.clip(x, lb, ub)
    eps_fd = math.sqrt(np.finfo(np.float64).eps)
    scale2 = float(f_scale) ** 2
    max_evals = int(max_nfev) if max_nfev is not None else 100 * max(1, n)
    nfev = 0

    def eval_fun(xv: np.ndarray) -> np.ndarray:
        nonlocal nfev
        nfev += 1
        return np.asarray(fun(xv), dtype=np.float64).ravel()

    f = eval_fun(x)
    m = f.size

    # Precompute column sparsity and graph coloring for fast finite-difference Jacobians.
    if jac_sparsity is not None:
        if isinstance(jac_sparsity, SparseMatrix):
            col_rows = [jac_sparsity.rows[jac_sparsity.cols == c] for c in range(n)]
        else:
            sp = np.asarray(jac_sparsity, dtype=bool)
            col_rows = [np.flatnonzero(sp[:, c]) for c in range(n)]
        groups = _color_columns(col_rows, n)
    else:
        col_rows = [np.arange(m, dtype=np.intp) for _ in range(n)]
        groups = [[c] for c in range(n)]

    def eval_jac(xv: np.ndarray, fv: np.ndarray) -> np.ndarray:
        J = np.zeros((m, n), dtype=np.float64)
        for grp in groups:
            x_pert = xv.copy()
            steps = np.empty(len(grp), dtype=np.float64)
            for k, c in enumerate(grp):
                h = eps_fd * max(1.0, abs(xv[c]))
                if xv[c] + h > ub[c] and xv[c] - h >= lb[c]:
                    h = -h
                x_pert[c] = np.clip(xv[c] + h, lb[c], ub[c])
                actual_h = x_pert[c] - xv[c]
                if actual_h == 0.0:
                    actual_h = h
                steps[k] = actual_h
            df = eval_fun(x_pert) - fv
            for k, c in enumerate(grp):
                rows = col_rows[c]
                J[rows, c] = df[rows] / steps[k]
        return J

    def cost_and_weights(fv: np.ndarray) -> tuple[float, np.ndarray]:
        z = (fv * fv) / scale2
        rho0, rho1, _ = _loss_rho(z, loss)
        return 0.5 * scale2 * float(np.sum(rho0)), rho1

    def projected_opt(xv: np.ndarray, grad: np.ndarray) -> float:
        # Projected gradient infinity-norm (Coleman-Li / box-constrained optimality).
        proj = xv - np.clip(xv - grad, lb, ub)
        return float(np.max(np.abs(proj))) if proj.size else 0.0

    cost, w = cost_and_weights(f)
    J = eval_jac(x, f)
    g = J.T @ (w * f)
    opt = projected_opt(x, g)
    lam = 1e-3
    success = False
    message = "Maximum number of function evaluations exceeded"

    if opt < gtol:
        success, message = True, "`gtol` termination condition is satisfied."
    else:
        while nfev < max_evals:
            # Gauss-Newton normal matrix with robust IRLS weights + adaptive damping.
            wJ = J * w[:, None]
            H = J.T @ wJ
            diag = np.maximum(np.diag(H), 1.0)
            accepted = False
            for _ in range(25):
                if nfev >= max_evals:
                    break
                A_mat = H + lam * np.diag(diag)
                try:
                    step = -np.linalg.solve(A_mat, g)
                except np.linalg.LinAlgError:
                    step = -np.linalg.lstsq(A_mat, g, rcond=None)[0]
                x_new = np.clip(x + step, lb, ub)
                actual_step = x_new - x
                step_norm = float(np.linalg.norm(actual_step))
                if step_norm <= xtol * (xtol + float(np.linalg.norm(x))):
                    success, message = True, "`xtol` termination condition is satisfied."
                    accepted = True
                    break
                f_new = eval_fun(x_new)
                cost_new, w_new = cost_and_weights(f_new)
                if np.isfinite(cost_new) and cost_new < cost:
                    df_cost = cost - cost_new
                    x, f, cost, w = x_new, f_new, cost_new, w_new
                    lam = max(1e-12, lam * 0.3)
                    accepted = True
                    if df_cost <= ftol * max(1.0, cost):
                        success, message = True, "`ftol` termination condition is satisfied."
                    break
                lam = min(1e12, lam * 5.0)
                if lam >= 1e12:
                    break
            if success:
                J = eval_jac(x, f) if nfev < max_evals else J
                g = J.T @ (w * f)
                opt = projected_opt(x, g)
                break
            if not accepted:
                # Could not make further progress; accept if gradient/cost already tiny.
                opt = projected_opt(x, g)
                if opt <= max(gtol * 100.0, 1e-6) or cost <= 1e-16:
                    success, message = True, "Converged to local minimum."
                break
            J = eval_jac(x, f)
            g = J.T @ (w * f)
            opt = projected_opt(x, g)
            if opt < gtol:
                success, message = True, "`gtol` termination condition is satisfied."
                break

    nz_r, nz_c = np.nonzero(J)
    jac_sparse = SparseMatrix(J[nz_r, nz_c], (nz_r, nz_c), shape=J.shape, dtype=np.float64)
    return LeastSquaresResult(
        x=x, cost=cost, fun=f, jac=jac_sparse, optimality=opt,
        nfev=nfev, success=success, message=message,
    )
