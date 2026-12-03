"""Flexible preconditioned conjugate gradients and the solver front end."""

from __future__ import annotations

import time
from dataclasses import dataclass, field
from typing import Callable

import numpy as np
import scipy.sparse as sp

Preconditioner = Callable[[np.ndarray], np.ndarray]


@dataclass
class SolveInfo:
    """Outcome of one solve."""

    iterations: int = 0
    residual: float = 0.0  # final ||r|| / ||b||
    converged: bool = False
    setup_seconds: float = 0.0
    solve_seconds: float = 0.0
    backend: str = ""
    levels: list[int] = field(default_factory=list)
    history: list[float] = field(default_factory=list)


def flexible_pcg(
    K: sp.spmatrix,
    b: np.ndarray,
    M: Preconditioner | None = None,
    tol: float = 1e-8,
    max_iterations: int = 20000,
) -> tuple[np.ndarray, SolveInfo]:
    """Preconditioned CG with the Polak-Ribiere coefficient, from ``x0 = 0``.

    ``beta_k = z_{k+1} . (r_{k+1} - r_k) / (z_k . r_k)`` equals the usual coefficient for a fixed preconditioner
    and keeps CG robust when the preconditioner varies slightly between applications, as the K-cycle does. The
    iteration stops when ``||r_k|| / ||b|| < tol``.
    """
    info = SolveInfo()
    n = b.size
    x = np.zeros(n)
    bn = float(np.linalg.norm(b))
    if bn == 0.0:
        info.converged = True
        return x, info
    if M is None:
        M = lambda r: r  # noqa: E731
    r = b.copy()
    z = M(r)
    p = z.copy()
    rz = float(r @ z)
    for it in range(1, max_iterations + 1):
        Ap = K @ p
        pAp = float(p @ Ap)
        if not pAp > 0.0:
            break
        alpha = rz / pAp
        x += alpha * p
        r -= alpha * Ap
        info.iterations = it
        info.residual = float(np.linalg.norm(r)) / bn
        info.history.append(info.residual)
        if info.residual < tol:
            info.converged = True
            break
        z = M(r)
        rz_new = float(r @ z)
        rz_old = float((r + alpha * Ap) @ z)  # r_old . z_new, with r_old = r + alpha K p
        beta = (rz_new - rz_old) / rz
        rz = rz_new
        p = z + beta * p
    return x, info


def solve(
    K: sp.spmatrix,
    b: np.ndarray,
    coords: np.ndarray | None = None,
    backend: str = "kcycle",
    theta: float = 0.0,
    tol: float = 1e-8,
    max_iterations: int = 20000,
    preconditioner=None,
) -> tuple[np.ndarray, SolveInfo]:
    """Solve ``K x = b`` by flexible PCG.

    backend
        ``"kcycle"``: the paper's aggregation multigrid with the K-cycle (:class:`AggregationAMG`, needs ``coords``);
        ``"vcycle"``: the same hierarchy with the scaled V-cycle; ``"pyamg"``: PyAMG smoothed aggregation (optional
        dependency); ``"jacobi"``: diagonal scaling.
    preconditioner
        A preconditioner built earlier for the same ``K`` (reused for several right-hand sides).
    """
    t0 = time.perf_counter()
    levels: list[int] = []
    if preconditioner is not None:
        M = preconditioner
    else:
        if backend in ("kcycle", "vcycle") and coords is None:
            raise ValueError("the aggregation multigrid needs the grid coordinates of the unknowns")
        M = make_preconditioner(K, coords, backend, theta)
    if hasattr(M, "level_sizes"):
        levels = M.level_sizes()
    t1 = time.perf_counter()
    x, info = flexible_pcg(K, b, M, tol=tol, max_iterations=max_iterations)
    info.setup_seconds = t1 - t0 if preconditioner is None else 0.0
    info.solve_seconds = time.perf_counter() - t1
    info.backend, info.levels = backend, levels
    return x, info


def make_preconditioner(K: sp.spmatrix, coords: np.ndarray | None, backend: str = "kcycle", theta: float = 0.0):
    """Build the preconditioner of :func:`solve` once, for several right-hand sides."""
    from .amg import AggregationAMG, pyamg_preconditioner

    if backend in ("kcycle", "vcycle"):
        return AggregationAMG(K, coords, theta=theta, kcycle=backend == "kcycle")
    if backend == "pyamg":
        return pyamg_preconditioner(K)
    if backend == "jacobi":
        d = K.diagonal()
        inv = np.where(d > 0.0, 1.0 / np.where(d > 0.0, d, 1.0), 0.0)
        return lambda r: inv * r
    raise ValueError(f"unknown backend {backend!r}")
