"""Aggregation multigrid with a K-cycle, the preconditioner of the paper.

Hierarchy
---------
Level by level, the unknowns are grouped into aggregates:

* candidate blocks are the ``2 x 2 x 2`` groups of grid coordinates ``(i // 2, j // 2, k // 2)``; unknowns without
  grid coordinates (floating conductors) are singletons on every level;
* with a strength threshold ``theta > 0`` (Vanek et al 1996), unknowns i and j of one block are strongly connected
  if ``|k_ij| >= theta sqrt(k_ii k_jj)``, and each connected component of the strong graph inside a block is one
  aggregate. If a level would then shrink by less than a factor 2, it and all coarser levels use plain blocks.
  ``theta = 0`` gives plain ``2 x 2 x 2`` aggregation, the setting of the paper's closed-form runs (Table 4);
* coarsening stops when a level has at most ``coarsest`` unknowns or shrinks by less than 10 %.

Prolongation P is piecewise constant (the aggregate indicator), restriction is P^T, and the coarse operator is the
Galerkin product ``K_c = P^T K P``.

Cycle
-----
Damped Jacobi smoothing (``omega = 0.67``, two sweeps before and two after the coarse correction, starting from
zero), a dense Cholesky solve on the coarsest level (diagonal shift ``1e-12 max k_ii``) and, on intermediate levels,
Notay's K-cycle (Notay and Vassilevski 2008): the coarse system is solved approximately by at most two steps of
flexible CG preconditioned by the cycle of the next level. Where the next level is treated by one plain cycle
(including the coarsest level), the prolonged correction is scaled by 1.6 (over-correction, Notay 2010). With
``kcycle=False`` every level uses that scaled V-cycle.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import scipy.linalg as sla
import scipy.sparse as sp
from scipy.sparse.csgraph import connected_components


@dataclass
class _Level:
    K: sp.csr_matrix
    inv_diag: np.ndarray
    agg: np.ndarray | None = None  # aggregate of every unknown on the next level
    n_coarse: int = 0


def _block_keys(coords: np.ndarray) -> np.ndarray:
    """Sort keys: block ``(i>>1, j>>1, k>>1)`` packed in 63 bits; singletons after every block, each unique."""
    n = coords.shape[0]
    key = np.empty(n, dtype=np.uint64)
    single = coords[:, 0] < 0
    c = (coords[~single] >> 1).astype(np.uint64)
    key[~single] = (c[:, 0] << np.uint64(42)) | (c[:, 1] << np.uint64(21)) | c[:, 2]
    key[single] = np.uint64(np.iinfo(np.uint64).max) - np.nonzero(single)[0].astype(np.uint64)
    return key


def aggregate(coords: np.ndarray, K: sp.csr_matrix | None = None, theta: float = 0.0):
    """Aggregates of one level.

    Returns ``(agg, coarse_coords)``: the aggregate number of every unknown (aggregates numbered in block order) and
    the grid coordinates of the aggregates on the next level (``-1`` rows for singletons).
    """
    n = coords.shape[0]
    key = _block_keys(coords)
    order = np.lexsort((np.arange(n), key))  # by key, ties by index
    skey = key[order]
    newblock = np.ones(n, dtype=bool)
    newblock[1:] = skey[1:] != skey[:-1]
    block_sorted = np.cumsum(newblock) - 1
    block = np.empty(n, dtype=np.int64)
    block[order] = block_sorted
    if theta > 0.0 and K is not None:
        Kc = K.tocoo()
        d = K.diagonal()
        i, j, v = Kc.row, Kc.col, Kc.data
        strong = (i != j) & (block[i] == block[j]) & (np.abs(v) >= theta * np.sqrt(np.abs(d[i] * d[j])))
        S = sp.csr_matrix((np.ones(int(strong.sum())), (i[strong], j[strong])), shape=(n, n))
        _, comp = connected_components(S, directed=False)
        # Number components in the order of their first member in the block-sorted sequence.
        comp_sorted = comp[order]
        _, first = np.unique(comp_sorted, return_index=True)
        rank = np.empty(comp.max() + 1, dtype=np.int64)
        rank[np.unique(comp_sorted)] = np.argsort(np.argsort(first))
        agg = rank[comp]
    else:
        agg = block
    na = int(agg.max()) + 1 if n else 0
    first_member = np.full(na, n, dtype=np.int64)
    np.minimum.at(first_member, agg, np.arange(n))
    cc = coords[first_member].copy()
    ok = cc[:, 0] >= 0
    cc[ok] >>= 1
    return agg, cc


def _inv_diag(K: sp.csr_matrix) -> np.ndarray:
    d = K.diagonal()
    out = np.zeros_like(d)
    np.divide(1.0, d, out=out, where=d > 0.0)
    return out


class AggregationAMG:
    """Aggregation multigrid preconditioner (see the module docstring).

    Parameters
    ----------
    K
        Symmetric positive (semi)definite matrix, CSR.
    coords
        ``(n, 3)`` integer grid coordinates of the unknowns, ``-1`` rows for unknowns without coordinates.
    theta
        Strength threshold; 0 for plain ``2 x 2 x 2`` aggregation (paper, Table 4), 0.03 for the anatomical runs.
    kcycle
        Use the K-cycle on intermediate levels (default) or a scaled V-cycle.
    """

    def __init__(
        self,
        K: sp.csr_matrix,
        coords: np.ndarray,
        theta: float = 0.0,
        kcycle: bool = True,
        coarsest: int = 1500,
        max_levels: int = 25,
        omega: float = 0.67,
        pre_smooth: int = 2,
        post_smooth: int = 2,
        coarse_scale: float = 1.6,
        kcycle_tol: float = 0.25,
    ) -> None:
        if coords.shape[0] != K.shape[0]:
            raise ValueError("one coordinate row per unknown")
        self.kcycle, self.omega = kcycle, omega
        self.pre, self.post, self.coarse_scale, self.kcycle_tol = pre_smooth, post_smooth, coarse_scale, kcycle_tol
        K = sp.csr_matrix(K)
        self.levels: list[_Level] = [_Level(K, _inv_diag(K))]
        th = theta
        while self.levels[-1].K.shape[0] > coarsest and len(self.levels) < max_levels:
            F = self.levels[-1].K
            n = F.shape[0]
            agg, cc = aggregate(coords, F, th)
            na = int(agg.max()) + 1
            if th > 0.0 and 2 * na > n:
                th = 0.0
                agg, cc = aggregate(coords, F, th)
                na = int(agg.max()) + 1
            if na * 10 > n * 9:
                break
            P = sp.csr_matrix((np.ones(n), (np.arange(n), agg)), shape=(n, na))
            Kc = (P.T @ F @ P).tocsr()
            Kc.sum_duplicates()
            Kc.sort_indices()
            self.levels[-1].agg, self.levels[-1].n_coarse = agg, na
            self.levels.append(_Level(Kc, _inv_diag(Kc)))
            coords = cc
        # Dense Cholesky of the coarsest level with a tiny shift (insulated, singular parts).
        Kc = self.levels[-1].K.toarray()
        dmax = float(np.max(np.diag(Kc))) if Kc.size else 0.0
        Kc[np.diag_indices_from(Kc)] += 1e-12 * dmax
        try:
            self._chol = sla.cho_factor(Kc, lower=True, check_finite=False)
            self._pinv = None
        except np.linalg.LinAlgError:
            self._chol = None
            self._pinv = np.linalg.pinv(Kc, hermitian=True)

    # -- information ----------------------------------------------------------------------------------------------

    @property
    def num_levels(self) -> int:
        return len(self.levels)

    def level_sizes(self) -> list[int]:
        return [L.K.shape[0] for L in self.levels]

    def operator_complexity(self) -> float:
        return sum(L.K.nnz for L in self.levels) / self.levels[0].K.nnz

    # -- cycle ----------------------------------------------------------------------------------------------------

    def _coarsest(self, b: np.ndarray) -> np.ndarray:
        if self._chol is not None:
            return sla.cho_solve(self._chol, b, check_finite=False)
        return self._pinv @ b

    def _smooth(self, L: _Level, x: np.ndarray, b: np.ndarray, sweeps: int) -> np.ndarray:
        for _ in range(sweeps):
            x = x + self.omega * L.inv_diag * (b - L.K @ x)
        return x

    def cycle(self, level: int, b: np.ndarray) -> np.ndarray:
        """One multigrid cycle for ``K_level x = b`` from ``x = 0``."""
        if level == len(self.levels) - 1:
            return self._coarsest(b)
        L = self.levels[level]
        x = self._smooth(L, np.zeros_like(b), b, self.pre)
        r = b - L.K @ x
        bc = np.bincount(L.agg, weights=r, minlength=L.n_coarse)  # P^T r
        if self.kcycle and level + 2 < len(self.levels):
            xc, scale = self._kcycle(level + 1, bc), 1.0
        else:
            xc, scale = self.cycle(level + 1, bc), self.coarse_scale
        x = x + scale * xc[L.agg]  # P xc
        return self._smooth(L, x, b, self.post)

    def _kcycle(self, level: int, r0: np.ndarray) -> np.ndarray:
        """At most two flexible-CG steps on level ``level``, preconditioned by its cycle (Notay and Vassilevski 2008)."""
        K = self.levels[level].K
        v1 = self.cycle(level, r0)
        w1 = K @ v1
        rho1 = float(v1 @ w1)
        if not rho1 > 0.0:
            return np.zeros_like(r0)
        c1 = float(v1 @ r0) / rho1
        r1 = r0 - c1 * w1
        if np.linalg.norm(r1) <= self.kcycle_tol * np.linalg.norm(r0):
            return c1 * v1
        v2 = self.cycle(level, r1)
        w2 = K @ v2
        gamma, beta, alpha2 = float(v2 @ w1), float(v2 @ w2), float(v2 @ r1)
        rho2 = beta - gamma * gamma / rho1
        if not rho2 > 0.0:
            return c1 * v1
        return (c1 - gamma * alpha2 / (rho1 * rho2)) * v1 + (alpha2 / rho2) * v2

    def __call__(self, r: np.ndarray) -> np.ndarray:
        """Apply the preconditioner: ``z = M r``."""
        return self.cycle(0, np.asarray(r, dtype=float))


def pyamg_preconditioner(K: sp.csr_matrix, **kwargs):
    """PyAMG smoothed-aggregation V-cycle as an alternative preconditioner (requires the optional ``pyamg``).

    It gives the same fields to the solver tolerance but not the paper's iteration counts.
    """
    try:
        import pyamg
    except ImportError as exc:  # pragma: no cover - optional dependency
        raise ImportError("the 'pyamg' backend needs the optional package pyamg (pip install pyamg)") from exc
    ml = pyamg.smoothed_aggregation_solver(sp.csr_matrix(K), symmetry="hermitian", **kwargs)
    M = ml.aspreconditioner(cycle="V")
    return lambda r: M @ r
