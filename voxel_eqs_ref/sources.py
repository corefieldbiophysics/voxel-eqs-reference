"""Sources of the electro-quasi-static problem.

* Induced fields of coils, ``E0 = -(dI/dt) A`` with ``A`` the magnetic vector potential per ampere of the drive
  (magneto-quasi-static limit: the body's own currents do not change A). They enter the face equations as the
  electromotive force (emf) along each face, ``emf_ab = integral of E0 from the centre of a to the centre of b``,
  evaluated by Simpson's rule.
* Current dipoles (EEG-type sources): a dipole ``p`` at a voxel centre is represented by currents ``+-p_alpha/(2h)``
  injected into the two neighbours of that voxel along each axis alpha.

A vector potential is a callable ``A(x, y, z) -> (Ax, Ay, Az)`` on broadcastable coordinate arrays (metres), in
T m per ampere.
"""

from __future__ import annotations

from typing import Callable, Sequence

import numpy as np

from .grid import VoxelGrid

MU0_OVER_4PI = 1e-7
VectorPotential = Callable[[np.ndarray, np.ndarray, np.ndarray], tuple[np.ndarray, np.ndarray, np.ndarray]]


def uniform_field_potential(B: Sequence[float], r0: Sequence[float] = (0.0, 0.0, 0.0)) -> VectorPotential:
    """Vector potential of a uniform flux density ``B`` (T per ampere): ``A = B x (r - r0) / 2``."""
    bx, by, bz = map(float, B)

    def A(x, y, z):
        dx, dy, dz = x - r0[0], y - r0[1], z - r0[2]
        return 0.5 * (by * dz - bz * dy), 0.5 * (bz * dx - bx * dz), 0.5 * (bx * dy - by * dx)

    return A


def magnetic_dipole_potential(m: Sequence[float], r0: Sequence[float]) -> VectorPotential:
    """Vector potential of a magnetic dipole ``m`` (A m^2 per ampere) at ``r0``: ``mu0/(4 pi) m x (r - r0)/|r - r0|^3``."""
    mx, my, mz = map(float, m)

    def A(x, y, z):
        dx, dy, dz = x - r0[0], y - r0[1], z - r0[2]
        f = MU0_OVER_4PI / np.sqrt(dx * dx + dy * dy + dz * dz) ** 3
        return f * (my * dz - mz * dy), f * (mz * dx - mx * dz), f * (mx * dy - my * dx)

    return A


def wire_polyline_potential(points: Sequence[Sequence[float]]) -> VectorPotential:
    """Vector potential of a thin wire along a polyline, per ampere.

    Each straight segment from ``p1`` to ``p2`` (length ``l``, direction ``u``) contributes
    ``mu0/(4 pi) u ln[(R1 + R2 + l) / (R1 + R2 - l)]`` with ``R1, R2`` the distances to its end points.
    """
    pts = np.asarray(points, dtype=float)
    if pts.ndim != 2 or pts.shape[0] < 2 or pts.shape[1] != 3:
        raise ValueError("need at least two 3-D points")

    def A(x, y, z):
        out = [np.zeros(np.broadcast(x, y, z).shape) for _ in range(3)]
        for p1, p2 in zip(pts[:-1], pts[1:]):
            dvec = p2 - p1
            ln = float(np.linalg.norm(dvec))
            if ln == 0.0:
                continue
            r1 = np.sqrt((x - p1[0]) ** 2 + (y - p1[1]) ** 2 + (z - p1[2]) ** 2)
            r2 = np.sqrt((x - p2[0]) ** 2 + (y - p2[1]) ** 2 + (z - p2[2]) ** 2)
            den = r1 + r2 - ln
            with np.errstate(divide="ignore", invalid="ignore"):
                f = np.where(den > 1e-12 * ln, MU0_OVER_4PI / ln * np.log((r1 + r2 + ln) / den), 0.0)
            for a in range(3):
                out[a] = out[a] + f * dvec[a]
        return out[0], out[1], out[2]

    return A


def simpson_emf(grid: VoxelGrid, A: VectorPotential, dIdt: float, where: np.ndarray | None = None) -> np.ndarray:
    """Face emfs of ``E0 = -(dI/dt) A`` by Simpson's rule.

    ``emf[a][i, j, k]`` is the emf along the segment from the centre ``r_a`` of voxel (i, j, k) to the centre
    ``r_b = r_a + h e_alpha`` of its +alpha neighbour::

        emf_ab = -(dI/dt) (h / 6) [A_alpha(r_a) + 4 A_alpha(r_a + h e_alpha / 2) + A_alpha(r_b)].

    ``where`` (boolean, ``grid.shape``) restricts the result to faces with at least one marked voxel (the faces that
    can carry current); other entries, and the last plane of each axis, are zero. Returns shape ``(3, *grid.shape)``.
    """
    h = grid.h
    x, y, z = grid.centres()
    Ac = A(x, y, z)
    emf = np.zeros((3,) + grid.shape)
    for a in range(3):
        mid = [x, y, z]
        mid[a] = mid[a] + 0.5 * h
        Am = A(mid[0], mid[1], mid[2])[a]
        Ca = np.broadcast_to(Ac[a], grid.shape)
        Am = np.broadcast_to(Am, grid.shape)
        lo = [slice(None)] * 3
        hi = [slice(None)] * 3
        lo[a] = slice(0, -1)
        hi[a] = slice(1, None)
        lo, hi = tuple(lo), tuple(hi)
        emf[a][lo] = -dIdt * (Ca[lo] + 4.0 * Am[lo] + Ca[hi]) * h / 6.0
        if where is not None:
            need = np.zeros(grid.shape, dtype=bool)
            need[lo] = where[lo] | where[hi]
            emf[a][~need] = 0.0
    return emf


def uniform_emf(grid: VoxelGrid, E0: Sequence[float]) -> np.ndarray:
    """Face emfs of a uniform applied field ``E0`` (V/m): ``emf_ab = E0_alpha h`` on every face."""
    emf = np.zeros((3,) + grid.shape)
    for a in range(3):
        last = [slice(None)] * 3
        last[a] = slice(0, -1)
        emf[a][tuple(last)] = float(E0[a]) * grid.h
    return emf


def primary_field(grid: VoxelGrid, A: VectorPotential, dIdt: float) -> np.ndarray:
    """``E0 = -(dI/dt) A`` at every voxel centre, shape ``(*grid.shape, 3)``."""
    x, y, z = grid.centres()
    Ax, Ay, Az = A(x, y, z)
    return -dIdt * np.stack([np.broadcast_to(c, grid.shape) for c in (Ax, Ay, Az)], axis=-1)


def current_dipole(grid: VoxelGrid, r: Sequence[float], p: Sequence[float], current: np.ndarray | None = None):
    """Add a current dipole ``p`` (A m) at the centre of the voxel nearest to ``r``.

    Along each axis alpha the currents ``+p_alpha / (2h)`` and ``-p_alpha / (2h)`` are injected into the + and -
    neighbours of that voxel. Returns ``(current, (i, j, k))`` with ``current`` of ``grid.shape`` (A per voxel).
    """
    if current is None:
        current = np.zeros(grid.shape)
    ijk = grid.nearest_voxel(r)
    for a in range(3):
        if ijk[a] < 1 or ijk[a] + 1 >= grid.shape[a]:
            raise ValueError("the dipole must lie at least one voxel inside the grid")
    for a in range(3):
        lo, hi = list(ijk), list(ijk)
        lo[a] -= 1
        hi[a] += 1
        cur = float(p[a]) / (2.0 * grid.h)
        current[tuple(hi)] += cur
        current[tuple(lo)] -= cur
    return current, ijk
