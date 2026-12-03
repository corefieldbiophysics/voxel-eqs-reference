"""Conductivity on the voxel grid: staircase sampling and sub-voxel face conductances.

A conductivity is given as a function ``sigma(x, y, z)`` of broadcastable coordinate arrays (metres) returning S/m,
zero outside the body. Two discretizations are provided:

* staircase: each voxel takes the conductivity at its centre, and the face conductance between face neighbours a and
  b is the series sum of two half voxels, ``G_ab = h * 2 sigma_a sigma_b / (sigma_a + sigma_b)``;
* sub-voxel (``s`` sub-cells per voxel edge): each voxel takes the mean of ``s**3`` samples at the centres of its
  sub-cells, and every face conductance is computed by the slab rule (see :func:`subvoxel_conductances`).
"""

from __future__ import annotations

from typing import Callable

import numpy as np

from .grid import VoxelGrid

SigmaFunction = Callable[[np.ndarray, np.ndarray, np.ndarray], np.ndarray]


def _slabs(n: int, chunk: int):
    for i0 in range(0, n, chunk):
        yield slice(i0, min(n, i0 + chunk))


def sample_at_centres(grid: VoxelGrid, sigma: SigmaFunction) -> np.ndarray:
    """Staircase conductivity: ``sigma`` evaluated at every voxel centre, shape ``grid.shape``."""
    x, y, z = grid.centres()
    return np.broadcast_to(np.asarray(sigma(x, y, z), dtype=float), grid.shape).copy()


def harmonic_face_conductance(grid: VoxelGrid, sig: np.ndarray) -> list[np.ndarray]:
    """Staircase face conductances ``G_ab = 2 h sigma_a sigma_b / (sigma_a + sigma_b)`` (zero if either is zero).

    Returns three arrays of ``grid.shape``; entry ``[a][i, j, k]`` belongs to the face between voxel (i, j, k) and its
    neighbour in the +a direction (zero on the last plane of axis a).
    """
    faces = []
    for a in range(3):
        g = np.zeros(grid.shape)
        lo = [slice(None)] * 3
        hi = [slice(None)] * 3
        lo[a] = slice(0, -1)
        hi[a] = slice(1, None)
        sa, sb = sig[tuple(lo)], sig[tuple(hi)]
        s = sa + sb
        with np.errstate(invalid="ignore", divide="ignore"):
            g[tuple(lo)] = np.where(s > 0.0, 2.0 * sa * sb / s * grid.h, 0.0)
        faces.append(g)
    return faces


def subvoxel_conductances(
    grid: VoxelGrid,
    s: int,
    sigma: SigmaFunction,
    single_precision: bool = True,
    chunk: int | None = None,
) -> tuple[np.ndarray, list[np.ndarray]]:
    """Voxel conductivities and face conductances from ``s**3`` sub-cells per voxel (the slab rule).

    Sample points are the centres of the sub-cells of edge ``d = h / s``. For the face between voxel a and its
    neighbour b along axis alpha, the segment between the two centres (length h) is cut into ``s`` slabs of thickness
    ``d`` normal to alpha, ``s / 2`` in each voxel, with slab centres at ``r_a + (k + 1/2) d e_alpha``. Each slab is
    sampled at ``s x s`` points over the full ``h x h`` cross-section (offsets ``-h/2 + (p + 1/2) d``); its conductance
    is the parallel sum of its sub-cells, ``G_k = d * sum_pq sigma_kpq`` (cells of area d^2 and length d), and the face
    conductance is the series sum of the slabs, ``G_ab = 1 / sum_k (1 / G_k)``. A slab with ``G_k = 0`` closes the face.

    The rule is exact for planar layers parallel or normal to the face that lie on the sub-cell lattice, and lies
    between the series and parallel (Wiener) bounds otherwise. Only even ``s`` place no sample on the face plane; the
    paper uses ``s = 2`` (default) and ``s = 4``.

    Each voxel's conductivity is the mean of its ``s**3`` sub-cell samples, so a voxel that is only partly inside the
    body is still an unknown. The face conductances are rounded to single precision by default, as in the
    computations of the paper (relative change below 6e-8).

    Returns ``(sigma_mean, faces)`` with ``faces[a]`` laid out as in :func:`harmonic_face_conductance`. Face values
    are computed for every voxel; the assembly uses them only between two voxels with a positive mean conductivity.
    """
    if s < 1:
        raise ValueError("s must be at least 1")
    h, d = grid.h, grid.h / s
    off = -0.5 * h + (np.arange(s) + 0.5) * d  # transverse offsets of the sub-cell centres
    along = (np.arange(s) + 0.5) * d  # slab centres from the voxel centre towards the + neighbour
    mean = np.zeros(grid.shape)
    faces = [np.zeros(grid.shape) for _ in range(3)]
    yc, zc = grid.axis_centres(1), grid.axis_centres(2)
    if chunk is None:  # about 4 million samples per pass
        chunk = max(1, int(4e6 // (grid.ny * grid.nz * s**3)))
    for sl in _slabs(grid.nx, chunk):
        xc = grid.axis_centres(0)[sl]
        # Coordinates with trailing sub-sample axes: (i, j, k, p, q, t).
        X = xc[:, None, None, None, None, None]
        Y = yc[None, :, None, None, None, None]
        Z = zc[None, None, :, None, None, None]
        o0 = off[None, None, None, :, None, None]
        o1 = off[None, None, None, None, :, None]
        o2 = off[None, None, None, None, None, :]
        vals = np.asarray(sigma(X + o0, Y + o1, Z + o2), dtype=float)
        vals = np.broadcast_to(vals, (len(xc), grid.ny, grid.nz, s, s, s))
        mean[sl] = vals.reshape(len(xc), grid.ny, grid.nz, -1).sum(axis=-1) / float(s * s * s)
        for a in range(3):
            b, e = (a + 1) % 3, (a + 2) % 3
            # Offsets per axis, shapes (slab, p, q) placed on the trailing axes.
            shift = [None, None, None]
            shift[a] = along[None, None, None, :, None, None]
            shift[b] = off[None, None, None, None, :, None]
            shift[e] = off[None, None, None, None, None, :]
            v = np.asarray(sigma(X + shift[0], Y + shift[1], Z + shift[2]), dtype=float)
            v = np.broadcast_to(v, (len(xc), grid.ny, grid.nz, s, s, s))
            gk = v.sum(axis=(-1, -2)) * d  # slab conductances, (i, j, k, slab)
            closed = np.any(gk <= 0.0, axis=-1)
            with np.errstate(divide="ignore"):
                rsum = np.where(gk > 0.0, 1.0 / np.where(gk > 0.0, gk, 1.0), 0.0).sum(axis=-1)
                g = np.where(closed, 0.0, 1.0 / np.where(closed, 1.0, rsum))
            faces[a][sl] = g
    for a in range(3):
        last = [slice(None)] * 3
        last[a] = -1
        faces[a][tuple(last)] = 0.0
        if single_precision:
            faces[a] = faces[a].astype(np.float32).astype(float)
    return mean, faces


# Analytic conductivity functions of the closed-form tests -----------------------------------------------------------


def sphere(radius: float, sig: float) -> SigmaFunction:
    """Homogeneous sphere centred at the origin: ``sig`` for ``|r| < radius``, zero outside."""

    def f(x, y, z):
        return np.where(np.sqrt(x * x + y * y + z * z) < radius, sig, 0.0)

    return f


def concentric_shells(radii: list[float], sigmas: list[float]) -> SigmaFunction:
    """Concentric shells centred at the origin, from the inside: shell j is ``radii[j-1] <= r < radii[j]``."""
    if len(radii) != len(sigmas):
        raise ValueError("one conductivity per shell")

    def f(x, y, z):
        r = np.sqrt(x * x + y * y + z * z)
        out = np.zeros(np.broadcast(x, y, z).shape)
        for rad, sg in zip(reversed(radii), reversed(sigmas)):
            out = np.where(r < rad, sg, out)
        return out

    return f


def two_layer_sphere(radius: float, shell: float, sig_core: float, sig_shell: float) -> SigmaFunction:
    """Sphere of ``radius`` with a concentric shell of thickness ``shell`` (the paper's case 4).

    Core ``r <= radius - shell`` at ``sig_core``, shell ``radius - shell < r < radius`` at ``sig_shell``.
    """

    def f(x, y, z):
        r = np.sqrt(x * x + y * y + z * z)
        return np.where(r < radius, np.where(r > radius - shell, sig_shell, sig_core), 0.0)

    return f
