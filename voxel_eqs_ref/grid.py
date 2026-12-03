"""Uniform voxel grid.

Voxel (i, j, k) is the cube of side ``h`` centred at ``origin + h * (i, j, k)``. Arrays defined on the grid have the
shape ``(nx, ny, nz)`` in C order, so the flat index of voxel (i, j, k) is ``(i * ny + j) * nz + k``.
"""

from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np


@dataclass(frozen=True)
class VoxelGrid:
    """A box of ``nx * ny * nz`` cubic voxels of side ``h`` (metres).

    ``origin`` is the centre of voxel (0, 0, 0), not its corner.
    """

    nx: int
    ny: int
    nz: int
    h: float
    origin: tuple[float, float, float] = (0.0, 0.0, 0.0)

    @property
    def shape(self) -> tuple[int, int, int]:
        return (self.nx, self.ny, self.nz)

    @property
    def num_voxels(self) -> int:
        return self.nx * self.ny * self.nz

    def axis_centres(self, axis: int) -> np.ndarray:
        """Centre coordinates of the voxels along one axis (1-D)."""
        n = self.shape[axis]
        return self.origin[axis] + self.h * np.arange(n, dtype=float)

    def centres(self, sl: slice | None = None) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        """Broadcastable centre coordinates ``(x[:, None, None], y[None, :, None], z[None, None, :])``.

        ``sl`` optionally restricts the first axis (used to process the grid in slabs of i-planes).
        """
        x = self.axis_centres(0)
        if sl is not None:
            x = x[sl]
        return (x[:, None, None], self.axis_centres(1)[None, :, None], self.axis_centres(2)[None, None, :])

    def nearest_voxel(self, r: tuple[float, float, float]) -> tuple[int, int, int]:
        """Indices of the voxel whose centre is nearest to ``r`` (ties rounded away from zero)."""
        idx = []
        for a in range(3):
            t = (r[a] - self.origin[a]) / self.h
            idx.append(int(math.floor(t + 0.5)) if t >= 0 else -int(math.floor(-t + 0.5)))
        return (idx[0], idx[1], idx[2])


def corner_centred_cube(radius: float, h: float, margin: int = 4) -> VoxelGrid:
    """The grid of the paper's closed-form tests.

    ``n = ceil(2 R / h) + margin`` voxels per axis and the origin at ``-(n - 1) h / 2``. For even ``n`` (all grids of
    the paper) the point (0, 0, 0), where the test geometries are centred, is a corner shared by eight voxels, so the
    spherical interfaces cut the grid generically with octant symmetry about that corner.
    """
    n = int(math.ceil(2.0 * radius / h)) + margin
    o = -0.5 * (n - 1) * h
    return VoxelGrid(n, n, n, h, (o, o, o))
