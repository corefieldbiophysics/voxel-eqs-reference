"""Finite-volume assembly of the electro-quasi-static problem on the voxel grid.

The model is ``div[sigma (E0 - grad phi)] = -q`` in the body with ``n . sigma E = 0`` on its surface. There is one
unknown potential per conducting voxel (``sigma > 0``). Voxels with ``sigma = 0`` are not unknowns and have no faces,
so the Neumann condition holds by the absence of a face and needs no boundary term.

The current through the face between face neighbours a and b is ``I_ab = G_ab (phi_a - phi_b + emf_ab)``. Current
conservation in voxel a gives the row::

    (sum_b G_ab) phi_a - sum_{b unknown} G_ab phi_b = q_a + sum_{b electrode} G_ab V_b - sum_b G_ab emf_ab,

so the matrix K is symmetric positive semidefinite.

Electrodes and metal
--------------------
* Electrode voxels (``electrode >= 0``) are held at a prescribed potential ``V_e``. A face between tissue and an
  electrode keeps only the tissue half voxel, ``G = 2 sigma_tissue h``, and half of the emf (the charges on the
  electrode cancel E0 inside it).
* Metal voxels (``metal`` true) are perfect conductors. Face-connected metal voxels form one group; a group touching
  an electrode becomes part of it, every other group is a floating conductor with one extra unknown whose row is the
  sum of its boundary faces (zero net current). Faces between two perfect-conductor voxels are closed.
* A connected part of the matrix that touches no electrode (an insulated island, or the whole body without
  electrodes) has its potential fixed only up to a constant. One unknown of each such part (its lowest index) is
  grounded through a conductance equal to its diagonal entry. The right-hand side of such a part is consistent (each
  emf enters two rows with opposite signs, injected currents sum to zero), so the ground current is zero to the
  solver tolerance and the solution is unchanged.
"""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np
import scipy.sparse as sp
from scipy import ndimage
from scipy.sparse.csgraph import connected_components

from .conductivity import harmonic_face_conductance
from .grid import VoxelGrid


def _accumulate(target: np.ndarray, index: np.ndarray, weight: np.ndarray) -> None:
    """``target[index] += weight`` with repeated indices summed."""
    if index.size:
        target += np.bincount(index, weights=weight, minlength=target.size)


def _lo_hi(a: int):
    lo = [slice(None)] * 3
    hi = [slice(None)] * 3
    lo[a] = slice(0, -1)
    hi[a] = slice(1, None)
    return tuple(lo), tuple(hi)


@dataclass
class EqsModel:
    """Assembled matrix of one voxel model; right-hand sides are built per source by :meth:`rhs`.

    Parameters
    ----------
    grid, sigma
        Voxel grid and voxel conductivities (S/m, ``grid.shape``). With sub-voxel face conductances, ``sigma`` is the
        voxel mean of the sub-cells.
    electrode
        Integer array of ``grid.shape``: electrode number (0, 1, ...) or -1. Optional.
    metal
        Boolean array of ``grid.shape``: perfect-conductor voxels. Optional.
    face_conductance
        Three arrays of face conductances (layout of :func:`harmonic_face_conductance`), e.g. from
        :func:`subvoxel_conductances`. Used only between two voxels with positive conductivity that are not perfect
        conductors. If omitted, the harmonic (staircase) rule is used.
    """

    grid: VoxelGrid
    sigma: np.ndarray
    electrode: np.ndarray | None = None
    metal: np.ndarray | None = None
    face_conductance: list[np.ndarray] | None = None

    # Filled by __post_init__.
    G: list[np.ndarray] = field(init=False)
    unknown: np.ndarray = field(init=False)
    n_free: int = field(init=False)
    n_floating: int = field(init=False)
    n_electrodes: int = field(init=False)
    K: sp.csr_matrix = field(init=False)
    coords: np.ndarray = field(init=False)
    grounded_parts: int = field(init=False)

    def __post_init__(self) -> None:
        g = self.grid
        self.sigma = np.asarray(self.sigma, dtype=float).reshape(g.shape)
        self.electrode = (
            np.full(g.shape, -1, dtype=int) if self.electrode is None else np.asarray(self.electrode, int).copy()
        )
        self.metal = np.zeros(g.shape, dtype=bool) if self.metal is None else np.asarray(self.metal, bool).copy()
        self.n_electrodes = int(self.electrode.max()) + 1 if self.electrode.size else 0
        self._group_metal()
        self._number_unknowns()
        self._face_conductances()
        self._assemble()

    # -- topology -----------------------------------------------------------------------------------------------------

    def _group_metal(self) -> None:
        """Face-connected metal groups; groups touching an electrode join it (the lowest-numbered one)."""
        free_metal = self.metal & (self.electrode < 0)
        labels, n = ndimage.label(free_metal, structure=ndimage.generate_binary_structure(3, 1))
        floating = np.full(self.grid.shape, -1, dtype=int)
        count = 0
        if n:
            elec = self.electrode
            big = np.iinfo(int).max
            touch = np.full(n + 1, big, dtype=np.int64)
            for a in range(3):
                lo, hi = _lo_hi(a)
                for la, eb in ((labels[lo], elec[hi]), (labels[hi], elec[lo])):
                    m = (la > 0) & (eb >= 0)
                    np.minimum.at(touch, la[m], eb[m])
            for lab in range(1, n + 1):
                members = labels == lab
                if touch[lab] != big:
                    self.electrode[members] = int(touch[lab])
                else:
                    floating[members] = count
                    count += 1
        self.floating = floating
        self.n_floating = count

    def _number_unknowns(self) -> None:
        free = (self.electrode < 0) & ~self.metal & (self.sigma > 0.0)
        unknown = np.full(self.grid.shape, -1, dtype=np.int64)
        unknown[free] = np.arange(int(free.sum()))
        self.n_free = int(free.sum())
        fl = self.floating >= 0
        unknown[fl] = self.n_free + self.floating[fl]
        self.unknown = unknown
        self.n_unknowns = self.n_free + self.n_floating
        # Grid coordinates of every unknown (for the aggregation multigrid); floating conductors get -1.
        coords = np.full((self.n_unknowns, 3), -1, dtype=np.int64)
        idx = np.nonzero(free)
        coords[: self.n_free] = np.stack(idx, axis=1)
        self.coords = coords

    def _face_conductances(self) -> None:
        """Face conductances after the electrode and metal rules (layout of ``harmonic_face_conductance``)."""
        g, sig = self.grid, self.sigma
        pc = (self.electrode >= 0) | self.metal
        base = harmonic_face_conductance(g, sig) if self.face_conductance is None else None
        G = []
        for a in range(3):
            lo, hi = _lo_hi(a)
            Ga = np.zeros(g.shape)
            if base is not None:
                inner = base[a][lo]
            else:
                fc = np.asarray(self.face_conductance[a], dtype=float)[lo]
                inner = np.where((sig[lo] > 0.0) & (sig[hi] > 0.0), fc, 0.0)
            pa, pb = pc[lo], pc[hi]
            val = np.where(pa & pb, 0.0, np.where(pa, 2.0 * sig[hi] * g.h, np.where(pb, 2.0 * sig[lo] * g.h, inner)))
            Ga[lo] = val
            G.append(Ga)
        self.G = G

    # -- matrix -------------------------------------------------------------------------------------------------------

    def _faces(self):
        """Yield ``(axis, lo, hi, G, ua, ub)`` for every open face (flattened arrays)."""
        for a in range(3):
            lo, hi = _lo_hi(a)
            Gf = self.G[a][lo]
            open_ = Gf > 0.0
            yield a, lo, hi, open_, Gf[open_], self.unknown[lo][open_], self.unknown[hi][open_]

    def _assemble(self) -> None:
        n = self.n_unknowns
        diag = np.zeros(n)
        rows, cols, vals = [], [], []
        for _, _, _, _, Gf, ua, ub in self._faces():
            ma, mb = ua >= 0, ub >= 0
            _accumulate(diag, ua[ma], Gf[ma])
            _accumulate(diag, ub[mb], Gf[mb])
            both = ma & mb & (ua != ub)
            rows += [ua[both], ub[both]]
            cols += [ub[both], ua[both]]
            vals += [-Gf[both], -Gf[both]]
        r = np.concatenate(rows + [np.arange(n)])
        c = np.concatenate(cols + [np.arange(n)])
        v = np.concatenate(vals + [diag])
        K = sp.csr_matrix((v, (r, c)), shape=(n, n))
        K.sum_duplicates()
        K.sort_indices()
        self.diag = diag
        self.K = self._ground_islands(K, diag)

    def _ground_islands(self, K: sp.csr_matrix, diag: np.ndarray) -> sp.csr_matrix:
        n = K.shape[0]
        if n == 0:
            self.grounded_parts = 0
            return K
        ncomp, label = connected_components(K, directed=False)
        off = np.asarray(-(K - sp.diags(K.diagonal())).sum(axis=1)).ravel()  # sum of off-diagonal conductances
        excess = diag - off > 1e-12 * diag  # rows coupled to an electrode
        grounded = np.zeros(ncomp, dtype=bool)
        np.logical_or.at(grounded, label, excess)
        first = np.full(ncomp, n, dtype=np.int64)
        np.minimum.at(first, label, np.arange(n))
        add = np.zeros(n)
        for comp in np.nonzero(~grounded)[0]:
            s = first[comp]
            if diag[s] > 0.0:
                add[s] = diag[s]
        self.grounded_parts = int((add > 0).sum())
        if self.grounded_parts:
            K = (K + sp.diags(add)).tocsr()
            K.sort_indices()
        return K

    # -- right-hand side ----------------------------------------------------------------------------------------------

    def _emf_on_faces(self, emf: np.ndarray | None, a: int, lo, hi, open_) -> np.ndarray:
        if emf is None:
            return np.zeros(int(open_.sum()))
        e = emf[a][lo][open_].copy()
        touches = ((self.electrode[lo] >= 0) | (self.electrode[hi] >= 0))[open_]
        e[touches] *= 0.5
        return e

    def rhs(self, emf: np.ndarray | None = None, current: np.ndarray | None = None, V=None) -> np.ndarray:
        """Right-hand side for face emfs ``emf`` (shape ``(3, *grid.shape)``), injected currents ``current`` (A per
        voxel) and electrode potentials ``V`` (one per electrode)."""
        if emf is not None and self.n_floating:
            raise ValueError("floating metal and an induced field are not combined in this implementation")
        V = np.zeros(self.n_electrodes) if V is None else np.asarray(V, dtype=float)
        if V.size != self.n_electrodes:
            raise ValueError("one potential per electrode")
        b = np.zeros(self.n_unknowns)
        for a, lo, hi, open_, Gf, ua, ub in self._faces():
            e = self._emf_on_faces(emf, a, lo, hi, open_)
            ea, eb = self.electrode[lo][open_], self.electrode[hi][open_]
            ma, mb = ua >= 0, ub >= 0
            # Row a: -G emf_ab (+ G V_b if b is an electrode); row b: +G emf_ab (+ G V_a).
            fa = -Gf * e + np.where(eb >= 0, Gf * V[np.maximum(eb, 0)] if V.size else 0.0, 0.0)
            fb = Gf * e + np.where(ea >= 0, Gf * V[np.maximum(ea, 0)] if V.size else 0.0, 0.0)
            # Floating conductor rows take no emf (excluded above) and no internal faces.
            _accumulate(b, ua[ma], fa[ma])
            _accumulate(b, ub[mb], fb[mb])
        if current is not None:
            cur = np.asarray(current, dtype=float).reshape(self.grid.shape)
            m = self.unknown >= 0
            _accumulate(b, self.unknown[m], cur[m])
        return b

    # -- post-processing ----------------------------------------------------------------------------------------------

    def potential(self, x: np.ndarray, V=None) -> np.ndarray:
        """Voxel potentials from the unknowns (electrodes at ``V``, air at zero). Without electrodes, the
        unknowns are first shifted to zero mean."""
        x = np.asarray(x, dtype=float)
        if self.n_electrodes == 0 and x.size:
            x = x - x.mean()
        phi = np.zeros(self.grid.shape)
        m = self.unknown >= 0
        phi[m] = x[self.unknown[m]]
        if self.n_electrodes:
            V = np.asarray(V, dtype=float)
            e = self.electrode >= 0
            phi[e] = V[self.electrode[e]]
        phi[self.floating >= 0] = x[self.unknown[self.floating >= 0]]
        return phi

    def floating_potentials(self, x: np.ndarray) -> np.ndarray:
        """Potentials of the floating conductors (the last ``n_floating`` unknowns)."""
        return np.asarray(x, dtype=float)[self.n_free :].copy()

    def face_currents(self, phi: np.ndarray, emf: np.ndarray | None = None) -> list[np.ndarray]:
        """``I_ab = G_ab (phi_a - phi_b + emf_ab)`` on every face (layout of the face conductances)."""
        out = []
        for a in range(3):
            lo, hi = _lo_hi(a)
            d = phi[lo] - phi[hi]
            if emf is not None:
                e = emf[a][lo].copy()
                touches = (self.electrode[lo] >= 0) | (self.electrode[hi] >= 0)
                e[touches] *= 0.5
                d = d + e
            I = np.zeros(self.grid.shape)
            I[lo] = self.G[a][lo] * d
            out.append(I)
        return out

    def electric_field(self, phi: np.ndarray, emf: np.ndarray | None = None) -> np.ndarray:
        """Electric field at the voxel centres, shape ``(*grid.shape, 3)``.

        The current density of a face is ``J_ab = I_ab / h^2``; on each resistive side of the face it corresponds to
        the field ``J_ab / sigma_v``, and the field component of voxel v along alpha is the mean of its two faces,
        ``E_v,alpha = (J_{v-1/2} + J_{v+1/2}) / (2 sigma_v)``. A closed face contributes zero; perfect conductors get
        no field.
        """
        h2 = self.grid.h ** 2
        pc = (self.electrode >= 0) | self.metal
        with np.errstate(divide="ignore", invalid="ignore"):
            inv = np.where((self.sigma > 0.0) & ~pc, 1.0 / self.sigma, 0.0)
        E = np.zeros(self.grid.shape + (3,))
        for a, I in enumerate(self.face_currents(phi, emf)):
            lo, hi = _lo_hi(a)
            J = I[lo] / h2
            E[lo + (a,)] += 0.5 * J * inv[lo]
            E[hi + (a,)] += 0.5 * J * inv[hi]
        return E

    def electrode_currents(self, phi: np.ndarray, emf: np.ndarray | None = None) -> np.ndarray:
        """Net current leaving each electrode into the body (A)."""
        out = np.zeros(self.n_electrodes)
        for a, I in enumerate(self.face_currents(phi, emf)):
            lo, hi = _lo_hi(a)
            ea, eb = self.electrode[lo], self.electrode[hi]
            Ia = I[lo]
            m = (ea >= 0) & (eb < 0)
            np.add.at(out, ea[m], Ia[m])
            m = (eb >= 0) & (ea < 0)
            np.add.at(out, eb[m], -Ia[m])
        return out

    def power(self, phi: np.ndarray, emf: np.ndarray | None = None) -> np.ndarray:
        """Time-averaged power per voxel for peak-amplitude potentials, ``P_ab = G_ab d^2 / 2`` per face.

        The power of a face is split between its two half voxels in proportion to their resistances,
        ``P_a = P_ab sigma_b / (sigma_a + sigma_b)``; next to a perfect conductor all of it goes to the tissue side.
        """
        pc = (self.electrode >= 0) | self.metal
        P = np.zeros(self.grid.shape)
        sig = self.sigma
        for a, I in enumerate(self.face_currents(phi, emf)):
            lo, hi = _lo_hi(a)
            G = self.G[a][lo]
            with np.errstate(divide="ignore", invalid="ignore"):
                Pf = np.where(G > 0.0, 0.5 * I[lo] ** 2 / np.where(G > 0.0, G, 1.0), 0.0)
                s = sig[lo] + sig[hi]
                wa = np.where(pc[lo], 0.0, np.where(pc[hi], 1.0, np.where(s > 0, sig[hi] / np.where(s > 0, s, 1.0), 0.0)))
            P[lo] += Pf * wa
            P[hi] += Pf * (1.0 - wa)
        return P
