"""The staircase-free checks of the paper (checks i and ii of the closed-form validation).

(i)  A bar between two grounded electrodes in a uniform applied field E0 along the bar carries the current
     I = sigma S E0 (S the cross-section) and has E = E0 inside: no charge is needed.
(ii) A floating metal block filling 6 of the 20 resistive slices in the middle of a bar driven at 1 V and 0 V acts as
     a voltage divider: its potential is 0.5 V and the bar's resistance drops by the block's length.

Both are exact on the grid, so the errors are set by the solver tolerance (1e-8 here, tightened to 1e-12 for (i)).

    python examples/bar_and_metal.py
"""

import numpy as np

from voxel_eqs_ref import EqsModel, VoxelGrid, solve, uniform_emf


def bar_in_applied_field(tol: float = 1e-12):
    g = VoxelGrid(20, 5, 4, 1e-3)
    sigma, E0 = 0.4, 2.0
    elec = np.full(g.shape, -1)
    elec[0], elec[-1] = 0, 1
    m = EqsModel(g, np.full(g.shape, sigma), electrode=elec)
    emf = uniform_emf(g, (E0, 0.0, 0.0))
    V = [0.0, 0.0]
    x, info = solve(m.K, m.rhs(emf=emf, V=V), m.coords, tol=tol)
    phi = m.potential(x, V)
    I = m.electrode_currents(phi, emf)
    E = m.electric_field(phi, emf)
    I_exact = sigma * g.ny * g.nz * g.h**2 * E0
    return {
        "current out of electrode 0": (I[0], I_exact),
        "current into electrode 1": (-I[1], I_exact),
        "E_x at voxel (10, 2, 2)": (E[10, 2, 2, 0], E0),
        "iterations": info.iterations,
    }


def floating_metal_divider(tol: float = 1e-8):
    g = VoxelGrid(22, 6, 5, 1e-3)
    sigma = 0.5
    elec = np.full(g.shape, -1)
    elec[0], elec[-1] = 0, 1
    metal = np.zeros(g.shape, dtype=bool)
    metal[8:14] = True
    m = EqsModel(g, np.full(g.shape, sigma), electrode=elec, metal=metal)
    V = [1.0, 0.0]
    x, info = solve(m.K, m.rhs(V=V), m.coords, tol=tol)
    phi = m.potential(x, V)
    I = m.electrode_currents(phi)
    area, length = g.ny * g.nz * g.h**2, (g.nx - 2) * g.h
    R = (length - 6 * g.h) / (sigma * area)
    P = m.power(phi)
    return {
        "floating conductors": m.n_floating,
        "block potential (V)": (m.floating_potentials(x)[0], 0.5),
        "current (A)": (I[0], 1.0 / R),
        "total power (W)": (P.sum(), 0.5 / R),
        "iterations": info.iterations,
    }


def show(title, res):
    print(title)
    for k, v in res.items():
        if isinstance(v, tuple):
            num, ex = v
            print(f"  {k:30s} {num: .12e}  exact {ex: .12e}  relative error {abs(num - ex) / abs(ex):.1e}")
        else:
            print(f"  {k:30s} {v}")


if __name__ == "__main__":
    show("(i) bar between grounded electrodes in a uniform E0", bar_in_applied_field())
    show("(ii) floating metal block as a voltage divider", floating_metal_divider())
