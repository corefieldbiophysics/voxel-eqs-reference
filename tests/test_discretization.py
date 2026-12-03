"""Conductance rule, assembly, sources and the staircase-free checks."""

import numpy as np
import pytest

from voxel_eqs_ref import (
    EqsModel,
    VoxelGrid,
    corner_centred_cube,
    harmonic_face_conductance,
    sample_at_centres,
    simpson_emf,
    sphere,
    subvoxel_conductances,
    uniform_field_potential,
)


def test_grid_sizes_of_the_paper():
    for h, n in ((5, 26), (2.5, 48), (1.25, 92), (0.625, 180)):
        g = corner_centred_cube(0.055, h * 1e-3)
        assert g.nx == n
        # (0, 0, 0) is a voxel corner.
        assert abs(g.origin[0] + (n // 2 - 0.5) * g.h) < 1e-15


@pytest.mark.parametrize("s", [2, 4])
def test_slab_rule_exact_for_planar_layers(s):
    # Layers normal to x at sub-cell planes: the face along x is the exact series sum, the faces along y and z the
    # exact parallel sum over the layers, as in a continuum computation on the sub-cell lattice.
    h = 1e-3
    g = VoxelGrid(6, 4, 4, h)
    d = h / s
    def sig(x, y, z):
        k = np.floor((x + 0.5 * h) / d).astype(int)  # sub-cell layer index along x
        return np.broadcast_to(np.where(k % 3 == 0, 0.2, np.where(k % 3 == 1, 1.7, 0.05)), np.broadcast(x, y, z).shape)
    _, faces = subvoxel_conductances(g, s, sig, single_precision=False)
    i = 2
    layers = [sig(np.array(g.origin[0] + i * h + (k + 0.5) * d), 0.0, 0.0) for k in range(s)]
    series = h * h / sum(d / float(l) for l in layers)
    assert abs(faces[0][i, 1, 1] - series) / series < 1e-13
    k_layers = [float(sig(np.array(g.origin[0] + i * h - 0.5 * h + (k + 0.5) * d), 0.0, 0.0)) for k in range(s)]
    parallel = sum(l * d * h for l in k_layers) / h
    assert abs(faces[1][i, 1, 1] - parallel) / parallel < 1e-13


def test_staircase_conductance_is_harmonic():
    g = VoxelGrid(3, 1, 1, 2e-3)
    G = harmonic_face_conductance(g, np.array([0.3, 0.1, 0.0]).reshape(3, 1, 1))
    assert np.isclose(G[0][0, 0, 0], 2 * 0.3 * 0.1 / 0.4 * 2e-3)
    assert G[0][1, 0, 0] == 0.0 and G[0][2, 0, 0] == 0.0


def test_matrix_symmetric_and_singular_part_grounded():
    g = corner_centred_cube(0.02, 2e-3)
    sig, faces = subvoxel_conductances(g, 2, sphere(0.02, 0.33))
    m = EqsModel(g, sig, face_conductance=faces)
    K = m.K
    assert abs(K - K.T).max() == 0.0
    assert m.grounded_parts == 1
    # The emf right-hand side is consistent: it sums to zero over the body.
    emf = simpson_emf(g, uniform_field_potential((0.0, 0.0, 1.0)), 1.0, sig > 0)
    b = m.rhs(emf=emf)
    assert abs(b.sum()) < 1e-12 * np.abs(b).sum()


def test_multigrid_against_direct_solve():
    import scipy.sparse.linalg as spla
    from voxel_eqs_ref import solve
    g = corner_centred_cube(0.03, 1.5e-3)
    sig = sample_at_centres(g, sphere(0.03, 0.33))
    m = EqsModel(g, sig)
    emf = simpson_emf(g, uniform_field_potential((1.0, -2.0, 3.0)), 1.0, sig > 0)
    b = m.rhs(emf=emf)
    xd = spla.spsolve(m.K.tocsc(), b)
    for backend in ("kcycle", "vcycle", "jacobi"):
        x, info = solve(m.K, b, m.coords, backend=backend, tol=1e-10)
        assert info.converged
        assert np.linalg.norm(x - xd) / np.linalg.norm(xd) < 1e-7
    x, info = solve(m.K, b, m.coords, backend="kcycle", theta=0.03, tol=1e-10)
    assert np.linalg.norm(x - xd) / np.linalg.norm(xd) < 1e-7


def test_pyamg_backend_same_field():
    pytest.importorskip("pyamg")
    from voxel_eqs_ref import solve
    g = corner_centred_cube(0.03, 2e-3)
    sig = sample_at_centres(g, sphere(0.03, 0.33))
    m = EqsModel(g, sig)
    emf = simpson_emf(g, uniform_field_potential((0.0, 0.0, 1.0)), 1.0, sig > 0)
    b = m.rhs(emf=emf)
    x1, _ = solve(m.K, b, m.coords, backend="kcycle", tol=1e-10)
    x2, i2 = solve(m.K, b, m.coords, backend="pyamg", tol=1e-10)
    assert i2.converged
    E1 = m.electric_field(m.potential(x1), emf)
    E2 = m.electric_field(m.potential(x2), emf)
    assert np.linalg.norm(E1 - E2) / np.linalg.norm(E1) < 1e-8


def test_bar_and_floating_metal():
    from bar_and_metal import bar_in_applied_field, floating_metal_divider
    r = bar_in_applied_field()
    for k in ("current out of electrode 0", "current into electrode 1", "E_x at voxel (10, 2, 2)"):
        num, ex = r[k]
        assert abs(num - ex) / abs(ex) < 1e-10, k
    r = floating_metal_divider()
    assert r["floating conductors"] == 1
    for k in ("block potential (V)", "current (A)", "total power (W)"):
        num, ex = r[k]
        assert abs(num - ex) / abs(ex) < 1e-7, k
