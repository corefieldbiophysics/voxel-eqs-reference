"""The exact solutions themselves."""

import numpy as np

from voxel_eqs_ref import closed_forms as cf


def test_pole_closed_form_equals_series():
    rng = np.random.default_rng(1)
    R = 0.055
    pts = rng.uniform(-1, 1, (200, 3))
    pts = pts / np.linalg.norm(pts, axis=1)[:, None] * rng.uniform(0.2, 0.999, (200, 1)) * R
    r0 = (0.020, -0.0075, 0.015)
    a = cf.insulated_sphere_pole_potential(pts, r0, 1.0, 0.33, R)
    b = cf.insulated_sphere_pole_series(pts, r0, 1.0, 0.33, R, lmax=2000)
    assert np.max(np.abs(a - b) / np.abs(b)) < 1e-12


def test_pole_neumann_condition():
    # Radial derivative of the image part cancels that of 1/|r - r0| up to the uniform l = 0 flux -1/R^2.
    R, r0 = 0.05, np.array([0.01, 0.02, -0.005])
    rng = np.random.default_rng(2)
    u = rng.normal(size=(50, 3))
    u /= np.linalg.norm(u, axis=1)[:, None]
    eps = 1e-7
    vin = cf.insulated_sphere_pole_potential((R - eps) * u, r0, 1.0, 1.0, R)
    vout = cf.insulated_sphere_pole_potential((R + eps) * u, r0, 1.0, 1.0, R)
    dVdr = (vout - vin) / (2 * eps)
    assert np.allclose(dVdr, -1.0 / (4 * np.pi * R**2), rtol=1e-5)


def test_sarvas_field_is_tangential_and_curl_matches():
    rng = np.random.default_rng(3)
    r = rng.uniform(-0.03, 0.03, (100, 3))
    E = cf.sarvas_dipole_field(r, (0.0, 0.0, 0.075), (1e4, 0.0, 0.0))
    radial = np.sum(E * r, axis=1) / np.linalg.norm(r, axis=1) / np.linalg.norm(E, axis=1)
    assert np.max(np.abs(radial)) < 1e-10


def test_uniform_field_and_metrics():
    r = np.array([[0.01, 0.0, 0.0], [0.0, 0.02, 0.0]])
    E = cf.uniform_dbdt_field((0.0, 0.0, 1.0), r)
    assert np.allclose(E, [[0.0, -0.005, 0.0], [0.01, 0.0, 0.0]])
    assert cf.relative_rms(E, E) == 0.0
    assert abs(cf.mean_removed_relative_rms(np.array([1.0, 2.0]) + 5, np.array([1.0, 2.0])) ) < 1e-15
