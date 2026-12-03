"""The closed-form sphere cases 1-5 of the paper (Table 4 and Fig. 3).

Sphere of radius R = 55 mm, sigma = 0.33 S/m, centred on a voxel corner of the grid of :func:`corner_centred_cube`.

====  ==========================================  ===========================================  =========================
case  model and source                            compared quantity                            evaluation region
====  ==========================================  ===========================================  =========================
1     homogeneous sphere, uniform dB/dt along     E against -(dB/dt x r)/2                     r <= R - 2h
      (1, 1, 1)/sqrt(3) (1 T/s)
2     homogeneous sphere, magnetic dipole along   E against the Sarvas field (reciprocity)     r <= 0.8 R
      x, 20 mm above the sphere, dm/dt 1e4 A m^2/s
3     same solution as case 2                     rms radial part of E relative to E (exact 0)  2h <= r <= 0.8 R
4     two-layer sphere: core r < 45 mm at 0.33,   E against the same Sarvas field              r <= 0.7 R
      shell 45-55 mm at 0.011 S/m; source of 2
5     homogeneous insulated sphere, current       surface potential against the Neumann        R - 1.5h <= r < R,
      dipole p = (2, 0, 1) mA m at the voxel      function, both mean-removed                  conducting voxels
      centre nearest (20, -7.5, 15) mm
====  ==========================================  ===========================================  =========================

Every error is the relative rms over the voxel centres of the region (all field components). The variant is the
staircase (``s = 0``) or sub-voxel face conductances from ``s**3`` sub-cells.
"""

from __future__ import annotations

import time
from dataclasses import dataclass

import numpy as np

from . import closed_forms as cf
from .assembly import EqsModel
from .conductivity import (
    harmonic_face_conductance,
    sample_at_centres,
    sphere,
    subvoxel_conductances,
    two_layer_sphere,
)
from .grid import VoxelGrid, corner_centred_cube
from .pcg import make_preconditioner, solve
from .sources import current_dipole, magnetic_dipole_potential, simpson_emf, uniform_field_potential

RADIUS = 0.055
SIGMA = 0.33
SHELL = 0.010
SIGMA_SHELL = SIGMA / 30.0
COIL_POSITION = (0.0, 0.0, RADIUS + 0.020)
COIL_MOMENT = (1.0, 0.0, 0.0)  # per ampere
COIL_DIDT = 1e4  # A/s, so dm/dt = 1e4 A m^2/s along x
DBDT = tuple([1.0 / np.sqrt(3.0)] * 3)
DIPOLE_POSITION = (0.020, -0.0075, 0.015)
DIPOLE_MOMENT = (2e-3, 0.0, 1e-3)

CASES = ("bdot", "dipole", "radial", "twolayer", "poles")
CASE_LABELS = {
    "bdot": "1: uniform dB/dt, E",
    "dipole": "2: magnetic dipole, E",
    "radial": "3: same, radial part of E",
    "twolayer": "4: same, two-layer sphere, E",
    "poles": "5: current dipole, surface potential",
}


@dataclass
class CaseResult:
    case: str
    variant: str
    h_mm: float
    unknowns: int
    iterations: int
    setup_s: float
    solve_s: float
    error: float  # relative rms (fraction)


def variant_name(s: int) -> str:
    return "voxel" if s == 0 else f"sub{s}"


def build_model(grid: VoxelGrid, s: int, sigma_fn) -> EqsModel:
    """Voxel model of an analytic conductivity: staircase (``s = 0``) or sub-voxel with ``s**3`` sub-cells."""
    if s == 0:
        sig = sample_at_centres(grid, sigma_fn)
        return EqsModel(grid, sig, face_conductance=harmonic_face_conductance(grid, sig))
    sig, faces = subvoxel_conductances(grid, s, sigma_fn)
    return EqsModel(grid, sig, face_conductance=faces)


def _ball_points(grid: VoxelGrid, rmax: float, rmin: float = -1.0, strict: bool = False):
    """Voxel centres with ``rmin <= |r| <= rmax`` (``< rmax`` if strict): boolean mask and the points."""
    x, y, z = grid.centres()
    rr = np.sqrt(x * x + y * y + z * z)
    rr = np.broadcast_to(rr, grid.shape)
    mask = (rr < rmax) if strict else (rr <= rmax)
    mask &= rr >= rmin
    P = np.stack(np.broadcast_arrays(x, y, z), axis=-1)[mask]
    return mask, P


def run_sphere_cases(
    h_mm: float,
    s: int = 0,
    backend: str = "kcycle",
    theta: float = 0.0,
    tol: float = 1e-8,
    cases: tuple[str, ...] = CASES,
    verbose: bool = False,
) -> list[CaseResult]:
    """Run the selected closed-form cases on one grid; returns one :class:`CaseResult` per case.

    ``theta = 0`` with the K-cycle is the configuration of the paper's Table 4 runs.
    """
    h = h_mm * 1e-3
    grid = corner_centred_cube(RADIUS, h)
    var = variant_name(s)
    out: list[CaseResult] = []

    def log(msg: str) -> None:
        if verbose:
            print(msg, flush=True)

    t = time.perf_counter()
    hom = build_model(grid, s, sphere(RADIUS, SIGMA))
    log(f"  h {h_mm:g} mm {var}: grid {grid.nx}^3, {hom.n_unknowns} unknowns, model {time.perf_counter() - t:.1f} s")
    inside = hom.sigma > 0.0
    unknowns = hom.n_unknowns
    need_hom = [c for c in cases if c != "twolayer"]
    M = None
    t_setup = 0.0
    if need_hom:
        t = time.perf_counter()
        M = make_preconditioner(hom.K, hom.coords, backend, theta)
        t_setup = time.perf_counter() - t

    def run(model: EqsModel, prec, b, setup):
        x, info = solve(model.K, b, preconditioner=prec, tol=tol)
        info.setup_seconds = setup
        return x, info

    if "bdot" in cases:
        emf = simpson_emf(grid, uniform_field_potential(DBDT), 1.0, inside)
        x, info = run(hom, M, hom.rhs(emf=emf), t_setup)
        E = hom.electric_field(hom.potential(x), emf)
        mask, P = _ball_points(grid, RADIUS - 2 * h)
        err = cf.relative_rms(E[mask], cf.uniform_dbdt_field(DBDT, P))
        out.append(CaseResult("bdot", var, h_mm, unknowns, info.iterations, info.setup_seconds, info.solve_seconds, err))
        log(f"  bdot     {info.iterations:4d} it  {info.solve_seconds:7.2f} s  error {err:.4e}")

    A = magnetic_dipole_potential(COIL_MOMENT, COIL_POSITION)
    mdot = tuple(COIL_DIDT * m for m in COIL_MOMENT)
    if "dipole" in cases or "radial" in cases:
        emf = simpson_emf(grid, A, COIL_DIDT, inside)
        x, info = run(hom, M, hom.rhs(emf=emf), t_setup)
        E = hom.electric_field(hom.potential(x), emf)
        mask, P = _ball_points(grid, 0.8 * RADIUS)
        if "dipole" in cases:
            err = cf.relative_rms(E[mask], cf.sarvas_dipole_field(P, COIL_POSITION, mdot))
            out.append(CaseResult("dipole", var, h_mm, unknowns, info.iterations, info.setup_seconds, info.solve_seconds, err))
            log(f"  dipole   {info.iterations:4d} it  {info.solve_seconds:7.2f} s  error {err:.4e}")
        if "radial" in cases:
            mask, P = _ball_points(grid, 0.8 * RADIUS, rmin=2 * h)
            err = cf.radial_fraction(E[mask], P)
            out.append(CaseResult("radial", var, h_mm, unknowns, info.iterations, info.setup_seconds, info.solve_seconds, err))
            log(f"  radial   {info.iterations:4d} it  {info.solve_seconds:7.2f} s  error {err:.4e}")

    if "twolayer" in cases:
        t = time.perf_counter()
        two = build_model(grid, s, two_layer_sphere(RADIUS, SHELL, SIGMA, SIGMA_SHELL))
        M2 = make_preconditioner(two.K, two.coords, backend, theta)
        setup2 = time.perf_counter() - t
        emf = simpson_emf(grid, A, COIL_DIDT, two.sigma > 0.0)
        x, info = run(two, M2, two.rhs(emf=emf), setup2)
        E = two.electric_field(two.potential(x), emf)
        mask, P = _ball_points(grid, 0.7 * RADIUS)
        err = cf.relative_rms(E[mask], cf.sarvas_dipole_field(P, COIL_POSITION, mdot))
        # The unknown count reported is that of the homogeneous sphere, as in the paper's data file.
        out.append(CaseResult("twolayer", var, h_mm, unknowns, info.iterations, info.setup_seconds, info.solve_seconds, err))
        log(f"  twolayer {info.iterations:4d} it  {info.solve_seconds:7.2f} s  error {err:.4e}")

    if "poles" in cases:
        cur, _ = current_dipole(grid, DIPOLE_POSITION, DIPOLE_MOMENT)
        x, info = run(hom, M, hom.rhs(current=cur), t_setup)
        phi = hom.potential(x)
        mask, P = _ball_points(grid, RADIUS, rmin=RADIUS - 1.5 * h, strict=True)
        mask &= inside
        x_, y_, z_ = grid.centres()
        P = np.stack(np.broadcast_arrays(x_, y_, z_), axis=-1)[mask]
        ref = np.zeros(P.shape[0])
        idx = np.nonzero(cur)
        xc, yc, zc = (grid.axis_centres(a)[idx[a]] for a in range(3))
        for px, py, pz, I in zip(xc, yc, zc, cur[idx]):
            ref += cf.insulated_sphere_pole_potential(P, (px, py, pz), I, SIGMA, RADIUS)
        err = cf.mean_removed_relative_rms(phi[mask], ref)
        out.append(CaseResult("poles", var, h_mm, unknowns, info.iterations, info.setup_seconds, info.solve_seconds, err))
        log(f"  poles    {info.iterations:4d} it  {info.solve_seconds:7.2f} s  error {err:.4e}")
    return out
