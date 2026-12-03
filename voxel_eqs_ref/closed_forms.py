"""Closed-form reference solutions of the paper's validation cases, and the error measures.

All positions in metres; arrays of points have shape ``(..., 3)``.
"""

from __future__ import annotations

from typing import Sequence

import numpy as np


def uniform_dbdt_field(dBdt: Sequence[float], r: np.ndarray) -> np.ndarray:
    """Field induced in a homogeneous sphere centred at the origin by a uniform ``dB/dt``: ``E = -(dB/dt x r) / 2``.

    It is tangential to every sphere about the origin, so no surface charge forms and the scalar potential is zero.
    """
    return -0.5 * np.cross(np.asarray(dBdt, dtype=float), r)


def sarvas_dipole_field(r: np.ndarray, r0: Sequence[float], mdot: Sequence[float]) -> np.ndarray:
    """Field inside any spherically symmetric conductor (centred at the origin) from a magnetic dipole outside.

    By reciprocity, ``p . E(r) = -mdot . B_p(r0)``, where ``B_p`` is the flux density at the coil position ``r0`` of a
    current dipole ``p`` at ``r`` in the sphere (Sarvas 1987)::

        B_p(r0) = mu0 / (4 pi F^2) [F (p x r) - ((p x r) . r0) grad F],
        F = a (r0 a + r0^2 - r . r0),  a = r0 - r,  a = |a|, r0 = |r0|,
        grad F = (a^2/r0 + a.r0/a + 2a + 2r0) r0 - (a + 2r0 + a.r0/a) r.

    The field depends neither on the conductivity nor on the radial conductivity profile.
    """
    r = np.asarray(r, dtype=float)
    r0 = np.asarray(r0, dtype=float)
    mdot = np.asarray(mdot, dtype=float)
    avec = r0 - r
    an = np.linalg.norm(avec, axis=-1)
    R0 = float(np.linalg.norm(r0))
    adr0 = avec @ r0
    F = an * (R0 * an + R0 * R0 - r @ r0)
    c1 = an * an / R0 + adr0 / an + 2.0 * an + 2.0 * R0
    c2 = an + 2.0 * R0 + adr0 / an
    gF = c1[..., None] * r0 - c2[..., None] * r
    E = np.empty_like(r)
    f = 1e-7 / (F * F)
    for k in range(3):
        q = np.zeros(3)
        q[k] = 1.0
        qxr = np.cross(q, r)
        s = qxr @ r0
        B = f[..., None] * (F[..., None] * qxr - s[..., None] * gF)
        E[..., k] = -(B @ mdot)
    return E


def insulated_sphere_pole_potential(
    r: np.ndarray, r0: Sequence[float], current: float, sigma: float, radius: float
) -> np.ndarray:
    """Potential (up to a constant) of a current pole ``current`` at ``r0`` in an insulated homogeneous sphere.

    The interior Neumann function of the sphere (the paper's case 5)::

        V(r) = I / (4 pi sigma) [ 1/|r - r0| + (1/R) sum_{l>=1} (l+1)/l (r0 r / R^2)^l P_l(cos gamma) ].

    With ``x = r0 r / R^2``, ``c = cos gamma`` and ``D = (1 - 2 x c + x^2)^(1/2)``, the series sums to the Kelvin image
    term ``1/D - 1`` plus the logarithmic term ``ln(2 / (1 - x c + D))``; this closed form is used here and checked
    against :func:`insulated_sphere_pole_series` in the tests. The ``l = 0`` term (net current) is omitted: it cancels
    between the poles of a dipole.
    """
    r = np.asarray(r, dtype=float)
    r0 = np.asarray(r0, dtype=float)
    dist = np.linalg.norm(r - r0, axis=-1)
    b = float(np.linalg.norm(r0))
    rr = np.linalg.norm(r, axis=-1)
    with np.errstate(invalid="ignore", divide="ignore"):
        c = np.where((rr > 0) & (b > 0), (r @ r0) / (rr * b if b > 0 else 1.0), 0.0)
    x = b * rr / radius**2
    D = np.sqrt(1.0 - 2.0 * x * c + x * x)
    series = (1.0 / D - 1.0) + np.log(2.0 / (1.0 - x * c + D))
    return current / (4.0 * np.pi * sigma) * (1.0 / dist + series / radius)


def insulated_sphere_pole_series(
    r: np.ndarray, r0: Sequence[float], current: float, sigma: float, radius: float, lmax: int = 400
) -> np.ndarray:
    """The same potential from the truncated Legendre series (for checking the closed form)."""
    r = np.asarray(r, dtype=float)
    r0 = np.asarray(r0, dtype=float)
    dist = np.linalg.norm(r - r0, axis=-1)
    b = float(np.linalg.norm(r0))
    rr = np.linalg.norm(r, axis=-1)
    with np.errstate(invalid="ignore", divide="ignore"):
        c = np.where((rr > 0) & (b > 0), (r @ r0) / (rr * b if b > 0 else 1.0), 0.0)
    q = b * rr / radius**2
    p0, p1, ql = np.ones_like(c), c, q.copy()
    s = 2.0 * ql * p1
    for ell in range(2, lmax + 1):
        p0, p1 = p1, ((2 * ell - 1) * c * p1 - (ell - 1) * p0) / ell
        ql = ql * q
        s = s + (ell + 1) / ell * ql * p1
    return current / (4.0 * np.pi * sigma) * (1.0 / dist + s / radius)


# Error measures -------------------------------------------------------------------------------------------------------


def relative_rms(num: np.ndarray, ref: np.ndarray) -> float:
    """``sqrt(sum |num - ref|^2 / sum |ref|^2)`` over all entries (all vector components)."""
    num = np.asarray(num, dtype=float)
    ref = np.asarray(ref, dtype=float)
    return float(np.sqrt(np.sum((num - ref) ** 2) / np.sum(ref**2)))


def mean_removed_relative_rms(num: np.ndarray, ref: np.ndarray) -> float:
    """Relative rms error of two potentials after removing each one's mean (potentials defined up to a constant)."""
    num = np.asarray(num, dtype=float)
    ref = np.asarray(ref, dtype=float)
    return relative_rms(num - num.mean(), ref - ref.mean())


def radial_fraction(E: np.ndarray, r: np.ndarray) -> float:
    """``sqrt(sum (E . r_hat)^2 / sum |E|^2)``: the rms radial part of a field relative to the field."""
    rn = np.linalg.norm(r, axis=-1)
    er = np.sum(E * r, axis=-1) / rn
    return float(np.sqrt(np.sum(er**2) / np.sum(E**2)))
