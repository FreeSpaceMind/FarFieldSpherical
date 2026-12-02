"""
A pattern on the sided sphere, with solid-angle quadrature weights.

Whole-sphere quantities (efficiencies, coverage statistics, map
projections) are easiest on one grid: theta from 0 upward, phi unique
over [0, 360). ``sided_sphere`` brings any pattern there on a copy;
``solid_angle_weights`` gives weights ``w`` with ``sum(w * f)`` equal to
the integral of ``f`` over solid angle, using the same rule as
``analysis._integrate_solid_angle`` (trapezoid in theta; rectangular in phi
when the phi grid is uniform and closes the circle, which is exact for a
periodic integrand).
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np


@dataclass
class SidedSphere:
    frequencies: np.ndarray     # Hz
    theta: np.ndarray           # degrees, ascending, from about 0
    phi: np.ndarray             # degrees, unique, ascending in [0, 360)
    e_theta: np.ndarray         # (frequency, theta, phi), complex
    e_phi: np.ndarray
    e_co: np.ndarray
    e_cx: np.ndarray

    @property
    def phi_closes(self) -> bool:
        """True when the phi samples are uniform and go all the way round."""
        if len(self.phi) < 2:
            return False
        step = np.diff(self.phi)
        return bool(np.allclose(step, step[0], atol=1e-6)
                    and np.isclose(len(self.phi) * step[0], 360.0, atol=1e-4))

    @property
    def full_sphere(self) -> bool:
        """True when the samples cover the whole sphere (theta 0..180, phi closing)."""
        return bool(self.theta[0] <= 1e-6 and self.theta[-1] >= 180.0 - 1e-6 and self.phi_closes)

    @property
    def total_intensity(self) -> np.ndarray:
        """|E_theta|^2 + |E_phi|^2, shaped (frequency, theta, phi)."""
        return np.abs(self.e_theta) ** 2 + np.abs(self.e_phi) ** 2

    def weights(self) -> np.ndarray:
        """Solid-angle weights for this grid, shaped (theta, phi)."""
        return solid_angle_weights(self.theta, self.phi)

    def component(self, name: str) -> np.ndarray:
        """A field component by name ('e_co', 'e_cx', 'e_theta', 'e_phi')."""
        try:
            return getattr(self, name)
        except AttributeError:
            raise ValueError(f"Unknown component {name!r}") from None


def _dedupe_phi(phi: np.ndarray, *fields: np.ndarray):
    """Unique phi modulo 360 (first occurrence kept), ascending, with the fields to match."""
    phi_mod = np.mod(np.asarray(phi, dtype=float), 360.0)
    phi_mod = np.where(np.isclose(phi_mod, 360.0, atol=1e-6), 0.0, phi_mod)
    order = np.argsort(phi_mod, kind="stable")
    phi_sorted = phi_mod[order]
    keep = np.ones(len(phi_sorted), dtype=bool)
    keep[1:] = ~np.isclose(np.diff(phi_sorted), 0.0, atol=1e-6)
    idx = order[keep]
    return phi_sorted[keep], tuple(f[:, :, idx] for f in fields)


def sided_sphere(pattern) -> SidedSphere:
    """
    The pattern's fields on the sided sphere, as a ``SidedSphere``.

    The caller's pattern is not modified. A pattern whose phi cuts carry
    different theta grids is interpolated onto a common grid first.
    """
    p = pattern if pattern.has_uniform_theta else pattern.to_uniform_theta()
    p = p.copy()
    p.transform_coordinates('sided')
    theta = np.asarray(p.theta_angles, dtype=float)
    order = np.argsort(theta)
    fields = [np.asarray(p.data[name].values, dtype=np.complex128)[:, order, :]
              for name in ('e_theta', 'e_phi', 'e_co', 'e_cx')]
    phi, fields = _dedupe_phi(np.asarray(p.phi_angles, dtype=float), *fields)
    return SidedSphere(np.asarray(p.frequencies, dtype=float), theta[order], phi, *fields)


def theta_weights(theta_deg: np.ndarray) -> np.ndarray:
    """Trapezoid weights in radians for a theta grid (no sin factor)."""
    t = np.deg2rad(np.asarray(theta_deg, dtype=float))
    w = np.zeros_like(t)
    if t.size > 1:
        d = np.diff(t)
        w[:-1] += d / 2.0
        w[1:] += d / 2.0
    return w


def phi_weights(phi_deg: np.ndarray) -> np.ndarray:
    """Phi weights in radians: rectangular when the grid closes the circle, else trapezoid."""
    phi = np.asarray(phi_deg, dtype=float)
    if phi.size < 2:
        return np.full(phi.shape, 2 * np.pi)
    step = np.diff(phi)
    if np.allclose(step, step[0], atol=1e-6) and np.isclose(len(phi) * step[0], 360.0, atol=1e-4):
        return np.full(phi.shape, np.deg2rad(step[0]))
    return theta_weights(phi)       # the trapezoid rule, the same arithmetic


def solid_angle_weights(theta_deg: np.ndarray, phi_deg: np.ndarray) -> np.ndarray:
    """Weights w (theta, phi) with sum(w * f) the integral of f over solid angle."""
    t = np.deg2rad(np.asarray(theta_deg, dtype=float))
    return (np.sin(np.abs(t)) * theta_weights(theta_deg))[:, None] * phi_weights(phi_deg)[None, :]
