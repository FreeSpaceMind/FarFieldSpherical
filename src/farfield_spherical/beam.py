"""
Beam pointing, polarization and main-beam metrics, per frequency.

These work on the whole sphere of samples, so they suit any antenna, and
in particular high-gain reflectors whose beam may not point at theta = 0:

- ``peak_direction``: where the beam points. The grid peak is refined by a
  least-squares quadratic fit of the gain (in dB) over the samples within
  3 dB of the peak, in the plane tangent to the sphere at the grid peak, so
  the result is not limited to the sampling (a beam a fraction of a degree
  wide on a coarse grid still points precisely). Directions are also given
  as azimuth over elevation (see projections).
- ``pointing_error``: the angle between the beam and a target direction.
- ``beam_squint``: the angle between the beams of two patterns, such as the
  RHCP-fed and LHCP-fed measurements of an offset reflector.
- ``xpd_within_contour``: the worst cross-polar discrimination, co minus
  cross in dB, over the region where the co-polar gain is within
  ``level_db`` of its peak (the usual "XPD within the -1 dB contour").
- ``main_beam_efficiency``: the fraction of the radiated power inside a cone
  about the beam axis: the first-null cone by default, or a given
  half-angle.

All read the components as assigned (Ludwig-3 co/cross for linear
polarization, RHCP/LHCP for circular). Sample-based quantities (the XPD
region, the main-beam cone) are resolved to the angular grid.
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Optional, Tuple

import numpy as np

from .projections import theta_phi_to_azel
from .sphere import sided_sphere
from .utilities import find_nearest

_FLOOR = 1e-300


def _unit(theta_deg, phi_deg):
    t, p = np.deg2rad(theta_deg), np.deg2rad(phi_deg)
    return np.stack([np.sin(t) * np.cos(p), np.sin(t) * np.sin(p), np.cos(t)], axis=-1)


def _to_theta_phi(vector):
    x, y, z = vector
    theta = np.degrees(np.arccos(np.clip(z, -1.0, 1.0)))
    phi = np.mod(np.degrees(np.arctan2(y, x)), 360.0)
    return float(theta), float(phi)


def angle_between(theta1, phi1, theta2, phi2):
    """Angle in degrees between two directions."""
    a, b = _unit(theta1, phi1), _unit(theta2, phi2)
    return np.degrees(np.arccos(np.clip(np.sum(a * b, axis=-1), -1.0, 1.0)))


def _component_power(sphere, component: str) -> np.ndarray:
    if component == 'total':
        return sphere.total_intensity
    return np.abs(sphere.component(component)) ** 2


def _refine_peak(directions, gain_db, peak_index, step_deg) -> Tuple[np.ndarray, bool]:
    """
    Fit g = a + b x + c y + d x^2 + e x y + f y^2 (dB) over the samples near
    the grid peak in its tangent plane and return the unit vector of the
    fitted maximum, or the grid peak when the fit is not a clean maximum.
    """
    p = directions[peak_index]
    helper = np.array([1.0, 0.0, 0.0]) if abs(p[0]) < 0.9 else np.array([0.0, 1.0, 0.0])
    e1 = np.cross(p, helper)
    e1 /= np.linalg.norm(e1)
    e2 = np.cross(p, e1)
    cos_limit = np.cos(np.deg2rad(max(6.0 * step_deg, 1e-6)))
    near = (directions @ p) >= cos_limit
    for drop in (3.0, 6.0):
        use = near & (gain_db >= gain_db[peak_index] - drop) & np.isfinite(gain_db)
        if np.count_nonzero(use) >= 6:
            break
    else:
        return p, False
    d = directions[use]
    x, y = d @ e1, d @ e2
    g = gain_db[use]
    # Scale for conditioning
    s = max(np.max(np.abs(x)), np.max(np.abs(y)), 1e-12)
    xs, ys = x / s, y / s
    A = np.column_stack([np.ones_like(xs), xs, ys, xs ** 2, xs * ys, ys ** 2])
    coef, *_ = np.linalg.lstsq(A, g, rcond=None)
    _a, b, c, dd, e, f = coef
    H = np.array([[2 * dd, e], [e, 2 * f]])
    if not (np.all(np.linalg.eigvalsh(H) < 0)):
        return p, False
    xy = np.linalg.solve(H, -np.array([b, c])) * s
    if np.hypot(*xy) > np.sin(np.deg2rad(2.0 * step_deg)):
        return p, False             # the fit wandered off: keep the grid peak
    v = p + xy[0] * e1 + xy[1] * e2
    return v / np.linalg.norm(v), True


@dataclass
class BeamPointing:
    frequencies: np.ndarray
    theta: np.ndarray           # degrees, per frequency
    phi: np.ndarray
    azimuth: np.ndarray         # azimuth over elevation (projections.theta_phi_to_azel)
    elevation: np.ndarray
    peak_db: np.ndarray         # grid peak of the component, dB
    refined: np.ndarray         # True where the quadratic refinement was used


def peak_direction(pattern, component: str = 'e_co', refine: bool = True) -> BeamPointing:
    """Where the beam of ``component`` points, per frequency; see the module docstring."""
    s = sided_sphere(pattern)
    th, ph = np.meshgrid(s.theta, s.phi, indexing='ij')
    directions = _unit(th, ph).reshape(-1, 3)
    step = float(np.median(np.diff(s.theta))) if len(s.theta) > 1 else 1.0
    power = _component_power(s, component).reshape(len(s.frequencies), -1)
    with np.errstate(divide='ignore'):
        gain = 10.0 * np.log10(np.maximum(power, _FLOOR))
    n = len(s.frequencies)
    out = {k: np.zeros(n) for k in ('theta', 'phi', 'az', 'el', 'peak')}
    refined = np.zeros(n, dtype=bool)
    for fi in range(n):
        index = int(np.argmax(gain[fi]))
        vector = directions[index]
        if refine:
            vector, refined[fi] = _refine_peak(directions, gain[fi], index, step)
        t, p = _to_theta_phi(vector)
        out['theta'][fi], out['phi'][fi] = t, p
        out['az'][fi], out['el'][fi] = theta_phi_to_azel(t, p)
        out['peak'][fi] = gain[fi, index]
    return BeamPointing(s.frequencies, out['theta'], out['phi'], out['az'], out['el'],
                        out['peak'], refined)


def pointing_error(pattern, theta: float = 0.0, phi: float = 0.0,
                   component: str = 'e_co') -> np.ndarray:
    """Angle in degrees between the beam and the direction (theta, phi), per frequency."""
    beam = peak_direction(pattern, component)
    return angle_between(beam.theta, beam.phi, theta, phi)


def beam_squint(pattern_a, pattern_b, component: str = 'e_co') -> Tuple[np.ndarray, np.ndarray]:
    """
    Angle in degrees between the beams of two patterns at ``pattern_a``'s
    frequencies (``pattern_b`` at its nearest frequency): (frequencies, squint).
    """
    a = peak_direction(pattern_a, component)
    b = peak_direction(pattern_b, component)
    idx = [int(find_nearest(b.frequencies, f)[1]) for f in a.frequencies]
    return a.frequencies, angle_between(a.theta, a.phi, b.theta[idx], b.phi[idx])


@dataclass
class ContourXPD:
    frequencies: np.ndarray
    level_db: float
    worst_xpd: np.ndarray       # min over the contour of co - cross, dB
    peak_cross: np.ndarray      # max cross-pol in the contour relative to the co peak, dB
    samples: np.ndarray         # samples inside the contour, per frequency


def xpd_within_contour(pattern, level_db: float = 1.0) -> ContourXPD:
    """Worst XPD over the region within ``level_db`` of the co-polar peak, per frequency."""
    level_db = abs(float(level_db))
    s = sided_sphere(pattern)
    with np.errstate(divide='ignore'):
        co = 10.0 * np.log10(np.maximum(np.abs(s.e_co) ** 2, _FLOOR))
        cx = 10.0 * np.log10(np.maximum(np.abs(s.e_cx) ** 2, _FLOOR))
    n = len(s.frequencies)
    worst, peak_cross, count = np.zeros(n), np.zeros(n), np.zeros(n, dtype=int)
    for fi in range(n):
        top = np.max(co[fi])
        inside = co[fi] >= top - level_db
        count[fi] = int(np.count_nonzero(inside))
        worst[fi] = float(np.min(co[fi][inside] - cx[fi][inside]))
        peak_cross[fi] = float(np.max(cx[fi][inside]) - top)
    return ContourXPD(s.frequencies, level_db, worst, peak_cross, count)


@dataclass
class MainBeamEfficiency:
    frequencies: np.ndarray
    efficiency: np.ndarray      # fraction of the radiated power inside the cone
    half_angle: np.ndarray      # cone half-angle about the beam axis, degrees
    full_sphere: bool           # False: power outside the samples is not counted


def _first_null(psi, power, weights, step_deg) -> float:
    """First minimum of the solid-angle-weighted mean power in rings about the axis."""
    width = max(step_deg, 1e-6)
    ring = np.floor(psi / width).astype(int)
    n = int(ring.max()) + 1
    sums = np.bincount(ring, weights=power * weights, minlength=n)
    area = np.bincount(ring, weights=weights, minlength=n)
    profile = np.full(n, np.nan)
    ok = area > 0
    profile[ok] = sums[ok] / area[ok]
    valid = np.nonzero(ok)[0]
    for k in range(1, len(valid) - 1):
        i, j, m = valid[k - 1], valid[k], valid[k + 1]
        if profile[j] <= profile[i] and profile[j] < profile[m]:
            return (j + 0.5) * width
    return float(psi.max())


def main_beam_efficiency(pattern, half_angle: Optional[float] = None,
                         component: str = 'total') -> MainBeamEfficiency:
    """
    The fraction of the total radiated power inside a cone about the beam
    axis (the peak direction of ``component``): the first-null cone when
    ``half_angle`` is None, else that half-angle in degrees.
    """
    s = sided_sphere(pattern)
    th, ph = np.meshgrid(s.theta, s.phi, indexing='ij')
    directions = _unit(th, ph).reshape(-1, 3)
    weights = s.weights().reshape(-1)
    total = s.total_intensity.reshape(len(s.frequencies), -1)
    step = float(np.median(np.diff(s.theta))) if len(s.theta) > 1 else 1.0
    beam = peak_direction(pattern, 'e_co' if component == 'total' else component)
    n = len(s.frequencies)
    eff, cone = np.zeros(n), np.zeros(n)
    for fi in range(n):
        axis = _unit(beam.theta[fi], beam.phi[fi])
        psi = np.degrees(np.arccos(np.clip(directions @ axis, -1.0, 1.0)))
        limit = float(half_angle) if half_angle is not None else _first_null(
            psi, total[fi], weights, step)
        all_power = np.sum(total[fi] * weights)
        eff[fi] = np.sum(total[fi] * weights * (psi <= limit)) / all_power if all_power > 0 else np.nan
        cone[fi] = limit
    return MainBeamEfficiency(s.frequencies, eff, cone, s.full_sphere)
