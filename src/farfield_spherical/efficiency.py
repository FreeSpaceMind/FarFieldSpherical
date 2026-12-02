"""
Directivity, radiation efficiency and reflector-feed efficiencies against
frequency.

Radiation efficiency is peak gain over peak directivity. It is only
meaningful when the pattern's field magnitudes are calibrated as gain
(|E|^2 in linear gain units, which is what 20 log10 |E| = dBi assumes).

Feed efficiencies describe a feed illuminating a paraboloid whose rim
subtends ``half_angle`` at the focus, with the feed's boresight at
theta = 0 pointing at the vertex. With Ludwig-3 co-polar field E_co, total
radiated power P (over the whole sphere) and theta0 the half-angle:

    spillover     = P(theta <= theta0) / P
    polarization  = P_co(theta <= theta0) / P(theta <= theta0)
    taper         = cot^2(theta0/2) / pi * (int |E_co| tan(theta/2) dtheta dphi)^2
                                          / int_{theta<=theta0} |E_co|^2 sin(theta) dtheta dphi
    phase         = |int E_co tan(theta/2) dtheta dphi|^2 / (int |E_co| tan(theta/2) dtheta dphi)^2
    aperture      = spillover * polarization * taper * phase
                  = cot^2(theta0/2) / pi * |int E_co tan(theta/2) dtheta dphi|^2 / P

(the cone integrals run over theta <= theta0). This is the standard
aperture-integration result for a paraboloid (Silver; Kildal). Phase
efficiency depends on where the phase reference is: move the pattern to
its phase centre (``translate``) first. Blockage, surface error and
reflector losses are not included.
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from .analysis import calculate_directivity
from .sphere import phi_weights, sided_sphere, solid_angle_weights, theta_weights

EFFICIENCY_NAMES = ('spillover', 'polarization', 'taper', 'phase', 'aperture')


def peak_directivity(pattern) -> np.ndarray:
    """Peak directivity of the total field in dBi, one value per frequency."""
    p = pattern if pattern.has_uniform_theta else pattern.to_uniform_theta()
    return np.array([calculate_directivity(p, frequency=f, component='total')[0]
                     for f in p.frequencies])


def peak_gain_total(pattern) -> np.ndarray:
    """Peak of |E_theta|^2 + |E_phi|^2 in dB, one value per frequency."""
    total = (np.abs(pattern.data.e_theta.values) ** 2 + np.abs(pattern.data.e_phi.values) ** 2)
    with np.errstate(divide='ignore'):
        return 10.0 * np.log10(total.reshape(total.shape[0], -1).max(axis=1))


def radiation_efficiency(pattern) -> np.ndarray:
    """
    Radiation efficiency (a fraction) per frequency: peak total gain over
    peak directivity. Requires gain-calibrated field magnitudes.
    """
    return 10.0 ** ((peak_gain_total(pattern) - peak_directivity(pattern)) / 10.0)


def aperture_efficiency(pattern, diameter: float, component: str = 'total') -> np.ndarray:
    """
    Aperture efficiency of an antenna with a circular aperture of
    ``diameter`` metres, from its far-field pattern, per frequency:

        eta = G / (pi D / lambda)^2

    with G the peak gain (linear) of ``component`` ('total' for the whole
    field, or 'e_co'). This is the figure for a reflector's (or any
    aperture antenna's) measured or simulated pattern, and needs field
    magnitudes calibrated as gain. It includes every loss the pattern
    contains (spillover, blockage, surface error, ohmic loss if measured);
    for directivity-normalized data it is the aperture's directivity
    efficiency instead.
    """
    from .utilities import lightspeed

    diameter = float(diameter)
    if diameter <= 0:
        raise ValueError("The aperture diameter must be positive")
    if component == 'total':
        power = (np.abs(pattern.data.e_theta.values) ** 2 + np.abs(pattern.data.e_phi.values) ** 2)
    else:
        power = np.abs(pattern.data[component].values) ** 2
    peak = power.reshape(power.shape[0], -1).max(axis=1)
    wavelength = lightspeed / np.asarray(pattern.frequencies, dtype=float)
    return peak / (np.pi * diameter / wavelength) ** 2


@dataclass
class FeedEfficiency:
    frequencies: np.ndarray
    half_angle: float                   # degrees
    spillover: np.ndarray               # fractions, one per frequency
    polarization: np.ndarray
    taper: np.ndarray
    phase: np.ndarray
    aperture: np.ndarray
    full_sphere: bool                   # False: power outside the samples is not counted

    def as_dict(self):
        return {name: getattr(self, name) for name in EFFICIENCY_NAMES}


def _truncate(theta: np.ndarray, field: np.ndarray, limit: float):
    """Samples with theta <= limit plus one interpolated at limit itself."""
    inside = theta < limit - 1e-9
    th = np.append(theta[inside], limit)
    i = int(np.searchsorted(theta, limit))
    if i < len(theta) and np.isclose(theta[i], limit, atol=1e-9):
        edge = field[:, i, :]
    else:
        lo, hi = max(i - 1, 0), min(i, len(theta) - 1)
        t = 0.0 if hi == lo else (limit - theta[lo]) / (theta[hi] - theta[lo])
        edge = (1 - t) * field[:, lo, :] + t * field[:, hi, :]
    return th, np.concatenate([field[:, inside, :], edge[:, None, :]], axis=1)


def feed_efficiencies(pattern, half_angle: float) -> FeedEfficiency:
    """
    Spillover, polarization, taper, phase and aperture efficiency of a
    feed for a paraboloid subtending ``half_angle`` degrees, per frequency.
    See the module docstring for the definitions.
    """
    half_angle = float(half_angle)
    if not 0.0 < half_angle < 180.0:
        raise ValueError("The reflector half-angle must be between 0 and 180 degrees")
    s = sided_sphere(pattern)
    if half_angle > s.theta[-1] + 1e-9:
        raise ValueError(f"The pattern only reaches theta = {s.theta[-1]:g}°, "
                         f"short of the {half_angle:g}° half-angle")

    total_power = np.sum(s.total_intensity * s.weights()[None], axis=(1, 2))

    th, e_theta = _truncate(s.theta, s.e_theta, half_angle)
    _th, e_phi = _truncate(s.theta, s.e_phi, half_angle)
    _th, e_co = _truncate(s.theta, s.e_co, half_angle)
    w_cone = solid_angle_weights(th, s.phi)[None]
    w_plain = (theta_weights(th)[:, None] * phi_weights(s.phi)[None, :])[None]
    tan_half = np.tan(np.deg2rad(th) / 2.0)[None, :, None]

    cone_power = np.sum((np.abs(e_theta) ** 2 + np.abs(e_phi) ** 2) * w_cone, axis=(1, 2))
    co_power = np.sum(np.abs(e_co) ** 2 * w_cone, axis=(1, 2))
    coherent = np.sum(e_co * tan_half * w_plain, axis=(1, 2))
    magnitude = np.sum(np.abs(e_co) * tan_half * w_plain, axis=(1, 2))
    cot2 = 1.0 / np.tan(np.deg2rad(half_angle) / 2.0) ** 2

    with np.errstate(divide='ignore', invalid='ignore'):
        spillover = cone_power / total_power
        polarization = co_power / cone_power
        taper = cot2 / np.pi * magnitude ** 2 / co_power
        phase = np.abs(coherent) ** 2 / magnitude ** 2
        aperture = cot2 / np.pi * np.abs(coherent) ** 2 / total_power
    return FeedEfficiency(s.frequencies, half_angle, spillover, polarization, taper, phase,
                          aperture, s.full_sphere)
