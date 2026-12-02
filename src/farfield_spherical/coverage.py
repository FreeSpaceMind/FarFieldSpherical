"""
Coverage regions and gain statistics over them.

A region is a set of directions:

- ``ConeRegion``: within ``half_angle`` of a direction (theta, phi).
- ``BoxRegion``: theta_min <= theta <= theta_max and phi between phi_min and
  phi_max (sided angles; phi_min > phi_max wraps through 0).
- ``UVPolygonRegion``: inside a polygon in sine space (u = sin theta cos phi,
  v = sin theta sin phi) on the front hemisphere (theta < 90).

Statistics are weighted by solid angle on the pattern's sided grid, so a
region sampled densely near the pole does not count its pole samples more
than its rim. A sample on or inside the region's edge carries its whole
quadrature cell, so a region's solid angle is resolved to about half a
grid step at its rim. ``coverage_statistics`` gives, per frequency, the region's
minimum, maximum and mean gain (the mean on linear power) and the fraction
of the region at or above a threshold; ``gain_ccdf`` gives the fraction of
the region at or above every gain level, the usual coverage curve.
"""
from __future__ import annotations

from dataclasses import asdict, dataclass, field
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np

from .sphere import sided_sphere
from .utilities import find_nearest


def _unit(theta_deg, phi_deg):
    t, p = np.deg2rad(theta_deg), np.deg2rad(phi_deg)
    return np.sin(t) * np.cos(p), np.sin(t) * np.sin(p), np.cos(t)


@dataclass
class ConeRegion:
    theta: float = 0.0
    phi: float = 0.0
    half_angle: float = 10.0
    kind: str = field(default='cone', init=False)

    def contains(self, theta_deg, phi_deg) -> np.ndarray:
        x, y, z = _unit(np.asarray(theta_deg, float), np.asarray(phi_deg, float))
        cx, cy, cz = _unit(self.theta, self.phi)
        cosang = np.clip(x * cx + y * cy + z * cz, -1.0, 1.0)
        return np.degrees(np.arccos(cosang)) <= self.half_angle + 1e-9

    def describe(self) -> str:
        return f"cone {self.half_angle:g}° about θ={self.theta:g}°, φ={self.phi:g}°"


@dataclass
class BoxRegion:
    theta_min: float = 0.0
    theta_max: float = 30.0
    phi_min: float = 0.0
    phi_max: float = 360.0
    kind: str = field(default='box', init=False)

    def contains(self, theta_deg, phi_deg) -> np.ndarray:
        theta = np.asarray(theta_deg, float)
        phi = np.mod(np.asarray(phi_deg, float), 360.0)
        ok = (theta >= self.theta_min - 1e-9) & (theta <= self.theta_max + 1e-9)
        if self.phi_max - self.phi_min >= 360.0 - 1e-9:
            return ok
        lo, hi = np.mod(self.phi_min, 360.0), np.mod(self.phi_max, 360.0)
        if lo <= hi:
            in_phi = (phi >= lo - 1e-9) & (phi <= hi + 1e-9)
        else:
            in_phi = (phi >= lo - 1e-9) | (phi <= hi + 1e-9)
        # The pole belongs to every phi
        return ok & (in_phi | (np.abs(theta) < 1e-9))

    def describe(self) -> str:
        return (f"θ {self.theta_min:g}–{self.theta_max:g}°, "
                f"φ {self.phi_min:g}–{self.phi_max:g}°")


@dataclass
class UVPolygonRegion:
    vertices: List[Tuple[float, float]] = field(default_factory=lambda: [
        (-0.2, -0.2), (0.2, -0.2), (0.2, 0.2), (-0.2, 0.2)])
    kind: str = field(default='uv_polygon', init=False)

    def contains(self, theta_deg, phi_deg) -> np.ndarray:
        theta = np.asarray(theta_deg, float)
        x, y, z = _unit(theta, np.asarray(phi_deg, float))
        return _point_in_polygon(x, y, self.vertices) & (z > 1e-12)

    def describe(self) -> str:
        return f"u-v polygon, {len(self.vertices)} vertices"


def _point_in_polygon(x, y, vertices) -> np.ndarray:
    """Even-odd rule; points exactly on an edge may fall either way."""
    x, y = np.asarray(x, float), np.asarray(y, float)
    inside = np.zeros(np.broadcast(x, y).shape, dtype=bool)
    v = [(float(a), float(b)) for a, b in vertices]
    if len(v) < 3:
        return inside
    for (x1, y1), (x2, y2) in zip(v, v[1:] + v[:1]):
        crosses = (y1 > y) != (y2 > y)
        with np.errstate(divide='ignore', invalid='ignore'):
            x_at = x1 + (y - y1) * (x2 - x1) / (y2 - y1)
        inside ^= crosses & (x < x_at)
    return inside


REGION_TYPES = {'cone': ConeRegion, 'box': BoxRegion, 'uv_polygon': UVPolygonRegion}


def region_to_dict(region) -> Dict:
    data = asdict(region)
    if 'vertices' in data:
        data['vertices'] = [[float(a), float(b)] for a, b in data['vertices']]
    return data


def region_from_dict(data: Optional[Dict]):
    """A region from region_to_dict(); a 20° cone about boresight if empty."""
    data = dict(data or {})
    cls = REGION_TYPES.get(data.pop('kind', 'cone'), ConeRegion)
    known = {k: v for k, v in data.items() if k in cls.__dataclass_fields__ and k != 'kind'}
    if 'vertices' in known:
        known['vertices'] = [(float(a), float(b)) for a, b in known['vertices']]
    if not known and cls is ConeRegion:
        known = {'half_angle': 20.0}
    return cls(**known)


def _gain_db(sphere, component: str) -> np.ndarray:
    if component == 'total':
        power = sphere.total_intensity
    else:
        power = np.abs(sphere.component(component)) ** 2
    with np.errstate(divide='ignore'):
        return 10.0 * np.log10(power)


def _region_samples(pattern, region, component):
    s = sided_sphere(pattern)
    theta, phi = np.meshgrid(s.theta, s.phi, indexing='ij')
    mask = region.contains(theta, phi)
    if not mask.any():
        raise ValueError(f"The region ({region.describe()}) contains no pattern samples")
    weights = s.weights()[mask]
    gain = _gain_db(s, component)[:, mask]          # (frequency, samples)
    if weights.sum() <= 0:
        weights = np.ones_like(weights)             # a region of pole samples only
    return s, gain, weights


@dataclass
class CoverageStats:
    frequencies: np.ndarray
    solid_angle: float                  # steradians in the region (as sampled)
    min_gain: np.ndarray                # dB, per frequency
    max_gain: np.ndarray
    mean_gain: np.ndarray               # dB of the solid-angle-weighted mean linear power
    fraction_above: Optional[np.ndarray]    # of the region's solid angle, per frequency
    threshold: Optional[float]


def coverage_statistics(pattern, region, component: str = 'e_co',
                        threshold: Optional[float] = None) -> CoverageStats:
    """Gain statistics over ``region`` per frequency; see the module docstring."""
    s, gain, w = _region_samples(pattern, region, component)
    total = w.sum()
    with np.errstate(divide='ignore'):
        mean = 10.0 * np.log10(np.sum(10.0 ** (gain / 10.0) * w, axis=1) / total)
    above = None
    if threshold is not None:
        above = np.sum((gain >= threshold) * w, axis=1) / total
    return CoverageStats(s.frequencies, float(total), gain.min(axis=1), gain.max(axis=1), mean,
                         above, threshold)


def gain_ccdf(pattern, region, frequency: Optional[float] = None,
              component: str = 'e_co') -> Tuple[np.ndarray, np.ndarray]:
    """
    The coverage curve at one frequency: (gain_db ascending, fraction of the
    region's solid angle with gain at or above that level).
    """
    s, gain, w = _region_samples(pattern, region, component)
    fi = 0 if frequency is None else int(find_nearest(s.frequencies, frequency)[1])
    g = gain[fi]
    order = np.argsort(g)[::-1]                  # descending
    fraction = np.cumsum(w[order]) / w.sum()
    return g[order][::-1], fraction[::-1]
