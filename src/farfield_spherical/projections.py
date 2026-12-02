"""
Map projections of a pattern for display.

Directions are the unit vectors (sin t cos p, sin t sin p, cos t) with t,
p the spherical theta and phi; boresight is +z.

- ``polar``: theta radial, phi angular (no resampling; drawn on polar axes).
- ``theta_phi``: a rectangular theta-phi map (no resampling).
- ``uv``: sine space, u = sin t cos p, v = sin t sin p, front hemisphere.
- ``azel``: azimuth over elevation, el = asin(y), az = atan2(x, z), so
  boresight is az = el = 0 and phi = 0 lies along azimuth.

``resample_to_projection`` interpolates values on a sided theta-phi grid
onto a regular grid of the chosen projection; directions outside the
sampled theta range are NaN.
"""
from __future__ import annotations

from typing import Tuple

import numpy as np

PROJECTIONS = {
    'polar': 'Polar (θ radial)',
    'theta_phi': 'θ-φ rectangular',
    'uv': 'u-v (sine space)',
    'azel': 'Az/El',
}


def theta_phi_to_uv(theta_deg, phi_deg):
    t, p = np.deg2rad(theta_deg), np.deg2rad(phi_deg)
    return np.sin(t) * np.cos(p), np.sin(t) * np.sin(p)


def uv_to_theta_phi(u, v):
    """Front hemisphere; points with u^2 + v^2 > 1 give NaN."""
    u, v = np.asarray(u, float), np.asarray(v, float)
    r = np.hypot(u, v)
    with np.errstate(invalid='ignore'):
        theta = np.degrees(np.arcsin(np.where(r <= 1.0, r, np.nan)))
    return theta, np.mod(np.degrees(np.arctan2(v, u)), 360.0)


def theta_phi_to_azel(theta_deg, phi_deg):
    t, p = np.deg2rad(theta_deg), np.deg2rad(phi_deg)
    x, y, z = np.sin(t) * np.cos(p), np.sin(t) * np.sin(p), np.cos(t)
    return np.degrees(np.arctan2(x, z)), np.degrees(np.arcsin(np.clip(y, -1, 1)))


def azel_to_theta_phi(az_deg, el_deg):
    az, el = np.deg2rad(az_deg), np.deg2rad(el_deg)
    x, y, z = np.sin(az) * np.cos(el), np.sin(el), np.cos(az) * np.cos(el)
    theta = np.degrees(np.arccos(np.clip(z, -1, 1)))
    return theta, np.mod(np.degrees(np.arctan2(y, x)), 360.0)


def data_extent(theta_deg, projection: str):
    """
    The part of a projection a pattern sampled to ``max(theta)`` can fill:
    (x0, x1, y0, y1). A pattern measured to 10 degrees fills a small square,
    so resampling there keeps a narrow beam sharp.
    """
    top = float(np.max(theta_deg))
    if projection == 'uv':
        r = 1.0 if top >= 90.0 else float(np.sin(np.deg2rad(top)))
        return (-r, r, -r, r)
    if projection == 'azel':
        a = min(top, 180.0)
        return (-a, a, -min(top, 90.0), min(top, 90.0))
    raise ValueError(f"No extent for projection {projection!r}")


def resample_to_projection(theta_deg, phi_deg, values, projection: str, n: int = 241,
                           method: str = 'linear', extent=None):
    """
    ``values`` (theta, phi) on a sided grid as a regular grid in ``projection``.

    Returns (x, y, grid, x_label, y_label) with ``grid`` shaped (len(y), len(x)).
    ``method`` is 'linear' or 'nearest' (use nearest for phase, which wraps).
    ``extent`` (x0, x1, y0, y1) is the window to resample, ``n`` points
    across each side; by default the part the data fills (``data_extent``),
    so a viewer can resample just what is on screen when zoomed.
    """
    from scipy.interpolate import RegularGridInterpolator

    theta = np.asarray(theta_deg, float)
    phi = np.asarray(phi_deg, float)
    values = np.asarray(values, float)
    if projection == 'theta_phi':
        return phi, theta, values, 'Phi (degrees)', 'Theta (degrees)'

    # Close phi periodically so interpolation across 0/360 works
    phi_ext = np.concatenate([phi[-1:] - 360.0, phi, phi[:1] + 360.0])
    vals_ext = np.concatenate([values[:, -1:], values, values[:, :1]], axis=1)
    interp = RegularGridInterpolator((theta, phi_ext), vals_ext, method=method,
                                     bounds_error=False, fill_value=np.nan)
    if projection not in ('uv', 'azel'):
        raise ValueError(f"Unknown projection {projection!r}; choose from {list(PROJECTIONS)}")
    x0, x1, y0, y1 = extent if extent is not None else data_extent(theta, projection)
    x = np.linspace(x0, x1, n)
    y = np.linspace(y0, y1, n)
    xx, yy = np.meshgrid(x, y)
    if projection == 'uv':
        t, p = uv_to_theta_phi(xx, yy)
        labels = ('u = sin θ cos φ', 'v = sin θ sin φ')
    else:
        t, p = azel_to_theta_phi(xx, yy)
        labels = ('Azimuth (degrees)', 'Elevation (degrees)')
    points = np.column_stack([t.ravel(), p.ravel()])
    ok = np.isfinite(points).all(axis=1)
    grid = np.full(points.shape[0], np.nan)
    grid[ok] = interp(points[ok])
    return x, y, grid.reshape(t.shape), labels[0], labels[1]


def projected_coordinates(theta_deg, phi_deg, projection: str) -> Tuple[np.ndarray, np.ndarray]:
    """Where (theta, phi) directions land in ``projection`` (x, y)."""
    if projection == 'uv':
        return theta_phi_to_uv(theta_deg, phi_deg)
    if projection == 'azel':
        return theta_phi_to_azel(theta_deg, phi_deg)
    if projection == 'theta_phi':
        return np.asarray(phi_deg, float), np.asarray(theta_deg, float)
    raise ValueError(f"No Cartesian coordinates for projection {projection!r}")
