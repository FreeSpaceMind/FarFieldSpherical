"""
Whole-sphere analysis checked against closed forms: solid-angle weights,
directivity and radiation efficiency, group delay, reflector feed
efficiencies (Balanis's cos^n feeds and the ideal feed), coverage regions
and statistics, and the map projections.
"""
import numpy as np
import pytest

from farfield_spherical import FarFieldSpherical
from farfield_spherical.polarization import polarization_xy2tp

THETA = np.arange(0, 180.01, 0.5)
PHI = np.arange(0, 360, 5.0)


def x_pattern(co, cx=None, freqs=(10e9,), theta=THETA, phi=PHI):
    """An x-polarized pattern from co/cross arrays shaped (theta, phi) or (freq, theta, phi)."""
    co = np.asarray(co, complex)
    if co.ndim == 2:
        co = np.stack([co] * len(freqs))
    cx = np.zeros_like(co) if cx is None else np.broadcast_to(np.asarray(cx, complex), co.shape)
    e_theta, e_phi = polarization_xy2tp(phi, co, cx)
    return FarFieldSpherical(theta, phi, np.asarray(freqs, float), e_theta, e_phi, polarization='x')


def cos_n_feed(n, theta=THETA, phi=PHI):
    th = np.radians(theta)[:, None] * np.ones(len(phi))[None, :]
    amp = np.where(th <= np.pi / 2, np.cos(np.minimum(th, np.pi / 2)) ** (n / 2), 0.0)
    return amp * np.sqrt(2 * (n + 1))          # |E|^2 = G = 2(n+1) cos^n


class TestQuadrature:
    def test_weights_integrate_the_sphere(self):
        from farfield_spherical import solid_angle_weights

        assert solid_angle_weights(THETA, PHI).sum() == pytest.approx(4 * np.pi, rel=1e-4)

    def test_sided_sphere_from_central(self):
        from farfield_spherical import sided_sphere

        p = x_pattern(cos_n_feed(2))
        central = p.copy()
        central.transform_coordinates('central')
        s = sided_sphere(central)
        assert s.theta[0] == pytest.approx(0.0) and s.phi.max() < 360.0
        assert s.weights().sum() == pytest.approx(4 * np.pi, rel=1e-3)


class TestDirectivityAndEfficiency:
    def test_cos_n_directivity(self):
        from farfield_spherical import peak_directivity, radiation_efficiency

        p = x_pattern(cos_n_feed(2))
        assert peak_directivity(p)[0] == pytest.approx(10 * np.log10(6.0), abs=0.02)
        assert radiation_efficiency(p)[0] == pytest.approx(1.0, abs=0.005)
        lossy = x_pattern(cos_n_feed(2) * 10 ** (-1.0 / 20))       # 1 dB of loss
        assert radiation_efficiency(lossy)[0] == pytest.approx(10 ** -0.1, abs=0.005)


class TestGroupDelay:
    def test_linear_phase_gives_the_delay(self):
        from farfield_spherical import group_delay

        freqs = np.linspace(8e9, 12e9, 41)
        tau = 2.5e-9
        co = np.exp(-2j * np.pi * freqs * tau)[:, None, None] * np.ones((len(THETA), len(PHI)))
        p = x_pattern(co, freqs=freqs)
        gd = group_delay(p, 'e_co')
        assert gd.shape == co.shape
        assert np.allclose(gd[:, 10, 3], tau, rtol=1e-6)

    def test_needs_two_frequencies(self):
        from farfield_spherical import group_delay

        with pytest.raises(ValueError):
            group_delay(x_pattern(cos_n_feed(2)))


class TestFeedEfficiencies:
    def test_balanis_cos2_feed(self):
        """Balanis (Antenna Theory, Fig. 15.30): n = 2 peaks at about 0.83 near 66 degrees."""
        from farfield_spherical import feed_efficiencies

        eff = feed_efficiencies(x_pattern(cos_n_feed(2)), 66.0)
        assert eff.aperture[0] == pytest.approx(0.829, abs=0.005)
        assert eff.spillover[0] == pytest.approx(1 - np.cos(np.radians(66.0)) ** 3, abs=0.002)
        assert eff.polarization[0] == pytest.approx(1.0, abs=1e-6)
        assert eff.phase[0] == pytest.approx(1.0, abs=1e-9)
        product = eff.spillover * eff.polarization * eff.taper * eff.phase
        assert np.allclose(product, eff.aperture) and eff.full_sphere

    def test_ideal_feed_is_fully_efficient(self):
        from farfield_spherical import feed_efficiencies

        th = np.radians(THETA)[:, None] * np.ones(len(PHI))[None, :]
        co = np.where(th <= np.radians(60.0) + 1e-12, 1.0 / np.cos(th / 2) ** 2, 0.0)
        eff = feed_efficiencies(x_pattern(co), 60.0)
        assert eff.taper[0] == pytest.approx(1.0, abs=0.01)
        assert eff.spillover[0] == pytest.approx(1.0, abs=0.01)

    def test_phase_error_and_cross_pol_lower_their_terms(self):
        from farfield_spherical import feed_efficiencies

        base = cos_n_feed(2)
        th = np.radians(THETA)[:, None]
        tilted = base * np.exp(1j * 2.0 * th)             # a phase-centre error
        eff = feed_efficiencies(x_pattern(tilted, cx=0.2 * base), 66.0)
        assert eff.phase[0] < 0.95
        assert eff.polarization[0] == pytest.approx(1 / 1.04, abs=1e-3)

    def test_half_angle_beyond_the_pattern(self):
        from farfield_spherical import feed_efficiencies

        partial = x_pattern(cos_n_feed(2, theta=np.arange(0, 45.01, 1.0)),
                            theta=np.arange(0, 45.01, 1.0))
        with pytest.raises(ValueError):
            feed_efficiencies(partial, 60.0)
        assert not feed_efficiencies(partial, 30.0).full_sphere


class TestCoverage:
    def iso(self):
        return x_pattern(np.ones((len(THETA), len(PHI))))

    def test_regions(self):
        from farfield_spherical import BoxRegion, ConeRegion, UVPolygonRegion

        assert ConeRegion(30, 90, 5).contains(np.array([33.0, 40.0]), np.array([90.0, 90.0])).tolist() == [True, False]
        box = BoxRegion(10, 20, 350, 10)                    # wraps through phi = 0
        assert box.contains(np.array([15.0, 15.0, 15.0]), np.array([355.0, 5.0, 30.0])).tolist() == [True, True, False]
        square = UVPolygonRegion([(-0.1, -0.1), (0.1, -0.1), (0.1, 0.1), (-0.1, 0.1)])
        assert square.contains(np.array([5.0, 20.0, 175.0]), np.array([45.0, 0.0, 0.0])).tolist() == [True, False, False]

    def test_round_trip(self):
        from farfield_spherical import UVPolygonRegion, region_from_dict, region_to_dict

        r = UVPolygonRegion([(0.0, 0.0), (0.1, 0.0), (0.0, 0.1)])
        assert region_from_dict(region_to_dict(r)) == r
        assert region_from_dict(None).half_angle == 20.0

    def test_statistics_of_an_isotropic_pattern(self):
        from farfield_spherical import ConeRegion, coverage_statistics

        stats = coverage_statistics(self.iso(), ConeRegion(0, 0, 20), threshold=-1.0)
        # Sampled: the boundary samples carry half a 0.5-degree cell beyond the rim
        exact = 2 * np.pi * (1 - np.cos(np.radians(20)))
        rim_cell = 2 * np.pi * np.sin(np.radians(20)) * np.radians(0.25)
        assert stats.solid_angle == pytest.approx(exact + rim_cell, rel=0.002)
        assert stats.mean_gain[0] == pytest.approx(0.0, abs=1e-6)
        assert stats.fraction_above[0] == pytest.approx(1.0)

    def test_fraction_above_and_ccdf(self):
        from farfield_spherical import ConeRegion, coverage_statistics, gain_ccdf

        p = x_pattern(cos_n_feed(2))
        region = ConeRegion(0, 0, 60)
        g_edge = 10 * np.log10(6 * np.cos(np.radians(30)) ** 2)    # gain at 30 degrees
        stats = coverage_statistics(p, region, threshold=g_edge)
        expected = (1 - np.cos(np.radians(30))) / (1 - np.cos(np.radians(60)))
        assert stats.fraction_above[0] == pytest.approx(expected, abs=0.01)
        assert stats.min_gain[0] == pytest.approx(10 * np.log10(6 * 0.25), abs=0.01)
        levels, fraction = gain_ccdf(p, region)
        assert np.all(np.diff(levels) >= 0) and np.all(np.diff(fraction) <= 1e-12)
        assert fraction[0] == pytest.approx(1.0)
        assert np.interp(g_edge, levels, fraction) == pytest.approx(expected, abs=0.02)

    def test_empty_region(self):
        from farfield_spherical import ConeRegion, coverage_statistics

        with pytest.raises(ValueError):
            coverage_statistics(x_pattern(np.ones((5, len(PHI))), theta=np.arange(0, 25, 5.0)),
                                ConeRegion(90, 0, 1))


class TestProjections:
    def test_round_trips(self):
        from farfield_spherical import (azel_to_theta_phi, theta_phi_to_azel, theta_phi_to_uv,
                                        uv_to_theta_phi)

        t, p = np.array([10.0, 45.0, 80.0]), np.array([30.0, 200.0, 300.0])
        assert np.allclose(uv_to_theta_phi(*theta_phi_to_uv(t, p)), (t, p))
        t2, p2 = azel_to_theta_phi(*theta_phi_to_azel(t, p))
        assert np.allclose((t2, p2), (t, p))
        assert np.allclose(theta_phi_to_azel(30.0, 0.0), (30.0, 0.0))     # phi = 0 is azimuth
        assert np.allclose(theta_phi_to_azel(30.0, 90.0), (0.0, 30.0))    # phi = 90 is elevation

    def test_resample_reproduces_a_smooth_function(self):
        from farfield_spherical import resample_to_projection, theta_phi_to_uv

        th, ph = np.meshgrid(THETA, PHI, indexing='ij')
        u, v = theta_phi_to_uv(th, ph)
        x, y, grid, _xl, _yl = resample_to_projection(THETA, PHI, u + 2 * v, 'uv', n=81)
        uu, vv = np.meshgrid(x, y)
        inside = np.hypot(uu, vv) < 0.95
        assert np.nanmax(np.abs(grid[inside] - (uu + 2 * vv)[inside])) < 0.01
        assert np.isnan(grid[0, 0])                       # outside the unit circle
        x, y, grid, *_ = resample_to_projection(THETA, PHI, th, 'azel', n=91)
        assert grid.shape == (91, 91) and (x[0], x[-1], y[0], y[-1]) == (-180, 180, -90, 90)

    def test_extent_follows_the_data_or_the_caller(self):
        from farfield_spherical import data_extent, resample_to_projection

        assert data_extent(np.arange(0, 10.01, 0.5), 'azel') == (-10.0, 10.0, -10.0, 10.0)
        assert data_extent(np.arange(0, 30.01, 0.5), 'uv')[1] == pytest.approx(0.5)
        th, ph = np.meshgrid(THETA, PHI, indexing='ij')
        x, y, grid, *_ = resample_to_projection(THETA, PHI, th, 'uv', n=51,
                                                extent=(-0.01, 0.01, -0.01, 0.01))
        assert x[0] == -0.01 and np.nanmax(grid) < 1.0           # all within a degree
