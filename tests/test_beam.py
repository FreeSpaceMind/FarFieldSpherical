"""
Beam pointing (refined beyond the grid), pointing error, squint between
patterns, XPD within a contour, main-beam efficiency (an Airy pattern's
83.8 %) and reflector aperture efficiency, against closed forms.
"""
import numpy as np
import pytest

from farfield_spherical import FarFieldSpherical
from farfield_spherical.polarization import polarization_xy2tp


def steered_gaussian(theta0, phi0, sigma=2.0, theta=None, phi=None, cx_ratio=0.0, freqs=(10e9,)):
    theta = np.arange(0, 180.01, 1.0) if theta is None else theta
    phi = np.arange(0, 360, 5.0) if phi is None else phi
    th, ph = np.meshgrid(np.radians(theta), np.radians(phi), indexing='ij')
    t0, p0 = np.radians(theta0), np.radians(phi0)
    cosang = (np.sin(th) * np.sin(t0) * np.cos(ph - p0) + np.cos(th) * np.cos(t0))
    psi = np.degrees(np.arccos(np.clip(cosang, -1, 1)))
    co = np.exp(-(psi / sigma) ** 2)
    co = np.stack([co] * len(freqs))
    e_theta, e_phi = polarization_xy2tp(phi, co, cx_ratio * co)
    return FarFieldSpherical(theta, phi, np.asarray(freqs, float), e_theta, e_phi,
                             polarization='x')


class TestPointing:
    def test_refined_beyond_the_grid(self):
        from farfield_spherical import peak_direction

        beam = peak_direction(steered_gaussian(3.3, 27.0))
        assert beam.refined[0]
        assert beam.theta[0] == pytest.approx(3.3, abs=0.02)
        assert beam.phi[0] == pytest.approx(27.0, abs=0.5)

    def test_unrefined_is_the_grid_peak(self):
        from farfield_spherical import peak_direction

        beam = peak_direction(steered_gaussian(3.3, 27.0), refine=False)
        assert beam.theta[0] == pytest.approx(3.0, abs=1e-9)

    def test_azimuth_elevation(self):
        from farfield_spherical import peak_direction

        beam = peak_direction(steered_gaussian(4.0, 90.0))
        assert beam.azimuth[0] == pytest.approx(0.0, abs=0.05)
        assert beam.elevation[0] == pytest.approx(4.0, abs=0.05)

    def test_pointing_error_and_squint(self):
        from farfield_spherical import beam_squint, pointing_error

        a = steered_gaussian(2.0, 0.0)
        b = steered_gaussian(2.0, 180.0)
        assert pointing_error(a)[0] == pytest.approx(2.0, abs=0.03)
        assert pointing_error(a, 2.0, 0.0)[0] == pytest.approx(0.0, abs=0.03)
        _f, squint = beam_squint(a, b)
        assert squint[0] == pytest.approx(4.0, abs=0.05)


class TestContourXPD:
    def test_constant_cross_pol(self):
        from farfield_spherical import xpd_within_contour

        result = xpd_within_contour(steered_gaussian(0.0, 0.0, cx_ratio=0.01), level_db=1.0)
        assert result.worst_xpd[0] == pytest.approx(40.0, abs=1e-3)
        assert result.peak_cross[0] == pytest.approx(-40.0, abs=1e-3)
        assert result.samples[0] > 1


class TestMainBeamEfficiency:
    @pytest.fixture(scope='class')
    def airy(self):
        from scipy.special import j1

        theta = np.arange(0, 180.01, 0.05)
        phi = np.arange(0, 360, 30.0)
        ka = 60.0
        x = ka * np.sin(np.radians(theta))
        amp = np.where(x > 1e-9, 2 * j1(np.maximum(x, 1e-9)) / np.maximum(x, 1e-9), 1.0)
        amp = np.where(theta <= 90, amp, 0.0)
        co = np.repeat(amp[:, None], len(phi), axis=1)[None]
        e_theta, e_phi = polarization_xy2tp(phi, co, 0 * co)
        return FarFieldSpherical(theta, phi, np.array([10e9]), e_theta, e_phi, polarization='x')

    def test_airy_first_null(self, airy):
        from farfield_spherical import main_beam_efficiency

        result = main_beam_efficiency(airy)
        first_null = np.degrees(np.arcsin(3.8317 / 60.0))
        assert result.half_angle[0] == pytest.approx(first_null, abs=0.1)
        assert result.efficiency[0] == pytest.approx(0.838, abs=0.01)
        assert result.full_sphere

    def test_given_cone(self, airy):
        from farfield_spherical import main_beam_efficiency

        wide = main_beam_efficiency(airy, half_angle=90.0)
        assert wide.efficiency[0] == pytest.approx(1.0, abs=1e-6)
        assert wide.half_angle[0] == 90.0


class TestApertureEfficiency:
    def test_gain_over_the_aperture_limit(self):
        from farfield_spherical import aperture_efficiency
        from farfield_spherical.utilities import lightspeed

        freqs = np.array([10e9, 20e9])
        diameter = 1.2
        limit = (np.pi * diameter * freqs / lightspeed) ** 2
        pattern = steered_gaussian(0.0, 0.0, freqs=freqs)
        scale = np.sqrt(0.65 * limit)[:, None, None]
        for name in ('e_theta', 'e_phi'):
            pattern.data[name].values[...] = pattern.data[name].values * scale
        pattern.assign_polarization(pattern.polarization)
        assert np.allclose(aperture_efficiency(pattern, diameter), 0.65, rtol=1e-6)
        with pytest.raises(ValueError):
            aperture_efficiency(pattern, 0.0)
