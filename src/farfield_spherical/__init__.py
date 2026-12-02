"""
FarFieldSpherical package - Core functionality for spherical far-field antenna patterns.

This package provides the FarFieldSpherical class and related functions for
working with antenna radiation patterns in spherical coordinates, including 
reading/writing patterns, polarization conversions, and analysis tools.

This package was formerly known as antenna_pattern, with the main class renamed
from AntennaPattern to FarFieldSpherical for better descriptive naming.
"""

__version__ = '1.0.0'
__author__ = 'Justin Long'
__email__ = 'justinwlong1@gmail.com'

# Main class
from .farfield import FarFieldSpherical

# I/O functions
from .io.readers import read_cut, read_ffd, read_ticra_sph, read_atams, scan_sph_frequencies
from .io.writers import write_cut, write_ffd, write_ticra_sph, write_csv
from .io.npz_format import load_pattern_npz, save_pattern_npz

# Polarization functions
from .polarization import (
    polarization_tp2xy,
    polarization_xy2tp,
    polarization_tp2rl,
    polarization_rl2xy,
    polarization_rl2tp
)

# Pattern operations (standalone functions)
from .pattern_operations import (
    unwrap_phase,
    phase_pattern_translate,
    scale_amplitude,
    transform_tp2uvw,
    transform_uvw2tp,
    isometric_rotation
)

# Analysis functions
from .analysis import (
    calculate_phase_center,
    principal_plane_phase_center,
    get_axial_ratio,
    calculate_directivity,
    detect_coordinate_format
)

from .analysis import group_delay
from .beam import (BeamPointing, ContourXPD, MainBeamEfficiency, angle_between, beam_squint,
                   main_beam_efficiency, peak_direction, pointing_error, xpd_within_contour)
from .sphere import SidedSphere, sided_sphere, solid_angle_weights
from .efficiency import (FeedEfficiency, EFFICIENCY_NAMES, aperture_efficiency, feed_efficiencies,
                         peak_directivity,
                         peak_gain_total, radiation_efficiency)
from .coverage import (ConeRegion, BoxRegion, UVPolygonRegion, CoverageStats, REGION_TYPES,
                       coverage_statistics, gain_ccdf, region_from_dict, region_to_dict)
from .projections import (PROJECTIONS, azel_to_theta_phi, data_extent, projected_coordinates,
                          resample_to_projection, theta_phi_to_azel, theta_phi_to_uv,
                          uv_to_theta_phi)

# Feed cross-polarization metrics
from .crosspol import (
    integrated_xpd,
    azimuthal_modes,
    n0_crosspol_level,
    point_xpd,
    edge_taper,
    crosspol_report,
    check_requirements
)

# Utilities
from .utilities import (
    find_nearest,
    frequency_to_wavelength,
    wavelength_to_frequency,
    lightspeed,
    freespace_permittivity,
    freespace_impedance,
    db_to_linear,
    linear_to_db,
    interpolate_crossing
)

# Package-level functions
from .metrics import (
    CutMetrics,
    Beamwidth,
    METRIC_NAMES,
    analyze_cut,
    beamwidth_at,
    value_at,
    boresight_xpd,
    pattern_metrics,
    cut_metrics,
)
from .package_functions import (
    average_patterns,
    difference_patterns,
    detect_dual_sphere,
    split_dual_sphere
)

__all__ = [
    'BeamPointing', 'ContourXPD', 'MainBeamEfficiency', 'angle_between', 'beam_squint',
    'main_beam_efficiency', 'peak_direction', 'pointing_error', 'xpd_within_contour',
    'aperture_efficiency', 'data_extent',
    'group_delay', 'SidedSphere', 'sided_sphere', 'solid_angle_weights',
    'FeedEfficiency', 'EFFICIENCY_NAMES', 'feed_efficiencies', 'peak_directivity',
    'peak_gain_total', 'radiation_efficiency',
    'ConeRegion', 'BoxRegion', 'UVPolygonRegion', 'CoverageStats', 'REGION_TYPES',
    'coverage_statistics', 'gain_ccdf', 'region_from_dict', 'region_to_dict',
    'PROJECTIONS', 'azel_to_theta_phi', 'projected_coordinates', 'resample_to_projection',
    'theta_phi_to_azel', 'theta_phi_to_uv', 'uv_to_theta_phi',
    'CutMetrics', 'Beamwidth', 'METRIC_NAMES', 'analyze_cut', 'beamwidth_at', 'value_at',
    'boresight_xpd', 'pattern_metrics', 'cut_metrics',
    'FarFieldSpherical',
    'read_cut',
    'read_ffd',
    'read_ticra_sph',
    'read_atams',
    'scan_sph_frequencies',
    'write_cut',
    'write_ffd',
    'write_csv',
    'write_ticra_sph',
    'load_pattern_npz',
    'save_pattern_npz',
    'polarization_tp2xy',
    'polarization_xy2tp',
    'polarization_tp2rl',
    'polarization_rl2xy',
    'polarization_rl2tp',
    'unwrap_phase',
    'phase_pattern_translate',
    'scale_amplitude',
    'transform_tp2uvw',
    'transform_uvw2tp',
    'isometric_rotation',
    'calculate_phase_center',
    'principal_plane_phase_center',
    'get_axial_ratio',
    'calculate_directivity',
    'detect_coordinate_format',
    'integrated_xpd',
    'azimuthal_modes',
    'n0_crosspol_level',
    'point_xpd',
    'edge_taper',
    'crosspol_report',
    'check_requirements',
    'find_nearest',
    'frequency_to_wavelength',
    'wavelength_to_frequency',
    'lightspeed',
    'freespace_permittivity',
    'freespace_impedance',
    'db_to_linear',
    'linear_to_db',
    'interpolate_crossing',
    'average_patterns',
    'difference_patterns',
    'detect_dual_sphere',
    'split_dual_sphere'
]
