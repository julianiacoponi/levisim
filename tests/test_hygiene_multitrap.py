"""
Bookkeeping in MultiTrap, the shelf, the comparator and Cavity: ΩModel, stitched ω ranges,
toy info strings for custom couplings, the per-frequency hybridisation-function table, the
array of all position cross spectra, the per-resonance failed-point allowance, and Cavity's
derived properties following their inputs.
"""
import re
from copy import deepcopy

import numpy as np
import pytest

import matplotlib.pyplot as plt

from levisim.core.constants import π, c, ħ, ε0
from levisim.core.units import kHz, mbar, nm, μm
from levisim.core.warnings import LevisimWarning
from levisim.physics import Bead, Ellipsoid, Tweezer
from levisim.physics.cavity import Cavity
from levisim.physics.interactions import Casimir, Coulomb, OpticalBinding
from levisim.multiphysics.multitrap import MultiTrap, ΩModel
from levisim.multiphysics.enums.quantum_linear_theory_method import QuantumLinearTheoryMethod
from levisim.multiphysics.utils import shelf
from _array_compare import (
    RelativeDifferenceTooHigh,
    assert_arrays_agree_within_threshold,
)

LAM = QuantumLinearTheoryMethod.LINEAR_AMPLIFIER_MODEL
OMEGA_RANGE = np.arange(280, 320, 1.0) * kHz


# --------------------------------------------------------------------------------------------------
# ΩModel
# --------------------------------------------------------------------------------------------------
def test_shelf_Ω_model_dicts_keep_their_values():
    """The shelf dicts are now built from ΩModel but must equal the literals they replaced"""
    assert shelf.FORTRAN_Ω_model_pairs == dict(Ω_model='pairs', Ω_first=312*kHz, Ω_intrapair_gap=1.5*kHz, Ω_interpair_gap=15*kHz)
    assert shelf.FORTRAN_Ω_model_equal_spacing_simple == dict(Ω_model='equal spacing: simple', Ω_start=312*kHz, Ω_gap=7*kHz)
    assert shelf.DEFAULT_Ω_model_pairs == dict(Ω_model='pairs', Ω_first=305*kHz, Ω_intrapair_gap=2.5*kHz, Ω_interpair_gap=7*kHz)
    assert shelf.DEFAULT_Ω_model_equal_spacing == dict(Ω_model='equal spacing', Ω_mid=275*kHz, Ω_span=50*kHz)
    assert shelf.DEFAULT_Ω_model_equal_spacing_simple == dict(Ω_model='equal spacing: simple', Ω_start=305*kHz, Ω_gap=7*kHz)


def test_Ω_model_frequencies():
    labels = ['x1', 'y1', 'x2', 'y2']
    pairs = ΩModel('pairs', Ω_first=305*kHz, Ω_intrapair_gap=2.5*kHz, Ω_interpair_gap=7*kHz).frequencies(labels)
    assert np.allclose([pairs[_] / kHz for _ in labels], [305, 307.5, 298, 300.5], rtol=0, atol=1e-9)
    simple = ΩModel('equal spacing: simple', Ω_start=305*kHz, Ω_gap=7*kHz).frequencies(labels)
    assert np.allclose([simple[_] / kHz for _ in labels], [305, 298, 291, 284], rtol=0, atol=1e-9)
    spaced = ΩModel('equal spacing', Ω_mid=300*kHz, Ω_span=60*kHz).frequencies(labels)
    assert np.allclose([spaced[_] / kHz for _ in labels], [270, 290, 310, 330], rtol=0, atol=1e-9)
    # 1x1 equal-spacing comb sits at Ω_mid, not Ω_mid - Ω_span/2
    spaced_1 = ΩModel('equal spacing', Ω_mid=300*kHz, Ω_span=100*kHz).frequencies(['x1'])
    assert spaced_1['x1'] == pytest.approx(300*kHz, rel=1e-15)
    spaced_1z = ΩModel('equal spacing', Ω_mid=300*kHz, Ω_span=100*kHz).frequencies(['x1', 'z1'])
    assert spaced_1z == {'x1': pytest.approx(300*kHz, rel=1e-15)}
    assert set(ΩModel('degenerate', Ω0=250*kHz).frequencies(labels).values()) == {250*kHz}
    # z labels are left to MultiTrap
    assert 'z1' not in ΩModel('degenerate').frequencies(['x1', 'y1', 'z1'])


def test_multiband_model_shares_labels_over_bands():
    """5 labels over 2 bands: 3 in the first (evenly filling 200 ± 10), 2 in the second"""
    model = ΩModel('multiband', Ω_centers=[200*kHz, 300*kHz], Ω_spans=[20*kHz, 4*kHz])
    labels = ['x1', 'y1', 'x2', 'y2', 'x3']
    Ω = model.frequencies(labels)
    assert np.allclose([Ω[_] / kHz for _ in labels], [190, 200, 210, 298, 302], rtol=0, atol=1e-9)
    single = ΩModel('multiband', Ω_centers=[200*kHz, 300*kHz], Ω_spans=[20*kHz, 4*kHz]).frequencies(['x1', 'y1'])
    assert np.allclose([single['x1'] / kHz, single['y1'] / kHz], [200, 300], rtol=0, atol=1e-9)
    assert 'Ω_centers = [200., 300.] kHz' in model.description


def test_Ω_model_validation():
    with pytest.raises(ValueError):
        ΩModel('pears')
    with pytest.raises(ValueError):
        ΩModel('pairs', Ω_gap=1*kHz)
    with pytest.raises(ValueError):
        ΩModel('multiband', Ω_centers=[300*kHz])
    with pytest.raises(ValueError):
        ΩModel('custom')
    assert ΩModel.from_toy_params({'Ω_model': 'degenerate', 'Ω0': 1.0, 'toy_gx': 2.0}).params == {'Ω0': 1.0}


def test_multitrap_accepts_Ω_model_instance(make_mtrap):
    """Passing an ΩModel gives the same frequencies and attributes as the legacy dict form"""
    legacy = make_mtrap('2×2', ω_range=OMEGA_RANGE, toy_params=shelf.OFF_NODE_toy_params_pairs)
    params = {k: v for k, v in shelf.OFF_NODE_toy_params_pairs.items() if k not in ΩModel.KINDS['pairs']}
    params['Ω_model'] = ΩModel('pairs', **{k: shelf.OFF_NODE_toy_params_pairs[k] for k in ΩModel.KINDS['pairs']})
    modern = make_mtrap('2×2', ω_range=OMEGA_RANGE, toy_params=params)
    assert modern.Ωjn_dict == legacy.Ωjn_dict
    assert modern.Ω_model == legacy.Ω_model == 'pairs'
    assert modern.Ω_first == legacy.Ω_first == 305*kHz
    assert np.array_equal(modern.homodyne_spectrum(LAM), legacy.homodyne_spectrum(LAM))


def test_z_multiplier_described_once(make_mtrap):
    mtrap = make_mtrap('3×3', ω_range=OMEGA_RANGE, toy_params=shelf.OFF_NODE_toy_params_pairs)
    assert mtrap.Ω_model_description.count('Ωz_to_Ωx_multiplier') == 1
    assert mtrap.Ωjn_dict['z2'] == mtrap.Ωjn_dict['x2'] / 10


@pytest.mark.parametrize('toy_params, message', [
    ({'n_bath_dict': {'x_1': 5}}, "'n_bath_dict'] names ['x_1'], but the dimensions are ['x1', 'x2', 'x3']"),
    ({'Γ_heating_dict': {'X1': 5}}, "'Γ_heating_dict'] names ['X1']"),
    ({'Γjn_dict': {'x1': 1, 'x2': 1, 'x3': 1, 'y1': 1}}, "'Γjn_dict'] names ['y1']"),
    ({'Ω_model': 'custom', 'toy_Ωjn_dict': {'x1': 1, 'x2': 1, 'x3': 1, 'x4': 1}}, "'toy_Ωjn_dict'] names ['x4']"),
    ({'Ω_model': 'custom', 'toy_Ωjn_dict': {'x1': 1, 'x2': 0, 'x3': -1}}, 'zero or below for x2, x3'),
    ({'Ω_first': 10*kHz}, "change ['Ω_first', 'Ω_intrapair_gap', 'Ω_interpair_gap']"),
    ({'g_direct': {('x1', 'x2'): 2*kHz, ('x2', 'x1'): -2*kHz}}, "('x1', 'x2') in both orders"),
    ({'φn_dict': {2: 0.5}}, 'no phase for the traps [1, 3]'),
    ({'m': [1e-18, 2e-18]}, 'a list of 3 (one per bead)'),
    ({'m': [1e-18, 2e-18, 3e-18]}, "give the damping rates as 'toy_Γ' or 'Γjn_dict'"),
])
def test_toy_params_that_would_be_misread_are_refused(toy_params, message):
    with pytest.raises(ValueError, match=re.escape(message)):
        MultiTrap(num_traps=3, Cartesian_axes_per_trap=1, toy_params=toy_params, ω_range=OMEGA_RANGE)


def test_tweezer_phases_belong_to_their_traps_in_any_order_of_the_keys():
    phases = {1: 0.0, 3: 0.2, 2: 0.9}
    mtrap = MultiTrap(num_traps=3, Cartesian_axes_per_trap=1, toy_params={'φn_dict': phases}, ω_range=OMEGA_RANGE)
    assert list(mtrap.φns) == [0.0, 0.9, 0.2]
    assert mtrap.δφnm_dict == {'δφ1,2': 0.9, 'δφ1,3': 0.2, 'δφ2,3': 0.7}


# --------------------------------------------------------------------------------------------------
# info strings, ω ranges, spectra bookkeeping
# --------------------------------------------------------------------------------------------------
def test_toy_info_str_shows_custom_couplings(make_mtrap):
    custom = make_mtrap('2×2', ω_range=OMEGA_RANGE, toy_params=shelf.PHASE_EQUAL_toy_params)
    assert 'N/A: custom gjn_dict' in custom.toy_params_info_str
    assert 'gy2 = -37.00000 kHz' in custom.toy_params_info_str
    assert 'gx = 0.00000 kHz' not in custom.toy_params_info_str
    default = make_mtrap('2×2', ω_range=OMEGA_RANGE, toy_params=shelf.OFF_NODE_toy_params_pairs)
    assert 'gx = -40.00000 kHz' in default.toy_params_info_str
    assert 'custom gjn_dict' not in default.toy_params_info_str


def test_stitched_ω_ranges(make_mtrap):
    """A list of ranges is stitched into one sorted, duplicate-free grid; spectra are pointwise"""
    coarse = np.arange(250, 320, 5.0) * kHz
    fine = np.arange(295, 305, 0.5) * kHz
    stitched = make_mtrap('1×2', ω_range=[coarse, fine], toy_params=shelf.OFF_NODE_toy_params_pairs)
    expected = np.unique(np.concatenate([coarse, fine]))
    assert np.array_equal(stitched.ω_range, expected)
    assert len(stitched.ω_ranges) == 2
    assert stitched.ω_step == coarse[1] - coarse[0]
    single = make_mtrap('1×2', ω_range=expected, toy_params=shelf.OFF_NODE_toy_params_pairs)
    assert np.array_equal(stitched.homodyne_spectrum(LAM), single.homodyne_spectrum(LAM))
    # a single array is used as given
    assert single.ω_range is expected


def test_setting_ω_range_recomputes_the_cached_spectra(make_mtrap):
    """The cached spectrum arrays follow a new ω_range instead of keeping the old grid (#171)"""
    mtrap = make_mtrap('2×2', ω_range=np.arange(125, 165, 0.5) * kHz)
    assert mtrap.position_power_spectra_array.shape == (80, 4)
    assert mtrap.position_cross_spectra_array.shape == (80, 4, 4)
    finer = np.arange(125, 165, 0.1) * kHz
    mtrap.ω_range = finer
    assert mtrap.position_power_spectra_array.shape == (400, 4)
    assert mtrap.position_cross_spectra_array.shape == (400, 4, 4)
    assert mtrap.homodyne_spectrum(LAM).shape == (400,)
    fresh = make_mtrap('2×2', ω_range=finer)
    np.testing.assert_array_equal(mtrap.position_power_spectra_array, fresh.position_power_spectra_array)
    # the segments and the step follow too
    mtrap.ω_range = [np.arange(125, 130, 1.0) * kHz, np.arange(129, 131, 0.5) * kHz]
    assert len(mtrap.ω_ranges) == 2 and mtrap.ω_step == pytest.approx(1.0 * kHz)
    assert mtrap.position_power_spectra_array.shape == (len(mtrap.ω_range), 4)


def test_multitrap_is_immutable_after_construction_except_ω_range(make_mtrap):
    """The drift matrix is built once, so its inputs cannot change behind it (#171)"""
    mtrap = make_mtrap('2×2', ω_range=OMEGA_RANGE, φn_dict={2: 30 * π / 180})
    drift = mtrap.drift_matrix.copy()
    with pytest.raises(AttributeError, match='immutable after construction'):
        mtrap.cavity.Δ *= 2
    for name, value in (('cavity', Cavity()), ('traps', list(mtrap.traps)), ('photon_recoil', False), ('brownian_bath', True)):
        with pytest.raises(AttributeError, match='immutable after construction'):
            setattr(mtrap, name, value)
    np.testing.assert_array_equal(mtrap.drift_matrix, drift)
    # the detection settings are read only when a spectrum is calculated, so they can change
    mtrap.cavity.θhom = 0.3
    mtrap.cavity.detected_port = 0
    # a cavity that belongs to no MultiTrap stays mutable
    cavity = Cavity()
    cavity.Δ = -300 * kHz
    assert cavity.Δ == -300 * kHz


@pytest.mark.parametrize('build, message', [
    (lambda: MultiTrap(num_traps=1, Cartesian_axes_per_trap=2, beads=[Bead(Φ=0.8)]), 'the axes z1 are left out'),
    (lambda: MultiTrap(num_traps=1, toy_params=dict(shelf.PHASE_DEPENDENT_toy_params, typo=1)), 'typo'),
    (lambda: MultiTrap(num_traps=2, tweezers=[Tweezer(), Tweezer(λ=1550*nm)]), 'different wavelengths'),
    (lambda: MultiTrap.from_nonlinear_equilibrium(num_traps=1, gas_kwargs=dict(T=1e-6), brownian_bath=True), 'brownian_bath'),
])
def test_warnings_of_the_construction_point_at_the_line_of_the_user(build, message):
    with pytest.warns(LevisimWarning, match=message) as caught:
        build()
    assert {warning.filename for warning in caught} == {__file__}


def charged_pair(beads=None, **kwargs):
    """The x motions of two charged particles, 5 μm apart across the cavity axis"""
    return MultiTrap(
        num_traps=2, Cartesian_axes_per_trap=1, beads=beads or [Bead(charge=80), Bead(charge=80)], ω_range=OMEGA_RANGE,
        trap_positions=[(0, 0, 0), (3.5*μm, -3.5*μm, 0)], dropped_axis_warning=False, **kwargs,
    )


@pytest.mark.parametrize('edit, changed', [
    (lambda mtrap: setattr(mtrap, 'interactions', [Coulomb()]), 'interactions'),
    (lambda mtrap: setattr(mtrap.traps[0].tweezer, 'Power', 0.3), 'traps[0].fields (tweezer included)'),
    (lambda mtrap: setattr(mtrap.traps[0].gas, 'P', 5*mbar), 'gas'),
    (lambda mtrap: setattr(mtrap.traps[1].bead, 'Φ', 0.7), 'traps[1].bead'),
    (lambda mtrap: setattr(mtrap.traps[1], 'position', np.zeros(3)), 'traps[1]'),
    (lambda mtrap: mtrap.traps.append(mtrap.traps[0]),
     'traps[2].bead, traps[2].fields (tweezer included), traps[2].gas, traps[2], traps[2].override_Ω_dict'),
    (lambda mtrap: setattr(mtrap.traps[1], 'override_Ω_dict', {'x': 130*kHz}), 'traps[1].override_Ω_dict'),
    (lambda mtrap: setattr(mtrap.dimensions['x2'], 'Ω', 130*kHz), "dimensions['x2']"),
    (lambda mtrap: setattr(mtrap, 'mechanical_coupling_matrix', np.zeros((2, 2))), 'mechanical_coupling_matrix'),
])
def test_an_edit_after_the_matrices_are_built_is_reported(edit, changed, levisim_warnings):
    """The drift matrix is built once: a later edit of its inputs is missing from the spectra, which say so"""
    mtrap = charged_pair(interactions=[OpticalBinding()])
    before = mtrap.homodyne_spectrum(LAM)
    assert not levisim_warnings
    edit(mtrap)
    np.testing.assert_array_equal(mtrap.homodyne_spectrum(LAM), before)
    [message] = levisim_warnings
    assert f'was built before the change of {changed}, so its drift and noise matrices' in message


@pytest.mark.parametrize('interaction, name, value', [
    (OpticalBinding(), 'order', 'self_consistent'), (Casimir(), 'model', 'proximity_force'),
])
def test_an_edit_of_the_interaction_that_the_user_holds_is_reported(interaction, name, value, levisim_warnings):
    """The MultiTrap has a copy of an interaction that takes its traps, which such an edit does not reach"""
    assert hasattr(interaction, name)
    mtrap = charged_pair(interactions=[interaction])
    mtrap.homodyne_spectrum(LAM)
    assert not [message for message in levisim_warnings if 'was built before' in message]
    setattr(interaction, name, value)
    mtrap.homodyne_spectrum(LAM)
    assert [message for message in levisim_warnings if 'was built before the change of interactions' in message]


def test_no_edit_is_reported_in_ordinary_use(levisim_warnings):
    """A second, different system with the same particles and interactions, a copy, and new detection settings"""
    beads, interactions = [Bead(charge=80), Bead(charge=80)], [OpticalBinding(), Coulomb(), Casimir()]
    first = charged_pair(beads, interactions=interactions)
    second = charged_pair(
        beads, interactions=interactions, φn_dict={2: 1.0}, gas_kwargs=dict(T=4.0), tweezer_phase_sign_convention=-1,
    )
    second.cavity.θhom, second.ω_range = 0.3, OMEGA_RANGE[:5]
    for mtrap in (first, second, deepcopy(first)):
        mtrap.homodyne_spectrum(LAM)
        mtrap.mechanical_coupling_matrix = 2 * mtrap.mechanical_coupling_matrix
        mtrap.setup_linear_amplifier_model_matrices()
        mtrap.homodyne_spectrum(LAM)
    assert not [message for message in levisim_warnings if 'was built before' in message]


def test_rebuilding_the_matrices_drops_the_cached_results(make_mtrap):
    """setup_linear_amplifier_model_matrices() after a change must not leave stale eigenvalues"""
    mtrap = make_mtrap('2×2', ω_range=OMEGA_RANGE, toy_params=shelf.OFF_NODE_toy_params_pairs)
    before = mtrap.drift_eigenvalues.copy()
    mtrap.mechanical_coupling_matrix = mtrap.mechanical_coupling_matrix + 5 * kHz * (1 - np.eye(4))
    mtrap.setup_linear_amplifier_model_matrices()
    assert not np.allclose(mtrap.drift_eigenvalues, before)
    np.testing.assert_array_equal(np.sort_complex(mtrap.drift_eigenvalues), np.sort_complex(np.linalg.eigvals(mtrap.drift_matrix)))


def test_hybridisation_function_table_matches_direct_evaluation(make_mtrap):
    """The per-ω table gives exactly the values of evaluating each term directly"""
    mtrap = make_mtrap('2×2', ω_range=OMEGA_RANGE, toy_params=shelf.OFF_NODE_toy_params_pairs, load_in_power_series=True)
    ω = 301.3 * kHz
    R_values = mtrap.hybridisation_function_values(ω)
    assert len(R_values) == 4**2 - 4
    for term in mtrap.deranged_determinant_by_order[mtrap.evaluation_order]:
        assert np.isclose(
            mtrap.hybridisation_term_value(term, ω, R_values=R_values),
            mtrap.hybridisation_term_value(term, ω),
            rtol=1e-14,
            atol=0,
        )
    D = mtrap.derangement_matrix(ω)
    for (jn, km), R in R_values.items():
        assert D[mtrap.label_to_index[jn], mtrap.label_to_index[km]] == -R


def test_position_cross_spectra_array(make_mtrap):
    mtrap = make_mtrap('2×2', ω_range=OMEGA_RANGE, toy_params=shelf.PHASE_DEPENDENT_toy_params)
    Sqq = mtrap.position_cross_spectra_array
    n = mtrap.num_dimensions
    assert Sqq.shape == (len(OMEGA_RANGE), n, n)
    diagonal = np.real(np.einsum('wjj->wj', Sqq))
    assert np.allclose(diagonal, mtrap.position_power_spectra_array, rtol=1e-12, atol=0)
    assert np.allclose(Sqq, np.conjugate(np.swapaxes(Sqq, 1, 2)), rtol=1e-12, atol=0)
    csd = mtrap.position_cross_spectrum('x1', 'y2', LAM)
    jj, kk = mtrap.label_to_index['x1'], mtrap.label_to_index['y2']
    assert np.allclose(Sqq[:, jj, kk], csd, rtol=1e-12, atol=0)


@pytest.mark.parametrize('factor', [1 + 3e-12, 2, 0, np.nan])
def test_one_deviating_point_is_refused(factor):
    """The comparison of the calculation methods holds at every point, not in the mean or at most of the points"""
    A = 1 + np.random.default_rng(7).random((1000, 2))
    B = A * (1 + 5e-13)
    assert_arrays_agree_within_threshold({'A': A, 'B': B})
    B[3, 0] *= factor
    with pytest.raises(RelativeDifferenceTooHigh, match='at 1 of 2000 points'):
        assert_arrays_agree_within_threshold({'A': A, 'B': B})
    plt.close('all')


# --------------------------------------------------------------------------------------------------
# Cavity
# --------------------------------------------------------------------------------------------------
def test_cavity_derived_properties_follow_their_inputs():
    """Changing an input after a derived property was read must not leave it stale"""
    cavity = Cavity(Δ=-450*kHz, L=0.96e-2, Finesse=40_000)
    _ = cavity.info_str
    cavity.Finesse = 20_000
    assert cavity.κ == π * c / (20_000 * cavity.L)
    cavity.Δ = -300*kHz
    assert cavity.ω == cavity.ωtw + 300*kHz
    assert cavity.k == cavity.ω / c
    assert cavity.E0 == np.sqrt(ħ * cavity.ω / (2 * ε0 * cavity.V))


# --------------------------------------------------------------------------------------------------
# Issue #104 / #105 regression tests
# --------------------------------------------------------------------------------------------------
def test_cavity_extra_heating_on_brownian_bath_is_symmetric(make_mtrap):
    """extra_heating on 'cavity' must add 2*rate to both cavity quadratures even when brownian_bath=True"""
    from levisim.multiphysics.covariance import quadrature_matrices

    mtrap = make_mtrap('1×1', ω_range=OMEGA_RANGE, toy_params=shelf.OFF_NODE_toy_params_equal_spacing_simple, brownian_bath=True)
    _, D_base = quadrature_matrices(mtrap)
    rate_c, rate_m = 5.0 * kHz, 3.0 * kHz
    _, D_heated = quadrature_matrices(mtrap, extra_heating={'cavity': rate_c, 'x1': rate_m})
    ΔD = D_heated - D_base
    # Cavity mode (indices 0, 1): symmetric 2*rate_c on both quadratures
    assert ΔD[0, 0] == pytest.approx(2 * rate_c, rel=1e-12)
    assert ΔD[1, 1] == pytest.approx(2 * rate_c, rel=1e-12)
    # Mechanical mode x1 (indices 2, 3): Brownian momentum-only 4*rate_m
    assert ΔD[2, 2] == pytest.approx(0.0, abs=1e-15)
    assert ΔD[3, 3] == pytest.approx(4 * rate_m, rel=1e-12)


def test_dimension_zero_temperature_and_info_str(make_mtrap):
    """Dimension with T=0 must not raise ZeroDivisionError and info_str must format missing gxz/gyz"""
    from levisim.multiphysics.dimension import Dimension

    mtrap = make_mtrap('1×2', ω_range=OMEGA_RANGE, toy_params=shelf.OFF_NODE_toy_params_pairs)
    dim = Dimension(mtrap, 'x1', φ=0.0, T=0.0, m=1e-18, Ω=100 * kHz, Γ=1.0 * kHz, g=0.0, gxy=0.0)
    assert dim.noise_phonons_exact == 0.0
    assert dim.noise_phonons_approx == 0.0
    assert 'gxz = 0.00000 kHz' in dim.info_str
    assert 'gyz = 0.00000 kHz' in dim.info_str


def test_dimension_H_dag_2_matches_K_2(make_mtrap):
    """Dimension.N_2('H_dag', ω) and N_2('U_dag', ω) must agree with N_2('K', ω)"""
    mtrap = make_mtrap('2×1', ω_range=OMEGA_RANGE, toy_params=shelf.PHASE_DEPENDENT_toy_params)
    dim = mtrap.dimensions['x1']
    ω = 300 * kHz
    assert np.isclose(dim.N_2('H_dag', ω), dim.N_2('K', ω), rtol=1e-12, atol=0)
    assert np.isclose(dim.N_2('U_dag', ω), dim.N_2('K', ω), rtol=1e-12, atol=0)


def test_invalid_thresholds_and_filter():
    """invalid difficulty_level and filter_type raise ValueError"""
    from _array_compare import threshold_for_difficulty_level
    from levisim.core.utils import apply_filter

    with pytest.raises(ValueError, match='Unknown difficulty_level'):
        threshold_for_difficulty_level('impossible')

    with pytest.raises(ValueError, match='Unknown filter_type'):
        apply_filter(np.zeros(100), 500e3, 100e3, 'chebyshev', 10e3, plot=False)


def test_experiment_time_array_matches_num_samples(tmp_path):
    """Experiment.time_array has length num_samples matching Trace.time_array"""
    from scipy.io import savemat
    from levisim.data.experiment import Experiment

    n = 128
    mat = tmp_path / 'sample.mat'
    savemat(mat, {
        'Length': np.array([[n]]),
        'Tinterval': np.array([[1e-6]]),
        'A': np.zeros((n, 1)),
        'B': np.zeros((n, 1)),
        'D': np.zeros((n, 1)),
    })
    exp = Experiment(str(mat))
    assert len(exp.time_array) == n
    np.testing.assert_allclose(exp.time_array, exp.traces['x'].time_array)


def test_same_trap_xy_z_pairs_in_K_P_via_Pj_and_M_norm_variants():
    """Same-trap x/y–z quadrature-orthogonal pairs are included in Dimension.K/K_2, P_via_Pj, and M_norm_2..N_2."""
    from levisim.core.units import Hz, K
    from levisim.multiphysics.multitrap import MultiTrap

    mt3 = MultiTrap(
        num_traps=1, Cartesian_axes_per_trap=3,
        toy_params={
            'Ω_model': 'custom',
            'toy_Ωjn_dict': {'x1': 150 * kHz, 'y1': 120 * kHz, 'z1': 30 * kHz},
            'use_Γ_formula': False,
            'Γjn_dict': {'x1': 100 * Hz, 'y1': 100 * Hz, 'z1': 100 * Hz},
            'gjn_dict': {'x1': -10 * kHz, 'y1': -8 * kHz, 'z1': 5 * kHz},
            'T': 300 * K,
        },
        cavity_kwargs={'Δ': -100 * kHz, 'κ': 100 * kHz},
        ω_range=np.array([100 * kHz]),
        load_in_power_series=False,
    )
    w = 100 * kHz
    P_exact = mt3.P(w)
    assert np.isclose(mt3.P_via_Pj(w), P_exact, rtol=1e-12)
    assert np.isclose(mt3.P_via_Pj_2(w), P_exact, rtol=1e-12)
    assert np.isclose(mt3.P_via_Pjk(w), P_exact, rtol=1e-12)
    M_exact = mt3.M_norm(w)
    for fn in (mt3.M_norm_2, mt3.M_norm_3, mt3.M_norm_4, mt3.M_norm_5, mt3.M_norm_6, mt3.M_norm_7,
               mt3.M_norm_2_2, mt3.M_norm_3_2, mt3.M_norm_4_2, mt3.M_norm_5_2, mt3.M_norm_6_2, mt3.M_norm_7_2):
        assert np.isclose(fn(w), M_exact, rtol=1e-12, atol=0)
    for opt in ('K', 'H', 'U', 'H_dag', 'U_dag'):
        assert np.isclose(mt3.M_norm_N(opt, w), M_exact, rtol=1e-12, atol=0)
        assert np.isclose(mt3.M_norm_N_2(opt, w), M_exact, rtol=1e-12, atol=0)


def test_noise_phonons_with_cooling_uses_bose_einstein():
    """Dimension.noise_phonons_with_cooling uses Bose–Einstein noise_phonons_exact at cryogenic T."""
    from levisim.core.units import Hz, K
    from levisim.multiphysics.multitrap import MultiTrap

    mt = MultiTrap(
        num_traps=1, Cartesian_axes_per_trap=1,
        toy_params={
            'Ω_model': 'custom',
            'toy_Ωjn_dict': {'x1': 150 * kHz},
            'use_Γ_formula': False,
            'Γjn_dict': {'x1': 10 * Hz},
            'gjn_dict': {'x1': 0.0},
            'T': 1e-6 * K,
        },
        cavity_kwargs={'Δ': -150 * kHz, 'κ': 60 * kHz},
        ω_range=np.array([150 * kHz]),
        load_in_power_series=False,
    )
    d = mt.dimensions['x1']
    assert d.noise_phonons_with_cooling == pytest.approx(d.noise_phonons_exact, rel=1e-14, abs=0)
    assert d.noise_phonons_with_cooling < 1e-2 * d.noise_phonons_approx


def test_compare_Rjk_calculations_includes_coupling_phase_offset():
    """compare_Rjk_calculations=True succeeds on off-node physical MultiTrap with cavity_dispersive_coupling=True."""
    from levisim.multiphysics.multitrap import MultiTrap
    from levisim.physics.bead import Bead
    from levisim.physics.tweezer import Tweezer

    mt = MultiTrap(
        num_traps=2,
        beads=[Bead(Φ=π / 4), Bead(Φ=π / 3)],
        tweezers=[Tweezer(φ=np.deg2rad(10), θ=π / 2), Tweezer(φ=np.deg2rad(70), θ=π / 2)],
        cavity_kwargs={'Δ': -250 * kHz},
        Cartesian_axes_per_trap=3,
        ω_range=np.array([100 * kHz]),
        compare_Rjk_calculations=True,
        load_in_power_series=False,
    )
    for a in ('x1', 'y1', 'z1'):
        for b in ('x1', 'y1', 'z1', 'x2', 'y2', 'z2'):
            if a != b:
                val = mt.hybridisation_function_value(a, b, 100 * kHz)
                assert np.isfinite(val)


def test_compare_Rjk_calculations_with_a_libration():
    """The other forms of Rjk are written out for x, y and z: pairs with a libration are not compared"""
    ellipsoid = Ellipsoid(a=50*nm, b=80*nm, c=65*nm, Φ=0.25*π)
    compared, plain = (
        MultiTrap(
            num_traps=1, Cartesian_axes_per_trap=('x', 'y', 'α'), beads=[ellipsoid], ω_range=[100*kHz],
            dropped_axis_warning=False, compare_Rjk_calculations=compare,
        ).homodyne_spectrum(QuantumLinearTheoryMethod.NUMERICAL_HYBRIDISATION)
        for compare in (True, False)
    )
    np.testing.assert_allclose(compared, plain, rtol=1e-12, atol=0)
