"""
Time-domain covariance dynamics, the multi-tone (Floquet) drive and the two-tone entanglement scheme

The anchors, in order of how much they rely on the new code:
  1. levisim's own single-tone drift matrix, solved as a Lyapunov equation, reproduces the
     published 2D coherent-scattering state of Deplano et al., Nat. Commun. 16, 4215 (2025).
  2. MultiToneDrive with ONE tone is that same model moved to the cavity frame.
  3. With two tones, limits with known answers: the ideal limit is the two-mode squeezed vacuum,
     the RWA is exact when sidebands are resolved, degenerate modes leave a dark mode, a blue
     tone stronger than the red one amplifies, and the published noise level does not entangle.
  4. Every term of the RWA model against the full model with sidebands so far resolved that the
     two must agree, for unequal couplings.
"""
import warnings

import numpy as np
import pytest

from levisim.core.constants import kB, π, ħ
from levisim.core.units import cm, kHz, mbar, nm
from levisim.core.warnings import LevisimWarning
from levisim.analysis.gaussian_states import (
    common_phase_averaged,
    gaussian_discord,
    is_entangled,
    is_physical,
    log_negativity,
    purity,
    symplectic_occupations,
)
from levisim.multiphysics import MultiTrap
from levisim.multiphysics.covariance import (
    dimension_covariance,
    quadrature_drift_matrix,
    steady_state_covariance,
)
from levisim.multiphysics.multitone import MultiToneDrive, Tone, common_period
from levisim.multiphysics.two_tone import (
    DEPLANO2025,
    analytic_log_negativity,
    analytic_optimum,
    analytic_threshold_cooperativity,
    bogoliubov_coefficients,
    bogoliubov_occupations,
    deplano2025_multitrap,
    quantum_cooperativity,
    two_tone_drive,
    two_tone_rwa_steady_state,
    two_tone_steady_state,
)
from levisim.physics import Bead, Tweezer


def rwa_log_negativity(mtrap, ratio, **kwargs):
    stable, _, V = two_tone_rwa_steady_state(mtrap, ratio, **kwargs)
    return log_negativity(V) if stable else np.nan


# ----------------------------------------------------------------------------------------------
# 1. single tone
# ----------------------------------------------------------------------------------------------
def _sorted_eigenvalues(M):
    vals = np.linalg.eigvals(M)
    return vals[np.lexsort((vals.real, vals.imag))]


@pytest.mark.parametrize('system', ['1×2', '2×2'])
def test_quadrature_drift_matrix_is_real(make_phase_dependent_mtrap, system):
    mtrap = make_phase_dependent_mtrap(system, load_in_power_series=False)
    A = quadrature_drift_matrix(mtrap.drift_matrix)
    assert np.isrealobj(A)
    assert A.shape == (mtrap.num_operators, mtrap.num_operators)
    # A is a unitary similarity transform of drift_matrix, so their spectra match
    np.testing.assert_allclose(_sorted_eigenvalues(A), _sorted_eigenvalues(mtrap.drift_matrix), rtol=1e-13, atol=1e-9)


def test_quadrature_drift_matrix_is_real_with_z_and_physical_couplings(make_mtrap):
    # the phase-dependent toy parameters only define x, y couplings, so use the physics model
    mtrap = make_mtrap('1×3')
    A = quadrature_drift_matrix(mtrap.drift_matrix)
    assert np.isrealobj(A)
    np.testing.assert_allclose(_sorted_eigenvalues(A), _sorted_eigenvalues(mtrap.drift_matrix), rtol=1e-13, atol=1e-9)


@pytest.mark.parametrize('brownian_bath, difference', [(True, 0.0055), (False, 0.035)])
def test_single_tone_steady_state_reproduces_deplano2025(brownian_bath, difference):
    """
    Published (Table 1 parameters, Eq. 4 and text): n_x = 0.55 ± 0.03, n_y = 0.74 ± 0.04,
    purity μ = 0.209 ± 0.013, discord D_X|Y = 0.0423 ± 0.0007, D_Y|X = 0.0471 ± 0.0012, and no
    entanglement. The paper's bath diffuses the momentum only: with brownian_bath=True its covariance
    matrix is met to the two decimals printed. The default bath diffuses both quadratures, which shifts
    single entries by up to 0.033.
    """
    mtrap = deplano2025_multitrap(brownian_bath=brownian_bath)
    V = dimension_covariance(mtrap, steady_state_covariance(mtrap), ['x1', 'y1'])
    published = np.array([
        [2.13, 0, -0.32, -0.59],
        [0, 2.07, 0.52, -0.34],
        [-0.32, 0.52, 2.47, 0],
        [-0.59, -0.34, 0, 2.48],
    ])
    np.testing.assert_allclose(V, published, rtol=0, atol=difference)
    np.testing.assert_allclose(symplectic_occupations(V), [0.55, 0.74], rtol=0, atol=0.008)
    assert purity(V) == pytest.approx(0.209, abs=0.0006)
    assert gaussian_discord(V, measured_mode=1) == pytest.approx(0.0423, abs=0.0003)
    assert gaussian_discord(V, measured_mode=0) == pytest.approx(0.0471, abs=0.0003)
    assert log_negativity(V) == 0


@pytest.mark.parametrize('Δ, parameters, occupations, published_purity', [
    (-111, (122170, 109370, 14130, 10370, 4030, 3050), (0.551, 0.740), 0.209),       # piezo voltage 0 V
    (-111, (122290, 108970, 14420, 10300, 3890, 2990), (0.514, 0.716), 0.219),       # 22.5 V
    (-110, (121610, 107640, 15160, 10060, 3250, 2520), (0.407, 0.626), 0.260),       # 35 V
])
def test_the_three_states_published_by_deplano2025(Δ, parameters, occupations, published_purity):
    """Supplement of the paper, Table I (Ω_x, Ω_y, g_x, g_y, Γ_x, Γ_y [Hz], Δ [kHz] in Fig. 1) and Table II (occupations, purity)"""
    Ωx, Ωy, gx, gy, Γx, Γy = (2*π*value for value in parameters)
    toy_params = {
        'Ω_model': 'custom', 'toy_Ωjn_dict': {'x1': Ωx, 'y1': Ωy}, 'gjn_dict': {'x1': -gx, 'y1': -gy}, 'use_Γ_formula': False, 'T': 300.0,
        'Γjn_dict': {'x1': Γx * np.expm1(ħ*Ωx/(kB*300)), 'y1': Γy * np.expm1(ħ*Ωy/(kB*300))},
    }
    mtrap = MultiTrap(num_traps=1, Cartesian_axes_per_trap=2, toy_params=toy_params, cavity_kwargs={'κ': 57*kHz, 'Δ': Δ*kHz}, brownian_bath=True)
    V = dimension_covariance(mtrap, steady_state_covariance(mtrap), ['x1', 'y1'])
    np.testing.assert_allclose(symplectic_occupations(V), occupations, rtol=0, atol=0.003)
    assert purity(V) == pytest.approx(published_purity, abs=0.001)


def test_heating_rates_are_the_fitted_ones():
    """The gas damping is chosen so that Γ_j·n_j(T) is the decoherence rate of the paper"""
    mtrap = deplano2025_multitrap()
    for label in ('x1', 'y1'):
        dimension = mtrap.dimensions[label]
        assert dimension.Γ * dimension.noise_phonons_exact == pytest.approx(DEPLANO2025[f'Γ{label[0]}_decoherence'], rel=1e-14, abs=0)


@pytest.mark.parametrize('system', ['1×2', '2×2'])
def test_one_tone_multitone_drive_is_levisims_model_in_the_cavity_frame(make_phase_dependent_mtrap, system):
    mtrap = make_phase_dependent_mtrap(system, load_in_power_series=False)
    V_levisim = steady_state_covariance(mtrap)
    drive = MultiToneDrive(mtrap, [Tone(Δ=mtrap.cavity.Δ)])
    steady_state = drive.periodic_steady_state(num_samples=4)
    assert steady_state.stable
    for V in steady_state.covariances:
        # every sampled covariance over the Floquet period must be a physical Gaussian state
        assert is_physical(V)
        # the frames differ only in the cavity's rotation, so the mechanical block is identical
        mechanical = slice(2, None)
        assert np.abs(V[mechanical, mechanical] - V_levisim[mechanical, mechanical]).max() < 2e-9 * np.abs(V_levisim).max()


def test_frame_offset_is_only_a_change_of_frame():
    """Tones at ω_c ∓ ν + s: the cavity frame and the frame rotating at ω_c + s give the same state"""
    mtrap = deplano2025_multitrap(Γ_scale=0.3, balanced=True)
    ν = (mtrap.dimensions['x1'].Ω + mtrap.dimensions['y1'].Ω) / 2
    tones = two_tone_drive(mtrap, 0.55, common_shift=ν/10)
    cavity_frame = MultiToneDrive(mtrap, tones)
    shifted_frame = MultiToneDrive(mtrap, tones, frame_offset=ν/10)
    assert np.isclose(cavity_frame.period, 10 * shifted_frame.period, atol=0)
    V_cavity_frame = cavity_frame.periodic_steady_state(num_samples=1).covariances[0]
    V_shifted_frame = shifted_frame.periodic_steady_state(num_samples=1).covariances[0]
    np.testing.assert_allclose(V_shifted_frame, V_cavity_frame, rtol=0, atol=4e-9)


def off_node_multitrap(Φ=π/2 - 0.3, **kwargs):
    """A 60 nm sphere at the standing-wave phase Φ of a cavity with κ/2π = 58 kHz"""
    return MultiTrap(
        num_traps=1, Cartesian_axes_per_trap=3, tweezers=[Tweezer(wx0=950*nm, wy0=1050*nm, θ=π/4)], beads=[Bead(r=60*nm, Φ=Φ)],
        gas_kwargs=dict(P=1e-9*mbar), cavity_kwargs=dict(Δ=-115*kHz, L=0.96*cm, Finesse=270_000), cavity_dispersive_coupling=False, **kwargs)


def test_one_tone_off_the_node_is_levisims_model():
    """The static cavity field of a physical MultiTrap is the one of a single tone of the full power at cavity.Δ: no warning"""
    mtrap = off_node_multitrap()
    with warnings.catch_warnings():
        warnings.simplefilter('error', LevisimWarning)
        drive = MultiToneDrive(mtrap, [Tone(Δ=mtrap.cavity.Δ)])
    V, V_levisim = drive.periodic_steady_state(num_samples=1).covariances[0], steady_state_covariance(mtrap)
    np.testing.assert_allclose(V[2:, 2:], V_levisim[2:, 2:], rtol=0, atol=2e-9*np.abs(V_levisim).max())


@pytest.mark.parametrize('static_cavity_shifts', [True, False])
def test_several_tones_with_the_static_field_of_one_warn(static_cavity_shifts):
    """Two tones build up another static field than the one tone of the MultiTrap, unless the particle is at a node"""
    off, node = (off_node_multitrap(Φ, static_cavity_shifts=static_cavity_shifts) for Φ in (π/2 - 0.3, π/2))
    calls = [
        lambda mtrap: MultiToneDrive(mtrap, two_tone_drive(mtrap, 0.5)),
        lambda mtrap: two_tone_steady_state(mtrap, 0.5, num_samples=1),
        lambda mtrap: two_tone_rwa_steady_state(mtrap, 0.5),
        lambda mtrap: MultiToneDrive(mtrap, [Tone(Δ=-120*kHz)]),
    ]
    for call in calls:
        with pytest.warns(LevisimWarning, match=r'5\.43e\+06 photons\) of ONE tone .*two_tone_traps') as record:
            call(off)
        assert len(record) == 1 and record[0].filename == __file__
        with warnings.catch_warnings():
            warnings.simplefilter('error', LevisimWarning)
            call(node)


def test_a_period_that_does_not_fit_the_tones_warns():
    """After half a period the coupling has the opposite sign: the drive looks unstable (1.015) although it is not (0.825)"""
    mtrap = deplano2025_multitrap(Γ_scale=1/3, balanced=True)
    tones = two_tone_drive(mtrap, 0.525)
    period = 2*π/tones[1].Δ
    with pytest.warns(LevisimWarning, match=r'holds 0\.500000 cycles of the frequency 115\.77 kHz, a phase mismatch of 3\.1 rad') as record:
        wrong = MultiToneDrive(mtrap, tones, period=period/2)
    assert record[0].filename == __file__
    assert not wrong.periodic_steady_state(1).stable
    with warnings.catch_warnings():
        warnings.simplefilter('error', LevisimWarning)
        default, twice = (MultiToneDrive(mtrap, tones, period=T).periodic_steady_state(1) for T in (None, 2*period))
    assert default.largest_multiplier == pytest.approx(0.8252, abs=1e-4)
    assert twice.largest_multiplier == pytest.approx(default.largest_multiplier**2, rel=1e-8, abs=0)
    np.testing.assert_allclose(twice.covariances[0], default.covariances[0], rtol=0, atol=1e-7)


def test_common_period():
    assert np.isclose(common_period([3*kHz, -3*kHz]), 1 / (3e3), atol=0)
    assert np.isclose(common_period([2*kHz, 3*kHz]), 1 / 1e3)
    with pytest.raises(ValueError):
        common_period([1*kHz, np.sqrt(2)*kHz], max_denominator=50)


# ----------------------------------------------------------------------------------------------
# 2. two tones: limits with known answers
# ----------------------------------------------------------------------------------------------
@pytest.mark.parametrize('num_samples', [5, 16])
def test_ideal_limit_is_the_two_mode_squeezed_vacuum(num_samples):
    """
    Negligible heating and resolved sidebands: E_N → 2r with tanh r = G_+/G_-, and empty Bogoliubov modes. (Four samples per
    period could not tell the rotating frame exp(iνt) from exp(-iνt).)
    """
    mtrap = deplano2025_multitrap(Γ_scale=1e-4, balanced=True, Ωx=1222.17*kHz, Ωy=1209.37*kHz)
    result = two_tone_steady_state(mtrap, 0.5, num_samples=num_samples)
    assert result.E_N == pytest.approx(2*np.arctanh(0.5), rel=2e-3, abs=0)
    assert max(result.bogoliubov) < 1e-3


def test_rwa_is_exact_when_sidebands_are_resolved():
    """κ/Ω̄ = 0.05: RWA and the full Floquet model agree. At the experiment's κ/Ω̄ ≈ 0.5 they do not."""
    resolved = deplano2025_multitrap(Γ_scale=0.3, balanced=True, Ωx=1222.17*kHz, Ωy=1209.37*kHz)
    assert two_tone_steady_state(resolved, 0.55, num_samples=5).E_N == pytest.approx(rwa_log_negativity(resolved, 0.55), rel=5e-3, abs=0)
    experiment = deplano2025_multitrap(Γ_scale=0.3, balanced=True)
    assert two_tone_steady_state(experiment, 0.55, num_samples=8).E_N < 0.76 * rwa_log_negativity(experiment, 0.55)


def test_analytic_estimate_matches_rwa_at_high_cooperativity():
    mtrap = deplano2025_multitrap(Γ_scale=0.03, balanced=True)
    C = quantum_cooperativity(mtrap)
    for ratio in [0.5, 0.65, 0.8]:
        assert analytic_log_negativity(np.arctanh(ratio), C) == pytest.approx(rwa_log_negativity(mtrap, ratio), rel=0.025, abs=0)


@pytest.mark.parametrize('fixed_total_power', [True, False])
def test_analytic_estimate_in_the_weak_coupling_limit(fixed_total_power):
    """Couplings ten times weaker leave its other assumptions: resolved Bogoliubov modes inside the cavity line"""
    Ω_mean = (DEPLANO2025['Ωx'] + DEPLANO2025['Ωy'])/2
    mtrap = deplano2025_multitrap(Γ_scale=3e-4, coupling_scale=0.1, balanced=True, Ωx=Ω_mean + 15*kHz, Ωy=Ω_mean - 15*kHz)
    for ratio in (0.5, 0.65, 0.8):
        estimate = analytic_log_negativity(np.arctanh(ratio), quantum_cooperativity(mtrap), fixed_total_power)
        assert estimate == pytest.approx(rwa_log_negativity(mtrap, ratio, fixed_total_power=fixed_total_power), rel=5e-3, abs=0)


@pytest.mark.parametrize('fixed_total_power', [True, False])
@pytest.mark.parametrize('C', [6.0, 30.0, 100.0, 1e10])
def test_analytic_optimum_is_the_maximum_of_the_analytic_estimate(C, fixed_total_power):
    """At any cooperativity: C = 1e10 has its maximum at r = 5.8 and 5.9"""
    r, E_N = analytic_optimum(C, fixed_total_power)
    scan = np.linspace(0.05, 8, 8001)
    values = [analytic_log_negativity(x, C, fixed_total_power) for x in scan]
    assert E_N == pytest.approx(max(values), abs=1e-6)
    assert r == pytest.approx(scan[np.argmax(values)], abs=1e-3)


def test_analytic_thresholds():
    assert analytic_threshold_cooperativity(fixed_total_power=True) == pytest.approx(2 + 2*np.sqrt(2), rel=1e-9, abs=0)
    assert analytic_threshold_cooperativity(fixed_total_power=False) == pytest.approx(4, rel=1e-9, abs=0)
    for fixed_total_power in (True, False):
        threshold = analytic_threshold_cooperativity(fixed_total_power)
        assert analytic_optimum(0.999*threshold, fixed_total_power)[1] == 0 < analytic_optimum(1.001*threshold, fixed_total_power)[1]


def test_published_noise_level_does_not_entangle():
    """At the Deplano et al. (2025) heating rates C ≈ 2.9, below every threshold"""
    mtrap = deplano2025_multitrap(balanced=True)
    assert quantum_cooperativity(mtrap) < analytic_threshold_cooperativity()
    for ratio in np.arange(0.1, 0.95, 0.1):
        result = two_tone_steady_state(mtrap, ratio, num_samples=4)
        assert result.stable and result.E_N == 0                     # E_N is 0 for an unstable drive too
        assert rwa_log_negativity(mtrap, ratio) == 0                 # nan if unstable


def test_a_third_of_the_published_heating_entangles():
    result = two_tone_steady_state(deplano2025_multitrap(Γ_scale=0.3, balanced=True), 0.55)
    assert result.stable
    assert 0.2 < result.E_N_min <= result.E_N_max < 0.3


def test_degenerate_modes_leave_a_dark_bogoliubov_mode():
    """For Ω_x = Ω_y the light does not see (b_x - b_y)/√2, which heats to the bath: x and y have half of its phonons each"""
    Ω = 115.77*kHz
    result = two_tone_steady_state(deplano2025_multitrap(Γ_scale=0.1, balanced=True, Ωx=Ω, Ωy=Ω), 0.5, num_samples=4)
    assert result.stable and 1 - 1e-9 < result.floquet_multiplier < 1
    assert result.E_N == 0
    np.testing.assert_allclose(result.mean_phonons, 0.5/np.expm1(ħ*Ω/(kB*300)), rtol=1e-3)


def test_blue_tone_stronger_than_red_amplifies():
    result = two_tone_steady_state(deplano2025_multitrap(Γ_scale=0.3, balanced=True), 1.2, num_samples=4)
    assert not result.stable
    assert result.floquet_multiplier > 1


def test_unsuppressed_intensity_beat_makes_the_trap_unstable():
    """Co-polarised tones beat at Ω_x + Ω_y; the trap must not see more than a few % of it"""
    mtrap = deplano2025_multitrap(Γ_scale=0.3, balanced=True)
    assert not two_tone_steady_state(mtrap, 0.55, beat_visibility=1.0, num_samples=4).stable
    weak = two_tone_steady_state(mtrap, 0.55, beat_visibility=0.1, num_samples=4)
    assert weak.stable and weak.E_N == 0
    assert two_tone_steady_state(mtrap, 0.55, beat_visibility=0.01, num_samples=8).E_N > 0.2


def test_only_the_tone_difference_is_critical():
    """The difference must match Ω_x + Ω_y to ~1 kHz; shifting both tones by 5 kHz costs little"""
    mtrap = deplano2025_multitrap(Γ_scale=0.3, balanced=True)
    E_N = two_tone_steady_state(mtrap, 0.55, num_samples=4).E_N
    # offset moves the tones apart symmetrically: the difference is off by 2 kHz
    assert two_tone_steady_state(mtrap, 0.55, offset=1*kHz, num_samples=4).E_N < 0.5 * E_N
    for shift in (-5*kHz, 5*kHz):
        assert two_tone_steady_state(mtrap, 0.55, common_shift=shift, num_samples=4).E_N > 0.85 * E_N
        assert rwa_log_negativity(mtrap, 0.55, common_shift=shift) > 0.9 * rwa_log_negativity(mtrap, 0.55)


def test_entanglement_does_not_depend_on_the_relative_tone_phase():
    """The relative phase only rotates the squeezed quadratures, which is a local unitary"""
    mtrap = deplano2025_multitrap(Γ_scale=0.3, balanced=True)
    values = [rwa_log_negativity(mtrap, 0.55, relative_phase=phase) for phase in (0.0, 1.3, 3.0)]
    np.testing.assert_allclose(values, values[0], rtol=1e-12)


def test_entanglement_needs_a_phase_reference():
    """Averaging the lab-frame state over the period (no phase reference) leaves it separable"""
    result = two_tone_steady_state(deplano2025_multitrap(Γ_scale=0.3, balanced=True), 0.55)
    assert all(is_entangled(V) for V in result.mechanical_covariances)
    assert not is_entangled(np.mean(result.mechanical_covariances, axis=0))
    assert not is_entangled(common_phase_averaged(result.mechanical_covariances[0]))


# ----------------------------------------------------------------------------------------------
# 3. unequal couplings: the Bogoliubov modes, and every term of the RWA model
# ----------------------------------------------------------------------------------------------
@pytest.mark.parametrize('ratio', [0.6, 0.8, 0.95])
def test_bogoliubov_modes_of_unequal_couplings(ratio):
    """
    G_x/G_y = 1.36: from the ratio 0.734 on, β_2 is a creation operator. Its mode has a phonon number like any other:
    (〈X²〉 + 〈P²〉)/4 - 1/2 with the quadratures X = u·X_y + v·X_x, P = u·P_y - v·P_x of the normalised combination
    """
    mtrap = deplano2025_multitrap(Γ_scale=0.1)
    u1, v1, u2, v2 = np.real(bogoliubov_coefficients(mtrap, ratio))
    assert u1**2 - v1**2 == pytest.approx(1, rel=1e-12, abs=0)
    assert u2**2 - v2**2 == pytest.approx(1 if ratio < 0.7339 else -1, rel=1e-12, abs=0)
    _, _, V = two_tone_rwa_steady_state(mtrap, ratio)
    X, P = np.array([[u1, 0, v1, 0], [v2, 0, u2, 0]]), np.array([[0, u1, 0, -v1], [0, -v2, 0, u2]])
    expected = (np.diag(X @ V @ X.T) + np.diag(P @ V @ P.T))/4 - 0.5
    np.testing.assert_allclose(bogoliubov_occupations(V, mtrap, ratio), expected, rtol=1e-9)


def test_a_steady_state_exists_until_the_blue_tone_is_as_strong_as_the_red_one():
    """Also where one Bogoliubov combination is heated by the cavity (ratios above G_y/G_x = 0.734)"""
    mtrap = deplano2025_multitrap(Γ_scale=0.1)
    for ratio, stable in ((0.74, True), (0.999, True), (1.001, False)):
        assert two_tone_steady_state(mtrap, ratio, num_samples=1).stable is stable
        assert two_tone_rwa_steady_state(mtrap, ratio)[0] == stable


def resolved_multitrap(g_xy=0.0):
    """Sidebands 100 times better resolved than in the experiment, G_x/G_y = 1.5, weak couplings and a tenth of the heating"""
    split = (DEPLANO2025['Ωx'] - DEPLANO2025['Ωy'])/2
    Ω_mean = 50*(DEPLANO2025['Ωx'] + DEPLANO2025['Ωy'])
    base = deplano2025_multitrap(Γ_scale=0.1, coupling_scale=0.3, gx_over_gy=1.5, Ωx=Ω_mean + split, Ωy=Ω_mean - split)
    labels = ('x1', 'y1')
    toy_params = {
        'Ω_model': 'custom', 'toy_Ωjn_dict': {label: base.dimensions[label].Ω for label in labels}, 'use_Γ_formula': False, 'T': 300.0,
        'Γjn_dict': {label: base.dimensions[label].Γ for label in labels}, 'gjn_dict': {label: base.dimensions[label].g for label in labels},
        'toy_gxy': g_xy,
    }
    return MultiTrap(num_traps=1, Cartesian_axes_per_trap=2, toy_params=toy_params,
                     cavity_kwargs={'κ': DEPLANO2025['κ'], 'Δ': DEPLANO2025['Δ']})


@pytest.mark.parametrize('g_xy, tones', [
    (0.0, dict(common_shift=6*kHz)),
    (0.0, dict(beat_visibility=1e-4, relative_phase=1.1)),
    (0.0, dict(offset=0.5*kHz)),
    (-2*kHz, dict()),
    (-2*kHz, dict(common_shift=-4*kHz, beat_visibility=1e-4, relative_phase=1.1, offset=0.5*kHz)),
], ids=['common shift', 'trap beat', 'offset', 'exchange', 'all'])
def test_every_term_of_the_rwa_model(g_xy, tones):
    """The whole covariance matrix in the rotating frame against the full Floquet solution"""
    mtrap = resolved_multitrap(g_xy)
    full = two_tone_steady_state(mtrap, 0.5, **tones)
    stable, _, V = two_tone_rwa_steady_state(mtrap, 0.5, **tones)
    assert full.stable and stable
    np.testing.assert_allclose(np.mean(full.rotating_covariances, axis=0), V, rtol=0, atol=2e-3*np.abs(V).max())
    occupations = bogoliubov_occupations(V, mtrap, 0.5, tones.get('relative_phase', 0.0))
    np.testing.assert_allclose(full.bogoliubov, occupations, rtol=2e-3)


def test_bogoliubov_occupations_do_not_depend_on_the_tone_phase():
    mtrap = resolved_multitrap()
    occupations = [bogoliubov_occupations(two_tone_rwa_steady_state(mtrap, 0.5, relative_phase=phase)[2], mtrap, 0.5, phase)
                   for phase in (0.0, 1.1, 2.5)]
    np.testing.assert_allclose(occupations, [occupations[0]]*3, rtol=1e-9)


def test_rwa_state_is_the_same_for_both_baths():
    """Averaged over a rotation, momentum diffusion is diffusion of both quadratures at half the rate"""
    default, brownian = (two_tone_rwa_steady_state(deplano2025_multitrap(brownian_bath=bath), 0.6)[2] for bath in (False, True))
    np.testing.assert_allclose(brownian, default, rtol=0, atol=1e-12*np.abs(default).max())
