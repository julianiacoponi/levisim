"""
Photon-recoil heating in the quantum linear theory: MultiTrap(photon_recoil=...), on by default with
physical parameters

Reference numbers are those of the Delić et al., Science 367, 892 (2020) reproduction notebook
(notebooks/papers on branch round2/paper-reproductions), which added the same heating by hand
with paper_tools.recoil_heating_rates and paper_tools.add_heating.
"""
from copy import copy

import numpy as np
import pytest

from levisim.core.constants import c, kB, ε0, π, ħ
from levisim.core.units import cm, degrees, kHz, mbar, mW, nm, μm, μs
from levisim.core.warnings import LevisimWarning
from levisim.multiphysics.covariance import mode_index, steady_state_covariance
from levisim.multiphysics.decoherence import decoherence_budget
from levisim.multiphysics.multitrap import MultiTrap
from levisim.physics.bead import Bead
from levisim.physics.fields import HarmonicPotential
from levisim.physics.gas import Gas
from levisim.physics.materials import GOLD, SILICON
from levisim.physics.particle import Sphere, axis_angle_quaternion, quaternion_to_rotation_matrix
from levisim.physics.shapes import Ellipsoid, Spheroid
from levisim.physics.trap import MissingOpticalFieldError, Trap, noise_of_initial_energy
from levisim.physics.tweezer import Tweezer
from levisim.simulation import FreeSpaceSimulation, MultiParticleFreeSpaceSimulation, RigidBodySimulation
from levisim.simulation.nonlinear_cavity import NonlinearCavityModel


Ω_DELIC = {'x': 305*kHz, 'y': 275*kHz, 'z': 80*kHz}


def delic_multitrap(Δ_paper, P=1e-6*mbar, axes=3, photon_recoil=True):
    """Delić 2020 at the paper's detuning Δ_paper (> 0 is red there, so Δ = -Δ_paper here)"""
    return MultiTrap(
        tweezers=[Tweezer(Power=400*mW, λ=1064*nm, wx0=0.67*μm, wy0=0.77*μm, θ=90*degrees)],
        beads=[Bead(r=143/2*nm, ρ=1850.0, permittivity_model='Malitson', λ=1064*nm, Φ=π/2)],
        trap_kwargs=[dict(override_Ω_dict=Ω_DELIC)],
        Cartesian_axes_per_trap=axes,
        gas_kwargs=dict(P=P, T=300.0),
        cavity_kwargs=dict(L=1.07*cm, w=41.1*μm, Finesse=73_000, κ=193*kHz, Δ=-Δ_paper),
        photon_recoil=photon_recoil,
        ω_range=np.array([0.0, 1.0]),
    )


def beam_weight(tweezer):
    """2 + 5A²: c_z of a lossless particle whose dipole is perpendicular to the beam, A = 1 - 1/(k zR)"""
    zR = π * tweezer.wx0 * tweezer.wy0 / tweezer.λ
    return 2 + 5 * (1 - tweezer.λ / (2 * π * zR))**2


def occupation(mtrap, label):
    V = steady_state_covariance(mtrap)
    k = mode_index(mtrap, label)
    return (V[2*k, 2*k] + V[2*k + 1, 2*k + 1] - 2) / 4


def test_on_by_default_with_physical_parameters():
    mtrap = MultiTrap(num_traps=2, Cartesian_axes_per_trap=2)
    explicit = MultiTrap(num_traps=2, Cartesian_axes_per_trap=2, photon_recoil=True)
    assert mtrap.photon_recoil is True and set(mtrap.recoil_heating_rate_dict) == set(mtrap.labels)
    assert mtrap.quantum_factor_per_noise_operator == explicit.quantum_factor_per_noise_operator
    assert np.array_equal(mtrap.noise_matrix, explicit.noise_matrix)


def test_off_gives_the_gas_bath_alone():
    off = MultiTrap(num_traps=2, Cartesian_axes_per_trap=2, photon_recoil=False)
    assert off.photon_recoil is False and off.recoil_heating_rate_dict == {}
    gas_only = [off.quantum_factor_per_noise_operator[0], off.quantum_factor_per_noise_operator[1]]
    for label in off.labels:
        n = off.dimensions[label].noise_phonons_exact
        gas_only += [n + 1, n]
    assert off.quantum_factor_per_noise_operator == gas_only


def test_recoil_changes_the_noise_but_not_the_drift_matrix_or_its_stability():
    on = MultiTrap(num_traps=2, Cartesian_axes_per_trap=2)
    off = MultiTrap(num_traps=2, Cartesian_axes_per_trap=2, photon_recoil=False)
    assert np.array_equal(on.drift_matrix, off.drift_matrix)
    assert np.array_equal(np.linalg.eigvals(on.drift_matrix), np.linalg.eigvals(off.drift_matrix))
    assert not np.array_equal(on.noise_matrix, off.noise_matrix)
    # the light noise is untouched, every mechanical bath occupation is raised
    assert on.quantum_factor_per_noise_operator[:2] == off.quantum_factor_per_noise_operator[:2]
    assert all(a > b for a, b in zip(on.quantum_factor_per_noise_operator[2:], off.quantum_factor_per_noise_operator[2:]))


def test_off_by_default_with_toy_parameters():
    toy_params = dict(Ω_model='custom', toy_Ωjn_dict={'x1': 100*kHz}, gjn_dict={'x1': -10*kHz})
    mtrap = MultiTrap(num_traps=1, Cartesian_axes_per_trap=1, toy_params=toy_params)
    assert mtrap.photon_recoil is False and mtrap.recoil_heating_rate_dict == {}
    off = MultiTrap(num_traps=1, Cartesian_axes_per_trap=1, toy_params=toy_params, photon_recoil=False)
    assert mtrap.quantum_factor_per_noise_operator == off.quantum_factor_per_noise_operator


def test_default_is_left_out_with_a_warning_without_damping_but_explicit_true_raises():
    with pytest.warns(LevisimWarning, match='photon recoil heating is left out'):
        mtrap = MultiTrap(num_traps=1, Cartesian_axes_per_trap=2, gas_kwargs=dict(P=0.0))
    assert mtrap.photon_recoil is False and mtrap.recoil_heating_rate_dict == {}
    with pytest.raises(ValueError, match='needs a non-zero damping'):
        MultiTrap(num_traps=1, Cartesian_axes_per_trap=2, gas_kwargs=dict(P=0.0), photon_recoil=True)


def test_no_word_about_recoil_in_a_trap_without_light(levisim_warnings):
    """Nothing is left out where nothing recoils: a trap without light, and a tweezer that is switched off, need no damping"""
    trap = dict(fields=[HarmonicPotential.from_frequencies((3*kHz, 2*kHz, 1*kHz), Bead().m)], cavity_drive_tweezer=Tweezer(Power=0))
    kwargs = dict(tweezers=[None], beads=[Bead()], trap_kwargs=[trap], gas_kwargs=dict(P=0.0))
    dark = MultiTrap(**kwargs)
    assert set(dark.recoil_heating_rate_dict.values()) == {0.0}
    n = [dark.dimensions[label].noise_phonons_exact for label in dark.labels]
    assert dark.quantum_factor_per_noise_operator[2:] == [x for njn in n for x in (njn + 1, njn)]
    assert MultiTrap(**kwargs, photon_recoil=True).noise_matrix == pytest.approx(dark.noise_matrix, rel=1e-15, abs=0)
    assert not [message for message in levisim_warnings if 'recoil' in message]


def test_recoil_rates_match_the_delic_notebook():
    mtrap = delic_multitrap(315*kHz)
    rates = mtrap.recoil_heating_rate_dict
    # 5.60 kHz along x (the paper: 6 kHz calculated, 4.3 ± 1 kHz inferred)
    assert rates['x1'] / kHz == pytest.approx(5.5957, rel=1e-4)
    # c = (2, 1, 5.950) in this focus and x_zpf² ∝ 1/Ω
    c_z = beam_weight(mtrap.traps[0].tweezer)
    assert c_z == pytest.approx(5.950, abs=5e-4)
    assert rates['y1'] / rates['x1'] == pytest.approx(0.5 * Ω_DELIC['x'] / Ω_DELIC['y'], rel=1e-12, abs=0)
    assert rates['z1'] / rates['x1'] == pytest.approx(0.5 * c_z * Ω_DELIC['x'] / Ω_DELIC['z'], rel=1e-12)
    # the bath occupation is raised by Γ_rec/Γ, for both noise factors of each mode
    for label, Γ_rec in rates.items():
        index = mtrap.label_to_noise_index[label]
        n = mtrap.dimensions[label].noise_phonons_exact + Γ_rec / mtrap.dimensions[label].Γ
        assert mtrap.quantum_factor_per_noise_operator[index] == pytest.approx(n + 1, rel=1e-14)
        assert mtrap.quantum_factor_per_noise_operator[index + 1] == pytest.approx(n, rel=1e-14)
    # n_x at 315 kHz: 0.398 with recoil (measured 0.43 ± 0.03), 0.322 without (0.39756 with the static
    # polarisability in the cavity terms, levisim 0.1.x)
    assert occupation(mtrap, 'x1') == pytest.approx(0.39760, rel=1e-4)
    assert occupation(delic_multitrap(315*kHz, photon_recoil=False), 'x1') == pytest.approx(0.32189, rel=1e-4)


def test_recoil_limited_minimum_occupation():
    from scipy.linalg import solve_continuous_lyapunov
    from levisim.core.constants import kB
    Δs = np.arange(300, 326, 1.0) * kHz
    mtraps = [delic_multitrap(Δ, P=1e-9*mbar, axes=1) for Δ in Δs]
    n_x = np.array([occupation(mtrap, 'x1') for mtrap in mtraps])
    # 0.145 at 312-313 kHz; the paper's "< 1e-8 mbar" curve has 0.154 at 304 kHz
    assert n_x.min() == pytest.approx(0.1454, abs=5e-4)
    assert 310*kHz <= Δs[n_x.argmin()] <= 315*kHz
    # by hand: H/ħ = Δ a†a + Ω b†b + g(a + a†)(b + b†), losses κ and Γ, gas and light add Γn + Γ_rec phonons/s
    mtrap, Δ = mtraps[n_x.argmin()], Δs[n_x.argmin()]
    κ, Ω, g, Γ = mtrap.cavity.κ, mtrap.dimensions['x1'].Ω, mtrap.dimensions['x1'].g, mtrap.dimensions['x1'].Γ
    diffusion = Γ * (2/np.expm1(ħ*Ω / (kB*300.0)) + 1) + 2*mtrap.recoil_heating_rate_dict['x1']
    A = np.array([[-κ/2, Δ, 0, 0], [-Δ, -κ/2, -2*g, 0], [0, 0, -Γ/2, Ω], [-2*g, 0, -Ω, -Γ/2]])
    V = solve_continuous_lyapunov(A, -np.diag([κ, κ, diffusion, diffusion]))
    assert n_x.min() == pytest.approx((V[2, 2] + V[3, 3] - 2)/4, rel=1e-9, abs=0)


def test_rate_equals_photon_counting_estimate():
    """Γ_rec,j = (c_j/5)·R·k²·x_zpf² with R = σ_scat·I0/(ħω) the rate of scattered photons"""
    trap = delic_multitrap(315*kHz).traps[0]
    tweezer = trap.tweezer
    R = trap.σ_scattering * tweezer.I0 / (ħ * tweezer.ω)
    for axis, c_j in zip('xyz', (2, 1, beam_weight(tweezer))):
        estimate = c_j / 5 * R * tweezer.k**2 * ħ / (2 * trap.bead.m * trap.Ωj[axis])
        assert trap.photon_recoil_heating_rates[axis] == pytest.approx(estimate, rel=1e-12)


# --------------------------------------------------------------------------------------------------
# every light at the particle heats it
# --------------------------------------------------------------------------------------------------
TWEEZER_1064 = Tweezer(Power=150*mW, θ=0.8)
TWEEZER_1550 = Tweezer(Power=250*mW, λ=1550*nm, wx0=1.3*μm, wy0=1.4*μm, θ=0.8)
TWEEZER_976 = Tweezer(Power=300*mW, λ=976*nm, wx0=0.6*μm, wy0=0.7*μm, θ=0.8)


def heating_by_photons(tweezer, bead, Ωj, amplitude=1.0):
    """
    Heating rates (x, y, z) [phonons/s] by the photons that a lossless bead scatters from a tweezer, whose
    field at the bead is amplitude·E0: R = P_scat/ħω from Larmor's formula, with <Δp_j²> = (c_j/5)(ħk)² each
    """
    dipole = abs(tweezer.effective_polarisability(bead)) * amplitude * np.sqrt(4 * tweezer.Power / (π * ε0 * c * tweezer.wx0 * tweezer.wy0))
    ω = 2 * π * c / tweezer.λ
    R = ω**4 * dipole**2 / (12 * π * ε0 * c**3) / (ħ * ω)
    weights = np.array([2, 1, beam_weight(tweezer)]) / 5
    return R * weights * (ħ * ω / c)**2 / (2 * bead.m * ħ * np.asarray(Ωj))


@pytest.mark.parametrize('tweezers', [(TWEEZER_1064, TWEEZER_1550), (TWEEZER_1550, TWEEZER_1064)], ids=['1064 nm first', '1550 nm first'])
def test_every_tweezer_of_a_trap_heats_in_any_order(tweezers):
    bead = Bead(r=70*nm, Φ=0.6)
    trap = Trap(fields=list(tweezers), particle=bead)
    expected = sum(heating_by_photons(tweezer, bead, list(trap.Ωj.values())) for tweezer in tweezers)
    np.testing.assert_allclose(list(trap.photon_recoil_heating_rates.values()), expected, rtol=1e-10)
    np.testing.assert_allclose(np.diag(trap.field_noise_psd) / (2 * bead.m * ħ * np.array(list(trap.Ωj.values()))), expected, rtol=1e-10)

    mtrap = MultiTrap(
        num_traps=1, Cartesian_axes_per_trap=3, tweezers=[tweezers[0]], beads=[bead], gas_kwargs={'P': 1e-9},
        trap_kwargs=[{'extra_fields': [tweezers[1]], 'cavity_drive_tweezer': TWEEZER_1064}],
    )
    Ωj = [mtrap.dimensions[label].Ω for label in ('x1', 'y1', 'z1')]
    expected = sum(heating_by_photons(tweezer, bead, Ωj) for tweezer in tweezers)
    assert expected[0] == pytest.approx(17704, rel=1e-4)
    np.testing.assert_allclose(list(mtrap.recoil_heating_rate_dict.values()), expected, rtol=1e-10)
    budget = decoherence_budget(mtrap)
    np.testing.assert_allclose([budget[label]['photon_recoil'] for label in mtrap.labels], expected, rtol=1e-10)
    # the baths of the linear and of the nonlinear model: D = Γ(2n + 1) + 2Γ_rec per quadrature
    gas = np.array([dim.Γ * (2 * dim.noise_phonons_exact + 1) for dim in mtrap.dimensions.values()])
    np.testing.assert_allclose(NonlinearCavityModel(mtrap, damping='symmetric').diffusion_per_axis[0], gas + 2 * expected, rtol=1e-10)
    assert occupation(mtrap, 'x1') == pytest.approx(5.391, rel=1e-3)


@pytest.mark.parametrize('ζ', [1.0, 0.35])
def test_the_light_that_a_bead_only_scatters_into_the_cavity_heats_too(ζ):
    bead = Bead(r=62.5*nm)
    trap = Trap(tweezer=TWEEZER_976, bead=bead, cavity_drive_tweezer=TWEEZER_1064, cavity_drive_field_ratio=ζ)
    Ωj = list(trap.Ωj.values())
    trapping, driving = heating_by_photons(TWEEZER_976, bead, Ωj), heating_by_photons(TWEEZER_1064, bead, Ωj, amplitude=ζ)
    np.testing.assert_allclose(list(trap.photon_recoil_heating_rates.values()), trapping + driving, rtol=1e-10)
    np.testing.assert_allclose(np.diag(trap.field_noise_psd) / (2 * bead.m * ħ * np.array(Ωj)), trapping + driving, rtol=1e-10)
    # a drive tweezer of the trapping wavelength is the trapping light (MultiTrap copies tweezers)
    same = Trap(tweezer=TWEEZER_976, bead=bead, cavity_drive_tweezer=copy(TWEEZER_976), cavity_drive_field_ratio=ζ)
    np.testing.assert_allclose(list(same.photon_recoil_heating_rates.values()), trapping, rtol=1e-10)
    # the librations of a spheroid are heated by both as well
    spheroid = Spheroid(80*nm, 60*nm)
    torque = Trap(tweezer=TWEEZER_976, particle=spheroid).torque_noise_psd + ζ**2 * Trap(tweezer=TWEEZER_1064, particle=spheroid).torque_noise_psd
    both = Trap(tweezer=TWEEZER_976, particle=spheroid, cavity_drive_tweezer=TWEEZER_1064, cavity_drive_field_ratio=ζ)
    np.testing.assert_allclose(both.torque_noise_psd, torque, rtol=1e-12)
    assert both.torque_noise_psd[0, 0] > 0


@pytest.mark.parametrize('point, intensity', [((0.5, 0, 0), np.exp(-0.5)), ((0, 0, 0.5), 0.8), ((0.3, -0.2, 0.4), None)])
def test_recoil_of_a_trap_linearised_off_the_focus_follows_the_local_intensity(point, intensity):
    """point in units of (wx0, wy0, zR)"""
    tweezer, bead = Tweezer(), Bead()
    r0 = np.array(point) * [tweezer.wx0, tweezer.wy0, tweezer.zR]
    if intensity is None:
        w2 = 1 + 0.4**2
        intensity = np.exp(-2 * (0.3**2 + 0.2**2) / w2) / w2
    trap = Trap(tweezer=tweezer, bead=bead, linearisation_point=r0)
    np.testing.assert_allclose(trap.field_noise_psd, intensity * Trap(tweezer=tweezer, bead=bead).field_noise_psd, rtol=1e-12)
    expected = heating_by_photons(tweezer, bead, list(trap.Ωj.values()), amplitude=np.sqrt(intensity))
    np.testing.assert_allclose(list(trap.photon_recoil_heating_rates.values()), expected, rtol=1e-10)


def test_two_tweezers_of_one_wavelength_warn_that_they_would_interfere(levisim_warnings):
    trap = Trap(fields=[Tweezer(), Tweezer(Power=50*mW)])
    message, = [message for message in levisim_warnings if 'interfer' in message]
    assert '1064 nm' in message and 'recoil heating of the two are added' in message
    assert trap.photon_recoil_heating_rates['x'] > 0
    # crossed polarisations and different wavelengths do not interfere
    Trap(fields=[Tweezer(), Tweezer(polarisation=(1, 0))])
    Trap(fields=[TWEEZER_1064, TWEEZER_1550])
    assert len([message for message in levisim_warnings if 'interfer' in message]) == 1


def test_a_trap_without_light_has_no_recoil_rates():
    with pytest.raises(MissingOpticalFieldError):
        _ = Trap(fields=[HarmonicPotential(1e-6)]).photon_recoil_heating_rates


@pytest.mark.parametrize('angle_deg, expected_c', [
    (90.0, (2.0, 1.0)),
    (0.0, (1.0, 2.0)),
    (45.0, (1.5, 1.5)),
])
def test_recoil_polarisation_dependence(angle_deg, expected_c):
    """Rotating linear tweezer polarisation swaps (x, y) at 0° and gives c_x = c_y = 1.5 at 45°"""
    angle = np.radians(angle_deg)
    trap = Trap(tweezer=Tweezer(polarisation=(np.cos(angle), np.sin(angle))))
    rates = trap.photon_recoil_heating_rates
    # Γ_rec,j · Ω_j ∝ c_j for an isotropic sphere (same mass and k for all axes)
    weighted = np.array([rates[a] * trap.Ωj[a] for a in 'xyz'])
    c_z = beam_weight(trap.tweezer)
    np.testing.assert_allclose(c_z * weighted / weighted[2], (*expected_c, c_z), rtol=1e-12)


def recoil_noise_of_the_photons(trap):
    """
    Two-sided force noise [N²/Hz] of independent photons at the focus: the scattered ones leave with
    the emission pattern of the induced dipole, 3(1 - |p̂·n|²)/8π, and the ones lost by the beam each
    bring the momentum F_scattering/rate. Quadrature exact for the pattern times n_i n_j.
    """
    tweezer = trap.tweezer
    E = tweezer.E0 * np.asarray(tweezer.polarisation, dtype=complex)
    p = tweezer.lab_effective_polarisability(trap.bead) @ E
    scattered = tweezer.ω**4 * np.vdot(p, p).real / (12 * π * ε0 * c**3) / (ħ * tweezer.ω)
    lost = 0.5 * tweezer.ω * np.vdot(E, p).imag / (ħ * tweezer.ω)
    u, weights = np.polynomial.legendre.leggauss(4)
    φ = 2 * π * np.arange(8) / 8
    s = np.sqrt(1 - u**2)[:, None]
    n = np.stack([s * np.cos(φ), s * np.sin(φ), np.tile(u[:, None], 8)], axis=-1)
    pattern = 3 * (1 - np.abs(n @ p)**2 / np.vdot(p, p).real) / (8 * π) * weights[:, None] * 2 * π / 8
    S = scattered * (ħ * tweezer.k)**2 * np.einsum('ab,abi,abj->ij', pattern, n, n)
    S[2, 2] += trap.F_scattering(0, 0, 0)**2 / lost
    return S


@pytest.mark.parametrize('polarisation', [None, (1, 1), (np.cos(π/6), np.sin(π/6)), Tweezer.elliptical_polarisation(0.4, 0.7)])
@pytest.mark.parametrize('particle', [
    Bead(),
    Sphere(r=20*nm, material=GOLD),
    Ellipsoid(80*nm, 60*nm, 45*nm, material=SILICON, orientation=axis_angle_quaternion((1, 2, 0.5), 0.6)),
], ids=['silica bead', 'gold bead', 'tilted silicon ellipsoid'])
def test_recoil_noise_is_that_of_the_scattered_and_lost_photons(particle, polarisation):
    trap = Trap(tweezer=Tweezer() if polarisation is None else Tweezer(polarisation=polarisation), particle=particle)
    expected = recoil_noise_of_the_photons(trap)
    S = trap.tweezer.noise(particle)
    np.testing.assert_allclose(S, expected, rtol=0, atol=1e-12 * expected[2, 2])
    # and the heating rates are those of its diagonal
    for j, axis in enumerate('xyz'):
        rate = expected[j, j] / (2 * particle.m * ħ * trap.Ωj[axis])
        assert trap.photon_recoil_heating_rates[axis] == pytest.approx(rate, rel=1e-12)


def test_recoil_weights_of_a_focus_and_of_an_absorbing_particle():
    # plane-wave photons would give (2, 1, 7) for every lossless particle
    np.testing.assert_allclose(Tweezer().recoil_coefficients(Bead())[1], [2, 1, 6.4378], rtol=1e-5)
    # a gold bead absorbs 2.51 photons for every one it scatters
    gold = Trap(particle=Sphere(r=20*nm, material=GOLD))
    np.testing.assert_allclose(gold.tweezer.recoil_coefficients(gold.bead)[1], [2, 1, 17.57], rtol=1e-3)
    assert gold.photon_recoil_heating_rates['z'] / (2 * π) == pytest.approx(1.377e4, rel=1e-3)
    # polarisation between x and y: the recoil along x and y is anticorrelated
    for polarisation, correlation in (((1, 1), -1/3), ((np.cos(π/6), np.sin(π/6)), -0.29277)):
        S = Tweezer(polarisation=polarisation).noise(Bead())
        assert S[0, 1] / np.sqrt(S[0, 0] * S[1, 1]) == pytest.approx(correlation, rel=1e-4)


def test_photon_recoil_needs_physical_parameters():
    toy_params = dict(Ω_model='custom', toy_Ωjn_dict={'x1': 100*kHz}, gjn_dict={'x1': -10*kHz})
    with pytest.raises(ValueError, match='needs physical parameters'):
        MultiTrap(num_traps=1, Cartesian_axes_per_trap=1, toy_params=toy_params, photon_recoil=True)


# ----------------------------------------------------------------------------------------------
# Trap.theory, Trap.T_eff and the simulations without a cavity: left out unless it is asked for
# ----------------------------------------------------------------------------------------------
def cooled_trap(P=1e-8*mbar, recoil=False, **kwargs):
    trap = Trap(gas=Gas(P=P), β=0.0, Γ_fbx=3*kHz, Γ_fby=3*kHz, Γ_fbz=3*kHz, **kwargs)
    if recoil:
        trap.tweezer.noise_in_simulation = True
    return trap


def two_traps(trap, **run):
    other = cooled_trap(trap.gas.P, trap.tweezer.noise_in_simulation, position=(0, 10*μm, 0))
    X0 = run.pop('X0', np.zeros(6))
    return MultiParticleFreeSpaceSimulation(traps=[trap, other], X0=np.concatenate([X0, X0]), **run)


WITHOUT_CAVITY = {
    'Trap.theory': lambda trap, **run: trap.theory,
    'Trap.T_eff': lambda trap, **run: trap.T_eff,
    'FreeSpaceSimulation': lambda trap, **run: FreeSpaceSimulation(trap=trap, **run),
    'MultiParticleFreeSpaceSimulation, trap 1': two_traps,
    'RigidBodySimulation': lambda trap, **run: RigidBodySimulation(
        trap=trap, **{k: v for k, v in run.items() if k != 'X0'}, r0=run.get('X0', np.zeros(6))[:3]),
}


def recoil_warnings(messages):
    return [message for message in messages if 'leaves out the recoil of the photons' in message]


@pytest.mark.parametrize('owner', WITHOUT_CAVITY)
def test_leaving_out_a_recoil_that_matters_is_told(owner, levisim_warnings):
    """At 1e-8 mbar the recoil heats the z motion 25.6 times as much as the gas does, which nothing said"""
    run, make = dict(num_samples=4, Δt=0.01*μs, seed=1), WITHOUT_CAVITY[owner]
    trap = cooled_trap()
    ratio = trap.tweezer.noise(trap.bead)[2, 2] / trap.Sth
    assert ratio == pytest.approx(25.6, abs=0.05)
    make(trap, **run)
    [message] = recoil_warnings(levisim_warnings)
    assert message.startswith(owner + ' leaves out') and f'along z would have {1 + ratio:.3g} times the energy' in message
    # nothing to say when the recoil is included, small next to the gas, or small next to the motion there is
    told = len(levisim_warnings)
    make(cooled_trap(recoil=True), **run)
    make(cooled_trap(P=1e-5*mbar), **run)
    if 'Simulation' in owner:
        make(cooled_trap(), **run, X0=np.array([10*nm, 10*nm, 10*nm, 0, 0, 0]))
        make(cooled_trap(P=0.0), **run)       # a run without noise
    assert not recoil_warnings(levisim_warnings[told:])


def test_vacuum_without_the_recoil_is_told(levisim_warnings):
    """Without gas the recoil is the only noise, and T_eff = 0 K"""
    assert set(cooled_trap(P=0.0).T_eff.values()) == {0.0}
    [message] = recoil_warnings(levisim_warnings)
    assert 'it is the only noise of the motion along' in message


def test_rigid_body_without_recoil_is_told_about_the_librations(levisim_warnings):
    """
    The torque noise counts too, here for a particle that oscillates widely enough to hide the force noise. recoil=False is an
    answer, and a particle that also starts tilted has more energy than the recoil gives it
    """
    def run(tilt=0.0, **kwargs):
        particle = Spheroid(120*nm, 60*nm, orientation=axis_angle_quaternion((1, 0, 0), tilt - π/2))     # long axis along y
        return RigidBodySimulation(trap=cooled_trap(particle=particle), r0=(20*nm, 20*nm, 20*nm), num_samples=4, Δt=0.01*μs, seed=1, **kwargs)
    sim = run()
    R0 = quaternion_to_rotation_matrix(sim.particle.orientation)
    ratio = (R0.T @ sim.trap.tweezer.recoil_torque_noise(sim.particle) @ R0)[0, 0] / sim.angular_momentum_noise_psd[0, 0]
    [message] = recoil_warnings(levisim_warnings)
    assert ratio > 10 and f"about the particle's axis x would have {1 + ratio:.3g} times the energy; use recoil=True" in message
    run(recoil=False), run(recoil=True), run(tilt=0.1)
    assert len(recoil_warnings(levisim_warnings)) == 1


def test_the_switch_of_the_tweezer_adds_the_same_noise_everywhere():
    """noise_in_simulation = True on the tweezer: gas and recoil, in every simulation without a cavity, T_eff and theory"""
    trap = cooled_trap(recoil=True)
    expected = trap.Sth * np.eye(3) + trap.tweezer.noise(trap.bead)
    run = dict(num_samples=4, Δt=0.01*μs, seed=1)

    def momentum_noise(sim):
        G, S = sim.noise_matrix(), sim.noise_spectral_densities()
        return ((G * S) @ G.T)[3:6, 3:6]
    for sim in (FreeSpaceSimulation(trap=trap, **run), two_traps(trap, **run)):
        np.testing.assert_allclose(momentum_noise(sim), expected, rtol=1e-12, atol=1e-12*expected[0, 0])
    rigid = RigidBodySimulation(trap=trap, **run)
    np.testing.assert_allclose(rigid.momentum_noise_psd, expected, rtol=1e-12, atol=1e-12*expected[0, 0])
    asked = RigidBodySimulation(trap=cooled_trap(), recoil=True, **run)
    np.testing.assert_array_equal(asked.momentum_noise_psd, rigid.momentum_noise_psd)
    for i, axis in enumerate('xyz'):
        assert trap.T_eff[axis] == pytest.approx(expected[i, i] / (2 * trap.bead.m * kB * trap.Γj[axis]), rel=1e-12, abs=0)
        assert getattr(trap.theory, f'Sff{axis}') == pytest.approx(2 * expected[i, i], rel=1e-12, abs=0)     # one-sided


@pytest.mark.parametrize('Γ', [0.0, 1e-3, 40.0, 1e4, 1e9])
def test_noise_of_initial_energy(Γ):
    """dE/dt = -Γ E + S/2m from rest gives the energy that is left of the initial one"""
    m, energy, t = 2.0, 3.0, 0.02
    S = noise_of_initial_energy(energy, m, Γ, t)
    gained = S / (2*m) * (t if Γ == 0 else -np.expm1(-Γ*t) / Γ)
    assert gained == pytest.approx(energy * np.exp(-Γ*t), rel=1e-12, abs=1e-290)
