"""
Photon-recoil heating in the quantum linear theory: MultiTrap(photon_recoil=...), on by default with
physical parameters

Reference numbers are those of the Delić et al., Science 367, 892 (2020) reproduction notebook
(notebooks/papers on branch round2/paper-reproductions), which added the same heating by hand
with paper_tools.recoil_heating_rates and paper_tools.add_heating.
"""
import numpy as np
import pytest

from levisim.core.constants import c, ε0, π, ħ
from levisim.core.units import cm, degrees, kHz, mbar, mW, nm, μm
from levisim.core.warnings import LevisimWarning
from levisim.multiphysics.covariance import mode_index, steady_state_covariance
from levisim.multiphysics.multitrap import MultiTrap
from levisim.physics.bead import Bead
from levisim.physics.materials import GOLD, SILICON
from levisim.physics.particle import Sphere, axis_angle_quaternion
from levisim.physics.shapes import Ellipsoid
from levisim.physics.trap import Trap
from levisim.physics.tweezer import Tweezer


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
