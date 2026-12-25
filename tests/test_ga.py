"""
levisim.ga (geometric algebra on numga) against levisim's vector-calculus code

Skipped when numga, an optional dependency (`pip install "levisim[ga]"`), is not installed.
"""
import warnings

import numpy as np
import pytest

pytestmark = pytest.mark.ga
pytest.importorskip('numga')

from scipy.constants import c, epsilon_0 as ε0, hbar, k as k_B  # noqa: E402

from levisim.core.units import kHz  # noqa: E402
from levisim.core.warnings import LevisimWarning  # noqa: E402
from levisim.ga import (  # noqa: E402
    algebra, array_modes, coherent_scattering, dark_focus, diamagnetic, directional_noise, gravity_entanglement, libration,
    optical_binding, paul_trap, tweezer_focus,
)
from levisim.physics.focussing_optics import FocussingOptics  # noqa: E402
from levisim.physics.trap import Trap  # noqa: E402


# --------------------------------------------------------------------------------------------------
# the algebra
# --------------------------------------------------------------------------------------------------
def test_products_of_the_faraday_bivector_give_invariants_and_energy_flow():
    E, ZH = np.array([1.0, 2.0, 0.5]), np.array([0.3, 0.0, 3.0])
    F = algebra.faraday(E, ZH)
    scalar, pseudoscalar = algebra.invariants(F)
    assert np.isclose(scalar, E @ E - ZH @ ZH) and np.isclose(pseudoscalar, 2 * E @ ZH)
    u, S = algebra.energy_flow(F)
    assert np.isclose(u, 0.5 * (E @ E + ZH @ ZH)) and np.allclose(S, np.cross(E, ZH))
    assert np.allclose(algebra.electric(algebra.electric_part(F)), E)
    assert np.allclose(algebra.magnetic(algebra.magnetic_part(F)), ZH)
    assert np.allclose(algebra.magnetic(algebra.electric_part(F)), 0)


def test_a_mirror_reverses_electric_readings_across_it_and_keeps_every_ordinary_scalar():
    """The mirror test of numga's orientation article, on the field and on what it is read with"""
    rng = np.random.default_rng(7)
    E, ZH, d = rng.normal(size=3), rng.normal(size=3), rng.normal(size=3)
    field, step, mirror = algebra.faraday(E, ZH), algebra.direction(d), algebra.mv.x
    assert np.allclose(algebra.electric(mirror >> field), E * [-1, 1, 1])        # polar
    assert np.allclose(algebra.magnetic(mirror >> field), ZH * [1, -1, -1])      # axial
    assert np.allclose(algebra.components(mirror >> step), d * [-1, 1, 1])
    # a reading of the field on the patch a direction sweeps in time is the same on both sides of the mirror
    reading = (field & (step & algebra.time)).to_array()
    assert np.isclose(reading, E @ d)
    assert np.isclose(((mirror >> field) & ((mirror >> step) & algebra.time)).to_array(), reading)
    # so is the pairing of the field with its excitation; E·ZH is an intrinsic scalar and changes sign
    lagrangian, handed = algebra.invariants(field)
    mirrored = algebra.invariants(mirror >> field)
    assert np.isclose(mirrored[0], lagrangian) and np.isclose(mirrored[1], -handed)
    # the electric direction undoes `field_along`, and the vacuum's excitation is intrinsic
    assert np.allclose(algebra.components(algebra.electric_direction(algebra.field_along(step))), d)
    assert algebra.vacuum(field).gatype.orientation != field.gatype.orientation


def test_a_plane_wave_is_a_null_bivector_and_carries_energy_along_its_direction():
    F = tweezer_focus.plane_wave(2.0, [0, 0, 1], [1, 0, 0])
    assert np.allclose(algebra.electric(F), [2, 0, 0]) and np.allclose(algebra.magnetic(F), [0, 2, 0])
    assert np.allclose(algebra.invariants(F), 0)
    u, S = algebra.energy_flow(F)
    assert np.isclose(u, 4.0) and np.allclose(S, [0, 0, 4.0])


def test_spin_is_the_plane_in_which_the_electric_field_turns():
    E = np.array([1.0, 0.0, 1j])
    assert np.allclose(algebra.spin(algebra.faraday(E, [0, 1, 0])), np.imag(np.cross(np.conj(E), E)))


def test_snapshot_is_the_real_field_at_a_phase_of_the_cycle():
    F = algebra.faraday([1 + 2j, 0, 0], [0, 3j, 0])
    assert np.allclose(algebra.electric(algebra.snapshot(F, np.pi / 2))[0], 2.0)   # Re((1+2i)(-i))
    u_mean, S_mean = algebra.mean_energy_flow(F)
    phases = np.linspace(0, 2 * np.pi, 400, endpoint=False)
    u, S = algebra.energy_flow(algebra.snapshot(algebra.faraday([[1 + 2j, 0, 0]], [[0, 3j, 0]]), phases[:, None]))
    assert np.isclose(u.mean(), u_mean) and np.allclose(S.mean(axis=0)[0], S_mean)


# --------------------------------------------------------------------------------------------------
# tweezer focus
# --------------------------------------------------------------------------------------------------
@pytest.mark.parametrize('point', [(1e-7, 0.0, 2e-7), (3e-7, 2e-7, -4e-7), (0.0, 0.0, 0.0), (-2e-7, 5e-7, 1e-6)])
def test_focus_field_agrees_with_focussing_optics(point):
    optics = FocussingOptics()
    F = tweezer_focus.focus_field(optics, *point)
    E = np.array([optics._E0_focus(component, *point) for component in 'xyz'])
    ZH = optics.Z_impedance * np.array([optics._H0_focus(component, *point) for component in 'xyz'])
    scale = abs(optics._E0_focus('x', 0.0, 0.0, 0.0))
    assert np.max(abs(algebra.electric(F) - E)) < 1e-10 * scale
    assert np.max(abs(algebra.magnetic(F) - ZH)) < 1e-10 * scale
    _, S = algebra.mean_energy_flow(F)
    assert np.allclose(S / optics.Z_impedance, optics._S_focus(*point), rtol=1e-9, atol=1e-9 * scale**2 / optics.Z_impedance)


def test_in_the_polarisation_plane_the_field_is_a_vector_plus_the_plane():
    optics = FocussingOptics()
    x, z = np.meshgrid(np.linspace(-1e-6, 1e-6, 9), np.linspace(-1e-6, 1e-6, 9))
    F = tweezer_focus.focus_field(optics, x, 0.0, z)
    scale = abs(optics._E0_focus('x', 0.0, 0.0, 0.0))
    assert np.max(abs(algebra.electric(F)[..., 1])) < 1e-12 * scale          # no E_y
    assert np.max(abs(algebra.magnetic(F)[..., [0, 2]])) < 1e-12 * scale     # ZH only on the zx plane


def test_the_focus_is_not_null_off_axis_and_electric_intensity_is_elongated_along_the_polarisation():
    optics = FocussingOptics()
    on_axis, _ = algebra.mean_invariants(tweezer_focus.focus_field(optics, 0.0, 0.0, 0.0))
    off_axis, _ = algebra.mean_invariants(tweezer_focus.focus_field(optics, 4e-7, 0.0, 0.0))
    u, _ = algebra.mean_energy_flow(tweezer_focus.focus_field(optics, 0.0, 0.0, 0.0))
    assert abs(on_axis) < 1e-12 * u and off_axis > 1e-3 * u                  # electric-dominated beside the focus
    E2 = lambda x, y: np.sum(abs(algebra.electric(tweezer_focus.focus_field(optics, x, y, 0.0)))**2)  # noqa: E731
    assert E2(4e-7, 0.0) > E2(0.0, 4e-7)


def test_gouy_phase_is_that_of_the_core_field_and_falls_through_the_focus():
    optics, z = FocussingOptics(), np.linspace(-3e-6, 3e-6, 121)
    field = np.ravel([optics._E0_focus('x', 0.0, 0.0, height) for height in z])
    phase = np.unwrap(np.angle(field * np.exp(-1j * optics.k * z)))              # what the field has beyond a plane wave
    gouy = tweezer_focus.gouy_phase(optics, z)
    np.testing.assert_allclose(gouy, phase - phase[60], atol=1e-9)
    assert gouy[0] > 1.2 and gouy[-1] < -1.2 and np.all(np.diff(gouy[30:91]) < 0)


# --------------------------------------------------------------------------------------------------
# coherent scattering
# --------------------------------------------------------------------------------------------------
def test_dipole_field_agrees_with_the_vector_formula_near_and_far():
    k, p = 2 * np.pi / 1064e-9, np.array([0, 1e-30, 0.3e-30j])
    r = np.random.default_rng(1).normal(size=(40, 3)) * np.logspace(-8, -5, 40)[:, None]
    d = np.linalg.norm(r, axis=-1)[:, None]
    n, wave = r / d, np.exp(1j * k * d) / (4 * np.pi * ε0)
    E = wave * (k**2 * np.cross(np.cross(n, p), n) / d + (3 * n * (n @ p)[:, None] - p) * (1 / d**3 - 1j * k / d**2))
    ZH = wave * k**2 * np.cross(n, p) / d * (1 - 1 / (1j * k * d))
    F = coherent_scattering.dipole_field(p, r, k)
    assert np.allclose(algebra.electric(F), E, rtol=1e-10, atol=0)
    assert np.allclose(algebra.magnetic(F), ZH, rtol=1e-10, atol=1e-10 * np.max(abs(ZH)))


def test_dipole_power_is_the_larmor_value_at_any_radius():
    k, p = 2 * np.pi / 1064e-9, np.array([0, 1e-30, 0.3e-30j])
    larmor = c * k**4 * np.sum(abs(p)**2) / (12 * np.pi * ε0)
    assert np.isclose(coherent_scattering.radiated_power(p, k), larmor, rtol=1e-9, atol=0)
    assert np.isclose(coherent_scattering.radiated_power(p, k, radius=5e-8), larmor, rtol=1e-9, atol=0)


def test_standing_wave_alternates_between_electric_and_magnetic():
    k = 2 * np.pi
    points = np.array([[0, 0, 0], [0, 0.25, 0], [0, 0.125, 0]])    # antinode, node, halfway (in wavelengths)
    scalar, pseudoscalar = algebra.mean_invariants(coherent_scattering.standing_wave(1.0, k, [0, 1, 0], [1, 0, 0], points))
    assert np.allclose(scalar, [0.5, -0.5, 0.0]) and np.allclose(pseudoscalar, 0)


def test_standing_wave_has_the_magnetic_field_of_faradays_law():
    """E = ê cos u with u = k d·r + φ, so Z H = ∇ × E / ik = i (d × ê) sin u"""
    k, d, e = 2 * np.pi / 1064e-9, np.array([np.sin(0.8), 0.0, np.cos(0.8)]), np.array([-np.cos(0.8), 0.0, np.sin(0.8)])
    r = np.random.default_rng(3).normal(size=(7, 3)) * 4e-7
    u = (k * r @ d + 0.4)[:, None]
    F = coherent_scattering.standing_wave(1.0, k, d, e, r, phase=0.4)
    np.testing.assert_allclose(algebra.electric(F), np.cos(u) * e, atol=1e-12)
    np.testing.assert_allclose(algebra.magnetic(F), 1j * np.sin(u) * np.cross(d, e), atol=1e-12)


@pytest.mark.parametrize('ê', [(0, 1, 0), (1, 0, 0), (0.6, 0.8, 0), (0.6, 0.8j, 0)])
def test_scattering_amplitude_projects_the_drive_on_the_polarisation_of_the_cavity(ê):
    """f e^{iψ} (ê·e_c) cos u: the drive's envelope and phase, an elliptic polarisation as it is and not conjugated"""
    from levisim.physics import Tweezer
    from levisim.physics.coherent_scattering import cavity_polarisation, scattering_geometry
    ê = np.array(ê, dtype=complex)
    trap = Trap(tweezer=Tweezer(θ=1.1, polarisation=ê))
    r = np.random.default_rng(2).normal(size=(6, 3)) * 3e-7
    g = scattering_geometry(r, trap)
    expected = g['f'] * np.exp(1j * g['ψ']) * np.cos(g['u']) * (cavity_polarisation(1.1) @ ê)
    np.testing.assert_allclose(coherent_scattering.scattering_amplitude(r, trap), expected, rtol=1e-11)


@pytest.mark.parametrize('Φ', [0.0, 0.3 * np.pi, 0.5 * np.pi])
def test_scattering_amplitude_is_the_pairing_of_the_electric_parts(Φ):
    from levisim.multiphysics.multitrap import MultiTrap
    from levisim.physics.bead import Bead
    from levisim.physics.coherent_scattering import scattering_amplitude
    trap = MultiTrap(num_traps=1, Cartesian_axes_per_trap=2, beads=[Bead(Φ=Φ)]).traps[0]
    r = np.random.default_rng(2).normal(size=(8, 3)) * 3e-7
    assert np.allclose(coherent_scattering.scattering_amplitude(r, trap), scattering_amplitude(r, trap), atol=1e-12)
    assert np.isclose(coherent_scattering.scattering_amplitude(np.zeros(3), trap), np.sin(trap.drive_tweezer.θ) * np.cos(Φ), atol=0)


# --------------------------------------------------------------------------------------------------
# directional noise
# --------------------------------------------------------------------------------------------------
def test_force_direction_is_x_turned_through_psi():
    u = directional_noise.force_direction(np.pi / 6)                                      # [] Antivector-
    assert np.allclose((directional_noise.covectors & u).to_array(), [np.cos(np.pi / 6), np.sin(np.pi / 6)])


@pytest.mark.parametrize('ψ_degrees', [45, -45, 20])
def test_spectral_map_reproduces_spectral_density_theory(ψ_degrees):
    trap = Trap(ψ=np.radians(ψ_degrees))
    theory, ω = trap.theory, np.linspace(120, 172, 53) * kHz
    S = directional_noise.spectral_map(trap, ω)
    x, y = directional_noise.mv.x, directional_noise.mv.y
    assert np.allclose((x & S(x)).to_array(), theory.Sxx(ω), rtol=1e-12, atol=0)                   # readout & covariance(readout)
    assert np.allclose((y & S(y)).to_array(), theory.Syy(ω), rtol=1e-12, atol=0)
    assert np.allclose(directional_noise.cross_spectrum(S), theory.Sxy(ω), rtol=1e-12, atol=0)
    assert np.allclose(directional_noise.circulation(S), theory.Qxy(ω), rtol=1e-12, atol=0)


@pytest.mark.parametrize('system', ['tilted spheroid', 'noisy electrodes'])
def test_spectral_map_and_covariance_with_a_noise_of_its_own_on_each_axis(system):
    from scipy.linalg import solve_continuous_lyapunov

    from levisim.core.units import mm, nm
    from levisim.physics import Bead, Gas, Spheroid
    from levisim.physics.fields.electric import PaulTrap
    if system == 'tilted spheroid':
        trap = Trap(bead=Spheroid(120 * nm, 50 * nm, orientation=(np.cos(0.5), 0, np.sin(0.5), 0)), gas=Gas(P=2e-2), ψ=0.6, β=1.1)
        S_axes = [trap.Sth_j['x'], trap.Sth_j['y']]
    else:
        paul = PaulTrap(V_rf=100, Ω_rf=20 * kHz, r0=1 * mm, voltage_noise_psd=1e-13, noise_distances=(1 * mm, 2 * mm, 1 * mm))
        trap = Trap(fields=[paul], particle=Bead(r=70 * nm, charge=200), gas=Gas(P=1e-5), ψ=0.6, β=1.1)
        S_axes = trap.Sth + np.diag(paul.noise(trap.particle))[:2]
    assert abs(S_axes[0] / S_axes[1] - 1) > 0.2 and abs(S_axes[0] / trap.Sth - 1) > 0.05

    theory, ω = trap.theory, np.array([0.8, 1.01, 1.3]) * trap.Ωx
    S = directional_noise.readings(directional_noise.spectral_map(trap, ω))
    expected = np.array([[theory.Sxx(ω), theory.Sxy(ω)], [np.conj(theory.Sxy(ω)), theory.Syy(ω)]])
    np.testing.assert_allclose(S, np.moveaxis(expected, -1, 0), rtol=1e-12)

    # the variances of x″ + Γx′ + Ω²x = F/m in the white forces, from the Lyapunov equation in the time unit 1/Ωx
    w, u = trap.Ωx, np.array([np.cos(trap.ψ), np.sin(trap.ψ)])
    A = np.kron(np.eye(2), [[0, 1], [0, 0]]) - np.kron(np.diag([1, (trap.Ωy / w)**2]), [[0, 0], [1, 0]]) - np.diag([0, trap.Γx, 0, trap.Γy]) / w
    force = np.diag(S_axes) + trap.β**2 * trap.Sth * np.outer(u, u)
    V = solve_continuous_lyapunov(A, -np.kron(force / force.max(), [[0, 0], [0, 1]]))[::2, ::2] * force.max() / (trap.particle.m**2 * w**3)
    scale = np.sqrt(np.outer(V.diagonal(), V.diagonal()))
    np.testing.assert_allclose(directional_noise.covariance_map(trap) / scale, V / scale, rtol=0, atol=2e-4)


def test_mirroring_the_force_keeps_the_psds_and_flips_tilt_and_circulation():
    ω = np.linspace(120, 172, 53) * kHz
    plus, minus = (directional_noise.spectral_map(Trap(ψ=np.radians(a)), ω) for a in (45, -45))
    assert np.allclose(np.diagonal(directional_noise.readings(plus), axis1=-2, axis2=-1), np.diagonal(directional_noise.readings(minus), axis1=-2, axis2=-1), atol=0)
    assert np.allclose(directional_noise.cross_spectrum(plus), -directional_noise.cross_spectrum(minus), atol=0)
    assert np.allclose(directional_noise.circulation(plus), -directional_noise.circulation(minus), atol=0)
    assert np.allclose(directional_noise.motion_ellipse(plus)[2], -directional_noise.motion_ellipse(minus)[2])


def test_motion_ellipse_has_the_extreme_variances_of_the_spectra():
    trap = Trap(ψ=np.pi / 6)
    theory, ω = trap.theory, np.array([130, 136, 140, 150, 157]) * kHz
    S = np.moveaxis([[theory.Sxx(ω), theory.Cxy(ω)], [theory.Cxy(ω), theory.Syy(ω)]], -1, 0)
    major, minor, tilt = directional_noise.motion_ellipse(directional_noise.spectral_map(trap, ω))
    along, across = np.stack([np.cos(tilt), np.sin(tilt)], axis=-1), np.stack([-np.sin(tilt), np.cos(tilt)], axis=-1)
    np.testing.assert_allclose(np.einsum('ni,nij,nj->n', along, S, along), major**2, rtol=1e-9)
    np.testing.assert_allclose(np.einsum('ni,nij,nj->n', across, S, across), minor**2, rtol=1e-6)
    assert np.all(major > minor) and np.all(abs(np.einsum('ni,nij,nj->n', along, S, across)) < 1e-9 * major**2)


def test_covariance_gives_the_effective_temperatures_and_an_almost_round_cloud():
    from scipy.constants import k as kB
    trap = Trap()
    covariance = directional_noise.covariance_map(trap)
    m = trap.theory.m
    assert np.isclose(m * trap.Ωx**2 * covariance[0, 0] / kB, trap.T_eff['x'], rtol=1e-3)
    assert np.isclose(m * trap.Ωy**2 * covariance[1, 1] / kB, trap.T_eff['y'], rtol=1e-3)
    assert abs(covariance[0, 1]) < 0.02 * np.sqrt(covariance[0, 0] * covariance[1, 1])


# --------------------------------------------------------------------------------------------------
# array modes (PRR 8)
# --------------------------------------------------------------------------------------------------
def _comb(N):
    from levisim.multiphysics.multitrap import MultiTrap
    from levisim.multiphysics.utils.shelf import DEFAULT_cavity_kwargs, DEFAULT_gas_kwargs
    spacing = 100 / 15
    return MultiTrap(
        num_traps=N, Cartesian_axes_per_trap=2, gas_kwargs=DEFAULT_gas_kwargs, cavity_kwargs=DEFAULT_cavity_kwargs,
        toy_params=dict(Ω_model='equal spacing', Ω_mid=300 * kHz, Ω_span=spacing * (2 * N - 1) * kHz, toy_gx=-40 * kHz, toy_gy=-40 * kHz),
        ω_range=np.arange(100, 400, 50) * kHz,
    )


@pytest.mark.parametrize('N', [1, 3, 8])
def test_secular_roots_are_the_mechanical_eigenvalues_of_the_drift_matrix(N):
    mtrap = _comb(N)
    Ω, Γ, g, Δ, κ = array_modes.from_multitrap(mtrap)
    roots = array_modes.mode_eigenvalues(Ω, Γ, g, Δ, κ, array_modes.interlacing_guesses(Ω, Γ, g, Δ, κ))
    drift = mtrap.drift_eigenvalues
    drift = drift[drift.imag < 0]
    drift = drift[np.argsort(drift.real)][1:]                 # without the cavity-like eigenvalue
    assert np.allclose(np.sort_complex(roots), np.sort_complex(drift), rtol=0, atol=1e-9 * kHz)
    # and the map itself is singular there: K(λ) annihilates the mode shape
    λ = roots[np.argmin(roots.real)]
    K = array_modes.dynamical_map(Ω, Γ, g, Δ, κ, λ)
    u = array_modes.motion(array_modes.mode_shape(Ω, Γ, g, λ))                       # [] Antivector-
    assert np.max(abs(K(u).kernel)) < 1e-9 * np.max(abs(K.kernel))
    # the light reads a motion with no metric: `q & u`, and the pushed motion is the one it reads best
    q = array_modes.coupling_vector(g, Ω)                                           # [] Vector+
    assert np.isclose((q & array_modes.motion(np.eye(len(Ω))[1])).to_array(), 2 * g[1] * np.sqrt(Ω[1]))
    assert np.allclose(array_modes.displacements(u), array_modes.mode_shape(Ω, Γ, g, λ))


def test_one_bright_mode_leaves_the_comb_and_the_rest_interlace_it():
    Ω, Γ, g, Δ, κ = array_modes.from_multitrap(_comb(8))
    roots = array_modes.mode_eigenvalues(Ω, Γ, g, Δ, κ, array_modes.interlacing_guesses(Ω, Γ, g, Δ, κ))
    frequencies = np.sort(-roots.imag)
    bare = np.sort(Ω)
    assert np.isclose(frequencies[0] / kHz, 156.9, atol=0.05)                      # the README's bright mode for N = 8
    assert np.all((frequencies[1:] > bare[:-1]) & (frequencies[1:] < bare[1:]))     # one dark mode between each pair of teeth
    shapes = [array_modes.mode_shape(Ω, Γ, g, λ) for λ in roots[np.argsort(-roots.imag)]]
    brightness = [array_modes.brightness(Ω, g, u) for u in shapes]
    assert brightness[0] > 0.9 and max(brightness[1:]) < 0.02


@pytest.mark.parametrize('traps, axes, expected_kHz', [
    (1, 1, [-1.384 - 155.263j]),
    (1, 2, [-1.666 - 134.318j, -1.227 - 155.226j]),
    (2, 1, [-2.878 - 154.184j, 0.075 - 152.101j]),
    (2, 2, None),
])
def test_every_mode_of_levisims_default_traps_is_found_once(traps, axes, expected_kHz):
    from levisim.multiphysics.multitrap import MultiTrap
    mtrap = MultiTrap(num_traps=traps, Cartesian_axes_per_trap=axes, dropped_axis_warning=False)
    array = array_modes.from_multitrap(mtrap)
    roots = array_modes.mode_eigenvalues(*array, array_modes.interlacing_guesses(*array))
    drift = mtrap.drift_eigenvalues
    drift = np.array(sorted(drift[drift.imag < 0], key=lambda λ: λ.real)[1:])      # without the cavity-like eigenvalue
    np.testing.assert_allclose(np.sort_complex(roots), np.sort_complex(drift), rtol=1e-11)
    if expected_kHz is not None:
        np.testing.assert_allclose(np.sort_complex(roots / kHz), np.sort_complex(expected_kHz), rtol=0, atol=6e-4)
    # one mode for each guess, in the order of the guesses, however many there are
    np.testing.assert_allclose(array_modes.mode_eigenvalues(*array, drift[::-1]), drift[::-1], rtol=1e-11)
    np.testing.assert_allclose(array_modes.mode_eigenvalues(*array, drift[-1:].conj()), drift[-1:].conj(), rtol=1e-11)


@pytest.mark.parametrize('phases', [False, True])
@pytest.mark.parametrize('detuning', [-1, 1])
def test_every_mode_of_an_uneven_comb_is_found_once(phases, detuning):
    rng = np.random.default_rng(11)
    for _ in range(25):
        M = rng.integers(1, 9)
        Ω, Γ = rng.uniform(150, 320, M) * kHz, np.full(M, 1e-3 * kHz)
        g = -rng.uniform(1, 40) * kHz * np.exp(1j * phases * rng.uniform(0, 2 * np.pi, M))
        Δ, κ = detuning * rng.uniform(300, 600) * kHz, rng.uniform(100, 400) * kHz
        roots = array_modes.mode_eigenvalues(Ω, Γ, g, Δ, κ, array_modes.interlacing_guesses(Ω, Γ, g, Δ, κ))
        np.testing.assert_allclose(np.sort_complex(roots), np.sort_complex(_mechanical_drift_roots(Ω, Γ, g, Δ, κ)), rtol=1e-10)


def test_a_statically_unstable_array_has_its_runaway_among_the_modes():
    mtrap = _comb(13)
    array = array_modes.from_multitrap(mtrap)
    roots = array_modes.mode_eigenvalues(*array, array_modes.interlacing_guesses(*array))
    runaway = roots[abs(roots.imag) < 1e-6 * kHz]
    assert len(roots) == 26 and len(runaway) == 1
    np.testing.assert_allclose(runaway[0], np.max(mtrap.drift_eigenvalues.real), rtol=1e-10)


@pytest.mark.parametrize('φ2', [0.7, np.pi / 2])
def test_mode_shapes_with_unequal_phases_are_eigenvectors_of_the_drift_matrix(φ2):
    from levisim.multiphysics.multitrap import MultiTrap
    mtrap = MultiTrap(
        num_traps=2, Cartesian_axes_per_trap=1,
        toy_params=dict(Ω_model='equal spacing', Ω_mid=300 * kHz, Ω_span=20 * kHz, toy_gx=-40 * kHz, φn_dict={1: 0.0, 2: φ2}),
    )
    Ω, Γ, g, Δ, κ = array_modes.from_multitrap(mtrap)
    eigenvalues, vectors = np.linalg.eig(mtrap.drift_matrix)
    for λ, v in zip(eigenvalues, vectors.T):
        u = (v[2::2] + v[3::2]) / np.sqrt(Ω)                                       # the displacement b + b† of each motion
        overlap = np.vdot(u / np.linalg.norm(u), array_modes.mode_shape(Ω, Γ, g, λ, Δ, κ))
        assert abs(overlap) == pytest.approx(1, rel=1e-12, abs=0)
        K = array_modes.dynamical_map(Ω, Γ, g, Δ, κ, λ)
        assert np.max(abs(K(array_modes.motion(u)).kernel)) < 1e-9 * np.max(abs(K.kernel)) * np.linalg.norm(u)
    with pytest.raises(ValueError, match='needs Δ and κ'):
        array_modes.mode_shape(Ω, Γ, g, eigenvalues[0])


def test_a_motion_that_the_light_hardly_reads_is_a_mode_of_its_own():
    """The z motion of a bead at the node: its coupling is the rounding error of cos(π/2)"""
    from levisim.multiphysics.multitrap import MultiTrap
    mtrap = MultiTrap(num_traps=1, Cartesian_axes_per_trap=3)
    Ω, Γ, g, Δ, κ = array_modes.from_multitrap(mtrap)
    assert 0 < abs(g[2]) < 1e-12 * abs(g[0])
    pole = -Γ[2] / 2 - 1j * Ω[2]
    roots = array_modes.mode_eigenvalues(Ω, Γ, g, Δ, κ, array_modes.interlacing_guesses(Ω, Γ, g, Δ, κ))
    z_mode = roots[np.argmin(abs(roots - pole))]
    np.testing.assert_allclose(z_mode, pole, rtol=1e-14)
    np.testing.assert_allclose(abs(array_modes.mode_shape(Ω, Γ, g, z_mode, Δ, κ)), [0, 0, 1], atol=1e-14)


def test_equal_frequencies_leave_a_dark_hyperplane_dual_to_the_coupling_vector():
    Ω, g, Δ, κ = np.full(6, 300 * kHz), np.full(6, -40 * kHz), -450 * kHz, 390 * kHz
    values, vectors = array_modes.static_modes(Ω, g, Δ, κ)
    assert np.allclose(values[1:], Ω[0]**2) and values[0] < 0.9 * Ω[0]**2          # five untouched modes, one pulled down
    assert np.isclose(array_modes.brightness(Ω, g, vectors[:, 0]), 1.0)
    assert max(array_modes.brightness(Ω, g, vectors[:, k]) for k in range(1, 6)) < 1e-20


@pytest.mark.parametrize('N', [8, 12, 13])
def test_static_instability_agrees_with_levisim(N):
    mtrap = _comb(N)
    Ω, _, g, Δ, κ = array_modes.from_multitrap(mtrap)
    assert (array_modes.static_modes(Ω, g, Δ, κ)[0][0] > 0) == mtrap.is_stable


# --------------------------------------------------------------------------------------------------
# dark focus
# --------------------------------------------------------------------------------------------------
@pytest.mark.parametrize('θ', [np.pi, 2.5, -0.7])
def test_dark_focus_envelope_gives_levisims_intensity_and_a_null_paraxial_field(θ):
    from levisim.physics.dark_focus import DarkFocusTweezer
    dft, _ = DarkFocusTweezer.almeida2023_preset()
    dft.θ = θ
    ρ, z = np.linspace(0, 2e-6, 9)[:, None], np.linspace(-6e-6, 6e-6, 13)[None, :]
    assert np.allclose(abs(dark_focus.envelope(dft, ρ, z))**2, dft.normalized_intensity(ρ, z), atol=1e-14)
    assert (abs(dark_focus.envelope(dft, 0.0, 0.0)) < 1e-12) == (θ == np.pi)    # dark at the focus for θ = π, equal weights
    far = np.linspace(10, 14, 4001) * dft.zR                                     # both Gouy phases have settled: a plane wave in the liquid
    slope = np.polyfit(far, np.unwrap(np.angle(dark_focus.envelope(dft, 0.0, far))), 1)[0]
    assert slope == pytest.approx(2 * np.pi * dft.n_medium / dft.λ, rel=5e-3, abs=0)
    F = dark_focus.field(dft, 3e-7, 1e-7, 1e-6)
    u, S = algebra.mean_energy_flow(F)
    assert np.allclose(algebra.mean_invariants(F), 0, atol=1e-15) and np.allclose(S, [0, 0, u])


# --------------------------------------------------------------------------------------------------
# Paul trap
# --------------------------------------------------------------------------------------------------
def test_paul_rf_field_is_the_reflected_position():
    from levisim.core.units import mm, nm
    from levisim.physics.fields.electric import PaulTrap
    from levisim.physics.materials import FUSED_SILICA
    from levisim.physics.particle import Sphere
    particle = Sphere(r=100 * nm, material=FUSED_SILICA, charge=150)
    r, t = np.array([[1e-5, 2e-5], [-3e-5, 1e-5]]), 1.3e-5
    for moved in (dict(φ_rf=0.7, centre=(1.2e-5, -2e-5, 0)), {}):
        paul = PaulTrap.linear(V_rf=900, Ω_rf=20 * kHz, r0=1 * mm, **moved)
        reference = np.array([paul.force(np.array([*point, 0.0]), t, particle)[:2] / particle.q for point in r])
        np.testing.assert_allclose(paul_trap.rf_field(paul, r, t), reference, rtol=1e-11)
    assert np.allclose(paul_trap.components(paul_trap.reflected(paul_trap.position([3.0, 4.0]))), [3.0, -4.0])
    # the field is minus the slope of the saddle: its reading along a step is minus the change of potential
    curvature, step = paul.κ_geom * paul.V_rf / paul.r0**2, paul_trap.position([2e-9, -1e-9])
    here = paul_trap.position(r[0])
    change = paul_trap.potential(curvature, here + step) - paul_trap.potential(curvature, here)
    along = (paul_trap.field(paul, here + step * 0.5, 0.0) & (step & paul_trap.time)).to_array()
    assert np.isclose(along, -change, rtol=1e-9, atol=0)


@pytest.mark.parametrize('a, q', [(0.0, 0.3), (0.1, 0.5), (0.0, 0.95), (-0.2, 0.3)])
def test_monodromy_trace_decides_stability_and_gives_the_secular_frequency(a, q):
    from levisim.physics.fields.electric import mathieu_characteristic_exponent, mathieu_first_region_stable
    M = paul_trap.monodromy(a, q)
    assert np.isclose(np.linalg.det(M), 1.0, atol=1e-8)
    assert paul_trap.is_stable(a, q) == bool(mathieu_first_region_stable(a, q))
    if paul_trap.is_stable(a, q):
        assert np.isclose(paul_trap.characteristic_exponent(a, q), mathieu_characteristic_exponent(a, q), atol=1e-8)


# --------------------------------------------------------------------------------------------------
# diamagnetic levitation
# --------------------------------------------------------------------------------------------------
def test_diamagnetic_force_energy_and_frequencies_agree_with_magnetic_trap():
    from levisim.core.units import μm
    from levisim.physics.fields.magnetic import MagneticTrap
    from levisim.physics.fields.magnetic_sources import LocalFieldExpansion
    from levisim.physics.material import Material
    from levisim.physics.particle import Sphere
    sphere, b, B0 = Sphere(r=5 * μm, material=Material('Pyrolytic Graphite', ρ=2260.0, χ_m=-4.5e-4)), 380.0, (0.0, 0.0, 0.01)
    trap = MagneticTrap(LocalFieldExpansion(B0=B0, gradient=np.diag([b, -2 * b, b])))
    χ, r = trap.susceptibility(sphere)[0, 0], np.array([1e-6, 2e-6, -3e-6])
    assert np.allclose(diamagnetic.force(b, r, χ, sphere.V, sphere.m, B0=B0, g=0), trap.force(r, 0.0, sphere), rtol=1e-10, atol=0)
    assert np.isclose(diamagnetic.energy(b, r, χ, sphere.V, sphere.m, B0=B0, g=0), trap.potential(r, sphere), rtol=1e-10, atol=0)
    ω = np.sqrt(np.diag(trap.stiffness((0, 0, 0), sphere)) / sphere.m)
    assert np.allclose(diamagnetic.frequencies(b, χ, 2260.0), ω, rtol=1e-9)
    # the slope is a covector: its pairing with a displacement is the change of energy
    step = np.array([3e-9, -2e-9, 1e-9])
    work = (diamagnetic.slope(b, r, χ, sphere.V, sphere.m, B0=B0) & diamagnetic.position(step)).to_array()
    change = diamagnetic.energy(b, r + step / 2, χ, sphere.V, sphere.m, B0=B0) - diamagnetic.energy(b, r - step / 2, χ, sphere.V, sphere.m, B0=B0)
    assert np.isclose(work, change, rtol=1e-6, atol=0)
    rest = np.array([0.0, -diamagnetic.sag(b, χ, 2260.0), 0.0])                  # the weight is balanced there
    assert np.allclose(diamagnetic.force(b, rest, χ, sphere.V, sphere.m), 0, atol=1e-9 * sphere.m * 9.81)


# --------------------------------------------------------------------------------------------------
# optical binding
# --------------------------------------------------------------------------------------------------
def test_binding_green_function_and_the_non_reciprocal_force():
    from levisim.physics.interactions.optical_binding import dipole_field
    k, d = 2 * np.pi / 1064e-9, np.array([1.1e-6, 2.2e-6, 3.15e-6])
    reference = np.array([dipole_field(np.array([x, 0, 0]), np.zeros(3), np.array([0, 1.0, 0]), k)[1] for x in d])
    assert np.allclose(optical_binding.transverse_green(d, k), reference, rtol=1e-12)
    h = 1e-12
    numerical = (optical_binding.transverse_green(d + h, k) - optical_binding.transverse_green(d - h, k)) / (2 * h)
    assert np.allclose(optical_binding.transverse_green_derivative(d, k), numerical, rtol=1e-6)
    p = 1e-30
    F1, F2 = optical_binding.pair_forces(p, d, k, 0.0)
    assert np.allclose(F1, -F2, atol=0)                                                  # in phase: equal and opposite
    F1, F2 = optical_binding.pair_forces(p, d, k, np.pi / 2)
    assert np.allclose(F1 + F2, -p**2 * np.imag(optical_binding.transverse_green_derivative(d, k)), atol=0)   # a net force on the pair
    assert np.allclose(F2 - F1, 0, atol=1e-12 * np.max(abs(F1)))                 # and no binding force at all


# --------------------------------------------------------------------------------------------------
# libration
# --------------------------------------------------------------------------------------------------
@pytest.mark.parametrize('ellipticity', [0.0, 0.3, np.pi / 4])
def test_torque_patch_agrees_with_optical_torque_and_the_closed_form(ellipticity):
    from levisim.physics.rotation import optical_torque
    α_perp, α_par, θ, E0 = 1.8e-32, 2.0e-32, 0.4, 1e6
    response = libration.polarisability(α_perp, α_par, θ)                # Antivector- <- Bivector+
    α = libration.polarisability_map(α_perp, α_par, θ)
    E = E0 * np.array([np.cos(ellipticity), 1j * np.sin(ellipticity), 0])
    field = algebra.faraday(E, np.zeros(3))
    assert np.allclose(algebra.components(response(field)), α @ E, rtol=1e-12, atol=0)
    assert np.allclose(libration.torque(response, field), optical_torque(α, E), rtol=1e-12, atol=1e-40)
    assert np.isclose(libration.torque(response, field)[2], libration.restoring_torque(α_par - α_perp, E0, ellipticity, θ), rtol=1e-9, atol=1e-36)
    assert np.allclose(algebra.components(libration.long_axis(θ)), [np.cos(θ), np.sin(θ), 0])
    # the torque is intrinsic and the rate of turning extrinsic: the power they pair to is the same in a mirror
    rate, mirror = 3.0 * algebra.mv.xy + 0.5 * algebra.mv.yz, algebra.mv.x
    patch = libration.torque_patch(response, field)
    assert np.isclose(libration.power(rate, response, field), 3.0 * libration.torque(response, field)[2] + 0.5 * libration.torque(response, field)[0], atol=0)
    assert np.allclose(((mirror >> rate) & (mirror >> patch)).to_array(), (rate & patch).to_array(), rtol=1e-12, atol=1e-40)


@pytest.mark.parametrize('lost', [(), (1,), (0, 3)])
def test_output_spectra_match_levisim_with_and_without_lost_particles(lost):
    """The closed-form spectra equal levisim's, for the full comb of four and with particles removed, frequencies unchanged"""
    from levisim.multiphysics.enums import QuantumLinearTheoryMethod
    from levisim.multiphysics.multitrap import MultiTrap
    from levisim.multiphysics.utils.shelf import DEFAULT_cavity_kwargs, DEFAULT_gas_kwargs
    LAM = QuantumLinearTheoryMethod.LINEAR_AMPLIFIER_MODEL
    Ω_full, _, _, _, _ = array_modes.from_multitrap(_comb(4))
    keep = [j for j in range(4) if j not in lost]
    Ω_kept = np.array([Ω_full[2 * j + k] for j in keep for k in (0, 1)])
    labels = [f'{axis}{n}' for n in range(1, len(keep) + 1) for axis in 'xy']
    ω = np.arange(-440, 441, 20.5) * kHz

    def build(θhom):
        return MultiTrap(
            num_traps=len(keep), Cartesian_axes_per_trap=2, gas_kwargs=DEFAULT_gas_kwargs, cavity_kwargs=dict(DEFAULT_cavity_kwargs, θhom=θhom),
            toy_params=dict(Ω_model='custom', toy_Ωjn_dict=dict(zip(labels, Ω_kept)), toy_gx=-40 * kHz, toy_gy=-40 * kHz), ω_range=ω,
        )

    mtrap = build(0.0)
    Ω, Γ, g, Δ, κ = array_modes.from_multitrap(mtrap)
    assert np.allclose(Ω, Ω_kept)
    occupancy = 1.0 / np.expm1(hbar * Ω / (k_B * DEFAULT_gas_kwargs['T']))
    assert np.allclose(array_modes.output_spectrum(Ω, Γ, g, Δ, κ, occupancy, ω), np.real(mtrap.heterodyne_spectrum(LAM)), rtol=1e-12, atol=0)
    for θ in (0.0, 0.6, np.pi / 2):
        assert np.allclose(array_modes.homodyne_spectrum(Ω, Γ, g, Δ, κ, occupancy, ω, θ), np.real(build(θ).homodyne_spectrum(LAM)), rtol=1e-12, atol=0)
    # the scalar that divides the spectra is the one whose roots are the modes
    a_out, _ = array_modes.output_rows(Ω, Γ, g, Δ, κ, ω[:1])
    assert a_out.shape == (1, 2 + 2 * len(Ω))


def test_trap_frequencies_from_the_bivector_field_match_the_gradient_force():
    """The stiffness -(α/4) ∂²⟨E E*⟩ equals the slope of levisim's gradient force, along each axis"""
    from levisim.physics.bead import Bead
    optics = FocussingOptics()
    bead = Bead(λ=optics.λ)
    Ω = tweezer_focus.trap_frequencies(optics, bead)
    h, line = 2e-9, np.arange(-3, 4) * 2e-9
    for index, axis in enumerate(np.eye(3)):
        intensity = np.real(np.array([optics.I_focus(*(s * axis)) for s in line])).ravel()
        force = np.asarray(optics.F_gradient(intensity, line, particle=bead)).ravel()
        stiffness = -(force[4] - force[2]) / (2 * h)
        assert np.isclose(Ω[index], np.sqrt(stiffness / bead.m), rtol=2e-3)
    assert Ω[2] < Ω[0] < Ω[1]            # weakest along the beam; tighter across the polarisation than along it


def test_gas_damping_scales_as_pressure_over_density_times_radius():
    """The page takes one constant from levisim and scales it as P / (ρ r): levisim's sphere damping does scale so"""
    from levisim.core.units import mbar
    from levisim.physics.bead import Bead
    from levisim.physics.gas import Gas

    def rate(r, P):
        return float(np.asarray(Bead(λ=1064e-9, r=r).translational_damping_tensor(Gas(P=P * mbar, T=300.0)))[0, 0])

    assert np.isclose(rate(100e-9, 1e-3) / rate(100e-9, 1e-6), 1e3)
    assert np.isclose(rate(200e-9, 1e-3) / rate(100e-9, 1e-3), 0.5)


def test_trap_depth_is_the_work_against_the_gradient_force_and_high_apertures_hold_axially():
    """The depth (α/4)⟨E E*⟩ equals the work done against levisim's gradient force from the focus outwards"""
    from levisim.physics.bead import Bead
    optics = FocussingOptics()
    bead = Bead(λ=optics.λ, r=100e-9)
    line = np.linspace(0.0, 6e-6, 3001)
    intensity = np.real(np.array([optics.I_focus(s, 0.0, 0.0) for s in line])).ravel()
    force = np.asarray(optics.F_gradient(intensity, line, particle=bead)).ravel()
    work = -np.sum(0.5 * (force[1:] + force[:-1]) * np.diff(line))
    assert np.isclose(tweezer_focus.trap_depth(optics, bead), work, rtol=2e-2, atol=0)
    # for a sphere of 100 nm radius the gradient force wins on the axis at a high aperture and loses at a low one
    assert tweezer_focus.axial_force_ratio(FocussingOptics(NA=0.95), bead) > 1 > tweezer_focus.axial_force_ratio(FocussingOptics(NA=0.4), bead)


@pytest.mark.parametrize('a, q', [(2.016, 0.3), (6.25, 0.1), (1e4, 0.3), (2.5e5, 0.1)])
def test_paul_trap_unfolds_beta_into_high_regions_like_electric(a, q):
    """#168: β above the first region is electric.py's, also above β ≈ 400 (2.5e5, 0.1 has β ≈ 500, not 300)"""
    from levisim.physics.fields.electric import mathieu_characteristic_exponent
    assert paul_trap.is_stable(a, q, first_region=False) and not paul_trap.is_stable(a, q)
    assert np.isnan(paul_trap.characteristic_exponent(a, q))
    β = paul_trap.characteristic_exponent(a, q, first_region=False)
    assert β == mathieu_characteristic_exponent(a, q)
    assert np.cos(np.pi * β) == pytest.approx(np.trace(paul_trap.monodromy(a, q)) / 2, abs=1e-8)
    assert β == pytest.approx(np.sqrt(a), rel=0.03)


@pytest.mark.parametrize('NA', [0.30, 0.50, 0.65, 0.95])
def test_axial_force_ratio_matches_the_forces_of_the_core(NA):
    """BUG-2 regression: axial_force_ratio compares -F_grad(z) against local F_scat(z) where F_grad is largest."""
    from levisim.physics.bead import Bead
    bead, optics = Bead(λ=1064e-9, r=100e-9), FocussingOptics(NA=NA)
    z = np.linspace(0.0, 1.2 * optics.λ / NA**2, 4001)
    restoring = -np.ravel(optics.F_gradient(np.ravel(optics.I_focus(0.0, 0.0, z)), z, particle=bead))
    peak = np.argmax(restoring)
    assert 1 < peak < z.size - 1
    expected = restoring[peak] / optics.F_scattering(0.0, 0.0, z[peak], particle=bead)[2]
    assert tweezer_focus.axial_force_ratio(optics, bead) == pytest.approx(expected, rel=1e-3, abs=0)


def test_axial_force_ratio_refuses_a_window_that_ends_before_the_largest_force():
    from levisim.physics.bead import Bead
    bead, optics = Bead(λ=1064e-9, r=100e-9), FocussingOptics(NA=0.30)      # largest at 9.6 μm
    with pytest.raises(ValueError, match='still grows at reach = 8e-06 m'):
        tweezer_focus.axial_force_ratio(optics, bead, reach=8e-6)
    ratio = tweezer_focus.axial_force_ratio(optics, bead, reach=12e-6)
    assert ratio == pytest.approx(tweezer_focus.axial_force_ratio(optics, bead), rel=1e-3, abs=0)


@pytest.mark.parametrize('NA, w0, holds', [
    (0.20, 5e-3, False), (0.30, 5e-3, False), (0.48, 5e-3, False), (0.50, 5e-3, True), (0.77, 5e-3, True), (0.95, 5e-3, True),
    (0.77, 0.3e-3, False),  # a beam that fills an eighth of the lens: a focus as long as that of NA = 0.1
])
def test_axial_force_ratio_from_the_plane_waves_of_the_lens(NA, w0, holds):
    """
    On the axis E(z) = Σ ∫ w(θ) exp(ikz cosθ) dθ, so the restoring force is -¼ Re α d|E|²/dz and the push
    ½ Im α Im(E* dE/dz): for a silica sphere of 100 nm their ratio passes 1 between NA = 0.48 and 0.50
    """
    from levisim.physics.bead import Bead
    bead, optics = Bead(λ=1064e-9, r=100e-9), FocussingOptics(NA=NA, w0=w0)
    nodes, weights = np.polynomial.legendre.leggauss(100)
    θ = 0.5 * np.arcsin(NA / optics.n) * (nodes + 1)
    w = weights * np.exp(-(optics.focal_length * np.sin(θ) / optics.w0)**2) * np.sqrt(np.cos(θ)) * np.sin(θ) * (1 + np.cos(θ))
    z = np.linspace(0.0, 2 * optics.λ / min(NA, w0 / optics.focal_length)**2, 8001)
    phase = np.exp(1j * optics.k * z[:, None] * np.cos(θ))
    EdE = np.conj(phase @ w) * (phase @ (1j * optics.k * np.cos(θ) * w))
    α = 3 * bead.V * ε0 * optics.n**2 * (bead.εr - optics.n**2) / (bead.εr + 2 * optics.n**2)
    α = α / (1 - 1j * optics.k**3 * α / (6 * np.pi * ε0 * optics.n**2))
    restoring = -0.5 * α.real * EdE.real
    peak = np.argmax(restoring[:np.argmax(restoring[1:] <= 0) or None])      # on the main lobe
    assert 1 < peak < z.size - 1
    expected = restoring[peak] / (0.5 * α.imag * EdE.imag[peak])
    ratio = tweezer_focus.axial_force_ratio(optics, bead)
    assert ratio == pytest.approx(expected, rel=1e-3, abs=0)
    assert (ratio > 1) == holds


@pytest.mark.parametrize('a, q', [(0.5, 0.0), (1.5, 0.0), (2.0, 0.3), (0.0, 0.9081)])
def test_paul_trap_first_region_and_pure_dc(a, q):
    """BUG-4 regression: first stability region matches electric.py and pure DC q==0 never aliases β."""
    from levisim.physics.fields.electric import mathieu_characteristic_exponent, mathieu_first_region_stable
    expected_stable = bool(mathieu_first_region_stable(a, q))
    assert paul_trap.is_stable(a, q) == expected_stable
    beta_ga = paul_trap.characteristic_exponent(a, q)
    beta_ref = mathieu_characteristic_exponent(a, q)
    if expected_stable:
        assert np.isclose(beta_ga, beta_ref, atol=1e-10)
    else:                                        # electric.py unfolds β into the higher regions (#168)
        assert np.isnan(beta_ga) and (np.isnan(beta_ref) or beta_ref >= 1)
    if q == 0.0 and a > 0.0:
        assert paul_trap.is_stable(a, q, first_region=False)
        assert np.isclose(paul_trap.characteristic_exponent(a, q, first_region=False), np.sqrt(a), rtol=1e-12, atol=0)


def test_array_modes_blue_detuning_degenerate_and_dispersive():
    """BUG-5 regression: blue detuning, degenerate bare frequencies, and Δ_eff in from_multitrap."""
    from levisim.multiphysics.multitrap import MultiTrap
    from levisim.multiphysics.utils.shelf import DEFAULT_cavity_kwargs, DEFAULT_gas_kwargs

    labels = ['x1', 'y1', 'x2', 'y2']
    # Blue detuning: bright mode is pushed UP above Ω_max
    mtrap_blue = MultiTrap(
        num_traps=2, Cartesian_axes_per_trap=2, gas_kwargs=DEFAULT_gas_kwargs,
        cavity_kwargs=dict(DEFAULT_cavity_kwargs, Δ=+450 * kHz),
        toy_params=dict(Ω_model='custom', toy_Ωjn_dict=dict(zip(labels, np.array([290, 300, 310, 320]) * kHz)),
                        toy_gx=-40 * kHz, toy_gy=-40 * kHz),
        ω_range=np.arange(100, 400, 50) * kHz,
    )
    Ω, Γ, g, Δ, κ = array_modes.from_multitrap(mtrap_blue)
    roots = array_modes.mode_eigenvalues(Ω, Γ, g, Δ, κ, array_modes.interlacing_guesses(Ω, Γ, g, Δ, κ))
    drift = mtrap_blue.drift_eigenvalues
    drift = drift[drift.imag < 0]
    drift = drift[np.argsort(drift.real)][1:]
    assert np.allclose(np.sort_complex(roots), np.sort_complex(drift), rtol=0, atol=1e-9 * kHz)
    assert np.max(-roots.imag) > 320 * kHz

    # Degenerate bare teeth (Ω_0 == Ω_1): no LinAlgError, exact dark mode retained
    mtrap_deg = MultiTrap(
        num_traps=2, Cartesian_axes_per_trap=2, gas_kwargs=DEFAULT_gas_kwargs,
        cavity_kwargs=DEFAULT_cavity_kwargs,
        toy_params=dict(Ω_model='custom', toy_Ωjn_dict=dict(zip(labels, np.array([300, 300, 310, 320]) * kHz)),
                        toy_gx=-40 * kHz, toy_gy=-40 * kHz),
        ω_range=np.arange(100, 400, 50) * kHz,
    )
    Ω_d, Γ_d, g_d, Δ_d, κ_d = array_modes.from_multitrap(mtrap_deg)
    roots_d = array_modes.mode_eigenvalues(Ω_d, Γ_d, g_d, Δ_d, κ_d, array_modes.interlacing_guesses(Ω_d, Γ_d, g_d, Δ_d, κ_d))
    drift_d = mtrap_deg.drift_eigenvalues
    drift_d = drift_d[drift_d.imag < 0]
    drift_d = drift_d[np.argsort(drift_d.real)][1:]
    assert np.allclose(np.sort_complex(roots_d), np.sort_complex(drift_d), rtol=0, atol=1e-9 * kHz)

    # Dispersive shift: from_multitrap reads Δ_eff
    mtrap_disp = MultiTrap(
        num_traps=1, Cartesian_axes_per_trap=2, gas_kwargs=DEFAULT_gas_kwargs,
        cavity_kwargs=DEFAULT_cavity_kwargs, cavity_dispersive_coupling=True,
        ω_range=np.arange(100, 400, 50) * kHz,
    )
    assert np.isclose(array_modes.from_multitrap(mtrap_disp)[3], mtrap_disp.cavity.Δ_eff, rtol=1e-12)


def test_libration_torque_has_all_three_components():
    from levisim.physics.rotation import optical_torque
    rng = np.random.default_rng(5)
    E = rng.normal(size=3) + 1j * rng.normal(size=3)
    expected = optical_torque(libration.polarisability_map(1.8e-32, 2.0e-32, 0.4), E)
    np.testing.assert_allclose(libration.torque(libration.polarisability(1.8e-32, 2.0e-32, 0.4), algebra.faraday(E, np.zeros(3))), expected, rtol=1e-10)
    assert np.min(abs(expected)) > 0.01 * np.max(abs(expected))


def test_libration_torque_with_recoil():
    """BUG-10 regression: libration.torque(..., k) matches rotation.optical_torque with recoil."""
    from levisim.core.units import nm
    from levisim.physics import Dumbbell
    from levisim.physics.materials import FUSED_SILICA
    from levisim.physics.particle import Sphere
    from levisim.physics.rotation import optical_torque

    λ = 1565 * nm
    kλ = 2 * np.pi / λ
    circular = np.array([1.0, 1j, 0.0]) / np.sqrt(2)

    # Lossless isotropic sphere: zero spin torque once radiation-reaction recoil is included
    sphere = Sphere(r=68 * nm, material=FUSED_SILICA, λ=λ)
    α_iso = sphere.polarisability_tensor(λ, radiation_reaction=True)
    field = algebra.faraday(circular, np.zeros(3))
    response = libration.polarisability(α_iso[0, 0], α_iso[0, 0], 0.0)
    assert np.allclose(libration.torque(response, field, k=kλ), optical_torque(α_iso, circular, k=kλ), atol=1e-40)
    assert abs(libration.torque(response, field, k=kλ)[2]) < 1e-14 * abs(libration.torque(response, field)[2])

    # Anisotropic dumbbell: matches optical_torque(..., k) exactly
    dumbbell = Dumbbell(68 * nm, material=FUSED_SILICA, λ=λ)
    α = dumbbell.polarisability_tensor(λ, radiation_reaction=True)
    α_lab = libration.polarisability_map(α[0, 0], α[2, 2], 0.35)
    response = libration.polarisability(α[0, 0], α[2, 2], 0.35)
    assert np.allclose(libration.torque(response, field, k=kλ), optical_torque(α_lab, circular, k=kλ), rtol=1e-12, atol=1e-40)


@pytest.mark.parametrize('num_traps, P, toy_params', [
    (1, 1e-6, None), (2, 1e-8, None),
    (2, 1e-6, dict(Ω_model='equal spacing', Ω_mid=140 * kHz, Ω_span=20 * kHz, toy_gx=-20 * kHz, toy_gy=-20 * kHz, Γ_heating_dict={'x1': 1e6, 'y2': 3e5})),
])
def test_output_spectra_with_every_heating_of_the_motions(num_traps, P, toy_params):
    """At 10⁻⁸ mbar the recoil of the scattered photons heats a default bead four to seven times as much as the gas does"""
    from levisim.core.units import mbar
    from levisim.multiphysics.enums import QuantumLinearTheoryMethod
    from levisim.multiphysics.multitrap import MultiTrap
    from levisim.multiphysics.utils.shelf import DEFAULT_cavity_kwargs, DEFAULT_gas_kwargs
    from levisim.physics.bead import Bead
    LAM = QuantumLinearTheoryMethod.LINEAR_AMPLIFIER_MODEL
    ω = np.concatenate([-np.linspace(170, 110, 601), np.linspace(110, 170, 601)]) * kHz
    system = dict(toy_params=toy_params) if toy_params else dict(beads=[Bead(Φ=0.5 * np.pi)] * num_traps)
    mtrap = MultiTrap(num_traps=num_traps, Cartesian_axes_per_trap=2, gas_kwargs=dict(DEFAULT_gas_kwargs, P=P * mbar), cavity_kwargs=DEFAULT_cavity_kwargs, ω_range=ω, **system)
    array, occupancy = array_modes.from_multitrap(mtrap), array_modes.bath_occupancies(mtrap)
    np.testing.assert_allclose(array_modes.output_spectrum(*array, occupancy, ω), np.real(mtrap.heterodyne_spectrum(LAM)), rtol=1e-9)
    np.testing.assert_allclose(array_modes.homodyne_spectrum(*array, occupancy, ω, mtrap.cavity.θhom), np.real(mtrap.homodyne_spectrum(LAM)), rtol=1e-9)

    thermal = 1 / np.expm1(hbar * array[0] / (k_B * DEFAULT_gas_kwargs['T']))
    undamped = [toy_params['Γ_heating_dict'].get(label, 0.0) if toy_params else mtrap.recoil_heating_rate_dict[label] for label in mtrap.dimensions]
    np.testing.assert_allclose(occupancy, thermal + undamped / array[1], rtol=1e-12)
    if P == 1e-8:
        np.testing.assert_allclose(occupancy[:2] / thermal[:2], [8.45, 4.73], rtol=2e-3)


def test_a_detected_port_sees_its_share_of_the_output_spectrum():
    """Behind a mirror with the share η of κ the spectrum is η S + 1 - η: the rest of its light is vacuum"""
    from levisim.core.units import mbar
    from levisim.multiphysics.enums import QuantumLinearTheoryMethod
    from levisim.multiphysics.multitrap import MultiTrap
    from levisim.multiphysics.utils.shelf import DEFAULT_gas_kwargs
    from levisim.physics.bead import Bead
    LAM, ω = QuantumLinearTheoryMethod.LINEAR_AMPLIFIER_MODEL, np.linspace(110, 170, 301) * kHz
    mtrap = MultiTrap(
        num_traps=1, Cartesian_axes_per_trap=2, beads=[Bead(Φ=0.5 * np.pi)], gas_kwargs=dict(DEFAULT_gas_kwargs, P=1e-7 * mbar), ω_range=ω,
        cavity_kwargs=dict(Δ=-450 * kHz, κ_ports=(270 * kHz, 80 * kHz), κ_loss=40 * kHz, detected_port=1, L=9.6e-3, θhom=0.7),
    )
    array, occupancy, η = array_modes.from_multitrap(mtrap), array_modes.bath_occupancies(mtrap), mtrap.cavity.detected_port_efficiency
    assert η == pytest.approx(80 / 390, rel=1e-12, abs=0)
    np.testing.assert_allclose(η * array_modes.output_spectrum(*array, occupancy, ω) + 1 - η, np.real(mtrap.heterodyne_spectrum(LAM)), rtol=1e-9)
    np.testing.assert_allclose(η * array_modes.homodyne_spectrum(*array, occupancy, ω, 0.7) + 1 - η, np.real(mtrap.homodyne_spectrum(LAM)), rtol=1e-9)


def test_output_spectra_exact_bose_einstein_at_cryo():
    """BUG-10 regression: output_spectrum and homodyne_spectrum match MultiTrap(LAM) at T = 10 mK."""
    from levisim.multiphysics.enums import QuantumLinearTheoryMethod
    from levisim.multiphysics.multitrap import MultiTrap
    from levisim.multiphysics.utils.shelf import DEFAULT_cavity_kwargs, DEFAULT_gas_kwargs
    LAM = QuantumLinearTheoryMethod.LINEAR_AMPLIFIER_MODEL
    ω = np.arange(-440, 441, 40.0) * kHz
    T_cryo = 10e-3
    mtrap = MultiTrap(
        num_traps=2, Cartesian_axes_per_trap=2,
        gas_kwargs=dict(DEFAULT_gas_kwargs, T=T_cryo),
        cavity_kwargs=DEFAULT_cavity_kwargs,
        toy_params=dict(Ω_model='equal spacing', Ω_mid=300 * kHz, Ω_span=20 * kHz, toy_gx=-40 * kHz, toy_gy=-40 * kHz),
        ω_range=ω,
    )
    Ω, Γ, g, Δ, κ = array_modes.from_multitrap(mtrap)
    occ = 1.0 / np.expm1(hbar * Ω / (k_B * T_cryo))
    assert np.allclose(array_modes.output_spectrum(Ω, Γ, g, Δ, κ, occ, ω), np.real(mtrap.heterodyne_spectrum(LAM)), rtol=1e-12, atol=0)
    assert np.allclose(array_modes.homodyne_spectrum(Ω, Γ, g, Δ, κ, occ, ω, mtrap.cavity.θhom), np.real(mtrap.homodyne_spectrum(LAM)), rtol=1e-12, atol=0)
# --------------------------------------------------------------------------------------------------
# gravity between two trapped masses
# --------------------------------------------------------------------------------------------------
def _gravity_pair(R, L_over_R, Ω, P=0.0, T=300.0, **kwargs):
    """Two osmium spheres in harmonic traps coupled by Newtonian gravity, as in the Krisnanda notebook"""
    from levisim.multiphysics.multitrap import MultiTrap
    from levisim.physics.interactions import NewtonianGravity
    from levisim.physics.material import Material
    from levisim.physics.particle import Sphere
    osmium = Material('osmium', ρ=22590.0, permittivity=4.0)
    return MultiTrap(
        num_traps=2, Cartesian_axes_per_trap=1, beads=[Sphere(r=R, material=osmium), Sphere(r=R, material=osmium)],
        trap_positions=[(0, 0, 0), (L_over_R * R, 0, 0)], trap_kwargs=[{'override_Ω_dict': {'x': Ω, 'y': Ω, 'z': Ω}}] * 2,
        interactions=[NewtonianGravity()], gas_kwargs={'P': P, 'T': T}, photon_recoil=False, static_cavity_shifts=False,
        interaction_frequency_shifts='all', **kwargs,
    )


def test_quadratic_hamiltonians_of_two_modes_are_the_bivectors_of_cl_3_2():
    """Ten bivectors, four rotations and six boosts, with the commutators of the Hamiltonian matrices"""
    ge = gravity_entanglement
    assert sorted(ge._BLADE_SQUARES) == [-1] * 4 + [1] * 6
    generators = list(ge.GENERATORS.values())
    for i, a in enumerate(generators):
        for b in generators[i + 1:]:
            assert np.allclose(a @ b + b @ a, 0)
            assert np.allclose((a @ b).T @ ge.J + ge.J @ (a @ b), 0)          # every bivector is a Hamiltonian matrix
    rng = np.random.default_rng(3)
    A, B = (ge.J @ (S + S.T) for S in rng.normal(size=(2, 4, 4)))
    a, b = ge.bivector(A), ge.bivector(B)
    assert np.allclose(ge.matrix(a), A)
    assert np.allclose(ge.matrix((a * b - b * a).select[2]), A @ B - B @ A)
    exchange, squeeze = ge.coupling_parts(0.2)
    assert np.isclose((exchange * exchange).select[0].kernel[0], -0.01) and np.isclose((squeeze * squeeze).select[0].kernel[0], 0.01)
    hessian = np.zeros((4, 4))
    hessian[0, 2] = hessian[2, 0] = 0.2
    assert np.allclose(ge.matrix(exchange + squeeze), ge.J @ hessian)


def test_the_rotor_sandwich_carries_the_state_as_the_symplectic_map_moves_the_covariance():
    from scipy.linalg import expm
    ge = gravity_entanglement
    σ0 = np.kron(np.eye(2), ge.squeezed_thermal(0.2, 0.5))
    for η, ωt, released in ((0.0136, 1.57, False), (0.0136, 115.0, False), (1e-3, 30.0, True)):
        Σ = ge.evolve(ge.state(σ0), ge.rotor(ge.hamiltonian(η, released), ωt))
        S = expm(ge.drift_matrix(η, released) * ωt)
        σ = S @ σ0 @ S.T
        assert np.allclose(ge.covariance(Σ), σ, rtol=1e-9, atol=1e-9)
        # the symplectic eigenvalues from Σ² are those of the covariance matrix
        ν = np.sort(np.abs(np.linalg.eigvals(1j * ge.J @ σ)))[[0, 2]]
        assert np.allclose(ge.symplectic_eigenvalues(Σ), ν, rtol=1e-8, atol=0)
        # the generator pairs with the state it carries to the mean energy, which the motion keeps
        h = ge.hamiltonian(η, released)
        hessian = np.linalg.inv(ge.J) @ ge.drift_matrix(η, released)
        assert np.isclose(ge.energy(h, ge.state(σ0)), 0.5 * np.trace(hessian @ σ0))
        assert np.isclose(ge.energy(h, Σ), ge.energy(h, ge.state(σ0)), rtol=1e-9, atol=0)
        assert Σ.gatype.orientation != h.gatype.orientation
        assert np.isclose(np.ravel(ge.state_log_negativity(Σ))[0], ge.log_negativity(η, ωt, r=0.5, n=0.2, released=released), rtol=1e-6, atol=1e-10)


def test_gravitational_entanglement_matches_levisim_and_the_paper():
    """E_N of two osmium spheres against levisim's MultiTrap, and the closed forms of Krisnanda et al. 2020"""
    from levisim.multiphysics.covariance import evolve_covariance, particle_log_negativity, product_state_covariance
    ge = gravity_entanglement
    ω, R = 0.01, 1e-3
    pair = _gravity_pair(R, 2.1, ω)
    η = ge.figure_of_merit(pair.traps[0].bead.m, ω, 2.1 * R)
    assert np.isclose(η * ω**2, 1.36e-6, rtol=5e-3, atol=0)                          # the paper's 1.36e-6 s⁻² for osmium at L = 2.1R
    times = np.linspace(0, 400, 81)[1:]
    # levisim squeezes the vacua of the softened traps ω√(1 - η), which are wider than those of the bare ones by (1 - η)^(-1/4)
    for n, r in ((0.0, 0.0), (0.003, 0.0), (0.0, 0.5)):
        V0 = product_state_covariance(pair, n, cavity=False, squeezing={'x1': (r, 0.0), 'x2': (r, 0.0)} if r else None)
        E = particle_log_negativity(pair, evolve_covariance(pair, V0, times, cavity=False), 1, cavity=False)
        np.testing.assert_allclose(ge.log_negativity(η, ω * times, r=r + np.log(1 - η) / 4, n=n), E, rtol=0, atol=1e-12)
    # Bose-Einstein heating_rate includes quantum zero-point fluctuations at low T
    Γ_q, ω_q, T_q = 10.0, 1e6, 10e-6
    n_be = 1.0 / np.expm1(hbar * ω_q / (k_B * T_q))
    assert np.isclose(ge.heating_rate(Γ_q, T_q, ω_q), 2.0 * (Γ_q / ω_q) * (n_be + 0.5), rtol=1e-12, atol=0)
    # ground state: about η at ωt = π/2(1 - η); thermal: lower by ln(2n + 1); squeezed: |2r| after π/(2ηω)
    fine = np.linspace(1.4, 1.8, 801)
    E = ge.log_negativity(η, fine)
    assert np.isclose(E.max(), η, rtol=2e-2) and np.isclose(fine[np.argmax(E)], np.pi / (2 * (1 - η)), atol=2e-3)
    assert np.isclose(ge.log_negativity(η, fine, n=0.003).max(), η - np.log(1.006), rtol=3e-2)
    for r in (1.73, 5.0, -10.0, 20.0):
        assert np.isclose(ge.log_negativity(η, np.linspace(0.8, 1.2, 4001) * np.pi / (2 * η), r=r).max(), 2 * abs(r), rtol=1e-2)
    # nothing is lost at couplings far below double precision's 1e-16
    assert np.isclose(ge.log_negativity(1e-20, np.pi / 2), 1e-20, rtol=1e-6, atol=0)
    # released masses: 100 μg of osmium at L = 3R, from traps of ω = 10⁵ s⁻¹ (the paper's 100 kHz), reach 0.01 (base 2) in 0.8 s
    m = 1e-7
    L = 3 * (3 * m / (4 * np.pi * 22590.0))**(1 / 3)
    ω = 1e5
    η = ge.figure_of_merit(m, ω, L)
    t = np.array([0.4, 0.8, 2.0])
    assert np.allclose(ge.log_negativity(η, ω * t, released=True), ge.released_entanglement_krisnanda(m, ω, L, t), rtol=1e-3)
    assert np.isclose(ge.log_negativity(η, ω * 0.8, released=True) / np.log(2), 0.0115, rtol=2e-2)


def test_heating_by_the_gas_removes_the_entanglement_as_in_levisim():
    from levisim.core.units import mbar
    from levisim.multiphysics.covariance import evolve_covariance, particle_log_negativity, product_state_covariance
    ge = gravity_entanglement
    ω, R, T = 0.01, 1e-3, 1.0
    times = np.linspace(0, 400, 41)[1:]
    for P, r in ((1e-19, 0.0), (1e-18, 0.5), (3e-18, 0.0)):
        pair = _gravity_pair(R, 2.1, ω, P=P * mbar, T=T, brownian_bath=True)         # diffusion of the momentum alone, as here
        η = ge.figure_of_merit(pair.traps[0].bead.m, ω, 2.1 * R)
        V0 = product_state_covariance(pair, 0.0, cavity=False, squeezing={'x1': (r, 0.0), 'x2': (r, 0.0)} if r else None)
        E = particle_log_negativity(pair, evolve_covariance(pair, V0, times, cavity=False), 1, cavity=False)
        heating = ge.heating_rate(float(pair.traps[0].Γth), T, ω)
        assert E.max() > 0.3 * η
        np.testing.assert_allclose(ge.log_negativity(η, ω * times, r=r + np.log(1 - η) / 4, heating=heating), E, rtol=0, atol=1e-12)
    assert E.max() < 0.6 * η


def _log_negativity_in_80_digits(η, ωt, r, n, heating, released):
    """E_N of the two normal modes, each moved and heated by a matrix exponential (van Loan's block form)"""
    mp = pytest.importorskip('mpmath')
    with mp.workdps(80):
        η, v, σ = mp.mpf(η), mp.mpf(n) + mp.mpf(1) / 2, []
        for stiffness in ((0, -2 * η) if released else (1, 1 - 2 * η)):
            F = mp.expm(mp.mpf(ωt) * mp.matrix([[0, -1, 0, 0], [stiffness, 0, 0, heating], [0, 0, 0, -stiffness], [0, 0, 1, 0]]))
            S = F[2:4, 2:4].T
            σ.append(S * mp.diag([v * mp.exp(-2 * mp.mpf(r)), v * mp.exp(2 * mp.mpf(r))]) * S.T + S * F[0:2, 2:4])
        both, invariant = mp.det(σ[0]) * mp.det(σ[1]), mp.det(σ[0]) + mp.det(σ[1]) - mp.det(σ[0] - σ[1])
        return max(0.0, float(-mp.log(2 * (invariant - mp.sqrt(invariant**2 - 4 * both))) / 2))


@pytest.mark.parametrize('η, ωt, r, n, heating, released', [
    (1e-3, 1570.0, 4.5, 0.0, 0.0, False), (1e-3, 1570.0, -8.0, 0.0, 0.0, False), (1e-3, 1570.0, 20.0, 0.0, 0.0, False),
    (1e-3, 1570.0, 8.0, 3.0, 0.0, False), (1e-3, 1500.0, 10.0, 0.0, 1e-9, False), (1e-3, 35.0, 10.0, 0.0, 0.0, True),
    (1e-20, 1000.0, 0.0, 0.0, 3e-21, True), (1e-9, 0.01, 12.0, 0.0, 1e-10, False),
    (0.2, 1.5, 0.4, 0.02, 0.01, False), (0.2, 2.4, -0.4, 0.02, 0.01, False), (0.2, 1.5, 0.4, 0.02, 0.01, True), (0.2, 2.4, -0.4, 0.0, 0.01, True),
])
def test_entanglement_in_closed_form_at_any_squeezing_and_heating(η, ωt, r, n, heating, released):
    expected = _log_negativity_in_80_digits(η, ωt, r, n, heating, released)
    assert expected > (0.05 if η > 1e-6 else 0.02 * η * ωt)
    assert gravity_entanglement.log_negativity(η, ωt, r=r, n=n, heating=heating, released=released) == pytest.approx(expected, rel=1e-11, abs=0)


@pytest.mark.parametrize('Ω2', [1.0, -0.4, 0.0])
def test_covariance_that_a_mode_gains_from_a_white_force(Ω2):
    """W = ∫ S(t') diag(0, 1) S(t')ᵀ dt' from one matrix exponential (Van Loan), below and above abs(Ω²t²) = 3e-3, where the series ends"""
    from scipy.linalg import expm
    A, Q = np.array([[0.0, 1.0], [-Ω2, 0.0]]), np.diag([0.0, 1.0])
    times = np.array([0.05, 0.08, 1.7])
    N, W, det_W = gravity_entanglement._mode_step(Ω2, times)
    for t, n, w, d in zip(times, N, W, det_W):
        F = expm(np.block([[-A, Q], [np.zeros((2, 2)), A.T]]) * t)
        np.testing.assert_allclose(n, F[2:, 2:].T - np.eye(2), rtol=1e-11, atol=1e-15)
        np.testing.assert_allclose(w, F[2:, 2:].T @ F[:2, 2:], rtol=1e-10)
        assert d == pytest.approx(np.linalg.det(F[2:, 2:].T @ F[:2, 2:]), rel=1e-9, abs=0)


def test_released_masses_are_followed_until_they_have_fallen_onto_each_other():
    """Two points released at rest a distance L apart meet when √(4Gm/L³) t = √(2η) ωt = π/2 (free fall, here integrated)"""
    from scipy.integrate import solve_ivp
    fall = solve_ivp(lambda t, y: [y[1], -0.5 / y[0]**2], [0, 2], [1, 0], events=lambda t, y: y[0] - 1e-3, rtol=1e-10, atol=1e-12)
    assert fall.t_events[0][0] == pytest.approx(np.pi / 2, rel=1e-4, abs=0)
    η = 1e-3
    with warnings.catch_warnings():
        warnings.simplefilter('error')
        gravity_entanglement.log_negativity(η, np.array([1.0, 35.0]), released=True)      # √(2η) ωt = 1.565
        gravity_entanglement.log_negativity(η, 1500.0)                                    # the traps hold them
    with pytest.warns(LevisimWarning, match='have fallen onto each other before the end of this run, ωt = 40') as record:
        gravity_entanglement.log_negativity(η, np.array([1.0, 40.0]), released=True)
    assert record[0].filename == __file__


def test_the_rotor_route_says_when_strong_squeezing_costs_it_digits():
    ge = gravity_entanglement
    η, ωt = 1e-2, 157.0

    def carried(r):
        return ge.evolve(ge.state(np.kron(np.eye(2), ge.squeezed_thermal(0.0, r))), ge.rotor(ge.hamiltonian(η), ωt))

    with warnings.catch_warnings():
        warnings.simplefilter('error')
        np.testing.assert_allclose(ge.state_log_negativity(carried(2.0)), ge.log_negativity(η, ωt, r=2.0), rtol=1e-8)
    for r in (4.0, 6.0, 10.0):                                                       # 8.0119, inf and inf instead of 2r = 8, 12 and 20
        with pytest.warns(LevisimWarning, match='loses digits to rounding') as record:
            ge.state_log_negativity(carried(r))
        assert record[0].filename == __file__
    with pytest.warns(LevisimWarning, match='loses digits to rounding'):
        ge.symplectic_eigenvalues(carried(10.0))


def test_thermal_wavelength_of_a_gas_molecule():
    """λ = h/√(2π m k_B T) = 0.504 Å for helium at 300 K"""
    from scipy.constants import atomic_mass
    assert gravity_entanglement.gas_wavelength(300.0, 4.0026 * atomic_mass) == pytest.approx(5.038e-11, rel=1e-3, abs=0)


def _mechanical_drift_roots(Ω, Γ, g, Δ, κ):
    # Independent first-order cavity and mechanical quadrature equations.
    drift = np.zeros((2 + 2 * len(Ω), 2 + 2 * len(Ω)))
    drift[:2, :2] = [[-κ / 2, -Δ], [Δ, -κ / 2]]
    for j, (Ωj, Γj, gj) in enumerate(zip(Ω, Γ, g)):
        q, p = 2 * j + 2, 2 * j + 3
        drift[q:p + 1, q:p + 1] = [[-Γj / 2, Ωj], [-Ωj, -Γj / 2]]
        drift[p, 0] = drift[1, q] = -2 * gj.real
        drift[p, 1], drift[0, q] = -2 * gj.imag, 2 * gj.imag
    eigs = np.linalg.eigvals(drift)
    # In these fixtures the most heavily damped pair is cavity-like.
    return sorted(eigs[eigs.imag < 0], key=lambda λ: λ.real)[1:]


def test_array_modes_complex_couplings_degenerate_dark_and_guards():
    """A-18 regression: complex d.G, degenerate dark poles with unequal Γ, and guards on g_jk / brownian_bath."""
    from levisim.core.units import nm, μm
    from levisim.multiphysics.enums import QuantumLinearTheoryMethod
    from levisim.multiphysics.multitrap import MultiTrap
    from levisim.multiphysics.utils.shelf import DEFAULT_cavity_kwargs, DEFAULT_gas_kwargs
    from levisim.physics.interactions import Coulomb
    from levisim.physics.particle import Sphere

    LAM = QuantumLinearTheoryMethod.LINEAR_AMPLIFIER_MODEL
    ω = np.linspace(-350, 350, 15) * kHz
    mt_phi = MultiTrap(
        num_traps=2, Cartesian_axes_per_trap=1,
        gas_kwargs=DEFAULT_gas_kwargs, cavity_kwargs=DEFAULT_cavity_kwargs,
        toy_params=dict(Ω_model='equal spacing', Ω_mid=300 * kHz, Ω_span=20 * kHz, toy_gx=-40 * kHz, φn_dict={1: 0.0, 2: np.pi / 2}),
        ω_range=ω,
    )
    Ω, Γ, G, Δ, κ = array_modes.from_multitrap(mt_phi)
    assert np.iscomplexobj(G)
    for lam in mt_phi.drift_eigenvalues:
        assert abs(array_modes.secular(Ω, Γ, G, Δ, κ, lam)) < 1e-11
    occ = 1.0 / np.expm1(hbar * Ω / (k_B * DEFAULT_gas_kwargs['T']))
    assert np.allclose(array_modes.output_spectrum(Ω, Γ, G, Δ, κ, occ, ω), np.real(mt_phi.heterodyne_spectrum(LAM)), rtol=1e-12, atol=0)
    assert np.allclose(array_modes.homodyne_spectrum(Ω, Γ, G, Δ, κ, occ, ω, mt_phi.cavity.θhom), np.real(mt_phi.homodyne_spectrum(LAM)), rtol=1e-12, atol=0)

    # Degenerate bare teeth with unequal Γ: exact dark pole and safe mode_shape
    Ω_deg = np.array([300.0, 300.0, 350.0]) * kHz
    Γ_deg = np.array([1.0, 1.0, 50.0]) * kHz
    g_deg = np.array([-40.0, -40.0, -40.0]) * kHz
    guesses = array_modes.interlacing_guesses(Ω_deg, Γ_deg, g_deg, -450 * kHz, 390 * kHz)
    with pytest.raises(RuntimeError, match="secular root did not converge: 6 of the 8 eigenvalues"):       # the dark pair needs no search
        array_modes.mode_eigenvalues(Ω_deg, Γ_deg, g_deg, -450 * kHz, 390 * kHz, guesses, max_steps=1)
    roots = array_modes.mode_eigenvalues(Ω_deg, Γ_deg, g_deg, -450 * kHz, 390 * kHz, guesses)
    dark_pole = -0.5 * kHz - 300j * kHz
    assert np.min(np.abs(roots - dark_pole)) < 1e-9 * kHz
    mechanical = _mechanical_drift_roots(Ω_deg, Γ_deg, g_deg, -450 * kHz, 390 * kHz)
    np.testing.assert_allclose(np.sort_complex(roots), np.sort_complex(mechanical), rtol=0, atol=1e-9 * kHz)
    u_dark = array_modes.mode_shape(Ω_deg, Γ_deg, g_deg, dark_pole)
    assert np.isclose(np.linalg.norm(u_dark), 1.0)
    assert array_modes.brightness(Ω_deg, g_deg, u_dark) < 1e-20

    # Unsupported brownian_bath and non-zero mechanical_coupling_matrix raise NotImplementedError
    mt_br = MultiTrap(
        num_traps=1, Cartesian_axes_per_trap=1, brownian_bath=True,
        gas_kwargs=DEFAULT_gas_kwargs, cavity_kwargs=DEFAULT_cavity_kwargs,
        toy_params=dict(Ω_model='equal spacing', Ω_mid=300 * kHz, Ω_span=0.0, toy_gx=-40 * kHz),
    )
    with pytest.raises(NotImplementedError, match='brownian_bath'):
        array_modes.from_multitrap(mt_br)

    mt_coul = MultiTrap(
        num_traps=2, Cartesian_axes_per_trap=1,
        beads=[Sphere(r=70 * nm, charge=50), Sphere(r=70 * nm, charge=50)],
        trap_positions=[(0, 0, 0), (5 * μm, 0, 0)],
        interactions=[Coulomb()], gas_kwargs=DEFAULT_gas_kwargs, cavity_kwargs=DEFAULT_cavity_kwargs,
        dropped_axis_warning=False,
    )
    with pytest.raises(NotImplementedError, match='mechanical_coupling_matrix'):
        array_modes.from_multitrap(mt_coul)


@pytest.mark.parametrize(('g', 'is_dark'), [
    (np.array([1 + 1j, 1 + 1j]) / np.sqrt(2), True),
    (np.array([1, 1j]), False),
    (np.array([1, 1j, 1]), True),
])
def test_degenerate_dark_pole_depends_on_coupling_phase_rank(g, is_dark):
    Ω = np.full(len(g), 300 * kHz)
    Γ = np.full(len(g), kHz)
    g = 40 * kHz * g
    Δ, κ = -450 * kHz, 390 * kHz
    pole = -Γ[0] / 2 - 1j * Ω[0]

    if is_dark:
        u = array_modes.mode_shape(Ω, Γ, g, pole, Δ, κ)
        np.testing.assert_allclose(np.array([g, g.conj()]) @ u, 0.0, atol=1e-9 * kHz)
    else:
        with pytest.raises(ValueError, match="no dark mechanical mode"):
            array_modes.mode_shape(Ω, Γ, g, pole, Δ, κ)

    guesses = array_modes.interlacing_guesses(Ω, Γ, g, Δ, κ)
    roots = array_modes.mode_eigenvalues(Ω, Γ, g, Δ, κ, guesses)
    expected = _mechanical_drift_roots(Ω, Γ, g, Δ, κ)
    np.testing.assert_allclose(np.sort_complex(roots), np.sort_complex(expected), rtol=0, atol=1e-9 * kHz)


def test_directional_noise_covariance_high_q_equipartition():
    """A-19 (GA-3) regression: peak-refined covariance_map recovers equipartition at 1e-6 mbar."""
    from levisim.core.units import mbar
    from levisim.physics.gas import Gas

    trap = Trap(gas=Gas(P=1e-6 * mbar), Γ_fbx=0.0, Γ_fby=0.0, Γ_fbz=0.0, β=0.0)
    cov = directional_noise.covariance_map(trap)
    m = trap.theory.m
    assert np.isclose(m * trap.Ωx**2 * cov[0, 0] / k_B, trap.T_eff['x'], rtol=1e-3)
    assert np.isclose(m * trap.Ωy**2 * cov[1, 1] / k_B, trap.T_eff['y'], rtol=1e-3)


def test_paul_trap_ring_dc_and_monodromy_sign():
    """A-19 (GA-4) regression: rf_field supports ring + U_dc and monodromy uses +(2q cos 2τ)."""
    from levisim.core.units import mm, nm
    from levisim.physics.fields.electric import PaulTrap
    from levisim.physics.materials import FUSED_SILICA
    from levisim.physics.particle import Sphere

    particle = Sphere(r=100 * nm, material=FUSED_SILICA, charge=150)
    ring = PaulTrap.ring(V_rf=900, Ω_rf=20 * kHz, r0=1 * mm, U_dc=50.0, axis='x', κ_geom=0.5)
    r, t = np.array([[1e-5, 2e-5], [-3e-5, 1e-5]]), 1.3e-5
    ref = np.array([ring.force(np.array([*pt, 0.0]), t, particle)[:2] / particle.q for pt in r])
    assert np.allclose(paul_trap.rf_field(ring, r, t), ref, rtol=1e-12, atol=0)

    # With x'' + (a + 2q cos 2τ) x = 0 at a = 0, q = 0.5, x(0) = 1, x'(0) = 0 accelerates inward initially
    M = paul_trap.monodromy(0.0, 0.5)
    assert M[1, 0] < 0.0 and np.isclose(np.linalg.det(M), 1.0, atol=1e-8)


def test_tweezer_focus_medium_anisotropy_and_gouy_off_zero():
    """A-32 (GA-6) regression: host-medium contrast, anisotropic tensor and Gouy phase."""
    from levisim.physics import Bead, Dumbbell

    optics_oil = FocussingOptics(n=1.518)
    bead = Bead(λ=optics_oil.λ)
    _, resp = tweezer_focus._particle(optics_oil, bead)
    F_x = algebra.faraday([1.0, 0.0, 0.0], [0.0, 0.0, 0.0])
    assert np.isclose(algebra.components(resp(F_x))[0], np.real(optics_oil._resolve_polarisability(particle=bead)), rtol=1e-12, atol=0.0)
    assert np.real(algebra.components(resp(F_x))[0]) < 0  # silica is less refractive than the host

    # Non-unit permeability: relative permittivity n²/μr controls both contrast and radiation reaction.
    for n, mu in ((1.33, 1.0), (1.518, 1.2)):
        optics_med = FocussingOptics(n=n, μr=mu)
        _, resp_med = tweezer_focus._particle(optics_med, bead)
        ε_m = optics_med.εr
        α0 = 3 * bead.V * ε0 * ε_m * (bead.εr - ε_m) / (bead.εr + 2 * ε_m)
        α_eff = α0 / (1 - 1j * optics_med.k**3 * α0 / (6 * np.pi * ε0 * ε_m))
        np.testing.assert_allclose(algebra.components(resp_med(F_x))[0], α_eff.real, rtol=1e-12, atol=0.0)

    db = Dumbbell(68e-9, λ=optics_oil.λ)
    _, resp_db = tweezer_focus._particle(optics_oil, db)
    F_z = algebra.faraday([0.0, 0.0, 1.0], [0.0, 0.0, 0.0])
    assert not np.isclose(tweezer_focus.trap_energy(F_x, resp_db), tweezer_focus.trap_energy(F_z, resp_db), rtol=1e-3, atol=0)
    np.testing.assert_allclose(algebra.components(resp_db(F_x))[0], optics_oil._resolve_polarisability(particle=db).real, rtol=1e-12, atol=0.0)

    optics = FocussingOptics()
    z_full = np.linspace(-4e-6, 4e-6, 81)
    z_pos = z_full[z_full >= 1e-6]
    assert np.allclose(tweezer_focus.gouy_phase(optics, z_pos), tweezer_focus.gouy_phase(optics, z_full)[z_full >= 1e-6], atol=1e-6)


def test_trap_energy_uses_the_whole_tensor_of_a_tabulated_particle():
    """-¼ Re(E†·Re α_eff·E) with levisim's own field and the table's tensor, off the axis, where E has all three components"""
    from levisim.physics import TabulatedParticle
    from levisim.physics.materials import SILICON

    optics = FocussingOptics()
    α = np.array([[4.0e-32, 1.2e-32, -0.7e-32], [1.2e-32, 2.5e-32 + 3e-34j, 0.4e-32], [-0.7e-32, 0.4e-32, 6.0e-32]])
    particle = TabulatedParticle(mass=3e-18, inertia=1e-33, polarisability=α, volume=1e-21, material=SILICON)
    _, response = tweezer_focus._particle(optics, particle)
    α_eff = np.linalg.inv(np.linalg.inv(α) - 1j * optics.k**3 / (6 * np.pi * ε0 * optics.n**2) * np.eye(3))
    for r in [(0.21e-6, -0.13e-6, 0.4e-6), (-0.3e-6, 0.25e-6, -0.2e-6)]:
        E = np.array(optics._E0_components(*r))
        expected = -0.25 * np.real(E.conj() @ α_eff.real @ E)
        actual = tweezer_focus.trap_energy(tweezer_focus.focus_field(optics, *r), response)
        assert float(actual) == pytest.approx(expected, rel=1e-10, abs=0)
