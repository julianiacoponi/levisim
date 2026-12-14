"""
levisim.ga (geometric algebra on numga) against levisim's vector-calculus code

Skipped when numga, an optional dependency (`pip install "levisim[ga]"`), is not installed.
"""
import numpy as np
import pytest

pytestmark = pytest.mark.ga
pytest.importorskip('numga')

from scipy.constants import c, epsilon_0 as ε0, hbar, k as k_B  # noqa: E402

from levisim.core.units import kHz  # noqa: E402
from levisim.ga import (  # noqa: E402
    algebra, array_modes, coherent_scattering, dark_focus, diamagnetic, directional_noise, libration, optical_binding, paul_trap,
    tweezer_focus,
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


def test_magnetic_planes_are_the_pseudoscalar_times_the_electric_planes():
    difference = algebra.I * algebra.electric_planes - algebra.magnetic_planes
    assert np.allclose(difference.kernel, 0)
    assert np.isclose((algebra.I * algebra.I).kernel[..., 0], -1)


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


def test_gouy_phase_falls_through_the_focus():
    z = np.linspace(-3e-6, 3e-6, 121)
    gouy = tweezer_focus.gouy_phase(FocussingOptics(), z)
    assert np.isclose(gouy[60], 0) and gouy[0] > 1.0 and gouy[-1] < -1.0 and np.all(np.diff(gouy[30:91]) < 0)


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
    assert np.isclose(coherent_scattering.radiated_power(p, k), larmor, rtol=1e-9)
    assert np.isclose(coherent_scattering.radiated_power(p, k, radius=5e-8), larmor, rtol=1e-9)


def test_standing_wave_alternates_between_electric_and_magnetic():
    k = 2 * np.pi
    points = np.array([[0, 0, 0], [0, 0.25, 0], [0, 0.125, 0]])    # antinode, node, halfway (in wavelengths)
    scalar, pseudoscalar = algebra.mean_invariants(coherent_scattering.standing_wave(1.0, k, [0, 1, 0], [1, 0, 0], points))
    assert np.allclose(scalar, [0.5, -0.5, 0.0]) and np.allclose(pseudoscalar, 0)


@pytest.mark.parametrize('Φ', [0.0, 0.3 * np.pi, 0.5 * np.pi])
def test_scattering_amplitude_is_the_pairing_of_the_electric_parts(Φ):
    from levisim.multiphysics.multitrap import MultiTrap
    from levisim.physics.bead import Bead
    from levisim.physics.coherent_scattering import scattering_amplitude
    trap = MultiTrap(num_traps=1, Cartesian_axes_per_trap=2, beads=[Bead(Φ=Φ)]).traps[0]
    r = np.random.default_rng(2).normal(size=(8, 3)) * 3e-7
    assert np.allclose(coherent_scattering.scattering_amplitude(r, trap), scattering_amplitude(r, trap), atol=1e-12)
    assert np.isclose(coherent_scattering.scattering_amplitude(np.zeros(3), trap), np.sin(trap.drive_tweezer.θ) * np.cos(Φ))


# --------------------------------------------------------------------------------------------------
# directional noise
# --------------------------------------------------------------------------------------------------
def test_force_direction_is_x_turned_through_psi():
    assert np.allclose(directional_noise.force_direction(np.pi / 6).kernel, [np.cos(np.pi / 6), np.sin(np.pi / 6)])


@pytest.mark.parametrize('ψ_degrees', [45, -45, 20])
def test_spectral_map_reproduces_spectral_density_theory(ψ_degrees):
    trap = Trap(ψ=np.radians(ψ_degrees))
    theory, ω = trap.theory, np.linspace(120, 172, 53) * kHz
    S = directional_noise.spectral_map(trap, ω)
    x, y = directional_noise.mv.x, directional_noise.mv.y
    assert np.allclose((x | S(x)).kernel[..., 0], theory.Sxx(ω), rtol=1e-12)
    assert np.allclose((y | S(y)).kernel[..., 0], theory.Syy(ω), rtol=1e-12)
    assert np.allclose(directional_noise.cross_spectrum(S), theory.Sxy(ω), rtol=1e-12)
    assert np.allclose(directional_noise.circulation(S), theory.Qxy(ω), rtol=1e-12)


def test_mirroring_the_force_keeps_the_psds_and_flips_tilt_and_circulation():
    ω = np.linspace(120, 172, 53) * kHz
    plus, minus = (directional_noise.spectral_map(Trap(ψ=np.radians(a)), ω) for a in (45, -45))
    assert np.allclose(np.diagonal(plus.kernel, axis1=-2, axis2=-1), np.diagonal(minus.kernel, axis1=-2, axis2=-1))
    assert np.allclose(directional_noise.cross_spectrum(plus), -directional_noise.cross_spectrum(minus))
    assert np.allclose(directional_noise.circulation(plus), -directional_noise.circulation(minus))
    assert np.allclose(directional_noise.motion_ellipse(plus)[2], -directional_noise.motion_ellipse(minus)[2])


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
    u = array_modes.mode_shape(Ω, Γ, g, λ)
    _, mv, _ = array_modes.configuration_space(len(Ω))
    assert np.max(abs(K(mv.vector(u)).kernel)) < 1e-9 * np.max(abs(K.kernel))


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
def test_dark_focus_envelope_gives_levisims_intensity_and_a_null_paraxial_field():
    from levisim.physics.dark_focus import DarkFocusTweezer
    dft, _ = DarkFocusTweezer.almeida2023_preset()
    ρ, z = np.linspace(0, 2e-6, 9)[:, None], np.linspace(-6e-6, 6e-6, 13)[None, :]
    assert np.allclose(abs(dark_focus.envelope(dft, ρ, z))**2, dft.normalized_intensity(ρ, z), atol=1e-14)
    assert abs(dark_focus.envelope(dft, 0.0, 0.0)) < 1e-12                       # dark at the focus for θ = π, equal weights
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
    paul = PaulTrap.linear(V_rf=900, Ω_rf=20 * kHz, r0=1 * mm)
    r, t = np.array([[1e-5, 2e-5], [-3e-5, 1e-5]]), 1.3e-5
    reference = np.array([paul.force(np.array([*point, 0.0]), t, particle)[:2] / particle.q for point in r])
    assert np.allclose(paul_trap.rf_field(paul, r, t), reference, rtol=1e-12)
    assert np.allclose(paul_trap.reflected([3.0, 4.0]).kernel, [3.0, -4.0])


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
    assert np.allclose(diamagnetic.force(b, r, χ, sphere.V, sphere.m, B0=B0, g=0), trap.force(r, 0.0, sphere), rtol=1e-10)
    assert np.isclose(diamagnetic.energy(b, r, χ, sphere.V, sphere.m, B0=B0, g=0), trap.potential(r, sphere), rtol=1e-10)
    ω = np.sqrt(np.diag(trap.stiffness((0, 0, 0), sphere)) / sphere.m)
    assert np.allclose(diamagnetic.frequencies(b, χ, 2260.0), ω, rtol=1e-9)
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
    assert np.allclose(F1, -F2)                                                  # in phase: equal and opposite
    F1, F2 = optical_binding.pair_forces(p, d, k, np.pi / 2)
    assert np.allclose(F1 + F2, -p**2 * np.imag(optical_binding.transverse_green_derivative(d, k)))   # a net force on the pair
    assert np.allclose(F2 - F1, 0, atol=1e-12 * np.max(abs(F1)))                 # and no binding force at all


# --------------------------------------------------------------------------------------------------
# libration
# --------------------------------------------------------------------------------------------------
@pytest.mark.parametrize('ellipticity', [0.0, 0.3, np.pi / 4])
def test_torque_bivector_agrees_with_optical_torque_and_the_closed_form(ellipticity):
    from levisim.physics.rotation import optical_torque
    α_perp, α_par, θ, E0 = 1.8e-32, 2.0e-32, 0.4, 1e6
    α = libration.polarisability_map(α_perp, α_par, θ)
    E = E0 * np.array([np.cos(ellipticity), 1j * np.sin(ellipticity), 0])
    assert np.allclose(libration.torque(α, E), optical_torque(α, E), rtol=1e-12, atol=1e-40)
    assert np.isclose(libration.torque(α, E)[2], libration.restoring_torque(α_par - α_perp, E0, ellipticity, θ), rtol=1e-9, atol=1e-36)
    assert np.allclose(libration.long_axis(θ), [np.cos(θ), np.sin(θ), 0])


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
    assert np.allclose(array_modes.output_spectrum(Ω, Γ, g, Δ, κ, occupancy, ω), np.real(mtrap.heterodyne_spectrum(LAM)), rtol=1e-12)
    for θ in (0.0, 0.6, np.pi / 2):
        assert np.allclose(array_modes.homodyne_spectrum(Ω, Γ, g, Δ, κ, occupancy, ω, θ), np.real(build(θ).homodyne_spectrum(LAM)), rtol=1e-12)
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
    assert np.isclose(tweezer_focus.trap_depth(optics, bead), work, rtol=2e-2)
    # for a sphere of 100 nm radius the gradient force wins on the axis at a high aperture and loses at a low one
    assert tweezer_focus.axial_force_ratio(FocussingOptics(NA=0.95), bead) > 1 > tweezer_focus.axial_force_ratio(FocussingOptics(NA=0.4), bead)


def test_axial_force_ratio_matches_local_force_balance():
    """BUG-2 regression: axial_force_ratio compares -F_grad(z) against local F_scat(z) on the main lobe."""
    from levisim.physics.bead import Bead
    bead = Bead(λ=1064e-9, r=100e-9)
    # NA=0.60 and NA=0.65 are robustly trapped (> 50 kT axial barrier); NA=0.30 is untrapped
    assert tweezer_focus.axial_force_ratio(FocussingOptics(NA=0.65), bead) > 1.5
    assert tweezer_focus.axial_force_ratio(FocussingOptics(NA=0.60), bead) > 1.3
    assert tweezer_focus.axial_force_ratio(FocussingOptics(NA=0.30), bead) < 0.5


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
    else:
        assert np.isnan(beta_ga) and np.isnan(beta_ref)
    if q == 0.0 and a > 0.0:
        assert paul_trap.is_stable(a, q, first_region=False)
        assert np.isclose(paul_trap.characteristic_exponent(a, q, first_region=False), np.sqrt(a), rtol=1e-12)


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
    assert np.allclose(libration.torque(α_iso, circular, k=kλ), optical_torque(α_iso, circular, k=kλ), atol=1e-40)
    assert abs(libration.torque(α_iso, circular, k=kλ)[2]) < 1e-14 * abs(libration.torque(α_iso, circular)[2])

    # Anisotropic dumbbell: matches optical_torque(..., k) exactly
    dumbbell = Dumbbell(68 * nm, material=FUSED_SILICA, λ=λ)
    α = dumbbell.polarisability_tensor(λ, radiation_reaction=True)
    α_lab = libration.polarisability_map(α[0, 0], α[2, 2], 0.35)
    assert np.allclose(libration.torque(α_lab, circular, k=kλ), optical_torque(α_lab, circular, k=kλ), rtol=1e-12, atol=1e-40)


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
    assert np.allclose(array_modes.output_spectrum(Ω, Γ, g, Δ, κ, occ, ω), np.real(mtrap.heterodyne_spectrum(LAM)), rtol=1e-12)
    assert np.allclose(array_modes.homodyne_spectrum(Ω, Γ, g, Δ, κ, occ, ω, mtrap.cavity.θhom), np.real(mtrap.homodyne_spectrum(LAM)), rtol=1e-12)
