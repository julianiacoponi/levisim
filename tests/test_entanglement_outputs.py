"""
Entanglement outputs for directly coupled particles (covariance with and without the cavity, exact
Lyapunov evolution, particle bipartitions) and the decoherence budget
"""
import math
import warnings

import numpy as np
import pytest
from scipy.integrate import quad, solve_ivp
from scipy.linalg import expm

from levisim.analysis.gaussian_states import (
    direct_sum,
    is_physical,
    log_negativity,
    mean_phonon_numbers,
    squeezed_thermal_covariance,
    symplectic_eigenvalues,
    two_mode_squeezed_vacuum,
)
from levisim.core.constants import c, e, kB, ħ, π
from levisim.core.units import kHz, nm, μm
from levisim.core.warnings import LevisimWarning
from levisim.multiphysics.covariance import (
    covariance_evolution,
    dimension_covariance,
    evolve_covariance,
    particle_log_negativity,
    particle_mode_indices,
    product_state_covariance,
    quadrature_matrices,
    steady_state_covariance,
)
from levisim.multiphysics.decoherence import (
    blackbody_localisation_parameters,
    decoherence_budget,
    electric_field_noise_heating_rate,
)
from levisim.multiphysics.multitrap import MultiTrap
from levisim.multiphysics.output_modes import QuadratureSystem
from levisim.multiphysics.quadrature_squeezing import output_quadrature_spectra, steady_state_covariance_with_noise
from levisim.multiphysics.two_tone import two_tone_rwa_steady_state, two_tone_steady_state
from levisim.multiphysics.utils.shelf import (
    DEFAULT_cavity_kwargs,
    DEFAULT_gas_kwargs,
    PHASE_DEPENDENT_toy_params,
)
from levisim.physics.bead import Bead
from levisim.physics.gas import Gas
from levisim.physics.interactions import Coulomb, G_newton, NewtonianGravity
from levisim.physics.material import Material
from levisim.physics.particle import Sphere
from levisim.physics.shapes import Cylinder, Dumbbell, Spheroid
from levisim.physics.tabulated import TabulatedParticle

OSMIUM = Material('osmium', ρ=22590.0, permittivity=4.0)


def gravity_pair(ω=0.01, R=1e-3, separation_factor=2.1, P=0.0, **kwargs):
    """Two osmium spheres coupled by gravity along x (Krisnanda et al., npj Quantum Inf. 6, 12 (2020))"""
    particles = [Sphere(r=R, material=OSMIUM), Sphere(r=R, material=OSMIUM)]
    L = separation_factor * R
    kwargs.setdefault('photon_recoil', False)
    kwargs.setdefault('static_cavity_shifts', False)
    # ω is the paper's trap frequency without the gravitational self-stiffness, which shifts it to
    # ω·√(1 - η): 'all' adds the interaction's self-stiffness to the override_Ω_dict frequencies too
    kwargs.setdefault('interaction_frequency_shifts', 'all')
    return MultiTrap(
        num_traps=2, Cartesian_axes_per_trap=1, beads=particles, trap_positions=[(0, 0, 0), (L, 0, 0)],
        trap_kwargs=[{'override_Ω_dict': {'x': ω, 'y': ω, 'z': ω}}] * 2, interactions=[NewtonianGravity()],
        gas_kwargs={'P': P}, **kwargs,
    ), 2 * G_newton * particles[0].m / (ω**2 * L**3)


# --------------------------------------------------------------------------------------------------
# Gaussian states
# --------------------------------------------------------------------------------------------------
def test_squeezed_thermal_covariance():
    r = 15 * math.log(10) / 20
    assert r == pytest.approx(1.727, abs=1e-3)
    V = squeezed_thermal_covariance(0.3, r, 0.4)
    assert np.linalg.det(V) == pytest.approx(1.6**2, rel=1e-12)
    assert is_physical(V)
    assert np.allclose(squeezed_thermal_covariance(2.0), 5 * np.eye(2))
    assert squeezed_thermal_covariance(0, 0.5)[0, 0] == pytest.approx(np.exp(-1.0))
    # the squeezed quadrature lies along (cos θ, sin θ) in the X-P plane
    u = np.array([np.cos(0.4), np.sin(0.4)])
    np.testing.assert_allclose(V @ u, 1.6 * 10**(-1.5) * u, rtol=1e-12)


def test_particle_log_negativity_of_a_two_mode_squeezed_vacuum():
    mtrap, _ = gravity_pair()
    V = two_mode_squeezed_vacuum(0.4)
    assert particle_log_negativity(mtrap, V, 1, cavity=False) == pytest.approx(0.8, rel=1e-12, abs=0)
    assert particle_mode_indices(mtrap, 2, cavity=True) == [2]


def toy_chain(num_traps=3, g_direct=None, axes=1, **kwargs):
    """Particles at 100, 101, 99 kHz along x (and 20 kHz less along y), damped at 100 /s towards a bath of 0 K, with the given direct couplings"""
    Ω = {f'{axis}{n}': (100 + detuning - 20*(axis == 'y'))*kHz for n, detuning in zip(range(1, num_traps + 1), (0, 1, -1)) for axis in 'xy'[:axes]}
    toy_params = {'Ω_model': 'custom', 'toy_Ωjn_dict': Ω, 'toy_Γ': 100.0, 'toy_n_bath': 0.0, 'g_direct': g_direct or {}, **kwargs.pop('toy_params', {})}
    return MultiTrap(num_traps=num_traps, Cartesian_axes_per_trap=axes, toy_params=toy_params, **kwargs)


def test_default_partition_is_against_all_other_particles():
    """Particle 1 is entangled with particle 3 only"""
    V = np.eye(6)
    V[np.ix_([0, 1, 4, 5], [0, 1, 4, 5])] = two_mode_squeezed_vacuum(0.4)
    mtrap = toy_chain()
    assert particle_log_negativity(mtrap, V, 1, cavity=False) == pytest.approx(0.8, rel=1e-12, abs=0)
    assert particle_log_negativity(mtrap, V, 1, 2, cavity=False) == 0
    np.testing.assert_allclose(particle_log_negativity(mtrap, np.array([V, np.eye(6)]), 3, 1, cavity=False), [0.8, 0], rtol=1e-12)


@pytest.mark.parametrize('cavity', [True, False])
def test_dimensions_are_found_with_and_without_the_cavity_mode(cavity):
    """x1 and x2 are coupled and x3 is a warm spectator: whatever is read off V must not depend on the cavity mode in front"""
    mtrap = toy_chain(g_direct={('x1', 'x2'): 2*kHz})
    first = 2 if cavity else 0
    V0 = np.diag([1.0]*first + [1.0, 1.0, 1.0, 1.0, 101.0, 101.0])
    V = evolve_covariance(mtrap, V0, [0.0, 30e-6], cavity=cavity)
    np.testing.assert_array_equal(dimension_covariance(mtrap, V[1], ['x2', 'x1'])[:2, 2:], V[1][first + 2:first + 4, first:first + 2])
    np.testing.assert_allclose(mean_phonon_numbers(dimension_covariance(mtrap, V[1], ['x1', 'x2', 'x3'])), [0, 0, 50], rtol=0, atol=0.16)
    E_N = particle_log_negativity(mtrap, V, 1, 2, cavity=cavity)
    assert E_N[1] == pytest.approx(log_negativity(dimension_covariance(mtrap, V, ['x1', 'x2'])[1]), rel=1e-12, abs=0)
    # the exact Hamiltonian evolution without damping
    assert E_N[0] == 0 and E_N[1] == pytest.approx(undamped_log_negativity(mtrap, 30e-6), rel=0.02)


def undamped_log_negativity(mtrap, t):
    """E_N of x1 and x2 at the time t, from their ground states: V = S·Sᵀ with S = exp(A·t) of the two coupled oscillators"""
    Ω1, Ω2, g = mtrap.dimensions['x1'].Ω, mtrap.dimensions['x2'].Ω, mtrap.mechanical_coupling_matrix[0, 1]
    A = np.array([[0, Ω1, 0, 0], [-Ω1, 0, 2*g, 0], [0, 0, 0, Ω2], [2*g, 0, -Ω2, 0]])
    S = expm(A*t)
    flip = np.array([1, -1, 1, 1])
    return -np.log(symplectic_eigenvalues(S @ S.T * np.outer(flip, flip)).min())


def test_covariances_are_not_read_at_the_wrong_place():
    mtrap = toy_chain()
    V = product_state_covariance(mtrap, 0.0, cavity=False)
    for call, message in [
        (lambda: dimension_covariance(mtrap, V[:4, :4], ['x1']), 'V has 4 quadratures, but .* has 8 with the cavity mode and 6 without'),
        (lambda: dimension_covariance(mtrap, V, ['cavity']), 'V has no cavity mode'),
        (lambda: dimension_covariance(mtrap, V, ['x4']), "unknown label 'x4'"),
        (lambda: particle_log_negativity(mtrap, V, 1), 'pass cavity=False'),
        (lambda: particle_log_negativity(mtrap, V, 0, 1, cavity=False), 'no particle .0.: they are numbered from 1 to 3'),
        (lambda: particle_log_negativity(mtrap, V, 1, [1, 2], cavity=False), 'two separate groups'),
        (lambda: particle_log_negativity(mtrap, V, [1, 2, 3], cavity=False), 'two separate groups'),
        (lambda: product_state_covariance(mtrap, -0.3), 'cannot be negative'),
        (lambda: product_state_covariance(mtrap, {'x1': 1.0}), 'got occupations of .*x1'),
        (lambda: product_state_covariance(mtrap, 0.0, squeezing={'x4': 1.0}), 'squeezing of .*x4'),
        (lambda: steady_state_covariance(mtrap, extra_heating={'x4': 1.0}), "unknown label 'x4'"),
    ]:
        with pytest.raises(ValueError, match=message):
            call()


def test_product_state_covariance_places_every_mode():
    mtrap = toy_chain(num_traps=2, axes=2)
    V = product_state_covariance(mtrap, {'x1': 0.3, 'y1': 1.0, 'x2': 2.0, 'y2': 3.0}, squeezing={'x1': (0.5, 0.4), 'x2': 0.2})
    blocks = {'x1': squeezed_thermal_covariance(0.3, 0.5, 0.4), 'y1': 3*np.eye(2), 'x2': 5*np.diag([np.exp(-0.4), np.exp(0.4)]), 'y2': 7*np.eye(2)}
    np.testing.assert_allclose(V, direct_sum(np.eye(2), *(blocks[label] for label in mtrap.labels)), rtol=1e-12)


# --------------------------------------------------------------------------------------------------
# covariances that no quantum state has
# --------------------------------------------------------------------------------------------------
def test_a_one_way_coupling_without_its_noise_warns():
    """
    x2 acts on x1 but not the other way round: without the noise that such a coupling brings along, two motions near the ground state
    end up "entangled". Heated at |g_12 - g_21| each, they are a quantum state and separable
    """
    g = 2*kHz
    calls = [lambda mtrap, **heating: steady_state_covariance(mtrap, cavity=False, **heating),
             lambda mtrap, **heating: evolve_covariance(mtrap, np.eye(4), np.linspace(0, 3e-4, 100), cavity=False, **heating)]
    for call in calls:
        mtrap = toy_chain(num_traps=2, g_direct={('x1', 'x2'): (g, 0.0)}, toy_params={'toy_Γ': 1e3})
        with warnings.catch_warnings():
            warnings.simplefilter('error', LevisimWarning)
            V = call(mtrap, extra_heating={'x1': g, 'x2': g})
            assert np.max(particle_log_negativity(mtrap, V, 1, cavity=False)) == 0
        with pytest.warns(LevisimWarning, match=r'x1 and x2 is not reciprocal .*Both motions must be heated at \|g_jk - g_kj\| or more') as record:
            V = call(mtrap)
        assert len(record) == 1 and record[0].filename == __file__
        with pytest.warns(LevisimWarning, match=r'ν_min = 0\.\d+'):
            particle_log_negativity(mtrap, V, 1, cavity=False)


@pytest.mark.parametrize('calculate', [
    steady_state_covariance,
    lambda mtrap: evolve_covariance(mtrap, np.eye(6), [0.0, 1e-5]),
    lambda mtrap: steady_state_covariance_with_noise(mtrap, noise='force'),
    lambda mtrap: output_quadrature_spectra(mtrap, [100*kHz]),
    QuadratureSystem.from_multitrap,
    lambda mtrap: two_tone_steady_state(mtrap, 0.5, labels=('x1', 'x2')),
    lambda mtrap: two_tone_rwa_steady_state(mtrap, 0.5, labels=('x1', 'x2')),
], ids=['steady state', 'evolution', 'force noise', 'output spectra', 'output modes', 'two tones', 'rotating wave'])
def test_every_use_of_the_matrices_checks_them(calculate, levisim_warnings):
    """A one-way coupling without its noise, and an edit after the matrices were built, are named wherever the matrices are used"""
    mtrap = toy_chain(num_traps=2, g_direct={('x1', 'x2'): (2*kHz, 0.0)}, toy_params={'toy_Γ': 1e3, 'toy_G': 10*kHz})
    mtrap.dimensions['x2'].Ω = 130*kHz
    calculate(mtrap)
    assert len([message for message in levisim_warnings if "was built before the change of dimensions['x2']" in message]) == 1
    assert len([message for message in levisim_warnings if 'x1 and x2 is not reciprocal' in message]) == 1


def test_a_brownian_bath_of_few_quanta_warns_in_the_evolution_too():
    mtrap = toy_chain(num_traps=2, g_direct={('x1', 'x2'): 2*kHz}, toy_params={'toy_Γ': 1e3}, brownian_bath=True)
    V0 = product_state_covariance(mtrap, 0.0, cavity=False)
    with pytest.warns(LevisimWarning, match='violates complete positivity'):
        evolve_covariance(mtrap, V0, [0.0, 3e-4], cavity=False)
    # an initial matrix in another convention is named as the reason, not the bath
    with pytest.warns(LevisimWarning, match='double a matrix whose vacuum is 1/2') as record:
        evolve_covariance(mtrap, V0/2, [0.0, 3e-4], cavity=False)
    assert len(record) == 1


# --------------------------------------------------------------------------------------------------
# covariance with and without the cavity
# --------------------------------------------------------------------------------------------------
def test_default_steady_state_is_unchanged_and_cavity_false_drops_the_cavity():
    mtrap = MultiTrap(num_traps=2, toy_params=PHASE_DEPENDENT_toy_params, gas_kwargs=DEFAULT_gas_kwargs,
                      cavity_kwargs=DEFAULT_cavity_kwargs)
    A, D = quadrature_matrices(mtrap)
    assert A.shape == (10, 10)
    V = steady_state_covariance(mtrap)
    assert np.allclose(A @ V + V @ A.T + D, 0, atol=1e-9 * np.abs(D).max())
    A_mech, D_mech = quadrature_matrices(mtrap, cavity=False)
    assert np.array_equal(A_mech, A[2:, 2:]) and np.array_equal(D_mech, D[2:, 2:])
    V_mech = steady_state_covariance(mtrap, cavity=False)
    # without the cavity each toy mode is alone in its bath
    for k, label in enumerate(mtrap.labels):
        dim = mtrap.dimensions[label]
        assert V_mech[2*k, 2*k] == pytest.approx(2 * dim.noise_phonons_exact + 1, rel=1e-9)
    heated = steady_state_covariance(mtrap, cavity=False, extra_heating={'x1': 10 * mtrap.dimensions['x1'].Γ})
    assert heated[0, 0] == pytest.approx(V_mech[0, 0] + 20, rel=1e-9)


@pytest.mark.parametrize('brownian_bath', [False, True])
def test_extra_heating_adds_its_rate_over_the_damping_to_the_phonons(brownian_bath):
    """Also for a bath that heats the momentum only, which reaches the position within a period"""
    labels, rates = ('x1', 'y1'), {'x1': 5*kHz, 'y1': 3*kHz}
    toy_params = {
        'Ω_model': 'custom', 'toy_Ωjn_dict': {'x1': 150*kHz, 'y1': 120*kHz}, 'use_Γ_formula': False, 'Γjn_dict': {'x1': 1*kHz, 'y1': 2*kHz}, 'T': 1e-4,
        'gjn_dict': {'x1': -1e-9, 'y1': -1e-9},
    }
    mtrap = MultiTrap(num_traps=1, Cartesian_axes_per_trap=2, toy_params=toy_params, cavity_kwargs={'κ': 80*kHz, 'Δ': -150*kHz}, brownian_bath=brownian_bath)
    V = steady_state_covariance(mtrap, cavity=False, extra_heating=rates)
    expected = [mtrap.dimensions[label].noise_phonons_exact + rates[label]/mtrap.dimensions[label].Γ for label in labels]
    np.testing.assert_allclose(mean_phonon_numbers(V), expected, rtol=1e-9)


def test_covariance_evolution_matches_a_direct_ode_and_the_steady_state():
    mtrap = MultiTrap(num_traps=2, toy_params=PHASE_DEPENDENT_toy_params, gas_kwargs=DEFAULT_gas_kwargs,
                      cavity_kwargs=DEFAULT_cavity_kwargs)
    A, D = quadrature_matrices(mtrap, cavity=False)
    V0 = product_state_covariance(mtrap, 0.0, cavity=False)
    times = np.array([0.0, 1e-6, 3e-6, 1e-5])
    V = covariance_evolution(A, D, V0, times)
    n = A.shape[0]
    solution = solve_ivp(lambda t, v: (A @ v.reshape(n, n) + v.reshape(n, n) @ A.T + D).ravel(),
                         (0, times[-1]), V0.ravel(), t_eval=times, rtol=1e-11, atol=1e-11, method='DOP853')
    for k in range(len(times)):
        np.testing.assert_allclose(V[k], solution.y[:, k].reshape(n, n), rtol=1e-7, atol=1e-7)
    long = covariance_evolution(A, D, V0, [0.0, 50 / mtrap.dimensions['x1'].Γ])[-1]
    V_ss = steady_state_covariance(mtrap, cavity=False)
    # ~10⁸ oscillation periods in ~30 exact doublings: round-off accumulates to ~4e-8
    np.testing.assert_allclose(long, V_ss, rtol=4e-7, atol=1e-12 * np.abs(V_ss).max())
    with pytest.raises(ValueError):
        covariance_evolution(A, D, V0, [1.0, 0.5])


def test_covariance_evolution_of_a_generic_system_matches_a_direct_ode():
    """A non-normal drift matrix, diffusion of the momenta only and unequal for the two modes, and squeezed initial states"""
    Ω, Γ = 2*π, 0.9
    A = np.array([[0, Ω, 0, 0], [-Ω, -Γ, 1.1, 0], [0, 0, 0, 0.8*Ω], [1.1, 0, -0.8*Ω, -Γ]])
    D = np.diag([0, 3.0, 0, 1.0])
    V0 = direct_sum(squeezed_thermal_covariance(0.2, 0.6, 0.4), squeezed_thermal_covariance(0.0, -0.3, 1.0))
    times = [0.0, 0.13, 0.37, 0.9, 1.7, 2.0]
    ode = solve_ivp(lambda t, v: (A @ v.reshape(4, 4) + v.reshape(4, 4) @ A.T + D).ravel(), (0, 2.0), V0.ravel(), t_eval=times,
                    method='DOP853', rtol=1e-12, atol=1e-13)
    np.testing.assert_allclose(covariance_evolution(A, D, V0, times), ode.y.T.reshape(-1, 4, 4), rtol=0, atol=1e-10)


# --------------------------------------------------------------------------------------------------
# gravity-mediated entanglement: Krisnanda et al., npj Quantum Inf. 6, 12 (2020)
# --------------------------------------------------------------------------------------------------
def test_gravity_coupling_and_frequency_shift_from_the_interaction():
    ω = 0.01
    mtrap, η = gravity_pair(ω)
    # η = 8πGρ/(3·2.1³·ω²) = 1.36e-6/ω² for osmium (the paper's value)
    assert η * ω**2 == pytest.approx(1.36e-6, rel=5e-3)
    assert mtrap.dimensions['x1'].Ω == pytest.approx(ω * np.sqrt(1 - η), rel=1e-12, abs=0)
    unshifted, _ = gravity_pair(ω, interaction_frequency_shifts=False)
    assert unshifted.dimensions['x1'].Ω == ω
    # by default measured frequencies (override_Ω_dict) already contain the self-stiffness: unshifted,
    # with the pair coupling still added
    measured, _ = gravity_pair(ω, interaction_frequency_shifts=True)
    assert measured.dimensions['x1'].Ω == ω
    assert np.array_equal(measured.mechanical_coupling_matrix, unshifted.mechanical_coupling_matrix)
    assert measured.mechanical_coupling_matrix[0, 1] != 0


def test_gravitational_entanglement_from_the_ground_states_in_closed_form():
    """
    The paper's estimate E_max ≈ η/ln 2 bits = η nats at t ≈ π/(2(1 - η)ω) without damping is the first order in η of -½ln(1 - 2η) at
    t = π/(2ω√(1 - 2η)): from the ground states at ω, the centre of mass stays in its ground state, and the relative motion
    oscillates at ω√(1 - 2η)
    """
    ω = 0.01
    mtrap, η = gravity_pair(ω)
    zpf_ratio = np.sqrt(1 - η)                              # levisim's unit is the zero-point motion at Ω = ω√(1 - η)
    V0 = np.diag([zpf_ratio, 1/zpf_ratio] * 2)
    t_max = π / (2 * ω * np.sqrt(1 - 2*η))
    assert t_max == pytest.approx(π / (2 * (1 - η) * ω), rel=η**2)
    E = particle_log_negativity(mtrap, evolve_covariance(mtrap, V0, [0.0, 0.9*t_max, t_max, 1.1*t_max], cavity=False), 1, cavity=False)
    assert E[2] == pytest.approx(-0.5 * np.log(1 - 2*η), rel=1e-9, abs=0)
    assert E[0] == pytest.approx(0, abs=1e-12) and E[1] < E[2] > E[3]


def test_thermal_initial_states_lower_the_entanglement_by_ln_2n_plus_1():
    """E_max = E_max(n = 0) - ln(2n + 1), i.e. η/ln 2 - log2(2n + 1) bits to first order; here from levisim's ground states, those at ω√(1 - η)"""
    ω = 0.01
    mtrap, η = gravity_pair(ω)
    times = np.linspace(0, π / ω, 1601)
    E_max = {}
    for n in (0.0, 0.001, 0.003):
        V = evolve_covariance(mtrap, product_state_covariance(mtrap, n, cavity=False), times, cavity=False)
        E_max[n] = particle_log_negativity(mtrap, V, 1, cavity=False).max()
    assert E_max[0.0] == pytest.approx(-0.5 * np.log(1 - 2*η), rel=2e-4, abs=0)
    for n in (0.001, 0.003):
        assert E_max[n] == pytest.approx(E_max[0.0] - np.log(2*n + 1), rel=1e-11, abs=0)


@pytest.mark.parametrize('θ', [0.0, π / 4])
def test_squeezed_states_reach_the_sum_of_squeezings(θ):
    """
    E_max ≈ |s_A + s_B| (nats) for any squeezing direction and any coupling (η ≪ s), with η/2 as the next term; the coupling
    sets the time of the maximum, π/(2ηω)
    """
    ω, s = 0.01, 0.5
    mtrap, η = gravity_pair(ω)
    times = np.linspace(0, π / (η * ω), 2001)
    V0 = product_state_covariance(mtrap, 0.0, cavity=False, squeezing={'x1': (s, θ), 'x2': (s, θ)})
    E = particle_log_negativity(mtrap, evolve_covariance(mtrap, V0, times, cavity=False), 1, cavity=False)
    assert E.max() == pytest.approx(2*s + η/2, abs=5e-4)
    assert times[np.argmax(E)] == pytest.approx(π / (2 * η * ω), rel=0.03)


def test_heating_threshold_of_gravitational_entanglement():
    """
    From the ground states the coupling alone gives E(t) = η·|sin ωt|, and a heating rate Γ·n lowers it by 2Γn·t (first order in η): the
    pair is entangled only for 2Γn < ηω. For Γn = ηω/4 the maximum, at ωt = π/3, is η·(√3/2 - π/6)
    """
    ω = 0.01
    hot, η = gravity_pair(ω, P=1e-6)
    heating_rate = hot.dimensions['x1'].Γ * hot.dimensions['x1'].noise_phonons_exact       # ∝ pressure
    times = np.linspace(0, π / ω, 801)
    E_max = {}
    for x in (0.25, 0.45, 0.55):
        mtrap, _ = gravity_pair(ω, P=1e-6 * x * η * ω / heating_rate)
        V = evolve_covariance(mtrap, product_state_covariance(mtrap, 0.0, cavity=False), times, cavity=False)
        E_max[x] = particle_log_negativity(mtrap, V, 1, cavity=False).max()
    assert E_max[0.25] == pytest.approx(η * (np.sqrt(3)/2 - π/6), rel=0.03, abs=0)
    assert E_max[0.45] > 1e-3 * η
    assert E_max[0.55] < 1e-12


# --------------------------------------------------------------------------------------------------
# decoherence budget
# --------------------------------------------------------------------------------------------------
def charged_beads():
    beads = [Bead(r=60.1*nm, Φ=0.0, charge=100), Bead(r=60.2*nm, Φ=0.0, charge=0)]
    return MultiTrap(num_traps=2, beads=beads, trap_positions=[(0, 0, 0), (0, 10*μm, 0)], interactions=[Coulomb()],
                     static_cavity_shifts=False)


def localisation_by_thermal_photons(cross_section, mean_square_recoil, T):
    """
    Λ = ½ × rate × 〈q_x²〉 [1/(m²·s)] from the Planck spectrum: photons of density k²/(π²(e^x - 1)) per dk, x = ħck/(kB·T), arrive with
    speed c, meet the cross-section σ(k), and each changes the momentum along x by ħq_x with 〈q_x²〉 = mean_square_recoil·k²
    """
    k_T = kB * T / (ħ * c)

    def integrand(x):
        k = x * k_T
        return 0.5 * c * k**2 / (π**2 * np.expm1(x)) * cross_section(k) * mean_square_recoil * k**2 * k_T
    return quad(integrand, 0, 80, epsabs=0, epsrel=1e-11, limit=200)[0]


def test_blackbody_localisation_from_the_planck_spectrum():
    """
    Absorbed and emitted photons (σ = 4πkR³·Im β) come from all directions, 〈q_x²〉 = k²/3; a dipole scatters as much forwards as
    backwards, 〈q_x²〉 = 2k²/3, with σ = (8π/3)k⁴R⁶·(Re β)² in the convention of Romero-Isart (2011)
    """
    R, T, T_internal, ε = 50*nm, 4.5, 200.0, 2.1 + 0.57j
    β = (ε - 1) / (ε + 2)
    Λ_sc, Λ_e, Λ_a = blackbody_localisation_parameters(R, T, T_internal, ε)
    assert Λ_sc == pytest.approx(localisation_by_thermal_photons(lambda k: 8*π/3 * k**4 * R**6 * β.real**2, 2/3, T), rel=1e-9, abs=0)
    assert Λ_a == pytest.approx(localisation_by_thermal_photons(lambda k: 4*π * k * R**3 * β.imag, 1/3, T), rel=1e-9, abs=0)
    assert Λ_e == pytest.approx(localisation_by_thermal_photons(lambda k: 4*π * k * R**3 * β.imag, 1/3, T_internal), rel=1e-9, abs=0)


def test_recoil_heating_of_the_budget_does_not_depend_on_the_static_shift():
    """Γ_rec·Ω = D_pp/(2mħ) is a property of the light, whatever the frequency shifted by the cavity field"""
    mtrap = MultiTrap(num_traps=1, Cartesian_axes_per_trap=3, beads=[Bead(Φ=π/4)], cavity_kwargs=DEFAULT_cavity_kwargs,
                      gas_kwargs=DEFAULT_gas_kwargs, photon_recoil=True)
    budget = decoherence_budget(mtrap)
    shifts = []
    for label, dim in mtrap.dimensions.items():
        Ω_trap = dim.trap.Ωj[dim.axis]
        expected = dim.trap.photon_recoil_heating_rates[dim.axis] * Ω_trap
        assert mtrap.recoil_heating_rate_dict[label] * dim.Ω == pytest.approx(expected, rel=1e-12, abs=0)
        assert budget[label]['photon_recoil'] * dim.Ω == pytest.approx(expected, rel=1e-12, abs=0)
        shifts.append(abs(dim.Ω / Ω_trap - 1))
    assert max(shifts) > 0.05


def test_decoherence_budget_entries():
    mtrap = charged_beads()
    budget = decoherence_budget(mtrap, T_environment=300.0, T_internal=[500.0, 300.0], electric_field_noise=1e-6)
    assert set(budget) == set(mtrap.labels)
    assert budget.included == ('gas', 'trap_elements', 'photon_recoil')
    for label, rates in budget.items():
        dim = mtrap.dimensions[label]
        assert rates['gas'] == pytest.approx(dim.Γ * dim.noise_phonons_exact, rel=1e-14)
        assert rates['photon_recoil'] == pytest.approx(mtrap.recoil_heating_rate_dict[label], rel=1e-14)
        assert rates['total'] == pytest.approx(sum(v for k, v in rates.items() if k != 'total'), rel=1e-14)
    # emission at T_i = 500 K exceeds absorption at 300 K by (5/3)⁶ for particle 1, equal for particle 2
    x1, x2 = budget['x1'], budget['x2']
    assert x1['blackbody_emission'] / x1['blackbody_absorption'] == pytest.approx((5/3)**6, rel=1e-12)
    assert x2['blackbody_emission'] == pytest.approx(x2['blackbody_absorption'], rel=1e-14, abs=0)
    # Λ[x, [x, ρ]] heats at d〈p²〉/dt = 2ħ²Λ, i.e. at 2ħ²Λ/(2m·ħΩ) phonons per second
    dim1 = mtrap.dimensions['x1']
    Λs = blackbody_localisation_parameters(mtrap.traps[0].bead.r, 300.0, 500.0)
    for name, Λ in zip(('blackbody_scattering', 'blackbody_emission', 'blackbody_absorption'), Λs):
        assert x1[name] == pytest.approx(2 * ħ**2 * Λ / (2 * dim1.m) / (ħ * dim1.Ω), rel=1e-13, abs=0)
    # literature order-of-magnitude check for room-temperature 60 nm silica at ~150 kHz:
    # emission/absorption dominates over scattering (R ≪ λ_th) and lies around 1e-5 to 1e-2 phonons/s
    assert 1e-5 < x2['blackbody_emission'] < 1e-2
    assert x2['blackbody_scattering'] < 1e-3 * x2['blackbody_emission']
    # the charge-free particle feels no field noise
    assert x2['electric_field_noise'] == 0
    dim = mtrap.dimensions['x1']
    assert x1['electric_field_noise'] == pytest.approx((100 * e)**2 * 1e-6 / (4 * dim.m * ħ * dim.Ω), rel=1e-14)
    extra = budget.extra_heating()
    assert extra['x1'] == pytest.approx(x1['total'] - x1['gas'] - x1['photon_recoil'], rel=1e-12)
    assert 'electric_field_noise' in budget.table()


def test_electric_field_noise_heats_by_the_diffusion_of_the_momentum():
    """Single-sided S_E at Ω is a white force noise q²·S_E/2 (two-sided): d〈p²〉/dt = q²·S_E/2, divided by 2m·ħΩ"""
    q, S_E, m, Ω = 3*e, 2e-9, 4e-18, 2*π*1.3e5
    assert electric_field_noise_heating_rate(q, S_E, m, Ω) == pytest.approx(q**2 * S_E/2 / (2*m) / (ħ*Ω), rel=1e-14, abs=0)


def test_budget_heating_enters_the_covariance():
    mtrap = charged_beads()
    budget = decoherence_budget(mtrap, electric_field_noise=1e-3)
    _A, D = quadrature_matrices(mtrap, cavity=False)
    _, D_heated = quadrature_matrices(mtrap, cavity=False, extra_heating=budget.extra_heating())
    k = mtrap.label_to_index['x1']
    assert D_heated[2*k, 2*k] - D[2*k, 2*k] == pytest.approx(2 * budget.extra_heating()['x1'], rel=1e-12)


def test_budget_needs_physical_parameters():
    mtrap = MultiTrap(num_traps=2, toy_params=PHASE_DEPENDENT_toy_params)
    with pytest.raises(ValueError, match='physical'):
        decoherence_budget(mtrap)


def test_blackbody_size_warning():
    """It names the rates that leave the dipole limit, and says in which direction each is wrong"""
    mtrap, _ = gravity_pair()  # 1 mm spheres
    with pytest.warns(LevisimWarning, match='x1: .* for the scattering and absorption.*x1: .* for the emission.*too large.*too small'):
        assert decoherence_budget(mtrap, T_environment=4.0).warnings
    small = charged_beads()
    with warnings.catch_warnings():
        warnings.simplefilter('error')
        assert not decoherence_budget(small, T_environment=300.0).warnings
    with pytest.warns(LevisimWarning):
        hot = decoherence_budget(one_dark_particle(Bead(r=500*nm)), T_environment=4.0, T_internal=800.0)
    assert len(hot.warnings) == 1 and 'for the emission' in hot.warnings[0]


def one_dark_particle(particle, axes=1, P=1e-9, **kwargs):
    """A particle in a trap without light, given by its frequencies of about 1 kHz, in a gas of 300 K"""
    return MultiTrap(
        num_traps=1, Cartesian_axes_per_trap=axes, beads=[particle], photon_recoil=False, static_cavity_shifts=False,
        trap_kwargs=[{'override_Ω_dict': {'x': 1*kHz, 'y': 1.1*kHz, 'z': 0.9*kHz}}], gas_kwargs={'P': P, 'T': 300.0},
        dropped_axis_warning=False, **kwargs,
    )


@pytest.mark.parametrize('T_internal', [4.0, 300.0, 600.0, 1000.0, 1500.0])
def test_a_hot_surface_heats_by_the_molecules_that_leave_it(T_internal):
    """
    Kinetic theory of a sphere that re-emits every molecule with a Maxwell distribution of its own temperature. In units of √(m_g·kB·T),
    with the flux of molecules p·exp(-p²/2) along the normal, a molecule brings 〈p_n〉 = √(π/2), 〈p_n²〉 = 2 and 〈p_t²〉 = 1 per tangential
    axis and leaves with the same times γ or γ², γ² = T_i/T, so its kick has the mean square ⅓[2 + 2γ² + πγ + 2(1 + γ²)] along each axis
    """
    mtrap = one_dark_particle(Bead(r=100*nm))
    budget = decoherence_budget(mtrap, T_environment=300.0, T_internal=T_internal)
    γ = np.sqrt(T_internal / 300.0)
    kick = (2 + 2*γ**2 + π*γ + 2*(1 + γ**2)) / 3
    cold_kick = (2 + 2 + π + 2*2) / 3
    x1 = budget['x1']
    assert x1['gas'] == pytest.approx(mtrap.dimensions['x1'].Γ_gas * mtrap.dimensions['x1'].noise_phonons_exact, rel=1e-14, abs=0)
    assert (x1['gas'] + x1['gas_hot_surface']) / x1['gas'] == pytest.approx(kick / cold_kick, rel=1e-6, abs=0)
    assert 'gas_hot_surface' not in budget.included
    assert budget.extra_heating()['x1'] == pytest.approx(x1['total'] - x1['gas'], rel=1e-9, abs=1e-12)


def test_a_hot_surface_twists_a_libration():
    """Only the tangential kicks turn a sphere: they grow as (1 + T_i/T)/2, and so they do for a spheroid that is almost one"""
    almost_a_sphere = Spheroid(100.01*nm, 99.99*nm)
    mtrap = MultiTrap(
        num_traps=1, Cartesian_axes_per_trap=('x', 'β'), beads=[almost_a_sphere], photon_recoil=False, gas_kwargs={'P': 1e-9, 'T': 300.0},
        trap_kwargs=[{'override_Ω_dict': {'x': 100*kHz, 'β': 50*kHz}}], dropped_axis_warning=False, static_cavity_shifts=False,
    )
    rates = decoherence_budget(mtrap, T_internal=[900.0])['β1']
    assert rates['gas_hot_surface'] / rates['gas'] == pytest.approx((1 + 900/300) / 2 - 1, rel=1e-3, abs=0)
    assert rates['blackbody_emission'] == 0


@pytest.mark.parametrize('particle', [
    Spheroid(100*nm, 100*nm), Spheroid(150*nm, 80*nm), Cylinder(200*nm, 70*nm), Dumbbell(80*nm, 80*nm),
    TabulatedParticle.from_particle(Bead(r=100*nm), gas=Gas(P=1e-9)),
], ids=lambda particle: type(particle).__name__)
def test_blackbody_rates_of_a_particle_that_is_no_sphere(particle):
    """They were zero without a word. Emission and absorption go as the volume, so per mass they are those of any sphere of silica"""
    sphere = decoherence_budget(one_dark_particle(Bead(r=100*nm)), T_environment=300.0)['x1']
    rates = decoherence_budget(one_dark_particle(particle), T_environment=300.0)['x1']
    for name in ('blackbody_emission', 'blackbody_absorption'):
        assert rates[name] == pytest.approx(sphere[name], rel=1e-9, abs=0) and rates[name] > 0
    assert rates['blackbody_scattering'] == pytest.approx(sphere['blackbody_scattering'] * particle.V / Bead(r=100*nm).V, rel=1e-9, abs=0)


def test_the_longest_half_axis_decides_on_the_dipole_limit():
    needle = Spheroid(1000*nm, 50*nm)       # volume of a sphere of 136 nm: R·kB·T/(ħc) = 0.018 and 0.131 at 300 K
    with pytest.warns(LevisimWarning, match='outside its validity: x1: .* = 0.131 '):
        decoherence_budget(one_dark_particle(needle))


def test_what_a_tabulated_particle_does_not_know_is_left_out_with_a_warning():
    bead, gas = Bead(r=100*nm), Gas(P=1e-9)
    known = TabulatedParticle.from_particle(bead, gas=gas)
    with pytest.warns(LevisimWarning, match='leaves out: x1: heating by the gas of a surface at 900 K'):
        budget = decoherence_budget(one_dark_particle(known), T_internal=900.0)
    assert budget['x1']['gas_hot_surface'] == 0 and len(budget.warnings) == 1
    # no volume
    known._volume = None
    with pytest.warns(LevisimWarning, match='leaves out: x1: blackbody rates'):
        budget = decoherence_budget(one_dark_particle(known))
    assert budget['x1']['blackbody_emission'] == 0


def test_electric_field_noise_by_trap_or_by_mode():
    """A key that names no mode was ignored: {'x1': ...} gave no heating at all"""
    beads = [Bead(r=60*nm, Φ=0.0, charge=100), Bead(r=60*nm, Φ=0.0, charge=50)]
    mtrap = MultiTrap(num_traps=2, Cartesian_axes_per_trap=2, beads=beads, static_cavity_shifts=False)
    budget = decoherence_budget(mtrap, electric_field_noise={1: 2e-6, 'y1': 5e-6, 'x2': 1e-6})
    for label, S_E in (('x1', 2e-6), ('y1', 5e-6), ('x2', 1e-6), ('y2', 0.0)):
        dim = mtrap.dimensions[label]
        assert budget[label]['electric_field_noise'] == pytest.approx(dim.trap.bead.q**2 * S_E / (4 * dim.m * ħ * dim.Ω), rel=1e-14, abs=0)
    for unknown in (0, 3, 'z1', 'x', 'x3'):
        with pytest.raises(ValueError, match='neither trap indices'):
            decoherence_budget(mtrap, electric_field_noise={1: 1e-6, unknown: 1e-6})
    with pytest.raises(ValueError, match='one per trap'):
        decoherence_budget(mtrap, T_internal=[300.0])
