"""
Equivalence of the noise vectors across calculation methods

Converted from notebooks/multiphysics/tests/test_noise_vectors_fast.ipynb (and its slower
sibling), whose threshold was a relative difference of 1e-12 for every component. No
double-precision calculation reaches that where a component passes through zero, so each
component is compared twice. Largest differences between two methods, for the 2×2 system with
unequal tweezer phases, whose frequency grid contains the resonance of x2:

- relative to the largest component of the same operator: 4e-12 (positions) and 2e-14 (light);
  the threshold is 1e-11 (`ROW_TOLERANCE`)
- relative to the component itself: 4e-8, with a median of 4e-16; the threshold is 1e-6
  (difficulty_level='easy')

The spectra, which sum the squares of the components, agree to 1e-12 (see
test_method_equivalence.py).
"""
import numpy as np
import pytest

from levisim.core.units import kHz
from levisim.multiphysics.enums.noise_vector import NoiseVectorType
from levisim.multiphysics.enums.quantum_linear_theory_method import QuantumLinearTheoryMethod
from levisim.multiphysics.multitrap import MultiTrap
from _array_compare import (
    assert_arrays_agree_within_threshold as assert_arrays_agree,
)
from _coupled_systems import COUPLED_SYSTEMS, coupled_system

LAM = QuantumLinearTheoryMethod.LINEAR_AMPLIFIER_MODEL
HYBRID_LAM = QuantumLinearTheoryMethod.HYBRID_LINEAR_AMPLIFIER_MODEL
NUMERICAL_H = QuantumLinearTheoryMethod.NUMERICAL_HYBRIDISATION
POWER_SERIES_H = QuantumLinearTheoryMethod.POWER_SERIES_HYBRIDISATION
ANALYTIC_INSIDE = QuantumLinearTheoryMethod.ANALYTIC_INSIDE_CAVITY
ANALYTIC_OUTPUT = QuantumLinearTheoryMethod.ANALYTIC_CAVITY_OUTPUT

NON_ANALYTIC = [LAM, HYBRID_LAM, NUMERICAL_H, POWER_SERIES_H]
ALL_METHODS = NON_ANALYTIC + [ANALYTIC_INSIDE, ANALYTIC_OUTPUT]

# the notebook swept +/-350 kHz at 0.1 kHz resolution; a sample across the resonances is
# enough to catch a method diverging, and keeps the suite to seconds rather than minutes
OMEGA_RANGE = np.arange(260, 310, 2.0) * kHz

# see the module docstring
DIFFICULTY = 'easy'
ROW_TOLERANCE = 1e-11

NOISE_VECTOR_GETTERS = {
    NoiseVectorType.HYBRIDISED_POSITIONS: 'hybridised_positions',
    NoiseVectorType.LIGHT_INSIDE_CAVITY: 'light_noise_vectors',
    NoiseVectorType.CAVITY_OUTPUT_LIGHT: 'output_light_noise_vectors',
}


def noise_vectors_per_method(mtrap, noise_vector_type, methods):
    """{method: array of shape (n_omega, n_rows, n_noise_operators)}"""
    getter = getattr(mtrap, NOISE_VECTOR_GETTERS[noise_vector_type])
    return {
        method: np.array([getter(method, ω) for ω in mtrap.ω_range])
        for method in methods
    }


LIGHT_TYPES = [NoiseVectorType.LIGHT_INSIDE_CAVITY, NoiseVectorType.CAVITY_OUTPUT_LIGHT]


def assert_rows_agree(noise_vectors, reference):
    """|difference| < ROW_TOLERANCE of the largest component of the row (the last axis: the noise operators)"""
    difference = np.abs(np.asarray(noise_vectors) - reference)
    assert np.all(difference < ROW_TOLERANCE * np.abs(reference).max(axis=-1, keepdims=True))


def compare_components(mtrap, noise_vector_type, methods, difficulty=DIFFICULTY):
    """Compares every (row, noise operator) component of the noise vector across the methods"""
    per_method = noise_vectors_per_method(mtrap, noise_vector_type, methods)
    for method in methods[1:]:
        assert_rows_agree(per_method[method], per_method[methods[0]])
    n_rows = 2 if noise_vector_type.is_light else mtrap.num_dimensions
    for row_index in range(n_rows):
        for noise_index in range(mtrap.num_operators):
            arrays = {
                f'component[{row_index}, {noise_index}] via {method!r}':
                    per_method[method][:, row_index, noise_index]
                for method in methods
            }
            assert_arrays_agree(arrays, difficulty_level=difficulty)


@pytest.mark.parametrize('noise_vector_type', list(NOISE_VECTOR_GETTERS))
def test_noise_vectors_agree_across_non_analytic_methods(
    make_phase_dependent_mtrap, noise_vector_type,
):
    """
    LAM, Hybrid LAM, Numerical H and Power Series H must agree on every noise vector component

    A real regression in any of these now fails the suite, where the notebook printed FAILED
    and carried on.
    """
    mtrap = make_phase_dependent_mtrap('2×2', ω_range=OMEGA_RANGE)
    compare_components(mtrap, noise_vector_type, NON_ANALYTIC)


@pytest.mark.parametrize('noise_vector_type', LIGHT_TYPES)
def test_light_noise_vectors_agree_including_analytic_methods(
    make_phase_dependent_mtrap, noise_vector_type,
):
    """
    For the light noise vectors, the analytic methods agree with LAM and hybridisation.
    """
    mtrap = make_phase_dependent_mtrap('2×2', ω_range=OMEGA_RANGE)
    compare_components(mtrap, noise_vector_type, ALL_METHODS)


def test_analytic_hybridised_positions_agree_with_lam(make_phase_dependent_mtrap):
    """
    The analytic hybridised positions match LAM component by component

    Before the analytic closed form was fixed at exact resonances, the worst component on this
    2×2 unequal-phase system was off by ~5e-3. Its largest relative difference is now 4e-8, at a
    component that passes through zero, and 1e-12 of the largest component of its row.
    """
    mtrap = make_phase_dependent_mtrap('2×2', ω_range=OMEGA_RANGE)
    per_method = noise_vectors_per_method(
        mtrap, NoiseVectorType.HYBRIDISED_POSITIONS, [LAM, ANALYTIC_INSIDE, ANALYTIC_OUTPUT],
    )
    reference = per_method[LAM]
    for method in (ANALYTIC_INSIDE, ANALYTIC_OUTPUT):
        assert_rows_agree(per_method[method], reference)
        relative = np.abs(per_method[method] - reference) / np.maximum(np.abs(reference), 1e-300)
        assert np.median(relative) < 1e-12, f'{method!r} median {np.median(relative):.3e}'
        assert np.max(relative) < 1e-6, f'{method!r} max {np.max(relative):.3e}'


def test_noise_vector_agreement_is_near_machine_precision(make_phase_dependent_mtrap):
    """
    Pins the measured agreement of the light noise vectors, so a loss of accuracy is visible

    Few components pass through zero: over all of them the median and the mean of the relative
    difference are far below the threshold for one component (difficulty_level='easy').
    """
    mtrap = make_phase_dependent_mtrap('2×2', ω_range=OMEGA_RANGE)
    per_method = noise_vectors_per_method(
        mtrap, NoiseVectorType.LIGHT_INSIDE_CAVITY, ALL_METHODS,
    )
    reference = per_method[LAM]
    for method in ALL_METHODS:
        if method is LAM:
            continue
        relative = np.abs(per_method[method] - reference) / np.maximum(np.abs(reference), 1e-300)
        assert np.median(relative) < 1e-12, f'{method!r} median {np.median(relative):.3e}'
        assert np.mean(relative) < 1e-8, f'{method!r} mean {np.mean(relative):.3e}'


# ----------------------------------------------------------------------------------------------
# EVERY KIND OF COUPLING AND DAMPING
# ----------------------------------------------------------------------------------------------
@pytest.fixture(scope='module', params=COUPLED_SYSTEMS)
def coupled(request):
    return coupled_system(request.param)


@pytest.mark.parametrize('method', ALL_METHODS[1:], ids=lambda method: method.name)
def test_noise_vectors_of_every_method_match_lam(coupled, method):
    """All functions of one frequency, across the grid and exactly at every mechanical frequency"""
    for ω in [*coupled.ω_range[::5], *(dim.Ω for dim in coupled.dimensions.values())]:
        for getter in NOISE_VECTOR_GETTERS.values():
            assert_rows_agree(getattr(coupled, getter)(method, ω), getattr(coupled, getter)(LAM, ω))
        for label, reference in zip(coupled.labels, coupled.hybridised_positions(LAM, ω)):
            assert_rows_agree(coupled.hybridised_position_noise_vector(label, method, ω), reference)


@pytest.mark.parametrize('ω', [271.3*kHz, -288.8*kHz])
def test_functions_of_the_analytic_derivation(ω):
    """
    The transduction functions of the thermal noise, 𝔽Q·G + 𝔽Q†·G* and its conjugate partner, against the
    brackets of the kernel, and the uncoupled position of one dimension against the vector of all
    """
    mtrap = coupled_system('unequal tweezer phases')
    G, kernel = mtrap.G_array, mtrap.analytic_kernel(ω)
    np.testing.assert_allclose(
        mtrap.FQ(ω) * G + mtrap.FQ_dag(ω) * np.conjugate(G), kernel['thermal_a'], rtol=1e-12, atol=0,
    )
    np.testing.assert_allclose(
        mtrap.FFQ(ω) * G + mtrap.FFQ_dag(ω) * np.conjugate(G), kernel['thermal_a_dag'], rtol=1e-12, atol=0,
    )
    for dim, q in zip(mtrap.dimensions.values(), mtrap.x1D_noise_vector(ω)):
        np.testing.assert_allclose(dim.q1D(ω), q, rtol=1e-13, atol=0)


# ----------------------------------------------------------------------------------------------
# THE BROWNIAN BATH
# ----------------------------------------------------------------------------------------------
def brownian_motion(n=5.0, Γ=20*kHz, g=-5*kHz, ω_range=OMEGA_RANGE):
    """One strongly damped motion (Ω/2π = 50 kHz) in the cavity, with a Brownian bath of occupation n"""
    return MultiTrap(
        num_traps=1, Cartesian_axes_per_trap=1, brownian_bath=True, ω_range=ω_range, cavity_kwargs=dict(Δ=-60*kHz, κ=80*kHz),
        toy_params={'Ω_model': 'custom', 'toy_Ωjn_dict': {'x1': 50*kHz}, 'use_Γ_formula': False, 'Γjn_dict': {'x1': Γ},
                    'gjn_dict': {'x1': g}, 'φn_dict': {1: 0.0}, 'toy_n_bath': n},
    )


def brownian_position_spectrum(mtrap, ω):
    """
    S_qq of dq/dt = Ω·p, dp/dt = -Ω·q - Γ·p + 2(G·a† + G*·a) + √(2Γ)·p_in with ⟨p_in²⟩ = 2n + 1 and
    a = χ(ω)·(iG·q + √κ·a_in), χ(ω) = 1/(κ/2 - i(ω + Δ)), solved by hand
    """
    dim, (Δ, κ) = mtrap.dimensions['x1'], (mtrap.cavity.Δ, mtrap.cavity.κ)
    χ, χ_conj = 1 / (κ/2 - 1j*(ω + Δ)), 1 / (κ/2 - 1j*(ω - Δ))
    denominator = dim.Ω**2 - ω**2 - 1j*ω*dim.Γ - 2j*dim.Ω*abs(dim.G)**2*(χ - χ_conj)
    light, bath = 4*κ*abs(dim.G * χ)**2, 2*dim.Γ*(2*dim.noise_phonons_exact + 1)
    return dim.Ω**2 * (light + bath) / abs(denominator)**2


@pytest.mark.parametrize('ω', [10*kHz, -47*kHz])
def test_linear_amplifier_methods_with_a_brownian_bath(ω):
    mtrap = brownian_motion()
    weights = np.asarray(mtrap.quantum_factor_per_noise_operator)
    expected = brownian_position_spectrum(mtrap, ω)
    for method in (LAM, HYBRID_LAM):
        for noise_vector in (
            mtrap.hybridised_positions(method, ω)[0],
            mtrap.hybridised_position_noise_vector('x1', method, ω),
            mtrap.hybridised_positions_batch(method, [ω])[0, 0],
        ):
            assert np.abs(noise_vector)**2 @ weights == pytest.approx(expected, rel=1e-12, abs=0)


@pytest.mark.parametrize('method', [NUMERICAL_H, POWER_SERIES_H, ANALYTIC_INSIDE, ANALYTIC_OUTPUT])
def test_methods_of_the_rotating_wave_bath_refuse_a_brownian_one(method):
    """Their noise vectors would be those of the rotating-wave bath: S_qq(10 kHz) = 1.6e-5 for 3.0e-5"""
    mtrap, ω = brownian_motion(), 10*kHz
    calls = [
        (name, (method, ω)) for name in (
            'light_noise_vectors', 'light_noise_vectors_from_positions', 'output_light_noise_vectors', 'hybridised_positions',
            'homodyne_noise_vector', 'heterodyne_noise_vector', 'homodyne_and_heterodyne_noise_vectors',
        )
    ] + [
        (name, (method, [ω])) for name in ('light_noise_vectors_batch', 'output_light_noise_vectors_batch', 'hybridised_positions_batch')
    ] + [('hybridised_position_noise_vector', ('x1', method, ω))]
    # the functions that belong to these methods
    calls += [('x1D_noise_vector', (ω,)), ('x1D_noise_vector_batch', ([ω],))] if method.is_hybridisation else [
        (f'analytic_{light}_light_noise_vectors{batch}', (([ω] if batch else ω),))
        for light in ('inside_cavity', 'output') for batch in ('', '_batch')
    ] + [('analytic_cavity_output_light_noise_vectors', (ω,)), ('analytic_hybridised_positions', (method, ω)),
         ('analytic_hybridised_positions_batch', ([ω],))]
    for name, arguments in calls:
        with pytest.raises(NotImplementedError, match='rotating-wave bath'):
            getattr(mtrap, name)(*arguments)


def test_cold_brownian_bath_warns(levisim_warnings):
    """White momentum noise has no commutator, so the light of a cold motion can fall below the vacuum level"""
    ω = np.arange(-100, 100, 0.5) * kHz
    brownian_motion(n=10.5, ω_range=ω).heterodyne_spectrum(LAM)
    assert len(levisim_warnings) == 0
    cold = brownian_motion(n=0.01, Γ=4*kHz, g=-20*kHz, ω_range=ω)
    [at_construction] = levisim_warnings
    assert 'brownian_bath=True' in at_construction and 'n = 0.01 (x1)' in at_construction
    for spectrum in (cold.heterodyne_spectrum(LAM), cold.homodyne_and_heterodyne_spectra(LAM)[1]):
        assert spectrum.min() < 0.95
    assert [f'{spectrum.min():.4g}, below the vacuum level 1' in message for message in levisim_warnings[1:]] == [True, True]
