"""
Equivalence of the spectrum calculation methods

Converted from notebooks/multiphysics/tests/test_all_systems.ipynb and
test_systems_from_papers.ipynb. Those notebooks compared methods by rendering each spectrum to
a PNG and counting differing pixels (verify_equivalence_of_spectrum_calculation_methods, which
needs OpenCV and writes image files). These tests compare the spectrum arrays directly via
mtrap.homodyne_spectrum / heterodyne_spectrum / all_position_power_spectra, using the project's
own relative-difference comparator so the thresholds stay the project's convention.

The analytic methods used to disagree with the others off the node (the notebook section
comparing them is headed "BROKEN!"): their closed form left out the direct mechanical coupling
between the dimensions of one bead (gxy, gxz, gyz), and evaluated P and the thermal brackets
in a form that cancelled catastrophically on exact resonances. Both are fixed (Nov 2026), so
the analytic methods are now held to the same 'very hard' threshold as the rest (a relative
difference of at most 1e-12 at every frequency), on every off-node system below. Further checks are
in tests/test_analytic_phase.py and tests/test_analytic_intra_bead.py.
"""
import itertools

import numpy as np
import pytest

from levisim.core.constants import ħ
from levisim.core.units import Hz, kHz, mbar, nm
from levisim.multiphysics.enums.quantum_linear_theory_method import QuantumLinearTheoryMethod
from levisim.multiphysics.enums.spectrum import SpectrumType
from levisim.multiphysics.multitrap import MultiTrap
from levisim.physics.bead import Bead
from _array_compare import (
    assert_arrays_agree_within_threshold as assert_arrays_agree,
)
from _coupled_systems import COUPLED_SYSTEMS, coupled_system
from levisim.multiphysics.utils.shelf import (
    DEFAULT_cavity_kwargs,
    DEFAULT_gas_kwargs,
    DEFAULT_ω_range,
    OFF_NODE_toy_params_equal_spacing_simple,
    OFF_NODE_toy_params_pairs,
)

LAM = QuantumLinearTheoryMethod.LINEAR_AMPLIFIER_MODEL
HYBRID_LAM = QuantumLinearTheoryMethod.HYBRID_LINEAR_AMPLIFIER_MODEL
TNT_LAM = QuantumLinearTheoryMethod.TNT_LINEAR_AMPLIFIER_MODEL
NUMERICAL_H = QuantumLinearTheoryMethod.NUMERICAL_HYBRIDISATION
POWER_SERIES_H = QuantumLinearTheoryMethod.POWER_SERIES_HYBRIDISATION
ANALYTIC_INSIDE = QuantumLinearTheoryMethod.ANALYTIC_INSIDE_CAVITY
ANALYTIC_OUTPUT = QuantumLinearTheoryMethod.ANALYTIC_CAVITY_OUTPUT
NOISE_VECTOR_METHODS = [LAM, HYBRID_LAM, NUMERICAL_H, POWER_SERIES_H, ANALYTIC_INSIDE, ANALYTIC_OUTPUT]

# a coarse sweep across the mechanical resonances - enough to catch a method disagreeing,
# small enough to keep the suite fast (the notebooks swept 1500+ points and rendered PNGs,
# which is why they took minutes; comparing the arrays directly takes under 2 seconds)
OMEGA_RANGE = np.arange(250, 320, 0.5) * kHz

SYSTEMS = ['1×2', '2×2']


def build(make_mtrap, system, **kwargs):
    """A MultiTrap on the off-node toy parameters the all-systems notebook used"""
    num_traps, axes = (int(_) for _ in system.split('×'))
    toy_params = (
        OFF_NODE_toy_params_equal_spacing_simple if axes == 1
        else OFF_NODE_toy_params_pairs
    )
    kwargs.setdefault('toy_params', toy_params)
    kwargs.setdefault('load_in_power_series', num_traps * axes <= 6)
    return make_mtrap(system, ω_range=OMEGA_RANGE, **kwargs)


def position_psd_arrays(mtrap, methods):
    """{label: array} of zero-point-scaled position power spectra, one entry per method"""
    arrays = {}
    for method in methods:
        values, _ = mtrap.all_position_power_spectra(method, zpf_scaled=True)
        arrays[f'position PSD via {method!r}'] = np.asarray(values)
    return arrays


def optical_spectrum_arrays(mtrap, methods, spectrum_type):
    """{label: array} of homodyne or heterodyne spectra, one entry per method"""
    getter = {
        SpectrumType.HOMODYNE: mtrap.homodyne_spectrum,
        SpectrumType.HETERODYNE: mtrap.heterodyne_spectrum,
    }[spectrum_type]
    return {f'{spectrum_type!r} via {method!r}': np.asarray(getter(method)) for method in methods}


@pytest.mark.parametrize('system', SYSTEMS)
def test_position_psds_agree_across_non_analytic_methods(make_mtrap, system):
    """
    LAM, Hybrid LAM, TNT LAM, Numerical H and Power Series H must give the same position PSDs
    """
    mtrap = build(make_mtrap, system)
    methods = [LAM, HYBRID_LAM, TNT_LAM, NUMERICAL_H]
    if mtrap.num_dimensions <= 6:
        methods.append(POWER_SERIES_H)
    assert_arrays_agree(position_psd_arrays(mtrap, methods))


@pytest.mark.parametrize('spectrum_type', [SpectrumType.HOMODYNE, SpectrumType.HETERODYNE])
@pytest.mark.parametrize('system', SYSTEMS)
def test_optical_spectra_agree_across_non_analytic_methods(make_mtrap, system, spectrum_type):
    """
    Homodyne and heterodyne spectra must agree across the non-analytic methods

    TNT LAM is excluded: it does not account for input-output theory, so it cannot produce
    optical spectra (comparison.py skips it for optical spectrum types for the same reason).
    """
    mtrap = build(make_mtrap, system)
    methods = [LAM, HYBRID_LAM, NUMERICAL_H]
    if mtrap.num_dimensions <= 6:
        methods.append(POWER_SERIES_H)
    assert_arrays_agree(optical_spectrum_arrays(mtrap, methods, spectrum_type))


# 1 axis per trap uses OFF_NODE_toy_params_equal_spacing_simple, otherwise OFF_NODE_toy_params_pairs
# (both with z coupling, intra-bead couplings and 0/45 degree tweezer phases)
ANALYTIC_SYSTEMS = ['1×1', '2×1', '1×2', '2×2', '1×3', '3×2']


@pytest.mark.parametrize('spectrum_type', [SpectrumType.HOMODYNE, SpectrumType.HETERODYNE])
@pytest.mark.parametrize('system', ANALYTIC_SYSTEMS)
def test_analytic_optical_spectra_agree_with_the_rest(make_mtrap, system, spectrum_type):
    """Analytic inside/output, LAM and Numerical H agree on the optical spectra off the node"""
    mtrap = build(make_mtrap, system, load_in_power_series=False)
    methods = [ANALYTIC_INSIDE, ANALYTIC_OUTPUT, LAM, NUMERICAL_H]
    assert_arrays_agree(optical_spectrum_arrays(mtrap, methods, spectrum_type))


@pytest.mark.parametrize('system', ANALYTIC_SYSTEMS)
def test_analytic_position_psds_agree_with_the_rest(make_mtrap, system):
    """Analytic inside/output, LAM and Numerical H agree on every position PSD off the node"""
    mtrap = build(make_mtrap, system, load_in_power_series=False)
    methods = [ANALYTIC_INSIDE, ANALYTIC_OUTPUT, LAM, NUMERICAL_H]
    assert_arrays_agree(position_psd_arrays(mtrap, methods))


def test_tnt_cache_not_mutated_by_zpf_scaled_false(make_mtrap):
    """Calling all_position_power_spectra(TNT_LAM, zpf_scaled=False) must not mutate the cached array"""
    mtrap = build(make_mtrap, '1×2', load_in_power_series=False)
    psd_zpf_1, _ = mtrap.all_position_power_spectra(TNT_LAM, zpf_scaled=True)
    psd_zpf_1_copy = psd_zpf_1.copy()
    psd_m2, _ = mtrap.all_position_power_spectra(TNT_LAM, zpf_scaled=False)
    psd_zpf_2, _ = mtrap.all_position_power_spectra(TNT_LAM, zpf_scaled=True)

    np.testing.assert_array_equal(psd_zpf_2, psd_zpf_1_copy)
    for dd, dim in enumerate(mtrap.dimensions.values()):
        np.testing.assert_allclose(psd_m2[:, dd], psd_zpf_1_copy[:, dd] * dim.zpf**2, rtol=1e-14, atol=0)


def test_1d_hybridisation_matches_lam_to_machine_precision(make_mtrap):
    """1×1 NUMERICAL_HYBRIDISATION and POWER_SERIES_HYBRIDISATION match LAM (no 1D squeeze collapse)"""
    mtrap = build(make_mtrap, '1×1', load_in_power_series=False, generate_power_series=True)
    ω = 300 * kHz
    pos_lam = mtrap.hybridised_positions(LAM, ω)
    pos_num = mtrap.hybridised_positions(NUMERICAL_H, ω)
    pos_ps = mtrap.hybridised_positions(POWER_SERIES_H, ω)
    assert pos_num.shape == (1, mtrap.num_operators)
    assert pos_ps.shape == (1, mtrap.num_operators)
    np.testing.assert_allclose(pos_num, pos_lam, rtol=1e-13, atol=0)
    np.testing.assert_allclose(pos_ps, pos_lam, rtol=1e-13, atol=0)

    for method in (NUMERICAL_H, POWER_SERIES_H):
        np.testing.assert_allclose(
            mtrap.position_power_spectrum('x1', method),
            mtrap.position_power_spectrum('x1', LAM),
            rtol=1e-12, atol=0,
        )
        np.testing.assert_allclose(
            mtrap.homodyne_spectrum(method),
            mtrap.homodyne_spectrum(LAM),
            rtol=1e-12, atol=0,
        )
        np.testing.assert_allclose(
            mtrap.heterodyne_spectrum(method),
            mtrap.heterodyne_spectrum(LAM),
            rtol=1e-12, atol=0,
        )


def test_uncoupled_gbar_zero_analytic_matches_lam(make_mtrap):
    """When gbar == 0 (all g_j = 0), ANALYTIC_INSIDE and ANALYTIC_OUTPUT match LAM without NaNs"""
    uncoupled = {
        **OFF_NODE_toy_params_pairs,
        'toy_gx': 0.0,
        'toy_gy': 0.0,
        'toy_gz': 0.0,
    }
    mtrap = make_mtrap('2×2', ω_range=OMEGA_RANGE, toy_params=uncoupled, load_in_power_series=False)
    assert mtrap.gbar == 0.0
    for method in (ANALYTIC_INSIDE, ANALYTIC_OUTPUT):
        hom = mtrap.homodyne_spectrum(method)
        het = mtrap.heterodyne_spectrum(method)
        psd, _ = mtrap.all_position_power_spectra(method)
        assert np.all(np.isfinite(hom))
        assert np.all(np.isfinite(het))
        assert np.all(np.isfinite(psd))
        np.testing.assert_allclose(hom, mtrap.homodyne_spectrum(LAM), rtol=1e-12, atol=0)
        np.testing.assert_allclose(het, mtrap.heterodyne_spectrum(LAM), rtol=1e-12, atol=0)
        psd_lam, _ = mtrap.all_position_power_spectra(LAM)
        np.testing.assert_allclose(psd, psd_lam, rtol=1e-12, atol=0)


# --------------------------------------------------------------------------------------------------
# every pair of positions, with every kind of coupling and damping
# --------------------------------------------------------------------------------------------------
@pytest.fixture(scope='module', params=COUPLED_SYSTEMS)
def coupled(request):
    return coupled_system(request.param)


@pytest.mark.parametrize('method', NOISE_VECTOR_METHODS, ids=lambda method: method.name)
def test_every_position_cross_spectrum_of_every_method(coupled, method):
    """S_AB of all pairs, relative to √(S_AA·S_BB), against the T·N·T† of the TNT LAM"""
    expected = coupled.position_cross_spectra_array
    psd = np.einsum('wjj->wj', expected).real
    for (jj, A), (kk, B) in itertools.product(enumerate(coupled.labels), repeat=2):
        difference = np.abs(coupled.position_cross_spectrum(A, B, method) - expected[:, jj, kk])
        assert np.all(difference < 1e-12 * np.sqrt(psd[:, jj] * psd[:, kk])), (A, B)
    for jj, A in enumerate(coupled.labels):
        np.testing.assert_allclose(coupled.position_power_spectrum(A, method), psd[:, jj], rtol=1e-12, atol=0)


def test_cross_spectrum_of_two_noise_vectors_is_that_of_the_whole_grid(coupled):
    """The function for one frequency: S_AB = Σ η·A·B*, not its conjugate S_BA"""
    A, B = coupled.labels[0], coupled.labels[-1]
    expected = coupled.position_cross_spectrum(A, B, LAM)
    assert np.all(np.abs(expected.imag) > 1e-9 * np.abs(expected))
    for index in (0, 9, 20):
        q = coupled.hybridised_positions(LAM, coupled.ω_range[index])
        assert coupled.noise_vectors_to_cross_spectrum(q[0], q[-1]) == pytest.approx(expected[index], rel=1e-12, abs=0)


@pytest.mark.parametrize('method', [LAM, NUMERICAL_H, ANALYTIC_INSIDE], ids=lambda method: method.name)
def test_position_spectra_in_square_metres(method):
    """zpf_scaled=False multiplies S_AB by √(ħ/2mΩ) of A and of B, for two beads of different mass"""
    beads = [Bead(r=50*nm), Bead(r=80*nm)]
    mtrap = MultiTrap(
        num_traps=2, Cartesian_axes_per_trap=1, beads=beads, φn_dict={2: 0.4}, gas_kwargs=dict(P=0.1*mbar),
        ω_range=np.array([140, 160]) * kHz, dropped_axis_warning=False,
    )
    zpf = {label: np.sqrt(ħ / (2 * bead.m * mtrap.dimensions[label].Ω)) for label, bead in zip(('x1', 'x2'), beads)}
    for A, B in itertools.product(zpf, repeat=2):
        np.testing.assert_allclose(
            mtrap.position_cross_spectrum(A, B, method, zpf_scaled=False),
            zpf[A] * zpf[B] * mtrap.position_cross_spectrum(A, B, method), rtol=1e-12, atol=0,
        )
    for A in zpf:
        np.testing.assert_allclose(
            mtrap.position_power_spectrum(A, method, zpf_scaled=False),
            zpf[A]**2 * mtrap.position_power_spectrum(A, method), rtol=1e-12, atol=0,
        )


def test_chunks_of_the_frequency_grid_change_nothing(monkeypatch):
    """The LAM solves a large system for some of the frequencies at a time: here 7 of 28"""
    whole, chunked = (coupled_system('unequal tweezer phases') for _ in range(2))
    functions = [
        'T_matrix_batch', 'c_noise_vector_batch', 'linear_amplifier_light_noise_vectors_batch',
        'linear_amplifier_hybridised_positions_batch',
    ]
    expected = {name: np.asarray(getattr(whole, name)(whole.ω_range)) for name in functions}
    expected_spectra = whole.quantum_operator_spectral_density_array
    monkeypatch.setattr(MultiTrap, '_lam_chunk_size', lambda self, *args, **kwargs: 7)
    for name in functions:
        result = np.asarray(getattr(chunked, name)(chunked.ω_range))
        np.testing.assert_allclose(result, expected[name], rtol=1e-13, atol=0, err_msg=name)
    np.testing.assert_allclose(chunked.quantum_operator_spectral_density_array, expected_spectra, rtol=1e-12, atol=0)


# --------------------------------------------------------------------------------------------------
# the limit of the power series
# --------------------------------------------------------------------------------------------------
def equal_motions(num_traps, g):
    """x motions with the same Ω/2π = 300 kHz and coupling g, near their common resonance"""
    return MultiTrap(
        num_traps=num_traps, Cartesian_axes_per_trap=1, ω_range=300*kHz + np.array([0, 1, 10, 1000]) * Hz,
        toy_params=dict(Ω_model='degenerate', Ω0=300*kHz, toy_gx=g), cavity_kwargs=DEFAULT_cavity_kwargs,
        gas_kwargs=DEFAULT_gas_kwargs, load_in_power_series=True,
    )


def test_power_series_warns_where_motions_share_a_resonance(levisim_warnings):
    """
    Four equal motions couple to the light like one with twice the coupling. At their resonance the
    terms of the power series cancel, which it reports; every other method still gives the spectrum
    """
    mtrap = equal_motions(4, g=-20*kHz)
    exact = equal_motions(1, g=-40*kHz).homodyne_spectrum(LAM)
    for method in (LAM, HYBRID_LAM, NUMERICAL_H, ANALYTIC_INSIDE, ANALYTIC_OUTPUT):
        np.testing.assert_allclose(mtrap.homodyne_spectrum(method), exact, rtol=1e-7, atol=0)
    assert not levisim_warnings
    error = np.abs(mtrap.homodyne_spectrum(POWER_SERIES_H) / exact - 1)
    assert error[0] > 0.1 and error[3] < 1e-9
    [message] = levisim_warnings
    assert 'inaccurate (relative error above 1e-9) at 3 of 4 frequencies, around ω/2π = 300.004 kHz' in message
    # one per spectrum, also for the two positions of a cross spectrum, and for a single frequency
    mtrap.position_cross_spectrum('x1', 'x2', POWER_SERIES_H)
    mtrap.hybridisation_matrix(POWER_SERIES_H, 300*kHz)
    assert ['of 4 frequencies' in message for message in levisim_warnings[1:]] == [True, False]


def test_power_series_does_not_warn_at_the_resonances_of_a_preset(levisim_warnings):
    mtrap = MultiTrap(
        num_traps=3, Cartesian_axes_per_trap=2, toy_params=OFF_NODE_toy_params_pairs, load_in_power_series=True,
        ω_range=DEFAULT_ω_range, cavity_kwargs=DEFAULT_cavity_kwargs, gas_kwargs=DEFAULT_gas_kwargs,
    )
    np.testing.assert_allclose(mtrap.homodyne_spectrum(POWER_SERIES_H), mtrap.homodyne_spectrum(LAM), rtol=1e-11, atol=0)
    [message] = levisim_warnings
    assert 'have a positive real part' in message


# --------------------------------------------------------------------------------------------------
# TNT LAM error checks and > 26 dimension subscripts / equivalence
# --------------------------------------------------------------------------------------------------
@pytest.fixture(scope='module')
def tnt_mtrap():
    from levisim.core.units import degrees
    from levisim.multiphysics.multitrap import MultiTrap
    return MultiTrap(num_traps=2, Cartesian_axes_per_trap=2, φn_dict={2: 30*degrees}, ω_range=np.arange(125, 135, 1.0) * kHz)


@pytest.mark.parametrize('call', [
    lambda m: m.homodyne_spectrum(QuantumLinearTheoryMethod.TNT_LINEAR_AMPLIFIER_MODEL),
    lambda m: m.heterodyne_spectrum(QuantumLinearTheoryMethod.TNT_LINEAR_AMPLIFIER_MODEL),
    lambda m: m.homodyne_and_heterodyne_spectra(QuantumLinearTheoryMethod.TNT_LINEAR_AMPLIFIER_MODEL),
    lambda m: m.position_power_spectrum('x1', QuantumLinearTheoryMethod.TNT_LINEAR_AMPLIFIER_MODEL),
    lambda m: m.position_cross_spectrum('x1', 'y1', QuantumLinearTheoryMethod.TNT_LINEAR_AMPLIFIER_MODEL),
], ids=['homodyne', 'heterodyne', 'homodyne_and_heterodyne', 'position_power', 'position_cross'])
def test_tnt_spectrum_methods_raise_up_front(tnt_mtrap, call):
    with pytest.raises(ValueError, match='only gives position power spectra'):
        call(tnt_mtrap)


@pytest.mark.parametrize('call', [
    lambda m: m.hybridised_positions(QuantumLinearTheoryMethod.TNT_LINEAR_AMPLIFIER_MODEL, 130 * kHz),
    lambda m: m.hybridised_position_noise_vector('x1', QuantumLinearTheoryMethod.TNT_LINEAR_AMPLIFIER_MODEL, 130 * kHz),
    lambda m: m.light_noise_vectors(QuantumLinearTheoryMethod.TNT_LINEAR_AMPLIFIER_MODEL, 130 * kHz),
    lambda m: m.homodyne_noise_vector(QuantumLinearTheoryMethod.TNT_LINEAR_AMPLIFIER_MODEL, 130 * kHz),
    lambda m: m.heterodyne_noise_vector(QuantumLinearTheoryMethod.TNT_LINEAR_AMPLIFIER_MODEL, 130 * kHz),
], ids=['hybridised_positions', 'position_noise_vector', 'light', 'homodyne', 'heterodyne'])
def test_tnt_noise_vector_functions_raise_a_clear_error(tnt_mtrap, call):
    with pytest.raises(ValueError, match='has no per-frequency noise vectors'):
        call(tnt_mtrap)


def test_tnt_all_position_power_spectra_matches_lam(tnt_mtrap):
    tnt = tnt_mtrap.all_position_power_spectra(QuantumLinearTheoryMethod.TNT_LINEAR_AMPLIFIER_MODEL)[0]
    lam = tnt_mtrap.all_position_power_spectra(LAM)[0]
    np.testing.assert_allclose(tnt, lam, rtol=1e-12, atol=0)


def test_subscripts_start_with_the_single_letters_and_stay_unique():
    import string
    from levisim.multiphysics.hybridisation import alphabetic_subscript, generate_subscripts_and_labels
    assert [alphabetic_subscript(index) for index in range(26)] == list(string.ascii_lowercase)
    assert [alphabetic_subscript(index) for index in (26, 27, 51, 52, 701, 702)] == ['aa', 'ab', 'az', 'ba', 'zz', 'aaa']
    subscripts, labels = generate_subscripts_and_labels(2, 2)
    assert subscripts == ['a', 'b', 'c', 'd'] and labels == ['x1', 'y1', 'x2', 'y2']
    subscripts, _ = generate_subscripts_and_labels(1000, 3)
    assert len(set(subscripts)) == 3000


@pytest.mark.parametrize('num_traps, axes', [
    pytest.param(15, 2, id='15x2'),
    pytest.param(30, 1, id='30x1'),
    pytest.param(10, 3, id='10x3'),
])
def test_thirty_dimension_system_builds_and_methods_agree(num_traps, axes):
    from levisim.core.units import degrees
    from levisim.multiphysics.multitrap import MultiTrap
    labels = [f'{axis}{n}' for n in range(1, num_traps + 1) for axis in 'xyz'[:axes]]
    toy_params = dict(
        Ω_model='custom',
        toy_Ωjn_dict={label: (120 + 3*int(label[1:]) + 20*'xyz'.index(label[0])) * kHz for label in labels},
        gjn_dict={label: -5*kHz for label in labels},
        φn_dict={n: (n % 2) * 30*degrees for n in range(1, num_traps + 1)},
    )
    mtrap = MultiTrap(
        num_traps=num_traps, Cartesian_axes_per_trap=axes, toy_params=toy_params,
        cavity_kwargs=dict(Δ=-300*kHz, κ=200*kHz), ω_range=np.arange(100, 200, 0.5) * kHz,
    )
    assert mtrap.num_dimensions == 30
    assert mtrap.dimensions[labels[-1]].sub == 'ad'
    assert np.linalg.eigvals(mtrap.drift_matrix).real.max() < 0
    lam = mtrap.all_position_power_spectra(LAM)[0]
    numerical = mtrap.all_position_power_spectra(NUMERICAL_H)[0]
    np.testing.assert_allclose(numerical, lam, rtol=1e-12, atol=0)
    np.testing.assert_allclose(
        mtrap.heterodyne_spectrum(NUMERICAL_H),
        mtrap.heterodyne_spectrum(LAM),
        rtol=1e-12, atol=0,
    )
