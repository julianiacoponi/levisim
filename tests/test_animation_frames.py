"""
The animation helpers vary the parameter they are given: consecutive frames differ

update_parameter_in_multitrap_kwargs used to set toy_params['φ2'] for PHASE_OF_2ND_TWEEZER, which
MultiTrap ignores (it reads φn_dict), so every frame of a tweezer-phase animation showed the same
system; HOMODYNE_ANGLE was not handled at all, and the frame calculation called MultiTrap methods
that no longer exist (calculate_heterodyne_spectrum, ...).
"""
import copy

import numpy as np
import pytest

from levisim.core.constants import kB, ħ
from levisim.core.units import degrees, kHz, mbar
from levisim.multiphysics.enums import QuantumLinearTheoryMethod, SpectrumType
from levisim.multiphysics.enums.parameter import Parameter, ParameterType
from levisim.multiphysics.multitrap import MultiTrap
from levisim.multiphysics.utils.animations import (
    calculate_phonons_and_temperatures_from_PSD,
    calculate_spectra_for_all_frames,
    update_parameter_in_multitrap_kwargs,
)

ω_RANGE = np.arange(80, 160, 0.5) * kHz


def parameter(_type, units, axis_range):
    return Parameter(_type=_type, symbol='', units=units, unit_symbol='', unit_string='',
                     default_value=axis_range[0] * units, axis_range=np.asarray(axis_range, dtype=float))


PHASE_FRAMES = parameter(ParameterType.PHASE_OF_2ND_TWEEZER, degrees, [0, 30, 60])
COUPLING_Y = parameter(ParameterType.LIGHT_MECH_COUPLING, kHz, [-10, -20])


def toy_kwargs():
    toy_params = dict(Ω_model='custom', toy_Ωjn_dict={'x1': 110*kHz, 'x2': 120*kHz, 'x3': 130*kHz}, φ_odd_n=10*degrees)
    return dict(num_traps=3, Cartesian_axes_per_trap=1, toy_params=toy_params,
                cavity_kwargs=dict(Δ=-300*kHz, κ=200*kHz), gas_kwargs={}, ω_range=ω_RANGE)


def test_phase_of_2nd_tweezer_reaches_the_toy_multitrap():
    kwargs = update_parameter_in_multitrap_kwargs(toy_kwargs(), PHASE_FRAMES, 40*degrees)
    mtrap = MultiTrap(**kwargs)
    # trap 2 takes the new phase, the odd traps keep φ_odd_n
    assert mtrap.φn_dict == {1: 10*degrees, 2: 40*degrees, 3: 10*degrees}


def test_phase_of_2nd_tweezer_reaches_a_physical_multitrap():
    kwargs = dict(num_traps=2, Cartesian_axes_per_trap=1, cavity_kwargs={}, gas_kwargs={}, ω_range=ω_RANGE)
    kwargs = update_parameter_in_multitrap_kwargs(kwargs, PHASE_FRAMES, 40*degrees)
    assert MultiTrap(**kwargs).φn_dict[2] == 40*degrees


@pytest.mark.parametrize('spectrum_type', [SpectrumType.HETERODYNE, SpectrumType.POSITION_PSD])
def test_consecutive_tweezer_phase_frames_differ(spectrum_type):
    all_spectra, limits, info = calculate_spectra_for_all_frames(
        toy_kwargs(), spectrum_type, COUPLING_Y, PHASE_FRAMES,
        method=QuantumLinearTheoryMethod.LINEAR_AMPLIFIER_MODEL, PSD_label='x2',
    )
    assert len(all_spectra) == 3 and all_spectra[0].shape == (2, len(ω_RANGE))
    for before, after in zip(all_spectra, all_spectra[1:]):
        assert np.all(np.isfinite(after))
        assert np.max(np.abs(after / before - 1)) > 1e-3
    if spectrum_type == SpectrumType.POSITION_PSD:
        assert all(np.isfinite(info_frame['Phonons']).all() for info_frame in info)


def test_homodyne_angle_frames_differ():
    angle_frames = parameter(ParameterType.HOMODYNE_ANGLE, degrees, [0, 45])
    all_spectra, _, _ = calculate_spectra_for_all_frames(
        toy_kwargs(), SpectrumType.HOMODYNE, COUPLING_Y, angle_frames,
        method=QuantumLinearTheoryMethod.LINEAR_AMPLIFIER_MODEL,
    )
    assert np.max(np.abs(all_spectra[1] / all_spectra[0] - 1)) > 1e-3


@pytest.mark.parametrize('kind, value, read', [
    (ParameterType.CAVITY_DETUNING, -612 * kHz, lambda m: m.cavity.Δ),
    (ParameterType.OPTICAL_DAMPING, 251 * kHz, lambda m: m.cavity.κ),
    (ParameterType.HOMODYNE_ANGLE, 0.61, lambda m: m.cavity.θhom),
    (ParameterType.AIR_PRESSURE, 0.37 * mbar, lambda m: m.gas.P),
    (ParameterType.AIR_TEMPERATURE, 77.0, lambda m: m.gas.T),
    (ParameterType.LIGHT_MECH_COUPLING, -33 * kHz, lambda m: m.dimensions['x2'].g),
    (ParameterType.LIGHT_MECH_COUPLING, -33 * kHz, lambda m: m.dimensions['y1'].g),
], ids=['Δ', 'κ', 'θhom', 'P', 'T', 'g of x2', 'g of y1'])
def test_an_animated_parameter_reaches_the_quantity_it_names(kind, value, read):
    kwargs = toy_kwargs() | dict(Cartesian_axes_per_trap=2, toy_params=dict(
        Ω_model='equal spacing', Ω_mid=300*kHz, Ω_span=20*kHz, toy_gx=-40*kHz, toy_gy=-40*kHz))
    changed = MultiTrap(**update_parameter_in_multitrap_kwargs(kwargs, parameter(kind, 1.0, [value]), value))
    assert read(changed) == pytest.approx(value, rel=1e-12, abs=0)
    assert read(MultiTrap(**kwargs)) != pytest.approx(value, rel=0.1, abs=0)


@pytest.mark.parametrize('axes', [2, ('x', 'z')])
def test_evaluation_order_selects_the_power_series_below_the_highest_order(axes):
    order = parameter(ParameterType.EVALUATION_ORDER, 1, [1])
    methods = [update_parameter_in_multitrap_kwargs(dict(num_traps=2, Cartesian_axes_per_trap=axes), order, n)['QLT_method'] for n in (1, 3, 4)]
    assert methods == [QuantumLinearTheoryMethod.POWER_SERIES_HYBRIDISATION] * 2 + [QuantumLinearTheoryMethod.NUMERICAL_HYBRIDISATION]


def test_unknown_parameter_type_raises():
    unknown = copy.copy(PHASE_FRAMES)
    unknown.type = 'not a parameter'
    with pytest.raises(ValueError, match='does not know how to set'):
        update_parameter_in_multitrap_kwargs(toy_kwargs(), unknown, 1.0)


def test_update_and_calculate_do_not_mutate_caller_kwargs():
    """Shared multitrap_kwargs / shelf dicts must never be mutated in place"""
    original = toy_kwargs()
    snapshot = copy.deepcopy(original)
    updated = update_parameter_in_multitrap_kwargs(original, PHASE_FRAMES, 45 * degrees)
    assert original['toy_params'] == snapshot['toy_params']
    assert original['cavity_kwargs'] == snapshot['cavity_kwargs']
    assert updated['toy_params']['φn_dict'][2] == 45 * degrees

    calculate_spectra_for_all_frames(
        original, SpectrumType.HETERODYNE, COUPLING_Y, PHASE_FRAMES,
        method=QuantumLinearTheoryMethod.LINEAR_AMPLIFIER_MODEL,
    )
    assert original['toy_params'] == snapshot['toy_params']
    assert original['cavity_kwargs'] == snapshot['cavity_kwargs']


def test_heatmap_frames_pair_titles_and_spectra_in_forward_order():
    """Frame ii's title must correspond to frame.range[ii], matching all_spectra_by_frame[ii]"""
    import matplotlib.pyplot as plt
    from levisim.multiphysics.utils.animations import generate_heatmap_animation_frames

    kwargs = toy_kwargs()
    all_spectra, limits, info = calculate_spectra_for_all_frames(
        kwargs, SpectrumType.HETERODYNE, COUPLING_Y, PHASE_FRAMES,
        method=QuantumLinearTheoryMethod.LINEAR_AMPLIFIER_MODEL,
    )
    hom_angle = parameter(ParameterType.HOMODYNE_ANGLE, degrees, [0])
    all_params = {
        PHASE_FRAMES.type: PHASE_FRAMES,
        COUPLING_Y.type: COUPLING_Y,
        hom_angle.type: hom_angle,
    }
    fig, frames = generate_heatmap_animation_frames(
        kwargs, all_params, ω_RANGE / kHz, COUPLING_Y, PHASE_FRAMES,
        SpectrumType.HETERODYNE, all_spectra, limits, info,
    )
    try:
        assert len(frames) == len(PHASE_FRAMES.range)
        for ii, (artists, expected_val) in enumerate(zip(frames, PHASE_FRAMES.range)):
            mesh, title = artists
            expected_str = f'{expected_val / PHASE_FRAMES.units:{PHASE_FRAMES.format_specifier}}{PHASE_FRAMES.unit_symbol}'
            assert f'={expected_str}' in title.get_text()
            np.testing.assert_allclose(mesh.get_array().reshape(all_spectra[ii].shape), all_spectra[ii])
    finally:
        plt.close(fig)


def test_psd_phonon_and_temperature_helpers_one_sided_vs_two_sided_and_zpf_scaled():
    """Positive-only ω_range and symmetric two-sided ω_range must give the same T, for both zpf_scaled flags"""
    T_bath = 300.0
    Ω0 = 100 * kHz
    # Uncoupled 1D bead: exact Lorentzian with known variance kB*T/(m*Ω0^2)
    # Use P=100 Pa so Γ ~ 0.73 kHz is well-resolved by the frequency grid around 100 kHz.
    toy = dict(
        Ω_model='custom',
        toy_Ωjn_dict={'x1': Ω0},
        toy_gx=0.0,
    )
    ω_pos = np.linspace(0, 150, 6001) * kHz
    ω_sym = np.concatenate([-ω_pos[:0:-1], ω_pos])
    mtrap_pos = MultiTrap(num_traps=1, Cartesian_axes_per_trap=1, toy_params=toy, gas_kwargs={'T': T_bath, 'P': 100.0}, ω_range=ω_pos)
    mtrap_sym = MultiTrap(num_traps=1, Cartesian_axes_per_trap=1, toy_params=toy, gas_kwargs={'T': T_bath, 'P': 100.0}, ω_range=ω_sym)

    LAM = QuantumLinearTheoryMethod.LINEAR_AMPLIFIER_MODEL
    psd_pos_m2, _ = mtrap_pos.all_position_power_spectra(LAM, zpf_scaled=False)
    psd_sym_m2, _ = mtrap_sym.all_position_power_spectra(LAM, zpf_scaled=False)
    psd_pos_zpf, _ = mtrap_pos.all_position_power_spectra(LAM, zpf_scaled=True)
    psd_sym_zpf, _ = mtrap_sym.all_position_power_spectra(LAM, zpf_scaled=True)

    ph_pos, Tph_pos, Tvar_pos = calculate_phonons_and_temperatures_from_PSD(mtrap_pos, psd_pos_m2[:, 0], 'x1', zpf_scaled=False)
    ph_sym, Tph_sym, Tvar_sym = calculate_phonons_and_temperatures_from_PSD(mtrap_sym, psd_sym_m2[:, 0], 'x1', zpf_scaled=False)
    ph_zpf, Tph_zpf, Tvar_zpf = calculate_phonons_and_temperatures_from_PSD(mtrap_pos, psd_pos_zpf[:, 0], 'x1', zpf_scaled=True)

    assert Tvar_pos == pytest.approx(Tvar_sym, rel=1e-3)
    assert Tvar_pos == pytest.approx(T_bath, rel=0.02)
    assert Tph_pos == pytest.approx(Tph_sym, rel=1e-3)
    assert ph_zpf == pytest.approx(ph_pos, rel=1e-12)
    assert Tvar_zpf == pytest.approx(Tvar_pos, rel=1e-12)


@pytest.mark.parametrize('side', ['positive', 'negative', 'both'])
def test_phonons_near_the_ground_state_from_one_sideband_or_both(side):
    """The areas are n + 1, n and 2n + 1; at the 6e7 phonons of 300 K the three could not be told apart"""
    Ω, T = 100 * kHz, 10e-6
    n = 1 / np.expm1(ħ * Ω / (kB * T))
    assert 1 < n < 2
    ω = np.linspace(0, 150, 6001) * kHz
    ω = {'positive': ω, 'negative': -ω[::-1], 'both': np.concatenate([-ω[:0:-1], ω])}[side]
    mtrap = MultiTrap(num_traps=1, Cartesian_axes_per_trap=1, toy_params=dict(Ω_model='custom', toy_Ωjn_dict={'x1': Ω}, toy_gx=0.0),
                      gas_kwargs=dict(T=T, P=2e-4*mbar), ω_range=ω)
    S_qq = mtrap.position_power_spectrum('x1', QuantumLinearTheoryMethod.LINEAR_AMPLIFIER_MODEL, zpf_scaled=True)
    phonons, T_phonons, T_variance = calculate_phonons_and_temperatures_from_PSD(mtrap, np.real(S_qq), 'x1', zpf_scaled=True)
    # the wings of the line, 0.8 kHz wide, beyond 150 kHz and on the other side of 0 hold up to 0.5 % of the area
    assert phonons == pytest.approx(n, rel=0.01, abs=0)
    assert T_phonons == pytest.approx(n * ħ * Ω / kB, rel=0.01, abs=0)
    assert T_variance == pytest.approx((2 * n + 1) * ħ * Ω / (2 * kB), rel=0.01, abs=0)
