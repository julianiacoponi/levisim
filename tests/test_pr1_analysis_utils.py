"""
Regression tests for PR 1 analysis, TracePair, comparison, animation, and parameter fixes (#154):
- SpectralDensityEstimate two-sided Ω/Γ (PC-M7), area DC-bin Parseval (PC-m4),
  fit=False / missing .trap / dynamic fit_range cap (AP-B6)
- TracePair ordered pair without same-axis overwrite (AP-B7)
- Unsymmetrized quantum PSD +0.5 phonon bias in animations.py and comparison.py (PC-M3)
- comparison.py dim.latex_Ω, log10(0), and headless Agg plt.show() guards (TA-4, AP-B10)
- parameter.py air_temperature geomspace range (AP-B5, PC-m6)
- spectral_density_theory.py & spectral_density_estimate.py Fourier sign & citations (PC-m13)
"""

import warnings
import numpy as np
import pytest

import levisim.analysis.spectral_density_estimate as sde_mod
import levisim.analysis.spectral_density_theory as sdt_mod
from levisim.analysis.spectral_density_estimate import SpectralDensityEstimate
from levisim.core.constants import ħ, kB
from levisim.core.units import Hz, kHz, K, μs
from levisim.data.trace import Trace, TracePair
from levisim.simulation import FreeSpaceSimulation
from levisim.multiphysics import MultiTrap, QuantumLinearTheoryMethod, SpectrumType
from levisim.multiphysics.enums.parameter import air_temperature
from levisim.multiphysics.utils.animations import calculate_phonons_and_temperatures_from_PSD
from levisim.multiphysics.utils.comparison import (
    calculate_temperature_from_position_PSD,
    plot_mean_abs_relative_diffs_matrix,
    plot_pass_fail_matrix,
    verify_equivalence_of_spectrum_calculation_methods,
    visualise_relative_difference_of_two_arrays,
)
from levisim.physics.trap import Trap


class _MinimalSource:
    """Minimal trace source without a Trap attribute."""

    def __init__(self, traces_dict, Δt):
        first = next(iter(traces_dict.values()))
        self.num_samples = len(first)
        self.Δt = Δt
        self.time_length = self.num_samples * Δt
        self.min_Δf = 1.0 / self.time_length
        self.Nyquist_frequency = 1.0 / (2.0 * Δt)
        self.time_array = np.arange(self.num_samples) * Δt
        self.traces = {
            axis: Trace(vals, 0.0, self.time_length, Δt, axis, 'm', self, zero_mean=False)
            for axis, vals in traces_dict.items()
        }


# --------------------------------------------------------------------------------------------------
# SpectralDensityEstimate: two-sided Ω/Γ (PC-M7), Parseval area (PC-m4), fit/trap/Nyquist (AP-B6)
# --------------------------------------------------------------------------------------------------
def test_sde_two_sided_omega_and_gamma_match_one_sided_with_dc_offset():
    """Two-sided Ω skips DC (not -f_Nyq) and Γ measures +Ω FWHM rather than ~2Ω across ±Ω."""
    Δt = 1e-6  # f_Nyq = 500 kHz
    N = 16_384
    f0 = 100e3  # 100 kHz
    γ_hz = 5e3  # 5 kHz FWHM
    freqs = np.fft.rfftfreq(N, d=Δt)
    # Exact deterministic Lorentzian magnitude spectrum + huge DC offset
    lorentz_amp = 1.0 / np.sqrt((f0**2 - freqs**2) ** 2 + (γ_hz * freqs) ** 2)
    lorentz_amp[0] = 0.0
    rng = np.random.default_rng(7)
    phases = np.exp(1j * rng.uniform(0, 2 * np.pi, size=len(freqs)))
    phases[0] = 1.0
    phases[-1] = 1.0
    x = np.fft.irfft(lorentz_amp * phases, n=N)
    x = x / np.std(x) + 1e3  # huge DC offset so DC bin dominates if not skipped

    src = _MinimalSource({'x': x}, Δt)
    one = SpectralDensityEstimate(src, 'xx', num_segments=1, one_sided=True)
    two = SpectralDensityEstimate(src, 'xx', num_segments=1, one_sided=False)

    assert two.Ω == pytest.approx(f0 * Hz, rel=0.01)
    assert two.Ω == pytest.approx(one.Ω, rel=1e-12)

    assert two.Γ is not None
    assert two.Γ == pytest.approx(γ_hz * Hz, rel=0.2)
    assert two.Γ < 0.25 * two.Ω  # must NOT return ~2Ω (~200 kHz)
    assert two.Γ == pytest.approx(one.Γ, rel=1e-12)


@pytest.mark.parametrize('one_sided', [True, False])
def test_sde_area_parseval_exact_with_dc_offset(one_sided):
    """area uses discrete Riemann sum Σ S(f_k) Δf so the DC bin is not halved (25.5, not 13.0)."""
    Δt = 1e-6
    M = 256
    t = np.arange(M) * Δt
    k0 = 16  # exact DFT bin
    f0 = k0 / (M * Δt)
    x = 5.0 + np.cos(2.0 * np.pi * f0 * t)  # exact <x²> = 25 + 0.5 = 25.5
    src = _MinimalSource({'x': x}, Δt)

    est = SpectralDensityEstimate(src, 'xx', num_segments=1, one_sided=one_sided)
    assert est.area == pytest.approx(25.5, rel=1e-12)


def test_sde_guards_fit_false_and_missing_trap(capsys):
    """Accessing .info and .temperature_via_* never crashes with fit=False or missing .trap."""
    rng = np.random.default_rng(1)
    Δt = 1e-6
    N = 4096
    src = _MinimalSource({'x': rng.standard_normal(N), 'y': -rng.standard_normal(N)}, Δt)

    # No trap on source
    psd_no_trap = SpectralDensityEstimate(src, 'xx', num_segments=4)
    assert not hasattr(psd_no_trap, 'Afit')
    assert psd_no_trap.temperature_via_area is None
    assert psd_no_trap.temperature_via_fit is None
    psd_no_trap.info  # must not crash
    out = capsys.readouterr().out
    assert 'SpectralDensityEstimate' in out
    with pytest.raises(ValueError, match='starting guess'):
        psd_no_trap.fit_PSD()

    # CSD with negative real area must not crash .info
    csd = SpectralDensityEstimate(src, 'xy', num_segments=4)
    csd.info  # must not crash
    capsys.readouterr()

    # Simulation with trap, fit=False, and momentum axis ('px', 'px')
    trap = Trap(β=0.0, Γ_fbx=20 * kHz, Γ_fby=20 * kHz, Γ_fbz=5 * kHz)
    sim = FreeSpaceSimulation(trap=trap, num_samples=16_384, Δt=1e-7, seed=3, store_momenta=True)

    unfitted = SpectralDensityEstimate(sim, 'xx', num_segments=8, fit=False)
    assert not hasattr(unfitted, 'Afit')
    assert unfitted.temperature_via_fit is None
    assert unfitted.temperature_via_area is not None and unfitted.temperature_via_area > 0
    unfitted.info  # must not crash
    capsys.readouterr()

    mom = SpectralDensityEstimate(sim, ('px', 'px'), num_segments=8)
    assert not hasattr(mom, 'Afit')
    assert mom.temperature_via_area is None
    assert mom.temperature_via_fit is None
    mom.info  # must not crash
    capsys.readouterr()


@pytest.mark.parametrize('Δt', [1.0 * μs, 2.0 * μs])
def test_sde_dynamic_fit_range_cap_at_and_below_500khz_nyquist(Δt):
    """Default fit_PSD caps fit_range to Nyquist when Δt >= 1 μs (f_Nyq <= 500 kHz)."""
    trap = Trap(β=0.0, Γ_fbx=20 * kHz, Γ_fby=20 * kHz, Γ_fbz=5 * kHz)
    sim = FreeSpaceSimulation(trap=trap, num_samples=16_384, Δt=Δt, seed=5, integrator='BAOAB')
    # Fit 'z' (Ωz ≈ 45 kHz) so the resonance is well below Nyquist (250–500 kHz) and well-resolved
    est = SpectralDensityEstimate(sim, 'zz', num_segments=8, fit=True)

    assert hasattr(est, 'Afit')
    assert est.fit_range[1] <= sim.Nyquist_frequency
    assert est.Ωfit == pytest.approx(trap.Ωz, rel=0.05)


# --------------------------------------------------------------------------------------------------
# TracePair: ordered pair preservation without same-axis overwrite (AP-B7)
# --------------------------------------------------------------------------------------------------
def test_trace_pair_preserves_distinct_same_axis_traces_and_backwards_compat():
    """TracePair(t1, t2) with identical .axis keeps both traces and computes their CSD."""
    rng = np.random.default_rng(11)
    Δt = 1e-6
    N = 4096
    t_end = N * Δt
    v1 = rng.standard_normal(N)
    v2 = 2.0 * v1 + 0.5 * rng.standard_normal(N)

    t1 = Trace(v1, 0.0, t_end, Δt, 'x', 'm', None, zero_mean=False)
    t2 = Trace(v2, 0.0, t_end, Δt, 'x', 'm', None, zero_mean=False)
    ty = Trace(v2, 0.0, t_end, Δt, 'y', 'm', None, zero_mean=False)

    # Same axis, distinct traces: must not overwrite t1!
    pair = TracePair(t1, t2)
    assert pair.trace_1 is t1
    assert pair.trace_2 is t2
    assert pair.pair == (t1, t2)
    assert list(pair) == [t1, t2]
    assert pair[0] is t1 and pair[1] is t2 and len(pair) == 2
    assert len(pair.traces) == 2
    assert pair.traces[pair.axes[0]] is t1
    assert pair.traces[pair.axes[1]] is t2

    csd = SpectralDensityEstimate(pair, pair.axes, num_segments=8, one_sided=False)
    assert csd.type == 'CSD'
    assert csd.A is t1 and csd.B is t2
    # Exact Parseval check on two-sided CSD: real CSD area matches <v1 v2> (NOT <v2²>!)
    assert csd.area == pytest.approx(np.mean(v1 * v2), rel=1e-12)
    assert not np.isclose(csd.area, np.mean(v2**2), rtol=0.1)

    # Backwards-compatible distinct axes
    pair_xy = TracePair(t1, ty)
    assert pair_xy.traces == {'x': t1, 'y': ty}
    assert pair_xy.axes == ('x', 'y')
    csd_xy = SpectralDensityEstimate(pair_xy, 'xy', num_segments=8, one_sided=False)
    assert np.allclose(csd_xy.values, csd.values, rtol=1e-12)

    # Backwards-compatible single-trace PSD
    pair_self = TracePair(t1)
    assert pair_self.trace_1 is t1 and pair_self.trace_2 is t1
    assert pair_self.traces == {'x': t1}

    # Mismatched length / Δt raises ValueError
    t_short = Trace(v1[:100], 0.0, 100 * Δt, Δt, 'x', 'm', None, zero_mean=False)
    with pytest.raises(ValueError, match='same num_samples and Δt'):
        TracePair(t1, t_short)


# --------------------------------------------------------------------------------------------------
# Quantum PSD phonon & temperature helpers: no +0.5 phonon bias on positive-only ω_range (PC-M3)
# --------------------------------------------------------------------------------------------------
def test_quantum_psd_helpers_ground_state_no_half_phonon_bias():
    """Ground-state (n=0, T=1 nK) positive-only ω_range gives n ≈ 0, NOT 0.5, in both helpers."""
    Ω0 = 100 * kHz
    toy = dict(Ω_model='custom', toy_Ωjn_dict={'x1': Ω0}, toy_gx=0.0)
    ω_pos = np.linspace(0, 150, 6001) * kHz
    ω_neg = -ω_pos[::-1]
    ω_sym = np.concatenate([-ω_pos[:0:-1], ω_pos])

    # P=1e-4 Pa at T=1 nK keeps Epstein damping Γ ≈ 400 Hz (underdamped & resolved on [0, 150] kHz)
    mt_pos = MultiTrap(num_traps=1, Cartesian_axes_per_trap=1, toy_params=toy, gas_kwargs={'T': 1e-9 * K, 'P': 1e-4}, ω_range=ω_pos)
    mt_neg = MultiTrap(num_traps=1, Cartesian_axes_per_trap=1, toy_params=toy, gas_kwargs={'T': 1e-9 * K, 'P': 1e-4}, ω_range=ω_neg)
    mt_sym = MultiTrap(num_traps=1, Cartesian_axes_per_trap=1, toy_params=toy, gas_kwargs={'T': 1e-9 * K, 'P': 1e-4}, ω_range=ω_sym)

    LAM = QuantumLinearTheoryMethod.LINEAR_AMPLIFIER_MODEL
    psd_pos_zpf, _ = mt_pos.all_position_power_spectra(LAM, zpf_scaled=True)
    psd_pos_m2, _ = mt_pos.all_position_power_spectra(LAM, zpf_scaled=False)
    psd_neg_zpf, _ = mt_neg.all_position_power_spectra(LAM, zpf_scaled=True)
    psd_sym_zpf, _ = mt_sym.all_position_power_spectra(LAM, zpf_scaled=True)

    ph_pos, Tph_pos, Tvar_pos = calculate_phonons_and_temperatures_from_PSD(mt_pos, psd_pos_zpf[:, 0], 'x1', zpf_scaled=True)
    ph_pos_m2, Tph_pos_m2, Tvar_pos_m2 = calculate_phonons_and_temperatures_from_PSD(mt_pos, psd_pos_m2[:, 0], 'x1', zpf_scaled=False)
    ph_neg, _, Tvar_neg = calculate_phonons_and_temperatures_from_PSD(mt_neg, psd_neg_zpf[:, 0], 'x1', zpf_scaled=True)
    ph_sym, Tph_sym, Tvar_sym = calculate_phonons_and_temperatures_from_PSD(mt_sym, psd_sym_zpf[:, 0], 'x1', zpf_scaled=True)

    assert abs(ph_pos) < 0.02  # must be ~0, NOT +0.5!
    assert abs(ph_neg) < 0.02
    assert abs(ph_sym) < 0.02
    assert ph_pos_m2 == pytest.approx(ph_pos, abs=1e-12)
    assert Tph_pos_m2 == pytest.approx(Tph_pos, abs=1e-18)
    # Zero-point variance temperature: 0.5 * ħΩ / kB
    T_zpf = 0.5 * ħ * Ω0 / kB
    assert Tvar_pos == pytest.approx(T_zpf, rel=0.02)
    assert Tvar_sym == pytest.approx(T_zpf, rel=0.02)
    assert Tvar_neg == pytest.approx(T_zpf, rel=0.02)
    assert Tvar_pos_m2 == pytest.approx(Tvar_pos, rel=1e-12)

    # comparison.py helper matches identically
    comp_pos = calculate_temperature_from_position_PSD(mt_pos, psd_pos_zpf, 0, 'x1', zpf_scaled=True)
    comp_pos_m2 = calculate_temperature_from_position_PSD(mt_pos, psd_pos_m2, 0, 'x1', zpf_scaled=False)
    comp_sym = calculate_temperature_from_position_PSD(mt_sym, psd_sym_zpf, 0, 'x1', zpf_scaled=True)
    assert comp_pos['phonons'] == pytest.approx(Tph_pos, abs=1e-18)
    assert comp_pos_m2['phonons'] == pytest.approx(Tph_pos, abs=1e-18)
    assert abs(comp_pos['phonons']) < 0.02 * (ħ * Ω0 / kB)
    assert comp_pos['variance'] == pytest.approx(comp_sym['variance'], rel=0.02)


def test_quantum_psd_helpers_low_phonon_number_consistency():
    """At n = 2.0 (quantum regime), positive-only and two-sided integrals both recover n ≈ 2.0."""
    Ω0 = 100 * kHz
    n_target = 2.0
    T_target = (ħ * Ω0 / kB) / np.log(1.0 + 1.0 / n_target)
    toy = dict(Ω_model='custom', toy_Ωjn_dict={'x1': Ω0}, toy_gx=0.0)
    ω_pos = np.linspace(0, 150, 6001) * kHz
    ω_sym = np.concatenate([-ω_pos[:0:-1], ω_pos])

    # P=1e-2 Pa at T ≈ 11.8 μK keeps Epstein damping Γ ≈ 370 Hz (underdamped & resolved on [0, 150] kHz)
    mt_pos = MultiTrap(num_traps=1, Cartesian_axes_per_trap=1, toy_params=toy, gas_kwargs={'T': T_target, 'P': 1e-2}, ω_range=ω_pos)
    mt_sym = MultiTrap(num_traps=1, Cartesian_axes_per_trap=1, toy_params=toy, gas_kwargs={'T': T_target, 'P': 1e-2}, ω_range=ω_sym)
    LAM = QuantumLinearTheoryMethod.LINEAR_AMPLIFIER_MODEL
    psd_pos, _ = mt_pos.all_position_power_spectra(LAM, zpf_scaled=True)
    psd_sym, _ = mt_sym.all_position_power_spectra(LAM, zpf_scaled=True)

    ph_pos, _, _ = calculate_phonons_and_temperatures_from_PSD(mt_pos, psd_pos[:, 0], 'x1', zpf_scaled=True)
    ph_sym, _, _ = calculate_phonons_and_temperatures_from_PSD(mt_sym, psd_sym[:, 0], 'x1', zpf_scaled=True)
    assert ph_pos == pytest.approx(n_target, rel=0.02)
    assert ph_sym == pytest.approx(n_target, rel=0.02)
    assert ph_pos == pytest.approx(ph_sym, rel=0.02)


# --------------------------------------------------------------------------------------------------
# comparison.py: dim.latex_Ω, log10(0), and headless Agg plt.show() guards (TA-4, AP-B10)
# --------------------------------------------------------------------------------------------------
def test_comparison_separate_psds_uses_latex_omega_and_no_warnings():
    """separate_PSDs=True uses dim.latex_Ω (not missing Ωj_str) and emits no Agg show warnings."""
    ω_range = np.linspace(80, 120, 41) * kHz
    toy = dict(Ω_model='custom', toy_Ωjn_dict={'x1': 100 * kHz}, toy_gx=-10 * kHz)
    mt = MultiTrap(num_traps=1, Cartesian_axes_per_trap=1, toy_params=toy, ω_range=ω_range)
    LAM = QuantumLinearTheoryMethod.LINEAR_AMPLIFIER_MODEL

    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter('always')
        verify_equivalence_of_spectrum_calculation_methods(
            mt,
            [SpectrumType.POSITION_PSD],
            [LAM],
            separate_PSDs=True,
            show=False,
        )
    agg_warnings = [w for w in caught if 'FigureCanvasAgg is non-interactive' in str(w.message)]
    assert agg_warnings == []


def test_comparison_matrix_and_rel_diff_plots_no_log10_or_agg_warnings():
    """plot_mean_abs_relative_diffs_matrix guards log10(0) and matrix/diff plots avoid Agg warnings."""
    ω_range = np.linspace(80, 120, 41) * kHz
    toy = dict(Ω_model='custom', toy_Ωjn_dict={'x1': 100 * kHz}, toy_gx=-10 * kHz)
    mt = MultiTrap(num_traps=1, Cartesian_axes_per_trap=1, toy_params=toy, ω_range=ω_range)

    zero_diff_matrix = np.array([[0.0, 0.0], [0.0, 0.0]])
    pf_matrix = np.array([[False, False], [True, False]])
    arr = np.ones(len(ω_range))

    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter('always')
        plot_mean_abs_relative_diffs_matrix(zero_diff_matrix, ['A', 'B'])
        plot_pass_fail_matrix(pf_matrix, ['A', 'B'])
        visualise_relative_difference_of_two_arrays(mt, arr, arr * (1.0 + 1e-12), 'A', 'B')

    bad = [
        str(w.message)
        for w in caught
        if 'divide by zero' in str(w.message) or 'FigureCanvasAgg is non-interactive' in str(w.message)
    ]
    assert bad == []


# --------------------------------------------------------------------------------------------------
# parameter.py: air_temperature geomspace fix (AP-B5, PC-m6)
# --------------------------------------------------------------------------------------------------
def test_air_temperature_parameter_range_is_physical_geomspace():
    """air_temperature spans 0.3 K to 300 K via geomspace, not 10**0.3 to 10**300 K."""
    expected = np.geomspace(0.3, 300.0, 4)
    np.testing.assert_allclose(air_temperature.axis_range, expected, rtol=1e-12)
    np.testing.assert_allclose(air_temperature.range, expected * K, rtol=1e-12)
    assert np.max(air_temperature.range) == pytest.approx(300.0 * K, rel=1e-12)


# --------------------------------------------------------------------------------------------------
# spectral_density_theory.py & spectral_density_estimate.py: citations & Fourier sign (PC-m13)
# --------------------------------------------------------------------------------------------------
def test_spectral_density_modules_carry_authoritative_citations_and_fourier_note():
    for mod in (sde_mod, sdt_mod):
        doc = mod.__doc__ or ''
        assert 'Bendat & Piersol' in doc
        assert 'Table 9.6' in doc
        assert 'Clerk et al.' in doc and '1155 (2010)' in doc
        assert 'Gosling et al.' in doc and '013129 (2024)' in doc
    cls_doc = sdt_mod.SpectralDensityTheory.__doc__ or ''
    assert 'e^{-iωt}' in cls_doc
    assert 'e^{-iωτ}' in cls_doc
