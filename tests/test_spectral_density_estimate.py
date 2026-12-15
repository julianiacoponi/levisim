"""
Unit tests of SpectralDensityEstimate on synthetic traces with known spectra
"""
import numpy as np
import pytest

from levisim.analysis.spectral_density_estimate import SpectralDensityEstimate
from levisim.core.units import Hz
from levisim.data.simulation import Simulation
from levisim.data.trace import Trace
from levisim.physics.trap import Trap


Δt = 1e-6
N = 2**16


class WhiteSource:
    """Minimal stand-in for Simulation/Experiment: white traces 'a', 'b' with known variances"""
    def __init__(self, σa=2.0, σb=0.5, seed=0):
        rng = np.random.default_rng(seed)
        self.num_samples = N
        self.Δt = Δt
        self.time_length = N * Δt
        self.min_Δf = 1 / self.time_length
        self.Nyquist_frequency = 1 / (2 * Δt)
        self.time_array = np.arange(N) * Δt
        a = σa * rng.standard_normal(N)
        b = σb * rng.standard_normal(N)
        self.traces = {
            'a': Trace(a, 0, self.time_length, Δt, 'a', 'm', self, zero_mean=False),
            'b': Trace(b, 0, self.time_length, Δt, 'b', 'm', self, zero_mean=False),
            'a2': Trace(a.copy(), 0, self.time_length, Δt, 'a2', 'm', self, zero_mean=False),
        }


@pytest.fixture(scope='module')
def source():
    return WhiteSource()


def test_white_noise_level(source):
    """White noise of variance σ² has two-sided PSD σ²Δt and one-sided 2σ²Δt (DC bin undoubled)"""
    σ2 = np.var(source.traces['a'].values)
    two = SpectralDensityEstimate(source, 'aa', num_segments=64, one_sided=False)
    one = SpectralDensityEstimate(source, 'aa', num_segments=64)
    # 64 averages per bin, 512 bins: the mean level has a ~0.6% standard error
    assert np.mean(np.real(two.values)) == pytest.approx(σ2 * Δt, rel=0.03)
    assert np.mean(np.real(one.values[1:])) == pytest.approx(2 * σ2 * Δt, rel=0.03)


def test_parseval_two_sided(source):
    """Rectangular window: Σ S(f_k) Δf equals the mean square of the averaged samples exactly"""
    for num_segments in (1, 16, 64):
        est = SpectralDensityEstimate(source, 'aa', num_segments=num_segments, one_sided=False)
        used = source.traces['a'].values[:num_segments * est.num_samples_per_segment]
        assert np.sum(np.real(est.values)) * est.Δf == pytest.approx(np.mean(used**2), rel=1e-12)


def test_one_vs_two_sided(source):
    one = SpectralDensityEstimate(source, 'aa', num_segments=16)
    two = SpectralDensityEstimate(source, 'aa', num_segments=16, one_sided=False)
    h = two.halfway_index
    positive = two.values[h:]  # two-sided values reordered: [-f_Nyq, ..., -Δf, 0, Δf, ...]
    assert np.allclose(one.freq_range, two.freq_range[h:])
    assert one.values[0] == pytest.approx(positive[0])
    assert np.allclose(one.values[1:], 2 * positive[1:], rtol=1e-12)


def test_csd_of_identical_traces_is_the_psd(source):
    psd = SpectralDensityEstimate(source, 'aa', num_segments=16)
    csd = SpectralDensityEstimate(source, ('a', 'a2'), num_segments=16)
    assert csd.type == 'CSD'
    assert np.allclose(csd.values, psd.values, rtol=1e-12, atol=0)
    # S_ba = S_ab*
    ab = SpectralDensityEstimate(source, 'ab', num_segments=16)
    ba = SpectralDensityEstimate(source, 'ba', num_segments=16)
    assert np.allclose(ba.values, np.conj(ab.values))


def test_windows_preserve_broadband_level(source):
    rect = SpectralDensityEstimate(source, 'aa', num_segments=64)
    for window in ('hann', 'blackmanharris'):
        est = SpectralDensityEstimate(source, 'aa', num_segments=64, window=window)
        assert np.mean(np.real(est.values[1:])) == pytest.approx(np.mean(np.real(rect.values[1:])), rel=0.03)
    # Jon's Blackman-Harris normalisation 1/((287/800)√2) is the unit-mean-square one to within 0.15%
    w = SpectralDensityEstimate.make_window('blackmanharris', 4096)
    jon = __import__('scipy').signal.windows.blackmanharris(4096) / (287/800) / np.sqrt(2)
    assert np.mean(jon / w) == pytest.approx(1, abs=1.5e-3)
    assert SpectralDensityEstimate.make_window(None, 10) == 1


def test_spectrum_array(source):
    est = SpectralDensityEstimate(source, 'aa', num_segments=16)
    assert est.spectrum.shape == (len(est.freq_range), 2)
    assert np.array_equal(est.spectrum[:, 1], est.values)


def test_momentum_spectrum_and_radial_trace():
    """Spp = m²ω² Sxx, and momentum equipartition Var(px) = m kB T_eff"""
    from levisim.core.constants import kB
    from levisim.core.units import kHz
    trap = Trap(β=0.0, Γ_fbx=20*kHz, Γ_fby=20*kHz, Γ_fbz=5*kHz)
    sim = Simulation(trap=trap, num_samples=100_000, Δt=1e-7, seed=13, store_momenta=True, store_radial=True)
    assert set(sim.traces) == {'x', 'y', 'z', 'px', 'py', 'pz', 'r'}
    m = trap.bead.m
    assert np.var(sim.px.values) / (m * kB) == pytest.approx(trap.T_eff['x'], rel=0.1)
    sxx = SpectralDensityEstimate(sim, 'xx', num_segments=10)
    spp = SpectralDensityEstimate(sim, ('px', 'px'), num_segments=10)
    assert not hasattr(spp, 'Afit')  # not fitted: 'px' is not a position axis
    f0 = trap.Ωx / Hz
    band = (sxx.freq_range > f0 - 20e3) & (sxx.freq_range < f0 + 20e3)
    ratio = np.real(spp.values[band]) / (m**2 * (2*np.pi*sxx.freq_range[band])**2 * np.real(sxx.values[band]))
    assert np.allclose(ratio, 1, rtol=0.05)
    assert np.all(sim.r.values + sim.r.mean >= 0)


# ----------------------------------------------------------------------------------------------
# ensemble axis
# ----------------------------------------------------------------------------------------------
def test_ensemble_of_sources_is_the_mean_of_their_estimates_and_obeys_parseval():
    members = [WhiteSource(seed=seed) for seed in range(5)]
    ensemble = SpectralDensityEstimate(members, 'ab', num_segments=8, one_sided=False)
    singles = [SpectralDensityEstimate(m, 'ab', num_segments=8, one_sided=False) for m in members]
    np.testing.assert_allclose(ensemble.values, np.mean([s.values for s in singles], axis=0), rtol=1e-12, atol=1e-25)
    # Parseval over the ensemble (rectangular window): Σ S Δf = mean over members of 〈a b〉
    covariance = np.mean([np.mean(m.traces['a'].values * m.traces['b'].values) for m in members])
    assert np.sum(ensemble.values).real * ensemble.Δf == pytest.approx(covariance, rel=1e-10)
    assert ensemble.is_ensemble and ensemble.num_ensemble_members == 5
    assert ensemble.averaging_time == pytest.approx(5 * N * Δt)
    # the per-segment arrays gain a leading ensemble axis
    M = ensemble.num_samples_per_segment
    assert ensemble.fft_per_segment_A.shape == (5, 8, M) and ensemble.SDs_per_segment.shape == (5, 8, M)
    assert ensemble.covariance_matrices_per_segment.shape == (5, 8, 2, 2)
    np.testing.assert_array_equal(ensemble.fft_per_segment_A[3], singles[3].fft_per_segment_A)
    assert singles[0].fft_per_segment_A.shape == (8, M) and not singles[0].is_ensemble


def test_ensemble_scatter_falls_as_one_over_root_members_times_segments():
    """Bartlett: the relative scatter of a white PSD per bin is 1/√(members × segments)"""
    members = [WhiteSource(seed=100 + seed) for seed in range(16)]
    for num_members in (1, 16):
        estimate = SpectralDensityEstimate(members[:num_members], 'aa', num_segments=8, one_sided=False)
        S = estimate.values.real
        assert np.std(S) / np.mean(S) == pytest.approx(1 / np.sqrt(8 * num_members), rel=0.1)


def test_ensemble_argument_checks():
    with pytest.raises(ValueError, match='needs a source with trajectories'):
        SpectralDensityEstimate(WhiteSource(), 'aa', num_segments=4, ensemble=True)
    with pytest.raises(ValueError, match='not both'):
        SpectralDensityEstimate([WhiteSource()], 'aa', num_segments=4, ensemble=True)
    other = WhiteSource()
    other.Δt = 2 * Δt
    with pytest.raises(ValueError, match='same Δt'):
        SpectralDensityEstimate([WhiteSource(), other], 'aa', num_segments=4)
    lean = SpectralDensityEstimate([WhiteSource(), WhiteSource(seed=1)], 'aa', num_segments=4, keep_segments=False)
    assert lean.fft_per_segment_A is None and lean.SDs_per_segment is None


def test_parseval_non_divisible_num_samples():
    """When num_samples is not divisible by num_samples_per_segment, segment_time = m*Δt preserves Parseval"""
    src = WhiteSource(seed=42)
    # 2**16 = 65536 is not divisible by 300 (65536 // 300 = 218 segments, 136 leftover samples)
    est = SpectralDensityEstimate(src, 'aa', num_samples_per_segment=300, one_sided=False)
    assert est.num_segments == 65536 // 300
    assert est.segment_time == pytest.approx(300 * Δt, rel=1e-14)
    assert est.Δf == pytest.approx(1.0 / (300 * Δt), rel=1e-14)
    used = src.traces['a'].values[:est.num_segments * est.num_samples_per_segment]
    assert np.sum(np.real(est.values)) * est.Δf == pytest.approx(np.mean(used**2), rel=1e-12)


def test_odd_num_samples_per_segment_monotonicity_and_parseval():
    """Odd segment lengths produce strictly monotonic two-sided freq_range and exact Parseval for both sides"""
    src = WhiteSource(seed=7)
    m = 255  # odd
    two = SpectralDensityEstimate(src, 'aa', num_samples_per_segment=m, one_sided=False)
    one = SpectralDensityEstimate(src, 'aa', num_samples_per_segment=m, one_sided=True)

    # Two-sided frequency grid must be strictly increasing with DC at halfway_index
    assert np.all(np.diff(two.freq_range) > 0)
    assert two.freq_range[two.halfway_index] == 0.0
    assert np.allclose(np.diff(two.freq_range), two.Δf, rtol=1e-12)

    # One-sided must include the (m-1)/2 bin and match the non-negative half of two-sided
    assert len(one.freq_range) == (m + 1) // 2
    assert np.all(np.diff(one.freq_range) > 0)
    assert np.allclose(one.freq_range, two.freq_range[two.halfway_index:], rtol=1e-12)
    assert one.values[0] == pytest.approx(two.values[two.halfway_index], rel=1e-12)
    assert np.allclose(one.values[1:], 2 * two.values[two.halfway_index + 1:], rtol=1e-12)

    # Exact Parseval for both two-sided and one-sided (odd m has no unpaired Nyquist bin)
    used = src.traces['a'].values[:two.num_segments * m]
    expected_ms = np.mean(used**2)
    assert np.sum(np.real(two.values)) * two.Δf == pytest.approx(expected_ms, rel=1e-12)
    assert np.sum(np.real(one.values)) * one.Δf == pytest.approx(expected_ms, rel=1e-12)


@pytest.mark.parametrize('one_sided', [True, False])
def test_SDs_per_segment_normalised_to_match_values(source, one_sided):
    """Per-segment SDs are normalised in [A][B]/Hz so their mean equals self.values"""
    est = SpectralDensityEstimate(source, 'aa', num_segments=16, one_sided=one_sided)
    np.testing.assert_allclose(np.mean(est.SDs_per_segment, axis=0), est.values, rtol=1e-12, atol=1e-25)
    # Ensemble average across (members, segments)
    members = [WhiteSource(seed=s) for s in range(3)]
    ens = SpectralDensityEstimate(members, 'ab', num_segments=8, one_sided=one_sided)
    np.testing.assert_allclose(np.mean(ens.SDs_per_segment, axis=(0, 1)), ens.values, rtol=1e-12, atol=1e-25)


# ==========================================================================================
# Spectral density, TracePair, quantum PSD, and parameter-range checks
# ==========================================================================================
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
