"""
Unit tests of SpectralDensityEstimate on synthetic traces with known spectra
"""
import numpy as np
import pytest

from levisim.analysis.spectral_density_estimate import SpectralDensityEstimate
from levisim.core.units import Hz
from levisim.data.trace import Trace
from levisim.physics.trap import Trap
from levisim.simulation import FreeSpaceSimulation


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
    assert np.allclose(one.freq_range[:-1], two.freq_range[h:])
    assert one.freq_range[-1] == pytest.approx(-two.freq_range[0], rel=1e-12)
    assert one.values[0] == pytest.approx(positive[0])
    assert np.allclose(one.values[1:-1], 2 * positive[1:], rtol=1e-12, atol=0)
    assert one.values[-1] == pytest.approx(two.values[0], rel=1e-12, abs=0)


def test_csd_of_identical_traces_is_the_psd(source):
    psd = SpectralDensityEstimate(source, 'aa', num_segments=16)
    csd = SpectralDensityEstimate(source, ('a', 'a2'), num_segments=16)
    assert csd.type == 'CSD'
    assert np.allclose(csd.values, psd.values, rtol=1e-12, atol=0)
    # S_ba = S_ab*
    ab = SpectralDensityEstimate(source, 'ab', num_segments=16)
    ba = SpectralDensityEstimate(source, 'ba', num_segments=16)
    assert np.allclose(ba.values, np.conj(ab.values), atol=0)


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
    sim = FreeSpaceSimulation(trap=trap, num_samples=100_000, Δt=1e-7, seed=13, store_momenta=True, store_radial=True)
    assert set(sim.traces) == {'x', 'y', 'z', 'px', 'py', 'pz', 'r'}
    m = trap.bead.m
    # the variance of a trace of length t has the relative standard error √(2/Γt), here 4 %
    standard_error = np.sqrt(2 / (trap.Γx * sim.time_length))
    assert np.var(sim.px.values) / (m * kB) == pytest.approx(trap.T_eff['x'], rel=4.5*standard_error)
    # a window that vanishes at both ends of a segment, where p = m dx/dt leaves boundary terms
    sxx = SpectralDensityEstimate(sim, 'xx', num_segments=10, window='hann')
    spp = SpectralDensityEstimate(sim, ('px', 'px'), num_segments=10, window='hann')
    assert not hasattr(spp, 'Afit')  # not fitted: 'px' is not a position axis
    f0 = trap.Ωx / Hz
    band = (sxx.freq_range > f0 - 20e3) & (sxx.freq_range < f0 + 20e3)
    ratio = np.real(spp.values[band]) / (m**2 * (2*np.pi*sxx.freq_range[band])**2 * np.real(sxx.values[band]))
    # the bins scatter by 0.3 %
    np.testing.assert_allclose(ratio, 1, rtol=0.02)
    assert np.all(sim.r.values + sim.r.mean >= 0)


# ----------------------------------------------------------------------------------------------
# ensemble axis
# ----------------------------------------------------------------------------------------------
def test_ensemble_of_sources_is_the_mean_of_their_estimates_and_obeys_parseval():
    members = [WhiteSource(seed=seed) for seed in range(5)]
    ensemble = SpectralDensityEstimate(members, 'ab', num_segments=8, one_sided=False, keep_segments=True)
    singles = [SpectralDensityEstimate(m, 'ab', num_segments=8, one_sided=False, keep_segments=True) for m in members]
    np.testing.assert_allclose(ensemble.values, np.mean([s.values for s in singles], axis=0), rtol=1e-12, atol=1e-25)
    # Parseval over the ensemble (rectangular window): Σ S Δf = mean over members of 〈a b〉
    covariance = np.mean([np.mean(m.traces['a'].values * m.traces['b'].values) for m in members])
    assert np.sum(ensemble.values).real * ensemble.Δf == pytest.approx(covariance, rel=1e-10, abs=0)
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
    assert est.segment_time == pytest.approx(300 * Δt, rel=1e-14, abs=0)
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
    assert np.allclose(np.diff(two.freq_range), two.Δf, rtol=1e-12, atol=0)

    # One-sided must include the (m-1)/2 bin and match the non-negative half of two-sided
    assert len(one.freq_range) == (m + 1) // 2
    assert np.all(np.diff(one.freq_range) > 0)
    assert np.allclose(one.freq_range, two.freq_range[two.halfway_index:], rtol=1e-12)
    assert one.values[0] == pytest.approx(two.values[two.halfway_index], rel=1e-12, abs=0)
    assert np.allclose(one.values[1:], 2 * two.values[two.halfway_index + 1:], rtol=1e-12, atol=0)

    # Exact Parseval for both two-sided and one-sided (odd m has no unpaired Nyquist bin)
    used = src.traces['a'].values[:two.num_segments * m]
    expected_ms = np.mean(used**2)
    assert np.sum(np.real(two.values)) * two.Δf == pytest.approx(expected_ms, rel=1e-12)
    assert np.sum(np.real(one.values)) * one.Δf == pytest.approx(expected_ms, rel=1e-12)


@pytest.mark.parametrize('one_sided', [True, False])
def test_SDs_per_segment_normalised_to_match_values(source, one_sided):
    """Per-segment SDs are normalised in [A][B]/Hz so their mean equals self.values"""
    est = SpectralDensityEstimate(source, 'aa', num_segments=16, one_sided=one_sided, keep_segments=True)
    np.testing.assert_allclose(np.mean(est.SDs_per_segment, axis=0), est.values, rtol=1e-12, atol=1e-25)
    # Ensemble average across (members, segments)
    members = [WhiteSource(seed=s) for s in range(3)]
    ens = SpectralDensityEstimate(members, 'ab', num_segments=8, one_sided=one_sided, keep_segments=True)
    np.testing.assert_allclose(np.mean(ens.SDs_per_segment, axis=(0, 1)), ens.values, rtol=1e-12, atol=1e-25)


# ==========================================================================================
# Spectral density, TracePair, quantum PSD, and parameter-range checks
# ==========================================================================================
import warnings

import levisim.analysis.spectral_density_estimate as sde_mod
import levisim.analysis.spectral_density_theory as sdt_mod
from levisim.core.constants import ħ, kB
from levisim.core.units import kHz, K, mbar, μs
from levisim.core.warnings import LevisimWarning
from levisim.data.trace import TracePair
from levisim.multiphysics import MultiTrap, QuantumLinearTheoryMethod
from levisim.multiphysics.enums.parameter import air_temperature
from levisim.multiphysics.covariance import mode_index, steady_state_covariance
from levisim.multiphysics.utils import shelf
from levisim.multiphysics.utils.animations import calculate_area, calculate_phonons_and_temperatures_from_PSD, estimate_area_error
from levisim.physics.gas import Gas


class _MinimalSource:
    """Minimal trace source, without a Trap attribute unless one is given."""

    def __init__(self, traces_dict, Δt, trap=None, units='m'):
        if trap is not None:
            self.trap = trap
        first = next(iter(traces_dict.values()))
        self.num_samples = len(first)
        self.Δt = Δt
        self.time_length = self.num_samples * Δt
        self.min_Δf = 1.0 / self.time_length
        self.Nyquist_frequency = 1.0 / (2.0 * Δt)
        self.time_array = np.arange(self.num_samples) * Δt
        self.traces = {
            axis: Trace(vals, 0.0, self.time_length, Δt, axis, units, self, zero_mean=False)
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

    # the width is that of the fit, which a source without a trap has to ask for
    assert one.Γ is None and two.Γ is None
    one.fit_PSD()
    two.fit_PSD()
    assert two.Γ == pytest.approx(γ_hz * Hz, rel=0.005)
    assert two.Γ == pytest.approx(one.Γ, rel=1e-9)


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
    # a fit needs no trap, but white noise has no line
    with pytest.warns(LevisimWarning, match='no clear line'):
        psd_no_trap.fit_PSD()
    assert psd_no_trap.Afit is None and psd_no_trap.Γ is None
    psd_no_trap.info  # must not crash
    capsys.readouterr()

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
    sim = FreeSpaceSimulation(trap=trap, num_samples=16_384, Δt=Δt, seed=5, RK_method='baoab')
    # Fit 'z' (Ωz ≈ 45 kHz) so the resonance is well below Nyquist (250–500 kHz) and well-resolved
    est = SpectralDensityEstimate(sim, 'zz', num_segments=8, fit=True)

    assert est.Afit is not None
    assert est.fit_range[1] <= sim.Nyquist_frequency
    assert est.Ωfit == pytest.approx(trap.Ωz, rel=0.05)


# --------------------------------------------------------------------------------------------------
# fit_PSD and the temperatures, on traces and spectra that are known exactly
# --------------------------------------------------------------------------------------------------
@pytest.fixture(scope='module')
def gas_trap():
    """Gas damping alone, Γx/2π = 5.0 kHz at Ωx/2π = 156 kHz, so x is a thermal line at the temperature of the gas"""
    return Trap(gas=Gas(P=4.65*mbar, T=300.0), β=0.0, Γ_fbx=0.0, Γ_fby=0.0, Γ_fbz=0.0)


def thermal_line(trap, T, f, floor=0.0):
    """One-sided PSD of x at temperature T on a white floor, 4 kB T Γ/m / ((Ω² - ω²)² + Γ²ω²) + floor [m²/Hz]"""
    ω = 2 * np.pi * f
    return 4 * kB * T * trap.Γx / trap.bead.m / ((trap.Ωx**2 - ω**2)**2 + (trap.Γx * ω)**2) + floor


def trace_with_psd(G, Δt, rng=None):
    """
    A trace whose one-sided PSD is G on np.fft.rfftfreq(num_samples, Δt): in every bin exactly, or, with rng,
    as the mean over many stationary Gaussian traces
    """
    num_samples = 2 * (len(G) - 1)
    X = np.sqrt(G * num_samples / (2 * Δt)) * np.exp(2j * np.pi * np.random.default_rng(1).uniform(size=len(G)))
    if rng is not None:
        X = np.sqrt(G * num_samples / (4 * Δt)) * (rng.standard_normal(len(G)) + 1j * rng.standard_normal(len(G)))
    X[0] = X[-1] = 0
    return np.fft.irfft(X, num_samples)


@pytest.mark.parametrize('one_sided', [True, False])
def test_fit_of_an_exact_line_on_a_floor(gas_trap, one_sided):
    """One segment that repeats exactly has no broadening by the window: its bins are the Lorentzian plus the floor"""
    T, floor, Δt = 250.0, 2e-23, 1 * μs
    x = trace_with_psd(thermal_line(gas_trap, T, np.fft.rfftfreq(2**16, Δt), floor), Δt)
    est = SpectralDensityEstimate(_MinimalSource({'x': x}, Δt, gas_trap), 'xx', num_segments=1, one_sided=one_sided)
    assert est.temperature_via_fit == pytest.approx(T, rel=1e-6)
    assert est.Ωfit == pytest.approx(gas_trap.Ωx, rel=1e-6)
    assert est.Γfit + 2 / est.segment_time == pytest.approx(gas_trap.Γx, rel=1e-6)
    assert est.Γ == est.Γfit
    assert est.floor_fit == pytest.approx(floor if one_sided else floor / 2, rel=1e-5, abs=0)
    f, S = est.get_plot_points(100e3, 200e3)
    np.testing.assert_allclose(est.fitting_func(f, *est.fit_params), np.real(S), rtol=1e-5)
    # the same bins from both, 100 and 200 kHz being 6553.6 and 13107.2 bins: half of the power is at -f
    np.testing.assert_allclose(f, np.arange(6553, 13107) / (2**16 * Δt), rtol=1e-12)
    np.testing.assert_allclose(np.real(S), thermal_line(gas_trap, T, f, floor) / (1 if one_sided else 2), rtol=1e-6)


def expected_estimate(trap, T, est):
    """
    The mean of a one-sided estimate over many thermal traces: the transform of the autocorrelation
    kB T/mΩ² e^(-Γτ/2) [cos ω₁τ + Γ/2ω₁ sin ω₁τ], ω₁² = Ω² - Γ²/4, times that of the window
    """
    M, Δt = est.num_samples_per_segment, est.source.Δt
    τ, ω1 = Δt * np.arange(M), np.sqrt(trap.Ωx**2 - trap.Γx**2 / 4)
    R = kB * T / (trap.bead.m * trap.Ωx**2) * np.exp(-trap.Γx * τ / 2)
    R = R * (np.cos(ω1 * τ) + trap.Γx / (2 * ω1) * np.sin(ω1 * τ))
    window = np.ones(M) * est.window
    R = R * np.correlate(window, window, 'full')[M - 1:] / M
    return 2 * Δt * (2 * np.real(np.fft.rfft(R)) - R[0])


@pytest.mark.parametrize('window, limit', [(None, 0.01), ('hann', 0.013), ('blackmanharris', 0.025)])
def test_fit_corrects_the_broadening_by_the_window(gas_trap, window, limit):
    """A line of 3.2 bins: 10 % too wide without a window and without the correction; its temperature is right"""
    Δt, M = 1 * μs, 640
    source = _MinimalSource({'x': np.zeros(20 * M)}, Δt, gas_trap)
    est = SpectralDensityEstimate(source, 'xx', num_segments=20, window=window, fit=False)
    assert gas_trap.Γx / Hz / est.Δf == pytest.approx(3.2, rel=0.01)
    est.values = expected_estimate(gas_trap, 300.0, est).astype(complex)
    est.fit_PSD()
    assert est.Γfit == pytest.approx(gas_trap.Γx, rel=limit)
    assert est.temperature_via_fit == pytest.approx(300.0, rel=2e-3)
    if window is None:
        assert est.fit_params[1] * Hz == pytest.approx(gas_trap.Γx + 2 / est.segment_time, rel=limit)


def fit_scatter(fits, quoted):
    """Ratio of the scatter of (T, Γ, Ω) over many fits to their quoted standard deviations, and the mean error in standard errors"""
    fits, quoted = np.array(fits), np.array(quoted)
    scatter = np.std(fits, axis=0, ddof=1)
    return scatter / np.mean(quoted, axis=0), (np.mean(fits, axis=0) - 1) / scatter * np.sqrt(len(fits))


def fitted_ratios(est, trap, T):
    """T, Γ and Ω of a fit over their true values, and the quoted relative standard deviations"""
    fit = est.temperature_via_fit / T, est.Γfit / trap.Γx, est.Ωfit / trap.Ωx
    return fit, (est.Afit_sd / est.Afit, est.Γfit_sd / est.Γfit, est.Ωfit_sd / est.Ωfit)


def test_quoted_uncertainties_are_the_scatter_of_averaged_spectra(gas_trap):
    """A bin averaged over n independent periodograms is gamma distributed about the spectrum, with scatter 1/√n"""
    rng, n, T = np.random.default_rng(5), 50, 300.0
    est = SpectralDensityEstimate(_MinimalSource({'x': np.zeros(n * 2000)}, 1 * μs, gas_trap), 'xx', num_segments=n, fit=False)
    G = thermal_line(gas_trap, T, est.freq_range, floor=1e-22)
    results = []
    for _ in range(80):
        est.values = G * rng.gamma(n, 1 / n, size=len(G)) + 0j
        est.fit_PSD()
        results.append(fitted_ratios(est, gas_trap, T))
    ratio, error = fit_scatter(*zip(*results))
    # the scatter of 80 fits is known to 8 %
    np.testing.assert_allclose(ratio, 1, atol=0.3)
    # the line is not broadened here, so Γfit is low by what is subtracted, 3 %
    assert abs(error[0]) < 4 and abs(error[2]) < 4


def test_quoted_uncertainties_count_the_window_and_the_overlap(gas_trap):
    """Neighbouring bins of a Hann window are correlated, as are overlapping segments: sd is 1.45/√n here, not 1/√n"""
    rng, Δt, T = np.random.default_rng(6), 1 * μs, 300.0
    G = thermal_line(gas_trap, T, np.fft.rfftfreq(100_000, Δt))
    results = []
    for _ in range(60):
        source = _MinimalSource({'x': trace_with_psd(G, Δt, rng)}, Δt, gas_trap)
        est = SpectralDensityEstimate(source, 'xx', num_samples_per_segment=1000, window='hann', overlap=0.5)
        results.append(fitted_ratios(est, gas_trap, T))
    ratio, error = fit_scatter(*zip(*results))
    np.testing.assert_allclose(ratio, 1, atol=0.3)
    assert np.all(np.abs(error) < 4)


def test_a_line_narrower_than_the_bins_has_no_fit():
    """z of the default trap, 4 Hz wide, in bins of 1 kHz: a warning, no fit, and T from the area with the trap's Ωz"""
    trap = Trap()
    sim = FreeSpaceSimulation(trap=trap, num_samples=100_000, Δt=0.1 * μs, seed=2)
    with pytest.warns(LevisimWarning, match='S_zz has no clear line .* wider than 3 frequency bins of 1000 Hz') as record:
        est = SpectralDensityEstimate(sim, 'zz', num_segments=10)
    assert [w.filename for w in record] == [__file__]
    assert est.Afit is est.Γfit is est.Ωfit is est.floor_fit is est.Γ is est.temperature_via_fit is None
    assert est.temperature_via_area == pytest.approx(trap.bead.m * trap.Ωz**2 / kB * np.mean(sim.z.values[:100_000]**2), rel=1e-9)
    # an undamped line between two bins
    t = 1 * μs * np.arange(20_000)
    with pytest.warns(LevisimWarning, match='no clear line'):
        assert SpectralDensityEstimate(_MinimalSource({'x': np.cos(2*np.pi*100.3e3*t)}, 1 * μs, trap), 'xx', num_segments=20).Γ is None


def test_temperatures_without_the_detection_floor():
    """A floor of 1 pm/√Hz has 9 times the variance of a motion at 65 mK; neither temperature counts it"""
    trap = Trap(β=0.0, Γ_fbx=20*kHz, Γ_fby=20*kHz, Γ_fbz=5*kHz)
    without, with_floor = (
        SpectralDensityEstimate(
            FreeSpaceSimulation(trap=trap, num_samples=200_000, Δt=0.1 * μs, seed=4, detection_floor=G), 'xx', num_segments=20)
        for G in (0, 1e-24)
    )
    assert with_floor.area == pytest.approx(without.area + 1e-24 * 5e6, rel=0.02, abs=0)
    # the variance of 2e5 samples of the floor is known to 0.3 %, 3 % of that of the motion
    assert with_floor.temperature_via_area == pytest.approx(without.temperature_via_area, rel=0.1)
    assert with_floor.temperature_via_fit == pytest.approx(without.temperature_via_fit, rel=0.1)
    assert with_floor.temperature_via_fit == pytest.approx(trap.T_eff['x'], rel=0.1)
    assert with_floor.floor_fit == pytest.approx(1e-24, rel=0.1, abs=0)


def test_only_a_trace_in_metres_has_a_temperature(gas_trap, capsys):
    """Volts keep their Ω and Γ, but give no temperature; .info prints the variance in the units of the trace"""
    Δt, V_per_m = 1 * μs, 2e6
    x = trace_with_psd(thermal_line(gas_trap, 300.0, np.fft.rfftfreq(2**15, Δt)), Δt)
    metres = SpectralDensityEstimate(_MinimalSource({'x': x}, Δt, gas_trap), 'xx', num_segments=1)
    volts = SpectralDensityEstimate(_MinimalSource({'x': V_per_m * x}, Δt, gas_trap, units='V'), 'xx', num_segments=1)
    assert (volts.Ωfit, volts.Γfit) == pytest.approx((metres.Ωfit, metres.Γfit), rel=1e-6)
    assert volts.Afit == pytest.approx(V_per_m**2 * metres.Afit, rel=1e-6)
    for temperature in ('temperature_via_fit', 'temperature_via_area'):
        assert getattr(metres, temperature) == pytest.approx(300.0, rel=1e-3)
        with pytest.warns(LevisimWarning, match="'x' is in V, not in metres") as record:
            assert getattr(volts, temperature) is None
        assert [w.filename for w in record] == [__file__]
    capsys.readouterr()
    metres.info
    volts.info
    printed_metres, printed_volts = capsys.readouterr().out.split('SpectralDensityEstimate(')[1:]
    assert f'Var = Area = {np.var(x) * 1e18:.3f} nm²' in printed_metres and 'temperature' in printed_metres
    assert f'Var = Area = {np.var(V_per_m * x):.4g} (V)²' in printed_volts and 'temperature' not in printed_volts


# --------------------------------------------------------------------------------------------------
# segments, averages and cross-spectra
# --------------------------------------------------------------------------------------------------
def test_an_unknown_keyword_is_refused():
    source = _MinimalSource({'x': np.ones(1000)}, 1 * μs)
    with pytest.raises(TypeError, match=r"unexpected keyword argument\(s\): \['fit_range'\] .* go into fit_PSD_kwargs"):
        SpectralDensityEstimate(source, 'xx', num_segments=10, fit_range=(1e3, 1e4))


def test_segments_bandwidth_and_covariances():
    x, y = np.random.default_rng(1).standard_normal((2, 20_000))
    y = y + 0.5 * x
    est = SpectralDensityEstimate(_MinimalSource({'x': x, 'y': y}, 1 * μs), 'xy', desired_Δf=500.0, keep_segments=True)
    assert est.num_segments == 10 and est.Δf == pytest.approx(500.0, rel=1e-12)
    assert est.measurement_bandwidth == pytest.approx(1 / 0.02, rel=1e-12)
    np.testing.assert_allclose(est.covariance_matrices_per_segment[3], np.cov(x[6000:8000], y[6000:8000]), rtol=1e-12)


def test_multiples_of_the_finest_bin_width_give_as_many_segments():
    """k/T is seldom exact in floating point, so T·(k/T) can be a little less than k"""
    for num_samples in (1028, 5003, 20_000):
        source = _MinimalSource({'x': np.zeros(num_samples)}, 1 * μs)
        for k in range(1, 100):
            est = SpectralDensityEstimate(source, 'xx', desired_Δf=k / (num_samples * 1e-6), fit=False)
            assert (est.num_segments, est.num_samples_per_segment) == (k, num_samples // k)


@pytest.mark.parametrize('settings', [
    dict(num_segments=2000), dict(num_samples_per_segment=1024), dict(desired_Δf=2e6), dict(num_segments=10, num_segments_to_average=0),
])
def test_impossible_segments_are_named(settings):
    source = _MinimalSource({'x': np.ones(1000)}, 1 * μs)
    with pytest.raises(ValueError, match='1000 samples|at least 1'):
        SpectralDensityEstimate(source, 'xx', **settings)


@pytest.mark.parametrize('overlap, window, averages', [(0.0, None, 100), (0.5, 'hann', 188.6), (0.75, 'hann', 206.5)])
def test_averages_of_overlapping_segments(overlap, window, averages):
    """
    100 ms of white noise in segments of 1 ms: the averaging time is 100 ms at any overlap, and the bins scatter
    by 1/√averages. Two Hann windows a fraction s of their length apart have the correlation
    ρ = (2/3)(1 - s)(1 + cos(2πs)/2) + sin(2πs)/2π, i.e. 1/6 at s = 1/2, and 0.6592 and 0.0075 at 1/4 and 3/4
    """
    rng, Δt = np.random.default_rng(8), 4 * μs
    values = []
    for _ in range(12):
        source = _MinimalSource({'a': rng.standard_normal(25_000)}, Δt)
        est = SpectralDensityEstimate(source, 'aa', num_segments=100, overlap=overlap, window=window)
        values.append(np.real(est.values[2:-2]) / (2 * Δt))
    assert est.averaging_time == pytest.approx(0.1, rel=1e-3)
    assert est.measurement_bandwidth == pytest.approx(10.0, rel=1e-3)
    assert est.effective_averages == pytest.approx(averages, rel=1e-3)
    assert np.mean(values) == pytest.approx(1, rel=0.01)
    assert 1 / np.var(values) == pytest.approx(averages, rel=0.2)


def test_phase_of_two_sided_cross_spectra():
    """b lags a by φ: S_ab = e^(-iφ)/4 at +f and e^(+iφ)/4 at -f for unit cosines; e^(-iφ) at -f for a = e^(-iωt), b = a e^(-iφ)"""
    N, Δt, φ = 4096, 1 * μs, 0.7
    ωt = 2 * np.pi * 200 / N * np.arange(N)

    def power(a, b, **kwargs):
        est = SpectralDensityEstimate(_MinimalSource({'a': a, 'b': b}, Δt), 'ab', num_segments=1, **kwargs)
        return dict(zip(np.round(est.freq_range * N * Δt).astype(int), est.values * est.Δf))

    two_sided = power(np.cos(ωt), np.cos(ωt - φ), one_sided=False)
    assert two_sided[200] == pytest.approx(0.25 * np.exp(-1j * φ), rel=1e-9)
    assert two_sided[-200] == pytest.approx(0.25 * np.exp(1j * φ), rel=1e-9)
    assert power(np.cos(ωt), np.cos(ωt - φ))[200] == pytest.approx(0.5 * np.exp(-1j * φ), rel=1e-9)
    assert power(np.exp(-1j * ωt), np.exp(-1j * (ωt + φ)))[-200] == pytest.approx(np.exp(-1j * φ), rel=1e-9)


def test_cross_spectrum_of_two_driven_modes_has_the_phase_of_the_theory():
    """A common force F cos ωt gives x = |χx| F cos(ωt - φx), tan φx = Γω/(Ω² - ω²): S_xy has the phase φx - φy"""
    trap, N, Δt = Trap(β=1.5, ψ=0.6), 2**14, 1 * μs
    k = round((trap.Ωx + trap.Ωy) / 2 / Hz * N * Δt)       # between the resonances, where x and y are in antiphase
    ω = 2 * np.pi * k / (N * Δt)
    φx, φy = np.arctan2(trap.Γx * ω, trap.Ωx**2 - ω**2), np.arctan2(trap.Γy * ω, trap.Ωy**2 - ω**2)
    t = Δt * np.arange(N)
    est = SpectralDensityEstimate(_MinimalSource({'x': np.cos(ω*t - φx), 'y': np.cos(ω*t - φy)}, Δt), 'xy', num_segments=1)
    assert np.angle(est.values[k]) == pytest.approx(φx - φy, rel=1e-9)
    assert trap.theory.θxy(ω) == pytest.approx(φx - φy, rel=1e-9)
    assert trap.theory.Qxy(ω) > 0


def test_scatter_of_the_co_and_quadrature_spectrum():
    """σ_C, σ_Q and the coherence of the theory against circular Gaussian pairs with the covariance (Sxx, Syy, Sxy); 5 sigma"""
    trap = Trap(β=2.0, ψ=0.6)
    theory = trap.theory
    ω = np.linspace(0.8 * trap.Ωx, 1.2 * trap.Ωx, 4001)
    ω = ω[np.argmax(np.abs(theory.Cxy(ω)**2 - theory.Qxy(ω)**2) / (theory.Sxx(ω) * theory.Syy(ω)))]
    Sxx, Syy, Sxy = theory.Sxx(ω), theory.Syy(ω), theory.Cxy(ω) + 1j * theory.Qxy(ω)
    assert abs(Sxy.real**2 - Sxy.imag**2) > 0.3 * Sxx * Syy
    rng, runs, nd = np.random.default_rng(1), 20_000, 10
    u, v = (rng.standard_normal((2, runs, nd)) + 1j * rng.standard_normal((2, runs, nd))) / np.sqrt(2)
    a = np.sqrt(Sxx) * u
    b = np.conj(Sxy) / np.sqrt(Sxx) * u + np.sqrt(Syy - abs(Sxy)**2 / Sxx) * v
    estimate = np.mean(a * np.conj(b), axis=1)
    scale = np.sqrt(theory.nd / nd)
    assert np.std(estimate.real) == pytest.approx(scale * theory.σCxy(ω), rel=5 / np.sqrt(2 * runs), abs=0)
    assert np.std(estimate.imag) == pytest.approx(scale * theory.σQxy(ω), rel=5 / np.sqrt(2 * runs), abs=0)
    # the coherence is the correlation of the forces fx = f + 2 cos ψ f_d and fy = f' + 2 sin ψ f_d
    c, s = 2 * np.cos(0.6), 2 * np.sin(0.6)
    assert theory.γxy == pytest.approx(c * s / np.sqrt((1 + c**2) * (1 + s**2)), rel=1e-12, abs=0)
    assert theory.γxy == pytest.approx(abs(Sxy) / np.sqrt(Sxx * Syy), rel=1e-12, abs=0)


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
    assert np.allclose(csd_xy.values, csd.values, rtol=1e-12, atol=0)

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
    assert Tvar_pos_m2 == pytest.approx(Tvar_pos, rel=1e-12, abs=0)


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
# phonon numbers from the area of a PSD on a grid, against the steady state, which needs none
# --------------------------------------------------------------------------------------------------
def phonons_from_area(mtrap, label='x1'):
    _, psd = mtrap.all_position_power_spectra(QuantumLinearTheoryMethod.NUMERICAL_HYBRIDISATION, zpf_scaled=True)
    return calculate_phonons_and_temperatures_from_PSD(mtrap, psd[label], label, zpf_scaled=True)[0]


def phonons_of_steady_state(mtrap, label='x1'):
    """From the variance 2n + 1 of the position in units of the zero-point motion, as the area"""
    k = mode_index(mtrap, label)
    return (steady_state_covariance(mtrap)[2 * k, 2 * k] - 1) / 2


@pytest.fixture(scope='module')
def cooled_trap():
    """The cavity cools x to 2.7 phonons: lines at ±144 and ±170 kHz, 26 and 34 kHz wide"""
    return MultiTrap(num_traps=1, Cartesian_axes_per_trap=1, gas_kwargs={'P': 1e-6 * mbar},
                     cavity_kwargs={'Δ': -160 * kHz, 'κ': 60 * kHz}, trap_kwargs=[{'Γ_fbx': 0.0}])


def test_phonon_number_does_not_depend_on_the_order_of_the_grid(cooled_trap):
    coarse, fine = np.arange(0, 400, 5.0) * kHz, np.arange(130, 185, 0.1) * kHz
    assert phonons_of_steady_state(cooled_trap) == pytest.approx(2.715, rel=1e-3)
    for ω_range in (np.arange(0, 400, 0.1) * kHz, np.arange(0, 400, 0.1)[::-1] * kHz, np.concatenate([coarse, fine])):
        cooled_trap.ω_range = ω_range
        assert phonons_from_area(cooled_trap) == pytest.approx(phonons_of_steady_state(cooled_trap), rel=0.02)
        # an optical spectrum: the area of a function that is linear in ω is exact on any grid
        assert calculate_area(cooled_trap, ω_range / Hz) == pytest.approx(np.max(ω_range / Hz)**2 / 2, rel=1e-9)


@pytest.mark.parametrize('ω_range, n', [
    (np.arange(0, 100, 0.1), -0.863),             # ends below the lines
    (np.arange(116.34, 196.34, 0.1), 2.253),      # cuts their wings
    (np.arange(-100, 400, 0.1), 1.405),           # holds one of the two sidebands
])
def test_grid_that_does_not_cover_the_lines_warns(cooled_trap, ω_range, n):
    cooled_trap.ω_range = ω_range * kHz
    with pytest.warns(LevisimWarning, match='ω_range does not cover the lines of x1, or its steps are too large'):
        assert phonons_from_area(cooled_trap) == pytest.approx(n, rel=0.01)


def test_missing_sideband_of_a_narrow_line_warns():
    """Lines 0.6 and 1 kHz wide have no wings at the ends of -100 to 400 kHz, and n is half of the true one"""
    mtrap = MultiTrap(num_traps=1, Cartesian_axes_per_trap=2, gas_kwargs={'P': 1e-2 * mbar}, cavity_kwargs={'Δ': -300 * kHz, 'κ': 60 * kHz},
                      trap_kwargs=[{'Γ_fbx': 0.0, 'Γ_fby': 0.0}], ω_range=np.arange(-100, 400, 0.05) * kHz)
    with pytest.warns(LevisimWarning, match='does not cover the lines of x1.* wrong by about 50%'):
        assert phonons_from_area(mtrap) == pytest.approx(phonons_of_steady_state(mtrap) / 2, rel=0.01)


def test_only_a_line_that_the_mode_takes_part_in_has_to_be_resolved():
    """The default grid resolves x1 and y1, but not z1, 4 Hz wide, whose line is not in their spectra"""
    mtrap = MultiTrap(num_traps=1, Cartesian_axes_per_trap=3)
    with warnings.catch_warnings():
        warnings.simplefilter('error', LevisimWarning)
        for label in ('x1', 'y1'):
            assert phonons_from_area(mtrap, label) == pytest.approx(phonons_of_steady_state(mtrap, label), rel=0.005)
    with pytest.warns(LevisimWarning, match='does not cover the lines of z1, or its steps are too large'):
        assert phonons_from_area(mtrap, 'z1') < 0.2 * phonons_of_steady_state(mtrap, 'z1')


def test_estimated_error_of_the_area_is_the_error_of_the_area():
    """FORTRAN_8x2 on its grid of 0.5 kHz: 16 modes with lines from 0.03 kHz, whose areas are 57 to 87 % too small"""
    mtrap = shelf.FORTRAN_8x2
    _, psd = mtrap.all_position_power_spectra(QuantumLinearTheoryMethod.NUMERICAL_HYBRIDISATION, zpf_scaled=True)
    for label in mtrap.labels:
        ratio = calculate_area(mtrap, psd[label]) / (phonons_of_steady_state(mtrap, label) + 1)
        assert estimate_area_error(mtrap, label) == pytest.approx(1 - ratio, abs=0.02)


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


def test_complex_trace_defaults_to_two_sided_and_warns_if_one_sided():
    """Complex traces default to two-sided (preserving f < 0 and Parseval) and warn on explicit one_sided=True."""
    from levisim.core.warnings import LevisimWarning

    dt, n_pts = 1e-6, 4096
    z = np.exp(-1j * 2 * np.pi * 100e3 * np.arange(n_pts) * dt)  # pure negative frequency
    tp = TracePair(Trace(z, 0.0, n_pts * dt, dt, 'a', '1', None, zero_mean=False))

    sde_default = SpectralDensityEstimate(tp, 'aa', num_segments=4, fit=False)
    assert sde_default.one_sided is False
    assert sde_default.area == pytest.approx(1.0, rel=1e-12, abs=0)

    with pytest.warns(LevisimWarning, match='negative frequencies'):
        sde_one = SpectralDensityEstimate(tp, 'aa', num_segments=4, one_sided=True, fit=False)
    assert sde_one.one_sided is True


def test_even_segment_nyquist_parseval_and_block_spectra_dc_nyquist():
    """Both SpectralDensityEstimate (one-sided even N) and block_spectra keep DC and Nyquist undoubled."""
    from levisim.analysis.spectral_estimates import block_spectra

    rng = np.random.default_rng(0)
    dt, n_pts, n_block = 1e-6, 4096, 256
    n = np.arange(n_pts)
    # Signal with strong DC (+3.0), Nyquist (+2.0 * (-1)^n), and broadband white noise
    x = 3.0 + 2.0 * ((-1.0) ** n) + rng.normal(0.0, 1.0, size=n_pts)
    true_ms = float(np.mean(x**2))

    # SpectralDensityEstimate one-sided even N obeys exact Parseval including Nyquist
    src = _MinimalSource({'x': x}, dt)
    est = SpectralDensityEstimate(src, 'xx', num_samples_per_segment=n_block, one_sided=True, keep_segments=True)
    assert est.freq_range[-1] == pytest.approx(1.0 / (2 * dt), rel=1e-12)
    assert est.area == pytest.approx(true_ms, rel=1e-12)
    np.testing.assert_allclose(np.mean(est.SDs_per_segment, axis=0), est.values, rtol=1e-12)

    # block_spectra (rectangular window) obeys exact Parseval including DC and Nyquist
    f, Gxx, _, _ = block_spectra(x, x, dt, n_block, window=None)
    df = f[1] - f[0]
    assert np.mean(Gxx.sum(axis=1) * df) == pytest.approx(true_ms, rel=1e-12)
    # Pure DC + Nyquist signal: DC power = 9.0, Nyquist power = 4.0
    x_dn = 3.0 + 2.0 * ((-1.0) ** n)
    _, G_dn, _, _ = block_spectra(x_dn, x_dn, dt, n_block, window=None)
    assert G_dn[:, 0].mean() * df == pytest.approx(9.0, rel=1e-12)
    assert G_dn[:, -1].mean() * df == pytest.approx(4.0, rel=1e-12)
