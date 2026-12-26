"""
Tests of the data/utility helpers used with Simulation and Experiment: filters, kick lists,
kick cross-checks, time slices, Trace time arrays and Experiment file loading
"""
import warnings

import numpy as np
import pytest
import scipy.signal
from scipy.io import savemat

from levisim.analysis.spectral_density_estimate import SpectralDensityEstimate
from levisim.core.units import nm, μs
from levisim.core.utils import apply_filter, calculate_contrast, cross_check_kick_indices, generate_kick_list, time_slice
from levisim.core.warnings import LevisimWarning
from levisim.data.experiment import Experiment
from levisim.data.trace import Trace
from levisim.physics.kick import find_kicks
from levisim.physics.trap import Trap


def test_sos_filter_matches_transfer_function_filtfilt():
    rng = np.random.default_rng(0)
    fs = 1e6
    signal = rng.standard_normal(200_000)
    nyq = fs / 2
    for filter_type, bandwidth in (('butter', 20e3), ('iirpeak', 5e3)):
        new = apply_filter(signal, nyq, 150e3, filter_type, bandwidth, plot=False)
        if filter_type == 'butter':
            b, a = scipy.signal.butter(5, [(150e3 - bandwidth/2)/nyq, (150e3 + bandwidth/2)/nyq], btype='band')
        else:
            b, a = scipy.signal.iirpeak(150e3, 150e3 / bandwidth, fs=fs)
        old = scipy.signal.filtfilt(b, a, signal)
        interior = slice(5_000, -5_000)
        rel = np.max(np.abs(new[interior] - old[interior])) / np.max(np.abs(old[interior]))
        assert rel < 1e-8


@pytest.mark.parametrize('f_Nyq, bandwidth', [(500e3, 40e3), (5e6, 10e3)])
@pytest.mark.parametrize('filter_type', ['butter', 'iirpeak'])
def test_filter_plot_shows_one_pass_and_the_filter_as_applied(filter_type, f_Nyq, bandwidth, monkeypatch):
    """One pass is the closed form of the filter; forwards and backwards it has twice the gain in dB and no phase"""
    plt = pytest.importorskip('matplotlib.pyplot')
    monkeypatch.setattr(plt, 'show', lambda: None)
    centre = 100e3
    f_tone = centre + 0.4 * bandwidth
    tone = np.sin(np.pi * f_tone / f_Nyq * np.arange(100_000))
    filtered = apply_filter(tone, f_Nyq, centre, filter_type, bandwidth, plot=True)
    gain, phase = ([line.get_ydata() for line in ax.lines] for ax in plt.gcf().axes)
    f = plt.gcf().axes[0].lines[0].get_xdata()
    plt.close('all')

    # t is the frequency of the low-pass prototype, -1 and 1 at the edges of the band
    ω, ω0, Δω = np.pi * f / f_Nyq, np.pi * centre / f_Nyq, np.pi * bandwidth / f_Nyq
    cos_centre = np.cos(ω0) / np.cos(Δω / 2) if filter_type == 'butter' else np.cos(ω0)
    t = (cos_centre - np.cos(ω)) / (np.tan(Δω / 2) * np.sin(ω))
    h = 1 / (1 + 1j * t)
    if filter_type == 'butter':
        golden = (1 + np.sqrt(5)) / 2
        h = h / ((1 - t**2 + 1j * t * golden) * (1 - t**2 + 1j * t / golden))
    visible = np.abs(h)**2 > 1.1e-5
    np.testing.assert_allclose(gain[0][visible], 20 * np.log10(np.abs(h[visible])), atol=1e-3)
    np.testing.assert_allclose(gain[1][visible], 40 * np.log10(np.abs(h[visible])), atol=1e-3)
    turned = np.degrees(np.unwrap(np.angle(h)))
    np.testing.assert_allclose(phase[0] - phase[0][0], turned - turned[0], atol=1e-2)
    np.testing.assert_allclose(phase[1], 0, atol=1e-9)
    # the gain that the filter has given to a tone in the band
    middle = slice(40_000, 60_000)
    assert 20 * np.log10(np.std(filtered[middle]) / np.std(tone[middle])) == pytest.approx(np.interp(f_tone, f, gain[1]), abs=0.02)


def test_time_slice_starts_at_the_sample_asked_for():
    """13e-6 // 1e-6 is 12: multiples of a decimal Δt are not exact in floating point"""
    samples = np.arange(10_000)
    for Δt in (1e-6, 1e-7, 1e-8):
        slices = [time_slice(samples, n * Δt, (n + 50) * Δt, Δt) for n in range(1, 5000)]
        assert all((s[0], s[-1], len(s)) == (n, n + 49, 50) for n, s in enumerate(slices, start=1))
    assert time_slice(samples, 13e-6, 9e-3, 1e-6)[[0, -1]].tolist() == [13, 8999]
    # a time between two samples is taken to the one before
    assert time_slice(samples, 2.5e-6, 7.9e-6, 1e-6).tolist() == [2, 3, 4, 5, 6]


def test_contrast_of_16_bit_counts():
    """The squares of counts beyond ±181 overflow 16 bits"""
    counts = np.random.default_rng(2).integers(-1000, 1001, size=10_000).astype(np.int16)
    expected = 1000 / np.sqrt(np.mean(counts.astype(float)**2))
    assert calculate_contrast(counts) == pytest.approx(expected, rel=1e-12, abs=0)
    assert Trace(counts, 0, 1, 1e-4, 'kick', 'counts', None).contrast == pytest.approx(expected, rel=1e-12, abs=0)
    assert calculate_contrast(1j * counts) == pytest.approx(expected, rel=1e-12, abs=0)


def test_generate_kick_list_broadcasts_scalars():
    kicks = generate_kick_list(num_kicks=3, starts=[0.0, 1e-3, 2e-3], durations=1e-7, strengths=np.float64(5), angles=0)
    assert [k.start for k in kicks] == [0.0, 1e-3, 2e-3]
    assert all(k.duration == 1e-7 and k.K == 5 and k.θ == 0 for k in kicks)
    with pytest.raises(ValueError):
        generate_kick_list(num_kicks=2, starts=[0.0], durations=1e-7, strengths=1, angles=0)
    assert generate_kick_list() == []


def test_cross_check_kick_indices():
    assert list(cross_check_kick_indices([100, 500, 900], [98, 503, 400], tolerance=5)) == [100, 500]


def kick_monitor(pulses, noise=0.0):
    """A monitor trace of 1000 samples of 1 μs on a baseline of 1.3 V, with the pulses added; mean-free, as measured ones"""
    values = 1.3 + noise * np.random.default_rng(4).standard_normal(1000)
    for pulse in pulses:
        values += pulse
    return Trace(values, 0.0, 1e-3, 1e-6, 'kick', 'V', None)


def rectangle(start, length, height):
    return np.where((np.arange(1000) >= start) & (np.arange(1000) < start + length), height, 0.0)


@pytest.mark.parametrize('length', [1, 3, 10, 60])
def test_find_kicks_finds_every_kick_once(length, levisim_warnings):
    """
    Three kicks of any length, the middle one negative: both methods return each kick once, at its
    first sample and at the sample before it
    """
    trace = kick_monitor([rectangle(200, length, 30.0), rectangle(500, length, -20.0), rectangle(800, length, 10.0)])
    times, times_2, voltages = find_kicks(trace, 3, plot=False)
    np.testing.assert_allclose(times, [200e-6, 500e-6, 800e-6], rtol=1e-12)
    np.testing.assert_allclose(times_2, [199e-6, 499e-6, 799e-6], rtol=1e-12)
    np.testing.assert_allclose(voltages, trace.values[[200, 500, 800]], rtol=0)
    assert not levisim_warnings


def test_find_kicks_in_noise_and_on_smooth_pulses(levisim_warnings):
    """Noise of 5 % of the smallest kick; a Gaussian pulse is steepest one standard deviation before its top"""
    trace = kick_monitor([rectangle(0, 40, 25.0), rectangle(300, 40, -20.0),
                          30 * np.exp(-(np.arange(1000) - 700)**2 / (2 * 20**2))], noise=1.0)
    times, times_2, _ = find_kicks(trace, 3, plot=False, tolerance=20)
    assert 0 <= times[0] < 40e-6 and 300e-6 <= times[1] < 340e-6 and times[2] == pytest.approx(700e-6, abs=10e-6)
    np.testing.assert_allclose(times_2[:2], [0, 299e-6], rtol=1e-12)
    assert 660e-6 < times_2[2] < 700e-6
    assert not levisim_warnings


def test_find_kicks_warns_when_the_trace_holds_fewer_kicks(levisim_warnings):
    times, times_2, voltages = find_kicks(kick_monitor([rectangle(200, 5, 30.0)]), 2, plot=False)
    assert len(times) == len(times_2) == len(voltages) == 1
    assert len(levisim_warnings) == 1 and 'only 1 of 2 kicks' in levisim_warnings[0]


def test_trace_time_array_matches_values():
    trace = Trace(np.zeros(1000), 0.0, 1e-3, 1e-6, 'x', 'm', None)
    assert len(trace.time_array) == trace.num_samples
    assert trace.time_array[1] == pytest.approx(1e-6, rel=1e-12, abs=0)


def test_experiment_loads_mat_and_bin(tmp_path):
    rng = np.random.default_rng(1)
    n = 4096
    channels = {c: rng.standard_normal((n, 1)) for c in 'ABD'}
    mat = tmp_path / 'run.mat'
    savemat(mat, {'Length': np.array([[n]]), 'Tinterval': np.array([[1e-6]]), **channels})
    exp = Experiment(str(mat))
    assert set(exp.traces) == {'x', 'y', 'kick'}
    assert np.allclose(exp.traces['x'].values + exp.traces['x'].mean, channels['B'][:, 0])

    data = rng.integers(-1000, 1000, size=4 * n, dtype=np.int16)
    binfile = tmp_path / 'run.bin'
    data.tofile(binfile)
    (tmp_path / 'streaming_parameter.log').write_text('x;1000000;4;0;0\n')
    exp = Experiment(str(binfile))
    assert exp.num_samples == n
    assert np.array_equal(exp.traces['kick'].values, data[3::4])
    with pytest.raises(ValueError):
        Experiment(str(tmp_path / 'run.txt'))
    with pytest.raises(TypeError, match=r"unexpected keyword argument\(s\): \['volts_per_counts'\]"):
        Experiment(str(binfile), volts_per_counts=2/32767)


def write_recording(path, volts, Δt, volts_per_count):
    """The traces x and y [V] in the default channels of a .mat file, or as 16-bit counts in those of a .bin file with 4 channels"""
    num_samples = len(volts['x'])
    if path.suffix == '.mat':
        channels = {'B': volts['x'], 'A': volts['y'], 'D': np.zeros(num_samples)}
        savemat(path, {
            'Length': np.array([[num_samples]]), 'Tinterval': np.array([[Δt]]),
            **{channel: values[:, None] for channel, values in channels.items()},
        })
    else:
        data = np.zeros((num_samples, 4), dtype=np.int16)
        data[:, 0], data[:, 1] = (np.round(volts[axis] / volts_per_count) for axis in 'xy')
        data.tofile(path)
        (path.parent / 'streaming_parameter.log').write_text(f'x;{1/Δt:.0f};4;0;0\n')


@pytest.mark.parametrize('kind', ['mat', 'bin'])
def test_calibrated_recording_gives_the_motion_back(tmp_path, kind):
    """150 nm at 120 kHz in x and 80 nm at 90 kHz in y, recorded in volts (or counts), come back in metres and hertz"""
    num_samples, Δt, V_per_m, volts_per_count = 20_000, 0.5 * μs, {'x': 2e6, 'y': 5e6}, 2 / 32767
    t = np.arange(num_samples) * Δt
    motion = {'x': 150 * nm * np.cos(2 * np.pi * 120e3 * t), 'y': 80 * nm * np.cos(2 * np.pi * 90e3 * t)}
    path = tmp_path / f'run.{kind}'
    write_recording(path, {axis: V_per_m[axis] * motion[axis] for axis in 'xy'}, Δt, volts_per_count)

    with warnings.catch_warnings():
        warnings.simplefilter('error', LevisimWarning)
        run = Experiment(str(path), V_per_m_calibrations_dict=V_per_m, volts_per_count=volts_per_count, trap=Trap())
    assert run.Δt == pytest.approx(Δt, rel=1e-12, abs=0) and run.num_samples == num_samples
    for axis, f0 in (('x', 120e3), ('y', 90e3)):
        assert run.traces[axis].units == 'm'
        # 16 bits of ±2 V are 30 pm in x and 12 pm in y
        np.testing.assert_allclose(run.traces[axis].values, motion[axis], atol=40e-12 if kind == 'bin' else 1e-20)
        spectrum = SpectralDensityEstimate(run, 2 * axis, num_segments=1, fit=False)
        assert spectrum.Ω == pytest.approx(2 * np.pi * f0, rel=1e-9)
        assert spectrum.area == pytest.approx(np.var(motion[axis]), rel=1e-3, abs=0)


def test_binary_file_holds_counts_until_their_volts_are_given(tmp_path):
    t = np.arange(4000) * 1e-6
    volts = {'x': 1.2 * np.cos(2 * np.pi * 120e3 * t), 'y': 0.3 * np.cos(2 * np.pi * 90e3 * t)}
    path = tmp_path / 'run.bin'
    write_recording(path, volts, 1e-6, 2 / 32767)

    counts = Experiment(str(path))
    assert counts.traces['x'].units == counts.traces['kick'].units == 'counts'
    assert np.max(counts.traces['x'].values) == pytest.approx(1.2 / 2 * 32767, rel=1e-3)
    in_volts = Experiment(str(path), volts_per_count=2 / 32767)
    assert in_volts.traces['x'].units == 'V'
    np.testing.assert_allclose(in_volts.traces['x'].values, volts['x'], atol=2 / 32767)

    with pytest.warns(LevisimWarning, match='counts, not volts') as record:
        run = Experiment(str(path), V_per_m_calibrations_dict={'x': 1.5e6 / (2 / 32767)})
    assert [w.filename for w in record] == [__file__]
    # right for a calibration in counts/m
    np.testing.assert_allclose(run.traces['x'].values, volts['x'] / 1.5e6, atol=1e-10)


def test_temperature_with_the_mass_of_an_assumed_bead_warns(tmp_path):
    t = np.arange(4000) * 1e-6
    path = tmp_path / 'run.mat'
    write_recording(path, {'x': np.cos(2 * np.pi * 120e3 * t), 'y': 0 * t}, 1e-6, None)
    assumed = SpectralDensityEstimate(Experiment(str(path), V_per_m_calibrations_dict={'x': 1e6}), 'xx', num_segments=4, fit=False)
    given = SpectralDensityEstimate(Experiment(str(path), V_per_m_calibrations_dict={'x': 1e6}, trap=Trap()), 'xx', num_segments=4, fit=False)
    with pytest.warns(LevisimWarning, match='mass of the default bead') as record:
        temperature = assumed.temperature_via_area
    assert [w.filename for w in record] == [__file__]
    with warnings.catch_warnings():
        warnings.simplefilter('error', LevisimWarning)
        assert given.temperature_via_area == temperature


def test_trace_info_reports_sample_count_in_megasamples(capsys):
    """Trace.info prints num_samples in Megasamples (1,000 samples == 0.001000 Megasamples)."""
    rng = np.random.default_rng(seed=0)
    trace = Trace(rng.standard_normal(1_000), 0.0, 1e-3, 1e-6, 'x', 'm', None)
    _ = trace.info
    printed = capsys.readouterr().out
    assert 'num_samples' in printed and 'Megasamples' in printed
    line = next(l for l in printed.splitlines() if 'num_samples' in l)
    assert '0.001000' in line, line
