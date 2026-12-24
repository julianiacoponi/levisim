"""
Tests of the data/utility helpers used with Simulation and Experiment: filters, kick lists,
kick cross-checks, Trace time arrays and Experiment file loading
"""
import numpy as np
import pytest
import scipy.signal
from scipy.io import savemat

from levisim.core.utils import apply_filter, cross_check_kick_indices, generate_kick_list
from levisim.data.experiment import Experiment
from levisim.data.trace import Trace
from levisim.physics.kick import find_kicks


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


def test_trace_info_reports_sample_count_in_megasamples(capsys):
    """Trace.info prints num_samples in Megasamples (1,000 samples == 0.001000 Megasamples)."""
    rng = np.random.default_rng(seed=0)
    trace = Trace(rng.standard_normal(1_000), 0.0, 1e-3, 1e-6, 'x', 'm', None)
    _ = trace.info
    printed = capsys.readouterr().out
    assert 'num_samples' in printed and 'Megasamples' in printed
    line = next(l for l in printed.splitlines() if 'num_samples' in l)
    assert '0.001000' in line, line
