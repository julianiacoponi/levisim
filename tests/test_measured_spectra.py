"""
Unit tests of levisim.analysis.measured_spectra: text loading, the spectra container, Lorentzian fits and the
force matrix in thermal units, on synthetic spectra built from the model
"""
import re
import warnings
from pathlib import Path

import numpy as np
import pytest

from levisim.analysis import principal_axis
from levisim.analysis.measured_spectra import (
    MeasuredSpectra, fit_lorentzian_psd, force_matrix_in_thermal_units, interpolate_spectrum, load_spectra,
    lorentzian_psd, rank_one_cross_scale, read_text_array, susceptibility,
)
from levisim.core.warnings import LevisimWarning


REPO_ROOT = Path(__file__).resolve().parents[1]

f = np.arange(120e3, 170e3, 100.0)                     # 100 Hz bins, as stored by a spectrum analyser
Ωx, Γx = 2 * np.pi * 138e3, 2 * np.pi * 2.3e3
Ωy, Γy = 2 * np.pi * 151e3, 2 * np.pi * 2.0e3
χx, χy = susceptibility(f, Ωx, Γx), susceptibility(f, Ωy, Γy)
GAIN_X, GAIN_Y, GAIN_XY = 3e-6, 1e-6, 0.7              # detection gains; the cross channel has its own unit
FLOOR_X, FLOOR_Y = 1e-26, 3e-27


def force_matrix(β, ψ):
    """Isotropic thermal force (unit) plus a directed force β² along ψ"""
    n = np.array([np.cos(ψ), np.sin(ψ)])
    return np.eye(2) + β**2 * np.outer(n, n)


def measured(F):
    """One-sided PSDs, with gains and floors, and the cross-spectrum in its own unit, for a force matrix F"""
    Gxx = GAIN_X * 2 * np.abs(χx)**2 * F[0, 0] + FLOOR_X
    Gyy = GAIN_Y * 2 * np.abs(χy)**2 * F[1, 1] + FLOOR_Y
    Gxy = GAIN_XY * np.sqrt(GAIN_X * GAIN_Y) * 2 * χx * np.conj(χy) * F[0, 1]
    return Gxx, Gyy, Gxy


# ---------------------------------------------------------------------------------------------------
# loading and the container
# ---------------------------------------------------------------------------------------------------

def test_read_text_array_columns_rows_and_trailing_commas(tmp_path):
    (tmp_path / 'column.txt').write_text('# kHz\n0.0\n0.1\n\n0.2\n')
    (tmp_path / 'rows.txt').write_text('1,2,3,\n4,5,6,\n')
    (tmp_path / 'spaces.txt').write_text('1 2\t3\n')
    (tmp_path / 'ragged.txt').write_text('1,2\n3\n')
    np.testing.assert_allclose(read_text_array(tmp_path / 'column.txt', scale=1e3), [0, 100, 200])
    np.testing.assert_array_equal(read_text_array(tmp_path / 'rows.txt'), [[1, 2, 3], [4, 5, 6]])
    np.testing.assert_array_equal(read_text_array(tmp_path / 'rows.txt', delimiter=','), [[1, 2, 3], [4, 5, 6]])
    np.testing.assert_array_equal(read_text_array(tmp_path / 'spaces.txt'), [1, 2, 3])
    with pytest.raises(ValueError):
        read_text_array(tmp_path / 'ragged.txt')


def test_load_spectra_from_one_file_per_spectrum_or_one_row_per_spectrum(tmp_path):
    np.savetxt(tmp_path / 'f.txt', [1.0, 2.0, 3.0])
    for i in range(2):
        np.savetxt(tmp_path / f'G{i}.txt', [i, i + 1, i + 2])
    (tmp_path / 'rows.txt').write_text('0,1,2,\n1,2,3,\n')
    f_, G = load_spectra(tmp_path / 'f.txt', [tmp_path / f'G{i}.txt' for i in range(2)], frequency_scale=1e3)
    np.testing.assert_allclose(f_, [1e3, 2e3, 3e3])
    _, G_rows = load_spectra([1.0, 2.0, 3.0], tmp_path / 'rows.txt', spectrum_scale=2)
    np.testing.assert_array_equal(G, [[0, 1, 2], [1, 2, 3]])
    np.testing.assert_array_equal(G_rows, 2 * G)
    with pytest.raises(ValueError):
        load_spectra([1.0, 2.0], tmp_path / 'rows.txt')


def test_scale_of_spectra_read_from_a_list_of_files(tmp_path):
    for i in range(2):
        np.savetxt(tmp_path / f'G{i}.txt', [i + 1.0, i + 2.0])
    _, G = load_spectra([1.0, 2.0], [tmp_path / f'G{i}.txt' for i in range(2)], spectrum_scale=1e-24)
    np.testing.assert_allclose(G, [[1e-24, 2e-24], [2e-24, 3e-24]], rtol=1e-12)


def test_interpolate_spectrum_is_linear_and_refuses_to_extrapolate():
    G = np.array([3 * f + 1, -f + 2j * f])            # two rows, one of them complex
    f_new = np.linspace(121e3, 160e3, 7)
    np.testing.assert_allclose(interpolate_spectrum(f, G, f_new), [3 * f_new + 1, -f_new + 2j * f_new])
    with pytest.raises(ValueError):
        interpolate_spectrum(f, G, [100e3])


def test_band_keeps_edges_stored_with_rounding_errors_and_interpolated_moves_every_spectrum():
    f_stored = np.float32(f / 1e3).astype(float) * 1e3   # e.g. a kHz axis saved in single precision
    spectra = MeasuredSpectra(f_stored, np.ones((2, len(f))), np.ones((2, len(f))), np.ones(len(f)) * 1j,
                              labels=['a', 'b'], angles=np.array([10.0, 20.0]))
    banded = spectra.band(130e3, 140e3)
    assert len(banded.f) == 101
    assert banded.Gxx.shape == (2, 101) and banded.Gxy.shape == (101,)
    assert banded.labels == ['a', 'b']
    moved = spectra.interpolated(f[10:20] + 50)
    assert moved.Gyy.shape == (2, 10) and np.iscomplexobj(moved.Gxy)
    with pytest.raises(ValueError):
        MeasuredSpectra(f, np.ones(3), np.ones(len(f)))


# ---------------------------------------------------------------------------------------------------
# Lorentzian fits
# ---------------------------------------------------------------------------------------------------

def test_lorentzian_fit_of_a_noiseless_peak_is_exact():
    truth = (Ωx, Γx, 4.2, 1e-23)
    band = (f > 128e3) & (f < 148e3)
    fit = fit_lorentzian_psd(f[band], lorentzian_psd(f[band], *truth))
    np.testing.assert_allclose(fit, truth, rtol=1e-6)


def test_lorentzian_fit_of_an_averaged_noisy_peak():
    """A PSD averaged over 200 periodograms scatters by 1/√200 ≈ 7% per bin"""
    rng = np.random.default_rng(4)
    G = lorentzian_psd(f, Ωy, Γy, 1.0, 2e-23) * rng.gamma(200, 1 / 200, size=len(f))
    Ω, Γ, amplitude, floor = fit_lorentzian_psd(f, G)
    assert Ω == pytest.approx(Ωy, rel=1e-3)
    assert Γ == pytest.approx(Γy, rel=0.05)
    assert amplitude == pytest.approx(1.0, rel=0.05)
    assert floor == pytest.approx(2e-23, rel=0.1, abs=0)
    with pytest.raises(ValueError):
        fit_lorentzian_psd(f, G, Ω=Ωy, fix_shape=True)


@pytest.mark.parametrize('n', [10, 40])
def test_lorentzian_fit_is_unbiased_for_few_averages(n):
    """Weights 1/G alone, without the second pass, make the amplitude and the floor (n - 2)/n of the truth: 20 % low at n = 10"""
    rng, truth = np.random.default_rng(4), np.array([1.0, 2e-23])
    G = lorentzian_psd(f, Ωy, Γy, *truth)
    fits = np.array([
        fit_lorentzian_psd(f, G * rng.gamma(n, 1 / n, size=len(f)), Ωy, Γy, fix_shape=True)[2:] for _ in range(60)
    ])
    standard_error = np.std(fits, axis=0, ddof=1) / np.sqrt(60) / truth
    assert np.all(standard_error < 0.012)
    assert np.all(np.abs(np.mean(fits, axis=0) / truth - 1) < 5 * standard_error)


def test_susceptibility_convention_matches_force_matrix_fit():
    ω = 2 * np.pi * f
    np.testing.assert_allclose(susceptibility(f, Ωx, Γx, m=2.0), 1 / (2.0 * (Ωx**2 - ω**2 - 1j * ω * Γx)))
    np.testing.assert_allclose(lorentzian_psd(f, Ωx, Γx, 1.0, 0.0), 2 * np.abs(χx)**2)


# ---------------------------------------------------------------------------------------------------
# the force matrix in thermal units
# ---------------------------------------------------------------------------------------------------

ψ_SET = np.deg2rad([5, 25, 45, 70, 88, -10, -40, -80])


def synthetic_sweep(part):
    β = 1.5
    on = [measured(force_matrix(β, ψ)) for ψ in ψ_SET]
    Gxx, Gyy, Gxy = (np.array(G) for G in zip(*on))
    if part == 'C':
        Gxy = Gxy.real                                   # only the co-spectrum was recorded
    off = MeasuredSpectra(f, *measured(np.eye(2))[:2])
    return MeasuredSpectra(f, Gxx, Gyy, Gxy, angles=np.rad2deg(ψ_SET)), off, β


@pytest.mark.parametrize('part', ['C', 'R'])
def test_thermal_units_and_rank_one_calibration_recover_the_direction(part):
    on, off, β = synthetic_sweep(part)
    Fxx, Fyy, Fxy, (fit_x, fit_y) = force_matrix_in_thermal_units(
        on, off, x_band=(128e3, 148e3), y_band=(141e3, 161e3), part=part)
    assert fit_x[0] == pytest.approx(Ωx, rel=1e-6) and fit_y[1] == pytest.approx(Γy, rel=1e-5)
    np.testing.assert_allclose(Fxx, 1 + β**2 * np.cos(ψ_SET)**2, rtol=1e-5)
    np.testing.assert_allclose(Fyy, 1 + β**2 * np.sin(ψ_SET)**2, rtol=1e-5)

    k = rank_one_cross_scale(Fxx, Fyy, Fxy)
    assert k == pytest.approx(GAIN_XY, rel=1e-4)       # the cross channel's own unit
    ψ, S_dir, S_th = principal_axis(Fxx, Fyy, Fxy / k)
    np.testing.assert_allclose(ψ, ψ_SET, atol=1e-4)     # both quadrants
    np.testing.assert_allclose(S_dir, β**2, rtol=1e-4)
    np.testing.assert_allclose(S_th, 1, rtol=1e-4)


def test_one_setting_and_free_shapes_give_floats():
    on, off, β = synthetic_sweep('C')
    single = MeasuredSpectra(f, on.Gxx[2], on.Gyy[2], on.Gxy[2])
    Fxx, Fyy, Fxy, _ = force_matrix_in_thermal_units(single, off, (128e3, 148e3), (141e3, 161e3),
                                                      xy_band=(125e3, 165e3), fix_shape=False)
    assert np.ndim(Fxx) == np.ndim(Fxy) == 0
    assert Fxx == pytest.approx(1 + β**2 / 2, rel=1e-5)
    assert Fxy / GAIN_XY == pytest.approx(β**2 / 2, rel=1e-4)
    no_cross = MeasuredSpectra(f, on.Gxx, on.Gyy)
    assert force_matrix_in_thermal_units(no_cross, off, (128e3, 148e3), (141e3, 161e3))[2] is None


def averaged_over_segments(G, num_segments):
    """The mean periodogram (no window) of the segments of a trace with the spectrum G: its autocorrelation times 1 - |τ|/T"""
    R = np.fft.irfft(G)
    τ = np.minimum(np.arange(len(R)), len(R) - np.arange(len(R))) * num_segments / len(R)
    return np.fft.rfft(R * np.maximum(1 - τ, 0))[::num_segments]


@pytest.mark.parametrize('num_segments, resolved', [(32, True), (64, False)])
def test_finite_segments_broaden_the_lines_and_reduce_the_cross_element(num_segments, resolved):
    """Bins of 488 and 977 Hz: Γfit = Γ + 2/T, F_xx and F_yy unchanged, F_xy low by √(ΓxΓy/(Γfit,x Γfit,y))"""
    T = 2**16 * 1e-6 / num_segments
    f_run = np.fft.rfftfreq(2**16, 1e-6)
    χx, χy = susceptibility(f_run, Ωx, Γx), susceptibility(f_run, Ωy, Γy)
    F = force_matrix(np.sqrt(2.385), np.deg2rad(-37))
    Gxx, Gyy, Gxy = (
        averaged_over_segments(G, num_segments) for G in (2 * np.abs(χx)**2, 2 * np.abs(χy)**2, 2 * χx * np.conj(χy))
    )
    bins = f_run[::num_segments]
    off = MeasuredSpectra(bins, Gxx.real, Gyy.real)
    on = MeasuredSpectra(bins, Gxx.real * F[0, 0], Gyy.real * F[1, 1], Gxy * F[0, 1])
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter('always')
        Fxx, Fyy, Fxy, (fit_x, fit_y) = force_matrix_in_thermal_units(
            on, off, (126e3, 144.5e3), (144.5e3, 163e3), xy_band=(126e3, 163e3))
    assert (fit_x[1], fit_y[1]) == pytest.approx((Γx + 2 / T, Γy + 2 / T), rel=0.006)
    assert (Fxx, Fyy) == pytest.approx((F[0, 0], F[1, 1]), rel=1e-6)
    assert Fxy / F[0, 1] == pytest.approx(np.sqrt(Γx * Γy / (fit_x[1] * fit_y[1])), rel=0.005)
    if resolved:
        assert not caught
    else:
        assert [(w.category, w.filename) for w in caught] == 2 * [(LevisimWarning, __file__)]
        assert 'line of x is only 2.7 frequency bins wide' in str(caught[0].message)
        assert 'line of y is only 2.4 frequency bins wide' in str(caught[1].message)


def test_rank_one_cross_scale_needs_a_directed_force_in_both_axes():
    assert rank_one_cross_scale([2.0, 1.5], [3.0, 1.5], [-2.8, 1.0]) == pytest.approx(
        (2.8**2 + 1) / (2.8 * np.sqrt(2) + 0.5))
    with pytest.raises(ValueError):
        rank_one_cross_scale([1.0, 2.0], [1.0, 1.0], [0.1, 0.1])


@pytest.mark.skipif(not (REPO_ROOT / 'docs').is_dir(), reason='docs/ not present (e.g. sdist/wheel run)')
def test_measured_spectra_guide_snippets_run(tmp_path, monkeypatch):
    """The code blocks of docs/guide/measured_spectra.md run in order and recover the angles they set"""
    monkeypatch.chdir(tmp_path)
    text = (REPO_ROOT / 'docs' / 'guide' / 'measured_spectra.md').read_text(encoding='utf-8')
    namespace = {}
    for block in re.findall(r'```python\n(.*?)```', text, flags=re.DOTALL):
        exec(compile(block, 'measured_spectra.md', 'exec'), namespace)
    np.testing.assert_allclose(np.rad2deg(namespace['ψ']), namespace['spectra'].angles, atol=0.5)


@pytest.mark.parametrize('part', ['C', 'Q', 'R'])
def test_force_matrix_fix_shape_false_uses_fitted_on_susceptibilities(part):
    """When fix_shape=False with a shifted on-spectrum peak, Fxy uses the fitted (Ω_on, Γ_on) susceptibilities."""
    f_fine = np.arange(120e3, 170e3, 10.0)
    Wx_off, Gx = 2 * np.pi * 138e3, 2 * np.pi * 0.05e3
    Wy_off, Gy = 2 * np.pi * 151e3, 2 * np.pi * 0.05e3
    Wx_on = 2 * np.pi * 140e3  # +2 kHz optical spring shift on x
    χx_off, χy_off = susceptibility(f_fine, Wx_off, Gx), susceptibility(f_fine, Wy_off, Gy)
    χx_on, χy_on = susceptibility(f_fine, Wx_on, Gx), susceptibility(f_fine, Wy_off, Gy)
    F_true = force_matrix(1.5, np.pi / 4)
    off = MeasuredSpectra(f_fine, 2 * np.abs(χx_off)**2, 2 * np.abs(χy_off)**2)
    on = MeasuredSpectra(
        f_fine,
        2 * np.abs(χx_on)**2 * F_true[0, 0],
        2 * np.abs(χy_on)**2 * F_true[1, 1],
        2 * χx_on * np.conj(χy_on) * F_true[0, 1],
    )
    Fxx, Fyy, Fxy, _ = force_matrix_in_thermal_units(
        on, off, (133e3, 145e3), (146e3, 156e3), xy_band=(137e3, 152e3), fix_shape=False, part=part,
    )
    assert Fxx == pytest.approx(F_true[0, 0], rel=1e-5)
    assert Fyy == pytest.approx(F_true[1, 1], rel=1e-5)
    assert Fxy == pytest.approx(F_true[0, 1], rel=1e-5)
