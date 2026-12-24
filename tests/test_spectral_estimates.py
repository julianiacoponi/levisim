"""
Unit tests of the windowed block spectra and the force-matrix fits of levisim.analysis.spectral_estimates
"""
import numpy as np
import pytest

from levisim.analysis.spectral_estimates import block_spectra, force_matrix_fit, principal_axis


Δt = 1e-6
N_BLOCK = 4096


@pytest.mark.parametrize('window', [None, 'blackmanharris', 'hann'])
def test_white_noise_level_does_not_depend_on_the_window(window):
    """White noise of variance σ² has the one-sided level 2σ²Δt, whatever the window"""
    rng = np.random.default_rng(1)
    σa, σb = 2.0, 0.5
    a = σa * rng.standard_normal(200 * N_BLOCK)
    b = σb * rng.standard_normal(200 * N_BLOCK)
    f, Gaa, Gbb, Gab = block_spectra(a, b, Δt, N_BLOCK, window=window, band=(1e4, 4e5))
    assert Gaa.shape == Gbb.shape == Gab.shape == (200, len(f))
    assert f.min() >= 1e4 and f.max() <= 4e5
    assert np.mean(Gaa) == pytest.approx(2 * σa**2 * Δt, rel=0.01)
    assert np.mean(Gbb) == pytest.approx(2 * σb**2 * Δt, rel=0.01)
    # independent traces: the averaged cross-spectrum is small against √(G_aa G_bb)
    assert abs(np.mean(Gab)) < 0.01 * np.sqrt(np.mean(Gaa) * np.mean(Gbb))


def test_cross_spectrum_of_a_trace_with_itself_is_its_PSD():
    rng = np.random.default_rng(2)
    a = rng.standard_normal(10 * N_BLOCK + 17)   # the incomplete last block is dropped
    _, Gaa, _, Gab = block_spectra(a, a, Δt, N_BLOCK)
    assert Gaa.shape[0] == 10
    np.testing.assert_allclose(Gab.real, Gaa, rtol=1e-12)
    np.testing.assert_allclose(Gab.imag, 0, atol=1e-12 * Gaa.max())


def test_cross_spectrum_ordering_is_a_conjugated():
    """G_ab = conj(FFT a)·FFT b: b delayed behind a gives a phase that grows with frequency"""
    rng = np.random.default_rng(3)
    a = rng.standard_normal(50 * N_BLOCK + 3)
    b = np.roll(a, 3)[:-3]                       # b(t) = a(t - 3Δt)
    a = a[:-3]
    f, _, _, Gab = block_spectra(a, b, Δt, N_BLOCK, window='hann', band=(1e4, 1e5))
    phase = np.angle(np.mean(Gab, axis=0))
    np.testing.assert_allclose(phase, -2 * np.pi * f * 3 * Δt, atol=0.05)


def susceptibility(Ω, Γ, ω):
    """Thesis/PRR 6 convention, d/dt -> -iω (mass 1)"""
    return 1 / (Ω**2 - ω**2 - 1j * ω * Γ)


@pytest.mark.parametrize('part', ['C', 'Q', 'R'])
def test_force_matrix_fit_recovers_the_force_matrix(part):
    """Noiseless spectra built from a known force matrix give it back exactly, by every route"""
    ω = 2 * np.pi * np.linspace(130e3, 170e3, 401)
    χx = susceptibility(2 * np.pi * 155e3, 2 * np.pi * 2.1e3, ω)
    χy = susceptibility(2 * np.pi * 145e3, 2 * np.pi * 2.5e3, ω)
    S_th, S_dir, ψ = 1.0, 2.0, np.deg2rad(30)
    F = S_th * np.eye(2) + S_dir * np.outer([np.cos(ψ), np.sin(ψ)], [np.cos(ψ), np.sin(ψ)])
    Gxx = 2 * np.abs(χx)**2 * F[0, 0]            # one-sided = 2 × two-sided
    Gyy = 2 * np.abs(χy)**2 * F[1, 1]
    Gxy = 2 * χx * np.conj(χy) * F[0, 1]
    Fxx, Fyy, Fxy = force_matrix_fit(Gxx, Gyy, Gxy, χx, χy, part=part)
    np.testing.assert_allclose([Fxx, Fyy, Fxy], [F[0, 0], F[1, 1], F[0, 1]], rtol=1e-12)
    ψ_fit, S_dir_fit, S_th_fit = principal_axis(Fxx, Fyy, Fxy)
    np.testing.assert_allclose([ψ_fit, S_dir_fit, S_th_fit], [ψ, S_dir, S_th], rtol=1e-12)


def test_cross_term_is_fitted_with_inverse_variance_weights():
    """
    The co-spectrum scatters in proportion to |χx χy|: an error of one standard deviation in one bin moves F_xy
    by an amount ∝ cos θ, θ = arg(χx χy*), whether the bin is on a peak or in a wing
    """
    ω = 2 * np.pi * np.linspace(130e3, 170e3, 401)
    χx = susceptibility(2 * np.pi * 155e3, 2 * np.pi * 2e3, ω)
    χy = susceptibility(2 * np.pi * 145e3, 2 * np.pi * 2e3, ω)

    def influence(k):
        G = np.zeros(len(ω), dtype=complex)
        G[k] = abs(χx[k] * χy[k])
        return force_matrix_fit(np.abs(χx)**2, np.abs(χy)**2, G, χx, χy, part='C')[2]

    cosθ = np.cos(np.angle(χx * np.conj(χy)))
    assert influence(10) / influence(250) == pytest.approx(cosθ[10] / cosθ[250], rel=1e-9)


def test_force_matrix_fit_rejects_an_unknown_part():
    with pytest.raises(ValueError):
        force_matrix_fit(np.ones(3), np.ones(3), np.ones(3), np.ones(3), np.ones(3), part='X')
