r"""
Windowed block spectra of a pair of traces, and the force-matrix fits of a directional noise bath

Functional companions to SpectralDensityEstimate, written for the analysis of directional stochastic
forces (Gosling et al., PRR 6, 013129, 2024):

- block_spectra: the one-shot, one-sided PSDs and CSD of every block of a pair of traces, windowed and
  cut to a frequency band. Keeping each block (instead of only their average) gives the scatter of the
  estimates, i.e. their variance, as well as their mean.
- force_matrix_fit: the 2x2 in-plane force spectrum S_th·I + S_dir·n nᵀ estimated from block-averaged
  spectra over a band, with the cross term fitted from the co-spectrum (the method of the paper), from
  the quadrature spectrum, or from both combined.
- principal_axis: the direction and the directed and isotropic strengths of a force matrix.

Conventions. FFTs are numpy's, and the cross-spectrum is conj(FFT[a])·FFT[b], the same ordering as
SpectralDensityEstimate. For real traces this is 〈a(ω) b*(ω)〉 in the Fourier convention d/dt → -iω,
in which a force F drives x(ω) = χ(ω) F(ω) with χ(ω) = 1/[m(Ω² - ω² - iωΓ)], so that
G_xy = χx χy* G_FxFy. The susceptibilities of SpectralDensityTheory are the complex conjugates of these:
pass np.conj(theory.χx(ω)) and np.conj(theory.χy(ω)). Co-spectra (real parts) are the same in both
conventions, and quadrature spectra (imaginary parts) change sign.
"""

import numpy as np

from levisim.analysis.spectral_density_estimate import SpectralDensityEstimate


__all__ = [
    'block_spectra',
    'force_matrix_fit',
    'principal_axis',
]


def block_spectra(a, b, Δt, num_samples_per_block, window='blackmanharris', band=None):
    """
    One-shot, one-sided spectra G_aa, G_bb and G_ab of each block of two simultaneous traces

    Args:
        a: real trace; trailing samples that do not fill a block are dropped
        b: real trace of the same length as ``a``
        Δt: sample spacing [s]
        num_samples_per_block: samples per block, so that the bin width is 1/(num_samples_per_block·Δt).
            It has to be well below the linewidth Γ/2π: a line is broadened by a block of finite length
            (see fit_lorentzian_psd in levisim.analysis.measured_spectra)
        window: None or 'rectangular' (no window), a scipy.signal.get_window spec (default: the
            four-term Blackman-Harris window, whose sidelobes are 92 dB down) or an array of length
            num_samples_per_block
        band: (f_min, f_max) [Hz] to keep, or None for every non-negative frequency

    Returns:
        f [Hz] and three arrays of shape (num_blocks, len(f)): G_aa, G_bb (real) and G_ab (complex), in
        [a][b]/Hz. Each is normalised as ``2Δt|FFT(w·u)|²/Σw²``, which for a rectangular window is the
        usual ``2Δt²|FFT u|²/T_block``, so that broadband levels do not depend on the window: white noise
        of variance σ² gives G = 2σ²Δt on average. Averaging over the first axis gives Bartlett's
        estimate.
    """
    a, b = np.asarray(a, dtype=float), np.asarray(b, dtype=float)
    if a.shape != b.shape or a.ndim != 1:
        raise ValueError('a and b must be one-dimensional traces of the same length')
    N = int(num_samples_per_block)
    num_blocks = len(a) // N
    if num_blocks < 1:
        raise ValueError(f'traces of {len(a)} samples are shorter than one block of {N}')

    # unit mean square, so that the normalisation below is 2Δt/N for every window
    w = np.ones(N) * SpectralDensityEstimate.make_window(window, N)
    f = np.fft.rfftfreq(N, d=Δt)
    keep = slice(None) if band is None else (f >= band[0]) & (f <= band[1])

    A = np.fft.rfft(a[:num_blocks * N].reshape(num_blocks, N) * w, axis=1)
    B = np.fft.rfft(b[:num_blocks * N].reshape(num_blocks, N) * w, axis=1)
    # Interior bins 0 < f < f_Nyq are doubled; DC (f = 0) and even-N Nyquist (f = f_Nyq) are
    # self-conjugate and have no negative-frequency partners, so they are NOT doubled.
    norm = np.full(len(f), 2 * Δt / np.sum(w**2))
    norm[0] *= 0.5
    if N % 2 == 0:
        norm[-1] *= 0.5
    norm = norm[keep]
    A, B = A[:, keep], B[:, keep]
    return f[keep], norm * np.abs(A)**2, norm * np.abs(B)**2, norm * np.conj(A) * B


def force_matrix_fit(Gxx, Gyy, Gxy, χx, χy, part='C'):
    """
    Band estimate of the 2x2 in-plane force spectrum S_th·I + S_dir·n nᵀ (two-sided, per Hz)

    Args:
        Gxx: block-averaged one-sided spectrum of the x motion on a band of frequencies
        Gyy: the same for y
        Gxy: the same for the x-y cross-spectrum
        χx: the x force susceptibility on the same frequencies, in the convention
            ``G_xy = χx χy* G_FxFy`` (see the module docstring)
        χy: the same for y
        part: how the cross term F_xy is fitted. Always by weighted least squares with weights
            ``1/(|χx|²|χy|²)``, the inverse of the leading term of the variance of each bin. 'C' fits
            the co-spectrum ``Re G_xy`` on ``2 Re[χx χy*]`` (the method of Gosling et al., PRR 6, 2024);
            'Q' fits the quadrature spectrum ``Im G_xy`` on ``2 Im[χx χy*]``; 'R' fits both combined,
            ``Re[G_xy e^{-iθ}]`` on ``2|χx χy|`` with ``θ = arg(χx χy*)``, which rotates the whole
            signal into the real part.

    Returns:
        F_xx, F_yy and F_xy. The diagonal elements are the band averages of ``G/(2|χ|²)``.
    """
    χx, χy = np.asarray(χx), np.asarray(χy)
    ax, ay = np.abs(χx)**2, np.abs(χy)**2
    χχ = χx * np.conj(χy)
    Fxx = np.mean(np.real(Gxx) / (2 * ax))
    Fyy = np.mean(np.real(Gyy) / (2 * ay))
    weight = 1 / (ax * ay)
    if part == 'C':
        data, shape = np.real(Gxy), np.real(χχ)
    elif part == 'Q':
        data, shape = np.imag(Gxy), np.imag(χχ)
    elif part == 'R':
        shape = np.abs(χχ)
        data = (np.real(χχ) * np.real(Gxy) + np.imag(χχ) * np.imag(Gxy)) / shape
    else:
        raise ValueError(f"part must be 'C', 'Q' or 'R', not {part!r}")
    Fxy = np.sum(data * shape * weight) / np.sum(2 * shape**2 * weight)
    return Fxx, Fyy, Fxy


def principal_axis(Fxx, Fyy, Fxy):
    """
    Direction and strengths of a force matrix S_th·I + S_dir·n nᵀ, with n = (cos ψ, sin ψ)

    Returns ψ (modulo π, in (-π/2, π/2]), the directed strength S_dir (the difference of the two
    eigenvalues) and the isotropic strength S_th (the smaller eigenvalue).
    """
    ψ = 0.5 * np.arctan2(2 * Fxy, Fxx - Fyy)
    S_dir = np.hypot(Fxx - Fyy, 2 * Fxy)
    S_th = 0.5 * (Fxx + Fyy - S_dir)
    return ψ, S_dir, S_th
