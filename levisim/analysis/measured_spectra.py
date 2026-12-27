r"""
Measured spectra from text files, Lorentzian fits, and the directional-force analysis applied to them

The analysis of levisim.analysis.spectral_estimates starts from time traces. Experiments often keep
only the averaged spectra, as plain text: a frequency axis in one file and one spectrum per file (or
one spectrum per row). This module reads such files and runs the same force-matrix analysis on them:

- read_text_array, load_spectra: plain-text columns or rows, comma or whitespace delimited, trailing
  commas allowed, with a unit scale (e.g. ``frequency_scale=1e3`` for an axis stored in kHz).
- MeasuredSpectra: a container for the PSDs G_xx, G_yy and an optional cross-spectrum G_xy of one or
  several settings on one frequency axis, with ``band`` and ``interpolated``; interpolate_spectrum
  puts one spectrum on another's axis.
- fit_lorentzian_psd, lorentzian_psd, susceptibility: the fit of the one-sided PSD of a damped
  oscillator on a white floor, ``G(f) = 2 A |χ(f)|² + B``, the model itself, and the χ built from the
  fitted (Ω, Γ).
- force_matrix_in_thermal_units: the force matrix of each setting in units of the thermal force,
  from the peak amplitudes with and without the directed force (floors removed) and from a fit of
  the co-spectrum with the conventions of force_matrix_fit.
- rank_one_cross_scale: the calibration of a cross channel recorded in an arbitrary unit, by asking
  that the force matrix be thermal plus one directed force.

principal_axis (spectral_estimates) then gives the angle ψ and the strengths.

Conventions are those of spectral_estimates: χ(ω) = 1/[m(Ω² - ω² - iωΓ)], ω = 2πf, Ω and Γ in rad/s,
one-sided spectra G = 2|χ|² S_F for a two-sided force PSD S_F, and G_xy = 2 χx χy* S_FxFy. With the
default m = 1, the fitted amplitudes A are force PSDs per unit mass squared.
"""

import dataclasses
import warnings
from dataclasses import dataclass
from pathlib import Path

import numpy as np
from scipy.optimize import least_squares, nnls

from levisim.analysis.spectral_estimates import force_matrix_fit
from levisim.core.warnings import LevisimWarning, user_stacklevel


__all__ = [
    'MeasuredSpectra',
    'fit_lorentzian_psd',
    'force_matrix_in_thermal_units',
    'interpolate_spectrum',
    'load_spectra',
    'lorentzian_psd',
    'rank_one_cross_scale',
    'read_text_array',
    'susceptibility',
]


# ---------------------------------------------------------------------------------------------------
# reading text files
# ---------------------------------------------------------------------------------------------------

def read_text_array(path, delimiter=None, scale=1.0):
    """
    Numbers stored as plain text, one value per line or several per row

    Args:
        path: the text file. Blank lines and lines starting with '#' are skipped.
        delimiter: None (default) splits on commas, semicolons and whitespace alike; otherwise the
            separator. Empty fields, e.g. from a trailing comma, are dropped.
        scale: factor applied to every value (a unit conversion)

    Returns:
        A 1D array for a single column or a single row, otherwise a 2D array with one row per line
        (every row must then hold the same number of values).
    """
    rows = []
    for line in Path(path).read_text().splitlines():
        line = line.strip()
        if not line or line.startswith('#'):
            continue
        if delimiter is None:
            fields = line.replace(',', ' ').replace(';', ' ').split()
        else:
            fields = [field for field in line.split(delimiter) if field.strip()]
        rows.append([float(field) for field in fields])
    if not rows:
        raise ValueError(f'{path} holds no numbers')
    lengths = {len(row) for row in rows}
    if lengths == {1}:
        values = np.array([row[0] for row in rows])
    elif len(rows) == 1:
        values = np.array(rows[0])
    elif len(lengths) == 1:
        values = np.array(rows)
    else:
        raise ValueError(f'{path}: rows of different lengths {sorted(lengths)}')
    return scale * values


def load_spectra(frequencies, spectra, frequency_scale=1.0, spectrum_scale=1.0, delimiter=None):
    """
    A frequency axis and spectra on it, from text files

    Args:
        frequencies: a text file of the frequency axis (see read_text_array), or an array
        spectra: one text file (one spectrum, or one spectrum per row), or a sequence of files with one
            spectrum each
        frequency_scale: factor taking the stored frequencies to Hz, e.g. 1e3 for kHz (also applied to
            an array)
        spectrum_scale: factor applied to the spectra
        delimiter: see read_text_array

    Returns:
        f [Hz] and the spectra, of shape (len(f),) or (number of spectra, len(f)).
    """
    if isinstance(frequencies, (str, Path)):
        f = read_text_array(frequencies, delimiter, frequency_scale)
    else:
        f = frequency_scale * np.asarray(frequencies, dtype=float)
    if isinstance(spectra, (str, Path)):
        G = read_text_array(spectra, delimiter, spectrum_scale)
    else:
        G = np.array([read_text_array(path, delimiter, spectrum_scale) for path in spectra])
    if f.ndim != 1 or G.shape[-1] != len(f):
        raise ValueError(f'spectra of shape {G.shape} do not lie on a frequency axis of {f.shape}')
    return f, G


# ---------------------------------------------------------------------------------------------------
# the container
# ---------------------------------------------------------------------------------------------------

def interpolate_spectrum(f, G, f_new):
    """
    Linear interpolation of a spectrum (or of each row of a stack of them) onto the axis f_new

    Complex spectra are interpolated part by part. f must increase, and f_new must lie within it
    (to a thousandth of a bin), since extrapolated spectra are meaningless.
    """
    f, f_new, G = np.asarray(f, dtype=float), np.asarray(f_new, dtype=float), np.asarray(G)
    tolerance = 1e-3 * np.min(np.diff(f))
    if f_new.min() < f[0] - tolerance or f_new.max() > f[-1] + tolerance:
        raise ValueError(f'[{f_new.min()}, {f_new.max()}] Hz is not within [{f[0]}, {f[-1]}] Hz')

    def along_f(values):
        return np.apply_along_axis(lambda row: np.interp(f_new, f, row), -1, values)

    if np.iscomplexobj(G):
        return along_f(G.real) + 1j * along_f(G.imag)
    return along_f(G)


@dataclass
class MeasuredSpectra:
    """
    One-sided spectra of the x and y motion on one frequency axis, for one or several settings

        - f: frequencies, increasing [Hz]
        - Gxx: PSD of x, of shape (len(f),) or (number of settings, len(f))
        - Gyy: PSD of y, of the same shape
        - Gxy: None, or the x-y cross-spectrum (complex), or only its co-spectrum (real), of the same
          shape; it may be in a unit of its own (see rank_one_cross_scale)
        - labels: optional names of the settings
        - angles: optional reference angles of the settings, e.g. those set or found in the experiment
    """
    f: np.ndarray
    Gxx: np.ndarray
    Gyy: np.ndarray
    Gxy: np.ndarray = None
    labels: list = None
    angles: np.ndarray = None

    def __post_init__(self):
        self.f = np.asarray(self.f, dtype=float)
        self.Gxx, self.Gyy = np.asarray(self.Gxx), np.asarray(self.Gyy)
        if self.Gxy is not None:
            self.Gxy = np.asarray(self.Gxy)
        for name in ('Gxx', 'Gyy', 'Gxy'):
            G = getattr(self, name)
            if G is not None and G.shape[-1] != len(self.f):
                raise ValueError(f'{name} of shape {G.shape} does not lie on {len(self.f)} frequencies')

    def _with_spectra(self, f, transform):
        spectra = {name: None if getattr(self, name) is None else transform(getattr(self, name))
                   for name in ('Gxx', 'Gyy', 'Gxy')}
        return dataclasses.replace(self, f=f, **spectra)

    def band(self, f_min, f_max):
        """The spectra on f_min ≤ f ≤ f_max [Hz] (edges kept to a thousandth of a bin)"""
        tolerance = 1e-3 * np.min(np.diff(self.f))
        keep = (self.f >= f_min - tolerance) & (self.f <= f_max + tolerance)
        return self._with_spectra(self.f[keep], lambda G: G[..., keep])

    def interpolated(self, f_new):
        """The spectra interpolated onto the frequencies f_new [Hz] (see interpolate_spectrum)"""
        f_new = np.asarray(f_new, dtype=float)
        return self._with_spectra(f_new, lambda G: interpolate_spectrum(self.f, G, f_new))


# ---------------------------------------------------------------------------------------------------
# Lorentzian fits
# ---------------------------------------------------------------------------------------------------

def susceptibility(f, Ω, Γ, m=1.0):
    """χ(ω) = 1/[m(Ω² - ω² - iωΓ)] at ω = 2πf, the convention of force_matrix_fit; Ω, Γ in rad/s"""
    ω = 2 * np.pi * np.asarray(f, dtype=float)
    return 1 / (m * (Ω**2 - ω**2 - 1j * ω * Γ))


def lorentzian_psd(f, Ω, Γ, amplitude, floor):
    """
    ``G(f) = 2·amplitude·|χ(f)|² + floor``, with χ = susceptibility(f, Ω, Γ) (unit mass)

    The one-sided PSD of a damped oscillator driven by a white force, on a white (detection) floor:
    amplitude is the two-sided force PSD per unit mass squared, and floor is in the unit of G.
    """
    return 2 * amplitude * np.abs(susceptibility(f, Ω, Γ))**2 + floor


def _amplitude_and_floor(f, G, Ω, Γ, weight):
    """The non-negative amplitude and floor minimising Σ [weight·(G - model)]², for a given Ω and Γ"""
    design = np.column_stack([2 * np.abs(susceptibility(f, Ω, Γ))**2, np.ones_like(f)]) * weight[:, None]
    norms = np.linalg.norm(design, axis=0)
    coefficients, _ = nnls(design / norms, G * weight)
    return coefficients / norms


def fit_lorentzian_psd(f, G, Ω=None, Γ=None, fix_shape=False):
    """
    Fit the one-sided PSD of a damped oscillator on a white floor, ``G = 2 A |χ|² + B``

    For a given (Ω, Γ) the model is linear in the amplitude A and the floor B, which are found by
    non-negative weighted linear least squares; Ω and Γ are found by nonlinear least squares
    (scipy.optimize.least_squares) over the residual of that inner fit. Residuals are relative,
    weighted by 1/G in a first pass and by 1/model in a second, since the scatter of a PSD estimate is
    proportional to its mean.

    The fit describes the spectrum as it was estimated, and segments of a finite length T (bins of 1/T)
    broaden a line. Without a window Γ comes out as the damping rate + 2/T, which is 7 % too large for a
    line of 4.7 bins. With a window the excess depends on the band as well: with a Hann or a
    Blackman-Harris window it is 1.7 % or 3.2 % there for a band of ±3 linewidths around the peak, and
    0.5 % or 0.9 % for ±10; it falls with the square of the number of bins. The peak of a line of 3 bins
    is 12 % (no window), 18 % (Hann) or 30 % (Blackman-Harris) wider at half maximum than the line. The
    area of the line, ∝ A/Γ, does not change.

    Args:
        f: frequencies [Hz] of a band around one peak
        G: the PSD on f (averaged: a single periodogram is too noisy for relative weights)
        Ω: starting (or, with fix_shape, fixed) angular frequency [rad/s]; default: the peak bin
        Γ: starting (or fixed) damping rate [rad/s]; default: from the full width at half maximum
        fix_shape: keep Ω and Γ fixed and fit only the amplitude and floor (e.g. a spectrum with an
            added force, given the thermal fit)

    Returns:
        Ω [rad/s], Γ [rad/s], the amplitude and the floor, as in lorentzian_psd; susceptibility(f, Ω, Γ)
        is then the χ to pass to force_matrix_fit.
    """
    f, G = np.asarray(f, dtype=float), np.asarray(G, dtype=float)
    if fix_shape and (Ω is None or Γ is None):
        raise ValueError('fix_shape needs both Ω and Γ')
    if Ω is None:
        Ω = 2 * np.pi * f[np.argmax(G)]
    if Γ is None:
        above_half = G - G.min() >= 0.5 * (G.max() - G.min())
        Γ = 2 * np.pi * max(np.ptp(f[above_half]), 2 * np.min(np.diff(f)))

    weight = 1 / np.maximum(np.abs(G), np.finfo(float).tiny)
    for _ in range(2):
        if not fix_shape:
            def residuals(p, weight=weight):
                Ω_p, Γ_p = Ω * p[0], Γ * np.exp(p[1])
                A, B = _amplitude_and_floor(f, G, Ω_p, Γ_p, weight)
                return weight * (2 * A * np.abs(susceptibility(f, Ω_p, Γ_p))**2 + B - G)
            p = least_squares(residuals, [1.0, 0.0], x_scale=[1e-3, 0.1]).x
            Ω, Γ = Ω * p[0], Γ * np.exp(p[1])
        A, B = _amplitude_and_floor(f, G, Ω, Γ, weight)
        weight = 1 / np.maximum(lorentzian_psd(f, Ω, Γ, A, B), np.finfo(float).tiny)
    return float(Ω), float(Γ), float(A), float(B)


# ---------------------------------------------------------------------------------------------------
# the force matrix in units of the thermal force
# ---------------------------------------------------------------------------------------------------

def force_matrix_in_thermal_units(on, off, x_band, y_band, xy_band=None, fix_shape=True, part='C'):
    """
    The in-plane force matrix of each setting, in units of the thermal force

    The thermal-only spectra ``off`` are fitted with fit_lorentzian_psd around each peak, giving the
    susceptibilities and the thermal amplitudes A_th,x and A_th,y. Each setting of ``on`` is fitted in
    the same bands (with the thermal Ω and Γ when fix_shape, so only the amplitude and floor change),
    and the diagonal elements are the ratios of the amplitudes, floors removed::

        F_xx = A_x / A_th,x,   F_yy = A_y / A_th,y

    so that F_xx = F_yy = 1 with the thermal force alone. Ratios also cancel the detection gain of
    each channel, assuming the thermal force is isotropic. F_xy is the fit of the cross-spectrum by
    force_matrix_fit (with ``part``) using the thermal χx and χy (or each setting's fitted χx and χy
    when ``fix_shape=False``), divided by √(A_th,x A_th,y). If the
    cross-spectrum is in a unit of its own, F_xy carries that unknown factor: see rank_one_cross_scale.

    The lines have to be resolved. The broadening by segments of finite length (see fit_lorentzian_psd)
    cancels in F_xx and F_yy, but makes F_xy too small by the factor √(Γx Γy) of the damping rates over
    that of the fitted ones: 0.93 for lines of 4.7 and 4.1 bins without a window. A LevisimWarning is
    issued if a thermal line is narrower than 3 bins.

    Args:
        on: MeasuredSpectra with the directed force, of shape (number of settings, len(f)) or (len(f),)
        off: MeasuredSpectra, thermal only, on one axis (Gxx and Gyy of shape (len(f),))
        x_band: (f_min, f_max) [Hz] around the x peak, for the Lorentzian fits of Gxx
        y_band: the same around the y peak, for Gyy
        xy_band: (f_min, f_max) [Hz] for the fit of on.Gxy (default: all of on.f); it should span both
            peaks, where the co-spectrum changes sign
        fix_shape: fit the on-spectra with the thermal Ω and Γ (default), or let them vary
        part: 'C', 'Q' or 'R', as in force_matrix_fit; 'C' needs only the co-spectrum

    Returns:
        F_xx, F_yy, F_xy (arrays over the settings, or floats; F_xy is None without on.Gxy) and the
        thermal fits (fit_x, fit_y), each (Ω, Γ, amplitude, floor) as from fit_lorentzian_psd.
    """
    off_x, off_y = off.band(*x_band), off.band(*y_band)
    fit_x = fit_lorentzian_psd(off_x.f, off_x.Gxx)
    fit_y = fit_lorentzian_psd(off_y.f, off_y.Gyy)
    for axis, f, (_, Γ, _, _) in (('x', off_x.f, fit_x), ('y', off_y.f, fit_y)):
        num_bins = Γ / (2 * np.pi * np.median(np.diff(f)))
        if num_bins < 3:
            warnings.warn(
                f'The thermal line of {axis} is only {num_bins:.1f} frequency bins wide: the finite length of the '
                'segments behind the spectra broadens such a line (by more than 10 % without a window), so F_xy, and '
                'with it the directed force, comes out too small. Use spectra from longer segments, with at least 3 '
                'bins per linewidth.',
                LevisimWarning, stacklevel=user_stacklevel(),
            )

    def fit_settings(f, G, fit):
        Ω, Γ, A_th, _ = fit
        fits = [fit_lorentzian_psd(f, row, Ω, Γ, fix_shape) for row in np.atleast_2d(G)]
        return np.array([row_fit[2] for row_fit in fits]) / A_th, fits

    on_x, on_y = on.band(*x_band), on.band(*y_band)
    Fxx, on_fits_x = fit_settings(on_x.f, on_x.Gxx, fit_x)
    Fyy, on_fits_y = fit_settings(on_y.f, on_y.Gyy, fit_y)

    Fxy = None
    if on.Gxy is not None:
        on_xy = on if xy_band is None else on.band(*xy_band)
        Gxx, Gyy, Gxy = (np.atleast_2d(G) for G in (on_xy.Gxx, on_xy.Gyy, on_xy.Gxy))
        if fix_shape:
            χx, χy = susceptibility(on_xy.f, *fit_x[:2]), susceptibility(on_xy.f, *fit_y[:2])
            Fxy = np.array([force_matrix_fit(Gxx[i], Gyy[i], Gxy[i], χx, χy, part=part)[2] for i in range(len(Gxy))])
        else:
            Fxy = np.array([
                force_matrix_fit(
                    Gxx[i], Gyy[i], Gxy[i],
                    susceptibility(on_xy.f, *on_fits_x[i][:2]),
                    susceptibility(on_xy.f, *on_fits_y[i][:2]),
                    part=part,
                )[2]
                for i in range(len(Gxy))
            ])
        Fxy = Fxy / np.sqrt(fit_x[2] * fit_y[2])

    if np.ndim(on.Gxx) == 1:
        Fxx, Fyy = Fxx[0], Fyy[0]
        Fxy = None if Fxy is None else Fxy[0]
    return Fxx, Fyy, Fxy, (fit_x, fit_y)


def rank_one_cross_scale(Fxx, Fyy, Fxy):
    """
    The scale k of an uncalibrated cross channel, assuming one directed force on isotropic thermal noise

    A single directed force of strength S_dir along n = (cos ψ, sin ψ), on top of an isotropic thermal
    force, gives (in thermal units, as from force_matrix_in_thermal_units)::

        F = I + S_dir n nᵀ,   so   F_xy = ±√((F_xx - 1)(F_yy - 1))

    i.e. F - I has rank one. When F_xy was measured in an unknown unit, ``F_xy = k·F_xy,true``, a
    single k for all settings is found by least squares, minimising
    ``Σ (|F_xy|/k - √((F_xx - 1)(F_yy - 1)))²`` over the settings (with F - 1 clipped at zero). The
    sign of each F_xy is kept, so the quadrant of ψ is that of the data, and k > 0. This assumption is
    what fixes the scale: it does not hold for several independent directed forces, an anisotropic
    thermal bath or a cross channel whose gain changed between settings, and settings with little
    directed force carry little weight.

    Returns:
        k; use principal_axis(Fxx, Fyy, Fxy / k).
    """
    Fxx, Fyy, Fxy = (np.atleast_1d(np.asarray(F, dtype=float)) for F in (Fxx, Fyy, Fxy))
    rank_one = np.sqrt(np.clip(Fxx - 1, 0, None) * np.clip(Fyy - 1, 0, None))
    numerator = np.sum(np.abs(Fxy) * rank_one)
    if numerator <= 0:
        raise ValueError('no setting has a directed force in both x and y to calibrate against')
    return float(np.sum(Fxy**2) / numerator)
