# Directional forces from measured spectra

The directional-force analysis of {mod}`levisim.analysis.spectral_estimates` starts from time traces.
When an experiment kept only its averaged spectra, as text files, {mod}`levisim.analysis.measured_spectra`
reads them and runs the same analysis: the in-plane force matrix
$F = S_\mathrm{th}\,I + S_\mathrm{dir}\,\mathbf{n}\mathbf{n}^\mathsf{T}$, $\mathbf{n} = (\cos\psi, \sin\psi)$,
of Gosling et al., *PRR* **6**, 013129 (2024), here in units of the thermal force.

## The steps

1. **Load.** {func}`~levisim.analysis.measured_spectra.load_spectra` reads a frequency-axis file and
   spectrum files (one value per line, or one spectrum per row; comma or whitespace delimited, trailing
   commas allowed), with `frequency_scale=1e3` for an axis stored in kHz. Put them in a
   {class}`~levisim.analysis.measured_spectra.MeasuredSpectra`, whose `band(f_min, f_max)` cuts a band and
   `interpolated(f_new)` moves every spectrum onto another axis (e.g. that of a cross-spectrum recorded
   on a narrower grid).
2. **Fit the thermal peaks.** {func}`~levisim.analysis.measured_spectra.fit_lorentzian_psd` fits
   $G(f) = 2A\lvert\chi(f)\rvert^2 + B$, with $\chi = 1/(\Omega^2 - \omega^2 - i\omega\Gamma)$ (unit mass,
   the convention of `force_matrix_fit`; the model is
   {func}`~levisim.analysis.measured_spectra.lorentzian_psd`): $A$ and the white floor $B$ by linear least squares, $\Omega$
   and $\Gamma$ by nonlinear least squares.
3. **Thermal units.** {func}`~levisim.analysis.measured_spectra.force_matrix_in_thermal_units` fits each
   noise-on spectrum with the thermal $\Omega$ and $\Gamma$, so that
   $F_{xx} = A_x/A_{\mathrm{th},x}$ and $F_{yy} = A_y/A_{\mathrm{th},y}$ (floors removed, channel gains
   cancelled), and fits the co-spectrum on $2\,\mathrm{Re}[\chi_x\chi_y^*]$ as `force_matrix_fit` does.
4. **Calibrate the cross channel.** A cross-spectrum in an arbitrary unit leaves one unknown factor $k$
   in $F_{xy}$. {func}`~levisim.analysis.measured_spectra.rank_one_cross_scale` picks the single $k$ for
   which $F_{xy}/k$ best matches $\pm\sqrt{(F_{xx} - 1)(F_{yy} - 1)}$ over all settings. This assumes
   **one directed force on an isotropic thermal bath** ($F - I$ of rank one); it does not hold for
   several independent directed forces or an anisotropic bath.
5. **Direction.** {func}`~levisim.analysis.spectral_estimates.principal_axis` gives $\psi$ (with the
   quadrant from the sign of $F_{xy}$), $S_\mathrm{dir}$ and $S_\mathrm{th}$ ($\approx 1$).

## Example

Synthetic spectra stand in for measured files here: PSDs on a kHz axis with a detection floor, and the
co-spectrum alone, one row per setting, in a unit of its own.

```python
from pathlib import Path

import numpy as np
from levisim.analysis import (MeasuredSpectra, force_matrix_in_thermal_units, load_spectra,
                              principal_axis, rank_one_cross_scale, susceptibility)

f_kHz = np.arange(120, 170, 0.1)
χx = susceptibility(1e3 * f_kHz, 2 * np.pi * 138e3, 2 * np.pi * 2.3e3)
χy = susceptibility(1e3 * f_kHz, 2 * np.pi * 151e3, 2 * np.pi * 2.0e3)
np.savetxt('frequency.txt', f_kHz)
np.savetxt('x_off.txt', 2e-6 * np.abs(χx)**2 + 1e-26)
np.savetxt('y_off.txt', 2e-6 * np.abs(χy)**2 + 1e-26)
cross_rows = []
for n, ψ_set in enumerate(np.deg2rad([10, 30, 50, 70, -20, -60])):
    F = np.eye(2) + 3 * np.outer([np.cos(ψ_set), np.sin(ψ_set)], [np.cos(ψ_set), np.sin(ψ_set)])
    np.savetxt(f'x_on_{n}.txt', 2e-6 * np.abs(χx)**2 * F[0, 0] + 1e-26)
    np.savetxt(f'y_on_{n}.txt', 2e-6 * np.abs(χy)**2 * F[1, 1] + 1e-26)
    cross_rows.append(','.join(f'{c:.6e}' for c in 5 * np.real(χx * np.conj(χy)) * F[0, 1]) + ',')
Path('cross.txt').write_text('\n'.join(cross_rows))
```

The analysis of the files:

```python
settings = range(6)
f, Gxx = load_spectra('frequency.txt', [f'x_on_{n}.txt' for n in settings], frequency_scale=1e3)
_, Gyy = load_spectra(f, [f'y_on_{n}.txt' for n in settings])
_, Cxy = load_spectra(f, 'cross.txt')                  # one row per setting, trailing commas
_, Gxx_off = load_spectra(f, 'x_off.txt')
_, Gyy_off = load_spectra(f, 'y_off.txt')

spectra = MeasuredSpectra(f, Gxx, Gyy, Cxy, angles=np.array([10, 30, 50, 70, -20, -60]))
thermal = MeasuredSpectra(f, Gxx_off, Gyy_off)
Fxx, Fyy, Fxy, (fit_x, fit_y) = force_matrix_in_thermal_units(
    spectra, thermal, x_band=(128e3, 148e3), y_band=(141e3, 161e3))
k = rank_one_cross_scale(Fxx, Fyy, Fxy)
ψ, S_dir, S_th = principal_axis(Fxx, Fyy, Fxy / k)
print(np.rad2deg(ψ).round(1), S_dir.round(2), S_th.round(2))
Ω, Γ, amplitude, floor = fit_x
print(f'Ω/2π = {Ω / 2 / np.pi / 1e3:.2f} kHz, Γ/2π = {Γ / 2 / np.pi / 1e3:.2f} kHz')
```

This prints $\psi$ = 10°, 30°, 50°, 70°, −20°, −60° with $S_\mathrm{dir} = 3$ and $S_\mathrm{th} = 1$.

```{levisim-plot} measured_spectra_fit
:alt: Synthetic measured PSDs, calibrated co-spectra, and recovered directional force angles

Interactive output of the 6-angle synthetic `MeasuredSpectra` example above: **(a)** noise-on PSDs
$G_{xx} + G_{yy}$ against the thermal floor (click legend entries to toggle angles), **(b)** calibrated
co-spectra $C_{xy}$ whose sign fixes the quadrant, and **(c)** recovered vs set force angles $\psi$.
```

## Caveats

- Lorentzian fits weight the bins by the inverse of the spectrum, which suits averaged spectra; a single
  periodogram scatters too much for that.
- The bins have to be much narrower than the lines. A spectrum averaged over segments of length $T$ has
  bins of $1/T$ and broadened lines: without a window, the fitted damping is
  $\Gamma_\mathrm{fit} = \Gamma + 2/T$. The broadening cancels in $F_{xx}$ and $F_{yy}$, but $F_{xy}$ is too
  small by the factor $\sqrt{\Gamma_x\Gamma_y/(\Gamma_{\mathrm{fit},x}\Gamma_{\mathrm{fit},y})}$. For
  $\Gamma_x/2\pi$ = 2.3 kHz and $\Gamma_y/2\pi$ = 2.0 kHz, $S_\mathrm{dir} = 2.385$, $S_\mathrm{th} = 1$ and
  $\psi = -37°$, the result is

  | bins, window | $\Gamma_\mathrm{fit}/\Gamma$ (x, y) | $S_\mathrm{dir}$ | $S_\mathrm{th}$ | $\psi$ |
  |---|---|---|---|---|
  | 244 Hz, none | 1.033, 1.039 | 2.310 | 1.037 | −36.7° |
  | 488 Hz, none | 1.067, 1.079 | 2.240 | 1.073 | −36.5° |
  | 977 Hz, none | 1.136, 1.161 | 2.109 | 1.138 | −35.9° |
  | 488 Hz, Hann | 1.013, 1.014 | 2.358 | 1.014 | −36.9° |
  | 977 Hz, Hann | 1.052, 1.055 | 2.279 | 1.053 | −36.6° |

  If the length of the segments is known and no window was used, dividing $F_{xy}$ by that factor, with
  $\Gamma = \Gamma_\mathrm{fit} - 2/T$, gives the true $F_{xy}$ to 0.2 % in these examples.
  `force_matrix_in_thermal_units` issues a warning for lines narrower than 3 bins. Moving the spectra to a
  finer axis with `interpolated` does not help.
- Choose `x_band` and `y_band` to hold one peak each: the tail of the other mode biases the fit.
- A cross-spectrum with a thermal-only background (e.g. electronic cross-talk) should have that
  background subtracted before the fit.
