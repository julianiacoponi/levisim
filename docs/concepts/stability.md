# Linear stability of coupled resonators

Every frequency-domain spectrum and Lyapunov steady-state covariance computed by `MultiTrap`
belongs to the stationary state of the linearised Langevin equations
$\dot{\hat{\mathbf c}} = \mathbf A \hat{\mathbf c} + \hat{\mathbf c}_\text{in}$ (see
[Conventions](conventions.md)). That steady state exists if and only if the drift matrix
$\mathbf A$ is Hurwitz.

## Eigenvalues and the stability criterion

Writing the homogeneous solutions as $\hat{\mathbf c}(t) \propto \mathbf v_k e^{\lambda_k t}$ with
$\mathbf A \mathbf v_k = \lambda_k \mathbf v_k$, each normal-mode eigenvalue has the form

$$
\lambda_k = -i\Omega_k - \gamma_k / 2,
$$

where $|\mathrm{Im}\,\lambda_k| = \Omega_k$ is the normal-mode angular frequency and
$-\mathrm{Re}\,\lambda_k = \gamma_k / 2$ is its amplitude damping rate (half the energy damping
rate and equal to the Lorentzian HWHM). Because $\hat{\mathbf c}$ pairs every operator with its
Hermitian conjugate, eigenvalues appear as real numbers or complex-conjugate pairs
$\lambda_k, \lambda_k^*$.

- **Dynamical stability (Hurwitz criterion):** the system decays to a steady state iff
  $\mathrm{Re}\,\lambda_k < 0$ for every eigenvalue. If any $\mathrm{Re}\,\lambda_k > 0$, that mode
  grows as $e^{\mathrm{Re}\,\lambda_k t}$ until linearisation fails, and
  {func}`~levisim.multiphysics.covariance.steady_state_covariance` refuses to solve the Lyapunov
  equation $\mathbf A\mathbf V + \mathbf V\mathbf A^\top + \mathbf D = 0$.
- **Static instability:** if the static cavity field softens a trap axis past its bare stiffness
  ($\Omega_{j_n}^2 \le 0$, e.g. blue detuning near an antinode), `MultiTrap` raises `ValueError` at
  construction (see [Static cavity shifts](static_cavity_shifts.md)).

## Why stationary spectra mask instability

All seven QLT methods evaluate $\mathbf T(\omega) = (-i\omega\mathbf I - \mathbf A)^{-1}$, which
remains finite for real $\omega$ whenever no eigenvalue lies exactly on the imaginary axis. Near a
single mode,

$$
|\chi_k(\omega)|^2 = \frac{1}{(\omega - \Omega_k)^2 + \gamma_k^2 / 4}
$$

is identical for $+\gamma_k$ and $-\gamma_k$: an anti-damped mode ($\gamma_k < 0$) produces a
smooth, finite Lorentzian peak corresponding to the unphysical anti-causal response. `MultiTrap`
therefore diagonalises $\mathbf A$ at construction and issues a `LevisimWarning` whenever any mode
is unstable.

## Two coupled modes and non-reciprocal coupling

Two modes with bare frequencies $\Omega_{1,2}$, equal damping $\gamma$, and couplings $g_{12}, g_{21}$
obey

$$
\frac{d}{dt}\begin{pmatrix}\alpha_1 \\ \alpha_2\end{pmatrix} =
\begin{pmatrix} -i\Omega_1 - \gamma/2 & -ig_{12} \\ -ig_{21} & -i\Omega_2 - \gamma/2 \end{pmatrix}
\begin{pmatrix}\alpha_1 \\ \alpha_2\end{pmatrix},
\qquad
\lambda_\pm = -i\bar\Omega - \frac{\gamma}{2} \pm \sqrt{-\frac{\delta^2}{4} - g_{12}g_{21}},
$$

with $\bar\Omega = (\Omega_1 + \Omega_2)/2$ and $\delta = \Omega_1 - \Omega_2$:

- **Reciprocal coupling** ($g_{21} = g_{12}^*$, $g_{12}g_{21} = |g|^2 > 0$): frequencies repel into
  an **avoided crossing** of minimum splitting $2|g|$ at fixed damping $\gamma/2$; always stable.
- **Dissipative / non-reciprocal coupling** ($g_{21} = -g_{12}^*$, $g_{12}g_{21} = -|g|^2 < 0$): for
  $|\delta| < 2|g|$ the frequencies lock to $\bar\Omega$ (**level attraction**) and dampings split
  to $\gamma/2 \mp \sqrt{|g|^2 - \delta^2/4}$. One mode becomes anti-damped as soon as
  $\sqrt{|g|^2 - \delta^2/4} > \gamma/2$, even when both bare modes are cooled.
- **Exceptional points (EPs):** at $\delta^2/4 + g_{12}g_{21} = 0$, both eigenvalues and
  eigenvectors coalesce.

```{levisim-plot} stability_two_mode_model
:alt: Eigenvalues of the two-mode model against detuning for reciprocal and dissipative coupling
:fallback: concepts/figures/stability_two_mode_model.png

Two-mode model with $\gamma = g/2$ (**a**: eigenfrequencies, **b**: growth/damping rates; red line is
$\mathrm{Re}\,\lambda = 0$). Reciprocal coupling produces an avoided crossing at constant damping;
dissipative coupling produces level attraction between the exceptional points ($|\delta| = 2g$) and
anti-damping of one branch.
```

**Cavity-mediated non-reciprocity.** Eliminating the cavity field produces hybridisation terms
weighted by

$$
\mathrm{Re}(G_{j_n}G_{k_m}^*) = g_{j_n}g_{k_m}\cos(\phi_n - \phi_m), \qquad
\mathrm{Im}(G_{j_n}G_{k_m}^*) = g_{j_n}g_{k_m}\sin(\phi_n - \phi_m).
$$

The $\sin(\phi_n - \phi_m)$ part is antisymmetric under particle exchange, producing non-reciprocal
coupling whenever tweezer phases differ. For the default 2×2 physical system ($\phi_1 = 0$, shelf
gas and cavity kwargs), one hybridised $y$ mode near 135 kHz is unstable across the phase window
$54.41^\circ < \phi_2 < 125.59^\circ$ (peaking at $\mathrm{Re}\,\lambda = +2677\text{ s}^{-1}$ at
$\phi_2 = 90^\circ$; with constructor defaults, $35.6^\circ < \phi_2 < 144.4^\circ$), repeating
every $180^\circ$ (see the interactive phase sweep in [Showcase](../showcase.md)).

**Direct non-reciprocal coupling.** In `MultiTrap(interactions=[...])` or `toy_params['g_direct']`,
conservative forces have symmetric $g_{jk} = g_{kj}$ (reciprocal), whereas non-conservative forces
such as `OpticalBinding` (see [Interactions](interactions.md)) can have $g_{12}g_{21} < 0$, causing
level attraction and growth at $\sqrt{|g_{12}g_{21}|} - \Gamma/2$ once the coupling exceeds the
damping. Such a coupling also needs its own quantum noise, which leaves the stability unchanged (see
[Direct couplings](calculation_methods.md#direct-couplings-between-dimensions)).

## Checking stability in `MultiTrap`

`MultiTrap` diagonalises $\mathbf A$ once at construction and exposes five attributes:

| Attribute | Meaning |
|---|---|
| `drift_eigenvalues` | All $2N + 2$ eigenvalues $\lambda$ of $\mathbf A$, sorted by descending $\mathrm{Re}\,\lambda$ [s⁻¹] |
| `max_growth_rate` | $\max \mathrm{Re}\,\lambda$ [s⁻¹] ($< 0$ when stable) |
| `is_stable` | `True` when every $\mathrm{Re}\,\lambda$ is below `stability_tolerance` ($10^{-12}\max\lvert A_{ij}\rvert$, some $10^{-6}$ s⁻¹: rounding error). The covariance functions use the same criterion, and also refuse a mode without any damping, which has no steady state |
| `least_stable_mode` | $(\Omega, \mathrm{Re}\,\lambda)$ of the mode with largest real part ($\Omega = \lvert\mathrm{Im}\,\lambda\rvert$ [2π·Hz]) |
| `unstable_modes` | List of $(\Omega, \mathrm{Re}\,\lambda)$ for each growing mode (one entry per conjugate pair) |

```python
from levisim.multiphysics.multitrap import MultiTrap
from levisim.multiphysics.utils.shelf import DEFAULT_cavity_kwargs, DEFAULT_gas_kwargs
from levisim.core.units import kHz

mtrap = MultiTrap(num_traps=2, Cartesian_axes_per_trap=2,
                  gas_kwargs=DEFAULT_gas_kwargs, cavity_kwargs=DEFAULT_cavity_kwargs)
mtrap.is_stable                                        # False (built-in φ₂ = 90°)
[(Ω / kHz, rate) for Ω, rate in mtrap.unstable_modes]  # [(134.92..., 2676.7...)]
```

In parameter sweeps, always record `mtrap.max_growth_rate` alongside spectra.

## Stability of key presets

Summary for representative presets in {mod}`levisim.multiphysics.utils.shelf` under shelf kwargs
(`DEFAULT_gas_kwargs`, `DEFAULT_cavity_kwargs`: $\Delta/2\pi = -450$ kHz) vs constructor defaults
(`Gas()`, `Cavity()`: $\Delta/2\pi = -180$ kHz, stronger coupling):

| Preset (shape) | Shelf kwargs (`max Re λ`) | Constructor defaults (`max Re λ`) | Mechanism |
|---|---|---|---|
| Physical defaults (1×2) | stable ($-2712\text{ s}^{-1}$) | stable ($-7708\text{ s}^{-1}$) | Single particle; red-detuned cooling |
| Physical defaults (2×2, $\phi_2 = 90^\circ$) | **unstable** ($+2677\text{ s}^{-1}$, 134.9 kHz) | **unstable** ($+9232\text{ s}^{-1}$, 134.6 kHz) | Non-reciprocal phase coupling (set $\phi_2 = 30^\circ$ for stability) |
| `FORTRAN_toy_params` (8×2) | stable ($-96.8\text{ s}^{-1}$) | stable ($-262\text{ s}^{-1}$) | Equal phases; reciprocal coupling |
| `PHASE_EQUAL_toy_params` (4×2) | stable ($-302.7\text{ s}^{-1}$) | stable ($-898.8\text{ s}^{-1}$) | Equal phases; reciprocal coupling |
| `PHASE_DEPENDENT_toy_params` (2×2 / 3×2) | stable / **unstable** ($+626\text{ s}^{-1}$) | **unstable** ($+1093$ / $+1.76\times10^4\text{ s}^{-1}$) | Non-reciprocal phase coupling ($\propto \sin\Delta\phi$) |
| `OFF_NODE_toy_params_pairs` (2×3) | **unstable** ($+5.35\times10^5\text{ s}^{-1}$, 0 kHz) | **unstable** ($+4.67\times10^5\text{ s}^{-1}$, 38.7 kHz) | Strong $z$ coupling: the optical spring pulls $\Omega_z$ through zero (shelf) or the motion grows while it oscillates |
