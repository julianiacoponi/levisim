# The system and its conventions

This page fixes the notation used across `levisim` and these docs. The equations match the
{class}`~levisim.multiphysics.enums.quantum_linear_theory_method.QuantumLinearTheoryMethod`
reference docstring.

## The system

$N_\text{p}$ particles are trapped inside one optical cavity. Each particle $n$ moves along up to
three Cartesian axes $j \in \{x, y, z\}$ (and optionally librational axes $\alpha, \beta, \gamma$;
see [Rotation and libration](rotation.md)). Each modelled degree of freedom ("dimension") $j_n$ is
a harmonic oscillator with annihilation/creation operators $\hat b_{j_n}, \hat b_{j_n}^\dagger$,
angular frequency $\Omega_{j_n}$, mass $m_n$ (or moment of inertia $I_{j_n}$), and damping rate
$\Gamma_{j_n}$. Coherent scattering couples every dimension to one cavity mode $\hat a$ of
linewidth $\kappa$. For $N$ total dimensions there are $2N + 2$ operators. With physical
parameters, $\Omega_{j_n}$ includes the static cavity shift (see
[Static cavity shifts](static_cavity_shifts.md)) and sets the zero-point fluctuation.

In the frame rotating at the tweezer frequency $\omega_\text{tw}$,

$$
\hat H/\hbar = -\Delta\,\hat a^\dagger \hat a + \sum_{j_n} \Omega_{j_n} \hat b_{j_n}^\dagger \hat b_{j_n}
- \sum_{j_n} \hat q_{j_n} \hat L_{j_n} - \sum_{j_n < k_m} g_{j_n k_m}\, \hat q_{j_n} \hat q_{k_m},
$$

with $\hat q_{j_n} \equiv \hat b_{j_n} + \hat b_{j_n}^\dagger$ and
$\hat L_{j_n} \equiv G_{j_n} \hat a^\dagger + G_{j_n}^* \hat a$. The light-mechanics couplings
$G_{j_n} = g_{j_n} e^{i\phi_n}$ carry the tweezer phase $\phi_n$ of particle $n$. Direct mechanical
couplings $g_{j_n k_m}$ (from static cavity terms, misaligned trap axes, or inter-particle
interactions) enter the equation of motion of $\hat b_{j_n}$ as $+i\sum_{k_m} g_{j_n k_m}\hat q_{k_m}$.
They need not be symmetric, but a non-reciprocal coupling must come with quantum noise (see
[Direct couplings](calculation_methods.md#direct-couplings-between-dimensions)).

**Detuning.** $\Delta \equiv \omega_\text{tw} - \omega_\text{c}$ (tweezer minus cavity resonance),
so a red-detuned cooling drive has $\Delta < 0$ and the cavity Hamiltonian term is
$-\hbar\Delta\,\hat a^\dagger \hat a$. The default cavity in {mod}`levisim.multiphysics.utils.shelf`
has $\Delta = -2\pi \times 450$ kHz.

**Quantum Langevin equations.** With input noises $\hat a_\text{in}$ and $\hat b_{j_n,\text{in}}$,

$$
\begin{aligned}
\dot{\hat a} &= (+i\Delta - \kappa/2)\,\hat a + i \sum_{j_n} G_{j_n} \hat q_{j_n} + \sqrt{\kappa}\, \hat a_\text{in}, \\
\dot{\hat b}_{j_n} &= (-i\Omega_{j_n} - \Gamma_{j_n}/2)\,\hat b_{j_n} + i \hat L_{j_n} + i \sum_{k_m} g_{j_n k_m} \hat q_{k_m} + \sqrt{\Gamma_{j_n}}\, \hat b_{j_n,\text{in}},
\end{aligned}
$$

and their Hermitian conjugates. Collected into
$\hat{\mathbf c} = (\hat a, \hat a^\dagger, \ldots, \hat b_{j_n}, \hat b_{j_n}^\dagger, \ldots)^\top$,
they read $\dot{\hat{\mathbf c}} = \mathbf A \hat{\mathbf c} + \hat{\mathbf c}_\text{in}$, where
$\mathbf A$ is `MultiTrap.drift_matrix`.

## Fourier convention and susceptibilities

With $f(t) = \int \frac{d\omega}{2\pi}\, e^{-i\omega t} f(\omega)$ ($d/dt \to -i\omega$),

$$
\hat{\mathbf c}(\omega) = \mathbf T(\omega)\, \hat{\mathbf c}_\text{in}(\omega),
\qquad \mathbf T(\omega) \equiv (-i\omega \mathbf I - \mathbf A)^{-1}.
$$

The optical and mechanical susceptibilities are

$$
\chi_\text{c}(\omega) \equiv \frac{1}{\kappa/2 - i(\omega + \Delta)}, \qquad
\chi_{j_n}(\omega) \equiv \frac{1}{\Gamma_{j_n}/2 - i(\omega - \Omega_{j_n})}.
$$

Because the Fourier transform of $\hat a^\dagger(t)$ is $[\hat a(-\omega)]^\dagger$, creation
operators pick up the conjugate susceptibility at $-\omega$, written out in full as
$\chi^*(-\omega)$:

$$
\hat a(\omega) = \chi_\text{c}(\omega)\big[\,i\textstyle\sum G_{j_n} \hat q_{j_n} + \sqrt{\kappa}\,\hat a_\text{in}\big],
\qquad
\hat a^\dagger(\omega) = \chi_\text{c}^*(-\omega)\big[-i\textstyle\sum G_{j_n}^* \hat q_{j_n} + \sqrt{\kappa}\,\hat a_\text{in}^\dagger\big],
$$

with $\chi_\text{c}^*(-\omega) = [\kappa/2 - i(\omega - \Delta)]^{-1}$. A mechanical position
responds through $\mu_{j_n}(\omega) \equiv \chi_{j_n}(\omega) - \chi_{j_n}^*(-\omega)$ (`dim.μm`).

## Units

- **Angular frequencies** [rad/s] are used everywhere. In {mod}`levisim.core.units`, `Hz = 2π` and
  `kHz = 2π × 10³` rad/s: multiply by `kHz` to convert ordinary kHz to angular frequency, and divide
  by `kHz` to convert back. Docstrings mark angular frequencies `[2π·Hz]`.
- **Dimensionless positions** are in units of zero-point motion:
  $\hat x_{j_n} = x_{\text{zpf},j_n} \hat q_{j_n}$ with
  $x_{\text{zpf},j_n} = \sqrt{\hbar / (2 m_n \Omega_{j_n})}$ and $\langle \hat q^2 \rangle = 2n + 1$
  for a thermal state of $n$ phonons.
- **Optical fields** are in photon-number units: $\hat a_\text{in}$ has correlation weight
  $n_\text{c} + 1$ ($n_\text{c} = 0$ for vacuum shot noise), so homodyne spectra are in shot-noise
  units.

## Spectral densities

All frequency-domain spectra are **two-sided** functions of $\omega \in (-\infty, \infty)$ (default
`ω_range` spans $\pm 2\pi \times 400$ kHz) and **not symmetrised**:

$$
S_{AA}(\omega) = \int dt\, e^{i\omega t} \langle \hat A(t) \hat A(0) \rangle,
\qquad
\int_{-\infty}^{\infty} \frac{d\omega}{2\pi}\, S_{AA}(\omega) = \langle \hat A^2 \rangle .
$$

Each spectrum sums $\eta_\text{noise}\,|\hat A[\text{noise}]|^2$ over the $2N + 2$ input noises,
with occupation weights $\eta = (n_\text{c} + 1, n_\text{c}, \ldots, n_{j_n} + 1, n_{j_n}, \ldots)$
(`MultiTrap.quantum_factor_per_noise_operator`). Two immediate consequences:

- **Normalisation:** $\int S_{qq}\, d\omega/(2\pi) = \langle \hat q^2 \rangle = 2n + 1$, matching
  the Lyapunov covariance of {mod}`levisim.multiphysics.covariance`.
- **Sideband asymmetry:** the positive-frequency peak carries $n + 1$ and the negative-frequency
  peak carries $n$, so $S_{qq}(+\Omega)/S_{qq}(-\Omega) = (n + 1)/n$.

```{levisim-plot} conventions_sideband_asymmetry
:alt: Two-sided quantum position spectrum showing Stokes and anti-Stokes sideband asymmetry

Two-sided position PSD $S_{qq}(\omega)$ for one cavity-cooled $x$ motion at ultra-high vacuum
($10^{-9}$ mbar, $\Delta = -\Omega_x$): the Stokes peak at $+\Omega$ carries weight $n + 1$ while
the anti-Stokes peak at $-\Omega$ carries weight $n$, and $\int S_{qq}\,d\omega/(2\pi) = \langle q^2 \rangle = 2n + 1$.
```

To convert to a **one-sided** physical displacement PSD in m²/Hz ($f > 0$), fold and rescale:

$$
S^{(1)}_{xx}(f) = x_\text{zpf}^2\,\big[S_{qq}(2\pi f) + S_{qq}(-2\pi f)\big],
\qquad
\int_0^\infty S^{(1)}_{xx}(f)\, df = \langle \hat x^2 \rangle .
$$

Passing `zpf_scaled=False` to the position-spectrum methods applies $x_\text{zpf}^2$ without folding.

## Detection

With input-output relation $\hat a_\text{out} = -\sqrt{\kappa}\,\hat a + \hat a_\text{in}$ and
quadratures $\hat A_\text{out} = \hat a_\text{out} + \hat a_\text{out}^\dagger$,
$\hat P_\text{out} = i(\hat a_\text{out} - \hat a_\text{out}^\dagger)$:

- **Homodyne quadrature (`MultiTrap.homodyne_spectrum`):** for local-oscillator angle
  $\theta = $ `cavity.θhom` ($0$ by default, $\pi/4$ in the shelf's `DEFAULT_cavity_kwargs`),

  $$
  \hat h(\omega) = \hat A_\text{out}(\omega)\cos\theta + \hat P_\text{out}(\omega)\sin\theta
  = \hat a_\text{out}(\omega)\, e^{+i\theta} + \hat a_\text{out}^\dagger(\omega)\, e^{-i\theta}.
  $$

- **Heterodyne spectrum (`MultiTrap.heterodyne_spectrum`):** returns the single-operator PSD
  $S_\text{het}(\omega) \equiv S_{a_\text{out} a_\text{out}}(\omega) = \langle |\hat a_\text{out}(\omega)|^2 \rangle$
  in the local-oscillator frame ($\Omega_\text{het} = 0$). A real heterodyne detector with the local
  oscillator detuned by $\Omega_\text{het}$ beats both sidebands, giving
  $S_{a_\text{out} a_\text{out}}(\omega + \Omega_\text{het}) + S_{a_\text{out}^\dagger a_\text{out}^\dagger}(\omega - \Omega_\text{het})$;
  that shifted two-sideband record is computed in the time domain by
  {class}`~levisim.simulation.records.Heterodyne` (using `cavity.Ωhet`) inside
  {class}`~levisim.simulation.cavity.CavitySimulation` (see
  [Cavity simulations](../guide/cavity_simulations.md)).
