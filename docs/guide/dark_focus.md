# Dark-focus optical bottle traps

{class}`~levisim.physics.dark_focus.DarkFocusTweezer` implements the structured dark-focus optical
bottle beam of Almeida et al., Phys. Rev. Lett. **131**, 163601 (2023)
(doi:10.1103/PhysRevLett.131.163601). Superposing a fundamental Gaussian mode $(l=0, p=0)$ and a
radial Laguerre–Gauss mode $(l=0, p=1)$ with relative phase $\theta$ (nominally $\pi$) and Gaussian
power fraction `gauss_weight` (nominally $0.5$) creates a zero-intensity dark focal core surrounded
in 3D by bright barriers at $\rho = \pm w_0$ and $z = \pm z_R$:

$$
w_0 = \frac{\lambda}{\pi\,\mathrm{NA}}, \qquad
z_R = \frac{n_m \lambda}{\pi\,\mathrm{NA}^2}, \qquad
W = 2 w_0, \qquad
H = 2 z_R.
$$

For a low-refractive-index particle ($m = n_p / n_m < 1$, such as silica $n_p = 1.45$ in clove oil
$n_m = 1.53$), the Clausius–Mossotti factor $\alpha = (m^2 - 1)/(m^2 + 2)$ is negative and the
gradient force repels the particle from bright light into the dark core. With the optional
finite-size Mie overlap factor $f_\mathrm{Mie} = [1 + (R/w_0)^2]^{-2}$ (`mie_overlap=True` by
default), the potential near the dark centre is intrinsically nonharmonic (quartic radially):

$$
V(\rho, z) \approx \frac{1}{2} k_z z^2 - k_{\rho z}\rho^2 z^2 + \frac{1}{4} k_\rho \rho^4,
$$

producing a flat-topped, non-Gaussian radial Boltzmann distribution with negative excess kurtosis
($\kappa_x < 0$).

## Recipe

```python
from levisim.physics import DarkFocusTweezer, Trap
from levisim.simulation import FreeSpaceSimulation
from levisim.core.units import μs

# Almeida et al. (2023) preset: 18 mW, 780 nm, NA = 0.46, 575 nm silica sphere in clove oil
dft, bead = DarkFocusTweezer.almeida2023_preset()
report = dft.analyze(bead, T=300.0, viscosity=1.55e-3)
print(report['status'], f"depth = {report['trap_depth_kT']:.1f} kBT, kurtosis = {report['kurtosis_x']:.2f}")
kz, krz, kr = dft.quartic_coefficients(bead)

# Compose as a ForceElement inside Trap for time-domain dynamics
trap = Trap(fields=[dft], particle=bead)
sim = FreeSpaceSimulation(trap=trap, num_samples=20_000, Δt=10*μs, seed=1)
```

```{levisim-plot} dark_focus_bottle
:alt: Dark-focus optical bottle potential heatmap and flat-topped quartic radial Boltzmann PDF

Almeida et al. (2023) preset (`DarkFocusTweezer.almeida2023_preset()`). **(a)** 2D optical bottle
potential $V(\rho, z)/k_B T$ showing the dark core enclosed by 3D bright barriers. **(b)** Radial
quartic potential $V(x, 0)$ and its flat-topped Boltzmann PDF $P(x)$ ($\kappa_x < 0$) compared with a
same-variance Gaussian.
```

## Key caveats

- **Trapping condition:** Requires $n_p < n_m$ ($\alpha < 0$), $\theta \approx \pi$, and balanced
  mode weights (`gauss_weight ≈ 0.5`); `dft.analyze(bead)` flags weak barriers ($< 3\,k_B T$),
  phase detuning, or attractive regimes ($n_p \ge n_m$).
- **Quartic centre:** At $\theta = \pi$, the radial harmonic stiffness vanishes at $\rho = 0$, so
  equilibrium confinement is set by $k_\rho \rho^4$ (overdamped corner frequency $f_{c,x}$ in
  `analyze()` uses the effective variance stiffness $k_\mathrm{eff} = k_B T / \langle x^2\rangle$).
- **Interactive lab:** Explore bottle profiles, phase detuning, Boltzmann PDFs, and kurtosis live
  in the **Structured Dark-Focus Tweezer** 3D lab (see [Interactive 3D web labs](../interactive_labs.md)).
