# Dark-focus optical bottle traps

{class}`~levisim.physics.dark_focus.DarkFocusTweezer` implements the structured dark-focus optical
bottle beam of Almeida et al., Phys. Rev. Lett. **131**, 163601 (2023)
(doi:10.1103/PhysRevLett.131.163601). Superposing a fundamental Gaussian mode $(l=0, p=0)$ and a
radial Laguerre–Gauss mode $(l=0, p=1)$ with relative phase $\theta$ (nominally $\pi$) and Gaussian
power fraction `gauss_weight` (nominally $0.5$) creates a zero-intensity dark focal core surrounded
in 3D by light, which is brightest at $\rho = w_0$ in the focal plane and at $z = \pm z_R$ on the axis:

$$
w_0 = \frac{\lambda}{\pi\,\mathrm{NA}}, \qquad
z_R = \frac{n_m \lambda}{\pi\,\mathrm{NA}^2}, \qquad
W = 2 w_0, \qquad
H = 2 z_R.
$$

For a low-refractive-index particle ($m = n_p / n_m < 1$, such as silica $n_p = 1.45$ in clove oil
$n_m = 1.53$), the Clausius–Mossotti factor $\alpha = (m^2 - 1)/(m^2 + 2)$ is negative and the
gradient force repels the particle from bright light into the dark core.

## The light a sphere feels

A sphere is not a point: it feels the light averaged over its volume,

$$
V(\mathbf r) = -\frac{2\pi n_m R^3}{c}\,\mathrm{Re}(\alpha)\,\langle I\rangle_R(\mathbf r),
\qquad
\langle I\rangle_R(\mathbf r) = \frac{3}{4\pi R^3}\int_{|\mathbf s| < R} I(\mathbf r + \mathbf s)\,d^3 s .
$$

This is the first Born (Rayleigh–Gans) order, in which every volume element is a small dipole in the
incident light. Force and stiffness are the derivatives of the same average. `mie_overlap=False`
gives the point dipole, $\langle I\rangle_R \to I$, which is right for $R \ll w_0$ only.

The average decides the shape of the trap. Across the beam the light grows as $\rho^4$ from the dark
centre, and $\langle\rho^4\rangle_R = \rho^4 + 1.6\,R^2\rho^2 + \text{const}$: a small sphere feels the
flat floor of a quartic well, a larger one a harmonic trap. At $\theta = \pi$ and equal powers

$$
V(\rho, z) \approx \text{const} + \frac{1}{2} k_x \rho^2 + \frac{1}{2} k_z z^2 - k_{\rho z}\rho^2 z^2
+ \frac{1}{4} k_\rho \rho^4,
\qquad k_x \to 0 \ \text{for}\ R \ll w_0 .
$$

A large sphere reaches into the bright wall while its centre is still in the dark. Its trap gets
shallower again, and it is gone when $R$ exceeds about $1.1\,w_0$. Silica in clove oil, 18 mW at 780 nm,
NA = 0.46 ($w_0$ = 540 nm):

| $R$ (nm) | escape barrier ($k_B T$) | $k_x$, $k_z$ (μN/m) | $x_\mathrm{rms}$, $z_\mathrm{rms}$ (nm) | radiation pressure / restoring force |
|---|---|---|---|---|
| 200 | 12.5 | 0.71, 0.34 | 73, 124 | 0.01 |
| 250 | 23.6 | 1.74, 0.57 | 49, 90 | 0.03 |
| 350 | 53.0 | 5.15, 1.00 | 29, 65 | 0.09 |
| 450 | 69.6 | 7.41, 1.06 | 24, 63 | 0.23 |
| 575 | 17.1 | 2.58, 0.46 | 42, 93 | 0.68 |
| 650 | no wall | – | – | – |

```{levisim-plot} dark_focus_bottle
:alt: Potential of a 250 nm silica sphere in the dark focus with its escape passes, and the light averaged over spheres of different radius

Silica in clove oil, 18 mW, NA = 0.46. **(a)** Potential of a sphere of 250 nm radius. The sphere does not
leave over the walls on the axes (35 and 67 $k_B T$) but between them, over a pass of 23.6 $k_B T$.
**(b)** Light averaged over the sphere in the focal plane. With growing radius the flat floor becomes
harmonic, and the wall gets lower until it vanishes.
```

## Recipe

```python
import numpy as np

from levisim.physics import Bead, DarkFocusTweezer, Trap
from levisim.physics.gas import Gas
from levisim.simulation import FreeSpaceSimulation
from levisim.core.units import mW, nm, μs

η, T = 1.55e-3, 300.0    # viscosity of the liquid [Pa·s] and temperature [K]

dft = DarkFocusTweezer(Power=18*mW, λ=780*nm, NA=0.46, n_medium=1.53)
bead = Bead(r=250*nm, λ=780*nm, εr=1.45**2)
report = dft.analyze(bead, T=T, viscosity=η)
print(report['status'], f"barrier = {report['trap_depth_kT']:.1f} kBT, x_rms = {report['x_rms'] / nm:.1f} nm")
k = dft.stiffness(None, bead)                       # 3x3, at the focus [N/m]
kz, krz, kr = dft.quartic_coefficients(bead)        # the other terms of the expansion

# As a ForceElement inside a Trap: the drag 6πηR of the liquid enters as a damping rate
Γ = 6*np.pi*η*bead.r / bead.m
trap = Trap(fields=[dft], particle=bead, gas=Gas.from_damping(Γ, bead, T=T))
sim = FreeSpaceSimulation(trap=trap, num_samples=50_000, Δt=4*μs, X0=np.zeros(6), RK_method='baoab', seed=1)
print(f'simulated x_rms = {np.std(sim.x.values) / nm:.1f} nm')
```

`Gas.from_damping` warns that such a damping is far beyond the pressures of a dilute gas. Here the
gas stands for the liquid, only its damping rate and temperature are used, and the warning can be ignored.

The time step resolves the trap ($\Omega\,\Delta t = 0.5$, where $\Omega = \sqrt{k_x/M}$) but not the drag
($\Gamma\,\Delta t = 240$), and the simulation warns about it. BAOAB then still draws the positions from the
right distribution, but its clock runs too fast: each step stands for $\Gamma\,\Delta t^2/2 = 0.48$ ms of the
motion in the oil. Take spectra of the overdamped motion from `analyze()`, or give the samples this time step.

## Key caveats

- **Radiation pressure is not in the model.** It pushes the sphere along the beam. For silica in clove oil it is
  a small correction up to $R \approx 300$ nm, but it reaches a tenth of the largest restoring force at
  360 nm and two thirds at 575 nm, where the real sphere rests well behind the focus, behind walls lower than
  those computed here, or is pushed out. `dft.scattering_force_estimate(bead)` gives its size,
  `analyze()` the ratio (`scattering_ratio`), with a `LevisimWarning` above 0.1.
- **Accuracy.** For the setting of the table and $R$ = 100–575 nm the radial wall is within 15 % of the
  exact Lorenz–Mie one, averaged over the directions along and across the polarisation. These two differ by
  about 10 % up to 450 nm and by 30 % at 575 nm; the model has no polarisation. Away from $\theta = \pi$ the
  15 % hold up to 400 nm; at 130° the wall of the 575 nm sphere comes out a third too high.
- **Trapping condition:** requires $n_p < n_m$ ($\alpha < 0$), $\theta \approx \pi$, and balanced
  mode weights (`gauss_weight ≈ 0.5`). `dft.analyze(bead)['status']` tells why nothing is trapped: a barrier
  below $3\,k_B T$, a sphere too large for the bottle, an open bottle (phase detuned or modes unbalanced),
  or attraction ($n_p \ge n_m$). With less light in the Gaussian mode the trap can be a ring around the axis
  (`rho_eq_m > 0`).
- **What `analyze()` returns:** `trap_depth_kT` is the escape barrier, the lowest pass out of the trap. The walls
  on the two lines through the minimum, `barrier_rho_kT` and `barrier_z_kT`, are higher. The
  spreads and the excess kurtosis belong to the coordinates $x$ and $z$ that a detector sees, and the
  corner frequencies to a harmonic trap with the same variance,
  $f_{c,x} = k_B T / (2\pi\gamma\langle x^2\rangle)$ with $\gamma = 6\pi\eta R$. A quartic well has an excess
  kurtosis of $-0.64$; a sphere of 100 nm at 120 mW reaches $-0.41$, one of 250 nm $0.00$.
- **Spheres only.** Other shapes raise a `ValueError`. For metals the complex index of the particle is used:
  gold is pulled out of the dark.
- **The experiment:** `DarkFocusTweezer.almeida2023_preset()` returns the sphere of Almeida et al. (575 nm). The paper
  states neither the power at the focus nor the viscosity of the oil: 18 mW and 1.55 mPa·s are levisim's choices, and
  corner frequencies are proportional to power over viscosity. The paper describes this sphere by a purely quartic
  radial potential (its Table I: $k_z = 3.86(6)\times10^{-7}$ N/m, $k_\rho = 2.26(7)\times10^{8}$ N/m³). The averaged
  light gives $k_z = 4.6\times10^{-7}$ N/m at 18 mW, but a harmonic radial trap, $k_x = 2.6\times10^{-6}$ N/m;
  so does the exact Lorenz–Mie force, with 2.6 and $3.3\times10^{-6}$ N/m along and across the polarisation.
- **Interactive lab:** Explore bottle profiles, phase detuning, Boltzmann PDFs, and kurtosis live
  in the **Structured Dark-Focus Tweezer** 3D lab (see [Interactive 3D web labs](../interactive_labs.md)).
