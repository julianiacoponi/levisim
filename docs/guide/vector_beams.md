# Radially and azimuthally polarised light

A lens bends the rays of a beam towards its focus, and their polarisation turns with them. In a beam that is
polarised radially, the parts of the field across the axis cancel at the focus and those along the axis add up:
the focus is bright, and its light is polarised along the beam. In azimuthally polarised light the field from
opposite sides of the lens cancels everywhere on the axis: the focus is dark. A vortex half-wave plate makes the
one or the other from linearly polarised light, depending on the direction of the polarisation in front of it.

{class}`~levisim.physics.focussing_optics.FocussingOptics` calculates the focal field, and
{class}`~levisim.physics.vectorial_tweezer.VectorialTweezer` makes a trap of it. A silica nanoparticle has been
trapped and feedback-cooled in radially polarised light by Almeida et al., arXiv:2609.31068 (2026).

## The field

The incoming beam is a doughnut with the power of the Gaussian beam of the same waist $w_0$,

$$
\mathbf E_\text{in}(\rho) = E_0\,\frac{\sqrt 2\,\rho}{w_0}\,e^{-\rho^2/w_0^2}\;\hat{\boldsymbol\rho}
\quad \text{(radial)}, \qquad
\hat{\boldsymbol\varphi}\ \text{instead of}\ \hat{\boldsymbol\rho} \quad \text{(azimuthal)}.
$$

An aplanatic lens of focal length $f$ sends the light at $\rho = f\sin\theta$ to the focus at the angle $\theta$. With
$g(\theta) = \sqrt 2\,\frac{f\sin\theta}{w_0}\,e^{-f^2\sin^2\theta/w_0^2}\sqrt{\cos\theta}\,\sin\theta$ and the
prefactor $\Sigma = -\tfrac{i}{2} k f E_0 e^{-ikf}$ (`light.Σ`) the Richards–Wolf integrals are

$$
\begin{aligned}
\text{radial:} \quad
E_\rho &= 2i\Sigma \int_0^{\theta_\text{max}} g\,\cos\theta\, J_1(k\rho\sin\theta)\, e^{ikz\cos\theta}\, d\theta, \\
E_z &= -2\Sigma \int_0^{\theta_\text{max}} g\,\sin\theta\, J_0(k\rho\sin\theta)\, e^{ikz\cos\theta}\, d\theta, \\
\text{azimuthal:} \quad
E_\varphi &= 2i\Sigma \int_0^{\theta_\text{max}} g\, J_1(k\rho\sin\theta)\, e^{ikz\cos\theta}\, d\theta
\end{aligned}
$$

(Youngworth & Brown, *Opt. Express* **7**, 77 (2000)).

## The trap

A sphere much smaller than the wavelength is a dipole $\mathbf p = \alpha_\text{eff}\mathbf E$. The force on it and
the force noise of the photons that it scatters follow from the field and its derivatives:

$$
F_i = \tfrac14\,\mathrm{Re}(\alpha_\text{eff})\,\partial_i \lvert\mathbf E\rvert^2
+ \tfrac12\,\mathrm{Im}(\alpha_\text{eff})\,\mathrm{Im}(\mathbf E^*\!\cdot\partial_i\mathbf E),
$$

$$
S_{ij} = \tfrac{\hbar}{2}\,\mathrm{Im}(\alpha_\text{eff})\,\mathrm{Re}(\partial_i\mathbf E\cdot\partial_j\mathbf E^*)
+ \frac{\hbar k^5 \lvert\alpha_\text{eff}\rvert^2}{60\pi\varepsilon_0\varepsilon_r}
\big(2\,\delta_{ij}\lvert\mathbf E\rvert^2 - \mathrm{Re}(E_i E_j^*)\big).
$$

The first noise term comes from the photons taken from the beam, the second from the emission pattern of the
dipole. In radial light the dipole points along the beam and sends no light that way, which lowers the heating
along the beam.

```python
from levisim import Bead, FocussingOptics, FreeSpaceSimulation, Gas, Trap, VectorialTweezer
from levisim.core.units import kHz, mbar, mm, mW, nm, μs

light = FocussingOptics(polarisation='radial', λ=1064*nm, NA=0.77, w0=6*mm)
light.Power = 100*mW / light.transmission          # 100 mW behind the lens
tweezer = VectorialTweezer(light)
bead = Bead(r=70*nm, λ=1064*nm)

trap = Trap(fields=[tweezer], particle=bead, gas=Gas(P=1e-2*mbar))
print(trap.Ωx / kHz, trap.Ωz / kHz)                # 61.1 across and 24.1 along the beam
rates = tweezer.photon_recoil_heating_rates(bead, trap.Ωj)
print(rates['x'], rates['z'])                      # 2.4e4 and 9.0e4 phonons/s

sim = FreeSpaceSimulation(trap=trap, num_samples=20_000, Δt=0.2*μs,
                          RK_method='baoab', seed=1)

# with radiation pressure the particle rests behind the focus
pushed = Trap(fields=[VectorialTweezer(light, scattering_force=True)],
              particle=bead, linearisation_point='equilibrium')
print(pushed.linearisation_point[2] / nm)          # 194
```

The same sphere, lens and power with the three polarisations:

| Light | $\Omega_x/2\pi$, $\Omega_y/2\pi$ (kHz) | $\Omega_z/2\pi$ (kHz) | Recoil heating along $z$ (phonons/s) |
|---|---|---|---|
| linear along $x$ | 146, 174 | 45.7 | 1.7e5 |
| radial | 61, 61 | 24.1 | 9.0e4 |
| azimuthal | repelled from the axis, 136 | free | 0 |

## What to keep in mind

- **Power.** `Power` is that of the beam in front of the lens. An overfilled lens cuts off most of a doughnut,
  whose centre is dark: 96 % here, against 73 % of the Gaussian. `light.transmission` is the fraction that passes.
- **Small spheres.** The sphere is a point dipole. The exact (Lorenz–Mie) frequencies of a sphere of index 1.45
  in radial light and this lens are 1 % lower across the beam and 2 % higher along it at $kr = 0.5$, and 7 % lower and
  6 % higher at $kr = 1$, beyond which `Trap` gives a `LevisimWarning`. Particles that are not isotropic spheres raise a `ValueError`: the
  light would turn them, which the model leaves out.
- **Radiation pressure** is not part of the force unless you ask for it with `scattering_force=True`, as with a
  `Tweezer`.
- **Photon recoil** is part of the simulations, `Trap.theory` and `Trap.T_eff`, unlike that of a `Tweezer`. Set
  `tweezer.noise_in_simulation = False` to leave it out.
- **Azimuthal light** alone does not hold a particle in vacuum. It pushes it away from the axis and leaves it free
  along the beam, in the dark.
- **Quantities of a Gaussian beam** (`trap.tweezer`, `trap.U_depth`, `trap.z_eq`, `trap.photon_recoil_heating_rates`)
  raise a `MissingOpticalFieldError`. `VectorialTweezer` has its own `potential` and `photon_recoil_heating_rates`,
  and `trap.find_equilibrium()` works for any trap.
- **Speed.** There is no compiled kernel. The NumPy loop needs about 0.1 ms for each force, one per step with BAOAB and
  four with the default Runge–Kutta scheme.
