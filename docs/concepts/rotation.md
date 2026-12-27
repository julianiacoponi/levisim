# Rotation and libration

Non-spherical particles, birefringent spheres, and particles in elliptically polarised light
experience optical and electromagnetic torques. `levisim` models full rigid-body orientation with
unit quaternions (`Particle.orientation`) via {mod}`levisim.physics.rotation`, feeding two solvers:

- {class}`~levisim.simulation.rigid_body.RigidBodySimulation`: 6-DOF stochastic time domain
  (translation + rotation) for one particle;
- `MultiTrap`: linearised librational dimensions `'α'`, `'β'`, `'γ'` alongside `'x'`, `'y'`, `'z'`.

## Conventions

| Quantity | Convention |
|---|---|
| Orientation | Unit quaternion $q = (w, x, y, z)$, body → lab rotation matrix $\mathbf R(q)$ |
| Angular momentum | Body frame $\mathbf L_b$; $\boldsymbol\omega = \mathbf I^{-1}\mathbf L_b$; lab $\boldsymbol\omega_\text{lab} = \mathbf R\boldsymbol\omega$ |
| Librations | Small rotation $\boldsymbol\theta = (\theta_\alpha, \theta_\beta, \theta_\gamma)$ about **lab** axes $x, y, z$: $\mathbf R = e^{[\boldsymbol\theta]_\times}\mathbf R_0$ |
| Fields | Complex amplitudes $\mathbf E(t) = \mathrm{Re}(\mathbf E e^{-i\omega t})$; default tweezer propagates along $z$, polarised along $y$ |

For a $y$-polarised tweezer, `'α'` and `'γ'` are tilts of a particle's long axis out of the
polarisation towards $z$ and $x$, while `'β'` is unconfined rotation about the polarisation axis.

## Torques, stiffness, and noise

```python
from levisim.physics import Spheroid, Trap, Tweezer
from levisim.physics.particle import body_axis_to_quaternion

rod = Spheroid(a=70e-9, b=50e-9, orientation=body_axis_to_quaternion((0, 1, 0)))  # long axis ∥ y
trap = Trap(tweezer=Tweezer(), particle=rod)
trap.Ωθ            # {'α': ..., 'β': 0.0, 'γ': ...}, librational frequencies [2π·Hz]
trap.torque_stiffness_tensor, trap.Γrot_j, trap.libration_recoil_heating_rates
frequencies, axes = trap.libration_modes  # normal modes, for any orientation of particle and light
```

`Ωθ`, `θ_zpf` and `libration_recoil_heating_rates` describe librations about $x$, $y$ and $z$ one by one,
which is right when the principal axes of the particle and the polarisation lie along these axes. For
any other direction (a polarisation at 45° from $y$, say) they are coupled, and a `LevisimWarning`
points to `libration_modes`, the solutions of $\mathbf K\mathbf n = \Omega^2\mathbf I\mathbf n$.

| Element | Torque $\boldsymbol\tau$ | Stiffness $K_{ij} = -\partial\tau_i / \partial\theta_j$ |
|---|---|---|
| `Tweezer` | $\tfrac{1}{2}\mathrm{Re}(\mathbf p^*\times\mathbf E) - \frac{k^3}{12\pi\varepsilon_0}\mathrm{Im}(\mathbf p^*\times\mathbf p)$, $\mathbf p = \boldsymbol\alpha_\text{eff,lab}\mathbf E$ | Analytic derivative via $\partial_j\boldsymbol\alpha = \mathbf G_j\boldsymbol\alpha - \boldsymbol\alpha\mathbf G_j$ |
| `UniformElectricField` | $\mathbf p_0\times\mathbf E + (\boldsymbol\alpha_\text{static}\mathbf E)\times\mathbf E$ | $-(\mathbf G_j\mathbf p_0)\times\mathbf E - (\partial_j\boldsymbol\alpha\mathbf E)\times\mathbf E$ |
| Magnetic elements | $\boldsymbol\mu\times\mathbf B + \tfrac{V}{\mu_0}(\boldsymbol\chi\mathbf B)\times\mathbf B$ (see [Magnetic levitation](../guide/magnetic_levitation.md)) | Provided by each magnetic `ForceElement` |

Here $\mathbf G_j\mathbf v = \hat{\mathbf e}_j\times\mathbf v$ generates lab-axis rotations. The
two optical terms (Chaumet & Rahmani, Opt. Express **17**, 2224 (2009)) combine the alignment
torque of anisotropic $\mathrm{Re}\,\boldsymbol\alpha_\text{eff}$ with the **spin torque** of
circular or elliptical light (`Tweezer(polarisation=Tweezer.elliptical_polarisation(ψ, ζ))`,
$\hat{\mathbf e} = \cos\psi\,\hat{\mathbf e}_1 + i\sin\psi\,\hat{\mathbf e}_2$). A lossless
isotropic sphere feels zero spin torque, whereas a lossless anisotropic particle is spun up by
anisotropic scattering ($k^3 E_0^2(\alpha_1 - \alpha_2)^2 / (24\pi\varepsilon_0)$ in circular light).
For linear $y$-polarisation and principal axes aligned with the lab frame,
$K_{\alpha\alpha} \approx \tfrac{1}{2}E_0^2(\alpha_y - \alpha_z)$,
$K_{\gamma\gamma} \approx \tfrac{1}{2}E_0^2(\alpha_y - \alpha_x)$, and
$\Omega_j = \sqrt{K_{jj}/I_{jj}}$.

**Recoil torque noise.** Interference between the induced dipole and vacuum fluctuations produces
two-sided torque noise (Rudolph et al., Phys. Rev. A **103**, 043514 (2021), Eq. (31b)):

$$
\mathbf S_\tau = \frac{\hbar k^3}{12\pi\varepsilon_0}\,\mathrm{Re}(\mathbf M\mathbf M^\dagger),
\qquad M_{il} = \varepsilon_{ijk}\alpha_{lj}E_k + \varepsilon_{ijl}p_j,
$$

which vanishes for an isotropic sphere and reduces in the principal frame to
$\hbar k^3(\alpha_j - \alpha_k)^2(|E_j|^2 + |E_k|^2)/(12\pi\varepsilon_0)$. A particle that absorbs light
also gets the shot noise of the absorbed photons, for a sphere $\hbar^2$ times the absorption rate about
the axes across the polarisation (`levisim.physics.rotation`). Rotational gas damping
and diffusion $\mathbf D_\text{rot} = k_B T\,\boldsymbol\Gamma_\text{rot}\mathbf I$, a torque noise of
two-sided spectral density $2\mathbf D_\text{rot}$, follow Martinetz et al. (2018) (see
[Particles and materials](particles_and_materials.md)).

**Finite-size alignment torque.** Non-spherical particles sample the trap's intensity curvature over
their volume, adding the generalised Rayleigh–Gans potential
$U = \tfrac{1}{2}\mathrm{Tr}(\mathbf k\,\langle\mathbf r\mathbf r^\top\rangle)$ (Kamba et al., Nat.
Commun. **14**, 7943 (2023), Eq. (3)), which lifts the $\alpha$–$\gamma$ degeneracy of a particle
aligned with linear polarisation: for an ellipsoid with lab-aligned semi-axes $(p, q, r)$,
$\Omega_{lx}^2 = (\Omega_z^2 - \Omega_y^2)(q^2 - r^2)/(q^2 + r^2)$. The stiffness $\mathbf k$ of a
tweezer is proportional to the polarisability along the light, which turns with the particle, so the same
potential also reduces the alignment torque of the point dipole to the mean intensity over the particle, by
the factor $1 - 2\langle x^2/w_x^2 + y^2/w_y^2 + z^2/w_z^2\rangle$ with $w_z = \sqrt 2\,z_R$.

The same holds for a rod or disc of isotropic susceptibility in a `MagneticTrap`, whose energy density
$-\chi B^2/2\mu_0$ follows $B^2$ (to first order in $\chi$): the long axis turns towards the weaker
confinement. $\mathbf k$ is the summed stiffness of the tweezers and the magnetic trap at the
`linearisation_point`. Enabled by default for non-spherical shapes in such traps
(`Trap(finite_size_torque=True)`); pass `finite_size_torque=False` for pure point-dipole torques. Not
included: a `PaulTrap` (which acts on the charge distribution) and an anisotropic $\chi$ (pyrolytic
graphite), where only the torque $\mathbf m_B\times\mathbf B$ on the moment at the centre acts;
`finite_size_torque=True` warns if a trap has no element that it applies to.

## Time domain: `RigidBodySimulation`

```python
from levisim.simulation import RigidBodySimulation

sim = RigidBodySimulation(trap=trap, num_samples=200_000, Δt=5e-9, seed=1)
sim.traces['γ'], sim.lab_directions((0, 0, 1)), sim.angular_velocities_lab()
```

The 13-component state $(\mathbf r, \mathbf p, q, \mathbf L_b)$ evolves body-frame angular momentum
(keeping rotational friction and noise constant and additive) with lab-frame translation:

$$
\dot{\mathbf r} = \mathbf p/m, \quad
\dot{\mathbf p} = \mathbf F - \mathbf R\boldsymbol\Gamma_\text{cm}\mathbf R^\top\mathbf p + \boldsymbol\xi_p, \quad
\dot q = \tfrac{1}{2}q\otimes(0, \boldsymbol\omega), \quad
\dot{\mathbf L}_b = \boldsymbol\tau_b - \boldsymbol\omega\times\mathbf L_b - \boldsymbol\Gamma_\text{rot}\mathbf L_b + \boldsymbol\xi_L .
$$

The quaternion is renormalised after every step (`project_state`), and the tweezer force uses the
live orientation-dependent $\hat{\mathbf e}^*\cdot\boldsymbol\alpha_\text{eff}\cdot\hat{\mathbf e}$,
coupling translation and rotation. The gas noise includes the trap's directed force noise, as in
`FreeSpaceSimulation`: a `Trap(tweezer=...)` has $\beta = \sqrt 2$ unless it is given `β=0`.
Optional arguments: `recoil=True` (force and torque recoil noise; a `LevisimWarning` says when a run without it
misses more than 10 % of the energy of a motion), `power_modulation`,
`external_torque`, `external_force`, and compiled feedback helpers (`parametric_feedback`, `torque_drive`, `angular_damping`).

**Caveats:**
- Kasdin's RK4 scheme damps a libration numerically at the rate $\Omega^4\Delta t^3/12$; resolve the
  fastest libration with a few hundred steps per period when measuring heating or cooling rates. A spin at
  $\omega$ needs shorter steps too: it raises $\Omega$ in this rate by up to $\tfrac{3}{4}\omega$, 11 000 instead of
  900 1/s for an 85 nm × 50 nm spheroid that spins at $10^7$ rad/s at $\Delta t = 25$ ns. The free thermal rotation of a
  small rod gets the wrong energy from about 0.15 rad per step on. A sphere keeps the right thermal energy, but from
  about 0.7 rad per step on it loses its angular momentum in the lab more than 10 % faster than by friction, and a torque
  spins it up less. A `LevisimWarning` says when that matters for a run.
- The recoil noise is that of the initial orientation: the force noise stays fixed in the lab frame and the
  torque noise in the body frame, which is right for small librations. The gas noise follows the
  orientation.
- The gas also turns a dumbbell of unequal spheres that moves across its axis
  (`rotranslational_friction_matrix`). `Trap`, `MultiTrap` and `RigidBodySimulation` leave this coupling
  out. In a trap it averages out, because translations and librations have different frequencies; a free
  dumbbell with radii of 50 and 30 nm in 1 mbar has the decay rates 8105 and 11287 1/s across its axis,
  where they use 9148 (translation) and 10245 1/s (rotation).
- Measured frequencies (`Trap(override_Ω_dict=...)`) do not replace the forces and torques of the
  elements, which a `LevisimWarning` says; only the finite-size torque takes its curvature from them.
- With pure point-dipole torques and linear polarisation, conical angular momentum about the
  polarisation axis is conserved under intensity modulation alone, limiting single-channel
  parametric cooling of degenerate $\alpha,\gamma$ librations.

## Librational dimensions in `MultiTrap`

Pass a tuple of axis names to `Cartesian_axes_per_trap`:

```python
from levisim.multiphysics.multitrap import MultiTrap

mt = MultiTrap(num_traps=1, Cartesian_axes_per_trap=('x', 'y', 'z', 'α', 'γ'),
               beads=[rod], tweezers=[Tweezer()])
mt.labels   # ['x1', 'y1', 'z1', 'α1', 'γ1']
```

Each librational dimension uses $I_{jj}$ in place of $m$ ($\theta_\text{zpf} = \sqrt{\hbar/(2I\Omega)}$),
torque stiffness (including static cavity shifts when enabled), rotational gas damping, and recoil
torque heating. Coherent-scattering couplings come from rotating $\boldsymbol\alpha(\boldsymbol\theta)$
in $U_\text{CS}$ (`coherent_scattering.librational_expansion`):

$$
U_\text{CS} = -E_d E_0\,\mathrm{Re}\big(\alpha_c^* F(\mathbf r)\,s(\boldsymbol\theta)\big),
\quad s(\boldsymbol\theta) = \mathbf e_c\cdot\boldsymbol\alpha(\boldsymbol\theta)\cdot\hat{\mathbf e},
\qquad
G_j = \frac{E_d E_0}{2\hbar}\cos\Phi\,\partial_j s\;\theta_{\text{zpf},j}.
$$

Librations couple maximally at the cavity **antinode** ($\cos\Phi$), whereas $x, y$ translations
couple at the node ($\sin\Phi$). Because `MultiTrap` models one cavity mode polarised in the
$x$–$y$ plane ($\mathbf e_c$), rotation about $x$ (`'α'`) scatters into the unmodelled $z$-polarised
mode and has zero light coupling.

**Linear-model caveats:** lab-frame inertia and rotational damping are assumed diagonal (warning if
principal axes are tilted); unconfined rotations (e.g. `'β'` in linear light) raise `ValueError`;
a static torque at the reference orientation is reported in a `LevisimWarning`, without rotating the particle.

```{levisim-plot} rotation_libration_psd
:alt: Libration PSD of a 70:50 nm spheroid comparing RigidBodySimulation, Brownian Lorentzian, and MultiTrap
:fallback: concepts/figures/rotation_libration_psd.png

Libration $\gamma$ of a 70:50 nm spheroid aligned with $y$ in 10 mbar, 3 K gas: Welch PSD of
`RigidBodySimulation`, analytic thermal Lorentzian ($\Omega_\gamma/2\pi = 829.7$ kHz with default
finite-size torque), and `MultiTrap` $\gamma_1$ spectra (both `brownian_bath=True` and RWA bath).
```
