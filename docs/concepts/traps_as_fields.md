# Traps as sums of fields

A {class}`~levisim.physics.trap.Trap` combines a particle, a gas, and an ordered list of *force
elements* (`trap.fields`). Total stiffness, trap frequencies, intra-trap couplings, force noise, and
time-domain forces all sum over `trap.fields`, so optical, Paul, magnetic, dark-focus, and hybrid
traps share one unified interface. Magnetic fields are the exception: the force on a magnetisable
particle is quadratic in the *total* field, so the fields of several magnets or coils are added as
sources in one element, `MagneticTrap(source_a + source_b)`. A second `MagneticTrap` (or
`EddyCurrentDamping`) in the same trap raises a `ValueError`.

## Building a trap

```python
from levisim import Trap, Tweezer, Bead, Feedback, HarmonicPotential, Gravity
from levisim.core.units import kHz

# Shorthand: one tweezer + default feedback cold damping (2.1, 2.5, 0 kHz)
trap = Trap(tweezer=Tweezer(), bead=Bead())
trap.fields          # [Tweezer(...), Feedback(Γ_fbx=2.1 kHz, Γ_fby=2.5 kHz, Γ_fbz=0 kHz)]

# Explicit fields list (only the listed elements are present)
trap = Trap(fields=[Tweezer(), Feedback(2.1 * kHz, 2.5 * kHz)], particle=Bead())

# Hybrid trap: tweezer + external harmonic potential + gravity
hybrid = Trap(fields=[Tweezer(), HarmonicPotential([1e-6, 0, 0]), Gravity()], particle=Bead())
```

Shorthand vs explicit `fields=`:
- `Trap(tweezer=..., bead=...)` populates `fields = [tweezer, Feedback(Γ_fbx, Γ_fby, Γ_fbz)]`, adds
  `PhotonRecoil` when `photon_recoil=True`, appends `kicks`, and defaults to the experiment-specific
  directed noise factor $\beta = \sqrt{2}$.
- `Trap(fields=[...])` includes **only** the listed elements: no feedback damping unless a
  `Feedback` element (or `Γ_fbx/y/z`) is given, and no directed force noise unless `β` is passed.
- `trap.fields` is a plain Python list; properties like `trap.tweezer`, `trap.Γ_fbx`, `trap.kicks`,
  and `trap.photon_recoil` read and update the corresponding elements.

## The `ForceElement` interface

Every element subclasses {class}`~levisim.physics.fields.base.ForceElement` and implements:

| Method / attribute | Meaning | Units |
|---|---|---|
| `force(r, t, particle)` | Force at position $\mathbf r$ and time $t$ | N |
| `torque(r, t, particle, orientation)` | Torque about centre of mass (0 for isotropic sphere) | N·m |
| `potential(r, particle)` | Potential energy (for conservative elements) | J |
| `stiffness(r0, particle)` | $K_{ij} = -\partial F_i/\partial r_j$ at $\mathbf r_0$ (analytic or central difference) | N/m |
| `noise(particle)` | Two-sided force PSD matrix added by the element | N²/Hz |
| `damping_rates(particle)` | Linear damping rates $(\Gamma_x, \Gamma_y, \Gamma_z)$ giving $-\Gamma_j p_j$ | 2π·Hz |
| `is_optical`, `is_time_dependent` | Flags for optical-field lookup and secular averaging | bool |
| `simulation_group` | Kind of force: `'field'` (default), `'damping'`, `'kick'`, `'recoil'` or `'gravity'` ([below](#optical-only-quantities-and-time-domain-dispatch)) | str |
| `noise_in_simulation` | Whether the simulations in free space, `Trap.theory` and `Trap.T_eff` add `noise`: yes for a `PaulTrap`, an `EddyCurrentDamping` and a `VectorialTweezer`; no for a `Tweezer`, whose photon recoil is left out, with a `LevisimWarning` where it matters, until you set this to `True` | bool |

### Built-in force elements

| Element | Force / potential | Stiffness | Noise |
|---|---|---|---|
| `Tweezer` | Gradient force $\tfrac{1}{4}\mathrm{Re}(\alpha_\text{eff})\nabla\lvert E\rvert^2$ | Analytic at focus, central diff. elsewhere | Photon recoil $S_j$ |
| `VectorialTweezer(optics)` | Gradient force (and radiation pressure, if asked for) of the full focal field of a `FocussingOptics` with linear, radial or azimuthal polarisation, on a small sphere ([guide](../guide/vector_beams.md)) | Central differences | Photon recoil |
| `DarkFocusTweezer` | Gradient force of an optical bottle beam ($l=0, p=0/1$ LG superposition) on a sphere with $n_p < n_m$, the light averaged over its volume; no radiation pressure ([guide](../guide/dark_focus.md)) | Analytic (radial: harmonic for a finite sphere, zero for a point dipole at $\theta = \pi$) | — |
| `HarmonicPotential(K, centre)` | $-K(\mathbf r - \mathbf c)$ | $K$ | — |
| `Gravity(g, direction)` | $m_n g\,\hat{\mathbf d}$ | 0 | — |
| `Feedback(Γ_fbx, Γ_fby, Γ_fbz)` | $-\Gamma_{\text{fb},j}\,p_j$ | 0 | — (loop noise omitted) |
| `PhotonRecoil(tweezer)` | Radiation-pressure scattering force along $+z$ (`F_scattering`) | Central differences | — |
| `Kick` | $F_0(\cos\theta, \sin\theta, 0)$ while active | 0 | — |
| `PaulTrap(V_rf, Ω_rf, r0, U_dc, ...)` | Time-dependent RF + DC quadrupole force ([guide](../guide/paul_traps.md)) | Secular pseudopotential stiffness | Electrode noise $Q E_\text{noise}$ |
| `UniformElectricField(E)` | $Q\mathbf E$ | 0 | — |
| `MagneticTrap(source)` | Diamagnetic $-\nabla U$, $U = -(V/2\mu_0)\mathbf B\cdot\boldsymbol\chi_\text{eff}\mathbf B$ ([guide](../guide/magnetic_levitation.md)) | Analytic from $\mathbf B, \nabla\mathbf B, \nabla^2\mathbf B$ | — |
| `MeissnerImagePlane(surface_point, normal)` | Image-dipole repulsion & alignment for a permanent magnet above a superconductor ([guide](../guide/magnetic_levitation.md)) | Analytic | — |
| `EddyCurrentDamping(source, position)` | $-\Gamma_j p_j$ with $\Gamma = \sigma R^2 J^\top J / (10\rho)$; brakes the rotation too in `RigidBodySimulation` ([guide](../guide/magnetic_levitation.md)) | 0 | Thermal $2k_B T\gamma$ |

`Tweezer.noise` gives the photon-recoil PSD, a 3×3 matrix with the diagonal
$S_j = \frac{\pi\hbar}{15\varepsilon_0}\big(\frac{\|\boldsymbol\alpha_\text{eff}\hat{\mathbf e}\|E_0}{2\pi}\big)^2 k^5 c_j$
(heating rate $S_j / (2m_n\hbar\Omega_j)$ phonons/s, matching `Trap.photon_recoil_heating_rates`;
the weights $c_j$ are derived in [Particles, materials, and shapes](particles_and_materials.md#orientation)).
`Trap.field_noise_psd` sums all element noises alongside gas (`Sth`) and directed (`Sdir`) noise.

`MultiTrap` linearises the forces of all elements and takes their noise and friction as thermal baths next
to that of the gas (`Dimension.Γ_gas`, `Dimension.element_heating_rate`, `Dimension.bath_phonons`): the
electrode noise of a `PaulTrap`, the eddy currents of an `EddyCurrentDamping`, the photon recoil of a
`VectorialTweezer`. `Feedback` and the directed
noise $\beta$ are no thermal baths. The linear theory leaves them out, also the default ones of the
shorthand, and says so with a `LevisimWarning` if you ask for them in `trap_kwargs`; use
`FreeSpaceSimulation`, or `simulate(model='nonlinear', feedback=True)` for the damping.

Every tweezer of a trap heats: `Trap.field_noise_psd` and `Trap.photon_recoil_heating_rates` (which
`MultiTrap`, the nonlinear cavity model and `decoherence_budget` use) add the recoil of all optical
elements, each with its intensity at `trap.linearisation_point`. Light that a bead only scatters into the
cavity (`cavity_drive_tweezer`, amplitude $\zeta E_0$ with $\zeta$ = `cavity_drive_field_ratio`) adds
$\zeta^2$ times its focal recoil when its wavelength differs from that of the trap's tweezers; with the
same wavelength it is taken to be the trapping light, which is counted already. Two tweezers of one
wavelength in the same trap would interfere: `Trap` adds their forces and recoil as for independent beams
and says so in a `LevisimWarning`.

## Stiffness, frequencies, and intra-trap couplings

The total stiffness tensor sums the elements at `trap.linearisation_point` (default origin; pass
`linearisation_point='equilibrium'` to linearise at `Trap.find_equilibrium()`):

$$
\mathbf K = \sum_{e \in \text{fields}} \mathbf K^{(e)}(\mathbf r_0),
\qquad \Omega_j = \sqrt{K_{jj} / m_n},
\qquad g_{jk} = -\frac{K_{jk}\, x_{j,\text{zpf}}\, x_{k,\text{zpf}}}{\hbar}.
$$

`Trap.find_equilibrium(r_guess)` follows the static forces from `r_guess` (default: the origin) to the
point where they balance: the gravitational sag, the shift by radiation pressure, the levitation height
above a superconductor. It raises a `RuntimeError` when nothing balances them (the particle falls out of
the trap) and gives a `LevisimWarning` when the forces balance at a point that does not hold the particle
(a negative stiffness, e.g. at a saddle point). A search that cannot start at the origin, such as one
above a `MeissnerImagePlane` through the origin, needs a start:
`Trap(..., linearisation_point='equilibrium', equilibrium_guess=(0.5e-3, 0, 0))`.

Off-diagonal entries of $\mathbf K$ (from misaligned trap axes, e.g. a rotated `HarmonicPotential`
or hybrid field) are stored in `Trap.intra_trap_coupling_stiffness` and converted into `MultiTrap`'s
coupling convention ($\hat H/\hbar \ni -g_{jk}\hat q_j\hat q_k$) as `Trap.intra_trap_coupling_matrix`
and `Trap.intra_trap_couplings`. `MultiTrap` adds them automatically to `mechanical_coupling_matrix`
(disable with `intra_trap_couplings=False`).

## Optical-only quantities and time-domain dispatch

Optical quantities (`α_eff`, `Utw`, `U_depth`, `Ftw`, `F_scattering`, `z_eq`, `σ_scattering`, and the
cavity drive) query the first element with `is_optical=True`
(`trap.tweezer`). Calling them (or `photon_recoil_heating_rates`) on a non-optical trap raises
{class}`~levisim.physics.trap.MissingOpticalFieldError`. Note that `Utw` is the cycle-averaged dipole
potential $-\tfrac{1}{4}\mathrm{Re}(\alpha_\text{eff})|E|^2$ (whose negative gradient is `Ftw`).

A non-optical trap inside a cavity needs an explicit `cavity_drive_tweezer`, the light that the bead
scatters into the cavity. Give `MultiTrap` the trap's elements as `fields`, which replace its tweezer:

```python
from levisim import MultiTrap, Tweezer, Bead, HarmonicPotential
from levisim.core.units import degrees, mW

mtrap = MultiTrap(beads=[Bead()], trap_kwargs=[{
    'fields': [HarmonicPotential([2e-6, 1.5e-6, 1e-7])],
    'cavity_drive_tweezer': Tweezer(Power=1 * mW, θ=45 * degrees),
}])
```

The phase of the scattered light is the φ of the trapping tweezer (or `φn_dict`), also with a
`cavity_drive_tweezer`, whose own φ counts only where the trap has no light.

In {class}`~levisim.simulation.free_space.FreeSpaceSimulation` (see
[Stochastic simulations](../guide/stochastic_simulations.md)), forces are summed in a fixed
`simulation_group` order:

$$
\dot p_j = \sum F_j^\text{field} - (\Gamma_\text{th} + \Gamma_{\text{fb},j}) p_j
+ F_j^\text{kick} \;\big[+ F_z^\text{recoil}\big] \;\big[+ F_j^\text{gravity}\big].
$$

The `force` of an element that you write yourself, or of a subclass of a built-in element, acts in every
simulation, whichever `simulation_group` it has (`'field'` by default; another name raises a
`ValueError`). The group matters for two things: measured frequencies (`override_Ω_dict`) replace the
`'field'` forces only, and the equilibrium leaves out the `'kick'` ones. Such a force is evaluated a few times
per time step, so a pulse of your own must last several steps; the built-in `Kick` gives its whole momentum
also when it is shorter than one. The `damping_rates` of an element damp the momenta in the same way.

The compiled Numba kernel (`levisim.simulation.backends.numba_elements`) accelerates `Tweezer`,
`PaulTrap`, `MagneticTrap` (analytic sources), `HarmonicPotential`, `UniformElectricField`,
`Feedback`, `EddyCurrentDamping`, `Kick`, `PhotonRecoil`, and `Gravity`. Elements without a compiled
kernel (e.g. `VectorialTweezer`, `DarkFocusTweezer`, `MeissnerImagePlane`, `CallableField`, or custom subclasses), and
simulations, traps, tweezers and interactions of a subclass that replaces a force or another part of the time
loop, automatically fall back to the NumPy loop under `backend='auto'` (see
[Performance and Fortran](../guide/performance_and_fortran.md)). Element dispatch is frozen at the
start of a run, so do not mutate `trap.fields` mid-integration.
