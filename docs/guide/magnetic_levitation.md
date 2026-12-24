# Magnetic levitation

Static magnetic fields can levitate diamagnetic particles (silica, graphite, bismuth, diamond)
against gravity without optical heating, or hold permanent magnets above a superconducting surface
via the Meissner effect. Both are implemented as `ForceElement` classes (`MagneticTrap` and
`MeissnerImagePlane`) inside `Trap(fields=[...])` (see
[Traps as sums of fields](../concepts/traps_as_fields.md)). Worked paper reproductions live in
[Slezak et al. (2018)](https://github.com/julianiacoponi/levisim/blob/main/notebooks/papers/magnetic/2018_slezak_magneto_gravitational_trap_njp.ipynb)
and
[Vinante et al. (2020)](https://github.com/julianiacoponi/levisim/blob/main/notebooks/papers/magnetic/2020_vinante_meissner_levitated_micromagnet_prapplied.ipynb);
the figures below come from `docs/guide/scripts/magnetic_levitation_example.py`.

## Diamagnetic energy, force, and stiffness

A particle of volume $V$ and volume susceptibility $\chi$ (`Material.χ_m`, scalar or 3×3 body-frame
tensor such as `PYROLYTIC_GRAPHITE`) in a static field $\mathbf{B}$ carries an induced moment
$\mathbf{m}_B = V\chi_\mathrm{eff}\mathbf{B}/\mu_0$ with potential energy

$$
U = -\frac{V}{2\mu_0}\,\mathbf{B}\cdot\chi_\mathrm{eff}\,\mathbf{B}, \qquad
\chi_\mathrm{eff} = \chi\,(\mathbb{1} + N\chi)^{-1},
$$

where $N = \mathrm{diag}(N_x, N_y, N_z)$ holds the shape demagnetising factors (`1/3` for a sphere,
`particle.depolarisation_factors` of the other shapes; pass `shape_correction=False` to use bare $\chi$).
`Trap` warns if the material has no susceptibility ($\chi_m = 0$, the default of a new `Material`), as the
trap then exerts no force. Rotating into the lab frame
($\chi_\mathrm{lab} = R\chi_\mathrm{eff}R^\mathsf{T}$), the analytic force and stiffness tensor
from the field Jacobian $J_{ij} = \partial B_i/\partial r_j$ and Hessian $H_{ijk}$ are

$$
F_k = \frac{V}{\mu_0}\sum_{ij} J_{ik}\,\chi_{ij} B_j, \qquad
K_{kl} = -\frac{\partial F_k}{\partial r_l} = -\frac{V}{\mu_0}\!\left[(J^\mathsf{T}\chi J)_{kl} + \sum_i (\chi\mathbf{B})_i H_{ikl}\right].
$$

Off-diagonal terms of $K$ enter `Trap.intra_trap_couplings` ($g_{xy}, g_{xz}, g_{yz}$ in
`MultiTrap`). An anisotropic $\chi_\mathrm{eff}$ (a graphite disc, or the demagnetising factors of a
rod) also gives the torque $\boldsymbol{\tau} = \mathbf{m}_B \times \mathbf{B}$ on the moment at the
particle's centre (`MagneticTrap.torque`). A rod or disc of isotropic susceptibility samples the
variation of $B^2$ over its volume as well. This finite-size torque is of first order in $\chi$, where
the demagnetising one is of second order, and turns the long axis towards the weaker confinement; `Trap`
adds it by default for a non-spherical particle (see
[Finite-size alignment torque](../concepts/rotation.md#torques-stiffness-and-noise)).

## Field sources

Any `MagneticFieldSource` (`levisim.physics.fields.magnetic_sources`) provides `B(r)`, `gradB(r)`,
and `hessB(r)` (vectorised over `(..., 3)`), placed via `centre` and `rotation`:

| Source | Field model | Derivatives |
|---|---|---|
| `LocalFieldExpansion(B0, gradient, curvature)` | Taylor field (`.axisymmetric(B0, B1, B2, axis)` enforces $\nabla\cdot\mathbf{B}=\nabla\times\mathbf{B}=0$) | exact |
| `MultipoleField({(l, m): a_lm}, r0)` | Real solid harmonics (Hsu et al., Sci. Rep. **6**, 30125 (2016)) | exact |
| `CurrentLoop(radius, current, centre, axis)` | Complete elliptic integrals (on-axis series for $\rho < 10^{-3}a$) | 4th-order central diff. (steps grow with the distance beyond $10\,a$) |
| `CoilPair(radius, current, separation, anti=True)` | `.anti_helmholtz` / `.helmholtz` coaxial loop pair | 4th-order central diff. |
| `CuboidMagnet(dimensions, remanence=, direction, ...)` | Closed-form uniformly magnetised block | exact $J$; diff. $H$ |
| `FieldSum([...])` or `source_a + source_b` | Superposition of arbitrary sources | sums |
| `CallableField(B, gradB=None, hessB=None, length_scale)` | User-supplied field callable | given or central diff. |

Force, stiffness, and eddy-current damping are quadratic in the total field, so a trap takes **one**
`MagneticTrap` (and one `EddyCurrentDamping`) with the sum of all sources: with a 20 mT bias coil along
$x$, a sphere in a 1000 T/m quadrupole moves 20 μm to the new field zero, which a separate element for
the bias would miss. A second magnetic element raises a `ValueError`.

Every parameter of a source can be assigned later, and the trap follows: after `coils.current = 30` a
`CoilPair` made with 10 A gives three times the field, so three times the trap frequency. Assign arrays
as a whole (`loop.centre = (0, 0, 1e-3)`); their elements are read-only. A `FieldSum` has no centre or
rotation of its own: move its sources.

## Levitation condition and `magnetic_trap_report`

Against gravity $g$ along $-\hat{\mathbf{h}}$, an isotropic diamagnet levitates where the field falls
upwards at the rate

$$
-B\,\frac{\partial B}{\partial h} = \frac{\mu_0 \rho g}{\lvert\chi_\mathrm{eff}\rvert}
$$

(the magnitude is `MagneticTrap.required_B_gradB`: ~2404 T²/m for silica, 707 T²/m for bismuth,
60 T²/m for pyrolytic graphite along its $c$-axis), independent of particle radius. A paramagnet
($\chi > 0$) is drawn to the stronger field and needs the opposite sign; the report gives
$\mathrm{sign}(\chi)\,B\,\partial B/\partial h$, which is positive where the field lifts the particle.

`Trap.magnetic_trap_report(r_guess=..., scan_range=...)` (and `magnetic_trap_report_str`) finds the
static equilibrium via vertical line scan plus Newton refinement, then reports field values,
`levitation_margin`, stiffness, normal modes, `eddy_damping_rates`, and escape barrier `trap_depth`.
By default `find_escape_saddle` finds the lowest way out of the cube of half-width `scan_range` around the
equilibrium: on a 3D grid first, then exactly, as an index-1 saddle of the static potential or as the
lowest pass through a face of the cube (`trap_depth_is_lower_bound`: the energy still rises there). Pass
`trap_depth_method='rays'` inside fast parameter sweeps to evaluate the upper bound along the normal-mode
rays instead. Between pole pieces the particle sags towards the lower one, so give the free space itself as
`bounds=(lower corner, upper corner)`; the depth and the margin then end where the particle does.

```python
from levisim.physics import Sphere, Trap
from levisim.physics.fields import CuboidMagnet, FieldSum, Gravity, MagneticTrap
from levisim.physics.materials import PYROLYTIC_GRAPHITE
from levisim.core.units import μm

L, gap, B_r = 500*μm, 300*μm, 1.23
source = FieldSum([
    CuboidMagnet((L, L, L), remanence=B_r, direction=(0, 0, 1), centre=(0, 0, -(gap + L)/2)),
    CuboidMagnet((L, L, L), remanence=B_r, direction=(0, 0, -1), centre=(0, 0, (gap + L)/2)),
])
trap = Trap(fields=[MagneticTrap(source), Gravity(direction=(0, 0, -1))],
            particle=Sphere(r=5*μm, material=PYROLYTIC_GRAPHITE))
print(trap.magnetic_trap_report_str(r_guess=(0, 0, 0), scan_range=100*μm))
```

```{levisim-plot} magnetic_levitation_field
:alt: Magnetic field magnitude between the two magnets with the equilibria of graphite and bismuth spheres
:fallback: guide/figures/magnetic_levitation_field.png

Field magnitude $|B(x, 0, z)|$ between two opposing 500 μm NdFeB blocks (300 μm gap) with the
levitation equilibria of 5 μm pyrolytic-graphite and bismuth spheres.
```

## Time-domain simulation and eddy-current damping

`FreeSpaceSimulation` integrates the full nonlinear force of magnetic, magneto-gravitational, and
hybrid magneto-optical traps. Set `linearisation_point='equilibrium'` (with `equilibrium_guess=...`)
and start `X0` at the equilibrium so `Trap.Ωj` and `SpectralDensityTheory` match the levitation
point. With `levisim[fast]` (Numba), `backend='auto'` compiles polynomial, loop, cuboid, and summed
sources for runs of at least $2^{14}$ steps (`CallableField` runs in NumPy; see
[Performance & Fortran backend](performance_and_fortran.md)).

```{levisim-plot} magnetic_levitation_psd
:alt: PSD of the simulated graphite sphere against report frequencies
:fallback: guide/figures/magnetic_levitation_psd.png

Simulated Welch PSD of the levitated 5 μm pyrolytic-graphite sphere at 0.1 mbar against the
linearised normal-mode frequencies from `magnetic_trap_report()`.
```

For a conducting sphere of radius $R$, density $\rho$, and conductivity $\sigma$ moving in field
gradient $J$ (quasi-static skin depth $\gg R$; Xiong et al., Commun. Phys. **8**, 80 (2025)),
induced eddy currents add velocity damping and matching thermal noise $2k_B T \gamma$:

$$
\Gamma_\mathrm{eddy} = \frac{\sigma R^2}{10\rho}\,J^\mathsf{T}J.
$$

Add `EddyCurrentDamping(source, position, conductivity=None, temperature=300)` to `Trap.fields`
(the default is the `Material.conductivity` of the particle). In an anisotropic conductor such as `PYROLYTIC_GRAPHITE`
($2\times10^5$ S/m in the sheets, 200 S/m across them) the currents of a field change along a principal axis $a$ flow in the
plane of the other two axes, and $2\sigma_b\sigma_c/(\sigma_b + \sigma_c)$ replaces $\sigma$ for this component of
$\dot{\mathbf B} = J\mathbf v$: a field that changes along the $c$ axis drives the currents of the sheets, one that
changes across it only those of 400 S/m. `Trap` and `FreeSpaceSimulation` use the diagonal of the tensor, i.e. the
damping along $x$, $y$ and $z$. In a trap whose axes are tilted against them the ring-down rates of the
normal modes differ (2.5 times for a quadrupole at 45°; `FreeSpaceSimulation` warns beyond 10 %), and
`RigidBodySimulation`, which has the full tensor, is the one to use. In a cavity, `MultiTrap` gives each
motion this damping and the noise of a conductor at `temperature`, next to the bath of the gas.

The currents brake the rotation as well: with an angular velocity $\boldsymbol\omega$ the sphere sees the
field change $\dot{\mathbf B} = J\mathbf v - \boldsymbol\omega\times\mathbf B$, and

$$
\mathbf F = -c\,J^\mathsf{T}\dot{\mathbf B}, \qquad
\boldsymbol\tau = c\,\mathbf B\times\dot{\mathbf B}, \qquad c = \tfrac{2\pi}{15}\sigma R^5 .
$$

A spin across the field decays at $\sigma B^2/4\rho$, whatever the radius (5.6 s⁻¹ for bismuth at 0.5 T);
a spin about the field is not braked. `RigidBodySimulation` includes this friction, its coupling to the
translation, and its thermal noise (`EddyCurrentDamping.rigid_body_friction_tensor`).

## Permanent magnets and superconductors (`MeissnerImagePlane`)

`MeissnerImagePlane` (`levisim.physics.fields`) models an infinite ideal type-I superconducting
plane acting on a particle's permanent magnetic moment $\boldsymbol{\mu}$ (`Particle.magnetic_moment`,
from a material with remanent magnetisation) via its image dipole:

$$
U(h, \boldsymbol{\mu}) = \frac{\mu_0\big(\lVert\boldsymbol{\mu}\rVert^2 + (\boldsymbol{\mu}\cdot\hat{\mathbf{n}})^2\big)}{64\pi h^3}.
$$

The image repels the magnet along the surface normal $\hat{\mathbf{n}}$ and torques
$\boldsymbol{\mu}$ parallel to the plane. Against gravity along $-\hat{\mathbf{n}}$ (Vinante et al.,
Phys. Rev. Applied **13**, 064027 (2020)), with the moment in its stable orientation *parallel* to the
surface, the equilibrium height (`meissner_levitation_height`), vertical frequency, and out-of-plane tilt
stiffness are

$$
h_0 = \left(\frac{3\mu_0\lVert\boldsymbol{\mu}\rVert^2}{64\pi m g}\right)^{1/4}, \qquad
\Omega_z^2 = \frac{4g}{h_0}, \qquad
\kappa_\mathrm{tilt} = \frac{2}{3} m g h_0.
$$

```python
from levisim.physics.fields import Gravity, MeissnerImagePlane, meissner_levitation_height
from levisim.physics import Material, Sphere, Trap
from levisim.physics.particle import body_axis_to_quaternion
from levisim.core.units import μm

ndfeb = Material(name='NdFeB', ρ=7430, magnetisation=8.6e5)  # A/m along body +z
# the magnet lies on its side: body z, and with it the moment, along x, parallel to the surface
magnet = Sphere(r=25*μm, material=ndfeb, orientation=body_axis_to_quaternion((1, 0, 0)))
h0 = meissner_levitation_height(magnet.magnetic_moment[2], magnet.m)          # 334 μm
trap = Trap(fields=[MeissnerImagePlane(normal=(0, 0, 1)), Gravity(direction=(0, 0, -1))],
            particle=magnet, linearisation_point=(0, 0, h0))
```

(In the default orientation the moment points along the surface normal: the repulsion is twice as strong,
the balance lies at $2^{1/4}h_0$, and the magnet tips over.)

`MeissnerImagePlane` provides both `force` and `torque` for 6-DOF `RigidBodySimulation` (NumPy
backend; see [Rotation](../concepts/rotation.md)). An infinite flat plane provides no lateral or
azimuthal confinement; real cylindrical-well traps add those from the side walls. Conversely, a
**superconducting sphere** in an external source field requires no separate element: use a material
with $\chi = -1$ in `MagneticTrap`, whose spherical demagnetising correction ($N = 1/3$) gives the
exact Meissner susceptibility $\chi_\mathrm{eff} = -3/2$.
