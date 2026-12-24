# levisim.ga: levisim's fields in geometric algebra

<p align="center">
  <picture>
    <source media="(prefers-color-scheme: dark)" srcset="../../docs/_static/brand/idents/ga_ident_dark.gif">
    <img src="../../docs/_static/brand/idents/ga_ident_light.gif" width="320" alt="The levisim logo becomes the g wedge a logo: the letters of levisim are lifted away on red laser beams, the v turns half round into an orange wedge with a pearl at its apex, and an italic g and a drop in on either side of it, inside a ket">
  </picture>
</p>

`levisim.ga` restates eleven pieces of levisim's physics with
[numga](https://github.com/EelcoHoogendoorn/numga) (geometric algebra with extensors on NumPy; gallery at
[numga.org](https://numga.org/)), in the oriented style of numga's own articles and examples, and
checks each against the vector-calculus code that levisim already has. It is optional:
`pip install "levisim[ga]"`. Nothing else in levisim imports it.

[![Eleven scenes of levisim in geometric algebra](../../docs/ga/media/contact_sheet.jpg)](../../docs/ga/index.html)

| | Scene | Module | Checked against |
|---|---|---|---|
| 1 | Anatomy of a tweezer focus | `tweezer_focus` | `FocussingOptics` (E, H and S to 15 digits) |
| 2 | The Paul trap | `paul_trap` | `PaulTrap.force`, `mathieu_characteristic_exponent` |
| 3 | Diamagnetic levitation | `diamagnetic` | `MagneticTrap` force, energy and stiffness |
| 4 | The dark focus | `dark_focus` | `DarkFocusTweezer.normalized_intensity` |
| 5 | Four traps, one grammar | (the four above) | levisim's frequencies for each trap |
| 6 | Coherent scattering into a cavity | `coherent_scattering` | `scattering_amplitude`, the Larmor power |
| 7 | The bright mode of an array | `array_modes` | eigenvalues of `MultiTrap.drift_matrix` (to 1e-12 kHz) |
| 8 | A directional noise bath | `directional_noise` | `SpectralDensityTheory` (S_xx, S_yy, S_xy, Q_xy) |
| 9 | Optical binding | `optical_binding` | `interactions.optical_binding.dipole_field` |
| 10 | Libration and rotation | `libration` | `optical_torque`, `Trap.Ωθ` |
| 11 | Entangled by gravity | `gravity_entanglement` | `MultiTrap` with `NewtonianGravity`, `multiphysics.covariance` |

The interactive page is [`docs/ga/index.html`](../../docs/ga/index.html): one scene at a time from a
menu, in a day or a night theme, with presets taken from the published experiments that levisim
reproduces. A film of each scene is in [`docs/ga/media/`](../../docs/ga/media/). The page's data is
exported by `docs/guide/scripts/ga/export_scenes.py`, the films are that page recorded by
`docs/guide/scripts/ga/film_scenes.py`, and the tests are in `tests/test_ga.py`.

Each scene links to the web lab that simulates the same physics, and each lab links back: a
timetable of the eleven scenes is taped to the lab's door (`levisim/web/static/shared/ga_timetable.js`).
Presets marked UCL are from papers of the UCL optomechanics groups: Millen et al. (2015) and Fonseca
et al. (2016) for the Paul trap, Rahman and Barker (2017) and Rademacher et al. (2022) for the
tweezer and for alignment and rotation, Toroš et al. (2021) and Pontin et al. (2023, twice) for the
cavity, Gosling et al. (2024) for the directional bath, Iacoponi et al. (2026) for arrays. The
Paul-trap q for Millen et al. is worked out from the secular and drive frequencies the paper states.

## How the translation is written

`levisim.ga` follows the practice set out in numga's articles
[Why orientation](https://github.com/EelcoHoogendoorn/numga/blob/main/articles/orientation.md) and
[Complementarity](https://github.com/EelcoHoogendoorn/numga/blob/main/articles/complementarity.md).
Every quantity has a grade and an orientation fixed by how it is constructed, and both are in its
type. Extrinsic elements (`+`) measure, generate and exponentiate; intrinsic ones (`-`) are carried.
In the spacetime algebra (x+, y+, z+, t−) of `levisim.ga.algebra`:

| Type | Grade and orientation | What it holds |
|---|---|---|
| `Covector` | `Vector+` | wavefronts and wavevectors, slopes, the planes x, y, z, t that read a coordinate |
| `Field` | `Bivector+` | the electromagnetic field: three magnetic planes and three electric ones |
| `Rate` | `Bivector+` | a rate of turning, the generator of a rotation |
| `Direction` | `Antivector-` | positions, displacements, dipole moments, forces |
| `Excitation` | `Antibivector-` | a medium's answer to a field; every patch that a field is read on |
| `Torque` | `Antibivector-` | the patch that pairs with a rate to give power |

An electric field is never a vector. It is the part of the field on the planes that contain time,
and an observer reads it along a direction by pairing the field with the patch which that direction
sweeps out in time. Every scalar measurement has the same form, an extrinsic factor `&` an
intrinsic one (the regressive product), and needs no metric:

```python
time = -mv.t.dual()                                  # [] Antivector-
axes = stack((mv.x, mv.y, mv.z)).dual()              # [3] Antivector-
E_along = field & (direction & time)                 # [] Scalar+
ZH_on = field & plane.dual()                         # [] Scalar+
energy_of_a_dipole = field & (dipole & time)         # [] Scalar+
power = rate & torque                                # [] Scalar+
```

The metric of spacetime enters once, in the vacuum's map from a field to its excitation,
`vacuum = Field.dual()`. What levisim computes with a separate formula each then follows from the
pair of field and excitation:

| levisim | Vector calculus | Here | `levisim.ga.algebra` |
|---|---|---|---|
| `FocussingOptics._I_focus`, `Trap.Utw` | $`\tfrac12\lvert\mathbf{E}\rvert^2`$ | the field read on the patch of the dipole it induces | `dipole_energy` |
| `FocussingOptics._S_focus` | $`\tfrac12\,\mathrm{Re}(\mathbf{E}\times\mathbf{H}^*)`$ | the stress-energy map applied to the observer's time, read by the planes x, y, z | `mean_energy_flow` |
| energy density | $`\tfrac14(\lvert\mathbf{E}\rvert^2 + \lvert Z\mathbf{H}\rvert^2)`$ | the same current, read by the slice t | `mean_energy_flow` |
| (not in levisim) | $`\tfrac12(\lvert\mathbf{E}\rvert^2 - \lvert Z\mathbf{H}\rvert^2)`$ | minus half of `field & vacuum(field*)` | `mean_invariants` |
| (not in levisim) | $`\mathrm{Re}(\mathbf{E}\cdot Z\mathbf{H}^*)`$ | half of `field & field*`: an intrinsic scalar, reversed by a mirror | `mean_invariants` |
| `Tweezer.spin_density` | $`\mathrm{Im}(\mathbf{E}^*\times\mathbf{E})`$ | the patch `E* & E` swept by the electric direction | `spin_patch` |

Three conventions keep this honest. Time-harmonic fields stay complex phasors with levisim's
exp(−iωt), and the phasor's i (a turn in time) is kept apart from the geometry; `snapshot(field, φ)`
gives the real field at one phase of the cycle. Coordinates enter once, in constructors such as
`direction` and `faraday`, and leave once, through readings such as `components`, `electric` and
`magnetic`; nothing in between unpacks an array. And the tests include the mirror test of the
orientation article: reflecting a field and what it is read with leaves every ordinary scalar as it
was, reverses the electric readings across the mirror and not the magnetic ones, and changes the
sign of E·ZH.

## The scenes

### Tweezer focus (`tweezer_focus`)

`FocussingOptics` evaluates the Richards-Wolf integrals I00, I01, I02 (Novotny & Hecht, §3.6) and
assembles E and H component by component. (The page evaluates the same integrals in the browser, so
that the numerical aperture can be a slider, and checks them against `levisim.ga` when it loads.)
Here the three integrals weight three fields, each with a plain meaning:

```python
radial = (mv.xy * (-φ / 2)).exp() >> mv.x                                      # [...] Vector+
field = I00 * (mv.x ^ (mv.t - mv.z))                                           # the beam itself
field += I02 * (turn_twice >> (mv.x ^ (mv.t + mv.z)))                          # the beam reversed, turned by 2φ
field += -2j * I01 * ((radial | mv.x) * (mv.z ^ mv.t) + (mv.x ^ radial))       # the part along the axis
```

- A plane wave is `e ^ (t - n)`, the wedge of its polarisation plane with its wavevector, and it is
  null because its wavevector is. A focus is a sum of plane waves over the cone of the lens, and
  the sum is not null: `field & vacuum(field*)` maps where the light is electric and where magnetic,
  balanced on the axis, electric beside it along the polarisation, magnetic across it.
- In the part along the axis the electric field tips where the polarisation points out of the ring
  of the lens, and the magnetic field where it runs around it.
- That part is a quarter cycle out of step with the rest, so the electric direction turns. The
  patch it sweeps, `E* & E`, is intrinsic like every angular momentum, with opposite senses on the
  two sides of the axis.
- The total energy density of the focal spot is round; its electric part is elongated along the
  polarisation (838 × 701 nm FWHM at NA 0.77) and its magnetic part across it. The bead feels the
  electric part, which is why levisim's tweezer has two different waists.

### Coherent scattering (`coherent_scattering`)

A. Pontin, H. Fu, J. H. Iacoponi, P. F. Barker and T. S. Monteiro, *Controlling mode orientations
and frequencies in levitated cavity optomechanics*, Phys. Rev. Research **5**, 013013 (2023),
[doi:10.1103/PhysRevResearch.5.013013](https://doi.org/10.1103/PhysRevResearch.5.013013);
J. H. Iacoponi, M. Rademacher and T. S. Monteiro, *Nanoparticle arrays levitated in a cavity for
quantum sensing*, Phys. Rev. Research **8**, 033286 (2026),
[doi:10.1103/wrd3-t5cf](https://doi.org/10.1103/wrd3-t5cf).

The dipole moment is a direction, and so is the line of sight. The exact dipole field is built from
the dipole mirrored in the wavefront, as in numga's own example of induced dipoles:

```python
mirrored = (sight >> Direction)(dipole)                                        # [...] Antivector-
field = radiation * field_along((dipole + mirrored) / 2)                       # radiated electric part
field += radiation * (1 - 1 / (1j * k * r)) * (sight.dual_inverse() ^ dipole.dual_inverse())   # magnetic part
field += near * field_along((dipole - 3 * mirrored) / 2)                       # near field
```

The magnetic field is the meet of the wavefront with the dipole's plane. Reading the energy current
of this field with the wavefront at each point of a sphere of any radius returns the Larmor power
(`radiated_power`).

The cavity mode is two plane waves, `e ^ (t ∓ d) / 2` with phases exp(±iu), u = k d·r + Φ. Each is
null and their sum is not: electric and magnetic energy in alternate fringes. A polarisable bead
feels the electric part, and levisim's scattering amplitude is the cavity field read on the patch
swept by the dipole that the tweezer induces:

```python
D = conjugate(cavity) & (polarisability(1.0)(tweezer) & time)                  # [...] Scalar+
```

which is sin θ · f(r) · cos(k d·r + Φ) · e^{iψ(z)} and agrees with
`levisim.physics.coherent_scattering.scattering_amplitude` to 1e-12. The page plots levisim's
couplings g_x, g_y and g_z against Φ and θ (x and y peak at the node, z at the antinode), and pairs
them with the PRR 5 result that levisim reproduces: the rotation of the x mode vanishes at
Φ = 0.247π for Δ/2π = −450 kHz and at 0.313π for −150 kHz.

### The directional noise bath (`directional_noise`)

J. M. H. Gosling, A. Pontin, J. H. Iacoponi, P. F. Barker and T. S. Monteiro, *Sensing directional
noise baths in levitated optomechanics*, Phys. Rev. Research **6**, 013129 (2024),
[doi:10.1103/PhysRevResearch.6.013129](https://doi.org/10.1103/PhysRevResearch.6.013129).

The algebra is the Euclidean plane. Displacements and forces are carried directions; the detector's
quadrants are readouts, the planes x and y. A noise is then a covariance in the sense of the
complementarity article: a map from a readout to a direction, whose pairing with a second readout
is the correlation of the two.

```python
u = (mv.xy * (-ψ / 2)).exp() >> axes[0]                  # [] Antivector-: the force direction
D = Sth * (Readout.dual() + β**2 * u * (Readout & u))    # Antivector- <- Vector+: force noise
χ = (χ_j * axes * (covectors & Direction)).sum()         # Antivector- <- Antivector-: the response
S = χ_conjugate(D(χ.adjugate()))                         # Antivector- <- Vector+: displacement noise
S_xy = mv.x & S(mv.y)                                    # [] Scalar+
```

The response carries the noise forward and its adjugate pulls the readout back, with no metric; the
metric of the plane enters once, in the isotropic part of D. (A body that is not a sphere, or a charge
between noisy electrodes, has a noise of its own along each axis: `spectral_map` then replaces that
part by one dyad per axis, with the densities that `Trap.theory` uses.) The map S(ω) is Hermitian:

- its real symmetric part is an ellipse: the path the bead traces when its motion is filtered to a
  narrow band around ω. The long axis shows which motion dominates there, and the tilt is the
  co-spectrum C_xy = Re S_xy. Asking for the longest axis needs a rule for comparing readouts, and
  `motion_ellipse` names it: the metric of the plane;
- its antisymmetric part, ½ (x & S(y) − y & S(x)), is the quad-spectrum Q_xy = −Im S_xy: the sense
  in which that band of the motion circulates.

Mirroring the force, ψ → −ψ, leaves S_xx and S_yy unchanged and reverses both. Integrated over
frequency the map gives the covariance of the cloud, which reproduces `Trap.T_eff` (1.235 K and
1.038 K) and is almost round: the x–y correlation is 0.6%. The direction of the bath is visible
band by band and invisible in the cloud, which is the paper's point.

### The bright mode of an array (`array_modes`)

J. H. Iacoponi, M. Rademacher and T. S. Monteiro, *Nanoparticle arrays levitated in a cavity for
quantum sensing*, Phys. Rev. Research **8**, 033286 (2026),
[doi:10.1103/wrd3-t5cf](https://doi.org/10.1103/wrd3-t5cf).

The algebra is the configuration space itself, one direction per motion (two per particle), in the
scaled coordinates u_j = X_j/√Ω_j. A motion of the array is carried (`Antivector-`). The light does
not carry the array, it reads it: the coupling is a readout q (`Vector+`), and `q & u` is what the
cavity sees of the motion u. Eliminating the cavity from levisim's drift matrix leaves, for a mode
varying as exp(λt), a dynamical stiffness from a motion to the covector of the force it meets:

```python
q = (planes * 2 * g * np.sqrt(Ω)).sum()                  # [] Vector+
K0 = (stiffness * planes * (planes & Motion)).sum()      # Vector+ <- Antivector-
K = K0 + cavity_response * q * (q & Motion)              # the one dyad the light acts through
secular = 1 + cavity_response * (q & K0.solve(q))        # [] Scalar+
```

with stiffness_j = (λ + Γ_j/2)² + Ω_j² and cavity_response = Δ/((λ + κ/2)² + Δ²). The structure of
the paper's result follows from the one dyad:

- the motion the readout reads best is the collective bright mode; the hyperplane that the covector
  q is holds the motions the light cannot see. For equal frequencies and couplings of one phase those
  M − 1 modes are exactly dark (a test checks this). Couplings of different phases read the array
  twice, through q and through q*, and leave M − 2 dark modes: two such particles have none;
- a diagonal map plus one dyad has a determinant that factorises, so every mode is a root of one
  scalar equation: the readout paired with the motion its own push causes. For a comb, one root is
  trapped between each pair of teeth (the nearly dark modes) and one is pushed out below it.
  `mode_eigenvalues` divides each root out of the equation once it is found, so that every mode of
  the drift matrix is found once, or an error says how many are missing;
- the static form `u & K(0)(u)` is real and symmetric, and the array is unstable once its lowest
  eigenvalue (against the Euclidean metric of the scaled coordinates) is negative.

The page runs N from 1 to 16 for three sets of bare frequencies (the paper's comb, levisim's default
`'pairs'` model, and random within the comb's span) and shows levisim's heterodyne spectrum at any
local-oscillator detuning, S_aa(Ω_het − ω) + S_aa(Ω_het + ω) − 1, or its homodyne spectrum at any
angle (from zero frequency, since the bright mode softens towards zero before the array gives way).
Past N = 12 for the comb (N = 9 for pairs) the lowest eigenvalue of K(0) is negative, levisim's
`is_stable` is False, and the page shows the bright mode as a runaway.

The roots equal the mechanical eigenvalues of `MultiTrap.drift_matrix` to 1e-12 kHz for N = 1, 3 and
8, and give the showcase's numbers: the bright mode at 286.7 kHz for one particle and 156.9 kHz
(90.8 kHz wide) for eight, 93% bright, with every dark mode under 2%.

### The other scenes, briefly

- **Paul trap** (Conangla et al., Nano Lett. **20**, 6018 (2020)). A planar problem with an
  electric field keeps time in its algebra (x+, y+, t−). The saddle is a quadric, a map from a
  position to the slope of the potential there, `c (x (x & r) - y (y & r))`; the potential is half
  that slope read on the position, and the field is the slope wedged with t. Stability is one
  question about one linear map: the motion over an rf period is (x, x′) → M(x, x′), bounded when
  |tr M| < 2, with tr M = 2 cos πβ giving the secular frequency.
- **Diamagnetic levitation** (Slezak et al., New J. Phys. **20**, 063028 (2018)). In space alone
  the magnetic field is a plane. The quadrupole is a map from a position to a field; the moment it
  induces is `(χV/μ0) field.dual()`, the one place the metric enters; the energy is
  `-½ field & moment + m g (y & r)`; and its slope, a covector whose pairing with a displacement is
  the work, comes from the gradient map's adjugate, `m g y - gradient.adjugate()(moment)`. The
  frequencies √(−χ/μ0ρ) b′ (1, 2, 1) are independent of the particle's size.
- **Dark focus** (Almeida et al., Phys. Rev. Lett. **131**, 163601 (2023)). The bottle beam is one
  plane wave, `x ^ (t - z)`, times a complex envelope: a Gaussian mode plus the Laguerre-Gauss mode
  (0, 1), whose Gouy phases ψ and 3ψ make them cancel at the focus and not elsewhere: a Rayleigh range
  away they are a quarter of a cycle apart, and there the axis is brightest.
  In the paraxial model the field stays null everywhere, unlike the tight focus of scene 1.
- **Four traps, one grammar.** The same drawing rules for the tweezer, the Paul trap, the
  diamagnetic trap and the dark focus, with levisim's frequencies for each on one logarithmic axis.
- **Optical binding** (Rieser et al., Science **377**, 987 (2022); Reisenbauer et al., Nat. Phys.
  **20**, 1629 (2024)). Each particle sits in the other's dipole field, and its energy is that field
  read on the patch its own dipole sweeps. The forces are ∓½|p|² Re(e^{∓iΔφ} G′(d)): their
  difference is the binding force, ∝ cos Δφ, and their sum a net force on the pair, ∝ sin Δφ, which
  is the non-reciprocal coupling.
- **Libration** (Hoang et al., PRL **117**, 123604 (2016); Reimann et al., PRL **121**, 033602
  (2018); van der Laan et al., PRL **127**, 123605 (2021)). The response of the particle is a map
  from the field to the dipole it induces: the isotropic part plus one dyad along the long axis
  n = R >> x. The torque is the join of the dipole with the electric direction, ½ Re(p\* & E), an
  intrinsic patch; a rate of turning pairs with it to give the power, `rate & torque`, the same in
  a mirror. Its restoring part ∝ cos 2ε sin 2θ vanishes for circular light, leaving the spin torque
  ∝ sin 2ε.

## Gravity between two masses: a second algebra

Scene 11 does not use the spacetime algebra. Two equal masses in harmonic traps, coupled by the
second-order term of their gravity, have the quadratic Hamiltonian

    H/ħω = ½(p_A² + p_B²) + ½(1 − η)(x_A² + x_B²) + η x_A x_B,    η = 2Gm/(ω²L³)

(Krisnanda et al., npj Quantum Inf. 6, 12 (2020)), so the motion is a linear map of the phase space
(x_A, p_A, x_B, p_B) that keeps the symplectic form J. Sp(4, R) is the double cover of SO(3, 2), and
`gravity_entanglement` works in Cl(3, 2) (`Algebra.from_pqr(3, 2, 0)`), where the two halves of the
story are told apart by orientation, as a rate of turning is from an angular momentum:

- a quadratic Hamiltonian is a `Generator` (`Bivector+`): it generates the motion and is
  exponentiated. `GENERATORS` gives the five vectors as real 4×4 matrices whose pairwise products
  are Hamiltonian matrices; four of the ten bivectors square to −1 (rotations: the turning of each
  phase plane and two exchanges) and six to +1 (boosts: squeezers). `coupling_parts(η)` splits
  η x_A x_B into half an exchange and half a two-mode squeezer;
- a Gaussian state is a `State` (`Antibivector-`), built from its covariance matrix: it is carried
  by the motion, `R >> state` with R = exp(ωt h) (`rotor` sums the series in geometric products),
  and never exponentiated;
- the two pair with no metric to the mean energy, `hamiltonian & state` = ⟨H⟩/ħω, which the motion
  keeps;
- sizes need the metric of Cl(3, 2): the symplectic eigenvalues are
  ν_±² = ¼ (state·state ± |state & state|) (`symplectic_eigenvalues`), the state's size and the
  size of its join with itself;
- the partial transpose, which reverses the momentum of B, is a linear map on states that no rotor
  performs (`partial_transpose`), which is the point: it is not a motion, and an entangled state
  does not survive it as a state. The logarithmic negativity is E_N = max(0, −ln 2ν_−) of the
  transposed state.

For equal masses in equal squeezed thermal states the two normal modes (together at ω, apart at
ω√(1 − 2η)) give a closed form, `log_negativity`, written so that it loses nothing at η of 10⁻²⁰
or squeezing of e²⁰: in the frame of the common mode, and with x multiplied by e^r and p divided by
it (r > 0 squeezes the position), the relative mode's map is 1 + N and, without heating,

    4ν_±² = 4v² + 2s ± 2√(s² + 4v²s),    s = v²[(N_xx − N_pp)² + (N_xp + N_px)²],  v = n + ½.

The smaller of the two is a difference of large numbers when the entanglement is large, so it is
taken from the larger one and their product (4v²)². (`state_log_negativity`, which reads ν_− from
the state's size, cannot avoid that difference and warns once rounding shows in it, for squeezing
above about e³ or after a long free flight.)

It includes momentum diffusion from the gas (`heating_rate`) and masses released from their traps.
Nothing holds released masses apart: two points at rest have fallen onto each other at
√(2η) ωt = π/2 (two osmium spheres at L = 2.1 R touch after 4.4 minutes, whatever their size), and
`log_negativity` warns beyond that. The tests check the algebra (commutators of bivectors against those of the matrices), the rotor's
sandwich against the matrix exponential, the pairing against ½ tr(hessian σ) and its conservation,
E_N against levisim's `MultiTrap` with `NewtonianGravity` and `evolve_covariance` (levisim prepares
the states in the softened traps, a squeezing of ¼ ln(1 − η)), the loss to the gas against the same
with momentum diffusion (`brownian_bath=True`), both against an 80-digit calculation, and the
paper's results: about η from the ground state at ωt = π/2(1 − η), lower by ln(2n + 1) for thermal
states, 2r for squeezed states after π/(2ηω), and 0.0115 (base 2) after 0.8 s for 100 μg released
from traps of ω = 10⁵ s⁻¹ (the paper's 100 kHz; 15.9 kHz as a frequency).

On the page the scene shows the two phase planes with draws of the joint state joined by strands,
the mirror test in three panels, E_N over the run, a working-point map on any two of its
eight settings, the share that survives against pressure, and the coupling of one
stray charge and of the Casimir force relative to gravity's. Its presets are the trapped and the
released schemes of Krisnanda et al., the notebook's example, and Gaussian stand-ins for Bose et
al. (2017) and Weiss et al. (2021), each of which says where it departs from its paper.

## Motion, cooling and stability on the page

- **Controls beside the picture.** A row above each picture holds what the picture shows (the
  product of the field, the flow tracers) and, at its right, three tabs that open a drawer beside
  the picture: Parameters, Numbers and Presets. Parameters has two drop-downs, each listing every
  slider of the scene; the two chosen appear as sliders above a map of the pair, with a legend, and
  the scene's other choices and buttons follow. A choice that belongs to a plot (the axis of the
  well, the way of cooling) sits under that plot. "reset", under the play symbol on the picture,
  puts the scene back as it opened. The main picture is sized to fit under the top bar, and below
  it only the plots fold away.
- **What each view shows.** Under the picture a note describes the view now chosen (field, energy
  flow, electric against magnetic, spin; intensity or field; heterodyne or homodyne; held or
  released; the way of cooling), and the same descriptions open each scene's explanation.
- **Time scales.** Under each picture a line says how its clocks relate to real time, for example
  "light slowed 4.8×10¹⁴× · bead slowed 1.7×10⁵×"; opened, it gives the real period and the period
  on screen of each motion and says where two motions are slowed by different amounts.
- **The bead in the focus.** `tweezer_focus.trap_frequencies` takes the stiffness of the trap from
  the curvature of `trap_energy` at the focus, the field read on the patch of the dipole it
  induces, and agrees with the slope of levisim's gradient force. For 0.5 W at NA 0.77 it gives 197, 234 and 62 kHz (x, y, z). The
  page animates the bead's thermal motion with these.
- **Cooling.** The trap scenes share one model (`GA.Mote` in `docs/ga/js/ga.js`): oscillators with
  gas damping and the matching thermal kicks, plus one of three feedback laws with a gain G, the
  damping added in units of the gas damping. Cold damping and cavity cooling add a drag and leave
  kT/(1 + G); parametric feedback changes the stiffness by an amount proportional to x·v, so that
  its damping grows with the energy E: the stationary law is exp(−E − GE²/2), with E in kT, and
  leaves kT(√(1 + 2πG) − 1)/(πG), to about 3 %. These ignore measurement noise and quantum back-action, so they
  have no floor. The four-traps scene shows which law is used with which trap.
- **Pressure.** The focus, Paul and diamagnetic scenes have a pressure slider. The gas damping of
  the scene's sphere is levisim's free-molecular rate, Γ = k P / (ρ r), with k taken from
  `Particle.translational_damping_tensor`, times the share of it that is left once the mean free
  path of the molecules, `Gas.mean_free_path`, is no longer long beside the sphere (Beresnev,
  Chernyak and Fomyagin, J. Fluid Mech. 219, 405 (1990): 58 % for a 100 μm sphere at 1 mbar, and
  Stokes' drag in dense gas). Real quality factors are
  far beyond what an animation can show, so the motion is drawn with Q capped (at 40, or 18 in the
  Paul trap) and the true Γ and Q are quoted under the slider. The dark focus is in oil and has none.
- **Rings in the dark focus.** Besides the axis, the page looks for a minimum of the averaged light
  away from it (a ring) and for the lowest way out of it. With the modes opposed and 30 % of the power
  in the Gaussian one, the 250 nm sphere is held on a ring 0.1 μm out by 14 kT. The ring of the two
  modes in phase, 0.66 μm out, is too narrow for it: the average leaves a wall of 0.6 kT.
- **Sizes.** Every animation carries a length scale. Where a particle cannot be drawn to scale
  (60 nm against a 3 nm thermal spread in the noise scene; 100 nm in a Paul trap with r₀ = 1 mm;
  1 μm against a sag of several hundred) the page says so. levisim's cavity is 9.6 mm long with a 61 μm
  waist, so its Rayleigh range, 11 mm, exceeds its length: a particle couples almost equally well
  anywhere along the axis.
- **Axes.** Every scene marks its Cartesian axes; the axis normal to the page is a dot in a circle
  when it points out and a cross when it points in.
- **Lost particles.** `array_modes.output_spectrum` and `homodyne_spectrum` are closed forms for
  the light leaving the cavity: the motions enter through Z = Σ g_j(b_j + b_j†), which is divided
  by the secular function at λ = −iω. They equal levisim's spectra (tested with and without
  particles removed) for the occupancies `bath_occupancies(mtrap)`, which hold the photon recoil
  beside the thermal phonons (at 10⁻⁸ mbar it heats a default bead four to seven times as much as
  the gas does). The page uses the same formulas to solve an array from which particles
  have been lost with the others' frequencies unchanged.
- **Does the tweezer hold?** `tweezer_focus.trap_depth` is (α/4)⟨E E*⟩ at the focus (tested equal
  to the work against levisim's gradient force) and `axial_force_ratio` is the local ratio of
  restoring gradient force to levisim's scattering force at the axial gradient-force peak on the
  main focal lobe. For a 100 nm silica bead the ratio passes 1 near NA 0.49, whatever the power;
  the depth at NA 0.77 and 0.5 W is 380 kT at 300 K.
- **Parameter maps.** Every scene has a map in its Parameters drawer. Its two axes are any two of
  the scene's sliders, tapping it sets both, and a legend names its regions. For the traps these
  are held and ringing, held but overdamped (the motion's frequency under half the damping of the
  gas and the feedback), and the ways of not being held. The scattering map is PRR 5's: trap
  position against detuning, coloured by the sense of the x mode's rotation (exported from levisim
  on a 51 × 51 grid at θ = 45° for a 60 nm sphere, and drawn unchanged along the angle and the
  radius, where levisim's line moves by up to 0.03π and by under 0.01π). The gravity map is
  coloured by what survives the gas or by whether the run reaches 0.01 nats. The others are
  coloured by one closed form each: the array by whether there is a steady state and whether the
  mode shown is the bright one, the noise bath by the sign of β² sin 2ψ, optical binding by the
  sign of the binding force, libration by whether cos 2ε still outweighs the spin torque, and the
  four traps by how far up its well a particle of that energy swings. The trap scenes also plot
  the criterion itself (margins, lowest wall, Floquet growth rate, field at the resting point).
- **Trails.** Every oscillating particle leaves a faint trail. The sphere of the dark focus is
  overdamped: its Brownian path is jagged at every scale, so it is drawn at the average of its last
  tenth of a second on screen, 50 ms of its wandering to the second.
- **Stability.** The dark focus is tested for a minimum of the averaged light that is closed on all
  sides, with a lowest way out of at least 10 kT; the Paul trap by |tr M| < 2; the diamagnetic trap
  by the sign of χ and by whether the field at the resting point, 2b′ × sag, is within what permanent
  magnets give (taken as 1.4 T); the array by the sign of its static stiffness.

## Limits

- The dipole is a point dipole, and the focus is the scalar-apodised Richards-Wolf model of
  `FocussingOptics` (x-polarised; levisim's `Tweezer` is y-polarised).
- The page draws the cavity mode in phase with the dipole and with amplitude ∝ sin θ cos Φ; the
  true amplitude and phase depend on detuning and linewidth, which `MultiTrap` handles.
- `focal_integrals` uses 200-point Gauss-Legendre quadrature where levisim uses `scipy.integrate.quad`;
  the two agree to 1e-10 of the focal field at the points tested.
- `array_modes` covers motions that couple only through the cavity (levisim's `toy_params`), not the
  direct mechanical couplings of a real trap.
- Scenes 5 to 11 evaluate closed forms in the browser, checked on load against values exported
  from `levisim.ga`. Their particle motions are simulated in the browser for the picture, with
  damping and time scales chosen for it; the page says where.
- The dark focus is levisim's paraxial model with the light averaged over the sphere (first Born
  order), not a Mie calculation, and without radiation pressure, which is 3 % of the largest restoring
  force on the page's 250 nm sphere and two thirds on the 575 nm sphere of the paper. Optical binding
  is the first-order point-dipole model with plane-wave driving.
- The gravity scene keeps gravity to second order in the displacements and treats equal masses in
  equal states. Its runs of released masses end where the spheres touch, and it warns when a mass
  falls or spreads by more than a tenth of the gap. The gas acts as momentum diffusion without
  damping, cut off as 1/(1 + (spread/λ)²) once a mass is spread wider than the thermal wavelength λ
  of the gas molecules, for the widest spread of the run; that cut-off is an interpolation made for
  the page. Blackbody decoherence, which the notebook includes, is left
  out. The phase planes are drawn with a compressed radius (true inside the vacuum's circle,
  logarithmic far outside), and their slow common turning and the light along the strands are for
  the eye only.
- In the libration scene the spin torque is drawn 134 times stronger than levisim's value
  (7.4e-4 of the restoring torque for the van der Laan dumbbell), so that the handover to rotation
  is visible.
