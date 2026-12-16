# levisim.ga: levisim's fields in geometric algebra

<p align="center">
  <picture>
    <source media="(prefers-color-scheme: dark)" srcset="../../docs/_static/brand/idents/ga_ident_dark.gif">
    <img src="../../docs/_static/brand/idents/ga_ident_light.gif" width="320" alt="The levisim logo becomes the g wedge a logo: the letters of levisim are lifted away on red laser beams, the v turns half round into an orange wedge with a pearl at its apex, and an italic g and a drop in on either side of it, inside a ket">
  </picture>
</p>

`levisim.ga` restates ten pieces of levisim's physics with
[numga](https://github.com/EelcoHoogendoorn/numga) (geometric algebra with extensors on NumPy; gallery at
[numga.org](https://numga.org/)), and checks each against the vector-calculus code that levisim
already has. It is optional: `pip install "levisim[ga]"`. Nothing else in levisim imports it.

[![Ten scenes of levisim in geometric algebra](../../docs/ga/media/contact_sheet.jpg)](../../docs/ga/index.html)

| | Scene | Module | Checked against |
|---|---|---|---|
| 1 | Anatomy of a tweezer focus | `tweezer_focus` | `FocussingOptics` (E, H and S to 15 digits) |
| 2 | The dark focus | `dark_focus` | `DarkFocusTweezer.normalized_intensity` |
| 3 | The Paul trap | `paul_trap` | `PaulTrap.force`, `mathieu_characteristic_exponent` |
| 4 | Diamagnetic levitation | `diamagnetic` | `MagneticTrap` force, energy and stiffness |
| 5 | Four traps, one grammar | (the four above) | levisim's frequencies for each trap |
| 6 | Coherent scattering into a cavity | `coherent_scattering` | `scattering_amplitude`, the Larmor power |
| 7 | The bright mode of an array | `array_modes` | eigenvalues of `MultiTrap.drift_matrix` (to 1e-12 kHz) |
| 8 | A directional noise bath | `directional_noise` | `SpectralDensityTheory` (S_xx, S_yy, S_xy, Q_xy) |
| 9 | Optical binding | `optical_binding` | `interactions.optical_binding.dipole_field` |
| 10 | Libration and rotation | `libration` | `optical_torque`, `Trap.Ωθ` |

The interactive page is [`docs/ga/index.html`](../../docs/ga/index.html): one scene at a time from a
menu, in a day or a night theme, with presets taken from the published experiments that levisim
reproduces. A film of each scene is in [`docs/ga/media/`](../../docs/ga/media/). The page's data is
exported by `docs/guide/scripts/ga/export_scenes.py`, the films are that page recorded by
`docs/guide/scripts/ga/film_scenes.py`, and the tests are in `tests/test_ga.py`.

Each scene links to the web lab that simulates the same physics, and each lab links back: a
timetable of the ten scenes is taped to the lab's door (`levisim/web/static/shared/ga_timetable.js`).
Presets marked UCL are from papers of the UCL optomechanics groups: Millen et al. (2015) and Fonseca
et al. (2016) for the Paul trap, Rahman and Barker (2017) and Rademacher et al. (2022) for the
tweezer and for alignment and rotation, Toroš et al. (2021) and Pontin et al. (2023, twice) for the
cavity, Gosling et al. (2024) for the directional bath, Iacoponi et al. (2026) for arrays. The
Paul-trap q for Millen et al. is worked out from the secular and drive frequencies the paper states.

## Why the translation is short

levisim's electromagnetism is written with two vector fields, E and H, and a separate formula for
each thing derived from them. In the spacetime algebra (signature x+, y+, z+, t−) they are the two
halves of one bivector,

```math
F = \mathbf{E} + I\,Z\mathbf{H}, \qquad I = e_x e_y e_z e_t,\quad I^2 = -1,
```

with E on the timelike planes (xt, yt, zt) and ZH on the spatial planes (yz, zx, xy), which are
I times the first three. Z is the wave impedance, so both halves are in V/m. The derived quantities
are then products of F with itself:

| levisim | Vector calculus | Geometric algebra | `levisim.ga.algebra` |
|---|---|---|---|
| `FocussingOptics._I_focus`, `Trap.Utw` | $`\tfrac12\lvert\mathbf{E}\rvert^2`$ | electric part of the observer split, squared | `electric_part` |
| `FocussingOptics._S_focus` | $`\tfrac12\,\mathrm{Re}(\mathbf{E}\times\mathbf{H}^*)`$ | space part of $`\tfrac14 F e_t F^*`$ | `mean_energy_flow` |
| energy density | $`\tfrac14(\lvert\mathbf{E}\rvert^2 + \lvert Z\mathbf{H}\rvert^2)`$ | time part of the same vector | `mean_energy_flow` |
| (not in levisim) | $`\tfrac12(\lvert\mathbf{E}\rvert^2 - \lvert Z\mathbf{H}\rvert^2)`$ | scalar part of $`\tfrac12 F F^*`$ | `mean_invariants` |
| `Tweezer.spin_density` | $`\mathrm{Im}(\mathbf{E}^*\times\mathbf{E})`$ | the bivector $`\mathbf{E}^*\wedge\mathbf{E}`$ | `spin` |

Two conventions keep this honest. Time-harmonic fields stay complex phasors with levisim's
exp(−iωt), so the phasor's i (a turn in time) is kept apart from the pseudoscalar I (which turns
electric into magnetic); `snapshot(F, φ)` gives the real field at one phase of the cycle. And a
spatial vector a is carried as the relative vector a·(e_i e_t), so that the product of two of them
is a·b + I(a×b): the dot and cross products of the vector code are the two grades of one product.

## The first four scenes

### 1. The tweezer focus

`FocussingOptics` evaluates the Richards-Wolf integrals I00, I01, I02 (Novotny & Hecht, §3.6) and
assembles E and H component by component. (The page evaluates the same integrals in the browser, so
that the numerical aperture can be a slider, and checks them against `levisim.ga` when it loads.) `tweezer_focus.focus_field` assembles the same integrals
once, into F. What the algebra adds:

- A plane wave along n is `(1 + n) E`, and it is null, F² = 0, because (1 + n)(1 − n) = 0. A focus
  is a sum of plane waves over the cone of the lens, and the sum is not null. The scalar part of
  F F\* maps where the light is electric and where it is magnetic: balanced on the axis, electric
  beside it along the polarisation (where E gains a longitudinal component), magnetic across it.
- In the plane of the optical axis and the polarisation, F is a vector in that plane plus a multiple
  of the plane: three components instead of six.
- The longitudinal component is a quarter cycle out of step with the transverse one, so E turns in
  that plane. The bivector E\*∧E is that plane and sense, opposite on the two sides of the axis.
- The total energy density of the focal spot is round; its electric part is elongated along the
  polarisation (838 × 701 nm FWHM at NA 0.77) and its magnetic part across it. The bead feels the
  electric part, which is why levisim's tweezer has two different waists.

### 2. Coherent scattering

A. Pontin, H. Fu, J. H. Iacoponi, P. F. Barker and T. S. Monteiro, *Controlling mode orientations
and frequencies in levitated cavity optomechanics*, Phys. Rev. Research **5**, 013013 (2023),
[doi:10.1103/PhysRevResearch.5.013013](https://doi.org/10.1103/PhysRevResearch.5.013013);
J. H. Iacoponi, M. Rademacher and T. S. Monteiro, *Nanoparticle arrays levitated in a cavity for
quantum sensing*, Phys. Rev. Research **8**, 033286 (2026),
[doi:10.1103/wrd3-t5cf](https://doi.org/10.1103/wrd3-t5cf).

With n the unit relative vector from the bead and p its dipole moment, the exact dipole field is

```math
F = \frac{e^{ikr}}{4\pi\varepsilon_0}\left[\frac{k^2}{r}\,n\,(n\wedge p) + \frac{k^2}{r}\Big(1 - \frac{1}{ikr}\Big)\,n\wedge p + \Big(\frac{1}{r^3} - \frac{ik}{r^2}\Big)\frac{3\,npn + p}{2}\right].
```

The magnetic field is the plane n∧p. The radiated electric field is p with its part along n removed,
n(n∧p). The near field is built from npn, the dipole mirrored in the line of sight. Integrating the
energy flow of this F over a sphere of any radius returns the Larmor power (`radiated_power`).

The cavity mode is two plane waves, ½(1 ± d)e e^{±iu} with u = k d·r + Φ. Each is null and their sum
is not: E = e cos u and ZH = i (d∧e) sin u, electric and magnetic energy in alternate fringes. A
polarisable bead couples to the electric part, so levisim's scattering amplitude is the pairing of
two electric parts,

```math
D(\mathbf{r}) = \langle\, \mathrm{electric}(F_\mathrm{tw})\; \mathrm{electric}(F_\mathrm{cav}^*) \,\rangle_0 = \sin\theta \cdot f(\mathbf{r}) \cdot \cos(k\,\mathbf{d}\cdot\mathbf{r} + \Phi) \cdot e^{i\psi(z)},
```

where sin θ is the scalar product of the two polarisations. `coherent_scattering.scattering_amplitude`
computes it this way and agrees with `levisim.physics.coherent_scattering.scattering_amplitude` to
1e-12. The page plots levisim's couplings g_x, g_y and g_z against Φ and θ (x and y peak at the
node, z at the antinode), and pairs them with the PRR 5 result that levisim reproduces: the rotation of the x mode
vanishes at Φ = 0.247π for Δ/2π = −450 kHz and at 0.313π for −150 kHz.

### 3. The directional noise bath

J. M. H. Gosling, A. Pontin, J. H. Iacoponi, P. F. Barker and T. S. Monteiro, *Sensing directional
noise baths in levitated optomechanics*, Phys. Rev. Research **6**, 013129 (2024),
[doi:10.1103/PhysRevResearch.6.013129](https://doi.org/10.1103/PhysRevResearch.6.013129).

Here the algebra is the Euclidean plane and the objects are numga's extensors, linear maps built
from the same products as multivectors:

```python
u = (xy * (-ψ / 2)).exp() >> x                  # the force direction: x turned by a rotor
D = Sth * (Vector + β**2 * u * (u | Vector))     # force noise: the identity plus one dyad
χ = (χ_j * axes * (axes | Vector)).sum()         # response, diagonal in the trap axes
S = χ_conjugate(D(χ))                            # spectral map of the displacement
```

`x | S(y)` is levisim's S_xy(ω). The map S(ω) is Hermitian and splits by grade:

- its real symmetric part is an ellipse: the path the bead traces when its motion is filtered to a
  narrow band around ω. The long axis shows which motion dominates there, and the tilt is the
  co-spectrum C_xy = Re S_xy (x and y moving together, or opposed);
- its antisymmetric part is a bivector, ½ Σ e_j ∧ S(e_j), whose coefficient is the quad-spectrum
  Q_xy = −Im S_xy: the sense in which that band of the motion circulates.

Mirroring the force, ψ → −ψ, leaves S_xx and S_yy unchanged and reverses both. Integrated over
frequency the map gives the covariance of the cloud, which reproduces `Trap.T_eff` (1.235 K and
1.038 K) and is almost round: the x–y correlation is 0.6%. The direction of the bath is visible
band by band and invisible in the cloud, which is the paper's point.

### 4. The bright mode of an array

J. H. Iacoponi, M. Rademacher and T. S. Monteiro, *Nanoparticle arrays levitated in a cavity for
quantum sensing*, Phys. Rev. Research **8**, 033286 (2026),
[doi:10.1103/wrd3-t5cf](https://doi.org/10.1103/wrd3-t5cf).

The algebra is now the configuration space itself: one basis vector e_j per motion (two per
particle), in the scaled coordinates u_j = X_j/√Ω_j. Eliminating the cavity from levisim's drift
matrix leaves, for a mode varying as exp(λt),

```math
K(\lambda)\,u = 0, \qquad K(\lambda) = \sum_j \big[(\lambda + \Gamma_j/2)^2 + \Omega_j^2\big]\, e_j\,(e_j|\cdot) \;+\; c(\lambda)\; q\,(q|\cdot),
```

with the coupling vector q = Σ 2 g_j √Ω_j e_j and the cavity's response c(λ) = Δ/((λ + κ/2)² + Δ²).
The light acts on the whole array through one dyad, and the structure of the paper's result
follows from that alone:

- motion along q is the collective bright mode; the hyperplane dual to q holds the motions the
  light cannot see. For equal frequencies those M − 1 modes are exactly dark (a test checks this);
- a diagonal map plus one dyad has a determinant that factorises, det K = det K0 · (1 + c (q|K0⁻¹q)),
  so every mode is a root of one scalar equation (`secular`). For a comb, one root is trapped
  between each pair of teeth (the nearly dark modes) and one is pushed out below it (red detuning);
- the static map K(0) is real and symmetric, and the array is unstable once its lowest eigenvalue
  is negative.

The page runs N from 1 to 16 for three sets of bare frequencies (the paper's comb, levisim's default
`'pairs'` model, and random within the comb's span) and shows levisim's heterodyne spectrum at any
local-oscillator detuning, S_aa(Ω_het − ω) + S_aa(Ω_het + ω) − 1, or its homodyne spectrum at any
angle (from zero frequency, since the bright mode softens towards zero before the array gives way). Past N = 12 for the comb (N = 9 for pairs) the lowest eigenvalue of K(0) is negative, levisim's
`is_stable` is False, and the page shows the bright mode as a runaway.

The roots equal the mechanical eigenvalues of `MultiTrap.drift_matrix` to 1e-12 kHz for N = 1, 3 and
8, and give the showcase's numbers: the bright mode at 286.7 kHz for one particle and 156.9 kHz
(90.8 kHz wide) for eight, 93% along q, with every dark mode under 2%.

## The other six scenes, briefly

- **Dark focus** (Almeida et al., Phys. Rev. Lett. **131**, 163601 (2023)). The bottle beam is the
  null bivector (1 + z)x times a complex envelope: a Gaussian mode plus the Laguerre-Gauss mode
  (0, 1), whose Gouy phases ψ and 3ψ make them cancel at the focus and add a Rayleigh range away.
  In the paraxial model the field stays null everywhere, unlike the tight focus of scene 1.
- **Paul trap** (Conangla et al., Nano Lett. **20**, 6018 (2020)). The rf field is the position
  reflected in one axis, E ∝ −cos(Ωt) e_x r e_x. Stability is one question about one linear map:
  the motion over an rf period is (x, x′) → M(x, x′), bounded when |tr M| < 2, with
  tr M = 2 cos πβ giving the secular frequency.
- **Diamagnetic levitation** (Slezak et al., New J. Phys. **20**, 063028 (2018)). The field is a
  linear map B = G(r), the energy −(χV/2μ0)(B|B) + mgy, the force (χV/μ0)G(B), and the stiffness G
  applied twice: frequencies √(−χ/μ0ρ) b′ (1, 2, 1), independent of the particle's size.
- **Four traps, one grammar.** The same drawing rules for the tweezer, the dark focus, the Paul
  trap and the diamagnetic trap, with levisim's frequencies for each on one logarithmic axis.
- **Optical binding** (Rieser et al., Science **377**, 987 (2022); Reisenbauer et al., Nat. Phys.
  **20**, 1629 (2024)). Each particle sits in the other's dipole field, the bivector of scene 2.
  The forces are ∓½|p|² Re(e^{∓iΔφ} G′(d)): their difference is the binding force, ∝ cos Δφ, and
  their sum a net force on the pair, ∝ sin Δφ, which is the non-reciprocal coupling.
- **Libration** (Hoang et al., PRL **117**, 123604 (2016); Reimann et al., PRL **121**, 033602
  (2018); van der Laan et al., PRL **127**, 123605 (2021)). The polarisability is a scalar plus one
  dyad along the long axis n = R x R~, and the torque is the bivector ½ Re(p\* ∧ E): a restoring
  part ∝ cos 2ε sin 2θ that vanishes for circular light, leaving the spin torque ∝ sin 2ε.

## Motion, cooling and stability on the page

- **The bead in the focus.** `tweezer_focus.trap_frequencies` takes the stiffness of the trap from
  the curvature of the electric part of F at the focus, -(α/4) ∂²⟨E E*⟩, and agrees with the slope
  of levisim's gradient force. For 0.5 W at NA 0.77 it gives 197, 234 and 62 kHz (x, y, z). The
  page animates the bead's thermal motion with these.
- **Cooling.** The trap scenes share one model (`GA.Mote` in `docs/ga/js/ga.js`): oscillators with
  gas damping and the matching thermal kicks, plus one of three feedback laws with a gain G, the
  damping added in units of the gas damping. Cold damping and cavity cooling add a drag and leave
  kT/(1 + G); parametric feedback changes the stiffness by an amount proportional to x·v and
  leaves kT(√(1 + 4G) − 1)/(2G). These ignore measurement noise and quantum back-action, so they
  have no floor. The four-traps scene shows which law is used with which trap.
- **Pressure.** The focus, Paul and diamagnetic scenes have a pressure slider. The gas damping of
  the scene's sphere is levisim's free-molecular rate, Γ = k P / (ρ r), with k taken from
  `Particle.translational_damping_tensor` (a test checks the scaling). Real quality factors are
  far beyond what an animation can show, so the motion is drawn with Q capped (at 40, or 18 in the
  Paul trap) and the true Γ and Q are quoted under the slider. The dark focus is in oil and has none.
- **Rings in the dark focus.** Besides the centre, the page looks for a minimum of the light away
  from the axis (a ring) and measures its walls towards the axis, outwards and along the beam. In
  phase with equal powers there is one 0.54 μm out with a lowest wall of 16 kT. The energy is a
  point particle's; the page's 575 nm sphere is larger than these rings and would feel them less.
- **Sizes.** Every animation carries a length scale. Where a particle cannot be drawn to scale
  (60 nm against a 3 nm thermal spread in the noise scene; 100 nm in a Paul trap with r₀ = 1 mm;
  1 μm against a sag of a hundred) the page says so. levisim's cavity is 9.6 mm long with a 61 μm
  waist, so its Rayleigh range, 11 mm, exceeds its length: a particle couples almost equally well
  anywhere along the axis.
- **Axes.** Every scene marks its Cartesian axes; the axis normal to the page is a dot in a circle
  when it points out and a cross when it points in.
- **Lost particles.** `array_modes.output_spectrum` and `homodyne_spectrum` are closed forms for
  the light leaving the cavity: the motions enter through Z = Σ g_j(b_j + b_j†), which is divided
  by the secular function at λ = −iω. They equal levisim's spectra (tested with and without
  particles removed), and the page uses the same formulas to solve an array from which particles
  have been lost with the others' frequencies unchanged.
- **Does the tweezer hold?** `tweezer_focus.trap_depth` is (α/4)⟨E E*⟩ at the focus (tested equal
  to the work against levisim's gradient force) and `axial_force_ratio` is the local ratio of
  restoring gradient force to levisim's scattering force at the axial gradient-force peak on the
  main focal lobe. For a 100 nm silica bead the ratio passes 1 near NA 0.51, whatever the power;
  the depth at NA 0.77 and 0.5 W is 380 kT at 300 K.
- **Working points.** The tweezer, dark focus, Paul trap and diamagnetic trap each have a map of
  their two deciding settings, coloured by the verdict, which sets both when tapped, and a plot of
  the criterion itself (margins, lowest wall, Floquet growth rate, field at the resting point).
  The scattering scene has one for PRR 5: trap position against detuning, coloured by the sense of
  the x mode's rotation, with the cancellation line between (exported from levisim on a 51 × 51 grid).
  The diamagnetic map is gradient against feedback gain or gas pressure.
- **Stability.** The dark focus is tested for a minimum of light at its centre and for a wall of
  at least 10 kT; the Paul trap by |tr M| < 2; the diamagnetic trap by the sign of χ and by whether
  the field at the resting point, 2b′ × sag, is within what permanent magnets give (taken as 1.4 T);
  the array by the sign of its static stiffness.

## Limits

- The dipole is a point dipole, and the focus is the scalar-apodised Richards-Wolf model of
  `FocussingOptics` (x-polarised; levisim's `Tweezer` is y-polarised).
- The page draws the cavity mode in phase with the dipole and with amplitude ∝ sin θ cos Φ; the
  true amplitude and phase depend on detuning and linewidth, which `MultiTrap` handles.
- `focal_integrals` uses 200-point Gauss-Legendre quadrature where levisim uses `scipy.integrate.quad`;
  the two agree to 1e-10 of the focal field at the points tested.
- `array_modes` covers motions that couple only through the cavity (levisim's `toy_params`), not the
  direct mechanical couplings of a real trap.
- Scenes 5 to 10 evaluate closed forms in the browser, checked on load against values exported
  from `levisim.ga`. Their particle motions are simulated in the browser for the picture, with
  damping and time scales chosen for it; the page says where.
- The dark focus is levisim's paraxial model with its fitted finite-size factor, not a Mie
  calculation. Optical binding is the first-order point-dipole model with plane-wave driving.
- In the libration scene the spin torque is drawn 134 times stronger than levisim's value
  (7.4e-4 of the restoring torque for the van der Laan dumbbell), so that the handover to rotation
  is visible.
