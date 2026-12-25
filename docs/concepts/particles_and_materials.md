# Particles and materials

`levisim` separates bulk material properties ({class}`~levisim.physics.material.Material`) from
particle geometry ({class}`~levisim.physics.particle.Particle`). Combining the two supplies mass
$m_n$, inertia tensor $\mathbf I$, charge, polarisability tensor $\boldsymbol\alpha$, and
free-molecular gas friction/diffusion tensors. {class}`~levisim.physics.bead.Bead` is a
{class}`~levisim.physics.particle.Sphere` using `LEVISIM_DEFAULT_SILICA`.

## Materials

`Material(name, ρ, permittivity=..., χ_m=..., magnetisation=..., conductivity=...)` stores SI bulk
properties: mass density $\rho$ [kg/m³], relative permittivity $\varepsilon_r$ (scalar, complex
$\varepsilon' + i\varepsilon''$ with $\varepsilon'' > 0$ for an absorber, body-frame $3\times 3$ tensor,
callable $\varepsilon_r(\lambda)$, `'Malitson'`, or `RefractiveIndexTable`), magnetic volume susceptibility
$\chi_m$ (scalar or tensor), remanent magnetisation $M_r$ [A/m], and electrical conductivity
$\sigma$ [S/m]. Materials are immutable; derive variants with `material.replace(...)`. A permittivity
that amplifies light, $\varepsilon'' < 0$ in levisim's $e^{-i\omega t}$ convention, is refused: values
from a source that writes $n - i\kappa$ enter as their complex conjugate.

```python
from levisim.physics.materials import FUSED_SILICA, GOLD, VATERITE, ndfeb_grade
from levisim.core.units import nm

FUSED_SILICA.n(1064 * nm)      # 1.44963 (Malitson 1965)
GOLD.εr(1550 * nm)             # complex, Re ε < 0
VATERITE.εr_tensor()           # diag(no², no², ne²), optic axis along body z
N42 = ndfeb_grade('N42')       # commercial NdFeB grade (N35–N55)
```

### Material library (`levisim.physics.materials`)

| Name | $\rho$ [kg/m³] | Optical response | Magnetic / electrical response |
|---|---|---|---|
| `LEVISIM_DEFAULT_SILICA` | 1850 | $\varepsilon_r = 1.98$ | $\chi_m = -9.5\times10^{-6}$ (fused silica scaled with $\rho$) |
| `FUSED_SILICA` | 2201 | Malitson (1965) Sellmeier, 0.21–3.71 μm | $\chi_m = -1.128\times10^{-5}$ |
| `SILICON` | 2330 | $n, \kappa$ table, 0.25–14 μm (Green 2008; Li 1980) | $\chi_m = -3.3\times10^{-6}$ |
| `DIAMOND` | 3515 | $n, \kappa$ table, 0.035–10 μm (Phillip & Taft 1964) | $\chi_m = -2.2\times10^{-5}$ |
| `VATERITE` | 2540 | Uniaxial tensor, $n_o = 1.55$, $n_e = 1.65$ | $\chi_m = -1.2\times10^{-5}$ (calcite) |
| `GOLD` | 19320 | $n, \kappa$ table, 0.3–24.9 μm (Olmon et al. 2012) | $\chi_m = -3.45\times10^{-5}$; $\sigma = 4.5\times10^7$ S/m |
| `PYROLYTIC_GRAPHITE` | 2200 | — | Anisotropic diamagnet; $\sigma = 2\times10^5$ S/m (in-plane), 200 S/m ($c$) |
| `BISMUTH` | 9747 | — | Diamagnet, $\chi_m = -1.7\times10^{-4}$; $\sigma = 8.7\times10^5$ S/m |
| `NDFEB` | 7400 | — | $B_r = 1.23$ T, $\mu_\text{rec} = 1.05$ (easy axis), conductive |

$\chi_m$ is the SI volume susceptibility at room temperature; each source is in `material.references`.
A `Material` without one has $\chi_m = 0$, and `MagneticTrap` warns that it exerts no force on it.

Tabulated materials (`SILICON`, `DIAMOND`, `GOLD`) linearly interpolate $n(\lambda), \kappa(\lambda)$
inside `material.wavelength_range` and raise an error outside it; custom tables are constructed via
`RefractiveIndexTable(λ, n, κ)` or `RefractiveIndexTable.from_csv(path)`.

```{note}
`LEVISIM_DEFAULT_SILICA` preserves $\rho = 1850$ kg/m³ and $\varepsilon_r = 1.98$ for continuity
with published simulations (the pair does not satisfy Lorentz-Lorenz against fused silica). For a
Lorentz-Lorenz porous silica at 1064 nm, use
`FUSED_SILICA.replace(name='porous silica', ρ=1850.0, permittivity=1.875)`.
```

## Spheres, `Bead`, and non-spherical shapes

Every `Particle` carries a `material`, `charge` (in units of $e$, default 0), vacuum wavelength
$\lambda$, cavity standing-wave phase $\Phi$, and unit-quaternion `orientation`. For a sphere of
radius $r$:

$$
V = \tfrac{4}{3}\pi r^3, \qquad m_n = \rho V, \qquad \mathbf I = \tfrac{2}{5}m_n r^2\,\mathbb 1,
\qquad \boldsymbol\alpha = 3V\varepsilon_0(\boldsymbol\varepsilon - \mathbb 1)(\boldsymbol\varepsilon + 2\mathbb 1)^{-1},
$$

with radiation-reaction correction
$\boldsymbol\alpha_\text{eff} = \boldsymbol\alpha(\mathbb 1 - i\frac{k^3}{6\pi\varepsilon_0}\boldsymbol\alpha)^{-1}$
($k = 2\pi/\lambda$). `Bead` and `Sphere` are interchangeable (`Bead()` equals `Sphere()`; `Trap`
accepts `particle=` or `bead=`, exposing both `trap.particle` and `trap.bead`):

```python
from levisim.physics import Bead, Sphere
from levisim.physics.materials import FUSED_SILICA
from levisim.core.units import nm

Bead(ρ=2201.0, permittivity_model='Malitson', λ=1550 * nm)
Sphere(material=FUSED_SILICA, λ=1550 * nm)   # identical ρ, εr, m, α
```

{mod}`levisim.physics.shapes` provides five homogeneous shapes with symmetry axis along body $z$:

| Class | Defining lengths | Body-frame inertia tensor $\mathbf I$ |
|---|---|---|
| `Ellipsoid(a, b, c)` | semi-axes along $x, y, z$ | $\tfrac{m_n}{5}\,\mathrm{diag}(b^2 + c^2,\ a^2 + c^2,\ a^2 + b^2)$ |
| `Spheroid(a, b)` | $a$ along symmetry axis, $b$ equatorial | `Ellipsoid(b, b, a)` |
| `Cylinder(length, radius)`, `Rod` | length $\ell$, radius $R$ | $m_n\,\mathrm{diag}(\ell^2/12 + R^2/4,\ \ell^2/12 + R^2/4,\ R^2/2)$ |
| `Disk(radius, thickness)` | `Cylinder` with $\ell = $ thickness | as `Cylinder` |
| `Dumbbell(r1, r2, separation)` | two spheres, $d \ge r_1 + r_2$ | $I_{zz} = \tfrac{2}{5}(m_1 r_1^2 + m_2 r_2^2)$, $I_{xx} = I_{yy} = I_{zz} + \mu d^2$ |

Here $\mu = m_1 m_2 / (m_1 + m_2)$ is the reduced mass. `Spheroid(a, a)` and `Ellipsoid(a, a, a)`
reduce to `Sphere(r=a)` identically.

Dimensions can be edited in place. The two lengths of a `Spheroid` are `a_axial` and `b_equatorial`;
its `.a`, `.b`, `.c` are, as for every `Ellipsoid`, the semi-axes along body $x, y, z$ (so `.a` is
equatorial) and are read-only. A `Dumbbell` keeps touching spheres in contact when `r1` or `r2`
changes, unless a `separation` was given, and refuses overlapping ones.

### Ellipsoid polarisability

A homogeneous ellipsoid in a uniform field has exact quasi-static polarisability (Bohren & Huffman
1983, §5.3):

$$
\boldsymbol\alpha = \varepsilon_0 V(\boldsymbol\varepsilon - \mathbb 1)\big[\mathbb 1 + \mathbf L(\boldsymbol\varepsilon - \mathbb 1)\big]^{-1},
\qquad
L_i = \frac{a_x a_y a_z}{2}\int_0^\infty \frac{ds}{(s + a_i^2)\sqrt{(s + a_x^2)(s + a_y^2)(s + a_z^2)}},
$$

with $L_x + L_y + L_z = 1$, evaluated via Carlson's elliptic integral $R_D$ (and closed forms for
prolate/oblate spheroids, reducing to $L_i = 1/3$ for a sphere). Radiation reaction is applied to
the full tensor.

In a surrounding medium of relative permittivity $\varepsilon_m$ (`FocussingOptics(n=...)`, with
$\varepsilon_m = n^2/\mu_r$) every shape responds to its contrast with the medium,
$\boldsymbol\alpha(\boldsymbol\varepsilon, \varepsilon_m) = \varepsilon_m\,\boldsymbol\alpha(\boldsymbol\varepsilon/\varepsilon_m)$
(`particle.medium_polarisability_tensor(ε_m)`), and the radiation reaction uses
$k = 2\pi n/\lambda$ and $\varepsilon_0\varepsilon_m$.

```{warning}
**Approximate polarisabilities.** `Cylinder`, `Rod`, and `Disk` use the depolarisation factors of
the equal-aspect-ratio spheroid ($\ell/2R$), and `Dumbbell` uses two point dipoles coupled by the
quasi-static near field (underestimating anisotropy for touching spheres). For quantitative
polarisabilities of non-ellipsoidal shapes, compute $\boldsymbol\alpha$ with a T-matrix, DDA, or
FEM solver and pass it to {class}`~levisim.physics.tabulated.TabulatedParticle`. Spheres,
spheroids, and ellipsoids are exact in the quasi-static limit.
```

(orientation)=
### Orientation, polarisation, and translational trapping

`particle.orientation` is a unit quaternion $(w, x, y, z)$ rotating body vectors into the lab frame
via $\mathbf R = $ `particle.rotation_matrix`, giving
`lab_polarisability_tensor()` $= \mathbf R\boldsymbol\alpha\mathbf R^\top$ and
`lab_inertia_tensor` $= \mathbf R\mathbf I\mathbf R^\top$. Use `axis_angle_quaternion` or
`body_axis_to_quaternion` in {mod}`levisim.physics.particle` to construct orientations (see
[Rotation and libration](rotation.md)).

A `Tweezer` propagates along $z$ and is polarised along lab $y$ by default, or along any linear,
circular, or elliptical unit Jones vector $\hat{\mathbf e}$ in the $x$–$y$ plane
(`Tweezer(polarisation=...)`, `Tweezer.elliptical_polarisation(ψ, ζ)`). For a fixed orientation,
the cycle-averaged dipole energy is
$-\tfrac{1}{4}\mathrm{Re}(\hat{\mathbf e}^*\cdot\mathbf R\boldsymbol\alpha_\text{eff}\mathbf R^\top\cdot\hat{\mathbf e})|E|^2$,
so `Tweezer.effective_polarisability` projects onto `tweezer.polarisation`
(`particle.effective_polarisability_along(ê, k)`).

The photon-recoil force noise of the light (`Tweezer.noise`) is a 3×3 matrix with the weights

$$
c_{ij} = 2\delta_{ij} - \mathrm{Re}(\hat p_i\hat p_j^*)
+ 5A^2\,\frac{\sigma_\text{ext}}{\sigma_\text{sca}}\,\delta_{iz}\delta_{jz},
\qquad \mathbf p \propto \boldsymbol\alpha_\text{eff}\hat{\mathbf e},
\quad A = 1 - \frac{1}{kz_R}.
$$

The first two terms come from the emission pattern of the induced dipole. The last comes from the
photons the beam loses to scattering and absorption, each with the momentum $\hbar kA$ that also gives
the scattering force; $A < 1$ is the Gouy phase of the focus. The diagonal
(`Tweezer.recoil_coefficients`) sets the heating rates (`Trap.photon_recoil_heating_rates`): for a
lossless particle with $\hat{\mathbf p} = \hat{\mathbf y}$ it is $(2, 1, 2 + 5A^2)$, which is
$(2, 1, 6.44)$ in the default tweezer and becomes the $(2, 1, 7)$ of Piotrowski et al. (2023, Eq. (4))
in the plane-wave limit $A = 1$. A dipole between two axes (rotated polarisation or a tilted
particle) also correlates the recoil along them: `RigidBodySimulation(recoil=True)` uses the whole
matrix, `MultiTrap` only its diagonal.

`MultiTrap` and `FreeSpaceSimulation` use the diagonal of the lab-frame gas damping tensor
$\mathbf R\boldsymbol\Gamma_\text{cm}\mathbf R^\top$ (`Trap.Γth_j`), neglecting off-diagonal gas
cross-damping between axes.

### Free-molecular gas damping

Friction and diffusion tensors follow Martinetz, Hornberger & Stickler, Phys. Rev. E **97**, 052112
(2018), Eqs. (40)–(41), with accommodation $\alpha_c$ and surface temperature ratio
$\gamma_s = \sqrt{T_s/T}$ (defaults $\alpha_c = \gamma_s = 1$):

$$
\boldsymbol\Gamma = n_g\sqrt{\frac{m_g k_B T}{2\pi}}\oint dA
\left\{c_1\begin{pmatrix}\mathbf n\\ \mathbf r\times\mathbf n\end{pmatrix}\otimes\begin{pmatrix}\mathbf n\\ \mathbf r\times\mathbf n\end{pmatrix}
+ \alpha_c\begin{pmatrix}\mathbb 1 & -\hat{\mathbf r}\\ \hat{\mathbf r} & -\hat{\mathbf r}^2\end{pmatrix}\right\}
\begin{pmatrix}m_n\mathbb 1 & 0\\ 0 & \mathbf I\end{pmatrix}^{-1},
$$

with $c_1 = 4 - 3\alpha_c + \pi\alpha_c\gamma_s/2$. For a sphere with $\alpha_c = \gamma_s = 1$,
$\Gamma_\text{rot} = \frac{5/4}{1 + \pi/8}\Gamma_\text{th}$. Spheres and cylinders use closed-form
expressions; ellipsoids, spheroids, and dumbbells evaluate cached Gauss quadratures (unshadowed
surface flux, exact for convex bodies). In a dumbbell the shadow that each sphere casts on the other is
neglected: for touching spheres the drag along the axis comes out 27 % too large, and the ratio of the
drags across and along the axis is 1 instead of 1.26 (Ahn et al., Nat. Nanotechnol. **15**, 89 (2020),
measured 1.23 ± 0.02).

"Free-molecular" means a mean free path much longer than the particle, a Knudsen number
$\text{Kn} = \lambda_\text{mfp}/r \gg 1$ (`Gas.knudsen_number`; $r$ is the radius of the sphere of equal
volume). In a denser gas the true drag lies below these tensors, which are too large by a factor of
up to about $1 + 0.6/\text{Kn}$: 1.06 at $\text{Kn} = 10$, 1.6 at $\text{Kn} = 1$, and 10 for a sphere of
radius 1 μm in air at atmospheric pressure. `Trap` issues a `LevisimWarning` for $\text{Kn} < 10$.
`Gas.from_damping(Γ, particle)` gives the pressure at which a particle of any shape has the
translational damping rate $\Gamma$ (the mean of its three rates).

## Tabulated particles

Import tensors from external electromagnetic solvers via
{class}`~levisim.physics.tabulated.TabulatedParticle`:

```python
from levisim.physics import TabulatedParticle, Spheroid, Gas
from levisim.core.units import nm

rod, gas = Spheroid(150*nm, 50*nm), Gas(P=1.0, T=300)  # here levisim's own spheroid stands in for the solver
wavelengths = [1000*nm, 1064*nm, 1100*nm]
tab = TabulatedParticle(
    mass=rod.m, inertia=rod.inertia_tensor,            # [kg], [kg·m²]: 3×3, or the three principal moments
    polarisability={'λ': wavelengths, 'α': [rod.polarisability_tensor(λ) for λ in wavelengths]},  # or one 3×3 array, or a callable α(λ)
    translational_damping=rod.translational_damping_tensor(gas),
    rotational_damping=rod.rotational_damping_tensor(gas), damping_gas=gas,
    volume=rod.V,
)
tab = TabulatedParticle.from_particle(rod, gas=gas)    # the same in one call, for a particle that levisim knows
```

Inputs are validated at construction: $\mathbf I$ must be symmetric positive-definite satisfying
$I_1 + I_2 \ge I_3$; each $\boldsymbol\alpha$ must be symmetric and passive
($\mathrm{Im}\,\boldsymbol\alpha \succeq 0$ under $e^{-i\omega t}$); damping tensors must have
real non-negative eigenvalues. Tabulated damping scales to other gases as
$\Gamma \propto P m_g\bar v/T$, i.e. $P\sqrt{m_g/T}$ unless `Gas(vth=...)` sets the mean speed $\bar v$
(and diffusion as $D \propto P m_g\bar v$; pass `translational_diffusion` / `rotational_diffusion`
explicitly whenever $\gamma_s \neq 1$).

The tabulated $\boldsymbol\alpha$ is the one *without* radiation reaction, which levisim adds. A T-matrix,
DDA, or FEM solver returns the dipole per unit incident field, $\boldsymbol\alpha_\text{eff}$, with the
reaction in it; passed as it is, the reaction counts twice, and $\mathrm{Im}\,\boldsymbol\alpha$ and the
scattering force of a lossless particle double. Pass

$$
\boldsymbol\alpha = \boldsymbol\alpha_\text{eff}\Big(\mathbb 1 + \frac{ik^3}{6\pi\varepsilon_0}\boldsymbol\alpha_\text{eff}\Big)^{-1}
$$

(and the solver's accuracy as `rtol`, if the passivity check refuses the small $\mathrm{Im}\,\boldsymbol\alpha$
that is left).

A tabulated polarisability holds in vacuum. `FocussingOptics` uses it as given in air
($|\varepsilon_m - 1| < 10^{-2}$) and raises in a denser medium, where the response depends on the
particle's shape and permittivity, which the table does not contain.

## Beyond the dipole limit: Mie theory

The dipole approximation requires $kr \ll 1$ and $\lvert n\rvert kr \ll 1$, a field that is uniform
across the sphere outside and inside it (Bohren & Huffman 1983, Ch. 5); for silicon and metals the
second is the stricter condition. `Trap` issues a `LevisimWarning` for $kr > 1$ in a tweezer, with $r$ the
radius of the sphere of the particle's volume. The optional {mod}`levisim.physics.mie` backend
(`pip install "levisim[mie]"`, powered by `miepython`; see [Getting started](../getting_started.md))
computes exact Mie cross sections and the dipole-equivalent polarisability
$\alpha_\text{Mie} = 6\pi i\varepsilon_0 a_1 / k^3$ via `compare_with_dipole(sphere)`:

| Radius $r$ (silica, $\varepsilon_r = 1.98$, 1064 nm) | $kr$ | $\mathrm{Re}\,\alpha_\text{dip}/\mathrm{Re}\,\alpha_\text{Mie} - 1$ | $\sigma_\text{sca,dip}/\sigma_\text{sca,Mie} - 1$ | $\sigma_\text{sca}$ outside $a_1$ |
|---|---|---|---|---|
| 60.1 nm (default bead) | 0.355 | $+1.3\times10^{-3}$ | $+2.3\times10^{-3}$ | $3.6\times10^{-4}$ |
| 300 nm | 1.77 | $+0.15$ | $+0.097$ | 0.40 |
| 1 μm | 5.9 | $-1.06$ | $-0.95$ | 0.98 |

```{levisim-plot} mie_vs_dipole
:alt: Exact Mie theory against the dipole approximation for silica spheres at 1064 nm
:fallback: concepts/figures/mie_vs_dipole.png

Silica spheres ($\varepsilon_r = 1.98$) at 1064 nm. **(a)** Relative error of the dipole model in
$\mathrm{Re}\,\alpha$ and $\sigma_\text{sca}$. **(b)** Fraction of $\sigma_\text{sca}$ carried by
higher multipoles outside $a_1$. Dotted lines mark $r = 60.1$ nm, 300 nm, and 1 μm.
```

The $O((kr)^2)$ correction to $a_1$ is $\frac{3}{5}(kr)^2(\varepsilon_r - 2)/(\varepsilon_r + 2)$,
which nearly cancels for $\varepsilon_r = 1.98$ (for $\varepsilon_r = 4$ at 60.1 nm the error is
$-2.4\%$). At 300 nm higher multipoles carry 40% of the scattering; by 1 μm the dipole model fails
qualitatively.

For a large $\lvert n\rvert$ the absorption fails first, at sizes where the trap stiffness is still
right to a few per cent (all at 1064 nm):

| Sphere | $kr$ | $\lvert n\rvert kr$ | $\mathrm{Re}\,\alpha_\text{dip}/\mathrm{Re}\,\alpha_\text{Mie} - 1$ | $\sigma_\text{sca,dip}/\sigma_\text{sca,Mie} - 1$ | $\sigma_\text{abs,dip}/\sigma_\text{abs,Mie} - 1$ |
|---|---|---|---|---|---|
| `SILICON`, 60 nm | 0.35 | 1.26 | $-0.054$ | $-0.11$ | $-0.36$ |
| `SILICON`, 100 nm | 0.59 | 2.10 | $-0.14$ | $-0.31$ | $-0.76$ |
| `GOLD`, 20 nm | 0.12 | 0.84 | $-0.009$ | $-0.018$ | $-0.26$ |
| `GOLD`, 40 nm | 0.24 | 1.68 | $-0.034$ | $-0.072$ | $-0.50$ |
