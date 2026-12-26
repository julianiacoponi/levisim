# Interactions between particles

`levisim.physics.interactions` defines pairwise forces and stiffness blocks in laboratory
coordinates, feeding both `MultiTrap` (frequency-domain QLT and covariance) and the time-domain
solvers (`MultiParticleFreeSpaceSimulation`, nonlinear `CavitySimulation`):

```python
import numpy as np
from levisim.physics import Bead
from levisim.physics.interactions import Coulomb, NewtonianGravity, Casimir

particles = [Bead(charge=100), Bead(charge=-60)]      # charges in units of e
positions = np.array([[0, 0, 0], [0, 10e-6, 0]])      # [m], in the laboratory
F = Coulomb().forces(positions, particles)            # (N, 3) [N]
K = Coulomb().stiffness_blocks(positions, particles)  # (N, N, 3, 3) [N/m], K[j, k] = -∂F_j/∂r_k
```

Each interaction exposes `is_conservative`, `is_reciprocal`, optional `potential(positions, particles)`
[J], and `pairs=[(j, k), ...]` to restrict to selected 0-based particle pairs. Non-reciprocal
interactions have $K_{jk} \neq K_{kj}^\top$, which `MultiTrap` preserves.

## Conservative pair potentials

`Coulomb`, `NewtonianGravity`, and `Casimir` subclass `PowerLawPairInteraction`
($U(r) = C(r - s)^{-n}$), with closed-form forces $\mathbf F_j = -U'(r)\hat{\mathbf r} = -\mathbf F_k$
and stiffness blocks
$K_{jj} = K_{kk} = -K_{jk} = U''\hat{\mathbf r}\hat{\mathbf r}^\top + (U'/r)(\mathbb 1 - \hat{\mathbf r}\hat{\mathbf r}^\top)$:

| Interaction | Potential $U(r)$ | Validity |
|---|---|---|
| `Coulomb` | $\dfrac{q_j q_k}{4\pi\varepsilon_0 r}$ ($q = $ `Particle.q`) | Point or spherically symmetric charges outside contact; no image charges |
| `NewtonianGravity` | $-\dfrac{G m_j m_k}{r}$ | Spherically symmetric mass distributions outside contact |
| `Casimir(model='casimir_polder')` | $-\dfrac{23\hbar c}{4\pi}\dfrac{\alpha_j \alpha_k}{r^7}$, $\alpha = R^3\dfrac{\varepsilon - 1}{\varepsilon + 2}$ | Dipole limit $r \gg R_j + R_k$, retarded ($T = 0$) |
| `Casimir(model='proximity_force')` | $-\eta\,\dfrac{\pi^3\hbar c R_\text{eff}}{720\,d^2}$, $d = r - R_j - R_k$, $R_\text{eff} = \dfrac{R_j R_k}{R_j + R_k}$ | Proximity-force limit $d \ll R$, retarded ($T = 0$) |

Particles that touch, $r \le R_j + R_k$, raise a `ValueError`: at the start, and at any force
evaluation of a run, with NumPy as well as with numba (which adds the time). The shapes other than
spheres count as in contact when the largest spheres about their centres of mass that fit inside them
overlap, that is, when they overlap in every orientation; `Coulomb` and `NewtonianGravity` treat them
as points at any larger distance.

Here $\eta = $ `lifshitz_plate_factor(ε_j, ε_k)` is the zero-temperature Lifshitz reduction factor
relative to ideal mirrors ($\eta = 0.038$ for the optical $\varepsilon = 1.98$ of silica, 0.124 for its
static 3.8; $\eta \to 1$ as $\varepsilon \to \infty$). Both Casimir models issue a `LevisimWarning`
outside their geometric range, and rest on three more assumptions:

- **Constant permittivity**, the particle's optical `εr` unless `permittivity=` is given. A real
  material shows its static $\varepsilon$ only well beyond the wavelengths of all its absorption lines
  (9 to 22 μm in silica), so no constant is quantitative for silica. The table compares both with the
  Lifshitz formula at 300 K for the $\varepsilon(i\xi)$ of silica (two oscillator models, which agree
  within 8 %). The optical value is the closer one below about 0.3 to 0.4 μm (proximity force) and 0.7
  to 0.9 μm (Casimir-Polder), where each is off by a factor of about 2, the static one above.
- **Zero temperature**, for distances well below the thermal wavelength $\lambda_T = \hbar c / k_B T$
  (7.6 μm at 300 K). The proximity force between dielectrics at $T$ is larger by 7 % at a gap of
  $0.13\,\lambda_T$ (1 μm at 300 K) and 4 times larger at $\lambda_T$; the Casimir-Polder energy is larger
  by 2 % at $0.4\,\lambda_T$ (3 μm) and 1.6 times larger at $\lambda_T$. Beyond these two distances a
  `LevisimWarning` is issued, with the gas temperature of the host's traps or `Casimir(T=...)`.
- **Dielectric spheres** (Casimir-Polder). With a very large $\varepsilon$ the formula gives the electric
  part of the force between conductors. A sphere that the field does not penetrate also has the magnetic
  polarisability $-R^3/2$, which raises the 23 to $143/4$, a force 1.55 times stronger
  ([Emig et al., Phys. Rev. Lett. 99, 170403 (2007)](https://arxiv.org/abs/0707.1862)).

| Ratio to the Lifshitz result, silica at 300 K | 20 nm | 33 nm | 100 nm | 0.3 μm | 1 μm | 3 μm |
|---|---|---|---|---|---|---|
| Proximity force, optical $\varepsilon = 1.98$ | 1.1 | 0.9 | 0.7 | 0.6 | 0.4 | 0.2 |
| Proximity force, static $\varepsilon = 3.8$ | 3.5 | 3.0 | 2.4 | 1.9 | 1.2 | 0.6 |
| Casimir-Polder, optical $\varepsilon = 1.98$ | | | | 0.65 | 0.47 | 0.31 |
| Casimir-Polder, static $\varepsilon = 3.8$ | | | | 2.5 | 1.8 | 1.2 |

## Optical binding

`OpticalBinding` models the non-conservative, non-reciprocal force exerted by light scattered
between trapped particles. Each particle $n$ sits in its own paraxial Gaussian tweezer $E_{\text{tw},n}$
with phase $\phi_n$ and unit Jones polarisation $\hat{\mathbf e}_n$ (`Tweezer.polarisation`),
radiating the full free-space dipole Green's tensor:

$$
\mathfrak G(\mathbf r) = \frac{e^{ikr}}{4\pi\varepsilon_0}\left[\frac{k^2}{r}(\mathbb 1 - \hat{\mathbf r}\hat{\mathbf r})
+ (3\hat{\mathbf r}\hat{\mathbf r} - \mathbb 1)\left(\frac{1}{r^3} - \frac{ik}{r^2}\right)\right].
$$

With $E(t) = \mathrm{Re}[E\,e^{-i\omega t}]$ and lab-frame radiation-reaction polarisability
$\boldsymbol\alpha_n$, the binding force (excluding each particle's own tweezer) is

$$
\mathbf F_n = \tfrac{1}{2}\mathrm{Re}\sum_i p_{n,i}^*\,\nabla E_{\text{loc},n,i}(\mathbf r_n) - \mathbf F_{\text{tw},n},
\qquad
\mathbf E_{\text{loc},n} = \mathbf E_{\text{tw},n} + \sum_{m \neq n}\mathfrak G(\mathbf r - \mathbf r_m)\mathbf p_m .
$$

- `order='first'` (default): keeps all terms second-order in $\boldsymbol\alpha$ (scattered field on
  $\mathbf p_n$ plus tweezer gradient on $\delta\mathbf p_n = \boldsymbol\alpha_n\mathfrak G\mathbf p_m$),
  with analytic stiffness blocks.
- `order='self_consistent'`: solves $\mathbf p = \boldsymbol\alpha(\mathbf E_\text{tw} + \mathfrak G\mathbf p)$
  exactly for multiple scattering, with fourth-order finite-difference stiffness blocks.
- `tweezer_field='plane_wave'` replaces the Gaussian beam (with Gouy phase gradient
  $k' = k - 1/z_R$) by $E_0 e^{i\phi}\hat{\mathbf e}\,e^{ikz}$; `polarisation='y'` forces legacy
  $y$-polarised tweezers.

```python
import numpy as np
from levisim.core.units import degrees, nm
from levisim.multiphysics.multitrap import MultiTrap
from levisim.physics import OpticalBinding

d = 2 * np.sqrt(2) * 1064*nm     # two wavelengths along the cavity, at 45° to x: both beads stay at a node
mtrap = MultiTrap(num_traps=2, Cartesian_axes_per_trap=3, trap_positions=[(0, 0, 0), (d, 0, 0)],
                  φn_dict={2: 30*degrees}, interactions=[OpticalBinding()])
binding = mtrap.interactions[0]                 # traps attached automatically by MultiTrap
parts = binding.coupling_decomposition(mtrap.interaction_positions, [t.bead for t in mtrap.traps])
parts['reciprocal'], parts['antireciprocal']    # (K ± Kᵀ)/2 [N/m]
```

In the far field for two particles separated by $d$ perpendicular to a linear polarisation, the
axial stiffness reduces to Rieser et al., Science **377**, 987 (2022), Eq. (1)
($\Delta\phi = \phi_1 - \phi_2$):

$$
K_{zz} \to \begin{pmatrix} k_1 + k_2 & -(k_1 + k_2) \\ -(k_1 - k_2) & k_1 - k_2 \end{pmatrix},
\quad
k_1 = \mathcal G\frac{\cos kd\cos\Delta\phi}{kd},
\quad
k_2 = \mathcal G\frac{\sin kd\sin\Delta\phi}{kd},
\quad
\mathcal G = \frac{\alpha^2 k^3 k'^2 E_1 E_2}{8\pi\varepsilon_0},
$$

splitting cleanly into reciprocal ($k_1$) and anti-reciprocal ($k_2$) couplings.

```{levisim-plot} optical_binding
:alt: Axial optical-binding coupling of two 105 nm silica spheres vs separation and phase
:fallback: concepts/figures/optical_binding.png

Axial optical-binding coupling of two 105 nm silica spheres (400 mW tweezers, 730 nm waists, Rieser
et al. parameters). **(a)** Non-reciprocal asymmetry at $\Delta\phi = \pi/2$. **(b)** Reciprocal and
anti-reciprocal parts vs optical phase at $d_0 = 3.2$ μm. **(c)** Separation along the polarisation
axis has no $1/d_0$ far-field term and decays as $1/d_0^2$.
```

**Caveats:** point-dipole model (warns for $kR > 0.6$, with $R$ the radius or, for other shapes, the
largest half-dimension); paraxial tweezers without longitudinal field
or cross-beam overlap (warns above `overlap_tolerance = 1e-3`); tweezers of different wavelengths do
not bind (pair skipped with warning), and of several tweezers in one trap only the first binds (with
warning); correlated inter-particle recoil shot noise is not modelled.
Standalone calls need `OpticalBinding(traps=[...])`, whereas `MultiTrap`,
`MultiParticleFreeSpaceSimulation`, and nonlinear `CavitySimulation` attach their traps
automatically. The host also sets the sign of the phases in the fields,
$\mathbf E \propto e^{i s\phi}$, as `binding.tweezer_phase_sign_convention`: `MultiTrap` and the
nonlinear `CavitySimulation` pass on `MultiTrap`'s keyword of this name, so that cavity and binding
see the same light.

## Linearisation in `MultiTrap` and Brownian bath

Set lab positions via `Trap(position=(X, Y, Z))` or `MultiTrap(trap_positions=[...])` (`MultiTrap`
warns if displacements along the cavity axis conflict with the standing-wave phases $\Phi_n$).
`MultiTrap(interactions=[...])` evaluates stiffness blocks at `trap.position + trap.linearisation_point`:

- Diagonal blocks shift trap frequencies: $\Omega_j^2 = \Omega_{j,\text{tw}}^2 + K_{jj}/m$
  (skipped for the axes named in `override_Ω_dict` unless `interaction_frequency_shifts='all'`).
- Off-diagonal blocks enter `mechanical_coupling_matrix` as
  $g_{jk} = -K_{jk} x_{\text{zpf},j} x_{\text{zpf},k} / \hbar$. Static pair forces are stored in
  `interaction_static_forces`; to linearise at the true displaced equilibrium, use
  `MultiTrap.from_nonlinear_equilibrium` (see [Static cavity shifts](static_cavity_shifts.md)).
- Toy mode accepts `toy_params['g_direct'] = {('z1', 'z2'): (g_12, g_21)}`, each pair once.
- A non-reciprocal coupling, $g_{jk} \neq g_{kj}$, needs a heating of both motions, e.g. each at
  $|g_{jk} - g_{kj}|$; `MultiTrap` warns where it is missing (see
  [Direct couplings](calculation_methods.md#direct-couplings-between-dimensions)).

**Ultrastrong coupling (`brownian_bath=True`).** `MultiTrap`'s default rotating-wave mechanical bath
damps both quadratures locally, which fails to thermalise strongly hybridised modes ($g/\Omega$ not
small) to a single Gibbs temperature. Passing `MultiTrap(brownian_bath=True)` switches to the
velocity (Caldeira-Leggett) bath:

$$
\dot X_j = \Omega_j P_j, \qquad
\dot P_j = -\Omega_j X_j - \Gamma_j P_j + \ldots + \sqrt{2\Gamma_j}\,P_{\text{in},j},
$$

which equilibrates any coupled potential to its classical Gibbs state, i.e. to the quantum one for
$k_B T \gg \hbar\Omega$: the position variances of two equal oscillators with $g/\Omega = 0.2$ are
0.33 %, 1.2 % and 6.7 % too large at $\hbar\Omega/k_B T = 0.5$, 1 and 3. It is supported by the LAM
methods (1)–(3), `QuadratureSystem.from_multitrap`, and the covariance tools; hybridisation and
analytic methods (4)–(7) raise `NotImplementedError`.

This white momentum noise has no commutator: a bath of occupation $n$ gives $n + \tfrac12$ to both
sidebands instead of $n + 1$ and $n$. Below an occupation of about 10 `MultiTrap` therefore warns:
sideband heights are wrong, and the light can fall below the shot noise.

## Time-domain simulation

`MultiParticleFreeSpaceSimulation(traps=[...], interactions=[...])` integrates $N$ coupled
particles at $\mathbf R_n = \text{trap.position} + \mathbf r_n$ with independent noises. Numba
kernels accelerate all power-law interactions and one `OpticalBinding` (both orders, any Jones
polarisation) in both `MultiParticleFreeSpaceSimulation` and nonlinear `CavitySimulation`, falling
back to NumPy under `backend='auto'` for unsupported combinations (see
[Performance and Fortran](../guide/performance_and_fortran.md)).

## Gaussian entanglement and decoherence budget

Because linearised dynamics preserve Gaussian states, inter-particle entanglement is quantified by
the logarithmic negativity $E_N$ via {mod}`levisim.multiphysics.covariance` (see also
[Two-tone entanglement](../guide/two_tone_entanglement.md)):

- `quadrature_matrices(mtrap, cavity=True, extra_heating=None)`: drift $\mathbf A$ and diffusion
  $\mathbf D$ (`cavity=False` drops the optical mode; `extra_heating={label: Γ_h}` adds $2\Gamma_h$
  to both quadratures).
- `steady_state_covariance(mtrap, ...)`: Lyapunov steady-state covariance $\mathbf V$.
- `product_state_covariance(mtrap, occupations, squeezing=...)` and
  `evolve_covariance(mtrap, V0, times, ...)`: exact Van Loan time evolution of
  $\dot{\mathbf V} = \mathbf A\mathbf V + \mathbf V\mathbf A^\top + \mathbf D$.
- `particle_log_negativity(mtrap, V, particles_A, particles_B=None)`: bipartite $E_N$ (natural log)
  tracing out unmentioned modes.
- `dimension_covariance(mtrap, V, labels)`: the block of the named motions, from a $\mathbf V$ with or
  without the cavity mode.

The vacuum is $\mathbf V = \mathbb 1$. A $\mathbf V$ with a symplectic eigenvalue below 1 belongs to no
quantum state, for instance because a non-reciprocal coupling lacks the noise it needs, and entanglement
calculated from it is spurious: the functions above and those of {mod}`levisim.analysis.gaussian_states`
then issue a `LevisimWarning`.

`levisim.multiphysics.decoherence.decoherence_budget(mtrap, T_environment=..., T_internal=..., ε_bb=2.1+0.57j, electric_field_noise=0)`
tabulates per-mode heating rates [phonons/s] and provides `budget.extra_heating()` for
`extra_heating=`:

| Mechanism | Heating rate [phonons/s] | Reference |
|---|---|---|
| `gas` | $\Gamma_\text{gas}\,n_\text{th}$ | `Dimension.Γ_gas`, Bose-Einstein $n_\text{th}$ |
| `gas_hot_surface` | $[D(T_\text{int}) - D(T_\text{gas})]/(m\hbar\Omega)$, for a sphere $\left(\frac{4 + 4\gamma^2 + \pi\gamma}{8 + \pi} - 1\right)\Gamma_\text{gas}\,n_\text{th}$ with $\gamma^2 = T_\text{int}/T_\text{gas}$ | Martinetz et al., PRE **97**, 052112 (2018) |
| `trap_elements` | $S_{FF}/(2m\hbar\Omega) - \Gamma_\text{el}/2$ of the electrode noise of a `PaulTrap` or an `EddyCurrentDamping` | `Dimension.element_heating_rate` |
| `photon_recoil` | `Trap.photon_recoil_heating_rates` (at mode $\Omega$) | `MultiTrap(photon_recoil=True)` |
| `blackbody_scattering`, `blackbody_emission`, `blackbody_absorption` | $2\Lambda x_\text{zpf}^2 = \hbar\Lambda/(m\Omega)$ | Romero-Isart, PRA **84**, 052121 (2011) |
| `electric_field_noise` | $q^2 S_E(\Omega) / (4m\hbar\Omega)$ ($S_E$ one-sided) | Brownnutt et al., RMP **87**, 1419 (2015) |

The noise of a `MultiTrap` contains `gas`, `trap_elements` and, unless `photon_recoil=False`,
`photon_recoil` (`budget.included`); `extra_heating()` returns the sum of the others.

- `gas` takes every molecule to leave the surface at the temperature of the gas. A particle that the laser
  has heated to `T_internal` is heated more: 1.48 times at 600 K and 2.07 times at 1000 K in a gas of
  300 K, with full accommodation. The damping would grow too, by 12 % and 23 %, which is not applied.
- The blackbody rates assume the point-dipole limit $R k_B T / (\hbar c) \ll 1$ and warn above $0.1$. Against
  Mie theory the scattering is there 1.3 times too large (84 times at 0.5), while emission and absorption
  are up to 20 % too small. A particle of another shape has the rates of the sphere of its volume.
- `ε_bb` is the permittivity of silica averaged over the thermal spectrum: give that of any other material.
- `electric_field_noise` is a number, or a dict by trap index or label, such as `{1: S_E, 'x2': S_E}`.
