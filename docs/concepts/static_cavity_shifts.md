# Static cavity field: shifts, couplings, and equilibrium

Off a cavity standing-wave node, light coherently scattered by the trapped particles builds a static
intracavity field $\alpha = (A_0 + iP_0)/2$ (typically $\sim 10^6$ photons for one 60 nm sphere in the
cavity of `DEFAULT_cavity_kwargs`, $\Delta/2\pi = -450$ kHz, which all numbers on this page are for).
`MultiTrap` linearises the full coherent-scattering and cavity standing-wave dipole potential about this
static field. For physical parameters, five static-field terms are enabled by default so that
`MultiTrap.drift_matrix` matches the exact Jacobian of the nonlinear cavity model
(`CavitySimulation(model='nonlinear')`) at the trap centres to machine precision
($\sim 2 \times 10^{-13}$):

| Keyword (default) | Physical effect included | Typical size at $\Phi = \pi/4$ (60 nm sphere) |
|---|---|---|
| `static_cavity_shifts` (`True`) | Coherent-scattering & dispersive diagonal stiffness $K_{jj}$ | $\delta\Omega/2\pi \approx (+1.05, +1.17, +6.72)$ kHz |
| `static_cavity_phases` (`True`) | Tweezer phases $e^{i\phi_n}$ in the static cavity amplitude $\alpha$ | 2–4% of drift matrix when $\phi_n$ differ |
| `cavity_dispersive_coupling` (`True`) | Dispersive light coupling $G_\text{disp}$ and cavity pull $\Delta_\text{eff}$ | $\lvert G_\text{disp}\rvert/\lvert G\rvert \approx 7\times10^{-3}$, pull 1.7 kHz |
| `cavity_envelope` (`True`) | Curvature of the transverse Gaussian cavity envelope $e^{-\rho^2/w^2}$ | $\sim 2\times10^{-5}$ of static stiffness |
| `cavity_effective_polarisability` (`True`) | Radiation-reaction $\mathrm{Re}\,\alpha_\text{eff}$ in all cavity terms | $-5.4\times10^{-5}$ on every cavity coupling |
| `cavity_wavenumber` (`False`) | Use $k_\text{c} = \omega_\text{c}/c$ instead of $k_\text{tw}$ in the standing wave | $\lvert\Delta\rvert/\omega_\text{tw} \approx 1.6\times10^{-9}$ |

All six keywords are ignored (with a warning) for toy parameters, which have no standing wave or
static field. Setting the first five to `False` disables all static-field corrections.

## Optical potential and static Hessian

With the tweezer propagating along $z$, polarised along $y$, and the cavity axis along
$\mathbf d = (\sin\theta, \cos\theta, 0)$ ($\Phi = \pi/2$ is a node), the time-averaged dipole
potential of $\mathcal E_\text{tw} + \mathcal E_\text{c}$ with
$\mathcal E_\text{c} = 2E_0\,\alpha\cos(k\,\mathbf d\cdot\mathbf r + \Phi)$ is
({func}`~levisim.physics.coherent_scattering.optical_potential`):

$$
U = -\frac{\alpha_\text{pol}}{4}\lvert\mathcal E_\text{tw} + \mathcal E_\text{c}\rvert^2
  = U_\text{tw} + U_\text{CS} + U_\text{cav},
$$

$$
\begin{aligned}
U_\text{CS} &= -E_d \sin\theta\, f(\mathbf r)\cos(k\,\mathbf d\cdot\mathbf r + \Phi)\,
  \big[A_0\cos\psi(z) + P_0\sin\psi(z)\big], \\
U_\text{cav} &= -\alpha_\text{pol} E_0^2\, \lvert\alpha\rvert^2 \cos^2(k\,\mathbf d\cdot\mathbf r + \Phi),
\end{aligned}
$$

where $E_d = \alpha_\text{pol} E_\text{tw} E_0 / 2$ (`Trap.Ed`), $f(\mathbf r)$ is the tweezer
envelope, and $\psi(z) = kz - \arctan(z/z_R)$ is the propagation + Gouy phase. Evaluating the
second derivatives at the trap centre ({func}`~levisim.physics.coherent_scattering.static_cavity_hessian`)
with $s, c = \sin\theta, \cos\theta$ and $k_z = k - 1/z_R$ yields:

$$
\begin{aligned}
K_{xx} &= E_d s A_0\cos\Phi\,\big(k^2 s^2 + 2/w_{x0}^2\big) + K^\text{cav}_{xx}, \\
K_{yy} &= E_d s A_0\cos\Phi\,\big(k^2 c^2 + 2/w_{y0}^2\big) + K^\text{cav}_{yy}, \\
K_{zz} &= E_d s A_0\cos\Phi\,\big(k_z^2 + 1/z_R^2\big), \\
\mathbf K^\text{cav} &= 2\alpha_\text{pol}E_0^2\lvert\alpha\rvert^2 k^2\cos 2\Phi\;\mathbf d\,\mathbf d^\top ,
\end{aligned}
$$

plus the transverse cavity-envelope curvature
$\mathbf K_\text{env} = \frac{2}{w^2}[E_d s A_0\cos\Phi + 2\alpha_\text{pol}E_0^2|\alpha|^2\cos^2\Phi](\mathbb 1 - \mathbf d\mathbf d^\top)$.
Off-diagonal $U_\text{CS}$ terms give $g_{xy}, g_{xz}, g_{yz}$, while $K^\text{cav}_{xy}$ and
$K^\text{env}_{xy}$ add $-K_{xy}\,x_\text{zpf}\,y_\text{zpf}/\hbar$ to $g_{xy}$. Each trap frequency
shifts to

$$
\Omega_{j_n}^2 = \Omega_{j_n,\text{tw}}^2 + K_{jj}/m_n .
$$

The shifted $\Omega_{j_n}$ is propagated self-consistently into every susceptibility, zero-point
amplitude ($g \propto \sqrt{\Omega_\text{tw}/\Omega}$), thermal/recoil occupation, and cooling
estimate. When every particle sits at a node, $\alpha = 0$ and the shifts vanish identically. In the
PRR 5 [Showcase](../showcase.md), static stiffening balances the dynamical optical spring so the
net frequency shift crosses zero near $\Phi_\text{c} \approx 0.25\pi$.

```{levisim-plot} static_cavity_shifts
:alt: Static frequency shifts and nonlinear equilibrium displacements across standing-wave phase

Sweep of standing-wave phase $\Phi \in [0, \pi/2]$ for one 60.1 nm silica sphere in the cavity of
`DEFAULT_cavity_kwargs`. **(a)** Static frequency shifts $\delta\Omega_{x,y,z}/2\pi$ (full static field vs without
dispersive pull). **(b)** True equilibrium displacements $r_\mathrm{eq}(\Phi)$ solved by
`NonlinearCavityModel`, highlighting the $+34.5$ nm axial shift at $\Phi = \pi/4$.
```

## Individual static-field corrections

- **Tweezer phases (`static_cavity_phases=True`):** each particle's static drive carries $e^{i\phi_n}$,
  so the cavity-frame amplitude is
  $\alpha = \sum_n \omega_{d,n}\sin\theta_n\cos\Phi_n\,e^{i\phi_n}\,(-\Delta_\text{eff} + i\kappa/2)/(\Delta_\text{eff}^2 + \kappa^2/4)$,
  and particle $n$ experiences $\alpha_n = \alpha e^{-i\phi_n}$
  (`MultiTrap.static_bead_frame_amplitudes`) in its $g_{xy}, g_{xz}, g_{yz}$ and static stiffness.
- **Dispersive coupling and frequency pull (`cavity_dispersive_coupling=True`):** expanding
  $U_\text{cav}$ to first order in fluctuations adds
  $G_{\text{disp},j} = -\delta\,k\sin 2\Phi\,d_j\,x_{\text{zpf},j}\,\bar\alpha$
  ($\delta = \alpha_\text{pol}E_0^2/\hbar$, `Dimension.dispersive_G`) to `Dimension.G`, and pulls
  the effective detuning to $\Delta_\text{eff} = \Delta + \sum_n \delta_n\cos^2\Phi_n$
  (`Cavity.dispersive_shift`, `Cavity.Δ_eff`). Multi-tone drives
  ({mod}`levisim.multiphysics.multitone`) use each tone's own detuning without this pull. The static
  field of a `MultiTrap` is that of one tone of the full power at $\Delta$, so off a node they warn;
  {mod}`levisim.multiphysics.two_tone_traps` derives the static and beating fields of all tones.
- **Effective polarisability (`cavity_effective_polarisability=True`):** uses the radiation-reaction
  polarisability $\mathrm{Re}\,\alpha_\text{eff} = \mathrm{Re}[\alpha/(1 - ik^3\alpha/6\pi\varepsilon_0)]$
  (or its lab-frame tensor for anisotropic particles) in $E_d$ and all cavity terms, matching
  `Trap.kj`.
- **Cavity wavenumber (`cavity_wavenumber=True`):** replaces $k_\text{tw}$ with
  $k_\text{c} = (\omega_\text{tw} - \Delta)/c$ in the standing-wave couplings and static shifts
  (`Dimension.standing_wave_k`), while keeping $k_z = k_\text{tw} - 1/z_R$ for the tweezer beam.
- **Measured frequencies (`override_Ω_dict`):** a measured frequency is assumed to include every static
  stiffness already, so an axis named in `trap_kwargs=[{'override_Ω_dict': {'x': 150*kHz}}]` gets neither
  the static cavity shift nor the interactions' self-stiffness (its couplings are still added). An axis
  that is not named keeps its calculated frequency with both. Pass `interaction_frequency_shifts='all'` to
  add the interactions' self-stiffness onto the named axes too, or `False` to omit it everywhere.

## Linearising at the true equilibrium

Off the node, {func}`~levisim.physics.coherent_scattering.static_cavity_force` (along with
`PhotonRecoil`, `Gravity`, and pair `interactions`) displaces each particle from its tweezer focus (e.g.
by $(-2.8, -3.8, 34.5)$ nm at $\Phi = \pi/4$, which changes the drift matrix by 3.4% in the Frobenius
norm; by 92 nm along $z$ and 12% in the closer-to-resonance `Cavity()`). To linearise around the true
static fixed point of the nonlinear cavity model instead of the trap centres, use the opt-in constructor:

```python
from levisim import MultiTrap, Bead
from levisim.core.constants import π
from levisim.multiphysics.utils.shelf import DEFAULT_cavity_kwargs, DEFAULT_gas_kwargs

mtrap = MultiTrap.from_nonlinear_equilibrium(
    Cartesian_axes_per_trap=3, beads=[Bead(Φ=π/4)], trap_kwargs=[{'photon_recoil': True}],
    gas_kwargs=DEFAULT_gas_kwargs, cavity_kwargs=DEFAULT_cavity_kwargs,
)
mtrap.equilibrium_displacements   # (N, 3) displacements from trap centres [m]
mtrap.nonlinear_model             # underlying NonlinearCavityModel
```

**The scattering force of the tweezer is left out by default.** For the 60.1 nm sphere of the figure it is
$2.9\times10^{-14}$ N along $z$, ten times the cavity's $2.7\times10^{-15}$ N at $\Phi = \pi/4$, and moves
the equilibrium there from $z = 34.5$ to $390$ nm, with $\Omega/2\pi = (154.7, 134.7, 41.0)$ instead of
$(157.4, 137.0, 42.1)$ kHz. The `'photon_recoil': True` in `trap_kwargs` above includes it. The
`photon_recoil` option of `MultiTrap` itself (on by default) is the *heating* by the same photons.

The constructor builds `MultiTrap` from the exact Jacobian at the solved equilibrium
(`equilibrium_linearisation`), matching the nonlinear drift Jacobian to $\sim 3\times10^{-13}$ for
all seven QLT methods. Its forces contain all the static terms above, so it warns if you switch one
off (`cavity_envelope` and `cavity_effective_polarisability` do apply). `override_Ω_dict` is
replaced by the force-element curvature at the equilibrium, and librational dimensions are not
supported. See [Cavity simulations](../guide/cavity_simulations.md) for the full nonlinear time-domain solver.

The equilibrium is the one that the particles reach from the trap centres when they follow the forces
slowly. The balance next to the trap centres need not be one: the light of two beads in antiphase cancels in the
cavity while they sit there, but any displacement builds up a field that pulls them further apart, to
$z = -58.5$ and $87.6$ nm at $\Phi_1 = \Phi_2 = 0.2\pi$ (or the mirror image). `RuntimeError` means that
the forces hold the particles nowhere.

## Caveat: dropped light-coupled axes

Modeling fewer than three axes per particle off the node drops $z$, which couples both to the cavity
phase quadrature ($g_z \propto \cos\Phi$) and to $x, y$ ($g_{xz}, g_{yz} \propto P_0\sin\Phi$) —
and can alter linear stability (e.g. a 2-axis off-node model can appear stable while the full 3-axis
model is unstable). A field whose own axes are at an angle to the tweezer couples a dropped axis in the same
way, and so does a pair force between particles that do not sit along one of the axes. `MultiTrap` inspects
`dropped_axis_couplings` and issues a `LevisimWarning` whenever an omitted axis couples to the light above
$10^{-3}\max|G|$ of the modelled ones, or directly to one of them above $10^{-3}$ of their largest coupling, or
does not hold the particle; pass `dropped_axis_warning=False` to silence it.
