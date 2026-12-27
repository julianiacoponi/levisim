# Stochastic simulations of a bead in a free-space tweezer

`levisim.FreeSpaceSimulation` integrates the classical Langevin equations of a dielectric particle in
a free-space optical tweezer (or any composable `Trap`), paired with `SpectralDensityEstimate` and
`SpectralDensityTheory` for spectral analysis. The legacy alias `levisim.data.simulation.Simulation`
remains deprecated until 2.0.

For related time-domain solvers, see `RigidBodySimulation` in [Rotation](../concepts/rotation.md),
`MultiParticleFreeSpaceSimulation` in [Interactions](../concepts/interactions.md),
`DarkFocusTweezer` in [Dark-focus optical bottle traps](dark_focus.md), and
`VectorialTweezer` in [Radially and azimuthally polarised light](vector_beams.md).

## Physical model

### Equations of motion

For state $\mathbf{X} = (x, y, z, p_x, p_y, p_z)^\top$ with the tweezer propagating along $+z$, the
additive-noise SDE (Itô and Stratonovich coincide) is

$$
\mathrm{d}\mathbf{X} = \mathbf{F}(t, \mathbf{X})\,\mathrm{d}t + \mathbf{G}\,\mathrm{d}\mathbf{W},
$$

$$
\mathbf{F} = \begin{pmatrix} p_x/m \\ p_y/m \\ p_z/m \\ F_{\mathrm{tw},x} - \Gamma_x p_x + F_{\mathrm{kick},x} \\ F_{\mathrm{tw},y} - \Gamma_y p_y + F_{\mathrm{kick},y} \\ F_{\mathrm{tw},z} - \Gamma_z p_z \end{pmatrix},
\qquad
\mathbf{G} = \begin{pmatrix} 0 & 0 & 0 & 0 \\ 0 & 0 & 0 & 0 \\ 0 & 0 & 0 & 0 \\ 1 & 0 & 0 & \cos\psi \\ 0 & 1 & 0 & \sin\psi \\ 0 & 0 & 1 & 0 \end{pmatrix},
\qquad
\mathrm{d}\mathbf{W} = \begin{pmatrix} \mathrm{d}W_{\mathrm{th},x} \\ \mathrm{d}W_{\mathrm{th},y} \\ \mathrm{d}W_{\mathrm{th},z} \\ \mathrm{d}W_\mathrm{dir} \end{pmatrix},
$$

with independent Wiener increments $\mathrm{d}W_{\mathrm{th},j} \sim \mathcal{N}(0, S_\mathrm{th}\mathrm{d}t)$
and $\mathrm{d}W_\mathrm{dir} \sim \mathcal{N}(0, S_\mathrm{dir}\mathrm{d}t)$.

### Gaussian-beam potential

For an elliptical Gaussian beam with waist $w_j(z) = w_{j_0}\sqrt{1 + z^2/z_R^2}$,
$w_0 = \sqrt{w_{x_0}w_{y_0}}$, $w_{z_0} = \sqrt{2}\,z_R$, and
$E_0 = \sqrt{4P/(\pi w_0^2\varepsilon_0 c)}$, the cycle-averaged dipole potential
$U_\mathrm{tw} = -\tfrac14\mathrm{Re}(\alpha_\mathrm{eff})\lvert E_\mathrm{tw}\rvert^2$ (`Trap.Utw`) produces
the full nonlinear gradient force $\mathbf F_\mathrm{tw} = -\nabla U_\mathrm{tw}$ (`Trap.Ftw`):

$$
F_{\mathrm{tw},x} = \frac{4x}{w_x^2(z)} U_\mathrm{tw}, \qquad
F_{\mathrm{tw},y} = \frac{4y}{w_y^2(z)} U_\mathrm{tw}, \qquad
F_{\mathrm{tw},z} = \frac{4z}{w_z^2(z)} U_\mathrm{tw}\!\left[1 - 2\left(\frac{x^2}{w_x^2} + \frac{y^2}{w_y^2}\right)\right].
$$

Linearising yields $k_j = \mathrm{Re}(\alpha_\mathrm{eff})E_0^2/w_{j_0}^2$ and
$\Omega_j = \sqrt{k_j/m}$ (defaults $\Omega_{x,y,z}/2\pi = 156.34,\ 135.80,\ 35.06$ kHz). Pass
`Trap(override_Ω_dict={'x': ..., 'y': ..., 'z': ...})` for purely harmonic forces with measured
frequencies; an axis that the dict does not name gets the harmonic force of its calculated $\Omega_j$.

The one Rayleigh range $z_R = \pi w_{x_0}w_{y_0}/\lambda$ is an approximation for
$w_{x_0} \ne w_{y_0}$, where a paraxial beam has $\pi w_{x_0}^2/\lambda$ and
$\pi w_{y_0}^2/\lambda$. It leaves $\Omega_x$ and $\Omega_y$ unchanged and makes $\Omega_z$ too low by
$\sqrt{2/(\rho^2 + \rho^{-2})}$, $\rho = w_{y_0}/w_{x_0}$: 1.9 % at the default waists, 4.7 % at
$\rho = 1.25$, 31 % at $\rho = 2$. `Tweezer` warns above 5 %.

### Gas damping, cold feedback, and directed noise

In the free-molecular (Epstein) regime (Cavalleri et al., Phys. Lett. A **374**, 3365 (2010)),

$$
\Gamma_\mathrm{th} = \left(1 + \frac{\pi}{8}\right)\frac{1}{\rho r}\,\frac{m_\mathrm{gas}\bar{v} P}{k_B T},
\qquad \bar{v} = \sqrt{\frac{8 k_B T}{\pi m_\mathrm{gas}}},
\qquad S_\mathrm{th} = 2 m k_B T \Gamma_\mathrm{th},
$$

where $S_\mathrm{th}$ is the two-sided thermal force PSD [N²/Hz] (one-sided $G_\mathrm{th} = 2 S_\mathrm{th}$).
The mean free path must be much longer than the particle, $\mathrm{Kn} = \lambda_\mathrm{mfp}/r \gg 1$
(`Gas.knudsen_number`). In a denser gas $\Gamma_\mathrm{th}$ is too large, by a factor of up to about
$1 + 0.6/\mathrm{Kn}$ (10 for $r = 1$ μm in air at atmospheric pressure), and `Trap` issues a
`LevisimWarning` for $\mathrm{Kn} < 10$.
Ideal velocity feedback adds damping without force noise, $\Gamma_j = \Gamma_\mathrm{th} + \Gamma_{\mathrm{fb},j}$,
giving effective temperatures

$$
T_{\mathrm{eff},j} = T\,\frac{\Gamma_\mathrm{th}}{\Gamma_\mathrm{th} + \Gamma_{\mathrm{fb},j}}\!\left(1 + \frac{S_{\mathrm{dir},j}}{S_\mathrm{th}}\right).
$$

Note that with the default $\Gamma_{\mathrm{fb},z} = 0$, $z$ relaxes on $1/\Gamma_\mathrm{th} \approx 37$ ms.

An optional directed white force of amplitude $f_\mathrm{dir} = \beta f_\mathrm{th}$ along angle
$\psi$ in the $x$–$y$ plane correlates $x$ and $y$. With $\chi_j(\omega) = [m(\Omega_j^2 - \omega^2 + i\Gamma_j\omega)]^{-1}$:

$$
S_{xx} = \lvert\chi_x\rvert^2 S_\mathrm{th}(1 + \beta^2\cos^2\psi), \qquad
S_{yy} = \lvert\chi_y\rvert^2 S_\mathrm{th}(1 + \beta^2\sin^2\psi), \qquad
S_{xy}(\omega) = \chi_x^*(\omega)\chi_y(\omega)\,S_\mathrm{dir}\cos\psi\sin\psi.
$$

The co-spectrum $C_{xy} = \mathrm{Re}\,S_{xy}$ has the sign of $\sin 2\psi$ below both resonances and
above both, and the opposite sign between them, which tells the quadrant of the force
(`SpectralDensityTheory` implements $S_{xx}, S_{yy}, C_{xy}, Q_{xy}$ and Bendat–Piersol uncertainty
bands).

### Kicks, detection floor, and optional physics

- **Kicks:** `Kick` (`generate_kick_list`) gives the bead the momentum $K m_\mathrm{gas}\bar v$ in the
  $x$–$y$ plane, as a constant force over its duration $\tau$; overlapping kicks add up. The simulators
  apply the kick force averaged over each step, so a kick gives its whole momentum for any start,
  $\tau$ and $\Delta t$, also for $\tau \ll \Delta t$ (its time is then resolved to one step). With a
  cavity, kicks act in `MultiTrap.simulate(model='nonlinear')` only: the spectra and the linear
  simulation leave them out, with a `LevisimWarning`.
- **Detection floor:** `FreeSpaceSimulation(detection_floor=G_floor)` adds white measurement noise
  $\mathcal{N}(0, G_\mathrm{floor}/2\Delta t)$ to recorded traces only (one-sided PSD `G_floor` [m²/Hz];
  accepts a per-axis dict).
- **Optional physics (off by default):** `Trap(photon_recoil=True)` adds the on-axis radiation-pressure
  scattering force (displacing $z_\mathrm{eq} \approx 355$ nm downstream, including the Gouy phase), and
  `trap.tweezer.noise_in_simulation = True` the heating by the recoil of the scattered photons
  (`Tweezer.noise`), also in `trap.theory` and `trap.T_eff`;
  `FreeSpaceSimulation(gravity=True, gravity_direction=(-1, 0, 0))` adds weight $m\mathbf{g}$;
  `Bead(permittivity_model='Malitson', λ=1064e-9)` computes $\varepsilon_r = n(\lambda)^2$ from the
  fused-silica Sellmeier formula.

## Integrators, seeding, and step choice

- **Kasdin RK4** (`RK_method='vector_4'`, default; Proc. IEEE **83**, 802 (1995)): four-stage
  stochastic Runge–Kutta scheme with independent stage noises $\mathcal{N}(0, q_i S/\Delta t)$
  (tabulated in `levisim.simulation.integrators`). It damps an oscillation at the additional rate
  $\Omega^4\Delta t^3/12$, 78 1/s along $x$ of `Trap()` at $\Delta t = 0.1\ \mu$s.
- **Heun / improved Euler** (`RK_method='vector_2'`): two-stage scheme; cheaper per step, but it heats an
  oscillation at the rate $\Omega^4\Delta t^3/4$, makes it unstable when the damping is smaller, and raises its
  frequency by the fraction $(\Omega\Delta t)^2/6$.
- **BAOAB** (`RK_method='baoab'`; Leimkuhler and Matthews (2015)): Langevin splitting for free-space simulations.
  It adds no damping, so take it in high vacuum: the position variance in a harmonic trap is exact, that of the
  momentum too small by the fraction $(\Omega\Delta t)^2/4$, and the frequency too high by $(\Omega\Delta t)^2/24$.
- **Seeding & backend:** Pass `seed=...` for an isolated `np.random.default_rng` stream (`seed=None`
  uses NumPy's legacy global stream). With `levisim[fast]` (Numba) installed, `backend='auto'` compiles
  runs of at least $2^{14}$ steps across tweezers, `PaulTrap`, `MagneticTrap`, `HarmonicPotential`,
  `UniformElectricField`, kicks, gravity, and recoil, matching NumPy to round-off (see
  [Performance & Fortran backend](performance_and_fortran.md)).
- **Choosing $\Delta t$ and $N$:** Resolve the fastest oscillation ($\Delta t = 0.1\ \mu$s gives ~64
  steps/period at 156 kHz and $f_\mathrm{Nyq} = 5$ MHz), with $\Omega^4\Delta t^3/12 \ll \Gamma$ for
  Kasdin's scheme, and the damping, $\Gamma\Delta t < 1$. In a `PaulTrap` the force of the rf field takes
  the place of $m\Omega^2 x$: with the Mathieu parameter $q$, the numerical damping is
  $(\Omega^4 + q^2\Omega_\mathrm{rf}^4/8)\Delta t^3/12$. A `LevisimWarning` names the motion and a
  shorter step when a run would get an energy wrong by more than 10 % or a frequency by more than 1 %
  (`levisim.simulation.time_step`), for coupled particles from their normal modes. Ensure total time
  $T = N\Delta t \gg 1/\Gamma_j$ (variance relative error $\approx \sqrt{2/(\Gamma_j T)}$) and spectral
  bin width $\Delta f = n_\mathrm{seg}/T \ll \Gamma_j/2\pi$.

## Spectral estimates and ensembles

`SpectralDensityEstimate(source, 'xx', num_segments=...)` computes Bartlett-averaged one-sided PSDs
($G = 2S$ for $0 < f < f_\mathrm{Nyq}$; pass `'xy'` for cross-spectra or tuples like `('px', 'px')`).
Use a unit-mean-square `window` (`'hann'`, `'blackmanharris'`) whenever broadband tails matter, as
rectangular-window leakage inflates off-resonance floors. A window suppresses the ends of the segments;
`overlap=0.5` recovers most of what they hold. The bins scatter by $1/\sqrt{n}$ of their mean, with
$n$ = `effective_averages`: 100 for 100 segments, and 189 for the 199 half-overlapping ones of the same run
with a Hann window.

The PSD of one coordinate is fitted right away (`fit=False` skips this; `fit_PSD` repeats it, e.g. with another
`fit_range`) with a Lorentzian on a white floor, where $A = 2k_B T_\mathrm{eff}/m$ for a two-sided and twice that
for a one-sided PSD:

$$
S(\omega) = \frac{A\Gamma}{(\Omega^2 - \omega^2)^2 + \Gamma^2\omega^2} + S_\mathrm{floor}.
$$

- **Results:** `Ωfit`, `Γfit`, `Afit` and `floor_fit`, with the standard deviations `Ωfit_sd` etc. that the number of
  averages, the overlap and the window imply. `temperature_via_fit` uses $A$. `temperature_via_area` uses the
  variance of the trace, minus the `detection_floor` that a simulation has added. The floor of a measured trace
  is not known to it, so there the fit is the better choice.
- **Resolution:** a segment of length $T_\mathrm{seg}$ broadens the line, by $2/T_\mathrm{seg}$ in $\Gamma$ without a
  window. `Γfit` is corrected for this, but a line narrower than three bins of $1/T_\mathrm{seg}$, such as that of
  $z$ below (4 Hz), cannot be fitted: there is a `LevisimWarning`, and the results are `None`.
- **Anharmonicity:** the frequencies of `Trap` are those of small oscillations. The thermal motion of an uncooled
  $z$, up to 225 nm rms, lowers $\Omega_x$ and $\Omega_y$ by 0.5 % on average and makes them wander: over 24 runs
  like the one below, $\Gamma_\mathrm{fit}$ is on average 6(2) % above $\Gamma_x$ and 3(1) % above $\Gamma_y$. With
  $z$ cooled too (`Trap(Γ_fbz=5*kHz)`), the mean fits of $T_\mathrm{eff}$, $\Gamma$ and $\Omega$ agree with the values
  of `Trap` to 0.6 %, within the scatter of 24 runs.

Pass a list of runs (or a multi-trajectory `CavitySimulation` with `ensemble=True`) to lower bin
scatter to $1/\sqrt{\text{members}\times\text{segments}}$ without coarsening $\Delta f$:

```python
from levisim.analysis.spectral_density_estimate import SpectralDensityEstimate
from levisim.simulation import FreeSpaceSimulation
from levisim.physics.trap import Trap

trap = Trap()
runs = [FreeSpaceSimulation(trap=trap, num_samples=2**18, seed=s) for s in range(8)]
Sxx = SpectralDensityEstimate(runs, 'xx', num_segments=16, window='blackmanharris')
```

## Worked example

```python
from levisim.analysis.spectral_density_estimate import SpectralDensityEstimate
from levisim.core.units import μs
from levisim.simulation import FreeSpaceSimulation
from levisim.physics.trap import Trap

trap = Trap()  # 485 mW, 1064 nm; 60.1 nm silica bead; 4e-3 mbar; β = √2, ψ = 45°
sim = FreeSpaceSimulation(trap=trap, num_samples=2_000_000, Δt=0.1*μs, seed=2026, detection_floor=1e-27)

Sxx = SpectralDensityEstimate(sim, 'xx', num_segments=100)
Sxy = SpectralDensityEstimate(sim, 'xy', num_segments=100)
theory = trap.theory
print(trap.T_eff['x'], Sxx.temperature_via_fit)  # 1.235 and 1.209 K, the latter ±0.032 K
```

`docs/guide/scripts/stochastic_example.py` generates the plots below:

```{levisim-plot} stochastic_psd
:alt: Resonant PSDs and co-spectrum
:fallback: guide/figures/stochastic_psd.png

**(a)** One-sided $S_{xx}$ and $S_{yy}$ against `SpectralDensityTheory` plus floor. **(b)** Co-spectrum
$C_{xy}$, which changes its sign at each of the two resonances, with $\pm 1\sigma$ theory band.
```

```{levisim-plot} stochastic_broadband
:alt: Broadband PSD and detection floor
:fallback: guide/figures/stochastic_broadband.png

**(a)** Broadband $S_{xx}$ with rectangular vs Blackman–Harris windows. **(b)** Ratio to theory plus floor:
windowing removes spectral leakage down to the $10^{-27}$ m²/Hz floor.
```

## Outputs, units, and caveats

- **Units:** SI throughout; angular frequencies $\Omega, \Gamma, \omega$ are in rad/s (`Hz = 2π` in
  `levisim.core.units`), while `SpectralDensityEstimate.freq_range` is in Hz and PSDs are per Hz.
- **Traces:** `sim.x`, `sim.y`, `sim.z` (`Trace` [m], mean-subtracted when `zero_mean=True`); pass
  `store_momenta=True` for `px, py, pz`, `store_radial=True` for `r`. `sim.X` holds the noise-free
  $(N+1, 6)$ state; `sim.temperature_via_variance(axis)` computes equipartition temperature.
- **Caveats:** Classical dynamics only (no quantum back-action); Markovian white gas bath; ideal
  delay-free feedback; directed force in $x$–$y$ only; no recoil heating unless
  `trap.tweezer.noise_in_simulation = True`. In the default trap it exceeds the gas heating below about
  $3\times10^{-7}$ mbar along $z$, and a `LevisimWarning` says when it would add more than 10 % to the energy
  of the motion (`MultiTrap` and `CavitySimulation` include it); point-dipole Rayleigh bead unless using [Mie / non-spherical shapes](../concepts/particles_and_materials.md).
