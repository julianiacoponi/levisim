# Time traces of particles in a cavity

`levisim.CavitySimulation` simulates the optical output leaving a cavity (homodyne, heterodyne, and
photon-flux records) together with the particle positions, from the same linearised physics as
`MultiTrap`. Call `MultiTrap.simulate(...)` to construct one by composition; pass `model='nonlinear'`
to integrate the full un-linearised tweezer and coherent-scattering potential instead.

## Worked example

```python
from levisim import MultiTrap, DEFAULT_cavity_kwargs, DEFAULT_gas_kwargs
from levisim.core.units import Hz, μs
from levisim.simulation import Heterodyne, Homodyne, Position
from levisim.analysis.spectral_density_estimate import SpectralDensityEstimate

mtrap = MultiTrap(num_traps=1, Cartesian_axes_per_trap=2,
                  cavity_kwargs=DEFAULT_cavity_kwargs, gas_kwargs=DEFAULT_gas_kwargs)
sim = mtrap.simulate(num_samples=2**20, Δt=0.1*μs, seed=2026, num_trajectories=16,
                     detection=[Homodyne(), Heterodyne(Ωhet=1e6*Hz), Position('x1'), Position('y1')])

sim.homodyne                                                # trajectory 0 Trace
sim.records['homodyne']                                     # shape (16, 2**20)
f, S = sim.averaged_psd('homodyne', num_segments=16)        # ensemble-averaged two-sided PSD
S_theory = sim.record_spectrum('homodyne', f)               # exact sampled-record spectrum
SpectralDensityEstimate(sim, ('homodyne', 'homodyne'), num_segments=16)
```

The script `docs/guide/scripts/cavity_simulation_example.py` runs this for the shelf 1×2 system
($\kappa/2\pi = 390.35$ kHz, $\Delta/2\pi = -450$ kHz, $\theta_\mathrm{hom} = 45^\circ$;
$\Omega_{x,y}/2\pi = 156.34,\ 135.80$ kHz) and an unstable 2×2 system:

```{levisim-plot} cavity_simulation_psd
:alt: Simulated and theoretical spectra of the cavity simulation
:fallback: guide/figures/cavity_simulation_psd.png

Simulated records against exact theory for the shelf 1×2 system: **(a)** homodyne at $\theta = 45^\circ$,
**(b)** positions $x_1, y_1$, **(c)** heterodyne at $\Omega_\mathrm{het}/2\pi = 1$ MHz showing asymmetric
mechanical sidebands, and **(d)** exponential growth of the linearly unstable 2×2 system started at zero
(matching `max_growth_rate`).
```

## Exact linear model

In the real quadrature basis $u$ of `QuadratureSystem.from_multitrap` — cavity $(A, P)$ followed by
mechanical $(X, P)$ with $X = b + b^\dagger$, $P = i(b^\dagger - b)$ so vacuum has unit covariance —
the dynamics and detector integrals $Y$ form one coupled linear SDE:

$$
\mathrm{d}u = A\,u\,\mathrm{d}t + B\,\mathrm{d}W, \qquad
\mathrm{d}Y = (C u + R Y)\,\mathrm{d}t + D\,\mathrm{d}W + E\,\mathrm{d}V,
$$

with $\tfrac{1}{2}\langle\{\mathrm{d}W, \mathrm{d}W^\top\}\rangle = N\,\mathrm{d}t$ and private
detector vacuum noise $\mathrm{d}V$. Sharing $\mathrm{d}W$ between $u$ and $Y$ preserves the
field–noise correlations responsible for ponderomotive squeezing and sideband asymmetry. Each sample
interval resets $Y$ to zero and stores $\Delta Y / \Delta t$, matching a boxcar-averaging digitiser
($\mathrm{sinc}^2(f\Delta t)$ roll-off; white noise is not aliased).

The augmented state $z = (u, Y)$ is discretised **exactly** over $\Delta t$ via Van Loan's block
matrix exponential (IEEE Trans. Autom. Control **23**, 395 (1978)):

$$
z_{k+1} = \Phi\,(u_k, 0) + \xi_k, \qquad \Phi = e^{\tilde{A}\Delta t}, \qquad
\xi_k \sim \mathcal{N}\!\left(0, \int_0^{\Delta t} e^{\tilde{A}s}\,\tilde{B}\tilde{N}\tilde{B}^\top e^{\tilde{A}^\top s}\,\mathrm{d}s\right),
$$

with exact squaring for large $\kappa\Delta t$. There is no time-step discretisation error at any
$\Delta t$. A `QuadratureSystem` can also be passed directly (e.g. stacked cavity modes from
`levisim.multiphysics.output_modes.stack_cavity_modes`).

- **Initial state:** `initial_state='steady'` (default) draws $u_0$ from `steady_state_covariance`
  and raises `ValueError` for unstable systems; use `initial_state='zero'` (or an explicit array) to
  simulate unstable growth.

## Detection records, ports, and realism

| Record | Observable | Default units |
|---|---|---|
| `Homodyne(θ, η)` | $h = X_\mathrm{out}\cos\theta + P_\mathrm{out}\sin\theta$ | shot-noise units |
| `Heterodyne(Ωhet, η)` | $h(t)$ with $\theta(t) = \Omega_\mathrm{het}t + \phi_0$ | shot-noise units |
| `PhotonNumber(η)` | flux fluctuation $\lvert\bar\alpha_\mathrm{out}\rvert\, h(\theta_\alpha)$, $\theta_\alpha = -\arg\bar\alpha_\mathrm{out}$ | shot-noise units (or photons/s) |
| `Position(label)` | $x = x_\mathrm{zpf}(b + b^\dagger)$ | m, rad for a libration (or `units='zpf'`) |

- **Output convention:** $a_\mathrm{out} = -\sqrt{\kappa}\,a + a_\mathrm{in}$, with
  $X_\mathrm{out} = a_\mathrm{out} + a_\mathrm{out}^\dagger$ and
  $P_\mathrm{out} = i(a_\mathrm{out} - a_\mathrm{out}^\dagger)$, matching
  `MultiTrap.homodyne_spectrum` at `cavity.θhom = θ`. Note $P_\mathrm{out}$ carries the opposite
  sign to the intracavity quadrature $P = i(a^\dagger - a)$.
- **Heterodyne vs `MultiTrap.heterodyne_spectrum`:** `MultiTrap.heterodyne_spectrum` returns the
  LO-frame spectrum $S_{a_\mathrm{out}a_\mathrm{out}}(\omega)$, whereas `Heterodyne(Ωhet)` beats the
  output at $\Omega_\mathrm{het}$ (integrated exactly inside each sample interval), giving the
  symmetrised two-sideband spectrum
  $S_h(\omega) = S_{a_\mathrm{out}a_\mathrm{out}}(\omega + \Omega_\mathrm{het}) + S_{a^\dagger_\mathrm{out}a^\dagger_\mathrm{out}}(\omega - \Omega_\mathrm{het})$.
- **Sampling & spectra:** Every record averages over $\Delta t$ by default; `Position(label,
  sampling='instantaneous', trace_label=...)` samples $u(t_k)$ directly (no $\mathrm{sinc}^2$, full
  Nyquist aliasing). `sim.record_spectrum(label, f)` gives the exact discrete-time spectrum including
  aliasing (`kind='continuous'` omits aliasing). `sim.averaged_psd` wraps `SpectralDensityEstimate`
  and returns two-sided PSDs (vacuum = 1; one-sided `SpectralDensityEstimate` puts vacuum at 2).

### Fabry–Pérot ports

Pass `κ_ports=(κ_1, κ_2)` and `κ_loss` in `cavity_kwargs` (with $\kappa = \sum_j \kappa_j + \kappa_\mathrm{loss}$)
to model separate mirror outputs and internal loss, each with independent vacuum noise. Port $j$ has
effective efficiency $\eta_j = \kappa_j/\kappa$ on single-port spectra (`detected_port=j`), while
`CavitySimulation` tracks all ports jointly so cross-port correlations are exact:

```python
κ = mtrap.cavity.κ
two_ports = MultiTrap(num_traps=1, Cartesian_axes_per_trap=2, gas_kwargs=DEFAULT_gas_kwargs,
                      cavity_kwargs={**DEFAULT_cavity_kwargs, 'κ_ports': (0.6*κ, 0.3*κ), 'κ_loss': 0.1*κ})
sim = two_ports.simulate(num_samples=2**16, Δt=0.1*μs, seed=1,
                         detection=[Homodyne(port=0, label='transmitted'), Homodyne(port=1, label='reflected')])
```

### Detection realism options

| Option | Effect |
|---|---|
| `η` | Detection efficiency: $S - 1 \to \eta(S - 1)$ via private vacuum noise. |
| `phase_noise` | LO `PhaseNoise.white(S_φ)`, `.random_walk(D)`, or `.ornstein_uhlenbeck(σ, τ)` held per sample. |
| `static_carrier=True` | Adds port static field $\bar\alpha_\mathrm{out} = -\sqrt{\kappa_j}\,\alpha$ to `Homodyne`/`Heterodyne` (converting LO phase noise into amplitude/phase fluctuations). |
| `electronic_noise` | Additive white one-sided noise PSD in the record's final units. |
| `volts` | `VoltageConversion(power, responsivity, transimpedance_gain)` scaling to $V = G\sqrt{e\mathcal{R}P}\,h$, with $P$ the power on the photodiode. For a `PhotonNumber` without `power` the photocurrent is $e\eta\bar\Phi$, whatever $\mathcal{R}$ is; $\eta$ includes the quantum efficiency $\mathcal{R}\hbar\omega/e$, so a larger $\eta$ gives a warning. |

Use `channels = sim.save_matfile('run.mat')` to export records directly in the layout read by
`levisim.data.Experiment`. Note that `sim.record_spectrum` accounts for `η`, `electronic_noise`,
`detection_floor`, and `volts`, but not `phase_noise` or `static_carrier`.

## Nonlinear model (`model='nonlinear'`)

```python
sim = mtrap.simulate(model='nonlinear', num_samples=2**20, Δt=0.1*μs, seed=1,
                     detection=[Homodyne(), Position('z1')])
sim.nonlinear_model.r_eq   # equilibrium displacement per particle [m]
sim.nonlinear_model.α_eq   # static intracavity amplitude [√photons]
```

With physical `MultiTrap` parameters, `model='nonlinear'` integrates all three axes of every particle
from a single classical Hamiltonian (`levisim.physics.coherent_scattering.optical_potential`), so the
cavity drive and optical back-action force are conjugate by construction:

$$
H = -\hbar\Delta\lvert\alpha\rvert^2 + \sum_n \!\left[\frac{p_n^2}{2m_n} + U_{\mathrm{tw}}(r_n)
    - 2E_{d,n}\,\mathrm{Re}\big(\alpha_n^* D_n(r_n)\big)
    - \alpha_{\mathrm{pol}} E_0^2 \lvert\alpha\rvert^2 \cos^2(k\,\mathbf{d}\cdot r_n + \Phi_n)\right],
$$

with $\alpha_n = \alpha e^{-i\phi_n}$ and scattering amplitude
$D_n(r) = \sin\theta\, f(r)\cos(k\,\mathbf{d}\cdot r + \Phi_n)\,e^{i(kz - \arctan(z/z_R))}$. Hamilton's
equations plus cavity decay, damping (`damping='velocity'` Langevin default or `'symmetric'` RWA),
trap force elements $F_\mathrm{elements}$, and optional pair `interactions` give:

$$
\dot\alpha = (i\Delta - \kappa/2)\alpha + \sum_n i\omega_{d,n} e^{i\phi_n} D_n(r_n)
  + \sum_n i\delta_n \cos^2(k\,\mathbf{d}\cdot r_n + \Phi_n)\alpha + \sum_j \sqrt{\kappa_j}\,\alpha_{\mathrm{in},j},
$$

$$
\dot p_n = F_\mathrm{elements}(r_n) + 2E_{d,n}\,\mathrm{Re}(\alpha_n^*\nabla D_n)
  - \alpha_{\mathrm{pol}} E_0^2\lvert\alpha\rvert^2 k\sin\big(2(k\,\mathbf{d}\cdot r_n + \Phi_n)\big)\mathbf{d}
  + \sum_m F_{nm} - \Gamma_n p_n + \text{noise}.
$$

**Equilibrium & Strang split-step integrator:** Before stepping, Newton's method finds the full
static equilibrium `(r_eq, α_eq)`, or levisim follows the forces to it where Newton's method ends at a
saddle; states and `Position` traces are stored relative to it. Each interval applies a second-order
Strang splitting $L(h/2)N(h)L(h/2)$ ($h = \Delta t/\text{substeps}$), advancing the
equilibrium-linearised drift and detector records *exactly* via Van Loan and integrating
only the nonlinear remainder $R(u) = F(u_\mathrm{eq} + u) - J u$ with Runge–Kutta, so the step need not
resolve the oscillations, only the rf field of a `PaulTrap` (5 steps per period or more). `integrator='heun'` is
available as a cross-check. It heats the motion and raises the frequencies like Heun's scheme in free space: with
$\Delta t = 0.1\ \mu$s the variances of $x$ and $y$ in this example come out 4 and 1.5 % too large. Off the
standing-wave node, the force of the cavity field shifts
$r_\mathrm{eq}$ by tens of nm along $z$; use `MultiTrap.from_nonlinear_equilibrium(...)` when you want
linear spectra evaluated at the same true equilibrium. The scattering force of the tweezer itself, which moves
a 60 nm sphere by 355 nm, is left out unless `trap_kwargs=[{'photon_recoil': True}]` adds it (see
[Static cavity shifts](../concepts/static_cavity_shifts.md#linearising-at-the-true-equilibrium)).

**Initial state:** `initial_state='steady'` draws the start from the steady state of the *linearised* model. In
ultra-high vacuum that can be a state the trap does not hold: at $10^{-9}$ mbar the recoil of the light heats an uncooled
$z$ motion to $7\times10^4$ K in a trap 25 000 K deep, though only after $1/\Gamma = 38$ hours. levisim warns when the
trap is not harmonic over the extent of the start state; use `initial_state='equilibrium'` (at rest) then.

```{levisim-plot} cavity_nonlinear_growth
:alt: Growth and saturation of the unstable 2x2 system
:fallback: guide/figures/cavity_nonlinear_growth.png

Nonlinear saturation of the linearly unstable 2×2 system (`docs/guide/scripts/cavity_nonlinear_example.py`).
The standing-wave periodicity limits the $x$–$y$ runaway once $k\,\mathbf{d}\cdot r \sim 1.8$ rad and
transfers energy into $z$; starting $z$ from its thermal state suppresses the instability altogether.
```

## Performance and backends

Pass `num_trajectories=K` to vectorise ensembles in one call. With `levisim[fast]` (Numba) installed,
`backend='auto'` compiles the time loop when the run has at least $2^{14}$ steps (`num_samples` for
linear, `num_samples * substeps` for nonlinear) and state dimension $n \le 384$ (linear) or $n \le 128$
(nonlinear). The nonlinear Numba kernel supports `Tweezer`, `PhotonRecoil`, `Gravity`,
`HarmonicPotential`, `Feedback`, static `MagneticTrap` sources (polynomial, loop, cuboid, summed),
`UniformElectricField`, power-law pair interactions (`Coulomb`, `NewtonianGravity`, `Casimir`), and
one `OpticalBinding`; time-dependent elements (such as `PaulTrap`) or custom elements fall back to
NumPy. See [Performance & Fortran backend](performance_and_fortran.md) for full backend rules.
