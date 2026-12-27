# Spectra of several particles in one cavity

{class}`~levisim.multiphysics.multitrap.MultiTrap` computes optical and mechanical spectra for one or
more particles coupled to a shared cavity mode. Notation and normalisation follow
[Conventions](../concepts/conventions.md).

## Building a system

A `MultiTrap` is specified by the particle count, the Cartesian axes per particle (`1` = $x$, `2` =
$x, y$, `3` = $x, y, z$, or an explicit axis tuple including rotational librations), the gas and
cavity parameters, and the angular-frequency grid `ω_range`:

```python
import numpy as np
from levisim.core.units import kHz
from levisim.multiphysics.multitrap import MultiTrap
from levisim.multiphysics.utils.shelf import DEFAULT_cavity_kwargs, DEFAULT_gas_kwargs

mtrap = MultiTrap(
    num_traps=3,
    Cartesian_axes_per_trap=2,
    gas_kwargs=DEFAULT_gas_kwargs,
    cavity_kwargs=DEFAULT_cavity_kwargs,
    φn_dict={2: 0.0, 3: 0.0},  # the same phase for the three tweezers: every mode is damped
    ω_range=np.arange(110, 170, 0.01) * kHz,
)
```

Each degree of freedom is indexed as `'x1'`, `'y1'`, `'x2'`, … and stored as a
{class}`~levisim.multiphysics.dimension.Dimension` in `mtrap.dimensions[label]` (holding `Ω`, `Γ`,
coupling, and susceptibility). Call `mtrap.info`, `mtrap.info_per_trap`, and
`mtrap.info_per_dimension` for summaries.

Parameters can be supplied in two ways:

- **Physical parameters** (default): tweezers, beads, and cavity standing-wave positions determine
  trap frequencies and coherent-scattering couplings. Pass `tweezers=[Tweezer(...), ...]`,
  `beads=[Bead(...), ...]`, `trap_kwargs=[dict(...), ...]` (extra force elements, or the measured
  frequencies of some axes, `override_Ω_dict={'x': 150*kHz}`, with the keys `'x'`, `'y'`, `'z'` in every
  trap), or `φn_dict={2: 30*degrees}` to override the built-in 9-trap defaults. The cavity is
  driven at the first tweezer's frequency unless `cavity_kwargs` sets `ωtw`.
- **Toy parameters**: pass `toy_params=dict(...)` to set frequencies via `Ω_model` (`'pairs'`,
  `'equal spacing'`, …) and couplings/phases directly (`gjn_dict`, `φn_dict`, `toy_gx`, `toy_gy`,
  `toy_gz`). Ready-made presets live in {mod}`levisim.multiphysics.utils.shelf`. To change one effective
  number of a physical system, `mtrap.to_toy_params()` returns the `toy_params` and `cavity_kwargs` that
  rebuild it, with the masses (`m`, one or a list) and the phases of the couplings off the node.

**Key options and caveats:**

- **Photon recoil** (`photon_recoil=True` by default for physical setups) raises each mechanical
  bath occupation from $n$ to $n + \Gamma_\mathrm{rec}/\Gamma$ without changing the drift matrix.
  Set `photon_recoil=False` to exclude it; at zero gas pressure it is skipped with a warning. Every
  motion gets its own independent bath, so the $x$–$y$ correlation of the recoil of a dipole that lies
  between $x$ and $y$ (rotated polarisation, tilted particle) is left out.
- **Frequency grid (`ω_range`)**: evaluated pointwise in angular frequency (`kHz` = $2\pi\times10^3$
  rad/s). Choose a step well below the narrowest linewidth, `-2 * mtrap.max_growth_rate` (86 Hz in
  the example above, with steps of 10 Hz), and include negative frequencies when sideband asymmetry
  or spectral integrals matter.
- **Built once**: the drift and noise matrices are built at construction. A later edit of a tweezer,
  bead, gas or interaction has no effect on them, and the next spectrum issues a `LevisimWarning`:
  build a new `MultiTrap` to change the physics. `ω_range` and the detection settings (`cavity.θhom`,
  `Ωhet`, `detected_port`) can be changed at any time.
- **Equilibrium linearisation & Brownian bath**: by default `MultiTrap` linearises at the trap
  centres with a rotating-wave bath. Off-node setups can linearise at the exact static equilibrium
  of the nonlinear coherent-scattering potential, and `brownian_bath=True` switches to momentum-only
  Brownian noise (supported by the Linear Amplifier Model methods). That white noise has no
  commutator, so each bath gives $n + \tfrac12$ to both sidebands instead of $n + 1$ and $n$: below an
  occupation of about 10 the sideband heights are wrong, the light can fall below the shot noise, and
  `MultiTrap` warns.

```python
mtrap_eq = MultiTrap.from_nonlinear_equilibrium(
    num_traps=1, Cartesian_axes_per_trap=3,
    gas_kwargs=DEFAULT_gas_kwargs, cavity_kwargs=DEFAULT_cavity_kwargs,
    brownian_bath=True,
)
```

See [Static cavity shifts](../concepts/static_cavity_shifts.md) for how equilibrium displacements and
dispersive shifts enter `MultiTrap`.

## Optical and mechanical spectra

```python
from levisim.multiphysics.enums import QuantumLinearTheoryMethod

LAM = QuantumLinearTheoryMethod.LINEAR_AMPLIFIER_MODEL
S_hh = mtrap.homodyne_spectrum(LAM)                  # shot-noise units, at mtrap.cavity.θhom
S_het = mtrap.heterodyne_spectrum(LAM)               # shot-noise units, S_{a_out a_out}(ω)
psd_array, psd_dict = mtrap.all_position_power_spectra(LAM)
S_x1x1 = mtrap.position_power_spectrum('x1', LAM)
S_x1x2 = mtrap.position_cross_spectrum('x1', 'x2', LAM)
```

Position spectra are returned in dimensionless $\hat{q}_{j_n}$ units; pass `zpf_scaled=False` to
scale by $x_\mathrm{zpf}^2$ (see [Spectral densities](../concepts/conventions.md#spectral-densities)).
Prefer `all_position_power_spectra` when querying multiple modes, as single-mode calls rebuild the
linear system per call.

```{levisim-plot} cavity_detuning_sweep
:alt: Homodyne spectrum map and steady-state phonon occupancies vs cavity detuning
:fallback: guide/figures/quickstart_detuning.png

Detuning sweep of the two-particle quickstart system ($\phi_2 = 30^\circ$,
`docs/guide/scripts/quickstart_homodyne.py`). **(a)** Homodyne spectrum $S_{hh}(\omega, \Delta)$ vs
cavity detuning $-\Delta/2\pi$. **(b)** Steady-state phonon occupancy $\langle b^\dagger b \rangle$ from
`steady_state_covariance`, showing the dark-mode cooling bottleneck on $y_2$.
```

## Cross-checking methods and covariance states

Every spectral call accepts any supported `QuantumLinearTheoryMethod`, and the routes agree to
rounding error:

```python
import numpy as np

S_hh_hyb = mtrap.homodyne_spectrum(QuantumLinearTheoryMethod.NUMERICAL_HYBRIDISATION)
np.testing.assert_allclose(S_hh_hyb, S_hh, rtol=1e-6)
```

See [Calculation methods](../concepts/calculation_methods.md) for the seven QLT routes and their
agreement, [Stability](../concepts/stability.md) for checking `mtrap.is_stable`, and
[Two-tone entanglement](two_tone_entanglement.md) for steady-state Lyapunov covariances
({func}`~levisim.multiphysics.covariance.steady_state_covariance`) and multi-tone Floquet drives.
