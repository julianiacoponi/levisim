# Two-tone steady-state entanglement

`levisim` provides a complete Gaussian-state and Floquet toolkit for modelling steady-state
two-mode entanglement in multi-tone coherent-scattering cavity optomechanics (Woolley & Clerk,
Phys. Rev. A **89**, 063805 (2014); Deplano et al., Nat. Commun. **16**, 4215 (2025)). See the
interactive walkthrough in
[`notebooks/tutorials/04_two_tone_entanglement.ipynb`](https://github.com/julianiacoponi/levisim/blob/main/notebooks/tutorials/04_two_tone_entanglement.ipynb)
and the **Two-Tone Entanglement Cavity** 3D web lab ([Interactive 3D web labs](../interactive_labs.md)).

## Mechanism and entanglement measure

A single red-detuned tweezer tone mediates phonon exchange ($\hat b_x^\dagger \hat b_y$) but leaves
the steady state separable. Driving with two tones at $\omega_c \mp \bar\Omega$, where
$\bar\Omega = (\Omega_x + \Omega_y)/2$ and $\delta = \Omega_x - \Omega_y \neq 0$, makes red
anti-Stokes and blue Stokes scattering degenerate inside the cavity linewidth, cooling the two
Bogoliubov modes

$$
\hat\beta_1 \propto c_- G_x \hat b_x + c_+ G_y \hat b_y^\dagger, \qquad
\hat\beta_2 \propto c_- G_y \hat b_y + c_+ G_x \hat b_x^\dagger \qquad (c_+ < c_-)
$$

towards a two-mode squeezed vacuum with ideal entanglement $E_N = 2r$, where
$\tanh r = G_+/G_- = c_+/c_-$ for equal couplings $G_\pm = c_\pm G$. At fixed total power an ideal
reservoir (every Bogoliubov mode resolved and well inside the cavity line) entangles above the
cooperativity $C_\mathrm{th} = 2 + 2\sqrt{2} \approx 4.83$. For the calibration used below, the finite
$\kappa$ and mode splitting raise the threshold to 5.84 in the rotating-wave approximation (RWA), and the
counter-rotating sidebands at $\pm 2\bar\Omega$ to 6.20 in the full Floquet model, from where on the state
is entangled during a part of each drive period (from 6.6 on, at all times).

For two-mode Gaussian states with $4\times 4$ quadrature covariance $V$ (vacuum $= \mathbb{1}$),
the Peres–Horodecki (PPT) **logarithmic negativity** is necessary, sufficient, and quadrature-basis
invariant:

$$
E_N = \max(0, -\ln \tilde\nu_-),
$$

where $\tilde\nu_-$ is the smallest symplectic eigenvalue of the partially transposed covariance
matrix (`levisim.analysis.gaussian_states.log_negativity`).

Because coherent-scattering tones also form the optical trap, co-polarised tones create an intensity
beat at $2\bar\Omega$ that parametrically destabilises the trap. **Orthogonally polarised tones**
cancel the intensity beat at every NA (from the Richards–Wolf focal expansion in
{mod}`levisim.physics.focal_expansion`), leaving a pure $xy$ polarisation-rotation beat that acts as
a resonant two-mode squeezing drive in the rotating frame.

## Modules

| Module | Role |
|---|---|
| {mod}`levisim.multiphysics.covariance` | Real quadrature drift/diffusion matrices and Lyapunov steady state (`steady_state_covariance`, `dimension_covariance`) |
| {mod}`levisim.multiphysics.multitone` | Arbitrary multi-tone drives (`Tone`, `QuadraticPotential`, `MultiToneDrive`), exact Floquet `periodic_steady_state` |
| {mod}`levisim.multiphysics.two_tone` | Deplano et al. (2025) calibration (`deplano2025_multitrap`), Floquet & RWA solvers (`two_tone_steady_state`), Bogoliubov analysis |
| {mod}`levisim.multiphysics.two_tone_traps` | Polarisation-resolved multi-tone traps, cavity geometry (`CavityGeometry`), off-node carrier terms, several particles in the carrier field of all tweezers (`common_cavity_field`) |
| {mod}`levisim.physics.focal_expansion` | Second-order Richards–Wolf focal moments and two-tone interference Hessians (`FocalExpansion`, `polarisation_matrix`) |
| {mod}`levisim.analysis.gaussian_states` | `log_negativity`, `partially_transposed_symplectic_eigenvalues`, Duan & Hillery–Zubairy criteria, Gaussian discord, phase averaging |

## Recipes

**Beat-free two-tone Floquet steady state:**

```python
from levisim.multiphysics.two_tone import deplano2025_multitrap, two_tone_steady_state

mtrap = deplano2025_multitrap(Γ_scale=1/3, balanced=True)
res = two_tone_steady_state(mtrap, ratio=0.525)   # E_N ≈ 0.18
print(res.summary_str)
```

```{levisim-plot} two_tone_entanglement
:alt: Logarithmic negativity E_N (Floquet vs RWA), Duan witness, and Bogoliubov occupancies vs drive ratio

Sweep of the drive ratio $G_+/G_-$ for the Deplano et al. (2025) calibration (`Γ_scale = 1/3`,
`balanced=True`). **(a)** Exact Floquet vs RWA logarithmic negativity $E_N$ and Duan witness
violation $1 - \Delta_\mathrm{Duan}$. **(b)** Bogoliubov mode occupancies and the stability margin
$1 - |\mu|$, with $\mu$ the largest Floquet multiplier: the part of the slowest deviation from the steady
state that decays in one drive period $2\pi/\bar\Omega$ (0.175 at the ratio 0.525). It reaches 0 at the
instability threshold $G_+ = G_-$.
```

**Orthogonally polarised tones with full focal-field beat:**

```python
import numpy as np
from levisim.core.constants import π
from levisim.core.units import kHz
from levisim.analysis.gaussian_states import log_negativity
from levisim.multiphysics.covariance import dimension_covariance
from levisim.multiphysics.two_tone import DEPLANO2025 as P
from levisim.multiphysics.two_tone_traps import (
    CavityGeometry, deplano2025_tweezer, multitone_drive, tweezer_trap, two_tone_tones,
)

optics, _, ω_d, m = deplano2025_tweezer()
geom = CavityGeometry(θ=π/4)
tones = lambda ν: two_tone_tones(ν, 0.5, ψ_red=π/2, ψ_blue=0.0, offset=-2.33*kHz, common_shift=5.60*kHz)
trap = tweezer_trap(optics, tones(115.8*kHz), geom, ω_d, m, κ=P['κ'])
trap = tweezer_trap(optics, tones(np.mean(list(trap.frequencies.values()))), geom, ω_d, m, κ=P['κ'])
heating = {'x1': P['Γx_decoherence'] / 3, 'y1': P['Γy_decoherence'] / 3}
mtrap, drive = multitone_drive([trap], P['κ'], heating, frame_offset=5.60*kHz)
ss = drive.periodic_steady_state(8)
E_N = np.mean([log_negativity(dimension_covariance(mtrap, V, ['x1', 'y1'])) for V in ss.covariances])
```

## Key caveats

- **Mode splitting ($\delta \neq 0$):** Degenerate frequencies leave a dark Bogoliubov mode uncooled;
  conversely $\delta \gg \kappa$ pushes sidebands outside the cavity linewidth.
- **Difference-frequency lock & phase reference:** Entanglement requires locking the tone difference
  to $\Omega_x + \Omega_y$ within $\sim\pm 1$–$2$ kHz and demodulating with a phase reference locked
  to the tones (phase-averaging erases the pair correlations).
- **Unequal couplings:** From $c_+ G_x = c_- G_y$ on, $\hat\beta_2$ is the creation operator of a mode that
  the cavity heats (`bogoliubov_occupations` then gives the phonon number of that mode). Each of $x$ and
  $y$ is still cooled more than heated, so a steady state exists for every $c_+ < c_-$.
- **Particles off a node:** The frequencies and couplings of a physical `MultiTrap` contain the static
  cavity field of *one* tone of the full power, so `MultiToneDrive` and `two_tone_steady_state` warn when
  they get one off a node. `two_tone_traps` derives the static and the beating field of all tones; for
  several tweezers in one cavity, give each `tweezer_trap` the
  `cavity_field=common_cavity_field(tweezers, κ)` of all of them.
- **Stability margin:** With orthogonal tones, the unconstrained optimum sits right at the parametric
  threshold (`ss.monodromy` eigenvalues near 1); enforce a finite relaxation margin when optimising.
