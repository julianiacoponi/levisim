<p align="center">
  <img src="https://raw.githubusercontent.com/julianiacoponi/levisim/main/docs/_static/brand/levisim_logo_light.png" alt="levisim" width="560">
</p>

# levisim

**Interactive 3D Web Labs (zero install):** <https://julianiacoponi.github.io/levisim/labs/> &middot; **Documentation & API:** <https://julianiacoponi.github.io/levisim/>

`levisim` is a Python (and Fortran 2008) simulation suite for **levitated optomechanics**, built around multi-particle coherent-scattering cavity optomechanics and nanoparticle arrays:

- **Multi-particle coherent-scattering cavity QLT (`MultiTrap`).** Solves $N$ levitated particles (1D–3D plus librations) coupled to a shared cavity mode via seven cross-checked analytical and numerical routes (agreeing to `< 3e-13`), including static cavity shifts, dispersive pull, and drift-matrix linear stability.
- **Composable traps, shapes & interactions.** Combine `Tweezer` (Gaussian & Richards–Wolf `FocussingOptics`), `DarkFocusTweezer` (optical bottle beam), `PaulTrap` (Mathieu stability & micromotion), `MagneticTrap` (diamagnetic multipoles & eddy damping), `MeissnerImagePlane`, `Gravity`, `Feedback`, non-spherical particles (`Spheroid`, `Ellipsoid`, `Cylinder`, `Dumbbell`, `TabulatedParticle`, Mie scattering), 6-DOF `RigidBodySimulation`, and pairwise `OpticalBinding`, `Coulomb`, `NewtonianGravity`, and `Casimir` interactions.
- **Time-domain stochastic & nonlinear solvers.** `FreeSpaceSimulation`, exact linear and split-step nonlinear `CavitySimulation`, `MultiParticleFreeSpaceSimulation`, `SpectralDensityEstimate`, and `SpectralDensityTheory`, accelerated by Numba JIT (`levisim[fast]`) and an optional Fortran 2008 C-ABI backend.
- **Quantum states & two-tone entanglement.** Van Loan / Lyapunov covariance, exact multi-tone Floquet drives (`multitone`, `two_tone`, `two_tone_traps`), quadrature squeezing, filtered propagating `output_modes`, and Gaussian-state PPT log-negativity (`gaussian_states`).
- **Interactive 3D web labs, geometric algebra & paper reproductions.** Six Three.js optical-bench labs (`levisim-web`, or live in the browser at <https://julianiacoponi.github.io/levisim/labs/>), the optional `levisim.ga` geometric-algebra subpackage with eleven interactive scenes (<https://julianiacoponi.github.io/levisim/ga/index.html>), and 20 published paper reproductions in the repository gallery.

## Installation

Requires Python ≥ 3.10 (`numpy>=2.0`, `scipy>=1.13`, `matplotlib>=3.8`, `loguru>=0.7`, `tqdm>=4.60`):

```sh
pip install levisim              # core package + `levisim-web` 3D labs
pip install "levisim[fast]"      # optional: numba JIT compiled stochastic loops (~100x speedup)
```

Optional extras: `fast` (`numba`), `mie` (`miepython` exact Mie scattering), `ga` (`numga` geometric algebra), `notebooks`, `docs`, `dev`.

## Quickstart

```python
import numpy as np
from levisim.analysis.gaussian_states import mean_phonon_numbers
from levisim.core.units import kHz, degrees
from levisim.multiphysics.covariance import dimension_covariance, steady_state_covariance
from levisim.multiphysics.enums import QuantumLinearTheoryMethod
from levisim.multiphysics.multitrap import MultiTrap
from levisim.multiphysics.utils.shelf import DEFAULT_cavity_kwargs, DEFAULT_gas_kwargs

mtrap = MultiTrap(
    num_traps=2,
    Cartesian_axes_per_trap=2,
    gas_kwargs=DEFAULT_gas_kwargs,
    cavity_kwargs=DEFAULT_cavity_kwargs,
    φn_dict={2: 30*degrees},                 # second tweezer's phase
    ω_range=np.arange(125, 165, 0.02) * kHz,  # angular units: kHz is 2π × 10³ rad/s
)
assert mtrap.is_stable
S_hh = mtrap.homodyne_spectrum(QuantumLinearTheoryMethod.LINEAR_AMPLIFIER_MODEL)
V = steady_state_covariance(mtrap)
n = mean_phonon_numbers(dimension_covariance(mtrap, V, list(mtrap.dimensions)))
```

`levisim` is licensed under the GNU GPL v3.0 or later. Parts of it were written with LLMs at the author's request; `DISCLAIMER.md` in the repository records which.
