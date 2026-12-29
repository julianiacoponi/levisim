<p align="center">
  <img src="https://raw.githubusercontent.com/julianiacoponi/levisim/main/docs/_static/brand/levisim_logo_light.png" alt="levisim" width="560">
</p>

# levisim

**Interactive 3D Web Labs (zero install):** <https://julianiacoponi.github.io/levisim/labs/> &middot; **Documentation & API:** <https://julianiacoponi.github.io/levisim/>

`levisim` is a simulation platform for **levitated-particle physics**: particles held in vacuum by optical, electric and magnetic traps, alone or in arrays, in free space or in a cavity, computed by analytic theory and by stochastic simulation.

## Install

One command installs the library, the 3D web labs, the source of the Fortran engine and 21 notebooks (Python 3.10 or newer):

```sh
pip install levisim
```

Open the web labs in your browser:

```sh
levisim-labs
```

Copy the notebooks and the Fortran source to a new folder, `levisim-examples`:

```sh
levisim-examples
```

Add Numba for stochastic simulations that are up to 100 times faster:

```sh
pip install "levisim[fast]"
```

Extras combine, as in `pip install "levisim[fast,notebooks]"`. The others are `mie` (`miepython` exact Mie scattering), `ga` (`numga` geometric algebra, needs Python ≥ 3.11), `docs` and `dev`. To update an older version, add `--upgrade`. Building the Fortran engine is optional and needs `gfortran` and LAPACK. The library itself depends on `numpy>=2.0`, `scipy>=1.13`, `matplotlib>=3.8`, `loguru>=0.7` and `tqdm>=4.60`.

## What it covers

It began as the code behind three papers in levitated cavity optomechanics (Phys. Rev. Research **5**, 013013; **6**, 013129; **8**, 033286), and those systems remain its core:

- **Multi-particle coherent-scattering cavity QLT (`MultiTrap`).** Solves N levitated particles (1D–3D plus librations) coupled to a shared cavity mode via seven cross-checked analytical and numerical routes (agreeing to rounding error), including static cavity shifts, dispersive pull, and drift-matrix linear stability.
- **Composable traps, shapes & interactions.** Combine `Tweezer` (Gaussian beam), `VectorialTweezer` (Richards–Wolf focus of linearly, radially or azimuthally polarised light), `DarkFocusTweezer` (optical bottle beam), `PaulTrap` (Mathieu stability & micromotion), `MagneticTrap` (diamagnetic multipoles & eddy damping), `MeissnerImagePlane`, `Gravity`, `Feedback`, non-spherical particles (`Spheroid`, `Ellipsoid`, `Cylinder`, `Dumbbell`, `TabulatedParticle`, Mie scattering), 6-DOF `RigidBodySimulation`, and pairwise `OpticalBinding`, `Coulomb`, `NewtonianGravity`, and `Casimir` interactions.
- **Time-domain stochastic & nonlinear solvers.** `FreeSpaceSimulation`, exact linear and split-step nonlinear `CavitySimulation`, and `MultiParticleFreeSpaceSimulation`, accelerated by Numba JIT (`levisim[fast]`), with `SpectralDensityEstimate` and `SpectralDensityTheory` for their spectra, and an optional Fortran 2008 C-ABI engine.
- **Quantum states & two-tone entanglement.** Van Loan / Lyapunov covariance, exact multi-tone Floquet drives (`multitone`, `two_tone`, `two_tone_traps`), quadrature squeezing, filtered propagating `output_modes`, and Gaussian-state PPT log-negativity (`gaussian_states`).
- **Interactive 3D web labs & paper reproductions.** Three.js labs, live in the browser at <https://julianiacoponi.github.io/levisim/labs/> or on your own computer with `levisim-labs`, and published paper reproductions in the repository's notebook gallery.
- **Geometric algebra.** The optional `levisim.ga` subpackage restates eleven pieces of the physics with numga, with eleven interactive scenes at <https://julianiacoponi.github.io/levisim/ga/index.html>.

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
    ω_range=np.arange(125, 165, 0.02) * kHz,
)
assert mtrap.is_stable
S_hh = mtrap.homodyne_spectrum(QuantumLinearTheoryMethod.LINEAR_AMPLIFIER_MODEL)
V = steady_state_covariance(mtrap)
n = mean_phonon_numbers(dimension_covariance(mtrap, V, list(mtrap.dimensions)))
```

`levisim` is licensed under the GNU GPL v3.0 or later. Everything up to commit `247fb55` was written by hand; since late October 2026 it has grown with the use of the latest publicly available Claude and Gemini models (`DISCLAIMER.md` in the repository records what each did).
