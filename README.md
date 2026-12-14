<h1 align="center">
  <picture>
    <source media="(prefers-color-scheme: dark)" srcset="docs/_static/brand/levisim_logo_dark.svg">
    <source media="(prefers-color-scheme: light)" srcset="docs/_static/brand/levisim_logo_light.svg">
    <img src="docs/_static/brand/levisim_logo_light.svg" alt="levisim" width="560">
  </picture>
</h1>

<p align="center">
  <a href="https://pypi.org/project/levisim/"><img src="https://img.shields.io/pypi/v/levisim" alt="PyPI"></a>
  <a href="https://pypi.org/project/levisim/"><img src="https://img.shields.io/pypi/pyversions/levisim" alt="Python"></a>
  <a href="https://github.com/julianiacoponi/levisim/actions/workflows/tests.yml"><img src="https://github.com/julianiacoponi/levisim/actions/workflows/tests.yml/badge.svg" alt="tests"></a>
  <a href="https://julianiacoponi.github.io/levisim/"><img src="https://github.com/julianiacoponi/levisim/actions/workflows/docs.yml/badge.svg" alt="docs"></a>
  <a href="https://julianiacoponi.github.io/levisim/labs/"><img src="https://img.shields.io/badge/3D_Web_Labs-6_interactive_benches-d94f3d" alt="Interactive 3D Labs"></a>
  <a href="LICENSE"><img src="https://img.shields.io/badge/licence-GPL--3.0--or--later-blue" alt="licence: GPL v3+"></a>
</p>

<p align="center">
  <strong><a href="https://julianiacoponi.github.io/levisim/labs/">Launch the 6 Interactive 3D Web Labs &rarr;</a></strong>
  &nbsp;&middot;&nbsp;
  <a href="https://julianiacoponi.github.io/levisim/">Documentation &amp; API</a>
  &nbsp;&middot;&nbsp;
  <a href="https://julianiacoponi.github.io/levisim/ga/index.html">Geometric Algebra Scenes</a>
  &nbsp;&middot;&nbsp;
  <a href="https://julianiacoponi.github.io/levisim/notebooks.html">Notebook Gallery</a>
</p>

<p align="center">
  <img src="docs/_static/brand/idents/levisim_idents.gif" width="420" alt="Five short animations of the levisim logo ending on |levisim⟩">
</p>

`levisim` is a Python (and Fortran 2008) simulation suite for **levitated optomechanics**. It was built to model **multi-particle coherent-scattering cavity optomechanics** and **optically levitated nanoparticle arrays** — solving multi-trap mode hybridisation, homodyne/heterodyne cavity spectra, motional cross-spectra, and linear stability via seven cross-checked quantum linear theory (QLT) routes. Around that core, `levisim 1.0` provides a full platform spanning composable optical, Paul, and magnetic traps, non-spherical rotation, pairwise interactions, Gaussian-state entanglement, compiled time-domain stochastic and nonlinear solvers, an optional geometric-algebra module (`levisim.ga`), animated notebook plotting, and six browser-based 3D optical-bench labs.

## Capabilities at a glance

| Domain | Highlights |
|---|---|
| **Multi-trap cavity QLT & stability** | `MultiTrap` solves $N$ particles (1D–3D + librations) coupled to a shared cavity mode across **7 independent QLT methods** (agreeing to `< 3e-13`), including static cavity shifts, dispersive pull, and drift-matrix stability checks (`is_stable`, `drift_eigenvalues`). |
| **Composable traps & force fields** | Combine `Tweezer` (Gaussian & Richards–Wolf `FocussingOptics`), `DarkFocusTweezer` (optical bottle beam), `PaulTrap` (Mathieu stability & micromotion), `MagneticTrap` (diamagnetic multipoles & eddy damping), `MeissnerImagePlane`, `Gravity`, and `Feedback`. |
| **Particles, shapes & 6-DOF rotation** | `Sphere`/`Bead`, `Spheroid`, `Ellipsoid`, `Cylinder`, `Dumbbell`, `TabulatedParticle`, exact `miepython` Mie scattering, Martinetz rotranslational gas damping, cavity librations, and quaternion `RigidBodySimulation`. |
| **Pairwise interactions** | `OpticalBinding` (free-space dyadic Green's tensor, reciprocal & non-reciprocal), `Coulomb`, `NewtonianGravity`, `Casimir`, correlated `brownian_bath`, and `decoherence_budget`. |
| **Quantum states & two-tone entanglement** | Van Loan / Lyapunov covariance, exact multi-tone Floquet drives (`multitone`, `two_tone`, `two_tone_traps`), quadrature squeezing, filtered propagating `output_modes`, and PPT log-negativity (`gaussian_states`). |
| **Stochastic, nonlinear & compiled backends** | `FreeSpaceSimulation`, exact linear & split-step nonlinear `CavitySimulation`, `MultiParticleFreeSpaceSimulation`, and `SpectralDensityEstimate`, accelerated by **Numba JIT** (`levisim[fast]`, ~100× speedup) and an optional **Fortran 2008** C-ABI engine. |
| **Web labs, geometric algebra & reproductions** | **6 zero-install Three.js 3D web labs** (`levisim-web`), optional **`levisim.ga`** geometric-algebra formulation with [10 interactive scenes](https://julianiacoponi.github.io/levisim/ga/index.html) ([`levisim/ga/README.md`](levisim/ga/README.md)), animated spectral plots, and **20 published paper reproductions**. |

## Quickstart

Two nanoparticles ($x$ and $y$ motions each) coupled to one red-detuned cavity via coherent scattering:

```python
import numpy as np
import matplotlib.pyplot as plt

from levisim.analysis.gaussian_states import mean_phonon_numbers
from levisim.core.plotting import set_plt_rcParams_to_xmgrace_style
from levisim.core.units import degrees, kHz
from levisim.multiphysics.covariance import dimension_covariance, steady_state_covariance
from levisim.multiphysics.enums import QuantumLinearTheoryMethod
from levisim.multiphysics.multitrap import MultiTrap
from levisim.multiphysics.utils.shelf import DEFAULT_cavity_kwargs, DEFAULT_gas_kwargs

set_plt_rcParams_to_xmgrace_style()

mtrap = MultiTrap(
    num_traps=2,
    Cartesian_axes_per_trap=2,
    gas_kwargs=DEFAULT_gas_kwargs,          # 1e-6 mbar, 300 K
    cavity_kwargs=DEFAULT_cavity_kwargs,    # Δ = -2π × 450 kHz, L = 0.96 cm, F = 40 000
    φn_dict={2: 30*degrees},                # second tweezer phase (90° is non-reciprocally unstable)
    ω_range=np.arange(125, 165, 0.02) * kHz,
)
assert mtrap.is_stable

S_hh = mtrap.homodyne_spectrum(QuantumLinearTheoryMethod.LINEAR_AMPLIFIER_MODEL)
labels = list(mtrap.dimensions)
V = steady_state_covariance(mtrap)
n = mean_phonon_numbers(dimension_covariance(mtrap, V, labels))  # [139, 161, 76, 486]

fig, ax = plt.subplots()
ax.semilogy(mtrap.ω_range / kHz, S_hh)
ax.margins(x=0)
ax.set_xlabel(r'$\omega / 2\pi$ (kHz)')
ax.set_ylabel(r'$S_{hh}(\omega)$ (shot-noise units)')
fig.savefig('quickstart_homodyne.png')
```

<p align="center">
  <img src="docs/guide/figures/quickstart_homodyne.png" width="88%" alt="Homodyne and displacement spectra of two particles in one cavity">
</p>

`levisim` uses angular frequency units (`kHz = 2π × 10³ rad/s`), and homodyne spectra are in shot-noise units (approaching `1` far from resonance). See [Getting started](https://julianiacoponi.github.io/levisim/getting_started.html) and [Conventions](https://julianiacoponi.github.io/levisim/concepts/conventions.html).

## Interactive 3D web labs

Explore all six Three.js optical-bench laboratories in your browser with **zero installation** at **[julianiacoponi.github.io/levisim/labs/](https://julianiacoponi.github.io/levisim/labs/)**, or launch locally with the live Python `levisim` backend via `levisim-web`:

| Lab | Live Browser Link | Models & Presets | Local CLI |
|---|---|---|---|
| **Coherent-Scattering Cavity** | [Open Cavity Lab](https://julianiacoponi.github.io/levisim/labs/coherent_scattering_cavity/index.html) | $N = 1\text{–}8$ `MultiTrap` QLT, mode rotation, bright/dark comb, stability | `levisim-web --lab cavity` |
| **Free-Space Optical Tweezer** | [Open Tweezer Lab](https://julianiacoponi.github.io/levisim/labs/free_space_tweezer/index.html) | `Trap`, `FreeSpaceSimulation`, directional cross-spectra (Gosling 2024) | `levisim-web --lab tweezer` |
| **Two-Tone Entanglement Cavity** | [Open Two-Tone Lab](https://julianiacoponi.github.io/levisim/labs/two_tone_entanglement/index.html) | `two_tone`, RWA Lyapunov steady state & PPT log-negativity | `levisim-web --lab two_tone` |
| **Quadrupole Paul Trap** | [Open Paul Lab](https://julianiacoponi.github.io/levisim/labs/paul_trap/index.html) | `PaulTrap`, Mathieu $(a, q, \beta)$ stability & micromotion sidebands | `levisim-web --lab paul` |
| **Diamagnetic Magnetic Trap** | [Open Magnetic Lab](https://julianiacoponi.github.io/levisim/labs/magnetic_trap/index.html) | `MagneticTrap`, Slezak 2018 & Hsu 2016 multipoles, eddy damping | `levisim-web --lab magnetic` |
| **Structured Dark-Focus Tweezer** | [Open Dark-Focus Lab](https://julianiacoponi.github.io/levisim/labs/dark_focus_tweezer/index.html) | `DarkFocusTweezer` optical bottle beam, quartic well (Almeida 2023) | `levisim-web --lab dark_focus` |

## Origin papers & notebooks

`levisim` grew out of the calculations for three papers — interactive Plotly versions of all showcase figures (plus the 10-scene [`levisim.ga`](https://julianiacoponi.github.io/levisim/ga/index.html) geometric-algebra showcase) live on the [Showcase page](https://julianiacoponi.github.io/levisim/showcase.html):

- **Mode orientations & cancellation point** — Pontin, Fu, Iacoponi, Barker & Monteiro, *Phys. Rev. Research* **5**, 013013 (2023), [doi:10.1103/PhysRevResearch.5.013013](https://doi.org/10.1103/PhysRevResearch.5.013013).
- **Directional noise-bath sensing** — Gosling, Pontin, Iacoponi, Barker & Monteiro, *Phys. Rev. Research* **6**, 013129 (2024), [doi:10.1103/PhysRevResearch.6.013129](https://doi.org/10.1103/PhysRevResearch.6.013129).
- **Nanoparticle arrays & collective bright modes** — Iacoponi, Rademacher & Monteiro, *Phys. Rev. Research* **8**, 033286 (2026), [doi:10.1103/wrd3-t5cf](https://doi.org/10.1103/wrd3-t5cf).

[`notebooks/`](notebooks/README.md) ships **6 API tutorials**, **6 showcase notebooks** (including 100-particle combs and animated spectral sweeps), and **20 published paper reproductions** across cavity, rotation, optical binding, Paul, magnetic, and quantum-gravity experiments — all browsable in the [Notebook Gallery](https://julianiacoponi.github.io/levisim/notebooks.html).

## Installation & backends

Requires **Python ≥ 3.10** with five lightweight runtime dependencies (`numpy>=2.0`, `scipy>=1.13`, `matplotlib>=3.8`, `loguru>=0.7`, `tqdm>=4.60`) and clean Pythonic logging via `loguru` (see [Utilities & logging](https://julianiacoponi.github.io/levisim/utilities.html)).

```sh
pip install levisim                  # core package + interactive web labs (`levisim-web`)
pip install "levisim[fast]"          # + Numba JIT (~100x faster time-domain stochastic loops)
pip install -e ".[dev]"              # editable install from a clone with pytest & ruff
```

| Extra | Installs | Purpose |
|---|---|---|
| `fast` | `numba>=0.59` | Compiled JIT kernels for free-space, cavity, Paul, magnetic, and multi-particle SDEs |
| `mie` | `miepython>=3.0` | Exact Mie scattering for spheres beyond the dipole limit (also pulls `numba`) |
| `ga` | `numga` | Geometric-algebra formulation (`levisim.ga`) using extensors |
| `notebooks` | `jupyterlab`, `ipykernel`, `nbclient`, `networkx`, `sympy` | Running the tutorial, showcase, and paper-reproduction notebooks |
| `docs` | `sphinx`, `myst-nb`, `furo`, `plotly`, `numba`, `numga`, … | Building the Sphinx documentation site and interactive showcase plots |
| `dev` | `pytest`, `pytest-xdist`, `ruff`, `nbstripout`, `pre-commit`, `build`, `twine` | Running the test suite, linter, and package builds |

An optional **Fortran 2008** C-ABI engine lives in [`fortran/`](fortran/README.md) (`make -C fortran` builds the shared library and CLI; `make -C fortran test` runs its self-tests). Note: avoid importing `levisim` from the parent folder of a git clone, where the repo directory shadows the package.

## Development, citation & licence

```sh
python -m pytest -n auto                                                     # run test suite
sphinx-build -b html -d docs/_build/doctrees docs docs/_build/html           # build docs
```

- **Citation:** if you use `levisim` in your research, please cite [`CITATION.cff`](CITATION.cff).
- **LLM provenance:** parts of this repository were written with LLMs at the author's request; [`DISCLAIMER.md`](DISCLAIMER.md) summarises which.
- **Licence:** GNU GPL v3.0 or later ([`LICENSE`](LICENSE)).
