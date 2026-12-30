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
  <a href="https://julianiacoponi.github.io/levisim/labs/"><img src="https://img.shields.io/badge/3D_web_labs-open_in_browser-d94f3d" alt="Interactive 3D web labs"></a>
  <a href="https://julianiacoponi.github.io/levisim/ga/index.html"><img src="https://img.shields.io/badge/geometric_algebra-interactive_scenes-e8862c" alt="Geometric algebra: interactive scenes"></a>
  <a href="LICENSE"><img src="https://img.shields.io/badge/licence-GPL--3.0--or--later-blue" alt="licence: GPL v3+"></a>
</p>

<p align="center">
  <strong><a href="https://julianiacoponi.github.io/levisim/labs/">Launch the Interactive 3D Web Labs &rarr;</a></strong>
  &nbsp;&middot;&nbsp;
  <a href="https://julianiacoponi.github.io/levisim/">Documentation &amp; API</a>
  &nbsp;&middot;&nbsp;
  <a href="https://julianiacoponi.github.io/levisim/ga/index.html">Geometric Algebra Scenes &rarr;</a>
  &nbsp;&middot;&nbsp;
  <a href="https://julianiacoponi.github.io/levisim/notebooks.html">Notebook Gallery</a>
</p>

<p align="center">
  <img src="docs/_static/brand/idents/levisim_idents.gif" width="560" alt="Five short animations of the levisim logo, one after another, each ending on the word inside a ket |levisim⟩: a push-in from an optical table into a vacuum chamber, where the trapping beam becomes the v; cavity mirrors that squeeze the word and fold into the brackets; letters in a thermal bath caught by tilted tweezers that make the italic; a laser that types the word on a dark stage; and letters in a superposition of four typefaces collapsed by a probe beam">
</p>

`levisim` is a simulation platform for **levitated-particle physics**: particles held in vacuum by optical, electric and magnetic traps, alone or in arrays, in free space or in a cavity. It computes their motion, rotation, interactions, noise and quantum states by analytic theory and by stochastic simulation, in Python (with compiled Numba and Fortran 2008 backends), and every result can be explored in six interactive 3D web labs.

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

The labs also run [online](https://julianiacoponi.github.io/levisim/labs/) with nothing installed. Extras combine, as in `pip install "levisim[fast,notebooks]"` ([all extras](#extras--backends)). To update an older version, add `--upgrade`.

## Design philosophy

levisim is for **play, learning and research**, in that order of arrival: a newcomer should be able to move a slider and see a spectrum change, and an expert should be able to trust the same code for a paper. Its design rests on one ground and six principles, none ranked above another. They are what the code is held to: some are fully in place today, and the rest set the direction of the 1.x releases.

<p align="center">
  <img src="docs/_static/brand/philosophy_light.png" width="92%" alt="The levisim design philosophy drawn as an optical cavity. Physics, meaning invariants and exact cases, is the optical table. Verification is one mirror: independent routes, explicit assumptions, guided by peer-reviewed literature. Engineering is the other: fast core, smart warnings, objects build systems and functions analyse them. The light between the mirrors holds the words Play, learn, research, and Take control at any layer. A screen on the table shows a line with error bars, titled Uncertainty on every result.">
</p>

**The ground is physics.** The order of trust is: invariants (such as detailed balance, the uncertainty relation and symmetry under relabelling the particles), then the cases that can be solved exactly, then agreement between independent routes, then papers.

| | Principle | In practice |
|---|---|---|
| **Verification** | More than one independent route, where possible | A quantity worth computing is computed twice by methods that share as little as possible: seven quantum-linear-theory methods agree to rounding error (`< 1e-12` on the shelf presets), and analytic spectra are checked against stochastic simulation. |
| | Model assumptions are explicit | Which baths and which approximations a result includes should be readable from the objects that produced it, with a warning when something left out would matter. levisim advises; it never switches a model for you. |
| | Guided by peer-reviewed literature | Papers set the defaults and the notation, and their figures are reproduced in notebooks. They are guides, not the source of truth: a disagreement with a paper is investigated, not tuned away. |
| **Engineering** | A fast core with fast defaults | The default call is the quick one. Compiled Numba and Fortran backends are optional and give the same numbers. |
| | Smart warnings | A warning says what is wrong, why it matters and what to do, and belongs to a class (`LevisimWarning`) that can be silenced or turned into an error. |
| | Objects build systems, functions analyse them | Particles, traps, fields and cavities describe an experiment; spectra, covariances and stability are computed from that description. |

**An uncertainty on every result.** Every value has a ±, which is carried through each calculation. How well the inputs are known is kept apart from what limited data leaves open. A ± is tested like any other result: in repeated simulations it has to hold the true value as often as it claims. This one mostly lies ahead: today, little more than the fits of spectra comes with a ±.

**Take control at any layer.** A calculation can be entered at any depth, from a described apparatus, down through trap frequencies and couplings given directly as numbers, to the drift and noise matrices themselves. **The code reads like the mathematics it implements**, with `ω`, `Γ`, `κ` and `Δ` in the source as on the page.

## Capabilities at a glance

`levisim` began as the code behind three papers in **levitated cavity optomechanics**, and those systems remain its core: the two transverse modes of a nanoparticle that a coherent-scattering cavity rotates and couples ([PRR **5**, 013013](https://doi.org/10.1103/PhysRevResearch.5.013013)); a tweezer-trapped particle whose $x$-$y$ cross-spectra reveal the direction of a noise bath ([PRR **6**, 013129](https://doi.org/10.1103/PhysRevResearch.6.013129)); and arrays of nanoparticles in one cavity mode, with their collective bright mode and comb of dark modes ([PRR **8**, 033286](https://doi.org/10.1103/wrd3-t5cf)). See [Origin papers & notebooks](#origin-papers--notebooks).

| Domain | Highlights |
|---|---|
| **Multi-trap cavity QLT & stability** | `MultiTrap` solves $N$ particles (1D–3D + librations) coupled to a shared cavity mode across **7 independent QLT methods** (agreeing to rounding error), including static cavity shifts, dispersive pull, and drift-matrix stability checks (`is_stable`, `drift_eigenvalues`). |
| **Composable traps & force fields** | Combine `Tweezer` (Gaussian beam), `VectorialTweezer` (Richards–Wolf focus of linearly, radially or azimuthally polarised light), `DarkFocusTweezer` (optical bottle beam), `PaulTrap` (Mathieu stability & micromotion), `MagneticTrap` (diamagnetic multipoles & eddy damping), `MeissnerImagePlane`, `Gravity`, and `Feedback`. |
| **Particles, shapes & 6-DOF rotation** | `Sphere`/`Bead`, `Spheroid`, `Ellipsoid`, `Cylinder`, `Dumbbell`, `TabulatedParticle`, exact `miepython` Mie scattering, Martinetz rotranslational gas damping, cavity librations, and quaternion `RigidBodySimulation`. |
| **Pairwise interactions** | `OpticalBinding` (free-space dyadic Green's tensor, reciprocal & non-reciprocal), `Coulomb`, `NewtonianGravity`, `Casimir`, correlated `brownian_bath`, and `decoherence_budget`. |
| **Quantum states & two-tone entanglement** | Van Loan / Lyapunov covariance, exact multi-tone Floquet drives (`multitone`, `two_tone`, `two_tone_traps`), quadrature squeezing, filtered propagating `output_modes`, and PPT log-negativity (`gaussian_states`). |
| **Stochastic, nonlinear & compiled backends** | `FreeSpaceSimulation`, exact linear & split-step nonlinear `CavitySimulation`, and `MultiParticleFreeSpaceSimulation`, accelerated by **Numba JIT** (`levisim[fast]`, up to ~100× faster), with `SpectralDensityEstimate` for their spectra, and an optional **Fortran 2008** C-ABI engine. |
| **Web labs, notebooks & reproductions** | **Three.js 3D web labs** in the browser (or on your computer, with `levisim-labs`), tutorial and showcase notebooks with animated spectra, and **published paper reproductions**. |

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

See [Getting started](https://julianiacoponi.github.io/levisim/getting_started.html) for more.

## <picture><source media="(prefers-color-scheme: dark)" srcset="levisim/web/static/brand/levilabs_logo_dark.svg"><img src="levisim/web/static/brand/levilabs_logo_light.svg" height="34" alt="levilabs" align="top"></picture> Interactive 3D web labs

Explore the Three.js laboratories in your browser with **nothing to install** at **[julianiacoponi.github.io/levisim/labs/](https://julianiacoponi.github.io/levisim/labs/)**. They also come with `pip install levisim`: start them on your own computer, with the Python library computing behind them, with `levisim-labs`:

[![The six levilabs: coherent-scattering cavity, free-space tweezer, two-tone entanglement, Paul trap, magnetic trap and dark-focus tweezer, each with its robot guide](docs/_static/brand/levilabs_banner.png)](https://julianiacoponi.github.io/levisim/labs/)

| Lab | Live Browser Link | Models & Presets | Local CLI |
|---|---|---|---|
| <img src="docs/_static/brand/stickers/coherent_scattering_cavity.png" width="48" alt="Ali, the lab's robot" align="middle"> **Coherent-Scattering Cavity** | [Open Cavity Lab](https://julianiacoponi.github.io/levisim/labs/coherent_scattering_cavity/index.html) | $N = 1\text{–}8$ `MultiTrap` QLT, mode rotation, bright/dark comb, stability | `levisim-labs --lab cavity` |
| <img src="docs/_static/brand/stickers/free_space_tweezer.png" width="48" alt="Freida, the lab's robot" align="middle"> **Free-Space Optical Tweezer** | [Open Tweezer Lab](https://julianiacoponi.github.io/levisim/labs/free_space_tweezer/index.html) | `Trap`, `FreeSpaceSimulation`, directional cross-spectra (Gosling 2024) | `levisim-labs --lab tweezer` |
| <img src="docs/_static/brand/stickers/two_tone_entanglement.png" width="48" alt="Anti & Stokes, the lab's robot" align="middle"> **Two-Tone Entanglement Cavity** | [Open Two-Tone Lab](https://julianiacoponi.github.io/levisim/labs/two_tone_entanglement/index.html) | `two_tone`, exact periodic steady state & PPT log-negativity | `levisim-labs --lab two_tone` |
| <img src="docs/_static/brand/stickers/paul_trap.png" width="48" alt="Quentin, the lab's robot" align="middle"> **Quadrupole Paul Trap** | [Open Paul Lab](https://julianiacoponi.github.io/levisim/labs/paul_trap/index.html) | `PaulTrap`, Mathieu $(a, q, \beta)$ stability & micromotion sidebands | `levisim-labs --lab paul` |
| <img src="docs/_static/brand/stickers/magnetic_trap.png" width="48" alt="Magnus, the lab's robot" align="middle"> **Diamagnetic Magnetic Trap** | [Open Magnetic Lab](https://julianiacoponi.github.io/levisim/labs/magnetic_trap/index.html) | `MagneticTrap`, Slezak 2018 & Hsu 2016 multipoles, eddy damping | `levisim-labs --lab magnetic` |
| <img src="docs/_static/brand/stickers/dark_focus_tweezer.png" width="48" alt="Nyx, the lab's robot" align="middle"> **Structured Dark-Focus Tweezer** | [Open Dark-Focus Lab](https://julianiacoponi.github.io/levisim/labs/dark_focus_tweezer/index.html) | `DarkFocusTweezer` optical bottle beam, light averaged over the sphere (Almeida 2023) | `levisim-labs --lab dark_focus` |

## <picture><source media="(prefers-color-scheme: dark)" srcset="docs/ga/brand/ga_logo_dark.svg"><img src="docs/ga/brand/ga_logo_light.svg" height="34" alt="g wedge a" align="top"></picture> levisim in geometric algebra

[![Eleven scenes of levisim in geometric algebra](docs/ga/media/contact_sheet.jpg)](https://julianiacoponi.github.io/levisim/ga/index.html)

`levisim.ga` is an optional subpackage (`pip install "levisim[ga]"`) that restates eleven pieces of levisim's physics with [numga](https://github.com/EelcoHoogendoorn/numga), a geometric algebra library, and tests each against the rest of the code: a tweezer focus, the Paul, diamagnetic and dark-focus traps, coherent scattering into a cavity, the bright mode of an array, a directional noise bath, optical binding, libration, and entanglement by gravity. The electromagnetic field is one bivector of spacetime, and every reading is a pairing of an element that measures with one that is carried.

**[Open the eleven interactive scenes &rarr;](https://julianiacoponi.github.io/levisim/ga/index.html)** The mathematics is set out in [`levisim/ga/README.md`](levisim/ga/README.md).

## Origin papers & notebooks

`levisim` grew out of the calculations for three papers, which build on the three-dimensional coherent-scattering theory of Toroš & Monteiro ([PRR **2**, 023228 (2020)](https://doi.org/10.1103/PhysRevResearch.2.023228)) and Toroš, Delić, Hales & Monteiro ([PRR **3**, 023071 (2021)](https://doi.org/10.1103/PhysRevResearch.3.023071)). Each is a short example on the [Showcase page](https://julianiacoponi.github.io/levisim/showcase.html), with interactive figures:

- **Mode orientations & cancellation point.** One nanosphere on the standing wave of a cavity: `MultiTrap` with one trap and two axes, swept in trap position and detuning, gives the cross-spectra and the position where the cavity's rotation of the modes cancels. Pontin, Fu, Iacoponi, Barker & Monteiro, *Phys. Rev. Research* **5**, 013013 (2023), [doi:10.1103/PhysRevResearch.5.013013](https://doi.org/10.1103/PhysRevResearch.5.013013).
- **Directional noise-bath sensing.** A feedback-cooled particle in a free-space tweezer driven by a force along a fixed direction: `Trap` and `FreeSpaceSimulation` give the PSDs, which cannot tell the direction's sign, and the co-spectra, which can. Gosling, Pontin, Iacoponi, Barker & Monteiro, *Phys. Rev. Research* **6**, 013129 (2024), [doi:10.1103/PhysRevResearch.6.013129](https://doi.org/10.1103/PhysRevResearch.6.013129).
- **Nanoparticle arrays & collective bright modes.** Up to a hundred particles in one cavity mode: `MultiTrap` with a comb of mechanical frequencies gives the heterodyne spectrum, the bright mode pulled out of the comb, and its stability. Iacoponi, Rademacher & Monteiro, *Phys. Rev. Research* **8**, 033286 (2026), [doi:10.1103/wrd3-t5cf](https://doi.org/10.1103/wrd3-t5cf).

[`notebooks/`](notebooks/README.md) ships **API tutorials**, **showcase notebooks** (including 100-particle combs and animated spectral sweeps), and **published paper reproductions** in seven topic folders (cavity, optics, rotation, optical binding, Paul, magnetic and gravity) — all browsable in the [Notebook Gallery](https://julianiacoponi.github.io/levisim/notebooks.html).

## Extras & backends

`pip install levisim` ([Install](#install)) needs **Python ≥ 3.10** and brings five lightweight runtime dependencies (`numpy>=2.0`, `scipy>=1.13`, `matplotlib>=3.8`, `loguru>=0.7`, `tqdm>=4.60`), with clean Pythonic logging via `loguru` (see [Utilities & logging](https://julianiacoponi.github.io/levisim/utilities.html)). Everything else that pip installs is an optional extra, `pip install "levisim[<extra>]"`:

| Extra | Installs | Purpose |
|---|---|---|
| `fast` | `numba>=0.60` | Compiled JIT kernels for free-space, cavity, Paul, magnetic, and multi-particle SDEs |
| `mie` | `miepython>=3.0` | Exact Mie scattering for spheres beyond the dipole limit (also pulls `numba`) |
| `ga` | `numga` | The geometric-algebra subpackage `levisim.ga` (needs Python ≥ 3.11) |
| `notebooks` | `jupyterlab`, `ipykernel`, `nbclient`, `networkx`, `sympy` | Running the tutorial, showcase, and paper-reproduction notebooks |
| `docs` | `sphinx`, `myst-nb`, `furo`, `plotly`, `numba`, `numga`, … | Building the Sphinx documentation site and interactive showcase plots (needs Python ≥ 3.11) |
| `dev` | `pytest`, `pytest-xdist`, `ruff`, `nbstripout`, `pre-commit`, `build`, `twine` | Running the test suite, linter, and package builds |

To work on the code, `pip install -e ".[dev]"` in a clone gives an editable install with pytest & ruff.

Of the notebooks, `levisim-examples` copies 21 to a new folder: the 6 tutorials, the 8 showcases, 5 on focal fields, dark-focus, Paul and magnetic traps and optical binding, and 2 on the Fortran engine. They come without their figures and draw them when you run them; `pip install "levisim[fast,notebooks]"` brings Jupyter and Numba for them. All notebooks, with their figures, are in the [Notebook Gallery](https://julianiacoponi.github.io/levisim/notebooks.html).

An optional **Fortran 2008** C-ABI engine lives in [`fortran/`](fortran/README.md) (`make -C fortran` builds the shared library and CLI; `make -C fortran test` runs its self-tests). Note: avoid importing `levisim` from the parent folder of a git clone, where the repo directory shadows the package.

## Development, citation & licence

```sh
python -m pytest -n auto                                                     # run test suite
sphinx-build -b html -d docs/_build/doctrees docs docs/_build/html           # build docs
```

- **Citation:** if you use `levisim` in your research, please cite [`CITATION.cff`](CITATION.cff).
- **LLM provenance:** everything up to commit [`247fb55`](https://github.com/julianiacoponi/levisim/commit/247fb55ee1f19ddab5675de858cb6490cbf2a249) was written by hand. Since late October 2026, the codebase has flourished with the use of the latest publicly available Claude and Gemini models; [`DISCLAIMER.md`](DISCLAIMER.md) summarises what each did.
- **Licence:** GNU GPL v3.0 or later ([`LICENSE`](LICENSE)).
