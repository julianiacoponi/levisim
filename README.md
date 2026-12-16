<h1 align="center">
  <picture>
    <source media="(prefers-color-scheme: dark)" srcset="docs/_static/brand/levisim_logo_dark.svg">
    <source media="(prefers-color-scheme: light)" srcset="docs/_static/brand/levisim_logo_light.svg">
    <img src="docs/_static/brand/levisim_logo_light.svg" alt="levisim" width="600">
  </picture>
</h1>

<p align="center">
  <a href="https://pypi.org/project/levisim/"><img src="https://img.shields.io/pypi/v/levisim" alt="PyPI"></a>
  <a href="https://pypi.org/project/levisim/"><img src="https://img.shields.io/pypi/pyversions/levisim" alt="Python"></a>
  <a href="https://github.com/julianiacoponi/levisim/actions/workflows/tests.yml"><img src="https://github.com/julianiacoponi/levisim/actions/workflows/tests.yml/badge.svg" alt="tests"></a>
  <a href="https://julianiacoponi.github.io/levisim/"><img src="https://github.com/julianiacoponi/levisim/actions/workflows/docs.yml/badge.svg" alt="docs"></a>
  <a href="LICENSE"><img src="https://img.shields.io/badge/licence-GPL--3.0--or--later-blue" alt="licence: GPL v3+"></a>
</p>

<p align="center">
  <img src="docs/_static/brand/idents/levisim_idents.gif" width="560" alt="Five short animations of the levisim logo, one after another, each ending on the word inside a ket |levisim⟩: a push-in from an optical table into a vacuum chamber, where the trapping beam becomes the v; cavity mirrors that squeeze the word and fold into the brackets; letters in a thermal bath caught by tilted tweezers that make the italic; a laser that types the word on a dark stage; and letters in a superposition of four typefaces collapsed by a probe beam">
</p>

`levisim` simulates levitated optomechanics. Its core is the quantum linear theory (QLT) of several optically levitated nanoparticles coupled by coherent scattering to one shared cavity mode: given the tweezers, the beads, the gas and the cavity, `MultiTrap` calculates the homodyne and heterodyne spectra of the cavity output and the power and cross spectral densities of every particle's motion, by any of seven calculation methods that can be checked against each other. Around that core are a stochastic (Runge-Kutta) simulator of a bead in a free-space tweezer, covariance-matrix tools for steady-state entanglement under a two-tone drive, and a Fortran reference implementation that the Python spectra are tested against.

**Documentation:** <https://julianiacoponi.github.io/levisim/> - a user guide, the calculation methods in full, and an API reference generated from the docstrings.

## Installation

### From PyPI

```sh
pip install levisim              # the latest release
pip install --upgrade levisim    # move to a newer release
pip install --pre levisim        # the 1.0 release candidate (1.0.0rc1)
python -c "import levisim; print(levisim.__version__)"
```

The package is everything under `levisim/`, including the three small power-series pickles that `load_in_power_series=True` uses; the releases and what changed in each are on [PyPI](https://pypi.org/project/levisim/) and in [`CHANGELOG.md`](CHANGELOG.md).

### From a clone (development, notebooks, tests)

The notebooks, tests and scripts live in the repository, not in the package. To run them, or to work on the code, install from a clone in editable mode, so that changes to the source take effect without reinstalling:

```sh
git clone https://github.com/julianiacoponi/levisim.git
cd levisim
pip install -e ".[dev]"          # editable, with pytest, ruff and the build tools
```

`pip install .` (without `-e`) gives a normal, non-editable install of the clone instead. The notebooks follow `main`; to run them against a release, check out its tag first, e.g. `git checkout v0.1.0`.

### Requirements and extras

Either way this needs Python 3.10 or newer and installs the runtime dependencies (numpy ≥ 2.0, scipy, matplotlib, sympy, loguru, tqdm). Eight optional extras add conveniences that nothing in the physics needs: `fast` (numba: compiled time loops for the stochastic simulations, about 100 times faster per step, `pip install "levisim[fast]"`), `elk` (the Elasticsearch client, see [Logging](#logging)), `notify` (desktop notifications when a long test run starts and finishes), `video` (OpenCV, for the image-comparison helpers), `notebooks` (JupyterLab and what the notebooks import), `mie` (miepython ≥ 3, exact Mie theory for spheres; note that miepython ≥ 3 depends on numba and matplotlib, so this extra also installs numba, and the simulations' `backend='auto'` then uses the compiled loops, equal to round-off; pass `backend='numpy'` or set `LEVISIM_DISABLE_NUMBA=1` to keep the reference loop), `docs` (Sphinx and the theme, to build the documentation) and `dev` (pytest and ruff), e.g. `pip install "levisim[elk]"` or, from a clone, `pip install ".[elk,dev]"`.

**Name shadowing.** Do not start Python or Jupyter in the directory that *contains* your clone. There the repository folder `levisim/`, which has no `__init__.py`, shadows the package, and `import levisim` silently gives an empty namespace package. The repo root itself, or `notebooks/`, is fine.


## Quickstart

Two particles, each moving in $`x`$ and $`y`$, in one red-detuned cavity:

```python
import numpy as np
import matplotlib.pyplot as plt

from levisim.core.plotting import set_plt_rcParams_to_xmgrace_style
from levisim.core.units import degrees, kHz
from levisim.multiphysics.enums import QuantumLinearTheoryMethod
from levisim.multiphysics.multitrap import MultiTrap
from levisim.multiphysics.utils.shelf import DEFAULT_cavity_kwargs, DEFAULT_gas_kwargs

set_plt_rcParams_to_xmgrace_style()

mtrap = MultiTrap(
    num_traps=2,
    Cartesian_axes_per_trap=2,
    gas_kwargs=DEFAULT_gas_kwargs,          # 1e-6 mbar, 300 K
    cavity_kwargs=DEFAULT_cavity_kwargs,    # Δ = -2π × 450 kHz, L = 0.96 cm, finesse 40 000
    φn_dict={2: 30*degrees},                # second tweezer's phase (built-in 90°: unstable, see below)
    ω_range=np.arange(125, 165, 0.02) * kHz,
)
mtrap.info

S_hh = mtrap.homodyne_spectrum(QuantumLinearTheoryMethod.LINEAR_AMPLIFIER_MODEL)

fig, ax = plt.subplots()
ax.semilogy(mtrap.ω_range / kHz, S_hh)
ax.margins(x=0)
ax.set_xlabel(r'$\omega / 2\pi$ (kHz)')
ax.set_ylabel(r'$S_{hh}(\omega)$ (shot-noise units)')
fig.savefig('quickstart_homodyne.png')
```

![The homodyne spectrum of two particles in one cavity, with its four normal modes marked, above the displacement spectrum of each motion](docs/guide/figures/quickstart_homodyne.png)

The figure is this plot with annotations, drawn by the full script `docs/guide/scripts/quickstart_homodyne.py`. Frequencies are angular throughout: `kHz` is $`2\pi \times 10^3`$ rad/s, so dividing by it gives ordinary kHz for plotting.

- **(a)** The homodyne spectrum is in shot-noise units, tending to 1 far from the mechanical peaks. The coloured ticks mark each motion's bare trap frequency $`\Omega_{j_n}`$ and the arrows the shift of each normal mode from it. The two $`x`$ peaks, at 150.2 and 155.1 kHz, sit 1.9 and 1.3 kHz below their bare frequencies because of the optical spring. The cavity hybridises the two $`y`$ motions into a broad, bright mode at 131.7 kHz (linewidth 2.8 kHz) and a narrow, nearly dark mode at 136.5 kHz (linewidth 94 Hz). The colour under the curve mixes the colours of the four motions in proportion to what each contributes to the light.
- **(b)** The displacement spectrum of each motion (`mtrap.all_position_power_spectra`, in units of its zero-point variance) shows who moves in each peak. Both $`y`$ motions take part in both $`y`$ modes, with $`y_2`$ making up 76% of the dark one, whereas each $`x`$ mode is mostly one particle.

The same object gives the steady state as well as the spectra, here the phonon occupancy of each motion:

```python
from levisim.analysis.gaussian_states import mean_phonon_numbers
from levisim.multiphysics.covariance import dimension_covariance, steady_state_covariance

labels = list(mtrap.dimensions)                                  # ['x1', 'y1', 'x2', 'y2']
V = steady_state_covariance(mtrap)                               # Lyapunov equation of the drift matrix
n = mean_phonon_numbers(dimension_covariance(mtrap, V, labels))  # 139, 161, 76, 486
```

![The homodyne spectrum and the phonon occupancy of each motion as the cavity detuning is swept](docs/guide/figures/quickstart_detuning.png)

The second figure, from the same script, repeats both calculations for detunings $`-\Delta/2\pi`$ from 200 to 1000 kHz. **(a)** Closer to resonance the cavity damps the modes more: the bright $`y`$ mode broadens from 0.25 to 11 kHz, while the dark one stays narrower than 0.13 kHz throughout. **(b)** The gas alone would hold every motion at $`n \approx 4 \times 10^7`$. The cavity cools the $`x`$ motions to 41 and 44 phonons and $`y_1`$ to 134, but $`y_2`$ never goes below 405, because it holds most of the dark mode, which the cavity hardly damps.

**Stability.** The tweezer phases matter. With unequal phases the cavity-mediated coupling between the particles gains a non-reciprocal part $`\propto \sin(\phi_2 - \phi_1)`$, which can anti-damp a hybridised mode of near-degenerate motions. For this system a phase difference $`|\phi_2 - \phi_1|`$ between about 54° and 126° (modulo 180°) makes it linearly unstable: with the second tweezer's built-in phase of 90° one $`y`$ mode grows at $`\mathrm{Re}\,\lambda = +2.7 \times 10^3`$ s⁻¹, which is why the quickstart sets 30°. `MultiTrap` logs a WARNING when its drift matrix has an eigenvalue with positive real part, and reports its stability explicitly: `mtrap.is_stable`, `mtrap.max_growth_rate` (the largest $`\mathrm{Re}\,\lambda`$, in s⁻¹), `mtrap.unstable_modes` (frequency and growth rate of each growing mode) and `mtrap.drift_eigenvalues`, all also shown by `mtrap.info`. The stationary spectra of an unstable system are still finite numbers, but they are formal: they describe no physical steady state. The guide page *Linear stability of a system* (`docs/guide/stability.md`) lists which ready-made systems are unstable, and the concepts page *Eigenvalue stability of coupled resonators* (`docs/concepts/stability.md`) explains the theory.

**`MultiTrap` options.** A physical `MultiTrap` can also take its own `tweezers=[...]` and `beads=[...]` (one per particle), extra `Trap` arguments per particle (`trap_kwargs=[...]`, e.g. measured frequencies) and tweezer phases (`φn_dict`). Photon-recoil heating of the scattered tweezer light is added to the bath of each motion by default (`photon_recoil=False` leaves the gas bath alone); it raises the noise but not the drift matrix, so frequencies, linewidths and stability do not depend on it. See the guide page *Spectra of several particles in one cavity*.

<!-- SHOWCASE-START -->
## Three papers in levisim

levisim grew out of the calculations for three of my papers, and each of them is a short example. The schematics are renders of my Blender scenes for the thesis; every figure links to an interactive version on the documentation site, where it is recomputed at each build and where hovering gives the values. The scripts that draw the figures are in [`docs/guide/scripts/showcase/`](docs/guide/scripts/showcase/), and each snippet below is the part of its script that does the physics.

### Mode orientations and the cancellation point (PRR 5, 2023)

A. Pontin, H. Fu, J. H. Iacoponi, P. F. Barker and T. S. Monteiro, *Controlling mode orientations and frequencies in levitated cavity optomechanics*, Phys. Rev. Research **5**, 013013 (2023), [doi:10.1103/PhysRevResearch.5.013013](https://doi.org/10.1103/PhysRevResearch.5.013013).

<p align="center"><img src="docs/guide/figures/schematics/prr5_geometry.png" width="62%" alt="A nanosphere on the cavity standing wave, its x-y modes rotated by the cavity backaction and the static scattered field"></p>

The two transverse motions of a nanosphere in a cavity are coupled twice over: through the cavity dynamics, with couplings $`g_x, g_y \propto \sin\Phi`$ that rotate the normal modes away from the tweezer axes, and through the static coherent-scattering field, with a direct coupling $`g_{xy} \propto \cos\Phi`$ that rotates them back. In this paper we found the trap position at which the two cancel, where the modes keep their unperturbed orientation and the $`x`$-$`y`$ cross spectrum $`S_{xy}`$ vanishes while the particle is still cavity-cooled; the analysis of that cancellation point was my part of it. levisim computes $`S_{xy}`$ as the particle moves along the standing wave, and reads the orientation of each normal mode from the eigenvectors of the drift matrix:

```python
import numpy as np
from levisim.core.units import kHz
from levisim.multiphysics.enums import QuantumLinearTheoryMethod
from levisim.multiphysics.multitrap import MultiTrap
from levisim.multiphysics.utils.shelf import DEFAULT_cavity_kwargs, DEFAULT_gas_kwargs
from levisim.physics.bead import Bead

for Φ in np.linspace(0.5, 0.05, 10) * np.pi:       # from the node (π/2) towards the antinode (0)
    mtrap = MultiTrap(
        num_traps=1,
        Cartesian_axes_per_trap=2,
        gas_kwargs=DEFAULT_gas_kwargs,
        cavity_kwargs=DEFAULT_cavity_kwargs,
        beads=[Bead(Φ=Φ)],                          # the trap position on the standing wave
        ω_range=np.arange(125, 165, 0.02) * kHz,
        static_cavity_shifts=False,                 # as in the published figure
    )
    assert mtrap.is_stable
    S_xy = mtrap.position_cross_spectrum('x1', 'y1', QuantumLinearTheoryMethod.LINEAR_AMPLIFIER_MODEL).real
    eigenvalues, eigenvectors = np.linalg.eig(mtrap.drift_matrix)   # basis (a, a†, b_x, b_x†, b_y, b_y†)
```

[![Cross spectra from node to antinode, and the map of the mode rotation with the cancellation point](docs/guide/figures/showcase/prr5_mode_orientations.png)](https://julianiacoponi.github.io/levisim/showcase/prr5_mode_orientations.html)

In (a) the two motions stay anticorrelated, with peaks of opposite sign at 133-138 kHz and 155-158.5 kHz (the static field stiffens both motions towards the antinode), and the pattern flips sign between $`\Phi = 0.25\pi`$ and $`0.20\pi`$. In (b) the black contour, where the $`x`$ mode is not rotated at all, is the cancellation point: $`\Phi_\text{c} = 0.247\pi`$ at the default detuning of $`-2\pi \times 450`$ kHz, moving towards the node as the detuning approaches the mechanical frequencies ($`0.313\pi`$ at $`-2\pi \times 150`$ kHz). The figure includes the static field's shift of the mechanical frequencies, as levisim does by default (since 1.0; it was first drawn with `static_cavity_shifts=False`, which put the cancellation point at $`0.248\pi`$), and the net frequency shift of each mode, static stiffening minus optical spring, crosses zero at $`\Phi = 0.256\pi`$ ($`x`$) and $`0.255\pi`$ ($`y`$), beside the rotation's cancellation point, which is what the paper found.

### Sensing a directional noise bath (PRR 6, 2024)

J. M. H. Gosling, A. Pontin, J. H. Iacoponi, P. F. Barker and T. S. Monteiro, *Sensing directional noise baths in levitated optomechanics*, Phys. Rev. Research **6**, 013129 (2024), [doi:10.1103/PhysRevResearch.6.013129](https://doi.org/10.1103/PhysRevResearch.6.013129).

<p align="center"><img src="docs/guide/figures/schematics/prr6_setup_b.png" width="46%" alt="A nanoparticle in a tweezer between four electrodes"></p>

A white-noise force along a fixed direction $`\psi`$, applied in the experiment by four electrodes around a feedback-cooled particle, only heats the motion as far as the power spectral densities can tell, by the same amount for $`\psi`$ and $`-\psi`$; the $`x`$-$`y`$ co-spectrum, which thermal noise leaves at zero, shows the force and its quadrant without any calibration. I simulated all of this paper in levisim, including the directed force, which the stochastic Runge-Kutta integrator applies as one random force shared between $`x`$ and $`y`$ in proportion to $`\cos\psi`$ and $`\sin\psi`$, and the error analysis of the spectral estimates in its appendix:

```python
import numpy as np
from levisim.analysis.spectral_density_estimate import SpectralDensityEstimate
from levisim.core.units import degrees, μs
from levisim.simulation import FreeSpaceSimulation
from levisim.physics.trap import Trap

for ψ in (45, -45):
    trap = Trap(ψ=ψ*degrees)       # a directed force of PSD β²·S_th along ψ, with β = √2
    sim = FreeSpaceSimulation(trap=trap, num_samples=400_000, Δt=0.1*μs, seed=2024)
    C_xy = SpectralDensityEstimate(sim, 'xy', num_segments=40)
    C_xy_theory = trap.theory.Cxy(2*np.pi*C_xy.freq_range)
```

[![PSDs that cannot tell the sign of the force direction, and co-spectra that can](docs/guide/figures/showcase/prr6_directional_force.png)](https://julianiacoponi.github.io/levisim/showcase/prr6_directional_force.html)

The points are the simulations (40 ms each) and the lines the theory. The PSDs in (a) rise above their thermal parts (shaded) identically for $`\psi = \pm 45°`$, while the co-spectra in (b), with lobes of $`\pm 4.3 \times 10^{-23}`$ m²/Hz at the $`y`$ and $`x`$ resonances (135.8 and 156.3 kHz), are mirror images of each other.

### A mechanical mode comb and its collective bright mode (PRR 8, 2026)

J. H. Iacoponi, M. Rademacher and T. S. Monteiro, *Nanoparticle arrays levitated in a cavity for quantum sensing*, Phys. Rev. Research **8**, 033286 (2026), [doi:10.1103/wrd3-t5cf](https://doi.org/10.1103/wrd3-t5cf).

<p align="center"><img src="docs/guide/figures/schematics/prr8_array.png" width="72%" alt="An array of tweezers along one cavity mode"></p>

An array of particles in one cavity mode, with their mechanical frequencies spread into an even comb, is reorganised by the light into one collective bright mode, which takes nearly all of the coupling to the cavity and is pulled far below the comb, and a comb of nearly dark modes that keep the bare frequencies and narrow linewidths. levisim simulates everything in this paper, whose closed-form spectra are its analytic methods (6) and (7):

```python
import numpy as np
from levisim.core.units import kHz
from levisim.multiphysics.enums import QuantumLinearTheoryMethod
from levisim.multiphysics.multitrap import MultiTrap
from levisim.multiphysics.utils.shelf import DEFAULT_cavity_kwargs, DEFAULT_gas_kwargs

mtrap = MultiTrap(
    num_traps=8,
    Cartesian_axes_per_trap=2,
    gas_kwargs=DEFAULT_gas_kwargs,
    cavity_kwargs=DEFAULT_cavity_kwargs,
    toy_params=dict(Ω_model='equal spacing', Ω_mid=300*kHz, Ω_span=100*kHz, toy_gx=-40*kHz, toy_gy=-40*kHz),
    ω_range=np.arange(100, 400, 0.05) * kHz,
)
assert mtrap.is_stable
S_het = mtrap.heterodyne_spectrum(QuantumLinearTheoryMethod.LINEAR_AMPLIFIER_MODEL)
eigenvalues = mtrap.drift_eigenvalues   # the bright mode is the broadest mechanical one
```

[![Heterodyne spectrum of an eight-particle comb, and the bright mode leaving the comb as particles are added](docs/guide/figures/showcase/prr8_mode_comb.png)](https://julianiacoponi.github.io/levisim/showcase/prr8_mode_comb.html)

With 16 motions spaced 6.67 kHz apart about 300 kHz and $`g/2\pi = 40`$ kHz each, the bright mode sits at 156.9 kHz with a linewidth of 90.8 kHz, against 286.7 kHz and 17.4 kHz for a single particle, and the narrowest dark mode is 0.42 kHz wide.

## levisim in geometric algebra

[![Eleven scenes of levisim in geometric algebra](docs/ga/media/contact_sheet.jpg)](https://julianiacoponi.github.io/levisim/ga/index.html)

`levisim.ga` is an optional subpackage (`pip install "levisim[ga]"`) that restates eleven pieces of levisim's physics with [numga](https://github.com/EelcoHoogendoorn/numga), a geometric algebra library, and tests each against the code above. It is written in the oriented style of numga's own articles: the electromagnetic field is one bivector of spacetime and never a vector, positions, dipoles, torques and states are carried elements of the opposite orientation, and intensity, energy flow, trap depth, torque and noise spectra each come out as one kind paired with the other, with no metric. An [interactive page](https://julianiacoponi.github.io/levisim/ga/index.html) ([source](docs/ga/index.html)) shows them as live scenes: the tweezer focus, coherent scattering, the directional noise bath of PRR 6, the array bright mode of PRR 8, the dark focus, the Paul trap, diamagnetic levitation, optical binding, libration, and the entanglement of two masses by gravity, where the motion is one rotor of Cl(3, 2) on the two-particle phase space. The mathematics is in [`levisim/ga/README.md`](levisim/ga/README.md).

## Stability, and the other systems this could model

Underneath every spectrum, levisim solves the linear Langevin equations $`\dot{\hat{\mathbf c}} = \mathbf A\hat{\mathbf c} + \hat{\mathbf c}_\text{in}`$ of a network of damped resonators, and such a network has a steady state only if every eigenvalue $`\lambda`$ of the drift matrix $`\mathbf A`$ has $`\mathrm{Re}\,\lambda < 0`$. Its stationary spectra do not reveal a failure of this condition, since a Lorentzian is the same for a growing mode as for a decaying one, which is why every `MultiTrap` reports them explicitly (see the stability note under the [quickstart](#quickstart)). Unequal tweezer phases are the usual cause, because they give the cavity-mediated coupling between particles a non-reciprocal part $`\propto \sin(\phi_2 - \phi_1)`$ that can anti-damp a hybridised pair of motions:

```python
import numpy as np
from levisim.core.units import degrees
from levisim.multiphysics.multitrap import MultiTrap
from levisim.multiphysics.utils.shelf import DEFAULT_cavity_kwargs, DEFAULT_gas_kwargs

for φ2 in np.arange(0, 180.01, 0.2) * degrees:
    mtrap = MultiTrap(
        num_traps=2,
        Cartesian_axes_per_trap=2,
        gas_kwargs=DEFAULT_gas_kwargs,
        cavity_kwargs=DEFAULT_cavity_kwargs,
        φn_dict={2: φ2},
    )
    eigenvalues, growth_rate = mtrap.drift_eigenvalues, mtrap.max_growth_rate
```

[![Drift eigenvalues crossing into the unstable half-plane as the second tweezer phase is swept](docs/guide/figures/showcase/stability_tweezer_phase.png)](https://julianiacoponi.github.io/levisim/showcase/stability_tweezer_phase.html)

For the quickstart's two particles, one hybridised $`y`$ mode near 135 kHz crosses $`\mathrm{Re}\,\lambda = 0`$ at $`\phi_2 = 54.40°`$ and comes back at $`125.60°`$, growing at up to $`+2.68 \times 10^3`$ s⁻¹ at 90°. The concepts page [*Eigenvalue stability of coupled resonators*](docs/concepts/stability.md) derives all of this, from the drift matrix to exceptional points and non-reciprocal coupling.

Nothing in this analysis, nor in levisim's frequency-domain solution, is specific to levitated particles: only the way $`\mathbf A`$ and the noise correlations are filled in is. The same page lists the systems the code could be adapted to, roughly in increasing order of effort: multimode optomechanics (membrane-in-the-middle cavities and arrays of optomechanical crystals), clamped MEMS/NEMS resonator networks, circuit optomechanics and electromechanics, coupled superconducting resonators and parametric amplifiers, trapped ions and atomic ensembles in cavities, non-Hermitian and PT-symmetric lattices, the librational modes of levitated rotors, and cavity magnomechanics.
<!-- SHOWCASE-END -->

## Notebooks

[`notebooks/`](notebooks/) holds worked examples as Jupyter notebooks, indexed with run times in [`notebooks/README.md`](notebooks/README.md):

- [`tutorials/`](notebooks/tutorials/): six short walk-throughs of the API - the quickstart system in full, the seven calculation methods side by side, the stochastic free-space simulator, two-tone entanglement, the derangement power series, and parameter sweeps with stability checks;
- [`showcase/`](notebooks/showcase/): a hundred particles in one cavity mode, solved by independent routes;
- [`papers/`](notebooks/papers/): 20 published experiments grouped into six single-word topic folders (`cavity/`, `rotation/`, `binding/`, `paul/`, `magnetic/`, `gravity/`) and compared with the papers' numbers (listed [below](#published-experiments-reproduced-in-levisim));
- [`cavity/`](notebooks/cavity/), [`optics/`](notebooks/optics/), [`archive/`](notebooks/archive/): research and thesis notebooks in single-word subfolders (`comb/`, `hybridisation/`, `phases/`, `series/`, `animations/`).

All notebooks keep compact visual plots in git; `tutorials/`, `showcase/`, and `papers/` are rendered directly in the documentation's [notebook gallery](https://julianiacoponi.github.io/levisim/notebooks.html) (source: [`docs/notebooks.md`](docs/notebooks.md)).

## Published experiments reproduced in levisim

Each of the 20 notebooks in [`notebooks/papers/`](notebooks/papers/) builds a published experiment from its stated parameters and compares levisim's results with the paper's numbers and figures, ending with a list of the agreements and discrepancies (full table in [`notebooks/papers/README.md`](notebooks/papers/README.md)):

- **Cavity optomechanics (`papers/cavity/`)**: Delić et al., *Science* **367**, 892 (2020) ([`2020_delic_ground_state_cooling_science.ipynb`](notebooks/papers/cavity/2020_delic_ground_state_cooling_science.ipynb)); Piotrowski et al., *Nat. Phys.* **19**, 1009 (2023) ([`2023_piotrowski_two_mode_ground_state_cooling_nat_phys.ipynb`](notebooks/papers/cavity/2023_piotrowski_two_mode_ground_state_cooling_nat_phys.ipynb)); Pontin et al., *Nat. Phys.* **19**, 1003 (2023) ([`2023_pontin_six_dof_cavity_cooling_nat_phys.ipynb`](notebooks/papers/cavity/2023_pontin_six_dof_cavity_cooling_nat_phys.ipynb)); Vijayan et al., *Nat. Phys.* **20**, 859 (2024) ([`2024_vijayan_cavity_mediated_long_range_interactions_nat_phys.ipynb`](notebooks/papers/cavity/2024_vijayan_cavity_mediated_long_range_interactions_nat_phys.ipynb)); Pontin et al., *PRL* **135**, 073602 (2025) ([`2025_pontin_strong_coupling_dark_modes_prl.ipynb`](notebooks/papers/cavity/2025_pontin_strong_coupling_dark_modes_prl.ipynb)); Pontin et al., *PRA* **114**, 053704 (2026) ([`2026_pontin_optical_squeezing_ground_state_pra.ipynb`](notebooks/papers/cavity/2026_pontin_optical_squeezing_ground_state_pra.ipynb)); Deplano et al., *Science* **394**, 113 (2026) ([`2026_deplano_stationary_entanglement_optical_field_science.ipynb`](notebooks/papers/cavity/2026_deplano_stationary_entanglement_optical_field_science.ipynb)).
- **Rotation & libration (`papers/rotation/`)**: Hoang et al., *PRL* **117**, 123604 (2016) ([`2016_hoang_torsional_optomechanics_prl.ipynb`](notebooks/papers/rotation/2016_hoang_torsional_optomechanics_prl.ipynb)); Reimann et al., *PRL* **121**, 033602 (2018) ([`2018_reimann_ghz_rotation_prl.ipynb`](notebooks/papers/rotation/2018_reimann_ghz_rotation_prl.ipynb)); Ahn et al., *Nat. Nanotechnol.* **15**, 89 (2020) ([`2020_ahn_ultrasensitive_torque_detection_nat_nanotechnol.ipynb`](notebooks/papers/rotation/2020_ahn_ultrasensitive_torque_detection_nat_nanotechnol.ipynb)); van der Laan et al., *PRL* **127**, 123605 (2021) ([`2021_van_der_laan_sub_kelvin_libration_cooling_prl.ipynb`](notebooks/papers/rotation/2021_van_der_laan_sub_kelvin_libration_cooling_prl.ipynb)); Kamba et al., *Nat. Commun.* **14**, 7943 (2023) ([`2023_kamba_six_dof_near_sphere_librations_nat_commun.ipynb`](notebooks/papers/rotation/2023_kamba_six_dof_near_sphere_librations_nat_commun.ipynb)).
- **Optical binding (`papers/binding/`)**: Rieser et al., *Science* **377**, 987 (2022) ([`2022_rieser_tunable_optical_binding_science.ipynb`](notebooks/papers/binding/2022_rieser_tunable_optical_binding_science.ipynb)); Reisenbauer et al., *Nat. Phys.* **20**, 1629 (2024) ([`2024_reisenbauer_nonreciprocal_optical_binding_nat_phys.ipynb`](notebooks/papers/binding/2024_reisenbauer_nonreciprocal_optical_binding_nat_phys.ipynb)).
- **Paul & hybrid traps (`papers/paul/`)**: Conangla et al., *Nano Lett.* **20**, 6018 (2020) ([`2020_conangla_hybrid_paul_optical_trap_nano_lett.ipynb`](notebooks/papers/paul/2020_conangla_hybrid_paul_optical_trap_nano_lett.ipynb)); Penny et al., *PRR* **5**, 013070 (2023) ([`2023_penny_sympathetic_cooling_prr.ipynb`](notebooks/papers/paul/2023_penny_sympathetic_cooling_prr.ipynb)); Dania et al., *PRL* **132**, 133602 (2024) ([`2024_dania_ultrahigh_q_paul_trap_prl.ipynb`](notebooks/papers/paul/2024_dania_ultrahigh_q_paul_trap_prl.ipynb)).
- **Magnetic & Meissner levitation (`papers/magnetic/`)**: Slezak et al., *New J. Phys.* **20**, 063028 (2018) ([`2018_slezak_magneto_gravitational_trap_njp.ipynb`](notebooks/papers/magnetic/2018_slezak_magneto_gravitational_trap_njp.ipynb)); Vinante et al., *Phys. Rev. Applied* **13**, 064027 (2020) ([`2020_vinante_meissner_levitated_micromagnet_prapplied.ipynb`](notebooks/papers/magnetic/2020_vinante_meissner_levitated_micromagnet_prapplied.ipynb)).
- **Quantum gravity (`papers/gravity/`)**: Krisnanda et al., *npj Quantum Inf.* **6**, 12 (2020) ([`2020_krisnanda_gravity_mediated_entanglement_npj_quantum_inf.ipynb`](notebooks/papers/gravity/2020_krisnanda_gravity_mediated_entanglement_npj_quantum_inf.ipynb)).

## Repository layout

| Path | Contents |
|---|---|
| `levisim/core/` | units (angular: `Hz` is $`2\pi`$), physical constants, `xmgrace` plotting style & colour palettes, logging & Kibana (`elk.py`), decorators |
| `levisim/physics/` | single-particle & pairwise physics: `Material`/`Particle` shapes (`Bead`, `Spheroid`, `Ellipsoid`, `Dumbbell`), Mie scattering, `fields/` (`Tweezer`, `PaulTrap`, `MagneticTrap`, `MeissnerImagePlane`, `Gravity`, `Feedback`, `Kick`), `interactions/` (`Coulomb`, `NewtonianGravity`, `Casimir`, `OpticalBinding`), `Gas`, `Cavity`, `Trap`, `rotation`, focal-field expansion |
| `levisim/multiphysics/` | `MultiTrap` (multiparticle cavity QLT, a base class and mixins in `multitrap/`), `Dimension`, hybridisation power series, Lyapunov covariance, quadrature squeezing, output modes, multi-tone & two-tone Floquet drives |
| `levisim/multiphysics/enums/` | `QuantumLinearTheoryMethod`, `SpectrumType`, noise-vector and parameter enums |
| `levisim/multiphysics/utils/` | `shelf` (default parameters and lazily built example systems), method comparison, animations |
| `levisim/simulation/` | `StochasticSimulation` base, `FreeSpaceSimulation`, `CavitySimulation` (linear & nonlinear), `MultiParticleFreeSpaceSimulation`, `RigidBodySimulation` (6-DOF), and Numba JIT `backends/` |
| `levisim/data/` | `Trace`, experiment data; `Simulation`, the deprecated name of `FreeSpaceSimulation` (removed in 2.0) |
| `levisim/analysis/` | spectral density estimation (Bartlett/Welch with overlap) and theory, Gaussian-state entanglement measures |
| `levisim/web/` | five interactive Three.js optical-bench web labs (Free-Space Tweezer, Coherent-Scattering Cavity, Paul Trap, Magnetic Trap, Two-Tone Entanglement; `levisim-web`) and static assets for GitHub Pages |
| `tests/` | the pytest suite |
| `fortran/` | modern Fortran 2008 engine (`fortran/src/`, C-ABI shared library & Python `ctypes` bindings) and original reference `.dat` output |
| `docs/` | the Sphinx documentation site (user guides, nested physics & theory, utilities, notebook gallery, two-tone entanglement studies) |
| `notebooks/` | Jupyter notebooks in single-word folders: `tutorials/`, `showcase/`, 20 `papers/`, plus `cavity/`, `optics/`, and `archive/` (all with compact visual plots); see `notebooks/README.md` |

## Running the tests

```sh
pip install pytest pytest-xdist
python -m pytest -n auto             # from the repo root
python -m pytest -m "not slow"       # skip the tests that take more than ~10 s
```

`pytest.ini` puts the repo root on the test path, so this works without installing `levisim` or setting `PYTHONPATH`. GitHub Actions runs the suite on every push and pull request. What each test file covers, and how the Fortran comparison works, is on the documentation's *Testing* page.

## Building the docs

```sh
pip install -r docs/requirements.txt
sphinx-build -b html docs docs/_build/html
```

then open `docs/_build/html/index.html`. The pages are Markdown (MyST) under `docs/`, and the API reference is generated from the docstrings at build time.

# Calculation methods

`MultiTrap` solves the linearised quantum Langevin equations of the multiparticle cavity system by seven routes, chosen with the `QuantumLinearTheoryMethod` passed to every spectrum function:

| | Method | Route | Spectra |
|---|---|---|---|
| (1) | `LINEAR_AMPLIFIER_MODEL` | numerical inverse $`\mathbf{T}(\omega) = (-i\omega\mathbf{I} - \mathbf{A})^{-1}`$ of the drift matrix | all |
| (2) | `HYBRID_LINEAR_AMPLIFIER_MODEL` | mechanics from $`\mathbf{T}`$, light rebuilt through $`\chi_\text{c}(\omega)`$ and $`\chi^*_\text{c}(-\omega)`$ | all |
| (3) | `TNT_LINEAR_AMPLIFIER_MODEL` | matrix of all spectra $`\mathbf{T}\mathbf{N}\mathbf{T}^\dagger`$ | position PSDs only |
| (4) | `NUMERICAL_HYBRIDISATION` | light traced out; $`\hat{\mathbf{q}} = \mathbf{D}^{-1}\hat{\mathbf{q}}_\text{1D}`$, inverted numerically | all |
| (5) | `POWER_SERIES_HYBRIDISATION` | as (4), with $`\mathbf{D}^{-1}`$ written out as sums over derangement cycles | all |
| (6) | `ANALYTIC_INSIDE_CAVITY` | closed form in the phase-dependent collective modes, intracavity field first | all |
| (7) | `ANALYTIC_CAVITY_OUTPUT` | as (6), output field first | all |

<!-- QLT-FLOWCHART-START -->
How each method gets from the physical inputs to the spectra (names in `code` font are `MultiTrap` methods and properties; $`j`$ labels a motion, $`n`$ its particle, and $`2N+2`$ counts the input noises):

```mermaid
flowchart TD
    IN["Tweezer, Bead, Gas, Cavity"] --> DIMS["MultiTrap: one Dimension per motion j_n<br/>coupling G_j = g_j e^(iφ_n), susceptibility χ_j(ω), damping Γ_j<br/>cavity: κ, Δ, χ_c(ω)"]

    subgraph LAM["Linear amplifier model: (1) (2) (3)"]
        A["drift_matrix A<br/>all 2N+2 operators"] --> T["T_matrix<br/>T(ω) = (−iωI − A)⁻¹"]
        T --> C["c_noise_vector<br/>ĉ = T ĉ_in"]
        T --> TNT["(3) TNT<br/>S_cc† = T N T†<br/>position PSDs only"]
        C --> L1["(1) LAM<br/>q̂_j and â, â† sliced from ĉ"]
        C --> L2["(2) Hybrid LAM<br/>q̂_j sliced from ĉ"]
    end

    subgraph HYB["Hybridisation: (4) (5)"]
        R["R_jk(ω)<br/>light traced out"] --> D["derangement_matrix<br/>D = I − R"]
        D --> H4["(4) Numerical<br/>H = D⁻¹"]
        D --> H5["(5) Power series<br/>H = adj D / det D<br/>sums over derangement cycles"]
        X1D["x1D_noise_vector<br/>q̂_j,1D: each motion alone"] --> QH
        H4 --> QH["hybridised_positions<br/>x̂ = H x̂_1D"]
        H5 --> QH
    end

    subgraph ANA["Analytic: (6) (7)"]
        AN["gbar ḡ, M_norm<br/>transduction functions F, F̄"] --> QP["collective modes Q̂_φ, Q̂_φ†<br/>closed form"]
        QP --> A6["(6) inside cavity<br/>â, â† first"]
        QP --> A7["(7) cavity output<br/>â_out, â_out† first<br/>â recovered by reversing input–output"]
        A6 --> QA["q̂_j = i g_j μ_j(ω) Ĉ(φ_n) + √Γ_j Q̃_therm"]
        A7 --> QA
    end

    DIMS --> A
    DIMS --> R
    DIMS --> X1D
    DIMS --> AN

    L2 --> LREB["light_noise_vectors from positions<br/>â = χ_c(ω) [i Σ G_j q̂_j + √κ ã_in]<br/>â† = χ_c*(−ω) [−i Σ G_j* q̂_j + √κ ã_in†]"]
    QH --> LREB

    L1 --> OUT["output_light_noise_vectors<br/>â_out = −√κ â + ã_in"]
    LREB --> OUT
    A6 --> OUT
    A7 --> OUT
    OUT --> HN["homodyne_noise_vector: â_out e^(iθ) + â_out† e^(−iθ)<br/>heterodyne_noise_vector: â_out"]

    L1 --> QPOS["position noise vectors q̂_j"]
    L2 --> QPOS
    QH --> QPOS
    QA --> QPOS

    HN --> S["noise_vector_to_power_spectrum, noise_vectors_to_cross_spectrum<br/>Σ over the 2N+2 inputs, weighted by quantum_factor_per_noise_operator"]
    QPOS --> S
    S --> SO["homodyne_spectrum, heterodyne_spectrum"]
    S --> SQ["position PSDs and CSDs<br/>all_position_power_spectra, position_power_spectrum, position_cross_spectrum"]
    TNT --> SQ
```
<!-- QLT-FLOWCHART-END -->

The code pathway of each - which function computes which mathematical object, for each kind of spectrum and noise vector - used to be the body of this README. It now lives, in full, on the documentation's [*Calculation methods*](https://julianiacoponi.github.io/levisim/concepts/calculation_methods.html) page (source: [`docs/concepts/calculation_methods.md`](docs/concepts/calculation_methods.md)), together with which method to use when and how closely they agree. The conventions (detuning sign, Fourier convention, units, spectral-density normalisation) are on the [*Conventions*](docs/concepts/conventions.md) page.

# Stochastic simulations of a bead in a free-space tweezer

`levisim.FreeSpaceSimulation` integrates the classical Langevin dynamics of a silica bead in a
free-space Gaussian tweezer (`Trap` = `Tweezer` + `Bead` + `Gas`), and
`SpectralDensityEstimate` / `SpectralDensityTheory` analyse the resulting traces. The full guide,
with derivations and a worked example, is [`docs/guide/stochastic_simulations.md`](docs/guide/stochastic_simulations.md).

**Model.** For $`\mathbf{X} = (x, y, z, p_x, p_y, p_z)^\top`$ the Itô equations of motion are

```math
\mathrm{d}\mathbf{X} = \mathbf{F}(t, \mathbf{X})\,\mathrm{d}t + \mathbf{G}\,\mathrm{d}\mathbf{W},
\qquad
\mathrm{d}p_j = \left(F_{\mathrm{tw},j} - \Gamma_j p_j\right)\mathrm{d}t + \mathrm{d}W_{\mathrm{th},j} + \hat{e}_j\!\cdot\!\hat{u}_\psi\,\mathrm{d}W_\mathrm{dir},
```

with the full non-linear Gaussian-beam gradient force $`F_{\mathrm{tw},j} = -\partial_j U_\mathrm{tw}`$,
$`U_\mathrm{tw} = -\tfrac12 \mathrm{Re}(\alpha)|E_\mathrm{tw}|^2`$, total damping
$`\Gamma_j = \Gamma_\mathrm{th} + \Gamma_{\mathrm{fb},j}`$ (Epstein gas damping plus feedback cold damping), and
four independent Wiener processes: thermal $`\mathrm{d}W_{\mathrm{th},j} \sim \mathcal{N}(0, S_\mathrm{th}\,\mathrm{d}t)`$
with the fluctuation–dissipation value $`S_\mathrm{th} = 2 m k_B T \Gamma_\mathrm{th}`$ (two-sided, N²/Hz), and a
directed force $`\mathrm{d}W_\mathrm{dir} \sim \mathcal{N}(0, \beta^2 S_\mathrm{th}\,\mathrm{d}t)`$ along the angle $`\psi`$ in
the $`x`$–$`y`$ plane. The shared directed force correlates $`x`$ and $`y`$:

```math
S_{xy}(\omega) = \chi_x^*(\omega)\,\chi_y(\omega)\,\beta^2 S_\mathrm{th}\cos\psi\sin\psi,
\qquad \chi_j(\omega) = \frac{1}{m(\Omega_j^2 - \omega^2 + i\Gamma_j\omega)},
```

and equipartition gives $`T_{\mathrm{eff},j} = T\,\Gamma_\mathrm{th}(1 + S_{\mathrm{dir},j}/S_\mathrm{th})/\Gamma_j`$ (`Trap.T_eff`).

**Numerics.** The default `RK_method='vector_4'` is Kasdin's stochastic RK4 (Proc. IEEE 83, 802
(1995)): stage $`i`$ draws forces with standard deviation $`\sqrt{q_i S/\Delta t}`$, with noise weights
$`q = (3.9996, 1.6452, 1.5933, 0.2633)`$. `'vector_2'` is the improved-Euler (Heun) scheme with the
same noise. `seed=` makes runs reproducible (`np.random.default_rng`); `seed=None` keeps numpy's
legacy stream, bit-identical to earlier versions. A $`10^5`$-step run takes about 3.4 s.

**Options** (all off by default): `detection_floor=G` adds white measurement noise of one-sided PSD
`G` [m²/Hz] to the recorded traces only; `Trap(photon_recoil=True)` adds the on-axis scattering force,
which moves the equilibrium to `Trap.z_eq_exact` (354.7 nm for the defaults); `gravity=True` adds
$`mg`$ along $`-x`$; `Bead(permittivity_model='Malitson')` uses the fused-silica Sellmeier index;
`store_momenta=True` and `store_radial=True` store $`p_j`$ and $`r = \sqrt{x^2 + y^2}`$ traces; `Kick`s add impulses.

**Example.**

```python
from levisim.analysis.spectral_density_estimate import SpectralDensityEstimate
from levisim.core.units import μs
from levisim.simulation import FreeSpaceSimulation
from levisim.physics.trap import Trap

trap = Trap()  # 485 mW, 1064 nm tweezer; 60.1 nm bead; 4e-3 mbar; β = √2, ψ = 45°
sim = FreeSpaceSimulation(trap=trap, num_samples=2_000_000, Δt=0.1*μs, seed=2026, detection_floor=1e-27)
Sxx = SpectralDensityEstimate(sim, 'xx', num_segments=100)  # one-sided, Δf = 0.5 kHz, fitted automatically
print(trap.T_eff['x'], Sxx.temperature_via_fit)             # 1.235 K vs 1.214 K (one 200 ms run)
```

![The z trace of the whole run, a short stretch of the x and y traces, and the distribution of the position in the x-y plane](docs/guide/figures/stochastic_traces.png)

The traces of this run. **(a)** $`z`$ is not cooled, so the gas heats it from rest towards 300 K, at the rate $`\Gamma_\mathrm{th}`$ ($`1/\Gamma_\mathrm{th}`$ = 37 ms). The dashed lines are the expected $`\pm 2 z_\mathrm{rms}(t)`$; the energy of an uncooled motion fluctuates by about its own size, and this run happens to stay on the cold side (116 nm rms, against 225 nm at 300 K). **(b)** $`x`$ and $`y`$ are feedback-cooled to about 1 K, a few nm. **(c)** The directed force acts on $`x`$ and $`y`$ together, yet the distribution of the position in the $`x`$–$`y`$ plane is round (dashed: one and two standard deviations): because $`\Omega_x \neq \Omega_y`$ the correlation coefficient is only 0.006.

Estimates are one-sided by default and fit $`S = A\Gamma/((\Omega^2 - \omega^2)^2 + \Gamma^2\omega^2)`$ with
$`A = 2k_BT_\mathrm{eff}/m`$ (two-sided). Frequencies follow `levisim.core.units`, where `Hz = 2π`, so `trap.Ωx / kHz` is
$`\Omega_x/2\pi`$ in kHz.

![Simulated and theoretical spectra of x and y, and their co-spectrum](docs/guide/figures/stochastic_psd.png)

**(a)** One-sided $`S_{xx}`$ and $`S_{yy}`$, simulated (points) and from `SpectralDensityTheory` (lines). **(b)** The co-spectrum $`C_{xy}`$ resolves the correlation that the traces hide: the directed force moves $`x`$ and $`y`$ in phase outside the two resonances and in antiphase between them, and the two signs nearly cancel in the covariance. The grey band is the theory $`\pm`$ one standard deviation of an estimate from 100 segments.

Use `window='blackmanharris'` when the off-resonance tail matters: the rectangular window leaks the resonance into it (+25% at 0.3–0.5 MHz in this example; within 0.1% with the window).

![The spectrum of x up to the Nyquist frequency with two windows, and the ratio of each estimate to the theory](docs/guide/figures/stochastic_broadband.png)

**(a)** $`S_{xx}`$ from 1 kHz to the Nyquist frequency, down to the $`10^{-27}`$ m²/Hz detection floor. **(b)** The ratio of each estimate to theory plus floor. All three figures are made by [`docs/guide/scripts/stochastic_example.py`](docs/guide/scripts/stochastic_example.py)
(a few minutes). Tests: `tests/test_simulation.py`, `tests/test_trap_physics.py`,
`tests/test_spectral_density_estimate.py`.

**Limitations.** The dynamics are classical, with ideal cold damping and no rotation. Photon recoil
includes only the on-axis scattering force, with no recoil heating. The bead is a point dipole.

# Steady-state entanglement of the transverse motions (two-tone drive)

Four modules add covariance-matrix (time-domain) dynamics to `MultiTrap`:
- `levisim.analysis.gaussian_states`: two-mode Gaussian-state measures, including the PPT test and log-negativity, discord, and the Duan and Hillery–Zubairy witnesses.
- `levisim.multiphysics.covariance`: the Lyapunov steady state of any setup.
- `levisim.multiphysics.multitone`: several coherently scattering tweezer tones, solved exactly as a periodic (Floquet) problem.
- `levisim.multiphysics.two_tone`: the two-tone scheme itself.

[`docs/two_tone_entanglement/README.md`](docs/two_tone_entanglement/README.md) uses them to work out whether a second, blue-detuned tweezer tone can entangle a particle's $`x`$ and $`y`$ motions at the parameters of Deplano et al., Nat. Commun. **16**, 4215 (2025). In short: not at the published heating rates. It needs them roughly halved (÷2.1 with balanced couplings), and a trap that does not see the tones' intensity beat.

Two more modules build such traps from the actual tweezer geometry:
- `levisim.physics.focal_expansion`: the second-order expansion of the Richards–Wolf focal field, including the interference of two tones of any polarisations.
- `levisim.multiphysics.two_tone_traps`: multi-tone traps built from each tone's polarisation, the cavity axis and the node position, for one or several tweezers in one cavity.

[`docs/two_tone_entanglement/polarisation_and_two_particles.md`](docs/two_tone_entanglement/polarisation_and_two_particles.md) uses them to answer four follow-up questions: orthogonally polarised tones, mech-mech coupling, the node position, and a second particle. In short:
- Orthogonal tones remove the intensity beat. What is left is a polarisation beat that squeezes $`x`$ and $`y`$ coherently, which lowers the required heating reduction to ÷1.5.
- A static mech-mech coupling does not help, and neither does leaving the node.
- A second particle in the same cavity needs its sidebands kept apart. It is more useful as the other half of an inter-particle pair, with one tone per tweezer.

# Logging

`levisim` logs with [loguru](https://loguru.readthedocs.io). The console (stderr) shows WARNING and above: set `LEVISIM_LOG_LEVEL=INFO` (or `DEBUG`, `TRACE`, `OFF`) before importing `levisim`, or call `set_console_level('INFO')`, imported from `levisim.core.logger`, at any time. Every record from DEBUG up also goes to a rotating JSON-lines file, `~/.levisim/logs/levisim.jsonl` (`LEVISIM_LOG_DIR` moves it, `LEVISIM_LOG_FILE=0` turns it off), which `jq` reads directly.

To browse the logs in Kibana without Docker, on an Apple-silicon Mac or on Linux:

```sh
levisim-logs install     # Elasticsearch + Kibana 9.5.6 into ~/.levisim/elk/, SHA-512 checked
levisim-logs up          # start both, load the log file, create the Kibana data view
levisim-logs open        # the Kibana Discover URL
levisim-logs down        # stop both
pip install ".[elk]"     # optional: also send each record to Elasticsearch as it is made
```

On an Intel Mac or on Windows, start the same stack with `docker compose up -d` (see [`docker-compose.yaml`](docker-compose.yaml)) and use `levisim-logs ingest` and `levisim-logs open` with it. The documentation's [*Logging*](docs/utilities/logging.md) page covers both setups in full, the level each kind of message uses, and the file's fields.

<!-- MIXINS-START -->
# Architecture of `MultiTrap`: a base class and three mixins

`MultiTrap` lives in the package `levisim/multiphysics/multitrap/`, assembled as `class MultiTrap(LinearAmplifierMixin, HybridisationMixin, AnalyticMixin, MultiTrapBase)`, so that each family of calculation methods sits in its own module instead of being one branch inside every calculation function. `from levisim.multiphysics.multitrap import MultiTrap, ΩModel` works as before.

| Module | Class | Owns |
|---|---|---|
| `base.py` | `MultiTrapBase` | construction (trap physics or toy parameters, `dimensions`, `cavity`, `ω_range`, `quantum_factor_per_noise_operator`), the `info` functions, `noise_vector_to_power_spectrum` / `noise_vectors_to_cross_spectrum`, the spectrum entry points (`homodyne_spectrum`, `all_position_power_spectra`, `position_cross_spectrum`, ...) and the method dispatch (`light_noise_vectors`, `output_light_noise_vectors`, `hybridised_positions`, `hybridised_position_noise_vector`) |
| `linear_amplifier_mixin.py` | `LinearAmplifierMixin` | methods `(1)`-`(3)`: `drift_matrix`, `T_matrix`, `c_noise_vector`, the positions and light operators sliced from $`\hat{\mathbf{c}}`$, and the TNT-only `quantum_operator_spectral_density_array` / `position_power_spectra_array` / `position_cross_spectra_array` |
| `hybridisation_mixin.py` | `HybridisationMixin` | methods `(4)`, `(5)`: `derangement_matrix`, `hybridisation_matrix`, the hybridisation functions, `deranged_determinant`, `deranged_adjugate_matrix_entry`, `x1D_noise_vector` and the power-series loading; numerical and power series differ only in _how_ $`\mathbf{D}^{-1}`$ is obtained, so they are two branches of one mixin |
| `analytic_mixin.py` | `AnalyticMixin` | methods `(6)`, `(7)`: `gbar`, `analytic_kernel`, `D`, `P`, `M_norm`, the $`\mathbb{F}`$ / $`\overline{\mathbb{F}}`$ transduction functions, the closed-form response matrix and noise vectors |
| `omega_model.py` | `ΩModel` | the toy-parameter mechanical frequency models |

The dispatch lives on the base class because the light and the positions call each other across mixins: for the methods that solve for the positions first, the light comes from the positions (`light_noise_vectors_from_positions`), whereas for Analytic Cavity Output the intracavity light is obtained by reversing the input-output relations on the closed-form output light. The split moved code without changing any arithmetic: every spectrum, drift matrix and trap quantity of the physical and shelf systems by all seven methods is bit-identical to the single-module version.
<!-- MIXINS-END -->

# How all the pieces of `levisim` fit together

```mermaid
flowchart TD
    classDef core fill:#eef2f7,stroke:#4a607a,stroke-width:1.5px,color:#1a2433
    classDef physics fill:#e6f4f1,stroke:#1b7a6e,stroke-width:1.5px,color:#0d3b35
    classDef multi fill:#ede8fb,stroke:#5b3cc4,stroke-width:1.5px,color:#241459
    classDef sim fill:#fff3e0,stroke:#c46d12,stroke-width:1.5px,color:#4a2600
    classDef analysis fill:#fce8ef,stroke:#b82e5c,stroke-width:1.5px,color:#4d0f24
    classDef front fill:#e8f1fd,stroke:#1f5fa8,stroke-width:1.5px,color:#0d2b4d

    subgraph CORE["Core & Utilities  (levisim.core)"]
        direction LR
        UNITS["units & constants<br/>(angular Hz = 2π, CODATA)"]:::core
        PLOT["plotting & colours<br/>(xmgrace style, palettes)"]:::core
        LOG["logger & elk<br/>(loguru, JSONL, Kibana)"]:::core
    end

    subgraph PHYS["Single-Particle Physics  (levisim.physics)"]
        direction LR
        MAT["Material & Particle<br/>(Sphere/Bead, Spheroid,<br/>Ellipsoid, Dumbbell, Mie)"]:::physics
        FIELDS["ForceElement Fields<br/>(Tweezer, FocussingOptics,<br/>PaulTrap, MagneticTrap,<br/>Meissner, Gravity, Feedback)"]:::physics
        TRAP["Trap & Gas & Cavity<br/>(coherent_scattering,<br/>gas_damping, rotation)"]:::physics
        INTER["Pairwise Interactions<br/>(Coulomb, Gravity,<br/>Casimir, OpticalBinding)"]:::physics
        MAT --> TRAP
        FIELDS --> TRAP
    end

    subgraph MULTI["Multiparticle QLT & Quantum States  (levisim.multiphysics)"]
        direction LR
        MTRAP["MultiTrap & Dimension<br/>(7 QLT methods: LAM, Hybrid, TNT,<br/>Numerical & Power-Series Hybridisation,<br/>Analytic Inside & Output)"]:::multi
        STAB["Linear Stability & Shifts<br/>(drift_eigenvalues,<br/>static_cavity_shifts)"]:::multi
        QSTATE["Covariance & Multi-Tone<br/>(Lyapunov, Floquet two_tone,<br/>quadrature_squeezing, output_modes)"]:::multi
        UTILS["Multiphysics Utils<br/>(shelf presets, comparison,<br/>animations)"]:::multi
        MTRAP --- STAB
        MTRAP --- QSTATE
    end

    subgraph SIM["Time-Domain Simulators & Compiled Engines  (levisim.simulation, fortran/)"]
        direction LR
        BASE["StochasticSimulation<br/>(integrators, chunked noise,<br/>records -> Trace)"]:::sim
        SOLV["Solvers<br/>(FreeSpaceSimulation,<br/>CavitySimulation linear/nonlinear,<br/>MultiParticle, RigidBody 6-DOF)"]:::sim
        ACCEL["Compiled Backends<br/>(Numba JIT loops &<br/>Fortran 2008 C-ABI engine)"]:::sim
        BASE --> SOLV
        ACCEL -.-> SOLV
    end

    subgraph ANA["Spectral & Quantum Analysis  (levisim.analysis, levisim.data)"]
        direction LR
        PSD["SpectralDensityEstimate & Theory<br/>(Bartlett/Welch PSDs, co/quad,<br/>Trace & Experiment data)"]:::analysis
        GAUSS["gaussian_states<br/>(PPT, log-negativity, Duan,<br/>Hillery-Zubairy, discord)"]:::analysis
    end

    subgraph FRONT["Interactive Labs, Notebooks & Docs  (levisim.web, notebooks/, docs/)"]
        direction LR
        WEB["levisim-web (5 Three.js 3D Labs)<br/>(Tweezer, Cavity, Paul,<br/>Magnetic, Two-Tone)"]:::front
        NBS["notebooks/<br/>(tutorials, showcase, 20 papers,<br/>cavity, optics, archive)"]:::front
    end

    CORE --> PHYS
    TRAP --> MTRAP
    INTER --> MTRAP
    TRAP --> SOLV
    INTER --> SOLV
    MTRAP --> SOLV
    MTRAP --> PSD
    SOLV --> PSD
    QSTATE --> GAUSS
    MTRAP --> WEB
    SOLV --> WEB
    QSTATE --> WEB
    PSD --> WEB
    GAUSS --> WEB
    PSD --> NBS
    GAUSS --> NBS
    UTILS -.-> NBS
```

# Use of LLMs

Parts of this repository were written with Claude (Anthropic) and Gemini (Google DeepMind) at the owner's request; [`DISCLAIMER.md`](DISCLAIMER.md) records which parts, and the owner's own statement.

# License

GNU General Public License v3.0 (see [`LICENSE`](LICENSE)), chosen through [choosealicense.com](https://choosealicense.com).
