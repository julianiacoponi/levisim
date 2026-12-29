# Getting started

## Installation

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

The labs also run [online](interactive_labs.md) with nothing installed. Extras combine, as in
`pip install "levisim[fast,notebooks]"`. To update an older version, add `--upgrade`. The library itself
depends on `numpy>=2.0`, `scipy>=1.13`, `matplotlib>=3.8`, `loguru>=0.7` and `tqdm>=4.60`.

`pip install "levisim[fast,notebooks]"` brings Jupyter and Numba for the copied notebooks. For all the
notebooks, the tests, or editable development, install from a clone:

```sh
git clone https://github.com/julianiacoponi/levisim.git
cd levisim
pip install -e ".[dev,notebooks]"
```

| Extra | Installs | Purpose |
|---|---|---|
| `fast` | `numba>=0.60` | Compiled JIT kernels for time-domain SDEs ([Performance & Fortran](guide/performance_and_fortran.md)) |
| `mie` | `miepython>=3.0` | Exact Mie scattering for spheres (also pulls `numba`; pass `backend='numpy'` or `LEVISIM_DISABLE_NUMBA=1` to keep the NumPy reference loop) |
| `ga` | `numga` | Geometric-algebra subpackage (`levisim.ga`) using extensors (needs Python ≥ 3.11) |
| `notebooks` | `jupyterlab`, `ipykernel`, `nbclient`, `networkx`, `sympy` | Running the tutorial, showcase, and paper notebooks |
| `docs` | `sphinx`, `myst-nb`, `furo`, `plotly`, `numba`, … | Building this documentation site (needs Python ≥ 3.11) |
| `dev` | `pytest`, `pytest-xdist`, `ruff`, `nbstripout`, `pre-commit`, `build`, `twine` | Running tests, linting, and packaging |

Avoid importing `levisim` from the parent directory of a git clone, where the repository folder
shadows the Python package inside it.

## Quickstart

Two nanoparticles ($x$ and $y$ motions each) coupled to one red-detuned cavity via coherent
scattering, using the standard presets in {mod}`levisim.multiphysics.utils.shelf` (note that bare
`Cavity()` uses different defaults: $L = 1.223$ cm, $\mathcal{F} = 30\,000$,
$\Delta/2\pi = -180$ kHz):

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
    cavity_kwargs=DEFAULT_cavity_kwargs,    # Δ = -2π × 450 kHz, L = 0.96 cm, F = 40 000
    φn_dict={2: 30*degrees},                # second tweezer phase (90° is unstable; see Stability)
    ω_range=np.arange(125, 165, 0.02) * kHz,
)
mtrap.info  # prints a parameter and stability summary

S_hh = mtrap.homodyne_spectrum(QuantumLinearTheoryMethod.LINEAR_AMPLIFIER_MODEL)

fig, ax = plt.subplots()
ax.semilogy(mtrap.ω_range / kHz, S_hh)
ax.margins(x=0)
ax.set_xlabel(r'$\omega / 2\pi$ (kHz)')
ax.set_ylabel(r'$S_{hh}(\omega)$ (shot-noise units)')
fig.savefig('quickstart_homodyne.png')
```

```{levisim-plot} quickstart_homodyne
:alt: Homodyne spectrum with four peaks between 130 and 160 kHz above each motion's displacement spectrum
:fallback: guide/figures/quickstart_homodyne.png

Drawn by `docs/guide/scripts/quickstart_homodyne.py`. **(a)** Homodyne spectrum $S_{hh}(\omega)$
for $\phi_1 = 0°, \phi_2 = 30°$: the cavity shifts the $x$ modes slightly and hybridises the two
$y$ motions into a broad bright mode (131.7 kHz, width 2.8 kHz) and a narrow dark mode (136.5 kHz,
width 94 Hz). **(b)** Displacement PSD of each motion in units of its zero-point variance.
```

Three conventions to keep in mind:

- **Angular frequency units:** `kHz` is $2\pi \times 10^3$ rad/s, so divide by `kHz` to plot in
  ordinary kHz ([Conventions](concepts/conventions.md#units)).
- **Shot-noise units:** `homodyne_spectrum` tends to $1$ far from mechanical resonances. Position
  PSDs come from `mtrap.all_position_power_spectra(method)`, and steady-state phonon occupancies
  from `steady_state_covariance(mtrap)` + `mean_phonon_numbers(V)`.
- **Linear stability:** unequal tweezer phases add non-reciprocal coupling
  $\propto \sin(\phi_2 - \phi_1)$; for this system $54.41° < |\phi_2 - \phi_1| < 125.59°$ is
  linearly unstable (`MultiTrap` issues a `LevisimWarning` and exposes `is_stable`, `max_growth_rate`, and
  `drift_eigenvalues`; see [Stability](concepts/stability.md)).
