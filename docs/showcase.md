# Showcase: origin papers & stability

Interactive Plotly versions of the four flagship examples — one from each of the three papers
`levisim` was written for, plus the drift-matrix stability sweep behind every coupled-resonator
system. Every figure is recomputed during the documentation build by its script in
`docs/guide/scripts/showcase/`. Hover for values, click legend entries to toggle curves, and drag
to zoom (double-click resets).

<!-- SHOWCASE-START -->

## Mode orientations and the cancellation point (PRR 5, 2023)

A. Pontin, H. Fu, J. H. Iacoponi, P. F. Barker and T. S. Monteiro, *Controlling mode orientations
and frequencies in levitated cavity optomechanics*, Phys. Rev. Research **5**, 013013 (2023),
[doi:10.1103/PhysRevResearch.5.013013](https://doi.org/10.1103/PhysRevResearch.5.013013).

:::{figure} guide/figures/schematics/prr5_geometry.png
:width: 68%
:alt: Geometry of a nanosphere trapped on the cavity standing wave

Tweezer polarisation angle $\theta$ relative to the cavity axis $Y_\text{c}$ and standing-wave
phase $\Phi$: cavity backaction ($\Theta_\text{dyn}$) and the static coherent-scattering field
($\Theta_\text{CS}$) rotate the $x$–$y$ normal modes in opposite directions.
:::

Cavity-mediated coupling ($g_x, g_y \propto \sin\Phi$) and direct static-field coupling
($g_{xy} \propto A_0 \cos\Phi$) rotate the transverse normal modes in opposite directions. They
cancel at $\Phi_\text{c} = 0.247\pi$ ($\Delta/2\pi = -450$ kHz, shifting to $0.313\pi$ at $-150$ kHz),
where $\mathrm{Re}\,S_{xy}(\omega)$ changes sign and the modes keep their bare orientation while
remaining cavity-cooled (with default `static_cavity_shifts=True`; see
[Static cavity shifts](concepts/static_cavity_shifts.md)).

```{levisim-plot} prr5_mode_orientations
:alt: Cross-spectrum Re S_xy and normal-mode rotation over standing-wave phase and detuning
:fallback: guide/figures/showcase/prr5_mode_orientations.png
```

```python
import numpy as np
from levisim.core.units import kHz
from levisim.multiphysics.enums import QuantumLinearTheoryMethod
from levisim.multiphysics.multitrap import MultiTrap
from levisim.multiphysics.utils.shelf import DEFAULT_cavity_kwargs, DEFAULT_gas_kwargs
from levisim.physics.bead import Bead

for Φ in np.linspace(0.5, 0.05, 10) * np.pi:       # from node (π/2) towards antinode (0)
    mtrap = MultiTrap(
        num_traps=1,
        Cartesian_axes_per_trap=2,
        gas_kwargs=DEFAULT_gas_kwargs,
        cavity_kwargs=DEFAULT_cavity_kwargs,
        beads=[Bead(Φ=Φ)],
        ω_range=np.arange(125, 165, 0.02) * kHz,
    )
    assert mtrap.is_stable
    S_xy = mtrap.position_cross_spectrum('x1', 'y1', QuantumLinearTheoryMethod.LINEAR_AMPLIFIER_MODEL).real
    eigenvalues, eigenvectors = np.linalg.eig(mtrap.drift_matrix)
```

## Sensing a directional noise bath (PRR 6, 2024)

J. M. H. Gosling, A. Pontin, J. H. Iacoponi, P. F. Barker and T. S. Monteiro, *Sensing directional
noise baths in levitated optomechanics*, Phys. Rev. Research **6**, 013129 (2024),
[doi:10.1103/PhysRevResearch.6.013129](https://doi.org/10.1103/PhysRevResearch.6.013129).

:::{figure} guide/figures/schematics/prr6_setup_b.png
:width: 52%
:alt: A nanoparticle in a tweezer between four electrodes

Nanoparticle at the focus of an NA 0.77 aspheric lens surrounded by four electrodes applying a
white-noise force along direction $\psi$ in the $x$–$y$ plane.
:::

A directional white-noise force raises $S_{xx}$ and $S_{yy}$ identically for $\psi$ and $-\psi$,
whereas the co-spectrum $C_{xy} = \mathrm{Re}\,S_{xy}$ is zero for uncorrelated thermal noise and
changes its sign with that of $\psi$, giving a calibration-free quadrant signature. For $\psi = \pm 45°$ it has two
lobes of $\pm 4.3 \times 10^{-23}\,\text{m}^2/\text{Hz}$ around each resonance ($\Omega_y/2\pi = 135.8$ kHz and
$\Omega_x/2\pi = 156.3$ kHz), half a linewidth below and above it, and between the resonances the sign opposite to
$\sin 2\psi$. See [Stochastic simulations](guide/stochastic_simulations.md).

```{levisim-plot} prr6_directional_force
:alt: Position PSDs and co-spectrum C_xy for directional force at +45 and -45 degrees
:fallback: guide/figures/showcase/prr6_directional_force.png
```

```python
import numpy as np
from levisim.analysis.spectral_density_estimate import SpectralDensityEstimate
from levisim.core.units import degrees, μs
from levisim.simulation import FreeSpaceSimulation
from levisim.physics.trap import Trap

for ψ in (45, -45):
    trap = Trap(ψ=ψ*degrees)       # directed force of PSD β²·S_th along ψ, β = √2
    sim = FreeSpaceSimulation(trap=trap, num_samples=400_000, Δt=0.1*μs, seed=2024)
    C_xy = SpectralDensityEstimate(sim, 'xy', num_segments=40)
    C_xy_theory = trap.theory.Cxy(2*np.pi*C_xy.freq_range)
```

## A mechanical mode comb and its collective bright mode (PRR 8, 2026)

J. H. Iacoponi, M. Rademacher and T. S. Monteiro, *Nanoparticle arrays levitated in a cavity for
quantum sensing*, Phys. Rev. Research **8**, 033286 (2026),
[doi:10.1103/wrd3-t5cf](https://doi.org/10.1103/wrd3-t5cf).

:::{figure} guide/figures/schematics/prr8_array.png
:width: 78%
:alt: An array of tweezers along one cavity mode

$N$ tweezers along one cavity mode with phases $\Phi_n$ trapping particles at frequencies $\Omega_j$.
:::

When $N$ particles share one cavity mode with evenly spaced bare frequencies (here $2N$ motions
spaced 6.67 kHz apart about 300 kHz, $g/2\pi = 40$ kHz), the cavity reorganises the array into a
single collective bright mode (moving from 286.7 kHz at $N = 1$ to 156.9 kHz, width 90.8 kHz at
$N = 8$) plus a comb of narrow dark modes (down to 0.42 kHz). Analytic QLT methods (6) and (7)
implement the paper's closed-form spectra.

```{levisim-plot} prr8_mode_comb
:alt: Cavity heterodyne spectrum for N = 8 particles and eigenfrequency comb vs N
:fallback: guide/figures/showcase/prr8_mode_comb.png
```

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

## Linear stability as a tweezer phase is swept

Stationary spectra stay finite even when a drift-matrix eigenvalue crosses $\mathrm{Re}\,\lambda > 0$.
Sweeping the second tweezer phase $\phi_2$ in the quickstart $2\times 2$ system adds non-reciprocal
coupling $\propto \sin(\phi_2 - \phi_1)$ that destabilises one hybridised $y$ mode across
$54.40° < \phi_2 < 125.60°$ (peaking at $\mathrm{Re}\,\lambda = +2.68 \times 10^3\,\text{s}^{-1}$ at
$90°$). See [Stability](concepts/stability.md).

```{levisim-plot} stability_tweezer_phase
:alt: Drift eigenvalues and maximum growth rate vs second tweezer phase
:fallback: guide/figures/showcase/stability_tweezer_phase.png
```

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

<!-- SHOWCASE-END -->

## `levisim` in geometric algebra (`levisim.ga`)

```{image} ga/media/contact_sheet.jpg
:alt: Eleven scenes of levisim in geometric algebra
:target: ga/index.html
:width: 95%
```

`levisim.ga` (`pip install "levisim[ga]"`) restates eleven pieces of `levisim`'s physics in geometric
algebra via [numga](https://github.com/EelcoHoogendoorn/numga), in the oriented style of numga's
articles: the electromagnetic field is one bivector of spacetime and never a vector, and every
reading is a pairing of a measuring element with a carried one, with no metric (see
[`levisim/ga/README.md`](https://github.com/julianiacoponi/levisim/blob/main/levisim/ga/README.md)).

```{raw} html
<p><a href="ga/index.html"><strong>Open the interactive 11-scene Geometric Algebra page &rarr;</strong></a>
(also reachable from the seminar timetable taped to the door of every 3D web lab).</p>
```

| # | Scene | `levisim.ga` module | Reference |
|---|---|---|---|
| 1–4 | Tweezer focus, Paul trap, diamagnetic levitation, dark focus | `tweezer_focus`, `paul_trap`, `diamagnetic`, `dark_focus` | Conangla 2020, Slezak 2018, Almeida 2023 |
| 5 | Four traps, one grammar | *(unified comparison)* | — |
| 6–7 | Coherent scattering & collective array bright mode | `coherent_scattering`, `array_modes` | Pontin 2023 (*PRR* 5), Iacoponi 2026 (*PRR* 8) |
| 8–10 | Directional noise bath, optical binding, libration & rotation | `directional_noise`, `optical_binding`, `libration` | Gosling 2024 (*PRR* 6), Rieser 2022, Reisenbauer 2024, Hoang 2016 |
| 11 | Entangled by gravity | `gravity_entanglement` | Krisnanda 2020, Bose 2017, Weiss 2021 |

