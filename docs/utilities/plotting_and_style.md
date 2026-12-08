# Plotting, colours, units & helpers

`levisim` ships a small set of quality-of-life utilities in {mod}`levisim.core` and
{mod}`levisim.multiphysics.utils` so scripts and notebooks share a consistent visual style,
unit conventions, and reusable parameter presets.

## Publication & `xmgrace` plotting style

{mod}`levisim.core.plotting` configures Matplotlib with a clean, `xmgrace`-inspired style
(inward ticks on all four sides, Arial labels, Computer Modern maths, crisp black axes):

```python
import matplotlib.pyplot as plt
from levisim.core.plotting import (
    LATEX_FIG_WIDTH,
    get_latex_doc_lims,
    set_plt_rcParams_to_xmgrace_style,
)

set_plt_rcParams_to_xmgrace_style()

fig, ax = plt.subplots(figsize=(LATEX_FIG_WIDTH, 3.2))
# ... plot curves ...
ax.margins(x=0)   # run curves edge-to-edge, matching the README figures
```

- `set_plt_rcParams_to_xmgrace_style()` resets `plt.rcParams` to `levisim`'s standard look.
- `LATEX_FIG_WIDTH` (`5.5129` in) matches the thesis text width so saved figures drop into
  LaTeX without font scaling.
- `get_latex_doc_lims(...)` helps align axis limits across multi-panel thesis figures.

## Named colour palettes

{mod}`levisim.core.colours` exports named hex strings so multi-mode plots stay visually
consistent across notebooks and figures:

- **Matplotlib tab10 & primaries**: `blue`, `orange`, `green`, `red`, `light_purple`, `brown`,
  `pink`, `grey`, `dark_yellow`, `light_blue`, `purple`, plus `matplotlib_colours`,
  `RGB_colours`, and `all_colours_list`.
- **High-contrast palettes for many modes**: 16-colour (`colours_16`) and 50-colour
  (`colours_50`) palettes for mode combs and large multi-particle arrays.

```python
from levisim.core.colours import blue, orange, red, colours_16
```

## Units and physical constants

{mod}`levisim.core.units` and {mod}`levisim.core.constants` provide SI conversion factors and
CODATA constants. Multiply to convert into SI, and divide to convert out for plotting:

```python
from levisim.core.units import degrees, kHz, MHz, μm, nm, mbar, mW, μs

ω = 150 * kHz         # angular frequency: 2π × 150 × 10³ rad/s
f_kHz = ω / kHz       # back to ordinary kHz for plotting
```

```{note}
**Angular vs. linear frequency.** `Hz`, `kHz`, `MHz`, `GHz`, and `THz` in `levisim.core.units`
carry the $2\pi$ factor (for angular frequencies $\omega = 2\pi f$). Use `hertz`, `kiloHz`,
`megaHz`, `gigaHz`, and `teraHz` when a quantity is explicitly an ordinary frequency $f$.
See [Conventions](../concepts/conventions.md#units) for the full list.
```

## Ready-made presets, comparisons & animations

- **Presets ({mod}`levisim.multiphysics.utils.shelf`)**: holds `DEFAULT_gas_kwargs`,
  `DEFAULT_cavity_kwargs`, and lazily built example `MultiTrap` systems used by the quickstart,
  notebooks, and tests.
- **Method comparisons ({mod}`levisim.multiphysics.utils.comparison`)**: helpers to compare
  any pair of the seven QLT methods across spectra and noise vectors at configurable tolerances.
- **Spectral animations ({mod}`levisim.multiphysics.utils.animations`)**: `animate_spectra`
  and `animate_spectral_heatmaps` sweep a `MultiTrap` parameter and write `.mp4` (via `ffmpeg`)
  or `.gif` files to an `output/` directory. In the repository's notebooks, animations are
  guarded by a top-level `MAKE_ANIMATIONS = False` flag so default runs stay fast and produce
  static previews.
- **Wrappers & helpers ({mod}`levisim.core.wrappers`, {mod}`levisim.core.utils`)**: timing,
  caching, and array-formatting utilities shared across the package.
