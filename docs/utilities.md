# Utilities: plotting, units, presets & logging

## Plotting style & colour palettes

{mod}`levisim.core.plotting` configures Matplotlib in a publication `xmgrace` style (inward ticks,
Arial labels, Computer Modern maths) with LaTeX figure widths (`LATEX_FIG_WIDTH = 5.5129` in):

```python
import matplotlib.pyplot as plt
from levisim.core.plotting import LATEX_FIG_WIDTH, set_plt_rcParams_to_xmgrace_style
from levisim.core.colours import blue, orange, red, colours_16, colours_50

set_plt_rcParams_to_xmgrace_style()
fig, ax = plt.subplots(figsize=(LATEX_FIG_WIDTH, 3.2))
ax.margins(x=0)
```

{mod}`levisim.core.colours` exports named hex strings (`blue`, `orange`, `green`, `red`,
`light_purple`, `brown`, `pink`, `grey`, `dark_yellow`, `light_blue`, `purple`) plus `colours_16`
and `colours_50` for multi-particle mode combs.

## Units, constants, presets & animations

- **Units & constants ({mod}`levisim.core.units`, {mod}`levisim.core.constants`):** multiply into
  SI and divide back out for plotting (`ω = 150 * kHz`, `f_kHz = ω / kHz`). `Hz`/`kHz`/`MHz`/`GHz`
  include the $2\pi$ angular factor; use `hertz`/`kiloHz`/`megaHz` for ordinary frequency $f$
  ([Conventions](concepts/conventions.md#units)).
- **Presets ({mod}`levisim.multiphysics.utils.shelf`):** holds `DEFAULT_gas_kwargs`,
  `DEFAULT_cavity_kwargs`, and lazily built `MultiTrap` fixtures (`FORTRAN_8x2`, etc.).
- **Spectral animations ({mod}`levisim.multiphysics.utils.animations`):** `animate_spectra` and
  `animate_spectral_heatmaps` sweep a `MultiTrap` parameter to `.gif` or `.mp4`.
- **Timing & formatting ({mod}`levisim.core.wrappers`, {mod}`levisim.core.utils`):** timing
  decorators and array-formatting helpers.

## Logging

`levisim` logs through [loguru](https://loguru.readthedocs.io) via a single shared logger
(`from levisim.core.logger import logger, set_console_level`). By default the console prints
`WARNING` and above so notebooks stay quiet, while a rotated JSON-lines log file captures `DEBUG`
and above at `~/.levisim/logs/levisim.jsonl` (10 MB rotation, 5 files kept).

| Sink | Default level | Controls |
|---|---|---|
| Console (`stderr`) | `WARNING` | `LEVISIM_LOG_LEVEL` (`TRACE`/`DEBUG`/`INFO`/`WARNING`/`ERROR`/`OFF`) or `set_console_level(...)` |
| JSON-lines file | `DEBUG` | `LEVISIM_LOG_DIR`, `LEVISIM_LOG_FILE=0` (off), {func}`~levisim.core.logger.current_log_file` |

Adjust console verbosity at runtime from Python or a notebook:

```python
from levisim.core.logger import set_console_level

set_console_level('INFO')    # setup & progress milestones
set_console_level('DEBUG')   # intermediate values, matrix shapes, chosen branches
set_console_level(None)      # silence console (file sink unaffected)
```

| Level | Meaning in `levisim` |
|---|---|
| `TRACE` | Per-frequency or inner-loop detail (e.g. `rk_loop_debug=True`) |
| `DEBUG` | Matrix shapes, branch selection, parameter summaries (`info_str`), timings |
| `INFO` | Setup and progress milestones (`MultiTrap` built, spectrum or simulation started/finished) |
| `SUCCESS` | Requested check or comparison passed |
| `WARNING` | Linear instability ($\mathrm{Re}\,\lambda > 0$), ill-conditioning, fallbacks, non-finite values |
| `ERROR` | Failure logged immediately before raising |

Inspect the JSON-lines log with `jq`:

```sh
tail -f ~/.levisim/logs/levisim.jsonl | jq -r '"\(.timestamp) \(.level) \(.name):\(.line) \(.message)"'
```

(`print()` is reserved for documented output such as `.info` properties and `verbose=True` reports.)
