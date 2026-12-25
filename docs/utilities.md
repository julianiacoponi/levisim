# Utilities: plotting, units, presets & logging

## Plotting style & colour palettes

{mod}`levisim.core.plotting` configures Matplotlib in a publication `xmgrace` style (inward ticks,
Arial labels, Computer Modern maths) with LaTeX figure widths (`LATEX_FIG_WIDTH = 5.5129` in):

```python
import matplotlib.pyplot as plt
from levisim.core.plotting import LATEX_FIG_WIDTH, set_plt_rcParams_to_xmgrace_style
from levisim.core.colours import blue, orange, red, distinct_16_colours_list, colours_50

set_plt_rcParams_to_xmgrace_style()
fig, ax = plt.subplots(figsize=(LATEX_FIG_WIDTH, 3.2))
ax.margins(x=0)
```

For a dark editor or notebook theme, `set_plt_rcParams_to_dark_style()` keeps the same fonts,
ticks and sizes on a near-black background (`DARK_BACKGROUND`). Lines cycle through the colours of the labs' six
robots (`DARK_LINE_COLOURS`), and images default to the `levisim_cavity` colour map, which runs
from the background through cerulean and violet to vermilion (`'levisim_cavity_r'` reverses it).
`set_plt_rcParams_to_xmgrace_style()` switches back.

{mod}`levisim.core.colours` exports named hex strings (`blue`, `orange`, `green`, `red`,
`light_purple`, `brown`, `pink`, `grey`, `dark_yellow`, `light_blue`, `purple`) plus
`distinct_16_colours_list` and `colours_50` for multi-particle mode combs.

## Units, constants, presets & animations

- **Units & constants ({mod}`levisim.core.units`, {mod}`levisim.core.constants`):** multiply into
  SI and divide back out for plotting (`ω = 150 * kHz`, `f_kHz = ω / kHz`). `Hz`/`kHz`/`MHz`/`GHz`
  include the $2\pi$ angular factor; use `hertz`/`kiloHz`/`megaHz` for ordinary frequency $f$
  ([Conventions](concepts/conventions.md#units)).
- **Presets ({mod}`levisim.multiphysics.utils.shelf`):** holds `DEFAULT_gas_kwargs`,
  `DEFAULT_cavity_kwargs`, and lazily built `MultiTrap` fixtures (`FORTRAN_8x2`, etc.).
- **Spectral animations ({mod}`levisim.multiphysics.utils.animations`):** `animate_spectra` sweeps a
  `MultiTrap` parameter, as slices or as heat maps (`animation_type`), to `.gif` or `.mp4`; `display_gif`
  shows it in a notebook.
- **Timing & signals ({mod}`levisim.core.wrappers`, {mod}`levisim.core.utils`):** timing
  decorators; pickling, time arrays and band-pass filtering.

## Logging

Conditions you should act on (a linearly unstable system, $\mathrm{Re}\,\lambda > 0$; a simulation
that diverged; non-finite spectra; a model used outside its validity, such as the point-dipole limit;
a clipped negative noise covariance; ignored or unknown arguments) are issued as a
{class}`~levisim.core.warnings.LevisimWarning` through Python's {mod}`warnings` module. They are
shown by default, and can be filtered or turned into errors like any other warning:

```python
import warnings
from levisim import LevisimWarning

warnings.filterwarnings('ignore', category=LevisimWarning)   # silence them
warnings.filterwarnings('error', category=LevisimWarning)    # or raise them
```

In tests, check for one with `pytest.warns(LevisimWarning, match=...)`.

Diagnostics go through [loguru](https://loguru.readthedocs.io) via a single shared logger
(`from levisim.core.logger import logger, set_console_level`). Importing `levisim` keeps the
logger silent: nothing is printed and no log file is written until you opt in, with
{func}`~levisim.core.logger.configure_logging`, `set_console_level(...)`, or the environment
variables below (set before import).

| Sink | Default | Controls |
|---|---|---|
| Console (`stderr`) | off | `LEVISIM_LOG_LEVEL` (`TRACE`/`DEBUG`/`INFO`/`WARNING`/`ERROR`/`OFF`), `set_console_level(...)` or `configure_logging(level=...)` |
| JSON-lines file | off | `LEVISIM_LOG_FILE=1` or `configure_logging(file=True)` (`DEBUG` and above at `$LEVISIM_LOG_DIR/levisim.jsonl`, default `~/.levisim/logs/`, 10 MB rotation, 5 files kept), {func}`~levisim.core.logger.current_log_file` |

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
| `WARNING` | Not used by `levisim` itself: such conditions are `LevisimWarning`s (above) |
| `ERROR` | Failure logged immediately before raising |

Inspect the JSON-lines log with `jq`:

```sh
# after configure_logging(file=True), or with LEVISIM_LOG_FILE=1
tail -f ~/.levisim/logs/levisim.jsonl | jq -r '"\(.timestamp) \(.level) \(.name):\(.line) \(.message)"'
```

(`print()` is reserved for documented output such as `.info` properties and `verbose=True` reports.)
