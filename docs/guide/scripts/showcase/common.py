"""
Shared pieces of the README showcase scripts in this folder.

Each showcase script defines ``compute(quick=False)``, which returns a dict of arrays,
``static_figure(data)``, which draws the static figure with matplotlib in levisim's xmgrace-based
style, and ``interactive_figure(data)``, which draws the same data with Plotly for the documentation
site (``docs/_ext/levisim_plotly.py`` runs it at build time). Run a script directly to rewrite its PNG:

    python docs/guide/scripts/showcase/prr5_mode_orientations.py
"""
import sys
from pathlib import Path

from levisim.core.logger import set_console_level
from levisim.core.plotting import set_plt_rcParams_to_xmgrace_style

DOCS_DIR = Path(__file__).resolve().parents[3]
EXT_DIR = DOCS_DIR / '_ext'
if str(EXT_DIR) not in sys.path:
    sys.path.insert(0, str(EXT_DIR))

from plotly_style import (  # noqa: E402, F401
    COLOURS,
    add_log_baseline_fill,
    add_log_linear_toggle,
    add_panel_titles,
    colormap_to_plotly,
    compact_figure,
    decimate_envelope,
    panel_colorbar,
    plotly_axes_style,
    plotly_layout,
    rgb_hex,
    rgba_str,
    stacked_panels,
)

FIGURES = Path(__file__).resolve().parents[2] / 'figures' / 'showcase'
PLOT_DATA = DOCS_DIR / '_plot_data'
DOCS_URL = 'https://julianiacoponi.github.io/levisim/showcase/'


def quiet_console():
    """Console logging at ERROR: sweeps build many systems on purpose, some unstable, and their WARNINGs are expected."""
    set_console_level('ERROR')


def setup_matplotlib():
    """levisim's xmgrace-based rcParams and a non-interactive backend."""
    import matplotlib
    matplotlib.use('Agg')
    set_plt_rcParams_to_xmgrace_style()


def save(fig, name, dpi=240, folder=FIGURES):
    """
    Saves a figure into ``docs/guide/figures/showcase/<name>.png`` (or into ``folder``) and returns the path.

    The PNG is reduced to a 256-colour palette (with dithering), keeping colormaps smooth to the eye
    at roughly a third of the size of a 24-bit PNG.
    """
    import io
    from PIL import Image

    folder.mkdir(parents=True, exist_ok=True)
    path = folder / f'{name}.png'
    buffer = io.BytesIO()
    fig.savefig(buffer, dpi=dpi, format='png', bbox_inches='tight')
    buffer.seek(0)
    image = Image.open(buffer).convert('RGB')
    image.quantize(colors=256, method=Image.Quantize.MEDIANCUT, dither=Image.Dither.FLOYDSTEINBERG).save(path, optimize=True)
    return path
