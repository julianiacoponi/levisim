"""
Shared pieces of the README showcase scripts in this folder

Each showcase script defines ``compute(quick=False)``, which returns a dict of arrays,
``static_figure(data)``, which draws the README figure with matplotlib in levisim's xmgrace-based
style, and ``interactive_figure(data)``, which draws the same data with Plotly for the documentation
site (docs/_ext/showcase_plotly.py runs it at build time). Run a script directly to rewrite its PNG:

    python docs/guide/scripts/showcase/prr5_mode_orientations.py
"""
from pathlib import Path

import numpy as np

from levisim.core.logger import set_console_level
from levisim.core.plotting import set_plt_rcParams_to_xmgrace_style

FIGURES = Path(__file__).resolve().parents[2] / 'figures' / 'showcase'
DOCS_URL = 'https://julianiacoponi.github.io/levisim/showcase/'

# a qualitative palette with enough saturation to read at README width, used for named curves
COLOURS = {
    'blue': '#1f4fb4',
    'purple': '#7b2d8e',
    'red': '#c0392b',
    'orange': '#e67e22',
    'teal': '#138d75',
    'grey': '#606060',
}


def quiet_console():
    """Console logging at ERROR: the sweeps build many systems on purpose, some unstable, and their WARNINGs are expected"""
    set_console_level('ERROR')


def setup_matplotlib():
    """levisim's xmgrace-based rcParams and a non-interactive backend"""
    import matplotlib
    matplotlib.use('Agg')
    set_plt_rcParams_to_xmgrace_style()


def save(fig, name, dpi=180, folder=FIGURES):
    """
    Saves a README figure into docs/guide/figures/showcase/<name>.png (or into `folder`) and returns the path

    The PNG is reduced to a 256-colour palette (with dithering), which keeps the colour maps smooth
    to the eye at a third of the size of the full-colour file.
    """
    import io
    from PIL import Image
    folder.mkdir(parents=True, exist_ok=True)
    path = folder / f'{name}.png'
    buffer = io.BytesIO()
    fig.savefig(buffer, dpi=dpi, format='png')
    buffer.seek(0)
    image = Image.open(buffer).convert('RGB')
    image.quantize(colors=256, method=Image.Quantize.MEDIANCUT, dither=Image.Dither.FLOYDSTEINBERG).save(path, optimize=True)
    return path


def rgb_hex(rgba):
    """'#rrggbb' of a matplotlib RGBA tuple (for passing colormap colours to Plotly)"""
    return '#' + ''.join(f'{int(round(255 * c)):02x}' for c in rgba[:3])


def colormap_to_plotly(name, n=11):
    """A Plotly colorscale sampled from a matplotlib colormap, so both figures use the same colours"""
    import matplotlib
    cmap = matplotlib.colormaps[name]
    return [[float(x), rgb_hex(cmap(x))] for x in np.linspace(0, 1, n)]


def plotly_axes_style():
    """Plotly axis settings that echo the xmgrace style: a closed black frame, ticks inside"""
    return dict(
        showline=True, linecolor='black', linewidth=1.5, mirror='ticks',
        ticks='inside', ticklen=7, tickwidth=1.2, tickcolor='black',
        showgrid=False, zeroline=False,
    )


def stacked_panels(rows=2, row_heights=None, shared_xaxes=False, vertical_spacing=0.17):
    """
    Panels one above the other, each the full width of the page

    The documentation column is about 740 px wide (and a phone's is half that), which is too narrow
    for two panels side by side: the right panel's axis title lands on the left panel, and a legend
    or colour bar has nowhere to go. Stacked, every panel has room for its own axis titles, and the
    right margin is free for `panel_colorbar`.
    """
    from plotly.subplots import make_subplots
    return make_subplots(rows=rows, cols=1, row_heights=row_heights, shared_xaxes=shared_xaxes,
                         vertical_spacing=0.06 if shared_xaxes else vertical_spacing)


def panel_colorbar(fig, title, row=None, **kwargs):
    """
    Settings of a colour bar in the right margin, as tall as the panel in `row` (or as the whole
    figure when `row` is None) and with its title running along it, so that it overlaps nothing
    """
    if row is None:
        bottom, top = 0.0, 1.0
    else:
        bottom, top = fig.layout['yaxis' if row == 1 else f'yaxis{row}'].domain
    return dict(title=dict(text=title, side='right'), x=1.02, xanchor='left', y=(bottom + top) / 2, yanchor='middle',
                len=top - bottom, lenmode='fraction', thickness=14, outlinewidth=0, **kwargs)


def plotly_layout(fig, height=480, legend_title=None):
    """
    Common Plotly layout: white background, Arial, and a horizontal legend above the panels (it
    wraps onto as many lines as it needs, and Plotly grows the top margin to hold it)
    """
    fig.update_layout(
        template='simple_white', height=height, font=dict(family='Arial, Helvetica, sans-serif', size=14, color='black'),
        margin=dict(l=20, r=20, t=30, b=20), hovermode='closest',
        legend=dict(orientation='h', x=0, xanchor='left', y=1.02, yanchor='bottom', bgcolor='rgba(255,255,255,0)',
                    borderwidth=0, font=dict(size=12), tracegroupgap=2,
                    title=dict(text=legend_title, side='top') if legend_title else None),
    )
    if any(trace.showlegend is not False and trace.type == 'scatter' for trace in fig.data):
        # Plotly's toolbar appears on hover in the top right corner, where the legend's last column
        # is: stand it on end in the right margin instead
        fig.update_layout(modebar=dict(orientation='v'), margin=dict(r=48))
    # automargin reserves the room each axis needs for its tick labels and title
    fig.update_xaxes(automargin=True, title_standoff=8, **plotly_axes_style())
    fig.update_yaxes(automargin=True, title_standoff=8, **plotly_axes_style())
    return fig
