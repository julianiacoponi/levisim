"""
Matplotlib styles (inspired by xmgrace, in light and dark) and figure-size helpers for thesis-ready plots
"""

__all__ = [
    'LATEX_FIG_WIDTH',
    'DARK_BACKGROUND',
    'DARK_LINE_COLOURS',
    'DARK_CMAP_NAME',
    'set_plt_rcParams_to_xmgrace_style',
    'set_plt_rcParams_to_dark_style',
    'get_latex_doc_lims',
]

# match the width (inches) of my thesis document
# latex commands to find out the values are:
# textwidth in cm: \printinunitsof{cm}\prntlen{\textwidth}
# LATEX_FIG_WIDTH = 13.998 # centimetres
# textwidth in in: \printinunitsof{in}\prntlen{\textwidth}
LATEX_FIG_WIDTH = 5.5129 # inches

# the dark style: the web labs' background, and the colours of the labs' six robots
# (Ali, Freida, Nyx, Anti & Stokes, Quentin, Magnus) as the line cycle
DARK_BACKGROUND = '#0b1018'
DARK_INK = '#dfe6f0'
DARK_LINE_COLOURS = ['#f2b705', '#ff7a1a', '#ff4d6d', '#b04dff', '#38e1ff', '#3dff7a']
# the dark style's default colour map: from the background through cerulean and violet to vermilion,
# the colours of the design-philosophy diagram
DARK_CMAP_NAME = 'levisim_cavity'
_DARK_CMAP_COLOURS = ['#0b1220', '#173f8a', '#4da6ff', '#c3a6ff', '#ff6a4d', '#ffe3d9']


# https://matplotlib.org/stable/users/explain/customizing.html
def set_plt_rcParams_to_xmgrace_style():
    """
    Resets matplotlib plotting to a style inspired by xmgrace
    """
    import matplotlib.pyplot as plt

    plt.style.use('default')

    # custom styling to match xmgrace
    plt.rcParams.update({
        # https://matplotlib.org/stable/users/explain/axes/constrainedlayout_guide.html
        # 'figure.constrained_layout.use': True,

        # https://matplotlib.org/stable/users/explain/text/usetex.html
        # NOTE: do not use the below (which sets *all* text to use TeX font)
        # 'text.usetex': True,

        # Instead, define the separate `mathtext.fontset`
        # https://matplotlib.org/stable/gallery/text_labels_and_annotations/usetex_baseline_test.html#sphx-glr-gallery-text-labels-and-annotations-usetex-baseline-test-py
        # https://matplotlib.org/stable/gallery/text_labels_and_annotations/mathtext_fontfamily_example.html
        'mathtext.fontset': 'cm',
        'font.family': 'sans-serif',
        'font.sans-serif': ['Arial', 'Helvetica', 'Liberation Sans', 'DejaVu Sans'],    # Arial where installed
        'font.weight': 'normal',

        'axes.linewidth': 1.5,
        'axes.edgecolor': 'black',
        'axes.labelcolor': 'black',

        'axes.spines.right': True,

        'xtick.top': True,

        'ytick.left': True,
        'ytick.right': True,
        'ytick.minor.left': True,
        'ytick.minor.right': True,

        'xtick.labelsize': 12,
        'ytick.labelsize': 12,

        'xtick.color': 'black',
        'ytick.color': 'black',

        'xtick.direction': 'in',
        'ytick.direction': 'in',

        'xtick.major.size': 8,
        'ytick.major.size': 8,

        'xtick.minor.size': 4,
        'ytick.minor.size': 4,

        'lines.linewidth': 1,
        'lines.markersize': 8,

        'figure.facecolor': 'white',
        'savefig.facecolor': 'white',

        'animation.embed_limit': 2**128,
    })


def _register_dark_cmap():
    """Register 'levisim_cavity' (and its reverse) with matplotlib once, and return the name"""
    import matplotlib
    from matplotlib.colors import LinearSegmentedColormap

    if DARK_CMAP_NAME not in matplotlib.colormaps:
        cmap = LinearSegmentedColormap.from_list(DARK_CMAP_NAME, _DARK_CMAP_COLOURS)
        matplotlib.colormaps.register(cmap)
        matplotlib.colormaps.register(cmap.reversed())
    return DARK_CMAP_NAME


def set_plt_rcParams_to_dark_style():
    """
    The xmgrace style on a dark background, for people who code in a dark editor or notebook theme.

    Lines cycle through the colours of the web labs' six robots; images and meshes default to the
    'levisim_cavity' colour map (also usable by name, e.g. ``cmap='levisim_cavity_r'``). Fonts (Arial
    first), ticks and sizes are those of :func:`set_plt_rcParams_to_xmgrace_style`, which switches back.
    """
    import matplotlib.pyplot as plt

    set_plt_rcParams_to_xmgrace_style()
    plt.rcParams.update({
        'figure.facecolor': DARK_BACKGROUND,
        'savefig.facecolor': DARK_BACKGROUND,
        'axes.facecolor': DARK_BACKGROUND,
        'axes.edgecolor': DARK_INK,
        'axes.labelcolor': DARK_INK,
        'text.color': DARK_INK,
        'xtick.color': DARK_INK,
        'ytick.color': DARK_INK,
        'grid.color': '#2a3546',
        'legend.facecolor': DARK_BACKGROUND,
        'legend.edgecolor': DARK_INK,
        'axes.prop_cycle': plt.cycler(color=DARK_LINE_COLOURS),
        'image.cmap': _register_dark_cmap(),
        'lines.linewidth': 1.5,
    })


def get_latex_doc_lims(
    scale_factor,
    order_of_magnitude,
    doc_width_inches=LATEX_FIG_WIDTH,
    doc_height_inches=3.0,
):
    """
    Get limits that allow for equal scaling (i.e. a circle looks like a circle)
    but with the desired aspect ratio for latex documents
    """
    sf, e10 = scale_factor, order_of_magnitude
    dwi, dhi = doc_width_inches, doc_height_inches
    xlims = -(sf * dwi) * e10, (sf * dwi) * e10
    ylims = -(sf * dhi) * e10, (sf * dhi) * e10
    return xlims, ylims
