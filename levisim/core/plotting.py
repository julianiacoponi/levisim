"""
Matplotlib style (inspired by xmgrace) and figure-size helpers for thesis-ready plots
"""

__all__ = [
    'LATEX_FIG_WIDTH',
    'set_plt_rcParams_to_xmgrace_style',
    'get_latex_doc_lims',
]

# match the width (inches) of my thesis document
# latex commands to find out the values are:
# textwidth in cm: \printinunitsof{cm}\prntlen{\textwidth}
# LATEX_FIG_WIDTH = 13.998 # centimetres
# textwidth in in: \printinunitsof{in}\prntlen{\textwidth}
LATEX_FIG_WIDTH = 5.5129 # inches


# https://matplotlib.org/stable/users/explain/customizing.html
def set_plt_rcParams_to_xmgrace_style(dpi=180, *, constrained_layout=False):
    """
    Resets matplotlib plotting to a crisp HiDPI style inspired by xmgrace.

    Args:
        dpi: Default figure and savefig resolution in dots per inch (default 180).
        constrained_layout: If True, enable matplotlib's constrained layout engine
            globally (default False for backward compatibility with notebooks calling
            ``tight_layout()`` or ``subplots_adjust()``).
    """
    import matplotlib.pyplot as plt

    plt.style.use('default')

    # custom styling to match xmgrace with crisp HiDPI defaults and clean visual hierarchy
    plt.rcParams.update({
        # Resolution (crisp HiDPI/Retina in Jupyter, GitHub & Sphinx)
        'figure.dpi': dpi,
        'savefig.dpi': dpi,
        'savefig.bbox': 'tight',
        'savefig.pad_inches': 0.08,
        'figure.constrained_layout.use': constrained_layout,

        # Typography: proper visual hierarchy (title >= label > ticks >= legend)
        # NOTE: do not set 'text.usetex': True; instead use separate 'mathtext.fontset'.
        'mathtext.fontset': 'cm',
        'font.family': 'sans-serif',
        'font.sans-serif': ['Arial', 'Helvetica', 'Liberation Sans', 'DejaVu Sans'],    # Arial where installed
        'font.weight': 'normal',
        'font.size': 10.5,
        'axes.titlesize': 12.0,
        'axes.titlepad': 8.0,
        'axes.labelsize': 11.0,
        'axes.labelpad': 5.0,
        'xtick.labelsize': 10.0,
        'ytick.labelsize': 10.0,
        'legend.fontsize': 9.0,
        'legend.title_fontsize': 9.5,
        'legend.frameon': True,
        'legend.framealpha': 0.90,
        'legend.facecolor': 'white',
        'legend.edgecolor': '0.82',
        'legend.borderaxespad': 0.65,

        # Spines & ticks (balanced xmgrace look without stabbing legends)
        'axes.linewidth': 1.25,
        'axes.edgecolor': 'black',
        'axes.labelcolor': 'black',
        'axes.spines.right': True,

        'xtick.top': True,
        'xtick.bottom': True,
        'ytick.left': True,
        'ytick.right': True,
        'xtick.minor.top': True,
        'xtick.minor.bottom': True,
        'ytick.minor.left': True,
        'ytick.minor.right': True,

        'xtick.color': 'black',
        'ytick.color': 'black',

        'xtick.direction': 'in',
        'ytick.direction': 'in',

        'xtick.major.size': 5.5,
        'ytick.major.size': 5.5,
        'xtick.minor.size': 3.0,
        'ytick.minor.size': 3.0,

        'xtick.major.width': 1.1,
        'ytick.major.width': 1.1,
        'xtick.minor.width': 0.8,
        'ytick.minor.width': 0.8,

        'xtick.major.pad': 4.5,
        'ytick.major.pad': 4.5,

        # Curves & subtle grid
        'lines.linewidth': 1.6,
        'lines.markersize': 6.0,
        'grid.color': '0.85',
        'grid.linestyle': ':',
        'grid.linewidth': 0.7,
        'grid.alpha': 0.7,

        # Canvas & animation
        'figure.facecolor': 'white',
        'savefig.facecolor': 'white',
        'animation.embed_limit': 2**128,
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
