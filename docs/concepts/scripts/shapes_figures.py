"""
Figure of docs/concepts/particles_and_materials.md: exact Mie theory against the dipole model.

    python docs/concepts/scripts/shapes_figures.py

Writes docs/concepts/figures/mie_vs_dipole.png and updates docs/_plot_data/mie_vs_dipole.npz
(requires optional backend: pip install "levisim[mie]").
"""
import sys
from pathlib import Path

import numpy as np

DOCS_DIR = Path(__file__).resolve().parents[2]
EXT_DIR = DOCS_DIR / '_ext'
PLOT_DATA = DOCS_DIR / '_plot_data'
if str(EXT_DIR) not in sys.path:
    sys.path.insert(0, str(EXT_DIR))

from plotly_style import (  # noqa: E402
    COLOURS,
    add_log_linear_toggle,
    add_panel_titles,
    plotly_layout,
    stacked_panels,
)

from levisim.core.units import nm  # noqa: E402
from levisim.physics.bead import Bead  # noqa: E402

FIGURES = Path(__file__).resolve().parents[1] / 'figures'
NAME = 'mie_vs_dipole'
CACHE_FILE = PLOT_DATA / f'{NAME}.npz'


def compute(quick=False, use_cache=True):
    """Compute (or load cached) Mie vs dipole comparison across r = 10..1500 nm."""
    if not quick and use_cache and CACHE_FILE.is_file():
        z = np.load(CACHE_FILE)
        return {k: z[k] for k in z.files}
    # levisim.physics.mie imports miepython only when called, so check for it here: without the
    # `mie` extra the cached curves are used, and with no cache the import error is raised as usual
    import importlib.util
    if importlib.util.find_spec('miepython') is None and CACHE_FILE.is_file():
        z = np.load(CACHE_FILE)
        return {k: z[k] for k in z.files}
    from levisim.physics.mie import compare_with_dipole
    from levisim.physics.particle import Sphere

    radii = np.geomspace(10, 1500, 60 if quick else 300) * nm
    comps = [compare_with_dipole(Sphere(r=r)) for r in radii]
    # Guard against miepython 3.3+ sign-convention change on a_1 in the Rayleigh limit (r -> 0 must have ratio -> +1).
    sign = -1.0 if comps[0].polarisability_ratio < 0 else 1.0
    return dict(
        radii_nm=radii / nm,
        kr=np.array([c.x for c in comps]),
        pol_err=np.array([abs(sign * c.polarisability_ratio - 1.0) for c in comps]),
        sca_err=np.array([abs(c.scattering_ratio - 1.0) for c in comps]),
        multipole_fraction=np.array([c.multipole_fraction for c in comps]),
    )


def save_cache(data):
    PLOT_DATA.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(CACHE_FILE, **data)


def static_figure(data):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    from levisim.core.plotting import set_plt_rcParams_to_xmgrace_style

    set_plt_rcParams_to_xmgrace_style()
    r_nm = data['radii_nm']
    marks = [(Bead().r / nm, '60.1 nm'), (300.0, '300 nm'), (1000.0, '1 μm')]

    fig, axes = plt.subplots(1, 2, figsize=(10.5, 4.2))
    ax = axes[0]
    ax.loglog(r_nm, data['pol_err'], color=COLOURS['blue'], label=r'$|\mathrm{Re}\,\alpha_\mathrm{dip}/\mathrm{Re}\,\alpha_\mathrm{Mie} - 1|$')
    ax.loglog(r_nm, data['sca_err'], '--', color=COLOURS['red'], label=r'$|\sigma_\mathrm{sca,dip}/\sigma_\mathrm{sca,Mie} - 1|$')
    ax.set_xlabel('sphere radius $r$ [nm]')
    ax.set_ylabel('relative difference')
    ax.legend(frameon=False, loc='lower right')

    ax = axes[1]
    ax.loglog(r_nm, data['multipole_fraction'], color=COLOURS['teal'])
    ax.set_xlabel('sphere radius $r$ [nm]')
    ax.set_ylabel(r'fraction of $\sigma_\mathrm{sca}$ outside $a_1$')

    for ax in axes:
        for r_val, txt in marks:
            ax.axvline(r_val, color='0.6', lw=1, ls=':')
            ax.text(r_val * 1.06, 0.96, txt, transform=ax.get_xaxis_transform(),
                    ha='left', va='top', fontsize=8.5, color='0.35', rotation=90)
    fig.tight_layout()
    return fig


def interactive_figure(data):
    import plotly.graph_objects as go

    r_nm = data['radii_nm']
    kr = data['kr']
    fig = stacked_panels(rows=2, row_heights=[0.52, 0.48], shared_xaxes=True)

    fig.add_trace(
        go.Scatter(
            x=r_nm,
            y=data['pol_err'],
            name='|Re α<sub>dip</sub> / Re α<sub>Mie</sub> − 1|',
            line=dict(color=COLOURS['blue'], width=2.0),
            customdata=kr,
            hovertemplate='r = %{x:.1f} nm (kr = %{customdata:.3f})<br>|Δ Re α / Re α| = %{y:.3e}<extra></extra>',
        ),
        row=1,
        col=1,
    )
    fig.add_trace(
        go.Scatter(
            x=r_nm,
            y=data['sca_err'],
            name='|σ<sub>sca,dip</sub> / σ<sub>sca,Mie</sub> − 1|',
            line=dict(color=COLOURS['red'], width=2.0, dash='dash'),
            customdata=kr,
            hovertemplate='r = %{x:.1f} nm (kr = %{customdata:.3f})<br>|Δ σ<sub>sca</sub> / σ<sub>sca</sub>| = %{y:.3e}<extra></extra>',
        ),
        row=1,
        col=1,
    )

    fig.add_trace(
        go.Scatter(
            x=r_nm,
            y=data['multipole_fraction'],
            name='higher-multipole fraction (outside a₁)',
            line=dict(color=COLOURS['teal'], width=2.2),
            customdata=kr,
            hovertemplate='r = %{x:.1f} nm (kr = %{customdata:.3f})<br>multipole fraction = %{y:.3e}<extra></extra>',
        ),
        row=2,
        col=1,
    )

    marks = [(float(Bead().r / nm), '60.1 nm (default)'), (300.0, '300 nm'), (1000.0, '1 μm')]
    for r_val, txt in marks:
        for row in (1, 2):
            fig.add_vline(x=r_val, line_color=COLOURS['grey'], line_width=1.0, line_dash='dot', row=row, col=1)
        fig.add_annotation(
            text=txt,
            xref='x',
            yref='y domain',
            x=float(np.log10(r_val)),
            y=0.98,
            xanchor='left',
            yanchor='top',
            showarrow=False,
            font=dict(size=10.5, color=COLOURS['grey']),
            bgcolor='rgba(255,255,255,0.84)',
        )

    fig.update_xaxes(type='log', row=1, col=1)
    fig.update_xaxes(type='log', title_text='sphere radius r (nm)', row=2, col=1)
    fig.update_yaxes(type='log', title_text='relative difference', row=1, col=1)
    fig.update_yaxes(type='log', title_text='fraction of σ<sub>sca</sub> outside a₁', row=2, col=1)
    add_panel_titles(fig, ['(a) Relative error of the dipole approximation vs exact Mie theory (λ = 1064 nm)', '(b) Fraction of scattering cross-section carried by higher multipoles'])
    add_log_linear_toggle(fig, rows=(1, 2))
    return plotly_layout(fig, height=780, legend_y=1.05)


if __name__ == '__main__':
    import matplotlib.pyplot as plt
    from levisim.physics.mie import compare_with_dipole
    from levisim.physics.particle import Sphere

    data = compute(use_cache=False)
    save_cache(data)
    for r in (Bead().r, 300 * nm, 1000 * nm):
        c = compare_with_dipole(Sphere(r=r))
        print(f'RESULT r = {r / nm:.1f} nm, kr = {c.x:.3f}: Re α_dipole/Re α_Mie - 1 = {c.polarisability_ratio - 1:+.3e}, '
              f'σ_sca dipole/Mie - 1 = {c.scattering_ratio - 1:+.3e}, scattering outside a₁ = {c.multipole_fraction:.3e}')
    fig = static_figure(data)
    FIGURES.mkdir(parents=True, exist_ok=True)
    out = FIGURES / f'{NAME}.png'
    fig.savefig(out, dpi=240, bbox_inches='tight')
    plt.close(fig)
    print('wrote', out, 'and', CACHE_FILE)
