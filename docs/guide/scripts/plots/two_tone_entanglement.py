"""
Interactive figure for docs/guide/two_tone_entanglement.md:
Logarithmic negativity E_N (RWA vs Floquet), Duan witness, and Bogoliubov occupancies vs drive ratio G_+/G_-.
"""
import sys
from pathlib import Path

import numpy as np

DOCS_DIR = Path(__file__).resolve().parents[3]
EXT_DIR = DOCS_DIR / '_ext'
if str(EXT_DIR) not in sys.path:
    sys.path.insert(0, str(EXT_DIR))

from plotly_style import (  # noqa: E402
    COLOURS,
    add_panel_titles,
    plotly_layout,
    rgba_str,
    stacked_panels,
)

from levisim.analysis.gaussian_states import log_negativity, optimised_duan_criterion  # noqa: E402
from levisim.core.logger import set_console_level  # noqa: E402
from levisim.multiphysics.two_tone import (  # noqa: E402
    deplano2025_multitrap,
    two_tone_rwa_steady_state,
    two_tone_steady_state,
)

NAME = 'two_tone_entanglement'


def compute(quick=False):
    set_console_level('ERROR')
    mtrap = deplano2025_multitrap(Γ_scale=1 / 3, balanced=True)
    ratios = np.linspace(0.05, 0.85, 11 if quick else 21)
    E_fl, E_rwa, duan_fl, nb1, nb2, margin = [], [], [], [], [], []
    for r in ratios:
        rf = two_tone_steady_state(mtrap, ratio=float(r), num_samples=8)
        stable_rwa, _, V_mech_rwa = two_tone_rwa_steady_state(mtrap, ratio=float(r))
        E_fl.append(float(rf.E_N))
        E_rwa.append(float(log_negativity(V_mech_rwa)) if stable_rwa else np.nan)
        duan_fl.append(float(optimised_duan_criterion(rf.mechanical_covariances[0])[0]))
        nb1.append(float(rf.bogoliubov[0]))
        nb2.append(float(rf.bogoliubov[1]))
        margin.append(float(1.0 - rf.floquet_multiplier))
    return dict(
        ratios=ratios,
        E_fl=np.array(E_fl),
        E_rwa=np.array(E_rwa),
        duan_fl=np.array(duan_fl),
        nb1=np.array(nb1),
        nb2=np.array(nb2),
        margin=np.array(margin),
    )


def interactive_figure(data):
    import plotly.graph_objects as go

    fig = stacked_panels(rows=2, row_heights=[0.52, 0.48], shared_xaxes=True)
    r = data['ratios']

    # Panel (a): Entanglement E_N (Floquet vs RWA) and Duan witness
    fig.add_trace(
        go.Scatter(
            x=r,
            y=data['E_fl'],
            name='E<sub>N</sub> (exact Floquet)',
            line=dict(color=COLOURS['blue'], width=2.4),
            fill='tozeroy',
            fillcolor=rgba_str(COLOURS['blue'], 0.14),
            hovertemplate='G₊/G₋ = %{x:.2f}<br>E<sub>N</sub> (Floquet) = %{y:.4f}<extra></extra>',
        ),
        row=1,
        col=1,
    )
    fig.add_trace(
        go.Scatter(
            x=r,
            y=data['E_rwa'],
            name='E<sub>N</sub> (RWA)',
            line=dict(color=COLOURS['purple'], width=2.0, dash='dash'),
            hovertemplate='G₊/G₋ = %{x:.2f}<br>E<sub>N</sub> (RWA) = %{y:.4f}<extra></extra>',
        ),
        row=1,
        col=1,
    )
    fig.add_trace(
        go.Scatter(
            x=r,
            y=np.maximum(0.0, 1.0 - data['duan_fl']),
            name='Duan violation 1 − Δ<sub>Duan</sub> (> 0 entangled)',
            line=dict(color=COLOURS['teal'], width=1.9, dash='dot'),
            customdata=data['duan_fl'],
            hovertemplate='G₊/G₋ = %{x:.2f}<br>Δ<sub>Duan</sub> = %{customdata:.3f} (entangled if < 1)<extra></extra>',
        ),
        row=1,
        col=1,
    )

    # Panel (b): Bogoliubov occupancies & stability margin
    fig.add_trace(
        go.Scatter(
            x=r,
            y=data['nb1'],
            name='Bogoliubov mode ⟨β₁†β₁⟩',
            line=dict(color=COLOURS['red'], width=2.0),
            hovertemplate='G₊/G₋ = %{x:.2f}<br>⟨β₁†β₁⟩ = %{y:.3f}<extra></extra>',
        ),
        row=2,
        col=1,
    )
    fig.add_trace(
        go.Scatter(
            x=r,
            y=data['nb2'],
            name='Bogoliubov mode ⟨β₂†β₂⟩',
            line=dict(color=COLOURS['orange'], width=2.0, dash='dash'),
            hovertemplate='G₊/G₋ = %{x:.2f}<br>⟨β₂†β₂⟩ = %{y:.3f}<extra></extra>',
        ),
        row=2,
        col=1,
    )
    fig.add_trace(
        go.Scatter(
            x=r,
            y=data['margin'],
            name='stability margin 1 − |μ<sub>Floquet</sub>| per drive period (> 0 stable)',
            line=dict(color='#111827', width=1.7, dash='dot'),
            meta={'ink': True},
            hovertemplate='G₊/G₋ = %{x:.2f}<br>1 − |μ<sub>Floquet</sub>| = %{y:.3f}<extra></extra>',
        ),
        row=2,
        col=1,
    )
    fig.add_hline(y=0, line_color='#334155', line_width=1.0, row=2, col=1)

    fig.update_yaxes(title_text='E<sub>N</sub> / Duan violation', row=1, col=1)
    fig.update_yaxes(title_text='⟨β†β⟩ / stability margin', row=2, col=1)
    fig.update_xaxes(title_text='drive ratio G₊ / G₋', range=[float(r[0]), float(r[-1])], row=2, col=1)
    add_panel_titles(
        fig,
        [
            '(a) Stationary entanglement E<sub>N</sub> (Floquet vs RWA) and Duan witness (Deplano et al. 2025, Γ/3)',
            '(b) Bogoliubov mode occupancies & stability margin approaching parametric threshold',
        ],
    )
    return plotly_layout(fig, height=800, legend_y=1.06)
