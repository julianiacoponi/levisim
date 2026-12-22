"""
Interactive figure for docs/concepts/static_cavity_shifts.md:
Static frequency shifts δΩ_{x,y,z}/2π and nonlinear equilibrium displacements r_eq(Φ) across Φ ∈ [0, π/2].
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
    stacked_panels,
)

from levisim.core.logger import set_console_level  # noqa: E402
from levisim.core.units import kHz, nm  # noqa: E402
from levisim.multiphysics.multitrap import MultiTrap  # noqa: E402
from levisim.multiphysics.utils.shelf import DEFAULT_cavity_kwargs, DEFAULT_gas_kwargs  # noqa: E402
from levisim.physics.bead import Bead  # noqa: E402
from levisim.simulation.nonlinear_cavity import NonlinearCavityModel  # noqa: E402

NAME = 'static_cavity_shifts'


def compute(quick=False):
    set_console_level('ERROR')
    n_pts = 16 if quick else 46
    Φ_pi = np.linspace(0.0, 0.5, n_pts)
    dΩ_tot = np.zeros((n_pts, 3))
    dΩ_cs = np.zeros((n_pts, 3))
    r_eq_nm = np.zeros((n_pts, 3))

    mt_bare = MultiTrap(
        num_traps=1,
        Cartesian_axes_per_trap=3,
        gas_kwargs=DEFAULT_gas_kwargs,
        cavity_kwargs=DEFAULT_cavity_kwargs,
        beads=[Bead(Φ=0.5 * np.pi)],
        ω_range=np.array([150 * kHz]),
    )
    Ω_bare = np.array([mt_bare.dimensions[f'{ax}1'].Ω for ax in 'xyz'])

    for i, phi_frac in enumerate(Φ_pi):
        Φ = float(phi_frac * np.pi)
        mt_full = MultiTrap(
            num_traps=1,
            Cartesian_axes_per_trap=3,
            gas_kwargs=DEFAULT_gas_kwargs,
            cavity_kwargs=DEFAULT_cavity_kwargs,
            beads=[Bead(Φ=Φ)],
            ω_range=np.array([150 * kHz]),
        )
        mt_nodisp = MultiTrap(
            num_traps=1,
            Cartesian_axes_per_trap=3,
            gas_kwargs=DEFAULT_gas_kwargs,
            cavity_kwargs=DEFAULT_cavity_kwargs,
            beads=[Bead(Φ=Φ)],
            cavity_dispersive_coupling=False,
            ω_range=np.array([150 * kHz]),
        )
        Ω_full = np.array([mt_full.dimensions[f'{ax}1'].Ω for ax in 'xyz'])
        Ω_cs = np.array([mt_nodisp.dimensions[f'{ax}1'].Ω for ax in 'xyz'])
        dΩ_tot[i] = (Ω_full - Ω_bare) / kHz
        dΩ_cs[i] = (Ω_cs - Ω_bare) / kHz
        nl = NonlinearCavityModel(mt_full)
        r_eq_nm[i] = nl.r_eq[0] / nm

    return dict(Φ_pi=Φ_pi, dΩ_tot=dΩ_tot, dΩ_cs=dΩ_cs, r_eq_nm=r_eq_nm)


def interactive_figure(data):
    import plotly.graph_objects as go

    fig = stacked_panels(rows=2, row_heights=[0.5, 0.5], shared_xaxes=True)
    Φ = data['Φ_pi']
    axes_spec = [('x', COLOURS['blue'], 0), ('y', COLOURS['red'], 1), ('z', COLOURS['teal'], 2)]

    for ax, col, idx in axes_spec:
        fig.add_trace(
            go.Scatter(
                x=Φ,
                y=data['dΩ_tot'][:, idx],
                name=f'δΩ<sub>{ax}</sub>/2π (full static)',
                legendgroup=ax,
                line=dict(color=col, width=2.2),
                hovertemplate=f'Φ = %{{x:.3f}}π<br>δΩ<sub>{ax}</sub>/2π = %{{y:+.3f}} kHz<extra></extra>',
            ),
            row=1,
            col=1,
        )
        fig.add_trace(
            go.Scatter(
                x=Φ,
                y=data['dΩ_cs'][:, idx],
                name=f'δΩ<sub>{ax}</sub>/2π (no U_cav)',
                legendgroup=ax,
                showlegend=False,
                line=dict(color=col, width=1.4, dash='dot'),
                hovertemplate=f'Φ = %{{x:.3f}}π<br>δΩ<sub>{ax}</sub>/2π (no disp.) = %{{y:+.3f}} kHz<extra></extra>',
            ),
            row=1,
            col=1,
        )
        fig.add_trace(
            go.Scatter(
                x=Φ,
                y=data['r_eq_nm'][:, idx],
                name=f'r<sub>eq,{ax}</sub>',
                legendgroup=ax,
                showlegend=False,
                line=dict(color=col, width=2.2),
                hovertemplate=f'Φ = %{{x:.3f}}π<br>{ax}<sub>eq</sub> = %{{y:+.2f}} nm<extra></extra>',
            ),
            row=2,
            col=1,
        )

    fig.add_hline(y=0, line_color='#334155', line_width=1.0, row=1, col=1)
    fig.add_hline(y=0, line_color='#334155', line_width=1.0, row=2, col=1)
    fig.add_vline(x=0.25, line_color=COLOURS['grey'], line_width=1.1, line_dash='dash', row=1, col=1)
    fig.add_vline(x=0.25, line_color=COLOURS['grey'], line_width=1.1, line_dash='dash', row=2, col=1)

    idx_q = int(np.argmin(np.abs(Φ - 0.25)))
    z_q = float(data['r_eq_nm'][idx_q, 2])
    fig.add_annotation(
        text=f'Φ = π/4: z<sub>eq</sub> = {z_q:+.1f} nm',
        x=0.25,
        y=z_q,
        ax=55,
        ay=-22,
        xref='x2',
        yref='y2',
        showarrow=True,
        arrowhead=2,
        arrowcolor='#111827',
        font=dict(size=11),
        bgcolor='rgba(255,255,255,0.84)',
    )

    fig.update_yaxes(title_text='static shift δΩ/2π (kHz)', row=1, col=1)
    fig.update_yaxes(title_text='equilibrium r<sub>eq</sub> (nm)', row=2, col=1)
    fig.update_xaxes(title_text='standing-wave phase Φ / π (0 = antinode, 0.5 = node)', range=[0.0, 0.5], row=2, col=1)
    add_panel_titles(
        fig,
        [
            '(a) Static cavity frequency shifts δΩ/2π (solid: full, dotted: without dispersive pull)',
            '(b) True static equilibrium displacement r<sub>eq</sub>(Φ) from NonlinearCavityModel',
        ],
    )
    return plotly_layout(fig, height=780, legend_y=1.06)
