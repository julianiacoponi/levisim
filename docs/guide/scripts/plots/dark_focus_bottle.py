"""
Interactive figure for docs/guide/dark_focus.md:
potential of a silica sphere in the dark-focus optical bottle, and the light that spheres of different size feel.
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
    colormap_to_plotly,
    panel_colorbar,
    plotly_layout,
    stacked_panels,
)

from levisim.core.constants import kB  # noqa: E402
from levisim.core.units import nm, μm  # noqa: E402
from levisim.physics import Bead, DarkFocusTweezer  # noqa: E402

NAME = 'dark_focus_bottle'

T = 300.0
RADIUS = 250                 # sphere of panel (a) [nm]
RADII = (250, 450, 575, 750)  # spheres of panel (b) [nm]
# one hue from light to dark for the spheres that have a wall, another for the one that has none
RADIUS_COLOURS = ('#93b4f7', '#6690f2', COLOURS['blue'], COLOURS['orange'])


def compute(quick=False):
    dft = DarkFocusTweezer()     # 18 mW, 780 nm, NA = 0.46, in clove oil (n = 1.53)

    def silica(radius):
        return Bead(r=radius * nm, λ=dft.λ, εr=1.45**2)

    bead = silica(RADIUS)
    rho_um = np.linspace(-1.4, 1.4, 57 if quick else 141)
    z_um = np.linspace(-3.5, 3.5, 71 if quick else 141)
    ρ, z = np.meshgrid(np.abs(rho_um) * μm, z_um * μm)
    light = dft.mean_intensity(ρ, z, bead)
    V_kT = dft.potential_scale(bead) * (light - dft.mean_intensity(0.0, 0.0, bead)) / (kB * T)

    x_um = np.linspace(0.0, 1.4, 71 if quick else 141)
    return dict(
        rho_um=rho_um,
        z_um=z_um,
        V_kT=V_kT,
        depth_kT=float(dft.analyze(bead, T=T)['trap_depth_kT']),
        x_um=x_um,
        light_at_centre=np.asarray(dft.normalized_intensity(x_um * μm, 0.0)),
        light_on_sphere={radius: dft.mean_intensity(x_um * μm, 0.0, silica(radius)) for radius in RADII},
    )


def interactive_figure(data):
    import plotly.graph_objects as go

    fig = stacked_panels(rows=2, row_heights=[0.54, 0.46])

    # Panel (a): potential of the sphere in the plane of the beam axis, and the edge of the trap
    depth = data['depth_kT']
    fig.add_trace(
        go.Heatmap(
            x=data['z_um'],
            y=data['rho_um'],
            z=data['V_kT'].T,
            zmin=0.0,
            colorscale=colormap_to_plotly('inferno', 15),
            colorbar=panel_colorbar(fig, 'V(ρ, z) / k<sub>B</sub>T', row=1),
            hovertemplate='z = %{x:.2f} μm<br>ρ = %{y:.2f} μm<br>V = %{z:.1f} k<sub>B</sub>T<extra></extra>',
            showlegend=False,
        ),
        row=1,
        col=1,
    )
    fig.add_trace(
        go.Contour(
            x=data['z_um'],
            y=data['rho_um'],
            z=data['V_kT'].T,
            contours=dict(start=depth, end=depth, size=1.0, coloring='none'),
            line=dict(color='#ffffff', width=1.6),
            showscale=False,
            showlegend=False,
            hoverinfo='skip',
        ),
        row=1,
        col=1,
    )
    fig.add_annotation(
        text=f'white: V = {depth:.1f} k<sub>B</sub>T; its four crossings are the lowest passes out of the trap',
        xref='x',
        yref='y',
        x=0.0,
        y=-1.22,
        showarrow=False,
        font=dict(size=11, color='#ffffff'),
    )

    # Panel (b): the light averaged over the sphere, in the focal plane
    fig.add_trace(
        go.Scatter(
            x=data['x_um'],
            y=data['light_at_centre'],
            name='R → 0 (point dipole)',
            line=dict(color='#111827', width=1.8, dash='dash'),
            meta={'ink': True},
            hovertemplate='ρ = %{x:.2f} μm<br>I/I<sub>0</sub> = %{y:.3f}<extra>R → 0</extra>',
        ),
        row=2,
        col=1,
    )
    for (radius, light), colour in zip(data['light_on_sphere'].items(), RADIUS_COLOURS):
        has_wall = light.max() > light[0]
        fig.add_trace(
            go.Scatter(
                x=data['x_um'],
                y=light,
                name=f'{radius} nm' if has_wall else f'{radius} nm (no wall)',
                line=dict(color=colour, width=2.2, simplify=False),
                hovertemplate=f'ρ = %{{x:.2f}} μm<br>⟨I⟩/I<sub>0</sub> = %{{y:.3f}}<extra>R = {radius} nm</extra>',
            ),
            row=2,
            col=1,
        )

    fig.update_xaxes(title_text='axial position z (μm)', row=1, col=1)
    fig.update_yaxes(title_text='radial position ρ (μm)', row=1, col=1)
    fig.update_xaxes(title_text='radial position of the centre of the sphere ρ (μm)', range=[0.0, 1.4], row=2, col=1)
    fig.update_yaxes(title_text='light felt by the sphere ⟨I⟩ / I<sub>0</sub>', rangemode='tozero', row=2, col=1)
    add_panel_titles(
        fig,
        [
            f'(a) Potential of a silica sphere of {RADIUS} nm radius, V(ρ, z) / k<sub>B</sub>T',
            '(b) Light averaged over the sphere in the focal plane, for spheres of radius R',
        ],
    )
    return plotly_layout(fig, height=820, legend_y=1.05)
