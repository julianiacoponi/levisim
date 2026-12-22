"""
Interactive figure for docs/guide/dark_focus.md:
Almeida et al. (2023) structured dark-focus optical bottle potential & quartic Boltzmann PDF.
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
    rgba_str,
    stacked_panels,
)

from levisim.core.constants import kB  # noqa: E402
from levisim.core.units import μm  # noqa: E402
from levisim.physics import DarkFocusTweezer  # noqa: E402

NAME = 'dark_focus_bottle'


def compute(quick=False):
    dft, bead = DarkFocusTweezer.almeida2023_preset()
    T = 300.0
    kT = kB * T
    report = dft.analyze(bead, T=T, viscosity=1.55e-3)

    n_rho = 45 if quick else 81
    n_z = 55 if quick else 91
    rho_um = np.linspace(-1.4, 1.4, n_rho)
    z_um = np.linspace(-3.5, 3.5, n_z)
    R, Z = np.meshgrid(rho_um * μm, z_um * μm)
    scale = float(dft.potential((0.5 * μm, 0.0, 0.0), bead)) / float(dft.normalized_intensity(0.5 * μm, 0.0))
    V_kT = scale * np.asarray(dft.normalized_intensity(np.abs(R), Z), dtype=float) / kT
    V_kT = V_kT - float(np.min(V_kT))

    # 1D radial cut at z = 0: potential & flat-topped quartic Boltzmann PDF vs Gaussian
    x_um = np.linspace(-0.7, 0.7, 121 if quick else 241)
    Vx_kT = scale * np.asarray(dft.normalized_intensity(np.abs(x_um * μm), np.zeros_like(x_um)), dtype=float) / kT
    Vx_kT = Vx_kT - float(np.min(Vx_kT))
    w = np.exp(-np.clip(Vx_kT, 0, 50))
    pdf = w / np.trapezoid(w, x_um)
    var_x = float(np.trapezoid(x_um**2 * pdf, x_um))
    std_x = np.sqrt(var_x)
    pdf_gauss = np.exp(-0.5 * (x_um / std_x)**2) / (np.sqrt(2 * np.pi) * std_x)

    return dict(
        rho_um=rho_um,
        z_um=z_um,
        V_kT=V_kT,
        x_um=x_um,
        Vx_kT=Vx_kT,
        pdf=pdf,
        pdf_gauss=pdf_gauss,
        kurtosis_x=float(report['kurtosis_x']),
        depth_kT=float(report['trap_depth_kT']),
    )


def interactive_figure(data):
    import plotly.graph_objects as go

    fig = stacked_panels(rows=2, row_heights=[0.54, 0.46])

    # Panel (a): 2D optical bottle potential V(ρ, z) / k_B T
    vmax = min(float(np.percentile(data['V_kT'], 98)), 80.0)
    fig.add_trace(
        go.Heatmap(
            x=data['z_um'],
            y=data['rho_um'],
            z=data['V_kT'].T,
            zmin=0.0,
            zmax=vmax,
            colorscale=colormap_to_plotly('inferno', 15),
            colorbar=panel_colorbar(fig, 'V(ρ, z) / k<sub>B</sub>T', row=1),
            hovertemplate='z = %{x:.2f} μm<br>ρ = %{y:.2f} μm<br>V = %{z:.1f} k<sub>B</sub>T<extra></extra>',
            showlegend=False,
        ),
        row=1,
        col=1,
    )
    fig.add_annotation(
        text=f'dark core (trap depth {data["depth_kT"]:.1f} k<sub>B</sub>T)',
        xref='x',
        yref='y',
        x=0.0,
        y=0.0,
        ax=55,
        ay=-42,
        showarrow=True,
        arrowhead=2,
        arrowcolor='#ffffff',
        font=dict(size=11, color='#ffffff'),
        bgcolor='rgba(17,24,39,0.72)',
    )

    # Panel (b): Radial quartic potential V(x, 0)/k_B T + flat-topped Boltzmann PDF vs Gaussian
    x_um = data['x_um']
    fig.add_trace(
        go.Scatter(
            x=x_um,
            y=data['pdf'],
            name=f'quartic Boltzmann P(x) (κ = {data["kurtosis_x"]:.2f})',
            line=dict(color=COLOURS['blue'], width=2.4),
            fill='tozeroy',
            fillcolor=rgba_str(COLOURS['blue'], 0.16),
            hovertemplate='x = %{x:+.3f} μm<br>P<sub>quartic</sub>(x) = %{y:.2f} μm⁻¹<extra></extra>',
        ),
        row=2,
        col=1,
    )
    fig.add_trace(
        go.Scatter(
            x=x_um,
            y=data['pdf_gauss'],
            name='same-variance Gaussian (κ = 0)',
            line=dict(color='#111827', width=1.8, dash='dash'),
            meta={'ink': True},
            hovertemplate='x = %{x:+.3f} μm<br>P<sub>Gauss</sub>(x) = %{y:.2f} μm⁻¹<extra></extra>',
        ),
        row=2,
        col=1,
    )
    # Scaled potential overlay V(x, 0)/k_B T (clipped to 6 kT, scaled to PDF axis)
    v_scale = float(np.max(data['pdf'])) / 6.0
    fig.add_trace(
        go.Scatter(
            x=x_um,
            y=np.where(data['Vx_kT'] <= 6.5, data['Vx_kT'] * v_scale, np.nan),
            name='quartic well V(x, 0) (scaled, 0–6 k_BT)',
            line=dict(color=COLOURS['orange'], width=1.8, dash='dot'),
            customdata=data['Vx_kT'],
            hovertemplate='x = %{x:+.3f} μm<br>V(x, 0) = %{customdata:.2f} k<sub>B</sub>T<extra></extra>',
        ),
        row=2,
        col=1,
    )

    fig.update_xaxes(title_text='axial position z (μm)', row=1, col=1)
    fig.update_yaxes(title_text='radial position ρ (μm)', row=1, col=1)
    fig.update_xaxes(title_text='radial position x (μm)', range=[-0.65, 0.65], row=2, col=1)
    fig.update_yaxes(title_text='Boltzmann PDF P(x) (μm⁻¹)', row=2, col=1)
    add_panel_titles(
        fig,
        [
            '(a) 3D optical bottle potential V(ρ, z) / k<sub>B</sub>T (Almeida et al. 2023 preset)',
            '(b) Flat-topped quartic Boltzmann distribution P(x) vs Gaussian reference (κ<sub>x</sub> < 0)',
        ],
    )
    return plotly_layout(fig, height=820, legend_y=1.05)
