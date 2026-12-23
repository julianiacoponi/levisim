"""
Interactive figure for docs/guide/measured_spectra.md:
6-angle synthetic MeasuredSpectra directional-force recovery.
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
    add_log_linear_toggle,
    add_panel_titles,
    plotly_layout,
    stacked_panels,
)

from levisim.analysis import (  # noqa: E402
    MeasuredSpectra,
    force_matrix_in_thermal_units,
    principal_axis,
    rank_one_cross_scale,
    susceptibility,
)

NAME = 'measured_spectra_fit'
SET_ANGLES = np.array([10.0, 30.0, 50.0, 70.0, -20.0, -60.0])


def compute(quick=False):
    f_kHz = np.arange(120.0, 170.0, 0.25 if quick else 0.125)
    f_Hz = 1e3 * f_kHz
    χx = susceptibility(f_Hz, 2 * np.pi * 138e3, 2 * np.pi * 2.3e3)
    χy = susceptibility(f_Hz, 2 * np.pi * 151e3, 2 * np.pi * 2.0e3)

    Gxx_off = 2e-6 * np.abs(χx)**2 + 1e-26
    Gyy_off = 2e-6 * np.abs(χy)**2 + 1e-26

    Gxx_rows, Gyy_rows, Cxy_rows = [], [], []
    for ψ_deg in SET_ANGLES:
        ψ = np.deg2rad(ψ_deg)
        u = np.array([np.cos(ψ), np.sin(ψ)])
        F = np.eye(2) + 3.0 * np.outer(u, u)
        Gxx_rows.append(2e-6 * np.abs(χx)**2 * F[0, 0] + 1e-26)
        Gyy_rows.append(2e-6 * np.abs(χy)**2 * F[1, 1] + 1e-26)
        Cxy_rows.append(5.0 * np.real(χx * np.conj(χy)) * F[0, 1])

    Gxx = np.array(Gxx_rows)
    Gyy = np.array(Gyy_rows)
    Cxy = np.array(Cxy_rows)

    spectra = MeasuredSpectra(f_Hz, Gxx, Gyy, Cxy, angles=SET_ANGLES)
    thermal = MeasuredSpectra(f_Hz, Gxx_off, Gyy_off)
    Fxx, Fyy, Fxy, _ = force_matrix_in_thermal_units(
        spectra, thermal, x_band=(128e3, 148e3), y_band=(141e3, 161e3)
    )
    k = rank_one_cross_scale(Fxx, Fyy, Fxy)
    ψ_rec, S_dir, S_th = principal_axis(Fxx, Fyy, Fxy / k)
    return dict(
        f_kHz=f_kHz,
        Gxx_off=Gxx_off,
        Gyy_off=Gyy_off,
        Gxx=Gxx,
        Gyy=Gyy,
        Cxy=Cxy / k,
        set_angles=SET_ANGLES,
        rec_angles=np.rad2deg(ψ_rec),
        S_dir=S_dir,
        S_th=S_th,
    )


def interactive_figure(data):
    import plotly.graph_objects as go

    fig = stacked_panels(rows=3, row_heights=[0.35, 0.33, 0.32], vertical_spacing=0.11)
    f = data['f_kHz']
    palette = [COLOURS['blue'], COLOURS['red'], COLOURS['teal'], COLOURS['orange'], COLOURS['purple'], COLOURS['green']]

    # Panel (a): Thermal baseline + noise-on PSDs (toggleable per angle)
    fig.add_trace(
        go.Scatter(
            x=f,
            y=data['Gxx_off'] + data['Gyy_off'],
            name='thermal baseline (noise off)',
            line=dict(color='#111827', width=1.6, dash='dot'),
            meta={'ink': True},
            hovertemplate='f = %{x:.2f} kHz<br>G<sub>xx</sub>+G<sub>yy</sub> (off) = %{y:.2e}<extra></extra>',
        ),
        row=1,
        col=1,
    )
    for idx, (ang, col) in enumerate(zip(data['set_angles'], palette)):
        vis = True if idx in (1, 4) else 'legendonly'
        fig.add_trace(
            go.Scatter(
                x=f,
                y=data['Gxx'][idx] + data['Gyy'][idx],
                name=f'ψ = {ang:+.0f}°',
                legendgroup=f'a{idx}',
                visible=vis,
                line=dict(color=col, width=1.9),
                hovertemplate=f'ψ = {ang:+.0f}°<br>f = %{{x:.2f}} kHz<br>G<sub>xx</sub>+G<sub>yy</sub> = %{{y:.2e}}<extra></extra>',
            ),
            row=1,
            col=1,
        )
        fig.add_trace(
            go.Scatter(
                x=f,
                y=data['Cxy'][idx],
                name=f'C_xy, ψ = {ang:+.0f}°',
                legendgroup=f'a{idx}',
                showlegend=False,
                visible=vis,
                line=dict(color=col, width=2.0),
                hovertemplate=f'ψ = {ang:+.0f}°<br>f = %{{x:.2f}} kHz<br>calibrated C<sub>xy</sub> = %{{y:+.2e}}<extra></extra>',
            ),
            row=2,
            col=1,
        )

    fig.add_hline(y=0, line_color='#334155', line_width=1.0, row=2, col=1)

    # Panel (c): Recovered vs set angle + S_dir / S_th
    lims = np.array([-70.0, 80.0])
    fig.add_trace(
        go.Scatter(
            x=lims,
            y=lims,
            mode='lines',
            name='ideal ψ_rec = ψ_set',
            showlegend=False,
            line=dict(color=COLOURS['grey'], width=1.2, dash='dash'),
            hoverinfo='skip',
        ),
        row=3,
        col=1,
    )
    fig.add_trace(
        go.Scatter(
            x=data['set_angles'],
            y=data['rec_angles'],
            mode='markers',
            name='recovered ψ (rank-1 fit)',
            marker=dict(color=COLOURS['blue'], size=9, symbol='circle'),
            customdata=np.column_stack([data['S_dir'], data['S_th']]),
            hovertemplate=(
                'set ψ = %{x:+.1f}°<br>'
                'recovered ψ = %{y:+.2f}°<br>'
                'S<sub>dir</sub> = %{customdata[0]:.2f}, S<sub>th</sub> = %{customdata[1]:.2f}<extra></extra>'
            ),
        ),
        row=3,
        col=1,
    )

    fig.update_xaxes(title_text='frequency (kHz)', row=1, col=1)
    fig.update_yaxes(type='log', title_text='G<sub>xx</sub> + G<sub>yy</sub> (arb. units)', row=1, col=1)
    fig.update_xaxes(title_text='frequency (kHz)', row=2, col=1)
    fig.update_yaxes(title_text='calibrated C<sub>xy</sub>', row=2, col=1)
    fig.update_xaxes(title_text='set angle ψ<sub>set</sub> (°)', row=3, col=1)
    fig.update_yaxes(title_text='recovered angle ψ<sub>rec</sub> (°)', row=3, col=1)
    add_panel_titles(
        fig,
        [
            '(a) Synthetic measured PSDs G<sub>xx</sub> + G<sub>yy</sub> vs thermal baseline (click legend to toggle angles)',
            '(b) Calibrated co-spectrum C<sub>xy</sub> (sign resolves quadrant)',
            '(c) Recovered vs set force angle (S<sub>dir</sub> = 3.00, S<sub>th</sub> = 1.00)',
        ],
    )
    add_log_linear_toggle(fig, rows=(1,))
    return plotly_layout(fig, height=960, legend_y=1.04)
