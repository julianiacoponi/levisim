"""
Figure of docs/concepts/stability.md: the two-mode model of avoided crossings, level attraction,
and exceptional points.

    python docs/concepts/scripts/stability_figures.py

Writes docs/concepts/figures/stability_two_mode_model.png.
"""
import sys
from pathlib import Path

import numpy as np

DOCS_DIR = Path(__file__).resolve().parents[2]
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

FIGURES = Path(__file__).resolve().parents[1] / 'figures'
NAME = 'stability_two_mode_model'


def compute(quick=False):
    """Eigenvalues λ + iΩ̄ of the two-mode model for reciprocal (g12 g21 = +g^2) and dissipative (-g^2) coupling."""
    δ = np.linspace(-4.0, 4.0, 201 if quick else 801)
    γ = 0.5
    out = dict(δ=δ, γ=γ)
    for key, product in (('reciprocal', +1.0), ('dissipative', -1.0)):
        root = np.sqrt(-(δ / 2)**2 - product + 0j)
        out[f'{key}_plus'] = -γ / 2 + root
        out[f'{key}_minus'] = -γ / 2 - root
    return out


def static_figure(data):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    from levisim.core.plotting import set_plt_rcParams_to_xmgrace_style

    set_plt_rcParams_to_xmgrace_style()
    δ = data['δ']
    cases = (
        ('reciprocal', r'reciprocal: $g_{12}g_{21} = +g^2$', +1.0),
        ('dissipative', r'dissipative: $g_{12}g_{21} = -g^2$', -1.0),
    )
    fig, axes = plt.subplots(2, 2, figsize=(9, 5.5), sharex=True)
    for column, (key, title, product) in enumerate(cases):
        for suffix, style in (('plus', '-'), ('minus', '--')):
            λ = data[f'{key}_{suffix}']
            axes[0, column].plot(δ, λ.imag, 'k' + style)
            axes[1, column].plot(δ, λ.real, 'k' + style)
        axes[0, column].plot(δ, δ / 2, color='grey', lw=0.8, ls=':')
        axes[0, column].plot(δ, -δ / 2, color='grey', lw=0.8, ls=':')
        axes[1, column].axhline(0, color='C3', lw=1)
        axes[0, column].set_title(title, fontsize=10)
        axes[1, column].set_xlabel(r'bare detuning $\delta / g$')
        if product < 0:
            for edge in (-2, 2):
                for row in (0, 1):
                    axes[row, column].axvline(edge, color='C0', lw=0.8, ls='-.')
            axes[0, column].text(2.1, 1.5, 'EP', color='C0')
    axes[0, 0].set_ylabel(r'$(\mathrm{Im}\,\lambda + \bar\Omega) / g$')
    axes[1, 0].set_ylabel(r'$\mathrm{Re}\,\lambda / g$')
    for ax in axes.flat:
        ax.set_xlim(δ[0], δ[-1])
    for ax in axes[1]:
        ax.set_ylim(-1.4, 0.9)
    fig.tight_layout()
    return fig


def interactive_figure(data):
    import plotly.graph_objects as go

    δ = data['δ']
    fig = stacked_panels(rows=2, row_heights=[0.5, 0.5], shared_xaxes=True)

    # Bare asymptotes ±δ/2
    for sgn in (+1, -1):
        fig.add_trace(
            go.Scatter(
                x=δ,
                y=sgn * δ / 2,
                mode='lines',
                line=dict(color=rgba_str(COLOURS['grey'], 0.55), width=1.1, dash='dot'),
                showlegend=False,
                hoverinfo='skip',
            ),
            row=1,
            col=1,
        )

    # Reciprocal (avoided crossing) in blue; dissipative (level attraction + EP) in red
    specs = [
        ('reciprocal', 'Reciprocal (g₁₂g₂₁ = +g²)', COLOURS['blue']),
        ('dissipative', 'Dissipative (g₁₂g₂₁ = −g²)', COLOURS['red']),
    ]
    for key, label, col in specs:
        for idx, (suffix, dash, bname) in enumerate((('plus', 'solid', 'λ₊'), ('minus', 'dash', 'λ₋'))):
            λ = data[f'{key}_{suffix}']
            fig.add_trace(
                go.Scatter(
                    x=δ,
                    y=λ.imag,
                    name=f'{label} ({bname})' if idx == 0 else f'{label} ({bname})',
                    legendgroup=key,
                    showlegend=(idx == 0),
                    line=dict(color=col, width=2.2, dash=dash),
                    hovertemplate=f'{label} {bname}<br>δ/g = %{{x:.2f}}<br>(Im λ + Ω̄)/g = %{{y:+.3f}}<extra></extra>',
                ),
                row=1,
                col=1,
            )
            fig.add_trace(
                go.Scatter(
                    x=δ,
                    y=λ.real,
                    name=f'{label} ({bname})',
                    legendgroup=key,
                    showlegend=False,
                    line=dict(color=col, width=2.2, dash=dash),
                    hovertemplate=f'{label} {bname}<br>δ/g = %{{x:.2f}}<br>Re λ/g = %{{y:+.3f}}<extra></extra>',
                ),
                row=2,
                col=1,
            )

    # Shaded unstable region Re λ > 0 in Panel (b)
    fig.add_hrect(y0=0, y1=0.95, fillcolor=rgba_str(COLOURS['red'], 0.10), line_width=0, row=2, col=1)
    fig.add_hline(y=0, line_color=COLOURS['red'], line_width=1.2, row=2, col=1)

    # Exceptional points at δ/g = ±2 for dissipative coupling
    for ep in (-2.0, 2.0):
        fig.add_vline(x=ep, line_color=COLOURS['teal'], line_width=1.2, line_dash='dashdot', row=1, col=1)
        fig.add_vline(x=ep, line_color=COLOURS['teal'], line_width=1.2, line_dash='dashdot', row=2, col=1)
    fig.add_trace(
        go.Scatter(
            x=[-2.0, 2.0],
            y=[0.0, 0.0],
            mode='markers',
            name='Exceptional points (EP, |δ| = 2g)',
            marker=dict(color=COLOURS['teal'], size=9, symbol='diamond'),
            hovertemplate='Exceptional point<br>δ/g = %{x:+.0f}<br>Im λ = −Ω̄, Re λ = −γ/2<extra></extra>',
        ),
        row=1,
        col=1,
    )
    fig.add_annotation(
        text='unstable (Re λ > 0)',
        xref='x2 domain',
        yref='y2',
        x=0.98,
        y=0.72,
        xanchor='right',
        showarrow=False,
        font=dict(size=11.5, color=COLOURS['red']),
    )

    fig.update_xaxes(title_text='bare detuning δ / g', range=[float(δ[0]), float(δ[-1])], row=2, col=1)
    fig.update_yaxes(title_text='(Im λ + Ω̄) / g', row=1, col=1)
    fig.update_yaxes(title_text='Re λ / g', range=[-1.4, 0.95], row=2, col=1)
    add_panel_titles(fig, ['(a) Eigenfrequencies: avoided crossing vs level attraction (γ = 0.5 g)', '(b) Growth / damping rates Re λ / g (anti-damping between EPs)'])
    return plotly_layout(fig, height=740, legend_y=1.06)


if __name__ == '__main__':
    import matplotlib.pyplot as plt

    data = compute()
    fig = static_figure(data)
    FIGURES.mkdir(parents=True, exist_ok=True)
    out = FIGURES / f'{NAME}.png'
    fig.savefig(out, dpi=240, bbox_inches='tight')
    plt.close(fig)
    print('wrote', out)
