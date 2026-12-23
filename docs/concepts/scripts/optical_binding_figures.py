"""
Figure of the optical binding section of docs/concepts/interactions.md: the axial coupling rates of
two 105 nm silica spheres in 400 mW, 730 nm-waist tweezers (the parameters of Rieser et al., Science
377, 987 (2022)) against the separation and against the relative optical phase, and the far-field
zero along the polarisation.

    python docs/concepts/scripts/optical_binding_figures.py

Writes docs/concepts/figures/optical_binding.png.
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
    add_log_linear_toggle,
    add_panel_titles,
    plotly_layout,
    stacked_panels,
)

from levisim.core.constants import π  # noqa: E402
from levisim.core.logger import set_console_level  # noqa: E402
from levisim.core.units import mW, nm, μm  # noqa: E402
from levisim.physics import Bead, OpticalBinding, Trap, Tweezer  # noqa: E402

FIGURES = Path(__file__).resolve().parents[1] / 'figures'
NAME = 'optical_binding'


def pair(d0, Δφ, axis=(1, 0, 0)):
    return [
        Trap(bead=Bead(r=105 * nm), tweezer=Tweezer(Power=400 * mW, wx0=730 * nm, wy0=730 * nm, φ=Δφ)),
        Trap(
            bead=Bead(r=105 * nm),
            tweezer=Tweezer(Power=400 * mW, wx0=730 * nm, wy0=730 * nm),
            position=tuple(d0 * np.asarray(axis, dtype=float)),
        ),
    ]


def axial_rates(d0, Δφ, axis=(1, 0, 0)):
    """(g12, g21)/Ωz: the rates at which z2 drives z1 and z1 drives z2, g_jk = -K_jk/(2 m Ωz)."""
    traps = pair(d0, Δφ, axis)
    K = OpticalBinding(traps=traps).stiffness_blocks(np.array([t.position for t in traps]), [t.bead for t in traps])
    m, Ω = traps[0].bead.m, traps[0].Ωj['z']
    return -K[0, 1, 2, 2] / (2 * m * Ω**2), -K[1, 0, 2, 2] / (2 * m * Ω**2)


def compute(quick=False):
    set_console_level('ERROR')
    n_sep = 80 if quick else 301
    n_ph = 60 if quick else 181
    separations = np.linspace(1.0, 6.0, n_sep) * μm
    phases = np.linspace(0, 2 * π, n_ph)
    rates_sep = np.array([axial_rates(d0, 0.5 * π) for d0 in separations])
    rates_phase = np.array([axial_rates(3.2 * μm, Δφ) for Δφ in phases])
    rates_x = np.array([axial_rates(d0, 0.0, (1, 0, 0))[0] for d0 in separations])
    rates_y = np.array([axial_rates(d0, 0.0, (0, 1, 0))[0] for d0 in separations])
    return dict(
        separations=separations,
        phases=phases,
        rates_sep=rates_sep,
        rates_phase=rates_phase,
        rates_x=rates_x,
        rates_y=rates_y,
    )


def static_figure(data):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    from levisim.core.plotting import set_plt_rcParams_to_xmgrace_style

    set_plt_rcParams_to_xmgrace_style()
    separations = data['separations']
    phases = data['phases']
    fig, axes = plt.subplots(1, 3, figsize=(12.5, 3.8))

    ax = axes[0]
    ax.plot(separations / μm, data['rates_sep'][:, 0], color=COLOURS['blue'], label=r'$g_{12}/\Omega_z$ (2 drives 1)')
    ax.plot(separations / μm, data['rates_sep'][:, 1], color=COLOURS['orange'], label=r'$g_{21}/\Omega_z$ (1 drives 2)')
    ax.axhline(0, color='0.5', lw=0.8)
    ax.set_xlabel(r'separation $d_0$ along $x$ (μm)')
    ax.set_ylabel(r'coupling rate $g / \Omega_z$')
    ax.set_title(r'(a) $\Delta\phi = \pi/2$: non-reciprocal', fontsize=10)
    ax.legend(fontsize=8)

    ax = axes[1]
    rp = data['rates_phase']
    ax.plot(phases / π, (rp[:, 0] + rp[:, 1]) / 2, color=COLOURS['teal'], label=r'reciprocal $g_r/\Omega_z$')
    ax.plot(phases / π, (rp[:, 0] - rp[:, 1]) / 2, color=COLOURS['red'], label=r'anti-reciprocal $g_a/\Omega_z$')
    ax.axhline(0, color='0.5', lw=0.8)
    ax.set_xlabel(r'$\Delta\phi = \phi_1 - \phi_2$ ($\pi$)')
    ax.set_ylabel(r'coupling rate $g / \Omega_z$')
    ax.set_title(r'(b) $d_0 = 3.2$ μm', fontsize=10)
    ax.legend(fontsize=8)

    ax = axes[2]
    ax.semilogy(separations / μm, np.abs(data['rates_x']), color=COLOURS['blue'], lw=1.1, label=r'along $x$ ($\perp$ pol.)')
    ax.semilogy(separations / μm, np.abs(data['rates_y']), color=COLOURS['orange'], lw=1.1, label=r'along $y$ ($\parallel$ pol.)')
    ax.semilogy(separations / μm, 0.2 * (1 * μm / separations), 'k:', lw=1, label=r'$\propto 1/d_0$')
    ax.semilogy(separations / μm, 0.1 * (1 * μm / separations)**2, 'k--', lw=1, label=r'$\propto 1/d_0^2$')
    ax.set_ylim(1e-5, 1)
    ax.set_xlabel(r'separation $d_0$ (μm)')
    ax.set_ylabel(r'$|g_{12}| / \Omega_z$')
    ax.set_title(r'(c) $\Delta\phi = 0$: far-field scaling', fontsize=10)
    ax.legend(fontsize=7.5, loc='lower left')
    fig.tight_layout()
    return fig


def interactive_figure(data):
    import plotly.graph_objects as go

    fig = stacked_panels(rows=3, row_heights=[0.33, 0.33, 0.34], vertical_spacing=0.11)
    d_um = data['separations'] / μm
    ph_pi = data['phases'] / π

    # Panel (a): separation sweep at Δφ = π/2
    fig.add_hline(y=0, line_color='#334155', line_width=1, row=1, col=1)
    fig.add_trace(
        go.Scatter(
            x=d_um,
            y=data['rates_sep'][:, 0],
            name='g₁₂/Ω_z (2 → 1)',
            line=dict(color=COLOURS['blue'], width=2.0),
            hovertemplate='d₀ = %{x:.2f} μm<br>g₁₂/Ω<sub>z</sub> = %{y:+.4f}<extra></extra>',
        ),
        row=1,
        col=1,
    )
    fig.add_trace(
        go.Scatter(
            x=d_um,
            y=data['rates_sep'][:, 1],
            name='g₂₁/Ω_z (1 → 2)',
            line=dict(color=COLOURS['orange'], width=2.0),
            hovertemplate='d₀ = %{x:.2f} μm<br>g₂₁/Ω<sub>z</sub> = %{y:+.4f}<extra></extra>',
        ),
        row=1,
        col=1,
    )

    # Panel (b): phase sweep at d0 = 3.2 μm
    fig.add_hline(y=0, line_color='#334155', line_width=1, row=2, col=1)
    rp = data['rates_phase']
    fig.add_trace(
        go.Scatter(
            x=ph_pi,
            y=(rp[:, 0] + rp[:, 1]) / 2,
            name='reciprocal g_r/Ω_z',
            line=dict(color=COLOURS['teal'], width=2.0),
            hovertemplate='Δφ = %{x:.3f}π<br>g<sub>r</sub>/Ω<sub>z</sub> = %{y:+.4f}<extra></extra>',
        ),
        row=2,
        col=1,
    )
    fig.add_trace(
        go.Scatter(
            x=ph_pi,
            y=(rp[:, 0] - rp[:, 1]) / 2,
            name='anti-reciprocal g_a/Ω_z',
            line=dict(color=COLOURS['red'], width=2.0),
            hovertemplate='Δφ = %{x:.3f}π<br>g<sub>a</sub>/Ω<sub>z</sub> = %{y:+.4f}<extra></extra>',
        ),
        row=2,
        col=1,
    )

    # Panel (c): far-field scaling along x (⊥ pol) vs y (∥ pol)
    fig.add_trace(
        go.Scatter(
            x=d_um,
            y=np.abs(data['rates_x']),
            name='along x (⊥ pol.)',
            line=dict(color=COLOURS['purple'], width=1.8),
            hovertemplate='d₀ = %{x:.2f} μm<br>|g₁₂|/Ω<sub>z</sub> (⊥) = %{y:.3e}<extra></extra>',
        ),
        row=3,
        col=1,
    )
    fig.add_trace(
        go.Scatter(
            x=d_um,
            y=np.abs(data['rates_y']),
            name='along y (∥ pol.)',
            line=dict(color=COLOURS['green'], width=1.8),
            hovertemplate='d₀ = %{x:.2f} μm<br>|g₁₂|/Ω<sub>z</sub> (∥) = %{y:.3e}<extra></extra>',
        ),
        row=3,
        col=1,
    )
    fig.add_trace(
        go.Scatter(
            x=d_um,
            y=0.2 / d_um,
            name='∝ 1/d₀',
            line=dict(color='#111827', width=1.2, dash='dot'),
            meta={'ink': True},
            hoverinfo='skip',
        ),
        row=3,
        col=1,
    )
    fig.add_trace(
        go.Scatter(
            x=d_um,
            y=0.1 / d_um**2,
            name='∝ 1/d₀²',
            line=dict(color='#111827', width=1.2, dash='dash'),
            meta={'ink': True},
            hoverinfo='skip',
        ),
        row=3,
        col=1,
    )

    fig.update_xaxes(title_text='separation d₀ along x (μm)', row=1, col=1)
    fig.update_yaxes(title_text='g / Ω<sub>z</sub>', row=1, col=1)
    fig.update_xaxes(title_text='relative phase Δφ / π', row=2, col=1)
    fig.update_yaxes(title_text='g / Ω<sub>z</sub>', row=2, col=1)
    fig.update_xaxes(title_text='separation d₀ (μm)', row=3, col=1)
    log_r3 = [-5.0, 0.0]
    fig.update_yaxes(type='log', title_text='|g₁₂| / Ω<sub>z</sub>', range=log_r3, row=3, col=1)
    add_panel_titles(
        fig,
        [
            '(a) Non-reciprocal coupling vs separation (Δφ = π/2)',
            '(b) Reciprocal vs anti-reciprocal decomposition vs phase (d₀ = 3.2 μm)',
            '(c) Far-field decay: ⊥ polarisation (1/d₀) vs ∥ polarisation (1/d₀²), Δφ = 0',
        ],
    )
    add_log_linear_toggle(fig, rows=(3,), log_ranges={3: log_r3})
    return plotly_layout(fig, height=1020, legend_y=1.04)


if __name__ == '__main__':
    import matplotlib.pyplot as plt

    data = compute()
    fig = static_figure(data)
    FIGURES.mkdir(parents=True, exist_ok=True)
    out = FIGURES / f'{NAME}.png'
    fig.savefig(out, dpi=240, bbox_inches='tight')
    plt.close(fig)
    print('wrote', out)
