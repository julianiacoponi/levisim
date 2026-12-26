"""
Worked example for docs/guide/paul_traps.md.

Draws the first stability region of Mathieu's equation with the operating points of a ring trap,
the accuracy of the lowest- and next-order secular frequencies against the exact (Floquet) value,
and a seeded simulation of a ring trap (q = 0.3) under gravity whose spectrum shows the secular
frequencies, the micromotion sidebands, and the excess micromotion at f_rf.

    python docs/guide/scripts/paul_trap_example.py

Writes docs/guide/figures/paul_trap_stability.png, paul_trap_spectrum.png (240 DPI), and
docs/_plot_data/paul_trap_spectrum.npz.
"""
import sys
from pathlib import Path

import numpy as np
from scipy.special import mathieu_a, mathieu_b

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
    rgba_str,
    stacked_panels,
)

from levisim.core.constants import g  # noqa: E402
from levisim.core.units import Hz, mbar, mm, nm  # noqa: E402
from levisim.physics.fields import Gravity, PaulTrap, mathieu_secular_beta  # noqa: E402
from levisim.physics.gas import Gas  # noqa: E402
from levisim.physics.particle import Sphere  # noqa: E402
from levisim.physics.trap import Trap  # noqa: E402
from levisim.simulation import FreeSpaceSimulation  # noqa: E402

FIGURES = Path(__file__).resolve().parents[1] / 'figures'
SPECTRUM_CACHE = PLOT_DATA / 'paul_trap_spectrum.npz'


def compute_stability(quick=False):
    """First Mathieu stability region and fractional error of secular-frequency approximations."""
    q = np.linspace(0, 1.2, 81 if quick else 241)
    a0 = np.array([mathieu_a(0, qq) for qq in q])
    b1 = np.array([mathieu_b(1, qq) for qq in q])
    qs = np.linspace(0.02, 0.85, 30 if quick else 80)
    exact = np.array([mathieu_secular_beta(0, qq, 'exact') for qq in qs])
    err_lowest = np.abs(np.array([mathieu_secular_beta(0, qq, 'lowest') for qq in qs]) / exact - 1.0)
    err_next = np.abs(np.array([mathieu_secular_beta(0, qq, 'next') for qq in qs]) / exact - 1.0)
    return dict(q=q, a0=a0, b1=b1, qs=qs, exact=exact, err_lowest=err_lowest, err_next=err_next)


def static_stability_figure(data):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    from levisim.core.plotting import set_plt_rcParams_to_xmgrace_style

    set_plt_rcParams_to_xmgrace_style()
    q, a0, b1 = data['q'], data['a0'], data['b1']
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11, 4.3))
    ax1.fill_between(q, a0, b1, color=COLOURS['blue'], alpha=0.18, label='first stability region')
    ax1.plot(q, a0, color=COLOURS['blue'], lw=1.6, label=r'$a_0(q)$  ($\beta = 0$)')
    ax1.plot(q, b1, color=COLOURS['red'], lw=1.6, label=r'$b_1(q)$  ($\beta = 1$)')
    for q_r, a_r, marker in ((0.3, 0.0, 'o'), (0.3, 0.02, 's')):
        ax1.plot([q_r, 2 * q_r], [a_r, -2 * a_r], 'k' + marker, ms=6, mfc='white')
        ax1.annotate('', xy=(2 * q_r, -2 * a_r), xytext=(q_r, a_r), arrowprops={'arrowstyle': '->', 'color': '0.4'})
    ax1.set_xlim(0, 1.2)
    ax1.set_ylim(-0.6, 0.6)
    ax1.set_xlabel(r'$|q|$')
    ax1.set_ylabel(r'$a$')
    ax1.legend(fontsize=8.5, loc='lower left')
    ax1.set_title('(a) ring trap: radial → axial operating points', fontsize=10)

    ax2.semilogy(data['qs'], data['err_lowest'], color=COLOURS['blue'], lw=1.6, label='lowest (pseudopotential)')
    ax2.semilogy(data['qs'], data['err_next'], '--', color=COLOURS['red'], lw=1.6, label='next (continued fraction)')
    ax2.set_xlabel(r'$|q|$  ($a = 0$)')
    ax2.set_ylabel(r'$|\beta/\beta_\mathrm{exact} - 1|$')
    ax2.set_title('(b) secular-frequency approximation error', fontsize=10)
    ax2.legend(fontsize=8.5)
    fig.tight_layout()
    return fig


def interactive_stability_figure(data):
    import plotly.graph_objects as go

    fig = stacked_panels(rows=2, row_heights=[0.52, 0.48])
    q, a0, b1 = data['q'], data['a0'], data['b1']

    # Shaded first stability region between a0(q) and b1(q)
    fig.add_trace(
        go.Scatter(
            x=q,
            y=a0,
            name='a₀(q) (β = 0)',
            line=dict(color=COLOURS['blue'], width=2.0),
            hovertemplate='|q| = %{x:.3f}<br>a₀(q) = %{y:+.4f}<extra></extra>',
        ),
        row=1,
        col=1,
    )
    fig.add_trace(
        go.Scatter(
            x=q,
            y=b1,
            name='b₁(q) (β = 1)',
            line=dict(color=COLOURS['red'], width=2.0),
            fill='tonexty',
            fillcolor=rgba_str(COLOURS['blue'], 0.14),
            hovertemplate='|q| = %{x:.3f}<br>b₁(q) = %{y:+.4f}<extra></extra>',
        ),
        row=1,
        col=1,
    )

    for (q_r, a_r, sym, tag) in ((0.3, 0.0, 'circle-open', 'a_r = 0'), (0.3, 0.02, 'square-open', 'a_r = 0.02')):
        fig.add_trace(
            go.Scatter(
                x=[q_r, 2 * q_r],
                y=[a_r, -2 * a_r],
                mode='lines+markers',
                name=f'ring trap ({tag})',
                line=dict(color=COLOURS['grey'], width=1.4, dash='dot'),
                marker=dict(color='#111827', size=8, symbol=sym, line=dict(width=1.8)),
                meta={'ink_marker_border': True},
                text=['radial (|q_r|, a_r)', 'axial (2|q_r|, −2a_r)'],
                hovertemplate='%{text}<br>|q| = %{x:.2f}, a = %{y:+.3f}<extra></extra>',
            ),
            row=1,
            col=1,
        )

    qs = data['qs']
    fig.add_trace(
        go.Scatter(
            x=qs,
            y=data['err_lowest'],
            name='lowest order (pseudopotential)',
            line=dict(color=COLOURS['blue'], width=2.0),
            customdata=data['exact'],
            hovertemplate='|q| = %{x:.3f} (β<sub>exact</sub> = %{customdata:.4f})<br>rel. error = %{y:.2e}<extra></extra>',
        ),
        row=2,
        col=1,
    )
    fig.add_trace(
        go.Scatter(
            x=qs,
            y=data['err_next'],
            name='next order (continued fraction)',
            line=dict(color=COLOURS['red'], width=2.0, dash='dash'),
            customdata=data['exact'],
            hovertemplate='|q| = %{x:.3f} (β<sub>exact</sub> = %{customdata:.4f})<br>rel. error = %{y:.2e}<extra></extra>',
        ),
        row=2,
        col=1,
    )

    fig.update_xaxes(title_text='|q|', range=[0, 1.2], row=1, col=1)
    fig.update_yaxes(title_text='a', range=[-0.6, 0.6], row=1, col=1)
    fig.update_xaxes(title_text='|q|  (a = 0)', range=[0, 0.88], row=2, col=1)
    fig.update_yaxes(type='log', title_text='|β / β<sub>exact</sub> − 1|', row=2, col=1)
    add_panel_titles(fig, ['(a) First Mathieu stability region & ring-trap operating points', '(b) Fractional error of secular-frequency approximations vs exact Floquet'])
    add_log_linear_toggle(fig, rows=(2,))
    return plotly_layout(fig, height=780, legend_y=1.05)


def _periodogram(values, Δt):
    values = values - values.mean()
    f = np.fft.rfftfreq(len(values), Δt)
    return f, np.abs(np.fft.rfft(values * np.hanning(len(values))))**2


def compute_spectrum(quick=False, use_cache=True):
    """Compute (or load cached) ring-trap periodogram under gravity showing secular & micromotion lines."""
    if not quick and use_cache and SPECTRUM_CACHE.is_file():
        z = np.load(SPECTRUM_CACHE)
        return dict(
            f_kHz=z['f_kHz'],
            Sx=z['Sx'],
            Sz=z['Sz'],
            exact_f_Hz=z['exact_f_Hz'],
            f_rf_Hz=float(z['f_rf_Hz']),
        )
    particle = Sphere(r=100 * nm, charge=500)
    f_rf = 10e3
    V = 0.3 * particle.m * (1 * mm)**2 * (f_rf * Hz)**2 / (2 * particle.q)
    paul = PaulTrap.ring(V, f_rf * Hz, r0=1 * mm)
    trap = Trap(fields=[paul, Gravity()], particle=particle, gas=Gas(P=1e-9 * mbar))
    sag = trap.find_equilibrium()
    Δt = 1 / (40 * f_rf)
    n_samples = 16_000 if quick else 200_000
    sim = FreeSpaceSimulation(
        trap=trap,
        num_samples=n_samples,
        Δt=Δt,
        RK_method='baoab',      # no numerical damping: the gas damps at only 4e-6 s⁻¹
        seed=3,
        zero_mean=False,
        X0=np.array([sag[0] + 80 * nm, 60 * nm, 40 * nm, 0, 0, 0]),
    )
    exact_f = paul.secular_frequencies(particle, 'exact') / Hz
    f, Sx = _periodogram(sim.traces['x'].values, Δt)
    _, Sz = _periodogram(sim.traces['z'].values, Δt)
    band = f <= 13e3
    return dict(
        f_kHz=f[band] / 1e3,
        Sx=Sx[band] / Sx[band].max(),
        Sz=Sz[band] / Sz[band].max(),
        exact_f_Hz=exact_f,
        f_rf_Hz=f_rf,
    )


def save_spectrum_cache(data):
    PLOT_DATA.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(
        SPECTRUM_CACHE,
        f_kHz=data['f_kHz'],
        Sx=data['Sx'],
        Sz=data['Sz'],
        exact_f_Hz=data['exact_f_Hz'],
        f_rf_Hz=np.array(data['f_rf_Hz']),
    )


def static_spectrum_figure(data):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    from levisim.core.plotting import set_plt_rcParams_to_xmgrace_style

    set_plt_rcParams_to_xmgrace_style()
    f_kHz = data['f_kHz']
    exact_f = data['exact_f_Hz']
    f_rf = data['f_rf_Hz']
    fig, ax = plt.subplots(figsize=(8.4, 4.2))
    ax.semilogy(f_kHz, np.maximum(data['Sx'], 1e-13), color=COLOURS['blue'], lw=0.9, label='x (radial)')
    ax.semilogy(f_kHz, np.maximum(data['Sz'], 1e-13), color=COLOURS['orange'], lw=0.9, label='z (axial)')
    marks = [
        (exact_f[0], r'$\Omega_x / 2\pi$'),
        (exact_f[2], r'$\Omega_z / 2\pi$'),
        (f_rf, r'$f_\mathrm{rf}$'),
        (f_rf - exact_f[2], r'$f_\mathrm{rf}-\Omega_z/2\pi$'),
        (f_rf - exact_f[0], r'$f_\mathrm{rf}-\Omega_x/2\pi$'),
        (f_rf + exact_f[0], r'$f_\mathrm{rf}+\Omega_x/2\pi$'),
        (f_rf + exact_f[2], r'$f_\mathrm{rf}+\Omega_z/2\pi$'),
    ]
    for idx, (f0, text) in enumerate(marks):
        ax.axvline(f0 / 1e3, color='0.6', ls=':', lw=1)
        y_pos = 0.35 if idx < 3 else (2e-2 if idx % 2 == 0 else 1e-3)
        ax.text(f0 / 1e3 + 0.08, y_pos, text, fontsize=8.5, color='0.25')
    ax.set_xlim(0, 13)
    ax.set_ylim(1e-12, 3)
    ax.set_xlabel('frequency [kHz]')
    ax.set_ylabel('periodogram (normalised)')
    ax.legend(loc='upper right', frameon=False)
    fig.tight_layout()
    return fig


def interactive_spectrum_figure(data):
    import plotly.graph_objects as go

    f_kHz = data['f_kHz']
    exact_f = data['exact_f_Hz']
    f_rf = data['f_rf_Hz']
    fig = go.Figure()

    fig.add_trace(
        go.Scatter(
            x=f_kHz,
            y=np.maximum(data['Sx'], 1e-13),
            name='x (radial, sag + excess micromotion)',
            line=dict(color=COLOURS['blue'], width=1.4),
            hovertemplate='f = %{x:.3f} kHz<br>S<sub>x</sub> / S<sub>max</sub> = %{y:.3e}<extra></extra>',
        )
    )
    fig.add_trace(
        go.Scatter(
            x=f_kHz,
            y=np.maximum(data['Sz'], 1e-13),
            name='z (axial)',
            line=dict(color=COLOURS['orange'], width=1.4),
            hovertemplate='f = %{x:.3f} kHz<br>S<sub>z</sub> / S<sub>max</sub> = %{y:.3e}<extra></extra>',
        )
    )

    fx, fz, fr = exact_f[0] / 1e3, exact_f[2] / 1e3, f_rf / 1e3
    marks = [
        (fx, 'Ω<sub>x</sub>/2π', 0.96),
        (fz, 'Ω<sub>z</sub>/2π', 0.96),
        (fr - fz, 'f<sub>rf</sub> − Ω<sub>z</sub>/2π', 0.78),
        (fr - fx, 'f<sub>rf</sub> − Ω<sub>x</sub>/2π', 0.66),
        (fr, 'f<sub>rf</sub>', 0.96),
        (fr + fx, 'f<sub>rf</sub> + Ω<sub>x</sub>/2π', 0.66),
        (fr + fz, 'f<sub>rf</sub> + Ω<sub>z</sub>/2π', 0.78),
    ]
    for f0, label, y_dom in marks:
        fig.add_vline(x=float(f0), line_color=rgba_str(COLOURS['grey'], 0.65), line_width=1.0, line_dash='dot')
        fig.add_annotation(
            text=label,
            x=float(f0),
            y=y_dom,
            xref='x',
            yref='y domain',
            xanchor='left',
            yanchor='top',
            xshift=3,
            showarrow=False,
            font=dict(size=10.5, color=COLOURS['grey']),
            bgcolor='rgba(255,255,255,0.84)',
        )

    log_range = [-12.0, 0.5]
    fig.update_xaxes(title_text='frequency (kHz)', range=[0, 13])
    fig.update_yaxes(type='log', title_text='normalised periodogram', range=log_range)
    add_panel_titles(fig, ['Ring-trap spectrum under gravity: Floquet secular peaks, micromotion sidebands & f<sub>rf</sub> tone'])
    add_log_linear_toggle(fig, rows=(1,), log_ranges={1: log_range})
    return plotly_layout(fig, height=520, legend_y=1.07)


if __name__ == '__main__':
    import matplotlib.pyplot as plt

    FIGURES.mkdir(parents=True, exist_ok=True)
    stab = compute_stability()
    fig1 = static_stability_figure(stab)
    out1 = FIGURES / 'paul_trap_stability.png'
    fig1.savefig(out1, dpi=240, bbox_inches='tight')
    plt.close(fig1)
    print('wrote', out1)

    spec = compute_spectrum(use_cache=False)
    save_spectrum_cache(spec)
    fig2 = static_spectrum_figure(spec)
    out2 = FIGURES / 'paul_trap_spectrum.png'
    fig2.savefig(out2, dpi=240, bbox_inches='tight')
    plt.close(fig2)
    print('wrote', out2, 'and', SPECTRUM_CACHE)
