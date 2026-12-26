"""
Figure of docs/concepts/rotation.md: libration PSD of RigidBodySimulation against analytic thermal
Lorentzian and MultiTrap (both RWA and Brownian bath).

    python docs/concepts/scripts/rotation_figures.py

Writes docs/concepts/figures/rotation_libration_psd.png (240 DPI) and
docs/_plot_data/rotation_libration_psd.npz.
"""
import sys
import warnings
from pathlib import Path

import numpy as np
from scipy.signal import welch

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
)

from levisim.core.constants import kB  # noqa: E402
from levisim.core.units import mbar, nm  # noqa: E402
from levisim.core.warnings import LevisimWarning  # noqa: E402
from levisim.multiphysics.enums.quantum_linear_theory_method import (  # noqa: E402
    QuantumLinearTheoryMethod as Q,
)
from levisim.multiphysics.multitrap import MultiTrap  # noqa: E402
from levisim.physics import Gas, Spheroid, Trap, Tweezer  # noqa: E402
from levisim.physics.particle import body_axis_to_quaternion  # noqa: E402
from levisim.simulation import RigidBodySimulation  # noqa: E402

FIGURES = Path(__file__).resolve().parents[1] / 'figures'
NAME = 'rotation_libration_psd'
CACHE_FILE = PLOT_DATA / f'{NAME}.npz'


def compute(quick=False, use_cache=True):
    """Compute (or load cached) libration PSD from RigidBodySimulation, analytic Lorentzian, and MultiTrap."""
    if not quick and use_cache and CACHE_FILE.is_file():
        z = np.load(CACHE_FILE)
        return {k: z[k] for k in z.files}
    # the libration γ does not couple to the motion along y
    warnings.filterwarnings('ignore', '.*the axes y1 are left out', LevisimWarning)
    # at 3 K and 10 mbar the damping formula is off by up to a half; all four curves use the same damping
    warnings.filterwarnings('ignore', '.*the gas is too dense', LevisimWarning)
    gas = Gas(P=10 * mbar, T=3.0)
    particle = Spheroid(a=70 * nm, b=50 * nm, orientation=body_axis_to_quaternion((0, 1, 0)))
    trap = Trap(tweezer=Tweezer(), particle=particle, gas=gas)
    Ωγ, Γγ, I = trap.Ωθ['γ'], trap.Γrot_j['γ'], trap.Ij['γ']
    Δt = 5e-9
    n_samples = 40_000 if quick else 400_000
    burn = 2_000 if quick else 20_000
    nperseg = 2**12 if quick else 2**15
    sim = RigidBodySimulation(trap=trap, num_samples=n_samples, Δt=Δt, seed=2)
    tilt = -sim.lab_directions((0, 0, 1))[burn:, 0]
    f, G = welch(tilt, fs=1 / Δt, nperseg=nperseg)
    mask = (f > 500e3) & (f < 1200e3)
    f_sel = f[mask]
    ω = 2 * np.pi * f_sel
    S_τ = 2 * kB * gas.T * Γγ * I
    G_theory = 2 * S_τ / I**2 / ((Ωγ**2 - ω**2)**2 + (Γγ * ω)**2)

    ω_range = 2 * np.pi * np.linspace(500e3, 1200e3, 351 if quick else 1401)
    p1 = Spheroid(a=70 * nm, b=50 * nm, orientation=body_axis_to_quaternion((0, 1, 0)))
    mt_rwa = MultiTrap(
        num_traps=1,
        Cartesian_axes_per_trap=('x', 'α', 'γ'),
        beads=[p1],
        gas_kwargs={'P': 10 * mbar, 'T': 3.0},
        ω_range=ω_range,
        photon_recoil=False,
    )
    G_mt_rwa = 2 * mt_rwa.position_power_spectrum('γ1', Q.LINEAR_AMPLIFIER_MODEL, zpf_scaled=False)

    p2 = Spheroid(a=70 * nm, b=50 * nm, orientation=body_axis_to_quaternion((0, 1, 0)))
    mt_br = MultiTrap(
        num_traps=1,
        Cartesian_axes_per_trap=('x', 'α', 'γ'),
        beads=[p2],
        gas_kwargs={'P': 10 * mbar, 'T': 3.0},
        ω_range=ω_range,
        photon_recoil=False,
        brownian_bath=True,
    )
    G_mt_br = 2 * mt_br.position_power_spectrum('γ1', Q.LINEAR_AMPLIFIER_MODEL, zpf_scaled=False)

    return dict(
        f_sim_kHz=f_sel / 1e3,
        G_sim=G[mask],
        G_theory=G_theory,
        f_mt_kHz=ω_range / (2 * np.pi * 1e3),
        G_mt_rwa=G_mt_rwa,
        G_mt_br=G_mt_br,
        Ωγ_kHz=np.array(Ωγ / (2 * np.pi * 1e3)),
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
    fig, ax = plt.subplots(figsize=(7.2, 4.6))
    ax.semilogy(data['f_sim_kHz'], data['G_sim'], color=COLOURS['blue'], lw=1.2, alpha=0.85, label='RigidBodySimulation (Welch)')
    ax.semilogy(data['f_sim_kHz'], data['G_theory'], '--', color='k', lw=1.5, label=r'Analytic Brownian Lorentzian')
    ax.semilogy(data['f_mt_kHz'], data['G_mt_br'], color=COLOURS['teal'], lw=1.6, alpha=0.9, label=r'MultiTrap $\gamma_1$ (brownian_bath=True)')
    ax.semilogy(data['f_mt_kHz'], data['G_mt_rwa'], ':', color=COLOURS['red'], lw=2.2, label=r'MultiTrap $\gamma_1$ (RWA bath)')
    ax.set_xlim(500, 1200)
    ax.set_xlabel('frequency [kHz]')
    ax.set_ylabel(r'$G_{\gamma\gamma}$ [rad$^2$/Hz]')
    ax.set_title('libration of a 70:50 nm spheroid, 10 mbar, 3 K gas', fontsize=11.5)
    ax.legend(frameon=False, fontsize=9)
    fig.tight_layout()
    return fig


def interactive_figure(data):
    import plotly.graph_objects as go

    fig = go.Figure()
    fig.add_trace(
        go.Scatter(
            x=data['f_sim_kHz'],
            y=data['G_sim'],
            name='RigidBodySimulation (Welch)',
            line=dict(color=COLOURS['blue'], width=1.4),
            hovertemplate='f = %{x:.1f} kHz<br>G<sub>γγ</sub> (sim) = %{y:.3e} rad²/Hz<extra></extra>',
        )
    )
    fig.add_trace(
        go.Scatter(
            x=data['f_sim_kHz'],
            y=data['G_theory'],
            name='Analytic Brownian Lorentzian',
            line=dict(color='#111827', width=1.8, dash='dash'),
            meta={'ink': True},
            hovertemplate='f = %{x:.1f} kHz<br>G<sub>γγ</sub> (theory) = %{y:.3e} rad²/Hz<extra></extra>',
        )
    )
    fig.add_trace(
        go.Scatter(
            x=data['f_mt_kHz'],
            y=data['G_mt_br'],
            name='MultiTrap γ₁ (brownian_bath=True)',
            line=dict(color=COLOURS['teal'], width=1.8),
            hovertemplate='f = %{x:.1f} kHz<br>G<sub>γγ</sub> (Brownian) = %{y:.3e} rad²/Hz<extra></extra>',
        )
    )
    fig.add_trace(
        go.Scatter(
            x=data['f_mt_kHz'],
            y=data['G_mt_rwa'],
            name='MultiTrap γ₁ (RWA bath — off-resonant wing differs)',
            line=dict(color=COLOURS['red'], width=2.2, dash='dot'),
            hovertemplate='f = %{x:.1f} kHz<br>G<sub>γγ</sub> (RWA) = %{y:.3e} rad²/Hz<extra></extra>',
        )
    )

    Ω_kHz = float(data['Ωγ_kHz'])
    fig.add_vline(x=Ω_kHz, line_color=COLOURS['grey'], line_width=1.0, line_dash='dot')
    fig.add_annotation(
        text=f'Ω<sub>γ</sub>/2π = {Ω_kHz:.1f} kHz',
        x=Ω_kHz,
        y=0.96,
        xref='x',
        yref='y domain',
        xanchor='left',
        yanchor='top',
        xshift=5,
        showarrow=False,
        font=dict(size=11, color=COLOURS['grey']),
        bgcolor='rgba(255,255,255,0.84)',
    )

    fig.update_xaxes(title_text='frequency (kHz)', range=[500, 1200])
    fig.update_yaxes(type='log', title_text='G<sub>γγ</sub> (rad²/Hz)')
    add_panel_titles(fig, ['Libration γ PSD of a 70:50 nm spheroid (10 mbar, 3 K): SDE vs Brownian & RWA linear theory'])
    add_log_linear_toggle(fig, rows=(1,))
    return plotly_layout(fig, height=540, legend_y=1.08)


if __name__ == '__main__':
    import matplotlib.pyplot as plt

    data = compute(use_cache=False)
    save_cache(data)
    fig = static_figure(data)
    FIGURES.mkdir(parents=True, exist_ok=True)
    out = FIGURES / f'{NAME}.png'
    fig.savefig(out, dpi=240, bbox_inches='tight')
    plt.close(fig)
    print('wrote', out, 'and', CACHE_FILE)
