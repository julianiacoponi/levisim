"""
Figures and numbers of the guide page "Magnetic levitation" (docs/guide/magnetic_levitation.md).

A pyrolytic-graphite and a bismuth microsphere between two NdFeB blocks with like poles facing
(a permanent-magnet quadrupole), with gravity along -z: the magnetic_trap_report of each, the
field map with the equilibria, and a time-domain simulation of the graphite sphere whose PSD peaks
are compared with the report's frequencies.

    python docs/guide/scripts/magnetic_levitation_example.py

Writes docs/guide/figures/magnetic_levitation_field.png, magnetic_levitation_psd.png (240 DPI),
and docs/_plot_data/magnetic_levitation_psd.npz.
"""
import sys
import time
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
    colormap_to_plotly,
    panel_colorbar,
    plotly_layout,
    rgba_str,
)

from levisim.core.constants import μ0  # noqa: E402
from levisim.core.units import Hz, mbar, μm  # noqa: E402
from levisim.physics import Sphere, Trap  # noqa: E402
from levisim.physics.fields import CuboidMagnet, FieldSum, Gravity, MagneticTrap  # noqa: E402
from levisim.physics.gas import Gas  # noqa: E402
from levisim.physics.materials import BISMUTH, NDFEB, PYROLYTIC_GRAPHITE  # noqa: E402
from levisim.simulation import FreeSpaceSimulation  # noqa: E402

FIGURES = Path(__file__).resolve().parents[1] / 'figures'
PSD_CACHE = PLOT_DATA / 'magnetic_levitation_psd.npz'

L = 500 * μm
GAP = 300 * μm


def make_source():
    B_r = float(NDFEB.magnetisation[2] * μ0)
    return FieldSum([
        CuboidMagnet((L, L, L), remanence=B_r, direction=(0, 0, 1), centre=(0, 0, -(GAP + L) / 2)),
        CuboidMagnet((L, L, L), remanence=B_r, direction=(0, 0, -1), centre=(0, 0, (GAP + L) / 2)),
    ])


def compute_field(quick=False):
    """Compute |B(x, 0, z)| field map and equilibria for pyrolytic graphite and bismuth spheres."""
    source = make_source()
    reports = {}
    for material in (PYROLYTIC_GRAPHITE, BISMUTH):
        trap = Trap(fields=[MagneticTrap(source), Gravity(direction=(0, 0, -1))], particle=Sphere(r=5 * μm, material=material))
        reports[material.name] = trap.magnetic_trap_report(r_guess=(0, 0, 0), scan_range=100 * μm)

    nx, nz = (61, 71) if quick else (121, 141)
    x = np.linspace(-140, 140, nx) * μm
    z = np.linspace(-170, 170, nz) * μm
    X, Z = np.meshgrid(x, z)
    B = np.linalg.norm(source.B(np.stack([X, 0 * X, Z], -1)), axis=-1)
    return dict(x_um=x / μm, z_um=z / μm, B=B, reports=reports, gap_um=GAP / μm)


def static_field_figure(data):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    from levisim.core.plotting import set_plt_rcParams_to_xmgrace_style

    set_plt_rcParams_to_xmgrace_style()
    x_um, z_um, B = data['x_um'], data['z_um'], data['B']
    X, Z = np.meshgrid(x_um, z_um)
    fig, ax = plt.subplots(figsize=(6.2, 4.8))
    im = ax.pcolormesh(X, Z, B, shading='auto', cmap='viridis')
    ax.contour(X, Z, B, levels=np.arange(0.1, 1.0, 0.1), colors='w', linewidths=0.6, alpha=0.8)
    for (name, rep), marker, col in zip(data['reports'].items(), ('+', 'x'), ('#ef4444', '#f472b6')):
        ax.plot(rep['equilibrium'][0] / μm, rep['equilibrium'][2] / μm, marker, color=col, ms=12, mew=2.2, label=name)
    half_gap = data['gap_um'] / 2
    ax.axhspan(half_gap, z_um[-1], color='0.65', alpha=0.72, zorder=3)
    ax.axhspan(z_um[0], -half_gap, color='0.65', alpha=0.72, zorder=3)
    ax.set_xlim(x_um[0], x_um[-1])
    ax.set_ylim(z_um[0], z_um[-1])
    ax.set_xlabel('x [μm]')
    ax.set_ylabel('z [μm]')
    ax.legend(loc='upper right', bbox_to_anchor=(0.98, 0.87), fontsize=9, framealpha=0.9)
    fig.colorbar(im, ax=ax, label='|B| [T]')
    fig.tight_layout()
    return fig


def interactive_field_figure(data):
    import plotly.graph_objects as go

    x_um, z_um, B = data['x_um'], data['z_um'], data['B']
    half_gap = data['gap_um'] / 2
    fig = go.Figure()

    fig.add_trace(
        go.Heatmap(
            x=x_um,
            y=z_um,
            z=B,
            colorscale=colormap_to_plotly('viridis', 15),
            colorbar=panel_colorbar(fig, '|B| (T)'),
            hovertemplate='x = %{x:.1f} μm<br>z = %{y:.1f} μm<br>|B| = %{z:.3f} T<extra></extra>',
            showlegend=False,
        )
    )
    # Light contour lines at 0.1..0.9 T (coarse stride to keep payload tiny)
    s = 2 if len(x_um) > 80 else 1
    fig.add_trace(
        go.Contour(
            x=x_um[::s],
            y=z_um[::s],
            z=B[::s, ::s],
            contours=dict(start=0.1, end=0.9, size=0.1, coloring='none'),
            line=dict(color='rgba(255,255,255,0.55)', width=1.0),
            showscale=False,
            hoverinfo='skip',
            showlegend=False,
        )
    )

    # Magnet blocks
    for y0, y1, label in ((half_gap, float(z_um[-1]), 'upper NdFeB magnet'), (float(z_um[0]), -half_gap, 'lower NdFeB magnet')):
        fig.add_hrect(y0=y0, y1=y1, fillcolor='rgba(148,163,184,0.68)', line_width=0)
        fig.add_annotation(
            text=label,
            x=0.0,
            y=0.5 * (y0 + y1),
            xref='x',
            yref='y',
            showarrow=False,
            font=dict(size=11, color='#111827'),
        )

    # Equilibrium markers with frequency callouts in hover
    styles = [
        (COLOURS['red'], 'cross', 'Pyrolytic graphite (5 μm)'),
        (COLOURS['magenta'], 'x', 'Bismuth (5 μm)'),
    ]
    for (name, rep), (col, sym, label) in zip(data['reports'].items(), styles):
        eq = rep['equilibrium'] / μm
        f_hz = rep['Ω_axes'] / Hz
        fig.add_trace(
            go.Scatter(
                x=[float(eq[0])],
                y=[float(eq[2])],
                mode='markers',
                name=label,
                marker=dict(color=col, size=12, symbol=sym, line=dict(color='#ffffff', width=1.5)),
                hovertemplate=(
                    f'<b>{label}</b><br>'
                    f'z<sub>eq</sub> = {eq[2]:.2f} μm<br>'
                    f'f<sub>x</sub> = {f_hz[0]:.1f} Hz, f<sub>y</sub> = {f_hz[1]:.1f} Hz, f<sub>z</sub> = {f_hz[2]:.1f} Hz<extra></extra>'
                ),
            )
        )

    fig.update_xaxes(title_text='x (μm)', range=[float(x_um[0]), float(x_um[-1])])
    fig.update_yaxes(title_text='z (μm)', range=[float(z_um[0]), float(z_um[-1])])
    add_panel_titles(fig, ['Magnetic field |B(x, 0, z)| between two NdFeB blocks & diamagnetic equilibria'])
    return plotly_layout(fig, height=560, legend_y=1.06)


def compute_psd(quick=False, use_cache=True):
    """Compute (or load cached) time-domain PSD of the levitated pyrolytic graphite sphere."""
    if not quick and use_cache and PSD_CACHE.is_file():
        z = np.load(PSD_CACHE)
        return dict(
            f=z['f'],
            S_x=z['S_x'],
            S_y=z['S_y'],
            S_z=z['S_z'],
            Ω_axes_Hz=z['Ω_axes_Hz'],
            Γ_Hz=float(z['Γ_Hz']),
        )
    source = make_source()
    particle = Sphere(r=5 * μm, material=PYROLYTIC_GRAPHITE)
    rep = Trap(fields=[MagneticTrap(source), Gravity(direction=(0, 0, -1))], particle=particle).magnetic_trap_report(
        r_guess=(0, 0, 0), scan_range=100 * μm
    )
    trap = Trap(
        fields=[MagneticTrap(source), Gravity(direction=(0, 0, -1))],
        particle=particle,
        gas=Gas(P=0.1 * mbar),
        β=0.0,
        linearisation_point=rep['equilibrium'],
    )
    n_samples = 4096 if quick else 40_000
    nperseg = 1024 if quick else 2**13
    sim = FreeSpaceSimulation(trap=trap, num_samples=n_samples, Δt=0.2e-3, RK_method='baoab',
                              X0=np.r_[rep['equilibrium'], 0, 0, 0], seed=7)
    sim.simulate_dynamics()
    out = dict(Ω_axes_Hz=rep['Ω_axes'] / Hz, Γ_Hz=float(trap.Γx / Hz))
    for axis in 'xyz':
        f, S = welch(sim.traces[axis].values, fs=1 / sim.Δt, nperseg=nperseg)
        sel = (f > 0) & (f <= 300.0)
        out['f'] = f[sel]
        out[f'S_{axis}'] = S[sel]
    return out


def save_psd_cache(data):
    PLOT_DATA.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(
        PSD_CACHE,
        f=data['f'],
        S_x=data['S_x'],
        S_y=data['S_y'],
        S_z=data['S_z'],
        Ω_axes_Hz=data['Ω_axes_Hz'],
        Γ_Hz=np.array(data['Γ_Hz']),
    )


def static_psd_figure(data):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    from levisim.core.plotting import set_plt_rcParams_to_xmgrace_style

    set_plt_rcParams_to_xmgrace_style()
    f = data['f']
    fig, ax = plt.subplots(figsize=(6.4, 4.0))
    for axis, col, ls, Ω in zip('xyz', (COLOURS['blue'], COLOURS['orange'], COLOURS['teal']), ('-', '--', '-'), data['Ω_axes_Hz']):
        ax.semilogy(f, data[f'S_{axis}'], color=col, lw=1.4, label=f'{axis} ({Ω:.1f} Hz)')
        ax.axvline(Ω, color=col, ls=ls, lw=0.9, alpha=0.8)
    ax.set_xlim(0, 300)
    ax.set_ylim(1e-21, 1e-13)
    ax.set_xlabel('frequency [Hz]')
    ax.set_ylabel('PSD [m²/Hz]')
    ax.legend(frameon=False, fontsize=9.5)
    fig.tight_layout()
    return fig


def interactive_psd_figure(data):
    import plotly.graph_objects as go

    f = data['f']
    Ω_hz = data['Ω_axes_Hz']
    fig = go.Figure()

    specs = [
        ('x', COLOURS['blue'], 'solid', f'x (radial, f<sub>x</sub> = {Ω_hz[0]:.1f} Hz)'),
        ('y', COLOURS['orange'], 'dash', f'y (radial, f<sub>y</sub> = {Ω_hz[1]:.1f} Hz — degenerate with x)'),
        ('z', COLOURS['teal'], 'solid', f'z (axial, f<sub>z</sub> = {Ω_hz[2]:.1f} Hz)'),
    ]
    for idx, (axis, col, dash, label) in enumerate(specs):
        fig.add_trace(
            go.Scatter(
                x=f,
                y=data[f'S_{axis}'],
                name=label,
                line=dict(color=col, width=1.8, dash=dash),
                hovertemplate=f'f = %{{x:.1f}} Hz<br>S<sub>{axis}{axis}</sub> = %{{y:.3e}} m²/Hz<br>report f<sub>{axis}</sub> = {Ω_hz[idx]:.1f} Hz<extra></extra>',
            )
        )
        fig.add_vline(
            x=float(Ω_hz[idx]),
            line_color=rgba_str(col, 0.7),
            line_width=1.1,
            line_dash='dot' if axis == 'y' else 'dash',
        )

    log_range = [-21.0, -13.0]
    fig.update_xaxes(title_text='frequency (Hz)', range=[0, 300])
    fig.update_yaxes(type='log', title_text='PSD (m²/Hz)', range=log_range)
    add_panel_titles(fig, ['Simulated Welch PSD of the 5 μm graphite sphere (0.1 mbar) vs report frequencies'])
    add_log_linear_toggle(fig, rows=(1,), log_ranges={1: log_range})
    return plotly_layout(fig, height=520, legend_y=1.08)


if __name__ == '__main__':
    import matplotlib.pyplot as plt

    FIGURES.mkdir(parents=True, exist_ok=True)
    field_data = compute_field()
    fig1 = static_field_figure(field_data)
    out1 = FIGURES / 'magnetic_levitation_field.png'
    fig1.savefig(out1, dpi=240, bbox_inches='tight')
    plt.close(fig1)
    print('wrote', out1)

    t0 = time.time()
    psd_data = compute_psd(use_cache=False)
    save_psd_cache(psd_data)
    print(f'simulation: {time.time() - t0:.1f} s, Γ/2π = {psd_data["Γ_Hz"]:.2f} Hz')
    fig2 = static_psd_figure(psd_data)
    out2 = FIGURES / 'magnetic_levitation_psd.png'
    fig2.savefig(out2, dpi=240, bbox_inches='tight')
    plt.close(fig2)
    print('wrote', out2, 'and', PSD_CACHE)
