"""
Worked example for docs/guide/cavity_simulations.md.

Simulates the shelf 1x2 system (one particle, x and y, shelf.DEFAULT_cavity_kwargs) with the exact
linear CavitySimulation, records a homodyne, a heterodyne (Ω_het/2π = 1 MHz) and both positions,
and compares their averaged PSDs with the symmetrised MultiTrap spectra; then lets the unstable
2x2 system (φ2 = 90°) grow from zero and fits its growth rate.

    python docs/guide/scripts/cavity_simulation_example.py

Writes docs/guide/figures/cavity_simulation_psd.png (240 DPI) and
docs/_plot_data/cavity_simulation_psd.npz.
"""
import sys
import time
import warnings
from pathlib import Path

import numpy as np

DOCS_DIR = Path(__file__).resolve().parents[2]
EXT_DIR = DOCS_DIR / '_ext'
PLOT_DATA = DOCS_DIR / '_plot_data'
if str(EXT_DIR) not in sys.path:
    sys.path.insert(0, str(EXT_DIR))

from plotly_style import (  # noqa: E402
    COLOURS,
    add_log_linear_toggle,
    add_panel_titles,
    decimate_envelope,
    plotly_layout,
    rgba_str,
    stacked_panels,
)

from levisim.core.units import Hz, kHz, ms, μs  # noqa: E402
from levisim.core.warnings import LevisimWarning  # noqa: E402
from levisim.multiphysics.enums.quantum_linear_theory_method import (  # noqa: E402
    QuantumLinearTheoryMethod,
)
from levisim.multiphysics.multitrap import MultiTrap  # noqa: E402
from levisim.multiphysics.utils import shelf  # noqa: E402
from levisim.simulation import Heterodyne, Homodyne, Position  # noqa: E402

FIGURES = Path(__file__).resolve().parents[1] / 'figures'
NAME = 'cavity_simulation_psd'
CACHE_FILE = PLOT_DATA / f'{NAME}.npz'
LAM = QuantumLinearTheoryMethod.LINEAR_AMPLIFIER_MODEL


def _at(mtrap, ω, spectrum):
    old = mtrap.ω_range
    mtrap.ω_range = np.asarray(ω)
    try:
        return spectrum()
    finally:
        mtrap.ω_range = old


def _symmetrised(mtrap, f, spectrum):
    ω = 2 * np.pi * f
    S = _at(mtrap, np.concatenate([ω, -ω]), spectrum)
    return S[:len(f)], S[len(f):], (S[:len(f)] + S[len(f):]) / 2


def compute(quick=False, use_cache=True):
    """Compute (or load cached) 1x2 cavity simulation PSDs and unstable 2x2 growth trace."""
    if not quick and use_cache and CACHE_FILE.is_file():
        z = np.load(CACHE_FILE)
        return {k: z[k] for k in z.files}

    # panel (d) shows the growth of an unstable system
    warnings.filterwarnings('ignore', '.*have a positive real part', LevisimWarning)
    warnings.filterwarnings('ignore', 'Simulating a linearly unstable system', LevisimWarning)
    mtrap = MultiTrap(
        num_traps=1,
        Cartesian_axes_per_trap=2,
        cavity_kwargs=shelf.DEFAULT_cavity_kwargs,
        gas_kwargs=shelf.DEFAULT_gas_kwargs,
    )
    Ωhet = 1e6 * Hz
    n_samples = 2**15 if quick else 2**20
    n_traj = 4 if quick else 16
    segments = 4 if quick else 16
    sim = mtrap.simulate(
        num_samples=n_samples,
        Δt=0.1 * μs,
        seed=2026,
        num_trajectories=n_traj,
        detection=[Homodyne(), Heterodyne(Ωhet=Ωhet), Position('x1'), Position('y1')],
    )

    f, S_hom = sim.averaged_psd('homodyne', num_segments=segments)
    band = (f > 20e3) & (f < 390e3)
    f_band = f[band]
    _, _, sym_hom = _symmetrised(mtrap, f_band, lambda: mtrap.homodyne_spectrum(LAM))
    sinc2 = np.sinc(f_band * sim.Δt)**2

    pos = {}
    for label in ('x1', 'y1'):
        _, S_x = sim.averaged_psd(label, num_segments=segments)
        *_, Sq = _symmetrised(mtrap, f_band, lambda label=label: mtrap.position_power_spectrum(label, LAM))
        pos[f'sim_{label}'] = S_x[band]
        pos[f'th_{label}'] = Sq * mtrap.dimensions[label].zpf**2 * sinc2

    f_het, S_het = sim.averaged_psd('heterodyne', num_segments=segments)
    band_het = (f_het > 500e3) & (f_het < 1500e3)
    f_het_b = f_het[band_het]
    het_theory = sim.record_spectrum('heterodyne', f_het_b)

    unstable = MultiTrap(
        num_traps=2,
        Cartesian_axes_per_trap=2,
        cavity_kwargs=shelf.DEFAULT_cavity_kwargs,
        gas_kwargs=shelf.DEFAULT_gas_kwargs,
    )
    grow_steps = 8_000 if quick else 40_000
    grow = unstable.simulate(
        num_samples=grow_steps,
        seed=1,
        num_trajectories=4 if quick else 16,
        initial_state='zero',
        store_state=True,
        detection=[Position('x1')],
    )
    eigenvalues, left = np.linalg.eig(grow.system.A.T)
    mode = np.argmax(eigenvalues.real)
    power = np.mean(np.abs(grow.states @ left[:, mode])**2, axis=0)
    t = np.arange(power.size) * grow.Δt
    late = t > (0.3e-3 if quick else 1.5e-3)
    poly = np.polyfit(t[late], np.log(np.maximum(power[late], 1e-30)), 1)
    rate = poly[0] / 2
    fit = np.exp(np.polyval(poly, t))

    # Decimate the dense growth trace for compact caching while keeping exact shape
    t_ms_d, power_d = decimate_envelope(t / ms, power, max_bins=400)
    _, fit_d = decimate_envelope(t / ms, fit, max_bins=400)

    return dict(
        f_kHz=f_band / 1e3,
        S_hom=S_hom[band],
        S_hom_th=sym_hom * sinc2,
        f_het_kHz=f_het_b / 1e3,
        S_het=S_het[band_het],
        S_het_th=het_theory,
        t_ms=t_ms_d,
        power=power_d,
        fit=fit_d,
        rate=np.array(rate),
        max_growth_rate=np.array(unstable.max_growth_rate),
        **pos,
    )


def save_cache(data):
    PLOT_DATA.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(CACHE_FILE, **{k: np.asarray(v, dtype=np.float32) if np.asarray(v).ndim > 0 else v for k, v in data.items()})


def static_figure(data):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    from levisim.core.plotting import set_plt_rcParams_to_xmgrace_style

    set_plt_rcParams_to_xmgrace_style()
    fig, axes = plt.subplots(2, 2, figsize=(11.2, 8.2))

    ax = axes[0, 0]
    ax.semilogy(data['f_kHz'], data['S_hom'], color='0.65', lw=0.9, label='simulation')
    ax.semilogy(data['f_kHz'], data['S_hom_th'], 'k', lw=1.4, label=r'MultiTrap $\frac{1}{2}[S(\omega)+S(-\omega)]\mathrm{sinc}^2$')
    ax.set_xlabel('frequency (kHz)')
    ax.set_ylabel(r'$S_{hh}$ (shot-noise units)')
    ax.set_title(r'(a) homodyne, $\theta = 45^\circ$', loc='left', fontsize=11)
    ax.legend(fontsize=8.5, frameon=True, framealpha=0.88, loc='upper right')

    ax = axes[0, 1]
    for label, colour in (('x1', COLOURS['blue']), ('y1', COLOURS['red'])):
        ax.semilogy(data['f_kHz'], data[f'sim_{label}'], color=colour, alpha=0.35, lw=0.9)
        ax.semilogy(data['f_kHz'], data[f'th_{label}'], color=colour, lw=1.5, label=label)
    ax.set_xlabel('frequency (kHz)')
    ax.set_ylabel(r'position PSD (m$^2$/Hz)')
    ax.set_title('(b) positions $x_1, y_1$ (light: simulation)', loc='left', fontsize=11)
    ax.legend(fontsize=9, frameon=True, framealpha=0.88, loc='upper right')

    ax = axes[1, 0]
    ax.semilogy(data['f_het_kHz'], data['S_het'], color='0.65', lw=0.9, label='simulation')
    ax.semilogy(data['f_het_kHz'], data['S_het_th'], 'k', lw=1.4, label='exact sampled spectrum')
    ax.axvline(1e3, color='0.75', lw=1, ls='--', zorder=0)
    ax.set_xlabel('frequency (kHz)')
    ax.set_ylabel(r'$S_\mathrm{het}$ (shot-noise units)')
    ax.set_title(r'(c) heterodyne, $\Omega_\mathrm{het}/2\pi = 1$ MHz', loc='left', fontsize=11)
    ax.legend(fontsize=8.5, frameon=True, framealpha=0.88, loc='upper right')

    ax = axes[1, 1]
    rate = float(data['rate'])
    th_rate = float(data['max_growth_rate'])
    ax.semilogy(data['t_ms'], data['power'], color='0.45', lw=1.5, label=r'$\langle|c(t)|^2\rangle$, 16 trajectories')
    ax.semilogy(data['t_ms'], data['fit'], '--', color=COLOURS['red'], lw=1.4, label=fr'fit: {rate:.0f} s$^{{-1}}$ (theory {th_rate:.0f})')
    ax.set_xlabel('time (ms)')
    ax.set_ylabel('least-stable mode power')
    ax.set_title(r'(d) unstable 2×2 ($\phi_2 = 90^\circ$) from zero', loc='left', fontsize=11)
    ax.legend(fontsize=8.5, frameon=True, framealpha=0.88, loc='lower right')

    fig.tight_layout()
    return fig


def interactive_figure(data):
    import plotly.graph_objects as go

    fig = stacked_panels(rows=4, row_heights=[0.26, 0.26, 0.25, 0.23], vertical_spacing=0.085)

    # Panel (a) Homodyne
    fig.add_trace(
        go.Scatter(
            x=data['f_kHz'],
            y=data['S_hom'],
            name='simulation',
            legendgroup='sim',
            line=dict(color=rgba_str(COLOURS['grey'], 0.65), width=1.1),
            hovertemplate='f = %{x:.2f} kHz<br>S<sub>hh</sub> (sim) = %{y:.3g}<extra></extra>',
        ),
        row=1,
        col=1,
    )
    fig.add_trace(
        go.Scatter(
            x=data['f_kHz'],
            y=data['S_hom_th'],
            name='exact theory (sym. × sinc²)',
            legendgroup='th',
            line=dict(color='#111827', width=1.8),
            meta={'ink': True},
            hovertemplate='f = %{x:.2f} kHz<br>S<sub>hh</sub> (theory) = %{y:.3g}<extra></extra>',
        ),
        row=1,
        col=1,
    )

    # Panel (b) Positions x1, y1
    for label, col in (('x1', COLOURS['blue']), ('y1', COLOURS['red'])):
        sub = f'{label[0]}<sub>{label[1:]}</sub>'
        fig.add_trace(
            go.Scatter(
                x=data['f_kHz'],
                y=data[f'sim_{label}'],
                name=f'{sub} (sim)',
                legendgroup=label,
                showlegend=False,
                line=dict(color=rgba_str(col, 0.4), width=1.1),
                hovertemplate=f'f = %{{x:.2f}} kHz<br>S({sub}) sim = %{{y:.3e}} m²/Hz<extra></extra>',
            ),
            row=2,
            col=1,
        )
        fig.add_trace(
            go.Scatter(
                x=data['f_kHz'],
                y=data[f'th_{label}'],
                name=f'{sub} position PSD',
                legendgroup=label,
                line=dict(color=col, width=1.8),
                hovertemplate=f'f = %{{x:.2f}} kHz<br>S({sub}) theory = %{{y:.3e}} m²/Hz<extra></extra>',
            ),
            row=2,
            col=1,
        )

    # Panel (c) Heterodyne
    fig.add_trace(
        go.Scatter(
            x=data['f_het_kHz'],
            y=data['S_het'],
            name='heterodyne (sim)',
            legendgroup='sim',
            showlegend=False,
            line=dict(color=rgba_str(COLOURS['grey'], 0.65), width=1.1),
            hovertemplate='f = %{x:.1f} kHz<br>S<sub>het</sub> (sim) = %{y:.3g}<extra></extra>',
        ),
        row=3,
        col=1,
    )
    fig.add_trace(
        go.Scatter(
            x=data['f_het_kHz'],
            y=data['S_het_th'],
            name='heterodyne (theory)',
            legendgroup='th',
            showlegend=False,
            line=dict(color='#111827', width=1.8),
            meta={'ink': True},
            hovertemplate='f = %{x:.1f} kHz<br>S<sub>het</sub> (theory) = %{y:.3g}<extra></extra>',
        ),
        row=3,
        col=1,
    )
    fig.add_vline(x=1000.0, line_color=COLOURS['grey'], line_width=1.0, line_dash='dash', row=3, col=1)

    # Panel (d) Unstable 2x2 growth
    rate = float(data['rate'])
    th_rate = float(data['max_growth_rate'])
    fig.add_trace(
        go.Scatter(
            x=data['t_ms'],
            y=data['power'],
            name='unstable ⟨|c(t)|²⟩ (16 traj.)',
            line=dict(color=COLOURS['teal'], width=1.8),
            hovertemplate='t = %{x:.3f} ms<br>⟨|c(t)|²⟩ = %{y:.3e}<extra></extra>',
        ),
        row=4,
        col=1,
    )
    fig.add_trace(
        go.Scatter(
            x=data['t_ms'],
            y=data['fit'],
            name=f'exp fit: {rate:.0f} s⁻¹ (theory {th_rate:.0f})',
            line=dict(color=COLOURS['orange'], width=1.8, dash='dash'),
            hovertemplate='t = %{x:.3f} ms<br>fit = %{y:.3e}<extra></extra>',
        ),
        row=4,
        col=1,
    )

    fig.update_xaxes(title_text='frequency (kHz)', row=1, col=1)
    fig.update_yaxes(type='log', title_text='S<sub>hh</sub> (shot-noise)', row=1, col=1)
    fig.update_xaxes(title_text='frequency (kHz)', row=2, col=1)
    fig.update_yaxes(type='log', title_text='position PSD (m²/Hz)', row=2, col=1)
    fig.update_xaxes(title_text='frequency (kHz)', row=3, col=1)
    fig.update_yaxes(type='log', title_text='S<sub>het</sub> (shot-noise)', row=3, col=1)
    fig.update_xaxes(title_text='time (ms)', row=4, col=1)
    fig.update_yaxes(type='log', title_text='mode power', row=4, col=1)

    add_panel_titles(
        fig,
        [
            '(a) Homodyne record (θ = 45°): simulation vs exact theory',
            '(b) Position PSDs x₁ and y₁ (m²/Hz): simulation vs exact theory',
            '(c) Heterodyne record (Ω<sub>het</sub>/2π = 1 MHz): asymmetric mechanical sidebands',
            '(d) Unstable 2×2 system (φ₂ = 90°) exponential growth from zero',
        ],
    )
    add_log_linear_toggle(fig, rows=(1, 2, 3, 4))
    return plotly_layout(fig, height=1220, legend_y=1.03)


if __name__ == '__main__':
    import matplotlib.pyplot as plt

    start = time.time()
    data = compute(use_cache=False)
    save_cache(data)
    print(f'computed in {time.time() - start:.1f} s (cached to {CACHE_FILE})')
    fig = static_figure(data)
    FIGURES.mkdir(parents=True, exist_ok=True)
    out = FIGURES / f'{NAME}.png'
    fig.savefig(out, dpi=240, bbox_inches='tight')
    plt.close(fig)
    print('wrote', out)
