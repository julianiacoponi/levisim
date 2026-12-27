"""
Figures and numbers of the nonlinear model in docs/guide/cavity_simulations.md.

    python docs/guide/scripts/cavity_nonlinear_example.py

Computes the unstable 2x2 nonlinear growth and saturation figure
(docs/guide/figures/cavity_nonlinear_growth.png at 240 DPI and
docs/_plot_data/cavity_nonlinear_growth.npz).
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
    stacked_panels,
)

from levisim.core.units import ms, nm, μs  # noqa: E402
from levisim.core.warnings import LevisimWarning  # noqa: E402
from levisim.multiphysics.multitrap import MultiTrap  # noqa: E402
from levisim.multiphysics.utils import shelf  # noqa: E402
from levisim.physics.bead import Bead  # noqa: E402
from levisim.simulation import CavitySimulation, Homodyne  # noqa: E402
from levisim.simulation.nonlinear_cavity import NonlinearCavityModel  # noqa: E402

FIGURES = Path(__file__).resolve().parents[1] / 'figures'
NAME = 'cavity_nonlinear_growth'
CACHE_FILE = PLOT_DATA / f'{NAME}.npz'

VARIANTS = [
    ('full', 'full nonlinear model', {}),
    ('harmonic', 'harmonic tweezer', {'linearised_terms': ('elements',)}),
    ('linear_cs', 'linear coherent scattering', {'linearised_terms': ('coherent_scattering', 'cavity')}),
    ('z_thermal', 'full, z thermal at start', {'z_thermal': True}),
]


def _physical(num_traps, axes, Φ=None, **kwargs):
    if Φ is not None:
        kwargs['beads'] = [Bead(r=(60.1 + 0.1 * i) * nm, Φ=Φ[i]) for i in range(num_traps)]
    return MultiTrap(
        num_traps=num_traps,
        Cartesian_axes_per_trap=axes,
        cavity_kwargs=shelf.DEFAULT_cavity_kwargs,
        gas_kwargs=kwargs.pop('gas_kwargs', shelf.DEFAULT_gas_kwargs),
        **kwargs,
    )


def _energies(sim):
    s = sim.states
    return 0.25 * (s[..., 2::2]**2 + s[..., 3::2]**2)


def compute(quick=False, use_cache=True):
    """Compute (or load cached) unstable 2x2 nonlinear growth curves and y1/z1 energy transfer."""
    if not quick and use_cache and CACHE_FILE.is_file():
        z = np.load(CACHE_FILE)
        return {k: z[k] for k in z.files}

    # the figure shows how an unstable system grows and saturates
    warnings.filterwarnings('ignore', '.*have a positive real part', LevisimWarning)
    warnings.filterwarnings('ignore', 'Simulating a linearly unstable system', LevisimWarning)
    # with linear coherent scattering nothing stops the growth
    warnings.filterwarnings('ignore', '.*nonlinear simulation diverged', LevisimWarning)
    mtrap22 = _physical(2, 2)
    λ = float(mtrap22.max_growth_rate)
    K_traj = 2 if quick else 4
    T_steps = 15_000 if quick else 120_000

    def unstable_run(z_thermal=False, **kwargs):
        model = NonlinearCavityModel(mtrap22, linearised_terms=kwargs.get('linearised_terms', ()))
        u0 = np.zeros((K_traj, model.n))
        if z_thermal:
            rng = np.random.default_rng(102)
            for p in range(model.num_particles):
                iz = 2 + 6 * p + 4
                variance = model.diffusion_per_axis[p, 2] / (2 * model.Γ[p, 2])
                u0[:, iz:iz + 2] = rng.standard_normal((K_traj, 2)) * np.sqrt(variance)
        return CavitySimulation(
            mtrap22,
            model='nonlinear',
            num_samples=T_steps,
            Δt=0.1 * μs,
            seed=2,
            num_trajectories=K_traj,
            initial_state=u0,
            store_state=True,
            detection=[Homodyne()],
            **kwargs,
        )

    out = dict(λ=np.array(λ), t_max_ms=np.array(T_steps * 0.1 * μs / ms))
    full_sim = None
    for key, _, kwargs in VARIANTS:
        with np.errstate(over='ignore', invalid='ignore'):
            sim = unstable_run(**kwargs)
            E = _energies(sim)
        Exy = E[..., [0, 1, 3, 4]].sum(-1)
        t_ms = np.arange(Exy.shape[1]) * sim.Δt / ms
        with np.errstate(invalid='ignore', divide='ignore'):
            valid = np.isfinite(Exy) & (Exy > 0)
            log_E = np.where(valid, np.log(np.where(valid, Exy, 1.0)), 0.0)
            count = valid.sum(axis=0)
            mean_E = np.where(count > 0, np.exp(np.divide(log_E.sum(axis=0), np.maximum(count, 1))), np.nan)
        mean_E[~(mean_E < 1e30)] = np.nan   # far off the axis: linear coherent scattering grows without limit
        td, ed = decimate_envelope(t_ms, mean_E, max_bins=350)
        out[f't_{key}'] = td
        out[f'E_{key}'] = ed
        if key == 'full':
            full_sim = sim

    zpf = full_sim.nonlinear_model.zpf.ravel()
    r = full_sim.states[0, :, 2::2] * zpf
    t_full = np.arange(r.shape[0]) * full_sim.Δt
    if quick:
        window = slice(0, r.shape[0])
    else:
        window = slice(int(2.5 * ms / full_sim.Δt), int(9.0 * ms / full_sim.Δt))
    tw_ms = t_full[window] / ms
    ty_ms, y1_nm = decimate_envelope(tw_ms, r[window, 1] / nm, max_bins=750)
    tz_ms, z1_nm = decimate_envelope(tw_ms, r[window, 2] / nm, max_bins=750)
    out['t_y1'] = ty_ms
    out['y1_nm'] = y1_nm
    out['t_z1'] = tz_ms
    out['z1_nm'] = z1_nm
    return out


def save_cache(data):
    PLOT_DATA.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(CACHE_FILE, **{k: np.asarray(v, dtype=np.float32) if np.asarray(v).ndim > 0 else v for k, v in data.items()})


def static_figure(data):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    from levisim.core.plotting import set_plt_rcParams_to_xmgrace_style

    set_plt_rcParams_to_xmgrace_style()
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11.4, 4.4))
    colours = ['black', COLOURS['blue'], COLOURS['orange'], COLOURS['green']]
    for (key, label, _), col in zip(VARIANTS, colours):
        ax1.semilogy(data[f't_{key}'], data[f'E_{key}'], color=col, lw=1.4, label=label)
    λ = float(data['λ'])
    guide_t = np.linspace(0.6, 3.2, 20) * ms
    ax1.semilogy(guide_t / ms, 3e3 * np.exp(2 * λ * (guide_t - guide_t[0])), 'k--', lw=1.1,
                 label=r'$\propto e^{2\lambda t}$, $\lambda$ = max_growth_rate')
    ax1.set_ylim(1, 1e11)
    ax1.set_xlim(0, float(data['t_max_ms']))
    ax1.set_xlabel('time [ms]')
    ax1.set_ylabel('x and y energy of both beads [phonons]')
    ax1.legend(frameon=True, framealpha=0.92, fontsize=8.5, loc='lower right')
    ax1.set_title('(a) growth, then saturation', loc='left', fontsize=11)

    ax2.plot(data['t_y1'], data['y1_nm'], color=COLOURS['blue'], lw=0.6, label='$y_1$')
    ax2.plot(data['t_z1'], data['z1_nm'], color=COLOURS['red'], lw=0.8, label='$z_1$')
    y_abs = max(float(np.nanmax(np.abs(data['y1_nm']))), float(np.nanmax(np.abs(data['z1_nm']))))
    ax2.set_ylim(-1.12 * y_abs, 1.28 * y_abs)
    ax2.set_xlabel('time [ms]')
    ax2.set_ylabel('displacement from equilibrium [nm]')
    ax2.legend(frameon=True, framealpha=0.92, fontsize=9, loc='upper left', ncol=2)
    ax2.set_title('(b) energy moves from y into z', loc='left', fontsize=11)
    fig.tight_layout()
    return fig


def interactive_figure(data):
    import plotly.graph_objects as go

    fig = stacked_panels(rows=2, row_heights=[0.52, 0.48])
    styles = [
        ('full', 'full nonlinear model', '#111827', True),
        ('harmonic', 'harmonic tweezer', COLOURS['blue'], False),
        ('linear_cs', 'linear coherent scattering', COLOURS['orange'], False),
        ('z_thermal', 'full, z thermal at start', COLOURS['green'], False),
    ]
    for key, label, col, is_ink in styles:
        kw = dict(meta={'ink': True}) if is_ink else {}
        fig.add_trace(
            go.Scatter(
                x=data[f't_{key}'],
                y=data[f'E_{key}'],
                name=label,
                line=dict(color=col, width=1.9),
                hovertemplate=f'{label}<br>t = %{{x:.2f}} ms<br>E<sub>xy</sub> = %{{y:.2e}} phonons<extra></extra>',
                **kw,
            ),
            row=1,
            col=1,
        )

    λ = float(data['λ'])
    guide_t = np.linspace(0.6, 3.2, 20) * ms
    fig.add_trace(
        go.Scatter(
            x=guide_t / ms,
            y=3e3 * np.exp(2 * λ * (guide_t - guide_t[0])),
            name=f'∝ exp(2λt), λ = {λ:.0f} s⁻¹',
            line=dict(color='#111827', width=1.4, dash='dash'),
            meta={'ink': True},
            hovertemplate='linear growth guide<br>t = %{x:.2f} ms<extra></extra>',
        ),
        row=1,
        col=1,
    )

    fig.add_trace(
        go.Scatter(
            x=data['t_y1'],
            y=data['y1_nm'],
            name='y₁ displacement',
            line=dict(color=COLOURS['blue'], width=1.0),
            hovertemplate='t = %{x:.3f} ms<br>y₁ = %{y:+.1f} nm<extra></extra>',
        ),
        row=2,
        col=1,
    )
    fig.add_trace(
        go.Scatter(
            x=data['t_z1'],
            y=data['z1_nm'],
            name='z₁ displacement',
            line=dict(color=COLOURS['red'], width=1.2),
            hovertemplate='t = %{x:.3f} ms<br>z₁ = %{y:+.1f} nm<extra></extra>',
        ),
        row=2,
        col=1,
    )

    log_r1 = [0.0, 11.0]
    fig.update_xaxes(title_text='time (ms)', range=[0, float(data['t_max_ms'])], row=1, col=1)
    fig.update_yaxes(type='log', title_text='x + y energy (phonons)', range=log_r1, row=1, col=1)
    fig.update_xaxes(title_text='time (ms)', row=2, col=1)
    fig.update_yaxes(title_text='displacement from eq. (nm)', row=2, col=1)
    add_panel_titles(fig, ['(a) Unstable 2×2 growth & nonlinear saturation across model variants', '(b) Energy transfer from y₁ into z₁ (envelope-decimated trajectory)'])
    add_log_linear_toggle(fig, rows=(1,), log_ranges={1: log_r1})
    return plotly_layout(fig, height=820, legend_y=1.06)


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
