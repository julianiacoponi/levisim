"""
Quickstart: two particles in one cavity, and how to read the homodyne spectrum of the cavity output

    python docs/guide/scripts/quickstart_homodyne.py

Writes two figures into docs/guide/figures/ (about 10 s):

quickstart_homodyne.png (the README's first figure)
    (a) the homodyne spectrum, with the bare trap frequencies and the four normal modes marked;
        the colour under the curve mixes the colours of the four motions in proportion to what
        each contributes to the light, g² S_qq
    (b) the displacement spectrum of each motion, which shows who moves in each peak

quickstart_detuning.png
    (a) the homodyne spectrum as the cavity detuning is swept
    (b) the steady-state phonon occupancy of each motion over the same sweep
"""
import sys
from pathlib import Path

import numpy as np
import matplotlib.pyplot as plt
from matplotlib.colors import LogNorm, to_rgb

sys.path.insert(0, str(Path(__file__).resolve().parent / 'showcase'))
from common import (  # noqa: E402
    COLOURS,
    PLOT_DATA,
    add_log_baseline_fill,
    add_log_linear_toggle,
    add_panel_titles,
    colormap_to_plotly,
    panel_colorbar,
    plotly_layout,
    quiet_console,
    rgba_str,
    save,
    setup_matplotlib,
    stacked_panels,
)

from levisim.analysis.gaussian_states import mean_phonon_numbers  # noqa: E402
from levisim.core.constants import kB, ħ  # noqa: E402
from levisim.core.units import degrees, kHz  # noqa: E402
from levisim.multiphysics.covariance import dimension_covariance, steady_state_covariance  # noqa: E402
from levisim.multiphysics.enums import QuantumLinearTheoryMethod  # noqa: E402
from levisim.multiphysics.multitrap import MultiTrap  # noqa: E402
from levisim.multiphysics.utils.shelf import DEFAULT_cavity_kwargs, DEFAULT_gas_kwargs  # noqa: E402

FIGURES = Path(__file__).resolve().parents[1] / 'figures'
LAM = QuantumLinearTheoryMethod.LINEAR_AMPLIFIER_MODEL
# one colour per motion, the same in every panel
MOTION_COLOURS = {'x1': COLOURS['blue'], 'y1': COLOURS['red'], 'x2': COLOURS['teal'], 'y2': COLOURS['orange']}
DETUNINGS = -np.arange(200, 1001, 5.0)  # Δ/2π in kHz, for the sweep


def quickstart_system(Δ=DEFAULT_cavity_kwargs['Δ'], ω_range=np.arange(125, 165, 0.02) * kHz):
    """
    Two particles, each moving in x and y, in one red-detuned cavity (Δ = -2π × 450 kHz by default)

    The second tweezer's phase is set to 30°, since with its built-in 90° (any phase difference of
    about 54-126°) this system is linearly unstable and MultiTrap logs a WARNING.
    """
    return MultiTrap(
        num_traps=2,
        Cartesian_axes_per_trap=2,
        gas_kwargs=DEFAULT_gas_kwargs,
        cavity_kwargs={**DEFAULT_cavity_kwargs, 'Δ': Δ},
        φn_dict={2: 30*degrees},
        ω_range=ω_range,  # kHz ≡ 2π × 10³ rad/s, so this grid is angular
    )


def mechanical_modes(mtrap):
    """Frequency and linewidth (FWHM), both /2π in kHz, of the mechanical normal modes, lowest frequency first"""
    λ = mtrap.drift_eigenvalues
    λ = λ[λ.imag > 0]
    λ = λ[np.argsort(-λ.real)][:len(mtrap.dimensions)]  # the cavity mode is the most damped one
    λ = λ[np.argsort(λ.imag)]
    return λ.imag / kHz, -2 * λ.real / kHz


def phonon_occupancies(mtrap):
    """Steady-state 〈b†b〉 of each motion, from the Lyapunov equation, as {label: n}"""
    labels = list(mtrap.dimensions)
    V = steady_state_covariance(mtrap)
    return dict(zip(labels, mean_phonon_numbers(dimension_covariance(mtrap, V, labels))))


def latex(label):
    """'x1' -> 'x_1'"""
    return f'{label[0]}_{label[1:]}'


def width_text(Γ):
    """A linewidth in kHz as text, in Hz below 0.2 kHz"""
    return f'{1e3 * Γ:.0f} Hz wide' if Γ < 0.2 else f'{Γ:.2g} kHz wide'


def spectrum_figure(mtrap):
    f = mtrap.ω_range / kHz
    S_hh = mtrap.homodyne_spectrum(LAM)
    _, S_qq = mtrap.all_position_power_spectra(LAM)  # in units of each motion's zero-point variance
    f_mode, Γ_mode = mechanical_modes(mtrap)
    Ω = {label: dim.Ω / kHz for label, dim in mtrap.dimensions.items()}

    fig, (ax1, ax2) = plt.subplots(
        2, 1, figsize=(9, 7.2), sharex=True, gridspec_kw=dict(height_ratios=[1.3, 1], hspace=0.05),
    )

    # (a) the colour under the curve: the motions' colours mixed by their share of g² S_qq
    floor, top = 0.6, 6e5
    share = np.array([mtrap.dimensions[label].g**2 * S_qq[label] for label in MOTION_COLOURS])
    rgb = np.einsum('jn,jc->nc', share / share.sum(axis=0), np.array([to_rgb(c) for c in MOTION_COLOURS.values()]))
    image = ax1.imshow(rgb[None], extent=(f[0], f[-1], floor, top), aspect='auto', alpha=0.55, zorder=1)
    under_the_curve = ax1.fill_between(f, floor, S_hh, color='none')
    image.set_clip_path(under_the_curve.get_paths()[0], transform=ax1.transData)
    ax1.semilogy(f, S_hh, color='k', lw=1.6, zorder=3)
    ax1.axhline(1, color=COLOURS['grey'], ls='--', lw=1, zorder=2)
    ax1.text(f[0] + 0.4, 1.1, 'shot noise', color=COLOURS['grey'], fontsize=10, va='bottom')

    # the bare trap frequencies, and the shift of each mode from them
    arrow_height = 2.6e4
    for label, colour in MOTION_COLOURS.items():
        ax1.plot([Ω[label]] * 2, [5e4, 1.6e5], color=colour, lw=3.5, solid_capstyle='butt', zorder=4)
        ax1.text(Ω[label], 2e5, f'$\\Omega_{{{latex(label)}}}$', color=colour, va='bottom', fontsize=14,
                 ha={'y1': 'right', 'y2': 'left'}.get(label, 'center'))
    for label, mode in (('y1', 0), ('y2', 1), ('x2', 2), ('x1', 3)):
        ax1.annotate('', xy=(f_mode[mode], arrow_height), xytext=(Ω[label], arrow_height), zorder=4,
                     arrowprops=dict(arrowstyle='-|>', color=MOTION_COLOURS[label], lw=1.6, shrinkA=0, shrinkB=0))
    ax1.text(0.5 * (Ω['x2'] + f_mode[3]), arrow_height, 'optical\nspring', ha='center', va='center', fontsize=10)
    ax1.text(f_mode[0] - 0.5, arrow_height, 'the cavity\nhybridises\n$y_1$ and $y_2$', ha='right', va='center', fontsize=10)

    # the four normal modes
    peak = np.interp(f_mode, f, S_hh)
    notes = (
        ('bright $y$ mode', (f[0] + 0.5, 3.5e2), 'left'),
        ('dark $y$ mode', (f_mode[1] + 1.2, 2.6e3), 'left'),
        ('$x_2$ mode', (f_mode[2] - 3.3, 6e2), 'center'),
        ('$x_1$ mode', (f_mode[3] + 1.1, 2.2e3), 'left'),
    )
    for mode, (name, position, align) in enumerate(notes):
        ax1.annotate(
            f'{name}\n{f_mode[mode]:.1f} kHz, {width_text(Γ_mode[mode])}', xy=(f_mode[mode], 0.75 * peak[mode]), xytext=position,
            ha=align, va='center', fontsize=10.5, arrowprops=dict(arrowstyle='-', color='k', lw=0.8, shrinkA=2, shrinkB=1),
        )
    ax1.set_ylim(floor, top)
    ax1.set_ylabel(r'homodyne $S_{hh}(\omega)$ (shot-noise units)')
    ax1.text(0.012, 0.95, '(a)', transform=ax1.transAxes, va='top', fontsize=14)

    # (b) who moves in each peak
    for label, colour in MOTION_COLOURS.items():
        ax2.semilogy(f, S_qq[label], color=colour, lw=1.9, label=f'${latex(label)}$')
    for axis in (ax1, ax2):
        for mode_frequency in f_mode:
            axis.axvline(mode_frequency, color='k', lw=0.6, ls=':', alpha=0.45, zorder=0)
    ax2.legend(ncol=2, loc='upper center', bbox_to_anchor=(0.46, 0.99), frameon=False, fontsize=13, columnspacing=1.5, handlelength=1.6)
    ax2.text(f_mode[0], 1.2e-2, 'both $y$ motions\nmove in both $y$ modes', ha='center', va='bottom', fontsize=10.5)
    ax2.text(f_mode[3] + 1.4, 1.2, 'each $x$ mode is\nmostly one particle', ha='left', va='center', fontsize=10.5)
    ax2.set_ylim(6e-6, 20)
    ax2.set_xlim(f[0], f[-1])
    ax2.set_xlabel(r'$\omega / 2\pi$ (kHz)')
    ax2.set_ylabel(r'displacement $S_{qq}(\omega)$ ($x_\mathrm{zpf}^2$ per rad/s)')
    ax2.text(0.012, 0.95, '(b)', transform=ax2.transAxes, va='top', fontsize=14)
    fig.subplots_adjust(left=0.1, right=0.985, top=0.985, bottom=0.085)
    return fig


def detuning_sweep(detunings=DETUNINGS, ω_range=np.arange(120, 165, 0.05) * kHz):
    """Homodyne spectra and phonon occupancies of the quickstart system for each detuning Δ/2π [kHz]"""
    spectra = np.empty((len(detunings), len(ω_range)))
    occupancies = {label: np.empty(len(detunings)) for label in MOTION_COLOURS}
    for row, Δ in enumerate(detunings):
        mtrap = quickstart_system(Δ=Δ * kHz, ω_range=ω_range)
        assert mtrap.is_stable, f'unstable at Δ/2π = {Δ} kHz'
        spectra[row] = mtrap.homodyne_spectrum(LAM)
        for label, n in phonon_occupancies(mtrap).items():
            occupancies[label][row] = n
    return dict(detunings=detunings, ω_range=ω_range, spectra=spectra, occupancies=occupancies)


def detuning_figure(sweep, mtrap):
    f = sweep['ω_range'] / kHz
    detuning = -sweep['detunings']
    here = -mtrap.cavity.Δ / kHz
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11, 4.5), gridspec_kw=dict(width_ratios=[1.25, 1]))

    mesh = ax1.pcolormesh(f, detuning, sweep['spectra'], norm=LogNorm(1, 1e4), cmap='magma', shading='nearest', rasterized=True)
    bar = fig.colorbar(mesh, ax=ax1, pad=0.02, extend='max')
    bar.set_label(r'homodyne $S_{hh}(\omega)$ (shot-noise units)')
    ax1.axhline(here, color='w', ls='--', lw=1.2)
    ax1.text(f[0] + 1, here + 12, 'the quickstart', color='w', fontsize=10.5, va='bottom')
    for label, colour in MOTION_COLOURS.items():
        Ω = mtrap.dimensions[label].Ω / kHz
        ax1.plot([Ω] * 2, [detuning.max() - 45, detuning.max()], color=colour, lw=3.5, solid_capstyle='butt')
    ax1.text(mtrap.dimensions['y1'].Ω / kHz - 1, detuning.max() - 22, 'bare frequencies', color='w', fontsize=10.5, va='center', ha='right')
    ax1.set_xlabel(r'$\omega / 2\pi$ (kHz)')
    ax1.set_ylabel(r'cavity detuning $-\Delta / 2\pi$ (kHz)')
    ax1.text(0.02, 0.96, '(a)', transform=ax1.transAxes, va='top', fontsize=14, color='w')

    height = 0  # of the previous label, so that the labels at the right-hand end do not overlap
    for label in sorted(MOTION_COLOURS, key=lambda label: sweep['occupancies'][label][-1]):
        n, colour = sweep['occupancies'][label], MOTION_COLOURS[label]
        ax2.semilogy(detuning, n, color=colour, lw=2.2)
        height = max(n[-1], 1.16 * height)
        ax2.text(detuning[-1] + 12, height, f'${latex(label)}$', color=colour, va='center', fontsize=13)
        ax2.plot(here, np.interp(here, detuning, n), 'o', color=colour, ms=6, mec='k', mew=0.6, zorder=3)
    ax2.axvline(here, color=COLOURS['grey'], ls='--', lw=1.2, zorder=0)
    n_y2 = sweep['occupancies']['y2']
    ax2.annotate(
        '$y_2$ holds most of the dark mode,\nwhich the cavity hardly damps', xy=(detuning[70], n_y2[70]), xytext=(0.3, 0.9),
        textcoords='axes fraction', ha='left', va='top', fontsize=10.5, arrowprops=dict(arrowstyle='-', color='k', lw=0.8, shrinkA=2, shrinkB=2),
    )
    n_bath = np.mean([mtrap.gas.T * kB / (ħ * dim.Ω) for dim in mtrap.dimensions.values()])
    exponent = int(np.floor(np.log10(n_bath)))
    ax2.text(0.97, 0.05, f'gas alone, at {mtrap.gas.T:.0f} K: $n \\approx {n_bath / 10**exponent:.0f} \\times 10^{exponent}$',
             transform=ax2.transAxes, ha='right', fontsize=10.5)
    ax2.set_xlim(detuning[0], detuning[-1] + 75)
    ax2.set_xlabel(r'cavity detuning $-\Delta / 2\pi$ (kHz)')
    ax2.set_ylabel('phonon occupancy of each motion')
    ax2.text(0.035, 0.95, '(b)', transform=ax2.transAxes, va='top', fontsize=14)
    fig.tight_layout()
    return fig


DETUNING_CACHE = PLOT_DATA / 'cavity_detuning_sweep.npz'


def compute_homodyne(quick=False):
    """Compute the quickstart 2x2 homodyne & displacement spectra."""
    quiet_console()
    step = 0.08 if quick else 0.04
    mtrap = quickstart_system(ω_range=np.arange(125, 165, step) * kHz)
    S_hh = mtrap.homodyne_spectrum(LAM)
    _, S_qq = mtrap.all_position_power_spectra(LAM)
    f_mode, Γ_mode = mechanical_modes(mtrap)
    Ω = {label: dim.Ω / kHz for label, dim in mtrap.dimensions.items()}
    g = {label: dim.g for label, dim in mtrap.dimensions.items()}
    return dict(
        f=mtrap.ω_range / kHz,
        S_hh=S_hh,
        S_qq=S_qq,
        f_mode=f_mode,
        Γ_mode=Γ_mode,
        Ω=Ω,
        g=g,
    )


def interactive_homodyne_figure(data):
    import plotly.graph_objects as go

    fig = stacked_panels(row_heights=[0.54, 0.46], shared_xaxes=True)
    f = data['f']
    S_hh = data['S_hh']
    S_qq = data['S_qq']
    f_mode, Γ_mode = data['f_mode'], data['Γ_mode']
    Ω = data['Ω']
    y_floor = 0.6

    # Per-mode share of g^2 S_qq for hover tooltip
    labels = list(MOTION_COLOURS)
    shares = np.array([data['g'][lb]**2 * S_qq[lb] for lb in labels])
    shares = shares / np.maximum(shares.sum(axis=0, keepdims=True), 1e-30) * 100.0
    dom_idx = np.argmax(shares, axis=0)
    dom_name = [labels[i] for i in dom_idx]
    dom_pct = shares[dom_idx, np.arange(len(f))]

    add_log_baseline_fill(
        fig,
        f,
        S_hh,
        y_floor,
        rgba_str(COLOURS['blue'], 0.16),
        row=1,
        col=1,
        name='homodyne S<sub>hh</sub>',
        showlegend=False,
        line=dict(color='#111827', width=1.8),
        meta={'ink': True},
        customdata=np.column_stack([dom_pct]),
        text=dom_name,
        hovertemplate=(
            'ω/2π = %{x:.2f} kHz<br>'
            'S<sub>hh</sub> = %{y:.3g} (shot-noise units)<br>'
            'dominant motion: %{text} (%{customdata[0]:.0f}%)<extra></extra>'
        ),
    )

    fig.add_hline(y=1.0, line_color=COLOURS['grey'], line_width=1.1, line_dash='dash', row=1, col=1)
    fig.add_annotation(
        text='shot noise (S<sub>hh</sub> = 1)',
        xref='x',
        yref='y',
        x=float(f[0] + 0.6),
        y=float(np.log10(1.25)),
        xanchor='left',
        yanchor='bottom',
        showarrow=False,
        font=dict(size=11, color=COLOURS['grey']),
    )

    # Bare trap frequency ticks at top of Panel (a)
    for label, colour in MOTION_COLOURS.items():
        fig.add_trace(
            go.Scatter(
                x=[Ω[label], Ω[label]],
                y=[6e4, 2.2e5],
                mode='lines',
                line=dict(color=colour, width=3.2),
                showlegend=False,
                hovertemplate=f'bare Ω<sub>{label}</sub>/2π = {Ω[label]:.2f} kHz<extra></extra>',
            ),
            row=1,
            col=1,
        )

    mode_names = ('bright y', 'dark y', 'x₂', 'x₁')
    peaks = np.interp(f_mode, f, S_hh)
    for idx, (mname, fm, gm, pk) in enumerate(zip(mode_names, f_mode, Γ_mode, peaks)):
        fig.add_vline(x=float(fm), line_color=rgba_str(COLOURS['grey'], 0.35), line_width=0.9, line_dash='dot', row=1, col=1)
        fig.add_vline(x=float(fm), line_color=rgba_str(COLOURS['grey'], 0.35), line_width=0.9, line_dash='dot', row=2, col=1)
        ay = -36 if idx % 2 == 0 else -50
        ax = -32 if idx == 0 else (34 if idx in (1, 3) else -28)
        fig.add_annotation(
            text=f'{mname}<br>{fm:.1f} kHz ({width_text(gm)})',
            x=float(fm),
            y=float(np.log10(max(pk, 1.0))),
            ax=ax,
            ay=ay,
            xref='x',
            yref='y',
            showarrow=True,
            arrowhead=2,
            arrowcolor='#111827',
            font=dict(size=10.5),
            bgcolor='rgba(255,255,255,0.84)',
        )

    # Panel (b): displacement spectra of each motion
    for label, colour in MOTION_COLOURS.items():
        sub = f'{label[0]}<sub>{label[1:]}</sub>'
        fig.add_trace(
            go.Scatter(
                x=f,
                y=S_qq[label],
                name=sub,
                line=dict(color=colour, width=1.9),
                hovertemplate=f'ω/2π = %{{x:.2f}} kHz<br>S<sub>qq</sub>({sub}) = %{{y:.3e}} x<sub>zpf</sub>²/(rad/s)<extra></extra>',
            ),
            row=2,
            col=1,
        )

    log_r1 = [float(np.log10(y_floor)), float(np.log10(6e5))]
    log_r2 = [float(np.log10(6e-6)), float(np.log10(20.0))]
    fig.update_yaxes(type='log', title_text='homodyne S<sub>hh</sub> (shot-noise units)', range=log_r1, row=1, col=1)
    fig.update_yaxes(type='log', title_text='displacement S<sub>qq</sub> (x<sub>zpf</sub>²/(rad/s))', range=log_r2, row=2, col=1)
    fig.update_xaxes(title_text='ω/2π (kHz)', range=[float(f[0]), float(f[-1])], row=2, col=1)
    add_panel_titles(fig, ['(a) Cavity homodyne spectrum S<sub>hh</sub>(ω) (φ₁ = 0°, φ₂ = 30°)', '(b) Individual displacement spectra S<sub>qq</sub>(ω)'])
    add_log_linear_toggle(fig, rows=(1, 2), log_ranges={1: log_r1, 2: log_r2})
    return plotly_layout(fig, height=820, legend_y=1.05)


def compute_detuning(quick=False, use_cache=True):
    """Compute (or load cached) detuning sweep of homodyne spectra and steady-state phonon occupancies."""
    if not quick and use_cache and DETUNING_CACHE.is_file():
        z = np.load(DETUNING_CACHE)
        return dict(
            detunings=z['detunings'],
            ω_range=z['ω_range'],
            spectra=z['spectra'],
            occupancies={lb: z[f'occ_{lb}'] for lb in MOTION_COLOURS},
            bare={lb: float(z[f'bare_{lb}']) for lb in MOTION_COLOURS},
            Δ_default=float(z['Δ_default']),
            n_bath=float(z['n_bath']),
        )
    quiet_console()
    det = -np.arange(200, 1001, 40.0 if quick else 10.0)
    ω = np.arange(120, 165, 0.25 if quick else 0.1) * kHz
    sweep = detuning_sweep(detunings=det, ω_range=ω)
    mtrap = quickstart_system(ω_range=ω[:1])
    sweep['bare'] = {lb: mtrap.dimensions[lb].Ω / kHz for lb in MOTION_COLOURS}
    sweep['Δ_default'] = -mtrap.cavity.Δ / kHz
    sweep['n_bath'] = float(np.mean([mtrap.gas.T * kB / (ħ * dim.Ω) for dim in mtrap.dimensions.values()]))
    return sweep


def save_detuning_cache(sweep):
    PLOT_DATA.mkdir(parents=True, exist_ok=True)
    arrays = dict(
        detunings=sweep['detunings'],
        ω_range=sweep['ω_range'],
        spectra=sweep['spectra'].astype(np.float32),
        Δ_default=np.array(sweep['Δ_default']),
        n_bath=np.array(sweep['n_bath']),
    )
    for lb in MOTION_COLOURS:
        arrays[f'occ_{lb}'] = sweep['occupancies'][lb]
        arrays[f'bare_{lb}'] = np.array(sweep['bare'][lb])
    np.savez_compressed(DETUNING_CACHE, **arrays)


def interactive_detuning_figure(data):
    import plotly.graph_objects as go

    fig = stacked_panels(row_heights=[0.54, 0.46])
    f = data['ω_range'] / kHz
    detuning = -data['detunings']
    here = data['Δ_default']
    # Stride frequency axis on the 2D heatmap to <= 180 columns so the fragment stays < 120 KB.
    f_step = max(1, len(f) // 160)
    log_S = np.log10(np.clip(data['spectra'][:, ::f_step], 1.0, 1e4))

    fig.add_trace(
        go.Heatmap(
            x=f[::f_step],
            y=detuning,
            z=log_S,
            zmin=0.0,
            zmax=4.0,
            colorscale=colormap_to_plotly('magma', 15),
            colorbar=panel_colorbar(
                fig,
                'homodyne S<sub>hh</sub> (shot-noise)',
                row=1,
                tickvals=[0, 1, 2, 3, 4],
                ticktext=['1', '10', '10²', '10³', '≥10⁴'],
            ),
            hovertemplate='ω/2π = %{x:.2f} kHz<br>−Δ/2π = %{y:.0f} kHz<br>log₁₀ S<sub>hh</sub> = %{z:.2f}<extra></extra>',
            showlegend=False,
        ),
        row=1,
        col=1,
    )
    fig.add_hline(y=here, line_color='#ffffff', line_width=1.3, line_dash='dash', row=1, col=1)
    fig.add_annotation(
        text=f'quickstart (−Δ/2π = {here:.0f} kHz)',
        xref='x',
        yref='y',
        x=float(f[0] + 1.0),
        y=float(here + 14),
        xanchor='left',
        yanchor='bottom',
        showarrow=False,
        font=dict(size=11, color='#ffffff'),
    )

    for label, colour in MOTION_COLOURS.items():
        sub = f'{label[0]}<sub>{label[1:]}</sub>'
        n = data['occupancies'][label]
        fig.add_trace(
            go.Scatter(
                x=detuning,
                y=n,
                name=sub,
                line=dict(color=colour, width=2.2),
                hovertemplate=f'−Δ/2π = %{{x:.0f}} kHz<br>⟨b†b⟩({sub}) = %{{y:.1f}}<extra></extra>',
            ),
            row=2,
            col=1,
        )
        n_here = float(np.interp(here, detuning, n))
        fig.add_trace(
            go.Scatter(
                x=[here],
                y=[n_here],
                mode='markers',
                showlegend=False,
                marker=dict(color=colour, size=7, line=dict(color='#111827', width=0.8)),
                meta={'ink_marker_border': True},
                hovertemplate=f'quickstart {sub}: ⟨b†b⟩ = {n_here:.1f}<extra></extra>',
            ),
            row=2,
            col=1,
        )

    fig.add_vline(x=here, line_color=COLOURS['grey'], line_width=1.2, line_dash='dash', row=2, col=1)
    fig.add_annotation(
        text='y₂ holds most of the dark mode<br>(weakly damped by the cavity)',
        xref='x2 domain',
        yref='y2 domain',
        x=0.98,
        y=0.95,
        xanchor='right',
        yanchor='top',
        showarrow=False,
        font=dict(size=11),
        bgcolor='rgba(255,255,255,0.84)',
    )

    fig.update_xaxes(title_text='ω/2π (kHz)', row=1, col=1)
    fig.update_yaxes(title_text='cavity detuning −Δ/2π (kHz)', row=1, col=1)
    fig.update_xaxes(title_text='cavity detuning −Δ/2π (kHz)', row=2, col=1)
    fig.update_yaxes(type='log', title_text='steady-state phonons ⟨b†b⟩', row=2, col=1)
    add_panel_titles(fig, ['(a) Homodyne spectrum S<sub>hh</sub>(ω, Δ) vs cavity detuning', '(b) Steady-state phonon occupancy ⟨b†b⟩ (dark-mode cooling bottleneck)'])
    add_log_linear_toggle(fig, rows=(2,))
    return plotly_layout(fig, height=840, legend_y=1.05)


def main():
    quiet_console()
    setup_matplotlib()
    mtrap = quickstart_system()
    mtrap.info

    f_mode, Γ_mode = mechanical_modes(mtrap)
    print('normal modes: ' + ', '.join(f'{f:.2f} kHz ({1e3 * Γ:.0f} Hz wide)' for f, Γ in zip(f_mode, Γ_mode)))
    print('bare frequencies: ' + ', '.join(f'{label} {dim.Ω / kHz:.2f} kHz' for label, dim in mtrap.dimensions.items()))
    print('occupancies: ' + ', '.join(f'{label} {n:.0f}' for label, n in phonon_occupancies(mtrap).items()))
    print('written', save(spectrum_figure(mtrap), 'quickstart_homodyne', dpi=240, folder=FIGURES))

    sweep = compute_detuning(use_cache=False)
    save_detuning_cache(sweep)
    for label, n in sweep['occupancies'].items():
        print(f'{label}: lowest occupancy {n.min():.0f} at Δ/2π = {sweep["detunings"][n.argmin()]:.0f} kHz')
    print('written', save(detuning_figure(sweep, mtrap), 'quickstart_detuning', dpi=240, folder=FIGURES))


if __name__ == '__main__':
    main()
