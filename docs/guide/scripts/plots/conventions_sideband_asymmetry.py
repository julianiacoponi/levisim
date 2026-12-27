"""
Interactive figure for docs/concepts/conventions.md:
Two-sided S_qq(ω) showing Stokes (+Ω, weight n+1) vs anti-Stokes (-Ω, weight n) sideband asymmetry
and Parseval normalisation ∫ S_qq(ω) dω/(2π) = 2n + 1.
"""
import sys
import warnings
from pathlib import Path

import numpy as np

DOCS_DIR = Path(__file__).resolve().parents[3]
EXT_DIR = DOCS_DIR / '_ext'
if str(EXT_DIR) not in sys.path:
    sys.path.insert(0, str(EXT_DIR))

from plotly_style import (  # noqa: E402
    COLOURS,
    add_log_baseline_fill,
    add_log_linear_toggle,
    add_panel_titles,
    plotly_layout,
    rgba_str,
)

from levisim.core.units import kHz, mbar  # noqa: E402
from levisim.core.warnings import LevisimWarning  # noqa: E402
from levisim.multiphysics.covariance import steady_state_covariance  # noqa: E402
from levisim.multiphysics.enums import QuantumLinearTheoryMethod as Q  # noqa: E402
from levisim.multiphysics.multitrap import MultiTrap  # noqa: E402
from levisim.multiphysics.utils.shelf import DEFAULT_cavity_kwargs, DEFAULT_gas_kwargs  # noqa: E402

NAME = 'conventions_sideband_asymmetry'


def compute(quick=False):
    """Low-phonon red-detuned cavity mode where Stokes (+Ω) vs anti-Stokes (-Ω) asymmetry is clearly visible."""
    # one motion is enough to show its two sidebands
    warnings.filterwarnings('ignore', '.*the axes y1 are left out', LevisimWarning)
    # Use ultra-high vacuum (1e-9 mbar) so cavity cools near the ground state (n ~ 1-2) and asymmetry is dramatic!
    gas_uhv = dict(DEFAULT_gas_kwargs, P=1e-9 * mbar)
    cav = dict(DEFAULT_cavity_kwargs, Δ=-156.3 * kHz)
    step = 0.25 if quick else 0.1
    f_kHz = np.arange(-240.0, 240.0 + 1e-9, step)
    ω_range = f_kHz * kHz
    mtrap = MultiTrap(
        num_traps=1,
        Cartesian_axes_per_trap=1,
        ω_range=ω_range,
        gas_kwargs=gas_uhv,
        cavity_kwargs=cav,
        photon_recoil=False,
    )
    psd, _ = mtrap.all_position_power_spectra(Q.LINEAR_AMPLIFIER_MODEL)
    S_qq = psd[:, 0]
    V = steady_state_covariance(mtrap)
    q2 = float(V[2, 2].real)
    n_ph = (q2 - 1.0) / 2.0

    # Peak frequencies (around ±Ω_eff)
    pos = f_kHz > 0
    neg = f_kHz < 0
    f_plus = float(f_kHz[pos][np.argmax(S_qq[pos])])
    S_plus = float(np.max(S_qq[pos]))
    f_minus = float(f_kHz[neg][np.argmax(S_qq[neg])])
    S_minus = float(np.max(S_qq[neg]))

    return dict(
        f_kHz=f_kHz,
        S_qq=S_qq,
        q2=q2,
        n_ph=n_ph,
        f_plus=f_plus,
        S_plus=S_plus,
        f_minus=f_minus,
        S_minus=S_minus,
    )


def interactive_figure(data):
    import plotly.graph_objects as go

    fig = go.Figure()
    f = data['f_kHz']
    S = data['S_qq']
    y_floor = max(float(np.min(S)) * 0.5, 1e-10)

    # Split negative (anti-Stokes) and positive (Stokes) halves for visual clarity
    neg = f <= 0
    pos = f >= 0
    add_log_baseline_fill(
        fig,
        f[neg],
        S[neg],
        y_floor,
        rgba_str(COLOURS['blue'], 0.22),
        row=1,
        col=1,
        name=f'anti-Stokes (ω < 0, weight n ≈ {data["n_ph"]:.2f})',
        line=dict(color=COLOURS['blue'], width=2.2),
        hovertemplate='ω/2π = %{x:+.2f} kHz<br>S<sub>qq</sub> = %{y:.3e} x<sub>zpf</sub>²/Hz<extra>anti-Stokes</extra>',
    )
    add_log_baseline_fill(
        fig,
        f[pos],
        S[pos],
        y_floor,
        rgba_str(COLOURS['red'], 0.22),
        row=1,
        col=1,
        name=f'Stokes (ω > 0, weight n + 1 ≈ {data["n_ph"] + 1:.2f})',
        line=dict(color=COLOURS['red'], width=2.2),
        hovertemplate='ω/2π = %{x:+.2f} kHz<br>S<sub>qq</sub> = %{y:.3e} x<sub>zpf</sub>²/Hz<extra>Stokes</extra>',
    )
    fig.add_vline(x=0, line_color='#334155', line_width=1.1, line_dash='dash')

    ratio = data['S_plus'] / data['S_minus']
    fig.add_annotation(
        text=(
            f'Stokes / anti-Stokes = {ratio:.2f} ≈ (n + 1)/n<br>'
            f'∫ S<sub>qq</sub> dω/2π = ⟨q²⟩ = 2n + 1 = {data["q2"]:.2f}'
        ),
        xref='x domain',
        yref='y domain',
        x=0.5,
        y=0.95,
        xanchor='center',
        yanchor='top',
        showarrow=False,
        font=dict(size=11.5),
        bgcolor='rgba(255,255,255,0.84)',
    )

    log_range = [float(np.log10(y_floor)), float(np.log10(data['S_plus'] * 3.0))]
    fig.update_xaxes(title_text='ω / 2π (kHz)', range=[float(f[0]), float(f[-1])])
    fig.update_yaxes(type='log', title_text='two-sided S<sub>qq</sub>(ω) (x<sub>zpf</sub>²/Hz)', range=log_range)
    add_panel_titles(fig, ['Two-sided quantum position spectrum S<sub>qq</sub>(ω): Stokes (+Ω) vs anti-Stokes (−Ω) asymmetry'])
    add_log_linear_toggle(fig, rows=(1,), log_ranges={1: log_range})
    return plotly_layout(fig, height=500, legend_y=1.08)
