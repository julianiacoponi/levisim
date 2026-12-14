"""
Figure of docs/concepts/stability.md: the two-mode model of avoided crossings, level attraction,
and exceptional points.

    python docs/concepts/scripts/stability_figures.py

Writes docs/concepts/figures/stability_two_mode_model.png.
"""
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np

from levisim.core.plotting import set_plt_rcParams_to_xmgrace_style

FIGURES = Path(__file__).resolve().parents[1] / 'figures'
set_plt_rcParams_to_xmgrace_style()

# dα/dt = M α with M = [[-iΩ1 - γ/2, -i g12], [-i g21, -iΩ2 - γ/2]]; eigenvalues
# λ± = -iΩ̄ - γ/2 ± sqrt(-(δ/2)² - g12·g21), δ = Ω1 - Ω2 (all rates in units of g)
δ = np.linspace(-4, 4, 801)
γ = 0.5
cases = {
    r'reciprocal: $g_{12}g_{21} = +g^2$': +1.0,
    r'dissipative: $g_{12}g_{21} = -g^2$': -1.0,
}
fig, axes = plt.subplots(2, 2, figsize=(9, 5.5), sharex=True)
for column, (title, product) in enumerate(cases.items()):
    root = np.sqrt(-(δ / 2)**2 - product + 0j)
    for sign, style in ((+1, '-'), (-1, '--')):
        λ = -γ / 2 + sign * root  # in the frame rotating at Ω̄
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
axes[0, 0].set_ylabel(r'$(\mathrm{Im}\,\lambda - \bar\Omega) / g$')
axes[1, 0].set_ylabel(r'$\mathrm{Re}\,\lambda / g$')
for ax in axes.flat:
    ax.set_xlim(δ[0], δ[-1])
for ax in axes[1]:
    ax.set_ylim(-1.4, 0.9)
fig.tight_layout()
fig.savefig(FIGURES / 'stability_two_mode_model.png', dpi=150)
