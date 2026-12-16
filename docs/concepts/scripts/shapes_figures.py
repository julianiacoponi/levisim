"""
Figure of docs/concepts/particles_and_materials.md: exact Mie theory against the dipole model.

    python docs/concepts/scripts/shapes_figures.py

Writes docs/concepts/figures/mie_vs_dipole.png (requires optional backend: pip install "levisim[mie]").
"""
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np

from levisim.core.plotting import set_plt_rcParams_to_xmgrace_style
from levisim.core.units import nm
from levisim.physics.bead import Bead
from levisim.physics.mie import compare_with_dipole
from levisim.physics.particle import Sphere

FIGURES = Path(__file__).resolve().parents[1] / 'figures'
set_plt_rcParams_to_xmgrace_style()

radii = np.geomspace(10, 1500, 120) * nm
comparisons = [compare_with_dipole(Sphere(r=r)) for r in radii]
for r in (Bead().r, 300 * nm, 1000 * nm):
    c = compare_with_dipole(Sphere(r=r))
    print(f'RESULT r = {r / nm:.1f} nm, kr = {c.x:.3f}: Re α_dipole/Re α_Mie - 1 = {c.polarisability_ratio - 1:+.3e}, '
          f'σ_sca dipole/Mie - 1 = {c.scattering_ratio - 1:+.3e}, scattering outside a₁ = {c.multipole_fraction:.3e}')

fig, axes = plt.subplots(1, 2, figsize=(10, 4))
ax = axes[0]
ax.loglog(radii / nm, [abs(c.polarisability_ratio - 1) for c in comparisons], label=r'$|\mathrm{Re}\,\alpha_\mathrm{dip}/\mathrm{Re}\,\alpha_\mathrm{Mie} - 1|$')
ax.loglog(radii / nm, [abs(c.scattering_ratio - 1) for c in comparisons], '--', label=r'$|\sigma_\mathrm{sca,dip}/\sigma_\mathrm{sca,Mie} - 1|$')
ax.set_xlabel('sphere radius $r$ [nm]')
ax.set_ylabel('relative difference')
ax.legend(frameon=False, loc='lower right')
ax = axes[1]
ax.loglog(radii / nm, [c.multipole_fraction for c in comparisons])
ax.set_xlabel('sphere radius $r$ [nm]')
ax.set_ylabel(r'fraction of $\sigma_\mathrm{sca}$ outside $a_1$')
for ax in axes:
    for r in (Bead().r, 300 * nm, 1000 * nm):
        ax.axvline(r / nm, color='0.6', lw=1, ls=':')
fig.tight_layout()
fig.savefig(FIGURES / 'mie_vs_dipole.png', dpi=150)
