"""
Figure of docs/concepts/rotation.md: libration PSD of RigidBodySimulation against analytic thermal
Lorentzian and MultiTrap.

    python docs/concepts/scripts/rotation_figures.py

Writes docs/concepts/figures/rotation_libration_psd.png.
"""
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
from scipy.signal import welch

from levisim.core.constants import kB
from levisim.core.logger import logger
from levisim.core.plotting import set_plt_rcParams_to_xmgrace_style
from levisim.core.units import kHz, mbar, nm
from levisim.multiphysics.enums.quantum_linear_theory_method import (
    QuantumLinearTheoryMethod as Q,
)
from levisim.multiphysics.multitrap import MultiTrap
from levisim.physics import Gas, Spheroid, Trap, Tweezer
from levisim.physics.particle import body_axis_to_quaternion
from levisim.simulation import RigidBodySimulation

logger.remove()
FIGURES = Path(__file__).resolve().parents[1] / 'figures'
set_plt_rcParams_to_xmgrace_style()

gas = Gas(P=10 * mbar, T=3.0)
particle = Spheroid(a=70 * nm, b=50 * nm, orientation=body_axis_to_quaternion((0, 1, 0)))
trap = Trap(tweezer=Tweezer(), particle=particle, gas=gas)
Ωγ, Γγ, I = trap.Ωθ['γ'], trap.Γrot_j['γ'], trap.Ij['γ']
K = np.diag(trap.torque_stiffness_tensor)[2]
Δt = 5e-9
sim = RigidBodySimulation(trap=trap, num_samples=400_000, Δt=Δt, seed=2)
tilt = -sim.lab_directions((0, 0, 1))[20_000:, 0]
f, G = welch(tilt, fs=1 / Δt, nperseg=2**15)
ω = 2 * np.pi * f
S_τ = 2 * kB * gas.T * Γγ * I
G_theory = 2 * S_τ / I**2 / ((Ωγ**2 - ω**2)**2 + (Γγ * ω)**2)

particle_node = Spheroid(a=70 * nm, b=50 * nm, orientation=body_axis_to_quaternion((0, 1, 0)))
ω_range = 2 * np.pi * np.linspace(600e3, 1100e3, 2001)
mt = MultiTrap(num_traps=1, Cartesian_axes_per_trap=('x', 'α', 'γ'), beads=[particle_node],
               gas_kwargs={'P': 10 * mbar, 'T': 3.0}, ω_range=ω_range, photon_recoil=False)
S_mt = mt.position_power_spectrum('γ1', Q.LINEAR_AMPLIFIER_MODEL, zpf_scaled=False)

fig, ax = plt.subplots(figsize=(6.5, 4.5))
mask = (f > 500e3) & (f < 1200e3)
ax.semilogy(f[mask] / 1e3, G[mask], color='C0', label='RigidBodySimulation (Welch)')
ax.semilogy(f[mask] / 1e3, G_theory[mask], '--', color='k', label=r'$2S_\tau/I^2 / [(\Omega_\gamma^2-\omega^2)^2+\Gamma_\gamma^2\omega^2]$')
ax.semilogy(ω_range / (2 * np.pi * 1e3), 2 * S_mt, ':', color='C3', lw=2.5, label=r'MultiTrap $\gamma_1$ (one-sided, per Hz)')
ax.set_xlabel('frequency [kHz]')
ax.set_ylabel(r'$G_{\gamma\gamma}$ [rad$^2$/Hz]')
ax.set_title('libration of a 70:50 nm spheroid, 10 mbar, 3 K gas', fontsize=12)
ax.legend(frameon=False, fontsize=9)
fig.tight_layout()
fig.savefig(FIGURES / 'rotation_libration_psd.png', dpi=150)
