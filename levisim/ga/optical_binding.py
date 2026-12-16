"""
Optical binding: each particle in the other's dipole field

Two particles a distance d apart along x, each a dipole p_j = α E_0 exp(iφ_j) along y, a spatial
direction (Rieser et al., Science 377, 987 (2022); Reisenbauer et al., Nat. Phys. 20, 1629 (2024)).
Each sits in the other's field, `levisim.ga.coherent_scattering.dipole_field`, and its energy is
that field read on the patch its own dipole sweeps in time. For the two dipoles here the reading at
distance d is p G(d) with

    G(d) = e^{ikd}/(4πε0) (k²/d + ik/d² - 1/d³)

The force is how that reading changes as the particle is displaced, ½ Re(p* ∂G), so along the line
joining them

    F_1 = -½ p² Re(e^{-iΔφ} G'(d)),     F_2 = +½ p² Re(e^{+iΔφ} G'(d)),     Δφ = φ_1 - φ_2

with p the magnitude of the dipole moments. Their difference, p² cos Δφ Re G', is the conservative
binding force. Their sum, -p² sin Δφ Im G', is not zero: for Δφ ≠ 0, π the pair feels a net force, balanced by the
momentum of the light it scatters unevenly. That is the non-reciprocal part of the coupling.
"""
import numpy as np
from scipy.constants import epsilon_0 as ε0

from levisim.ga import algebra
from levisim.ga.coherent_scattering import dipole_field

__all__ = ['transverse_green', 'transverse_green_derivative', 'pair_forces']


def transverse_green(d, k):
    """
    G(d): the field of a unit dipole along y, a distance d away along x, read on the patch swept by
    a second unit dipole along y there (`field & (dipole & time)`)
    [V/m per C·m]
    """
    d = np.asarray(d, dtype=float)
    r = np.stack([d, np.zeros_like(d), np.zeros_like(d)], axis=-1)
    return algebra.dipole_energy(dipole_field([0.0, 1.0, 0.0], r, k), algebra.axes[1])


def transverse_green_derivative(d, k):
    """
    G'(d) in closed form
    [V/m² per C·m]
    """
    d = np.asarray(d, dtype=float)
    wave = np.exp(1j * k * d) / (4 * np.pi * ε0)
    return wave * (1j * k * (k**2 / d + 1j * k / d**2 - 1 / d**3) + (-k**2 / d**2 - 2j * k / d**3 + 3 / d**4))


def pair_forces(p, d, k, Δφ):
    """
    (F_1, F_2): the forces along x on the particle at the origin and on the one at +d, for dipole
    moments of magnitude p [C·m] with phases φ_1 - φ_2 = Δφ
    [N]
    """
    slope = transverse_green_derivative(d, k)
    p2 = abs(p)**2
    return -0.5 * p2 * np.real(np.exp(-1j * Δφ) * slope), 0.5 * p2 * np.real(np.exp(1j * Δφ) * slope)
