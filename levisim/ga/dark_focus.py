"""
The dark focus (optical bottle beam) as a paraxial field

levisim's `DarkFocusTweezer` superposes a Gaussian mode with the radial Laguerre-Gauss mode
(l = 0, p = 1) at relative phase θ (Almeida et al., Phys. Rev. Lett. 131, 163601 (2023)). The two
modes pick up different Gouy phases, ψ and 3ψ with ψ = arctan(z/z_R), so their interference
changes along the axis: destructive at the focus for θ = π, none a Rayleigh range away, where the
modes are a quarter of a cycle apart and their intensities add, and constructive only far beyond.
The spreading of the beam makes z = ±z_R the brightest points of the axis, with half the reference
intensity. That is the bottle.

Here the beam is the paraxial field x ^ (t - z) times a complex envelope u(ρ, z): one plane wave,
the wedge of its polarisation plane with its null wavevector, with u u* equal to levisim's
`normalized_intensity`. Being a multiple of one null field, the paraxial beam is null everywhere,
so its pairing with its own excitation vanishes: unlike the tightly focussed tweezer of
`tweezer_focus`, this model has no field along the axis and no electric-magnetic imbalance.
"""
import numpy as np

from levisim.ga import algebra
from levisim.ga.tweezer_focus import plane_wave

__all__ = ['envelope', 'field']


def envelope(dark_focus, ρ, z):
    """
    The complex envelope u(ρ, z) of the bottle beam, normalised so that u u* is
    `DarkFocusTweezer.normalized_intensity`; it carries the wavefront curvature and the propagation
    phase exp(ikz) as well as the two Gouy phases
    [·]
    """
    ρ, z = np.broadcast_arrays(np.asarray(ρ, dtype=float), np.asarray(z, dtype=float))
    ζ = z / dark_focus.zR
    spread = 1 / (1 + ζ**2)
    ξ2 = ρ**2 / dark_focus.w0**2 * spread
    ψ = np.arctan(ζ)
    k = 2 * np.pi * dark_focus.n_medium / dark_focus.λ
    modes = dark_focus.wg * np.exp(-1j * ψ) + dark_focus.wlg * (1 - 2 * ξ2) * np.exp(1j * (dark_focus.θ - 3 * ψ))
    wavefront = np.exp(1j * (k * z + ξ2 * ζ))          # k ρ² / 2R(z) = (ρ/w(z))² z/z_R
    return np.sqrt(spread) * np.exp(-ξ2) * modes * wavefront


def field(dark_focus, x, y, z):
    """
    The paraxial phasor (`[...] Bivector+`) u · x ^ (t - z) at the points (x, y, z) [m], polarised
    along x and normalised to the peak field of the Gaussian mode alone
    [·]
    """
    x, y, z = np.broadcast_arrays(*(np.asarray(a, dtype=float) for a in (x, y, z)))
    u = envelope(dark_focus, np.hypot(x, y), z)
    return u * plane_wave(1.0, [0.0, 0.0, 1.0], [1.0, 0.0, 0.0])
