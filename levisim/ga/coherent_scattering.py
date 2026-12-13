"""
Coherent scattering in geometric algebra: a dipole, a standing wave and their overlap

A bead much smaller than the wavelength is a point dipole p = α E_tw driven by the tweezer. With
n the unit relative vector from the bead to the field point and r the distance, its field is

    F = e^{ikr}/(4πε0) [ (k²/r) n (n∧p)  +  (k²/r)(1 - 1/(ikr)) n∧p  +  (1/r³ - ik/r²) (3 n p n + p)/2 ]

The first term is the radiated electric field (p with its component along n removed), the second
the magnetic field, which is the plane n∧p itself, and the third the near field, built from the
reflection n p n of the dipole in the line of sight. Far away the first two combine to the null
bivector (1 + n) E of a plane wave.

The cavity mode is a standing wave, the sum of two such null bivectors travelling along ±d. It is
not null: E² - (ZH)² alternates in sign along the axis, electric at the antinodes of E and magnetic
at its nodes. A polarisable bead feels only the electric part, which the observer split
`algebra.electric_part` picks out, and the amplitude with which it scatters tweezer light into the
mode is the pairing of the two electric parts at the bead. That pairing is levisim's
`scattering_amplitude` D(r) = sin θ · f(r) · cos(k d·r + Φ) · e^{iψ(z)}:

    sin θ           the scalar product of the two polarisations (relative vectors)
    cos(k d·r + Φ)  the electric part of the standing wave
    f e^{iψ}        the tweezer's envelope and phase

References: A. Pontin, H. Fu, J. H. Iacoponi, P. F. Barker and T. S. Monteiro, Phys. Rev. Research
5, 013013 (2023); J. H. Iacoponi, M. Rademacher and T. S. Monteiro, Phys. Rev. Research 8, 033286
(2026).
"""
import numpy as np
from scipy.constants import epsilon_0 as ε0

from levisim.ga import algebra
from levisim.ga.tweezer_focus import plane_wave
from levisim.physics.coherent_scattering import cavity_axis, cavity_polarisation, scattering_geometry

__all__ = ['dipole_field', 'standing_wave', 'tweezer_field', 'scattering_amplitude', 'radiated_power']

_bivector = algebra.STA.subspace.bivector()


def dipole_field(p, r, k):
    """
    The exact field of a point dipole with complex moment p (3,) [C·m] oscillating as exp(-iωt), at
    displacements r (..., 3) [m] from it, for the wavenumber k [1/m]; near and far field together
    [V/m]
    """
    r = np.asarray(r, dtype=float)
    distance = np.linalg.norm(r, axis=-1)
    n = algebra.relative(r / distance[..., None])
    p = algebra.relative(np.asarray(p, dtype=complex))
    plane = algebra.relative_wedge(n, p)                              # n∧p = I (n × p)
    transverse = (n * plane).select_subspace(_bivector)               # p - n (n·p)
    mirrored = (n * p * n).select_subspace(_bivector)                 # p reflected in the line of sight
    wave = np.exp(1j * k * distance) / (4 * np.pi * ε0)
    radiation = wave * k**2 / distance
    return (
        radiation * transverse
        + radiation * (1 - 1 / (1j * k * distance)) * plane
        + wave * (1 / distance**3 - 1j * k / distance**2) * 0.5 * (3 * mirrored + p)
    )


def standing_wave(amplitude, k, axis, polarisation, r, phase=0.0):
    """
    A standing wave of peak electric amplitude `amplitude` along the unit vector `axis`, as the sum
    of the two plane waves ½(1 ± d) e exp(±iu), u = k d·r + phase: E = e cos u and I·ZH = i d∧e sin u
    [V/m]
    """
    u = k * np.asarray(r, dtype=float) @ np.asarray(axis, dtype=float) + phase
    forward = plane_wave(0.5 * amplitude, axis, polarisation)
    backward = plane_wave(0.5 * amplitude, -np.asarray(axis, dtype=float), polarisation)
    return np.exp(1j * u) * forward + np.exp(-1j * u) * backward


def tweezer_field(trap, r):
    """
    The paraxial field of the trap's drive tweezer at displacements r (..., 3) [m], normalised to
    unit amplitude at its focus and polarised along y, built from levisim's own envelope f and
    phase ψ (`scattering_geometry`): F = (1 + z) y f exp(iψ)
    [·]
    """
    g = scattering_geometry(np.asarray(r, dtype=float), trap)
    return (g['f'] * np.exp(1j * g['ψ'])) * plane_wave(1.0, [0.0, 0.0, 1.0], [0.0, 1.0, 0.0])


def scattering_amplitude(r, trap):
    """
    levisim's D(r) (`levisim.physics.coherent_scattering.scattering_amplitude`) as the pairing of
    the electric parts of the tweezer field and of the cavity standing wave at the bead
    [·]
    """
    r = np.asarray(r, dtype=float)
    drive = trap.drive_tweezer
    cavity = standing_wave(1.0, drive.k, cavity_axis(drive.θ), cavity_polarisation(drive.θ), r, trap.bead.Φ)
    E_tweezer = algebra.electric_part(tweezer_field(trap, r))
    E_cavity = algebra.electric_part(algebra.conjugate(cavity))
    return (E_tweezer * E_cavity).select_subspace(algebra.STA.subspace.scalar()).kernel[..., 0]


def radiated_power(p, k, radius=None, num_θ=120, num_φ=240):
    """
    Power through a sphere around the dipole, from the energy flow ½ F e_t F* of its field,
    integrated numerically; equals the Larmor value c k⁴ p·p* / (12π ε0) at any radius
    [W]
    """
    from scipy.constants import c
    radius = 2 * np.pi / k if radius is None else radius
    nodes, weights = np.polynomial.legendre.leggauss(num_θ)
    cosθ, φ = nodes[:, None], np.linspace(0, 2 * np.pi, num_φ, endpoint=False)[None, :]
    sinθ = np.sqrt(1 - cosθ**2)
    n = np.stack([sinθ * np.cos(φ), sinθ * np.sin(φ), cosθ + 0 * φ], axis=-1)
    _, S = algebra.mean_energy_flow(dipole_field(p, radius * n, k))
    flux = ε0 * c * np.sum(S * n, axis=-1)
    return radius**2 * np.sum(weights[:, None] * flux) * (2 * np.pi / num_φ)
