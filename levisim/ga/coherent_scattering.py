"""
Coherent scattering: a dipole, a standing wave and the pairing of the two

A bead much smaller than the wavelength answers the tweezer with a dipole moment p, a spatial
direction (`Antivector-`). With n the unit direction from the bead to the field point and r the
distance, the field it radiates is (`[...] Bivector+`)

    e^{ikr}/(4πε0) [ (k²/r) field_along(p_⊥)  +  (k²/r)(1 - 1/(ikr)) n' ^ p'  +  (1/r³ - ik/r²) field_along((p - 3 p_m)/2) ]

where p_m = n >> p is the dipole mirrored in the wavefront (its part along the line of sight
reversed), p_⊥ = (p + p_m)/2 is what the mirror leaves alone, and n', p' are the planes
perpendicular to n and p. The first term is the radiated electric field, the second the magnetic
field, which is the meet of the wavefront with the dipole's plane, and the third the near field,
the dipole stretched threefold along the line of sight. Far away the first two combine to a plane
wave, p_⊥' ^ (t - n').

The cavity mode is a standing wave, the sum of two plane waves along ±d. Each is null and their sum
is not: its pairing with its own excitation alternates in sign along the axis, electric at the
antinodes and magnetic at the nodes. A polarisable bead feels only the electric part, and the
amplitude with which it scatters tweezer light into the mode is the cavity field read on the patch
swept by the dipole that the tweezer induces, `cavity* & (dipole & time)`. That pairing is
levisim's `scattering_amplitude` D(r) = sin θ · f(r) · cos(k d·r + Φ) · e^{iψ(z)}.

References: A. Pontin, H. Fu, J. H. Iacoponi, P. F. Barker and T. S. Monteiro, Phys. Rev. Research
5, 013013 (2023); J. H. Iacoponi, M. Rademacher and T. S. Monteiro, Phys. Rev. Research 8, 033286
(2026).
"""
import numpy as np

from levisim.core.constants import c, ε0
from levisim.ga import algebra
from levisim.ga.algebra import Direction, field_along, mv
from levisim.ga.tweezer_focus import plane_wave
from levisim.physics.coherent_scattering import cavity_axis, cavity_polarisation, scattering_geometry

__all__ = ['dipole_field', 'standing_wave', 'tweezer_field', 'scattering_amplitude', 'radiated_power']


def dipole_field(p, r, k):
    """
    The exact field (`[...] Bivector+`) of a point dipole with complex moment p (3,) [C·m]
    oscillating as exp(-iωt), at displacements r (..., 3) [m] from it, for the wavenumber k [1/m];
    near and far field together
    [V/m]
    """
    separation = algebra.direction(np.asarray(r, dtype=float))                  # [...] Antivector-
    dipole = algebra.direction(p)                                               # [] Antivector-
    distance = np.linalg.norm(np.asarray(r, dtype=float), axis=-1)
    sight = separation / distance                                               # [...] Antivector-
    mirrored = (sight >> Direction)(dipole)                                     # [...] Antivector-
    wavefront = sight.dual_inverse()                                            # [...] Vector+
    wave = np.exp(1j * k * distance) / (4 * np.pi * ε0)
    radiation = wave * k**2 / distance
    return (
        radiation * field_along((dipole + mirrored) / 2)
        + radiation * (1 - 1 / (1j * k * distance)) * (wavefront ^ dipole.dual_inverse())
        + wave * (1 / distance**3 - 1j * k / distance**2) * field_along((dipole - 3 * mirrored) / 2)
    )


def standing_wave(amplitude, k, axis, polarisation, r, phase=0.0):
    """
    A standing wave (`[...] Bivector+`) of peak electric amplitude `amplitude` along the unit
    wavefront normal `axis`: the two plane waves ½ e ^ (t ∓ d) with phases exp(±iu), u = k d·r + phase.
    Its electric readings go as cos u and its magnetic ones, a quarter cycle later, as sin u
    [V/m]
    """
    u = k * np.asarray(r, dtype=float) @ np.asarray(axis, dtype=float) + phase
    forward = plane_wave(0.5 * amplitude, axis, polarisation)
    backward = plane_wave(0.5 * amplitude, -np.asarray(axis, dtype=float), polarisation)
    return np.exp(1j * u) * forward + np.exp(-1j * u) * backward


def tweezer_field(trap, r):
    """
    The paraxial field (`[...] Bivector+`) of the trap's drive tweezer at displacements r (..., 3)
    [m], normalised to unit amplitude at its focus and polarised along `trap.drive_tweezer.polarisation`
    (default y), built from levisim's own envelope f and phase ψ (`scattering_geometry`):
    f exp(iψ) · e ^ (t - z)
    [·]
    """
    g = scattering_geometry(np.asarray(r, dtype=float), trap)
    pol = algebra.covector(trap.drive_tweezer.polarisation)
    return (g['f'] * np.exp(1j * g['ψ'])) * (pol ^ (mv.t - mv.z))


def scattering_amplitude(r, trap):
    """
    levisim's D(r) (`levisim.physics.coherent_scattering.scattering_amplitude`): the conjugate
    cavity field read on the patch swept by the dipole which the tweezer induces at the bead, per
    unit polarisability
    [·]
    """
    r = np.asarray(r, dtype=float)
    drive = trap.drive_tweezer
    cavity = standing_wave(1.0, drive.k, cavity_axis(drive.θ), cavity_polarisation(drive.θ), r, trap.bead.Φ)
    dipole = algebra.polarisability(1.0)(tweezer_field(trap, r))                # [...] Antivector-
    return algebra.dipole_energy(algebra.conjugate(cavity), dipole)


def radiated_power(p, k, radius=None, num_θ=120, num_φ=240):
    """
    Power through a sphere around the dipole: the energy current of its field read by the wavefront
    at each point of the sphere, summed over it; equals the Larmor value c k⁴ p·p* / (12π ε0) at
    any radius
    [W]
    """
    radius = 2 * np.pi / k if radius is None else radius
    nodes, weights = np.polynomial.legendre.leggauss(num_θ)
    cosθ, φ = nodes[:, None], np.linspace(0, 2 * np.pi, num_φ, endpoint=False)[None, :]
    sinθ = np.sqrt(1 - cosθ**2)
    n = np.stack([sinθ * np.cos(φ), sinθ * np.sin(φ), cosθ + 0 * φ], axis=-1)
    flux = ε0 * c * algebra.mean_flux(dipole_field(p, radius * n, k), algebra.covector(n))
    return radius**2 * np.sum(weights[:, None] * flux) * (2 * np.pi / num_φ)
