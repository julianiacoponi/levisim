"""
The focus of a tweezer as one Faraday bivector field

levisim's `FocussingOptics` evaluates the Richards-Wolf angular-spectrum integrals of Novotny &
Hecht, *Principles of Nano-Optics* §3.6, for a Gaussian beam focussed by an aplanatic lens: three
Bessel integrals I00, I01, I02 of (ρ, z), from which it assembles E and H component by component.
Here the same integrals are assembled once, into the bivector phasor

    F(r) = E(r) + I·Z H(r)

and the quantities levisim derives separately (intensity, Poynting vector, spin) become products of
F (see `levisim.ga.algebra`). The beam travels along +z and is polarised along x at the focus,
as in `FocussingOptics` (levisim's `Tweezer` is polarised along y).

In the plane y = 0, which holds the optical axis and the polarisation, the field reduces to
E = (E_x, 0, E_z) and ZH = (0, ZH_y, 0): a vector in the plane plus a multiple of the plane itself.
"""
import numpy as np

from levisim.ga import algebra

__all__ = ['focal_integrals', 'focus_field', 'plane_wave', 'gouy_phase']


def focal_integrals(optics, ρ, z, num_nodes=200):
    """
    The integrals I00, I01, I02 of `FocussingOptics` at radii ρ and heights z (broadcast together),
    by Gauss-Legendre quadrature over the lens angle θ of the integrand levisim itself defines
    (`FocussingOptics._I0n_integrand`); `scipy.integrate.quad`, one point at a time, in levisim.
    [·]
    """
    ρ, z = np.broadcast_arrays(np.asarray(ρ, dtype=float), np.asarray(z, dtype=float))
    nodes, weights = np.polynomial.legendre.leggauss(num_nodes)
    θ = 0.5 * optics.θ_max * (nodes + 1)
    weights = 0.5 * optics.θ_max * weights
    return tuple(
        np.tensordot(optics._I0n_integrand(n, ρ[..., None], z[..., None], θ), weights, axes=([-1], [0]))
        for n in range(3)
    )


def focus_field(optics, x, y, z, num_nodes=200):
    """
    The focussed field of `optics` at the points (x, y, z) [m] (broadcast together), as a complex
    Faraday bivector phasor F = E + I·ZH with the time dependence exp(-iωt)
    [V/m]
    """
    x, y, z = np.broadcast_arrays(*(np.asarray(a, dtype=float) for a in (x, y, z)))
    I00, I01, I02 = focal_integrals(optics, np.hypot(x, y), z, num_nodes)
    φ = np.arctan2(y, x)
    E = np.stack([I00 + I02 * np.cos(2 * φ), I02 * np.sin(2 * φ), -2j * I01 * np.cos(φ)], axis=-1)
    ZH = np.stack([I02 * np.sin(2 * φ), I00 - I02 * np.cos(2 * φ), -2j * I01 * np.sin(φ)], axis=-1)
    return algebra.faraday(optics.Σ * E, optics.Σ * ZH)


def plane_wave(amplitude, direction, polarisation):
    """
    F = (1 + n) E for a plane wave travelling along the unit vector n with electric amplitude E ⟂ n:
    as relative vectors n E = I (n × E), so the one product supplies the magnetic part, and
    F² = 0 because (1 + n)(1 - n) = 0.
    [V/m]
    """
    n = algebra.relative(np.asarray(direction, dtype=float))
    E = algebra.relative(amplitude * np.asarray(polarisation, dtype=complex))
    return E + (n * E).select_subspace(algebra.STA.subspace.bivector())


def gouy_phase(optics, z, num_nodes=200):
    """
    The phase of the on-axis field relative to a plane wave exp(ikz), unwrapped and zero at the
    focus: the Gouy phase of the focussed beam. It runs through less than the paraxial π at high
    NA only because the window of z is finite; far from the focus it tends to ∓π/2.
    [rad]
    """
    z = np.asarray(z, dtype=float)
    Ex = algebra.electric(focus_field(optics, 0.0, 0.0, z, num_nodes))[..., 0]
    phase = np.unwrap(np.angle(Ex * np.exp(-1j * optics.k * z)))
    return phase - np.interp(0.0, z, phase)
