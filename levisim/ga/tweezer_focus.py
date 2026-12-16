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

__all__ = ['focal_integrals', 'focus_field', 'plane_wave', 'trap_frequencies', 'trap_depth', 'axial_force_ratio', 'gouy_phase']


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


def trap_frequencies(optics, particle=None, step=2e-9):
    """
    (Ω_x, Ω_y, Ω_z) of a small sphere held at this focus: the gradient force is the slope of the
    electric part of F squared, so the stiffness along each axis is -(α/4) ∂²⟨E E*⟩ at the focus,
    taken here by central differences of the bivector field over `step`. `particle` defaults to
    levisim's `Bead` at the wavelength of the optics
    [2π·Hz]
    """
    from levisim.physics.bead import Bead
    particle = Bead(λ=optics.λ) if particle is None else particle
    α = np.real(particle.effective_polarisability_along(np.array([1.0, 0.0, 0.0]), optics.k))

    def electric_squared(point):
        E = algebra.electric(focus_field(optics, *np.asarray(point, dtype=float)))
        return float(np.sum(abs(E)**2))

    centre = electric_squared((0.0, 0.0, 0.0))
    rates = []
    for axis in np.eye(3):
        curvature = (electric_squared(step * axis) - 2 * centre + electric_squared(-step * axis)) / step**2
        rates.append(np.sqrt(-α * curvature / (4 * particle.m)))
    return np.array(rates)


def _polarisability(optics, particle):
    from levisim.physics.bead import Bead
    particle = Bead(λ=optics.λ) if particle is None else particle
    return particle, np.real(particle.effective_polarisability_along(np.array([1.0, 0.0, 0.0]), optics.k))


def trap_depth(optics, particle=None):
    """
    The depth of the well at the focus, (α/4)⟨E E*⟩ there: the energy a small sphere must gain to
    leave sideways. A trap holds against thermal motion when this is many kT
    [J]
    """
    particle, α = _polarisability(optics, particle)
    E = algebra.electric(focus_field(optics, 0.0, 0.0, 0.0))
    return float(α / 4 * np.sum(abs(E)**2))


def axial_force_ratio(optics, particle=None, reach=8e-6, samples=801):
    """
    The local ratio of restoring gradient force to scattering force at the point of largest axial
    restoring gradient force on the main focal lobe downstream of the focus (levisim's
    `F_scattering` of the local energy flow, the vector part of F e_t F* at that same height z).
    Above 1 the gradient force overcomes the push of the scattered light at the gradient peak;
    below 1 the sphere is driven out along the beam
    [1]
    """
    particle, α = _polarisability(optics, particle)
    z = np.linspace(0.0, reach, samples)
    F = focus_field(optics, 0.0, 0.0, z)
    E = algebra.electric(F)
    energy = -α / 4 * np.sum(abs(E)**2, axis=-1)
    restoring = np.gradient(energy, z)                              # dU/dz > 0 pulls back towards the focus
    non_positive = np.where((z > 0.0) & (restoring <= 0.0))[0]
    end = int(non_positive[0]) if len(non_positive) else len(z)
    lobe = slice(1, max(2, end))
    peak = int(np.argmax(restoring[lobe])) + 1
    _, flow = algebra.mean_energy_flow(F)
    intensity_z = float(np.real(flow[peak, 2]) / optics.Z_impedance)
    push = float(np.real(np.ravel(optics.F_scattering(intensity_z, particle=particle))[0]))
    return float(restoring[peak] / push)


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
