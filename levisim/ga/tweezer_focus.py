"""
The focus of a tweezer as one field

levisim's `FocussingOptics` evaluates the Richards-Wolf angular-spectrum integrals of Novotny &
Hecht, *Principles of Nano-Optics* §3.6, for a Gaussian beam focussed by an aplanatic lens: three
Bessel integrals I00, I01, I02 of (ρ, z), from which it assembles E and H component by component.
Here they weight three fields (`[] Bivector+`), each with a plain meaning::

    I00   the beam itself: the plane wave  e ^ (t - z)  with polarisation plane e = x
    I02   the same wave run backwards, e ^ (t + z), turned by twice the azimuth φ about the axis
    I01   the part along the axis, a quarter cycle out of step:
              (ρ | e) (z ^ t)  +  e ^ ρ           with ρ the radial wavefront at azimuth φ

In the last, the electric field tips along the axis where the polarisation points out of the ring
of the lens, and the magnetic field where it runs around it. A plane wave e ^ k is null, because
its wavevector k = t - n is; a sum of plane waves over the cone of a lens is not, and the pairing
of the focus field with its own excitation maps where the light is electric and where magnetic.

The beam travels along +z and is polarised along x at the focus, as in `FocussingOptics`
(levisim's `Tweezer` is polarised along y). A small sphere answers the field with a dipole, and
its energy is the field read on the patch that the dipole sweeps in time (`algebra.dipole_energy`):
the depth of the trap and its three frequencies are that one pairing and its curvature.
"""
import numpy as np

from levisim.core.constants import ε0
from levisim.ga import algebra
from levisim.ga.algebra import mv

__all__ = ['focal_integrals', 'focus_field', 'plane_wave', 'trap_energy', 'trap_frequencies', 'trap_depth', 'axial_force_ratio', 'gouy_phase']

# The beam, the beam reversed, and the patch its axis sweeps in time; all polarised in the plane x.
_forward = mv.x ^ (mv.t - mv.z)                                       # [] Bivector+
_backward = mv.x ^ (mv.t + mv.z)                                      # [] Bivector+
_axial = mv.z ^ mv.t                                                  # [] Bivector+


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
    The focussed field (`[...] Bivector+`) of `optics` at the points (x, y, z) [m] (broadcast
    together), a complex phasor with the time dependence exp(-iωt)
    [V/m]
    """
    x, y, z = np.broadcast_arrays(*(np.asarray(a, dtype=float) for a in (x, y, z)))
    I00, I01, I02 = focal_integrals(optics, np.hypot(x, y), z, num_nodes)
    φ = np.arctan2(y, x)
    turn = (mv.xy * (-φ / 2)).exp()                                   # [...] Even+
    radial = turn >> mv.x                                             # [...] Vector+
    longitudinal = (radial | mv.x) * _axial + (mv.x ^ radial)         # [...] Bivector+
    return optics.Σ * (I00 * _forward + I02 * ((turn * turn) >> _backward) - 2j * I01 * longitudinal)


def plane_wave(amplitude, direction, polarisation):
    """
    The field (`[] Bivector+`) e ^ (t - n) of a plane wave with wavefront normal n (unit, (3,)) and
    electric amplitude along e ⟂ n: the wedge of its polarisation plane with its null wavevector.
    The one wedge supplies the magnetic part, and the field is null with its wavevector.
    [V/m]
    """
    wavevector = mv.t - algebra.covector(np.asarray(direction, dtype=float))          # [] Vector+
    return amplitude * (algebra.covector(polarisation) ^ wavevector)


def _particle(optics, particle):
    from levisim.physics.bead import Bead
    particle = Bead(λ=optics.λ) if particle is None else particle
    ε_m = optics.εr
    rr_factor = optics.k**3 / (6 * np.pi * ε0 * ε_m)
    α_lab = None
    # The field induces a dipole relative to the *host* medium, not vacuum.
    # Keep the full lab-frame tensor: the focus contains longitudinal fields.
    if not np.isclose(ε_m, 1.0, rtol=0.0, atol=1e-15) and hasattr(particle, 'V'):
        ε_p = getattr(particle, 'εr', None)
        material = getattr(particle, 'material', None)
        if material is not None and (ε_p is None or float(optics.λ) != getattr(particle, 'λ', None)):
            ε_p = material.εr(float(optics.λ))
        if ε_p is not None:
            # In a homogeneous host the ellipsoid response is evaluated at
            # relative contrast ε_p/ε_m, with the host permittivity as prefactor.
            from levisim.physics.shapes import ellipsoid_polarisability
            L = getattr(particle, 'depolarisation_factors', np.full(3, 1 / 3))
            α_body = ε_m * ellipsoid_polarisability(particle.V, ε_p / ε_m, L)
            α_lab = particle.to_lab_frame(α_body) if hasattr(particle, 'to_lab_frame') else α_body
    if α_lab is None and hasattr(particle, 'lab_polarisability_tensor'):
        α_lab = particle.lab_polarisability_tensor(optics.λ, radiation_reaction=False)
    if α_lab is not None:
        α_lab = np.asarray(α_lab, dtype=complex)
        α_eff_lab = np.linalg.solve(np.eye(3) - 1j * rr_factor * α_lab, α_lab)
        α_real = np.real(α_eff_lab)
        if np.allclose(α_real, α_real[0, 0] * np.eye(3), rtol=1e-12, atol=0.0):
            return particle, algebra.polarisability(float(α_real[0, 0]))
        terms = [
            float(α_real[i, j]) * algebra.axes[i] * (algebra.Field & algebra.swept_planes[j])
            for i in range(3) for j in range(3) if α_real[i, j] != 0.0
        ]
        response = sum(terms[1:], terms[0]) if terms else algebra.polarisability(0.0)
        return particle, response                                     # Antivector- <- Bivector+
    α0 = particle.α
    α_eff = α0 / (1 - 1j * rr_factor * α0)
    return particle, algebra.polarisability(float(np.real(α_eff)))    # Antivector- <- Bivector+


def trap_energy(field, response):
    """
    The cycle-averaged energy of the dipole that `response` (`Antivector- <- Bivector+`) induces in
    a phasor `field`: minus a quarter of the conjugate field read on the patch the dipole sweeps
    [J]
    """
    return -0.25 * np.real(algebra.dipole_energy(algebra.conjugate(field), response(field)))


def trap_frequencies(optics, particle=None, step=2e-9):
    """
    (Ω_x, Ω_y, Ω_z) of a small sphere held at this focus: the stiffness along each axis is the
    curvature of `trap_energy` there, taken by central differences of the field over `step`.
    `particle` defaults to levisim's `Bead` at the wavelength of the optics
    [2π·Hz]
    """
    particle, response = _particle(optics, particle)
    offsets = step * np.concatenate([np.zeros((1, 3)), np.eye(3), -np.eye(3)])
    energy = trap_energy(focus_field(optics, *offsets.T), response)              # [7]
    curvature = (energy[1:4] - 2 * energy[0] + energy[4:7]) / step**2
    return np.sqrt(curvature / particle.m)


def trap_depth(optics, particle=None):
    """
    The depth of the well at the focus, minus `trap_energy` there: the energy a small sphere must
    gain to leave sideways. A trap holds against thermal motion when this is many kT
    [J]
    """
    _, response = _particle(optics, particle)
    return float(-trap_energy(focus_field(optics, 0.0, 0.0, 0.0), response))


def axial_force_ratio(optics, particle=None, reach=8e-6, samples=801):
    """
    The local ratio of restoring gradient force to scattering force at the point of largest axial
    restoring gradient force on the main focal lobe downstream of the focus (levisim's
    `F_scattering` of the local energy flow, which the stress-energy map of the field reads along z
    at that same height). Above 1 the gradient force overcomes the push of the scattered light at
    the gradient peak; below 1 the sphere is driven out along the beam
    [1]
    """
    particle, response = _particle(optics, particle)
    z = np.linspace(0.0, reach, samples)
    F = focus_field(optics, 0.0, 0.0, z)
    energy = trap_energy(F, response)
    restoring = np.gradient(energy, z)                              # dU/dz > 0 pulls back towards the focus
    non_positive = np.where((z > 0.0) & (restoring <= 0.0))[0]
    end = int(non_positive[0]) if len(non_positive) else len(z)
    lobe = slice(1, max(2, end))                                    # the main lobe, before the first turn
    peak = int(np.argmax(restoring[lobe])) + 1
    _, flow = algebra.mean_energy_flow(F)
    intensity_z = float(np.real(flow[peak, 2]) / optics.Z_impedance)
    push = float(np.real(np.ravel(optics.F_scattering(intensity_z, particle=particle))[0]))
    return float(restoring[peak] / push)


def gouy_phase(optics, z, num_nodes=200):
    """
    The phase of the on-axis field, read along the polarisation, relative to a plane wave exp(ikz),
    unwrapped and zero at the focus: the Gouy phase of the focussed beam. Far from the focus it swings
    about ∓π/2 by ±arcsin(q), because light from the rim of the aperture meets the light from its
    centre: q = √s (1 + s)/2 times the apodisation at the rim, with s the cosine of the rim's angle
    (q = 0.52 for the default optics, a swing of ±0.35 of π/2). It tends to ∓π/2 only for an aperture
    that the beam underfills, q → 0. References z = 0 even when 0 is not inside `z`.
    [rad]
    """
    z = np.asarray(z, dtype=float)
    z_flat = np.ravel(z)
    if z_flat.size == 0:
        return np.empty_like(z)
    order = np.argsort(z_flat)
    z_sorted = z_flat[order]
    if z_sorted[0] <= 0.0 <= z_sorted[-1]:
        along_x = (focus_field(optics, 0.0, 0.0, z_sorted, num_nodes) & algebra.swept_planes[0]).to_array()
        phase_sorted = np.unwrap(np.angle(along_x * np.exp(-1j * optics.k * z_sorted)))
        phase_sorted = phase_sorted - np.interp(0.0, z_sorted, phase_sorted)
    else:
        insert_at = int(np.searchsorted(z_sorted, 0.0))
        z_aug = np.insert(z_sorted, insert_at, 0.0)
        along_x = (focus_field(optics, 0.0, 0.0, z_aug, num_nodes) & algebra.swept_planes[0]).to_array()
        phase_aug = np.unwrap(np.angle(along_x * np.exp(-1j * optics.k * z_aug)))
        phase_aug = phase_aug - phase_aug[insert_at]
        phase_sorted = np.delete(phase_aug, insert_at)
    result = np.empty_like(phase_sorted)
    result[order] = phase_sorted
    return result.reshape(z.shape)
