"""
Libration: the torque of light on an anisotropic particle is a bivector

A particle that polarises more easily along its long axis n than across it has the polarisability

    α = α_⊥ + (α_∥ - α_⊥) n (n|·),        n = R x R~

a scalar plus one dyad, with the orientation carried by a rotor R. In a field E it acquires the
dipole p = α(E), and the cycle-averaged torque is the plane spanned by p and E,

    τ = ½ Re(p* ∧ E)

(levisim's `optical_torque` returns its dual, ½ Re(p* × E)). For light of ellipticity ε,
E = E_0 (cos ε x + i sin ε y), and n at angle θ from x in the plane of polarisation, a real α gives

    τ = -¼ (α_∥ - α_⊥) E_0² cos 2ε · sin 2θ  e_xy

a restoring torque towards the major axis of the polarisation ellipse, which the particle librates
about. It weakens as the light becomes circular and vanishes there: circular light has no axis to
align to. What remains is the torque of the spin the particle scatters, the recoil term of
`optical_torque`, which is largest for circular light and sets the particle spinning.
"""
import numpy as np

from levisim.ga import algebra

__all__ = ['long_axis', 'polarisability_map', 'torque', 'restoring_torque']

_bivector = algebra.STA.subspace.bivector()


def long_axis(θ):
    """
    n = R x R~ with R = exp(-θ e_xy / 2): the long axis at angle θ from x, turned in the x-y plane,
    as Cartesian components (3,)
    """
    rotor = (algebra.mv.xy * (-0.5 * θ)).exp()
    return np.real(algebra.electric((rotor >> algebra.relative([1.0, 0.0, 0.0])) + algebra.mv.bivector(np.zeros(6, dtype=complex))))


def polarisability_map(α_perpendicular, α_parallel, θ):
    """
    α = α_⊥ + (α_∥ - α_⊥) n (n|·) as a 3x3 lab-frame matrix
    [C·m²/V]
    """
    n = long_axis(θ)
    return α_perpendicular * np.eye(3) + (α_parallel - α_perpendicular) * np.outer(n, n)


def torque(α_lab, E, k=None):
    """
    τ = ½ Re(p* ∧ E) - (k³ / 12πε0) Im(p* ∧ p) with p = α_lab E: the plane of the torque as its
    components on (yz, zx, xy), equal to levisim's `optical_torque(α_lab, E, k)`.
    With ``k=None``, only the incident-field term ½ Re(p* ∧ E) is returned; passing the wavenumber
    ``k`` [1/m] includes the radiation-reaction recoil bivector.
    [N·m]
    """
    from scipy.constants import epsilon_0 as ε0
    E = np.asarray(E, dtype=complex)
    p = np.asarray(α_lab) @ E
    p_conj = algebra.relative(np.conj(p))
    plane = algebra.relative_wedge(p_conj, algebra.relative(E))
    result = 0.5 * np.real(algebra.magnetic(plane))
    if k is not None:
        recoil = algebra.relative_wedge(p_conj, algebra.relative(p))
        result = result - (k**3 / (12 * np.pi * ε0)) * np.imag(algebra.magnetic(recoil))
    return result


def restoring_torque(Δα, E0, ellipticity, θ):
    """
    The closed form -¼ Δα E_0² cos 2ε sin 2θ on e_xy, for a real anisotropy Δα = α_∥ - α_⊥
    [N·m]
    """
    return -0.25 * Δα * E0**2 * np.cos(2 * ellipticity) * np.sin(2 * θ)
