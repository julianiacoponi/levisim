"""
Libration: the torque of light on an anisotropic particle is an intrinsic patch

A particle that polarises more easily along its long axis n than across it answers a field with
the dipole (`Antivector- <- Bivector+`)

    response(field) = α_⊥ d(field) + (α_∥ - α_⊥) n (field & (n & time)),        n = R >> x

where d(field) is the field's electric direction and the second term is one dyad: the field read
along the long axis, put back along it. The orientation of the particle is carried by a rotor R.

The dipole p and the electric direction E are both carried objects, and their join is the patch
they span, intrinsic like every torque and angular momentum (`Antibivector-`):

    torque = ½ Re(p* & E)

A rate of turning (`Bivector+`) pairs with it to give the power the light delivers,
`rate & torque`, with no metric and the same sign in a mirror. (levisim's `optical_torque` returns
the same three numbers as ½ Re(p* × E).) For light of ellipticity ε,
E = E_0 (cos ε x + i sin ε y), and n at angle θ from x in the plane of polarisation, a real response
gives, read by the plane xy ::

    -¼ (α_∥ - α_⊥) E_0² cos 2ε · sin 2θ

a restoring torque towards the major axis of the polarisation ellipse, which the particle librates
about. It weakens as the light becomes circular and vanishes there: circular light has no axis to
align to. What remains is the spin that the particle takes out of the light less the spin that it
scatters on (the recoil term of `optical_torque`). The two nearly cancel, and for a lossless particle ::

    k³ |α_∥ - α_⊥|² E_0² / (24π ε_0)

is left, along the spin of circular light: small, but with nothing to balance it, so that it sets the
particle spinning.
"""
import numpy as np

from levisim.core.constants import ε0
from levisim.ga import algebra
from levisim.ga.algebra import Field, mv, time

__all__ = ['long_axis', 'polarisability', 'polarisability_map', 'torque_patch', 'torque', 'power', 'restoring_torque']


def long_axis(θ):
    """
    n = R >> x with R = exp(-θ xy / 2): the long axis (`[] Antivector-`) at angle θ from x, turned in
    the plane xy
    """
    turn = (mv.xy * (-0.5 * θ)).exp()                                 # [] Even+
    return turn >> algebra.axes[0]


def polarisability(α_perpendicular, α_parallel, θ):
    """
    The response (`Antivector- <- Bivector+`) of a particle whose long axis is at angle θ: the
    isotropic part plus one dyad along the axis
    [C·m per V/m]
    """
    n = long_axis(θ)                                                  # [] Antivector-
    return α_perpendicular * algebra.electric_direction + (α_parallel - α_perpendicular) * n * (Field & (n & time))


def polarisability_map(α_perpendicular, α_parallel, θ):
    """
    The same response read as the 3x3 lab-frame matrix that levisim's `optical_torque` takes: entry
    (i, j) is the plane i reading the dipole induced by a unit field along j
    [C·m²/V]
    """
    induced = polarisability(α_perpendicular, α_parallel, θ)(algebra.field_along(algebra.axes))    # [3] Antivector-
    return algebra.components(induced).T


def torque_patch(response, field, k=None):
    """
    ½ Re(p* & E) (`[...] Antibivector-`): half the join of the conjugate dipole that `response`
    induces in a phasor `field` with the field's electric direction; the cycle-averaged torque of
    the incident light. With the wavenumber `k` [1/m], also the recoil of the light the dipole
    radiates, -(k³/12πε0) Im(p* & p), as in levisim's `optical_torque(α, E, k)`: it cancels the
    spin torque on a lossless isotropic sphere
    [N·m]
    """
    p = response(field)
    patch = algebra.conjugate(p) & algebra.electric_direction(field)
    result = (patch + algebra.conjugate(patch)) / 4
    if k is not None:
        recoil = algebra.conjugate(p) & p
        result = result - (k**3 / (12 * np.pi * ε0)) * ((recoil - algebra.conjugate(recoil)) / 2j)
    return result


def torque(response, field, k=None):
    """
    The torque read by the planes yz, zx, xy, (..., 3): equal to levisim's `optical_torque(α, E, k)`
    with α the matrix of `polarisability_map` (the incident field alone when `k` is None)
    [N·m]
    """
    return np.real((algebra.magnetic_planes & torque_patch(response, field, k)[..., None]).to_array())


def power(rate, response, field, k=None):
    """
    `rate & torque`: the power the light delivers to a particle turning at `rate` (`Bivector+`)
    [W]
    """
    return np.real((rate & torque_patch(response, field, k)).to_array())


def restoring_torque(Δα, E0, ellipticity, θ):
    """
    The closed form -¼ Δα E_0² cos 2ε sin 2θ read by the plane xy, for a real anisotropy Δα = α_∥ - α_⊥
    [N·m]
    """
    return -0.25 * Δα * E0**2 * np.cos(2 * ellipticity) * np.sin(2 * θ)
