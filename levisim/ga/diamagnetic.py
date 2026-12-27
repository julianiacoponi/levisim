"""
Diamagnetic levitation: a field of planes, the moment it induces, and gravity

In space alone (x+, y+, z+) a magnetic field is a plane (`Bivector+`), the plane in which it turns
a moving charge. Near the field zero of a quadrupole magnet it is a linear function of position
(levisim's `LocalFieldExpansion`), a map from a position (`Antivector-`) to a field:

    field(r) = gradient(r) + field_0,        gradient = b' Σ w_i plane_i (covector_i & ·),   w = (1, -2, 1)

Each coordinate plane reads one coordinate of the position and sets the field on the plane across
it. A particle of volume V and susceptibility χ < 0 answers the field with a magnetic moment, an
intrinsic patch (`Antibivector-`), through the one map that uses the metric:

    moment = (χ V / μ0) field.dual()
    energy = -½ field & moment + m g (y & r)

Both terms are an extrinsic factor read on an intrinsic one. The slope of the energy is a covector
(`Vector+`), whose pairing with a displacement is the work done, and it follows from the gradient
map by its adjugate, with no component in sight:

    slope = -gradient.adjugate()(moment) + m g y

The force levisim returns is minus that slope, read along the axes. The stiffness uses the gradient
twice, so twice the gradient along y gives four times the stiffness: the frequencies
√(-χ/(μ0 ρ)) b' (1, 2, 1) do not depend on the particle's size, and it hangs g/ω_y² below the zero.

χ is one number, that of the body for the field it sits in. A crystal has more than one: pyrolytic
graphite turns its sheets into the field, so with its c axis along z the motions along x and y go with
the susceptibility along the sheets, and only the one along z with the larger one across them.
"""
import numpy as np
from numga import Algebra, NumpyContext, stack

from levisim.core.constants import g as g_earth, μ0

__all__ = ['space', 'mv', 'Covector', 'Position', 'Field', 'Moment', 'covectors', 'axes', 'planes',
           'position', 'gradient_map', 'field', 'moment', 'energy', 'slope', 'force', 'frequencies', 'sag']

space = Algebra('x+y+z+')
mv = NumpyContext(space).multivector
Covector = space.gatype.vector()                                     # Vector+
Position = space.gatype.antivector()                                 # Antivector-
Field = space.gatype.bivector()                                      # Bivector+
Moment = space.gatype.antibivector()                                 # Antibivector-

covectors = stack((mv.x, mv.y, mv.z))                                # [3] Vector+
axes = covectors.dual()                                              # [3] Antivector-
planes = stack((mv.yz, mv.zx, mv.xy))                                # [3] Bivector+
_weights = np.array([1.0, -2.0, 1.0])


def position(values):
    """Cartesian components (..., 3) [m] enter as a position (`[...] Antivector-`)"""
    return (axes * np.asarray(values, dtype=float)).sum(axis=-1)


def gradient_map(b):
    """
    The quadrupole's field gradient b' [T/m] as the map (`Bivector+ <- Antivector-`) from a
    displacement to the change of field, with the strong axis vertical (y)
    """
    return (_weights * b * planes * (covectors & Position)).sum(axis=-1)


def field(b, r, B0=(0.0, 0.0, 0.0)):
    """
    The field (`[...] Bivector+`) at positions r (..., 3) [m]: `gradient(r) + field_0`
    [T]
    """
    return gradient_map(b)(position(r)) + (planes * np.asarray(B0, dtype=float)).sum(axis=-1)


def moment(B, χ, V):
    """
    The magnetic moment (`[...] Antibivector-`) that the field induces: (χ V / μ0) times its dual
    [A·m²]
    """
    return χ * V / μ0 * B.dual()


def energy(b, r, χ, V, m, B0=(0.0, 0.0, 0.0), g=g_earth):
    """
    -½ field & moment + m g (y & r): the field read on the patch of the moment it induces, and the
    plane y reading the height
    [J]
    """
    B = field(b, r, B0)
    return (-0.5 * (B & moment(B, χ, V)) + m * g * (mv.y & position(r))).to_array()


def slope(b, r, χ, V, m, B0=(0.0, 0.0, 0.0), g=g_earth):
    """
    The slope of the energy (`[...] Vector+`): the covector whose pairing with a displacement is
    the work done against the trap, `-gradient.adjugate()(moment) + m g y`
    [N]
    """
    gradient = gradient_map(b)                                       # Bivector+ <- Antivector-
    return m * g * mv.y - gradient.adjugate()(moment(field(b, r, B0), χ, V))


def force(b, r, χ, V, m, B0=(0.0, 0.0, 0.0), g=g_earth):
    """
    Minus the slope read along x, y and z, (..., 3): levisim's `MagneticTrap.force` plus the weight
    [N]
    """
    return -(slope(b, r, χ, V, m, B0, g)[..., None] & axes).to_array()


def frequencies(b, χ, ρ):
    """
    (ω_x, ω_y, ω_z) = √(-χ / (μ0 ρ)) abs(b') (1, 2, 1) for a particle of density ρ [kg/m³]
    [rad/s]
    """
    return np.sqrt(-χ / (μ0 * ρ)) * abs(b) * np.array([1.0, 2.0, 1.0])


def sag(b, χ, ρ, g=g_earth):
    """
    How far below the field zero the particle rests: g / ω_y²
    [m]
    """
    return g / frequencies(b, χ, ρ)[1]**2
