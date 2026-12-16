"""
Diamagnetic levitation: a linear map, its square, and gravity

Near the field zero of a quadrupole magnet the field is a linear function of position,

    B(r) = G(r) + B0,        G = b' (e_x (e_x|·) - 2 e_y (e_y|·) + e_z (e_z|·))

a symmetric traceless map on vectors (levisim's `LocalFieldExpansion`). A particle of volume V and
susceptibility χ < 0 has the energy

    U(r) = -(χ V / 2 μ0) (B|B) + m g y

so the field's square is the landscape, and the particle is pushed towards the zero. The force is
(χ V / μ0) G(B) - m g e_y, and the stiffness is the map -(χ V / μ0) G∘G: with G diagonal, twice
the gradient along y gives four times the stiffness. The frequencies √(-χ/(μ0 ρ)) b' (1, 2, 1) do
not depend on the particle's size, and it hangs g/ω_y² below the field zero.
"""
import numpy as np
from numga import Algebra, NumpyContext, stack
from scipy.constants import g as g_earth, mu_0 as μ0

__all__ = ['space', 'mv', 'Vector', 'gradient_map', 'field', 'energy', 'force', 'frequencies', 'sag']

space = Algebra('x+y+z+')
mv = NumpyContext(space).multivector
Vector = space.gatype.vector()
_axes = stack((mv.x, mv.y, mv.z))


def gradient_map(b):
    """
    G = b' (e_x (e_x|·) - 2 e_y (e_y|·) + e_z (e_z|·)): the quadrupole's field gradient [T/m] as a
    map on vectors, with the strong axis vertical (y)
    """
    return (np.array([1.0, -2.0, 1.0]) * b * _axes * (_axes | Vector)).sum(axis=0)


def field(b, r, B0=(0.0, 0.0, 0.0)):
    """
    B(r) = G(r) + B0 at positions r (..., 3) [m]
    [T]
    """
    return gradient_map(b)(mv.vector(np.asarray(r, dtype=float))) + mv.vector(np.asarray(B0, dtype=float))


def energy(b, r, χ, V, m, B0=(0.0, 0.0, 0.0), g=g_earth):
    """
    U(r) = -(χ V / 2 μ0) (B|B) + m g y
    [J]
    """
    B = field(b, r, B0)
    return -χ * V / (2 * μ0) * (B | B).kernel[..., 0] + m * g * np.asarray(r, dtype=float)[..., 1]


def force(b, r, χ, V, m, B0=(0.0, 0.0, 0.0), g=g_earth):
    """
    F(r) = (χ V / μ0) G(B) - m g e_y, as Cartesian components (..., 3)
    [N]
    """
    magnetic = χ * V / μ0 * gradient_map(b)(field(b, r, B0)).kernel
    return magnetic - m * g * np.array([0.0, 1.0, 0.0])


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
