"""
The Paul trap: a reflection that flips sign, and one linear map per rf period

In the radial plane of a linear Paul trap the rf field of levisim's `PaulTrap` is

    E(r, t) = -(κ V_rf / r0²) cos(Ω_rf t) · e_x r e_x

The sandwich e_x r e_x reflects the position vector in the x axis, (x, y) → (x, -y): the field
pushes the particle back along one axis and away along the other, and the two swap every half
period. No static field of this kind can trap (Earnshaw), but the alternation can.

Whether it does is decided by one linear map. Over one rf period the equation of motion
x'' + (a - 2q cos 2τ) x = 0 carries the phase-space vector (x, x') to M (x, x'), and M (the
monodromy) has unit determinant. The motion is bounded when abs(tr M) < 2, in which case
tr M = 2 cos(π β) gives the secular frequency β Ω_rf / 2.
"""
import numpy as np
from numga import Algebra, NumpyContext
from scipy.integrate import solve_ivp

__all__ = ['plane', 'mv', 'reflected', 'rf_field', 'monodromy', 'is_stable', 'characteristic_exponent']

plane = Algebra('x+y+')
mv = NumpyContext(plane).multivector


def reflected(r):
    """
    e_x r e_x for positions r (..., 2): the position reflected in the x axis, by a sandwich product
    """
    return (mv.x * mv.vector(np.asarray(r, dtype=float)) * mv.x).select_subspace(plane.subspace.vector())


def rf_field(paul, r, t):
    """
    The rf electric field of a linear `PaulTrap` at radial positions r (..., 2) [m] and time t [s]
    [V/m]
    """
    curvature = paul.κ_geom * paul.V_rf / paul.r0**2
    return -curvature * np.cos(paul.Ω_rf * t) * reflected(r).kernel


def monodromy(a, q):
    """
    The map M of (x, dx/dτ) over one period π of the Mathieu equation x'' + (a - 2q cos 2τ) x = 0,
    as a 2x2 matrix whose columns are the images of (1, 0) and (0, 1)
    """
    def rhs(τ, Y):
        return [Y[1], -(a - 2 * q * np.cos(2 * τ)) * Y[0], Y[3], -(a - 2 * q * np.cos(2 * τ)) * Y[2]]
    solution = solve_ivp(rhs, (0.0, np.pi), [1.0, 0.0, 0.0, 1.0], rtol=1e-11, atol=1e-13, method='DOP853')
    x1, v1, x2, v2 = solution.y[:, -1]
    return np.array([[x1, x2], [v1, v2]])


def is_stable(a, q):
    """Bounded motion: abs(tr M) < 2"""
    return bool(abs(np.trace(monodromy(a, q))) < 2)


def characteristic_exponent(a, q):
    """
    β in [0, 1] from tr M = 2 cos(π β); the secular frequency is β Ω_rf / 2. NaN when unstable.
    """
    trace = np.trace(monodromy(a, q))
    return float(np.arccos(trace / 2) / np.pi) if abs(trace) < 2 else float('nan')
