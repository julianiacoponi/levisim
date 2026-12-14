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
    r_arr = np.asarray(r, dtype=float)
    centre = getattr(paul, 'centre', None)
    if centre is not None:
        r_arr = r_arr - np.asarray(centre, dtype=float)[:2]
    phase = float(getattr(paul, 'φ_rf', 0.0))
    curvature = paul.κ_geom * paul.V_rf / paul.r0**2
    return -curvature * np.cos(paul.Ω_rf * t + phase) * reflected(r_arr).kernel


def _monodromy_solution(a, q):
    """Integrate the fundamental solutions of x'' + (a - 2q cos 2τ) x = 0 over one period [0, π]."""
    def rhs(τ, Y):
        return [Y[1], -(a - 2 * q * np.cos(2 * τ)) * Y[0], Y[3], -(a - 2 * q * np.cos(2 * τ)) * Y[2]]
    return solve_ivp(rhs, (0.0, np.pi), [1.0, 0.0, 0.0, 1.0], rtol=1e-11, atol=1e-13, method='DOP853', dense_output=True)


def _y2_interior_zeros(solution):
    """Number of interior zeros of the second fundamental solution y_2(τ) on (0, π) (Sturm index)."""
    ts = np.linspace(1e-6, np.pi - 1e-6, 400)
    y2 = solution.sol(ts)[2]
    return int(np.sum(y2[:-1] * y2[1:] <= 0))


def monodromy(a, q):
    """
    The map M of (x, dx/dτ) over one period π of the Mathieu equation x'' + (a - 2q cos 2τ) x = 0,
    as a 2x2 matrix whose columns are the images of (1, 0) and (0, 1)
    """
    solution = _monodromy_solution(a, q)
    x1, v1, x2, v2 = solution.y[:, -1]
    return np.array([[x1, x2], [v1, v2]])


def is_stable(a, q, first_region=True):
    """
    Bounded motion in the first stability region (default, matching `mathieu_first_region_stable`:
    abs(tr M) < 2 with zero interior nodes of y_2 on (0, π)). Set ``first_region=False`` to test
    boundedness in any stability region (including pure DC ``q == 0, a > 0``).
    """
    a, q = float(a), float(q)
    if q == 0.0:
        return bool(0.0 < a < 1.0) if first_region else bool(a > 0.0)
    solution = _monodromy_solution(a, q)
    x1, _, _, v2 = solution.y[:, -1]
    if abs(x1 + v2) >= 2.0:
        return False
    if first_region:
        return _y2_interior_zeros(solution) == 0
    return True


def characteristic_exponent(a, q, first_region=True):
    """
    Characteristic exponent β from tr M = 2 cos(π β); the secular frequency is β Ω_rf / 2.
    With ``first_region=True`` (default, matching `mathieu_characteristic_exponent`), returns β in
    (0, 1) inside the first stability region and NaN outside it (no aliasing of higher regions).
    With ``first_region=False``, unfolds β across higher regions (including exact ``sqrt(a)`` for
    pure DC ``q == 0, a > 0``).
    """
    a, q = float(a), float(q)
    if q == 0.0:
        if first_region:
            return float(np.sqrt(a)) if 0.0 < a < 1.0 else float('nan')
        return float(np.sqrt(a)) if a > 0.0 else float('nan')
    solution = _monodromy_solution(a, q)
    x1, _, _, v2 = solution.y[:, -1]
    trace = x1 + v2
    if abs(trace) >= 2.0:
        return float('nan')
    zeros = _y2_interior_zeros(solution)
    if first_region and zeros != 0:
        return float('nan')
    base = float(np.arccos(np.clip(trace / 2.0, -1.0, 1.0)) / np.pi)
    return float(zeros + base) if zeros % 2 == 0 else float(zeros + 1 - base)
