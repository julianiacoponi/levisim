"""
The Paul trap: a saddle that changes sign, and one linear map per rf period

A planar problem with an electric field needs time in its algebra (x+, y+, t-): the field is then
on the two planes that contain time, and there is no temptation to call it a vector. In the radial
plane of a linear Paul trap the potential of levisim's `PaulTrap` is a saddle, ½ c (x² - y²) cos Ω_rf t.
A quadratic potential is a quadric, a map from a position (`Antivector-`) to the slope of the
potential there (`Vector+`):

    saddle = c (x (x & ·) - y (y & ·))                  Vector+ <- Antivector-
    potential = ½ saddle(r) & r
    field = cos(Ω_rf t) · t ^ saddle(r)                 Bivector+

The saddle is the position mirrored in the plane y, `y >> r`, turned into a slope: the field pushes
the particle back along one axis and away along the other, and the two swap every half period. No
static field of this kind can trap (Earnshaw), but the alternation can.

Whether it does is decided by one linear map. Over one rf period the equation of motion
x'' + (a - 2q cos 2τ) x = 0 carries the state (x, x') to M (x, x'), and M (the monodromy) has unit
determinant. The motion is bounded when abs(tr M) < 2, in which case tr M = 2 cos(π β) gives the
secular frequency β Ω_rf / 2.
"""
import numpy as np
from numga import Algebra, NumpyContext, stack
from scipy.integrate import solve_ivp

__all__ = ['spacetime', 'mv', 'Position', 'Field', 'time', 'covectors', 'axes', 'position', 'components', 'reflected',
           'saddle', 'potential', 'field', 'rf_field', 'monodromy', 'is_stable', 'characteristic_exponent']

spacetime = Algebra('x+y+t-')
mv = NumpyContext(spacetime).multivector
_plane = Algebra('x+y+')
Field = spacetime.gatype.bivector()                                  # Bivector+
# Positions in the radial plane: antivectors orthogonal to time.
Position = spacetime.gatype.vector().derive.within(_plane).derive.dual   # Antivector-

time = -mv.t.dual()                                                  # [] Antivector-
covectors = stack((mv.x, mv.y))                                      # [2] Vector+
axes = covectors.dual()                                              # [2] Antivector-


def position(values):
    """Cartesian components (..., 2) [m] enter as a position in the radial plane (`[...] Antivector-`)"""
    return (axes * np.asarray(values, dtype=float)).sum(axis=-1)


def components(r):
    """The planes x and y read a position back as components (..., 2)"""
    return (covectors & r[..., None]).to_array()


def reflected(r):
    """
    `y >> r`: the position (`[...] Antivector-`) mirrored in the plane y, (x, y) → (x, -y). A
    position is intrinsic, so the mirror acts on it with the sign that keeps what lies in the
    mirror in place.
    """
    return mv.y >> r


def saddle(curvature):
    """
    The quadric of the saddle (`Vector+ <- Antivector-`): it sends a position to the slope of the
    potential there, per unit of cos Ω_rf t
    [V/m per m]
    """
    return curvature * (mv.x * (mv.x & Position) - mv.y * (mv.y & Position))


def potential(curvature, r):
    """
    ½ saddle(r) & r: the slope read on the position itself
    [V]
    """
    return 0.5 * (saddle(curvature)(r) & r).to_array()


def field(paul, r, t):
    """
    The rf field (`[...] Bivector+`) of a linear `PaulTrap` at positions r (`[...] Antivector-`)
    and time t [s]: the slope of the saddle wedged with the observer's slice of time
    [V/m]
    """
    curvature = paul.κ_geom * paul.V_rf / paul.r0**2
    phase = float(getattr(paul, 'φ_rf', 0.0))
    return np.cos(paul.Ω_rf * t + phase) * (mv.t ^ saddle(curvature)(r))


def rf_field(paul, r, t):
    """
    The same field at radial positions r (..., 2) [m], read along x and y (..., 2): the force per
    unit charge that levisim's `PaulTrap.force` returns
    [V/m]
    """
    r = np.asarray(r, dtype=float)
    centre = getattr(paul, 'centre', None)
    if centre is not None:                                          # positions are measured from the trap's centre
        r = r - np.asarray(centre, dtype=float)[:2]
    return (field(paul, position(r), t)[..., None] & (axes & time)).to_array()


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
    abs(tr M) < 2 with zero interior nodes of y_2 on (0, π)). For pure DC ``q == 0`` (no RF
    parametric drive), any ``a > 0`` is stable. Set ``first_region=False`` to test boundedness in
    any stability region.
    """
    a, q = float(a), float(q)
    if q == 0.0:
        return bool(a > 0.0)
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
