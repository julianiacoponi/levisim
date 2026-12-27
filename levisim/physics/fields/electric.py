"""
Electric force elements on a charged particle: the quadrupole `PaulTrap` (radio-frequency trap) and a
`UniformElectricField` (a stray or compensation field)

The Paul trap is described at two levels, mirroring the rest of levisim:

- the full time-dependent force `PaulTrap.force(r, t, particle)`, for the time-domain simulations
  (micromotion, the Mathieu stability boundary, stray-field-induced excess micromotion), and
- the secular (pseudopotential) stiffness `PaulTrap.stiffness(r0, particle)`, the time-averaged
  restoring force that `Trap` and `MultiTrap` use, lowest order in the Mathieu parameters by default.

The stability analysis uses Mathieu's equation in the form of Leibfried et al., Rev. Mod. Phys. 75, 281
(2003), doi:10.1103/revmodphys.75.281, Eq. (6) (there with -2q cos 2τ, the same equation shifted by a
quarter period), with a and q as in their Eq. (7)::

    d²r_j/dτ² + (a_j + 2 q_j cos 2τ) r_j = 0,     τ = Ω_rf t / 2

The motion is stable where the trace Δ of the Floquet monodromy matrix has ``|Δ|`` ≤ 2, in any of the
stability regions a_n(q) < a < b_(n+1)(q) (Mathieu's characteristic values, scipy.special.mathieu_a,
mathieu_b). There the characteristic exponent β_j (secular frequency Ω_j = β_j Ω_rf / 2) lies in
(n, n+1), computed exactly from cos πβ = Δ/2 and the region index n.

References:

- P. K. Ghosh, *Ion Traps*, Int. Series of Monographs on Physics Vol. 90 (Clarendon Press, Oxford,
  1995), Ch. 2 (Paul trap confinement, Mathieu equation & stability regions).
- R. E. March, *J. Mass Spectrom.* **32**, 351–369 (1997) (quadrupole stability & β expansion).
- Q. A. Turchette et al., *Phys. Rev. A* **61**, 063418 (2000) (electrode electric-field noise).
- D. Leibfried, R. Blatt, C. Monroe & D. J. Wineland, *Rev. Mod. Phys.* **75**, 281–324 (2003).
"""

import warnings

import numpy as np
from scipy.integrate import solve_ivp
from scipy.special import mathieu_a, mathieu_b

from levisim.core.constants import e, ħ
from levisim.core.units import Hz, kHz, mm, nm
from levisim.core.warnings import LevisimWarning, user_stacklevel
from levisim.physics.fields.base import ForceElement, as_position
from levisim.physics.material import _as_tensor

__all__ = [
    'PaulTrap',
    'UniformElectricField',
    'mathieu_characteristic_exponent',
    'mathieu_first_region_stable',
    'mathieu_floquet_multiplier',
    'mathieu_secular_beta',
    'mathieu_stability_band',
    'mathieu_stable',
]

AXES = 'xyz'
# the two radial axes of a trap whose symmetry axis is the key, in cyclic order
_RADIAL_AXES = {'x': (1, 2), 'y': (2, 0), 'z': (0, 1)}


def _particle_charge(particle, element='PaulTrap'):
    """
    The particle's net charge Q = charge·e, raising a clear error for a neutral (or missing) particle
    [C]
    """
    if particle is None:
        raise ValueError(f'{element} needs the particle (its charge and mass): pass particle=...')
    Q = particle.q
    if Q == 0:
        raise ValueError(
            f'{element} acts on the net charge of the particle, but this {type(particle).__name__} has '
            'charge = 0: give it a charge in elementary charges, e.g. Sphere(r=..., charge=300)'
        )
    return Q


def _axis_index(axis):
    if axis not in _RADIAL_AXES:
        raise ValueError(f"axis must be one of 'x', 'y', 'z', not {axis!r}")
    return AXES.index(axis)


# --------------------------------------------------------------------------------------------------
# Mathieu's equation
# --------------------------------------------------------------------------------------------------
def _monodromy(a, q, count_zeros=False):
    """
    Trace Δ = y₁(π) + y₂'(π) of the monodromy matrix of y'' + (a + 2q cos 2τ) y = 0 over one period π
    of the drive, from the fundamental solutions y₁(0) = 1, y₁'(0) = 0 and y₂(0) = 0, y₂'(0) = 1; with
    `count_zeros`, also the number of zeros of y₂ on (0, π), from its Prüfer angle θ (s y₂ = r sin θ,
    y₂' = r cos θ, θ' = s cos²θ + (k/s) sin²θ with s = √max(``|a|``, 1)), which passes each multiple of π
    upwards exactly once
    [·], or ([·], [int])
    """
    s = np.sqrt(max(abs(a), 1.0))

    def rhs(τ, Y):
        k = a + 2*q*np.cos(2*τ)
        dY = [Y[1], -k*Y[0], Y[3], -k*Y[2]]
        if count_zeros:
            dY.append(s*np.cos(Y[4])**2 + k/s*np.sin(Y[4])**2)
        return dY

    Y0 = [1.0, 0.0, 0.0, 1.0] + ([0.0] if count_zeros else [])
    solution = solve_ivp(rhs, (0.0, np.pi), Y0, method='DOP853', rtol=1e-12, atol=1e-14)
    Y = solution.y[:, -1]
    Δ = Y[0] + Y[3]
    if not count_zeros:
        return Δ
    return Δ, max(int(np.ceil(Y[4] / np.pi)) - 1, 0)


def _monodromy_trace(a, q):
    """Trace Δ of the monodromy matrix of y'' + (a + 2q cos 2τ) y = 0 over one drive period (`_monodromy`) [·]"""
    return _monodromy(a, q)


def mathieu_stable(a, q):
    """
    Whether the motion y'' + (a + 2q cos 2τ) y = 0 is stable (bounded), in any stability region: the
    monodromy trace has ``|Δ|`` ≤ 2, i.e. `mathieu_floquet_multiplier` = 1. For q = 0 (a pure dc
    harmonic axis, no rf parametric drive) it is stable iff a > 0.
    [bool]
    """
    a, q = float(a), float(q)
    if q == 0.0:
        return bool(a > 0.0)
    if abs(q) <= 1.0:
        # inside region n the characteristic values answer a thousand times faster than the monodromy matrix
        # (only for small q, where scipy's are reliable)
        n = int(np.sqrt(max(a, 0.0)))
        if mathieu_a(n, abs(q)) < a < mathieu_b(n + 1, abs(q)):
            return True
    return bool(abs(_monodromy_trace(a, q)) <= 2)


def _floquet_band(a, q):
    """(Δ, n): the monodromy trace and the index n of the stability region from the zeros of y₂"""
    if q == 0.0:                                    # y₂ = sin(√a τ)/√a, for a > 0
        return 2*np.cos(np.pi*np.sqrt(a)), int(np.ceil(np.sqrt(a))) - 1
    return _monodromy(a, q, count_zeros=True)


def mathieu_stability_band(a, q):
    """
    Index n of the stability region a_n(q) < a < b_(n+1)(q) of Mathieu's equation that (a, q) lies in,
    so that n < β < n + 1; None where the motion is unstable (`mathieu_stable`). n is the number of
    zeros on (0, π) of the solution with y(0) = 0, y'(0) = 1, which counts the Dirichlet eigenvalues
    b_1 < b_2 < ... below a (Sturm oscillation); n = 0 is the first region a_0(q) < a < b_1(q).
    [int]
    """
    a, q = float(a), float(q)
    if not mathieu_stable(a, q):
        return None
    return _floquet_band(a, q)[1]


def mathieu_characteristic_exponent(a, q):
    """
    Characteristic exponent β of y'' + (a + 2q cos 2τ) y = 0 in whichever stability region (a, q) lies,
    from the Floquet monodromy matrix (numerically exact, to ~1e-10; the continued fraction of
    Leibfried et al. 2003, Eq. (11), evaluated exactly): with Δ its trace and n the region index
    (`mathieu_stability_band`) ::

        β = n + arccos(Δ/2)/π  (n even),     β = n + 1 - arccos(Δ/2)/π  (n odd)

    so β is in [n, n+1], and nan where the motion is unstable (``|Δ|`` > 2). For q = 0 (pure dc harmonic
    axis, no rf parametric drive), β = √a for a > 0 (and nan for a ≤ 0). The secular angular frequency is
    β Ω_rf/2.
    [·]
    """
    a, q = float(a), float(q)
    if q == 0.0:
        return float(np.sqrt(a)) if a > 0.0 else np.nan
    Δ, n = _floquet_band(a, q)
    if abs(Δ) > 2:
        return np.nan
    β0 = float(np.arccos(np.clip(Δ / 2, -1.0, 1.0)) / np.pi)
    return float(n + β0) if n % 2 == 0 else float(n + 1 - β0)


def mathieu_floquet_multiplier(a, q):
    """
    Largest modulus ``|λ|`` of the Floquet multipliers of y'' + (a + 2q cos 2τ) y = 0 over one drive period
    (λ² - Δλ + 1 = 0, Δ the monodromy trace): 1 where the motion is stable, > 1 where it grows by ``|λ|``
    per rf period, i.e. at the rate ln``|λ|`` · Ω_rf/2π [1/s]
    [·]
    """
    Δ = _monodromy_trace(float(a), float(q))
    if abs(Δ) <= 2:
        return 1.0
    return float(abs(Δ)/2 + np.sqrt(Δ**2/4 - 1))


def mathieu_first_region_stable(a, q):
    """
    Whether (a, q) lies in the first stability region of Mathieu's equation, a_0(q) < a < b_1(q), with
    Mathieu's characteristic values a_0 and b_1 (scipy.special.mathieu_a, mathieu_b; even in q). The
    motion is also stable in the higher regions: use `mathieu_stable` for stability.

    For q = 0 (pure DC harmonic axis with no RF drive, e.g. axial axis of a linear Paul trap or
    hybrid optical+Paul trap), there is no parametric instability and motion is stable iff a > 0.
    At a = 0 this is ``|q|`` < 0.908046 (Leibfried et al. 2003, Fig. 1).
    [bool]
    """
    a, q = float(a), abs(float(q))
    if q == 0.0:
        return bool(a > 0.0)
    return bool(mathieu_a(0, q) < a < mathieu_b(1, q))


def mathieu_secular_beta(a, q, order='lowest'):
    """
    Characteristic exponent β (secular frequency β Ω_rf/2) at a given order in the Mathieu parameters

    - 'lowest': β² = a + q²/2 (the pseudopotential; Leibfried et al. 2003, Eq. (15)), nan if a + q²/2 ≤ 0
    - 'next': β² = a - (a - 1)q²/(2(a - 1)² - q²) - (5a + 7)q⁴/(32(a - 1)³(a - 4)), the first two terms of
      the continued-fraction expansion of β (March, J. Mass Spectrom. 32, 351 (1997), Eq. 30); relative
      error ~5e-6 at q = 0.2, ~2e-4 at q = 0.4 (a = 0), against ~8e-3 and ~3e-2 at lowest order
    - 'exact': the Floquet value, `mathieu_characteristic_exponent` (in any stability region; nan where
      unstable)

    [·]
    """
    a, q = float(a), float(q)
    if order not in ('lowest', 'next', 'exact'):
        raise ValueError(f"order must be 'lowest', 'next' or 'exact', not {order!r}")
    if q == 0.0:
        return float(np.sqrt(a)) if a > 0.0 else np.nan
    if order == 'lowest':
        β2 = a + q**2/2
    elif order == 'next':
        denom1 = 2 * (a - 1)**2 - q**2
        denom2 = 32 * (a - 1)**3 * (a - 4)
        if denom1 == 0 or denom2 == 0:
            return np.nan
        β2 = a - (a - 1) * q**2 / denom1 - (5 * a + 7) * q**4 / denom2
    else:
        return mathieu_characteristic_exponent(a, q)
    return float(np.sqrt(β2)) if β2 > 0 else np.nan


def _rf_response_ratio(a, q):
    """
    Ratio c_1/c_0 of the harmonics of the periodic solution y = Σ c_n exp(2inτ), c_-n = c_n, of Hill's
    equation y'' + (a + 2q cos 2τ) y = f with a constant f, i.e. of a particle that a constant force
    holds away from the rf null: c_0 is its mean displacement, 2``|c_1|`` the amplitude at Ω_rf
    [·]

    Exact, from the continued fraction of (a - 4n²) c_n + q (c_(n-1) + c_(n+1)) = 0; for ``|a|``, ``|q|`` ≪ 1
    it is q/4, the pseudopotential limit.
    """
    if q == 0:
        return 0.0
    ratio = 0.0
    for n in range(10 + int(np.sqrt(abs(a) + abs(q))), 0, -1):
        ratio = -q / (a - 4 * n**2 + q * ratio)
    return ratio


def _mathieu_thermal_variance(a, q, b):
    """
    Variance ⟨r²⟩ of the thermal motion along an axis with an rf field, averaged over the rf period, in units
    of 4 kB·T/(m Ω_rf²)

    With τ = Ω_rf t/2, k = a + 2q cos 2τ and b = Γ/Ω_rf, the moments ⟨r²⟩ = s, ⟨r r'⟩ and ⟨r'²⟩ of
    r'' + 2b r' + k r = white noise combine to one equation, whose periodic solution s = Σ s_n exp(2inτ)
    has the average s_0 (1/a without rf field) ::

        s'''/2 + 3b s'' + (2k + 4b²) s' + (k' + 4b k) s = 4b
    """
    b = max(b, 1e-6)                             # the limit of weak damping
    N = 10 + int(np.sqrt(abs(a) + abs(q)))
    n = np.arange(-N, N + 1)
    diagonal = -4j * n**3 - 12 * b * n**2 + 4j * (a + 2 * b**2) * n + 4 * b * a
    beside = q * (2j * (n[1:] + n[:-1]) + 4 * b)
    s = np.linalg.solve(np.diag(diagonal) + np.diag(beside, 1) + np.diag(beside, -1), 4 * b * (n == 0))
    return float(s[N].real)


def _secular_line_share(a, q, b):
    """
    Share of the thermal variance ⟨r²⟩ (`_mathieu_thermal_variance`) in the line of the spectrum at the secular
    frequency β Ω_rf/2; the rest is in the lines of the micromotion at nΩ_rf ± β Ω_rf/2. It is c_0²/Σ c_n² with the
    harmonics of the solution exp(-bτ) Σ c_n exp(i(β + 2n)τ), where (a - b² - (β + 2n)²) c_n + q (c_(n-1) + c_(n+1)) = 0
    [·]
    """
    a = a - b**2
    β = mathieu_characteristic_exponent(a, q)
    N = 10 + int(np.sqrt(abs(a) + abs(q)))
    harmonics = []
    for side in (1, -1):
        ratios, ratio = [], 0.0
        for n in range(N, 0, -1):
            ratio = -q / (a - (β + 2 * side * n)**2 + q * ratio)        # c_n/c_(n-1), counted away from 0
            ratios.append(ratio)
        harmonics.append(np.cumprod(ratios[::-1]))
    return float(1 / (1 + np.sum(np.square(harmonics))))


def _held_against_rf(a, q, b):
    """
    Whether the motion along an axis with drag, y'' + 2b y' + (a + 2q cos 2τ) y = 0, b = Γ/Ω_rf, stays
    bounded: y is exp(-bτ) times a solution of Mathieu's equation for a - b²
    """
    if abs(q) < b**2:
        # too much drag for a parametric resonance: only a mean force can drive the particle out, and there the
        # thermal variance has passed through infinity to negative values (and the factors below may overflow)
        return _mathieu_thermal_variance(a, q, b) > 0
    return bool(mathieu_floquet_multiplier(a - b**2, q) * np.exp(-np.pi * b) <= 1)


def _geometry(values, name):
    values = np.array(values, dtype=float)
    if values.shape != (3,):
        raise ValueError(f'{name} must be three numbers (a_x, a_y, a_z), not shape {values.shape}')
    scale = max(float(np.max(np.abs(values))), 1e-300)
    if abs(float(np.sum(values))) > 1e-9 * scale:
        raise ValueError(
            f'{name} = {values.tolist()} does not satisfy Laplace\'s equation: a_x + a_y + a_z must be 0 '
            'for a potential in free space'
        )
    return values


# --------------------------------------------------------------------------------------------------
# the quadrupole Paul trap
# --------------------------------------------------------------------------------------------------
class PaulTrap(ForceElement):
    """
    An ideal quadrupole Paul (radio-frequency) trap acting on a charged particle

    The electric potential about the trap centre c is ::

        φ(r, t) = κ_dc U_dc Σ_j a^dc_j (r_j - c_j)²/(2 r_dc²) + κ_geom V_rf cos(Ω_rf t + φ_rf) Σ_j a_j (r_j - c_j)²/(2 r0²)

    with Σ a_j = Σ a^dc_j = 0 (Laplace). With ``dc_geometry=None`` the dc voltage acts on the rf
    geometry, φ = (U_dc + V_rf cos Ω_rf t)(a_x x² + a_y y² + a_z z²)/(2 r0²) (times κ_geom). The force on
    a particle of charge Q = charge·e is F = -Q∇φ, i.e. along each axis ::

        F_j = -Q [κ_dc U_dc a^dc_j/r_dc² + κ_geom V_rf a_j cos(Ω_rf t + φ_rf)/r0²] (r_j - c_j)

    so each axis obeys Mathieu's equation (Leibfried et al. 2003, Eq. (6) and (7)) with ::

        a_j = 4 Q κ_dc U_dc a^dc_j / (m r_dc² Ω_rf²),     q_j = 2 Q κ_geom V_rf a_j / (m r0² Ω_rf²)

    Keyword arguments (defaults in brackets):

    - V_rf: amplitude of the rf voltage [V]
    - Ω_rf: angular frequency of the rf drive [2π·Hz]
    - r0 [1 mm]: length scale of the rf quadrupole (for hyperbolic electrodes, the distance from the
      centre to the electrodes along an axis with a_j = 1) [m]
    - U_dc [0]: dc voltage [V]
    - geometry [(1, 1, -2)]: the rf curvatures (a_x, a_y, a_z), Σa = 0; (1, 1, -2) is the ring
      (endcap, "3D") trap with symmetry axis z, (1, -1, 0) the rf of a linear trap with axis z
    - dc_geometry [None]: the dc curvatures, if they differ from the rf ones (a linear trap's endcaps
      give (-½, -½, 1)); None uses `geometry`
    - dc_r0 [None]: length scale of the dc potential (r0 if None) [m]
    - κ_geom [1]: geometric efficiency of real electrodes, the ratio of the curvature of the real rf
      potential to that of ideal hyperbolic electrodes at the same r0 (typically 0.3-0.9) [·]
    - κ_dc [None]: the same for the dc potential (κ_geom if None) [·]
    - φ_rf [0]: phase of the rf drive at t = 0 [rad]
    - centre [(0, 0, 0)]: the trap centre c, e.g. to offset the Paul trap from a tweezer focus [m]
    - electrode_distances [None]: the distance d_j from the centre to the electrodes along each axis,
      for the trap depth; None gives d_j = r0/√|a_j| (or r_dc/√|a^dc_j| on an axis without rf
      curvature), the ideal hyperbolic electrodes [m]
    - secular_order ['lowest']: the order of the secular stiffness `stiffness` returns, 'lowest'
      (pseudopotential plus dc, k_j = m Ω_rf²(a_j + q_j²/2)/4), 'next' or 'exact' (from the Mathieu
      exponent, `mathieu_secular_beta`); see `stiffness` for why 'lowest' is the right choice in a
      hybrid trap
    - voltage_noise_psd [0]: one-sided spectral density S_V of the electrode voltage noise, white over
      the secular band [V²/Hz] (e.g. (38 nV/√Hz)²)
    - noise_distances [None]: effective distance d_j that converts the voltage noise to an electric
      field noise at the particle along each axis, E_j = V_noise/d_j: a number (all axes) or three
      numbers, np.inf for an axis without field noise [m]
    - noise_in_simulation [True]: whether `FreeSpaceSimulation` adds the electrode force noise as an
      extra white noise (it always adds the gas noise)

    Presets: `PaulTrap.ring` (= `PaulTrap.endcap`, the 3D quadrupole) and `PaulTrap.linear`.

    Levels of description:

    - `force(r, t, particle)`: the full rf + dc force (time domain)
    - `secular_force(r, particle)`, `potential(r, particle)` and `stiffness(r0, particle)`: the
      (pseudopotential) force, energy and stiffness of the slow motion, ::

          U_sec = Q²|∇φ_rf|²/(4 m Ω_rf²) + Q φ_dc,     φ_rf = κ_geom V_rf Σ a_j r_j²/(2r0²)

    - `static_force(r, particle, extra_stiffness)`: the exact time average of the force on a particle
      that is held at r, which `Trap.find_equilibrium` balances with the other forces
    - `mathieu_parameters`, `secular_frequencies`, `is_stable`, `trap_depth`, `report`

    The trap's axes are the lab axes (no rotation), and the field acts on the net charge only, not on a
    permanent dipole moment of the particle. Gravity, a stray `UniformElectricField` or an offset
    tweezer displace the particle by u from the rf null, which drives excess micromotion at Ω_rf
    (`excess_micromotion_amplitude`): ``|q_j|`` u_j/2 for a small ``|q_j|`` in a Paul trap alone, but only
    (Ω_rf/Ω_j)² of that when a tweezer holds the particle at a frequency Ω_j ≫ Ω_rf.
    """

    is_conservative = False
    is_time_dependent = True

    def __init__(
        self,
        V_rf,
        Ω_rf,
        r0=1*mm,
        U_dc=0.0,
        geometry=(1.0, 1.0, -2.0),
        dc_geometry=None,
        dc_r0=None,
        κ_geom=1.0,
        κ_dc=None,
        φ_rf=0.0,
        centre=(0.0, 0.0, 0.0),
        electrode_distances=None,
        secular_order='lowest',
        voltage_noise_psd=0.0,
        noise_distances=None,
        noise_in_simulation=True,
    ):
        self.V_rf = float(V_rf)
        self.Ω_rf = float(Ω_rf)
        if not np.isfinite(self.Ω_rf) or self.Ω_rf <= 0:
            raise ValueError(f'Ω_rf must be a positive angular frequency, not {Ω_rf}')
        self.r0 = float(r0)
        if not np.isfinite(self.r0) or self.r0 <= 0:
            raise ValueError(f'r0 must be a positive length, not {r0}')
        self.U_dc = float(U_dc)
        self.geometry = geometry
        self.dc_geometry = dc_geometry
        self.dc_r0 = dc_r0
        self.κ_geom = float(κ_geom)
        self.κ_dc = κ_dc
        self.φ_rf = float(φ_rf)
        self.centre = as_position(centre)
        if secular_order not in ('lowest', 'next', 'exact'):
            raise ValueError(f"secular_order must be 'lowest', 'next' or 'exact', not {secular_order!r}")
        self.secular_order = secular_order
        self._electrode_distances = None if electrode_distances is None else self._three(electrode_distances, 'electrode_distances')
        self.voltage_noise_psd = float(voltage_noise_psd)
        if self.voltage_noise_psd < 0:
            raise ValueError('voltage_noise_psd is a spectral density and cannot be negative')
        self.noise_distances = None if noise_distances is None else self._three(noise_distances, 'noise_distances')
        if self.voltage_noise_psd > 0 and self.noise_distances is None:
            raise ValueError('voltage_noise_psd needs noise_distances (the distances d_j with E_j = V_noise/d_j)')
        self.noise_in_simulation = bool(noise_in_simulation)

    @property
    def geometry(self):
        """
        The curvatures (a_x, a_y, a_z) of the rf potential, with the sum 0
        [·]
        """
        return self._geometry

    @geometry.setter
    def geometry(self, value):
        self._geometry = _geometry(value, 'geometry')

    @property
    def dc_geometry(self):
        """
        The curvatures of the dc potential: those of the rf potential, `geometry`, unless they are given
        [·]
        """
        return self.geometry if self._dc_geometry is None else self._dc_geometry

    @dc_geometry.setter
    def dc_geometry(self, value):
        self._dc_geometry = None if value is None else _geometry(value, 'dc_geometry')

    @property
    def dc_r0(self):
        """
        The length scale of the dc potential: that of the rf potential, `r0`, unless it is given
        [m]
        """
        return self.r0 if self._dc_r0 is None else self._dc_r0

    @dc_r0.setter
    def dc_r0(self, value):
        if value is not None and not (np.isfinite(float(value)) and float(value) > 0):
            raise ValueError(f'dc_r0 must be a positive length, not {value}')
        self._dc_r0 = None if value is None else float(value)

    @property
    def κ_dc(self):
        """
        The geometric efficiency of the electrodes for the dc potential: `κ_geom`, unless it is given
        [·]
        """
        return self.κ_geom if self._κ_dc is None else self._κ_dc

    @κ_dc.setter
    def κ_dc(self, value):
        self._κ_dc = None if value is None else float(value)

    @staticmethod
    def _three(values, name):
        values = np.asarray(values, dtype=float)
        if values.ndim == 0:
            values = np.full(3, float(values))
        if values.shape != (3,) or np.any(values <= 0):
            raise ValueError(f'{name} must be a positive number or three positive numbers [m], not {values}')
        return values

    # ----------------------------------------------------------------------------------------------
    # presets
    # ----------------------------------------------------------------------------------------------
    @classmethod
    def ring(cls, V_rf, Ω_rf, r0=1*mm, U_dc=0.0, axis='z', **kwargs):
        """
        The ring (endcap, "3D") quadrupole trap with symmetry axis `axis`: curvatures 1 on the two
        radial axes and -2 on the axis, φ = (U_dc + V_rf cos Ω_rf t)(x² + y² - 2z²)/(2r0²) for axis z,
        i.e. the ideal ring trap with r0² = 2z0² (Leibfried et al. 2003, Eq. 2 with α = α' = (1, 1, -2)/r0²)

        So q_axis = -2 q_radial and a_axis = -2 a_radial. Other keyword arguments as `PaulTrap`
        (κ_geom for real, non-hyperbolic electrodes).
        """
        geometry = np.ones(3)
        geometry[_axis_index(axis)] = -2.0
        return cls(V_rf, Ω_rf, r0=r0, U_dc=U_dc, geometry=geometry, **kwargs)

    endcap = ring

    @classmethod
    def linear(cls, V_rf, Ω_rf, r0=1*mm, U_endcap=0.0, z0=None, axis='z', κ_endcap=None, **kwargs):
        """
        The linear Paul trap with trap axis `axis`: rf on the two radial axes with curvatures (1, -1)
        (two rf rods and two grounded rods at distance r0), and the axial confinement by the dc endcaps
        at distance z0, curvatures (-½, -½, 1) [radial, radial, axial] ::

            φ = κ_geom V_rf cos(Ω_rf t)(x² - y²)/(2r0²) + κ_endcap U_endcap (z² - (x² + y²)/2)/(2z0²)

        so the axial frequency is Ω_z = √(Q κ_endcap U_endcap / (m z0²)) and the radial secular frequencies
        are (Ω_rf/2)√(a_j + q_j²/2) with a_x = a_y = -2Q κ_endcap U_endcap/(m z0² Ω_rf²) (the endcaps
        defocus radially). Keyword arguments:

        - U_endcap [0]: the endcap (dc) voltage [V]
        - z0 [r0]: the endcap length scale (the distance to the endcaps for ideal electrodes) [m]
        - κ_endcap [None]: geometric efficiency of the endcaps (κ_geom if None) [·]
        - other keyword arguments as `PaulTrap`
        """
        index = _axis_index(axis)
        radial = _RADIAL_AXES[axis]
        geometry = np.zeros(3)
        geometry[radial[0]], geometry[radial[1]] = 1.0, -1.0
        dc_geometry = np.full(3, -0.5)
        dc_geometry[index] = 1.0
        return cls(
            V_rf, Ω_rf, r0=r0, U_dc=U_endcap, geometry=geometry, dc_geometry=dc_geometry,
            dc_r0=z0, κ_dc=κ_endcap, **kwargs,
        )

    @classmethod
    def from_mathieu(
        cls,
        a,
        q,
        Ω_rf: float,
        particle,
        *,
        kind: str = 'linear',
        r0: float = 1*mm,
        z0: float | None = None,
        axis: str = 'z',
        κ_geom: float = 1.0,
        κ_dc: float | None = None,
        **kwargs,
    ) -> 'PaulTrap':
        """
        Inverse Mathieu constructor: build a physical `PaulTrap` whose Mathieu parameters on
        `particle` equal ``(a, q)`` at RF drive angular frequency ``Ω_rf`` [rad/s].

        - ``kind='linear'``: scalar ``a`` is the axial Mathieu parameter ``a_axis`` (so radial
          ``a_r = -a/2``), and scalar ``q`` is the radial Mathieu parameter ``q_r`` (``q = (q_r, -q_r, 0)``).
        - ``kind='ring'`` (or ``'endcap'``): scalar ``a`` and ``q`` are the radial parameters
          (so axial ``a_axis = -2 a``, ``q_axis = -2 q``).
        - Passing a 3-sequence for ``a`` or ``q`` specifies the full `(x, y, z)` vector (checked
          against Laplace's equation ``Σ a_j = 0``, ``Σ q_j = 0``).

        Emits a `LevisimWarning` if the motion is unstable (or not confined) along an axis at this
        working point, and for ``|q|`` > 0.4, where the pseudopotential is a poor approximation.
        """
        Q = _particle_charge(particle)
        if Q == 0:
            raise ValueError('PaulTrap.from_mathieu requires a charged particle (charge != 0)')
        m = float(particle.m)
        Ω_rf = float(Ω_rf)
        r0 = float(r0)
        κ_geom = float(κ_geom)
        κ_dc_eff = κ_geom if κ_dc is None else float(κ_dc)
        idx = _axis_index(axis)
        radial = _RADIAL_AXES[axis]

        a_arr = np.asarray(a, dtype=float)
        q_arr = np.asarray(q, dtype=float)

        if kind == 'linear':
            rf_canon = np.zeros(3)
            rf_canon[radial[0]], rf_canon[radial[1]] = 1.0, -1.0
            dc_canon = np.full(3, -0.5)
            dc_canon[idx] = 1.0
            if a_arr.ndim == 0:
                a_vec = float(a_arr) * dc_canon
            else:
                if a_arr.shape != (3,) or not np.isclose(np.sum(a_arr), 0.0, atol=1e-12):
                    raise ValueError(f'a must be a scalar or a traceless 3-vector (Laplace Σa=0), got {a!r}')
                a_vec = a_arr
            if q_arr.ndim == 0:
                q_vec = float(q_arr) * rf_canon
            else:
                if q_arr.shape != (3,) or not np.isclose(np.sum(q_arr), 0.0, atol=1e-12):
                    raise ValueError(f'q must be a scalar or a traceless 3-vector (Laplace Σq=0), got {q!r}')
                q_vec = q_arr
            z0_eff = r0 if z0 is None else float(z0)
            is_canonical_a = np.allclose(a_vec, a_vec[idx] * dc_canon, atol=1e-12)
            is_canonical_q = np.allclose(q_vec, q_vec[radial[0]] * rf_canon, atol=1e-12)
            if is_canonical_a and is_canonical_q:
                V_rf = float(q_vec[radial[0]]) * m * r0**2 * Ω_rf**2 / (2.0 * Q * κ_geom)
                U_endcap = float(a_vec[idx]) * m * z0_eff**2 * Ω_rf**2 / (4.0 * Q * κ_dc_eff)
                trap = cls.linear(
                    V_rf, Ω_rf, r0=r0, U_endcap=U_endcap, z0=z0, axis=axis,
                    κ_geom=κ_geom, κ_endcap=κ_dc, **kwargs,
                )
            else:
                q_scale = float(np.max(np.abs(q_vec)))
                if q_scale > 0.0:
                    geometry = q_vec / q_scale
                    V_rf = q_scale * m * r0**2 * Ω_rf**2 / (2.0 * Q * κ_geom)
                else:
                    geometry = rf_canon
                    V_rf = 0.0
                a_scale = float(np.max(np.abs(a_vec)))
                if a_scale > 0.0:
                    dc_geometry = a_vec / a_scale
                    U_dc = a_scale * m * z0_eff**2 * Ω_rf**2 / (4.0 * Q * κ_dc_eff)
                else:
                    dc_geometry = dc_canon
                    U_dc = 0.0
                trap = cls(
                    V_rf, Ω_rf, r0=r0, U_dc=U_dc, geometry=geometry, dc_geometry=dc_geometry,
                    dc_r0=z0, κ_geom=κ_geom, κ_dc=κ_dc, **kwargs,
                )
        elif kind in ('ring', 'endcap'):
            canon = np.ones(3)
            canon[idx] = -2.0
            if a_arr.ndim == 0:
                a_vec = float(a_arr) * canon
            else:
                if a_arr.shape != (3,) or not np.isclose(np.sum(a_arr), 0.0, atol=1e-12):
                    raise ValueError(f'a must be a scalar or a traceless 3-vector (Laplace Σa=0), got {a!r}')
                a_vec = a_arr
            if q_arr.ndim == 0:
                q_vec = float(q_arr) * canon
            else:
                if q_arr.shape != (3,) or not np.isclose(np.sum(q_arr), 0.0, atol=1e-12):
                    raise ValueError(f'q must be a scalar or a traceless 3-vector (Laplace Σq=0), got {q!r}')
                q_vec = q_arr
            is_canonical_a = np.allclose(a_vec, a_vec[radial[0]] * canon, atol=1e-12)
            is_canonical_q = np.allclose(q_vec, q_vec[radial[0]] * canon, atol=1e-12)
            if is_canonical_a and is_canonical_q:
                V_rf = float(q_vec[radial[0]]) * m * r0**2 * Ω_rf**2 / (2.0 * Q * κ_geom)
                U_dc = float(a_vec[radial[0]]) * m * r0**2 * Ω_rf**2 / (4.0 * Q * κ_dc_eff)
                trap = cls.ring(
                    V_rf, Ω_rf, r0=r0, U_dc=U_dc, axis=axis,
                    κ_geom=κ_geom, κ_dc=κ_dc, **kwargs,
                )
            else:
                q_scale = float(np.max(np.abs(q_vec)))
                if q_scale > 0.0:
                    geometry = q_vec / q_scale
                    V_rf = q_scale * m * r0**2 * Ω_rf**2 / (2.0 * Q * κ_geom)
                else:
                    geometry = canon
                    V_rf = 0.0
                a_scale = float(np.max(np.abs(a_vec)))
                if a_scale > 0.0:
                    dc_geometry = a_vec / a_scale
                    U_dc = a_scale * m * r0**2 * Ω_rf**2 / (4.0 * Q * κ_dc_eff)
                else:
                    dc_geometry = canon
                    U_dc = 0.0
                trap = cls(
                    V_rf, Ω_rf, r0=r0, U_dc=U_dc, geometry=geometry, dc_geometry=dc_geometry,
                    κ_geom=κ_geom, κ_dc=κ_dc, **kwargs,
                )
        else:
            raise ValueError(f"Unknown PaulTrap kind {kind!r}; expected 'linear' or 'ring'")

        a_check, q_check = trap.mathieu_parameters(particle)
        if not all(mathieu_stable(float(aj), float(qj)) for aj, qj in zip(a_check, q_check)):
            warnings.warn(
                f'PaulTrap.from_mathieu: (a={a_check}, q={q_check}) is outside the Mathieu stability regions.',
                LevisimWarning, stacklevel=user_stacklevel(),
            )
        if float(np.max(np.abs(q_check))) > 0.4:
            warnings.warn(
                f'PaulTrap.from_mathieu: max|q| = {float(np.max(np.abs(q_check))):.3f} > 0.4 '
                '(pseudopotential adiabaticity approximation degrades).',
                LevisimWarning, stacklevel=user_stacklevel(),
            )
        return trap

    # ----------------------------------------------------------------------------------------------
    # curvatures and Mathieu parameters
    # ----------------------------------------------------------------------------------------------
    def rf_curvatures(self):
        """
        Curvatures c_j = κ_geom V_rf a_j/r0² of the rf potential amplitude, φ_rf = Σ c_j r_j²/2
        [V/m²]
        """
        return self.κ_geom * self.V_rf * self.geometry / self.r0**2

    def dc_curvatures(self):
        """
        Curvatures κ_dc U_dc a^dc_j/r_dc² of the dc potential, φ_dc = Σ c_j r_j²/2
        [V/m²]
        """
        return self.κ_dc * self.U_dc * self.dc_geometry / self.dc_r0**2

    def mathieu_parameters(self, particle, extra_stiffness=None):
        """
        Mathieu parameters (a, q), each an array over the axes (x, y, z) ::

            a_j = 4 Q κ_dc U_dc a^dc_j/(m r_dc² Ω_rf²) + 4 K_jj/(m Ω_rf²),     q_j = 2 Q κ_geom V_rf a_j/(m r0² Ω_rf²)

        with the optional extra static stiffness K (a 3×3 tensor, or three numbers, from other elements
        such as a tweezer; only its diagonal enters) [N/m]. Leibfried et al. 2003, Eq. (7).
        [·]
        """
        Q = _particle_charge(particle)
        m = particle.m
        a = 4 * Q * self.dc_curvatures() / (m * self.Ω_rf**2)
        q = 2 * Q * self.rf_curvatures() / (m * self.Ω_rf**2)
        if extra_stiffness is not None:
            K = np.asarray(extra_stiffness, dtype=float)
            K = np.diag(K) if K.ndim == 2 else K
            a = a + 4 * K / (m * self.Ω_rf**2)
        return a, q

    def secular_β(self, particle, order=None, extra_stiffness=None):
        """
        Mathieu characteristic exponents (β_x, β_y, β_z) at `order` (default `secular_order`), see
        `mathieu_secular_beta`; nan on an unconfined or unstable axis
        [·]
        """
        order = self.secular_order if order is None else order
        a, q = self.mathieu_parameters(particle, extra_stiffness)
        return np.array([mathieu_secular_beta(a_j, q_j, order) for a_j, q_j in zip(a, q)])

    def secular_frequencies(self, particle, order=None, extra_stiffness=None):
        """
        Secular angular frequencies Ω_j = β_j Ω_rf/2 over (x, y, z), at `order` ('lowest', 'next',
        'exact'; default `secular_order`), with the optional extra stiffness of other elements folded
        into a_j (see `mathieu_parameters`); nan on an unconfined or unstable axis
        [2π·Hz]
        """
        return self.secular_β(particle, order, extra_stiffness) * self.Ω_rf / 2

    def is_stable(self, particle, extra_stiffness=None):
        """
        Whether the motion is stable on every axis, i.e. each (a_j, q_j) lies in a stability region of
        Mathieu's equation (``|Δ|`` ≤ 2, see `mathieu_stable`): a strong extra stiffness, such as a tweezer,
        puts a_j in a higher region a_n(q_j) < a_j < b_(n+1)(q_j), which is stable too
        [bool]
        """
        return all(self.stable_axes(particle, extra_stiffness))

    def stable_axes(self, particle, extra_stiffness=None):
        """
        Per axis (x, y, z): whether (a_j, q_j) lies in a stability region (`mathieu_stable`)
        [bool, bool, bool]
        """
        a, q = self.mathieu_parameters(particle, extra_stiffness)
        return tuple(mathieu_stable(a_j, q_j) for a_j, q_j in zip(a, q))

    def adiabaticity_warning(self, particle, extra_stiffness=None):
        """
        A message if the pseudopotential is a poor approximation, i.e. if the lowest-order secular
        frequency of an axis is more than 3% from the exact one (at a_j = 0 from ``|q_j|`` = 0.38) or the
        axis is unstable, else ''
        """
        lowest, exact = (self.secular_frequencies(particle, order, extra_stiffness) for order in ('lowest', 'exact'))
        errors = [
            f'{axis} ({"unstable" if np.isnan(Ω) else f"{Ω0 / Ω - 1:+.1%}"})'
            for axis, q, Ω0, Ω in zip(AXES, self.mathieu_parameters(particle)[1], lowest, exact)
            if q != 0 and not abs(Ω0 / Ω - 1) <= 0.03
        ]
        if not errors:
            return ''
        return (f'PaulTrap: the lowest-order secular frequency is off by more than 3% along {", ".join(errors)}'
                " (use secular_order='exact')")

    def missing_physics(self, particle):
        """
        The force and torque of the field on a permanent dipole moment p of the particle, which this
        element leaves out: the force -c_j (Q r_j + p_j) is that of a trap whose centre is moved by -p/Q
        """
        p = getattr(particle, 'dipole_moment', None)
        if p is None or not np.any(p):
            return ''
        p = np.linalg.norm(p)
        return (
            f'PaulTrap acts on the charge of the particle only, not on its permanent dipole moment p = {p:.3g} C·m: the'
            f' torque p × E and a shift of the trap centre by p/Q = {p / abs(particle.q) / nm:.3g} nm are missing. They'
            ' matter if p·E is not small against kB·T, or p/Q against the motion; only UniformElectricField acts on a'
            ' dipole moment'
        )

    # ----------------------------------------------------------------------------------------------
    # forces
    # ----------------------------------------------------------------------------------------------
    def force(self, r, t, particle):
        """
        Full rf + dc force F_j = -Q [c^dc_j + c^rf_j cos(Ω_rf t + φ_rf)] (r_j - c_j)
        [N]
        """
        Q = _particle_charge(particle)
        d = as_position(r) - self.centre
        curvature = self.dc_curvatures() + self.rf_curvatures() * np.cos(self.Ω_rf * t + self.φ_rf)
        return -Q * curvature * d

    def secular_stiffness_diagonal(self, particle, order=None):
        """
        Secular stiffnesses (k_x, k_y, k_z) on their own (no other elements): at lowest order
        k_j = Q c^dc_j + Q²(c^rf_j)²/(2 m Ω_rf²) = m Ω_rf² (a_j + q_j²/2)/4, otherwise m (β_j Ω_rf/2)² from
        `secular_β` (nan where unstable)
        [N/m]
        """
        order = self.secular_order if order is None else order
        Q = _particle_charge(particle)
        if order == 'lowest':
            return Q * self.dc_curvatures() + Q**2 * self.rf_curvatures()**2 / (2 * particle.m * self.Ω_rf**2)
        β = self.secular_β(particle, order)
        return particle.m * (β * self.Ω_rf / 2)**2

    def stiffness(self, r0=None, particle=None):
        """
        Secular (time-averaged) stiffness tensor diag(k_x, k_y, k_z), independent of r0 for the ideal
        quadrupole
        [N/m]

        At `secular_order` = 'lowest' (default) this is the pseudopotential plus the dc curvature,
        k_j = m Ω_rf²(a_j + q_j²/2)/4, which is additive: in a hybrid trap the total secular frequency
        is √((k_j + K_other,jj)/m), exactly the lowest-order Mathieu result with a_j increased by
        4K_other,jj/(mΩ_rf²). At 'next' or 'exact' the stiffness is m(β_j Ω_rf/2)² of the Paul trap on
        its own; adding another element's stiffness to it is then not exact (β is not additive in a),
        so for a hybrid trap at higher order use `secular_frequencies(particle, 'exact',
        extra_stiffness=K_other)` or `Trap.paul_trap_report`.
        """
        return np.diag(self.secular_stiffness_diagonal(particle))

    def secular_force(self, r, particle):
        """
        Force -K·(r - c) of the slow (secular) motion, with K the `stiffness` at `secular_order`; the
        balance with other forces is the `static_force`
        [N]
        """
        d = as_position(r) - self.centre
        return -self.secular_stiffness_diagonal(particle) * d

    def static_stiffness_diagonal(self, particle, extra_stiffness=None):
        """
        Static stiffnesses (k_x, k_y, k_z): a particle held at the mean displacement u from the rf null
        feels the time-averaged force -k_j u_j of this trap ::

            k_j = Q c^dc_j + (m Ω_rf²/4)·2 q_j ρ_j,     ρ_j → q_j/(4 - a_j)  for a small ``|q_j|``

        with a_j including extra_stiffness, the stiffness K of the other elements (as in
        `mathieu_parameters`), and ρ_j from Hill's equation, exact for every (a_j, q_j)
        [N/m]

        The rf part is the pseudopotential's Q²(c^rf_j)²/(2mΩ_rf²) divided by 1 - K_jj/(mΩ_rf²): where a
        tweezer holds the particle above the rf frequency it is small and pushes the particle away from
        the rf null. It does not depend on `secular_order`, and it is not m Ω_j²: the secular frequency
        follows from the response at β_j Ω_rf/2, not from the one to a constant force.
        """
        a, q = self.mathieu_parameters(particle, extra_stiffness)
        ratio = np.array([_rf_response_ratio(a_j, q_j) for a_j, q_j in zip(a, q)])
        return _particle_charge(particle) * self.dc_curvatures() + particle.m * self.Ω_rf**2 / 2 * q * ratio

    def static_force(self, r, particle, extra_stiffness=None):
        """
        Time-averaged force -k_j (r_j - c_j) on a particle held at the mean position r, with the
        `static_stiffness_diagonal`; extra_stiffness is the stiffness of the elements that hold it there
        [N]
        """
        return -self.static_stiffness_diagonal(particle, extra_stiffness) * (as_position(r) - self.centre)

    def static_stiffness(self, r, particle, extra_stiffness=None):
        """
        The tensor diag(k_x, k_y, k_z) of the `static_stiffness_diagonal`, independent of r
        [N/m]
        """
        return np.diag(self.static_stiffness_diagonal(particle, extra_stiffness))

    def potential(self, r, particle):
        """
        Secular (pseudo)potential energy ½ Σ k_j (r_j - c_j)², with k_j the `stiffness`
        [J]

        The full time-dependent potential energy is Q φ(r, t); this is its time average plus the
        kinetic energy of the micromotion (Dehmelt's pseudopotential).
        """
        d = as_position(r) - self.centre
        return 0.5 * float(np.sum(self.secular_stiffness_diagonal(particle) * d**2))

    # ----------------------------------------------------------------------------------------------
    # depth, micromotion, noise
    # ----------------------------------------------------------------------------------------------
    @property
    def electrode_distances(self):
        """
        Distances d_j from the trap centre to the electrodes along (x, y, z): as given, or for ideal
        electrodes r0/√``|a_j|``, or r_dc/√``|a^dc_j|`` on an axis without rf curvature (inf if neither)
        [m]
        """
        if self._electrode_distances is not None:
            return self._electrode_distances.copy()
        d = np.full(3, np.inf)
        for j in range(3):
            if self.geometry[j] != 0:
                d[j] = self.r0 / np.sqrt(abs(self.geometry[j]))
            elif self.dc_geometry[j] != 0:
                d[j] = self.dc_r0 / np.sqrt(abs(self.dc_geometry[j]))
        return d

    def trap_depth(self, particle, per_axis=False):
        """
        Secular (pseudopotential) trap depth, the energy ½ k_j d_j² at the electrodes along each axis,
        with the lowest-order stiffness and `electrode_distances`; the depth is the smallest over the
        axes (0 if an axis is not confining)
        [J]

        Valid for ``|q|`` ≲ 0.4 (the pseudopotential) and ideal quadrupole fields out to the electrodes;
        real traps are shallower (anharmonic fields near the electrodes).
        """
        k = self.secular_stiffness_diagonal(particle, 'lowest')
        depth = 0.5 * k * self.electrode_distances**2
        depth = np.where(k > 0, depth, 0.0)
        return depth if per_axis else float(np.min(depth))

    def excess_micromotion_amplitude(self, displacement, particle, extra_stiffness=None):
        """
        Amplitude of the micromotion at Ω_rf of a particle whose mean position is displaced by u from the
        rf null (by gravity, a stray field, an offset tweezer), per axis
        [m]

        Exact, from Hill's equation. For a small ``|q_j|`` it is ``|q_j|`` u_j/2 in a Paul trap alone
        (Leibfried et al. 2003, Eq. (15)) and ``|q_j|`` u_j/2 / ``|1 - K_jj/(m Ω_rf²)|`` when other elements
        of stiffness K hold the particle as well: give K as extra_stiffness (a 3×3 tensor or three
        numbers [N/m], e.g. ``tweezer.stiffness(None, particle)``) for a hybrid trap.
        """
        a, q = self.mathieu_parameters(particle, extra_stiffness)
        ratio = np.array([_rf_response_ratio(a_j, q_j) for a_j, q_j in zip(a, q)])
        return 2 * np.abs(ratio) * np.abs(np.asarray(displacement, dtype=float))

    def electric_field_noise_psd(self):
        """
        One-sided spectral densities S_E,j = S_V/d_j² of the electric field noise at the particle along
        (x, y, z), from `voltage_noise_psd` and `noise_distances`
        [(V/m)²/Hz]
        """
        if self.noise_distances is None or self.voltage_noise_psd == 0:
            return np.zeros(3)
        return self.voltage_noise_psd / self.noise_distances**2

    def noise(self, particle):
        """
        Two-sided force spectral density matrix of the electrode noise, diag(Q² S_E,j / 2), so that
        〈F_j(t) F_j(t')〉 = Q² S_E,j/2 · δ(t - t') (S_E one-sided, `electric_field_noise_psd`)
        [N²/Hz]
        """
        S_E = self.electric_field_noise_psd()
        if not np.any(S_E):
            return np.zeros((3, 3))
        Q = _particle_charge(particle)
        return np.diag(Q**2 * S_E / 2)

    def heating_rate(self, particle, Ω=None):
        """
        Heating rates (Γ_x, Γ_y, Γ_z) of the secular motion by the electrode noise, in quanta per second ::

            Γ_j = Q² S_E,j / (4 m ħ Ω_j)

        with S_E one-sided (Turchette et al., Phys. Rev. A 61, 063418 (2000); the S_ff = 4mħΩΓ of Dania et
        al., PRL 132, 133602 (2024)). The energy heating rate is ħΩ_jΓ_j = Q²S_E,j/(4m). Ω defaults
        to the secular frequencies at `secular_order`.
        [1/s]
        """
        Q = _particle_charge(particle)
        Ω = self.secular_frequencies(particle) if Ω is None else np.broadcast_to(np.asarray(Ω, dtype=float), (3,))
        return Q**2 * self.electric_field_noise_psd() / (4 * particle.m * ħ * Ω)

    def max_time_step(self, particle=None):
        """
        Largest time step that resolves the rf drive in a time-domain simulation, 1/(20 f_rf)
        [s]

        With the Kasdin RK4 integrator ('vector_4') the secular frequency of the simulated (noise-free)
        motion is then within 6e-5 of the Floquet value (q = 0.3, a = 0; 4e-6 at 40 steps per period). The
        second-order integrators need more steps: 'baoab' is 0.4% too high at 20 steps (0.03% at 80), Heun
        ('vector_2') 1.6% (0.1% at 80). The split step of a nonlinear `CavitySimulation` averages the drive
        over each step and is within 0.2% at 5 steps.
        """
        return 2*np.pi / (20 * self.Ω_rf)

    # ----------------------------------------------------------------------------------------------
    # summaries
    # ----------------------------------------------------------------------------------------------
    def report(self, particle, extra_stiffness=None):
        """
        Dict of the trap's characteristics for a particle: Mathieu 'a', 'q' (arrays over x, y, z),
        'stable_axes', 'stable', secular frequencies 'Ω_lowest', 'Ω_next', 'Ω_exact' [2π·Hz] (with the
        optional extra stiffness of other elements folded into a), 'stiffness' (lowest order, this
        element only) [N/m], 'trap_depth' [J] and 'heating_rate' [1/s]
        """
        a, q = self.mathieu_parameters(particle, extra_stiffness)
        out = {
            'a': a,
            'q': q,
            'stable_axes': self.stable_axes(particle, extra_stiffness),
            'stable': self.is_stable(particle, extra_stiffness),
        }
        for order in ('lowest', 'next', 'exact'):
            out[f'Ω_{order}'] = self.secular_frequencies(particle, order, extra_stiffness)
        out['stiffness'] = self.secular_stiffness_diagonal(particle, 'lowest')
        out['trap_depth'] = self.trap_depth(particle)
        out['heating_rate'] = self.heating_rate(particle, out['Ω_exact'])
        return out

    def report_str(self, particle, extra_stiffness=None):
        """The `report` as a printable summary"""
        rep = self.report(particle, extra_stiffness)
        lines = [repr(self), f'  particle charge = {particle.charge} e, mass = {particle.m:.4e} kg']
        for j, axis in enumerate(AXES):
            lines.append(
                f'  {axis}: a = {rep["a"][j]:+.5g}, q = {rep["q"][j]:+.5g}, stable = {rep["stable_axes"][j]}, '
                f'Ω/2π = {rep["Ω_lowest"][j] / kHz:.6g} (lowest), {rep["Ω_next"][j] / kHz:.6g} (next), '
                f'{rep["Ω_exact"][j] / kHz:.6g} (exact) kHz'
            )
        lines.append(f'  trap depth = {rep["trap_depth"] / e:.4g} eV')
        return '\n'.join(lines)

    def __repr__(self):
        return (
            f'PaulTrap(V_rf={self.V_rf:.6g} V, Ω_rf/2π={self.Ω_rf / Hz:.6g} Hz, r0={self.r0:.4g} m, '
            f'U_dc={self.U_dc:.6g} V, geometry={self.geometry.tolist()}, dc_geometry={self.dc_geometry.tolist()}, '
            f'κ_geom={self.κ_geom:.4g}, centre={self.centre.tolist()} m)'
        )


class UniformElectricField(ForceElement):
    """
    A uniform static electric field E acting on the particle's net charge, F = Q E (a stray field, or
    the field of compensation electrodes)

    With a `PaulTrap` it displaces the particle from the rf null by u_j = Q E_j/k_j and so drives excess
    micromotion at Ω_rf (`PaulTrap.excess_micromotion_amplitude`, ``|q_j|`` u_j/2 for a small ``|q_j|``).

    - E: the field (E_x, E_y, E_z) [V/m]
    - warn_optical_permittivity [True]: warn once per instance when an anisotropic particle's induced
      DC dipole is evaluated from `particle.static_polarisability_tensor()`, which uses levisim's
      OPTICAL permittivity εr(λ) (e.g. 1.98–2.1 for silica vs ≈ 3.8 at DC; compare `Casimir`).
    """

    is_conservative = True

    def __init__(self, E, warn_optical_permittivity=True):
        self.E = as_position(E)
        self._warn_optical_permittivity = bool(warn_optical_permittivity)
        self._warned_optical_permittivity = False

    def force(self, r, t, particle):
        """
        F = Q E (zero for a neutral particle that couples through a permanent dipole or anisotropic
        polarisability)
        [N]
        """
        if particle is None:
            _particle_charge(particle, 'UniformElectricField')
        if particle.q == 0:
            p0, α = self._dipoles(particle, orientation=None)
            if p0 is None and α is None:
                _particle_charge(particle, 'UniformElectricField')
            return np.zeros(3)
        return particle.q * self.E

    def potential(self, r, particle, orientation=None):
        """
        U = -Q E·r - p0·E - ½ E·α_static·E
        [J]
        """
        if particle is None:
            _particle_charge(particle, 'UniformElectricField')
        p0, α = self._dipoles(particle, orientation)
        if particle.q == 0 and p0 is None and α is None:
            _particle_charge(particle, 'UniformElectricField')
        U = -particle.q * float(self.E @ as_position(r))
        if p0 is not None:
            U -= float(p0 @ self.E)
        if α is not None:
            U -= 0.5 * float(self.E @ α @ self.E)
        return U

    def stiffness(self, r0=None, particle=None):
        """
        Zero: a uniform force has no gradient
        [N/m]
        """
        return np.zeros((3, 3))

    def _dipoles(self, particle, orientation):
        """(lab-frame permanent dipole p0 or None, lab-frame static polarisability) [C·m, Fm²]"""
        p_body = getattr(particle, 'dipole_moment', None)
        p0 = None if p_body is None else particle.lab_vector(p_body, orientation)
        mat = getattr(particle, 'material', None)
        if mat is not None and getattr(mat, 'permittivity', None) is None:
            return p0, None
        if np.ndim(particle.α) == 0 and getattr(particle, 'has_scalar_polarisability', True):
            α = None  # an isotropic induced dipole is parallel to E: no torque
        else:
            if self._warn_optical_permittivity and not self._warned_optical_permittivity:
                self._warned_optical_permittivity = True
                warnings.warn(
                    'UniformElectricField is evaluating the DC induced dipole from '
                    'particle.static_polarisability_tensor(), which uses the particle\'s optical '
                    'permittivity εr(λ) rather than its static/DC permittivity (e.g. ~2.1 vs ~3.8 for '
                    'fused silica); pass a Material with the DC permittivity for quantitative DC '
                    'induced-dipole torques (warned once per instance).',
                    LevisimWarning, stacklevel=user_stacklevel(),
                )
            α = np.real(particle.lab_tensor(_as_tensor(particle.static_polarisability_tensor()), orientation))
        return p0, α

    def torque(self, r, t, particle, orientation=None):
        """
        Torque on the particle's permanent dipole p0 (`Particle.dipole_moment`, body frame) and on the
        dipole the field induces in an anisotropic particle ::

            τ = p0 × E + (α_static E) × E

        with p0 and the static polarisability tensor in the lab frame of `orientation` (default the
        particle's own). This is the torque used to drive and cool the librations of a near-spherical
        particle with a permanent dipole (Kamba et al., Nat. Commun. 14, 7943 (2023)).
        [N·m]
        """
        from levisim.physics.rotation import dipole_moment_torque, induced_static_torque
        p0, α = self._dipoles(particle, orientation)
        τ = np.zeros(3)
        if p0 is not None:
            τ = τ + dipole_moment_torque(p0, self.E)
        if α is not None:
            τ = τ + induced_static_torque(α, self.E)
        return τ

    def torque_stiffness(self, particle, orientation=None, r0=None):
        """
        K_ij = -∂τ_i/∂θ_j of `torque` for small rotations about the lab axes: -(G_j p0) × E for the
        permanent dipole and -((G_j α - α G_j) E) × E for the induced one. For p0 along E it is
        p0·E·(𝟙 - ÊÊᵀ), a libration frequency √(p0 E/I).
        [N·m/rad]
        """
        from levisim.physics.rotation import GENERATORS, rotated_tensor_derivatives
        p0, α = self._dipoles(particle, orientation)
        K = np.zeros((3, 3))
        for j in range(3):
            dτ = np.zeros(3)
            if p0 is not None:
                dτ = dτ + np.cross(GENERATORS[j] @ p0, self.E)
            if α is not None:
                dα = rotated_tensor_derivatives(α)[0][j]
                dτ = dτ + np.cross(dα @ self.E, self.E)
            K[:, j] = -dτ
        return K

    def __repr__(self):
        return f'UniformElectricField(E={self.E.tolist()} V/m)'

