"""
Central pair interactions between spheres: Coulomb, Newtonian gravity and Casimir

Each is a power law in a (possibly shifted) distance, ::

    U_jk(r) = C_jk · (r - s_jk)^(-n)

with r the centre-to-centre distance. `PowerLawPairInteraction` evaluates U, U' and U'' from the
triple (C, s, n), which is also what the compiled multi-particle kernel reads, so the NumPy and
numba time loops share one definition of each force.

References:

- H. B. G. Casimir & D. Polder, *Phys. Rev.* **73**, 360 (1948) (retarded dipole interaction).
- G. L. Klimchitskaya, U. Mohideen & V. M. Mostepanenko, *Rev. Mod. Phys.* **81**, 1827 (2009)
  (Lifshitz theory & proximity-force approximation).
"""

import warnings

import numpy as np
from scipy.integrate import quad

from levisim.core.constants import G as G_newton, c, kB, ħ, ε0, π
from levisim.core.warnings import LevisimWarning, user_stacklevel
from levisim.physics.interactions.base import (
    PairInteraction,
    particle_half_dimensions,
    particle_radius,
)

__all__ = [
    'Casimir',
    'Coulomb',
    'G_newton',
    'NewtonianGravity',
    'PowerLawPairInteraction',
    'lifshitz_plate_factor',
]

# Coulomb constant 1/(4πε0) [N·m²/C²]
k_Coulomb = 1 / (4 * π * ε0)


class PowerLawPairInteraction(PairInteraction):
    """
    A central pair potential U = C·(r - s)^(-n), see `power_law(particle_j, particle_k)`
    """

    def power_law(self, particle_j, particle_k):
        """(C, s, n) of the pair: U = C·(r - s)^(-n) [J·mⁿ, m, ·]"""
        raise NotImplementedError

    def pair_derivatives(self, r, particle_j, particle_k):
        C, s, n = self.power_law(particle_j, particle_k)
        d = r - s
        U = C * d**(-n)
        return U, -n * U / d, n * (n + 1) * U / d**2


class Coulomb(PowerLawPairInteraction):
    """
    Coulomb interaction of charged particles, U = q_j·q_k / (4πε0·r)

    The charges are `Particle.q` = charge·e [C] (`Particle(charge=...)` in units of e). A sphere
    with a uniform (or spherically symmetric) charge acts as a point charge outside contact;
    induced (image) dipoles are not included.
    """

    def power_law(self, particle_j, particle_k):
        return k_Coulomb * particle_j.q * particle_k.q, 0.0, 1

    def contact_distance(self, particle_j, particle_k):
        return _touching_distance(particle_j, particle_k)


class NewtonianGravity(PowerLawPairInteraction):
    """
    Newtonian gravity between particles, U = -G·m_j·m_k / r

    Exact for spheres of spherically symmetric density outside contact (shell theorem); for other
    shapes it is the leading (monopole) term. G is CODATA 2022's (levisim.core.constants.G).
    """

    def power_law(self, particle_j, particle_k):
        return -G_newton * particle_j.m * particle_k.m, 0.0, 1

    def contact_distance(self, particle_j, particle_k):
        return _touching_distance(particle_j, particle_k)


def _touching_distance(particle_j, particle_k):
    """
    R_j + R_k [m], with R the radius of a sphere, and for another shape that of the largest sphere
    about the centre that fits inside: closer particles overlap whatever their orientation
    """
    return particle_half_dimensions(particle_j)[0] + particle_half_dimensions(particle_k)[0]


def _li4(x):
    """Polylogarithm Li₄(x) = Σ xⁿ/n⁴ for 0 ≤ x ≤ 1 [·]"""
    if x >= 1:
        return π**4 / 90
    if x <= 0:
        return 0.0
    n = np.arange(1, 2001)
    return float(np.sum(x**n / n**4))


def lifshitz_plate_factor(ε_j, ε_k=None):
    """
    Ratio η of the zero-temperature Casimir energy between two dielectric half-spaces of
    frequency-independent permittivities ε_j, ε_k to that between ideal mirrors, -π²ħc/(720a³)

    From the Lifshitz formula at T = 0 (Lifshitz, Sov. Phys. JETP 2, 73 (1956); in the form of
    Klimchitskaya, Mohideen and Mostepanenko, Rev. Mod. Phys. 81, 1827 (2009), Eqs. (3)-(7) with
    kB·T/2π·Σ' → ħ/4π²·∫dξ), ::

        E(a) = ħ/(4π²) ∫dξ ∫k dk Σ_TM,TE ln(1 - r_j·r_k·e^(-2aq)),   q = √(k² + ξ²/c²)

    With ε independent of frequency the reflection coefficients depend only on p = ξ/(cq), so the
    q-integral is done in closed form, ∫q² ln(1 - R e^(-2aq)) dq = -Li₄(R)/(4a³), and ::

        η = (45/π⁴) ∫₀¹ dp [Li₄(r_TM,j·r_TM,k) + Li₄(r_TE,j·r_TE,k)]
        r_TM = (ε - s)/(ε + s),  r_TE = (1 - s)/(1 + s),  s = √(1 - p² + ε·p²)

    η → 1 for ε → ∞ (ideal mirrors). A frequency-independent ε is the nondispersive
    approximation: it describes the retarded regime only, where the gap is much larger than the
    wavelengths of the material's absorption lines, with ε their static value.
    [·]
    """
    ε_k = ε_j if ε_k is None else ε_k
    if not (ε_j > 1 and ε_k > 1):
        raise ValueError(f'lifshitz_plate_factor needs permittivities > 1, not {ε_j}, {ε_k}')

    def integrand(p):
        total = 0.0
        r_TM, r_TE = [], []
        for ε in (ε_j, ε_k):
            s = np.sqrt(1 - p**2 + ε * p**2)
            r_TM.append((ε - s) / (ε + s))
            r_TE.append((1 - s) / (1 + s))
        total += _li4(r_TM[0] * r_TM[1])
        total += _li4(r_TE[0] * r_TE[1])
        return total

    value, _ = quad(integrand, 0.0, 1.0, epsabs=1e-13, epsrel=1e-11, limit=200)
    return 45 / π**4 * value


class Casimir(PowerLawPairInteraction):
    """
    Casimir (retarded van der Waals) attraction between two dielectric spheres at zero temperature

    Two limits, chosen with `model` (there is no closed form in between; use the one whose
    validity range contains the separations of interest):

    - ``model='casimir_polder'`` (default): two polarisable dipoles, separation r ≫ R_j + R_k, ::

          U = -(23ħc / 4π) · α_j·α_k / r⁷,   α = R³·(ε - 1)/(ε + 2)

      (Casimir and Polder, Phys. Rev. 73, 360 (1948), with the static polarisability volume of a
      dielectric sphere; the same form as Eq. (4) of van de Kamp et al., Phys. Rev. A 102, 062807
      (2020)). Valid for r ≫ R_j, R_k (dipole limit). For metals this is the electric part alone: a
      sphere that the field does not penetrate also has the magnetic polarisability -R³/2, which raises
      23 to 143/4, 1.55 times the force (Emig et al., Phys. Rev. Lett. 99, 170403 (2007)).
    - ``model='proximity_force'``: the proximity-force (Derjaguin) approximation for a gap
      d = r - R_j - R_k ≪ R_j, R_k: the force is 2π·R_eff times the energy per area between
      half-spaces (Klimchitskaya et al., Rev. Mod. Phys. 81, 1827 (2009), Eq. (16) and Eq. (2)), ::

          U = -η · π³ħc·R_eff / (720·d²),   R_eff = R_j·R_k/(R_j + R_k)

      with η = `lifshitz_plate_factor`(ε_j, ε_k) (η = 1 with ``ideal_mirrors=True``). For two equal
      spheres this is the expression -f₀·π³ħcR/(1440·d²) quoted by Krisnanda et al., npj Quantum
      Inf. 6, 12 (2020). Valid for d ≪ R (PFA).

    Both take ε as independent of frequency. A real material shows its static ε only at distances well
    beyond the wavelengths of all its absorption lines (9 to 22 μm for the infrared ones of silica), so
    no constant is quantitative for silica. Compared with the Lifshitz formula for its ε(iξ), the
    optical 1.98 gives 1.1, 0.9 and 0.7 of the proximity force at gaps of 20, 33 and 100 nm, and the
    static 3.8 gives 3.5, 3.0 and 2.4 times it. The optical value is the closer one below about 0.3 to
    0.4 μm (Casimir-Polder: 0.7 to 0.9 μm), where each is off by a factor of about 2, the static one
    above.

    Both are zero-temperature results, for distances well below the thermal wavelength λ_T = ħc/(kB·T)
    (7.6 μm at 300 K, 0.57 mm at 4 K). The force at T is larger by 7 % at a gap of 0.13·λ_T (1 μm at
    300 K) between dielectrics and 4 times larger at λ_T; the Casimir-Polder energy is larger by 2 % at
    0.4·λ_T (3 μm) and 1.6 times larger at λ_T.

    Keyword arguments:

    - model ['casimir_polder']: 'casimir_polder' or 'proximity_force'
    - permittivity [None]: the relative permittivity ε of every particle (a number), or None to use
      each particle's `εr`, the optical one (1.98 for the default silica, whose static value is ≈ 3.8);
      see above for which is closer
    - ideal_mirrors [False]: proximity_force only, use η = 1 (perfectly reflecting surfaces, an
      upper bound)
    - validity_warning_ratio [3.0]: a LevisimWarning is issued once if 'casimir_polder' is evaluated at
      r < ratio·(R_j + R_k), or 'proximity_force' at a gap d > min(R_j, R_k)/ratio, and once if it is
      evaluated beyond 0.4·λ_T or 0.13·λ_T; 0 switches these warnings off
    - T [None]: the temperature of the surroundings [K], for that warning only; None for the gas
      temperature of the host's traps (the highest), or 300 K without a host
    """

    MODELS = ('casimir_polder', 'proximity_force')
    # the distance (r, or the gap) in units of λ_T = ħc/(kB·T) beyond which the thermal part matters
    THERMAL_LIMITS = {'casimir_polder': 0.4, 'proximity_force': 0.13}

    def __init__(self, model='casimir_polder', permittivity=None, ideal_mirrors=False, pairs=None,
                 validity_warning_ratio=3.0, T=None):
        super().__init__(pairs=pairs)
        if model not in self.MODELS:
            raise ValueError(f'Casimir model must be one of {self.MODELS}, not {model!r}')
        if ideal_mirrors and model != 'proximity_force':
            raise ValueError("ideal_mirrors=True applies to model='proximity_force' only")
        if T is not None and not T >= 0:
            raise ValueError(f'Casimir T must be a temperature in K (≥ 0), not {T!r}')
        self.model = model
        self.permittivity = permittivity
        self.ideal_mirrors = bool(ideal_mirrors)
        self.validity_warning_ratio = float(validity_warning_ratio)
        self.T = 300.0 if T is None else float(T)
        self._given_T = T is not None
        self._warned = set()
        self._plate_factors = {}

    def __repr__(self):
        return f'Casimir(model={self.model!r}, permittivity={self.permittivity})'

    def attach_traps(self, traps):
        """Takes the highest gas temperature of the host's traps as T, unless T was given"""
        if not self._given_T:
            self.T = float(max(trap.gas.T for trap in traps))

    def _ε(self, particle):
        ε = self.permittivity if self.permittivity is not None else np.real(particle.εr)
        return float(ε)

    @staticmethod
    def _radii(particle_j, particle_k):
        R_j, R_k = particle_radius(particle_j), particle_radius(particle_k)
        if R_j is None or R_k is None:
            raise ValueError('Casimir needs spherical particles with a radius r')
        return R_j, R_k

    def plate_factor(self, ε_j, ε_k):
        """η of the proximity-force model for these permittivities (cached) [·]"""
        if self.ideal_mirrors:
            return 1.0
        key = (ε_j, ε_k)
        if key not in self._plate_factors:
            self._plate_factors[key] = lifshitz_plate_factor(ε_j, ε_k)
        return self._plate_factors[key]

    def power_law(self, particle_j, particle_k):
        R_j, R_k = self._radii(particle_j, particle_k)
        ε_j, ε_k = self._ε(particle_j), self._ε(particle_k)
        if self.model == 'casimir_polder':
            α_j = R_j**3 * (ε_j - 1) / (ε_j + 2)
            α_k = R_k**3 * (ε_k - 1) / (ε_k + 2)
            return -23 * ħ * c / (4 * π) * α_j * α_k, 0.0, 7
        R_eff = R_j * R_k / (R_j + R_k)
        return -self.plate_factor(ε_j, ε_k) * π**3 * ħ * c * R_eff / 720, R_j + R_k, 2

    def contact_distance(self, particle_j, particle_k):
        return sum(self._radii(particle_j, particle_k))

    def check_separation(self, r, particle_j, particle_k):
        super().check_separation(r, particle_j, particle_k)
        ratio = self.validity_warning_ratio
        if ratio <= 0:
            return
        R_j, R_k = self._radii(particle_j, particle_k)
        gap = r - R_j - R_k
        if self.model == 'casimir_polder' and r < ratio * (R_j + R_k):
            self._warn_once('shape', '{:.3g} m < {:g}·(R_j + R_k): the dipole (Casimir-Polder) limit is not accurate here',
                            r, ratio)
        elif self.model == 'proximity_force' and gap > min(R_j, R_k) / ratio:
            self._warn_once('shape', '{:.3g} m (gap) > min(R)/{:g}: the proximity-force approximation is not accurate'
                            ' here', gap, ratio)
        distance = r if self.model == 'casimir_polder' else gap
        limit = self.THERMAL_LIMITS[self.model]
        if kB * self.T * distance > limit * ħ * c:
            self._warn_once('thermal', '{:.3g} m is more than {:g} of the thermal wavelength ħc/(kB·T) = {:.3g} m at'
                            ' T = {:g} K: the thermal part, which this zero-temperature force leaves out, grows from a'
                            ' few per cent there to the size of the force itself at the thermal wavelength (T= sets the'
                            ' temperature, validity_warning_ratio=0 silences the warnings)',
                            distance, limit, ħ * c / (kB * self.T), self.T)

    def _warn_once(self, key, message, *args):
        if key in self._warned:
            return
        self._warned.add(key)
        warnings.warn(f'Casimir(model={self.model!r}): {message.format(*args)} (warned once per instance)',
                      LevisimWarning, stacklevel=user_stacklevel())
