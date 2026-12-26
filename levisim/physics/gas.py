"""
The background gas (Gas) that the bead is levitated in

References:

- E. Cunningham, *Proc. R. Soc. A* **83**, 357 (1910); P. S. Epstein, *Phys. Rev.* **23**,
  710–733 (1924) (free-molecular drag & slip correction).
- A. Cavalleri et al., *Phys. Lett. A* **374**, 3365–3369 (2010) (rarefied-gas damping & force noise).
"""

import warnings

import numpy as np

from levisim.core.constants import π, c, d_air, kB, m_air
from levisim.core.units import (
    eV, keV,
    mbar,
)
from levisim.core.warnings import LevisimWarning, user_stacklevel


def _equivalent_radius(particle):
    """
    Radius of a sphere, or of the sphere with the volume of any other particle; None for a tabulated
    particle without a volume. The size that the Knudsen number compares the mean free path with
    [m]
    """
    if hasattr(particle, 'r'):
        return float(particle.r)
    try:
        return float((3 * particle.V / (4*π)) ** (1/3))
    except (AttributeError, NotImplementedError, ValueError):
        return None


class Gas:
    """
    The environmental gas that the tweezer levitates the bead in

    ::

        Gas(P=4e-3 mbar, T=300 K, m=m_air, d=d_air, vth=None)

    P = 0 is vacuum: no gas damping and no gas noise. Pressure and temperature must be finite and
    non-negative (T = 0 only in vacuum), the mass and diameter of a molecule positive; a meaningless
    value raises a ValueError, also when an attribute is edited later (``gas.P = ...``).
    """
    _ALLOWED_KWARGS = frozenset({'m', 'd', 'P', 'T', 'vth'})

    def __init__(
        self,
        **kwargs,
    ) -> None:
        """
        Initialises a Gas instance
        """
        unknown = set(kwargs) - self._ALLOWED_KWARGS
        if unknown:
            raise TypeError(f'Gas() got unexpected keyword argument(s): {sorted(unknown)}')
        ############################################################################################
        # DEFINED PROPERTIES
        # ------------------------------------------------------------------------------------------
        # Mass of gas molecule
        # [kg]
        self.m = float(kwargs.get('m', m_air))

        # ------------------------------------------------------------------------------------------
        # Kinetic diameter of gas molecule
        # [m]
        self.d = float(kwargs.get('d', d_air))

        # ------------------------------------------------------------------------------------------
        # Gas pressure
        # [Pa] = [N/m²]
        self.P = float(kwargs.get('P', 4e-3*mbar))

        # ------------------------------------------------------------------------------------------
        # Gas temperature
        # [K]
        self.T = float(kwargs.get('T', 300.0))

        # ------------------------------------------------------------------------------------------
        # Manually overriden value for the thermal gas velocity
        # [m/s]
        self.override_vth = kwargs.get('vth')

    def __setattr__(self, name, value):
        """Sets an attribute, after checking that the state of the gas stays a physical one"""
        if name in ('m', 'd') and not 0 < value < np.inf:
            raise ValueError(f'Gas {name} must be positive and finite, not {value}')
        if name in ('P', 'T') and not 0 <= value < np.inf:
            raise ValueError(f'Gas {name} must be non-negative and finite, not {value}')
        if name == 'override_vth' and value is not None and not 0 <= value < np.inf:
            raise ValueError(f'Gas vth must be non-negative and finite (or None), not {value}')
        state = {**self.__dict__, name: value}
        if state.get('T') == 0 and state['P'] > 0:
            raise ValueError(f'the gas temperature T must be positive at a pressure P > 0 (P = {state["P"]} Pa), not 0')
        super().__setattr__(name, value)

    @classmethod
    def from_damping(
        cls,
        Γth: float,
        bead,
        T: float = 300.0,
        *,
        m: float = m_air,
        d: float = d_air,
        vth: float | None = None,
    ) -> 'Gas':
        """
        Inverse constructor: build a `Gas` whose free-molecular damping on `bead` equals `Γth` [rad/s]
        at temperature `T` [K]. The damping is proportional to the pressure, so ::

            P = Γth / Γth(P = 1 Pa) · 1 Pa

        with the particle's own damping rate, which for a sphere (Epstein drag, αc = γs = 1) gives
        P = Γth · ρ · r · kB · T / ((1 + π/8) · m_gas · 〈v〉). For a non-spherical particle `Γth` is the
        mean of the three translational rates, as `Trap.Γth` is.

        Emits a `LevisimWarning` if the required pressure leaves the free-molecular regime (Knudsen
        number ``Kn = λ_mfp / r < 10``, see `knudsen_number`) or falls below typical XHV limits
        (``1e-12 mbar``).
        """
        Γth = float(Γth)
        T = float(T)
        if Γth < 0:
            raise ValueError(f'Γth must be non-negative, not {Γth}')
        if T <= 0:
            raise ValueError(f'T must be positive [K], not {T}')
        unit_gas = cls(P=1.0, T=T, m=m, d=d, vth=vth)
        if hasattr(bead, 'translational_damping_tensor'):
            Γ_unit = float(np.trace(bead.translational_damping_tensor(unit_gas))) / 3
        else:
            # a sphere-like object with only a radius and a density, as `Trap.Γth` treats it
            Γ_unit = (1 + π/8) * m * unit_gas.vth / (kB * T * float(bead.ρ) * float(bead.r))
        gas = cls(P=Γth / Γ_unit, T=T, m=m, d=d, vth=vth)

        r = _equivalent_radius(bead)
        if r is not None and gas.knudsen_number(r) < 10:
            warnings.warn(
                f'Gas.from_damping: required P = {gas.P / mbar:.3e} mbar gives Knudsen number '
                f'Kn = {gas.knudsen_number(r):.2f} < 10 (outside the free-molecular regime): the real gas damps less at '
                'this pressure (see Gas.knudsen_number).',
                LevisimWarning,
                stacklevel=user_stacklevel(),
            )
        if 0 < gas.P < 1e-12 * mbar:
            warnings.warn(
                f'Gas.from_damping: required P = {gas.P / mbar:.3e} mbar is below typical XHV limits (1e-12 mbar).',
                LevisimWarning,
                stacklevel=user_stacklevel(),
            )
        return gas

    ################################################################################################
    # INFORMATION PRINTING FUNCTIONS
    # ----------------------------------------------------------------------------------------------
    @property
    def info(self):
        """
        Prints information on the Gas instance
        """
        print(self.info_str)

    @property
    def info_str(self):
        """
        String describing the Gas instance
        """
        return (
            f'Gas(id={id(self)}'
            f'\n    m = {self.m :.5e} kg'
            f'\n    P = {self.P / mbar:.5e} mbar'
            f'\n    T = {self.T :.5f} K'
            f'\n'
            f'\n    〈v〉 = {self.vth :.5f} m/s'
            f'\n    〈p〉 = {self.pth :.5e} kg·m/s'
            f'\n    〈p〉 = {self.pth / (keV/c):.5f} keV/c'
            f'\n    〈KE〉 = {self.KE / eV:.5f} eV'
            f'\n    〈KE〉= {self.KE / kB:.5f} K'
            f'\n)'
        )

    ################################################################################################
    # DERIVED PROPERTIES
    # ----------------------------------------------------------------------------------------------
    @property
    def vth(self):
        """
        Average speed of a gas molecule
        [m/s]
        """
        if self.override_vth is not None:
            return float(self.override_vth)

        # NOTE: https://en.wikipedia.org/wiki/Thermal_velocity#In_three_dimensions
        # "Root-mean square" (rms) value has factor = 3
        # "Most probable" (peak of Maxwell-Boltzmann) has a factor = 2
        # Expected value i.e. 〈.〉 has a factor = 8/π
        # NOTE: answer to "why the expected value and not the other options?": it is not a free choice.
        # The gas damping (Trap.Γth) is the Epstein (Phys. Rev. 23, 710 (1924)) free-molecular drag,
        # as used by Cavalleri et al. (Phys. Lett. A 374, 3365 (2010)): the momentum delivered to the
        # bead is set by the molecular flux onto its surface, n〈v〉/4 per unit area, and integrating
        # over the Maxwell-Boltzmann distribution produces the mean speed 〈v〉 = √(8kBT/πm) itself.
        # Indeed Γth = (1 + π/8) m_gas 〈v〉 P / (kB T ρ r) is exactly the Epstein drag force per unit
        # momentum, F/(M v) = (1 + π/8)(4π/3) r² n m_gas 〈v〉 / M, for diffuse reflection with full
        # accommodation. Using v_rms (factor 3) or v_p (factor 2) would mis-scale Γth by
        # √(3π/8) = 1.085 or √(π/4) = 0.886.
        factor = 8 / π
        return np.sqrt(factor * kB * self.T / self.m)

    @property
    def pth(self):
        """
        Average momentum of a gas molecule
        [kg·m/s]
        """
        return self.m * self.vth

    @property
    def KE(self):
        """
        Average kinetic energy of a gas molecule, (3/2) kB T
        [J]
        """
        return 1.5 * kB * self.T

    @property
    def number_density(self):
        """
        Ideal-gas molecular number density, n = P / (kB T)
        [m⁻³]
        """
        if self.P == 0:
            return 0.0
        return self.P / (kB * self.T)

    @property
    def mean_free_path(self):
        """
        Mean free path of a gas molecule, kB T / (√2 π d² P)
        [m]
        """
        if self.P == 0:
            return np.inf
        return kB * self.T / (np.sqrt(2) * π * self.d**2 * self.P)

    def knudsen_number(self, radius):
        """
        Knudsen number Kn = λ_mfp / radius of a particle of that radius [m]
        [·]

        levisim's gas damping and gas noise are those of a free-molecular gas, Kn ≫ 1: the molecules
        that leave the particle do not meet the arriving ones. In a denser gas the drag grows more
        slowly with pressure and ends at the Stokes drag of a viscous fluid, which does not depend on
        it. The free-molecular drag is then too large, by a factor of up to about 1 + 0.6/Kn (0.6/Kn is
        its ratio to the Stokes drag): 1.06 at Kn = 10, 1.6 at Kn = 1 and 10 for a sphere of radius
        1 μm in air at atmospheric pressure (Kn = 0.07). `Trap` and `Gas.from_damping` issue a
        `LevisimWarning` for Kn < 10.
        """
        return self.mean_free_path / radius
