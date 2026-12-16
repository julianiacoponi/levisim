"""
The background gas (Gas) that the bead is levitated in

References:

- E. Cunningham, *Proc. R. Soc. A* **83**, 357 (1910); P. S. Epstein, *Phys. Rev.* **23**,
  710–733 (1924) (free-molecular drag & slip correction).
- S. A. Beresnev, V. G. Chernyak & G. A. Fomyagin, *J. Fluid Mech.* **219**, 405–421 (1990);
  A. Cavalleri et al., *Phys. Lett. A* **374**, 3365–3369 (2010) (rarefied-gas damping & force noise).
"""

import warnings

import numpy as np

from levisim.core.constants import π, c, d_air, kB, m_air
from levisim.core.units import (
    eV, keV,
    mbar,
)


class Gas:
    """
    The environmental gas that the tweezer levitates the bead in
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
        Inverse Epstein constructor: build a `Gas` whose free-molecular damping on `bead` equals
        `Γth` [rad/s] at temperature `T` [K]::

            P = Γth · ρ · r · kB · T / ((1 + π/8) · m_gas · 〈v〉)

        Emits a `UserWarning` if the required pressure leaves the free-molecular Epstein regime
        (Knudsen number ``Kn = λ_mfp / r < 10``) or falls below typical XHV limits (``1e-12 mbar``).
        """
        Γth = float(Γth)
        T = float(T)
        if Γth < 0:
            raise ValueError(f'Γth must be non-negative, not {Γth}')
        if T <= 0:
            raise ValueError(f'T must be positive [K], not {T}')
        vth_eff = float(vth) if vth is not None else float(np.sqrt(8.0 * kB * T / (π * m)))
        r = float(bead.r if hasattr(bead, 'r') else bead.equivalent_radius)
        ρ = float(bead.ρ)
        P = Γth * ρ * r * kB * T / ((1.0 + π / 8.0) * m * vth_eff)

        if P > 0.0:
            λ_mfp = kB * T / (np.sqrt(2.0) * π * d**2 * P)
            Kn = λ_mfp / r
            if Kn < 10.0:
                warnings.warn(
                    f'Gas.from_damping: required P = {P / mbar:.3e} mbar gives Knudsen number '
                    f'Kn = {Kn:.2f} < 10 (outside the free-molecular Epstein regime).',
                    UserWarning,
                    stacklevel=2,
                )
            if P < 1e-12 * mbar:
                warnings.warn(
                    f'Gas.from_damping: required P = {P / mbar:.3e} mbar is below typical XHV limits (1e-12 mbar).',
                    UserWarning,
                    stacklevel=2,
                )
        return cls(P=P, T=T, m=m, d=d, vth=vth)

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

