"""
Decoherence budget of levitated particles: heating rates per mode, in phonons per second

The rates add to the noise of the linear model, as the photon recoil already does in MultiTrap (an
extra heating rate Γ_h is the same as raising the bath occupation n → n + Γ_h/Γ; see
`levisim.multiphysics.covariance.quadrature_matrices(..., extra_heating=...)`). They are:

- gas: the Brownian heating of levisim's gas bath, Γ_gas·n_th with n_th the Bose-Einstein occupation
  at the gas temperature (`Dimension.Γ_gas`, `Dimension.noise_phonons_exact`). Every molecule is taken
  to leave the surface with the temperature of the gas
- gas_hot_surface: what is added if it leaves with the internal temperature T_i of the particle,
  [D(T_i) - D(T_gas)]/(mħΩ), from the momentum diffusion tensor D (d〈p²〉/dt = 2D) of Martinetz et
  al., Phys. Rev. E 97, 052112 (2018) with full accommodation
  (`Particle.translational_diffusion_tensor`; `rotational_diffusion_tensor` for a libration). For a
  sphere D(T_i)/D(T_gas) = (4 + 4γ² + πγ)/(8 + π) with γ² = T_i/T_gas: 1.48 at 600 K and 2.07 at
  1000 K in a gas of 300 K. It is negative for a particle colder than the gas. The damping changes
  too, by (1 + πγ/8)/(1 + π/8) (1.12 and 1.23), which is not applied to the model
- trap_elements: the noise of the trap's own elements, such as the electrode noise of a `PaulTrap` or
  the Johnson noise of an `EddyCurrentDamping` (`Dimension.element_heating_rate`)
- photon_recoil: the recoil of the tweezer photons the particle scatters
  (`Trap.photon_recoil_heating_rates`, rescaled to the mode's frequency as in MultiTrap)
- blackbody_scattering, blackbody_emission, blackbody_absorption: thermal photons, from the
  localisation parameters of Romero-Isart, Phys. Rev. A 84, 052121 (2011), Eqs. (28)-(29) ::

      Λ_sc     = 8!·8ζ(9)·c·R⁶/(9π) · (kB·T_e/ħc)⁹ · Re[(ε_bb - 1)/(ε_bb + 2)]²
      Λ_e(a)   = 16π⁵·c·R³/189 · (kB·T_i(e)/ħc)⁶ · Im[(ε_bb - 1)/(ε_bb + 2)]

  with T_e the environment and T_i the particle's internal temperature, and ε_bb the permittivity
  averaged over the thermal spectrum (default 2.1 + 0.57i, silica, Table III of that paper: give that
  of the material for any other particle, which can differ by orders of magnitude). A
  localisation term dρ/dt = -Λ[x, [x, ρ]] heats a mode at 2Λ·x_zpf² phonons per second
  (d〈p²〉/dt = 2ħ²Λ, so dE/dt = ħ²Λ/m). A particle of another shape has the rates of the sphere of
  its volume; the emission of a thin disc of silica is 1.3 to 1.6 times larger, that of a needle up
  to 1.2 times
- electric_field_noise: a charged particle in fluctuating electric fields (patch potentials, or
  electrodes that the trap does not contain), Γ = q²·S_E(Ω)/(4mħΩ) with S_E the single-sided
  electric-field noise spectral
  density at the mode frequency [V²/m²/Hz] (Brownnutt et al., Rev. Mod. Phys. 87, 1419 (2015),
  Eq. (10) without RF micromotion). Electrode voltage noise S_V on electrodes a distance d away
  gives S_E ≈ S_V/d² (times a geometry factor of order one). The noise that a `PaulTrap` was given
  is under trap_elements

These rates are valid in the long-wavelength (localisation) regime and for Q = Ω/Γ ≫ 1, which is
where levisim's linear Gaussian model applies. The blackbody rates are those of a point dipole,
valid for spheres much smaller than the thermal wavelength, R·kB·T/(ħc) ≪ 1 (ħc/kB·T = 0.57 mm at
4 K, 7.6 μm at 300 K). Against Mie theory with the default permittivity, the scattering is 1.3, 4 and
84 times too large at R·kB·T/(ħc) = 0.1, 0.2 and 0.5, while emission and absorption are up to 20 % too
small between 0.1 and 0.5, and 1.6 times too large at 1. Above 0.1 `decoherence_budget` issues a
LevisimWarning and lists the modes in `DecoherenceBudget.warnings`.

References
----------
- W. P. Bowen & G. J. Milburn, *Quantum Optomechanics* (CRC Press, 2015), Ch. 3 & 10
- C. Gonzalez-Ballestero et al., *Science* **374**, eabg3027 (2021)
- O. Romero-Isart, *Phys. Rev. A* **84**, 052121 (2011), Eqs. (28)–(29) & Table III
- M. Brownnutt, M. Kumph, P. Rabl & R. Blatt, *Rev. Mod. Phys.* **87**, 1419 (2015), Eq. (10)
- P. S. Epstein, *Phys. Rev.* **23**, 710 (1924); A. Cavalleri et al., *Phys. Lett. A* **374**, 3365 (2010)
- C. Gonzalez-Ballestero et al., *Phys. Rev. A* **100**, 013805 (2019), Eq. (B33)
- L. Martinetz, K. Hornberger & B. A. Stickler, *Phys. Rev. E* **97**, 052112 (2018), Eq. (41)
- J. Piotrowski et al., *Nat. Phys.* **19**, 1009 (2023), Eq. (4)
"""

import math
import warnings

import numpy as np
from scipy.special import zeta

from levisim.core.constants import c, kB, ħ, π
from levisim.core.warnings import LevisimWarning, user_stacklevel
from levisim.physics.gas import _equivalent_radius
from levisim.physics.interactions.base import particle_half_dimensions

__all__ = [
    'DEFAULT_BLACKBODY_PERMITTIVITY',
    'DecoherenceBudget',
    'blackbody_localisation_parameters',
    'decoherence_budget',
    'electric_field_noise_heating_rate',
    'localisation_heating_rate',
]

# permittivity of silica averaged over the thermal spectrum (Romero-Isart 2011, Table III)
DEFAULT_BLACKBODY_PERMITTIVITY = 2.1 + 0.57j

MECHANISMS = (
    'gas', 'gas_hot_surface', 'trap_elements', 'photon_recoil', 'blackbody_scattering', 'blackbody_emission',
    'blackbody_absorption', 'electric_field_noise',
)


def blackbody_localisation_parameters(R, T_environment, T_internal=None, ε_bb=DEFAULT_BLACKBODY_PERMITTIVITY):
    """
    Localisation parameters (Λ_sc, Λ_e, Λ_a) of a dielectric sphere of radius R by blackbody
    radiation: scattering of and absorption from the environment at T_environment, and emission at
    the particle's internal temperature T_internal (default T_environment); Romero-Isart, Phys. Rev.
    A 84, 052121 (2011), Eqs. (28)-(29).

    Note: ``Λ_sc`` follows Romero-Isart (2011) Eq. (28) literally with ``Re[(ε_bb - 1)/(ε_bb + 2)]²``;
    exact Rayleigh scattering cross-sections use ``|(ε_bb - 1)/(ε_bb + 2)|²`` (a ~12.5% difference for
    ``ε_bb = 2.1 + 0.57j``, negligible where absorption/emission dominate in the dipole limit).
    [1/(m²·s) each]
    """
    T_internal = T_environment if T_internal is None else T_internal
    response = (ε_bb - 1) / (ε_bb + 2)
    Λ_sc = (math.factorial(8) * 8 * zeta(9) * c * R**6 / (9 * π)
            * (kB * T_environment / (ħ * c))**9 * np.real(response)**2)
    prefactor = 16 * π**5 * c * R**3 / 189 * np.imag(response)
    Λ_e = prefactor * (kB * T_internal / (ħ * c))**6
    Λ_a = prefactor * (kB * T_environment / (ħ * c))**6
    return float(Λ_sc), float(Λ_e), float(Λ_a)


def localisation_heating_rate(Λ, m, Ω):
    """
    Heating rate of a mode of mass m and frequency Ω under dρ/dt = -Λ[x, [x, ρ]]: 2Λ·x_zpf² = ħΛ/(mΩ)
    [phonons/s]
    """
    return ħ * Λ / (m * Ω)


def electric_field_noise_heating_rate(q, S_E, m, Ω):
    """
    Heating rate q²·S_E/(4mħΩ) of a charge q [C] in an electric field of single-sided noise spectral
    density S_E [V²/m²/Hz] at the mode frequency (Brownnutt et al., RMP 87, 1419 (2015), Eq. (10))
    [phonons/s]
    """
    return q**2 * S_E / (4 * m * ħ * Ω)


class DecoherenceBudget(dict):
    """
    {label: {mechanism: rate [phonons/s], ..., 'total': ...}} with helpers

    - `table()`: a plain-text table, one row per mode
    - `totals()`: {label: total rate}
    - `extra_heating(exclude=None)`: {label: rate} summed over the mechanisms that the MultiTrap's
      noise does not already contain, for `covariance.quadrature_matrices(..., extra_heating=...)`
    - `to_dataframe()`: a pandas DataFrame (needs pandas)
    - `included`: the mechanisms already in the MultiTrap's noise ('gas', 'trap_elements', and
      'photon_recoil' with MultiTrap(photon_recoil=True))
    - `warnings`: what the rates leave out or where they leave their validity, one entry per mode
    """

    included = ('gas', 'trap_elements')
    warnings = ()
    # modes without damping, in whose noise MultiTrap cannot include the trap elements
    _undamped = ()

    def totals(self):
        """{label: total heating rate} [phonons/s]"""
        return {label: rates['total'] for label, rates in self.items()}

    def extra_heating(self, exclude=None):
        """{label: summed rate of the mechanisms not in `exclude` (default `included`)} [phonons/s]"""
        def left_out(label, name):
            if exclude is None:
                return name in self.included and not (name == 'trap_elements' and label in self._undamped)
            return name in exclude

        return {
            label: sum(rate for name, rate in rates.items() if name in MECHANISMS and not left_out(label, name))
            for label, rates in self.items()
        }

    def table(self):
        """The budget as plain text, one row per mode [phonons/s]"""
        names = [*MECHANISMS, 'total']
        lines = [f'{"mode":>6s} ' + ' '.join(f'{name:>21s}' for name in names)]
        for label, rates in self.items():
            lines.append(f'{label:>6s} ' + ' '.join(f'{rates[name]:21.4g}' for name in names))
        return '\n'.join(lines)

    def to_dataframe(self):
        """The budget as a pandas DataFrame indexed by mode [phonons/s]"""
        try:
            import pandas as pd
        except ImportError as exc:
            raise ImportError(
                'DecoherenceBudget.to_dataframe() requires pandas; install it with `pip install pandas`'
            ) from exc
        return pd.DataFrame.from_dict(self, orient='index')

    def __str__(self):
        return self.table()


def _hot_surface_heating_rate(dim, T_internal):
    """
    What a surface at T_internal adds to the heating by the gas, whose bath assumes a surface at the
    temperature of the gas, with full accommodation
    [phonons/s]
    """
    trap = dim.trap
    if T_internal == trap.gas.T or not dim.Γ_gas > 0:
        return 0.0
    if dim.is_libration:
        from levisim.physics.rotation import LIBRATION_AXIS_INDEX
        tensor, axis = trap.bead.rotational_diffusion_tensor, LIBRATION_AXIS_INDEX[dim.axis]
    else:
        tensor, axis = trap.bead.translational_diffusion_tensor, 'xyz'.index(dim.axis)
    D = [
        np.diag(trap.bead.to_lab_frame(tensor(trap.gas, surface_temperature_ratio=ratio)))[axis]
        for ratio in (np.sqrt(T_internal / trap.gas.T), 1.0)
    ]
    return float(D[0] - D[1]) / (dim.m * ħ * dim.Ω)


def decoherence_budget(mtrap, T_environment=None, T_internal=None, ε_bb=DEFAULT_BLACKBODY_PERMITTIVITY,
                       electric_field_noise=0.0):
    """
    Heating rates of every mode of a MultiTrap (physical parameters), by mechanism

    - T_environment [the gas temperature]: temperature of the thermal radiation [K]
    - T_internal [T_environment]: internal (bulk) temperature of the particles [K], a number or a
      list with one per trap; laser absorption usually makes it larger than T_environment. It sets the
      blackbody emission and the temperature with which the gas molecules leave the surface
    - ε_bb [2.1 + 0.57i]: permittivity averaged over the thermal spectrum. The default is that of
      silica; give another for particles of another material
    - electric_field_noise [0]: single-sided electric-field noise S_E [V²/m²/Hz] at each particle, a
      number or a dict whose keys are trap indices or labels, such as {1: S_E, 'x2': S_E} (a label
      counts before the index of its trap); it heats charged particles only (`Particle.charge`)

    Each rate uses the mode's frequency `Dimension.Ω` (with any static shifts) and its x_zpf. The
    photon recoil is reported whether or not the MultiTrap includes it in its noise
    (`DecoherenceBudget.included` lists those that are). For librational modes (`'α'`, `'β'`, `'γ'`),
    rotational gas damping and `Trap.libration_recoil_heating_rates` are used; the translational
    blackbody-localisation and point-charge electric-field-noise formulas are omitted (reported as 0).
    Mechanisms, formulas and sources are in the module docstring.

    Issues a LevisimWarning, and lists the modes in `DecoherenceBudget.warnings`, where the blackbody
    rates leave the dipole limit, and where a `TabulatedParticle` lacks the volume they need or the
    gas tables for its internal temperature.
    [DecoherenceBudget of phonons/s]
    """
    if mtrap.toy_params:
        raise ValueError('decoherence_budget needs physical parameters (particles, traps and gas), not toy_params')
    T_environment = mtrap.gas.T if T_environment is None else T_environment
    T_internal = T_environment if T_internal is None else T_internal
    if np.ndim(T_internal) == 1 and len(T_internal) != mtrap.num_traps:
        raise ValueError(f'T_internal has {len(T_internal)} entries but num_traps = {mtrap.num_traps}: give one per trap')
    if isinstance(electric_field_noise, dict):
        unknown = [key for key in electric_field_noise if key not in mtrap.labels and key not in range(1, mtrap.num_traps + 1)]
        if unknown:
            raise ValueError(
                f'electric_field_noise has the keys {unknown}, which are neither trap indices (1 to {mtrap.num_traps}) nor'
                f' labels of the modes ({", ".join(mtrap.labels)})'
            )
    budget = DecoherenceBudget()
    budget.included = (*DecoherenceBudget.included, 'photon_recoil') if mtrap.photon_recoil else DecoherenceBudget.included
    budget._undamped = tuple(label for label, dim in mtrap.dimensions.items() if not dim.Γ > 0)
    beyond_dipole, left_out = [], []
    for label, dim in mtrap.dimensions.items():
        trap = dim.trap
        particle = trap.bead
        n = dim.trap_index
        T_i = T_internal[n - 1] if np.ndim(T_internal) == 1 else T_internal
        rates = dict.fromkeys(MECHANISMS, 0.0)
        rates['gas'] = dim.Γ_gas * dim.noise_phonons_exact
        rates['trap_elements'] = dim.element_heating_rate
        rates['photon_recoil'] = float(trap._recoil_heating_rate(dim.axis, dim.Ω))
        try:
            rates['gas_hot_surface'] = _hot_surface_heating_rate(dim, T_i)
        except NotImplementedError:
            left_out.append(f'{label}: heating by the gas of a surface at {T_i:g} K (no gas tables for it)')
        if not dim.is_libration:
            R = _equivalent_radius(particle)
            if R is None:
                left_out.append(f'{label}: blackbody rates (the particle has no volume)')
            else:
                size = max(particle_half_dimensions(particle)[1], R) * kB / (ħ * c)
                for name, T in (('scattering and absorption', T_environment), ('emission', T_i)):
                    if size * T > 0.1:
                        beyond_dipole.append(f'{label}: R·kB·T/(ħc) = {size * T:.3g} > 0.1 for the {name}')
                Λ_sc, Λ_e, Λ_a = blackbody_localisation_parameters(R, T_environment, T_i, ε_bb)
                rates['blackbody_scattering'] = localisation_heating_rate(Λ_sc, dim.m, dim.Ω)
                rates['blackbody_emission'] = localisation_heating_rate(Λ_e, dim.m, dim.Ω)
                rates['blackbody_absorption'] = localisation_heating_rate(Λ_a, dim.m, dim.Ω)
            S_E = electric_field_noise
            if isinstance(S_E, dict):
                S_E = S_E.get(label, S_E.get(n, 0.0))
            if S_E and particle.q:
                rates['electric_field_noise'] = electric_field_noise_heating_rate(particle.q, S_E, dim.m, dim.Ω)
        rates['total'] = sum(rates[name] for name in MECHANISMS)
        budget[label] = rates
    budget.warnings = (*beyond_dipole, *left_out)
    if beyond_dipole:
        warnings.warn(
            'decoherence_budget: the blackbody rates are those of a point dipole, and these modes are outside its'
            f' validity: {"; ".join(beyond_dipole)}. The scattering rate is too large there (for silica 1.3 times at'
            ' 0.1, 4 times at 0.2, 84 times at 0.5); emission and absorption are up to 20 % too small between 0.1 and'
            ' 0.5, and 1.6 times too large at 1',
            LevisimWarning, stacklevel=user_stacklevel(),
        )
    if left_out:
        warnings.warn(
            f'decoherence_budget leaves out: {"; ".join(left_out)}. Give the TabulatedParticle its volume and gas tables',
            LevisimWarning, stacklevel=user_stacklevel(),
        )
    return budget
