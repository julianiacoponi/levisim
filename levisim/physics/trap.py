"""
Combined physics of a levitated particle held by a list of force elements (Trap)

References:

- J. Millen, T. S. Monteiro, R. Pettit & A. N. Vamivakas, *Rep. Prog. Phys.* **83**, 026401 (2020);
  C. Gonzalez-Ballestero, M. Aspelmeyer, L. Novotny, R. Quidant & O. Romero-Isart, *Science* **374**,
  eabg3027 (2021) (levitated optomechanics reviews).
- L. Novotny & B. Hecht, *Principles of Nano-Optics*, 2nd ed. (2012), Ch. 14 §14.4 (dipole approximation),
  §14.5 (optical tweezers) & §14.6 (optical torques).
- H. Risken, *The Fokker-Planck Equation*, 2nd ed. (Springer, 1989), Ch. 3 & Ch. 4–5 §5.3 (Langevin & FDT).
- V. Jain et al., *Phys. Rev. Lett.* **116**, 243601 (2016); M. Toroš, U. Delić, F. Hales &
  T. S. Monteiro, *Phys. Rev. Research* **3**, 023071 (2021); J. Piotrowski et al., *Nat. Phys.*
  **19**, 1009–1013 (2023) (photon recoil & radiation-pressure equilibrium).
"""

import math
import warnings
from collections.abc import Mapping

import numpy as np

from levisim.core.constants import kB, ħ, ε0, π
from levisim.core.warnings import LevisimWarning, user_stacklevel
from levisim.core.units import (
    Hz,
    degrees,
    eV,
    kHz,
    mbar,
    ms,
    nm,
    zN,
    μm,
)
from levisim.core.utils import replaced, state_token
from levisim.physics.bead import Bead
from levisim.physics.fields.base import SIMULATION_GROUPS, ForceElement, as_position
from levisim.physics.fields.elements import Feedback, Gravity, PhotonRecoil
from levisim.physics.fields.magnetic import EddyCurrentDamping, MagneticTrap, find_static_equilibrium
from levisim.physics.gas import Gas, _equivalent_radius
from levisim.physics.gas_damping import gas_prefactor
from levisim.physics.kick import Kick
from levisim.physics.particle import Particle, Sphere
from levisim.physics.tweezer import Tweezer


class MissingOpticalFieldError(ValueError):
    """Raised when an optical-only quantity is asked of a Trap whose fields hold no optical element"""


_PER_AXIS_THEORY_CLS = None


def warn_of_missing_recoil(owner, recoil, included, motions, remedy):
    """
    LevisimWarning if the photon recoil, which `owner` leaves out, would add more than 10 % to the energy of one of the `motions`,
    from the spectral densities of its noise and of the noise that is `included`, one per motion in a common unit. Returns
    True if it warned
    """
    with np.errstate(divide='ignore', invalid='ignore'):
        added = np.where(np.asarray(recoil) > 0, np.divide(recoil, included), 0.0)
    worst = int(np.argmax(added))
    if added[worst] <= 0.1:
        return False
    effect = (f'with it, the motion {motions[worst]} would have {1 + added[worst]:.3g} times the energy'
              if np.isfinite(added[worst]) else f'it is the only noise of the motion {motions[worst]}')
    warnings.warn(
        f'{owner} leaves out the recoil of the photons that the particle scatters: {effect}; {remedy}',
        LevisimWarning, stacklevel=user_stacklevel(),
    )
    return True


def noise_of_initial_energy(energy, m, Γ, duration):
    """
    The white noise 2m·E·Γ/(exp(Γt) - 1) that gives a motion of mass (or moment of inertia) m and damping Γ, from rest and
    within the time t = `duration`, the energy that is left then of the `energy` E it starts with
    [N²/Hz]
    """
    decay = np.minimum(np.asarray(Γ, dtype=float) * duration, 700.0)
    return 2 * m * energy / duration * np.divide(decay, np.expm1(decay), out=np.ones_like(decay), where=decay > 0)


def _get_per_axis_theory_cls():
    """Lazily construct the per-axis SpectralDensityTheory subclass (breaks physics <-> analysis cycle)."""
    global _PER_AXIS_THEORY_CLS
    if _PER_AXIS_THEORY_CLS is None:
        from levisim.analysis.spectral_density_theory import SpectralDensityTheory

        class _PerAxisSpectralDensityTheory(SpectralDensityTheory):
            """SpectralDensityTheory with per-axis two-sided uncorrelated force PSD (Sth_j + field noise)."""

            def __init__(self, m, Ωx, Ωy, Ωz, Γx, Γy, Γz, fth, β, ψ, S_uncorr, **kwargs):
                super().__init__(m, Ωx, Ωy, Ωz, Γx, Γy, Γz, fth, β, ψ, **kwargs)
                self._S_uncorr = tuple(float(s) for s in S_uncorr)

            @property
            def Sffx(self):
                return (2 if self.one_sided else 1) * self._S_uncorr[0] + self.Sdirx

            @property
            def Sffy(self):
                return (2 if self.one_sided else 1) * self._S_uncorr[1] + self.Sdiry

            @property
            def Sffz(self):
                return (2 if self.one_sided else 1) * self._S_uncorr[2] + self.Sdirz

        _PER_AXIS_THEORY_CLS = _PerAxisSpectralDensityTheory
    return _PER_AXIS_THEORY_CLS


class FieldList(list):
    """
    The list of a Trap's force elements: a plain list that counts its modifications (`version`), so
    that the Trap can cache how its elements are grouped and rebuild that only after a change
    """

    version = 0

    def _modified(self):
        self.version += 1


def _counting(name):
    method = getattr(list, name)

    def wrapper(self, *args, **kwargs):
        result = method(self, *args, **kwargs)
        self._modified()
        return result
    wrapper.__name__ = name
    wrapper.__doc__ = method.__doc__
    return wrapper


for _name in ('append', 'extend', 'insert', 'remove', 'pop', 'clear', 'sort', 'reverse',
              '__setitem__', '__delitem__', '__iadd__', '__imul__'):
    setattr(FieldList, _name, _counting(_name))
del _name


def _is_spherical(particle):
    """
    Whether the particle is a sphere (a `Sphere`/`Bead`, or an `Ellipsoid` with equal semi-axes), for
    the default of `Trap(finite_size_torque=...)`
    [bool]
    """
    if isinstance(particle, Sphere):
        return True
    return bool(getattr(particle, 'is_sphere', False))


def _same_wavelength(a, b):
    """
    Whether two tweezers have the same wavelength, to 1e-9: a beat slower than about 0.3 MHz, which the motion
    of the particle follows
    """
    return math.isclose(a.λ, b.λ, rel_tol=1e-9)


def _has_own_force(tweezer):
    """Whether an optical element has another gradient force than `Tweezer`: a subclass with its own `force` or `potential`"""
    return bool(replaced(tweezer, Tweezer, ('force', 'potential')))


def _over_rate(numerator, rate):
    """numerator / rate, and inf for a rate of zero (no damping, no collisions)"""
    return np.inf if rate == 0 else numerator / rate


def _check_one_magnetic_source(elements):
    """
    Raises ValueError if the magnetic field is split over several elements: the force of a `MagneticTrap`
    and the friction of an `EddyCurrentDamping` are quadratic in the total field, so the sum over two of
    them has no cross terms between their fields
    """
    for element_type in (MagneticTrap, EddyCurrentDamping):
        count = sum(isinstance(element, element_type) for element in elements)
        if count > 1:
            name = element_type.__name__
            raise ValueError(
                f'this Trap holds {count} {name} elements: their effect is quadratic in the total magnetic field, so the'
                f' cross terms of the {count} fields would be missing. Add the sources instead, in one element:'
                f' {name}(source_a + source_b)'
            )


class Trap:
    """
    Combined physics of a levitated particle in a trap made of force elements, i.e. of
    - a particle (a Bead by default), held by
    - a list of force elements (`fields`: a Tweezer by default, plus feedback damping, ...), floating in
    - a Gas instance

    Two ways to build one::

        Trap(tweezer=Tweezer(...), bead=Bead(...), Γ_fbx=..., photon_recoil=..., kicks=[...])
        Trap(fields=[Tweezer(...), HarmonicPotential(...), Feedback(...)], particle=Sphere(...))

    Either form accepts ``extra_fields=[...]``, appended to the elements (e.g. a `PaulTrap` beside
    the shorthand's tweezer, which is how a hybrid Paul-optical trap enters `MultiTrap` through its
    ``trap_kwargs``).

    The first is shorthand for ``fields=[tweezer, Feedback(Γ_fbx, Γ_fby, Γ_fbz)]`` (plus a
    `PhotonRecoil` element if photon_recoil=True and the kicks), with the historical defaults
    Γ_fbx, Γ_fby = 2.1, 2.5 kHz. With ``fields=`` given, the trap holds exactly those elements:
    feedback damping is zero unless a `Feedback` element is among them (or Γ_fbx, ... are given, which
    then add one), and ``tweezer=`` may not be given as well.

    The total stiffness tensor is the sum of the elements' stiffness tensors at the
    `linearisation_point` (the origin, i.e. the tweezer focus, by default; a position, or 'equilibrium'
    for `find_equilibrium` started from ``equilibrium_guess``); its diagonal gives kx, ky,
    kz and the frequencies Ωj = √(kj/m), and its off-diagonal part the `intra_trap_couplings`.
    Optical-only quantities (tweezer, α_eff, U_depth, σ_scattering, z_eq, Utw, Ftw, ...) use the first
    optical element and raise a `MissingOpticalFieldError` (a ValueError) for a trap without one; the
    recoil heating (`photon_recoil_heating_rates`, `field_noise_psd`) is that of all of them. Two tweezers
    of one wavelength would interfere, which is left out with a `LevisimWarning`.
    The force of a magnetic field is quadratic in the total field:
    several magnets or coils go into one `MagneticTrap` (and one `EddyCurrentDamping`) as a sum of
    sources, and a second such element raises a ValueError.

    `position` [m] places the trap (its origin, the tweezer focus) in the laboratory frame, default
    (0, 0, 0); only interactions between particles (`levisim.physics.interactions`) use it.

    A tweezer's light acts on the particle as on a point dipole; a `LevisimWarning` is given when that
    no longer holds, k·r > 1 with r the radius of the sphere of the particle's volume.

    This class also allows for:
    - Arbitrary values of feedback damping in x, y, z
    - Stochastic, directed force noise in the x-y plane, fdir = β·fth at angle ψ (default β = √2 for the
    tweezer shorthand, the historical value; β = 0 for a trap built with fields=[...])
    - The finite-size alignment torque of an extended particle (`finite_size_torque`, default on for
    a non-spherical particle in an optical gradient trap or a magnetic one (isotropic susceptibility),
    off for a sphere and in other traps)
    - Kicks at specified times (step-like impulses) in the x-y plane (to be used in Simulation, or deduced from Experiment)
    - Photon recoil (turned on or off)
    - Measured frequencies in place of the calculated ones, for all or some of the axes:
    ``override_Ω_dict={'x': 150*kHz, 'z': 40*kHz}`` with the axes 'x', 'y', 'z' and the rotations 'α', 'β', 'γ' about them
    as keys (not the labels 'x1', ... of a `MultiTrap`); an axis that is not named keeps its calculated frequency
    """
    _ALLOWED_KWARGS = frozenset({
        'bead', 'particle', 'gas', 'fields', 'tweezer',
        'Γ_fbx', 'Γ_fby', 'Γ_fbz', 'photon_recoil', 'kicks', 'extra_fields',
        'linearisation_point', 'equilibrium_guess', 'position',
        'β', 'ψ', 'override_Ω_dict', 'finite_size_torque',
        'cavity_drive_tweezer', 'cavity_drive_field_ratio', 'trap_index',
    })

    def __init__(
        self,
        **kwargs,
    ) -> None:
        """
        Initialises a Trap instance
        """
        unknown = set(kwargs) - self._ALLOWED_KWARGS
        if unknown:
            raise TypeError(f'Trap() got unexpected keyword argument(s): {sorted(unknown)}')
        ############################################################################################
        # DEFINING INSTANCES
        # ------------------------------------------------------------------------------------------
        # the levitated particle; `particle=` is accepted as an alias of `bead=`
        if 'bead' in kwargs and 'particle' in kwargs:
            raise ValueError('Pass either bead or particle, not both')
        self.bead = kwargs['bead'] if 'bead' in kwargs else kwargs.get('particle', Bead())
        self.gas = kwargs.get('gas', Gas())

        # ------------------------------------------------------------------------------------------
        # The force elements acting on the particle (see levisim.physics.fields)
        feedback_keys = [key for key in ('Γ_fbx', 'Γ_fby', 'Γ_fbz') if key in kwargs]
        if 'fields' in kwargs:
            if 'tweezer' in kwargs:
                raise ValueError('Pass the tweezer inside fields=[...], not as tweezer= as well')
            self.fields = list(kwargs['fields'])
            for element in self.fields:
                if not isinstance(element, ForceElement):
                    raise TypeError(f'Trap fields must be ForceElement instances, not {type(element).__name__}')
            if feedback_keys:
                if any(isinstance(element, Feedback) for element in self.fields):
                    raise ValueError(f'{", ".join(feedback_keys)} given as well as a Feedback element in fields')
                # Feedback mechanical damping rates of (x, y, z)-motion oscillations [2π·Hz]
                self.fields.append(Feedback(*(kwargs.get(key, 0.0) for key in ('Γ_fbx', 'Γ_fby', 'Γ_fbz'))))
        else:
            # shorthand: one tweezer plus feedback cold damping with the historical defaults
            # Feedback mechanical damping rates of (x, y, z)-motion oscillations [2π·Hz]
            self.fields = [
                kwargs.get('tweezer', Tweezer()),
                Feedback(
                    Γ_fbx=kwargs.get('Γ_fbx', 2.1*kHz),
                    Γ_fby=kwargs.get('Γ_fby', 2.5*kHz),
                    Γ_fbz=kwargs.get('Γ_fbz', 0.0*kHz),
                ),
            ]
        # Whether or not to include the photon recoil (scattering) force along the beam axis in
        # Simulation, see F_scattering (Tania doesn't use it) [bool]: adds a PhotonRecoil element
        if bool(kwargs.get('photon_recoil', False)):
            self.photon_recoil = True
        # Kick() instances for simulating discrete impacts
        # generate this with kicks.generate_kick_list()
        self.fields.extend(kwargs.get('kicks', []))
        # further force elements appended to either form, e.g. a PaulTrap next to the shorthand's
        # tweezer (Trap(tweezer=..., extra_fields=[PaulTrap(...)]), as MultiTrap's trap_kwargs can pass)
        extra_fields = list(kwargs.get('extra_fields', []))
        for element in extra_fields:
            if not isinstance(element, ForceElement):
                raise TypeError(f'Trap extra_fields must be ForceElement instances, not {type(element).__name__}')
        self.fields.extend(extra_fields)

        # ------------------------------------------------------------------------------------------
        # Point about which the stiffness tensor (and so kj, Ωj) is evaluated: the origin (the
        # tweezer focus) by default, as levisim always has; give a position, or 'equilibrium' for
        # the root of the static force (find_equilibrium, started from equilibrium_guess if given)
        # [m]
        linearisation_point = kwargs.get('linearisation_point', None)
        if isinstance(linearisation_point, str):
            if linearisation_point != 'equilibrium':
                raise ValueError(f"linearisation_point must be a position or 'equilibrium', not {linearisation_point!r}")
            # equilibrium_guess: where find_equilibrium starts (default the origin)
            linearisation_point = self._equilibrium(kwargs.get('equilibrium_guess'))
        self.linearisation_point = (
            np.zeros(3) if linearisation_point is None else as_position(linearisation_point)
        )

        # ------------------------------------------------------------------------------------------
        # Position of the trap (the origin of its coordinates x, y, z, i.e. the tweezer focus) in the
        # laboratory frame, whose axes are parallel to the trap's. Only interactions between
        # particles use it (levisim.physics.interactions): a particle at displacement r in this trap
        # is at position + r in the laboratory. The phase Φ of the bead in a cavity standing wave
        # stays `bead.Φ` (MultiTrap checks the two agree)
        # [m]
        self.position = as_position(kwargs.get('position', (0.0, 0.0, 0.0)))

        ############################################################################################
        # DEFINED PROPERTIES

        # ------------------------------------------------------------------------------------------
        # Scale factor for directed force noise compared to the thermal force noise, fdir = β·fth
        # [·]
        # The tweezer shorthand keeps the historical, experiment-specific β = √2 (which doubles the
        # x-y force noise); a trap built with fields=[...] (a Paul, magnetic or any other trap) has no
        # directed noise unless β is given
        self.β = float(kwargs.get('β', 0.0 if 'fields' in kwargs else np.sqrt(2)))

        # ------------------------------------------------------------------------------------------
        # Angle of the directed force noise in the x-y plane
        # [rad]
        self.ψ = float(kwargs.get('ψ', 45*degrees))

        # ------------------------------------------------------------------------------------------
        # Measured frequencies {axis: Ω} in place of those calculated from the elements (None: no axis)
        # useful to get SpectralDensityTheory curves to match Experiment or Simulation data
        # [2π·Hz]
        self.override_Ω_dict = kwargs.get('override_Ω_dict')
        # Finite-size alignment torque of an extended particle in an intensity or B² gradient
        # (levisim.physics.rotation.finite_size_potential): on by default for a non-spherical
        # particle when optical gradient elements (Tweezer, DarkFocusTweezer) or a MagneticTrap are
        # present, off for spheres and other traps (PaulTrap, ...); finite_size_torque=False
        # keeps the point-dipole torques alone
        gradient_elements = self._optical_gradient_elements + self._magnetic_gradient_elements
        finite_size_default = (not _is_spherical(self.bead)) and bool(gradient_elements)
        self.finite_size_torque = bool(kwargs.get('finite_size_torque', finite_size_default))
        if self.finite_size_torque and not gradient_elements:
            warnings.warn(
                'Trap(finite_size_torque=True) has no effect: only tweezers, and magnetic traps of a particle with an'
                ' isotropic susceptibility, have a finite-size torque in levisim, and this trap holds'
                f' {", ".join(element.label for element in self.fields) or "no element"}',
                LevisimWarning, stacklevel=user_stacklevel(),
            )

        # ------------------------------------------------------------------------------------------
        # Cavity drive: the light this bead coherently scatters into a cavity (used by MultiTrap)
        # By default it is the trapping tweezer's own light at its focus. A bead can instead be
        # trapped by one beam and scatter another into the cavity, e.g. a bead held by a 976 nm
        # tweezer that the cavity does not resonate with, while it scatters the out-of-focus field
        # of a 1064 nm tweezer that the cavity does (Pontin et al., PRL 135, 073602 (2025)):
        #   - cavity_drive_tweezer: the `Tweezer` whose light the bead scatters into the cavity; its
        #     wavelength, polarisation angle θ and focal field E0 enter the coherent-scattering
        #     couplings in place of the trapping tweezer's (default: the trapping tweezer)
        #   - cavity_drive_field_ratio: amplitude of that light at the bead relative to its focal
        #     field E0, e.g. ζ < 1 for a bead away from the focus (default 1)
        # Light of another wavelength than the trap's tweezers also adds its recoil heating.
        # The phase of the scattered light stays the trapping tweezer's φ (MultiTrap's φn_dict): see
        # `_drive_phase`
        self.cavity_drive_tweezer = kwargs.get('cavity_drive_tweezer', None)
        self.cavity_drive_field_ratio = float(kwargs.get('cavity_drive_field_ratio', 1.0))
        if not np.isfinite(self.cavity_drive_field_ratio) or self.cavity_drive_field_ratio < 0:
            raise ValueError(
                f'cavity_drive_field_ratio must be a finite, non-negative amplitude ratio, not {self.cavity_drive_field_ratio}'
                ' (put a phase into the φ of the trapping tweezer instead)'
            )
        if self.cavity_drive_tweezer is not None and self.cavity_drive_tweezer.φ and self.has_optical_field:
            phases = self.cavity_drive_tweezer.φ, self.tweezer.φ
            if abs(np.exp(1j * phases[0]) - np.exp(1j * phases[1])) > 1e-9:
                warnings.warn(
                    f'Trap: the phase φ = {phases[0]:.4g} rad of the cavity_drive_tweezer is not used. The light that the bead'
                    f' scatters into the cavity has the phase of the trapping tweezer, {phases[1]:.4g} rad: give the phase to'
                    " that tweezer (or to MultiTrap's φn_dict)",
                    LevisimWarning, stacklevel=user_stacklevel(),
                )

        ############################################################################################
        # MULTI-TRAP PROPERTIES
        # ------------------------------------------------------------------------------------------
        self.trap_index = kwargs.get('trap_index')

        # Validate that trap parameters and field elements are consistent with the particle
        # (without eagerly importing levisim.analysis)
        _ = (self.Ωx, self.Ωy, self.Ωz, self.Γx, self.Γy, self.Γz)
        # what the elements cannot do for this particle
        for message in (*(element.missing_physics(self.bead) for element in self.fields), self._rf_instability(),
                        self._interfering_tweezers()):
            if message:
                warnings.warn(f'Trap: {message}', LevisimWarning, stacklevel=user_stacklevel())
        self._warn_beyond_point_dipole()

    def _interfering_tweezers(self):
        """A message if two tweezers of the trap have one wavelength and polarisations that interfere, else ''"""
        tweezers = [element for element in self.fields if element.is_optical]
        for i, a in enumerate(tweezers):
            for b in tweezers[i + 1:]:
                if _same_wavelength(a, b) and abs(np.vdot(a.polarisation, b.polarisation)) > 1e-9:
                    return (
                        f'the trap holds two tweezers of the same wavelength, {a.λ / nm:.6g} nm, whose light interferes at the'
                        ' particle. The interference is left out: the forces, the stiffness and the recoil heating of the two'
                        ' are added, as they are for beams whose frequencies differ by much more than the trap frequencies'
                        ' (give such beams their different λ)'
                    )
        return ''

    def _warn_beyond_point_dipole(self):
        """Warns if the particle is too large for the point-dipole model of the tweezer's forces, k·r > 1"""
        if not self.has_optical_field or self.tweezer.Power == 0:
            return
        try:
            r = (3 * self.bead.V / (4*π))**(1/3)
        except ValueError:  # a TabulatedParticle without a volume
            return
        kr = self.tweezer.k * r
        if kr > 1:
            warnings.warn(
                f'{type(self).__name__}: the particle has k·r = {kr:.3g} > 1 in the tweezer light (r = {r / μm:.3g} μm, the '
                'radius of the sphere of its volume), but its optical forces, scattering and recoil are those of a '
                'point dipole, valid for k·r ≪ 1: the scattering cross section of a silica sphere is 10 % too large '
                'at k·r = 1.8 and 4 times too small at 3. Compare with levisim.physics.mie.compare_with_dipole',
                LevisimWarning, stacklevel=user_stacklevel(),
            )

    @property
    def theory(self):
        """
        Theoretical spectral density curves for the trap's current parameters (including per-axis
        thermal gas noise Sth_j and any field elements with ``noise_in_simulation=True`` such as
        ``EddyCurrentDamping`` or ``PaulTrap`` electrode noise). The heating by photon recoil is part of them if
        ``trap.tweezer.noise_in_simulation`` is set to True; otherwise a LevisimWarning says when it matters
        """
        from levisim.analysis.spectral_density_theory import SpectralDensityTheory

        self._warn_of_missing_recoil('Trap.theory')
        extra_noise = self._simulation_field_noise_diag
        Sth_j = self.Sth_j
        has_extra = extra_noise is not None and bool(np.any(extra_noise > 0.0))
        anisotropic_gas = (Sth_j['x'] != Sth_j['y']) or (Sth_j['x'] != Sth_j['z'])
        if has_extra or anisotropic_gas:
            ex = np.zeros(3) if extra_noise is None else extra_noise
            S_uncorr = (Sth_j['x'] + float(ex[0]), Sth_j['y'] + float(ex[1]), Sth_j['z'] + float(ex[2]))
            return _get_per_axis_theory_cls()(
                self.bead.m,
                self.Ωx, self.Ωy, self.Ωz,
                self.Γx, self.Γy, self.Γz,
                self.fth, self.β, self.ψ,
                S_uncorr=S_uncorr,
            )
        return SpectralDensityTheory(
            self.bead.m,
            self.Ωx, self.Ωy, self.Ωz,
            # NOTE: the theory spectra need the *total* damping Γj = Γth + Γfb,j (earlier versions
            # passed Γfb,j alone, which left Szz undamped for the default Γfb,z = 0)
            self.Γx, self.Γy, self.Γz,
            self.fth, self.β, self.ψ,
        )

    @property
    def particle(self):
        """
        The levitated particle (the same object as `bead`)
        """
        return self.bead

    @particle.setter
    def particle(self, value):
        self.bead = value

    ################################################################################################
    # FORCE ELEMENTS
    # ----------------------------------------------------------------------------------------------
    @property
    def fields(self):
        """
        The force elements acting on the particle, in order (a list; see levisim.physics.fields)
        """
        return self._fields

    @fields.setter
    def fields(self, value):
        self._fields = FieldList(value)

    # the methods that give the forces of the whole trap: a subclass that replaces one has a force that is not the sum of the
    # `force` of its elements
    _FORCE_METHODS = ('Ftw', 'Utw', 'F_scattering', 'F_photon_recoil', 'field_force', 'element_force', 'kick_force', 'kick_impulse')

    # the elements outside the 'field' group whose forces the simulations take in a special way (the impulse of a kick, the
    # scattering force of the trap's tweezer, a constant weight, no force at all but a damping rate), with the methods that
    # a subclass must not replace for that
    _KNOWN_FORCES = {
        'kick': {Kick: ('force', 'is_active')},
        'recoil': {PhotonRecoil: ('force',)},
        'gravity': {Gravity: ('force',)},
        'damping': {Feedback: ('force',), EddyCurrentDamping: ('force',)},
    }

    @property
    def _element_plan(self):
        """
        The elements of `fields` sorted by role (optical element, simulation groups, kicks, recoil),
        recomputed only when the list of elements changes, so the simulation loop does not rescan it.
        'own_force' lists the elements outside the 'field' group whose `force` is not one of `_KNOWN_FORCES`
        """
        fields = self._fields
        cached = self.__dict__.get('_element_plan_cache')
        if cached is not None and cached[0] is fields and cached[1] == fields.version:
            return cached[2]
        _check_one_magnetic_source(fields)
        groups, known, own_force = {}, {group: [] for group in self._KNOWN_FORCES}, []
        for element in self.fields:
            group = element.simulation_group
            if group not in SIMULATION_GROUPS:
                raise ValueError(f'{element.label} has the simulation_group {group!r}; it must be one of {SIMULATION_GROUPS}')
            groups.setdefault(group, []).append(element)
            if group in known:
                as_known = any(isinstance(element, cls) and not replaced(element, cls, methods)
                               for cls, methods in self._KNOWN_FORCES[group].items())
                (known[group] if as_known else own_force).append(element)
        optical = [element for element in self.fields if element.is_optical]
        field_group = groups.get('field', [])
        # the trap's tweezer pushes with Trap.Ftw, unless its class has another force and the trap's class keeps Ftw
        Ftw = bool(optical) and (not _has_own_force(optical[0]) or bool(replaced(self, Trap, ('Ftw', 'Utw'))))
        plan = {
            # the cache holds the elements themselves, so their ids cannot be reused while cached
            'elements': tuple(self.fields),
            'groups': groups,
            'tweezer': optical[0] if optical else None,
            'Ftw': Ftw,
            'single_tweezer': len(field_group) == 1 and Ftw and field_group[0] is optical[0],
            'kicks': known['kick'],
            'recoils': known['recoil'],
            'gravity': known['gravity'],
            'own_force': own_force,
        }
        self.__dict__['_element_plan_cache'] = (fields, fields.version, plan)
        return plan

    def fields_of_type(self, element_type):
        """The elements of `fields` that are instances of element_type, in order"""
        return [element for element in self.fields if isinstance(element, element_type)]

    def fields_in_group(self, group):
        """The elements of `fields` whose simulation_group is group, in order"""
        return list(self._element_plan['groups'].get(group, ()))

    @property
    def has_optical_field(self):
        """Whether any element of `fields` is optical (is_optical)"""
        return self._element_plan['tweezer'] is not None

    @property
    def tweezer(self):
        """
        The trap's optical element: the first element of `fields` with is_optical (the Tweezer)

        Raises MissingOpticalFieldError (a ValueError) if the trap has no optical element.
        """
        tweezer = self._element_plan['tweezer']
        if tweezer is not None:
            return tweezer
        names = ', '.join(element.label for element in self.fields) or 'none'
        raise MissingOpticalFieldError(
            f'This Trap has no optical field (its fields: {names}). Optical-only quantities (tweezer, '
            'α_eff, U_depth, photon_recoil_heating_rates, σ_scattering, z_eq, Utw, Ftw, F_scattering, '
            'and the cavity drive unless cavity_drive_tweezer is given) need a Tweezer in fields.'
        )

    @tweezer.setter
    def tweezer(self, value):
        # replace the optical element in place (or put one first if there is none)
        for index, element in enumerate(self.fields):
            if element.is_optical:
                for recoil in self.fields_of_type(PhotonRecoil):
                    if recoil.tweezer is element:
                        recoil.tweezer = value
                self.fields[index] = value
                return
        self.fields.insert(0, value)

    def _feedback_rate(self, attribute):
        rates = [getattr(element, attribute) for element in self.fields_of_type(Feedback)]
        if len(rates) == 1:
            return rates[0]
        return float(sum(rates))

    def _set_feedback_rate(self, attribute, value):
        feedbacks = self.fields_of_type(Feedback)
        if len(feedbacks) > 1:
            raise ValueError(f'This Trap has {len(feedbacks)} Feedback elements: set {attribute} on one of them')
        if not feedbacks:
            feedbacks = [Feedback()]
            self.fields.append(feedbacks[0])
        setattr(feedbacks[0], attribute, float(value))

    @property
    def Γ_fbx(self):
        """
        Feedback mechanical damping rate of x-motion oscillations (sum over the Feedback elements)
        [2π·Hz]
        """
        return self._feedback_rate('Γ_fbx')

    @Γ_fbx.setter
    def Γ_fbx(self, value):
        self._set_feedback_rate('Γ_fbx', value)

    @property
    def Γ_fby(self):
        """
        Feedback mechanical damping rate of y-motion oscillations (sum over the Feedback elements)
        [2π·Hz]
        """
        return self._feedback_rate('Γ_fby')

    @Γ_fby.setter
    def Γ_fby(self, value):
        self._set_feedback_rate('Γ_fby', value)

    @property
    def Γ_fbz(self):
        """
        Feedback mechanical damping rate of z-motion oscillations (sum over the Feedback elements)
        [2π·Hz]
        """
        return self._feedback_rate('Γ_fbz')

    @Γ_fbz.setter
    def Γ_fbz(self, value):
        self._set_feedback_rate('Γ_fbz', value)

    @property
    def kicks(self):
        """The Kick elements of `fields` (step-like impulses), in order"""
        return self.fields_of_type(Kick)

    @kicks.setter
    def kicks(self, value):
        self.fields = [element for element in self.fields if not isinstance(element, Kick)] + list(value)

    @property
    def photon_recoil(self):
        """
        Whether the scattering (photon recoil) force acts in Simulation, i.e. whether `fields` holds
        a PhotonRecoil element; setting it adds one for the trap's tweezer, or removes them
        [bool]
        """
        return bool(self.fields_of_type(PhotonRecoil))

    @photon_recoil.setter
    def photon_recoil(self, value):
        if value and not self.photon_recoil:
            self.fields.append(PhotonRecoil(self.tweezer))
        elif not value:
            self.fields = [element for element in self.fields if not isinstance(element, PhotonRecoil)]

    def __setstate__(self, state):
        """
        Restores a pickled Trap; a Trap pickled before the force elements (with tweezer, Γ_fbx, ...,
        photon_recoil and kicks as attributes) is converted to the equivalent fields
        """
        state = dict(state)
        if 'fields' in state:
            state['_fields'] = state.pop('fields')
        if '_fields' not in state:
            fields = [
                state.pop('tweezer'),
                Feedback(state.pop('Γ_fbx', 0.0), state.pop('Γ_fby', 0.0), state.pop('Γ_fbz', 0.0)),
            ]
            if state.pop('photon_recoil', False):
                fields.append(PhotonRecoil(fields[0]))
            fields.extend(state.pop('kicks', []))
            state['_fields'] = fields
            state.setdefault('linearisation_point', np.zeros(3))
        state['_fields'] = FieldList(state['_fields'])
        # Trap.position (laboratory frame) is newer than some pickles
        state.setdefault('position', np.zeros(3))
        state.pop('_element_plan_cache', None)
        # a plain attribute in older pickles
        measured = state.pop('override_Ω_dict', None)
        self.__dict__.update(state)
        if '_override_Ω_dict' not in state:
            self.override_Ω_dict = measured

    def __getstate__(self):
        """The instance state without the (derived) element-plan cache"""
        return {key: value for key, value in self.__dict__.items() if key != '_element_plan_cache'}

    @property
    def info(self):
        """
        Prints information on Trap instance
        """
        print(self.info_str)

    @property
    def info_str(self):
        """A multi-line summary of the trap's parameters"""
        sphere_damping_lines = ''
        if hasattr(self.bead, 'r'):
            sphere_damping_lines = (
                f'\n    Γth (from m and r) = {self.Γth_2 / Hz:.6e} Hz'
                f'\n    Γth (from ρ and r) = {self.Γth_3 / Hz:.6e} Hz'
            )
        return (
            f'Trap(id={id(self)}'
            f'\n    trap_index={self.trap_index}'
            f'\n'
            f'\n    Γfb,x = {self.Γ_fbx / kHz:.6f} kHz'
            f'\n    Γfb,y = {self.Γ_fby / kHz:.6f} kHz'
            f'\n    Γfb,z = {self.Γ_fbz / kHz:.6f} kHz'
            f'\n    β = {self.β:.5f}'
            f'\n    ψ = {self.ψ / degrees:.5f}°'
            f'\n'
            f'\n    Γth = {self.Γth / Hz:.6e} Hz'
            f'{sphere_damping_lines}'
            f'\n    fth = {self.fth / zN:.5f} zN/√Hz'
            f'\n    Sth = {self.Sth:.5e} N²/Hz'
            f'\n'
            f'\n    τx = {self.τx / ms:.6f} ms'
            f'\n    τy = {self.τy / ms:.6f} ms'
            f'\n    τz = {self.τz / ms:.6f} ms'
            f'\n'
            f'\n    A = 2 kBT / m = {self.A:.5e} m²Hz²'
            f'\n'
            f'\n    fdir = {self.fdir / zN:.5f} zN/√Hz'
            f'\n    fdir,x = {self.fdirx / zN:.5f} zN/√Hz'
            f'\n    fdir,y = {self.fdiry / zN:.5f} zN/√Hz'
            f'\n    fdir,z = {self.fdirz / zN:.5f} zN/√Hz'
            f'\n'
            f'\n    Ωx = {self.Ωx / kHz:.5f} kHz'
            f'\n    Ωy = {self.Ωy / kHz:.5f} kHz'
            f'\n    Ωz = {self.Ωz / kHz:.5f} kHz'
            f'\n'
            f'\n    Qx = {self.Qx:.5e}'
            f'\n    Qy = {self.Qy:.5e}'
            f'\n    Qz = {self.Qz:.5e}'
            f'\n'
            f'\n    kx = {self.kx:.5e} N/m'
            f'\n    ky = {self.ky:.5e} N/m'
            f'\n    kz = {self.kz:.5e} N/m'
            f'\n'
            f'{self._optical_info_str}'
            f'\n    F_gas = {self.F_gas:.5e} N'
            f'\n    mean_free_path = {self.mean_free_path:.5e} m'
            f'\n    collision_rate = {self.collision_rate:.5e} Hz'
            f'\n    collision_time = {self.collision_time:.5e} s'
            f'\n'
            f'\n    x_SQL = {self.x_SQL:.5e} m'
            f'\n    y_SQL = {self.y_SQL:.5e} m'
            f'\n    z_SQL = {self.z_SQL:.5e} m'
            f'\n'
            f'\n    Fx_SQL = {self.Fx_SQL:.5e} N/√Hz'
            f'\n    Fy_SQL = {self.Fy_SQL:.5e} N/√Hz'
            f'\n    Fz_SQL = {self.Fz_SQL:.5e} N/√Hz'
            f'\n'
            f'{self._fields_info_str}'
            f'\n    id(bead) = {id(self.bead)}'
            f'\n    id(gas) = {id(self.gas)}'
            f'\n)'
        )

    @property
    def _optical_info_str(self):
        if not self.has_optical_field:
            return ''
        return (
            f'\n    α_eff = {self.α_eff:.5e} Fm²'
            f'\n    σ_scattering = {self.σ_scattering:.5e} m²'
            f'\n    z_eq = {self.z_eq/ μm:.5f} μm'
            f'\n'
            f'\n    U_depth = {self.U_depth / eV:.5f} eV'
            f'\n    U_depth = {self.U_depth / kB:.5e} K'
            f'\n    v_escape = {self.v_escape:.5f} m/s'
            f'\n    p_escape = {self.p_escape:.5e} kg·m/s'
            f'\n'
        )

    @property
    def _fields_info_str(self):
        # the historical summary of a shorthand trap (tweezer + feedback, recoil, kicks) lists only
        # id(tweezer); any other element is listed by name
        lines = ''
        if self.has_optical_field:
            lines += f'\n    id(tweezer) = {id(self.tweezer)}'
        others = [
            element for element in self.fields
            if not (element.is_optical or isinstance(element, (Feedback, PhotonRecoil, Kick)))
        ]
        if others or not self.has_optical_field:
            lines += f'\n    fields = [{", ".join(element.label for element in self.fields)}]'
        return lines

    ################################################################################################
    # CAVITY DRIVE (coherent scattering, used by MultiTrap)
    # ----------------------------------------------------------------------------------------------
    @property
    def drive_tweezer(self):
        """
        The `Tweezer` whose light the bead coherently scatters into a cavity: `cavity_drive_tweezer`
        if given, otherwise the trapping tweezer
        """
        return self.tweezer if self.cavity_drive_tweezer is None else self.cavity_drive_tweezer

    @property
    def _drive_phase(self):
        """
        Phase φ of the light that the bead scatters into the cavity: that of the trapping tweezer, also when
        the light is a `cavity_drive_tweezer`'s, whose own φ counts only in a trap without a tweezer
        [rad]
        """
        return float((self.tweezer if self.has_optical_field else self.drive_tweezer).φ)

    @property
    def cavity_drive_field(self):
        """
        Amplitude of the light the bead scatters into a cavity, at the bead:
        `cavity_drive_field_ratio` × `drive_tweezer.E0` (the trapping tweezer's E0 by default)
        [V/m]
        """
        return self.cavity_drive_field_ratio * self.drive_tweezer.E0

    ################################################################################################
    # DERIVED PROPERTIES
    # ----------------------------------------------------------------------------------------------
    @property
    def _uses_sphere_gas_damping(self):
        """
        Whether the gas damping is the original scalar formula (a Sphere/Bead, or any particle-like
        object that is not a levisim `Particle`), rather than the particle's damping tensor
        """
        return isinstance(self.bead, Sphere) or not isinstance(self.bead, Particle)

    def _check_gas_is_free_molecular(self):
        """
        LevisimWarning when the gas is too dense for the free-molecular damping (Knudsen number below
        10, `Gas.knudsen_number`), once for each gas density and particle size
        """
        radius = _equivalent_radius(self.bead)
        if radius is None:
            return
        checked = (self.gas.mean_free_path, radius)
        if getattr(self, '_checked_gas_density', None) == checked:
            return
        self._checked_gas_density = checked
        Kn = self.gas.knudsen_number(radius)
        if Kn < 10:
            warnings.warn(
                f'the gas is too dense for levisim\'s free-molecular damping: at P = {self.gas.P / mbar:.3g} mbar the mean'
                f' free path is only Kn = {Kn:.2g} times the radius of the particle ({radius / nm:.4g} nm), and the gas'
                f' damping and gas noise are too large by a factor of up to about 1 + 0.6/Kn = {1 + 0.6/Kn:.3g}. Lower the'
                ' pressure, or use the pressure that gives the damping rate you measured (Gas.from_damping)',
                LevisimWarning, stacklevel=user_stacklevel(),
            )

    @property
    def Γth_tensor(self):
        """
        Thermal gas damping-rate tensor of the centre-of-mass motion in the lab frame, for full
        diffuse accommodation with the surface at the gas temperature (αc = γs = 1, as `Γth`): Γth·𝟙
        for a sphere, R Γ_cm Rᵀ of the particle's current orientation otherwise
        (`Particle.lab_translational_damping_tensor`). Free-molecular regime (see `Γth`)
        [2π·Hz]
        """
        if self.gas.P == 0:
            return np.zeros((3, 3))
        self._check_gas_is_free_molecular()
        if self._uses_sphere_gas_damping:
            return self.Γth * np.eye(3)
        return np.asarray(self.bead.lab_translational_damping_tensor(self.gas), dtype=float)

    @property
    def Γth_j(self):
        """
        Dict of the thermal gas damping rates of the (x, y, z) motion: Γth on every axis for a
        sphere, the diagonal of `Γth_tensor` otherwise. The off-diagonal elements of a tilted
        non-spherical particle's tensor (gas friction coupling the axes) are left out of the per-axis
        damping used by `MultiTrap` and `FreeSpaceSimulation`.
        [2π·Hz]
        """
        if self._uses_sphere_gas_damping:
            return {'x': self.Γth, 'y': self.Γth, 'z': self.Γth}
        diagonal = np.diag(self.Γth_tensor)
        return {axis: float(diagonal[i]) for i, axis in enumerate('xyz')}

    @property
    def fth_j(self):
        """
        Dict of the thermal force noises of the (x, y, z) motion, √(2 m kB T Γth,j) (all equal to
        fth for a sphere)
        [N/√Hz]
        """
        return {axis: np.sqrt(2 * self.bead.m * kB * self.gas.T * Γ) for axis, Γ in self.Γth_j.items()}

    @property
    def Sth_j(self):
        """
        Dict of the thermal force spectral densities of the (x, y, z) motion, fth_j² (all equal to
        Sth for a sphere)
        [N²/Hz]
        """
        return {axis: f**2 for axis, f in self.fth_j.items()}

    @property
    def Γth(self):
        """
        Thermal gas mechanical damping rate (for a non-spherical particle: the mean of the diagonal of
        `Γth_tensor`, i.e. its trace/3; the per-axis rates are `Γth_j`)
        [2π·Hz]

        The free-molecular (Epstein) drag, for a mean free path much longer than the particle; a
        LevisimWarning is issued for a Knudsen number below 10 (`Gas.knudsen_number`), e.g. a sphere
        of radius 1 μm in air above 7 mbar.
        """
        if self.gas.P == 0:
            return 0.0
        if self.gas.T <= 0:
            raise ValueError(f'Gas temperature T must be positive when P > 0, got T = {self.gas.T}')
        self._check_gas_is_free_molecular()
        if not self._uses_sphere_gas_damping:
            tensor = self.Γth_tensor
            if np.all(tensor == tensor[0, 0] * np.eye(3)):
                return float(tensor[0, 0])
            return float(np.trace(tensor) / 3)
        # NOTE: many publications in our field use varying different expressions...
        # my choice is derived from: http://dx.doi.org/10.1016/j.physleta.2010.06.041
        # 2010-06-19 -- Cavalleri et al. -- Gas damping force noise on a macroscopic test body in an infinite gas reservoir
        # simplified / referenced in Pontin 2020 "Ultranarrow-linewidth" paper
        # doi: 10.1103/PhysRevResearch.2.023349
        geometric_factor = (1 + π/8)
        # equivalent to 4πr²/3m, i.e. 1/3 surface area over mass
        bead_factor = 1 / (self.bead.ρ * self.bead.r)
        gas_factor = (self.gas.m * self.gas.vth * self.gas.P) / (kB * self.gas.T)
        return geometric_factor * bead_factor * gas_factor

    @property
    def Γth_2(self):
        """
        `Γth` of a sphere written with its mass, (16π/3)(1 + π/8) (n_g m_g〈v〉/4) r²/m, which is
        (4/3)(8 + π) P r²/(m〈v〉) ≈ 15 P r²/(m〈v〉) for the Maxwell-Boltzmann mean speed
        [2π·Hz]
        """
        return (16*π/3) * (1 + π/8) * gas_prefactor(self.gas) * self.bead.r**2 / self.bead.m

    @property
    def Γth_3(self):
        """
        `Γth` of a sphere written with its density, (4 + π/2) (n_g m_g〈v〉/4)/(ρ r), which is
        (8 + π) P/(π ρ r〈v〉) for the Maxwell-Boltzmann mean speed
        [2π·Hz]
        """
        return (4 + π/2) * gas_prefactor(self.gas) / (self.bead.ρ * self.bead.r)

    @property
    def fth(self):
        """
        Thermal force noise due to gas damping
        [N/√Hz]
        a.k.a. thermal noise floor
        uses bead mass, but gas temperature and damping rate
        NOTE: https://en.wikipedia.org/wiki/Langevin_equation
        """
        # NOTE: one-sided spectra effectively have a force noise √2 larger
        # since the *spectral* floor is doubled
        # so, often written as
        # fth = np.sqrt(4 * m * kB * T * Γ)
        return np.sqrt(2 * self.bead.m * kB * self.gas.T * self.Γth)

    @property
    def Sth(self):
        """
        Thermal force spectral density due to gas damping
        [N²/Hz]
        """
        return self.fth**2

    @property
    def fdir(self):
        """
        Directed force noise
        [N/√Hz]
        """
        return self.β * self.fth

    @property
    def Sdir(self):
        """
        Directed force spectral density
        [N²/Hz]
        """
        return self.fdir**2

    @property
    def fdirx(self):
        """
        Directed force noise in the x-axis
        [N/√Hz]
        """
        return self.fdir * np.cos(self.ψ)

    @property
    def fdiry(self):
        """
        Directed force noise in the y-axis
        [N/√Hz]
        """
        return self.fdir * np.sin(self.ψ)

    @property
    def fdirz(self):
        """
        Directed force noise in the z-axis
        [N/√Hz]
        """
        # not modelling any directed force in z
        return 0

    @property
    def fdirj(self):
        """
        Dict of directed force noises in the (x, y, z)-axes
        [N/√Hz]
        """
        return {
            'x': self.fdirx,
            'y': self.fdiry,
            'z': self.fdirz,
        }

    @property
    def Sdirx(self):
        """
        Directed force spectral density for x-axis motion
        [N²/Hz]
        """
        return self.fdirx**2

    @property
    def Sdiry(self):
        """
        Directed force spectral density for y-axis motion
        [N²/Hz]
        """
        return self.fdiry**2

    @property
    def Sdirz(self):
        """
        Directed force spectral density for z-axis motion
        [N²/Hz]
        """
        return self.fdirz**2

    @property
    def Sdirj(self):
        """
        Dict of directed force spectral density for (x, y, z)-axis motion
        [N²/Hz]
        """
        return {
            'x': self.Sdirx,
            'y': self.Sdiry,
            'z': self.Sdirz,
        }

    # ----------------------------------------------------------------------------------------------
    # OTHER PER AXIS PROPERTIES
    # ----------------------------------------------------------------------------------------------
    @property
    def _other_damping_rates(self):
        """
        Summed damping_rates of the elements other than Feedback that have some (e.g. EddyCurrentDamping),
        or None if there are none (so that the damping of every other trap is computed as before)
        [2π·Hz]
        """
        others = [
            element for element in self.fields
            if not isinstance(element, Feedback) and replaced(element, ForceElement, ('damping_rates',))
        ]
        if not others:
            return None
        return sum(np.asarray(element.damping_rates(self.bead), dtype=float) for element in others)

    @property
    def Γx(self):
        """
        Total mechanical damping rate of x-motion oscillations: gas, feedback and the other elements
        [2π·Hz]
        """
        Γ = self.Γth_j['x'] + self.Γ_fbx
        extra = self._other_damping_rates
        return Γ if extra is None else Γ + extra[0]

    @property
    def Γy(self):
        """
        Total mechanical damping rate of y-motion oscillations
        [2π·Hz]
        """
        Γ = self.Γth_j['y'] + self.Γ_fby
        extra = self._other_damping_rates
        return Γ if extra is None else Γ + extra[1]

    @property
    def Γz(self):
        """
        Total mechanical damping rate of z-motion oscillations
        [2π·Hz]
        """
        Γ = self.Γth_j['z'] + self.Γ_fbz
        extra = self._other_damping_rates
        return Γ if extra is None else Γ + extra[2]

    @property
    def Γj(self):
        """
        Dict of total mechanical damping rates for (x, y, z)-motion oscillations
        [2π·Hz]
        """
        return {
            'x': self.Γx,
            'y': self.Γy,
            'z': self.Γz,
        }

    @property
    def τx(self):
        """
        Autocorrelation / thermalisation time for x-motion oscillations, 1/Γx (inf without damping)
        [s]
        """
        return _over_rate(1, self.Γx)

    @property
    def τy(self):
        """
        Autocorrelation / thermalisation time for y-motion oscillations, 1/Γy (inf without damping)
        [s]
        """
        return _over_rate(1, self.Γy)

    @property
    def τz(self):
        """
        Autocorrelation / thermalisation time for z-motion oscillations, 1/Γz (inf without damping)
        [s]
        """
        return _over_rate(1, self.Γz)

    @property
    def τj(self):
        """
        Dict of Autocorrelation / thermalisation times for (x, y, z)-motion oscillations
        [s]
        """
        return {
            'x': self.τx,
            'y': self.τy,
            'z': self.τz,
        }

    @property
    def stiffness_contributions(self):
        """
        List of (element, stiffness tensor) for every element of `fields`, each tensor
        K_ij = -∂F_i/∂r_j evaluated at the linearisation_point
        [N/m]
        """
        elements = self._element_plan['elements']
        return [(element, element.stiffness(self.linearisation_point, self.bead)) for element in elements]

    def _stiffness_cache_key(self):
        """
        Cache key for `stiffness_tensor`: the fields list's version, the linearisation point, and the
        state tokens (id, state version) of the bead and of every element, which change on any
        attribute assignment (see `StateVersioned`)
        """
        return (
            self._fields.version,
            tuple(np.asarray(self.linearisation_point, dtype=float).tolist()),
            state_token(self.bead),
            tuple(state_token(element) for element in self._fields),
        )

    @property
    def stiffness_tensor(self):
        """
        Total stiffness tensor of the trap at the linearisation_point, the sum of the elements'
        stiffness tensors (in the order of `fields`)
        [N/m]

        Cached on the fields list, `linearisation_point`, and the state versions of the bead and the
        elements (bumped by any attribute assignment), so repeated accesses (e.g. `Ωj`, `info_str`)
        avoid redundant element Hessian evaluations.
        """
        key = self._stiffness_cache_key()
        cached = getattr(self, '_stiffness_tensor_cache', None)
        if cached is not None and cached[0] == key:
            return cached[1].copy()
        total = None
        for _, K in self.stiffness_contributions:
            total = K if total is None else total + K
        result = np.zeros((3, 3)) if total is None else np.array(total, dtype=float)
        self._stiffness_tensor_cache = (key, result)
        return result.copy()

    @property
    def effective_params(self) -> dict:
        """
        Machine-readable snapshot of the reduced harmonic/Langevin parameters of this `Trap`.

        Works for optical tweezers, Paul traps, magnetic traps, and hybrid field combinations.
        Returns a dict with keys ``'m'``, ``'Ω'``, ``'Γ'``, ``'Γ_th'``, ``'Γ_fb'``, ``'S_th'``,
        ``'K'``, ``'g_intra'``, ``'I'``, ``'Ω_θ'``, and ``'Γ_rot'``. ``'Γ_rot'`` is nan for a
        `TabulatedParticle` without a rotational damping tensor.
        """
        try:
            Γ_rot = {ax: float(v) for ax, v in self.Γrot_j.items()}
        except NotImplementedError:
            Γ_rot = {'α': np.nan, 'β': np.nan, 'γ': np.nan}
        return {
            'm': float(self.bead.m),
            'Ω': {ax: float(v) for ax, v in self.Ωj.items()},
            'Γ': {ax: float(v) for ax, v in self.Γj.items()},
            'Γ_th': float(self.Γth),
            'Γ_fb': {'x': float(self.Γ_fbx), 'y': float(self.Γ_fby), 'z': float(self.Γ_fbz)},
            'S_th': {ax: float(v) for ax, v in self.Sth_j.items()},
            'K': self.stiffness_tensor,
            'g_intra': np.array(self.intra_trap_coupling_matrix, dtype=float),
            'I': {ax: float(v) for ax, v in self.Ij.items()},
            'Ω_θ': {ax: float(v) for ax, v in self.Ωθ.items()},
            'Γ_rot': Γ_rot,
        }

    @property
    def intra_trap_coupling_stiffness(self):
        """
        Off-diagonal part of `stiffness_tensor` (zero diagonal), K_jk for j ≠ k
        [N/m]
        """
        K = np.array(self.stiffness_tensor, dtype=float)
        np.fill_diagonal(K, 0.0)
        return K

    @property
    def intra_trap_coupling_matrix(self):
        """
        Direct mechanical couplings between the axes of this trap's particle, in levisim's g
        convention (MultiTrapBase.mechanical_coupling_matrix): entry [j, k] = gjk, the term
        -gjk·qj·qk of H/ħ with qj = bj + bj†, so that dbj/dt ∋ +i·gjk·qk
        [2π·Hz]

        A force F_j = -K_jk x_k with xj = xj_zpf·qj gives ::

            gjk = -K_jk · xj_zpf · xk_zpf / ħ

        with the zero-point fluctuations of the trap frequencies Ωj (`j_zpf`). Axes ordered (x, y, z);
        the diagonal is zero. For a conservative trap the matrix is symmetric.
        """
        zpf = np.array([self.x_zpf, self.y_zpf, self.z_zpf])
        # (0.0 - ... rather than unary minus, so that uncoupled entries are +0.0, not -0.0)
        return 0.0 - self.intra_trap_coupling_stiffness * np.outer(zpf, zpf) / ħ

    @property
    def intra_trap_couplings(self):
        """
        Dict of the intra-trap mechanical couplings {'xy': gxy, 'yx': gyx, 'xz': ..., 'zx': ...,
        'yz': ..., 'zy': ...}, key jk for row j and column k of `intra_trap_coupling_matrix`, i.e. the
        rate at which axis k drives axis j. All zero for the default tweezer trap.
        [2π·Hz]
        """
        g = self.intra_trap_coupling_matrix
        axes = 'xyz'
        return {
            axes[j] + axes[k]: g[j, k]
            for j in range(3) for k in range(3) if j != k
        }

    @property
    def _simulation_field_noise_diag(self):
        """
        Summed diagonal of the two-sided force noise PSD [N²/Hz] of elements with
        ``noise_in_simulation=True`` (e.g. ``EddyCurrentDamping``, ``PaulTrap``), or None if none
        """
        return self._noise_diag([element for element in self.fields if element.noise_in_simulation])

    @property
    def _simulated_force_noise(self):
        """
        Two-sided force noise along x, y, z in `theory`, `T_eff` and the simulations without a cavity: gas, directed noise and
        the elements with noise_in_simulation, shape (3,)
        [N²/Hz]
        """
        Sth_j, Sdirj, elements = self.Sth_j, self.Sdirj, self._simulation_field_noise_diag
        return np.array([
            Sth_j[axis] + Sdirj[axis] + (0.0 if elements is None else float(elements[i])) for i, axis in enumerate('xyz')
        ], dtype=float)

    def _warn_of_missing_recoil(self, owner, duration=np.inf, X0=None, remedy=(
            'set trap.tweezer.noise_in_simulation = True (for every tweezer) to include it in the simulations, Trap.theory and'
            ' Trap.T_eff')):
        """
        Warns, as `owner`, if the photon recoil that it leaves out (of the tweezers without noise_in_simulation) would add more
        than 10 % to the energy of the motion along x, y or z: in the steady state, or at the end of a run of `duration` [s]
        from the state X0 = [x, y, z, px, py, pz]. A run without any noise along an axis is taken to be meant so. Returns
        True if it warned
        """
        recoil = self._noise_diag([e for e in self.fields if e.is_optical and not e.noise_in_simulation])
        if recoil is None or not np.any(recoil):
            return False
        included = self._simulated_force_noise
        if np.isfinite(duration):
            m, x, p = self.bead.m, np.asarray(X0, dtype=float)[:3], np.asarray(X0, dtype=float)[3:]
            Γ, Ω = (np.array([rates[axis] for axis in 'xyz'], dtype=float) for rates in (self.Γj, self.Ωj))
            energy = p**2 / (2*m) + m * np.nan_to_num(Ω)**2 * x**2 / 2
            recoil = np.where(included > 0, recoil, 0.0)
            included = included + noise_of_initial_energy(energy, m, Γ, duration)
        return warn_of_missing_recoil(owner, recoil, included, [f'along {axis}' for axis in 'xyz'], remedy)

    def _noise_diag(self, elements):
        """Summed diagonal of the elements' two-sided force noise PSD [N²/Hz], None without elements"""
        if not elements:
            return None
        return np.sum([np.diag(np.asarray(element.noise(self.bead), dtype=float)) for element in elements], axis=0)

    def _element_bath(self, axis, Ω):
        """
        The bath that the trap's elements other than tweezers and feedback are for the motion along x, y or z at
        the frequency Ω, as (Γ_el, Γ_el·n_el): the friction of an `EddyCurrentDamping`, the electrode noise of
        a `PaulTrap`, the photon recoil of a `VectorialTweezer`
        [(2π·Hz, phonons/s)]

        ::

            Γ_el·n_el = S_jj/(2 m ħ Ω) - Γ_el/2,   not below zero,

        with S_jj the two-sided force noise of the elements that have noise_in_simulation, apart from tweezers,
        whose recoil has its own rate (`photon_recoil_heating_rates`). A bath of damping Γ and occupation n
        takes phonons at the rate Γ(n + 1) and gives them at the rate Γ·n; together they are the force noise
        2mħΩ·Γ(n + 1/2), in which Γ/2 is the vacuum noise that belongs to the damping. The friction of a
        conductor at the temperature T, S = 2kB·T·m·Γ_el, thus has n_el = kB·T/ħΩ - 1/2, the Bose-Einstein
        occupation to within ħΩ/12kB·T. Noise without friction heats at S/(2mħΩ).
        """
        i = 'xyz'.index(axis)
        damping = self._other_damping_rates
        noise = self._noise_diag([e for e in self.fields if e.noise_in_simulation and not e.is_optical])
        Γ = 0.0 if damping is None else float(damping[i])
        S = 0.0 if noise is None else float(noise[i])
        return Γ, max(S / (2 * self.bead.m * ħ * Ω) - Γ / 2, 0.0)

    @property
    def field_noise_psd(self):
        """
        Sum of the force noises the elements add (the photon recoil of their light at the
        linearisation point and of a separate `cavity_drive_tweezer`, the electrode noise of a `PaulTrap`,
        ...), as a two-sided 3×3 spectral density matrix, without the gas (Sth) and the directed noise
        (Sdir). `FreeSpaceSimulation` includes the noise of the elements with noise_in_simulation, which a
        `Tweezer` does not have unless it is set to True
        [N²/Hz]
        """
        total = np.zeros((3, 3))
        for tweezer, intensity in self._recoil_light:
            total = total + intensity * tweezer.noise(self.bead)
        for element in self.fields:
            if not element.is_optical:
                total = total + element.noise(self.bead)
        return total

    @property
    def _separate_drive_light(self):
        """
        The `cavity_drive_tweezer` if its light is not that of an optical element of `fields`, which it is when
        they have the same wavelength (`MultiTrap` copies tweezers, so the objects can differ), else None
        """
        drive = self.cavity_drive_tweezer
        if drive is None or any(_same_wavelength(drive, element) for element in self.fields if element.is_optical):
            return None
        return drive

    @property
    def _recoil_light(self):
        """
        The light whose photons recoil from the particle, as pairs (tweezer, its intensity at the particle in
        units of its focal intensity E0²): each optical element of `fields` at the `linearisation_point`, and a
        separate `cavity_drive_tweezer` at cavity_drive_field_ratio². Light of different wavelengths adds up
        without interference
        [·]
        """
        x, y, z = self.linearisation_point
        light = [
            (element, np.exp(-2 * element.ellipse(x, y, z)) / element.w(z)**2)
            for element in self.fields if element.is_optical
        ]
        if self._separate_drive_light is not None:
            light.append((self._separate_drive_light, self.cavity_drive_field_ratio**2))
        return light

    ################################################################################################
    # ROTATION: librations about the particle's orientation (levisim.physics.rotation)
    # ----------------------------------------------------------------------------------------------
    @property
    def static_torque(self):
        """
        Total torque of the elements on the particle in its current orientation at the
        linearisation point. The librational quantities below linearise about that orientation; a
        torque that is not zero means that it is not an equilibrium (`MultiTrap` warns about it)
        [N·m]
        """
        total = np.zeros(3)
        for element in self._element_plan['elements']:
            total = total + np.asarray(element.torque(self.linearisation_point, 0.0, self.bead), dtype=float)
        if self.finite_size_torque:
            from levisim.physics.rotation import finite_size_torque
            for arguments in self._finite_size_terms:
                total = total + finite_size_torque(*arguments)
        return total

    @property
    def _optical_gradient_elements(self):
        """Optical gradient elements (Tweezer, DarkFocusTweezer) that drive Rayleigh-Gans finite-size torque."""
        from levisim.physics.dark_focus import DarkFocusTweezer
        return [
            element for element in self.fields
            if element.is_optical or isinstance(element, DarkFocusTweezer)
        ]

    @property
    def _magnetic_gradient_elements(self):
        """
        The `MagneticTrap` if the particle's susceptibility χ is isotropic: the energy density
        -(χ/2μ0)·B² of an extended body then follows B² as that in a tweezer follows the intensity. (With an
        anisotropic χ the density also changes as the body turns: only the torque m_B × B at its centre
        is included there.)
        """
        return [] if self.bead.material.is_magnetically_anisotropic else self.fields_of_type(MagneticTrap)

    @property
    def finite_size_tensors(self):
        """
        The pair of tensors that the finite-size torque uses: the summed stiffness of the gradient
        elements at `linearisation_point`, i.e. of `Tweezer`, `DarkFocusTweezer` and, for a particle with an
        isotropic susceptibility χ (to first order in χ), `MagneticTrap` (or m·Ωj² from `override_Ω_dict`
        when it gives x, y and z), and the particle's lab-frame mass-weighted second moment
        ⟨r rᵀ⟩ = S/m (`levisim.physics.rotation.second_moment_tensor`). The stiffness is the one at the
        particle's orientation; `static_torque` and `torque_stiffness_tensor` contain the change of that of a
        `Tweezer` with the orientation, too (`levisim.physics.rotation.finite_size_torque`)
        [N/m], [m²]
        """
        from levisim.physics.rotation import second_moment_tensor
        k = sum((k for _, k in self._finite_size_stiffness), np.zeros((3, 3)))
        S_body = second_moment_tensor(self.bead.inertia_tensor) / self.bead.m
        return k, np.asarray(self.bead.lab_tensor(S_body), dtype=float)

    @property
    def _finite_size_stiffness(self):
        """
        (element, stiffness tensor) of the gradient elements, whose sum is the stiffness of
        `finite_size_tensors`. Of a measured stiffness, a `MagneticTrap` beside optical elements takes its own
        calculated one, and they share the rest in proportion to the traces of their own
        [N/m]
        """
        optical, magnetic = self._optical_gradient_elements, self._magnetic_gradient_elements
        elements = optical + magnetic
        tensors = [np.asarray(element.stiffness(self.linearisation_point, self.bead), dtype=float) for element in elements]
        if elements and self.override_Ω_dict and all(axis in self.override_Ω_dict for axis in 'xyz'):
            measured = self.bead.m * np.diag([self.override_Ω_dict[axis]**2 for axis in 'xyz'])
            n = len(optical) or len(magnetic)
            rest = measured - sum(tensors[n:], np.zeros((3, 3)))
            total = sum(np.trace(k) for k in tensors[:n])
            tensors[:n] = [rest * (np.trace(k) / total if total else 1 / n) for k in tensors[:n]]
        return list(zip(elements, tensors))

    @property
    def _finite_size_terms(self):
        """
        The arguments of `levisim.physics.rotation.finite_size_torque` for each gradient element; the
        stiffness of a dark focus, which takes the particle as a sphere, and that of a magnetic trap, whose
        susceptibility is isotropic here, do not depend on the orientation
        """
        _, S = self.finite_size_tensors
        return [
            (k, S, element.lab_effective_polarisability(self.bead), element.polarisation) if element.is_optical else (k, S)
            for element, k in self._finite_size_stiffness
        ]

    @property
    def torque_stiffness_tensor(self):
        """
        Total torque stiffness K_ij = -∂τ_i/∂θ_j of the elements for small rotations θ = (θα, θβ, θγ)
        about the lab axes x, y, z, at the particle's orientation and the linearisation point
        [N·m/rad]
        """
        total = np.zeros((3, 3))
        for element in self._element_plan['elements']:
            total = total + element.torque_stiffness(self.bead, None, self.linearisation_point)
        if self.finite_size_torque:
            from levisim.physics.rotation import finite_size_torque_stiffness
            for arguments in self._finite_size_terms:
                total = total + finite_size_torque_stiffness(*arguments)
        return total

    @property
    def torque_noise_psd(self):
        """
        Sum of the elements' torque noises (the recoil torque noise of the tweezers) and that of a separate
        `cavity_drive_tweezer`, two-sided, lab frame
        [N²·m²/Hz]
        """
        total = np.zeros((3, 3))
        for element in self.fields:
            total = total + element.torque_noise(self.bead, None, self.linearisation_point)
        if self._separate_drive_light is not None:
            total = total + self.cavity_drive_field_ratio**2 * self._separate_drive_light.torque_noise(self.bead)
        return total

    @property
    def Ij(self):
        """
        Dict of the moments of inertia about the lab axes, {'α': I_xx, 'β': I_yy, 'γ': I_zz} of the
        lab-frame inertia tensor in the particle's orientation
        [kg·m²]
        """
        diagonal = np.diag(np.asarray(self.bead.lab_inertia_tensor, dtype=float))
        return {axis: float(diagonal[i]) for i, axis in enumerate(('α', 'β', 'γ'))}

    @property
    def Ωθ(self):
        """
        Dict of the librational frequencies about the lab axes, {'α': Ωα, 'β': Ωβ, 'γ': Ωγ} with
        Ωj = √(K_jj/I_jj) from `torque_stiffness_tensor` and `Ij` (zero where K_jj ≤ 0, i.e. a free
        or unstable rotation). `override_Ω_dict` entries 'α', 'β', 'γ' replace them.

        These are the frequencies of the particle when its principal axes and the polarisation lie
        along x, y, z, which makes both tensors diagonal. Otherwise the librations about the lab axes are
        coupled and `libration_modes` gives the frequencies; a LevisimWarning says so if they differ
        by more than 0.1 % of the largest one.
        [2π·Hz]
        """
        K = self.torque_stiffness_tensor
        frequencies = {
            axis: (float(np.sqrt(K[i, i] / self.Ij[axis])) if K[i, i] > 0 else 0.0)
            for i, axis in enumerate(('α', 'β', 'γ'))
        }
        measured = {axis: Ω for axis, Ω in (self.override_Ω_dict or {}).items() if axis in frequencies}
        modes, _ = self.libration_modes
        if len(measured) < 3 and np.max(np.abs(np.sort(list(frequencies.values())) - modes)) > 1e-3 * np.max(modes):
            warnings.warn(
                f'{type(self).__name__}: the principal axes of the particle or the polarisation are not along x, y, z, so its'
                ' librations about these axes are coupled: Ωθ, θ_zpf and libration_recoil_heating_rates use the diagonals of the'
                f' torque stiffness and inertia tensors ({", ".join(f"{Ω / kHz:.4g}" for Ω in frequencies.values())} kHz) and are not'
                f' those of the particle ({", ".join(f"{Ω / kHz:.4g}" for Ω in modes)} kHz). Use `Trap.libration_modes`, the'
                ' frequencies and rotation axes of its normal modes', LevisimWarning, stacklevel=user_stacklevel(),
            )
        return {**frequencies, **measured}

    @property
    def libration_modes(self):
        """
        Normal modes of the librations for any orientation of the particle and of the light: their
        frequencies Ω_m in ascending order (0 for a free or unstable rotation) and the lab-frame unit
        vectors n_m about which the particle turns, the columns of a 3×3 array. They solve
        K n = Ω² I n with the symmetric part of `torque_stiffness_tensor` and the lab-frame inertia
        tensor. `override_Ω_dict` is not used.

        With the moment of inertia I_m = n_m·I·n_m, a mode has the zero-point angle √(ħ/(2 I_m Ω_m)) and
        the recoil heating rate n_m·S_τ·n_m/(2 I_m ħ Ω_m), S_τ the `torque_noise_psd`
        [2π·Hz], [·]
        """
        K = self.torque_stiffness_tensor
        # with I = L Lᵀ and u = Lᵀ n it is the ordinary eigenproblem of L⁻¹ K L⁻ᵀ
        L_inverse = np.linalg.inv(np.linalg.cholesky(np.asarray(self.bead.lab_inertia_tensor, dtype=float)))
        Ω_squared, u = np.linalg.eigh(L_inverse @ (0.5 * (K + K.T)) @ L_inverse.T)
        n = L_inverse.T @ u
        # a free rotation has Ω² = 0 up to the round-off of the largest one
        Ω_squared = np.where(Ω_squared > 1e-12 * np.max(np.abs(Ω_squared)), Ω_squared, 0.0)
        return np.sqrt(Ω_squared), n / np.linalg.norm(n, axis=0)

    @property
    def Γrot_tensor(self):
        """
        Rotational gas damping-rate tensor in the lab frame, R Γ_rot Rᵀ (Martinetz et al., Phys. Rev. E
        97, 052112 (2018), αc = γs = 1), so that dJ/dt = -Γ J for the angular momentum J.
        Free-molecular regime (see `Γth`)
        [2π·Hz]
        """
        if self.gas.P == 0:
            return np.zeros((3, 3))
        self._check_gas_is_free_molecular()
        return np.asarray(self.bead.lab_rotational_damping_tensor(self.gas), dtype=float)

    @property
    def Γrot_j(self):
        """
        Dict of the rotational gas damping rates about the lab axes, the diagonal of `Γrot_tensor`
        [2π·Hz]
        """
        diagonal = np.diag(self.Γrot_tensor)
        return {axis: float(diagonal[i]) for i, axis in enumerate(('α', 'β', 'γ'))}

    @property
    def θ_zpf(self):
        """
        Dict of the librational zero-point fluctuations √(ħ/(2 I_j Ωj)) (inf for a free rotation)
        about the lab axes, for a particle and a polarisation along them (see `Ωθ`)
        [rad]
        """
        return {
            axis: (np.sqrt(ħ / (2 * self.Ij[axis] * Ω)) if Ω > 0 else np.inf)
            for axis, Ω in self.Ωθ.items()
        }

    @property
    def libration_recoil_heating_rates(self):
        """
        Recoil heating rates of the librations, {'α': Γ_rec,α, ...} = S_τ,jj/(2 I_j ħ Ωj) from the
        diagonal of `torque_noise_psd` (zero for a free rotation), for a particle and a polarisation
        along the lab axes (see `Ωθ`)
        [2π·Hz, phonons per second]
        """
        S = np.diag(self.torque_noise_psd)
        return {
            axis: (S[i] / (2 * self.Ij[axis] * ħ * Ω) if Ω > 0 else 0.0)
            for i, (axis, Ω) in enumerate(self.Ωθ.items())
        }

    def _recoil_heating_rate(self, axis, Ω):
        """
        Photon-recoil heating rate of the motion along x, y or z, or of the libration α, β or γ, at the
        frequency Ω, which is not the trap's own where a cavity or an interaction shifts it. The rate
        S/(2mħΩ) (2IħΩ for a libration) goes as 1/Ω; 0 for a trap without light
        [phonons/s]
        """
        from levisim.physics.rotation import LIBRATION_AXIS_INDEX
        libration = axis in LIBRATION_AXIS_INDEX
        if not self._recoil_light and not libration:
            return 0.0
        Ω_trap = self.Ωθ[axis] if libration else self.Ωj[axis]
        if Ω_trap > 0:
            rate = (self.libration_recoil_heating_rates if libration else self.photon_recoil_heating_rates)[axis]
            return rate if Ω == Ω_trap else rate * Ω_trap / Ω
        # a direction that the trap alone does not confine
        if libration:
            return self.torque_noise_psd.diagonal()[LIBRATION_AXIS_INDEX[axis]] / (2 * self.Ij[axis] * ħ * Ω)
        S = sum(intensity * tweezer.noise(self.bead) for tweezer, intensity in self._recoil_light)
        return S.diagonal()['xyz'.index(axis)] / (2 * self.bead.m * ħ * Ω)

    @property
    def kx(self):
        """
        Spring constant of the restoring force in the x-axis, the xx element of the total stiffness
        tensor (for a tweezer trap, Re α_eff E0²/wx0²)
        [N/m]
        """
        return self.stiffness_tensor[0, 0]

    @property
    def ky(self):
        """
        Spring constant of the restoring force in the y-axis, the yy element of the total stiffness
        tensor (for a tweezer trap, Re α_eff E0²/wy0²)
        [N/m]
        """
        return self.stiffness_tensor[1, 1]

    @property
    def kz(self):
        """
        Spring constant of the restoring force in the z-axis, the zz element of the total stiffness
        tensor (for a tweezer trap, Re α_eff E0²/wz0²)
        [N/m]
        """
        return self.stiffness_tensor[2, 2]

    @property
    def kj(self):
        """
        Dict of spring constants of the restoring forces in the (x, y, z)-axes (the diagonal of the
        total stiffness tensor)
        [N/m]
        """
        return {
            'x': self.kx,
            'y': self.ky,
            'z': self.kz,
        }

    @property
    def override_Ω_dict(self):
        """
        Measured frequencies {axis: Ω} that replace the calculated ones, or None. The keys are any of the axes 'x',
        'y', 'z' and of the rotations 'α', 'β', 'γ' about them; an axis that is not named keeps its calculated
        frequency, and Ω = 0 is a free motion
        [2π·Hz]
        """
        return self._override_Ω_dict

    @override_Ω_dict.setter
    def override_Ω_dict(self, value):
        if value is not None and not isinstance(value, Mapping):
            raise TypeError(
                "override_Ω_dict must be a dict {axis: Ω} of frequencies in rad/s, e.g. {'x': 150*kHz}, not"
                f' {type(value).__name__}'
            )
        axes = ('x', 'y', 'z', 'α', 'β', 'γ')
        unknown = [axis for axis in value or {} if axis not in axes]
        if unknown:
            raise ValueError(
                f'override_Ω_dict has unknown axes {unknown}: its keys are the axes {", ".join(map(repr, axes))} of one trap'
                " (MultiTrap takes one such dict per trap, trap_kwargs=[{'override_Ω_dict': {'x': ...}}, ...], not the"
                " labels 'x1', 'x2')"
            )
        measured = {axis: float(Ω) for axis, Ω in (value or {}).items()}
        for axis, Ω in measured.items():
            if not (np.isfinite(Ω) and Ω >= 0):
                raise ValueError(f'override_Ω_dict[{axis!r}] = {Ω:.4g} rad/s: a frequency must be finite and not negative')
        self._override_Ω_dict = measured or None

    @property
    def _harmonic_Ωj(self):
        """
        The frequencies {'x': Ωx, 'y': Ωy, 'z': Ωz} of the harmonic force -m·Ωj²·j that takes the place of the elements'
        forces in the simulations when `override_Ω_dict` names x, y or z (with `Ωj` for those it does not name), or None
        [2π·Hz]
        """
        return self.Ωj if set('xyz') & set(self.override_Ω_dict or {}) else None

    def _harmonic_frequency(self, axis):
        """
        Hooke's-law frequency Ω = √(k/m) along `axis`; nan, with a LevisimWarning, when the stiffness
        k < 0 (the particle is repelled, i.e. untrapped, along that axis)
        [2π·Hz]
        """
        k = self.kj[axis]
        if k < 0:
            warnings.warn(
                f'{type(self).__name__}: the particle is not trapped along {axis} (stiffness k{axis} = {k:.4g} N/m < 0,'
                f' a repulsive force): Ω{axis} is nan', LevisimWarning, stacklevel=user_stacklevel(),
            )
            return np.nan
        return np.sqrt(k / self.bead.m)

    # NOTE: calculated as first order harmonic frequencies from the Tweezer Hamiltonian
    # using classic Hooke's Law result Ω = √(k/m)
    # (ignores photon recoil)
    # allows for manually input frequencies
    @property
    def Ωx(self):
        """
        Resonant frequency of the x-axis oscillation: √(kx/m), or that of `override_Ω_dict`
        [2π·Hz]
        """
        if self.override_Ω_dict and 'x' in self.override_Ω_dict:
            return self.override_Ω_dict['x']
        return self._harmonic_frequency('x')

    @property
    def Ωy(self):
        """
        Resonant frequency of the y-axis oscillation: √(ky/m), or that of `override_Ω_dict`
        [2π·Hz]
        """
        if self.override_Ω_dict and 'y' in self.override_Ω_dict:
            return self.override_Ω_dict['y']
        return self._harmonic_frequency('y')

    @property
    def Ωz(self):
        """
        Resonant frequency of the z-axis oscillation: √(kz/m), or that of `override_Ω_dict`
        [2π·Hz]
        """
        if self.override_Ω_dict and 'z' in self.override_Ω_dict:
            return self.override_Ω_dict['z']
        return self._harmonic_frequency('z')

    @property
    def Ωj(self):
        """
        Dict of the resonant frequencies {'x': Ωx, 'y': Ωy, 'z': Ωz}
        [2π·Hz]
        """
        return {
            'x': self.Ωx,
            'y': self.Ωy,
            'z': self.Ωz,
        }

    @property
    def Qx(self):
        """
        Quality factor of the oscillation in the x-axis (inf without damping)
        [·]
        """
        return _over_rate(self.Ωx, self.Γx)

    @property
    def Qy(self):
        """
        Quality factor of the oscillation in the y-axis (inf without damping)
        [·]
        """
        return _over_rate(self.Ωy, self.Γy)

    @property
    def Qz(self):
        """
        Quality factor of the oscillation in the z-axis (inf without damping)
        [·]
        """
        return _over_rate(self.Ωz, self.Γz)

    @property
    def Q(self):
        """
        Dict of quality factors of the oscillations in (x, y, z)-axes
        [·]
        """
        return {
            'x': self.Qx,
            'y': self.Qy,
            'z': self.Qz,
        }

    # ----------------------------------------------------------------------------------------------
    # STANDARD QUANTUM LIMITS
    # ----------------------------------------------------------------------------------------------
    # NOTE: answer to "find source for this": x_SQL = √(ħ/(mΩ)) = √2 x_zpf, where x_zpf = √(ħ/(2mΩ))
    # is the ground-state (zero-point) rms displacement (see j_zpf). The spectral standard quantum
    # limit of continuous displacement detection is the minimum *added* noise, imprecision plus
    # backaction, S_xx^SQL(ω) = ħ|χ(ω)|, i.e. ħ/(mΓΩ) on resonance (Clerk et al., Rev. Mod. Phys. 82,
    # 1155 (2010); Mason et al., Nat. Phys. 15, 745 (2019), arXiv:1809.10629). It is therefore a PSD,
    # not a displacement; x_SQL² = 2 x_zpf² is the variance of zero-point motion plus an equal amount
    # of added noise, which is the sense in which √(ħ/mΩ) is often quoted. Likewise Fj_SQL² =
    # 2ħmΓΩ = 2ħ/|χ(Ω)| is a one-sided force PSD on resonance, so its units are N/√Hz (not N).
    @property
    def x_zpf(self):
        """
        Zero-point fluctuation (ground-state rms displacement) of the x-motion, √(ħ/(2mΩx))
        [m]
        """
        return np.sqrt(ħ / (2 * self.bead.m * self.Ωx))

    @property
    def y_zpf(self):
        """
        Zero-point fluctuation (ground-state rms displacement) of the y-motion, √(ħ/(2mΩy))
        [m]
        """
        return np.sqrt(ħ / (2 * self.bead.m * self.Ωy))

    @property
    def z_zpf(self):
        """
        Zero-point fluctuation (ground-state rms displacement) of the z-motion, √(ħ/(2mΩz))
        [m]
        """
        return np.sqrt(ħ / (2 * self.bead.m * self.Ωz))

    @property
    def j_zpf(self):
        """
        Dict of zero-point fluctuations of the (x, y, z)-motions
        [m]
        """
        return {'x': self.x_zpf, 'y': self.y_zpf, 'z': self.z_zpf}

    @property
    def x_SQL(self):
        """
        Standard Quantum Limit displacements for x-motions
        [m]
        """
        return np.sqrt(ħ / (self.bead.m * self.Ωx))

    @property
    def y_SQL(self):
        """
        Standard Quantum Limit displacements for y-motions
        [m]
        """
        return np.sqrt(ħ / (self.bead.m * self.Ωy))

    @property
    def z_SQL(self):
        """
        Standard Quantum Limit displacements for z-motions
        [m]
        """
        return np.sqrt(ħ / (self.bead.m * self.Ωz))

    @property
    def j_SQL(self):
        """
        Standard Quantum Limit displacements for (x, y, z)-motions
        [m]
        """
        return {
            'x': self.x_SQL,
            'y': self.y_SQL,
            'z': self.z_SQL,
        }

    @property
    def Fx_SQL(self):
        """
        Standard Quantum Limit forces in x-axis
        (one-sided force noise on resonance, see the NOTE above x_zpf)
        [N/√Hz]
        """
        return np.sqrt(2 * ħ * self.bead.m * self.Γx * self.Ωx)

    @property
    def Fy_SQL(self):
        """
        Standard Quantum Limit forces in y-axis
        (one-sided force noise on resonance, see the NOTE above x_zpf)
        [N/√Hz]
        """
        return np.sqrt(2 * ħ * self.bead.m * self.Γy * self.Ωy)

    @property
    def Fz_SQL(self):
        """
        Standard Quantum Limit forces in z-axis
        (one-sided force noise on resonance, see the NOTE above x_zpf)
        [N/√Hz]
        """
        return np.sqrt(2 * ħ * self.bead.m * self.Γz * self.Ωz)

    @property
    def Fj_SQL(self):
        """
        Standard Quantum Limit forces in (x, y, z)-axes
        (one-sided force noise on resonance, see the NOTE above x_zpf)
        [N/√Hz]
        """
        return {
            'x': self.Fx_SQL,
            'y': self.Fy_SQL,
            'z': self.Fz_SQL,
        }

    # ----------------------------------------------------------------------------------------------
    # PROPERTIES OF INTERACTIONS OF THE BEAD WITH THE THERMAL GAS
    # ----------------------------------------------------------------------------------------------
    @property
    def F_gas(self):
        """
        Gas pressure multiplied by the bead's surface area
        [N]
        """
        return self.gas.P * self.bead.A

    @property
    def mean_free_path(self):
        """
        Mean free path of a gas molecule, kB T / (√2 π d² P)
        [m]
        """
        return self.gas.mean_free_path

    @property
    def collision_rate(self):
        """
        Rate of gas molecules impinging on the particle, (1/4) n 〈v〉 A (= n 〈v〉 π r² for a sphere)
        [Hz]
        """
        return 0.25 * self.gas.number_density * self.gas.vth * self.bead.A

    @property
    def collision_time(self):
        """
        Average time between gas collisions into the bead (inf in vacuum)
        [s]
        """
        return _over_rate(1, self.collision_rate)

    # ----------------------------------------------------------------------------------------------
    # OTHER PROPERTIES OF THE TWEEZER TRAP POTENTIAL
    # ----------------------------------------------------------------------------------------------
    @property
    def U_depth(self):
        """
        Energy depth of the tweezer potential well, ``max(0, -Utw(0, 0, 0))`` (equals
        ``(Re α_eff / 4) E0²`` when attractive, ``0.0`` when repulsive, ``Re α_eff <= 0``), the
        cycle-averaged dipole energy at the focus (half the value of levisim <= 0.1, which used the
        peak energy); `v_escape` and `p_escape` follow from it
        [J]
        """
        # the tweezer potential is negative for an attractive trap and positive for a repulsive one
        return max(0.0, float(-self.Utw(0, 0, 0)))

    @property
    def v_escape(self):
        """
        Velocity the bead needs to escape the potential
        [m/s]
        """
        return np.sqrt(2 * self.U_depth / self.bead.m)

    @property
    def p_escape(self):
        """
        Momentum the bead needs to escape the potential
        [kg·m/s]
        """
        return self.bead.m * self.v_escape

    @property
    def max_Ftwx(self):
        """
        Maximum force due to the tweezer potential (its steepest slope) in the x-axis
        [N]
        """
        zR = self.tweezer.zR
        return float(np.max(self.Ftwx(np.linspace(-zR, zR, 1000), 0.0, 0.0)))

    @property
    def max_Ftwy(self):
        """
        Maximum force due to the tweezer potential (its steepest slope) in the y-axis
        [N]
        """
        zR = self.tweezer.zR
        return float(np.max(self.Ftwy(0.0, np.linspace(-zR, zR, 1000), 0.0)))

    @property
    def max_Ftwz(self):
        """
        Maximum force due to the tweezer potential (its steepest slope) in the z-axis
        [N]
        """
        zR = self.tweezer.zR
        return float(np.max(self.Ftwz(0.0, 0.0, np.linspace(-zR, zR, 1000))))

    @property
    def bead_has_scalar_polarisability(self):
        """
        Whether the particle's polarisability is one scalar (an isotropic sphere); otherwise α_eff
        is the projection on the tweezer polarisation of its lab-frame tensor
        [bool]
        """
        from levisim.physics.tweezer import _has_scalar_polarisability
        return _has_scalar_polarisability(self.bead)

    @property
    def α_eff(self):
        """
        Effective polarisability of the bead that accounts for the radiation reaction force; for a
        non-spherical or birefringent particle, ê·α_eff·ê on the tweezer polarisation ê = ŷ in the
        particle's current orientation (`Tweezer.effective_polarisability`)
        [complex Fm²]
        """
        return self.tweezer.effective_polarisability(self.bead)

    @property
    def photon_recoil_heating_rates(self):
        """
        Photon-recoil heating rates of the bead's centre-of-mass motion, {'x': Γ_rec,x, ...}
        [2π·Hz, phonons per second: d〈n_j〉/dt = Γ_rec,j]

        For one tweezer with the bead at its focus ::

            Γ_rec,j = π/(15ħε0) · (α·E0/2π)² · k⁵ · c_j · x_zpf,j²,   (c_x, c_y, c_z) = (2, 1, 2 + 5A² σ_ext/σ_sca)

        The rates of several tweezers add up, each with E0² replaced by its ``|E|²`` at the `linearisation_point`, and so
        does that of a `cavity_drive_tweezer` of another wavelength, with (ζ·E0)² (ζ = cavity_drive_field_ratio); one
        with the wavelength of an element is taken to be that element's light. Away from the focus the momentum of a
        photon is still taken to be ħkA along z.

        The formula is (c_j/5)·R·k²·x_zpf,j² for a rate R = P_scat/ħω of scattered tweezer photons: c_j = 1
        along the polarisation (levisim's tweezer y axis), 2 perpendicular to it in the focal plane
        (x) and along the beam (z), from the dipole emission pattern, plus 5A² σ_ext/σ_sca along the
        beam from the photons it loses, each with the momentum ħkA of the scattering force
        (A = 1 - 1/(k zR), 0.942 for the default tweezer; σ_ext/σ_sca = 1 without absorption). See
        `Tweezer.recoil_coefficients`, which also covers anisotropic particles and other
        polarisations. The plane-wave limit A = 1 is Eq. (4) of Piotrowski et al., Nat. Phys. 19, 1009
        (2023), whose polarisation is along their x. Jain et al., Phys. Rev. Lett. 116, 243601 (2016) give
        the same rates across the beam, but along it the emission pattern alone (c_z = 2, without the 5
        of the photons taken from the beam). Eq. (B33) of Gonzalez-Ballestero et al.,
        Phys. Rev. A 100, 013805 (2019) has π/30 because its Γ(r) is the rate of the dissipator
        -Γ(r)·[q, [q, ρ]], which heats at 2Γ(r) phonons per second. α is ``|α_eff|`` (or ``‖α_eff ê‖``
        for an anisotropic particle), and x_zpf uses the trap frequencies Ωj (override_Ω_dict if given).

        These are used by `MultiTrap(photon_recoil=True)` (the default with physical parameters); the
        `photon_recoil` flag of this class is separate and switches on the recoil force in `Simulation`.
        """
        light = self._recoil_light
        if not light:
            _ = self.tweezer   # raises MissingOpticalFieldError: there is no light to scatter
        Ωj = self.Ωj
        rates = dict.fromkeys('xyz', 0.0)
        for tweezer, intensity in light:
            if tweezer.E0 * intensity == 0:
                continue   # no light, no recoil, also along an axis without a trap frequency
            α, coefficients = tweezer.recoil_coefficients(self.bead)
            prefactor = π / (15 * ħ * ε0) * (α * tweezer.E0 / (2*π))**2 * tweezer.k**5 * intensity
            with np.errstate(divide='ignore'):   # inf along an axis without a trap frequency
                for axis, coefficient in zip('xyz', coefficients):
                    rates[axis] += prefactor * coefficient * ħ / (2 * self.bead.m * Ωj[axis])
        return rates

    @property
    def σ_scattering(self):
        """
        Scattering cross section for tweezer light hitting the bead, ``k⁴ |α_eff|² / (6π ε0²)``
        (equals σ_extinction = k Im(α_eff) / ε0 for a lossless particle by the optical theorem)
        [m²]
        """
        if self.bead_has_scalar_polarisability:
            p_sq = abs(self.α_eff)**2
        else:
            p = self.tweezer.lab_effective_polarisability(self.bead) @ np.asarray(self.tweezer.polarisation, dtype=complex)
            p_sq = float(np.vdot(p, p).real)
        return self.tweezer.k**4 * p_sq / (6 * π * ε0**2)

    @property
    def σ_extinction(self):
        """
        Extinction (scattering + absorption) cross section for tweezer light hitting the bead,
        k Im(α_eff) / ε0
        [m²]
        """
        return self.tweezer.k * np.imag(self.α_eff) / ε0

    @property
    def z_eq(self):
        """
        Equilibrium point between optical gradient and scattering forces, linearised in z/zR
        [m]

        Balancing F_scattering (on axis, ``∝ |E|² (k - 1/zR)`` at z = 0, the 1/zR being the Gouy-phase
        gradient) against the linearised gradient force -(Re α/2) E0² z / zR² gives
        z_eq = (Im α / Re α) k (zR² - zR/k).
        This agrees with Eq. (A4) of Toroš, Delić, Hales & Monteiro,
        Phys. Rev. Research 3, 023071 (2021), z0 = (εr-1)/(εr+2) (2k⁴zR²/3) R³,
        to leading order in the particle size (``Im α ≈ k³|α|²/6πε0``), apart from the factor (1 - 1/(k zR)),
        because Eq. (A2) uses the plane-wave scattering force without the Gouy phase. Since
        z_eq/zR is not tiny for 100 nm-scale beads (≈ 0.12 for the defaults), see z_eq_exact for the
        root of the full on-axis force.
        """
        γ0 = self.tweezer.zR**2 - self.tweezer.zR / self.tweezer.k
        return (np.imag(self.α_eff) / np.real(self.α_eff)) * self.tweezer.k * γ0

    # ----------------------------------------------------------------------------------------------
    # SCALE FACTORS FOR FITTING
    # ----------------------------------------------------------------------------------------------
    @property
    def A(self):
        """
        Scaling factor for the theoretical PSD fitting expression, *without* feedback cooling
        [m²(2π·Hz)²] = [m²/s²]

        ::

            S(ω) = A Γ / ((Ω²-ω²)² + Γ²ω²)

        Derived via ::

            Sxx = |χ(ω)|² Sth
            |χ(ω)|² = 1 / (m²((Ω²-ω²)² + Γ²ω²))
            Sth = 2m kBT Γ

        Hence ::

            A = 2 kBT / m

        Conventions: S is the *two-sided* displacement PSD per unit (linear) frequency [m²/Hz],
        written as a function of angular frequencies ω, Ω, Γ [2π·Hz]; Sth = fth² = 2 m kB T Γth is
        the two-sided force PSD, 〈F(t)F(t')〉 = Sth δ(t - t'). Check: ∫ S df over all f
        = A Γ / (2 Γ Ω²) = kB T / (m Ω²), i.e. equipartition.

        - a one-sided PSD G = 2S has amplitude 2A
        - with feedback (Γ = Γth + Γfb) and the directed force, the amplitude is 2 kB T_eff / m,
          with T_eff given by self.T_eff (A itself uses the gas temperature)
        - for a fit done in Hz (f, Ω/2π, Γ/2π), as in SpectralDensityEstimate.fit_PSD, the amplitude
          is A / (2π)³, see A_Hz
        """
        return 2 * kB * self.gas.T / self.bead.m

    @property
    def A_Hz(self):
        """
        PSD fit amplitude A for a fit done in linear-frequency variables (f, Ω/2π, Γ/2π)
        [m²·Hz²]

        ::

            S(f) = A_Hz (Γ/2π) / (((Ω/2π)² - f²)² + (Γ/2π)² f²)

        The Lorentzian Γ/((Ω²-ω²)²+Γ²ω²) has dimensions of time³, so changing every frequency
        from 2π·Hz to Hz scales it by (2π)³ while the PSD value [m²/Hz] itself does not change::

            A_Hz = A / (2π)³ (two-sided; double it for a one-sided PSD)
        """
        return self.A / Hz**3

    @property
    def A_rad(self):
        """
        Scaling factor for the theoretical PSD fitting expression
        [m²(2π·Hz)²]

        ::

            A_rad = A / 2π = kBT / π m
        """
        # NOTE: answer to "why A/2π and not A/(2π)²?": A_rad is the number the old
        # SpectralDensityEstimate.fit_PSD reported, which converted its Hz-fit amplitude with Hz² instead
        # of Hz³ (see A_Hz): A_Hz × (2π)² = A / 2π for a two-sided PSD. The physically meaningful
        # amplitudes are A (angular variables) and A_Hz (linear variables); fit_PSD now reports Afit
        # in the same units and convention as A (×2 if one-sided). Kept for backwards compatibility.
        return kB * self.gas.T / (π * self.bead.m)

    @property
    def T_eff(self):
        """
        Dict of effective (motional) temperatures of the (x, y, z)-motions, from equipartition
        [K]

        The total force PSD on axis j is ``Sth,j + Sdir,j + Sfield,j`` (where ``Sfield,j`` sums
        ``element.noise(bead)[j, j]`` over elements with ``noise_in_simulation=True``, e.g.
        ``EddyCurrentDamping`` Johnson-Nyquist noise or ``PaulTrap`` electrode noise) and the total
        damping is ``Γj = Γth,j + Γfb,j + Γother,j``, so ::

            T_eff,j = (Sth,j + Sdir,j + Sfield,j) / (2 m kB Γj)

        which satisfies the fluctuation-dissipation theorem (T_eff = T when all dissipative baths
        share temperature T and Γfb = β = 0, and 0 when gas.P == 0, Sfield = 0 and Γfb,j > 0). The photon recoil
        is one of these elements if ``trap.tweezer.noise_in_simulation`` is set to True; otherwise a
        LevisimWarning says when it matters.
        """
        self._warn_of_missing_recoil('Trap.T_eff')
        Γj = self.Γj
        denom_scale = 2 * self.bead.m * kB
        return {
            axis: noise / (denom_scale * Γj[axis]) if Γj[axis] > 0 else np.nan
            for axis, noise in zip('xyz', self._simulated_force_noise)
        }

    @property
    def equipartition_factor(self):
        """
        Conversion factor of position variance into temperature
        [K/m²]

        Equipartition theorem states ::

            kinetic energy from oscillation = thermal energy
            ½mΩ²〈x²〉 = ½kB*T
            Therefore expecting
            T = (mΩ² / kB) * 〈x²〉

        Along an axis with the rf field of a `PaulTrap` the thermal 〈x²〉, averaged over the rf period and
        including the micromotion, is larger than kB*T/(mΩ²). There the factor is T/〈x²〉 of the stationary
        solution of the full rf equation with drag and white noise: 0.94 mΩ²/kB with the lowest-order Ω at
        ``|q|`` = 0.3; nan where the particle is not held.
        """
        factor = {
            axis: self.bead.m * Ωj**2 / kB
            for axis, Ωj in self.Ωj.items()
        }
        factor.update({axis: rf_factor for axis, (rf_factor, _) in self._rf_thermal_motion().items()})
        return factor

    def _rf_thermal_motion(self):
        """
        {axis: (T/〈x²〉, share of 〈x²〉 in the line of the spectrum at the secular frequency)} of the thermal motion
        along the axes with the rf field of a `PaulTrap` (see `equipartition_factor`); nan where the particle is not
        held. Empty without a Paul trap, and for two of them, whose rf fields may differ in frequency.
        """
        from levisim.physics.fields.electric import (
            PaulTrap, _held_against_rf, _mathieu_thermal_variance, _secular_line_share,
        )
        if len(self.fields_of_type(PaulTrap)) != 1:
            return {}
        motion = {}
        for axis, paul, a, q, b in self._rf_axes():
            if _held_against_rf(a, q, b):
                factor = self.bead.m * paul.Ω_rf**2 / (4 * kB * _mathieu_thermal_variance(a, q, b))
                motion[axis] = factor, _secular_line_share(a, q, b)
            else:
                motion[axis] = np.nan, np.nan
        return motion

    ################################################################################################
    # FUNCTIONS OF DYNAMIC VARIABLES
    # ----------------------------------------------------------------------------------------------
    def kinetic_energy(self, px, py, pz):
        """
        Energy associated with the nanoparticle Hamiltonian

        H_np = p² / 2m
        [J]
        """
        return (px**2 + py**2 + pz**2) / (2 * self.bead.m)

    def Utw(self, x, y, z):
        """
        Cycle-averaged energy of the tweezer-bead dipole interaction, the potential whose gradient is
        the tweezer force `Ftw`

        ``Utw = -(Re α_eff / 4) |E|²``
        [J]

        ``|E|`` is the amplitude of the light field, ``E(t) = |E| cos(ωt + ...)``; the dipole energy
        ``-(Re α_eff / 2) E(t)²`` oscillates at 2ω (~10¹⁵ Hz for 1064 nm light), far faster than the
        motion, and its cycle average gives the ¼. Before levisim 1.0 this returned the peak energy
        ``-(Re α_eff / 2) |E|²``, twice the potential of the force.
        """
        return -(np.real(self.α_eff) / 4) * self.tweezer.E_field_amplitude(x, y, z)**2

    def Ftwx(self, x, y, z):
        """
        Gradient force due to the tweezer potential in the x-direction

        Ftw,x = -dUtw/dx = (4x/wx²) Utw
        [N]
        """
        wx = self.tweezer.wx(z)
        return (4 * x / wx**2) * self.Utw(x, y, z)

    def Ftwy(self, x, y, z):
        """
        Gradient force due to the tweezer potential in the y-direction

        Ftw,y = -dUtw/dy = (4y/wy²) Utw
        [N]
        """
        wy = self.tweezer.wy(z)
        return (4 * y / wy**2) * self.Utw(x, y, z)

    def Ftwz(self, x, y, z):
        """
        Gradient force due to the tweezer potential in the z-direction

        Ftw,z = -dUtw/dz (derived manually)
        [N]
        """
        wz = self.tweezer.wz(z)
        ellipse = self.tweezer.ellipse(x, y, z)
        return (4 * z / wz**2) * self.Utw(x, y, z) * (1 - 2 * ellipse)

    def Ftw(self, x, y, z):
        """
        Gradient force due to the tweezer potential, (Ftw,x, Ftw,y, Ftw,z)
        Identical expressions to Ftwx, Ftwy, Ftwz, but evaluating the potential Utw (and the beam
        profiles) only once - used in the Simulation loop, where it is ~3x cheaper than three calls.
        [N]
        """
        # NOTE: these are bit-identical to the levisim <= 0.1 forces 0.5·(4x/wx²)·U with the peak
        # energy U = 2·Utw: halving by a power of two is exact in floating point
        U = self.Utw(x, y, z)
        wx = self.tweezer.wx(z)
        wy = self.tweezer.wy(z)
        wz = self.tweezer.wz(z)
        ellipse = self.tweezer.ellipse(x, y, z)
        return (
            (4 * x / wx**2) * U,
            (4 * y / wy**2) * U,
            (4 * z / wz**2) * U * (1 - 2 * ellipse),
        )

    @property
    def σ_Rayleigh(self):
        """
        Rayleigh scattering cross section of a small dielectric particle (no radiation reaction),
        ``k⁴ ‖α_static ê‖² / (6π ε0²)``; equals ``(8π/3) (π²V²/λ⁴) |χ0|²`` with χ0 = 3(εr - 1)/(εr + 2)
        for an isotropic sphere.
        [m²]
        """
        λ = self.tweezer.λ
        k = self.tweezer.k
        if self.bead_has_scalar_polarisability:
            from levisim.physics.tweezer import _scalar_polarisability
            α = _scalar_polarisability(self.bead, λ)
            p_sq = abs(α)**2
        else:
            eval_λ = (
                self.bead._wavelength_for_k(k)
                if hasattr(self.bead, '_wavelength_for_k')
                else (λ if self.bead.material.is_dispersive else None)
            )
            α_lab = self.bead.lab_polarisability_tensor(eval_λ, radiation_reaction=False)
            p = α_lab @ np.asarray(self.tweezer.polarisation, dtype=complex)
            p_sq = float(np.vdot(p, p).real)
        return k**4 * p_sq / (6 * π * ε0**2)

    def F_scattering(self, x, y, z):
        """
        Scattering (photon recoil, radiation pressure) force along the beam axis

        ::

            F_scat,z = (Im α_eff / 2) |E(r)|² ∂z[kz - arctan(z/zR)]
                     = σ_extinction I(r) / c × (1 - zR/(k(zR² + z²)))

        with ``|E(r)|² = E_field_amplitude(x, y, z)²``, ``I = ε0 c |E|²/2`` the local intensity, and the
        Gouy-phase gradient reducing the effective wavenumber near the focus (σ_extinction is
        σ_scattering for a particle that does not absorb).
        The tweezer light is taken to propagate along +z, so the force pushes the bead towards +z,
        consistent with z_eq > 0.

        This is the dipole force's dissipative part, in the same time-averaged convention as
        Utw/Ftwj (``|E|`` is the complex amplitude, ``F_grad = (Re α/4)∇|E|²``). It equals Marko Toroš's
        ``F = (σR/σL)(2P/c)|u|²`` (σL = πw0², in the commented code it replaces) up to the Gouy factor
        and σR ≈ σ_scattering. Its transverse components (from the wavefront curvature, ∝ x/R(z))
        and the associated recoil heating (momentum diffusion) are NOT included.
        [N]
        """
        zR, k = self.tweezer.zR, self.tweezer.k
        phase_gradient = k - zR / (zR**2 + z**2)
        return 0.5 * np.imag(self.α_eff) * self.tweezer.E_field_amplitude(x, y, z)**2 * phase_gradient

    def F_photon_recoil(self, x, y, z):
        """
        Photon recoil force used by Simulation, along +z: F_scattering if photon_recoil is enabled
        (the sum over the PhotonRecoil elements), else 0
        [N]
        """
        recoils = self._element_plan['recoils']
        if not recoils:
            return 0
        if len(recoils) == 1 and recoils[0].tweezer is self.tweezer:
            return self.F_scattering(x, y, z)
        F = 0
        for recoil in recoils:
            F = F + recoil.force((x, y, z), 0.0, self.bead)[2]
        return F

    ################################################################################################
    # FORCES OF THE ELEMENTS (used by Simulation)
    # ----------------------------------------------------------------------------------------------
    def element_force(self, element, x, y, z, t=0.0):
        """
        Force of one element of `fields` on the particle at (x, y, z) and time t, as a (3,) array; a kick is given the
        trap's gas. The trap's tweezer goes through Ftw, so that a Trap subclass with its own Utw or Ftw is honoured, unless
        the tweezer is of a subclass with its own `force` (or `potential`) in a trap that keeps them
        [N]
        """
        plan = self._element_plan
        if plan['Ftw'] and element is plan['tweezer']:
            return np.array(self.Ftw(x, y, z))
        if isinstance(element, Kick):
            return element.force((x, y, z), t, self.bead, gas=self.gas)
        return element.force((x, y, z), t, self.bead)

    def field_force(self, x, y, z, t=0.0):
        """
        Sum of the forces of the 'field' elements (tweezers, potentials; not feedback, kicks,
        recoil or gravity), as (Fx, Fy, Fz), summed in the order of `fields`

        For a trap whose only field element is its tweezer this is exactly Ftw(x, y, z).
        [N]
        """
        plan = self._element_plan
        if plan['single_tweezer']:
            return self.Ftw(x, y, z)
        elements = plan['groups'].get('field', [])
        if not elements:
            return (0.0, 0.0, 0.0)
        F = self.element_force(elements[0], x, y, z, t)
        for element in elements[1:]:
            F = F + self.element_force(element, x, y, z, t)
        return F[0], F[1], F[2]

    def kick_force(self, t):
        """
        The force (F_kick,x, F_kick,y) of the kicks that are active at time t, summed; their p, F0,
        Fx and Fy attributes are set
        [N]
        """
        F_kick_x, F_kick_y = 0, 0
        for kick in self._element_plan['kicks']:
            if kick.is_active(t):
                self._set_kick_strength(kick)
                F_kick_x += kick.Fx
                F_kick_y += kick.Fy
        return F_kick_x, F_kick_y

    @property
    def _static_elements(self):
        """The elements of `fields` whose forces add up to `static_force`: all but the 'kick' group, Feedback and eddy currents"""
        plan = self._element_plan
        own_force = {id(element) for element in plan['own_force']}
        return [
            element for element in plan['elements'] if element.simulation_group in ('field', 'recoil', 'gravity')
            or element.simulation_group == 'damping' and id(element) in own_force
        ]

    def _static_forces(self, r, t=0.0):
        """
        List of the forces of the `_static_elements` at r and time t; an rf element (a `PaulTrap`) enters
        through its time-averaged force, which depends on the stiffness of the elements beside it
        [N]
        """
        x, y, z = as_position(r)
        return [
            element.static_force((x, y, z), self.bead, self._stiffness_beside(element, r))
            if element.is_time_dependent else self.element_force(element, x, y, z, t)
            for element in self._static_elements
        ]

    def _stiffness_beside(self, element, r):
        """
        Summed stiffness tensor at r of the static elements other than `element`
        [N/m]
        """
        others = (other for other in self._static_elements if other is not element)
        return sum((other.stiffness(r, self.bead) for other in others), np.zeros((3, 3)))

    @property
    def _kicked(self):
        """Whether `kick_impulse` can be other than zero: the trap holds kicks, or its class has its own kick_force"""
        if replaced(self, Trap, ('kick_force',)) and not replaced(self, Trap, ('kick_impulse',)):
            raise TypeError(
                f'{type(self).__name__} overrides kick_force: override kick_impulse(t0, t1) as well, which '
                f'the simulations use for their time steps'
            )
        return bool(self._element_plan['kicks'] or replaced(self, Trap, ('kick_impulse',)))

    def kick_impulse(self, t0, t1):
        """
        The momentum (p_x, p_y) that the kicks give between the times t0 and t1: for every kick K·pth
        along θ, times the fraction of its duration that lies in the interval; the p, F0, Fx and Fy
        attributes of these kicks are set

        The simulators apply it to each time step as the constant force kick_impulse(t, t + Δt)/Δt. A
        kick then delivers K·pth whatever its start and duration, which its force sampled at the
        integrator's stage times does not. A subclass that overrides kick_force overrides this too.
        [kg·m/s]
        """
        p_x, p_y = 0, 0
        for kick in self._element_plan['kicks']:
            overlap = min(t1, kick.end) - max(t0, kick.start)
            if overlap > 0:
                self._set_kick_strength(kick)
                p_x += kick.Fx * overlap
                p_y += kick.Fy * overlap
        return p_x, p_y

    def _set_kick_strength(self, kick):
        """Sets the kick's momentum and force, which its K gives once there is a gas to compare with"""
        kick.p = kick.K * self.gas.pth  # K = p_kick / pth
        kick.F0 = kick.p / kick.duration  # p_kick = F0 * duration
        kick.Fx = kick.F0 * np.cos(kick.θ)
        kick.Fy = kick.F0 * np.sin(kick.θ)

    def static_force(self, r, t=0.0):
        """
        Total position-dependent force of the elements at r and time t: the field, recoil and
        gravity elements (not the feedback damping or the kicks); a time-dependent element (a
        `PaulTrap`) contributes its time-averaged `static_force`, given the stiffness of the other
        elements at r, instead of its force at t
        [N]
        """
        return sum(self._static_forces(r, t), np.zeros(3))

    def _static_stiffness(self, r):
        """
        Stiffness tensor K_ij = -∂F_i/∂r_j of `static_force` at r (`stiffness_tensor` is the one at the
        linearisation point)
        [N/m]
        """
        return sum((
            element.static_stiffness(r, self.bead, self._stiffness_beside(element, r))
            if element.is_time_dependent else element.stiffness(r, self.bead)
            for element in self._static_elements
        ), np.zeros((3, 3)))

    def find_equilibrium(self, r_guess=None, t=0.0):
        """
        Equilibrium position of the particle, where `static_force` vanishes: the balance that a particle
        released at r_guess (default the origin) settles to, e.g. the gravitational sag -g/Ωj² of a
        Gravity element, or z_eq_exact with recoil
        [m]

        Newton's method on the elements' stiffness tensors, with steps that follow the force and stay
        inside the trap. Raises RuntimeError if nothing balances the forces (the particle falls out of
        the trap), and warns if they balance at a point that does not hold the particle (a negative
        stiffness, e.g. at a saddle point).
        """
        return self._equilibrium(r_guess, t)

    def _equilibrium(self, r_guess, t=0.0):
        """`find_equilibrium`; called from there and from the constructor, so that its warning points at the user's line"""
        r_guess = np.zeros(3) if r_guess is None else as_position(r_guess)
        magnetic = self.fields_of_type(MagneticTrap)
        if magnetic:
            # a magnetic trap: Newton's method on the analytic stiffness, after a scan of the vertical
            # line through r_guess for the stable force balance with gravity (the origin is usually
            # not near the levitation point, and the stiffness there need not be restoring)
            r = find_static_equilibrium(self, r_guess, magnetic[0].source.length_scale)
        else:
            r = self._settle(r_guess, t)
        K = self._static_stiffness(r)
        k, axes = np.linalg.eigh(0.5 * (K + K.T))
        if self._static_elements and (k[0] < -1e-9 * np.max(np.abs(k)) or not np.any(k)):
            warnings.warn(
                f'{type(self).__name__}: the forces balance at r = {np.array2string(r / μm, precision=6)} μm, but do not'
                f' hold the particle there: the stiffness along {np.array2string(axes[:, 0], precision=3)} is'
                f' {k[0]:.3g} N/m. Start from another r_guess (equilibrium_guess in Trap), or change the trap',
                LevisimWarning, stacklevel=user_stacklevel(),
            )
        return r

    def _settle(self, r, t):
        """
        The root of `static_force` reached from r by Newton steps r ← r + K⁻¹F. A step is at most `reach`
        long, which starts below the size of any optical structure and doubles as long as the force
        points the same way; it is halved when a step would leave the region where the forces are
        defined (the space above a superconducting surface) or pass the balance by far
        [m]
        """
        start, reach = r, 1e-7
        try:
            forces = self._static_forces(r, t)
        except ValueError as error:
            raise ValueError(f'find_equilibrium cannot start at r_guess = {r.tolist()} m: {error}') from error
        for _ in range(200):
            F = sum(forces, np.zeros(3))
            net = np.linalg.norm(F)
            if net == 0:
                if r is start or np.any(self._static_stiffness(r)):
                    return r
                break                            # so far away that no element acts any more
            round_off = 1e-10 * sum(np.linalg.norm(force) for force in forces)
            step = self._newton_step(r, F, net / reach, round_off)
            length = np.linalg.norm(step)
            if net <= round_off or length <= min(1e-12 * max(np.linalg.norm(r), 1e-9), 0.5 * reach):
                return r + step
            try:
                forces_there = self._static_forces(r + step, t)
            except ValueError:
                reach = 0.5 * length
                continue
            work, work_there = F @ step, sum(forces_there, np.zeros(3)) @ step
            if work_there < -0.5 * work:
                reach = 0.5 * length
                continue
            if work_there > 0 and length > 0.5 * reach:
                reach = 2 * reach
            r, forces = r + step, forces_there
        raise RuntimeError(
            f'find_equilibrium did not converge from {start.tolist()} m: nothing balances the forces on the particle,'
            f' which leaves the trap (net force {net:.3g} N at the last point, {r.tolist()} m)'
        )

    def _newton_step(self, r, F, softest, round_off):
        """
        Newton's step K⁻¹F from r towards the balance of the forces F. Along the axes where the stiffness is
        below `softest` [N/m], or negative (beyond an inflection of the potential), the step follows the
        force, F/softest; there is none along an axis with neither stiffness nor force
        [m]
        """
        K = self._static_stiffness(r)
        k, axes = np.linalg.eigh(0.5 * (K + K.T))
        if k[0] > softest:
            return np.linalg.solve(K, F)
        f = axes.T @ F
        f[(k < softest) & (np.abs(f) <= round_off)] = 0.0
        return axes @ (f / np.maximum(k, softest))

    def magnetic_trap_report(self, element=None, r_guess=None, scan_range=None, trap_depth_method='saddle',
                             saddle_grid_points=41, bounds=None):
        """
        Levitation condition and margin, equilibrium (with gravity and every other static element),
        stiffness tensor, axis and normal-mode frequencies, couplings, trap depth (by default from a
        saddle-point search; trap_depth_method='rays' for the ray estimate alone) and eddy-current
        damping of the trap's `MagneticTrap` (the first, or `element`), as a dict; see
        `levisim.physics.fields.magnetic.magnetic_trap_report`
        [dict]
        """
        from levisim.physics.fields.magnetic import magnetic_trap_report
        return magnetic_trap_report(self, element=element, r_guess=r_guess, scan_range=scan_range,
                                    trap_depth_method=trap_depth_method, saddle_grid_points=saddle_grid_points,
                                    bounds=bounds)

    def magnetic_trap_report_str(self, element=None, r_guess=None, scan_range=None, trap_depth_method='saddle',
                                 saddle_grid_points=41, bounds=None):
        """The `magnetic_trap_report` as a printable summary"""
        from levisim.physics.fields.magnetic import magnetic_trap_report_str
        return magnetic_trap_report_str(self.magnetic_trap_report(element, r_guess, scan_range, trap_depth_method,
                                                                  saddle_grid_points, bounds))

    def _rf_axes(self):
        """
        Yields (axis, element, a, q, Γ/Ω_rf) for every axis along which a `PaulTrap` has an rf field, with the
        stiffness of the other elements in a, except an axis whose frequency is given (`override_Ω_dict`)
        """
        from levisim.physics.fields.electric import PaulTrap
        for paul in self.fields_of_type(PaulTrap):
            others = self._stiffness_beside(paul, self.linearisation_point)
            for axis, a, q in zip('xyz', *paul.mathieu_parameters(self.bead, others)):
                if q != 0 and axis not in (self.override_Ω_dict or {}):
                    yield axis, paul, a, q, getattr(self, f'Γ{axis}') / paul.Ω_rf

    def _rf_instability(self):
        """
        A message if the particle is not held along an axis with the rf field of a `PaulTrap`. Either (a, q) is outside
        the stability regions of Mathieu's equation, and the rf field drives it out faster than the drag holds it back;
        or the drag weakens the pseudopotential so much that the static fields (a < 0) push it out.
        Else '', also for an axis with a negative stiffness (see `_harmonic_frequency`)
        """
        from levisim.physics.fields.electric import _held_against_rf, _mathieu_thermal_variance, mathieu_stable
        driven, pushed = [], []
        for axis, _, a, q, b in self._rf_axes():
            if self.kj[axis] < 0:
                continue
            if mathieu_stable(a, q):
                # the variance has passed through infinity to negative values where the drag lets the particle go
                if a < 0 and _mathieu_thermal_variance(a, q, b) < 0:
                    pushed.append(f'{axis} (a = {a:.3g}, q = {q:.3g}, Γ/Ω_rf = {b:.3g})')
            elif not _held_against_rf(a, q, b):
                driven.append(f'{axis} (a = {a:.3g}, q = {q:.3g})')
        meaningless = 'The frequency, depth and temperature given there have no meaning.'
        messages = []
        if driven:
            messages.append(
                f'the rf field of the PaulTrap drives the particle out along {", ".join(driven)}: outside the stability'
                ' regions of Mathieu\'s equation (|q| < 0.908 for a = 0), and faster than the drag holds it back.'
                f' {meaningless} Lower V_rf or the charge, or change Ω_rf'
                ' (q ∝ Q V_rf/(m Ω_rf²); a ≈ 1, 4, 9, ... is a parametric resonance with the other elements)'
            )
        if pushed:
            messages.append(
                f'the static fields push the particle out along {", ".join(pushed)}: the drag weakens the pseudopotential'
                f' of the PaulTrap to about 1/(1 + (Γ/Ω_rf)²) of its value without gas. {meaningless} Lower the pressure'
                ' or the static fields, or raise V_rf'
            )
        return '; '.join(messages)

    def paul_trap_report(self, element=None):
        """
        The `PaulTrap.report` of the trap's Paul trap (the first, or `element`), with the stiffness of
        all the other elements at the linearisation point folded into the Mathieu a_j, so that its
        'Ω_exact' are the exact (Floquet) secular frequencies of the hybrid trap, and 'stable' its
        stability flag
        [dict]
        """
        from levisim.physics.fields.electric import PaulTrap
        if element is None:
            paul_traps = self.fields_of_type(PaulTrap)
            if not paul_traps:
                raise ValueError('This Trap has no PaulTrap in its fields')
            element = paul_traps[0]
        others = sum(
            (K for other, K in self.stiffness_contributions if other is not element),
            np.zeros((3, 3)),
        )
        return element.report(self.bead, extra_stiffness=others)

    @property
    def z_eq_exact(self):
        """
        On-axis equilibrium point of the gradient + scattering forces,
        Ftw,z(0, 0, z) + F_scat(0, 0, z) = 0, from the exact closed-form quadratic ::

            (η k zR) ζ² - ζ + η (k zR - 1) = 0,    ζ = z / zR,   η = Im(α_eff) / Re(α_eff)

        (no z/zR ≪ 1 assumption; compare `z_eq`). Raises ValueError when the particle is untrapped
        (Re(α_eff) ≤ 0 or discriminant 1 - 4 η² k zR (k zR - 1) < 0).
        [m]
        """
        α_eff = self.α_eff
        re_α = float(np.real(α_eff))
        im_α = float(np.imag(α_eff))
        if re_α <= 0.0:
            raise ValueError(
                'No axial equilibrium (untrapped): Re(α_eff) <= 0 (optical gradient force is not restoring)'
            )
        zR = self.tweezer.zR
        kzR = self.tweezer.k * zR
        η = im_α / re_α
        discriminant = 1.0 - 4.0 * (η ** 2) * kzR * (kzR - 1.0)
        if discriminant < 0.0:
            raise ValueError(
                'No axial equilibrium (untrapped): radiation pressure exceeds the maximum optical gradient force'
            )
        # Rationalised (Citardauq) form of (1 - sqrt(discriminant)) / (2 η k zR), avoiding
        # cancellation for small η and handling η == 0 smoothly:
        ζ_eq = 2.0 * η * (kzR - 1.0) / (1.0 + np.sqrt(discriminant))
        return float(ζ_eq * zR)

    @property
    def Ωj_at_z_eq(self):
        """
        Dict of harmonic frequencies about the shifted equilibrium (0, 0, z_eq_exact), from central
        differences of the total force: Ωj² = -∂Fj/∂j / m (including ∂F_scat/∂z for z).
        The default Ωj are evaluated at the focus; at z_eq_exact the beam is wider, so Ωx, Ωy are lower.
        [2π·Hz]
        """
        z0, m = self.z_eq_exact, self.bead.m
        h = 1e-4 * self.tweezer.w0
        kx = -(self.Ftwx(h, 0, z0) - self.Ftwx(-h, 0, z0)) / (2*h)
        ky = -(self.Ftwy(0, h, z0) - self.Ftwy(0, -h, z0)) / (2*h)

        def total_Fz(z):
            return self.Ftwz(0, 0, z) + self.F_scattering(0, 0, z)
        kz = -(total_Fz(z0 + h) - total_Fz(z0 - h)) / (2*h)
        return {axis: np.sqrt(k / m) for axis, k in (('x', kx), ('y', ky), ('z', kz))}
