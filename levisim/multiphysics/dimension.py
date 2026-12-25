"""
One mechanical degree of freedom (Dimension) of a multi-particle cavity trap

References
----------
- W. P. Bowen & G. J. Milburn, *Quantum Optomechanics* (CRC Press, 2015), Ch. 2–4
- M. Aspelmeyer, T. J. Kippenberg & F. Marquardt, *Rev. Mod. Phys.* **86**, 1391 (2014), Secs. III and V
- C. Gonzalez-Ballestero, P. Maurer, D. Windey, L. Novotny, R. Reimann & O. Romero-Isart,
  *Phys. Rev. A* **100**, 013805 (2019)
- D. Windey et al., *Phys. Rev. Lett.* **122**, 123601 (2019); U. Delić et al., *Phys. Rev. Lett.*
  **122**, 123602 (2019) & *Science* **367**, 892 (2020)
- A. Pontin, H. Fu, J. H. Iacoponi, P. F. Barker & T. S. Monteiro, *Phys. Rev. Research* **5**, 013013 (2023)
- B. A. Stickler et al., *Phys. Rev. A* **94**, 033818 (2016); H. Rudolph, J. Schäfer, B. A. Stickler
  & K. Hornberger, *Phys. Rev. A* **103**, 043514 (2021), Eq. (D5)
"""

import numpy as np

from levisim.core.constants import kB, ħ, π
from levisim.core.units import (
    Hz,
    degrees,
    kHz,
)
from levisim.physics.coherent_scattering import cavity_mode_polarisability, hessian_to_coupling_rate

__all__ = [
    'Dimension',
]


# (cos, sin) of 0, 1, 2 and 3 quarter turns. The coupling phase Φjn_CS is 0 (x, y), π/2 (z), or for a
# libration that of the tweezer's polarisation, which is 0 or ±π if it is linear
EXACT_COS_SIN_OF_QUARTER_TURNS = ((1.0, 0.0), (0.0, 1.0), (-1.0, 0.0), (0.0, -1.0))


class Dimension:
    """
    Class to represent a mechanical degree of freedom in the system

        - φ: phase of tweezer that is trapping this dimension [rad]

        - T: thermal bath temperature [K]
        - m: mass of bead associated with this dimension [kg]

        - Ω: resonant frequency of motion associated with this dimension [2π·Hz]
        - Γ: mechanical damping rate of the gas (Γ_gas) and the trap's other elements, such as an
          `EddyCurrentDamping` [2π·Hz]
        - noise_phonons_exact: thermal occupation at the gas temperature [·]
        - element_heating_rate: heating by the trap's other elements, such as the electrode noise of a
          `PaulTrap` [phonons/s]
        - bath_phonons: occupation of the baths together (Γ·bath_phonons is their heating rate); the
          photon recoil comes on top, see `noise_phonons_with_cooling` [·]

        - g: light-mech coupling rate [2π·Hz]
        - gxy, gxz, gyz: mech-mech coupling rates [2π·Hz]

    There are two ways to initialise this class:

    1) TOY MODEL:
       This takes 'toy model' parameters that define the physics directly

    2) PHYSICS MODEL:
       This derives the parameters from the original physics classes, and includes:

        - Φ: trapping position along the cavity's standing wave [rad]
    """
    def __init__(self, multitrap, label, **params):

        # the multi-dimensional context in which this dimension exists!
        self.multitrap = multitrap

        # should be a string with either of 'xyz' as the first character
        # remaining characters are the bead index
        self.label = label
        self.axis, self.trap_index = label[0], int(label[1:])
        # a libration 'α', 'β', 'γ' (rotation about the lab x, y, z axis) rather than a translation
        self.is_libration = self.axis in ('α', 'β', 'γ')
        self.sub = self.multitrap.label_to_sub[label]
        # needed to assign q1D
        self.noise_index = self.multitrap.label_to_noise_index[label]

        j, n = f'{self.axis}', f'{self.trap_index}'
        # the $$ are left out here so these can be slotted in with other latex more easily
        jn = f'{j}_{{{n}}}'
        self.latex = rf'{{{jn}}}'
        self.latex_hat = rf'\hat{{{j}}}_{{{n}}}'
        self.latex_PSD = rf'S_{{{jn + jn}}}'
        self.latex_Ω = rf'\Omega_{{{jn}}}'
        self.latex_Γ = rf'\Gamma_{{{jn}}}'
        self.latex_χ = rf'\chi_{{{jn}}}(\omega)'
        self.latex_χ_star = rf'\chi^*_{{{jn}}}(-\omega)'
        self.latex_μ = rf'\mu_{{{jn}}}'
        self.latex_μm = rf'\mu^-_{{{jn}}}'
        self.latex_μp = rf'\mu^+_{{{jn}}}'

        ############################################################################################
        # TOY MODEL PARAMETERS
        # ------------------------------------------------------------------------------------------
        # Relative phase of the tweezer associated with this dimension
        self.φ = params.get('φ')

        self.T = params.get('T')
        self.m = params.get('m')

        # self.Ω = params.get('Ω', self.trap.Ω_CS(self.axis))
        self.Ω = params.get('Ω')
        self.Γ = params.get('Γ')

        self.g = params.get('g')
        self.gxy = params.get('gxy')
        self.gxz = params.get('gxz')
        self.gyz = params.get('gyz')

        ############################################################################################
        # PHYSICAL MODEL PARAMETERS
        # ------------------------------------------------------------------------------------------
        self.Φ = None
        if not self.multitrap.toy_params:
            # e.g. label 'x1' will take traps[0]
            self.trap = self.multitrap.traps[self.trap_index - 1]
            # Trapping position of the bead in the cavity's standing wave
            # [rad]
            self.Φ = self.trap.bead.Φ

        if self.φ is None:
            self.φ = self.trap._drive_phase

        if self.T is None:
            self.T = self.multitrap.gas.T

        if self.m is None:
            # for a libration 'α', 'β', 'γ' the moment of inertia about that lab axis
            self.m = self.trap.Ij[self.axis] if self.is_libration else self.trap.bead.m

        if self.Ω is None:
            # the tweezer frequency, plus the static cavity shifts if MultiTrap(static_cavity_shifts=True)
            self.Ω = self.mechanical_frequency(self.axis)

        # the baths: the gas (Trap.Γth for a sphere; the rotational gas damping Trap.Γrot_j for a
        # libration) and the other elements of the trap, for the translations (Trap._element_bath)
        self.Γ_gas, self.element_heating_rate = self.Γ, 0.0
        if self.Γ is None:
            self.Γ_gas = self.trap.Γrot_j[self.axis] if self.is_libration else self.trap.Γth_j[self.axis]
            self.Γ = self.Γ_gas
            if not self.is_libration:
                Γ_elements, self.element_heating_rate = self.trap._element_bath(self.axis, self.Ω)
                self.Γ = self.Γ_gas + Γ_elements

        # Light-mech coupling goes H/ħ = -X·L
        # X = b† + b
        # L = g·an† + g*·an
        # g = gAn + igPn
        # L = gAn·An + gPn·Pn
        # An = an† + an
        # Pn = i(an† - an)

        # NOTE: the below is the '+' tweezer phase convention since G = g·exp(+iφ)
        # a†, a = creation, annihilation operator for photons in the single, shared cavity mode
        # an†, an = creation, annihilation operator for photons per-tweezer, 'rotated' cavity mode
        # φn = per tweezer phase
        # an = a·exp(-iφn)
        # an† = a†·exp(iφn)

        # L = g·a†·exp(iφn) + g*·a·exp(-iφn)
        # L = G·a† + G*·a = GA·A + GP·P
        # G = g·exp(iφn)
        # G* = g·exp(-iφn)

        # L = GA·A + GP·P
        # A = a† + a
        # P = i(a† - a)
        # G = GA + iGP

        if self.g is None:
            self.g = self.light_mech_coupling

        if self.gxy is None and not isinstance(self.multitrap.Cartesian_axes_per_trap, (int, np.integer)):
            # a tuple of axis names: the coherent-scattering couplings of the Cartesian pairs present
            # (those with a libration are built by MultiTrap.librational_coupling_rate)
            axes = self.multitrap.axes_per_trap
            self.gxy = self.mech_mech_coupling('xy') if 'x' in axes and 'y' in axes else 0
            self.gxz = self.mech_mech_coupling('xz') if 'x' in axes and 'z' in axes else 0
            self.gyz = self.mech_mech_coupling('yz') if 'y' in axes and 'z' in axes else 0

        if self.gxy is None:
            if self.multitrap.Cartesian_axes_per_trap == 1:
                self.gxy = 0
                self.gxz = 0
                self.gyz = 0

            if self.multitrap.Cartesian_axes_per_trap == 2:
                self.gxy = self.mech_mech_coupling('xy')
                self.gxz = 0
                self.gyz = 0

            if self.gxz is None and self.gyz is None and self.multitrap.Cartesian_axes_per_trap == 3:
                self.gxy = self.mech_mech_coupling('xy')
                self.gxz = self.mech_mech_coupling('xz')
                self.gyz = self.mech_mech_coupling('yz')

        if self.gxy is None:
            self.gxy = 0.0
        if self.gxz is None:
            self.gxz = 0.0
        if self.gyz is None:
            self.gyz = 0.0

        # NOTE: the signs of the couplings are not fixed. For red detuning (Δ < 0), 0 ≤ θ ≤ π/2 and
        # beads with 0 ≤ Φ ≤ π/2 they are gx, gy, gxy, gxz, gyz ≤ 0 and gz ≥ 0 (this used to be
        # asserted), but gx, gy ∝ -sin(Φ), gz ∝ cos(Φ), gxy ∝ -A0·cos(Φ) and gxz, gyz ∝ -P0·sin(Φ) with
        # A0 ∝ -Δ·∑cos(Φn) and P0 ∝ ∑cos(Φn), so a bead on the other side of a node or antinode, blue
        # detuning, or toy couplings of either sign legitimately change them (and round-off gave
        # gxz ~ +1e-16 at Φ = π). Only relative signs matter: e.g. Φ → π - Φ for every bead flips
        # gz, gxz and gyz, which is the relabelling z → -z, and leaves every spectrum unchanged.

        ############################################################################################
        # DERIVED PROPERTIES
        # ------------------------------------------------------------------------------------------
        Φjn_CS = self.linearised_coherent_scattering_coupling_phase
        sign = self.multitrap.tweezer_phase_sign_convention
        # ------------------------------------------------------------------------------------------
        # Linear coupling of (x, y, z)-motion to the cavity light quadratures with tweezer phase included
        # [2π·Hz]
        # `tweezer_phase_sign_convention` (±1) applies ONLY to the tweezer phase φ (selecting
        # G = g·exp(i·(Φjn_CS + sign·φ))), NOT to the fixed coherent-scattering quadrature phase
        # Φjn_CS (0 for x, y; +π/2 for z).
        # the phase of G beyond Φjn_CS + sign·φ that the dispersive coupling below adds (see φ_coupling),
        # or toy_params['coupling_phase_offset_dict']
        self.coupling_phase_offset = params.get('coupling_phase_offset', 0.0)
        if not self.φ and not self.coupling_phase_offset and round(Φjn_CS / (π/2)) * (π/2) == Φjn_CS:
            # NOTE: exact cos and sin of a multiple of π/2, since np.cos(π/2) = 6.1e-17 would leave a
            # spurious amplitude-quadrature coupling of z (these are the values sympy gave, which was
            # used here before; it took about a second to import)
            cos_Φ, sin_Φ = EXACT_COS_SIN_OF_QUARTER_TURNS[round(Φjn_CS / (π/2)) % 4]
            self.G = self.g * (cos_Φ + 1j * sin_Φ)
        else:
            self.G = self.g * np.exp(1j * self.φ_coupling)

        # the dynamical coupling of the cavity's own standing-wave potential along the cavity axis
        # (MultiTrap(cavity_dispersive_coupling=True), see dispersive_light_mech_coupling): it adds to
        # G with the phase of the static field, so g and the phase of G (coupling_phase_offset) are
        # updated to keep G = g·exp(i·φ_coupling). A term below the double-precision resolution of G
        # (e.g. at the node, where it is ∝ sin 2Φ·cos Φ ~ 10⁻³³) is not added, so that G stays
        # bit-identical there.
        self.dispersive_G = self.dispersive_light_mech_coupling
        if self.dispersive_G != 0 and abs(self.dispersive_G) > np.finfo(float).eps * abs(self.G):
            G_total = self.G + self.dispersive_G
            if self.g != 0:
                ratio = G_total / self.G
                self.g = self.g * abs(ratio)
                self.coupling_phase_offset = float(np.angle(ratio))
            else:
                self.g = abs(G_total)
                self.coupling_phase_offset = float(np.angle(G_total)) - float(Φjn_CS + sign * self.φ)
            self.G = G_total

        # MultiTrap.from_nonlinear_equilibrium: the coupling of the linearisation at the equilibrium
        equilibrium = getattr(self.multitrap, 'equilibrium_linearisation', None)
        if equilibrium:
            G_eq = complex(equilibrium['G'][self.label])
            self.dispersive_G = 0.0
            self.g = abs(G_eq)
            self.coupling_phase_offset = (
                float(np.angle(G_eq)) - float(Φjn_CS + sign * self.φ) if G_eq != 0 else -float(Φjn_CS + sign * self.φ)
            )
            self.G = G_eq

        # NOTE: "+1" convention is what the majority of my code's derivation implies: G = g·exp(iφ)
        # i.e. positive phase to the creation operator when using a coupling Hamiltonian
        # H_CS = q(G*·a + G·a†) = g·q(a†·exp(iφ) + a·exp(-iφ))

        # NOTE: "-1" convention is what Tania's analytic derivation implies: G = g·exp(-iφ)
        # i.e. positive phase to the annihilation operator when using the coupling Hamiltonian
        # H_CS = q(G*·a + G·a†) = g·q(a†·exp(-iφ) + a·exp(iφ))

        # ------------------------------------------------------------------------------------------
        # Number of phonons due to the thermal bath, via the Bose-Einstein distribution
        # (or direct toy override via toy_params['n_bath_dict'] / toy_params['toy_n_bath'])
        # [·]
        ħΩ = ħ * self.Ω
        kBT = kB * self.T
        toy_n_bath = getattr(self.multitrap, 'toy_n_bath_dict', None)
        if self.multitrap.toy_params and toy_n_bath is not None and self.label in toy_n_bath:
            self.noise_phonons_exact = float(toy_n_bath[self.label])
            self.noise_phonons_approx = self.noise_phonons_exact
        else:
            if kBT <= 0:
                self.noise_phonons_exact = 0.0
            else:
                x = ħΩ / kBT
                self.noise_phonons_exact = 0.0 if x > 700 else 1.0 / np.expm1(x)
            self.noise_phonons_approx = kBT / ħΩ

        # Γ·bath_phonons = Γ_gas·noise_phonons_exact + element_heating_rate
        self.bath_phonons = self.noise_phonons_exact
        if self.Γ > 0 and (self.Γ != self.Γ_gas or self.element_heating_rate > 0):
            self.bath_phonons = (self.Γ_gas * self.noise_phonons_exact + self.element_heating_rate) / self.Γ

        # NOTE: this is the standard weak-coupling sideband-cooling (optical damping) rate,
        #   Γ_opt = |G|²·κ·[1/((Δ + Ω)² + (κ/2)²) - 1/((Δ - Ω)² + (κ/2)²)] = A₋ - A₊
        # (anti-Stokes minus Stokes scattering rates; Aspelmeyer, Kippenberg & Marquardt, Rev. Mod.
        # Phys. 86, 1391 (2014), quantum-noise treatment of radiation-pressure cooling), with levisim's Δ = ω_tweezer - ω_cavity (red detuning
        # Δ < 0 cools: the first term peaks at Δ = -Ω) and |G| the coupling of H/ħ = -(b + b†)(G·a† + G*·a),
        # which is the g of that reference. No factor or sign is missing: checked against the exact
        # optical damping -2·Re(λ) - Γ of the 1×1 drift-matrix eigenvalue λ, the ratio is 1.00007,
        # 1.0012 and 1.006 for g = -5, -20 and -40 kHz (κ = 2π·390 kHz); the residual is the
        # strong-coupling correction O(|G|²/κ²). It is per dimension, with no hybridisation, and so are
        # the quantities derived from it below and in `noise_phonons_with_cooling`.
        Δ, κ = self.multitrap.cavity.Δ_eff, self.multitrap.cavity.κ
        Cp = 1 / ((Δ + self.Ω)**2 + (κ/2)**2)
        Cm = 1 / ((Δ - self.Ω)**2 + (κ/2)**2)
        self.cooling_rate = κ * np.abs(self.G)**2 * (Cp - Cm)
        # A₊, the phonons per second that Stokes scattering into the cavity adds
        self.backaction_heating_rate = κ * np.abs(self.G)**2 * Cm
        total_damping = self.Γ + self.cooling_rate
        if total_damping > 0:
            self.cooling_factor = self.Γ / total_damping
        elif self.Γ == 0 and self.cooling_rate == 0:
            self.cooling_factor = 1.0
        else:
            # Blue-detuned anti-damping (Γ + Γ_opt <= 0): unstable, no cooled steady state
            self.cooling_factor = np.inf

        self.zpf = np.sqrt(ħ/2 / (self.m * self.Ω))

    @property
    def noise_phonons_with_cooling(self):
        """
        Steady-state occupation of this motion, cooled by the cavity ::

            n = (Γ·n_bath + A₊)/(Γ + Γ_opt)

        where Γ·n_bath is the heating of the gas, the trap's other elements, the photon recoil and
        `toy_params['Γ_heating_dict']`, and A₊ that of the scattered light. For a motion alone in the
        cavity at weak coupling (``|G| ≪ κ``); `levisim.multiphysics.covariance.steady_state_covariance` has
        neither limit.
        Infinite if the light amplifies the motion.
        [phonons]
        """
        # the occupation behind every noise spectrum: 〈b_in†(ω)·b_in(-ω)〉
        n_bath = self.multitrap.quantum_factor_per_noise_operator[self.noise_index + 1]
        if np.isinf(self.cooling_factor):
            return np.inf
        if self.Γ + self.cooling_rate == 0:
            return n_bath
        return (self.Γ * n_bath + self.backaction_heating_rate) / (self.Γ + self.cooling_rate)

    @property
    def T_with_cooling(self):
        """
        Temperature of a motion with the occupation `noise_phonons_with_cooling`, ħΩ/(kB·ln(1 + 1/n))
        [K]
        """
        n = self.noise_phonons_with_cooling
        if n == 0 or np.isinf(n):
            return float(n)
        return ħ * self.Ω / (kB * np.log1p(1 / n))

    def __repr__(self):
        return f'Dimension({self.label})'

    @property
    def info(self):
        """
        Prints information on the dimension
        """
        print(self.info_str)

    @property
    def info_str(self):
        """
        A string with information on the dimension
        """
        Φ_str = '' if not self.Φ else f'\n    (Φ{self.trap_index}/2π) = (x0/λ) = {self.Φ / (2*π):.5f}'
        zpf_unit = 'rad' if self.is_libration else 'm'
        recoil = 'with' if self.multitrap.photon_recoil else 'without'
        element_bath = ''
        if self.element_heating_rate > 0 or self.Γ != self.Γ_gas:
            element_bath = f'\n    n{self.label} = {self.bath_phonons:.5e} phonons (with the other elements of the trap)'
        return (
            f'Dimension('
            f'\n    jn = label = {self.label}'
            f'\n    subscript = {self.sub}'
            f'\n    j = axis = {self.axis}'
            f'\n    n = trap_index = {self.trap_index}'
            f'\n    noise_index = {self.noise_index}'
            f'\n'
            f'\n    φ{self.trap_index} = {self.φ / degrees:.5f} °'
            f'{Φ_str}'
            f'\n'
            f'\n    Ω{self.label} = {self.Ω / kHz:.5f} kHz'
            f'\n    static cavity shift δΩ{self.label} = {self.static_cavity_shift / kHz:.5f} kHz'
            f'\n    Γ{self.label} = {self.Γ / Hz:.5e} Hz'
            f'\n'
            f'\n    n{self.label} = {self.noise_phonons_exact:.5e} phonons (exact)'
            f'\n    n{self.label} = {self.noise_phonons_approx:.5e} phonons (approx.)'
            f'{element_bath}'
            f'\n'
            f'\n    cooling_rate = {self.cooling_rate / Hz:.5e} Hz'
            f'\n    cooling_factor = {self.cooling_factor:.5e}'
            f'\n    cooled n{self.label} = {self.noise_phonons_with_cooling:.5e} phonons ({recoil} photon recoil)'
            f'\n    cooled T{self.label} = {self.T_with_cooling:.5e} K'
            f'\n'
            f'\n    g{self.label} = {self.g / kHz:.5f} kHz'
            f'\n    G{self.label} = {self.G / kHz:.5f} kHz'
            f'\n'
            f'\n    gxy = {self.gxy / kHz:.5f} kHz'
            f'\n    gxz = {self.gxz / kHz:.5f} kHz'
            f'\n    gyz = {self.gyz / kHz:.5f} kHz'
            f'\n'
            f'\n    {self.label}_zpf = {self.zpf:.5e} {zpf_unit}'
            f'\n)'
        )

    @property
    def all_dimensions_in_other_traps(self):
        """
        Returns a list of all dimensions in other traps of the `MultiTrap` instance
        """
        return [dim for dim in self.multitrap.dimensions.values() if self.trap_index != dim.trap_index]

    @property
    def all_other_phase_dimensions(self):
        """
        Returns a list of all other dimensions in the `MultiTrap` instance whose coupling phase
        differs from `self.φ_coupling` (including same-trap x/y–z quadrature-orthogonal pairs)
        """
        return [
            dim for dim in self.multitrap.dimensions.values()
            if dim is not self and dim.φ_coupling != self.φ_coupling
        ]

    @property
    def linearised_coherent_scattering_coupling_phase(self):
        """
        Phase of linear coherent scattering coupling of (x, y, z)-motion to the cavity light

        ::

            C(Φ) = A·cos(Φ) + P·sin(Φ) = a†·exp(iΦ) + a·exp(-iΦ)

        - Φ = 0 couples to amplitude quadrature, C(0) = A = a† + a
        - Φ = π/2 couples to phase quadrature, C(π/2) = P = i(a† - a)

        [rad]
        """
        if self.is_libration:
            # the phase of the complex coupling (0 for a linearly polarised tweezer), see
            # light_mech_coupling
            if not hasattr(self, '_libration_coupling_phase'):
                _ = self.light_mech_coupling  # sets _libration_coupling_phase
            return self._libration_coupling_phase
        return {
            'x': 0,
            'y': 0,
            'z': π/2,
        }[self.axis]

    @property
    def φ_coupling(self):
        """
        Phase defining which quadrature of cavity light this dimension is coupled to

        ::

            C(φ) = A·cos(φ) + P·sin(φ) = a†·exp(iφ) + a·exp(-iφ)

        [rad]
        """
        # Total phase θ of G = g·exp(iθ): `tweezer_phase_sign_convention` (±1) applies to the
        # tweezer phase φ only, never to the fixed coherent-scattering quadrature phase Φjn_CS.
        Φjn_CS = self.linearised_coherent_scattering_coupling_phase
        sign = self.multitrap.tweezer_phase_sign_convention
        # coupling_phase_offset: the phase the cavity's dispersive coupling adds (0 without it)
        return float(Φjn_CS + sign * self.φ + getattr(self, 'coupling_phase_offset', 0.0))

    @property
    def dispersive_light_mech_coupling(self):
        """
        The light-mechanical coupling of the cavity's own standing-wave potential
        ``U_cav = -α_pol·E0²·|α|²·cos²(kc·d·r + Φ)``, which MultiTrap(cavity_dispersive_coupling=True)
        adds to `G`. Its term linear in both the displacement and the cavity fluctuation a,
        α_pol·E0²·kc·sin 2Φ·(d·r)·(ᾱ·a† + ᾱ*·a), is -ħ·q·(G_disp·a† + G_disp*·a) with ::

            G_disp = -δ·kc·sin 2Φ·d_j·x_zpf,j·ᾱ,   δ = α_pol·E0²/ħ,   d = (sin θ, cos θ, 0)

        (ᾱ the static field in the cavity frame, α_pol `cavity_mode_polarisability`): zero along z, at
        the node and at the antinode. For a libration it is (E0²/ħ)·cos²Φ·∂_j c·θ_zpf,j·ᾱ with
        c = e_c·α(θ)·e_c (`librational_expansion`). Typically ~10⁻³ of g off the node. Zero for toy
        parameters or with cavity_dispersive_coupling=False.
        [2π·Hz]
        """
        if self.multitrap.toy_params or not getattr(self.multitrap, 'cavity_dispersive_coupling', False):
            return 0.0
        cavity = self.multitrap.cavity
        ᾱ = complex(cavity.αR, cavity.αI)
        if ᾱ == 0:
            return 0.0
        if self.is_libration:
            from levisim.physics.rotation import LIBRATION_AXIS_INDEX
            c_j = self.multitrap.librational_dispersive_couplings[self.trap_index][LIBRATION_AXIS_INDEX[self.axis]]
            return complex(c_j * self.zero_point_fluctuation(self.axis) * ᾱ)
        if self.axis == 'z':
            return 0.0
        θtw = self.trap.drive_tweezer.θ
        d_j = np.sin(θtw) if self.axis == 'x' else np.cos(θtw)
        δ = cavity_mode_polarisability(self.trap, self.multitrap.cavity_effective_polarisability) * cavity.E0**2 / ħ
        return complex(-δ * self.standing_wave_k * np.sin(2 * self.trap.bead.Φ) * d_j * self.zero_point_fluctuation(self.axis) * ᾱ)

    @property
    def light_mech_coupling(self):
        """
        Linear coupling of (x, y, z)-motion to the cavity light quadratures
        [2π·Hz]

        The wavenumber k, polarisation angle θ and Rayleigh range (Gouy term of the z coupling) are
        those of the light the bead scatters into the cavity, `Trap.drive_tweezer` (the trapping
        tweezer unless the trap has a `cavity_drive_tweezer`). For a bead away from that tweezer's
        focus the Gouy term is still the focal one, k - 1/zR; the x, y couplings do not have it.
        """
        if self.is_libration:
            # G = c·θ_zpf from levisim.physics.coherent_scattering.librational_expansion: a real
            # coupling (to the amplitude quadrature, like x and y) for a linearly polarised tweezer;
            # otherwise g = |G| and the phase goes into linearised_coherent_scattering_coupling_phase
            from levisim.physics.rotation import LIBRATION_AXIS_INDEX
            c = self.multitrap.librational_light_couplings[self.trap_index][LIBRATION_AXIS_INDEX[self.axis]]
            G0 = complex(c * self.zero_point_fluctuation(self.axis))
            if G0.imag == 0:
                self._libration_coupling_phase = 0
                return G0.real
            self._libration_coupling_phase = float(np.angle(G0))
            return abs(G0)
        k, θtw = self.trap.drive_tweezer.k, self.trap.drive_tweezer.θ
        kc = self.standing_wave_k
        ωdsinθ = self.trap.ωd * np.sin(θtw)
        Φ = self.trap.bead.Φ
        zpf = self.zero_point_fluctuation(self.axis)

        # x, y couple to amplitude, have negative signs
        if self.axis == 'x':
            return -ωdsinθ * kc * zpf * np.sin(Φ) * np.sin(θtw)

        if self.axis == 'y':
            return -ωdsinθ * kc * zpf * np.sin(Φ) * np.cos(θtw)

        # z couples to the phase quadrature, has positive sign!
        if self.axis == 'z':
            # the propagation phase of the tweezer, so its wavenumber (with the Gouy term)
            kz = (k - 1 / self.trap.drive_tweezer.zR)
            return ωdsinθ * kz * zpf * np.cos(Φ)

    def mech_mech_coupling(self, axes):
        """
        Linear coupling between 2 axes of motion
        [2π·Hz]
        """
        k, θtw = self.trap.drive_tweezer.k, self.trap.drive_tweezer.θ
        kc = self.standing_wave_k
        kz = (k - 1 / self.trap.drive_tweezer.zR)
        Φ = self.trap.bead.Φ

        # the static field in the frame of this bead's tweezer, αn = α·e^{-iφn} with
        # MultiTrap(static_cavity_phases=True), else the cavity-frame α
        αn = self.multitrap.static_bead_frame_amplitudes[self.trap_index]
        A0, P0 = 2 * αn.real, 2 * αn.imag
        ωdsinθ = self.trap.ωd * np.sin(θtw)

        # all have negative signs
        if axes == 'xy':
            x_zpf = self.zero_point_fluctuation(axes[0])
            y_zpf = self.zero_point_fluctuation(axes[1])
            gxy = -A0 * ωdsinθ * (kc * x_zpf) * (kc * y_zpf) * np.sin(θtw) * np.cos(θtw) * np.cos(Φ)
            if getattr(self.multitrap, 'static_cavity_shifts', False):
                # the cavity's dispersive potential also couples x and y, since its stiffness is
                # along the cavity axis (see MultiTrap.setup_static_cavity_shifts)
                K_xy = self.multitrap.static_cavity_hessians[self.trap_index][0, 1]
                if K_xy != 0:
                    gxy = gxy + hessian_to_coupling_rate(K_xy, x_zpf, y_zpf)
            return gxy

        if axes == 'xz':
            x_zpf = self.zero_point_fluctuation(axes[0])
            z_zpf = self.zero_point_fluctuation(axes[1])
            return -P0 * ωdsinθ * (kc * x_zpf) * (kz * z_zpf) * np.sin(θtw) * np.sin(Φ)

        if axes == 'yz':
            y_zpf = self.zero_point_fluctuation(axes[0])
            z_zpf = self.zero_point_fluctuation(axes[1])
            return -P0 * ωdsinθ * (kc * y_zpf) * (kz * z_zpf) * np.cos(θtw) * np.sin(Φ)

    @property
    def standing_wave_k(self):
        """
        Wavenumber of the cavity standing wave cos(k·Y_c + Φ) along which the bead moves: the
        cavity's, `Cavity.k` = (ωtw - Δ)/c, with `MultiTrap(cavity_wavenumber=True)`, otherwise
        (the levisim 0.1.0 default) the drive tweezer's. It sets the x, y factors of the couplings;
        the z factor kz = k - 1/zR is the tweezer's propagation phase either way.
        [m⁻¹]
        """
        if getattr(self.multitrap, 'cavity_wavenumber', False):
            return self.multitrap.cavity.k
        return self.trap.drive_tweezer.k

    def mechanical_frequency(self, axis):
        """
        The frequency of this bead's oscillator along `axis`: the tweezer frequency `Trap.Ωj`,
        shifted by the static cavity field when `MultiTrap(static_cavity_shifts=True)`, and by the
        particle's own block of the interactions' stiffness with `MultiTrap(interactions=[...])`; for
        a hybrid Paul trap the exact (Floquet) secular frequency with
        `MultiTrap(paul_exact_frequencies=True)` (see `MultiTrap.setup_static_cavity_shifts`)
        [2π·Hz]
        """
        if axis in ('α', 'β', 'γ'):
            return self.multitrap.librational_Ω[self.trap_index][axis]
        if (getattr(self.multitrap, 'static_cavity_shifts', False) or getattr(self.multitrap, 'interactions', None)
                or self.trap_index in getattr(self.multitrap, 'floquet_paul_traps', ())
                or getattr(self.multitrap, 'equilibrium_linearisation', None)):
            return self.multitrap.static_shifted_Ωj[self.trap_index][axis]
        return self.trap.Ωj[axis]

    @property
    def static_cavity_shift(self):
        """
        The static cavity field's part of this dimension's frequency: Ω minus the frequency without that
        field, which has the interactions' stiffness and, for a hybrid Paul trap, is the exact (Floquet) one
        (`MultiTrap.Ωj_without_cavity_field`). Zero for toy parameters, with static_cavity_shifts=False and for
        a measured frequency (override_Ω_dict). For `MultiTrap.from_nonlinear_equilibrium`, Ω is the frequency
        at the equilibrium, to which the field also displaces the particles in their traps
        [2π·Hz]
        """
        if self.multitrap.toy_params:
            return 0.0
        if self.is_libration:
            return self.Ω - self.trap.Ωθ[self.axis]
        without_cavity = getattr(self.multitrap, 'Ωj_without_cavity_field', {}).get(self.trap_index, self.trap.Ωj)
        return self.Ω - without_cavity[self.axis]

    def zero_point_fluctuation(self, axis):
        """
        Zero-point fluctuation of the position of the oscillator, per axis
        [m]
        """
        # NOTE: this deliberately uses the same Ω as Dimension.Ω (and so the mechanical
        # susceptibilities): the tweezer frequency trap.Ωj[axis], shifted by the static cavity field
        # with MultiTrap(static_cavity_shifts=True). The zero-point fluctuation sets the scale of
        # bjn, so it must use the frequency of the oscillator whose bjn appears in the Langevin
        # equations - including the static shifts, which are part of that oscillator's potential -
        # whereas the dynamical optical spring is already in those equations and must not be folded
        # in here. (The old commented-out line called self.Ω_CS, which no longer exists anywhere in
        # levisim.)
        if axis in ('α', 'β', 'γ'):
            # a libration: θ_zpf = √(ħ/(2 I Ω)) with the moment of inertia about the lab axis [rad]
            return np.sqrt(ħ/2 / (self.trap.Ij[axis] * self.mechanical_frequency(axis)))
        return np.sqrt(ħ/2 / (self.trap.bead.m * self.mechanical_frequency(axis)))

    ################################################################################################
    # FREQUENCY RESPONSE FUNCTIONS
    # ----------------------------------------------------------------------------------------------
    def χ(self, ω):
        """
        The mechanical susceptibility for phonon annihilation
        [complex (2π·Hz)⁻¹]
        """
        return (-1j*(ω - self.Ω) + self.Γ / 2)**(-1)

    def χ_star(self, ω):
        """
        The mechanical susceptibility for phonon creation
        [complex (2π·Hz)⁻¹]
        """
        return np.conjugate(self.χ(-ω))

    def μm(self, ω):
        """
        The difference of the conjugate mechanical susceptibilities
        for phonon annihilation and creation
        [complex (2π·Hz)⁻¹]
        """
        return self.χ(ω) - np.conjugate(self.χ(-ω))

    def μp(self, ω):
        """
        The sum of the conjugate mechanical susceptibilities
        for phonon annihilation and creation
        [complex (2π·Hz)⁻¹]
        """
        return self.χ(ω) + np.conjugate(self.χ(-ω))

    def M(self, ω):
        """
        The 1D normalisation factor for position
        [complex]
        """
        return 1 +  self.multitrap.cavity.ηm(ω) * np.abs(self.G)**2 * self.μm(ω)

    def Q_THERM(self, ω):
        """
        The thermal noise vector for this dimension, without the factor √Γ: χ(ω)·bin + χ*(-ω)·bin†
        [complex (2π·Hz)⁻¹]
        """
        χ, χ_star = self.χ(ω), np.conjugate(self.χ(-ω))
        Q_TH = np.zeros(self.multitrap.num_operators, dtype=np.complex128)
        index = self.noise_index
        # bj_in
        Q_TH[index] = χ
        # bjn†_in
        Q_TH[index + 1] = χ_star
        return Q_TH

    def q1D(self, ω):
        """
        The 1D noise vector for this dimension
        [complex 1/√(2π·Hz)]
        """
        κ = self.multitrap.cavity.κ
        Γ = self.Γ
        G = self.G
        G_star = np.conjugate(G)

        χC, χC_star = self.multitrap.cavity.χC(ω), np.conjugate(self.multitrap.cavity.χC(-ω))
        χ, χ_star = self.χ(ω), np.conjugate(self.χ(-ω))

        μ = self.μm(ω)
        M = self.M(ω)

        Q = np.zeros(self.multitrap.num_operators, dtype=np.complex128)
        index = self.noise_index

        # a_in
        Q[0] = 1j * μ * np.sqrt(κ) * G_star * χC / M
        # a†_in
        Q[1] = 1j * μ * np.sqrt(κ) * G * χC_star / M
        # bj_in
        Q[index] = np.sqrt(Γ) * χ / M
        # bjn†_in
        Q[index + 1] = np.sqrt(Γ) * χ_star / M
        # Q should be empty in all other indices, since it is just the vector for the 1D position
        return Q

    ################################################################################################
    # PHASE DEPENDENT ZOO OF FUNCTIONS
    # ----------------------------------------------------------------------------------------------
    def K(self, ω):
        """
        Core phase-dependent function K_j = 2·Σ_(k≠j) g_k²·μ_k·sin²(θ_j - θ_k), with θ = arg G
        (`φ_coupling`). It enters the normalisation function as M = 1 + Σ_j g_j²·μ_j·(ηm - ξC·K_j)
        [complex 2π·Hz]
        """
        return 2 * np.sum([
            dim.g**2
            * dim.μm(ω)
            * np.sin(self.φ_coupling - dim.φ_coupling)**2
            for dim in self.all_other_phase_dimensions
        ])

    def H(self, ω):
        """
        Phase-dependent function that depends on K
        [complex]
        """
        return -np.conjugate(self.multitrap.cavity.χC(-ω)) * self.K(ω)

    def H_dag(self, ω):
        """
        Hermitian conjugate of H
        [complex]
        """
        return self.multitrap.cavity.χC(ω) * self.K(ω)

    def U(self, ω):
        """
        Phase-dependent function that depends on K
        [complex]
        """
        return 1 - np.conjugate(self.multitrap.cavity.χC(-ω)) * self.K(ω)

    def U_dag(self, ω):
        """
        Hermitian conjugate of U
        [complex]
        """
        return 1 + self.multitrap.cavity.χC(ω) * self.K(ω)

    def N(self, option, ω):
        """
        Phase-dependent function that appears in the normalisation function
        [complex]
        """
        match option:
            case 'K':
                return self.multitrap.cavity.ηm(ω) - self.multitrap.cavity.ξC(ω) * self.K(ω)
            case 'H':
                return self.multitrap.cavity.ηm(ω) + self.multitrap.cavity.χC(ω) * self.H(ω)
            case 'U':
                return self.multitrap.cavity.χC(ω) * self.U(ω) - np.conjugate(self.multitrap.cavity.χC(-ω))
            case 'H_dag':
                return self.multitrap.cavity.ηm(ω) - np.conjugate(self.multitrap.cavity.χC(-ω)) * self.H_dag(ω)
            case 'U_dag':
                return self.multitrap.cavity.χC(ω) - np.conjugate(self.multitrap.cavity.χC(-ω)) * self.U_dag(ω)
            case _:
                raise ValueError(f"Unknown N option {option!r}; expected 'K', 'H', 'U', 'H_dag', or 'U_dag'")

    def K_2(self, ω):
        """
        Alternative definition of K: Σ_k g_k²·μ_k·(1 - exp(2i(θ_j - θ_k)))

        It differs from `K` by -i·Σ_k g_k²·μ_k·sin 2(θ_j - θ_k), which cancels in the sum
        Σ_j g_j²·μ_j·K_j, the only place where K_j enters the normalisation function.
        [complex 2π·Hz]
        """
        return np.sum([
            dim.g**2
            * dim.μm(ω)
            * (1 - np.exp(2j * (self.φ_coupling - dim.φ_coupling)))
            for dim in self.all_other_phase_dimensions
        ])

    def H_2(self, ω):
        """
        Alternative definition of H
        [complex]
        """
        return np.conjugate(self.multitrap.cavity.χC(-ω)) * np.sum([
            dim.g**2
            * dim.μm(ω)
            * (np.exp(2j * (self.φ_coupling - dim.φ_coupling)) - 1)
            for dim in self.all_other_phase_dimensions
        ])

    def H_dag_2(self, ω):
        """
        Alternative definition of H_dag: χC(ω)·K_2(ω)

        This is not the Hermitian conjugate of `H_2`: conj(H_2(-ω)) has the exponent -2i(θ_j - θ_k).
        Both give the same normalisation function, and this form makes `N_2` the same for every option.
        [complex]
        """
        return self.multitrap.cavity.χC(ω) * np.sum([
            dim.g**2
            * dim.μm(ω)
            * (1 - np.exp(2j * (self.φ_coupling - dim.φ_coupling)))
            for dim in self.all_other_phase_dimensions
        ])

    def U_2(self, ω):
        """
        Alternative definition of U
        [complex]
        """
        return 1 + self.H_2(ω)

    def U_dag_2(self, ω):
        """
        Alternative definition of U_dag: 1 + H_dag_2 (see there: not the Hermitian conjugate of U_2)
        [complex]
        """
        return 1 + self.H_dag_2(ω)

    def N_2(self, option, ω):
        """
        Alternative definitions of N
        [complex]
        """
        match option:
            case 'K':
                return self.multitrap.cavity.ηm(ω) - self.multitrap.cavity.ξC(ω) * self.K_2(ω)
            case 'H':
                return self.multitrap.cavity.ηm(ω) + self.multitrap.cavity.χC(ω) * self.H_2(ω)
            case 'U':
                return self.multitrap.cavity.χC(ω) * self.U_2(ω) - np.conjugate(self.multitrap.cavity.χC(-ω))
            case 'H_dag':
                return self.multitrap.cavity.ηm(ω) - np.conjugate(self.multitrap.cavity.χC(-ω)) * self.H_dag_2(ω)
            case 'U_dag':
                return self.multitrap.cavity.χC(ω) - np.conjugate(self.multitrap.cavity.χC(-ω)) * self.U_dag_2(ω)
            case _:
                raise ValueError(f"Unknown N_2 option {option!r}; expected 'K', 'H', 'U', 'H_dag', or 'U_dag'")

    def P(self, ω):
        """
        Phase-dependent function that equals zero when all phases are zero
        [complex]
        """
        return self.g**2 * self.μm(ω) * self.K(ω)

    def P_2(self, ω):
        """
        Alternative definition of P
        [complex]
        """
        return self.g**2 * self.μm(ω) * self.K_2(ω)

