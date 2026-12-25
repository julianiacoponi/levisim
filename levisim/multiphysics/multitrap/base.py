"""
Shared state and method dispatch of `MultiTrap`

`MultiTrapBase` builds the system (trap physics or toy parameters, the dimensions, the noise
correlations), holds the information printing functions, and owns the spectrum entry points
(`homodyne_spectrum`, `all_position_power_spectra`, ...) together with the functions that dispatch
a `QuantumLinearTheoryMethod` to the mixin that implements it:

- `light_noise_vectors` and `output_light_noise_vectors` (the cavity light, inside and outside)
- `hybridised_positions` and `hybridised_position_noise_vector` (the mechanical positions)

The dispatch lives here rather than in any one mixin because, for the methods that solve for the
positions first (HYBRID_LINEAR_AMPLIFIER_MODEL, NUMERICAL_HYBRIDISATION, POWER_SERIES_HYBRIDISATION),
the light comes from the positions, while for ANALYTIC_CAVITY_OUTPUT the intracavity light comes
from the output light: the two families of functions call each other across mixins.

The method-specific calculations are in the mixins, which `MultiTrap` combines with this class:

- `levisim.multiphysics.multitrap.linear_amplifier_mixin.LinearAmplifierMixin` - methods 1-3
- `levisim.multiphysics.multitrap.hybridisation_mixin.HybridisationMixin` - methods 4-5
- `levisim.multiphysics.multitrap.analytic_mixin.AnalyticMixin` - methods 6-7

`MultiTrapBase` is not meant to be built on its own: its constructor calls
`setup_linear_amplifier_model_matrices` and `setup_hybridisation` from the mixins.

References
----------
- W. P. Bowen & G. J. Milburn, *Quantum Optomechanics* (CRC Press, 2015), Ch. 2–4, 9
- C. W. Gardiner & P. Zoller, *Quantum Noise*, 3rd ed. (Springer, 2004), Ch. 3, 5, 7
- M. Aspelmeyer, T. J. Kippenberg & F. Marquardt, *Rev. Mod. Phys.* **86**, 1391 (2014), Secs. III and V
- C. Gonzalez-Ballestero et al., *Science* **374**, eabg3027 (2021)
- C. Gonzalez-Ballestero et al., *Phys. Rev. A* **100**, 013805 (2019)
- D. Windey et al., *Phys. Rev. Lett.* **122**, 123601 (2019); U. Delić et al., *Phys. Rev. Lett.*
  **122**, 123602 (2019) & *Science* **367**, 892 (2020)
- A. Pontin et al., *Phys. Rev. Research* **5**, 013013 (2023); J. Vijayan et al.,
  *Nat. Nanotechnol.* **18**, 49 (2023); J. Piotrowski et al., *Nat. Phys.* **19**, 1009 (2023)
- J. Iacoponi, M. Rademacher & T. S. Monteiro, *Phys. Rev. Research* **8**, 033286 (2026)
"""

import itertools
import warnings
from copy import copy
from functools import cached_property

import numpy as np

from levisim.core.constants import (
    c as speed_of_light,
)
from levisim.core.constants import (
    kB,
    node,
    shot_noise,
    ħ,
    π,
)
from levisim.core.logger import logger
from levisim.core.warnings import LevisimWarning, user_stacklevel
from levisim.core.units import (
    Hz,
    degrees,
    kg,
    kHz,
    mbar,
    metre,
    nm,
)
from levisim.core.utils import state_token
from levisim.core.wrappers import profiler, progress_bar, timer
from levisim.multiphysics.covariance import missing_quantum_noise, quadrature_matrices, stability_tolerance
from levisim.multiphysics.dimension import Dimension
from levisim.multiphysics.enums.quantum_linear_theory_method import (
    QuantumLinearTheoryMethod,
)
from levisim.multiphysics.hybridisation import (
    axes_per_trap_from,
    generate_subscripts_and_labels,
)
from levisim.multiphysics.multitrap.omega_model import ΩModel
from levisim.physics.bead import Bead
from levisim.physics.cavity import Cavity
from levisim.physics.coherent_scattering import (
    cavity_mode_polarisability,
    drive_polarisability,
    hessian_to_coupling_rate,
    librational_expansion,
    static_cavity_hessian,
)
from levisim.physics.fields.elements import Feedback, PhotonRecoil
from levisim.physics.gas import Gas
from levisim.physics.interactions.base import attach_interaction_traps as _attach_traps
from levisim.physics.rotation import LIBRATION_AXIS_INDEX, is_libration_axis
from levisim.physics.trap import Trap
from levisim.physics.tweezer import Tweezer

__all__ = [
    'MultiTrapBase',
    'equilibrium_linearisation',
]


TIMER = True
PROFILER = False
PROGRESS_BAR = True


# keyword arguments of MultiTrap that replace the built-in per-trap physics (one entry per trap)
PHYSICAL_PER_TRAP_KWARGS = ('tweezers', 'beads', 'trap_kwargs')


def _shifted_frequency(Ω, K, m):
    """
    Frequency √(Ω² + K/m) of an oscillator with the extra stiffness K; nan when this is not positive
    [2π·Hz]
    """
    if K == 0:
        return Ω
    if Ω == 0:
        return np.sqrt(K / m) if K > 0 else np.nan
    relative = K / (m * Ω**2)
    return Ω * np.sqrt(1 + relative) if 1 + relative > 0 else np.nan


def equilibrium_linearisation(mtrap, model):
    """
    The linear parameters of `MultiTrap.from_nonlinear_equilibrium` from the Jacobian of a
    NonlinearCavityModel (damping='symmetric') of `mtrap` at its equilibrium, as a dict with
    'Ω' {trap index: {axis: Ω}}, 'G' {label: G}, 'mechanical_coupling_matrix' (over mtrap.labels),
    'α' (cavity-frame static field), 'dispersive_shift' (the pull Δ_eff - Δ), 'stiffness'
    (N, 3, N, 3) [N/m] and 'dropped_axis_couplings' (as `MultiTrap.dropped_axis_couplings`)

    The model's quadratures are X_j = r_j/x_zpf,j and P_j = p_j/(m·Ω_j·x_zpf,j) with mtrap's
    frequencies, so the Jacobian gives the physical derivatives: the stiffness
    K[n a, m b] = -∂F_{n a}/∂r_{m b} = -J[P_{n a}, X_{m b}]·m·Ω_{n a}·x_zpf,{n a}/x_zpf,{m b} and
    ∂F_j/∂(A, P) = J[P_j, (A, P)]·m·Ω_j·x_zpf,j. With the new frequencies Ω'_j = √(K_jj/m) and
    x'_zpf,j = √(ħ/(2mΩ'_j)), Gj = (∂F_j/∂A + i·∂F_j/∂P)·x'_zpf,j/ħ (from H/ħ ∋ -qj·(Gj·a† + Gj*·a),
    with δα = (δA + iδP)/2) and gjk = -K_jk·x'_zpf,j·x'_zpf,k/ħ.
    """
    J = model.jacobian
    N = model.num_particles
    inv_P = model.parameters[:, 3:6]          # 1/(m·Ω·x_zpf)
    zpf = model.zpf

    def iX(p, a):
        return 2 + 6 * p + 2 * a

    K = np.zeros((N, 3, N, 3))
    for p in range(N):
        for a in range(3):
            for q in range(N):
                for b in range(3):
                    K[p, a, q, b] = -J[iX(p, a) + 1, iX(q, b)] / (inv_P[p, a] * zpf[q, b])
    Ω, zpf_new = {}, np.zeros((N, 3))
    modelled = set(mtrap.labels)
    for p, trap in enumerate(model.traps):
        n = trap.trap_index
        Ω[n] = {}
        for a, axis in enumerate('xyz'):
            K_aa = K[p, a, p, a]
            if not K_aa > 0:
                if f'{axis}{n}' in modelled:
                    msg = (f'{axis}{n} has no restoring stiffness at the nonlinear equilibrium (K = {K_aa:.4g} N/m):'
                           ' it cannot be linearised there')
                    logger.error(msg)
                    raise ValueError(msg)
                Ω[n][axis] = mtrap.static_shifted_Ωj[n][axis]
            else:
                Ω[n][axis] = float(np.sqrt(K_aa / trap.bead.m))
            zpf_new[p, a] = np.sqrt(ħ / 2 / (trap.bead.m * Ω[n][axis]))
    # the couplings of every axis of every particle, also of those that mtrap leaves out
    G_all, g_all = np.zeros((N, 3), dtype=complex), np.zeros((N, 3, N, 3))
    for p, a in np.ndindex(N, 3):
        dF_dA = J[iX(p, a) + 1, 0] / inv_P[p, a]
        dF_dP = J[iX(p, a) + 1, 1] / inv_P[p, a]
        G_all[p, a] = complex(dF_dA, dF_dP) * zpf_new[p, a] / ħ
        for q, b in np.ndindex(N, 3):
            if (p, a) != (q, b):
                g_all[p, a, q, b] = hessian_to_coupling_rate(K[p, a, q, b], zpf_new[p, a], zpf_new[q, b])
    index = {label: (dim.trap_index - 1, 'xyz'.index(label[0])) for label, dim in mtrap.dimensions.items()}
    G = {label: complex(G_all[index[label]]) for label in mtrap.labels}
    g = np.array([[g_all[index[j] + index[k]] for k in mtrap.labels] for j in mtrap.labels])
    left_out = {
        f'{axis}{p + 1}': (
            float(abs(G_all[p, a])),
            float(max(max(abs(g_all[(p, a) + index[k]]), abs(g_all[index[k] + (p, a)])) for k in mtrap.labels)),
        )
        for p in range(N) for a, axis in enumerate('xyz') if f'{axis}{p + 1}' not in modelled
    }
    return {
        'Ω': Ω, 'G': G, 'mechanical_coupling_matrix': g, 'α': model.α_eq,
        'dispersive_shift': float(J[1, 0]) - float(mtrap.cavity.Δ), 'stiffness': K,
        'dropped_axis_couplings': left_out,
    }


class MultiTrapBase:
    """
    Shared state, information printing, spectrum entry points and method dispatch of `MultiTrap`

    Use `levisim.multiphysics.multitrap.MultiTrap`, which adds the method-specific mixins.

    A MultiTrap is immutable after construction, except `ω_range` (whose setter clears the cached
    spectra) and the cavity's detection settings (`Cavity.DETECTION_SETTINGS`): the drift and noise
    matrices are built once from the cavity, gas, traps and dimensions, so rebinding those
    (`_FIXED_AFTER_CONSTRUCTION`) or setting another input of its cavity raises an AttributeError.
    To change the physics, build a new MultiTrap. An edit inside one of them (``bead.r = ...``,
    ``mtrap.gas.P = ...``) has no effect on it, and its spectra say so (LevisimWarning).
    `mechanical_coupling_matrix` can be replaced by another matrix: call
    `setup_linear_amplifier_model_matrices` afterwards.
    """
    # the inputs the drift and noise matrices are built from at construction
    _FIXED_AFTER_CONSTRUCTION = frozenset({
        'num_traps', 'Cartesian_axes_per_trap', 'toy_params', 'cavity', 'gas', 'tweezers', 'beads', 'traps',
        'dimensions', 'photon_recoil', 'brownian_bath',
    })
    # the cached_property values computed on the ω_range grid
    _ω_RANGE_CACHES = (
        'quantum_operator_spectral_density_array', 'position_power_spectra_array', 'position_cross_spectra_array',
    )

    _ALLOWED_KWARGS = frozenset({
        'num_traps', 'Cartesian_axes_per_trap', 'ω_range', 'tweezer_phase_sign_convention',
        'gas_kwargs', 'cavity_kwargs', 'toy_params', 'interactions', 'interaction_frequency_shifts',
        'cavity_wavenumber', 'intra_trap_couplings', 'paul_exact_frequencies', 'static_cavity_shifts',
        'static_cavity_phases', 'cavity_dispersive_coupling', 'cavity_envelope',
        'cavity_effective_polarisability', 'brownian_bath', '_equilibrium_linearisation',
        'tweezers', 'beads', 'trap_kwargs', 'trap_positions', 'φn_dict',
        'dropped_axis_warning', 'photon_recoil',
        'max_order', 'evaluation_order', 'load_in_power_series', 'generate_power_series',
        'power_series_dir', 'compare_Rjk_calculations',
    })

    def __init__(
        self,
        **kwargs,
    ) -> None:
        """
        Initialises a MultiTrap instance
        """
        unknown = set(kwargs) - self._ALLOWED_KWARGS
        if unknown:
            raise TypeError(f'{type(self).__name__}() got unexpected keyword argument(s): {sorted(unknown)}')
        # ------------------------------------------------------------------------------------------
        # SETUP
        # ------------------------------------------------------------------------------------------
        # in physical mode, lists of per-trap objects (see setup_levitated_physics) set the default
        default_num_traps = 2
        if not kwargs.get('toy_params'):
            per_trap_lists = [
                kwargs[name] for name in (*PHYSICAL_PER_TRAP_KWARGS, 'trap_positions') if kwargs.get(name) is not None
            ]
            if per_trap_lists:
                default_num_traps = len(per_trap_lists[0])
        self.num_traps = kwargs.get('num_traps', default_num_traps)
        # the modelled axes of each particle: an integer n (the first n of x, y, z, as always) or a
        # tuple of axis names, which may include the librations 'α', 'β', 'γ' (small rotations about
        # the lab x, y, z axes; see setup_librations), e.g. ('x', 'y', 'z', 'α', 'γ')
        self.Cartesian_axes_per_trap = kwargs.get('Cartesian_axes_per_trap', 2)
        self.axes_per_trap = axes_per_trap_from(self.Cartesian_axes_per_trap)
        self.num_axes_per_trap = len(self.axes_per_trap)
        self.librational_axes = tuple(axis for axis in self.axes_per_trap if is_libration_axis(axis))
        if self.librational_axes and kwargs.get('toy_params'):
            msg = f'librational axes {self.librational_axes} need physical parameters, not toy_params'
            logger.error(msg)
            raise ValueError(msg)
        self.ω_range = kwargs.get('ω_range', np.arange(-400, 400, 0.5) * kHz)

        # the one-line INFO summary of the system is logged at the end of __init__
        if len(self.ω_ranges) > 1:
            for segment in self.ω_ranges:
                logger.debug(
                    'ω_range segment [{:.1f}, {:.1f}] kHz with {} points (Δω = {:.3f} kHz)',
                    segment.min() / kHz, segment.max() / kHz, len(segment),
                    (segment[1] - segment[0] if len(segment) > 1 else 0.0) / kHz,
                )
            logger.debug('{} ω_range segments stitched into {} unique points', len(self.ω_ranges), len(self.ω_range))

        self.num_dimensions = self.num_traps * self.num_axes_per_trap
        # we assume there is one light degree of freedom, with just 2 in the noise vector: a_in, a_in^dagger
        # for each dimension we have 2 entries in the noise vector: bjn,in, bjn,in^dagger
        self.num_operators = 2 * self.num_dimensions + 2

        self.subscripts, self.labels = generate_subscripts_and_labels(self.num_traps, self.Cartesian_axes_per_trap)

        # e.g. 'c': 'z1' 1 particle, xyz
        self.sub_to_label = {sub: label for sub, label in zip(self.subscripts, self.labels)}
        # e.g. 'y2': 'd' if 2 particle, xy
        self.label_to_sub = {label: sub for sub, label in self.sub_to_label.items()}

        # e.g. 'z1': 3 if 3 particle, xyz
        self.label_to_index = {label: ii for ii, label in enumerate(self.labels)}
        # e.g. 4: 'y2' if 2 particle, xy
        self.index_to_label = {index: label for label, index in self.label_to_index.items()}

        # + 2 to account for the two conjugate light field operators
        # e.g 'x2' will be the 7th and 8th entries in the noise vector for 2 particle, xy
        self.label_to_noise_index = {label: 2*ii + 2 for ii, label in enumerate(self.labels)}
        self.noise_index_to_label = {noise_index: label for label, noise_index in self.label_to_noise_index.items()}

        # ensure the odd indices also get assigned to the correct label
        noise_indices = list(self.noise_index_to_label.keys())
        for noise_index in noise_indices:
            self.noise_index_to_label[noise_index + 1] = self.noise_index_to_label[noise_index]
        self.noise_index_to_label[0] = 'A'
        self.noise_index_to_label[1] = 'A'

        self.tweezer_phase_sign_convention = kwargs.get('tweezer_phase_sign_convention', +1)
        self.tweezer_phase_sign_convention_str = '+' if self.tweezer_phase_sign_convention == 1 else '-'

        # ------------------------------------------------------------------------------------------
        # PHYSICS
        # ------------------------------------------------------------------------------------------
        gas_kwargs = kwargs.get('gas_kwargs', {})
        self.gas = Gas(**gas_kwargs)

        cavity_kwargs = kwargs.get('cavity_kwargs', {})

        self.toy_params = kwargs.get('toy_params')

        # direct interactions between the particles (levisim.physics.interactions), physical
        # parameters only (toy parameters give direct couplings as toy_params['g_direct'])
        self._given_interactions = list(kwargs.get('interactions') or [])
        self.interactions = list(self._given_interactions)
        # whether each particle's own block of the interactions' stiffness shifts its frequencies:
        # True shifts the frequencies levisim computes but not measured ones given through
        # override_Ω_dict (since levisim 1.0; see setup_static_cavity_shifts), 'all' shifts those
        # too (levisim <= 0.1.1), False shifts none
        interaction_frequency_shifts = kwargs.get('interaction_frequency_shifts', True)
        if isinstance(interaction_frequency_shifts, str):
            if interaction_frequency_shifts != 'all':
                msg = f"interaction_frequency_shifts={interaction_frequency_shifts!r}: use True, False or 'all'"
                logger.error(msg)
                raise ValueError(msg)
            self.interaction_frequency_shifts = 'all'
        else:
            self.interaction_frequency_shifts = bool(interaction_frequency_shifts)
        if self.interactions and self.toy_params:
            msg = "interactions=[...] needs physical parameters; with toy_params give toy_params['g_direct'] instead"
            logger.error(msg)
            raise ValueError(msg)

        # corrections of the physical model from the static cavity field and the cavity wavenumber
        # (see setup_static_cavity_shifts and Dimension.standing_wave_k):
        #   - static_cavity_shifts: the trap frequencies include the cotrapping shifts of the
        #     coherent-scattering potential and the dispersive shifts of the cavity intensity, and
        #     everything downstream (zero-point fluctuations, couplings, occupations) uses them. On by
        #     default with physical parameters since levisim 1.0 (opt-in in 0.1.1); pass
        #     static_cavity_shifts=False for the numbers of levisim <= 0.1.1
        #   - cavity_wavenumber: the standing wave (and so the couplings gx, gy, gxy, gxz, gyz and
        #     the static shifts) uses the cavity wavenumber Cavity.k, not the tweezer's (off by default;
        #     a relative change of |Δ|/ωtw ~ 1e-9)
        #   - static_cavity_phases: the static cavity field sums each bead's drive with its tweezer
        #     phase, Σ ωd·sin θ·cos Φn·e^{iφn}, and each bead sees it in the frame of its own tweezer,
        #     α·e^{-iφn} (the cotrapping shifts and gxy, gxz, gyz), as the nonlinear cavity model does
        #     (see setup_linearised_coherent_scattering_physics). On by default since levisim 1.0;
        #     False sums the drives without phases, as levisim <= 0.1.1 did
        #   - cavity_dispersive_coupling: the dynamical terms of the cavity's own standing-wave
        #     potential U_cav: its light-mechanical coupling along the cavity axis (added to Dimension.G)
        #     and the beads' pull of the cavity frequency (Cavity.dispersive_shift, in the detuning
        #     of the drift matrix and the static field). On by default since levisim 1.0
        #   - cavity_envelope: the static stiffness includes the curvature of the cavity mode's
        #     transverse envelope (waist Cavity.waist) about its axis. On by default since levisim 1.0
        #   - cavity_effective_polarisability: the coherent-scattering drive Ed and the cavity terms use
        #     Re α_eff (radiation-reaction corrected, as the tweezer stiffness does) rather than the
        #     static polarisability (levisim <= 0.1.1). On by default since levisim 1.0
        # toy parameters have no standing wave or static cavity field, so there all of them are off
        self.cavity_wavenumber = bool(kwargs.get('cavity_wavenumber', False))
        # corrections of the physical model from fields other than the tweezer (Trap.fields):
        #   - intra_trap_couplings: the off-diagonal stiffness of each trap's combined fields
        #     (Trap.intra_trap_coupling_stiffness, e.g. a tweezer plus a field whose axes are rotated
        #     from it) couples the axes of its particle in `mechanical_coupling_matrix` (default True;
        #     zero for a plain tweezer trap, so its couplings are unchanged)
        #   - paul_exact_frequencies: a trap with a PaulTrap among its fields takes the exact
        #     (Floquet) secular frequencies of the hybrid trap instead of the lowest-order secular
        #     stiffness (default True; False for the pseudopotential frequencies of Trap.Ωj), see
        #     `setup_static_cavity_shifts`
        self.intra_trap_couplings = bool(kwargs.get('intra_trap_couplings', True))
        self.paul_exact_frequencies = bool(kwargs.get('paul_exact_frequencies', True))
        static_cavity_shifts = kwargs.get('static_cavity_shifts')
        corrections = {
            name: kwargs.get(name)
            for name in ('static_cavity_phases', 'cavity_dispersive_coupling', 'cavity_envelope', 'cavity_effective_polarisability')
        }
        if self.toy_params:
            if self.cavity_wavenumber or static_cavity_shifts or any(corrections.values()):
                warnings.warn(
                    'cavity_wavenumber, static_cavity_phases, cavity_dispersive_coupling, cavity_envelope,'
                    ' cavity_effective_polarisability and static_cavity_shifts only apply to physical parameters and are'
                    ' ignored with toy_params (give shifted frequencies through the toy Ω model instead)',
                    LevisimWarning, stacklevel=user_stacklevel(),
                )
            self.cavity_wavenumber = False
            self.static_cavity_shifts = False
            for name in corrections:
                setattr(self, name, False)
        else:
            self.static_cavity_shifts = True if static_cavity_shifts is None else bool(static_cavity_shifts)
            for name, value in corrections.items():
                setattr(self, name, True if value is None else bool(value))
        # the mechanical bath: False (the default) is levisim's rotating-wave bath, which damps both
        # quadratures of each dimension at Γ/2 with its own input noise; True is the Brownian
        # (velocity) bath of Caldeira-Leggett, a force -Γ·p with momentum noise only, which
        # thermalises coupled (hybridised) normal modes to the bath temperature at any coupling
        # strength, for kB·T ≫ ħΩ (see LinearAmplifierMixin.setup_linear_amplifier_model_matrices).
        # Its white noise has no commutator, so it is not for cold baths (see the warning below).
        # Linear Amplifier Model methods and QuadratureSystem.from_multitrap only
        self.brownian_bath = bool(kwargs.get('brownian_bath', False))
        # the linearisation of MultiTrap.from_nonlinear_equilibrium (None: the closed forms at the
        # trap centres; empty while it is being calculated)
        self.equilibrium_linearisation = kwargs.get('_equilibrium_linearisation')

        if self.toy_params:
            self.cavity = Cavity(**cavity_kwargs)
            ignored = [name for name in (*PHYSICAL_PER_TRAP_KWARGS, 'trap_positions', 'φn_dict') if kwargs.get(name) is not None]
            if ignored:
                warnings.warn(
                    f'MultiTrap keyword arguments {ignored} only apply to physical parameters and are ignored with'
                    ' toy_params (give toy tweezer phases as toy_params["φn_dict"])', LevisimWarning, stacklevel=user_stacklevel(),
                )
            self.setup_toy_parameters(**self.toy_params)
        else:
            self.setup_levitated_physics(**kwargs)
            self._warn_about_kicks()
            self._warn_about_feedback(kwargs.get('trap_kwargs'))
            # the cavity is built after the tweezers, so that it is driven at their frequency
            self.cavity = Cavity(**self._cavity_kwargs_with_tweezer_frequency(cavity_kwargs))
            self._check_trap_positions_against_cavity_phases()
            self.setup_linearised_coherent_scattering_physics(**kwargs)
            self._warn_about_linearisation_points()
            self.setup_interactions()
            self.setup_static_cavity_shifts()
            self.setup_librations()
            self.dimensions = {label: Dimension(self, label) for label in self.labels}

        # ------------------------------------------------------------------------------------------
        # PHASE DEPENDENCE
        # ------------------------------------------------------------------------------------------
        # NOTE: the two setup functions above should each define self.φn_dict
        self.φns = np.array([self.φn_dict[n] for n in range(1, self.num_traps + 1)])
        self.δφnm_dict = {}

        for (n, m), (φn, φm) in zip(
            itertools.combinations(list(range(1, self.num_traps + 1)), 2),
            itertools.combinations(self.φns, 2),
        ):
            self.δφnm_dict[f'δφ{n},{m}'] = np.abs(φn - φm)

        # NOTE: could use itertools.permutations instead, and not bother with asserting the symmetry
        # assert all([
        #     self.δφnm_dict[f'φ{n}{m}'] == -self.δφnm_dict[f'φ{m}{n}']
        #     for n, m in permutations(list(range(1, len(self.φns) + 1)), 2)
        # ])

        # ------------------------------------------------------------------------------------------
        # COUPLING RATES
        # ------------------------------------------------------------------------------------------
        self.G_dict = {label: dim.G for label, dim in self.dimensions.items()}
        self.G_array = np.array(list(self.G_dict.values()))

        # direct mechanical couplings between dimensions, in one matrix (see its docstring)
        self.mechanical_coupling_matrix = self.build_mechanical_coupling_matrix()
        if self.equilibrium_linearisation:
            # MultiTrap.from_nonlinear_equilibrium: every coupling from the stiffness at the equilibrium
            self.mechanical_coupling_matrix = np.array(self.equilibrium_linearisation['mechanical_coupling_matrix'], dtype=float)
            for dim in self.dimensions.values():
                for j, k in ('xy', 'xz', 'yz'):
                    pair = [f'{j}{dim.trap_index}', f'{k}{dim.trap_index}']
                    if all(label in self.dimensions for label in pair):
                        setattr(dim, f'g{j}{k}', float(self.mechanical_coupling_matrix[tuple(map(self.labels.index, pair))]))
        if not self.toy_params and kwargs.get('dropped_axis_warning', True):
            self.warn_about_dropped_light_coupled_axes()

        # ------------------------------------------------------------------------------------------
        # PHOTON RECOIL HEATING (on by default with physical parameters)
        # ------------------------------------------------------------------------------------------
        # each dimension heats at Γ_rec (Trap.photon_recoil_heating_rates) from the recoil of the
        # tweezer photons its bead scatters. Recoil adds no damping, so it is included by raising the
        # bath occupation, n → n + Γ_rec/Γ: the same d〈n〉/dt = -Γ(〈n〉 - n) + Γ_rec. It does not
        # change the drift matrix, so the dynamics, their stability and the mode frequencies are the
        # same with or without it; only the noise is larger. Recoil is a momentum diffusion, whereas
        # levisim's bath noise drives both quadratures; the two are equivalent in the rotating-wave
        # sense used throughout (Ω much larger than every damping, heating and optical rate).
        #   - physical parameters: on unless photon_recoil=False. If it was not asked for explicitly
        #     and a heated dimension has no damping (gas pressure 0), there is no bath to carry the heating:
        #     a LevisimWarning is issued and recoil is left out. photon_recoil=True then raises ValueError.
        #   - toy parameters: there is no tweezer or bead to scatter from, so recoil is always off;
        #     photon_recoil=True raises ValueError.
        photon_recoil = kwargs.get('photon_recoil')
        recoil_requested = photon_recoil is not None and bool(photon_recoil)
        if photon_recoil is None:
            photon_recoil = not self.toy_params
        self.photon_recoil = bool(photon_recoil)
        self.recoil_heating_rate_dict = {}
        if self.photon_recoil:
            if self.toy_params:
                msg = 'photon_recoil=True needs physical parameters (tweezers and beads), not toy_params'
                logger.error(msg)
                raise ValueError(msg)
            rates = {label: dim.trap._recoil_heating_rate(dim.axis, dim.Ω) for label, dim in self.dimensions.items()}
            undamped = [label for label, dim in self.dimensions.items() if rates[label] and not dim.Γ > 0]
            if undamped and recoil_requested:
                msg = f'photon_recoil=True needs a non-zero damping Γ{undamped[0]} (gas pressure > 0) to carry the recoil heating'
                logger.error(msg)
                raise ValueError(msg)
            if undamped:
                warnings.warn(
                    f'{self}: photon recoil heating is left out, since the dimensions {", ".join(undamped)} have no'
                    ' damping (gas pressure 0) to carry it; pass photon_recoil=False to silence this',
                    LevisimWarning, stacklevel=user_stacklevel(),
                )
                self.photon_recoil = False
        if self.photon_recoil:
            self.recoil_heating_rate_dict = rates
            logger.debug(
                'Photon recoil heating added to the baths of {}: {}', self,
                ', '.join(f'Γ_rec,{label}/2π = {Γ_rec / kHz:.4g} kHz' for label, Γ_rec in self.recoil_heating_rate_dict.items()),
            )

        # the noise of the traps' other elements is part of Dimension.bath_phonons, and like the recoil
        # it needs a damping to carry it
        undamped = [label for label, dim in self.dimensions.items() if dim.element_heating_rate > 0 and not dim.Γ > 0]
        if undamped:
            warnings.warn(
                f"{self}: the force noise of the traps' elements (such as the electrode noise of a PaulTrap) is left out:"
                f' the dimensions {", ".join(undamped)} have no damping (gas pressure 0) to carry it. Give the gas a pressure',
                LevisimWarning, stacklevel=user_stacklevel(),
            )

        # ------------------------------------------------------------------------------------------
        # NOISE CORRELATIONS
        # ------------------------------------------------------------------------------------------
        self.quantum_factor_per_noise_operator = [
            # photon annihilation operator, 〈a_in(ω)·a_in†(-ω)〉= np + 1
            shot_noise + 1,
            # photon creation operator, 〈a_in(ω)†·a_in(-ω)〉= np
            shot_noise,
        ]

        for label in self.labels:
            # NOTE: this is to match Tania's original fortran's values
            # njn = 1.4e-23 * 300 / (1.05e-34 * self.dimensions[label].Ω)

            # NOTE: there is basically no difference between approx. and exact calcs
            # since kB·T >> ħΩ for T = 300K
            # njn = self.dimensions[label].noise_phonons_approx
            njn = self.dimensions[label].bath_phonons
            recoil = self.recoil_heating_rate_dict.get(label)
            if recoil:
                njn = njn + recoil / self.dimensions[label].Γ
            extra_Γh = getattr(self, 'extra_heating_rate_dict', {}).get(label, 0.0)
            if extra_Γh:
                if not self.dimensions[label].Γ > 0:
                    raise ValueError(f'Γ_heating_dict[{label!r}] requires positive damping Γ{label} > 0')
                njn = njn + extra_Γh / self.dimensions[label].Γ

            # phonon annihilation operators, 〈bjn_in(ω)·bjn_in†(-ω)〉= njn + 1
            self.quantum_factor_per_noise_operator.append(njn + 1)
            # phonon creation operators, 〈bjn_in†(ω)·bjn_in(-ω)〉= njn
            self.quantum_factor_per_noise_operator.append(njn)

        if self.brownian_bath:
            # the occupation of each bath, heating included
            coldest, n = min(zip(self.labels, self.quantum_factor_per_noise_operator[3::2]), key=lambda pair: pair[1])
            if n < 10:
                warnings.warn(
                    f'{self}: brownian_bath=True drives each motion with white momentum noise, which has no commutator:'
                    f' a bath of occupation n = {n:.3g} ({coldest}) gives n + 1/2 to both sidebands instead of n + 1 and'
                    ' n. Their heights are wrong, and the light can fall below the shot noise. Use brownian_bath=False'
                    ' (the rotating-wave bath) for baths below about 10 quanta',
                    LevisimWarning, stacklevel=user_stacklevel(),
                )

        # ------------------------------------------------------------------------------------------
        # QUANTUM LINEAR THEORY METHOD
        # ------------------------------------------------------------------------------------------
        # this is the quickest, because it is the direct numerical inversion of the smallest matrix
        # self.QLT_method = kwargs.get('QLT_method', QuantumLinearTheoryMethod.NUMERICAL_HYBRIDISATION)

        # the drift matrix A of the linearised Langevin equations (LinearAmplifierMixin); it is built
        # for every method, since the linear-stability check at construction uses it
        self.setup_linear_amplifier_model_matrices()

        # the hybridisation functions, and the power series of the deranged determinant and
        # adjugate if asked for (HybridisationMixin)
        self.setup_hybridisation(**kwargs)

        # ------------------------------------------------------------------------------------------
        # LOGGING
        # ------------------------------------------------------------------------------------------
        self._log_construction()

        # from here on the inputs of the drift and noise matrices are fixed (see the class docstring)
        self.cavity._belong_to(self)
        self._constructed = True

    @classmethod
    def from_nonlinear_equilibrium(cls, **kwargs):
        """
        A MultiTrap linearised at the true equilibrium of the nonlinear coherent-scattering model,
        instead of at the trap centres (opt-in; the closed forms of `MultiTrap(**kwargs)` are unchanged)

        The static cavity force (tens of nm along z off the node), the scattering force of a
        `PhotonRecoil` element, `Gravity` and the pair forces of the `interactions` displace the
        particles from their trap centres, where `MultiTrap` linearises; off the node its drift matrix
        then differs from the linearisation at the equilibrium by ~1-6 %. The scattering force of the
        tweezer is often the largest of them (355 nm along z for a 60 nm silica sphere), but a trap has it only
        with trap_kwargs=[{'photon_recoil': True}]; MultiTrap's own photon_recoil is the heating alone.
        This constructor builds `MultiTrap(**kwargs)`, solves for the equilibrium of
        `levisim.simulation.nonlinear_cavity.NonlinearCavityModel` (damping='symmetric', with the
        MultiTrap's interactions), and builds the MultiTrap again with every linear parameter taken
        from the Jacobian there (`equilibrium_linearisation`):

            - Ωj = √(K_jj/m) with K = -∂F/∂r the stiffness at the equilibrium (tweezer, cavity terms
              at the equilibrium field, force elements, pair forces); `Dimension.Ω` and the
              zero-point fluctuations follow it
            - Gj from ∂F_j/∂(A, P) (the energy is Hamiltonian, so it is also the drive of the cavity by
              r_j)
            - every direct coupling gjk = -K_jk·x_zpf,j·x_zpf,k/ħ, within and between particles
            - the static field α (`cavity.A0`, `cavity.P0`) and the pull of the cavity frequency
              (`Cavity.dispersive_shift`) at the equilibrium

        so that its drift matrix is the Jacobian of the nonlinear drift at the equilibrium (in the
        quadratures of the new frequencies), and every method (numerical, hybridisation, analytic)
        uses it. The model is kept as `mtrap.nonlinear_model` and the equilibrium displacements as
        `mtrap.equilibrium_displacements` (N, 3) [m]. Frequencies given through override_Ω_dict are
        replaced by the curvature of the force elements (the nonlinear model integrates those), and
        static_cavity_shifts, static_cavity_phases, cavity_dispersive_coupling or
        interaction_frequency_shifts=False and cavity_wavenumber=True have no effect (LevisimWarning).
        Translational dimensions and physical parameters only; not for traps with a `PaulTrap` (a
        time-dependent force: NotImplementedError). Raises RuntimeError if the forces hold the particles
        nowhere, and ValueError if a modelled axis has no restoring stiffness at the equilibrium.
        """
        from levisim.simulation.nonlinear_cavity import NonlinearCavityModel
        if kwargs.get('toy_params'):
            msg = 'from_nonlinear_equilibrium needs physical parameters, not toy_params'
            logger.error(msg)
            raise ValueError(msg)
        kwargs.pop('_equilibrium_linearisation', None)
        # the MultiTrap at the trap centres gives the model its particles, light and baths; its frequencies
        # are only the units of the model's quadratures, so the forces there need not hold the particles.
        # Its warnings are about the linearisation at the centres: those that also hold for the one at the
        # equilibrium are given with it below
        with warnings.catch_warnings():
            warnings.simplefilter('ignore', LevisimWarning)
            centre = cls(**kwargs, _equilibrium_linearisation={})
        from levisim.physics.fields.electric import PaulTrap
        paul = [trap.trap_index for trap in centre.traps if trap.fields_of_type(PaulTrap)]
        if paul:
            msg = (f'from_nonlinear_equilibrium: traps {paul} have a PaulTrap, whose rf force is time-dependent, so the'
                   ' Jacobian of the drift is not the linearisation of a static equilibrium; use MultiTrap(...) (exact'
                   ' Floquet frequencies)')
            logger.error(msg)
            raise NotImplementedError(msg)
        model = NonlinearCavityModel(centre, damping='symmetric', interactions=centre.interactions)
        linearisation = equilibrium_linearisation(centre, model)
        mtrap = cls(**kwargs, _equilibrium_linearisation=linearisation)
        mtrap.nonlinear_model = model
        mtrap.equilibrium_displacements = np.array(model.r_eq)
        logger.info(
            '{} linearised at the nonlinear equilibrium: displacements {} nm', mtrap,
            ', '.join(np.array2string(r / nm, precision=3) for r in model.r_eq),
        )
        return mtrap

    def __setattr__(self, name, value):
        if name in self._FIXED_AFTER_CONSTRUCTION and self.__dict__.get('_constructed'):
            raise AttributeError(
                f'cannot set {self}.{name}: a MultiTrap is immutable after construction except ω_range, since its'
                ' drift and noise matrices are built from its inputs once; build a new MultiTrap instead'
            )
        super().__setattr__(name, value)

    @property
    def ω_range(self):
        """
        Angular frequencies at which the spectra are calculated, sorted
        [2π·Hz]

        Set it to one array/sequence of scalar angular frequencies, or to a list/tuple of 1D segment
        arrays that are stitched into one sorted array without duplicates (e.g. a fine grid around
        each resonance plus a coarse background grid), kept per segment in `ω_ranges`. Setting it
        clears the spectra cached on the previous grid.
        """
        return self._ω_range

    @ω_range.setter
    def ω_range(self, ω_range):
        if isinstance(ω_range, (list, tuple)):
            if len(ω_range) == 0 or all(np.ndim(segment) == 0 for segment in ω_range):
                arr = np.asarray(ω_range, dtype=float)
                self.ω_ranges = [arr]
                self._ω_range = arr
            else:
                self.ω_ranges = [np.atleast_1d(np.asarray(segment, dtype=float)) for segment in ω_range]
                self._ω_range = np.unique(np.concatenate(self.ω_ranges))
        else:
            arr = np.atleast_1d(np.asarray(ω_range, dtype=float))
            self.ω_ranges = [arr]
            self._ω_range = arr
        # NOTE: for a stitched range this is the step of the first segment only; it is used for
        # logging and plot labels, never in a calculation
        self.ω_step = self.ω_ranges[0][1] - self.ω_ranges[0][0] if len(self.ω_ranges[0]) > 1 else 0.0
        for name in self._ω_RANGE_CACHES:
            self.__dict__.pop(name, None)

    def _clear_cached_properties(self):
        """Drops every cached_property value (they are recomputed from the current matrices on access)"""
        for cls in type(self).__mro__:
            for name, descriptor in cls.__dict__.items():
                if isinstance(descriptor, cached_property):
                    self.__dict__.pop(name, None)

    def __repr__(self):
        """
        String to represent an instance of MultiTrap
        """
        axes = self.Cartesian_axes_per_trap
        return f'MultiTrap({self.num_traps}×{axes if isinstance(axes, (int, np.integer)) else "".join(axes)})'

    def _log_construction(self):
        """
        Logs a one-line summary of the built system at INFO, and every parameter dump at DEBUG

        The parameter dumps are built lazily, so they cost nothing when no sink takes DEBUG.
        """
        if self.toy_params:
            parameters = f'toy parameters (Ω_model {self.Ω_model!r})'
        else:
            parameters = 'physical parameters (tweezers, beads, gas)'
        if self.load_in_power_series:
            power_series = f'; power series loaded up to order {self.max_order}'
        elif self.generate_power_series:
            power_series = f'; power series generated up to order {self.max_order}'
        else:
            power_series = ''
        logger.info(
            'Built {}: {} dimensions ({}) from {}; cavity Δ = {:.1f} kHz, κ = {:.1f} kHz;'
            ' ω_range = [{:.1f}, {:.1f}] kHz over {} points{}',
            self, self.num_dimensions, ', '.join(self.labels), parameters,
            self.cavity.Δ / kHz, self.cavity.κ / kHz,
            self.ω_range.min() / kHz, self.ω_range.max() / kHz, len(self.ω_range), power_series,
        )

        def parameter_dumps():
            dumps = [self.info_str, self.cavity.info_str, self.gas.info_str]
            if self.toy_params:
                dumps.append(self.toy_params_info_str)
            dumps.extend(dimension.info_str for dimension in self.dimensions.values())
            return '\n'.join(dumps)

        logger.opt(lazy=True).debug('Parameters of {}:\n{}', lambda: self, parameter_dumps)

    def _check_linear_stability(self):
        """
        Issues a LevisimWarning if the drift matrix A has an eigenvalue with a positive real part

        Every QLT method returns the stationary spectra of the linearised Langevin equations, e.g.
        (-iω·I - A)⁻¹ for the LAM. Those describe a physical steady state only if all eigenvalues
        of A have negative real parts; otherwise a mode grows as exp(Re λ·t) and there is no
        steady state, although the formulas still return finite numbers. One eigvals call on the
        small (2N + 2)-square drift matrix per build, so the check is cheap, and it changes no
        result. The test is `is_stable`, with the tolerance of `stability_tolerance`.
        """
        worst = self.drift_eigenvalues[0]
        logger.debug('{}: largest drift-matrix eigenvalue real part Re λ = {:+.4e} /s', self, worst.real)
        num_unstable = int(np.sum(self.drift_eigenvalues.real > self.stability_tolerance))
        if num_unstable:
            warnings.warn(
                f'{self}: {num_unstable} of the {len(self.drift_eigenvalues)} drift-matrix eigenvalues have a'
                f' positive real part (largest Re λ = {worst.real:+.4g} /s, an e-folding time of'
                f' {1e3 / worst.real:.3g} ms, on the mode at |Im λ| = {abs(worst.imag) / kHz:.2f} kHz),'
                ' so the linearised dynamics are unstable and have no steady state: the stationary'
                ' spectra are formally finite but do not describe a physical steady state.'
                ' Check the detuning Δ, the couplings and the tweezer phases φn.',
                LevisimWarning, stacklevel=user_stacklevel(),
            )

    ################################################################################################
    # LINEAR STABILITY
    # ----------------------------------------------------------------------------------------------
    # The linearised Langevin equations dc/dt = A·c + c_in have a steady state only if every
    # eigenvalue λ of the drift matrix A has Re λ < 0. Each eigenvalue is a normal mode: |Im λ| is
    # its angular frequency and -Re λ its amplitude damping rate (half its energy damping rate, the
    # half-width of its Lorentzian). Eigenvalues come in pairs λ, λ* (a mode and its conjugate), so
    # every mode appears twice in `drift_eigenvalues` and once in `unstable_modes`. See the docs page
    # concepts/stability for the theory.
    # ----------------------------------------------------------------------------------------------
    @cached_property
    def drift_eigenvalues(self):
        """
        Eigenvalues λ of the drift matrix A, sorted by decreasing real part (largest growth first)

        Re λ is minus the amplitude damping rate of the normal mode, ``|Im λ|`` its angular frequency.
        [1/s, complex] (divide Im λ by `kHz` for the frequency in kHz)
        """
        eigenvalues = np.linalg.eigvals(self.drift_matrix)
        return eigenvalues[np.argsort(-eigenvalues.real, kind='stable')]

    @property
    def stability_tolerance(self):
        """
        Largest Re λ still counted as stable: zero to within the rounding errors of the eigenvalues,
        1e-12 of the largest ``|A|`` entry (`levisim.multiphysics.covariance.stability_tolerance`)

        The decay rates of dark modes can be as small as the gas damping.
        [1/s]
        """
        return stability_tolerance(self.drift_matrix)

    @property
    def max_growth_rate(self):
        """
        Largest real part of the drift-matrix eigenvalues, max Re λ: negative (minus the damping of
        the least-damped mode) for a stable system, positive (the growth rate of the fastest-growing
        mode, whose amplitude grows as exp(Re λ·t)) for an unstable one
        [1/s]
        """
        return float(self.drift_eigenvalues[0].real)

    @property
    def is_stable(self):
        """
        Whether the linearised dynamics have a steady state: every Re λ ≤ `stability_tolerance`
        [bool]
        """
        return bool(self.max_growth_rate <= self.stability_tolerance)

    @property
    def least_stable_mode(self):
        """
        (Ω, Re λ) of the normal mode with the largest Re λ: its angular frequency Ω = ``|Im λ|`` and
        its growth rate (positive) or minus its damping rate (negative)
        [2π·Hz, 1/s]
        """
        worst = self.drift_eigenvalues[0]
        return float(abs(worst.imag)), float(worst.real)

    @property
    def unstable_modes(self):
        """
        The growing normal modes, as a list of (Ω, Re λ) pairs, fastest-growing first: Ω = ``|Im λ|``
        is the mode's angular frequency and Re λ > `stability_tolerance` its growth rate. Each
        conjugate pair of eigenvalues λ, λ* counts once (through the member with Im λ > 0); a
        purely real eigenvalue (Ω = 0, a static instability) counts on its own.
        Empty for a stable system.
        [2π·Hz, 1/s]
        """
        modes = []
        for eigenvalue in self.drift_eigenvalues:
            if eigenvalue.real <= self.stability_tolerance:
                continue
            # a purely real eigenvalue (a static, non-oscillating instability, e.g. a negative net
            # spring constant) is its own conjugate, so it counts on its own; numerically its
            # imaginary part is only zero to within round-off
            is_real = abs(eigenvalue.imag) <= self.stability_tolerance
            if is_real or eigenvalue.imag > 0:
                modes.append((0.0 if is_real else float(eigenvalue.imag), float(eigenvalue.real)))
        return modes

    @property
    def stability_info_str(self):
        """
        Lines describing the linear stability, as printed in `info_str`
        """
        Ω, growth_rate = self.least_stable_mode
        lines = (
            f'\n    linearly_stable = {self.is_stable}'
            f'\n    max_growth_rate = {growth_rate:+.4g} /s (max Re λ, on the mode at |Im λ|/2π = {Ω / kHz:.3f} kHz)'
        )
        for Ω, growth_rate in self.unstable_modes:
            lines += f'\n    unstable mode at {Ω / kHz:.3f} kHz grows at Re λ = {growth_rate:+.4g} /s'
        return lines

    ################################################################################################
    # INFORMATION PRINTING FUNCTIONS
    # ----------------------------------------------------------------------------------------------
    @property
    def info_str(self):
        """
        String describing the MultiTrap instance
        """
        return (
            f'MultiTrap('
            f'\n    num_traps = {self.num_traps}'
            f'\n    Cartesian_axes_per_trap = {self.Cartesian_axes_per_trap}'
            f'\n    ω_range = [{self.ω_range.min() / kHz}, {self.ω_range.max() / kHz}] kHz'
            f'\n    ω_step = {self.ω_step / kHz:.3f}'
            f'\n    num_ω_points = {len(self.ω_range)}'
            # f'\n'
            # f'\n    QLT_method = {self.QLT_method}'
            f'\n'
            f'\n    tweezer_phase_sign_convention = {self.tweezer_phase_sign_convention}'
            f'\n    photon_recoil = {self.photon_recoil}'
            f'{self.stability_info_str}'
            f'\n    g_RMS = {self.g_RMS / kHz:.3f} kHz'
            f'\n    gbar = {self.gbar / kHz:.3f} kHz'
            f'\n'
            f'\n    load_in_power_series = {self.load_in_power_series}'
            f'\n    generate_power_series = {self.generate_power_series}'
            f'\n    max_order = {self.max_order}'
            f'\n    evaluation_order = {self.evaluation_order}'
            f'\n'
            f'\n    compare_Rjk_calculations = {self.compare_Rjk_calculations}'
            f'\n'
            f'\n    id(gas) = {id(self.gas)}'
            f'\n    id(cavity) = {id(self.cavity)}'
            f'\n)'
        )

    @property
    def info(self):
        """
        Prints information on the MultiTrap instance
        """
        print(self.info_str)
        if self.toy_params:
            self.toy_params_info

    @property
    def info_per_dimension(self):
        """
        Prints information on each Dimension instance
        """
        for dimension in self.dimensions.values():
            dimension.info

    @property
    def info_per_trap(self):
        """
        Prints information on each Trap instance
        """
        if not self.toy_params:
            for trap in self.traps:
                trap.info

    @property
    def toy_params_info_str(self):
        """
        String describing the toy model parameters
        """
        if not self.toy_params:
            return

        if self.use_Γ_formula:
            Γ_str = (
                f'\n    Γ_formula = {self.toy_Γ_formula / Hz:.5e} Hz'
                f'\n    Γ_formula_from_Antonio_paper = (1 + π/8) m_gas〈v〉P / (kBT) / (ρr) = {self.toy_Γ_formula_from_Antonio_paper / Hz:.5e} Hz'
                f'\n    Γ_formula_from_Tania_paper = 15Pr²/(m〈v〉) = {self.toy_Γ_formula_from_Tania_paper / Hz:.5e} Hz'
                f'\n    Γ_formula_from_Tania_fortran = 16P/(πρr〈v〉) = {self.toy_Γ_formula_from_Tania_fortran / Hz:.5e} Hz'
            )
        else:
            Γ_str = (
                f'\n    Γ = {self.toy_Γ / kHz:.5e} kHz'
            )
        if getattr(self, 'custom_gjn_dict', False):
            g_str = '\n    gx, gy, gz = N/A: custom gjn_dict, per dimension:' + ''.join(
                f'\n        g{label} = {g / kHz:.5f} kHz' for label, g in self.gjn_dict.items()
            )
        else:
            g_str = (
                f'\n    gx = {self.toy_gx / kHz:.5f} kHz'
                f'\n    gy = {self.toy_gy / kHz:.5f} kHz'
                f'\n    gz = {self.toy_gz / kHz:.5f} kHz'
            )
        return (
            'toy_params = {'
            f'\n    Ω_model = {self.Ω_model}'
            f'{self.Ω_model_description}'
            f'\n'
            f'\n'
            f'\n    ρ = {self.toy_ρ:.1f} kg/m³'
            f'\n    r = {self.toy_r / nm:.1f} nm'
            f'\n    m = {", ".join(f"{m:.5e}" for m in np.atleast_1d(self.toy_m))} kg'
            f'\n'
            f'\n    P = {self.toy_P / mbar:.1e} mbar'
            f'\n    T = {self.toy_T:.1f} K'
            f'\n    〈v〉 = {self.toy_vth:.1f} m/s'
            f'\n'
            f'{Γ_str}'
            f'\n'
            f'{g_str}'
            f'\n'
            f'\n    gxy = {self.toy_gxy / kHz:.5f} kHz'
            f'\n    gxz = {self.toy_gxz / kHz:.5f} kHz'
            f'\n    gyz = {self.toy_gyz / kHz:.5f} kHz'
            f'\n'
            '\n}'
        )

    @property
    def toy_params_info(self):
        """
        Prints information on the toy parameters
        """
        print(self.toy_params_info_str)

    ################################################################################################
    # COLLECTIVE PROPERTIES
    # ----------------------------------------------------------------------------------------------
    @cached_property
    def g_RMS(self):
        """
        Root-mean-square of all the dimensions' light-mech coupling rates
        [2π·Hz]
        """
        return np.sqrt(
            np.sum([dim.g**2 for dim in self.dimensions.values()]) / self.num_dimensions
        )

    ################################################################################################
    # SETUP FUNCTIONS
    # ----------------------------------------------------------------------------------------------
    @property
    def uses_static_shifts(self):
        """
        True if the dimensions' frequencies include static shifts (static_cavity_shifts or
        interactions), i.e. Dimension.Ω is `static_shifted_Ωj` rather than the tweezer's
        """
        return bool(self.static_cavity_shifts or getattr(self, 'interactions', None))

    def build_mechanical_coupling_matrix(self):
        """
        The direct mechanical couplings between the dimensions, as one matrix

        Entry [j, k] is the rate gjk at which dimension k drives dimension j, in levisim's g
        convention: the term -gjk·qj·qk of H/ħ (qj = bj + bj†), so that ::

            dbj/dt ∋ +i·gjk·qk,   dbj†/dt ∋ -i·gjk·qk

        Both axes are ordered as `self.labels`. The matrix is real and need not be symmetric (a
        non-reciprocal coupling has gjk ≠ gkj; it must come with quantum noise, see
        `_warn_if_noise_is_missing`). It is what the drift matrix, the hybridisation functions and the
        analytic methods read their mechanical couplings from.

        Built from the Dimensions, it holds the couplings between the axes of one bead (gxy, gxz
        and gyz, from the coherent-scattering expansion or the toy parameters toy_gxy, toy_gxz,
        toy_gyz) and zeros elsewhere: with two axes per trap only gxy is used, with three all of
        them, with one none.

        Direct couplings between any two dimensions, including those of different beads, are added:

            - physical parameters with `intra_trap_couplings` (default True): the off-diagonal
              stiffness of each trap's combined fields, K_jk of `Trap.intra_trap_coupling_stiffness`
              (zero for a plain tweezer trap; not zero for e.g. a tweezer plus a harmonic or
              magnetic field whose principal axes are rotated from the tweezer's), between the
              modelled axes of its particle, as g_jk = -K_jk·x_zpf,j·x_zpf,k / ħ (below), with the
              dimensions' zero-point fluctuations

            - physical parameters with `interactions`: every off-diagonal entry of the interactions'
              stiffness blocks K[n, m] (setup_interactions) between modelled axes, as ::

                  g_jk = -K_jk·x_zpf,j·x_zpf,k / ħ

              which is the conversion of a static stiffness term (`hessian_to_coupling_rate`): the
              force F_j = -K_jk·x_k on a dimension with x = x_zpf·(b + b†) gives
              dbj/dt ∋ i·F_j·x_zpf,j/ħ = +i·g_jk·qk. A non-reciprocal interaction (K_jk ≠ K_kj)
              gives g_jk ≠ g_kj. The zero-point fluctuations are at the shifted frequencies.
            - toy parameters: toy_params['g_direct'] = {('z1', 'z2'): (g_12, g_21), ...} sets entry
              [z1, z2] (the rate at which z2 drives z1) to g_12 and entry [z2, z1] to g_21; a single
              number g instead of the pair means g_12 = g_21 = g. Each pair is given once. The values
              are added to any intra-bead coupling of the same pair.

        [2π·Hz]
        """
        couplings = np.zeros((self.num_dimensions, self.num_dimensions))
        dims = [self.dimensions[label] for label in self.labels]
        for jj, dim_j in enumerate(dims):
            for kk, dim_k in enumerate(dims):
                if jj == kk or dim_j.trap_index != dim_k.trap_index:
                    continue
                if is_libration_axis(dim_j.axis) or is_libration_axis(dim_k.axis):
                    # librations: from the static stiffness of setup_librations
                    couplings[jj, kk] = self.librational_coupling_rate(dim_j, dim_k)
                    continue
                axes = ''.join(sorted(dim_j.axis + dim_k.axis))
                couplings[jj, kk] = getattr(dim_j, f'g{axes}')

        if not self.toy_params and getattr(self, 'intra_trap_couplings', False):
            # the off-diagonal stiffness of each trap's own fields (Trap.intra_trap_coupling_stiffness),
            # converted at the dimensions' zero-point fluctuations like the interactions below
            axis_index = {'x': 0, 'y': 1, 'z': 2}
            for jj, dim_j in enumerate(dims):
                for kk, dim_k in enumerate(dims):
                    if (jj == kk or dim_j.trap_index != dim_k.trap_index
                            or dim_j.axis not in axis_index or dim_k.axis not in axis_index):
                        continue
                    K_jk = dim_j.trap.intra_trap_coupling_stiffness[axis_index[dim_j.axis], axis_index[dim_k.axis]]
                    if K_jk != 0:
                        couplings[jj, kk] += hessian_to_coupling_rate(K_jk, dim_j.zpf, dim_k.zpf)

        if self.toy_params and self.toy_params.get('g_direct'):
            for pair, rates in self.toy_params['g_direct'].items():
                label_j, label_k = pair
                if (label_k, label_j) in self.toy_params['g_direct'] and label_j != label_k:
                    raise ValueError(f"toy_params['g_direct'] has the pair {pair!r} in both orders; give it once, as"
                                     f" {{({label_j!r}, {label_k!r}): (g_{label_j}{label_k}, g_{label_k}{label_j})}}")
                unknown = [label for label in pair if label not in self.label_to_index]
                if unknown or label_j == label_k:
                    msg = f"toy_params['g_direct'] key {pair!r} must be two different dimension labels of {self.labels}"
                    logger.error(msg)
                    raise ValueError(msg)
                g_jk, g_kj = (rates, rates) if np.ndim(rates) == 0 else rates
                jj, kk = self.label_to_index[label_j], self.label_to_index[label_k]
                couplings[jj, kk] += g_jk
                couplings[kk, jj] += g_kj

        if getattr(self, 'interactions', None):
            axis_index = {'x': 0, 'y': 1, 'z': 2}
            for jj, dim_j in enumerate(dims):
                for kk, dim_k in enumerate(dims):
                    if jj == kk or dim_j.axis not in axis_index or dim_k.axis not in axis_index:
                        # (the interactions exert no torques: librations are not coupled by them)
                        continue
                    K_jk = self.interaction_stiffness_blocks[
                        dim_j.trap_index - 1, dim_k.trap_index - 1, axis_index[dim_j.axis], axis_index[dim_k.axis]
                    ]
                    if K_jk != 0:
                        couplings[jj, kk] += hessian_to_coupling_rate(K_jk, dim_j.zpf, dim_k.zpf)
        return couplings

    def setup_levitated_physics(self, **kwargs):
        """
        Setup the physics of many beads levitated in tweezer traps

        By default the tweezers and beads are the built-in lists below, cut to the first `num_traps`:
        1064 nm tweezers at θ = 45° with phases φn = 0°, 90°, 20°, 30°, ..., 80° and slightly different
        waists, and beads (default `Bead` material) of radius 60.1, 60.2, ..., 60.9 nm, all at the
        node. Each list can be replaced through `MultiTrap` keyword arguments:

            - tweezers: list of `Tweezer` instances, one per trap (None for a trap whose `trap_kwargs`
              give its `fields`)
            - beads: list of `Bead` instances, one per trap
            - trap_kwargs: list of dicts of extra `Trap` keyword arguments, one per trap, e.g.
              `override_Ω_dict` = {'x': Ωx, ...} for the measured frequencies of some axes of that
              trap (the others keep their calculated ones), or `cavity_drive_tweezer`
              and `cavity_drive_field_ratio` for a bead that scatters into the cavity the light of
              another tweezer than the one trapping it (e.g. a bead in a 976 nm trap, which the
              cavity does not resonate with, scattering the out-of-focus field ζ·E0 of a 1064 nm
              tweezer; see `Trap.cavity_drive_field`). The coherent-scattering couplings then use
              that tweezer's wavelength, polarisation angle θ and Rayleigh range, the cavity
              frequency follows the cavity-drive tweezers, and light of another wavelength than the
              trapping tweezer's adds its photon recoil. Further elements go into `extra_fields`; the
              electrode noise of a `PaulTrap` and the friction of an `EddyCurrentDamping` are baths of
              the motions, next to the gas (`Dimension.bath_phonons`). Feedback damping (Γ_fbx, ...)
              and the directed noise β are left out, with a LevisimWarning if they are given.
              `fields` lists all the elements of the trap instead, without a built-in tweezer: with no
              light among them (a Paul or magnetic trap) it needs a `cavity_drive_tweezer`, the light
              that the bead scatters into the cavity
            - trap_positions: list of laboratory-frame positions (X, Y, Z) [m] of the traps (default
              all at the origin; or `position` in each trap's `trap_kwargs`). Only the
              `interactions` use them; the cavity coupling still uses each bead's Φ, and a LevisimWarning
              is issued if the positions along the cavity axis disagree with the Φs
            - interactions: list of `levisim.physics.interactions.Interaction` (Coulomb,
              NewtonianGravity, Casimir, ...) between the particles; see `setup_interactions`
            - interaction_frequency_shifts: add each particle's own block of the interactions'
              stiffness to the frequencies levisim computes (default True; measured frequencies
              given through override_Ω_dict already contain it and are not shifted), 'all' to add
              it to those too, False to add it to none
            - φn_dict: {n: φn} tweezer phases [rad] for any of the traps n = 1, ..., num_traps; they
              replace the phase of that trap's tweezer (given or built-in; that of its
              `cavity_drive_tweezer` if it has no other light, whose φ is not used otherwise). The
              `Tweezer` instances passed in are not modified: a trap whose phase is replaced gets a
              copy of its tweezer.
            - photon_recoil: add the photon-recoil heating of each bead to the bath of each of its
              dimensions (default True with physical parameters; see the PHOTON RECOIL HEATING
              block of `__init__`)

        If `num_traps` is not given, it is the length of the first of these lists that is given.
        """
        tweezers = kwargs.get('tweezers')
        beads = kwargs.get('beads')
        trap_kwargs = kwargs.get('trap_kwargs')
        trap_positions = kwargs.get('trap_positions')
        φn_overrides = kwargs.get('φn_dict')

        def check_length(name, items):
            if items is not None and len(items) != self.num_traps:
                msg = f'{name} has {len(items)} entries but num_traps = {self.num_traps}: give one per trap'
                logger.error(msg)
                raise ValueError(msg)

        check_length('tweezers', tweezers)
        check_length('beads', beads)
        check_length('trap_kwargs', trap_kwargs)
        check_length('trap_positions', trap_positions)

        # the traps given by all their `fields`, which have no built-in tweezer
        given_by_fields = [n for n, extra in enumerate(trap_kwargs or [], start=1) if 'fields' in extra]
        if tweezers is not None:
            twice = [n for n in given_by_fields if tweezers[n - 1] is not None]
            if twice:
                msg = f'tweezers and trap_kwargs[...][\'fields\'] both describe traps {twice}: give None in tweezers for them'
                logger.error(msg)
                raise ValueError(msg)

        if tweezers is None:
            # roughly 42 degrees
            θtw = 0.731991
            θtw = 45*degrees
            builtin_tweezers = [
                Tweezer(θ=θtw),
                Tweezer(wx0=950*nm, wy0=1050*nm, θ=θtw, φ=90*degrees),
                Tweezer(wx0=975*nm, wy0=1025*nm, θ=θtw, φ=20*degrees),
                Tweezer(wx0=965*nm, wy0=1015*nm, θ=θtw, φ=30*degrees),
                Tweezer(wx0=940*nm, wy0=1020*nm, θ=θtw, φ=40*degrees),
                Tweezer(wx0=930*nm, wy0=1010*nm, θ=θtw, φ=50*degrees),
                Tweezer(wx0=915*nm, wy0=1055*nm, θ=θtw, φ=60*degrees),
                Tweezer(wx0=925*nm, wy0=1045*nm, θ=θtw, φ=70*degrees),
                Tweezer(wx0=935*nm, wy0=1035*nm, θ=θtw, φ=80*degrees),
            ]
            if self.num_traps > len(builtin_tweezers):
                msg = (
                    f'there are {len(builtin_tweezers)} built-in tweezers but num_traps = {self.num_traps}:'
                    ' pass tweezers=[...] (one Tweezer per trap)'
                )
                logger.error(msg)
                raise ValueError(msg)
            tweezers = [None if n + 1 in given_by_fields else tweezer for n, tweezer in enumerate(builtin_tweezers[:self.num_traps])]
        else:
            tweezers = list(tweezers)
            missing = [n for n, tweezer in enumerate(tweezers, start=1) if tweezer is None and n not in given_by_fields]
            if missing:
                msg = f"tweezers has None for traps {missing}, whose trap_kwargs give no 'fields'"
                logger.error(msg)
                raise ValueError(msg)

        if φn_overrides:
            unknown = sorted(set(φn_overrides) - set(range(1, self.num_traps + 1)))
            if unknown:
                msg = f'φn_dict has trap indices {unknown} outside 1, ..., num_traps = {self.num_traps}'
                logger.error(msg)
                raise ValueError(msg)
            for n, φn in φn_overrides.items():
                if tweezers[n - 1] is None:
                    continue        # set below, once the trap is built
                tweezer = copy(tweezers[n - 1])
                tweezer.φ = float(φn)
                tweezers[n - 1] = tweezer
            logger.debug(
                'Tweezer phases replaced by φn_dict: {}',
                {n: f'{φn / degrees:.3f}°' for n, φn in φn_overrides.items()},
            )
        # NOTE: all mech-mech, and z-light couplings are 0 at the node
        # for the mech-mech couplings:
        # x-y couplings depend on A0
        # x-z and y-z couplings on P0
        # A0, and P0 depend on the static light field
        # the static light field sums each trap's 'drive' energy into the cavity
        # each of these cavity drive energies goes as cos(Φ), due to the linearised potential V_CS
        # z-light couplings also go with cos(Φ), due to the linearised potential V_CS
        if beads is None:
            Φbead = node
            builtin_beads = [
                Bead(r=60.1*nm, Φ=Φbead),
                Bead(r=60.2*nm, Φ=Φbead),
                Bead(r=60.3*nm, Φ=Φbead),
                Bead(r=60.4*nm, Φ=Φbead),
                Bead(r=60.5*nm, Φ=Φbead),
                Bead(r=60.6*nm, Φ=Φbead),
                Bead(r=60.7*nm, Φ=Φbead),
                Bead(r=60.8*nm, Φ=Φbead),
                Bead(r=60.9*nm, Φ=Φbead),
            ]
            if self.num_traps > len(builtin_beads):
                msg = (
                    f'there are {len(builtin_beads)} built-in beads but num_traps = {self.num_traps}:'
                    ' pass beads=[...] (one Bead per trap)'
                )
                logger.error(msg)
                raise ValueError(msg)
            beads = builtin_beads[:self.num_traps]
        self.beads = list(beads)

        if trap_kwargs is None:
            trap_kwargs = [{} for _ in range(self.num_traps)]
        if trap_positions is not None:
            clashes = [n + 1 for n, extra in enumerate(trap_kwargs) if 'position' in extra]
            if clashes:
                msg = f'trap_positions and trap_kwargs both give a position for traps {clashes}: give one'
                logger.error(msg)
                raise ValueError(msg)
            trap_kwargs = [{**extra, 'position': position} for extra, position in zip(trap_kwargs, trap_positions)]

        # each particle/trap/tweezer has its own physics!
        self.traps = [
            Trap(
                **({} if tweezer is None else {'tweezer': tweezer}),
                bead=self.beads[_],
                gas=self.gas,
                trap_index=_ + 1,
                **trap_kwargs[_],
            )
            for _, tweezer in enumerate(tweezers)
        ]
        for n in given_by_fields:
            trap = self.traps[n - 1]
            if n in (φn_overrides or {}):
                light = 'tweezer' if trap.has_optical_field else 'cavity_drive_tweezer'
                tweezer = copy(trap.tweezer if trap.has_optical_field else trap.drive_tweezer)
                tweezer.φ = float(φn_overrides[n])
                # the elements passed in stay as they are: setting trap.tweezer also changes the light of a recoil
                trap.fields = [copy(element) if isinstance(element, PhotonRecoil) else element for element in trap.fields]
                setattr(trap, light, tweezer)
            tweezers[n - 1] = trap.tweezer if trap.has_optical_field else None
        self.tweezers = tweezers
        self.φn_dict = {trap.trap_index: trap._drive_phase for trap in self.traps}

    def _cavity_kwargs_with_tweezer_frequency(self, cavity_kwargs):
        """
        The cavity keyword arguments, with `ωtw` set to the first cavity-drive tweezer's frequency
        unless given

        The cavity-drive tweezer of a trap is its own tweezer unless `trap_kwargs` gives it a
        `cavity_drive_tweezer` (see `Trap.drive_tweezer`). The cavity mode is driven by the light the
        beads scatter from these tweezers, so its optical
        frequency (ω = ωtw - Δ, hence k and the field per photon E0 in every coupling) must be the
        tweezers'. `Cavity` alone defaults to `Tweezer().ω` (1064 nm), which used to apply even to
        a MultiTrap of 1550 nm tweezers. One drive frequency is assumed for all traps, so a LevisimWarning
        is issued if the tweezers have different wavelengths, or if an explicit `ωtw` differs from
        all of them by more than 1 ppm (multi-tone detunings shift it by only ~1e-9).
        """
        # the light each bead scatters into the cavity: its trapping tweezer's, unless a trap was
        # given a cavity_drive_tweezer (e.g. a bead held by 976 nm light that scatters 1064 nm light)
        drive_tweezers = [trap.drive_tweezer for trap in self.traps]
        tweezer_ωs = np.array([tweezer.ω for tweezer in drive_tweezers])
        tweezer_λs_nm = ', '.join(f'{tweezer.λ / nm:.6g}' for tweezer in drive_tweezers)
        if not np.allclose(tweezer_ωs, tweezer_ωs[0], rtol=1e-12, atol=0):
            source = "cavity_kwargs['ωtw']" if 'ωtw' in cavity_kwargs else 'the first tweezer frequency'
            λ_cavity_nm = 2 * π * speed_of_light / cavity_kwargs.get('ωtw', tweezer_ωs[0]) / nm
            warnings.warn(
                f'The cavity-drive tweezers have different wavelengths (λ = {tweezer_λs_nm} nm), but the model has'
                f' one cavity drive frequency: the cavity uses ωtw = {source} (λ = {λ_cavity_nm:.6g} nm) for every'
                ' trap. A tweezer far from any cavity resonance scatters nothing into the mode; give that'
                ' trap the cavity_drive_tweezer whose light it does scatter (Trap keyword arguments)',
                LevisimWarning, stacklevel=user_stacklevel(),
            )
        if 'ωtw' in cavity_kwargs:
            ωtw = cavity_kwargs['ωtw']
            if np.all(np.abs(tweezer_ωs / ωtw - 1) > 1e-6):
                warnings.warn(
                    f"cavity_kwargs['ωtw'] (λ = {2 * π * speed_of_light / ωtw / nm:.6g} nm) differs from every tweezer"
                    f' frequency (λ = {tweezer_λs_nm} nm): the cavity field and the couplings use the ωtw given',
                    LevisimWarning, stacklevel=user_stacklevel(),
                )
            return cavity_kwargs
        return {**cavity_kwargs, 'ωtw': tweezer_ωs[0]}

    def setup_linearised_coherent_scattering_physics(self, **kwargs):
        """
        Setup the linearised properties of tweezers levitating beads
        which are all coherently scattering into the same cavity

        Linearisation splits the optical degrees of freedom into 2 parts ::

            α ≡ a dominant, static, complex valued part
            a ≡ a small, dynamic, operator valued part

            a → α + a
            a† → α* + a†
            A → A0 + (a† + a)
            P → P0 + i(a† - a)

            α = 1/2 (A0 + iP0)
            α* = 1/2 (A0 - iP0)

        To derive α (the mean static cavity photon field), consider the full Hamiltonian ::

            H ≡ H_free + H_int
            H_free ≡ -ħΔ·a†a

        NOTE: *all* tweezers are now included in a multi-particle setup! ::

            Ed --> Etot = Ed1 + Ed2 + ... = ∑ Ed
            H_int ≡ ∑ V_CS = Σ -Ed·sin(θ)[cos(Φ)·(...)...]·(A ...)
            V_CS(0) = -Ed·sin(θ)·cos(Φ).A

        Heisenberg's EoMs + dissipation ::

            da/dt = i[H/ħ, a] - (κ/2)a
            da/dt = (iΔ - κ/2)a + ∑ i[V_CS/ħ, a]

        Static part exists at origin ::

            dα/dt = 0 = (iΔ - κ/2)α +  ∑ i[V_CS(0)/ħ, a]
            i[V_CS(0)/ħ, a] = -iωd·sin(θ)·cos(Φ)·[A, a] = +iωd·sin(θ)·cos(Φ), since [A, a] = -1
            dα/dt = 0 = (iΔ - κ/2)α + ∑ iωd·sin(θ)·cos(Φ)
            α = -∑ iωd·sin(θ)·cos(Φ) / (iΔ - κ/2)
            α = +∑ ωd·sin(θ)·cos(Φ) · [(-Δ + iκ/2) / (Δ² + (κ/2)²]

        With `static_cavity_phases` (the default) each bead's drive carries its tweezer phase, as
        the linear couplings G = g·e^{iφn} do (an = a·e^{-iφn}), so the static field in the frame of
        the cavity mode is ::

            α = ∑ ωd·sin(θ)·cos(Φn)·e^{iφn} · (-Δ + iκ/2) / (Δ² + (κ/2)²)

        and bead n sees it in the frame of its own tweezer, αn = α·e^{-iφn}
        (`static_bead_frame_amplitudes`), which is what its cotrapping shifts and its couplings gxy
        (∝ Re αn), gxz and gyz (∝ Im αn) use, exactly as in the nonlinear cavity model. αn is summed
        directly from the phase differences φm - φn, so that with equal phases (or one bead) every
        bead-frame number is bit-identical to the sum without phases; the cavity-frame α
        (`cavity.A0`, `cavity.P0`) is rotated by the common phase. static_cavity_phases=False sums
        the drives without phases (levisim <= 0.1.1), which agrees with the nonlinear model at the
        node or with equal phases only.

        With `cavity_dispersive_coupling` (the default) the beads also pull the cavity frequency
        through the cavity's own standing-wave potential, ``-α_pol·E0²·|α|²·cos²(k·d·r + Φn)``, by
        δn·cos²Φn with δn = α_pol·E0²/ħ (δn/2π ≈ 3.4 kHz for a 60 nm bead in the default cavity, so a
        pull of 1.7 kHz at Φ = π/4): Δ → Δ + Σ δn·cos²Φn
        (`Cavity.dispersive_shift`) in the static field above and in the drift matrix. It vanishes
        at the node.
        """

        effective = self.cavity_effective_polarisability
        for trap in self.traps:
            # Cavity drive energy for a particular bead in a particular tweezer trap
            # [J]
            # (the field the bead scatters is its trapping tweezer's focal field E0 by default, or
            # cavity_drive_field_ratio × E0 of another tweezer: see Trap.cavity_drive_field)
            trap.Ed = 0.5 * drive_polarisability(trap, effective) * trap.cavity_drive_field * self.cavity.E0
            # Cavity drive frequency for a particular bead in a particular tweezer trap
            # [2π·Hz]
            trap.ωd = trap.Ed / ħ

        drives = [trap.ωd * np.sin(trap.drive_tweezer.θ) * np.cos(trap.bead.Φ) for trap in self.traps]
        # ∑ ωd·sin(θ)·cos(Φ)
        self.ωd_total = sum(drives)
        self.Ed_total = ħ * self.ωd_total

        # the beads' pull of the cavity frequency, Σ δn·cos²Φn (cavity_dispersive_coupling)
        # [2π·Hz]
        self.cavity.dispersive_shift = 0.0
        if self.cavity_dispersive_coupling:
            self.cavity.dispersive_shift = float(sum(
                cavity_mode_polarisability(trap, effective) * self.cavity.E0**2 / ħ * np.cos(trap.bead.Φ)**2
                for trap in self.traps
            ))
        Δ_eff = self.cavity.Δ_eff

        def static_amplitude(total_drive):
            # (αR, αI) of total_drive·(-Δ + iκ/2)/(Δ² + (κ/2)²), in the order of operations of
            # levisim <= 0.1.1 for a real total drive
            denominator = Δ_eff**2 + (self.cavity.κ/2)**2
            if np.iscomplexobj(total_drive):
                # real and imaginary parts divided separately (a complex division by a real number
                # is not exact in NumPy)
                real, imag = total_drive.real / denominator, total_drive.imag / denominator
                return (
                    real * (-Δ_eff) - imag * (self.cavity.κ/2),
                    real * (self.cavity.κ/2) + imag * (-Δ_eff),
                )
            prefactor = total_drive / denominator
            return prefactor * (-Δ_eff), prefactor * (self.cavity.κ/2)

        sign = self.tweezer_phase_sign_convention
        if self.static_cavity_phases:
            φs = [sign * trap._drive_phase for trap in self.traps]
            cavity_frame_drive = sum(c * np.exp(1j * φ) for c, φ in zip(drives, φs))
            self.static_bead_frame_amplitudes = {}
            for trap, φn in zip(self.traps, φs):
                αR_n, αI_n = static_amplitude(sum(c * np.exp(1j * (φm - φn)) for c, φm in zip(drives, φs)))
                self.static_bead_frame_amplitudes[trap.trap_index] = complex(αR_n, αI_n)
            αR, αI = static_amplitude(cavity_frame_drive)
        else:
            αR, αI = static_amplitude(self.ωd_total)
            self.static_bead_frame_amplitudes = {trap.trap_index: complex(αR, αI) for trap in self.traps}

        if self.equilibrium_linearisation:
            # MultiTrap.from_nonlinear_equilibrium: the static field and the pull of the cavity at the
            # true equilibrium of the nonlinear model
            α_eq = complex(self.equilibrium_linearisation['α'])
            αR, αI = α_eq.real, α_eq.imag
            self.cavity.dispersive_shift = float(self.equilibrium_linearisation['dispersive_shift'])
            self.static_bead_frame_amplitudes = {
                trap.trap_index: α_eq * np.exp(-1j * sign * trap._drive_phase) for trap in self.traps
            }

        # Real part of the static part of the photon annihilation operator (cavity frame)
        # [·]
        self.cavity.αR = αR

        # Imaginary part of the static part of the photon annihilation operator (cavity frame)
        # [·]
        self.cavity.αI = αI

        # Static part of the amplitude quadrature
        # A0 = α* + α = 2αR
        # [·]
        self.cavity.A0 = 2 * self.cavity.αR

        # Static part of the phase quadrature
        # P0 = i(α* - α) = 2αI
        # [·]
        self.cavity.P0 = 2 * self.cavity.αI

    def _check_trap_positions_against_cavity_phases(self, tolerance=1e-3):
        """
        Issues a LevisimWarning if the trap positions along the cavity axis disagree with the beads' Φ

        A bead displaced by r from another sits at the standing-wave phase Φ + k·d·r, with
        d = (sin θ, cos θ, 0) the cavity axis in the tweezer frame (`static_cavity_hessian`) and k the
        cavity wavenumber, so ::

            Φn - Φ1 ≡ k·d·(Xn - X1)   (mod 2π)

        Only relative phases are checked, since the absolute position of the standing wave is not
        modelled. `Bead.Φ` stays authoritative for the cavity coupling. Nothing is checked when all
        traps are at the same position (the default), or when the cavity-drive tweezers have
        different polarisation angles θ (no single cavity axis).
        """
        positions = np.array([trap.position for trap in self.traps])
        if self.num_traps < 2 or not np.any(positions != positions[0]):
            return
        θs = np.array([trap.drive_tweezer.θ for trap in self.traps])
        if not np.all(θs == θs[0]):
            logger.debug('Trap positions not checked against the beads\' Φ: the cavity-drive tweezers have different θ')
            return
        d = np.array([np.sin(θs[0]), np.cos(θs[0]), 0.0])
        k = self.cavity.k
        mismatches = []
        for trap in self.traps[1:]:
            expected = k * d @ (trap.position - self.traps[0].position)
            actual = trap.bead.Φ - self.traps[0].bead.Φ
            difference = np.angle(np.exp(1j * (actual - expected)))
            if abs(difference) > tolerance:
                mismatches.append(f'trap {trap.trap_index}: ΔΦ = {actual:.4f} rad, k·d·ΔX = {expected:.4f} rad')
        if mismatches:
            warnings.warn(
                f"{self}: the trap positions along the cavity axis disagree with the beads' standing-wave phases"
                f' Φ (relative to trap 1, mod 2π): {"; ".join(mismatches)}. The cavity coupling uses Φ; the positions'
                ' are used only by the interactions', LevisimWarning, stacklevel=user_stacklevel(),
            )

    def _warn_about_kicks(self):
        """Issues a LevisimWarning if a trap holds kicks, which have no place in the steady state"""
        kicked = [str(trap.trap_index) for trap in self.traps if trap.kicks]
        if kicked:
            warnings.warn(
                f"{self}: the kicks of trap {', '.join(kicked)} act only in simulate(model='nonlinear'): the"
                ' spectra, the covariances and the linear simulation describe the system without them',
                LevisimWarning, stacklevel=user_stacklevel(),
            )

    def _warn_about_linearisation_points(self):
        """
        Issues a LevisimWarning if a trap is linearised away from its centre (`Trap.linearisation_point`):
        its stiffness and its recoil heating are taken there, the light that its bead scatters into the
        cavity, the static cavity field and the pull of the cavity at the trap centre. At the equilibrium
        of the nonlinear model all of them are taken at the particle, and without light in the cavity
        there is nothing to take
        """
        if self.equilibrium_linearisation or not any(trap.ωd * np.sin(trap.drive_tweezer.θ) for trap in self.traps):
            return
        moved = [trap for trap in self.traps if trap.drive_tweezer.k * np.linalg.norm(trap.linearisation_point) > 0.01]
        if moved:
            points = ', '.join(
                f'{np.array2string(trap.linearisation_point / nm, precision=4)} nm in trap {trap.trap_index}' for trap in moved
            )
            warnings.warn(
                f'{self}: linearisation_point = {points}: the trap frequencies are those at this point, but the couplings to'
                ' the cavity and its static field are those of a bead at the trap centre.'
                ' MultiTrap.from_nonlinear_equilibrium takes all of them where the particles rest',
                LevisimWarning, stacklevel=user_stacklevel(),
            )

    def _warn_about_feedback(self, trap_kwargs):
        """
        Issues a LevisimWarning if `trap_kwargs` asks for feedback damping or for a directed force noise β,
        which are no thermal baths and which the linear theory leaves out (as it does the default values of
        the `Trap` shorthand, Γ_fbx, Γ_fby = 2.1, 2.5 kHz and β = √2, made for `FreeSpaceSimulation`)
        """
        ignored = []
        for n, given in enumerate(trap_kwargs or [], start=1):
            elements = [*given.get('fields', ()), *given.get('extra_fields', ())]
            rates = [given.get(name, 0.0) for name in ('Γ_fbx', 'Γ_fby', 'Γ_fbz')]
            rates += [rate for element in elements if isinstance(element, Feedback) for rate in element.damping_rates()]
            if any(rates):
                ignored.append(f'the feedback damping of trap {n}')
            if given.get('β'):
                ignored.append(f'the directed force noise β of trap {n}')
        if ignored:
            warnings.warn(
                f"{self} leaves out {' and '.join(ignored)}: its spectra, covariances and decoherence budget have the"
                " baths of the gas, the trap's other elements and the photon recoil alone. FreeSpaceSimulation has"
                " both, simulate(model='nonlinear', feedback=True) the damping",
                LevisimWarning, stacklevel=user_stacklevel(),
            )

    def setup_interactions(self):
        """
        Setup the direct interactions between the particles (`interactions=[...]`)

        Every interaction is linearised at the laboratory-frame positions of the particles,
        `trap.position + trap.linearisation_point` (`self.interaction_positions`), which are taken as
        their equilibrium positions. The sum of the stiffness blocks, K[n, m] = -∂F_n/∂r_m [N/m],
        is kept in `self.interaction_stiffness_blocks` (num_traps, num_traps, 3, 3):

            - the diagonal blocks K[n, n] add to the static stiffness of trap n, which shifts its
              frequencies, Ωjn² = Ωjn,tw² + Kjj/m (with the static cavity stiffness, if any; see
              `setup_static_cavity_shifts`), and every zero-point fluctuation follows the shifted Ω
            - every other entry becomes a direct coupling rate in `mechanical_coupling_matrix`,
              g_jk = -K_jk·x_zpf,j·x_zpf,k/ħ (see `build_mechanical_coupling_matrix`)

        The static forces of the interactions at those positions are in
        `self.interaction_static_forces` [N]; they are NOT used to move the particles (put the
        traps at the equilibrium positions instead), but the displacement each would cause in its
        trap alone, F/(m·Ω²) per axis, is logged.
        """
        N = self.num_traps
        self.interaction_positions = np.array([trap.position + trap.linearisation_point for trap in self.traps])
        self.interaction_stiffness_blocks = np.zeros((N, N, 3, 3))
        self.interaction_static_forces = np.zeros((N, 3))
        if not self.interactions:
            return
        particles = [trap.bead for trap in self.traps]
        self.interactions = [_attach_traps(_, self.traps, self.tweezer_phase_sign_convention) for _ in self.interactions]
        for interaction in self.interactions:
            self.interaction_stiffness_blocks += interaction.stiffness_blocks(self.interaction_positions, particles)
            self.interaction_static_forces += interaction.forces(self.interaction_positions, particles, 0.0)

        def displacements():
            texts = []
            for trap, F in zip(self.traps, self.interaction_static_forces):
                # nan along an axis that the trap does not hold
                K = np.array([trap.bead.m * trap.Ωj[axis]**2 for axis in 'xyz'])
                δ = np.where(K > 0, F, np.nan) / np.where(K > 0, K, 1.0)
                texts.append(f'trap {trap.trap_index}: {np.array2string(δ / nm, precision=4)} nm')
            return ', '.join(texts)

        logger.opt(lazy=True).debug(
            '{}: interactions {} linearised at the trap positions; static displacements F/(m·Ω²) they would'
            ' cause: {}', lambda: self, lambda: self.interactions, displacements,
        )

    def setup_static_cavity_shifts(self):
        """
        Setup the static stiffness that the static cavity field adds to each bead's trap

        The linearisation of `setup_linearised_coherent_scattering_physics` keeps, at second order
        in the bead displacement, only the off-diagonal terms of the coherent-scattering potential
        (gxy ∝ A0, gxz and gyz ∝ P0). The same expansion has diagonal terms ∝ A0·cos Φ, and the
        bead also sits in the cavity's own standing-wave intensity ``-α_pol·E0²·|α|²·cos²(k·d·r + Φ)``,
        whose curvature ``∝ |α|²·cos 2Φ`` adds diagonal terms and an x-y term along the cavity axis
        d = (sin θ, cos θ, 0). These are the 3 × 3 Hessians K of
        `levisim.physics.coherent_scattering.static_cavity_hessian` [N/m], one per trap, kept in
        `self.static_cavity_hessians`. With `static_cavity_shifts=True` (the default with physical
        parameters) each dimension's frequency becomes ::

            Ωjn = Ωjn,tw·√(1 + Kjj/(m·Ωjn,tw²))      (Ωjn,tw = Trap.Ωj, the tweezer's)

        and Kxy adds -Kxy·x_zpf·y_zpf/ħ to gxy. Each bead uses the static field in the frame of its
        own tweezer (`static_bead_frame_amplitudes`), and with `cavity_envelope` (the default) K
        includes the curvature of the cavity mode's transverse envelope (waist `Cavity.waist`). An axis
        with a measured frequency (named in the `override_Ω_dict` of its trap) keeps that frequency,
        since it already contains every static stiffness (the couplings are still added); the other
        axes of the same trap are shifted. The shifted Ωjn is used self-consistently: it is
        Dimension.Ω (the mechanical susceptibilities), it sets the zero-point fluctuation (so
        every coupling g, gxy, gxz, gyz is rescaled by √(Ωtw/Ω) per dimension), the thermal and
        recoil phonon occupations and the cooling estimates. Both terms vanish when the static
        cavity field is zero, i.e. when every bead is at a node, and the frequencies are then
        bit-identical to those without shifts. `static_cavity_shifts=False` reproduces the
        couplings and frequencies of levisim ≤ 0.1.0.

        With `interactions`, each trap's own block of the interactions' stiffness
        (`setup_interactions`) is added to K before the frequencies are shifted, whether or not
        static_cavity_shifts is on; `static_cavity_hessians` keeps the cavity part alone. Like the
        cavity part (since levisim 1.0), it is NOT added to the frequencies given in override_Ω_dict,
        which are taken as measured with the interaction present; MultiTrap(
        interaction_frequency_shifts='all') adds it to them as well (taking them as the trap's own
        frequencies, as levisim <= 0.1.1 did), and interaction_frequency_shifts=False adds it to no
        frequency. The couplings between the particles are added in every case. The frequencies
        without the cavity part are kept in `self.Ωj_without_cavity_field` (`Dimension.static_cavity_shift`).

        A trap with one `PaulTrap` among its fields (a hybrid Paul-optical trap) takes, with
        `paul_exact_frequencies=True` (the default), the exact (Floquet) secular frequencies of the
        hybrid trap instead of Ωjn,tw·√(1 + Kjj/(m·Ωjn,tw²)): the diagonal stiffness of all its other
        elements, the static cavity Hessian and its own block of the interactions are folded into the
        Mathieu a_j (`PaulTrap.mathieu_parameters`), and Ωjn = β_j·Ω_rf/2 with β_j the characteristic
        exponent from the Floquet monodromy (`mathieu_characteristic_exponent`). The lowest-order
        secular stiffness of `Trap.Ωj` underestimates the Floquet frequency of a Paul trap alone (a = 0)
        by 0.8% at ``|q|`` = 0.2, 1.8% at ``|q|`` = 0.3 and 3.3% at ``|q|`` = 0.4; in a hybrid trap, where the rf
        part of Ωjn² is 1/(1 - a) times the pseudopotential's, it is too low for a < 1 (the other
        elements hold the particle below Ω_rf/2) and too high for a > 1. The frequencies of such traps
        without the static terms are kept in `self.paul_floquet_Ωj` [2π·Hz], and the trap indices in
        `self.floquet_paul_traps`. An axis given in override_Ω_dict keeps that frequency; a trap with
        more than one PaulTrap (whose rf drives need not be commensurate) keeps the stiffness formula,
        with a LevisimWarning.

        Raises ValueError if a modelled dimension is not held by its trap (Ωtw = 0 or nan), statically
        unstable (Ωtw² + K/m ≤ 0), or outside every Mathieu stability region (Floquet-unstable) with exact
        Paul-trap frequencies.
        """
        kc = self.cavity.k if self.cavity_wavenumber else None
        cavity_waist = self.cavity.waist if self.cavity_envelope else None
        modelled_axes = ''.join(axis for axis in self.axes_per_trap if axis in 'xyz')
        self.static_cavity_hessians = {}
        self.static_shifted_Ωj = {}
        self.Ωj_without_cavity_field = {}
        self.paul_floquet_Ωj = {}
        self.floquet_paul_traps = set()
        for trap in self.traps:
            n = trap.trap_index
            m = trap.bead.m
            if self.static_cavity_shifts:
                K = static_cavity_hessian(
                    trap, self.cavity.E0, self.static_bead_frame_amplitudes[n], kc=kc, cavity_waist=cavity_waist,
                    effective_polarisability=self.cavity_effective_polarisability,
                )
            else:
                K = np.zeros((3, 3))
            self.static_cavity_hessians[n] = K
            # the particle's own block of the interactions' stiffness (setup_interactions)
            K_interaction = np.zeros((3, 3))
            if self.interactions and self.interaction_frequency_shifts:
                K_interaction = self.interaction_stiffness_blocks[n - 1, n - 1]
            # NOTE: the frequencies given in override_Ω_dict are measured ones, which already contain
            # every static stiffness (the cavity field's and the interactions'), so neither is added
            # again to these axes (the couplings, e.g. the x-y coupling of the cavity's dispersive
            # potential and the pair couplings, still are), except the interactions' with
            # interaction_frequency_shifts='all'
            measured = trap.override_Ω_dict or {}
            paul = self._floquet_paul_trap(trap)
            shifted, without_cavity = {}, {}
            if paul is not None:
                shifted, without_cavity = self._paul_floquet_frequencies(trap, paul, K, K_interaction, modelled_axes)
            for ii, axis in enumerate('xyz'):
                if axis in shifted:
                    continue
                Ω_tw = trap.Ωj[axis]
                if axis in modelled_axes and not Ω_tw > 0:
                    msg = (f'trap {n} does not hold its particle along {axis} (Ω{axis}{n} = {Ω_tw:.4g} rad/s), so {axis}{n} cannot'
                           ' be a MultiTrap dimension: leave this axis out (Cartesian_axes_per_trap), or add an'
                           ' element that confines it')
                    logger.error(msg)
                    raise ValueError(msg)
                K_cavity = 0.0 if axis in measured else K[ii, ii]
                K_own = K_interaction[ii, ii] if axis not in measured or self.interaction_frequency_shifts == 'all' else 0.0
                without_cavity[axis] = _shifted_frequency(Ω_tw, K_own, m)
                shifted[axis] = _shifted_frequency(Ω_tw, K_cavity + K_own, m)
                if axis in modelled_axes and np.isnan(shifted[axis]):
                    if self.equilibrium_linearisation is None:
                        relative = (K_cavity + K_own) / (m * Ω_tw**2)
                        msg = (
                            f'the static cavity field and interactions make {axis}{n} statically unstable: Ω{axis}{n},tw/2π ='
                            f' {Ω_tw / kHz:.4g} kHz and the static stiffness K/m = {relative:.4g}·Ω² at the trap centre gives'
                            ' Ω² ≤ 0. If the particles rest elsewhere, MultiTrap.from_nonlinear_equilibrium linearises there;'
                            ' static_cavity_shifts=False leaves the static cavity shifts out'
                        )
                        logger.error(msg)
                        raise ValueError(msg)
                    # from_nonlinear_equilibrium: only a unit for the quadratures of the nonlinear model
                    shifted[axis] = Ω_tw
            if self.equilibrium_linearisation:
                # MultiTrap.from_nonlinear_equilibrium: √(K_jj/m) of the stiffness at the equilibrium
                shifted = dict(self.equilibrium_linearisation['Ω'][n])
            self.static_shifted_Ωj[n] = shifted
            self.Ωj_without_cavity_field[n] = without_cavity
        if self.static_cavity_shifts:
            logger.debug(
                'Static cavity shifts of {}: {}', self,
                ', '.join(
                    f'δΩ{axis}{n}/2π = {(self.static_shifted_Ωj[n][axis] - Ωj[axis]) / kHz:+.4g} kHz'
                    for n, Ωj in self.Ωj_without_cavity_field.items() for axis in modelled_axes
                ),
            )

    def _floquet_paul_trap(self, trap):
        """
        The `PaulTrap` whose exact (Floquet) hybrid frequencies this trap takes (see
        `setup_static_cavity_shifts`), or None: with paul_exact_frequencies off, x, y and z all given in
        override_Ω_dict, no Paul trap, or more than one (with a LevisimWarning)
        """
        if not self.paul_exact_frequencies or set('xyz') <= set(trap.override_Ω_dict or {}):
            return None
        from levisim.physics.fields.electric import PaulTrap
        paul_traps = trap.fields_of_type(PaulTrap)
        if len(paul_traps) > 1:
            warnings.warn(
                f'{self}: trap {trap.trap_index} has {len(paul_traps)} PaulTraps; their exact (Floquet) frequencies'
                ' are not computed, the lowest-order secular stiffness is used', LevisimWarning, stacklevel=user_stacklevel(),
            )
            return None
        return paul_traps[0] if paul_traps else None

    def _paul_floquet_frequencies(self, trap, paul, K_cavity, K_interaction, modelled_axes):
        """
        Exact (Floquet) secular frequencies {'x': Ωx, 'y': Ωy, 'z': Ωz} of a hybrid trap, with and without
        the static cavity field, for the axes that its override_Ω_dict does not name: the diagonal stiffness
        of the trap's other elements, of the static cavity field (K_cavity) and of the interactions
        (K_interaction) folded into the Mathieu a_j of `paul`; also records those without the cavity and
        interaction terms in `self.paul_floquet_Ωj`
        [2π·Hz], [2π·Hz]
        """
        n = trap.trap_index
        axes = {axis: ii for ii, axis in enumerate('xyz') if axis not in (trap.override_Ω_dict or {})}
        K_others = sum(
            (K_element for element, K_element in trap.stiffness_contributions if element is not paul),
            np.zeros((3, 3)),
        )
        K_static = np.diag(K_others) + np.diag(K_cavity) + np.diag(K_interaction)
        bare, without_cavity, exact = (
            paul.secular_frequencies(trap.bead, 'exact', extra_stiffness=K)
            for K in (np.diag(K_others), np.diag(K_others) + np.diag(K_interaction), K_static)
        )
        self.paul_floquet_Ωj[n] = {axis: float(bare[ii]) for axis, ii in axes.items()}
        for axis, ii in axes.items():
            if axis in modelled_axes and not np.isfinite(exact[ii]):
                a, q = paul.mathieu_parameters(trap.bead, extra_stiffness=K_static)
                msg = (
                    f'{axis}{n} of the hybrid Paul trap is outside the Mathieu stability regions'
                    f' (a = {a[ii]:.4g}, q = {q[ii]:.4g}), so it has no secular frequency'
                    ' (paul_exact_frequencies=False gives the lowest-order stiffness instead)'
                )
                logger.error(msg)
                raise ValueError(msg)
        self.floquet_paul_traps.add(n)
        logger.debug(
            '{}: exact (Floquet) secular frequencies of the hybrid Paul trap {}: {} (lowest-order: {})', self, n,
            ', '.join(f'Ω{axis}/2π = {exact[ii] / kHz:.6g} kHz' for axis, ii in axes.items()),
            ', '.join(f'{trap.Ωj[axis] / kHz:.6g} kHz' for axis in axes),
        )
        return tuple({axis: float(Ω[ii]) for axis, ii in axes.items()} for Ω in (exact, without_cavity))

    def setup_librations(self):
        """
        Setup the librational dimensions 'α', 'β', 'γ' (small rotations about the lab x, y, z axes)
        of each particle about its orientation `particle.orientation`, when they are modelled
        (`Cartesian_axes_per_trap` a tuple of axis names that includes them)

        For each trap n this computes, from the trap's elements (`Trap.torque_stiffness_tensor`:
        the tweezer's alignment torque, electric and magnetic torques) and from the coherent-
        scattering and cavity terms of `levisim.physics.coherent_scattering.librational_expansion`:

            - `libration_stiffness[n]`: the 3×3 torque stiffness K_θθ [N·m/rad] = the elements'
              + the off-diagonal coherent-scattering terms (always, like gxy) + the diagonal
              coherent-scattering terms and the cavity term (with static_cavity_shifts, like the
              translational static shifts)
            - `librational_Ω[n]`: {'α': Ωα, ...} = √(K_jj/I_jj) with I the lab-frame inertia
              (`Trap.Ij`); `override_Ω_dict` entries 'α', 'β', 'γ' are used as they are
            - `rotranslational_stiffness[n]`: the 3×3 translation-libration block K_rθ [N/rad]
              (coherent scattering always, the cavity term with static_cavity_shifts)
            - `librational_light_couplings[n]`: c_j with G_j = c_j·θ_zpf,j

        The linear model takes the lab-frame inertia and rotational gas damping to be diagonal (the
        particle's principal axes along the lab axes, or a sphere); otherwise their diagonals are
        used, with a LevisimWarning. A static torque at the orientation (from the elements or the
        static cavity field) means that the orientation is not an equilibrium; it is warned about with
        the angle abs(τ_j)/K_jj it would cause.

        Raises ValueError if a modelled libration has K_jj ≤ 0 (a free or unstable rotation, e.g.
        the rotation 'β' about the polarisation of a linearly polarised tweezer).
        """
        self.libration_stiffness = {}
        self.librational_Ω = {}
        self.rotranslational_stiffness = {}
        self.librational_light_couplings = {}
        self.librational_static_torques = {}
        self.librational_dispersive_couplings = {}
        if not self.librational_axes:
            return
        for trap in self.traps:
            n = trap.trap_index
            expansion = librational_expansion(
                trap, self.cavity.E0, self.static_bead_frame_amplitudes[n], kc=self.cavity.k if self.cavity_wavenumber else None,
                effective_polarisability=self.cavity_effective_polarisability,
            )
            K_CS = expansion['K_θθ_CS']
            K = np.array(trap.torque_stiffness_tensor, dtype=float)
            K = K + (K_CS - np.diag(np.diag(K_CS)))
            K_rθ = np.array(expansion['K_rθ_CS'], dtype=float)
            torque = np.array(trap.static_torque, dtype=float)
            if self.static_cavity_shifts:
                K = K + np.diag(np.diag(K_CS)) + expansion['K_θθ_cav']
                K_rθ = K_rθ + expansion['K_rθ_cav']
                torque = torque + expansion['torque']
            self.libration_stiffness[n] = K
            self.rotranslational_stiffness[n] = K_rθ
            self.librational_light_couplings[n] = expansion['light']
            self.librational_dispersive_couplings[n] = expansion['light_cav']
            self.librational_static_torques[n] = torque

            inertia = np.asarray(trap.bead.lab_inertia_tensor, dtype=float)
            damping = trap.Γrot_tensor
            for name, tensor in (('inertia', inertia), ('rotational gas damping', damping)):
                off = tensor - np.diag(np.diag(tensor))
                if np.max(np.abs(off)) > 1e-9 * np.max(np.abs(tensor)):
                    warnings.warn(
                        f'{self}: the lab-frame {name} tensor of particle {n} is not diagonal (its principal axes are'
                        ' not along x, y, z); the librational dimensions use its diagonal', LevisimWarning, stacklevel=user_stacklevel(),
                    )
            frequencies = {}
            for axis in ('α', 'β', 'γ'):
                j = LIBRATION_AXIS_INDEX[axis]
                if trap.override_Ω_dict and axis in trap.override_Ω_dict:
                    frequencies[axis] = trap.override_Ω_dict[axis]
                    continue
                if K[j, j] > 0:
                    frequencies[axis] = float(np.sqrt(K[j, j] / trap.Ij[axis]))
                    continue
                frequencies[axis] = np.nan
                if axis in self.librational_axes:
                    msg = (
                        f'libration {axis}{n} has no restoring torque (K = {K[j, j]:.4g} N·m/rad): it is a free or'
                        ' unstable rotation and cannot be a MultiTrap dimension (for a linearly polarised tweezer the'
                        " rotation 'β' about the polarisation is free; use an elliptical polarisation or leave it out)"
                    )
                    logger.error(msg)
                    raise ValueError(msg)
            self.librational_Ω[n] = frequencies
            for axis in self.librational_axes:
                j = LIBRATION_AXIS_INDEX[axis]
                if torque[j] != 0 and K[j, j] > 0 and abs(torque[j]) / K[j, j] > 1e-6:
                    warnings.warn(
                        f'{self}: static torque τ{axis} = {torque[j]:.4g} N·m on particle {n} at its orientation, which'
                        f' would turn it by {torque[j] / K[j, j]:.4g} rad; the librations are linearised about the'
                        ' given orientation', LevisimWarning, stacklevel=user_stacklevel(),
                    )
        logger.debug(
            'Librations of {}: {}', self,
            ', '.join(
                f'Ω{axis}{n}/2π = {self.librational_Ω[n][axis] / kHz:.4g} kHz'
                for n in self.librational_Ω for axis in self.librational_axes
            ),
        )

    def dropped_axis_couplings(self):
        """
        The couplings of the Cartesian axes that this MultiTrap leaves out (`Cartesian_axes_per_trap`)
        to the light and to the modelled axes, as {label: (abs(G), max abs(g))}
        [2π·Hz]

        abs(G) is the light-mechanical coupling the axis would have (the coherent-scattering coupling
        g_j·e^{iΦ_CS}, plus the dispersive coupling with cavity_dispersive_coupling) and max abs(g)
        the largest direct coupling to a modelled axis: of the same particle (from the coherent-scattering
        Hessian, the static cavity stiffness, the off-diagonal stiffness of the trap's fields and the
        interactions) or of another one (from the interactions). Both have the zero-point fluctuation of
        the axis at its (shifted) frequency; nan if the static forces do not hold the particle along the
        axis. Off the node z couples to the phase quadrature (g_z ∝ cos Φ) and to x and y (g_xz,
        g_yz ∝ P0·sin Φ), so a 2-axis model drops a light-coupled axis. Physical parameters only (empty
        for toy parameters).
        """
        couplings = {}
        if self.toy_params:
            return couplings
        if self.equilibrium_linearisation:
            return dict(self.equilibrium_linearisation['dropped_axis_couplings'])
        modelled = [axis for axis in self.axes_per_trap if axis in ('x', 'y', 'z')]
        dropped = [axis for axis in 'xyz' if axis not in modelled]
        if not dropped:
            return couplings
        kc_wanted = self.cavity.k if self.cavity_wavenumber else None
        ᾱ = complex(self.cavity.αR, self.cavity.αI)
        effective = self.cavity_effective_polarisability
        sign = self.tweezer_phase_sign_convention
        Ω = np.array([[self.static_shifted_Ωj[trap.trap_index][axis] for axis in 'xyz'] for trap in self.traps])
        m = np.array([[trap.bead.m] for trap in self.traps])
        held = Ω > 0
        zpfs = np.where(held, np.sqrt(ħ / 2 / (m * np.where(held, Ω, 1.0))), np.nan)
        # the stiffness -∂F_na/∂r_mb between the axes a, b of the particles n, m
        stiffness = np.array(self.interaction_stiffness_blocks, dtype=float)
        for trap in self.traps:
            n = trap.trap_index
            drive = trap.drive_tweezer
            θ, Φ = drive.θ, trap.bead.Φ
            s_, c_ = np.sin(θ), np.cos(θ)
            k = drive.k if kc_wanted is None else kc_wanted
            kz = drive.k - 1 / drive.zR
            d = np.array([s_, c_, 0.0])
            αn = self.static_bead_frame_amplitudes[n]
            A0, P0 = 2 * αn.real, 2 * αn.imag
            Ed = trap.Ed
            # the coherent-scattering couplings: ∇D in the cavity frame (with e^{i·sign·φn} to match ᾱ)
            # and the off-diagonal Hessian
            phase_factor = np.exp(1j * sign * trap._drive_phase)
            grad_D = s_ * (-k * np.sin(Φ) * d + np.array([0.0, 0.0, 1j * kz * np.cos(Φ)]))
            K = np.zeros((3, 3))
            K[0, 1] = Ed * s_ * A0 * k**2 * s_ * c_ * np.cos(Φ)
            K[0, 2] = Ed * s_ * P0 * k * kz * s_ * np.sin(Φ)
            K[1, 2] = Ed * s_ * P0 * k * kz * c_ * np.sin(Φ)
            K = K + K.T + self.static_cavity_hessians[n]
            if self.intra_trap_couplings:
                K = K + trap.intra_trap_coupling_stiffness
            stiffness[n - 1, n - 1] += K
            δ = cavity_mode_polarisability(trap, effective) * self.cavity.E0**2 / ħ if self.cavity_dispersive_coupling else 0.0
            zpf = zpfs[n - 1]
            for axis in dropped:
                a = 'xyz'.index(axis)
                G = abs(trap.ωd * grad_D[a] * phase_factor * zpf[a] - δ * k * np.sin(2 * Φ) * d[a] * zpf[a] * ᾱ)
                # each way, since a pair force need not be reciprocal
                g = max((
                    abs(hessian_to_coupling_rate(K_ab, zpf[a], zpfs[other, b]))
                    for other in range(self.num_traps) for b in map('xyz'.index, modelled)
                    for K_ab in (stiffness[n - 1, other, a, b], stiffness[other, n - 1, b, a])
                ), default=0.0)
                couplings[f'{axis}{n}'] = (float(G), float(g))
        return couplings

    def warn_about_dropped_light_coupled_axes(self, threshold=1e-3):
        """
        Issues a LevisimWarning if a Cartesian axis that this MultiTrap leaves out couples to the light by more
        than `threshold` × the largest light-mechanical coupling abs(G) of the modelled dimensions, if it couples
        directly to a modelled axis by more than `threshold` × their largest coupling of either kind
        (`dropped_axis_couplings`), or if the particle is not held along it: its dynamics, which can change
        the stability and the spectra, are then missing. E.g. off the node, or with two charges side by
        side at an angle to the axes, a 2 × 2 system can be stable with two axes per particle and unstable
        with three. MultiTrap(dropped_axis_warning=False) silences it.
        """
        self.dropped_light_coupled_axes = ()
        scale = max((abs(dim.G) for dim in self.dimensions.values()), default=0.0)
        largest = max(scale, np.abs(self.mechanical_coupling_matrix).max())

        def matters(label, G, g):
            # a direct coupling below 1e-6 of the frequency is the rounding error of a numerical stiffness
            Ω = self.static_shifted_Ωj[int(label[1:])][label[0]]
            # (not <= also holds for the nan of an axis along which the static forces do not hold the particle)
            return not G <= threshold * scale or not g <= max(threshold * largest, 1e-6 * Ω)

        coupled = {label: values for label, values in self.dropped_axis_couplings().items() if matters(label, *values)}
        if coupled:
            details = ', '.join(
                f'{label}: |G|/2π = {G / kHz:.4g} kHz, max |g|/2π = {g / kHz:.4g} kHz' if np.isfinite(G) else
                f'{label}: the static forces at the trap centre do not hold the particle'
                for label, (G, g) in coupled.items()
            )
            warnings.warn(
                f'{self}: the axes {", ".join(coupled)} are left out (Cartesian_axes_per_trap ='
                f' {self.Cartesian_axes_per_trap}) but couple to the light or to the modelled axes ({details};'
                f' largest modelled |G|/2π = {scale / kHz:.4g} kHz): their dynamics are missing, which can change the'
                ' stability and the spectra. Model them, or pass dropped_axis_warning=False to silence this',
                LevisimWarning, stacklevel=user_stacklevel(),
            )
        self.dropped_light_coupled_axes = tuple(coupled)

    def librational_coupling_rate(self, dim_j, dim_k):
        """
        The direct coupling rate g_jk (`mechanical_coupling_matrix` convention) between two
        dimensions of the same particle of which at least one is a libration, from the static
        stiffness: -K_jk·zpf_j·zpf_k/ħ with K from `libration_stiffness` (two librations) or
        `rotranslational_stiffness` (a translation and a libration)
        [2π·Hz]
        """
        n = dim_j.trap_index
        a, b = dim_j.axis, dim_k.axis
        if is_libration_axis(a) and is_libration_axis(b):
            K_jk = self.libration_stiffness[n][LIBRATION_AXIS_INDEX[a], LIBRATION_AXIS_INDEX[b]]
        elif is_libration_axis(b):
            K_jk = self.rotranslational_stiffness[n]['xyz'.index(a), LIBRATION_AXIS_INDEX[b]]
        else:
            K_jk = self.rotranslational_stiffness[n]['xyz'.index(b), LIBRATION_AXIS_INDEX[a]]
        if K_jk == 0:
            return 0.0
        return hessian_to_coupling_rate(K_jk, dim_j.zpf, dim_k.zpf)

    # every toy_params key that setup_toy_parameters reads, besides those of the chosen ΩModel kind
    TOY_PARAMETER_KEYS = frozenset({
        'Ω_model', 'Ωz_to_Ωx_multiplier',
        'P', 'T', 'm', 'r', 'ρ', 'vth', 'use_Γ_formula', 'Γ_formula', 'toy_Γ', 'Γjn_dict',
        'n_bath_dict', 'toy_n_bath', 'Γ_heating_dict',
        'toy_gx', 'toy_gy', 'toy_gz', 'toy_gxy', 'toy_gxz', 'toy_gyz', 'gjn_dict', 'coupling_phase_offset_dict',
        'φ_odd_n', 'φ_even_n', 'φn_dict', 'g_direct',
    })

    def warn_about_unknown_toy_parameters(self, params):
        """
        Issues a LevisimWarning naming any toy_params key that nothing reads

        Unknown keys used to be ignored silently, so a renamed or misspelt key (e.g. 'φ2' for
        'φ_even_n', 'gs' for 'gjn_dict', or 'Ω_gap' with the 'pairs' model) changed the physics
        without any message. Parameters of an ΩModel kind other than the chosen one count as
        unknown, since they have no effect.
        """
        known = set(self.TOY_PARAMETER_KEYS) | set(ΩModel.KINDS[self.Ω_model_object.kind])
        unknown = sorted(set(params) - known)
        if unknown:
            warnings.warn(
                f'toy_params keys {unknown} are not used by MultiTrap (Ω_model {self.Ω_model_object.kind!r}) and have'
                ' no effect; check for renamed or misspelt keys', LevisimWarning, stacklevel=user_stacklevel(),
            )
        return unknown

    def check_toy_labels(self, params):
        """
        Raises ValueError if a per-dimension dict of toy_params names a dimension that this system does
        not have, e.g. 'x_1' for 'x1'. Not for 'gjn_dict', which has to name every dimension anyway: the
        presets of `levisim.multiphysics.utils.shelf` carry the couplings of a larger system.
        """
        for name in ('toy_Ωjn_dict', 'Γjn_dict', 'n_bath_dict', 'Γ_heating_dict', 'coupling_phase_offset_dict'):
            unknown = [label for label in params.get(name) or {} if label not in self.label_to_index]
            if unknown:
                raise ValueError(f'toy_params[{name!r}] names {unknown}, but the dimensions are {self.labels}')

    def setup_toy_parameters(self, **params):
        """
        Setup 'toy' parameters to insert into the model directly, without need to calculate them
        with underlying physics
        """
        # __________________________________________________________________________________________
        # MECHANICAL FREQUENCIES

        # the type of model determines how the x or x,y frequencies are set
        # see ΩModel (levisim.multiphysics.multitrap.omega_model)
        self.Ω_model_object = ΩModel.from_toy_params(params)
        self.Ω_model = self.Ω_model_object.kind
        self.warn_about_unknown_toy_parameters(params)
        self.check_toy_labels({**params, **self.Ω_model_object.params})
        logger.debug('Setting up toy parameters with {!r}', self.Ω_model_object)
        # the model's parameters stay available as attributes, e.g. self.Ω_first for 'pairs'
        for name, value in self.Ω_model_object.params.items():
            setattr(self, name, value)
        self.Ωjn_dict = self.Ω_model_object.frequencies(self.labels)
        self.Ω_model_description = self.Ω_model_object.description

        if 'z' in self.axes_per_trap:
            # allow for custom z frequencies, but if not provided, then always do a factor of x freqs
            if self.Ω_model != 'custom':
                self.Ωz_to_Ωx_multiplier = params.get('Ωz_to_Ωx_multiplier', 10)
                for ii in range(self.num_traps):
                    n = ii + 1
                    xn, zn = f'x{n}', f'z{n}'
                    self.Ωjn_dict[zn] = self.Ωjn_dict[xn] / self.Ωz_to_Ωx_multiplier
                self.Ω_model_description += f'\n    Ωz_to_Ωx_multiplier = {self.Ωz_to_Ωx_multiplier:.1f}'

        not_positive = [label for label, Ω in self.Ωjn_dict.items() if not Ω > 0]
        if not_positive:
            raise ValueError(
                f'Ω_model {self.Ω_model!r} gives a frequency of zero or below for {", ".join(not_positive)}'
                f' (Ω{not_positive[0]}/2π = {self.Ωjn_dict[not_positive[0]] / kHz:.4g} kHz); change {list(self.Ω_model_object.params)}'
            )

        if 'x' in self.axes_per_trap:
            Ωxs = np.array([self.Ωjn_dict[label] for label in self.labels if label[0] == 'x'])
            self.Ω_model_description += f'\n    all Ωx = {np.array2string(Ωxs / kHz, precision=2, separator=", ")} kHz'

        if 'y' in self.axes_per_trap:
            Ωys = np.array([self.Ωjn_dict[label] for label in self.labels if label[0] == 'y'])
            self.Ω_model_description += f'\n    all Ωy = {np.array2string(Ωys / kHz, precision=2, separator=", ")} kHz'

        if 'z' in self.axes_per_trap:
            Ωzs = np.array([self.Ωjn_dict[label] for label in self.labels if label[0] == 'z'])
            self.Ω_model_description += f'\n    all Ωz = {np.array2string(Ωzs / kHz, precision=2, separator=", ")} kHz'


        # __________________________________________________________________________________________
        # BEAD
        self.toy_ρ = params.get('ρ', 2200*kg/metre**3)
        self.toy_r = params.get('r', 75*nm)
        # one mass for all beads, or a list with the mass of each
        self.toy_m = params.get('m', self.toy_ρ * (4/3) * π * self.toy_r**3)
        one_mass = np.ndim(self.toy_m) == 0
        if not one_mass and np.shape(self.toy_m) != (self.num_traps,):
            raise ValueError(f"toy_params['m'] must be one mass, or a list of {self.num_traps} (one per bead), got {self.toy_m!r}")

        # __________________________________________________________________________________________
        # THERMAL BATH
        self.toy_P = params.get('P', self.gas.P)
        self.toy_T = params.get('T', self.gas.T)
        if 'vth' in params:
            self.toy_vth = params['vth']
        elif 'T' in params and self.toy_T != self.gas.T:
            self.toy_vth = np.sqrt(8 * kB * self.toy_T / (π * self.gas.m))
        else:
            self.toy_vth = self.gas.vth

        # define damping rate either with formula or directly.
        # Auto-infer use_Γ_formula=False when explicit toy_Γ or Γjn_dict is passed without an
        # explicit use_Γ_formula flag (eliminating the silent-ignore footgun).
        explicit_Γ = ('toy_Γ' in params) or ('Γjn_dict' in params)
        if 'use_Γ_formula' in params:
            self.use_Γ_formula = bool(params['use_Γ_formula'])
            if self.use_Γ_formula and explicit_Γ:
                warnings.warn(
                    'toy_params has use_Γ_formula=True together with toy_Γ/Γjn_dict; '
                    'the formula overrides the explicit damping rates (pass use_Γ_formula=False or omit it)',
                    LevisimWarning, stacklevel=user_stacklevel(),
                )
        else:
            self.use_Γ_formula = not explicit_Γ
        if self.use_Γ_formula and not one_mass:
            raise ValueError("the damping formulas are for equal beads: with a list of masses in toy_params['m'], give"
                             " the damping rates as 'toy_Γ' or 'Γjn_dict'")

        if self.use_Γ_formula:

            self.toy_Γ_formula_from_Antonio_paper = (1 + π/8) * self.gas.m * self.toy_vth * self.toy_P / (kB * self.toy_T) / (self.toy_ρ * self.toy_r)
            self.toy_Γ_formula_from_Tania_paper = 15 * self.toy_P * self.toy_r**2 / (self.toy_m * self.toy_vth)
            self.toy_Γ_formula_from_Tania_fortran = 16 * self.toy_P / π / self.toy_vth / self.toy_ρ / self.toy_r

            # default to the Epstein formula matching Trap.Γth; keep the Fortran formula opt-in
            self.toy_Γ_formula_name = params.get('Γ_formula', 'epstein')
            formulas = {
                'epstein': self.toy_Γ_formula_from_Antonio_paper,
                'fortran': self.toy_Γ_formula_from_Tania_fortran,
                'tania': self.toy_Γ_formula_from_Tania_paper,
            }
            if self.toy_Γ_formula_name not in formulas:
                raise ValueError(
                    f"Unknown Γ_formula={self.toy_Γ_formula_name!r}; expected one of {sorted(formulas)}"
                )
            self.toy_Γ_formula = formulas[self.toy_Γ_formula_name]

            self.Γjn_dict = {label: self.toy_Γ_formula for label in self.labels}

        # or define damping rate directly
        else:
            self.toy_Γ = params.get('toy_Γ', 1e-5*Hz)
            Γjn_dict = {label: self.toy_Γ for label in self.labels}
            self.Γjn_dict = params.get('Γjn_dict', Γjn_dict)

        # Direct bath occupation override (`n_bath_dict` / `toy_n_bath`) and extra heating rate
        # (`Γ_heating_dict` in phonons/s, matching `recoil_heating_rate_dict`)
        if 'n_bath_dict' in params and 'toy_n_bath' in params:
            raise ValueError("Pass either toy_params['n_bath_dict'] or toy_params['toy_n_bath'], not both")
        if 'n_bath_dict' in params:
            raw_nb = params['n_bath_dict']
            self.toy_n_bath_dict = {label: float(raw_nb[label]) for label in self.labels if label in raw_nb}
        elif 'toy_n_bath' in params:
            val_nb = float(params['toy_n_bath'])
            self.toy_n_bath_dict = {label: val_nb for label in self.labels}
        else:
            self.toy_n_bath_dict = None

        if 'Γ_heating_dict' in params:
            raw_gh = params['Γ_heating_dict']
            self.extra_heating_rate_dict = {label: float(raw_gh.get(label, 0.0)) for label in self.labels}
        else:
            self.extra_heating_rate_dict = {}

        # __________________________________________________________________________________________
        # LINEAR COUPLINGS
        # NOTE: if a custom gjn_dict is given, toy_gx/gy/gz are not used and toy_params_info_str
        # prints the per-dimension couplings instead of these
        self.custom_gjn_dict = 'gjn_dict' in params
        self.toy_gx = params.get('toy_gx', 0*kHz)
        self.toy_gy = params.get('toy_gy', 0*kHz)
        self.toy_gz = params.get('toy_gz', 0*kHz)

        # assuming each bead is at the node, z and mech-mech are zero
        gjn_dict = {}
        for label in self.labels:
            if 'x' in label:
                gjn_dict[label] = self.toy_gx
            if 'y' in label:
                gjn_dict[label] = self.toy_gy
            if 'z' in label:
                gjn_dict[label] = self.toy_gz
        self.gjn_dict = params.get('gjn_dict', gjn_dict)

        self.toy_gxy = params.get('toy_gxy', 0*kHz)
        self.toy_gxz = params.get('toy_gxz', 0*kHz)
        self.toy_gyz = params.get('toy_gyz', 0*kHz)

        # __________________________________________________________________________________________
        # TWEEZER PHASES
        φ_odd_n = params.get('φ_odd_n', 0*degrees)
        φ_even_n = params.get('φ_even_n', 0*degrees)
        φn_dict = {}
        for label in self.labels:
            j, n = label[0], int(label[1:])
            if n % 2:
                φn_dict[n] = φ_odd_n
            else:
                φn_dict[n] = φ_even_n
        self.φn_dict = params.get('φn_dict', φn_dict)
        without_phase = [n for n in range(1, self.num_traps + 1) if n not in self.φn_dict]
        if without_phase:
            raise ValueError(f"toy_params['φn_dict'] has no phase for the traps {without_phase} of 1 to {self.num_traps}")

        # __________________________________________________________________________________________
        # DIMENSION DEFINITIONS
        # the phase of each coupling beyond that of its tweezer (see Dimension.coupling_phase_offset)
        phase_offsets = params.get('coupling_phase_offset_dict', {})
        self.dimensions = {}
        for _ in range(self.num_dimensions):
            label = self.labels[_]
            j, n = label[0], int(label[1:])
            self.dimensions[label] = Dimension(
                self,
                label,
                φ=self.φn_dict[n],
                coupling_phase_offset=phase_offsets.get(label, 0.0),

                T=self.toy_T,
                m=self.toy_m if one_mass else self.toy_m[n - 1],

                Ω=self.Ωjn_dict[label],
                Γ=self.Γjn_dict[label],

                g=self.gjn_dict[label],

                gxy=self.toy_gxy,
                gxz=self.toy_gxz,
                gyz=self.toy_gyz,
            )

    ################################################################################################
    # METHOD DISPATCH (the light and the positions call each other across the mixins)
    # ----------------------------------------------------------------------------------------------
    def _require_rotating_wave_bath(self, method):
        """
        Raises NotImplementedError if the system has a Brownian bath and `method` is one of 4-7, whose
        positions and light are derived for the rotating-wave bath. The functions of these methods that
        put the noise of the bath in check as well, with their name for `method`.
        """
        if self.brownian_bath and not getattr(method, 'is_linear_amplifier_model', False):
            name = method if isinstance(method, str) else repr(method)
            msg = (f'{name} assumes the rotating-wave bath; with brownian_bath=True use a Linear Amplifier Model'
                   ' method (LINEAR_AMPLIFIER_MODEL, HYBRID_LINEAR_AMPLIFIER_MODEL, TNT_LINEAR_AMPLIFIER_MODEL)')
            logger.error(msg)
            raise NotImplementedError(msg)

    def light_noise_vectors(self, method, ω):
        """
        The noise vectors for the annihilation and creation operators of photons
        in the shared light mode inside the cavity
        a(ω), a†(ω)

        Dispatches to `linear_amplifier_light_noise_vectors` (LINEAR_AMPLIFIER_MODEL),
        `analytic_inside_cavity_light_noise_vectors` (ANALYTIC_INSIDE_CAVITY),
        `analytic_cavity_output_light_noise_vectors` (ANALYTIC_CAVITY_OUTPUT), and otherwise
        `light_noise_vectors_from_positions`.
        """
        self._require_rotating_wave_bath(method)
        if method == QuantumLinearTheoryMethod.LINEAR_AMPLIFIER_MODEL:
            return self.linear_amplifier_light_noise_vectors(ω)

        if method == QuantumLinearTheoryMethod.ANALYTIC_INSIDE_CAVITY:
            return self.analytic_inside_cavity_light_noise_vectors(ω)

        if method == QuantumLinearTheoryMethod.ANALYTIC_CAVITY_OUTPUT:
            return self.analytic_cavity_output_light_noise_vectors(ω)

        # NOTE: remaining possible methods are
        #   QuantumLinearTheoryMethod.HYBRID_LINEAR_AMPLIFIER_MODEL
        #   QuantumLinearTheoryMethod.NUMERICAL_HYBRIDISATION
        #   QuantumLinearTheoryMethod.POWER_SERIES_HYBRIDISATION
        return self.light_noise_vectors_from_positions(method, ω)

    def light_noise_vectors_from_positions(self, method, ω):
        """
        The intracavity light noise vectors a(ω), a†(ω) from the hybridised positions ::

            a(ω)  = χC(ω)  [ i ∑ Gjn·qjn(ω) + √κ·a_in]
            a†(ω) = χC*(-ω)[-i ∑ Gjn*·qjn(ω) + √κ·a_in†]

        (the creation operator couples through the conjugate Gjn*, since qjn is Hermitian), used
        by the methods that solve for the positions first: HYBRID_LINEAR_AMPLIFIER_MODEL,
        NUMERICAL_HYBRIDISATION and POWER_SERIES_HYBRIDISATION.
        """
        # where ∑Gjn·qjn(ω) is the phase-dependent light coupling multiplied by the position operator
        # where each qjn(ω) is a noise vector entry in the hybridised_positions column vector
        χC, χC_star = self.cavity.χC(ω), np.conjugate(self.cavity.χC(-ω))
        hybrid_positions = self.hybridised_positions(method, ω)

        if self.num_dimensions == 1:
            # using @ doesn't work for single value @ 1D arrays
            a_hat = χC * 1j * self.G_array * hybrid_positions
            a_dag = χC_star * -1j * np.conjugate(self.G_array) * hybrid_positions
            # result of using * is (1, num_operators) shaped array, so flatten it
            a_hat, a_dag = a_hat.flatten(), a_dag.flatten()
        else:
            a_hat = χC * 1j * self.G_array @ hybrid_positions
            a_dag = χC_star * -1j * np.conjugate(self.G_array) @ hybrid_positions

        κ = self.cavity.κ
        # adds cavity-filtered noise contribution
        # χC(ω) (√κ·a_in)
        a_hat[0] += χC * np.sqrt(κ)
        # χC*(-ω) (√κ·a_in†)
        a_dag[1] += χC_star * np.sqrt(κ)

        return a_hat, a_dag

    def output_light_noise_vectors(self, method, ω):
        """
        The noise vectors for the annihilation and creation operators of photons leaving the cavity
        accounted for via input-output theory ::

            a_out(ω)  = -√κ·a(ω)  + a_in(ω)
            a_out†(ω) = -√κ·a†(ω) + a_in†(ω)

        This is the output of a single port carrying all of κ; the spectra of a cavity with several
        ports (`Cavity.κ_ports`) are converted to the detected port by `at_detected_port`.
        ANALYTIC_CAVITY_OUTPUT has its own closed form (`analytic_output_light_noise_vectors`);
        every other method applies the relations above to `light_noise_vectors`.
        """
        self._require_rotating_wave_bath(method)
        if method == QuantumLinearTheoryMethod.ANALYTIC_CAVITY_OUTPUT:
            return self.analytic_output_light_noise_vectors(ω)

        a_hat, a_dag = self.light_noise_vectors(method, ω)
        κ = self.cavity.κ
        a_out_hat = -np.sqrt(κ) * a_hat
        a_out_dag = -np.sqrt(κ) * a_dag
        a_out_hat[0] = a_out_hat[0] + 1
        a_out_dag[1] = a_out_dag[1] + 1
        return a_out_hat, a_out_dag

    def hybridised_positions(self, method, ω):
        """
        Column vector of the solutions to the QLT equations of motion for each dimension's position
        Each entry in the column vector is a noise vector

        Dispatches to `linear_amplifier_hybridised_positions` (LINEAR_AMPLIFIER_MODEL and
        HYBRID_LINEAR_AMPLIFIER_MODEL), `hybridisation_hybridised_positions` (NUMERICAL_HYBRIDISATION and
        POWER_SERIES_HYBRIDISATION) and `analytic_hybridised_positions` (both analytic methods).
        TNT_LINEAR_AMPLIFIER_MODEL has no per-frequency noise vectors and raises ValueError.
        """
        self._require_rotating_wave_bath(method)
        if (
            method.is_linear_amplifier_model
            and
            method != QuantumLinearTheoryMethod.TNT_LINEAR_AMPLIFIER_MODEL
        ):
            return self.linear_amplifier_hybridised_positions(ω)

        if method.is_hybridisation:
            return self.hybridisation_hybridised_positions(method, ω)

        if method.is_analytic:
            return self.analytic_hybridised_positions(method, ω)

        # only the TNT LAM reaches here: it has no per-frequency noise vectors (it builds the
        # position PSDs from T·N·T† in position_power_spectra_array), so say so instead of returning
        # None, which failed later with an opaque matmul error in the light noise vectors
        msg = (
            f'{method!r} has no per-frequency noise vectors (it only gives position power spectra,'
            ' through all_position_power_spectra): use another method for noise vectors and optical spectra'
        )
        logger.error(msg)
        raise ValueError(msg)

    def hybridised_position_noise_vector(self, label, method, ω):
        """
        The noise vector for the specific hybridised position operator qjn

        qjn(ω) = bjn(ω) + bjn†(ω)
        """
        self._require_rotating_wave_bath(method)
        if method.is_analytic:
            return self.analytic_hybridised_positions(method, ω)[self.label_to_index[label]]

        if method == QuantumLinearTheoryMethod.POWER_SERIES_HYBRIDISATION:
            return self.power_series_position_noise_vector(label, ω)

        # NOTE: getting to an individual position operator via any other method sadly requires
        # inefficiently calculating all positions together and then picking the desired one
        return self.hybridised_positions(method, ω)[self.label_to_index[label]]

    ################################################################################################
    # NOISE VECTORS FOR CALCULATING SPECTRA
    # ----------------------------------------------------------------------------------------------
    def homodyne_quadrature(self, a_out_hat, a_out_dag):
        """
        The output-light quadrature selected by the homodyne angle θ = `cavity.θhom`

        h(ω) = A_out(ω)·cos(θ) + P_out(ω)·sin(θ) = a_out(ω)·exp(iθ) + a_out†(ω)·exp(-iθ)
        with A_out = a_out + a_out† and P_out = i(a_out - a_out†) (the phase quadrature convention
        used in Tania's derivation; the opposite sign i(a† - a) would mirror θ → -θ).
        [same units as the noise vectors]
        """
        A_out = a_out_hat + a_out_dag
        P_out = 1j * (a_out_hat - a_out_dag)
        return A_out * np.cos(self.cavity.θhom) + P_out * np.sin(self.cavity.θhom)

    def homodyne_noise_vector(self, method, ω):
        """
        The homodyne quadrature of the output light, defined by the homodyne angle of the cavity

        h(ω) = a_out(ω)·exp(iθ) + a_out†(ω)·exp(-iθ) = A_out(ω)·cos(θ) + P_out(ω)·sin(θ)
        (see `homodyne_quadrature`), θ = `cavity.θhom`
        [1/√Hz]
        """
        return self.homodyne_quadrature(*self.output_light_noise_vectors(method, ω))

    def heterodyne_noise_vector(self, method, ω):
        """
        The output light annihilation operator, whose PSD levisim calls the heterodyne spectrum

        S_het(ω) ≡ S_aout,aout(ω) = ``〈|a_out(ω)|²〉``, as in PRR 8, Eq. (5) and below, i.e. the
        spectrum in the frame of the local oscillator (Ωhet = 0).
        NOTE: this is a single PSD, not a sum of cross-spectral densities. A real heterodyne
        measurement with the local oscillator detuned by Ωhet records the two sidebands
        S_aout,aout(ω + Ωhet) + S_aout†,aout†(ω - Ωhet) (PRR 8, Sec. IV mentions this shift and
        writes the frequencies as Ωhet - ω and ω + Ωhet): a sum of two PSDs at shifted frequencies,
        which is not the PSD of any single noise vector at ω. That shift is not applied to this
        spectrum; the time-domain record of `levisim.simulation.Heterodyne` (which uses
        `cavity.Ωhet`) has it, see `CavitySimulation.record_spectrum`.
        [1/√Hz]
        """
        a_out_hat, a_out_dag = self.output_light_noise_vectors(method, ω)
        return a_out_hat

    def homodyne_and_heterodyne_noise_vectors(self, method, ω):
        """
        Returns both homodyne and heterodyne noise vectors
        (in order to only call `output_light_noise_vectors` once)

        Identical to (`homodyne_noise_vector`, `heterodyne_noise_vector`).
        [1/√Hz, 1/√Hz]
        """
        a_out_hat, a_out_dag = self.output_light_noise_vectors(method, ω)
        return self.homodyne_quadrature(a_out_hat, a_out_dag), a_out_hat

    def noise_vector_to_power_spectrum(self, noise_vector):
        """
        Convert a noise vector into its power spectrum
        """
        # NOTE: should be equivalent to
        # return self.noise_vectors_to_cross_spectrum(noise_vector, noise_vector)
        return np.sum(self.quantum_factor_per_noise_operator * np.abs(noise_vector)**2)

    def noise_vectors_to_cross_spectrum(self, noise_vector_A, noise_vector_B):
        """
        Convert two noise vectors into their cross spectrum
        """
        return np.sum(self.quantum_factor_per_noise_operator * noise_vector_A * np.conjugate(noise_vector_B))

    ################################################################################################
    # SPECTRA
    # ----------------------------------------------------------------------------------------------
    def _method_branch_description(self, method):
        """
        One line saying how `method` computes the noise vectors of this system, for the DEBUG log
        """
        n_ops, n_dims = self.num_operators, self.num_dimensions
        light = 'light from a(ω) = χC(ω)[i∑Gjn·qjn(ω) + √κ·a_in(ω)]'
        if method == QuantumLinearTheoryMethod.LINEAR_AMPLIFIER_MODEL:
            return f'inverting the {n_ops}×{n_ops} matrix (-iω·I - A) at each ω, c(ω) = T(ω)·c_in(ω)'
        if method == QuantumLinearTheoryMethod.HYBRID_LINEAR_AMPLIFIER_MODEL:
            return f'positions from inverting the {n_ops}×{n_ops} matrix (-iω·I - A) at each ω; {light}'
        if method == QuantumLinearTheoryMethod.TNT_LINEAR_AMPLIFIER_MODEL:
            return f'Scc†(ω) = T(ω)·N·T(ω)† for all {n_ops} operators at once (position spectra only)'
        if method == QuantumLinearTheoryMethod.NUMERICAL_HYBRIDISATION:
            return f'inverting the {n_dims}×{n_dims} derangement matrix D = I - R numerically at each ω; {light}'
        if method == QuantumLinearTheoryMethod.POWER_SERIES_HYBRIDISATION:
            order = self.evaluation_order
            truncation = f', truncated below the full order {n_dims}, so approximate' if order < n_dims else ''
            return (
                f'D⁻¹ = adj(D)/det(D) from the power series at evaluation order {order}'
                f' ({len(self.deranged_determinant_by_order.get(order, ()))} determinant terms{truncation}); {light}'
            )
        if method == QuantumLinearTheoryMethod.ANALYTIC_INSIDE_CAVITY:
            return 'closed form (no N×N inversion), with the intracavity light from the analytic transduction functions'
        if method == QuantumLinearTheoryMethod.ANALYTIC_CAVITY_OUTPUT:
            return 'closed form (no N×N inversion), with the output light from the analytic a_out expressions'
        return 'unknown method'

    def _log_spectrum_call(self, quantity, method, allow_TNT=False, **options):
        """
        Logs the spectrum about to be calculated (INFO) and the branch `method` takes (DEBUG)

        Raises ValueError for the TNT LAM outside `all_position_power_spectra`, AttributeError for the
        power-series method on a system built without a power series, and NotImplementedError for
        methods 4-7 with a Brownian bath, each with a message that says why. Warns if the noise of the
        model is less than its couplings require (`_warn_if_noise_is_missing`), and if the system was
        edited after it was built (`_warn_if_edited`).
        """
        if method == QuantumLinearTheoryMethod.TNT_LINEAR_AMPLIFIER_MODEL and not allow_TNT:
            msg = f'{method!r} only gives position power spectra: use all_position_power_spectra, or another method for the {quantity}'
            logger.error(msg)
            raise ValueError(msg)
        if method == QuantumLinearTheoryMethod.POWER_SERIES_HYBRIDISATION and not hasattr(self, 'deranged_determinant_by_order'):
            msg = f'{method!r} needs a power series: build the MultiTrap with load_in_power_series=True or generate_power_series=True'
            logger.error(msg)
            raise AttributeError(msg)
        self._require_rotating_wave_bath(method)
        self._warn_if_edited()
        self._warn_if_noise_is_missing()
        options_str = ''.join(f', {name}={value}' for name, value in options.items())
        logger.info('🧮 Calculating {} via {!r} over {} ω points{}', quantity, method, len(self.ω_range), options_str)
        logger.opt(lazy=True).debug(
            '{} for {}: {}', lambda: repr(method), lambda: self, lambda: self._method_branch_description(method),
        )

    def _state_of_inputs(self):
        """
        {name: state} of the objects that the drift and noise matrices are built from and that can still
        be edited in place afterwards (the cavity refuses that itself). A state changes with any edit
        and is the same in a copy.
        """
        def version(obj):
            # the state token (levisim.core.utils) without its ids, which a copy does not share
            def without_ids(token):
                return token[1], *map(without_ids, token[2:])
            return without_ids(state_token(obj))

        def public(obj, *left_out):
            attributes = getattr(obj, '__dict__', {})
            return repr({name: value for name, value in attributes.items() if name[0] != '_' and name not in left_out})

        # what an interaction gets from the last system that used it: its traps, their light and temperature
        of_the_host = ('traps', 'tweezers', 'foci', 'tweezer_phase_sign_convention', 'T')
        state = {
            'gas': public(self.gas),
            'interactions': [(type(_).__name__, public(_, *of_the_host)) for _ in (*self.interactions, *self._given_interactions)],
            'mechanical_coupling_matrix': self.mechanical_coupling_matrix.tobytes(),
        }
        for label, dim in self.dimensions.items():
            state[f'dimensions[{label!r}]'] = (dim.Ω, dim.Γ, dim.G)
        for n, trap in enumerate(getattr(self, 'traps', ())):
            state[f'traps[{n}].bead'] = version(trap.bead)
            state[f'traps[{n}].fields (tweezer included)'] = [version(_) for _ in (*trap.fields, trap.cavity_drive_tweezer)]
            state[f'traps[{n}].gas'] = 'gas' if trap.gas is self.gas else public(trap.gas)
            state[f'traps[{n}]'] = public(trap, 'bead', 'gas', 'cavity_drive_tweezer')
            state[f'traps[{n}].override_Ω_dict'] = repr(trap.override_Ω_dict)
        return state

    def _warn_if_edited(self):
        """
        Issues a LevisimWarning if something that the drift and noise matrices were built from has been
        edited since: the edit is missing from the result that is about to be calculated
        """
        edited = [name for name, state in self._state_of_inputs().items() if state != self._built_from.get(name)]
        if edited:
            advice = 'build a new MultiTrap'
            if edited == ['mechanical_coupling_matrix']:
                advice = 'call setup_linear_amplifier_model_matrices() to rebuild them'
            warnings.warn(
                f'{self} was built before the change of {", ".join(edited)}, so its drift and noise matrices, and'
                f' this result, are not those of the changed system; {advice}',
                LevisimWarning, stacklevel=user_stacklevel(),
            )

    def _warn_if_not_finite(self, quantity, method, values):
        """
        Issues a LevisimWarning if a calculated spectrum has NaN or infinite values (e.g. ω exactly on a pole)
        """
        num_not_finite = values.size - np.count_nonzero(np.isfinite(values))
        if num_not_finite:
            warnings.warn(
                f'{self} {quantity} via {method!r} has {num_not_finite} non-finite value(s) out of {values.size}',
                LevisimWarning, stacklevel=user_stacklevel(),
            )

    def _warn_if_noise_is_missing(self, A=None, D=None):
        """
        Issues one LevisimWarning per MultiTrap if a direct coupling with g_jk ≠ g_kj comes without the
        quantum noise it requires (`levisim.multiphysics.covariance.missing_quantum_noise`)

        A, D: the drift and diffusion matrices in quadratures that are about to be used, by default
        those of `quadrature_matrices(self)`. Not for brownian_bath=True, whose noise has no commutator
        for any coupling (a cold one is warned about at construction).
        """
        g = self.mechanical_coupling_matrix
        if self.brownian_bath or getattr(self, '_warned_of_missing_noise', False) or np.array_equal(g, g.T):
            return
        if A is None:
            A, D = quadrature_matrices(self)
        smallest = missing_quantum_noise(A, D)
        if smallest > -1e-9 * np.abs(D).max():
            return
        self._warned_of_missing_noise = True
        jj, kk = np.unravel_index(np.argmax(np.abs(g - g.T)), g.shape)
        warnings.warn(
            f'{self}: the direct coupling of {self.labels[jj]} and {self.labels[kk]} is not reciprocal'
            f' (g/2π = {g[jj, kk] / kHz:.4g} and {g[kk, jj] / kHz:.4g} kHz), and the quantum noise that such a'
            ' coupling must bring along is missing: the light can fall below the shot noise, and occupations and'
            ' entanglement are wrong near the ground state. Both motions must be heated at |g_jk - g_kj| or more,'
            f' here {-smallest / 2:.3g} phonons/s more than they are: with toy_params["Γ_heating_dict"], with'
            ' extra_heating={label: rate} in the covariance functions, or with photon_recoil=True',
            LevisimWarning, stacklevel=user_stacklevel(),
        )

    def _warn_if_below_vacuum(self, method, heterodyne_spectrum):
        """
        Issues a LevisimWarning if S_aout,aout falls below 1: 〈a_out·a_out†〉 = 〈a_out†·a_out〉 + 1 for
        every state of the light, so a smaller value comes from the model or from rounding errors

        Left to the warnings that name the cause: missing noise (`_warn_if_noise_is_missing`), and the
        power series, which is an approximation if truncated.
        """
        lowest = float(np.min(heterodyne_spectrum, initial=1.0))
        if (
            not lowest < 1 - 1e-9
            or getattr(self, '_warned_of_missing_noise', False)
            or method == QuantumLinearTheoryMethod.POWER_SERIES_HYBRIDISATION
        ):
            return
        cause = (
            'the white momentum noise of brownian_bath=True has no commutator; use brownian_bath=False for a cold bath'
            if self.brownian_bath else 'its rounding errors are too large; compare it with another method'
        )
        warnings.warn(
            f'{self} heterodyne spectrum via {method!r} falls to {lowest:.4g}, below the vacuum level 1 that holds for'
            f' every state of the light: {cause}',
            LevisimWarning, stacklevel=user_stacklevel(),
        )

    def at_detected_port(self, output_spectrum):
        """
        An output-light spectrum of the whole-κ output a_out = −√κ·a + a_in, as seen at the cavity's
        detected port (`Cavity.κ_ports`, `Cavity.detected_port`)

        Port j's output is √η·a_out + √(1 − η)·v with η = κ_j/κ and v a vacuum independent of
        a_out (the other ports and losses), so S → η·S + (1 − η) for the homodyne spectrum and for
        S_aout,aout. The default single port (η = 1) returns the spectrum itself, unchanged.
        The noise vectors (`output_light_noise_vectors`, `homodyne_noise_vector`, ...) stay those of
        the whole-κ output.
        [·]
        """
        if self.cavity.has_default_ports:
            return output_spectrum
        η = self.cavity.detected_port_efficiency
        return η * output_spectrum + (1 - η)

    def _quantum_factors_array(self):
        """1D float array of the quantum noise correlation factors, one per noise operator"""
        return np.asarray(self.quantum_factor_per_noise_operator, dtype=float)

    def _noise_vectors_to_power_spectrum_batch(self, noise_vectors, *, symmetrised=False):
        """Batched power spectrum over noise vectors of shape (..., num_operators)."""
        qf = self._quantum_factors_array()
        if symmetrised:
            # Pairwise mean of (n_k + 1, n_k) -> (n_k + 1/2, n_k + 1/2): yields the exact
            # symmetrised PSD ½(S(ω) + S(-ω)) for any Hermitian observable (such as homodyne h(t),
            # which satisfies [h(t), h(t')] = 0 and must be even in ω even when brownian_bath=True).
            qf = np.repeat(0.5 * (qf[0::2] + qf[1::2]), 2)
        return (noise_vectors.real ** 2 + noise_vectors.imag ** 2) @ qf

    def _noise_vectors_to_cross_spectrum_batch(self, nv_A, nv_B):
        """Batched cross spectrum over noise vectors of shape (N_ω, num_operators)."""
        qf = self._quantum_factors_array()
        return (nv_A * np.conjugate(nv_B)) @ qf

    def hybridised_positions_batch(self, method, ω_array):
        """Batched hybridised position noise vectors over ω_array, shape (N_ω, num_dimensions, num_operators)."""
        self._require_rotating_wave_bath(method)
        if method.is_linear_amplifier_model and method != QuantumLinearTheoryMethod.TNT_LINEAR_AMPLIFIER_MODEL:
            return self.linear_amplifier_hybridised_positions_batch(ω_array)
        if method.is_hybridisation:
            return self.hybridisation_hybridised_positions_batch(method, ω_array)
        if method.is_analytic:
            return self.analytic_hybridised_positions_batch(ω_array)
        msg = (
            f'{method!r} has no per-frequency noise vectors (it only gives position power spectra,'
            ' through all_position_power_spectra): use another method for noise vectors and optical spectra'
        )
        logger.error(msg)
        raise ValueError(msg)

    def light_noise_vectors_batch(self, method, ω_array):
        """Batched intracavity light noise vectors (a(ω), a†(ω)), each shape (N_ω, num_operators)."""
        self._require_rotating_wave_bath(method)
        ω = np.asarray(ω_array, dtype=float)
        if method == QuantumLinearTheoryMethod.LINEAR_AMPLIFIER_MODEL:
            return self.linear_amplifier_light_noise_vectors_batch(ω)
        if method == QuantumLinearTheoryMethod.ANALYTIC_INSIDE_CAVITY:
            return self.analytic_inside_cavity_light_noise_vectors_batch(ω)
        if method == QuantumLinearTheoryMethod.ANALYTIC_CAVITY_OUTPUT:
            a_out_hat, a_out_dag = self.analytic_output_light_noise_vectors_batch(ω)
            a_out_hat = a_out_hat.copy()
            a_out_dag = a_out_dag.copy()
            a_out_hat[:, 0] -= 1.0
            a_out_dag[:, 1] -= 1.0
            inv_neg_sqrt_κ = -1.0 / np.sqrt(self.cavity.κ)
            return a_out_hat * inv_neg_sqrt_κ, a_out_dag * inv_neg_sqrt_κ

        # HYBRID_LINEAR_AMPLIFIER_MODEL, NUMERICAL_HYBRIDISATION, POWER_SERIES_HYBRIDISATION
        positions = self.hybridised_positions_batch(method, ω)
        κ = self.cavity.κ
        χC = self.cavity.χC(ω)
        χC_star = np.conjugate(self.cavity.χC(-ω))
        G = self.G_array
        a_hat = (1j * χC)[:, None] * np.einsum('n,wnm->wm', G, positions)
        a_hat[:, 0] += χC * np.sqrt(κ)
        a_dag = (-1j * χC_star)[:, None] * np.einsum('n,wnm->wm', np.conjugate(G), positions)
        a_dag[:, 1] += χC_star * np.sqrt(κ)
        return a_hat, a_dag

    def output_light_noise_vectors_batch(self, method, ω_array):
        """Batched output light noise vectors (a_out(ω), a_out†(ω)), each shape (N_ω, num_operators)."""
        self._require_rotating_wave_bath(method)
        ω = np.asarray(ω_array, dtype=float)
        if method == QuantumLinearTheoryMethod.ANALYTIC_CAVITY_OUTPUT:
            return self.analytic_output_light_noise_vectors_batch(ω)
        a_hat, a_dag = self.light_noise_vectors_batch(method, ω)
        sqrt_κ = np.sqrt(self.cavity.κ)
        a_out_hat = -sqrt_κ * a_hat
        a_out_dag = -sqrt_κ * a_dag
        a_out_hat[:, 0] += 1.0
        a_out_dag[:, 1] += 1.0
        return a_out_hat, a_out_dag

    @timer(TIMER)
    @profiler(PROFILER)
    @progress_bar('self.ω_range', PROGRESS_BAR)
    def homodyne_spectrum(self, method):
        """
        Calculates homodyne spectrum of output light from the cavity, S_hh

        ::

            h = a_out·exp(iθ) + a_out†·exp(-iθ) = A_out·cos(θ) + P_out·sin(θ)

        θ = homodyne angle (see `homodyne_quadrature`)
        """
        self._log_spectrum_call('homodyne spectrum', method)

        a_out_hat, a_out_dag = self.output_light_noise_vectors_batch(method, self.ω_range)
        homodyne_nv = self.homodyne_quadrature(a_out_hat, a_out_dag)
        symmetrised = bool(getattr(self, 'brownian_bath', False))
        homodyne_spectrum = self.at_detected_port(
            self._noise_vectors_to_power_spectrum_batch(homodyne_nv, symmetrised=symmetrised)
        )
        self._warn_if_not_finite('homodyne spectrum', method, homodyne_spectrum)
        return homodyne_spectrum

    @timer(TIMER)
    @profiler(PROFILER)
    @progress_bar('self.ω_range', PROGRESS_BAR)
    def heterodyne_spectrum(self, method):
        """
        Calculates the heterodyne spectrum of output light from the cavity, S_het

        ``S_het(ω) = S_aout,aout(ω) = 〈|a_out(ω)|²〉`` (see `heterodyne_noise_vector`)
        """
        self._log_spectrum_call('heterodyne spectrum', method)

        a_out_hat, _ = self.output_light_noise_vectors_batch(method, self.ω_range)
        heterodyne_spectrum = self._noise_vectors_to_power_spectrum_batch(a_out_hat)
        self._warn_if_below_vacuum(method, heterodyne_spectrum)
        heterodyne_spectrum = self.at_detected_port(heterodyne_spectrum)
        self._warn_if_not_finite('heterodyne spectrum', method, heterodyne_spectrum)
        return heterodyne_spectrum

    @timer(TIMER)
    @profiler(PROFILER)
    @progress_bar('self.ω_range', PROGRESS_BAR)
    def homodyne_and_heterodyne_spectra(self, method):
        """
        Calculates the homodyne and heterodyne spectra of output light from the cavity together

        ``S_hom(ω) = 〈|h(ω)|²〉,  S_het(ω) = 〈|a_out(ω)|²〉``
        (see `homodyne_noise_vector` and `heterodyne_noise_vector`)
        """
        self._log_spectrum_call('homodyne and heterodyne spectra', method)

        a_out_hat, a_out_dag = self.output_light_noise_vectors_batch(method, self.ω_range)
        homodyne_nv = self.homodyne_quadrature(a_out_hat, a_out_dag)
        symmetrised = bool(getattr(self, 'brownian_bath', False))
        homodyne_spectrum = self._noise_vectors_to_power_spectrum_batch(homodyne_nv, symmetrised=symmetrised)
        heterodyne_spectrum = self._noise_vectors_to_power_spectrum_batch(a_out_hat)
        self._warn_if_below_vacuum(method, heterodyne_spectrum)

        homodyne_spectrum = self.at_detected_port(homodyne_spectrum)
        heterodyne_spectrum = self.at_detected_port(heterodyne_spectrum)
        self._warn_if_not_finite('homodyne spectrum', method, homodyne_spectrum)
        self._warn_if_not_finite('heterodyne spectrum', method, heterodyne_spectrum)
        return homodyne_spectrum, heterodyne_spectrum


    @timer(TIMER)
    @profiler(PROFILER)
    @progress_bar('self.ω_range', PROGRESS_BAR)
    def all_position_power_spectra(self, method, zpf_scaled=True):
        """
        Invert the derangement matrix D to get the hybridisation matrix H
        This solves for the multi-dimensional hybridised position vector, x
        in terms of the 1D noise vectors, x1D ::

            D @ x = x1D
            H ≡ D⁻¹
            x = H @ x1D
        """
        self._log_spectrum_call('all position PSDs', method, allow_TNT=True, zpf_scaled=zpf_scaled)

        if method == QuantumLinearTheoryMethod.TNT_LINEAR_AMPLIFIER_MODEL:
            psd_array = self.position_power_spectra_array.copy()
        else:
            hybrid_positions_array = self.hybridised_positions_batch(method, self.ω_range)
            psd_array = self._noise_vectors_to_power_spectrum_batch(hybrid_positions_array)

        psd_dict = {}
        for dd, dimension in enumerate(self.dimensions.values()):
            if not zpf_scaled:
                psd_array[:, dd] *= dimension.zpf**2
            psd_dict[dimension.label] = psd_array[:, dd]

        self._warn_if_not_finite('position PSDs', method, psd_array)
        return psd_array, psd_dict


    @timer(TIMER)
    @profiler(PROFILER)
    @progress_bar('self.ω_range', PROGRESS_BAR)
    def position_power_spectrum(self, label, method, zpf_scaled=True):
        """
        Calculates the power spectrum of a given dimension
        """
        self._log_spectrum_call(f'{label} position PSD', method, zpf_scaled=zpf_scaled)

        zpf = 1 if zpf_scaled else self.dimensions[label].zpf
        if method == QuantumLinearTheoryMethod.POWER_SERIES_HYBRIDISATION:
            pos_nv = self.power_series_position_noise_vector_batch(label, self.ω_range)
        else:
            pos_nv = self.hybridised_positions_batch(method, self.ω_range)[:, self.label_to_index[label], :]
        psd = self._noise_vectors_to_power_spectrum_batch(pos_nv) * zpf**2
        self._warn_if_not_finite(f'{label} position PSD', method, psd)
        return psd


    @timer(TIMER)
    @profiler(PROFILER)
    @progress_bar('self.ω_range', PROGRESS_BAR)
    def position_cross_spectrum(self, label_A, label_B, method, zpf_scaled=True):
        """
        Calculates the cross correlation spectrum of the given dimensions
        """
        self._log_spectrum_call(f'{label_A},{label_B} position CSD', method, zpf_scaled=zpf_scaled)

        zpf_A = 1 if zpf_scaled else self.dimensions[label_A].zpf
        zpf_B = 1 if zpf_scaled else self.dimensions[label_B].zpf

        if method == QuantumLinearTheoryMethod.POWER_SERIES_HYBRIDISATION:
            position_A, position_B = self.power_series_position_noise_vectors_batch([label_A, label_B], self.ω_range)
        else:
            hybrid_positions = self.hybridised_positions_batch(method, self.ω_range)
            position_A = hybrid_positions[:, self.label_to_index[label_A], :]
            position_B = hybrid_positions[:, self.label_to_index[label_B], :]
        csd = self._noise_vectors_to_cross_spectrum_batch(position_A, position_B) * zpf_A * zpf_B
        self._warn_if_not_finite(f'{label_A},{label_B} position CSD', method, csd)
        return csd

    ################################################################################################
    # FULL-PHYSICS <-> TOY-MODEL BRIDGE
    # ----------------------------------------------------------------------------------------------
    @property
    def effective_params(self) -> dict:
        """
        Machine-readable snapshot of the reduced effective QLT parameters of this `MultiTrap`.

        Works identically for physical and toy `MultiTrap` instances, returning a plain dict of
        masses (moments of inertia for librations), frequencies, dampings, bath occupations, heating
        rates, couplings, phases, direct mechanical couplings, and cavity parameters.
        """
        recoil = {label: float(self.recoil_heating_rate_dict.get(label, 0.0)) for label in self.labels}
        extra = getattr(self, 'extra_heating_rate_dict', {})
        Γ_heating = {label: float(recoil[label] + extra.get(label, 0.0)) for label in self.labels}
        return {
            'labels': list(self.labels),
            'num_traps': int(self.num_traps),
            'axes_per_trap': tuple(self.axes_per_trap),
            'm': {label: float(dim.m) for label, dim in self.dimensions.items()},
            'Ω': {label: float(dim.Ω) for label, dim in self.dimensions.items()},
            'Γ': {label: float(dim.Γ) for label, dim in self.dimensions.items()},
            'n_bath': {label: float(dim.bath_phonons) for label, dim in self.dimensions.items()},
            'Γ_heating': Γ_heating,
            'g': {label: float(dim.g) for label, dim in self.dimensions.items()},
            'G': {label: complex(dim.G) for label, dim in self.dimensions.items()},
            'coupling_phase_offset': {label: float(dim.coupling_phase_offset) for label, dim in self.dimensions.items()},
            'φ': {int(n): float(φ) for n, φ in self.φn_dict.items()},
            'g_mech': np.array(self.mechanical_coupling_matrix, dtype=float),
            'Δ': float(self.cavity.Δ),
            'Δ_eff': float(self.cavity.Δ_eff),
            'κ': float(self.cavity.κ),
            'θhom': float(self.cavity.θhom),
            'photon_recoil_rates': recoil,
        }

    def to_toy_params(self) -> tuple[dict, dict]:
        """
        Export this `MultiTrap` as ``(toy_params, cavity_kwargs)`` ready for constructing an
        equivalent toy `MultiTrap`.

        Enables the *"start physical, tweak one effective knob"* workflow::

            phys = MultiTrap(tweezers=[t1, t2], beads=[b1, b2], cavity_kwargs=dict(Δ=-450*kHz))
            toy, cav = phys.to_toy_params()
            toy['gjn_dict']['x1'] *= 1.5
            tweaked = MultiTrap(
                num_traps=phys.num_traps,
                Cartesian_axes_per_trap=phys.Cartesian_axes_per_trap,
                toy_params=toy,
                cavity_kwargs=cav,
                ω_range=phys.ω_range,
                tweezer_phase_sign_convention=phys.tweezer_phase_sign_convention,
                brownian_bath=phys.brownian_bath,
            )

        When reconstructed without edits, the toy `MultiTrap` has the same drift matrix, spectra and
        covariances to rounding error, position spectra in m² included. Raises ValueError for a system
        with librations, which toy parameters cannot describe.
        """
        librations = [label for label, dim in self.dimensions.items() if dim.is_libration]
        if librations:
            raise ValueError(f'{self}: toy parameters describe translations only, not the librations {", ".join(librations)}')
        eff = self.effective_params
        # one mass per bead, as a single number if they are all equal
        masses = [next(m for label, m in eff['m'].items() if int(label[1:]) == n) for n in range(1, self.num_traps + 1)]
        toy_params: dict = {
            'Ω_model': 'custom',
            'toy_Ωjn_dict': dict(eff['Ω']),
            'use_Γ_formula': False,
            'Γjn_dict': dict(eff['Γ']),
            'gjn_dict': dict(eff['g']),
            'φn_dict': dict(eff['φ']),
            'n_bath_dict': dict(eff['n_bath']),
            'T': float(self.dimensions[self.labels[0]].T),
            'm': masses[0] if len(set(masses)) == 1 else masses,
        }

        if any(offset != 0.0 for offset in eff['coupling_phase_offset'].values()):
            toy_params['coupling_phase_offset_dict'] = dict(eff['coupling_phase_offset'])

        if any(rate != 0.0 for rate in eff['Γ_heating'].values()):
            toy_params['Γ_heating_dict'] = dict(eff['Γ_heating'])

        # Export all non-zero direct mechanical couplings (both intra-bead and inter-bead,
        # preserving non-reciprocity g_jk != g_kj).
        g_mat = eff['g_mech']
        g_direct: dict[tuple[str, str], float | tuple[float, float]] = {}
        n_dims = len(self.labels)
        for ii in range(n_dims):
            for jj in range(ii + 1, n_dims):
                g_ij = float(g_mat[ii, jj])
                g_ji = float(g_mat[jj, ii])
                if g_ij != 0.0 or g_ji != 0.0:
                    pair = (self.labels[ii], self.labels[jj])
                    g_direct[pair] = g_ij if g_ij == g_ji else (g_ij, g_ji)
        if g_direct:
            toy_params['g_direct'] = g_direct

        cavity_kwargs: dict = {
            'Δ': float(self.cavity.Δ_eff),
            'θhom': float(self.cavity.θhom),
            'Ωhet': float(self.cavity.Ωhet),
            'ωtw': float(self.cavity.ωtw),
        }
        if self.cavity.κ_ports is not None:
            cavity_kwargs['κ_ports'] = tuple(float(k) for k in self.cavity.κ_ports)
            cavity_kwargs['κ_loss'] = float(self.cavity.κ_loss)
            cavity_kwargs['detected_port'] = int(self.cavity.detected_port)
        else:
            cavity_kwargs['κ'] = float(self.cavity.κ)
            if self.cavity.κ_loss:
                cavity_kwargs['κ_loss'] = float(self.cavity.κ_loss)

        return toy_params, cavity_kwargs
