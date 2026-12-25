"""
RigidBodySimulation: translation and rotation of one rigid particle in a free-space trap

The state is ::

    X = [x, y, z,  px, py, pz,  qw, qx, qy, qz,  L1, L2, L3]

with the lab-frame position r and momentum p, the orientation quaternion q (body → lab, R = R(q))
and the angular momentum L_b in the BODY frame. The equations of motion are ::

    dr/dt   = p / m
    dp/dt   = F(r, q, t) - R Γ_cm Rᵀ p                      + ξ_p
    dq/dt   = ½ q ⊗ (0, ω),            ω = I⁻¹ L_b
    dL_b/dt = Rᵀ τ(r, q, t) - ω × L_b - Γ_rot L_b           + ξ_L

with the body-frame gas friction tensors Γ_cm, Γ_rot (Martinetz et al., Phys. Rev. E 97, 052112
(2018), from levisim.physics.shapes). An `EddyCurrentDamping` adds its friction and noise of the
translation and of the rotation, which a field gradient couples. Rigid-body quaternion kinematics and
Euler equations follow Goldstein, Poole and Safko, Classical Mechanics, 3rd ed. (Addison-Wesley, 2002), Ch. 4 and Ch. 5,
and Langevin dynamics / stochastic splitting follow Leimkuhler and Matthews, Molecular Dynamics
(Springer, 2015), Ch. 7 §7.3. For levitated nanoparticle rotation, libration and cooling see Stickler,
Hornberger and Kim, Nat. Rev. Phys. 3, 589-597 (2021), Hoang et al., Phys. Rev. Lett. 117, 123604
(2016), Reimann et al., Phys. Rev. Lett. 121, 033602 (2018), van der Laan et al., Phys. Rev. Lett.
127, 123605 (2021) and Kamba, Shimizu and Aikawa, Nat. Commun. 14, 7943 (2023). The angular momentum is kept in the body frame, so that the
rotational friction and the spectral density 2 kB T Γ_rot I of its noise are constant and the noise is additive
(constant G in dX = F dt + G dW, as the integrators of levisim.simulation.integrators need); the
rotational fluctuation-dissipation relation holds exactly. The translational momentum is kept in the lab frame (a body-frame momentum would rotate with a
spinning particle and force Δt ≪ 1/Ω_rot); its gas noise is drawn with the constant body-frame
spectral density 2 kB T m Γ_cm and rotated to the lab frame at every step by the instantaneous
orientation R(q(t)), matching the lab-frame friction R Γ_cm Rᵀ p so that the translational
fluctuation-dissipation relation holds exactly even for freely rotating anisotropic particles.
Because q has no direct Brownian noise, R(q) is adapted and introduces zero Itô–Stratonovich drift
on p. After every step the quaternion is renormalised (a projection method), so ‖q‖ = 1 to
round-off; the energy error of the deterministic part is that of the integrator (third order for
'vector_4', see `KasdinRK4`).

The gas couples the translation and rotation of a particle without a centre of symmetry, e.g. a `Dumbbell` of
unequal spheres (`rotranslational_friction_matrix`). The equations above leave this coupling out: it averages
out in a trap, but changes the damping of a free particle by about 10 % (see `Dumbbell`).
"""

import warnings

import numpy as np

from levisim.core.constants import kB, ε0, π
from levisim.core.logger import logger
from levisim.core.units import μs
from levisim.core.utils import independent_noises, replaced
from levisim.core.warnings import LevisimWarning, rounded_down, user_stacklevel
from levisim.physics.fields.elements import Feedback
from levisim.physics.fields.magnetic import EddyCurrentDamping, MagneticTrap
from levisim.physics.particle import quaternion_to_rotation_matrix
from levisim.physics.rotation import finite_size_torque, rotation_vector_between, second_moment_tensor
from levisim.physics.trap import Trap, _has_own_force, noise_of_initial_energy, warn_of_missing_recoil
from levisim.physics.tweezer import Tweezer
from levisim.simulation.backends import replaced_in_the_loop
from levisim.simulation.base import StochasticSimulation
from levisim.simulation.time_step import (
    ENERGY_LIMIT,
    SCHEMES,
    Motion,
    check_drive,
    check_time_step,
    translational_motions,
)

__all__ = [
    'RigidBodySimulation',
]

_AXES = ((0, 1, 2), (1, 2, 0), (2, 0, 1))       # (i, j, k): an axis and the other two


def _cross(a, b):
    """a × b for 3-vectors (faster than np.cross for single vectors)"""
    return np.array([
        a[1]*b[2] - a[2]*b[1],
        a[2]*b[0] - a[0]*b[2],
        a[0]*b[1] - a[1]*b[0],
    ])


def _rotation_matrix(q):
    w, x, y, z = q
    return np.array([
        [1 - 2*(y*y + z*z), 2*(x*y - w*z), 2*(x*z + w*y)],
        [2*(x*y + w*z), 1 - 2*(x*x + z*z), 2*(y*z - w*x)],
        [2*(x*z - w*y), 2*(y*z + w*x), 1 - 2*(x*x + y*y)],
    ])


def _quaternion_rate(q, ω):
    """½ q ⊗ (0, ω) for a body-frame angular velocity ω"""
    w, x, y, z = q
    a, b, c = ω
    return 0.5 * np.array([
        -x*a - y*b - z*c,
        w*a + y*c - z*b,
        w*b - x*c + z*a,
        w*c + x*b - y*a,
    ])


class RigidBodySimulation(StochasticSimulation):
    """
    Stochastic translation and rotation of one rigid particle in a `Trap` (levisim.simulation.rigid_body)

    Keyword arguments (defaults in brackets)::

        trap [Trap(particle=...)]: the Trap; its particle's `orientation` is the initial orientation
            and the reference of the recorded angles. Its elements give the forces and torques: a
            `Tweezer` (gradient force with the orientation-dependent polarisability ê*·α_eff·ê,
            alignment and spin torque, any polarisation), `Feedback` (cold damping of the lab
            momenta), and every other element through its own `force` and `torque`. Measured
            frequencies (`override_Ω_dict`) do not replace them, which a LevisimWarning says; only the
            finite-size torque takes its curvature from them (`Trap.finite_size_tensors`)
        num_samples [1e6], Δt [0.01 μs], RK_method ['vector_4'], seed, detection_floor, zero_mean:
            as `StochasticSimulation`, without 'baoab'. Kasdin's stochastic Runge–Kutta scheme
            ('vector_4') damps a libration at Ω numerically, at the rate Ω⁴Δt³/12: at Ω/2π = 800 kHz the
            energy decays at 6.6 × 10³ s⁻¹ with 25 steps per period and 6.6 s⁻¹ with 250, so resolve the
            fastest libration with a few hundred steps when its energy matters (heating and feedback
            cooling rates). A spin at ω raises Ω to as much as Ω + ¾ω here. A LevisimWarning says when
            the librations, the spin of the initial state, that reached in the run, or the thermal
            rotation of a free particle need a shorter step (see levisim.simulation.time_step)
        X0 [None]: initial state (13 entries, see the module docstring); by default the particle at
            rest at the origin in its orientation
        r0, v0, ω0 [zeros]: initial position [m], lab velocity [m/s] and lab angular velocity
            [rad/s], used when X0 is not given
        gas_damping [True]: rotational and translational gas friction and their thermal noise
        gas_noise [True]: with gas_damping, include the thermal noise and the directed force noise of
            the trap, `Trap.Sdir` = β²·Sth along (cos ψ, sin ψ, 0) as in `FreeSpaceSimulation` (β = √2
            for the tweezer shorthand, 0 with fields=[...]). False keeps only the friction, e.g. to see
            a driven rotation's deterministic spin-up
        recoil [None]: the recoil force noise (`Tweezer.noise`) and torque noise
            (`Tweezer.recoil_torque_noise`) of the tweezer light, both evaluated at the initial
            orientation; the force noise then stays fixed in the lab frame and the torque noise in the
            body frame (right for small librations about that orientation). True includes it, False
            leaves it out. By default it is included, as in `FreeSpaceSimulation`, for the tweezers whose
            noise_in_simulation is set to True, and a LevisimWarning says where the rest matters
        power_modulation [None]: callable (t, X) -> η; the intensity of the tweezers (and of a
            `DarkFocusTweezer`) is multiplied by 1 + η (parametric feedback, or a modulated laser)
        external_torque [None]: callable (t, X) -> lab-frame torque [N·m] added to the elements'
            (a modulated drive, or a feedback torque from a measured angle)
        external_force [None]: callable (t, X) -> lab-frame force [N]
        record_angular_velocity [False]: also record the lab angular velocity traces 'ωx', 'ωy', 'ωz'

    Built-in controls (they also run in the compiled loop, unlike the callables above)::

        parametric_feedback [None]: a dict, or a list of dicts, of parametric feedback on the tweezer
            intensity (van der Laan et al., Phys. Rev. Lett. 127, 123605 (2021)): with the measured
            angle s = ê·(R b̂), the lab component ê of a body axis b̂, the intensity is multiplied by
            1 + η, η = clip(gain·s·ṡ, ±max_modulation); a positive gain stiffens the trap while the
            angle grows and so cools it. Keys: gain [s], body_axis, lab_axis, max_modulation [0.5].
            The η of several loops (and of power_modulation) add up; the intensity stops at zero
        torque_drive [None]: dict(amplitude=(τx, τy, τz) [N·m], ω [rad/s], phase [rad], offset [N·m]):
            a lab-frame torque offset + amplitude·cos(ω t + phase)
        angular_damping [None]: (Γx, Γy, Γz) [1/s]: a lab-frame cold-damping torque -Γj·L_lab,j
        finite_size_torque [trap.finite_size_torque]: the finite-size alignment torque of the extended
            particle in the trap's translational stiffness (`Trap.finite_size_tensors`, harmonic,
            evaluated at the trap's `linearisation_point`; the part of the tweezers follows the
            polarisability along their light as the particle turns, and their intensity modulation, that of
            a `MagneticTrap` neither)

    backend ['auto']: 'numba' compiles the loop for a trap of at most one `Tweezer` plus `Feedback`
    elements, with the built-in controls but no callables; anything else runs the NumPy loop with
    backend='auto' and raises UnsupportedBackendError with backend='numba'.

    Traces (self.traces): 'x', 'y', 'z' [m] and 'α', 'β', 'γ' [rad], the rotation vector of the
    orientation relative to the initial one about the lab axes x, y, z (the librational coordinates
    of `MultiTrap`; meaningful for librations, not for a free rotor, whose angle grows without
    bound).
    """

    default_Δt = 0.01*μs
    state_labels = ('x', 'y', 'z', 'p1', 'p2', 'p3', 'qw', 'qx', 'qy', 'qz', 'L1', 'L2', 'L3')
    _without_kicks = False  # True while drift evaluates forces_and_torques
    _extra_allowed_kwargs = frozenset({
        'trap', 'gas_damping', 'gas_noise', 'recoil', 'power_modulation',
        'external_torque', 'external_force', 'record_angular_velocity',
        'parametric_feedback', 'torque_drive', 'angular_damping',
        'finite_size_torque', 'X0', 'r0', 'v0', 'ω0',
    })

    def configure(self, **kwargs):
        self.trap = kwargs.get('trap') or Trap()
        particle = self.trap.bead
        self.particle = particle
        self.m = float(particle.m)
        self.inertia = np.asarray(particle.inertia_tensor, dtype=float)
        self.inertia_inverse = np.linalg.inv(self.inertia)
        self.q_reference = np.array(particle.orientation, dtype=float)
        R0 = quaternion_to_rotation_matrix(self.q_reference)

        self.gas_damping = bool(kwargs.get('gas_damping', True))
        self.gas_noise = bool(kwargs.get('gas_noise', True))
        self.recoil = kwargs.get('recoil')
        self.power_modulation = kwargs.get('power_modulation')
        self.external_torque = kwargs.get('external_torque')
        self.external_force = kwargs.get('external_force')
        self.record_angular_velocity = bool(kwargs.get('record_angular_velocity', False))
        parametric = kwargs.get('parametric_feedback')
        if parametric is None:
            parametric = []
        elif isinstance(parametric, dict):
            parametric = [parametric]
        self.parametric_feedback = np.zeros((len(parametric), 8))
        for index, entry in enumerate(parametric):
            unknown = set(entry) - {'gain', 'body_axis', 'lab_axis', 'max_modulation'}
            if unknown:
                raise ValueError(f'unknown parametric_feedback keys {sorted(unknown)}')
            b = np.asarray(entry.get('body_axis', (0, 0, 1)), dtype=float)
            e = np.asarray(entry.get('lab_axis', (1, 0, 0)), dtype=float)
            η_max = float(entry.get('max_modulation', 0.5))
            if not 0 <= η_max <= 1:
                raise ValueError(f'parametric_feedback max_modulation = {η_max:g}: it must be between 0 and 1, the intensity'
                                 ' of the light being multiplied by 1 ± max_modulation at most')
            self.parametric_feedback[index] = [float(entry['gain']), *(b / np.linalg.norm(b)), *(e / np.linalg.norm(e)), η_max]
        drive = kwargs.get('torque_drive')
        self.torque_drive = None
        if drive is not None:
            unknown = set(drive) - {'amplitude', 'ω', 'phase', 'offset'}
            if unknown:
                raise ValueError(f'unknown torque_drive keys {sorted(unknown)}')
            self.torque_drive = {
                'amplitude': np.asarray(drive.get('amplitude', np.zeros(3)), dtype=float),
                'ω': float(drive.get('ω', 0.0)),
                'phase': float(drive.get('phase', 0.0)),
                'offset': np.asarray(drive.get('offset', np.zeros(3)), dtype=float),
            }
        angular_damping = kwargs.get('angular_damping')
        self.angular_damping = None if angular_damping is None else np.asarray(angular_damping, dtype=float).reshape(3)
        self.finite_size_torque = bool(kwargs.get('finite_size_torque', getattr(self.trap, 'finite_size_torque', False)))

        # the elements by role; a Feedback of a subclass with its own force acts as one of the others too
        from levisim.physics.dark_focus import DarkFocusTweezer
        plan = self.trap._element_plan
        own_force = {id(element) for element in plan['own_force']}
        self.tweezers = [element for element in self.trap.fields if isinstance(element, Tweezer)]
        self.feedbacks = [element for element in self.trap.fields if isinstance(element, Feedback)]
        self.other_elements = [
            element for element in self.trap.fields if not isinstance(element, Tweezer)
            and (not isinstance(element, Feedback) or id(element) in own_force)
        ]
        self._kicks = {id(kick) for kick in plan['kicks']}      # (step_impulse gives their momentum)
        self._dark_foci = {id(element) for element in self.other_elements if isinstance(element, DarkFocusTweezer)}
        self.Γ_feedback = np.zeros(3)
        for element in self.feedbacks:
            self.Γ_feedback = self.Γ_feedback + np.asarray(element.damping_rates(particle), dtype=float)
        # eddy currents brake the translation and the rotation of a conductor through the moment that the
        # changing field induces in it; the moment tensor of an anisotropic conductor turns with the particle
        self._eddy_currents = next(iter(self.trap.fields_of_type(EddyCurrentDamping)), None)
        if self._eddy_currents is not None:
            self._eddy_moment_tensor = R0.T @ self._eddy_currents.moment_tensor(particle) @ R0      # (body frame)
            self._eddy_field_change = self._eddy_currents.field_change_matrix()
        self.Γ_field = np.zeros((3, 3))                          # damping by the other elements
        for element in self.other_elements:
            if element is self._eddy_currents or element in self.feedbacks:
                continue
            if hasattr(element, 'damping_tensor'):
                self.Γ_field = self.Γ_field + np.asarray(element.damping_tensor(particle), dtype=float)
            else:
                rates = np.asarray(element.damping_rates(particle), dtype=float)
                if np.any(rates):
                    self.Γ_field = self.Γ_field + np.diag(rates)
        self._has_field_damping = bool(np.any(self.Γ_field))

        # per tweezer: (tweezer, body-frame α_eff, Jones vector), and whether a subclass (of Trap or Tweezer) has its own force
        # and its own torque
        self._optics = [
            (tweezer, particle.body_effective_polarisability_tensor(tweezer.k), np.asarray(tweezer.polarisation, dtype=complex))
            for tweezer in self.tweezers
        ]
        trap_force = bool(replaced(self.trap, Trap, ('Ftw', 'Utw', 'element_force')))
        self._own_optics = [
            (_has_own_force(tweezer) or trap_force and tweezer is self.trap.tweezer, bool(replaced(tweezer, Tweezer, ('torque',))))
            for tweezer in self.tweezers
        ]
        # finite-size torque: the stiffness of each tweezer per polarisability along its light, which turns with
        # the particle, that of a dark focus, and that of a magnetic field, which does not follow the laser power
        self._fs_k_per_α = [np.zeros((3, 3)) for _ in self.tweezers]
        self._fs_k = np.zeros((3, 3))
        self._fs_k_magnetic = np.zeros((3, 3))
        self._fs_S_body = second_moment_tensor(particle.inertia_tensor) / particle.m
        if self.finite_size_torque:
            for element, k in self.trap._finite_size_stiffness:
                if element in self.tweezers:
                    α0 = np.real(element.effective_polarisability(particle))
                    self._fs_k_per_α[self.tweezers.index(element)] = k / α0 if α0 else k
                elif isinstance(element, MagneticTrap):
                    self._fs_k_magnetic = self._fs_k_magnetic + k
                else:
                    self._fs_k = self._fs_k + k
        self._recoil_optics = {
            id(element): (
                particle.body_effective_polarisability_tensor(element.tweezer.k),
                np.asarray(element.tweezer.polarisation, dtype=complex),
            )
            for element in plan['recoils']
        }

        # gas friction (body frame) and its noise; for a sphere the translational rate is the
        # Trap's Γth (Epstein), for other shapes Martinetz's tensor. The translational gas noise is
        # generated in the body frame and rotated by R(q(t)) at every step (see noise_apply)
        if self.gas_damping:
            Γ_lab0 = np.asarray(self.trap.Γth_tensor, dtype=float)
            self.Γ_cm = R0.T @ Γ_lab0 @ R0
            self.Γ_rot = np.asarray(particle.rotational_damping_tensor(self.trap.gas), dtype=float)
            T = self.trap.gas.T if self.gas_noise else 0.0
            S_p_gas_body = 2 * kB * T * self.m * self.Γ_cm
            S_L = 2 * kB * T * self.Γ_rot @ self.inertia
            # the trap's directed force noise, along n in the lab x-y plane
            n = np.array([np.cos(self.trap.ψ), np.sin(self.trap.ψ), 0.0])
            S_p_directed = (self.trap.Sdir if self.gas_noise else 0.0) * np.outer(n, n)
        else:
            self.Γ_cm = np.zeros((3, 3))
            self.Γ_rot = np.zeros((3, 3))
            S_p_gas_body = np.zeros((3, 3))
            S_L = np.zeros((3, 3))
            S_p_directed = np.zeros((3, 3))
        S_p_recoil = np.zeros((3, 3))
        left_out = [np.zeros((3, 3)), np.zeros((3, 3))]     # recoil that the run does not have: force (lab), torque (body)
        for tweezer in self.tweezers:
            S_p = np.asarray(tweezer.noise(particle), dtype=float)
            S_torque = R0.T @ tweezer.recoil_torque_noise(particle) @ R0
            if self.recoil or self.recoil is None and tweezer.noise_in_simulation:
                S_p_recoil, S_L = S_p_recoil + S_p, S_L + S_torque
            elif self.recoil is None:
                left_out = [left_out[0] + S_p, left_out[1] + S_torque]
        self.recoil = bool(self.recoil or np.any(S_p_recoil))
        S_p_field = np.zeros((3, 3))
        S_p_eddy = np.zeros((3, 3))
        for element in self.other_elements:
            if getattr(element, 'noise_in_simulation', False):
                if element is self._eddy_currents:
                    S_p_eddy = 2 * kB * element.temperature * element.friction_tensor(particle)
                else:
                    S_p_field = S_p_field + np.asarray(element.noise(particle), dtype=float)
        # force noise in the lab frame, apart from that of the eddy currents, which comes with a torque noise
        self._lab_force_noise_psd = S_p_recoil + S_p_field + S_p_directed
        S_p_field = S_p_field + S_p_eddy
        self.gas_momentum_noise_psd = S_p_gas_body
        self.directed_momentum_noise_psd = S_p_directed
        self.recoil_momentum_noise_psd = S_p_recoil
        self.field_momentum_noise_psd = S_p_field
        self.lab_momentum_noise_psd = S_p_recoil + S_p_field + S_p_directed
        self.momentum_noise_psd = R0 @ S_p_gas_body @ R0.T + self.lab_momentum_noise_psd
        self.angular_momentum_noise_psd = S_L

        X0 = kwargs.get('X0')
        if X0 is None:
            r0 = np.asarray(kwargs.get('r0', np.zeros(3)), dtype=float)
            v0 = np.asarray(kwargs.get('v0', np.zeros(3)), dtype=float)
            ω0 = np.asarray(kwargs.get('ω0', np.zeros(3)), dtype=float)
            L_b = self.inertia @ (R0.T @ ω0)
            X0 = np.concatenate([r0, self.m * v0, self.q_reference, L_b])
        self.X0 = np.asarray(X0, dtype=float)
        if self.X0.shape != (13,):
            raise ValueError(f'X0 must have 13 entries (r, p, q, L_body), not shape {self.X0.shape}')
        self._check_time_step()
        self._check_forces_of_the_trap()
        self._check_recoil(*left_out)
        logger.debug(
            'RigidBodySimulation of {} with {} tweezer(s), {} feedback, other elements {}',
            type(particle).__name__, len(self.tweezers), len(self.feedbacks), self.other_elements,
        )

    def _check_time_step(self):
        """
        Warns if Δt is too long for the motion of the particle in the trap, its librations, the spin of the initial state or
        the thermal rotation, see `levisim.simulation.time_step`
        """
        method = getattr(self.RK_method, 'name', self.RK_method)
        owner = type(self).__name__
        check_drive(owner, method, self.Δt, [self.trap])
        R0 = quaternion_to_rotation_matrix(self.q_reference)
        friction = R0 @ self.Γ_cm @ R0.T + np.diag(self.Γ_feedback) + self.Γ_field
        if self._eddy_currents is not None:
            friction = friction + self._eddy_currents.damping_tensor(self.particle)
        motions = translational_motions([self.trap], damping=[np.diag(friction)], measured=False)

        # turning one principal axis of the polarisability α towards another in linearly polarised light has the stiffness
        # E0²·Δα/2, whatever the orientation of the particle is now; plus the torques of the trap for the orientation it has
        E2α = sum((tw.E_field_amplitude(0, 0, 0)**2 * np.real(α + α.conj().T) / 2 for tw, α, _ in self._optics), np.zeros((3, 3)))
        E2α, axes = np.linalg.eigh(E2α)
        I = np.einsum('ik,ij,jk->k', axes, self.inertia, axes)
        light = max(abs(E2α[j] - E2α[k]) / (2 * I[i]) for i, j, k in _AXES)
        self._Ω_libration = float(np.sqrt(max(light, np.max(self.trap.libration_modes[0])**2)))
        Γ_rot = np.linalg.eigvalsh((self.Γ_rot + self.Γ_rot.T) / 2)
        self._Γ_rotation = float(Γ_rot[0]) + (0.0 if self.angular_damping is None else float(np.min(self.angular_damping)))
        if self._Ω_libration:
            motions.append(Motion('libration', self._Ω_libration, self._Γ_rotation, self._Ω_libration**4))
        motions += self._spin_motion(self.angular_velocities_body(self.X0), 'spin of the initial state', self._Ω_libration**4)
        check_time_step(owner, method, self.Δt, self.time_length, motions, instead='',
                        friction=max(np.max(np.diag(friction)), Γ_rot[-1]))
        self._largest_Ω4 = max((m.Ω4 for m in motions), default=0.0)
        self._told_about_rotation = False
        if self.gas_damping and self.gas_noise and method in SCHEMES:
            self._told_about_rotation = self._check_thermal_rotation(method) or self._check_turn_per_step(method)
            self._largest_Ω4 += 3 * (kB * self.trap.gas.T / np.linalg.eigvalsh(self.inertia)[0])**2

    def _spin_motion(self, ω, name, slower):
        """
        The rotation at the body-frame angular velocities ω, shape (n, 3), as a list of one `Motion`; empty if its Ω⁴ is not more
        than twice that of the `slower` motions, and for a body whose rotation does not depend on its orientation (a sphere
        without a torque)

        In the body frame, in which the simulation works, the torques and the angular momentum turn at ω. The integrator
        changes the energy of the wobble of the rotation axis as that of an oscillation at Ω + (3/4 - I_s/(2 I_p))·ω, with the
        frequency Ω of the librations and the moments of inertia I_s about the rotation axis and I_p across it. This is an
        empirical rule, from simulations of 72 spheroids of aspect ratio 1.05 to 3.5 that spin about their long axis: the
        frequency is right to 4 % up to ω = 2Ω, and for ω = 2Ω to 11Ω between 4 % too low and 19 % too high. About a short axis
        the change is smaller than that at Ω + ω/4, which is taken there.
        """
        speeds = np.linalg.norm(ω, axis=1)
        isotropic = np.ptp(np.linalg.eigvalsh(self.inertia)) <= 1e-9 * np.max(self.inertia)
        if isotropic and not self._Ω_libration:
            return []
        axes = ω / np.where(speeds > 0, speeds, 1.0)[:, None]
        I_s = np.einsum('ni,ij,nj->n', axes, self.inertia, axes)
        I_p = (np.trace(self.inertia) - I_s) / 2
        Ω4 = float(np.mean((self._Ω_libration + np.maximum(0.75 - I_s / (2 * I_p), 0.25) * speeds)**4))
        if Ω4 <= 2 * slower:
            return []
        return [Motion(name, float(np.sqrt(np.mean(speeds**2))), self._Γ_rotation, Ω4, rotation=True)]

    def _check_thermal_rotation(self, method):
        """
        Warns if the integrator changes the energy k_B T/2 of the free rotation about a principal axis by more than 10 %

        The thermal rotation about a principal axis i turns the angular momentum about the other two, j and k, at the root mean
        square rate Ω_i = √(k_B T/I_i)·√(|1 - I_i/I_j||1 - I_i/I_k|). This has two effects on their energy:

        - the stages of a step see other values of the noise of the spin than the end of the step does, and turn the angular
          momentum without keeping its length: the energy rises by the fraction C·Γ_i/√(Γ_j Γ_k)·(Ω_i Δt)²·(1 + 5√(Γ_j Γ_k)Δt)²,
          C = 4 for Kasdin's scheme and 1/4 for Heun's (from their coefficients, and simulated for seven shapes)
        - the numerical damping c·Γ of an oscillation at the present rate z·Ω_i, with c = (z·Ω_i)⁴Δt³/(12 Γ) for Kasdin's scheme
          and z normally distributed: the energy falls to the mean of 1/(1 + c). Heun's scheme heats instead

        From Ω_i Δt ≈ 0.5 a fluctuation of the spin makes the scheme unstable, and the energy runs away.

        Returns True if it warned
        """
        I, axes = np.linalg.eigh(self.inertia)
        Γ = np.einsum('ik,ij,jk->k', axes, self.Γ_rot, axes)
        Δt, C, D = self.Δt, {'vector_4': 4.0, 'vector_2': 0.25}.get(method, 0.0), SCHEMES[method].damping
        z = np.linspace(-6, 6, 1201)
        changes, steps = [0.0], []
        for i, j, k in _AXES:
            Γ_others = np.sqrt(Γ[j] * Γ[k])
            if not Γ_others > 0:
                continue
            acts = min(1.0, Γ_others * self.time_length)        # a change of the energy takes a time 1/Γ
            Ω = np.sqrt(kB * self.trap.gas.T / I[i] * abs((1 - I[i] / I[j]) * (1 - I[i] / I[k])))
            raised = C * Γ[i] / Γ_others * (Ω * Δt * (1 + 5 * Γ_others * Δt))**2
            if raised * acts > ENERGY_LIMIT:
                changes.append(raised)
                steps.append((Ω * Δt, Δt * np.sqrt(ENERGY_LIMIT / raised)))
            c = abs(D) * Ω**4 * Δt**3 / Γ_others
            if 3 * c * acts > ENERGY_LIMIT:
                damped = 1 - np.average(1 / (1 + c * z**4), weights=np.exp(-z**2 / 2))
                changes.append(-damped if D > 0 else 3 * c)
                steps.append((Ω * Δt, Δt * (ENERGY_LIMIT / (3 * c))**(1/3)))
        if steps:
            change = max(changes, key=abs)
            warnings.warn(
                f'{type(self).__name__}: RK_method={method!r} ({SCHEMES[method].name}) does not resolve the free rotation at'
                f' Δt = {Δt:.4g} s: the thermal spin about one axis of the particle turns the angular momentum about the others by'
                f' {max(angle for angle, _ in steps):.2g} rad per step. That {"raises" if change > 0 else "lowers"} their energy by about'
                f' {100 * abs(change):.2g} %, and it runs away from about 0.5 rad on; use Δt ≤ {rounded_down(min(step for _, step in steps))} s',
                LevisimWarning, stacklevel=user_stacklevel(),
            )
        return bool(steps)

    def _check_turn_per_step(self, method, ω=None):
        """
        Warns if the integrator adds more than 10 % to the friction of the angular momentum in the lab frame, with the body-frame
        angular velocities ω of the run, shape (n, 3), or before the run for the thermal rotation alone

        The gas noise acts in the frame of the body, which turns during a step. The stages of the step see other values of the
        noise than its end does, so the angular momentum is not turned exactly about itself. Its length is right, and so is the
        thermal energy, but its direction in the lab is lost faster than by friction alone, by the fraction ::

            (ω_th Δt)²·(A (ω_th Δt)² + B (ω_d Δt)²),   ω_th² = k_B T/I

        with the root mean square ω_d of the rotation that the particle has besides the thermal one; A = 2.7 and B = 0.43 for
        Kasdin's scheme, 0.26 and 0.04 for Heun's (simulated for spheres, with ω_d up to 10 ω_th from a torque).

        Returns True if it warned
        """
        A, B = {'vector_4': (2.7, 0.43), 'vector_2': (0.26, 0.04)}.get(method, (0.0, 0.0))
        thermal = kB * self.trap.gas.T * np.mean(1 / np.linalg.eigvalsh(self.inertia))
        driven = 0.0 if ω is None else max(np.mean(np.sum(ω**2, axis=1)) - 3 * thermal, 0.0)
        excess = thermal * (A * thermal + B * driven) * self.Δt**4
        acts = min(1.0, np.trace(self.Γ_rot) / 3 * self.time_length)       # the direction takes a time 1/Γ to change
        if excess * acts <= ENERGY_LIMIT:
            return False
        warnings.warn(
            f'{type(self).__name__}: RK_method={method!r} ({SCHEMES[method].name}) does not resolve the rotation at'
            f' Δt = {self.Δt:.4g} s: the particle turns by {np.sqrt(3 * thermal + driven) * self.Δt:.2g} rad per step (root mean'
            f' square). With the noise of the gas, its angular momentum in the lab then decays {100 * excess:.2g} % faster than'
            ' friction alone would make it: a torque spins the particle up less, and the lines in the spectrum of its rotation are too'
            f' broad; use Δt ≤ {rounded_down(self.Δt * (ENERGY_LIMIT / (excess * acts))**0.25)} s',
            LevisimWarning, stacklevel=user_stacklevel(),
        )
        return True

    def _check_spin_of_the_run(self, X):
        """
        Warns, as `_check_time_step` does for the initial state and the thermal rotation, if the particle has been spun up during
        the run, by circularly polarised light or an external torque: from its angular velocities at 10 000 times or fewer
        """
        if not np.all(np.isfinite(X[-1])):
            return
        ω = self.angular_velocities_body(X[::max(1, len(X) // 10_000)])
        motions = self._spin_motion(ω, 'rotation during the run', self._largest_Ω4)
        method = getattr(self.RK_method, 'name', self.RK_method)
        if motions and check_time_step(type(self).__name__, method, self.Δt, self.time_length, motions, instead=''):
            return
        if self.gas_damping and self.gas_noise and not self._told_about_rotation:
            self._check_turn_per_step(method, ω)

    def _check_recoil(self, S_p, S_L):
        """
        Warns if the photon recoil that the run leaves out, with the force noise S_p [N²/Hz] and the torque noise S_L [(N·m)²/Hz] in
        the frame of the body, would add more than 10 % to the energy of a motion at the end of the run (`warn_of_missing_recoil`)
        """
        if not (np.any(S_p) or np.any(S_L)):
            return
        R0 = quaternion_to_rotation_matrix(self.q_reference)
        r, p, L = self.X0[:3], self.X0[3:6], self.X0[10:]
        Ω = np.nan_to_num([self.trap.Ωj[axis] for axis in 'xyz'])
        Γ = np.concatenate([np.diag(R0 @ self.Γ_cm @ R0.T + np.diag(self.Γ_feedback) + self.Γ_field), np.diag(self.Γ_rot)])
        inertia = np.concatenate([np.full(3, self.m), np.diag(self.inertia)])
        tilt = 0.0      # energy of the initial orientation in the light, above that of the best aligned one
        for tweezer, α, ê in self._optics:
            α = R0 @ np.real(α + α.conj().T) @ R0.T / 2
            aligned, now = np.linalg.eigvalsh(α)[-1], np.real(np.vdot(ê, α @ ê))
            tilt += tweezer.E0**2 / 4 * (aligned - now if aligned - now > 1e-12 * abs(aligned) else 0.0)
        energy = np.concatenate([p**2 / (2*self.m) + self.m * Ω**2 * r**2 / 2, tilt + L**2 / (2*np.diag(self.inertia))])
        recoil = np.concatenate([np.diag(S_p), np.diag(S_L)])
        included = np.concatenate([np.diag(self.momentum_noise_psd), np.diag(self.angular_momentum_noise_psd)])
        warn_of_missing_recoil(
            type(self).__name__, np.where(included > 0, recoil, 0.0),
            included + noise_of_initial_energy(energy, inertia, Γ, self.time_length),
            [*(f'along {axis}' for axis in 'xyz'), *(f"about the particle's axis {axis}" for axis in ('x', 'y', 'z'))],
            'use recoil=True to include it (recoil=False leaves it out without this warning)',
        )

    def _check_forces_of_the_trap(self):
        """
        Warns that neither the measured frequencies of the trap (override_Ω_dict) nor the summed forces of a subclass of
        `Trap` replace the forces of its elements
        """
        name = replaced(self.trap, Trap, ('field_force', 'F_scattering', 'F_photon_recoil'))
        if name:
            warnings.warn(
                f"RigidBodySimulation sums the forces of the trap's elements and leaves out {type(self.trap).__name__}.{name}:"
                ' put this force in a ForceElement, which every simulation adds',
                LevisimWarning, stacklevel=user_stacklevel(),
            )
        measured = self.trap.override_Ω_dict
        if not measured:
            return
        finite_size = (
            '; only the finite-size torque takes its curvature from them'
            if self.finite_size_torque and all(axis in measured for axis in 'xyz') else ''
        )
        warnings.warn(
            f"RigidBodySimulation integrates the forces and torques of the trap's elements, not its measured frequencies"
            f' (override_Ω_dict: {", ".join(measured)}){finite_size}. The motion has the frequencies of the elements: choose their'
            f' parameters, e.g. the power and the waists of the tweezer, so that they give the measured ones',
            LevisimWarning, stacklevel=user_stacklevel(),
        )

    # ------------------------------------------------------------------------------------------
    # hooks of StochasticSimulation
    # ------------------------------------------------------------------------------------------
    def initial_state(self):
        return self.X0

    @staticmethod
    def project_state(X):
        """Renormalises the quaternion after every step"""
        X = X.copy()
        X[6:10] = X[6:10] / np.sqrt(X[6]**2 + X[7]**2 + X[8]**2 + X[9]**2)
        return X

    def forces_and_torques(self, t, X):
        """
        Lab-frame force F [N] and body-frame torque τ_b [N·m] on the particle in the state X at time t
        (from the elements and the external callables; no gas friction). The time loop adds the kicks
        as their mean force over each step instead, see drift and step_impulse
        """
        r = X[0:3]
        q = X[6:10]
        R = _rotation_matrix(q / np.sqrt(q @ q))
        F = np.zeros(3)
        τ_b = np.zeros(3)
        factor = 1.0
        if len(self.parametric_feedback):
            ω_lab = R @ (self.inertia_inverse @ X[10:13])
            for gain, bx, by, bz, ex, ey, ez, η_max in self.parametric_feedback:
                n = R @ np.array([bx, by, bz])
                e = np.array([ex, ey, ez])
                s = e @ n
                ṡ = e @ _cross(ω_lab, n)
                factor = factor + min(max(gain * s * ṡ, -η_max), η_max)
        if self.power_modulation is not None:
            factor = factor + float(self.power_modulation(t, X))
        factor = max(factor, 0.0)
        if self.finite_size_torque:
            k_fs, S_fs = self._fs_k, R @ self._fs_S_body @ R.T
        for (tweezer, α_body, e), (own_force, own_torque), k_per_α in zip(self._optics, self._own_optics, self._fs_k_per_α):
            x, y, z = r
            amplitude2 = factor * tweezer.E_field_amplitude(x, y, z)**2
            u = R.T @ e  # the polarisation in the body frame
            v = α_body @ u
            # ê*·α_lab·ê = u*·α_body·u; the gradient force of levisim's Tweezer.force
            a = float(np.real(np.conj(u) @ v))
            if own_force:
                F = F + factor * self.trap.element_force(tweezer, x, y, z, t)
            else:
                U = -(a / 2) * amplitude2
                wx, wy, wz = tweezer.wx(z), tweezer.wy(z), tweezer.wz(z)
                ellipse = tweezer.ellipse(x, y, z)
                F = F + np.array([
                    0.5 * (4 * x / wx**2) * U,
                    0.5 * (4 * y / wy**2) * U,
                    0.5 * (4 * z / wz**2) * U * (1 - 2 * ellipse),
                ])
            if own_torque:
                τ_b = τ_b + factor * (R.T @ np.asarray(tweezer.torque(r, t, self.particle, orientation=q), dtype=float))
            else:
                # τ_b = Rᵀ·[½Re(p* × E) - c Im(p* × p)] = ‖E‖²·[½Re(v* × u) - c Im(v* × v)], v = α_body u
                τ_b = τ_b + amplitude2 * (
                    0.5 * np.real(_cross(np.conj(v), u)) - tweezer.k**3 / (12 * π * ε0) * np.imag(_cross(np.conj(v), v))
                )
            if self.finite_size_torque:
                k_fs = k_fs + a * k_per_α
                # change of a = u*·α_body·u with a rotation about each body axis, from the Hermitian part of α_body
                da = np.real(_cross(np.conj(v + np.conj(α_body).T @ u), u))
                τ_b = τ_b - 0.5 * factor * np.trace(k_per_α @ S_fs) * da
        if self.other_elements:
            orientation = q / np.sqrt(q @ q)
            for element in self.other_elements:
                if id(element) in self._kicks:
                    continue
                if getattr(element, 'orientation_dependent_force', False):
                    F = F + np.asarray(element.force(r, t, self.particle, orientation=orientation), dtype=float)
                elif id(element) in self._recoil_optics:
                    tw = element.tweezer
                    α_body, e = self._recoil_optics[id(element)]
                    u = R.T @ e
                    im_α = float(np.imag(np.conj(u) @ (α_body @ u)))
                    x, y, z = r
                    phase_gradient = tw.k - tw.zR / (tw.zR**2 + z**2)
                    scale = factor if tw in self.tweezers else 1.0
                    Fz = 0.5 * im_α * scale * tw.E_field_amplitude(x, y, z)**2 * phase_gradient
                    F = F + np.array([0.0, 0.0, Fz])
                else:
                    F = F + (factor if id(element) in self._dark_foci else 1.0) * self.trap.element_force(element, *r, t)
                τ = np.asarray(element.torque(r, t, self.particle, orientation=orientation), dtype=float)
                if np.any(τ):
                    τ_b = τ_b + R.T @ τ
        if self.finite_size_torque:
            τ_b = τ_b + factor * (R.T @ finite_size_torque(k_fs, S_fs))
            if np.any(self._fs_k_magnetic):
                τ_b = τ_b + R.T @ finite_size_torque(self._fs_k_magnetic, S_fs)
        τ_lab = np.zeros(3)
        if self.torque_drive is not None:
            d = self.torque_drive
            τ_lab = τ_lab + d['offset'] + d['amplitude'] * np.cos(d['ω'] * t + d['phase'])
        if self.angular_damping is not None:
            τ_lab = τ_lab - self.angular_damping * (R @ X[10:13])
        if self.torque_drive is not None or self.angular_damping is not None:
            τ_b = τ_b + R.T @ τ_lab
        if self.external_force is not None:
            F = F + np.asarray(self.external_force(t, X), dtype=float)
        if self.external_torque is not None:
            τ_b = τ_b + R.T @ np.asarray(self.external_torque(t, X), dtype=float)
        if not self._without_kicks and self.trap._kicked:
            F = F + np.array([*self.trap.kick_force(t), 0.0])
        return F, τ_b, R

    @property
    def step_impulse(self):
        """
        The change of the state by the trap's kicks between two times, as a callable (t0, t1) ->
        state vector with the momentum of Trap.kick_impulse; None for a trap without kicks
        """
        trap = self.trap
        if not trap._kicked:
            return None

        def impulse(t0, t1):
            dX = np.zeros(13)
            dX[3:5] = trap.kick_impulse(t0, t1)
            return dX
        return impulse

    def drift(self, t, X):
        """The equations of motion without the kicks, which the integrator adds (see step_impulse)"""
        p = X[3:6]
        q = X[6:10]
        L_b = X[10:13]
        self._without_kicks = True
        try:
            F, τ_b, R = self.forces_and_torques(t, X)
        finally:
            self._without_kicks = False
        ω = self.inertia_inverse @ L_b
        if self.feedbacks:
            F = F - self.Γ_feedback * p
        if self._has_field_damping:
            F = F - self.Γ_field @ p
        if self._eddy_currents is not None:
            Ḃ = self._eddy_field_change @ np.concatenate([p / self.m, R @ ω])
            F_eddy, τ_eddy = self._force_and_torque_of_moment(-R @ (self._eddy_moment_tensor @ (R.T @ Ḃ)))
            F = F + F_eddy
            τ_b = τ_b + R.T @ τ_eddy
        dX = np.empty(13)
        dX[0:3] = p / self.m
        dX[3:6] = F - R @ (self.Γ_cm @ (R.T @ p))
        dX[6:10] = _quaternion_rate(q, ω)
        dX[10:13] = τ_b - _cross(ω, L_b) - self.Γ_rot @ L_b
        return dX

    def _force_and_torque_of_moment(self, moment):
        """The force ∇(m·B) and the torque m × B on a moment m of the eddy currents (lab frame)"""
        F_τ = self._eddy_field_change.T @ moment
        return F_τ[:3], F_τ[3:]

    def compiled_integrate(self, integrator, G, S, X0, time_array):
        """The numba loop (levisim.simulation.backends.numba_rigid_body), or None when this configuration needs NumPy"""
        reason = self._compiled_kernel_unsupported_reason(integrator)
        self.compiled_kernel_unsupported = reason or ''
        if reason:
            from levisim.core.logger import logger as _logger
            _logger.debug('RigidBodySimulation runs the NumPy loop: {}', reason)
            return None
        from levisim.simulation.backends.numba_rigid_body import integrate_rigid_body
        return integrate_rigid_body(self, integrator, G, S, X0, time_array)

    def _compiled_kernel_unsupported_reason(self, integrator):
        if integrator.name not in ('vector_4', 'vector_2') or type(integrator).__module__ != 'levisim.simulation.integrators':
            return f'no kernel for the integrator {integrator!r}'
        if self.power_modulation is not None or self.external_torque is not None or self.external_force is not None:
            return 'callables (power_modulation, external_torque, external_force)'
        if self.other_elements or self.trap._kicked:
            return f'force elements {self.other_elements}'
        if self._has_field_damping or np.any(self.field_momentum_noise_psd):
            return 'field element damping or noise'
        if len(self.tweezers) > 1:
            return 'more than one tweezer'
        name = replaced_in_the_loop(self, RigidBodySimulation)
        if name:
            return f'{type(self).__name__} overrides {name}'
        if any(type(tweezer) is not Tweezer for tweezer in self.tweezers) or any(map(any, self._own_optics)):
            return 'a Tweezer or Trap subclass with its own optical force'
        if self.rk_loop_debug:
            return 'rk_loop_debug'
        return None

    def noise_matrix(self):
        S_p_gas, directions_p_gas = independent_noises(self.gas_momentum_noise_psd)
        S_L, directions_L = independent_noises(self.angular_momentum_noise_psd)
        lab_noises = []         # (spectral densities, 6×3 columns of the lab-frame force and torque)
        if self.recoil or np.any(self._lab_force_noise_psd):
            S_p_lab, directions_p_lab = independent_noises(self._lab_force_noise_psd)
            lab_noises.append((S_p_lab, np.vstack([directions_p_lab, np.zeros((3, 3))])))
        eddy = self._eddy_currents
        self._eddy_noise = eddy is not None and eddy.noise_in_simulation and eddy.temperature > 0
        if self._eddy_noise:
            # the fluctuating moment of the thermal currents, from its (body-frame) tensor
            S_m, self._eddy_moments = independent_noises(2 * kB * eddy.temperature * self._eddy_moment_tensor)
            R0 = quaternion_to_rotation_matrix(self.q_reference)
            lab_noises.append((S_m, self._eddy_field_change.T @ R0 @ self._eddy_moments))
        self._noise_psd = np.concatenate([S_p_gas, S_L, *(S for S, _ in lab_noises)])
        G = np.zeros((13, len(self._noise_psd)))
        G[3:6, 0:3] = directions_p_gas
        G[10:13, 3:6] = directions_L
        for k, (_, columns) in enumerate(lab_noises, start=2):
            G[3:6, 3 * k:3 * k + 3] = columns[:3]
            G[10:13, 3 * k:3 * k + 3] = columns[3:]
        self._G_cache = G
        return G

    def noise_apply(self, X, dW):
        """
        Applies the noise matrix at the instantaneous orientation R(q): body-frame translational gas
        noise (columns 0:3) is rotated to the lab frame by R(q), body-frame angular momentum noise
        (columns 3:6) and lab-frame forces (columns 6:9: photon recoil with recoil=True, the trap's directed
        noise, the elements' own noise) are already in their respective frames; the last three columns are for
        the moment of the eddy currents, along axes that turn with the particle.
        """
        G = getattr(self, '_G_cache', None)
        if G is None:
            G = self.noise_matrix()
        q = X[6:10]
        R = _rotation_matrix(q / np.sqrt(q @ q))
        out = np.zeros(13)
        g_body = G[3:6, 0:3] @ dW[0:3]
        out[3:6] = R @ g_body
        out[10:13] = G[10:13, 3:6] @ dW[3:6]
        forces = slice(6, G.shape[1] - 3 * self._eddy_noise)
        out[3:6] += G[3:6, forces] @ dW[forces]
        if self._eddy_noise:
            F_eddy, τ_eddy = self._force_and_torque_of_moment(R @ (self._eddy_moments @ dW[-3:]))
            out[3:6] += F_eddy
            out[10:13] += R.T @ τ_eddy
        return out

    def noise_spectral_densities(self):
        if not hasattr(self, '_noise_psd'):
            self.noise_matrix()
        return self._noise_psd

    def detection_floor_labels(self):
        return 'x', 'y', 'z', 'α', 'β', 'γ'

    def record(self, X):
        self._check_spin_of_the_run(X)
        self.positions = X[:, 0:3]
        self.quaternions = X[:, 6:10]
        self.angles = rotation_vector_between(self.q_reference, self.quaternions)
        self.traces = {}
        for index, axis in enumerate('xyz'):
            values = self.add_detection_floor(X[:, index], axis)
            trace = self.make_trace(values, axis, 'm')
            setattr(self, axis, trace)
            self.traces[axis] = trace
        for index, axis in enumerate(('α', 'β', 'γ')):
            values = self.add_detection_floor(self.angles[:, index], axis)
            trace = self.make_trace(values, axis, 'rad')
            setattr(self, axis, trace)
            self.traces[axis] = trace
        if self.record_angular_velocity:
            ω_lab = self.angular_velocities_lab()
            for index, axis in enumerate(('ωx', 'ωy', 'ωz')):
                self.traces[axis] = self.make_trace(ω_lab[:, index], axis, 'rad/s')

    # ------------------------------------------------------------------------------------------
    # derived quantities of the integrated states
    # ------------------------------------------------------------------------------------------
    def rotation_matrices(self, X=None):
        """R(q) for every recorded state, shape (n, 3, 3)"""
        X = self.X if X is None else np.atleast_2d(X)
        q = X[:, 6:10] / np.linalg.norm(X[:, 6:10], axis=1)[:, None]
        w, x, y, z = q.T
        return np.stack([
            np.stack([1 - 2*(y*y + z*z), 2*(x*y - w*z), 2*(x*z + w*y)], axis=-1),
            np.stack([2*(x*y + w*z), 1 - 2*(x*x + z*z), 2*(y*z - w*x)], axis=-1),
            np.stack([2*(x*z - w*y), 2*(y*z + w*x), 1 - 2*(x*x + y*y)], axis=-1),
        ], axis=-2)

    def lab_directions(self, body_vector, X=None):
        """
        The lab-frame direction R v of a body-frame vector v for every state, shape (n, 3), e.g. the
        symmetry axis of a spheroid (v = (0, 0, 1)): its tilt is the libration even while the
        particle spins freely about that axis, when the rotation vector of the traces mixes the two
        [·]
        """
        return np.einsum('nij,j->ni', self.rotation_matrices(X), np.asarray(body_vector, dtype=float))

    def angular_velocities_body(self, X=None):
        """Body-frame angular velocity ω = I⁻¹ L_b of every state, shape (n, 3) [rad/s]"""
        X = self.X if X is None else np.atleast_2d(X)
        return X[:, 10:13] @ self.inertia_inverse.T

    def angular_velocities_lab(self, X=None):
        """Lab-frame angular velocity R ω of every state, shape (n, 3) [rad/s]"""
        X = self.X if X is None else np.atleast_2d(X)
        return np.einsum('nij,nj->ni', self.rotation_matrices(X), self.angular_velocities_body(X))

    def angular_momenta_lab(self, X=None):
        """Lab-frame angular momentum R L_b of every state, shape (n, 3) [kg·m²/s]"""
        X = self.X if X is None else np.atleast_2d(X)
        return np.einsum('nij,nj->ni', self.rotation_matrices(X), X[:, 10:13])

    def rotational_kinetic_energies(self, X=None):
        """½ L_b·I⁻¹L_b of every state [J]"""
        X = self.X if X is None else np.atleast_2d(X)
        return 0.5 * np.einsum('ni,ni->n', X[:, 10:13], self.angular_velocities_body(X))

    def translational_kinetic_energies(self, X=None):
        """‖p‖²/2m of every state [J]"""
        X = self.X if X is None else np.atleast_2d(X)
        return 0.5 * np.einsum('ni,ni->n', X[:, 3:6], X[:, 3:6]) / self.m

    def quaternion_norm_error(self, X=None):
        """max abs(‖q‖ - 1) over the states [·]"""
        X = self.X if X is None else np.atleast_2d(X)
        return float(np.max(np.abs(np.linalg.norm(X[:, 6:10], axis=1) - 1)))

    def _info_body(self):
        return (
            f'\n    particle = {type(self.particle).__name__}'
            f'\n    gas_damping = {self.gas_damping}, recoil = {self.recoil}'
            f'\n    tweezers = {len(self.tweezers)}, other elements = {self.other_elements}'
        )
