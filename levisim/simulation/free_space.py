"""
FreeSpaceSimulation: stochastic Langevin simulation of the motion of a bead in a free-space
tweezer trap (formerly `levisim.data.Simulation`); supports symplectic BAOAB splitting
(Leimkuhler and Matthews, Molecular Dynamics (Springer, 2015), Ch. 7 §7.3; Appl. Math. Res. Express
2013(1), 34-56 (2013)) as well as Kasdin's stochastic Runge-Kutta and Heun schemes.
"""

import warnings

import numpy as np

from levisim.core.constants import kB
from levisim.core.logger import logger
from levisim.core.units import (
    Hz,
    mbar,
    nm,
)
from levisim.core.warnings import LevisimWarning
from levisim.physics.fields.elements import Gravity
from levisim.physics.fields.magnetic import EddyCurrentDamping
from levisim.physics.trap import Trap
from levisim.simulation.base import StochasticSimulation

__all__ = [
    'FreeSpaceSimulation',
]


class FreeSpaceSimulation(StochasticSimulation):
    """
    Tweezer-bead dynamics simulated using a Runge-Kutta (RK) stochastic numerical solver

    Integrates the Langevin equations of motion of a bead in a free-space Trap, ::

        dX = F(t, X) dt + G dW,   X = [x, y, z, px, py, pz]

    (see dynamics_vector and noise_matrix_RK4), and stores the recorded position traces
    self.x, self.y, self.z (Trace instances, also in self.traces).

    Keyword arguments (defaults in brackets)::

        trap [Trap()]: the Trap whose physics is simulated
        num_samples [1e6]: number of time steps
        Δt [0.1 μs]: time step [s]
        X0 [zeros]: initial [x, y, z, px, py, pz]
        (photon recoil is switched on with Trap(photon_recoil=True), see Trap.F_scattering)
        RK_method ['vector_4']: 'baoab' (symplectic Langevin splitting, Leimkuhler and Matthews
            (2015), Ch. 7 §7.3; exact ⟨x²⟩ equipartition and no energy drift in high vacuum),
            'vector_4' (Kasdin 4-stage stochastic RK, 3rd-order deterministic), or 'vector_2'
            (improved Euler / Heun). 'vector_4' damps each axis numerically at Γ_num ≈ Ω⁴Δt³/12,
            which dominates gas damping in high vacuum (≈ 0.2 s⁻¹ along z of the default Trap at
            Δt = 0.1 μs); a UserWarning is issued when Γ < 10 Γ_num on any axis
        seed [None]: None uses numpy's legacy global RandomState (reproducible with np.random.seed);
            an int (or SeedSequence / Generator) uses np.random.default_rng(seed)
        gravity [False]: add the bead's weight m·g along gravity_direction [(-1, 0, 0), i.e. -x];
            it shifts the equilibrium by g/Ωj² (≈ 10 pm in x for the defaults). Internally this is a
            `Gravity` force element (self.gravity_field); a trap may instead hold a Gravity element in
            its fields (not both)
        detection_floor [0]: one-sided white displacement-noise PSD [m²/Hz] added to the recorded
            traces only (a number, or a dict per axis)
        zero_mean [True]: subtract each trace's mean
        store_momenta [False]: also store px, py, pz traces [kg·m/s] (self.px etc., traces 'px', ...)
        store_radial [False]: also store the radial trace r = √(x² + y²) [m] (self.r, traces 'r')
        (a trap with a PaulTrap needs Δt ≤ 1/(20 f_rf), else a UserWarning; its electrode noise is
            added as extra white force noise, see field_noise_modes)
        backend ['auto']: 'auto', 'numpy' or 'numba' (compiled loop, `pip install levisim[fast]`),
            see StochasticSimulation; every option above has a compiled kernel, for a trap whose
            'field' elements are any sum of its tweezer, PaulTraps, MagneticTraps (polynomial,
            current-loop, cuboid or summed sources), HarmonicPotentials and UniformElectricFields
            (or override_Ω_dict), plus feedback, eddy-current damping, kicks, photon recoil and
            gravity; traps with other force elements run the NumPy loop
        save, save_dir, save_description, save_fmt: optional pickling of the instance

    The forces are those of the trap's force elements (`Trap.fields`), added in a fixed order
    (see dynamics_vector). The time axis, seeding, noise generation, integrators and recording are
    shared with every levisim time-domain simulation, see `StochasticSimulation`.
    """

    state_labels = ('x', 'y', 'z', 'px', 'py', 'pz')
    _without_kicks = False  # True while drift evaluates dynamics_vector
    _extra_allowed_kwargs = frozenset({
        'trap', 'X0', 'gravity', 'gravity_direction', 'store_momenta', 'store_radial',
    })

    def configure(self, **kwargs):
        """Reads the trap, initial state and the optional physics (gravity, stored traces)"""
        self.trap = kwargs.get('trap', Trap())
        self.X0 = kwargs.get('X0', np.array([0, 0, 0, 0, 0, 0]))  # initial conditions of [x, y, z, px, py, pz]
        # gravity, off by default; when on, it points along gravity_direction (default -x: in the
        # experiment the tweezer axis is horizontal and, per Antonio, gravity is along negative x)
        self.gravity = bool(kwargs.get('gravity', False))
        gravity_direction = np.asarray(kwargs.get('gravity_direction', (-1, 0, 0)), dtype=float)
        self.gravity_direction = gravity_direction / np.linalg.norm(gravity_direction)
        # the gravity keyword is a Gravity force element added to the trap's own elements
        # (built from the raw direction, which Gravity normalises exactly as above)
        self.gravity_field = Gravity(direction=gravity_direction) if self.gravity else None
        if self.gravity and self.trap.fields_in_group('gravity'):
            raise ValueError(
                'gravity=True would add gravity twice: the trap already holds a Gravity element in its fields'
            )
        self.store_momenta = bool(kwargs.get('store_momenta', False))
        self.store_radial = bool(kwargs.get('store_radial', False))
        self._check_time_step()
        self._check_eddy_current_axes()
        self._check_rf_stability()

    def _check_eddy_current_axes(self):
        """
        Warns if the eddy-current damping tensor has off-diagonal elements (which this simulation leaves out)
        that change the damping rate of a normal mode by more than 10%: in a magnetic trap that is
        tilted against x, y, z. The temperatures stay right, since the noise is that of the same rates
        """
        trap = self.trap
        if trap._harmonic_Ωj:
            return
        for element in trap.fields_of_type(EddyCurrentDamping):
            Γ = element.damping_tensor(trap.bead)
            K = trap.stiffness_tensor
            modes = np.linalg.eigh(0.5 * (K + K.T))[1]
            rates = np.einsum('ik,i,ik->k', modes, [trap.Γx, trap.Γy, trap.Γz], modes)
            left_out = np.einsum('ik,ij,jk->k', modes, Γ - np.diag(np.diag(Γ)), modes)
            if np.any(np.abs(left_out) > 0.1 * rates):
                here, true = (', '.join(f'{rate:.3g}' for rate in values) for values in (rates, rates + left_out))
                warnings.warn(
                    'FreeSpaceSimulation damps the motion along x, y and z with the diagonal of the eddy-current damping'
                    f' tensor, but the axes of this trap are tilted: its normal modes decay at ({here}) s⁻¹ here instead'
                    f' of ({true}) s⁻¹. Turn the field source so that they are x, y and z, or use RigidBodySimulation, which'
                    ' has the full tensor',
                    LevisimWarning, stacklevel=4,
                )

    def _check_rf_stability(self):
        """Warns if the rf field of a PaulTrap drives the simulated particle out of the trap (`Trap` does so when made)"""
        message = self.trap._rf_instability()
        if message:
            warnings.warn(f'FreeSpaceSimulation: {message}', LevisimWarning, stacklevel=4)

    def _check_time_step(self):
        """
        Warns if Δt is longer than an element's max_time_step (a PaulTrap's 1/(20 f_rf)): the
        integrators evaluate an explicitly time-dependent force at their stage times, which is accurate
        only when Δt resolves the drive. For a harmonic trap it also warns when Heun ('vector_2') is
        linearly unstable (Γ < Ω⁴Δt³/4) or when Kasdin's numerical damping ('vector_4',
        Γ_num ≈ Ω⁴Δt³/12) is not small against the physical damping (Γ < 10 Γ_num) on any axis
        """
        method = getattr(self.RK_method, 'name', self.RK_method)
        heun = method == 'vector_2'
        for element in self.trap.fields:
            Δt_max = element.max_time_step(self.trap.bead)
            if Δt_max is None:
                continue
            if self.Δt > Δt_max:
                warnings.warn(
                    f'FreeSpaceSimulation: Δt = {self.Δt:.4g} s does not resolve {element.label}: use '
                    f'Δt ≤ {Δt_max:.4g} s (20 steps per rf period or more)',
                    UserWarning,
                    stacklevel=4,
                )
            elif heun and self.Δt > Δt_max / 5:
                warnings.warn(
                    f"FreeSpaceSimulation: RK_method='vector_2' (Heun, second order) shifts the secular "
                    f'frequency of a {element.label} by ~1.6% at 20 steps per rf period: use '
                    f"RK_method='baoab', RK_method='vector_4', or Δt ≤ {Δt_max / 5:.4g} s (100 steps per period)",
                    UserWarning,
                    stacklevel=4,
                )
        if method in ('vector_2', 'vector_4') and (self.trap.override_Ω_dict or self.trap.has_optical_field):
            Ωj = self.trap.Ωj
            Γj = {'x': self.trap.Γx, 'y': self.trap.Γy, 'z': self.trap.Γz}
            if heun:
                unstable = [
                    axis for axis in 'xyz'
                    if Ωj[axis] > 0 and Γj[axis] < 0.25 * (Ωj[axis] ** 4) * (self.Δt ** 3)
                ]
                if unstable:
                    warnings.warn(
                        f"FreeSpaceSimulation: RK_method='vector_2' (Heun) is linearly unstable on axis "
                        f"{', '.join(unstable)} (Γ < (1/4) Ω⁴ Δt³ at Δt = {self.Δt:.4g} s); use "
                        f"RK_method='baoab' or a smaller Δt",
                        UserWarning,
                        stacklevel=4,
                    )
            else:
                # Kasdin's scheme damps an oscillator numerically at Γ_num ≈ Ω⁴ Δt³ / 12 (see
                # KasdinRK4), so the stationary energy is ≈ kT Γ / (Γ + Γ_num)
                Γ_num = {axis: Ωj[axis] ** 4 * self.Δt ** 3 / 12 for axis in 'xyz'}
                drained = [axis for axis in 'xyz' if Ωj[axis] > 0 and Γj[axis] < 10 * Γ_num[axis]]
                if drained:
                    details = ', '.join(
                        f'{axis}: Γ = {Γj[axis]:.3g} s⁻¹, Γ_num = {Γ_num[axis]:.3g} s⁻¹' for axis in drained
                    )
                    warnings.warn(
                        f"FreeSpaceSimulation: RK_method='vector_4' (Kasdin) adds a numerical damping "
                        f'Γ_num ≈ Ω⁴ Δt³ / 12 not small against the physical damping Γ at Δt = {self.Δt:.4g} s '
                        f'({details}): the stationary energy is ≈ kT Γ / (Γ + Γ_num), below equipartition; '
                        f"use RK_method='baoab' or a smaller Δt",
                        UserWarning,
                        stacklevel=4,
                    )

    # ------------------------------------------------------------------------------------------
    # system hooks of StochasticSimulation
    # ------------------------------------------------------------------------------------------
    def initial_state(self):
        """Initial [x, y, z, px, py, pz] [m, m, m, kg·m/s, kg·m/s, kg·m/s]"""
        return self.X0

    def drift(self, t, X):
        """
        Deterministic part of the equations of motion (dynamics_vector) without the kicks, which the
        integrator adds as their mean force over each step, see step_impulse
        """
        self._without_kicks = True
        try:
            return self.dynamics_vector(t, X)
        finally:
            self._without_kicks = False

    @property
    def step_impulse(self):
        """
        The change of the state by the trap's kicks between two times, as a callable (t0, t1) ->
        [0, 0, 0, p_x, p_y, 0] with the momentum of Trap.kick_impulse; None for a trap without kicks
        """
        trap = self.trap
        if not trap.kicks:
            return None
        if type(trap).kick_force is not Trap.kick_force and type(trap).kick_impulse is Trap.kick_impulse:
            raise TypeError(
                f'{type(trap).__name__} overrides kick_force: override kick_impulse(t0, t1) as well, which '
                f'the simulation uses for its time steps'
            )

        def impulse(t0, t1):
            p_x, p_y = trap.kick_impulse(t0, t1)
            return np.array([0.0, 0.0, 0.0, p_x, p_y, 0.0])
        return impulse

    def noise_matrix(self):
        """
        Constant noise matrix G, see noise_matrix_RK4 [·]; with elements whose noise enters the
        simulation (noise_in_simulation, e.g. a PaulTrap's electrode noise) one more column per
        principal axis of their summed force noise (see field_noise_modes)
        """
        G = self.noise_matrix_RK4(0, self.X0)
        modes = self.field_noise_modes()
        if modes is None:
            return G
        _, directions = modes
        extra = np.vstack([np.zeros((3, directions.shape[1])), directions])
        return np.hstack([G, extra])

    def noise_spectral_densities(self):
        """
        Two-sided force spectral densities of the four independent noises (thermal x, y, z and
        directed), (Sth,x, Sth,y, Sth,z, Sdir) (Sth on every axis for a sphere, Trap.Sth_j for a
        non-spherical particle whose gas damping differs between axes), followed by those of the
        elements' simulated noise, if any (see field_noise_modes)
        [N²/Hz]
        """
        Sth = self.trap.Sth_j
        S = np.array([Sth['x'], Sth['y'], Sth['z'], self.trap.Sdir])
        modes = self.field_noise_modes()
        if modes is None:
            return S
        return np.concatenate([S, modes[0]])

    def field_noise_modes(self):
        """
        The force noise of the elements with noise_in_simulation (a PaulTrap's electrode noise), as
        independent white noises: (spectral densities λ_k [N²/Hz], unit directions as the columns of a
        3×K array) from the eigen-decomposition of the summed two-sided 3×3 matrix; None if there is
        none, which leaves G and S (and so the random-number stream) exactly as without such elements
        """
        elements = [element for element in self.trap.fields if element.noise_in_simulation]
        if not elements:
            return None
        S = sum(np.asarray(element.noise(self.trap.bead), dtype=float) for element in elements)
        if not np.any(S):
            return None
        λ, U = np.linalg.eigh(0.5 * (S + S.T))
        keep = λ > 1e-12 * np.max(np.abs(λ))
        return λ[keep], U[:, keep]

    def record(self, X):
        """
        Stores the position traces x, y, z (plus the detection floor, if any), and optionally the
        momenta and the radial distance, as Trace instances in self.traces
        """
        self.position_values = {
            'x': self.add_detection_floor(X[:, 0], 'x'),
            'y': self.add_detection_floor(X[:, 1], 'y'),
            'z': self.add_detection_floor(X[:, 2], 'z'),
        }

        units = 'm'
        self.x, self.y, self.z = (
            self.make_trace(self.position_values[axis], axis, units)
            for axis in ('x', 'y', 'z')
        )

        self.traces = {
            'x': self.x,
            'y': self.y,
            'z': self.z,
        }

        if self.store_momenta:
            # the momenta are the integrated state: no detection floor is added to them
            self.px, self.py, self.pz = (
                self.make_trace(X[:, index], axis, 'kg·m/s')
                for index, axis in ((3, 'px'), (4, 'py'), (5, 'pz'))
            )
            self.traces.update({'px': self.px, 'py': self.py, 'pz': self.pz})

        if self.store_radial:
            # radial distance from the beam axis, from the recorded x, y (i.e. including any floor)
            self.r = self.make_trace(
                np.hypot(self.position_values['x'], self.position_values['y']), 'r', units,
            )
            self.traces['r'] = self.r

    def compiled_integrate(self, integrator, G, S, X0, time_array):
        """
        The numba time loop (levisim.simulation.backends.numba_free_space), or None when this
        configuration must use the NumPy loop: a subclass that overrides the physics methods, a Trap
        or Tweezer subclass that overrides the forces, a custom integrator, or rk_loop_debug
        """
        reason = self._compiled_kernel_unsupported_reason(integrator, G, X0)
        self.compiled_kernel_unsupported = reason
        if reason:
            logger.debug('FreeSpaceSimulation: NumPy loop instead of numba ({})', reason)
            return None
        from levisim.simulation.backends.numba_free_space import integrate_free_space
        return integrate_free_space(self, integrator, G, S, X0, time_array)

    def _compiled_kernel_unsupported_reason(self, integrator, G, X0):
        """Why the compiled kernel cannot reproduce this configuration ('' if it can)"""
        from levisim.physics.tweezer import Tweezer
        from levisim.simulation.integrators import BAOAB, Heun, KasdinRK4
        cls = type(self)
        for name in ('dynamics_vector', 'drift', 'step_impulse', 'noise_matrix', 'noise_matrix_RK4',
                     'noise_spectral_densities', 'initial_state', 'F_gravity'):
            if getattr(cls, name) is not getattr(FreeSpaceSimulation, name):
                return f'{cls.__name__} overrides {name}'
        reason = self._compiled_kernel_unsupported_fields()
        if reason:
            return reason
        checks = [(self.trap, Trap, ('Ftw', 'Utw', 'F_scattering', 'F_photon_recoil', 'field_force',
                                     'kick_force', 'kick_impulse', 'element_force'))]
        if self.trap.has_optical_field:
            checks.append((self.trap.tweezer, Tweezer, ('w', 'wx', 'wy', 'wz', 'ellipse', 'E_field_amplitude')))
        for obj, base, names in checks:
            for name in names:
                if getattr(type(obj), name) is not getattr(base, name):
                    return f'{type(obj).__name__} overrides {name}'
        if type(integrator) not in (KasdinRK4, Heun, BAOAB):
            return f'no compiled kernel for {integrator!r}'
        if self.rk_loop_debug:
            return 'rk_loop_debug logs every step'
        if np.ndim(G) != 2 or np.shape(G)[0] != 6 or np.shape(G)[1] < 4 or len(X0) != 6:
            return 'unexpected state or noise dimensions'
        return ''

    def _compiled_kernel_unsupported_fields(self):
        """
        Why the trap's force elements are outside the compiled kernel's set ('' if inside)

        The kernel knows one Gaussian-beam tweezer (or override_Ω_dict in its place), any sum of the
        'field' elements with a compiled force (the trap's tweezer, PaulTrap, MagneticTrap with
        polynomial, current-loop, cuboid or summed sources, HarmonicPotential and
        UniformElectricField, see `levisim.simulation.backends.numba_elements`), any Feedback and
        EddyCurrentDamping elements (through Γx, Γy, Γz), kicks, one PhotonRecoil of the trap
        tweezer, and gravity.
        """
        from levisim.physics.fields.elements import Feedback, Gravity, PhotonRecoil
        from levisim.physics.kick import Kick
        trap = self.trap
        if not trap._harmonic_Ωj and not trap._element_plan['single_tweezer']:
            from levisim.simulation.backends.numba_elements import unsupported_reason
            reason = unsupported_reason([trap], [trap.fields_in_group('field')])
            if reason:
                return reason
        for element in trap.fields:
            if element.simulation_group == 'field':
                continue
            if type(element) not in (Feedback, Kick, PhotonRecoil, Gravity, EddyCurrentDamping):
                return f'no compiled kernel for the {element.label} element'
        recoils = trap.fields_of_type(PhotonRecoil)
        if recoils and (len(recoils) > 1 or recoils[0].tweezer is not trap.tweezer):
            return 'the compiled kernel supports one PhotonRecoil of the trap tweezer only'
        return ''

    # ------------------------------------------------------------------------------------------
    # physics
    # ------------------------------------------------------------------------------------------
    def prepare_numpy_loop(self):
        """
        Resolves the force dispatch of dynamics_vector once for the NumPy time loop (see
        `force_dispatch`): edits to `trap.fields` (or to the trap's damping, gravity,
        override_Ω_dict, or its tweezer's E0, waists, zR and polarisability) made while the loop runs
        are ignored until the next run
        """
        self._numpy_loop_dispatch = self.force_dispatch()

    def release_numpy_loop(self):
        """Drops the per-run force dispatch, so that later direct calls see the trap as it is then"""
        self._numpy_loop_dispatch = None

    def force_dispatch(self):
        """
        The per-run plan of dynamics_vector, a dict: the mass m, the damping rates Γx, Γy, Γz, the
        'field' force as a callable (x, y, z, t) -> (Fx, Fy, Fz), the kick force callable (or None),
        the photon recoil callable (or None) and the total gravity force (or None)

        For a plain Trap and Tweezer the tweezer force and its photon recoil are bound with the
        tweezer's constants (E0, zR, waists, Re and Im α_eff) read once, and the beam profile w(z) is
        evaluated once per call instead of eight times; this is where most of the saving is (30-42% of
        the NumPy step). During a NumPy time loop the plan is built once (`prepare_numpy_loop`); a direct call of
        dynamics_vector outside a run builds it afresh, so it always sees the current trap. The
        arithmetic is that of the per-call dispatch it replaces, so seeded trajectories are unchanged
        bit for bit.
        """
        trap = self.trap
        plan = trap._element_plan
        m = trap.bead.m
        harmonic = trap._harmonic_Ωj
        if harmonic:
            # -m·Ωj²·j, with the product -m·Ωj² formed exactly as the expression -m * Ωj**2 * j does
            cx, cy, cz = (-m * (harmonic[axis])**2 for axis in 'xyz')

            def field(x, y, z, t):
                return cx * x, cy * y, cz * z
        elif plan['single_tweezer']:
            field = self._tweezer_force_dispatch(trap)
        else:
            field = self._field_force_dispatch(trap, plan)
        recoil = None
        if plan['recoils']:
            recoils = plan['recoils']
            if (type(trap).F_photon_recoil is Trap.F_photon_recoil and len(recoils) == 1
                    and recoils[0].tweezer is trap.tweezer):
                recoil = self._recoil_force_dispatch(trap)
            else:
                recoil = trap.F_photon_recoil
        gravity = None
        if self.gravity_field is not None or 'gravity' in plan['groups']:
            gravity = self.F_gravity
        return {
            'm': m,
            'Γ': (trap.Γx, trap.Γy, trap.Γz),
            'field': field,
            'kick': trap.kick_force if plan['kicks'] else None,
            'recoil': recoil,
            'gravity': gravity,
        }

    @staticmethod
    def _plain_tweezer(trap):
        """The trap's tweezer if neither the Trap nor the Tweezer class overrides the beam expressions"""
        from levisim.physics.tweezer import Tweezer
        if type(trap).tweezer is not Trap.tweezer:
            return None
        tweezer = trap.tweezer
        if type(tweezer) is not Tweezer:
            return None
        return tweezer

    @classmethod
    def _tweezer_force_dispatch(cls, trap):
        """
        Trap.Ftw as a callable (x, y, z, t) with the tweezer and its constants bound for the run: the
        expressions of Trap.Ftw, Trap.Utw and the Tweezer beam profiles, evaluated in the same order
        (the beam profile w(z) is computed once instead of eight times, with the same value), so the
        force is bit-identical. A Trap or Tweezer subclass that overrides any of them keeps calling
        trap.Ftw.
        """
        tweezer = cls._plain_tweezer(trap)
        if tweezer is None or type(trap).Ftw is not Trap.Ftw or type(trap).Utw is not Trap.Utw:
            Ftw = trap.Ftw

            def field(x, y, z, t):
                return Ftw(x, y, z)
            return field
        re_α = np.real(trap.α_eff)
        E0, zR, wx0, wy0, wz0 = tweezer.E0, tweezer.zR, tweezer.wx0, tweezer.wy0, tweezer.wz0

        def field(x, y, z, t):
            w = np.sqrt(1 + (z / zR)**2)
            wx, wy, wz = wx0 * w, wy0 * w, wz0 * w
            ellipse = (x / wx)**2 + (y / wy)**2
            # Trap.Utw (cycle-averaged) and Trap.Ftw
            U = -(re_α / 4) * ((E0 / w) * np.exp(-ellipse))**2
            return (
                (4 * x / wx**2) * U,
                (4 * y / wy**2) * U,
                (4 * z / wz**2) * U * (1 - 2 * ellipse),
            )
        return field

    @classmethod
    def _recoil_force_dispatch(cls, trap):
        """Trap.F_scattering as a callable (x, y, z), with the tweezer bound for the run (bit-identical)"""
        tweezer = cls._plain_tweezer(trap)
        if tweezer is None or type(trap).F_scattering is not Trap.F_scattering:
            return trap.F_scattering
        half_im_α = 0.5 * np.imag(trap.α_eff)
        E0, zR, k, wx0, wy0 = tweezer.E0, tweezer.zR, tweezer.k, tweezer.wx0, tweezer.wy0

        def recoil(x, y, z):
            phase_gradient = k - zR / (zR**2 + z**2)
            w = np.sqrt(1 + (z / zR)**2)
            E = (E0 / w) * np.exp(-((x / (wx0 * w))**2 + (y / (wy0 * w))**2))
            return half_im_α * E**2 * phase_gradient
        return recoil

    @staticmethod
    def _field_force_dispatch(trap, plan):
        """
        The sum of the 'field' elements' forces as a callable (x, y, z, t), with the arithmetic of
        `Trap.field_force` (the trap's tweezer through Ftw, the others through their `force`) but the
        element lookup done once
        """
        if type(trap).field_force is not Trap.field_force or type(trap).element_force is not Trap.element_force:
            return trap.field_force
        elements = plan['groups'].get('field', [])
        if not elements:
            def no_field(x, y, z, t):
                return (0.0, 0.0, 0.0)
            return no_field
        bead = trap.bead
        tweezer = plan['tweezer']
        tweezer_force = None if tweezer is None else FreeSpaceSimulation._tweezer_force_dispatch(trap)
        forces = []
        for element in elements:
            if element.is_optical and element is tweezer:
                forces.append(lambda x, y, z, t: np.array(tweezer_force(x, y, z, t)))
            else:
                # (Kick is a 'kick' element, never in the 'field' group)
                forces.append(lambda x, y, z, t, force=element.force: force((x, y, z), t, bead))
        first, rest = forces[0], forces[1:]

        def field(x, y, z, t):
            F = first(x, y, z, t)
            for force in rest:
                F = F + force(x, y, z, t)
            return F[0], F[1], F[2]
        return field

    def dynamics_vector(self, t, X):
        """
        Deterministic part of the equations of motion, dX = F(t, X) dt + G dW

        ::

            F = (px/m, py/m, pz/m, Ftw,x - Γx px + F_kick,x, Ftw,y - Γy py + F_kick,y, Ftw,z - Γz pz)

        i.e. Hamilton's equations for ``H = |p|²/2m + Utw(r)``, plus the (gas + feedback) damping and
        the force of any Kicks active at time t (the time loop uses `drift` and `step_impulse`
        instead, so that a kick shorter than a step gives its whole momentum).
        [m/s, m/s, m/s, N, N, N]

        With force elements (`Trap.fields`) the momentum rows are assembled in this fixed order, by
        each element's simulation_group: the sum of the 'field' forces (Ftw above, in the order of
        fields; replaced by -m Ωj² j on all three axes when override_Ω_dict names x, y or z, with the
        calculated Ωj of an axis that it does not name), minus the gas + 'damping' (Feedback)
        damping Γj·pj, plus the 'kick' force; then the 'recoil' force is added to dpz/dt and last the
        'gravity' force. This is the order of the single-tweezer code, so its numbers are unchanged.

        Which elements contribute is resolved by `force_dispatch`: once per run inside the NumPy time
        loop (so edits to `trap.fields` during a run are ignored), afresh on every direct call.
        """
        x, y, z, px, py, pz = X
        dispatch = getattr(self, '_numpy_loop_dispatch', None)
        if dispatch is None:
            dispatch = self.force_dispatch()
        m = dispatch['m']
        Γx, Γy, Γz = dispatch['Γ']
        Ftwx, Ftwy, Ftwz = dispatch['field'](x, y, z, t)

        F_kick_x, F_kick_y = 0, 0
        kick = dispatch['kick']
        if kick is not None and not self._without_kicks:
            # the sum of the kicks active at t (Trap.kick_force)
            F_kick_x, F_kick_y = kick(t)

        dynamics = np.array([
            px / m,
            py / m,
            pz / m,
            Ftwx - Γx*px + F_kick_x,
            Ftwy - Γy*py + F_kick_y,
            Ftwz - Γz*pz,
        ])

        # opt-in forces, added only when enabled so that the default arithmetic is unchanged
        recoil = dispatch['recoil']
        if recoil is not None:
            # scattering force along the beam propagation axis, +z (see Trap.F_scattering)
            dynamics[5] += recoil(x, y, z)
        gravity = dispatch['gravity']
        if gravity is not None:
            # m g ≈ 16.5 aN for the default 1.68 fg bead, along gravity_direction (default -x)
            dynamics[3:] += gravity

        return dynamics

    def noise_matrix_RK4(self, t, X):
        """
        Noise matrix G of the equations of motion dX = F dt + G dW (used by every RK_method)

        ::

                          dynamics                  noise matrix (6 x 4)
            |  dx |   |     px/m     |       |   0      0      0      0     |
            |  dy |   |     py/m     |       |   0      0      0      0     |
            |  dz |   |     pz/m     |       |   0      0      0      0     ||   dWx  |
            |     | = |              | dt +  |                              ||   dWy  |
            | dpx |   | -dU/dx - Γpx |       |   1      0      0    cos(ψ)  ||   dWz  |
            | dpy |   | -dU/dy - Γpy |       |   0      1      0    sin(ψ)  ||  dWdir |
            | dpz |   | -dU/dz - Γpz |       |   0      0      1      0     |

        dWx,y,z and dWdir are four *independent* Wiener processes that carry their physical
        variances, i.e. the (two-sided) force spectral densities Sth and Sdir = β²Sth, whose square
        roots are the force noise floors fth and fdir. The same dWdir enters x and y, weighted by
        cos(ψ) and sin(ψ), which is what correlates the x, y motion (a non-zero Sxy).

        G does not depend on (t, X), i.e. the noise is additive, so the Itô and Stratonovich
        interpretations of the equations of motion coincide.
        [·]
        """
        # this means that there are separate Wiener processes applied to the momenta
        # stemming from the thermal and directed stochastic force noises
        ψ = self.trap.ψ
        return np.array([
            [0, 0, 0, 0],
            [0, 0, 0, 0],
            [0, 0, 0, 0],
            [1, 0, 0, np.cos(ψ)],
            [0, 1, 0, np.sin(ψ)],
            [0, 0, 1, 0],
        ])

    @property
    def gravity_elements(self):
        """
        The Gravity force elements acting in this simulation: the one of the gravity keyword (if on)
        and any 'gravity' elements of the trap's fields
        """
        trap_gravity = self.trap._element_plan['groups'].get('gravity', [])
        if self.gravity_field is None:
            return trap_gravity
        return [self.gravity_field, *trap_gravity]

    @property
    def F_gravity(self):
        """
        Total force of the gravity elements (the bead's weight m·g along gravity_direction with
        gravity=True); with no gravity element, the weight along gravity_direction that gravity=True
        would add
        [N]
        """
        elements = self.gravity_elements
        if not elements:
            return self.trap.bead.weight * self.gravity_direction
        # gravity elements are uniform: the position does not enter
        F = elements[0].force(None, 0.0, self.trap.bead)
        for element in elements[1:]:
            F = F + element.force(None, 0.0, self.trap.bead)
        return F

    def temperature_via_variance(self, axis, Ωj=None):
        """
        Temperature estimated via the variance, using equipartition theorem

        ::

            ½mΩj²〈j²〉 = ½kb*Tj
            〈j²〉= Var(j)
            Therefore expecting T = (mΩ² / kb) * Var(j)
            j = x, y, z

        Ωj may be passed to account for how the simulated frequencies are shifted from the first
        order (harmonic) approximations; by default the Trap's harmonic Ωj is used, and along an axis with
        the rf field of a `PaulTrap` the exact variance of the driven motion (`Trap.equipartition_factor`).
        NOTE: includes the detection floor's variance if one was added to the trace.
        [K]
        """
        if Ωj is None:
            return self.trap.equipartition_factor[axis] * np.var(self.traces[axis].values)
        return self.trap.bead.m * Ωj**2 / kB * np.var(self.traces[axis].values)

    # ------------------------------------------------------------------------------------------
    # summary and saving
    # ------------------------------------------------------------------------------------------
    def _info_body(self):
        return (
            f'\n'
            f'\n    〈x(t)〉 = {np.mean(self.x.values) / nm:.5f} nm'
            f'\n    〈y(t)〉 = {np.mean(self.y.values) / nm:.5f} nm'
            f'\n    〈z(t)〉 = {np.mean(self.z.values) / nm:.5f} nm'
            f'\n'
            f'\n    Var(x) = {np.var(self.x.values) / nm**2:.5f} nm²'
            f'\n    Var(y) = {np.var(self.y.values) / nm**2:.5f} nm²'
            f'\n    Var(z) = {np.var(self.z.values) / nm**2:.5f} nm²'
            f'\n'
            f'\n    σx = {np.std(self.x.values) / nm:.5f} nm'
            f'\n    σy = {np.std(self.y.values) / nm:.5f} nm'
            f'\n    σz = {np.std(self.z.values) / nm:.5f} nm'
            f'\n'
            f'\n    Tx via Var(x) = {self.temperature_via_variance("x"):.5f} K'
            f'\n    Ty via Var(y) = {self.temperature_via_variance("y"):.5f} K'
            f'\n    Tz via Var(z) = {self.temperature_via_variance("z"):.5f} K'
            f'\n'
            f'\n    id(trap)={id(self.trap)}'
        )

    @property
    def save_name(self):
        """ Returns standardised naming format for the pickle binaries """
        kick_str = ''
        if self.trap.kicks:
            kick_str = f'_{len(self.trap.kicks)}_kicks'

        fmt = self.save_fmt
        save_name = (
            f'{self.save_description.replace(" ", "_")}'
            f'{kick_str}'
            f'_P{format(self.trap.gas.P / mbar, fmt)}'
            f'_fbx{format(self.trap.Γ_fbx / Hz, fmt)}'
            f'_t{format(self.Δt, fmt)}'
            f'_N{format(self.num_samples, fmt)}'
        )
        return save_name
