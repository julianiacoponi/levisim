"""
StochasticSimulation: the parts of a stochastic time-domain simulation that do not depend on the
physical system

A subclass describes the system through a small set of hooks (see `StochasticSimulation`); the base
class owns the time axis, the random numbers and their seeding, the chunked noise generation, the
choice of integrator and backend, the recording into `Trace` objects (including a white detection
floor), saving and the summary printed by `info`.
"""

import time
import warnings
from os import makedirs
from os.path import exists

import numpy as np

from levisim.core.logger import logger
from levisim.core.units import (
    megasamples,
    ms,
    μs,
)
from levisim.core.utils import generate_time_array, save_variable_to_pickle
from levisim.core.warnings import LevisimWarning, user_stacklevel
from levisim.data.trace import Trace
from levisim.simulation.backends import (
    BACKENDS,
    resolve_backend,
    unsupported_backend_error,
)
from levisim.simulation.integrators import get_integrator

__all__ = [
    'StochasticSimulation',
]



def _no_hook():
    """Stand-in for an absent optional hook"""


class StochasticSimulation:
    """
    Base class of levisim's stochastic time-domain simulations, dX = F(t, X) dt + G dW

    Common keyword arguments (defaults in brackets)::

        num_samples [1e6]: number of time steps
        Δt [0.1 μs]: time step [s]
        RK_method ['vector_4']: 'vector_4' (Kasdin stochastic RK4), 'vector_2' (improved Euler,
            Heun), 'baoab' (Langevin splitting, where the simulation supports it) or an Integrator
            instance (see levisim.simulation.integrators). 'vector_4' adds a numerical damping
            ≈ Ω⁴Δt³/12 that can dominate gas damping in high vacuum (see `KasdinRK4`). levisim's
            simulations warn when Δt is too long for the motion (see levisim.simulation.time_step)
        seed [None]: None uses numpy's legacy global RandomState (reproducible with np.random.seed);
            an int (or SeedSequence / Generator) uses np.random.default_rng(seed)
        backend ['auto']: 'numpy' (the reference time loop), 'numba' (compiled kernels, needs
            `pip install levisim[fast]`; ImportError without numba) or 'auto' (numba when it is
            installed and the run has at least AUTO_NUMBA_MIN_STEPS = 2¹⁴ steps, NumPy otherwise).
            Both consume the same random numbers; trajectories agree to round-off. With 'auto' a
            configuration without a compiled kernel falls back to NumPy; an explicit 'numba' raises
            UnsupportedBackendError for it instead. self.backend_used says which ran.
        detection_floor [0]: one-sided white noise PSD added to the recorded traces only (a number,
            or a dict per trace label, see `detection_floor_labels`) [trace units²/Hz]
        zero_mean [True]: subtract each trace's mean
        save [False], save_dir ['pickle'], save_description ['default'], save_fmt ['.0e']: pickles the
            finished simulation to save_dir/save_name. The name (`save_name`) has the description, but
            not the seed; a file of the same name is overwritten with a warning
        debug, rk_loop_debug [False]: extra DEBUG logging, and per-step TRACE logging of the loop

    A subclass provides the system through these hooks:

    - `configure(**kwargs)`: read the system's own keyword arguments (called before integration)
    - `initial_state()`: the initial state vector X0
    - `drift(t, X)`: the deterministic part F(t, X)
    - `noise_matrix()`: the constant noise matrix G, shape (len(X0), number of noises)
    - `noise_spectral_densities()`: the two-sided spectral densities S_k of the independent noises
    - `record(X)`: turn the integrated states (shape (num_samples + 1, len(X0))) into Traces,
      using `make_trace` and `add_detection_floor`, and fill `self.traces`
    - optionally `compiled_integrate(integrator, G, S, X0, time_array)`: a compiled time loop that
      consumes the random numbers exactly as `integrator.integrate` does (return None when the
      configuration has no kernel, after setting self.compiled_kernel_unsupported to the reason;
      NumPy is then used with backend='auto' and UnsupportedBackendError raised with 'numba')
    - optionally `step_impulse`: a callable (t0, t1) -> the change of the state between two times by
      impulsive forces that `drift` leaves out (the kicks of a trap), or None (the default); the
      integrators spread it evenly over each step (see Integrator.integrate)
    - optionally `prepare_numpy_loop()` and `release_numpy_loop()`: called just before and just after
      the NumPy time loop (e.g. to resolve the force dispatch once per run instead of once per drift
      evaluation)
    """

    # optional callable X -> X applied after every step (see Integrator.integrate); None: no projection
    project_state = None
    # optional callable (X, dW) -> state_noise applied per step (e.g. RigidBodySimulation rotating noise)
    noise_apply = None
    # optional callable (t0, t1) -> change of the state by impulsive forces (e.g. the kicks of a trap)
    step_impulse = None

    default_num_samples = 1*megasamples
    default_Δt = 0.1*μs

    _base_allowed_kwargs = frozenset({
        'debug', 'rk_loop_debug', 'num_samples', 'Δt', 'RK_method', 'backend',
        'detection_floor', 'seed', 'zero_mean',
        'save', 'save_dir', 'save_description', 'save_fmt',
    })
    # Subclasses declare frozenset of extra kwargs; None means custom user subclass (no strict check).
    _extra_allowed_kwargs: frozenset[str] | None = None

    def __init__(
        self,
        **kwargs,
    ) -> None:
        if type(self) is StochasticSimulation:
            allowed = self._base_allowed_kwargs
        elif self._extra_allowed_kwargs is not None:
            allowed = self._base_allowed_kwargs | self._extra_allowed_kwargs
        else:
            allowed = None
        if allowed is not None:
            unknown = set(kwargs) - allowed
            if unknown:
                raise TypeError(f'{type(self).__name__}() got unexpected keyword argument(s): {sorted(unknown)}')
        self.debug = kwargs.pop('debug', False)
        self.rk_loop_debug = kwargs.pop('rk_loop_debug', False)

        self.num_samples = int(kwargs.get('num_samples', self.default_num_samples))
        self.Δt = float(kwargs.get('Δt', self.default_Δt))
        self.RK_method = kwargs.get('RK_method', 'vector_4')
        self.backend = kwargs.get('backend', 'auto')
        if self.backend not in BACKENDS:
            raise ValueError(f"Unknown backend={self.backend!r}; use 'auto', 'numpy' or 'numba'")
        self.detection_floor = kwargs.get('detection_floor', 0)  # one-sided PSD, units²/Hz
        self.seed = kwargs.get('seed', None)
        self.rng = None if self.seed is None else np.random.default_rng(self.seed)
        self.zero_mean = kwargs.get('zero_mean', True)  # subtract the mean of the time traces from all values

        self.configure(**kwargs)
        self._check_detection_floor()

        self.simulate_dynamics()

        self.save = kwargs.get('save', False)
        self.save_dir = kwargs.get('save_dir', 'pickle')
        self.save_description = kwargs.get('save_description', 'default')
        self.save_fmt = kwargs.get('save_fmt', '.0e')

        if self.save:
            makedirs(self.save_dir, exist_ok=True)
            path = self.save_dir + '/' + self.save_name
            if exists(path):
                warnings.warn(
                    f'{type(self).__name__} overwrites {path}, a run that was saved under the same name before (the seed is not'
                    ' part of the name): pass another save_description to keep both',
                    LevisimWarning, stacklevel=user_stacklevel(),
                )
            save_variable_to_pickle(self, path)

    # ------------------------------------------------------------------------------------------
    # hooks for subclasses
    # ------------------------------------------------------------------------------------------
    def configure(self, **kwargs):
        """Reads the system's own keyword arguments; called before the integration"""

    def initial_state(self):
        """Initial state vector X0"""
        raise NotImplementedError

    def drift(self, t, X):
        """Deterministic part F(t, X) of dX = F(t, X) dt + G dW"""
        raise NotImplementedError

    def noise_matrix(self):
        """Constant noise matrix G of dX = F(t, X) dt + G dW, shape (len(X0), number of noises)"""
        raise NotImplementedError

    def noise_spectral_densities(self):
        """Two-sided spectral densities S_k of the independent noises dW_k (Var dW_k = S_k dt)"""
        raise NotImplementedError

    def record(self, X):
        """Turns the integrated states X into Traces and fills self.traces"""
        raise NotImplementedError

    def compiled_integrate(self, integrator, G, S, X0, time_array):
        """
        A compiled time loop for this configuration, or None if there is none (the NumPy loop is
        then used with backend='auto'; backend='numba' raises UnsupportedBackendError). Must consume
        the random numbers exactly as `integrator.integrate` does. A subclass returning None sets
        self.compiled_kernel_unsupported to the reason, which the error message quotes.
        """
        self.compiled_kernel_unsupported = f'{type(self).__name__} has no compiled time loop'

    # ------------------------------------------------------------------------------------------
    # random numbers
    # ------------------------------------------------------------------------------------------
    def standard_normals(self, shape):
        """
        Standard normal random numbers N(0, 1) of the given shape, drawn from the simulation's
        random number generator

        - `seed=None` (default): numpy's legacy global RandomState (np.random.normal), so runs
          seeded with np.random.seed(...) reproduce the numbers of earlier levisim versions
        - otherwise: a numpy Generator, np.random.default_rng(seed)

        Drawing an array from the legacy RandomState gives the same numbers, in the same (C) order,
        as drawing them one at a time, so pre-generating per chunk does not change the stream.
        [·]
        """
        if self.rng is None:
            return np.random.normal(size=shape)
        return self.rng.standard_normal(shape)

    def _noise_chunks(self, num_steps, num_stages, num_noises, chunk_size=2**15):
        """
        Yields (start_index, normals) where normals has shape (n, num_stages, num_noises), n ≤ chunk_size,
        covering num_steps time steps in order. Keeps memory bounded for long runs.
        """
        for start in range(0, num_steps, chunk_size):
            n = min(chunk_size, num_steps - start)
            yield start, self.standard_normals((n, num_stages, num_noises))

    # ------------------------------------------------------------------------------------------
    # integration
    # ------------------------------------------------------------------------------------------
    @property
    def integrator(self):
        """The Integrator selected by RK_method (raises ValueError for an unknown method)"""
        return get_integrator(self.RK_method)

    def simulate_dynamics(self):
        """
        Integrates dX = F(t, X) dt + G dW from initial_state() with the selected integrator,
        stores the states as self.X and records the traces (see `record`)

        The random numbers for each chunk of time steps are pre-generated (see standard_normals).
        """
        integrator = self.integrator
        X0 = self.initial_state()
        # the noise is additive (G is independent of t, X), so build G once
        G = self.noise_matrix()
        S = self.noise_spectral_densities()
        # the time array has num_samples + 1 entries; the penultimate step fills the final entry
        time_array = self.time_array[:-1]
        logger.info(
            'Simulating {} time steps of Δt = {:.4g} μs ({:.4g} ms) with RK_method={!r}, seed={!r}',
            self.num_samples, self.Δt / μs, self.num_samples * self.Δt / ms, integrator.name, self.seed,
        )
        start_time = time.perf_counter()

        X = None
        self.backend_used = 'numpy'
        if resolve_backend(self.backend, self.num_samples) == 'numba':
            X = self.compiled_integrate(integrator, G, S, X0, time_array)
            if X is None:
                reason = getattr(self, 'compiled_kernel_unsupported', '') or 'no compiled kernel'
                if self.backend == 'numba':
                    raise unsupported_backend_error(type(self).__name__, reason)
                logger.debug('No compiled kernel for this {} configuration ({}): using the NumPy loop',
                             type(self).__name__, reason)
            else:
                self.backend_used = 'numba'
        if X is None:
            # a subclass with a constrained state (RigidBodySimulation) projects after every step
            # or rotates its noise with the instantaneous state, and a trap with kicks adds their
            # impulse per step; keywords are passed only when set
            # so integrators written before them keep working
            extra_kwargs = {}
            if self.project_state is not None:
                extra_kwargs['project'] = self.project_state
            if self.noise_apply is not None:
                extra_kwargs['noise_apply'] = self.noise_apply
            step_impulse = self.step_impulse
            if step_impulse is not None:
                extra_kwargs['impulse'] = step_impulse
            # (looked up with getattr: duck-typed systems that borrow simulate_dynamics may lack them)
            getattr(self, 'prepare_numpy_loop', _no_hook)()
            try:
                X = integrator.integrate(
                    self.drift, G, S, X0, time_array, self.Δt, self._noise_chunks,
                    debug=self.debug, trace_steps=self.rk_loop_debug, **extra_kwargs,
                )
            finally:
                getattr(self, 'release_numpy_loop', _no_hook)()

        elapsed_seconds = time.perf_counter() - start_time
        logger.debug(
            'Integrated {} steps in {:.3f} s ({:.2f} μs per step, {} backend)',
            self.num_samples, elapsed_seconds, 1e6 * elapsed_seconds / max(self.num_samples, 1), self.backend_used,
        )

        if not np.all(np.isfinite(X[-1])):
            step = int(np.argmin(np.isfinite(X).all(axis=1)))
            warnings.warn(
                f'{type(self).__name__}: the run diverged, its state is not finite from step {step} (t = {step * self.Δt:.4g} s) on.'
                " Use a shorter time step or, where it is available, RK_method='baoab'",
                LevisimWarning, stacklevel=user_stacklevel(),
            )
        self.X = X
        self.record(X)

        logger.info(
            'Simulated {} samples ({:.4g} ms) in {:.2f} s: traces {}',
            self.num_samples, self.time_length / ms, time.perf_counter() - start_time, list(self.traces),
        )

    # ------------------------------------------------------------------------------------------
    # recording
    # ------------------------------------------------------------------------------------------
    def make_trace(self, values, label, units):
        """A Trace of `values` sampled every Δt over the simulation, labelled `label` [units]"""
        return Trace(
            values,
            0, self.time_length, self.Δt,
            label, units, self,
            zero_mean=self.zero_mean,
        )

    def detection_floor_labels(self):
        """The labels that a `detection_floor` given as a dict can have (hook; None, the default, accepts any)"""

    def _check_detection_floor(self):
        """Raises ValueError, before the integration, for a `detection_floor` that no trace would get"""
        labels = self.detection_floor_labels()
        if labels is None or not self.detection_floor:
            return
        unknown = [label for label in self.detection_floor if label not in labels] if isinstance(self.detection_floor, dict) else []
        if unknown or not labels:
            raise ValueError(f'detection_floor = {self.detection_floor}: {type(self).__name__} can add one to the traces'
                             f' {list(labels)}{", not to " if unknown else ""}{", ".join(map(repr, unknown))}')

    def detection_floor_for(self, axis):
        """
        One-sided PSD of the white detection (imprecision) noise for a given trace label, one of
        `detection_floor_labels` (e.g. 'x', or 'x1' for the first of several particles). A label that
        is left out of a dict has none
        [m²/Hz for positions]
        """
        if isinstance(self.detection_floor, dict):
            return float(self.detection_floor.get(axis, 0))
        return float(self.detection_floor or 0)

    def add_detection_floor(self, values, axis):
        """
        Adds white measurement noise to a *recorded* trace (never to the integrated state)

        Convention: `detection_floor` G_floor is the one-sided PSD [m²/Hz] of the noise, i.e. the flat
        level it produces far from resonance in a (default, one-sided) SpectralDensityEstimate.
        A white sequence of variance σ² sampled every Δt has one-sided PSD G = 2σ²Δt, hence
        σ = √(G_floor / (2Δt)).
        [m]
        """
        G_floor = self.detection_floor_for(axis)
        if not G_floor:
            return values
        σ_floor = np.sqrt(G_floor / (2 * self.Δt))
        return values + σ_floor * self.standard_normals(values.shape)

    # ------------------------------------------------------------------------------------------
    # time axis
    # ------------------------------------------------------------------------------------------
    @property
    def time_length(self):
        """ Time length of the simulation (seconds) """
        return self.num_samples * self.Δt

    @property
    def min_Δf(self):
        """ Minimum frequency resolution the time trace is capable of producing (Hertz) """
        return 1 / self.time_length

    @property
    def sample_rate(self):
        """ Sample rate of the simulation - how many samples are taken per second? (samples/second) """
        return 1 / self.Δt

    @property
    def Nyquist_frequency(self):
        """
        The Nyquist frequency, a.k.a. the bandwidth of the simulation
        This will be the largest frequency in the spectral density estimate
        NOTE: https://en.wikipedia.org/wiki/Nyquist_frequency
        """
        return self.sample_rate / 2

    @property
    def time_array(self):
        """ Array of all the time steps in the simulation """
        return generate_time_array(0, self.time_length, self.num_samples)

    # ------------------------------------------------------------------------------------------
    # summary and saving
    # ------------------------------------------------------------------------------------------
    @property
    def info_str(self):
        """Summary of the simulation's settings (subclasses append their traces' statistics)"""
        return (
            f'{type(self).__name__}(id={id(self)}'
            f'\n    RK_method = {self.RK_method}'
            f'\n    num_samples = {self.num_samples:.5e}'
            f'\n    Δt = {self.Δt / μs:.5f} μs'
            f'\n'
            f'\n    time_length = {self.time_length / ms:.5f} ms'
            f'\n    sample_rate = {self.sample_rate / 1e6:.5f} MHz'
            f'\n    Nyquist_freq = {self.Nyquist_frequency / 1e6:.5f} MHz'
            f'\n    zero_mean = {self.zero_mean}'
            f'{self._info_body()}'
            f'\n)'
        )

    def _info_body(self):
        """Extra lines of info_str (subclass hook)"""
        return ''

    @property
    def info(self):
        """Prints a summary of the simulation's settings and of its traces"""
        print(self.info_str)

    @property
    def save_name(self):
        """ Returns standardised naming format for the pickle binaries """
        fmt = self.save_fmt
        return (
            f'{self.save_description.replace(" ", "_")}'
            f'_t{format(self.Δt, fmt)}'
            f'_N{format(self.num_samples, fmt)}'
        )
