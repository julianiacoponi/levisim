"""
Tests of the simulation backends: backend selection, the threading policy, and the compiled (numba)
free-space loops against the NumPy reference on identical random numbers

The numba tests are skipped when numba is not installed; the selection tests run either way.
"""
import os
import subprocess
import sys
from inspect import getattr_static
from pathlib import Path

import numpy as np
import pytest

from levisim.core.units import mbar, ms, ns, μm, μs
from levisim.physics import Bead, Feedback, Gas, PaulTrap
from levisim.physics.kick import Kick
from levisim.physics.trap import Trap
from levisim.physics.tweezer import Tweezer
from levisim.simulation import (
    FreeSpaceSimulation,
    MultiParticleFreeSpaceSimulation,
    RigidBodySimulation,
    backends,
)
from levisim.simulation.backends import (
    AUTO_NUMBA_MIN_STEPS,
    choose_threading,
    numba_available,
    resolve_backend,
)

REPO_ROOT = Path(__file__).resolve().parent.parent
Δt = 1e-7
needs_numba = pytest.mark.skipif(not numba_available(), reason='numba is not installed')


@pytest.fixture
def without_numba(monkeypatch):
    """Pretend numba is not installed"""
    monkeypatch.setenv('LEVISIM_DISABLE_NUMBA', '1')
    backends.numba_available.cache_clear()
    yield
    monkeypatch.delenv('LEVISIM_DISABLE_NUMBA')
    backends.numba_available.cache_clear()


def test_backend_keyword_validation():
    with pytest.raises(ValueError, match='backend'):
        FreeSpaceSimulation(num_samples=10, Δt=Δt, seed=1, backend='jax')


def test_numba_backend_without_numba_raises_import_error(without_numba):
    with pytest.raises(ImportError, match=r'levisim\[fast\]'):
        FreeSpaceSimulation(num_samples=10, Δt=Δt, seed=1, backend='numba')
    # 'auto' quietly uses NumPy
    sim = FreeSpaceSimulation(num_samples=AUTO_NUMBA_MIN_STEPS, Δt=Δt, seed=1, backend='auto')
    assert sim.backend_used == 'numpy'


def test_resolve_backend(without_numba):
    assert resolve_backend('numpy', 10**9) == 'numpy'
    assert resolve_backend('auto', 10**9) == 'numpy'
    with pytest.raises(ImportError):
        resolve_backend('numba', 10)


def test_threading_policy():
    """One setup is serial, ensembles thread over the setups"""
    assert choose_threading(1, max_threads=8).axis == 'serial'
    assert choose_threading(16, max_threads=8) == backends.ThreadingPlan('setups', 8)
    assert choose_threading(4096, max_threads=1).axis == 'serial'


def test_import_levisim_does_not_import_numba():
    code = 'import sys, levisim; levisim.FreeSpaceSimulation(num_samples=10, seed=1); print("numba" in sys.modules)'
    env = {**os.environ, 'PYTHONPATH': str(REPO_ROOT), 'LEVISIM_LOG_FILE': '0'}
    result = subprocess.run([sys.executable, '-c', code], capture_output=True, text=True, env=env, cwd=REPO_ROOT, check=True)
    assert result.stdout.strip().splitlines()[-1] == 'False'


def run_both(RK_method, num_samples=AUTO_NUMBA_MIN_STEPS + 1000, seed=3, trap=None, **kwargs):
    """The same seeded simulation with the NumPy and the numba loops"""
    sims = {}
    for backend in ('numpy', 'numba'):
        np.random.seed(11)  # used when seed=None
        sims[backend] = FreeSpaceSimulation(
            trap=trap() if trap else Trap(), num_samples=num_samples, Δt=Δt, seed=seed,
            RK_method=RK_method, backend=backend, **kwargs,
        )
        assert sims[backend].backend_used == backend
    return sims['numpy'], sims['numba']


def max_relative_difference(a, b):
    return np.max(np.abs(a - b)) / np.max(np.abs(a))


def kicked_trap():
    return Trap(photon_recoil=True, kicks=[
        Kick(start=0.5*ms, duration=200*ns, K=20, θ=0.3),
        Kick(start=1*ms, duration=100*ns, K=5, θ=2.0),
        Kick(start=99*ms, K=1),  # never active
    ])


CASES = {
    'default': {},
    'legacy RandomState': {'seed': None},
    'gravity': {'gravity': True, 'gravity_direction': (0, 1, -2)},
    'photon recoil': {'trap': lambda: Trap(photon_recoil=True)},
    'override_Ω_dict': {'trap': lambda: Trap(override_Ω_dict={'x': 2*np.pi*150e3, 'y': 2*np.pi*170e3, 'z': 2*np.pi*40e3})},
    'override_Ω_dict of z': {'trap': lambda: Trap(override_Ω_dict={'z': 2*np.pi*40e3})},
    'directed force': {'trap': lambda: Trap(β=0.3, ψ=0.4)},
    'X0': {'X0': np.array([1e-9, -2e-9, 5e-9, 0, 1e-20, 0])},
    # the kick is in the second block of random numbers; the rf field shakes the particle but leaves it in the trap
    'rf field, kick, three damping rates, more than one block of random numbers': {
        'trap': lambda: Trap(
            fields=[Tweezer(Power=0.2), PaulTrap(V_rf=30.0, Ω_rf=2*np.pi*150e3, r0=0.5e-3), Feedback(2e3, 3e3, 4e3),
                    Kick(start=2**15*Δt + 3*μs, duration=7.3*μs, K=300, θ=0.7)],
            particle=Bead(charge=300), gas=Gas(P=1*mbar), β=0.9, ψ=0.6),
        'num_samples': 2**15 + 500,
    },
    'kicks, recoil, gravity, floor, stored traces': {
        'trap': kicked_trap, 'gravity': True, 'detection_floor': {'y': 1e-27}, 'store_momenta': True, 'store_radial': True,
    },
}


@needs_numba
@pytest.mark.parametrize('RK_method', ['vector_4', 'vector_2', 'baoab'])
@pytest.mark.parametrize('case', list(CASES))
def test_numba_matches_numpy_to_round_off(RK_method, case):
    """
    Same random numbers, same arithmetic: positions agree to ≲ 1e-12 relative (observed ≲ 3e-13; the compiled exp can
    differ from NumPy's in the last bit)
    """
    a, b = run_both(RK_method, **CASES[case])
    assert np.max(np.abs(a.X[:, :3])) < 5*μm, 'the particle has left the trap: no error would show beside such numbers'
    assert max_relative_difference(a.X[:, :3], b.X[:, :3]) < 1e-12
    assert max_relative_difference(a.X[:, 3:], b.X[:, 3:]) < 1e-12
    assert list(a.traces) == list(b.traces)
    for label in a.traces:
        assert max_relative_difference(a.traces[label].values, b.traces[label].values) < 1e-12
    # the kicks record the same applied impulses
    for kick_a, kick_b in zip(a.trap.kicks, b.trap.kicks):
        assert (kick_a.p, kick_a.F0, kick_a.Fx, kick_a.Fy) == (kick_b.p, kick_b.F0, kick_b.Fx, kick_b.Fy)
    # the random stream is consumed identically: the next draw agrees
    if a.rng is not None:
        assert a.rng.standard_normal() == b.rng.standard_normal()


@needs_numba
def test_auto_backend_choice():
    short = FreeSpaceSimulation(num_samples=AUTO_NUMBA_MIN_STEPS - 1, Δt=Δt, seed=1)
    long = FreeSpaceSimulation(num_samples=AUTO_NUMBA_MIN_STEPS, Δt=Δt, seed=1)
    assert short.backend_used == 'numpy'
    assert long.backend_used == 'numba'


class ModifiedPhysics(FreeSpaceSimulation):
    """A subclass that changes the drift, which the compiled kernel cannot know about"""

    def dynamics_vector(self, t, X):
        return 1.01 * super().dynamics_vector(t, X)


@pytest.mark.parametrize('host', [FreeSpaceSimulation, MultiParticleFreeSpaceSimulation, RigidBodySimulation],
                         ids=lambda host: host.__name__)
def test_a_subclass_with_its_own_step_impulse(host):
    """The NumPy loop adds the impulse of each step to the state; the compiled kernels, which cannot, refuse it"""
    from levisim.simulation.backends import UnsupportedBackendError
    P0 = 1e-22  # kg·m/s

    class Pushed(host):
        step_impulse = property(lambda self: lambda t0, t1: P0 * (np.arange(self.initial_state().size) == 3))

    kwargs = {'num_samples': 5, 'Δt': Δt, 'seed': 1}
    difference = Pushed(backend='numpy', **kwargs).X[1:] - host(backend='numpy', **kwargs).X[1:]
    # 5 pushes of the first particle along x, in a trap that has turned the phase by Ω·5Δt < 0.5
    np.testing.assert_allclose(difference[:, 3], P0 * np.arange(1, 6), rtol=0.1)
    if numba_available():
        with pytest.raises(UnsupportedBackendError, match='overrides'):
            Pushed(backend='numba', **kwargs)


@needs_numba
def test_explicit_numba_for_unsupported_configurations_raises():
    from levisim.simulation.backends import UnsupportedBackendError
    with pytest.raises(UnsupportedBackendError, match='overrides dynamics_vector'):
        ModifiedPhysics(num_samples=100, Δt=Δt, seed=1, backend='numba')
    with pytest.raises(UnsupportedBackendError, match='rk_loop_debug'):
        FreeSpaceSimulation(num_samples=100, Δt=Δt, seed=1, backend='numba', rk_loop_debug=True)
    assert FreeSpaceSimulation(num_samples=100, Δt=Δt, seed=1, backend='numba').backend_used == 'numba'


PARTS_OF_THE_LOOP = [
    *((FreeSpaceSimulation, name) for name in (
        'dynamics_vector', 'force_dispatch', 'noise_matrix', 'noise_apply', 'project_state', 'prepare_numpy_loop', 'F_gravity')),
    *((MultiParticleFreeSpaceSimulation, name) for name in ('drift', 'noise_apply', 'project_state', 'interaction_forces')),
    *((RigidBodySimulation, name) for name in ('drift', 'noise_apply', 'project_state', 'noise_spectral_densities')),
    *((Trap, name) for name in ('Ftw', 'Utw', 'F_scattering', 'field_force', 'element_force', 'kick_impulse')),
    *((Tweezer, name) for name in ('force', 'potential', 'wz', 'E_field_amplitude')),
]


def rewritten(attribute):
    """What a subclass has that defines a method or property (or a hook, None in the base class) again, here to the same effect"""
    if isinstance(attribute, property):
        return property(lambda self: attribute.fget(self))
    return lambda self, *args: args[0] if attribute is None else attribute(self, *args)


@needs_numba
@pytest.mark.parametrize('cls, name', PARTS_OF_THE_LOOP, ids=lambda value: getattr(value, '__name__', value))
def test_the_compiled_loops_refuse_a_subclass_that_replaces_a_part_of_them(cls, name):
    """
    They knew only some of the names: a simulation with its own `project_state` or `noise_apply` ran with it up to 16 383
    steps, and without it, in silence, from 16 384 steps on
    """
    from levisim.simulation.backends import UnsupportedBackendError
    own = type('Own', (cls,), {name: rewritten(getattr_static(cls, name))})
    host, kwargs = FreeSpaceSimulation, {}
    if cls in (Trap, Tweezer):
        kwargs['trap'] = own() if cls is Trap else Trap(tweezer=own())
    else:
        host = own
    with pytest.raises(UnsupportedBackendError, match=f'Own overrides {name}|no compiled force for the Own element'):
        host(num_samples=2, Δt=Δt, seed=1, backend='numba', **kwargs)


@needs_numba
def test_auto_keeps_what_a_subclass_does_in_every_step():
    class InAPlane(FreeSpaceSimulation):
        """Holds the particle in the plane z = 0"""
        def project_state(self, X):
            return X * [1, 1, 0, 1, 1, 0]

    sim = InAPlane(num_samples=AUTO_NUMBA_MIN_STEPS, Δt=Δt, seed=1, backend='auto')
    assert sim.backend_used == 'numpy' and not np.any(sim.X[:, [2, 5]]) and np.all(np.std(sim.X[:, :2], axis=0) > 1e-9)


@needs_numba
def test_a_subclass_that_only_changes_what_is_recorded_is_compiled():
    class Heights(FreeSpaceSimulation):
        def record(self, X):
            super().record(X)
            self.highest = X[:, 2].max()

    sim = Heights(num_samples=100, Δt=Δt, seed=1, backend='numba')
    assert sim.backend_used == 'numba' and sim.highest == sim.X[:, 2].max()


@needs_numba
def test_auto_falls_back_to_numpy_for_unsupported_configurations():
    n = AUTO_NUMBA_MIN_STEPS
    modified = ModifiedPhysics(num_samples=n, Δt=Δt, seed=1, backend='auto')
    reference = ModifiedPhysics(num_samples=n, Δt=Δt, seed=1, backend='numpy')
    assert modified.backend_used == 'numpy'
    np.testing.assert_array_equal(modified.X, reference.X)
