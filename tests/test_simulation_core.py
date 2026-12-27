"""
Tests of the simulation core: StochasticSimulation, the integrators, FreeSpaceSimulation and the
deprecated Simulation alias

The free-space physics itself is tested in test_simulation.py and test_trap_physics.py; here the
refactor into levisim.simulation is pinned: identical numbers to the pre-refactor loops, the alias
and its warning, and that the base class and integrators work for a system other than a bead.
"""
import pickle
import warnings

import numpy as np
import pytest

import levisim
from levisim.core.constants import π
from levisim.core.units import kHz, mW, nm
from levisim.core.utils import independent_noises, load_variable_from_pickle
from levisim.data.simulation import Simulation
from levisim.multiphysics.multitrap import MultiTrap
from levisim.multiphysics.utils import shelf
from levisim.physics.bead import Bead
from levisim.physics.fields import Feedback, Gravity, HarmonicPotential, UniformElectricField
from levisim.physics.gas import Gas
from levisim.physics.kick import Kick
from levisim.physics.shapes import Spheroid
from levisim.physics.trap import Trap
from levisim.physics.tweezer import Tweezer
from levisim.simulation import (
    CavitySimulation,
    FreeSpaceSimulation,
    Homodyne,
    MultiParticleFreeSpaceSimulation,
    Position,
    RigidBodySimulation,
    StochasticSimulation,
)
from levisim.simulation.integrators import INTEGRATORS, Heun, KasdinRK4, get_integrator

Δt = 1e-7


def legacy_vector_2(trap, num_samples, Δt, standard_normals):
    """
    The 'vector_2' (Heun) loop exactly as written in levisim 0.1.0 (levisim/data/simulation.py),
    with the trap's default physics (no kicks, gravity or recoil)
    """
    m = trap.bead.m
    ψ = trap.ψ
    G = np.array([[0, 0, 0, 0], [0, 0, 0, 0], [0, 0, 0, 0],
                  [1, 0, 0, np.cos(ψ)], [0, 1, 0, np.sin(ψ)], [0, 0, 1, 0]])

    def dynamics(t, X):
        x, y, z, px, py, pz = X
        Ftwx, Ftwy, Ftwz = trap.Ftw(x, y, z)
        return np.array([px / m, py / m, pz / m, Ftwx - trap.Γx*px, Ftwy - trap.Γy*py, Ftwz - trap.Γz*pz])

    X = np.zeros([num_samples + 1, 6])
    time_array = np.linspace(0, num_samples*Δt, num_samples + 1)[:-1]
    σ = np.sqrt(Δt * np.array([trap.Sth, trap.Sth, trap.Sth, trap.Sdir]))
    chunk = 2**15
    for start in range(0, num_samples, chunk):
        normals = standard_normals((min(chunk, num_samples - start), 1, 4))
        dP = (normals[:, 0, :] * σ) @ G.T
        for k in range(len(normals)):
            n = start + k
            t = time_array[n]
            K1 = dynamics(t, X[n])*Δt + dP[k]
            K2 = dynamics(t + Δt, X[n] + K1)*Δt + dP[k]
            X[n + 1] = X[n] + 0.5 * (K1 + K2)
    return X


@pytest.mark.parametrize('seed', [None, 5])
def test_vector_2_bit_identical_to_0_1_0_loop(seed):
    """Heun regression: the refactored integrator reproduces the 0.1.0 loop bit for bit (across a chunk edge)"""
    trap = Trap(β=0.4, ψ=0.7)
    num_samples = 2**15 + 500
    if seed is None:
        np.random.seed(99)
        X_legacy = legacy_vector_2(trap, num_samples, Δt, lambda shape: np.random.normal(size=shape))
        np.random.seed(99)
    else:
        rng = np.random.default_rng(seed)
        X_legacy = legacy_vector_2(trap, num_samples, Δt, rng.standard_normal)
    sim = FreeSpaceSimulation(trap=trap, num_samples=num_samples, Δt=Δt, RK_method='vector_2', seed=seed,
                              zero_mean=False, backend='numpy')
    assert np.array_equal(sim.X, X_legacy)


def test_simulation_alias_is_a_deprecated_free_space_simulation():
    with pytest.warns(DeprecationWarning, match='FreeSpaceSimulation') as record:
        a = Simulation(num_samples=500, Δt=Δt, seed=3, store_momenta=True)
    assert 'removed in levisim 2.0' in str(record[0].message)
    # standard Python warnings filtering controls suppression
    with warnings.catch_warnings():
        warnings.simplefilter('ignore', DeprecationWarning)
        Simulation(num_samples=10, Δt=Δt, seed=3)
    b = FreeSpaceSimulation(num_samples=500, Δt=Δt, seed=3, store_momenta=True)
    assert isinstance(a, FreeSpaceSimulation) and isinstance(a, StochasticSimulation)
    assert np.array_equal(a.X, b.X)
    assert list(a.traces) == list(b.traces) == ['x', 'y', 'z', 'px', 'py', 'pz']
    assert levisim.Simulation is Simulation
    assert levisim.FreeSpaceSimulation is FreeSpaceSimulation
    assert levisim.data.Simulation is Simulation


def test_free_space_simulation_does_not_warn():
    with warnings.catch_warnings():
        warnings.simplefilter('error', DeprecationWarning)
        FreeSpaceSimulation(num_samples=10, Δt=Δt, seed=1)


def make_options_trap():
    return Trap(photon_recoil=True, kicks=[Kick(start=5*Δt, duration=3*Δt, K=10, θ=0.5)])


@pytest.mark.parametrize('RK_method', ['vector_4', 'vector_2'])
def test_all_options_seeded_and_picklable(RK_method):
    """Every optional feature runs through the base class; the instance pickles and keeps its numbers"""
    kwargs = {
        'num_samples': 300, 'Δt': Δt, 'seed': 2, 'RK_method': RK_method, 'gravity': True,
        'detection_floor': {'x': 1e-27}, 'store_momenta': True, 'store_radial': True,
    }
    a = FreeSpaceSimulation(trap=make_options_trap(), **kwargs)
    b = FreeSpaceSimulation(trap=make_options_trap(), **kwargs)
    assert np.array_equal(a.X, b.X)
    assert set(a.traces) == {'x', 'y', 'z', 'px', 'py', 'pz', 'r'}
    assert a.trap.kicks[0].Fx is not None  # the kick was applied
    c = pickle.loads(pickle.dumps(a))
    assert np.array_equal(c.X, a.X) and np.array_equal(c.r.values, a.r.values)


KICKS = {
    'default start and duration': [dict(K=7, θ=0.4)],
    'shorter than a step': [dict(start=12.34*Δt, duration=0.1*Δt, K=7, θ=0.4)],
    'two and a half steps': [dict(start=12*Δt, duration=2.5*Δt, K=7, θ=0.4)],
    'between the time points': [dict(start=12.34*Δt, duration=5.4*Δt, K=-7, θ=2.1)],
    'overlapping': [dict(start=12.34*Δt, duration=5*Δt, K=7, θ=0.4), dict(start=14.9*Δt, duration=6*Δt, K=4, θ=1.9)],
}


@pytest.mark.parametrize('kicks', KICKS.values(), ids=KICKS.keys())
@pytest.mark.parametrize('host, RK_method, backend', [
    ('free space', 'vector_4', 'numpy'), ('free space', 'vector_4', 'numba'),
    ('free space', 'vector_2', 'numpy'), ('free space', 'vector_2', 'numba'),
    ('free space', 'baoab', 'numpy'), ('free space', 'baoab', 'numba'),
    ('two particles', 'vector_4', 'numpy'), ('two particles', 'baoab', 'numpy'),
    ('rigid body', 'vector_4', 'numpy'), ('rigid body', 'vector_2', 'numpy'),
])
def test_kicks_deliver_their_momentum(host, RK_method, backend, kicks):
    """
    A free particle in vacuum ends with the vector sum of K·pth (cos θ, sin θ), for every start and
    duration of the kicks, integrator and simulator
    """
    if backend == 'numba':
        pytest.importorskip('numba')
    gas = Gas(P=0.0)
    trap = Trap(fields=[Kick(**kick) for kick in kicks], gas=gas, particle=Spheroid(70*nm, 90*nm))
    kwargs = dict(num_samples=40, Δt=Δt, RK_method=RK_method, backend=backend, seed=1)
    if host == 'free space':
        p = FreeSpaceSimulation(trap=trap, **kwargs).X[-1, 3:6]
    elif host == 'two particles':
        at_rest = Trap(fields=[], gas=gas)
        X = MultiParticleFreeSpaceSimulation(traps=[at_rest, trap], **kwargs).X[-1]
        assert not np.any(X[:6])
        p = X[9:12]
    else:
        p = RigidBodySimulation(trap=trap, **kwargs).X[-1, 3:6]
    expected = sum(k['K'] * gas.pth * np.array([np.cos(k['θ']), np.sin(k['θ']), 0]) for k in kicks)
    # the weights of vector_4 add up to 1 - 1.0e-8
    np.testing.assert_allclose(p, expected, rtol=2e-8)
    assert all(kick.p == pytest.approx(kick.K * gas.pth, rel=1e-14, abs=0) for kick in trap.kicks)


@pytest.mark.parametrize('RK_method', ['vector_4', 'vector_2', 'baoab'])
def test_kicked_oscillator_follows_the_exact_response(RK_method):
    """
    A constant force F0 from t0 to t1 on an oscillator at rest gives, for t > t1,
    x = F0/(mΩ²) [cos Ω(t - t1) - cos Ω(t - t0)] and p = F0/Ω [sin Ω(t - t0) - sin Ω(t - t1)]: the
    kick acts in its own steps, not half a step early
    """
    Ω = 20*kHz
    trap = Trap(gas=Gas(P=0.0))
    m = trap.bead.m
    kick = Kick(start=5*Δt, duration=10*Δt, K=100, θ=0.0)
    trap.fields = [HarmonicPotential(m * Ω**2), kick]
    sim = FreeSpaceSimulation(trap=trap, num_samples=60, Δt=Δt, RK_method=RK_method, backend='numpy', seed=1)
    F0 = kick.K * trap.gas.pth / kick.duration
    after, until = Ω * (60*Δt - kick.start), Ω * (60*Δt - kick.end)
    # Heun's phase error is (ΩΔt)²/6 = 3e-5 per radian; half a step is ΩΔt/2 = 6e-3
    assert sim.X[-1, 0] == pytest.approx(F0 / (m * Ω**2) * (np.cos(until) - np.cos(after)), rel=1e-4, abs=0)
    assert sim.X[-1, 3] == pytest.approx(F0 / Ω * (np.sin(after) - np.sin(until)), rel=1e-4, abs=0)


def test_a_trap_that_changes_the_kick_force_must_change_the_impulse_too():
    """The time loop uses kick_impulse, so a subclass with kick_force alone would lose its force silently"""
    class SmoothKicks(Trap):
        def kick_force(self, t):
            return 1e-15, 0.0

    with pytest.raises(TypeError, match='kick_impulse'):
        FreeSpaceSimulation(trap=SmoothKicks(kicks=[Kick()]), num_samples=10, Δt=Δt, seed=1, backend='numpy')


@pytest.mark.parametrize('rate', [
    lambda q: 2*π*1e3 * np.array([[0, 1, 0], [-1, 0, 0], [0, 0, 0]]),   # the magnetic force on a charge
    lambda q: -1e4 * (q[0] / (1*nm))**2 * np.eye(3),                    # a friction that grows with x²
], ids=['magnetic force', 'position-dependent friction'])
def test_baoab_refuses_a_force_that_it_would_leave_out(rate):
    """It reads one friction rate per coordinate from the drift at the start, and left out any other force that depends on p"""
    class WithForce(FreeSpaceSimulation):
        def dynamics_vector(self, t, X):
            dX = super().dynamics_vector(t, X)
            dX[3:] += rate(X[:3]) @ X[3:]
            return dX

    WithForce(num_samples=200, Δt=Δt, seed=1, RK_method='vector_4')
    with pytest.raises(ValueError, match="depends on the momenta in another way .* use RK_method='vector_4'"):
        WithForce(num_samples=200, Δt=Δt, seed=1, RK_method='baoab')


@pytest.mark.parametrize('stray', [(100.0, 0, 0), (0, 150.0, 0), (80.0, -40.0, 90.0), (-60.0, 20.0, 150.0)])
@pytest.mark.parametrize('host', [FreeSpaceSimulation, MultiParticleFreeSpaceSimulation])
def test_baoab_runs_for_a_particle_at_rest_in_its_equilibrium(host, stray):
    """The forces cancel there, and the check above took the rounding errors that they leave for a dependence on p"""
    trap = Trap(gas=Gas(P=0.0), fields=[
        Tweezer(Power=300*mW), Feedback(4*kHz, 5*kHz, 3*kHz), Gravity(), UniformElectricField(stray),
    ], bead=Bead(charge=150))
    X0 = np.concatenate([trap.find_equilibrium(), np.zeros(3)])
    traps = dict(trap=trap) if host is FreeSpaceSimulation else dict(traps=[trap])
    sim = host(num_samples=50, Δt=Δt, X0=X0, RK_method='baoab', backend='numpy', seed=1, **traps)
    np.testing.assert_allclose(sim.X[-1, :3], X0[:3], rtol=0, atol=1e-20)


@pytest.mark.parametrize('RK_method', ['vector_4', 'vector_2', 'baoab'])
def test_every_step_starts_from_the_projected_state(RK_method):
    """N steps with a projection are N runs of one step ('baoab' began each step with the force before the projection)"""
    class TowardsTheCentre(FreeSpaceSimulation):
        def project_state(self, X):
            return X * [0.5, 1, 1, 1, 1, 1]

    kwargs = dict(trap=Trap(gas=Gas(P=0.0), β=0.0), Δt=Δt, seed=1, RK_method=RK_method)
    X = np.array([80*nm, 40*nm, 100*nm, 0, 0, 0])
    sim = TowardsTheCentre(num_samples=5, X0=X, **kwargs)
    for state in sim.X[1:]:
        X = TowardsTheCentre(num_samples=1, X0=X, **kwargs).X[1]
        np.testing.assert_allclose(state, X, rtol=1e-12)


def cavity_simulation(**kwargs):
    mtrap = MultiTrap(num_traps=1, Cartesian_axes_per_trap=2, cavity_kwargs=shelf.DEFAULT_cavity_kwargs, gas_kwargs=shelf.DEFAULT_gas_kwargs)
    return CavitySimulation(mtrap, **{'detection': [Homodyne(), Position('x1', trace_label='x')], **kwargs})


HOSTS = [FreeSpaceSimulation, MultiParticleFreeSpaceSimulation, RigidBodySimulation, cavity_simulation]


@pytest.mark.parametrize('host', HOSTS)
def test_every_simulation_can_be_saved_under_its_description(host, tmp_path, levisim_warnings):
    """The rigid-body simulation ignored save_description, so the second run replaced the first one"""
    def saved(**kwargs):
        return host(num_samples=20, Δt=1e-9, save=True, save_dir=str(tmp_path), **kwargs)

    runs = {description: saved(seed=seed, save_description=description) for seed, description in enumerate(['at 1 mbar', 'at 10 mbar'])}
    assert not [message for message in levisim_warnings if 'overwrites' in message]
    assert len(list(tmp_path.iterdir())) == 2
    for description, run in runs.items():
        assert description.replace(' ', '_') in run.save_name
        loaded = load_variable_from_pickle(str(tmp_path / run.save_name))
        for label, trace in run.traces.items():
            np.testing.assert_array_equal(loaded.traces[label].values, trace.values)
    # the name does not contain the seed: the same description again replaces the file, and says so
    saved(seed=5, save_description='at 1 mbar')
    (message,) = [message for message in levisim_warnings if 'overwrites' in message]
    assert 'at_1_mbar' in message and 'save_description' in message
    assert len(list(tmp_path.iterdir())) == 2


@pytest.mark.parametrize('host, known, unknown', [
    (FreeSpaceSimulation, 'x', 'x1'), (MultiParticleFreeSpaceSimulation, 'x2', 'x'), (RigidBodySimulation, 'β', 'x1'),
    (cavity_simulation, 'x1', 'homodyne'), (cavity_simulation, 'x1', 'y1'),
])
def test_a_detection_floor_for_an_unknown_trace_raises(host, known, unknown):
    """It was left out in silence"""
    G, kwargs = 1e-20, {'num_samples': 2000, 'Δt': 1e-9, 'seed': 3, 'zero_mean': False}
    with pytest.raises(ValueError, match=f"not to '{unknown}'"):
        host(detection_floor={known: G, unknown: G}, **kwargs)
    label = 'x' if host is cavity_simulation else known
    noise = host(detection_floor={known: G}, **kwargs).traces[label].values - host(**kwargs).traces[label].values
    assert np.var(noise) == pytest.approx(G / (2 * 1e-9), rel=0.15, abs=0)


def test_a_detection_floor_without_a_position_record_raises():
    with pytest.raises(ValueError, match='detection_floor'):
        cavity_simulation(num_samples=2, detection=[Homodyne()], detection_floor=1e-20)


class NoisyElectrodes(HarmonicPotential):
    """A harmonic trap whose electrodes add a force noise in a tilted direction"""
    noise_in_simulation = True

    def noise(self, particle):
        n = np.array([1.0, 2.0, -0.5])
        return 1e-41 * (np.outer(n, n) + np.diag([0.5, 0.0, 0.2]))


def tilted_spheroid_run(**kwargs):
    q = np.array([0.8, 0.3, -0.4, 0.2])
    trap = Trap(particle=Spheroid(a=70*nm, b=50*nm, orientation=q / np.linalg.norm(q)), gas=Gas(P=1e3))
    return RigidBodySimulation(trap=trap, recoil=True, num_samples=400, Δt=5e-9, seed=8, **kwargs)


SEEDED_RUNS = {
    'electrode noise': lambda: FreeSpaceSimulation(
        trap=Trap(fields=[NoisyElectrodes.from_frequencies((100*kHz, 120*kHz, 50*kHz), 2e-18)]), num_samples=400, Δt=Δt, seed=8),
    'directed noise in baoab': lambda: FreeSpaceSimulation(trap=Trap(β=1.0, ψ=0.4), num_samples=400, Δt=Δt, seed=8, RK_method='baoab'),
    'rigid body': tilted_spheroid_run,
    'cavity': lambda: cavity_simulation(num_samples=400, seed=8),
    'nonlinear cavity': lambda: cavity_simulation(model='nonlinear', num_samples=400, seed=8),
    'nonlinear cavity, heun': lambda: cavity_simulation(model='nonlinear', integrator='heun', num_samples=400, seed=8),
}


@pytest.mark.parametrize('run', SEEDED_RUNS.values(), ids=SEEDED_RUNS.keys())
def test_a_seeded_run_does_not_depend_on_the_lapack_library(run, monkeypatch):
    """The signs of eigenvectors, and their choice for equal eigenvalues, are arbitrary; runs with correlated noise depended on them"""
    eigh = np.linalg.eigh

    def another_eigh(S):
        w, V = eigh(S)
        V = V * (-1.0)**np.arange(len(w))
        for k in np.flatnonzero(np.diff(w) <= 1e-12 * np.max(np.abs(w))):
            V[:, k:k + 2] = V[:, k:k + 2] @ [[np.cos(0.7), -np.sin(0.7)], [np.sin(0.7), np.cos(0.7)]]
        return w, V

    here = run()
    monkeypatch.setattr(np.linalg, 'eigh', another_eigh)
    there = run()
    for label, trace in here.traces.items():
        np.testing.assert_allclose(there.traces[label].values, trace.values, rtol=0, atol=1e-6 * np.std(trace.values), err_msg=label)


def test_independent_noises_add_up_to_their_spectral_densities():
    rng = np.random.default_rng(4)
    for scale in (1.0, 1e-42):
        A = scale * rng.normal(size=(3, 3))
        for S in (A @ A.T / scale, np.diag([3.0, 0.0, 1.0]) * scale, np.outer([1, 2, 0], [1, 2, 0]) * scale, np.zeros((3, 3))):
            densities, directions = independent_noises(S)
            np.testing.assert_allclose(directions * densities @ directions.T, S, rtol=0, atol=1e-13 * scale * (1 + np.max(np.abs(S)) / scale))
            np.testing.assert_allclose(np.linalg.norm(directions, axis=0), 1, rtol=1e-7)
            np.testing.assert_array_equal(densities, np.diag(S))
    np.testing.assert_array_equal(independent_noises(np.diag([3.0, 0.0, 1.0]))[1], np.eye(3))


def test_time_axis_properties():
    sim = FreeSpaceSimulation(num_samples=1000, Δt=Δt, seed=1)
    assert sim.time_length == 1000 * Δt
    assert sim.sample_rate == 1 / Δt and sim.Nyquist_frequency == 0.5 / Δt
    assert sim.min_Δf == 1 / sim.time_length
    assert len(sim.time_array) == 1001 and sim.time_array[-1] == pytest.approx(sim.time_length)
    assert 'FreeSpaceSimulation(id=' in sim.info_str and 'Tx via Var(x)' in sim.info_str


def test_integrator_registry():
    assert isinstance(get_integrator('vector_4'), KasdinRK4) and isinstance(get_integrator('vector_2'), Heun)
    assert get_integrator(INTEGRATORS['vector_2']) is INTEGRATORS['vector_2']
    with pytest.raises(ValueError, match='scalar_2'):
        get_integrator('scalar_2')
    with pytest.raises(ValueError, match='Unknown'):
        get_integrator('vector_3')
    assert KasdinRK4().noise_std([1.0, 4.0], 0.5).shape == (4, 2)
    # Kasdin's stage times are consistent with its coefficients
    assert KasdinRK4().stage_offsets[2] == pytest.approx(0.63836696743415)


@pytest.mark.parametrize('host, entries, wrong', [
    (lambda **kw: FreeSpaceSimulation(trap=Trap(), **kw), 6, [(3,), (6, 1), (1, 6)]),
    (lambda **kw: MultiParticleFreeSpaceSimulation(traps=[Trap()], **kw), 6, [(3,), (6, 1)]),
    (lambda **kw: RigidBodySimulation(trap=Trap(bead=Spheroid(70*nm, 50*nm)), **kw), 13, [(12,), (13, 1)]),
], ids=['free space', 'several particles', 'rigid body'])
def test_the_initial_state_is_checked_and_none_means_at_rest(host, entries, wrong):
    settings = dict(num_samples=20, Δt=1e-8, seed=3)
    default = host(**settings)
    assert default.initial_state().shape == (entries,)
    np.testing.assert_array_equal(host(X0=None, **settings).X, default.X)
    np.testing.assert_array_equal(host(X0=default.initial_state().tolist(), **settings).X, default.X)
    for shape in wrong:
        with pytest.raises(ValueError, match='X0 must have'):
            host(X0=np.zeros(shape), **settings)


class OrnsteinUhlenbeck(StochasticSimulation):
    """A system that is not a bead: dv = -γ v dt + dW, Var dW = S dt, recorded as 'v'"""

    def configure(self, **kwargs):
        self.γ = kwargs.get('γ', 1e5)
        self.S = kwargs.get('S', 2.0)

    def initial_state(self):
        return np.array([0.0])

    def drift(self, t, X):
        return -self.γ * X

    def noise_matrix(self):
        return np.array([[1.0]])

    def noise_spectral_densities(self):
        return np.array([self.S])

    def record(self, X):
        self.v = self.make_trace(self.add_detection_floor(X[:, 0], 'v'), 'v', 'm/s')
        self.traces = {'v': self.v}


@pytest.mark.parametrize('RK_method', ['vector_4', 'vector_2'])
def test_base_class_and_integrators_serve_another_system(RK_method):
    """Stationary variance of an Ornstein-Uhlenbeck process, S/(2γ), from the generic machinery"""
    γ, S = 1e5, 2.0
    sim = OrnsteinUhlenbeck(num_samples=200_000, Δt=Δt, seed=4, RK_method=RK_method, γ=γ, S=S)
    # γT = 2000 correlation times => relative standard error ≈ √(2/(γT)) ≈ 3 %
    assert np.var(sim.v.values) == pytest.approx(S / (2 * γ), rel=0.1)
    assert sim.v.units == 'm/s'
