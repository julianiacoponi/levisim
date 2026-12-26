"""
The warnings about the time step of a simulation (levisim.simulation.time_step), against what each integrator really does to an
oscillation, an rf field, coupled particles, a rotation and a friction
"""
import re
import warnings

import numpy as np
import pytest
from scipy.linalg import solve_discrete_lyapunov

from levisim import Bead, MultiTrap
from levisim.core.constants import kB
from levisim.core.units import kHz, mW, mbar, nm, ns, μm, μs
from levisim.core.warnings import LevisimWarning
from levisim.physics import Coulomb, Gas, PaulTrap, Sphere, Trap, Tweezer
from levisim.physics.fields import HarmonicPotential
from levisim.physics.interactions.base import Interaction
from levisim.physics.particle import body_axis_to_quaternion
from levisim.physics.shapes import Cylinder, Spheroid
from levisim.simulation import FreeSpaceSimulation, MultiParticleFreeSpaceSimulation, RigidBodySimulation
from levisim.simulation.backends import numba_available
from levisim.simulation.integrators import INTEGRATORS
from levisim.simulation.time_step import SCHEMES, Motion, check_drive, check_time_step, numerical_damping, translational_motions

METHODS = ('vector_4', 'vector_2', 'baoab')
BEAD = Sphere(r=70*nm, charge=100)
UNCOOLED = dict(Γ_fbx=0, Γ_fby=0, Γ_fbz=0, β=0)
needs_numba = pytest.mark.skipif(not numba_available(), reason='long statistical run: needs numba')


def told(make):
    """The texts of the LevisimWarnings of make(), which all point at this file"""
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter('always', LevisimWarning)
        make()
    assert all(warning.filename == __file__ for warning in caught)
    return [str(warning.message) for warning in caught]


def step_map(method, Ω, Γ, Δt):
    """
    One step of an integrator for ẍ = -Ω²x - Γẋ + noise: the matrix M that it applies to (x, p), with m = 1, and the covariance Q
    that it adds for kB·T = 1
    """
    def step(X0, normals):
        def chunks(num_steps, num_stages, num_noises):
            yield 0, normals.reshape(1, num_stages, num_noises)
        return INTEGRATORS[method].integrate(
            lambda t, X: np.array([X[1], -Ω**2 * X[0] - Γ * X[1]]), np.array([[0.0], [1.0]]), np.array([2*Γ]), X0,
            np.array([0.0]), Δt, chunks)[1]

    stages = INTEGRATORS[method].num_stages
    M = np.column_stack([step(e, np.zeros(stages)) for e in np.eye(2)])
    B = np.column_stack([step(np.zeros(2), e) for e in np.eye(stages)])
    return M, B @ B.T


# ------------------------------------------------------------------------------------------
# the numbers behind the warnings
# ------------------------------------------------------------------------------------------
@pytest.mark.parametrize('method', METHODS)
def test_integrators_change_an_oscillation_as_the_module_says(method):
    Ω, Δt = 1.0, 0.1
    M, _ = step_map(method, Ω, 0.0, Δt)
    Γ_num = -np.log(np.linalg.det(M)) / Δt
    shift = np.abs(np.angle(np.linalg.eigvals(M)[0])) / (Ω * Δt) - 1
    assert Γ_num == pytest.approx(numerical_damping(method, Ω**4, Δt), rel=0.01, abs=1e-14)
    assert shift == pytest.approx(SCHEMES[method].shift * (Ω * Δt)**SCHEMES[method].order, rel=0.02, abs=0)


@pytest.mark.parametrize('method', METHODS)
def test_warnings_appear_where_the_stationary_energy_is_off_by_ten_per_cent(method):
    """For long runs of random oscillators, whose stationary energy follows exactly from the one-step map"""
    rng = np.random.default_rng(3)
    for _ in range(300):
        Ω, Γ, Δt = 1.0, 10**rng.uniform(-7, 0), 10**rng.uniform(-2.5, 0.2)
        M, Q = step_map(method, Ω, Γ, Δt)
        stable = np.abs(np.linalg.eigvals(M)).max() < 1
        error = np.abs(solve_discrete_lyapunov(M, Q)[0, 0] * Ω**2 - 1) if stable else np.inf
        shift = np.abs(np.abs(np.angle(np.linalg.eigvals(M)[0])) / (Δt * np.sqrt(Ω**2 - Γ**2/4)) - 1)
        messages = told(lambda: check_time_step('run', method, Δt, 1e12, [Motion('x', Ω, Γ, Ω**4)], friction=Γ))
        if error > 0.13 or shift > 0.013:
            assert messages, (Γ, Δt, error, shift)
        if error < 0.07 and shift < 0.007:
            assert not messages, (Γ, Δt, error, shift)


@pytest.mark.parametrize('method', METHODS)
def test_largest_friction_of_each_integrator(method):
    """
    The momentum of a free particle at the largest ΓΔt without a warning: 10 % off with a Runge-Kutta scheme; right with BAOAB,
    but its diffusion constant is 10 % too large
    """
    ΓΔt = SCHEMES[method].friction
    M, Q = step_map(method, 0.0, ΓΔt, 1.0)
    variance = Q[1, 1] / (1 - M[1, 1]**2)
    # x(t) - x(0) sums M[0, 1]·p and the noise Q of all steps
    diffusion = (M[0, 1]**2 * variance * (1 + M[1, 1]) / (1 - M[1, 1]) + Q[0, 0] + 2 * M[0, 1] * Q[0, 1] / (1 - M[1, 1])) / 2 * ΓΔt
    if method == 'baoab':
        assert variance == pytest.approx(1, rel=1e-12)
        assert diffusion == pytest.approx(ΓΔt / 2 / np.tanh(ΓΔt / 2), rel=1e-12) == pytest.approx(1.1, rel=0.01)
    else:
        assert np.abs(variance - 1) == pytest.approx(0.1, rel=0.03)
        assert diffusion == pytest.approx(1, rel=1e-6)        # (Kasdin gives his coefficients to 8 digits)


# ------------------------------------------------------------------------------------------
# the motions of a trap
# ------------------------------------------------------------------------------------------
def test_normal_modes_of_a_tilted_trap():
    c, s = np.cos(0.5), np.sin(0.5)
    R = np.array([[c, -s, 0], [s, c, 0], [0, 0, 1]])
    Ω = np.array([90*kHz, 140*kHz, 60*kHz])
    trap = Trap(fields=[HarmonicPotential(BEAD.m * R @ np.diag(Ω**2) @ R.T)], particle=BEAD, gas=Gas(P=1e-3*mbar))
    motions = translational_motions([trap])
    assert [motion.name for motion in motions] == ['z', 'x', 'y']
    np.testing.assert_allclose([motion.Ω for motion in motions], np.sort(Ω), rtol=1e-12)
    np.testing.assert_allclose([motion.Γ for motion in motions], trap.Γth, rtol=1e-12)


def test_an_rf_field_is_damped_faster_than_its_secular_frequency_says():
    """The numerical damping over one rf period of the noise-free motion, against the time average of the squared stiffness"""
    paul = PaulTrap.ring(V_rf=300.0, Ω_rf=2*np.pi*200e3, r0=0.5e-3)
    trap = Trap(fields=[paul], particle=Sphere(r=60*nm, charge=800), gas=Gas(P=0.0))
    Δt = 1 / (40 * 200e3)
    scale = np.array([1*nm, trap.bead.m * trap.Ωx * nm])

    def after_a_period(state):
        X0 = np.zeros(6)
        X0[[0, 3]] = state * scale
        return FreeSpaceSimulation(trap=trap, num_samples=40, Δt=Δt, X0=X0, zero_mean=False, backend='numpy').X[-1, [0, 3]] / scale

    M = np.column_stack([after_a_period(e) for e in np.eye(2)])
    Γ_num = -np.log(np.linalg.det(M)) * 200e3
    x = next(motion for motion in translational_motions([trap]) if 'x' in motion.name)
    assert Γ_num == pytest.approx(numerical_damping('vector_4', x.Ω4, Δt), rel=0.03, abs=0)
    assert x.Ω4 > 20 * x.Ω**4


class Push(Interaction):
    """A force on the second particle that follows the first one, which feels nothing"""

    def forces(self, positions, particles, t=0.0):
        F = np.zeros((len(particles), 3))
        F[1, 0] = 1e-6 * positions[0, 0]
        return F


def test_modes_of_two_coupled_particles():
    d = 3*μm
    traps = [Trap(particle=BEAD, override_Ω_dict={'x': 100*kHz, 'y': 105*kHz, 'z': 95*kHz}, position=(0, y, 0),
                  gas=Gas(P=0.028*mbar), **UNCOOLED) for y in (0, d)]
    positions, beads = [trap.position for trap in traps], [trap.bead for trap in traps]
    modes = {mode.name: mode for mode in translational_motions(traps, coupling=Coulomb().stiffness_blocks(positions, beads))}
    # against each other, two equal charges are held twice as strongly along their axis, and pushed apart across it
    k = Coulomb().stiffness_blocks(positions, beads)[0, 0] / BEAD.m
    assert k[1, 1] > 0 > k[0, 0]
    assert modes['x1+x2'].Ω == pytest.approx(100*kHz, rel=1e-9) and modes['y1+y2'].Ω == pytest.approx(105*kHz, rel=1e-9)
    assert modes['y1-y2'].Ω == pytest.approx(np.sqrt((105*kHz)**2 + 2*k[1, 1]), rel=1e-9)
    assert modes['x1-x2'].Ω == pytest.approx(np.sqrt((100*kHz)**2 + 2*k[0, 0]), rel=1e-9)
    # a coupling in one direction leaves the frequencies as they are, although its stiffness matrix has too few eigenvectors
    one_way = translational_motions(traps, coupling=Push().stiffness_blocks(positions, beads))
    np.testing.assert_allclose(sorted(mode.Ω / kHz for mode in one_way), [95, 95, 100, 100, 105, 105], rtol=1e-6)
    np.testing.assert_allclose([mode.Γ for mode in one_way], traps[0].Γth, rtol=1e-6)


# ------------------------------------------------------------------------------------------
# what the simulations say
# ------------------------------------------------------------------------------------------
UHV_HARMONIC = dict(fields=[HarmonicPotential.from_frequencies((150*kHz, 140*kHz, 40*kHz), BEAD.m)], particle=BEAD, gas=Gas(P=1e-6*mbar))
DENSE = dict(particle=Sphere(r=25*nm), gas=Gas.from_damping(1.5e7, Sphere(r=25*nm)), **UNCOOLED)


@pytest.mark.filterwarnings('ignore:.*free-molecular')
@pytest.mark.parametrize('trap_kwargs, run, expected', [
    # the default trap, and runs that are too short for the numerical damping to act
    ({}, dict(num_samples=20_000), None),
    (UNCOOLED, dict(num_samples=200), None),
    (UNCOOLED, dict(num_samples=20_000, RK_method='baoab'), None),
    # Kasdin's scheme drains, Heun's heats: the same for a tweezer and for any other element
    (UNCOOLED, dict(num_samples=20_000), r"'vector_4' \(Kasdin\) adds a numerical damping .*\(x: Γ = 27.2 s⁻¹, Γ_num = 77.6 s⁻¹\)"),
    (UHV_HARMONIC, dict(num_samples=20_000), r"\(Kasdin\) adds a numerical damping .*\(x: .*'baoab' or Δt ≤ 9.1e-08 s \(2e-09 s for a run of any length\)"),
    (UHV_HARMONIC, dict(num_samples=20_000, RK_method='vector_2'), r"'vector_2' \(Heun\) is linearly unstable .*\(x: "),
    (dict(UHV_HARMONIC, gas=Gas(P=0.2*mbar)), dict(num_samples=20_000, RK_method='vector_2'), r'\(Heun\) heats the motion .*\(x: .*; y: .*\)'),
    # too few steps per period
    (UHV_HARMONIC, dict(num_samples=200, Δt=0.8*μs, RK_method='baoab'), r'raises the frequency by about 2.4 % .*\(x: 150 kHz, y: 140 kHz\)'),
    (UHV_HARMONIC, dict(num_samples=10, Δt=2.5*μs, RK_method='baoab'), r"\(BAOAB\) is unstable at Δt = 2.5e-06 s"),
    # the damping of a small sphere in a dense gas
    (DENSE, dict(num_samples=200), r"Γ·Δt = 1.5 the variance of what it damps is wrong .*use RK_method='baoab' or Δt ≤ 8.5e-08 s"),
    (DENSE, dict(num_samples=200, RK_method='baoab'), r'Γ·Δt = 1.5 .*right distribution.* runs 1.18 times too fast; use Δt ≤ 7.3e-08 s'),
])
def test_warnings_of_a_free_space_run(trap_kwargs, run, expected):
    trap = Trap(**trap_kwargs)
    messages = told(lambda: FreeSpaceSimulation(trap=trap, seed=1, **run))
    if expected is None:
        assert not messages
    else:
        assert len(messages) == 1 and messages[0].startswith('FreeSpaceSimulation: ')
        assert re.search(expected, messages[0]), messages[0]


def test_recommended_step_is_short_enough():
    """The step of a message, typed as it is printed, satisfies the same check, for an oscillation, a friction and an rf field"""
    rng = np.random.default_rng(3)
    for method in METHODS * 20:
        Ω, Γ, duration, friction = 10**rng.uniform([4, 0, -4, 5], [7, 5, 0, 8])
        run = dict(method=method, duration=duration, motions=[Motion('x', Ω, Γ, Ω**4)], friction=friction)
        ion = Trap(particle=BEAD, fields=[PaulTrap.ring(20, rng.uniform(5, 30)*kHz)], gas=Gas(P=1*mbar), **UNCOOLED)
        for check in (lambda Δt: check_time_step('run', Δt=Δt, **run), lambda Δt: check_drive('run', method, Δt, [ion])):
            messages = told(lambda: check(3e-3 if Ω < 1e5 else 3e-5))
            assert messages
            steps = [float(re.search(r'≤ (\S+) s', message).group(1)) for message in messages]
            assert not told(lambda: check(min(steps)))


def test_warnings_of_a_run_of_two_charged_particles():
    """Heun's scheme heats the motion of the particles against each other, although each trap by itself is slow enough"""
    traps = [Trap(particle=BEAD, override_Ω_dict={'x': 80*kHz, 'y': 85*kHz, 'z': 75*kHz}, position=(0, y, 0),
                  gas=Gas(P=0.035*mbar), **UNCOOLED) for y in (0, 2.5*μm)]
    run = dict(num_samples=60_000, seed=1, RK_method='vector_2')
    assert not told(lambda: FreeSpaceSimulation(trap=traps[0], **run))
    messages = told(lambda: MultiParticleFreeSpaceSimulation(traps=traps, interactions=[Coulomb()], **run))
    assert len(messages) == 1
    assert messages[0].startswith("MultiParticleFreeSpaceSimulation: RK_method='vector_2' (Heun) heats the motion")
    assert '(y1-y2: ' in messages[0]


@pytest.mark.parametrize('backend', ['numpy', 'numba'])
def test_a_run_that_diverges_says_so(backend):
    if backend == 'numba':
        pytest.importorskip('numba')
    rod = Trap(particle=Cylinder(length=100*nm, radius=10*nm), fields=[], gas=Gas(P=20*mbar))
    with np.errstate(all='ignore'), warnings.catch_warnings():
        warnings.simplefilter('ignore', RuntimeWarning)
        for simulation, kwargs in (
            (FreeSpaceSimulation, dict(trap=Trap(**UHV_HARMONIC), num_samples=3000, Δt=4*μs, RK_method='baoab')),
            (RigidBodySimulation, dict(trap=rod, num_samples=3000, Δt=30*ns, RK_method='vector_2')),
        ):
            messages = told(lambda: simulation(seed=1, backend=backend, zero_mean=False, **kwargs))
            assert any('the run diverged, its state is not finite from step ' in message for message in messages)


# ------------------------------------------------------------------------------------------
# rotation
# ------------------------------------------------------------------------------------------
def spheroid_trap(polarisation=(0, 1, 0), P=4e-3*mbar, axis=None):
    turned = {} if axis is None else {'orientation': body_axis_to_quaternion(axis)}
    return Trap(particle=Spheroid(a=70*nm, b=50*nm, **turned), tweezer=Tweezer(polarisation=polarisation), gas=Gas(P=P), **UNCOOLED)


@pytest.mark.parametrize('axis', [(0, 1, 0), (1, 0, 0), (0.3, 0.8, 0.5)])
def test_librations_are_checked_at_any_orientation(axis, monkeypatch):
    """The fastest rotation of a spheroid is its libration in the light, even if it starts across the polarisation"""
    monkeypatch.setattr(RigidBodySimulation, 'simulate_dynamics', lambda self: None)        # (the check comes before the run)
    trap = spheroid_trap(axis=axis)
    run = dict(trap=trap, num_samples=200_000, seed=1)
    aligned = spheroid_trap(axis=(0, 1, 0))
    Ω, Γ = max(aligned.libration_modes[0]), np.linalg.eigvalsh(aligned.bead.rotational_damping_tensor(aligned.gas))[0]
    messages = told(lambda: RigidBodySimulation(Δt=10*ns, **run))
    assert len(messages) == 1 and messages[0].startswith("RigidBodySimulation: RK_method='vector_4' (Kasdin) adds a numerical damping")
    assert f'(libration: Γ = {Γ:.3g} s⁻¹, Γ_num = {Ω**4 * (10*ns)**3 / 12:.3g} s⁻¹)' in messages[0]
    assert "baoab" not in messages[0]
    assert not told(lambda: RigidBodySimulation(Δt=3*ns, **run))


def test_libration_energy_decays_at_the_rate_of_the_warning():
    """A noise-free libration about the polarisation of the light, over a third of the time constant that the warning gives"""
    trap, Δt, num_samples = spheroid_trap(axis=(0, 1, 0), P=0.0), 30*ns, 8000
    Ω = max(trap.libration_modes[0])
    Γ_num = numerical_damping('vector_4', Ω**4, Δt)
    with pytest.warns(LevisimWarning, match=re.escape(f'(libration: Γ = 0 s⁻¹, Γ_num = {Γ_num:.3g} s⁻¹)')):
        sim = RigidBodySimulation(trap=trap, num_samples=num_samples, Δt=Δt, ω0=(0.02*Ω, 0, 0), gas_damping=False, zero_mean=False)
    angle = sim.lab_directions((0, 0, 1))[:, 2]                   # (of the long axis, which librates about y in the y-z plane)
    early, late = (np.mean(angle[part]**2) for part in (slice(0, 1000), slice(-1000, None)))
    assert np.log(early / late) / ((num_samples - 1000) * Δt) == pytest.approx(Γ_num, rel=0.05, abs=0)


def test_spin_needs_a_shorter_step_than_the_libration():
    """
    A spheroid that spins about its long axis at twice the frequency of its librations: the wobble of the axis loses its energy
    ten times faster than a libration would, and the warning gives the rate to 20 %
    """
    trap, spin, Δt, num_samples = spheroid_trap(axis=(0, 1, 0), P=0.0), 1.05e7, 20*ns, 12000
    librations = numerical_damping('vector_4', max(trap.libration_modes[0])**4, Δt)
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter('always', LevisimWarning)
        sim = RigidBodySimulation(trap=trap, num_samples=num_samples, Δt=Δt, ω0=(2e4, spin, 0), gas_damping=False, zero_mean=False)
    message, = (str(warning.message) for warning in caught)
    said = float(message.split('(spin of the initial state: Γ = 0 s⁻¹, Γ_num = ')[1].split(' s⁻¹')[0])
    # the deviation of the axis from y has two lines, one for each sense of the wobble: the integrator damps one of them
    x, _, z = sim.lab_directions((0, 0, 1)).T
    early, late = (np.abs(np.fft.fft((x + 1j*z)[part] * np.blackman(2000))) for part in (slice(0, 2000), slice(-2000, None)))
    rates = [2 * np.log(np.max(early[half]) / np.max(late[half])) / ((num_samples - 2000) * Δt)
             for half in (slice(1, 1000), slice(1000, None))]
    assert said > 8 * librations
    assert max(rates) == pytest.approx(said, rel=0.2, abs=0) and min(rates) < 0.1 * said


@needs_numba
def test_spin_that_builds_up_during_a_run():
    """
    Circularly polarised light spins a spheroid up about a short axis: the warning comes after the run, for the rotation that it
    reached. Light of the same power with a linear polarisation does not need a shorter step
    """
    traps = [Trap(particle=Spheroid(a=100*nm, b=60*nm), tweezer=Tweezer(polarisation=polarisation), gas=Gas(P=1e-3*mbar), **UNCOOLED)
             for polarisation in ((1, 1j, 0), (0, 1, 0))]
    run = dict(num_samples=200_000, Δt=8*ns, seed=1)
    message, = told(lambda: RigidBodySimulation(trap=traps[0], **run))
    assert '(rotation during the run: Γ = ' in message
    assert not told(lambda: RigidBodySimulation(trap=traps[1], **run))


@needs_numba
@pytest.mark.parametrize('pressure, Δt, expected', [
    (20*mbar, 3*ns, None), (20*mbar, 9*ns, 'raises'), (2*mbar, 9*ns, 'lowers'), (2*mbar, 2.5*ns, None),
])
def test_free_thermal_rotation(pressure, Δt, expected):
    """
    The rotation of a small free rod across its axis: the noise within the steps heats it in a dense gas, and the numerical
    damping of its precession cools it in a thin one. The energies are means over 12 runs that start in equilibrium
    """
    rod = Cylinder(length=100*nm, radius=10*nm)
    trap, I = Trap(particle=rod, fields=[], gas=Gas(P=pressure)), np.diag(rod.inertia_tensor)
    Γ = np.diag(rod.rotational_damping_tensor(trap.gas))
    rng, energies = np.random.default_rng(5), []
    for seed in range(12):
        X0 = np.concatenate([np.zeros(6), [1, 0, 0, 0], rng.normal(size=3) * np.sqrt(kB * 300 * I)])
        run = dict(trap=trap, num_samples=int(min(40 / (Γ.min() * Δt), 200_000)), Δt=Δt, seed=seed, X0=X0, zero_mean=False)
        with warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter('always', LevisimWarning)
            sim = RigidBodySimulation(**run)
        energies.append(np.mean(sim.X[len(sim.X)//5:, 10:12]**2 / (kB * 300 * I[:2])))
    mean, error = np.mean(energies), np.std(energies) / np.sqrt(12)
    if expected is None:
        assert not caught and mean == pytest.approx(1, abs=4*error)
    else:
        message, = (str(warning.message) for warning in caught)
        change = float(message.split('by about ')[1].split(' %')[0]) / 100
        assert f'That {expected} their energy' in message
        assert mean - 1 == pytest.approx(change if expected == 'raises' else -change, abs=4*error)


@needs_numba
@pytest.mark.parametrize('method, turn, spin, said', [
    ('vector_4', 0.2, 3, None),          # thermal rotation by 0.2 rad per step about each axis, spun up to three times that rate
    ('vector_4', 0.4, 3, 0.155),         # (the drive makes the difference, so the warning comes after the run)
    ('vector_4', 0.65, 1, 0.48),         # (the thermal rotation alone is too fast)
    ('vector_2', 0.4, 3, None), ('vector_2', 0.75, 3, 0.18),
])
def test_sphere_that_turns_too_far_per_step(method, turn, spin, said):
    """
    A torque that is fixed in the lab spins a sphere up to τ/(IΓ) in a thermal gas, less if the step does not resolve the
    rotation. What is lost is the direction of the angular momentum: its length still balances the work of the torque, the friction
    and the noise. Without the noise nothing is lost. The tolerances are three or four times the scatter of a run, because another
    processor rounds differently and then follows another path through the same noise
    """
    sphere = Sphere(r=75*nm)
    I = sphere.inertia_tensor[2, 2]
    Ω_th = np.sqrt(kB * 300 / I)
    Δt, ω = turn / Ω_th, spin * Ω_th
    pressure = 5e-3 / Δt / sphere.rotational_damping_tensor(Gas(P=1*mbar))[2, 2] * mbar          # ΓΔt = 0.005
    trap = Trap(particle=sphere, fields=[], gas=Gas(P=pressure))
    run = dict(trap=trap, num_samples=200_000, Δt=Δt, RK_method=method, ω0=(0, 0, ω), seed=2,
               torque_drive={'amplitude': (0, 0, 0), 'ω': 0.0, 'offset': (0, 0, I * trap.Γrot_j['γ'] * ω)})
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter('always', LevisimWarning)
        sim = RigidBodySimulation(**run)
    rate = np.mean(sim.angular_velocities_lab()[2000:, 2]) / ω
    scatter = np.sqrt(2 / (0.005 * 198_000)) / spin
    if said is None:
        assert not caught and rate == pytest.approx(1, abs=0.02 + 3*scatter)
    else:
        message, = (str(warning.message) for warning in caught)
        assert 'does not resolve the rotation' in message
        assert float(message.split('decays ')[1].split(' %')[0]) / 100 == pytest.approx(said, abs=0.015)      # (whole per cent)
        assert 1/(1 + 1.25*said) - 3*scatter < rate < 1/(1 + 0.75*said) + 3*scatter          # (its formula is a fit, good to a quarter)
    mean_square = np.mean(np.sum((sim.X[2000:, 10:13] / I)**2, axis=1))
    work_of_the_noise = np.sqrt(2 / (0.005 * 198_000 * (3 + rate * spin**2)))          # its scatter, relative to the mean square
    assert mean_square == pytest.approx(3 * Ω_th**2 + rate * ω**2, rel=4*work_of_the_noise, abs=0)
    assert not told(lambda: RigidBodySimulation(**run | dict(gas_noise=False, num_samples=2000)))


# ------------------------------------------------------------------------------------------
# the nonlinear cavity model
# ------------------------------------------------------------------------------------------
def test_warnings_of_the_nonlinear_cavity_simulation():
    system = MultiTrap(num_traps=1, Cartesian_axes_per_trap=2, beads=[Bead(r=60*nm, Φ=np.pi/2)],
                       cavity_kwargs={'Δ': -300*kHz}, gas_kwargs={'P': 1e-6*mbar})
    run = dict(model='nonlinear', num_samples=300, seed=1, initial_state='zero')
    assert not told(lambda: system.simulate(Δt=0.4*μs, **run))                     # the split step takes the oscillations exactly
    message, = [text for text in told(lambda: system.simulate(Δt=0.8*μs, substeps=2, integrator='heun', **run)) if 'frequency' in text]
    assert message.startswith("CavitySimulation: integrator='heun' (Heun) raises the frequency by about 9.5 % at Δt/substeps = 4e-07 s")
    assert '(cavity: 300' in message and 'use Δt/substeps ≤ 1.2e-07 s' in message


@pytest.mark.parametrize('options, steps, recommended', [
    ({}, 5, 5), ({'nonlinear_stage': 'rk2'}, 20, 20), ({'integrator': 'heun'}, 20, 100),
])
def test_nonlinear_cavity_simulation_resolves_an_rf_field(options, steps, recommended):
    f_rf = 200e3
    paul = PaulTrap.ring(500.0, 2*np.pi*f_rf, r0=0.5e-3)
    system = MultiTrap(num_traps=1, Cartesian_axes_per_trap=3, tweezers=[Tweezer(Power=40*mW, θ=np.pi/4)],
                       beads=[Bead(r=60*nm, Φ=np.pi/2, charge=200)], gas_kwargs={'P': 1e-3*mbar}, trap_kwargs=[{'extra_fields': [paul]}])
    run = dict(model='nonlinear', num_samples=20, seed=1, initial_state='zero', **options)

    def rf_warnings(Δt, substeps=1):
        return [text for text in told(lambda: system.simulate(Δt=Δt, substeps=substeps, **run)) if 'does not resolve PaulTrap' in text]
    assert not rf_warnings(0.99 / (steps * f_rf))
    message, = rf_warnings(1.01 / (steps * f_rf))
    assert f'({recommended} steps per rf period or more)' in message
    assert not rf_warnings(1.9 / (steps * f_rf), substeps=2)
