"""
MultiParticleFreeSpaceSimulation: several free-space traps with pair forces
"""
import re

import numpy as np
import pytest

from levisim.core.constants import c, e, ħ, ε0, π
from levisim.core.units import kHz, mbar, nm, ns, μm, μs
from levisim.physics.bead import Bead
from levisim.physics.fields import Feedback, HarmonicPotential
from levisim.physics.gas import Gas
from levisim.physics.interactions import (
    Casimir,
    Coulomb,
    Interaction,
    NewtonianGravity,
)
from levisim.physics.kick import Kick
from levisim.physics.particle import Sphere
from levisim.physics.trap import Trap
from levisim.physics.tweezer import Tweezer
from levisim.simulation import FreeSpaceSimulation, MultiParticleFreeSpaceSimulation
from levisim.simulation.backends import numba_available

needs_numba = pytest.mark.skipif(not numba_available(), reason='numba is not installed (or disabled)')

Ω = 100*kHz


def harmonic_trap(position, charge=20):
    return Trap(
        bead=Bead(charge=charge), position=position, override_Ω_dict={'x': 1.3*Ω, 'y': Ω, 'z': 0.4*Ω},
        Γ_fbx=0, Γ_fby=0, gas=Gas(P=1e-12*mbar),
    )


@pytest.mark.parametrize('backend', ['numpy', pytest.param('numba', marks=needs_numba)])
@pytest.mark.parametrize('RK_method', ['vector_4', 'vector_2', 'baoab'])
def test_one_particle_is_bit_identical_to_free_space_simulation(backend, RK_method):
    kwargs = {'num_samples': 3000, 'seed': 11, 'RK_method': RK_method, 'backend': backend}
    multi = MultiParticleFreeSpaceSimulation(traps=[Trap(photon_recoil=True)], gravity=True, **kwargs)
    single = FreeSpaceSimulation(trap=Trap(photon_recoil=True), gravity=True, **kwargs)
    assert np.array_equal(multi.X, single.X)
    assert np.array_equal(multi.traces['x1'].values, single.x.values)


def different_traps(kicks=False):
    """Three traps with another particle, gas, tweezer, feedback, directed noise (and kick) each"""
    return [Trap(particle=Bead(r=(60 + 10*n)*nm, charge=50), gas=Gas(P=(1 + n)*mbar, T=100.0*(1 + n)), β=0.5*n, ψ=0.3 + 0.8*n,
                 fields=[Tweezer(Power=0.2 + 0.05*n), Feedback(1e3*(1 + n), 2e3*(1 + n), 3e3)]
                 + ([Kick(K=2.0 + n, θ=0.3*n, start=1*μs, duration=2*μs)] if kicks else []),
                 position=(0, 5*μm*n, 0)) for n in range(3)]


@pytest.mark.parametrize('RK_method, stages, columns', [('vector_4', 4, 4), ('vector_2', 1, 4), ('baoab', 1, 3)])
def test_particles_without_interactions_move_like_their_own_free_space_runs(RK_method, stages, columns, given_normals):
    """Every particle in its own trap, gas, feedback, kick and noise: three different ones, with the same random numbers"""
    normals = np.random.default_rng(5).standard_normal((200, stages, 3*columns))
    kwargs = {'num_samples': 200, 'Δt': 0.05*μs, 'RK_method': RK_method, 'gravity': True, 'backend': 'numpy'}
    given_normals(normals)
    multi = MultiParticleFreeSpaceSimulation(traps=different_traps(kicks=True), **kwargs)
    assert multi.X.shape == (201, 18)
    for n, trap in enumerate(different_traps(kicks=True)):
        given_normals(normals[:, :, columns*n:columns*(n + 1)])
        own = FreeSpaceSimulation(trap=trap, **kwargs).X
        assert np.all(np.abs(multi.X[:, 6*n:6*n + 6] - own) <= 1e-11 * np.abs(own).max(axis=0))


def test_the_records_of_every_particle():
    """Position and momentum records are columns of the state, and a detection floor S adds the variance S/(2Δt) to its own"""
    S = 1e-20
    sim = MultiParticleFreeSpaceSimulation(traps=different_traps(), num_samples=20_000, seed=3, store_momenta=True,
                                           zero_mean=False, detection_floor={'y2': S})
    for n in range(3):
        for column, axis in enumerate('xyz'):
            np.testing.assert_array_equal(sim.traces[f'p{axis}{n + 1}'].values, sim.X[:, 6*n + 3 + column])
            if f'{axis}{n + 1}' != 'y2':
                np.testing.assert_array_equal(sim.traces[f'{axis}{n + 1}'].values, sim.X[:, 6*n + column])
    noise = sim.traces['y2'].values - sim.X[:, 7]
    assert np.var(noise) * 2 * sim.Δt == pytest.approx(S, rel=0.05, abs=0)       # 5 standard errors


def test_pair_forces_act_between_the_positions_of_the_particles_in_the_laboratory():
    """Four charges in traps at different places, each displaced in its trap, against Coulomb's law"""
    charges = np.array([50, -30, 20, 70])
    positions = np.array([[0, 0, 0], [4, 1, -2], [-3, 5, 1], [2, -4, 6]]) * μm
    traps = [Trap(particle=Bead(charge=int(q)), position=tuple(R)) for q, R in zip(charges, positions)]
    X0 = np.zeros((4, 6))
    X0[:, :3] = np.random.default_rng(1).normal(size=(4, 3)) * 100*nm
    d = (positions + X0[:, :3])[:, None] - (positions + X0[:, :3])[None, :]
    r = np.linalg.norm(d, axis=2) + np.eye(4)
    F = np.sum((charges[:, None] * charges[None, :] * e**2 / (4*π*ε0) / r**3)[:, :, None] * d, axis=1)
    sim = MultiParticleFreeSpaceSimulation(traps=traps, interactions=[Coulomb()], X0=X0, num_samples=1, seed=1)
    np.testing.assert_allclose(sim.interaction_forces(sim.X0), F, rtol=1e-9)


def test_the_initial_state_has_one_row_per_particle():
    """Its transpose was accepted and scrambled: x2 became y1"""
    traps = [harmonic_trap((0, 0, 0)), harmonic_trap((0, 5*μm, 0)), harmonic_trap((0, 10*μm, 0))]
    X0 = np.zeros((3, 6))
    X0[1, 0], X0[2, 3] = 1e-8, 1e-20
    for start in (X0, X0.ravel(), X0.tolist()):
        X = MultiParticleFreeSpaceSimulation(traps=traps, X0=start, num_samples=1, Δt=1e-12).X[0]
        assert X[6] == 1e-8 and X[15] == 1e-20 and np.count_nonzero(X) == 2
    for start in (X0.T, X0[:2], X0.reshape(2, 9)):
        with pytest.raises(ValueError, match=r'X0 must have shape \(3, 6\)'):
            MultiParticleFreeSpaceSimulation(traps=traps, X0=start, num_samples=1)


def test_drift_adds_the_interaction_forces():
    traps = [harmonic_trap((0, 0, 0)), harmonic_trap((0, 4*μm, 0))]
    plain = MultiParticleFreeSpaceSimulation(traps=traps, num_samples=10, seed=1, backend='numpy')
    coupled = MultiParticleFreeSpaceSimulation(traps=traps, interactions=[Coulomb()], num_samples=10, seed=1, backend='numpy')
    X = np.zeros(12)
    X[1] = 1e-9
    F = Coulomb().forces(np.array([[0, 1e-9, 0], [0, 4*μm, 0]]), [trap.bead for trap in traps])
    difference = (coupled.drift(0.0, X) - plain.drift(0.0, X)).reshape(2, 6)
    np.testing.assert_allclose(difference[:, 3:], F, rtol=1e-12)
    assert np.all(difference[:, :3] == 0)


@needs_numba
@pytest.mark.parametrize('RK_method', ['vector_4', 'vector_2', 'baoab'])
def test_numba_agrees_with_numpy_to_round_off(RK_method):
    traps = [Trap(bead=Bead(charge=300), gas=Gas(P=3*mbar)), Trap(bead=Bead(charge=-200), position=(0, 3*μm, 0)),
             Trap(bead=Bead(charge=100), Γ_fbz=2*kHz, position=(2*μm, 0, 1*μm))]
    kwargs = {'traps': traps, 'interactions': [Coulomb(), NewtonianGravity()], 'num_samples': 2000, 'seed': 5, 'RK_method': RK_method}
    numpy_run = MultiParticleFreeSpaceSimulation(backend='numpy', **kwargs)
    numba_run = MultiParticleFreeSpaceSimulation(backend='numba', **kwargs)
    assert numba_run.backend_used == 'numba'
    scale = np.abs(numpy_run.X).max(axis=0)
    assert np.all(np.abs(numba_run.X - numpy_run.X) <= 1e-9 * scale)


class StubInteraction(Interaction):
    def forces(self, positions, particles, t=0.0):
        return np.zeros((len(particles), 3))


@needs_numba
def test_numba_raises_and_auto_falls_back_for_kicks_and_other_interactions():
    from levisim.simulation.backends import (
        AUTO_NUMBA_MIN_STEPS,
        UnsupportedBackendError,
    )
    with pytest.raises(UnsupportedBackendError, match='interaction'):
        MultiParticleFreeSpaceSimulation(traps=[Trap(), Trap(position=(0, 3*μm, 0))],
                                         interactions=[StubInteraction()], num_samples=100, backend='numba')
    kicked = Trap(kicks=[Kick(start=1e-6, duration=1e-6)])
    with pytest.raises(UnsupportedBackendError, match='kicks'):
        MultiParticleFreeSpaceSimulation(traps=[kicked, Trap(position=(0, 3*μm, 0))], num_samples=100, backend='numba')
    sim = MultiParticleFreeSpaceSimulation(traps=[kicked, Trap(position=(0, 3*μm, 0))],
                                           num_samples=AUTO_NUMBA_MIN_STEPS, backend='auto')
    assert sim.backend_used == 'numpy'


def free_pair(distance, charge=0):
    """Two spheres of 100 nm radius and opposite charges, at rest, in traps too weak to matter"""
    return [Trap(fields=[HarmonicPotential(1e-12)], particle=Sphere(r=100*nm, charge=sign * charge), gas=Gas(P=1e-9*mbar),
                 position=(n * distance, 0, 0)) for n, sign in enumerate((1, -1))]


class ScreenedCoulomb(Coulomb):
    """U = U_Coulomb·exp(-r/λ) with λ = 1 μm"""

    def pair_derivatives(self, r, particle_j, particle_k):
        U, dU, d2U = super().pair_derivatives(r, particle_j, particle_k)
        λ, s = 1*μm, np.exp(-r / (1*μm))
        return U * s, (dU - U / λ) * s, (d2U - 2 * dU / λ + U / λ**2) * s


class WeakerCoulomb(Coulomb):
    """The Coulomb force in a medium with the static permittivity 2"""

    def power_law(self, particle_j, particle_k):
        C, s, n = super().power_law(particle_j, particle_k)
        return C / 2, s, n


class ForcesOnly:
    """An interaction that is only its forces, here F on the first particle"""

    def forces(self, positions, particles, t=0.0):
        F = np.zeros((len(particles), 3))
        F[0, 0] = 1e-18
        return F


@needs_numba
def test_the_pair_force_of_a_subclass_is_not_replaced_by_the_compiled_power_law():
    """Two charges that attract from rest approach by F·t²/m; the compiled loop took the force of the parent class"""
    from levisim.simulation.backends import AUTO_NUMBA_MIN_STEPS, UnsupportedBackendError
    d, t = 3*μm, AUTO_NUMBA_MIN_STEPS * 10*ns
    kwargs = dict(traps=free_pair(d, charge=1), num_samples=AUTO_NUMBA_MIN_STEPS, Δt=10*ns, seed=1, RK_method='vector_2')
    F = e**2 / (4*π*ε0 * d**2)
    for interaction, share, backend in ((Coulomb(), 1, 'numba'), (WeakerCoulomb(), 1/2, 'numba'),
                                        (ScreenedCoulomb(), (1 + d/μm) * np.exp(-d/μm), 'numpy')):
        sim = MultiParticleFreeSpaceSimulation(interactions=[interaction], **kwargs)
        assert sim.backend_used == backend
        approach = sim.X[-1, 0] - sim.X[-1, 6]
        assert approach == pytest.approx(share * F * t**2 / kwargs['traps'][0].bead.m, rel=0.05, abs=0), interaction
    kwargs.update(num_samples=10, backend='numba')
    with pytest.raises(UnsupportedBackendError, match='ScreenedCoulomb overrides pair_derivatives'):
        MultiParticleFreeSpaceSimulation(interactions=[ScreenedCoulomb()], **kwargs)
    with pytest.raises(UnsupportedBackendError, match='no compiled kernel for the ForcesOnly interaction'):
        MultiParticleFreeSpaceSimulation(interactions=[ForcesOnly()], **kwargs)


def fall_until_contact(case):
    """
    (traps, interaction, t): two spheres that fall together from rest, and the time t until they touch

    With the energy conserved and the reduced mass μ = m/2: U = -A/r from r = d0 to 2R takes
    √(μ·d0³/(2A))·(arccos√x + √(x(1 - x))), x = 2R/d0; U = -A/d² from the gap d0 to 0 takes √(μ/(2A))·d0²
    """
    R = 100*nm
    if case == 'Coulomb':
        d0 = 0.6*μm
        traps, interaction = free_pair(d0, charge=50), Coulomb()
        A, x = (50*e)**2 / (4*π*ε0), 2*R / d0
        shape = d0**1.5 * (np.arccos(np.sqrt(x)) + np.sqrt(x * (1 - x)))
    else:
        gap = 15*nm
        traps, interaction = free_pair(2*R + gap), Casimir(model='proximity_force', ideal_mirrors=True)
        A, shape = π**3 * ħ * c * (R / 2) / 720, gap**2
    return traps, interaction, np.sqrt(traps[0].bead.m / 2 / (2 * A)) * shape


@pytest.mark.parametrize('backend', ['numpy', pytest.param('numba', marks=needs_numba)])
@pytest.mark.parametrize('case, RK_method', [('Coulomb', 'vector_4'), ('Coulomb', 'vector_2'), ('Coulomb', 'baoab'),
                                             ('Casimir', 'vector_4')])
def test_a_run_stops_when_the_particles_touch(case, RK_method, backend):
    """The run raises at the time of contact in every backend; one that ends just before does not"""
    traps, interaction, t_contact = fall_until_contact(case)
    kwargs = {'traps': traps, 'interactions': [interaction], 'Δt': t_contact / 200.5, 'RK_method': RK_method,
              'seed': 1, 'backend': backend}
    sim = MultiParticleFreeSpaceSimulation(num_samples=197, **kwargs)
    assert sim.backend_used == backend
    with pytest.raises(ValueError, match='the particles overlap') as error:
        MultiParticleFreeSpaceSimulation(num_samples=1000, **kwargs)
    if backend == 'numba':
        # the compiled loop names the time, to within the last step
        t = float(re.search(r'at t = (\S+) s', str(error.value)).group(1))
        assert t == pytest.approx(t_contact, rel=0.01, abs=0)


@pytest.mark.parametrize('backend', ['numpy', pytest.param('numba', marks=needs_numba)])
def test_a_run_that_leaves_the_validity_range_of_casimir_warns(backend, levisim_warnings):
    """Two spheres that start 20 nm apart, inside the range of the proximity force, and fly apart to 60 nm"""
    traps = free_pair(220*nm)
    X0 = np.zeros((2, 6))
    X0[:, 3] = np.array([-1, 1]) * traps[0].bead.m * 0.2  # 0.4 nm further apart in every step of 1 ns
    kwargs = {'traps': traps, 'X0': X0, 'Δt': 1e-3*μs, 'seed': 1, 'backend': backend}
    MultiParticleFreeSpaceSimulation(interactions=[Casimir(model='proximity_force')], num_samples=20, **kwargs)
    assert not levisim_warnings
    MultiParticleFreeSpaceSimulation(interactions=[Casimir(model='proximity_force')], num_samples=100, **kwargs)
    assert len(levisim_warnings) == 1 and 'proximity-force approximation is not accurate' in levisim_warnings[0]


def equilibrium(traps, interaction):
    """Equilibrium displacements of the particles in their harmonic traps, by fixed-point iteration"""
    positions = np.array([trap.position for trap in traps])
    particles = [trap.bead for trap in traps]
    stiffness = np.array([[trap.bead.m * trap.override_Ω_dict[axis]**2 for axis in 'xyz'] for trap in traps])
    δ = np.zeros_like(positions)
    for _ in range(60):
        δ = interaction.forces(positions + δ, particles) / stiffness
    return δ


def test_coulomb_normal_modes_and_beating_match_the_stiffness_blocks():
    """
    Two equal charged particles 4 μm apart along y: the stiffness blocks predict normal modes split by
    Δω, and a displacement of particle 1 alone is passed to particle 2 completely after π/Δω
    """
    traps = [harmonic_trap((0, 0, 0)), harmonic_trap((0, 4*μm, 0))]
    particles = [trap.bead for trap in traps]
    δ = equilibrium(traps, Coulomb())
    K = Coulomb().stiffness_blocks(np.array([t.position for t in traps]) + δ, particles)
    m = particles[0].m
    dynamical = np.array([[m*Ω**2 + K[0, 0, 1, 1], K[0, 1, 1, 1]], [K[1, 0, 1, 1], m*Ω**2 + K[1, 1, 1, 1]]]) / m
    ω_minus, ω_plus = np.sqrt(np.linalg.eigvalsh(dynamical))
    assert (ω_plus - ω_minus) / (2*np.pi) == pytest.approx(427.76, rel=1e-3)
    T_exchange = np.pi / (ω_plus - ω_minus)

    X0 = np.concatenate([δ[0], np.zeros(3), δ[1], np.zeros(3)])
    X0[1] += 1e-9
    Δt = 0.1*μs
    num_samples = int(1.6 * T_exchange / Δt)
    sim = MultiParticleFreeSpaceSimulation(traps=traps, interactions=[Coulomb()], X0=X0, num_samples=num_samples,
                                           Δt=Δt, seed=1, zero_mean=False)
    y1 = sim.traces['y1'].values - δ[0, 1]
    y2 = sim.traces['y2'].values - δ[1, 1]
    period = round(2*np.pi / Ω / Δt)
    starts = np.arange(0, num_samples - period, period)
    amplitude_1 = np.array([np.abs(y1[s:s + period]).max() for s in starts])
    amplitude_2 = np.array([np.abs(y2[s:s + period]).max() for s in starts])
    i = np.argmin(amplitude_1)
    assert starts[i] * Δt == pytest.approx(T_exchange, abs=2 * period * Δt)
    assert amplitude_1[i] < 0.03e-9
    assert amplitude_2[i] > 0.97e-9
    # the frequencies in the record are the predicted normal modes, in phase and out of phase, to 1/17 of their splitting
    frequencies = 2*np.pi * np.fft.rfftfreq(64 * len(y1), Δt)
    for mode, ω in ((y1 + y2, ω_minus), (y1 - y2, ω_plus)):
        spectrum = np.abs(np.fft.rfft(mode * np.hanning(len(mode)), 64 * len(mode)))
        assert frequencies[np.argmax(spectrum)] == pytest.approx(ω, abs=2*np.pi * 25)


def test_paul_traps_with_electrode_noise_and_coulomb():
    """Multi-particle runs accept per-particle noise blocks wider than 6 × 4 (a PaulTrap's electrode noise)"""
    from levisim.core.constants import e
    from levisim.physics import Coulomb, Gas, PaulTrap, Sphere, Trap
    from levisim.simulation.multi_particle import MultiParticleFreeSpaceSimulation
    S_V = 1e-14
    d_elec = 1e-3
    charge = 300
    traps = []
    for X in (-150e-6, 150e-6):
        paul = PaulTrap.ring(V_rf=300.0, Ω_rf=2 * np.pi * 200e3, r0=0.5e-3, voltage_noise_psd=S_V,
                             noise_distances=(d_elec, d_elec, d_elec))
        traps.append(Trap(fields=[paul], particle=Sphere(r=200e-9, charge=charge), gas=Gas(P=0.1), position=(X, 0, 0)))
    sim = MultiParticleFreeSpaceSimulation(traps=traps, interactions=[Coulomb()], num_samples=2000, Δt=0.05e-6,
                                           seed=1, backend='numpy')
    G = sim.noise_matrix()
    S = sim.noise_spectral_densities()
    # 2 particles × (3 thermal + 1 directional + 3 electrode) = 14 noise channels on 12 state components
    assert G.shape == (12, 14)
    assert len(S) == 14
    # two-sided force PSD from single-sided electrode voltage noise S_V: S_F = q² S_V / (2 d²)
    expected_S_elec = (charge * e)**2 * S_V / (2 * d_elec**2)
    for n, trap in enumerate(traps):
        row = 6 * n
        col = 7 * n
        # position rows have zero noise; momentum rows couple to thermal (cols 0..2) and electrode (cols 4..6)
        np.testing.assert_array_equal(G[row:row + 3, :], 0.0)
        np.testing.assert_array_equal(G[row + 3:row + 6, col:col + 3], np.eye(3))
        np.testing.assert_array_equal(G[row + 3:row + 6, col + 4:col + 7], np.eye(3))
        np.testing.assert_allclose(S[col:col + 3], trap.Sth, rtol=1e-12)
        np.testing.assert_allclose(S[col + 4:col + 7], expected_S_elec, rtol=1e-12)
    assert np.all(np.isfinite(sim.traces['x2'].values))
