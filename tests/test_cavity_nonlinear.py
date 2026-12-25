"""
Tests of the nonlinear CavitySimulation (levisim.simulation.nonlinear_cavity, model='nonlinear')

- the closed-form force and cavity drive against the optical potential they come from
- the Jacobian at the node equals MultiTrap's drift matrix (1×2, 2×2, 1×3)
- the off-node equilibrium, and the scattering-force equilibrium against Trap.z_eq_exact
- small-amplitude convergence to the linear model (spectra and pathwise)
- the measured Δt-convergence order of the split step
- the unstable 2×2 system: initial growth at max_growth_rate, then saturation
- the Duffing frequency shift of the tweezer against the exact period and FreeSpaceSimulation
- NumPy against numba, Heun against the split step, pair-force interactions, argument checks
"""
import re

import numpy as np
import pytest
from scipy.integrate import quad, solve_ivp
from scipy.linalg import expm

from levisim.core.constants import kB, ħ
from levisim.core.units import Hz, K, degrees, kHz, mbar, mm, nm, μs
from levisim.core.warnings import LevisimWarning
from levisim.multiphysics.covariance import quadrature_drift_matrix
from levisim.multiphysics.multitrap import MultiTrap
from levisim.multiphysics.output_modes import QuadratureSystem
from levisim.multiphysics.utils import shelf
from levisim.physics import coherent_scattering as cs
from levisim.physics.bead import Bead
from levisim.physics.fields import PaulTrap
from levisim.simulation import FreeSpaceSimulation, Heterodyne, Homodyne, PhotonNumber, Position
from levisim.simulation.backends import numba_available
from levisim.simulation.cavity import (
    CavitySimulation,
    _psd_square_root,
    van_loan_discretisation,
)
from levisim.simulation.nonlinear_cavity import NONLINEAR_TERMS, NonlinearCavityModel

ALL_TERMS = ('elements', 'coherent_scattering', 'cavity')
node = np.pi / 2
needs_numba = pytest.mark.skipif(not numba_available(), reason='long statistical run: needs numba')


def physical(num_traps, axes, Φ=None, **kwargs):
    if Φ is not None:
        kwargs['beads'] = [Bead(r=(60.1 + 0.1 * i) * nm, Φ=Φ[i]) for i in range(num_traps)]
    return MultiTrap(num_traps=num_traps, Cartesian_axes_per_trap=axes, cavity_kwargs=shelf.DEFAULT_cavity_kwargs,
                     gas_kwargs=kwargs.pop('gas_kwargs', shelf.DEFAULT_gas_kwargs), **kwargs)


def cold(T, **kwargs):
    """1×2 at the node with the bath at temperature T (pressure scaled to keep Γ), recoil off"""
    gas = dict(shelf.DEFAULT_gas_kwargs, T=T * K, P=shelf.DEFAULT_gas_kwargs['P'] * T / 300)
    return physical(1, 2, gas_kwargs=gas, photon_recoil=False, **kwargs)


@pytest.fixture(scope='module')
def off_node():
    return physical(1, 3, Φ=[np.pi / 4])


# --------------------------------------------------------------------------------------------------
# the force and the drive
# --------------------------------------------------------------------------------------------------
def test_optical_force_is_minus_the_gradient_of_the_potential(off_node):
    trap, E0 = off_node.traps[0], off_node.cavity.E0
    α = (off_node.cavity.A0 + 1j * off_node.cavity.P0) / 2 * np.exp(-0.3j)
    rng = np.random.default_rng(0)
    points = [np.zeros(3), np.array([30e-9, -20e-9, 40e-9]), rng.normal(size=3) * 200e-9, np.array([0.5e-6, 0.3e-6, 1e-6])]
    for terms in (('tweezer',), ('coherent_scattering',), ('cavity',), ('tweezer', 'coherent_scattering', 'cavity')):
        for r in points:
            F = cs.optical_force(r, trap, E0, α, terms)
            h = 1e-11
            F_fd = np.zeros(3)
            for j in range(3):
                e = np.zeros(3)
                e[j] = h
                U = [cs.optical_potential(r + s * e, trap, E0, α, terms) for s in (2, 1, -1, -2)]
                F_fd[j] = -(-U[0] + 8 * U[1] - 8 * U[2] + U[3]) / (12 * h)
            # the scale floor is the tweezer force of a 1 nm displacement (the force vanishes at the centre)
            scale = max(np.max(np.abs(F)), trap.kx * 1e-9)
            assert np.max(np.abs(F - F_fd)) < 1e-6 * scale, (terms, r)
        stacked = cs.optical_force(np.array(points), trap, E0, α, terms)
        assert np.array_equal(stacked[1], cs.optical_force(points[1], trap, E0, α, terms))
    # the tweezer term is Tweezer.force bit for bit, and the static force matches static_cavity_force
    for r in points:
        assert np.array_equal(cs.optical_force(r, trap, E0, 0, ('tweezer',)), trap.tweezer.force(r, 0.0, trap.bead))
    α0 = (off_node.cavity.A0 + 1j * off_node.cavity.P0) / 2
    np.testing.assert_allclose(cs.optical_force(np.zeros(3), trap, E0, α0, ('coherent_scattering', 'cavity')),
                               cs.static_cavity_force(trap, E0, α0), rtol=1e-12)
    with pytest.raises(ValueError, match='unknown'):
        cs.optical_force(np.zeros(3), trap, E0, α0, ('nope',))


def test_cavity_drive_is_conjugate_to_the_force(off_node):
    """dα/dt = -(i/ħ)∂U/∂α*: the drive and the force come from the same energy"""
    from levisim.core.constants import ħ
    trap, E0 = off_node.traps[0], off_node.cavity.E0
    α = (off_node.cavity.A0 + 1j * off_node.cavity.P0) / 2
    terms = ('coherent_scattering', 'cavity')
    for r in (np.zeros(3), np.array([40e-9, -10e-9, 60e-9])):
        h = 1e-3 * abs(α)
        dU_dR = (cs.optical_potential(r, trap, E0, α + h, terms) - cs.optical_potential(r, trap, E0, α - h, terms)) / (2 * h)
        dU_dI = (cs.optical_potential(r, trap, E0, α + 1j * h, terms) - cs.optical_potential(r, trap, E0, α - 1j * h, terms)) / (2 * h)
        expected = -1j / ħ * 0.5 * (dU_dR + 1j * dU_dI)
        drive = cs.cavity_drive(r, trap, E0, α)
        assert abs(drive - expected) < 1e-10 * abs(drive)
    # at the trap centre the scattering drive is levisim's static drive i·ωd·sinθ·cosΦ·e^{iφ}
    φ = 0.7
    drive0 = cs.cavity_drive(np.zeros(3), trap, E0, 0.0, φ=φ, terms=('coherent_scattering',))
    expected0 = 1j * trap.ωd * np.sin(trap.drive_tweezer.θ) * np.cos(trap.bead.Φ) * np.exp(1j * φ)
    assert abs(drive0 - expected0) < 1e-12 * abs(expected0)
    # amplitude and its gradient
    r = np.array([20e-9, 30e-9, -50e-9])
    D, gradD = cs.scattering_amplitude(r, trap), cs.scattering_amplitude_gradient(r, trap)
    for j in range(3):
        e = np.zeros(3)
        e[j] = 1e-11
        fd = (cs.scattering_amplitude(r + e, trap) - cs.scattering_amplitude(r - e, trap)) / 2e-11
        assert abs(fd - gradD[j]) < 1e-5 * np.abs(gradD).max()
    assert abs(D) <= np.sin(trap.drive_tweezer.θ)


# --------------------------------------------------------------------------------------------------
# linearisation
# --------------------------------------------------------------------------------------------------
@pytest.mark.parametrize('num_traps, axes', [(1, 2), (2, 2), (1, 3)])
def test_jacobian_equals_the_drift_matrix_at_the_node(num_traps, axes):
    mtrap = physical(num_traps, axes)
    model = NonlinearCavityModel(mtrap, damping='symmetric')
    idx = model.modelled_indices()
    J = model.jacobian[np.ix_(idx, idx)]
    A = quadrature_drift_matrix(mtrap.drift_matrix)
    scale = np.abs(A).max()
    assert np.abs(J - A).max() <= 1e-11 * scale
    # every entry above round-off (MultiTrap's cos(π/2) leaves ~1e-18 relative entries) to 1e-11
    big = np.abs(A) > 1e-12 * scale
    assert np.all(np.abs(J - A)[big] <= 1e-11 * np.abs(A[big]))
    assert abs(model.α_eq) < 1e-9 and np.abs(model.r_eq).max() < 1e-20
    # the modelled block has MultiTrap's eigenvalues; the axes MultiTrap leaves out are decoupled at
    # the node (gz ∝ cos Φ = 0), so they only add their own weakly damped modes (-Γ/2)
    eig = lambda M: np.sort_complex(np.round(np.linalg.eigvals(M), 3))
    np.testing.assert_allclose(eig(J), eig(A), rtol=1e-8)
    # the physical (velocity) damping differs only in the damping entries: -Γ on P instead of -Γ/2 on X and P
    velocity = NonlinearCavityModel(mtrap, damping='velocity')
    D = velocity.jacobian - model.jacobian
    for p in range(num_traps):
        for a in range(3):
            iX = 2 + 6 * p + 2 * a
            Γ = model.Γ[p, a]
            assert D[iX, iX] == pytest.approx(Γ / 2, rel=1e-12, abs=0)
            assert D[iX + 1, iX + 1] == pytest.approx(-Γ / 2, rel=1e-12, abs=0)
            D[iX, iX] = D[iX + 1, iX + 1] = 0
    assert np.abs(D).max() <= 1e-9 * scale
    # the noise: the symmetric form reproduces QuadratureSystem.from_multitrap's diffusion
    reference = QuadratureSystem.from_multitrap(mtrap).diffusion_matrix
    np.testing.assert_allclose(model.quadrature_system.diffusion_matrix[np.ix_(idx, idx)], reference, rtol=1e-12)


def test_off_node_equilibrium_and_linearisation(off_node):
    model = NonlinearCavityModel(off_node, damping='symmetric')
    # converged: the drift vanishes to round-off of its terms
    assert np.abs(model.residual).max() < 1e-12 * np.abs(model.jacobian).max() * np.abs(model.u_eq).max()
    # the coherent-scattering force pushes the bead tens of nm along z (Phase 1: ~33 nm estimate)
    assert 25 * nm < model.r_eq[0, 2] < 45 * nm
    assert np.abs(model.r_eq[0, :2]).max() < 10 * nm
    # the static field at the true equilibrium differs from MultiTrap's (the scattering phase ψ(z_eq))
    α_MT = (off_node.cavity.A0 + 1j * off_node.cavity.P0) / 2
    assert abs(model.α_eq - α_MT) > 0.05 * abs(α_MT)
    assert abs(abs(model.α_eq) / abs(α_MT) - 1) < 0.1
    # MultiTrap linearises at the trap centre: its drift matrix differs at the per-cent level
    idx = model.modelled_indices()
    A = quadrature_drift_matrix(off_node.drift_matrix)
    rel = np.abs(model.jacobian[np.ix_(idx, idx)] - A).max() / np.abs(A).max()
    assert 1e-3 < rel < 0.1
    # mechanical frequencies at the true equilibrium within 0.2 kHz of MultiTrap's
    freq = lambda M: np.sort(np.abs(np.linalg.eigvals(M).imag))[::2] / (2 * np.pi)
    assert np.abs(freq(model.jacobian[np.ix_(idx, idx)])[:3] - freq(A)[:3]).max() < 200
    # a strongly driven system (three beads with equal tweezer phases) needs the trust region
    strong = NonlinearCavityModel(physical(3, 2, Φ=[45 * degrees, 52 * degrees, 59 * degrees], φn_dict={2: 0.0, 3: 0.0}))
    assert np.abs(strong.r_eq[:, 2]).max() < 150 * nm


def test_scattering_force_equilibrium_matches_the_trap():
    """With a PhotonRecoil element (and the bead at the node) the equilibrium is Trap.z_eq_exact"""
    mtrap = physical(1, 3, trap_kwargs=[{'photon_recoil': True}])
    model = NonlinearCavityModel(mtrap)
    trap = mtrap.traps[0]
    assert model.r_eq[0, 2] == pytest.approx(trap.z_eq_exact, rel=1e-9, abs=0)
    assert abs(model.r_eq[0, 0]) < 1e-15 and abs(model.r_eq[0, 1]) < 1e-15
    # the stiffness there is the tweezer's at z_eq (softer than at the focus)
    K_eq = model.stiffness_at_equilibrium()[0]
    K_fd = sum(element.stiffness(np.array([0, 0, trap.z_eq_exact]), trap.bead) for element in trap.fields)
    np.testing.assert_allclose(np.diag(K_eq), np.diag(K_fd), rtol=1e-7)


# --------------------------------------------------------------------------------------------------
# small amplitude: the linear model
# --------------------------------------------------------------------------------------------------
def test_the_remainder_is_what_the_linear_model_leaves_out():
    """
    remainder(u) = f(u_eq + u) - f(u_eq) - J·u is quadratic in a small u, a quarter for half of it, if J is the whole
    Jacobian at the equilibrium; with every term linearised there is none
    """
    mtrap = physical(1, 3, Φ=[0.6])
    model = NonlinearCavityModel(mtrap)
    u = np.random.default_rng(1).normal(size=(1, model.n)) * 20
    R = [np.linalg.norm(model.remainder(share * u)) for share in (1, 1/2, 1/4)]
    assert R[2] > 0
    assert [R[0] / R[1], R[1] / R[2]] == pytest.approx([4, 4], abs=0.1)
    assert not np.any(NonlinearCavityModel(mtrap, linearised_terms=ALL_TERMS).remainder(u))


def test_pathwise_difference_from_the_linear_model_scales_with_amplitude():
    differences = []
    for T in (3, 0.03):
        kw = {'model': 'nonlinear', 'damping': 'symmetric', 'num_samples': 2**12, 'Δt': 0.1 * μs, 'seed': 7,
              'num_trajectories': 2, 'detection': [Homodyne(), Position('x1')], 'backend': 'numpy'}
        mtrap = cold(T)
        a = CavitySimulation(mtrap, **kw)
        kw['detection'] = [Homodyne(), Position('x1')]
        b = CavitySimulation(mtrap, linearised_terms=ALL_TERMS, **kw)
        differences.append(np.std(a.records['homodyne'] - b.records['homodyne']) / np.std(b.records['homodyne']))
    # leading nonlinearity is quadratic: relative difference ∝ amplitude ∝ √T (factor 10 for 100× T)
    assert differences[0] < 0.05
    assert 5 < differences[0] / differences[1] < 20


def expected_psd(sim, label, segment):
    """
    The expected value of `averaged_psd` for segments of this many samples: the exact spectrum of the record through their
    Hann window, i.e. the transform of (autocovariance of the record)·(autocorrelation of the window)
    """
    f = np.fft.rfftfreq(2**17, sim.Δt)
    f[0] = f[1]
    autocovariance = np.fft.irfft(sim.record_spectrum(label, f, kind='discrete'))[:segment]
    window = 0.5 - 0.5 * np.cos(2 * np.pi * np.arange(segment) / segment)
    overlap = np.fft.ifft(np.abs(np.fft.fft(window, 2 * segment))**2).real[:segment] / np.sum(window**2)
    overlap[1:] *= 2        # the lags of both signs
    return np.fft.rfft(autocovariance * overlap).real


@needs_numba
def test_small_amplitude_spectra_converge_to_the_linear_model():
    """
    The lines are 1 kHz wide and the bins 2.4 kHz, so the window raises their wings, by 5 % in the median over 100-160 kHz:
    it belongs to the expected value. The tolerances are 5 standard errors of the mean over each band (from 12 seeds)
    """
    mtrap = cold(0.03)
    detection = lambda: [Homodyne(), Position('x1'), Position('y1')]
    nl = CavitySimulation(mtrap, model='nonlinear', damping='symmetric', num_samples=2**16, Δt=0.1 * μs, seed=21,
                          num_trajectories=16, detection=detection(), backend='numba')
    lin = CavitySimulation(mtrap, model='linear', num_samples=16, Δt=0.1 * μs, seed=1, detection=detection())
    for label in ('homodyne', 'x1', 'y1'):
        f, S = nl.averaged_psd(label, num_segments=16)
        ratio = S / expected_psd(lin, label, 2**12)
        for (lo, hi), tolerance in {(3e3, 100e3): 0.05, (100e3, 160e3): 0.05, (160e3, 400e3): 0.04, (1e6, 4.9e6): 0.015}.items():
            band = (f > lo) & (f < hi)
            assert np.mean(ratio[band]) == pytest.approx(1, abs=tolerance), (label, lo, hi)


# --------------------------------------------------------------------------------------------------
# convergence order
# --------------------------------------------------------------------------------------------------
def _split_path(model, u0, Φδ, ξ, level, δ):
    """Strang splitting with h = 2^level·2δ driven by fine exact linear increments ξ (shared path)"""
    half = 2**level
    h = 2 * half * δ
    steps = ξ.shape[0] // (2 * half)
    u, j = u0.copy(), 0

    def linear(u, count):
        nonlocal j
        for _ in range(count):
            u = u @ Φδ.T + ξ[j]
            j += 1
        return u

    R = model.remainder
    u = linear(u, half)
    for s in range(steps):
        k1 = R(u)
        k2 = R(u + h / 2 * k1)
        k3 = R(u + h / 2 * k2)
        k4 = R(u + h * k3)
        u = u + h / 6 * (k1 + 2 * k2 + 2 * k3 + k4)
        u = linear(u, 2 * half if s < steps - 1 else half)
    return u


def strong_errors(model, T, δ, K_paths, levels, amplitude, seed=0):
    system = model.quadrature_system
    Φδ, Qδ = van_loan_discretisation(system.A, system.diffusion_matrix, δ)
    rng = np.random.default_rng(seed)
    ξ = rng.standard_normal((round(T / δ), K_paths, model.n)) @ _psd_square_root(Qδ).T
    u0 = amplitude * rng.standard_normal((K_paths, model.n)) @ np.linalg.cholesky(model.steady_state_covariance()).T
    paths = {level: _split_path(model, u0, Φδ, ξ, level, δ) for level in levels}
    reference = paths[levels[0]]
    scale = np.sqrt(np.mean(reference**2, axis=0))
    h = np.array([2**level * 2 * δ for level in levels[1:]])
    error = np.array([np.sqrt(np.mean(np.sum(((paths[level] - reference) / scale)**2, axis=1))) for level in levels[1:]])
    return h, error


def test_split_step_convergence_order(off_node):
    """
    Measured, not assumed: errors against a fine reference on the SAME Brownian path (fine exact
    linear increments composed exactly). At 10× the thermal amplitude the strong order is ≈ 2 (the
    Strang splitting error); at the thermal amplitude it falls to ≈ 1 at small h.
    """
    model = NonlinearCavityModel(off_node)
    δ = 0.0078125 * μs / 2
    h, error = strong_errors(model, 4 * μs, δ, 32, [0, 2, 3, 4, 5], amplitude=10.0)
    order = np.polyfit(np.log(h), np.log(error), 1)[0]
    assert 1.6 < order < 2.4, order
    # at the default Δt = 0.1 μs and thermal amplitude the error is tiny relative to the rms
    h, error = strong_errors(model, 4 * μs, δ, 32, [0, 4], amplitude=1.0)
    assert h[0] == pytest.approx(0.125 * μs, rel=1e-12, abs=0)
    assert error[0] < 1e-4


def paul_and_tweezer():
    """A charged sphere in a tweezer and a linear Paul trap whose field turns 25 times in 5 μs"""
    paul = PaulTrap.linear(V_rf=2000.0, Ω_rf=5000*kHz, r0=0.1*mm, U_endcap=0.0, z0=0.1*mm, κ_geom=0.3)
    return MultiTrap(num_traps=1, Cartesian_axes_per_trap=2, cavity_kwargs=shelf.DEFAULT_cavity_kwargs, gas_kwargs=shelf.DEFAULT_gas_kwargs,
                     beads=[Bead(Φ=node - 20*degrees, charge=300)], trap_kwargs=[{'extra_fields': [paul]}], dropped_axis_warning=False)


@pytest.mark.parametrize('substeps', [1, 4])
@pytest.mark.parametrize('system, integrator, backend', [       # (Heun has no compiled loop)
    ('off_node', 'split', 'numpy'), pytest.param('off_node', 'split', 'numba', marks=needs_numba), ('off_node', 'heun', 'numpy'),
    ('paul_and_tweezer', 'split', 'numpy'), ('paul_and_tweezer', 'heun', 'numpy'),
])
def test_the_simulation_converges_to_the_equations_of_motion(system, backend, integrator, substeps, off_node):
    """
    Without noise, with the steps and substeps of CavitySimulation itself: the error against an integration of
    du/dt = J·u + R(u, t) with an adaptive scheme falls as Δt², at every phase of an rf field (the tests above use a copy of
    the splitting)
    """
    mtrap = off_node if system == 'off_node' else paul_and_tweezer()
    model = NonlinearCavityModel(mtrap)
    u0 = 10 * np.sqrt(np.diag(model.steady_state_covariance())) * np.resize([1, -0.5, 0.7], model.n)
    T = 5*μs
    exact = solve_ivp(lambda t, u: model.jacobian @ u + model.remainder(u[None], t)[0], (0, T), u0, method='DOP853', rtol=1e-11, atol=1e-11).y[:, -1]

    class Noiseless(CavitySimulation):
        def standard_normals(self, shape):
            return np.zeros(shape)

    errors = []
    steps = np.array([64, 128, 256]) * (8 if integrator == 'heun' else 1)
    for N in steps:
        sim = Noiseless(mtrap, model='nonlinear', num_samples=N // substeps, Δt=T * substeps / N, substeps=substeps,
                        integrator=integrator, initial_state=u0, backend=backend, detection=[Homodyne()])
        assert sim.backend_used == backend
        errors.append(np.max(np.abs(sim.u_final[0] - exact) / np.abs(u0)))
    order = -np.polyfit(np.log(steps), np.log(errors), 1)[0]
    assert 1.95 < order < 2.1 and errors[-1] < 2e-3, (order, errors)     # 2.00 and 4e-7, 2.03 and 8e-4 with the rf field


# --------------------------------------------------------------------------------------------------
# beyond the spectra
# --------------------------------------------------------------------------------------------------
@pytest.mark.parametrize('damping', ['velocity', 'symmetric'])
def test_a_motion_beside_the_cavity_has_the_temperature_of_the_gas(damping):
    """z at the node, not cooled: at 1e-2 mbar the recoil adds ħΩΓ_rec/(k_B·Γ) = 0.007 K. The noise of 'velocity' was not tested"""
    mtrap = physical(1, 2, gas_kwargs={'P': 1e-2*mbar, 'T': 300.0})
    model = NonlinearCavityModel(mtrap, damping=damping)
    trap, i, Ω = mtrap.traps[0], model.labels.index('z1'), model.Ω[0, 2]
    V = model.steady_state_covariance()
    recoil = ħ * Ω * trap.photon_recoil_heating_rates['z'] / (kB * trap.Γth_j['z'])
    for quadrature in (2 * i, 2 * i + 1):
        assert ħ * Ω * V[quadrature, quadrature] / (2 * kB) == pytest.approx(300 + recoil, rel=1e-4, abs=0)


def test_the_steady_start_has_the_steady_covariance(off_node):
    """With the unit vectors as the random numbers of n trajectories, the states at the start are the columns of L, L·Lᵀ = V"""
    n = 8
    sim = CavitySimulation(off_node, model='nonlinear', num_samples=1, num_trajectories=n, seed=1)
    sim.standard_normals = lambda shape: np.eye(n).reshape(shape)
    u0 = sim.initial_state()
    V = sim.nonlinear_model.steady_state_covariance()
    scale = np.sqrt(np.diag(V))
    np.testing.assert_allclose((u0.T @ u0) / np.outer(scale, scale), V / np.outer(scale, scale), atol=1e-12, rtol=0)


def test_a_start_state_that_the_trap_does_not_hold_is_named(levisim_warnings):
    """
    At 1e-9 mbar the linearised model has z at 7e4 K, in a trap 25 000 K deep. On the axis of a tweezer the force is that of a
    spring times (1 + z²/zR²)⁻²
    """
    def start(P, **kwargs):
        mtrap, before = physical(1, 2, gas_kwargs={'P': P*mbar, 'T': 300.0}), len(levisim_warnings)
        CavitySimulation(mtrap, model='nonlinear', num_samples=2, seed=1, **kwargs)
        return [w for w in list(levisim_warnings)[before:] if 'no steady state of the trap' in w], mtrap.traps[0].tweezer.zR

    (message,), zR = start(1e-9)
    T, σ, change = (float(re.search(pattern, message).group(1)) for pattern in (r'temperature of (\S+) K', r'deviation of (\S+) nm', r'by (\S+) %'))
    assert 'starts z1' in message and "initial_state='equilibrium'" in message and 6e4 < T < 9e4
    assert change == pytest.approx(100 * (1 - (1 + (2 * σ*nm / zR)**2)**-2), abs=1)
    assert not start(1e-9, initial_state='equilibrium')[0]
    assert not start(1e-9, linearised_terms=ALL_TERMS)[0]
    assert not start(1e-6)[0]


def _energies(sim):
    """(X² + P²)/4 per mechanical axis, shape (K, T, 3N)"""
    s = sim.states
    return 0.25 * (s[..., 2::2]**2 + s[..., 3::2]**2)


@needs_numba
def test_unstable_system_grows_at_max_growth_rate_then_saturates():
    mtrap = physical(2, 2)          # built-in phases 0°, 90°: unstable
    assert not mtrap.is_stable
    sim = CavitySimulation(mtrap, model='nonlinear', num_samples=80_000, Δt=0.1 * μs, seed=2, num_trajectories=4,
                           initial_state='equilibrium', store_state=True, detection=[Homodyne()], backend='numba')
    assert sim.system.largest_growth_rate() == pytest.approx(mtrap.max_growth_rate, rel=1e-9)
    E = _energies(sim)[..., [0, 1, 3, 4]].sum(-1)       # x and y of both beads
    t = np.arange(E.shape[1]) * sim.Δt
    rates = []
    for k in range(E.shape[0]):
        i0, i1 = np.argmax(E[k] > 1e4), np.argmax(E[k] > 1e7)
        assert 0 < i0 < i1
        rates.append(np.polyfit(t[i0:i1], np.log(E[k, i0:i1]), 1)[0] / 2)
    assert np.mean(rates) == pytest.approx(mtrap.max_growth_rate, rel=0.03)     # 3 standard errors
    # it saturates: every trajectory peaks within the run and is below its peak at the end (8 ms); the
    # motion stays bounded and finite. How fast a saturated trajectory decays afterwards depends on the
    # noise path: with seed 2 all four were below 10% of their peak at 8 ms in levisim 0.1.x, but with
    # seed 3 one stays at 87%, and with the radiation-reaction corrected polarisability (a 5e-5
    # change of every cavity coupling) two of the four of seed 2 are at 56% and 79%
    assert np.all(np.isfinite(sim.states))
    peak = E.max(axis=1)
    assert np.all(np.argmax(E, axis=1) < E.shape[1] - 1)
    assert np.all(E[:, -1] < peak)
    assert np.min(E[:, -1] / peak) < 1e-2
    y = sim.states[..., 2 + 2] * sim.nonlinear_model.zpf[0, 1]
    assert np.abs(y).max() < 1e-6


def test_tweezer_duffing_shift_matches_exact_period_and_free_space():
    gas = {'P': 1e-12 * mbar, 'T': 300 * K, 'vth': 500}
    mtrap = physical(1, 3, gas_kwargs=gas, photon_recoil=False, trap_kwargs=[{'Γ_fbx': 0, 'Γ_fby': 0, 'Γ_fbz': 0}])
    trap = mtrap.traps[0]
    a = 200 * nm
    model = NonlinearCavityModel(mtrap, terms=('elements',))
    u0 = np.zeros(model.n)
    u0[2] = a / model.zpf[0, 0]
    Δt = 0.1 * μs
    sim = CavitySimulation(mtrap, model='nonlinear', terms=('elements',), num_samples=10_000, Δt=Δt, seed=1,
                           initial_state=u0, store_state=True, detection=[Position('x1')], backend='numpy')
    x = sim.absolute_states[0, :, 2] * model.zpf[0, 0]

    def frequency(x, dt):
        sign = np.signbit(x)
        i = np.where(sign[1:] != sign[:-1])[0]
        tc = (i + x[i] / (x[i] - x[i + 1])) * dt
        return (len(tc) - 1) / 2 / (tc[-1] - tc[0])

    m, w = trap.bead.m, trap.tweezer.wx0
    U0 = np.real(trap.α_eff) / 4 * trap.tweezer.E0**2
    U = lambda x: -U0 * np.exp(-2 * x**2 / w**2)
    period = 4 * quad(lambda θ: a * np.cos(θ) / np.sqrt(2 * (U(a) - U(a * np.sin(θ))) / m), 0, np.pi / 2, limit=200)[0]
    f_sim = frequency(x, Δt)
    assert f_sim == pytest.approx(1 / period, rel=2e-5)
    assert trap.Ωj['x'] / (2 * np.pi) - f_sim > 5e3       # a 5.4 kHz softening at 200 nm
    # FreeSpaceSimulation of the same trap converges to the same frequency (its Kasdin RK4 needs Δt ≤ 0.02 μs)
    dt = 0.01 * μs
    free = FreeSpaceSimulation(trap=trap, num_samples=100_000, Δt=dt, X0=np.array([a, 0, 0, 0, 0, 0]), seed=1,
                               zero_mean=False, backend='auto')
    assert frequency(free.X[:, 0], dt) == pytest.approx(f_sim, rel=2e-5)


# --------------------------------------------------------------------------------------------------
# backends, integrators, interactions, records, arguments
# --------------------------------------------------------------------------------------------------
@pytest.mark.skipif(not numba_available(), reason='needs numba')
@pytest.mark.parametrize('stage', ['rk4', 'rk2'])
def test_numpy_and_numba_agree(off_node, stage):
    def kw():
        return {'model': 'nonlinear', 'num_samples': 1500, 'Δt': 0.1 * μs, 'seed': 3, 'store_state': True,
                'num_trajectories': 3, 'substeps': 2, 'nonlinear_stage': stage,
                'detection': [Homodyne(), PhotonNumber(), Position('z1')]}
    a = CavitySimulation(off_node, backend='numpy', **kw())
    b = CavitySimulation(off_node, backend='numba', **kw())
    assert (a.backend_used, b.backend_used) == ('numpy', 'numba')
    np.testing.assert_allclose(b.states, a.states, rtol=1e-9, atol=1e-11 * np.abs(a.states).max())
    for label in a.records:
        np.testing.assert_allclose(b.records[label], a.records[label], rtol=1e-9, atol=1e-11 * np.abs(a.records[label]).max())


@pytest.mark.slow
@pytest.mark.parametrize('integrator, substeps', [('split', 1), ('heun', 8)])
def test_both_integrators_reproduce_the_exact_transient_covariance(integrator, substeps):
    """
    From rest at the equilibrium the covariance of the linearised model is V(t) = V∞ - exp(At)·V∞·exp(Aᵀt).
    With a bath at 3 K the motion stays small enough for the nonlinear terms to be negligible. Every entry of
    the 8 × 8 matrix is compared within five standard errors of a sample covariance, sqrt((V_ii·V_jj + V_ij²)/K).
    """
    mtrap, K, N = cold(3), 2000, 100
    sim = CavitySimulation(mtrap, model='nonlinear', integrator=integrator, substeps=substeps, num_samples=N, Δt=0.1 * μs,
                           num_trajectories=K, seed=5, initial_state='zero', store_state=True, backend='numpy',
                           detection=[Position('x1')])
    assert ('Heun' in sim.RK_method) == (integrator == 'heun')
    model = sim.nonlinear_model
    V_ss = model.steady_state_covariance()
    propagator = expm(model.quadrature_system.A * N * sim.Δt)
    V = V_ss - propagator @ V_ss @ propagator.T
    final = sim.states[:, -1]
    standard_error = np.sqrt((np.outer(np.diag(V), np.diag(V)) + V**2) / K)
    assert np.all(np.abs(final.T @ final / K - V) < 5 * standard_error)


def test_the_noises_of_the_substeps_add_up_to_that_of_the_step():
    """The half and full linear steps of substeps=4 have together the exact covariance Q(Δt) of one step"""
    sim = CavitySimulation(physical(1, 3, Φ=[0.6]), model='nonlinear', num_samples=2, Δt=0.4 * μs, substeps=4, seed=1,
                           detection=[Position('x1')], backend='numpy')
    split, augmented = sim.split, sim.augmented
    Q = van_loan_discretisation(augmented['A'], augmented['B'] @ augmented['N'] @ augmented['B'].T, sim.Δt)[1]
    V = split['L_half'] @ split['L_half'].T
    for step in ('full', 'full', 'full', 'half'):
        V = split[f'Φ_{step}'] @ V @ split[f'Φ_{step}'].T + split[f'L_{step}'] @ split[f'L_{step}'].T
    np.testing.assert_allclose(V, Q, rtol=0, atol=1e-12 * np.abs(Q).max())


def test_an_rf_field_goes_on_from_one_block_of_random_numbers_to_the_next(monkeypatch):
    monkeypatch.setattr(CavitySimulation, 'standard_normals', lambda self, shape: np.zeros(shape))
    system = paul_and_tweezer()
    whole, parts = (CavitySimulation(system, model='nonlinear', num_samples=200, Δt=0.02 * μs, chunk_size=chunk_size,
                                     detection=[Position('x1')], backend='numpy', initial_state=np.full(8, 100.0)).records['x1']
                    for chunk_size in (200, 37))
    assert np.ptp(whole) > 0
    np.testing.assert_allclose(parts, whole, rtol=0, atol=1e-10 * np.abs(whole).max())


def test_the_feedback_option_adds_a_damping_without_noise():
    """z at the node, uncoupled: with feedback=True its variance falls by Γ/(Γ + Γ_fb)"""
    mtrap = physical(1, 3, Φ=[node], trap_kwargs=[{'Γ_fbx': 0, 'Γ_fby': 0, 'Γ_fbz': 50.0}])
    without, cooled = (NonlinearCavityModel(mtrap, feedback=feedback).steady_state_covariance()[6:8, 6:8] for feedback in (False, True))
    Γ = mtrap.traps[0].Γth_j['z']
    np.testing.assert_allclose(np.diag(cooled) / np.diag(without), Γ / (Γ + 50.0), rtol=1e-6)


def test_the_same_seed_gives_the_same_nonlinear_run():
    mtrap = cold(3)
    kw = {'model': 'nonlinear', 'num_samples': 2**8, 'Δt': 0.1 * μs, 'num_trajectories': 2, 'backend': 'numpy'}
    first, again, other = (CavitySimulation(mtrap, seed=seed, detection=[Position('x1')], **kw).records['x1'] for seed in (5, 5, 6))
    assert np.array_equal(first, again)
    assert not np.array_equal(first, other)


def test_explicit_numba_without_a_compiled_kernel_raises():
    from levisim.simulation.backends import UnsupportedBackendError
    kw = {'model': 'nonlinear', 'num_samples': 64, 'Δt': 0.1 * μs, 'seed': 1, 'detection': [Position('x1')]}
    with pytest.raises(UnsupportedBackendError, match='heun'):
        CavitySimulation(cold(3), integrator='heun', backend='numba', **kw)
    # backend='auto' runs the same configuration with NumPy
    assert CavitySimulation(cold(3), integrator='heun', backend='auto', **kw).backend_used == 'numpy'


class SpringStub:
    """A stand-in Interaction (the round-5 interface): a linear spring between particles 1 and 2"""

    def __init__(self, k, rest):
        self.k, self.rest = k, rest

    def forces(self, positions, particles, t=0.0):
        d = positions[1] - positions[0]
        F = self.k * (np.linalg.norm(d) - self.rest) * d / np.linalg.norm(d)
        return np.array([F, -F])

    def stiffness_blocks(self, positions0, particles):
        raise NotImplementedError


def test_pair_interactions_enter_the_drift_and_the_jacobian():
    mtrap = physical(2, 2)
    trap_positions = np.array([[0, 0, 0], [5e-6, 0, 0]])
    k = 1e-7
    model = NonlinearCavityModel(mtrap, interactions=[SpringStub(k, rest=5e-6)], trap_positions=trap_positions,
                                 damping='symmetric')
    assert not model.compilable
    # at rest length no static force: the equilibrium is unchanged, and the spring adds k between x1 and x2
    plain = NonlinearCavityModel(mtrap, damping='symmetric')
    J = model.jacobian - plain.jacobian
    iP1, iX2 = 2 + 1, 2 + 6
    expected = k * model.zpf[1, 0] * model.parameters[0, 3]      # dP_x1/dX_x2 = k·zpf_x2/(m Ω zpf_x1)
    assert J[iP1, iX2] == pytest.approx(expected, rel=1e-6)
    # a spring shorter than the trap separation pulls the beads towards each other
    stretched = NonlinearCavityModel(mtrap, interactions=[SpringStub(k, rest=4.9e-6)], trap_positions=trap_positions)
    assert stretched.r_eq[0, 0] > 0 > stretched.r_eq[1, 0]
    sim = CavitySimulation(mtrap, model='nonlinear', interactions=[SpringStub(k, rest=5e-6)], trap_positions=trap_positions,
                           num_samples=50, seed=1, backend='auto', detection=[Homodyne()], initial_state='equilibrium')
    assert sim.backend_used == 'numpy'


def test_records_and_state_conventions(off_node):
    sim = CavitySimulation(off_node, model='nonlinear', num_samples=200, Δt=0.1 * μs, seed=1, store_state=True,
                           detection=[Homodyne(), PhotonNumber(), Position('z1')])
    model = sim.nonlinear_model
    assert sim.system.labels == ['cavity', 'x1', 'y1', 'z1']
    assert sim.static_field('cavity') == model.α_eq
    assert sim.detection[1].α_used == model.α_eq
    assert sim.zero_point_fluctuation('z1') == model.zpf[0, 2]
    np.testing.assert_array_equal(sim.absolute_states, sim.states + model.u_eq)
    # default detection: homodyne plus every axis of every particle (MultiTrap models only x, y here)
    default = physical(1, 2).simulate(model='nonlinear', num_samples=10, seed=1)
    assert list(default.records) == ['homodyne', 'x1', 'y1', 'z1']


def test_theory_spectra_are_those_of_the_linearised_model():
    """At the node the equilibrium is the centre of the trap, and both models have the same spectra of every record"""
    mtrap = physical(1, 3, Φ=[node])
    detection = lambda: [Homodyne(), Heterodyne(Ωhet=1e6 * Hz), Position('x1'), Position('y1'), Position('z1')]
    linear = CavitySimulation(mtrap, num_samples=2, seed=1, detection=detection())
    nonlinear = CavitySimulation(mtrap, model='nonlinear', damping='symmetric', num_samples=2, seed=1, detection=detection(),
                                 initial_state='equilibrium')
    f = np.concatenate([np.linspace(5e3, 400e3, 80), [1e6, 4.9e6]])
    for label in linear.records:
        for kind in ('discrete', 'continuous'):
            np.testing.assert_allclose(nonlinear.record_spectrum(label, f, kind=kind), linear.record_spectrum(label, f, kind=kind),
                                       rtol=1e-9, err_msg=label)


def test_argument_checks(off_node):
    toy = MultiTrap(num_traps=1, Cartesian_axes_per_trap=2, toy_params=shelf.PHASE_EQUAL_toy_params)
    with pytest.raises(ValueError, match='physical parameters'):
        toy.simulate(model='nonlinear', num_samples=2)
    with pytest.raises(TypeError, match='physical parameters'):
        CavitySimulation(QuadratureSystem.from_multitrap(off_node), model='nonlinear', num_samples=2)
    with pytest.raises(ValueError, match='damping'):
        off_node.simulate(model='nonlinear', num_samples=2, damping='viscous')
    with pytest.raises(ValueError, match='unknown terms'):
        off_node.simulate(model='nonlinear', num_samples=2, terms=('tweezer',))
    with pytest.raises(ValueError, match='integrator'):
        off_node.simulate(model='nonlinear', num_samples=2, integrator='euler')
    with pytest.raises(ValueError, match='nonlinear_stage'):
        off_node.simulate(model='nonlinear', num_samples=2, nonlinear_stage='rk3')
    with pytest.raises(ValueError, match='substeps'):
        off_node.simulate(model='nonlinear', num_samples=2, substeps=0)
    with pytest.raises(TypeError, match="only to model='nonlinear'"):
        off_node.simulate(num_samples=2, damping='velocity')
    with pytest.raises(ValueError, match='equilibrium'):
        off_node.simulate(model='nonlinear', num_samples=2, initial_state='centre')
    assert set(NONLINEAR_TERMS) == {'elements', 'coherent_scattering', 'cavity', 'interactions'}
    # unstable linearisation refuses 'steady'
    with pytest.raises(ValueError, match='unstable'):
        physical(2, 2).simulate(model='nonlinear', num_samples=2)
    assert physical(2, 2, φn_dict={2: 30 * degrees}).simulate(model='nonlinear', num_samples=2, seed=0).records


def test_photon_recoil_diffusion_at_zero_gas_pressure():
    """Photon recoil diffusion remains exact and non-zero when gas.P == 0 (Γ_bath == 0)."""
    mtrap = physical(1, 2, gas_kwargs={'P': 0.0, 'T': 300.0}, photon_recoil=False)
    # past MultiTrap's post-construction guard: only the nonlinear model below reads photon_recoil
    vars(mtrap)['photon_recoil'] = True
    trap = mtrap.traps[0]
    assert trap.Γth == 0.0
    for damping, mult in (('symmetric', 2.0), ('velocity', 4.0)):
        model = NonlinearCavityModel(mtrap, damping=damping)
        assert np.all(np.isfinite(model.diffusion_per_axis))
        assert np.all(model.diffusion_per_axis > 0.0)
        for a, axis in enumerate('xyz'):
            expected = mult * trap.photon_recoil_heating_rates[axis] * trap.Ωj[axis] / model.Ω[0, a]
            assert model.diffusion_per_axis[0, a] == pytest.approx(expected, rel=1e-12)


@pytest.mark.parametrize('backend', ['numpy', 'numba'])
def test_store_state_false_instantaneous_position_matches_store_state_true(off_node, backend):
    """store_state=False with instantaneous Position records matches store_state=True without full state array."""
    if backend == 'numba' and not numba_available():
        pytest.skip('needs numba')
    common = dict(
        model='nonlinear', num_samples=400, chunk_size=128, Δt=0.1 * μs, seed=11,
        num_trajectories=2, backend=backend, detection=[Homodyne(), Position('z1')],
    )
    sim_full = CavitySimulation(off_node, store_state=True, **common)
    sim_slim = CavitySimulation(off_node, store_state=False, **common)
    assert sim_slim.states is None
    assert sim_full.states is not None
    np.testing.assert_array_equal(sim_slim.records['z1'], sim_full.records['z1'])
    np.testing.assert_array_equal(sim_slim.records['homodyne'], sim_full.records['homodyne'])


def test_nonlinear_cavity_respects_tweezer_phase_sign_convention():
    """NonlinearCavityModel applies MultiTrap.tweezer_phase_sign_convention to trap.tweezer.φ."""
    from levisim.core.constants import π
    from levisim.core.units import kHz
    from levisim.physics.tweezer import Tweezer

    mt = MultiTrap(
        num_traps=2,
        beads=[Bead(Φ=π / 4), Bead(Φ=π / 3)],
        tweezers=[Tweezer(φ=0.3, θ=π / 2), Tweezer(φ=-0.7, θ=π / 2)],
        cavity_kwargs={'Δ': -200 * kHz, 'κ': 200 * kHz},
        gas_kwargs={'P': 1e-2 * mbar},
        Cartesian_axes_per_trap=3,
        tweezer_phase_sign_convention=-1,
        ω_range=np.array([100 * kHz]),
    )
    mt_equiv = MultiTrap(
        num_traps=2,
        beads=[Bead(Φ=π / 4), Bead(Φ=π / 3)],
        tweezers=[Tweezer(φ=-0.3, θ=π / 2), Tweezer(φ=0.7, θ=π / 2)],
        cavity_kwargs={'Δ': -200 * kHz, 'κ': 200 * kHz},
        gas_kwargs={'P': 1e-2 * mbar},
        Cartesian_axes_per_trap=3,
        tweezer_phase_sign_convention=+1,
        ω_range=np.array([100 * kHz]),
    )
    nl = NonlinearCavityModel(mt, damping='symmetric')
    nl_equiv = NonlinearCavityModel(mt_equiv, damping='symmetric')
    u_mt = np.zeros(nl.n)
    u_mt[0] = mt.cavity.A0
    u_mt[1] = mt.cavity.P0
    J_nl = nl.L0 + nl.term_jacobian(u_mt, nl.terms, secular=True)
    J_mt = QuadratureSystem.from_multitrap(mt).A
    np.testing.assert_allclose(J_nl, J_mt, rtol=1e-6, atol=1e-6 * np.abs(J_mt).max())
    # sign=-1 with φ=[0.3, -0.7] must be identical to sign=+1 with φ=[-0.3, +0.7]
    np.testing.assert_allclose(nl.u_eq, nl_equiv.u_eq, rtol=1e-12, atol=1e-12)
    np.testing.assert_allclose(nl.jacobian, nl_equiv.jacobian, rtol=1e-12, atol=1e-12)


def test_nonlinear_cavity_inherits_multitrap_interactions():
    """CavitySimulation(model='nonlinear') and NonlinearCavityModel inherit mtrap.interactions by default."""
    from levisim.core.constants import π
    from levisim.core.units import kHz, μm
    from levisim.physics.interactions import Coulomb

    mt = MultiTrap(
        num_traps=2,
        beads=[Bead(Φ=π / 2, charge=20), Bead(Φ=π / 2, charge=-20)],
        trap_positions=[(0, 0, 0), (0, 2 * μm, 0)],
        interactions=[Coulomb()],
        cavity_kwargs={'Δ': -200 * kHz, 'κ': 200 * kHz},
        gas_kwargs={'P': 1e-1 * mbar},
        Cartesian_axes_per_trap=3,
        ω_range=np.array([100 * kHz]),
    )
    sim_default = mt.simulate(model='nonlinear', num_samples=10, Δt=0.1 * μs, seed=1, initial_state='zero')
    sim_explicit = mt.simulate(
        model='nonlinear', interactions=mt.interactions, num_samples=10, Δt=0.1 * μs, seed=1, initial_state='zero',
    )
    assert len(sim_default.nonlinear_model.interactions) == 1
    np.testing.assert_allclose(sim_default.nonlinear_model.r_eq, sim_explicit.nonlinear_model.r_eq, rtol=1e-12, atol=0.0)
    np.testing.assert_allclose(sim_default.nonlinear_model.jacobian, sim_explicit.nonlinear_model.jacobian, rtol=1e-12, atol=0.0)
    assert abs(sim_default.nonlinear_model.r_eq[0, 1]) > 1e-9

    # Explicit interactions=() still disables pair interactions
    nl_off = NonlinearCavityModel(mt, interactions=())
    assert len(nl_off.interactions) == 0
    assert abs(nl_off.r_eq[0, 1]) < 1e-15


@needs_numba
@pytest.mark.parametrize('threading', ['none', 'setups'])
def test_compiled_run_stops_when_two_particles_touch(threading, monkeypatch):
    """
    Trajectory 1 of 3 starts with its opposite charges 0.4 μm apart, and they fall together: the kernel
    raises the error of the NumPy loop, and names a time before which the NumPy run is still going
    """
    import re
    from types import SimpleNamespace

    from levisim.physics.interactions import Coulomb
    from levisim.simulation import cavity
    monkeypatch.setattr(cavity, 'choose_threading', lambda **kwargs: SimpleNamespace(axis=threading))
    distance = 3e-6
    mtrap = MultiTrap(
        num_traps=2, Cartesian_axes_per_trap=3, trap_positions=[(0, 0, 0), (distance, 0, 0)],
        beads=[Bead(r=60 * nm, Φ=np.pi / 2, charge=50), Bead(r=60 * nm, Φ=np.pi / 2, charge=-50)],
        interactions=[Coulomb()], static_cavity_shifts=False,
    )
    model = NonlinearCavityModel(mtrap)
    u0 = np.zeros((3, model.n))
    u0[1, 2 + 6] = (0.4e-6 - distance) / model.zpf[1, 0]
    run = dict(model='nonlinear', num_trajectories=3, initial_state=u0, Δt=0.01 * μs, seed=1)
    with pytest.raises(ValueError, match='Coulomb: the particles overlap') as error:
        mtrap.simulate(num_samples=500, backend='numba', **run)
    samples = float(re.search(r'at t = (\S+) s', str(error.value)).group(1)) / (0.01 * μs)
    assert samples > 10
    mtrap.simulate(num_samples=int(samples + 1e-6), backend='numpy', **run)
    with pytest.raises(ValueError, match='Coulomb: the particles overlap'):
        mtrap.simulate(num_samples=int(samples + 1e-6) + 1, backend='numpy', **run)


@pytest.mark.parametrize('backend', ['numpy', pytest.param('numba', marks=needs_numba)])
@pytest.mark.parametrize('store_state', [False, True])
def test_a_run_that_leaves_the_validity_range_of_casimir_warns(backend, store_state, levisim_warnings):
    """
    Two traps 3 μm apart, 0.39 thermal wavelengths at 300 K, are inside the range of the Casimir-Polder
    energy; the trajectory that starts 100 nm further apart is not
    """
    from levisim.physics.interactions import Casimir
    mtrap = MultiTrap(
        num_traps=2, Cartesian_axes_per_trap=3, trap_positions=[(0, 0, 0), (3e-6, 0, 0)], interactions=[Casimir()],
        beads=[Bead(r=60 * nm, Φ=np.pi / 2), Bead(r=60 * nm, Φ=np.pi / 2)], static_cavity_shifts=False,
    )
    model = NonlinearCavityModel(mtrap)
    u0 = np.zeros((2, model.n))
    run = dict(model='nonlinear', num_trajectories=2, num_samples=5, Δt=0.01 * μs, seed=1, backend=backend,
               store_state=store_state)
    mtrap.simulate(initial_state=u0, **run)
    assert not [message for message in levisim_warnings if 'Casimir' in message]
    u0[1, 2 + 6] = 100 * nm / model.zpf[1, 0]
    mtrap.simulate(initial_state=u0, **run)
    messages = [message for message in levisim_warnings if 'Casimir' in message]
    assert len(messages) == 1 and 'thermal wavelength' in messages[0]


@needs_numba
@pytest.mark.parametrize('store_state', [False, True])
def test_a_run_whose_last_state_is_in_contact_is_returned_by_both_backends(store_state):
    """
    Two 50 nm spheres approach at 10 nm per step and overlap by 2 nm at the end: the last force was
    evaluated half a step before, with 3 nm between them, so neither backend raises
    """
    from levisim.core.constants import ħ
    from levisim.physics.interactions import Casimir
    mtrap = MultiTrap(
        num_traps=2, Cartesian_axes_per_trap=3, trap_positions=[(0, 0, 0), (3e-6, 0, 0)], interactions=[Casimir()],
        beads=[Bead(r=50 * nm, Φ=np.pi / 2), Bead(r=50 * nm, Φ=np.pi / 2)], static_cavity_shifts=False,
    )
    model = NonlinearCavityModel(mtrap)
    x1, x2, p2 = 2, 2 + 6, 2 + 7
    u0 = np.zeros((1, model.n))
    u0[0, x2] = (398 * nm - 3e-6) / model.zpf[1, 0]
    u0[0, p2] = -mtrap.traps[1].bead.m * 10 * 2 * model.zpf[1, 0] / ħ
    run = dict(model='nonlinear', num_trajectories=1, num_samples=30, initial_state=u0, Δt=0.001 * μs, seed=1)
    numpy, numba = (mtrap.simulate(backend=backend, store_state=store_state, **run) for backend in ('numpy', 'numba'))
    np.testing.assert_allclose(numba.u_final, numpy.u_final, rtol=1e-9)
    x = model.positions(model.u_eq + numpy.u_final)[0]
    assert 3e-6 + x[1, 0] - x[0, 0] == pytest.approx(98 * nm, rel=5e-3, abs=0)


# --------------------------------------------------------------------------------------------------
# kicks of the traps
# --------------------------------------------------------------------------------------------------
def kicked(kicks, **kwargs):
    """One particle at a node with the given kicks in its trap, θ = 45° so that x and y couple to the cavity"""
    from levisim.physics.tweezer import Tweezer
    return MultiTrap(num_traps=1, Cartesian_axes_per_trap=3, tweezers=[Tweezer(θ=np.pi / 4)],
                     beads=[Bead(r=60 * nm, Φ=np.pi / 2)], trap_kwargs=[{'kicks': kicks}],
                     cavity_kwargs=shelf.DEFAULT_cavity_kwargs, gas_kwargs=shelf.DEFAULT_gas_kwargs, **kwargs)


@pytest.mark.filterwarnings('ignore:.*the kicks of trap 1')
@pytest.mark.parametrize('options', [
    dict(backend='numpy'), dict(backend='numpy', substeps=3), dict(backend='numpy', integrator='heun', substeps=20),
    pytest.param(dict(backend='numba'), marks=pytest.mark.skipif(not numba_available(), reason='needs numba')),
], ids=str)
def test_kicks_act_on_the_nonlinear_cavity_simulation(options):
    """
    Two overlapping kicks, the first active at t = 0, leave the equilibrium alone and change a run with
    the same noise by the exact response of the linearised system,
    ∫ exp(J·(T - t))·ΔP/duration dt over each pulse, with ΔP = K·pth/(m·Ω·x_zpf)
    """
    from levisim.core.constants import ħ
    from levisim.physics.kick import Kick

    pulses = [dict(start=0.0, duration=2.0 * μs, K=3, θ=0.7), dict(start=1.5 * μs, duration=0.8 * μs, K=-2, θ=2.2)]
    run = dict(model='nonlinear', num_samples=60, Δt=0.1 * μs, seed=3, initial_state='zero', **options)
    still = kicked([]).simulate(**run)
    sim = kicked([Kick(**pulse) for pulse in pulses]).simulate(**run)
    model = sim.nonlinear_model
    assert np.array_equal(model.u_eq, still.nonlinear_model.u_eq) and model.compilable
    trap = sim.mtrap.traps[0]
    expected = np.zeros(model.n)
    T = 60 * 0.1 * μs
    for pulse in pulses:
        ΔP = np.zeros(model.n)
        # p in units of m·Ω·x_zpf = √(ħ·m·Ω/2), in the P quadratures of x and y
        ΔP[[3, 5]] = (pulse['K'] * trap.gas.pth * np.array([np.cos(pulse['θ']), np.sin(pulse['θ'])])
                      / np.sqrt(ħ * trap.bead.m * model.Ω[0, :2] / 2))
        start, end = pulse['start'], pulse['start'] + pulse['duration']
        flows = expm(model.jacobian * (T - start)) - expm(model.jacobian * (T - end))
        expected += np.linalg.solve(model.jacobian, flows @ ΔP) / pulse['duration']
    difference = (sim.u_final - still.u_final)[0]
    # the splitting error is of order (Ωh)²/24 = 4e-4; the kicks move the particle by < 0.1 nm
    np.testing.assert_allclose(difference, expected, rtol=0, atol=2e-3 * np.linalg.norm(expected))


def test_multitrap_and_the_linear_simulation_warn_about_kicks(levisim_warnings):
    """Kicks have no place in the steady state: both say so and name the trap and model='nonlinear'"""
    from levisim.physics.kick import Kick

    mtrap = kicked([Kick()])
    assert [message for message in levisim_warnings if 'kicks of trap 1' in message and "model='nonlinear'" in message]
    with pytest.warns(LevisimWarning, match='leaves out the kicks of trap 1') as caught:
        mtrap.simulate(num_samples=10, Δt=0.1 * μs, seed=1)
    assert [w.filename for w in caught if 'leaves out the kicks' in str(w.message)] == [__file__]
    before = len(levisim_warnings)
    kicked([]).simulate(num_samples=10, Δt=0.1 * μs, seed=1)
    assert not any('kicks' in message for message in levisim_warnings[before:])
