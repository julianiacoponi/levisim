"""
Tests of the stochastic (Langevin) Simulation of a bead in a free-space tweezer

All runs are seeded, so every number checked here is deterministic. The statistical tolerances
are nonetheless set at roughly 3 standard errors of the estimator, so that they would also pass
for (almost) any other seed: e.g. the variance of an Ornstein-Uhlenbeck-like trace of length T
with correlation time 1/Γ has a relative standard error of about √(2/(ΓT)).
"""
import numpy as np
import pytest
from scipy.integrate import trapezoid

from levisim.analysis.spectral_density_estimate import SpectralDensityEstimate
from levisim.core.constants import kB
from levisim.core.units import Hz, degrees, kHz, mbar, megaHz, nm, μs
from levisim.physics.bead import Bead
from levisim.physics.fields.elements import ForceElement
from levisim.physics.gas import Gas
from levisim.physics.particle import body_axis_to_quaternion
from levisim.physics.shapes import Spheroid
from levisim.physics.trap import Trap
from levisim.simulation import FreeSpaceSimulation
from levisim.simulation.backends import numba_available

needs_numba = pytest.mark.skipif(not numba_available(), reason='numba is not installed (or disabled)')

Δt = 1e-7
# large feedback damping => short correlation times => tight statistics from short runs
COLD = dict(Γ_fbx=20*kHz, Γ_fby=20*kHz, Γ_fbz=5*kHz)


@pytest.fixture(scope='module')
def cold_sim():
    """β = 0 (no directed force): pure cold damping, T_eff = T Γth / (Γth + Γfb)"""
    return FreeSpaceSimulation(trap=Trap(β=0.0, **COLD), num_samples=200_000, Δt=Δt, seed=3)


def legacy_vector_4(trap, num_samples, Δt):
    """
    The 'vector_4' loop as written before pre-generating the random numbers: one np.random.normal()
    call per number, the noise matrix rebuilt every stage, three separate tweezer-force calls
    """
    q = [3.99956364361748, 1.64524970733585, 1.59330355118722, 0.26330006501868]
    a21 = 0.66667754298442
    a31, a32 = 0.63493935027993, 0.00342761715422
    a41, a42, a43 = -2.32428921184321, 2.69723745129487, 0.29093673271592
    α1, α2, α3, α4 = 0.25001351164789, 0.67428574806272, -0.00831795169360, 0.08401868181222
    m = trap.bead.m

    def dynamics(t, X):
        x, y, z, px, py, pz = X
        return np.array([
            px / m, py / m, pz / m,
            trap.Ftwx(x, y, z) - trap.Γx*px,
            trap.Ftwy(x, y, z) - trap.Γy*py,
            trap.Ftwz(x, y, z) - trap.Γz*pz,
        ])

    def noises(t, X):
        ψ = trap.ψ
        return np.array([[0, 0, 0, 0], [0, 0, 0, 0], [0, 0, 0, 0],
                         [1, 0, 0, np.cos(ψ)], [0, 1, 0, np.sin(ψ)], [0, 0, 1, 0]])

    Σth = [np.sqrt(qi * trap.Sth / Δt) for qi in q]
    Σdir = [np.sqrt(qi * trap.Sdir / Δt) for qi in q]
    X = np.zeros([num_samples + 1, 6])
    time_array = np.linspace(0, num_samples*Δt, num_samples + 1)
    for n, t in enumerate(time_array[:-1]):
        dW = [np.array([Σth[i]*np.random.normal(), Σth[i]*np.random.normal(),
                        Σth[i]*np.random.normal(), Σdir[i]*np.random.normal()]) for i in range(4)]
        K1 = (dynamics(t, X[n]) + noises(t, X[n]).dot(dW[0]))*Δt
        t2 = t + a21*Δt
        X2 = X[n] + a21*K1
        K2 = (dynamics(t2, X2) + noises(t2, X2).dot(dW[1]))*Δt
        t3 = t + (a31 + a32)*Δt
        X3 = X[n] + a31*K1 + a32*K2
        K3 = (dynamics(t3, X3) + noises(t3, X3).dot(dW[2]))*Δt
        t4 = t + (a41 + a42 + a43)*Δt
        X4 = X[n] + a41*K1 + a42*K2 + a43*K3
        K4 = (dynamics(t4, X4) + noises(t4, X4).dot(dW[3]))*Δt
        X[n + 1] = X[n] + α1*K1 + α2*K2 + α3*K3 + α4*K4
    return X


def test_vector_4_bit_identical_to_legacy_loop():
    """Pre-generating the normals (seed=None => legacy global RandomState) changes no number"""
    trap = Trap()
    np.random.seed(1234)
    X_legacy = legacy_vector_4(trap, 300, Δt)
    np.random.seed(1234)
    sim = FreeSpaceSimulation(trap=trap, num_samples=300, Δt=Δt, zero_mean=False)
    assert np.array_equal(sim.X, X_legacy)


def test_seed_makes_runs_reproducible():
    a = FreeSpaceSimulation(num_samples=2000, Δt=Δt, seed=7)
    b = FreeSpaceSimulation(num_samples=2000, Δt=Δt, seed=7)
    c = FreeSpaceSimulation(num_samples=2000, Δt=Δt, seed=8)
    assert np.array_equal(a.X, b.X)
    assert not np.array_equal(a.X, c.X)


def test_rk_method_validation():
    with pytest.raises(ValueError, match='scalar_2'):
        FreeSpaceSimulation(num_samples=10, Δt=Δt, RK_method='scalar_2')
    with pytest.raises(ValueError, match='Unknown'):
        FreeSpaceSimulation(num_samples=10, Δt=Δt, RK_method='vector_3')


def test_T_eff_formula():
    trap = Trap(β=0.0, **COLD)
    for axis in 'xyz':
        assert trap.T_eff[axis] == pytest.approx(trap.gas.T * trap.Γth / (trap.Γth + getattr(trap, f'Γ_fb{axis}')))
    # with the directed force, x and y get the extra Sdir,j = β² Sth cos²ψ (sin²ψ); z gets nothing
    trap = Trap(β=1.3, ψ=20*degrees, Γ_fbx=2e3, Γ_fby=5e3, Γ_fbz=1e3)
    directed = {'x': 1.3**2 * np.cos(20*degrees)**2, 'y': 1.3**2 * np.sin(20*degrees)**2, 'z': 0}
    for axis in 'xyz':
        assert trap.T_eff[axis] == pytest.approx(trap.gas.T * trap.Γth / trap.Γj[axis] * (1 + directed[axis]), rel=1e-12)


def test_theory_uses_total_damping():
    trap = Trap()
    assert (trap.theory.Γx, trap.theory.Γy, trap.theory.Γz) == (trap.Γx, trap.Γy, trap.Γz)


def test_fit_amplitude_conventions():
    trap = Trap()
    assert trap.A_Hz * Hz**3 == pytest.approx(trap.A)
    assert trap.A_rad == pytest.approx(trap.A / Hz)


def test_equipartition_cold_damping(cold_sim):
    """T via Var(j) reproduces T_eff = T Γth/(Γth + Γfb,j); 2e5 samples, std. error ≈ 3% (x, y), 8% (z)"""
    trap = cold_sim.trap
    for axis, tol in (('x', 0.08), ('y', 0.08), ('z', 0.25)):
        assert cold_sim.temperature_via_variance(axis) == pytest.approx(trap.T_eff[axis], rel=tol)


def test_equipartition_improved_euler():
    trap = Trap(β=0.0, **COLD)
    sim = FreeSpaceSimulation(trap=trap, num_samples=200_000, Δt=Δt, RK_method='vector_2', seed=11)
    for axis in 'xy':
        assert sim.temperature_via_variance(axis) == pytest.approx(trap.T_eff[axis], rel=0.08)


def test_equipartition_with_directed_force():
    trap = Trap(β=np.sqrt(2), ψ=np.pi/4, **COLD)
    sim = FreeSpaceSimulation(trap=trap, num_samples=200_000, Δt=Δt, seed=4)
    for axis in 'xy':
        assert sim.temperature_via_variance(axis) == pytest.approx(trap.T_eff[axis], rel=0.08)
    # the shared directed force correlates x and y: theory gives Cov(x, y) = ∫ Cxy df > 0 for ψ = 45°
    theory = trap.theory
    f = np.linspace(1, 2*megaHz, 400_001)
    cov_theory = trapezoid(theory.Cxy(2*np.pi*f), f)
    cov_sim = np.cov(sim.x.values, sim.y.values)[0, 1]
    assert cov_sim == pytest.approx(cov_theory, rel=0.25, abs=0)


def test_psd_fit_and_area_temperatures(cold_sim):
    trap = cold_sim.trap
    for axis in 'xy':
        est = SpectralDensityEstimate(cold_sim, axis*2, num_segments=20)
        assert est.Ωfit == pytest.approx(trap.Ωj[axis], rel=0.01)
        assert est.Γfit == pytest.approx(trap.Γj[axis], rel=0.15)
        assert est.temperature_via_fit == pytest.approx(trap.T_eff[axis], rel=0.1)
        assert est.temperature_via_area == pytest.approx(trap.T_eff[axis], rel=0.1)


def test_psd_matches_theory(cold_sim):
    """Band-averaged one-sided Sxx estimate / SpectralDensityTheory.Sxx within 10% around resonance"""
    trap = cold_sim.trap
    est = SpectralDensityEstimate(cold_sim, 'xx', num_segments=20)
    f0 = trap.Ωx / Hz
    band = (est.freq_range > f0 - 2*trap.Γx/Hz) & (est.freq_range < f0 + 2*trap.Γx/Hz)
    ratio = np.real(est.values[band]) / trap.theory.Sxx(2*np.pi*est.freq_range[band])
    assert np.mean(ratio) == pytest.approx(1, rel=0.1)


def test_detection_floor_is_measurement_noise_only():
    """The floor is added to the recorded traces, not the state, and adds to the spectrum of the motion"""
    G_floor = 1e-26  # one-sided [m²/Hz], ~3 orders above the motional PSD at > 1 MHz
    clean = FreeSpaceSimulation(num_samples=200_000, Δt=Δt, seed=21)
    noisy = FreeSpaceSimulation(num_samples=200_000, Δt=Δt, seed=21, detection_floor=G_floor)
    # same seed => identical dynamics: the floor did not feed back into X
    assert np.array_equal(clean.X, noisy.X)
    # through a rectangular window the leakage of the resonance adds 3 % to this floor
    est = SpectralDensityEstimate(noisy, 'xx', num_segments=20, window='blackmanharris')
    band = (est.freq_range > 1*megaHz) & (est.freq_range < 4.5*megaHz)
    expected = G_floor + np.mean(noisy.trap.theory.Sxx(2*np.pi*est.freq_range[band]))
    σ = np.sqrt(2.0 / (20 * band.sum()))        # 0.5 %; the noise bandwidth of this window is 2.0 bins
    assert np.mean(np.real(est.values[band])) == pytest.approx(expected, rel=5*σ, abs=0)
    # per-axis dict: only y gets a floor
    per_axis = FreeSpaceSimulation(num_samples=1000, Δt=Δt, seed=21, detection_floor={'y': G_floor})
    assert np.array_equal(per_axis.position_values['x'], per_axis.X[:, 0])
    assert not np.array_equal(per_axis.position_values['y'], per_axis.X[:, 1])


def test_off_resonance_tail_matches_theory_with_window():
    """
    Far above resonance the RK4 PSD follows |χ|²S_FF to a few %, once a Blackman-Harris window
    removes the rectangular window's leakage from the resonance (which inflates the 0.8-1.2 MHz
    band by ~60% for these settings)
    """
    trap = Trap()
    sim = FreeSpaceSimulation(trap=trap, num_samples=200_000, Δt=Δt, seed=1)
    est = SpectralDensityEstimate(sim, 'xx', num_segments=20, window='blackmanharris')
    band = (est.freq_range > 0.8*megaHz) & (est.freq_range < 1.2*megaHz)
    ratio = np.mean(np.real(est.values[band])) / np.mean(trap.theory.Sxx(2*np.pi*est.freq_range[band]))
    assert ratio == pytest.approx(1, rel=0.08)      # 5 standard errors


def test_records_are_the_columns_of_the_state():
    X0 = np.array([3e-8, -2e-8, 5e-8, 1e-20, -3e-20, 2e-20])
    sim = FreeSpaceSimulation(num_samples=400, seed=2, store_momenta=True, store_radial=True, zero_mean=False, X0=X0)
    for column, label in enumerate(('x', 'y', 'z', 'px', 'py', 'pz')):
        np.testing.assert_array_equal(sim.traces[label].values, sim.X[:, column])
    np.testing.assert_array_equal(sim.traces['r'].values, np.hypot(sim.X[:, 0], sim.X[:, 1]))
    # the temperature for a given frequency is mΩ²·Var(y)/kB of the same record
    Ω = 1.1 * sim.trap.Ωy
    expected = sim.trap.bead.m * Ω**2 * np.var(sim.X[:, 1]) / kB
    assert sim.temperature_via_variance('y', Ω) == pytest.approx(expected, rel=1e-12)


def test_force_noise_of_a_rod_with_a_directed_force():
    """S = 2·kB·T·m·Γ + Sdir·n·nᵀ, with a friction tensor that differs between x and y and a direction n away from 45°"""
    ψ = 0.4
    rod = Spheroid(a=150*nm, b=30*nm, orientation=body_axis_to_quaternion((0, 1, 0)))
    trap = Trap(particle=rod, gas=Gas(P=5*mbar, T=250.0), β=0.8, ψ=ψ)
    sim = FreeSpaceSimulation(trap=trap, num_samples=5, seed=1)
    G, S = sim.noise_matrix(), sim.noise_spectral_densities()
    Γ, n = np.asarray(trap.Γth_tensor), np.array([np.cos(ψ), np.sin(ψ), 0.0])
    assert Γ[0, 0] > 1.2 * Γ[1, 1]
    expected = 2 * kB * 250.0 * rod.m * Γ + trap.Sdir * np.outer(n, n)
    np.testing.assert_allclose(((G * S) @ G.T)[3:, 3:], expected, rtol=1e-10, atol=1e-10 * expected.max())


# --------------------------------------------------------------------------------------------------
# BAOAB symplectic Langevin integrator, Kasdin/Heun edge cases, empty-field Numba parity
# --------------------------------------------------------------------------------------------------
class RotatingForce(ForceElement):
    """A uniform force of the size F0 that turns in the xy plane at the angular frequency ω"""

    def __init__(self, F0, ω):
        self.F0, self.ω = F0, ω

    def force(self, r, t, particle):
        return self.F0 * np.array([np.cos(self.ω * t), np.sin(self.ω * t), 0.0])


@pytest.mark.parametrize('RK_method, limit_p, limit_x', [('vector_4', 2e-6, 3e-5), ('vector_2', 5e-4, 1e-3), ('baoab', 5e-4, 1e-3)])
def test_a_time_dependent_force_is_taken_at_the_times_of_the_stages(RK_method, limit_p, limit_x):
    """
    A free particle in F0·(cos ωt, sin ωt) has p = (F0/ω)(sin ωt, 1 - cos ωt) and x = F0/(mω²)·(1 - cos ωt). A stage that
    takes the force of another time, e.g. of the start of the step, is wrong by up to ωΔt = 5 %
    """
    F0, ω = 1e-15, 2*np.pi*1e5
    trap = Trap(fields=[RotatingForce(F0, ω)], particle=Bead(), gas=Gas(P=0.0), β=0.0)
    sim = FreeSpaceSimulation(trap=trap, num_samples=400, Δt=0.05/ω, RK_method=RK_method, backend='numpy')
    ωt = 0.05 * np.arange(401)
    np.testing.assert_allclose(sim.X[:, 3] * ω / F0, np.sin(ωt), rtol=0, atol=limit_p)
    np.testing.assert_allclose(sim.X[:, 4] * ω / F0, 1 - np.cos(ωt), rtol=0, atol=limit_p)
    np.testing.assert_allclose(sim.X[:, 0] * trap.bead.m * ω**2 / F0, 1 - np.cos(ωt), rtol=0, atol=limit_x)


@pytest.mark.parametrize('backend', ['numpy', pytest.param('numba', marks=needs_numba)])
def test_baoab_heats_a_particle_from_rest_at_the_rate_of_the_gas(backend, given_normals):
    """
    ⟨E⟩ = kB·T·Γt for a particle at rest in ultra-high vacuum, Γt << 1. The covariance of a linear scheme is the sum of its
    squared responses to one unit normal, so there is no statistical error. (The numerical damping of 'vector_4', 526 /s
    here, would take away more than half of this energy within these 4 ms.)
    """
    N, Δt, T, Ω = 20_000, 0.2*μs, 300.0, 150*kHz
    trap = Trap(gas=Gas(P=1e-8*mbar, T=T), β=0.0, Γ_fbx=0.0, Γ_fby=0.0, Γ_fbz=0.0, override_Ω_dict=dict.fromkeys('xyz', Ω))
    normals = np.zeros((N, 1, 3))
    normals[0] = 1
    given_normals(normals)
    sim = FreeSpaceSimulation(trap=trap, num_samples=N, Δt=Δt, RK_method='baoab', backend=backend)
    assert sim.backend_used == backend
    x, p = sim.X[1:, :3], sim.X[1:, 3:]
    E = np.sum(p**2 / (2 * trap.bead.m) + trap.bead.m * Ω**2 * x**2 / 2, axis=0)
    np.testing.assert_allclose(E / (kB * T), trap.Γx * N * Δt, rtol=0.01)


def test_baoab_deterministic_energy_conservation_and_numba_parity():
    """BAOAB reduces to symplectic Velocity-Verlet at Γ=0, preserving energy without secular drift."""
    from levisim.core.units import μs
    from levisim.physics import Gas
    from levisim.simulation import FreeSpaceSimulation
    from levisim.simulation.backends import numba_available

    trap = Trap(gas=Gas(P=0.0), β=0.0, Γ_fbx=0.0, Γ_fby=0.0, Γ_fbz=0.0)
    assert trap.Γx == 0.0 and trap.Γy == 0.0 and trap.Γz == 0.0
    X0 = np.array([120e-9, 80e-9, 150e-9, 0.0, 0.0, 0.0])
    sim_np = FreeSpaceSimulation(
        trap=trap, num_samples=10_000, Δt=0.1 * μs, X0=X0,
        RK_method='baoab', seed=1, zero_mean=False, store_momenta=True, backend='numpy',
    )
    r = sim_np.X[:, :3]
    p = sim_np.X[:, 3:]
    K = 0.5 * np.sum(p**2, axis=1) / trap.bead.m
    U = np.array([trap.Utw(x, y, z) for x, y, z in r])
    E = K + U
    # Bounded symplectic oscillation (~(1/4)(Ω Δt)^2 ≈ 2.4e-3) with zero secular drift
    E_osc = E[0] - trap.Utw(0.0, 0.0, 0.0)
    assert np.mean(E[-2000:]) == pytest.approx(np.mean(E[:2000]), rel=1e-5, abs=0)
    assert np.ptp(E) / E_osc < 5e-3

    if numba_available():
        sim_nb = FreeSpaceSimulation(
            trap=trap, num_samples=10_000, Δt=0.1 * μs, X0=X0,
            RK_method='baoab', seed=1, zero_mean=False, store_momenta=True, backend='numba',
        )
        assert sim_nb.backend_used == 'numba'
        assert np.allclose(sim_nb.X, sim_np.X, rtol=1e-10, atol=1e-12 * np.abs(sim_np.X).max(axis=0))


def test_empty_fields_and_gravity_only_numpy_numba_parity():
    """Trap(fields=[]) and Trap(fields=[Gravity()]) produce finite, NumPy/Numba-identical trajectories."""
    from levisim.core.units import mbar, μs
    from levisim.physics import Gas, Gravity
    from levisim.simulation import FreeSpaceSimulation
    from levisim.simulation.backends import numba_available

    if not numba_available():
        pytest.skip('needs numba')

    for fields in ([], [Gravity()]):
        trap = Trap(fields=fields, gas=Gas(P=1e-3 * mbar), β=0.0)
        for method in ('vector_4', 'vector_2', 'baoab'):
            sim_np = FreeSpaceSimulation(
                trap=trap, num_samples=500, Δt=0.1 * μs, RK_method=method,
                seed=7, zero_mean=False, backend='numpy',
            )
            sim_nb = FreeSpaceSimulation(
                trap=trap, num_samples=500, Δt=0.1 * μs, RK_method=method,
                seed=7, zero_mean=False, backend='numba',
            )
            assert sim_nb.backend_used == 'numba'
            assert np.all(np.isfinite(sim_nb.X))
            np.testing.assert_allclose(sim_nb.X, sim_np.X, rtol=1e-11, atol=1e-25)


def test_kasdin_debug_empty_noise():
    """KasdinRK4(debug=True) handles len(S)==0 without IndexError"""
    from levisim.simulation.integrators import KasdinRK4

    def drift(t, X):
        return np.array([X[1], -X[0]])

    def chunks(num_steps, num_stages, num_noises):
        yield 0, np.zeros((num_steps, num_stages, num_noises))

    X = KasdinRK4().integrate(
        drift, np.zeros((2, 0)), np.zeros(0), np.array([1.0, 0.0]),
        np.arange(10) * 0.01, 0.01, chunks, debug=True,
    )
    assert X.shape == (11, 2) and np.all(np.isfinite(X))


# ------------------------------------------------------------------------------------------
# correlated noise in BAOAB's exact Ornstein-Uhlenbeck step, and exact stationary covariances
# ------------------------------------------------------------------------------------------
def test_ou_coefficients_keep_si_sized_correlated_noise():
    """L_OU reproduces the off-diagonal of Σ_OU for SI-sized (~1e-45) correlated momentum noise"""
    from levisim.simulation.integrators import _ou_coefficients

    trap = Trap(β=np.sqrt(2), ψ=np.pi/4)
    ψ = trap.ψ
    γ = np.array([trap.Γx, trap.Γy, trap.Γz])
    G_p = np.array([[1.0, 0, 0, np.cos(ψ)], [0, 1.0, 0, np.sin(ψ)], [0, 0, 1.0, 0]])
    S = np.array([trap.Sth, trap.Sth, trap.Sth, trap.Sdir])
    c_ou, L_ou = _ou_coefficients(γ, G_p, S, Δt)
    φ = -np.expm1(-(γ[:, None] + γ[None, :]) * Δt) / (γ[:, None] + γ[None, :])
    Σ_OU = (G_p * S) @ G_p.T * φ
    assert Σ_OU[0, 0] < 1e-40  # SI-sized: an absolute tolerance would see it as zero
    np.testing.assert_allclose(c_ou, np.exp(-γ * Δt), rtol=1e-15)
    np.testing.assert_allclose(L_ou @ L_ou.T, Σ_OU, rtol=0, atol=1e-12 * Σ_OU.max())
    assert (L_ou @ L_ou.T)[0, 1] == pytest.approx(trap.Sdir * np.cos(ψ) * np.sin(ψ) * φ[0, 1], rel=1e-10, abs=0)


def test_baoab_reproduces_directional_noise_correlation():
    """
    With Ωx = Ωy and Γx = Γy, x and y filter their forces identically, so corr(x, y) is the force
    correlation β² cosψ sinψ / √((1 + β² cos²ψ)(1 + β² sin²ψ)) = 1/2 for β = √2, ψ = 45°
    """
    Ω = 150*kHz
    trap = Trap(β=np.sqrt(2), ψ=np.pi/4, override_Ω_dict={'x': Ω, 'y': Ω, 'z': 40*kHz}, **COLD)
    sim = FreeSpaceSimulation(trap=trap, num_samples=100_000, Δt=Δt, RK_method='baoab', seed=1)
    β2, c, s = trap.β**2, np.cos(trap.ψ), np.sin(trap.ψ)
    expected = β2 * c * s / np.sqrt((1 + β2 * c**2) * (1 + β2 * s**2))
    # σ ≈ 0.026 from 20 seeds of this run (the mean over 5 runs of 2e6 steps is 0.5007 ± 0.0014)
    assert np.corrcoef(sim.x.values, sim.y.values)[0, 1] == pytest.approx(expected, abs=3 * 0.026)


def _stationary_covariance(integrator, Γ, Δt, Ω=2*np.pi, m=1.0, kT=1.0):
    """
    Exact stationary covariance of (x, p) for an integrator on a damped harmonic oscillator: the
    one-step map is X → M X + B ξ (M from zero-noise steps of the basis states, B from steps of
    the zero state with unit stage normals), so V solves the discrete Lyapunov equation
    V = M V Mᵀ + B Bᵀ. Returns (V, spectral radius of M).
    """
    from scipy.linalg import solve_discrete_lyapunov

    def drift(t, X):
        return np.array([X[1] / m, -m * Ω**2 * X[0] - Γ * X[1]])

    G, S = np.array([[0.0], [1.0]]), np.array([2 * m * Γ * kT])

    def step(X0, normals):
        def chunks(num_steps, num_stages, num_noises):
            yield 0, normals.reshape(1, num_stages, num_noises)
        return integrator.integrate(drift, G, S, X0, np.array([0.0]), Δt, chunks)[1]

    n = integrator.num_stages
    M = np.column_stack([step(e, np.zeros(n)) for e in np.eye(2)])
    B = np.column_stack([step(np.zeros(2), e) for e in np.eye(n)])
    return solve_discrete_lyapunov(M, B @ B.T), np.abs(np.linalg.eigvals(M)).max()


@pytest.mark.parametrize('ΩΔt', [0.01, 0.05, 0.1, 0.3])
@pytest.mark.parametrize('Γ_over_Ω', [0.08, 1.6e-4])
def test_exact_stationary_variances_of_the_integrators(ΩΔt, Γ_over_Ω):
    """
    BAOAB: ⟨x²⟩ = kT/(mΩ²) exactly and ⟨p²⟩ = m kT [1 - (ΩΔt)²/4]; Kasdin: energy
    ≈ kT Γ/(Γ + Γ_num), Γ_num = Ω⁴Δt³/12; Heun: unstable exactly when Γ < Ω⁴Δt³/4
    """
    from levisim.simulation.integrators import BAOAB, Heun, KasdinRK4

    Ω = 2 * np.pi
    Γ, Δt_ = Γ_over_Ω * Ω, ΩΔt / Ω

    V, _ = _stationary_covariance(BAOAB(), Γ, Δt_)
    assert V[0, 0] * Ω**2 == pytest.approx(1.0, rel=1e-9)
    assert V[1, 1] == pytest.approx(1 - ΩΔt**2 / 4, rel=1e-9)

    V, _ = _stationary_covariance(KasdinRK4(), Γ, Δt_)
    Γ_num = Ω**4 * Δt_**3 / 12
    assert V[0, 0] * Ω**2 == pytest.approx(Γ / (Γ + Γ_num), rel=0.05)

    _, ρ = _stationary_covariance(Heun(), Γ, Δt_)
    assert (ρ > 1) == (Γ < Ω**4 * Δt_**3 / 4)


def test_ou_coefficients_and_baoab_under_antidamping():
    """_ou_coefficients and BAOAB preserve exact positive OU noise covariance when γ_a + γ_b < 0."""
    from levisim.core.units import Hz, mbar, μs
    from levisim.physics import Gas
    from levisim.simulation.integrators import _ou_coefficients

    gamma = np.array([-200.0, 50.0, 100.0])
    G_p = np.array([[1.0, 0.0, 0.0, 0.7], [0.0, 1.0, 0.0, 0.7], [0.0, 0.0, 1.0, 0.0]])
    S = np.array([1e-40, 1e-40, 1e-40, 2e-40])
    dt = 1e-3
    c_ou, L_ou = _ou_coefficients(gamma, G_p, S, dt)
    Sig_actual = L_ou @ L_ou.T
    gsum = gamma[:, None] + gamma[None, :]
    Sig_exact = ((G_p * S) @ G_p.T) * (-np.expm1(-gsum * dt) / gsum)
    np.testing.assert_allclose(c_ou, np.exp(-gamma * dt), rtol=1e-15)
    np.testing.assert_allclose(Sig_actual, Sig_exact, rtol=1e-12, atol=0.0)
    assert Sig_actual[0, 1] > 0.0

    trap_neg = Trap(gas=Gas(P=1e-2 * mbar), Γ_fbx=-500 * Hz, Γ_fby=0, Γ_fbz=0, β=0)
    sim_b = FreeSpaceSimulation(
        trap=trap_neg, num_samples=2000, Δt=1 * μs, RK_method='baoab', backend='numpy', seed=42, zero_mean=False,
    )
    # Antidamping amplifies thermal fluctuations (before the fix, Σ_OU was clipped to 0 and x stayed identically 0)
    assert np.std(sim_b.x.values) > 1e-10
    assert np.std(sim_b.x.values[1000:]) > np.std(sim_b.x.values[:1000])
