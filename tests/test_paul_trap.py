"""
The quadrupole Paul trap element (levisim.physics.fields.electric)

- Mathieu parameters of the presets, the first stability region (characteristic values against the
  Floquet monodromy), the small-q limit of the secular frequency and the next-order correction
- the secular (pseudopotential) stiffness in Trap and MultiTrap, hybrid Paul-optical traps
- time domain: simulated secular frequency against the Floquet value, micromotion sidebands at
  Ω_rf ± Ω_sec, exponential growth beyond the stability boundary, gravitational sag and its excess
  micromotion, a stray field, electrode noise
- static balance and micromotion of a hybrid trap whose rf null is off the optical focus
- clear errors: neutral particle, non-Laplacian geometry, unresolved rf
- warnings: a trap whose rf field drives the particle out, a permanent dipole moment that is left out
"""

import re
import warnings

import numpy as np
import pytest
from scipy.integrate import solve_ivp
from scipy.optimize import brentq
from scipy.special import mathieu_a, mathieu_b

from levisim.analysis import SpectralDensityEstimate
from levisim.core.constants import g, kB, ħ
from levisim.core.units import Hz, kHz, mbar, mm, nm
from levisim.core.warnings import LevisimWarning
from levisim.physics.bead import Bead
from levisim.physics.fields import (
    Gravity,
    HarmonicPotential,
    PaulTrap,
    UniformElectricField,
    mathieu_characteristic_exponent,
    mathieu_first_region_stable,
    mathieu_floquet_multiplier,
    mathieu_secular_beta,
    mathieu_stability_band,
    mathieu_stable,
)
from levisim.physics.fields.electric import _monodromy_trace
from levisim.physics.gas import Gas
from levisim.physics.particle import Sphere, axis_angle_quaternion
from levisim.physics.rotation import quaternion_multiply
from levisim.physics.shapes import Spheroid
from levisim.physics.trap import Trap
from levisim.physics.tweezer import Tweezer
from levisim.simulation import FreeSpaceSimulation

PARTICLE = Sphere(r=100*nm, charge=500)
F_RF = 10e3                      # Hz
Ω_RF = F_RF * Hz
UHV = Gas(P=1e-9*mbar)          # thermal force noise negligible over these runs


def voltage_for_q(q, particle=PARTICLE, Ω_rf=Ω_RF, r0=1*mm):
    """rf amplitude giving Mathieu q on an axis with curvature 1"""
    return q * particle.m * r0**2 * Ω_rf**2 / (2 * particle.q)


def ring(q=0.3, **kwargs):
    return PaulTrap.ring(voltage_for_q(q), Ω_RF, r0=1*mm, **kwargs)


def peak_frequency(values, Δt, f_min, f_max):
    """Frequency of the largest periodogram peak in (f_min, f_max), parabolic interpolation in log [Hz]"""
    window = np.hanning(len(values))
    spectrum = np.abs(np.fft.rfft((values - values.mean()) * window))**2
    f = np.fft.rfftfreq(len(values), Δt)
    band = np.flatnonzero((f > f_min) & (f < f_max))
    i = band[np.argmax(spectrum[band])]
    lo, mid, hi = np.log(spectrum[i - 1:i + 2])
    return f[i] + 0.5 * (lo - hi) / (lo - 2*mid + hi) * (f[1] - f[0])


def periodic_response(a, q, Ω, acceleration, N=30):
    """
    Exact periodic (micromotion) solution of x'' + (Ω²/4)(a + 2q cos Ωt) x = acceleration, by
    harmonic balance: (mean, amplitude of the Ω component, x(0), dx/dt(0))
    """
    n = np.arange(-N, N + 1)
    M = np.diag(-(n*Ω)**2 + Ω**2/4*a) + np.diag(np.full(2*N, Ω**2/4*q), 1) + np.diag(np.full(2*N, Ω**2/4*q), -1)
    b = np.zeros(2*N + 1)
    b[N] = acceleration
    c = np.linalg.solve(M.astype(complex), b.astype(complex))
    return c[N].real, 2*abs(c[N + 1]), np.sum(c).real, np.sum(1j*n*Ω*c).real


def characteristic_value(β, q, a):
    """
    The a at which Mathieu's equation y'' + (a + 2q cos 2τ) y = 0 has a solution e^(iβτ) Σ c_n e^(2inτ): the eigenvalue
    closest to a of (a - (β + 2n)²) c_n = q (c_(n-1) + c_(n+1))
    """
    n = np.arange(-20, 21)
    hill = np.diag((β + 2*n)**2) + q * (np.eye(len(n), k=1) + np.eye(len(n), k=-1))
    values = np.linalg.eigvalsh(hill)
    return values[np.argmin(np.abs(values - a))]


# --------------------------------------------------------------------------------------------------
# Mathieu's equation
# --------------------------------------------------------------------------------------------------
def test_first_stability_region_at_a_zero_ends_at_q_0_908():
    q_max = brentq(lambda q: mathieu_b(1, q), 0.5, 1.0)
    assert q_max == pytest.approx(0.908046, abs=1e-6)
    assert mathieu_first_region_stable(0.0, q_max - 1e-4)
    assert not mathieu_first_region_stable(0.0, q_max + 1e-4)


@pytest.mark.parametrize('q', [0.1, 0.3, 0.6, 0.85, 1.5])
def test_characteristic_values_bound_the_floquet_stable_region(q):
    a0, b1 = mathieu_a(0, q), mathieu_b(1, q)
    # just inside: β → 0 at the lower edge and → 1 at the upper edge, |Floquet multiplier| = 1
    assert mathieu_characteristic_exponent(a0 + 1e-6, q) < 0.01
    assert mathieu_characteristic_exponent(b1 - 1e-6, q) > 0.99
    assert mathieu_floquet_multiplier(0.5*(a0 + b1), q) == 1.0
    # just outside, on both edges, the motion grows
    assert mathieu_floquet_multiplier(a0 - 1e-3, q) > 1.0
    assert mathieu_floquet_multiplier(b1 + 1e-3, q) > 1.0
    assert np.isnan(mathieu_characteristic_exponent(b1 + 1e-3, q))


@pytest.mark.parametrize('q', [0.1, 0.5, -0.7, 1.5])
def test_stability_and_beta_in_every_region_against_the_characteristic_values(q):
    """#168: (a, q) in a_n(q) < a < b_(n+1)(q) is stable with n < β < n + 1, and unstable in the gaps"""
    for n in range(5):
        lo, hi = mathieu_a(n, abs(q)), mathieu_b(n + 1, abs(q))
        for a in (lo + 0.02*(hi - lo), 0.5*(lo + hi), hi - 0.02*(hi - lo)):
            assert mathieu_stable(a, q) and mathieu_stability_band(a, q) == n
            β = mathieu_characteristic_exponent(a, q)
            assert n < β < n + 1
            assert characteristic_value(β, q, a) == pytest.approx(a, abs=1e-10)
        gap = 0.5*(mathieu_b(n + 1, abs(q)) + mathieu_a(n + 1, abs(q)))
        if mathieu_a(n + 1, abs(q)) - mathieu_b(n + 1, abs(q)) > 1e-4:
            assert not mathieu_stable(gap, q) and mathieu_stability_band(gap, q) is None
            assert np.isnan(mathieu_characteristic_exponent(gap, q)) and mathieu_floquet_multiplier(gap, q) > 1
    assert mathieu_first_region_stable(0.5*(mathieu_a(1, abs(q)) + mathieu_b(2, abs(q))), q) is False


def test_quick_stability_check_agrees_with_the_monodromy_matrix():
    # at the edges of the instability tongues a ≈ n²
    rng = np.random.default_rng(7)
    q = rng.uniform(-1, 1, 60)
    a = rng.integers(0, 6, 60)**2 + rng.uniform(-1.2, 1.2, 60) * np.abs(q)
    stable = [mathieu_stable(a_j, q_j) for a_j, q_j in zip(a, q)]
    assert stable == [abs(_monodromy_trace(a_j, q_j)) <= 2 for a_j, q_j in zip(a, q)]
    assert 10 < sum(stable) < 50


@pytest.mark.parametrize('a, q, n, β_expected, tolerance', [
    (2.016, 0.3, 1, 1.404221337, 1e-9),      # the hybrid-trap fixture's x axis (issue #168)
    (6.25, 0.1, 2, 2.499809409, 1e-9),       # β² ≈ a + q²/((β+2)² - a) + q²/((β-2)² - a), Leibfried Eq. (11)
    (2.5e5, 0.1, 499, 500.0, 1e-5),          # deep in a hybrid trap: a_499 < a < b_500 ≈ 500² + 2e-8
])
def test_beta_unfolds_into_higher_regions_from_the_floquet_trace(a, q, n, β_expected, tolerance):
    """#168: β = n + arccos(Δ/2)/π (n even) or n + 1 - arccos(Δ/2)/π (n odd), even deep in a hybrid trap"""
    assert mathieu_stable(a, q) and mathieu_floquet_multiplier(a, q) == 1.0
    assert mathieu_stability_band(a, q) == n
    β = mathieu_characteristic_exponent(a, q)
    assert n <= β <= n + 1
    assert β == pytest.approx(β_expected, abs=tolerance)
    assert characteristic_value(β_expected, q, a) == pytest.approx(a, abs=2 * β * tolerance)
    assert mathieu_secular_beta(a, q, 'exact') == β


@pytest.mark.parametrize('a', [-0.01, 0.0, 0.01])
def test_small_q_limit_and_next_order(a):
    for q in (0.02, 0.05, 0.1, 0.2, 0.4):
        if a + q**2/2 <= 0:
            continue                                 # unconfined (a < a_0(q))
        exact = mathieu_secular_beta(a, q, 'exact')
        lowest = mathieu_secular_beta(a, q, 'lowest')
        nxt = mathieu_secular_beta(a, q, 'next')
        # lowest order: β² = a + q²/2, relative error O(q²) (0.8% at q = 0.2 for a = 0)
        assert abs(lowest - exact) / exact < 0.25 * q**2 + 1e-6
        # the next order is better by at least an order of magnitude here
        assert abs(nxt - exact) <= 0.1 * abs(lowest - exact) + 1e-9
    # Leibfried et al. 2003 Eq. (15) in the limit
    assert mathieu_secular_beta(0.0, 0.01, 'exact') == pytest.approx(0.01/np.sqrt(2), rel=3e-5)


def test_secular_beta_rejects_unknown_order():
    with pytest.raises(ValueError, match='order'):
        mathieu_secular_beta(0, 0.1, 'third')


# --------------------------------------------------------------------------------------------------
# the element: presets, parameters, errors
# --------------------------------------------------------------------------------------------------
def test_ring_preset_parameters():
    trap = ring(0.3, U_dc=0.2)
    a, q = trap.mathieu_parameters(PARTICLE)
    assert q == pytest.approx([0.3, 0.3, -0.6])
    m, Q = PARTICLE.m, PARTICLE.q
    a_x = 4 * Q * 0.2 / (m * (1*mm)**2 * Ω_RF**2)
    assert a == pytest.approx([a_x, a_x, -2*a_x])
    # the symmetry axis can be any lab axis
    _, q_y = PaulTrap.ring(voltage_for_q(0.3), Ω_RF, r0=1*mm, axis='y').mathieu_parameters(PARTICLE)
    assert q_y == pytest.approx([0.3, -0.6, 0.3])
    assert PaulTrap.endcap(1.0, Ω_RF).geometry.tolist() == PaulTrap.ring(1.0, Ω_RF).geometry.tolist()


def test_linear_preset_parameters_and_axial_frequency():
    z0, U = 2*mm, 3.0
    trap = PaulTrap.linear(voltage_for_q(0.2), Ω_RF, r0=1*mm, U_endcap=U, z0=z0, κ_endcap=0.5)
    a, q = trap.mathieu_parameters(PARTICLE)
    m, Q = PARTICLE.m, PARTICLE.q
    assert q == pytest.approx([0.2, -0.2, 0.0])
    a_z = 4 * Q * 0.5 * U / (m * z0**2 * Ω_RF**2)
    assert a == pytest.approx([-a_z/2, -a_z/2, a_z])
    Ω = trap.secular_frequencies(PARTICLE, 'exact')
    # the axis without rf is a dc harmonic oscillator: exact = lowest = √(Qκ U/(m z0²))
    assert Ω[2] == pytest.approx(np.sqrt(Q * 0.5 * U / (m * z0**2)), rel=1e-8)
    assert trap.electrode_distances == pytest.approx([1*mm, 1*mm, z0])
    assert trap.is_stable(PARTICLE)
    # a dc defocusing beyond the rf focusing makes the radial axes unstable
    strong = PaulTrap.linear(voltage_for_q(0.05), Ω_RF, r0=1*mm, U_endcap=100*U, z0=z0)
    assert strong.stable_axes(PARTICLE) == (False, False, True)


def test_errors():
    with pytest.raises(ValueError, match='Laplace'):
        PaulTrap(100, Ω_RF, geometry=(1, 1, 1))
    neutral = Sphere(r=100*nm)
    trap = ring()
    for call in (lambda: trap.force((0, 0, 0), 0.0, neutral),
                 lambda: trap.stiffness(None, neutral),
                 lambda: trap.mathieu_parameters(neutral),
                 lambda: Trap(fields=[trap], particle=neutral),
                 lambda: UniformElectricField((1, 0, 0)).force((0, 0, 0), 0.0, neutral)):
        with pytest.raises(ValueError, match='charge = 0'):
            call()
    with pytest.raises(ValueError, match='particle'):
        trap.stiffness()
    with pytest.raises(ValueError, match='noise_distances'):
        PaulTrap(100, Ω_RF, voltage_noise_psd=1e-15)


def test_force_and_secular_stiffness():
    trap = ring(0.3, U_dc=0.1, centre=(10*nm, 0, -5*nm))
    m, Q = PARTICLE.m, PARTICLE.q
    r = np.array([110*nm, -40*nm, 25*nm])
    d = r - trap.centre
    # full force at t = 0 and its average over an rf period (the dc part)
    F0 = trap.force(r, 0.0, PARTICLE)
    assert F0 == pytest.approx(-Q * (trap.dc_curvatures() + trap.rf_curvatures()) * d, rel=1e-12, abs=0)
    ts = np.arange(64) / 64 * 2*np.pi / Ω_RF
    F_mean = np.mean([trap.force(r, t, PARTICLE) for t in ts], axis=0)
    assert F_mean == pytest.approx(-Q * trap.dc_curvatures() * d, rel=1e-10, abs=1e-30)
    # pseudopotential stiffness: Q c_dc + Q²c_rf²/(2mΩ²) = mΩ²(a + q²/2)/4 = m Ω_lowest²
    a, q = trap.mathieu_parameters(PARTICLE)
    K = np.diag(trap.stiffness(None, PARTICLE))
    assert K == pytest.approx(m * Ω_RF**2 * (a + q**2/2) / 4, rel=1e-12, abs=0)
    assert K == pytest.approx(m * trap.secular_frequencies(PARTICLE, 'lowest')**2, rel=1e-12, abs=0)
    assert trap.secular_force(r, PARTICLE) == pytest.approx(-K * d, rel=1e-12, abs=0)
    assert trap.potential(r, PARTICLE) == pytest.approx(0.5 * np.sum(K * d**2), rel=1e-12, abs=0)
    # a negative charge has the same pseudopotential, a and q change sign
    negative = Sphere(r=100*nm, charge=-500)
    a_n, q_n = trap.mathieu_parameters(negative)
    assert q_n == pytest.approx(-q) and a_n == pytest.approx(-a)
    assert trap.secular_stiffness_diagonal(negative) - negative.q * trap.dc_curvatures() == pytest.approx(
        K - Q * trap.dc_curvatures(), rel=1e-12, abs=0)
    # higher orders on request
    exact = ring(0.3, U_dc=0.1, secular_order='exact')
    assert np.diag(exact.stiffness(None, PARTICLE)) == pytest.approx(
        m * exact.secular_frequencies(PARTICLE, 'exact')**2, rel=1e-12, abs=0)


def test_the_phase_of_the_rf_drive_shifts_it_in_time():
    # cos(Ω_rf t + φ_rf) is cos(Ω_rf t) at the later time t + φ_rf/Ω_rf
    r = np.array([110*nm, -40*nm, 25*nm])
    for t in (0.0, 1.3e-6, 2.9e-5):
        now, later = ring(0.3, U_dc=0.1, φ_rf=0.7).force(r, t, PARTICLE), ring(0.3, U_dc=0.1).force(r, t + 0.7/Ω_RF, PARTICLE)
        np.testing.assert_allclose(now, later, rtol=1e-10)


def test_trap_depth():
    trap = ring(0.2)
    k = trap.secular_stiffness_diagonal(PARTICLE)
    # ideal ring electrodes: r0 radially, r0/√2 axially; q_z = -2q_x gives 4× the stiffness axially
    assert trap.trap_depth(PARTICLE, per_axis=True) == pytest.approx(0.5 * k * np.array([1, 1, 0.5]) * (1*mm)**2, rel=1e-12, abs=0)
    assert trap.trap_depth(PARTICLE) == pytest.approx(0.5 * k[0] * (1*mm)**2, rel=1e-12, abs=0)
    # an axis without confinement has zero depth, and so has one along which the dc field repels the particle
    assert PaulTrap.linear(voltage_for_q(0.2), Ω_RF).trap_depth(PARTICLE) == 0.0
    repelled = ring(0.1, U_dc=0.1 * voltage_for_q(0.1))
    a, q = repelled.mathieu_parameters(PARTICLE)
    assert a[2] + q[2]**2 / 2 == pytest.approx(-0.02, rel=1e-9, abs=0)
    depth = repelled.trap_depth(PARTICLE, per_axis=True)
    assert depth[2] == repelled.trap_depth(PARTICLE) == 0.0 and depth[0] == depth[1] > 0


# --------------------------------------------------------------------------------------------------
# Trap and MultiTrap
# --------------------------------------------------------------------------------------------------
def test_trap_takes_the_secular_stiffness_and_report():
    paul = ring(0.3)
    trap = Trap(fields=[paul], particle=PARTICLE, gas=UHV)
    assert [trap.Ωx, trap.Ωy, trap.Ωz] == pytest.approx(paul.secular_frequencies(PARTICLE, 'lowest'), rel=1e-12)
    report = trap.paul_trap_report()
    assert report['stable'] and report['Ω_exact'] == pytest.approx(paul.secular_frequencies(PARTICLE, 'exact'))
    assert 'q = +0.3' in paul.report_str(PARTICLE)


def test_report_gives_the_stiffness_and_the_heating_by_the_electrode_noise():
    noise, d = 40e-9, np.array([1, 2, 3]) * mm                   # V/√Hz, one-sided
    paul = ring(0.3, voltage_noise_psd=noise**2, noise_distances=d)
    report = paul.report(PARTICLE)
    assert report['stiffness'] == pytest.approx(
        PARTICLE.m * (Ω_RF/2)**2 * np.array([0.3, 0.3, 0.6])**2 / 2, rel=1e-12, abs=0)
    # Q² S_E/(4 m ħ Ω) phonons/s with the field noise S_E = S_V/d²
    Ω = paul.secular_frequencies(PARTICLE, 'exact')
    assert report['heating_rate'] == pytest.approx(PARTICLE.q**2 * (noise/d)**2 / (4 * PARTICLE.m * ħ * Ω), rel=1e-12, abs=0)


def test_hybrid_trap_adds_stiffnesses_and_folds_them_into_a():
    tweezer = Tweezer(Power=1e-3)
    bead = Bead(charge=500)
    paul = PaulTrap.ring(voltage_for_q(0.3, particle=bead), Ω_RF, r0=1*mm)    # q = (0.3, 0.3, -0.6) for this bead
    hybrid = Trap(tweezer=tweezer, bead=bead, extra_fields=[paul])
    optical = Trap(tweezer=tweezer, bead=bead)
    K_paul = paul.secular_stiffness_diagonal(bead)
    assert hybrid.kx == pytest.approx(optical.kx + K_paul[0], rel=1e-14, abs=0)
    assert hybrid.Ωz == pytest.approx(np.sqrt((optical.kz + K_paul[2]) / bead.m), rel=1e-14)
    report = hybrid.paul_trap_report()
    a, _ = paul.mathieu_parameters(bead)
    assert report['a'] == pytest.approx(a + 4 * np.diag(optical.stiffness_tensor) / (bead.m * paul.Ω_rf**2))
    # lowest-order Mathieu with a folded in is exactly the summed stiffness
    assert report['Ω_lowest'] == pytest.approx([hybrid.Ωx, hybrid.Ωy, hybrid.Ωz], rel=1e-12)
    # #168: the tweezer puts a_x, a_y ≈ 2.02, 1.52 (q = 0.3) in the second stability region, which is stable
    assert report['stable'] and report['stable_axes'] == (True, True, True)
    a, q, β = report['a'], report['q'], report['Ω_exact'] / (paul.Ω_rf / 2)
    assert 1 < β[0] < 2 and 1 < β[1] < 2 and 0 < β[2] < 1
    assert [characteristic_value(β[j], q[j], a[j]) for j in range(3)] == pytest.approx(a, rel=1e-9)
    assert not np.any(report['heating_rate'])        # no noise of the electrodes
    with pytest.raises(ValueError, match='no PaulTrap'):
        optical.paul_trap_report()
    with pytest.raises(TypeError, match='extra_fields'):
        Trap(extra_fields=['not an element'])


def test_multitrap_uses_the_hybrid_secular_frequencies_and_they_match_the_simulation():
    """
    A weak tweezer plus a Paul trap (q = -0.2 on its axis x, 0.1 radially) in MultiTrap: its Ωj are
    the exact (Floquet, `Trap.paul_trap_report`) frequencies of the hybrid trap, which the simulated
    (noise-free) motion of the same Trap follows to 3e-4; with paul_exact_frequencies=False they are
    √((k_tw + k_ps)/m), off by their pseudopotential error (0.9% on x here, 0.2-0.3% on y, z)
    """
    from levisim.multiphysics.multitrap import MultiTrap
    bead = Bead(charge=2000)
    tweezer = Tweezer(Power=4e-3)                    # Ω_tw/2π ≈ 10 kHz radially
    f_rf = 300e3
    V = 0.1 * bead.m * (1*mm)**2 * (f_rf*Hz)**2 / (2 * bead.q)
    paul = PaulTrap.ring(V, f_rf*Hz, r0=1*mm, axis='x')
    common = {
        'tweezers': [tweezer], 'beads': [bead], 'trap_kwargs': [{'extra_fields': [paul], 'Γ_fbx': 0.0, 'Γ_fby': 0.0}],
        'Cartesian_axes_per_trap': 3, 'static_cavity_shifts': False, 'gas_kwargs': {'P': 1e-9*mbar},
    }
    mt = MultiTrap(**common)
    lowest = MultiTrap(paul_exact_frequencies=False, **common)
    trap = mt.traps[0]
    K_tw = Trap(tweezer=tweezer, bead=bead).stiffness_tensor
    K_ps = paul.secular_stiffness_diagonal(bead)
    exact = trap.paul_trap_report()['Ω_exact']
    for j, axis in enumerate('xyz'):
        assert lowest.dimensions[f'{axis}1'].Ω == pytest.approx(np.sqrt((K_tw[j, j] + K_ps[j]) / bead.m), rel=1e-12)
        assert mt.dimensions[f'{axis}1'].Ω == pytest.approx(exact[j], rel=1e-12)
    Δt = 1 / (40 * f_rf)
    sim = FreeSpaceSimulation(trap=trap, num_samples=60_000, Δt=Δt, seed=11, zero_mean=False,
                              X0=np.array([5*nm, 5*nm, 5*nm, 0, 0, 0]))
    for j, axis in enumerate('xyz'):
        f_sim = peak_frequency(sim.traces[axis].values, Δt, 2e3, 60e3)
        assert f_sim == pytest.approx(mt.dimensions[f'{axis}1'].Ω / Hz, rel=3e-4)
        assert f_sim == pytest.approx(lowest.dimensions[f'{axis}1'].Ω / Hz, rel=1.2e-2)
    assert abs(peak_frequency(sim.x.values, Δt, 2e3, 60e3) / (lowest.dimensions['x1'].Ω / Hz) - 1) > 5e-3


# --------------------------------------------------------------------------------------------------
# time domain
# --------------------------------------------------------------------------------------------------
@pytest.fixture(scope='module')
def ring_simulation():
    paul = ring(0.3)
    trap = Trap(fields=[paul], particle=PARTICLE, gas=UHV)
    Δt = 1 / (40 * F_RF)
    sim = FreeSpaceSimulation(trap=trap, num_samples=40_000, Δt=Δt, seed=5, zero_mean=False,
                              X0=np.array([100*nm, 60*nm, 80*nm, 0, 0, 0]))
    return paul, trap, sim, Δt


def test_simulated_secular_frequency_is_the_floquet_value(ring_simulation):
    paul, _, sim, Δt = ring_simulation
    exact = paul.secular_frequencies(PARTICLE, 'exact') / Hz
    lowest = paul.secular_frequencies(PARTICLE, 'lowest') / Hz
    for j, axis in enumerate('xyz'):
        f_sim = peak_frequency(sim.traces[axis].values, Δt, 300, 4000)
        assert f_sim == pytest.approx(exact[j], rel=3e-4)        # 1/30 of a bin of the spectrum
    # z (q = -0.6) is 8% above the lowest-order value, which the simulation resolves
    assert abs(peak_frequency(sim.z.values, Δt, 300, 4000) / lowest[2] - 1) > 0.05


def test_micromotion_sidebands_at_rf_plus_minus_secular(ring_simulation):
    paul, _, sim, Δt = ring_simulation
    f_sec = paul.secular_frequencies(PARTICLE, 'exact')[0] / Hz
    for f_expected in (F_RF - f_sec, F_RF + f_sec):
        f_sim = peak_frequency(sim.x.values, Δt, f_expected - 300, f_expected + 300)
        assert f_sim == pytest.approx(f_expected, abs=3.0)
    # relative sideband amplitudes C∓2/C0 = q/((β ∓ 2)² - a) from the Floquet recursion
    # [a - (2n + β)²] C_2n + q (C_2n-2 + C_2n+2) = 0, neglecting C±4, which is 0.2 % here (→ q/4 each for
    # β → 0, Leibfried et al. 2003 Eq. 10); the lower sideband is 25% stronger than q/4 at q = 0.3
    x = sim.x.values - sim.x.values.mean()
    f = np.fft.rfftfreq(len(x), Δt)
    amplitude = np.abs(np.fft.rfft(x * np.hanning(len(x))))

    def line(f0):
        i = np.argmin(abs(f - f0))
        return amplitude[i - 3:i + 4].max()

    β = paul.secular_β(PARTICLE, 'exact')[0]
    carrier = line(f_sec)
    assert line(F_RF - f_sec) / carrier == pytest.approx(0.3 / (β - 2)**2, rel=5e-3)
    assert line(F_RF + f_sec) / carrier == pytest.approx(0.3 / (β + 2)**2, rel=5e-3)


def test_motion_grows_beyond_the_stability_boundary():
    """q = 0.95 > 0.908: the radial motion grows by the Floquet multiplier |λ| every rf period"""
    for q, stable in ((0.85, True), (0.95, False)):
        paul = PaulTrap.linear(voltage_for_q(q), Ω_RF, r0=1*mm)
        assert paul.stable_axes(PARTICLE)[:2] == (stable, stable)
        trap = Trap(fields=[paul], particle=PARTICLE, gas=UHV)
        n_per = 40
        sim = FreeSpaceSimulation(trap=trap, num_samples=40 * n_per, Δt=1/(n_per*F_RF), seed=1,
                                  zero_mean=False, X0=np.array([1*nm, 0, 0, 0, 0, 0]))
        envelope = np.abs(sim.x.values[:-1]).reshape(40, n_per).max(axis=1)
        if stable:
            assert envelope.max() < 10*nm
        else:
            λ = mathieu_floquet_multiplier(0.0, q)
            rate = np.polyfit(np.arange(20, 40), np.log(envelope[20:]), 1)[0]
            assert rate == pytest.approx(np.log(λ), rel=5e-4)
            assert envelope[-1] > 1e3 * nm


@pytest.mark.parametrize('order', ['lowest', 'next', 'exact'])
def test_trap_and_simulation_warn_when_the_rf_field_drives_the_particle_out(order):
    driven_out = r'the rf field of the PaulTrap drives the particle out along z \(a = 0, q = -1\.2\)'
    with pytest.warns(LevisimWarning, match='^Trap: ' + driven_out) as made:
        Trap(fields=[ring(0.6, secular_order=order)], particle=PARTICLE, gas=UHV)
    # a trap that was stable when it was made, before a ramp of its voltage
    trap = Trap(fields=[ring(0.3, secular_order=order)], particle=PARTICLE, gas=UHV)
    trap.fields[0].V_rf *= 2
    with pytest.warns(LevisimWarning, match='^FreeSpaceSimulation: ' + driven_out) as simulated:
        sim = FreeSpaceSimulation(trap=trap, num_samples=800, Δt=1/(40*F_RF), seed=1, zero_mean=False,
                                  X0=np.array([1*nm, 1*nm, 1*nm, 0, 0, 0]))
    assert made[0].filename == simulated[0].filename == __file__
    assert np.abs(sim.z.values).max() > 1e3 and np.abs(sim.x.values).max() < 10*nm      # after 20 rf periods


def growth_per_period(a, q, b):
    """Largest Floquet multiplier of y'' + 2b y' + (a + 2q cos 2τ) y = 0 over one rf period, b = Γ/Ω_rf"""
    def rates(τ, y):
        k = a + 2*q*np.cos(2*τ)
        return [y[1], -2*b*y[1] - k*y[0], y[3], -2*b*y[3] - k*y[2]]
    solution = solve_ivp(rates, (0, np.pi), [1, 0, 0, 1], 'DOP853', rtol=1e-10, atol=1e-13).y[:, -1]
    return np.abs(np.linalg.eigvals(solution.reshape(2, 2))).max()


@pytest.mark.parametrize('pressure, held', [(1*mbar, False), (8*mbar, True)])
def test_drag_holds_a_particle_outside_the_stability_regions_of_the_undamped_equation(pressure, held):
    trap_kwargs = dict(fields=[ring(0.6)], particle=PARTICLE, gas=Gas(P=pressure))
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter('always', LevisimWarning)
        trap = Trap(**trap_kwargs)
    assert len(caught) == (0 if held else 1)
    assert (growth_per_period(0, -1.2, trap.Γz / Ω_RF) < 1) == held


def endcaps_push_out(a, q=0.3):
    """A linear trap whose endcaps push the particle out along x and y with the Mathieu parameter a < 0"""
    voltage = -2 * a * PARTICLE.m * Ω_RF**2 / 4 * (1*mm)**2 / PARTICLE.q
    linear = PaulTrap.linear(voltage_for_q(q), Ω_RF, r0=1*mm, U_endcap=voltage, z0=1*mm)
    assert linear.mathieu_parameters(PARTICLE)[0] == pytest.approx([a, a, -2*a], rel=1e-9, abs=0)
    return linear


@pytest.mark.parametrize('pressure, held', [(1e-3*mbar, True), (10*mbar, True), (50*mbar, False), (100*mbar, False)])
def test_trap_and_simulation_warn_when_drag_lets_a_static_field_push_the_particle_out(pressure, held):
    linear = endcaps_push_out(-0.01)
    assert linear.stable_axes(PARTICLE) == (True, True, True)            # without gas it is held
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter('always', LevisimWarning)
        trap = Trap(fields=[linear], particle=PARTICLE, gas=Gas(P=pressure))
        FreeSpaceSimulation(trap=trap, num_samples=10, Δt=1e-3/F_RF, seed=1)
    assert (growth_per_period(-0.01, 0.3, trap.Γx / Ω_RF) < 1) == held
    pushed_out = ': the static fields push the particle out along'
    caught = [warning for warning in caught if pushed_out in str(warning.message)]
    assert len(caught) == (0 if held else 2)
    for warning, source in zip(caught, ('Trap', 'FreeSpaceSimulation')):
        assert re.match(source + pushed_out + r' x \(a = -0\.01, q = 0\.3, .*\), y \(.*Lower the pressure', str(warning.message))
        assert warning.filename == __file__


def test_a_hybrid_trap_warns_of_a_parametric_resonance_only():
    k = PARTICLE.m * Ω_RF**2 / 4                                  # stiffness that adds 1 to a
    assert mathieu_b(1, 0.3) < 1 < mathieu_a(1, 0.3)              # its motion alone has the frequency Ω_rf/2
    with pytest.warns(LevisimWarning, match=r'along x \(a = 1, q = 0\.3\): .* parametric resonance'):
        Trap(fields=[ring(0.3), HarmonicPotential([k, 0, 0])], particle=PARTICLE, gas=UHV)
    with warnings.catch_warnings():
        warnings.simplefilter('error', LevisimWarning)
        # q_z = -1 is stable with a_z = 2.5; a linear trap is free along its axis; a measured frequency counts
        Trap(fields=[ring(0.5), HarmonicPotential([0, 0, 2.5*k])], particle=PARTICLE, gas=UHV)
        Trap(fields=[PaulTrap.linear(voltage_for_q(0.3), Ω_RF, r0=1*mm)], particle=PARTICLE, gas=UHV)
        Trap(fields=[ring(0.6)], particle=PARTICLE, gas=UHV, override_Ω_dict={'z': 2*np.pi*3e3})


@pytest.mark.parametrize('a, q, message', [
    (0.0, 0.3, ''), (0.0, 0.4, r'x \(-3\.3%\), y \(-3\.3%\)'), (-0.07, 0.39, r'x \(\+7\.9%\)'), (0.0, 1.2, r'x \(unstable\)'),
])
def test_adiabaticity_warning_gives_the_error_of_the_lowest_order_frequency(a, q, message):
    paul = PaulTrap.linear(voltage_for_q(q), Ω_RF, r0=1*mm)
    warning = paul.adiabaticity_warning(PARTICLE, extra_stiffness=a * PARTICLE.m * Ω_RF**2 / 4 * np.array([1, 1, 0]))
    assert re.search(message, warning) if message else warning == ''


def test_trap_says_that_a_paul_trap_ignores_a_permanent_dipole():
    polar = Sphere(r=100*nm, charge=500, dipole_moment=(6e-25, 0, 8e-25))
    with pytest.warns(LevisimWarning, match=r'dipole moment p = 1e-24 C·m.* p/Q = 12\.5 nm') as record:
        Trap(fields=[ring()], particle=polar, gas=UHV)
    assert record[0].filename == __file__
    with warnings.catch_warnings():
        warnings.simplefilter('error', LevisimWarning)
        Trap(fields=[HarmonicPotential(1e-6), UniformElectricField((0, 0, 1e3))], particle=polar, gas=UHV)


def test_gravitational_sag_and_its_excess_micromotion():
    paul = ring(0.3)
    trap = Trap(fields=[paul, Gravity()], particle=PARTICLE, gas=UHV)
    a, q = paul.mathieu_parameters(PARTICLE)
    sag = trap.find_equilibrium()
    # the exact periodic orbit of the Mathieu oscillator under gravity
    mean, micromotion, x0, v0 = periodic_response(a[0], q[0], Ω_RF, -g)
    assert sag == pytest.approx([mean, 0, 0], rel=1e-9, abs=1e-20)
    assert paul.excess_micromotion_amplitude(sag, PARTICLE)[0] == pytest.approx(micromotion, rel=1e-9, abs=0)
    # the pseudopotential limits g/Ωx² and |q| u/2 hold to order q²/64
    assert mean == pytest.approx(-g / trap.Ωx**2, rel=2e-3, abs=0)
    assert micromotion == pytest.approx(0.5 * 0.3 * abs(mean), rel=2e-3, abs=0)
    # the simulation started on the periodic orbit stays on it
    Δt = 1 / (40 * F_RF)
    sim = FreeSpaceSimulation(trap=trap, num_samples=40_000, Δt=Δt, seed=2, zero_mean=False,
                              X0=np.array([x0, 0, 0, PARTICLE.m * v0, 0, 0]))
    x = sim.x.values[:-1]                            # 1000 rf periods
    t = np.arange(len(x)) * Δt
    assert x.mean() == pytest.approx(mean, rel=2e-4, abs=0)
    amplitude = 2 * np.hypot(np.mean(x * np.cos(Ω_RF*t)), np.mean(x * np.sin(Ω_RF*t)))
    assert amplitude == pytest.approx(micromotion, rel=2e-4, abs=0)


def test_stray_field_displacement_and_micromotion():
    paul = ring(0.2)
    E = np.array([0.0, 2.0, -1.0])                    # V/m
    trap = Trap(fields=[paul, UniformElectricField(E)], particle=PARTICLE, gas=UHV)
    u = trap.find_equilibrium()
    a, q = paul.mathieu_parameters(PARTICLE)
    orbits = [periodic_response(a[j], q[j], Ω_RF, PARTICLE.q * E[j] / PARTICLE.m) for j in range(3)]
    assert u == pytest.approx([orbit[0] for orbit in orbits], rel=1e-9, abs=1e-20)
    micromotion = paul.excess_micromotion_amplitude(u, PARTICLE)
    assert micromotion == pytest.approx([orbit[1] for orbit in orbits], rel=1e-9, abs=1e-20)
    # the pseudopotential limits Q E/k and |q| u/2, to order q²/64
    assert u == pytest.approx(PARTICLE.q * E / paul.secular_stiffness_diagonal(PARTICLE), rel=3e-3, abs=1e-20)
    assert micromotion == pytest.approx(0.5 * np.abs([0.2, 0.2, 0.4]) * np.abs(u), rel=3e-3, abs=0)
    assert UniformElectricField(E).potential((1, 2, 3), PARTICLE) == pytest.approx(-PARTICLE.q * (E @ [1, 2, 3]), rel=1e-12, abs=0)


def test_static_sag_does_not_depend_on_the_order_of_the_secular_frequency():
    """The sag along the axis of a ring trap: -220.49, -123.89, -54.89 nm at |q_z| = 0.3, 0.4, 0.6, at every order"""
    for q_z, sag in ((0.3, -220.4942*nm), (0.4, -123.8921*nm), (0.6, -54.8905*nm)):
        mean = periodic_response(0.0, q_z, Ω_RF, -g)[0]
        assert mean == pytest.approx(sag, rel=1e-6, abs=0)
        for order in ('lowest', 'next', 'exact'):
            paul = ring(q_z / 2, secular_order=order)
            trap = Trap(fields=[paul, Gravity(direction=(0, 0, -1))], particle=PARTICLE, gas=UHV)
            assert trap.find_equilibrium()[2] == pytest.approx(mean, rel=1e-9, abs=0)


@pytest.mark.parametrize('f_opt, mean_nm, amplitude_nm', [(8*kHz, 7.736447, 16.50442), (35*kHz, -0.1779064, 7.264511)])
def test_static_balance_beside_a_harmonic_well_below_and_above_the_rf_frequency(f_opt, mean_nm, amplitude_nm):
    """
    A well of 8 or 35 kHz about the origin and a 20 kHz Paul trap (q_x = -0.30) whose rf null is at x = 100 nm.
    The driven orbit is pulled towards the rf null by the slower well, pushed away from it in the faster one
    """
    particle = Sphere(r=100*nm, charge=150)
    paul = PaulTrap.ring(voltage_for_q(0.15, particle, 20*kHz), 20*kHz, r0=1*mm, axis='x', centre=(100*nm, 0, 0))
    well = HarmonicPotential(particle.m * f_opt**2)
    a, q = paul.mathieu_parameters(particle, extra_stiffness=well.K)
    # about the rf null the well pulls with the constant force -K c
    u, amplitude, *_ = periodic_response(a[0], q[0], 20*kHz, -f_opt**2 * 100*nm)
    r = Trap(fields=[paul, well], particle=particle, gas=UHV).find_equilibrium()
    assert r == pytest.approx([100*nm + u, 0, 0], rel=1e-9, abs=1e-20)
    assert paul.excess_micromotion_amplitude(r - paul.centre, particle, well.K)[0] == pytest.approx(
        amplitude, rel=1e-9, abs=0)
    assert (r[0], amplitude) == pytest.approx((mean_nm*nm, amplitude_nm*nm), rel=1e-6, abs=0)


def test_micromotion_and_mean_position_of_the_hybrid_trap_off_the_rf_null():
    """
    The hybrid of docs/guide/paul_traps.md (156 kHz tweezer, 20 kHz Paul trap) with its rf null 1 μm off
    the focus: the orbit of levisim's own full forces has the mean position and the amplitude at Ω_rf that
    find_equilibrium and excess_micromotion_amplitude give; |q| u/2 is 60 times too large here
    """
    bead, tweezer = Bead(charge=150), Tweezer()
    paul = PaulTrap.ring(V_rf=900, Ω_rf=20*kHz, r0=1*mm, axis='x', κ_geom=0.5, centre=(1e-6, 0, 0))
    trap = Trap(tweezer=tweezer, bead=bead, extra_fields=[paul])
    K = tweezer.stiffness(None, bead)
    a, q = paul.mathieu_parameters(bead, extra_stiffness=K)
    _, _, x0, v0 = periodic_response(a[0], q[0], paul.Ω_rf, -K[0, 0] / bead.m * 1e-6)   # about the rf null

    def motion(t, y):
        F = trap.element_force(tweezer, y[0], 0.0, 0.0) + paul.force((y[0], 0.0, 0.0), t, bead)
        return [y[1], F[0] / bead.m]

    period = 2*np.pi / paul.Ω_rf
    t = np.arange(256) / 256 * period
    x = solve_ivp(motion, (0, period), [1e-6 + x0, v0], t_eval=t, method='DOP853', rtol=1e-10, atol=1e-18).y[0]
    r = trap.find_equilibrium()
    amplitude = paul.excess_micromotion_amplitude(r - paul.centre, bead, extra_stiffness=K)[0]
    assert r == pytest.approx([x.mean(), 0, 0], rel=4e-3, abs=1e-18)
    assert r[0] == pytest.approx(-0.0903*nm, rel=1e-3, abs=0)
    assert amplitude == pytest.approx(2 * abs(np.mean(x * np.exp(-1j * paul.Ω_rf * t))), rel=5e-4, abs=0)
    assert amplitude == pytest.approx(13.55*nm, rel=1e-3, abs=0)


# --------------------------------------------------------------------------------------------------
# noise
# --------------------------------------------------------------------------------------------------
def test_heating_rate_reproduces_dania_et_al_2024():
    """
    Dania et al., PRL 132, 133602 (2024): q = 300 e, m = 4.3e-17 kg, Ωz/2π = 1.28 kHz; S_v = 38 nV/√Hz
    at d = 0.92 mm ⇔ S_EE = 1.7e-9 (V/m)²/Hz, S_ff = 4e-42 N²/Hz; measured 3.1(8)e4 phonon/s (dark)
    """
    ρ = Sphere().ρ
    particle = Sphere(r=(3 * 4.3e-17 / (4*np.pi*ρ))**(1/3), charge=300)
    assert particle.m == pytest.approx(4.3e-17, rel=1e-12, abs=0)
    paul = PaulTrap.linear(500, 5*kHz, r0=1*mm, voltage_noise_psd=(38e-9)**2, noise_distances=0.92*mm)
    S_E = paul.electric_field_noise_psd()
    assert S_E == pytest.approx(np.full(3, 1.7e-9), rel=0.01)
    S_ff = particle.q**2 * S_E[2]
    assert S_ff == pytest.approx(4e-42, rel=0.02, abs=0)
    Γ = paul.heating_rate(particle, Ω=1.28*kHz)
    assert Γ[2] == pytest.approx(S_ff / (4 * particle.m * ħ * 1.28*kHz))
    assert abs(Γ[2] - 3.1e4) < 0.8e4                   # within the measurement's 1σ
    # two-sided force noise for the simulation: 〈FF〉 = Q² S_E / 2 · δ
    assert np.diag(paul.noise(particle)) == pytest.approx(particle.q**2 * S_E / 2, rel=1e-12, abs=0)


def test_electrode_noise_raises_the_simulated_temperature():
    """
    Electrode noise on x only, equal to the thermal force noise Sth: it doubles the force noise of the simulated
    motion along x and with it the temperature S/(2 m kB Γ); without noise the noise matrix is the usual 6×4
    """
    gas = Gas(P=0.3*mbar)
    probe = Trap(fields=[ring(0.3)], particle=PARTICLE, gas=gas)
    S_V = 2 * probe.Sth * (1*mm)**2 / PARTICLE.q**2  # two-sided Q² S_V/(2d²) = Sth
    paul = ring(0.3, voltage_noise_psd=S_V, noise_distances=(1*mm, np.inf, np.inf))
    trap = Trap(fields=[paul], particle=PARTICLE, gas=gas)
    Δt = 1 / (40 * F_RF)
    sim = FreeSpaceSimulation(trap=trap, num_samples=100_000, Δt=Δt, seed=4)
    G, S = sim.noise_matrix(), sim.noise_spectral_densities()
    assert G.shape == (6, 5) and S[4] == pytest.approx(probe.Sth, rel=1e-12, abs=0)
    assert np.abs(G[3:, 4]) == pytest.approx([1, 0, 0])
    assert probe.Sdir == 0
    # what the linear equation of motion leaves unexplained in the momentum steps is the force noise, ⟨ΔF²⟩ = S Δt; the
    # mean over the steps is good to √(2/N) = 0.45 %, while the variances of the position scatter by up to 10 %
    t = np.arange(len(sim.X) - 1) * Δt
    for i, S in enumerate([2 * probe.Sth, probe.Sth, probe.Sth]):
        x, p, steps = sim.X[:-1, i], sim.X[:-1, i + 3], np.diff(sim.X[:, i + 3])
        drift = np.stack([x, p, x * np.cos(Ω_RF*t), x * np.sin(Ω_RF*t)], axis=1)
        drift /= drift.std(axis=0)
        noise = steps - drift @ np.linalg.lstsq(drift, steps, rcond=None)[0]
        assert np.mean(noise**2) / Δt == pytest.approx(S, rel=0.02, abs=0)
    # without noise the matrices are those of every other trap
    quiet = FreeSpaceSimulation(trap=Trap(fields=[ring(0.3)], particle=PARTICLE, gas=gas), num_samples=10, Δt=Δt, seed=4)
    assert quiet.noise_matrix().shape == (6, 4)
    off = ring(0.3, voltage_noise_psd=S_V, noise_distances=1*mm, noise_in_simulation=False)
    assert FreeSpaceSimulation(trap=Trap(fields=[off], particle=PARTICLE, gas=gas), num_samples=10, Δt=Δt).noise_matrix().shape == (6, 4)
    assert trap.field_noise_psd[0, 0] == pytest.approx(probe.Sth, rel=1e-12, abs=0)


def stationary_variance(a, q, b):
    """
    ⟨r²⟩ of r'' + 2b r' + (a + 2q cos 2τ) r = noise, averaged over the rf period, for kB·T/m = 1: from the period
    map of the moments ⟨r²⟩, ⟨r r'⟩, ⟨r'²⟩ and of the integral of ⟨r²⟩
    """
    def rates(τ, moments):
        k = a + 2*q*np.cos(2*τ)
        rr, rv, vv, _ = moments.reshape(4, 4)
        return np.concatenate([2*rv, vv - k*rr - 2*b*rv, -2*k*rv - 4*b*vv + [0, 0, 0, 4*b], rr])
    # three unit vectors without noise, and with noise from rest
    from_rest = np.diag([1.0, 1.0, 1.0, 0.0])
    period = solve_ivp(rates, (0, np.pi), from_rest.ravel(), 'DOP853', rtol=1e-11, atol=1e-13).y[:, -1].reshape(4, 4)
    start = np.linalg.solve(np.eye(3) - period[:3, :3], period[:3, 3])
    return (period[3, :3] @ start + period[3, 3]) / np.pi


@pytest.mark.parametrize('q, a_harmonic, pressure, T_pseudopotential', [
    (0.3, 0.0, 1e-2*mbar, 318.7),       # and 422.8 K along z
    (0.4, 0.07, 1*mbar, None),
    (0.5, 2.5, 1e-2*mbar, None),        # the particle oscillates faster than the rf field
    (0.6, 0.0, 8*mbar, None),           # q_z = -1.2, held by the drag
])
def test_equipartition_factor_of_the_driven_motion(q, a_harmonic, pressure, T_pseudopotential):
    well = HarmonicPotential(a_harmonic * PARTICLE.m * Ω_RF**2 / 4)
    with warnings.catch_warnings():
        warnings.simplefilter('error', LevisimWarning)
        trap = Trap(fields=[ring(q), well], particle=PARTICLE, gas=Gas(P=pressure))
    for axis, q_axis in (('x', q), ('z', -2*q)):
        b = getattr(trap, f'Γ{axis}') / Ω_RF
        variance = 4*kB*300 / (PARTICLE.m * Ω_RF**2) * stationary_variance(a_harmonic, q_axis, b)
        assert trap.equipartition_factor[axis] * variance == pytest.approx(300, rel=1e-7, abs=0)
        if T_pseudopotential and axis == 'x':
            assert PARTICLE.m * trap.Ωx**2 / kB * variance == pytest.approx(T_pseudopotential, rel=2e-4, abs=0)


def test_temperatures_from_the_spectrum_agree_with_the_variance_in_a_paul_trap():
    """|q| = 0.6, where the formulas of a harmonic well, m Ωfit² ⟨r²⟩/kB and m Afit/4kB, read 505 and 467 K for 300 K"""
    linear = PaulTrap.linear(voltage_for_q(0.6), Ω_RF, r0=1*mm, U_endcap=1, z0=5*mm)
    trap = Trap(fields=[linear], particle=PARTICLE, gas=Gas(P=0.3*mbar), β=0.0)
    sim = FreeSpaceSimulation(trap=trap, num_samples=200_000, Δt=1/(40*F_RF), seed=4, zero_mean=False)
    spectrum = SpectralDensityEstimate(sim, 'xx', num_segments=20)
    T = sim.temperature_via_variance('x')
    assert spectrum.temperature_via_area == pytest.approx(T, rel=1e-3)
    assert spectrum.temperature_via_fit == pytest.approx(T, rel=0.02)            # standard deviation 0.4 % over 12 seeds
    harmonic = PARTICLE.m / kB * np.array([spectrum.Ωfit**2 * spectrum.area, spectrum.Afit / 4])
    assert harmonic / T == pytest.approx([505/300, 467/300], rel=0.02)


def test_simulated_variance_in_a_paul_trap_gives_the_temperature_of_the_gas():
    linear = PaulTrap.linear(voltage_for_q(0.6), Ω_RF, r0=1*mm, U_endcap=1, z0=5*mm)
    trap = Trap(fields=[linear], particle=PARTICLE, gas=Gas(P=1*mbar), β=0.0)
    sim = FreeSpaceSimulation(trap=trap, num_samples=100_000, Δt=1/(40*F_RF), seed=4)
    T = np.mean([sim.temperature_via_variance(axis) for axis in 'xy'])
    assert T == pytest.approx(300, rel=0.1)          # standard error 3 %; the pseudopotential formula gives 423 K
    # a frequency of one's own, and the axis without rf field: T = m Ω² ⟨r²⟩/kB
    assert sim.temperature_via_variance('x', 1e4) == pytest.approx(PARTICLE.m * 1e8 / kB * np.var(sim.x.values), rel=1e-12, abs=0)
    assert trap.equipartition_factor['z'] == PARTICLE.m * trap.Ωz**2 / kB
    measured = Trap(fields=[linear], particle=PARTICLE, override_Ω_dict={'x': 2*np.pi*4e3})
    assert measured.equipartition_factor['x'] == PARTICLE.m * measured.Ωx**2 / kB


@pytest.mark.filterwarnings('ignore:Trap. the')
def test_a_particle_that_is_not_held_has_no_temperature():
    factor = Trap(fields=[ring(0.6)], particle=PARTICLE, gas=UHV).equipartition_factor
    assert np.isnan(factor['z']) and factor['x'] > 0
    # drag weakens the pseudopotential by 1/(1 + (Γ/Ω_rf)²): in air the endcaps push the particle out
    for pressure, held in ((1e-3*mbar, True), (10*mbar, True), (100*mbar, False), (1000*mbar, False)):
        trap = Trap(fields=[endcaps_push_out(-0.01)], particle=PARTICLE, gas=Gas(P=pressure))
        k = -0.01 + 0.3**2 / 2 / (1 + (trap.Γx / Ω_RF)**2)
        assert (k > 0) == held == np.isfinite(trap.equipartition_factor['x'])


def test_time_step_must_resolve_the_rf():
    trap = Trap(fields=[ring(0.3)], particle=PARTICLE, gas=UHV)
    with pytest.warns(LevisimWarning, match='does not resolve'):
        FreeSpaceSimulation(trap=trap, num_samples=10, Δt=1/(10*F_RF))
    with pytest.warns(LevisimWarning, match='Heun'):
        FreeSpaceSimulation(trap=trap, num_samples=10, Δt=1/(40*F_RF), RK_method='vector_2')
    with warnings.catch_warnings():
        warnings.simplefilter('error')
        FreeSpaceSimulation(trap=trap, num_samples=10, Δt=1/(40*F_RF))
        FreeSpaceSimulation(trap=trap, num_samples=10, Δt=1/(200*F_RF), RK_method='vector_2')


def test_static_force_averages_only_the_time_dependent_elements():
    paul, tweezer, bead = ring(0.3), Tweezer(), Bead(charge=500)
    trap = Trap(tweezer=tweezer, bead=bead, extra_fields=[paul])
    r = np.array([20*nm, -10*nm, 30*nm])
    # the average rf force on the driven orbit about r: the static stiffness of the whole trap (the constant
    # acceleration of an orbit over its mean displacement) without that of the tweezer
    K = np.diag(tweezer.stiffness(r, bead))
    a, q = paul.mathieu_parameters(bead, extra_stiffness=K)
    k_rf = np.array([bead.m / periodic_response(a[j], q[j], Ω_RF, 1.0)[0] for j in range(3)]) - K
    assert paul.static_force(r, bead, extra_stiffness=np.diag(K)) == pytest.approx(-k_rf * r, rel=1e-7, abs=0)
    expected = np.array(trap.Ftw(*r)) + paul.static_force(r, bead, extra_stiffness=np.diag(K))
    assert trap.static_force(r, t=1.234e-5) == pytest.approx(expected, rel=1e-14, abs=0)
    assert not Tweezer.is_time_dependent and PaulTrap.is_time_dependent


def test_uniform_electric_field_neutral_dipole_and_anisotropic():
    """#101: UniformElectricField allows neutral particles with permanent dipole or anisotropic α."""
    E = np.array([1e4, -2e4, 3e4])
    field = UniformElectricField(E)

    # Neutral sphere with permanent dipole
    p0 = np.array([1e-28, 2e-28, -1e-28])
    dip_sphere = Sphere(r=100*nm, charge=0, dipole_moment=p0)
    np.testing.assert_array_equal(field.force((1.0, 2.0, 3.0), 0.0, dip_sphere), np.zeros(3))
    assert field.potential((1.0, 2.0, 3.0), dip_sphere) == pytest.approx(-float(p0 @ E), rel=1e-14, abs=0)

    # Neutral anisotropic spheroid
    sph = Spheroid(150*nm, 50*nm, charge=0)
    with pytest.warns(LevisimWarning, match='optical permittivity'):  # the DC dipole uses εr(λ) (#151)
        np.testing.assert_array_equal(field.force((0.0, 0.0, 0.0), 0.0, sph), np.zeros(3))
    α_lab = np.real(sph.lab_polarisability_tensor())
    assert field.potential((0.0, 0.0, 0.0), sph) == pytest.approx(-0.5 * float(E @ α_lab @ E), rel=1e-14, abs=0)


@pytest.mark.filterwarnings('ignore:UniformElectricField')       # the DC dipole uses εr(λ)
@pytest.mark.parametrize('dipole_moment', [None, (3e-27, -2e-27, 4e-27)])
def test_torque_of_a_uniform_field_is_minus_the_slope_of_the_energy(dipole_moment):
    field = UniformElectricField((2e6, -1e6, 1.5e6))
    orientation = axis_angle_quaternion((2, -3, 2.5), 0.9)

    def turned(axis, angle):
        """The rod, turned further by `angle` about an axis of the lab"""
        turn = quaternion_multiply(axis_angle_quaternion(axis, angle), orientation)
        return Spheroid(150*nm, 60*nm, charge=0, orientation=turn, dipole_moment=dipole_moment)

    def slopes(quantity, h=1e-4):
        """Derivatives of quantity(rod) with respect to turns about x, y and z"""
        return np.array([(quantity(turned(axis, h)) - quantity(turned(axis, -h))) / (2*h) for axis in np.eye(3)])

    def torque(rod):
        return field.torque((0, 0, 0), 0.0, rod)

    rod = turned((1, 0, 0), 0)
    assert torque(rod) == pytest.approx(-slopes(lambda rod: field.potential((0, 0, 0), rod)), rel=1e-6, abs=0)
    K = field.torque_stiffness(rod)                             # K_ij = -∂τ_i/∂θ_j
    np.testing.assert_allclose(K, -slopes(torque).T, rtol=0, atol=1e-6 * np.abs(K).max())


def test_excess_micromotion_independent_of_centre_and_mathieu_next_poles():
    """#101: excess_micromotion_amplitude does not subtract centre; mathieu_secular_beta guards poles."""
    u = np.array([50*nm, -20*nm, 10*nm])
    trap_origin = ring(0.2, centre=(0.0, 0.0, 0.0))
    trap_offset = ring(0.2, centre=(1*mm, -2*mm, 3*mm))
    np.testing.assert_allclose(
        trap_offset.excess_micromotion_amplitude(u, PARTICLE),
        trap_origin.excess_micromotion_amplitude(u, PARTICLE),
        rtol=1e-14,
    )

    assert np.isnan(mathieu_secular_beta(1.0, 0.2, order='next'))
    assert np.isnan(mathieu_secular_beta(4.0, 0.2, order='next'))
    assert np.isnan(mathieu_secular_beta(0.0, np.sqrt(2.0), order='next'))


def test_paul_trap_from_mathieu_preserves_non_axisymmetric_traceless_vectors():
    """from_mathieu preserves all 3 components of non-axisymmetric traceless a and q vectors."""
    sp = Sphere(r=100 * nm, charge=100)
    a_req = np.array([0.02, -0.04, 0.02])
    q_req = np.array([0.2, -0.2, 0.0])
    pt_lin = PaulTrap.from_mathieu(a_req, q_req, 2 * np.pi * 10e3, sp, kind='linear')
    a_got, q_got = pt_lin.mathieu_parameters(sp)
    np.testing.assert_allclose(a_got, a_req, rtol=1e-12, atol=1e-15)
    np.testing.assert_allclose(q_got, q_req, rtol=1e-12, atol=1e-15)

    q_ring = np.array([0.12, 0.08, -0.20])
    pt_ring = PaulTrap.from_mathieu(a_req, q_ring, 2 * np.pi * 10e3, sp, kind='ring')
    a_got_r, q_got_r = pt_ring.mathieu_parameters(sp)
    np.testing.assert_allclose(a_got_r, a_req, rtol=1e-12, atol=1e-15)
    np.testing.assert_allclose(q_got_r, q_ring, rtol=1e-12, atol=1e-15)


def test_uniform_electric_field_handles_non_optical_materials():
    """UniformElectricField does not crash on non-optical materials (permittivity=None)."""
    from levisim.physics.materials import BISMUTH, NDFEB, PYROLYTIC_GRAPHITE

    E = np.array([1e3, -2e3, 5e2])
    field = UniformElectricField(E)
    r = np.array([1e-3, 2e-3, -1e-3])
    p0 = np.array([0.0, 0.0, 1e-28])
    for mat in (NDFEB, BISMUTH, PYROLYTIC_GRAPHITE):
        sp = Sphere(r=50e-6, material=mat, charge=10, dipole_moment=p0)
        expected_U = -sp.q * float(E @ r) - float(p0 @ E)
        assert field.potential(r, sp) == pytest.approx(expected_U, rel=1e-14, abs=0)
        np.testing.assert_allclose(field.torque(r, 0.0, sp), np.cross(p0, E), rtol=1e-14)
        K = field.torque_stiffness(sp)
        assert K.shape == (3, 3) and np.all(np.isfinite(K))
