"""
Cross-verification of the modern `fortran/` shared library against `levisim`'s Python engines.

Tests both web-lab capabilities and parity edge cases:
  1. Free-space optical tweezer stochastic simulation (`KasdinRK4`, `Heun`, and symplectic `BAOAB`)
     against `FreeSpaceSimulation` (including anisotropic non-spherical per-axis `Sth_j`).
  2. Analytic multi-particle coherent-scattering cavity QLT spectra (`LAM` & `Hybridisation`)
     and drift-matrix eigenvalues against `MultiTrap` (2D, 3D off-node, default 1.0 dispersive,
     `tweezer_phase_sign_convention=-1`, lossy/multi-port detection, zero-coupling `d.g==0`).
  3. Explicit `NotImplementedError` guards (`brownian_bath=True`, extra `Trap.fields` /
     `field_noise_modes`) and `ValueError` ctypes FFI input validation.
  4. The seeded runs (the built-in random numbers), against a second implementation of the generator.
  5. The command-line program `levisim-fortran`, against `MultiTrap` and the binding.

Tests skip cleanly if `fortran/build/lib/liblevisim_fortran.{dylib,so}` or
`fortran/build/bin/levisim-fortran` has not been built yet (build both with `make -C fortran`).
"""

from __future__ import annotations

import itertools
import math
import re
import subprocess
import sys
from pathlib import Path

import numpy as np
import pytest
from scipy.linalg import solve_discrete_lyapunov

FORTRAN_PYTHON_DIR = Path(__file__).resolve().parent.parent / 'fortran' / 'python'
if str(FORTRAN_PYTHON_DIR) not in sys.path:
    sys.path.insert(0, str(FORTRAN_PYTHON_DIR))

import levisim_fortran as lf  # noqa: E402

from levisim.core.constants import kB  # noqa: E402
from levisim.core.units import cm, degrees, kHz, mbar, mW, nm, μm, μs  # noqa: E402
from levisim.multiphysics.enums import QuantumLinearTheoryMethod  # noqa: E402
from levisim.multiphysics.multitrap import MultiTrap  # noqa: E402
from levisim.multiphysics.utils.shelf import DEFAULT_cavity_kwargs, DEFAULT_gas_kwargs  # noqa: E402
from levisim.physics.bead import Bead  # noqa: E402
from levisim.physics.fields.electric import PaulTrap  # noqa: E402
from levisim.physics.fields.elements import Feedback, Gravity, HarmonicPotential  # noqa: E402
from levisim.physics.fields.magnetic import EddyCurrentDamping  # noqa: E402
from levisim.physics.fields.magnetic_sources import LocalFieldExpansion  # noqa: E402
from levisim.physics.gas import Gas  # noqa: E402
from levisim.physics.kick import Kick  # noqa: E402
from levisim.physics.particle import Sphere  # noqa: E402
from levisim.physics.shapes import Spheroid  # noqa: E402
from levisim.physics.trap import Trap  # noqa: E402
from levisim.physics.tweezer import Tweezer  # noqa: E402
from levisim.simulation.free_space import FreeSpaceSimulation  # noqa: E402

CLI = lf.default_library_path().parents[1] / 'bin' / 'levisim-fortran'

pytestmark = [
    pytest.mark.fortran,
    pytest.mark.skipif(
        not lf.default_library_path().is_file(),
        reason=f'Fortran shared library not built ({lf.default_library_path()}); run `make -C fortran lib`',
    ),
]
needs_cli = pytest.mark.skipif(
    not CLI.is_file(), reason=f'Fortran command-line program not built ({CLI}); run `make -C fortran cli`',
)


def test_the_fortran_marker_selects_this_file(request):
    """`pytest -m fortran` runs these tests: the module's list of marks holds the marker beside the skip."""
    assert request.node.get_closest_marker('fortran') is not None


def _make_web_lab_trap(
    *,
    photon_recoil: bool = False,
    override_Ω_dict=None,
    beta: float = float(np.sqrt(2.0)),
    bead=None,
) -> Trap:
    tweezer = Tweezer(Power=485.0 * mW, λ=1064.0 * nm, wx0=0.9276 * μm, wy0=1.0679 * μm)
    if bead is None:
        bead = Bead(r=60.1 * nm, ρ=1850.0, λ=1064.0 * nm, εr=1.98)
    gas = Gas(P=4e-3 * mbar, T=300.0)
    kwargs = dict(
        tweezer=tweezer,
        bead=bead,
        gas=gas,
        Γ_fbx=2.1 * kHz,
        Γ_fby=2.5 * kHz,
        Γ_fbz=0.2 * kHz,
        β=beta,
        ψ=45.0 * degrees,
        photon_recoil=photon_recoil,
        override_Ω_dict=override_Ω_dict,
    )
    return Trap(**kwargs)


def _sorted_eigs(eigs: np.ndarray) -> np.ndarray:
    order = np.lexsort((eigs.real, np.round(eigs.imag, 3)))
    return eigs[order]


@pytest.mark.parametrize('rk_method', ['vector_4', 'vector_2'])
@pytest.mark.parametrize('photon_recoil', [False, True])
@pytest.mark.parametrize('measured', [None, {'x': 150.0 * kHz}, {'x': 150.0 * kHz, 'y': 125.0 * kHz, 'z': 40.0 * kHz}], ids=['', 'Ωx', 'Ωxyz'])
def test_free_space_matches_python_with_same_noise(rk_method, photon_recoil, measured):
    """Given identical standard normal draws, Fortran matches NumPy trajectories to round-off."""
    trap = _make_web_lab_trap(photon_recoil=photon_recoil, override_Ω_dict=measured)
    num_steps = 512
    dt = 0.2 * μs
    seed = 2026

    sim = FreeSpaceSimulation(
        trap=trap,
        num_samples=num_steps,
        Δt=dt,
        RK_method=rk_method,
        seed=seed,
        backend='numpy',
    )

    # Re-draw the exact same standard normal stream used by FreeSpaceSimulation
    num_stages = 4 if rk_method == 'vector_4' else 1
    rng = np.random.default_rng(seed)
    normals = rng.standard_normal((num_steps, num_stages, 4))
    if rk_method == 'vector_2':
        normals = normals[:, 0, :]

    X_fortran = lf.integrate_free_space(
        trap,
        num_steps=num_steps,
        dt=dt,
        X0=sim.X[0],
        method=rk_method,
        normals=normals,
    )

    np.testing.assert_allclose(X_fortran[:, :3], sim.X[:, :3], rtol=1e-10, atol=1e-20)
    np.testing.assert_allclose(X_fortran[:, 3:], sim.X[:, 3:], rtol=1e-10, atol=1e-30)


@pytest.mark.parametrize('photon_recoil', [False, True])
def test_free_space_baoab_matches_python_with_same_noise(photon_recoil):
    """Symplectic BAOAB in Fortran matches FreeSpaceSimulation(RK_method='baoab') to round-off."""
    trap = _make_web_lab_trap(photon_recoil=photon_recoil, beta=0.0)
    num_steps = 512
    dt = 0.2 * μs
    seed = 2026

    sim = FreeSpaceSimulation(
        trap=trap,
        num_samples=num_steps,
        Δt=dt,
        RK_method='baoab',
        seed=seed,
        backend='numpy',
    )

    rng = np.random.default_rng(seed)
    normals = rng.standard_normal((num_steps, 1, 3))[:, 0, :]

    X_fortran = lf.integrate_free_space(
        trap,
        num_steps=num_steps,
        dt=dt,
        X0=sim.X[0],
        method='baoab',
        normals=normals,
    )

    np.testing.assert_allclose(X_fortran[:, :3], sim.X[:, :3], rtol=1e-12, atol=1e-20)
    np.testing.assert_allclose(X_fortran[:, 3:], sim.X[:, 3:], rtol=1e-12, atol=1e-32)


def test_free_space_baoab_correlated_noise_equipartition():
    """BAOAB handles correlated (non-diagonal) directed force noise via LAPACK DSYEVD and keeps the x-y correlation."""
    trap = _make_web_lab_trap(beta=float(np.sqrt(2.0)))
    X1 = lf.integrate_free_space(trap, num_steps=10_000, dt=0.2 * μs, method='baoab', seed=42)
    X2 = lf.integrate_free_space(trap, num_steps=10_000, dt=0.2 * μs, method='baoab', seed=42)
    assert np.array_equal(X1, X2)

    # ⟨x²⟩ and ⟨y²⟩ are k_B T_eff/(m Ω²); their means over 1300 and 1600 relaxation times 1/Γ scatter by 4 %
    X = lf.integrate_free_space(trap, num_steps=500_000, dt=0.2 * μs, method='baoab', seed=42)
    equipartition = [kB * trap.T_eff[axis] / (trap.bead.m * trap.Ωj[axis] ** 2) for axis in 'xy']
    assert np.mean(X[:, :2] ** 2, axis=0) == pytest.approx(equipartition, rel=0.12, abs=0)

    # with Ωx = Ωy and Γx = Γy, corr(x, y) is the force correlation β² cosψ sinψ / (1 + β² cos²ψ) = 1/2
    # for β = √2, ψ = 45° (σ ≈ 0.026 for this run, as in test_simulation's BAOAB correlation test)
    trap = Trap(
        β=float(np.sqrt(2.0)), ψ=45.0 * degrees, Γ_fbx=20 * kHz, Γ_fby=20 * kHz, Γ_fbz=5 * kHz,
        override_Ω_dict={'x': 150.0 * kHz, 'y': 150.0 * kHz, 'z': 40.0 * kHz},
    )
    normals = np.random.default_rng(1).standard_normal((100_000, 3))
    X = lf.integrate_free_space(trap, num_steps=100_000, dt=0.1 * μs, method='baoab', normals=normals)
    assert np.corrcoef(X[:, 0], X[:, 1])[0, 1] == pytest.approx(0.5, abs=3 * 0.026)


@pytest.mark.parametrize('rk_method', ['vector_4', 'vector_2', 'baoab'])
def test_free_space_anisotropic_spheroid_per_axis_sth(rk_method):
    """Non-spherical Spheroid uses per-axis Sth_j, matching FreeSpaceSimulation to round-off."""
    spheroid = Spheroid(a=40.0 * nm, b=80.0 * nm)
    trap = _make_web_lab_trap(bead=spheroid, beta=0.0 if rk_method == 'baoab' else float(np.sqrt(2.0)))
    # Confirm this test exercises genuinely anisotropic thermal force noise
    assert not np.isclose(trap.Sth_j['x'], trap.Sth_j['z'], rtol=1e-2, atol=0.0)

    num_steps = 256
    dt = 0.2 * μs
    seed = 777

    sim = FreeSpaceSimulation(
        trap=trap,
        num_samples=num_steps,
        Δt=dt,
        RK_method=rk_method,
        seed=seed,
        backend='numpy',
    )

    rng = np.random.default_rng(seed)
    if rk_method == 'vector_4':
        normals = rng.standard_normal((num_steps, 4, 4))
    elif rk_method == 'vector_2':
        normals = rng.standard_normal((num_steps, 1, 4))[:, 0, :]
    else:
        normals = rng.standard_normal((num_steps, 1, 3))[:, 0, :]

    X_fortran = lf.integrate_free_space(
        trap,
        num_steps=num_steps,
        dt=dt,
        X0=sim.X[0],
        method=rk_method,
        normals=normals,
    )

    np.testing.assert_allclose(X_fortran[:, :3], sim.X[:, :3], rtol=1e-12, atol=1e-20)
    np.testing.assert_allclose(X_fortran[:, 3:], sim.X[:, 3:], rtol=1e-12, atol=1e-32)


def test_free_space_builtin_rng_reproducible_and_physical():
    """Fortran's built-in xoshiro256++ PRNG is deterministic per seed and gives physical RMS amplitudes."""
    trap = _make_web_lab_trap()
    X1 = lf.integrate_free_space(trap, num_steps=20_000, dt=0.2 * μs, method='vector_4', seed=7)
    X2 = lf.integrate_free_space(trap, num_steps=20_000, dt=0.2 * μs, method='vector_4', seed=7)
    X3 = lf.integrate_free_space(trap, num_steps=20_000, dt=0.2 * μs, method='vector_4', seed=8)

    assert np.array_equal(X1, X2)
    assert not np.array_equal(X1, X3)
    assert np.all(np.isfinite(X1))

    # √(k_B T_eff/m)/Ω = 3.24 nm along x; the rms over 53 relaxation times 1/Γ scatters by 10 %
    rms_x_nm = np.sqrt(np.mean(X1[:, 0] ** 2)) / nm
    assert rms_x_nm == pytest.approx(3.24, rel=0.3, abs=0)


# ---------------------------------------------------------------------------
# Seeded runs: a second implementation of the generator in fortran/src/rng.f90
# ---------------------------------------------------------------------------

U64 = 2**64 - 1


def _rotl(x, k):
    return ((x << k) | (x >> (64 - k))) & U64


def _xoshiro256pp(s0, s1, s2, s3):
    """The words of xoshiro256++ (Blackman and Vigna, 2021) from a state of four 64-bit words"""
    while True:
        yield (_rotl((s0 + s3) & U64, 23) + s0) & U64
        t = (s1 << 17) & U64
        s2 ^= s0
        s3 ^= s1
        s1 ^= s2
        s0 ^= s3
        s2 ^= t
        s3 = _rotl(s3, 45)


def _splitmix64(x):
    """The words of SplitMix64 (Steele, Lea and Flood, 2014) started at x"""
    while True:
        x = (x + 0x9e3779b97f4a7c15) & U64
        z = ((x ^ (x >> 30)) * 0xbf58476d1ce4e5b9) & U64
        z = ((z ^ (z >> 27)) * 0x94d049bb133111eb) & U64
        yield z ^ (z >> 31)


def _uniform_stream(seed):
    """The uniform numbers in [0, 1) of a seeded Fortran run, 53 bits each"""
    return ((word >> 11) * 2.0**-53 for word in _xoshiro256pp(*itertools.islice(_splitmix64(seed), 4)))


def _uniforms(seed, n):
    return np.array(list(itertools.islice(_uniform_stream(seed), n)))


def _normals(seed, shape):
    """The standard normals of a seeded Fortran run in the order of their use (Marsaglia's polar method)"""
    uniform, normals = _uniform_stream(seed), []
    while len(normals) < math.prod(shape):
        u, v = 2.0 * next(uniform) - 1.0, 2.0 * next(uniform) - 1.0
        s = u * u + v * v
        if 0.0 < s < 1.0:
            normals += [u * math.sqrt(-2.0 * math.log(s) / s), v * math.sqrt(-2.0 * math.log(s) / s)]
    return np.array(normals[:math.prod(shape)]).reshape(shape)


def test_second_implementation_of_the_generator_gives_the_published_words():
    """The words that the authors' C code gives (as listed in the tests of the Rust crate rand_xoshiro 0.6.0)."""
    assert list(itertools.islice(_xoshiro256pp(1, 2, 3, 4), 5)) == [
        41943041, 58720359, 3588806011781223, 3591011842654386, 9228616714210784205,
    ]
    assert list(itertools.islice(_splitmix64(1477776061723855037), 4)) == [
        1985237415132408290, 2979275885539914483, 13511426838097143398, 8488337342461049707,
    ]


@pytest.mark.parametrize('method, normals_per_step', [('vector_4', (4, 4)), ('vector_2', (4,)), ('baoab', (3,))])
def test_seeded_run_equals_the_run_with_the_same_normals(method, normals_per_step):
    """
    The built-in noise is the generator's stream of normals and nothing else

    The seeded integrators are separate copies of the loops that take the normals as an array (which the tests above
    compare with Python), so they are compared with those, at a trap with every noise: thermal on x, y, z and the
    directed force that correlates x and y (β = √2, ψ = 45°).
    """
    trap = _make_web_lab_trap(photon_recoil=True)
    run = dict(num_steps=300, dt=0.2 * μs, method=method, X0=[3e-9, -2e-9, 2e-8, 1e-21, 2e-21, -1e-21])
    X_seeded = lf.integrate_free_space(trap, seed=2026, **run)
    X_supplied = lf.integrate_free_space(trap, normals=_normals(2026, (300, *normals_per_step)), **run)
    assert np.max(np.abs(X_seeded - X_supplied) / np.max(np.abs(X_supplied), axis=0)) < 1e-12


@pytest.mark.parametrize('method, normals_per_step, numerical_damping, rel', [
    ('baoab', (3,), 0.0, 1e-9), ('vector_4', (4, 4), 1 / 12, 1e-3), ('vector_2', (4,), -1 / 4, 2e-2),
])
def test_stationary_variances_of_the_integrators(method, normals_per_step, numerical_damping, rel):
    """
    The exact stationary ⟨x²⟩, ⟨y²⟩ and ⟨z²⟩ of a harmonic trap with the frequencies of `Trap()`, at Δt = 0.2 μs

    The step X → M X + N ξ of an integrator has the stationary covariance P = M P Mᵀ + N Nᵀ. BAOAB gives equipartition,
    k_B T_eff/(m Ω²); the numerical damping c Ω⁴ Δt³ of the Runge-Kutta methods adds to Γ (lowest order in Δt).
    """
    Δt = 0.2 * μs
    trap = Trap(override_Ω_dict=Trap().Ωj)
    unit = np.repeat([1e-9, trap.bead.m * 1e-3], 3)  # nm and mm/s

    def step(X, ξ):
        run = dict(num_steps=1, dt=Δt, method=method, X0=X * unit, normals=ξ.reshape(1, *normals_per_step))
        return lf.integrate_free_space(trap, **run)[1] / unit

    num_normals = math.prod(normals_per_step)
    M = np.column_stack([step(X, np.zeros(num_normals)) for X in np.eye(6)])
    N = np.column_stack([step(np.zeros(6), ξ) for ξ in np.eye(num_normals)])
    variances = np.diag(solve_discrete_lyapunov(M, N @ N.T))[:3] * unit[:3]**2

    Ω, Γ, T_eff = (np.array([values[axis] for axis in 'xyz']) for values in (trap.Ωj, trap.Γj, trap.T_eff))
    equipartition = kB * T_eff / (trap.bead.m * Ω**2)
    np.testing.assert_allclose(variances, equipartition * Γ / (Γ + numerical_damping * Ω**4 * Δt**3), rtol=rel)


def test_streams_of_neighbouring_seeds_are_uncorrelated():
    """
    Seeds that differ in their last bits, like the runs 0, 1, 2, ... of an ensemble, give independent noise

    A free particle with m = 1 and S Δt = 1 shows its normals as the steps of its momentum. The correlation of N
    independent pairs of them scatters by 1/√N about zero.
    """
    p_vec = np.zeros(17)
    p_vec[[0, 4]] = 1.0  # m = 1 in a harmonic trap of zero frequency, no damping
    G = np.zeros((6, 1))
    G[3, 0] = 1.0
    seeds = np.arange(2048)
    normals = np.array([np.diff(lf.free_space_heun(np.zeros(6), p_vec, G, [1.0], 1.0, 16, seed=int(seed))[:, 3])
                        for seed in seeds])
    # draw by draw, for all pairs of seeds that differ by the bits of flipped = 1 ... 255
    correlation = np.array([np.mean(normals * normals[seeds ^ flipped], axis=0) for flipped in range(1, 256)])
    scatter = 1 / np.sqrt(len(seeds) / 2)
    assert np.sqrt(np.mean(correlation**2)) == pytest.approx(scatter, rel=0.1)
    assert np.max(np.abs(correlation)) < 5 * scatter


def _make_web_lab_cavity(*, phi2_deg: float = 30.0, phi_sw_pi: float = 0.35) -> MultiTrap:
    omega_range = np.linspace(122.0, 166.0, 64) * kHz
    tweezers = [
        Tweezer(Power=485.0 * mW, λ=1064.0 * nm, wx0=0.9276 * μm, wy0=1.0679 * μm, θ=45.0 * degrees, φ=0.0),
        Tweezer(Power=485.0 * mW, λ=1064.0 * nm, wx0=0.950 * μm, wy0=1.050 * μm, θ=45.0 * degrees, φ=phi2_deg * degrees),
    ]
    beads = [
        Bead(r=60.1 * nm, Φ=phi_sw_pi * np.pi),
        Bead(r=60.2 * nm, Φ=phi_sw_pi * np.pi),
    ]
    return MultiTrap(
        num_traps=2,
        Cartesian_axes_per_trap=2,
        tweezers=tweezers,
        beads=beads,
        gas_kwargs=dict(P=1e-6 * mbar, T=300.0, vth=500.0),
        cavity_kwargs=dict(Δ=-450.0 * kHz, L=0.96 * cm, w=61.0 * μm, Finesse=40_000.0, θhom=45.0 * degrees),
        photon_recoil=True,
        static_cavity_shifts=False,
        static_cavity_phases=False,
        cavity_dispersive_coupling=False,
        cavity_envelope=False,
        cavity_effective_polarisability=False,
        dropped_axis_warning=False,
        ω_range=omega_range,
    )


def _assert_cavity_parity(mtrap: MultiTrap, method: str, *, rtol: float = 1e-10) -> None:
    LAM = QuantumLinearTheoryMethod.LINEAR_AMPLIFIER_MODEL
    py_hh, py_het = mtrap.homodyne_and_heterodyne_spectra(LAM)
    py_pos, _ = mtrap.all_position_power_spectra(LAM, zpf_scaled=True)
    ft = lf.cavity_spectra(mtrap, method=method)

    np.testing.assert_allclose(ft['homodyne'], py_hh, rtol=rtol)
    np.testing.assert_allclose(ft['heterodyne'], py_het, rtol=rtol)
    np.testing.assert_allclose(ft['position_psd'], py_pos, rtol=rtol)
    if 'x1' in mtrap.dimensions and 'y1' in mtrap.dimensions:
        py_x1y1_re = mtrap.position_cross_spectrum('x1', 'y1', LAM, zpf_scaled=True).real
        np.testing.assert_allclose(ft['x1y1_re'], py_x1y1_re, rtol=rtol)

    eigs_py = _sorted_eigs(mtrap.drift_eigenvalues)
    eigs_ft = _sorted_eigs(lf.cavity_drift_eigenvalues(mtrap))
    np.testing.assert_allclose(eigs_ft, eigs_py, rtol=1e-9, atol=1e-6)


@pytest.mark.parametrize('method', ['lam', 'hybrid'])
def test_cavity_spectra_matches_multitrap(method):
    """Both Fortran LAM and Numerical Hybridisation match MultiTrap to ~1e-11 on phased off-node traps."""
    mtrap = _make_web_lab_cavity(phi2_deg=30.0, phi_sw_pi=0.35)
    _assert_cavity_parity(mtrap, method)


@pytest.mark.parametrize('method', ['lam', 'hybrid'])
def test_cavity_3d_offnode_parity(method):
    """1x3 off-node 3D MultiTrap: exact coupling phase np.angle(d.G / d.g) preserves z-axis pi/2 phase."""
    omega_range = np.linspace(20.0, 180.0, 64) * kHz
    mtrap = MultiTrap(
        num_traps=1,
        Cartesian_axes_per_trap=3,
        tweezers=[Tweezer(Power=485.0 * mW, λ=1064.0 * nm, wx0=0.9276 * μm, wy0=1.0679 * μm, θ=45.0 * degrees, φ=15.0 * degrees)],
        beads=[Bead(r=60.1 * nm, Φ=0.35 * np.pi)],
        gas_kwargs=dict(P=1e-6 * mbar, T=300.0),
        cavity_kwargs=dict(Δ=-450.0 * kHz, L=0.96 * cm, w=61.0 * μm, Finesse=40_000.0, θhom=45.0 * degrees),
        photon_recoil=True,
        ω_range=omega_range,
    )
    _assert_cavity_parity(mtrap, method)


@pytest.mark.parametrize('method', ['lam', 'hybrid'])
def test_cavity_v1_default_offnode_dispersive_parity(method):
    """Default levisim 1.0 off-node MultiTrap (cavity_dispersive_coupling=True) matches to ~1e-11."""
    omega_range = np.linspace(122.0, 166.0, 64) * kHz
    tweezers = [
        Tweezer(Power=485.0 * mW, λ=1064.0 * nm, wx0=0.9276 * μm, wy0=1.0679 * μm, θ=45.0 * degrees, φ=0.0),
        Tweezer(Power=485.0 * mW, λ=1064.0 * nm, wx0=0.950 * μm, wy0=1.050 * μm, θ=45.0 * degrees, φ=30.0 * degrees),
    ]
    beads = [
        Bead(r=60.1 * nm, Φ=0.35 * np.pi),
        Bead(r=60.2 * nm, Φ=0.35 * np.pi),
    ]
    mtrap = MultiTrap(
        num_traps=2,
        Cartesian_axes_per_trap=2,
        tweezers=tweezers,
        beads=beads,
        gas_kwargs=dict(P=1e-6 * mbar, T=300.0),
        cavity_kwargs=dict(Δ=-450.0 * kHz, L=0.96 * cm, w=61.0 * μm, Finesse=40_000.0, θhom=45.0 * degrees),
        photon_recoil=True,
        dropped_axis_warning=False,
        ω_range=omega_range,
    )
    assert any(abs(d.coupling_phase_offset) > 1e-4 for d in mtrap.dimensions.values())
    _assert_cavity_parity(mtrap, method)


@pytest.mark.parametrize('method', ['lam', 'hybrid'])
def test_cavity_negative_phase_sign_convention_parity(method):
    """tweezer_phase_sign_convention=-1 matches core MultiTrap as-is to ~1e-11."""
    omega_range = np.linspace(122.0, 166.0, 64) * kHz
    tweezers = [
        Tweezer(Power=485.0 * mW, λ=1064.0 * nm, wx0=0.9276 * μm, wy0=1.0679 * μm, θ=45.0 * degrees, φ=0.0),
        Tweezer(Power=485.0 * mW, λ=1064.0 * nm, wx0=0.950 * μm, wy0=1.050 * μm, θ=45.0 * degrees, φ=30.0 * degrees),
    ]
    beads = [
        Bead(r=60.1 * nm, Φ=0.35 * np.pi),
        Bead(r=60.2 * nm, Φ=0.35 * np.pi),
    ]
    mtrap = MultiTrap(
        num_traps=2,
        Cartesian_axes_per_trap=2,
        tweezers=tweezers,
        beads=beads,
        gas_kwargs=dict(P=1e-6 * mbar, T=300.0),
        cavity_kwargs=dict(Δ=-450.0 * kHz, L=0.96 * cm, w=61.0 * μm, Finesse=40_000.0, θhom=45.0 * degrees),
        tweezer_phase_sign_convention=-1,
        photon_recoil=True,
        dropped_axis_warning=False,
        ω_range=omega_range,
    )
    _assert_cavity_parity(mtrap, method)


@pytest.mark.parametrize('method', ['lam', 'hybrid'])
@pytest.mark.parametrize('port_mode', ['lossy', 'multiport'])
def test_cavity_lossy_and_multiport_parity(method, port_mode):
    """Lossy cavities (κ_loss) and multi-port cavities (κ_ports) match MultiTrap via at_detected_port."""
    omega_range = np.linspace(122.0, 166.0, 64) * kHz
    base_cav_kw = dict(Δ=-450.0 * kHz, L=0.96 * cm, w=61.0 * μm, Finesse=40_000.0, θhom=45.0 * degrees)
    ref_kappa = MultiTrap(
        num_traps=1, Cartesian_axes_per_trap=2, cavity_kwargs=base_cav_kw,
        dropped_axis_warning=False, ω_range=omega_range,
    ).cavity.κ
    if port_mode == 'lossy':
        cav_kw = dict(base_cav_kw, κ_loss=0.3 * ref_kappa)
    else:
        cav_kw = dict(base_cav_kw, κ_ports=(0.4 * ref_kappa, 0.35 * ref_kappa), κ_loss=0.25 * ref_kappa, detected_port=0)
    mtrap = MultiTrap(
        num_traps=1,
        Cartesian_axes_per_trap=2,
        tweezers=[Tweezer(Power=485.0 * mW, λ=1064.0 * nm, wx0=0.9276 * μm, wy0=1.0679 * μm, θ=45.0 * degrees, φ=0.0)],
        beads=[Bead(r=60.1 * nm, Φ=0.35 * np.pi)],
        gas_kwargs=dict(P=1e-6 * mbar, T=300.0),
        cavity_kwargs=cav_kw,
        photon_recoil=True,
        dropped_axis_warning=False,
        ω_range=omega_range,
    )
    assert not mtrap.cavity.has_default_ports
    _assert_cavity_parity(mtrap, method)


def _langevin_spectra(delta, kappa, theta_hom, noise_photons, omega_m, gamma_m, g_light, phase, n_bath, g_mech, omega_grid):
    """
    Homodyne, heterodyne and position spectra from the Langevin equations, written down without levisim ::

        ȧ = (iΔ - κ/2) a + i Σ G_j q_j + √κ a_in,          G_j = g_j exp(iφ_j),  q_j = b_j + b_j†
        ḃ_j = -(iΩ_j + Γ_j/2) b_j + i (G_j* a + G_j a†) + i Σ g_jk q_k + √Γ_j b_in,
        a_out = a_in - √κ a,   h = a_out exp(iθ) + a_out† exp(-iθ),   S(ω) = Σ |T(ω)|² (n + 1 or n)
    """
    N = len(omega_m)
    G = np.asarray(g_light) * np.exp(1j * np.asarray(phase))
    A = np.zeros((2 * N + 2, 2 * N + 2), complex)                              # of (a, a†, b₁, b₁†, ...)
    q = np.zeros((N, 2 * N + 2))
    q[np.arange(N), 2 + 2 * np.arange(N)] = q[np.arange(N), 3 + 2 * np.arange(N)] = 1
    A[0], A[1] = 1j * G @ q, -1j * G.conj() @ q
    A[0, 0], A[1, 1] = 1j * delta - kappa / 2, -1j * delta - kappa / 2
    for j in range(N):
        force = 1j * np.asarray(g_mech)[j] @ q
        force[0], force[1] = 1j * G[j].conj(), 1j * G[j]
        A[2 + 2 * j], A[3 + 2 * j] = force, -force
        A[2 + 2 * j, 2 + 2 * j] -= 1j * omega_m[j] + gamma_m[j] / 2
        A[3 + 2 * j, 3 + 2 * j] += 1j * omega_m[j] - gamma_m[j] / 2
    rates = np.sqrt(np.r_[kappa, kappa, np.repeat(gamma_m, 2)])
    quanta = np.r_[noise_photons + 1, noise_photons, np.c_[np.asarray(n_bath) + 1, n_bath].ravel()]
    T = np.linalg.solve(-1j * omega_grid[:, None, None] * np.eye(2 * N + 2) - A, np.diag(rates).astype(complex)[None])
    a_out = np.eye(2 * N + 2)[:2] - np.sqrt(kappa) * T[:, :2]
    h = a_out[:, 0] * np.exp(1j * theta_hom) + a_out[:, 1] * np.exp(-1j * theta_hom)
    return np.abs(h)**2 @ quanta, np.abs(a_out[:, 0])**2 @ quanta, np.abs(q @ T)**2 @ quanta


@pytest.mark.parametrize('method', ['lam', 'hybrid'])
def test_cavity_spectra_follow_from_the_langevin_equations(method):
    """Thermal light at the input, direct couplings with g_jk ≠ g_kj, three motions and no special angle; then the empty cavity"""
    system = dict(
        delta=-240 * kHz, kappa=190 * kHz, theta_hom=0.4, noise_photons=0.7, omega_m=np.array([151.0, 133.0, 46.0]) * kHz,
        gamma_m=np.array([1.3, 0.9, 0.5]) * kHz, g_light=np.array([-14.0, 9.0, 5.0]) * kHz, phase=np.array([0.3, 1.1, -0.7]),
        n_bath=np.array([4.0, 0.6, 11.0]), g_mech=np.array([[0, 3.0, 1.0], [-1.5, 0, 2.0], [0.4, -0.8, 0]]) * kHz,
        omega_grid=np.linspace(-200, 200, 41) * kHz)
    spectra = lf.cavity_spectra_raw(**system, method=method)
    for name, expected in zip(['homodyne', 'heterodyne', 'position_psd'], _langevin_spectra(**system)):
        np.testing.assert_allclose(spectra[name], expected, rtol=1e-11, err_msg=name)

    # an empty cavity returns the light that enters it: 2n + 1 in homodyne, n + 1 in heterodyne detection
    empty = lf.cavity_spectra_raw(**{**system, 'g_light': np.zeros(3)}, method=method)
    np.testing.assert_allclose(empty['homodyne'], 2 * 0.7 + 1, rtol=1e-12)
    np.testing.assert_allclose(empty['heterodyne'], 0.7 + 1, rtol=1e-12)


def test_cavity_zero_coupling_guard():
    """Modes with d.g == 0 (e.g. z at node Φ=pi/2) do not trigger division by zero."""
    omega_range = np.linspace(20.0, 180.0, 32) * kHz
    mtrap = MultiTrap(
        num_traps=1,
        Cartesian_axes_per_trap=3,
        tweezers=[Tweezer(Power=485.0 * mW, λ=1064.0 * nm, wx0=0.9276 * μm, wy0=1.0679 * μm, θ=45.0 * degrees, φ=0.0)],
        beads=[Bead(r=60.1 * nm, Φ=0.5 * np.pi)],
        gas_kwargs=dict(P=1e-6 * mbar, T=300.0),
        cavity_kwargs=dict(Δ=-450.0 * kHz, L=0.96 * cm, w=61.0 * μm, Finesse=40_000.0, θhom=45.0 * degrees),
        photon_recoil=True,
        ω_range=omega_range,
    )
    # At the node cos(pi/2) ~ 0, test explicit g=0 edge case too
    mtrap.dimensions['z1'].g = 0.0
    mtrap.dimensions['z1'].G = 0.0j
    ft = lf.cavity_spectra(mtrap, method='lam')
    assert np.all(np.isfinite(ft['homodyne']))
    assert np.all(np.isfinite(ft['position_psd']))


@pytest.mark.parametrize('phi2_deg, expected_stable', [(30.0, True), (90.0, False)])
def test_cavity_drift_eigenvalues_match_multitrap(phi2_deg, expected_stable):
    """LAPACK ZGEEV drift eigenvalues match MultiTrap.drift_eigenvalues and stability flags."""
    mtrap = _make_web_lab_cavity(phi2_deg=phi2_deg, phi_sw_pi=0.5)
    eigs_py = _sorted_eigs(mtrap.drift_eigenvalues)
    eigs_ft = _sorted_eigs(lf.cavity_drift_eigenvalues(mtrap))

    np.testing.assert_allclose(eigs_ft, eigs_py, rtol=1e-9, atol=1e-6)
    assert bool(mtrap.is_stable) is expected_stable
    assert bool(np.max(eigs_ft.real) <= 1e-3) is expected_stable


@pytest.mark.parametrize('axes, has_x1y1', [
    (('x', 'y'), True), (('x', 'y', 'z'), True), (('y', 'x'), True), (('x',), False), (('z', 'x'), False),
    (('x', 'z', 'y'), False),
])
def test_x1y1_re_is_the_cross_spectrum_of_x1_and_y1_or_absent(axes, has_x1y1):
    """The Fortran cross-spectrum is that of the first two dimensions, so it has this name only if they are x1, y1."""
    mtrap = MultiTrap(num_traps=2, Cartesian_axes_per_trap=axes, dropped_axis_warning=False,
                      gas_kwargs=dict(P=10.0 * mbar), ω_range=np.array([30.0, 131.0, 140.0, 152.0]) * kHz)
    for method in ('lam', 'hybrid'):
        spectra = lf.cavity_spectra(mtrap, method=method)
        assert ('x1y1_re' in spectra) is has_x1y1
        if has_x1y1:
            S_x1y1 = mtrap.position_cross_spectrum('x1', 'y1', QuantumLinearTheoryMethod.LINEAR_AMPLIFIER_MODEL)
            np.testing.assert_allclose(spectra['x1y1_re'], S_x1y1.real, rtol=1e-9)


# ---------------------------------------------------------------------------
# The command-line program (`make -C fortran cli`)
# ---------------------------------------------------------------------------

def _run_cli(*args, cwd=None, check=True):
    """Runs `levisim-fortran *args` and returns the completed process, stdout and stderr as text"""
    return subprocess.run([CLI, *map(str, args)], cwd=cwd, check=check, capture_output=True, text=True, timeout=60)


@needs_cli
@pytest.mark.parametrize('method', ['lam', 'hybrid'])
@pytest.mark.parametrize('preset', ['pairs', 'equal', 'random'])
def test_cli_cavity_combs_match_multitrap(preset, method, tmp_path):
    """The spectra that `levisim-fortran cavity` writes are those of the same 8×2 toy systems in Python."""
    seed = 7
    j = np.arange(16)  # x1, y1, x2, y2, ... x8, y8
    Ω_kHz = {
        'pairs': 312.0 - 15.0 * (j // 2) + 1.5 * (j % 2),
        'equal': np.where((j == 4) | (j == 11), 5000.0, 320.0 - 3.0 * j),  # x3 and y6 are parked at 5 MHz
        'random': 350.0 - 7.5 * j + 2.5 * (2.0 * _uniforms(seed, 16) - 1.0),
    }[preset]
    labels = [f'{axis}{n}' for n in range(1, 9) for axis in 'xy']
    mtrap = MultiTrap(
        num_traps=8, Cartesian_axes_per_trap=2, gas_kwargs=DEFAULT_gas_kwargs, cavity_kwargs=DEFAULT_cavity_kwargs,
        toy_params=dict(Ω_model='custom', toy_Ωjn_dict=dict(zip(labels, Ω_kHz * kHz)),
                        toy_gx=-40.0 * kHz, toy_gy=-40.0 * kHz, Γ_formula='fortran'),
        ω_range=np.arange(1, 801) * 0.5 * kHz,
    )
    LAM = QuantumLinearTheoryMethod.LINEAR_AMPLIFIER_MODEL
    homodyne, heterodyne = mtrap.homodyne_and_heterodyne_spectra(LAM)
    position_psds, _ = mtrap.all_position_power_spectra(LAM, zpf_scaled=True)

    _run_cli('cavity', preset, '--method', method, '--seed', seed, '--out', tmp_path)
    # nine significant digits are written; the first file holds the PSDs of x1, y1, x2, y2, x3, y3
    np.testing.assert_allclose(np.loadtxt(tmp_path / 'FTanXYZ.dat'),
                               np.column_stack([mtrap.ω_range / kHz, position_psds[:, :6]]), rtol=1e-8)
    np.testing.assert_allclose(np.loadtxt(tmp_path / 'FTanOPT.dat'),
                               np.column_stack([mtrap.ω_range / kHz, heterodyne, homodyne]), rtol=1e-8)


@needs_cli
@pytest.mark.parametrize('cli_method, method', [('rk4', 'vector_4'), ('heun', 'vector_2'), ('baoab', 'baoab')])
def test_cli_free_space_runs_the_default_trap(cli_method, method):
    """`levisim-fortran free-space` prints the rms of the run that the binding does for `Trap()` with the same seed."""
    out = _run_cli('free-space', '--steps', 20_000, '--dt-us', 0.1, '--method', cli_method, '--seed', 7).stdout
    printed_nm = [float(number) for number in re.search(r'RMS \(x, y, z\) \[nm\]:(.*)', out).group(1).split()]
    X = lf.integrate_free_space(Trap(), num_steps=20_000, dt=0.1 * μs, method=method, seed=7)
    assert printed_nm == pytest.approx(list(np.sqrt(np.mean(X[:, :3] ** 2, axis=0)) / nm), rel=1e-4, abs=0)  # 5 digits


@needs_cli
def test_cli_examples_of_the_readme_run(tmp_path):
    """The commands under "CLI Usage" in fortran/README.md run as written; the comb is that of the reference data."""
    (tmp_path / 'build').mkdir()
    (tmp_path / 'build' / 'bin').symlink_to(CLI.parent)
    fortran_dir = FORTRAN_PYTHON_DIR.parent
    readme = (fortran_dir / 'README.md').read_text(encoding='utf-8')
    commands = re.search(r'## CLI Usage\s+```sh\n(.*?)```', readme, re.DOTALL).group(1)
    subprocess.run(['sh', '-e', '-c', commands], cwd=tmp_path, check=True, capture_output=True, timeout=60)
    for name in ('FTanXYZ.dat', 'FTanOPT.dat'):
        reference = np.loadtxt(fortran_dir / 'reference_data' / name)  # seven digits
        written = np.loadtxt(tmp_path / 'build' / 'out' / name)
        np.testing.assert_allclose(written[:len(reference)], reference, rtol=1e-6)


@needs_cli
@pytest.mark.parametrize('args, message', [
    ('free-space --steps -5', '--steps must be'),
    ('free-space --steps 0', '--steps must be'),
    ('free-space --steps 1e5', 'Not a whole number: 1e5'),
    ('free-space --steps', '--steps needs a value'),
    ('free-space --dt-us 0', '--dt-us must be'),
    ('free-space --dt-us -0.2', '--dt-us must be'),
    ('free-space --dt-us nan', '--dt-us must be'),
    ('free-space --dt-us fast', 'Not a number: fast'),
    ('cavity random --seed', '--seed needs a value'),
    ('cavity random --seed x', 'Not a whole number: x'),
    ('cavity pairs --out does/not/exist', '--out must be an existing directory'),
])
def test_cli_refuses_impossible_options(args, message, tmp_path):
    """A wrong option ends the program with a message and exit code 1, not with NaN, a crash or a default value."""
    result = _run_cli(*args.split(), cwd=tmp_path, check=False)
    assert result.returncode == 1
    assert message in result.stderr
    assert 'RMS' not in result.stdout


# ---------------------------------------------------------------------------
# Explicit NotImplementedError guards & ctypes FFI input validation
# ---------------------------------------------------------------------------

def test_cavity_brownian_bath_raises_not_implemented():
    """MultiTrap(brownian_bath=True) must raise NotImplementedError rather than return wrong spectra."""
    omega_range = np.linspace(122.0, 166.0, 32) * kHz
    mtrap = MultiTrap(
        num_traps=1,
        Cartesian_axes_per_trap=2,
        gas_kwargs=dict(P=1e-6 * mbar, T=300.0),
        cavity_kwargs=dict(Δ=-450.0 * kHz, L=0.96 * cm, w=61.0 * μm, Finesse=40_000.0, θhom=45.0 * degrees),
        brownian_bath=True,
        dropped_axis_warning=False,
        ω_range=omega_range,
    )
    with pytest.raises(NotImplementedError, match='brownian_bath'):
        lf.cavity_spectra(mtrap, method='lam')
    with pytest.raises(NotImplementedError, match='brownian_bath'):
        lf.cavity_drift_eigenvalues(mtrap)


def test_free_space_unsupported_force_elements_raise_not_implemented():
    """Extra Trap.fields (Gravity, Kick, HarmonicPotential, PaulTrap, EddyCurrentDamping) raise NotImplementedError."""
    tw = Tweezer()

    # Gravity
    trap_grav = Trap(fields=[tw, Gravity(direction=(0, 0, -1))])
    with pytest.raises(NotImplementedError, match='Gravity'):
        lf.free_space_params_vector(trap_grav)
    with pytest.raises(NotImplementedError, match='Gravity'):
        lf.integrate_free_space(trap_grav, num_steps=10, dt=0.2 * μs)

    # a subclass with its own force, of an element or of the trap
    class PushingFeedback(Feedback):
        def force(self, r, t, particle):
            return np.array([0.0, 0.0, 1e-14])

    class ShallowTrap(Trap):
        def Utw(self, x, y, z):
            return 0.5 * super().Utw(x, y, z)

    for trap, name in ((Trap(fields=[tw, PushingFeedback()]), 'PushingFeedback'), (ShallowTrap(), 'the Utw of ShallowTrap')):
        with pytest.raises(NotImplementedError, match=name):
            lf.integrate_free_space(trap, num_steps=10, dt=0.2 * μs)

    # Kick
    trap_kick = Trap(fields=[tw, Kick(K=10.0, start=1.0 * μs, duration=1.0 * μs)])
    with pytest.raises(NotImplementedError, match='Kick'):
        lf.free_space_params_vector(trap_kick)

    # HarmonicPotential instead of Tweezer
    trap_harm = Trap(fields=[HarmonicPotential(stiffness=(1e-6, 1e-6, 1e-6))])
    with pytest.raises(NotImplementedError, match='HarmonicPotential'):
        lf.free_space_params_vector(trap_harm)

    # PaulTrap (both unsupported field element AND simulated electrode noise)
    paul = PaulTrap.linear(
        V_rf=200.0, Ω_rf=20.0 * kHz, voltage_noise_psd=1e-14, noise_distances=1e-3
    )
    trap_paul = Trap(fields=[tw, paul], bead=Bead(r=60.1 * nm, charge=10))
    with pytest.raises(NotImplementedError, match='PaulTrap'):
        lf.free_space_params_vector(trap_paul)

    # override_Ω_dict with PaulTrap electrode noise (field_noise_modes)
    trap_override_paul_noise = Trap(
        fields=[paul],
        bead=Bead(r=60.1 * nm, charge=10),
        override_Ω_dict={'x': 100.0 * kHz, 'y': 100.0 * kHz, 'z': 30.0 * kHz},
    )
    with pytest.raises(NotImplementedError, match='field_noise_modes'):
        lf.free_space_params_vector(trap_override_paul_noise)

    # EddyCurrentDamping
    eddy = EddyCurrentDamping(
        source=LocalFieldExpansion(gradient=np.diag([100.0, 100.0, -200.0])),
        conductivity=1e5,
    )
    trap_eddy = Trap(fields=[tw, eddy], bead=Sphere(r=1.0 * μm))
    with pytest.raises(NotImplementedError, match='EddyCurrentDamping'):
        lf.free_space_params_vector(trap_eddy)


def test_ctypes_validation_rejects_bad_shapes_dtypes_and_contiguity():
    """All ctypes FFI entry points validate shapes, dtypes, and contiguity with ValueError."""
    # Cavity raw validation
    valid_cav = dict(
        delta=-450.0 * kHz,
        kappa=400.0 * kHz,
        theta_hom=0.25 * np.pi,
        noise_photons=0.0,
        omega_m=np.array([150.0, 140.0]) * kHz,
        gamma_m=np.array([1.0, 1.0]),
        g_light=np.array([-10.0, -10.0]) * kHz,
        phase=np.array([0.0, 0.5]),
        n_bath=np.array([1e7, 1e7]),
        g_mech=np.zeros((2, 2)),
        omega_grid=np.linspace(100.0, 200.0, 8) * kHz,
    )
    with pytest.raises(ValueError, match='gamma_m'):
        lf.cavity_spectra_raw(**{**valid_cav, 'gamma_m': np.array([1.0])})
    with pytest.raises(ValueError, match='g_mech'):
        lf.cavity_spectra_raw(**{**valid_cav, 'g_mech': np.zeros((2, 3))})
    with pytest.raises(ValueError, match='omega_grid'):
        lf.cavity_spectra_raw(**{**valid_cav, 'omega_grid': np.zeros((2, 4))})
    with pytest.raises(ValueError, match='omega_m'):
        lf.cavity_spectra_raw(**{**valid_cav, 'omega_m': np.array([])})
    with pytest.raises(ValueError, match='real-valued'):
        lf.cavity_spectra_raw(**{**valid_cav, 'g_light': np.array([1.0 + 2.0j, 3.0])})

    # Free-space low-level validation
    p_vec = lf.free_space_params_vector(_make_web_lab_trap())
    X0 = np.zeros(6)
    G = np.zeros((6, 4))
    G[3, 0] = G[4, 1] = G[5, 2] = 1.0
    S = np.ones(4) * 1e-36

    with pytest.raises(ValueError, match='X0'):
        lf.free_space_rk4(np.zeros(5), p_vec, G, S, 0.2 * μs, 4)
    with pytest.raises(ValueError, match='p_vec'):
        lf.free_space_rk4(X0, np.zeros(16), G, S, 0.2 * μs, 4)
    with pytest.raises(ValueError, match='G'):
        lf.free_space_heun(X0, p_vec, np.zeros((5, 4)), S, 0.2 * μs, 4)
    with pytest.raises(ValueError, match='S'):
        lf.free_space_heun(X0, p_vec, G, np.ones(3), 0.2 * μs, 4)
    with pytest.raises(ValueError, match='non-negative'):
        lf.free_space_rk4(X0, p_vec, G, -np.ones(4), 0.2 * μs, 4)
    with pytest.raises(ValueError, match='real-valued'):
        lf.free_space_rk4(X0.astype(np.complex128), p_vec, G, S, 0.2 * μs, 4)
    with pytest.raises(ValueError, match='dt'):
        lf.free_space_rk4(X0, p_vec, G, S, -1.0, 4)
    with pytest.raises(ValueError, match='num_steps'):
        lf.free_space_rk4(X0, p_vec, G, S, 0.2 * μs, -1)

    # BAOAB rejects position noise and wrong normals shape
    G_pos_noise = G.copy()
    G_pos_noise[0, 0] = 1.0
    with pytest.raises(ValueError, match='momenta'):
        lf.free_space_baoab(X0, p_vec, G_pos_noise, S, 0.2 * μs, 4)
    with pytest.raises(ValueError, match='normals'):
        lf.free_space_baoab(X0, p_vec, G, S, 0.2 * μs, 4, normals=np.zeros((4, 4)))

    # Direct _ptr contiguity and dtype check
    non_contig = np.zeros((4, 4), dtype=np.float64)[::2, ::2]
    assert not non_contig.flags['C_CONTIGUOUS']
    with pytest.raises(ValueError, match='C-contiguous'):
        lf._ptr(non_contig)
    with pytest.raises(ValueError, match='float64'):
        lf._ptr(np.zeros(4, dtype=np.float32))


@pytest.mark.parametrize('run, normals_per_step', [
    (lf.free_space_rk4, (4, 4)), (lf.free_space_heun, (4,)), (lf.free_space_baoab, (3,)),
])
@pytest.mark.parametrize('name', ['X0', 'p_vec', 'G', 'S', 'normals'])
@pytest.mark.parametrize('bad', [np.nan, np.inf])
def test_non_finite_numbers_are_refused(run, normals_per_step, name, bad):
    """A NaN (or inf) in the trap or in the state is an error, not a trajectory of NaN or a failure of LAPACK."""
    G = np.zeros((6, 4))
    G[3, 0] = G[4, 1] = G[5, 2] = G[3, 3] = G[4, 3] = 1.0
    arrays = dict(X0=np.zeros(6), p_vec=lf.free_space_params_vector(_make_web_lab_trap()), G=G, S=np.full(4, 1e-36),
                  normals=np.zeros((2, *normals_per_step)))
    arrays[name].flat[-1] = bad
    with pytest.raises(ValueError, match=f'{name} must be finite'):
        run(arrays['X0'], arrays['p_vec'], arrays['G'], arrays['S'], 0.2 * μs, 2, normals=arrays['normals'])


def test_non_finite_cavity_parameters_are_refused(monkeypatch):
    """NaN in a parameter of the cavity system is an error too: LAPACK's ZGEEV would end the process on it."""
    system = dict(delta=-1.0, kappa=2.0, theta_hom=0.1, noise_photons=0.0, omega_m=[1.0, 1.3], gamma_m=[1e-3, 1e-3],
                  g_light=[0.1, 0.1], phase=[0.0, 0.2], n_bath=[10.0, 10.0], g_mech=np.zeros((2, 2)), omega_grid=[1.0])
    for name, value in system.items():
        with pytest.raises(ValueError, match=f'{name}.* must be finite'):
            lf.cavity_spectra_raw(**{**system, name: value + np.nan * np.ones(np.shape(value))})

    mtrap = _make_web_lab_cavity()
    monkeypatch.setattr(type(mtrap.cavity), 'κ', np.nan)
    with pytest.raises(ValueError, match='κ.* must be finite'):
        lf.cavity_drift_eigenvalues(mtrap)


def test_lapack_failure_in_baoab_is_an_exception():
    """
    A noise covariance that LAPACK cannot diagonalise raises RuntimeError and leaves the Python process alive

    Finite numbers can cause it: here the growth exp(1000) of an anti-damped axis in one step overflows. It runs in a
    process of its own.
    """
    code = '''
import numpy as np, levisim_fortran as lf
p_vec = np.zeros(17)
p_vec[[0, 1, 4]] = 1.0, -1000.0, 1.0  # m, Γx and the switch to a harmonic trap
for noise in dict(seed=1), dict(normals=np.ones((2, 3))):
    try:
        lf.free_space_baoab(np.zeros(6), p_vec, np.eye(6)[:, 3:], np.ones(3), 1.0, 2, **noise)
    except RuntimeError as error:
        print(error)
'''
    result = subprocess.run([sys.executable, '-c', code], cwd=FORTRAN_PYTHON_DIR,
                            capture_output=True, text=True, timeout=60)
    assert result.stdout.count('LAPACK DSYEVD failed') == 2, result.stderr


def test_fortran_baoab_noise_has_the_exact_covariance():
    """
    The momentum noise of one step has the Ornstein-Uhlenbeck covariance D_ab (1 - exp(-(Γa + Γb) Δt))/(Γa + Γb) with
    D = G diag(S) Gᵀ, here for three different Γ and noise that correlates all axes
    """
    Γ, Δt = np.array([0.7, 1.9, 0.2]), 0.4
    G = np.zeros((6, 4))
    G[3:] = [[1.0, 0.0, 0.3, -0.5], [0.2, 1.0, 0.0, 0.8], [0.0, -0.4, 1.0, 0.6]]
    S = np.array([1.0, 0.5, 2.0, 0.7])
    p_vec = np.zeros(17)
    p_vec[:5] = 1.0, *Γ, 1.0  # a free particle with m = 1: a harmonic trap of zero frequency
    L = np.empty((3, 3))
    for k in range(3):
        L[:, k] = lf.free_space_baoab(np.zeros(6), p_vec, G, S, Δt, 1, normals=np.eye(3)[[k]])[1, 3:]
    rates = Γ[:, None] + Γ
    np.testing.assert_allclose(L @ L.T, (G[3:] * S) @ G[3:].T * (1.0 - np.exp(-rates * Δt)) / rates, rtol=1e-12)


def test_fortran_baoab_uhv_ou_precision_no_cancellation():
    """A-27: Fortran BAOAB compute_ou_coefficients uses expm1 and avoids cancellation at 2*Gamma*dt ~ 1e-8."""
    from levisim.physics.gas import Gas
    from levisim.simulation.integrators import _ou_coefficients

    trap = Trap(gas=Gas(P=1e-5 * mbar, T=300.0), β=0.0, Γ_fbx=0.0, Γ_fby=0.0, Γ_fbz=0.0)
    dt = 0.1 * μs
    gamma = np.array([trap.Γx, trap.Γy, trap.Γz], dtype=float)
    G = np.zeros((6, 3), dtype=float)
    G[3, 0] = G[4, 1] = G[5, 2] = 1.0
    S = np.full(3, float(trap.Sth), dtype=float)
    _, L_py = _ou_coefficients(gamma, G[3:, :], S, dt)

    p_vec = lf.free_space_params_vector(trap)
    X_zero = np.zeros(6)
    eye3 = np.eye(3)
    for col in range(3):
        X_ft = lf.free_space_baoab(X_zero, p_vec, G, S, dt, 1, normals=eye3[col:col + 1])
        # After 1 BAOAB step from 0: p_after_O = L @ z, final x = 0.5*dt*(p_after_O/m)
        p_ft = 2.0 * trap.bead.m * X_ft[1, :3] / dt
        assert np.allclose(p_ft, L_py[:, col], rtol=1e-12, atol=1e-35)
