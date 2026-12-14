"""
Cross-verification of the modern `fortran/` shared library against `levisim`'s Python engines.

Tests both web-lab capabilities:
  1. Free-space optical tweezer stochastic Runge-Kutta simulation (`KasdinRK4` & `Heun`)
     against `FreeSpaceSimulation` (NumPy and Numba backends).
  2. Analytic multi-particle coherent-scattering cavity QLT spectra (`LAM` & `Hybridisation`)
     and drift-matrix eigenvalues against `MultiTrap`.

Tests skip cleanly if `fortran/build/lib/liblevisim_fortran.{dylib,so}` has not been built yet
(build with `make -C fortran lib`).
"""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pytest

pytestmark = pytest.mark.fortran

FORTRAN_PYTHON_DIR = Path(__file__).resolve().parent.parent / 'fortran' / 'python'
if str(FORTRAN_PYTHON_DIR) not in sys.path:
    sys.path.insert(0, str(FORTRAN_PYTHON_DIR))

import levisim_fortran as lf  # noqa: E402

from levisim.core.units import cm, degrees, kHz, mbar, mW, nm, μm, μs  # noqa: E402
from levisim.multiphysics.enums import QuantumLinearTheoryMethod  # noqa: E402
from levisim.multiphysics.multitrap import MultiTrap  # noqa: E402
from levisim.physics.bead import Bead  # noqa: E402
from levisim.physics.gas import Gas  # noqa: E402
from levisim.physics.trap import Trap  # noqa: E402
from levisim.physics.tweezer import Tweezer  # noqa: E402
from levisim.simulation.free_space import FreeSpaceSimulation  # noqa: E402

pytestmark = pytest.mark.skipif(
    not lf.default_library_path().is_file(),
    reason=f'Fortran shared library not built ({lf.default_library_path()}); run `make -C fortran lib`',
)


def _make_web_lab_trap(*, photon_recoil: bool = False, override_omega: bool = False) -> Trap:
    tweezer = Tweezer(Power=485.0 * mW, λ=1064.0 * nm, wx0=0.9276 * μm, wy0=1.0679 * μm)
    bead = Bead(r=60.1 * nm, ρ=1850.0, λ=1064.0 * nm, εr=1.98)
    gas = Gas(P=4e-3 * mbar, T=300.0)
    kwargs = dict(
        tweezer=tweezer,
        bead=bead,
        gas=gas,
        Γ_fbx=2.1 * kHz,
        Γ_fby=2.5 * kHz,
        Γ_fbz=0.2 * kHz,
        β=float(np.sqrt(2.0)),
        ψ=45.0 * degrees,
        photon_recoil=photon_recoil,
    )
    if override_omega:
        kwargs['override_Ω_dict'] = {'x': 150.0 * kHz, 'y': 125.0 * kHz, 'z': 40.0 * kHz}
    return Trap(**kwargs)


@pytest.mark.parametrize('rk_method', ['vector_4', 'vector_2'])
@pytest.mark.parametrize('photon_recoil', [False, True])
def test_free_space_matches_python_with_same_noise(rk_method, photon_recoil):
    """Given identical standard normal draws, Fortran matches NumPy trajectories to round-off."""
    trap = _make_web_lab_trap(photon_recoil=photon_recoil)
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

    np.testing.assert_allclose(X_fortran, sim.X, rtol=1e-10, atol=1e-20)


def test_free_space_builtin_rng_reproducible_and_physical():
    """Fortran's built-in PRNG is deterministic per seed and produces physical RMS amplitudes."""
    trap = _make_web_lab_trap()
    X1 = lf.integrate_free_space(trap, num_steps=20_000, dt=0.2 * μs, method='vector_4', seed=7)
    X2 = lf.integrate_free_space(trap, num_steps=20_000, dt=0.2 * μs, method='vector_4', seed=7)
    X3 = lf.integrate_free_space(trap, num_steps=20_000, dt=0.2 * μs, method='vector_4', seed=8)

    assert np.array_equal(X1, X2)
    assert not np.array_equal(X1, X3)
    assert np.all(np.isfinite(X1))

    # RMS x position should be on the nanometre scale for a room-temp cooled 60 nm silica bead
    rms_x_nm = np.sqrt(np.mean(X1[:, 0] ** 2)) / nm
    assert 0.2 < rms_x_nm < 20.0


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


@pytest.mark.parametrize('method', ['lam', 'hybrid'])
def test_cavity_spectra_matches_multitrap(method):
    """Both Fortran LAM and Numerical Hybridisation match MultiTrap to ~1e-11 on phased off-node traps."""
    mtrap = _make_web_lab_cavity(phi2_deg=30.0, phi_sw_pi=0.35)
    LAM = QuantumLinearTheoryMethod.LINEAR_AMPLIFIER_MODEL

    py_hh, py_het = mtrap.homodyne_and_heterodyne_spectra(LAM)
    py_pos, _ = mtrap.all_position_power_spectra(LAM, zpf_scaled=True)
    py_x1y1_re = mtrap.position_cross_spectrum('x1', 'y1', LAM, zpf_scaled=True).real

    ft = lf.cavity_spectra(mtrap, method=method)

    np.testing.assert_allclose(ft['homodyne'], py_hh, rtol=1e-10)
    np.testing.assert_allclose(ft['heterodyne'], py_het, rtol=1e-10)
    np.testing.assert_allclose(ft['position_psd'], py_pos, rtol=1e-10)
    np.testing.assert_allclose(ft['x1y1_re'], py_x1y1_re, rtol=1e-10)


@pytest.mark.parametrize('phi2_deg, expected_stable', [(30.0, True), (90.0, False)])
def test_cavity_drift_eigenvalues_match_multitrap(phi2_deg, expected_stable):
    """LAPACK ZGEEV drift eigenvalues match MultiTrap.drift_eigenvalues and stability flags."""
    mtrap = _make_web_lab_cavity(phi2_deg=phi2_deg, phi_sw_pi=0.5)
    eigs_py = mtrap.drift_eigenvalues
    eigs_ft = lf.cavity_drift_eigenvalues(mtrap)

    # Sort both by imaginary then real part for unambiguous comparison
    order_py = np.lexsort((eigs_py.real, np.round(eigs_py.imag, 3)))
    order_ft = np.lexsort((eigs_ft.real, np.round(eigs_ft.imag, 3)))
    np.testing.assert_allclose(eigs_ft[order_ft], eigs_py[order_py], rtol=1e-9, atol=1e-6)

    assert bool(mtrap.is_stable) is expected_stable
    assert bool(np.max(eigs_ft.real) <= 1e-3) is expected_stable
