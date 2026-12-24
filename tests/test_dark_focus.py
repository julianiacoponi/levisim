"""Unit tests for ``levisim.physics.DarkFocusTweezer`` (Almeida et al., PRL 2023)."""

import numpy as np
import pytest

import levisim
from levisim.core.constants import c, π
from levisim.core.units import degrees, mW, nm
from levisim.physics import Bead, DarkFocusTweezer, ForceElement, Trap


def test_dark_focus_exported_at_top_level():
    assert levisim.DarkFocusTweezer is DarkFocusTweezer
    dft, _ = DarkFocusTweezer.almeida2023_preset()
    assert isinstance(dft, ForceElement)
    assert dft.is_conservative is True


@pytest.mark.parametrize('phase_deg', [180.0, 150.0, 90.0])
@pytest.mark.parametrize(
    'r',
    [
        np.array([1.2e-7, -0.8e-7, 2.5e-7]),
        np.array([3.5e-7, 2.1e-7, -6.0e-7]),
        np.array([0.0, 0.0, 4.0e-7]),
        np.array([2.5e-7, 0.0, 0.0]),
    ],
)
def test_analytical_force_matches_negative_gradient_of_potential(phase_deg, r):
    """Exact analytical F = -∇V matches central finite differences of potential(r, bead)."""
    dft = DarkFocusTweezer(Power=18 * mW, λ=780 * nm, NA=0.46, n_medium=1.53, θ=phase_deg * degrees)
    bead = Bead(r=575 * nm, λ=780 * nm, εr=1.45 ** 2)

    F_ana = dft.force(r, 0.0, bead)
    h = 1e-10
    F_fd = np.zeros(3)
    for i in range(3):
        dr = np.zeros(3)
        dr[i] = h
        F_fd[i] = -(dft.potential(r + dr, bead) - dft.potential(r - dr, bead)) / (2.0 * h)

    assert np.allclose(F_ana, F_fd, rtol=1e-6, atol=1e-22)


def test_dark_focus_beam_geometry_and_bottle_peaks():
    dft, bead = DarkFocusTweezer.almeida2023_preset()
    # Dark focus at the origin
    assert dft.normalized_intensity(0.0, 0.0) == pytest.approx(0.0, abs=1e-15)
    assert dft.potential([0.0, 0.0, 0.0], bead) == pytest.approx(0.0, abs=1e-30)

    # Radial intensity peak at rho = w0 with value 2 e^-2
    assert dft.normalized_intensity(dft.w0, 0.0) == pytest.approx(2.0 * np.exp(-2.0), rel=1e-12, abs=0)
    # Axial intensity peaks at z = +/- zR with value 0.5
    assert dft.normalized_intensity(0.0, dft.zR) == pytest.approx(0.5, rel=1e-12, abs=0)
    assert dft.normalized_intensity(0.0, -dft.zR) == pytest.approx(0.5, rel=1e-12, abs=0)

    # Pure Gaussian (gauss_weight=1) has normalized peak 1 at origin
    gauss = DarkFocusTweezer(gauss_weight=1.0)
    assert gauss.normalized_intensity(0.0, 0.0) == pytest.approx(1.0, rel=1e-12, abs=0)

    # Pure LG01 (gauss_weight=0) has bright central peak 1 at origin
    lg01 = DarkFocusTweezer(gauss_weight=0.0)
    assert lg01.normalized_intensity(0.0, 0.0) == pytest.approx(1.0, rel=1e-12, abs=0)


def test_quartic_expansion_and_rayleigh_limit():
    # In the Rayleigh limit (mie_overlap=False), potential matches Eq. (1) and Eq. (2)
    dft = DarkFocusTweezer(Power=18 * mW, λ=780 * nm, NA=0.46, n_medium=1.53, mie_overlap=False)
    small_bead = Bead(r=30 * nm, λ=780 * nm, εr=1.45 ** 2)

    m = 1.45 / 1.53
    alpha = (m ** 2 - 1.0) / (m ** 2 + 2.0)
    rho = 1e-8
    z = 2e-8
    V_eq1 = -(2.0 * π * dft.n_medium * (30 * nm) ** 3 / c) * alpha * dft.intensity(rho, z)
    assert dft.potential([rho, 0.0, z], small_bead) == pytest.approx(V_eq1, rel=1e-12, abs=0)

    kz, krz, kr = dft.quartic_coefficients(small_bead)
    V_eq2 = 0.5 * kz * z ** 2 - krz * (rho ** 2) * (z ** 2) + 0.25 * kr * rho ** 4
    assert dft.potential([rho, 0.0, z], small_bead) == pytest.approx(V_eq2, rel=1e-3, abs=0)


def test_dark_focus_works_inside_trap():
    """DarkFocusTweezer integrates as a ForceElement inside Trap."""
    dft, bead = DarkFocusTweezer.almeida2023_preset()
    trap = Trap(fields=[dft], bead=bead)

    # Restoring force at small axial displacement z > 0 points in -z
    F_z = trap.static_force([0.0, 0.0, 1e-7])
    assert F_z[2] < 0.0
    assert F_z[0] == pytest.approx(0.0, abs=1e-25)

    # Axial stiffness at origin equals kz from Eq. (2); radial linear stiffness is ~0 (purely quartic!)
    K = dft.stiffness([0.0, 0.0, 0.0], bead)
    kz, _, _ = dft.quartic_coefficients(bead)
    assert K[2, 2] == pytest.approx(kz, rel=1e-4)
    assert abs(K[0, 0]) < 1e-4 * kz
    assert abs(K[1, 1]) < 1e-4 * kz


def test_dark_focus_validation():
    with pytest.raises(ValueError):
        DarkFocusTweezer(Power=-1.0)
    with pytest.raises(ValueError):
        DarkFocusTweezer(NA=0.0)
    with pytest.raises(ValueError):
        DarkFocusTweezer(n_medium=0.9)
    with pytest.raises(ValueError):
        DarkFocusTweezer(gauss_weight=1.5)
    with pytest.raises(ValueError):
        DarkFocusTweezer(λ=780 * nm, wavelength=780 * nm)


def test_dark_focus_analyze_off_center_and_reflection_symmetry():
    """analyze() finds off-center 2D minima, preserves θ <-> 2π - θ symmetry, and centers z variance."""
    _, bead = DarkFocusTweezer.almeida2023_preset()

    # Exact θ <-> 2π - θ reflection symmetry for detuned phase (175° vs 185°, 150° vs 210°)
    for deg in (175.0, 150.0):
        d_lo = DarkFocusTweezer(Power=18 * mW, λ=780 * nm, NA=0.46, n_medium=1.53, θ=deg * degrees, gauss_weight=0.5)
        d_hi = DarkFocusTweezer(
            Power=18 * mW, λ=780 * nm, NA=0.46, n_medium=1.53, θ=(360.0 - deg) * degrees, gauss_weight=0.5,
        )
        r_lo = d_lo.analyze(bead)
        r_hi = d_hi.analyze(bead)
        assert r_lo['trapped'] is True and r_hi['trapped'] is True
        assert r_lo['barrier_rho_kT'] > 50.0 and r_lo['barrier_z_kT'] > 50.0
        for key in ('barrier_rho_kT', 'barrier_z_kT', 'trap_depth_kT', 'x_rms', 'z_rms', 'fc_x_Hz', 'fc_z_Hz', 'kurtosis_x'):
            assert r_lo[key] == pytest.approx(r_hi[key], rel=1e-12, abs=1e-15), (deg, key)

    # Axial variance subtracts <z>²: at θ = 150° the dark core is displaced to |z_eq| ≈ 0.48 μm
    d_150 = DarkFocusTweezer(Power=18 * mW, λ=780 * nm, NA=0.46, n_medium=1.53, θ=150.0 * degrees, gauss_weight=0.5)
    r_150 = d_150.analyze(bead)
    z_eq_theory = abs(d_150.zR * np.tan((d_150.θ - π) / 2.0))
    assert r_150['z_rms'] < 0.5 * z_eq_theory

    # Off-axis ring minimum at gauss_weight = 0.40 is deeply trapped
    d_ring = DarkFocusTweezer(Power=18 * mW, λ=780 * nm, NA=0.46, n_medium=1.53, θ=π, gauss_weight=0.40)
    r_ring = d_ring.analyze(bead)
    assert r_ring['trapped'] is True
    assert r_ring['barrier_rho_kT'] > 50.0 and r_ring['barrier_z_kT'] > 50.0

    # Pure LG01 (gauss_weight=0) and pure Gaussian (gauss_weight=1) have no enclosed dark bottle
    for gw in (0.0, 1.0):
        d_open = DarkFocusTweezer(Power=18 * mW, λ=780 * nm, NA=0.46, n_medium=1.53, θ=π, gauss_weight=gw)
        assert d_open.analyze(bead)['trapped'] is False
