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
    assert dft.normalized_intensity(dft.w0, 0.0) == pytest.approx(2.0 * np.exp(-2.0), rel=1e-12)
    # Axial intensity peaks at z = +/- zR with value 0.5
    assert dft.normalized_intensity(0.0, dft.zR) == pytest.approx(0.5, rel=1e-12)
    assert dft.normalized_intensity(0.0, -dft.zR) == pytest.approx(0.5, rel=1e-12)

    # Pure Gaussian (gauss_weight=1) has normalized peak 1 at origin
    gauss = DarkFocusTweezer(gauss_weight=1.0)
    assert gauss.normalized_intensity(0.0, 0.0) == pytest.approx(1.0, rel=1e-12)

    # Pure LG01 (gauss_weight=0) has bright central peak 1 at origin
    lg01 = DarkFocusTweezer(gauss_weight=0.0)
    assert lg01.normalized_intensity(0.0, 0.0) == pytest.approx(1.0, rel=1e-12)


def test_quartic_expansion_and_rayleigh_limit():
    # In the Rayleigh limit (mie_overlap=False), potential matches Eq. (1) and Eq. (2)
    dft = DarkFocusTweezer(Power=18 * mW, λ=780 * nm, NA=0.46, n_medium=1.53, mie_overlap=False)
    small_bead = Bead(r=30 * nm, λ=780 * nm, εr=1.45 ** 2)

    m = 1.45 / 1.53
    alpha = (m ** 2 - 1.0) / (m ** 2 + 2.0)
    rho = 1e-8
    z = 2e-8
    V_eq1 = -(2.0 * π * dft.n_medium * (30 * nm) ** 3 / c) * alpha * dft.intensity(rho, z)
    assert dft.potential([rho, 0.0, z], small_bead) == pytest.approx(V_eq1, rel=1e-12)

    kz, krz, kr = dft.quartic_coefficients(small_bead)
    V_eq2 = 0.5 * kz * z ** 2 - krz * (rho ** 2) * (z ** 2) + 0.25 * kr * rho ** 4
    assert dft.potential([rho, 0.0, z], small_bead) == pytest.approx(V_eq2, rel=1e-3)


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
