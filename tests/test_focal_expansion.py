"""
The second-order expansion of the Richards-Wolf focal field (levisim.physics.focal_expansion)

It is checked against finite differences of FocussingOptics' full focal field, and for the
symmetry statements the two-tone trap model is built on: light is softer along its polarisation,
and two orthogonal polarisations interfere only in an x-y term equal to the anisotropy.
"""
import numpy as np
import pytest

from levisim.core.constants import π
from levisim.physics.focal_expansion import FocalExpansion, polarisation_matrix
from levisim.physics.focussing_optics import FocussingOptics


def _expansion(NA, apodisation='levisim'):
    reference = FocussingOptics(NA=NA)
    return FocalExpansion(FocussingOptics(NA=NA, w0=reference.w0 / reference.f0), apodisation=apodisation)


@pytest.mark.parametrize('NA', [0.5, 0.77, 0.9])
@pytest.mark.parametrize('ψ1, ψ2', [(0.0, 0.0), (π/2, π/2), (0.0, π/2), (π/4, π/4), (π/6, 2*π/3)])
def test_closed_forms_match_the_full_focal_field(NA, ψ1, ψ2):
    fe = _expansion(NA)
    analytic, numeric = fe.interference_hessian(ψ1, ψ2), fe.numerical_hessian(ψ1, ψ2)
    assert np.abs(analytic - numeric).max() < 2e-3 * np.abs(analytic).max()


@pytest.mark.parametrize('apodisation', ['levisim', 'novotny'])
@pytest.mark.parametrize('NA', [0.4, 0.6, 0.8, 0.95])
def test_the_focus_is_softer_along_the_polarisation(NA, apodisation):
    κ = _expansion(NA, apodisation).curvatures
    assert 0 < κ['par'] < κ['perp']
    assert 0 < κ['z'] < κ['par']


def test_orthogonal_polarisations_interfere_only_in_xy():
    fe = _expansion(0.77)
    H = fe.interference_hessian(0.0, π/2)
    assert np.allclose(np.diag(H), 0.0, atol=1e-15)
    assert np.allclose(H[:2, 2], 0.0) and np.allclose(H[2, :2], 0.0)
    # E^(x)·E^(y)* ≈ k²(κ_⊥ - κ_∥)·xy, whose Hessian has xy entry κ_⊥ - κ_∥
    assert H[0, 1] == pytest.approx(fe.anisotropy, rel=1e-12)
    assert fe.anisotropy > 0


def test_rotating_the_polarisation_rotates_the_trap():
    fe = _expansion(0.77)
    H0 = fe.intensity_hessian(0.0)[:2, :2]
    for ψ in (0.3, 1.1, 2.0):
        R = np.array([[np.cos(ψ), -np.sin(ψ)], [np.sin(ψ), np.cos(ψ)]])
        assert np.allclose(fe.intensity_hessian(ψ)[:2, :2], R @ H0 @ R.T, atol=1e-14)


def test_polarisation_matrix():
    assert np.allclose(polarisation_matrix(0.0), np.diag([-1.0, 1.0]))
    assert np.allclose(polarisation_matrix(π/2), [[0.0, -1.0], [-1.0, 0.0]])


def test_apodisation_matches_novotny_hecht():
    fo = FocussingOptics()
    assert fo._fw(fo.θ_max) == pytest.approx(np.exp(-1 / fo.f0**2))
    assert fo._fw(0.0) == pytest.approx(1.0)
    # levisim and novotny apodisations in FocalExpansion now agree
    fe_lev = _expansion(0.77, 'levisim')
    fe_nov = _expansion(0.77, 'novotny')
    assert fe_lev.curvatures == pytest.approx(fe_nov.curvatures)


def test_forces_use_particle_or_polarisability():
    from levisim.core.units import nm
    from levisim.physics.bead import Bead

    fo = FocussingOptics()
    small = Bead(r=50 * nm)
    big = Bead(r=100 * nm)
    I = np.array([1.0, 2.0, 4.0])

    # Volume (and α) scales as r³ (8×), radiation-reaction Im(α_eff) scales as r⁶ (64×)
    f_grad_small = fo.F_gradient(I, particle=small)
    f_grad_big = fo.F_gradient(I, particle=big)
    assert np.allclose(f_grad_big, 8 * f_grad_small, rtol=1e-3)

    f_scat_small = fo.F_scattering(1.0, particle=small)
    f_scat_big = fo.F_scattering(1.0, particle=big)
    assert f_scat_big == pytest.approx(64 * f_scat_small, rel=1e-2)

    # Explicit complex α_eff (with medium-index radiative reaction k³ / (6π ε0 n²), #138) matches passing particle
    α_eff = small.α / (1 - 1j * (fo.k**3 / (6 * π * 8.8541878128e-12 * fo.n**2)) * small.α)
    assert np.allclose(fo.F_gradient(I, α=α_eff), f_grad_small, rtol=1e-6)
    assert fo.F_scattering(1.0, α=α_eff) == pytest.approx(f_scat_small, rel=1e-6)

    with pytest.raises(ValueError):
        fo.F_gradient(I, α=α_eff, particle=small)


def test_focussing_optics_intensity_poynting_forces_and_cache_invalidation():
    """#84, #103: cycle-averaged _I_focus with n, _S_focus signature, F_gradient spacing, real α in F_scattering, cache."""
    from levisim.core.constants import c, ε0
    from levisim.core.units import nm
    from levisim.physics.bead import Bead

    fo = FocussingOptics(n=1.33, NA=0.77)
    # _S_focus works for scalar and array inputs and returns shape (..., 3)
    S0 = fo.S_focus(0.0, 0.0, 0.0, 0.0)
    assert S0.shape == (3,)
    assert S0[2] > 0 and abs(S0[0]) < 1e-12 * S0[2] and abs(S0[1]) < 1e-12 * S0[2]
    xs = np.array([0.0, 100 * nm])
    S_arr = fo.S_focus(xs, 0.0, 0.0, 0.0)
    assert S_arr.shape == (2, 3)

    # _I_focus is time-averaged 0.5 * n * ε0 * c * |E0|², independent of t, and matches S_z at focus
    I_t0 = fo.I_focus(0.0, 0.0, 0.0, 0.0)
    I_tquarter = fo.I_focus(0.0, 0.0, 0.0, fo.T / 4)
    assert I_t0 == pytest.approx(I_tquarter, rel=1e-14)
    assert I_t0 == pytest.approx(S0[2], rel=1e-12)
    E0_mag_sq = sum(abs(fo._E0_focus(comp, 0.0, 0.0, 0.0))**2 for comp in ('x', 'y', 'z'))
    assert I_t0 == pytest.approx(0.5 * fo.n * ε0 * c * E0_mag_sq, rel=1e-12)

    # F_gradient with explicit grid spacing dx gives exact magnitude and sign
    bead = Bead(r=50 * nm)
    dx = 10 * nm
    x_grid = np.arange(5) * dx
    slope = -3.5e15  # W/m³
    I_ramp = 1e12 + slope * x_grid
    # Medium-index radiative reaction uses ε_m = ε0 n² (#138)
    α_eff = bead.α / (1 - 1j * (fo.k**3 / (6 * π * ε0 * fo.n**2)) * bead.α)
    expected_f = (np.real(α_eff) / (2 * fo.n * ε0 * c)) * slope
    f_grad = fo.F_gradient(I_ramp, dx, particle=bead)
    assert np.allclose(f_grad, expected_f, rtol=1e-12)
    assert np.all(f_grad < 0)

    # F_scattering with real static α applies radiation reaction instead of using Re(α) as Im(α)
    f_scat_real = fo.F_scattering(1.0, α=float(bead.α))
    f_scat_particle = fo.F_scattering(1.0, particle=bead)
    assert f_scat_real == pytest.approx(f_scat_particle, rel=1e-12)
    assert fo.F_scattering(1.0, α=α_eff) == pytest.approx(f_scat_particle, rel=1e-12)

    # Cache invalidation on attribute mutation (#103)
    k_before = fo.k
    E0_before = fo.E0
    fo.λ = fo.λ / 2
    assert fo.k == pytest.approx(2 * k_before, rel=1e-14)
    fo.Power = 4 * fo.Power
    assert fo.E0 == pytest.approx(2 * E0_before, rel=1e-14)


def test_focussing_optics_scattering_force_linearity_and_wavenumber():
    """F_scattering is linear in intensity and increases at shorter wavelengths (larger k)."""
    optics = FocussingOptics()
    f1 = optics.F_scattering(S=1.0)
    assert np.isfinite(f1)
    assert optics.F_scattering(S=2.0) == pytest.approx(2 * f1)
    red = FocussingOptics(λ=1550e-9)
    green = FocussingOptics(λ=532e-9)
    assert green.k > red.k and green.F_scattering(S=1.0) > red.F_scattering(S=1.0)
