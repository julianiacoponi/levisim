"""
The second-order expansion of the Richards-Wolf focal field (levisim.physics.focal_expansion)

It is checked against finite differences of FocussingOptics' full focal field, and for the
symmetry statements the two-tone trap model is built on: light is softer along its polarisation,
and two orthogonal polarisations interfere only in an x-y term equal to the anisotropy.
"""
import re

import numpy as np
import pytest
from scipy.integrate import quad

from levisim.core.constants import c, ε0, π
from levisim.core.units import nm, μm
from levisim.physics.focal_expansion import FocalExpansion, polarisation_matrix
from levisim.physics.focussing_optics import FocussingOptics


def _mean_cosine(fo):
    """⟨cosθ⟩ = a1/a0 at the focus, a_m = ∫ f_w √cosθ sinθ (1 + cosθ) cos^m θ dθ: ∂_z E = ik ⟨cosθ⟩ E there"""
    a0, a1 = (quad(lambda θ: fo._fw(θ) * np.sqrt(np.cos(θ)) * np.sin(θ) * (1 + np.cos(θ)) * np.cos(θ)**m, 0, fo.θ_max,
                   epsabs=0, epsrel=1e-12)[0] for m in (0, 1))
    return a1 / a0


def _expansion(NA, apodisation='levisim'):
    reference = FocussingOptics(NA=NA)
    return FocalExpansion(FocussingOptics(NA=NA, w0=reference.w0 / reference.f0), apodisation=apodisation)


@pytest.mark.parametrize('NA', [0.5, 0.77, 0.9])
@pytest.mark.parametrize('ψ1, ψ2', [(0.0, 0.0), (π/2, π/2), (0.0, π/2), (π/4, π/4), (π/6, 2*π/3)])
def test_closed_forms_match_the_full_focal_field(NA, ψ1, ψ2):
    fe = _expansion(NA)
    analytic, numeric = fe.interference_hessian(ψ1, ψ2), fe.numerical_hessian(ψ1, ψ2)
    assert np.abs(analytic - numeric).max() < 5e-4 * np.abs(analytic).max()      # the step of the differences gives 2e-4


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
    assert H[0, 1] == pytest.approx(fe.anisotropy, rel=1e-12, abs=0)
    assert fe.anisotropy > 0


def test_rotating_the_polarisation_rotates_the_trap():
    fe = _expansion(0.77)
    H0 = fe.intensity_hessian(0.0)[:2, :2]
    for ψ in (0.3, 1.1, 2.0):
        R = np.array([[np.cos(ψ), -np.sin(ψ)], [np.sin(ψ), np.cos(ψ)]])
        assert np.allclose(fe.intensity_hessian(ψ)[:2, :2], R @ H0 @ R.T, atol=1e-14)


def test_frequency_ratios_are_the_square_roots_of_the_intensity_curvatures():
    """In a harmonic trap Ω² is proportional to the curvature of the intensity: Ω_⊥/Ω_∥ = 1.182 at NA 0.8"""
    fe = _expansion(0.8)
    along, across, axial = np.diag(fe.numerical_hessian(0.0, 0.0, step=0.005))      # polarised along x
    assert fe.frequency_ratios['perp/par'] == pytest.approx(np.sqrt(across / along), rel=1e-4)
    assert fe.frequency_ratios['perp/z'] == pytest.approx(np.sqrt(across / axial), rel=1e-4)
    assert fe.frequency_ratios['perp/par'] == pytest.approx(1.182, rel=1e-3)


def test_power_through_the_focal_plane_is_the_power_that_passes_the_aperture():
    """
    ∫ S_z dA over the focal plane = P (1 - exp(-2a²/w0²)) for a beam of waist w0 cut by an aperture of radius a: the
    absolute scale of the focal field, which cancels in every comparison of the field with itself
    """
    NA = 0.5
    aperture = FocussingOptics(NA=NA).aperture_radius
    fo = FocussingOptics(NA=NA, w0=0.4 * aperture)
    x, w = np.polynomial.legendre.leggauss(120)
    ρ, w = (x + 1) * 7*μm, w * 7*μm
    ρρ, φφ = np.meshgrid(ρ, [0.2, 0.2 + π/2], indexing='ij')                    # the mean over φ is that of φ and φ + 90°
    S_z = fo.S_focus(ρρ * np.cos(φφ), ρρ * np.sin(φφ), 0.0, 0.0)[..., 2]
    transmitted = fo.Power * (1 - np.exp(-2 * aperture**2 / fo.w0**2))
    assert np.sum(2*π * ρ * w * S_z.mean(axis=1)) == pytest.approx(transmitted, rel=1e-5)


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
    from levisim.physics.bead import Bead

    fo = FocussingOptics()
    small = Bead(r=50 * nm)
    big = Bead(r=100 * nm)
    I = np.array([1.0, 2.0, 4.0])

    # Volume (and α) scales as r³ (8×), radiation-reaction Im(α_eff) scales as r⁶ (64×); the radiation reaction
    # also lowers Re(α_eff) and Im(α_eff) of the larger sphere, by 1.1e-3
    f_grad_small = fo.F_gradient(I, particle=small)
    f_grad_big = fo.F_gradient(I, particle=big)
    assert np.allclose(f_grad_big, 8 * f_grad_small, rtol=1.2e-3, atol=0)

    r = (0.2 * μm, -0.1 * μm, 0.3 * μm)
    f_scat_small = fo.F_scattering(*r, particle=small)
    f_scat_big = fo.F_scattering(*r, particle=big)
    assert np.allclose(f_scat_big, 64 * f_scat_small, rtol=1.2e-3, atol=0)

    # Explicit complex α_eff (with medium Clausius-Mossotti and radiative reaction k³ / (6π ε0 ε_m)) matches passing particle
    ε0_val = 8.8541878128e-12
    α_med = 3 * small.V * ε0_val * fo.εr * (small.εr - fo.εr) / (small.εr + 2 * fo.εr)
    α_eff = α_med / (1 - 1j * (fo.k**3 / (6 * π * ε0_val * fo.εr)) * α_med)
    assert np.allclose(fo.F_gradient(I, α=α_eff), f_grad_small, rtol=1e-6, atol=0.0)
    assert np.allclose(fo.F_scattering(*r, α=α_eff), f_scat_small, rtol=1e-6, atol=0.0)

    with pytest.raises(ValueError):
        fo.F_gradient(I, α=α_eff, particle=small)
    with pytest.raises(ValueError):
        fo.F_scattering(*r, α=α_eff, particle=small)


def test_focussing_optics_intensity_poynting_forces_and_cache_invalidation():
    """#84, #103: cycle-averaged _I_focus with n, _S_focus signature, F_gradient spacing, real α in F_scattering, cache."""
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
    # Medium-index polarisability and radiative reaction use ε_m = ε0 ε_r
    α_med = 3 * bead.V * ε0 * fo.εr * (bead.εr - fo.εr) / (bead.εr + 2 * fo.εr)
    α_eff = α_med / (1 - 1j * (fo.k**3 / (6 * π * ε0 * fo.εr)) * α_med)
    expected_f = (np.real(α_eff) / (2 * fo.n * ε0 * c)) * slope
    f_grad = fo.F_gradient(I_ramp, dx, particle=bead)
    assert np.allclose(f_grad, expected_f, rtol=1e-12, atol=0.0)
    assert np.all(f_grad < 0)

    # F_scattering with real static α_med applies radiation reaction instead of using Re(α) as Im(α)
    r = (0.2 * μm, -0.1 * μm, 0.3 * μm)
    f_scat_real = fo.F_scattering(*r, α=float(α_med))
    f_scat_particle = fo.F_scattering(*r, particle=bead)
    assert np.allclose(f_scat_real, f_scat_particle, rtol=1e-12, atol=0.0)
    assert np.allclose(fo.F_scattering(*r, α=α_eff), f_scat_particle, rtol=1e-12, atol=0.0)

    # Cache invalidation on attribute mutation (#103)
    k_before = fo.k
    E0_before = fo.E0
    fo.λ = fo.λ / 2
    assert fo.k == pytest.approx(2 * k_before, rel=1e-14)
    fo.Power = 4 * fo.Power
    assert fo.E0 == pytest.approx(2 * E0_before, rel=1e-14)


def test_focussing_optics_scattering_force_linearity_and_wavenumber():
    """F_scattering is linear in the power and increases at shorter wavelengths (larger k)."""
    f1, f2 = (FocussingOptics(Power=P).F_scattering(0, 0, 0)[2] for P in (0.5, 1.0))
    assert np.isfinite(f1)
    assert f2 == pytest.approx(2 * f1, rel=1e-12, abs=0)
    red = FocussingOptics(λ=1550e-9)
    green = FocussingOptics(λ=532e-9)
    assert green.k > red.k and green.F_scattering(0, 0, 0)[2] > red.F_scattering(0, 0, 0)[2]


def test_focussing_optics_medium_permittivity_and_permeability():
    """FocussingOptics uses surrounding medium permittivity ε_m = n² / μ_r in α_eff and F_scattering."""
    from levisim.core.units import mm, mW
    from levisim.physics.bead import Bead

    # Silica in water (n_m = 1.33): reduced contrast vs vacuum
    b_sio2 = Bead(r=60 * nm, λ=1064 * nm, εr=1.45**2)
    fo_w = FocussingOptics(Power=100 * mW, λ=1064 * nm, w0=5 * mm, NA=0.77, n=1.33, μr=1.0)
    α_w = fo_w._resolve_polarisability(particle=b_sio2)
    α0_w = 3 * b_sio2.V * ε0 * fo_w.εr * (b_sio2.εr - fo_w.εr) / (b_sio2.εr + 2 * fo_w.εr)
    α_w_true = α0_w / (1 - 1j * (fo_w.k**3 / (6 * π * ε0 * fo_w.εr)) * α0_w)
    assert α_w == pytest.approx(α_w_true, rel=1e-14, abs=0.0)

    # Silica in clove oil (n_m = 1.53 > n_p = 1.45): negative Re(α) (repulsive gradient force)
    b_oil = Bead(r=60 * nm, λ=780 * nm, εr=1.45**2)
    fo_oil = FocussingOptics(Power=100 * mW, λ=780 * nm, w0=5 * mm, NA=0.77, n=1.53, μr=1.0)
    α_oil = fo_oil._resolve_polarisability(particle=b_oil)
    assert np.real(α_oil) < 0.0
    assert np.imag(α_oil) > 0.0

    # Magnetic medium (n = 1.5, μ_r = 2.0): ε_m = n² / μ_r enters both rr_factor and σ_ext
    fo_mu = FocussingOptics(Power=100 * mW, λ=1064 * nm, w0=5 * mm, NA=0.77, n=1.5, μr=2.0)
    α_real = 1e-32
    α_eff_mu = α_real / (1 - 1j * (fo_mu.k**3 / (6 * π * ε0 * fo_mu.εr)) * α_real)
    σ_ext_true = fo_mu.k * np.imag(α_eff_mu) / (ε0 * fo_mu.εr)
    F_code = fo_mu.F_scattering(0, 0, 0, α=α_real)
    S_z = fo_mu.S_focus(0, 0, 0)[2]
    assert F_code[2] == pytest.approx((fo_mu.n * σ_ext_true / c) * S_z * _mean_cosine(fo_mu), rel=1e-12, abs=0.0)


@pytest.mark.parametrize('NA', [0.3, 0.5, 0.77, 0.9])
def test_scattering_force_at_the_focus_is_the_momentum_of_its_plane_waves(NA):
    """
    Each plane wave of the focus carries n ħk cosθ along the axis, so F_z = ½ k ⟨cosθ⟩ Im(α_eff)|E|²
    (62.4 fN for a silica sphere of 70 nm at the default NA = 0.77 and 500 mW), below n σ_ext S_z/c
    """
    from levisim.physics import Sphere

    fo = FocussingOptics(NA=NA)
    sphere = Sphere(r=70 * nm)
    α = 4*π*ε0*fo.n**2 * sphere.r**3 * (sphere.εr - fo.n**2) / (sphere.εr + 2 * fo.n**2)
    Im_α = np.imag(α / (1 - 1j * fo.k**3 * α / (6*π*ε0*fo.n**2)))
    E = fo.E0_focus('x', 0, 0, 0)
    expected = 0.5 * fo.k * _mean_cosine(fo) * Im_α * abs(E)**2
    assert fo.F_scattering(0, 0, 0, particle=sphere) == pytest.approx([0, 0, expected], rel=1e-10, abs=1e-12 * expected)
    if NA == 0.77:
        assert expected == pytest.approx(62.396e-15, rel=1e-5, abs=0)


@pytest.mark.parametrize('r', [(0.21*μm, -0.13*μm, 0.4*μm), (-0.35*μm, 0.35*μm, -0.8*μm), (0.0, 0.3*μm, 0.1*μm)])
def test_scattering_force_is_the_part_of_the_dipole_force_that_has_no_potential(r):
    """
    ½ Re(p_j* ∂_i E_j) with p = α E, minus the gradient of ¼ E†(Re α)E, for a tensor α and with every
    derivative taken by differences of the field (a stencil of fourth order)
    """
    fo = FocussingOptics()
    α = 1e-32 * np.array([[4.0 + 0.9j, 1.2, -0.7], [1.2, 2.5 + 0.3j, 0.4 + 0.2j], [-0.7, 0.4 + 0.2j, 6.0 + 0.5j]])
    h = 3 * nm

    def field(point):
        return np.array(fo._E0_components(*point))

    def gradient(f):
        return np.array([sum(w * f(r + s * h * axis) for s, w in ((-2, 1), (-1, -8), (1, 8), (2, -1))) / (12 * h)
                         for axis in np.eye(3)])

    E = field(r)
    total = 0.5 * np.real(gradient(field) @ np.conj(α @ E))
    conservative = gradient(lambda point: 0.25 * np.real(field(point).conj() @ α.real @ field(point)))
    np.testing.assert_allclose(fo.F_scattering(*r, α=α), total - conservative, rtol=1e-6, atol=1e-6 * np.abs(total).max())
    # and on arrays of points
    points = np.array([r, (0.1 * μm, 0.2 * μm, 0.3 * μm)])
    np.testing.assert_allclose(fo.F_scattering(*points.T, α=α)[0], fo.F_scattering(*r, α=α), rtol=1e-12)


def test_gradient_force_of_an_intensity_on_a_grid_has_one_array_per_axis():
    """On a 3D grid F_gradient gives ∂_i of ¼ Re α ‖E‖², here ½ Re α Re(E*·∂_i E) from the field and its gradient"""
    from levisim.physics.bead import Bead

    fo = FocussingOptics()
    bead = Bead(r=50 * nm)
    axes = [centre + np.linspace(-2, 2, 5) * nm for centre in (200 * nm, -100 * nm, 300 * nm)]
    forces = fo.F_gradient(fo.I_focus(*np.meshgrid(*axes, indexing='ij')), *axes, particle=bead)
    assert [force.shape for force in forces] == [(5, 5, 5)] * 3

    centre = [axis[2] for axis in axes]
    Re_α = fo.effective_polarisability_tensor(bead)[0, 0].real
    expected = 0.5 * Re_α * np.real(fo._E0_gradient(*centre) @ np.conj(fo._E0_components(*centre)))
    np.testing.assert_allclose([force[2, 2, 2] for force in forces], expected, rtol=1e-4, atol=0)


def test_info_prints_the_field_prefactor_in_the_unit_it_names():
    fo = FocussingOptics()
    printed = re.search(r'Σ = (\S+) V/μm', fo.info_str)
    assert complex(printed.group(1)) / μm == pytest.approx(fo.Σ, rel=1e-3)
