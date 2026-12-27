"""
Radially and azimuthally polarised light: the focal field (FocussingOptics) and the trap made of it (VectorialTweezer)

The field is compared with the sum of the plane waves that a lens makes of the incoming beam, written here from the
definition of that beam. The trap is compared with closed forms at the focus, with the exact Lorenz-Mie force on a
sphere, with the light scattered into all directions (photon recoil), with a published experiment and with simulations.
"""
import copy
import pickle
from pathlib import Path

import numpy as np
import pytest
from numpy.testing import assert_allclose
from scipy.integrate import quad

import levisim
from levisim import (
    Bead, Ellipsoid, FocalExpansion, FocussingOptics, FreeSpaceSimulation, Gas, MultiTrap, Sphere, Spheroid, Trap, Tweezer,
    VectorialTweezer,
)
from levisim.core.constants import c, kB, ħ, ε0, μ0, π
from levisim.core.units import Watt, degrees, fg, kHz, mbar, mm, mW, nm, μm, μs
from levisim.core.warnings import LevisimWarning
from levisim.physics.materials import GOLD

GUIDE = Path(__file__).resolve().parent.parent / 'docs' / 'guide' / 'vector_beams.md'
DOUGHNUTS = ('radial', 'azimuthal')
POLARISATIONS = ('linear', *DOUGHNUTS)
POINTS = [(0.0, 0.0, 0.0), (0.0, 0.0, 0.7*μm), (0.2*μm, 0.2*μm, 0.0), (0.0, -0.4*μm, 0.1*μm), (0.31*μm, -0.17*μm, -0.9*μm)]


def silica(R):
    return Bead(r=R * nm, λ=1064 * nm, εr=1.45**2)


def lens_waves(light, nθ=60, nφ=48):
    """
    The plane waves (wavevectors K, amplitudes E, both (N, 3)) of `light` behind its lens, from the power, waist, focal length and
    NA. A ray at the distance f sinθ from the axis is bent by θ; its radial field component turns towards the axis with it, and its
    amplitude changes by √cosθ, so that it keeps its power (Novotny & Hecht, Eqs. 3.43 to 3.47)
    """
    Z = np.sqrt(μ0 * light.μr / (ε0 * light.n**2 / light.μr))
    k, f = 2*π * light.n / light.λ, light.focal_length
    u, w = np.polynomial.legendre.leggauss(nθ)
    θ_max = np.arcsin(light.NA / light.n)
    θ, φ = np.meshgrid(θ_max * (u + 1) / 2, 2*π * np.arange(nφ) / nφ, indexing='ij')
    solid_angle = np.sin(θ) * θ_max / 2 * w[:, None] * 2*π / nφ
    s, co = np.sin(θ), np.cos(θ)
    radial_out = np.stack([co * np.cos(φ), co * np.sin(φ), -s], axis=-1)            # where the incoming ρ̂ points behind the lens
    around = np.stack([-np.sin(φ), np.cos(φ), 0*φ], axis=-1)
    ρ = f * s
    E0 = np.sqrt(4 * light.Power * Z / (π * light.w0**2))
    gauss = E0 * np.exp(-(ρ / light.w0)**2)
    E_ρ, E_φ = {'linear': (gauss * np.cos(φ), -gauss * np.sin(φ)),
                'radial': (gauss * np.sqrt(2) * ρ / light.w0, 0*φ),
                'azimuthal': (0*φ, gauss * np.sqrt(2) * ρ / light.w0)}[light.polarisation]
    E = -1j * k * f * np.exp(-1j * k * f) / (2*π) * (np.sqrt(co) * solid_angle)[..., None] * (E_ρ[..., None]*radial_out + E_φ[..., None]*around)
    K = k * np.stack([s * np.cos(φ), s * np.sin(φ), co], axis=-1)
    return K.reshape(-1, 3), E.reshape(-1, 3), Z


# --------------------------------------------------------------------------------------------------
# The focal field
# --------------------------------------------------------------------------------------------------
@pytest.mark.parametrize('polarisation', POLARISATIONS)
@pytest.mark.parametrize('medium', [{'n': 1.0}, {'n': 1.33, 'μr': 1.5}])
def test_focal_field_is_the_sum_of_the_plane_waves_of_the_lens(polarisation, medium):
    """E, H, the derivatives of E, the intensity and the Poynting vector, one point at a time and as arrays"""
    light = FocussingOptics(polarisation=polarisation, Power=0.3*Watt, λ=780*nm, NA=0.8, w0=3*mm, **medium)
    K, A, Z = lens_waves(light)
    waves = np.exp(1j * np.array(POINTS) @ K.T)
    E = waves @ A
    H = waves @ np.cross(K / np.linalg.norm(K, axis=1)[:, None], A) / Z
    gradient = 1j * np.einsum('pn,ni,nj->pij', waves, K, A)
    size, steepness = np.abs(E).max(), np.abs(gradient).max()
    x, y, z = np.array(POINTS).T
    for i, point in enumerate(POINTS):
        assert_allclose(light._E0_components(*point), E[i], rtol=0, atol=1e-12 * size)
        assert_allclose(light._H0_components(*point), H[i], rtol=0, atol=1e-12 * size / Z)
        assert_allclose(light._E0_gradient(*point), gradient[i], rtol=0, atol=1e-12 * steepness)
        assert_allclose(light._E0_dot_gradient(*point), gradient[i] @ E[i].conj(), rtol=0, atol=1e-12 * size * steepness)
        assert_allclose([light.E0_focus(axis, *point) for axis in 'xyz'], E[i], rtol=0, atol=1e-12 * size)
        assert_allclose([light.H0_focus(axis, *point) for axis in 'xyz'], H[i], rtol=0, atol=1e-12 * size / Z)
        assert_allclose(light.S_focus(*point), 0.5 * np.real(np.cross(E[i], H[i].conj())), rtol=0, atol=1e-12 * size**2 / Z)
    assert_allclose(np.stack(light._E0_components(x, y, z), axis=-1), E, rtol=0, atol=1e-12 * size)
    assert_allclose(np.stack(light._H0_components(x, y, z), axis=-1), H, rtol=0, atol=1e-12 * size / Z)
    assert_allclose(light._E0_gradient(x, y, z), gradient, rtol=0, atol=1e-12 * steepness)
    assert_allclose(light._E0_dot_gradient(x, y, z), np.einsum('pij,pj->pi', gradient, E.conj()), rtol=0, atol=1e-12 * size * steepness)
    assert_allclose(light.I_focus(x, y, z), np.sum(np.abs(E)**2, axis=1) / (2 * Z), rtol=1e-11, atol=1e-12 * size**2 / Z)
    assert_allclose(light.S_focus(x, y, z), 0.5 * np.real(np.cross(E, H.conj())), rtol=0, atol=1e-12 * size**2 / Z)
    # the field in time, Re E0 e^{-iωt}
    t = 0.3e-15
    assert_allclose(light.E_focus('z', *POINTS[-1], t), np.real(E[-1, 2] * np.exp(-2j*π * c / light.λ * t)), rtol=1e-10)
    assert_allclose(light.magnitude_H_focus(*POINTS[-1], t), np.linalg.norm(np.real(H[-1] * np.exp(-2j*π * c / light.λ * t))), rtol=1e-10)


@pytest.mark.parametrize('polarisation', DOUGHNUTS)
def test_field_far_from_the_focus_takes_more_waves(polarisation):
    """At 20 to 30 μm the phases of the waves differ by many turns, and the default of 64 nodes would not do"""
    light, fine = (FocussingOptics(polarisation=polarisation, n_quad=nodes) for nodes in (64, 700))
    point = (21*μm, -12*μm, 30*μm)
    assert_allclose(light._E0_components(*point), fine._E0_components(*point), rtol=1e-9)
    assert_allclose(light._E0_gradient(*point), fine._E0_gradient(*point), rtol=1e-9)


@pytest.mark.parametrize('z', [0.0, 0.4*μm, -1.3*μm])
def test_radial_light_is_axial_and_azimuthal_light_is_dark_on_the_axis(z):
    radial, azimuthal = (FocussingOptics(polarisation=polarisation) for polarisation in DOUGHNUTS)
    Ex, Ey, Ez = radial._E0_components(0.0, 0.0, z)
    assert Ex == Ey == 0 and abs(Ez) > 0
    assert radial._H0_components(0.0, 0.0, z) == (0, 0, 0)
    assert np.all(radial.S_focus(0.0, 0.0, z) == 0)            # yet it pushes a particle there: F_scattering > 0
    assert radial.F_scattering(0.0, 0.0, z)[2] > 0
    assert azimuthal._E0_components(0.0, 0.0, z) == (0, 0, 0)
    assert azimuthal.I_focus(0.0, 0.0, z) == 0
    Hx, Hy, Hz = azimuthal._H0_components(0.0, 0.0, z)
    assert Hx == Hy == 0 and abs(Hz) > 0


@pytest.mark.parametrize('polarisation', POLARISATIONS)
def test_power_of_the_beam_and_the_part_that_passes_the_aperture(polarisation):
    light = FocussingOptics(polarisation=polarisation, Power=0.7*Watt, w0=2*mm, n=1.0)
    shape = (lambda ρ: 1.0) if polarisation == 'linear' else (lambda ρ: np.sqrt(2) * ρ / light.w0)
    ring = lambda ρ: (light.E0 * shape(ρ) * np.exp(-(ρ / light.w0)**2))**2 / (2 * light.Z_impedance) * 2*π * ρ
    inside, total = (quad(ring, 0, end, epsabs=0, epsrel=1e-11)[0] for end in (light.aperture_radius, 12 * light.w0))
    assert total == pytest.approx(0.7, rel=1e-9)
    assert light.transmission == pytest.approx(inside / total, rel=1e-9)


@pytest.mark.parametrize('polarisation', POLARISATIONS)
def test_power_that_flows_through_the_focal_plane(polarisation):
    """All of the beam's, for a lens that it underfills so far that the aperture cuts off nothing"""
    light = FocussingOptics(polarisation=polarisation, Power=0.2*Watt, w0=0.6*mm, n=1.0)
    assert light.transmission > 1 - 1e-12
    u, w = np.polynomial.legendre.leggauss(80)
    ρ, w = 6*μm * (u + 1) / 2, 6*μm * w / 2
    angles = 2*π * (np.arange(4) + 0.5) / 4                    # the flow of linear light goes as cos 2φ and sin 2φ around the axis
    flow = [np.sum(w * ρ * light.S_focus(ρ * np.cos(φ), ρ * np.sin(φ), 0.3*μm)[:, 2]) for φ in angles]
    assert np.mean(flow) * 2*π == pytest.approx(0.2, rel=1e-6)


def test_polarisation_can_be_changed_and_is_checked():
    light = FocussingOptics()
    assert light.polarisation == 'linear'
    before = light._E0_components(*POINTS[-1]), light.transmission
    light.polarisation = 'radial'
    fresh = FocussingOptics(polarisation='radial')
    assert light._E0_components(*POINTS[-1]) == fresh._E0_components(*POINTS[-1]) != before[0]
    assert light.transmission == fresh.transmission != before[1]
    light.w0 = 3*mm                                            # and what depends on the waist follows it
    assert light._E0_components(*POINTS[-1]) == FocussingOptics(polarisation='radial', w0=3*mm)._E0_components(*POINTS[-1])
    for wrong in ('circular', None, (1, 0), np.array([1.0, 0.0])):
        with pytest.raises(ValueError, match='polarisation must be one of'):
            FocussingOptics(polarisation=wrong)
    with pytest.raises(ValueError, match='Unknown field component'):
        fresh.E0_focus('ρ', 0, 0, 0)
    copied = pickle.loads(pickle.dumps(fresh))
    assert copied.polarisation == 'radial' and copied._E0_components(*POINTS[-1]) == fresh._E0_components(*POINTS[-1])


def test_info_names_the_beam():
    assert 'GAUSSIAN' in FocussingOptics().info_str and 'linear (along x)' in FocussingOptics().info_str
    text = FocussingOptics(polarisation='azimuthal').info_str
    assert 'DOUGHNUT' in text and 'polarisation = azimuthal' in text and 'GAUSSIAN' not in text
    assert 'passes the aperture = 0.079' in text


def test_models_of_linear_light_refuse_a_doughnut():
    light = FocussingOptics(polarisation='radial')
    with pytest.raises(ValueError, match='FocalExpansion describes linearly polarised light'):
        FocalExpansion(light)
    pytest.importorskip('numga')
    from levisim.ga import tweezer_focus
    for reading in (tweezer_focus.trap_frequencies, tweezer_focus.trap_depth):
        with pytest.raises(ValueError, match='linearly polarised light'):
            reading(light)


def test_gradient_force_on_a_grid_uses_the_polarisability_along_the_light():
    """Along z for radial light; azimuthal light needs the same one along x and y"""
    x = np.linspace(-20, 20, 5) * nm
    rod = Spheroid(90*nm, 40*nm, λ=1064*nm)                    # its long axis lies along z
    for polarisation, element in (('linear', 0), ('radial', 2), ('azimuthal', 1)):
        light = FocussingOptics(polarisation=polarisation)
        α = np.diag(light.effective_polarisability_tensor(rod))
        assert abs(α[2]) > 1.1 * abs(α[0])
        assert_allclose(light.F_gradient(light.I_focus(x, 0.0, 0.0), x, particle=rod),
                        light.F_gradient(light.I_focus(x, 0.0, 0.0), x, α=α[element]), rtol=1e-12)
    lying = Spheroid(90*nm, 40*nm, λ=1064*nm, orientation=[np.cos(π/4), 0.0, np.sin(π/4), 0.0])
    with pytest.raises(ValueError, match='the same polarisability along x and y'):
        light.F_gradient(light.I_focus(x, 0.0, 0.0), x, particle=lying)


# --------------------------------------------------------------------------------------------------
# The force on a small sphere
# --------------------------------------------------------------------------------------------------
def test_is_exported_and_describes_itself():
    assert levisim.VectorialTweezer is VectorialTweezer
    assert VectorialTweezer().optics.polarisation == 'linear'
    text = repr(VectorialTweezer(FocussingOptics(polarisation='radial', Power=120*mW), scattering_force=True))
    assert 'radial polarisation' in text and '120 mW' in text and 'scattering_force=True' in text
    with pytest.raises(TypeError, match='FocussingOptics'):
        VectorialTweezer(Tweezer())


@pytest.mark.parametrize('NA, f0', [(0.5, 0.8), (0.77, 2.5), (0.9, 1.2)])
def test_stiffness_at_the_focus_in_closed_form(NA, f0):
    """
    The field near the focus from moments of the lens angle, with g = e^{-(sinθ/f0 sinθ_max)²} √cosθ·√2 sinθ/(f0 sinθ_max) sinθ dθ::

        radial:     Ez ≈ C0 - ¼k²ρ² C0' - ½k²z² C2 + ikz C1,   Eρ ≈ ½ikρ A,    C_n = ∫ 2g sinθ cosⁿθ, C0' = ∫ 2g sin³θ, A = ∫ 2g sinθ cosθ
        azimuthal:  Eφ ≈ ½ikρ A',                                             A' = ∫ 2g sinθ
    """
    aperture = NA * 3*mm
    power = dict(λ=1064*nm, NA=NA, n=1.0, focal_length=3*mm, w0=f0 * aperture, Power=0.4*Watt)
    radial, azimuthal = (FocussingOptics(polarisation=polarisation, **power) for polarisation in DOUGHNUTS)
    u = lambda θ: np.sin(θ) / (f0 * NA)
    moment = lambda g: quad(lambda θ: 2*np.sqrt(2) * u(θ) * np.exp(-u(θ)**2) * np.sqrt(np.cos(θ)) * np.sin(θ) * g(np.sin(θ), np.cos(θ)),
                            0, np.arcsin(NA), epsabs=0, epsrel=1e-12)[0]
    C0, C1, C2 = (moment(lambda s, co, n=n: s * co**n) for n in range(3))
    C0_bent, A, A_azimuthal = moment(lambda s, co: s**3), moment(lambda s, co: s * co), moment(lambda s, co: s)
    bead, k = silica(40), 2*π / (1064*nm)
    E0 = np.sqrt(4 * 0.4 / (π * (f0 * aperture)**2 * ε0 * c))
    scale = VectorialTweezer(radial).effective_polarisability(bead).real / 2 * (k * 3*mm / 2 * E0)**2 * k**2
    K = VectorialTweezer(radial).stiffness(None, bead)
    assert_allclose(np.diag(K) / scale, [C0 * C0_bent / 2 - A**2 / 4] * 2 + [C0 * C2 - C1**2], rtol=2e-6)
    assert_allclose(K - np.diag(np.diag(K)), 0, atol=1e-9 * np.abs(K).max())
    K = VectorialTweezer(azimuthal).stiffness(None, bead)
    assert_allclose(np.diag(K) / scale, [-A_azimuthal**2 / 4] * 2 + [0], rtol=2e-6, atol=1e-12)


def test_linear_light_has_the_curvatures_of_the_focal_expansion():
    light = FocussingOptics(NA=0.8)
    κ, bead = FocalExpansion(light).curvatures, silica(40)
    K = VectorialTweezer(light).stiffness(None, bead)
    scale = VectorialTweezer(light).effective_polarisability(bead).real / 2 * abs(light.Σ)**2 * light.k**2
    assert_allclose(np.diag(K), scale * np.array([κ['par'], κ['perp'], κ['z']]), rtol=1e-6)


@pytest.mark.parametrize('polarisation', POLARISATIONS)
def test_force_is_the_gradient_of_the_energy_and_the_push_of_the_light(polarisation):
    light = FocussingOptics(polarisation=polarisation)
    bead, h = silica(70), 0.5*nm
    gradient_only, full = VectorialTweezer(light), VectorialTweezer(light, scattering_force=True)
    assert gradient_only.is_conservative and not full.is_conservative
    for r in np.array([(0.21*μm, -0.13*μm, 0.4*μm), (-0.05*μm, 0.3*μm, -0.7*μm)]):
        energy = lambda shift: gradient_only.potential(r + shift, bead)
        F = np.array([-(8 * (energy(h*e) - energy(-h*e)) - (energy(2*h*e) - energy(-2*h*e))) / (12*h) for e in np.eye(3)])
        assert_allclose(gradient_only.force(r, 0.0, bead), F, rtol=1e-7, atol=1e-7 * np.abs(F).max())
        push = light.F_scattering(*r, particle=bead)
        assert_allclose(full.force(r, 0.0, bead) - gradient_only.force(r, 0.0, bead), push, rtol=1e-9, atol=1e-9 * np.abs(push).max())
    E = np.array(light._E0_components(*r))
    α = gradient_only.effective_polarisability(bead)
    assert gradient_only.potential(r, bead) == pytest.approx(-α.real / 4 * np.sum(np.abs(E)**2), rel=1e-12, abs=0)
    assert_allclose(gradient_only.force(r, 0.0, bead), gradient_only.force(r, 1.0, bead), rtol=0)     # the same at any time


# Exact (Lorenz-Mie) stiffness across and along the beam [N/m], and push at the focus [N], of a sphere of index 1.45 and radius R [nm] in
# the focus of FocussingOptics(Power=1 W, λ=1064 nm, NA=0.77, n=1): Mie amplitudes for each plane wave of the lens (30 x 32 of them), and
# the momentum that the total far field carries away. The digits do not change with 20 x 24 waves
EXACT = {
    'radial': {20: (7.62456e-9, 1.23505e-9, 6.05685e-18), 70: (3.23464e-7, 5.44084e-8, 1.09513e-14), 170: (3.89511e-6, 8.28829e-7, 1.81224e-12)},
    'azimuthal': {20: (-3.92915e-8, 0.0, 0.0), 70: (-1.69260e-6, 0.0, 0.0), 170: (-2.29172e-5, 0.0, 0.0)},
}


@pytest.mark.parametrize('polarisation', DOUGHNUTS)
@pytest.mark.parametrize('R', [20, 70, 170])
def test_force_tends_to_the_exact_one_for_a_small_sphere(polarisation, R):
    """The error of the point dipole grows with (k·r)², to 16 % of a stiffness and 23 % of the push at k·r = 1"""
    light = FocussingOptics(polarisation=polarisation, Power=1*Watt, λ=1064*nm, NA=0.77, n=1.0)
    tweezer, bead = VectorialTweezer(light, scattering_force=True), silica(R)
    K_across, K_along, push = EXACT[polarisation][R]
    tolerance = 0.24 * (light.k * bead.r)**2
    K = tweezer.stiffness(None, bead)
    assert_allclose(K[0, 0], K_across, rtol=tolerance)
    if polarisation == 'radial':
        assert_allclose(K[2, 2], K_along, rtol=tolerance)
        assert_allclose(tweezer.force((0, 0, 0), 0.0, bead), [0, 0, push], rtol=tolerance, atol=0)
        # the frequencies, as the docstring of VectorialTweezer states their error
        assert np.sqrt(K_across / K[0, 0]) == pytest.approx({20: 0.9997, 70: 0.9945, 170: 0.927}[R], abs=5e-4)
        assert np.sqrt(K_along / K[2, 2]) == pytest.approx({20: 1.0013, 70: 1.0151, 170: 1.064}[R], abs=5e-4)
    else:
        assert np.all(tweezer.force((0, 0, 0), 0.0, bead) == 0)


# --------------------------------------------------------------------------------------------------
# Photon recoil
# --------------------------------------------------------------------------------------------------
@pytest.mark.parametrize('polarisation', POLARISATIONS)
def test_recoil_noise_is_that_of_the_light_scattered_into_all_directions(polarisation):
    """
    A dipole that moves by δr_i changes the light it sends into the direction n by α(∂_i E - ik n_i E) δr_i, across n. The force noise
    that belongs to this record of its position is S_ij = ħ k³|α|²/(32π² ε0 ε_r) ∮ Re(δ_i·δ_j*) dΩ
    """
    light = FocussingOptics(polarisation=polarisation, n=1.33, NA=0.9)
    tweezer, bead = VectorialTweezer(light), silica(60)
    K, A, _ = lens_waves(light)
    E, gradient = A.sum(axis=0), 1j * K.T @ A                  # at the focus
    u, w = np.polynomial.legendre.leggauss(12)
    cosine, φ = np.meshgrid(u, 2*π * np.arange(12) / 12, indexing='ij')
    n = np.stack([np.sqrt(1 - cosine**2) * np.cos(φ), np.sqrt(1 - cosine**2) * np.sin(φ), cosine], axis=-1).reshape(-1, 3)
    dΩ = np.repeat(w, 12) * 2*π / 12
    change = gradient[None] - 1j * light.k * n[:, :, None] * E
    change = change - np.einsum('dij,dj,dl->dil', change, n, n)
    S = np.einsum('d,dik,djk->ij', dΩ, change, change.conj()).real
    α = tweezer.effective_polarisability(bead)
    S = S * ħ * light.k**3 * abs(α)**2 / (32*π**2 * ε0 * light.εr)
    assert_allclose(tweezer.noise(bead), S, rtol=1e-9, atol=1e-9 * S.max())
    Ωj = {'x': 50*kHz, 'y': 60*kHz, 'z': 20*kHz}
    rates = tweezer.photon_recoil_heating_rates(bead, Ωj)
    expected = np.diag(S) / (2 * bead.m * ħ * np.array(list(Ωj.values())))
    assert_allclose(list(rates.values()), expected, rtol=1e-9, atol=1e-9 * expected.max())
    assert tweezer.photon_recoil_heating_rates(bead, {'x': 0.0})['x'] == np.inf


@pytest.mark.parametrize('particle', [silica(60), Bead(r=40*nm, λ=1064*nm, material=GOLD)])
def test_recoil_of_weakly_focussed_linear_light_is_that_of_a_tweezer(particle):
    """For a lossless sphere and for one that absorbs most of what it takes; the light lies along x here and along y there"""
    light = FocussingOptics(NA=0.05, n=1.0, w0=0.02*mm)
    tweezer = Tweezer(λ=light.λ, wx0=20*μm, wy0=20*μm)
    S, reference = VectorialTweezer(light).noise(particle), tweezer.noise(particle)
    S = S / (np.sum(np.abs(light._E0_components(0, 0, 0))**2))
    reference = reference / tweezer.E0**2
    assert_allclose(np.diag(S), np.diag(reference)[[1, 0, 2]], rtol=3e-3)


def test_recoil_and_frequency_of_a_published_trap():
    """
    Dinter et al., arXiv:2612.35223 (2026), Table I: α = 3.9e-33 C m²/V and 1 fg in a uniformly lit lens of NA 0.8 with 1 W at 1550 nm.
    The paper calculates 82.9 kHz along the beam and heating by recoil at 2π x 5.2 kHz
    """
    class Particle:
        α, m, V = 3.9e-33, 1.0*fg, 4/3*π * (50*nm)**3

    light = FocussingOptics(λ=1550*nm, NA=0.8, n=1.0, focal_length=3.13*mm, w0=100*mm)
    light.Power = 1*Watt / light.transmission
    tweezer = VectorialTweezer(light)
    Ωz = np.sqrt(tweezer.stiffness(None, Particle)[2, 2] / Particle.m)
    assert Ωz / kHz == pytest.approx(82.9, rel=0.01)
    assert tweezer.photon_recoil_heating_rates(Particle, {'z': Ωz})['z'] / kHz == pytest.approx(5.2, rel=0.01)


# --------------------------------------------------------------------------------------------------
# In a trap, a simulation and a MultiTrap
# --------------------------------------------------------------------------------------------------
def radial_trap(bead=None, scattering_force=False, extra=(), **kwargs):
    light = FocussingOptics(polarisation='radial', Power=1*Watt, λ=1064*nm, NA=0.77)
    tweezer = VectorialTweezer(light, scattering_force=scattering_force)
    return Trap(fields=[tweezer, *extra], particle=bead or silica(70), **kwargs), tweezer


def test_trap_has_two_frequencies_and_follows_the_light():
    trap, tweezer = radial_trap()
    assert trap.Ωx == pytest.approx(trap.Ωy, rel=1e-6)
    assert trap.Ωx == pytest.approx(np.sqrt(tweezer.stiffness(None, trap.bead)[0, 0] / trap.bead.m), rel=1e-12)
    before = trap.Ωj
    tweezer.optics.Power = 4*Watt                              # a change of the optics reaches the trap's cached stiffness
    assert_allclose([trap.Ωj[axis] / before[axis] for axis in 'xyz'], 2, rtol=1e-9)
    tweezer.optics.polarisation = 'azimuthal'
    with pytest.warns(LevisimWarning, match='not trapped along x'):
        assert np.isnan(trap.Ωx)
    # another particle in the same element, a particle that changes, and light that changes (Im α_eff ∝ k³)
    big, small = (tweezer.effective_polarisability(silica(R)).real for R in (70, 35))
    assert big / small == pytest.approx(8, rel=1e-2)
    bead = silica(35)
    before = tweezer.effective_polarisability(bead)
    tweezer.optics.λ = 532*nm
    assert tweezer.effective_polarisability(bead).imag / before.imag == pytest.approx(8, rel=1e-2)
    tweezer.optics.λ = 1064*nm
    assert tweezer.effective_polarisability(bead) == before
    bead.r = 70*nm
    assert tweezer.effective_polarisability(bead).real / before.real == pytest.approx(8, rel=1e-2)


def test_push_of_the_light_moves_the_equilibrium_downstream():
    trap, tweezer = radial_trap(scattering_force=True, linearisation_point='equilibrium')
    x, y, z = trap.linearisation_point
    assert abs(x) < 1e-3*nm and abs(y) < 1e-3*nm and 50*nm < z < 400*nm
    F_focus = tweezer.force((0, 0, 0), 0.0, trap.bead)[2]
    assert abs(tweezer.force((0, 0, z), 0.0, trap.bead)[2]) < 1e-6 * F_focus
    assert np.array_equal(radial_trap()[0].linearisation_point, np.zeros(3))
    assert np.all(radial_trap()[1].force((0, 0, 0), 0.0, trap.bead) == 0)


def test_particles_that_the_model_does_not_describe():
    with pytest.raises(ValueError, match='spheres of an isotropic material only'):
        radial_trap(Spheroid(90*nm, 40*nm, λ=1064*nm))
    with pytest.warns(LevisimWarning, match=r'k·r = 1\.18 > 1 in the light of the VectorialTweezer'):
        radial_trap(silica(200))
    frequencies = [list(radial_trap(ball)[0].Ωj.values()) for ball in (Ellipsoid(70*nm, 70*nm, 70*nm), Sphere(r=70*nm))]
    assert_allclose(*frequencies, rtol=1e-6)


def test_simulated_motion_keeps_its_energy_and_has_the_frequencies_of_the_trap():
    """In vacuum and without the recoil: 10 pm to 20 pm of motion in each direction"""
    trap, tweezer = radial_trap(gas=Gas(P=0.0))
    tweezer.noise_in_simulation = False
    m, Ω = trap.bead.m, np.array(list(trap.Ωj.values()))
    X0 = np.concatenate([[20e-12, 10e-12, 20e-12], np.zeros(3)])
    Δt, steps = 0.2*μs, 1500
    sim = FreeSpaceSimulation(trap=trap, num_samples=steps, Δt=Δt, X0=X0, RK_method='baoab', store_momenta=True, zero_mean=False, seed=1)
    r = np.array([sim.traces[axis].values for axis in 'xyz'])
    p = np.array([sim.traces[axis].values for axis in ('px', 'py', 'pz')])
    t = Δt * np.arange(r.shape[1])
    # the Verlet method, which BAOAB is without friction, oscillates at (2/Δt) arcsin(ΩΔt/2)
    expected = X0[:3, None] * np.cos(2 / Δt * np.arcsin(Ω * Δt / 2)[:, None] * t)
    assert_allclose(r, expected, rtol=0, atol=2e-3 * X0.max())
    kinetic, potential = np.sum(p[:, ::100]**2, axis=0) / (2*m), np.array([tweezer.potential(point, trap.bead) for point in r.T[::100]])
    energy = kinetic + potential - tweezer.potential((0, 0, 0), trap.bead)
    assert np.ptp(energy) < 0.01 * energy[0]


def test_recoil_heats_the_simulated_motion_at_its_rate():
    """In vacuum: the energy gained per axis over 40 runs, whose scatter is √(2/40) of it, and the noise that enters the simulation exactly"""
    trap, tweezer = radial_trap(gas=Gas(P=0.0))
    rates, m = tweezer.photon_recoil_heating_rates(trap.bead, trap.Ωj), trap.bead.m
    steps, Δt, runs = 200, 0.5*μs, 40
    phonons = np.zeros(3)
    for seed in range(runs):
        sim = FreeSpaceSimulation(trap=trap, num_samples=steps, Δt=Δt, RK_method='baoab', store_momenta=True, zero_mean=False, seed=seed)
        for i, (axis, Ω) in enumerate(trap.Ωj.items()):
            x, p = sim.traces[axis].values[-1], sim.traces['p' + axis].values[-1]
            phonons[i] += (p**2 / (2*m) + m * Ω**2 * x**2 / 2) / (ħ * Ω) / runs
    assert_allclose(phonons, np.array(list(rates.values())) * steps * Δt, rtol=5 * np.sqrt(1 / runs))
    densities, directions = sim.field_noise_modes()
    assert_allclose(directions @ np.diag(densities) @ directions.T, tweezer.noise(trap.bead), rtol=1e-9, atol=1e-9 * densities.max())


def test_recoil_is_part_of_the_effective_temperature_and_of_the_heating_of_a_multitrap():
    trap, tweezer = radial_trap(gas=Gas(P=1e-8*mbar))
    S, Γ = np.diag(tweezer.noise(trap.bead)), trap.Γx
    expected = trap.gas.T + S / (2 * trap.bead.m * kB * Γ)
    assert expected[0] > 2 * trap.gas.T
    assert_allclose(list(trap.T_eff.values()), expected, rtol=1e-6)
    assert_allclose(np.diag(trap.field_noise_psd), S, rtol=1e-12)
    system = MultiTrap(beads=[trap.bead], Cartesian_axes_per_trap=3, gas_kwargs={'P': 1e-8*mbar},
                       trap_kwargs=[{'fields': [tweezer], 'cavity_drive_tweezer': Tweezer(Power=1*mW, θ=45*degrees)}])
    rates = tweezer.photon_recoil_heating_rates(trap.bead, {axis: system.dimensions[axis + '1'].Ω for axis in 'xyz'})
    for axis in 'xyz':
        assert system.dimensions[axis + '1'].element_heating_rate == pytest.approx(rates[axis], rel=1e-9)


def test_copies_are_independent():
    _, tweezer = radial_trap()
    before = tweezer.stiffness(None, silica(70))
    for twin in (copy.deepcopy(tweezer), pickle.loads(pickle.dumps(tweezer))):
        assert_allclose(twin.stiffness(None, silica(70)), before, rtol=1e-12, atol=0)
        twin.optics.Power = 2*Watt
        assert_allclose(np.diag(twin.stiffness(None, silica(70))), 2 * np.diag(before), rtol=1e-9)
    assert_allclose(tweezer.stiffness(None, silica(70)), before, rtol=0)


@pytest.mark.skipif(not GUIDE.is_file(), reason='docs/ not present (e.g. sdist/wheel run)')
def test_table_of_the_guide():
    """docs/guide/vector_beams.md: 100 mW behind the same lens with the three polarisations, and what the lens cuts off"""
    text, bead = GUIDE.read_text(encoding='utf-8'), Bead(r=70*nm, λ=1064*nm)
    rows = {}
    for polarisation in POLARISATIONS:
        light = FocussingOptics(polarisation=polarisation, λ=1064*nm, NA=0.77, w0=6*mm)
        light.Power = 100*mW / light.transmission
        tweezer = VectorialTweezer(light)
        K = np.diag(tweezer.stiffness(None, bead))
        f = np.sqrt(np.abs(K) / bead.m) / kHz
        recoil = tweezer.photon_recoil_heating_rates(bead, {'z': f[2] * kHz})['z'] if polarisation != 'azimuthal' else 0
        rows[polarisation] = K, f, f'{recoil:.1e}'.replace('e+0', 'e'), f'{100 * (1 - light.transmission):.0f} %'
    K, f, recoil, cut_off = rows['linear']
    assert f'| linear along $x$ | {f[0]:.0f}, {f[1]:.0f} | {f[2]:.1f} | {recoil} |' in text and f'against {cut_off} of the Gaussian' in text
    K, f, recoil, cut_off = rows['radial']
    assert f'| radial | {f[0]:.0f}, {f[1]:.0f} | {f[2]:.1f} | {recoil} |' in text and f'{cut_off} here' in text
    K, f, _, _ = rows['azimuthal']
    assert K[0] < 0 and K[2] == 0 and f'| azimuthal | repelled from the axis, {f[0]:.0f} | free | 0 |' in text
