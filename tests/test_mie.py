"""
The optional Mie backend (levisim[mie]) against miepython's own efficiencies and the dipole model

Skipped when miepython is not installed.
"""
import numpy as np
import pytest
from scipy.special import spherical_jn, spherical_yn

pytestmark = pytest.mark.mie
miepython = pytest.importorskip('miepython')

from levisim.core.constants import ε0, π
from levisim.core.units import nm, μm
from levisim.physics import materials as M
from levisim.physics.bead import Bead
from levisim.physics.mie import (
    compare_with_dipole,
    dipole_cross_sections,
    mie_available,
    mie_coefficients,
    mie_cross_sections,
    mie_dipole_polarisability,
)
from levisim.physics.particle import Sphere
from levisim.physics.tabulated import TabulatedParticle

λ = 1064*nm


def test_backend_available():
    assert mie_available()


@pytest.mark.parametrize('r', [20*nm, 60.1*nm, 300*nm, 1*μm])
@pytest.mark.parametrize('material', [M.LEVISIM_DEFAULT_SILICA, M.SILICON, M.GOLD])
def test_cross_sections_match_miepython_efficiencies(r, material):
    εr = material.εr(λ)
    σ = mie_cross_sections(r, εr, λ)
    n = np.sqrt(complex(εr))
    qext, qsca, _, _ = miepython.efficiencies_mx(np.conj(n), 2*π*r/λ)
    assert σ['σ_ext'] == pytest.approx(qext * π * r**2, rel=1e-12, abs=0)
    assert σ['σ_sca'] == pytest.approx(qsca * π * r**2, rel=1e-12, abs=0)


def test_small_sphere_limit_is_the_dipole_with_radiation_reaction():
    s = Sphere(r=5*nm)
    α_eff = s.polarisability_tensor(radiation_reaction=True)[0, 0]
    α_mie = mie_dipole_polarisability(s.r, s.εr, λ)
    assert α_mie.real == pytest.approx(α_eff.real, rel=1e-5, abs=0)
    assert α_mie.imag == pytest.approx(α_eff.imag, rel=1e-5, abs=0)


@pytest.mark.parametrize('conjugate', [False, True], ids=['as installed', 'other time convention'])
@pytest.mark.parametrize('r, material', [(60.1*nm, M.LEVISIM_DEFAULT_SILICA), (100*nm, M.SILICON), (40*nm, M.GOLD)],
                         ids=['silica', 'silicon', 'gold'])
def test_dipole_polarisability_in_either_time_convention_of_miepython(monkeypatch, r, material, conjugate):
    """
    α_Mie = 6πi ε0 a_1/k³ with a_1 from Bohren and Huffman, Eq. (4.53), evaluated here with scipy, whether
    miepython returns its coefficients for e^{-iωt} (before 3.4) or e^{+iωt} (3.4)
    """
    if conjugate:
        original = miepython.coefficients
        monkeypatch.setattr(miepython, 'coefficients', lambda *args, **kwargs: np.conj(original(*args, **kwargs)))
    k = 2 * π / λ
    m, x = np.sqrt(complex(material.εr(λ))), k * r

    def ψ(z):
        return z * spherical_jn(1, z), spherical_jn(1, z) + z * spherical_jn(1, z, derivative=True)

    def ξ(z):
        h, dh = (spherical_jn(1, z, d) + 1j * spherical_yn(1, z, d) for d in (False, True))
        return z * h, h + z * dh

    (ψm, dψm), (ψx, dψx), (ξx, dξx) = ψ(m * x), ψ(x), ξ(x)
    a_1 = (m * ψm * dψx - ψx * dψm) / (m * ψm * dξx - ξx * dψm)
    α = 6j * π * ε0 * a_1 / k**3
    assert α.real > 0 and α.imag > 0
    actual = mie_dipole_polarisability(r, material.εr(λ), λ)
    assert actual.real == pytest.approx(α.real, rel=1e-9, abs=0)
    assert actual.imag == pytest.approx(α.imag, rel=1e-9, abs=0)


def test_default_bead_agrees_with_the_dipole_model():
    """
    k r ≈ 0.355 for the default bead. The O(x²) correction to a₁ is (3x²/5)(εr - 2)/(εr + 2), which
    almost vanishes for εr = 1.98, so the dipole model is good to ~1e-3, well inside x² ≈ 0.13
    """
    c = compare_with_dipole(Bead())
    assert c.x == pytest.approx(0.355, abs=1e-3)
    assert abs(c.polarisability_ratio - 1) < 3e-3
    assert abs(c.scattering_ratio - 1) < 5e-3
    assert c.multipole_fraction < 1e-3
    # lossless: extinction is scattering in both models
    assert c.mie['σ_abs'] == pytest.approx(0, abs=1e-12 * c.mie['σ_ext'])
    assert c.dipole['σ_abs'] == pytest.approx(0, abs=1e-12 * c.dipole['σ_ext'])
    assert c.extinction_ratio == pytest.approx(c.scattering_ratio, rel=1e-12) and np.isnan(c.absorption_ratio)


@pytest.mark.parametrize('r, minimum', [(300*nm, 0.05), (1*μm, 0.5)])
def test_dipole_model_fails_for_large_spheres(r, minimum):
    c = compare_with_dipole(Sphere(r=r))
    assert abs(c.polarisability_ratio - 1) > minimum
    assert c.multipole_fraction > 0.3


def test_absorbing_sphere_conventions():
    k = 2 * π / λ
    s = Sphere(r=40*nm, material=M.GOLD)
    a, b = mie_coefficients(s.r, s.εr, λ)
    assert a[0].real > 0 and b[0].real > 0
    α_mie = mie_dipole_polarisability(s.r, s.εr, λ)
    assert α_mie.imag > 0
    σ = dipole_cross_sections(α_mie, λ)
    # the light that the electric-dipole term of the Mie series removes, scatters and absorbs
    assert σ['σ_ext'] == pytest.approx(6 * π / k**2 * a[0].real, rel=1e-12, abs=0)
    assert σ['σ_sca'] == pytest.approx(6 * π / k**2 * abs(a[0])**2, rel=1e-12, abs=0)
    assert σ['σ_abs'] == pytest.approx(6 * π / k**2 * (a[0].real - abs(a[0])**2), rel=1e-12, abs=0)
    assert σ['σ_abs'] > 0
    # and the same from its polarisability
    assert σ['σ_ext'] == pytest.approx(k * α_mie.imag / ε0, rel=1e-12, abs=0)
    assert σ['σ_sca'] == pytest.approx(k**4 * abs(α_mie)**2 / (6 * π * ε0**2), rel=1e-12, abs=0)


@pytest.mark.parametrize('r', [1*nm, 5*nm])
def test_dipole_model_of_a_small_gold_sphere_is_the_electric_dipole_and_leaves_out_the_eddy_currents(r):
    """
    The dipole model is the term a_1 of Mie theory. What it leaves out of a small metal sphere is the absorption by
    the magnetic dipole b_1, (kr)²|ε + 2|²/90 of the electric one (the ratio of the leading terms of b_1 and a_1):
    0.09 % at r = 1 nm, 2.3 % at 5 nm. The next order is (kr)²
    """
    k, sphere = 2 * π / λ, Sphere(r=r, material=M.GOLD)
    next_order = 2 * (k * r)**2
    a, b = mie_coefficients(r, sphere.εr, λ)
    electric, magnetic = (6 * π / k**2 * (c.real - abs(c)**2) for c in (a[0], b[0]))        # what each of them absorbs
    share = (k * r)**2 * abs(sphere.εr + 2)**2 / 90
    assert magnetic / electric == pytest.approx(share, rel=0.05, abs=0)

    c = compare_with_dipole(sphere)
    assert c.dipole['σ_abs'] == pytest.approx(electric, rel=next_order, abs=0)
    assert c.mie['σ_abs'] == pytest.approx(electric + magnetic, rel=1e-4, abs=0)
    assert c.absorption_ratio == pytest.approx(1 / (1 + share), rel=next_order)
    assert c.extinction_ratio == pytest.approx(1 / (1 + share), rel=next_order)
    # neither the polarisability nor the scattering shows it
    assert c.scattering_ratio == pytest.approx(1, abs=next_order) and c.multipole_fraction < 1e-5


@pytest.mark.parametrize('material, r, size, Re_α, σ_sca, σ_abs', [
    (M.SILICON, 60*nm, (0.35, 1.26), -0.054, -0.11, -0.36),
    (M.SILICON, 100*nm, (0.59, 2.10), -0.14, -0.31, -0.76),
    (M.GOLD, 20*nm, (0.12, 0.84), -0.009, -0.018, -0.26),
    (M.GOLD, 40*nm, (0.24, 1.68), -0.034, -0.072, -0.50),
], ids=lambda value: getattr(value, 'name', None))
def test_dipole_model_of_silicon_and_gold_fails_in_the_absorption_first(material, r, size, Re_α, σ_sca, σ_abs):
    """The table of docs/concepts/particles_and_materials.md: k r is small, |n| k r is not"""
    c = compare_with_dipole(Sphere(r=r, material=material))
    assert (round(c.x, 2), round(abs(material.n(1064*nm)) * c.x, 2)) == size
    assert c.polarisability_ratio - 1 == pytest.approx(Re_α, abs=6e-3)
    assert c.scattering_ratio - 1 == pytest.approx(σ_sca, abs=6e-3)
    assert c.absorption_ratio - 1 == pytest.approx(σ_abs, abs=6e-3)
    # the extinction is their sum, so its ratio lies between theirs
    assert c.absorption_ratio < c.extinction_ratio < c.scattering_ratio


@pytest.mark.parametrize('material', [M.LEVISIM_DEFAULT_SILICA, M.SILICON], ids=lambda m: m.name)
def test_polarisability_of_an_exact_solver_enters_a_tabulated_particle_without_its_radiation_reaction(material):
    """α = α_eff (𝟙 + i k³α_eff/6πε0)⁻¹ makes levisim respond with the α_eff of the solver, here Mie theory"""
    r, k = 100*nm, 2*π / (1064*nm)
    α_eff = mie_dipole_polarisability(r, material.εr(1064*nm), 1064*nm) * np.eye(3)
    α = α_eff @ np.linalg.inv(np.eye(3) + 1j * k**3 / (6*π*ε0) * α_eff)
    particle = TabulatedParticle(mass=1e-17, inertia=[1e-31] * 3, polarisability=α)
    np.testing.assert_allclose(particle.polarisability_tensor(radiation_reaction=True), α_eff, rtol=1e-13, atol=0)


def test_gain_is_refused():
    for calculate in (mie_cross_sections, mie_dipole_polarisability):
        with pytest.raises(ValueError, match='amplifies light'):
            calculate(40*nm, (0.17154 - 7.1058j)**2, 1064*nm)


def test_anisotropic_material_is_refused():
    with pytest.raises(ValueError, match='isotropic'):
        mie_cross_sections(100*nm, M.VATERITE.εr(λ), λ)
