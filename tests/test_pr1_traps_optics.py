"""
Regression tests for PR 1 traps, optics, particles, materials, and electric fields fixes
(#136, #137, #138, #148, #151, and docstring/citation hygiene).
"""

import warnings

import numpy as np
import pytest

from levisim.core.constants import c, kB, ε0, π
from levisim.core.units import Hz, degrees, kHz, mbar, mm, mW, nm, μm
from levisim.physics.bead import Bead
from levisim.physics.dark_focus import DarkFocusTweezer
from levisim.physics.fields.electric import (
    PaulTrap,
    UniformElectricField,
    mathieu_characteristic_exponent,
    mathieu_first_region_stable,
    mathieu_secular_beta,
)
from levisim.physics.fields.magnetic import EddyCurrentDamping
from levisim.physics.fields.magnetic_sources import LocalFieldExpansion
from levisim.physics.focussing_optics import FocussingOptics
from levisim.physics.gas import Gas
from levisim.physics.material import Material
from levisim.physics.materials import FUSED_SILICA, GOLD, VATERITE
from levisim.physics.particle import Sphere, axis_angle_quaternion
from levisim.physics.shapes import Ellipsoid, Spheroid
from levisim.physics.tabulated import TabulatedParticle
from levisim.physics.trap import Trap
from levisim.physics.tweezer import Tweezer


# --------------------------------------------------------------------------------------------------
# #136: DarkFocusTweezer quartic k_ρz, general (θ, gauss_weight), dispersion & tensor εr guard
# --------------------------------------------------------------------------------------------------
@pytest.mark.parametrize('phase_deg, gauss_weight', [
    (180.0, 0.50),
    (150.0, 0.50),
    (180.0, 0.35),
    (135.0, 0.65),
])
def test_dark_focus_quartic_coefficients_match_2d_finite_differences(phase_deg, gauss_weight):
    df = DarkFocusTweezer(
        Power=18 * mW, λ=780 * nm, NA=0.46, n_medium=1.53,
        θ=phase_deg * degrees, gauss_weight=gauss_weight,
    )
    p = Sphere(r=575 * nm, material=Material('s', ρ=2200.0, permittivity=1.45**2))
    kz, krz, kr = df.quartic_coefficients(p)

    # Check exact closed-form dark-focus values at θ=π, gauss_weight=0.5 (k_ρz factor is 8.0, not 4.0)
    if phase_deg == 180.0 and gauss_weight == 0.50:
        V_scale = df.potential_scale(p)
        assert kz == pytest.approx(4.0 * V_scale / df.zR**2, rel=1e-14)
        assert krz == pytest.approx(8.0 * V_scale / (df.w0**2 * df.zR**2), rel=1e-14)
        assert kr == pytest.approx(8.0 * V_scale / df.w0**4, rel=1e-14)

    V = lambda rho, z: float(df.potential(np.array([rho, 0.0, z]), p))
    hz = 1e-8
    hr = 1e-8
    # ∂²V/∂z² at (0, 0)
    kz_fd = (V(0.0, hz) - 2.0 * V(0.0, 0.0) + V(0.0, -hz)) / hz**2
    # -¼ ∂⁴V/(∂ρ²∂z²) at (0, 0)
    d2z = lambda r: (V(r, hz) - 2.0 * V(r, 0.0) + V(r, -hz)) / hz**2
    krz_fd = -0.25 * (d2z(hr) - 2.0 * d2z(0.0) + d2z(-hr)) / hr**2
    # (1/6) ∂⁴V/∂ρ⁴ = 2 ∂²V/∂(ρ²)² at (0, 0), since V(ρ, 0) is an even function of ρ
    dx = 1e-18  # m² (ρ ~ 1 nm, well inside w0 ≈ 540 nm)
    kr_fd = 2.0 * (V(np.sqrt(2.0 * dx), 0.0) - 2.0 * V(np.sqrt(dx), 0.0) + V(0.0, 0.0)) / dx**2

    assert kz == pytest.approx(kz_fd, rel=2e-3)
    assert krz == pytest.approx(krz_fd, rel=5e-3)
    assert kr == pytest.approx(kr_fd, rel=1e-4)


def test_dark_focus_evaluates_permittivity_at_beam_wavelength_and_guards_tensor():
    df = DarkFocusTweezer(Power=18 * mW, λ=780 * nm, NA=0.46, n_medium=1.53)
    p_1064 = Sphere(r=575 * nm, material=FUSED_SILICA, λ=1064 * nm)
    p_780 = Sphere(r=575 * nm, material=FUSED_SILICA, λ=780 * nm)
    assert df.refractive_index_ratio(p_1064) == pytest.approx(df.refractive_index_ratio(p_780), rel=1e-14)
    assert df.potential_scale(p_1064) == pytest.approx(df.potential_scale(p_780), rel=1e-14)
    # Confirm FUSED_SILICA actually differs between 780 nm and 1064 nm
    assert FUSED_SILICA.εr(780 * nm) != pytest.approx(FUSED_SILICA.εr(1064 * nm), rel=1e-4)

    # Isotropic 3×3 tensor permittivity works; anisotropic tensor raises ValueError
    iso_mat = Material('iso_tensor', ρ=2200.0, permittivity=1.45**2 * np.eye(3))
    p_iso = Sphere(r=575 * nm, material=iso_mat)
    p_scalar = Sphere(r=575 * nm, material=Material('s', ρ=2200.0, permittivity=1.45**2))
    assert df.potential_scale(p_iso) == pytest.approx(df.potential_scale(p_scalar), rel=1e-14)

    p_aniso = Sphere(r=575 * nm, material=VATERITE)
    with pytest.raises(ValueError, match='isotropic'):
        df.potential_scale(p_aniso)


# --------------------------------------------------------------------------------------------------
# #137: Trap.T_eff & Trap.theory FDT with EddyCurrentDamping / PaulTrap; finite_size_torque scope
# --------------------------------------------------------------------------------------------------
def test_trap_t_eff_and_theory_satisfy_fdt_with_eddy_current_and_paul_noise():
    mat = Material('conductor', ρ=2260.0, permittivity=2.1, χ_m=-4.5e-4, conductivity=2.5e5)
    grad = LocalFieldExpansion(gradient=np.diag([100.0, 100.0, -200.0]))
    eddy = EddyCurrentDamping(grad, temperature=300.0)
    particle = Sphere(r=50 * μm, material=mat)
    trap = Trap(particle=particle, gas=Gas(P=1e-9 * mbar, T=300.0), fields=[Tweezer(), eddy])

    for axis in 'xyz':
        assert trap.T_eff[axis] == pytest.approx(300.0, rel=1e-12)

    # Two-bath weighted FDT when conductor temperature != gas temperature
    eddy_cold = EddyCurrentDamping(grad, temperature=4.0)
    trap_cold = Trap(particle=particle, gas=Gas(P=1e-5 * mbar, T=300.0), fields=[Tweezer(), eddy_cold])
    Γ_eddy = eddy_cold.damping_rates(particle)
    for i, axis in enumerate('xyz'):
        expected_T = (300.0 * trap_cold.Γth + 4.0 * Γ_eddy[i]) / (trap_cold.Γth + Γ_eddy[i])
        assert trap_cold.T_eff[axis] == pytest.approx(expected_T, rel=1e-12)

    # Trap.theory includes per-axis EddyCurrentDamping force noise and satisfies equipartition
    theory = trap.theory
    S_eddy = np.diag(eddy.noise(particle))
    assert theory.Sffx == pytest.approx(2.0 * (trap.Sth_j['x'] + S_eddy[0]), rel=1e-12)
    assert theory.Sffz == pytest.approx(2.0 * (trap.Sth_j['z'] + S_eddy[2]), rel=1e-12)
    # Integrated one-sided PSD ∫_0^∞ S_jj(f) df = Sff_j / (4 m² Γ_j Ω_j²) = kB T_eff / (m Ω_j²)
    for axis, Sff, Γ, Ω in (
        ('x', theory.Sffx, trap.Γx, trap.Ωx),
        ('z', theory.Sffz, trap.Γz, trap.Ωz),
    ):
        var_from_theory = Sff / (4.0 * particle.m**2 * Γ * Ω**2)
        assert var_from_theory == pytest.approx(kB * trap.T_eff[axis] / (particle.m * Ω**2), rel=1e-12)
    theory.one_sided = False
    assert theory.Sffz == pytest.approx(trap.Sth_j['z'] + S_eddy[2], rel=1e-12)

    # PaulTrap electrode noise enters T_eff and theory iff noise_in_simulation=True
    p_chg = Sphere(r=100 * nm, charge=500)
    paul_noisy = PaulTrap.ring(
        200.0, 20 * kHz, r0=1 * mm, voltage_noise_psd=(1e-6)**2, noise_distances=1 * mm,
        noise_in_simulation=True,
    )
    trap_paul = Trap(fields=[paul_noisy], particle=p_chg, gas=Gas(P=1e-7 * mbar, T=300.0))
    S_paul = np.diag(paul_noisy.noise(p_chg))
    assert trap_paul.T_eff['x'] == pytest.approx(
        (trap_paul.Sth_j['x'] + S_paul[0]) / (2.0 * p_chg.m * kB * trap_paul.Γx), rel=1e-12,
    )
    assert trap_paul.T_eff['x'] > 300.0
    assert trap_paul.theory.Sffx == pytest.approx(2.0 * (trap_paul.Sth_j['x'] + S_paul[0]), rel=1e-12)

    paul_quiet = PaulTrap.ring(
        200.0, 20 * kHz, r0=1 * mm, voltage_noise_psd=(1e-6)**2, noise_distances=1 * mm,
        noise_in_simulation=False,
    )
    trap_quiet = Trap(fields=[paul_quiet], particle=p_chg, gas=Gas(P=1e-7 * mbar, T=300.0))
    assert trap_quiet.T_eff['x'] == pytest.approx(300.0, rel=1e-12)


def test_finite_size_torque_restricted_to_optical_gradient_elements():
    q_tilt = axis_angle_quaternion('x', 0.4)
    sph = Spheroid(75 * nm, 150 * nm, charge=100, orientation=q_tilt)
    paul = PaulTrap.linear(150.0, 20 * kHz, r0=1 * mm, U_endcap=5.0)

    trap_paul = Trap(fields=[paul], particle=sph, gas=Gas(P=1e-6 * mbar))
    assert trap_paul.finite_size_torque is False
    np.testing.assert_array_equal(trap_paul.static_torque, np.zeros(3))
    np.testing.assert_array_equal(trap_paul.torque_stiffness_tensor, np.zeros((3, 3)))

    # Even if explicitly opted in on a pure Paul trap, stiffness source is optical-only (zero)
    trap_paul_forced = Trap(fields=[paul], particle=sph, gas=Gas(P=1e-6 * mbar), finite_size_torque=True)
    np.testing.assert_array_equal(trap_paul_forced.static_torque, np.zeros(3))
    np.testing.assert_array_equal(trap_paul_forced.torque_stiffness_tensor, np.zeros((3, 3)))

    # Hybrid Tweezer + PaulTrap: finite_size_torque uses only the optical stiffness
    tw = Tweezer()
    trap_opt = Trap(fields=[tw], particle=sph, gas=Gas(P=1e-6 * mbar))
    trap_hyb = Trap(fields=[tw, paul], particle=sph, gas=Gas(P=1e-6 * mbar))
    assert trap_hyb.finite_size_torque is True
    np.testing.assert_allclose(trap_hyb.finite_size_tensors[0], trap_opt.finite_size_tensors[0], rtol=1e-14)

    # DarkFocusTweezer + non-spherical particle with radius: optical gradient element enables finite_size_torque
    dft = DarkFocusTweezer()
    sph_df = Spheroid(575 * nm, 400 * nm, material=Material('s', ρ=2200.0, permittivity=1.45**2))
    sph_df.r = sph_df.equivalent_radius
    trap_df = Trap(fields=[dft], particle=sph_df)
    assert trap_df.finite_size_torque is True


# --------------------------------------------------------------------------------------------------
# #148: z_eq_exact closed-form quadratic, empty fields equilibrium, Gas(P=0, T=0)
# --------------------------------------------------------------------------------------------------
def test_z_eq_exact_closed_form_near_escape_and_untrapped():
    # Near escape limit where both roots lie in (0, zR) and old [0, zR] brentq falsely raised
    tw = Tweezer(wx0=0.45 * μm, wy0=0.45 * μm)
    trap_near = Trap(tweezer=tw, bead=Bead(r=170 * nm))
    z_eq = trap_near.z_eq_exact
    assert z_eq / tw.zR == pytest.approx(0.7513, abs=2e-3)
    residual = trap_near.Ftwz(0.0, 0.0, z_eq) + trap_near.F_scattering(0.0, 0.0, z_eq)
    assert abs(residual) < 1e-13 * trap_near.F_scattering(0.0, 0.0, 0.0)

    # Past blowout (discriminant < 0): clean ValueError mentioning untrapped
    trap_escaped = Trap(tweezer=tw, bead=Bead(r=250 * nm))
    with pytest.raises(ValueError, match='untrapped'):
        _ = trap_escaped.z_eq_exact

    # Repulsive Re(α_eff) <= 0: untrapped
    rep_mat = Material('rep', ρ=2000.0, permittivity=0.5)
    trap_rep = Trap(tweezer=tw, bead=Sphere(r=50 * nm, material=rep_mat))
    with pytest.raises(ValueError, match='untrapped'):
        _ = trap_rep.z_eq_exact


def test_empty_fields_find_equilibrium_and_zero_gas_pressure_temperature():
    trap_empty = Trap(fields=[], linearisation_point='equilibrium')
    np.testing.assert_allclose(trap_empty.linearisation_point, np.zeros(3), atol=1e-15)

    # Gas(P=0, T=0) must return Γth == 0.0, not NaN
    vac_zero = Gas(P=0.0, T=0.0)
    trap_sphere = Trap(gas=vac_zero)
    assert trap_sphere.Γth == 0.0
    assert trap_sphere.Γth_2 == 0.0
    assert trap_sphere.Γth_3 == 0.0
    assert trap_sphere.Γth_j == {'x': 0.0, 'y': 0.0, 'z': 0.0}

    trap_spheroid = Trap(particle=Spheroid(150 * nm, 50 * nm), gas=vac_zero)
    assert trap_spheroid.Γth == 0.0
    assert trap_spheroid.Γth_j == {'x': 0.0, 'y': 0.0, 'z': 0.0}

    with pytest.raises(ValueError, match='temperature'):
        _ = Trap(gas=Gas(P=1e-3 * mbar, T=0.0)).Γth


def test_trap_and_tweezer_docstrings_and_units():
    trap = Trap()
    assert 'Fx_SQL =' in trap.info_str and 'N/√Hz' in trap.info_str
    assert '[N/√Hz]' in Trap.Fj_SQL.fget.__doc__
    assert '|α_eff|' in Trap.photon_recoil_heating_rates.fget.__doc__
    assert 'Re(α_eff)' not in Trap.photon_recoil_heating_rates.fget.__doc__
    assert '|α_eff|' in Tweezer.noise.__doc__
    assert 'Re α_eff' not in Tweezer.noise.__doc__
    assert 'Phys. Rev. Research 3, 023071 (2021)' in Trap.z_eq.fget.__doc__
    assert 'arXiv:2012.15822' not in Trap.z_eq.fget.__doc__


# --------------------------------------------------------------------------------------------------
# #138: TabulatedParticle, spherical Ellipsoid/Spheroid, FocussingOptics, GOLD conductivity
# --------------------------------------------------------------------------------------------------
def test_tabulated_particle_dispersion_and_dipole_moment():
    tp_table = TabulatedParticle(
        mass=3.9e-18,
        inertia=np.eye(3) * 1e-32,
        polarisability={'λ': [1064 * nm, 1550 * nm], 'α': [1e-33 * np.eye(3), 2e-33 * np.eye(3)]},
        λ=1064 * nm,
        dipole_moment=[1e-29, 0.0, 0.0],
    )
    k_1550 = 2 * π / (1550 * nm)
    α_eff = tp_table.effective_polarisability_along(np.array([0.0, 1.0, 0.0]), k_1550)
    expected = 2e-33 / (1.0 - 1j * (k_1550**3 / (6 * π * ε0)) * 2e-33)
    assert α_eff == pytest.approx(expected, rel=1e-14, abs=0.0)
    np.testing.assert_allclose(tp_table.dipole_moment, [1e-29, 0.0, 0.0])

    # Round-trip through to_dict and from_particle preserves dipole_moment
    rebuilt = TabulatedParticle(**tp_table.to_dict())
    np.testing.assert_allclose(rebuilt.dipole_moment, [1e-29, 0.0, 0.0])
    from_sph = TabulatedParticle.from_particle(Sphere(r=60 * nm, dipole_moment=[0.0, 2e-29, 0.0]))
    np.testing.assert_allclose(from_sph.dipole_moment, [0.0, 2e-29, 0.0])

    # Callable polarisability also resolves wavelength from k
    tp_fn = TabulatedParticle(
        mass=3.9e-18,
        inertia=np.eye(3) * 1e-32,
        polarisability=lambda lam: (1e-33 * (lam / (1064 * nm))) * np.eye(3),
        λ=1064 * nm,
    )
    α_fn = tp_fn.effective_polarisability_along(np.array([0.0, 1.0, 0.0]), k_1550)
    α0_1550 = 1e-33 * (1550 / 1064)
    expected_fn = α0_1550 / (1.0 - 1j * (k_1550**3 / (6 * π * ε0)) * α0_1550)
    assert α_fn == pytest.approx(expected_fn, rel=1e-14, abs=0.0)


def test_spherical_ellipsoid_and_spheroid_match_sphere_dispersion():
    k_633 = 2 * π / (633 * nm)
    e_y = np.array([0.0, 1.0, 0.0])
    sph = Sphere(r=50 * nm, material=GOLD, λ=1064 * nm)
    ell = Ellipsoid(50 * nm, 50 * nm, 50 * nm, material=GOLD, λ=1064 * nm)
    sphd = Spheroid(50 * nm, 50 * nm, material=GOLD, λ=1064 * nm)

    α_sph = sph.effective_polarisability_along(e_y, k_633)
    assert ell.effective_polarisability_along(e_y, k_633) == pytest.approx(α_sph, rel=1e-14, abs=0.0)
    assert sphd.effective_polarisability_along(e_y, k_633) == pytest.approx(α_sph, rel=1e-14, abs=0.0)


def test_focussing_optics_x_polarisation_dispersion_and_medium_index():
    # x-polarised beam must read x-axis polarisability, not y-axis particle.α
    fo_vac = FocussingOptics(n=1.0, λ=1064 * nm)
    ell = Ellipsoid(40 * nm, 80 * nm, 120 * nm)
    α_x = ell.effective_polarisability_along(np.array([1.0, 0.0, 0.0]), fo_vac.k)
    α_y = ell.effective_polarisability_along(np.array([0.0, 1.0, 0.0]), fo_vac.k)
    assert α_x != pytest.approx(α_y, rel=0.05, abs=0.0)
    assert fo_vac._resolve_polarisability(particle=ell) == pytest.approx(α_x, rel=1e-14, abs=0.0)

    # Dispersion: GOLD sphere at λ_particle=1064 nm evaluated by 633 nm optics
    fo_633 = FocussingOptics(n=1.0, λ=633 * nm)
    gold_1064 = Sphere(r=50 * nm, material=GOLD, λ=1064 * nm)
    gold_633 = Sphere(r=50 * nm, material=GOLD, λ=633 * nm)
    assert fo_633._resolve_polarisability(particle=gold_1064) == pytest.approx(
        fo_633._resolve_polarisability(particle=gold_633), rel=1e-14, abs=0.0,
    )

    # Medium refractive index n = 1.33: Fresnel number, radiative reaction, and F_scattering
    fo_med = FocussingOptics(n=1.33, NA=0.77, λ=1064 * nm)
    assert fo_med.Fresnel_number == pytest.approx(
        fo_med.aperture_radius**2 / (fo_med.focal_length * (fo_med.λ / fo_med.n)), rel=1e-14,
    )
    bead = Bead(r=50 * nm)
    α_med = fo_med._resolve_polarisability(particle=bead)
    expected_α_med = bead.α / (1.0 - 1j * (fo_med.k**3 / (6 * π * ε0 * fo_med.n**2)) * bead.α)
    assert α_med == pytest.approx(expected_α_med, rel=1e-14, abs=0.0)
    # Optical theorem in medium n: σ_ext = k Im(α)/(ε0 n²) == σ_sca = k⁴ |α|²/(6π ε0² n⁴)
    σ_ext = fo_med.k * np.imag(α_med) / (ε0 * fo_med.n**2)
    σ_sca = fo_med.k**4 * abs(α_med)**2 / (6 * π * ε0**2 * fo_med.n**4)
    assert σ_ext == pytest.approx(σ_sca, rel=1e-14)
    # F_scattering = (n σ_ext / c) * S == 0.5 * k * Im(α_med) * |E|² for S = 0.5 * n * ε0 * c * |E|²
    E_sq = 1e14
    S_val = 0.5 * fo_med.n * ε0 * c * E_sq
    assert fo_med.F_scattering(S_val, particle=bead) == pytest.approx(0.5 * fo_med.k * np.imag(α_med) * E_sq, rel=1e-14)


def test_gold_has_dc_conductivity_for_eddy_current_damping():
    assert GOLD.conductivity == pytest.approx(4.52e7, rel=1e-6)
    eddy = EddyCurrentDamping(LocalFieldExpansion(gradient=np.diag([100.0, 100.0, -200.0])))
    rates = eddy.damping_rates(Sphere(r=50 * μm, material=GOLD))
    assert np.all(rates > 0) and rates[2] == pytest.approx(4.0 * rates[0], rel=1e-14)


# --------------------------------------------------------------------------------------------------
# #151: Mathieu pure DC axis (q == 0, a > 0) & UniformElectricField optical-vs-DC warning
# --------------------------------------------------------------------------------------------------
def test_mathieu_pure_dc_axis_q_zero_for_arbitrary_positive_a():
    for a in (0.25, 1.0, 2.0, 4.0, 6.2533, 50.0):
        assert mathieu_first_region_stable(a, 0.0) is True
        assert mathieu_characteristic_exponent(a, 0.0) == pytest.approx(np.sqrt(a), rel=1e-14)
        for order in ('lowest', 'next', 'exact'):
            assert mathieu_secular_beta(a, 0.0, order) == pytest.approx(np.sqrt(a), rel=1e-14)

    for a in (0.0, -0.5):
        assert mathieu_first_region_stable(a, 0.0) is False
        assert np.isnan(mathieu_characteristic_exponent(a, 0.0))

    # Hybrid linear Paul trap with strong optical axial stiffness (a_z > 1, q_z = 0)
    p = Sphere(r=100 * nm, charge=500)
    f_rf = 20e3
    Ω_rf = f_rf * Hz
    V_rf = 0.2 * p.m * (1 * mm)**2 * Ω_rf**2 / (2 * p.q)
    paul = PaulTrap.linear(V_rf, Ω_rf, r0=1 * mm, U_endcap=1.0)
    K_opt = np.diag([0.0, 0.0, p.m * (25e3 * Hz)**2])
    rep = paul.report(p, extra_stiffness=K_opt)
    assert rep['q'][2] == 0.0 and rep['a'][2] > 6.0
    assert rep['stable_axes'] == (True, True, True)
    assert rep['stable'] is True
    assert rep['Ω_exact'][2] == pytest.approx(np.sqrt(rep['a'][2]) * Ω_rf / 2, rel=1e-12)


def test_uniform_electric_field_warns_once_on_optical_permittivity():
    field = UniformElectricField((1e4, 0.0, 0.0))
    sph = Spheroid(150 * nm, 50 * nm, charge=0)

    with pytest.warns(UserWarning, match='optical permittivity'):
        _ = field.torque((0.0, 0.0, 0.0), 0.0, sph)

    # Second call on the same instance does not re-warn
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter('always')
        _ = field.torque((0.0, 0.0, 0.0), 0.0, sph)
    assert not caught

    # Isotropic sphere does not warn; opt-out flag suppresses warning
    field_iso = UniformElectricField((1e4, 0.0, 0.0))
    with warnings.catch_warnings(record=True) as caught_iso:
        warnings.simplefilter('always')
        _ = field_iso.force((0.0, 0.0, 0.0), 0.0, Sphere(r=100 * nm, charge=10))
    assert not caught_iso

    field_quiet = UniformElectricField((1e4, 0.0, 0.0), warn_optical_permittivity=False)
    with warnings.catch_warnings(record=True) as caught_quiet:
        warnings.simplefilter('always')
        _ = field_quiet.torque((0.0, 0.0, 0.0), 0.0, sph)
    assert not caught_quiet
