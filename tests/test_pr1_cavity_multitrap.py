"""
Regression tests for PR 1 cavity, MultiTrap, decoherence, two-tone, and Gaussian-state fixes
(#135, #147, #149, #150, and Cavity/Dimension minor fixes from #154).
"""
import numpy as np
import pytest

from levisim.analysis.gaussian_states import (
    is_physical,
    log_negativity,
    mean_phonon_numbers,
    rotate_transverse_axes,
    symplectic_eigenvalues,
)
from levisim.core.constants import kB, π
from levisim.core.units import Hz, K, cm, degrees, kHz, mbar, nm
from levisim.multiphysics.decoherence import decoherence_budget
from levisim.multiphysics.enums.quantum_linear_theory_method import QuantumLinearTheoryMethod as QLT
from levisim.multiphysics.multitrap import MultiTrap
from levisim.multiphysics.output_modes import (
    QuadratureSystem,
    cascade_lorentzian_filter,
    lorentzian_filter,
    output_mode_covariance,
)
from levisim.multiphysics.quadrature_squeezing import (
    output_quadrature_spectra,
    phase_noise_averaged,
    steady_state_covariance_with_noise,
)
from levisim.multiphysics.two_tone import (
    analytic_optimum,
    quantum_cooperativity,
    two_tone_rwa_steady_state,
)
from levisim.physics import Bead, Cavity, Ellipsoid, Tweezer


# ----------------------------------------------------------------------------------------------
# #135 (PC-C4): tweezer_phase_sign_convention = -1 consistency in 3D & off-node
# ----------------------------------------------------------------------------------------------
def test_sign_convention_preserves_z_phase_at_zero_tweezer_phase():
    """#135: sign=-1 must not negate fixed Φ_{z,CS} = +π/2 at φ=0; spectra must match sign=+1."""
    common = dict(
        num_traps=1,
        Cartesian_axes_per_trap=3,
        tweezers=[Tweezer(θ=45 * degrees, φ=0.0)],
        beads=[Bead(r=60.1 * nm, Φ=0.25 * π)],
        gas_kwargs={'P': 1e-6 * mbar, 'T': 300 * K},
        cavity_kwargs={'Δ': -450 * kHz, 'L': 0.96 * cm, 'Finesse': 40_000},
        ω_range=np.linspace(20, 180, 25) * kHz,
        load_in_power_series=False,
    )
    mt_plus = MultiTrap(tweezer_phase_sign_convention=+1, **common)
    mt_minus = MultiTrap(tweezer_phase_sign_convention=-1, **common)

    for label in ('x1', 'y1', 'z1'):
        assert mt_minus.dimensions[label].G == pytest.approx(mt_plus.dimensions[label].G, rel=1e-14)
        assert mt_minus.dimensions[label].φ_coupling == pytest.approx(mt_plus.dimensions[label].φ_coupling, rel=1e-14)

    for method in (QLT.LINEAR_AMPLIFIER_MODEL, QLT.ANALYTIC_INSIDE_CAVITY):
        _, s_plus = mt_plus.all_position_power_spectra(method)
        _, s_minus = mt_minus.all_position_power_spectra(method)
        for label in ('x1', 'y1', 'z1'):
            np.testing.assert_allclose(s_minus[label], s_plus[label], rtol=1e-12)


def test_sign_convention_minus_matches_negated_tweezer_phases_in_3d_off_node():
    """#135: sign=-1 with phases {φ_n} must match sign=+1 with {-φ_n} across G, static α_n, dispersive_G, and PSDs."""
    def make(sign, phis):
        return MultiTrap(
            num_traps=2,
            Cartesian_axes_per_trap=3,
            tweezers=[Tweezer(θ=45 * degrees, φ=phis[0]), Tweezer(θ=45 * degrees, φ=phis[1])],
            beads=[Bead(r=60.1 * nm, Φ=0.25 * π), Bead(r=62.0 * nm, Φ=0.30 * π)],
            gas_kwargs={'P': 1e-5 * mbar, 'T': 300 * K},
            cavity_kwargs={'Δ': -450 * kHz, 'L': 0.96 * cm, 'Finesse': 40_000},
            ω_range=np.linspace(20, 180, 15) * kHz,
            tweezer_phase_sign_convention=sign,
            load_in_power_series=False,
        )

    mt_minus = make(-1, (0.0, 40 * degrees))
    mt_plus_neg = make(+1, (0.0, -40 * degrees))

    assert complex(mt_minus.cavity.αR, mt_minus.cavity.αI) == pytest.approx(
        complex(mt_plus_neg.cavity.αR, mt_plus_neg.cavity.αI), rel=1e-13
    )
    for label, dim_m in mt_minus.dimensions.items():
        dim_p = mt_plus_neg.dimensions[label]
        assert dim_m.G == pytest.approx(dim_p.G, rel=1e-13)
        assert dim_m.g * np.exp(1j * dim_m.φ_coupling) == pytest.approx(dim_m.G, rel=1e-13)
        assert dim_m.gxy == pytest.approx(dim_p.gxy, rel=1e-13)
        assert dim_m.gxz == pytest.approx(dim_p.gxz, rel=1e-13)
        assert dim_m.gyz == pytest.approx(dim_p.gyz, rel=1e-13)

    for method in (QLT.LINEAR_AMPLIFIER_MODEL, QLT.ANALYTIC_INSIDE_CAVITY):
        np.testing.assert_allclose(
            mt_minus.homodyne_spectrum(method),
            mt_plus_neg.homodyne_spectrum(method),
            rtol=1e-11,
        )


# ----------------------------------------------------------------------------------------------
# #147 (AP-B1, PC-M9, PC-M10, dropped_axis_couplings)
# ----------------------------------------------------------------------------------------------
def test_multitrap_scalar_list_omega_range():
    """#147 (AP-B1): MultiTrap(ω_range=[100*kHz, 200*kHz]) must work without concatenate ValueError."""
    mt = MultiTrap(
        num_traps=1,
        Cartesian_axes_per_trap=1,
        ω_range=[100 * kHz, 200 * kHz],
        toy_params={'Ω_model': 'custom', 'toy_Ωjn_dict': {'x1': 150 * kHz}, 'toy_gx': -10 * kHz},
        load_in_power_series=False,
    )
    np.testing.assert_allclose(mt.ω_range, [100 * kHz, 200 * kHz])
    hom = mt.homodyne_spectrum(QLT.LINEAR_AMPLIFIER_MODEL)
    assert hom.shape == (2,)
    assert np.all(np.isfinite(hom))


def test_brownian_bath_homodyne_and_heterodyne_no_assert():
    """#147 (PC-M9): homodyne_and_heterodyne_spectra must not raise AssertionError under brownian_bath=True."""
    mt = MultiTrap(
        num_traps=1,
        Cartesian_axes_per_trap=1,
        brownian_bath=True,
        toy_params={
            'Ω_model': 'custom',
            'toy_Ωjn_dict': {'x1': 100 * kHz},
            'use_Γ_formula': False,
            'Γjn_dict': {'x1': 5 * kHz},
            'gjn_dict': {'x1': -20 * kHz},
            'T': 1e-6 * K,
        },
        cavity_kwargs={'Δ': -100 * kHz, 'κ': 80 * kHz},
        ω_range=np.linspace(-150, 150, 41) * kHz,
        load_in_power_series=False,
    )
    hom, het = mt.homodyne_and_heterodyne_spectra(QLT.LINEAR_AMPLIFIER_MODEL)
    assert hom.shape == het.shape == (41,)
    assert np.all(np.isfinite(hom)) and np.all(np.isfinite(het))


def test_toy_params_T_recomputes_toy_vth():
    """#147 (PC-M10): overriding toy_params['T'] must recompute toy_vth from toy_T, not gas.T."""
    mt = MultiTrap(
        num_traps=1,
        Cartesian_axes_per_trap=1,
        gas_kwargs={'P': 1e-5 * mbar, 'T': 300 * K},
        toy_params={'Ω_model': 'custom', 'toy_Ωjn_dict': {'x1': 150 * kHz}, 'T': 10 * K},
        ω_range=[150 * kHz],
        load_in_power_series=False,
    )
    expected_vth = np.sqrt(8 * kB * (10 * K) / (π * mt.gas.m))
    assert mt.toy_vth == pytest.approx(expected_vth, rel=1e-14)
    # Explicit vth override must still win
    mt_custom = MultiTrap(
        num_traps=1,
        Cartesian_axes_per_trap=1,
        gas_kwargs={'P': 1e-5 * mbar, 'T': 300 * K},
        toy_params={'Ω_model': 'custom', 'toy_Ωjn_dict': {'x1': 150 * kHz}, 'T': 10 * K, 'vth': 500.0},
        ω_range=[150 * kHz],
        load_in_power_series=False,
    )
    assert mt_custom.toy_vth == pytest.approx(500.0)


def test_dropped_axis_couplings_matches_full_3d_with_tweezer_phases():
    """#147: dropped_axis_couplings must apply e^{i·sign·φ_n} consistently with ᾱ."""
    common = dict(
        num_traps=2,
        tweezers=[Tweezer(θ=45 * degrees, φ=0.0), Tweezer(θ=45 * degrees, φ=90 * degrees)],
        beads=[Bead(r=60.1 * nm, Φ=0.25 * π), Bead(r=60.1 * nm, Φ=0.25 * π)],
        gas_kwargs={'P': 1e-5 * mbar, 'T': 300 * K},
        cavity_kwargs={'Δ': -450 * kHz, 'L': 0.96 * cm, 'Finesse': 40_000},
        ω_range=[100 * kHz],
        load_in_power_series=False,
    )
    mt_1d = MultiTrap(Cartesian_axes_per_trap=1, dropped_axis_warning=False, **common)
    mt_3d = MultiTrap(Cartesian_axes_per_trap=3, **common)
    dropped = mt_1d.dropped_axis_couplings()
    for label in ('y1', 'z1', 'y2', 'z2'):
        assert dropped[label][0] == pytest.approx(abs(mt_3d.dimensions[label].G), rel=1e-12)


# ----------------------------------------------------------------------------------------------
# #149 (PC-M1, PC-M2, PC-m10): decoherence_budget on librations & two_tone cooperativity/optimum
# ----------------------------------------------------------------------------------------------
def test_decoherence_budget_handles_librational_modes():
    """#149 (PC-M1): decoherence_budget must use libration_recoil_heating_rates and not apply translational formulas to I."""
    # Longest semi-axis b along y (tweezer polarisation) so α and γ librations are stably aligned
    ell = Ellipsoid(a=50 * nm, b=80 * nm, c=65 * nm, Φ=0.25 * π, charge=50)
    mt = MultiTrap(
        num_traps=1,
        Cartesian_axes_per_trap=('x', 'y', 'z', 'α', 'γ'),
        beads=[ell],
        tweezers=[Tweezer(θ=45 * degrees)],
        gas_kwargs={'P': 1e-6 * mbar, 'T': 300 * K},
        cavity_kwargs={'Δ': -200 * kHz, 'L': 1.0 * cm, 'Finesse': 30_000},
        ω_range=[100 * kHz],
        photon_recoil=True,
        load_in_power_series=False,
    )
    budget = decoherence_budget(mt, electric_field_noise=1e-6)
    for label in ('α1', 'γ1'):
        assert label in budget
        assert budget[label]['photon_recoil'] == pytest.approx(mt.recoil_heating_rate_dict[label], rel=1e-13)
        assert budget[label]['blackbody_scattering'] == 0.0
        assert budget[label]['blackbody_emission'] == 0.0
        assert budget[label]['blackbody_absorption'] == 0.0
        assert budget[label]['electric_field_noise'] == 0.0
        assert budget[label]['total'] == pytest.approx(budget[label]['gas'] + budget[label]['photon_recoil'], rel=1e-13)
    # Translational modes still get electric field noise (blackbody is sphere-only via particle.r)
    assert budget['x1']['electric_field_noise'] > 0


def test_two_tone_quantum_cooperativity_includes_photon_recoil():
    """#149 (PC-M2): quantum_cooperativity must include recoil_heating_rate_dict when photon_recoil=True."""
    common = dict(
        num_traps=1,
        Cartesian_axes_per_trap=2,
        tweezers=[Tweezer(θ=45 * degrees)],
        beads=[Bead(r=60.1 * nm, Φ=0.5 * π)],
        gas_kwargs={'P': 1e-9 * mbar, 'T': 300 * K},
        cavity_kwargs={'Δ': -150 * kHz, 'L': 1.0 * cm, 'Finesse': 40_000},
        ω_range=[100 * kHz],
        load_in_power_series=False,
    )
    mt_no_rec = MultiTrap(photon_recoil=False, **common)
    mt_rec = MultiTrap(photon_recoil=True, **common)

    C_no_rec = quantum_cooperativity(mt_no_rec, include_lorentzian=False)
    C_rec = quantum_cooperativity(mt_rec, include_lorentzian=False)
    # At 1e-9 mbar, photon recoil dominates over gas heating by >10x
    assert C_no_rec > 10 * C_rec
    # Exact check against manual formula
    dims = [mt_rec.dimensions['x1'], mt_rec.dimensions['y1']]
    mean_G2 = np.mean([abs(d.G) ** 2 for d in dims])
    mean_heat = np.mean([d.Γ * d.noise_phonons_exact + mt_rec.recoil_heating_rate_dict[d.label] for d in dims])
    assert C_rec == pytest.approx(4 * mean_G2 / (mt_rec.cavity.κ * mean_heat), rel=1e-14)


def test_two_tone_analytic_optimum_large_cooperativity_closed_form():
    """#149 (PC-m10): analytic_optimum must use exact closed form and never clip at r=4."""
    C = 1e10
    r_p, E_p = analytic_optimum(C, fixed_total_power=True)
    assert r_p == pytest.approx(0.25 * np.log1p(C), rel=1e-14)
    assert r_p > 5.0
    assert E_p == pytest.approx(np.log(C / (2 * np.sqrt(1 + C))), rel=1e-14)

    r_r, E_r = analytic_optimum(C, fixed_total_power=False)
    assert r_r == pytest.approx(0.25 * np.log1p(2 * C), rel=1e-14)
    assert E_r == pytest.approx(np.log(C / (1 + np.sqrt(1 + 2 * C))), rel=1e-14)


def test_two_tone_rwa_steady_state_brownian_bath_physical():
    """#149 (PC-m10): two_tone_rwa_steady_state on a brownian_bath=True MultiTrap stays physical."""
    mt = MultiTrap(
        num_traps=1,
        Cartesian_axes_per_trap=2,
        brownian_bath=True,
        toy_params={
            'Ω_model': 'custom',
            'toy_Ωjn_dict': {'x1': 122 * kHz, 'y1': 109 * kHz},
            'use_Γ_formula': False,
            'Γjn_dict': {'x1': 100 * Hz, 'y1': 100 * Hz},
            'gjn_dict': {'x1': -10 * kHz, 'y1': -10 * kHz},
            'T': 1e-6 * K,
        },
        cavity_kwargs={'κ': 60 * kHz, 'Δ': -115 * kHz},
        ω_range=[100 * kHz],
        load_in_power_series=False,
    )
    stable, V, Vm = two_tone_rwa_steady_state(mt, ratio=0.4)
    assert stable
    assert is_physical(V)
    assert is_physical(Vm)


# ----------------------------------------------------------------------------------------------
# #150 (PC-M4, PC-M5, PC-M6, PC-m3): Gaussian states, output modes, quadrature squeezing
# ----------------------------------------------------------------------------------------------
def test_rotate_transverse_axes_renormalisation_and_conditioning():
    """#150 (PC-M4): rotate_transverse_axes must renormalise via S_new^{-1}, keeping vacuum=I at φ=0."""
    Ω1, Ω2 = 122.17 * kHz, 109.37 * kHz
    V0 = rotate_transverse_axes(np.eye(4), Ω1, Ω2, 0.0)
    np.testing.assert_allclose(V0, np.eye(4), atol=1e-14)
    assert np.linalg.cond(V0) == pytest.approx(1.0, rel=1e-12)
    np.testing.assert_allclose(mean_phonon_numbers(V0), [0.0, 0.0], atol=1e-14)

    V45 = rotate_transverse_axes(np.eye(4), Ω1, Ω2, π / 4)
    assert is_physical(V45)
    assert np.linalg.cond(V45) < 10.0
    assert log_negativity(V45) == pytest.approx(0.5 * abs(np.log(Ω1 / Ω2)), rel=1e-12)


def test_output_mode_covariance_mirrors_breakpoints_and_splits_tan():
    """#150 (PC-M5): output_mode_covariance must match exact cascade_lorentzian_filter on narrow resonance."""
    mt = MultiTrap(
        num_traps=1,
        Cartesian_axes_per_trap=1,
        toy_params={
            'Ω_model': 'custom',
            'toy_Ωjn_dict': {'x1': 150 * kHz},
            'use_Γ_formula': False,
            'Γjn_dict': {'x1': 10 * Hz},
            'gjn_dict': {'x1': -15 * kHz},
            'T': 300 * K,
        },
        cavity_kwargs={'κ': 80 * kHz, 'Δ': -150 * kHz},
        ω_range=[150 * kHz],
        load_in_power_series=False,
    )
    sys = QuadratureSystem.from_multitrap(mt)
    center, width = 150 * kHz, 40 * kHz
    cascaded = cascade_lorentzian_filter(sys, 'cavity', center, width, η=0.5)
    V_full = cascaded.steady_state_covariance()
    order = [*cascaded.quadrature_indices('filter'), *cascaded.quadrature_indices('x1')]
    V_exact = V_full[np.ix_(order, order)]
    V_num = output_mode_covariance(sys, 'cavity', lorentzian_filter(center, width), η=0.5, extra_breakpoints=(150 * kHz,))
    np.testing.assert_allclose(V_num, V_exact, rtol=1e-5, atol=1e-6)


def test_quadrature_squeezing_force_noise_physical_and_phase_noise_overflow_safe():
    """#150 (PC-M6, PC-m3): uncoupled noise='force' satisfies uncertainty at low Q/n; phase_noise_averaged safe at σ²=800."""
    m0 = MultiTrap(
        num_traps=1,
        Cartesian_axes_per_trap=1,
        toy_params={
            'Ω_model': 'custom',
            'toy_Ωjn_dict': {'x1': 100 * kHz},
            'use_Γ_formula': False,
            'Γjn_dict': {'x1': 10 * kHz},
            'gjn_dict': {'x1': 0.0},
            'T': 1e-9 * K,
        },
        cavity_kwargs={'κ': 80 * kHz, 'Δ': -100 * kHz},
        ω_range=[100 * kHz],
        load_in_power_series=False,
    )
    V = steady_state_covariance_with_noise(m0, noise='force')
    assert is_physical(V)
    assert symplectic_eigenvalues(V).min() >= 1.0 - 1e-12
    S_QQ, S_PP, S_QP = output_quadrature_spectra(m0, np.linspace(-200, 200, 50) * kHz, noise='force')
    assert np.all(S_QQ * S_PP - S_QP**2 >= 1.0 - 1e-12)

    # Overflow-safe phase noise averaging at large variance
    qq, pp, qp = phase_noise_averaged(2.0, 0.5, 0.3, 800.0)
    assert qq == pytest.approx(1.25)
    assert pp == pytest.approx(1.25)
    assert qp == pytest.approx(0.0)


# ----------------------------------------------------------------------------------------------
# #154 minor fixes in our files: Cavity.info_str (PC-m7) & Dimension blue-detuning / libration (PC-m5)
# ----------------------------------------------------------------------------------------------
def test_cavity_info_str_shows_fields_when_A0_is_zero_on_resonance():
    """PC-m7: on resonance (Δ_eff = 0), A0 == 0 while P0 != 0; info_str must still display static fields."""
    mt = MultiTrap(
        num_traps=1,
        Cartesian_axes_per_trap=1,
        beads=[Bead(r=60.1 * nm, Φ=0.25 * π)],
        tweezers=[Tweezer(θ=45 * degrees)],
        cavity_kwargs={'Δ': 0.0, 'L': 1.0 * cm, 'Finesse': 30_000},
        cavity_dispersive_coupling=False,
        dropped_axis_warning=False,
        ω_range=[100 * kHz],
        load_in_power_series=False,
    )
    assert mt.cavity.A0 == pytest.approx(0.0)
    assert mt.cavity.P0 != 0.0
    assert 'P0 =' in mt.cavity.info_str
    assert '|α|² =' in mt.cavity.info_str


def test_dimension_blue_detuning_guard_and_libration_zpf_unit():
    """PC-m5: blue-detuned anti-damping must not give negative T_with_cooling; libration zpf prints 'rad'."""
    mt_blue = MultiTrap(
        num_traps=1,
        Cartesian_axes_per_trap=1,
        toy_params={
            'Ω_model': 'custom',
            'toy_Ωjn_dict': {'x1': 100 * kHz},
            'use_Γ_formula': False,
            'Γjn_dict': {'x1': 1 * Hz},
            'gjn_dict': {'x1': -10 * kHz},
            'T': 300 * K,
        },
        cavity_kwargs={'Δ': +100 * kHz, 'κ': 100 * kHz},
        ω_range=[100 * kHz],
        load_in_power_series=False,
    )
    dim = mt_blue.dimensions['x1']
    assert dim.cooling_rate < 0
    assert np.isinf(dim.cooling_factor) and dim.cooling_factor > 0
    assert np.isinf(dim.T_with_cooling) and dim.T_with_cooling > 0

    ell = Ellipsoid(a=50 * nm, b=80 * nm, c=65 * nm, Φ=0.25 * π)
    mt_lib = MultiTrap(
        num_traps=1,
        Cartesian_axes_per_trap=('x', 'α'),
        beads=[ell],
        tweezers=[Tweezer(θ=45 * degrees)],
        dropped_axis_warning=False,
        ω_range=[100 * kHz],
        load_in_power_series=False,
    )
    assert 'α1_zpf =' in mt_lib.dimensions['α1'].info_str
    assert ' rad\n' in mt_lib.dimensions['α1'].info_str
    assert ' m\n' in mt_lib.dimensions['x1'].info_str
