"""
MultiTrap.from_nonlinear_equilibrium (the linearisation at the true equilibrium) and the opt-in
Brownian (velocity) bath
"""
import numpy as np
import pytest

from levisim.core.constants import kB, ħ, π
from levisim.core.units import Hz, degrees, kHz, mbar, nm, μm
from levisim.multiphysics.covariance import quadrature_drift_matrix, steady_state_covariance
from levisim.multiphysics.enums import QuantumLinearTheoryMethod
from levisim.multiphysics.multitrap import MultiTrap
from levisim.multiphysics.output_modes import QuadratureSystem
from levisim.multiphysics.utils.shelf import DEFAULT_cavity_kwargs, DEFAULT_gas_kwargs
from levisim.physics.bead import Bead
from levisim.physics.gas import Gas
from levisim.physics.interactions import Coulomb
from levisim.simulation.nonlinear_cavity import NonlinearCavityModel

Q = QuantumLinearTheoryMethod
ω_RANGE = np.arange(120, 180, 0.5) * kHz


def kwargs_for(Φs, φs, axes=3, **kwargs):
    return dict(num_traps=len(Φs), Cartesian_axes_per_trap=axes, ω_range=ω_RANGE,
                beads=[Bead(r=(60.1 + 0.1*n)*nm, Φ=Φ) for n, Φ in enumerate(Φs)],
                φn_dict={n + 1: φ for n, φ in enumerate(φs)},
                cavity_kwargs=DEFAULT_cavity_kwargs, gas_kwargs=DEFAULT_gas_kwargs, **kwargs)


# --------------------------------------------------------------------------------------------------
# linearisation at the nonlinear equilibrium
# --------------------------------------------------------------------------------------------------
@pytest.mark.parametrize('case', [([π/4], [0.0], 3), ([π/4, 1.1], [0.0, 70*degrees], 3), ([π/4, 1.1], [0.0, 70*degrees], 2)])
def test_drift_matrix_is_the_jacobian_at_the_equilibrium(case):
    kwargs = kwargs_for(*case)
    centre = MultiTrap(**kwargs)
    mtrap = MultiTrap.from_nonlinear_equilibrium(**kwargs)
    # the nonlinear model of the new MultiTrap has the same equilibrium; in the quadratures of the
    # new frequencies its Jacobian there is the new drift matrix (measured 1.3-2.8e-13)
    model = NonlinearCavityModel(mtrap, damping='symmetric')
    np.testing.assert_allclose(model.r_eq, mtrap.equilibrium_displacements, rtol=1e-8, atol=1e-15)
    idx = model.modelled_indices()
    A = quadrature_drift_matrix(mtrap.drift_matrix)
    assert np.abs(model.jacobian[np.ix_(idx, idx)] - A).max() <= 1e-11 * np.abs(A).max()
    # the frequencies are √(K/m) of the stiffness there, and differ from the trap-centre closed forms
    K = model.stiffness_at_equilibrium()
    for label, dim in mtrap.dimensions.items():
        n, a = dim.trap_index - 1, 'xyz'.index(dim.axis)
        assert dim.Ω == pytest.approx(np.sqrt(K[n, a, a] / dim.m), rel=1e-9)
    A_centre = quadrature_drift_matrix(centre.drift_matrix)
    assert np.abs(A_centre - A).max() > 1e-2 * np.abs(A).max()   # 3.5-8.8 % here
    assert mtrap.equilibrium_displacements[0, 2] > 25 * nm
    # every method sees the same linearisation
    lam = mtrap.homodyne_spectrum(Q.LINEAR_AMPLIFIER_MODEL)
    for method in (Q.NUMERICAL_HYBRIDISATION, Q.ANALYTIC_CAVITY_OUTPUT):
        np.testing.assert_allclose(mtrap.homodyne_spectrum(method), lam, rtol=1e-9)


def test_equilibrium_at_the_node_is_the_trap_centre():
    kwargs = kwargs_for([π/2, π/2], [0.0, 90*degrees], 2, cavity_effective_polarisability=False)
    centre, mtrap = MultiTrap(**kwargs), MultiTrap.from_nonlinear_equilibrium(**kwargs)
    assert np.abs(mtrap.equilibrium_displacements).max() < 1e-20
    np.testing.assert_allclose(mtrap.drift_matrix, centre.drift_matrix, rtol=0, atol=1e-8 * np.abs(centre.drift_matrix).max())


def test_equilibrium_with_pair_forces():
    beads = [Bead(r=60.1*nm, Φ=0.7, charge=10), Bead(r=60.2*nm, Φ=1.1, charge=-10)]
    kwargs = dict(num_traps=2, Cartesian_axes_per_trap=3, beads=beads, ω_range=ω_RANGE, interactions=[Coulomb()],
                  trap_positions=[(0, 0, 0), (0, 4*μm, 0)], cavity_kwargs=DEFAULT_cavity_kwargs, gas_kwargs=DEFAULT_gas_kwargs)
    mtrap = MultiTrap.from_nonlinear_equilibrium(**kwargs)
    # the charges attract along y: relative to the equilibrium without them (cavity forces alone) the
    # particles move towards each other
    alone = MultiTrap.from_nonlinear_equilibrium(**{**kwargs, 'interactions': []})
    δr = mtrap.equilibrium_displacements - alone.equilibrium_displacements
    assert δr[0, 1] > 0 > δr[1, 1]
    # inter-particle couplings from the Jacobian's off-diagonal blocks
    i, j = mtrap.labels.index('y1'), mtrap.labels.index('y2')
    assert mtrap.mechanical_coupling_matrix[i, j] != 0
    model = NonlinearCavityModel(mtrap, damping='symmetric', interactions=mtrap.interactions)
    idx = model.modelled_indices()
    A = quadrature_drift_matrix(mtrap.drift_matrix)
    assert np.abs(model.jacobian[np.ix_(idx, idx)] - A).max() <= 1e-9 * np.abs(A).max()


def test_from_nonlinear_equilibrium_rejects_toy_parameters():
    with pytest.raises(ValueError, match='physical parameters'):
        MultiTrap.from_nonlinear_equilibrium(toy_params={'Ω_model': 'custom'})


# --------------------------------------------------------------------------------------------------
# the Brownian bath
# --------------------------------------------------------------------------------------------------
def penny_pair(**kwargs):
    """Two axial modes with the shifted frequencies and the Coulomb coupling of the Penny et al. (2023)
    notebook (372.74 and 298.03 Hz, g12 = g21 = 77.82 Hz), no cavity coupling, at 293 K"""
    gas = Gas(P=1.3e-2 * mbar, T=293.0)
    Ω1, Ω2, g = 2*π*372.74*Hz, 2*π*298.03*Hz, 2*π*77.82*Hz
    return MultiTrap(
        num_traps=2, Cartesian_axes_per_trap=1, ω_range=np.linspace(100, 700, 61) * Hz,
        toy_params=dict(Ω_model='custom', toy_Ωjn_dict={'x1': Ω1, 'x2': Ω2}, m=5.3e-17, r=193.5*nm, ρ=1850,
                        P=gas.P, T=293.0, vth=gas.vth, toy_gx=0, g_direct={('x1', 'x2'): g}),
        **kwargs,
    ), (Ω1, Ω2, g)


def gibbs_covariance(Ω1, Ω2, g, T):
    """Classical Gibbs covariance of H/ħ = Σ Ωj(Xj² + Pj²)/4 - g·X1·X2 in quadratures (X = b + b†)"""
    W = ħ * np.array([[Ω1 / 2, -g], [-g, Ω2 / 2]])          # potential ½ Xᵀ W X
    V = np.zeros((4, 4))
    V[np.ix_([0, 2], [0, 2])] = kB * T * np.linalg.inv(W)
    V[1, 1], V[3, 3] = 2 * kB * T / (ħ * Ω1), 2 * kB * T / (ħ * Ω2)
    return V


def test_brownian_bath_thermalises_the_hybridised_modes():
    brownian, (Ω1, Ω2, g) = penny_pair(brownian_bath=True)
    rotating, _ = penny_pair()
    assert g / Ω2 > 0.25   # ultrastrong: g/Ω ≈ 0.2-0.26 of the bare frequencies
    V_gibbs = gibbs_covariance(Ω1, Ω2, g, 293.0)
    V_b = steady_state_covariance(brownian, cavity=False)
    V_r = steady_state_covariance(rotating, cavity=False)
    scale = np.abs(V_gibbs).max()
    # one temperature for every normal mode: the Gibbs state. The quantum correction is (ħΩ/kT)² ~ 1e-21;
    # the residual (measured 1.4e-7) is the round-off of the occupation 1/(exp(ħΩ/kT) - 1) at
    # ħΩ/kT ~ 6e-11 (Dimension.noise_phonons_exact)
    assert np.abs(V_b - V_gibbs).max() <= 1e-5 * scale
    # the rotating-wave bath does not thermalise the hybridised modes
    assert np.abs(V_r - V_gibbs).max() > 1e-2 * scale
    # the same covariance from QuadratureSystem.from_multitrap (the cavity is decoupled here)
    V_q = QuadratureSystem.from_multitrap(brownian).steady_state_covariance()[2:, 2:]
    np.testing.assert_allclose(V_q, V_b, rtol=1e-9, atol=1e-12 * scale)
    # and the LAM spectra integrate to it: ∫ S_qq dω/2π over a wide grid gives ⟨q²⟩ (= V_XX)
    wide = penny_pair(brownian_bath=True)[0]
    wide.ω_range = np.linspace(-20, 20, 400_001) * kHz * 2 * π / (2 * π)
    S = wide.all_position_power_spectra(Q.LINEAR_AMPLIFIER_MODEL)[0]
    variance = np.trapezoid(S[:, 0], wide.ω_range) / (2 * π)
    assert variance == pytest.approx(V_b[0, 0], rel=2e-3)


def test_brownian_bath_drift_and_noise():
    mtrap, _ = penny_pair(brownian_bath=True)
    A = quadrature_drift_matrix(mtrap.drift_matrix)
    Γ = mtrap.dimensions['x1'].Γ
    # X undamped, P damped at Γ
    assert A[2, 2] == pytest.approx(0.0, abs=1e-12 * Γ) and A[3, 3] == pytest.approx(-Γ, rel=1e-12)
    for method in (Q.NUMERICAL_HYBRIDISATION, Q.ANALYTIC_CAVITY_OUTPUT):
        with pytest.raises(NotImplementedError, match='brownian_bath'):
            mtrap.homodyne_spectrum(method)
    # the default (rotating-wave) bath is unchanged
    default, _ = penny_pair()
    A0 = quadrature_drift_matrix(default.drift_matrix)
    assert A0[2, 2] == pytest.approx(-Γ / 2, rel=1e-12) and A0[3, 3] == pytest.approx(-Γ / 2, rel=1e-12)


# ==========================================================================================
# Cavity, MultiTrap, decoherence, two-tone, and Gaussian-state checks
# ==========================================================================================
from levisim.analysis.gaussian_states import (
    is_physical,
    log_negativity,
    mean_phonon_numbers,
    rotate_transverse_axes,
    symplectic_eigenvalues,
)
from levisim.core.units import K, cm
from levisim.multiphysics.decoherence import decoherence_budget
from levisim.multiphysics.enums.quantum_linear_theory_method import QuantumLinearTheoryMethod as QLT
from levisim.multiphysics.output_modes import (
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
from levisim.physics import Cavity, Ellipsoid, Tweezer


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
        assert mt_minus.dimensions[label].φ_coupling == pytest.approx(mt_plus.dimensions[label].φ_coupling, rel=1e-14, abs=0)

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
    assert mt.toy_vth == pytest.approx(expected_vth, rel=1e-14, abs=0)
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
    assert C_rec == pytest.approx(4 * mean_G2 / (mt_rec.cavity.κ * mean_heat), rel=1e-14, abs=0)


def test_two_tone_analytic_optimum_large_cooperativity_closed_form():
    """#149 (PC-m10): analytic_optimum must use exact closed form and never clip at r=4."""
    C = 1e10
    r_p, E_p = analytic_optimum(C, fixed_total_power=True)
    assert r_p == pytest.approx(0.25 * np.log1p(C), rel=1e-14, abs=0)
    assert r_p > 5.0
    assert E_p == pytest.approx(np.log(C / (2 * np.sqrt(1 + C))), rel=1e-14, abs=0)

    r_r, E_r = analytic_optimum(C, fixed_total_power=False)
    assert r_r == pytest.approx(0.25 * np.log1p(2 * C), rel=1e-14, abs=0)
    assert E_r == pytest.approx(np.log(C / (1 + np.sqrt(1 + 2 * C))), rel=1e-14, abs=0)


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
    assert np.linalg.cond(V0) == pytest.approx(1.0, rel=1e-12, abs=0)
    np.testing.assert_allclose(mean_phonon_numbers(V0), [0.0, 0.0], atol=1e-14)

    V45 = rotate_transverse_axes(np.eye(4), Ω1, Ω2, π / 4)
    assert is_physical(V45)
    assert np.linalg.cond(V45) < 10.0
    assert log_negativity(V45) == pytest.approx(0.5 * abs(np.log(Ω1 / Ω2)), rel=1e-12, abs=0)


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
    for extra_breakpoints in ((), (150 * kHz,)):
        V_num = output_mode_covariance(sys, 'cavity', lorentzian_filter(center, width), η=0.5, extra_breakpoints=extra_breakpoints)
        np.testing.assert_allclose(V_num, V_exact, rtol=0, atol=1e-11 * np.abs(V_exact).max())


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


def test_brownian_bath_homodyne_symmetry_and_covariance_physicality_warning():
    """brownian_bath=True homodyne spectrum is even in ω (matches force-noise quadrature) and warns if ν_min < 1."""
    from levisim.core.warnings import LevisimWarning
    from levisim.multiphysics.quadrature_squeezing import quadrature_spectrum

    θ_hom = np.deg2rad(37.0)
    mt_br = MultiTrap(
        num_traps=1,
        Cartesian_axes_per_trap=1,
        toy_params={
            'Ω_model': 'custom',
            'toy_Ωjn_dict': {'x1': 150 * kHz},
            'use_Γ_formula': False,
            'Γjn_dict': {'x1': 10 * kHz},
            'gjn_dict': {'x1': -30 * kHz},
            'T': 1e-9 * K,
        },
        cavity_kwargs={'Δ': -150 * kHz, 'κ': 70 * kHz, 'θhom': θ_hom},
        ω_range=np.array([-150 * kHz, 150 * kHz]),
        brownian_bath=True,
        load_in_power_series=False,
    )
    S_hom = mt_br.homodyne_spectrum(QLT.LINEAR_AMPLIFIER_MODEL)
    S_hom_both, _ = mt_br.homodyne_and_heterodyne_spectra(QLT.LINEAR_AMPLIFIER_MODEL)
    Sqq, Spp, Sqp = output_quadrature_spectra(mt_br, np.array([-150 * kHz, 150 * kHz]), noise='force')
    S_sym = quadrature_spectrum(Sqq, Spp, Sqp, -θ_hom)

    assert S_hom[0] == pytest.approx(S_hom[1], rel=1e-12, abs=0)
    np.testing.assert_allclose(S_hom, S_sym, rtol=1e-12)
    np.testing.assert_allclose(S_hom_both, S_hom, rtol=1e-12)

    with pytest.warns(LevisimWarning, match='complete positivity'):
        V_br = steady_state_covariance(mt_br)
    assert symplectic_eigenvalues(V_br).min() < 1.0
