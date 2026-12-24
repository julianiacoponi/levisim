"""
MultiTrap.from_nonlinear_equilibrium (the linearisation at the true equilibrium) and the opt-in
Brownian (velocity) bath
"""
import numpy as np
import pytest
from scipy.integrate import solve_ivp

from levisim.core.constants import e, kB, ħ, ε0, π
from levisim.core.units import Hz, degrees, kHz, mbar, nm, μm, μs
from levisim.multiphysics.covariance import quadrature_drift_matrix, steady_state_covariance
from levisim.multiphysics.enums import QuantumLinearTheoryMethod
from levisim.multiphysics.multitrap import MultiTrap
from levisim.multiphysics.output_modes import QuadratureSystem
from levisim.multiphysics.utils.shelf import DEFAULT_cavity_kwargs, DEFAULT_gas_kwargs
from levisim.physics.bead import Bead
from levisim.physics.fields import Gravity, HarmonicPotential, PaulTrap
from levisim.physics.gas import Gas
from levisim.physics.interactions import Coulomb
from levisim.physics.tweezer import Tweezer
from levisim.simulation.cavity import CavitySimulation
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
    # every bead sees the static field there in the frame of its own tweezer
    for trap in mtrap.traps:
        αn = model.α_eq * np.exp(-1j * trap.tweezer.φ)
        assert mtrap.static_bead_frame_amplitudes[trap.trap_index] == pytest.approx(αn, rel=1e-9)
    # every method sees the same linearisation
    lam = mtrap.homodyne_spectrum(Q.LINEAR_AMPLIFIER_MODEL)
    for method in (Q.NUMERICAL_HYBRIDISATION, Q.ANALYTIC_CAVITY_OUTPUT):
        np.testing.assert_allclose(mtrap.homodyne_spectrum(method), lam, rtol=1e-9)


def test_equilibrium_at_the_node_is_the_trap_centre():
    kwargs = kwargs_for([π/2, π/2], [0.0, 90*degrees], 2, cavity_effective_polarisability=False)
    centre, mtrap = MultiTrap(**kwargs), MultiTrap.from_nonlinear_equilibrium(**kwargs)
    assert np.abs(mtrap.equilibrium_displacements).max() < 1e-20
    np.testing.assert_allclose(mtrap.drift_matrix, centre.drift_matrix, rtol=0, atol=1e-14 * np.abs(centre.drift_matrix).max())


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
    # g = ∂²U/∂y² x_zpf,1 x_zpf,2/ħ of U = q1 q2/(4πε0 r) at the distance of the two equilibria: -0.0393 kHz
    i, j = mtrap.labels.index('y1'), mtrap.labels.index('y2')
    d = np.subtract(*(np.array(kwargs['trap_positions']) + mtrap.equilibrium_displacements))
    curvature = -(10*e)**2 / (4*π*ε0) * (3*d[1]**2 - d @ d) / np.linalg.norm(d)**5
    x_zpf = [np.sqrt(ħ / (2*mtrap.dimensions[label].m * mtrap.dimensions[label].Ω)) for label in ('y1', 'y2')]
    assert mtrap.mechanical_coupling_matrix[i, j] == pytest.approx(curvature * np.prod(x_zpf) / ħ, rel=1e-8, abs=0)
    model = NonlinearCavityModel(mtrap, damping='symmetric', interactions=mtrap.interactions)
    idx = model.modelled_indices()
    A = quadrature_drift_matrix(mtrap.drift_matrix)
    assert np.abs(model.jacobian[np.ix_(idx, idx)] - A).max() <= 1e-11 * np.abs(A).max()


def test_from_nonlinear_equilibrium_rejects_toy_parameters():
    with pytest.raises(ValueError, match='physical parameters'):
        MultiTrap.from_nonlinear_equilibrium(toy_params={'Ω_model': 'custom'})


def rest_after_friction(model):
    """Displacements [m] of particles that start at the trap centres and move with a strong friction"""
    P_rows = np.arange(3, model.n, 2)

    def rates(t, U):
        dU = model.drift(U)
        dU[P_rows] -= model.Ω.ravel() * U[P_rows]
        return dU

    end = solve_ivp(rates, (0, 1e-3), np.zeros(model.n), method='LSODA', rtol=1e-9, atol=1e-6).y[:, -1]
    return model.positions(end[None])[0]


def test_the_equilibrium_holds_the_particles(levisim_warnings):
    """Two beads in antiphase: at the trap centres they send almost no light into the cavity, which is a saddle point.
    Newton's method from there returned it as the equilibrium, z = (0.66, -0.67) nm, growing at 6.3e4 /s"""
    kwargs = kwargs_for([0.2*π, 0.2*π], [0.0, π])
    mtrap = MultiTrap.from_nonlinear_equilibrium(**kwargs)
    z = mtrap.equilibrium_displacements[:, 2]
    # an independent model of the light and its forces gives z = -58.53, 87.58 nm, |α| = 1247.9, Re λ = -101.7 /s
    np.testing.assert_allclose(z / nm, [-58.53, 87.58], atol=0.01)
    assert abs(mtrap.nonlinear_model.α_eq) == pytest.approx(1247.9, rel=1e-4)
    assert mtrap.max_growth_rate == pytest.approx(-101.7, rel=1e-3)
    np.testing.assert_allclose(rest_after_friction(mtrap.nonlinear_model), mtrap.equilibrium_displacements, atol=0.01*nm)
    # nothing of the unstable trap centres is left in the warnings either
    assert not levisim_warnings
    assert MultiTrap(**kwargs).max_growth_rate > 6e4


def test_equal_beads_leave_the_saddle_between_them():
    """No force acts on two equal beads in antiphase at their trap centres, and nothing prefers one of the two mirror images"""
    kwargs = kwargs_for([0.2*π, 0.2*π], [0.0, π])
    mtrap = MultiTrap.from_nonlinear_equilibrium(**{**kwargs, 'beads': [Bead(r=60*nm, Φ=0.2*π)] * 2})
    z = sorted(mtrap.equilibrium_displacements[:, 2] / nm)
    assert z[0] < -50 and z[1] > 80
    assert mtrap.is_stable


def test_a_particle_that_leaves_its_trap_has_no_equilibrium():
    kwargs = dict(num_traps=1, Cartesian_axes_per_trap=3, cavity_kwargs=DEFAULT_cavity_kwargs, gas_kwargs=DEFAULT_gas_kwargs)
    # at the node: the scattering force moves the bead to the balance of the free-space trap...
    held = MultiTrap.from_nonlinear_equilibrium(beads=[Bead(r=90*nm)], trap_kwargs=[{'photon_recoil': True}], **kwargs)
    assert held.equilibrium_displacements[0, 2] == pytest.approx(held.traps[0].z_eq_exact, rel=1e-9, abs=0)
    # ...unless it is stronger than the gradient force everywhere, as (r/λ)³ makes it for larger beads
    with pytest.raises(RuntimeError, match='no equilibrium that holds the particles.*still move'):
        MultiTrap.from_nonlinear_equilibrium(beads=[Bead(r=110*nm)], trap_kwargs=[{'photon_recoil': True}], **kwargs)


def test_equilibrium_of_particles_that_their_trap_centres_do_not_hold(levisim_warnings):
    """MultiTrap refuses them and names this constructor, which used to fail with the same error"""
    kwargs = {
        **kwargs_for([0.05*π, 0.1*π], [0.0, π]), 'beads': [Bead(r=82*nm, Φ=0.05*π), Bead(r=60.2*nm, Φ=0.1*π)],
        'cavity_kwargs': {**DEFAULT_cavity_kwargs, 'Δ': -120*kHz},
    }
    with pytest.raises(ValueError, match='z2 statically unstable.*from_nonlinear_equilibrium'):
        MultiTrap(**kwargs)
    mtrap = MultiTrap.from_nonlinear_equilibrium(**kwargs)
    assert mtrap.is_stable and not levisim_warnings
    np.testing.assert_allclose(rest_after_friction(mtrap.nonlinear_model), mtrap.equilibrium_displacements, atol=0.01*nm)


@pytest.mark.parametrize('Φ', [0.1*π, 0.25*π])
@pytest.mark.parametrize('axes', [3, ('z', 'x'), 2])
def test_the_couplings_that_a_dimension_reports_are_those_of_the_drift_matrix(axes, Φ):
    """They were calculated with the static field at the equilibrium and the positions at the trap centre: at
    Φ = π/4, gxy, gxz, gyz = -911, -1507, -1615 Hz for -1042, -1035, -1109 Hz"""
    for build in (MultiTrap, MultiTrap.from_nonlinear_equilibrium):
        mtrap = build(**kwargs_for([Φ, 0.4*π], [0.0, 0.5], axes))
        g = mtrap.mechanical_coupling_matrix
        for label, dim in mtrap.dimensions.items():
            for j, k in ('xy', 'xz', 'yz'):
                pair = [f'{axis}{dim.trap_index}' for axis in (j, k)]
                modelled = all(name in mtrap.labels for name in pair)
                expected = g[tuple(map(mtrap.labels.index, pair))] if modelled else 0
                assert getattr(dim, f'g{j}{k}') == pytest.approx(expected, rel=1e-12, abs=0), (build, label, j, k)
    if axes == 3 and Φ == 0.25*π:
        single = MultiTrap.from_nonlinear_equilibrium(**{**kwargs_for([Φ], [0.0]), 'beads': [Bead(Φ=Φ)]})
        x1 = single.dimensions['x1']
        np.testing.assert_allclose([x1.gxy / Hz, x1.gxz / Hz, x1.gyz / Hz], [-1041.8, -1034.6, -1109.0], rtol=1e-4)


def test_couplings_of_the_axes_left_out_at_the_equilibrium():
    """Those of the model with three axes, not the ones at the trap centre"""
    two, three = (MultiTrap.from_nonlinear_equilibrium(**kwargs_for([π/4, 1.1], [0.0, 1.2], axes)) for axes in (2, 3))
    left_out = two.dropped_axis_couplings()
    assert set(left_out) == {'z1', 'z2'} == set(two.dropped_light_coupled_axes)
    for label, (G, g) in left_out.items():
        n, row = label[1], three.mechanical_coupling_matrix[three.labels.index(label)]
        assert G == pytest.approx(abs(three.G_dict[label]), rel=1e-6)
        assert g == pytest.approx(max(abs(row[three.labels.index(axis + n)]) for axis in 'xy'), rel=1e-6)


@pytest.mark.parametrize('option', [
    {'cavity_dispersive_coupling': False}, {'static_cavity_shifts': False}, {'static_cavity_phases': False},
    {'cavity_wavenumber': True}, {'interaction_frequency_shifts': False},
], ids=lambda option: next(iter(option)))
def test_options_that_the_nonlinear_model_does_not_use(option, levisim_warnings):
    beads = [Bead(r=60.1*nm, Φ=0.3*π, charge=100), Bead(r=66*nm, Φ=0.42*π, charge=100)]
    kwargs = {
        **kwargs_for([0.3*π, 0.42*π], [0.0, 0.6]), 'beads': beads,
        'interactions': [Coulomb()], 'trap_positions': [(0, 0, 0), (0, 0, 5*μm)],
    }
    plain = MultiTrap.from_nonlinear_equilibrium(**kwargs)
    assert not [text for text in levisim_warnings if 'does not use' in text]
    mtrap = MultiTrap.from_nonlinear_equilibrium(**kwargs, **option)
    np.testing.assert_allclose(mtrap.drift_matrix, plain.drift_matrix, rtol=0, atol=1e-10 * np.abs(plain.drift_matrix).max())
    name, value = next(iter(option.items()))
    assert [f'does not use {name}={value}:' in text for text in levisim_warnings if 'does not use' in text] == [True]


def test_linearisation_point_away_from_the_trap_centre(levisim_warnings):
    """A harmonic force pulls the bead 883 nm along x to where the light has 0.40 of its focal field. The frequencies of
    the MultiTrap are those there, but its couplings were silently those at the focus: |G|/2π = 19.0, 16.7, 16.5 kHz"""
    kwargs = dict(num_traps=1, Cartesian_axes_per_trap=3, beads=[Bead(Φ=0.3*π)], ω_range=ω_RANGE,
                  cavity_kwargs=DEFAULT_cavity_kwargs, gas_kwargs=DEFAULT_gas_kwargs)
    pulled = {'extra_fields': [HarmonicPotential(2e-6, centre=(1*μm, 0, 0))], 'linearisation_point': 'equilibrium'}
    mtrap = MultiTrap(trap_kwargs=[pulled], **kwargs)
    assert len(levisim_warnings) == 1
    assert 'nm in trap 1: the trap frequencies are those at this point' in levisim_warnings[0]
    assert 'from_nonlinear_equilibrium' in levisim_warnings[0]
    # an independent model of the light gives 9.85, 8.30 and 0.95 kHz
    there = MultiTrap.from_nonlinear_equilibrium(trap_kwargs=[pulled], **kwargs)
    np.testing.assert_allclose(np.abs(there.G_array) / kHz, [9.849, 8.300, 0.950], atol=6e-4)
    assert np.abs(mtrap.G_array[2]) > 10 * np.abs(there.G_array[2])
    # the sag under gravity (0.01 nm) changes nothing
    MultiTrap(trap_kwargs=[{'extra_fields': [Gravity()], 'linearisation_point': 'equilibrium'}], **kwargs)
    assert len([text for text in levisim_warnings if 'linearisation_point' in text]) == 1


def tweezer_beside_an_rf_null(f_rf, V_rf, θ):
    """A charged bead at a node, held by a tweezer (142 kHz along x) 3 μm from the null of an rf field"""
    paul = PaulTrap.ring(V_rf, 2*π*f_rf, r0=0.5e-3, centre=(3*μm, 0, 0))
    return MultiTrap(num_traps=1, Cartesian_axes_per_trap=3, tweezers=[Tweezer(θ=θ)], beads=[Bead(r=60*nm, Φ=π/2, charge=200)],
                     trap_kwargs=[{'extra_fields': [paul]}], cavity_kwargs=DEFAULT_cavity_kwargs, gas_kwargs=DEFAULT_gas_kwargs)


@pytest.mark.parametrize('f_rf, V_rf', [(23e3, 3.0), (170e3, 100.0), (1e6, 3000.0)])
def test_equilibrium_beside_the_null_of_an_rf_field(f_rf, V_rf):
    """Below the frequency of the tweezer the rf field pushes the bead away from its null. The model used the
    pseudopotential, whose stiffness mΩ_rf²q²/8 pulls it there at any frequency"""
    # light polarised along the cavity axis does not enter the cavity: the equilibrium is that of the trap alone
    mtrap = tweezer_beside_an_rf_null(f_rf, V_rf, θ=0)
    trap = mtrap.traps[0]
    x = NonlinearCavityModel(mtrap).r_eq[0]
    np.testing.assert_allclose(x, trap.find_equilibrium(), rtol=1e-6, atol=1e-18)
    # Mathieu's equation u'' + (a - 2q·cos 2τ)·u = 2q·cos 2τ·x_null to second order in q: the response of the
    # tweezer (a = 4K/(mΩ_rf²)) at the rf frequency
    paul, K = trap.fields[-1], trap.tweezer.stiffness(np.zeros(3), trap.bead)[0, 0]
    q, a = paul.mathieu_parameters(trap.bead)[1][0], 4 * K / (trap.bead.m * paul.Ω_rf**2)
    k = trap.bead.m * paul.Ω_rf**2 / 2 * q**2 / (4 - a)
    assert (k < 0) == (f_rf == 23e3)
    assert x[0] == pytest.approx(3*μm * k / (K + k), rel=0.01, abs=0)


def test_simulation_beside_the_null_of_an_rf_field_is_that_of_the_full_forces(monkeypatch):
    """The equilibrium is only the origin of the simulated state: its motion is that of the time-dependent forces"""
    monkeypatch.setattr(CavitySimulation, 'standard_normals', lambda self, shape: np.zeros(shape))
    mtrap = tweezer_beside_an_rf_null(170e3, 100.0, θ=45*degrees)
    Δt, steps = 0.05*μs, 800
    simulation = CavitySimulation(mtrap, model='nonlinear', num_samples=steps, Δt=Δt, initial_state='zero', store_state=True, seed=1)
    model = simulation.nonlinear_model
    exact = solve_ivp(lambda t, U: model.drift(U, t), (0, steps*Δt), model.u_eq, method='DOP853', rtol=1e-11, atol=1e-8).y[:, -1]
    deviation = exact - model.u_eq
    assert np.abs(deviation[2]) > 100        # quadratures of x: the micromotion, 1 nm
    np.testing.assert_allclose(simulation.states[0, -1], deviation, rtol=0, atol=2e-3 * np.abs(deviation).max())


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
    # one temperature for every normal mode: the Gibbs state. The quantum correction is (ħΩ/kT)² ~ 1e-21
    assert np.abs(V_b - V_gibbs).max() <= 1e-13 * scale
    # the rotating-wave bath does not thermalise the hybridised modes
    assert np.abs(V_r - V_gibbs).max() > 1e-2 * scale
    # the same covariance from QuadratureSystem.from_multitrap (the cavity is decoupled here)
    V_q = QuadratureSystem.from_multitrap(brownian).steady_state_covariance()[2:, 2:]
    np.testing.assert_allclose(V_q, V_b, rtol=0, atol=1e-14 * scale)
    # and the LAM spectra integrate to it: ∫ S_qq dω/2π over a wide grid gives ⟨q²⟩ (= V_XX)
    wide = penny_pair(brownian_bath=True)[0]
    wide.ω_range = np.linspace(-20, 20, 400_001) * kHz
    S = wide.all_position_power_spectra(Q.LINEAR_AMPLIFIER_MODEL)[0]
    variance = np.trapezoid(S[:, 0], wide.ω_range) / (2 * π)
    assert variance == pytest.approx(V_b[0, 0], rel=5e-6, abs=0)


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
    quantum_cooperativity,
    two_tone_rwa_steady_state,
)
from levisim.physics import Cavity, Ellipsoid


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
    np.testing.assert_allclose(hom, mt.homodyne_spectrum(QLT.ANALYTIC_CAVITY_OUTPUT), rtol=1e-9)


def test_brownian_bath_spectra():
    """#147 (PC-M9): homodyne_and_heterodyne_spectra works with brownian_bath=True; both linear amplifier methods have its noise."""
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
    positions, positions_tnt = (mt.all_position_power_spectra(q)[0] for q in (QLT.LINEAR_AMPLIFIER_MODEL, QLT.TNT_LINEAR_AMPLIFIER_MODEL))
    np.testing.assert_allclose(positions_tnt, positions, rtol=1e-9)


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
