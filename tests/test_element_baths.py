"""
The baths that a trap's own elements are for a motion in the cavity: the electrode noise of a PaulTrap, the
friction and noise of an EddyCurrentDamping, in the linear theory, the nonlinear model and the decoherence budget
"""
import warnings

import numpy as np
import pytest

from levisim.core.constants import kB, ħ, π
from levisim.core.units import degrees, kHz, mbar, mm, nm
from levisim.core.warnings import LevisimWarning
from levisim.multiphysics.covariance import dimension_covariance, quadrature_matrices, steady_state_covariance
from levisim.multiphysics.decoherence import decoherence_budget
from levisim.multiphysics.multitrap import MultiTrap
from levisim.multiphysics.two_tone import quantum_cooperativity
from levisim.physics.bead import Bead
from levisim.physics.fields import EddyCurrentDamping, Feedback, HarmonicPotential, PaulTrap
from levisim.physics.fields.magnetic_sources import LocalFieldExpansion
from levisim.physics.tweezer import Tweezer
from levisim.simulation.nonlinear_cavity import NonlinearCavityModel

CAVITY = {'Δ': -450*kHz, 'L': 0.96e-2, 'Finesse': 40_000}
NO_FEEDBACK = {'β': 0.0, 'Γ_fbx': 0.0, 'Γ_fby': 0.0, 'Γ_fbz': 0.0}
S_V = (300e-9)**2       # electrode noise, single-sided [V²/Hz]


def bead_in_a_hybrid_paul_trap(voltage_noise_psd=0.0, P=1e-7*mbar, axes=2, **kwargs):
    paul = PaulTrap.linear(
        V_rf=100, Ω_rf=20*kHz, r0=1*mm, U_endcap=0, z0=1*mm, κ_geom=0.3, voltage_noise_psd=voltage_noise_psd,
        noise_distances=(1*mm, 1*mm, 1*mm),
    )
    return MultiTrap(
        num_traps=1, Cartesian_axes_per_trap=axes, beads=[Bead(r=60*nm, charge=200)], gas_kwargs={'P': P, 'T': 300.0},
        trap_kwargs=[{'extra_fields': [paul], **NO_FEEDBACK}], dropped_axis_warning=False, cavity_kwargs=CAVITY, **kwargs,
    )


def electrode_heating(mtrap, label):
    """Q²·S_E/(4mħΩ) with S_E = S_V/d², Eq. (10) of Brownnutt et al., Rev. Mod. Phys. 87, 1419 (2015)"""
    dim = mtrap.dimensions[label]
    return dim.trap.bead.q**2 * S_V / (1*mm)**2 / (4 * dim.m * ħ * dim.Ω)


def bead_in_an_eddy_brake(P=1e-6*mbar, conductivity=6e7, axes=3, **kwargs):
    field = LocalFieldExpansion(gradient=np.diag([1e5, 1e5, -2e5]))      # [T/m]
    brake = EddyCurrentDamping(field, conductivity=conductivity)
    return MultiTrap(
        num_traps=1, Cartesian_axes_per_trap=axes, beads=[Bead(r=100*nm)], gas_kwargs={'P': P, 'T': 300.0},
        trap_kwargs=[{'extra_fields': [brake], **NO_FEEDBACK}], dropped_axis_warning=False, cavity_kwargs=CAVITY, **kwargs,
    )


def test_the_recoil_of_light_is_no_second_bath():
    """noise_in_simulation, which asks FreeSpaceSimulation for the recoil of a tweezer, does not add it to the elements' baths"""
    heating = {}
    for asked_for in (False, True):
        tweezer = Tweezer(θ=30*degrees)
        tweezer.noise_in_simulation = asked_for
        mtrap = MultiTrap(beads=[Bead(r=60*nm)], tweezers=[tweezer], gas_kwargs={'P': 1e-9*mbar}, cavity_kwargs=CAVITY)
        assert mtrap.traps[0].tweezer.noise_in_simulation == asked_for
        assert all(dim.element_heating_rate == 0 for dim in mtrap.dimensions.values())
        heating[asked_for] = dict(decoherence_budget(mtrap))
    assert heating[True] == heating[False]


def test_electrode_noise_heats_a_motion_in_the_cavity():
    """It was left out in silence: 1.3e5 phonons/s next to the 4.9e4 of gas and recoil, 20 for 70 in the variance"""
    quiet, noisy = bead_in_a_hybrid_paul_trap(), bead_in_a_hybrid_paul_trap(S_V)
    expected = {label: electrode_heating(noisy, label) for label in noisy.labels}
    assert expected['x1'] > 2 * (quiet.dimensions['x1'].Γ * quiet.dimensions['x1'].bath_phonons + quiet.recoil_heating_rate_dict['x1'])
    for label, dim in noisy.dimensions.items():
        assert dim.element_heating_rate == pytest.approx(expected[label], rel=1e-12, abs=0)
        assert dim.Γ == dim.Γ_gas == quiet.dimensions[label].Γ
        assert dim.Γ * dim.bath_phonons == pytest.approx(dim.Γ_gas * dim.noise_phonons_exact + expected[label], rel=1e-12, abs=0)
    V = steady_state_covariance(noisy)
    np.testing.assert_allclose(V, steady_state_covariance(quiet, extra_heating=expected), rtol=1e-9, atol=1e-9)
    assert np.trace(dimension_covariance(noisy, V, ['x1'])) > 3 * np.trace(dimension_covariance(quiet, steady_state_covariance(quiet), ['x1']))


def test_eddy_currents_damp_and_heat_a_motion_in_the_cavity():
    """A sphere moving at v in a field gradient G dissipates (2π/15)σR⁵(G·v)², and its conductor has the temperature of the gas"""
    mtrap, without = bead_in_an_eddy_brake(), bead_in_an_eddy_brake(conductivity=1e-30)
    R, m = mtrap.traps[0].bead.r, mtrap.traps[0].bead.m
    for (label, dim), G in zip(mtrap.dimensions.items(), (1e5, 1e5, 2e5)):
        Γ_eddy = 2*π/15 * 6e7 * R**5 * G**2 / m
        assert Γ_eddy > dim.Γ_gas
        assert dim.Γ == pytest.approx(dim.Γ_gas + Γ_eddy, rel=1e-12, abs=0)
        assert dim.Γ_gas == without.dimensions[label].Γ
        # both baths at 300 K: the classical 2kB·T·m·Γ of force noise, of which Γ/2 is the vacuum noise of the damping
        assert dim.element_heating_rate == pytest.approx(Γ_eddy * (kB * 300.0 / (ħ * dim.Ω) - 1/2), rel=1e-12, abs=0)
        assert dim.bath_phonons == pytest.approx(dim.noise_phonons_exact, rel=1e-9, abs=0)


def test_a_motion_that_only_eddy_currents_damp_has_their_temperature():
    mtrap = bead_in_an_eddy_brake(P=0.0, photon_recoil=False)
    V = steady_state_covariance(mtrap, cavity=False)
    for k, dim in enumerate(mtrap.dimensions.values()):
        assert dim.Γ_gas == 0
        assert V[2*k + 1, 2*k + 1] == pytest.approx(2 * kB * 300.0 / (ħ * dim.Ω), rel=1e-6, abs=0)


@pytest.mark.parametrize('build', [lambda **_: bead_in_a_hybrid_paul_trap(S_V, **_), bead_in_an_eddy_brake])
def test_linear_and_nonlinear_model_have_the_same_baths(build):
    """for the modelled axes and for those the linear theory leaves out"""
    linear = build(axes=3)
    A, D = quadrature_matrices(linear, cavity=False)
    for model in (NonlinearCavityModel(linear), NonlinearCavityModel(build(axes=1))):
        for axis, dim in enumerate(linear.dimensions.values()):
            assert -2 * A[2*axis, 2*axis] == pytest.approx(dim.Γ, rel=1e-12, abs=0)
            assert model.Γ[0, axis] == pytest.approx(dim.Γ, rel=1e-12, abs=0)
            # the nonlinear model diffuses the momentum alone, at the sum of the rates of both quadratures
            assert model.diffusion_per_axis[0, axis] == pytest.approx(D[2*axis, 2*axis] + D[2*axis + 1, 2*axis + 1], rel=1e-9, abs=0)


def test_the_budget_shows_the_elements_and_the_noise_already_has_them():
    quiet, noisy = bead_in_a_hybrid_paul_trap(), bead_in_a_hybrid_paul_trap(S_V)
    budget = decoherence_budget(noisy)
    assert budget['x1']['trap_elements'] == pytest.approx(electrode_heating(noisy, 'x1'), rel=1e-12, abs=0)
    assert budget['x1']['electric_field_noise'] == 0
    for name in ('gas', 'photon_recoil'):
        assert budget['x1'][name] == pytest.approx(decoherence_budget(quiet)['x1'][name], rel=1e-14, abs=0)
    assert 'trap_elements' in budget.included
    assert budget.extra_heating() == pytest.approx(decoherence_budget(quiet).extra_heating(), rel=1e-14, abs=0)
    # the same electrodes given as an outside field instead
    outside = decoherence_budget(quiet, electric_field_noise=S_V / (1*mm)**2)
    assert outside['x1']['electric_field_noise'] == pytest.approx(budget['x1']['trap_elements'], rel=1e-12, abs=0)


def test_gas_and_eddy_currents_have_their_own_rows_in_the_budget():
    rates = decoherence_budget(bead_in_an_eddy_brake())['z1']
    without = decoherence_budget(bead_in_an_eddy_brake(conductivity=1e-30))['z1']
    assert rates['gas'] == pytest.approx(without['gas'], rel=1e-14, abs=0)
    assert rates['trap_elements'] > rates['gas']


def test_noise_that_no_damping_can_carry_is_left_out_with_a_warning():
    with pytest.warns(LevisimWarning) as record:
        mtrap = bead_in_a_hybrid_paul_trap(S_V, P=0.0, photon_recoil=False)
    assert any("noise of the traps' elements" in str(w.message) and 'x1, y1' in str(w.message) for w in record)
    budget = decoherence_budget(mtrap)
    extra = budget.extra_heating()
    assert extra['x1'] == pytest.approx(electrode_heating(mtrap, 'x1') + budget['x1']['total'] - budget['x1']['trap_elements'], rel=1e-12, abs=0)


def test_toy_parameters_and_cooperativity_have_the_whole_bath():
    quiet, noisy = bead_in_a_hybrid_paul_trap(), bead_in_a_hybrid_paul_trap(S_V)
    toy_params, cavity_kwargs = noisy.to_toy_params()
    toy = MultiTrap(num_traps=1, Cartesian_axes_per_trap=2, toy_params=toy_params, cavity_kwargs=cavity_kwargs)
    np.testing.assert_allclose(steady_state_covariance(toy), steady_state_covariance(noisy), rtol=1e-9, atol=1e-9)

    def heating(mtrap):
        dims = mtrap.dimensions.values()
        return np.mean([dim.Γ_gas * dim.noise_phonons_exact + mtrap.recoil_heating_rate_dict[dim.label] for dim in dims])

    added = np.mean([electrode_heating(noisy, label) for label in noisy.labels])
    assert quantum_cooperativity(quiet) / quantum_cooperativity(noisy) == pytest.approx((heating(quiet) + added) / heating(quiet), rel=1e-9, abs=0)


@pytest.mark.parametrize('given, left_out', [
    ({'Γ_fbx': 5*kHz}, ['feedback']),
    ({'β': 1.0}, ['directed force noise']),
    ({'Γ_fbz': 1*kHz, 'β': 0.5}, ['feedback', 'directed force noise']),
    ({'extra_fields': [Feedback(0.0, 1*kHz, 0.0)]}, ['feedback']),
])
def test_feedback_and_directed_noise_that_were_asked_for_are_not_left_out_in_silence(given, left_out):
    with pytest.warns(LevisimWarning, match='leaves out') as record:
        MultiTrap(num_traps=1, trap_kwargs=[given], cavity_kwargs=CAVITY)
    message = next(str(w.message) for w in record if 'leaves out' in str(w.message))
    assert all(words in message for words in left_out)


@pytest.mark.parametrize('trap_kwargs', [None, [{}], [NO_FEEDBACK], [{'extra_fields': [Feedback()]}],
                                         [{'extra_fields': [HarmonicPotential(1e-9 * np.eye(3))]}]])
def test_the_default_feedback_of_a_trap_gives_no_warning(trap_kwargs):
    with warnings.catch_warnings(record=True) as record:
        warnings.simplefilter('always')
        MultiTrap(num_traps=1, trap_kwargs=trap_kwargs, cavity_kwargs=CAVITY)
    assert not [w for w in record if 'leaves out' in str(w.message)]
