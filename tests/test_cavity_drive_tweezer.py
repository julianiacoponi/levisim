"""
A bead can scatter into the cavity the light of another tweezer than the one trapping it

Pontin et al., PRL 135, 073602 (2025): a bead held by a 976 nm tweezer, which the cavity does not
resonate with, scatters the out-of-focus field ζ·E0·exp(iφ) of the 1064 nm tweezer that traps the
other bead. `Trap(cavity_drive_tweezer=..., cavity_drive_field_ratio=ζ)` (through MultiTrap's
`trap_kwargs`) models it; the phase φ stays the trapping tweezer's (`φn_dict`).
"""
from copy import copy

import numpy as np
import pytest

from levisim.core.constants import π
from levisim.core.units import degrees, kHz, mW, nm, μm, mbar
from levisim.multiphysics.covariance import steady_state_covariance
from levisim.multiphysics.multitrap import MultiTrap
from levisim.physics import coherent_scattering as cs
from levisim.physics.bead import Bead
from levisim.physics.fields import HarmonicPotential, PhotonRecoil
from levisim.physics.particle import body_axis_to_quaternion
from levisim.physics.shapes import Spheroid
from levisim.physics.trap import MissingOpticalFieldError, Trap
from levisim.physics.tweezer import Tweezer


TWEEZER_1064 = Tweezer(Power=250*mW, λ=1064*nm, wx0=0.8*μm, wy0=0.8*μm, θ=45*degrees)
TWEEZER_976 = Tweezer(Power=300*mW, λ=976*nm, wx0=0.6*μm, wy0=0.6*μm, θ=135*degrees)
BEADS = [Bead(r=62.5*nm, ρ=2200.0, Φ=1.225), Bead(r=62.5*nm, ρ=2200.0, Φ=1.92)]
Ω1 = {'x': 124*kHz, 'y': 117*kHz, 'z': 19*kHz}
Ω2 = {'x': 120*kHz, 'y': 138*kHz, 'z': 26*kHz}


def pair(ζ=0.35, φ2=0.0, axes=2, drive=True, **kwargs):
    trap_kwargs = [{'override_Ω_dict': Ω1}, {'override_Ω_dict': Ω2}]
    if drive:
        trap_kwargs[1].update(cavity_drive_tweezer=TWEEZER_1064, cavity_drive_field_ratio=ζ)
    return MultiTrap(
        tweezers=[TWEEZER_1064, TWEEZER_976], beads=BEADS, trap_kwargs=trap_kwargs, φn_dict={2: φ2},
        Cartesian_axes_per_trap=axes, gas_kwargs={'P': 5e-6*mbar},
        cavity_kwargs={'L': 48.8e-3, 'w': 31*μm, 'κ': 57*kHz, 'Δ': -425*kHz},
        static_cavity_shifts=False,  # the Pontin et al. system as published, without static shifts
        **kwargs,
    )


def test_default_drive_is_the_trapping_tweezer_exactly():
    trap = Trap(tweezer=TWEEZER_976, bead=BEADS[0])
    assert trap.drive_tweezer is TWEEZER_976
    assert trap.cavity_drive_field_ratio == 1.0
    assert trap.cavity_drive_field == TWEEZER_976.E0


def test_the_drive_uses_the_polarisability_along_its_own_polarisation():
    """A spheroid that is symmetric about z has the polarisability α_xx for light of any polarisation in the x-y plane,
    whatever the polarisation of the beam that traps it"""
    spheroid = Spheroid(a=70*nm, b=50*nm, orientation=body_axis_to_quaternion((0, 0, 1)), Φ=0.6)
    drive = Tweezer(θ=60*degrees)
    trap = Trap(tweezer=Tweezer(θ=60*degrees, polarisation=(1, 1, 0)), particle=spheroid, cavity_drive_tweezer=drive)
    α_xx = spheroid.polarisability_tensor(drive.λ, radiation_reaction=True)[0, 0]
    assert cs.drive_polarisability(trap) == pytest.approx(float(np.real(α_xx)), rel=1e-12, abs=0)


def test_explicit_own_tweezer_with_unit_ratio_is_bit_identical():
    default = MultiTrap(num_traps=2, Cartesian_axes_per_trap=3, beads=BEADS)
    explicit = MultiTrap(
        num_traps=2, Cartesian_axes_per_trap=3, beads=BEADS,
        trap_kwargs=[{'cavity_drive_tweezer': copy(tweezer), 'cavity_drive_field_ratio': 1} for tweezer in default.tweezers],
    )
    assert np.array_equal(default.drift_matrix, explicit.drift_matrix)
    assert default.cavity.αR == explicit.cavity.αR and default.cavity.αI == explicit.cavity.αI


def test_coupling_ratio_follows_ζ_position_and_zero_point_motion():
    # (the coherent-scattering couplings alone: without the dispersive coupling of the cavity's own
    # standing wave, which does not scale with ζ)
    mtrap = pair(ζ=0.35, φ2=0.0, cavity_dispersive_coupling=False)
    d = mtrap.dimensions
    for axis in 'xy':
        expected = 0.35 * np.sin(BEADS[1].Φ) / np.sin(BEADS[0].Φ) * np.sqrt(Ω1[axis] / Ω2[axis])
        assert d[f'{axis}2'].g / d[f'{axis}1'].g == pytest.approx(expected, rel=1e-12, abs=0)
    # both beads couple with the 1064 nm wavenumber and the 1064 nm tweezer's θ = 45°
    assert d['x1'].g / d['y1'].g == pytest.approx(np.sqrt(Ω1['y'] / Ω1['x']), rel=1e-12, abs=0)
    assert d['x2'].g / d['y2'].g == pytest.approx(np.sqrt(Ω2['y'] / Ω2['x']), rel=1e-12)
    # Re α_eff at the drive's (1064 nm) wavenumber for both beads
    α_drive = [cs.drive_polarisability(trap) for trap in mtrap.traps]
    assert mtrap.traps[1].ωd == pytest.approx(0.35 * mtrap.traps[0].ωd * α_drive[1] / α_drive[0], rel=1e-12)


def test_the_phase_is_the_trapping_tweezers_φ():
    mtrap = pair(ζ=0.35, φ2=172*degrees, cavity_dispersive_coupling=False)
    G_x1, G_x2 = mtrap.dimensions['x1'].G, mtrap.dimensions['x2'].G
    assert np.angle(G_x2 / G_x1) == pytest.approx(172*degrees, abs=1e-12)


def test_cavity_follows_the_drive_wavelength_without_a_warning(levisim_warnings):
    mtrap = pair()
    assert mtrap.cavity.ωtw == TWEEZER_1064.ω
    assert not [message for message in levisim_warnings if 'wavelength' in message]


def test_a_976_nm_tweezer_without_a_drive_tweezer_warns(levisim_warnings):
    mtrap = pair(drive=False)
    assert mtrap.cavity.ωtw == TWEEZER_1064.ω
    assert any('different wavelengths' in message for message in levisim_warnings)
    # and couples with the 976 nm wavenumber and its own (wrong, for this experiment) field
    assert abs(mtrap.dimensions['x2'].g) > abs(pair().dimensions['x2'].g)


def test_zero_ratio_decouples_the_bead():
    mtrap = pair(ζ=0.0, axes=3)
    for label in ('x2', 'y2', 'z2'):
        # no coherent scattering; the bead still feels the cavity's own standing wave (the dispersive
        # coupling, along the cavity axis), unless it is left out
        dim = mtrap.dimensions[label]
        assert dim.G - dim.dispersive_G == 0
        assert (dim.dispersive_G != 0) == (label != 'z2')
    off = pair(ζ=0.0, axes=3, cavity_dispersive_coupling=False)
    for label in ('x2', 'y2', 'z2'):
        assert off.dimensions[label].G == 0


@pytest.mark.parametrize('ratio', [-0.1, np.nan, np.inf])
def test_invalid_ratio_raises(ratio):
    with pytest.raises(ValueError, match='cavity_drive_field_ratio'):
        Trap(tweezer=TWEEZER_976, cavity_drive_tweezer=TWEEZER_1064, cavity_drive_field_ratio=ratio)


@pytest.mark.parametrize('ζ', [0.2, 0.35, 0.6])
def test_dark_mode_at_the_bare_crossing_for_any_ζ(ζ):
    """
    Two x modes at the same bare frequency, couplings g and ζ·g with a real ratio (φ = 0): the mode
    ∝ (ζ·g, -g) does not couple to the cavity and keeps only the gas damping (Pontin et al.,
    supplement Eq. (34)), whatever ζ; the bright mode is optically damped
    """
    Ω = {'x': 120*kHz, 'y': 100*kHz, 'z': 20*kHz}
    beads = [Bead(r=62.5*nm, ρ=2200.0, Φ=1.225), Bead(r=62.5*nm, ρ=2200.0, Φ=1.225)]
    mtrap = MultiTrap(
        tweezers=[TWEEZER_1064, TWEEZER_976], beads=beads, Cartesian_axes_per_trap=1,
        trap_kwargs=[{'override_Ω_dict': Ω}, {'override_Ω_dict': Ω, 'cavity_drive_tweezer': TWEEZER_1064, 'cavity_drive_field_ratio': ζ}],
        φn_dict={2: 0.0}, gas_kwargs={'P': 5e-6*mbar}, photon_recoil=False,
        cavity_kwargs={'L': 48.8e-3, 'w': 31*μm, 'κ': 57*kHz, 'Δ': -425*kHz},
        static_cavity_shifts=False,  # the Pontin et al. system as published, without static shifts
    )
    Γgas = mtrap.dimensions['x1'].Γ
    damping = np.sort(-2 * mtrap.drift_eigenvalues.real)
    # damping rates: dark pair (Γgas), bright pair (≫ Γgas), cavity pair (κ)
    assert damping[0] == pytest.approx(Γgas, rel=1e-3) and damping[1] == pytest.approx(Γgas, rel=1e-3)
    assert damping[2] > 100 * Γgas
    assert mtrap.is_stable


# --------------------------------------------------------------------------------------------------
# Cavity drive frequency follows physical tweezers (folded from test_cavity_drive_frequency.py)
# --------------------------------------------------------------------------------------------------
def test_default_physical_system_still_uses_1064_nm_exactly():
    from levisim.physics.cavity import Cavity
    mtrap = MultiTrap(num_traps=2, Cartesian_axes_per_trap=2)
    assert mtrap.cavity.ωtw == Tweezer().ω == Cavity().ωtw
    assert mtrap.cavity.E0 == Cavity().E0


def test_1550_nm_tweezers_set_the_cavity_frequency(levisim_warnings):
    tweezers = [Tweezer(λ=1550*nm, θ=45*degrees), Tweezer(λ=1550*nm, θ=45*degrees, φ=30*degrees)]
    mtrap = MultiTrap(num_traps=2, Cartesian_axes_per_trap=2, tweezers=tweezers)
    assert mtrap.cavity.ωtw == tweezers[0].ω
    at_1064 = MultiTrap(num_traps=2, Cartesian_axes_per_trap=2, tweezers=tweezers, cavity_kwargs={'ωtw': Tweezer().ω})
    assert at_1064.cavity.ωtw == Tweezer().ω
    assert any('differs from every tweezer frequency' in message for message in levisim_warnings)
    ratio = np.sqrt(mtrap.cavity.ω / at_1064.cavity.ω)
    assert ratio == pytest.approx(np.sqrt(1064 / 1550), rel=1e-8)
    assert mtrap.cavity.E0 / at_1064.cavity.E0 == pytest.approx(ratio, rel=1e-12, abs=0)
    for label in mtrap.labels:
        assert mtrap.dimensions[label].g / at_1064.dimensions[label].g == pytest.approx(ratio, rel=1e-12, abs=0)


def test_explicit_matching_ωtw_gives_no_warning(levisim_warnings):
    tweezers = [Tweezer(λ=1550*nm, θ=45*degrees)]
    mtrap = MultiTrap(num_traps=1, Cartesian_axes_per_trap=1, tweezers=tweezers, cavity_kwargs={'ωtw': tweezers[0].ω},
                      dropped_axis_warning=False)
    assert mtrap.cavity.ωtw == tweezers[0].ω
    assert not levisim_warnings


def test_mixed_tweezer_wavelengths_warn(levisim_warnings):
    mtrap = MultiTrap(num_traps=2, Cartesian_axes_per_trap=1, tweezers=[Tweezer(), Tweezer(λ=1550*nm)])
    assert mtrap.cavity.ωtw == Tweezer().ω
    assert any('different wavelengths' in message for message in levisim_warnings)


def test_toy_parameters_keep_the_cavity_kwargs():
    from levisim.physics.cavity import Cavity
    toy_params = dict(Ω_model='custom', toy_Ωjn_dict={'x1': 100*kHz}, gjn_dict={'x1': -10*kHz})
    mtrap = MultiTrap(num_traps=1, Cartesian_axes_per_trap=1, toy_params=toy_params)
    assert mtrap.cavity.ωtw == Cavity().ωtw


def test_a_phase_given_to_the_drive_tweezer_is_not_ignored_in_silence(levisim_warnings):
    """The rule above in a warning: with φ on the drive alone the pair would be the φ2 = 0 one"""
    trap = Trap(tweezer=TWEEZER_976, bead=BEADS[1], cavity_drive_tweezer=Tweezer(Power=250*mW, φ=90*degrees))
    [message] = levisim_warnings
    assert 'φ = 1.571 rad of the cavity_drive_tweezer is not used' in message and 'φn_dict' in message
    assert trap._drive_phase == 0
    # the same phase, modulo 2π, and the default φ = 0 of a drive say nothing else than the trapping tweezer
    held = Tweezer(Power=300*mW, λ=976*nm, φ=90*degrees)
    Trap(tweezer=held, bead=BEADS[1], cavity_drive_tweezer=Tweezer(Power=250*mW, φ=450*degrees))
    Trap(tweezer=held, bead=BEADS[1], cavity_drive_tweezer=TWEEZER_1064)
    assert len(levisim_warnings) == 1


# --------------------------------------------------------------------------------------------------
# traps given by their `fields`
# --------------------------------------------------------------------------------------------------
def stiffness(Ω, bead):
    return bead.m * np.diag([Ω[axis]**2 for axis in 'xyz'])


@pytest.mark.parametrize('Φ', [π/2, 1.0])
def test_a_trap_without_light_couples_as_an_optical_trap_of_its_frequencies(Φ):
    """MultiTrap refused a trap without a tweezer, which docs/concepts/traps_as_fields.md describes"""
    drives = [Tweezer(Power=50*mW, θ=40*degrees), Tweezer(Power=60*mW, θ=40*degrees, φ=70*degrees)]
    beads = [Bead(r=60*nm, Φ=Φ), Bead(r=65*nm, Φ=Φ + 0.3)]
    common = {
        'Cartesian_axes_per_trap': 3, 'beads': beads, 'static_cavity_shifts': False, 'gas_kwargs': {'P': 1e-7*mbar},
        'cavity_kwargs': {'Δ': -300*kHz, 'κ': 200*kHz, 'L': 1e-2},
    }
    dark = MultiTrap(trap_kwargs=[
        {'fields': [HarmonicPotential(stiffness(Ω, bead))], 'cavity_drive_tweezer': drive}
        for Ω, bead, drive in zip((Ω1, Ω2), beads, drives)
    ], **common)
    optical = MultiTrap(tweezers=drives, trap_kwargs=[{'override_Ω_dict': Ω} for Ω in (Ω1, Ω2)], **common)
    assert dark.num_traps == 2 and dark.tweezers == [None, None]
    assert not dark.traps[0].has_optical_field
    assert dark.φn_dict == pytest.approx({1: 0.0, 2: 70*degrees}, rel=1e-14, abs=0)
    np.testing.assert_allclose(dark.drift_matrix, optical.drift_matrix, rtol=1e-11, atol=1e-6)
    # the light that the bead scatters into the cavity is the only one that recoils
    assert dark.recoil_heating_rate_dict == pytest.approx(optical.recoil_heating_rate_dict, rel=1e-11, abs=0)
    np.testing.assert_allclose(steady_state_covariance(dark), steady_state_covariance(optical), rtol=1e-8, atol=1e-8)


def test_phases_of_traps_without_light():
    drive = Tweezer(Power=50*mW, θ=45*degrees)
    trap_kwargs = [{'fields': [HarmonicPotential(stiffness(Ω, BEADS[0]))], 'cavity_drive_tweezer': drive} for Ω in (Ω1, Ω2)]
    mtrap = MultiTrap(trap_kwargs=trap_kwargs, beads=BEADS, φn_dict={2: 90*degrees}, cavity_dispersive_coupling=False)
    assert np.angle(mtrap.dimensions['x2'].G / mtrap.dimensions['x1'].G) == pytest.approx(90*degrees, abs=1e-12)
    assert drive.φ == 0 and mtrap.traps[1].cavity_drive_tweezer.φ == 90*degrees


def test_the_fields_of_a_trap_replace_its_tweezer():
    """All elements in `fields`, or a tweezer and `extra_fields`: the same trap"""
    push = HarmonicPotential(1e-7 * np.eye(3))
    tweezers = [Tweezer(φ=0.4), Tweezer(wx0=0.9*μm, φ=1.1)]
    recoil = PhotonRecoil(tweezers[1])
    listed = MultiTrap(tweezers=[tweezers[0], None], trap_kwargs=[{}, {'fields': [push, tweezers[1], recoil], 'β': 0.0}], φn_dict={2: 1.5})
    shorthand = MultiTrap(tweezers=tweezers, trap_kwargs=[{}, {'extra_fields': [push], 'photon_recoil': True, 'β': 0.0}], φn_dict={2: 1.5})
    np.testing.assert_allclose(listed.drift_matrix, shorthand.drift_matrix, rtol=1e-12, atol=1e-6)
    assert listed.φn_dict == {1: 0.4, 2: 1.5}
    # what was passed in keeps its phase, and the recoil its light
    assert tweezers[1].φ == 1.1 and recoil.tweezer is tweezers[1]
    assert listed.traps[1].fields_of_type(PhotonRecoil)[0].tweezer is listed.traps[1].tweezer is listed.tweezers[1]


def test_nonlinear_model_of_a_trap_without_light_agrees_with_the_linear_theory_at_the_node():
    """At the node the particle rests at the trap centre, so both linearise at the same point"""
    drive = Tweezer(Power=50*mW, θ=45*degrees, φ=0.4)
    kwargs = {
        'trap_kwargs': [{'fields': [HarmonicPotential(stiffness(Ω1, BEADS[0]))], 'cavity_drive_tweezer': drive}],
        'beads': [Bead(r=62.5*nm, ρ=2200.0, Φ=π/2)], 'Cartesian_axes_per_trap': 3,
    }
    mtrap, at_equilibrium = MultiTrap(**kwargs), MultiTrap.from_nonlinear_equilibrium(**kwargs)
    assert np.max(np.abs(at_equilibrium.equilibrium_displacements)) < 1e-15
    assert abs(mtrap.dimensions['x1'].G) > 1*kHz
    np.testing.assert_allclose(at_equilibrium.drift_matrix, mtrap.drift_matrix, rtol=1e-6, atol=1.0)


@pytest.mark.parametrize('kwargs, error, words', [
    ({'tweezers': [Tweezer()], 'trap_kwargs': [{'fields': [Tweezer()]}]}, ValueError, 'both describe traps'),
    ({'tweezers': [None]}, ValueError, "give no 'fields'"),
    ({'trap_kwargs': [{'fields': [HarmonicPotential(1e-6)]}]}, MissingOpticalFieldError, 'cavity_drive_tweezer'),
])
def test_what_a_trap_needs_is_named(kwargs, error, words):
    with pytest.raises(error, match=words):
        MultiTrap(num_traps=1, **kwargs)
