"""
Force elements (levisim.physics.fields) and the multi-field Trap

- the Tweezer element reproduces Trap.Ftw / Utw / F_scattering bit for bit
- stiffness tensors: closed form vs central differences, sums of elements, off-diagonal couplings
- optical-only quantities raise without an optical element
- a trap made of a HarmonicPotential only simulates with the expected Ω and equipartition
- gravity sag g/Ω², the gravity keyword vs a Gravity element
- find_equilibrium against closed forms, and what it does where nothing holds the particle
- the shorthand Trap(tweezer=, bead=) equals the explicit fields list, number for number
"""

import pickle
import warnings

import numpy as np
import pytest
from scipy.optimize import brentq
from scipy.signal import welch

from levisim.core.constants import g, kB, ħ
from levisim.core.units import Hz, degrees, kHz, mbar, mm, ms, mW, nm, μm, μs
from levisim.core.warnings import LevisimWarning
from levisim.physics.bead import Bead
from levisim.physics.dark_focus import DarkFocusTweezer
from levisim.physics.fields import (
    SIMULATION_GROUPS,
    EddyCurrentDamping,
    Feedback,
    ForceElement,
    Gravity,
    HarmonicPotential,
    LocalFieldExpansion,
    PaulTrap,
    PhotonRecoil,
    UniformElectricField,
)
from levisim.physics.gas import Gas
from levisim.physics.kick import Kick
from levisim.physics.material import Material
from levisim.physics.materials import DIAMOND
from levisim.physics.particle import Sphere
from levisim.physics.trap import MissingOpticalFieldError, Trap
from levisim.physics.tweezer import Tweezer
from levisim.simulation import FreeSpaceSimulation

POINTS = [
    (0.0, 0.0, 0.0),
    (10*nm, -20*nm, 30*nm),
    (-50*nm, 40*nm, -100*nm),
    (300*nm, 250*nm, 900*nm),
]
TWEEZERS = [Tweezer(), Tweezer(λ=1550*nm, Power=0.3, wx0=1.1e-6, wy0=1.2e-6)]
BEADS = [Bead(), Bead(r=75*nm, ρ=2200.0), Bead(permittivity_model='Malitson')]


# --------------------------------------------------------------------------------------------------
# the tweezer element is Trap's tweezer arithmetic
# --------------------------------------------------------------------------------------------------
@pytest.mark.parametrize('tweezer', TWEEZERS)
@pytest.mark.parametrize('bead', BEADS)
def test_tweezer_force_is_bit_identical_to_trap_Ftw(tweezer, bead):
    trap = Trap(tweezer=tweezer, bead=bead)
    for point in POINTS:
        F = tweezer.force(point, 0.0, bead)
        assert np.array_equal(F, np.array(trap.Ftw(*point)))
        assert np.array_equal(F, np.array([trap.Ftwx(*point), trap.Ftwy(*point), trap.Ftwz(*point)]))
        assert tweezer.potential(point, bead) == trap.Utw(*point)
        assert PhotonRecoil(tweezer).force(point, 0.0, bead)[2] == trap.F_scattering(*point)
    assert tweezer.effective_polarisability(bead) == trap.α_eff


@pytest.mark.parametrize('tweezer', TWEEZERS)
def test_tweezer_stiffness_closed_form_matches_finite_differences(tweezer):
    bead = Bead()
    closed = tweezer.stiffness(None, bead)
    numerical = ForceElement.stiffness(tweezer, None, bead)  # central differences of force
    assert np.allclose(np.diag(numerical), np.diag(closed), rtol=1e-6, atol=0)
    assert np.all(np.abs(numerical - np.diag(np.diag(numerical))) <= 1e-9 * np.max(closed))
    trap = Trap(tweezer=tweezer, bead=bead)
    assert np.array_equal(trap.stiffness_tensor, closed)
    assert (trap.kx, trap.ky, trap.kz) == tuple(np.diag(closed))


def test_tweezer_stiffness_off_focus_matches_Ωj_at_z_eq():
    """Off the focus the element uses central differences, the same scheme as Trap.Ωj_at_z_eq"""
    trap = Trap(photon_recoil=True)
    r0 = (0.0, 0.0, trap.z_eq_exact)
    K = trap.tweezer.stiffness(r0, trap.bead) + PhotonRecoil(trap.tweezer).stiffness(r0, trap.bead)
    Ω = np.sqrt(np.diag(K) / trap.bead.m)
    expected = np.array([trap.Ωj_at_z_eq[axis] for axis in 'xyz'])
    assert np.allclose(Ω, expected, rtol=1e-9)
    shifted = Trap(photon_recoil=True, linearisation_point='equilibrium')
    assert np.allclose(shifted.linearisation_point, r0, rtol=1e-8, atol=1e-15)
    assert np.allclose([shifted.Ωj[axis] for axis in 'xyz'], expected, rtol=1e-6)


def test_tweezer_noise_is_the_photon_recoil_heating():
    trap = Trap()
    S = trap.tweezer.noise(trap.bead)
    assert np.count_nonzero(S - np.diag(np.diag(S))) == 0
    for index, axis in enumerate('xyz'):
        rate = S[index, index] / (2 * trap.bead.m * ħ * trap.Ωj[axis])
        assert rate == pytest.approx(trap.photon_recoil_heating_rates[axis], rel=1e-12)
    assert np.array_equal(trap.field_noise_psd, S)


# --------------------------------------------------------------------------------------------------
# stiffness tensors add; off-diagonal parts become couplings
# --------------------------------------------------------------------------------------------------
def test_tweezer_and_harmonic_stiffness_tensors_add():
    tweezer, bead = Tweezer(), Bead()
    K_h = np.array([2e-7, 3e-7, 5e-8])
    trap = Trap(fields=[tweezer, HarmonicPotential(K_h)], particle=bead)
    K_tw = tweezer.stiffness(None, bead)
    assert np.array_equal(trap.stiffness_tensor, K_tw + np.diag(K_h))
    for index, axis in enumerate('xyz'):
        assert trap.Ωj[axis] == np.sqrt((K_tw[index, index] + K_h[index]) / bead.m)
    assert all(value == 0 for value in trap.intra_trap_couplings.values())
    # no Feedback element: only gas damping
    assert trap.Γ_fbx == trap.Γ_fby == trap.Γ_fbz == 0.0
    assert trap.Γx == trap.Γth
    # the simulated field force is the sum of both forces
    point = POINTS[2]
    expected = np.array(trap.Ftw(*point)) + HarmonicPotential(K_h).force(point, 0.0, bead)
    assert np.array_equal(np.array(trap.field_force(*point)), expected)


def test_off_diagonal_stiffness_gives_intra_trap_couplings():
    bead = Bead()
    θ = 0.3
    R = np.array([[np.cos(θ), -np.sin(θ), 0], [np.sin(θ), np.cos(θ), 0], [0, 0, 1]])
    K = R @ np.diag([2e-6, 1e-6, 3e-7]) @ R.T
    trap = Trap(fields=[HarmonicPotential(K)], particle=bead)
    assert np.allclose(trap.stiffness_tensor, K, rtol=0, atol=1e-20)
    zpf = {'x': trap.x_zpf, 'y': trap.y_zpf, 'z': trap.z_zpf}
    gxy = -K[0, 1] * zpf['x'] * zpf['y'] / ħ
    assert trap.intra_trap_couplings['xy'] == pytest.approx(gxy, rel=1e-12)
    assert trap.intra_trap_couplings['yx'] == pytest.approx(gxy, rel=1e-12)
    assert trap.intra_trap_couplings['xz'] == 0 and trap.intra_trap_couplings['yz'] == 0
    g_matrix = trap.intra_trap_coupling_matrix
    assert np.allclose(g_matrix, g_matrix.T) and np.all(np.diag(g_matrix) == 0)
    # Ωj come from the diagonal only
    assert trap.Ωx == np.sqrt(K[0, 0] / bead.m)


@pytest.mark.parametrize('element', [
    HarmonicPotential([1e-6, 2e-6, 3e-7], centre=(5*nm, 0, -3*nm)),
    Gravity(),
    Feedback(1*kHz, 2*kHz, 3*kHz),
])
def test_closed_form_stiffness_matches_finite_differences(element):
    bead = Bead()
    for r0 in POINTS:
        numerical = ForceElement.stiffness(element, r0, bead)
        assert np.allclose(numerical, element.stiffness(r0, bead), rtol=1e-6, atol=1e-18)


def test_harmonic_potential_force_is_minus_gradient():
    element = HarmonicPotential(np.array([[2.0, 0.5, 0.0], [0.5, 1.0, 0.1], [0.0, 0.1, 3.0]]) * 1e-6, centre=(1*nm, 2*nm, 0))
    r, h = np.array([30*nm, -20*nm, 10*nm]), 1e-12
    gradient = [(element.potential(r + h*e, None) - element.potential(r - h*e, None)) / (2*h) for e in np.eye(3)]
    assert np.allclose(element.force(r, 0.0, None), -np.array(gradient), rtol=1e-6, atol=0)
    with pytest.raises(ValueError, match='symmetric'):
        HarmonicPotential([[1, 2, 0], [0, 1, 0], [0, 0, 1]])


# --------------------------------------------------------------------------------------------------
# optical-only quantities
# --------------------------------------------------------------------------------------------------
OPTICAL_ONLY = [
    'tweezer', 'α_eff', 'U_depth', 'v_escape', 'photon_recoil_heating_rates', 'σ_scattering', 'z_eq',
    'z_eq_exact', 'Ωj_at_z_eq', 'σ_Rayleigh', 'max_Ftwx', 'drive_tweezer', 'cavity_drive_field',
]


@pytest.mark.parametrize('name', OPTICAL_ONLY)
def test_optical_only_quantities_raise_without_an_optical_field(name):
    trap = Trap(fields=[HarmonicPotential.from_frequencies([100*kHz, 120*kHz, 40*kHz], Bead().m)])
    with pytest.raises(MissingOpticalFieldError, match='no optical field'):
        getattr(trap, name)
    with pytest.raises(ValueError):
        trap.Ftw(0, 0, 0)


def test_non_optical_trap_has_mechanical_quantities():
    m = Bead().m
    trap = Trap(fields=[HarmonicPotential.from_frequencies([100*kHz, 120*kHz, 40*kHz], m)], Γ_fbx=1*kHz)
    assert not trap.has_optical_field
    assert trap.Ωx == pytest.approx(100*kHz, rel=1e-14)
    assert trap.Γx == trap.Γth + 1*kHz and trap.Γ_fby == 0.0
    for name in ('A', 'T_eff', 'Qx', 'x_zpf', 'equipartition_factor', 'Sth', 'theory'):
        getattr(trap, name)
    assert 'fields = [HarmonicPotential, Feedback]' in trap.info_str
    with pytest.raises(ValueError, match='no optical field'):
        Trap(fields=[HarmonicPotential(1e-6)], photon_recoil=True)
    # a cavity drive can still be given explicitly (design: a non-optical trap scatters nothing)
    drive = Tweezer()
    driven = Trap(fields=[HarmonicPotential(1e-6)], cavity_drive_tweezer=drive)
    assert driven.drive_tweezer is drive


def test_a_repelled_axis_gives_nan_with_a_levisim_warning():
    """k < 0 along an axis: Ω is nan, with a LevisimWarning naming the axis, not numpy's sqrt RuntimeWarning (#172)"""
    trap = Trap(fields=[HarmonicPotential([1e-6, -1e-6, 1e-6])])
    with warnings.catch_warnings():
        warnings.simplefilter('error', RuntimeWarning)
        with pytest.warns(LevisimWarning, match='not trapped along y') as caught:
            Ωy = trap.Ωy
    assert np.isnan(Ωy) and len(caught) == 1
    with pytest.warns(LevisimWarning, match='not trapped along y'):
        assert np.isnan(trap.Ωj['y']) and trap.Ωj['x'] > 0


# --------------------------------------------------------------------------------------------------
# construction rules, properties and pickles
# --------------------------------------------------------------------------------------------------
def test_shorthand_builds_tweezer_and_feedback():
    tweezer, kick = Tweezer(), Kick(start=0.1*ms)
    trap = Trap(tweezer=tweezer, photon_recoil=True, kicks=[kick])
    assert [type(element) for element in trap.fields] == [Tweezer, Feedback, PhotonRecoil, Kick]
    assert trap.tweezer is tweezer and trap.fields[2].tweezer is tweezer
    assert (trap.Γ_fbx, trap.Γ_fby, trap.Γ_fbz) == (2.1*kHz, 2.5*kHz, 0.0)
    assert trap.kicks == [kick] and trap.photon_recoil


def test_feedback_damping_rates_are_in_the_order_x_y_z():
    np.testing.assert_array_equal(Feedback(1*kHz, 2*kHz, 3*kHz).damping_rates(), [1*kHz, 2*kHz, 3*kHz])


def test_construction_errors():
    with pytest.raises(ValueError, match='inside fields'):
        Trap(fields=[Tweezer()], tweezer=Tweezer())
    with pytest.raises(TypeError, match='ForceElement'):
        Trap(fields=[Tweezer(), 'gravity'])
    with pytest.raises(ValueError, match='Feedback element'):
        Trap(fields=[Tweezer(), Feedback(1.0)], Γ_fbx=2.0)
    with pytest.raises(ValueError, match='linearisation_point'):
        Trap(linearisation_point='focus')


@pytest.mark.parametrize('name, make', [
    ('position', lambda values: Trap(position=values)),
    ('linearisation_point', lambda values: Trap(linearisation_point=values)),
    ('centre', lambda values: HarmonicPotential(1e-6, centre=values)),
    ('centre', lambda values: PaulTrap(100.0, 6e5, centre=values)),
    ('geometry', lambda values: PaulTrap(100.0, 6e5, geometry=values)),
    ('E', lambda values: UniformElectricField(values)),
    ('position', lambda values: EddyCurrentDamping(LocalFieldExpansion((0, 0, 1)), values)),
])
def test_an_array_that_is_edited_later_does_not_move_what_was_made_with_it(name, make):
    # as in a loop that builds a row of traps from one position array
    values = np.array([1e-6, 2e-6, -3e-6])
    made = make(values)
    values += 5e-6
    np.testing.assert_array_equal(getattr(made, name), [1e-6, 2e-6, -3e-6])


@pytest.mark.parametrize('settings', [{}, dict(dc_r0=3*mm), dict(dc_geometry=(-0.5, -0.5, 1.0)), dict(κ_dc=0.7)])
@pytest.mark.parametrize('name, value', [
    ('r0', 2*mm), ('geometry', (1.0, -1.0, 0.0)), ('κ_geom', 0.5), ('dc_r0', 2*mm), ('dc_geometry', (1.0, -1.0, 0.0)), ('κ_dc', 0.4),
])
def test_a_paul_trap_with_an_assigned_parameter_is_the_trap_made_with_it(settings, name, value):
    # the dc potential follows the rf electrodes unless it was given electrodes of its own
    particle, r = Sphere(r=100*nm, charge=500), (1*μm, 2*μm, -3*μm)
    made = PaulTrap(100.0, 2*np.pi * 20*kHz, U_dc=1.5, **{**settings, name: value})
    assigned = PaulTrap(100.0, 2*np.pi * 20*kHz, U_dc=1.5, **settings)
    setattr(assigned, name, value)
    for t in (0.0, 1e-5):
        np.testing.assert_allclose(assigned.force(r, t, particle), made.force(r, t, particle), rtol=1e-14, atol=0)
    np.testing.assert_allclose(assigned.mathieu_parameters(particle), made.mathieu_parameters(particle), rtol=1e-14, atol=0)


def test_a_harmonic_potential_takes_a_new_stiffness():
    element = HarmonicPotential(1e-6)
    for K in (2e-6, (1e-6, 2e-6, 3e-6), [[2e-6, 1e-7, 0], [1e-7, 3e-6, 0], [0, 0, 1e-6]]):
        element.K = K
        np.testing.assert_array_equal(element.stiffness(), HarmonicPotential(K).stiffness())
    with pytest.raises(ValueError, match='symmetric'):
        element.K = [[2e-6, 1e-7, 0], [0, 3e-6, 0], [0, 0, 1e-6]]
    # the name of the keyword is that of a method, which a number must not replace
    with pytest.raises(AttributeError, match='assign the new stiffness to K'):
        element.stiffness = 5e-6


def test_property_setters_edit_the_fields():
    trap = Trap()
    trap.Γ_fbx = 7*kHz
    assert trap.fields[1].Γ_fbx == 7*kHz
    trap.photon_recoil = True
    assert isinstance(trap.fields[-1], PhotonRecoil)
    trap.photon_recoil = False
    assert not trap.fields_of_type(PhotonRecoil)
    kicks = [Kick(start=0.0), Kick(start=1*ms)]
    trap.kicks = kicks
    assert trap.kicks == kicks
    new_tweezer = Tweezer(Power=0.2)
    trap.photon_recoil = True
    trap.tweezer = new_tweezer
    assert trap.fields[0] is new_tweezer and trap.fields_of_type(PhotonRecoil)[0].tweezer is new_tweezer
    bare = Trap(fields=[HarmonicPotential(1e-6)])
    bare.Γ_fbz = 1*kHz
    assert bare.fields_of_type(Feedback)[0].Γ_fbz == 1*kHz


def test_explicit_fields_equal_the_shorthand():
    tweezer, bead = Tweezer(), Bead(r=70*nm)
    short = Trap(tweezer=tweezer, bead=bead, Γ_fbx=3*kHz, Γ_fby=1*kHz, Γ_fbz=0.5*kHz, photon_recoil=True)
    # (β: the shorthand's directed noise β = √2, which an explicit fields= trap does not have by default)
    explicit = Trap(fields=[tweezer, Feedback(3*kHz, 1*kHz, 0.5*kHz), PhotonRecoil(tweezer)], particle=bead,
                    β=np.sqrt(2))
    for name in ('kx', 'ky', 'kz', 'Ωx', 'Ωy', 'Ωz', 'Γx', 'Γy', 'Γz', 'U_depth', 'z_eq'):
        assert getattr(short, name) == getattr(explicit, name), name
    traces = []
    for trap in (short, explicit):
        sim = FreeSpaceSimulation(trap=trap, num_samples=2000, seed=5, backend='numpy')
        sim.simulate_dynamics()
        traces.append(np.concatenate([sim.traces[axis].values for axis in 'xyz']))
    assert np.array_equal(*traces)


def test_legacy_pickle_state_is_converted():
    trap = Trap(photon_recoil=True, kicks=[Kick(start=0.0)], Γ_fbz=1*kHz)
    state = trap.__getstate__()
    fields = state.pop('_fields')
    state.pop('linearisation_point')
    state.update(tweezer=fields[0], Γ_fbx=2.1*kHz, Γ_fby=2.5*kHz, Γ_fbz=1*kHz, photon_recoil=True, kicks=fields[3:])
    restored = Trap.__new__(Trap)
    restored.__setstate__(state)
    assert restored.tweezer is fields[0] and restored.photon_recoil and len(restored.kicks) == 1
    assert restored.Γ_fbz == 1*kHz
    assert pickle.loads(pickle.dumps(trap)).Ωx == trap.Ωx


def test_element_plan_follows_in_place_edits_of_fields():
    trap = Trap()
    assert not trap.photon_recoil
    trap.fields.append(PhotonRecoil(trap.tweezer))
    assert trap.photon_recoil
    trap.fields[0] = Tweezer(Power=0.1)
    assert trap.tweezer is trap.fields[0]
    del trap.fields[0]
    assert not trap.has_optical_field
    trap.fields += [HarmonicPotential(1e-6)]
    assert trap.fields_in_group('field')[0] is trap.fields[-1]
    trap.fields = [Tweezer()]
    assert trap.has_optical_field and not trap.photon_recoil


def test_kick_element_force_matches_trap_kick_force():
    kick = Kick(start=0.1*ms, duration=1e-5, K=50, θ=0.4)
    trap = Trap(kicks=[kick])
    t = 0.105*ms
    Fx, Fy = trap.kick_force(t)
    F = kick.force((0, 0, 0), t, trap.bead, gas=trap.gas)
    assert np.allclose(F, [Fx, Fy, 0.0], rtol=1e-15, atol=0)
    assert not np.any(kick.force((0, 0, 0), 0.0, trap.bead, gas=trap.gas))
    with pytest.raises(ValueError, match='gas'):
        kick.force((0, 0, 0), t, trap.bead)


def test_overlapping_kicks_add_up_and_share_their_momentum_over_time():
    """kick_force sums the active kicks; kick_impulse gives each kick's share of K·pth in the interval"""
    a = Kick(start=1.0*ms, duration=4e-6, K=10, θ=0.3)
    b = Kick(start=1.0*ms + 2e-6, duration=8e-6, K=-3, θ=1.1)
    trap = Trap(kicks=[a, b])
    p_a = 10 * trap.gas.pth * np.array([np.cos(0.3), np.sin(0.3)])
    p_b = -3 * trap.gas.pth * np.array([np.cos(1.1), np.sin(1.1)])
    np.testing.assert_allclose(trap.kick_force(1.0*ms + 3e-6), p_a / 4e-6 + p_b / 8e-6, rtol=1e-12)
    # the interval holds the last 3 μs of a's 4 μs and the first 5 μs of b's 8 μs
    np.testing.assert_allclose(trap.kick_impulse(1.0*ms + 1e-6, 1.0*ms + 7e-6), 3/4 * p_a + 5/8 * p_b, rtol=1e-8)
    np.testing.assert_allclose(trap.kick_impulse(0, 1), p_a + p_b, rtol=1e-8)
    assert trap.kick_impulse(0, 1.0*ms) == (0, 0)


@pytest.mark.parametrize('duration', [0.0, -1e-7, np.nan, np.inf])
def test_kick_needs_a_positive_duration(duration):
    """F0 = K·pth/duration; a duration of 0 used to give a kick that never acts"""
    with pytest.raises(ValueError, match='duration must be positive'):
        Kick(duration=duration)


def test_kick_end_follows_start_and_duration():
    kick = Kick(start=1.0*ms, duration=2e-6)
    kick.start = 3.0*ms
    assert kick.end == 3.0*ms + 2e-6 and kick.is_active(3.0*ms + 1e-6) and not kick.is_active(1.0*ms + 1e-6)


# --------------------------------------------------------------------------------------------------
# gravity
# --------------------------------------------------------------------------------------------------
def test_gravity_sag_is_g_over_Ω_squared():
    bead = Bead()
    Ω = np.array([100, 150, 40]) * kHz
    for direction in [(-1, 0, 0), (0, 0, 1), (1, 1, 0)]:
        gravity = Gravity(direction=direction)
        trap = Trap(fields=[HarmonicPotential.from_frequencies(Ω, bead.m), gravity], particle=bead)
        r_eq = trap.find_equilibrium()
        assert np.allclose(r_eq, g * gravity.direction / Ω**2, rtol=1e-9, atol=1e-25)
    # gravity does not change the stiffness
    assert np.array_equal(trap.stiffness_tensor, np.diag(bead.m * Ω**2))


def test_gravity_force_and_energy_for_a_direction_vector_of_any_length():
    bead = Bead()
    pull = Gravity(direction=(0, 3, -4))
    F = bead.m * g * np.array([0, 0.6, -0.8])
    np.testing.assert_allclose(pull.force((0, 0, 0), 0.0, bead), F, rtol=1e-14)
    # moving the particle by r costs the work against the force
    r = np.array([50*nm, -30*nm, 1*μm])
    cost = pull.potential(r, bead) - pull.potential((0, 0, 0), bead)
    assert cost == pytest.approx(-F @ r, rel=1e-12, abs=0) and cost > 0


def test_gravity_keyword_equals_gravity_element():
    sims = [
        FreeSpaceSimulation(trap=Trap(), gravity=True, num_samples=1500, seed=2, backend='numpy'),
        FreeSpaceSimulation(trap=Trap(fields=[Tweezer(), Feedback(2.1*kHz, 2.5*kHz), Gravity()], β=np.sqrt(2)),
                            num_samples=1500, seed=2, backend='numpy'),
    ]
    for sim in sims:
        sim.simulate_dynamics()
    assert np.array_equal(sims[0].F_gravity, sims[1].F_gravity)
    for axis in 'xyz':
        assert np.array_equal(sims[0].traces[axis].values, sims[1].traces[axis].values)
    with pytest.raises(ValueError, match='twice'):
        FreeSpaceSimulation(trap=Trap(fields=[Tweezer(), Gravity()]), gravity=True)


# --------------------------------------------------------------------------------------------------
# find_equilibrium
# --------------------------------------------------------------------------------------------------
def test_find_equilibrium_of_every_bead_radius_is_the_gravitational_sag():
    """A Gaussian well under gravity has the root -g/Ωx² (to the anharmonic term 2x²/w² < 1e-8) at every radius"""
    for r in np.linspace(40, 300, 131) * nm:
        trap = Trap(tweezer=Tweezer(), bead=Sphere(r=r), extra_fields=[Gravity()])
        sag = trap.find_equilibrium()
        assert sag[0] == pytest.approx(-g / trap.Ωx**2, rel=1e-7, abs=0) and not np.any(sag[1:])


def test_find_equilibrium_under_radiation_pressure_is_the_closed_form_and_raises_without_one():
    """`z_eq_exact` solves the quadratic of gradient and scattering force; it raises where the light blows the bead out"""
    for r, held in ((61.8*nm, True), (78*nm, True), (100*nm, False)):
        trap = Trap(tweezer=Tweezer(Power=348*mW), bead=Sphere(r=r), photon_recoil=True)
        if held:
            assert trap.find_equilibrium(r_guess=(20*nm, -30*nm, 0)) == pytest.approx(
                [0, 0, trap.z_eq_exact], rel=1e-9, abs=1e-18)
        else:
            with pytest.raises(ValueError, match='No axial equilibrium'):
                trap.z_eq_exact
            with pytest.raises(RuntimeError, match='did not converge'):
                trap.find_equilibrium()
    # diamond in 5 mW falls out: the only other root is a saddle point 35 μm away, where nothing holds it
    falling = Trap(tweezer=Tweezer(Power=5*mW), bead=Sphere(r=127.3*nm, material=DIAMOND), extra_fields=[Gravity()],
                   photon_recoil=True)
    with pytest.raises(RuntimeError, match='leaves the trap'):
        falling.find_equilibrium()


@pytest.mark.parametrize('degrees_θ', [170, 120, 60])
def test_find_equilibrium_in_a_displaced_dark_focus(degrees_θ):
    """
    The dark focus of equal LG00 and LG01 weights and phase θ lies at z = zR tan((θ - π)/2), and so does the
    equilibrium of a point dipole; that of a sphere is where the intensity averaged over its volume is lowest
    """
    optics = {'Power': 18*mW, 'λ': 780*nm, 'NA': 0.46, 'n_medium': 1.53, 'θ': degrees_θ*degrees}
    bead = Sphere(r=100*nm, λ=780*nm)

    def equilibrium(dark):
        return Trap(fields=[dark], particle=bead, linearisation_point='equilibrium').linearisation_point

    point = DarkFocusTweezer(**optics, mie_overlap=False)
    focus = point.zR * np.tan((degrees_θ*degrees - np.pi) / 2)
    assert equilibrium(point) == pytest.approx([0, 0, focus], rel=1e-9, abs=1e-18)

    # the volume average written as an integral over slices of the sphere, each a disc of radius R√(1 - u²)
    u, weight_u = np.polynomial.legendre.leggauss(40)
    v, weight_v = (u + 1) / 2, weight_u / 2

    def mean_intensity(z):
        ρ = bead.r * np.sqrt((1 - u[:, None]**2) * v)
        return 0.75 * weight_u @ ((1 - u**2) * (point.intensity(ρ, z + bead.r * u[:, None]) @ weight_v))

    def slope(z, h=2*nm):
        return 8 * (mean_intensity(z + h) - mean_intensity(z - h)) - mean_intensity(z + 2*h) + mean_intensity(z - 2*h)

    expected = brentq(slope, focus - 30*nm, focus + 30*nm, xtol=1e-16)
    assert abs(expected - focus) > 0.5*nm
    assert equilibrium(DarkFocusTweezer(**optics)) == pytest.approx([0, 0, expected], rel=1e-6, abs=1e-18)


class PeriodicOrQuartic(ForceElement):
    """U = -U0 cos²(kx) + ½ κ z² + c y⁴: wells at x = nλ/2, no stiffness along y at the origin"""

    U0, k, κ, c = 1e-19, 2*np.pi / (1064*nm), 1e-6, 2e6

    def force(self, r, t, particle):
        x, y, z = r
        return np.array([-self.U0 * self.k * np.sin(2 * self.k * x), -4 * self.c * y**3, -self.κ * z])


def test_find_equilibrium_settles_in_the_well_it_starts_in_and_in_a_well_without_stiffness():
    bead = Sphere(r=50*nm)
    trap = Trap(fields=[PeriodicOrQuartic()], particle=bead)
    for start, well in ((200, 0), (300, 532), (700, 532), (1000, 1064)):
        assert trap.find_equilibrium(r_guess=(start*nm, 0, 0)) == pytest.approx([well*nm, 0, 0], rel=1e-9, abs=1e-18)
    # the weight along y is balanced by the quartic force alone, 4c|y|³ = mg
    heavy = Trap(fields=[PeriodicOrQuartic(), Gravity(direction=(0, -1, 0))], particle=bead)
    y = -(bead.m * g / (4 * PeriodicOrQuartic.c))**(1/3)
    assert heavy.find_equilibrium() == pytest.approx([0, y, 0], rel=1e-9, abs=1e-18)


def test_find_equilibrium_warns_where_the_forces_balance_but_do_not_hold_the_particle():
    """The focus of a tweezer repels a particle of permittivity below that of vacuum: a balance, but no trap"""
    bubble = Sphere(r=50*nm, material=Material('bubble', ρ=2000.0, permittivity=0.5))
    with pytest.warns(LevisimWarning, match='not trapped'):
        trap = Trap(tweezer=Tweezer(), bead=bubble)
    calls = (trap.find_equilibrium, lambda: Trap(tweezer=Tweezer(), bead=bubble, linearisation_point='equilibrium'))
    for call in calls:
        with pytest.warns(LevisimWarning) as caught:
            call()
        [warning] = [w for w in caught if 'do not hold the particle' in str(w.message)]
        assert warning.filename == __file__
    with pytest.raises(RuntimeError, match='nothing balances'):
        Trap(fields=[Gravity()], particle=Sphere(r=50*nm)).find_equilibrium()


def test_find_equilibrium_is_silent_for_free_axes_and_traps_that_hold():
    bead = Bead()
    guide = HarmonicPotential([1e-6, 1e-6, 0])           # nothing holds nor pushes the particle along z
    with warnings.catch_warnings():
        warnings.simplefilter('error')
        assert Trap(fields=[guide, Gravity()], particle=bead).find_equilibrium() == pytest.approx(
            [-bead.m * g / 1e-6, 0, 0], rel=1e-12, abs=0)
        assert not np.any(Trap(linearisation_point='equilibrium').linearisation_point)
        assert not np.any(Trap(fields=[], linearisation_point='equilibrium').linearisation_point)


# --------------------------------------------------------------------------------------------------
# simulations of non-tweezer traps
# --------------------------------------------------------------------------------------------------
@pytest.mark.slow
def test_harmonic_only_trap_simulates_with_expected_Ω_and_equipartition():
    bead = Bead()
    Ω = np.array([200, 160, 120]) * kHz
    trap = Trap(fields=[HarmonicPotential.from_frequencies(Ω, bead.m)], particle=bead,
                gas=Gas(P=10*mbar), β=0.0)
    Δt = 1e-7
    # 0.1 s holds about 7000 energy relaxation times: the variances scatter by 1.6 %
    sim = FreeSpaceSimulation(trap=trap, num_samples=1_000_000, Δt=Δt, seed=21, backend='auto')
    sim.simulate_dynamics()
    # a HarmonicPotential has a compiled force (numba_elements), so 'auto' compiles this long run
    from levisim.simulation.backends import numba_available
    assert sim.backend_used == ('numba' if numba_available() else 'numpy')
    for index, axis in enumerate('xyz'):
        x = sim.traces[axis].values
        variance = np.var(x)
        expected = kB * trap.gas.T / (bead.m * Ω[index]**2)
        assert variance == pytest.approx(expected, rel=0.06, abs=0), axis
        f, S = welch(x, fs=1/Δt, nperseg=2**14)
        assert f[np.argmax(S)] == pytest.approx(Ω[index] / Hz, rel=0.02), axis


def test_numba_falls_back_to_numpy_for_other_elements():
    # skip when numba is missing OR disabled with LEVISIM_DISABLE_NUMBA (importorskip only covers the first)
    from levisim.simulation.backends import numba_available
    if not numba_available():
        pytest.skip('numba is not installed or is disabled')
    from levisim.simulation.backends import (
        AUTO_NUMBA_MIN_STEPS,
        UnsupportedBackendError,
    )

    class ConstantPush(ForceElement):
        """An element without a compiled force"""

        def force(self, r, t, particle):
            return np.array([1e-18, 0.0, 0.0])

    trap = Trap(fields=[Tweezer(), ConstantPush(), Feedback(2*kHz, 2*kHz)])
    # an explicit backend='numba' never runs another backend: it raises, naming the element
    with pytest.raises(UnsupportedBackendError, match='ConstantPush'):
        FreeSpaceSimulation(trap=trap, num_samples=200, seed=1, backend='numba')
    # backend='auto' falls back to the NumPy loop
    sim = FreeSpaceSimulation(trap=trap, num_samples=AUTO_NUMBA_MIN_STEPS, seed=1, backend='auto')
    assert 'ConstantPush' in sim._compiled_kernel_unsupported_fields()
    assert sim.backend_used == 'numpy'
    # a tweezer plus a HarmonicPotential compiles (numba_elements) and matches its NumPy run
    with_harmonic = Trap(fields=[Tweezer(), HarmonicPotential(1e-7), Feedback(2*kHz, 2*kHz)])
    runs = {backend: FreeSpaceSimulation(trap=with_harmonic, num_samples=2000, seed=4, backend=backend)
            for backend in ('numba', 'numpy')}
    assert runs['numba'].backend_used == 'numba'
    assert np.allclose(runs['numba'].x.values, runs['numpy'].x.values, rtol=1e-9, atol=1e-18)
    # the standard set, spelled as explicit fields, still compiles and matches its NumPy run
    explicit = Trap(fields=[Tweezer(), Feedback(2.1*kHz, 2.5*kHz), Gravity()], photon_recoil=True)
    runs = {}
    for backend in ('numba', 'numpy'):
        sim = FreeSpaceSimulation(trap=explicit, num_samples=2000, seed=4, backend=backend)
        sim.simulate_dynamics()
        runs[backend] = sim
    assert runs['numba'].backend_used == 'numba'
    assert np.allclose(runs['numba'].x.values, runs['numpy'].x.values, rtol=1e-9, atol=1e-18)


class Push(ForceElement):
    """The force F - K·r, in any simulation_group"""

    def __init__(self, F, K=0.0, group='field'):
        self.F, self.K, self.simulation_group = np.asarray(F, dtype=float), K, group

    def force(self, r, t, particle):
        return self.F - self.K * np.asarray(r)


class WithAPush:
    """Mixed into an element, adds a constant force to its `force`"""

    def force(self, r, t, particle, **kwargs):
        return np.asarray(super().force(r, t, particle, **kwargs)) + [2e-14, -1e-14, 3e-14]


def pushing(cls, *args, **kwargs):
    return type(f'Pushing{cls.__name__}', (WithAPush, cls), {})(*args, **kwargs)


OWN_FORCES = {
    **{f'group {group!r}': lambda tweezer, group=group: Push((2e-14, -1e-14, 3e-14), 1e-7, group) for group in SIMULATION_GROUPS},
    'Tweezer': lambda tweezer: pushing(Tweezer, θ=30*degrees),
    'HarmonicPotential': lambda tweezer: pushing(HarmonicPotential, 1e-7),
    'PaulTrap': lambda tweezer: pushing(PaulTrap, V_rf=100.0, Ω_rf=20*kHz),
    'Feedback': lambda tweezer: pushing(Feedback, 1*kHz, 2*kHz, 3*kHz),
    'PhotonRecoil': lambda tweezer: pushing(PhotonRecoil, tweezer),
    'Gravity': lambda tweezer: pushing(Gravity, direction=(1, 2, 3)),
    'Kick': lambda tweezer: pushing(Kick, start=0.0, duration=1*μs, K=5),
}


@pytest.mark.parametrize('name', list(OWN_FORCES))
def test_every_simulation_adds_the_force_of_every_element(name):
    """
    A particle at rest gets the momentum F·Δt of the plain sum of its elements' forces, in every simulation. Those of a
    user's element outside the 'field' group were left out in silence, by some simulations or by all of them
    """
    from levisim.multiphysics.multitrap import MultiTrap
    from levisim.simulation import MultiParticleFreeSpaceSimulation, RigidBodySimulation
    from levisim.simulation.nonlinear_cavity import NonlinearCavityModel
    bead, gas, r = Sphere(r=60*nm, charge=50), Gas(P=0.0), np.array([30*nm, -20*nm, 50*nm])
    tweezer = OWN_FORCES[name](None) if name == 'Tweezer' else Tweezer(θ=30*degrees)
    elements = [tweezer, HarmonicPotential(2e-7)] + ([] if name == 'Tweezer' else [OWN_FORCES[name](tweezer)])
    trap = Trap(fields=elements, particle=bead, gas=gas)
    expected = sum(np.asarray(e.force(tuple(r), 0.0, bead, **({'gas': gas} if isinstance(e, Kick) else {}))) for e in elements)

    step = dict(num_samples=1, Δt=1e-10, seed=1, backend='numpy')
    at_rest = np.zeros(6)
    momenta = {
        'free space': FreeSpaceSimulation(trap=trap, X0=[*r, 0, 0, 0], **step).X[-1, 3:6],
        'many particles': MultiParticleFreeSpaceSimulation(
            traps=[Trap(position=(0, 1*mm, 0)), trap], X0=[at_rest, [*r, 0, 0, 0]], **step).X[-1, 9:12],
        'rigid body': RigidBodySimulation(trap=trap, X0=[*r, 0, 0, 0, *bead.orientation, 0, 0, 0], **step).X[-1, 3:6],
    }
    for simulation, p in momenta.items():
        np.testing.assert_allclose(p / step['Δt'], expected, rtol=1e-3, err_msg=simulation)

    model = NonlinearCavityModel(MultiTrap(
        beads=[bead], trap_kwargs=[{'fields': elements}], gas_kwargs={'P': 0.0}, cavity_kwargs={'Δ': -300*kHz, 'κ': 400*kHz}))
    u = np.zeros((1, model.n))
    u[0, 2::2] = r / model.zpf.ravel()
    dp = model.term_drift(u, ('elements',), 0.0)[0, 3::2] * ħ / (2 * model.zpf.ravel())
    np.testing.assert_allclose(dp, expected, rtol=1e-12)

    if name not in ("group 'kick'", 'Kick', 'PaulTrap'):    # a kick and the rf force have no part in the equilibrium
        r_eq = trap.find_equilibrium()
        assert np.max(np.abs(sum(np.asarray(e.force(r_eq, 0.0, bead)) for e in elements))) < 1e-6 * np.max(np.abs(expected))


def test_an_unknown_simulation_group_raises():
    """The force of an element with a misspelt group acted nowhere"""
    with pytest.raises(ValueError, match="Push has the simulation_group 'fields'; it must be one of"):
        Trap(fields=[Tweezer(), Push((0, 0, 3e-14), group='fields')])


def test_force_element_defaults():
    element = ForceElement()
    with pytest.raises(NotImplementedError):
        element.force((0, 0, 0), 0.0, None)
    with pytest.raises(NotImplementedError):
        element.potential((0, 0, 0), None)
    assert not np.any(element.torque((0, 0, 0), 0.0, None))
    assert not np.any(element.noise(None)) and not np.any(element.damping_rates())
    assert not element.is_optical and Tweezer.is_optical
