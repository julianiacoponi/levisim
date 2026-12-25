"""
Tests of the opt-in free-space physics: photon recoil (scattering force) and the shifted z
equilibrium, gravity, and the Malitson SiO2 permittivity. Every feature defaults to off.
"""
import warnings

import numpy as np
import pytest

from levisim.core.constants import g, π
from levisim.core.units import kHz, nm, μm
from levisim.physics.bead import Bead, SiO2_refractive_index_Malitson
from levisim.physics.trap import Trap
from levisim.physics.tweezer import Tweezer
from levisim.simulation import FreeSpaceSimulation


Δt = 1e-7


def test_features_default_off():
    assert Bead().εr == 1.98
    assert Bead().permittivity_model is None
    trap = Trap()
    assert trap.photon_recoil is False
    assert trap.F_photon_recoil(0, 0, 0) == 0
    a = FreeSpaceSimulation(num_samples=500, Δt=Δt, seed=1)
    b = FreeSpaceSimulation(num_samples=500, Δt=Δt, seed=1, gravity=False, trap=Trap(photon_recoil=False))
    assert np.array_equal(a.X, b.X)


def test_malitson_sellmeier():
    # fused silica: n_D(589.3 nm) = 1.4585 and n(1064 nm) = 1.4496 (refractiveindex.info, Malitson page)
    assert SiO2_refractive_index_Malitson(589.3*nm) == pytest.approx(1.4585, abs=1e-4)
    assert SiO2_refractive_index_Malitson(1064*nm) == pytest.approx(1.4496, abs=1e-4)
    bead = Bead(permittivity_model='Malitson', λ=1064*nm)
    assert bead.εr == pytest.approx(1.4496**2, abs=3e-4)
    with pytest.raises(ValueError):
        Bead(permittivity_model='Malitson', εr=2.0)
    with pytest.raises(ValueError):
        SiO2_refractive_index_Malitson(5*μm)


def test_gouy_phase():
    tweezer = Tweezer()
    assert tweezer.Gouy(tweezer.zR) == pytest.approx(-π/4)
    assert tweezer.E_field_phase(0, 1e-9) - tweezer.E_field_phase(0, 0) == pytest.approx(-tweezer.ω * 1e-9)
    # axial phase gradient at focus matches k - 1/zR
    dz = 1e-12
    dphi_dz = (tweezer.E_field_phase(dz, 0) - tweezer.E_field_phase(-dz, 0)) / (2 * dz)
    assert dphi_dz == pytest.approx(tweezer.k - 1 / tweezer.zR, rel=1e-6)


def test_in_place_mutation_updates_derived_properties():
    from levisim.core.units import mbar
    from levisim.physics.gas import Gas

    tw = Tweezer()
    tr = Trap(tweezer=tw)
    Ωx_initial = tr.Ωx
    tw.Power = 4 * tw.Power
    assert tr.Ωx == pytest.approx(2 * Ωx_initial)
    assert Trap(tweezer=tw).Ωx == pytest.approx(2 * Ωx_initial)

    gas = Gas(P=4e-3 * mbar)
    tr_gas = Trap(gas=gas)
    Γ_initial = tr_gas.Γth
    gas.P = 2 * gas.P
    assert tr_gas.Γth == pytest.approx(2 * Γ_initial)

    bead = Bead()
    tr_bead = Trap(bead=bead)
    m_initial = bead.m
    bead.r = 2 * bead.r
    assert bead.m == pytest.approx(8 * m_initial, rel=1e-12, abs=0)
    assert tr_bead.bead.m == pytest.approx(8 * m_initial, rel=1e-12, abs=0)


def test_gas_mean_free_path_and_collision_rate():
    from levisim.core.constants import d_air, kB
    from levisim.core.units import mbar
    from levisim.physics.gas import Gas

    gas = Gas(P=4e-3 * mbar)
    tr = Trap(gas=gas)
    expected_mfp = kB * gas.T / (np.sqrt(2) * π * d_air**2 * gas.P)
    assert gas.mean_free_path == pytest.approx(expected_mfp)
    assert tr.mean_free_path == pytest.approx(expected_mfp)
    # molecular impacts on a sphere of radius r: n * v_th * π r²
    expected_rate = (gas.P / (kB * gas.T)) * gas.vth * π * tr.bead.r**2
    assert tr.collision_rate == pytest.approx(expected_rate)
    assert tr.collision_time == pytest.approx(1 / expected_rate, rel=1e-12, abs=0)


def test_scattering_force_and_equilibrium():
    trap = Trap()
    k, zR = trap.tweezer.k, trap.tweezer.zR
    # on axis at the focus: σ_scat I0 / c × (1 - 1/(k zR))
    from levisim.core.constants import c, ε0
    expected = trap.σ_scattering * trap.tweezer.I0 / c * (1 - 1/(k*zR))
    assert trap.F_scattering(0, 0, 0) == pytest.approx(expected, rel=1e-12, abs=0)
    # σ_Rayleigh is the small-particle limit of σ_scattering, which contains the radiation reaction (5e-5 here)
    radiation_reaction = 1 + (k**3 * trap.bead.α / (6*π*ε0))**2
    assert trap.σ_Rayleigh == pytest.approx(trap.σ_scattering * radiation_reaction, rel=1e-12, abs=0)
    # the exact root balances the forces; the linearised z_eq leaves out that both change on the way there (1.5 % here)
    z0 = trap.z_eq_exact
    assert abs(trap.Ftwz(0, 0, z0) + trap.F_scattering(0, 0, z0)) < 1e-12 * trap.F_scattering(0, 0, 0)
    assert z0 == pytest.approx(trap.z_eq * (1 + (z0 / zR)**2 / (1 - 1/(k*zR))), rel=1e-12, abs=0)
    # Eq. (A4) of arXiv:2012.15822 is z_eq without the Gouy factor (1 - 1/(k zR)), to leading order in size
    b = trap.bead
    z0_A4 = (b.εr - 1)/(b.εr + 2) * 2 * k**4 * zR**2 / 3 * b.r**3
    assert trap.z_eq / (1 - 1/(k*zR)) == pytest.approx(z0_A4, rel=1e-12, abs=0)
    # the beam is wider at z0, so the transverse frequencies drop
    assert trap.Ωj_at_z_eq['x'] < trap.Ωx


def test_simulated_mean_z_with_recoil():
    """With recoil the bead settles at z_eq_exact ≈ 355 nm (strong z feedback: σz ≈ 2 nm, and 0.24 nm of the mean)"""
    trap = Trap(photon_recoil=True, Γ_fbz=50*kHz)
    sim = FreeSpaceSimulation(trap=trap, num_samples=20_000, Δt=Δt, seed=2, zero_mean=False)
    z = sim.z.values[10_000:]
    assert np.mean(z) == pytest.approx(trap.z_eq_exact, abs=1*nm)


def test_gravity_shifts_x_equilibrium():
    """Weight along -x shifts 〈x〉 by -g/Ωx² ≈ -10 pm; the same seed isolates the shift"""
    trap = Trap(Γ_fbx=20*kHz, Γ_fby=20*kHz, Γ_fbz=5*kHz)
    kwargs = dict(trap=trap, num_samples=100_000, Δt=Δt, seed=9, zero_mean=False)
    shift = np.mean(FreeSpaceSimulation(gravity=True, **kwargs).X[20_000:, 0]) - np.mean(FreeSpaceSimulation(**kwargs).X[20_000:, 0])
    assert shift == pytest.approx(-g / trap.Ωx**2, rel=1e-4, abs=0)
    # a custom direction is normalised
    sim = FreeSpaceSimulation(trap=trap, num_samples=10, Δt=Δt, seed=9, gravity=True, gravity_direction=(0, 0, -2))
    assert np.allclose(sim.F_gravity, [0, 0, -trap.bead.weight], atol=0)


def test_relaxation_times_equal_inverse_gamma():
    """#81: τj = 1 / Γj [s], not 2π / Γj."""
    trap = Trap(Γ_fbx=10*kHz, Γ_fby=20*kHz, Γ_fbz=5*kHz)
    assert trap.τx == pytest.approx(1 / trap.Γx, rel=1e-14, abs=0)
    assert trap.τy == pytest.approx(1 / trap.Γy, rel=1e-14, abs=0)
    assert trap.τz == pytest.approx(1 / trap.Γz, rel=1e-14, abs=0)


def test_quality_factor_equipartition_factor_and_gas_force():
    """Q = Ω/Γ, T/〈x²〉 = mΩ²/kB, and the pressure of the gas on the whole surface, 1.816e-14 N for the default trap"""
    from levisim.core.constants import kB
    trap = Trap(Γ_fbx=12*kHz, Γ_fby=7*kHz, Γ_fbz=3*kHz)
    for axis in 'xyz':
        Ω, Γ = trap.Ωj[axis], trap.Γj[axis]
        assert getattr(trap, f'Q{axis}') == trap.Q[axis] == pytest.approx(Ω / Γ, rel=1e-12, abs=0)
        assert trap.equipartition_factor[axis] == pytest.approx(trap.bead.m * Ω**2 / kB, rel=1e-12, abs=0)
    assert trap.F_gas == pytest.approx(trap.gas.P * 4*π * trap.bead.r**2, rel=1e-12, abs=0)
    assert trap.F_gas == pytest.approx(1.816e-14, rel=1e-3, abs=0)


@pytest.mark.parametrize('ζ', [-2.0, 0.3, 1.0, 5.0])
def test_wavefront_radius_away_from_the_rayleigh_range(ζ):
    """R(z) = z + zR²/z; at z = zR alone every power of zR/z would give 2 zR"""
    tweezer = Tweezer()
    assert tweezer.R(ζ * tweezer.zR) == pytest.approx((ζ + 1/ζ) * tweezer.zR, rel=1e-13, abs=0)


def test_standard_quantum_limits_are_those_of_the_best_measurement():
    """
    Displacement: the zero-point motion of energy ħΩ/2 plus as much added noise. Force on resonance: the least sum of the
    back-action S_ba of a measurement and of its imprecision ħ²/S_ba (one-sided), which |χ(Ω)| = 1/(mΓΩ) turns into a force
    """
    from levisim.core.constants import ħ
    from levisim.physics.gas import Gas
    from levisim.physics.shapes import Spheroid

    trap = Trap(particle=Spheroid(150*nm, 50*nm), gas=Gas(P=0.1))
    m = trap.bead.m
    assert len({*trap.Ωj.values()}) == len({*trap.Γj.values()}) == 3        # every axis has its own numbers
    for axis, Ω in trap.Ωj.items():
        zero_point_variance = 2 * (ħ*Ω/2) / 2 / (m*Ω**2)                    # half of the energy is potential energy
        stiffness_on_resonance = m * trap.Γj[axis] * Ω
        back_action = ħ * stiffness_on_resonance * np.geomspace(0.01, 100, 2001)
        least_added_noise = np.min(back_action + (ħ*stiffness_on_resonance)**2 / back_action)
        assert getattr(trap, f'{axis}_SQL') == pytest.approx(np.sqrt(2*zero_point_variance), rel=1e-12, abs=0)
        assert getattr(trap, f'F{axis}_SQL') == pytest.approx(np.sqrt(least_added_noise), rel=1e-12, abs=0)
        assert trap.j_SQL[axis] == getattr(trap, f'{axis}_SQL') and trap.Fj_SQL[axis] == getattr(trap, f'F{axis}_SQL')


def test_gas_ke_and_edge_cases():
    """#82, #103: Gas.KE = (3/2) kB T; P == 0 mean_free_path is inf; vth=0.0 override respected."""
    from levisim.core.constants import kB
    from levisim.physics.gas import Gas

    gas = Gas(T=300.0)
    assert gas.KE == pytest.approx(1.5 * kB * 300.0, rel=1e-14, abs=0)
    assert Gas(P=0.0).mean_free_path == np.inf
    assert Gas(vth=0.0).vth == 0.0


def test_three_ways_to_write_the_damping_of_a_sphere_agree():
    from levisim.core.constants import kB, m_air
    from levisim.core.units import mbar
    from levisim.multiphysics.utils.shelf import DEFAULT_gas_kwargs
    from levisim.physics.gas import Gas

    for gas in (Gas(), Gas(P=2e-3*mbar, T=77.0, m=6.6465e-27), Gas(**DEFAULT_gas_kwargs)):
        trap = Trap(gas=gas)
        assert trap.Γth_2 == pytest.approx(trap.Γth, rel=1e-13, abs=0)
        assert trap.Γth_3 == pytest.approx(trap.Γth, rel=1e-13, abs=0)
    # Epstein's drag on a sphere with diffuse reflection, (1 + π/8)(4π/3) r² n m_g〈v〉 V
    P, T, r = 4e-3*mbar, 300.0, trap.bead.r
    drag = (1 + π/8) * (4*π/3) * r**2 * P / (kB*T) * m_air * np.sqrt(8*kB*T / (π*m_air))
    assert Trap().Γth_2 == pytest.approx(drag / trap.bead.m, rel=1e-12, abs=0)


def test_a_gas_too_dense_for_the_free_molecular_damping_is_reported_once():
    from levisim.core.units import mbar
    from levisim.core.warnings import LevisimWarning
    from levisim.physics.gas import Gas
    from levisim.physics.shapes import Spheroid

    atmosphere = 101325.0
    with pytest.warns(LevisimWarning, match='free-molecular') as caught:
        trap = Trap(bead=Bead(r=1*μm), gas=Gas(P=atmosphere))
    assert [w.filename for w in caught if 'free-molecular' in str(w.message)] == [__file__]
    # what it warns about: the damping is 9 times the Stokes drag of air (viscosity 1.85e-5 Pa s at 300 K), which no
    # gas exceeds, and that ratio is the 0.6/Kn of the message
    stokes = 6*π * 1.85e-5 * trap.bead.r / trap.bead.m
    assert trap.Γth / stokes == pytest.approx(9.2, rel=0.01)
    assert trap.Γth / stokes == pytest.approx(0.6 / trap.gas.knudsen_number(trap.bead.r), rel=0.06)

    with warnings.catch_warnings():
        warnings.simplefilter('error', LevisimWarning)
        warnings.filterwarnings('ignore', message='.*k·r = .* in the tweezer light')  # of the larger spheres, no point dipoles
        # the same gas is not reported again, whatever is asked of the trap
        _ = trap.Γth, trap.Γth_j, trap.Γrot_j, trap.T_eff
        # and ordinary set-ups are not reported at all: loading pressures, a large sphere in vacuum, no gas
        for r, P in ((60.1*nm, 4e-3*mbar), (75*nm, 50*mbar), (1*μm, 5*mbar), (10*μm, 1e-3*mbar), (1*μm, 0.0)):
            Trap(bead=Bead(r=r), gas=Gas(P=P))

    # a later edit is, at the line of the user even when a simulation is what reads the damping
    trap.gas.P = 100*mbar
    with pytest.warns(LevisimWarning, match=r'P = 100 mbar .*Kn = 0\.67') as caught:
        FreeSpaceSimulation(trap=trap, num_samples=2, Δt=1e-9)
    assert __file__ in [w.filename for w in caught if 'free-molecular' in str(w.message)]
    # non-spherical particles count with the radius of the sphere of equal volume
    with pytest.warns(LevisimWarning, match=r'radius of the particle \(721\.1 nm\)'):
        Trap(particle=Spheroid(1.5*μm, 0.5*μm), gas=Gas(P=100*mbar))
    with pytest.warns(LevisimWarning, match='Kn = '):
        Gas.from_damping(1e4*kHz, Spheroid(150*nm, 50*nm))


def test_t_eff_equipartition_and_zero_pressure_and_theory_property():
    """#83, #103: T_eff uses per-axis Γth_j / Sth_j, handles P == 0, and Trap.theory stays fresh."""
    from levisim.core.units import mbar
    from levisim.physics.gas import Gas
    from levisim.physics.shapes import Spheroid

    spheroid = Spheroid(150*nm, 50*nm)
    trap = Trap(bead=spheroid, gas=Gas(P=1e-2*mbar, T=300.0), Γ_fbx=0, Γ_fby=0, Γ_fbz=0, β=0.0)
    assert trap.Γth_j['x'] != trap.Γth_j['z']
    for axis in 'xyz':
        assert trap.T_eff[axis] == pytest.approx(300.0, rel=1e-12)

    # P == 0 with feedback gives T_eff == 0.0 (not NaN); undamped axis gives NaN
    vac_trap = Trap(gas=Gas(P=0.0), Γ_fbx=10*kHz, Γ_fby=0.0, Γ_fbz=0.0, β=0.0)
    assert vac_trap.T_eff['x'] == 0.0
    assert np.isnan(vac_trap.T_eff['y'])

    # Trap.theory reflects in-place mutations
    tw = Tweezer()
    g_obj = Gas(P=1e-3*mbar)
    tr = Trap(tweezer=tw, gas=g_obj, Γ_fbx=0, Γ_fby=0, Γ_fbz=0)
    Ωx0, Γx0 = tr.theory.Ωx, tr.theory.Γx
    tw.Power = 4 * tw.Power
    g_obj.P = 2 * g_obj.P
    assert tr.theory.Ωx == pytest.approx(2 * Ωx0, rel=1e-12)
    assert tr.theory.Γx == pytest.approx(2 * Γx0, rel=1e-12)


@pytest.mark.parametrize('ψ', [0.0, 0.3, 2.0])
@pytest.mark.parametrize('shape', ['sphere', 'spheroid'])
def test_directed_noise_acts_along_ψ_in_the_force_noise_the_temperatures_and_the_theory(shape, ψ):
    """
    The directed force points along (cos ψ, sin ψ, 0) and carries β² times the thermal force noise of the mean damping. It
    adds to the thermal noise of each axis, heats it to T_eff = S_F/(2 m kB Γ) and enters the spectra of `Trap.theory`.
    At the default ψ = 45° the shares of x and y are equal, and an exchange of the two could not be seen
    """
    from levisim.core.constants import kB
    from levisim.physics.particle import Sphere
    from levisim.physics.shapes import Spheroid
    β = 1.3
    particle = {'sphere': Sphere(r=60*nm), 'spheroid': Spheroid(150*nm, 60*nm)}[shape]
    trap = Trap(particle=particle, ψ=ψ, β=β, Γ_fbx=12*kHz, Γ_fby=7*kHz, Γ_fbz=3*kHz)
    unit = 2 * particle.m * kB * trap.gas.T                                     # S_F = unit·Γ, two-sided
    for axis, share in {'x': np.cos(ψ)**2, 'y': np.sin(ψ)**2, 'z': 0.0}.items():
        directed = β**2 * share * unit * trap.Γth
        total = unit * trap.Γth_j[axis] + directed
        np.testing.assert_allclose(getattr(trap, f'Sdir{axis}'), directed, rtol=1e-12)
        np.testing.assert_allclose(trap.T_eff[axis], total / (unit * trap.Γj[axis]) * trap.gas.T, rtol=1e-12)
        np.testing.assert_allclose(getattr(trap.theory, f'Sff{axis}'), 2 * total, rtol=1e-12)       # one-sided


def test_coherence_of_x_and_y_with_different_noise_on_the_two_axes():
    """γxy = |Sxy|/√(Sxx Syy) = β²|cos ψ sin ψ| Sth/√(Sffx Sffy), with Sffx, Sffy the total force noises of the two axes"""
    from levisim.core.constants import kB
    from levisim.core.units import mbar
    from levisim.physics import Gas, PaulTrap, Sphere, Spheroid
    from levisim.physics.particle import body_axis_to_quaternion
    ψ, β, gas = 0.7, 1.2, Gas(P=1e-3 * mbar)
    along_y = body_axis_to_quaternion((0, 1, 0))
    paul = PaulTrap.linear(V_rf=100, Ω_rf=20 * kHz, r0=1e-3, U_endcap=0, z0=1e-3, κ_geom=0.3, voltage_noise_psd=(3e-4)**2,
                           noise_distances=(1e-3, 5e-3, 5e-3))
    traps = {
        'the same on both axes': Trap(particle=Sphere(r=60 * nm), gas=gas, ψ=ψ, β=β),
        'an elongated particle': Trap(particle=Spheroid(150 * nm, 50 * nm, orientation=along_y), gas=gas, ψ=ψ, β=β),
        'electrode noise on x': Trap(tweezer=Tweezer(), particle=Sphere(r=60 * nm, charge=200), extra_fields=[paul], gas=gas, ψ=ψ, β=β),
    }
    values = {}
    for name, trap in traps.items():
        thermal = 2 * trap.bead.m * kB * gas.T * np.diag(trap.Γth_tensor)
        electrodes = np.diag(paul.noise(trap.bead)) if paul in trap.fields else np.zeros(3)
        directed = β**2 * 2 * trap.bead.m * kB * gas.T * trap.Γth
        x, y = (thermal + electrodes)[:2] + directed * np.array([np.cos(ψ)**2, np.sin(ψ)**2])
        expected = directed * np.cos(ψ) * np.sin(ψ) / np.sqrt(x * y)
        theory = trap.theory
        assert theory.γxy == pytest.approx(expected, rel=1e-9, abs=0), name
        ω = np.array([0.9, 1.0, 1.3]) * trap.Ωx
        np.testing.assert_allclose(np.abs(theory.Sxy(ω)) / np.sqrt(theory.Sxx(ω) * theory.Syy(ω)), theory.γxy, rtol=1e-12)
        values[name] = theory.γxy
    # the equal-noise formula alone would give the first value for all
    c, s = np.cos(ψ), np.sin(ψ)
    assert values['the same on both axes'] == pytest.approx(
        β**2 * c * s / np.sqrt((1 + β**2 * c**2) * (1 + β**2 * s**2)), rel=1e-12, abs=0)
    assert values['an elongated particle'] > 1.02 * values['the same on both axes']
    assert values['electrode noise on x'] < 0.9 * values['the same on both axes']
    assert Trap(gas=Gas(P=0)).theory.γxy == 0


def test_absorbing_and_anisotropic_cross_sections_recoil_and_coherent_scattering():
    """#86: real σ_Rayleigh, true σ_scattering vs σ_extinction, |α_eff|² recoil, real static CS."""
    from levisim.core.constants import ħ, ε0
    from levisim.physics.coherent_scattering import cavity_mode_polarisability, drive_polarisability
    from levisim.physics.material import Material
    from levisim.physics.materials import VATERITE
    from levisim.physics.particle import Sphere

    # Absorbing sphere (complex εr)
    absorbing = Material('absorbing', ρ=2000.0, permittivity=2.25 + 0.5j)
    bead_abs = Sphere(r=50*nm, material=absorbing)
    trap_abs = Trap(bead=bead_abs)
    assert np.isrealobj(trap_abs.σ_Rayleigh) and trap_abs.σ_Rayleigh > 0
    expected_scat = trap_abs.tweezer.k**4 * abs(trap_abs.α_eff)**2 / (6 * π * ε0**2)
    expected_ext = trap_abs.tweezer.k * np.imag(trap_abs.α_eff) / ε0
    assert trap_abs.σ_scattering == pytest.approx(expected_scat, rel=1e-14, abs=0)
    assert trap_abs.σ_extinction == pytest.approx(expected_ext, rel=1e-14, abs=0)
    assert trap_abs.σ_extinction > trap_abs.σ_scattering

    # Resonant purely imaginary α_eff (Re α_eff ≈ 0) still has nonzero recoil heating via |α_eff|²
    resonant = Material('resonant', ρ=2000.0, permittivity=-2.0 + 0.1j)
    bead_res = Sphere(r=20*nm, material=resonant)
    tw = Tweezer()
    noise_res = tw.noise(bead_res)
    assert noise_res[0, 0] > 0
    assert noise_res[0, 0] == pytest.approx(
        2 * π * ħ / (15 * ε0) * (abs(tw.effective_polarisability(bead_res)) * tw.E0 / (2*π))**2 * tw.k**5,
        rel=1e-10, abs=0,
    )

    # Birefringent sphere: σ_Rayleigh is a real positive scalar
    trap_bir = Trap(bead=Sphere(r=50*nm, material=VATERITE))
    assert np.isrealobj(trap_bir.σ_Rayleigh) and trap_bir.σ_Rayleigh > 0

    # coherent_scattering static polarisability returns real float even for absorbing sphere
    α_drive = drive_polarisability(trap_abs, effective_polarisability=False)
    α_cav = cavity_mode_polarisability(trap_abs, effective_polarisability=False)
    assert isinstance(α_drive, float) and α_drive == pytest.approx(np.real(bead_abs.α), rel=1e-12, abs=0)
    assert isinstance(α_cav, float) and α_cav == pytest.approx(np.real(bead_abs.α), rel=1e-12, abs=0)


def test_trap_tweezer_cavity_gravity_interaction_edge_cases():
    """#103: info_str on non-sphere, Γth_3, partial override_Ω_dict, R(0), Cavity(κ=0), z_eq_exact, Gravity, pairs."""
    from levisim.physics.cavity import Cavity
    from levisim.physics.fields.elements import Gravity
    from levisim.physics.interactions.base import Interaction
    from levisim.physics.shapes import Spheroid

    # info_str on non-spherical particle
    tr_sph = Trap(bead=Spheroid(150*nm, 50*nm))
    assert 'Trap(' in tr_sph.info_str

    # Γth_3 equals Γth for a sphere
    tr_def = Trap()
    assert tr_def.Γth_3 == pytest.approx(tr_def.Γth, rel=1e-13)

    # Partial override_Ω_dict does not KeyError on un-overridden axes
    tr_partial = Trap(override_Ω_dict={'x': 123*kHz})
    assert tr_partial.Ωx == 123*kHz
    assert tr_partial.Ωy == pytest.approx(tr_def.Ωy, rel=1e-12)
    assert tr_partial.Ωz == pytest.approx(tr_def.Ωz, rel=1e-12)

    # its keys are the axes of one trap: other keys, and values that are no frequencies, raise at once
    for wrong, error, message in (
        ({'x1': 123*kHz, 'z1': 40*kHz}, ValueError, r"unknown axes \['x1', 'z1'\].*'x', 'y', 'z', 'α', 'β', 'γ'"),
        ({'x': -123*kHz}, ValueError, 'finite and not negative'),
        ({'x': np.nan}, ValueError, 'finite and not negative'),
        ((123*kHz, 120*kHz, 40*kHz), TypeError, 'must be a dict'),
    ):
        with pytest.raises(error, match=message):
            Trap(override_Ω_dict=wrong)
        with pytest.raises(error, match=message):
            tr_partial.override_Ω_dict = wrong
        assert tr_partial.override_Ω_dict == {'x': 123*kHz}

    # Tweezer.R(0) is inf for scalar and array
    tw = Tweezer()
    assert tw.R(0.0) == np.inf
    r_arr = tw.R(np.array([0.0, tw.zR]))
    assert np.isinf(r_arr[0]) and r_arr[1] == pytest.approx(2 * tw.zR)

    # Cavity with κ=0.0 override
    cav = Cavity(κ=0.0)
    assert cav.κ == 0.0
    assert cav.detected_port_efficiency == 0.0

    # z_eq_exact raises clear ValueError when radiation pressure exceeds max gradient force
    big_trap = Trap(bead=Bead(r=500*nm), tweezer=Tweezer(wx0=5*μm, wy0=5*μm))
    with pytest.raises(ValueError, match='No axial equilibrium'):
        _ = big_trap.z_eq_exact

    # Gravity direction validation
    with pytest.raises(ValueError, match='non-zero'):
        Gravity(direction=(0, 0, 0))
    with pytest.raises(ValueError, match='3-vector'):
        Gravity(direction=(1, 0))

    # Interaction pair validation & unordered deduplication
    class _DummyInteraction(Interaction):
        def pair_force(self, r_j, r_k, p_j, p_k, t=0.0):
            return np.zeros(3), np.zeros(3)

    inter = _DummyInteraction(pairs=[(0, 1), (1, 0), (0, 1), (1, 2)])
    assert inter.pair_indices(3) == [(0, 1), (1, 2)]
    with pytest.raises(ValueError, match='non-negative'):
        _DummyInteraction(pairs=[(-1, 1)])


def test_directed_force_cross_spectrum_has_one_definition():
    """#177: the wrong, unused Trap.Sψψ (S_dir cos²ψ sin²ψ) is gone; the x-y cross-PSD is S_dir cos ψ sin ψ"""
    assert not hasattr(Trap, 'Sψψ')
    trap = Trap(ψ=0.3)
    assert trap.Sdirx * trap.Sdiry == pytest.approx((trap.Sdir * np.cos(trap.ψ) * np.sin(trap.ψ))**2, rel=1e-12, abs=0)
