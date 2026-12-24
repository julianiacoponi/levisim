"""
Multi-tone coherent-scattering traps built from polarisations and cavity geometry
(levisim.multiphysics.two_tone_traps), and the QuadraticPotential terms of MultiToneDrive

Anchors:
  1. One red tone reproduces the Deplano et al. (2025) frequencies and couplings.
  2. Co-polarised tones reproduce levisim.multiphysics.two_tone exactly, beat included.
  3. Orthogonal tones give the closed-form static trap, and their beat is a pure x-y term.
  4. A static QuadraticPotential is levisim's own mech-mech coupling, sign included.
  5. Geometry: the node has no carrier field; a static coupling only rotates the axes; off the
     node the carrier adds a (u·r)² stiffness, i.e. frequency shifts as large as g_xy.
  6. The whole drift matrix, for tilted polarisations, off the node and for two tweezers, is the
     Jacobian of the classical Hamiltonian; two tweezers with one tone each are levisim's MultiTrap.
"""
import warnings

import numpy as np
import pytest

from levisim.core.units import cm, kHz, mbar, nm
from levisim.core.constants import π, ħ
from levisim.core.warnings import LevisimWarning
from levisim.analysis.gaussian_states import (
    log_negativity,
    mean_phonon_numbers,
    rotate_transverse_axes,
    two_mode_squeezed_vacuum,
)
from levisim.multiphysics.covariance import dimension_covariance, steady_state_covariance
from levisim.multiphysics.multitone import MultiToneDrive, QuadraticPotential, Tone
from levisim.multiphysics.multitrap import MultiTrap
from levisim.multiphysics.two_tone import DEPLANO2025, deplano2025_multitrap, two_tone_steady_state
from levisim.multiphysics.two_tone_traps import (
    CavityGeometry,
    TweezerOptics,
    TweezerTone,
    common_cavity_field,
    deplano2025_tweezer,
    multitone_drive,
    principal_axes_log_negativity,
    subsystem_log_negativity,
    tweezer_trap,
    two_tone_tones,
)
from levisim.physics import Bead, Tweezer

P = DEPLANO2025


def _heating(scale, labels=('x1', 'y1')):
    base = {'x': P['Γx_decoherence'], 'y': P['Γy_decoherence']}
    return {label: scale * base[label[0]] for label in labels}


def _trap(ρ, ψ_blue, θ=None, f_pol=1.0, **kwargs):
    optics, geometry, ω_d, m = deplano2025_tweezer(f_pol=f_pol)
    if θ is not None:
        geometry = CavityGeometry(θ=θ)
    projections = tuple(np.array([np.cos(ψ), np.sin(ψ), 0.0]) @ geometry.polarisation for ψ in (π/2, ψ_blue))
    ν = (P['Ωx'] + P['Ωy']) / 2
    for _ in range(2):
        tones = two_tone_tones(ν, ρ, π/2, ψ_blue, projections=projections, **kwargs)
        trap = tweezer_trap(optics, tones, geometry, ω_d, m, κ=P['κ'])
        ν = np.mean(list(trap.frequencies.values()))
    return trap


def test_one_red_tone_reproduces_deplano():
    optics, geometry, ω_d, m = deplano2025_tweezer()
    trap = tweezer_trap(optics, [TweezerTone(Δ=-115*kHz, amplitude=1.0)], geometry, ω_d, m)
    assert trap.frequencies['x1'] == pytest.approx(P['Ωx'], rel=1e-12)
    assert trap.frequencies['y1'] == pytest.approx(P['Ωy'], rel=1e-12)
    assert abs(trap.tones[0].couplings['x1']) == pytest.approx(P['gx'], rel=1e-12)
    assert abs(trap.tones[0].couplings['y1']) == pytest.approx(P['gy'], rel=1e-12)
    assert trap.axes_angle == 0.0 and trap.potentials == []


@pytest.mark.parametrize('Γ_scale, ratio', [(1/3, 0.525), (0.1, 0.675)])
def test_copolarised_tones_reproduce_the_two_tone_model(Γ_scale, ratio):
    trap = _trap(ratio, π/2, θ=deplano2025_tweezer()[1].θ)
    assert [abs(trap.tones[0].couplings[l]) for l in ('x1', 'y1')] == pytest.approx([P['gx'], P['gy']], rel=1e-12)
    # with the beat: the same Floquet multiplier as two_tone's beat_visibility = 1
    mtrap, drive = multitone_drive([trap], P['κ'], _heating(Γ_scale))
    reference = two_tone_steady_state(deplano2025_multitrap(Γ_scale=Γ_scale), ratio, beat_visibility=1.0, num_samples=4)
    assert drive.periodic_steady_state(4).largest_multiplier == pytest.approx(reference.floquet_multiplier, rel=1e-12, abs=0)
    # without it: the same entanglement as v = 0
    trap.potentials = []
    mtrap, drive = multitone_drive([trap], P['κ'], _heating(Γ_scale))
    ss = drive.periodic_steady_state(8)
    E = np.mean([log_negativity(dimension_covariance(mtrap, V, ['x1', 'y1'])) for V in ss.covariances])
    assert E == pytest.approx(two_tone_steady_state(deplano2025_multitrap(Γ_scale=Γ_scale), ratio, num_samples=8).E_N,
                              rel=1e-11, abs=0)


@pytest.mark.parametrize('f_pol', [1.0, 0.7])
def test_orthogonal_tones_give_the_closed_form_trap(f_pol):
    optics = deplano2025_tweezer(f_pol=f_pol)[0]
    trap = _trap(0.4, 0.0, θ=np.radians(45), f_pol=f_pol)
    c_red, c_blue = trap.tones[0].amplitude, trap.tones[1].amplitude
    assert c_red**2 + c_blue**2 == pytest.approx(1.0, rel=1e-12)
    Δp, Δs = f_pol * optics.anisotropy, (1 - f_pol) * optics.anisotropy
    Kx = optics.mean_square + (Δs + Δp * (c_red**2 - c_blue**2)) / 2
    Ky = optics.mean_square - (Δs + Δp * (c_red**2 - c_blue**2)) / 2
    assert trap.frequencies['x1'] == pytest.approx(np.sqrt(Kx), rel=1e-12)
    assert trap.frequencies['y1'] == pytest.approx(np.sqrt(Ky), rel=1e-12)
    assert trap.axes_angle == pytest.approx(0.0, abs=1e-12)
    # the beat has no diagonal part: a two-mode squeezer χ(b_x b_y + h.c.) with χ = c₋c₊Δp/(4√(Ω_xΩ_y))
    (beat,) = trap.potentials
    assert set(beat.coefficients) == {('x1', 'y1')}
    assert beat.frequency == pytest.approx(trap.tones[0].Δ - trap.tones[1].Δ)
    W = beat.coefficients[('x1', 'y1')]
    χ = c_red * c_blue * Δp / (4 * np.sqrt(trap.frequencies['x1'] * trap.frequencies['y1']))
    assert abs(W) / 2 == pytest.approx(χ, rel=1e-12)


def test_blue_tone_projection_is_minus_cot_theta():
    θ = np.radians(55.0)
    trap = _trap(0.4, 0.0, θ=θ)
    red, blue = trap.tones
    for label in ('x1', 'y1'):
        assert blue.couplings[label] / red.couplings[label] == pytest.approx(-1 / np.tan(θ), rel=1e-12, abs=0)
    # and the requested coupling ratio is met once the projections are accounted for
    G_blue, G_red = blue.amplitude * blue.couplings['x1'], red.amplitude * red.couplings['x1']
    assert abs(G_blue / G_red) == pytest.approx(0.4, rel=1e-12, abs=0)


def test_orthogonal_entanglement_does_not_depend_on_the_relative_tone_phase():
    values = []
    for phase in (0.0, 1.3, 2.9):
        trap = _trap(0.35, 0.0, θ=np.radians(45), offset=-1.0*kHz, relative_phase=phase)
        mtrap, drive = multitone_drive([trap], P['κ'], _heating(1/3))
        ss = drive.periodic_steady_state(16)
        values.append(np.mean([log_negativity(dimension_covariance(mtrap, V, ['x1', 'y1'])) for V in ss.covariances]))
    assert values[0] > 0.1
    assert np.ptp(values) < 2e-8 * values[0]


def test_static_quadratic_potential_is_levisims_mech_mech_coupling():
    g = -2.0 * kHz                    # levisim's convention: g_xy ≤ 0, with H/ħ ⊃ -g_xy·X_xX_y
    toy = {
        'Ω_model': 'custom', 'toy_Ωjn_dict': {'x1': P['Ωx'], 'y1': P['Ωy']}, 'use_Γ_formula': False,
        'Γjn_dict': {'x1': 1e-4, 'y1': 1e-4}, 'gjn_dict': {'x1': -P['gx'], 'y1': -P['gy']}, 'T': 300.0,
    }
    common = dict(num_traps=1, Cartesian_axes_per_trap=2, cavity_kwargs={'κ': P['κ'], 'Δ': P['Δ']},
                  ω_range=np.arange(-10, 10, 1) * kHz)
    with_g = MultiTrap(toy_params={**toy, 'toy_gxy': g}, **common)
    without = MultiTrap(toy_params=toy, **common)
    tones = [Tone(Δ=-110*kHz, amplitude=0.9), Tone(Δ=+110*kHz, amplitude=0.4)]
    a = MultiToneDrive(with_g, tones)
    b = MultiToneDrive(without, tones, potentials=[QuadraticPotential(0.0, {('x1', 'y1'): -g})])
    for t in (0.0, 1.7e-6, 3.1e-6):
        assert np.allclose(a.drift_matrix(t), b.drift_matrix(t), rtol=1e-12, atol=1e-9 * np.abs(a.drift_matrix(t)).max())


def test_the_node_has_no_carrier_field():
    optics, geometry, ω_d, m = deplano2025_tweezer(include_z=True)
    tones = two_tone_tones(115*kHz, 0.5, π/2, 0.0)
    trap = tweezer_trap(optics, tones, geometry, ω_d, m, κ=P['κ'])
    assert np.all(trap.coherent_amplitudes == 0)
    assert all(not q.label.startswith('cavity field') for q in trap.potentials)
    assert abs(trap.tones[0].couplings['z1']) == pytest.approx(0.0, abs=1e-9)


def test_a_static_coupling_only_rotates_the_axes():
    optics, geometry, ω_d, m = deplano2025_tweezer()
    K_xy = -0.08 * optics.anisotropy
    trap = tweezer_trap(optics, [TweezerTone(Δ=-115*kHz, amplitude=1.0)], geometry, ω_d, m,
                        extra_stiffness=np.array([[0, K_xy], [K_xy, 0]]))
    K = np.array([[optics.Ω_perp**2, K_xy], [K_xy, optics.Ω_par**2]])
    assert sorted(trap.frequencies.values()) == pytest.approx(sorted(np.sqrt(np.linalg.eigvalsh(K))))
    assert trap.axes_angle == pytest.approx(0.5 * np.arctan2(2 * K_xy, K[0, 0] - K[1, 1]), rel=1e-10)
    assert trap.potentials == []
    # the couplings follow the rotated axes: their quadrature sum is unchanged
    G2 = sum(abs(trap.tones[0].couplings[l])**2 * trap.frequencies[l] for l in ('x1', 'y1'))
    assert G2 == pytest.approx(P['gx']**2 * P['Ωx'] + P['gy']**2 * P['Ωy'], rel=1e-10)


def test_off_the_node_the_carrier_adds_a_rank_one_stiffness():
    optics, geometry, ω_d, m = deplano2025_tweezer()
    off = CavityGeometry(θ=geometry.θ, Φ=π/2 - 0.4)
    Δ_red = -115*kHz
    tones = [TweezerTone(Δ=Δ_red, amplitude=1.0)]
    node = tweezer_trap(optics, tones, geometry, ω_d, m, κ=P['κ'])
    trap = tweezer_trap(optics, tones, off, ω_d, m, κ=P['κ'])
    K = lambda t: t.axes[:2, :2] @ np.diag([t.frequencies['x1']**2, t.frequencies['y1']**2]) @ t.axes[:2, :2].T
    ΔK = K(trap) - K(node)
    u = off.axis[:2]
    # exact analytical magnitude and sign:
    # ΔK = -(2 ħ k² |E_d|² Δ cos²Φ) / (m ((κ/2)² + Δ²)) · u uᵀ
    k = 2 * π / (1064 * nm)
    proj = float(tones[0].polarisation[:2] @ off.polarisation[:2])
    Ed = ω_d * proj * tones[0].amplitude
    expected_scale = -2 * ħ * k**2 * Ed**2 * Δ_red * np.cos(off.Φ)**2 / (m * ((P['κ'] / 2)**2 + Δ_red**2))
    assert expected_scale > 0  # red detuning stiffens along the cavity axis
    np.testing.assert_allclose(ΔK, expected_scale * np.outer(u, u), rtol=1e-11)
    assert np.sum(np.abs(trap.coherent_amplitudes)**2) == pytest.approx(
        (Ed * np.cos(off.Φ))**2 / ((P['κ'] / 2)**2 + Δ_red**2), rel=1e-12
    )
    # blue detuning reverses the sign of ΔK (softens along u)
    blue_trap = tweezer_trap(optics, [TweezerTone(Δ=+115*kHz, amplitude=1.0)], off, ω_d, m, κ=P['κ'])
    ΔK_blue = K(blue_trap) - K(node)
    np.testing.assert_allclose(ΔK_blue, -ΔK, rtol=1e-11)


# ----------------------------------------------------------------------------------------------
# THE WHOLE DRIFT MATRIX AGAINST THE CLASSICAL HAMILTONIAN
# ----------------------------------------------------------------------------------------------
def second_order_field(ψ, x, y, optics, split):
    """
    Second-order part of the transverse focal field and the first-order longitudinal field for light polarised at ψ

    In the frame of the polarisation E = (1 - αρ² + β(x² - y²), 2βxy, -iqx), whose intensity traps with 2α + 2β = Ω_perp²
    across and 2α - 2β - q² = Ω_par² along the polarisation. The share `split` of the anisotropy that comes from the
    longitudinal field q is free: no stiffness may depend on it.
    """
    q2 = split * optics.anisotropy
    α, β = (2*optics.mean_square + q2)/4, (optics.anisotropy - q2)/4
    c, s = np.cos(ψ), np.sin(ψ)
    x, y = c*x + s*y, -s*x + c*y
    along, across = -α*(x*x + y*y) + β*(x*x - y*y), 2*β*x*y
    return np.array([c*along - s*across, s*along + c*across]), -1j*np.sqrt(q2)*x


def drift_from_the_hamiltonian(t, κ, tweezers, traps, Γ, split):
    """
    Drift matrix at time t as the Jacobian (finite differences) of the classical Hamiltonian of all tweezers in one cavity

        H/ħ = Σ_n {-ω_d·Σ_k (e_k·ε_c)[c_k(t)·exp(i·kz·z)·cos(Φ + k·u·r)·a* + c.c.] - (m/2ħ)·|Σ_k c_k(t)·E_k(r)|² + Σ_j Ω_j·P_j²/4}

    with c_k(t) = c_k·exp(-iΔ_k·t), r = Σ_j ê_j·zpf_j·X_j, a = α(t) + (Q + iP)/2, dX/dt = 2∂H/∂P and dP/dt = -2∂H/∂X
    """
    k = 2*π / (1064*nm)
    kz = 0.936*k
    n = len(traps[0].labels)
    frequencies = [np.array(list(trap.frequencies.values())) for trap in traps]
    zpfs = [np.sqrt(ħ / (2*tweezer['m']*Ω)) for tweezer, Ω in zip(tweezers, frequencies)]
    amplitudes = [np.array([tone.complex_amplitude*np.exp(-1j*tone.Δ*t) for tone in tweezer['tones']]) for tweezer in tweezers]
    drives = [tweezer['ω_d'] * c * [tone.polarisation @ tweezer['geometry'].polarisation for tone in tweezer['tones']]
              for tweezer, c in zip(tweezers, amplitudes)]
    # the periodic solution of dα/dt = -κ/2·α - i∂H/∂a* with every particle at its trap centre
    α = sum(1j*drive*np.cos(tweezer['geometry'].Φ)/(κ/2 - 1j*tone.Δ)
            for tweezer, drive_k in zip(tweezers, drives) for tone, drive in zip(tweezer['tones'], drive_k))

    def H(v):
        a = α + (v[0] + 1j*v[1])/2
        total = np.sum(np.concatenate(frequencies) * v[3::2]**2)/4
        for i, (tweezer, trap) in enumerate(zip(tweezers, traps)):
            optics, tones, geometry, c = tweezer['optics'], tweezer['tones'], tweezer['geometry'], amplitudes[i]
            x, y, z = np.append(trap.axes @ (zpfs[i] * v[2 + 2*n*i:2 + 2*n*(i + 1):2]), 0.0)[:3]
            g = np.exp(1j*kz*z) * np.cos(geometry.Φ + k*(geometry.axis @ [x, y, 0]))
            total -= 2*np.real(np.sum(drives[i]) * g * np.conj(a))
            E0 = sum(c_k*tone.polarisation[:2] for c_k, tone in zip(c, tones))
            E2, Ez = (sum(c_k*E for c_k, E in zip(c, fields))
                      for fields in zip(*(second_order_field(tone.ψ, x, y, optics, split) for tone in tones)))
            total -= tweezer['m']/ħ * (np.real(np.vdot(E0, E2)) + abs(Ez)**2/2)
            if optics.Ω_z:
                total += tweezer['m']/ħ * np.real(np.vdot(E0, E0)) * optics.Ω_z**2 * z**2/2
        return total

    N = 2 + 2*n*len(traps)
    steps = np.diag([1.0, 1.0] + [20.0]*(N - 2))
    hessian = np.zeros((N, N))
    for i in range(N):
        for j in range(i, N):
            plus, minus = steps[i] + steps[j], steps[i] - steps[j]
            hessian[i, j] = hessian[j, i] = (H(plus) - H(minus) - H(-minus) + H(-plus)) / (4*steps[i, i]*steps[j, j])
    A = 2*np.kron(np.eye(N//2), [[0, 1], [-1, 0]]) @ hessian
    return A - np.diag([κ/2, κ/2, *np.repeat(Γ, 2)/2])


OFF, OTHER_SIDE = π/2 - 0.4, π/2 + 0.7
POLARISATION_CASES = {                      # with z, then (Φ, ψ and phase of the red tone, ψ and phase of the blue tone) of each tweezer
    'node, co-polarised': (False, (π/2, 90, 0.0, 90, 0.7)),
    'node, orthogonal': (False, (π/2, 90, 0.0, 0, 0.7)),
    'node, 70° and 25°': (False, (π/2, 70, 0.3, 25, 1.1)),
    'off the node, 70° and 25°': (False, (OFF, 70, 0.3, 25, 1.1)),
    'off the node, 70° and 25°, with z': (True, (OFF, 70, 0.3, 25, 1.1)),
    'other side, 80° and -20°, with z': (True, (OTHER_SIDE, 80, 0.0, -20, 2.2)),
    'two tweezers off the node': (False, (OFF, 70, 0.3, 25, 1.1), (OTHER_SIDE, 85, 0.9, 40, 0.2)),
    'two tweezers off the node, with z': (True, (OFF, 70, 0.3, 25, 1.1), (OTHER_SIDE, 85, 0.9, 40, 0.2)),
    'the first of two at the node, with z': (True, (π/2, 90, 0.0, 90, 0.7), (OFF, 85, 0.9, 40, 0.2)),
}


@pytest.mark.parametrize('split', [0.0, 0.6])
@pytest.mark.parametrize('case', POLARISATION_CASES)
def test_drift_matrix_is_the_jacobian_of_the_hamiltonian(case, split):
    include_z, *particles = POLARISATION_CASES[case]
    optics, geometry, ω_d, m = deplano2025_tweezer(include_z=include_z)
    second = TweezerOptics(Ω_perp=131*kHz, Ω_par=118*kHz, Ω_z=25*kHz if include_z else None)
    tweezers = [
        dict(optics=o, m=mass, ω_d=rate, geometry=CavityGeometry(θ=geometry.θ, Φ=Φ), tones=[
            TweezerTone(Δ=-110*kHz, amplitude=0.85, phase=phase_red, ψ=np.radians(ψ_red), label='red'),
            TweezerTone(Δ=Δ_blue, amplitude=0.45, phase=phase_blue, ψ=np.radians(ψ_blue), label='blue')])
        for (Φ, ψ_red, phase_red, ψ_blue, phase_blue), o, mass, rate, Δ_blue in zip(
            particles, (optics, second), (m, 0.8*m), (ω_d, 1.1*ω_d), (121*kHz, 132*kHz))
    ]
    cavity_field = common_cavity_field([(q['tones'], q['geometry'], q['ω_d']) for q in tweezers], P['κ'])
    traps = [tweezer_trap(**q, index=n, κ=P['κ'], cavity_field=cavity_field) for n, q in enumerate(tweezers, start=1)]
    labels = [label for trap in traps for label in trap.labels]
    mtrap, drive = multitone_drive(traps, P['κ'], {label: 1e10 for label in labels})
    Γ = [mtrap.dimensions[label].Γ for label in labels]
    for t in (0.0, 1.3e-6, 2.9e-6):
        A = drift_from_the_hamiltonian(t, P['κ'], tweezers, traps, Γ, split)
        np.testing.assert_allclose(drive.drift_matrix(t), A, rtol=0, atol=1e-6*np.abs(A).max())


# ----------------------------------------------------------------------------------------------
# SEVERAL TWEEZERS IN ONE CAVITY
# ----------------------------------------------------------------------------------------------
def two_physical_tweezers(phases_of_the_standing_wave, common_field):
    """
    Two particles with one red tone each: levisim's MultiTrap, and the traps built from its frequencies and drive rates
    """
    Δ = -330*kHz
    mtrap = MultiTrap(
        num_traps=2, Cartesian_axes_per_trap=3, beads=[Bead(r=60*nm, Φ=Φ) for Φ in phases_of_the_standing_wave],
        tweezers=[Tweezer(wx0=900*nm, wy0=1010*nm, θ=π/4, φ=0.0), Tweezer(wx0=1000*nm, wy0=1130*nm, θ=π/4, φ=0.9)],
        gas_kwargs=dict(P=1e-6*mbar), cavity_kwargs=dict(Δ=Δ, L=0.96*cm, Finesse=40000), cavity_dispersive_coupling=False,
    )
    κ = mtrap.cavity.κ
    light = [([TweezerTone(Δ=Δ, amplitude=1.0, phase=trap.tweezer.φ, label='red')], CavityGeometry(π/4, trap.bead.Φ), trap.ωd)
             for trap in mtrap.traps]
    cavity_field = common_cavity_field(light, κ) if common_field else None
    traps = [tweezer_trap(TweezerOptics(*(trap.Ωj[axis] for axis in 'xyz')), *light[i], trap.bead.m, index=i + 1, κ=κ,
                          λ=trap.tweezer.λ, kz_over_k=1 - 1/(trap.tweezer.k*trap.tweezer.zR), cavity_field=cavity_field)
             for i, trap in enumerate(mtrap.traps)]
    heating = {label: dimension.Γ*dimension.noise_phonons_exact + mtrap.recoil_heating_rate_dict[label]
               for label, dimension in mtrap.dimensions.items()}
    return mtrap, traps, heating


@pytest.mark.parametrize('phases', [(0.36*π, 0.30*π), (π/2, π/4)])
def test_two_tweezers_off_a_node_share_the_carrier_field(phases):
    """
    The light that one tweezer scatters into the cavity also acts on the particle of the other, even on one at a node: the
    occupations along the tweezer axes are those of the physical MultiTrap, to the 2 % that the two neglected terms make
    (the curvature of the tweezers and the dipole potential of the cavity field; to 0.1 % with them as `extra_stiffness`)
    """
    reference, traps, heating = two_physical_tweezers(phases, common_field=True)
    with warnings.catch_warnings():
        warnings.simplefilter('error', LevisimWarning)
        mtrap, drive = multitone_drive(traps, reference.cavity.κ, heating)
    V = drive.periodic_steady_state(1).covariances[0]
    phonons = []
    for trap in traps:
        x, y, z = trap.labels
        V_xy = rotate_transverse_axes(dimension_covariance(mtrap, V, [x, y]), trap.frequencies[x], trap.frequencies[y], -trap.axes_angle)
        phonons += [*mean_phonon_numbers(V_xy), *mean_phonon_numbers(dimension_covariance(mtrap, V, [z]))]
    np.testing.assert_allclose(phonons, mean_phonon_numbers(steady_state_covariance(reference)[2:, 2:]), rtol=0.02)


def test_traps_without_the_light_of_the_other_tweezer_warn():
    reference, traps, heating = two_physical_tweezers((π/2, π/4), common_field=False)
    with pytest.warns(LevisimWarning, match='trap 1 was built with a carrier field of 0 photons .* 2.62e.06 photons'):
        multitone_drive(traps, reference.cavity.κ, heating)


def test_beat_visibility_equals_the_polarisation_route_with_a_tone_phase():
    optics, geometry, ω_d, m = deplano2025_tweezer()
    trap = tweezer_trap(optics, two_tone_tones(115.8*kHz, 0.5, relative_phase=0.7), geometry, ω_d, m, κ=P['κ'])
    mtrap, drive = multitone_drive([trap], P['κ'], {'x1': 1.0, 'y1': 1.0})
    reference = MultiToneDrive(mtrap, trap.tones, beat_visibility=1.0)
    for t in (0.0, 1.3e-6, 2.9e-6):
        A = reference.drift_matrix(t)
        np.testing.assert_allclose(drive.drift_matrix(t), A, rtol=0, atol=1e-9*np.abs(A).max())


def test_heating_rates_are_the_given_ones():
    optics, geometry, ω_d, m = deplano2025_tweezer()
    trap = tweezer_trap(optics, [TweezerTone(Δ=-115*kHz, amplitude=1.0)], geometry, ω_d, m)
    mtrap, _ = multitone_drive([trap], P['κ'], {'x1': 2e4, 'y1': 3e3}, T=4.0)
    for label, rate in (('x1', 2e4), ('y1', 3e3)):
        assert mtrap.dimensions[label].Γ * mtrap.dimensions[label].noise_phonons_exact == pytest.approx(rate, rel=1e-14, abs=0)


def test_two_tones_at_one_frequency_interfere_statically():
    optics, geometry, ω_d, m = deplano2025_tweezer()
    one = tweezer_trap(optics, [TweezerTone(Δ=-115*kHz, amplitude=1.0)], geometry, ω_d, m)
    two = tweezer_trap(optics, [TweezerTone(Δ=-115*kHz, amplitude=0.6), TweezerTone(Δ=-115*kHz, amplitude=0.4)], geometry, ω_d, m)
    for label in ('x1', 'y1'):
        assert two.frequencies[label] == pytest.approx(one.frequencies[label], rel=1e-12, abs=0)


def test_principal_axes_log_negativity_from_SI_positions():
    """The same state with positions in metres and momenta in kg·m/s along the tweezer axes"""
    optics, geometry, ω_d, m = deplano2025_tweezer()
    K = -0.3*optics.anisotropy
    trap = tweezer_trap(optics, [TweezerTone(Δ=-115*kHz, amplitude=1.0)], geometry, ω_d, m, extra_stiffness=np.array([[0, K], [K, 0]]))
    mtrap, _ = multitone_drive([trap], P['κ'], {'x1': 1e3, 'y1': 1e3})
    V = np.eye(6)
    V[2:, 2:] = two_mode_squeezed_vacuum(0.4, 0.8)
    x_zpf = np.array([np.sqrt(ħ/(2*m*Ω)) for Ω in trap.frequencies.values()])
    p_zpf = ħ/(2*x_zpf)
    to_SI = np.zeros((4, 4))
    to_SI[::2, ::2] = trap.axes[:2, :2] * x_zpf
    to_SI[1::2, 1::2] = trap.axes[:2, :2] * p_zpf
    units = np.ravel(np.column_stack([x_zpf, p_zpf]))                # local units do not change the entanglement
    expected = log_negativity(to_SI @ V[2:, 2:] @ to_SI.T / np.outer(units, units))
    assert abs(expected - 0.8) > 0.01                                # that of the principal axes themselves is 0.8
    assert principal_axes_log_negativity(mtrap, V, trap) == pytest.approx(expected, rel=1e-9, abs=0)


def test_subsystem_log_negativity_transposes_the_whole_group():
    """y1 and y2 are entangled, x1 and x2 in the vacuum"""
    labels = ('x1', 'y1', 'x2', 'y2')
    toy = {'Ω_model': 'custom', 'toy_Ωjn_dict': {label: 110*kHz for label in labels}, 'use_Γ_formula': False,
           'Γjn_dict': {label: 1*kHz for label in labels}, 'gjn_dict': {label: -1*kHz for label in labels}, 'T': 300.0}
    mtrap = MultiTrap(num_traps=2, Cartesian_axes_per_trap=2, toy_params=toy, cavity_kwargs={'κ': P['κ'], 'Δ': P['Δ']})
    V = np.eye(10)
    y1_y2 = [4, 5, 8, 9]                                             # after the cavity: x1, y1, x2, y2
    V[np.ix_(y1_y2, y1_y2)] = two_mode_squeezed_vacuum(0.4)
    assert subsystem_log_negativity(mtrap, V, ['x1', 'y1'], ['x2', 'y2']) == pytest.approx(0.8, rel=1e-9, abs=0)
