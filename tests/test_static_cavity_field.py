"""
The static cavity field of MultiTrap and its consistency with the nonlinear cavity model

- static_cavity_phases: the static field sums the drives with the tweezer phases e^{iφn}, and each
  bead sees it in its own tweezer's frame (bit-identical with equal phases and at the node)
- cavity_dispersive_coupling: the light-mechanical coupling of the cavity's own standing wave and the
  beads' pull of the cavity frequency
- cavity_envelope: the curvature of the cavity mode's transverse envelope
- cavity_effective_polarisability: Re α_eff in every cavity term
- override_Ω_dict: measured frequencies get neither the static cavity shift nor the interactions'
  self-stiffness, the frequencies of the other axes both

The reference for the first three is the Jacobian of the nonlinear drift (NonlinearCavityModel,
damping='symmetric') evaluated at MultiTrap's static field and the trap centres, which must equal
MultiTrap's drift matrix to round-off.
"""
import warnings

import numpy as np
import pytest

from levisim.core.constants import g, ħ, π, ε0
from levisim.core.units import degrees, kHz, mm, mW, nm, μm
from levisim.core.warnings import LevisimWarning
from levisim.multiphysics.covariance import quadrature_drift_matrix
from levisim.multiphysics.enums import QuantumLinearTheoryMethod
from levisim.multiphysics.multitrap import MultiTrap
from levisim.multiphysics.utils.shelf import DEFAULT_cavity_kwargs, DEFAULT_gas_kwargs
from levisim.physics import coherent_scattering as cs
from levisim.physics.bead import Bead
from levisim.physics.fields import Gravity, HarmonicPotential, MeissnerImagePlane, PaulTrap, meissner_levitation_height
from levisim.physics.interactions import Coulomb
from levisim.physics.materials import NDFEB
from levisim.physics.particle import Sphere
from levisim.physics.tweezer import Tweezer
from levisim.simulation.backends import numba_available
from levisim.simulation.nonlinear_cavity import NonlinearCavityModel

LAM = QuantumLinearTheoryMethod.LINEAR_AMPLIFIER_MODEL
ω_RANGE = np.arange(100, 330, 1.0) * kHz
OPT_OUTS = ('static_cavity_phases', 'cavity_dispersive_coupling', 'cavity_envelope', 'cavity_effective_polarisability')


def build(Φs, φs=None, axes=3, **kwargs):
    beads = [Bead(r=(60.1 + 0.1*n)*nm, Φ=Φ) for n, Φ in enumerate(Φs)]
    if φs is not None:
        kwargs['φn_dict'] = {n + 1: φ for n, φ in enumerate(φs)}
    return MultiTrap(num_traps=len(Φs), Cartesian_axes_per_trap=axes, beads=beads, ω_range=ω_RANGE,
                     **{'cavity_kwargs': DEFAULT_cavity_kwargs, 'gas_kwargs': DEFAULT_gas_kwargs, **kwargs})


def jacobian_at_the_trap_centres(mtrap, model):
    """The Jacobian of the nonlinear drift at MultiTrap's static field and r = 0, modelled block"""
    U0 = np.zeros(model.n)
    U0[0], U0[1] = mtrap.cavity.A0, mtrap.cavity.P0
    J = model.L0 + model.term_jacobian(U0, model.terms)
    idx = model.modelled_indices()
    return J[np.ix_(idx, idx)]


OFF_NODE = {
    '1×3 Φ=π/4': ([π/4], [0.0], 3),
    '2×3 unequal phases': ([π/4, 1.1], [0.0, 70*degrees], 3),
    '3×3 unequal phases': ([0.7, 1.1, 1.3], [0.0, 20*degrees, 95*degrees], 3),
    '2×2 unequal phases': ([π/4, 1.1], [0.0, 70*degrees], 2),
}


# --------------------------------------------------------------------------------------------------
# consistency with the nonlinear model
# --------------------------------------------------------------------------------------------------
@pytest.mark.parametrize('case', list(OFF_NODE))
def test_drift_matrix_is_the_nonlinear_jacobian_off_the_node(case):
    Φs, φs, axes = OFF_NODE[case]
    mtrap = build(Φs, φs, axes)
    model = NonlinearCavityModel(mtrap, damping='symmetric')
    A = quadrature_drift_matrix(mtrap.drift_matrix)
    J = jacobian_at_the_trap_centres(mtrap, model)
    # measured 1.5-2.5e-13 (fourth-order central differences of the closed-form forces)
    assert np.abs(J - A).max() <= 1e-11 * np.abs(A).max()
    # MultiTrap's static field is the nonlinear drive's fixed point at the trap centres
    U0 = np.zeros(model.n)
    U0[0], U0[1] = mtrap.cavity.A0, mtrap.cavity.P0
    dα = model.drift(U0)[:2]
    assert np.abs(dα).max() <= 1e-12 * mtrap.cavity.κ * np.abs(U0[:2]).max()


def generic_pair(elements=False, **kwargs):
    """Two beads off the node in different elliptical beams polarised at θ = 30° and 70° (at 45° x and y are equivalent), the
    second scattering the light of a third beam into the cavity; optionally with gravity, a tilted harmonic
    force beside the centre and the scattering force"""
    extra = {
        'extra_fields': [
            Gravity(direction=(0.3, -0.5, -0.8)),
            HarmonicPotential([[2e-7, 3e-8, 1e-8], [3e-8, 1e-7, -2e-8], [1e-8, -2e-8, 3e-7]], centre=(30*nm, -20*nm, 50*nm)),
        ],
        'photon_recoil': True,
    } if elements else {}
    drive = Tweezer(Power=400*mW, λ=1064*nm, wx0=1.05*μm, wy0=0.90*μm, θ=70*degrees)
    return build(
        [0.6, 1.1], [0.0, 40*degrees],
        tweezers=[Tweezer(Power=400*mW, λ=1064*nm, wx0=0.95*μm, wy0=0.80*μm, θ=30*degrees),
                  Tweezer(Power=300*mW, λ=976*nm, wx0=0.65*μm, wy0=0.75*μm, θ=70*degrees)],
        trap_kwargs=[dict(extra), dict(extra, cavity_drive_tweezer=drive, cavity_drive_field_ratio=0.7)], **kwargs,
    )


def test_drift_matrix_is_the_nonlinear_jacobian_in_different_beams():
    mtrap = generic_pair()
    A = quadrature_drift_matrix(mtrap.drift_matrix)
    J = jacobian_at_the_trap_centres(mtrap, NonlinearCavityModel(mtrap, damping='symmetric'))
    # measured 2.8e-13 of the largest entry and 5e-11 of every entry
    assert np.abs(J - A).max() < 1e-11 * np.abs(A).max()
    entries = np.abs(A) > 1e-9 * np.abs(A).max()
    np.testing.assert_allclose(J[entries], A[entries], rtol=1e-8)


def test_nonlinear_forces_of_the_elements_are_the_sum_of_their_own():
    """The table of parameters that the NumPy and the compiled drift share, against `force` of every element"""
    mtrap = generic_pair(elements=True)
    model = NonlinearCavityModel(mtrap)
    assert model.compilable and not any(model.generic_elements)
    for U in model.u_eq + np.random.default_rng(11).normal(scale=400.0, size=(3, model.n)):
        forces = np.array([
            sum(np.asarray(element.force(r, 0.0, trap.bead)) for element in trap.fields)
            for r, trap in zip(model.positions(U[None])[0], mtrap.traps)
        ])
        drift = model.term_drift(U[None], ('elements',))[0, 3::2].reshape(2, 3) / model.parameters[:, 3:6]
        np.testing.assert_allclose(drift, forces, rtol=1e-9, atol=1e-11 * np.abs(forces).max())


@pytest.mark.skipif(not numba_available(), reason='needs numba')
def test_compiled_drift_in_different_beams_with_every_builtin_element():
    from levisim.simulation.backends.numba_nonlinear import _term_drift
    model = NonlinearCavityModel(generic_pair(elements=True))
    for U in model.u_eq + np.random.default_rng(11).normal(scale=400.0, size=(3, model.n)):
        reference = model.term_drift(U[None], model.terms)[0]
        compiled = np.zeros(model.n)
        _term_drift(np.ascontiguousarray(U), np.ascontiguousarray(model.parameters), np.array([True, True, True, False]),
                    model.compiled_extra_arguments(), compiled)
        np.testing.assert_allclose(compiled, reference, rtol=1e-11, atol=1e-11 * np.abs(reference).max())


@pytest.mark.parametrize('opt_out', ['static_cavity_phases', 'cavity_dispersive_coupling'])
def test_each_opt_out_leaves_out_a_term_of_the_nonlinear_model(opt_out):
    """Without the phases (unequal phases) or the dispersive terms MultiTrap differs from the nonlinear model"""
    Φs, φs, axes = OFF_NODE['2×3 unequal phases']
    reference = NonlinearCavityModel(build(Φs, φs, axes), damping='symmetric')
    mtrap = build(Φs, φs, axes, **{opt_out: False})
    A = quadrature_drift_matrix(mtrap.drift_matrix)
    J = jacobian_at_the_trap_centres(build(Φs, φs, axes), reference)
    # measured: 2.9e-2 without the phases, 5.3e-3 without the dispersive terms
    assert np.abs(J - A).max() > 1e-3 * np.abs(A).max()


def test_equal_phases_are_bit_identical_in_the_bead_frame():
    # (without the dispersive coupling, which uses the cavity-frame field: with static_cavity_phases=False
    # that frame is not the one of the couplings G = g·e^{iφn} unless φ = 0)
    for φ in (0.0, 30*degrees):
        on = build([π/4, 1.1], [φ, φ], 3, cavity_dispersive_coupling=False)
        off = build([π/4, 1.1], [φ, φ], 3, static_cavity_phases=False, cavity_dispersive_coupling=False)
        assert on.static_bead_frame_amplitudes == off.static_bead_frame_amplitudes
        assert np.array_equal(on.drift_matrix, off.drift_matrix)
        assert np.array_equal(on.mechanical_coupling_matrix, off.mechanical_coupling_matrix)
        assert [d.Ω for d in on.dimensions.values()] == [d.Ω for d in off.dimensions.values()]
        assert np.array_equal(on.homodyne_spectrum(LAM), off.homodyne_spectrum(LAM))
        # the cavity-frame field is rotated by the common phase
        α_on = complex(on.cavity.αR, on.cavity.αI)
        α_off = complex(off.cavity.αR, off.cavity.αI)
        assert α_on == pytest.approx(α_off * np.exp(1j * φ), rel=1e-14)


@pytest.mark.parametrize('system', [(1, 2), (2, 2), (2, 3), (3, 2)])
def test_at_the_node_every_correction_leaves_the_spectra_bit_identical(system):
    num_traps, axes = system
    kwargs = dict(num_traps=num_traps, Cartesian_axes_per_trap=axes, ω_range=ω_RANGE, cavity_effective_polarisability=False)
    new = MultiTrap(**kwargs)
    old = MultiTrap(**kwargs, static_cavity_phases=False, cavity_dispersive_coupling=False, cavity_envelope=False)
    assert new.cavity.dispersive_shift == 0.0 or abs(new.cavity.dispersive_shift) < 1e-25 * new.cavity.κ
    for label in new.labels:
        assert new.dimensions[label].Ω == old.dimensions[label].Ω
        assert new.dimensions[label].G == old.dimensions[label].G
    assert np.array_equal(new.homodyne_spectrum(LAM), old.homodyne_spectrum(LAM))
    assert np.array_equal(new.all_position_power_spectra(LAM)[0], old.all_position_power_spectra(LAM)[0])
    # the drift matrices differ only in entries at the round-off of the node's static field (cos(π/2) ≈ 6e-17)
    assert np.abs(new.drift_matrix - old.drift_matrix).max() <= 1e-17 * np.abs(old.drift_matrix).max()


# --------------------------------------------------------------------------------------------------
# the dispersive terms
# --------------------------------------------------------------------------------------------------
def test_the_pull_of_the_cavity_frequency():
    mtrap = build([π/4, 1.1])
    δ = [cs.cavity_mode_polarisability(trap) * mtrap.cavity.E0**2 / ħ for trap in mtrap.traps]
    expected = sum(δn * np.cos(trap.bead.Φ)**2 for δn, trap in zip(δ, mtrap.traps))
    assert mtrap.cavity.dispersive_shift == pytest.approx(expected, rel=1e-14)
    assert mtrap.cavity.Δ_eff == mtrap.cavity.Δ + mtrap.cavity.dispersive_shift
    assert mtrap.drift_matrix[0, 0] == 1j * mtrap.cavity.Δ_eff - mtrap.cavity.κ / 2
    # δ/2π ≈ 3.4 kHz for a 60 nm bead in levisim's default cavity
    assert δ[0] / (2*π) == pytest.approx(3.37e3, rel=1e-2)
    ω = 120 * kHz
    assert mtrap.cavity.χC(ω) == 1 / (-1j * (ω + mtrap.cavity.Δ_eff) + mtrap.cavity.κ / 2)
    off = build([π/4, 1.1], cavity_dispersive_coupling=False)
    assert off.cavity.dispersive_shift == 0.0 and off.cavity.Δ_eff == off.cavity.Δ
    assert all(dim.dispersive_G == 0 for dim in off.dimensions.values())


def test_dispersive_coupling_is_along_the_cavity_axis_with_the_phase_of_the_static_field():
    mtrap = build([0.6], [0.0], 3)
    α = complex(mtrap.cavity.αR, mtrap.cavity.αI)
    x, y, z = (mtrap.dimensions[f'{axis}1'] for axis in 'xyz')
    θ = mtrap.traps[0].drive_tweezer.θ
    assert z.dispersive_G == 0
    assert abs((x.dispersive_G / α).imag) < 1e-12 * abs(x.dispersive_G / α)  # ∝ ᾱ
    assert (x.dispersive_G / x.zpf) / (y.dispersive_G / y.zpf) == pytest.approx(np.tan(θ), rel=1e-12, abs=0)
    # ~1e-3 of the coherent-scattering coupling
    assert 1e-4 < abs(x.dispersive_G) / abs(x.G) < 1e-2


def test_librational_dispersive_coupling_against_finite_differences():
    """G = (E0²/ħ)·cos²Φ·∂c·θ_zpf·ᾱ from U_cav = -E0²·|α|²·cos²Φ·c(θ), c = e_c·α(θ)·e_c"""
    from scipy.linalg import expm

    from levisim.physics import Spheroid, Tweezer
    from levisim.physics.particle import body_axis_to_quaternion
    from levisim.physics.rotation import GENERATORS

    def rotate(tensor, θ):
        R = expm(np.einsum('j,jab->ab', θ, GENERATORS))
        return R @ tensor @ R.T
    particle = Spheroid(a=70*nm, b=50*nm, orientation=body_axis_to_quaternion((0, 1, 0)), Φ=0.6)
    mtrap = MultiTrap(num_traps=1, Cartesian_axes_per_trap=('x', 'y', 'z', 'α', 'γ'), beads=[particle],
                      tweezers=[Tweezer(θ=60*degrees)], ω_range=ω_RANGE)
    trap = mtrap.traps[0]
    e_c = cs.cavity_polarisation(trap.drive_tweezer.θ)
    α_lab = cs._lab_polarisability(trap)
    E0, Φ = mtrap.cavity.E0, particle.Φ
    ᾱ = complex(mtrap.cavity.αR, mtrap.cavity.αI)

    def U_cav(θ, α):
        return -E0**2 * abs(α)**2 * np.cos(Φ)**2 * (e_c @ rotate(α_lab, θ) @ e_c)
    h = 1e-6
    for axis, j in (('γ', 2),):
        dim = mtrap.dimensions[f'{axis}1']
        eθ = np.eye(3)[j] * h
        # ∂²U/∂θ∂A with α = ᾱ + δA/2 (central differences; U is quadratic in α)
        d2 = ((U_cav(eθ, ᾱ + 0.5) - U_cav(-eθ, ᾱ + 0.5)) - (U_cav(eθ, ᾱ - 0.5) - U_cav(-eθ, ᾱ - 0.5))) / (2 * h * 2)
        # (central differences with h = 1e-6: ~2e-6 relative error with numpy 2.0 / scipy 1.13)
        assert -d2 * dim.zpf / ħ == pytest.approx(np.real(dim.dispersive_G), rel=1e-5)
        # ∝ ᾱ, so that this real part gives the whole coupling
        assert abs((dim.dispersive_G / ᾱ).imag) < 1e-12 * abs(dim.dispersive_G / ᾱ)


# --------------------------------------------------------------------------------------------------
# the cavity mode envelope
# --------------------------------------------------------------------------------------------------
def fd_hessian(f, h):
    H = np.zeros((3, 3))
    e = np.eye(3)
    for i in range(3):
        for j in range(3):
            a, b = e[i] * h[i], e[j] * h[j]
            H[i, j] = (f(a + b) - f(a - b) - f(-a + b) + f(-a - b)) / (4 * h[i] * h[j])
    return H


@pytest.mark.parametrize('make', [lambda: build([0.6, 1.1], [0.0, 40*degrees]), generic_pair], ids=['θ = 45°', 'θ = 30°'])
def test_envelope_hessian_force_and_drive_against_finite_differences(make):
    mtrap = make()
    trap, E0, w = mtrap.traps[0], mtrap.cavity.E0, mtrap.cavity.waist
    α = mtrap.static_bead_frame_amplitudes[1]
    terms = ('coherent_scattering', 'cavity')
    k = trap.drive_tweezer.k
    h = np.array([3e-3 / k] * 3)
    # the envelope part of the static Hessian: the difference of the full Hessians with and without it
    H = lambda waist: fd_hessian(lambda r: cs.optical_potential(r, trap, E0, α, terms=terms, cavity_waist=waist), h)
    K_env = cs.static_cavity_hessian(trap, E0, α, cavity_waist=w) - cs.static_cavity_hessian(trap, E0, α)
    np.testing.assert_allclose(H(w) - H(None), K_env, rtol=0, atol=1e-4 * np.abs(K_env).max())
    assert np.abs(K_env).max() < 1e-4 * np.abs(cs.static_cavity_hessian(trap, E0, α)).max()
    d = cs.cavity_axis(trap.drive_tweezer.θ)
    # transverse to the cavity axis (K_env is a difference of two matrices 1e4 times larger)
    assert abs(d @ K_env @ d) < 1e-10 * np.abs(K_env).max()
    # the force with the envelope, against central differences of the potential, away from the centre
    r0 = np.array([40*nm, -25*nm, 60*nm])
    e = np.eye(3)
    for waist in (w, 3*μm):
        U = lambda r: cs.optical_potential(r, trap, E0, α, terms=terms, cavity_waist=waist)
        F_fd = np.array([-(U(r0 + 1e-11 * e[i]) - U(r0 - 1e-11 * e[i])) / 2e-11 for i in range(3)])
        F = cs.optical_force(r0, trap, E0, α, terms=terms, cavity_waist=waist)
        np.testing.assert_allclose(F, F_fd, rtol=0, atol=1e-8 * np.abs(F).max())
        # the drive is -(i/ħ)·∂U/∂α* (∂/∂α* = (∂/∂αR + i∂/∂αI)/2), for the bead-frame amplitude (φ = 0)
        ε = 1e-3
        dU_dR = (cs.optical_potential(r0, trap, E0, α + ε, terms=terms, cavity_waist=waist)
                 - cs.optical_potential(r0, trap, E0, α - ε, terms=terms, cavity_waist=waist)) / (2 * ε)
        dU_dI = (cs.optical_potential(r0, trap, E0, α + 1j*ε, terms=terms, cavity_waist=waist)
                 - cs.optical_potential(r0, trap, E0, α - 1j*ε, terms=terms, cavity_waist=waist)) / (2 * ε)
        drive = cs.cavity_drive(r0, trap, E0, α, terms=terms, cavity_waist=waist)
        assert drive == pytest.approx(-1j / ħ * (dU_dR + 1j * dU_dI) / 2, rel=1e-8)


def test_nonlinear_drift_with_the_envelope_matches_the_closed_forms():
    mtrap = build([0.6, 1.1], [0.0, 40*degrees])
    model = NonlinearCavityModel(mtrap)
    assert model.cavity_waist == mtrap.cavity.waist
    assert NonlinearCavityModel(build([0.6, 1.1], [0.0, 40*degrees], cavity_envelope=False)).cavity_waist is None
    rng = np.random.default_rng(3)
    U = model.u_eq + rng.normal(scale=300.0, size=model.n)
    r = model.positions(U[None])[0]
    α = complex(U[0], U[1]) / 2
    out = model.term_drift(U[None], ('coherent_scattering', 'cavity'))[0]
    dα = 0
    for n, trap in enumerate(mtrap.traps):
        φ = trap.tweezer.φ
        F = cs.optical_force(r[n], trap, mtrap.cavity.E0, α * np.exp(-1j * φ), terms=('coherent_scattering', 'cavity'),
                             cavity_waist=mtrap.cavity.waist)
        np.testing.assert_allclose(out[3 + 6*n:3 + 6*n + 6:2], F * model.parameters[n, 3:6], rtol=1e-10)
        dα = dα + cs.cavity_drive(r[n], trap, mtrap.cavity.E0, α, φ=φ, cavity_waist=mtrap.cavity.waist)
    assert complex(out[0], out[1]) / 2 == pytest.approx(complex(dα), rel=1e-10)


@pytest.mark.skipif(not numba_available(), reason='numba is not installed')
def test_nonlinear_drift_with_the_envelope_numba_matches_numpy():
    from levisim.simulation.backends.numba_nonlinear import _term_drift
    mtrap = build([0.6, 1.1], [0.0, 40*degrees])
    model = NonlinearCavityModel(mtrap)
    rng = np.random.default_rng(3)
    U = model.u_eq + rng.normal(scale=300.0, size=model.n)
    out = model.term_drift(U[None], ('coherent_scattering', 'cavity'))[0]
    flags = np.array([False, True, True, False])
    compiled = np.zeros(model.n)
    _term_drift(np.ascontiguousarray(U), np.ascontiguousarray(model.parameters), flags,
                model.compiled_extra_arguments(), compiled)
    np.testing.assert_allclose(compiled, out, rtol=1e-12, atol=1e-12 * np.abs(out).max())


# --------------------------------------------------------------------------------------------------
# the polarisability
# --------------------------------------------------------------------------------------------------
def test_cavity_terms_use_the_radiation_reaction_corrected_polarisability():
    mtrap = build([π/4])
    trap = mtrap.traps[0]
    α0, k = trap.bead.α, trap.drive_tweezer.k
    assert cs.drive_polarisability(trap) == np.real(trap.α_eff) == cs.cavity_mode_polarisability(trap)
    assert cs.drive_polarisability(trap, effective_polarisability=False) == α0
    # Re α_eff = α/(1 + (k³α/6πε0)²): 5e-5 smaller for a 60 nm bead at 1064 nm
    x = k**3 * α0 / (6 * π * ε0)
    assert np.real(trap.α_eff) / α0 - 1 == pytest.approx(-x**2 / (1 + x**2), rel=1e-6)
    assert 4e-5 < x**2 < 6e-5
    static = build([π/4], cavity_effective_polarisability=False)
    assert trap.Ed / static.traps[0].Ed == pytest.approx(np.real(trap.α_eff) / α0, rel=1e-14, abs=0)


# --------------------------------------------------------------------------------------------------
# measured frequencies
# --------------------------------------------------------------------------------------------------
def test_measured_frequencies_get_neither_static_shift():
    Ω = {'x': 150*kHz, 'y': 130*kHz, 'z': 40*kHz}
    beads = [Bead(r=60.1*nm, Φ=0.7, charge=300), Bead(r=60.2*nm, Φ=1.1, charge=-200)]
    kwargs = dict(num_traps=2, Cartesian_axes_per_trap=3, beads=beads, ω_range=ω_RANGE, interactions=[Coulomb()],
                  trap_positions=[(0, 0, 0), (0, 8*μm, 0)], trap_kwargs=[{'override_Ω_dict': Ω}, {}])
    mtrap = MultiTrap(**kwargs)
    for axis in 'xyz':
        assert mtrap.dimensions[f'{axis}1'].Ω == Ω[axis]
    # the computed frequencies of trap 2 are shifted, and the pair couplings are added
    assert mtrap.dimensions['y2'].Ω != mtrap.traps[1].Ωj['y']
    assert mtrap.mechanical_coupling_matrix[mtrap.labels.index('y1'), mtrap.labels.index('y2')] != 0
    old = MultiTrap(**kwargs, interaction_frequency_shifts='all')
    K = old.interaction_stiffness_blocks[0, 0]
    for i, axis in enumerate('xyz'):
        assert old.dimensions[f'{axis}1'].Ω == pytest.approx(Ω[axis] * np.sqrt(1 + K[i, i] / (beads[0].m * Ω[axis]**2)), rel=1e-12)
    assert old.dimensions['y2'].Ω == mtrap.dimensions['y2'].Ω
    with pytest.raises(ValueError, match="'all'"):
        MultiTrap(**kwargs, interaction_frequency_shifts='measured')


def coulomb_pair(Φ=π/2, **kwargs):
    """Two charged beads, 4 μm apart along z, whose repulsion stiffens z by a factor of 9 (at the node by default)"""
    beads = [Bead(r=60.1*nm, charge=300, Φ=Φ), Bead(r=60.2*nm, charge=300, Φ=Φ)]
    return MultiTrap(num_traps=2, Cartesian_axes_per_trap=3, beads=beads, φn_dict={2: 0.5}, interactions=[Coulomb()],
                     trap_positions=[(0, 0, 0), (0, 0, 4*μm)], ω_range=ω_RANGE, cavity_kwargs=DEFAULT_cavity_kwargs,
                     gas_kwargs=DEFAULT_gas_kwargs, **kwargs)


def paul_optical_hybrid(trap_kwargs=({},)):
    """A weak tweezer in a ring trap about x (|qx| = 0.4), off the node: exact (Floquet) frequencies"""
    bead = Bead(r=60*nm, charge=500, Φ=π/3)
    Ω_rf = 100*kHz
    paul = PaulTrap.ring(0.4 * bead.m * (1*mm)**2 * Ω_rf**2 / (4 * bead.q), Ω_rf, r0=1*mm, axis='x')
    return MultiTrap(tweezers=[Tweezer(Power=1e-3, θ=45*degrees)], beads=[bead], Cartesian_axes_per_trap=3,
                     trap_kwargs=[{'extra_fields': [paul], **trap_kwargs[0]}], cavity_kwargs=DEFAULT_cavity_kwargs,
                     gas_kwargs=DEFAULT_gas_kwargs, ω_range=ω_RANGE)


SYSTEMS_WITH_STATIC_SHIFTS = {
    'one bead at Φ = π/4': lambda **kwargs: build([π/4], **kwargs),
    'a Coulomb pair': coulomb_pair,
    'a hybrid Paul trap': paul_optical_hybrid,
}


@pytest.mark.parametrize('system', list(SYSTEMS_WITH_STATIC_SHIFTS))
def test_a_measured_axis_leaves_the_calculated_frequencies_of_the_others(system):
    """Naming x with the frequency that the model calculates is the same model; another Ωx changes x only"""
    make = SYSTEMS_WITH_STATIC_SHIFTS[system]

    def with_measured_x(Ωx):
        return make(trap_kwargs=[{'override_Ω_dict': {'x': Ωx}}] + [{}] * (calculated.num_traps - 1))
    calculated = make()
    x, y, z = (calculated.dimensions[f'{axis}1'] for axis in 'xyz')
    same = with_measured_x(x.Ω)
    np.testing.assert_allclose(same.drift_matrix, calculated.drift_matrix, rtol=1e-12)
    other = with_measured_x(0.8 * x.Ω)
    assert other.dimensions['x1'].Ω == 0.8 * x.Ω
    for dim in (y, z):
        assert other.dimensions[dim.label].Ω == dim.Ω != calculated.traps[0].Ωj[dim.axis]
        assert other.dimensions[dim.label].G == dim.G
        assert other.dimensions[dim.label].static_cavity_shift == dim.static_cavity_shift
    # Gx ∝ x_zpf ∝ 1/√Ωx, and a measured frequency has no part of the cavity field to report
    assert other.dimensions['x1'].G == pytest.approx(x.G / np.sqrt(0.8), rel=1e-12, abs=0)
    assert other.dimensions['x1'].static_cavity_shift == 0


def test_the_static_cavity_shift_leaves_the_interactions_out():
    """Dimension.static_cavity_shift is the cavity field's part of Ω: none at the node, where the Coulomb force shifts z"""
    z = coulomb_pair().dimensions['z1']
    assert z.Ω > 2.9 * z.trap.Ωz
    assert abs(z.static_cavity_shift) < 1e-15 * z.Ω   # (cos(π/2) is zero to round-off)
    assert 'static cavity shift δΩz1 = 0.00000 kHz' in z.info_str
    off_node = coulomb_pair(Φ=1.2)
    assert coulomb_pair(Φ=1.2, static_cavity_shifts=False).dimensions['z1'].static_cavity_shift == 0
    # both act off the node: Ω² = Ωtw² + (K_Coulomb + K_cavity)/m
    z, m = off_node.dimensions['z1'], off_node.traps[0].bead.m
    without = np.sqrt(z.trap.Ωz**2 + off_node.interaction_stiffness_blocks[0, 0][2, 2] / m)
    K_cavity = off_node.static_cavity_hessians[1][2, 2]
    assert z.static_cavity_shift == pytest.approx(np.sqrt(without**2 + K_cavity / m) - without, rel=1e-10, abs=0)
    assert z.static_cavity_shift > 0.1*kHz


# --------------------------------------------------------------------------------------------------
# dropped light-coupled axes
# --------------------------------------------------------------------------------------------------
def capture_warnings(make):
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter('always', LevisimWarning)
        result = make()
    messages = [str(w.message) for w in caught if issubclass(w.category, LevisimWarning)]
    return result, [message for message in messages if 'are left out' in message]


def test_dropping_a_light_coupled_axis_warns():
    two, warnings = capture_warnings(lambda: build([π/4], axes=2))
    assert two.dropped_light_coupled_axes == ('z1',) and len(warnings) == 1
    # the couplings it reports are those of the axis in the 3-axis model
    three, warnings3 = capture_warnings(lambda: build([π/4], axes=3))
    assert not warnings3 and three.dropped_light_coupled_axes == ()
    G, g = two.dropped_axis_couplings()['z1']
    z = three.dimensions['z1']
    assert G == pytest.approx(abs(z.G), rel=1e-12)
    assert g == pytest.approx(max(abs(three.dimensions['x1'].gxz), abs(three.dimensions['x1'].gyz)), rel=1e-12)
    # and a dropped y
    one, _ = capture_warnings(lambda: build([π/4], axes=1))
    y, x1 = three.dimensions['y1'], three.dimensions['x1']
    assert one.dropped_axis_couplings()['y1'] == pytest.approx((abs(y.G), abs(x1.gxy)), rel=1e-12)
    # at the node z is decoupled (g_z ∝ cos Φ, g_xz ∝ P0): no warning
    node, warnings = capture_warnings(lambda: build([π/2], axes=2))
    assert not warnings and node.dropped_light_coupled_axes == ()
    # silenced on request
    _, warnings = capture_warnings(lambda: build([π/4], axes=2, dropped_axis_warning=False))
    assert not warnings


def test_dropping_the_only_light_coupled_axis_warns():
    """At the antinode x and y scatter nothing, so that any coupling of z is infinitely larger: it was silent"""
    antinode, warnings = capture_warnings(lambda: build([0.0], axes=2))
    assert not np.any(antinode.G_array)
    assert antinode.dropped_light_coupled_axes == ('z1',) and len(warnings) == 1
    assert antinode.dropped_axis_couplings()['z1'][0] / kHz == pytest.approx(53.69, rel=1e-4)
    # a tweezer that is polarised along the cavity axis scatters nothing: no axis couples
    dark, warnings = capture_warnings(lambda: build([0.0], axes=2, tweezers=[Tweezer(θ=0)]))
    assert not warnings and dark.dropped_light_coupled_axes == ()


def direct_couplings(three, label, modelled):
    """The largest direct coupling of a dimension of the 3-axis model to those that end in or start with `modelled`"""
    g, row = three.mechanical_coupling_matrix, three.labels.index(label)
    others = [k for k, other in enumerate(three.labels) if other[0] in modelled]
    return max(np.abs(g[row, others]).max(), np.abs(g[others, row]).max())


def test_dropping_an_axis_with_a_direct_coupling_warns():
    """At the node z does not see the light, but a field at an angle to the tweezer couples it to x"""
    K = Bead(r=60.1*nm).m * (2*π*20e3)**2 * np.array([[4.0, 0, 1.0], [0, 0, 0], [1.0, 0, 4.0]])
    kwargs = dict(trap_kwargs=[{'extra_fields': [HarmonicPotential(stiffness=K)]}])
    two, warnings = capture_warnings(lambda: build([π/2], axes=2, **kwargs))
    three, warnings3 = capture_warnings(lambda: build([π/2], axes=3, **kwargs))
    assert two.dropped_light_coupled_axes == ('z1',) and len(warnings) == 1 and not warnings3
    G, g = two.dropped_axis_couplings()['z1']
    assert G < 1e-12 * abs(two.G_dict['x1'])
    assert g == pytest.approx(abs(three.mechanical_coupling_matrix[0, 2]), rel=1e-12)
    # K_xz·x_zpf·z_zpf/ħ with K_xz = m·(20 kHz)²
    x1, z1 = three.dimensions['x1'], three.dimensions['z1']
    assert g / kHz == pytest.approx(20**2 / 2 / np.sqrt(x1.Ω / kHz * z1.Ω / kHz), rel=1e-12)
    # without that coupling in the model there is nothing to report
    assert not capture_warnings(lambda: build([π/2], axes=2, intra_trap_couplings=False, **kwargs))[1]


@pytest.mark.parametrize('make', [MultiTrap, MultiTrap.from_nonlinear_equilibrium], ids=['centre', 'equilibrium'])
def test_dropping_an_axis_that_a_pair_force_couples_warns(make):
    """Two charges side by side at 45° to x and z: stable with x and y alone, unstable with z"""
    def charges(axes, positions, charge=300, **kwargs):
        return capture_warnings(lambda: make(
            num_traps=2, Cartesian_axes_per_trap=axes, beads=[Bead(r=70*nm, Φ=π/2, charge=charge) for _ in range(2)],
            trap_positions=positions, interactions=[Coulomb()], gas_kwargs=DEFAULT_gas_kwargs, ω_range=ω_RANGE, **kwargs,
        ))

    tilted = [(0, 0, 0), (2*μm, 0, 2*μm)]
    if make is MultiTrap:
        two, warnings = charges(2, tilted)
        three, warnings3 = charges(3, tilted)
        assert two.is_stable and three.max_growth_rate > 1e5
    else:
        # the particles are pushed apart, so they start from weaker charges
        two, warnings = charges(2, tilted, charge=100)
        three, warnings3 = charges(3, tilted, charge=100)
    assert two.dropped_light_coupled_axes == ('z1', 'z2') and len(warnings) == 1 and not warnings3
    for label, (_, g) in two.dropped_axis_couplings().items():
        assert g == pytest.approx(direct_couplings(three, label, 'xy'), rel=1e-6)
    # side by side along x there is no such coupling
    if make is MultiTrap:
        assert not charges(2, [(0, 0, 0), (4*μm, 0, 0)], charge=100)[1]


def test_rounding_errors_of_a_numerical_stiffness_are_no_coupling():
    """A field without a closed-form stiffness, in the dark: the scale of the light is 0"""
    class Numerical(HarmonicPotential):
        def stiffness(self, r0=None, particle=None):
            return super(HarmonicPotential, self).stiffness(r0, particle)

    m = Bead(r=70*nm).m
    axes = np.linalg.qr(np.array([[1.0, 0.3, 0.0], [-0.3, 1.0, 0.0], [0.0, 0.0, 1.0]]))[0]
    trap = {'fields': [Numerical(stiffness=axes @ np.diag(m * (2*π*np.array([50e3, 60e3, 20e3]))**2) @ axes.T)],
            'cavity_drive_tweezer': Tweezer(Power=0)}
    mtrap, warnings = capture_warnings(lambda: MultiTrap(
        num_traps=1, Cartesian_axes_per_trap=2, beads=[Bead(r=70*nm)], trap_kwargs=[trap], ω_range=ω_RANGE))
    assert not warnings and mtrap.mechanical_coupling_matrix[0, 1] != 0 and mtrap.dropped_light_coupled_axes == ()


def test_dropping_an_axis_along_which_nothing_holds_the_particle_warns():
    """Blue detuning: the static field pushes the bead out along z, whose couplings are nan (nan > x is False)"""
    kwargs = dict(cavity_kwargs={**DEFAULT_cavity_kwargs, 'Δ': 195*kHz})
    with pytest.raises(ValueError, match='z1 statically unstable'):
        build([0.1*π], axes=3, **kwargs)
    two, warnings = capture_warnings(lambda: build([0.1*π], axes=2, **kwargs))
    assert np.isnan(two.dropped_axis_couplings()['z1']).all()
    assert two.dropped_light_coupled_axes == ('z1',) and len(warnings) == 1
    assert 'z1: the static forces at the trap centre do not hold the particle' in warnings[0]


def test_magnet_above_a_superconductor_in_the_dark():
    """
    The image dipole does not hold the magnet sideways (Ωy = Ωz = 0), and there is no light: no coupling and no recoil
    along any axis, without numpy's 0·∞, and no word about where the light is taken. With light there is one
    """
    magnet = Sphere(r=25*μm, material=NDFEB.replace(permittivity=4.0))
    h0 = meissner_levitation_height(np.linalg.norm(magnet.magnetic_moment), magnet.m)
    levitation = dict(fields=[MeissnerImagePlane(surface_point=(0, 0, 0), normal=(1, 0, 0)), Gravity()],
                      linearisation_point=(h0, 0, 0))

    def mtrap(drive):
        with warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter('always', LevisimWarning)
            result = MultiTrap(beads=[magnet], tweezers=[None], Cartesian_axes_per_trap=1,
                               trap_kwargs=[dict(levitation, cavity_drive_tweezer=drive)])
        return result, [str(w.message) for w in caught]

    dark, messages = mtrap(Tweezer(Power=0))
    assert dark.dimensions['x1'].Ω == pytest.approx(np.sqrt(4 * g / h0), rel=1e-12)
    assert dark.dimensions['x1'].G == 0
    assert dark.traps[0].photon_recoil_heating_rates == {'x': 0, 'y': 0, 'z': 0}
    assert len(messages) == 1
    for axis in ('y1', 'z1'):
        assert f'{axis}: the static forces at the trap centre do not hold the particle' in messages[0]

    _, messages = mtrap(Tweezer(Power=1*mW, θ=90*degrees))
    assert sum('linearisation_point' in message for message in messages) == 1


@pytest.mark.skipif(not numba_available(), reason='needs numba')
def test_compiled_drift_with_envelope_interactions_and_elements_matches_numpy():
    """The envelope terms in the compiled kernel together with its pair forces and force elements"""
    from levisim.simulation.backends.numba_nonlinear import _term_drift
    beads = [Bead(r=60.1*nm, Φ=0.7, charge=10), Bead(r=60.2*nm, Φ=1.1, charge=-10)]
    mtrap = MultiTrap(num_traps=2, Cartesian_axes_per_trap=3, beads=beads, ω_range=ω_RANGE, interactions=[Coulomb()],
                      trap_positions=[(0, 0, 0), (0, 4*μm, 0)], φn_dict={2: 40*degrees},
                      cavity_kwargs=DEFAULT_cavity_kwargs, gas_kwargs=DEFAULT_gas_kwargs)
    model = NonlinearCavityModel(mtrap, interactions=mtrap.interactions)
    assert model.cavity_waist == mtrap.cavity.waist and model.compilable
    rng = np.random.default_rng(5)
    U = model.u_eq + rng.normal(scale=500.0, size=model.n)
    terms = ('elements', 'coherent_scattering', 'cavity', 'interactions')
    reference = model.term_drift(U[None], terms)[0]
    compiled = np.zeros(model.n)
    _term_drift(np.ascontiguousarray(U), np.ascontiguousarray(model.parameters), np.array([True] * 4),
                model.compiled_extra_arguments(), compiled)
    np.testing.assert_allclose(compiled, reference, rtol=1e-11, atol=1e-11 * np.abs(reference).max())


def test_floquet_paul_frequencies_fold_in_the_corrected_static_hessian():
    """A hybrid Paul trap off the node: its exact (Floquet) frequencies include the static cavity Hessian
    with the phases, the envelope and Re α_eff; measured frequencies (decision 8) bypass both"""
    from levisim.core.units import Hz, mbar, mm
    from levisim.physics.fields import PaulTrap
    from levisim.physics.trap import Trap
    from levisim.physics.tweezer import Tweezer
    bead = Bead(charge=2000, Φ=π/4)
    tweezer = Tweezer(Power=4e-3, θ=45*degrees)   # (θ = 0 scatters nothing into the cavity)
    f_rf = 300e3
    V = 0.2 * bead.m * (1*mm)**2 * (f_rf*Hz)**2 / (4 * bead.q)
    paul = PaulTrap.ring(V, f_rf*Hz, r0=1*mm, axis='x')
    common = dict(tweezers=[tweezer], beads=[bead], Cartesian_axes_per_trap=3, gas_kwargs={'P': 1e-9*mbar},
                  cavity_kwargs=DEFAULT_cavity_kwargs)
    mt = MultiTrap(trap_kwargs=[{'extra_fields': [paul], 'Γ_fbx': 0.0, 'Γ_fby': 0.0}], **common)
    trap = mt.traps[0]
    assert mt.floquet_paul_traps == {1}
    K = cs.static_cavity_hessian(trap, mt.cavity.E0, mt.static_bead_frame_amplitudes[1], cavity_waist=mt.cavity.waist)
    np.testing.assert_array_equal(mt.static_cavity_hessians[1], K)
    assert np.abs(np.diag(K)).max() > 0
    K_tw = np.diag(Trap(tweezer=tweezer, bead=bead).stiffness_tensor)
    exact = paul.secular_frequencies(bead, 'exact', extra_stiffness=K_tw + np.diag(K))
    for j, axis in enumerate('xyz'):
        assert mt.dimensions[f'{axis}1'].Ω == pytest.approx(exact[j], rel=1e-10)
    # without the envelope the a_j and so the frequencies change (by the envelope's ~1e-5 of K)
    plane = MultiTrap(trap_kwargs=[{'extra_fields': [paul], 'Γ_fbx': 0.0, 'Γ_fby': 0.0}], cavity_envelope=False, **common)
    assert plane.dimensions['z1'].Ω != mt.dimensions['z1'].Ω
    # measured frequencies: neither the Floquet frequencies nor any static shift
    Ω = {'x': 2*π*20e3, 'y': 2*π*25e3, 'z': 2*π*8e3}
    measured = MultiTrap(trap_kwargs=[{'extra_fields': [paul], 'override_Ω_dict': Ω}], **common)
    assert measured.floquet_paul_traps == set()
    assert [measured.dimensions[f'{axis}1'].Ω for axis in 'xyz'] == [Ω[axis] for axis in 'xyz']
    # the rf force is time-dependent: no static equilibrium to linearise at
    with pytest.raises(NotImplementedError, match='PaulTrap'):
        MultiTrap.from_nonlinear_equilibrium(trap_kwargs=[{'extra_fields': [paul]}], **common)
