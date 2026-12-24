"""
Static magnetic fields and diamagnetic levitation: field sources (Maxwell identities, exact formulas),
MagneticTrap (levitation condition, stiffness, frequencies, equilibrium, torque), EddyCurrentDamping
and the time-domain simulation
"""
import re
import warnings

import numpy as np
import pytest
from scipy.integrate import quad
from scipy.signal import welch

from levisim.core.constants import g as g_earth
from levisim.core.constants import μ0
from levisim.core.units import Hz, mbar
from levisim.core.warnings import LevisimWarning
from levisim.physics import Sphere, Trap, Tweezer
from levisim.physics.fields import (
    CallableField,
    CoilPair,
    CuboidMagnet,
    CurrentLoop,
    EddyCurrentDamping,
    FieldSum,
    Gravity,
    LocalFieldExpansion,
    MagneticTrap,
    MultipoleField,
    effective_susceptibility,
    real_solid_harmonic,
)
from levisim.physics.fields.magnetic import demagnetising_factors_of
from levisim.physics.gas import Gas
from levisim.physics.material import Material
from levisim.physics.materials import (
    BISMUTH,
    DIAMOND,
    FUSED_SILICA,
    GOLD,
    LEVISIM_DEFAULT_SILICA,
    NDFEB,
    PYROLYTIC_GRAPHITE,
    SILICON,
    VATERITE,
)
from levisim.physics.particle import axis_angle_quaternion
from levisim.physics.shapes import Dumbbell, Ellipsoid, Spheroid
from levisim.simulation import FreeSpaceSimulation
from levisim.simulation.backends import resolve_backend
from levisim.simulation.rigid_body import RigidBodySimulation

RNG = np.random.default_rng(12)


def _rotation(axis, angle):
    axis = np.asarray(axis, float) / np.linalg.norm(axis)
    K = np.array([[0, -axis[2], axis[1]], [axis[2], 0, -axis[0]], [-axis[1], axis[0], 0]])
    return np.eye(3) + np.sin(angle) * K + (1 - np.cos(angle)) * K @ K


def _biot_savart_loop(r, loop, n=20000):
    t = np.linspace(0, 2 * np.pi, n, endpoint=False)
    R = loop.rotation if loop.rotation is not None else np.eye(3)
    points = (np.stack([np.cos(t), np.sin(t), 0 * t], -1) * loop.radius) @ R.T + loop.centre
    dl = (np.stack([-np.sin(t), np.cos(t), 0 * t], -1) * loop.radius * 2 * np.pi / n) @ R.T
    d = r - points
    return μ0 * loop.current / (4 * np.pi) * np.sum(np.cross(dl, d) / np.linalg.norm(d, axis=1)[:, None]**3, 0)


def _dipole_field(m):
    def B(r):
        r = np.asarray(r, float)
        rn = np.linalg.norm(r, axis=-1, keepdims=True)
        n = r / rn
        return μ0 / (4 * np.pi) * (3 * n * np.sum(n * m, axis=-1, keepdims=True) - m) / rn**3
    return B


SOURCES = {
    'loop': (CurrentLoop(2e-3, 1.5, centre=(1e-4, -2e-4, 3e-4), axis=(1, 2, 2)), 1e-3),
    'coil_pair': (CoilPair.anti_helmholtz(5e-3, 10.0, axis=(0, 1, 0)), 2e-3),
    'cuboid': (CuboidMagnet((1e-3, 2e-3, 0.5e-3), magnetisation=(3e5, -2e5, 8e5), centre=(0, 0, -2e-3),
                            rotation=_rotation((1, 1, 0), 0.4)), 1e-3),
    'multipole': (MultipoleField({(2, -2): -0.8, (3, 1): 0.007, (4, -4): 0.22, (2, 0): 0.1}, r0=75e-6), 3e-5),
    'axisymmetric': (LocalFieldExpansion.axisymmetric(1.0, -30.0, 400.0, axis=(0, 1, 1)), 1e-3),
    'callable': (CallableField(_dipole_field(np.array([0.0, 0.0, 1e-3])), length_scale=1e-3, centre=(0, 0, -3e-3)), 1e-3),
}


####################################################################################################
# Field identities
# --------------------------------------------------------------------------------------------------
@pytest.mark.parametrize('name', sorted(SOURCES))
def test_field_is_divergence_and_curl_free(name):
    source, scale = SOURCES[name]
    points = RNG.normal(scale=scale, size=(6, 3))
    J = source.gradB(points)
    norm = np.linalg.norm(J, axis=(-2, -1))
    assert np.all(np.abs(source.divergence(points)) <= 1e-8 * norm)
    assert np.all(np.linalg.norm(source.curl(points), axis=-1) <= 1e-8 * norm)
    # hessB is symmetric in its derivative indices and each component is harmonic (∇²B_i = 0)
    H = source.hessB(points)
    h = np.max(np.abs(H))
    assert np.max(np.abs(H - np.swapaxes(H, -1, -2))) <= 1e-6 * h
    assert np.max(np.abs(np.einsum('...ijj->...i', H))) <= 1e-6 * h


@pytest.mark.parametrize('name', sorted(SOURCES))
def test_derivatives_match_differences_of_the_field(name):
    source, scale = SOURCES[name]
    r = RNG.normal(scale=scale, size=3)
    h = 1e-4 * source.length_scale
    J_fd = np.stack([(source.B(r + h * e) - source.B(r - h * e)) / (2 * h) for e in np.eye(3)], axis=-1)
    np.testing.assert_allclose(source.gradB(r), J_fd, atol=1e-6 * np.abs(J_fd).max())
    H_fd = np.stack([(source.gradB(r + h * e) - source.gradB(r - h * e)) / (2 * h) for e in np.eye(3)], axis=-1)
    np.testing.assert_allclose(source.hessB(r), H_fd, atol=1e-5 * np.abs(H_fd).max())


def test_vectorised_and_pointwise_evaluation_agree():
    for source, scale in SOURCES.values():
        points = RNG.normal(scale=scale, size=(2, 3, 3))
        B = source.B(points)
        assert B.shape == (2, 3, 3) and source.gradB(points).shape == (2, 3, 3, 3)
        # round-off is relative to the field's magnitude, not to each (possibly near-zero) component
        B_point = source.B(points[1, 2])
        np.testing.assert_allclose(B[1, 2], B_point, rtol=0, atol=1e-12 * np.linalg.norm(B_point))


def test_current_loop_matches_biot_savart_and_on_axis_formula():
    loop = SOURCES['loop'][0]
    for r in (np.array([1e-3, 2e-4, -5e-4]), np.array([3e-3, -1e-3, 2e-3]), loop.centre + 1e-9 * loop.axis + 1e-8):
        exact = _biot_savart_loop(r, loop)
        np.testing.assert_allclose(loop.B(r), exact, atol=1e-12 * np.linalg.norm(exact))
    s = np.array([-3e-3, 0.0, 1e-3, 5e-3])
    np.testing.assert_allclose(
        loop.B(loop.centre + s[:, None] * loop.axis) @ loop.axis, loop.on_axis_field(s), rtol=1e-13
    )
    np.testing.assert_allclose(loop.on_axis_field(0.0), μ0 * 1.5 / (2 * 2e-3), rtol=1e-15)


def test_current_loop_near_axis_series_is_continuous():
    # the on-axis series (ρ < 1e-3 a) and the elliptic-integral form on either side of the switch both
    # agree with direct Biot-Savart quadrature
    loop = CurrentLoop(1e-2, 2.0)
    for z in (0.0, 3e-3):
        for ρ in (0.9999e-5, 1.0001e-5):
            r = np.array([ρ, 0.0, z])
            exact = _biot_savart_loop(r, loop)
            np.testing.assert_allclose(loop.B(r)[2], exact[2], rtol=1e-11)
            np.testing.assert_allclose(loop.B(r)[0], exact[0], rtol=1e-9, atol=1e-11 * abs(exact[2]))


def _dipole_derivatives(r, m):
    """B, ∂B_i/∂r_j and ∂²B_i/∂r_j∂r_k of a point dipole m at the origin (closed form)"""
    d = np.linalg.norm(r)
    n, δ, mn = r / d, np.eye(3), m @ r / d
    nn = np.outer(n, n)

    def symmetric(a, T):
        return np.einsum('i,jk->ijk', a, T) + np.einsum('j,ik->ijk', a, T) + np.einsum('k,ij->ijk', a, T)

    c = μ0 / (4 * np.pi)
    B = c / d**3 * (3 * mn * n - m)
    J = 3 * c / d**4 * (np.outer(m, n) + np.outer(n, m) + mn * δ - 5 * mn * nn)
    H = 3 * c / d**5 * (symmetric(m, δ - 5 * nn) - 5 * mn * symmetric(n, δ) + 35 * mn * np.einsum('i,jk->ijk', n, nn))
    return B, J, H


@pytest.mark.parametrize('source, moment, distance', [
    (CurrentLoop(1e-4, 2.0, axis=(1, 2, 2)), 2.0 * np.pi * 1e-8 * np.array([1, 2, 2]) / 3, 0.1),
    (CuboidMagnet((1e-3, 1e-3, 1e-3), magnetisation=(2e5, -3e5, 8e5)), 1e-9 * np.array([2e5, -3e5, 8e5]), 0.6),
], ids=['1000 loop radii', '600 block sides'])
def test_derivatives_far_from_a_source_are_those_of_its_dipole(source, moment, distance):
    # the difference steps have to follow the distance here: over steps of the source's own size the
    # second derivatives drown in the rounding error of the field
    r = distance * np.array([0.36, -0.48, 0.8])
    for value, exact in zip((source.B(r), source.gradB(r), source.hessB(r)), _dipole_derivatives(r, moment)):
        np.testing.assert_allclose(value, exact, rtol=0, atol=1e-4 * np.abs(exact).max())


def test_anti_helmholtz_pair_gradient_and_zero():
    a, I = 5e-3, 10.0
    pair = CoilPair(a, I, 4e-3)
    np.testing.assert_allclose(pair.B(np.zeros(3)), 0.0, atol=1e-18)
    expected = 3 * μ0 * I * a**2 * 2e-3 / (a**2 + 4e-6)**2.5
    np.testing.assert_allclose(pair.gradB(np.zeros(3))[2, 2], expected, rtol=1e-9)
    # the radial gradients are -½ the axial one (∇·B = 0)
    np.testing.assert_allclose(np.diag(pair.gradB(np.zeros(3))), [-expected / 2, -expected / 2, expected], rtol=1e-9)
    h = CoilPair.helmholtz(a, I)
    np.testing.assert_allclose(h.hessB(np.zeros(3))[2, 2, 2], 0.0, atol=1e-6 * μ0 * I / a**3)


def test_cuboid_on_axis_closed_form_and_dipole_far_field():
    a, b, c, Br = 1e-3, 2e-3, 3e-3, 1.2
    block = CuboidMagnet((2 * a, 2 * b, 2 * c), remanence=Br)

    def on_axis(z):
        f = lambda t: np.arctan(a * b / (t * np.sqrt(a * a + b * b + t * t)))
        return Br / np.pi * (f(z - c) - f(z + c))

    for z in (3.5e-3, 5e-3, 2e-2):
        np.testing.assert_allclose(block.B(np.array([0, 0, z])), [0, 0, on_axis(z)], rtol=1e-13, atol=1e-16)
    r = np.array([0.3, 0.2, -0.4])
    m = block.magnetic_moment
    n = r / np.linalg.norm(r)
    dipole = μ0 / (4 * np.pi) * (3 * n * (m @ n) - m) / np.linalg.norm(r)**3
    np.testing.assert_allclose(block.B(r), dipole, rtol=1e-4)
    # inside, B = μ0 (H + M): the normal component is continuous through the top face
    np.testing.assert_allclose(block.B(np.array([0, 0, c - 1e-9]))[2], block.B(np.array([0, 0, c + 1e-9]))[2], rtol=1e-5)


def test_cuboid_components_by_superposition():
    M = np.array([2e5, -1e5, 5e5])
    whole = CuboidMagnet((1e-3, 2e-3, 3e-3), magnetisation=M)
    parts = FieldSum([CuboidMagnet((1e-3, 2e-3, 3e-3), magnetisation=M * e) for e in np.eye(3)])
    r = np.array([1.1e-3, -0.4e-3, 2.2e-3])
    np.testing.assert_allclose(whole.B(r), parts.B(r), rtol=1e-13)
    # rotating the block by a quarter turn about z maps M_x onto M_y
    turned = CuboidMagnet((2e-3, 1e-3, 3e-3), magnetisation=(2e5, 0, 0), rotation=_rotation((0, 0, 1), np.pi / 2))
    upright = CuboidMagnet((1e-3, 2e-3, 3e-3), magnetisation=(0, 2e5, 0))
    np.testing.assert_allclose(turned.B(r), upright.B(r), rtol=1e-12, atol=1e-18)


@pytest.mark.parametrize('l', range(1, 6))
def test_real_solid_harmonics_are_harmonic_and_normalised(l):
    for m in range(-l, l + 1):
        p = real_solid_harmonic(l, m)
        laplacian = p.derivative(0).derivative(0) + p.derivative(1).derivative(1) + p.derivative(2).derivative(2)
        assert all(abs(c) < 1e-12 for c in laplacian.terms.values())
        # normalised on the unit sphere: Gauss-Legendre in cos θ and the trapezoid rule in φ are exact
        # for these polynomials
        c, w = np.polynomial.legendre.leggauss(12)
        φ = np.linspace(0, 2 * np.pi, 24, endpoint=False)
        C, Φ = np.meshgrid(c, φ, indexing='ij')
        S = np.sqrt(1 - C**2)
        u = np.stack([S * np.cos(Φ), S * np.sin(Φ), C], -1)
        integral = np.sum(w[:, None] * p(u)**2) * 2 * np.pi / len(φ)
        np.testing.assert_allclose(integral, 1.0, rtol=1e-12)


def test_solid_harmonics_match_the_tabulated_forms():
    # the forms written out in Hsu et al., Sci. Rep. 6, 30125 (2016), Eq. (1)-(3)
    u = RNG.normal(size=(5, 3))
    x, y, z = u.T
    np.testing.assert_allclose(real_solid_harmonic(2, -2)(u), 0.5 * np.sqrt(15 / np.pi) * x * y, rtol=1e-14)
    np.testing.assert_allclose(
        real_solid_harmonic(3, 1)(u), 0.25 * np.sqrt(21 / (2 * np.pi)) * x * (4 * z**2 - x**2 - y**2), rtol=1e-13
    )
    np.testing.assert_allclose(
        real_solid_harmonic(4, -4)(u), 0.75 * np.sqrt(35 / np.pi) * x * y * (x**2 - y**2), rtol=1e-13
    )


def test_multipole_field_is_minus_the_gradient_of_its_potential_in_the_frame_of_the_source():
    # μ0 Φ = a_10 √(3/4π) z + a_2-2 √(15/4π) x y/(2 r0) with x, y, z along the turned axes, from the centre
    a_10, a_22, r0 = 0.4, -0.3, 75e-6
    R, centre = _rotation((1, 1, 0), 0.4), np.array([20e-6, 0, -10e-6])
    source = MultipoleField({(1, 0): a_10, (2, -2): a_22}, r0=r0, centre=centre, rotation=R)
    r = np.array([3e-6, -2e-6, 1e-6])
    x, y, _ = R.T @ (r - centre)
    gradient = (a_10 * np.sqrt(3 / (4 * np.pi)) * np.array([0, 0, 1])
                + a_22 * np.sqrt(15 / (4 * np.pi)) / (2 * r0) * np.array([y, x, 0]))
    np.testing.assert_allclose(source.B(r), -R @ gradient, rtol=1e-12)


def test_local_expansion_checks_maxwell():
    with pytest.warns(UserWarning, match='does not satisfy'):
        LocalFieldExpansion(gradient=np.diag([1.0, 1.0, 1.0]))
    with warnings.catch_warnings():
        warnings.simplefilter('error')
        expansion = LocalFieldExpansion.axisymmetric(0.5, 20.0, -300.0, axis=(1, 0, 0))
    assert max(expansion.maxwell_residuals().values()) < 1e-14
    s = np.linspace(-1e-3, 1e-3, 5)
    np.testing.assert_allclose(expansion.B(s[:, None] * [1, 0, 0])[:, 0], 0.5 + 20 * s - 150 * s**2, rtol=1e-14)


_POSE = dict(centre=(1e-3, 0.0, 2e-4), rotation=_rotation((1, 2, -1), 0.7))
ASSIGNMENTS = {
    CurrentLoop: (dict(radius=2e-3, current=10.0),
                  dict(radius=3e-3, current=-4.0, centre=_POSE['centre'], axis=(3, 1, -2))),
    CoilPair: (dict(radius=2e-3, current=10.0, separation=2e-3, axis=(0, 1, 2)),
               dict(radius=3e-3, current=30.0, separation=1.2e-3, anti=False, centre=_POSE['centre'], axis=(3, 1, -2))),
    LocalFieldExpansion: (dict(B0=(0.1, 0.2, 0.3), gradient=np.diag([100.0, 50.0, -150.0])),
                          dict(B0=(0.3, -0.1, 0.0), gradient=np.diag([-40.0, 50.0, -10.0]),
                               curvature=LocalFieldExpansion.axisymmetric(0, 0, 4e4, axis=(1, 2, 0)).curvature,
                               centre=_POSE['centre'])),
    MultipoleField: (dict(coefficients={(2, 0): 0.1, (3, 1): 0.02}, r0=1e-3),
                     dict(coefficients={(2, -1): 0.3}, r0=2e-3, **_POSE)),
    CuboidMagnet: (dict(dimensions=(1e-3, 2e-3, 1e-3), magnetisation=(0, 0, 1e6)),
                   dict(dimensions=(2e-3, 1e-3, 1e-3), magnetisation=(4e5, 0, 1e6), **_POSE)),
}


@pytest.mark.parametrize('kind, name', [(kind, name) for kind, (_, changes) in ASSIGNMENTS.items() for name in changes],
                         ids=lambda value: getattr(value, '__name__', value))
def test_a_source_with_an_assigned_parameter_is_the_source_made_with_it(kind, name):
    arguments, changes = ASSIGNMENTS[kind]
    r = np.array([0.7e-3, -2.4e-3, 1.5e-3])
    source, made = kind(**arguments), kind(**{**arguments, name: changes[name]})
    assert np.abs(source.B(r) - made.B(r)).max() > 0.01 * np.abs(source.B(r)).max()
    setattr(source, name, changes[name])
    for quantity in ('B', 'gradB', 'hessB'):
        np.testing.assert_array_equal(getattr(source, quantity)(r), getattr(made, quantity)(r))
    assert repr(source) == repr(made)


def test_a_trap_follows_the_current_of_its_coils():
    # at the field zero of a coil pair Ω_z = √(|χ_eff|/(μ0 ρ)) dB_z/dz, dB_z/dz = 3 μ0 I a² (d/2)/(a² + d²/4)^{5/2}
    a, d, χ = 2e-3, 3e-3, -170e-6
    coils = CoilPair(a, 10.0, d)
    trap = Trap(fields=[MagneticTrap(coils)], particle=Sphere(r=5e-6, material=BISMUTH))
    for current in (10.0, 30.0):
        coils.current = current
        gradient = 3 * μ0 * current * a**2 * (d / 2) / (a**2 + d**2 / 4)**2.5
        assert trap.Ωz == pytest.approx(np.sqrt(-χ / (1 + χ / 3) / (μ0 * BISMUTH.ρ)) * gradient, rel=1e-8, abs=0)


def test_a_refused_parameter_leaves_the_source_as_it_was():
    pair = CoilPair(2e-3, 10.0, 3e-3, axis=(0, 1, 2))
    field = MultipoleField({(2, 0): 0.1}, r0=1e-3)
    r = np.array([0.7e-3, -2.4e-3, 1.5e-3])
    B = pair.B(r), field.B(r)
    with pytest.raises(ValueError, match='radius must be positive'):
        pair.radius = -1e-3
    with pytest.raises(ValueError, match='centre must be a position'):
        pair.centre = (0.0, 1.0)
    with pytest.raises(ValueError, match='l must be ≥ 1'):
        field.coefficients = {(0, 0): 1.0}
    with pytest.raises(ValueError, match='read-only'):  # an edit that the prepared field would miss
        pair.centre[2] = 1e-3
    assert pair.radius == 2e-3 and field.coefficients == {(2, 0): 0.1}
    np.testing.assert_array_equal((pair.B(r), field.B(r)), B)
    # the parts of a sum hold their own positions
    total = pair + CurrentLoop(1e-3, 2.0)
    for source, name in ((total, 'centre'), (total, 'rotation'), (pair, 'rotation')):
        with pytest.raises(AttributeError, match='assign them to its sources'):
            setattr(source, name, _POSE[name])


def test_a_source_keeps_its_own_copy_of_an_array():
    position = np.zeros(3)
    loops = []
    for _ in range(3):
        loops.append(CurrentLoop(1e-3, 1.0, centre=position))
        position[0] += 5e-3
    np.testing.assert_array_equal([loop.centre[0] for loop in loops], [0.0, 5e-3, 1e-2])


def test_an_assigned_expansion_is_checked_like_a_new_one():
    field = LocalFieldExpansion(gradient=np.diag([1.0, 1.0, -2.0]))
    with pytest.warns(UserWarning, match='does not satisfy') as record:
        field.gradient = np.diag([1.0, 1.0, 1.0])
    with pytest.warns(UserWarning, match='does not satisfy') as made:
        LocalFieldExpansion(gradient=np.diag([1.0, 1.0, 1.0]))
    assert record[0].filename == made[0].filename == __file__
    unchecked = LocalFieldExpansion(check=False)
    with warnings.catch_warnings():
        warnings.simplefilter('error')
        unchecked.gradient = np.diag([1.0, 1.0, 1.0])


####################################################################################################
# MagneticTrap: levitation condition, stiffness, frequencies
# --------------------------------------------------------------------------------------------------
def test_effective_susceptibility_of_a_sphere():
    χ = -170e-6
    np.testing.assert_allclose(effective_susceptibility(χ, [1 / 3] * 3), χ / (1 + χ / 3) * np.eye(3), rtol=1e-15)
    element = MagneticTrap(LocalFieldExpansion(B0=(0, 0, 1)))
    np.testing.assert_allclose(element.susceptibility(Sphere(r=1e-6, material=BISMUTH)), χ / (1 + χ / 3) * np.eye(3))
    bare = MagneticTrap(LocalFieldExpansion(B0=(0, 0, 1)), shape_correction=False)
    np.testing.assert_array_equal(bare.susceptibility(Sphere(r=1e-6, material=BISMUTH)), χ * np.eye(3))


def test_effective_susceptibility_of_a_superconducting_spheroid():
    # 2:1 prolate, long axis along z: N_z = (1 - e²)/e² (artanh(e)/e - 1) = 0.1736 (Osborn 1945), N_x + N_y + N_z = 1
    e = np.sqrt(3) / 2
    N_z = (1 - e**2) / e**2 * (np.arctanh(e) / e - 1)
    N = np.array([(1 - N_z) / 2, (1 - N_z) / 2, N_z])
    rod = Spheroid(100e-9, 50e-9, material=BISMUTH.replace(name='superconductor', χ_m=-1.0))
    assert rod.inertia_tensor[2, 2] < rod.inertia_tensor[0, 0]
    np.testing.assert_allclose(demagnetising_factors_of(rod), N, rtol=1e-9)
    np.testing.assert_allclose(np.diag(MagneticTrap(_quadrupole()).susceptibility(rod)), -1 / (1 - N), rtol=1e-9)


@pytest.mark.parametrize('material, χ', [(BISMUTH, -170e-6), (FUSED_SILICA, -11.28e-6)])
def test_levitation_condition_isotropic(material, χ):
    particle = Sphere(r=2e-6, material=material)
    bare = MagneticTrap(LocalFieldExpansion(B0=(0, 0, 1)), shape_correction=False)
    np.testing.assert_allclose(bare.required_B_gradB(particle), μ0 * material.ρ * g_earth / abs(χ), rtol=1e-15)
    corrected = MagneticTrap(LocalFieldExpansion(B0=(0, 0, 1)))
    np.testing.assert_allclose(
        corrected.required_B_gradB(particle), μ0 * material.ρ * g_earth / abs(χ / (1 + χ / 3)), rtol=1e-14
    )


@pytest.mark.parametrize('χ', [BISMUTH.χ_m, 1e-3])
def test_the_field_falls_upwards_to_lift_a_diamagnet_and_rises_to_lift_a_paramagnet(χ):
    particle = Sphere(r=5e-6, material=BISMUTH.replace(χ_m=χ))
    need = MagneticTrap(LocalFieldExpansion(B0=(0, 0, 1))).required_B_gradB(particle)
    assert need > 0                                       # a magnitude
    G = np.sign(χ) * need / 2.0                           # ∂B/∂z in a field of 2 T along z
    element = MagneticTrap(LocalFieldExpansion(B0=(0, 0, 2.0), gradient=np.diag([-G / 2, -G / 2, G])))
    trap = Trap(fields=[element, Gravity(direction=(0, 0, -1))], particle=particle)
    np.testing.assert_allclose(element.force(np.zeros(3), 0.0, particle)[2], particle.m * g_earth, rtol=1e-12)
    if χ < 0:                                             # the vertical balance is stable
        report = trap.magnetic_trap_report(trap_depth_method='rays')
        np.testing.assert_allclose(report['B_gradB'], need, rtol=1e-12)
        assert f'sign(χ)·B∂B/∂h = {need:.5g} T²/m' in trap.magnetic_trap_report_str(trap_depth_method='rays')


def test_levitation_condition_matches_houlton_table_for_silica():
    # Houlton et al., Rev. Sci. Instrum. 89, 125107 (2018), Table 1: SiO2, ρ = 2200 kg/m³, χ = -11.28e-6,
    # levitation (B∇B)_z = 2400 T²/m (quoted to 2 significant figures)
    particle = Sphere(r=1e-6, material=FUSED_SILICA.replace(ρ=2200.0))
    value = MagneticTrap(LocalFieldExpansion(B0=(0, 0, 1)), shape_correction=False).required_B_gradB(particle)
    assert abs(value / 2400 - 1) < 5e-3


def test_levitation_condition_pyrolytic_graphite_depends_on_field_direction():
    particle = Sphere(r=5e-6, material=PYROLYTIC_GRAPHITE)  # body c axis along lab z
    element = MagneticTrap(LocalFieldExpansion(B0=(0, 0, 1)), shape_correction=False)
    with pytest.raises(ValueError, match='anisotropic'):
        element.required_B_gradB(particle)
    ρ = PYROLYTIC_GRAPHITE.ρ
    np.testing.assert_allclose(element.required_B_gradB(particle, field_direction=(0, 0, 1)), μ0 * ρ * g_earth / 450e-6)
    np.testing.assert_allclose(element.required_B_gradB(particle, field_direction=(1, 0, 0)), μ0 * ρ * g_earth / 85e-6)
    # turned by 90° about x, the c axis lies along lab y
    particle.orientation = axis_angle_quaternion((1, 0, 0), np.pi / 2)
    np.testing.assert_allclose(
        element.required_B_gradB(particle, field_direction=(0, 1, 0)), μ0 * ρ * g_earth / 450e-6, rtol=1e-12
    )


def _quadrupole(G0=1e5, ratios=(1.0, 0.5, -1.5), centre=(0, 0, 0)):
    return LocalFieldExpansion(gradient=G0 * np.diag(ratios), centre=centre)


@pytest.mark.filterwarnings('ignore:invalid value encountered in sqrt:RuntimeWarning')
def test_frequencies_in_a_pure_quadratic_field():
    particle = Sphere(r=1e-6, material=BISMUTH)
    χ = MagneticTrap(_quadrupole()).susceptibility(particle)[0, 0]
    trap = Trap(fields=[MagneticTrap(_quadrupole())], particle=particle)
    expected_K = -χ * particle.V / μ0 * (1e5)**2 * np.diag([1.0, 0.25, 2.25])
    np.testing.assert_allclose(trap.stiffness_tensor, expected_K, rtol=1e-14)
    Ω = np.sqrt(abs(χ) / (μ0 * BISMUTH.ρ)) * 1e5 * np.array([1.0, 0.5, 1.5])
    np.testing.assert_allclose([trap.Ωx, trap.Ωy, trap.Ωz], Ω, rtol=1e-14)
    # independent of the particle size
    small = Trap(fields=[MagneticTrap(_quadrupole())], particle=Sphere(r=50e-9, material=BISMUTH))
    np.testing.assert_allclose([small.Ωx, small.Ωy, small.Ωz], Ω, rtol=1e-12)
    # a paramagnet is expelled from the field minimum
    para = Trap(fields=[MagneticTrap(_quadrupole())], particle=Sphere(r=1e-6, material=BISMUTH.replace(χ_m=1e-4)))
    assert np.all(np.diag(para.stiffness_tensor) < 0)


def test_force_is_minus_gradient_of_potential_and_stiffness_its_derivative():
    for particle in (Sphere(r=1e-6, material=BISMUTH), Spheroid(1e-6, 2.0, material=PYROLYTIC_GRAPHITE)):
        particle.orientation = axis_angle_quaternion((1, 1, 0), 0.3)
        element = MagneticTrap(CoilPair(3e-3, 50.0, 2.5e-3))
        r = np.array([2e-4, -1e-4, 3e-4])
        h = 1e-7
        grad_U = np.array([(element.potential(r + h * e, particle) - element.potential(r - h * e, particle)) / (2 * h)
                           for e in np.eye(3)])
        F = element.force(r, 0.0, particle)
        np.testing.assert_allclose(F, -grad_U, rtol=1e-6, atol=1e-8 * np.abs(F).max())
        K_fd = -np.stack([(element.force(r + h * e, 0, particle) - element.force(r - h * e, 0, particle)) / (2 * h)
                          for e in np.eye(3)], axis=-1)
        np.testing.assert_allclose(element.stiffness(r, particle), K_fd, rtol=1e-5, atol=1e-6 * np.abs(K_fd).max())


def test_the_force_follows_every_change_of_the_particle():
    # exchanging two semi-axes keeps volume, material and orientation but not the demagnetising factors
    # N_i = (abc/2) ∫_0^∞ ds / ((s + a_i²) √((s + a²)(s + b²)(s + c²)))
    particle = Ellipsoid(1e-6, 2e-6, 4e-6, material=Material('strong', ρ=5000.0, χ_m=2.0))
    field = LocalFieldExpansion((0.3, 0.1, 0.05), [[100.0, 30.0, 0.0], [30.0, -60.0, 10.0], [0.0, 10.0, -40.0]])
    trap = MagneticTrap(field)
    before = trap.force((0, 0, 0), 0.0, particle)
    particle.a, particle.b = 2e-6, 1e-6
    axes = np.array([2.0, 1.0, 4.0])
    N = [quad(lambda s: 4 / ((s + a**2) * np.sqrt(np.prod(s + axes**2))), 0, np.inf, epsabs=0, epsrel=1e-10)[0]
         for a in axes]
    V = 4 / 3 * np.pi * 8e-18
    expected = V / μ0 * field.gradient.T @ (2.0 / (1 + 2.0 * np.array(N)) * field.B0)
    np.testing.assert_allclose(trap.force((0, 0, 0), 0.0, particle), expected, rtol=1e-8, atol=0)
    assert not np.allclose(before, expected, rtol=0.1, atol=0)


def test_trap_says_that_a_particle_without_susceptibility_feels_no_magnetic_force():
    source = _quadrupole()
    with pytest.warns(LevisimWarning, match=r"material 'glue' has no magnetic susceptibility \(χ_m = 0\)") as record:
        trap = Trap(fields=[MagneticTrap(source)], particle=Sphere(r=1e-6, material=Material('glue', ρ=1200.0)))
    assert record[0].filename == __file__
    np.testing.assert_array_equal(trap.fields[0].force((1e-6, 0, 0), 0.0, trap.bead), np.zeros(3))
    with warnings.catch_warnings():
        warnings.simplefilter('error', LevisimWarning)
        Trap(fields=[MagneticTrap(source)], particle=Sphere(r=1e-6, material=Material('glue', ρ=1200.0, χ_m=-1e-5)))


def test_torque_on_induced_moment():
    element = MagneticTrap(LocalFieldExpansion.axisymmetric(1.0, 10.0, 0.0))
    sphere = Sphere(r=1e-6, material=BISMUTH)
    np.testing.assert_allclose(element.torque((1e-4, 0, 0), 0, sphere), 0.0, atol=1e-30)
    flake = Sphere(r=1e-6, material=PYROLYTIC_GRAPHITE, orientation=axis_angle_quaternion((1, 0, 0), 0.4))
    τ = element.torque(np.zeros(3), 0, flake)
    m = element.magnetic_moment(np.zeros(3), flake)
    np.testing.assert_allclose(τ, np.cross(m, [0, 0, 1.0]), rtol=1e-14)
    assert np.linalg.norm(τ) > 0
    # the torque turns the c axis (the most diamagnetic direction) away from the field: τ·x̂ > 0 for a
    # c axis tilted towards -y (rotation +0.4 about x), i.e. it increases the tilt
    assert τ[0] > 0


def test_finite_size_torque_of_a_diamagnetic_rod_is_that_of_the_force_density_on_its_volume():
    """
    A silica rod of 4 × 2 μm that levitates 267 μm below the centre of an elliptic quadrupole, tilted out of the
    trap axes: the torque ∫ r × (χ/μ0) Jᵀ B dV over its volume, which the magnetisation at its centre has not
    """
    source = LocalFieldExpansion(gradient=np.diag([2100.0, -3000.0, 900.0]))
    r0 = np.array([0, -FUSED_SILICA.ρ * g_earth * μ0 / (-FUSED_SILICA.χ_m * 3000.0**2), 0])
    rod = Spheroid(2e-6, 1e-6, material=FUSED_SILICA, orientation=axis_angle_quaternion((0.8, 0.5, 0.33), 0.4))
    # force density on Gauss points of the ellipsoid (exact: B² is a polynomial)
    c, w_c = np.polynomial.legendre.leggauss(6)
    φ = 2 * np.pi * np.arange(8) / 8
    s, C, Φ = np.meshgrid((c + 1) / 2, c, φ, indexing='ij')
    weight = np.einsum('i,j->ij', w_c / 2 * ((c + 1) / 2)**2, w_c)[:, :, None] * 2 * np.pi / 8 * np.ones(8)
    sphere = np.stack([s * np.sqrt(1 - C**2) * np.cos(Φ), s * np.sqrt(1 - C**2) * np.sin(Φ), s * C], axis=-1)
    points = np.einsum('ij,...j->...i', rod.rotation_matrix, sphere * [rod.a, rod.b, rod.c])
    density = FUSED_SILICA.χ_m / μ0 * np.einsum('ji,...j->...i', source.gradB(r0), source.B(r0 + points))
    expected = rod.a * rod.b * rod.c * np.einsum('ijk,ijkl->l', weight, np.cross(points, density))

    fields = [MagneticTrap(source, shape_correction=False), Gravity(direction=(0, -1, 0))]
    trap = Trap(fields=fields, particle=rod, gas=Gas(P=1e-9 * mbar), linearisation_point=r0)
    assert trap.finite_size_torque
    np.testing.assert_allclose(trap.static_torque, expected, rtol=1e-9)
    assert not np.any(Trap(fields=fields, particle=rod, linearisation_point=r0, finite_size_torque=False).static_torque)


def test_a_diamagnetic_rod_librates_about_the_soft_axis_of_its_trap():
    """
    With the axis of the rod along the soft z axis both librations are stable, at 18.1 and 14.9 Hz: the long axis
    turns towards the weaker confinement (the demagnetising torque alone would turn it away, about x)
    """
    source = LocalFieldExpansion(gradient=np.diag([2100.0, -3000.0, 900.0]))
    r0 = np.array([0, -FUSED_SILICA.ρ * g_earth * μ0 / (-FUSED_SILICA.χ_m * 3000.0**2), 0])

    def trap_with(rod):
        return Trap(fields=[MagneticTrap(source), Gravity(direction=(0, -1, 0))], particle=rod,
                    gas=Gas(P=1e-9 * mbar), linearisation_point=r0)

    rod = Spheroid(2e-6, 1e-6, material=FUSED_SILICA)
    trap = trap_with(rod)
    χ, N, B0 = FUSED_SILICA.χ_m, rod.depolarisation_factors, 3000.0 * r0[1]
    k = -rod.V * χ / μ0 * np.array([2100.0, 3000.0, 900.0])**2
    κ_x = (k[1] - k[2]) * (rod.c**2 - rod.a**2) / 5 - rod.V * χ**2 * (N[0] - N[2]) * B0**2 / μ0
    κ_y = (k[0] - k[2]) * (rod.c**2 - rod.a**2) / 5
    np.testing.assert_allclose(np.diag(trap.torque_stiffness_tensor)[:2], [κ_x, κ_y], rtol=1e-4)
    np.testing.assert_allclose([trap.Ωθ['α'] / Hz, trap.Ωθ['β'] / Hz], [18.12, 14.94], rtol=1e-3)
    # the rigid body released at a small tilt passes the axis after a quarter of the period
    Δt = 1e-4
    sim = RigidBodySimulation(
        trap=trap_with(Spheroid(2e-6, 1e-6, material=FUSED_SILICA, orientation=axis_angle_quaternion((1, 0, 0), 0.05))),
        num_samples=round(np.pi / 2 / trap.Ωθ['α'] / Δt) + 1, Δt=Δt, r0=r0, gas_damping=False,
    )
    sim.simulate_dynamics()
    assert abs(sim.angles[-1, 0] + 0.05) < 0.02 * 0.05


def test_the_magnetic_part_of_the_finite_size_torque_does_not_follow_the_tweezer_power():
    rod = Spheroid(2e-6, 1e-6, material=FUSED_SILICA, orientation=axis_angle_quaternion((0.8, 0.5, 0.33), 0.4))
    tweezer = Tweezer(Power=0.01, wx0=5e-6, wy0=6e-6)
    magnetic = MagneticTrap(LocalFieldExpansion(gradient=np.diag([2.1e5, -3e5, 0.9e5])))

    def torque(fields, modulation):
        trap = Trap(fields=fields, particle=rod, gas=Gas(P=1e-9 * mbar))
        sim = RigidBodySimulation(trap=trap, num_samples=2, power_modulation=lambda t, X: modulation)
        return sim.forces_and_torques(0.0, sim.X0)[1]

    optical, static = torque([tweezer], 0.0), torque([magnetic], 0.0)
    assert np.linalg.norm(static) > 0.1 * np.linalg.norm(optical)
    # (body frame: no torque about the axis of the rod but for round-off)
    np.testing.assert_allclose(torque([tweezer, magnetic], 0.5), 1.5 * optical + static, rtol=1e-12,
                               atol=1e-12 * np.linalg.norm(optical))


def test_finite_size_torque_of_an_anisotropic_magnet_is_left_out_and_said_so():
    disc = Spheroid(0.5e-6, 5e-6, material=PYROLYTIC_GRAPHITE)
    assert not Trap(fields=[MagneticTrap(_quadrupole())], particle=disc).finite_size_torque
    with pytest.warns(LevisimWarning, match='isotropic susceptibility.*MagneticTrap'):
        Trap(fields=[MagneticTrap(_quadrupole())], particle=disc, finite_size_torque=True)


def test_remanent_particle_is_rejected():
    with pytest.raises(NotImplementedError, match='remanent'):
        MagneticTrap(_quadrupole()).force(np.zeros(3), 0, Sphere(r=1e-6, material=NDFEB))


####################################################################################################
# Equilibrium with gravity and the report
# --------------------------------------------------------------------------------------------------
def _levitating_bismuth(z_eq=0.0):
    """A bismuth sphere in an axisymmetric field along z whose B·dB/dz exactly balances gravity at z_eq"""
    particle = Sphere(r=2e-6, material=BISMUTH)
    element = MagneticTrap(LocalFieldExpansion(B0=(0, 0, 1)))
    need = element.required_B_gradB(particle)
    # [T], [T/m²]: stable when B1² + B0 B2 > 0 (vertical) and B1²/4 - B0 B2/2 > 0 (radial), with
    # B1 ≈ -707 T/m here
    B0, B2 = 1.0, -2e5
    B1 = -need / B0  # |B| decreasing upwards: B ∂B/∂z = -need at the origin
    source = LocalFieldExpansion.axisymmetric(B0, B1, B2, centre=(0, 0, z_eq))
    return particle, Trap(fields=[MagneticTrap(source), Gravity(direction=(0, 0, -1))], particle=particle)


def test_equilibrium_and_report_levitating_bismuth():
    particle, trap = _levitating_bismuth()
    rep = trap.magnetic_trap_report(r_guess=(0, 0, 3e-6), scan_range=1e-4)
    np.testing.assert_allclose(rep['equilibrium'], 0.0, atol=1e-15)
    np.testing.assert_allclose(rep['B_gradB'], rep['required_B_gradB'], rtol=1e-12)
    np.testing.assert_allclose(rep['magnetic_force'], [0, 0, particle.m * g_earth], rtol=1e-12, atol=1e-25)
    assert rep['levitation_margin'] > 1 and rep['stable']
    # stiffness at the equilibrium in closed form: U = -(χV/2μ0)|B|², |B|² to second order
    χ = rep['χ_along_B']
    B0, B1, B2 = 1.0, -MagneticTrap(LocalFieldExpansion(B0=(0, 0, 1))).required_B_gradB(particle), -2e5
    k_z = -χ * particle.V / μ0 * (B1**2 + B0 * B2)
    k_ρ = -χ * particle.V / μ0 * (B1**2 / 4 - B0 * B2 / 2)
    np.testing.assert_allclose(np.diag(rep['stiffness']), [k_ρ, k_ρ, k_z], rtol=1e-12)
    assert rep['trap_depth'] > 0
    assert 'Ω_axes/2π' in trap.magnetic_trap_report_str(r_guess=(0, 0, 3e-6), scan_range=1e-4)


def test_report_takes_the_balance_that_holds_the_particle_and_not_a_nearer_one_that_does_not():
    # the lift also balances the weight at z = -1.677 mm, but grows with height there: vertically unstable
    _, trap = _levitating_bismuth()
    report = trap.magnetic_trap_report(r_guess=(0, 0, -1.2e-3), scan_range=3e-3)
    np.testing.assert_allclose(report['equilibrium'], 0.0, atol=1e-9)
    assert report['stable'] and report['trap_depth'] > 0


def test_report_normal_modes_and_stability_of_a_tilted_quadrupole():
    # B = G R diag(1/2, 1/2, -1) Rᵀ r: |B|² falls to zero at the origin, which holds a diamagnet with
    # Ω = √(|χ_eff|/(μ0 ρ)) G (1/2, 1/2, 1) along the axes of the quadrupole and expels a paramagnet
    G, χ, R = 400.0, 2e-5, _rotation((1, -2, 0.5), 0.9)
    source = LocalFieldExpansion(gradient=G * R @ np.diag([0.5, 0.5, -1.0]) @ R.T)
    diamagnet, paramagnet = (Sphere(r=2e-6, material=Material('ball', ρ=3000.0, χ_m=sign * χ)) for sign in (-1, 1))
    trap = Trap(fields=[MagneticTrap(source)], particle=diamagnet)
    report = trap.magnetic_trap_report(r_guess=(0, 0, 0), scan_range=1e-4)
    Ω = np.sqrt(χ / (1 - χ / 3) / (μ0 * 3000.0)) * G * np.array([0.5, 0.5, 1.0])
    np.testing.assert_allclose(report['Ω_normal_modes'], Ω, rtol=1e-9, atol=0)
    assert abs(report['normal_modes'][:, 2] @ R[:, 2]) == pytest.approx(1, rel=1e-9, abs=0)
    assert report['stable']
    trap = Trap(fields=[MagneticTrap(source)], particle=paramagnet)
    with warnings.catch_warnings():
        warnings.simplefilter('ignore', LevisimWarning)  # a paramagnet has no frequencies here
        assert not trap.magnetic_trap_report(r_guess=(0, 0, 0), scan_range=1e-4)['stable']


def test_report_eddy_damping_for_isotropic_and_anisotropic_conductors():
    particle, trap = _levitating_bismuth()
    rep = trap.magnetic_trap_report(r_guess=(0, 0, 3e-6), scan_range=1e-4)
    source = trap.fields[0].source
    np.testing.assert_allclose(rep['eddy_damping_rates'],
                               EddyCurrentDamping(source, rep['equilibrium']).damping_rates(particle), rtol=1e-14)
    graphite = Sphere(r=2e-6, material=PYROLYTIC_GRAPHITE)
    source = _quadrupole(G0=1e3)
    g_trap = Trap(fields=[MagneticTrap(source)], particle=graphite)
    g_rep = g_trap.magnetic_trap_report(r_guess=(0, 0, 0), scan_range=1e-4)
    # the field of the quadrupole changes along x, y, z for a motion along x, y, z: only the z motion drives the
    # currents within the sheets
    in_plane, c_axis = 2e5, 200.0
    σ = np.array([2 * in_plane * c_axis / (in_plane + c_axis)] * 2 + [in_plane])
    np.testing.assert_allclose(g_rep['eddy_damping_rates'], σ * graphite.r**2 * np.diag(source.gradB(g_rep['equilibrium']))**2
                               / (10 * PYROLYTIC_GRAPHITE.ρ), rtol=1e-12)
    assert 'eddy-current damping Γ/2π' in g_trap.magnetic_trap_report_str(r_guess=(0, 0, 0), scan_range=1e-4)


def test_find_equilibrium_and_linearisation_at_equilibrium():
    _, trap = _levitating_bismuth(z_eq=7e-6)
    r = trap.find_equilibrium(r_guess=(0, 0, 0))
    np.testing.assert_allclose(r, [0, 0, 7e-6], atol=1e-14)
    at_eq = Trap(fields=trap.fields, particle=trap.particle, linearisation_point='equilibrium')
    np.testing.assert_allclose(at_eq.linearisation_point, [0, 0, 7e-6], atol=1e-14)
    assert np.all(np.isfinite([at_eq.Ωx, at_eq.Ωy, at_eq.Ωz]))


def test_a_bias_field_adds_to_the_source_and_not_as_a_second_element():
    """
    A quadrupole and a 20 mT bias coil along x: the zero of the total field, where a diamagnet sits, moves by
    -B0/G = -20 μm. The energy is quadratic in the total field, so two elements would leave the particle at 0
    """
    particle = Sphere(r=5e-6, material=BISMUTH)
    quadrupole = LocalFieldExpansion(gradient=np.diag([1000.0, 1000.0, -2000.0]))
    bias = LocalFieldExpansion(B0=(0.02, 0, 0))
    trap = Trap(fields=[MagneticTrap(quadrupole + bias)], particle=particle)
    np.testing.assert_allclose(trap.find_equilibrium(), [-0.02 / 1000, 0, 0], rtol=1e-9, atol=1e-18)
    χ = BISMUTH.χ_m / (1 + BISMUTH.χ_m / 3)
    np.testing.assert_allclose(trap.field_force(3e-6, -2e-6, 1e-6),
                               particle.V * χ / μ0 * np.array([1000 * 0.023, 1000 * -2e-3, -2000 * -2e-3]), rtol=1e-12)

    with pytest.raises(ValueError, match=r'MagneticTrap\(source_a \+ source_b\)'):
        Trap(fields=[MagneticTrap(quadrupole), MagneticTrap(bias)], particle=particle)
    with pytest.raises(ValueError, match='2 MagneticTrap elements'):
        Trap(tweezer=Tweezer(), bead=particle, extra_fields=[MagneticTrap(quadrupole), MagneticTrap(bias)])
    # an element added later is refused at the next use of the trap
    trap.fields.append(MagneticTrap(bias))
    for use in (lambda: trap.Ωx, trap.find_equilibrium, lambda: trap.field_force(0, 0, 0)):
        with pytest.raises(ValueError, match='2 MagneticTrap elements'):
            use()
    trap.fields.pop()
    assert trap.Ωx > 0


def test_off_diagonal_stiffness_becomes_intra_trap_couplings():
    # a quadrupole whose principal axes are turned by 30° about z couples x and y: K = -(χV/μ0) G²
    R = _rotation((0, 0, 1), np.pi / 6)
    source = LocalFieldExpansion(gradient=1e5 * R @ np.diag([1.0, 0.5, -1.5]) @ R.T)
    trap = Trap(fields=[MagneticTrap(source)], particle=Sphere(r=1e-6, material=BISMUTH))
    χ = BISMUTH.χ_m / (1 + BISMUTH.χ_m / 3)
    K = -χ * trap.bead.V / μ0 * 1e10 * R @ np.diag([1.0, 0.25, 2.25]) @ R.T
    expected = np.array([[0, K[0, 1], 0], [K[0, 1], 0, 0], [0, 0, 0]])
    report = trap.magnetic_trap_report(r_guess=(0, 0, 0), scan_range=1e-4)
    for coupling in (trap.intra_trap_coupling_stiffness, report['coupling_stiffness']):
        np.testing.assert_allclose(coupling, expected, rtol=0, atol=1e-9 * K[0, 1])
    assert K[0, 1] > 0 and trap.intra_trap_couplings['xy'] < 0 and trap.intra_trap_couplings['xz'] == 0


@pytest.mark.filterwarnings('ignore:invalid value encountered in sqrt:RuntimeWarning')
def test_hsu_2016_multipole_trap_regression():
    # Hsu et al., Sci. Rep. 6, 30125 (2016): a2 = -1.3 T, a3 = 0.018 T, a4 = 0.72 T, y0 = 75 μm give, for their
    # diamond cluster, ω/2π = (104, 130, 9.6) Hz and y_eq = -19 μm. Their χ is not stated; with
    # χ = -2.2e-5, ρ = 3510 kg/m³ (assumed here) levisim gives (106.1, 130.3, 9.56) Hz and -18.87 μm,
    # within the 2-significant-figure rounding of the published coefficients
    diamond = FUSED_SILICA.replace(name='diamond (test)', ρ=3510.0, χ_m=-2.2e-5, permittivity=None)
    source = MultipoleField({(2, -2): -1.3, (3, 1): 0.018, (4, -4): 0.72}, r0=75e-6)
    trap = Trap(fields=[MagneticTrap(source, shape_correction=False), Gravity(g=9.80665, direction=(0, -1, 0))],
                particle=Sphere(r=0.5e-6, material=diamond))
    rep = trap.magnetic_trap_report(r_guess=(0, -1e-6, 0))
    np.testing.assert_allclose(rep['equilibrium'][1], -19e-6, rtol=0.02)
    np.testing.assert_allclose(rep['Ω_axes'] / Hz, [104, 130, 9.6], rtol=0.025)
    np.testing.assert_allclose(rep['B_magnitude'], 0.2, rtol=0.1)  # "Beq ≈ 0.2 T"


####################################################################################################
# Eddy-current damping
# --------------------------------------------------------------------------------------------------
def test_eddy_current_damping_formula_and_trap_rates():
    source = _quadrupole(G0=1e3)
    σ = 7.7e5
    particle = Sphere(r=20e-6, material=BISMUTH)
    eddy = EddyCurrentDamping(source, conductivity=σ)
    J = source.gradB(np.zeros(3))
    np.testing.assert_allclose(eddy.damping_tensor(particle), σ * particle.r**2 * J.T @ J / (10 * BISMUTH.ρ), rtol=1e-14)
    gas = Gas(P=1e-6 * mbar)
    without = Trap(fields=[MagneticTrap(source)], particle=particle, gas=gas)
    with_eddy = Trap(fields=[MagneticTrap(source), eddy], particle=particle, gas=gas)
    np.testing.assert_allclose(
        [with_eddy.Γx, with_eddy.Γy, with_eddy.Γz],
        np.array([without.Γx, without.Γy, without.Γz]) + np.diag(eddy.damping_tensor(particle)),
        rtol=1e-14,
    )
    np.testing.assert_allclose(np.diag(eddy.noise(particle)), 2 * 1.380649e-23 * 300 * particle.m
                               * np.diag(eddy.damping_tensor(particle)), rtol=1e-12)
    with pytest.raises(ValueError, match='conductivity'):
        EddyCurrentDamping(source).damping_rates(Sphere(r=20e-6, material=BISMUTH.replace(conductivity=None)))
    # the library bismuth carries a cited conductivity (decision 16), used when none is given
    np.testing.assert_allclose(EddyCurrentDamping(source).damping_rates(particle),
                               eddy.damping_rates(particle) * BISMUTH.conductivity / σ, rtol=1e-14)
    with pytest.raises(NotImplementedError, match='sphere'):
        eddy.damping_rates(Spheroid(1e-6, 2.0, material=BISMUTH))
    # the friction is quadratic in the total gradient: twice the field damps four times as fast, which two
    # elements would not give
    twice = Trap(fields=[MagneticTrap(source), EddyCurrentDamping(source + source, conductivity=σ)], particle=particle)
    np.testing.assert_allclose(twice._other_damping_rates, 4 * eddy.damping_rates(particle), rtol=1e-14)
    with pytest.raises(ValueError, match=r'EddyCurrentDamping\(source_a \+ source_b\)'):
        Trap(fields=[MagneticTrap(source), eddy, eddy], particle=particle)


def test_free_space_simulation_warns_when_the_eddy_damping_of_a_tilted_trap_is_not_diagonal():
    """
    A quadrupole at 45° between x and z: its modes decay at σR²G²/(10ρ) with G = 100, 100, 200 T/m, while the
    diagonal of the tensor gives 2.5 and 0.625 times that for two of them
    """
    sphere = Sphere(r=200e-6, material=BISMUTH)

    def simulation(angle, gas=Gas(P=1e-12 * mbar)):
        tilt = _rotation((0, 1, 0), angle)
        source = LocalFieldExpansion(gradient=tilt @ np.diag([-100.0, -100.0, 200.0]) @ tilt.T)
        trap = Trap(fields=[MagneticTrap(source), EddyCurrentDamping(source)], particle=sphere, gas=gas)
        return FreeSpaceSimulation(trap=trap, num_samples=2, Δt=1e-4)

    slow, fast = BISMUTH.conductivity * sphere.r**2 * np.array([100.0, 200.0])**2 / (10 * BISMUTH.ρ)
    with pytest.warns(LevisimWarning, match='its normal modes decay at .* instead of .* or use RigidBodySimulation') as record:
        simulation(np.pi / 4)
    assert record[0].filename == __file__
    here, true = (np.array(text.split(', '), float) for text in re.findall(r'\(([^()]*)\) s⁻¹', str(record[0].message)))
    np.testing.assert_allclose(np.sort(true), [slow, slow, fast], rtol=2e-3)
    np.testing.assert_allclose(np.sort(here), [slow, 2.5 * slow, 0.625 * fast], rtol=2e-3)
    with warnings.catch_warnings():
        warnings.simplefilter('error', LevisimWarning)
        simulation(0.0)
        simulation(np.radians(5))                         # 5% of the rate
        # with 1 mbar the gas damps every axis much faster (and is too dense for the free-molecular formula)
        warnings.filterwarnings('ignore', message='the gas is too dense')
        simulation(np.pi / 4, gas=Gas(P=1 * mbar))


####################################################################################################
# Time domain
# --------------------------------------------------------------------------------------------------
def _peak_frequencies(sim, axes='xyz'):
    out = []
    for axis in axes:
        f, S = welch(sim.traces[axis].values, fs=1 / sim.Δt, nperseg=4096)
        i = int(np.argmax(S[1:])) + 1
        # parabolic interpolation of the log-peak
        a, b, c = np.log(S[i - 1:i + 2])
        out.append(f[i] + 0.5 * (a - c) / (a - 2 * b + c) * (f[1] - f[0]))
    return np.array(out)


def test_simulated_psd_peaks_match_stiffness_with_gravity():
    particle = Sphere(r=1e-6, material=BISMUTH)
    fields = [MagneticTrap(_quadrupole()), Gravity(direction=(0, 0, -1))]
    trap = Trap(fields=fields, particle=particle, gas=Gas(P=5 * mbar), β=0.0, linearisation_point='equilibrium')
    # the gravitational sag g/Ωz² along -z
    np.testing.assert_allclose(trap.linearisation_point, [0, 0, -g_earth / trap.Ωz**2], rtol=1e-10, atol=1e-20)
    X0 = np.r_[trap.linearisation_point, 0, 0, 0]
    sim = FreeSpaceSimulation(trap=trap, num_samples=30_000, Δt=10e-6, X0=X0, seed=3, backend='auto')
    sim.simulate_dynamics()
    # NumPy below AUTO_NUMBA_MIN_STEPS (or without numba); the compiled MagneticTrap kernel above it
    assert sim.backend_used == resolve_backend('auto', 30_000)
    expected = np.array([trap.Ωx, trap.Ωy, trap.Ωz]) / Hz
    np.testing.assert_allclose(_peak_frequencies(sim), expected, rtol=0.02)


def test_hybrid_magneto_optical_trap_sums_stiffness():
    particle = Sphere(r=1e-6, material=FUSED_SILICA)
    magnetic = MagneticTrap(_quadrupole(G0=1e4))
    tweezer = Tweezer()
    hybrid = Trap(fields=[tweezer, magnetic], particle=particle)
    np.testing.assert_allclose(
        hybrid.stiffness_tensor, tweezer.stiffness(None, particle) + magnetic.stiffness(None, particle), rtol=1e-15
    )
    sim = FreeSpaceSimulation(trap=hybrid, num_samples=200, Δt=0.1e-6, seed=1, backend='auto')
    sim.simulate_dynamics()
    assert sim.backend_used == 'numpy' and np.all(np.isfinite(sim.traces['x'].values))


def test_anti_helmholtz_on_axis_field_matches_B():
    """#87: CoilPair.on_axis_field does not double-negate anti-Helmholtz lower coil."""
    from levisim.physics.fields.magnetic_sources import CoilPair

    pair = CoilPair.anti_helmholtz(radius=0.02, current=5.0)
    assert pair.on_axis_field(0.0) == pytest.approx(0.0, abs=1e-15)
    for s in (-0.015, -0.005, 0.0, 0.005, 0.015):
        assert pair.on_axis_field(s) == pytest.approx(pair.B([0.0, 0.0, s])[2], rel=1e-12, abs=1e-15)


def test_cuboid_magnet_edge_extension_no_nan():
    """#100: CuboidMagnet.B and gradB are finite and smooth on face edge extensions."""
    from levisim.physics.fields.magnetic_sources import CuboidMagnet

    mag = CuboidMagnet(dimensions=(2.0, 2.0, 2.0), remanence=1.0)
    pt = np.array([1.0, -2.0, 1.0])
    pt_eps = np.array([1.0 + 1e-9, -2.0, 1.0])
    B_pt = mag.B(pt)
    B_eps = mag.B(pt_eps)
    assert np.all(np.isfinite(B_pt))
    np.testing.assert_allclose(B_pt, B_eps, rtol=1e-7, atol=1e-7)

    J_pt = mag.gradB(pt)
    J_eps = mag.gradB(pt_eps)
    assert np.all(np.isfinite(J_pt))
    np.testing.assert_allclose(J_pt, J_eps, rtol=1e-7, atol=1e-7)


def test_magnetic_trap_torque_orientation_stiffness_and_eddy_allclose():
    """#102: MagneticTrap.torque respects orientation, matches -∂U/∂θ, torque_stiffness matches -∂τ/∂θ."""
    from levisim.physics.fields.magnetic_sources import LocalFieldExpansion
    from levisim.physics.materials import PYROLYTIC_GRAPHITE
    from levisim.physics.rotation import quaternion_from_rotation_vector, quaternion_multiply

    source = LocalFieldExpansion(B0=(0.3, 0.4, 0.5))
    mt = MagneticTrap(source)
    assert mt.orientation_dependent_force is True
    particle = Sphere(r=1e-6, material=PYROLYTIC_GRAPHITE)

    axis_init = np.array([1.0, 2.0, -0.5])
    q = quaternion_from_rotation_vector(0.7 * axis_init / np.linalg.norm(axis_init))
    r = np.zeros(3)
    τ = mt.torque(r, 0.0, particle, orientation=q)
    τ_unrotated = mt.torque(r, 0.0, particle)
    assert not np.allclose(τ, τ_unrotated, rtol=1e-3, atol=0)

    # Verify τ = -∂U/∂θ and K_τ = -∂τ/∂θ via central finite differences
    h = 1e-6
    τ_fd = np.zeros(3)
    K_fd = np.zeros((3, 3))
    for j in range(3):
        axis = np.zeros(3)
        axis[j] = 1.0
        q_plus = quaternion_multiply(quaternion_from_rotation_vector(h * axis), q)
        q_minus = quaternion_multiply(quaternion_from_rotation_vector(-h * axis), q)
        τ_fd[j] = -(mt.potential(r, particle, orientation=q_plus) - mt.potential(r, particle, orientation=q_minus)) / (2 * h)
        K_fd[:, j] = -(mt.torque(r, 0.0, particle, orientation=q_plus) - mt.torque(r, 0.0, particle, orientation=q_minus)) / (2 * h)
    np.testing.assert_allclose(τ, τ_fd, rtol=1e-6, atol=1e-25)
    np.testing.assert_allclose(mt.torque_stiffness(particle, orientation=q, r0=r), K_fd, rtol=1e-6, atol=1e-25)

    # EddyCurrentDamping accepts isotropic conductivity tensor with small floating-point noise
    σ_iso = 1e5 * np.eye(3) + np.diag([0.0, 1e-11, -1e-11])
    mat_noisy = BISMUTH.replace(conductivity=σ_iso)
    eddy = EddyCurrentDamping(_quadrupole())
    rates = eddy.damping_rates(Sphere(r=1e-6, material=mat_noisy))
    assert np.all(rates > 0)


# ==========================================================================================
# Magnetic cuboid, rigid-body simulation, and nonlinear cavity checks
# ==========================================================================================
import importlib
import sys
import types

from levisim.core.constants import kB
from levisim.core.units import kHz, mm, nm, μm, μs
from levisim.multiphysics.multitrap import MultiTrap
from levisim.physics import Cavity
from levisim.physics.fields import (
    HarmonicPotential,
    PaulTrap,
    PhotonRecoil,
)
from levisim.physics.kick import Kick
from levisim.physics.particle import quaternion_to_rotation_matrix
from levisim.simulation.backends import numba_available
from levisim.simulation.nonlinear_cavity import NonlinearCavityModel


# ==================================================================================================
# 1. CuboidMagnet Numba edge-extension guards & face-plane continuity (PT-C7)
# ==================================================================================================
def test_cuboid_face_plane_is_continuous_and_citation_fixed():
    a, b, c, Br = 0.005, 0.005, 0.005, 1.2
    cube = CuboidMagnet((2 * a, 2 * b, 2 * c), remanence=Br)
    assert '§4.2.1' in CuboidMagnet.__doc__
    assert '§4.3' not in CuboidMagnet.__doc__

    # Open top and bottom faces: B_z must match both interior and exterior limits (no -Br/2 jump)
    for x, y in ((0.0, 0.0), (0.001, -0.002)):
        for sign_z in (1.0, -1.0):
            z_face = sign_z * c
            B_face = cube.B(np.array([x, y, z_face]))
            B_out = cube.B(np.array([x, y, z_face + sign_z * 1e-10]))
            B_in = cube.B(np.array([x, y, z_face - sign_z * 1e-10]))
            assert np.all(np.isfinite(B_face))
            np.testing.assert_allclose(B_face, B_out, rtol=1e-7, atol=1e-12)
            np.testing.assert_allclose(B_face[2], B_in[2], rtol=1e-7, atol=1e-12)

    # Exterior points on the face plane and edge extensions are smooth and finite
    for pt in (
        np.array([0.005, -0.02, 0.005]),
        np.array([-0.005, -0.02, 0.005]),
        np.array([0.02, 0.005, -0.005]),
        np.array([0.02, 0.02, 0.005]),
    ):
        B = cube.B(pt)
        J = cube.gradB(pt)
        assert np.all(np.isfinite(B)) and np.all(np.isfinite(J))
        B_near = cube.B(pt + np.array([1e-9, -1e-9, 1e-9]))
        np.testing.assert_allclose(B, B_near, rtol=1e-5, atol=1e-10)


def _load_numba_elements(monkeypatch):
    """Import numba_elements (using real numba if installed, or an identity-njit stub otherwise)."""
    if numba_available():
        from levisim.simulation.backends import numba_elements
        return numba_elements
    stub = types.ModuleType('numba')
    stub.njit = lambda *a, **kw: (lambda f: f)
    monkeypatch.setitem(sys.modules, 'numba', stub)
    sys.modules.pop('levisim.simulation.backends.numba_elements', None)
    mod = importlib.import_module('levisim.simulation.backends.numba_elements')
    return mod


@pytest.mark.filterwarnings('ignore:invalid value encountered in sqrt:RuntimeWarning')
def test_cuboid_numba_matches_numpy_on_edge_extensions_and_faces(monkeypatch):
    ne = _load_numba_elements(monkeypatch)

    Br = 1.2
    cube = CuboidMagnet((0.01, 0.01, 0.01), remanence=Br)
    trap = Trap(fields=[MagneticTrap(cube)], particle=Sphere(r=1e-6, material=FUSED_SILICA))
    program = ne.encode_elements([trap], [trap.fields_in_group('field')])

    points = [
        np.array([0.005, -0.02, 0.005]),    # smooth exterior edge extension (B2 = 0, Z = 0, Y < 0)
        np.array([-0.005, -0.02, -0.005]),  # opposite edge extension
        np.array([0.02, 0.005, 0.005]),     # x > 0 edge extension
        np.array([0.005, 0.02, -0.005]),    # Y > 0 edge extension
        np.array([0.0, 0.0, 0.005]),        # centre of top face
        np.array([0.001, -0.002, -0.005]),  # off-centre point on bottom face
        np.array([0.02, -0.015, 0.005]),    # exterior point on face plane
    ]
    H = np.empty(3)
    Jp = np.empty((3, 3))
    B_nb = np.empty(3)
    J_nb = np.empty((3, 3))
    F_nb = np.empty(3)
    for r in points:
        ne._block_Mz(r[0], r[1], r[2], 0.005, 0.005, 0.005, Br / μ0, H, Jp)
        assert np.all(np.isfinite(H)) and np.all(np.isfinite(Jp))

        ne.magnetic_field(r, program.sources, 0, len(program.sources), program.data, B_nb, J_nb)
        B_np = cube.B(r)
        J_np = cube.gradB(r)
        np.testing.assert_allclose(B_nb, B_np, rtol=1e-13, atol=1e-15)
        np.testing.assert_allclose(J_nb, J_np, rtol=1e-13, atol=1e-13)

        ne.field_force(0.0, r[0], r[1], r[2], 0, len(program.rows), *program.arrays, F_nb)
        F_np = np.array(trap.field_force(*r, 0.0))
        np.testing.assert_allclose(F_nb, F_np, rtol=1e-13, atol=1e-30)


def test_compiled_field_of_a_loop_matches_numpy_near_and_far_and_after_an_assignment(monkeypatch):
    ne = _load_numba_elements(monkeypatch)
    coils = CoilPair(1e-4, 2.0, 3e-4, anti=False, axis=(1, 2, 2))
    trap = Trap(fields=[MagneticTrap(coils)], particle=Sphere(r=1e-6, material=FUSED_SILICA))
    coils.current = 7.0
    program = ne.encode_elements([trap], [trap.fields_in_group('field')])
    B, J = np.empty(3), np.empty((3, 3))
    for distance in (2e-4, 1e-3, 5e-2):
        r = distance * np.array([0.36, -0.48, 0.8])
        ne.magnetic_field(r, program.sources, 0, len(program.sources), program.data, B, J)
        np.testing.assert_allclose(B, coils.B(r), rtol=0, atol=1e-9 * np.abs(coils.B(r)).max())
        np.testing.assert_allclose(J, coils.gradB(r), rtol=0, atol=1e-7 * np.abs(coils.gradB(r)).max())


# ==================================================================================================
# MagneticTrap says when the particle's material does not respond to the field
# ==================================================================================================
def test_magnetic_trap_warns_for_a_material_without_susceptibility(levisim_warnings):
    source = LocalFieldExpansion(B0=(0.0, 0.0, 1.0), gradient=np.diag([10.0, 10.0, -20.0]))
    for material in (DIAMOND, SILICON, GOLD, VATERITE, LEVISIM_DEFAULT_SILICA, FUSED_SILICA, BISMUTH):
        particle = Sphere(r=1e-6, material=material)
        trap = Trap(particle=particle, fields=[MagneticTrap(source)])
        # B dB/dz = -20 T²/m: F_z = V χ_eff B B′/μ0 pushes a diamagnet up
        lift = trap.fields[0].force((0, 0, 0), 0.0, particle)[2] / (particle.m * g_earth)
        χ = material.χ_m / (1 + material.χ_m / 3)
        assert lift == pytest.approx(-20.0 * χ / (μ0 * material.ρ * g_earth), rel=1e-12, abs=0) and lift > 0
    assert not levisim_warnings

    unspecified = Material('resin', ρ=1100.0, permittivity=2.4)
    trap = Trap(particle=Sphere(r=1e-6, material=unspecified), fields=[MagneticTrap(source)])
    assert len(levisim_warnings) == 1 and "'resin' has no magnetic susceptibility" in levisim_warnings[0]
    # once per particle, not at every evaluation of the force
    np.testing.assert_array_equal(trap.fields[0].force((0, 0, 0), 0.0, trap.bead), np.zeros(3))
    assert len(levisim_warnings) == 1


@pytest.mark.parametrize(
    'material', [FUSED_SILICA, SILICON, GOLD, VATERITE, BISMUTH, PYROLYTIC_GRAPHITE, BISMUTH.replace(name='superconductor', χ_m=-1.0)],
    ids=lambda material: material.name)
def test_dumbbell_carries_the_moment_of_two_coupled_spheres(material):
    """
    Two spheres with m_i = (V_i/μ0) χ_s [B + μ0 (3ẑẑ - 𝟙) m_j/(4π d³)], χ_s = χ (1 + χ/3)⁻¹, d apart along
    the body axis, whatever the material's optical response is; the moment follows an edited separation
    """
    source = LocalFieldExpansion(B0=(0.1, 0.0, 0.5), gradient=np.diag([100.0, -200.0, 100.0]))
    element, r = MagneticTrap(source), (20*μm, -30*μm, 10*μm)
    dumbbell = Dumbbell(1*μm, material=material)
    for d in (2*μm, 3*μm):
        dumbbell.separation = d
        χ = material.χ_m_tensor
        scale = 4 / 3 * np.pi * (1*μm)**3 / μ0 * χ @ np.linalg.inv(np.eye(3) + χ / 3)
        coupling = -scale @ np.diag([-1.0, -1.0, 2.0]) * μ0 / (4 * np.pi * d**3)
        moments = np.linalg.solve(np.block([[np.eye(3), coupling], [coupling, np.eye(3)]]),
                                  np.concatenate([scale @ source.B(r)] * 2))
        moment = moments[:3] + moments[3:]
        np.testing.assert_allclose(element.magnetic_moment(r, dumbbell), moment, rtol=1e-12, atol=0)
        np.testing.assert_allclose(element.force(r, 0.0, dumbbell), source.gradB(r).T @ moment, rtol=1e-12, atol=0)


# ==================================================================================================
# 2. MagneticTrap.required_B_gradB zero-susceptibility guard (PT-m8)
# ==================================================================================================
def test_required_B_gradB_raises_on_zero_susceptibility():
    mat_zero = Material('nonmagnetic', ρ=2200.0, permittivity=2.1, χ_m=0.0)
    particle = Sphere(r=1e-6, material=mat_zero)
    trap_el = MagneticTrap(LocalFieldExpansion(B0=(0.0, 0.0, 1.0)))

    with warnings.catch_warnings():
        warnings.simplefilter('error')
        with pytest.raises(ValueError, match='zero magnetic susceptibility'):
            trap_el.required_B_gradB(particle)

    mat_aniso = Material('aniso_zero_z', ρ=2200.0, permittivity=2.1, χ_m=np.diag([-1e-4, -1e-4, 0.0]))
    p_aniso = Sphere(r=1e-6, material=mat_aniso)
    with warnings.catch_warnings():
        warnings.simplefilter('error')
        with pytest.raises(ValueError, match='zero magnetic susceptibility'):
            trap_el.required_B_gradB(p_aniso, field_direction=(0.0, 0.0, 1.0))


# ==================================================================================================
# 3. RigidBodySimulation fixes (PT-C8)
# ==================================================================================================
def test_rigid_body_simulation_with_kick():
    kick = Kick(start=0.0, duration=1e-6, K=10.0, θ=np.pi / 4)
    gas = Gas(P=1e-6 * mbar, T=300.0)
    trap = Trap(particle=Spheroid(75 * nm, 100 * nm), gas=gas, fields=[kick])
    sim = RigidBodySimulation(
        trap=trap, Δt=1e-7, num_samples=20, gas_damping=False, backend='numpy',
    )
    # After 10 steps (= 1 μs = duration), total impulse equals K * gas.pth along (cos θ, sin θ, 0)
    expected_p = kick.K * gas.pth * np.array([np.cos(kick.θ), np.sin(kick.θ), 0.0])
    np.testing.assert_allclose(sim.X[-1, 3:6], expected_p, rtol=1e-2, atol=1e-30)


def test_rigid_body_simulation_eddy_current_damping_and_fdt():
    mat = Material('conductor', ρ=2260.0, permittivity=2.1, χ_m=-4.5e-4, conductivity=2.5e5)
    sphere = Sphere(r=50 * μm, material=mat)
    # Tilted/off-diagonal traceless symmetric gradient to test full tensor damping + FDT
    G_diag = np.diag([100.0, 100.0, -200.0])
    R_tilt = quaternion_to_rotation_matrix(axis_angle_quaternion((1.0, 1.0, 0.0), 0.4))
    J = R_tilt @ G_diag @ R_tilt.T
    source = LocalFieldExpansion(gradient=J)
    eddy = EddyCurrentDamping(source, temperature=300.0)
    gas = Gas(P=1e-9 * mbar, T=300.0)
    trap = Trap(particle=sphere, gas=gas, fields=[Tweezer(), eddy])

    sim = RigidBodySimulation(trap=trap, Δt=1e-7, num_samples=5, seed=1, backend='numpy')
    # Diagonal lab damping matches Trap.Γj
    Γ_lab_total = sim.Γ_cm + eddy.damping_tensor(sphere)
    np.testing.assert_allclose(np.diag(Γ_lab_total), [trap.Γx, trap.Γy, trap.Γz], rtol=1e-12)
    # Full 3x3 FDT holds at T_gas = T_cond = 300 K
    np.testing.assert_allclose(sim.momentum_noise_psd, 2 * kB * 300.0 * sphere.m * Γ_lab_total, rtol=1e-12)
    # Noise matrix carries the lab-frame eddy noise in columns 6:9
    G_mat = sim.noise_matrix()
    S_vec = sim.noise_spectral_densities()
    assert G_mat.shape == (13, 9)
    D_reconstructed = (G_mat[3:6] * S_vec) @ G_mat[3:6].T
    np.testing.assert_allclose(D_reconstructed, sim.momentum_noise_psd, rtol=1e-12)

    # Pure eddy damping decays initial momentum as p(t) = p0 exp(-Γ_eddy t)
    eddy_cold = EddyCurrentDamping(LocalFieldExpansion(gradient=np.diag([0.0, 0.0, 0.0]) + np.diag([1e4, 1e4, -2e4])),
                                   temperature=0.0)
    trap_decay = Trap(particle=sphere, gas=gas, fields=[eddy_cold])
    Γ_z = eddy_cold.damping_rates(sphere)[2]
    sim_decay = RigidBodySimulation(
        trap=trap_decay, Δt=1e-3, num_samples=200, gas_damping=False,
        v0=(0.0, 0.0, 1e-3), backend='numpy',
    )
    t_end = sim_decay.time_array[-1]
    np.testing.assert_allclose(sim_decay.X[-1, 5], sphere.m * 1e-3 * np.exp(-Γ_z * t_end), rtol=1e-5)


def test_spin_of_a_conducting_sphere_stops_in_a_magnetic_field():
    """
    A bismuth sphere in 0.5 T: the rotation across the field decays at σB²/(4ρ) = 5.6 per second (without
    eddy currents it would go on in this vacuum), the one about the field is not braked
    """
    sphere = Sphere(r=10 * μm, material=BISMUTH)
    B = np.array([0.1, -0.2, 0.45])
    b, across = B / np.linalg.norm(B), np.cross(B, [1.0, 0, 0]) / np.linalg.norm(np.cross(B, [1.0, 0, 0]))
    eddy = EddyCurrentDamping(LocalFieldExpansion(B0=B), temperature=0.0)
    sim = RigidBodySimulation(trap=Trap(particle=sphere, fields=[eddy]), Δt=2e-4, num_samples=1000,
                              gas_damping=False, ω0=100 * across + 30 * b)
    sim.simulate_dynamics()
    ω = quaternion_to_rotation_matrix(sim.X[-1, 6:10]) @ sim.X[-1, 10:13] / sphere.inertia_tensor[0, 0]
    decay = np.exp(-BISMUTH.conductivity * B @ B / (4 * BISMUTH.ρ) * sim.time_array[-1])
    assert decay < 0.4
    np.testing.assert_allclose(ω, 100 * decay * across + 30 * b, rtol=1e-6)


@pytest.mark.parametrize('recoil', [False, True])
@pytest.mark.parametrize('conductivity', [2.5e5, np.diag([2.5e5, 4e4, 300.0])])
def test_eddy_current_noise_of_a_rigid_body_matches_its_friction_of_translation_and_rotation(recoil, conductivity):
    """〈ξξᵀ〉 = 2 kB T γ for the 6×6 friction γ of (v, ω), read off the drift at an orientation that the particle reaches"""
    conductor = Material('conductor', ρ=2260.0, permittivity=2.1, conductivity=conductivity)
    sphere = Sphere(r=50 * μm, material=conductor, orientation=axis_angle_quaternion((0.2, -1, 0.4), 0.8))
    source = LocalFieldExpansion(B0=(0.02, -0.03, 0.05), gradient=np.diag([400.0, 900.0, -1300.0]))
    fields = [EddyCurrentDamping(source, temperature=77.0)] + ([Tweezer()] if recoil else [])
    sim = RigidBodySimulation(trap=Trap(particle=sphere, fields=fields, gas=Gas(P=1e-9 * mbar)), Δt=1e-6, num_samples=2,
                              gas_damping=False, recoil=recoil)
    turned = axis_angle_quaternion((1, 0.5, -0.3), 1.1)
    R = quaternion_to_rotation_matrix(turned)
    to_lab = np.block([[np.eye(3), np.zeros((3, 3))], [np.zeros((3, 3)), R]])
    rows = [3, 4, 5, 10, 11, 12]
    at_rest = sim.X0.copy()
    at_rest[6:10] = turned

    def drift(velocities):
        X = at_rest.copy()
        X[3:6], X[10:13] = sphere.m * velocities[:3], R.T @ (sphere.inertia_tensor[0, 0] * velocities[3:])
        return to_lab @ sim.drift(0.0, X)[rows]

    γ = -np.stack([drift(e) - drift(np.zeros(6)) for e in np.eye(6)], axis=1)
    scale = np.sqrt(np.outer(np.diag(γ), np.diag(γ)))          # (the blocks have different units)
    np.testing.assert_allclose(γ / scale, fields[0].rigid_body_friction_tensor(sphere, orientation=turned) / scale, rtol=1e-9, atol=1e-12)
    assert np.max(np.abs((γ / scale)[:3, 3:])) > 0.1           # translation and rotation are coupled here
    S = sim.noise_spectral_densities()
    noise = to_lab @ np.stack([sim.noise_apply(at_rest, e)[rows] for e in np.eye(len(S))], axis=1)
    covariance = noise @ np.diag(S) @ noise.T
    covariance[:3, :3] -= sim.recoil_momentum_noise_psd
    covariance[3:, 3:] -= R @ sim.angular_momentum_noise_psd @ R.T
    np.testing.assert_allclose(covariance / scale / (2 * kB * 77.0), γ / scale, rtol=1e-9, atol=1e-9)


def test_rigid_body_simulation_paul_trap_noise_and_max_time_step_warning():
    particle = Sphere(r=100 * nm, charge=500)
    paul = PaulTrap.ring(
        50.0, 20 * kHz, r0=1 * mm, voltage_noise_psd=(40e-9)**2, noise_distances=1 * mm,
    )
    trap = Trap(particle=particle, gas=Gas(P=1e-9 * mbar), fields=[paul])

    # Exceeding max_time_step = 1/(20 * 20 kHz) = 2.5 μs must emit UserWarning
    with pytest.warns(UserWarning, match='does not resolve PaulTrap'):
        sim = RigidBodySimulation(trap=trap, Δt=5 * μs, num_samples=5, seed=2, backend='numpy')

    # Electrode noise is included in momentum_noise_psd and noise_matrix
    expected_paul_S = paul.noise(particle)
    np.testing.assert_allclose(sim.field_momentum_noise_psd, expected_paul_S, rtol=1e-12)
    assert sim.noise_matrix().shape == (13, 9)

    # Resolving max_time_step emits no warning
    with warnings.catch_warnings():
        warnings.simplefilter('error')
        RigidBodySimulation(trap=trap, Δt=1 * μs, num_samples=5, seed=2, backend='numpy')


def test_rigid_body_simulation_photon_recoil_tracks_live_orientation():
    rod = Spheroid(150 * nm, 50 * nm)  # prolate: long axis a=150 nm along body z, short b=50 nm along x, y
    tweezer = Tweezer()
    trap = Trap(particle=rod, fields=[tweezer, PhotonRecoil(tweezer)])
    sim = RigidBodySimulation(trap=trap, Δt=1e-8, num_samples=2, gas_damping=False, backend='numpy')

    # State at origin with two different orientations:
    # (1) initial q = (1, 0, 0, 0): short axis along y (polarisation)
    # (2) rotated 90° about x: long body-z axis aligned with lab y (polarisation)
    X_init = sim.X0.copy()
    q_rot = axis_angle_quaternion((1.0, 0.0, 0.0), np.pi / 2)
    X_rot = sim.X0.copy()
    X_rot[6:10] = q_rot

    F_init, _, _ = sim.forces_and_torques(0.0, X_init)
    F_rot, _, _ = sim.forces_and_torques(0.0, X_rot)

    # At origin, gradient force is zero so Fz is purely PhotonRecoil
    assert F_rot[2] > 1.5 * F_init[2]

    # Exact match against live-orientation Im(ê* R α_body Rᵀ ê)
    α_body = rod.body_effective_polarisability_tensor(tweezer.k)
    e = np.asarray(tweezer.polarisation, dtype=complex)
    phase_grad = tweezer.k - 1.0 / tweezer.zR
    for q, F in ((X_init[6:10], F_init), (q_rot, F_rot)):
        R = quaternion_to_rotation_matrix(q)
        u = R.T @ e
        expected_Fz = 0.5 * float(np.imag(np.conj(u) @ (α_body @ u))) * tweezer.E0**2 * phase_grad
        np.testing.assert_allclose(F[2], expected_Fz, rtol=1e-13)


# ==================================================================================================
# 4. NonlinearCavityModel fixes (PT-m9)
# ==================================================================================================
def test_nonlinear_cavity_unmodelled_axes_use_per_axis_gamma_th():
    rod = Spheroid(150 * nm, 50 * nm)
    # Model only x1 in MultiTrap so y1 and z1 hit the unmodelled-axis branch
    mtrap = MultiTrap(
        num_traps=1, Cartesian_axes_per_trap=1, beads=[rod],
        gas_kwargs={'P': 1e-2 * mbar, 'T': 300.0},
    )
    trap = mtrap.traps[0]
    assert not np.isclose(trap.Γth_j['x'], trap.Γth_j['z'], rtol=1e-2)

    model = NonlinearCavityModel(mtrap, damping='velocity')
    np.testing.assert_allclose(model.Γ[0, 1], trap.Γth_j['y'], rtol=1e-12)
    np.testing.assert_allclose(model.Γ[0, 2], trap.Γth_j['z'], rtol=1e-12)
    # Noise diffusion on unmodelled axes must also reflect per-axis Γth_j[axis]
    T = mtrap.gas.T
    for a, axis in ((1, 'y'), (2, 'z')):
        Ω = model.Ω[0, a]
        n_bar = 1.0 / np.expm1(1.054571817e-34 * Ω / (kB * T))
        expected_D = 2.0 * trap.Γth_j[axis] * (2.0 * n_bar + 1.0)
        if mtrap.photon_recoil:
            Γ_rec = trap.photon_recoil_heating_rates[axis] * trap.Ωj[axis] / Ω
            expected_D += 4.0 * Γ_rec
        np.testing.assert_allclose(model.diffusion_per_axis[0, a], expected_D, rtol=1e-6)


def test_nonlinear_cavity_non_optical_trap_uses_drive_phase_and_paul_secular_force():
    particle = Sphere(r=100 * nm, charge=500)
    drive = Tweezer(φ=0.4)
    # Ring Paul trap: at t=0, F_z = +2 Q V_rf / r0² * z is DEFOCUSING (negative stiffness!),
    # while secular_force has positive confining stiffness on all 3 axes.
    # Choose V_rf so q_z ~ 0.3 (strong ~20 kHz secular trap) and gravitational sag is ~tens of nm.
    paul = PaulTrap.ring(V_rf=1500.0, Ω_rf=200 * kHz, r0=1 * mm, U_dc=0.0)
    assert paul.is_stable(particle)
    grav = Gravity(g=1.0, direction=(0.0, 0.0, -1.0))

    # Build a non-optical Trap (Paul + Gravity + external cavity_drive_tweezer) and attach to MultiTrap
    gas = Gas(P=1e-3 * mbar)
    non_optical_trap = Trap(
        particle=particle, gas=gas, fields=[paul, grav],
        cavity_drive_tweezer=drive, trap_index=1,
    )
    assert not non_optical_trap.has_optical_field

    mtrap = MultiTrap(
        num_traps=1, Cartesian_axes_per_trap=3, beads=[particle],
        gas_kwargs={'P': 1e-3 * mbar},
        trap_kwargs=[{'extra_fields': [paul, grav]}],
        paul_exact_frequencies=False,
        static_cavity_shifts=False,
        photon_recoil=False,
    )
    # swap in the non-optical trap behind MultiTrap's post-construction guard: only the nonlinear
    # model below reads it, not the (now inconsistent) drift matrix
    vars(mtrap)['traps'] = [non_optical_trap]

    # Must not crash trying to read trap.tweezer.φ on a non-optical trap
    model = NonlinearCavityModel(mtrap, terms=('elements',))

    # Drive phase cos(0.4), sin(0.4) encoded from drive.φ
    np.testing.assert_allclose(model.parameters[0, 39], np.cos(0.4), rtol=1e-14)
    np.testing.assert_allclose(model.parameters[0, 40], np.sin(0.4), rtol=1e-14)

    # Secular stiffness at equilibrium matches PaulTrap.stiffness() (positive on all 3 axes!)
    K_sec = paul.stiffness(particle=particle)
    K_model = model.stiffness_at_equilibrium()[0]
    np.testing.assert_allclose(K_model, K_sec, rtol=1e-6, atol=1e-20)
    assert np.all(np.diag(K_model) > 0)

    # Secular equilibrium balances gravity against secular_force: z_eq = -m g / k_z
    expected_r_eq = np.array([0.0, 0.0, -particle.m * grav.g / K_sec[2, 2]])
    np.testing.assert_allclose(model.r_eq[0], expected_r_eq, rtol=1e-6)

    # And remainder(u, t) + J @ u still reproduces the exact instantaneous time-dependent RF drift
    u_dev = np.zeros(model.n)
    u_dev[6] = 10.0  # small z displacement
    t_test = 1.23e-6
    total_split = model.jacobian @ u_dev + model.remainder(u_dev[None], t=t_test)[0]
    total_exact = model.drift(model.u_eq + u_dev, t=t_test)
    np.testing.assert_allclose(total_split, total_exact, rtol=1e-11, atol=1e-12)


def test_magnetic_trap_report_anisotropic_B_gradB_matches_required_at_equilibrium():
    """For tilted anisotropic PYROLYTIC_GRAPHITE, report['B_gradB'] equals required_B_gradB at vertical equilibrium."""
    from levisim.physics import rotation as rot
    from levisim.physics.fields.magnetic import magnetic_trap_report
    from levisim.physics.shapes import Ellipsoid

    el = Ellipsoid(
        50 * μm, 50 * μm, 10 * μm,
        material=PYROLYTIC_GRAPHITE,
        orientation=rot.quaternion_from_rotation_vector([0.5, 0.0, 0.0]),
    )
    field = LocalFieldExpansion.axisymmetric(B0=1.0, B1=-80.0, B2=5e4, axis=(0, 0, 1))
    tr = Trap(fields=[MagneticTrap(field), Gravity(direction=(0, 0, -1))], particle=el, linearisation_point='equilibrium')
    rep = magnetic_trap_report(tr)
    assert rep['B_gradB'] == pytest.approx(rep['required_B_gradB'], rel=1e-6)
