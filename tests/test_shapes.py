"""
Non-spherical particles: analytic shapes, orientation, gas damping tensors, TabulatedParticle

- orientation: quaternion ↔ rotation matrix, lab-frame tensors
- depolarisation factors (closed forms, Carlson's integral, a direct quadrature), areas, volumes,
  inertia tensors (against direct volume integrals)
- the sphere limit of Ellipsoid and Spheroid is bit-identical to Sphere and Bead, alone and in a Trap
- polarisability tensors with radiation reaction and birefringent materials
- free-molecular gas damping: the numerical surface integrals of Martinetz et al. (2018), Eq. (40),
  against the closed forms of their Table I (sphere and cylinder)
- translational trapping of a spheroid uses the polarisability projected on the tweezer polarisation
- TabulatedParticle: validation and round trips
"""
import warnings

import numpy as np
import pytest
from scipy.integrate import dblquad, quad
from scipy.spatial.transform import Rotation

from levisim.core.constants import kB, m_air, ε0, π
from levisim.core.units import Hz, mbar, nm, μm
from levisim.physics import materials as M
from levisim.physics.bead import Bead
from levisim.physics.focussing_optics import FocussingOptics
from levisim.physics.gas import Gas
from levisim.physics.gas_damping import (
    cylinder_surface_quadrature,
    diffusion_matrix,
    ellipsoid_surface_quadrature,
    friction_matrix,
    gas_prefactor,
    surface_integrals,
)
from levisim.physics.particle import (
    Particle,
    Sphere,
    axis_angle_quaternion,
    body_axis_to_quaternion,
    quaternion_to_rotation_matrix,
    rotation_matrix_to_quaternion,
)
from levisim.physics.shapes import (
    Cylinder,
    Disk,
    Dumbbell,
    Ellipsoid,
    Rod,
    Spheroid,
    depolarisation_factors,
    ellipsoid_polarisability,
    ellipsoid_surface_area,
    spheroid_depolarisation_factors,
)
from levisim.physics.tabulated import TabulatedParticle
from levisim.physics.trap import Trap
from levisim.physics.tweezer import Tweezer

R0 = 60.1*nm
GAS = Gas()
RNG = np.random.default_rng(20261120)
TILT = axis_angle_quaternion((1.0, 0.3, 0.2), 0.7)      # a generic orientation: no principal axis along x, y or z


def mixed_close(A, B, rtol):
    """A ≈ B for 6×6 matrices whose blocks carry different units (scaled by B's diagonal)"""
    d = np.sqrt(np.abs(np.diag(B)))
    return np.allclose(A / np.outer(d, d), B / np.outer(d, d), rtol=rtol, atol=rtol)


def random_quaternion(rng=RNG):
    q = rng.normal(size=4)
    return q / np.linalg.norm(q)


def bitwise_equal(a, b):
    a, b = np.asarray(a), np.asarray(b)
    return a.shape == b.shape and a.dtype == b.dtype and a.tobytes() == b.tobytes()


# --------------------------------------------------------------------------------------------------
# orientation
# --------------------------------------------------------------------------------------------------
def test_quaternion_rotation_matrix_round_trip():
    for _ in range(50):
        q = random_quaternion()
        R = quaternion_to_rotation_matrix(q)
        assert np.allclose(R @ R.T, np.eye(3), atol=1e-14)
        assert np.isclose(np.linalg.det(R), 1.0)
        q_back = rotation_matrix_to_quaternion(R)
        assert np.allclose(q_back, q if q[0] >= 0 else -q, atol=1e-12)


def test_axis_angle_and_body_axis_quaternions():
    R = quaternion_to_rotation_matrix(axis_angle_quaternion('z', π/2))
    assert np.allclose(R @ [1, 0, 0], [0, 1, 0], atol=1e-15)
    for direction in ([0, 1, 0], [1, 0, 0], [0, 0, 1], [0, 0, -1], [1, 2, -3]):
        d = np.asarray(direction, float) / np.linalg.norm(direction)
        R = quaternion_to_rotation_matrix(body_axis_to_quaternion(direction))
        assert np.allclose(R @ [0, 0, 1], d, atol=1e-14)


def test_orientation_is_validated_and_rotates_lab_tensors():
    with pytest.raises(ValueError):
        Spheroid(100*nm, 50*nm, orientation=(1, 1, 0, 0))
    sp = Spheroid(100*nm, 50*nm)
    body = sp.polarisability_tensor()
    assert np.array_equal(sp.lab_polarisability_tensor(), body)
    sp.orientation = body_axis_to_quaternion((0, 1, 0))
    lab = sp.lab_polarisability_tensor()
    assert np.isclose(lab[1, 1], body[2, 2], rtol=1e-14, atol=0)
    assert np.isclose(lab[0, 0], body[0, 0], rtol=1e-14, atol=0)
    assert np.isclose(sp.α, body[2, 2], rtol=1e-14, atol=0)
    assert np.allclose(sp.lab_inertia_tensor, sp.rotation_matrix @ sp.inertia_tensor @ sp.rotation_matrix.T, atol=0)
    with pytest.raises(ValueError):
        sp.orientation = (0.5, 0, 0, 0)


# --------------------------------------------------------------------------------------------------
# depolarisation factors, areas, volumes, inertia
# --------------------------------------------------------------------------------------------------
@pytest.mark.parametrize('abc', [(1, 2, 3), (3, 1, 2), (1, 1, 4), (5, 5, 1), (1, 1.0001, 1), (0.1, 2, 7)])
def test_depolarisation_factors_sum_to_one_and_match_the_integral(abc):
    L = depolarisation_factors(*abc)
    assert np.isclose(sum(L), 1.0, rtol=0, atol=1e-14)
    a, b, c = abc
    for i, ai in enumerate(abc):
        integrand = lambda s, ai=ai: 1 / ((s + ai**2) * np.sqrt((s + a**2) * (s + b**2) * (s + c**2)))
        direct = a * b * c / 2 * quad(integrand, 0, np.inf, epsabs=0, epsrel=1e-12, limit=200)[0]
        assert np.isclose(L[i], direct, rtol=1e-9, atol=0)


@pytest.mark.parametrize('p', [1e-3, 0.05, 0.3, 0.9, 0.999, 1.001, 1.2, 3, 20, 1e3])
def test_spheroid_closed_forms_match_carlson(p):
    closed = spheroid_depolarisation_factors(p)
    carlson = depolarisation_factors(1, 1, p)
    assert np.allclose(closed, carlson, rtol=1e-10, atol=1e-15)
    assert np.isclose(sum(closed), 1.0, atol=1e-14)


def test_depolarisation_limits():
    assert depolarisation_factors(2, 2, 2) == (1/3, 1/3, 1/3)
    assert spheroid_depolarisation_factors(1.0) == (1/3, 1/3, 1/3)
    assert np.allclose(spheroid_depolarisation_factors(1e6), (0.5, 0.5, 0.0), atol=1e-10)
    assert np.allclose(spheroid_depolarisation_factors(1e-6), (0.0, 0.0, 1.0), atol=1e-5)
    # prolate along z: the field along the long axis is screened least
    L = spheroid_depolarisation_factors(3)
    assert L[2] < 1/3 < L[0]


@pytest.mark.parametrize('abc', [(1, 2, 3), (1, 1, 3), (3, 1, 1), (2, 2, 1), (0.2, 1, 5)])
def test_ellipsoid_area_matches_quadrature(abc):
    _, _, weights = ellipsoid_surface_quadrature(*abc)
    assert np.isclose(ellipsoid_surface_area(*abc), weights.sum(), rtol=1e-12, atol=0)


@pytest.mark.parametrize('a, b', [(300*nm, 100*nm), (50*nm, 200*nm)])
def test_spheroid_area_closed_form(a, b):
    assert np.isclose(Spheroid(a, b).A, ellipsoid_surface_area(b, b, a), rtol=1e-13, atol=0)


def volume_integrals(points, weights, ρ):
    """mass and inertia tensor from a volume quadrature"""
    m = ρ * weights.sum()
    r2 = np.sum(points**2, axis=1)
    I = ρ * (np.einsum('k,k->', weights, r2) * np.eye(3) - np.einsum('k,ki,kj->ij', weights, points, points))
    return m, I


def ellipsoid_volume_quadrature(a, b, c, n=24):
    x, w = np.polynomial.legendre.leggauss(n)
    ρ_, wρ = (x + 1) / 2, w / 2
    θ, wθ = (x + 1) * π/2, w * π/2
    φ = np.arange(2*n) * π / n
    P, T, F = np.meshgrid(ρ_, θ, φ, indexing='ij')
    W = np.einsum('i,j,k->ijk', wρ, wθ, np.full(2*n, π/n)) * a*b*c * P**2 * np.sin(T)
    pts = np.stack([a*P*np.sin(T)*np.cos(F), b*P*np.sin(T)*np.sin(F), c*P*np.cos(T)], -1).reshape(-1, 3)
    return pts, W.ravel()


def test_ellipsoid_volume_mass_inertia():
    e = Ellipsoid(50*nm, 80*nm, 130*nm, material=M.SILICON)
    pts, w = ellipsoid_volume_quadrature(e.a, e.b, e.c)
    m, I = volume_integrals(pts, w, e.ρ)
    assert np.isclose(e.V, w.sum(), rtol=1e-12, atol=0)
    assert np.isclose(e.m, m, rtol=1e-12, atol=0)
    assert np.allclose(e.inertia_tensor, I, rtol=1e-11, atol=1e-12 * np.max(I))


def test_cylinder_volume_area_inertia():
    c = Cylinder(length=400*nm, radius=50*nm)
    x, w = np.polynomial.legendre.leggauss(16)
    z, wz = x * c.length/2, w * c.length/2
    ρ_, wρ = (x + 1) * c.radius/2, w * c.radius/2
    φ = np.arange(32) * 2*π/32
    Z, P, F = np.meshgrid(z, ρ_, φ, indexing='ij')
    W = np.einsum('i,j,k->ijk', wz, wρ, np.full(32, 2*π/32)) * P
    pts = np.stack([P*np.cos(F), P*np.sin(F), Z], -1).reshape(-1, 3)
    _, I = volume_integrals(pts, W.ravel(), c.ρ)
    assert np.isclose(c.V, W.sum(), rtol=1e-12, atol=0)
    assert np.allclose(c.inertia_tensor, I, rtol=1e-12, atol=1e-12 * np.max(I))
    assert np.isclose(c.A, cylinder_surface_quadrature(c.length, c.radius)[2].sum(), rtol=1e-13, atol=0)
    assert isinstance(Rod(1*μm, 50*nm), Cylinder)
    disk = Disk(radius=200*nm, thickness=20*nm)
    assert disk.length == disk.thickness == 20*nm and disk.aspect_ratio == pytest.approx(0.05)


def test_dumbbell_inertia_parallel_axis():
    r = 50*nm
    d = Dumbbell(r)
    m_s = Sphere(r=r).m
    assert np.isclose(d.m, 2*m_s, rtol=1e-15, atol=0)
    # two touching equal spheres: I_zz = 2·(2/5) m r², I_xx = I_zz + 2 m r²
    assert np.allclose(np.diag(d.inertia_tensor), [2.8*m_s*r**2, 2.8*m_s*r**2, 0.8*m_s*r**2], rtol=1e-14, atol=0)
    u = Dumbbell(50*nm, 30*nm, separation=120*nm)
    (m1, m2), (z1, z2) = u.sphere_masses, u.sphere_positions
    assert np.isclose(m1*z1 + m2*z2, 0, atol=1e-30)
    μ = m1*m2/(m1 + m2)
    assert np.isclose(u.inertia_tensor[0, 0] - u.inertia_tensor[2, 2], μ * 120e-9**2, rtol=1e-13, atol=0)
    with pytest.raises(ValueError):
        Dumbbell(50*nm, 30*nm, separation=70*nm)


def test_dumbbell_area_and_equivalent_radii():
    """The equivalent radius is that of the sphere of the same volume; the spheres of a dumbbell keep their surfaces"""
    dumbbell = Dumbbell(50*nm, 30*nm)
    assert dumbbell.A == pytest.approx(4*π * ((50*nm)**2 + (30*nm)**2), rel=1e-13, abs=0)
    for particle, r_cubed in [
        (dumbbell, (50*nm)**3 + (30*nm)**3),
        (Spheroid(150*nm, 50*nm), 150*nm * (50*nm)**2),
        (Ellipsoid(90*nm, 70*nm, 40*nm), 90*nm * 70*nm * 40*nm),
        (Cylinder(length=400*nm, radius=50*nm), 3/4 * 400*nm * (50*nm)**2),
    ]:
        assert particle.equivalent_radius == pytest.approx(r_cubed**(1/3), rel=1e-13, abs=0)


# --------------------------------------------------------------------------------------------------
# the sphere limit is bit-identical to Sphere and Bead
# --------------------------------------------------------------------------------------------------
SPHERE_ATTRIBUTES = ['V', 'A', 'm', 'weight', 'inertia_tensor', 'α', 'n']
TRAP_ATTRIBUTES = ['α_eff', 'kx', 'ky', 'kz', 'Ωx', 'Ωy', 'Ωz', 'Γth', 'Γx', 'Γy', 'Γz', 'fth', 'Sth',
                   'σ_scattering', 'z_eq', 'x_zpf', 'U_depth', 'stiffness_tensor', 'field_noise_psd']


def sphere_like(r, **kwargs):
    return [Ellipsoid(r, r, r, **kwargs), Spheroid(r, r, **kwargs)]


@pytest.mark.parametrize('orientation', [(1, 0, 0, 0), tuple(random_quaternion())])
def test_sphere_limit_is_bit_identical_to_bead(orientation):
    bead = Bead()
    for shape in sphere_like(R0, orientation=orientation):
        for name in SPHERE_ATTRIBUTES:
            assert bitwise_equal(getattr(shape, name), getattr(bead, name)), name
        assert bitwise_equal(shape.polarisability_tensor(radiation_reaction=True),
                             bead.polarisability_tensor(radiation_reaction=True))
        assert bitwise_equal(shape.lab_polarisability_tensor(), bead.lab_polarisability_tensor())
        for args in [(GAS,), (GAS, 0.6, 1.3), (Gas(P=1e-3, T=77), 0.0, 1.0)]:
            assert bitwise_equal(shape.translational_damping_tensor(*args), bead.translational_damping_tensor(*args))
            assert bitwise_equal(shape.rotational_damping_tensor(*args[:2]), bead.rotational_damping_tensor(*args[:2]))
        t_shape, t_bead = Trap(particle=shape), Trap(bead=bead)
        for name in TRAP_ATTRIBUTES:
            assert bitwise_equal(getattr(t_shape, name), getattr(t_bead, name)), name
        assert t_shape.photon_recoil_heating_rates == t_bead.photon_recoil_heating_rates
        assert t_shape.Γj == t_bead.Γj


def test_sphere_limit_of_a_birefringent_material():
    sphere = Sphere(r=200*nm, material=M.VATERITE)
    for shape in sphere_like(200*nm, material=M.VATERITE):
        assert bitwise_equal(shape.static_polarisability_tensor(), sphere.static_polarisability_tensor())
        assert not shape.has_scalar_polarisability


def test_spheroid_approaches_the_sphere_continuously():
    sphere = Sphere(r=R0)
    near = Spheroid(R0 * (1 + 1e-7), R0)
    assert np.allclose(near.translational_damping_tensor(GAS), sphere.translational_damping_tensor(GAS), rtol=1e-6)
    assert np.allclose(near.rotational_damping_tensor(GAS), sphere.rotational_damping_tensor(GAS), rtol=1e-6)
    assert np.allclose(near.static_polarisability_tensor(), sphere.static_polarisability_tensor(), rtol=1e-6, atol=0)


# --------------------------------------------------------------------------------------------------
# polarisability
# --------------------------------------------------------------------------------------------------
def test_spheroid_polarisability_components():
    sp = Spheroid(150*nm, 50*nm)
    εr = sp.εr
    L = sp.depolarisation_factors
    α = sp.static_polarisability_tensor()
    for i in range(3):
        assert np.isclose(α[i, i], ε0 * sp.V * (εr - 1) / (1 + L[i]*(εr - 1)), rtol=1e-15, atol=0)
    assert α[2, 2] > α[0, 0] == α[1, 1]
    oblate = Spheroid(50*nm, 150*nm).static_polarisability_tensor()
    assert oblate[2, 2] < oblate[0, 0]


def test_birefringent_spheroid_aligned_axes():
    sp = Spheroid(150*nm, 100*nm, material=M.VATERITE)
    ε = np.diag(M.VATERITE.εr_tensor())
    L = sp.depolarisation_factors
    α = sp.static_polarisability_tensor()
    assert np.allclose(np.diag(α), ε0 * sp.V * (ε - 1) / (1 + np.asarray(L)*(ε - 1)), rtol=1e-14, atol=0)
    assert np.allclose(α - np.diag(np.diag(α)), 0)
    # a general (rotated) permittivity tensor: matrix form, symmetric
    R = quaternion_to_rotation_matrix(random_quaternion())
    εR = R @ M.VATERITE.εr_tensor() @ R.T
    αR = ellipsoid_polarisability(sp.V, εR, L)
    assert np.allclose(αR, αR.T, rtol=1e-13, atol=1e-13 * np.abs(αR).max())


def test_radiation_reaction_tensor_obeys_the_optical_theorem():
    sp = Spheroid(150*nm, 50*nm, orientation=random_quaternion())
    k = 2*π / sp.λ
    α_eff = sp.lab_polarisability_tensor(radiation_reaction=True)
    for e in np.eye(3):
        assert np.isclose(np.imag(e @ α_eff @ e), k**3 / (6*π*ε0) * np.linalg.norm(α_eff @ e)**2, rtol=1e-10, atol=0)
    assert np.allclose(sp.effective_polarisability_tensor(k), α_eff, rtol=1e-14, atol=0)


def test_dumbbell_polarisability():
    r = 50*nm
    α_s = Sphere(r=r).α
    far = Dumbbell(r, separation=100*μm).static_polarisability_tensor()
    assert np.allclose(np.diag(far), 2*α_s, rtol=1e-9, atol=0)
    d = Dumbbell(r)
    α = np.diag(d.static_polarisability_tensor())
    g = α_s / (4*π*ε0 * (2*r)**3)
    assert np.isclose(α[2], 2*α_s / (1 - 2*g), rtol=1e-13, atol=0)
    assert np.isclose(α[0], 2*α_s / (1 + g), rtol=1e-13, atol=0)
    assert α[2] > 2*α_s > α[0]
    # its depolarisation factors are exact for equal spheres
    L = np.array(d.depolarisation_factors)
    assert np.allclose(L, (3/8, 3/8, 1/4), rtol=1e-14, atol=0)
    assert np.allclose(α, ε0 * d.V * (d.εr - 1) / (1 + L * (d.εr - 1)), rtol=1e-13, atol=0)


def test_cylinder_uses_the_equivalent_spheroid_factors():
    c = Cylinder(length=600*nm, radius=50*nm)
    assert c.depolarisation_factors == spheroid_depolarisation_factors(6.0)
    α = c.static_polarisability_tensor()
    assert np.isclose(α[2, 2], ε0 * c.V * (c.εr - 1) / (1 + c.depolarisation_factors[2]*(c.εr - 1)), atol=0)


# --------------------------------------------------------------------------------------------------
# gas damping (Martinetz et al., Phys. Rev. E 97, 052112 (2018))
# --------------------------------------------------------------------------------------------------
ACCOMMODATIONS = [(1.0, 1.0), (0.6, 1.3), (0.0, 1.0), (1.0, 0.5)]


@pytest.mark.parametrize('αc, γs', ACCOMMODATIONS)
def test_numerical_sphere_drag_matches_table_I(αc, γs):
    s = Sphere(r=100*nm)
    Γ = friction_matrix(surface_integrals(*ellipsoid_surface_quadrature(s.r, s.r, s.r)), s.m, s.inertia_tensor, GAS, αc, γs)
    assert np.allclose(Γ[:3, :3], s.translational_damping_tensor(GAS, αc, γs), rtol=1e-13, atol=1e-13 * Γ[0, 0])
    assert np.allclose(Γ[3:, 3:], s.rotational_damping_tensor(GAS, αc), rtol=1e-12, atol=1e-12 * Γ[0, 0])
    # centrosymmetric: no rotranslational coupling (relative to Γ_cm/r)
    assert np.max(np.abs(Γ[:3, 3:])) < 1e-12 * Γ[0, 0] / s.r


@pytest.mark.parametrize('αc, γs', ACCOMMODATIONS)
@pytest.mark.parametrize('length, radius', [(400*nm, 50*nm), (20*nm, 200*nm), (100*nm, 50*nm)])
def test_cylinder_table_I_matches_the_surface_integral(length, radius, αc, γs):
    c = Cylinder(length, radius)
    numerical = c.rotranslational_friction_matrix(GAS, αc, γs)
    scale = np.max(np.abs(np.diag(numerical)))
    assert np.allclose(np.diag(numerical)[:3], np.diag(c.translational_damping_tensor(GAS, αc, γs)), rtol=1e-12, atol=0)
    assert np.allclose(np.diag(numerical)[3:], np.diag(c.rotational_damping_tensor(GAS, αc, γs)),
                       rtol=1e-12, atol=1e-14 * scale)
    off = numerical - np.diag(np.diag(numerical))
    assert np.max(np.abs(off[:3, :3])) < 1e-13 * scale
    assert np.max(np.abs(off[3:, 3:])) < 1e-13 * scale


def test_diffusion_obeys_fluctuation_dissipation_at_gamma_s_1():
    for shape in [Spheroid(150*nm, 50*nm), Ellipsoid(40*nm, 60*nm, 90*nm), Cylinder(300*nm, 40*nm),
                  Dumbbell(50*nm, 30*nm)]:
        Γ = shape.rotranslational_friction_matrix(GAS, 0.8)
        D = shape.rotranslational_diffusion_matrix(GAS, 0.8)
        T = np.zeros((6, 6))
        T[:3, :3] = shape.m * np.eye(3)
        T[3:, 3:] = shape.inertia_tensor
        assert mixed_close(D, kB * GAS.T * Γ @ T, rtol=1e-12)
        assert np.allclose(shape.translational_diffusion_tensor(GAS, 0.8) / (kB * GAS.T * shape.m * Γ[0, 0]),
                           shape.translational_damping_tensor(GAS, 0.8) / Γ[0, 0], rtol=1e-12, atol=1e-12)
        # a hot surface (γs ≠ 1) breaks the relation
        assert not mixed_close(shape.rotranslational_diffusion_matrix(GAS, 0.8, 1.5),
                               kB * GAS.T * shape.rotranslational_friction_matrix(GAS, 0.8, 1.5) @ T, rtol=1e-3)


def test_spheroid_drag_properties():
    prolate = Spheroid(300*nm, 50*nm)
    Γ = prolate.translational_damping_tensor(GAS)
    assert Γ[0, 0] == pytest.approx(Γ[1, 1], rel=1e-12) and Γ[2, 2] < Γ[0, 0]
    # specular reflection exerts no torque about the symmetry axis of a body of revolution
    assert prolate.rotational_damping_tensor(GAS, accommodation=0.0)[2, 2] == pytest.approx(0, abs=1e-12)
    assert prolate.rotational_damping_tensor(GAS, accommodation=0.0)[0, 0] > 0
    # converged quadrature
    from levisim.physics.gas_damping import ellipsoid_surface_quadrature as q
    finer = friction_matrix(surface_integrals(*q(50*nm, 50*nm, 300*nm, order=128)), prolate.m, prolate.inertia_tensor, GAS)
    T = np.diag([prolate.m] * 3 + list(np.diag(prolate.inertia_tensor)))
    assert mixed_close(prolate.rotranslational_friction_matrix(GAS) @ T, finer @ T, rtol=1e-11)


def test_damping_scales_with_gas():
    sp = Spheroid(150*nm, 50*nm)
    other = Gas(P=GAS.P * 7, T=150.0)
    ratio = gas_prefactor(other) / gas_prefactor(GAS)
    assert np.allclose(sp.translational_damping_tensor(other), ratio * sp.translational_damping_tensor(GAS), rtol=1e-13, atol=0)


@pytest.mark.parametrize('vth', [None, 500.0])
def test_near_spherical_spheroid_damps_like_the_sphere_with_and_without_a_vth_override(vth):
    """#175: the shape quadrature honours Gas(vth=...), as Sphere and Trap.Γth do"""
    gas = Gas(P=1e-4 * 100, T=300.0, vth=vth)
    r = 50*nm
    sphere, spheroid = Sphere(r=r), Spheroid(r * (1 + 1e-7), r)
    assert np.allclose(spheroid.translational_damping_tensor(gas), sphere.translational_damping_tensor(gas), rtol=1e-6)
    assert np.allclose(spheroid.rotational_damping_tensor(gas), sphere.rotational_damping_tensor(gas), rtol=1e-6)
    # the sphere's γs ≠ 1 diffusion (through gas_prefactor) scales with the same 〈v〉
    plain = Gas(P=gas.P, T=gas.T)
    diffusion, plain_diffusion = (np.diag(sphere.translational_diffusion_tensor(each, 1.0, 1.3)) for each in (gas, plain))
    assert np.allclose(diffusion / plain_diffusion, gas.vth / plain.vth, rtol=1e-13, atol=0)


def test_dumbbell_drag():
    r = 50*nm
    equal = Dumbbell(r)
    Γ = equal.rotranslational_friction_matrix(GAS)
    # translational drag is that of two independent spheres (shadowing is neglected)
    assert np.allclose(Γ[:3, :3], Sphere(r=r).translational_damping_tensor(GAS), rtol=1e-12, atol=1e-12 * Γ[0, 0])
    assert np.max(np.abs(Γ[:3, 3:])) < 1e-12 * Γ[0, 0] / r
    unequal = Dumbbell(50*nm, 30*nm).rotranslational_friction_matrix(GAS)
    assert np.max(np.abs(unequal[:3, 3:])) > 1e-3 * unequal[0, 0] / r
    integrals = Dumbbell(50*nm, 30*nm).gas_surface_integrals
    for G in integrals:
        assert np.allclose(G, G.T, atol=0)


def test_diffusion_matrix_is_positive_semidefinite():
    D = diffusion_matrix(Dumbbell(50*nm, 30*nm).gas_surface_integrals, GAS, 0.7, 1.2)
    assert np.linalg.eigvalsh(D).min() > -1e-12 * np.abs(D).max()


def ellipsoid_damping_by_adaptive_integration(a, b, c, ρ, gas, αc, γs):
    """
    Principal values of (Γ_cm, Γ_rot) of an ellipsoid from Eq. (40) of Martinetz et al. (2018), integrated over
    the directions (u, v, w) of a unit sphere: r = (au, bv, cw), n = (u/a, v/b, w/c)/s, dA = abc s dΩ with
    s² = u²/a² + v²/b² + w²/c². Lengths in units of b, one octant times 8.
    """
    a_, c_ = a / b, c / b

    def surface(f):
        def integrand(φ, w):
            u, v = np.sqrt(1 - w*w) * np.cos(φ), np.sqrt(1 - w*w) * np.sin(φ)
            s = np.sqrt((u/a_)**2 + v**2 + (w/c_)**2)
            return f(u, v, w, s) * a_ * c_
        return 8 * dblquad(integrand, 0, 1, 0, π/2, epsabs=0, epsrel=1e-10)[0]

    area = surface(lambda u, v, w, s: s)
    nn = [surface(lambda u, v, w, s: (u/a_)**2 / s), surface(lambda u, v, w, s: v**2 / s),
          surface(lambda u, v, w, s: (w/c_)**2 / s)]
    # (r × n)_x = vw (b/c - c/b)/s and its cyclic permutations
    rn = [surface(lambda u, v, w, s: (v*w * (1/c_ - c_))**2 / s), surface(lambda u, v, w, s: (w*u * (c_/a_ - a_/c_))**2 / s),
          surface(lambda u, v, w, s: (u*v * (a_ - 1/a_))**2 / s)]
    # -(r̂²)_xx = y² + z²
    r2 = [surface(lambda u, v, w, s: (v**2 + (c_*w)**2) * s), surface(lambda u, v, w, s: ((c_*w)**2 + (a_*u)**2) * s),
          surface(lambda u, v, w, s: ((a_*u)**2 + v**2) * s)]
    c1 = 4 - 3*αc + π*αc*γs/2
    flux = gas.P * np.sqrt(gas.m / (2*π * kB * gas.T))
    m = ρ * (4/3)*π * a*b*c
    I = m/5 * np.array([b*b + c*c, c*c + a*a, a*a + b*b])
    return flux * b**2 * (c1 * np.array(nn) + αc * area) / m, flux * b**4 * (c1 * np.array(rn) + αc * np.array(r2)) / I


@pytest.mark.parametrize('αc, γs', [(1.0, 1.0), (0.6, 1.3)])
def test_triaxial_ellipsoid_damping_matches_an_adaptive_integral_axis_by_axis(αc, γs):
    ellipsoid = Ellipsoid(40*nm, 60*nm, 90*nm)
    gas = Gas(P=1*mbar)
    Γ_cm, Γ_rot = ellipsoid_damping_by_adaptive_integration(40*nm, 60*nm, 90*nm, ellipsoid.ρ, gas, αc, γs)
    for actual, expected in ((ellipsoid.translational_damping_tensor(gas, αc, γs), Γ_cm),
                             (ellipsoid.rotational_damping_tensor(gas, αc, γs), Γ_rot)):
        np.testing.assert_allclose(actual, np.diag(expected), rtol=1e-8, atol=1e-10 * expected.max())
    if (αc, γs) != (1.0, 1.0):
        return
    # the longer the axis, the smaller the face it moves: 9689, 7026 and 5327 1/s
    assert Γ_cm[0] > Γ_cm[1] > Γ_cm[2]
    # a Trap turns both tensors into the laboratory frame of a tilted particle
    axis, angle = np.array([1, -2, 0.5]) / np.sqrt(5.25), 0.7
    trap = Trap(particle=Ellipsoid(40*nm, 60*nm, 90*nm, orientation=axis_angle_quaternion(axis, angle)), gas=gas)
    R = Rotation.from_rotvec(angle * axis).as_matrix()
    for actual, by_axis, principal in ((trap.Γth_tensor, trap.Γth_j, Γ_cm), (trap.Γrot_tensor, trap.Γrot_j, Γ_rot)):
        lab = R @ np.diag(principal) @ R.T
        np.testing.assert_allclose(actual, lab, rtol=1e-8, atol=1e-10 * principal.max())
        np.testing.assert_allclose(list(by_axis.values()), np.diag(lab), rtol=1e-8)
    assert trap.Γth == pytest.approx(Γ_cm.mean(), rel=1e-8)


@pytest.mark.parametrize('semi_axes', [(500, 350, 15), (12, 200, 50)])
def test_flat_ellipsoid_damping_is_converged(semi_axes):
    """Specular reflection sees only the narrow rim of a flat body that moves in its plane, the hardest case of the quadrature"""
    a, b, c = np.array(semi_axes) * nm
    ellipsoid, gas = Ellipsoid(a, b, c), Gas(P=1*mbar)
    Γ_cm, Γ_rot = ellipsoid_damping_by_adaptive_integration(a, b, c, ellipsoid.ρ, gas, 0.0, 1.0)
    np.testing.assert_allclose(np.diag(ellipsoid.translational_damping_tensor(gas, 0.0)), Γ_cm, rtol=1e-8)
    np.testing.assert_allclose(np.diag(ellipsoid.rotational_damping_tensor(gas, 0.0)), Γ_rot, rtol=1e-8)
    # the names of the axes do not matter
    for order in ((1, 2, 0), (2, 0, 1), (1, 0, 2)):
        turned = Ellipsoid(*np.array([a, b, c])[list(order)])
        np.testing.assert_allclose(np.diag(turned.translational_damping_tensor(gas, 0.0)), Γ_cm[list(order)], rtol=1e-8)


@pytest.mark.parametrize('separation', [None, 120*nm])
def test_unequal_dumbbell_damping_is_that_of_two_independent_spheres(separation):
    """
    Two spheres on a massless rod in Newton's equations: sphere i moves with V + ω z_i across the rod, feels the
    drag -ζ_i (V + ω z_i) and the torque -ζr_i ω, and its drag turns the dumbbell with the arm z_i
    """
    gas = Gas(P=1*mbar)
    r = np.array([50*nm, 30*nm])
    dumbbell = Dumbbell(*r, separation=separation)
    ρ, d = dumbbell.ρ, dumbbell.separation
    m, z = ρ * (4/3)*π * r**3, np.zeros(2)
    z[:] = -m[1] * d / m.sum(), m[0] * d / m.sum()
    flow = gas.P * np.sqrt(8 * gas.m / (π * kB * gas.T))                 # m_g〈v〉n
    ζ, ζr = m * (1 + π/8) * flow / (ρ * r), (2/5) * m * r**2 * (5/4) * flow / (ρ * r)
    M, I_across, I_along = m.sum(), ((2/5) * m * r**2 + m * z**2).sum(), ((2/5) * m * r**2).sum()
    Γ = dumbbell.rotranslational_friction_matrix(gas)
    # the pair (P_x, J_y); (P_y, J_x) has the opposite coupling
    expected = np.array([[ζ.sum() / M, (ζ * z).sum() / I_across], [(ζ * z).sum() / M, (ζr + ζ * z**2).sum() / I_across]])
    np.testing.assert_allclose(Γ[np.ix_([0, 4], [0, 4])], expected, rtol=1e-10)
    np.testing.assert_allclose(Γ[np.ix_([1, 3], [1, 3])], expected * [[1, -1], [-1, 1]], rtol=1e-10)
    assert Γ[2, 2] == pytest.approx(ζ.sum() / M, rel=1e-10)
    assert Γ[5, 5] == pytest.approx(ζr.sum() / I_along, rel=1e-10)
    if separation is None:
        assert (Γ[0, 0], Γ[4, 4]) == pytest.approx((9147.6, 10245.0), rel=1e-5)
        # decay rates of the coupled motion
        assert sorted(np.linalg.eigvals(expected)) == pytest.approx([8105.5, 11287.1], rel=1e-5)


# --------------------------------------------------------------------------------------------------
# the gas state: pressure from a damping rate, vacuum, values without meaning
# --------------------------------------------------------------------------------------------------
GAS_PARTICLES = {
    'sphere': Sphere(r=75*nm),
    'spherical ellipsoid': Ellipsoid(75*nm, 75*nm, 75*nm),
    'prolate': Spheroid(150*nm, 50*nm),
    'oblate': Spheroid(20*nm, 100*nm),
    'tilted ellipsoid': Ellipsoid(100*nm, 60*nm, 40*nm, orientation=body_axis_to_quaternion((1, 2, 3))),
    'cylinder': Cylinder(720*nm, 56*nm),
    'dumbbell': Dumbbell(50*nm, 30*nm),
    'tabulated': TabulatedParticle.from_particle(Spheroid(150*nm, 50*nm), gas=GAS),
}


@pytest.mark.parametrize('vth', [None, 500.0])
@pytest.mark.parametrize('name', GAS_PARTICLES)
def test_gas_from_damping_gives_every_particle_the_damping_asked_for(name, vth):
    particle = GAS_PARTICLES[name]
    gas = Gas.from_damping(10*Hz, particle, T=290.0, vth=vth)
    assert (gas.T, gas.override_vth) == (290.0, vth)
    assert Trap(particle=particle, gas=gas).Γth == pytest.approx(10*Hz, rel=1e-12)
    assert Gas.from_damping(0.0, particle).P == 0


def test_gas_from_damping_of_a_dumbbell_of_equal_spheres_is_that_of_one_sphere():
    """Twice the drag of one sphere (no shadowing) and twice its mass"""
    dumbbell, sphere = Dumbbell(85*nm), Sphere(r=85*nm)
    assert Gas.from_damping(10*Hz, dumbbell).P == pytest.approx(Gas.from_damping(10*Hz, sphere).P, rel=1e-10, abs=0)
    # a tabulated particle needs no volume, and says so when it has no damping to invert
    table = TabulatedParticle.from_particle(dumbbell, gas=GAS, volume=None)
    assert Gas.from_damping(10*Hz, table).P == pytest.approx(Gas.from_damping(10*Hz, sphere).P, rel=1e-10, abs=0)
    with pytest.raises(NotImplementedError, match='no translational damping'):
        Gas.from_damping(10*Hz, TabulatedParticle.from_particle(dumbbell))


@pytest.mark.parametrize('T', [300.0, 0.0])
@pytest.mark.parametrize('name', GAS_PARTICLES)
def test_vacuum_damps_nothing_and_its_trap_can_be_printed(name, T):
    particle, vacuum = GAS_PARTICLES[name], Gas(P=0.0, T=T)
    for method in ('translational_damping_tensor', 'rotational_damping_tensor',
                   'translational_diffusion_tensor', 'rotational_diffusion_tensor'):
        assert np.array_equal(getattr(particle, method)(vacuum), np.zeros((3, 3))), method
    trap = Trap(particle=particle, gas=vacuum, Γ_fbx=0.0, Γ_fby=0.0)
    assert trap.Γth == 0 and trap.Γrot_j == {'α': 0.0, 'β': 0.0, 'γ': 0.0}
    assert vacuum.number_density == 0 and trap.collision_time == np.inf
    assert trap.τj == {'x': np.inf, 'y': np.inf, 'z': np.inf} == trap.Q
    assert 'τz = inf ms' in trap.info_str


@pytest.mark.parametrize('kwargs', [
    {'P': -1e-4}, {'P': np.nan}, {'P': np.inf}, {'T': -1.0}, {'T': 0.0}, {'T': np.nan}, {'m': 0.0}, {'m': -m_air},
    {'d': 0.0}, {'vth': -500.0},
])
def test_gas_refuses_a_state_without_meaning(kwargs):
    with pytest.raises(ValueError):
        Gas(**kwargs)
    # an edit is refused as well, and leaves the gas as it was
    gas = Gas()
    (name, value), = kwargs.items()
    attribute = 'override_vth' if name == 'vth' else name
    with pytest.raises(ValueError):
        setattr(gas, attribute, value)
    assert getattr(gas, attribute) == getattr(Gas(), attribute)


@pytest.mark.parametrize('αc, γs', [(-0.5, 1.0), (1.5, 1.0), (np.nan, 1.0), (1.0, -0.1), (0.5, np.nan)])
@pytest.mark.parametrize('name', [name for name in GAS_PARTICLES if name != 'tabulated'])
def test_every_shape_refuses_a_meaningless_accommodation_or_surface_temperature(name, αc, γs):
    for method in ('translational_damping_tensor', 'rotational_damping_tensor',
                   'translational_diffusion_tensor', 'rotational_diffusion_tensor'):
        with pytest.raises(ValueError, match='accommodation|surface temperature'):
            getattr(GAS_PARTICLES[name], method)(GAS, αc, γs)


# --------------------------------------------------------------------------------------------------
# translational trapping of anisotropic particles
# --------------------------------------------------------------------------------------------------
@pytest.mark.parametrize('axis', [(0, 1, 0), (1, 0, 0), (0, 0, 1), (1, 1, 1)])
def test_spheroid_trap_uses_the_projected_polarisability(axis):
    sp = Spheroid(120*nm, 60*nm, orientation=body_axis_to_quaternion(axis))
    trap = Trap(particle=sp)
    tw = trap.tweezer
    e = np.array([0.0, 1.0, 0.0])
    α_eff = e @ sp.lab_polarisability_tensor(radiation_reaction=False) @ e
    expected = np.complex128(e @ sp.effective_polarisability_tensor(tw.k) @ e)
    assert trap.α_eff == pytest.approx(expected, rel=1e-15, abs=0)
    assert trap.α_eff.real == pytest.approx(α_eff, rel=1e-3, abs=0)
    for j, w in zip('xyz', (tw.wx0, tw.wy0, tw.wz0)):
        assert trap.Ωj[j] == pytest.approx(np.sqrt(trap.α_eff.real * tw.E0**2 / w**2 / sp.m), rel=1e-14)
    # the closed-form stiffness at the focus equals the finite-difference Hessian of the force
    numerical = super(type(tw), tw).stiffness(np.array([1e-12, 0, 0]), sp)
    assert np.allclose(np.diag(numerical), np.diag(tw.stiffness(None, sp)), rtol=1e-6, atol=0)


def test_spheroid_aligned_with_the_polarisation_is_trapped_more_stiffly():
    along = Trap(particle=Spheroid(120*nm, 60*nm, orientation=body_axis_to_quaternion((0, 1, 0))))
    across = Trap(particle=Spheroid(120*nm, 60*nm, orientation=body_axis_to_quaternion((1, 0, 0))))
    ratio = along.Ωx / across.Ωx
    α = Spheroid(120*nm, 60*nm).static_polarisability_tensor()
    assert ratio == pytest.approx(np.sqrt(α[2, 2] / α[0, 0]), rel=1e-4)          # up to the radiation reaction, 4e-5
    assert ratio > 1


@pytest.mark.parametrize('make', [
    lambda λ: Spheroid(120*nm, 60*nm, material=M.FUSED_SILICA, λ=λ),
    lambda λ: Ellipsoid(120*nm, 80*nm, 60*nm, material=M.FUSED_SILICA, λ=λ),
    lambda λ: Cylinder(240*nm, 60*nm, material=M.FUSED_SILICA, λ=λ),
    lambda λ: Dumbbell(60*nm, 40*nm, material=M.FUSED_SILICA, λ=λ),
], ids=['Spheroid', 'Ellipsoid', 'Cylinder', 'Dumbbell'])
def test_every_shape_responds_at_the_wavelength_of_its_tweezer(make):
    """The index of fused silica falls from 1.4496 at 1064 nm to 1.4440 at 1550 nm, which lowers α by 1.0 to 1.2 %"""
    made_at_1064, made_at_1550 = make(1064*nm), make(1550*nm)
    α = np.diag(made_at_1064.static_polarisability_tensor(1550*nm))
    np.testing.assert_allclose(α, np.diag(made_at_1550.static_polarisability_tensor()), rtol=1e-13)
    assert np.all(α < 0.991 * np.diag(made_at_1064.static_polarisability_tensor()))
    in_the_trap = [Trap(particle=particle, tweezer=Tweezer(λ=1550*nm)).α_eff for particle in (made_at_1064, made_at_1550)]
    assert in_the_trap[0] == pytest.approx(in_the_trap[1], rel=1e-13, abs=0)


@pytest.mark.parametrize('particle', [
    Spheroid(120*nm, 60*nm, orientation=TILT), Sphere(r=70*nm, material=M.VATERITE, orientation=TILT),
], ids=['spheroid', 'birefringent sphere'])
def test_cross_sections_of_a_tilted_particle_are_the_far_field_power_of_its_dipole(particle):
    """
    σ = k⁴/(16π²ε0²) ∮ (|p|² - |n·p|²) dΩ, where the dipole p = α·ŷ per unit field of the light is not along its
    polarisation y. σ_Rayleigh takes the static α, σ_scattering the one with radiation reaction, and a lossless
    particle takes from the beam what it scatters
    """
    trap = Trap(particle=particle)
    k, R = trap.tweezer.k, quaternion_to_rotation_matrix(TILT)
    if isinstance(particle, Spheroid):
        α = np.diag(particle.static_polarisability_tensor())
    else:
        εr = np.diag(M.VATERITE.εr_tensor())
        α = 4*π*ε0 * particle.r**3 * (εr - 1) / (εr + 2)

    # directions n = (sinθ cosφ, sinθ sinφ, cosθ), Gauss-Legendre in cosθ: exact for the pattern of a dipole
    cosθ, weight = np.polynomial.legendre.leggauss(4)
    cosθ, φ = np.meshgrid(cosθ, np.arange(8) * π/4, indexing='ij')
    n = np.stack([np.sqrt(1 - cosθ**2) * np.cos(φ), np.sqrt(1 - cosθ**2) * np.sin(φ), cosθ], axis=-1)

    def σ(α_body):
        p = R @ np.diag(α_body) @ R.T @ [0, 1, 0]
        pattern = np.vdot(p, p).real - np.abs(n @ p)**2
        return k**4 / (16*π**2 * ε0**2) * np.sum(weight[:, None] * π/4 * pattern)

    assert trap.σ_Rayleigh == pytest.approx(σ(α), rel=1e-11, abs=0)
    assert trap.σ_scattering == pytest.approx(σ(α / (1 - 1j * k**3 * α / (6*π*ε0))), rel=1e-11, abs=0)
    assert trap.σ_scattering == pytest.approx(trap.σ_extinction, rel=1e-11, abs=0)


def test_recoil_coefficients_generalise():
    tw = Trap().tweezer
    along = Spheroid(120*nm, 60*nm, orientation=body_axis_to_quaternion((0, 1, 0)))
    _, c = tw.recoil_coefficients(along)
    c_z = 2 + 5 * (1 - 1 / (tw.k * tw.zR))**2  # the photons of the focus carry ħ(k - 1/zR)
    assert np.allclose(c, [2, 1, c_z], rtol=1e-12, atol=0)
    # the dipole p = α·ŷ of a tilted spheroid is neither along its axis nor along y, and c_j = 2 - p_j²/p²
    tilted = Spheroid(120*nm, 60*nm, orientation=body_axis_to_quaternion((1, 2, 0)))
    _, c = tw.recoil_coefficients(tilted)
    across, _, along_the_axis = np.diag(tilted.static_polarisability_tensor())
    p = np.array([2/5 * (along_the_axis - across), across + 4/5 * (along_the_axis - across)])
    assert np.allclose(c[:2], 2 - p**2 / (p @ p), rtol=2e-5, atol=0)
    assert np.isclose(c.sum(), 3 + c_z, rtol=1e-12, atol=0)
    assert np.allclose(np.diag(tw.noise(tilted)) / np.diag(tw.noise(tilted))[2], c / c[2], rtol=1e-12, atol=0)


def test_tilted_spheroid_gas_damping_per_axis():
    sp = Spheroid(300*nm, 50*nm, orientation=body_axis_to_quaternion((1, 0, 0)))
    trap = Trap(particle=sp)
    body = sp.translational_damping_tensor(trap.gas)
    assert trap.Γth_j['x'] == pytest.approx(body[2, 2], rel=1e-14, abs=0)
    assert trap.Γth_j['y'] == pytest.approx(body[0, 0], rel=1e-14, abs=0)
    assert trap.Γth == pytest.approx(np.trace(body) / 3, rel=1e-14, abs=0)
    assert trap.Sth_j['x'] == pytest.approx(2 * sp.m * kB * trap.gas.T * trap.Γth_j['x'], rel=1e-14, abs=0)


def test_anisotropic_particle_in_multitrap_and_simulation():
    from levisim import MultiTrap
    from levisim.simulation import FreeSpaceSimulation
    sp = Spheroid(100*nm, 50*nm, orientation=body_axis_to_quaternion((1, 0, 0)))
    with warnings.catch_warnings():
        warnings.simplefilter('ignore')
        mtrap = MultiTrap(num_traps=1, Cartesian_axes_per_trap=3, beads=[sp])
    trap = mtrap.traps[0]
    for label in mtrap.labels:
        assert mtrap.dimensions[label].Γ == trap.Γth_j[label[0]]
    sim = FreeSpaceSimulation(trap=Trap(particle=sp), num_samples=200, seed=1, backend='numpy')
    S = sim.noise_spectral_densities()
    t = sim.trap
    assert np.array_equal(S[:3], [t.Sth_j['x'], t.Sth_j['y'], t.Sth_j['z']])
    assert S[0] != S[1]


def test_birefringent_sphere_in_a_trap_is_scalar():
    trap = Trap(particle=Sphere(r=100*nm, material=M.VATERITE))
    assert np.ndim(trap.α_eff) == 0 and np.ndim(trap.kx) == 0
    no2 = M.VATERITE.εr_tensor()[0, 0]
    # optic axis (body z) is along the lab z: the y-polarised light sees n_o, so α_eff (with its radiation reaction,
    # which lowers the real part by 1.9e-3 here) is that of an isotropic sphere of index n_o
    ordinary = Sphere(r=100*nm, material=M.VATERITE.replace(name='o', permittivity=no2))
    assert abs(trap.α_eff - Trap(particle=ordinary).α_eff) < 1e-12 * abs(trap.α_eff)
    assert trap.α_eff.real == pytest.approx(ordinary.α, rel=2e-3, abs=0)


# --------------------------------------------------------------------------------------------------
# TabulatedParticle
# --------------------------------------------------------------------------------------------------
def test_tabulated_round_trip_of_a_spheroid():
    sp = Spheroid(150*nm, 50*nm, orientation=body_axis_to_quaternion((1, 1, 0)), charge=3)
    tab = TabulatedParticle.from_particle(sp, gas=GAS)
    assert tab.m == sp.m and tab.V == sp.V and tab.A == sp.A and tab.charge == 3
    assert np.array_equal(tab.inertia_tensor, sp.inertia_tensor)
    assert np.array_equal(tab.static_polarisability_tensor(), sp.static_polarisability_tensor())
    assert np.array_equal(tab.translational_damping_tensor(GAS), sp.translational_damping_tensor(GAS))
    other = Gas(P=3e-3, T=200)
    assert np.allclose(tab.rotational_damping_tensor(other), sp.rotational_damping_tensor(other), rtol=1e-13, atol=0)
    t_tab, t_sp = Trap(particle=tab), Trap(particle=sp)
    for name in ['α_eff', 'kx', 'Ωx', 'Ωy', 'Ωz', 'Γx', 'Γy', 'Γz']:
        assert np.array_equal(getattr(t_tab, name), getattr(t_sp, name)), name
    again = TabulatedParticle(**tab.to_dict())
    for name in ['m', 'V', 'A', 'inertia_tensor', 'α', 'orientation']:
        assert np.array_equal(getattr(again, name), getattr(tab, name)), name
    assert np.array_equal(again.translational_damping_tensor(other), tab.translational_damping_tensor(other))
    with pytest.raises(ValueError):
        tab.translational_damping_tensor(GAS, accommodation=0.5)


@pytest.mark.parametrize('reference', [GAS, Gas(P=1.0, T=250.0, m=4.65e-26, vth=450.0)])
@pytest.mark.parametrize('gas', [Gas(P=2.0, T=77.0, m=6.6465e-27), Gas(P=5e-2, T=300.0, vth=500.0), GAS])
def test_tabulated_damping_and_diffusion_follow_the_gas(gas, reference):
    """Pressure, temperature, molecular mass (helium) and a mean speed given by hand, between any two gases"""
    spheroid = Spheroid(150*nm, 50*nm)
    αc, γs = 0.8, 1.3
    tabulated = TabulatedParticle.from_particle(spheroid, gas=reference, accommodation=αc, surface_temperature_ratio=γs)
    for table in (tabulated, TabulatedParticle(**tabulated.to_dict())):
        for method in ('translational_damping_tensor', 'rotational_damping_tensor',
                       'translational_diffusion_tensor', 'rotational_diffusion_tensor'):
            expected = np.diag(getattr(spheroid, method)(gas, αc, γs))
            np.testing.assert_allclose(np.diag(getattr(table, method)(gas, αc, γs)), expected, rtol=1e-12, err_msg=method)
    # the mean speed stays that of the temperature unless it was given
    assert TabulatedParticle(**tabulated.to_dict()).damping_gas.override_vth == reference.override_vth
    with pytest.raises(ValueError, match='P > 0'):
        TabulatedParticle.from_particle(spheroid, gas=Gas(P=0.0))


def test_tabulated_wavelength_table():
    s = Sphere(r=100*nm, material=M.FUSED_SILICA)
    λs = np.linspace(800, 1600, 9) * nm
    tab = TabulatedParticle.from_particle(s, wavelengths=λs)
    for λ in λs:
        assert np.array_equal(tab.static_polarisability_tensor(λ), s.static_polarisability_tensor(λ))
    λ = 1064*nm
    assert np.allclose(tab.static_polarisability_tensor(λ), s.static_polarisability_tensor(λ), rtol=1e-4, atol=0)
    assert tab.wavelength_range == (λs[0], λs[-1])
    with pytest.raises(ValueError, match='outside'):
        tab.static_polarisability_tensor(2000*nm)


def test_an_absorbing_table_is_interpolated_linearly_and_stays_absorbing():
    α = np.array([(1 + 0.10j) * np.diag([1.0, 1.0, 2.0]), (2 + 0.60j) * np.diag([1.0, 1.0, 2.0])]) * 1e-32
    table = {'λ': [1.0*μm, 1.2*μm], 'α': α}
    particle = TabulatedParticle(mass=1e-18, inertia=[1e-33, 1e-33, 1.5e-33], polarisability=table)
    between = np.diag(particle.static_polarisability_tensor(1.05*μm))
    np.testing.assert_allclose(between, np.diag(0.75 * α[0] + 0.25 * α[1]), rtol=1e-13)
    assert np.all(between.imag > 0)


def test_tabulated_callable_and_constant_inputs():
    α0 = Sphere().α
    tab = TabulatedParticle(mass=1e-18, inertia=[1, 1, 1.5], polarisability=lambda λ: α0 * (1064*nm / λ))
    assert tab.static_polarisability_tensor(532*nm)[0, 0] == pytest.approx(2*α0, rel=1e-12, abs=0)
    constant = TabulatedParticle(mass=1e-18, inertia=1.0, polarisability=α0)
    assert np.array_equal(constant.static_polarisability_tensor(), α0 * np.eye(3))
    with pytest.raises(ValueError, match='no volume'):
        _ = constant.V


@pytest.mark.parametrize('kwargs, message', [
    ({'mass': -1}, 'mass'),
    ({'inertia': [[1, 0.5, 0], [0, 1, 0], [0, 0, 1]]}, 'symmetric'),
    ({'inertia': [1, 1, -1]}, 'positive definite'),
    ({'inertia': [1, 1, 3]}, 'triangle'),
    ({'polarisability': np.array([[1, 0.3, 0], [0, 1, 0], [0, 0, 1]]) * 1e-32}, 'symmetric'),
    ({'polarisability': np.diag([1, 1, 1 - 0.1j]) * 1e-32}, 'passive'),
    ({'polarisability': np.ones((2, 2))}, '3×3'),
    ({'polarisability': {'λ': [1e-6, 0.9e-6], 'α': np.zeros((2, 3, 3))}}, 'increasing'),
    ({'translational_damping': np.eye(3)}, 'damping_gas'),
    ({'translational_damping': -np.eye(3), 'damping_gas': GAS}, 'non-negative'),
    ({'volume': 0.0}, 'volume'),
])
def test_tabulated_validation(kwargs, message):
    arguments = {'mass': 1e-18, 'inertia': [1e-33, 1e-33, 1.5e-33], 'polarisability': 1e-32}
    arguments.update(kwargs)
    with pytest.raises(ValueError, match=message):
        TabulatedParticle(**arguments)


def test_info_strings():
    for particle in [Spheroid(100*nm, 50*nm), Ellipsoid(1e-7, 2e-7, 3e-7), Cylinder(4e-7, 5e-8), Disk(2e-7, 2e-8),
                     Dumbbell(5e-8, 3e-8), TabulatedParticle.from_particle(Spheroid(100*nm, 50*nm))]:
        text = particle.info_str
        assert type(particle).__name__ in text and 'mass' in text


def test_dumbbell_depolarisation_factors_are_those_of_a_weakly_polarisable_body():
    """
    The factors depend on the geometry alone (they also serve as demagnetising factors): they are the
    same for a material with any optical response or none, and those of two coupled dipoles for εr → 1,
    1/(εr - 1) + L_i = ε0 V/α_i
    """
    dimensions = (60*nm, 40*nm, 130*nm)
    contrast = 1e-4
    faint = Dumbbell(*dimensions, material=M.FUSED_SILICA.replace(name='faint', permittivity=1 + contrast))
    L = ε0 * faint.V / np.diag(faint.static_polarisability_tensor()) - 1 / contrast
    vacuum_like = M.FUSED_SILICA.replace(name='vacuum-like', permittivity=1.0)
    for material in (vacuum_like, M.FUSED_SILICA, M.SILICON, M.VATERITE, M.BISMUTH):
        assert np.allclose(Dumbbell(*dimensions, material=material).depolarisation_factors, L, rtol=1e-6, atol=0)
    # touching ones too, and each sphere's own 1/3 when they are far apart
    assert np.allclose(Dumbbell(60*nm, separation=1).depolarisation_factors, 1/3, rtol=1e-14, atol=0)


# --------------------------------------------------------------------------------------------------
# editing the dimensions in place
# --------------------------------------------------------------------------------------------------
@pytest.mark.parametrize('particle, edits, expected', [
    (Spheroid(100*nm, 50*nm), {'a_axial': 200*nm}, Spheroid(200*nm, 50*nm)),
    (Spheroid(100*nm, 50*nm), {'b_equatorial': 80*nm}, Spheroid(100*nm, 80*nm)),
    (Ellipsoid(100*nm, 50*nm, 70*nm), {'a': 90*nm, 'c': 40*nm}, Ellipsoid(90*nm, 50*nm, 40*nm)),
    (Cylinder(400*nm, 50*nm), {'length': 300*nm, 'radius': 60*nm}, Cylinder(300*nm, 60*nm)),
    (Disk(200*nm, 20*nm), {'radius': 150*nm}, Disk(150*nm, 20*nm)),
    (Dumbbell(50*nm), {'r1': 100*nm, 'r2': 100*nm}, Dumbbell(100*nm)),
    (Dumbbell(50*nm, 40*nm), {'r1': 45*nm}, Dumbbell(45*nm, 40*nm, separation=85*nm)),
    (Dumbbell(50*nm, 40*nm, separation=120*nm), {'separation': 150*nm, 'r2': 90*nm}, Dumbbell(50*nm, 90*nm, 150*nm)),
], ids=lambda value: type(value).__name__ if isinstance(value, Particle) else '-'.join(value))
def test_in_place_edits_give_the_particle_of_the_new_dimensions(particle, edits, expected):
    def properties(p):
        return (p.V, p.A, p.m, p.inertia_tensor, p.static_polarisability_tensor(), p.depolarisation_factors,
                p.equivalent_radius, p.translational_damping_tensor(GAS), tuple(p.dimensions.values()))

    _, _, _, inertia, *_ = properties(particle)  # every cached property has been used once
    for name, value in edits.items():
        setattr(particle, name, value)
    for quantity, fresh in zip(properties(particle), properties(expected), strict=True):
        assert np.allclose(quantity, fresh, rtol=1e-14, atol=0)
    assert not np.allclose(particle.inertia_tensor, inertia, rtol=0.1, atol=0)


def test_the_semi_axes_of_a_spheroid_are_one_pair():
    s = Spheroid(100*nm, 50*nm)
    assert (s.a_axial, s.b_equatorial) == (100*nm, 50*nm) and s.semi_axes == (s.a, s.b, s.c) == (50*nm, 50*nm, 100*nm)
    s.a_axial = 200*nm
    assert s.semi_axes == (50*nm, 50*nm, 200*nm)
    # V = 4/3 π a b² and I_⊥ = m (a² + b²)/5 of the new body
    assert np.isclose(s.V, 4/3 * π * 200*nm * (50*nm)**2, rtol=1e-14, atol=0)
    assert np.isclose(s.inertia_tensor[0, 0], s.m * (200**2 + 50**2) * nm**2 / 5, rtol=1e-14, atol=0)
    # .a is not the constructor's a: what to set instead is said
    for name in 'abc':
        with pytest.raises(AttributeError, match=r'set b_equatorial \(= a = b\) or a_axial'):
            setattr(s, name, 80*nm)
    assert s.semi_axes == (50*nm, 50*nm, 200*nm)


def test_overlapping_spheres_are_refused_when_a_dumbbell_is_edited():
    d = Dumbbell(50*nm, 50*nm, separation=110*nm)
    for name, value in (('r1', 70*nm), ('r2', 70*nm), ('separation', 90*nm), ('r1', -50*nm)):
        with pytest.raises(ValueError, match='overlapping|positive'):
            setattr(d, name, value)
        assert d.dimensions == {'r1': 50*nm, 'r2': 50*nm, 'separation': 110*nm}
    d.separation = None  # touching from here on
    d.r1 = 70*nm
    assert d.separation == 70*nm + 50*nm


# --------------------------------------------------------------------------------------------------
# particles in a surrounding medium (FocussingOptics, n = 1.000273 by default)
# --------------------------------------------------------------------------------------------------
def with_radiation_reaction(α, optics):
    """(α⁻¹ - i k³/(6πε0 ε_m) 𝟙)⁻¹ of a 3×3 α in the medium of `optics`"""
    return np.linalg.inv(np.linalg.inv(α) - 1j * optics.k**3 / (6*π*ε0*optics.n**2) * np.eye(3))


@pytest.mark.parametrize('n', [1.000273, 1.33, 1.518])
@pytest.mark.parametrize('material', [M.FUSED_SILICA, M.SILICON, M.VATERITE], ids=lambda m: m.name)
def test_shapes_in_a_medium_respond_to_their_contrast_with_it(n, material):
    """
    Bohren and Huffman (1983), Eq. (5.32), for an ellipsoid, and two point dipoles of Eq. (5.15)
    coupled by their near field in the medium for touching spheres:
    α_∥ = 2α_s/(1 - 2α_s/(4πε0ε_m d³)), α_⊥ = 2α_s/(1 + α_s/(4πε0ε_m d³))
    """
    optics = FocussingOptics(n=n)
    ε, ε_m = np.diag(material.εr(1064*nm) * np.eye(3)), n**2
    a, b, c = 45*nm, 62*nm, 98*nm
    L = np.array(depolarisation_factors(a, b, c))
    ellipsoid = (4/3)*π*a*b*c * ε0*ε_m * (ε - ε_m) / (ε_m + L * (ε - ε_m))
    r, d = 50*nm, 100*nm
    single = 4*π*ε0*ε_m * r**3 * (ε - ε_m) / (ε + 2*ε_m)
    dumbbell = 2*single / (1 - np.array([-1, -1, 2]) * single / (4*π*ε0*ε_m * d**3))
    orientation = np.array([0.8, 0.3, -0.4, 0.2]) / np.linalg.norm([0.8, 0.3, -0.4, 0.2])
    R = quaternion_to_rotation_matrix(orientation)
    for particle, α in [(Ellipsoid(a, b, c, material=material, orientation=orientation), ellipsoid),
                        (Dumbbell(r, material=material, orientation=orientation), dumbbell)]:
        expected = with_radiation_reaction(R @ np.diag(α) @ R.T, optics)[0, 0]
        assert optics._resolve_polarisability(particle=particle) == pytest.approx(expected, rel=1e-9, abs=0)


def test_tabulated_polarisability_is_used_as_given_in_air_and_refused_in_water():
    """
    The table is the only thing levisim knows about the particle: at the default index of FocussingOptics
    neither its volume nor its material replaces it, and in a dense medium it says nothing
    """
    α_body = np.array([[2.4e-32, 0.3e-32, 0], [0.3e-32, 8.3e-32 + 1.1e-33j, 0], [0, 0, 3.1e-32 + 2e-34j]])
    orientation = np.array([0.8, 0.3, -0.4, 0.2]) / np.linalg.norm([0.8, 0.3, -0.4, 0.2])
    R = quaternion_to_rotation_matrix(orientation)
    given = {'mass': 3e-18, 'inertia': [1e-33, 2e-33, 2.5e-33], 'polarisability': α_body, 'orientation': orientation}
    optics, water = FocussingOptics(), FocussingOptics(n=1.33)
    expected = with_radiation_reaction(R @ α_body @ R.T, optics)[0, 0]
    ramp = np.linspace(1e12, 3e12, 5)        # a linear intensity: the central differences are exact
    slope = (ramp[1] - ramp[0]) / (30*nm)
    for extra in ({}, {'volume': 1e-21, 'material': M.SILICON}):
        particle = TabulatedParticle(**given, **extra)
        assert optics._resolve_polarisability(particle=particle) == pytest.approx(expected, rel=1e-12, abs=0)
        force = optics.F_gradient(ramp, 30*nm, particle=particle)
        np.testing.assert_allclose(force, expected.real * slope / (2 * optics.Y_admittance), rtol=1e-12)
        with pytest.raises(ValueError, match='in a medium with ε_m = 1.769'):
            water.F_gradient(ramp, 30*nm, particle=particle)
    # a particle and its table agree to the index of air (n² - 1 = 5.5e-4)
    source = Ellipsoid(40*nm, 40*nm, 200*nm, material=M.SILICON, orientation=body_axis_to_quaternion((1, 0, 0)))
    np.testing.assert_allclose(
        optics.F_gradient(ramp, 30*nm, particle=TabulatedParticle.from_particle(source)),
        optics.F_gradient(ramp, 30*nm, particle=source), rtol=3e-4,
    )
