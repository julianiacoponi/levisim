"""
Independent numerical check of the eddy-current damping of a conducting sphere (owner decision 17)

EddyCurrentDamping uses γ = (2π/15) σ R⁵ JᵀJ, i.e. Γ = σR²JᵀJ/(10ρ), which is Eq. (4) of Xiong et al.,
Commun. Phys. 8, 80 (2025), doi:10.1038/s42005-025-02010-7, and the friction of the rotation that
comes with it. Here the induced currents are solved for
numerically instead: in the frame of a sphere moving with velocity v through the field
B(x) = B0 + J x, the field changes uniformly, Ḃ = J v. With the vector potential in a non-symmetric
gauge, Ȧ = (Ḃ_y z, Ḃ_z x, Ḃ_x y) (curl Ȧ = Ḃ), the electric field is E = -(Ȧ + ∇φ), and φ is found by
minimising the dissipation ∫ (Ȧ + ∇φ)·σ(Ȧ + ∇φ) dV over polynomials (its stationarity is ∇·j = 0
inside and j·n = 0 on the surface), on an exact Gauss quadrature of the ball. The dissipated power
and the Lorentz force ∫ j × B dV are then compared with the closed form, also for an anisotropic σ, where
surface charges keep the currents tangential.
"""
import itertools

import numpy as np
import pytest

from levisim.physics import EddyCurrentDamping, Material, Sphere
from levisim.physics.fields.magnetic_sources import LocalFieldExpansion
from levisim.physics.materials import PYROLYTIC_GRAPHITE
from levisim.physics.particle import axis_angle_quaternion


def _ball_quadrature(R, n=10):
    """Points (N, 3) and weights (N,) integrating polynomials of degree < 2n - 2 over the ball exactly"""
    t, w = np.polynomial.legendre.leggauss(n)
    r, wr = R * (t + 1) / 2, R / 2 * w * (R * (t + 1) / 2)**2
    c, wc = t, w
    φ = 2 * np.pi * np.arange(2 * n) / (2 * n)
    wφ = np.full(φ.size, 2 * np.pi / φ.size)
    rr, cc, pp = np.meshgrid(r, c, φ, indexing='ij')
    W = np.einsum('i,j,k->ijk', wr, wc, wφ).ravel()
    s = np.sqrt(1 - cc**2)
    X = np.stack([rr * s * np.cos(pp), rr * s * np.sin(pp), rr * cc], axis=-1).reshape(-1, 3)
    return X, W


def _gradients_of_monomials(X, degree):
    """∇(x^a y^b z^c) for 1 ≤ a + b + c ≤ degree, shape (K, N, 3)"""
    grads = []
    for a, b, c in itertools.product(range(degree + 1), repeat=3):
        if not 1 <= a + b + c <= degree:
            continue
        x, y, z = X.T
        gx = a * x**max(a - 1, 0) * y**b * z**c if a else 0 * x
        gy = b * x**a * y**max(b - 1, 0) * z**c if b else 0 * x
        gz = c * x**a * y**b * z**max(c - 1, 0) if c else 0 * x
        grads.append(np.stack([gx, gy, gz], axis=-1))
    return np.array(grads)


def _solve(R, σ, Bdot, degree=3):
    """e = Ȧ + ∇φ minimising ∫ e·σ e dV; returns (points, weights, e)"""
    X, W = _ball_quadrature(R)
    x, y, z = X.T
    return X, W, _least_dissipation(X, W, R, σ, np.stack([Bdot[1] * z, Bdot[2] * x, Bdot[0] * y], axis=-1), degree)


def _least_dissipation(X, W, R, σ, a, degree=3):
    """e = a + ∇φ minimising ∫ e·σ e dV"""
    G = _gradients_of_monomials(X / R, degree) / R          # scaled for conditioning
    σa = a @ σ
    M = np.einsum('n,kni,ij,lnj->kl', W, G, σ, G)
    b = np.einsum('n,kni,ni->k', W, G, σa)
    coefficients = np.linalg.lstsq(M, -b, rcond=1e-13)[0]
    return a + np.einsum('k,kni->ni', coefficients, G)


def _dissipation_and_force(R, σ, J, B0, v):
    Bdot = J @ v
    X, W, e = _solve(R, σ, Bdot)
    j = -(e @ σ)                                             # j = σ E, σ symmetric
    P = float(np.einsum('n,ni,ni->', W, e @ σ, e))
    B = B0 + X @ J.T
    F = np.einsum('n,ni->i', W, np.cross(j, B))
    return P, F


def _force_and_torque_of_a_moving_sphere(R, σ, J, B0, v, ω):
    """
    ∫ j × B dV and ∫ x × (j × B) dV in the lab frame, where the field B0 + J x is static and the currents
    j = σ (u × B - ∇φ) (σ a 3×3 tensor in the lab frame) are driven by the motion u = v + ω × x of the conductor
    """
    X, W = _ball_quadrature(R)
    B = B0 + X @ J.T
    e = _least_dissipation(X, W, R, σ, np.cross(v + np.cross(ω, X), B))
    f = np.cross(e @ σ, B)
    return np.concatenate([W @ f, W @ np.cross(X, f)])


def _random_gradient(rng):
    """A curl- and divergence-free field gradient: symmetric and traceless [T/m]"""
    A = rng.normal(size=(3, 3))
    J = A + A.T
    return 300.0 * (J - np.trace(J) / 3 * np.eye(3))


def test_ball_quadrature_is_exact_for_the_moments_used():
    X, W = _ball_quadrature(2.0)
    assert W.sum() == pytest.approx(4/3 * np.pi * 8, rel=1e-13)
    assert np.einsum('n,n->', W, X[:, 0]**2) == pytest.approx(4 * np.pi * 2.0**5 / 15, rel=1e-13)


def test_numerical_eddy_currents_reproduce_the_friction_tensor_of_eddy_current_damping():
    rng = np.random.default_rng(7)
    R, σ = 20e-6, 8.7e5
    J = _random_gradient(rng)
    B0 = np.array([0.1, -0.2, 0.5])
    source = LocalFieldExpansion(B0=B0, gradient=J)
    sphere = Sphere(r=R, material=Material('conductor', 9747.0, conductivity=σ))
    γ = EddyCurrentDamping(source).friction_tensor(sphere)
    γ_numerical = np.zeros((3, 3))
    for i in range(3):
        v = np.eye(3)[i]
        P, F = _dissipation_and_force(R, σ * np.eye(3), J, B0, v)
        γ_numerical[:, i] = -F
        # the dissipated power is v·γ·v and equals (2π/15) σ R⁵ |J v|²
        assert P == pytest.approx(v @ γ @ v, rel=1e-10, abs=0)
    np.testing.assert_allclose(γ_numerical, γ, rtol=1e-9, atol=1e-12 * np.max(np.abs(γ)))
    # in levisim's F = -Γ p form, Γ = σR²JᵀJ/(10ρ)
    np.testing.assert_allclose(EddyCurrentDamping(source).damping_tensor(sphere),
                               γ_numerical / sphere.m, rtol=1e-9, atol=1e-12 * np.max(np.abs(γ / sphere.m)))


def test_eddy_currents_of_a_spinning_sphere_brake_its_rotation_and_couple_it_to_the_translation():
    """
    The 6×6 friction of (v, ω) column by column, from the currents that the motion through the static field
    induces. The gradient changes B by J R ~ 0.1 % of B0 over the sphere, whose quadrupole currents add
    of order (J R/B0)² ~ 1e-6 to the friction of the rotation
    """
    rng = np.random.default_rng(5)
    R, σ = 2e-6, 8.7e5
    J, B0 = _random_gradient(rng), np.array([0.1, -0.2, 0.5])
    sphere = Sphere(r=R, material=Material('conductor', 9747.0, conductivity=σ))
    eddy = EddyCurrentDamping(LocalFieldExpansion(B0=B0, gradient=J))
    γ = eddy.rigid_body_friction_tensor(sphere)
    numerical = np.stack([-_force_and_torque_of_a_moving_sphere(R, σ * np.eye(3), J, B0, e[:3], e[3:]) for e in np.eye(6)], axis=1)
    for block in (np.s_[:3, :3], np.s_[:3, 3:], np.s_[3:, :3], np.s_[3:, 3:]):
        np.testing.assert_allclose(γ[block], numerical[block], rtol=1e-5, atol=1e-5 * np.max(np.abs(γ[block])))
    np.testing.assert_array_equal(γ[:3, :3], eddy.friction_tensor(sphere))
    # the rotation across B stops at the rate σB²/(4ρ), whatever the radius; the one about B is free
    b = B0 / np.linalg.norm(B0)
    across = np.cross(b, [1.0, 0, 0])
    rate = γ[3:, 3:] / sphere.inertia_tensor[0, 0]
    np.testing.assert_allclose(rate @ across, σ * (B0 @ B0) / (4 * 9747.0) * across, rtol=1e-12, atol=1e-12 * rate.max())
    assert np.linalg.norm(rate @ b) < 1e-12 * rate.max()


# principal conductivities [S/m]: pyrolytic graphite (c axis along z), three different ones, an insulating axis
def test_a_turned_conductivity_tensor_may_have_principal_values_of_zero():
    """Rounding made such a value negative for about half of the orientations, and the tensor was refused"""
    rng = np.random.default_rng(5)
    source, sphere = LocalFieldExpansion(B0=(0.1, -0.2, 0.5), gradient=_random_gradient(rng)), Sphere(r=1e-6, material=Material('m', 2200.0))
    for quaternion in rng.normal(size=(200, 4)):
        turn = Sphere(r=1e-6, orientation=quaternion/np.linalg.norm(quaternion)).rotation_matrix
        layers, wires = (EddyCurrentDamping(source, conductivity=turn @ np.diag(σ) @ turn.T) for σ in ((1e5, 4e5, 0.0), (0.0, 0.0, 1e5)))
        # the currents need two conducting directions: around the axis of the layers only, and none in thin wires
        around = 2 * 1e5 * 4e5 / 5e5 * np.outer(turn[:, 2], turn[:, 2])
        np.testing.assert_allclose(layers.moment_tensor(sphere), 2*np.pi/15 * sphere.r**5 * around, rtol=0, atol=1e-12 * 2*np.pi/15 * sphere.r**5 * 1.6e5)
        assert np.max(np.abs(wires.moment_tensor(sphere))) < 1e-12 * 2*np.pi/15 * sphere.r**5 * 1e5
    for wrong in (np.diag([1.0, 1.0, -1e-6]), [[1.0, 1e-6, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0]]):
        with pytest.raises(ValueError, match='symmetric and positive semi-definite'):
            EddyCurrentDamping(source, conductivity=wrong)


@pytest.mark.parametrize('principal', [(2e5, 2e5, 200.0), (7e5, 3e4, 2e3), (1e5, 4e5, 0.0)])
def test_currents_of_an_anisotropic_sphere_give_its_friction_at_any_orientation(principal):
    """
    The moment of the currents around a principal axis a of σ is that of the conductivity 2σ_bσ_c/(σ_b + σ_c).
    All blocks of the 6×6 friction for a tilted sphere, from the numerically solved currents
    """
    rng = np.random.default_rng(3)
    R, σ = 0.4e-6, np.diag(principal)          # (J R/B0)² ~ 1e-7 of the quadrupole currents, which the sheets carry better
    J, B0 = _random_gradient(rng), np.array([0.1, -0.2, 0.5])
    sphere = Sphere(r=R, material=Material('conductor', 2200.0, conductivity=σ), orientation=axis_angle_quaternion((0.3, -0.4, 0.2), 1.2))
    eddy = EddyCurrentDamping(LocalFieldExpansion(B0=B0, gradient=J))
    turn = sphere.rotation_matrix
    σ_lab = turn @ σ @ turn.T
    γ = eddy.rigid_body_friction_tensor(sphere)
    numerical = np.stack([-_force_and_torque_of_a_moving_sphere(R, σ_lab, J, B0, e[:3], e[3:]) for e in np.eye(6)], axis=1)
    for block in (np.s_[:3, :3], np.s_[:3, 3:], np.s_[3:, :3], np.s_[3:, 3:]):
        np.testing.assert_allclose(γ[block], numerical[block], rtol=1e-5, atol=1e-5 * np.max(np.abs(γ[block])))
    np.testing.assert_allclose(γ[:3, :3], sphere.m * eddy.damping_tensor(sphere), rtol=1e-12, atol=1e-12 * np.max(γ[:3, :3]))
    # an upright particle, and the same tensor given to the element instead of the material
    upright = Sphere(r=R, material=Material('no conductivity', 2200.0))
    np.testing.assert_allclose(EddyCurrentDamping(eddy.source, conductivity=σ_lab).friction_tensor(upright), γ[:3, :3], rtol=1e-12)
    # the friction for an orientation that the particle does not have yet, as a simulation needs it
    np.testing.assert_allclose(eddy.rigid_body_friction_tensor(Sphere(r=R, material=sphere.material), orientation=sphere.orientation), γ, rtol=1e-12)


def test_the_layers_of_graphite_block_the_currents_unless_the_field_changes_along_the_c_axis():
    """2 × 2e5 × 200/(2e5 + 200) = 399.6 S/m for a field change in the basal plane, 2e5 S/m along the c axis"""
    graphite = Sphere(r=30e-6, material=PYROLYTIC_GRAPHITE)
    G = 1e3 * np.diag([1.0, 1.0, -2.0])
    rates = EddyCurrentDamping(LocalFieldExpansion(gradient=G)).damping_rates(graphite)
    np.testing.assert_allclose(rates, np.array([399.6004, 399.6004, 2e5]) * graphite.r**2 * np.diag(G)**2 / (10 * 2200.0), rtol=1e-7)
