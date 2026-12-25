"""
Rigid-body rotation: kinematics, torques, recoil torque noise, RigidBodySimulation and the
librational dimensions of MultiTrap (levisim.physics.rotation, levisim.simulation.rigid_body)
"""

import warnings

import numpy as np
import pytest
from scipy.linalg import expm
from scipy.spatial.transform import Rotation

from levisim.core.constants import kB, ħ, ε0, π
from levisim.core.units import degrees, kHz, mbar, nm, ns, μm
from levisim.core.warnings import LevisimWarning
from levisim.multiphysics.enums.quantum_linear_theory_method import (
    QuantumLinearTheoryMethod as Q,
)
from levisim.multiphysics.multitrap import MultiTrap
from levisim.physics import (
    Bead,
    Ellipsoid,
    Feedback,
    Gas,
    HarmonicPotential,
    Material,
    Spheroid,
    Trap,
    Tweezer,
    UniformElectricField,
)
from levisim.physics import coherent_scattering as cs
from levisim.physics.particle import (
    axis_angle_quaternion,
    body_axis_to_quaternion,
    quaternion_to_rotation_matrix,
)
from levisim.physics.rotation import (
    GENERATORS,
    quaternion_from_rotation_vector,
    quaternion_multiply,
    recoil_torque_noise,
    rotated_tensor_derivatives,
    rotation_vector_between,
)
from levisim.simulation.backends import numba_available
from levisim.simulation.rigid_body import RigidBodySimulation

needs_numba = pytest.mark.skipif(not numba_available(), reason='numba is not installed (or disabled)')


def rotate(T, θ):
    R = expm(np.einsum('j,jab->ab', θ, GENERATORS))
    return R @ T @ R.T


def aligned_spheroid(**kwargs):
    """A prolate spheroid with its symmetry axis along the tweezer polarisation y"""
    return Spheroid(a=70*nm, b=50*nm, orientation=body_axis_to_quaternion((0, 1, 0)), **kwargs)


# --------------------------------------------------------------------------------------------------
# kinematics and tensor expansions
# --------------------------------------------------------------------------------------------------
def test_generators_are_cross_products():
    v = np.array([0.3, -1.2, 0.7])
    for j in range(3):
        assert np.allclose(GENERATORS[j] @ v, np.cross(np.eye(3)[j], v))


def test_rotated_tensor_derivatives_are_the_taylor_expansion():
    rng = np.random.default_rng(1)
    T = rng.normal(size=(3, 3))
    dT, d2T = rotated_tensor_derivatives(T)
    errors = []
    for scale in (1e-2, 5e-3):
        θ = scale * np.array([1.0, -2.0, 1.5])
        approx = T + np.einsum('j,jab->ab', θ, dT) + 0.5 * np.einsum('i,j,ijab->ab', θ, θ, d2T)
        errors.append(np.max(np.abs(rotate(T, θ) - approx)))
    # third order: halving θ divides the error by 8
    assert 6 < errors[0] / errors[1] < 10
    assert np.allclose(d2T, d2T.transpose(1, 0, 2, 3))


def test_quaternion_helpers_round_trip():
    q0 = axis_angle_quaternion((1, 2, 3), 0.8)
    θ = np.array([1e-3, -2e-3, 4e-4])
    q = quaternion_multiply(quaternion_from_rotation_vector(θ), q0)
    assert np.allclose(rotation_vector_between(q0, q), θ, atol=1e-15)
    R = expm(np.einsum('j,jab->ab', θ, GENERATORS))
    assert np.allclose(quaternion_to_rotation_matrix(q), R @ quaternion_to_rotation_matrix(q0))


# --------------------------------------------------------------------------------------------------
# torques
# --------------------------------------------------------------------------------------------------
def test_aligned_particle_has_no_torque_and_the_analytic_stiffness():
    particle = aligned_spheroid()
    tweezer = Tweezer()
    assert np.allclose(tweezer.torque(np.zeros(3), 0.0, particle), 0, atol=1e-30)
    α = np.real(particle.body_effective_polarisability_tensor(tweezer.k))
    α_perp, α_par = α[0, 0], α[2, 2]  # body z is the symmetry axis
    E0 = tweezer.E0
    K = tweezer.torque_stiffness(particle)
    expected = 0.5 * E0**2 * (α_par - α_perp)
    # the recoil of the radiated angular momentum changes it at O(k³α) ~ 1e-4
    assert np.allclose(np.diag(K), [expected, 0, expected], rtol=1e-3, atol=0)
    # the point-dipole torques alone (the finite-size torque is on by default for a spheroid)
    trap = Trap(tweezer=tweezer, particle=particle, finite_size_torque=False)
    assert trap.Ωθ['α'] == pytest.approx(np.sqrt(K[0, 0] / trap.Ij['α']), rel=1e-12)
    assert trap.Ωθ['β'] == 0.0
    # the finite-size torque (on by default) splits the two librations α and γ
    extended = Trap(tweezer=tweezer, particle=particle)
    assert extended.Ωθ['α'] < trap.Ωθ['α'] < extended.Ωθ['γ']


@pytest.mark.parametrize('ψ', [0.0, 0.3, π/4])
def test_torque_stiffness_is_the_derivative_of_the_torque(ψ):
    particle = Ellipsoid(80*nm, 60*nm, 45*nm, orientation=axis_angle_quaternion((1, -1, 2), 0.5))
    tweezer = Tweezer(polarisation=Tweezer.elliptical_polarisation(ψ, ζ=0.2))
    K = tweezer.torque_stiffness(particle)
    h = 1e-6
    q0 = particle.orientation
    K_fd = np.zeros((3, 3))
    for j in range(3):
        step = np.zeros(3)
        step[j] = h
        τp = tweezer.torque(np.zeros(3), 0, particle, orientation=quaternion_multiply(quaternion_from_rotation_vector(step), q0))
        τm = tweezer.torque(np.zeros(3), 0, particle, orientation=quaternion_multiply(quaternion_from_rotation_vector(-step), q0))
        K_fd[:, j] = -(τp - τm) / (2 * h)
    assert np.allclose(K, K_fd, rtol=1e-6, atol=1e-8 * np.max(np.abs(K)))


def test_spin_torque_on_a_sphere_is_the_absorbed_power_over_ω():
    from levisim.physics import Sphere
    lossless = Bead()
    absorbing = Sphere(r=60*nm, material=Material('lossy glass', 2200.0, permittivity=2.1 + 0.02j))
    for ψ in (π/4, 0.2, -0.3):
        tweezer = Tweezer(polarisation=Tweezer.elliptical_polarisation(ψ))
        k, E0 = tweezer.k, tweezer.E0
        τ0 = tweezer.torque(np.zeros(3), 0.0, lossless)
        α_eff = lossless.α / (1 - 1j * k**3 / (6 * π * ε0) * lossless.α)
        # the extinction torque alone would be ½ Im α_eff E0² sin 2ψ; the radiated angular momentum cancels it
        assert np.max(np.abs(τ0)) < 1e-10 * 0.5 * np.imag(α_eff) * E0**2
        τ = tweezer.torque(np.zeros(3), 0.0, absorbing)
        α = absorbing.α
        α_eff = α / (1 - 1j * k**3 / (6 * π * ε0) * α)
        absorbed = 0.5 * (np.imag(α_eff) - k**3 * abs(α_eff)**2 / (6 * π * ε0)) * E0**2  # P_abs/ω
        assert np.allclose(τ, [0, 0, absorbed * np.sin(2 * ψ)], rtol=1e-10, atol=0)


def test_spin_torque_on_a_lossless_anisotropic_particle_in_circular_light():
    tweezer = Tweezer(polarisation=Tweezer.elliptical_polarisation(π/4))
    k, E0 = tweezer.k, tweezer.E0
    for angle in (0.0, 0.4, 1.3):
        q = quaternion_multiply(axis_angle_quaternion('z', angle), body_axis_to_quaternion((1, 0, 0)))
        particle = Spheroid(a=70*nm, b=50*nm, orientation=q)  # symmetry axis in the focal plane
        α = np.real(np.diag(particle.body_effective_polarisability_tensor(k)))
        τ = tweezer.torque(np.zeros(3), 0.0, particle)
        expected = k**3 * E0**2 * (α[2] - α[0])**2 / (24 * π * ε0)
        assert τ[2] == pytest.approx(expected, rel=2e-3, abs=0)
        assert np.allclose(τ[:2], 0, atol=1e-6 * expected)


def test_default_and_explicit_y_polarisation_agree():
    for particle in (Bead(), aligned_spheroid(), Ellipsoid(80*nm, 60*nm, 45*nm, orientation=axis_angle_quaternion((1, 2, 0), 0.3))):
        a = Trap(tweezer=Tweezer(), particle=particle)
        b = Trap(tweezer=Tweezer(polarisation=(0, 1)), particle=particle)
        for axis in 'xyz':
            assert b.Ωj[axis] == pytest.approx(a.Ωj[axis], rel=1e-13)
            assert b.photon_recoil_heating_rates[axis] == pytest.approx(a.photon_recoil_heating_rates[axis], rel=1e-12)
        assert np.allclose(b.torque_stiffness_tensor, a.torque_stiffness_tensor, rtol=1e-12, atol=1e-40)


def test_circular_polarisation_recoil_weights():
    tweezer = Tweezer(polarisation=Tweezer.elliptical_polarisation(π/4))
    _, c = tweezer.recoil_coefficients(Bead())
    c_z = 2 + 5 * (1 - 1 / (tweezer.k * tweezer.zR))**2  # the photons of the focus carry ħ(k - 1/zR)
    assert np.allclose(c, [1.5, 1.5, c_z], rtol=1e-12, atol=0)


def test_rigid_body_recoil_force_noise_keeps_its_x_y_correlation():
    for particle in (Bead(), aligned_spheroid()):
        trap = Trap(tweezer=Tweezer(polarisation=(1, 1)), particle=particle)
        sim = RigidBodySimulation(trap=trap, num_samples=2, Δt=1e-8, gas_damping=False, recoil=True)
        G = sim.noise_matrix()[3:6]
        S = G @ np.diag(sim.noise_spectral_densities()) @ G.T
        np.testing.assert_allclose(S, trap.tweezer.noise(particle), rtol=0, atol=1e-12 * S[2, 2])
        # weight 1 along the dipole and 2 across it: -1/3 for a dipole at 45° to both axes
        assert S[0, 1] / np.sqrt(S[0, 0] * S[1, 1]) == pytest.approx(-1/3, rel=1e-2)


# --------------------------------------------------------------------------------------------------
# recoil torque noise
# --------------------------------------------------------------------------------------------------
def test_recoil_torque_noise_principal_frame_and_rudolph_weights():
    α = np.diag([1.0, 2.0, 3.5]) * 1e-32
    k, E0 = 2 * π / 1064e-9, 1e7
    prefactor = ħ * k**3 * E0**2 / (12 * π * ε0)
    for ψ in (0.0, 0.25, π/4):
        # Rudolph et al. (2021): polarisation cos ψ ê_c + i sin ψ ê_b with axes (a, b, c) = (x, y, z)
        E = E0 * np.array([0, 1j * np.sin(ψ), np.cos(ψ)])
        S = recoil_torque_noise(α, E, k)
        a, b, c = np.diag(α)
        expected = prefactor * np.array([(c - b)**2, (c - a)**2 * np.cos(ψ)**2, (b - a)**2 * np.sin(ψ)**2])
        assert np.allclose(np.diag(S), expected, rtol=1e-12, atol=1e-12 * expected.max())
    assert np.allclose(recoil_torque_noise(2e-32 * np.eye(3), E0 * np.array([0, 1, 0]), k), 0)
    S = Tweezer().recoil_torque_noise(Bead())
    assert np.all(S == 0)


def test_torque_noise_of_an_absorbing_sphere_is_the_shot_noise_of_its_photons():
    from levisim.physics import Sphere
    from levisim.physics.materials import GOLD
    sphere = Sphere(r=40*nm, material=GOLD, λ=1064*nm)
    for ψ, ζ in ((0, 0), (0.3, 0.4), (π/4, 0)):
        tweezer = Tweezer(Power=100e-3, λ=1064*nm, polarisation=Tweezer.elliptical_polarisation(ψ, ζ))
        k, α = tweezer.k, tweezer.effective_polarisability(sphere)
        # extinction minus scattering cross-section, times the photon flux of the focus
        σ = k * np.imag(α) / ε0 - k**4 * abs(α)**2 / (6 * π * ε0**2)
        photons = σ * tweezer.I0 / (ħ * tweezer.ω)
        e = tweezer.polarisation
        S = tweezer.recoil_torque_noise(sphere)
        np.testing.assert_allclose(S, ħ**2 * photons * (np.eye(3) - np.real(np.outer(e, np.conj(e)))), rtol=1e-9, atol=1e-9 * S.max())
        assert S[2, 2] == pytest.approx(5.65e-56, rel=2e-3, abs=0)


@pytest.mark.parametrize('gyrotropic', [False, True])
def test_torque_noise_of_an_absorbing_ellipsoid_against_the_scattering_matrix(gyrotropic):
    """
    The electric dipole wave with polarisation amplitudes a (a†a photons per second) leaves as S a + N b, S = 1 + 2iβα,
    β = k³/6πε0, with vacuum b from the losses, N N† = 1 - S S†; the torque is the angular momentum a† L a that comes in
    minus the one that goes out, (L_i)_jk = -iħ ε_ijk
    """
    particle = Ellipsoid(14*nm, 9*nm, 6*nm, material=Material('lossy glass', 2200.0, permittivity=2.1 + 1e-6j),
                         orientation=axis_angle_quaternion((1, -2, 0.5), 0.9))
    tweezer = Tweezer(polarisation=Tweezer.elliptical_polarisation(0.35, 0.6))
    α, E, β = tweezer.lab_effective_polarisability(particle), tweezer.field_vector((0, 0, 0)), tweezer.k**3 / (6 * π * ε0)
    if gyrotropic:  # a magnetised particle: an antisymmetric part, with loss, of the polarisability before its radiation reaction
        bare = np.linalg.inv(np.linalg.inv(α) + 1j * β * np.eye(3))
        weakest_loss = np.linalg.eigvalsh((bare - np.conj(bare).T) / 2j).min()
        bare = bare + (0.8 * weakest_loss + 0.05j * np.linalg.norm(bare)) * np.cross(np.eye(3), (0.3, -0.5, 0.8))
        α = np.linalg.inv(np.linalg.inv(bare) - 1j * β * np.eye(3))
    S, a, L = np.eye(3) + 2j * β * α, E / np.sqrt(8 * ħ * β), 1j * ħ * GENERATORS
    vacuum = [L[i] - np.conj(S).T @ L[i] @ S for i in range(3)]
    losses = np.eye(3) - S @ np.conj(S).T
    scattered, absorbed = np.zeros((3, 3)), np.zeros((3, 3))
    for i in range(3):
        for j in range(3):
            scattered[i, j] = np.real(np.conj(a) @ vacuum[i] @ np.conj(vacuum[j]).T @ a)
            absorbed[i, j] = np.real(np.conj(S @ a) @ L[i] @ losses @ L[j] @ S @ a)
    assert 0.2 < absorbed.max() / scattered.max() < 5  # the test sees both
    # recoil_torque_noise keeps the leading order in β‖α‖ = 5e-5
    np.testing.assert_allclose(recoil_torque_noise(α, E, tweezer.k), scattered + absorbed, atol=2e-4 * (scattered + absorbed).max())


def test_libration_recoil_heating_rate():
    trap = Trap(tweezer=Tweezer(), particle=aligned_spheroid())
    S = np.diag(trap.torque_noise_psd)
    for i, axis in enumerate(('α', 'γ')):
        j = (0, 2)[i]
        assert trap.libration_recoil_heating_rates[axis] == pytest.approx(S[j] / (2 * trap.Ij[axis] * ħ * trap.Ωθ[axis]))
    assert trap.libration_recoil_heating_rates['β'] == 0.0


def prolate_spheroid_in_linear_light(a, b, ρ, ε, E0, k):
    """
    Closed forms for the two confined librations of a point dipole with the polarisability of a prolate spheroid, its long
    axis along the polarisation: frequency, moment of inertia and recoil torque noise
    """
    e = np.sqrt(1 - (b / a)**2)
    L_par = (1 - e**2) / e**3 * (np.arctanh(e) - e)  # depolarisation factor along the long axis
    V = 4 * π / 3 * a * b**2
    β = k**3 / (6 * π * ε0)
    α_par, α_perp = (ε0 * V * (ε - 1) / (1 + (L - 1j * β * V * ε0) * (ε - 1)) for L in (L_par, (1 - L_par) / 2))
    K = E0**2 * (0.5 * np.real(α_par - α_perp) - β * np.imag(np.conj(α_par) * α_perp))
    I = ρ * V * (a**2 + b**2) / 5
    return np.sqrt(K / I), I, ħ * β / 2 * abs(α_par - α_perp)**2 * E0**2


@pytest.mark.parametrize('ζ', [0, 30 * degrees, 135 * degrees])
def test_librations_for_any_direction_of_the_polarisation(ζ):
    """Turning the light and the particle together about the beam changes nothing but the axes of the librations"""
    a, b, ρ, ε = 90*nm, 55*nm, 2100.0, 2.3
    polarisation = np.array([-np.sin(ζ), np.cos(ζ), 0])
    particle = Spheroid(a=a, b=b, material=Material('glass', ρ, permittivity=ε), orientation=body_axis_to_quaternion(polarisation))
    tweezer = Tweezer(polarisation=Tweezer.elliptical_polarisation(0, ζ))
    trap = Trap(tweezer=tweezer, particle=particle, finite_size_torque=False)
    Ω, I, S = prolate_spheroid_in_linear_light(a, b, ρ, ε, tweezer.E0, tweezer.k)

    frequencies, axes = trap.libration_modes
    np.testing.assert_allclose(frequencies, [0, Ω, Ω], rtol=1e-9)
    assert abs(axes[:, 0] @ polarisation) == pytest.approx(1, rel=1e-12, abs=0)  # the free rotation
    for n in axes.T[1:]:
        assert n @ particle.lab_inertia_tensor @ n == pytest.approx(I, rel=1e-9, abs=0)
        assert n @ trap.torque_noise_psd @ n == pytest.approx(S, rel=1e-9, abs=0)

    if ζ == 0:
        with warnings.catch_warnings():
            warnings.simplefilter('error')
            for axis in ('α', 'γ'):
                assert trap.Ωθ[axis] == pytest.approx(Ω, rel=1e-9, abs=0)
                assert trap.θ_zpf[axis] == pytest.approx(np.sqrt(ħ / (2 * I * Ω)), rel=1e-9, abs=0)
                assert trap.libration_recoil_heating_rates[axis] == pytest.approx(S / (2 * I * ħ * Ω), rel=1e-9, abs=0)
        assert trap.Ωθ['β'] == trap.libration_recoil_heating_rates['β'] == 0
        assert trap.θ_zpf['β'] == np.inf
    else:
        # the frequencies about x, y, z are not those of the particle: 641, 641 and 830 kHz instead of 0, 830 and 830 kHz for
        # a 70:50 nm spheroid at 45 degrees
        for name in ('Ωθ', 'θ_zpf', 'libration_recoil_heating_rates'):
            with pytest.warns(LevisimWarning, match='Use `Trap.libration_modes`') as record:
                getattr(trap, name)
            assert [w.filename for w in record] == [__file__]


def test_rigid_body_simulation_names_the_force_of_a_trap_class_that_it_leaves_out(levisim_warnings):
    """It adds the forces of the elements; that of a Trap subclass was left out in silence"""
    class PushedTrap(Trap):
        def field_force(self, x, y, z, t=0.0):
            return np.asarray(super().field_force(x, y, z, t)) + [0, 0, 1e-14]

    RigidBodySimulation(trap=Trap(), num_samples=2, seed=1, backend='numpy')
    assert not levisim_warnings
    RigidBodySimulation(trap=PushedTrap(), num_samples=2, seed=1, backend='numpy')
    assert len(levisim_warnings) == 1 and 'leaves out PushedTrap.field_force' in levisim_warnings[0]


def test_libration_frequencies_of_an_aligned_particle_need_no_warning():
    with warnings.catch_warnings():
        warnings.simplefilter('error')
        # the spin torque of elliptical light couples the librations, which changes the frequencies by less than 1e-4
        for ψ in (0, 0.2, π/4):
            tweezer = Tweezer(polarisation=Tweezer.elliptical_polarisation(ψ))
            for particle in (aligned_spheroid(), Bead(), Ellipsoid(90*nm, 60*nm, 40*nm)):
                trap = Trap(tweezer=tweezer, particle=particle)
                frequencies, modes = np.sort(list(trap.Ωθ.values())), trap.libration_modes[0]
                np.testing.assert_allclose(frequencies, modes, rtol=1e-4, atol=1e-4 * np.max(modes))
        # nothing is computed when the three frequencies were measured
        turned = Spheroid(a=70*nm, b=50*nm, orientation=body_axis_to_quaternion((0.6, 0.8, 0)))
        measured = {'α': 800 * kHz, 'β': 20 * kHz, 'γ': 700 * kHz}
        assert Trap(tweezer=Tweezer(), particle=turned, override_Ω_dict=measured).Ωθ == measured


# --------------------------------------------------------------------------------------------------
# electric torques
# --------------------------------------------------------------------------------------------------
def test_permanent_dipole_torque_and_libration_frequency():
    p0 = 1e-24  # C·m
    E = 1e4  # V/m
    particle = Bead(r=50*nm)
    particle.dipole_moment = (0, 0, p0)
    field = UniformElectricField((0, 0, E))
    tilted = axis_angle_quaternion('x', 0.01)
    τ = field.torque(np.zeros(3), 0.0, particle, orientation=tilted)
    assert τ == pytest.approx([-p0 * E * np.sin(0.01), 0, 0], rel=1e-12, abs=0)
    K = field.torque_stiffness(particle)
    assert np.allclose(K, np.diag([p0 * E, p0 * E, 0]), rtol=1e-12, atol=1e-40)
    trap = Trap(fields=[field], particle=particle)
    assert trap.Ωθ['α'] == pytest.approx(np.sqrt(p0 * E / trap.Ij['α']))


# --------------------------------------------------------------------------------------------------
# rigid-body time domain
# --------------------------------------------------------------------------------------------------
def free_trap(particle):
    return Trap(fields=[HarmonicPotential(np.eye(3) * 1e-6)], particle=particle)


def test_torque_free_symmetric_top_precesses_analytically():
    particle = Spheroid(a=100*nm, b=50*nm)
    I1, _, I3 = np.diag(particle.inertia_tensor)
    ω0 = np.array([1e5, 0, 3e5])
    sim = RigidBodySimulation(trap=free_trap(particle), num_samples=5000, Δt=1e-8, ω0=ω0, gas_damping=False, seed=1)
    ω = sim.angular_velocities_body()
    Ωp = (I3 - I1) / I1 * ω0[2]
    t = sim.time_array
    assert np.max(np.abs(ω[:, 0] - ω0[0] * np.cos(Ωp * t))) < 1e-6 * ω0[0]
    assert np.max(np.abs(ω[:, 1] - ω0[0] * np.sin(Ωp * t))) < 1e-6 * ω0[0]
    assert np.max(np.abs(ω[:, 2] - ω0[2])) < 1e-9 * ω0[2]
    assert sim.quaternion_norm_error() < 1e-14
    E = sim.rotational_kinetic_energies()
    assert np.ptp(E) / E[0] < 1e-7
    L = sim.angular_momenta_lab()
    assert np.max(np.ptp(L, axis=0)) / np.linalg.norm(L[0]) < 1e-7


def test_intermediate_axis_instability():
    particle = Ellipsoid(90*nm, 60*nm, 40*nm)
    I = np.diag(particle.inertia_tensor)
    order = np.argsort(I)  # minor, intermediate, major axes of inertia
    flips = {}
    for name, axis in zip(('minor', 'intermediate', 'major'), order):
        ω0 = np.full(3, 1e3)
        ω0[axis] = 1e6
        sim = RigidBodySimulation(trap=free_trap(particle), num_samples=8000, Δt=2e-8, ω0=ω0, gas_damping=False)
        ω = sim.angular_velocities_body()
        flips[name] = np.min(ω[:, axis]) / ω0[axis]
        assert sim.quaternion_norm_error() < 1e-14
        E = sim.rotational_kinetic_energies()
        assert np.ptp(E) / E[0] < 1e-6
    assert flips['minor'] > 0.99 and flips['major'] > 0.99
    assert flips['intermediate'] < -0.5  # the spin about the intermediate axis turns over


@pytest.mark.slow
def test_libration_frequency_and_equipartition_in_time_domain():
    particle = aligned_spheroid()
    trap = Trap(tweezer=Tweezer(), particle=particle, gas=Gas(P=10 * mbar, T=3.0))
    Ω = trap.Ωθ['γ']
    # deterministic: a small libration about z rings at Ωγ (no gas)
    sim = RigidBodySimulation(trap=trap, num_samples=4000, Δt=2e-9, ω0=(0, 0, 1e3), gas_damping=False)
    γ = sim.angles[:, 2]
    crossings = np.where(np.diff(np.sign(γ)) != 0)[0]
    period = 2 * np.mean(np.diff(crossings)) * sim.Δt
    assert 2 * π / period == pytest.approx(Ω, rel=2e-3)
    # thermal: 〈θ²〉 = kB T/K for the confined librations; the standard error is 5 %
    sim = RigidBodySimulation(trap=trap, num_samples=300_000, Δt=5e-9, seed=4)
    K = np.diag(trap.torque_stiffness_tensor)
    # the tilt of the symmetry axis (body z, along y at rest) towards x is the libration γ; the
    # rotation about the symmetry axis itself diffuses freely
    n = sim.lab_directions((0, 0, 1))
    assert np.var(-n[10000:, 0]) == pytest.approx(kB * trap.gas.T / K[2], rel=0.2)
    assert np.var(n[10000:, 2]) == pytest.approx(kB * trap.gas.T / K[0], rel=0.2)


@pytest.mark.parametrize('backend', ['numpy', pytest.param('numba', marks=needs_numba)])
def test_friction_and_feedback_of_a_turned_ellipsoid(backend):
    """
    Without noise and torques the momentum decays as exp(-(Γ + Γ_fb)·t), with the friction tensor of the particle in its
    orientation and the feedback along the lab axes, and a spin about each axis of the body at that axis's own rate
    """
    feedback = np.array([1e4, 2e4, 3e4])
    particle = Ellipsoid(90*nm, 60*nm, 75*nm, orientation=(0.7, 0.1, -0.5, 0.5))
    gas = Gas(P=20 * mbar)
    trap = Trap(fields=[Feedback(*feedback)], particle=particle, gas=gas)
    run = {'trap': trap, 'num_samples': 2000, 'Δt': 10 * ns, 'gas_noise': False, 'zero_mean': False, 'backend': backend}
    Γ = trap.Γth_tensor
    assert np.max(np.abs(Γ - np.diag(np.diag(Γ)))) > 0.02 * np.max(Γ)       # the particle is turned against the lab axes
    sim = RigidBodySimulation(v0=(0.01, -0.02, 0.03), **run)
    assert sim.backend_used == backend
    t = sim.time_array
    np.testing.assert_allclose(sim.X[-1, 3:6], expm(-(Γ + np.diag(feedback)) * t[-1]) @ sim.X[0, 3:6], rtol=1e-6)
    R, g = quaternion_to_rotation_matrix(particle.orientation), np.diag(particle.rotational_damping_tensor(gas))
    for axis in range(3):
        L = RigidBodySimulation(ω0=1e3 * R[:, axis], **run).angular_momenta_lab()
        np.testing.assert_allclose(L, np.outer(1e3 * particle.inertia_tensor[axis, axis] * np.exp(-g[axis] * t), R[:, axis]),
                                   rtol=0, atol=1e-6 * np.linalg.norm(L[0]))


def test_detection_floor_of_an_angle():
    """A one-sided floor of S [rad²/Hz] adds the variance S/(2Δt) to the record of that angle only"""
    S, trap = 1e-12, Trap(tweezer=Tweezer(), particle=aligned_spheroid(), gas=Gas(P=1 * mbar))
    run = {'trap': trap, 'num_samples': 20_000, 'Δt': 5 * ns, 'seed': 1, 'zero_mean': False}
    clean, noisy = RigidBodySimulation(**run), RigidBodySimulation(detection_floor={'α': S}, **run)
    np.testing.assert_array_equal(noisy.X, clean.X)
    noise = {label: noisy.traces[label].values - clean.traces[label].values for label in clean.traces}
    assert np.var(noise.pop('α')) * 2 * noisy.Δt == pytest.approx(S, rel=0.05, abs=0)       # 5 standard errors
    assert not any(np.any(values) for values in noise.values())


# --------------------------------------------------------------------------------------------------
# librational dimensions of MultiTrap
# --------------------------------------------------------------------------------------------------
ω_range = np.linspace(-1000, 1000, 401) * kHz


def libration_multitrap(Φ, axes=('x', 'y', 'z', 'α', 'γ'), **kwargs):
    particle = aligned_spheroid(Φ=Φ)
    return MultiTrap(num_traps=1, Cartesian_axes_per_trap=axes, beads=[particle], tweezers=[Tweezer(θ=60*degrees)],
                     ω_range=ω_range, **kwargs)


def test_axis_tuple_labels_and_integer_form():
    mt = libration_multitrap(π/4)
    assert mt.labels == ['x1', 'y1', 'z1', 'α1', 'γ1']
    assert mt.num_dimensions == 5
    a = MultiTrap(num_traps=2, Cartesian_axes_per_trap=('x', 'y'), ω_range=ω_range)
    b = MultiTrap(num_traps=2, Cartesian_axes_per_trap=2, ω_range=ω_range)
    assert a.labels == b.labels
    assert np.array_equal(a.drift_matrix, b.drift_matrix)


def test_free_rotation_about_the_polarisation_is_rejected():
    with pytest.raises(ValueError, match='no restoring torque'):
        libration_multitrap(π/4, axes=('x', 'β'))


def test_librations_couple_at_the_antinode_and_translations_at_the_node():
    node = libration_multitrap(π/2)
    antinode = libration_multitrap(0.0)
    assert abs(node.dimensions['γ1'].g) < 1e-12 * abs(antinode.dimensions['γ1'].g) and abs(node.dimensions['x1'].g) > 0
    assert antinode.dimensions['x1'].g == 0 and abs(antinode.dimensions['γ1'].g) > 0
    # the rotation about x needs the cavity mode polarised along z, which levisim does not have
    assert abs(antinode.dimensions['α1'].g) < 1e-9 * abs(antinode.dimensions['γ1'].g)


def test_light_couplings_against_rudolph_2021():
    # Rudolph et al., PRA 103, 043514 (2021), Eqs. (D5a), (D5d) with their ζ = -π/2 (polarisation
    # along levisim's y) and ψ = 0: G1α/G1x = (χc - χb) cos φ sin(θ - ζ) / (k sin θ sin φ χc cos(θ - ζ))
    Φ = π/3
    mt = libration_multitrap(Φ)
    trap = mt.traps[0]
    θ = trap.tweezer.θ
    α = np.real(np.diag(cs._lab_polarisability(trap)))  # Re α_eff, as the drive uses
    χc, χb = α[1], α[0]
    ζ = -π/2
    ratio = (χc - χb) * np.cos(Φ) * np.sin(θ - ζ) / (trap.tweezer.k * np.sin(θ) * np.sin(Φ) * χc * np.cos(θ - ζ))
    x, γ = mt.dimensions['x1'], mt.dimensions['γ1']
    # the coherent-scattering parts (Dimension.G also has the dispersive coupling of the cavity's own
    # standing wave, which Rudolph et al. do not consider)
    G_x, G_γ = x.G - x.dispersive_G, γ.G - γ.dispersive_G
    assert (G_γ.real / γ.zpf) / (G_x.real / x.zpf) == pytest.approx(ratio, rel=1e-10, abs=0)


def test_generic_expansion_reproduces_the_translational_couplings():
    mt = MultiTrap(num_traps=1, Cartesian_axes_per_trap=3, beads=[aligned_spheroid(Φ=0.7)], tweezers=[Tweezer(θ=50*degrees)],
                   ω_range=ω_range)
    trap = mt.traps[0]
    s0 = cs.drive_polarisability(trap) * np.sin(trap.drive_tweezer.θ)
    k, zR, Φ = trap.drive_tweezer.k, trap.drive_tweezer.zR, trap.bead.Φ
    grad_F = -k * np.sin(Φ) * cs.cavity_axis(trap.drive_tweezer.θ) + 0j
    grad_F[2] += 1j * (k - 1 / zR) * np.cos(Φ)
    for j, axis in enumerate('xyz'):
        dim = mt.dimensions[f'{axis}1']
        G = trap.cavity_drive_field * mt.cavity.E0 / (2 * ħ) * grad_F[j] * s0 * dim.zpf
        # (Dimension.G also has the dispersive coupling of the cavity's own standing wave)
        assert dim.G - dim.dispersive_G == pytest.approx(G, rel=1e-12)


def test_tilted_particle_drive_uses_cross_polarised_scattering():
    q = axis_angle_quaternion('z', 0.3)
    particle = Spheroid(a=70*nm, b=50*nm, orientation=quaternion_multiply(q, body_axis_to_quaternion((0, 1, 0))))
    mt = MultiTrap(num_traps=1, Cartesian_axes_per_trap=2, beads=[particle], tweezers=[Tweezer(θ=60*degrees)], ω_range=ω_range,
                   photon_recoil=False)
    trap = mt.traps[0]
    e_c = cs.cavity_polarisation(trap.tweezer.θ)
    for effective in (True, False):
        # Re α_eff (radiation reaction on the whole tensor) or the static tensor
        α_lab = np.real(trap.tweezer.lab_effective_polarisability(particle)) if effective else cs._static_lab_polarisability(particle)
        assert cs.drive_polarisability(trap, effective) * np.sin(trap.tweezer.θ) == pytest.approx(
            e_c @ α_lab @ np.array([0, 1, 0]), rel=1e-12, abs=0)
    assert cs.drive_polarisability(trap) != pytest.approx(particle.α, rel=1e-3, abs=0)
    sphere_trap = Trap(tweezer=Tweezer(), particle=Bead())
    assert cs.drive_polarisability(sphere_trap, effective_polarisability=False) == Bead().α
    assert cs.drive_polarisability(sphere_trap) == np.real(sphere_trap.α_eff)


def test_static_libration_terms_against_finite_differences():
    """The θθ and rθ static stiffness of the coherent-scattering and cavity terms, from finite
    differences of the full interference potential with the rotated polarisability tensor"""
    mt = libration_multitrap(0.6)
    trap = mt.traps[0]
    α_c = (mt.cavity.A0 + 1j * mt.cavity.P0) / 2
    E0c, Ed = mt.cavity.E0, trap.cavity_drive_field
    drive = trap.drive_tweezer
    α_lab = cs._lab_polarisability(trap)  # Re α_eff
    e_c = cs.cavity_polarisation(drive.θ)
    ê = np.array([0, 1, 0])
    d = cs.cavity_axis(drive.θ)

    def U(v):
        r, θ = v[:3], v[3:]
        α = rotate(α_lab, θ)
        u = drive.k * (d @ r) + trap.bead.Φ
        f = drive.E_field_amplitude(*r) / drive.E0
        ψ = drive.k * r[2] - np.arctan(r[2] / drive.zR)
        E_tw = Ed * f * np.exp(1j * ψ) * ê
        E_c = 2 * E0c * α_c * np.cos(u) * e_c
        return -0.5 * np.real(np.conj(E_c) @ α @ E_tw) - 0.25 * np.real(np.conj(E_c) @ α @ E_c)

    scale = np.array([1e-9] * 3 + [1e-5] * 3)
    H = np.zeros((6, 6))
    for i in range(6):
        for j in range(6):
            ei, ej = np.eye(6)[i] * scale[i], np.eye(6)[j] * scale[j]
            H[i, j] = (U(ei + ej) - U(ei - ej) - U(-ei + ej) + U(-ei - ej)) / (4 * scale[i] * scale[j])
    exp = cs.librational_expansion(trap, E0c, α_c)
    K_θθ = exp['K_θθ_CS'] + exp['K_θθ_cav']
    K_rθ = exp['K_rθ_CS'] + exp['K_rθ_cav']
    # the small off-diagonal entries carry finite-difference (second-order stencil) error of a few
    # 10⁻⁶ of the largest entry, which differs between platforms and numpy versions
    assert np.allclose(H[3:, 3:], K_θθ, rtol=1e-4, atol=1e-5 * np.max(np.abs(K_θθ)))
    assert np.allclose(H[:3, 3:], K_rθ, rtol=1e-4, atol=1e-5 * np.max(np.abs(K_rθ)))
    # the static torque is minus the first derivative (the tweezer exerts none on the aligned particle)
    h = 1e-4
    τ = np.array([-(U(np.eye(6)[3 + j] * h) - U(-np.eye(6)[3 + j] * h)) / (2 * h) for j in range(3)])
    assert np.max(np.abs(τ)) > 1e-23
    np.testing.assert_allclose(mt.librational_static_torques[1], τ, rtol=1e-6, atol=1e-6 * np.max(np.abs(τ)))


def test_librational_frequencies_and_damping():
    mt = libration_multitrap(π/2, static_cavity_shifts=False)
    trap = mt.traps[0]
    for axis in ('α', 'γ'):
        dim = mt.dimensions[f'{axis}1']
        assert dim.Ω == pytest.approx(trap.Ωθ[axis], rel=1e-12)
        assert dim.Γ == trap.Γrot_j[axis]
        assert dim.zpf == pytest.approx(np.sqrt(ħ / (2 * trap.Ij[axis] * dim.Ω)))
        assert dim.m == trap.Ij[axis]


def test_all_methods_agree_with_librations():
    mt = libration_multitrap(π/4)
    reference = mt.homodyne_spectrum(Q.LINEAR_AMPLIFIER_MODEL)
    for method in (Q.HYBRID_LINEAR_AMPLIFIER_MODEL, Q.NUMERICAL_HYBRIDISATION, Q.ANALYTIC_INSIDE_CAVITY, Q.ANALYTIC_CAVITY_OUTPUT):
        assert np.allclose(mt.homodyne_spectrum(method), reference, rtol=1e-8)
    for label in ('α1', 'γ1'):
        spectrum = mt.position_power_spectrum(label, Q.LINEAR_AMPLIFIER_MODEL)
        assert np.all(np.isfinite(spectrum)) and np.max(spectrum) > 0


@pytest.mark.parametrize('ζ', [0, 40 * degrees])
def test_free_space_jacobian_matches_trap_libration_frequencies(ζ):
    """Jacobian of the rigid-body drift at the aligned equilibrium: the libration eigenfrequencies
    are Trap.Ωθ (the linear model of MultiTrap without a cavity) for a particle along y, and those of
    Trap.libration_modes for any direction of the polarisation (here in a round beam)"""
    particle = Spheroid(a=70*nm, b=50*nm, orientation=body_axis_to_quaternion((-np.sin(ζ), np.cos(ζ), 0)))
    waists = {} if ζ == 0 else {'wx0': 0.7*μm, 'wy0': 0.7*μm}
    trap = Trap(tweezer=Tweezer(polarisation=Tweezer.elliptical_polarisation(0, ζ), **waists), particle=particle)
    sim = RigidBodySimulation(trap=trap, num_samples=1, Δt=1e-9, gas_damping=False)
    X0 = sim.initial_state()
    # coordinates: small rotation vector θ (lab) and the lab angular momentum
    def f(v):
        θ, L_lab = v[:3], v[3:]
        q = quaternion_multiply(quaternion_from_rotation_vector(θ), X0[6:10])
        R = quaternion_to_rotation_matrix(q)
        X = X0.copy()
        X[6:10] = q
        X[10:13] = R.T @ L_lab
        dX = sim.drift(0.0, X)
        ω_lab = R @ (sim.inertia_inverse @ X[10:13])
        return np.concatenate([ω_lab, R @ dX[10:13]])  # dθ/dt ≈ ω_lab, dL_lab/dt = R τ_b (no ω × L at rest)
    h = np.concatenate([np.full(3, 1e-7), np.full(3, 1e-30)])
    J = np.zeros((6, 6))
    for j in range(6):
        e = np.eye(6)[j] * h[j]
        J[:, j] = (f(e) - f(-e)) / (2 * h[j])
    eigenvalues = np.linalg.eigvals(J)
    frequencies = np.sort(np.abs(eigenvalues.imag))[::2]
    # the round-off of the finite differences is an offset of the squares, which matters for the free rotation
    squares = trap.libration_modes[0]**2
    assert np.allclose(frequencies**2, squares, rtol=2e-6, atol=1e-11 * np.max(squares))
    if ζ == 0:
        assert np.allclose(frequencies, np.sort(list(trap.Ωθ.values())), rtol=1e-6, atol=1.0)


# --------------------------------------------------------------------------------------------------
# built-in controls and the compiled loop
# --------------------------------------------------------------------------------------------------
def controlled_simulation(**kwargs):
    trap = Trap(fields=[Tweezer(polarisation=Tweezer.elliptical_polarisation(0.2)), Feedback(1e4, 2e4, 3e4)],
                particle=aligned_spheroid(), gas=Gas(P=1 * mbar), β=1.3, ψ=0.4)
    common = {'trap': trap, 'num_samples': 1500, 'Δt': 5e-9, 'seed': 3, 'recoil': True,
                  'parametric_feedback': {'gain': 1e-7, 'lab_axis': (1, 0, 0)},
                  'torque_drive': {'amplitude': (0, 0, 1e-22), 'ω': 2 * π * 1e5}, 'angular_damping': (1e3, 0, 0),
                  'ω0': (1e4, 2e4, 3e4)}
    common.update(kwargs)
    return RigidBodySimulation(**common)


def noise_densities(sim):
    """
    3×3 noise densities of dp/dt (lab frame) and dL/dt (body frame) at the initial state, from what sim.noise_apply makes of
    each of the independent noises
    """
    S = sim.noise_spectral_densities()
    columns = np.array([sim.noise_apply(sim.initial_state(), unit) for unit in np.eye(len(S))])
    return tuple(np.einsum('k,ki,kj->ij', S, columns[:, part], columns[:, part]) for part in (slice(3, 6), slice(10, 13)))


def test_rigid_body_gas_noise_keeps_the_thermal_distribution():
    particle = Ellipsoid(90*nm, 65*nm, 40*nm, orientation=axis_angle_quaternion((1, -2, 0.5), 0.9))
    gas = Gas(P=3 * mbar, T=250.0)
    sim = RigidBodySimulation(trap=Trap(fields=[], particle=particle, gas=gas), num_samples=5, Δt=1e-9, seed=1)
    # the friction of the equations of motion, from the drift itself: dp/dt = -A p, dL/dt = -B L (L small enough to drop ω × L)
    def friction(index, step):
        X = np.array([sim.initial_state()] * 2)
        X[:, index] += [step, -step]
        return (sim.drift(0.0, X[1]) - sim.drift(0.0, X[0])) / (2 * step)
    A = np.array([friction(3 + j, 1e-20)[3:6] for j in range(3)]).T
    B = np.array([friction(10 + j, 1e-30)[10:13] for j in range(3)]).T
    # the momenta keep the covariances m kB T and I kB T if the noise density is what the friction takes from them
    m, I = particle.m, particle.inertia_tensor
    S_p, S_L = noise_densities(sim)
    np.testing.assert_allclose(S_p, m * kB * gas.T * (A + A.T), rtol=1e-6, atol=1e-6 * S_p.max())
    np.testing.assert_allclose(S_L, kB * gas.T * (B @ I + I @ B.T), rtol=1e-6, atol=1e-6 * S_L.max())
    np.testing.assert_allclose(np.diag(S_L), 2 * kB * gas.T * np.diag(particle.rotational_damping_tensor(gas) @ I), rtol=1e-9)


def test_rigid_body_recoil_noise_of_a_turned_particle():
    particle = Ellipsoid(90*nm, 65*nm, 40*nm, orientation=axis_angle_quaternion((1, -2, 0.5), 0.9))
    tweezer = Tweezer(polarisation=Tweezer.elliptical_polarisation(0.3, 0.5))
    # a pressure at which the recoil and the gas give noises of the same order
    trap = Trap(fields=[tweezer], particle=particle, gas=Gas(P=1e-8 * mbar))
    (S_p_gas, S_L_gas), (S_p, S_L) = (
        noise_densities(RigidBodySimulation(trap=trap, num_samples=5, Δt=1e-9, seed=1, recoil=recoil)) for recoil in (False, True)
    )
    # the torque noise in the frame of the particle, where α is diagonal: M_il = Σ_k ε_ilk (α_l - α_k) E_k in the notation of
    # levisim.physics.rotation
    R0 = Rotation.from_quat(np.roll(particle.orientation, -1)).as_matrix()  # (x, y, z, w) in scipy
    E = R0.T @ tweezer.polarisation * tweezer.E0
    α = np.diag(particle.body_effective_polarisability_tensor(tweezer.k))
    S_τ = np.zeros((3, 3))
    for i, j, l in ((0, 1, 2), (1, 2, 0), (2, 0, 1)):
        S_τ[i, i] = abs(α[j] - α[l])**2 * (abs(E[j])**2 + abs(E[l])**2)
        S_τ[i, j] = S_τ[j, i] = -np.real((α[l] - α[j]) * np.conj(α[l] - α[i]) * E[j] * np.conj(E[i]))
    S_τ *= ħ * tweezer.k**3 / (12 * π * ε0)
    np.testing.assert_allclose(S_L - S_L_gas, S_τ, rtol=1e-9, atol=1e-9 * S_τ.max())
    S_F = tweezer.noise(particle)
    np.testing.assert_allclose(S_p - S_p_gas, S_F, rtol=1e-9, atol=1e-9 * S_F.max())


def test_recorded_angles_and_velocities_against_the_rotation_matrices():
    particle = Ellipsoid(90*nm, 65*nm, 40*nm, orientation=axis_angle_quaternion((1, -2, 0.5), 0.9))
    ω0 = np.array([3e5, -2e5, 4e5])
    sim = RigidBodySimulation(trap=free_trap(particle), num_samples=1500, Δt=2e-9, ω0=ω0, gas_damping=False,
                              record_angular_velocity=True, zero_mean=False)
    np.testing.assert_allclose(sim.angular_velocities_lab()[0], ω0, rtol=1e-12)
    R = Rotation.from_quat(sim.quaternions[:, [1, 2, 3, 0]]).as_matrix()  # body to lab, (x, y, z, w) in scipy
    θ = np.array([sim.traces[axis].values for axis in 'αβγ']).T
    assert np.max(np.abs(θ)) > 0.5  # a turn of the order of a radian
    np.testing.assert_allclose(Rotation.from_rotvec(θ).as_matrix() @ R[0], R, atol=1e-12)
    # R(t + Δt) R(t - Δt)ᵀ is the rotation by 2 ω Δt about the lab axes
    ω = Rotation.from_matrix(R[2:] @ R[:-2].transpose(0, 2, 1)).as_rotvec() / (2 * sim.Δt)
    recorded = np.array([sim.traces[axis].values for axis in ('ωx', 'ωy', 'ωz')]).T
    assert np.max(np.abs(np.ptp(recorded, axis=0))) > 1e5  # the lab velocity precesses
    np.testing.assert_allclose(recorded[1:-1], ω, atol=1e-5 * np.linalg.norm(ω0))


def test_rigid_body_force_noise_contains_the_directed_noise_of_the_trap():
    from levisim.simulation import FreeSpaceSimulation
    β, ψ = 1.3, 25 * degrees
    particle = aligned_spheroid()
    gas = Gas(P=5 * mbar)
    trap = Trap(tweezer=Tweezer(), particle=particle, gas=gas, β=β, ψ=ψ)
    # fluctuation-dissipation for the gas and β² times the thermal noise density along (cos ψ, sin ψ, 0), as in the free-space
    # simulation of the same trap
    n = np.array([np.cos(ψ), np.sin(ψ), 0])
    S = 2 * kB * gas.T * particle.m * (trap.Γth_tensor + β**2 * trap.Γth * np.outer(n, n))
    sim = RigidBodySimulation(trap=trap, num_samples=5, Δt=1e-9, seed=1)
    np.testing.assert_allclose(noise_densities(sim)[0], S, rtol=1e-12, atol=1e-12 * S.max())
    np.testing.assert_allclose(sim.momentum_noise_psd, S, rtol=1e-12, atol=1e-12 * S.max())
    free = FreeSpaceSimulation(trap=trap, num_samples=5, Δt=1e-9, seed=1)
    G = free.noise_matrix()[3:6]
    np.testing.assert_allclose(G @ np.diag(free.noise_spectral_densities()) @ G.T, S, rtol=1e-12, atol=1e-12 * S.max())
    # the tweezer shorthand has β = √2; without gas noise there is neither
    assert Trap(tweezer=Tweezer(), particle=particle).β == pytest.approx(np.sqrt(2), rel=1e-15, abs=0)
    for quiet in ({'gas_noise': False}, {'gas_damping': False}):
        assert not np.any(noise_densities(RigidBodySimulation(trap=trap, num_samples=5, Δt=1e-9, seed=1, **quiet)))


def test_rigid_body_says_that_it_does_not_use_measured_frequencies():
    measured = {'x': 200 * kHz, 'y': 170 * kHz, 'z': 60 * kHz, 'γ': 500 * kHz}
    trap = Trap(tweezer=Tweezer(), particle=aligned_spheroid(), override_Ω_dict=measured, finite_size_torque=False)
    with pytest.warns(LevisimWarning, match=r'not its measured frequencies \(override_Ω_dict: x, y, z, γ\)\. ') as record:
        sim = RigidBodySimulation(trap=trap, num_samples=5, Δt=1e-9, gas_damping=False)
    assert [w.filename for w in record] == [__file__]  # it points at the line of the user
    # the motion has the frequencies of the beam: 161.5, 140.2 and 36.2 kHz
    beam = Trap(tweezer=Tweezer(), particle=aligned_spheroid(), finite_size_torque=False)
    X = sim.initial_state().copy()
    X[:3] = 1e-12
    force, _, _ = sim.forces_and_torques(0.0, X)
    np.testing.assert_allclose(np.sqrt(-force / (sim.m * X[:3])), [beam.Ωx, beam.Ωy, beam.Ωz], rtol=1e-8)
    assert sim.trap.Ωx == 200 * kHz
    # the finite-size torque is the exception: it takes the curvature of the trap from them
    trap = Trap(tweezer=Tweezer(), particle=aligned_spheroid(), override_Ω_dict=measured)
    with pytest.warns(LevisimWarning, match='only the finite-size torque takes its curvature from them'):
        RigidBodySimulation(trap=trap, num_samples=5, Δt=1e-9, gas_damping=False)


@needs_numba
@pytest.mark.parametrize('method', ['vector_4', 'vector_2'])
def test_numba_rigid_body_matches_numpy(method):
    a = controlled_simulation(backend='numpy', RK_method=method)
    b = controlled_simulation(backend='numba', RK_method=method)
    assert b.backend_used == 'numba'
    scale = np.abs(a.X).max(axis=0) + 1e-300
    assert np.max(np.abs(a.X - b.X) / scale) < 1e-12
    assert b.quaternion_norm_error() < 1e-14


def test_callables_run_the_numpy_loop():
    sim = controlled_simulation(backend='auto', num_samples=50, external_torque=lambda t, X: np.zeros(3))
    assert sim.backend_used == 'numpy'


def test_angular_damping_and_torque_drive():
    particle = Spheroid(a=70*nm, b=50*nm)
    I = particle.inertia_tensor[2, 2]
    # a constant torque about the symmetry axis spins the particle up linearly; damping saturates it
    sim = RigidBodySimulation(trap=free_trap(particle), num_samples=2000, Δt=1e-8, gas_damping=False, backend='numpy',
                              torque_drive={'offset': (0, 0, 1e-24)}, angular_damping=(0, 0, 2e5))
    ω = sim.angular_velocities_lab()[:, 2]
    t = sim.time_array
    expected = 1e-24 / (I * 2e5) * (1 - np.exp(-2e5 * t))
    assert np.max(np.abs(ω - expected)) < 1e-6 * expected[-1]
    # an oscillating torque τ cos(ω t + φ) alone: L_z = τ (sin(ω t + φ) - sin φ)/ω
    τ, ω_drive, φ = 3e-24, 2 * π * 1.7e5, 0.6
    sim = RigidBodySimulation(trap=free_trap(particle), num_samples=2000, Δt=1e-8, gas_damping=False,
                              torque_drive={'amplitude': (0, 0, τ), 'ω': ω_drive, 'phase': φ})
    expected = τ * (np.sin(ω_drive * sim.time_array + φ) - np.sin(φ)) / ω_drive
    np.testing.assert_allclose(sim.angular_momenta_lab()[:, 2], expected, atol=1e-6 * τ / ω_drive)


@pytest.mark.slow
def test_parametric_feedback_cools_at_the_harmonic_rate():
    # η = G·s·ṡ with s = x̂·(R ẑ_body) = -θγ removes the energy of a harmonic librator at G Ω² E²/2K,
    # so E(t) = E0/(1 + G Ω² E0 t/2K); a negative gain heats
    trap = Trap(tweezer=Tweezer(), particle=aligned_spheroid(), gas=Gas(P=1 * mbar))
    Ω, K, I = trap.Ωθ['γ'], trap.torque_stiffness_tensor[2, 2], trap.Ij['γ']
    E0 = 0.5 * I * 1e4**2
    period = 2 * π / Ω
    num_samples, Δt = 40_000, period / 400
    T = num_samples * Δt
    gain = 2 * K / (Ω**2 * E0 * T)  # halves the energy over the run
    energies = {}
    for sign in (1, -1):
        sim = RigidBodySimulation(trap=trap, num_samples=num_samples, Δt=Δt, gas_damping=False, ω0=(0, 0, 1e4),
                                  parametric_feedback={'gain': sign * gain, 'body_axis': (0, 0, 1), 'lab_axis': (1, 0, 0)})
        n = sim.lab_directions((0, 0, 1))
        ω = sim.angular_velocities_lab()
        θ, θ_dot = -n[:, 0], -np.cross(ω, n)[:, 0]
        E = 0.5 * I * θ_dot**2 + 0.5 * K * θ**2
        energies[sign] = E[-400:].mean()  # over the last period
    assert energies[1] == pytest.approx(E0 / 2, rel=0.03, abs=0)
    assert energies[-1] > E0


@pytest.mark.parametrize('backend', ['numpy', pytest.param('numba', marks=needs_numba)])
def test_the_intensity_of_the_light_does_not_fall_below_zero(backend):
    """Three loops of max_modulation = 0.5 multiplied it by -0.5, and the tweezer pushed the particle out"""
    # the long axis is 0.1 rad off the polarisation and turns back (or on): s·ṡ < 0 (> 0), every loop at its limit
    turned = quaternion_multiply(axis_angle_quaternion((0, 0, 1), 0.1), body_axis_to_quaternion((0, 1, 0)))
    trap = Trap(tweezer=Tweezer(), particle=Spheroid(a=70*nm, b=50*nm, orientation=turned))

    def push(loops, rate, **limit):
        sim = RigidBodySimulation(trap=trap, r0=(50*nm, 0, 0), ω0=(0, 0, rate), num_samples=1, Δt=1e-10, gas_damping=False, backend=backend,
                                  parametric_feedback=[{'gain': 1.0, 'body_axis': (0, 0, 1), 'lab_axis': (1, 0, 0), **limit}] * loops)
        return sim.X[1, 3]

    pushes = np.array([push(loops, -1e5) for loops in (0, 1, 2, 3)] + [push(3, 1e5)])
    assert pushes[0] < 0
    np.testing.assert_allclose(pushes / pushes[0], [1, 0.5, 0, 0, 2.5], rtol=1e-4, atol=1e-12)
    for limit in (1.5, -0.1):
        with pytest.raises(ValueError, match='max_modulation'):
            push(1, -1e5, max_modulation=limit)


def test_nonlinear_cavity_model_rejects_librations():
    mt = libration_multitrap(π/4)
    with pytest.raises(NotImplementedError, match='translations only'):
        mt.simulate(model='nonlinear', num_samples=10)


# --------------------------------------------------------------------------------------------------
# finite-size alignment torque in an anisotropic trap
# --------------------------------------------------------------------------------------------------
def test_finite_size_torque_against_finite_differences_and_kamba_eq3():
    from levisim.physics.particle import quaternion_to_rotation_matrix
    from levisim.physics.rotation import (
        finite_size_potential,
        finite_size_torque,
        finite_size_torque_stiffness,
        quaternion_from_rotation_vector,
        second_moment_tensor,
    )
    particle = Ellipsoid(176*nm, 175.3*nm, 174.5*nm)
    m = particle.m
    S_body = second_moment_tensor(particle.inertia_tensor) / m
    assert np.allclose(S_body, np.diag([176**2, 175.3**2, 174.5**2]) * nm**2 / 5, rtol=1e-12, atol=0)
    k = m * np.diag([65.0, 73.5, 205.0])**2 * (2 * π * 1e3)**2
    R0 = quaternion_to_rotation_matrix(quaternion_from_rotation_vector([0.2, -0.3, 0.1]))
    S = R0 @ S_body @ R0.T
    h = 1e-5
    U = lambda θ: finite_size_potential(k, quaternion_to_rotation_matrix(quaternion_from_rotation_vector(θ)) @ S
                                        @ quaternion_to_rotation_matrix(quaternion_from_rotation_vector(θ)).T)
    τ_fd = np.array([-(U(h * e) - U(-h * e)) / (2 * h) for e in np.eye(3)])
    assert np.allclose(finite_size_torque(k, S), τ_fd, rtol=1e-6, atol=1e-6 * np.abs(τ_fd).max())  # finite-difference round-off
    # Kamba et al. (2023), Eq. (3), aligned axes: Ω_lx² = (Ωz² - Ωy²)(q² - r²)/(q² + r²)
    K = finite_size_torque_stiffness(k, S_body)
    I = particle.inertia_tensor
    Ω2 = np.diag(k) / m
    p, q, r = 176.0, 175.3, 174.5
    assert K[0, 0] / I[0, 0] == pytest.approx((Ω2[2] - Ω2[1]) * (q**2 - r**2) / (q**2 + r**2), rel=1e-10)
    assert K[1, 1] / I[1, 1] == pytest.approx((Ω2[2] - Ω2[0]) * (p**2 - r**2) / (p**2 + r**2), rel=1e-10)
    assert K[2, 2] / I[2, 2] == pytest.approx((Ω2[1] - Ω2[0]) * (p**2 - q**2) / (p**2 + q**2), rel=1e-10)


def energy_of_the_whole_particle(tweezer, α_body, semi_axes, R):
    """-¼ ∫ Re(E*·α·E) dV/V over an ellipsoid with the axes R in the beam (generalised Rayleigh–Gans), by Gauss quadrature"""
    x, weights = np.polynomial.legendre.leggauss(8)
    ρ, cosθ, φ = np.meshgrid((x + 1) / 2, x, 2 * π * np.arange(12) / 12, indexing='ij')
    sinθ = np.sqrt(1 - cosθ**2)
    points = np.stack([ρ * sinθ * np.cos(φ), ρ * sinθ * np.sin(φ), ρ * cosθ]).reshape(3, -1) * np.reshape(semi_axes, (3, 1))
    w = np.broadcast_to((weights * (x + 1)**2)[:, None, None] * weights[None, :, None], ρ.shape).ravel()
    X, Y, Z = R @ points
    wz2 = 1 + (Z / tweezer.zR)**2
    intensity = np.exp(-2 * (X**2 / tweezer.wx0**2 + Y**2 / tweezer.wy0**2) / wz2) / wz2
    e = tweezer.polarisation
    a = np.real(np.conj(e) @ (R @ α_body @ R.T) @ e)
    return -0.25 * tweezer.E0**2 * a * np.sum(w * intensity) / np.sum(w)


GYROTROPIC = np.array([[2.1, 0.1j, 0], [-0.1j, 2.1, 0], [0, 0, 2.1]])  # permittivity of a particle magnetised along z


@pytest.mark.parametrize('ψ, ζ, permittivity', [(0.3, 0.0, 2.1), (0.4, 0.5, GYROTROPIC)])
def test_finite_size_torque_is_the_derivative_of_the_energy_of_the_whole_particle(ψ, ζ, permittivity):
    # small against the waist, so that the quadratic expansion of the intensity is good to 6e-4
    semi_axes = np.array([6*nm, 10*nm, 15*nm])
    tweezer = Tweezer(wx0=0.7*μm, wy0=0.9*μm, polarisation=Tweezer.elliptical_polarisation(ψ, ζ))
    q = axis_angle_quaternion((1, 2, -1), 0.8)
    particle = Ellipsoid(*semi_axes, orientation=q, material=Material('glass', 2200.0, permittivity=permittivity))
    α_body = particle.body_effective_polarisability_tensor(tweezer.k)
    trap, point = Trap(fields=[tweezer], particle=particle), Trap(fields=[tweezer], particle=particle, finite_size_torque=False)

    def energy(θ1, θ2=np.zeros(3)):
        """what the extent of the particle changes, after a rotation θ1 and then θ2"""
        R = quaternion_to_rotation_matrix(quaternion_multiply(
            quaternion_from_rotation_vector(θ2), quaternion_multiply(quaternion_from_rotation_vector(θ1), q)))
        a = np.real(np.conj(tweezer.polarisation) @ (R @ α_body @ R.T) @ tweezer.polarisation)
        return energy_of_the_whole_particle(tweezer, α_body, semi_axes, R) + 0.25 * tweezer.E0**2 * a

    h, axes = 2e-3, np.eye(3)
    torque = lambda θ: np.array([(energy(θ, -h * e) - energy(θ, h * e)) / (2 * h) for e in axes])
    τ = torque(np.zeros(3))
    np.testing.assert_allclose(trap.static_torque - point.static_torque, τ, atol=1e-3 * np.abs(τ).max())
    K = np.stack([(torque(-h * e) - torque(h * e)) / (2 * h) for e in axes], axis=1)
    np.testing.assert_allclose(trap.torque_stiffness_tensor - point.torque_stiffness_tensor, K, atol=1e-3 * np.abs(K).max())


def test_libration_frequencies_with_the_finite_size_of_the_particle():
    particle = aligned_spheroid()  # 70:50 nm along the polarisation
    tweezer = Tweezer()
    R0 = quaternion_to_rotation_matrix(particle.orientation)
    α_body = particle.body_effective_polarisability_tensor(tweezer.k)
    trap = Trap(tweezer=tweezer, particle=particle)
    for i, axis in ((0, 'α'), (2, 'γ')):
        h = 5e-3 * np.eye(3)[i]
        U = [energy_of_the_whole_particle(tweezer, α_body, (50*nm, 50*nm, 70*nm),
                                          quaternion_to_rotation_matrix(quaternion_from_rotation_vector(s * h)) @ R0) for s in (-1, 0, 1)]
        K = (U[0] - 2 * U[1] + U[2]) / h[i]**2
        assert trap.Ωθ[axis] == pytest.approx(np.sqrt(K / trap.Ij[axis]), rel=1e-4, abs=0)
    assert trap.Ωθ['γ'] / (2 * π * 1e3) == pytest.approx(829.64, rel=1e-4, abs=0)


@pytest.mark.parametrize('beams', [1, 2])
def test_rigid_body_has_the_torque_of_the_trap_at_every_orientation(beams):
    fields = [Tweezer(polarisation=Tweezer.elliptical_polarisation(0.4, 0.5)), Tweezer(wx0=1.1*μm, wy0=0.8*μm)][:beams]
    start, turned = (Ellipsoid(60*nm, 90*nm, 150*nm, orientation=q, material=Material('magnetised glass', 2200.0, permittivity=GYROTROPIC))
                     for q in (axis_angle_quaternion((1, 2, -1), 0.8), axis_angle_quaternion((-1, 1, 2), 2.1)))
    common = {'trap': Trap(fields=fields, particle=start), 'gas_damping': False, 'Δt': 2e-9, 'num_samples': 200}
    sim = RigidBodySimulation(backend='numpy', **common)
    X = sim.X0.copy()
    X[:6], X[6:10] = 0, turned.orientation
    _, τ_body, R = sim.forces_and_torques(0.0, X)
    np.testing.assert_allclose(R @ τ_body, Trap(fields=fields, particle=turned).static_torque, rtol=1e-9)
    if beams == 1 and numba_available():
        compiled = RigidBodySimulation(backend='numba', **common)
        np.testing.assert_allclose(compiled.X, sim.X, rtol=1e-9, atol=1e-12 * np.abs(sim.X).max())


def test_finite_size_torque_in_trap_and_rigid_body():
    particle = Spheroid(a=70*nm, b=50*nm, orientation=body_axis_to_quaternion((0, 1, 0)))
    plain = Trap(tweezer=Tweezer(), particle=particle, gas=Gas(P=1 * mbar), finite_size_torque=False)
    extended = Trap(tweezer=Tweezer(), particle=particle, gas=Gas(P=1 * mbar))
    # on by default for a non-spherical particle: α and γ split (the beam axis is softer); off: the
    # point-dipole torques alone leave them degenerate
    assert extended.finite_size_torque and not plain.finite_size_torque
    assert plain.Ωθ['α'] == pytest.approx(plain.Ωθ['γ'], rel=1e-12)
    assert extended.Ωθ['α'] < plain.Ωθ['α'] < extended.Ωθ['γ']
    common = {'trap': extended, 'num_samples': 3000, 'Δt': 2e-9, 'seed': 4, 'recoil': True, 'ω0': (1e5, 2e4, -1e5)}
    if numba_available():
        numba_run = RigidBodySimulation(backend='numba', **common)
        numpy_run = RigidBodySimulation(backend='numpy', **common)
        assert numba_run.backend_used == 'numba'
        assert np.allclose(numba_run.X, numpy_run.X, rtol=1e-9, atol=1e-12 * np.abs(numpy_run.X).max(axis=0))
    # the time-domain libration frequencies follow the extended trap
    sim = RigidBodySimulation(trap=extended, num_samples=20000, Δt=2e-9, gas_damping=False, ω0=(1e3, 0, 0))
    θ = sim.lab_directions((0, 0, 1))[:, 2]
    crossings = np.flatnonzero(np.diff(np.sign(θ)) > 0)
    Ω_sim = 2 * π / (np.diff(crossings).mean() * sim.Δt)
    assert Ω_sim == pytest.approx(extended.Ωθ['α'], rel=2e-3)


@pytest.mark.slow
def test_rotating_anisotropic_nanorod_translational_fdt_and_numba_parity():
    """Translational noise rotates with R(q(t)), preserving FDT/equipartition and NumPy/Numba parity."""

    # High-aspect-ratio prolate nanorod (strongly anisotropic translational friction tensor)
    nanorod = Spheroid(a=150 * nm, b=30 * nm, orientation=body_axis_to_quaternion((1, 0, 0)))
    trap_free = Trap(fields=[], particle=nanorod, gas=Gas(P=20 * mbar, T=300.0))

    # 1. Exact instantaneous FDT covariance check at an arbitrary rotated orientation q
    sim_check = RigidBodySimulation(trap=trap_free, num_samples=1, Δt=1e-8, seed=1, backend='numpy')
    q_rot = axis_angle_quaternion((1.0, 2.0, -1.0), 1.1)
    R_rot = quaternion_to_rotation_matrix(q_rot)
    X_rot = sim_check.X0.copy()
    X_rot[6:10] = q_rot
    S_vec = sim_check.noise_spectral_densities()
    # Apply noise_apply to basis vectors scaled by sqrt(S_k) to form instantaneous diffusion matrix
    L_lab = np.column_stack([sim_check.noise_apply(X_rot, np.eye(len(S_vec))[k] * np.sqrt(S_vec[k]))[3:6] for k in range(3)])
    D_lab = L_lab @ L_lab.T
    expected_D_lab = 2 * kB * trap_free.gas.T * nanorod.m * (R_rot @ sim_check.Γ_cm @ R_rot.T)
    np.testing.assert_allclose(D_lab, expected_D_lab, rtol=1e-12, atol=1e-40)

    # 2. Python vs Numba parity for rotating anisotropic nanorod (both vector_4 and vector_2, with recoil)
    if numba_available():
        trap_tw = Trap(tweezer=Tweezer(), particle=nanorod, gas=Gas(P=5 * mbar, T=300.0))
        for method in ('vector_4', 'vector_2'):
            common = dict(
                trap=trap_tw, num_samples=1000, Δt=2e-9, seed=9,
                RK_method=method, recoil=True, ω0=(3e5, -2e5, 4e5),
            )
            run_np = RigidBodySimulation(backend='numpy', **common)
            run_nb = RigidBodySimulation(backend='numba', **common)
            assert run_nb.backend_used == 'numba'
            assert np.allclose(
                run_nb.X, run_np.X, rtol=1e-9, atol=1e-12 * np.maximum(np.abs(run_np.X).max(axis=0), 1e-30),
            )

    # 3. Translational & rotational kinetic energy equipartition for freely rotating nanorod
    sim_eq = RigidBodySimulation(
        trap=trap_free, num_samples=80_000, Δt=5e-8, seed=17,
        ω0=(5e5, 3e5, -4e5), backend='auto',
    )
    KE_trans = sim_eq.translational_kinetic_energies()[20_000:]
    KE_rot = sim_eq.rotational_kinetic_energies()[20_000:]
    assert np.mean(KE_trans) == pytest.approx(1.5 * kB * trap_free.gas.T, rel=0.18, abs=0)
    assert np.mean(KE_rot) == pytest.approx(1.5 * kB * trap_free.gas.T, rel=0.18, abs=0)
