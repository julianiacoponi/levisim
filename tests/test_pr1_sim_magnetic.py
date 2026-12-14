"""
Regression tests for PR 1 core physics, magnetic sources, RigidBodySimulation and NonlinearCavityModel:
- CuboidMagnet Numba exterior edge-extension guards & face-plane continuity (PT-C7)
- MagneticTrap.required_B_gradB zero-susceptibility guard (PT-m8)
- RigidBodySimulation: Kick gas forwarding, EddyCurrentDamping & PaulTrap damping/noise/FDT,
  max_time_step warnings, and live-orientation PhotonRecoil (PT-C8)
- NonlinearCavityModel: per-axis Γth_j, non-optical drive.φ, and PaulTrap secular_force (PT-m9)
"""

import importlib
import sys
import types
import warnings

import numpy as np
import pytest

from levisim.core.constants import kB, μ0
from levisim.core.units import Hz, kHz, mbar, mm, nm, μm, μs
from levisim.multiphysics.multitrap import MultiTrap
from levisim.physics import Cavity, Gas, Sphere, Trap, Tweezer
from levisim.physics.fields import (
    CuboidMagnet,
    EddyCurrentDamping,
    Gravity,
    HarmonicPotential,
    LocalFieldExpansion,
    MagneticTrap,
    PaulTrap,
    PhotonRecoil,
)
from levisim.physics.kick import Kick
from levisim.physics.material import Material
from levisim.physics.materials import FUSED_SILICA
from levisim.physics.particle import axis_angle_quaternion, quaternion_to_rotation_matrix
from levisim.physics.shapes import Spheroid
from levisim.simulation.backends import numba_available
from levisim.simulation.nonlinear_cavity import NonlinearCavityModel
from levisim.simulation.rigid_body import RigidBodySimulation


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
    Γ_lab_total = sim.Γ_cm + sim.Γ_field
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
    mtrap.traps = [non_optical_trap]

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
