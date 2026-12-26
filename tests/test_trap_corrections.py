"""
Corrections of `Trap` and its use in `MultiTrap` (levisim 1.0)

- the tweezer potential `Trap.Utw` (and `Tweezer.potential`, `U_depth`) is the cycle-averaged dipole
  energy, whose curvature is the stiffness and whose gradient is the force (bit-identical to before)
- the off-diagonal stiffness of a trap's combined fields couples the axes of its particle in
  `MultiTrap`: the normal modes of a misaligned hybrid trap against the eigenvalues of its Hessian
- a hybrid Paul trap in `MultiTrap` has the exact (Floquet) secular frequencies, checked against an
  independent Hill-determinant solution of Mathieu's equation
- directed force noise β: √2 for the tweezer shorthand, 0 for traps built with fields=
- the finite-size torque is on by default for non-spherical particles in optical and magnetic traps,
  off for spheres
"""
import numpy as np
import pytest
from numpy.polynomial import chebyshev
from scipy.integrate import quad
from scipy.optimize import brentq

from levisim.core.constants import ħ
from levisim.core.units import Hz, mbar, mm, nm, μm
from levisim.core.warnings import LevisimWarning
from levisim.multiphysics.multitrap import MultiTrap
from levisim.physics import Spheroid
from levisim.physics.bead import Bead
from levisim.physics.fields import HarmonicPotential, PaulTrap
from levisim.physics.gas import Gas
from levisim.physics.particle import Sphere
from levisim.physics.shapes import Dumbbell, Ellipsoid
from levisim.physics.tabulated import TabulatedParticle
from levisim.physics.trap import Trap
from levisim.physics.tweezer import Tweezer


def rotation_z(angle):
    c, s = np.cos(angle), np.sin(angle)
    return np.array([[c, -s, 0.0], [s, c, 0.0], [0.0, 0.0, 1.0]])


# --------------------------------------------------------------------------------------------------
# decision 33: the tweezer potential is the cycle-averaged one
# --------------------------------------------------------------------------------------------------
def test_potential_curvature_is_the_stiffness_and_its_gradient_the_force():
    trap = Trap()
    h = 1e-3 * trap.tweezer.w0
    for j, axis in enumerate('xyz'):
        e = np.eye(3)[j] * h
        curvature = (trap.Utw(*e) - 2 * trap.Utw(0, 0, 0) + trap.Utw(*(-e))) / h**2
        assert curvature == pytest.approx(trap.kj[axis], rel=1e-5, abs=0)
    r = np.array([0.13, -0.21, 0.4]) * trap.tweezer.w0
    h = 1e-4 * trap.tweezer.w0          # truncation error (h/w0)² ~ 1e-8 of the force
    gradient = np.array([(trap.Utw(*(r + h*e)) - trap.Utw(*(r - h*e))) / (2*h) for e in np.eye(3)])
    assert -gradient == pytest.approx(np.array(trap.Ftw(*r)), rel=1e-7, abs=0)
    assert trap.U_depth == pytest.approx(np.real(trap.α_eff) * trap.tweezer.E0**2 / 4, rel=1e-14, abs=0)
    assert trap.v_escape == pytest.approx(np.sqrt(2 * trap.U_depth / trap.bead.m), rel=1e-14, abs=0)
    assert trap.tweezer.potential(r, trap.bead) == trap.Utw(*r)


def test_tweezer_force_is_bit_identical_to_the_peak_energy_form():
    """The levisim <= 0.1 force 0.5·(4x/wx²)·U with the peak energy U = -(Re α/2)|E|²"""
    trap = Trap()
    tweezer, α = trap.tweezer, np.real(trap.α_eff)
    rng = np.random.default_rng(3)
    for r in rng.normal(scale=0.3 * tweezer.w0, size=(50, 3)):
        x, y, z = r
        U_peak = -(α / 2) * tweezer.E_field_amplitude(x, y, z)**2
        legacy = (
            0.5 * (4 * x / tweezer.wx(z)**2) * U_peak,
            0.5 * (4 * y / tweezer.wy(z)**2) * U_peak,
            0.5 * (4 * z / tweezer.wz(z)**2) * U_peak * (1 - 2 * tweezer.ellipse(x, y, z)),
        )
        assert trap.Ftw(x, y, z) == legacy
        assert (trap.Ftwx(x, y, z), trap.Ftwy(x, y, z), trap.Ftwz(x, y, z)) == legacy
        assert tuple(tweezer.force(r, 0.0, trap.bead)) == legacy


# --------------------------------------------------------------------------------------------------
# decision 24: intra-trap couplings in MultiTrap
# --------------------------------------------------------------------------------------------------
def _misaligned_multitrap(**kwargs):
    bead = Bead(r=80*nm)
    # θ = 0: no coherent scattering into the cavity, so the mechanics are on their own
    tweezer = Tweezer(θ=0.0)
    K_tw = Trap(tweezer=tweezer, bead=bead).stiffness_tensor
    # a harmonic field as stiff as the tweezer's x axis, its principal axes rotated by 30° about z
    # and with its own x-z tilt
    K_h = np.diag([0.6, 0.2, 0.5]) * K_tw[0, 0]
    R = rotation_z(np.radians(30)) @ np.array([[np.cos(0.3), 0, -np.sin(0.3)], [0, 1, 0], [np.sin(0.3), 0, np.cos(0.3)]])
    harmonic = HarmonicPotential(R @ K_h @ R.T)
    mt = MultiTrap(
        tweezers=[tweezer], beads=[bead], Cartesian_axes_per_trap=3, gas_kwargs={'P': 1e-9*mbar},
        trap_kwargs=[{'extra_fields': [harmonic], 'Γ_fbx': 0.0, 'Γ_fby': 0.0}], photon_recoil=False, **kwargs,
    )
    return mt, bead


def _mechanical_frequencies(mt):
    λ = mt.drift_eigenvalues
    # the cavity mode decays at κ/2, the mechanics at the (tiny) gas damping
    mechanical = λ[np.abs(λ.real) < 1e-3 * np.abs(λ.imag).max()]
    return np.sort(np.abs(mechanical.imag))[::2]


@pytest.mark.parametrize('wx0, wy0, percent', [
    (0.9276, 1.0679, None), (0.67, 0.77, None), (0.8, 1.0, None), (0.8, 1.1, 9), (1.2, 0.6, 31),
])
def test_axial_frequency_of_an_elongated_focus(wx0, wy0, percent, levisim_warnings):
    """
    The curvature on the axis of a paraxial beam of the same focus, summed from its plane waves
    exp(-(qx² wx0² + qy² wy0²)/4 - i (qx² + qy²) z/2k), against the tweezer's: the factor by which the one
    Rayleigh range π wx0 wy0/λ lowers Ωz, which the constructor states above 5 %
    """
    tw = Tweezer(wx0=wx0 * μm, wy0=wy0 * μm)
    z = 0.01 * tw.zR

    def amplitude(w):
        def part(f):
            return quad(lambda q: f(q**2 * z / (2 * tw.k)) * np.exp(-(q * w)**2 / 4), 0, 12 / w, epsabs=0, epsrel=1e-12)[0]
        return complex(part(np.cos), part(np.sin)) * w / np.sqrt(np.pi)

    drop = 1 - abs(amplitude(tw.wx0) * amplitude(tw.wy0))**2
    factor = np.sqrt((1 - (tw.E_field_amplitude(0, 0, z) / tw.E0)**2) / drop)
    ρ = tw.wy0 / tw.wx0
    assert factor == pytest.approx(np.sqrt(2 / (ρ**2 + ρ**-2)), rel=2e-4)       # the next order is (z/zR)² = 1e-4
    if percent is None:
        assert factor > 0.95 and not levisim_warnings
    else:
        assert round(100 * (1 - factor)) == percent
        assert len(levisim_warnings) == 1 and f'Ωz {percent} % lower than that of a paraxial beam' in levisim_warnings[0]


def test_trap_warns_of_a_particle_beyond_the_point_dipole_limit(levisim_warnings):
    """k·r > 1 in the light of a tweezer, i.e. a sphere of the particle's volume above 169.3 nm at 1064 nm"""
    Trap(bead=Sphere(r=167 * nm))
    Trap(bead=Sphere(r=240 * nm, λ=1550 * nm), tweezer=Tweezer(λ=1550 * nm))
    Trap(bead=Spheroid(400 * nm, 100 * nm))  # 159 nm
    # no tweezer, no point dipole
    Trap(bead=Sphere(r=5 * μm), fields=[HarmonicPotential(stiffness=1e-6)])
    Trap(bead=Sphere(r=5 * μm, charge=1000), fields=[PaulTrap(V_rf=500, Ω_rf=2 * np.pi * 2e3, r0=1e-3)])
    Trap(bead=Sphere(r=5 * μm), tweezer=Tweezer(Power=0), extra_fields=[HarmonicPotential(stiffness=1e-6)])  # switched off
    # a particle that does not say how large it is
    Trap(bead=TabulatedParticle(mass=1e-17, inertia=[1e-31] * 3, polarisability=1e-32, translational_damping=np.eye(3),
                                damping_gas=Gas()))
    assert not levisim_warnings

    Trap(bead=Sphere(r=172 * nm))
    Trap(bead=Spheroid(500 * nm, 100 * nm))  # 171 nm
    assert len(levisim_warnings) == 2
    assert 'k·r = 1.02 > 1' in levisim_warnings[0] and 'k·r = 1.01 > 1' in levisim_warnings[1]


def test_validity_warnings_point_at_the_line_of_the_user():
    for build in (lambda: Trap(bead=Sphere(r=172 * nm)), lambda: Tweezer(wx0=1 * μm, wy0=1.4 * μm)):
        with pytest.warns(LevisimWarning) as record:
            build()
        assert [w.filename for w in record] == [__file__]


def test_misaligned_hybrid_trap_normal_modes_are_the_hessian_eigenvalues():
    mt, bead = _misaligned_multitrap()
    trap = mt.traps[0]
    assert all(dim.G == 0 for dim in mt.dimensions.values())
    # the full Hessian, independently from central differences of the summed static force
    h = 1e-4 * trap.tweezer.w0
    hessian = -np.array([(trap.static_force(h * e) - trap.static_force(-h * e)) / (2*h) for e in np.eye(3)]).T
    assert hessian == pytest.approx(trap.stiffness_tensor, rel=1e-6, abs=1e-6 * np.abs(hessian).max())
    Ω_modes = np.sqrt(np.sort(np.linalg.eigvalsh((hessian + hessian.T) / 2)) / bead.m)
    assert _mechanical_frequencies(mt) == pytest.approx(Ω_modes, rel=1e-6)
    # the couplings are the off-diagonal stiffness at the zero-point fluctuations
    labels = mt.labels
    zpf = {label: mt.dimensions[label].zpf for label in labels}
    for j, a in enumerate('xyz'):
        for k, b in enumerate('xyz'):
            if j != k:
                g = mt.mechanical_coupling_matrix[mt.label_to_index[f'{a}1'], mt.label_to_index[f'{b}1']]
                K_jk = trap.intra_trap_coupling_stiffness[j, k]
                assert g == pytest.approx(-K_jk * zpf[f'{a}1'] * zpf[f'{b}1'] / ħ, rel=1e-8)
    # opt-out: the axes stay uncoupled, at the diagonal frequencies
    off, _ = _misaligned_multitrap(intra_trap_couplings=False)
    assert not np.any(off.mechanical_coupling_matrix)
    assert _mechanical_frequencies(off) == pytest.approx(np.sort([trap.Ωx, trap.Ωy, trap.Ωz]), rel=1e-6)
    assert not np.allclose(_mechanical_frequencies(off), Ω_modes, rtol=1e-3)


def test_plain_tweezer_multitrap_is_unchanged_by_intra_trap_couplings():
    common = {'num_traps': 2, 'Cartesian_axes_per_trap': 3}
    on = MultiTrap(**common)
    off = MultiTrap(intra_trap_couplings=False, **common)
    assert np.array_equal(on.mechanical_coupling_matrix, off.mechanical_coupling_matrix)
    assert np.array_equal(on.drift_matrix, off.drift_matrix)


# --------------------------------------------------------------------------------------------------
# decision 34: exact (Floquet) frequencies of a hybrid Paul trap
# --------------------------------------------------------------------------------------------------
def hill_beta(a, q, N=40):
    """
    Characteristic exponent β of y'' + (a + 2q cos 2τ) y = 0 from Hill's method, independent of the
    monodromy: for a Floquet solution e^{iβτ} Σ c_n e^{2inτ}, a is the lowest eigenvalue of the
    tridiagonal matrix (β + 2n)² δ_nm - q (δ_n,m+1 + δ_n,m-1), which brentq inverts for β ∈ (0, 1)
    """
    n = np.arange(-N, N + 1)

    def lowest_a(β):
        M = np.diag((β + 2*n)**2) - q * (np.eye(2*N + 1, k=1) + np.eye(2*N + 1, k=-1))
        return np.linalg.eigvalsh(M)[0]
    return brentq(lambda β: lowest_a(β) - a, 1e-9, 1 - 1e-9, xtol=1e-14)


def _hybrid_paul_multitrap(q_axis, **kwargs):
    bead = Bead(charge=2000)
    tweezer = Tweezer(Power=4e-3)
    f_rf = 300e3
    # the ring trap about x has rf curvature -2 on x: q_x = -4 Q V/(m r0² Ω_rf²)
    V = q_axis * bead.m * (1*mm)**2 * (f_rf*Hz)**2 / (4 * bead.q)
    paul = PaulTrap.ring(V, f_rf*Hz, r0=1*mm, axis='x')
    mt = MultiTrap(
        tweezers=[tweezer], beads=[bead], trap_kwargs=[{'extra_fields': [paul], 'Γ_fbx': 0.0, 'Γ_fby': 0.0}],
        Cartesian_axes_per_trap=3, static_cavity_shifts=False, gas_kwargs={'P': 1e-9*mbar}, **kwargs,
    )
    return mt, paul, bead, tweezer


@pytest.mark.parametrize('q_axis', [0.2, 0.45])
def test_hybrid_paul_multitrap_frequencies_are_the_floquet_values(q_axis):
    mt, paul, bead, tweezer = _hybrid_paul_multitrap(q_axis)
    K_tw = np.diag(Trap(tweezer=tweezer, bead=bead).stiffness_tensor)
    a, q = paul.mathieu_parameters(bead, extra_stiffness=K_tw)
    assert abs(q[0]) == pytest.approx(q_axis, rel=1e-12, abs=0)
    trap = mt.traps[0]
    assert mt.floquet_paul_traps == {1}
    for j, axis in enumerate('xyz'):
        exact = hill_beta(a[j], q[j]) * paul.Ω_rf / 2
        Ω = mt.dimensions[f'{axis}1'].Ω
        assert Ω == pytest.approx(exact, rel=1e-8)
        assert Ω == trap.paul_trap_report()['Ω_exact'][j]
        assert mt.dimensions[f'{axis}1'].static_cavity_shift == 0.0
    # the lowest-order stiffness is below the Floquet value on x, by 0.9% at |q| = 0.2 and 4.6% at
    # |q| = 0.45 in this hybrid trap
    lowest = mt.dimensions['x1'].Ω / trap.Ωx - 1
    assert lowest == pytest.approx(0.0088 if q_axis < 0.3 else 0.046, rel=0.01)
    old, *_ = _hybrid_paul_multitrap(q_axis, paul_exact_frequencies=False)
    assert old.floquet_paul_traps == set()
    assert [old.dimensions[f'{axis}1'].Ω for axis in 'xyz'] == [trap.Ωx, trap.Ωy, trap.Ωz]


def test_hybrid_paul_multitrap_beyond_the_stability_region_raises():
    with pytest.raises(ValueError, match='outside the Mathieu stability regions'):
        _hybrid_paul_multitrap(1.2)


# --------------------------------------------------------------------------------------------------
# decision 36: directed force noise β
# --------------------------------------------------------------------------------------------------
def test_directed_noise_default_depends_on_how_the_trap_is_built():
    paul = PaulTrap.ring(10.0, 2e4 * Hz)
    particle = Sphere(r=100*nm, charge=500)
    assert Trap().β == np.sqrt(2)
    assert Trap(tweezer=Tweezer(), extra_fields=[paul], bead=Bead(charge=500)).β == np.sqrt(2)
    fields_trap = Trap(fields=[paul], particle=particle)
    assert fields_trap.β == 0.0 and fields_trap.Sdir == 0.0
    assert Trap(fields=[Tweezer()]).β == 0.0
    assert Trap(fields=[paul], particle=particle, β=np.sqrt(2)).β == np.sqrt(2)


# --------------------------------------------------------------------------------------------------
# decision 46: finite-size torque on for non-spherical particles
# --------------------------------------------------------------------------------------------------
def test_finite_size_torque_default_is_on_for_non_spherical_particles():
    assert not Trap().finite_size_torque
    assert not Trap(particle=Sphere(r=100*nm)).finite_size_torque
    assert not Trap(particle=Ellipsoid(a=60*nm, b=60*nm, c=60*nm)).finite_size_torque
    assert Trap(particle=Spheroid(a=70*nm, b=50*nm)).finite_size_torque
    assert Trap(particle=Dumbbell(r1=50*nm)).finite_size_torque
    assert not Trap(particle=Spheroid(a=70*nm, b=50*nm), finite_size_torque=False).finite_size_torque
    assert MultiTrap(num_traps=1, beads=[Spheroid(a=70*nm, b=50*nm)], Cartesian_axes_per_trap=3).traps[0].finite_size_torque


# ==========================================================================================
# Trap, dark-focus, optics, materials, and electric-field checks
# ==========================================================================================
import warnings

from levisim.core.constants import c, kB, ε0, π
from levisim.core.units import degrees, kHz, mW
from levisim.physics.dark_focus import DarkFocusTweezer
from levisim.physics.fields.electric import (
    UniformElectricField,
    mathieu_characteristic_exponent,
    mathieu_first_region_stable,
    mathieu_secular_beta,
)
from levisim.physics.fields.magnetic import EddyCurrentDamping
from levisim.physics.fields.magnetic_sources import LocalFieldExpansion
from levisim.physics.focussing_optics import FocussingOptics
from levisim.physics.material import Material
from levisim.physics.materials import FUSED_SILICA, GOLD, VATERITE
from levisim.physics.particle import axis_angle_quaternion


# --------------------------------------------------------------------------------------------------
# #136: DarkFocusTweezer quartic k_ρz, general (θ, gauss_weight), dispersion & tensor εr guard
# --------------------------------------------------------------------------------------------------
@pytest.mark.parametrize('mie_overlap', [False, True])
@pytest.mark.parametrize('phase_deg, gauss_weight', [
    (180.0, 0.50),
    (150.0, 0.50),
    (180.0, 0.35),
    (135.0, 0.65),
])
def test_dark_focus_quartic_coefficients_are_those_of_the_potential(phase_deg, gauss_weight, mie_overlap):
    df = DarkFocusTweezer(
        Power=18 * mW, λ=780 * nm, NA=0.46, n_medium=1.53,
        θ=phase_deg * degrees, gauss_weight=gauss_weight, mie_overlap=mie_overlap,
    )
    p = Sphere(r=575 * nm, material=Material('s', ρ=2200.0, permittivity=1.45**2))
    kz, krz, kr = df.quartic_coefficients(p)

    # Check exact closed-form dark-focus values of a point dipole at θ=π, gauss_weight=0.5 (k_ρz factor is 8.0, not 4.0)
    if phase_deg == 180.0 and gauss_weight == 0.50 and not mie_overlap:
        V_scale = df.potential_scale(p)
        assert kz == pytest.approx(4.0 * V_scale / df.zR**2, rel=1e-14, abs=0)
        assert krz == pytest.approx(8.0 * V_scale / (df.w0**2 * df.zR**2), rel=1e-14)
        assert kr == pytest.approx(8.0 * V_scale / df.w0**4, rel=1e-14)

    # the same coefficients of a polynomial in u = ρ²/(100 nm)² and v = z/(300 nm) through the potential itself:
    # V = V0 + (kz/2) z² - k_ρz ρ²z² + (k_ρ/4) ρ⁴ + other powers
    size_ρ, size_z = 100*nm, 300*nm
    u, v = (1 + chebyshev.chebpts1(7))/2, chebyshev.chebpts1(13)
    V = np.array([[df.potential(np.array([size_ρ*np.sqrt(a), 0.0, size_z*b]), p) for b in v] for a in u])
    powers = np.linalg.solve(np.vander(u, increasing=True), np.linalg.solve(np.vander(v, increasing=True), V.T).T)
    assert kz == pytest.approx(2*powers[0, 2]/size_z**2, rel=1e-7, abs=0)
    assert krz == pytest.approx(-powers[1, 2]/(size_ρ*size_z)**2, rel=1e-7, abs=0)
    assert kr == pytest.approx(4*powers[2, 0]/size_ρ**4, rel=1e-7, abs=0)


def test_dark_focus_evaluates_permittivity_at_beam_wavelength_and_guards_tensor():
    df = DarkFocusTweezer(Power=18 * mW, λ=780 * nm, NA=0.46, n_medium=1.53)
    p_1064 = Sphere(r=575 * nm, material=FUSED_SILICA, λ=1064 * nm)
    p_780 = Sphere(r=575 * nm, material=FUSED_SILICA, λ=780 * nm)
    assert df.refractive_index_ratio(p_1064) == pytest.approx(df.refractive_index_ratio(p_780), rel=1e-14, abs=0)
    assert df.potential_scale(p_1064) == pytest.approx(df.potential_scale(p_780), rel=1e-14, abs=0)
    # Confirm FUSED_SILICA actually differs between 780 nm and 1064 nm
    assert FUSED_SILICA.εr(780 * nm) != pytest.approx(FUSED_SILICA.εr(1064 * nm), rel=1e-4)

    # Isotropic 3×3 tensor permittivity works; anisotropic tensor raises ValueError
    iso_mat = Material('iso_tensor', ρ=2200.0, permittivity=1.45**2 * np.eye(3))
    p_iso = Sphere(r=575 * nm, material=iso_mat)
    p_scalar = Sphere(r=575 * nm, material=Material('s', ρ=2200.0, permittivity=1.45**2))
    assert df.potential_scale(p_iso) == pytest.approx(df.potential_scale(p_scalar), rel=1e-14, abs=0)

    p_aniso = Sphere(r=575 * nm, material=VATERITE)
    with pytest.raises(ValueError, match='isotropic'):
        df.potential_scale(p_aniso)


# --------------------------------------------------------------------------------------------------
# #137: Trap.T_eff & Trap.theory FDT with EddyCurrentDamping / PaulTrap; finite_size_torque scope
# --------------------------------------------------------------------------------------------------
def test_trap_t_eff_and_theory_satisfy_fdt_with_eddy_current_and_paul_noise():
    mat = Material('conductor', ρ=2260.0, permittivity=2.1, χ_m=-4.5e-4, conductivity=2.5e5)
    grad = LocalFieldExpansion(gradient=np.diag([100.0, 100.0, -200.0]))
    eddy = EddyCurrentDamping(grad, temperature=300.0)
    particle = Sphere(r=50 * μm, material=mat)
    trap = Trap(particle=particle, gas=Gas(P=1e-9 * mbar, T=300.0), fields=[Tweezer(), eddy])

    for axis in 'xyz':
        assert trap.T_eff[axis] == pytest.approx(300.0, rel=1e-12)

    # Two-bath weighted FDT when conductor temperature != gas temperature
    eddy_cold = EddyCurrentDamping(grad, temperature=4.0)
    trap_cold = Trap(particle=particle, gas=Gas(P=1e-5 * mbar, T=300.0), fields=[Tweezer(), eddy_cold])
    Γ_eddy = eddy_cold.damping_rates(particle)
    for i, axis in enumerate('xyz'):
        expected_T = (300.0 * trap_cold.Γth + 4.0 * Γ_eddy[i]) / (trap_cold.Γth + Γ_eddy[i])
        assert trap_cold.T_eff[axis] == pytest.approx(expected_T, rel=1e-12)

    # Trap.theory includes per-axis EddyCurrentDamping force noise and satisfies equipartition
    theory = trap.theory
    S_eddy = np.diag(eddy.noise(particle))
    assert theory.Sffx == pytest.approx(2.0 * (trap.Sth_j['x'] + S_eddy[0]), rel=1e-12, abs=0)
    assert theory.Sffz == pytest.approx(2.0 * (trap.Sth_j['z'] + S_eddy[2]), rel=1e-12, abs=0)
    # Integrated one-sided PSD ∫_0^∞ S_jj(f) df = Sff_j / (4 m² Γ_j Ω_j²) = kB T_eff / (m Ω_j²)
    for axis, Sff, Γ, Ω in (
        ('x', theory.Sffx, trap.Γx, trap.Ωx),
        ('z', theory.Sffz, trap.Γz, trap.Ωz),
    ):
        var_from_theory = Sff / (4.0 * particle.m**2 * Γ * Ω**2)
        assert var_from_theory == pytest.approx(kB * trap.T_eff[axis] / (particle.m * Ω**2), rel=1e-12, abs=0)
    theory.one_sided = False
    assert theory.Sffz == pytest.approx(trap.Sth_j['z'] + S_eddy[2], rel=1e-12, abs=0)

    # PaulTrap electrode noise enters T_eff and theory iff noise_in_simulation=True
    p_chg = Sphere(r=100 * nm, charge=500)
    paul_noisy = PaulTrap.ring(
        200.0, 20 * kHz, r0=1 * mm, voltage_noise_psd=(1e-6)**2, noise_distances=1 * mm,
        noise_in_simulation=True,
    )
    trap_paul = Trap(fields=[paul_noisy], particle=p_chg, gas=Gas(P=1e-7 * mbar, T=300.0))
    S_paul = np.diag(paul_noisy.noise(p_chg))
    assert trap_paul.T_eff['x'] == pytest.approx(
        (trap_paul.Sth_j['x'] + S_paul[0]) / (2.0 * p_chg.m * kB * trap_paul.Γx), rel=1e-12,
    )
    assert trap_paul.T_eff['x'] > 300.0
    assert trap_paul.theory.Sffx == pytest.approx(2.0 * (trap_paul.Sth_j['x'] + S_paul[0]), rel=1e-12, abs=0)

    paul_quiet = PaulTrap.ring(
        200.0, 20 * kHz, r0=1 * mm, voltage_noise_psd=(1e-6)**2, noise_distances=1 * mm,
        noise_in_simulation=False,
    )
    trap_quiet = Trap(fields=[paul_quiet], particle=p_chg, gas=Gas(P=1e-7 * mbar, T=300.0))
    assert trap_quiet.T_eff['x'] == pytest.approx(300.0, rel=1e-12)


def test_finite_size_torque_restricted_to_optical_gradient_elements():
    q_tilt = axis_angle_quaternion('x', 0.4)
    sph = Spheroid(75 * nm, 150 * nm, charge=100, orientation=q_tilt)
    paul = PaulTrap.linear(150.0, 20 * kHz, r0=1 * mm, U_endcap=5.0)

    trap_paul = Trap(fields=[paul], particle=sph, gas=Gas(P=1e-6 * mbar))
    assert trap_paul.finite_size_torque is False
    np.testing.assert_array_equal(trap_paul.static_torque, np.zeros(3))
    np.testing.assert_array_equal(trap_paul.torque_stiffness_tensor, np.zeros((3, 3)))

    # Even if explicitly opted in on a pure Paul trap, whose field acts on the charge and not on the
    # volume, there is no such torque, and the trap says so
    with pytest.warns(LevisimWarning, match='finite_size_torque=True.* has no effect.*PaulTrap'):
        trap_paul_forced = Trap(fields=[paul], particle=sph, gas=Gas(P=1e-6 * mbar), finite_size_torque=True)
    np.testing.assert_array_equal(trap_paul_forced.static_torque, np.zeros(3))
    np.testing.assert_array_equal(trap_paul_forced.torque_stiffness_tensor, np.zeros((3, 3)))

    # Hybrid Tweezer + PaulTrap: finite_size_torque uses only the optical stiffness
    tw = Tweezer()
    trap_opt = Trap(fields=[tw], particle=sph, gas=Gas(P=1e-6 * mbar))
    trap_hyb = Trap(fields=[tw, paul], particle=sph, gas=Gas(P=1e-6 * mbar))
    assert trap_hyb.finite_size_torque is True
    np.testing.assert_allclose(trap_hyb.finite_size_tensors[0], trap_opt.finite_size_tensors[0], rtol=1e-14)

    # DarkFocusTweezer + non-spherical particle with radius: optical gradient element enables finite_size_torque
    dft = DarkFocusTweezer()
    sph_df = Spheroid(575 * nm, 400 * nm, material=Material('s', ρ=2200.0, permittivity=1.45**2))
    sph_df.r = sph_df.equivalent_radius
    trap_df = Trap(fields=[dft], particle=sph_df)
    assert trap_df.finite_size_torque is True


# --------------------------------------------------------------------------------------------------
# #148: z_eq_exact closed-form quadratic, empty fields equilibrium, Gas(P=0, T=0)
# --------------------------------------------------------------------------------------------------
def test_z_eq_exact_closed_form_near_escape_and_untrapped():
    # Near escape limit where both roots lie in (0, zR) and old [0, zR] brentq falsely raised
    tw = Tweezer(wx0=0.45 * μm, wy0=0.45 * μm)
    trap_near = Trap(tweezer=tw, bead=Bead(r=170 * nm))
    z_eq = trap_near.z_eq_exact
    assert z_eq / tw.zR == pytest.approx(0.7513, abs=1e-4)
    residual = trap_near.Ftwz(0.0, 0.0, z_eq) + trap_near.F_scattering(0.0, 0.0, z_eq)
    assert abs(residual) < 1e-13 * trap_near.F_scattering(0.0, 0.0, 0.0)

    # Past blowout (discriminant < 0): clean ValueError mentioning untrapped
    trap_escaped = Trap(tweezer=tw, bead=Bead(r=250 * nm))
    with pytest.raises(ValueError, match='untrapped'):
        _ = trap_escaped.z_eq_exact

    # Repulsive Re(α_eff) <= 0: untrapped
    rep_mat = Material('rep', ρ=2000.0, permittivity=0.5)
    trap_rep = Trap(tweezer=tw, bead=Sphere(r=50 * nm, material=rep_mat))
    with pytest.raises(ValueError, match='untrapped'):
        _ = trap_rep.z_eq_exact


def test_empty_fields_find_equilibrium_and_zero_gas_pressure_temperature():
    trap_empty = Trap(fields=[], linearisation_point='equilibrium')
    np.testing.assert_allclose(trap_empty.linearisation_point, np.zeros(3), atol=1e-15)

    # Gas(P=0, T=0) must return Γth == 0.0, not NaN
    vac_zero = Gas(P=0.0, T=0.0)
    trap_sphere = Trap(gas=vac_zero)
    assert trap_sphere.Γth == 0.0
    assert trap_sphere.Γth_2 == 0.0
    assert trap_sphere.Γth_3 == 0.0
    assert trap_sphere.Γth_j == {'x': 0.0, 'y': 0.0, 'z': 0.0}

    trap_spheroid = Trap(particle=Spheroid(150 * nm, 50 * nm), gas=vac_zero)
    assert trap_spheroid.Γth == 0.0
    assert trap_spheroid.Γth_j == {'x': 0.0, 'y': 0.0, 'z': 0.0}

    with pytest.raises(ValueError, match='temperature'):
        _ = Trap(gas=Gas(P=1e-3 * mbar, T=0.0)).Γth


def test_trap_and_tweezer_docstrings_and_units():
    trap = Trap()
    assert 'Fx_SQL =' in trap.info_str and 'N/√Hz' in trap.info_str
    assert '[N/√Hz]' in Trap.Fj_SQL.fget.__doc__
    assert '|α_eff|' in Trap.photon_recoil_heating_rates.fget.__doc__
    assert 'Re(α_eff)' not in Trap.photon_recoil_heating_rates.fget.__doc__
    assert '|α_eff|' in Tweezer.noise.__doc__
    assert 'Re α_eff' not in Tweezer.noise.__doc__
    assert 'Phys. Rev. Research 3, 023071 (2021)' in Trap.z_eq.fget.__doc__
    assert 'arXiv:2012.15822' not in Trap.z_eq.fget.__doc__


# --------------------------------------------------------------------------------------------------
# #138: TabulatedParticle, spherical Ellipsoid/Spheroid, FocussingOptics, GOLD conductivity
# --------------------------------------------------------------------------------------------------
def test_tabulated_particle_dispersion_and_dipole_moment():
    tp_table = TabulatedParticle(
        mass=3.9e-18,
        inertia=np.eye(3) * 1e-32,
        polarisability={'λ': [1064 * nm, 1550 * nm], 'α': [1e-33 * np.eye(3), 2e-33 * np.eye(3)]},
        λ=1064 * nm,
        dipole_moment=[1e-29, 0.0, 0.0],
    )
    k_1550 = 2 * π / (1550 * nm)
    α_eff = tp_table.effective_polarisability_along(np.array([0.0, 1.0, 0.0]), k_1550)
    expected = 2e-33 / (1.0 - 1j * (k_1550**3 / (6 * π * ε0)) * 2e-33)
    assert α_eff == pytest.approx(expected, rel=1e-14, abs=0.0)
    np.testing.assert_allclose(tp_table.dipole_moment, [1e-29, 0.0, 0.0])

    # Round-trip through to_dict and from_particle preserves dipole_moment
    rebuilt = TabulatedParticle(**tp_table.to_dict())
    np.testing.assert_allclose(rebuilt.dipole_moment, [1e-29, 0.0, 0.0])
    from_sph = TabulatedParticle.from_particle(Sphere(r=60 * nm, dipole_moment=[0.0, 2e-29, 0.0]))
    np.testing.assert_allclose(from_sph.dipole_moment, [0.0, 2e-29, 0.0])

    # Callable polarisability also resolves wavelength from k
    tp_fn = TabulatedParticle(
        mass=3.9e-18,
        inertia=np.eye(3) * 1e-32,
        polarisability=lambda lam: (1e-33 * (lam / (1064 * nm))) * np.eye(3),
        λ=1064 * nm,
    )
    α_fn = tp_fn.effective_polarisability_along(np.array([0.0, 1.0, 0.0]), k_1550)
    α0_1550 = 1e-33 * (1550 / 1064)
    expected_fn = α0_1550 / (1.0 - 1j * (k_1550**3 / (6 * π * ε0)) * α0_1550)
    assert α_fn == pytest.approx(expected_fn, rel=1e-14, abs=0.0)


def test_spherical_ellipsoid_and_spheroid_match_sphere_dispersion():
    k_633 = 2 * π / (633 * nm)
    e_y = np.array([0.0, 1.0, 0.0])
    sph = Sphere(r=50 * nm, material=GOLD, λ=1064 * nm)
    ell = Ellipsoid(50 * nm, 50 * nm, 50 * nm, material=GOLD, λ=1064 * nm)
    sphd = Spheroid(50 * nm, 50 * nm, material=GOLD, λ=1064 * nm)

    α_sph = sph.effective_polarisability_along(e_y, k_633)
    assert ell.effective_polarisability_along(e_y, k_633) == pytest.approx(α_sph, rel=1e-14, abs=0.0)
    assert sphd.effective_polarisability_along(e_y, k_633) == pytest.approx(α_sph, rel=1e-14, abs=0.0)


def test_focussing_optics_x_polarisation_dispersion_and_medium_index():
    # x-polarised beam must read x-axis polarisability, not y-axis particle.α
    fo_vac = FocussingOptics(n=1.0, λ=1064 * nm)
    ell = Ellipsoid(40 * nm, 80 * nm, 120 * nm)
    α_x = ell.effective_polarisability_along(np.array([1.0, 0.0, 0.0]), fo_vac.k)
    α_y = ell.effective_polarisability_along(np.array([0.0, 1.0, 0.0]), fo_vac.k)
    assert α_x != pytest.approx(α_y, rel=0.05, abs=0.0)
    assert fo_vac._resolve_polarisability(particle=ell) == pytest.approx(α_x, rel=1e-14, abs=0.0)

    # Dispersion: GOLD sphere at λ_particle=1064 nm evaluated by 633 nm optics
    fo_633 = FocussingOptics(n=1.0, λ=633 * nm)
    gold_1064 = Sphere(r=50 * nm, material=GOLD, λ=1064 * nm)
    gold_633 = Sphere(r=50 * nm, material=GOLD, λ=633 * nm)
    assert fo_633._resolve_polarisability(particle=gold_1064) == pytest.approx(
        fo_633._resolve_polarisability(particle=gold_633), rel=1e-14, abs=0.0,
    )

    # Medium refractive index n = 1.33: Fresnel number, radiative reaction, and F_scattering
    fo_med = FocussingOptics(n=1.33, NA=0.77, λ=1064 * nm)
    assert fo_med.Fresnel_number == pytest.approx(
        fo_med.aperture_radius**2 / (fo_med.focal_length * (fo_med.λ / fo_med.n)), rel=1e-14,
    )
    bead = Bead(r=50 * nm)
    α_med = fo_med._resolve_polarisability(particle=bead)
    α0_med = 3 * bead.V * ε0 * fo_med.εr * (bead.εr - fo_med.εr) / (bead.εr + 2 * fo_med.εr)
    expected_α_med = α0_med / (1.0 - 1j * (fo_med.k**3 / (6 * π * ε0 * fo_med.εr)) * α0_med)
    assert α_med == pytest.approx(expected_α_med, rel=1e-14, abs=0.0)
    # Optical theorem in medium ε_r: σ_ext = k Im(α)/(ε0 ε_r) == σ_sca = k⁴ |α|²/(6π ε0² ε_r²)
    σ_ext = fo_med.k * np.imag(α_med) / (ε0 * fo_med.εr)
    σ_sca = fo_med.k**4 * abs(α_med)**2 / (6 * π * ε0**2 * fo_med.εr**2)
    assert σ_ext == pytest.approx(σ_sca, rel=1e-14, abs=0)
    # At the focus F_scattering = ½ Im(α_med) Im(E*·∂_z E), the momentum n ħk⟨cosθ⟩ of each photon taken out of the beam
    a0, a1 = (quad(lambda θ: fo_med._fw(θ) * np.sqrt(np.cos(θ)) * np.sin(θ) * (1 + np.cos(θ)) * np.cos(θ)**m, 0, fo_med.θ_max)[0]
              for m in (0, 1))
    S_z = fo_med.S_focus(0, 0, 0)[2]
    assert fo_med.F_scattering(0, 0, 0, particle=bead)[2] == pytest.approx(fo_med.n * σ_ext * S_z / c * a1/a0, rel=1e-9, abs=0)


def test_gold_has_dc_conductivity_for_eddy_current_damping():
    assert GOLD.conductivity == pytest.approx(4.52e7, rel=1e-6)
    eddy = EddyCurrentDamping(LocalFieldExpansion(gradient=np.diag([100.0, 100.0, -200.0])))
    rates = eddy.damping_rates(Sphere(r=50 * μm, material=GOLD))
    assert np.all(rates > 0) and rates[2] == pytest.approx(4.0 * rates[0], rel=1e-14, abs=0)


# --------------------------------------------------------------------------------------------------
# #151: Mathieu pure DC axis (q == 0, a > 0) & UniformElectricField optical-vs-DC warning
# --------------------------------------------------------------------------------------------------
def test_mathieu_pure_dc_axis_q_zero_for_arbitrary_positive_a():
    for a in (0.25, 1.0, 2.0, 4.0, 6.2533, 50.0):
        assert mathieu_first_region_stable(a, 0.0) is True
        assert mathieu_characteristic_exponent(a, 0.0) == pytest.approx(np.sqrt(a), rel=1e-14, abs=0)
        for order in ('lowest', 'next', 'exact'):
            assert mathieu_secular_beta(a, 0.0, order) == pytest.approx(np.sqrt(a), rel=1e-14, abs=0)

    for a in (0.0, -0.5):
        assert mathieu_first_region_stable(a, 0.0) is False
        assert np.isnan(mathieu_characteristic_exponent(a, 0.0))

    # Hybrid linear Paul trap with strong optical axial stiffness (a_z > 1, q_z = 0)
    p = Sphere(r=100 * nm, charge=500)
    f_rf = 20e3
    Ω_rf = f_rf * Hz
    V_rf = 0.2 * p.m * (1 * mm)**2 * Ω_rf**2 / (2 * p.q)
    paul = PaulTrap.linear(V_rf, Ω_rf, r0=1 * mm, U_endcap=1.0)
    K_opt = np.diag([0.0, 0.0, p.m * (25e3 * Hz)**2])
    rep = paul.report(p, extra_stiffness=K_opt)
    assert rep['q'][2] == 0.0 and rep['a'][2] > 6.0
    assert rep['stable_axes'] == (True, True, True)
    assert rep['stable'] is True
    assert rep['Ω_exact'][2] == pytest.approx(np.sqrt(rep['a'][2]) * Ω_rf / 2, rel=1e-12)


def test_uniform_electric_field_warns_once_on_optical_permittivity():
    field = UniformElectricField((1e4, 0.0, 0.0))
    sph = Spheroid(150 * nm, 50 * nm, charge=0)

    with pytest.warns(LevisimWarning, match='optical permittivity'):
        _ = field.torque((0.0, 0.0, 0.0), 0.0, sph)

    # Second call on the same instance does not re-warn
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter('always')
        _ = field.torque((0.0, 0.0, 0.0), 0.0, sph)
    assert not caught

    # Isotropic sphere does not warn; opt-out flag suppresses warning
    field_iso = UniformElectricField((1e4, 0.0, 0.0))
    with warnings.catch_warnings(record=True) as caught_iso:
        warnings.simplefilter('always')
        _ = field_iso.force((0.0, 0.0, 0.0), 0.0, Sphere(r=100 * nm, charge=10))
    assert not caught_iso

    field_quiet = UniformElectricField((1e4, 0.0, 0.0), warn_optical_permittivity=False)
    with warnings.catch_warnings(record=True) as caught_quiet:
        warnings.simplefilter('always')
        _ = field_quiet.torque((0.0, 0.0, 0.0), 0.0, sph)
    assert not caught_quiet


def test_repulsive_tweezer_potential_has_zero_depth_and_escape_velocity():
    """For repulsive potentials (Re α_eff < 0), Trap.U_depth, v_escape, and p_escape are 0.0."""
    low_n = Sphere(r=50 * nm, material=Material('low_index', ρ=1000.0, permittivity=0.5))
    tr = Trap(tweezer=Tweezer(), particle=low_n)
    assert tr.α_eff.real < 0
    assert tr.Utw(0, 0, 0) > 0
    assert tr.U_depth == 0.0
    assert tr.v_escape == 0.0
    assert tr.p_escape == 0.0


def test_torque_stiffness_tensor_consistent_across_elements_at_equilibrium():
    """All elements use K_ij = -∂τ_i/∂θ_j so multi-element conservative equilibria are symmetric with zero modes."""
    from scipy.optimize import minimize

    from levisim.physics import rotation as rot
    from levisim.physics.fields.superconducting import MeissnerImagePlane
    from levisim.physics.materials import NDFEB
    from levisim.physics.particle import quaternion_to_rotation_matrix

    mat = NDFEB.replace(permittivity=2.0)
    sp = Sphere(r=50 * μm, material=mat, dipole_moment=[0.0, 0.0, 1e-16])
    mip = MeissnerImagePlane(surface_point=(0, 0, 0), normal=(1, 0, 0))
    r0 = np.array([1 * mm, 0.0, 0.0])
    tau_scale = np.linalg.norm(mip.torque(r0, 0.0, sp, orientation=rot.quaternion_from_rotation_vector([0, 0.5, 0])))
    E_mag = tau_scale / 1e-16
    uef = UniformElectricField([E_mag * 0.7, E_mag * 0.5, E_mag * 0.5], warn_optical_permittivity=False)
    trap = Trap(fields=[mip, uef], particle=sp, linearisation_point=r0)

    sol = minimize(
        lambda θ: (
            mip.potential(r0, sp, rot.quaternion_from_rotation_vector(θ))
            + uef.potential(r0, sp, rot.quaternion_from_rotation_vector(θ))
        ) / tau_scale,
        [0.2, 0.4, -0.3], method='BFGS', options={'gtol': 1e-13},
    )
    sp.orientation = rot.quaternion_from_rotation_vector(sol.x)
    K_trap = trap.torque_stiffness_tensor

    # Central-difference -∂(τ_1 + τ_2)/∂θ at equilibrium
    q0 = sp.orientation
    h = 1e-6
    K_fd = np.zeros((3, 3))
    for j, ej in enumerate(np.eye(3)):
        qp = rot.quaternion_multiply(rot.quaternion_from_rotation_vector(h * ej), q0)
        qm = rot.quaternion_multiply(rot.quaternion_from_rotation_vector(-h * ej), q0)
        τp = mip.torque(r0, 0.0, sp, orientation=qp) + uef.torque(r0, 0.0, sp, orientation=qp)
        τm = mip.torque(r0, 0.0, sp, orientation=qm) + uef.torque(r0, 0.0, sp, orientation=qm)
        K_fd[:, j] = -(τp - τm) / (2 * h)

    assert np.linalg.norm(K_trap - K_trap.T) / np.linalg.norm(K_trap) < 1e-7
    np.testing.assert_allclose(K_trap, K_fd, rtol=1e-6, atol=1e-7 * np.linalg.norm(K_fd))
    eigvals = np.sort(np.real(np.linalg.eigvals(K_trap)))
    assert abs(eigvals[0]) < 1e-7 * eigvals[-1]

    # finite_size_torque_stiffness also matches -∂τ/∂θ at a tilted non-equilibrium orientation
    ell = Ellipsoid(176 * nm, 175.3 * nm, 174.5 * nm)
    S_body = rot.second_moment_tensor(ell.inertia_tensor) / ell.m
    k_mat = ell.m * np.diag([65.0, 73.5, 205.0])**2 * (2 * π * 1e3)**2
    R0 = quaternion_to_rotation_matrix(rot.quaternion_from_rotation_vector([0.2, -0.3, 0.1]))
    S0 = R0 @ S_body @ R0.T
    K_fs = rot.finite_size_torque_stiffness(k_mat, S0)
    K_fs_fd = np.zeros((3, 3))
    for j, ej in enumerate(np.eye(3)):
        Rp = quaternion_to_rotation_matrix(rot.quaternion_from_rotation_vector(h * ej))
        Rm = quaternion_to_rotation_matrix(rot.quaternion_from_rotation_vector(-h * ej))
        τp = rot.finite_size_torque(k_mat, Rp @ S0 @ Rp.T)
        τm = rot.finite_size_torque(k_mat, Rm @ S0 @ Rm.T)
        K_fs_fd[:, j] = -(τp - τm) / (2 * h)
    np.testing.assert_allclose(K_fs, K_fs_fd, rtol=1e-6, atol=1e-7 * np.abs(K_fs_fd).max())
