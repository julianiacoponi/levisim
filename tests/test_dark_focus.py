"""Unit tests for ``levisim.physics.DarkFocusTweezer`` (Almeida et al., PRL 2023)."""

from pathlib import Path

import numpy as np
import pytest
from numpy.testing import assert_allclose
from scipy.optimize import root
from scipy.special import j0

import levisim
from levisim.core.constants import c, kB, π
from levisim.core.units import degrees, mW, nm
from levisim.core.warnings import LevisimWarning
from levisim.physics import Bead, DarkFocusTweezer, Dumbbell, Ellipsoid, ForceElement, Rod, Sphere, Spheroid, Trap
from levisim.physics.materials import GOLD

kT = kB * 300.0


def silica(R):
    """A silica sphere of radius R [nm] with the index of Almeida et al."""
    return Bead(r=R * nm, λ=780 * nm, εr=1.45 ** 2)


# A point dipole whose energy scale is 446.3 k_BT at 300 K: the potential for which the reference values of the escape barrier and
# of the thermal distribution below were calculated
def point_dipole(times=1.0, **settings):
    return DarkFocusTweezer(Power=3.9493 * mW * times, mie_overlap=False, **settings), silica(575)


def test_dark_focus_exported_at_top_level():
    assert levisim.DarkFocusTweezer is DarkFocusTweezer
    dft, _ = DarkFocusTweezer.almeida2023_preset()
    assert isinstance(dft, ForceElement)
    assert dft.is_conservative is True


@pytest.mark.parametrize('phase_deg', [180.0, 150.0, 90.0])
@pytest.mark.parametrize(
    'r',
    [
        np.array([1.2e-7, -0.8e-7, 2.5e-7]),
        np.array([3.5e-7, 2.1e-7, -6.0e-7]),
        np.array([0.0, 0.0, 4.0e-7]),
        np.array([2.5e-7, 0.0, 0.0]),
    ],
)
def test_analytical_force_matches_negative_gradient_of_potential(phase_deg, r):
    """Exact analytical F = -∇V matches central finite differences of potential(r, bead)."""
    dft = DarkFocusTweezer(Power=18 * mW, λ=780 * nm, NA=0.46, n_medium=1.53, θ=phase_deg * degrees)
    bead = Bead(r=575 * nm, λ=780 * nm, εr=1.45 ** 2)

    F_ana = dft.force(r, 0.0, bead)
    h = 1e-10
    F_fd = np.zeros(3)
    for i in range(3):
        dr = np.zeros(3)
        dr[i] = h
        F_fd[i] = -(dft.potential(r + dr, bead) - dft.potential(r - dr, bead)) / (2.0 * h)

    assert np.allclose(F_ana, F_fd, rtol=1e-6, atol=1e-22)


@pytest.mark.parametrize('mie_overlap', [True, False])
def test_stiffness_is_the_derivative_of_the_force(mie_overlap):
    """K = -∂F/∂r at a point off every axis and at the focus, analytic against central differences"""
    dft = DarkFocusTweezer(θ=150 * degrees, gauss_weight=0.45, mie_overlap=mie_overlap)
    bead, h = silica(400), 1e-10
    for r in (np.array([1.3e-7, -0.9e-7, 2.2e-7]), np.zeros(3)):
        steps = h * np.eye(3)
        K = np.array([-(dft.force(r + step, 0.0, bead) - dft.force(r - step, 0.0, bead)) / (2 * h) for step in steps]).T
        assert_allclose(dft.stiffness(r, bead), K, rtol=1e-6, atol=1e-6 * abs(K).max())


def test_point_dipole_has_no_radial_stiffness_at_the_dark_focus():
    """V ~ ρ⁴ there: the stiffness is 0, not the secant over the step of a finite difference"""
    dft = DarkFocusTweezer(mie_overlap=False)
    K = dft.stiffness(None, silica(575))
    assert K[0, 0] == K[1, 1] == 0.0
    assert_allclose(K[2, 2], 4 * dft.potential_scale(silica(575)) / dft.zR ** 2, rtol=1e-12)
    assert Trap(fields=[dft], bead=silica(575)).Ωx == 0.0


def test_dark_focus_beam_geometry_and_bottle_peaks():
    dft, bead = DarkFocusTweezer.almeida2023_preset()
    # Dark focus at the origin, for the light and for a point dipole
    assert dft.normalized_intensity(0.0, 0.0) == 0.0
    assert DarkFocusTweezer(mie_overlap=False).potential([0.0, 0.0, 0.0], bead) == 0.0

    # Radial intensity peak at rho = w0 with value 2 e^-2
    assert dft.normalized_intensity(dft.w0, 0.0) == pytest.approx(2.0 * np.exp(-2.0), rel=1e-12, abs=0)
    # Axial intensity peaks at z = +/- zR with value 0.5
    assert dft.normalized_intensity(0.0, dft.zR) == pytest.approx(0.5, rel=1e-12, abs=0)
    assert dft.normalized_intensity(0.0, -dft.zR) == pytest.approx(0.5, rel=1e-12, abs=0)

    # Pure Gaussian (gauss_weight=1) has normalized peak 1 at origin
    gauss = DarkFocusTweezer(gauss_weight=1.0)
    assert gauss.normalized_intensity(0.0, 0.0) == pytest.approx(1.0, rel=1e-12, abs=0)

    # Pure LG01 (gauss_weight=0) has bright central peak 1 at origin
    lg01 = DarkFocusTweezer(gauss_weight=0.0)
    assert lg01.normalized_intensity(0.0, 0.0) == pytest.approx(1.0, rel=1e-12, abs=0)


def test_dark_focus_is_the_propagated_superposition_of_its_two_modes():
    """
    Paraxial propagation of LG00 + e^{iθ} LG01 from the waist, e^{i(kz - ωt)}. For θ ≠ π the dark core lies at
    z = -zR tan((π - θ)/2): the sign of the Gouy phase, which cancels at θ = π
    """
    focus = DarkFocusTweezer(Power=18*mW, λ=780*nm, NA=0.46, n_medium=1.53, θ=2.4, gauss_weight=0.5)
    w0, k = 780*nm / (π * 0.46), 2 * π * 1.53 / (780*nm)
    zR = k * w0**2 / 2
    x, w = np.polynomial.legendre.leggauss(160)
    r, wr, q, wq = (x + 1) * 3.5 * w0, w * 3.5 * w0, (x + 1) * 7 / w0, w * 7 / w0
    field = np.sqrt(2 * 18*mW / (π * w0**2)) * np.exp(-(r / w0)**2) * np.sqrt(0.5) * (1 + np.exp(2.4j) * (1 - 2 * (r / w0)**2))
    spectrum = j0(np.outer(q, r)) @ (field * r * wr)
    for ρ, z in ((0.0, -0.5), (0.0, 0.5), (0.6, -0.4), (0.6, 0.9)):
        E = np.sum(spectrum * np.exp(-0.5j * q**2 * z * zR / k) * j0(q * ρ * w0) * q * wq)
        assert_allclose(focus.intensity(ρ * w0, z * zR), abs(E)**2, rtol=1e-9)
    core = -zR * np.tan((π - 2.4) / 2)
    assert focus.intensity(0.0, core) < 1e-20 * focus.I0 < focus.intensity(0.0, -core)


# --------------------------------------------------------------------------------------------------
# The sphere feels the light averaged over its volume
# --------------------------------------------------------------------------------------------------
@pytest.mark.parametrize('NA, R', [(0.46, 150), (0.46, 575), (0.46, 900), (0.80, 575)])
def test_potential_is_the_intensity_averaged_over_the_sphere(NA, R):
    """Against the average in spherical coordinates about the centre of the sphere, at points off the axis"""
    dft, bead = DarkFocusTweezer(NA=NA, θ=2.5, gauss_weight=0.4), silica(R)
    x, w = np.polynomial.legendre.leggauss(40)
    r, u, φ = np.meshgrid((1 + x) / 2 * R * nm, x, 2 * π * np.arange(48) / 48, indexing='ij')
    weight = 3 * ((1 + x) / 2)**2 * w / 2
    weight = weight[:, None, None] * (w / 2)[None, :, None] / 48           # volume elements over the volume
    across, along = r * np.sqrt(1 - u**2), r * u
    m2 = (1.45 / 1.53)**2
    scale = -2 * π * 1.53 * (R * nm)**3 / c * (m2 - 1) / (m2 + 2) * 2 * 18*mW / (π * dft.w0**2)
    for ρ, z in ((0.3, -0.4), (0.8, 0.2), (1.2, 0.9)):
        ρ, z = ρ * dft.w0, z * dft.zR
        light = dft.normalized_intensity(np.hypot(ρ + across * np.cos(φ), across * np.sin(φ)), z + along)
        mean = np.sum(weight * light)
        assert_allclose(dft.mean_intensity(ρ, z, bead), mean, rtol=1e-3)
        assert_allclose(dft.potential([0.6 * ρ, 0.8 * ρ, z], bead), scale * mean, rtol=1e-3)


# The radial wall [k_BT at 300 K] in the focal plane and the stiffness at the focus [N/m], along and across the polarisation, from the
# exact force on the sphere: angular spectrum of the two modes (18 mW, 780 nm, NA 0.46), Mie amplitudes of a sphere of index 1.45 in a
# medium of 1.53 for every plane wave of it, momentum of the far field
EXACT_WALLS = {100: (2.49, 2.75), 200: (17.16, 18.82), 275: (36.75, 40.04), 350: (56.7, 61.6), 450: (64.1, 70.0), 575: (16.8, 21.7)}
EXACT_STIFFNESS = {300: (2.885e-6, 3.051e-6), 575: (2.565e-6, 3.251e-6)}


@pytest.mark.parametrize('R', EXACT_WALLS)
def test_radial_wall_agrees_with_lorenz_mie_theory_within_15_percent(R):
    dft, bead = DarkFocusTweezer.almeida2023_preset()
    light = dft.mean_intensity(np.linspace(0, 1.5, 151) * dft.w0, 0.0, silica(R))
    wall = dft.potential_scale(silica(R)) * (light.max() - light[0]) / kT
    assert_allclose(wall, np.mean(EXACT_WALLS[R]), rtol=0.15)
    if R in EXACT_STIFFNESS:
        assert_allclose(dft.stiffness(None, silica(R))[0, 0], np.mean(EXACT_STIFFNESS[R]), rtol=0.15)


@pytest.mark.parametrize('R', [650, 750, 900])
def test_large_spheres_have_no_wall_and_are_not_trapped(R):
    """The exact force pushes these spheres outwards everywhere in the focal plane"""
    dft, _ = DarkFocusTweezer.almeida2023_preset()
    for ρ in (0.2, 0.6, 1.0):
        assert dft.force([ρ * dft.w0, 0.0, 0.0], 0.0, silica(R))[0] > 0.0
    report = dft.analyze(silica(R))
    assert report['trapped'] is False and report['trap_depth_kT'] == 0.0
    assert report['status'] == 'NO WALL (SPHERE TOO LARGE FOR THE BOTTLE)'


def test_sphere_much_smaller_than_the_waist_has_the_harmonic_term_of_its_size():
    """⟨ρ⁴⟩ over the sphere = ρ⁴ + 1.6 R²ρ² + const, so that V = 2 V_scale ρ⁴/w0⁴ becomes harmonic with k = 6.4 V_scale R²/w0⁴"""
    dft, bead = DarkFocusTweezer(NA=0.05), silica(150)
    expected = 6.4 * dft.potential_scale(bead) * (150 * nm)**2 / dft.w0**4
    assert_allclose(dft.stiffness(None, bead)[0, 0], expected, rtol=5e-3)


def test_quartic_expansion_and_rayleigh_limit():
    # In the Rayleigh limit (mie_overlap=False), potential matches Eq. (1) and Eq. (2)
    dft = DarkFocusTweezer(Power=18 * mW, λ=780 * nm, NA=0.46, n_medium=1.53, mie_overlap=False)
    small_bead = Bead(r=30 * nm, λ=780 * nm, εr=1.45 ** 2)

    m = 1.45 / 1.53
    alpha = (m ** 2 - 1.0) / (m ** 2 + 2.0)
    rho = 1e-8
    z = 2e-8
    V_eq1 = -(2.0 * π * dft.n_medium * (30 * nm) ** 3 / c) * alpha * dft.intensity(rho, z)
    assert dft.potential([rho, 0.0, z], small_bead) == pytest.approx(V_eq1, rel=1e-12, abs=0)

    kz, krz, kr = dft.quartic_coefficients(small_bead)
    V_eq2 = 0.5 * kz * z ** 2 - krz * (rho ** 2) * (z ** 2) + 0.25 * kr * rho ** 4
    assert dft.potential([rho, 0.0, z], small_bead) == pytest.approx(V_eq2, rel=1e-3, abs=0)


def test_dark_focus_works_inside_trap():
    """DarkFocusTweezer integrates as a ForceElement inside Trap."""
    dft, bead = DarkFocusTweezer.almeida2023_preset()
    trap = Trap(fields=[dft], bead=bead)

    # Restoring force at small axial displacement z > 0 points in -z
    F_z = trap.static_force([0.0, 0.0, 1e-7])
    assert F_z[2] < 0.0
    assert F_z[0] == pytest.approx(0.0, abs=1e-25)

    # Axial stiffness at origin equals kz from Eq. (2); this sphere, as large as the dark core, is held radially by a harmonic term
    K = dft.stiffness([0.0, 0.0, 0.0], bead)
    kz, _, _ = dft.quartic_coefficients(bead)
    assert K[2, 2] == pytest.approx(kz, rel=1e-12, abs=0)
    assert K[0, 0] == K[1, 1] > 5 * kz


def test_dark_focus_validation():
    with pytest.raises(ValueError):
        DarkFocusTweezer(Power=-1.0)
    with pytest.raises(ValueError):
        DarkFocusTweezer(NA=0.0)
    with pytest.raises(ValueError):
        DarkFocusTweezer(n_medium=0.9)
    with pytest.raises(ValueError):
        DarkFocusTweezer(gauss_weight=1.5)
    with pytest.raises(ValueError):
        DarkFocusTweezer(λ=780 * nm, wavelength=780 * nm)


def test_dark_focus_analyze_off_center_and_reflection_symmetry():
    """analyze() finds off-center 2D minima, preserves θ <-> 2π - θ symmetry, and centers z variance."""
    # Exact θ <-> 2π - θ reflection symmetry for detuned phase (175° vs 185°, 150° vs 210°)
    for deg in (175.0, 150.0):
        d_lo, bead = point_dipole(θ=deg * degrees)
        d_hi, _ = point_dipole(θ=(360.0 - deg) * degrees)
        r_lo = d_lo.analyze(bead)
        r_hi = d_hi.analyze(bead)
        assert r_lo['trapped'] is True and r_hi['trapped'] is True
        assert r_lo['barrier_rho_kT'] > 50.0 and r_lo['barrier_z_kT'] > 50.0
        for key in ('barrier_rho_kT', 'barrier_z_kT', 'trap_depth_kT', 'x_rms', 'z_rms', 'fc_x_Hz', 'fc_z_Hz', 'kurtosis_x'):
            assert r_lo[key] == pytest.approx(r_hi[key], rel=1e-9, abs=0), (deg, key)
        assert_allclose(r_lo['z_eq_m'], d_lo.zR * np.tan((d_lo.θ - π) / 2.0), rtol=1e-9)
        assert_allclose(r_hi['z_eq_m'], -r_lo['z_eq_m'], rtol=1e-9)

    # Axial variance subtracts <z>²: at θ = 150° the dark core is displaced to |z_eq| ≈ 0.48 μm
    assert r_lo['z_rms'] < 0.5 * abs(r_lo['z_eq_m'])

    # Off-axis ring minimum at gauss_weight = 0.40 is deeply trapped; the light is zero where 1 - 2ρ²/w0² = √(0.4/0.6)
    d_ring, bead = point_dipole(gauss_weight=0.40)
    r_ring = d_ring.analyze(bead)
    assert r_ring['trapped'] is True
    assert r_ring['barrier_rho_kT'] > 50.0 and r_ring['barrier_z_kT'] > 50.0
    assert_allclose(r_ring['rho_eq_m'], d_ring.w0 * np.sqrt((1 - np.sqrt(0.4 / 0.6)) / 2), rtol=1e-9)

    # Pure LG01 (gauss_weight=0) and pure Gaussian (gauss_weight=1) have no enclosed dark bottle
    for gw in (0.0, 1.0):
        d_open, bead = point_dipole(gauss_weight=gw)
        assert d_open.analyze(bead)['trapped'] is False


# --------------------------------------------------------------------------------------------------
# analyze(): escape barrier, thermal distribution, coefficients at the trap
# --------------------------------------------------------------------------------------------------
@pytest.mark.filterwarnings('ignore:the force of DarkFocusTweezer leaves out radiation pressure')
@pytest.mark.parametrize('trap, saddle, depth', [
    (point_dipole(), (0.69, 0.49), 64.25),
    (point_dipole(θ=150 * degrees), (0.7, -0.75), 46.03),
    (point_dipole(gauss_weight=0.40), (0.75, 0.45), 49.16),
    ((DarkFocusTweezer(θ=140 * degrees), silica(575)), (0.55, -1.0), 24.01),       # the points of the search grid are 2.4 % too low
])
def test_trap_depth_is_the_lowest_pass_out_of_the_trap(trap, saddle, depth):
    """The pass lies off the axes, where the gradient of the light vanishes, at about half the height of the walls on them"""
    dft, bead = trap
    report = dft.analyze(bead)
    pass_ = root(lambda p: dft.force([p[0] * dft.w0, 0.0, p[1] * dft.zR], 0.0, bead)[[0, 2]] / 1e-13, saddle)
    assert pass_.success and pass_.x[0] > 0.4 and abs(pass_.x[1]) > 0.2
    ρ, z = pass_.x * (dft.w0, dft.zR)
    height = (dft.potential([ρ, 0.0, z], bead) - dft.potential([report['rho_eq_m'], 0.0, report['z_eq_m']], bead)) / kT
    assert_allclose(height, depth, rtol=2e-3)
    assert_allclose(report['trap_depth_kT'], height, rtol=1e-9)
    assert report['trap_depth_kT'] < 0.6 * min(report['barrier_rho_kT'], report['barrier_z_kT'])


def boltzmann(dft, bead, ρ_range, z_range, n):
    """⟨x²⟩, ⟨x⁴⟩, the variance of z and P(x = 0) of the density e^{-V/k_BT}, summed over n × n equal cells of the box"""
    dρ, dz = np.ptp(ρ_range) / n, np.ptp(z_range) / n
    ρ, z = ρ_range[0] + dρ * (np.arange(n) + 0.5), z_range[0] + dz * (np.arange(n) + 0.5)
    V = dft.potential_scale(bead) * dft.mean_intensity(ρ[:, None], z, bead) / kT
    density = np.exp(-(V - V.min()))
    volume = 2 * π * ρ[:, None] * density * dρ * dz
    total = volume.sum()
    average = lambda f: np.sum(volume * f) / total  # noqa: E731
    # x = ρ cos φ, so that ⟨x²⟩ = ⟨ρ²⟩/2 and ⟨x⁴⟩ = 3⟨ρ⁴⟩/8; at x = 0 the other coordinate is y = ±ρ
    return average(ρ[:, None]**2) / 2, 3 * average(ρ[:, None]**4) / 8, average((z - average(z))**2), 2 * density.sum() * dρ * dz / total


@pytest.mark.parametrize('trap, ρ_max, z_range', [
    (point_dipole(), 0.40, (-0.35, 0.35)),
    (point_dipole(times=120 / 18), 0.25, (-0.12, 0.12)),            # the width of P(z) is 0.4 steps of the plotted grid
    (point_dipole(θ=150 * degrees), 0.45, (-0.62, 0.12)),
    (point_dipole(gauss_weight=0.40), 0.65, (-0.35, 0.35)),         # a ring around the axis
    ((DarkFocusTweezer(), silica(250)), 0.45, (-0.35, 0.35)),
], ids=['quartic', 'strong', 'displaced', 'ring', 'sphere of 250 nm'])
def test_thermal_distribution_is_that_of_the_coordinates_a_detector_sees(trap, ρ_max, z_range):
    """x_rms, kurtosis, z_rms and P(x) of the whole three-dimensional distribution, not of the lines through the trap"""
    dft, bead = trap
    report = dft.analyze(bead, viscosity=1.55e-3)
    x2, x4, z2, P0 = boltzmann(dft, bead, (0.0, ρ_max * dft.w0), np.multiply(z_range, dft.zR), n=120)
    assert_allclose(report['x_rms'], np.sqrt(x2), rtol=2e-3)
    assert_allclose(report['z_rms'], np.sqrt(z2), rtol=2e-3)
    assert_allclose(report['kurtosis_x'], x4 / x2**2 - 3, atol=5e-3)
    for axis, variance in (('x', x2), ('z', z2)):
        assert_allclose(report[f'fc_{axis}_Hz'], kT / variance / (12 * π**2 * 1.55e-3 * bead.r), rtol=4e-3)
    assert_allclose(report['pdf_x_m'][len(report['x_m']) // 2], P0, rtol=1e-2)
    assert_allclose(np.trapezoid(report['pdf_x_m'], report['x_m']), 1.0, rtol=1e-3)


def test_thermal_distribution_reference_values():
    """
    Against numbers from other routes: a Metropolis walk and an adaptive quadrature gave 54.60 nm and -0.627, FreeSpaceSimulation of
    the same trap in oil 54.66 nm, -0.640 and z_rms = 44.74 nm. In a pure ρ⁴ well the kurtosis of x is 3π/4 - 3 = -0.644
    """
    dft, bead = point_dipole()
    report = dft.analyze(bead)
    assert_allclose(report['x_rms'], 54.60 * nm, rtol=1e-3)
    assert_allclose(report['kurtosis_x'], -0.627, atol=2e-3)
    assert_allclose(report['fc_x_Hz'], 13.16, rtol=2e-3)
    assert_allclose(report['z_rms'], 44.74 * nm, rtol=1e-2)
    ring = point_dipole(gauss_weight=0.40)[0].analyze(bead)
    assert_allclose(ring['x_rms'], 117.5 * nm, rtol=1e-3)
    strong = point_dipole(times=1e4)[0].analyze(bead)
    assert_allclose(strong['kurtosis_x'], 3 * π / 4 - 3, atol=5e-3)


def test_results_do_not_depend_on_the_plotted_grid():
    dft, bead = point_dipole(times=120 / 18, θ=170 * degrees)
    coarse, fine = dft.analyze(bead, num_grid=41), dft.analyze(bead, num_grid=401)
    for key, value in fine.items():
        if isinstance(value, float):
            assert coarse[key] == pytest.approx(value, rel=1e-12, abs=0), key


@pytest.mark.parametrize('phase_deg', [180.0, 150.0, 120.0, 100.0])
def test_coefficients_of_the_report_belong_to_the_trap_where_it_is(phase_deg):
    """For equal powers the dark core moves along the axis, and its k_ρ and k_z fall by cos⁶((θ - π)/2)"""
    dft, bead = point_dipole(θ=phase_deg * degrees)
    report = dft.analyze(bead)
    V_scale, softer = dft.potential_scale(bead), np.cos((dft.θ - π) / 2)**6
    assert_allclose(report['kr_N_m3'], 8 * V_scale * softer / dft.w0**4, rtol=1e-6)
    assert_allclose(report['kz_N_m'], 4 * V_scale * softer / dft.zR**2, rtol=1e-6)
    # a ring around the axis has no such expansion
    assert point_dipole(gauss_weight=0.40)[0].analyze(bead)['kr_N_m3'] is None


@pytest.mark.parametrize('n_medium', [1.53, 1.65, 1.75])
def test_open_beam_traps_nothing_at_any_power(n_medium):
    """The dark cone of the pure LG(0,1) mode leads all the way out; a coarse grid closes it with walls that its steps make"""
    for mie_overlap in (True, False):
        dft = DarkFocusTweezer(Power=120 * mW, gauss_weight=0.0, n_medium=n_medium, mie_overlap=mie_overlap)
        for R in (250, 575):
            assert dft.analyze(silica(R))['trapped'] is False


@pytest.mark.parametrize('gauss_weight', [0.499, 0.4975, 0.48, 0.40])
def test_ring_trap_is_found_however_close_to_the_axis(gauss_weight):
    """The light vanishes where 1 - 2ρ²/w0² = √(g/(1 - g)): at 0.03 w0 for g = 0.499, half a step of the search grid"""
    dft, bead = point_dipole(gauss_weight=gauss_weight)
    report = dft.analyze(bead)
    assert_allclose(report['rho_eq_m'], dft.w0 * np.sqrt((1 - np.sqrt(gauss_weight / (1 - gauss_weight))) / 2), rtol=1e-9)
    assert report['kx_N_m'] is None


def test_valley_between_the_points_of_the_search_grid_is_no_pocket():
    """The light falls all the way out from the point where a grid of 2° in the Gouy phase sees a pocket 0.14 k_BT deep"""
    dft = DarkFocusTweezer(Power=116.5 * mW, NA=0.771, n_medium=1.497, θ=110.1 * degrees, gauss_weight=0.213)
    report = dft.analyze(Bead(r=164.3 * nm, εr=1.37**2))
    assert report['trap_depth_kT'] == 0.0 and report['trapped'] is False


def test_dark_focus_spectra_have_the_area_of_the_variance():
    """One-sided spectra, no detection floor"""
    report = DarkFocusTweezer().analyze(silica(250), T=300.0, viscosity=1.55e-3, detection_floor=0.0)
    for axis in 'xz':
        f, fc = report['f_Hz'], report[f'fc_{axis}_Hz']
        area = report[f'S{axis}{axis}'] * (f**2 + fc**2) * π / (2 * fc)
        assert_allclose(area, report[f'{axis}_rms']**2, rtol=1e-10)


# --------------------------------------------------------------------------------------------------
# Radiation pressure, metals, other shapes
# --------------------------------------------------------------------------------------------------
def test_radiation_pressure_estimate_against_mie_theory():
    """Q_pr of the plane wave from Mie theory (x = 2πn_mR/λ, m = 1.45/1.53), and the exact force along the beam at the dark focus"""
    dft, _ = DarkFocusTweezer.almeida2023_preset()
    for R, Q_pr, push in ((100, 0.0030948, None), (275, 0.0086831, 1.991e-14), (575, 0.0124163, 5.875e-13)):
        sphere = silica(R)
        assert_allclose(dft.radiation_pressure_cross_section(sphere) / (π * sphere.r**2), Q_pr, rtol=0.1)
        if push is not None:
            assert 0.55 < dft.scattering_force_estimate(sphere) / push < 0.8
    # a small gold sphere: absorption and dipole scattering, C = 4πkR³ Im K + (8π/3) k⁴R⁶|K|²
    gold, k = Sphere(r=5 * nm, material=GOLD), 2 * π * 1.53 / dft.λ
    ε = GOLD.εr(dft.λ) / 1.53**2
    K = (ε - 1) / (ε + 2)
    assert_allclose(dft.radiation_pressure_cross_section(gold), 4*π*k * gold.r**3 * K.imag + 8*π/3 * k**4 * gold.r**6 * abs(K)**2, rtol=2e-3)


def test_analyze_warns_when_radiation_pressure_matters():
    dft, bead = DarkFocusTweezer.almeida2023_preset()
    with pytest.warns(LevisimWarning, match='leaves out radiation pressure'):
        report = dft.analyze(bead)
    assert 0.6 < report['scattering_ratio'] < 0.8
    # The largest force that pulls the sphere back along the beam
    pull = -min(dft.force([0.0, 0.0, z], 0.0, bead)[2] for z in np.linspace(0, 1, 400) * dft.zR)
    assert_allclose(report['scattering_ratio'], dft.scattering_force_estimate(bead) / pull, rtol=5e-3)


def test_analyze_does_not_warn_where_the_model_holds(levisim_warnings):
    report = DarkFocusTweezer().analyze(silica(250))
    assert report['trapped'] is True and report['scattering_ratio'] < 0.05
    assert list(levisim_warnings) == []


@pytest.mark.parametrize('λ, n_medium, expected', [(1064, 1.0, 1.0617), (1064, 1.33, 1.1128), (780, 1.53, 1.375)])
def test_gold_is_pulled_out_of_the_dark_core(λ, n_medium, expected):
    """Re[(ε/ε_m - 1)/(ε/ε_m + 2)] of the complex permittivity is positive for a metal: it is attracted by the light"""
    dft = DarkFocusTweezer(λ=λ * nm, n_medium=n_medium, mie_overlap=False)
    gold = Sphere(r=30 * nm, material=GOLD)
    ε = GOLD.εr(λ * nm) / n_medium**2
    K = np.real((ε - 1) / (ε + 2))
    assert_allclose(K, expected, rtol=1e-3)
    assert_allclose(dft.clausius_mossotti(gold), K, rtol=1e-12)
    assert np.iscomplexobj(dft.refractive_index_ratio(gold))
    # F = (2π n_m R³ K / c) ∇I
    x, y, z, h = 0.2 * dft.w0, 0.1 * dft.w0, 0.15 * dft.zR, 1e-11
    slope = (dft.intensity(np.hypot(x + h, y), z) - dft.intensity(np.hypot(x - h, y), z)) / (2 * h)
    force = dft.force([x, y, z], 0.0, gold)
    assert force[0] > 0.0
    assert_allclose(force[0], 2 * π * n_medium * (30 * nm)**3 * K / c * slope, rtol=1e-6)
    assert dft.analyze(gold)['trapped'] is False


def test_power_modulation_acts_on_the_dark_focus():
    """The rigid-body simulation multiplied the force of other tweezers with it and left that of a dark focus as it was"""
    from levisim.simulation import RigidBodySimulation
    dft, bead = DarkFocusTweezer.almeida2023_preset()
    trap = Trap(fields=[dft], particle=bead)
    X = np.array([100*nm, 50*nm, 200*nm, 0, 0, 0, *bead.orientation, 0, 0, 0])
    steady, brighter = (RigidBodySimulation(trap=trap, num_samples=1, seed=1, backend='numpy', **options).drift(0.0, X)[3:6]
                        for options in ({}, {'power_modulation': lambda t, X: 0.3}))
    assert np.all(steady != 0)
    assert_allclose(brighter, 1.3 * steady, rtol=1e-14)


def test_only_spheres_are_accepted():
    dft, bead = DarkFocusTweezer(), Sphere(r=100 * nm)
    r = [1e-7, 0.0, 2e-7]
    for particle in (Rod(1000 * nm, 50 * nm), Dumbbell(68 * nm), Spheroid(100 * nm, 50 * nm)):
        for quantity in (lambda p: dft.force(r, 0.0, p), lambda p: dft.potential(r, p), dft.analyze):
            with pytest.raises(ValueError, match=f'spheres only, but the particle is of type {type(particle).__name__}'):
                quantity(particle)
    # an ellipsoid with equal semi-axes is a sphere
    assert_allclose(dft.force(r, 0.0, Ellipsoid(100 * nm, 100 * nm, 100 * nm)), dft.force(r, 0.0, bead), rtol=1e-12)


def test_recipe_of_the_guide_simulates_the_sphere_in_the_liquid():
    """The simulated spread of the positions is that of the Boltzmann distribution (here with a tenth of the samples)"""
    text = (Path(__file__).parents[1] / 'docs' / 'guide' / 'dark_focus.md').read_text(encoding='utf-8')
    recipe = text.split('```python\n')[1].split('```')[0]
    assert 'num_samples=50_000' in recipe
    names = {}
    with pytest.warns(LevisimWarning, match='Knudsen'):
        exec(compile(recipe.replace('num_samples=50_000', 'num_samples=5_000'), 'dark_focus.md', 'exec'), names)
    report, sim = names['report'], names['sim']
    assert report['trapped'] and 20 < report['trap_depth_kT'] < 25
    spread = np.sqrt(np.mean(np.concatenate([sim.x.values, sim.y.values])**2))
    assert_allclose(spread, report['x_rms'], rtol=0.1)
    # each step stands for Γ Δt²/2 of the motion in the liquid, 120 times Δt: the decay rate of the correlations shows it
    step = names['Γ'] * (4e-6)**2 / 2
    x = sim.x.values
    decay = np.log(np.mean(x[:-4] * x[4:]) / np.mean(x[:-8] * x[8:])) / (4 * step)
    assert_allclose(decay, 2 * π * report['fc_x_Hz'], rtol=0.35)
