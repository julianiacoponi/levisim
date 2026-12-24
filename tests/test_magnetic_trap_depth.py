"""
The escape barrier of a static trap: `static_energy` and the search `find_escape_saddle` (closed-form
saddles and valleys, independent finite differences, brackets that need no search), its use in
`magnetic_trap_report` against the ray estimate, and the Slezak et al. (2018) magneto-gravitational trap
"""
import numpy as np
import pytest

from levisim.core.units import μm
from levisim.core.warnings import LevisimWarning
from levisim.physics import Sphere, Trap
from levisim.physics.fields import (
    ForceElement,
    Gravity,
    HarmonicPotential,
    LocalFieldExpansion,
    MagneticTrap,
    MultipoleField,
    find_escape_saddle,
    static_energy,
)
from levisim.physics.fields.base import as_position
from levisim.physics.materials import BISMUTH, FUSED_SILICA, PYROLYTIC_GRAPHITE
from levisim.physics.particle import axis_angle_quaternion, quaternion_to_rotation_matrix

PARTICLE = Sphere(r=100e-9)


class CubicWell(ForceElement):
    """U = ½ Σ k_j r_j² - (λ/3) u³ with u = r·n̂: a well with one index-1 saddle along n̂ (test element)"""

    is_conservative = True

    def __init__(self, k, λ, n):
        self.k = np.asarray(k, dtype=float)
        self.λ = float(λ)
        self.n = np.asarray(n, dtype=float) / np.linalg.norm(n)

    def potential(self, r, particle):
        r = as_position(r)
        return 0.5 * np.sum(self.k * r**2) - self.λ * (r @ self.n)**3 / 3

    def force(self, r, t, particle):
        r = as_position(r)
        return -self.k * r + self.λ * (r @ self.n)**2 * self.n

    def stiffness(self, r0=None, particle=None):
        r = np.zeros(3) if r0 is None else as_position(r0)
        return np.diag(self.k) - 2 * self.λ * (r @ self.n) * np.outer(self.n, self.n)

    def closed_form(self):
        # stationary point off the origin: k_j r_j = λ u² n_j, so u = 1/(λ s) with s = Σ n_j²/k_j, and
        # the barrier U* = ½ λ² u⁴ s - λ u³/3 = 1/(6 λ² s³)
        s = np.sum(self.n**2 / self.k)
        u = 1 / (self.λ * s)
        return self.λ * u**2 * self.n / self.k, 1 / (6 * self.λ**2 * s**3)


class DoubleWell(ForceElement):
    """U = c (x² - b²)² + ½ k (y² + z²): minima at x = ±b, between them a saddle of height c b⁴ (test element)"""

    is_conservative = True

    def __init__(self, c, b, k):
        self.c, self.b, self.k = float(c), float(b), float(k)

    def potential(self, r, particle):
        x, y, z = as_position(r)
        return self.c * (x**2 - self.b**2)**2 + 0.5 * self.k * (y**2 + z**2)

    def force(self, r, t, particle):
        x, y, z = as_position(r)
        return -np.array([4 * self.c * x * (x**2 - self.b**2), self.k * y, self.k * z])

    def stiffness(self, r0=None, particle=None):
        x = 0.0 if r0 is None else as_position(r0)[0]
        return np.diag([4 * self.c * (3 * x**2 - self.b**2), self.k, self.k])


class TwinPasses(ForceElement):
    """
    U = ½ k r² - ⅓ λ [(n₊·r)³ + (n₋·r)³] with n± = (±sin θ, cos θ, 0), symmetric in x (test element): for
    tan²θ > ½ two saddles (±x, y, 0) and between them, on the symmetry plane, a ridge that is a little higher
    """

    is_conservative = True

    def __init__(self, k, λ, θ):
        self.k, self.a, self.b = float(k), 2 * λ * np.cos(θ)**3, 2 * λ * np.cos(θ) * np.sin(θ)**2

    def potential(self, r, particle):
        x, y, z = as_position(r)
        return 0.5 * self.k * (x**2 + y**2 + z**2) - self.a * y**3 / 3 - self.b * x**2 * y

    def force(self, r, t, particle):
        x, y, z = as_position(r)
        return -np.array([self.k * x - 2 * self.b * x * y, self.k * y - self.a * y**2 - self.b * x**2, self.k * z])

    def stiffness(self, r0=None, particle=None):
        x, y, _ = np.zeros(3) if r0 is None else as_position(r0)
        return np.array([[self.k - 2 * self.b * y, -2 * self.b * x, 0], [-2 * self.b * x, self.k - 2 * self.a * y, 0],
                         [0, 0, self.k]])

    def closed_form(self):
        """(x, y) of the saddle on the positive side, and the energies of the saddles and of the ridge"""
        y = self.k / (2 * self.b)
        x = np.sqrt(y * (self.k - self.a * y) / self.b)
        return x, y, self.potential((x, y, 0), None), self.k**3 / (6 * self.a**2)


class RoundWell(ForceElement):
    """U = A ρ² (1 - ρ²/2b²) + ½ k z² with ρ² = x² + y²: a ring of saddles at ρ = b, of height ½ A b² (test element)"""

    is_conservative = True

    def __init__(self, A, b, k):
        self.A, self.b, self.k = float(A), float(b), float(k)

    def potential(self, r, particle):
        x, y, z = as_position(r)
        ρ2 = x**2 + y**2
        return self.A * ρ2 * (1 - ρ2 / (2 * self.b**2)) + 0.5 * self.k * z**2

    def force(self, r, t, particle):
        x, y, z = as_position(r)
        radial = -2 * self.A * (1 - (x**2 + y**2) / self.b**2)
        return np.array([radial * x, radial * y, -self.k * z])

    def stiffness(self, r0=None, particle=None):
        x, y, _ = np.zeros(3) if r0 is None else as_position(r0)
        K = np.diag([2 * self.A * (1 - (x**2 + y**2) / self.b**2)] * 2 + [self.k])
        K[:2, :2] -= 4 * self.A / self.b**2 * np.outer([x, y], [x, y])
        return K


class ForceOnly(ForceElement):
    """A harmonic force without a potential method (to test the fallback)"""

    def force(self, r, t, particle):
        return -1e-6 * as_position(r)


def _slezak_trap():
    # the fit of the Slezak et al. (2018) notebook: three multipoles of Hsu et al. (2016), y0 = 75 μm
    silica = FUSED_SILICA.replace(ρ=2200.0)
    source = MultipoleField({(2, -2): -0.793625, (3, 1): 0.007238, (4, -4): 0.223192}, r0=75 * μm)
    return Trap(fields=[MagneticTrap(source, shape_correction=False), Gravity(g=9.80665, direction=(0, -1, 0))],
                particle=Sphere(r=0.77 * μm, material=silica))


def test_saddle_off_the_rays_matches_closed_form():
    # normal modes along the axes, saddle at 30° in the x-y plane: the rays miss it
    element = CubicWell(k=[1e-6, 2e-6, 3e-6], λ=2e5, n=[np.cos(np.pi / 6), np.sin(np.pi / 6), 0])
    trap = Trap(fields=[element], particle=PARTICLE)
    saddle, barrier = element.closed_form()
    result = find_escape_saddle(trap, np.zeros(3), 3 * np.max(np.abs(saddle)), grid_points=31)
    assert result['refined'] and not result['is_lower_bound']
    np.testing.assert_allclose(result['barrier'], barrier, rtol=1e-12)
    np.testing.assert_allclose(result['saddle'], saddle, atol=1e-12 * np.linalg.norm(saddle))
    assert np.sum(result['saddle_stiffness_eigenvalues'] < 0) == 1
    np.testing.assert_allclose(result['direction'], saddle / np.linalg.norm(saddle), atol=1e-12)
    # the grid value before refinement is within the grid resolution
    assert abs(result['grid_barrier'] / barrier - 1) < 0.1
    # a ray along the x normal mode crosses U = k_x³/(6 λ² n_x⁶), 1.59 times the saddle
    ray_x = element.k[0]**3 / (6 * element.λ**2 * element.n[0]**6)
    assert ray_x / barrier == pytest.approx(1.5879629629629626, rel=1e-12)


@pytest.mark.parametrize('scan_range', [30, 300, 3000])
def test_saddle_closer_to_the_equilibrium_than_the_nodes(scan_range):
    """A trap that is about to open has its saddle point within the first cell of the grid, off the normal modes here"""
    element = CubicWell(k=[1e-6, 2e-6, 3e-6], λ=2e5, n=[0.8, -0.5, 0.3])
    saddle, barrier = element.closed_form()
    result = find_escape_saddle(Trap(fields=[element], particle=PARTICLE), np.zeros(3), scan_range * np.linalg.norm(saddle))
    assert result['refined'] and not result['is_lower_bound']
    assert result['barrier'] == pytest.approx(barrier, rel=1e-10, abs=0)
    np.testing.assert_allclose(result['saddle'], saddle, atol=1e-8 * np.linalg.norm(saddle))


@pytest.mark.parametrize('bounded', [True, False])
@pytest.mark.parametrize('margin', [1.02, 1.001, 1.0001, 1.00001])
def test_depth_of_a_trap_that_is_about_to_open(margin, bounded):
    """
    With a weight just below the largest force of the field, the saddle point is close to the equilibrium: 0.2 % of the
    gap at a margin of 1.00001. By symmetry both are on the vertical axis, where the force carries the weight. Without
    `bounds` the way out leads through a second well below the pole piece
    """
    from scipy.optimize import brentq, minimize_scalar
    gap = 127 * μm
    a2 = -5050 * gap / (0.25 * np.sqrt(15 / np.pi))
    field = MagneticTrap(MultipoleField({(2, -2): a2, (3, 1): -0.79 * a2, (4, -4): 0.46 * a2}, r0=gap))
    diamond = Sphere(r=1.2 * μm, material=BISMUTH.replace(ρ=3515.0, χ_m=-2.2e-5))

    def lift(u):
        return field.force((0, u * gap, 0), 0, diamond)[1]

    strongest = minimize_scalar(lambda u: -lift(u) * 1e12, bounds=(-0.6, -0.1), method='bounded', options={'xatol': 1e-12}).x
    weight = lift(strongest) / margin
    trap = Trap(fields=[field, Gravity(g=weight / diamond.m, direction=(0, -1, 0))], particle=diamond)
    r_eq, saddle = (np.array([0, brentq(lambda u: lift(u) / weight - 1, *ends, xtol=1e-15) * gap, 0])
                    for ends in ((strongest, 0), (-0.8, strongest)))
    bounds = ((-gap,) * 3, (gap,) * 3) if bounded else None
    # the report looks for the equilibrium again: it must not take the balance beyond the pole piece
    report = trap.magnetic_trap_report(r_guess=r_eq, scan_range=gap, bounds=bounds)
    np.testing.assert_allclose(report['equilibrium'], r_eq, rtol=0, atol=1e-9 * gap)
    assert report['saddle_refined'] and not report['trap_depth_is_lower_bound']
    np.testing.assert_allclose(report['saddle_point'], saddle, rtol=0, atol=1e-6 * gap)
    assert report['trap_depth'] == pytest.approx(static_energy(trap, saddle) - static_energy(trap, r_eq), rel=1e-5, abs=0)


def test_exit_behind_a_crest_is_not_the_way_out():
    """
    The sphere hangs just above the lower pole piece, and the crest between them is closer to the pole piece than the
    next node: the barrier is the crest, 0.07 % above the energy at the pole piece
    """
    gap = 58.389208194549264 * μm
    a2 = -3858.669934747777 * gap / (0.25 * np.sqrt(15 / np.pi))
    field = MultipoleField({(2, -2): a2, (3, 1): -0.38595304437134303 * a2, (4, -4): 0.0876626976001651 * a2}, r0=gap)
    graphite = Sphere(r=1.4181951829693837 * μm, material=PYROLYTIC_GRAPHITE)
    trap = Trap(fields=[MagneticTrap(field), Gravity(g=1.0514322184754197 * 9.80665, direction=(0, -1, 0))], particle=graphite)
    r_eq = trap.find_equilibrium((0, -0.05 * gap, 0))
    result = find_escape_saddle(trap, r_eq, gap, bounds=((-gap,) * 3, (gap,) * 3))
    y = np.linspace(r_eq[1], -gap, 40001)
    along = static_energy(trap, np.stack([0 * y, y, 0 * y], axis=1)) - static_energy(trap, r_eq)
    assert along[-1] < along.max() * (1 - 5e-4)
    assert result['barrier'] == pytest.approx(along.max(), rel=1e-8, abs=0)
    assert not result['is_lower_bound']


def test_saddle_on_a_ray_agrees_with_the_ray_estimate():
    # saddle along +z, a normal mode: rays and saddle search must agree (rays: trapezoid on 400 points)
    element = CubicWell(k=[3e-6, 2e-6, 1e-6], λ=2e5, n=[0, 0, 1])
    trap = Trap(fields=[element, MagneticTrap(LocalFieldExpansion(B0=(0, 0, 0)))], particle=PARTICLE)
    saddle, barrier = element.closed_form()
    rep = trap.magnetic_trap_report(r_guess=np.zeros(3), scan_range=2 * np.linalg.norm(saddle))
    assert rep['trap_depth_method'] == 'saddle' and rep['saddle_refined']
    np.testing.assert_allclose(rep['trap_depth'], barrier, rtol=1e-12)
    np.testing.assert_allclose(rep['saddle_point'], saddle, atol=1e-12 * np.linalg.norm(saddle))
    np.testing.assert_allclose(rep['trap_depth_rays'], barrier, rtol=1e-4)
    assert rep['trap_depth'] <= rep['trap_depth_rays'] * (1 + 1e-4)
    assert not rep['trap_depth_is_lower_bound']


def test_magnetic_saddle_checked_by_finite_differences():
    # a levitated bismuth sphere (vectorised magnetic and gravitational energies) plus the cubic term
    # (point by point), which opens a saddle off the rays; the refined saddle is checked against
    # independent central differences of static_energy
    particle = Sphere(r=2e-6, material=BISMUTH)
    probe = MagneticTrap(LocalFieldExpansion(B0=(0, 0, 1)))
    need = probe.required_B_gradB(particle)
    source = LocalFieldExpansion.axisymmetric(1.0, -need, -2e5)
    trap = Trap(fields=[MagneticTrap(source), Gravity(direction=(0, 0, -1)),
                        CubicWell(k=[0, 0, 0], λ=1e-4, n=[1, 1, 0.3])], particle=particle)
    rep = trap.magnetic_trap_report(r_guess=np.zeros(3), scan_range=40e-6)
    assert rep['trap_depth_method'] == 'saddle' and rep['saddle_refined'] and not rep['trap_depth_is_lower_bound']
    r_s, h = rep['saddle_point'], 1e-8
    E = np.eye(3) * h
    grad = np.array([(static_energy(trap, r_s + E[j]) - static_energy(trap, r_s - E[j])) / (2 * h) for j in range(3)])
    scale = rep['trap_depth'] / np.linalg.norm(r_s - rep['equilibrium'])
    assert np.linalg.norm(grad) < 1e-6 * scale
    hessian = np.array([[(static_energy(trap, r_s + E[i] + E[j]) - static_energy(trap, r_s + E[i] - E[j])
                          - static_energy(trap, r_s - E[i] + E[j]) + static_energy(trap, r_s - E[i] - E[j])) / (4 * h**2)
                         for j in range(3)] for i in range(3)])
    assert np.sum(np.linalg.eigvalsh(0.5 * (hessian + hessian.T)) < 0) == 1
    np.testing.assert_allclose(rep['trap_depth'], static_energy(trap, r_s) - static_energy(trap, rep['equilibrium']), rtol=1e-12)
    assert rep['trap_depth'] < rep['trap_depth_rays']


def _narrow_valley(ratio=1e-4):
    """A harmonic trap that is soft along one direction, at an angle to all axes of the grid"""
    R = quaternion_to_rotation_matrix(axis_angle_quaternion((0.3, 1.0, -0.4), 0.55))
    K = R @ np.diag([1e-6, 2e-6, ratio * 1e-6]) @ R.T
    return Trap(fields=[HarmonicPotential(K)], particle=PARTICLE), K


@pytest.mark.parametrize('bounds', [None, ((-3e-6, -1e-6, -4e-6), (2e-6, 3e-6, 0.5e-6))])
def test_exit_through_a_valley_narrower_than_the_grid(bounds):
    # the lowest energy of ½ r·K·r on the plane r_a = L is ½ L²/(K⁻¹)_aa: the cheapest way out is the lowest of the
    # six faces, and in a harmonic trap every way back from there goes down
    trap, K = _narrow_valley()
    corners = (np.full(3, -2e-6), np.full(3, 2e-6)) if bounds is None else np.array(bounds)
    faces = 0.5 * np.array(corners)**2 / np.diag(np.linalg.inv(K))
    result = find_escape_saddle(trap, np.zeros(3), 2e-6, bounds=bounds)
    assert result['is_lower_bound'] and result['saddle'] is None
    assert result['barrier'] == pytest.approx(np.min(faces), rel=1e-9, abs=0)
    # the point itself: r = K⁻¹ n L/(K⁻¹)_aa on the face with the normal n
    end, axis = np.unravel_index(np.argmin(faces), faces.shape)
    exit_ = np.linalg.inv(K)[axis] * corners[end][axis] / np.linalg.inv(K)[axis, axis]
    if bounds is None:                   # the opposite face is as good
        exit_ = exit_ * np.sign(exit_ @ result['exit'])
    np.testing.assert_allclose(result['exit'], exit_, rtol=1e-5)
    # the nodes of the grid miss the valley
    assert result['grid_barrier'] > 3 * result['barrier']


@pytest.mark.parametrize('degrees, half_width', [(35.27, 1.6e-6), (35.42, 1.7e-6), (35.43, 1.7e-6), (40.0, 1.6e-6)])
def test_saddles_on_both_sides_of_a_symmetry_plane(degrees, half_width):
    # in the first three cases the node of the lowest grid path lies on the symmetry plane: from there Newton's
    # method ends on the ridge between the saddles (which meet it at tan²θ = ½, θ = 35.264°)
    trap = Trap(fields=[TwinPasses(k=1e-6, λ=1.0, θ=np.radians(degrees))], particle=PARTICLE)
    x, y, barrier, ridge = trap.fields[0].closed_form()
    assert barrier < ridge
    result = find_escape_saddle(trap, [0, 0, 0], half_width)
    assert result['refined'] and not result['is_lower_bound']
    assert result['barrier'] == pytest.approx(barrier, rel=1e-9, abs=0)
    np.testing.assert_allclose(np.abs(result['saddle']), [x, y, 0], atol=1e-5 * y)


def test_ring_of_saddles():
    # along the ring there is neither a force nor a stiffness: 1.0 pN/μm · (0.7 μm)²/2 in every direction
    trap = Trap(fields=[RoundWell(A=1e-6, b=0.7e-6, k=2e-6)], particle=PARTICLE)
    result = find_escape_saddle(trap, [0, 0, 0], 1.2e-6)
    assert result['refined'] and not result['is_lower_bound']
    assert result['barrier'] == pytest.approx(0.5e-6 * 0.7e-6**2, rel=1e-9, abs=0)
    assert np.hypot(*result['saddle'][:2]) == pytest.approx(0.7e-6, rel=1e-6, abs=0)


@pytest.mark.parametrize('end', [1.3, 1.7])
def test_escape_across_a_second_well(end):
    # from the well at x = -b the way out leads over the saddle at 0 (height c b⁴) and through the second well to
    # the face at x = end·b, where U = c (x² - b²)²: the higher of the two is the barrier (the other faces are far
    # higher)
    c, b = 1e5, 1e-6
    trap = Trap(fields=[DoubleWell(c, b, 1e-5)], particle=PARTICLE)
    result = find_escape_saddle(trap, [-b, 0, 0], None, bounds=([-3 * b, -3 * b, -3 * b], [end * b, 3 * b, 3 * b]))
    face = c * b**4 * (end**2 - 1)**2
    assert result['barrier'] == pytest.approx(max(c * b**4, face), rel=1e-9, abs=0)
    if face < c * b**4:
        assert result['refined'] and not result['is_lower_bound'] and result['exit'] is None
        np.testing.assert_allclose(result['saddle'], [0, 0, 0], atol=1e-6 * b)
    else:
        assert not result['refined'] and result['is_lower_bound'] and result['saddle'] is None
        np.testing.assert_allclose(result['exit'], [end * b, 0, 0], atol=1e-5 * b)


# pole-piece fields (gradient [T/m], gap [μm], a3/a2, a4/a2), the gravity [g] and the radius [μm] of the particle for
# which a grid of 41 nodes per axis gives a barrier that is 69, 26, 24 and 13 % too high
POLE_PIECES = [
    (PYROLYTIC_GRAPHITE, 6269.1609, 142.9, -0.0209, 0.1089, 0.2959, 2.4356),
    (PYROLYTIC_GRAPHITE, 11795.6378, 185.1, -0.4497, -0.5514, 0.8401, 3.8706),
    (BISMUTH, 10296.2617, 170.6, -0.7134, -0.2091, 0.3104, 1.9676),
    (PYROLYTIC_GRAPHITE, 9805.222, 141.5, -0.4747, -0.0691, 0.7068, 4.5333),
]


@pytest.mark.parametrize('material, gradient, gap, a3, a4, g, radius', POLE_PIECES)
def test_trap_depth_of_pole_piece_fields_between_two_limits(material, gradient, gap, a3, a4, g, radius):
    gap *= μm
    a2 = -gradient * gap / (0.25 * np.sqrt(15 / np.pi))
    field = MagneticTrap(MultipoleField({(2, -2): a2, (3, 1): a3 * a2, (4, -4): a4 * a2}, r0=gap), shape_correction=False)
    trap = Trap(fields=[field, Gravity(g=9.80665 * g, direction=(0, -1, 0))], particle=Sphere(r=radius * μm, material=material))
    rep = trap.magnetic_trap_report(r_guess=(0, -1 * μm, 0), scan_range=gap)
    depth, r_eq = rep['trap_depth'], rep['equilibrium']
    assert rep['trap_depth_is_lower_bound'] and rep['stable']

    def energy(*offsets):
        points = np.stack([np.ravel(offset) for offset in np.broadcast_arrays(*offsets)], axis=1)
        return (static_energy(trap, r_eq + gap * points) - static_energy(trap, r_eq)) / depth

    # an upper limit: the highest energy along the bottom of the valley x = 0 to the face z = +gap
    y, z = np.meshgrid(np.linspace(-1, 1, 8001), np.linspace(0, 1, 41), indexing='ij')
    valley = np.min(energy(0.0, y, z).reshape(y.shape), axis=0)
    assert np.max(valley) == pytest.approx(1, rel=5e-5, abs=0)
    # a lower limit: every way out crosses one of the six faces, and nowhere on them the energy is lower
    u, v = np.meshgrid(np.linspace(-1, 1, 201), np.linspace(-1, 1, 201), indexing='ij')
    faces = [energy(*np.insert(np.array([u.ravel(), v.ravel()]), axis, side, axis=0)) for axis in range(3) for side in (-1, 1)]
    assert np.min(faces) > 1 - 1e-9
    assert np.min(energy(0.0, np.linspace(-1, 1, 200001), 1.0)) == pytest.approx(1, rel=1e-7, abs=0)
    # the grid alone gives far more
    assert rep['saddle_search']['grid_barrier'] > 1.09 * depth


def test_unrefined_barrier_is_reported(monkeypatch):
    # without a refined saddle or exit the barrier is the one of the grid, and the user is told if finer grids disagree
    import levisim.physics.fields.magnetic as magnetic
    monkeypatch.setattr(magnetic, '_saddle_near_node', lambda *args: None)
    monkeypatch.setattr(magnetic, '_lowest_exit', lambda *args: None)
    trap, K = _narrow_valley(ratio=1e-3)
    with pytest.warns(LevisimWarning, match='value of a grid with 81 nodes per axis') as record:
        result = find_escape_saddle(trap, np.zeros(3), 2e-6, grid_points=21)
    assert record[0].filename == __file__
    assert not result['refined'] and result['barrier'] == result['grid_barrier']


def test_search_volume_in_the_coordinates_of_the_trap():
    # a sagging particle is nearer to the lower end of the volume: the depth, the rays and the margin end there
    k = np.array([4e-6, 1e-6, 5e-6])
    trap = Trap(fields=[HarmonicPotential(k), Gravity(g=9.80665, direction=(0, -1, 0)),
                        MagneticTrap(LocalFieldExpansion.axisymmetric(1.0, -30.0, 0.0, axis=(0, 1, 0)))],
                particle=Sphere(r=2e-6, material=FUSED_SILICA))
    gap = 2e-6
    bounds = (np.full(3, -gap), np.full(3, gap))
    rep = trap.magnetic_trap_report(r_guess=np.zeros(3), scan_range=gap, bounds=bounds)
    y = rep['equilibrium'][1]
    assert -0.9 * gap < y < -0.1 * gap
    K = rep['stiffness']
    assert rep['trap_depth'] == pytest.approx(static_energy(trap, [0, -gap, 0]) - static_energy(trap, rep['equilibrium']), rel=1e-9, abs=0)
    assert rep['trap_depth'] == pytest.approx(0.5 * K[1, 1] * (gap + y)**2, rel=2e-2, abs=0)
    np.testing.assert_allclose(rep['trap_depth_direction'], [0, -1, 0], atol=1e-6)
    assert rep['trap_depth_rays'] == pytest.approx(rep['trap_depth'], rel=1e-4, abs=0)
    # the lift of the field is largest at the lower end of the volume
    lift = [trap.fields_of_type(MagneticTrap)[0].force([0, h, 0], 0.0, trap.bead)[1] for h in (-gap, gap)]
    assert rep['levitation_margin'] == pytest.approx(max(lift) / rep['weight'], rel=1e-9, abs=0)
    centred = trap.magnetic_trap_report(r_guess=np.zeros(3), scan_range=gap)
    assert centred['trap_depth'] > 1.2 * rep['trap_depth']
    with pytest.raises(ValueError, match='do not enclose the equilibrium'):
        trap.magnetic_trap_report(r_guess=np.zeros(3), scan_range=gap, bounds=([-gap, 0, -gap], [gap, gap, gap]))


def test_static_energy_is_the_potential_of_the_static_force():
    trap = _slezak_trap()
    rng = np.random.default_rng(3)
    h = 1e-9
    for r in rng.uniform(-60e-6, 60e-6, size=(5, 3)):
        grad = np.array([(static_energy(trap, r + h * e) - static_energy(trap, r - h * e)) / (2 * h) for e in np.eye(3)])
        np.testing.assert_allclose(-grad, trap.static_force(r), rtol=1e-6, atol=1e-6 * np.linalg.norm(trap.static_force(r)))
    points = rng.uniform(-60e-6, 60e-6, size=(4, 3))
    np.testing.assert_allclose(static_energy(trap, points), [static_energy(trap, p) for p in points], rtol=1e-14)
    harmonic = Trap(fields=[HarmonicPotential([1e-6, 2e-6, 3e-6], centre=(1e-6, 0, 0))], particle=PARTICLE)
    np.testing.assert_allclose(static_energy(harmonic, points), [harmonic.fields[0].potential(p, PARTICLE) for p in points],
                               rtol=1e-14)


@pytest.mark.parametrize('scan_range', [75 * μm, 150 * μm])
def test_slezak_trap_depth_against_rays(scan_range):
    # the fitted three-multipole field has no saddle within 75 or 150 μm: the energy still rises along
    # the weak axis (z) at the faces of the cube, so the search returns a lower bound. It is the lowest
    # energy on that face, a little below the ray along z, because the valley bends downwards
    trap = _slezak_trap()
    rep = trap.magnetic_trap_report(r_guess=(0, -1 * μm, 0), scan_range=scan_range)
    assert rep['trap_depth_method'] == 'saddle'
    assert rep['trap_depth_is_lower_bound'] and rep['trap_depth_rays_is_lower_bound']
    assert rep['saddle_point'] is None and not rep['saddle_refined']
    r_eq = rep['equilibrium']
    y = np.linspace(-0.3, 0.3, 60001) * scan_range           # x = 0 by the symmetry of the field
    face = static_energy(trap, r_eq + np.stack([0 * y, y, 0 * y + scan_range], axis=1)) - static_energy(trap, r_eq)
    assert rep['trap_depth'] == pytest.approx(np.min(face), rel=1e-8, abs=0)
    exit_ = rep['saddle_search']['exit'] - r_eq
    np.testing.assert_allclose([exit_[0], exit_[1], abs(exit_[2])], [0, y[np.argmin(face)], scan_range], atol=1e-4 * scan_range)
    assert 0.98 * rep['trap_depth_rays'] < rep['trap_depth'] < 0.999 * rep['trap_depth_rays']
    text = trap.magnetic_trap_report_str(r_guess=(0, -1 * μm, 0))
    assert 'lower bound: no saddle within the scan range' in text and 'ray estimate' in text


def test_rays_option_and_fallback():
    trap = _slezak_trap()
    rays = trap.magnetic_trap_report(r_guess=(0, -1 * μm, 0), trap_depth_method='rays')
    assert rays['trap_depth_method'] == 'rays' and rays['saddle_search'] is None
    assert rays['trap_depth'] == rays['trap_depth_rays']
    assert np.array_equal(rays['trap_depth_direction'], rays['trap_depth_rays_direction'])
    with pytest.raises(ValueError, match='trap_depth_method'):
        trap.magnetic_trap_report(trap_depth_method='grid')
    no_potential = Trap(fields=[MagneticTrap(LocalFieldExpansion(B0=(0, 0, 0))), ForceOnly()], particle=PARTICLE)
    rep = no_potential.magnetic_trap_report(r_guess=np.zeros(3), scan_range=1e-6)
    assert rep['trap_depth_method'].startswith('rays (no saddle search')
    assert rep['trap_depth'] == rep['trap_depth_rays']
    with pytest.raises(ValueError, match='odd'):
        find_escape_saddle(trap, np.zeros(3), 1e-5, grid_points=40)
