"""
Interactions between particles (levisim.physics.interactions) and their linearisation in MultiTrap
"""
import itertools
import warnings

import numpy as np
import pytest

from levisim.core.constants import c, e, kB, ħ, ε0, π
from levisim.core.units import kHz, nm, μm
from levisim.core.warnings import LevisimWarning
from levisim.multiphysics.covariance import quadrature_matrices
from levisim.multiphysics.multitrap import MultiTrap
from levisim.physics.bead import Bead
from levisim.physics.gas import Gas
from levisim.physics.interactions import (
    Casimir,
    Coulomb,
    G_newton,
    Interaction,
    NewtonianGravity,
    lifshitz_plate_factor,
    particle_half_dimensions,
)
from levisim.physics.materials import BISMUTH, FUSED_SILICA
from levisim.physics.particle import Particle, Sphere
from levisim.physics.shapes import Disk, Dumbbell, Ellipsoid, Rod, Spheroid
from levisim.physics.tabulated import TabulatedParticle
from levisim.physics.trap import Trap
from levisim.simulation import MultiParticleFreeSpaceSimulation
from levisim.simulation.backends import numba_available

RNG = np.random.default_rng(7)


def particles_and_positions(charges=(300, -200, 500), radii=(60*nm, 80*nm, 100*nm)):
    particles = [Sphere(r=r, charge=q) for r, q in zip(radii, charges)]
    positions = np.array([[0.0, 0.0, 0.0], [3*μm, 1*μm, -2*μm], [-1*μm, 4*μm, 2.5*μm]])
    return particles, positions


def all_interactions():
    return [
        Coulomb(),
        NewtonianGravity(),
        Casimir(model='casimir_polder', validity_warning_ratio=0.0),
        Casimir(model='proximity_force', permittivity=3.8),
    ]


def close_configuration():
    """Two spheres 20 nm apart (for the proximity-force model)"""
    particles = [Sphere(r=1*μm), Sphere(r=0.8*μm)]
    positions = np.array([[0.0, 0.0, 0.0], [1.82*μm, 0.0, 0.0]])
    return particles, positions


def five_point(f, x, h):
    """Fourth-order central difference of f at x along the unit step h (an array like x)"""
    return (-f(x + 2*h) + 8*f(x + h) - 8*f(x - h) + f(x - 2*h)) / 12


def fd_step(interaction, positions):
    if isinstance(interaction, Casimir) and interaction.model == 'proximity_force':
        return 2e-10
    return 1e-3 * np.min(np.linalg.norm(positions[1:] - positions[0], axis=1))


def configuration_for(interaction):
    if isinstance(interaction, Casimir) and interaction.model == 'proximity_force':
        return close_configuration()
    return particles_and_positions()


@pytest.mark.parametrize('interaction', all_interactions(), ids=lambda i: repr(i))
def test_newtons_third_law(interaction):
    particles, positions = configuration_for(interaction)
    F = interaction.forces(positions, particles)
    assert F.shape == positions.shape
    np.testing.assert_allclose(F.sum(axis=0), 0, atol=1e-12 * np.abs(F).max())


@pytest.mark.parametrize('interaction', all_interactions(), ids=lambda i: repr(i))
def test_force_is_minus_the_gradient_of_the_potential(interaction):
    particles, positions = configuration_for(interaction)
    F = interaction.forces(positions, particles)
    h = fd_step(interaction, positions)
    gradient = np.zeros_like(positions)
    for n in range(len(particles)):
        for a in range(3):
            step = np.zeros_like(positions)
            step[n, a] = h
            gradient[n, a] = five_point(lambda x: interaction.potential(x, particles), positions, step) / h
    # the proximity-force energy differences lose ~7 digits to cancellation at a 20 nm gap
    tolerance = 1e-6 if getattr(interaction, 'model', '') == 'proximity_force' else 1e-8
    np.testing.assert_allclose(-gradient, F, rtol=tolerance, atol=tolerance * np.abs(F).max())


@pytest.mark.parametrize('interaction', all_interactions(), ids=lambda i: repr(i))
def test_analytic_stiffness_blocks_equal_finite_differences(interaction):
    particles, positions = configuration_for(interaction)
    K = interaction.stiffness_blocks(positions, particles)
    h = fd_step(interaction, positions)
    N = len(particles)
    K_fd = np.zeros_like(K)
    for k in range(N):
        for b in range(3):
            step = np.zeros_like(positions)
            step[k, b] = h
            K_fd[:, k, :, b] = -five_point(lambda x: interaction.forces(x, particles), positions, step) / h
    # the base class's default (second-order central differences) agrees to its truncation error
    np.testing.assert_allclose(Interaction.stiffness_blocks(interaction, positions, particles),
                               K, rtol=2e-4, atol=2e-4 * np.abs(K).max())
    assert K.shape == (len(particles), len(particles), 3, 3)
    tolerance = 1e-6 if getattr(interaction, 'model', '') == 'proximity_force' else 1e-7
    np.testing.assert_allclose(K, K_fd, rtol=tolerance, atol=tolerance * np.abs(K).max())
    # conservative and reciprocal: K[j, k] = K[k, j]ᵀ, and each row of blocks sums to zero
    np.testing.assert_allclose(K, np.transpose(K, (1, 0, 3, 2)), rtol=0, atol=1e-14 * np.abs(K).max())
    np.testing.assert_allclose(K.sum(axis=1), 0, atol=1e-12 * np.abs(K).max())


def test_coulomb_and_gravity_values():
    particles = [Sphere(r=100*nm, charge=1000, material=FUSED_SILICA), Sphere(r=150*nm, charge=-500, material=BISMUTH)]
    positions = np.array([[0, 0, 0], [10*μm, 0, 0]], dtype=float)
    F = Coulomb().forces(positions, particles)
    expected = 1000 * 500 * e**2 / (4*π*ε0 * (10*μm)**2)  # attractive
    assert F[0, 0] == pytest.approx(expected, rel=1e-14, abs=0)
    assert F[1, 0] == pytest.approx(-expected, rel=1e-14, abs=0)
    F_g = NewtonianGravity().forces(positions, particles)
    m_1, m_2 = 4/3*π * (100*nm)**3 * FUSED_SILICA.ρ, 4/3*π * (150*nm)**3 * BISMUTH.ρ
    np.testing.assert_allclose(F_g[:, 0], G_newton * m_1 * m_2 / (10*μm)**2 * np.array([1, -1]), rtol=1e-14)
    # along the line of centres a repulsive Coulomb pair stiffens: K_xx = U'' = 2kq1q2/r³ > 0
    K = Coulomb().stiffness_blocks(positions, [Sphere(r=100*nm, charge=10), Sphere(r=100*nm, charge=10)])
    assert K[0, 0, 0, 0] == pytest.approx(2 * 100 * e**2 / (4*π*ε0 * (10*μm)**3), rel=1e-14, abs=0)
    assert K[0, 0, 1, 1] == pytest.approx(-K[0, 0, 0, 0] / 2, rel=1e-14, abs=0)


def test_casimir_polder_and_proximity_force_values():
    R, ε = 1*μm, 5.7
    particles = [Sphere(r=R), Sphere(r=R)]
    r = 50*μm
    positions = np.array([[0, 0, 0], [r, 0, 0]], dtype=float)
    U = Casimir(permittivity=ε).potential(positions, particles)
    # van de Kamp et al., Phys. Rev. A 102, 062807 (2020), Eq. (4)
    assert U == pytest.approx(-23 * ħ * c / (4*π) * R**6 / r**7 * ((ε - 1)/(ε + 2))**2, rel=1e-14, abs=0)
    # proximity force with ideal mirrors: Krisnanda et al. npj QI 6, 12 (2020), -π³ħcR/(1440 d²) with f0 = 1
    d = 30*nm
    positions = np.array([[0, 0, 0], [2*R + d, 0, 0]], dtype=float)
    U = Casimir(model='proximity_force', ideal_mirrors=True).potential(positions, particles)
    assert U == pytest.approx(-π**3 * ħ * c * R / (1440 * d**2), rel=1e-12, abs=0)


def test_lifshitz_plate_factor_limits():
    # dilute limit: pairwise summation of the Casimir-Polder r⁻⁷ energy, -23ħc(ε-1)²/(1920π²a³)
    δ = 1e-4
    assert lifshitz_plate_factor(1 + δ) == pytest.approx(69 / (8 * π**4) * δ**2, rel=2 * δ, abs=0)
    # ideal mirrors, ε → ∞: 1 - η falls as ln(ε)/√ε
    assert lifshitz_plate_factor(1e12) == pytest.approx(1.0, abs=5e-5)
    values = [lifshitz_plate_factor(ε) for ε in (2, 3.8, 10, 100)]
    assert all(0 < a < b < 1 for a, b in itertools.pairwise(values))


def matsubara_sum(term, T, longest):
    """kB·T·Σ'_n term(ξ_n) over the Matsubara frequencies ξ_n = 2πn·kB·T/ħ (half weight for n = 0), up to c/longest·20"""
    n = np.arange(int(20 * c / longest * ħ / (2*π * kB * T)) + 2)[:, None]
    return kB * T * np.sum(np.where(n == 0, 0.5, 1.0) * term(2*π * n * kB * T / ħ))


def plate_energy(a, ε_1, ε_2, T):
    """
    Lifshitz free energy per area [J/m²] of two half-spaces of permittivities ε_1(iξ) and ε_2(iξ) a distance a
    apart, kB·T/(2π)·Σ'_n ∫ q dq Σ_TM,TE ln(1 - r_1·r_2·e^(-2aq)) from q = ξ_n/c on, by Gauss-Laguerre quadrature
    """
    t, w = np.polynomial.laguerre.laggauss(60)

    def reflection(ε, ξ, q):
        k = np.sqrt(q**2 + (ε - 1) * (ξ / c)**2)
        return np.array([(ε * q - k) / (ε * q + k), (q - k) / (q + k)])       # TM, TE

    def term(ξ):
        q = ξ / c + t / (2*a)
        r_1_r_2 = reflection(ε_1(ξ), ξ, q) * reflection(ε_2(ξ), ξ, q)
        return w * np.exp(t) * q / (2*a) * np.log1p(-r_1_r_2 * np.exp(-2*a*q)).sum(axis=0) / (2*π)
    return matsubara_sum(term, T, a)


def dipole_energy(r, α, T):
    """Free energy [J] of two dipoles of polarisability volume α(iξ) [m³], McLachlan, Proc. R. Soc. A 274, 80 (1963)"""
    def term(ξ):
        x = ξ * r / c
        return -2 / r**6 * α(ξ)**2 * np.exp(-2*x) * (x**4 + 2*x**3 + 5*x**2 + 6*x + 3)
    return matsubara_sum(term, T, r)


# Casimir·(model energy)/(energy at T): the energy per area of the plates for the proximity force, that of two
# dipoles (spheres of R = 1 nm, α = R³(ε - 1)/(ε + 2)) for Casimir-Polder
def casimir_ratio(model, distance, permittivity, ε, T):
    sphere = Sphere(r=1*nm)
    casimir = Casimir(model=model, permittivity=permittivity, validity_warning_ratio=0)
    if model == 'proximity_force':
        # F = 2π·R_eff·E with R_eff = R/2
        _, dU, _ = casimir.pair_derivatives(2*nm + distance, sphere, sphere)
        return -dU / (π * 1*nm) / plate_energy(distance, ε, ε, T)
    U, _, _ = casimir.pair_derivatives(distance, sphere, sphere)
    return U / dipole_energy(distance, lambda ξ: (1*nm)**3 * (ε(ξ) - 1) / (ε(ξ) + 2), T)


def test_casimir_force_between_unlike_spheres():
    """
    2π·R_eff·E with E of the two plates and R_eff = R_1·R_2/(R_1 + R_2), and far away 7·23ħc/(4π)·α_1·α_2/r⁸
    with α = R³(ε - 1)/(ε + 2)
    """
    ε_1, ε_2 = 3.8, 12.1
    material_1, material_2 = (FUSED_SILICA.replace(name=f'ε = {ε}', permittivity=ε) for ε in (ε_1, ε_2))
    gap, R_eff = 60*nm, 2*3/(2 + 3) * μm
    spheres = [Sphere(r=2*μm, material=material_1), Sphere(r=3*μm, material=material_2)]
    F = Casimir(model='proximity_force').forces(np.array([[0, 0, 0], [0, 0, 5*μm + gap]]), spheres)
    E = plate_energy(gap, lambda ξ: ε_1, lambda ξ: ε_2, T=20)
    np.testing.assert_allclose(F[:, 2], -2*π * R_eff * E * np.array([1, -1]), rtol=2e-6)

    r = 1*μm
    spheres = [Sphere(r=20*nm, material=material_1), Sphere(r=30*nm, material=material_2)]
    F = Casimir(model='casimir_polder').forces(np.array([[0, 0, 0], [0, 0, r]]), spheres)
    α_1, α_2 = (20*nm)**3 * (ε_1 - 1)/(ε_1 + 2), (30*nm)**3 * (ε_2 - 1)/(ε_2 + 2)
    np.testing.assert_allclose(F[:, 2], 7 * 23 * ħ * c / (4*π) * α_1 * α_2 / r**8 * np.array([1, -1]), rtol=1e-12)


@pytest.mark.parametrize('model, thermal_part, at_λ_T', [('casimir_polder', 0.024, 0.61), ('proximity_force', 0.070, 0.24)])
def test_casimir_is_the_zero_temperature_limit(model, thermal_part, at_λ_T):
    """
    With a constant ε both models are the T → 0 limit of the Matsubara sums; at T the thermal part is
    a few per cent of them where the warning starts, and as large as them at the thermal wavelength
    """
    def ratio(distance, T):
        return casimir_ratio(model, distance, 3.8, lambda ξ: 3.8, T)

    λ_T = ħ * c / (kB * 300)
    assert ratio(0.5*μm, 20) == pytest.approx(1, rel=2e-5, abs=0)
    assert 1 / ratio(Casimir.THERMAL_LIMITS[model] * λ_T, 300) - 1 == pytest.approx(thermal_part, rel=0.03, abs=0)
    assert ratio(λ_T, 300) == pytest.approx(at_λ_T, rel=0.01, abs=0)


@pytest.mark.parametrize('model, distance, optical, static', [
    ('proximity_force', 20*nm, 1.1, 3.5), ('proximity_force', 100*nm, 0.7, 2.4), ('proximity_force', 1*μm, 0.4, 1.2),
    ('casimir_polder', 0.3*μm, 0.65, 2.5), ('casimir_polder', 1*μm, 0.47, 1.8), ('casimir_polder', 3*μm, 0.31, 1.2),
])
def test_no_constant_permittivity_is_quantitative_for_silica(model, distance, optical, static):
    """
    The table of docs/concepts/interactions.md. The ε(iξ) of fused silica is modelled by an infrared and an ultraviolet
    oscillator: 3.81 at ξ = 0, and 2.10 between them, the ε of FUSED_SILICA in the near infrared
    """
    assert 1 + 1.098 == pytest.approx(FUSED_SILICA.εr(1064*nm), rel=5e-3, abs=0)

    def silica(ξ):
        return 1 + 1.71 / (1 + (ξ / 1.88e14)**2) + 1.098 / (1 + (ξ / 2.024e16)**2)

    for permittivity, expected in ((1.98, optical), (3.8, static)):
        assert casimir_ratio(model, distance, permittivity, silica, 300) == pytest.approx(expected, rel=0.1, abs=0)


@pytest.mark.parametrize('model, limit, R', [('casimir_polder', 0.4, 100*nm), ('proximity_force', 0.13, 100*μm)])
def test_casimir_warns_beyond_the_reach_of_the_zero_temperature_limit(model, limit, R, levisim_warnings):
    """Once per instance, from 0.4 (0.13) of the thermal wavelength at T on, 300 K without a host or a keyword"""
    particles = [Sphere(r=R), Sphere(r=R)]

    def forces(x, T_room, **kwargs):
        interaction = Casimir(model=model, **kwargs)
        distance = x * ħ * c / (kB * T_room) + (2*R if model == 'proximity_force' else 0)
        for _ in range(2):
            interaction.forces(np.array([[0, 0, 0], [0, distance, 0]]), particles)

    forces(0.99 * limit, 300)
    forces(0.99 * limit, 77, T=77)
    forces(1.01 * limit, 300, validity_warning_ratio=0)
    forces(1.01 * limit, 300, T=0)
    assert not levisim_warnings
    forces(1.01 * limit, 300)
    forces(1.01 * limit, 77, T=77)
    assert len(levisim_warnings) == 2
    assert all('thermal wavelength' in message for message in levisim_warnings)
    assert 'T = 300 K' in levisim_warnings[0] and 'T = 77 K' in levisim_warnings[1]
    with pytest.raises(ValueError, match='temperature in K'):
        Casimir(model=model, T=-4)


def test_casimir_takes_the_temperature_of_its_host(levisim_warnings):
    """Two traps 5 μm apart are beyond 0.4 thermal wavelengths at 300 K and far below them at 4 K"""
    def host(T, casimir):
        traps = [Trap(position=(0, 5*μm*n, 0), gas=Gas(T=T)) for n in range(2)]
        MultiParticleFreeSpaceSimulation(traps=traps, interactions=[casimir], num_samples=2, seed=1)
        return casimir.T

    assert host(4, Casimir()) == 4
    assert host(300, Casimir(T=4)) == 4
    assert not levisim_warnings
    assert host(300, Casimir()) == 300
    assert len(levisim_warnings) == 1 and 'thermal wavelength' in levisim_warnings[0]


@pytest.mark.parametrize('host', ['forces', 'MultiTrap', 'numpy', 'numba'])
def test_interaction_warnings_point_at_the_line_that_calls_levisim(host):
    """Not at a line of levisim, however deep in a host the interaction is evaluated"""
    if host == 'numba' and not numba_available():
        pytest.skip('needs numba')
    traps = [Trap(position=(0, 5*μm*n, 0)) for n in range(2)]
    with pytest.warns(LevisimWarning, match='thermal wavelength') as caught:
        if host == 'forces':
            Casimir().forces(np.array([trap.position for trap in traps]), [trap.bead for trap in traps])
        elif host == 'MultiTrap':
            charged_pair(interactions=[Casimir()])
        else:
            MultiParticleFreeSpaceSimulation(traps=traps, interactions=[Casimir()], num_samples=2, seed=1, backend=host)
    assert [w.filename for w in caught if 'thermal wavelength' in str(w.message)] == [__file__]


def test_overlap_and_contact_raise():
    particles = [Sphere(r=1*μm), Sphere(r=1*μm)]
    positions = np.array([[0, 0, 0], [1.5*μm, 0, 0]], dtype=float)
    for interaction in (NewtonianGravity(), Casimir(), Coulomb()):
        with pytest.raises(ValueError, match='the particles overlap'):
            interaction.forces(positions, particles)
        with pytest.raises(ValueError, match='is nan'):
            interaction.forces(positions * np.nan, particles)


@pytest.mark.parametrize('shape, inscribed, largest', [
    (Sphere(r=1.5), 1.5, 1.5), (Ellipsoid(2, 1, 3), 1, 3), (Spheroid(4, 0.5), 0.5, 4), (Rod(8, 0.5), 0.5, 4),
    (Disk(3, 0.4), 0.2, 3),
    # the centre of mass of two touching spheres: their contact, or 1/3 from the centre of the 8 times heavier one
    (Dumbbell(1, 1), 0, 2), (Dumbbell(2, 1), 2 - 1/3, 3), (Dumbbell(1, 1, separation=3), 0, 2.5),
    (TabulatedParticle(1, np.ones(3), np.ones(3), volume=4/3*π*8), 0, 2), (TabulatedParticle(1, np.ones(3), np.ones(3)), 0, 0),
], ids=lambda value: type(value).__name__ if isinstance(value, Particle) else '')
def test_half_dimensions_of_every_shape(shape, inscribed, largest):
    assert particle_half_dimensions(shape) == pytest.approx((inscribed, largest), rel=1e-12, abs=1e-15)


@pytest.mark.parametrize('interaction', [Coulomb(), NewtonianGravity()], ids=['Coulomb', 'NewtonianGravity'])
def test_contact_of_non_spherical_particles(interaction):
    """A spheroid of equal axes is the sphere; rods side by side may be closer than their length, but not than 2R"""
    def force(particle, distance):
        return interaction.forces(np.array([[0, 0, 0], [distance, 0, 0]]), [particle, particle])[0, 0]

    sphere, spheroid = Sphere(r=150*nm, charge=10), Spheroid(150*nm, 150*nm, charge=10)
    assert force(spheroid, 301*nm) == force(sphere, 301*nm)
    for particle in (sphere, spheroid):
        with pytest.raises(ValueError, match='the particles overlap'):
            force(particle, 299*nm)
    rod = Rod(length=800*nm, radius=50*nm, charge=10)
    assert np.isfinite(force(rod, 300*nm))
    with pytest.raises(ValueError, match='the particles overlap'):
        force(rod, 99*nm)


def test_pairs_restrict_the_interaction():
    particles, positions = particles_and_positions()
    F = Coulomb(pairs=[(0, 1)]).forces(positions, particles)
    assert np.all(F[2] == 0)
    with pytest.raises(ValueError):
        Coulomb(pairs=[(1, 1)])


# --------------------------------------------------------------------------------------------------
# MultiTrap
# --------------------------------------------------------------------------------------------------
def charged_pair(axes=2, separation=(0, 10*μm, 0), charges=(500, 800), **kwargs):
    beads = [Bead(r=60.1*nm, Φ=0.0, charge=charges[0]), Bead(r=60.2*nm, Φ=0.0, charge=charges[1])]
    kwargs.setdefault('static_cavity_shifts', False)
    kwargs.setdefault('photon_recoil', False)
    return MultiTrap(
        num_traps=2, Cartesian_axes_per_trap=axes, beads=beads, trap_positions=[(0, 0, 0), separation], **kwargs,
    )


def test_trap_position_defaults_and_keyword():
    assert np.array_equal(Trap().position, np.zeros(3))
    assert np.array_equal(Trap(position=(1, 2, 3)).position, [1.0, 2.0, 3.0])
    with pytest.raises(ValueError):
        Trap(position=(1, 2))


def test_trap_positions_and_trap_kwargs_position_clash():
    with pytest.raises(ValueError, match='both give a position'):
        MultiTrap(num_traps=2, trap_positions=[(0, 0, 0), (0, 1e-5, 0)], trap_kwargs=[{'position': (0, 0, 0)}, {}])
    mtrap = MultiTrap(trap_positions=[(0, 0, 0), (0, 1e-5, 0), (0, 2e-5, 0)])
    assert mtrap.num_traps == 3
    assert np.array_equal(mtrap.traps[2].position, [0, 2e-5, 0])


def test_without_interactions_positions_change_nothing():
    plain = MultiTrap(num_traps=2, static_cavity_shifts=False)
    placed = MultiTrap(num_traps=2, static_cavity_shifts=False, trap_positions=[(0, 0, 0), (0, 3*μm, 0)])
    assert np.array_equal(plain.drift_matrix, placed.drift_matrix)


def captured_warnings(build):
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter('always', LevisimWarning)
        build()
    return ' '.join(str(w.message) for w in caught if issubclass(w.category, LevisimWarning))


def test_phase_mismatch_warning():
    k = MultiTrap(num_traps=1).cavity.k
    θ = 45 * π / 180
    d = np.array([np.sin(θ), np.cos(θ), 0])
    # trap 2 a quarter wavelength further along the cavity axis: Φ2 - Φ1 = π/2 is consistent
    X2 = d * (π/2) / k
    beads = [Bead(r=60.1*nm, Φ=0.3), Bead(r=60.2*nm, Φ=0.3 + π/2)]
    text = captured_warnings(lambda: MultiTrap(num_traps=2, beads=beads, trap_positions=[(0, 0, 0), X2]))
    assert 'disagree with the beads' not in text
    beads = [Bead(r=60.1*nm, Φ=0.3), Bead(r=60.2*nm, Φ=0.3)]
    text = captured_warnings(lambda: MultiTrap(num_traps=2, beads=beads, trap_positions=[(0, 0, 0), X2]))
    assert 'disagree with the beads' in text


def test_coupling_rate_conversion_and_frequency_shifts():
    plain = charged_pair()
    mtrap = charged_pair(interactions=[Coulomb()])
    K = mtrap.interaction_stiffness_blocks
    for label in mtrap.labels:
        dim, bare = mtrap.dimensions[label], plain.dimensions[label]
        a = 'xyz'.index(dim.axis)
        n = dim.trap_index - 1
        expected = np.sqrt(bare.Ω**2 + K[n, n, a, a] / dim.m)
        assert dim.Ω == pytest.approx(expected, rel=1e-13)
        assert dim.zpf == pytest.approx(np.sqrt(ħ / (2 * dim.m * dim.Ω)), rel=1e-14, abs=0)
    G = mtrap.mechanical_coupling_matrix
    for jj, lj in enumerate(mtrap.labels):
        for kk, lk in enumerate(mtrap.labels):
            dj, dk = mtrap.dimensions[lj], mtrap.dimensions[lk]
            Kjk = K[dj.trap_index - 1, dk.trap_index - 1, 'xyz'.index(dj.axis), 'xyz'.index(dk.axis)]
            if jj != kk and dj.trap_index != dk.trap_index:
                assert G[jj, kk] == pytest.approx(-Kjk * dj.zpf * dk.zpf / ħ, rel=1e-14)
    # repulsion along y (the separation) stiffens y, softens x
    assert mtrap.dimensions['y1'].Ω > plain.dimensions['y1'].Ω
    assert mtrap.dimensions['x1'].Ω < plain.dimensions['x1'].Ω


def stiffness_in_the_drift_matrix(mtrap):
    """
    K_jk = -∂F_j/∂x_k between mtrap.labels, read back from the drift matrix: for X = x/x_zpf = b + b† and
    P = 2·x_zpf·p/ħ = -i(b - b†) it holds dP_j/dt = -(2·x_zpf,j·x_zpf,k/ħ)·K_jk·X_k
    [N/m]
    """
    A, _ = quadrature_matrices(mtrap, cavity=False)
    zpf = np.array([mtrap.dimensions[label].zpf for label in mtrap.labels])
    return -ħ * A[1::2, ::2] / (2 * np.outer(zpf, zpf))


def test_drift_matrix_holds_the_force_between_two_charges():
    """
    In an oblique pair the stiffness H = ∂²U/∂r² = q_1·q_2/(4πε0·r³)·(3·n·nᵀ - 𝟙) couples the particles, with the
    opposite sign, and the axes of each particle
    """
    n = np.array([2, 6, 3]) / 7
    r = 10.5*μm
    pair = dict(axes=3, separation=r * n, charges=(500, 800))
    K, K_without = (stiffness_in_the_drift_matrix(charged_pair(interactions=interactions, **pair))
                    for interactions in ([Coulomb()], []))
    H = 500 * 800 * e**2 / (4*π*ε0 * r**3) * (3 * np.outer(n, n) - np.eye(3))
    np.testing.assert_allclose(K - K_without, np.block([[H, -H], [-H, H]]), rtol=1e-9)


def test_normal_modes_of_the_drift_matrix_match_the_stiffness_blocks():
    """With no cavity coupling (beads at the antinode, x and y only) the drift-matrix frequencies
    are those of the classical dynamical matrix M^(-1/2)·(K_tw + K_int)·M^(-1/2)"""
    mtrap = charged_pair(interactions=[Coulomb()], gas_kwargs={'P': 1e-9})
    plain = charged_pair(gas_kwargs={'P': 1e-9})
    assert np.all(mtrap.G_array == 0)
    labels = mtrap.labels
    K_total = np.zeros((4, 4))
    masses = np.array([mtrap.dimensions[label].m for label in labels])
    for jj, lj in enumerate(labels):
        dj = mtrap.dimensions[lj]
        K_total[jj, jj] = dj.trap.bead.m * dj.trap.Ωj[dj.axis]**2
        for kk, lk in enumerate(labels):
            dk = mtrap.dimensions[lk]
            K_total[jj, kk] += mtrap.interaction_stiffness_blocks[
                dj.trap_index - 1, dk.trap_index - 1, 'xyz'.index(dj.axis), 'xyz'.index(dk.axis)]
            if jj != kk and dj.trap_index == dk.trap_index:
                # the cavity's own static x-y coupling at the antinode (A0·cos Φ), as a stiffness
                pj, pk = plain.dimensions[lj], plain.dimensions[lk]
                K_total[jj, kk] += -plain.mechanical_coupling_matrix[jj, kk] * ħ / (pj.zpf * pk.zpf)
    dynamical = K_total / np.sqrt(np.outer(masses, masses))
    expected = np.sort(np.sqrt(np.linalg.eigvalsh(dynamical)))
    λ = np.linalg.eigvals(mtrap.drift_matrix[2:, 2:])
    found = np.sort(np.abs(λ.imag))[::2]
    np.testing.assert_allclose(found, expected, rtol=1e-9)


class NonReciprocalStub(Interaction):
    """A linear, non-reciprocal force F_0 = -κ01·(r_1 - X1), F_1 = 0 (a test stub)"""
    is_conservative = False
    is_reciprocal = False

    def __init__(self, κ01):
        super().__init__()
        self.κ01 = κ01

    def forces(self, positions, particles, t=0.0):
        F = np.zeros((len(particles), 3))
        F[0] = -self.κ01 * (positions[1] - self.reference)
        return F


def test_non_reciprocal_interactions_are_kept_apart():
    stub = NonReciprocalStub(κ01=1e-9)
    stub.reference = np.array([0, 10*μm, 0])
    mtrap = charged_pair(charges=(0, 0), interactions=[stub])
    G = mtrap.mechanical_coupling_matrix
    i_x1, i_x2 = mtrap.label_to_index['x1'], mtrap.label_to_index['x2']
    assert G[i_x1, i_x2] != 0
    assert G[i_x2, i_x1] == 0
    # K_01 = -∂F_0/∂r_1 = +κ01, so g = -K·x_zpf,1·x_zpf,2/ħ
    assert G[i_x1, i_x2] == pytest.approx(
        -1e-9 * mtrap.dimensions['x1'].zpf * mtrap.dimensions['x2'].zpf / ħ, rel=1e-6)
    # in the drift matrix too, x2 pushes particle 1 and x1 does not push particle 2
    K = stiffness_in_the_drift_matrix(mtrap)
    assert K[i_x1, i_x2] == pytest.approx(1e-9, rel=1e-6, abs=0)
    assert K[i_x2, i_x1] == 0


def test_toy_g_direct():
    from levisim.multiphysics.utils.shelf import OFF_NODE_toy_params_pairs
    params = dict(OFF_NODE_toy_params_pairs, g_direct={('x1', 'x2'): (3*kHz, -1*kHz), ('y1', 'y2'): 2*kHz})
    mtrap = MultiTrap(num_traps=2, toy_params=params)
    base = MultiTrap(num_traps=2, toy_params=OFF_NODE_toy_params_pairs)
    difference = mtrap.mechanical_coupling_matrix - base.mechanical_coupling_matrix
    index = mtrap.label_to_index
    assert difference[index['x1'], index['x2']] == 3*kHz
    assert difference[index['x2'], index['x1']] == -1*kHz
    assert difference[index['y1'], index['y2']] == difference[index['y2'], index['y1']] == 2*kHz
    assert np.count_nonzero(difference) == 4
    with pytest.raises(ValueError):
        MultiTrap(num_traps=2, toy_params=dict(OFF_NODE_toy_params_pairs, g_direct={('x1', 'q9'): 1.0}))
    with pytest.raises(ValueError, match='physical parameters'):
        MultiTrap(num_traps=2, toy_params=OFF_NODE_toy_params_pairs, interactions=[Coulomb()])
