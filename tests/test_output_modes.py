"""
Tests of levisim.multiphysics.output_modes: covariance of filtered (propagating) cavity-output modes

The two routes to a filtered-mode covariance (frequency integration of the output cross-spectra,
and a cascaded virtual filter cavity in the drift matrix) are checked against each other, the
building blocks against levisim's own Lyapunov covariance, and a two-cavity-mode system against
the worked example of Deplano et al., Science 394, 113 (2026), supplement Eq. (S45).
"""
import warnings

import numpy as np
import pytest

from levisim.core.constants import kB, ħ
from levisim.core.units import degrees, kHz, mbar
from levisim.core.warnings import LevisimWarning
from levisim.analysis.gaussian_states import is_physical, log_negativity, partially_transposed_symplectic_eigenvalues
from levisim.multiphysics import MultiTrap
from levisim.multiphysics.covariance import quadrature_diffusion_matrix, steady_state_covariance
from levisim.multiphysics.output_modes import (
    QuadratureSystem,
    SpectralFilter,
    add_mechanical_mode,
    cascade_lorentzian_filter,
    filter_norm,
    lorentzian_filter,
    output_mode_covariance,
    rectangular_filter,
    rectangular_filter_scan,
    stack_cavity_modes,
)
from levisim.multiphysics.utils.shelf import DEFAULT_cavity_kwargs, DEFAULT_gas_kwargs

T_BATH = 300.0


def toy_multitrap(Ω, g, heating, Δ, κ=58*kHz, **kwargs):
    """
    One particle, one cavity mode; heating {label: phonon heating rate} set through the bath
    damping Γ = heating/n_th of a 300 K bath
    """
    n_th = {label: 1/np.expm1(ħ*Ω[label]/(kB*T_BATH)) for label in Ω}
    toy_params = dict(Ω_model='custom', toy_Ωjn_dict=dict(Ω), gjn_dict=dict(g), use_Γ_formula=False,
                      Γjn_dict={label: heating[label]/n_th[label] for label in Ω}, T=T_BATH)
    return MultiTrap(num_traps=1, Cartesian_axes_per_trap=len(Ω), toy_params=toy_params,
                     cavity_kwargs=dict(κ=κ, Δ=Δ), **kwargs)


# the parameter set of supplement Eq. (S45): (Ωx, Ωy, gx, gy, Γx, Γy, ΔA, ΔB)/2π [kHz], P
S45 = dict(Ωx=110.5, Ωy=98.3, gx=9.0, gy=7.5, Γx=3.0, Γy=2.7, ΔA=-98.6, ΔB=96.6, P=0.291)
S45_MATRIX = np.array([
    [1.5, 0.0, 0.35, 1.29],
    [0.0, 1.5, 1.31, -0.36],
    [0.35, 1.31, 3.89, 0.0],
    [1.29, -0.36, 0.0, 3.81],
])


def deplano_system(p=S45, **kwargs):
    Ω = dict(x1=p['Ωx']*kHz, y1=p['Ωy']*kHz)
    heating = dict(x1=p['Γx']*kHz, y1=p['Γy']*kHz)
    g_A = dict(x1=p['gx']*kHz, y1=p['gy']*kHz)
    g_B = {label: np.sqrt(p['P'])*g for label, g in g_A.items()}
    red = toy_multitrap(Ω, g_A, heating, p['ΔA']*kHz, **kwargs)
    blue = toy_multitrap(Ω, g_B, heating, p['ΔB']*kHz, **kwargs)
    return stack_cavity_modes([red, blue], ['A', 'B'])


def bright_mode_transform(p=S45):
    """
    (Q_ξ, P_ξ, x, p_x, y, p_y) → (Q_ξ, P_ξ, x_b, p_b), Eqs. (S6, S8) with tan θ = √(Ωx/Ωy)·gx/gy
    """
    Ωx, Ωy = p['Ωx'], p['Ωy']
    θ = np.arctan(np.sqrt(Ωx/Ωy) * p['gx']/p['gy'])
    Ωb = np.sqrt(Ωx**2*np.sin(θ)**2 + Ωy**2*np.cos(θ)**2)
    T = np.zeros((4, 6))
    T[0, 0] = T[1, 1] = 1
    T[2, 2], T[2, 4] = np.sqrt(Ωb/Ωx)*np.sin(θ), np.sqrt(Ωb/Ωy)*np.cos(θ)
    T[3, 3], T[3, 5] = np.sqrt(Ωx/Ωb)*np.sin(θ), np.sqrt(Ωy/Ωb)*np.cos(θ)
    return T, Ωb*kHz


@pytest.fixture(scope='module')
def single():
    return toy_multitrap(dict(x1=110*kHz, y1=98*kHz), dict(x1=9*kHz, y1=7.5*kHz), dict(x1=3*kHz, y1=2.7*kHz), -100*kHz)


@pytest.fixture(scope='module')
def deplano():
    return deplano_system()


def test_from_multitrap_matches_levisim_covariance(single):
    system = QuadratureSystem.from_multitrap(single)
    np.testing.assert_allclose(system.diffusion_matrix, quadrature_diffusion_matrix(single), rtol=1e-12)
    V = steady_state_covariance(single)
    np.testing.assert_allclose(system.steady_state_covariance(), V, rtol=1e-9, atol=1e-9*np.abs(V).max())


def test_stack_of_one_is_the_multitrap_and_uncoupled_mode_is_vacuum(single):
    alone = QuadratureSystem.from_multitrap(single, 'A')
    stacked = stack_cavity_modes([single], ['A'])
    np.testing.assert_array_equal(stacked.A, alone.A)
    # a second cavity mode with zero couplings changes nothing and sits in vacuum
    idle = toy_multitrap(dict(x1=110*kHz, y1=98*kHz), dict(x1=0.0, y1=0.0), dict(x1=3*kHz, y1=2.7*kHz), 50*kHz)
    two = stack_cavity_modes([single, idle], ['A', 'B'])
    V1, V2 = alone.steady_state_covariance(), two.steady_state_covariance()
    keep = [0, 1, 4, 5, 6, 7]
    np.testing.assert_allclose(V2[np.ix_(keep, keep)], V1, rtol=1e-9, atol=1e-9)
    np.testing.assert_allclose(V2[2:4, 2:4], np.eye(2), atol=1e-12)


def test_stack_rejects_different_mechanics(single):
    other = toy_multitrap(dict(x1=111*kHz, y1=98*kHz), dict(x1=9*kHz, y1=7.5*kHz), dict(x1=3*kHz, y1=2.7*kHz), 100*kHz)
    with pytest.raises(ValueError, match='mechanical drift'):
        stack_cavity_modes([single, other], ['A', 'B'])


def test_add_mechanical_mode_matches_a_multitrap_dimension():
    full = QuadratureSystem.from_multitrap(toy_multitrap(dict(x1=110*kHz), dict(x1=9*kHz), dict(x1=3*kHz), -100*kHz))
    cavity_only = QuadratureSystem(full.A[:2, :2], full.B[:2, :2], full.N[:2, :2], ['cavity'], {'cavity': full.cavities['cavity']})
    Γ = full.B[2, 2]**2
    rebuilt = add_mechanical_mode(cavity_only, 'x1', 110*kHz, {'cavity': 9*kHz}, heating=(full.N[2, 2] - 1)/2*Γ, damping=Γ)
    np.testing.assert_allclose(rebuilt.A, full.A, rtol=1e-12, atol=1e-12)
    np.testing.assert_allclose(rebuilt.diffusion_matrix, full.diffusion_matrix, rtol=1e-12)


@pytest.mark.parametrize('spectral_filter', [rectangular_filter(-100*kHz, 30*kHz), lorentzian_filter(-100*kHz, 30*kHz)])
def test_filters_are_normalised(spectral_filter):
    assert filter_norm(spectral_filter) == pytest.approx(1, rel=1e-12, abs=0)


def test_filter_norm_between_two_frequencies():
    """Half of a Lorentzian lies within ± half its width; a filter without support, scale or limits cannot be integrated"""
    center, width = -100*kHz, 30*kHz
    limits = (center - width/2, center + width/2)
    assert filter_norm(lorentzian_filter(center, width), ω_limits=limits) == pytest.approx(0.5, rel=1e-12, abs=0)
    with pytest.raises(ValueError, match='ω_limits or a scale'):
        filter_norm(SpectralFilter(lambda ω: 1/(1 + ω**2)))


def test_uncoupled_or_undetected_output_is_vacuum(single):
    idle = toy_multitrap(dict(x1=110*kHz, y1=98*kHz), dict(x1=0.0, y1=0.0), dict(x1=3*kHz, y1=2.7*kHz), 100*kHz)
    V = output_mode_covariance(QuadratureSystem.from_multitrap(idle), 'cavity', rectangular_filter(-100*kHz, 30*kHz))
    np.testing.assert_allclose(V[:2, :2], np.eye(2), atol=1e-12)
    np.testing.assert_allclose(V[:2, 2:], 0, atol=1e-12)
    V = output_mode_covariance(QuadratureSystem.from_multitrap(single), 'cavity', rectangular_filter(100*kHz, 30*kHz), η=0.0)
    np.testing.assert_allclose(V[:2, :2], np.eye(2), atol=1e-12)
    np.testing.assert_allclose(V[:2, 2:], 0, atol=1e-12)


def cascaded_covariance(system, cavity, center, width, η=1.0, modes=None):
    """V of (filter mode, *modes) from the virtual filter cavity, in the order of output_mode_covariance"""
    cascaded = cascade_lorentzian_filter(system, cavity, center, width, η=η)
    labels = ['filter', *([label for label in system.labels if label != cavity] if modes is None else modes)]
    order = np.ravel([cascaded.quadrature_indices(label) for label in labels])
    return cascaded.steady_state_covariance()[np.ix_(order, order)]


def test_cascaded_filter_cavity_equals_frequency_integration(deplano):
    """
    Two independent routes to the same Lorentzian-filtered output mode
    """
    center, width = -106*kHz, 25*kHz
    V_cascaded = cascaded_covariance(deplano, 'B', center, width, η=0.283, modes=['x1', 'y1'])
    V_integrated = output_mode_covariance(deplano, 'B', lorentzian_filter(center, width), η=0.283, modes=['x1', 'y1'])
    np.testing.assert_allclose(V_integrated, V_cascaded, rtol=0, atol=1e-11)
    assert is_physical(V_cascaded)


def shelf_system(pressure):
    """
    Two particles x two axes in the default cavity and tweezers: mechanical lines 94 Hz to 2.8 kHz wide around 290 kHz
    """
    mtrap = MultiTrap(num_traps=2, Cartesian_axes_per_trap=2, φn_dict={1: 0.0, 2: 30*degrees},
                      cavity_kwargs=DEFAULT_cavity_kwargs, gas_kwargs=dict(DEFAULT_gas_kwargs, P=pressure))
    return QuadratureSystem.from_multitrap(mtrap), mtrap.dimensions['x1'].Ω


def exact_window_variance(system, cavity, center, width):
    """
    〈Q_ξ²〉 = 〈P_ξ²〉 of a flat window that does not overlap with its mirror image, in closed form

    With the partial fractions a_out(ω) = [Σ_j p_j/(−iω − λ_j) − p_in]·w(ω) over the eigenvalues λ_j of A, the photon flux in
    the window needs only ∫dω/(−iω − λ_j) and ∫dω/((−iω − λ_j)*(−iω − λ_k)), which are logarithms.
    """
    κ, columns = system.cavities[cavity]
    λ, R = np.linalg.eig(system.A)
    a = np.array([0.5, 0.5j])                                                            # a = (Q + iP)/2
    p = np.sqrt(κ) * (a @ R[list(system.quadrature_indices(cavity))])[:, None] * (np.linalg.inv(R) @ system.B)
    p_in = np.zeros(system.B.shape[1], dtype=complex)
    p_in[list(columns)] = a
    ω = np.array([center - width/2, center + width/2])
    single = 1j * np.diff(np.log(-1j*ω - λ[:, None]))[:, 0]
    double = -(single.conj()[:, None] + single) / (λ.conj()[:, None] + λ)
    N = system.N
    flux = np.sum(double * (p.conj() @ N @ p.T)) - 2*np.real(single @ p @ N @ p_in.conj()) + width * (p_in.conj() @ N @ p_in)
    return 2 * np.real(flux) / width


@pytest.mark.parametrize('pressure', [1e-6*mbar, 1e-9*mbar])
def test_default_quadrature_resolves_lines_much_narrower_than_the_filter(pressure):
    """The defaults of both functions against the exact cascade (Lorentzian filter) and the exact integral (flat window)"""
    system, Ω = shelf_system(pressure)
    V = output_mode_covariance(system, 'cavity', lorentzian_filter(-Ω, 20*kHz))
    V_cascaded = cascaded_covariance(system, 'cavity', -Ω, 20*kHz)
    np.testing.assert_allclose(V, V_cascaded, rtol=0, atol=1e-10*np.abs(V_cascaded).max())
    assert is_physical(V)
    assert log_negativity(V) == pytest.approx(log_negativity(V_cascaded), abs=1e-9)
    assert log_negativity(V) == pytest.approx(0.2581 if pressure == 1e-9*mbar else 0, abs=1e-4)

    widths = np.array([4, 40, 150])*kHz
    scan = rectangular_filter_scan(system, 'cavity', -Ω, widths, warn_noncausal=False)
    for width, V_scan in zip(widths, scan):
        V_window = output_mode_covariance(system, 'cavity', rectangular_filter(-Ω, width), warn_noncausal=False)
        exact = exact_window_variance(system, 'cavity', -Ω, width)
        for V in (V_window, V_scan):
            np.testing.assert_allclose(np.diag(V)[:2], exact, rtol=1e-11)
        np.testing.assert_allclose(V_scan, V_window, rtol=0, atol=1e-11*np.abs(V_window).max())


def test_quadrature_with_a_filter_that_matches_the_cavity_or_an_undamped_line():
    """The poles of filter and cavity may coincide, and a line may be narrower than floating-point numbers can resolve"""
    with warnings.catch_warnings():
        warnings.simplefilter('error', RuntimeWarning)
        for heating in (3*kHz, 0.1):                     # damping rates of 3e-4 and 2e-9 /s; the empty cavity's output is vacuum
            idle = toy_multitrap(dict(x1=110*kHz), dict(x1=0.0), dict(x1=heating), -100*kHz, κ=58*kHz)
            V = output_mode_covariance(QuadratureSystem.from_multitrap(idle), 'cavity', lorentzian_filter(100*kHz, 58*kHz), modes=[])
            np.testing.assert_allclose(V, np.eye(2), atol=1e-12)


@pytest.mark.parametrize('center_2, width, η, overlap', [(110, 30, 1.0, 0.1351), (110, 200, 1.0, 0.6727), (-98, 30, 0.3, 0.2785)])
def test_two_filters_on_one_cavity_warn_with_their_overlap(center_2, width, η, overlap):
    """
    The output of an empty cavity is vacuum, so two independent modes of it have V = 1; two filters that both receive the
    whole field have [a_1, a_2†] = η·√(γ_1·γ_2)/((γ_1 + γ_2)/2 + i(c_1 - c_2)) instead of 0, and V - 1 is just this overlap
    """
    idle = QuadratureSystem.from_multitrap(toy_multitrap(dict(x1=110*kHz), dict(x1=0.0), dict(x1=0.1*kHz), -110*kHz))
    assert η * width / np.hypot(width, -110 - center_2) == pytest.approx(overlap, abs=1e-4)
    one = cascade_lorentzian_filter(idle, 'cavity', -110*kHz, width*kHz, η, label='first')
    message = rf"filter 'first', and their modes overlap: \|\[a_1, a_2†\]\| = {overlap:.2g}"
    with pytest.warns(LevisimWarning, match=message):
        two = cascade_lorentzian_filter(one, 'cavity', center_2*kHz, width*kHz, η, label='second')
    with pytest.warns(LevisimWarning, match=message):
        V = output_mode_covariance(one, 'cavity', lorentzian_filter(center_2*kHz, width*kHz), η, modes=['first'])
    order = np.ravel([two.quadrature_indices(label) for label in ('second', 'first')])
    np.testing.assert_allclose(two.steady_state_covariance()[np.ix_(order, order)], V, rtol=0, atol=1e-12)
    assert np.linalg.norm(V[:2, 2:], 2) == pytest.approx(overlap, abs=1e-4)


def test_filters_on_different_cavities_or_far_apart_are_independent(deplano):
    with warnings.catch_warnings():
        warnings.simplefilter('error', LevisimWarning)
        red = cascade_lorentzian_filter(deplano, 'B', 106*kHz, 2*kHz, label='anti-Stokes')
        cascade_lorentzian_filter(red, 'B', -106*kHz, 2*kHz, label='Stokes')                    # overlap 0.9 %
        one = cascade_lorentzian_filter(deplano, 'A', 106*kHz, 25*kHz, label='anti-Stokes')
        cascade_lorentzian_filter(one, 'B', -106*kHz, 25*kHz, label='Stokes')
        with pytest.raises(ValueError, match='same label'):
            cascade_lorentzian_filter(one, 'B', -106*kHz, 25*kHz, label='anti-Stokes')


def test_rectangular_scan_equals_direct_integration(deplano):
    widths = np.array([20, 27.5, 35, 50]) * kHz
    scan = rectangular_filter_scan(deplano, 'B', -106*kHz, widths, η=0.283, modes=['x1', 'y1'])
    for V, width in zip(scan, widths):
        direct = output_mode_covariance(deplano, 'B', rectangular_filter(-106*kHz, width), η=0.283, modes=['x1', 'y1'])
        np.testing.assert_allclose(V, direct, rtol=0, atol=1e-11)


def test_deplano2026_supplement_example():
    """
    Eq. (S45) of the supplement: V for (Q_ξ, P_ξ, x_b, p_b) of the propagating B mode (flat window of 40 kHz
    centred at −Ω_b) and the bright mode, to the two decimals printed there. The gas and the recoil of the paper diffuse the
    momentum only, which is brownian_bath=True.
    """
    system = deplano_system(brownian_bath=True)
    assert system.largest_growth_rate() < 0
    T, Ωb = bright_mode_transform()
    V = T @ output_mode_covariance(system, 'B', rectangular_filter(-Ωb, 40*kHz), η=0.283, modes=['x1', 'y1'], warn_noncausal=False) @ T.T
    np.testing.assert_allclose(V, S45_MATRIX, rtol=0, atol=0.005)
    ν_minus = partially_transposed_symplectic_eigenvalues(V, (0,)).min()
    assert 0.87 < ν_minus < 0.9


def test_unstable_system_raises():
    blue = toy_multitrap(dict(x1=110*kHz), dict(x1=9*kHz), dict(x1=3*kHz), 110*kHz)
    with pytest.raises(ValueError, match='unstable'):
        output_mode_covariance(QuadratureSystem.from_multitrap(blue), 'cavity', rectangular_filter(-110*kHz, 30*kHz))


def test_a_system_without_the_noise_of_its_damping_warns():
    """A mode of damping rate γ needs the diffusion γ in the vacuum; half of it leads to V = ½, which no state has"""
    damped = QuadratureSystem(A=-0.5*kHz*np.eye(2), B=np.sqrt(kHz)*np.eye(2), N=0.5*np.eye(2), labels=['b'])
    with pytest.warns(LevisimWarning, match='ν_min = 0.5'):
        damped.steady_state_covariance()


def test_overlapping_mirror_support_preserves_vacuum_shot_noise():
    """Overlapping support/mirror (|center| < width/2) keeps raw breakpoints so empty cavity stays V_ff = I."""
    idle = toy_multitrap(dict(x1=150*kHz), dict(x1=0.0), dict(x1=10.0), -150*kHz, κ=60*kHz)
    sys = QuadratureSystem.from_multitrap(idle)
    V = output_mode_covariance(sys, 'cavity', rectangular_filter(19*kHz, 40*kHz), warn_noncausal=False)
    np.testing.assert_allclose(V[:2, :2], np.eye(2), atol=1e-12)
    np.testing.assert_allclose(V[:2, 2:], 0.0, atol=1e-12)


def test_noncausal_rectangular_filter_warns_with_intracavity_modes():
    """Non-causal rectangular_filter warns when combined with equal-time intracavity modes; causal Lorentzian does not."""
    red = toy_multitrap(dict(x1=150*kHz), dict(x1=-15*kHz), dict(x1=10.0), -150*kHz, κ=60*kHz)
    sys = QuadratureSystem.from_multitrap(red)

    with pytest.warns(LevisimWarning, match='non-causal'):
        output_mode_covariance(sys, 'cavity', rectangular_filter(150*kHz, 40*kHz))

    with pytest.warns(LevisimWarning, match='non-causal'):
        rectangular_filter_scan(sys, 'cavity', 150*kHz, [40*kHz])

    # Causal Lorentzian filter and explicit warn_noncausal=False emit no non-causal warning
    with warnings.catch_warnings():
        warnings.simplefilter('error', LevisimWarning)
        V_lor = output_mode_covariance(sys, 'cavity', lorentzian_filter(150*kHz, 40*kHz))
        assert is_physical(V_lor)
        output_mode_covariance(sys, 'cavity', rectangular_filter(150*kHz, 40*kHz), warn_noncausal=False)
        rectangular_filter_scan(sys, 'cavity', 150*kHz, [40*kHz], warn_noncausal=False)
