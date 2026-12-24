"""
Gaussian-state tools in levisim.analysis.gaussian_states

Every expected value here is a closed-form result for a reference state, so these tests pin the
conventions (vacuum = identity, natural logarithms, X = b + b†, P = i(b† - b)) as well as the
code. The 'witness' tests document, rather than hide, where the sufficient-only criteria fail.
Generic states (all correlations present) are compared with a direct search or with formulas
written out here.
"""
import warnings

import numpy as np
import pytest
from scipy.linalg import expm
from scipy.optimize import minimize, minimize_scalar

from levisim.core.warnings import LevisimWarning
from levisim.analysis.gaussian_states import (
    common_phase_averaged,
    direct_sum,
    duan_criterion,
    gaussian_discord,
    hillery_zubairy_ratio,
    is_entangled,
    is_physical,
    local_rotation,
    log_negativity,
    mean_phonon_numbers,
    mutual_information,
    negativity,
    optimised_duan_criterion,
    partially_transposed_symplectic_eigenvalues,
    phonon_moments,
    purity,
    reduced_covariance,
    rotate_transverse_axes,
    squeezed_thermal_covariance,
    symplectic_eigenvalues,
    symplectic_occupations,
    thermal_covariance,
    two_mode_squeezed_vacuum,
    von_neumann_entropy,
)


def single_mode_squeezed(r):
    """Squeezed vacuum with Var(X) = exp(-2r)"""
    return np.diag([np.exp(-2*r), np.exp(2*r)])


def beam_splitter(V):
    """50:50 beam splitter acting on both quadratures of a two-mode covariance matrix"""
    s = 1 / np.sqrt(2)
    BS = np.array([[s, 0, s, 0], [0, s, 0, s], [s, 0, -s, 0], [0, s, 0, -s]])
    return BS @ V @ BS.T


@pytest.mark.parametrize('r', [0.05, 0.4, 1.3])
def test_two_mode_squeezed_vacuum_has_log_negativity_2r(r):
    V = two_mode_squeezed_vacuum(r, θ=0.3)
    assert is_physical(V)
    assert np.isclose(partially_transposed_symplectic_eigenvalues(V).min(), np.exp(-2*r))
    assert np.isclose(log_negativity(V), 2*r)
    assert np.isclose(purity(V), 1)


def test_pair_phase_convention():
    """two_mode_squeezed_vacuum(r, θ) has 〈b1 b2〉 = exp(iθ)·sinh(r)·cosh(r)"""
    r, θ = 0.6, 1.1
    N, M = phonon_moments(two_mode_squeezed_vacuum(r, θ))
    assert np.isclose(M[0, 1], np.exp(1j*θ) * np.sinh(r) * np.cosh(r))
    assert np.allclose(np.real(np.diag(N)), np.sinh(r)**2)
    assert np.allclose(mean_phonon_numbers(two_mode_squeezed_vacuum(r, θ)), np.sinh(r)**2)


def test_thermal_states_are_separable_with_no_correlations():
    V = thermal_covariance([0.3, 4.0])
    assert log_negativity(V) == 0
    assert not is_entangled(V)
    assert np.isclose(mutual_information(V), 0)
    assert abs(gaussian_discord(V)) < 1e-12
    assert np.allclose(symplectic_occupations(V), [0.3, 4.0])
    assert np.allclose(symplectic_eigenvalues(V), [1.6, 9.0])


def test_unphysical_matrix_is_rejected():
    assert not is_physical(np.diag([0.5, 0.5, 1, 1]))


@pytest.mark.parametrize('function', [
    log_negativity, negativity, is_entangled, purity, von_neumann_entropy, mutual_information, gaussian_discord,
    duan_criterion, optimised_duan_criterion, hillery_zubairy_ratio,
])
def test_a_matrix_that_is_no_state_warns(function):
    """Two vacua written with the vacuum 1/2 have "E_N = 2 ln 2" and "purity 4"; as a state (vacuum 1) nothing warns"""
    with pytest.warns(LevisimWarning, match='ν_min = 0.5, and the uncertainty principle') as record:
        function(0.5*np.eye(4))
    assert len(record) == 1 and record[0].filename == __file__
    with warnings.catch_warnings():
        warnings.simplefilter('error', LevisimWarning)
        function(two_mode_squeezed_vacuum(0.3))


def test_a_covariance_in_si_units_is_not_physical():
    """〈x²〉 and 〈p²〉 of an fg particle in m² and (kg·m/s)²: ν is far below 1, however ill-conditioned the matrix is"""
    V = np.diag([1e-20, 1e-41, 1e-20, 1e-41])
    assert not is_physical(V)
    with pytest.warns(LevisimWarning, match='ν_min = 3.16228e-31'):
        assert log_negativity(V) > 0


def test_hot_and_strongly_squeezed_states_do_not_warn():
    """The rounding errors of ν_min grow with |V|, and with the squeezing"""
    with warnings.catch_warnings():
        warnings.simplefilter('error', LevisimWarning)
        for r in (0.0, 3.5):                                          # 30 dB
            state = local_rotation(direct_sum(two_mode_squeezed_vacuum(r, 0.4), thermal_covariance([4e8])), [0.3, 0.9, 2.0])
            assert log_negativity(state) == pytest.approx(2*r, rel=1e-5, abs=1e-5)


@pytest.mark.parametrize('dB', [20, 30, 40])
def test_product_states_with_strong_squeezing_are_physical_and_not_entangled(dB):
    r = dB*np.log(10)/20
    for θ in np.linspace(0, 3, 50):
        state = direct_sum(squeezed_thermal_covariance(0.0, r, θ), squeezed_thermal_covariance(0.7, 0.5, 2*θ))
        assert is_physical(state) and not is_entangled(state)
    assert is_entangled(two_mode_squeezed_vacuum(1e-6))


def test_is_physical_rejects_an_asymmetric_matrix():
    """V_ij = V_ji to within `tolerance` times the largest entry, 4.8 here"""
    V = two_mode_squeezed_vacuum(1.0) + np.eye(4)
    V[0, 2] += 1e-5
    assert not is_physical(V)
    assert is_physical(V, tolerance=1e-5)


def test_thermal_occupations_are_not_negative():
    for call in (lambda: thermal_covariance([1.0, -0.1]), lambda: squeezed_thermal_covariance(-0.3, 0.2)):
        with pytest.raises(ValueError, match='cannot be negative'):
            call()


def test_reduced_covariance_of_a_stack():
    stack = np.array([generic_state(3, seed) for seed in (1, 2)])
    np.testing.assert_array_equal(reduced_covariance(stack, [2, 0]), [reduced_covariance(V, [2, 0]) for V in stack])
    np.testing.assert_array_equal(reduced_covariance(stack, [2, 0])[1][:2, 2:], stack[1][4:, :2])


def test_pure_state_discord_and_mutual_information_are_entanglement_entropies():
    V = two_mode_squeezed_vacuum(0.7)
    S = von_neumann_entropy(reduced_covariance(V, [0]))
    assert np.isclose(gaussian_discord(V, measured_mode=1), S)
    assert np.isclose(gaussian_discord(V, measured_mode=0), S)
    assert np.isclose(mutual_information(V), 2*S)


@pytest.mark.parametrize('n', [0.0, 0.5, 3.0])
def test_squeezed_light_on_a_beam_splitter_entangles_only_above_the_thermal_threshold(n):
    """
    Squeezed vacuum and a thermal state of n on a 50:50 beam splitter: ν̃_-² = (2n+1)·exp(-2r),
    so the output is entangled iff exp(2r) > 2n + 1
    """
    threshold = 0.5 * np.log(2*n + 1)
    for r, entangled in [(threshold + 0.05, True), (max(threshold - 0.05, 0.01), n == 0)]:
        V_in = np.zeros((4, 4))
        V_in[:2, :2] = single_mode_squeezed(r)
        V_in[2:, 2:] = (2*n + 1) * np.eye(2)
        V = beam_splitter(V_in)
        assert np.isclose(partially_transposed_symplectic_eigenvalues(V).min(), np.sqrt((2*n + 1) * np.exp(-2*r)))
        assert is_entangled(V) == entangled


def test_log_negativity_is_invariant_under_local_rotations():
    V = beam_splitter(np.diag([np.exp(-1.2), np.exp(1.2), 2.0, 2.0]))
    assert np.isclose(log_negativity(local_rotation(V, [0.4, -2.1])), log_negativity(V))


def test_fixed_quadrature_duan_test_misses_rotated_entanglement():
    """
    The same entangled state, viewed with lab quadratures a quarter-period later, fails the
    fixed-quadrature Duan test; optimising the local phases recovers it, and PPT never misses it
    """
    # for this pair phase u = X1 + X2 and v = P1 - P2 are the ANTI-squeezed combinations
    V = two_mode_squeezed_vacuum(0.5, θ=0.0)
    assert log_negativity(V) > 0.99
    assert duan_criterion(V) > 1
    # half a pair-phase cycle later (θ = π) the same fixed test succeeds
    assert np.isclose(duan_criterion(two_mode_squeezed_vacuum(0.5, θ=np.pi)), np.exp(-1.0))
    ratio, *_ = optimised_duan_criterion(V)
    assert np.isclose(ratio, np.exp(-1.0), atol=1e-6)


def test_hillery_zubairy_ratio_of_two_mode_squeezed_vacuum():
    r = 0.4
    assert np.isclose(hillery_zubairy_ratio(two_mode_squeezed_vacuum(r)), 1 / np.tanh(r)**2)


def test_phase_averaging_destroys_pair_correlations():
    """Without a phase reference a two-mode squeezed state loses all second-order correlations"""
    V = two_mode_squeezed_vacuum(0.8)
    V_averaged = common_phase_averaged(V)
    N, M = phonon_moments(V_averaged)
    assert np.isclose(M[0, 1], 0)
    assert not is_entangled(V_averaged)
    # TMSV has N[0, 1] = 0, so averaging out M[0, 1] leaves a diagonal covariance matrix (Gaussian MI = 0)
    assert np.isclose(mutual_information(V_averaged), 0.0, atol=1e-12)


@pytest.mark.parametrize('ratio', [1.117, 3.0])
def test_rotated_axes_make_the_anisotropic_ground_state_look_entangled(ratio):
    """The principal-axis ground state is a product state, but not along axes at 45° to them"""
    V = np.eye(4)
    assert log_negativity(rotate_transverse_axes(V, ratio, 1.0, 0.0)) == 0
    assert np.isclose(log_negativity(rotate_transverse_axes(V, ratio, 1.0, np.pi/4)), 0.5*np.log(ratio))


def random_two_mode_state(rng):
    """Thermal state → two-mode squeezer → beam splitter → local squeezers → local rotations"""
    V = thermal_covariance(rng.uniform(0, 1.5, size=2))
    r = rng.uniform(0, 1.2)
    c, s = np.cosh(r), np.sinh(r)
    I, Z = np.eye(2), np.diag([1, -1])
    two_mode_squeezer = np.block([[c*I, s*Z], [s*Z, c*I]])
    θ = rng.uniform(0, np.pi)
    beam_splitter_matrix = np.block([[np.cos(θ)*I, np.sin(θ)*I], [-np.sin(θ)*I, np.cos(θ)*I]])
    r1, r2 = rng.normal(0, 0.5, size=2)
    local_squeezers = np.diag([np.exp(-r1), np.exp(r1), np.exp(-r2), np.exp(r2)])
    S = local_squeezers @ beam_splitter_matrix @ two_mode_squeezer
    return local_rotation(S @ V @ S.T, rng.uniform(0, 2*np.pi, size=2))


def test_optimised_duan_and_hillery_zubairy_are_the_same_test():
    """Both see only n_1, n_2 and |<b1 b2>|, so neither sees local squeezing; PPT does"""
    rng = np.random.default_rng(1)
    agree, ppt_only = 0, 0
    for _ in range(30):
        V = random_two_mode_state(rng)
        assert is_physical(V)
        hz = hillery_zubairy_ratio(V)
        if abs(np.log(hz)) < 0.05:
            continue  # too close to the boundary for a numerical optimiser to settle
        duan = optimised_duan_criterion(V)[0]
        assert (duan < 1) == (hz > 1)
        agree += 1
        ppt_only += is_entangled(V) and hz <= 1
    assert agree >= 20
    assert ppt_only > 0


def test_gaussian_discord_pure_measured_mode_is_zero():
    """Pure measured mode (B = det(β) = 1) must return 0.0, not NaN from 0/0"""
    assert gaussian_discord(np.eye(4)) == 0.0
    assert gaussian_discord(np.eye(4), measured_mode=0) == 0.0
    # thermal mode 0 + vacuum mode 1 (measured_mode=1 is pure)
    V_th_vac = thermal_covariance([2.5, 0.0])
    assert gaussian_discord(V_th_vac, measured_mode=1) == 0.0
    assert gaussian_discord(V_th_vac, measured_mode=0) == 0.0
    # squeezed vacuum (still pure, det β = 1) + thermal mode
    V_sq_th = np.zeros((4, 4))
    V_sq_th[:2, :2] = thermal_covariance([1.5])
    V_sq_th[2:, 2:] = single_mode_squeezed(0.9)
    assert gaussian_discord(V_sq_th, measured_mode=1) == 0.0


def test_is_physical_rejects_off_diagonal_heisenberg_violation():
    """
    A symmetric positive-definite matrix whose single-mode blocks satisfy det(V_k) >= 1
    can still violate V + iΩ >= 0 via off-diagonal correlations; is_physical must reject it.
    """
    # Each diagonal block is 2*I_2 (det = 4 >= 1) and the eigenvalues of V are 2 ± 1.8 > 0,
    # while the symplectic eigenvalue is sqrt(2² - 1.8²) = 0.87 < 1.
    c = 1.8
    V = np.array([
        [2.0, 0.0, c, 0.0],
        [0.0, 2.0, 0.0, -c],
        [c, 0.0, 2.0, 0.0],
        [0.0, -c, 0.0, 2.0],
    ])
    assert np.min(np.linalg.eigvalsh(V)) > 0
    assert np.linalg.det(V[:2, :2]) >= 1 and np.linalg.det(V[2:, 2:]) >= 1
    assert symplectic_eigenvalues(V).min() == pytest.approx(np.sqrt(2**2 - c**2), rel=1e-12, abs=0)
    assert not is_physical(V)


def test_three_mode_gaussian_state_invariants():
    """N=3 Gaussian state: physicality, symplectic spectrum, reduced states, and bipartition E_N"""
    r = 0.6
    V_3 = direct_sum(two_mode_squeezed_vacuum(r), thermal_covariance([1.5]))
    assert is_physical(V_3)
    ν = symplectic_eigenvalues(V_3)
    assert len(ν) == 3
    assert np.allclose(ν, [1.0, 1.0, 4.0])
    assert np.isclose(purity(V_3), 1 / 4.0)
    assert np.isclose(log_negativity(V_3, modes=(0,)), 2 * r)
    assert np.isclose(log_negativity(V_3, modes=(2,)), 0.0)
    assert np.isclose(log_negativity(V_3, modes=(0, 1)), 0.0)
    # Mix modes 1 and 2 with a 50:50 beam splitter so mode 2 shares the entanglement
    s = 1 / np.sqrt(2)
    I2 = np.eye(2)
    BS_12 = np.block([
        [I2, np.zeros((2, 2)), np.zeros((2, 2))],
        [np.zeros((2, 2)), s * I2, s * I2],
        [np.zeros((2, 2)), s * I2, -s * I2],
    ])
    V_mixed = BS_12 @ V_3 @ BS_12.T
    assert is_physical(V_mixed)
    assert np.allclose(symplectic_eigenvalues(V_mixed), ν)
    assert np.isclose(von_neumann_entropy(V_mixed), von_neumann_entropy(V_3))
    assert np.isclose(log_negativity(V_mixed, modes=(0,)), 2 * r)


def test_evolve_covariance_preserves_symplectic_invariants_under_unitary_drift():
    """Under Hamiltonian (symplectic) drift with D=0, covariance_evolution preserves ν_k and purity"""
    from levisim.multiphysics.covariance import covariance_evolution
    # Two coupled harmonic oscillators: H = ½(Ω1(X1²+P1²) + Ω2(X2²+P2²)) + g X1 X2
    # Hamilton's equations du/dt = A u with A Ω + Ω A^T = 0
    Ω1, Ω2, g = 1.3, 2.1, 0.4
    A = np.array([
        [0.0, Ω1, 0.0, 0.0],
        [-Ω1, 0.0, -g, 0.0],
        [0.0, 0.0, 0.0, Ω2],
        [-g, 0.0, -Ω2, 0.0],
    ])
    D = np.zeros((4, 4))
    V0 = beam_splitter(np.diag([np.exp(-0.8), np.exp(0.8), 3.0, 3.0]))
    ν0 = symplectic_eigenvalues(V0)
    p0 = purity(V0)
    times = np.linspace(0.0, 5.0, 11)
    trajectory = covariance_evolution(A, D, V0, times)
    for V_t in trajectory:
        assert is_physical(V_t)
        assert np.allclose(symplectic_eigenvalues(V_t), ν0, rtol=1e-11, atol=1e-12)
        assert np.isclose(purity(V_t), p0, rtol=1e-11, atol=0)


# ----------------------------------------------------------------------------------------------
# generic states: independent formulas
# ----------------------------------------------------------------------------------------------
def symplectic_form(num_modes):
    return np.kron(np.eye(num_modes), [[0.0, 1.0], [-1.0, 0.0]])


def generic_state(num_modes, seed):
    """S·diag(ν_k)·Sᵀ with a random symplectic matrix S and ν_k between 1 and 1.6"""
    rng = np.random.default_rng(seed)
    H = rng.normal(size=(2*num_modes, 2*num_modes))
    S = expm(0.25 * symplectic_form(num_modes) @ (H + H.T))
    return S @ np.diag(np.repeat(1 + rng.uniform(0, 0.6, num_modes), 2)) @ S.T


def ν_of(V):
    return np.sort(np.abs(np.linalg.eigvals(symplectic_form(len(V)//2) @ V)))[::2]


def entropy_of(ν):
    n = (np.maximum(ν, 1 + 1e-14) - 1)/2
    return np.sum((n + 1)*np.log(n + 1) - n*np.log(n))


def test_log_negativity_of_two_modes_against_two():
    """E_N sums over every ν̃ below 1; here there are two"""
    V = generic_state(4, seed=3)
    flip = np.array([1, -1, 1, -1, 1, 1, 1, 1])
    ν_tilde = ν_of(V*np.outer(flip, flip))
    assert np.sum(ν_tilde < 1) == 2
    assert log_negativity(V, modes=(0, 1)) == pytest.approx(-np.sum(np.log(ν_tilde[ν_tilde < 1])), rel=1e-9, abs=0)


def test_negativity_of_the_two_mode_squeezed_vacuum():
    """From its Schmidt coefficients √(1 - λ²)·λ^k with λ = tanh r: N = ((Σ c_k)² - 1)/2 = λ/(1 - λ)"""
    r = 0.7
    assert negativity(two_mode_squeezed_vacuum(r, 0.4)) == pytest.approx(np.tanh(r)/(1 - np.tanh(r)), rel=1e-12, abs=0)


def test_mutual_information_of_two_modes_out_of_three():
    V = generic_state(3, seed=5)
    S_A, S_B, S_AB = (entropy_of(ν_of(V[np.ix_(q, q)])) for q in ([0, 1], [2, 3], [0, 1, 2, 3]))
    assert mutual_information(V, (0,), (1,)) == pytest.approx(S_A + S_B - S_AB, rel=1e-9, abs=0)


def discord_by_direct_search(V):
    """
    Discord with the smallest conditional entropy of mode 1 over all pure Gaussian measurements of mode 2: finite squeezing
    exp([[a, b], [b, -a]]), and the limit of homodyne detection of any quadrature u, where V_1|u = A - C·u·uᵀ·Cᵀ/(uᵀ·B·u)
    """
    A, B, C = V[:2, :2], V[2:, 2:], V[:2, 2:]

    def finite(p):
        s = np.hypot(*p)
        a, b = p/max(s, 1e-300)
        s = min(s, 10.0)
        σ = np.cosh(s)*np.eye(2) + np.sinh(s)*np.array([[a, b], [b, -a]])
        return np.linalg.det(A - C @ np.linalg.solve(B + σ, C.T))

    def homodyne(φ):
        u = np.array([np.cos(φ), np.sin(φ)])
        return np.linalg.det(A - np.outer(C @ u, C @ u)/(u @ B @ u))

    φ0 = min(np.linspace(0, np.pi, 361), key=homodyne)
    best = minimize_scalar(homodyne, bounds=(φ0 - 0.02, φ0 + 0.02), method='bounded', options=dict(xatol=1e-12)).fun
    for s in (0.3, 2.0):
        for φ in np.linspace(0, 2*np.pi, 6, endpoint=False):
            start = np.array([s*np.cos(φ), s*np.sin(φ)])
            best = min(best, minimize(finite, start, method='Nelder-Mead', options=dict(xatol=1e-8, fatol=1e-13)).fun)
    return entropy_of(np.sqrt([np.linalg.det(B)])) - entropy_of(ν_of(V)) + entropy_of(np.sqrt([best]))


@pytest.mark.parametrize('c, d', [(1.5, 0.0), (1.5, 0.2), (1.5, -0.4), (1.5, 0.7), (1.5, 0.9), (1.0, 0.9), (1.0, -1.0)])
def test_discord_against_a_direct_search_over_the_measurements(c, d):
    """The best measurement is homodyne detection for the first five states and has a finite squeezing for the last two"""
    V = np.array([[3, 0, c, 0], [0, 3, 0, d], [c, 0, 2, 0], [0, d, 0, 2.0]])
    assert is_physical(V)
    assert gaussian_discord(V, measured_mode=1) == pytest.approx(discord_by_direct_search(V), rel=1e-6, abs=0)
    swapped = V[np.ix_([2, 3, 0, 1], [2, 3, 0, 1])]
    assert gaussian_discord(swapped, measured_mode=0) == pytest.approx(gaussian_discord(V), rel=1e-12, abs=0)


@pytest.mark.parametrize('r, rel', [(2e-6, 1e-4), (5e-5, 1e-6), (1e-3, 1e-8), (0.4, 1e-12)])
def test_discord_of_a_squeezed_vacuum_is_its_entanglement_entropy(r, rel):
    """(1 + n)·ln(1 + n) - n·ln(n) with n = sinh²r; close to the vacuum the state is known to 1e-16/n"""
    n = np.sinh(r)**2
    for mode in (0, 1):
        assert gaussian_discord(two_mode_squeezed_vacuum(r, 0.7), mode) == pytest.approx((1 + n)*np.log1p(n) - n*np.log(n), rel=rel, abs=0)


def test_entropies_of_hot_modes():
    """Two motions at room temperature: S = 1 + ln(n + ½), and a discord of 2.6e-11 between S's of 18.5"""
    n = np.array([4e7, 4.4e7])
    assert von_neumann_entropy(thermal_covariance(n)) == pytest.approx(np.sum(1 + np.log(n + 0.5)), rel=1e-14, abs=0)
    a, b, c = 2*n[0]*np.cos(0.7)**2 + 2*n[1]*np.sin(0.7)**2 + 1, 2*n[0]*np.sin(0.7)**2 + 2*n[1]*np.cos(0.7)**2 + 1, (n[1] - n[0])*np.sin(1.4)
    V = np.kron([[a, c], [c, b]], np.eye(2))
    # g(ν) = 1 + ln(ν/2) for ν >> 1, and a heterodyne measurement leaves the other mode with √ε = a - c²/(b + 1)
    assert gaussian_discord(V) == pytest.approx(np.log1p(c**2 / ((b + 1)*(a*b - c**2))), rel=1e-3, abs=0)
    assert mutual_information(V) == pytest.approx(np.log(a*b / (a*b - c**2)), rel=1e-9, abs=0)


def test_rotated_axes_from_positions_in_metres():
    """x' = x cos φ + y sin φ for a correlated state with Ω1 ≠ Ω2, in units of the zero-point width along x'"""
    Ω1, Ω2, φ = 150.0, 110.0, 0.3
    V = generic_state(2, seed=11)
    x, y = 1/np.sqrt(Ω1), 1/np.sqrt(Ω2)
    c, s = np.cos(φ), np.sin(φ)
    along_1 = (c*x)**2*V[0, 0] + 2*c*s*x*y*V[0, 2] + (s*y)**2*V[2, 2]
    along_2 = (s*x)**2*V[0, 0] - 2*c*s*x*y*V[0, 2] + (c*y)**2*V[2, 2]
    W = rotate_transverse_axes(V, Ω1, Ω2, φ)
    np.testing.assert_allclose([W[0, 0], W[2, 2]], [along_1*np.hypot(Ω1*c, Ω2*s), along_2*np.hypot(Ω1*s, Ω2*c)], rtol=1e-12)


def test_phonon_moments_of_a_beam_splitter_with_a_phase():
    """〈b_j†b_k〉 of two thermal modes n = (2, 0.5) after b → U·b with a complex U"""
    θ, φ = 0.6, 0.9
    U = np.array([[np.cos(θ), np.sin(θ)*np.exp(1j*φ)], [-np.sin(θ)*np.exp(-1j*φ), np.cos(θ)]])
    S = np.kron(U.real, np.eye(2)) + np.kron(U.imag, [[0, -1], [1, 0]])
    N, M = phonon_moments(S @ np.diag([5.0, 5.0, 2.0, 2.0]) @ S.T)
    np.testing.assert_allclose(N, np.conj(U) @ np.diag([2.0, 0.5]) @ U.T, rtol=0, atol=1e-12)
    np.testing.assert_allclose(M, 0, rtol=0, atol=1e-12)


def test_phonon_number_and_occupation_of_a_squeezed_thermal_state():
    """〈b†b〉 = (n + 1/2)·cosh 2r - 1/2 contains the squeezing energy, the thermal occupation n does not"""
    V = squeezed_thermal_covariance(0.3, 0.5, 0.4)
    assert mean_phonon_numbers(V)[0] == pytest.approx(0.8*np.cosh(1.0) - 0.5, rel=1e-12, abs=0)
    assert symplectic_occupations(V)[0] == pytest.approx(0.3, rel=1e-12, abs=0)


def test_duan_criterion_is_one_for_the_vacuum_at_any_weight():
    for a in (0.5, 1.0, 1.7):
        assert duan_criterion(np.eye(4), a=a) == pytest.approx(1.0, rel=1e-12, abs=0)


def test_optimised_duan_criterion_returns_the_angles_and_the_weight_of_its_minimum():
    V = local_rotation(two_mode_squeezed_vacuum(0.6, 0.9) + np.diag([0.4, 0.4, 0, 0]), [0.3, -0.2])
    ratio, θ1, θ2, a = optimised_duan_criterion(V)
    assert duan_criterion(V, θ1, θ2, a) == pytest.approx(ratio, rel=1e-6, abs=0)
    assert abs(np.log(a)) > 0.05 and ratio < duan_criterion(V, θ1, θ2) - 1e-3
