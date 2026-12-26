"""
Gaussian states of bosonic modes, described by their covariance matrices

Everything here acts on covariance matrices (plain numpy arrays), so it applies equally to the
mechanical modes of a `MultiTrap`, to its cavity mode, or to any other set of bosonic modes.

Conventions (the same as levisim's light quadratures A = a† + a, P = i(a† - a))::

    quadratures per mode      X = b + b†,  P = i(b† - b),  so [X, P] = 2i
    quadrature ordering       u = (X1, P1, X2, P2, ...)
    covariance matrix         V_ij = ½〈{Δu_i, Δu_j}〉, so the vacuum is the identity matrix
    uncertainty principle     V + iΩ ≥ 0, i.e. every symplectic eigenvalue ν ≥ 1
    logarithms                natural, so a two-mode squeezed vacuum S(r)|0,0〉 has E_N = 2r

The entanglement measure used throughout levisim is the logarithmic negativity E_N, computed
from the symplectic spectrum of the partially transposed covariance matrix. For two modes the
positivity of the partial transpose (PPT) is necessary AND sufficient for separability of a
Gaussian state (Simon, PRL 84, 2726 (2000)), so E_N > 0 if and only if the state is entangled
(up to rounding errors, for which `is_entangled` allows).
The other quantities here (Duan and Hillery-Zubairy witnesses, mutual information, discord,
purity) are provided because they are often used in its place; their docstrings say what each of
them misses.

A matrix that violates the uncertainty principle belongs to no state, and its "entanglement" is an
artefact: everything here that judges a state (entanglement, purity, entropies, witnesses) warns
about it. The usual reasons are another convention (vacuum = 1/2) and a model without the noise
that its couplings or damping require.

References
----------
- A. Serafini, *Quantum Continuous Variables* (CRC Press, 2017/2023), Ch. 3 (*Gaussian States*)
  & Ch. 7 (*Entanglement of CV Systems*)
- C. Weedbrook et al., *Rev. Mod. Phys.* **84**, 621 (2012)
- R. Simon, *Phys. Rev. Lett.* **84**, 2726 (2000)
- G. Vidal & R. F. Werner, *Phys. Rev. A* **65**, 032314 (2002); M. B. Plenio, *Phys. Rev. Lett.*
  **95**, 090503 (2005)
- L.-M. Duan, G. Giedke, J. I. Cirac & P. Zoller, *Phys. Rev. Lett.* **84**, 2722 (2000)
- M. Hillery & M. S. Zubairy, *Phys. Rev. Lett.* **96**, 050503 (2006)
- G. Adesso & A. Datta, *Phys. Rev. Lett.* **105**, 030501 (2010)
"""
import warnings

import numpy as np

from scipy.linalg import block_diag
from scipy.optimize import minimize

from levisim.core.warnings import LevisimWarning, user_stacklevel


__all__ = [
    'symplectic_form',
    'symplectic_eigenvalues',
    'is_physical',
    'reduced_covariance',
    'partial_transpose',
    'partially_transposed_symplectic_eigenvalues',
    'log_negativity',
    'negativity',
    'is_entangled',
    'mean_phonon_numbers',
    'symplectic_occupations',
    'phonon_moments',
    'purity',
    'von_neumann_entropy',
    'mutual_information',
    'gaussian_discord',
    'duan_criterion',
    'optimised_duan_criterion',
    'hillery_zubairy_ratio',
    'local_rotation',
    'common_phase_averaged',
    'rotate_transverse_axes',
    'two_mode_squeezed_vacuum',
    'thermal_covariance',
    'squeezed_thermal_covariance',
    'direct_sum',
]


# ----------------------------------------------------------------------------------------------
# SYMPLECTIC STRUCTURE
# ----------------------------------------------------------------------------------------------
def symplectic_form(num_modes):
    """
    Ω = ⊕ [[0, 1], [-1, 0]], so that [u_i, u_j] = 2iΩ_ij
    """
    return np.kron(np.eye(num_modes), np.array([[0, 1], [-1, 0]]))


def _modes_of(V):
    num_quadratures = np.shape(V)[0]
    if num_quadratures % 2 != 0:
        raise ValueError(f'covariance matrix has odd dimension {num_quadratures}')
    return num_quadratures // 2


def symplectic_eigenvalues(V):
    """
    The symplectic eigenvalues ν_k of a covariance matrix, sorted in ascending order

    They are the moduli of the eigenvalues of iΩV, which come in pairs ±ν_k. For positive-definite
    symmetric V, the Hermitian similarity i LᵀΩL (with V = L Lᵀ) yields the exact spectrum via
    `eigvalsh`. A physical state has every ν_k ≥ 1, with equality for every mode only if pure.
    """
    num_modes = _modes_of(V)
    V = np.asarray(V, dtype=float)
    diag = np.diag(V)
    if np.array_equal(V, np.diag(diag)):
        return np.sort(np.sqrt(np.abs(diag[0::2] * diag[1::2])))
    Ω = symplectic_form(num_modes)
    try:
        L = np.linalg.cholesky(0.5 * (V + V.T))
        return np.linalg.eigvalsh(1j * (L.T @ Ω @ L))[num_modes:]
    except np.linalg.LinAlgError:
        eigenvalues = np.linalg.eigvals(1j * Ω @ V)
        return np.sort(np.abs(eigenvalues))[::2]


def _rounding_error(V):
    """
    Bound on the relative rounding error of the symplectic eigenvalues of V: ten times ε·cond(V), with ε = 2.2e-16

    Strong squeezing next to a warm or anti-squeezed quadrature makes it large: 2e-9 at 30 dB, 2e-7 at 40 dB.
    """
    return 10 * np.finfo(float).eps * np.linalg.cond(V)


def is_physical(V, tolerance=1e-9):
    """
    True if V is symmetric, positive definite and satisfies the uncertainty principle

    `tolerance` is the largest difference between V_ij and V_ji relative to the largest entry of V (or to 1,
    the vacuum), and how far a symplectic eigenvalue may be below 1, in addition to its relative rounding
    error of about 2e-15·cond(V).
    """
    V = np.asarray(V, dtype=float)
    if not np.allclose(V, V.T, rtol=0, atol=tolerance * max(1, np.abs(V).max())):
        return False
    if np.min(np.linalg.eigvalsh(V)) <= 0:
        return False
    return bool(symplectic_eigenvalues(V).min() * (1 + _rounding_error(V)) >= 1 - tolerance)


def _warn_unphysical(V, reason=(
    'The vacuum is the identity matrix here, so double a matrix whose vacuum is 1/2; a model leads here if it lacks a noise'
    ' that its couplings or its damping require.'
)):
    """
    Warns if V (or one of a stack of covariance matrices) has a symplectic eigenvalue below 1, and returns whether it did

    The tolerance of 1e-9·max(1, |V|) is far above the errors with which hot or strongly squeezed states are known.
    """
    V = np.asarray(V, dtype=float).reshape(-1, *np.shape(V)[-2:])
    V = V[np.isfinite(V).all(axis=(-2, -1))]
    ν_min = np.abs(np.linalg.eigvals(symplectic_form(V.shape[-1] // 2) @ V)).min(axis=-1)
    unphysical = ν_min[ν_min < 1 - 1e-9 * np.maximum(1, np.abs(V).max(axis=(-2, -1)))]
    if len(unphysical) == 0:
        return False
    warnings.warn(
        f'no quantum state has this covariance matrix: its smallest symplectic eigenvalue is ν_min = {unphysical.min():.6g}, and the'
        f' uncertainty principle requires 1 or more. Entanglement, purity and entropies of it are not physical. {reason}',
        LevisimWarning, stacklevel=user_stacklevel(),
    )
    return True


def reduced_covariance(V, modes):
    """
    Covariance matrix of a subset of the modes (the partial trace of a Gaussian state), also for a
    stack of covariance matrices (times, n, n)
    """
    indices = np.ravel([[2*m, 2*m + 1] for m in modes])
    return np.asarray(V)[(..., *np.ix_(indices, indices))]


def partial_transpose(V, modes=(0,)):
    """
    Covariance matrix after partial transposition of the given modes

    Transposition is time reversal, P → -P, on the transposed modes only.
    """
    flip = np.ones(2 * _modes_of(V))
    for m in modes:
        flip[2*m + 1] = -1
    return flip[:, None] * np.asarray(V, dtype=float) * flip[None, :]


def partially_transposed_symplectic_eigenvalues(V, modes=(0,)):
    """
    Symplectic eigenvalues ν̃_k of the partially transposed covariance matrix

    The state is PPT (and, for 1 × N mode bipartitions, separable) if and only if every ν̃_k ≥ 1.
    """
    return symplectic_eigenvalues(partial_transpose(V, modes))


# ----------------------------------------------------------------------------------------------
# ENTANGLEMENT
# ----------------------------------------------------------------------------------------------
def log_negativity(V, modes=(0,)):
    """
    Logarithmic negativity E_N of the bipartition (modes | all other modes)

    E_N = Σ_k max(0, -ln ν̃_k)

    For two modes only the smallest ν̃_- can drop below 1, so E_N = max(0, -ln ν̃_-). It is an
    entanglement monotone (Plenio, PRL 95, 090503 (2005)), an upper bound on the distillable
    entanglement, additive, and invariant under local unitaries such as the free rotation of
    each mode at its own frequency. For separable states it is 0 up to the rounding error of ν̃,
    about ε·cond(V): 1e-10 at 30 dB of squeezing, 1e-8 at 40 dB. Whether a state is entangled is the question
    for `is_entangled`.
    [·]
    """
    _warn_unphysical(V)
    return _log_negativity(V, modes)


def _log_negativity(V, modes):
    ν_tilde = partially_transposed_symplectic_eigenvalues(V, modes)
    return float(np.sum(np.maximum(0.0, -np.log(ν_tilde))))


def negativity(V, modes=(0,)):
    """
    Negativity N = (exp(E_N) - 1)/2, the absolute sum of the negative eigenvalues of ρ^{T_A}
    [·]
    """
    return float((np.exp(log_negativity(V, modes)) - 1) / 2)


def is_entangled(V, modes=(0,), tolerance=1e-12):
    """
    PPT test: True if any partially transposed symplectic eigenvalue is below 1 by more than
    `tolerance` and by more than its rounding error (about 2e-15·cond(V) of it)
    """
    _warn_unphysical(V)
    ν_tilde = partially_transposed_symplectic_eigenvalues(V, modes)
    return bool(ν_tilde.min() * (1 + _rounding_error(V)) < 1 - tolerance)


# ----------------------------------------------------------------------------------------------
# OCCUPATIONS, PURITY, ENTROPY, CORRELATIONS
# ----------------------------------------------------------------------------------------------
def mean_phonon_numbers(V):
    """
    〈b_j†b_j〉 for each mode (zero mean assumed), including any local squeezing energy
    [·]
    """
    V = np.asarray(V, dtype=float)
    diagonal = np.diag(V)
    return (diagonal[0::2] + diagonal[1::2]) / 4 - 0.5


def symplectic_occupations(V):
    """
    Effective thermal occupation of each mode on its own, from 2n + 1 = √det(V_j)

    This is the occupation that sets the purity of each reduced state, and is what Deplano et
    al., Nat. Commun. 16, 4215 (2025) quote as n_x, n_y.
    [·]
    """
    return np.array([
        (np.sqrt(np.linalg.det(reduced_covariance(V, [m]))) - 1) / 2 for m in range(_modes_of(V))
    ])


def phonon_moments(V):
    """
    Normally ordered second moments (N, M) with N_jk = 〈b_j†b_k〉 and M_jk = 〈b_j b_k〉

    b_j = (X_j + iP_j)/2. The commutator [X_j, P_j] = 2i only contributes on the diagonal.
    """
    V = np.asarray(V, dtype=float)
    num_modes = _modes_of(V)
    X, P = slice(0, None, 2), slice(1, None, 2)
    VXX, VPP, VXP, VPX = V[X, X], V[P, P], V[X, P], V[P, X]
    N = (VXX + VPP + 1j*(VXP - VPX)) / 4 - 0.5 * np.eye(num_modes)
    M = (VXX - VPP + 1j*(VXP + VPX)) / 4
    return N, M


def purity(V):
    """
    Tr(ρ²) = 1/√det(V)
    [·]
    """
    _warn_unphysical(V)
    return float(1 / np.sqrt(np.linalg.det(np.asarray(V, dtype=float))))


def _entropy_function(ν):
    """
    g(ν) = (n+1) ln(n+1) - n ln n with n = (ν-1)/2, and g = 0 for ν ≤ 1

    Written as ln(1+n) + n ln(1+1/n), because the difference of the two terms loses 1e-16·n ln n.
    """
    n = np.maximum(np.asarray(ν, dtype=float) - 1, 0) / 2
    return np.log1p(n) + n * np.log1p(1 / np.where(n > 0, n, np.inf))


def von_neumann_entropy(V):
    """
    S(ρ) = Σ_k g(ν_k) over the symplectic eigenvalues
    [nats]
    """
    _warn_unphysical(V)
    return _entropy(V)


def _entropy(V):
    return float(np.sum(_entropy_function(symplectic_eigenvalues(V))))


def mutual_information(V, modes_A=(0,), modes_B=None):
    """
    I(A:B) = S(A) + S(B) - S(AB)

    Counts classical AND quantum correlations, so it is positive for separable states too.
    [nats]
    """
    num_modes = _modes_of(V)
    if modes_B is None:
        modes_B = [m for m in range(num_modes) if m not in modes_A]
    V_AB = reduced_covariance(V, list(modes_A) + list(modes_B))
    _warn_unphysical(V_AB)
    S_A = _entropy(reduced_covariance(V, modes_A))
    S_B = _entropy(reduced_covariance(V, modes_B))
    return float(S_A + S_B - _entropy(V_AB))


def gaussian_discord(V, measured_mode=1):
    """
    Gaussian quantum discord of a two-mode state, for Gaussian measurements on `measured_mode`

    ``D = g(b) - g(ν_-) - g(ν_+) + g(√ε)``, Adesso & Datta, PRL 105, 030501 (2010). Local operations bring V
    to blocks a·1 and b·1 (measured) with the correlations ``c ≥ |d|`` of X with X and P with P. A measurement
    that projects on states of covariance diag(λ, 1/λ) then leaves the other mode with the determinant
    ε(λ) = (a - c²/(b + λ))·(a - d²/(b + 1/λ)), whose minimum is at λ = 0 (homodyne detection of X) or at
    the root of a quadratic equation. Discord is positive for almost every correlated state,
    separable ones included, so it does not witness entanglement (Ferraro et al., PRA 81,
    052318 (2010)). It reproduces Deplano et al. (2025)'s published D_X|Y and D_Y|X.
    [nats]
    """
    V = np.asarray(V, dtype=float)
    if V.shape != (4, 4):
        raise ValueError('gaussian_discord is defined here for two modes')
    _warn_unphysical(V)
    if measured_mode == 0:
        swap = np.array([2, 3, 0, 1])
        V = V[np.ix_(swap, swap)]
    α, β, γ = V[:2, :2], V[2:, 2:], V[:2, 2:]
    if not np.any(γ):
        return 0.0
    a, b = np.sqrt(np.linalg.det(α)), np.sqrt(np.linalg.det(β))
    # c and d in units of √(ab)
    c, d = np.linalg.svd(
        np.linalg.solve(np.linalg.cholesky(α), np.linalg.solve(np.linalg.cholesky(β), γ.T).T), compute_uv=False)
    p, q = a*b*max(1 - c**2, 0.0), a*b*max(1 - d**2, 0.0)       # ab - c² ≤ ab - d²
    # dε/dλ ∝ u·λ² + 2v·λ + w with v ≥ 0. If w ≥ 0, no λ gives less than ε(0) ≤ ε(∞); if w < 0, u is positive
    u, v, w = a*q*(1 + b**2) - b*(a**2 + p*q), a*b*(q - p), b*(a**2 + p*q) - a*p*(1 + b**2)
    λ = 0.0 if w >= 0 else -w / (v + np.sqrt(v**2 - u*w))
    ε = (p + a*λ) / (b + λ) * (a + q*λ) / (1 + b*λ)
    return float(_entropy_function(b) + _entropy_function(np.sqrt(ε))) - _entropy(V)


# ----------------------------------------------------------------------------------------------
# WITNESSES THAT ARE ONLY SUFFICIENT
# ----------------------------------------------------------------------------------------------
def local_rotation(V, angles):
    """
    Rotates each mode's quadratures by its angle θ_j, i.e. applies b_j → b_j·exp(-iθ_j)

    This is free evolution for a time θ_j/Ω_j: X → X cos θ + P sin θ, P → P cos θ - X sin θ.
    """
    blocks = [np.array([[np.cos(θ), np.sin(θ)], [-np.sin(θ), np.cos(θ)]]) for θ in angles]
    R = np.zeros((2*len(blocks), 2*len(blocks)))
    for m, block in enumerate(blocks):
        R[2*m:2*m + 2, 2*m:2*m + 2] = block
    return R @ np.asarray(V, dtype=float) @ R.T


def duan_criterion(V, θ1=0.0, θ2=0.0, a=1.0):
    """
    Duan et al., PRL 84, 2722 (2000) inequality for one choice of local quadratures and weight

    u = a·X1(θ1) + X2(θ2)/a,  v = a·P1(θ1) - P2(θ2)/a
    Every separable state has Var(u) + Var(v) ≥ 2(a² + 1/a²) in these units.

    Returns the ratio (Var u + Var v) / 2(a² + 1/a²); a value below 1 proves entanglement, but
    a value above 1 proves nothing, because the criterion is only sufficient. With fixed lab
    quadratures it misses entanglement whose correlations sit in rotated quadratures, which is
    always the case for the time-periodic states of a multi-tone drive.
    [·]
    """
    _warn_unphysical(V)
    return _duan_ratio(V, θ1, θ2, a)


def _duan_ratio(V, θ1, θ2, a):
    W = local_rotation(V, [θ1, θ2])
    u = np.array([a, 0, 1/a, 0])
    v = np.array([0, a, 0, -1/a])
    return float((u @ W @ u + v @ W @ v) / (2 * (a**2 + 1/a**2)))


def optimised_duan_criterion(V, num_starts=12, seed=0):
    """
    Duan ratio minimised over both local rotations and the weight a

    Still only a sufficient criterion: local squeezing is not optimised over, so it can miss
    entanglement that the PPT test (log_negativity) detects. Its verdict (ratio < 1) is exactly
    the Hillery-Zubairy one (hillery_zubairy_ratio > 1); see that docstring.
    Returns (ratio, θ1, θ2, a).
    """
    _warn_unphysical(V)
    rng = np.random.default_rng(seed)

    def objective(p):
        return _duan_ratio(V, p[0], p[1], np.exp(p[2]))

    best = None
    for _ in range(num_starts):
        start = np.array([rng.uniform(0, 2*np.pi), rng.uniform(0, 2*np.pi), rng.normal(0, 0.5)])
        result = minimize(objective, start, method='Nelder-Mead', options=dict(xatol=1e-8, fatol=1e-10, maxiter=4000))
        if best is None or result.fun < best.fun:
            best = result
    θ1, θ2, log_a = best.x
    return float(best.fun), float(θ1 % (2*np.pi)), float(θ2 % (2*np.pi)), float(np.exp(log_a))


def hillery_zubairy_ratio(V):
    """
    ``|〈b1 b2〉|² / (〈b1†b1〉〈b2†b2〉)``, Hillery & Zubairy, PRL 96, 050503 (2006)

    A value above 1 proves entanglement; it is only sufficient, and blind to entanglement that
    is not carried by the pair correlation 〈b1 b2〉.

    It is the same test as optimised_duan_criterion: with u = a·X1 + X2/a, v = a·P1 - P2/a,
    Var(u) + Var(v) = a²(4n1 + 2) + (4n2 + 2)/a² + 8·Re(〈b1 b2〉e^{-i(θ1 + θ2)}), which contains
    neither local squeezing nor the exchange correlation 〈b1†b2〉; minimising over the phases and
    over a gives Var(u) + Var(v) < 2(a² + 1/a²) exactly when ``|〈b1 b2〉|² > n1·n2``.
    [·]
    """
    _warn_unphysical(V)
    N, M = phonon_moments(V)
    n1, n2 = np.real(N[0, 0]), np.real(N[1, 1])
    return float(np.abs(M[0, 1])**2 / (n1 * n2))


# ----------------------------------------------------------------------------------------------
# PHASE REFERENCES AND PARTITIONS
# ----------------------------------------------------------------------------------------------
def common_phase_averaged(V, num_angles=16):
    """
    Averages a two-mode state over a common, unknown phase: b_j → b_j·exp(-iθ) for both modes

    This is what an observer without a phase reference sees, e.g. a time average of a state
    whose pair correlation 〈b1 b2〉 rotates at Ω1 + Ω2, or not knowing the relative phase of two
    drive tones. Pair (two-mode squeezing) correlations average to zero; exchange correlations
    〈b1†b2〉 survive. The averaged state is not Gaussian; this returns its covariance matrix,
    whose PPT test is still a valid (second-moment) separability test for any state.
    """
    angles = 2*np.pi * np.arange(num_angles) / num_angles
    return np.mean([local_rotation(V, [θ, θ]) for θ in angles], axis=0)


def rotate_transverse_axes(V, Ω1, Ω2, φ):
    """
    Covariance matrix of the motion along transverse axes rotated by φ from the principal axes

    Mode 1 and mode 2 must be the motions of ONE particle along orthogonal principal axes with
    frequencies Ω1 and Ω2. Positions and momenta are rotated together (a point transformation),
    and each new axis is renormalised to its rotated trap frequency
    ``Ω1' = √(Ω1² cos²φ + Ω2² sin²φ)``, ``Ω2' = √(Ω1² sin²φ + Ω2² cos²φ)`` via ``S_new⁻¹``;
    local renormalisation is symplectic and does not change entanglement, while keeping the
    output well-conditioned and restoring ``rotate_transverse_axes(V, Ω1, Ω2, 0) == V``.

    Because the two zero-point widths differ when Ω1 ≠ Ω2, the trap's product ground state looks
    entangled along rotated axes - exactly E_N = ½|ln(Ω1/Ω2)| at 45° - so 'x-y entanglement' is
    only meaningful for a stated partition, normally the principal axes.
    """
    c, s = np.cos(φ), np.sin(φ)
    Ω1_new = np.hypot(Ω1 * c, Ω2 * s)
    Ω2_new = np.hypot(Ω1 * s, Ω2 * c)
    # Build M = S_new^{-1} @ R @ S directly from frequency ratios so that φ = 0 is bit-exact I_4
    r11, r12 = np.sqrt(Ω1_new / Ω1), np.sqrt(Ω1_new / Ω2)
    r21, r22 = np.sqrt(Ω2_new / Ω1), np.sqrt(Ω2_new / Ω2)
    M = np.array([
        [c * r11, 0.0, s * r12, 0.0],
        [0.0, c / r11, 0.0, s / r12],
        [-s * r21, 0.0, c * r22, 0.0],
        [0.0, -s / r21, 0.0, c / r22],
    ])
    return M @ np.asarray(V, dtype=float) @ M.T


# ----------------------------------------------------------------------------------------------
# REFERENCE STATES
# ----------------------------------------------------------------------------------------------
def two_mode_squeezed_vacuum(r, θ=0.0):
    """
    Covariance matrix of the two-mode squeezed vacuum with squeezing r and pair phase θ

    〈b1 b2〉 = exp(iθ)·sinh(r)·cosh(r); E_N = 2r and ν̃_- = exp(-2r).
    """
    c, s = np.cosh(2*r), np.sinh(2*r)
    V = np.array([
        [c, 0, s, 0],
        [0, c, 0, -s],
        [s, 0, c, 0],
        [0, -s, 0, c],
    ])
    return local_rotation(V, [-θ/2, -θ/2])


def thermal_covariance(occupations):
    """
    Product of thermal states with the given mean occupations
    """
    occupations = np.asarray(occupations, dtype=float)
    if np.any(occupations < 0):
        raise ValueError(f'thermal occupations cannot be negative: {occupations}')
    return np.diag(np.repeat(2*occupations + 1, 2))


def squeezed_thermal_covariance(n, r=0.0, θ=0.0):
    """
    Covariance matrix of one mode in a squeezed thermal state S(r, θ)·ρ_th(n)·S(r, θ)†

    V = (2n + 1)·R(θ)·diag(e^(-2r), e^(2r))·R(θ)ᵀ: for θ = 0 and r > 0 the X quadrature is squeezed
    (variance (2n + 1)·e^(-2r)), for r < 0 anti-squeezed; θ rotates the squeezed axis from X towards P.
    A squeezing of D dB (variance ratio 10^(D/10)) is r = D·ln(10)/20, e.g. 15 dB is r = 1.73.
    [·]
    """
    if n < 0:
        raise ValueError(f'the thermal occupation cannot be negative: {n=}')
    R = np.array([[np.cos(θ), -np.sin(θ)], [np.sin(θ), np.cos(θ)]])
    return (2 * n + 1) * R @ np.diag([np.exp(-2 * r), np.exp(2 * r)]) @ R.T


def direct_sum(*covariances):
    """Covariance matrix of a product state, the block-diagonal direct sum of the modes' matrices"""
    return block_diag(*covariances)
