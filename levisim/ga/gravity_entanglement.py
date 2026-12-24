"""
Gravity between two trapped masses: one generator, one carried state, and their pairing

Two equal masses m in harmonic traps of frequency ω, a distance L apart, attract each other with
-Gm²/(L + x_B - x_A). To second order in the displacements this softens each trap and couples the
two positions (Krisnanda, Tham, Paternostro and Paterek, npj Quantum Inf. 6, 12 (2020)):

    H/ħω = ½ (p_A² + p_B²) + ½ (1 - η)(x_A² + x_B²) + η x_A x_B,        η = 2Gm / (ω² L³)

with x and p in units of √(ħ/mω) and √(ħmω). H is quadratic, so the motion is a linear map of the
phase space (x_A, p_A, x_B, p_B) that keeps the symplectic form: an element of Sp(4, R). That group
is the double cover of SO(3, 2), and the geometric algebra Cl(3, 2) holds both halves of the story,
told apart by orientation as numga's articles tell a rate of turning from an angular momentum:

    Generator   Bivector+       a quadratic Hamiltonian: it generates a motion and exponentiates.
                                Four of the ten square to -1 (rotations: the free turning of each
                                phase plane, and the two exchanges that pass motion from one
                                particle to the other) and six to +1 (boosts: the squeezers).
    State       Antibivector-   a Gaussian state, from its covariance matrix: it is carried by the
                                motion and never exponentiated.

The two pair, extrinsic first, to the one number that needs no metric, and the motion is the
rotor's sandwich on what it carries:

    energy = hamiltonian & state                     ⟨H⟩/ħω
    state(t) = R >> state,     R = exp(ωt h)

The coupling η x_A x_B is half an exchange (a rotation, which swaps the states of A and B and
entangles nothing from the vacuum) and half a two-mode squeezer (a boost, which does).

Sizes do need the metric of Cl(3, 2), and with it the symplectic eigenvalues ``ν±`` of a state are
read from the state's size and from the size of its join with itself::

    ν_±² = ¼ (state·state ± |state & state|)

The two particles are entangled when the partial transpose of the state (the momentum of B
reversed: a linear map on states that no rotor performs) has ``ν−`` below the vacuum's ½. The
logarithmic negativity is ``E_N = max(0, -ln 2ν−)``.

For equal particles in equal states the answer is also available in closed form from the two normal
modes (together, at ω; apart, at ω√(1 - 2η)), which `log_negativity` evaluates without loss of
precision down to η of 10⁻³⁰, with heating by momentum diffusion and for masses released from their
traps. Everything is checked against levisim's `MultiTrap` with `NewtonianGravity` and
`levisim.multiphysics.covariance` in tests/test_ga.py.
"""
import warnings

import numpy as np
from numga import NumpyContext
from numga.algebra.algebra import Algebra

from levisim.core.constants import ħ, kB
from levisim.core.warnings import LevisimWarning
from levisim.physics.interactions import G_newton

__all__ = [
    'PHASE_SPACE', 'context', 'J', 'GENERATORS', 'figure_of_merit', 'drift_matrix', 'bivector', 'matrix',
    'Generator', 'State', 'hamiltonian', 'state', 'covariance', 'energy', 'rotor', 'evolve', 'coupling_parts',
    'partial_transpose', 'symplectic_eigenvalues', 'state_log_negativity', 'squeezed_thermal',
    'log_negativity', 'heating_rate', 'gas_wavelength', 'released_entanglement_krisnanda',
]

# Cl(3, 2): vectors a, b, c square to +1 and d, e to -1
PHASE_SPACE = Algebra.from_pqr(3, 2, 0)
context = NumpyContext(PHASE_SPACE, dtype=np.float64)
mv = context.multivector
Generator = PHASE_SPACE.gatype.bivector()                             # Bivector+
State = PHASE_SPACE.gatype.antibivector()                             # Antibivector-

_one, _X, _Z, _E = np.eye(2), np.array([[0.0, 1.0], [1.0, 0.0]]), np.diag([1.0, -1.0]), np.array([[0.0, 1.0], [-1.0, 0.0]])
# the symplectic form on (x_A, p_A, x_B, p_B): dξ/dt = J ∇H
J = np.kron(_one, _E)
# the real 4x4 matrices of the five vectors (the first factor acts on the particle label, the second
# on (x, p)); every product of two of them is a Hamiltonian matrix, M'J + JM = 0
GENERATORS = {
    'a': np.kron(_X, _one), 'b': np.kron(_Z, _one), 'c': np.kron(_E, _E), 'd': np.kron(_E, _X), 'e': np.kron(_E, _Z),
}
# numga's order of the ten bivector blades
_BLADES = ('ab', 'ac', 'bc', 'ad', 'bd', 'cd', 'ae', 'be', 'ce', 'de')
_BLADE_MATRICES = np.array([GENERATORS[name[0]] @ GENERATORS[name[1]] for name in _BLADES])
_BLADE_SQUARES = np.array([np.trace(M @ M) / 4 for M in _BLADE_MATRICES])   # -1: rotation, +1: boost


def figure_of_merit(m, ω, L):
    """
    η = 2Gm/(ω²L³): the gravitational coupling of two masses m a distance L apart, relative to the
    stiffness of their traps
    [·]
    """
    return 2 * G_newton * m / (ω**2 * L**3)


def drift_matrix(η, released=False):
    """
    A in dξ/d(ωt) = A ξ for ξ = (x_A, p_A, x_B, p_B): two traps softened by η and coupled by η x_A x_B.
    released=True switches the traps off and leaves the two masses to gravity alone.
    [·]
    """
    trap = 0.0 if released else 1.0
    hessian = np.array([
        [trap - η, 0.0, η, 0.0],
        [0.0, 1.0, 0.0, 0.0],
        [η, 0.0, trap - η, 0.0],
        [0.0, 0.0, 0.0, 1.0],
    ])
    return J @ hessian


def bivector(M):
    """
    The bivector of Cl(3, 2) whose matrix is the Hamiltonian matrix M (M'J + JM = 0)
    """
    M = np.asarray(M, dtype=float)
    coefficients = np.einsum('kij,...ji->...k', _BLADE_MATRICES, M) / (4 * _BLADE_SQUARES)
    return mv.bivector(coefficients)


def _coefficients(B):
    return (B + mv.bivector(np.zeros(10))).kernel


def matrix(B):
    """
    The 4x4 Hamiltonian matrix of a bivector
    """
    return np.einsum('...k,kij->...ij', _coefficients(B), _BLADE_MATRICES)


def hamiltonian(η, released=False):
    """
    The generator of the motion (`[] Bivector+`): R = exp(ωt h)
    """
    return bivector(drift_matrix(η, released))


def state(σ):
    """
    A covariance matrix σ (..., 4, 4) (vacuum = ½) enters as a state (`[...] Antibivector-`),
    scaled so that `hamiltonian & state` is ⟨H⟩/ħω
    """
    return -2 * bivector(np.asarray(σ, dtype=float) @ np.linalg.inv(J)).dual()


def covariance(ρ):
    """
    The covariance matrix (..., 4, 4) of a state (`[...] Antibivector-`)
    """
    return matrix(-0.5 * ρ.dual_inverse()) @ J


def energy(h, ρ):
    """
    `hamiltonian & state`: the mean energy ⟨H⟩/ħω of the state, with no metric; the motion that h
    generates leaves it unchanged
    [·]
    """
    return (h & ρ).to_array()


def rotor(h, ωt, terms=18):
    """
    R = exp(ωt h) as an even multivector, by a power series in geometric products after halving the
    argument until it is small, then squaring back
    """
    scale = float(np.max(np.abs(_coefficients(h)))) * abs(ωt)
    halvings = max(0, int(np.ceil(np.log2(max(scale, 1e-300)))) + 3)
    step = h * (ωt / 2**halvings)
    R = term = mv.scalar(np.ones(1))
    for k in range(1, terms):
        term = (term * step) * (1.0 / k)
        R = R + term
    for _ in range(halvings):
        R = R * R
    return R


def evolve(ρ, R):
    """
    `R >> state`: the state carried by the motion
    """
    return R >> ρ


def coupling_parts(η):
    """
    The gravitational coupling η x_A x_B split into its rotation and its boost: (exchange, squeeze),
    two bivectors that add up to the bivector of the coupling alone. The exchange squares to a negative
    number and the squeezer to a positive one, each of magnitude (η/2)².
    """
    hessian = np.zeros((4, 4))
    hessian[0, 2] = hessian[2, 0] = η
    coupling = _coefficients(bivector(J @ hessian))
    rotation = np.where(_BLADE_SQUARES < 0, coupling, 0.0)
    return mv.bivector(rotation), mv.bivector(coupling - rotation)


_T = np.diag([1.0, 1.0, 1.0, -1.0])
# partial transpose as a 10x10 map on bivector coefficients: σ → TσT with T reversing p_B
_PARTIAL_TRANSPOSE = np.array([
    np.einsum('kij,ji->k', _BLADE_MATRICES, _T @ (M @ J) @ _T @ np.linalg.inv(J)) / (4 * _BLADE_SQUARES) for M in _BLADE_MATRICES
]).T


def partial_transpose(ρ):
    """
    The state with the momentum of particle B reversed: a linear map on states (it exchanges three
    pairs of their ten parts), not a rotor's sandwich, so not a motion the two particles can make
    """
    reversed_momentum = mv.bivector(_coefficients(-0.5 * ρ.dual_inverse()) @ _PARTIAL_TRANSPOSE.T)
    return -2 * reversed_momentum.dual()


def _symplectic_eigenvalues(ρ, stacklevel):
    size = np.real(ρ.dot(ρ).to_array())
    join = ρ & ρ                                                      # [...] Vector-
    spread = np.sqrt(np.maximum(np.real(join.dot(join).to_array()), 0.0))
    kept = np.min((size - spread) / np.sum(np.square(ρ.kernel), axis=-1))       # above 1e-10, rounding changes E_N by less than 1e-6
    if kept < 1e-10:
        warnings.warn(
            f'the smaller symplectic eigenvalue ν− of this state loses digits to rounding: 4ν−² is a difference of squares, {kept:.0e} of '
            'their size, against 1e-16 in double precision. The state is stretched too far for it (its largest variance is over about 1e5 ν−). '
            'log_negativity(η, ωt, r, n, released=...) gives E_N in closed form, without this loss', LevisimWarning, stacklevel=stacklevel + 1,
        )
    return np.sqrt(np.maximum(size - spread, 0.0)) / 2, np.sqrt(np.maximum(size + spread, 0.0)) / 2


def symplectic_eigenvalues(ρ):
    """
    ``(ν−, ν+)`` of a state, ``ν±² = ¼ (state·state ± |state & state|)``: the state's size and the size
    of its join with itself, both by the metric of Cl(3, 2). A LevisimWarning says when the difference
    loses digits to rounding: once the largest variance is over about 10⁵ ν−, as for r above about 3.
    """
    return _symplectic_eigenvalues(ρ, stacklevel=2)


def state_log_negativity(ρ):
    """
    ``E_N = max(0, -ln 2ν−)`` of the partially transposed state, in nats (a two-mode squeezed vacuum of
    squeezing r has E_N = 2r). For r above about 3, or after a long free flight, ν− loses digits to
    rounding, with a LevisimWarning; `log_negativity` has no such limit.
    [·]
    """
    ν, _ = _symplectic_eigenvalues(partial_transpose(ρ), stacklevel=2)
    with np.errstate(divide='ignore'):                                # ν− = 0: rounded away, as the warning says
        return np.maximum(0.0, -np.log(2 * ν))


def squeezed_thermal(n=0.0, r=0.0):
    """
    One particle's covariance (vacuum = ½): thermal occupation n, position spread squeezed by
    exp(-r) and momentum spread stretched by exp(r), matching `MultiTrap` /
    `levisim.analysis.gaussian_states.squeezed_thermal_covariance`
    """
    return (n + 0.5) * np.diag([np.exp(-2 * r), np.exp(2 * r)])


def heating_rate(Γ, T, ω, spread=None, gas_mass=None):
    """
    D = 2 (Γ/ω) (n_BE(ω, T) + ½) = (Γ/ω) coth(ħω / 2k_B T): the momentum diffusion per unit ωt,
    in units of ħmω, of a thermal bath of damping rate Γ and temperature T (reduces to
    2 (Γ/ω) k_B T / (ħω) in the high-temperature limit k_B T ≫ ħω). Damping itself is left out,
    which holds while Γt ≪ 1.

    Diffusion describes the kicks of the gas only while the particle is spread over less than the
    thermal wavelength λ = h/√(2π m_gas k_B T) of the molecules. A wider state cannot lose coherence
    faster than the molecules arrive, so with `spread` (the position spread [m]) and `gas_mass` [kg]
    the rate is cut off as D / (1 + (spread/λ)²): an interpolation between the two limits, not a
    result of levisim.
    [·]
    """
    if T <= 0:
        n_eff = 0.5
    else:
        n_eff = 0.5 / np.tanh(0.5 * ħ * ω / (kB * T))
    D = 2 * (Γ / ω) * n_eff
    if spread is None:
        return D
    return D / (1 + (spread / gas_wavelength(T, gas_mass))**2)


def gas_wavelength(T, gas_mass):
    """
    λ = h/√(2π m k_B T): the thermal de Broglie wavelength of a gas molecule
    [m]
    """
    return 2 * np.pi * ħ / np.sqrt(2 * np.pi * gas_mass * kB * T)


def _mode_step(Ω2, t):
    """
    (S - 1, W, det W) for one normal mode of squared frequency Ω2 (0: free, negative: an inverted
    potential) after a time t: S the map of (x, p), W the covariance gained per unit momentum diffusion
    """
    t = np.asarray(t, dtype=float)
    Ω = np.sqrt(abs(Ω2))
    # S_xp, S_xx - 1 and S_xp S_xx, and with them the integrals over the run of S_xp², S_xp S_xx and S_xx²
    if Ω2 > 0:
        s, c1, sc = np.sin(Ω * t) / Ω, -2 * np.sin(Ω * t / 2)**2, np.sin(2 * Ω * t) / (2 * Ω)
    elif Ω2 < 0:
        s, c1, sc = np.sinh(Ω * t) / Ω, 2 * np.sinh(Ω * t / 2)**2, np.sinh(2 * Ω * t) / (2 * Ω)
    else:
        s, c1, sc = t, np.zeros_like(t), t
    N = np.array([[c1, s], [-Ω2 * s, c1]])
    # (t - sc)/2Ω2 and (t² - s²)/4Ω2, by their series in X = Ω2 t² where these differences cancel
    X = Ω2 * t**2
    short, Ω2 = np.abs(X) < 3e-3, Ω2 or 1.0
    W_xx = np.where(short, t**3 * (1 / 3 - X / 15 + 2 * X**2 / 315 - X**3 / 2835), (t - sc) / (2 * Ω2))
    det_W = np.where(short, t**4 * (1 / 12 - X / 90 + X**2 / 1260 - X**3 / 28350), (t**2 - s**2) / (4 * Ω2))
    W = np.array([[W_xx, s**2 / 2], [s**2 / 2, (t + sc) / 2]])
    return np.moveaxis(N, (0, 1), (-2, -1)), np.moveaxis(W, (0, 1), (-2, -1)), det_W


def _relative_minus_common(η, t, released):
    """
    S_apart - S_together, the difference of the two normal modes' maps, without cancellation at small η
    """
    t = np.asarray(t, dtype=float)
    if released:
        # together: free flight; apart: the inverted potential of strength 2η
        κ = np.sqrt(2 * η)
        x = κ * t
        small = np.abs(x) < 1e-2
        shc = np.where(small, x**2 / 6 + x**4 / 120, np.sinh(x) / np.where(x == 0, 1.0, x) - 1)   # sinh(x)/x - 1
        c1 = 2 * np.sinh(x / 2)**2
        E = np.array([[c1, t * shc], [κ * np.sinh(x), c1]])
    else:
        # both turn; in terms of the lag δ = 1 - √(1 - 2η) of the apart mode behind the together mode
        root = np.sqrt(1 - 2 * η)
        δ = 2 * η / (1 + root)
        θ = t * root
        # cos θ - cos t, sin θ - sin t as products
        dcos = 2 * np.sin((t + θ) / 2) * np.sin(δ * t / 2)
        dsin = -2 * np.cos((t + θ) / 2) * np.sin(δ * t / 2)
        u = δ / root                                    # 1/Ω - 1
        E = np.array([[dcos, dsin + u * np.sin(θ)], [-dsin + δ * np.sin(θ), dcos]])
    return np.moveaxis(E, (0, 1), (-2, -1))


def log_negativity(η, ωt, r=0.0, n=0.0, heating=0.0, released=False):
    """
    E_N between two equal masses that start in the same squeezed thermal state (`squeezed_thermal`)
    and evolve for a time ωt under gravity of strength η, with momentum diffusion `heating` on each
    (`heating_rate`). released=True switches the traps off at t = 0. In nats.

    Nothing holds released masses apart: they fall towards each other, by (√(2η) ωt)²/4 of their
    distance at first, and the expansion behind η needs that to be small beside the gap. A
    LevisimWarning says so once two points would have met, at √(2η) ωt = π/2.

    The state stays a product of the two normal modes. In the frame that follows the common mode,
    and with x multiplied by exp(r) and p divided by it, the common mode keeps ``σ+ = v + W+``
    (v = n + ½, W the heating) and the relative mode has ``σ− = v M M' + W−``, with M = 1 + N the map
    of the relative mode seen from the common one. The smallest symplectic eigenvalue of the
    partial transpose is then::

        4ν² = 4v² + 2(p + q - Δ) - 2√((p - q)² - 2(p + q)Δ + Δ² - 4v²Δ)

        Δ = det(σ_+ - σ_-),   p = det σ_+ - v²,   q = det σ_- - v²

    and without heating p = q = 0 and ``Δ = -v² [(N_xx - N_pp)² + (N_xp + N_px)²]``: a sum of squares.
    This root is a small difference of large numbers when the entanglement is large, so it is taken
    from the other one, ``4ν'²`` (the same with ``+ 2√``), and the product
    ``(4ν²)(4ν'²) = 16 (v² + p)(v² + q)``. Nothing is lost at η of 10⁻²⁰ or at squeezing of e²⁰.
    [·]
    """
    ωt = np.asarray(ωt, dtype=float)
    v, stretch = n + 0.5, np.exp(-2 * r)
    if released and np.any(np.sqrt(2 * η) * ωt > np.pi / 2):
        warnings.warn(
            f'the released masses have fallen onto each other before the end of this run, ωt = {np.max(ωt):.3g}: two '
            f'points at rest meet at ωt = π/(2√(2η)) = {np.pi / 2 / np.sqrt(2 * η):.3g}, spheres touch earlier. This '
            f'entanglement extrapolates gravity expanded about the starting distance; use shorter times.',
            LevisimWarning, stacklevel=2,
        )
    N_common, W_common, det_W_common = _mode_step(0.0 if released else 1.0, ωt)
    _, W_relative, det_W_relative = _mode_step(-2 * η if released else 1 - 2 * η, ωt)
    E = _relative_minus_common(η, ωt, released)
    # the inverse of the common map (its determinant is 1), and N = S_common⁻¹ (S_relative - S_common)
    inverse = np.stack([np.stack([1 + N_common[..., 1, 1], -N_common[..., 0, 1]], -1),
                        np.stack([-N_common[..., 1, 0], 1 + N_common[..., 0, 0]], -1)], -2)
    N = inverse @ E
    N11, N12, N21, N22 = N[..., 0, 0], N[..., 0, 1] / stretch, N[..., 1, 0] * stretch, N[..., 1, 1]
    # A = σ_+ - σ_- without heating = -v (N + N' + N N')
    A11 = -v * (2 * N11 + N11**2 + N12**2)
    A22 = -v * (2 * N22 + N21**2 + N22**2)
    A12 = -v * (N12 + N21 + N11 * N21 + N12 * N22)
    det_A = -v**2 * ((N11 - N22)**2 + (N12 + N21)**2)
    # the heating of each mode, carried to the same frame and coordinates
    T = inverse * np.array([[1 / np.sqrt(stretch)], [np.sqrt(stretch)]])
    Wc = heating * (T @ W_common @ np.swapaxes(T, -1, -2))
    Wr = heating * (T @ W_relative @ np.swapaxes(T, -1, -2))
    B11, B22, B12 = Wc[..., 0, 0] - Wr[..., 0, 0], Wc[..., 1, 1] - Wr[..., 1, 1], Wc[..., 0, 1] - Wr[..., 0, 1]
    Δ = det_A + (B11 * B22 - B12**2) + A11 * B22 + A22 * B11 - 2 * A12 * B12
    # a determinant is the same in every frame: in the one that undoes the mode's own motion the state stays v, and the
    # heating has the diagonal of W, because the run looks the same backwards
    p, q = (heating * v * (W[..., 0, 0] / stretch + W[..., 1, 1] * stretch) + heating**2 * det_W
            for W, det_W in ((W_common, det_W_common), (W_relative, det_W_relative)))
    discriminant = np.maximum((p - q)**2 - 2 * (p + q) * Δ + Δ**2 - 4 * v**2 * Δ, 0.0)
    # E_N = ½ ln 4ν'² - ½ ln 4(v² + p) - ½ ln 4(v² + q), and 4v² = 1 + a
    a = 4 * n * (n + 1)
    larger = a + 2 * (p + q - Δ) + 2 * np.sqrt(discriminant)
    return np.maximum(0.0, 0.5 * (np.log1p(larger) - np.log1p(a + 4 * p) - np.log1p(a + 4 * q)))


def released_entanglement_krisnanda(m, ω, L, t, n=0.0):
    """
    The paper's closed form for two masses released from the ground state of traps of frequency ω:
    E = -½ ln(1 + 2s - 2√(s² + s)) - ln(2n + 1), s = 4G²m²ω²t⁶/(9L⁶), valid while √η·ωt ≪ 1 and
    ωt ≫ 1: it is 3.6 times too small at ωt = 1 and 1.5 % too small at ωt = 10, where `log_negativity`
    still holds. In nats.
    [·]
    """
    s = 4 * G_newton**2 * m**2 * ω**2 * np.asarray(t, dtype=float)**6 / (9 * L**6)
    return np.maximum(0.0, -0.5 * np.log1p(2 * s - 2 * np.sqrt(s**2 + s)) - np.log(2 * n + 1))
