"""
An array of particles in one cavity mode: a diagonal map plus one dyad

J. H. Iacoponi, M. Rademacher and T. S. Monteiro, *Nanoparticle arrays levitated in a cavity for
quantum sensing*, Phys. Rev. Research 8, 033286 (2026).

The configuration space of M motions (two per particle here) is an M-dimensional Euclidean
algebra with one basis vector e_j per motion, in the scaled coordinates u_j = X_j / √Ω_j of the
dimensionless displacements X_j = b_j + b_j†. Eliminating the cavity from levisim's linear
equations (drift matrix in the basis a, a†, b_j, b_j†) leaves, for a mode varying as exp(λt),

    K(λ) u = 0,     K(λ) = Σ_j k_j(λ) e_j (e_j|·)  +  c(λ) q (q|·)

    k_j(λ) = (λ + Γ_j/2)² + Ω_j²         each oscillator alone: a diagonal map
    q      = Σ_j 2 g_j √Ω_j e_j          the coupling vector
    c(λ)   = Δ / ((λ + κ/2)² + Δ²)       the cavity's response; negative for red detuning

The light sees the array through the single dyad q (q|·). Two consequences follow without solving
anything. A motion u in the hyperplane dual to q, (q|u) = 0, does not move the light at all: for
equal frequencies that hyperplane holds M - 1 exactly dark modes. And because K differs from a
diagonal map by one dyad, its determinant factorises,

    det K(λ) = Π_j k_j(λ) · (1 + c(λ) (q | K0⁻¹(q))),

so the mode frequencies are the roots of one scalar equation (`secular`). When the frequencies
form a comb, M - 1 roots are trapped between neighbouring teeth (the nearly dark modes) and one,
the collective bright mode along q, is pushed out of the comb: down, for red detuning.
"""
import numpy as np
from numga import Algebra, NumpyContext

__all__ = [
    'configuration_space', 'coupling_vector', 'oscillator_map', 'cavity_response', 'dynamical_map',
    'secular', 'interlacing_guesses', 'mode_eigenvalues', 'mode_shape', 'brightness', 'static_modes', 'from_multitrap',
]

_NAMES = 'abcdefghijklmnopqrstuvwxyzABCDEFGHIJKLMNOPQRSTUVWXYZ'
_spaces = {}


def configuration_space(M):
    """
    (algebra, multivector factory, Vector type) of the M-dimensional Euclidean configuration space
    """
    if M > len(_NAMES):
        raise ValueError(f'at most {len(_NAMES)} motions, got {M}')
    if M not in _spaces:
        algebra = Algebra(''.join(f'{name}+' for name in _NAMES[:M]))
        _spaces[M] = (algebra, NumpyContext(algebra, dtype=np.complex128).multivector, algebra.gatype.vector())
    return _spaces[M]


def coupling_vector(g, Ω):
    """
    q = Σ_j 2 g_j √Ω_j e_j, for light-mechanical couplings g_j and bare frequencies Ω_j [2π·Hz]
    """
    g, Ω = np.asarray(g, dtype=float), np.asarray(Ω, dtype=float)
    _, mv, _ = configuration_space(len(Ω))
    return mv.vector((2 * g * np.sqrt(Ω)).astype(complex))


def oscillator_map(Ω, Γ, λ):
    """
    K0(λ) = Σ_j ((λ + Γ_j/2)² + Ω_j²) e_j (e_j|·): the uncoupled oscillators as a map on vectors
    """
    Ω = np.asarray(Ω, dtype=float)
    _, mv, Vector = configuration_space(len(Ω))
    axes = mv.vector(np.eye(len(Ω), dtype=complex))
    stiffness = (λ + np.broadcast_to(Γ, Ω.shape) / 2)**2 + Ω**2
    return (stiffness * axes * (axes | Vector)).sum(axis=0)


def cavity_response(λ, Δ, κ):
    """
    c(λ) = Δ / ((λ + κ/2)² + Δ²)
    """
    return Δ / ((λ + κ / 2)**2 + Δ**2)


def dynamical_map(Ω, Γ, g, Δ, κ, λ):
    """
    K(λ) = K0(λ) + c(λ) q (q|·): the oscillators plus the one dyad through which the light acts
    """
    _, _, Vector = configuration_space(len(Ω))
    q = coupling_vector(g, Ω)
    return oscillator_map(Ω, Γ, λ) + cavity_response(λ, Δ, κ) * (q * (q | Vector))


def secular(Ω, Γ, g, Δ, κ, λ):
    """
    1 + c(λ) (q | K0(λ)⁻¹(q)), whose roots are the eigenvalues of levisim's drift matrix
    """
    q = coupling_vector(g, Ω)
    response = oscillator_map(Ω, Γ, λ).solve(q)
    return 1 + cavity_response(λ, Δ, κ) * (q | response).kernel[..., 0]


def mode_eigenvalues(Ω, Γ, g, Δ, κ, guesses, tolerance=1e-12, max_steps=80):
    """
    Roots λ of `secular` by Newton's method from the complex `guesses` (`interlacing_guesses`, or
    the eigenvalues of a drift matrix), each polished to a relative step below `tolerance`
    [2π·Hz]
    """
    roots = []
    for λ in np.asarray(guesses, dtype=complex):
        for _ in range(max_steps):
            h = 1e-7 * (abs(λ) + 1.0)
            slope = (secular(Ω, Γ, g, Δ, κ, λ + h) - secular(Ω, Γ, g, Δ, κ, λ - h)) / (2 * h)
            step = secular(Ω, Γ, g, Δ, κ, λ) / slope
            λ = λ - step
            if abs(step) < tolerance * (abs(λ) + 1.0):
                break
        roots.append(λ)
    return np.array(roots)


def interlacing_guesses(Ω, Γ, g, Δ, κ):
    """
    Starting points for `mode_eigenvalues`: one between each pair of neighbouring bare frequencies,
    where a nearly dark mode is trapped, and one at the bright mode's static frequency
    [2π·Hz]
    """
    Ω = np.sort(np.asarray(Ω, dtype=float))
    damping = np.mean(np.broadcast_to(Γ, Ω.shape)) / 2
    lowest = static_modes(Ω, g, Δ, κ)[0][0]
    bright = np.sqrt(max(lowest, (0.2 * Ω[0])**2))
    return np.concatenate([-damping - 1j * 0.5 * (Ω[1:] + Ω[:-1]), [-0.05 * κ - 1j * bright]])


def mode_shape(Ω, Γ, g, λ):
    """
    The mode at the root λ, u = K0(λ)⁻¹(q) normalised to unit length: components q_j / k_j(λ) on
    the scaled coordinates u_j = X_j / √Ω_j
    """
    u = oscillator_map(Ω, Γ, λ).solve(coupling_vector(g, Ω)).kernel
    return u / np.linalg.norm(u)


def brightness(Ω, g, u):
    """
    The squared magnitude of (q̂ | u) for a unit mode shape u: 1 for motion along the coupling vector, 0 in its dual hyperplane
    """
    q = coupling_vector(g, Ω)
    _, mv, _ = configuration_space(len(Ω))
    overlap = (q | mv.vector(np.asarray(u, dtype=complex))).kernel[..., 0]
    return float(abs(overlap)**2 / np.real((q | q).kernel[..., 0]))


def static_modes(Ω, g, Δ, κ):
    """
    Eigenvalues (ascending, [2π·Hz]²) and unit eigenvectors (columns) of the real symmetric map
    K(0) with Γ = 0: the squared frequencies the modes would have if the cavity followed the motion
    instantly. The lowest belongs to the bright mode; the array is statically unstable once it is
    negative, that is once -c(0) (q | K0⁻¹(q)) > 1.
    """
    K = dynamical_map(Ω, 0.0, g, Δ, κ, 0.0)
    return np.linalg.eigh(np.real(K.kernel))


def from_multitrap(mtrap):
    """
    (Ω, Γ, g, Δ, κ) of a levisim `MultiTrap` whose motions couple only through the cavity
    (as with `toy_params`): arrays over its dimensions, and the cavity's detuning and linewidth
    """
    dimensions = list(mtrap.dimensions.values())
    Ω = np.array([d.Ω for d in dimensions])
    Γ = np.array([d.Γ for d in dimensions])
    g = np.array([d.g for d in dimensions])
    return Ω, Γ, g, mtrap.cavity.Δ, mtrap.cavity.κ
