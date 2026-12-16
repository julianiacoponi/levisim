"""
An array of particles in one cavity mode: a diagonal stiffness plus one dyad of the light's readout

J. H. Iacoponi, M. Rademacher and T. S. Monteiro, *Nanoparticle arrays levitated in a cavity for
quantum sensing*, Phys. Rev. Research 8, 033286 (2026).

The configuration space of M motions (two per particle here) has one direction per motion, in the
scaled coordinates u_j = X_j / √Ω_j of the dimensionless displacements X_j = b_j + b_j†. A motion
of the array is a carried direction (`Antivector-`). The light does not carry the array, it reads
it: the coupling is a readout, a covector q (`Vector+`), and `q & u` is what the cavity sees of
the motion u, with no metric. Eliminating the cavity from levisim's linear equations (drift matrix
in the basis a, a†, b_j, b_j†) leaves, for a mode varying as exp(λt), a dynamical stiffness: a map
from a motion to the covector that reads the force it meets,

    K(λ)(u) = 0,     K(λ) = Σ_j k_j(λ) x_j (x_j & ·)  +  c(λ) q (q & ·)        Vector+ <- Antivector-

    k_j(λ) = (λ + Γ_j/2)² + Ω_j²         each oscillator alone: one coordinate plane each
    q      = Σ_j 2 g_j √Ω_j x_j          the light's readout of the array
    c(λ)   = Δ / ((λ + κ/2)² + Δ²)       the cavity's response; negative for red detuning

The light acts through the single dyad q (q & ·). Two consequences follow without solving anything.
A motion in the hyperplane that the covector q is, `q & u = 0`, does not move the light at all:
for equal frequencies that hyperplane holds M - 1 exactly dark modes. And because K differs from a
diagonal map by one dyad, its determinant factorises,

    det K(λ) = Π_j k_j(λ) · (1 + c(λ) q & K0⁻¹(q)),

so the mode frequencies are the roots of one scalar equation (`secular`): the readout paired with
the motion that its own push would cause. When the frequencies form a comb, M - 1 roots are trapped
between neighbouring teeth (the nearly dark modes) and one, the collective bright mode, is pushed
out of the comb: down, for red detuning.

How much of a mode is bright, and which static mode is softest, are questions of size, and need a
rule for comparing motions: the Euclidean metric of the scaled coordinates, named where it is used.
"""
import numpy as np
from numga import Algebra, NumpyContext

__all__ = [
    'configuration_space', 'coordinate_planes', 'motion', 'displacements', 'coupling_vector', 'oscillator_map', 'cavity_response', 'dynamical_map',
    'secular', 'interlacing_guesses', 'mode_eigenvalues', 'mode_shape', 'brightness', 'static_modes',
    'output_rows', 'output_spectrum', 'homodyne_spectrum', 'from_multitrap',
]

_NAMES = 'abcdefghijklmnopqrstuvwxyzABCDEFGHIJKLMNOPQRSTUVWXYZ'
_spaces = {}


def configuration_space(M):
    """
    (algebra, multivector factory, Motion type) of the M-dimensional configuration space: motions
    are `Antivector-`, and the coordinate planes that read them are the basis vectors
    """
    if M > len(_NAMES):
        raise ValueError(f'at most {len(_NAMES)} motions, got {M}')
    if M not in _spaces:
        algebra = Algebra(''.join(f'{name}+' for name in _NAMES[:M]))
        _spaces[M] = (algebra, NumpyContext(algebra, dtype=np.complex128).multivector, algebra.gatype.antivector())
    return _spaces[M]


def coordinate_planes(M):
    """The M coordinate planes (`[M] Vector+`): plane j reads the scaled displacement u_j of a motion"""
    _, mv, _ = configuration_space(M)
    return mv.vector(np.eye(M, dtype=complex))


def motion(u):
    """Scaled displacements u (..., M) enter as a motion of the array (`[...] Antivector-`)"""
    u = np.asarray(u, dtype=complex)
    return (coordinate_planes(u.shape[-1]).dual() * u).sum(axis=-1)


def displacements(u):
    """The coordinate planes read a motion (`[...] Antivector-`) back as scaled displacements (..., M)"""
    return (coordinate_planes(u.gatype.algebra.n_dimensions) & u[..., None]).to_array()


def coupling_vector(g, Ω):
    """
    q = Σ_j 2 g_j √Ω_j x_j (`[] Vector+`): the light's readout of the array, for light-mechanical
    couplings g_j and bare frequencies Ω_j [2π·Hz]
    """
    g, Ω = np.asarray(g, dtype=float), np.asarray(Ω, dtype=float)
    return (coordinate_planes(len(Ω)) * (2 * g * np.sqrt(Ω))).sum(axis=-1)


def oscillator_map(Ω, Γ, λ):
    """
    K0(λ) = Σ_j ((λ + Γ_j/2)² + Ω_j²) x_j (x_j & ·) (`Vector+ <- Antivector-`): the uncoupled
    oscillators, each coordinate plane reading its own displacement
    """
    Ω = np.asarray(Ω, dtype=float)
    _, _, Motion = configuration_space(len(Ω))
    planes = coordinate_planes(len(Ω))
    stiffness = (λ + np.broadcast_to(Γ, Ω.shape) / 2)**2 + Ω**2
    return (stiffness * planes * (planes & Motion)).sum(axis=-1)


def cavity_response(λ, Δ, κ):
    """
    c(λ) = Δ / ((λ + κ/2)² + Δ²)
    """
    return Δ / ((λ + κ / 2)**2 + Δ**2)


def dynamical_map(Ω, Γ, g, Δ, κ, λ):
    """
    K(λ) = K0(λ) + c(λ) q (q & ·) (`Vector+ <- Antivector-`): the oscillators plus the one dyad
    through which the light acts
    """
    _, _, Motion = configuration_space(len(Ω))
    q = coupling_vector(g, Ω)                                         # [] Vector+
    return oscillator_map(Ω, Γ, λ) + cavity_response(λ, Δ, κ) * (q * (q & Motion))


def secular(Ω, Γ, g, Δ, κ, λ):
    """
    1 + c(λ) q & K0(λ)⁻¹(q): the readout paired with the motion its own push causes. Its roots are
    the eigenvalues of levisim's drift matrix
    """
    q = coupling_vector(g, Ω)                                         # [] Vector+
    pushed = oscillator_map(Ω, Γ, λ).solve(q)                         # [] Antivector-
    return 1 + cavity_response(λ, Δ, κ) * (q & pushed).to_array()


def mode_eigenvalues(Ω, Γ, g, Δ, κ, guesses, tolerance=1e-12, max_steps=80):
    """
    Roots λ of `secular` by Newton's method from the complex `guesses` (`interlacing_guesses`, or
    the eigenvalues of a drift matrix), each polished to a relative step below `tolerance`.
    Degenerate bare frequencies (where at least two uncoupled oscillators share the same pole
    ``k_j(λ) = 0``) are returned directly as exact dark modes without dividing by a singular `K0`.
    [2π·Hz]
    """
    Ω_arr = np.asarray(Ω, dtype=float)
    Γ_arr = np.broadcast_to(np.asarray(Γ, dtype=float), Ω_arr.shape)
    roots = []
    for λ in np.asarray(guesses, dtype=complex):
        k0 = (λ + Γ_arr / 2)**2 + Ω_arr**2
        if int(np.sum(np.abs(k0) <= 1e-12 * np.maximum(Ω_arr**2, 1.0))) >= 2:
            roots.append(λ)
            continue
        for _ in range(max_steps):
            h = 1e-7 * (abs(λ) + 1.0)
            try:
                f_val = secular(Ω_arr, Γ_arr, g, Δ, κ, λ)
                slope = (secular(Ω_arr, Γ_arr, g, Δ, κ, λ + h) - secular(Ω_arr, Γ_arr, g, Δ, κ, λ - h)) / (2 * h)
            except np.linalg.LinAlgError:
                λ = λ + 1e-6 * (abs(λ) + 1.0) * (1.0 + 1.0j)
                continue
            step = f_val / slope
            λ = λ - step
            if abs(step) < tolerance * (abs(λ) + 1.0):
                break
        roots.append(λ)
    return np.array(roots)


def interlacing_guesses(Ω, Γ, g, Δ, κ):
    """
    Starting points for `mode_eigenvalues`: one between each pair of neighbouring bare frequencies
    (where a nearly dark mode is trapped, or an exact dark mode at degenerate bare teeth), and one
    at the bright mode's static frequency (below the comb for red detuning Δ < 0, above it for blue
    detuning Δ > 0, or on the positive real axis when the lowest static eigenvalue is negative)
    [2π·Hz]
    """
    Ω = np.sort(np.asarray(Ω, dtype=float))
    damping = float(np.mean(np.broadcast_to(Γ, Ω.shape))) / 2
    eigvals = static_modes(Ω, g, Δ, κ)[0]
    mids = []
    for lo, hi in zip(Ω[:-1], Ω[1:]):
        if abs(hi - lo) <= 1e-12 * max(abs(lo), abs(hi), 1.0):
            mids.append(-damping - 1j * lo)
        else:
            mids.append(-damping - 1j * 0.5 * (lo + hi))
    if Δ > 0:
        bright = np.sqrt(max(eigvals[-1], Ω[-1]**2))
        bright_guess = 0.05 * κ - 1j * bright
    else:
        lowest = eigvals[0]
        if lowest <= 0:
            bright_guess = np.sqrt(max(-lowest, (0.05 * κ)**2)) + 0j
        else:
            bright = np.sqrt(max(lowest, (0.2 * Ω[0])**2))
            bright_guess = -0.05 * κ - 1j * bright
    return np.array(mids + [bright_guess], dtype=complex)


def mode_shape(Ω, Γ, g, λ):
    """
    The mode at the root λ, the motion K0(λ)⁻¹(q) that the light's push causes, read by the
    coordinate planes as scaled displacements q_j / k_j(λ) and brought to unit Euclidean length
    """
    u = displacements(oscillator_map(Ω, Γ, λ).solve(coupling_vector(g, Ω)))
    return u / np.linalg.norm(u)


def brightness(Ω, g, u):
    """
    The squared magnitude of `q & u` for a mode of unit Euclidean length u (M,), over the squared
    length of q in the same metric: 1 for the motion the readout is most sensitive to, 0 for a
    motion in the hyperplane q
    """
    q = coupling_vector(g, Ω)                                         # [] Vector+
    return float(abs((q & motion(u)).to_array())**2 / np.real(q.dot(q).to_array()))


def static_modes(Ω, g, Δ, κ):
    """
    Eigenvalues (ascending, [2π·Hz]²) and unit eigenvectors (columns) of the real symmetric form
    `u & K(0)(u)` with Γ = 0, against the Euclidean metric of the scaled coordinates: the squared
    frequencies the modes would have if the cavity followed the motion instantly. The lowest
    belongs to the bright mode; the array is statically unstable once it is negative, that is once
    -c(0) q & K0⁻¹(q) > 1.
    """
    M = len(Ω)
    axes = coordinate_planes(M).dual()                                # [M] Antivector-
    K = dynamical_map(Ω, 0.0, g, Δ, κ, 0.0)                           # Vector+ <- Antivector-
    form = (K(axes)[:, None] & axes[None, :]).to_array()              # [M, M]
    return np.linalg.eigh(np.real(form))


def output_rows(Ω, Γ, g, Δ, κ, ω):
    """
    The light leaving the cavity as a sum over the vacuum and thermal inputs, at each frequency ω:
    the coefficients of a_out(ω) and of a_out†(ω) on (a_in, a_in†, b_in,1, b_in,1†, ...), two arrays
    of shape [ω, 2 + 2M]. The motions enter only through Z = Σ g_j (b_j + b_j†), and the same
    scalar that gives the modes divides it: Z = (...) / secular(λ = -iω). So a spectrum needs no
    matrix inverse, only the dyad once more.
    """
    Ω, g = np.asarray(Ω, dtype=float), np.asarray(g, dtype=float)
    Γ = np.broadcast_to(np.asarray(Γ, dtype=float), Ω.shape)
    ω = np.atleast_1d(np.asarray(ω, dtype=float))[:, None]
    χ, χc = 1 / (Γ / 2 - 1j * (ω - Ω)), 1 / (Γ / 2 - 1j * (ω + Ω))                # b_j and b_j† respond
    η, ηc = 1 / (κ / 2 - 1j * (ω + Δ)), 1 / (κ / 2 - 1j * (ω - Δ))                # a and a† respond
    Σ = np.sum(g**2 * (χ - χc), axis=1, keepdims=True)
    D = 1 + Σ * (η - ηc)                                                           # secular(λ = -iω)
    Z = np.empty((len(ω), 2 + 2 * len(Ω)), dtype=complex)                          # Z on each input
    Z[:, 0:1], Z[:, 1:2] = 1j * Σ * np.sqrt(κ) * η / D, 1j * Σ * np.sqrt(κ) * ηc / D
    Z[:, 2::2], Z[:, 3::2] = g * np.sqrt(Γ) * χ / D, g * np.sqrt(Γ) * χc / D
    a_out, a_out_dagger = -1j * np.sqrt(κ) * η * Z, 1j * np.sqrt(κ) * ηc * Z
    a_out[:, 0] += (1 - κ * η)[:, 0]
    a_out_dagger[:, 1] += (1 - κ * ηc)[:, 0]
    return a_out, a_out_dagger


def _input_weights(occupancy):
    """⟨in in†⟩ of each input: 1 and 0 for the optical vacuum, n + 1 and n for each thermal bath"""
    occupancy = np.asarray(occupancy, dtype=float)
    return np.concatenate([[1.0, 0.0], np.column_stack([occupancy + 1, occupancy]).ravel()])


def output_spectrum(Ω, Γ, g, Δ, κ, occupancy, ω):
    """
    S_aout,aout(ω), two-sided, 1 for vacuum: levisim's `MultiTrap.heterodyne_spectrum` for motions
    that couple only through the cavity, with `occupancy` the thermal occupancy of each motion
    [1]
    """
    a_out, _ = output_rows(Ω, Γ, g, Δ, κ, ω)
    return np.sum(abs(a_out)**2 * _input_weights(occupancy), axis=1)


def homodyne_spectrum(Ω, Γ, g, Δ, κ, occupancy, ω, θ):
    """
    The spectrum of the quadrature e^{iθ} a_out + e^{-iθ} a_out†, 1 for vacuum: levisim's
    `MultiTrap.homodyne_spectrum` at the homodyne angle θ
    [1]
    """
    a_out, a_out_dagger = output_rows(Ω, Γ, g, Δ, κ, ω)
    return np.sum(abs(np.exp(1j * θ) * a_out + np.exp(-1j * θ) * a_out_dagger)**2 * _input_weights(occupancy), axis=1)


def from_multitrap(mtrap):
    """
    (Ω, Γ, g, Δ_eff, κ) of a levisim `MultiTrap` whose motions couple only through the cavity
    (as with `toy_params`): arrays over its dimensions, and the cavity's effective detuning and
    linewidth
    """
    dimensions = list(mtrap.dimensions.values())
    Ω = np.array([d.Ω for d in dimensions])
    Γ = np.array([d.Γ for d in dimensions])
    g = np.array([d.g for d in dimensions])
    Δ_eff = getattr(mtrap.cavity, 'Δ_eff', mtrap.cavity.Δ)
    return Ω, Γ, g, Δ_eff, mtrap.cavity.κ
