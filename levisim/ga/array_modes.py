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
    q = Σ_j 2 g_j √Ω_j x_j (`[] Vector+`): the light's readout of the array, for (possibly complex)
    light-mechanical couplings g_j and bare frequencies Ω_j [2π·Hz]
    """
    g, Ω = np.asarray(g, dtype=complex), np.asarray(Ω, dtype=float)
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


def _cavity_propagators(λ, Δ, κ):
    """Cavity propagators η(λ) = 1/(λ + κ/2 - iΔ) and η_c(λ) = 1/(λ + κ/2 + iΔ)"""
    return 1 / (λ + κ / 2 - 1j * Δ), 1 / (λ + κ / 2 + 1j * Δ)


def dynamical_map(Ω, Γ, g, Δ, κ, λ):
    """
    K(λ) (`Vector+ <- Antivector-`): the uncoupled oscillators plus the cavity-mediated coupling.
    Reduces to K0(λ) + c(λ) q (q & ·) for real couplings g, and to the exact rank-2 map
    K0(λ) - (i/2) η(λ) q* (q & ·) + (i/2) η_c(λ) q (q* & ·) for complex couplings g.
    """
    _, _, Motion = configuration_space(len(Ω))
    g_arr = np.asarray(g, dtype=complex)
    q = coupling_vector(g_arr, Ω)                                     # [] Vector+
    if np.all(np.imag(g_arr) == 0):
        return oscillator_map(Ω, Γ, λ) + cavity_response(λ, Δ, κ) * (q * (q & Motion))
    q_conj = coupling_vector(np.conj(g_arr), Ω)                       # [] Vector+
    η, ηc = _cavity_propagators(λ, Δ, κ)
    return oscillator_map(Ω, Γ, λ) - (0.5j * η) * (q_conj * (q & Motion)) + (0.5j * ηc) * (q * (q_conj & Motion))


def secular(Ω, Γ, g, Δ, κ, λ):
    """
    det K(λ) / det K0(λ): reduces to 1 + c(λ) q & K0(λ)⁻¹(q) for real couplings g, and includes the
    exact rank-2 cross term ``η(λ) η_c(λ) (Σ_++ Σ_-- - Σ_+-²)`` for complex couplings g (non-zero
    tweezer phases or off-node z coupling). Its roots are the eigenvalues of levisim's drift matrix.
    """
    g_arr = np.asarray(g, dtype=complex)
    q = coupling_vector(g_arr, Ω)                                     # [] Vector+
    K0 = oscillator_map(Ω, Γ, λ)
    pushed = K0.solve(q)                                              # [] Antivector-
    if np.all(np.imag(g_arr) == 0):
        return 1 + cavity_response(λ, Δ, κ) * (q & pushed).to_array()
    q_conj = coupling_vector(np.conj(g_arr), Ω)                       # [] Vector+
    pushed_conj = K0.solve(q_conj)                                    # [] Antivector-
    η, ηc = _cavity_propagators(λ, Δ, κ)
    Σ_pm = -0.5j * (q & pushed_conj).to_array()
    Σ_pp = -0.5j * (q & pushed).to_array()
    Σ_mm = -0.5j * (q_conj & pushed_conj).to_array()
    return 1 + (η - ηc) * Σ_pm + η * ηc * (Σ_pp * Σ_mm - Σ_pm**2)


def _bare_pole_indices(Ω, Γ, λ):
    return np.flatnonzero(np.abs((λ + Γ / 2)**2 + Ω**2) <= 1e-12 * np.maximum(Ω**2, 1.0))


def _dark_subspace_constraints(Ω, g, indices):
    # Both optical quadratures must vanish. For a common optical phase these
    # constraints are dependent, while two independent phases can lift a dark pole.
    q = 2 * np.asarray(g, dtype=complex)[indices] * np.sqrt(Ω[indices])
    return np.stack((q, q.conj()))


def mode_eigenvalues(Ω, Γ, g, Δ, κ, guesses, tolerance=1e-12, max_steps=80):
    """
    Roots λ of `secular` by safeguarded Newton iteration from the complex `guesses`
    (`interlacing_guesses`, or the eigenvalues of a drift matrix). Reduce a trial step if it
    increases the residual; raise RuntimeError rather than returning an unconverged root.
    True dark modes at bare poles ``k_j(λ) = 0`` are returned directly without dividing by a
    singular `K0`. A shared bare pole alone need not be dark for complex couplings.
    [2π·Hz]
    """
    Ω_arr = np.asarray(Ω, dtype=float)
    Γ_arr = np.broadcast_to(np.asarray(Γ, dtype=float), Ω_arr.shape)
    roots = []
    dark_counts = {}
    residual_tolerance = max(10 * tolerance, 100 * np.finfo(float).eps)
    for guess in np.asarray(guesses, dtype=complex):
        λ = guess
        pole_indices = _bare_pole_indices(Ω_arr, Γ_arr, λ)
        if pole_indices.size:
            constraints = _dark_subspace_constraints(Ω_arr, g, pole_indices)
            # Repeated seeds at a bare pole can return only as many exact dark
            # roots as the nullity; all remaining seeds must enter the solver.
            key = (tuple(pole_indices), np.sign(λ.imag))
            used = dark_counts.get(key, 0)
            if used < pole_indices.size - np.linalg.matrix_rank(constraints):
                dark_counts[key] = used + 1
                roots.append(λ)
                continue
        converged = False
        for _ in range(max_steps):
            scale = abs(λ) + 1.0
            h = 1e-7 * scale
            try:
                f_val = secular(Ω_arr, Γ_arr, g, Δ, κ, λ)
                slope = (secular(Ω_arr, Γ_arr, g, Δ, κ, λ + h) - secular(Ω_arr, Γ_arr, g, Δ, κ, λ - h)) / (2 * h)
            except np.linalg.LinAlgError:
                λ += 1e-6 * scale * (1.0 + 1.0j)
                continue
            if f_val == 0:
                converged = True
                break
            if not np.isfinite(f_val) or not np.isfinite(slope) or slope == 0:
                break
            step = f_val / slope
            if not np.isfinite(step):
                break
            if abs(step) <= tolerance * scale and abs(f_val) <= residual_tolerance:
                converged = True
                break
            accepted = False
            for halves in range(21):
                trial = λ - step * 0.5**halves
                if trial == λ:
                    break
                if not np.isfinite(trial):
                    continue
                try:
                    if abs(secular(Ω_arr, Γ_arr, g, Δ, κ, trial)) < abs(f_val):
                        λ = trial
                        accepted = True
                        break
                except np.linalg.LinAlgError:
                    continue
            if not accepted:
                break
        if not converged:
            raise RuntimeError(f"secular root did not converge from {guess!r}")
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
    Ω_arr = np.asarray(Ω, dtype=float)
    Γ_arr = np.broadcast_to(np.asarray(Γ, dtype=float), Ω_arr.shape)
    order = np.lexsort((Γ_arr, Ω_arr))
    Ω_s, Γ_s = Ω_arr[order], Γ_arr[order]
    eigvals = np.real(static_modes(Ω_arr, g, Δ, κ)[0])
    mids = []
    for i in range(len(Ω_s) - 1):
        lo, hi = Ω_s[i], Ω_s[i + 1]
        damping = 0.25 * (Γ_s[i] + Γ_s[i + 1])
        if abs(hi - lo) <= 1e-12 * max(abs(lo), abs(hi), 1.0):
            mids.append(-damping - 1j * lo)
        else:
            mids.append(-damping - 1j * 0.5 * (lo + hi))
    if Δ > 0:
        bright = np.sqrt(max(eigvals[-1], Ω_s[-1]**2))
        bright_guess = 0.05 * κ - 1j * bright
    else:
        lowest = eigvals[0]
        if lowest <= 0:
            bright_guess = np.sqrt(max(-lowest, (0.05 * κ)**2)) + 0j
        else:
            bright = np.sqrt(max(lowest, (0.2 * Ω_s[0])**2))
            bright_guess = -0.05 * κ - 1j * bright
    return np.array(mids + [bright_guess], dtype=complex)


def mode_shape(Ω, Γ, g, λ, Δ=None, κ=None):
    """
    The mode at the root λ, brought to unit Euclidean length. For non-degenerate poles with real (or
    common-phase) couplings this is K0(λ)⁻¹(q); at exact degenerate dark poles (k_j(λ) = 0) it
    returns a unit nullspace vector orthogonal to both optical coupling rows. If the rows
    span the entire degenerate group, this is not a dark mode and ValueError is raised.
    Pass `Δ` and `κ` for general complex couplings with unequal phases.
    """
    Ω_arr = np.asarray(Ω, dtype=float)
    Γ_arr = np.broadcast_to(np.asarray(Γ, dtype=float), Ω_arr.shape)
    g_arr = np.asarray(g, dtype=complex)
    zero_idx = _bare_pole_indices(Ω_arr, Γ_arr, λ)
    if zero_idx.size:
        constraints = _dark_subspace_constraints(Ω_arr, g_arr, zero_idx)
        if np.linalg.matrix_rank(constraints) == zero_idx.size:
            raise ValueError("the supplied bare pole has no dark mechanical mode")
        _, _, vh = np.linalg.svd(constraints)
        u = np.zeros(len(Ω_arr), dtype=complex)
        u[zero_idx] = vh[-1].conj()
        return u
    if Δ is not None and κ is not None and np.any(np.imag(g_arr) != 0):
        η, ηc = _cavity_propagators(λ, Δ, κ)
        K0 = oscillator_map(Ω_arr, Γ_arr, λ)
        q = coupling_vector(g_arr, Ω_arr)
        q_conj = coupling_vector(np.conj(g_arr), Ω_arr)
        pushed = K0.solve(q)
        pushed_conj = K0.solve(q_conj)
        Σ_pm = -0.5j * (q & pushed_conj).to_array()
        Σ_pp = -0.5j * (q & pushed).to_array()
        Σ_mm = -0.5j * (q_conj & pushed_conj).to_array()
        M = np.array([[1 + η * Σ_pm, -ηc * Σ_pp], [η * Σ_mm, 1 - ηc * Σ_pm]], dtype=complex)
        _, _, vh = np.linalg.svd(M)
        α, β = np.conj(vh[-1])
        u = displacements((0.5j * η * α) * pushed_conj - (0.5j * ηc * β) * pushed)
        return u / np.linalg.norm(u)
    u = displacements(oscillator_map(Ω_arr, Γ_arr, λ).solve(coupling_vector(g_arr, Ω_arr)))
    return u / np.linalg.norm(u)


def brightness(Ω, g, u):
    """
    The squared magnitude of `q & u` for a mode of unit Euclidean length u (M,), over the squared
    Euclidean length of q: 1 for the motion the readout is most sensitive to, 0 for a motion in the
    hyperplane q
    """
    g_arr = np.asarray(g, dtype=complex)
    Ω_arr = np.asarray(Ω, dtype=float)
    q = coupling_vector(g_arr, Ω_arr)                                 # [] Vector+
    denom = float(np.sum(np.abs(2 * g_arr * np.sqrt(Ω_arr))**2))
    return float(abs((q & motion(u)).to_array())**2 / denom)


def static_modes(Ω, g, Δ, κ):
    """
    Eigenvalues (ascending by real part, [2π·Hz]²) and unit eigenvectors (columns) of the static
    form `u & K(0)(u)` with Γ = 0, against the Euclidean metric of the scaled coordinates: the
    squared frequencies the modes would have if the cavity followed the motion instantly. The lowest
    belongs to the bright mode; the array is statically unstable once it is negative, that is once
    -c(0) q & K0⁻¹(q) > 1.
    """
    M = len(Ω)
    axes = coordinate_planes(M).dual()                                # [M] Antivector-
    K = dynamical_map(Ω, 0.0, g, Δ, κ, 0.0)                           # Vector+ <- Antivector-
    form = np.real((K(axes)[:, None] & axes[None, :]).to_array())     # [M, M]
    if np.allclose(form, form.T, rtol=1e-12, atol=1e-12 * max(float(np.max(np.abs(form))), 1.0)):
        return np.linalg.eigh(0.5 * (form + form.T))
    values, vectors = np.linalg.eig(form)
    order = np.argsort(values.real)
    return values[order], vectors[:, order]


def output_rows(Ω, Γ, g, Δ, κ, ω):
    """
    The light leaving the cavity as a sum over the vacuum and thermal inputs, at each frequency ω:
    the coefficients of a_out(ω) and of a_out†(ω) on (a_in, a_in†, b_in,1, b_in,1†, ...), two arrays
    of shape [ω, 2 + 2M]. Supports both real and complex light-mechanical couplings g_j via the
    exact 2×2 elimination of Z = Σ g_j (b_j + b_j†) and Z̃ = Σ g_j* (b_j + b_j†).
    """
    Ω, g = np.asarray(Ω, dtype=float), np.asarray(g, dtype=complex)
    Γ = np.broadcast_to(np.asarray(Γ, dtype=float), Ω.shape)
    ω = np.atleast_1d(np.asarray(ω, dtype=float))[:, None]
    χ, χc = 1 / (Γ / 2 - 1j * (ω - Ω)), 1 / (Γ / 2 - 1j * (ω + Ω))                # b_j and b_j† respond
    η, ηc = 1 / (κ / 2 - 1j * (ω + Δ)), 1 / (κ / 2 - 1j * (ω - Δ))                # a and a† respond
    diff = χ - χc
    Σ_pm = np.sum(np.abs(g)**2 * diff, axis=1, keepdims=True)
    Σ_pp = np.sum(g**2 * diff, axis=1, keepdims=True)
    Σ_mm = np.sum(np.conj(g)**2 * diff, axis=1, keepdims=True)
    D = 1 + (η - ηc) * Σ_pm + η * ηc * (Σ_pp * Σ_mm - Σ_pm**2)                    # secular(λ = -iω)
    R = np.empty((len(ω), 2 + 2 * len(Ω)), dtype=complex)
    Rt = np.empty_like(R)
    R[:, 0:1], R[:, 1:2] = 1j * np.sqrt(κ) * Σ_pm * η, 1j * np.sqrt(κ) * Σ_pp * ηc
    Rt[:, 0:1], Rt[:, 1:2] = 1j * np.sqrt(κ) * Σ_mm * η, 1j * np.sqrt(κ) * Σ_pm * ηc
    R[:, 2::2], R[:, 3::2] = g * np.sqrt(Γ) * χ, g * np.sqrt(Γ) * χc
    Rt[:, 2::2], Rt[:, 3::2] = np.conj(g) * np.sqrt(Γ) * χ, np.conj(g) * np.sqrt(Γ) * χc
    Z = ((1 - ηc * Σ_pm) * R + ηc * Σ_pp * Rt) / D
    Zt = (-η * Σ_mm * R + (1 + η * Σ_pm) * Rt) / D
    a_out, a_out_dagger = -1j * np.sqrt(κ) * η * Z, 1j * np.sqrt(κ) * ηc * Zt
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
    (Ω, Γ, G, Δ_eff, κ) of a levisim `MultiTrap` whose motions couple only through the cavity
    (with Markovian mechanical baths): arrays over its dimensions (complex `d.G` when any coupling
    carries a phase, real float array otherwise), and the cavity's effective detuning and linewidth.
    Raises `NotImplementedError` if `mtrap.brownian_bath` is True or `mtrap.mechanical_coupling_matrix`
    has non-negligible direct mechanical couplings g_jk.
    """
    if getattr(mtrap, 'brownian_bath', False):
        raise NotImplementedError(
            'levisim.ga.array_modes assumes a Markovian (rotating-wave) mechanical bath; '
            'MultiTrap(brownian_bath=True) is not supported'
        )
    dimensions = list(mtrap.dimensions.values())
    Ω = np.array([d.Ω for d in dimensions], dtype=float)
    Γ = np.array([d.Γ for d in dimensions], dtype=float)
    mech = getattr(mtrap, 'mechanical_coupling_matrix', None)
    if mech is not None and np.size(mech) > 0:
        scale = max(float(np.max(np.abs(Ω))) if Ω.size else 0.0, 1.0)
        if float(np.max(np.abs(mech))) > 1e-12 * scale:
            raise NotImplementedError(
                'levisim.ga.array_modes assumes motions couple only through the cavity; '
                'non-zero mechanical_coupling_matrix (g_jk) is not supported'
            )
    G = np.array([getattr(d, 'G', d.g) for d in dimensions], dtype=complex)
    g = np.real(G) if np.all(np.imag(G) == 0) else G
    Δ_eff = getattr(mtrap.cavity, 'Δ_eff', mtrap.cavity.Δ)
    return Ω, Γ, g, Δ_eff, mtrap.cavity.κ
