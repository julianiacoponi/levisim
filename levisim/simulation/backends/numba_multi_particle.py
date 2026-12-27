"""
Compiled (numba) time loops of MultiParticleFreeSpaceSimulation

Each particle's own forces are those of the free-space kernel (`numba_free_space._drift`, one row
of parameters and one range of the element program per particle); the interactions are power-law
pair potentials U = C·(r - s)^(-n) (`PowerLawPairInteraction.power_law`), given as rows
[j, k, C, s, n, contact distance], and at most one `OpticalBinding` (`numba_binding`). The pair loop
accumulates each pair's force in local scalars and writes it once to both particles. Every evaluation
checks that no pair is in contact; the kernel stops at the first one that is, and `check_contact`
raises the error of the NumPy loop. The random numbers are the
simulation's own (`_noise_chunks`), scaled in NumPy exactly as the NumPy loops scale them, so
trajectories agree with the NumPy reference to round-off.

Supported: traps whose force elements the free-space kernel supports (one tweezer or
override_Ω_dict, or any sum of the compiled 'field' elements: tweezer, PaulTrap, MagneticTrap,
HarmonicPotential, UniformElectricField), with feedback, photon recoil and gravity, without kicks;
power-law interactions (Coulomb, NewtonianGravity, Casimir) and one OpticalBinding.
"""

import numpy as np
from numba import njit

from levisim.physics.interactions.base import PairInteraction
from levisim.simulation.backends.numba_binding import binding_forces, encode_binding
from levisim.simulation.backends.numba_free_space import (
    _GAMMA_X,
    _GAMMA_Y,
    _GAMMA_Z,
    _M,
    _drift,
    element_program,
    free_space_parameters,
)

__all__ = [
    'NO_CONTACT',
    'binding_arguments',
    'check_contact',
    'check_validity',
    'integrate_multi_particle',
    'pair_terms',
]


# what the kernels return where no pair is in contact: (row of the pair in `pair_terms`, distance)
NO_CONTACT = (-1, 0.0)


def _power_law_pairs(sim):
    """(interaction, j, k) of every pair of every power-law interaction, in the order of `pair_terms`"""
    from levisim.physics.interactions.central import PowerLawPairInteraction
    return [(interaction, j, k) for interaction in sim.interactions if isinstance(interaction, PowerLawPairInteraction)
            for j, k in interaction.pair_indices(sim.num_particles)]


def pair_terms(sim):
    """Rows [j, k, C, s, n, contact distance] of every pair of every power-law interaction of the simulation"""
    rows = []
    for interaction, j, k in _power_law_pairs(sim):
        pair = sim.particles[j], sim.particles[k]
        rows.append([j, k, *interaction.power_law(*pair), interaction.contact_distance(*pair)])
    return np.array(rows, dtype=np.float64).reshape(-1, 6)


def check_contact(sim, contact, t):
    """
    Raises the ValueError of the NumPy loop (`PairInteraction.check_separation`), with the time t [s],
    if a kernel stopped at the pair contact = (row of `pair_terms`, distance [m])
    """
    row, r = contact
    if row < 0:
        return
    interaction, j, k = _power_law_pairs(sim)[row]
    try:
        PairInteraction.check_separation(interaction, r, sim.particles[j], sim.particles[k])
    except ValueError as error:
        raise ValueError(f'{error} at t = {t:.6g} s') from None


def check_validity(sim, positions):
    """
    The checks that an interaction adds in its own `check_separation` (the validity warnings of
    Casimir), at the extreme distances among the states that a kernel returned; positions(j) gives the
    laboratory positions (M, 3) of particle j in them [m]
    """
    for interaction, j, k in _power_law_pairs(sim):
        if type(interaction).check_separation is not PairInteraction.check_separation:
            r = np.linalg.norm(positions(j) - positions(k), axis=1)
            # contact is the matter of the kernel: the last state of a run, where no force is evaluated, may be in it
            r = r[r > interaction.contact_distance(sim.particles[j], sim.particles[k])]
            for extreme in (r.min(), r.max()) if len(r) else ():
                interaction.check_separation(extreme, sim.particles[j], sim.particles[k])


def _check_chunk(sim, X, contact, t):
    """check_contact and check_validity after a chunk of steps from the states X"""
    check_contact(sim, contact, t)
    check_validity(sim, lambda j: sim.trap_positions[j] + X[:, 6*j:6*j + 3])


def binding_arguments(interactions, particles):
    """
    (flag, meta, real, cplx) of the OpticalBinding among the interactions (at most one, its traps
    attached), or a flag of False and empty arrays
    """
    from levisim.physics.interactions.optical_binding import OpticalBinding
    for interaction in interactions:
        if isinstance(interaction, OpticalBinding):
            return (True, *encode_binding(interaction, particles))
    N = len(particles)
    return False, np.zeros(2, dtype=np.int64), np.zeros((N, 8)), np.zeros((N, 26), dtype=np.complex128)


@njit(cache=True, error_model='numpy')
def _multi_drift(t, X, P, ranges, program, origins, terms, binding, out):
    """
    drift of MultiParticleFreeSpaceSimulation, written into out (length 6N); returns NO_CONTACT, or
    the first pair in contact (out is then incomplete)
    """
    N = P.shape[0]
    for n in range(N):
        _drift(t, X[6*n:6*n + 6], P[n], ranges[n, 0], ranges[n, 1], program, out[6*n:6*n + 6])
    for row in range(terms.shape[0]):
        j = int(terms[row, 0])
        k = int(terms[row, 1])
        C = terms[row, 2]
        s = terms[row, 3]
        p = terms[row, 4]
        dx = (origins[j, 0] + X[6*j]) - (origins[k, 0] + X[6*k])
        dy = (origins[j, 1] + X[6*j + 1]) - (origins[k, 1] + X[6*k + 1])
        dz = (origins[j, 2] + X[6*j + 2]) - (origins[k, 2] + X[6*k + 2])
        r = np.sqrt(dx*dx + dy*dy + dz*dz)
        if not r > terms[row, 5]:
            return row, r
        d = r - s
        U = C * d**(-p)
        dU = -p * U / d
        # F_j = -U'·r̂ = -F_k, accumulated locally then written once
        fx = -dU * dx / r
        fy = -dU * dy / r
        fz = -dU * dz / r
        out[6*j + 3] += fx
        out[6*j + 4] += fy
        out[6*j + 5] += fz
        out[6*k + 3] -= fx
        out[6*k + 4] -= fy
        out[6*k + 5] -= fz
    use_binding, meta, real, cplx = binding
    if use_binding:
        positions = np.empty((N, 3))
        for n in range(N):
            for i in range(3):
                positions[n, i] = origins[n, i] + X[6*n + i]
        F = np.zeros((N, 3))
        binding_forces(positions, meta, real, cplx, F)
        for n in range(N):
            out[6*n + 3] += F[n, 0]
            out[6*n + 4] += F[n, 1]
            out[6*n + 5] += F[n, 2]
    return NO_CONTACT


@njit(cache=True, error_model='numpy')
def _kasdin_chunk(X, start, time_array, dW, G, Δt, c, P, ranges, program, origins, terms, binding):
    """
    Kasdin RK4 over one chunk of steps, in place on X (see numba_free_space._kasdin_chunk); returns
    (contact, t): NO_CONTACT, or the pair in contact and the time at which the kernel stopped
    """
    a21, a31, a32, a41, a42, a43 = c[0], c[1], c[2], c[3], c[4], c[5]
    α1, α2, α3, α4 = c[6], c[7], c[8], c[9]
    dim = X.shape[1]
    num_noises = G.shape[1]
    f = np.empty(dim)
    Xs = np.empty(dim)
    K1 = np.empty(dim)
    K2 = np.empty(dim)
    K3 = np.empty(dim)
    K4 = np.empty(dim)
    for k in range(dW.shape[0]):
        n = start + k
        t = time_array[n]
        Xn = X[n]

        contact = _multi_drift(t, Xn, P, ranges, program, origins, terms, binding, f)
        if contact[0] >= 0:
            return contact, t
        for i in range(dim):
            g = 0.0
            for j in range(num_noises):
                g += G[i, j] * dW[k, 0, j]
            K1[i] = (f[i] + g)*Δt

        for i in range(dim):
            Xs[i] = Xn[i] + a21*K1[i]
        contact = _multi_drift(t + a21*Δt, Xs, P, ranges, program, origins, terms, binding, f)
        if contact[0] >= 0:
            return contact, t + a21*Δt
        for i in range(dim):
            g = 0.0
            for j in range(num_noises):
                g += G[i, j] * dW[k, 1, j]
            K2[i] = (f[i] + g)*Δt

        for i in range(dim):
            Xs[i] = Xn[i] + a31*K1[i] + a32*K2[i]
        contact = _multi_drift(t + (a31 + a32)*Δt, Xs, P, ranges, program, origins, terms, binding, f)
        if contact[0] >= 0:
            return contact, t + (a31 + a32)*Δt
        for i in range(dim):
            g = 0.0
            for j in range(num_noises):
                g += G[i, j] * dW[k, 2, j]
            K3[i] = (f[i] + g)*Δt

        for i in range(dim):
            Xs[i] = Xn[i] + a41*K1[i] + a42*K2[i] + a43*K3[i]
        contact = _multi_drift(t + (a41 + a42 + a43)*Δt, Xs, P, ranges, program, origins, terms, binding, f)
        if contact[0] >= 0:
            return contact, t + (a41 + a42 + a43)*Δt
        for i in range(dim):
            g = 0.0
            for j in range(num_noises):
                g += G[i, j] * dW[k, 3, j]
            K4[i] = (f[i] + g)*Δt

        for i in range(dim):
            X[n + 1, i] = Xn[i] + α1*K1[i] + α2*K2[i] + α3*K3[i] + α4*K4[i]
    return NO_CONTACT, 0.0


@njit(cache=True, error_model='numpy')
def _heun_chunk(X, start, time_array, dP, Δt, P, ranges, program, origins, terms, binding):
    """
    Heun over one chunk of steps, in place on X; dP = (normals·σ) Gᵀ per step. Returns (contact, t) as
    _kasdin_chunk
    """
    dim = X.shape[1]
    f = np.empty(dim)
    K1 = np.empty(dim)
    Xs = np.empty(dim)
    for k in range(dP.shape[0]):
        n = start + k
        t = time_array[n]
        Xn = X[n]
        contact = _multi_drift(t, Xn, P, ranges, program, origins, terms, binding, f)
        if contact[0] >= 0:
            return contact, t
        for i in range(dim):
            K1[i] = f[i]*Δt + dP[k, i]
            Xs[i] = Xn[i] + K1[i]
        contact = _multi_drift(t + Δt, Xs, P, ranges, program, origins, terms, binding, f)
        if contact[0] >= 0:
            return contact, t + Δt
        for i in range(dim):
            X[n + 1, i] = Xn[i] + 0.5 * (K1[i] + (f[i]*Δt + dP[k, i]))
    return NO_CONTACT, 0.0


@njit(cache=True, error_model='numpy')
def _baoab_chunk(X, start, time_array, dP, Δt, c_ou, F, P, ranges, program, origins, terms, binding):
    """
    BAOAB symplectic Langevin splitting over one chunk of steps for N particles, in place on X; returns
    (contact, t) as _kasdin_chunk
    """
    N = P.shape[0]
    dim = 6 * N
    half_dt = 0.5 * Δt
    num_steps = time_array.shape[0]
    X_zero_p = np.zeros(dim)
    f = np.empty(dim)
    p_tmp = np.empty(3 * N)
    q_tmp = np.empty(3 * N)
    for k in range(dP.shape[0]):
        n = start + k
        Xn = X[n]
        for j in range(N):
            inv_m = 1.0 / P[j, _M]
            for a in range(3):
                idx = 3 * j + a
                # B (half kick)
                p_half = Xn[6 * j + 3 + a] + half_dt * F[idx]
                # A (half drift)
                q_half = Xn[6 * j + a] + half_dt * inv_m * p_half
                # O (exact OU)
                p_ou = c_ou[idx] * p_half + dP[k, idx]
                # A (half drift)
                q_next = q_half + half_dt * inv_m * p_ou
                p_tmp[idx] = p_ou
                q_tmp[idx] = q_next
                X_zero_p[6 * j + a] = q_next
                X_zero_p[6 * j + 3 + a] = 0.0
        # B (half kick at t_{n+1}, q_{n+1})
        t_next = time_array[n + 1] if n + 1 < num_steps else time_array[n] + Δt
        contact = _multi_drift(t_next, X_zero_p, P, ranges, program, origins, terms, binding, f)
        if contact[0] >= 0:
            return contact, t_next
        for j in range(N):
            for a in range(3):
                idx = 3 * j + a
                F[idx] = f[6 * j + 3 + a]
                X[n + 1, 6 * j + a] = q_tmp[idx]
                X[n + 1, 6 * j + 3 + a] = p_tmp[idx] + half_dt * F[idx]
    return NO_CONTACT, 0.0


def integrate_multi_particle(sim, integrator, G, S, X0, time_array):
    """
    The compiled equivalent of integrator.integrate(sim.drift, G, S, X0, ...) for a
    MultiParticleFreeSpaceSimulation; returns the states, shape (len(time_array) + 1, 6N)
    """
    Δt = sim.Δt
    num_steps = len(time_array)
    P = np.array([free_space_parameters(single)[0] for single in sim.single_particle_systems])
    origins = np.ascontiguousarray(sim.trap_positions, dtype=np.float64)
    terms = pair_terms(sim)
    program = element_program(sim.single_particle_systems)
    ranges = program.ranges
    arrays = program.arrays
    binding = binding_arguments(sim.interactions, sim.particles)
    G = np.ascontiguousarray(G, dtype=np.float64)
    time_array = np.ascontiguousarray(time_array, dtype=np.float64)
    X = np.zeros([num_steps + 1, len(X0)])
    X[0] = X0
    if integrator.name == 'vector_4':
        c = np.array([
            integrator.a21, integrator.a31, integrator.a32, integrator.a41, integrator.a42, integrator.a43,
            integrator.α1, integrator.α2, integrator.α3, integrator.α4,
        ], dtype=np.float64)
        Σ = integrator.noise_std(S, Δt)
        for start, normals in sim._noise_chunks(num_steps, integrator.num_stages, len(S)):
            dW = normals * Σ
            contact, t = _kasdin_chunk(X, start, time_array, dW, G, Δt, c, P, ranges, arrays, origins, terms, binding)
            _check_chunk(sim, X[start:start + len(dW)], contact, t)
    elif integrator.name == 'vector_2':
        σ = integrator.noise_std(S, Δt)
        for start, normals in sim._noise_chunks(num_steps, integrator.num_stages, len(S)):
            dP = np.ascontiguousarray((normals[:, 0, :] * σ) @ G.T)
            contact, t = _heun_chunk(X, start, time_array, dP, Δt, P, ranges, arrays, origins, terms, binding)
            _check_chunk(sim, X[start:start + len(dP)], contact, t)
    elif integrator.name == 'baoab':
        if num_steps > 0:
            from levisim.simulation.integrators import _ou_coefficients
            N = P.shape[0]
            p_idx = np.concatenate([np.arange(6 * j + 3, 6 * j + 6) for j in range(N)])
            gamma = np.concatenate([[P[j, _GAMMA_X], P[j, _GAMMA_Y], P[j, _GAMMA_Z]] for j in range(N)])
            c_ou, L_ou = _ou_coefficients(gamma, G[p_idx], S, Δt)
            c_ou = np.ascontiguousarray(c_ou, dtype=np.float64)
            X_zero_p = np.ascontiguousarray(X0, dtype=np.float64).copy()
            X_zero_p[p_idx] = 0.0
            f0 = np.empty(len(X0), dtype=np.float64)
            contact = _multi_drift(time_array[0], X_zero_p, P, ranges, arrays, origins, terms, binding, f0)
            check_contact(sim, contact, time_array[0])
            F = np.ascontiguousarray(f0[p_idx], dtype=np.float64)
            for start, normals in sim._noise_chunks(num_steps, integrator.num_stages, 3 * N):
                dP = np.ascontiguousarray(normals[:, 0, :] @ L_ou.T)
                contact, t = _baoab_chunk(X, start, time_array, dP, Δt, c_ou, F, P, ranges, arrays, origins, terms,
                                          binding)
                _check_chunk(sim, X[start:start + len(dP)], contact, t)
    else:
        raise ValueError(f'No compiled kernel for the integrator {integrator!r}')
    return X
