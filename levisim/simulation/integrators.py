"""
Stochastic integrators for additive-noise Langevin equations, dX = F(t, X) dt + G dW

Each integrator advances a state vector X with a user-supplied drift function F(t, X), a constant
noise matrix G (shape (state dimension, number of noises)) and a vector S of the noises' two-sided
spectral densities, so that dW_k has variance S_k dt. The random numbers come from a
`noise_chunks(num_steps, num_stages, num_noises)` generator (see
`StochasticSimulation._noise_chunks`), which yields standard normals in blocks. An integrator
declares how many normals it consumes per noise and per step (`num_stages`), so any simulation that
provides F, G and S can use any integrator without knowing its internals.

These are the schemes of levisim's free-space `Simulation`, moved here unchanged: the arithmetic is
written exactly as before, so seeded trajectories are bit-identical to earlier versions.

- `KasdinRK4` ('vector_4'): Kasdin's four-stage stochastic Runge-Kutta method (3rd-order deterministic;
  N. J. Kasdin, J. Guid. Control Dyn. 18(1), 114-120 (1995))
- `Heun` ('vector_2'): improved Euler (Heun) scheme for additive noise, strong order 1 (Kloeden and
  Platen, Numerical Solution of Stochastic Differential Equations (Springer, 1992))
- `BAOAB` ('baoab'): symplectic Langevin splitting integrator (Leimkuhler and Matthews, Appl. Math.
  Res. Express 2013(1), 34-56 (2013); Molecular Dynamics (Springer, 2015), Ch. 7 §7.3) with exact
  Ornstein-Uhlenbeck momentum step (Risken, The Fokker-Planck Equation, 2nd ed. (Springer, 1989),
  Ch. 3 §3.1-3.2); reduces to Velocity-Verlet when damping is zero

For exact linear Gaussian SDEs (e.g. `CavitySimulation`), see `van_loan_discretisation` in
`levisim.simulation.cavity` (C. F. Van Loan, IEEE Trans. Autom. Control 23, 395-404 (1978)).
"""

import numpy as np

from levisim.core.logger import logger

__all__ = [
    'BAOAB',
    'INTEGRATORS',
    'Heun',
    'Integrator',
    'KasdinRK4',
    'get_integrator',
]


class Integrator:
    """
    Base class of the stochastic integrators

    Subclasses define

    - `name`: the `RK_method` string that selects them
    - `num_stages`: standard normals drawn per noise and per step
    - `stage_offsets`: the times t + c Δt (as the fractions c) at which the drift is evaluated
      within a step, used e.g. to tell which time-dependent forces were active
    - `noise_std(S, Δt)`: the standard deviations that scale the standard normals
    - `integrate(...)`: the time loop
    """
    name = None
    num_stages = None
    stage_offsets = ()

    def noise_std(self, S, Δt):
        """Standard deviations applied to the standard normals of one step [units of √S·√Hz or √S/√s]"""
        raise NotImplementedError

    def integrate(
        self, drift, G, S, X0, time_array, Δt, noise_chunks, *,
        debug=False, trace_steps=False, project=None, noise_apply=None, impulse=None,
    ):
        """
        Integrates dX = drift(t, X) dt + G dW from X0 over the time points in time_array

        Arguments::

            drift: callable (t, X) -> dX/dt (deterministic part)
            G: constant noise matrix, shape (len(X0), len(S))
            S: two-sided spectral densities of the independent noises dW_k
            X0: initial state
            time_array: start times of the steps (one per step) [s]
            Δt: time step [s]
            noise_chunks: generator function (num_steps, num_stages, num_noises) ->
                (start_index, standard normals of shape (n, num_stages, num_noises))
            debug, trace_steps: extra DEBUG / per-step TRACE logging
            project: optional callable X -> X applied to the state after every full step (a
                projection onto a constraint manifold, e.g. renormalising the quaternion of a
                rigid body); None (the default) leaves the steps untouched
            impulse: optional callable (t0, t1) -> the change of the state between t0 and t1 by
                impulsive forces, which drift leaves out (the kicks of a trap). It is applied as a
                constant force over each step, impulse(t, t + Δt)/Δt, so a pulse delivers its whole
                impulse even if it is shorter than a step or starts within one

        Returns X of shape (len(time_array) + 1, len(X0)), with X[0] = X0.
        """
        raise NotImplementedError

    def __repr__(self):
        return f'{type(self).__name__}(name={self.name!r})'


def _step_end(time_array, n, Δt):
    """End of step n: the start of the next one, so that the steps cover the time without gaps [s]"""
    return time_array[n + 1] if n + 1 < len(time_array) else time_array[n] + Δt


def _allocate(X0, num_steps):
    """State array of num_steps + 1 rows (the first is the initial condition X0)"""
    X = np.zeros([num_steps + 1, len(X0)])
    X[0] = X0
    return X


class KasdinRK4(Integrator):
    """
    Kasdin's four-stage stochastic Runge-Kutta method ('vector_4')

    Coefficients from N. J. Kasdin, J. Guid. Control Dyn. 18(1), 114-120 (1995),
    doi:10.2514/3.56665 (see also N. J. Kasdin, Proc. IEEE 83, 802-827 (1995),
    doi:10.1109/5.381848, after Eq. 80, with h = Δt): the IID stage noises W_i have variance
    q_i Q/h, where Q is the spectral density of the input white noise.

    Accuracy note: despite having four stages, Kasdin's coefficient set is only 3rd-order
    deterministically (bᵀ A³ e ≈ 5.586e-5 ≠ 1/24), which introduces a spurious numerical damping
    Γ_num ≈ (1/12) Ω⁴ Δt³ on an oscillator of angular frequency Ω. In high vacuum where Γ ≲ Γ_num
    this drains thermal energy and violates equipartition: the stationary energy is
    ≈ k_B T Γ / (Γ + Γ_num) (e.g. 0.03 k_B T along z of the default Trap at 1e-6 mbar and
    Δt = 0.1 μs); use `BAOAB` ('baoab') or choose Δt small enough that (1/12) Ω⁴ Δt³ ≪ Γ. The
    simulations warn when an energy changes by more than 10 % (`levisim.simulation.time_step`).
    """
    name = 'vector_4'
    num_stages = 4

    # noise variance weights, q1, q2, q3, q4
    q = (3.99956364361748, 1.64524970733585, 1.59330355118722, 0.26330006501868)
    # stage 2 weight
    a21 = 0.66667754298442
    # stage 3 weights
    a31, a32 = np.array([0.63493935027993, 0.00342761715422])
    # stage 4 weights
    a41, a42, a43 = np.array([-2.32428921184321, 2.69723745129487, 0.29093673271592])
    # solution weights
    α1, α2, α3, α4 = np.array([0.25001351164789, 0.67428574806272, -0.00831795169360, 0.08401868181222])

    @property
    def stage_offsets(self):
        return (0.0, self.a21, self.a31 + self.a32, self.a41 + self.a42 + self.a43)

    def noise_std(self, S, Δt):
        """
        Σ[i, k] = √(q_i S_k / Δt): standard deviations of the stage forces, stage i = 1..4, noise k
        [√S/√s]
        """
        return np.sqrt(np.outer(self.q, S) / Δt)

    def integrate(
        self, drift, G, S, X0, time_array, Δt, noise_chunks, *,
        debug=False, trace_steps=False, project=None, noise_apply=None, impulse=None,
    ):
        num_steps = len(time_array)
        X = _allocate(X0, num_steps)
        a21, a31, a32, a41, a42, a43 = self.a21, self.a31, self.a32, self.a41, self.a42, self.a43
        α1, α2, α3, α4 = self.α1, self.α2, self.α3, self.α4
        Σ = self.noise_std(S, Δt)

        if debug and len(S) > 0:
            # here, 1/√Δt is applied to the dW's outside the loop, then Δt in the loop
            # overall: √Δt
            logger.debug(f'Thermal force noise st.devs √(qi.Q/Δt) * Δt: {Σ[:, 0] * Δt}')
            logger.debug(f'Directed force noise st.devs √(qi.Q/Δt) * Δt: {Σ[:, -1] * Δt}')

        for start, normals in noise_chunks(num_steps, self.num_stages, len(S)):
            # stage forces; equivalent to the per-step dWi = Σ[i] * N(0, 1) of earlier versions,
            # drawn in the same order (dW1[0..K-1], dW2[...], dW3[...], dW4[...] per step)
            dW = normals * Σ
            for k in range(len(normals)):
                n = start + k
                t = time_array[n]
                Xn = X[n]
                dW1, dW2, dW3, dW4 = dW[k]

                if noise_apply is None:
                    # .dot() must be used to apply the noise matrix to the dW vector!
                    g1 = G.dot(dW1)
                    g2 = G.dot(dW2)
                    g3 = G.dot(dW3)
                    g4 = G.dot(dW4)
                else:
                    g1 = noise_apply(Xn, dW1)
                    g2 = noise_apply(Xn, dW2)
                    g3 = noise_apply(Xn, dW3)
                    g4 = noise_apply(Xn, dW4)
                if impulse is not None:
                    f = impulse(t, _step_end(time_array, n, Δt)) / Δt
                    g1, g2, g3, g4 = g1 + f, g2 + f, g3 + f, g4 + f

                # step 1
                K1 = (drift(t, Xn) + g1)*Δt

                # step 2
                t2 = t + a21*Δt
                X2 = Xn + a21*K1
                K2 = (drift(t2, X2) + g2)*Δt

                # step 3
                t3 = t + (a31 + a32)*Δt
                X3 = Xn + a31*K1 + a32*K2
                K3 = (drift(t3, X3) + g3)*Δt

                # step 4
                t4 = t + (a41 + a42 + a43)*Δt
                X4 = Xn + a41*K1 + a42*K2 + a43*K3
                K4 = (drift(t4, X4) + g4)*Δt

                # solution
                X[n + 1] = Xn + α1*K1 + α2*K2 + α3*K3 + α4*K4
                if project is not None:
                    X[n + 1] = project(X[n + 1])

                if trace_steps:
                    logger.trace(
                        'RK loop #{}: dW={}, K1={}, K2={}, K3={}, K4={}, X={}',
                        n + 1, dW[k], K1, K2, K3, K4, X[n + 1],
                    )
        return X


class Heun(Integrator):
    """
    Improved Euler (Heun) scheme for additive noise ('vector_2'), strong order 1

    Following P. E. Kloeden and E. Platen, Numerical Solution of Stochastic Differential Equations
    (Springer, 1992), and A. J. Roberts, arXiv:1210.0933 (see
    https://en.wikipedia.org/wiki/Runge–Kutta_method_(SDE)#Variation_of_the_Improved_Euler_is_flexible),
    for dX = a dt + b dW ::

        K1 = a(t, X) Δt + (ΔW - S√Δt) b(t, X)
        K2 = a(t + Δt, X + K1) Δt + (ΔW + S√Δt) b(t + Δt, X + K1)
        X[n + 1] = X[n] + (K1 + K2) / 2,   S = ±1 with equal probability

    With b = G·√S_k constant (additive noise) the ±S√Δt terms cancel exactly in K1 + K2, so S need
    not be drawn: the scheme reduces to Heun's method with one ΔW per step.

    Stability note: Heun adds energy to an oscillator of frequency Ω at the rate (1/4) Ω⁴ Δt³. Against
    a damping Γ the stationary energy is ≈ k_B T Γ / (Γ - (1/4) Ω⁴ Δt³), and for a smaller Γ
    (amplification factor ``|1 + λΔt + ½(λΔt)²| > 1``) the motion blows up exponentially, as in lightly
    damped / high-vacuum traps. It also raises the frequency by the fraction (ΩΔt)²/6. Use `BAOAB`
    ('baoab') or `KasdinRK4` ('vector_4') instead; the simulations warn when an energy changes by more
    than 10 % or a frequency by more than 1 % (`levisim.simulation.time_step`).
    """
    name = 'vector_2'
    num_stages = 1
    stage_offsets = (0.0, 1.0)

    def noise_std(self, S, Δt):
        """σ_k = √(S_k Δt): standard deviations of the increments ΔW_k of one step [√S·√s]"""
        return np.sqrt(Δt * np.asarray(S))

    def integrate(
        self, drift, G, S, X0, time_array, Δt, noise_chunks, *,
        debug=False, trace_steps=False, project=None, noise_apply=None, impulse=None,
    ):
        num_steps = len(time_array)
        X = _allocate(X0, num_steps)
        σ = self.noise_std(S, Δt)
        for start, normals in noise_chunks(num_steps, self.num_stages, len(S)):
            if noise_apply is None:
                dP = (normals[:, 0, :] * σ) @ G.T  # noise increments of the state, shape (n, len(X0))
            else:
                dW = normals[:, 0, :] * σ
            for k in range(len(normals)):
                n = start + k
                t = time_array[n]
                dP_k = dP[k] if noise_apply is None else noise_apply(X[n], dW[k])
                if impulse is not None:
                    dP_k = dP_k + impulse(t, _step_end(time_array, n, Δt))
                K1 = drift(t, X[n])*Δt + dP_k
                K2 = drift(t + Δt, X[n] + K1)*Δt + dP_k
                X[n + 1] = X[n] + 0.5 * (K1 + K2)
                if project is not None:
                    X[n + 1] = project(X[n + 1])
                if trace_steps:
                    logger.trace('Heun loop #{}: dP={}, K1={}, K2={}, X={}', n + 1, dP_k, K1, K2, X[n + 1])
        return X


def _ou_coefficients(gamma, G_p, S, Δt):
    """
    Exact Ornstein-Uhlenbeck step coefficients (c_ou, L_ou) for dp = -diag(gamma) p dt + G_p dW
    with Var(dW_k) = S_k dt over step Δt (Risken, The Fokker-Planck Equation, 2nd ed. (Springer,
    1989), Ch. 3 §3.1-3.2).

    Returns c_ou = exp(-gamma Δt) (shape (d,)) and L_ou (shape (d, d)) such that
    L_ou @ L_ou.T = Σ_OU, where (Σ_OU)_{ab} = D_{ab} * (1 - exp(-(gamma_a + gamma_b) Δt)) / (gamma_a + gamma_b)
    with D = G_p diag(S) G_p.T (and the exact limit Δt when gamma_a + gamma_b = 0).
    """
    gamma = np.asarray(gamma, dtype=float)
    G_p = np.asarray(G_p, dtype=float)
    S = np.asarray(S, dtype=float)
    d = len(gamma)
    c_ou = np.exp(-gamma * Δt)
    if len(S) == 0 or not np.any(S):
        return c_ou, np.zeros((d, d), dtype=float)
    D = (G_p * S) @ G_p.T
    gsum = gamma[:, None] + gamma[None, :]
    x = gsum * Δt
    safe_gsum = np.where(np.abs(x) > 1e-8, gsum, 1.0)
    phi = np.where(
        np.abs(x) > 1e-8,
        -np.expm1(-x) / safe_gsum,
        Δt * (1.0 - 0.5 * x + (x * x) / 6.0),
    )
    sigma_ou = 0.5 * (D * phi + (D * phi).T)
    diag = np.diag(sigma_ou)
    # relative test: Σ_OU is a momentum covariance, ~1e-45 kg² m² s⁻² in SI units, so an absolute
    # floor would treat any correlated noise as diagonal
    off_diag = np.max(np.abs(sigma_ou - np.diag(diag)))
    if off_diag <= 1e-12 * np.max(np.abs(diag)):
        return c_ou, np.diag(np.sqrt(np.clip(diag, 0.0, None)))
    eigvals, eigvecs = np.linalg.eigh(sigma_ou)
    L_ou = eigvecs * np.sqrt(np.clip(eigvals, 0.0, None))
    return c_ou, L_ou


class BAOAB(Integrator):
    """
    Symplectic Langevin splitting integrator ('baoab'; B. Leimkuhler and C. Matthews, Appl. Math.
    Res. Express 2013(1), 34-56 (2013); Molecular Dynamics: With Deterministic and Stochastic
    Numerical Methods (Springer, 2015), Ch. 7 §7.3)

    Splits canonical Langevin dynamics dq = M⁻¹ p dt, dp = F(t, q) dt - Γ p dt + G_p dW into::

        B (Δt/2):  p ← p + ½ Δt F(t, q)
        A (Δt/2):  q ← q + ½ Δt M⁻¹ p
        O (Δt):    p ← exp(-Γ Δt) p + L_OU ξ      (exact Ornstein-Uhlenbeck step)
        A (Δt/2):  q ← q + ½ Δt M⁻¹ p
        B (Δt/2):  p ← p + ½ Δt F(t + Δt, q)

    An impulse J of the step (see `Integrator.integrate`) is added as ½ J in each of the two B steps.

    Properties:

    - When Γ = 0 and S = 0, reduces identically to symplectic Velocity-Verlet (zero secular energy
      drift in harmonic and anharmonic conservative traps).
    - On a harmonic oscillator the stationary position variance is exact, ⟨x²⟩ = k_B T / (m Ω²),
      for any Γ and any stable Δt (ΩΔt < 2), even in ultra-high vacuum (Γ ≪ Ω), avoiding the spurious
      numerical damping of `KasdinRK4` and the instability of `Heun`. The momentum variance carries
      an O(Δt²) error, ⟨p²⟩ = m k_B T [1 - (ΩΔt)²/4].
    - Requires canonical (q, p) state vectors of length 6N (3D particles) or 2 (1D oscillator), with
      noise acting only on momenta.
    - The momenta may enter the drift only as above: a velocity p/m and a friction -Γj·pj with a
      constant rate per coordinate. Any other force that depends on p (the magnetic force on a
      charge, a friction that depends on the position) raises a ValueError, since the splitting
      would leave it out.
    """
    name = 'baoab'
    num_stages = 1
    stage_offsets = (0.0, 1.0)

    def noise_std(self, S, Δt):
        """Standard deviations of the underlying Wiener increments √(S_k Δt) [√S·√s]"""
        return np.sqrt(Δt * np.asarray(S))

    @staticmethod
    def _canonical_indices(dim):
        if dim > 0 and dim % 6 == 0:
            n_particles = dim // 6
            q_idx = np.concatenate([np.arange(6 * i, 6 * i + 3) for i in range(n_particles)])
            p_idx = q_idx + 3
            return q_idx, p_idx
        if dim == 2:
            return np.array([0]), np.array([1])
        raise ValueError(
            f'BAOAB requires canonical (r, p) state vectors of length 6N (or 2 for 1D), got dim={dim}'
        )

    def integrate(
        self, drift, G, S, X0, time_array, Δt, noise_chunks, *,
        debug=False, trace_steps=False, project=None, noise_apply=None, impulse=None,
    ):
        if noise_apply is not None:
            raise ValueError('BAOAB does not support state-dependent noise_apply')
        num_steps = len(time_array)
        X = _allocate(X0, num_steps)
        if num_steps == 0:
            return X

        dim = len(X0)
        q_idx, p_idx = self._canonical_indices(dim)
        d_p = len(p_idx)
        G = np.asarray(G, dtype=float)
        if np.any(G[q_idx]):
            raise ValueError('BAOAB requires noise to act only on momenta (G[q_idx] must be zero)')

        def refuse(t):
            raise ValueError(
                "RK_method='baoab' integrates dq = p/m dt, dp = F(t, q) dt - Γ p dt + noise with a constant friction rate Γ for"
                f' each coordinate, but this drift depends on the momenta in another way (seen at t = {t:.4g} s), which would be'
                " left out: use RK_method='vector_4'"
            )

        # Infer inverse masses M⁻¹ and diagonal damping Γ from the linear p-dependence of drift
        t0 = float(time_array[0])
        X_base = np.asarray(X0, dtype=float).copy()
        X_base[p_idx] = 0.0
        inv_m = np.empty(d_p, dtype=float)
        gamma = np.empty(d_p, dtype=float)
        others = np.zeros(dim)      # the largest effect of a momentum on the other coordinates
        for i in range(d_p):
            X_plus = X_base.copy()
            X_minus = X_base.copy()
            X_plus[p_idx[i]] = 1.0
            X_minus[p_idx[i]] = -1.0
            diff = 0.5 * (drift(t0, X_plus) - drift(t0, X_minus))
            inv_m[i] = diff[q_idx[i]]
            gamma[i] = -diff[p_idx[i]]
            diff[[q_idx[i], p_idx[i]]] = 0.0
            others = np.maximum(others, np.abs(diff))
        # a rate that changes a momentum by less than 0.1 % in the whole run does not matter
        slow = 1e-3 / (num_steps * Δt)
        if (np.any(others[q_idx] > 1e-9 * np.max(np.abs(inv_m)))
                or np.any(others[p_idx] > 1e-9 * np.max(np.abs(gamma)) + slow)):
            refuse(t0)

        c_ou, L_ou = _ou_coefficients(gamma, G[p_idx], S, Δt)
        half_dt = 0.5 * Δt
        axes = 3 if dim % 6 == 0 else 1     # per particle

        def largest(values):
            """The largest magnitude among the axes of each particle, for each of them"""
            return np.repeat(np.max(np.abs(values).reshape(-1, axes), axis=1), axes)

        def check_momenta(t, Xn, F):
            """Refuses a drift that in the state Xn, with the force F at its positions, is not (M⁻¹p, F - Γp)"""
            if not np.all(np.isfinite(Xn)):
                return
            p = Xn[p_idx]
            dX = np.asarray(drift(t, Xn), dtype=float)
            v, friction = inv_m * p, gamma * p
            negligible = 1e-9 * (largest(F) + largest(friction)) + slow * largest(p)
            if (np.any(np.abs(dX[q_idx] - v) > 1e-9 * largest(v))
                    or np.any(np.abs(dX[p_idx] - (F - friction)) > negligible)):
                refuse(t)

        # Initial conservative force F(t_0, q_0) (FSAL: reused at the start of each subsequent step)
        X_zero_p = X_base.copy()
        F = np.asarray(drift(t0, X_zero_p), dtype=float)[p_idx]

        for start, normals in noise_chunks(num_steps, self.num_stages, d_p):
            dP = normals[:, 0, :] @ L_ou.T
            for k in range(len(normals)):
                n = start + k
                q = X[n, q_idx]
                p = X[n, p_idx]
                t_next = _step_end(time_array, n, Δt)
                if impulse is not None:
                    # kept apart from F, which the next step uses again
                    half_J = 0.5 * impulse(time_array[n], t_next)[p_idx]
                    p = p + half_J

                # B (half kick)
                p_half = p + half_dt * F
                # A (half drift)
                q_half = q + half_dt * inv_m * p_half
                # O (exact Ornstein-Uhlenbeck momentum update)
                p_ou = c_ou * p_half + dP[k]
                # A (half drift)
                q_next = q_half + half_dt * inv_m * p_ou
                # B (half kick at t_{n+1}, q_{n+1})
                X_zero_p[q_idx] = q_next
                F = np.asarray(drift(float(t_next), X_zero_p), dtype=float)[p_idx]
                p_next = p_ou + half_dt * F
                if impulse is not None:
                    p_next = p_next + half_J

                X[n + 1, q_idx] = q_next
                X[n + 1, p_idx] = p_next
                if project is not None:
                    X[n + 1] = project(X[n + 1])
                    X_zero_p[q_idx] = X[n + 1, q_idx]
                    F = np.asarray(drift(float(t_next), X_zero_p), dtype=float)[p_idx]
                if trace_steps:
                    logger.trace('BAOAB loop #{}: dP={}, X={}', n + 1, dP[k], X[n + 1])
            if len(normals):
                check_momenta(float(t_next), X[n + 1], F)
        return X


INTEGRATORS = {
    KasdinRK4.name: KasdinRK4(),
    Heun.name: Heun(),
    BAOAB.name: BAOAB(),
}


def get_integrator(RK_method):
    """
    The Integrator registered under `RK_method` ('vector_4', 'vector_2', or 'baoab'); an Integrator
    instance is returned unchanged
    """
    if isinstance(RK_method, Integrator):
        return RK_method
    if RK_method in INTEGRATORS:
        return INTEGRATORS[RK_method]
    if RK_method == 'scalar_2':
        raise ValueError(
            "RK_method='scalar_2' has been removed: it drove x, y, z and the directed force with a "
            "single Wiener process, i.e. perfectly correlated thermal noise. Use 'baoab' (symplectic "
            "Langevin splitting), 'vector_4' (Kasdin stochastic RK), or 'vector_2' (improved Euler)."
        )
    raise ValueError(f"Unknown RK_method={RK_method!r}; use 'baoab', 'vector_4' or 'vector_2'")
