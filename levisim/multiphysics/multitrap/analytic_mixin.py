"""
Analytic methods of `MultiTrap`: ANALYTIC_INSIDE_CAVITY and ANALYTIC_CAVITY_OUTPUT (methods 6-7 of
`QuantumLinearTheoryMethod`)

Both eliminate the cavity field in closed form, so that the light only ever sees the collective
modes Q, Q† through the response sums D(0), D(±2) and the normalisation M_norm (see
`AnalyticMixin.analytic_kernel`), and never invert an N×N matrix. They share the hybridised positions
and differ only in which end of the input-output relations is solved first: ANALYTIC_INSIDE_CAVITY
gives the intracavity light from the 𝔽 transduction functions, ANALYTIC_CAVITY_OUTPUT the output light.

References
----------
- W. P. Bowen & G. J. Milburn, *Quantum Optomechanics* (CRC Press, 2015), Ch. 9 (*Arrays of Optomechanical Systems*)
- J. Iacoponi, M. Rademacher & T. S. Monteiro, *Phys. Rev. Research* **8**, 033286 (2026)
- A. Pontin et al., *Phys. Rev. Research* **5**, 013013 (2023); J. Vijayan et al., *Nat. Nanotechnol.* **18**, 49 (2023)
"""

import numpy as np
import itertools

from functools import cached_property


__all__ = [
    'AnalyticMixin',
]


class AnalyticMixin:
    """
    Collective coupling gbar, the closed-form response sums D(n), P and M_norm, the 𝔽 / 𝔽̄
    transduction functions, and the analytic noise vectors (methods 6-7)

    A mixin for `levisim.multiphysics.multitrap.MultiTrap`: it reads the dimensions, cavity and
    couplings set up by `MultiTrapBase`.
    """
    ################################################################################################
    # COLLECTIVE PROPERTIES
    # ----------------------------------------------------------------------------------------------
    @cached_property
    def gbar(self):
        """
        The total coupling rate for the phase-dependent collective modes Q,Q†
        [2π·Hz]
        """
        return np.sqrt(self.num_dimensions) * self.g_RMS

    @cached_property
    def coupling_phases(self):
        """
        Phase θjn of each dimension's complex light-mech coupling, Gjn = gjn·exp(iθjn)

        θjn = Φjn_CS + sign·φn + coupling_phase_offset, where Φjn_CS = 0 for x, y (amplitude
        quadrature) and π/2 for z (phase quadrature), φn is the phase of the tweezer trapping
        bead n, and sign is `tweezer_phase_sign_convention` (±1). Ordered as `self.labels`.
        [rad]
        """
        return np.array([
            dim.φ_coupling
            for dim in self.dimensions.values()
        ])

    @cached_property
    def coupling_quadrature_overlap_matrix(self):
        """
        Real antisymmetric matrix I_lp = Im(Gl*·Gp) = gl·gp·sin(θp - θl) over all pairs of dimensions

        It measures how far apart (in quadrature angle) two dimensions couple to the cavity light,
        and is the only way the coupling phases enter the cavity-mediated terms that can cancel
        (P and the thermal transduction coefficients). It is evaluated from the phase difference
        so that it is EXACTLY zero for pairs that couple to the same quadrature (equal tweezer
        phases, or x and y on the same bead) - which is what keeps those terms free of
        catastrophic cancellation when one dimension is driven on resonance.
        Ordered as `self.labels` on both axes.
        [(2π·Hz)²]
        """
        θ = self.coupling_phases
        g = np.array([dim.g for dim in self.dimensions.values()])
        return np.outer(g, g) * np.sin(θ[np.newaxis, :] - θ[:, np.newaxis])

    @cached_property
    def trap_dimension_indices(self):
        """
        For each trap (in order), the indices into `self.labels` of the dimensions of its bead
        [list of int arrays]
        """
        trap_indices = [dim.trap_index for dim in self.dimensions.values()]
        return [
            np.flatnonzero(np.array(trap_indices) == trap_index)
            for trap_index in sorted(set(trap_indices))
        ]

    @property
    def intra_bead_coupling_matrix(self):
        """
        The direct mechanical couplings between dimensions of the same bead

        `mechanical_coupling_matrix` with every entry between different beads set to zero: gxy, gxz
        or gyz (plus any toy `g_direct` within a bead). Ordered as `self.labels` on both axes.
        [2π·Hz]
        """
        raw = np.asarray(self.mechanical_coupling_matrix, dtype=float)
        cached = getattr(self, '_intra_bead_coupling_cache', None)
        if cached is not None and cached[0] == raw.tobytes():
            return cached[1]
        couplings = raw.copy()
        trap_indices = np.array([self.dimensions[label].trap_index for label in self.labels])
        couplings[trap_indices[:, None] != trap_indices[None, :]] = 0.0
        self._intra_bead_coupling_cache = (raw.tobytes(), couplings)
        return couplings

    def mechanical_coupling_structure(self):
        """
        (is_bead_local, groups) of `mechanical_coupling_matrix`

        Cached against `mechanical_coupling_matrix` contents so repeated frequency evaluations
        never re-run the connected-component BFS.
        [bool, list of int arrays]
        """
        couplings = np.asarray(self.mechanical_coupling_matrix, dtype=float)
        key = couplings.tobytes()
        cached = getattr(self, '_coupling_structure_cache', None)
        if cached is not None and cached[0] == key:
            return cached[1]

        trap_indices = np.array([self.dimensions[label].trap_index for label in self.labels])
        same_bead = trap_indices[:, None] == trap_indices[None, :]
        is_bead_local = bool(not np.any(couplings[~same_bead]) and np.array_equal(couplings, couplings.T))
        if is_bead_local:
            result = (True, list(self.trap_dimension_indices))
            self._coupling_structure_cache = (key, result)
            return result
        connected = same_bead | (couplings != 0) | (couplings.T != 0)
        group_of = -np.ones(self.num_dimensions, dtype=int)
        groups = []
        for start in range(self.num_dimensions):
            if group_of[start] >= 0:
                continue
            members, frontier = {start}, [start]
            while frontier:
                jj = frontier.pop()
                for kk in np.flatnonzero(connected[jj]):
                    if kk not in members:
                        members.add(int(kk))
                        frontier.append(int(kk))
            indices = np.array(sorted(members))
            group_of[indices] = len(groups)
            groups.append(indices)
        result = (False, groups)
        self._coupling_structure_cache = (key, result)
        return result

    ################################################################################################
    # FUNCTIONS OF ONLY FREQUENCY
    # ----------------------------------------------------------------------------------------------
    def analytic_kernel(self, ω):
        """
        Frequency-dependent building blocks shared by every analytic-method function at ω

        Eliminating the cavity field from the quantum Langevin equations ::

            a(ω)   = χC(ω)·[ i·Σ Gjn·qjn(ω) + √κ·a_in]
            a†(ω)  = χC*(-ω)·[-i·Σ Gjn*·qjn(ω) + √κ·a_in†]
            qjn(ω) = μjn(ω)·[i(Gjn*·a + Gjn·a†) + ...] + √Γjn·Q_THERMjn(ω)

        leaves, for the positions q (ordered as `self.labels`), ::

            (W⁻¹ - iC)·q = sources,   C = iχC·G*Gᵀ - iχC*·GG†  (rank 2: the two light channels)

        where W = (diag(1/μ) - i·g)⁻¹ is the mechanical response matrix, μjn = χjn(ω) - χjn*(-ω),
        and g = `mechanical_coupling_matrix` holds the direct mechanical couplings (gxy, gxz, gyz
        within a bead, and those between beads from interactions or toy g_direct). W is block
        diagonal over the groups of directly coupled dimensions (`mechanical_coupling_structure`):
        per bead when only the intra-bead couplings are present (W = diag(μ) for an uncoupled bead),
        a single N×N block when every particle interacts with every other. The cavity part (rank 2)
        is always eliminated in closed form. Each thermal drive enters through B⁻¹ = W·diag(1/μ).
        Because C has rank 2, the cavity field only ever sees three collective response sums ::

            D(0) = Gᵀ·W·G*,   D(2) = Gᵀ·W·G,   D(-2) = G*ᵀ·W·G*

        and the determinant of the remaining 2×2 light-only problem is the normalisation ::

            M_norm = 1 + ηm·D(0) - ξC·P,   P = D(0)² - D(2)·D(-2).

        NOTE: P is NOT evaluated as D(0)² - D(2)·D(-2). When the frequency grid hits a mechanical
        resonance exactly, ``|gjn²·μjn|`` ~ 1e13 rad/s for the toy parameters, and that subtraction
        loses ``~ε·|D(0)|²``, i.e. ~1e-9 of P. With unequal tweezer phases this error was then
        amplified ``~|Mjn| ~ 1e7`` in the resonant dimension's position (where the thermal drive and
        the cavity backaction nearly cancel), which was the 0.2-0.6% disagreement of the analytic
        position PSDs with LAM. The identity ::

            P = 2i·hᵀ·I·h̃,   h = W·G,   h̃ = W·G*,   I = `coupling_quadrature_overlap_matrix`

        involves no such subtraction, since I is exactly zero between dimensions coupling to the
        same quadrature. The same identity gives the brackets multiplying each dimension's
        thermal noise in a and a† without cancellation::

            F_Q·G + F_Q†·G*     → B⁻ᵀ·[G  - 2i·χC*(-ω)·Iᵀ·h ]
            FF_Q·G + FF_Q†·G*   → B⁻ᵀ·[G* - 2i·χC(ω)·Iᵀ·h̃]

        (with g_intra = 0, B⁻¹ = 1 and these are exactly the brackets of PRR 8).

        GENERAL W (inter-bead or non-reciprocal couplings, `mechanical_coupling_structure` gives
        is_bead_local = False). W is then not symmetric, and the a and a† equations see different
        collective sums ::

            D(0) = Gᵀ·W·G*,   D̄(0) = G*ᵀ·W·G   (= D(0) for symmetric W)
            M_norm = 1 + χC·D(0) - χC*(-ω)·D̄(0) - ξC·P
            P = D(0)·D̄(0) - D(2)·D(-2) = 2i·h_Lᵀ·I·h̃_L,   h_L = Wᵀ·G,   h̃_L = Wᵀ·G*

        The thermal brackets keep the form above with h = W·G, h̃ = W·G* and B⁻¹ = W·diag(1/μ); the
        cavity-input terms of the positions use h_L and h̃_L (see `analytic_hybridised_positions`).
        For symmetric W every expression reduces to the one above. The bead-local case keeps its
        original evaluation, so its numbers are unchanged.

        The result for the last ω requested is cached, since the analytic noise vectors call
        D, P and M_norm several times per frequency.
        [dict of complex arrays and scalars]
        """
        cached = getattr(self, '_analytic_kernel_cache', None)
        if cached is not None and cached[0] == ω:
            return cached[1]

        χC, χC_star = self.cavity.χC(ω), np.conjugate(self.cavity.χC(-ω))
        G = self.G_array
        G_star = np.conjugate(G)
        μ = np.array([dim.μm(ω) for dim in self.dimensions.values()])
        I = self.coupling_quadrature_overlap_matrix

        is_bead_local, groups = self.mechanical_coupling_structure()
        if not is_bead_local:
            kernel = self._general_analytic_kernel(ω, χC, χC_star, G, G_star, μ, I, groups)
            self._analytic_kernel_cache = (ω, kernel)
            return kernel

        # W⁻¹ = diag(1/μ) - i·g_intra per bead, and its inverse W. W is built by inverting W⁻¹
        # rather than as (I - i·diag(μ)·g_intra)⁻¹·diag(μ): on a resonance the latter matrix has a
        # condition number ~5e6 (3×2 OFF_NODE toy system), which cost ~4e-10 in W. Beads without
        # intra-bead coupling keep W = diag(μ) exactly.
        g_intra = self.intra_bead_coupling_matrix
        W = np.diag(μ)
        # B⁻¹ = W·diag(1/μ) maps each dimension's thermal drive to the bead's uncoupled response
        B_inv = np.eye(self.num_dimensions, dtype=np.complex128)
        W_inv_blocks = []
        for indices in self.trap_dimension_indices:
            block = np.ix_(indices, indices)
            W_inv_n = np.diag(1 / μ[indices]) - 1j * g_intra[block]
            W_inv_blocks.append(W_inv_n)
            if np.any(g_intra[block]):
                W[block] = np.linalg.inv(W_inv_n)
                B_inv[block] = W[block] / μ[np.newaxis, indices]

        h, h_tilde = W @ G, W @ G_star
        D0 = G @ h_tilde
        D2 = G @ h
        Dm2 = G_star @ h_tilde
        P = 2j * h @ I @ h_tilde

        kernel = dict(
            μ=μ,
            W=W,
            W_inv_blocks=W_inv_blocks,
            h=h,
            h_tilde=h_tilde,
            D={0: D0, 2: D2, -2: Dm2},
            P=P,
            M_norm=1 + self.cavity.ηm(ω) * D0 - self.cavity.ξC(ω) * P,
            # brackets multiplying each dimension's thermal noise in a and in a† (B⁻ᵀ is the identity
            # for beads without intra-bead coupling)
            thermal_a=B_inv.T @ (G - 2j * χC_star * (I.T @ h)),
            thermal_a_dag=B_inv.T @ (G_star - 2j * χC * (I.T @ h_tilde)),
            # the general-W entries (see the docstring), equal to the ones above for symmetric W
            D0_bar=D0,
            h_left=h,
            h_tilde_left=h_tilde,
            groups=self.trap_dimension_indices,
            is_bead_local=True,
        )
        self._analytic_kernel_cache = (ω, kernel)
        return kernel

    def _general_analytic_kernel(self, ω, χC, χC_star, G, G_star, μ, I, groups):
        """
        `analytic_kernel` for a general mechanical coupling matrix (between beads, or
        non-reciprocal): W is inverted per group of directly coupled dimensions
        """
        couplings = np.asarray(self.mechanical_coupling_matrix, dtype=float)
        W = np.zeros((self.num_dimensions, self.num_dimensions), dtype=np.complex128)
        B_inv = np.zeros_like(W)
        W_inv_blocks = []
        for indices in groups:
            block = np.ix_(indices, indices)
            W_inv_n = np.diag(1 / μ[indices]) - 1j * couplings[block]
            W_inv_blocks.append(W_inv_n)
            W[block] = np.linalg.inv(W_inv_n)
            B_inv[block] = W[block] / μ[np.newaxis, indices]
        h, h_tilde = W @ G, W @ G_star
        h_left, h_tilde_left = W.T @ G, W.T @ G_star
        D0 = G @ h_tilde
        D0_bar = G_star @ h
        D2 = G @ h
        Dm2 = G_star @ h_tilde
        P = 2j * h_left @ I @ h_tilde_left
        return {
            'μ': μ,
            'W': W,
            'W_inv_blocks': W_inv_blocks,
            'h': h,
            'h_tilde': h_tilde,
            'h_left': h_left,
            'h_tilde_left': h_tilde_left,
            'D': {0: D0, 2: D2, -2: Dm2},
            'D0_bar': D0_bar,
            'P': P,
            'M_norm': 1 + χC * D0 - χC_star * D0_bar - self.cavity.ξC(ω) * P,
            'thermal_a': B_inv.T @ (G - 2j * χC_star * (I.T @ h)),
            'thermal_a_dag': B_inv.T @ (G_star - 2j * χC * (I.T @ h_tilde)),
            'groups': groups,
            'is_bead_local': False,
        }

    def D0_bar(self, ω):
        """
        D̄(0) = G*ᵀ·W·G, the collective sum of the a† equation (see `analytic_kernel`); it equals
        D(0) unless the mechanical coupling matrix is non-symmetric or couples different beads
        [complex 2π·Hz]
        """
        return self.analytic_kernel(ω)['D0_bar']

    def D(self, n, ω):
        """
        Phase-dependent collective coupling and mechanical susceptibility rate

        ::

            D(0) = Gᵀ·W·G*,   D(2) = Gᵀ·W·G,   D(-2) = G*ᵀ·W·G*   (see `analytic_kernel`)

        which without intra-bead coupling (W = diag(μ)) are D(0) = Σ gjn²·μjn and
        D(±2) = Σ gjn²·μjn·exp(±2iθjn). Only n = 0, ±2 appear in the closed form.
        [complex 2π·Hz]
        """
        if n not in (0, 2, -2):
            raise ValueError(f'D(n) is only defined for n = 0, ±2, not {n=}')
        return self.analytic_kernel(ω)['D'][n]

    def P(self, ω):
        """
        Phase-dependent function that equals zero when all phases are equal

        P = D(0)² - D(2)·D(-2), evaluated in the cancellation-free form 2i·hᵀ·I·h̃ (see
        `analytic_kernel`). Without intra-bead coupling this equals
        4·Σ_(j<k) gj²·μj·gk²·μk·sin²(θj - θk), i.e. `P_via_Pjk` and `P_via_Pj`; those
        alternative forms (and M_norm_2 ... M_norm_N_2, and the K/H/U/N functions of `Dimension`)
        do NOT include intra-bead coupling.
        [complex (2π·Hz)²]
        """
        return self.analytic_kernel(ω)['P']

    def P_via_Pj(self, ω):
        """
        Alternative definition of P as a sum of contributions from each dimension
        [complex (2π·Hz)²]
        """
        return np.sum([
            dim.P(ω)
            for dim in self.dimensions.values()
        ])

    def P_via_Pj_2(self, ω):
        """
        Alternative definition of P as a sum of contributions from each dimension
        [complex (2π·Hz)²]
        """
        return np.sum([
            dim.P_2(ω)
            for dim in self.dimensions.values()
        ])

    def P_via_Pjk(self, ω):
        """
        Alternative definition of P as a sum of contributions from each pair of dimensions

        Only pairs coupling to different quadratures contribute: pairs with equal coupling
        phases θ (x and y on the same bead, or any two x/y dimensions in tweezers of equal phase)
        give sin²(0) = 0 exactly and are skipped. Pairs on the SAME bead still contribute when
        one of them is z, since z couples to the phase quadrature (θz - θx = π/2).
        [complex (2π·Hz)²]
        """
        return np.sum([
            self.Pjk(dim_pair, ω)
            for dim_pair in itertools.combinations(self.dimensions.values(), 2)
            if dim_pair[0].φ_coupling != dim_pair[1].φ_coupling
        ])

    def Pjk(self, dim_pair, ω):
        """
        Component of P contributed by a given pair of dimensions
        [complex (2π·Hz)²]
        """
        dim_jn, dim_km = dim_pair[0], dim_pair[1]
        return 4 * (
            dim_jn.g**2
            * dim_jn.μm(ω)
            * dim_km.g**2
            * dim_km.μm(ω)
            * np.sin(dim_jn.φ_coupling - dim_km.φ_coupling)**2
        )

    def M_norm(self, ω):
        """
        Normalisation function for transducing all input noises into the collective modes Q, Q†

        M_norm = 1 + ηm·D(0) - ξC·P, i.e. the determinant of the 2×2 light-only problem (for a general
        mechanical coupling matrix 1 + χC·D(0) - χC*(-ω)·D̄(0) - ξC·P, see `analytic_kernel`).
        NOTE: this used to show a larger relative difference than the alternative forms below
        because P was evaluated as D(0)² - D(2)·D(-2), which cancels catastrophically on a
        mechanical resonance (e.g. 7.8e-10 relative error at ω = Ωy2 for the 2×2
        PHASE_DEPENDENT toy system). The alternative forms sum K(ω), which is already built from
        sin² of phase differences. With P from `analytic_kernel` the error is at machine
        precision.
        [complex]
        """
        return self.analytic_kernel(ω)['M_norm']

    def M_norm_2(self, ω):
        """
        Alternative formulation of M_norm
        [complex]
        """
        return 1 + np.sum([
            dim.g**2
            * dim.μm(ω)
            * (self.cavity.ηm(ω) - self.cavity.ξC(ω) * dim.K(ω))
            for dim in self.dimensions.values()
        ])

    def M_norm_3(self, ω):
        """
        Alternative formulation of M_norm
        [complex]
        """
        return 1 + np.sum([
            dim.g**2
            * dim.μm(ω)
            * (self.cavity.ηm(ω) + self.cavity.χC(ω) * dim.H(ω))
            for dim in self.dimensions.values()
        ])

    def M_norm_4(self, ω):
        """
        Alternative formulation of M_norm
        [complex]
        """
        return 1 + np.sum([
            dim.g**2
            * dim.μm(ω)
            * (self.cavity.ηm(ω) - np.conjugate(self.cavity.χC(-ω)) * dim.H_dag(ω))
            for dim in self.dimensions.values()
        ])

    def M_norm_5(self, ω):
        """
        Alternative formulation of M_norm
        [complex]
        """
        return 1 + np.sum([
            dim.g**2
            * dim.μm(ω)
            * (self.cavity.χC(ω) * dim.U(ω) - np.conjugate(self.cavity.χC(-ω)))
            for dim in self.dimensions.values()
        ])

    def M_norm_6(self, ω):
        """
        Alternative formulation of M_norm
        [complex]
        """
        return 1 + np.sum([
            dim.g**2
            * dim.μm(ω)
            * (self.cavity.χC(ω) - np.conjugate(self.cavity.χC(-ω)) * dim.U_dag(ω))
            for dim in self.dimensions.values()
        ])

    def M_norm_7(self, ω):
        """
        Alternative formulation of M_norm
        [complex]
        """
        return 1 + 2j * self.cavity.ξC(ω) * np.sum([
            dim.g**2
            * dim.μm(ω)
            * (self.cavity.Δ_eff + 1j * dim.K(ω) / 2)
            for dim in self.dimensions.values()
        ])

    def M_norm_2_2(self, ω):
        """
        Alternative formulation of M_norm
        [complex]
        """
        return 1 + np.sum([
            dim.g**2
            * dim.μm(ω)
            * (self.cavity.ηm(ω) - self.cavity.ξC(ω) * dim.K_2(ω))
            for dim in self.dimensions.values()
        ])

    def M_norm_3_2(self, ω):
        """
        Alternative formulation of M_norm
        [complex]
        """
        return 1 + np.sum([
            dim.g**2
            * dim.μm(ω)
            * (self.cavity.ηm(ω) + self.cavity.χC(ω) * dim.H_2(ω))
            for dim in self.dimensions.values()
        ])

    def M_norm_4_2(self, ω):
        """
        Alternative formulation of M_norm
        [complex]
        """
        return 1 + np.sum([
            dim.g**2
            * dim.μm(ω)
            * (self.cavity.ηm(ω) - np.conjugate(self.cavity.χC(-ω)) * dim.H_dag_2(ω))
            for dim in self.dimensions.values()
        ])

    def M_norm_5_2(self, ω):
        """
        Alternative formulation of M_norm
        [complex]
        """
        return 1 + np.sum([
            dim.g**2
            * dim.μm(ω)
            * (self.cavity.χC(ω) * dim.U_2(ω) - np.conjugate(self.cavity.χC(-ω)))
            for dim in self.dimensions.values()
        ])

    def M_norm_6_2(self, ω):
        """
        Alternative formulation of M_norm
        [complex]
        """
        return 1 + np.sum([
            dim.g**2
            * dim.μm(ω)
            * (self.cavity.χC(ω) - np.conjugate(self.cavity.χC(-ω)) * dim.U_dag_2(ω))
            for dim in self.dimensions.values()
        ])

    def M_norm_7_2(self, ω):
        """
        Alternative formulation of M_norm
        [complex]
        """
        return 1 + 2j * self.cavity.ξC(ω) * np.sum([
            dim.g**2
            * dim.μm(ω)
            * (self.cavity.Δ_eff + 1j * dim.K_2(ω) / 2)
            for dim in self.dimensions.values()
        ])

    def M_norm_N(self, option, ω):
        """
        Alternative formulation of M_norm
        [complex]
        """
        return 1 + np.sum([
            dim.g**2
            * dim.μm(ω)
            * dim.N(option, ω)
            for dim in self.dimensions.values()
        ])

    def M_norm_N_2(self, option, ω):
        """
        Alternative formulation of M_norm
        [complex]
        """
        return 1 + np.sum([
            dim.g**2
            * dim.μm(ω)
            * dim.N_2(option, ω)
            for dim in self.dimensions.values()
        ])

    def Fa(self, ω):
        """
        Transduction function to collective mode Q
        from annihilation operator of cavity input noise photons a_in

        Q ∝ Fa·a_in
        [complex 1/√(2π·Hz)]
        """
        if self.gbar == 0:
            return 0j
        iκg = 1j * np.sqrt(self.cavity.κ) / self.gbar
        return iκg * (self.cavity.χC(ω) * self.D(0, ω) - self.cavity.ξC(ω) * self.P(ω))

    def FFa_dag(self, ω):
        """
        Transduction function to collective mode Q†
        from creation operator of cavity input noise photons a_in†

        Q† ∝ FFa_dag·a_in†
        [complex 1/√(2π·Hz)]
        """
        if self.gbar == 0:
            return 0j
        iκg = 1j * np.sqrt(self.cavity.κ) / self.gbar
        return iκg * (np.conjugate(self.cavity.χC(-ω)) * self.D0_bar(ω) + self.cavity.ξC(ω) * self.P(ω))

    def Fa_dag(self, ω):
        """
        Transduction function to collective mode Q
        from creation operator of cavity input noise photons a_in†

        Q ∝ Fa_dag·a_in†
        [complex 1/√(2π·Hz)]
        """
        if self.gbar == 0:
            return 0j
        iκg = 1j * np.sqrt(self.cavity.κ) / self.gbar
        return iκg * np.conjugate(self.cavity.χC(-ω)) * self.D(2, ω)

    def FFa(self, ω):
        """
        Transduction function to collective mode Q†

        Q† ∝ FFa·a_in
        i.e. from annihilation operator of cavity input noise photons a_in
        [complex 1/√(2π·Hz)]
        """
        if self.gbar == 0:
            return 0j
        iκg = 1j * np.sqrt(self.cavity.κ) / self.gbar
        return iκg * self.cavity.χC(ω) * self.D(-2, ω)

    def FQ(self, ω):
        """
        Transduction function to collective mode Q
        from annihilation operator of collective thermal noise mode Q_TOT

        Q ∝ FQ·Q_TOT
        [complex]
        """
        return 1 - np.conjugate(self.cavity.χC(-ω)) * self.D0_bar(ω)

    def FQ_dag(self, ω):
        """
        Transduction function to collective mode Q
        from creation operator of collective thermal noise mode Q_TOT†

        Q ∝ FQ_dag·Q_TOT†
        [complex]
        """
        return np.conjugate(self.cavity.χC(-ω)) * self.D(2, ω)

    def FFQ(self, ω):
        """
        Transduction function to collective mode Q†
        from annihilation operator of collective thermal noise mode Q_TOT

        Q† ∝ FFQ·Q_TOT
        [complex]
        """
        return -self.cavity.χC(ω) * self.D(-2, ω)

    def FFQ_dag(self, ω):
        """
        Transduction function to collective mode Q†
        from creation operator of collective thermal noise mode Q_TOT†

        Q† ∝ FFQ_dag·Q_TOT†
        [complex]
        """
        return 1 + self.cavity.χC(ω) * self.D(0, ω)

    def analytic_thermal_noise_vector(self, coefficients, ω):
        """
        Noise vector Σ cjn·√Γjn·(χjn(ω)·bjn_in + χjn*(-ω)·bjn_in†) for per-dimension coefficients cjn

        `coefficients` is ordered as `self.labels`; the light-noise entries (a_in, a_in†) are
        left at zero for the caller to fill.
        [complex 1/√(2π·Hz) × units of the coefficients]
        """
        self._require_rotating_wave_bath('analytic_thermal_noise_vector')
        noise_vector = np.zeros(self.num_operators, dtype=np.complex128)
        for coefficient, dim in zip(coefficients, self.dimensions.values()):
            index = dim.noise_index
            noise_vector[index] = coefficient * np.sqrt(dim.Γ) * dim.χ(ω)
            noise_vector[index + 1] = coefficient * np.sqrt(dim.Γ) * np.conjugate(dim.χ(-ω))
        return noise_vector

    ################################################################################################
    # LIGHT AND POSITION NOISE VECTORS
    # ----------------------------------------------------------------------------------------------
    def analytic_inside_cavity_light_noise_vectors(self, ω):
        """
        The intracavity light noise vectors a(ω), a†(ω) of ANALYTIC_INSIDE_CAVITY, from the
        transduction functions `Fa`, `Fa_dag`, `FFa`, `FFa_dag` and the thermal brackets of
        `analytic_kernel`
        """
        gbar, κ = self.gbar, self.cavity.κ
        χC, χC_star = self.cavity.χC(ω), np.conjugate(self.cavity.χC(-ω))
        M_norm_m1 = self.M_norm(ω)**(-1)
        kernel = self.analytic_kernel(ω)

        # a ∝ χC·[F_Q·Gjn + F_Q†·Gjn*]·√Γjn·(χjn·bjn_in + χjn*·bjn_in†), etc. - with the bracket
        # evaluated in the cancellation-free form of `analytic_kernel`
        a_hat = self.analytic_thermal_noise_vector(1j * χC * M_norm_m1 * kernel['thermal_a'], ω)
        a_hat[0] = χC * (1j * gbar * M_norm_m1 * self.Fa(ω) + np.sqrt(κ))
        a_hat[1] = χC * 1j * gbar * M_norm_m1 * self.Fa_dag(ω)

        a_dag = self.analytic_thermal_noise_vector(-1j * χC_star * M_norm_m1 * kernel['thermal_a_dag'], ω)
        a_dag[0] = χC_star * -1j * gbar * M_norm_m1 * self.FFa(ω)
        a_dag[1] = χC_star * (-1j * gbar * M_norm_m1 * self.FFa_dag(ω) + np.sqrt(κ))
        return a_hat, a_dag

    def analytic_cavity_output_light_noise_vectors(self, ω):
        """
        The intracavity light noise vectors a(ω), a†(ω) of ANALYTIC_CAVITY_OUTPUT, by reversing the
        input-output relations a = (a_out - a_in)/(-√κ) on `analytic_output_light_noise_vectors`
        """
        # reverse the input-output relations!
        a_out_hat, a_out_dag = self.analytic_output_light_noise_vectors(ω)
        a_out_hat[0] = a_out_hat[0] - 1
        a_out_dag[1] = a_out_dag[1] - 1
        κ = self.cavity.κ
        a_hat = a_out_hat / -np.sqrt(κ)
        a_dag = a_out_dag / -np.sqrt(κ)
        return a_hat, a_dag

    def analytic_output_light_noise_vectors(self, ω):
        """
        The output light noise vectors a_out(ω), a_out†(ω) of ANALYTIC_CAVITY_OUTPUT, in closed form
        """
        gbar, κ = self.gbar, self.cavity.κ
        χC, χC_star = self.cavity.χC(ω), np.conjugate(self.cavity.χC(-ω))
        M_norm_m1 = self.M_norm(ω)**(-1)
        kernel = self.analytic_kernel(ω)

        a_out_hat = self.analytic_thermal_noise_vector(
            -1j * np.sqrt(κ) * χC * M_norm_m1 * kernel['thermal_a'], ω
        )
        a_out_hat[0] = -1j * gbar * np.sqrt(κ) * χC * M_norm_m1 * self.Fa(ω) + 1 - κ * χC
        a_out_hat[1] = -1j * gbar * np.sqrt(κ) * χC * M_norm_m1 * self.Fa_dag(ω)

        a_out_dag = self.analytic_thermal_noise_vector(
            1j * np.sqrt(κ) * χC_star * M_norm_m1 * kernel['thermal_a_dag'], ω
        )
        a_out_dag[0] = 1j * gbar * np.sqrt(κ) * χC_star * M_norm_m1 * self.FFa(ω)
        a_out_dag[1] = 1j * gbar * np.sqrt(κ) * χC_star * M_norm_m1 * self.FFa_dag(ω) + 1 - κ * χC_star
        return a_out_hat, a_out_dag

    def analytic_response_matrix(self, ω):
        """
        Closed-form mechanical response matrix H ≡ (W⁻¹ - iC)⁻¹ of all dimensions, including the cavity

        (see `analytic_kernel` for W and C). The off-bead blocks follow from the Woodbury identity ::

            H = W + W·Φ·W / M_norm,   Φ = iC - 4ξC·I·W·I

        but on a bead's own block that sum cancels almost completely when one of its dimensions
        is driven on resonance (``|W| ~ |μ|`` is then up to ~1e7 times larger than the result). The
        on-bead blocks are therefore taken from the Schur complement instead, ::

            H_nn = (W_n⁻¹ - Φ_nn^(¬n) / M_norm^(¬n))⁻¹

        where ^(¬n) means the same quantity built from all the OTHER beads only, with
        Φ_nn^(¬n) = iC_nn - 4ξC·I_n,¬n·W_¬n·I_¬n,n. This is one small (axes × axes) inverse per
        bead (one per group of directly coupled dimensions, `mechanical_coupling_structure`, when
        beads interact; Φ then has Wᵀ in place of W), so the closed form inverts no matrix larger than
        a group. For a single uncoupled dimension it
        reduces to H_jj = μj·M_norm^(¬j)/M_norm: the dimension's susceptibility, renormalised by
        the cavity with and without it.
        Ordered as `self.labels` on both axes.
        [complex (2π·Hz)⁻¹]
        """
        kernel = self.analytic_kernel(ω)
        χC, χC_star = self.cavity.χC(ω), np.conjugate(self.cavity.χC(-ω))
        ηm, ξC = self.cavity.ηm(ω), self.cavity.ξC(ω)
        G, G_star = self.G_array, np.conjugate(self.G_array)
        I = self.coupling_quadrature_overlap_matrix
        W, M_norm = kernel['W'], kernel['M_norm']
        h, h_tilde = kernel['h'], kernel['h_tilde']

        C = 1j * χC * np.outer(G_star, G) - 1j * χC_star * np.outer(G, G_star)
        if kernel['is_bead_local']:
            Φ = 1j * C - 4 * ξC * (I @ W @ I)
        else:
            # Woodbury for a non-symmetric W: Φ = iC - 4ξC·I·Wᵀ·I
            Φ = 1j * C - 4 * ξC * (I @ W.T @ I)
        H = W + W @ Φ @ W / M_norm
        traps = kernel['groups']
        if kernel['is_bead_local']:
            D0_per_trap = np.array([G[n] @ h_tilde[n] for n in traps])
            P_per_trap_pair = np.array([[2j * h[n] @ I[np.ix_(n, m)] @ h_tilde[m] for m in traps] for n in traps])
        else:
            D0_per_trap = np.array([G[n] @ h_tilde[n] for n in traps])
            D0_bar_per_trap = np.array([G_star[n] @ h[n] for n in traps])
            h_left, h_tilde_left = kernel['h_left'], kernel['h_tilde_left']
            P_per_trap_pair = np.array([
                [2j * h_left[n] @ I[np.ix_(n, m)] @ h_tilde_left[m] for m in traps] for n in traps
            ])
        for ii, n in enumerate(traps):
            other_traps = [jj for jj in range(len(traps)) if jj != ii]
            others = np.concatenate([np.zeros(0, dtype=int)] + [traps[jj] for jj in other_traps])
            if kernel['is_bead_local']:
                M_norm_without_n = (
                    1
                    + ηm * np.sum(D0_per_trap[other_traps])
                    - ξC * np.sum(P_per_trap_pair[np.ix_(other_traps, other_traps)])
                )
                W_others = W[np.ix_(others, others)]
            else:
                M_norm_without_n = (
                    1
                    + χC * np.sum(D0_per_trap[other_traps])
                    - χC_star * np.sum(D0_bar_per_trap[other_traps])
                    - ξC * np.sum(P_per_trap_pair[np.ix_(other_traps, other_traps)])
                )
                W_others = W[np.ix_(others, others)].T
            Φ_nn_without_n = (
                1j * C[np.ix_(n, n)]
                - 4 * ξC * I[np.ix_(n, others)] @ W_others @ I[np.ix_(others, n)]
            )
            H[np.ix_(n, n)] = np.linalg.inv(kernel['W_inv_blocks'][ii] - Φ_nn_without_n / M_norm_without_n)
        return H

    def analytic_hybridisation_matrix(self, ω):
        """
        The hybridisation matrix D⁻¹ (inverse of `derangement_matrix`) from the closed form

        The derangement matrix is D = diag(μjn/Mjn)·(W⁻¹ - iC), so D⁻¹ = H·diag(Mjn/μjn) with H from
        `analytic_response_matrix`; it equals np.linalg.inv(self.derangement_matrix(ω)) without
        inverting an N×N matrix.
        Ordered as `self.labels` on both axes.
        [complex]
        """
        M_per_dimension = np.array([dim.M(ω) for dim in self.dimensions.values()])
        return self.analytic_response_matrix(ω) * (M_per_dimension / self.analytic_kernel(ω)['μ'])[np.newaxis, :]

    def analytic_hybridised_positions(self, method, ω):
        """
        All hybridised position noise vectors from the analytic closed form

        Each dimension's thermal noise reaches the positions through H·diag(1/μ) (H from
        `analytic_response_matrix`), and the cavity input noise through the light force ::

            q = W·i(G*·a + G·a†)   per unit a_in, a_in†

        written so that the resonant terms of D(0) and D(±2) do not have to cancel numerically.
        The positions are the same for both analytic methods (ANALYTIC_INSIDE_CAVITY and
        ANALYTIC_CAVITY_OUTPUT share this closed form). Rows are ordered as `self.labels`.
        [complex 1/√(2π·Hz)]
        """
        self._require_rotating_wave_bath(method)
        kernel = self.analytic_kernel(ω)
        κ = self.cavity.κ
        χC, χC_star = self.cavity.χC(ω), np.conjugate(self.cavity.χC(-ω))
        G, G_star = self.G_array, np.conjugate(self.G_array)
        I = self.coupling_quadrature_overlap_matrix
        μ, W, M_norm = kernel['μ'], kernel['W'], kernel['M_norm']

        positions = np.zeros((self.num_dimensions, self.num_operators), dtype=np.complex128)
        # cavity input noise
        # (h_left = Wᵀ·G and h̃_left = Wᵀ·G* are h and h̃ themselves for a symmetric W)
        positions[:, 0] = W @ (1j * χC * np.sqrt(κ) / M_norm * (G_star + 2j * χC_star * (I.T @ kernel['h_tilde_left'])))
        positions[:, 1] = W @ (1j * χC_star * np.sqrt(κ) / M_norm * (G + 2j * χC * (I.T @ kernel['h_left'])))
        # thermal noise
        thermal_response = self.analytic_response_matrix(ω) / μ[np.newaxis, :]
        for kk, dim in enumerate(self.dimensions.values()):
            index = dim.noise_index
            positions[:, index] = thermal_response[:, kk] * np.sqrt(dim.Γ) * dim.χ(ω)
            positions[:, index + 1] = thermal_response[:, kk] * np.sqrt(dim.Γ) * np.conjugate(dim.χ(-ω))
        return positions

    ################################################################################################
    # BATCHED VECTORIZED ANALYTIC SOLVERS OVER ω_range
    # ----------------------------------------------------------------------------------------------
    def _analytic_kernel_batch(self, ω_array):
        """
        Vectorized `analytic_kernel` evaluated over a 1D array of angular frequencies.
        """
        ω = np.asarray(ω_array, dtype=float)
        W_len = len(ω)
        N = self.num_dimensions

        χC = self.cavity.χC(ω)
        χC_star = np.conjugate(self.cavity.χC(-ω))
        ηm = χC - χC_star
        ξC = χC * χC_star

        dims = list(self.dimensions.values())
        Ω = np.array([d.Ω for d in dims], dtype=float)
        Γ = np.array([d.Γ for d in dims], dtype=float)
        χ = 1.0 / (-1j * (ω[:, None] - Ω[None, :]) + Γ[None, :] / 2.0)
        χ_star = np.conjugate(1.0 / (-1j * (-ω[:, None] - Ω[None, :]) + Γ[None, :] / 2.0))
        μ = χ - χ_star

        G = self.G_array
        G_star = np.conjugate(G)
        I = self.coupling_quadrature_overlap_matrix
        is_bead_local, groups = self.mechanical_coupling_structure()

        g_mat = self.intra_bead_coupling_matrix if is_bead_local else np.asarray(self.mechanical_coupling_matrix, dtype=float)
        W = np.zeros((W_len, N, N), dtype=np.complex128)
        B_inv = np.zeros((W_len, N, N), dtype=np.complex128)
        dim_idx = np.arange(N)
        if is_bead_local:
            W[:, dim_idx, dim_idx] = μ
            B_inv[:, dim_idx, dim_idx] = 1.0

        W_inv_blocks = []
        for indices in groups:
            k = len(indices)
            g_sub = g_mat[np.ix_(indices, indices)]
            W_inv_n = np.zeros((W_len, k, k), dtype=np.complex128)
            local_idx = np.arange(k)
            W_inv_n[:, local_idx, local_idx] = 1.0 / μ[:, indices]
            W_inv_n -= 1j * g_sub[None, :, :]
            W_inv_blocks.append(W_inv_n)
            if (not is_bead_local) or np.any(g_sub):
                W_n = np.linalg.inv(W_inv_n)
                W[:, indices[:, None], indices[None, :]] = W_n
                B_inv[:, indices[:, None], indices[None, :]] = W_n / μ[:, None, indices]

        h = np.einsum('wij,j->wi', W, G)
        h_tilde = np.einsum('wij,j->wi', W, G_star)
        if is_bead_local:
            h_left, h_tilde_left = h, h_tilde
        else:
            h_left = np.einsum('wji,j->wi', W, G)
            h_tilde_left = np.einsum('wji,j->wi', W, G_star)

        D0 = h_tilde @ G
        D0_bar = D0 if is_bead_local else (h @ G_star)
        D2 = h @ G
        Dm2 = h_tilde @ G_star
        P = 2j * np.einsum('wi,ij,wj->w', h_left, I, h_tilde_left)
        M_norm = (1.0 + ηm * D0 - ξC * P) if is_bead_local else (1.0 + χC * D0 - χC_star * D0_bar - ξC * P)

        # I.T @ h per ω == h @ I
        thermal_a = np.einsum('wji,wj->wi', B_inv, G[None, :] - 2j * χC_star[:, None] * (h @ I))
        thermal_a_dag = np.einsum('wji,wj->wi', B_inv, G_star[None, :] - 2j * χC[:, None] * (h_tilde @ I))

        return {
            'χC': χC, 'χC_star': χC_star, 'ηm': ηm, 'ξC': ξC,
            'Γ': Γ, 'χ': χ, 'χ_star': χ_star, 'μ': μ,
            'W': W, 'W_inv_blocks': W_inv_blocks,
            'h': h, 'h_tilde': h_tilde, 'h_left': h_left, 'h_tilde_left': h_tilde_left,
            'D0': D0, 'D0_bar': D0_bar, 'D2': D2, 'Dm2': Dm2,
            'P': P, 'M_norm': M_norm,
            'thermal_a': thermal_a, 'thermal_a_dag': thermal_a_dag,
            'groups': groups, 'is_bead_local': is_bead_local,
        }

    def analytic_output_light_noise_vectors_batch(self, ω_array):
        """Batched output light noise vectors (a_out, a_out†) for ANALYTIC_CAVITY_OUTPUT."""
        self._require_rotating_wave_bath('analytic_output_light_noise_vectors')
        k = self._analytic_kernel_batch(ω_array)
        W_len = len(k['χC'])
        κ = self.cavity.κ
        sqrt_κ = np.sqrt(κ)
        χC, χC_star, ξC = k['χC'], k['χC_star'], k['ξC']
        M_norm_m1 = 1.0 / k['M_norm']
        sqrt_Γ = np.sqrt(k['Γ'])[None, :]

        # gbar * Fa = i√κ (χC D0 - ξC P), etc. (exact even when gbar == 0)
        gFa = 1j * sqrt_κ * (χC * k['D0'] - ξC * k['P'])
        gFa_dag = 1j * sqrt_κ * χC_star * k['D2']
        gFFa = 1j * sqrt_κ * χC * k['Dm2']
        gFFa_dag = 1j * sqrt_κ * (χC_star * k['D0_bar'] + ξC * k['P'])

        a_out_hat = np.zeros((W_len, self.num_operators), dtype=np.complex128)
        a_out_dag = np.zeros((W_len, self.num_operators), dtype=np.complex128)

        coeff_a = (-1j * sqrt_κ * χC * M_norm_m1)[:, None] * k['thermal_a']
        a_out_hat[:, 2::2] = coeff_a * sqrt_Γ * k['χ']
        a_out_hat[:, 3::2] = coeff_a * sqrt_Γ * k['χ_star']
        a_out_hat[:, 0] = -1j * sqrt_κ * χC * M_norm_m1 * gFa + 1.0 - κ * χC
        a_out_hat[:, 1] = -1j * sqrt_κ * χC * M_norm_m1 * gFa_dag

        coeff_adag = (1j * sqrt_κ * χC_star * M_norm_m1)[:, None] * k['thermal_a_dag']
        a_out_dag[:, 2::2] = coeff_adag * sqrt_Γ * k['χ']
        a_out_dag[:, 3::2] = coeff_adag * sqrt_Γ * k['χ_star']
        a_out_dag[:, 0] = 1j * sqrt_κ * χC_star * M_norm_m1 * gFFa
        a_out_dag[:, 1] = 1j * sqrt_κ * χC_star * M_norm_m1 * gFFa_dag + 1.0 - κ * χC_star
        return a_out_hat, a_out_dag

    def analytic_inside_cavity_light_noise_vectors_batch(self, ω_array):
        """Batched intracavity light noise vectors (a, a†) for ANALYTIC_INSIDE_CAVITY."""
        self._require_rotating_wave_bath('analytic_inside_cavity_light_noise_vectors')
        k = self._analytic_kernel_batch(ω_array)
        W_len = len(k['χC'])
        κ = self.cavity.κ
        sqrt_κ = np.sqrt(κ)
        χC, χC_star, ξC = k['χC'], k['χC_star'], k['ξC']
        M_norm_m1 = 1.0 / k['M_norm']
        sqrt_Γ = np.sqrt(k['Γ'])[None, :]

        gFa = 1j * sqrt_κ * (χC * k['D0'] - ξC * k['P'])
        gFa_dag = 1j * sqrt_κ * χC_star * k['D2']
        gFFa = 1j * sqrt_κ * χC * k['Dm2']
        gFFa_dag = 1j * sqrt_κ * (χC_star * k['D0_bar'] + ξC * k['P'])

        a_hat = np.zeros((W_len, self.num_operators), dtype=np.complex128)
        a_dag = np.zeros((W_len, self.num_operators), dtype=np.complex128)

        coeff_a = (1j * χC * M_norm_m1)[:, None] * k['thermal_a']
        a_hat[:, 2::2] = coeff_a * sqrt_Γ * k['χ']
        a_hat[:, 3::2] = coeff_a * sqrt_Γ * k['χ_star']
        a_hat[:, 0] = χC * (1j * M_norm_m1 * gFa + sqrt_κ)
        a_hat[:, 1] = χC * 1j * M_norm_m1 * gFa_dag

        coeff_adag = (-1j * χC_star * M_norm_m1)[:, None] * k['thermal_a_dag']
        a_dag[:, 2::2] = coeff_adag * sqrt_Γ * k['χ']
        a_dag[:, 3::2] = coeff_adag * sqrt_Γ * k['χ_star']
        a_dag[:, 0] = χC_star * -1j * M_norm_m1 * gFFa
        a_dag[:, 1] = χC_star * (-1j * M_norm_m1 * gFFa_dag + sqrt_κ)
        return a_hat, a_dag

    def analytic_hybridised_positions_batch(self, ω_array):
        """Batched hybridised position noise vectors for ANALYTIC_INSIDE_CAVITY / ANALYTIC_CAVITY_OUTPUT."""
        self._require_rotating_wave_bath('analytic_hybridised_positions')
        k = self._analytic_kernel_batch(ω_array)
        W_len = len(k['χC'])
        N = self.num_dimensions
        κ = self.cavity.κ
        sqrt_κ = np.sqrt(κ)
        χC, χC_star, ηm, ξC = k['χC'], k['χC_star'], k['ηm'], k['ξC']
        G, G_star = self.G_array, np.conjugate(self.G_array)
        I = self.coupling_quadrature_overlap_matrix
        μ, W, M_norm = k['μ'], k['W'], k['M_norm']
        is_bead_local = k['is_bead_local']
        groups = k['groups']

        # Batched analytic_response_matrix H
        C = (
            1j * χC[:, None, None] * np.outer(G_star, G)[None, :, :]
            - 1j * χC_star[:, None, None] * np.outer(G, G_star)[None, :, :]
        )
        W_for_phi = W if is_bead_local else W.swapaxes(-1, -2)
        Φ = 1j * C - 4.0 * ξC[:, None, None] * ((I[None, :, :] @ W_for_phi) @ I[None, :, :])
        H = W + ((W @ Φ) @ W) / M_norm[:, None, None]

        # On-group Schur complement blocks (cancellation-free on resonance)
        num_groups = len(groups)
        D0_per_group = np.array([k['h_tilde'][:, n] @ G[n] for n in groups])  # (G, W_len)
        if not is_bead_local:
            D0_bar_per_group = np.array([k['h'][:, n] @ G_star[n] for n in groups])
        h_L = k['h'] if is_bead_local else k['h_left']
        h_tL = k['h_tilde'] if is_bead_local else k['h_tilde_left']
        P_per_pair = np.empty((num_groups, num_groups, W_len), dtype=np.complex128)
        for ii, n in enumerate(groups):
            for jj, m in enumerate(groups):
                P_per_pair[ii, jj] = 2j * np.einsum('wi,ij,wj->w', h_L[:, n], I[np.ix_(n, m)], h_tL[:, m])

        for ii, n in enumerate(groups):
            other_groups = [jj for jj in range(num_groups) if jj != ii]
            if other_groups:
                others = np.concatenate([groups[jj] for jj in other_groups])
                sum_P = P_per_pair[np.ix_(other_groups, other_groups)].sum(axis=(0, 1))
                if is_bead_local:
                    M_norm_without_n = 1.0 + ηm * D0_per_group[other_groups].sum(axis=0) - ξC * sum_P
                    W_others = W[:, others[:, None], others[None, :]]
                else:
                    M_norm_without_n = (
                        1.0
                        + χC * D0_per_group[other_groups].sum(axis=0)
                        - χC_star * D0_bar_per_group[other_groups].sum(axis=0)
                        - ξC * sum_P
                    )
                    W_others = W[:, others[:, None], others[None, :]].swapaxes(-1, -2)
                I_no = I[np.ix_(n, others)]
                I_on = I[np.ix_(others, n)]
                Φ_nn_without_n = (
                    1j * C[:, n[:, None], n[None, :]]
                    - 4.0 * ξC[:, None, None] * ((I_no[None, :, :] @ W_others) @ I_on[None, :, :])
                )
            else:
                M_norm_without_n = np.ones(W_len, dtype=np.complex128)
                Φ_nn_without_n = 1j * C[:, n[:, None], n[None, :]]
            H[:, n[:, None], n[None, :]] = np.linalg.inv(
                k['W_inv_blocks'][ii] - Φ_nn_without_n / M_norm_without_n[:, None, None]
            )

        positions = np.zeros((W_len, N, self.num_operators), dtype=np.complex128)
        positions[:, :, 0] = np.einsum(
            'wij,wj->wi',
            W,
            (1j * χC * sqrt_κ / M_norm)[:, None] * (G_star[None, :] + 2j * χC_star[:, None] * (k['h_tilde_left'] @ I)),
        )
        positions[:, :, 1] = np.einsum(
            'wij,wj->wi',
            W,
            (1j * χC_star * sqrt_κ / M_norm)[:, None] * (G[None, :] + 2j * χC[:, None] * (k['h_left'] @ I)),
        )
        thermal_response = H / μ[:, None, :]
        sqrt_Γ = np.sqrt(k['Γ'])[None, :]
        positions[:, :, 2::2] = thermal_response * (sqrt_Γ * k['χ'])[:, None, :]
        positions[:, :, 3::2] = thermal_response * (sqrt_Γ * k['χ_star'])[:, None, :]
        return positions
