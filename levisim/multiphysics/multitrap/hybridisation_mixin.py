"""
Hybridisation methods of `MultiTrap`: NUMERICAL_HYBRIDISATION and POWER_SERIES_HYBRIDISATION
(methods 4-5 of `QuantumLinearTheoryMethod`)

Both solve for the hybridised positions x from the one-dimensional solutions x1D through the
derangement matrix, x = R·x + x1D, D·x = x1D, D = I - R. They differ only in how D⁻¹ is obtained:
NUMERICAL_HYBRIDISATION inverts the (N×N) matrix D at each frequency, POWER_SERIES_HYBRIDISATION
evaluates D⁻¹ = adj(D)/det(D) from the power series of deranged cycles and path-cycles
(`levisim.multiphysics.hybridisation`), loaded from a pickle or generated at construction.

References
----------
- W. P. Bowen & G. J. Milburn, *Quantum Optomechanics* (CRC Press, 2015), Ch. 9 (*Arrays of Optomechanical Systems*)
- J. Iacoponi, M. Rademacher & T. S. Monteiro, *Phys. Rev. Research* **8**, 033286 (2026)
- A. Pontin et al., *Phys. Rev. Research* **5**, 013013 (2023); J. Vijayan et al., *Nat. Nanotechnol.* **18**, 49 (2023)
"""

import warnings
from functools import lru_cache

import numpy as np

from levisim.core.logger import logger
from levisim.core.units import kHz, degrees
from levisim.core.warnings import LevisimWarning, user_stacklevel

from levisim.multiphysics.enums.quantum_linear_theory_method import QuantumLinearTheoryMethod
from levisim.multiphysics.hybridisation import (
    HybridisationTerm,
    generate_all_hybridisation_functions,
    generate_determinant_and_adjugate_by_order,
    generate_determinant_and_adjugate_terms,
    truncate_power_series,
)


__all__ = [
    'HybridisationMixin',
]


@lru_cache(maxsize=32)
def _cached_power_series(n: int, labels: tuple[str, ...], max_order: int):
    """
    Generate and cache the symbolic deranged determinant and adjugate power series in memory.

    On-the-fly generation takes ~0.3 ms (2D), ~0.5 ms (4D), and ~12 ms once per process (6D),
    avoiding shipped binary pickles and CWE-502 deserialisation hazards.
    """
    labels_list = list(labels)
    det_full, adj_full = generate_determinant_and_adjugate_terms(n, labels_list, max_order=max_order)
    det_by_order = {order: truncate_power_series(det_full, order) for order in range(1, max_order + 1)}
    adj_by_order = {
        order: {ij: truncate_power_series(terms, order) for ij, terms in adj_full.items()}
        for order in range(1, max_order + 1)
    }
    return det_by_order, adj_by_order


class HybridisationMixin:
    """
    Derangement matrix D = I - R, the hybridisation functions Rjk, and D⁻¹ numerically or from the
    power series of its determinant and adjugate (methods 4-5)

    A mixin for `levisim.multiphysics.multitrap.MultiTrap`: it reads the dimensions, cavity and
    labels set up by `MultiTrapBase`.
    """
    def setup_hybridisation(self, **kwargs):
        """
        Sets up the hybridisation functions and, if asked for, the power series of the deranged
        determinant and adjugate

        Keyword arguments (from `MultiTrap`):

            - max_order: highest order of the power series (default and maximum 9, and at most the
              number of dimensions)
            - evaluation_order: order at which the power series is evaluated (default max_order)
            - load_in_power_series: generate the power series in memory (cached per system size; no files
              are read, and `power_series_dir` is ignored: it is accepted only for backward compatibility)
            - generate_power_series: generate the power series symbolically (slow above 6 dimensions)
            - compare_Rjk_calculations: check each hybridisation function against its alternative forms
        """
        self.all_Rjk = generate_all_hybridisation_functions(self.labels)

        # don't allow a larger max order than 9
        self.max_order = min(kwargs.get('max_order', 9), self.num_dimensions)
        self.evaluation_order = kwargs.get('evaluation_order', self.max_order)

        self.load_in_power_series = kwargs.get('load_in_power_series', False)
        self.generate_power_series = kwargs.get('generate_power_series', False)

        if self.load_in_power_series:
            logger.info('Loading the {}D power series up to order {} (cached in memory)', self.num_dimensions, self.max_order)
            self.deranged_determinant_by_order, self.deranged_adjugate_by_order = _cached_power_series(
                self.num_dimensions,
                tuple(self.labels),
                self.max_order,
            )
        elif self.generate_power_series:
            self.deranged_determinant_by_order, self.deranged_adjugate_by_order = generate_determinant_and_adjugate_by_order(
                n=self.num_dimensions,
                labels=self.labels,
                max_order=self.max_order,
            )

        self.compare_Rjk_calculations = kwargs.get('compare_Rjk_calculations', False)

    ################################################################################################
    # FUNCTIONS OF ONLY FREQUENCY
    # ----------------------------------------------------------------------------------------------
    def _hybridisation_system_arrays(self):
        """The parameters as NumPy arrays, for the vectorised evaluation of the hybridisation functions."""
        dims = list(self.dimensions.values())
        Ω = np.array([d.Ω for d in dims], dtype=float)
        Γ = np.array([d.Γ for d in dims], dtype=float)
        G = self.G_array
        GG_star = np.outer(G, np.conjugate(G))
        g_mech = np.asarray(self.mechanical_coupling_matrix, dtype=float)
        return Ω, Γ, G, GG_star, g_mech

    def x1D_noise_vector_batch(self, ω_array):
        """
        Batched 1D noise vectors x1D(ω) over a 1D frequency array.
        Shape: (len(ω_array), num_dimensions, num_operators).
        """
        self._require_rotating_wave_bath('x1D_noise_vector')
        ω = np.asarray(ω_array, dtype=float)
        W = len(ω)
        N = self.num_dimensions
        Ω, Γ, G, _, _ = self._hybridisation_system_arrays()
        κ = self.cavity.κ
        χC = self.cavity.χC(ω)
        χC_star = np.conjugate(self.cavity.χC(-ω))
        ηC_m = χC - χC_star

        χ = 1.0 / (-1j * (ω[:, None] - Ω[None, :]) + Γ[None, :] / 2.0)
        χ_star = np.conjugate(1.0 / (-1j * (-ω[:, None] - Ω[None, :]) + Γ[None, :] / 2.0))
        μ = χ - χ_star
        M_fac = 1.0 + ηC_m[:, None] * (np.abs(G) ** 2)[None, :] * μ

        x1D = np.zeros((W, N, self.num_operators), dtype=np.complex128)
        sqrt_κ = np.sqrt(κ)
        x1D[:, :, 0] = 1j * μ * sqrt_κ * np.conjugate(G)[None, :] * χC[:, None] / M_fac
        x1D[:, :, 1] = 1j * μ * sqrt_κ * G[None, :] * χC_star[:, None] / M_fac
        dim_idx = np.arange(N)
        sqrt_Γ = np.sqrt(Γ)[None, :]
        x1D[:, dim_idx, 2 * dim_idx + 2] = sqrt_Γ * χ / M_fac
        x1D[:, dim_idx, 2 * dim_idx + 3] = sqrt_Γ * χ_star / M_fac
        return x1D

    def hybridisation_matrix_R_batch(self, ω_array):
        """
        Batched off-diagonal hybridisation matrix R(ω) over a 1D frequency array.
        Shape: (len(ω_array), num_dimensions, num_dimensions) with zero diagonal.
        """
        ω = np.asarray(ω_array, dtype=float)
        N = self.num_dimensions
        Ω, Γ, G, GG_star, g_mech = self._hybridisation_system_arrays()
        χC = self.cavity.χC(ω)
        χC_star = np.conjugate(self.cavity.χC(-ω))
        ηC_m = χC - χC_star
        ηC_p = χC + χC_star

        χ = 1.0 / (-1j * (ω[:, None] - Ω[None, :]) + Γ[None, :] / 2.0)
        χ_star = np.conjugate(1.0 / (-1j * (-ω[:, None] - Ω[None, :]) + Γ[None, :] / 2.0))
        μ = χ - χ_star
        M_fac = 1.0 + ηC_m[:, None] * (np.abs(G) ** 2)[None, :] * μ

        coupling = (
            1j * ηC_m[:, None, None] * GG_star.real[None, :, :]
            + ηC_p[:, None, None] * GG_star.imag[None, :, :]
            + g_mech[None, :, :]
        )
        R = (1j * μ / M_fac)[:, :, None] * coupling
        dim_idx = np.arange(N)
        R[:, dim_idx, dim_idx] = 0.0
        return R

    def derangement_matrix_batch(self, ω_array):
        """Batched derangement matrix D(ω) = I - R(ω), shape (len(ω_array), N, N)."""
        R = self.hybridisation_matrix_R_batch(ω_array)
        eye = np.eye(self.num_dimensions, dtype=np.complex128)
        return eye[None, :, :] - R

    def x1D_noise_vector(self, ω):
        """
        Column vector of the 1D solutions to the QLT equations of motion for each dimension, as a noise vector
        """
        return self.x1D_noise_vector_batch(np.array([ω], dtype=float))[0]

    def derangement_matrix(self, ω):
        """
        The matrix that transforms x to x1D

        ::

            x = R @ x + x1D
            D @ x = x1D
            D = I - R

        Invert it to solve the fully hybridised position vector using the 1D noise vectors ::

            x = D⁻¹ @ x1D
        """
        if not self.compare_Rjk_calculations:
            return self.derangement_matrix_batch(np.array([ω], dtype=float))[0]
        D_matrix = np.eye(self.num_dimensions, dtype=np.complex128)
        for jj, label_jn in enumerate(self.labels):
            for kk, label_km in enumerate(self.labels):
                if jj == kk:
                    continue
                term = HybridisationTerm(sign=-1, pairs=[(label_jn, label_km)])
                D_matrix[jj, kk] = self.hybridisation_term_value(term, ω)
        return D_matrix

    def deranged_determinant(self, ω, R_values=None):
        """
        The value of the deranged determinant at a given frequency
        """
        if R_values is None:
            R_values = self.hybridisation_function_values(ω)
        value, magnitude = 0, 0
        for term in self.deranged_determinant_by_order[self.evaluation_order]:
            term_value = self.hybridisation_term_value(term, ω, R_values=R_values)
            value += term_value
            magnitude += abs(term_value)
        self._warn_if_terms_cancel(value, magnitude, ω)
        return value

    def _warn_if_terms_cancel(self, determinant, magnitude, ω):
        """
        Issues a LevisimWarning if rounding errors spoil a determinant summed from its power series

        Near a resonance that several motions share the determinant is small (1e-10 for four equal ones)
        while the terms stay of order 1 and cancel, which leaves a relative error of about
        ε·`magnitude`/abs(determinant), with `magnitude` = Σ abs(term).
        """
        spoilt = np.atleast_1d(np.finfo(float).eps * magnitude > 1e-9 * np.abs(determinant))
        if np.any(spoilt):
            around = np.atleast_1d(ω)[spoilt].mean() / kHz
            warnings.warn(
                f'{self}: the power series of the hybridisation is inaccurate (relative error above 1e-9) at {spoilt.sum()} of'
                f' {spoilt.size} frequencies, around ω/2π = {around:.6g} kHz, because its terms cancel where several motions'
                ' share a resonance. Use LINEAR_AMPLIFIER_MODEL, NUMERICAL_HYBRIDISATION or an analytic method there',
                LevisimWarning, stacklevel=user_stacklevel(),
            )

    def deranged_adjugate_matrix_entry(self, ij, ω, R_values=None):
        """
        The value of given adjugate entry of the derangement matrix at a given frequency
        """
        if R_values is None:
            R_values = self.hybridisation_function_values(ω)
        value = 0
        for term in self.deranged_adjugate_by_order[self.evaluation_order][ij]:
            value += self.hybridisation_term_value(term, ω, R_values=R_values)
        return value

    # calculation step functions - these are calculated for a given frequency
    def hybridisation_function_values(self, ω):
        """
        All N² - N hybridisation functions at a given frequency, as {(label_jn, label_km): Rjk}

        NOTE: the power series evaluate the same N² - N functions in every one of their terms
        (n!·n factors for the determinant of order n), so they are computed once per frequency
        here and looked up by hybridisation_term_value.
        [complex ·]
        """
        if not self.compare_Rjk_calculations:
            R_mat = self.hybridisation_matrix_R_batch(np.array([ω], dtype=float))[0]
            labels = self.labels
            return {
                (labels[jj], labels[kk]): R_mat[jj, kk]
                for jj in range(self.num_dimensions)
                for kk in range(self.num_dimensions)
                if jj != kk
            }
        return {
            (label_jn, label_km): self.hybridisation_function_value(label_jn, label_km, ω)
            for label_jn in self.labels
            for label_km in self.labels
            if label_jn != label_km
        }

    def hybridisation_term_value(self, term, ω, R_values=None):
        """
        The value of a hybridisation term (a signed product of hybridisation functions) at a
        given frequency

        `R_values` is an optional table from hybridisation_function_values(ω); without it each
        hybridisation function is evaluated directly.
        [complex ·]
        """
        value = complex(1)
        for pair in term.pairs:
            if R_values is None:
                Rjk = self.hybridisation_function_value(pair[0], pair[1], ω)
            else:
                Rjk = R_values[pair]
            value *= Rjk

        return term.sign * value

    def hybridisation_function_value(self, label_jn, label_km, ω):
        """
        The hybridisation function Rjn,km(ω): the response of dimension jn to dimension km, via
        the cavity (on- and off-bead) and the direct mechanical coupling gjk = ``mechanical_coupling_matrix[jn, km]``
        (within a bead, or between beads with interactions or toy g_direct) ::

            Rjk = (iμj/Mj)·(i·ηC⁻·Re(Gjn·Gkm*) + ηC⁺·Im(Gjn·Gkm*) + gjk)

        [complex ·]
        """

        dim_jn = self.dimensions[label_jn]
        dim_km = self.dimensions[label_km]

        j, n = label_jn[0], label_jn[1:]
        k, m = label_km[0], label_km[1:]

        Gjn = dim_jn.G
        Gkm_star = np.conjugate(dim_km.G)

        μj = dim_jn.μm(ω)
        Mj = dim_jn.M(ω)

        ηC_m = self.cavity.ηm(ω)
        ηC_p = self.cavity.ηp(ω)

        jk = j + k

        # the other forms are written out for the pairs of x, y and z only
        compare = self.compare_Rjk_calculations and not (dim_jn.is_libration or dim_km.is_libration)
        if compare:
            gjn = dim_jn.g
            gkm = dim_km.g

        # the direct mechanical coupling: the rate at which km drives jn
        # (MultiTrapBase.mechanical_coupling_matrix)
        gjk_matrix = self.mechanical_coupling_matrix[self.label_to_index[label_jn], self.label_to_index[label_km]]

        # on-bead, intra-particle hybridisation
        if m == n:
            gjk = gjk_matrix

            if compare:
                δnm = (
                    getattr(dim_jn, 'coupling_phase_offset', 0.0)
                    - getattr(dim_km, 'coupling_phase_offset', 0.0)
                )
                if jk in ['xy', 'yx']:
                    Rjk_A = (1j * μj / Mj) * ((1j * ηC_m * np.cos(δnm) + ηC_p * np.sin(δnm)) * gjn * gkm + gjk)

                elif jk in ['xz', 'yz']:
                    Rjk_A = (1j * μj / Mj) * ((1j * ηC_m * np.sin(δnm) - ηC_p * np.cos(δnm)) * gjn * gkm + gjk)

                elif jk in ['zx', 'zy']:
                    Rjk_A = (1j * μj / Mj) * ((-1j * ηC_m * np.sin(δnm) + ηC_p * np.cos(δnm)) * gjn * gkm + gjk)

        # off-bead, inter-particle hybridisation
        else:
            # the direct coupling between dimensions of different beads (MultiTrap(interactions=[...])
            # or toy_params['g_direct']) enters exactly as an on-bead one. The deranged determinant
            # and adjugate are power series in ALL N² - N hybridisation functions, so the shipped
            # series need no change. Kept as the integer 0 when absent, as before.
            gjk = gjk_matrix if gjk_matrix != 0 else 0

            if compare:
                φnm = (
                    self.tweezer_phase_sign_convention * (dim_jn.φ - dim_km.φ)
                    + getattr(dim_jn, 'coupling_phase_offset', 0.0)
                    - getattr(dim_km, 'coupling_phase_offset', 0.0)
                )

                # amplitude-amplitude coupling or phase-phase coupling
                if jk in ['xy', 'yx', 'xx', 'yy'] or jk in ['zz']:
                    Rjk_B1 = (1j * μj / Mj) * ((1j * ηC_m * np.cos(φnm) + ηC_p * np.sin(φnm)) * gjn * gkm + gjk)
                    ηC_φ_P = self.cavity.ηφ_P(φnm, ω)
                    Rjk_B2 = (1j * μj / Mj) * ((-ηC_φ_P) * gjn * gkm + gjk)

                    # NOTE: Tania's form is related to the phase form
                    # ηC_φ_T = iηC_φ_P
                    # iηC_φ_T = -ηC_φ_P
                    # ηC_φ_T = self.cavity.ηφ_T(φnm, ω)
                    # Rjk_B2 = (1j * μj / Mj) * (1j * ηC_φ_T) * gjn * gkm

                # amplitude-phase coupling
                elif jk in ['xz', 'yz']:
                    Rjk_B1 = (1j * μj / Mj) * ((1j * ηC_m * np.sin(φnm) - ηC_p * np.cos(φnm)) * gjn * gkm + gjk)
                    ηC_φ_A = self.cavity.ηφ_A(φnm, ω)
                    Rjk_B2 = (1j * μj / Mj) * ((-ηC_φ_A) * gjn * gkm + gjk)

                # phase-amplitude coupling
                elif jk in ['zx', 'zy']:
                    Rjk_B1 = (1j * μj / Mj) * ((-1j * ηC_m * np.sin(φnm) + ηC_p * np.cos(φnm)) * gjn * gkm + gjk)
                    ηC_φ_A = self.cavity.ηφ_A(φnm, ω)
                    Rjk_B2 = (1j * μj / Mj) * ((ηC_φ_A) * gjn * gkm + gjk)

        # NOTE: This expression works regardless of on-bead/off-bead: gjk is the direct mechanical
        # coupling of either kind
        Rjk = (1j * μj / Mj) * (1j * ηC_m * np.real(Gjn * Gkm_star) + ηC_p * np.imag(Gjn * Gkm_star) + gjk)

        if compare:
            # 1e-16 fails the float comparision trivially
            rtol = 1e-15
            atol = 1e-15
            debug_str = (
                f'\n{ω / kHz} kHz'
                f'\n{label_jn=}, {label_km=}'
                f'\ng{label_jn} = {dim_jn.g / kHz} kHz'
                f'\ng{label_km} = {dim_km.g / kHz} kHz'
                f'\nφ{label_jn[1:]} = {dim_jn.φ / degrees}°'
                f'\nφ{label_km[1:]} = {dim_km.φ / degrees}°'
                f'\nG{label_jn} = {Gjn / kHz} kHz'
                f'\nG{label_km}* = {Gkm_star / kHz} kHz'
            )
            if m == n:
                debug_str += f'\n{Rjk_A=}, {Rjk=}'
                assert np.isclose(Rjk_A, Rjk, rtol=rtol, atol=atol), debug_str
            else:
                debug_str_1 = debug_str + f'\n{Rjk_B1=}, {Rjk=}'
                debug_str_2 = debug_str + f'\n{Rjk_B2=}, {Rjk=}'
                debug_str_12 = debug_str + f'\n{Rjk_B1=}, {Rjk_B2=}'
                try:
                    # assert np.isclose(Rjk_B1, Rjk_B2, rtol=rtol, atol=atol), debug_str_12
                    # assert np.isclose(Rjk_B1, Rjk, rtol=rtol, atol=atol), debug_str_1
                    # assert np.isclose(Rjk_B2, Rjk, rtol=rtol, atol=atol), debug_str_2
                    assert np.isclose(Rjk_B1, Rjk, rtol=rtol, atol=atol)
                    assert np.isclose(Rjk_B2, Rjk, rtol=rtol, atol=atol)
                    assert np.isclose(Rjk_B1, Rjk_B2, rtol=rtol, atol=atol)
                except AssertionError:
                    logger.error('Hybridisation function comparison failed:{}', debug_str + f'\n{Rjk=}, {Rjk_B1=}, {Rjk_B2=}')
                    raise

        return Rjk

    ################################################################################################
    # FUNCTIONS OF METHOD AND FREQUENCY
    # ----------------------------------------------------------------------------------------------
    def hybridisation_matrix(self, method, ω):
        """
        The matrix that transforms the column vector of 1D position operators (as noise vectors)
        to the column vector of fully hybridised position operators (as noise vectors)
        i.e. the inverse of the derangement matrix ::

            x = D⁻¹ @ x1D
            via
            x = R @ x + x1D
            D @ x = x1D
            D = I - R
        """
        if method == QuantumLinearTheoryMethod.NUMERICAL_HYBRIDISATION:
            # this method inverts D directly/numerically
            return np.linalg.inv(self.derangement_matrix(ω))

        if method == QuantumLinearTheoryMethod.POWER_SERIES_HYBRIDISATION:
            # this method inverts D symbolically: D⁻¹ = adj(D)/det(D).
            # Compute R_values ONCE per ω (avoids N² + 1 redundant evaluations).
            R_values = self.hybridisation_function_values(ω)
            deranged_adjugate_matrix = np.eye(self.num_dimensions, dtype=np.complex128)
            for jj, label_jn in enumerate(self.labels):
                for kk, label_km in enumerate(self.labels):
                    deranged_adjugate_matrix[jj, kk] = self.deranged_adjugate_matrix_entry(
                        label_jn + label_km, ω, R_values=R_values
                    )
            return deranged_adjugate_matrix / self.deranged_determinant(ω, R_values=R_values)

        raise ValueError(f'Unsupported hybridisation method: {method!r}')

    def _deranged_determinant_batch(self, R_batch, ω):
        """`deranged_determinant` over all ω points simultaneously, shape (len(ω),)."""
        terms = self.deranged_determinant_by_order[self.evaluation_order]
        determinant = self._eval_power_series_terms_batch(terms, R_batch)
        unsigned = [HybridisationTerm(sign=1, pairs=term.pairs) for term in terms]
        magnitude = self._eval_power_series_terms_batch(unsigned, np.abs(R_batch)).real
        self._warn_if_terms_cancel(determinant, magnitude, ω)
        return determinant

    def _eval_power_series_terms_batch(self, terms, R_batch):
        """Evaluate a list of HybridisationTerms over all ω points simultaneously."""
        W = R_batch.shape[0]
        total = np.zeros(W, dtype=np.complex128)
        idx = self.label_to_index
        for term in terms:
            if not term.pairs:
                total += term.sign
            else:
                prod = np.full(W, complex(term.sign), dtype=np.complex128)
                for origin, destination in term.pairs:
                    prod *= R_batch[:, idx[origin], idx[destination]]
                total += prod
        return total

    def hybridisation_hybridised_positions_batch(self, method, ω_array):
        """
        Batched hybridised position noise vectors x(ω) = D(ω)⁻¹ @ x1D(ω) over ω_array.
        Shape: (len(ω_array), num_dimensions, num_operators).
        """
        ω = np.asarray(ω_array, dtype=float)
        if self.compare_Rjk_calculations:
            return np.array([self.hybridisation_hybridised_positions(method, w) for w in ω])

        x1D = self.x1D_noise_vector_batch(ω)
        if method == QuantumLinearTheoryMethod.NUMERICAL_HYBRIDISATION:
            D = self.derangement_matrix_batch(ω)
            return np.linalg.solve(D, x1D)

        if method == QuantumLinearTheoryMethod.POWER_SERIES_HYBRIDISATION:
            R_batch = self.hybridisation_matrix_R_batch(ω)
            W = len(ω)
            N = self.num_dimensions
            det = self._deranged_determinant_batch(R_batch, ω)
            adj = np.empty((W, N, N), dtype=np.complex128)
            adj_terms = self.deranged_adjugate_by_order[self.evaluation_order]
            for jj, label_jn in enumerate(self.labels):
                for kk, label_km in enumerate(self.labels):
                    adj[:, jj, kk] = self._eval_power_series_terms_batch(adj_terms[label_jn + label_km], R_batch)
            return (adj / det[:, None, None]) @ x1D

        raise ValueError(f'Unsupported hybridisation method: {method!r}')

    def hybridisation_hybridised_positions(self, method, ω):
        """
        All hybridised position noise vectors x = D⁻¹·x1D, with D⁻¹ from `hybridisation_matrix`

        Used by NUMERICAL_HYBRIDISATION and POWER_SERIES_HYBRIDISATION. Rows are ordered as
        `self.labels`.
        """
        if not self.compare_Rjk_calculations and method == QuantumLinearTheoryMethod.NUMERICAL_HYBRIDISATION:
            return self.hybridisation_hybridised_positions_batch(method, np.array([ω], dtype=float))[0]
        hybrid_positions = self.hybridisation_matrix(method, ω) @ self.x1D_noise_vector(ω)
        return np.asarray(hybrid_positions)

    def power_series_position_noise_vector(self, label, ω):
        """
        The noise vector of one hybridised position from the power series, x = adj(D)/det(D)·x1D

        Only the row of the adjugate for `label` is evaluated, rather than the whole matrix.
        """
        R_values = self.hybridisation_function_values(ω)
        deranged_adjugate_matrix_row = np.zeros(self.num_dimensions, dtype=np.complex128)
        for ii, column_label in enumerate(self.labels):
            ij = label + column_label
            deranged_adjugate_matrix_row[ii] = self.deranged_adjugate_matrix_entry(ij, ω, R_values=R_values)

        return np.squeeze(
            np.asarray((deranged_adjugate_matrix_row @ self.x1D_noise_vector(ω)) / self.deranged_determinant(ω, R_values=R_values))
        )

    def power_series_position_noise_vector_batch(self, label, ω_array):
        """Batched single-row power-series position noise vector, shape (len(ω_array), num_operators)."""
        return self.power_series_position_noise_vectors_batch([label], ω_array)[0]

    def power_series_position_noise_vectors_batch(self, labels, ω_array):
        """The same for several positions, from one determinant: (len(labels), len(ω_array), num_operators)."""
        ω = np.asarray(ω_array, dtype=float)
        if self.compare_Rjk_calculations:
            return np.array([[self.power_series_position_noise_vector(label, w) for w in ω] for label in labels])
        R_batch = self.hybridisation_matrix_R_batch(ω)
        x1D = self.x1D_noise_vector_batch(ω)
        det = self._deranged_determinant_batch(R_batch, ω)
        adj_terms = self.deranged_adjugate_by_order[self.evaluation_order]
        adj_rows = np.empty((len(labels), len(ω), self.num_dimensions), dtype=np.complex128)
        for ll, label in enumerate(labels):
            for ii, col_label in enumerate(self.labels):
                adj_rows[ll, :, ii] = self._eval_power_series_terms_batch(adj_terms[label + col_label], R_batch)
        return np.einsum('lwn,wnm->lwm', adj_rows, x1D) / det[:, None]
