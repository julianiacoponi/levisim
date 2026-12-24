"""
Structured Dark Focus Tweezer (optical bottle beam): ``DarkFocusTweezer``

Implements the optical bottle beam formed by the coherent superposition of a
Gaussian mode ``(l=0, p=0)`` and a Laguerre-Gauss mode ``(l=0, p=1)`` with
relative phase ``θ`` (nominally ``θ = π``), trapping low-refractive-index
particles (``n_p < n_m``, ``m = n_p / n_m < 1``) in a dark focal core
surrounded by a bright optical barrier in all directions:

- F. Almeida, I. Sousa, O. Kremer, B. Pinheiro da Silva, D. S. Tasca,
  A. Z. Khoury, G. Temporão, and T. Guerreiro,
  *Trapping Microparticles in a Structured Dark Focus*,
  Phys. Rev. Lett. **131**, 163601 (2023), doi:10.1103/PhysRevLett.131.163601.
- B. Melo, I. Brandão, B. P. da Silva, R. Rodrigues, A. Z. Khoury, and
  T. Guerreiro, *Optical Trapping in a Dark Focus*,
  Phys. Rev. Applied **14**, 034069 (2020).
- B. E. A. Saleh and M. C. Teich, *Fundamentals of Photonics*, Ch. 3;
  A. E. Siegman, *Lasers* (1986), Ch. 16–17 (Gaussian & Laguerre-Gauss modes).

``DarkFocusTweezer`` subclasses :class:`~levisim.physics.fields.base.ForceElement`
so it can be composed directly inside a :class:`~levisim.physics.trap.Trap`
alongside gravity, damping, or other fields, as well as queried directly for
optical bottle profiles, quartic potential coefficients, non-Gaussian
equilibrium Boltzmann PDFs, and overdamped position PSDs.
"""

from __future__ import annotations

import heapq

import numpy as np

from levisim.core.constants import c, kB, π
from levisim.core.units import mW, nm
from levisim.physics.fields.base import ForceElement, as_position

__all__ = ['DarkFocusTweezer']


class DarkFocusTweezer(ForceElement):
    """
    Structured Dark Focus Tweezer (optical bottle beam) ``ForceElement``.

    Superposes a fundamental Gaussian mode ``(l=0, p=0)`` with a radial
    Laguerre-Gauss mode ``(l=0, p=1)`` at relative phase ``θ`` and Gaussian
    power fraction ``gauss_weight``. For ``θ = π`` and ``gauss_weight = 0.5``,
    destructive interference creates a zero-intensity dark focus at the origin
    enclosed by bright barriers at ``ρ = ±w0`` (bottle width ``W = 2 w0``) and
    ``z = ±zR`` (bottle height ``H = 2 zR``).

    When the particle's refractive index ``n_p`` is smaller than the medium's
    ``n_m`` (e.g. silica ``n_p = 1.45`` in clove oil ``n_m = 1.53``), the
    Clausius-Mossotti factor ``α = (m² − 1)/(m² + 2)`` is negative and the
    gradient force repels the particle from bright regions into the dark core,
    producing a nonharmonic potential ``V(ρ, z) ≈ (k_z/2) z² − k_ρz ρ²z² + (k_ρ/4) ρ⁴``.

    Parameters
    ----------
    Power : float, optional
        Effective optical power at the sample focus [W] (default ``18 mW``).
    λ : float, optional
        Vacuum laser wavelength [m] (default ``780 nm``). Also accepted as
        ``wavelength``.
    NA : float, optional
        Effective numerical aperture of the focussing objective (default ``0.46``).
    n_medium : float, optional
        Refractive index of the surrounding medium (default ``1.53``, clove oil).
    θ : float, optional
        Relative phase between Gaussian and LG(0,1) modes [rad] (default ``π``).
        Also accepted as ``phase``.
    gauss_weight : float, optional
        Power fraction in the Gaussian mode, in ``[0, 1]`` (default ``0.5``;
        ``0.0`` gives a pure LG(0,1) mode and ``1.0`` a pure Gaussian beam).
    mie_overlap : bool, optional
        If True (default), includes the finite-size Mie overlap factor
        ``1 / (1 + (R / w0)²)²`` which reduces to ``1`` in the Rayleigh limit
        ``R ≪ w0`` and matches the intermediate-regime trap depth and quartic
        stiffness of Almeida et al. (2023) at ``R = 575 nm``.
    """

    # Trap reserves is_optical=True for Gaussian Tweezer elements with wx0/wy0/E_field_amplitude;
    # setting is_optical=False lets Trap(fields=[dft]) dispatch directly to force() and potential().
    is_optical = False
    is_conservative = True

    def __init__(
        self,
        Power: float = 18.0 * mW,
        λ: float | None = None,
        NA: float = 0.46,
        n_medium: float = 1.53,
        θ: float | None = None,
        gauss_weight: float = 0.50,
        mie_overlap: bool = True,
        *,
        wavelength: float | None = None,
        phase: float | None = None,
    ):
        if λ is not None and wavelength is not None:
            raise ValueError('Specify either λ or wavelength, not both')
        if θ is not None and phase is not None:
            raise ValueError('Specify either θ or phase, not both')

        self.Power = float(Power)
        self.λ = float(780.0 * nm if (λ is None and wavelength is None) else (λ if λ is not None else wavelength))
        self.NA = float(NA)
        self.n_medium = float(n_medium)
        self.θ = float(π if (θ is None and phase is None) else (θ if θ is not None else phase))
        self.gauss_weight = float(gauss_weight)
        self.mie_overlap = bool(mie_overlap)

        if self.Power <= 0:
            raise ValueError(f'Power must be positive, got {self.Power}')
        if self.λ <= 0:
            raise ValueError(f'λ must be positive, got {self.λ}')
        if self.NA <= 0:
            raise ValueError(f'NA must be positive, got {self.NA}')
        if self.n_medium < 1.0:
            raise ValueError(f'n_medium must be >= 1.0, got {self.n_medium}')
        if not (0.0 <= self.gauss_weight <= 1.0):
            raise ValueError(f'gauss_weight must lie in [0, 1], got {self.gauss_weight}')

    # ------------------------------------------------------------------
    # Beam geometry (Almeida et al., PRL 131, 163601 (2023), pp. 1-2)
    # ------------------------------------------------------------------
    @property
    def w0(self) -> float:
        """Beam waist ``w0 = λ / (π NA)`` [m]."""
        return self.λ / (π * self.NA)

    @property
    def zR(self) -> float:
        """Rayleigh range in the medium ``zR = n_m λ / (π NA²)`` [m]."""
        return self.n_medium * self.λ / (π * self.NA ** 2)

    @property
    def bottle_width(self) -> float:
        """Transverse bottle width ``W = 2 w0`` [m] (scales as ``NA⁻¹``)."""
        return 2.0 * self.w0

    @property
    def bottle_height(self) -> float:
        """Axial bottle height ``H = 2 zR`` [m] (scales as ``NA⁻²``)."""
        return 2.0 * self.zR

    @property
    def I0(self) -> float:
        """Reference intensity ``I0 = 2 P0 / (π w0²)`` [W/m²]."""
        return 2.0 * self.Power / (π * self.w0 ** 2)

    @property
    def wg(self) -> float:
        """Amplitude weight of the Gaussian ``(l=0, p=0)`` mode."""
        return float(np.sqrt(max(0.0, self.gauss_weight)))

    @property
    def wlg(self) -> float:
        """Amplitude weight of the Laguerre-Gauss ``(l=0, p=1)`` mode."""
        return float(np.sqrt(max(0.0, 1.0 - self.gauss_weight)))

    @property
    def finite_difference_step(self) -> float:
        return 1e-9

    # ------------------------------------------------------------------
    # Optical intensity field
    # ------------------------------------------------------------------
    def normalized_intensity(self, rho, z):
        """
        Dimensionless bottle-beam intensity ``I(ρ, z) / I0``.

        Accepts scalars or NumPy arrays of matching/broadcastable shape.
        """
        rho_arr = np.asarray(rho, dtype=float)
        z_arr = np.asarray(z, dtype=float)
        zeta = z_arr / self.zR
        inv_1pz2 = 1.0 / (1.0 + zeta * zeta)
        xi2 = (rho_arr * rho_arr) / (self.w0 * self.w0) * inv_1pz2
        gouy = np.arctan(zeta)
        term_lg = 1.0 - 2.0 * xi2
        wg = self.wg
        wlg = self.wlg
        interference = (
            wg * wg
            + (wlg * wlg) * (term_lg * term_lg)
            + 2.0 * wg * wlg * term_lg * np.cos(self.θ - 2.0 * gouy)
        )
        out = inv_1pz2 * np.exp(-2.0 * xi2) * np.maximum(0.0, interference)
        return float(out) if np.ndim(out) == 0 else out

    def intensity(self, rho, z):
        """Optical intensity ``I(ρ, z)`` [W/m²]."""
        return self.I0 * self.normalized_intensity(rho, z)

    # ------------------------------------------------------------------
    # Particle coupling & ForceElement interface
    # ------------------------------------------------------------------
    def _particle_radius_and_index(self, particle) -> tuple[float, float]:
        """Extracts ``(radius [m], refractive_index n_p)`` from a ``Bead``/``Particle`` at ``self.λ``."""
        if hasattr(particle, 'r'):
            R = float(particle.r)
        elif hasattr(particle, 'radius'):
            R = float(particle.radius)
        else:
            raise AttributeError('particle must define a radius attribute `r` or `radius`')

        if hasattr(particle, 'n_particle'):
            n_p = float(particle.n_particle)
        else:
            material = getattr(particle, 'material', None)
            if material is not None and getattr(material, 'has_permittivity', False):
                eps_val = material.εr(self.λ)
            elif hasattr(particle, 'εr'):
                eps_val = particle.εr
            elif hasattr(particle, 'n'):
                n_val = particle.n
                if np.ndim(n_val) != 0:
                    raise ValueError(
                        'DarkFocusTweezer requires an isotropic scalar refractive index; '
                        f'got non-scalar particle.n of shape {np.shape(n_val)}'
                    )
                return R, float(np.real(n_val))
            else:
                raise AttributeError('particle must define `εr`, `n_particle`, or `n`')

            if np.ndim(eps_val) != 0:
                from levisim.physics.material import _is_isotropic
                eps_arr = np.asarray(eps_val)
                if eps_arr.shape == (3, 3) and _is_isotropic(eps_arr):
                    eps_val = eps_arr[0, 0]
                else:
                    raise ValueError(
                        'DarkFocusTweezer requires an isotropic scalar permittivity; '
                        f'got anisotropic tensor εr of shape {eps_arr.shape}'
                    )
            eps = float(np.real(eps_val))
            n_p = float(np.sqrt(max(eps, 1.0)))
        return R, n_p

    def refractive_index_ratio(self, particle) -> float:
        """Particle-to-medium refractive index ratio ``m = n_p / n_m``."""
        _, n_p = self._particle_radius_and_index(particle)
        return n_p / self.n_medium

    def clausius_mossotti(self, particle) -> float:
        """Clausius-Mossotti factor ``α = (m² − 1) / (m² + 2)`` (negative for ``m < 1``)."""
        m = self.refractive_index_ratio(particle)
        return (m * m - 1.0) / (m * m + 2.0)

    def mie_overlap_factor(self, particle) -> float:
        """Finite-size overlap factor ``1 / (1 + (R / w0)²)²`` (``1.0`` when ``mie_overlap=False``)."""
        if not self.mie_overlap:
            return 1.0
        R, _ = self._particle_radius_and_index(particle)
        return 1.0 / (1.0 + (R / self.w0) ** 2) ** 2

    def potential_scale(self, particle) -> float:
        """
        Energy scale ``V_scale = −(2π n_m R³ / c) α I0 f_Mie`` [J].

        Positive for low-index particles (``m < 1``, ``α < 0``), so high intensity
        forms a repulsive barrier; negative for ``m > 1`` (attractive).
        """
        R, _ = self._particle_radius_and_index(particle)
        alpha = self.clausius_mossotti(particle)
        f_mie = self.mie_overlap_factor(particle)
        return -(2.0 * π * self.n_medium * (R ** 3) / c) * alpha * self.I0 * f_mie

    def potential(self, r, particle) -> float:
        """Conservative optical gradient potential ``V(x, y, z)`` [J]."""
        x, y, z = as_position(r)
        rho = float(np.hypot(x, y))
        return float(self.potential_scale(particle) * self.normalized_intensity(rho, z))

    def force(self, r, t, particle) -> np.ndarray:
        """Exact analytical gradient force ``F(r) = −∇V(r)`` [N]."""
        x, y, z = as_position(r)
        w0 = self.w0
        zR = self.zR
        zeta = z / zR
        u = 1.0 / (1.0 + zeta * zeta)
        rho2 = x * x + y * y
        xi2 = (rho2 / (w0 * w0)) * u
        psi = self.θ - 2.0 * np.arctan(zeta)
        cos_psi = np.cos(psi)
        sin_psi = np.sin(psi)

        wg = self.wg
        wlg = self.wlg
        A = 1.0 - 2.0 * xi2
        M = wg * wg + (wlg * wlg) * (A * A) + 2.0 * wg * wlg * A * cos_psi
        if M <= 0.0:
            return np.zeros(3, dtype=float)

        exp_fac = np.exp(-2.0 * xi2)
        dM_dxi2 = -4.0 * wlg * (wlg * A + wg * cos_psi)
        dg_dxi2 = u * exp_fac * (dM_dxi2 - 2.0 * M)

        V_scale = self.potential_scale(particle)
        radial_pref = -V_scale * dg_dxi2 * (2.0 * u / (w0 * w0))
        Fx = radial_pref * x
        Fy = radial_pref * y

        dg_dzeta = (
            exp_fac * ((-2.0 * zeta * u * u) * M + 4.0 * wg * wlg * A * (u * u) * sin_psi)
            + dg_dxi2 * (-2.0 * zeta * u * xi2)
        )
        Fz = -(V_scale / zR) * dg_dzeta
        return np.array([Fx, Fy, Fz], dtype=float)

    # ------------------------------------------------------------------
    # Potential landscape, barrier depth, non-Gaussian PDF & overdamped PSD
    # ------------------------------------------------------------------
    def quartic_coefficients(self, particle) -> tuple[float, float, float]:
        """
        Returns ``(k_z [N/m], k_ρz [N/m³], k_ρ [N/m³])`` from the exact Taylor
        expansion of ``V(ρ, z)`` at the origin, matching
        ``(k_z/2) z² − k_ρz ρ²z² + (k_ρ/4) ρ⁴`` (Eq. (2) of Almeida et al., 2023).

        At the ideal dark focus (``θ = π``, ``gauss_weight = 0.5``), lower-order
        terms vanish and ``k_z = 4 V_scale / zR²``, ``k_ρz = 8 V_scale / (w0² zR²)``
        (including the Gaussian-envelope cross term), ``k_ρ = 8 V_scale / w0⁴``.
        For general ``(θ, gauss_weight)``, returns the exact origin derivatives
        ``(∂²V/∂z², −¼ ∂⁴V/(∂ρ²∂z²), (1/6) ∂⁴V/∂ρ⁴)``; note that lower-order
        terms ``V(0,0)``, ``(∂V/∂z) z`` (when ``sin θ ≠ 0``), and ``(k_ρ2/2) ρ²``
        are also nonzero away from ``(π, 0.5)``.
        """
        V_scale = self.potential_scale(particle)
        if V_scale <= 0:
            return 0.0, 0.0, 0.0
        wg = self.wg
        wlg = self.wlg
        c_th = float(np.cos(self.θ))
        kz = -2.0 * (1.0 + 6.0 * wg * wlg * c_th) * V_scale / (self.zR ** 2)
        krz = -(4.0 + 8.0 * (wlg ** 2) + 32.0 * wg * wlg * c_th) * V_scale / ((self.w0 ** 2) * (self.zR ** 2))
        kr = 4.0 * (2.0 + 12.0 * (wlg ** 2) + 12.0 * wg * wlg * c_th) * V_scale / (self.w0 ** 4)
        return float(kz), float(krz), float(kr)

    @staticmethod
    def _minimax_escape_depth(V_2d: np.ndarray) -> np.ndarray:
        """
        Exact 2D minimax escape depth ``E_escape(ρ, z) - V(ρ, z)`` on a cylindrical
        ``(ρ, z)`` grid with outer escape boundaries ``ρ = ρ_max`` and ``z = ±z_max``
        (``ρ = 0`` is the symmetry axis, not an escape boundary). Uses 8-connectivity
        so open diagonal valleys (such as pure LG01) yield zero escape depth.
        """
        nr, nz = V_2d.shape
        esc = np.full((nr, nz), np.inf, dtype=float)
        pq: list[tuple[float, int, int]] = []
        for iz in range(nz):
            v = float(V_2d[nr - 1, iz])
            esc[nr - 1, iz] = v
            pq.append((v, nr - 1, iz))
        for ir in range(nr - 1):
            v0 = float(V_2d[ir, 0])
            esc[ir, 0] = v0
            pq.append((v0, ir, 0))
            v1 = float(V_2d[ir, nz - 1])
            esc[ir, nz - 1] = v1
            pq.append((v1, ir, nz - 1))
        heapq.heapify(pq)
        neighbors = ((-1, 0), (1, 0), (0, -1), (0, 1), (-1, -1), (-1, 1), (1, -1), (1, 1))
        while pq:
            cost, r, z = heapq.heappop(pq)
            if cost > esc[r, z]:
                continue
            for dr, dz in neighbors:
                nr2 = r + dr
                nz2 = z + dz
                if 0 <= nr2 < nr and 0 <= nz2 < nz:
                    v_nb = float(V_2d[nr2, nz2])
                    nc = cost if cost >= v_nb else v_nb
                    if nc < esc[nr2, nz2]:
                        esc[nr2, nz2] = nc
                        heapq.heappush(pq, (nc, nr2, nz2))
        return esc - V_2d

    @staticmethod
    def _find_barrier(V_half: np.ndarray, coord_half: np.ndarray) -> tuple[float, float, int]:
        if len(V_half) > 2 and (V_half[1] < -1e-9 or V_half[2] < -1e-9):
            return 0.0, float(coord_half[0]), 0
        best_val = 0.0
        best_idx = 0
        for idx in range(1, len(V_half)):
            if V_half[idx] < -1e-6:
                break
            if V_half[idx] > best_val:
                best_val = float(V_half[idx])
                best_idx = idx
            elif best_val > 0.5 and V_half[idx] < best_val * 0.995:
                break
        return best_val, float(coord_half[best_idx]), best_idx

    def analyze(
        self,
        particle,
        *,
        T: float = 300.0,
        viscosity: float = 1.55e-3,
        detection_floor: float = 1e-17,
        f_min_Hz: float = 1.0,
        f_max_Hz: float = 300.0,
        num_freq: int = 240,
        num_grid: int = 161,
    ) -> dict:
        """
        Computes bottle profiles, barrier depths, exact 1D equilibrium Boltzmann
        PDFs (including radial excess kurtosis), and one-sided overdamped position
        PSDs ``G_xx(f) = D / [π² (f² + f_c²)]`` (note: one-sided, twice the
        two-sided PSD convention used elsewhere in ``levisim``).

        Parameters
        ----------
        particle : Bead or Particle
            Trapped microparticle (must provide radius ``r`` and permittivity
            ``εr`` or refractive index ``n_particle``).
        T : float, optional
            Bath temperature [K] (default ``300.0``).
        viscosity : float, optional
            Medium dynamic viscosity ``η`` [Pa·s] (default ``1.55e-3``).
        detection_floor : float, optional
            Additive QPD background PSD floor [m²/Hz] (default ``1e-17``).
        f_min_Hz, f_max_Hz : float, optional
            Frequency range [Hz] for the overdamped PSD (default ``1..300 Hz``).
        num_freq : int, optional
            Number of log-spaced frequency points (default ``240``).
        num_grid : int, optional
            Number of spatial grid points along radial and axial cuts (odd, default ``161``).

        Returns
        -------
        dict
            Dictionary with spatial/frequency grids, intensity, potential, PDF,
            PSD arrays, and scalar telemetry.
        """
        if num_grid % 2 == 0:
            num_grid += 1

        R, n_p = self._particle_radius_and_index(particle)
        kBT = kB * float(T)
        V_scale = self.potential_scale(particle)
        m = n_p / self.n_medium
        alpha = self.clausius_mossotti(particle)

        x_max = 1.85 * self.w0
        z_max = 1.85 * self.zR
        x_m = np.linspace(-x_max, x_max, num_grid)
        z_m = np.linspace(-z_max, z_max, num_grid)
        mid = num_grid // 2
        rho_m = x_m[mid:]

        ir_eq = 0
        iz_eq = mid
        bar_2d_kT = 0.0
        if V_scale > 0.0:
            V_2d_kT = V_scale * self.normalized_intensity(rho_m[:, None], z_m[None, :]) / kBT
            depth_2d = self._minimax_escape_depth(V_2d_kT)
            flat_best = int(np.argmax(depth_2d))
            cand_r, cand_z = divmod(flat_best, num_grid)
            if depth_2d[cand_r, cand_z] >= 3.0:
                ir_eq = cand_r
                iz_eq = cand_z
                bar_2d_kT = float(depth_2d[ir_eq, iz_eq])

        rho_eq = float(rho_m[ir_eq])
        z_eq = float(z_m[iz_eq])

        I_x_norm = self.normalized_intensity(np.abs(x_m), np.full_like(x_m, z_eq))
        I_z_norm = self.normalized_intensity(np.full_like(z_m, rho_eq), z_m)
        I_min_norm = float(self.normalized_intensity(rho_eq, z_eq))

        V_x_kT = V_scale * (I_x_norm - I_min_norm) / kBT
        V_z_kT = V_scale * (I_z_norm - I_min_norm) / kBT

        if V_scale > 0.0 and bar_2d_kT > 0.0:
            bar_rho_kT, rho_bar_m, rho_bar_rel = self._find_barrier(V_x_kT[mid + ir_eq:], x_m[mid + ir_eq:])
            rho_bar_idx = ir_eq + rho_bar_rel
            bar_z_pos, z_bar_pos, idx_z_pos = self._find_barrier(V_z_kT[iz_eq:], z_m[iz_eq:])
            bar_z_neg, z_bar_neg, idx_z_neg = self._find_barrier(V_z_kT[iz_eq::-1], z_m[iz_eq::-1])
            bar_z_kT = min(bar_z_pos, bar_z_neg)
            z_bar_m = abs(z_bar_pos - z_eq) if bar_z_pos <= bar_z_neg else abs(z_bar_neg - z_eq)
        else:
            bar_rho_kT, rho_bar_m, rho_bar_idx = 0.0, 0.0, 0
            bar_z_kT, z_bar_m, idx_z_pos, idx_z_neg = 0.0, 0.0, 0, 0

        trap_depth_kT = min(bar_rho_kT, bar_z_kT)
        trapped = bool(trap_depth_kT >= 3.0 and bar_2d_kT >= 3.0)

        if trapped and alpha < 0:
            kz_poly, krz_poly, kr_poly = self.quartic_coefficients(particle)
        else:
            kz_poly, krz_poly, kr_poly = 0.0, 0.0, 0.0

        gamma0 = 6.0 * π * float(viscosity) * R
        D_th = kBT / gamma0

        pdf_x_m = np.zeros_like(x_m)
        pdf_x_gauss_m = np.zeros_like(x_m)
        pdf_z_m = np.zeros_like(z_m)

        if trapped and rho_bar_idx >= 2 and idx_z_pos >= 1 and idx_z_neg >= 1:
            sl_x = slice(mid - rho_bar_idx, mid + rho_bar_idx + 1)
            Vx_in = np.maximum(0.0, V_x_kT[sl_x])
            w_x = np.exp(-np.minimum(Vx_in, 700.0))
            Z_x = float(np.trapezoid(w_x, x_m[sl_x]))
            if Z_x > 0:
                p_x = w_x / Z_x
                x_in = x_m[sl_x]
                x2 = float(np.trapezoid((x_in ** 2) * p_x, x_in))
                x4 = float(np.trapezoid((x_in ** 4) * p_x, x_in))
                x_rms = float(np.sqrt(max(x2, 1e-30)))
                kurtosis_x = float(x4 / (x2 * x2) - 3.0) if x2 > 0 else 0.0
                pdf_x_m[sl_x] = p_x
                pdf_x_gauss_m = (1.0 / (np.sqrt(2.0 * π) * x_rms)) * np.exp(-0.5 * (x_m / x_rms) ** 2)
            else:
                x_rms = self.w0
                kurtosis_x = 0.0

            sl_z = slice(iz_eq - idx_z_neg, iz_eq + idx_z_pos + 1)
            Vz_in = np.maximum(0.0, V_z_kT[sl_z])
            w_z = np.exp(-np.minimum(Vz_in, 700.0))
            Z_z = float(np.trapezoid(w_z, z_m[sl_z]))
            if Z_z > 0:
                p_z = w_z / Z_z
                z_in = z_m[sl_z]
                z_mean = float(np.trapezoid(z_in * p_z, z_in))
                z_var = float(np.trapezoid(((z_in - z_mean) ** 2) * p_z, z_in))
                z_rms = float(np.sqrt(max(z_var, 1e-30)))
                pdf_z_m[sl_z] = p_z
            else:
                z_rms = self.zR

            k_eff_x = kBT / max(x_rms * x_rms, 1e-30)
            k_eff_z = kBT / max(z_rms * z_rms, 1e-30)
            fc_x_Hz = float(k_eff_x / (2.0 * π * gamma0))
            fc_z_Hz = float(k_eff_z / (2.0 * π * gamma0))
        else:
            x_rms = self.w0
            z_rms = self.zR
            kurtosis_x = 0.0
            k_eff_x = 0.0
            k_eff_z = 0.0
            fc_x_Hz = 0.0
            fc_z_Hz = 0.0

        f_Hz = np.geomspace(float(f_min_Hz), float(f_max_Hz), int(num_freq))
        Sxx = D_th / ((π ** 2) * (f_Hz ** 2 + fc_x_Hz ** 2)) + float(detection_floor)
        Szz = D_th / ((π ** 2) * (f_Hz ** 2 + fc_z_Hz ** 2)) + float(detection_floor)
        Sbg = np.full_like(f_Hz, float(detection_floor))

        phase_deg = self.θ * 180.0 / π
        if trapped:
            status = 'TRAPPED IN DARK FOCUS'
        elif m >= 1.0:
            status = 'UNSTABLE (n_p >= n_m, ATTRACTIVE)'
        elif self.gauss_weight < 0.08:
            status = 'TRAP LOST (PURE LG BRIGHT CORE)'
        elif abs(phase_deg - 180.0) > 45.0:
            status = 'DARK CORE OPEN (PHASE DETUNED)'
        else:
            status = 'WEAK BARRIER (< 3 kBT)'

        return {
            'f_Hz': f_Hz,
            'Sxx': Sxx,
            'Szz': Szz,
            'Sbg': Sbg,
            'x_m': x_m,
            'z_m': z_m,
            'I_x_norm': I_x_norm,
            'I_z_norm': I_z_norm,
            'V_x_kT': V_x_kT,
            'V_z_kT': V_z_kT,
            'pdf_x_m': pdf_x_m,
            'pdf_x_gauss_m': pdf_x_gauss_m,
            'pdf_z_m': pdf_z_m,
            'trapped': trapped,
            'status': status,
            'm_ratio': float(m),
            'alpha_cm': float(alpha),
            'w0': float(self.w0),
            'zR': float(self.zR),
            'bottle_width': float(self.bottle_width),
            'bottle_height': float(self.bottle_height),
            'dark_core_ratio': float(I_min_norm),
            'rho_eq_m': rho_eq,
            'z_eq_m': z_eq,
            'barrier_2d_kT': bar_2d_kT,
            'barrier_rho_kT': float(bar_rho_kT),
            'barrier_z_kT': float(bar_z_kT),
            'trap_depth_kT': float(trap_depth_kT),
            'fc_x_Hz': float(fc_x_Hz),
            'fc_z_Hz': float(fc_z_Hz),
            'x_rms': float(x_rms),
            'z_rms': float(z_rms),
            'kurtosis_x': float(kurtosis_x),
            'kz_N_m': float(kz_poly),
            'krz_N_m3': float(krz_poly),
            'kr_N_m3': float(kr_poly),
            'k_eff_x_N_m': float(k_eff_x),
            'gamma_Ns_m': float(gamma0),
            'D_m2_s': float(D_th),
            'rho_bar_m': float(rho_bar_m),
            'z_bar_m': float(z_bar_m),
        }

    @classmethod
    def almeida2023_preset(cls):
        """
        Returns ``(DarkFocusTweezer, Bead)`` configured for the experimental
        setup of Almeida et al., Phys. Rev. Lett. 131, 163601 (2023):
        780 nm bottle beam at NA = 0.46 trapping a 575 nm SiO2 microsphere
        (``n_p = 1.45``) in clove oil (``n_m = 1.53``).
        """
        from levisim.physics.bead import Bead

        dft = cls(
            Power=18.0 * mW,
            λ=780.0 * nm,
            NA=0.46,
            n_medium=1.53,
            θ=π,
            gauss_weight=0.50,
            mie_overlap=True,
        )
        bead = Bead(r=575.0 * nm, λ=780.0 * nm, εr=1.45 ** 2)
        return dft, bead

    def __repr__(self) -> str:
        return (
            f'DarkFocusTweezer(Power={self.Power / mW:.2f}*mW, λ={self.λ / nm:.1f}*nm, '
            f'NA={self.NA:.2f}, n_medium={self.n_medium:.2f}, θ={self.θ * 180 / π:.1f}°, '
            f'gauss_weight={self.gauss_weight:.2f})'
        )
