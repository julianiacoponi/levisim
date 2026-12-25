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
import warnings
from functools import lru_cache
from math import ceil
from typing import NamedTuple

import numpy as np
from scipy.ndimage import label

from levisim.core.constants import c, kB, π
from levisim.core.units import mW, nm
from levisim.core.warnings import LevisimWarning, user_stacklevel
from levisim.physics.fields.base import ForceElement, as_position

__all__ = ['DarkFocusTweezer']


@lru_cache(maxsize=64)
def _unit_ball_rule(n_height, n_radius, n_angle):
    """
    Nodes (a, b, h) and weights of the average over the unit ball of a function that is even in b: h
    is the height along the beam, a and b lie across it. With τ = (a² + b²)/(1 - h²) and the angle φ
    the average is ∫ (3/4)(1 - h²) dh ∫ dτ ∫ dφ/2π: Gauss-Legendre points in h and in τ, midpoints of
    equal steps over half a turn in φ. `dark_focus_physics.js` of the web lab uses the same points
    """
    h, weight_h = np.polynomial.legendre.leggauss(n_height)
    τ, weight_τ = np.polynomial.legendre.leggauss(n_radius)
    φ = (np.arange(n_angle) + 0.5) * π / n_angle
    h, τ, φ = np.meshgrid(h, (1 + τ) / 2, φ, indexing='ij')
    weight = (0.75 * weight_h[:, None, None] * (weight_τ[:, None] / 2) / n_angle) * (1 - h**2)
    radius = np.sqrt((1 - h**2) * τ)
    return (radius * np.cos(φ)).ravel(), (radius * np.sin(φ)).ravel(), h.ravel(), weight.ravel()


class _Pocket(NamedTuple):
    """
    A dark pocket of the averaged light: its minimum, the light on the lowest pass out of it (in units of
    I0), the same as found on the search grid (which separates the pocket from the outside there), and that grid
    """
    ρ: float
    z: float
    lowest: float
    escape: float
    grid_escape: float
    grid_ρ: np.ndarray
    grid_z: np.ndarray
    grid_light: np.ndarray
    index: tuple


def _connected(mask, start):
    """The part of a 2-D mask that hangs together with the point `start`, diagonal neighbours included"""
    parts, _ = label(mask, structure=np.ones((3, 3)))
    return parts == parts[start]


def _packed_points(centre, start, end, width, n):
    """n Gauss-Legendre points and weights on [start, end] in t, centre + width·sinh t: dense within `width` of the centre"""
    t, weight = np.polynomial.legendre.leggauss(n)
    t0, t1 = np.arcsinh((start - centre) / width), np.arcsinh((end - centre) / width)
    t = (t0 + t1) / 2 + (t1 - t0) / 2 * t
    return centre + width * np.sinh(t), weight * (t1 - t0) / 2 * width * np.cosh(t)


def _project_onto_x(x, ρ, n):
    """
    P(x) = ∫ n(√(x² + y²)) dy, normalised, of a density n(ρ) given at the points ρ. With s = ρ² it is
    ∫ n ds/√(s - x²), here for n linear in s between the points, constant before the first and 0 after the last
    """
    s, n = np.concatenate([[0.0], ρ**2]), np.concatenate([n[:1], n])
    slope = np.diff(n) / np.diff(s)
    r = np.sqrt(np.maximum(s - x[:, None]**2, 0.0))
    offset = n[:-1] + slope * (x[:, None]**2 - s[:-1])
    integral = 2 * (offset * np.diff(r) + slope * np.diff(r**3) / 3)
    return integral.sum(axis=1) / (π * np.trapezoid(n, s))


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
    gradient force repels the particle from bright regions into the dark core.
    A sphere much smaller than ``w0`` then moves in the nonharmonic potential
    ``V(ρ, z) ≈ (k_z/2) z² − k_ρz ρ²z² + (k_ρ/4) ρ⁴``, with no radial stiffness
    at the centre. A larger sphere of radius ``R`` feels the light averaged
    over its volume, and the average of ``ρ⁴`` is ``ρ⁴ + 1.6 R²ρ²`` plus a
    constant: its trap is harmonic near the centre, and quartic only beyond
    ``ρ ≈ 1.3 R``. When ``R`` exceeds about ``1.1 w0`` the averaged light has
    no radial wall any more and the trap is gone.

    What the model leaves out:

    - Radiation pressure, which pushes the sphere along the beam. It is not
      part of :meth:`force` and :meth:`potential`. :meth:`scattering_force_estimate`
      says how large it is, and :meth:`analyze` compares it with the largest
      restoring force and warns when it matters (for silica in clove oil from
      about ``R = 360 nm`` on). Photon recoil noise is left out too; in a liquid
      it is negligible beside the thermal force.
    - Corrections beyond the paraxial beam and the first Born order. In the
      setting of :meth:`almeida2023_preset` the radial wall is within 15 % of
      the exact Lorenz-Mie one, averaged over the directions along and across
      the polarisation, from ``R = 100 nm`` to ``575 nm``. Away from ``θ = π``
      this holds up to ``R = 400 nm``; for 575 nm at 130° it is a third too high.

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
        If True (default) the light is averaged over the volume of the sphere:
        the first Born (Rayleigh-Gans) order of the gradient force, for a
        sphere of any size compared with the bottle. If False the sphere is a
        point dipole at its centre, which is right for ``R ≪ w0`` only.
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

    # ------------------------------------------------------------------
    # Optical intensity field
    # ------------------------------------------------------------------
    def normalized_intensity(self, rho, z):
        """
        Dimensionless bottle-beam intensity ``I(ρ, z) / I0``.

        Accepts scalars or NumPy arrays of matching/broadcastable shape.
        """
        zeta = np.asarray(z, dtype=float) / self.zR
        u = 1.0 / (1.0 + zeta * zeta)
        xi2 = (np.asarray(rho, dtype=float) / self.w0)**2 * u
        term_lg = 1.0 - 2.0 * xi2
        g = self.gauss_weight
        # cos(θ - 2ψ) with the Gouy phase ψ = arctan ζ
        cos_phase = np.cos(self.θ) * (2.0 * u - 1.0) + 2.0 * np.sin(self.θ) * zeta * u
        interference = g + (1.0 - g) * term_lg**2 + 2.0 * np.sqrt(g * (1.0 - g)) * term_lg * cos_phase
        out = u * np.exp(-2.0 * xi2) * np.maximum(0.0, interference)
        return float(out) if np.ndim(out) == 0 else out

    def intensity(self, rho, z):
        """Optical intensity ``I(ρ, z)`` [W/m²]."""
        return self.I0 * self.normalized_intensity(rho, z)

    def _intensity_derivatives(self, s, z, *orders):
        """
        The derivatives ∂ⁿ⁺ᵐ(I/I0)/∂sⁿ∂zᵐ of the intensity as a function of s = ρ² and z, one for each
        (n, m) in `orders`, with m = 0, 1 or 2
        [m^(-2n - m)]

        I/I0 = u e^{-2ξ} M(ξ, C) with u = 1/(1 + ζ²), ζ = z/z_R, ξ = u s/w0² and M = g + (1 - g)A² + C A,
        A = 1 - 2ξ, C = 2√(g(1 - g)) cos(θ - 2ψ), ψ = arctan ζ. M is quadratic in ξ and linear in C
        """
        ζ = z / self.zR
        u = 1 / (1 + ζ*ζ)
        q = u / self.w0**2
        ξ = q * s
        A = 1 - 2*ξ
        g, mix = self.gauss_weight, 2 * np.sqrt(self.gauss_weight * (1 - self.gauss_weight))
        cosθ, sinθ, cos2ψ, sin2ψ = np.cos(self.θ), np.sin(self.θ), 2*u - 1, 2*ζ*u
        C, S = mix * (cosθ*cos2ψ + sinθ*sin2ψ), mix * (sinθ*cos2ψ - cosθ*sin2ψ)
        M, dM, ddM = g + (1 - g)*A*A + C*A, -4*(1 - g)*A - 2*C, 8*(1 - g)
        decay = np.exp(-2*ξ)

        def G(j):
            """∂ʲ(e^{-2ξ} M)/∂ξʲ"""
            return (-2)**j * decay * (M - j/2 * dM + j*(j - 1)/8 * ddM)

        def H(j):
            """∂ʲ(e^{-2ξ} A)/∂ξʲ, the derivative of G(j) with respect to C"""
            return (-2)**j * decay * (A + j)

        out = []
        for n, m in orders:
            value = G(n)                                    # times qⁿu, which is proportional to u^(n + 1)
            if m > 0:
                u1, u2 = -2*ζ*u, 8*(ζ*u)**2 - 2*u           # u'/u and u''/u, also of ξ; ' = ∂/∂ζ
                C1, C2 = 2*u*S, 2*u*(u1*S - 2*u*C)          # C' and C''
                slope = G(n + 1)*u1*ξ + H(n)*C1             # G(n)'
                if m == 1:
                    value = (n + 1)*u1*value + slope
                else:
                    curvature = G(n + 2)*(u1*ξ)**2 + 2*H(n + 1)*u1*ξ*C1 + G(n + 1)*u2*ξ + H(n)*C2
                    value = (n + 1)*(n*u1**2 + u2)*value + 2*(n + 1)*u1*slope + curvature
            out.append(q**n * u * value / self.zR**m)
        return out

    def _nodes(self, R):
        """
        Where a sphere of radius R samples the light: the offsets (a, b, h) from its centre [m], and
        their weights. The number of points grows with R/w0 so that the average is right to 1e-3 of
        its largest value up to R/w0 = 4, and to 1e-4 up to R/w0 = 1
        """
        if not self.mie_overlap:
            return np.zeros(1), np.zeros(1), np.zeros(1), np.ones(1)
        size = R / self.w0 - 1e-9
        a, b, h, weight = _unit_ball_rule(4 + ceil(3 * size), 1 + ceil(2.5 * size), 3 + ceil(3 * size))
        return R*a, R*b, R*h, weight

    def _mean_intensity(self, ρ, z, R):
        """`mean_intensity` for a sphere of radius R; ρ and z broadcast"""
        a, b, h, weight = self._nodes(R)
        ρ, z = np.broadcast_arrays(np.asarray(ρ, dtype=float), np.asarray(z, dtype=float))
        out = np.empty(ρ.size)
        points = max(1, 400_000 // len(weight))             # at a time, to keep the arrays small
        for i in range(0, ρ.size, points):
            part = slice(i, i + points)
            distance = np.hypot(ρ.flat[part][:, None] + a, b)
            out[part] = self.normalized_intensity(distance, z.flat[part][:, None] + h) @ weight
        return out.reshape(ρ.shape)

    def _mean_derivatives(self, ρ, z, R):
        """
        Gradient (∂ρ, ∂z) and Hessian (∂ρρ, ∂ρz, ∂zz) of the averaged intensity at (ρ, z): the
        averages of the analytic derivatives, so that force, stiffness and potential belong together
        [m⁻¹, m⁻²]
        """
        a, b, h, weight = self._nodes(R)
        x = ρ + a
        Is, Iss, Iz, Isz, Izz = self._intensity_derivatives(x*x + b*b, z + h, (1, 0), (2, 0), (0, 1), (1, 1), (0, 2))
        gradient = weight @ (2*x*Is), weight @ Iz
        hessian = weight @ (2*Is + 4*x*x*Iss), weight @ (2*x*Isz), weight @ Izz
        return gradient, hessian

    def _axis_fourth_derivatives(self, z, R):
        """∂⁴/∂ρ⁴ and ∂⁴/(∂ρ²∂z²) of the averaged intensity on the axis at height z [m⁻⁴]"""
        a, b, h, weight = self._nodes(R)
        Iss, Isss, Issss, Iszz, Isszz = self._intensity_derivatives(a*a + b*b, z + h, (2, 0), (3, 0), (4, 0), (1, 2), (2, 2))
        return weight @ (12*Iss + 48*a**2*Isss + 16*a**4*Issss), weight @ (2*Iszz + 4*a**2*Isszz)

    # ------------------------------------------------------------------
    # Particle coupling & ForceElement interface
    # ------------------------------------------------------------------
    @staticmethod
    def _radius(particle) -> float:
        """Radius of the sphere [m]; anything that is not a sphere is refused"""
        if hasattr(particle, 'r'):
            return float(particle.r)
        if getattr(particle, 'is_sphere', False):
            return float(particle.a)
        if hasattr(particle, 'radius') and not hasattr(particle, 'length'):
            return float(particle.radius)
        raise ValueError(
            f'DarkFocusTweezer describes spheres only, but the particle is of type {type(particle).__name__}: the potential '
            'is the light averaged over a sphere. Use a Sphere or Bead, or an Ellipsoid with three equal semi-axes'
        )

    def _permittivity_ratio(self, particle):
        """Permittivity of the particle over that of the medium at `self.λ`; complex for an absorber"""
        if hasattr(particle, 'n_particle'):
            ε = particle.n_particle**2
        elif getattr(getattr(particle, 'material', None), 'has_permittivity', False):
            ε = particle.material.εr(self.λ)
        elif hasattr(particle, 'εr'):
            ε = particle.εr
        elif hasattr(particle, 'n'):
            if np.ndim(particle.n) != 0:
                raise ValueError(
                    'DarkFocusTweezer requires an isotropic scalar refractive index; '
                    f'got non-scalar particle.n of shape {np.shape(particle.n)}'
                )
            ε = particle.n**2
        else:
            raise AttributeError('particle must define `εr`, `n_particle`, or `n`')
        if np.ndim(ε) != 0:
            from levisim.physics.material import _is_isotropic
            tensor = np.asarray(ε)
            if tensor.shape != (3, 3) or not _is_isotropic(tensor):
                raise ValueError(
                    'DarkFocusTweezer requires an isotropic scalar permittivity; '
                    f'got anisotropic tensor εr of shape {tensor.shape}'
                )
            ε = tensor[0, 0]
        ratio = complex(ε) / self.n_medium**2
        return ratio if ratio.imag != 0 else ratio.real

    def refractive_index_ratio(self, particle):
        """
        Particle-to-medium refractive index ratio ``m = n_p / n_m``: a float, or a complex number for a
        particle that absorbs or whose permittivity is negative (a metal)
        [·]
        """
        ratio = self._permittivity_ratio(particle)
        return float(np.sqrt(ratio)) if np.isrealobj(ratio) and ratio >= 0 else complex(np.sqrt(complex(ratio)))

    def _complex_clausius_mossotti(self, particle):
        ratio = self._permittivity_ratio(particle)
        return (ratio - 1.0) / (ratio + 2.0)

    def clausius_mossotti(self, particle) -> float:
        """
        Clausius-Mossotti factor ``α = Re[(ε/ε_m − 1) / (ε/ε_m + 2)]`` with the complex permittivity ε of the
        particle; ``(m² − 1) / (m² + 2)`` for a transparent one, negative for ``m < 1``
        [·]
        """
        return float(np.real(self._complex_clausius_mossotti(particle)))

    def potential_scale(self, particle) -> float:
        """
        Energy of a point dipole at the reference intensity I0, ``V_scale = −(2π n_m R³ / c) α I0`` [J].

        Positive for low-index particles (``m < 1``, ``α < 0``), so high intensity
        forms a repulsive barrier; negative for ``m > 1`` (attractive).
        """
        R = self._radius(particle)
        return -(2.0 * π * self.n_medium * R**3 / c) * self.clausius_mossotti(particle) * self.I0

    def mean_intensity(self, rho, z, particle):
        """
        Intensity averaged over the volume of the sphere centred at (ρ, z), in units of ``I0``: the
        potential is ``potential_scale(particle)`` times this. With ``mie_overlap=False`` it is the
        intensity at the centre. Accepts scalars or NumPy arrays that broadcast
        [·]
        """
        out = self._mean_intensity(rho, z, self._radius(particle))
        return float(out) if np.ndim(out) == 0 else out

    def potential(self, r, particle) -> float:
        """Conservative optical gradient potential ``V(x, y, z)`` [J]."""
        x, y, z = as_position(r)
        return self.potential_scale(particle) * self.mean_intensity(np.hypot(x, y), z, particle)

    def force(self, r, t, particle) -> np.ndarray:
        """
        Gradient force ``F(r) = −∇V(r)`` [N], from the analytic gradient of the intensity averaged over
        the sphere. The radiation pressure is not part of it (`scattering_force_estimate`)
        """
        x, y, z = as_position(r)
        ρ = np.hypot(x, y)
        a, b, h, weight = self._nodes(self._radius(particle))
        Is, Iz = self._intensity_derivatives((ρ + a)**2 + b*b, z + h, (1, 0), (0, 1))
        V_scale = self.potential_scale(particle)
        radial = -V_scale * (weight @ (2*(ρ + a)*Is)) / ρ if ρ > 0 else 0.0
        return np.array([radial * x, radial * y, -V_scale * (weight @ Iz)], dtype=float)

    def stiffness(self, r0=None, particle=None) -> np.ndarray:
        """
        Stiffness tensor ``K_ij = ∂²V/∂r_i∂r_j`` at r0 (default the origin) [N/m], from the analytic second
        derivatives of the intensity averaged over the sphere. At the dark focus the radial stiffness of
        a point dipole (``mie_overlap=False``) is exactly 0
        """
        x, y, z = np.zeros(3) if r0 is None else as_position(r0)
        ρ = np.hypot(x, y)
        on_axis = ρ < 1e-6 * self.w0
        (Iρ, _), (Iρρ, Iρz, Izz) = self._mean_derivatives(0.0 if on_axis else ρ, z, self._radius(particle))
        out, across = (np.array([1.0, 0.0, 0.0]), Iρρ) if on_axis else (np.array([x/ρ, y/ρ, 0.0]), Iρ / ρ)
        up = np.array([0.0, 0.0, 1.0])
        K = across * np.diag([1.0, 1.0, 0.0]) + (Iρρ - across) * np.outer(out, out) + Izz * np.outer(up, up)
        K += Iρz * (np.outer(out, up) + np.outer(up, out))
        return self.potential_scale(particle) * K

    def radiation_pressure_cross_section(self, particle) -> float:
        """
        Cross-section for radiation pressure ``C_pr = C_abs + ∫ (1 − cos ϑ) dσ/dΩ dΩ`` in a plane wave, in the
        Rayleigh-Gans approximation: a dipole pattern times the form factor ``[3 j₁(x)/x]²`` of the
        sphere, ``x = 2kR sin(ϑ/2)``, and the absorption ``C_abs = 4πkR³ Im α`` of its volume
        [m²]
        """
        R = self._radius(particle)
        α = self._complex_clausius_mossotti(particle)
        k = 2 * π * self.n_medium / self.λ
        cosϑ, weight = np.polynomial.legendre.leggauss(64)
        x = 2 * k * R * np.sqrt((1 - cosϑ) / 2)
        form = np.where(x > 1e-2, 3 * (np.sin(x) - x*np.cos(x)) / np.maximum(x, 1e-2)**3, 1 - x**2 / 10)
        scattered = 2 * π * k**4 * R**6 * abs(α)**2 * weight @ ((1 - cosϑ) * (1 + cosϑ**2) / 2 * form**2)
        return float(scattered + 4 * π * k * R**3 * np.imag(α))

    def scattering_force_estimate(self, particle, r=(0.0, 0.0, 0.0)) -> float:
        """
        Estimate of the radiation pressure on the sphere at r, ``n_m C_pr ⟨I⟩ / c`` along the beam (+z), with
        ⟨I⟩ the intensity averaged over the sphere [N]. It is not part of `force`. It says when that
        push matters, not where it moves the sphere: at the dark focus of `almeida2023_preset` it is 0.6
        to 0.7 of the exact Lorenz-Mie force for R = 250 to 575 nm
        """
        x, y, z = as_position(r)
        light = self.I0 * self.mean_intensity(np.hypot(x, y), z, particle)
        return self.n_medium * self.radiation_pressure_cross_section(particle) * light / c

    # ------------------------------------------------------------------
    # Potential landscape, barrier depth, non-Gaussian PDF & overdamped PSD
    # ------------------------------------------------------------------
    def quartic_coefficients(self, particle, z: float = 0.0) -> tuple[float, float, float]:
        """
        Returns ``(k_z [N/m], k_ρz [N/m³], k_ρ [N/m³])``, the exact derivatives
        ``(∂²V/∂z², −¼ ∂⁴V/(∂ρ²∂z²), (1/6) ∂⁴V/∂ρ⁴)`` of ``V(ρ, z)`` on the axis at the
        height z (default the focus), for the expansion
        ``(k_z/2) z² − k_ρz ρ²z² + (k_ρ/4) ρ⁴`` (Eq. (2) of Almeida et al., 2023).

        For a point dipole at the ideal dark focus (``mie_overlap=False``,
        ``θ = π``, ``gauss_weight = 0.5``) the lower-order terms vanish and
        ``k_z = 4 V_scale / zR²``, ``k_ρz = 8 V_scale / (w0² zR²)`` (including the
        Gaussian-envelope cross term), ``k_ρ = 8 V_scale / w0⁴``. Otherwise ``V(0, z)``,
        a slope along z and the harmonic radial term ``(k_x/2) ρ²`` are there too:
        ``k_x`` is `stiffness` at the same point, and for a sphere of the size of
        the dark core it is the largest term.
        """
        R, V_scale = self._radius(particle), self.potential_scale(particle)
        _, (_, _, Izz) = self._mean_derivatives(0.0, z, R)
        Iρρρρ, Iρρzz = self._axis_fourth_derivatives(z, R)
        return float(V_scale * Izz), float(-V_scale / 4 * Iρρzz), float(V_scale / 6 * Iρρρρ)

    @staticmethod
    def _escape_energy(V_2d: np.ndarray) -> np.ndarray:
        """
        The lowest energy with which each point (ρ, z) of a cylindrical grid can be left for good: the
        minimum over all paths to the outer faces ``ρ = ρ_max`` and ``z = ±z_max`` of the highest V on the
        path (``ρ = 0`` is the symmetry axis, not a way out). Neighbours include the diagonal ones, so
        that open diagonal valleys (such as pure LG01) hold nothing.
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
        return esc

    def _deepest_pocket(self, R):
        """
        The deepest dark pocket of the averaged light for a sphere of radius R, as a `_Pocket`, or None

        The search runs in the coordinates of the beam, ρ/w(z) and the Gouy phase arctan(z/z_R): there an
        open dark cone such as that of the pure LG(0,1) mode follows a line of the grid. A barrier that is
        a product of the grid shrinks with its step (by about 4 for half the step); one that falls below
        half the barrier found with twice the step is not accepted, nor is a pocket without a minimum in it
        """
        η, ψ = np.arange(41) / (12 * np.sqrt(2)), np.radians(np.arange(-80, 81, 2))
        ρ, z = η[:, None] * self.w0 / np.cos(ψ), self.zR * np.tan(ψ)
        light = self._mean_intensity(ρ, z, R)
        escape, coarse = self._escape_energy(light), light[::2, ::2]
        depth = escape - light
        deepest = depth.max()
        if deepest <= 0 or deepest < 0.5 * (self._escape_energy(coarse) - coarse).max():
            return None
        ir, iz = np.unravel_index(np.argmax(depth > deepest * (1 - 1e-9)), depth.shape)    # the first of equals
        minimum = self._polish_minimum(ρ[ir, iz], z[iz], R)
        if minimum is None:
            return None
        ρ_eq, z_eq = minimum
        lowest = float(self._mean_intensity(ρ_eq, z_eq, R))
        grid_escape = float(escape[ir, iz])
        i, j = np.argwhere(light == grid_escape)[0]
        pass_light = self._polish_pass(ρ[i, j], z[j], R)
        return _Pocket(ρ_eq, z_eq, lowest, grid_escape if pass_light is None else pass_light, grid_escape, ρ, z, light, (ir, iz))

    @staticmethod
    def _is_closed(pocket) -> bool:
        """Whether there is a pocket with a wall of more than a thousandth of I0; with a lower one the light is as good as open"""
        return pocket is not None and pocket.escape - pocket.lowest > 1e-3

    def _polish_minimum(self, ρ, z, R):
        """
        The minimum of the averaged light next to the grid point (ρ, z), by Newton's method. None if there is
        none: then the pocket was an open valley that only the points of the grid close
        """
        for _ in range(16):
            (Iρ, Iz), (Iρρ, Iρz, Izz) = self._mean_derivatives(ρ, z, R)
            if ρ == 0:
                if Izz <= 0:
                    return None
                Δρ, Δz = 0.0, Iz / Izz
                if Iρρ < -1e-8 / self.w0**2 and abs(Δz) < 1e-10 * self.zR:
                    # the axis is a ridge, the minimum a ring closer to it than the next line of the grid
                    ρ = float(np.sqrt(-6 * Iρρ / self._axis_fourth_derivatives(z, R)[0]))
                    continue
            else:
                det = Iρρ * Izz - Iρz**2
                if Iρρ <= 0 or det <= 0:
                    return None
                Δρ, Δz = (Izz * Iρ - Iρz * Iz) / det, (Iρρ * Iz - Iρz * Iρ) / det
            ρ -= float(np.clip(Δρ, -self.w0 / 12, self.w0 / 12))
            z -= float(np.clip(Δz, -self.zR / 20, self.zR / 20))
        converged = abs(Δρ) < 1e-6 * self.w0 and abs(Δz) < 1e-6 * self.zR
        return (float(ρ), float(z) + 0.0) if converged else None             # + 0.0: no negative zero

    def _polish_pass(self, ρ, z, R):
        """
        The averaged light at the saddle next to the grid point (ρ, z), by Newton's method. None if there is none
        within three steps of the search grid: the pass out of an open bottle can be a mere edge of that grid
        """
        def place(ρ, z):                                                    # in steps of the search grid
            ψ = np.arctan(z / self.zR)
            return np.array([12 * np.sqrt(2) * ρ / self.w0 * np.cos(ψ), np.degrees(ψ) / 2])

        start = place(ρ, z)
        for _ in range(24):
            (Iρ, Iz), (Iρρ, Iρz, Izz) = self._mean_derivatives(ρ, z, R)
            det = Iρρ * Izz if ρ == 0 else Iρρ * Izz - Iρz**2
            if det >= 0:
                return None
            Δρ, Δz = (0.0, Iz / Izz) if ρ == 0 else ((Izz * Iρ - Iρz * Iz) / det, (Iρρ * Iz - Iρz * Iρ) / det)
            ρ -= float(np.clip(Δρ, -self.w0 / 12, self.w0 / 12))
            z -= float(np.clip(Δz, -self.zR / 20, self.zR / 20))
        converged = abs(Δρ) < 1e-6 * self.w0 and abs(Δz) < 1e-6 * self.zR and np.abs(place(ρ, z) - start).max() < 3
        return float(self._mean_intensity(ρ, z, R)) if converged else None

    def _first_wall(self, ρ, z, R):
        """
        The first maximum of the averaged light along a line of points (ρ, z) in equal steps, refined with
        a parabola: (fraction of the line, light there). (0, light at the start) if the light falls at once
        """
        light = self._mean_intensity(ρ, z, R)
        falls = np.flatnonzero(np.diff(light) < 0)
        i = int(falls[0]) if len(falls) else len(light) - 1
        if i == 0 or i == len(light) - 1:
            return i / (len(light) - 1), float(light[i])
        before, top, after = light[i - 1:i + 2]
        shift = 0.5 * (before - after) / (before - 2*top + after)
        return (i + shift) / (len(light) - 1), float(top - 0.25 * (before - after) * shift)

    def _cut_walls(self, pocket, R):
        """
        The walls on the two lines through the minimum of a pocket: (radius [m], light) of the first wall
        outwards at the height of the minimum, and (height [m], light) of the walls above and below it
        """
        η, steps = 2.4 * self.w0 * np.sqrt(1 + (pocket.z / self.zR)**2), np.linspace(0, 1, 121)
        fraction, outwards = self._first_wall(pocket.ρ + η * steps, pocket.z, R)
        walls = [(pocket.ρ + η * fraction, outwards)]
        ψ0 = np.arctan(pocket.z / self.zR)
        for end in (0.48 * π, -0.48 * π):
            fraction, light = self._first_wall(pocket.ρ, self.zR * np.tan(ψ0 + (end - ψ0) * steps), R)
            walls.append((self.zR * np.tan(ψ0 + (end - ψ0) * fraction), light))
        return walls

    def _thermal_averages(self, pocket, R, V_scale, kBT):
        """
        The Boltzmann distribution e^{-V/k_BT} in the pocket below its escape energy, integrated over the
        volume 2πρ dρ dz on Gauss-Legendre points that are packed around the minimum within the thermal
        width there. Returns ⟨x²⟩, ⟨x⁴⟩, ⟨z⟩ and the variance of z, and the marginals behind P(x) and
        P(z): n(ρ) = ∫e^{-V}dz at the points ρ_i, and p(z) = ∫e^{-V}ρdρ/∫∫ at the points z_j
        """
        scale = V_scale / kBT
        escape = scale * (pocket.grid_escape - pocket.lowest)
        # the cells of the search grid that thermal motion can reach, with their neighbours
        cells = _connected(scale * (pocket.grid_light - pocket.lowest) < min(escape, 40.0), pocket.index)
        rows, columns = np.flatnonzero(cells.any(axis=1)), np.flatnonzero(cells.any(axis=0))
        columns = slice(max(columns[0] - 1, 0), columns[-1] + 2)
        ρ_range = [pocket.grid_ρ[max(rows[0] - 1, 0), columns].min(), pocket.grid_ρ[rows[-1] + 1, columns].max()]
        z_range = pocket.grid_z[columns][[0, -1]]

        # thermal widths: V = 1 k_BT on the axes, with the quartic term where the harmonic one is small
        (_, _), (Iρρ, _, Izz) = self._mean_derivatives(pocket.ρ, pocket.z, R)
        Iρρρρ = max(0.0, self._axis_fourth_derivatives(pocket.z, R)[0]) if pocket.ρ == 0 else 0.0
        width_ρ = np.sqrt(2 / scale / (Iρρ/2 + np.sqrt(Iρρ**2/4 + Iρρρρ/6/scale)))
        width_z = np.sqrt(2 / scale / Izz)
        ρ, weight_ρ = _packed_points(pocket.ρ, *ρ_range, width_ρ, 40)
        z, weight_z = _packed_points(pocket.z, *z_range, width_z, 48)

        V = scale * (self._mean_intensity(ρ[:, None], z, R) - pocket.lowest)
        inside = _connected(V < escape, np.unravel_index(np.argmin(V), V.shape))
        density = np.where(inside, np.exp(-np.maximum(V, 0.0)), 0.0)
        n_ρ, p_z = density @ weight_z, (ρ * weight_ρ) @ density
        total = p_z @ weight_z
        ρ2, ρ4 = (ρ**3 * weight_ρ) @ n_ρ / total, (ρ**5 * weight_ρ) @ n_ρ / total
        z_mean = (p_z * z) @ weight_z / total
        z_var = (p_z * (z - z_mean)**2) @ weight_z / total
        return ρ2 / 2, 3 * ρ4 / 8, z_mean, z_var, (ρ, n_ρ), (z, p_z / total)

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
        Computes bottle profiles, escape barrier, the equilibrium Boltzmann distribution of the sphere's
        coordinates (including the excess kurtosis of x), and one-sided overdamped position
        PSDs ``G_xx(f) = D / [π² (f² + f_c²)]`` (note: one-sided, twice the
        two-sided PSD convention used elsewhere in ``levisim``).

        The trap is the deepest pocket that the averaged light encloses, wherever it lies. Its depth
        ``trap_depth_kT`` is the escape barrier: the lowest pass that leads out of it, which for a small
        sphere lies off the axes. The barriers along the two lines through the minimum are
        ``barrier_rho_kT`` (outwards) and ``barrier_z_kT`` (the lower of the two along the beam); they are
        higher. ``trapped`` means a depth of at least 3 k_BT.

        x_rms, z_rms, kurtosis_x, P(x) and P(z) belong to the coordinates that a detector sees, i.e. to the
        three-dimensional Boltzmann distribution integrated over the other two coordinates; the corner
        frequencies are those of a harmonic trap with the same variance. None of these numbers depends on
        `num_grid`, which is for the arrays only.

        Radiation pressure is left out of all this. ``scattering_ratio`` is its estimate at the trap divided
        by the largest force that pulls the sphere back along the beam; above 0.1 a `LevisimWarning` says so.

        Parameters
        ----------
        particle : Bead or Particle
            Trapped microparticle, a sphere (must provide radius ``r`` and permittivity
            ``εr`` or refractive index ``n_particle``).
        T : float, optional
            Bath temperature [K] (default ``300.0``).
        viscosity : float, optional
            Medium dynamic viscosity ``η`` [Pa·s]. The default ``1.55e-3`` is levisim's choice, not a
            measured value of clove oil (eugenol, its main component: about ``8.4e-3`` at 25 °C).
        detection_floor : float, optional
            Additive QPD background PSD floor [m²/Hz] (default ``1e-17``).
        f_min_Hz, f_max_Hz : float, optional
            Frequency range [Hz] for the overdamped PSD (default ``1..300 Hz``).
        num_freq : int, optional
            Number of log-spaced frequency points (default ``240``).
        num_grid : int, optional
            Number of points of the plotted cuts and marginals along x and z (odd, default ``161``).

        Returns
        -------
        dict
            Dictionary with spatial/frequency grids, intensity and potential on the lines through the trap
            (``z = z_eq_m`` for the arrays in x, ``ρ = rho_eq_m`` for those in z), PDF,
            PSD arrays, and scalar telemetry. ``kx_N_m``, ``kz_N_m``, ``krz_N_m3`` and ``kr_N_m3`` are the
            coefficients of the expansion ``(k_x/2) ρ² + (k_z/2) z² − k_ρz ρ²z² + (k_ρ/4) ρ⁴`` about the trap;
            None if the trap is a ring around the axis (``rho_eq_m > 0``) or there is none. ``rho_bar_m`` is the
            radius of the wall around the trap, ``z_bar_m`` the distance from the trap to the lower wall along the
            beam. If nothing is trapped the corner frequencies are 0, and ``x_rms`` and ``z_rms`` are ``w0`` and ``zR``.
        """
        if num_grid % 2 == 0:
            num_grid += 1

        R = self._radius(particle)
        kBT = kB * float(T)
        V_scale = self.potential_scale(particle)
        m = self.refractive_index_ratio(particle)
        alpha = self.clausius_mossotti(particle)
        gamma0 = 6.0 * π * float(viscosity) * R
        D_th = kBT / gamma0

        bottle = self._deepest_pocket(R) if alpha < 0 else None
        pocket = bottle if bottle is not None and V_scale * (bottle.escape - bottle.lowest) >= 0.1 * kBT else None
        if pocket is None:
            rho_eq, z_eq, lowest = 0.0, 0.0, float(self._mean_intensity(0.0, 0.0, R))
            walls = [(0.0, lowest)] * 3
        else:
            rho_eq, z_eq, lowest = pocket.ρ, pocket.z, pocket.lowest
            walls = self._cut_walls(pocket, R)
        (rho_bar_m, wall_out), wall_up, wall_down = walls
        lower = wall_up if wall_up[1] <= wall_down[1] else wall_down
        trap_depth_kT = 0.0 if pocket is None else V_scale * (pocket.escape - pocket.lowest) / kBT
        trapped = bool(trap_depth_kT >= 3.0)

        # the cuts through the trap, wide enough to show its walls
        x_max = max(1.85 * self.w0, 1.2 * rho_bar_m)
        z_max = max(1.85 * self.zR, 1.2 * abs(wall_up[0]), 1.2 * abs(wall_down[0]))
        x_m = np.linspace(-x_max, x_max, num_grid)
        z_m = np.linspace(-z_max, z_max, num_grid)
        V_x_kT = V_scale * (self._mean_intensity(np.abs(x_m), z_eq, R) - lowest) / kBT
        V_z_kT = V_scale * (self._mean_intensity(rho_eq, z_m, R) - lowest) / kBT

        x_rms, z_rms, kurtosis_x, k_eff_x, fc_x_Hz, fc_z_Hz = self.w0, self.zR, 0.0, 0.0, 0.0, 0.0
        pdf_x_m, pdf_x_gauss_m, pdf_z_m = np.zeros_like(x_m), np.zeros_like(x_m), np.zeros_like(z_m)
        kx = kz = krz = kr = push = ratio = None
        if trapped:
            x2, x4, _, z2, (ρ, n_ρ), (z, p_z) = self._thermal_averages(pocket, R, V_scale, kBT)
            x_rms, z_rms, kurtosis_x = np.sqrt(x2), np.sqrt(z2), x4 / x2**2 - 3.0
            pdf_x_m = _project_onto_x(x_m, ρ, n_ρ)
            pdf_x_gauss_m = np.exp(-0.5 * (x_m / x_rms)**2) / (np.sqrt(2.0 * π) * x_rms)
            # p(z) e^{V(z)} varies slowly between the points z_j, p(z) itself may be narrower than the plot grid
            V_axis = V_scale * (self._mean_intensity(rho_eq, z, R) - lowest) / kBT
            pdf_z_m = np.interp(z_m, z, p_z * np.exp(np.minimum(V_axis, 700.0))) * np.exp(-np.maximum(V_z_kT, 0.0))
            pdf_z_m[(z_m < z[0]) | (z_m > z[-1])] = 0.0
            k_eff_x = kBT / x2
            fc_x_Hz, fc_z_Hz = k_eff_x / (2.0 * π * gamma0), kBT / z2 / (2.0 * π * gamma0)
            if rho_eq == 0.0:
                kx = float(self.stiffness((0.0, 0.0, z_eq), particle)[0, 0])
                kz, krz, kr = self.quartic_coefficients(particle, z_eq)
            push = self.scattering_force_estimate(particle, (rho_eq, 0.0, z_eq))
            line = np.linspace(z_eq, wall_up[0], 61)
            restoring = np.gradient(V_scale * self._mean_intensity(rho_eq, line, R), line).max()
            ratio = float(push / restoring)
            if ratio > 0.1:
                warnings.warn(
                    f'the force of DarkFocusTweezer leaves out radiation pressure, and here it matters: on this sphere '
                    f'(radius {R / nm:.0f} nm) it is about {ratio:.1f} of the largest force that pulls it back along the '
                    'beam. The real sphere rests further along +z, behind lower walls, or is pushed out. Use a smaller '
                    'sphere, or a force from generalised Lorenz-Mie theory',
                    LevisimWarning, stacklevel=user_stacklevel(),
                )

        f_Hz = np.geomspace(float(f_min_Hz), float(f_max_Hz), int(num_freq))
        Sxx = D_th / ((π ** 2) * (f_Hz ** 2 + fc_x_Hz ** 2)) + float(detection_floor)
        Szz = D_th / ((π ** 2) * (f_Hz ** 2 + fc_z_Hz ** 2)) + float(detection_floor)
        Sbg = np.full_like(f_Hz, float(detection_floor))

        if trapped:
            status = 'TRAPPED IN DARK FOCUS'
        elif alpha >= 0:
            status = 'UNSTABLE (n_p >= n_m, ATTRACTIVE)'
        elif self.gauss_weight < 0.08:
            status = 'TRAP LOST (PURE LG BRIGHT CORE)'
        elif pocket is not None or self._is_closed(bottle):
            status = 'WEAK BARRIER (< 3 kBT)'
        elif self._is_closed(self._deepest_pocket(0.0)):                 # the light would enclose a small sphere
            status = 'NO WALL (SPHERE TOO LARGE FOR THE BOTTLE)'
        elif np.cos(self.θ) > -np.sqrt(0.5):                             # more than 45° away from π
            status = 'DARK CORE OPEN (PHASE DETUNED)'
        else:
            status = 'DARK CORE OPEN (MODES UNBALANCED)'

        return {
            'f_Hz': f_Hz,
            'Sxx': Sxx,
            'Szz': Szz,
            'Sbg': Sbg,
            'x_m': x_m,
            'z_m': z_m,
            'I_x_norm': self.normalized_intensity(np.abs(x_m), z_eq),
            'I_z_norm': self.normalized_intensity(rho_eq, z_m),
            'V_x_kT': V_x_kT,
            'V_z_kT': V_z_kT,
            'pdf_x_m': pdf_x_m,
            'pdf_x_gauss_m': pdf_x_gauss_m,
            'pdf_z_m': pdf_z_m,
            'trapped': trapped,
            'status': status,
            'm_ratio': m,
            'alpha_cm': float(alpha),
            'w0': float(self.w0),
            'zR': float(self.zR),
            'bottle_width': float(self.bottle_width),
            'bottle_height': float(self.bottle_height),
            'dark_core_ratio': float(self.normalized_intensity(rho_eq, z_eq)),
            'mean_intensity_ratio': lowest,
            'rho_eq_m': rho_eq,
            'z_eq_m': z_eq,
            'barrier_2d_kT': float(trap_depth_kT),
            'barrier_rho_kT': float(V_scale * (wall_out - lowest) / kBT),
            'barrier_z_kT': float(V_scale * (lower[1] - lowest) / kBT),
            'trap_depth_kT': float(trap_depth_kT),
            'fc_x_Hz': float(fc_x_Hz),
            'fc_z_Hz': float(fc_z_Hz),
            'x_rms': float(x_rms),
            'z_rms': float(z_rms),
            'kurtosis_x': float(kurtosis_x),
            'kx_N_m': kx,
            'kz_N_m': kz,
            'krz_N_m3': krz,
            'kr_N_m3': kr,
            'k_eff_x_N_m': float(k_eff_x),
            'gamma_Ns_m': float(gamma0),
            'D_m2_s': float(D_th),
            'rho_bar_m': float(rho_bar_m),
            'z_bar_m': float(abs(lower[0] - z_eq)),
            'scattering_force_N': push,
            'scattering_ratio': ratio,
        }

    @classmethod
    def almeida2023_preset(cls):
        """
        Returns ``(DarkFocusTweezer, Bead)`` for the sphere and the beam of Almeida et al.,
        Phys. Rev. Lett. 131, 163601 (2023): 780 nm at NA = 0.46, a 575 nm (radius)
        SiO2 sphere (``n_p = 1.45``) in clove oil (``n_m = 1.53``).

        The paper gives neither the power at the dark focus nor the viscosity of the oil: 18 mW here
        and the 1.55 mPa·s of :meth:`analyze` are levisim's choices, so the corner frequencies are no
        prediction of the measured 13.4 ± 0.7 Hz. Radiation pressure on this sphere is about 0.7 of the
        largest restoring force, so :meth:`analyze` warns.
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
