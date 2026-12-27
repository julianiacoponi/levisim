"""
The Richards-Wolf focal field of a strongly focussed Gaussian beam (FocussingOptics)

References:

- B. Richards & E. Wolf, *Proc. R. Soc. A* **253**, 358–379 (1959) (vectorial diffraction).
- L. Novotny & B. Hecht, *Principles of Nano-Optics*, 2nd ed. (Cambridge Univ. Press, 2012),
  Ch. 3 §3.5–3.6 (focusing & focal fields) and Ch. 14 §14.4–14.5 (optical dipole forces &
  optical tweezers).
- P. C. Chaumet & M. Nieto-Vesperinas, *Opt. Lett.* **25**, 1065 (2000);
  S. Albaladejo et al., *Phys. Rev. Lett.* **102**, 113602 (2009) (radiative reaction & dipole forces).
"""

from functools import cached_property, lru_cache

import numpy as np
from scipy.special import jv as Jn

from levisim.core.constants import c, ε0, μ0, π
from levisim.core.units import (
    THz,
    Volt,
    degrees,
    mm,
    mW,
    nm,
    μm,
)
from levisim.physics.material import _as_tensor
from levisim.physics.particle import _radiation_reaction

__all__ = ['FocussingOptics']


@lru_cache(maxsize=16)
def _leggauss_cached(n: int):
    """Cached Gauss-Legendre nodes and weights on [-1, 1]."""
    return np.polynomial.legendre.leggauss(n)


class FocussingOptics:
    """
    Defines the optics for an incoming Gaussian into a strongly focussed spot

    Follows Novotny & Hecht (Principles of Nano-Optics, §3.6): the beam propagates along +z and is
    linearly polarised along x at the focus. Note that `Tweezer` is polarised along y by default,
    so comparing the two requires swapping x and y.

    Richards-Wolf diffraction integrals ``I00``, ``I01``, ``I02`` are evaluated with vectorized
    Gauss-Legendre quadrature (``np.polynomial.legendre.leggauss``) over arbitrary scalar or
    array coordinate inputs.
    """

    _ALLOWED_KWARGS = frozenset({
        'Power', 'λ', 'w0', 'focal_length', 'NA', 'n', 'μr', 'n_quad',
    })

    def __init__(
        self,
        **kwargs,
    ) -> None:
        """
        Initialises a FocussingOptics instance
        """
        unknown = set(kwargs) - self._ALLOWED_KWARGS
        if unknown:
            raise TypeError(f'FocussingOptics() got unexpected keyword argument(s): {sorted(unknown)}')

        # Incoming laser power [W]
        self.Power = float(kwargs.get('Power', 500*mW))

        # Incoming laser wavelength [m]
        self.λ = float(kwargs.get('λ', 1064*nm))

        # Incoming Gaussian beam waist [m]
        self.w0 = float(kwargs.get('w0', 5*mm))

        # Focal length of focussing lens [m] (default an integer + 0.75 wavelengths in vacuum: with n = 1
        # the amplitude Σ is real and positive, in air its phase is 0.40 π)
        self.focal_length = float(kwargs.get('focal_length', 2935.75 * self.λ))

        # Numerical aperture of focussing lens [·]
        self.NA = float(kwargs.get('NA', 0.77))

        # Refractive index of surrounding medium [·] (default air at atmospheric pressure)
        self.n = float(kwargs.get('n', 1.000273))

        # Relative (magnetic) permeability of surrounding medium [·]
        self.μr = float(kwargs.get('μr', 1))

        # Base Gauss-Legendre quadrature order for Richards-Wolf integrals
        self.n_quad = int(kwargs.get('n_quad', 64))

    def __setattr__(self, name, value):
        super().__setattr__(name, value)
        if not isinstance(getattr(type(self), name, None), cached_property):
            for cls in type(self).__mro__:
                for attr, descriptor in cls.__dict__.items():
                    if isinstance(descriptor, cached_property):
                        self.__dict__.pop(attr, None)

    ################################################################################################
    # INFORMATION PRINTING FUNCTIONS
    # ----------------------------------------------------------------------------------------------
    @property
    def info(self):
        """
        Prints information on the FocussingOptics instance
        """
        print(self.info_str)

    @property
    def info_str(self):
        """
        String describing the FocussingOptics instance
        """
        return (
            f'FocussingOptics(id={id(self)}'
            f'\n    INCOMING GAUSSIAN LASER BEAM'
            f'\n    Defined'
            f'\n        Power = {self.Power / mW:.1f} mW'
            f'\n        λ = {self.λ / nm:.1f} nm'
            f'\n        w0 = {self.w0 / mm:.3f} mm'
            f'\n'
            f'\n    Derived'
            f'\n        k = {self.k:.5e} 2π·m⁻¹'
            f'\n        ω/2π = {self.ω / THz:.3f} THz'
            f'\n        T = {self.T:.5e} s'
            f'\n        E0 = {self.E0:.5e} V/m'
            f'\n        I0 = {self.I0:.5e} W/m²'
            f'\n'
            f'\n    FOCUSSING LENS'
            f'\n    Defined'
            f'\n        focal length, f = {self.focal_length / self.λ:.2f} λ = {self.focal_length / mm:.4f} mm'
            f'\n        NA = {self.NA:.2f}'
            f'\n'
            f'\n    SURROUNDING MEDIUM'
            f'\n    Defined'
            f'\n        n = {self.n:.6f}'
            f'\n        μr = {self.μr:.3f}'
            f'\n'
            f'\n    Derived'
            f'\n        εr = {self.εr:.6f}'
            f'\n        impedance, Z = {self.Z_impedance:.3f} Ω'
            f'\n        admittance, Y = {self.Y_admittance:.3f} Ω⁻¹'
            f'\n'
            f'\n    COMBINED'
            f'\n        θ_max = sin⁻¹(NA/n) = {self.θ_max / degrees:.2f}°'
            f'\n        aperture radius, a = f sin(θ_max) = {self.aperture_radius / mm:.3f} mm'
            f'\n        filling factor, f0 = w0/a = {self.f0:.3f}'
            f'\n        Fresnel number, F = a²/(f·λ/n) = {self.Fresnel_number:.3f}'
            f'\n        Σ = {self.Σ / (Volt / μm):.3e} V/μm'
            f'\n        Σ / Z_imp = {self.Σ / self.Z_impedance:.3e} A/m'
            f'\n)'
        )

    ################################################################################################
    # DERIVED PROPERTIES
    # ----------------------------------------------------------------------------------------------
    @cached_property
    def k(self):
        """
        Angular wavenumber of the laser light in the surrounding medium, 2π n / λ
        [2π/m]
        """
        return 2*π * self.n / self.λ

    @cached_property
    def ω(self):
        """
        Angular frequency of the incoming laser light
        [2π·Hz]
        """
        return 2*π * c / self.λ

    @cached_property
    def T(self):
        """
        Period of the incoming laser light waves
        [s]
        """
        return 2*π / self.ω

    @cached_property
    def E0(self):
        """
        Peak electric field value of incoming Gaussian laser beam in the surrounding medium
        [V/m]
        """
        return np.sqrt(4 * self.Power / (π * self.w0**2 * self.Y_admittance))

    @cached_property
    def I0(self):
        """
        Peak electric field intensity of incoming Gaussian laser beam
        [W/m²]
        """
        return 2 * self.Power / (π * self.w0**2)

    @cached_property
    def εr(self):
        """
        Relative permittivity of the surrounding medium
        [·]
        """
        return self.n**2 / self.μr

    @cached_property
    def Z_impedance(self):
        """
        Impedance of the surrounding medium
        [Ω]
        """
        return np.sqrt((μ0 * self.μr) / (ε0 * self.εr))

    @cached_property
    def Y_admittance(self):
        """
        Admittance of the surrounding medium
        [Ω⁻¹]
        """
        return 1 / self.Z_impedance

    @cached_property
    def θ_max(self):
        """
        Maximum angle of incoming light ray that will be focussed by the focussing lens
        [rad]
        """
        return np.arcsin(self.NA / self.n)

    @cached_property
    def aperture_radius(self):
        """
        Aperture radius of the focussing lens
        [m]
        """
        return self.focal_length * np.sin(self.θ_max)

    @cached_property
    def f0(self):
        """
        Filling factor of the focussing lens
        [·]
        """
        return self.w0 / self.aperture_radius

    @cached_property
    def Fresnel_number(self):
        """
        Fresnel number of focussing lens in the surrounding medium, a² / (f · λ/n)
        [·]
        """
        return self.aperture_radius**2 / (self.focal_length * (self.λ / self.n))

    @cached_property
    def Σ(self):
        """
        Scaling factor in front of the focussed EM fields
        [complex V/m]
        """
        return (
            -(1j * self.k * self.focal_length / 2)
            * self.E0
            * np.exp(-1j * self.k * self.focal_length)
        )

    def _build_quad_table(self, n_quad: int):
        """Precompute θ nodes, sin θ, cos θ, and the three Richards-Wolf angular weights."""
        u, w = _leggauss_cached(n_quad)
        half = 0.5 * self.θ_max
        θ = half * (u + 1.0)
        sin_θ = np.sin(θ)
        cos_θ = np.cos(θ)
        base = half * w * self._fw(θ) * np.sqrt(cos_θ)
        w0 = base * sin_θ * (1.0 + cos_θ)
        w1 = base * sin_θ**2
        w2 = base * sin_θ * (1.0 - cos_θ)
        return sin_θ, cos_θ, (w0, w1, w2)

    @cached_property
    def _quad_table(self):
        """Cached default-order Gauss-Legendre quadrature table over [0, θ_max]."""
        return self._build_quad_table(self.n_quad)

    def _quad_table_for(self, ρ_arr: np.ndarray, z_arr: np.ndarray):
        """Pick cached default table or adapt order for far-field oscillatory coordinates."""
        if ρ_arr.size == 0:
            return self._quad_table
        max_phase = max(
            float(np.max(np.abs(ρ_arr))) * self.k * np.sin(self.θ_max),
            float(np.max(np.abs(z_arr))) * self.k * (1.0 - np.cos(self.θ_max)),
        )
        needed = max(self.n_quad, int(np.ceil(2.0 * max_phase)) + 32)
        if needed <= self.n_quad:
            return self._quad_table
        return self._build_quad_table(needed)

    def _fw(self, θ):
        """
        Apodisation function (equivalent to a pupil filter), Novotny & Hecht Eq. 3.52:
        f_w(θ) = exp(-sin²θ / (f0² sin²θ_max))
        [·]
        """
        return np.exp(-(1 / self.f0**2) * np.sin(θ)**2 / np.sin(self.θ_max)**2)

    fw = _fw

    # ----------------------------------------------------------------------------------------------
    # BESSEL INTEGRALS
    # ----------------------------------------------------------------------------------------------
    def _I0n_integrand(self, n, ρ, z, θ):
        """
        Integrand of the I0n integrals
        [·]
        """
        n_arr = np.asarray(n)
        if n_arr.ndim == 0:
            ni = int(n_arr)
            trig = (
                np.sin(θ) * (1 + np.cos(θ)),
                np.sin(θ)**2,
                np.sin(θ) * (1 - np.cos(θ)),
            )[ni]
            return Jn(ni, self.k * ρ * np.sin(θ)) * self._fw(θ) * np.sqrt(np.cos(θ)) * np.exp(1j * self.k * z * np.cos(θ)) * trig
        # Broadcast over array of orders n
        n_b, ρ_b, z_b, θ_b = np.broadcast_arrays(n_arr, ρ, z, θ)
        sin_θ, cos_θ = np.sin(θ_b), np.cos(θ_b)
        trig = np.where(n_b == 0, sin_θ * (1 + cos_θ), np.where(n_b == 1, sin_θ**2, sin_θ * (1 - cos_θ)))
        return Jn(n_b, self.k * ρ_b * sin_θ) * self._fw(θ_b) * np.sqrt(cos_θ) * np.exp(1j * self.k * z_b * cos_θ) * trig

    I0n_integrand = _I0n_integrand

    def _eval_I0n(self, orders, ρ, z):
        """Evaluate one or more of (I00, I01, I02) via vectorized Gauss-Legendre quadrature."""
        scalar = (np.ndim(ρ) == 0) and (np.ndim(z) == 0)
        ρ_arr, z_arr = np.broadcast_arrays(np.asarray(ρ, dtype=float), np.asarray(z, dtype=float))
        sin_θ, cos_θ, weights = self._quad_table_for(ρ_arr, z_arr)
        phase = np.exp(1j * self.k * z_arr[..., None] * cos_θ)
        kr_sin = self.k * ρ_arr[..., None] * sin_θ
        results = []
        for n in orders:
            val = (Jn(n, kr_sin) * phase) @ weights[n]
            results.append(complex(val) if scalar else val)
        return results

    def _I00(self, ρ, z):
        """Integral for Gaussian (0,0) mode with J0 Bessel function [·]"""
        return self._eval_I0n((0,), ρ, z)[0]

    def _I01(self, ρ, z):
        """Integral for Gaussian (0,0) mode with J1 Bessel function [·]"""
        return self._eval_I0n((1,), ρ, z)[0]

    def _I02(self, ρ, z):
        """Integral for Gaussian (0,0) mode with J2 Bessel function [·]"""
        return self._eval_I0n((2,), ρ, z)[0]

    I00 = _I00
    I01 = _I01
    I02 = _I02

    # ----------------------------------------------------------------------------------------------
    # FOCUSSED ELECTRIC FIELD
    # ----------------------------------------------------------------------------------------------
    def _IE_00(self, component, x, y, z):
        """
        Given component of Gaussian (0,0) mode's focussing integrals for the electric field
        [complex]
        """
        scalar = (np.ndim(x) == 0) and (np.ndim(y) == 0) and (np.ndim(z) == 0)
        x_a, y_a, z_a = np.broadcast_arrays(
            np.asarray(x, dtype=float),
            np.asarray(y, dtype=float),
            np.asarray(z, dtype=float),
        )
        ρ = np.hypot(x_a, y_a)
        φ = np.arctan2(y_a, x_a)
        if component == 'x':
            I00, I02 = self._eval_I0n((0, 2), ρ, z_a)
            cos2φ = np.where((x_a == y_a) & (x_a != 0.0), 0.0, np.cos(2.0 * φ))
            out = I00 + I02 * cos2φ
        elif component == 'y':
            I02, = self._eval_I0n((2,), ρ, z_a)
            out = np.where(x_a == 0.0, 0.0 + 0.0j, I02 * np.sin(2.0 * φ))
        elif component == 'z':
            I01, = self._eval_I0n((1,), ρ, z_a)
            out = np.where(x_a == 0.0, 0.0 + 0.0j, -2j * I01 * np.cos(φ))
        else:
            raise ValueError(f"Unknown field component {component!r}; expected 'x', 'y', or 'z'")
        return complex(out) if scalar else out

    IE_00 = _IE_00

    def _E0_focus(self, component, x, y, z):
        """Given component of focussed electric field's complex amplitude vector [complex V/m]"""
        return self.Σ * self._IE_00(component, x, y, z)

    E0_focus = _E0_focus

    def _E0_components(self, x, y, z):
        """All three (E0x, E0y, E0z) computed from one shared (I00, I01, I02) quadrature pass."""
        scalar = (np.ndim(x) == 0) and (np.ndim(y) == 0) and (np.ndim(z) == 0)
        x_a, y_a, z_a = np.broadcast_arrays(
            np.asarray(x, dtype=float),
            np.asarray(y, dtype=float),
            np.asarray(z, dtype=float),
        )
        ρ = np.hypot(x_a, y_a)
        φ = np.arctan2(y_a, x_a)
        I00, I01, I02 = self._eval_I0n((0, 1, 2), ρ, z_a)
        cos2φ = np.where((x_a == y_a) & (x_a != 0.0), 0.0, np.cos(2.0 * φ))
        Ex = self.Σ * (I00 + I02 * cos2φ)
        Ey = self.Σ * np.where(x_a == 0.0, 0.0 + 0.0j, I02 * np.sin(2.0 * φ))
        Ez = self.Σ * np.where(x_a == 0.0, 0.0 + 0.0j, -2j * I01 * np.cos(φ))
        if scalar:
            return complex(Ex), complex(Ey), complex(Ez)
        return Ex, Ey, Ez

    def _E0_gradient(self, x, y, z):
        """
        The gradient ∂E0_j/∂r_i of the focussed electric field's complex amplitude vector, from the
        derivatives of the integrands of I00, I01 and I02: along the axis a factor ik cosθ, across it
        J_n(qρ) at azimuth nφ turns into J_{n±1}(qρ) at (n±1)φ, with q = k sinθ. Returns shape
        ``(*broadcast_shape, 3, 3)`` with the direction i of the derivative first.
        [complex V/m²]
        """
        x, y, z = np.broadcast_arrays(*(np.asarray(_, dtype=float) for _ in (x, y, z)))
        ρ, φ = np.hypot(x, y), np.arctan2(y, x)
        sin_θ, cos_θ, (w0, w1, w2) = self._quad_table_for(ρ, z)
        q, kz = self.k * sin_θ, self.k * cos_θ
        J0, J1, J2, J3 = (Jn(n, ρ[..., None] * q) * np.exp(1j * z[..., None] * kz) for n in range(4))
        x0, x2, y2 = J1 @ (w0*q), J1 @ (w2*q) / 2, J3 @ (w2*q) / 2
        z0, z2 = J0 @ (w1*q), J2 @ (w1*q)
        return self.Σ * np.stack([
            np.stack([(x2 - x0) * np.cos(φ) - y2 * np.cos(3*φ),
                      x2 * np.sin(φ) - y2 * np.sin(3*φ),
                      -1j * (z0 - z2 * np.cos(2*φ))], axis=-1),
            np.stack([-(x2 + x0) * np.sin(φ) - y2 * np.sin(3*φ),
                      x2 * np.cos(φ) + y2 * np.cos(3*φ),
                      1j * z2 * np.sin(2*φ)], axis=-1),
            np.stack([1j * (J0 @ (w0*kz) + J2 @ (w2*kz) * np.cos(2*φ)),
                      1j * (J2 @ (w2*kz)) * np.sin(2*φ),
                      2 * (J1 @ (w1*kz)) * np.cos(φ)], axis=-1),
        ], axis=-2)

    def _Ex_focus(self, x, y, z, t):
        """Focussed electric field vector's x-component [V/m]"""
        return np.real(self._E0_focus('x', x, y, z) * np.exp(-1j * self.ω * t))

    def _Ey_focus(self, x, y, z, t):
        """Focussed electric field vector's y-component [V/m]"""
        return np.real(self._E0_focus('y', x, y, z) * np.exp(-1j * self.ω * t))

    def _Ez_focus(self, x, y, z, t):
        """Focussed electric field vector's z-component [V/m]"""
        return np.real(self._E0_focus('z', x, y, z) * np.exp(-1j * self.ω * t))

    Ex_focus = _Ex_focus
    Ey_focus = _Ey_focus
    Ez_focus = _Ez_focus

    def _magnitude_E_focus(self, x, y, z, t):
        """Magnitude of the focussed electric field vector [V/m]"""
        Ex0, Ey0, Ez0 = self._E0_components(x, y, z)
        phase = np.exp(-1j * self.ω * t)
        Ex, Ey, Ez = np.real(Ex0 * phase), np.real(Ey0 * phase), np.real(Ez0 * phase)
        return np.sqrt(Ex**2 + Ey**2 + Ez**2)

    magnitude_E_focus = _magnitude_E_focus

    def _E_focus(self, component, x, y, z, t):
        """Given component of the focussed electric field vector [V/m]"""
        if component == 'x':
            return self._Ex_focus(x, y, z, t)
        if component == 'y':
            return self._Ey_focus(x, y, z, t)
        if component == 'z':
            return self._Ez_focus(x, y, z, t)
        if component == 'magnitude':
            return self._magnitude_E_focus(x, y, z, t)
        raise ValueError(f"Unknown field component {component!r}; expected 'x', 'y', 'z', or 'magnitude'")

    E_focus = _E_focus

    def _I_focus(self, x, y, z, t=0.0):
        """Time-averaged intensity of the focussed electric field, ½ (n/μr) ε0 c ``|E0|²`` [W/m²]"""
        Ex0, Ey0, Ez0 = self._E0_components(x, y, z)
        E0_sq = np.abs(Ex0)**2 + np.abs(Ey0)**2 + np.abs(Ez0)**2
        return 0.5 * self.Y_admittance * E0_sq

    I_focus = _I_focus

    # ----------------------------------------------------------------------------------------------
    # FOCUSSED MAGNETISING FIELD
    # ----------------------------------------------------------------------------------------------
    def _IH_00(self, component, x, y, z):
        """Given component of Gaussian (0,0) mode's focussing integrals for the magnetising field [complex]"""
        scalar = (np.ndim(x) == 0) and (np.ndim(y) == 0) and (np.ndim(z) == 0)
        x_a, y_a, z_a = np.broadcast_arrays(
            np.asarray(x, dtype=float),
            np.asarray(y, dtype=float),
            np.asarray(z, dtype=float),
        )
        ρ = np.hypot(x_a, y_a)
        φ = np.arctan2(y_a, x_a)
        if component == 'x':
            I02, = self._eval_I0n((2,), ρ, z_a)
            out = I02 * np.sin(2.0 * φ)
        elif component == 'y':
            I00, I02 = self._eval_I0n((0, 2), ρ, z_a)
            out = I00 - I02 * np.cos(2.0 * φ)
        elif component == 'z':
            I01, = self._eval_I0n((1,), ρ, z_a)
            out = -2j * I01 * np.sin(φ)
        else:
            raise ValueError(f"Unknown field component {component!r}; expected 'x', 'y', or 'z'")
        return complex(out) if scalar else out

    def _H0_focus(self, component, x, y, z):
        """Given component of focussed magnetising field's complex amplitude vector [complex A/m]"""
        return (self.Σ / self.Z_impedance) * self._IH_00(component, x, y, z)

    H0_focus = _H0_focus

    def _H0_components(self, x, y, z):
        """All three (H0x, H0y, H0z) computed from one shared (I00, I01, I02) quadrature pass."""
        scalar = (np.ndim(x) == 0) and (np.ndim(y) == 0) and (np.ndim(z) == 0)
        x_a, y_a, z_a = np.broadcast_arrays(
            np.asarray(x, dtype=float),
            np.asarray(y, dtype=float),
            np.asarray(z, dtype=float),
        )
        ρ = np.hypot(x_a, y_a)
        φ = np.arctan2(y_a, x_a)
        I00, I01, I02 = self._eval_I0n((0, 1, 2), ρ, z_a)
        scale = self.Σ / self.Z_impedance
        Hx = scale * (I02 * np.sin(2.0 * φ))
        Hy = scale * (I00 - I02 * np.cos(2.0 * φ))
        Hz = scale * (-2j * I01 * np.sin(φ))
        if scalar:
            return complex(Hx), complex(Hy), complex(Hz)
        return Hx, Hy, Hz

    def _Hx_focus(self, x, y, z, t):
        """Focussed magnetising field vector's x-component [A/m]"""
        return np.real(self._H0_focus('x', x, y, z) * np.exp(-1j * self.ω * t))

    def _Hy_focus(self, x, y, z, t):
        """Focussed magnetising field vector's y-component [A/m]"""
        return np.real(self._H0_focus('y', x, y, z) * np.exp(-1j * self.ω * t))

    def _Hz_focus(self, x, y, z, t):
        """Focussed magnetising field vector's z-component [A/m]"""
        return np.real(self._H0_focus('z', x, y, z) * np.exp(-1j * self.ω * t))

    Hx_focus = _Hx_focus
    Hy_focus = _Hy_focus
    Hz_focus = _Hz_focus

    def _magnitude_H_focus(self, x, y, z, t):
        """Magnitude of the focussed magnetising field vector [A/m]"""
        Hx0, Hy0, Hz0 = self._H0_components(x, y, z)
        phase = np.exp(-1j * self.ω * t)
        Hx, Hy, Hz = np.real(Hx0 * phase), np.real(Hy0 * phase), np.real(Hz0 * phase)
        return np.sqrt(Hx**2 + Hy**2 + Hz**2)

    magnitude_H_focus = _magnitude_H_focus

    def _H_focus(self, component, x, y, z, t):
        """Given component of the focussed magnetising field vector [A/m]"""
        if component == 'x':
            return self._Hx_focus(x, y, z, t)
        if component == 'y':
            return self._Hy_focus(x, y, z, t)
        if component == 'z':
            return self._Hz_focus(x, y, z, t)
        if component == 'magnitude':
            return self._magnitude_H_focus(x, y, z, t)
        raise ValueError(f"Unknown field component {component!r}; expected 'x', 'y', 'z', or 'magnitude'")

    H_focus = _H_focus

    # ----------------------------------------------------------------------------------------------
    # FOCUSSED (TIME-AVERAGED) POYNTING VECTOR
    # ----------------------------------------------------------------------------------------------
    def _S_focus(self, x, y, z, t=0.0):
        """
        The (time-averaged) Poynting vector of the focussed EM fields [W/m²].
        Returns shape ``(3,)`` for scalar inputs or ``(*broadcast_shape, 3)`` for array inputs.
        """
        x_a, y_a, z_a = np.broadcast_arrays(
            np.asarray(x, dtype=float),
            np.asarray(y, dtype=float),
            np.asarray(z, dtype=float),
        )
        ρ = np.hypot(x_a, y_a)
        φ = np.arctan2(y_a, x_a)
        I00, I01, I02 = self._eval_I0n((0, 1, 2), ρ, z_a)
        cos2φ = np.where((x_a == y_a) & (x_a != 0.0), 0.0, np.cos(2.0 * φ))
        sin2φ = np.sin(2.0 * φ)
        E_vec = self.Σ * np.stack([
            I00 + I02 * cos2φ,
            np.where(x_a == 0.0, 0.0 + 0.0j, I02 * sin2φ),
            np.where(x_a == 0.0, 0.0 + 0.0j, -2j * I01 * np.cos(φ)),
        ], axis=-1)
        H_vec = (self.Σ / self.Z_impedance) * np.stack([
            I02 * sin2φ,
            I00 - I02 * np.cos(2.0 * φ),
            -2j * I01 * np.sin(φ),
        ], axis=-1)
        return 0.5 * np.real(np.cross(E_vec, np.conjugate(H_vec), axis=-1))

    S_focus = _S_focus

    def effective_polarisability_tensor(self, particle=None):
        """
        Lab-frame effective polarisability α_eff of a particle (default `Bead(λ=self.λ)`) at this
        optics' vacuum wavelength λ in the surrounding medium ε_m = n²/μ_r: its
        `medium_polarisability_tensor` α in the current orientation, with the radiation reaction of
        the medium, α_eff = α (𝟙 - i k³/(6πε0 ε_m) α)⁻¹, k = 2πn/λ. An object that is not a levisim
        `Particle` needs `α`, its scalar polarisability in this medium.
        [complex Fm²]
        """
        if particle is None:
            from levisim.physics.bead import Bead
            particle = Bead(λ=self.λ)
        if hasattr(particle, 'medium_polarisability_tensor'):
            α = particle.to_lab_frame(particle.medium_polarisability_tensor(self.εr, self.λ))
        else:
            α = particle.α * np.eye(3)
        return _radiation_reaction(α, self.k, self.εr)

    def _resolve_polarisability(self, α=None, particle=None):
        """
        The polarisability along the beam polarisation (lab x) [Fm²]: an explicit α as given, or the
        xx element of `effective_polarisability_tensor` of a particle (default `Bead(λ=self.λ)`)
        """
        if α is not None and particle is not None:
            raise ValueError('Pass either α or particle, not both')
        if α is not None:
            return α
        return complex(self.effective_polarisability_tensor(particle)[0, 0])

    def F_gradient(self, I, *varargs, α=None, particle=None):
        """
        Gradient force due to intensity of the focussed electric field on a nanosphere
        with a given effective polarisability `α` (or `particle`, defaulting to `Bead(λ=self.λ)`).
        Optional positional `*varargs` (grid spacings or coordinate arrays) are forwarded to
        `np.gradient(I, *varargs)` (default spacing 1.0 if omitted). Returns an array for an `I` of one
        dimension, else a list with one array per axis of `I`. An anisotropic particle enters
        with its polarisability along x only, which leaves out its response to the y and z components
        that the focussed field has off the axis.
        [N]
        """
        Re_α = np.real(self._resolve_polarisability(α=α, particle=particle))
        grad_I = np.gradient(I, *varargs)
        factor = Re_α / (2 * self.Y_admittance)
        if isinstance(grad_I, (list, tuple)):
            return [factor * g for g in grad_I]
        return factor * grad_I

    def F_scattering(self, x, y, z, α=None, particle=None):
        """
        Scattering force (radiation pressure) of the focussed field on a dipole at (x, y, z) with
        effective polarisability `α` (or `particle`, defaulting to `Bead(λ=self.λ)`): the part of the
        cycle-averaged dipole force ½ Re(p_j* ∂_i E_j), p = α_eff E, that is not the gradient of an
        energy ::

            F_i = ½ Im(E_j* (Im α_eff)_jl ∂_i E_l) = ½ Im(α_eff) Im(E_j* ∂_i E_j)   (scalar α_eff)

        In a plane wave this is n σ_ext S/c, with σ_ext = k Im(α_eff)/(ε0 ε_r) and ε_r = n²/μ_r. A
        focus is a sum of plane waves that push along their own directions, so on the axis the force
        is n σ_ext S_z/c times the mean cosine of the lens angle (0.84 for the default lens, NA = 0.77).

        If a real static polarisability `α` is passed, medium radiation reaction is applied to obtain
        α_eff = α / (1 - i k³ α / (6π ε0 ε_r)). Returns shape ``(*broadcast_shape, 3)``.
        [N]
        """
        if α is None:
            α = self.effective_polarisability_tensor(particle)
        elif particle is not None:
            raise ValueError('Pass either α or particle, not both')
        elif not np.iscomplexobj(α):
            α = _radiation_reaction(_as_tensor(α), self.k, self.εr)
        E = np.stack(self._E0_components(x, y, z), axis=-1)
        return 0.5 * np.imag(np.einsum('...j,jl,...il->...i', E.conj(), np.imag(_as_tensor(α)), self._E0_gradient(x, y, z)))
