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

        # Focal length of focussing lens [m] (default integer + 0.75 λ -> positive real amplitude)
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
            f'\n        Σ = {self.Σ / (Volt / μm):.3e} V/m'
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

    def _resolve_polarisability(self, α=None, particle=None):
        """
        Resolve effective complex polarisability α_eff [Fm²] along the beam polarisation (lab x)
        from an explicit α, a Bead/Particle (evaluated at this optics' vacuum wavelength λ in the
        surrounding medium permittivity ε_m = n² / μ_r with medium radiative reaction
        k³ / (6π ε0 ε_m)), or a default Bead at this optics' wavelength.
        """
        if α is not None and particle is not None:
            raise ValueError('Pass either α or particle, not both')
        if α is not None:
            return α
        if particle is None:
            from levisim.physics.bead import Bead
            particle = Bead(λ=self.λ)
        ε_m = self.εr
        if (
            np.isclose(ε_m, 1.0, rtol=0.0, atol=1e-15)
            and np.isclose(self.n, 1.0, rtol=0.0, atol=1e-15)
            and hasattr(particle, 'effective_polarisability_along')
        ):
            return particle.effective_polarisability_along(np.array([1.0, 0.0, 0.0]), self.k)
        rr_factor = self.k**3 / (6 * π * ε0 * ε_m)
        α_lab = None
        if not np.isclose(ε_m, 1.0, rtol=0.0, atol=1e-15):
            ε_p = None
            if hasattr(particle, 'material') and particle.material is not None:
                if float(self.λ) == getattr(particle, 'λ', None) and hasattr(particle, 'εr'):
                    ε_p = particle.εr
                else:
                    ε_p = particle.material.εr(float(self.λ))
            elif hasattr(particle, 'εr'):
                ε_p = particle.εr
            if ε_p is not None and hasattr(particle, 'V'):
                if hasattr(particle, 'depolarisation_factors') and hasattr(particle, 'to_lab_frame'):
                    from levisim.physics.shapes import ellipsoid_polarisability
                    α_body = ε_m * ellipsoid_polarisability(particle.V, ε_p / ε_m, particle.depolarisation_factors)
                    α_lab = np.asarray(particle.to_lab_frame(α_body))
                else:
                    ε_p_arr = np.asarray(ε_p)
                    if ε_p_arr.ndim == 0:
                        α_med = 3 * particle.V * ε0 * ε_m * (ε_p - ε_m) / (ε_p + 2 * ε_m)
                        return complex(α_med / (1 - 1j * rr_factor * α_med))
                    ε_rel = ε_p_arr / ε_m
                    I3 = np.eye(3)
                    α_body = 3 * particle.V * ε0 * ε_m * ((ε_rel - I3) @ np.linalg.inv(ε_rel + 2 * I3))
                    α_lab = np.asarray(particle.to_lab_frame(α_body)) if hasattr(particle, 'to_lab_frame') else α_body
        if α_lab is None and hasattr(particle, 'lab_polarisability_tensor'):
            α_lab = np.asarray(particle.lab_polarisability_tensor(self.λ, radiation_reaction=False))
        if α_lab is not None:
            α_eff_lab = α_lab @ np.linalg.inv(np.eye(3) - 1j * rr_factor * α_lab)
            return complex(α_eff_lab[0, 0])
        α0 = particle.α
        return α0 / (1 - 1j * rr_factor * α0)

    def F_gradient(self, I, *varargs, α=None, particle=None):
        """
        Gradient force due to intensity of the focussed electric field on a nanosphere
        with a given effective polarisability `α` (or `particle`, defaulting to `Bead(λ=self.λ)`).
        Optional positional `*varargs` (grid spacings or coordinate arrays) are forwarded to
        `np.gradient(I, *varargs)` (default spacing 1.0 if omitted).
        [N]
        """
        Re_α = np.real(self._resolve_polarisability(α=α, particle=particle))
        grad_I = np.gradient(I, *varargs)
        factor = Re_α / (2 * self.Y_admittance)
        if isinstance(grad_I, list):
            return [factor * g for g in grad_I]
        return factor * grad_I

    def F_scattering(self, S, α=None, particle=None):
        """
        Scattering (extinction / radiation-pressure) force of the focussed electric field on a
        dipole with effective polarisability `α` (or `particle`, defaulting to `Bead(λ=self.λ)`),
        in a medium of refractive index n and relative permittivity ε_r = n² / μ_r:
        σ_ext = k Im(α_eff) / (ε0 ε_r), F = (n σ_ext / c) S.
        If a real static polarisability `α` is passed, medium radiation reaction is applied to obtain
        α_eff = α / (1 - i k³ α / (6π ε0 ε_r)).
        [N]
        """
        α_val = self._resolve_polarisability(α=α, particle=particle)
        if not np.iscomplexobj(α_val):
            α_val = α_val / (1 - 1j * (self.k**3 / (6 * π * ε0 * self.εr)) * α_val)
        Im_α = np.imag(α_val)
        σ_ext = self.k * Im_α / (ε0 * self.εr)
        return (self.n * σ_ext / c) * S
