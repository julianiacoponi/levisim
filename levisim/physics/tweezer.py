"""
The optical tweezer (Tweezer): a focussed, elliptical Gaussian beam

References:

- B. E. A. Saleh & M. C. Teich, *Fundamentals of Photonics*, Ch. 3; A. E. Siegman, *Lasers*
  (Univ. Science Books, 1986), Ch. 16–17 (paraxial Gaussian beams).
- L. Novotny & B. Hecht, *Principles of Nano-Optics*, 2nd ed. (Cambridge Univ. Press, 2012),
  Ch. 3 §3.2 (paraxial Gaussian beam) & Ch. 14 §14.4–14.5 (dipole approximation & optical tweezers:
  gradient & scattering forces).
- A. Ashkin, J. M. Dziedzic, J. E. Bjorkholm & S. Chu, *Opt. Lett.* **11**, 288–290 (1986);
  Y. Harada & T. Asakura, *Opt. Commun.* **124**, 529–541 (1996) (Rayleigh optical trapping).
- P. C. Chaumet & M. Nieto-Vesperinas, *Opt. Lett.* **25**, 1065 (2000);
  S. Albaladejo et al., *Phys. Rev. Lett.* **102**, 113602 (2009) (radiative reaction & forces).
- V. Jain et al., *Phys. Rev. Lett.* **116**, 243601 (2016);
  J. Piotrowski et al., *Nat. Phys.* **19**, 1009–1013 (2023) (photon-recoil heating);
  F. Tebbenjohanns, M. Frimmer & L. Novotny, *Phys. Rev. A* **100**, 043821 (2019) (its Gouy factor).
"""

import warnings

import numpy as np

from levisim.core.constants import c, kB, ħ, ε0, π
from levisim.core.units import (
    THz,
    degrees,
    mW,
    nm,
    μm,
)
from levisim.core.warnings import LevisimWarning, user_stacklevel
from levisim.physics.fields.base import ForceElement, as_position


def _has_scalar_polarisability(particle):
    """
    Whether the particle's `α` is one scalar for every polarisation (an isotropic sphere, or any
    object with a scalar `α` that does not say otherwise), so the original scalar arithmetic applies
    """
    flag = getattr(particle, 'has_scalar_polarisability', None)
    if flag is None:
        return np.ndim(particle.α) == 0
    return bool(flag)


def _scalar_polarisability(particle, λ):
    """
    Static scalar polarisability of a scalar-polarisability particle at vacuum wavelength λ,
    evaluating the material permittivity at λ when dispersive and λ differs from particle.λ
    """
    material = getattr(particle, 'material', None)
    if material is not None and material.is_dispersive and not np.isclose(λ, particle.λ, rtol=1e-12, atol=0.0):
        if hasattr(particle, '_scalar_polarisability_at'):
            return particle._scalar_polarisability_at(λ)
        α_t = particle.static_polarisability_tensor(λ)
        return α_t[0, 0] if np.ndim(α_t) == 2 else α_t
    return particle.α


class Tweezer(ForceElement):
    """
    Defines an optical tweezer: a focussed, elliptical Gaussian beam

    A Tweezer is the optical `ForceElement` of a `Trap`: `force` is the time-averaged gradient force
    (the same arithmetic as `Trap.Ftw`), `potential` the dipole energy ``-(Re α_eff/4)|E|²``, `stiffness`
    the Hessian (closed form at the focus) and `noise` the photon-recoil force noise.

    The light is polarised along the lab y axis unless `polarisation` is given. For a non-spherical or
    birefringent particle in a fixed orientation, α_eff is the projection ê*·α_eff·ê of its lab-frame
    tensor on that polarisation (`effective_polarisability`), which sets the translational trap.
    """

    is_optical = True
    is_conservative = True
    _ALLOWED_KWARGS = frozenset({
        'Power', 'λ', 'wx0', 'wy0', 'θ', 'φ', 'polarisation',
    })

    def __init__(
        self,
        **kwargs,
    ) -> None:
        """
        Initialises a Tweezer instance
        """
        unknown = set(kwargs) - self._ALLOWED_KWARGS
        if unknown:
            raise TypeError(f'Tweezer() got unexpected keyword argument(s): {sorted(unknown)}')
        ############################################################################################
        # DEFINED PROPERTIES
        # ------------------------------------------------------------------------------------------
        # Tweezer laser power
        # [W]
        # Jon says 200mW, Tania uses 485mW
        self.Power = float(kwargs.get('Power', 485*mW))

        # ------------------------------------------------------------------------------------------
        # Tweezer laser wavelength
        # [m]
        self.λ = float(kwargs.get('λ', 1064*nm))

        # ------------------------------------------------------------------------------------------
        # Tweezer beam focus waist in x-axis
        # [m]
        self.wx0 = float(kwargs.get('wx0', 0.9276*μm))

        # ------------------------------------------------------------------------------------------
        # Tweezer beam focus waist in y-axis
        # [m]
        self.wy0 = float(kwargs.get('wy0', 1.0679*μm))

        # the axial trap frequency of an elongated focus is too low by this factor (see `zR`)
        factor = np.sqrt(2) * self.wx0 * self.wy0 / np.hypot(self.wx0**2, self.wy0**2)
        if factor < 0.95:
            warnings.warn(
                f'Tweezer: one Rayleigh range π wx0 wy0/λ stands for both axes, which makes the axial trap frequency Ωz '
                f'{100 * (1 - factor):.0f} % lower than that of a paraxial beam with these waists ({self.wx0 / μm:.3g} and '
                f'{self.wy0 / μm:.3g} μm); Ωx and Ωy are not affected (see Tweezer.zR). Where the z motion matters, give '
                'Ωz by Trap(override_Ω_dict=...)', LevisimWarning, stacklevel=user_stacklevel(),
            )

        ############################################################################################
        # MULTI-TRAP PROPERTIES
        # ------------------------------------------------------------------------------------------
        # Rotation angle of polarisation direction relative to cavity axis
        # [rad]
        # i.e. y_tw angle relative to x_cav
        self.θ = float(kwargs.get('θ', 0.0*degrees))

        # ------------------------------------------------------------------------------------------
        # Tweezer phase
        # [·]
        # relevant if making two tweezers interact via a cavity
        self.φ = float(kwargs.get('φ', 0.0*degrees))

        # ------------------------------------------------------------------------------------------
        # Polarisation (Jones vector in the focal plane)
        # [·]
        # None: linear along y, levisim's default. Otherwise a complex Jones vector (Ex, Ey) or a
        # lab-frame 3-vector with no z component, normalised here; see `elliptical_polarisation`
        polarisation = kwargs.get('polarisation', None)
        self._polarisation = None if polarisation is None else self._as_jones_vector(polarisation)

    @classmethod
    def from_frequencies(
        cls,
        Ωx: float,
        Ωy: float,
        bead,
        *,
        Ωz: float | None = None,
        Power: float | None = None,
        w0: float | None = None,
        λ: float = 1064*nm,
        θ: float = 0.0*degrees,
        φ: float = 0.0*degrees,
        polarisation=None,
    ) -> 'Tweezer':
        """
        Inverse optical-tweezer constructor: build a `Tweezer` whose focus trap frequencies on
        `bead` match ``(Ωx, Ωy)`` [rad/s] (and ``Ωz`` if given).

        Supply at most one of ``Ωz``, ``Power``, or ``w0`` to fix the beam scale:
        - ``Ωz`` given: solves both ``w0 = (λ / (√2 π)) √(Ωx Ωy) / Ωz`` and ``Power`` uniquely.
        - ``w0`` given: fixes geometric mean waist ``w0 = √(wx0 wy0)`` and solves ``Power``.
        - ``Power`` given (or none of the three, defaulting to ``Power = 485 mW``): solves ``w0``.

        Emits a `LevisimWarning` if the resulting waist violates the diffraction limit (``< λ/2``) or
        if the trap depth ``U_depth / (kB · 300 K) < 10``.
        """
        Ωx, Ωy = float(Ωx), float(Ωy)
        λ = float(λ)
        if Ωx <= 0 or Ωy <= 0:
            raise ValueError(f'Ωx and Ωy must be positive angular frequencies, got ({Ωx}, {Ωy})')
        specified = sum(x is not None for x in (Ωz, Power, w0))
        if specified > 1:
            raise ValueError('Specify at most one of Ωz, Power, or w0 (two or more overconstrain the beam)')

        probe = cls(λ=λ, polarisation=polarisation)
        α = float(np.real(probe.effective_polarisability(bead)))
        if α <= 0:
            raise ValueError(f'Particle has non-positive Re(α_eff) = {α:.3e} at λ = {λ / nm:.1f} nm; cannot trap')
        m = float(bead.m)

        if Ωz is not None:
            Ωz = float(Ωz)
            if Ωz <= 0:
                raise ValueError(f'Ωz must be positive, got {Ωz}')
            w0_val = (λ / (np.sqrt(2.0) * π)) * np.sqrt(Ωx * Ωy) / Ωz
            Power_val = (π * ε0 * c / (4.0 * α)) * m * Ωx * Ωy * w0_val**4
        elif w0 is not None:
            w0_val = float(w0)
            if w0_val <= 0:
                raise ValueError(f'w0 must be positive, got {w0_val}')
            Power_val = (π * ε0 * c / (4.0 * α)) * m * Ωx * Ωy * w0_val**4
        else:
            Power_val = 485*mW if Power is None else float(Power)
            if Power_val <= 0:
                raise ValueError(f'Power must be positive, got {Power_val}')
            w0_val = float(((4.0 * α * Power_val) / (π * ε0 * c * m * Ωx * Ωy)) ** 0.25)

        ratio = np.sqrt(Ωy / Ωx)
        wx0 = float(w0_val * ratio)
        wy0 = float(w0_val / ratio)

        if min(wx0, wy0) < 0.5 * λ:
            warnings.warn(
                f'Tweezer.from_frequencies: waist ({wx0 / μm:.3f}, {wy0 / μm:.3f}) μm is below the '
                f'diffraction limit λ/2 = {0.5 * λ / μm:.3f} μm.',
                LevisimWarning, stacklevel=user_stacklevel(),
            )
        tw = cls(Power=Power_val, λ=λ, wx0=wx0, wy0=wy0, θ=θ, φ=φ, polarisation=polarisation)
        U_depth = 0.25 * α * tw.E0**2
        if U_depth / (kB * 300.0) < 10.0:
            warnings.warn(
                f'Tweezer.from_frequencies: shallow trap depth U_depth / kB·300K = {U_depth / (kB * 300.0):.2f} < 10.',
                LevisimWarning, stacklevel=user_stacklevel(),
            )
        return tw

    ################################################################################################
    # INFORMATION PRINTING FUNCTIONS
    # ----------------------------------------------------------------------------------------------
    @property
    def info(self):
        """
        Prints information on the Tweezer instance
        """
        print(self.info_str)

    @property
    def info_str(self):
        """
        String describing the Tweezer instance
        """
        return (
            f'Tweezer(id={id(self)}'
            f'\n    Power = {self.Power / mW:.5f} mW'
            f'\n    λ = {self.λ / nm:.5f} nm'
            f'\n    wx0 = {self.wx0 / μm:.5f} μm'
            f'\n    wy0 = {self.wy0 / μm:.5f} μm'
            f'\n'
            f'\n    k = {self.k:.5e} m⁻¹'
            f'\n    ω/2π = {self.ω / THz:.5e} THz'
            f'\n    w0 = {self.w0 / μm:.5f} μm'
            f'\n    zR = {self.zR / μm:.5f} μm'
            f'\n    wz0 = {self.wz0 / μm:.5f} μm'
            f'\n    E0 = {self.E0:.5e} V/m'
            f'\n    I0 = {self.I0:.5e} W/m²'
            f'\n'
            f'\n    ellipticity = {self.ellipticity:.5f}'
            f'\n    flattening = {self.flattening:.5f}'
            f'\n'
            f'\n    θ = {self.θ / degrees:.5f} °'
            f'\n    φ = {self.φ / degrees:.5f} °'
            f'\n)'
        )

    ################################################################################################
    # DERIVED PROPERTIES
    # ----------------------------------------------------------------------------------------------
    @property
    def k(self):
        """
        Angular wavenumber of the tweezer light
        [2π/m]
        """
        return 2*π / self.λ

    @property
    def ω(self):
        """
        Angular frequency of the tweezer light
        [2π·Hz]
        """
        return c * self.k

    @property
    def w0(self):
        """
        Gaussian beam waist (geometric mean of x, y waists)
        [m]
        """
        return np.sqrt(self.wx0 * self.wy0)

    @property
    def zR(self):
        """
        Rayleigh range for the tweezer beam in its propagation axis (z-axis), π w0²/λ
        (distance where beam waist becomes √2 its waist at the origin)

        An approximation for wx0 ≠ wy0: both axes share this range, while a paraxial beam has one of its
        own for each, π wx0²/λ and π wy0²/λ. The focal plane, and so Ωx and Ωy, are not affected, but Ωz
        is too low by the factor √(2/(ρ² + ρ⁻²)), ρ = wy0/wx0: by 1.9 % at the default waists
        (ρ = 1.15), 4.7 % at ρ = 1.25 and 31 % at ρ = 2. The constructor warns above 5 %.
        [m]
        """
        return π * self.w0**2 / self.λ

    @property
    def wz0(self):
        """
        Analogue to wx0, wy0 but for the tweezer's z-axis
        [m]
        """
        return np.sqrt(2) * self.zR

    @property
    def waists(self):
        """
        A dict of each beam waist
        [m]
        """
        return {
            'x': self.wx0,
            'y': self.wy0,
            'z': self.wz0,
        }

    @property
    def E0(self):
        """
        Magnitude of the electric field at the origin
        [V/m]
        """
        return np.sqrt(4 * self.Power / (π * self.w0**2 * ε0 * c))

    @property
    def I0(self):
        """
        Magnitude of the electric field intensity at the origin
        [W/m²]
        """
        return 2 * self.Power / (π * self.w0**2)

    @property
    def ellipticity(self):
        """
        Ellipticity of the Gaussian beam
        a.k.a. its eccentricity 0 ≤ e < 1
        NOTE: https://mathworld.wolfram.com/Ellipticity.html
        [·]
        """
        a, b = max(self.wx0, self.wy0), min(self.wx0, self.wy0)
        return np.sqrt((a**2 - b**2)/a**2)

    @property
    def flattening(self):
        """
        Flattening of the Gaussian beam

        f = (a - b)/a = 1 - b/a
        NOTE: https://en.wikipedia.org/wiki/Flattening
        [·]
        """
        return 1 - np.sqrt(1 - self.ellipticity**2)

    ################################################################################################
    # SPATIO-TEMPORAL FUNCTIONS
    # ----------------------------------------------------------------------------------------------
    # for use in the stochastic calculation of the tweezer potential done in Simulation
    def w(self, z):
        """
        The beam profile in units of the beam waist
        [·]
        """
        return np.sqrt(1 + (z / self.zR)**2)

    def wx(self, z):
        """
        The beam profile in the x direction
        [m]
        """
        return self.wx0 * self.w(z)

    def wy(self, z):
        """
        The beam profile in the y direction
        [m]
        """
        return self.wy0 * self.w(z)

    def wz(self, z):
        """
        The beam profile in the z direction
        [m]
        """
        return self.wz0 * self.w(z)

    def q(self, z):
        """
        Complex beam parameter
        [complex m]
        """
        return z - 1j * self.zR

    def ellipse(self, x, y, z):
        """
        The beam ellipse profile
        [·]
        """
        return (x / self.wx(z))**2 + (y / self.wy(z))**2

    def Gouy(self, z):
        """
        The Gouy phase shift, -arctan(z / zR), in the exp i(kz - ωt) wave convention
        [·]
        """
        return -np.arctan(z / self.zR)

    def R(self, z):
        """
        The radius of curvature of the wavefront (∞ at z = 0)
        [m]
        """
        z_arr = np.asarray(z, dtype=float)
        with np.errstate(divide='ignore', invalid='ignore'):
            result = np.where(z_arr == 0, np.inf, z_arr * (1 + self.zR**2 / z_arr**2))
        return float(result) if np.ndim(z) == 0 else result

    def E_field_amplitude(self, x, y, z):
        """
        The peak spatial amplitude of the electric field at a given point in 3D space
        [V/m]
        """
        return (self.E0 / self.w(z)) * np.exp(-self.ellipse(x, y, z))

    def E_field_phase(self, z, t):
        """
        The time-dependent phase of the electric field, kz + ψ_G(z) - ωt + φ
        [·]
        """
        # NOTE: this and E_field are the only temporal functions; the dynamics do not use them,
        # since the forces are averages over the optical cycle
        return self.k * z + self.Gouy(z) - self.ω * t + self.φ

    def E_field(self, x, y, z, t):
        """
        The tweezer's electric field
        [V/m]
        """
        # NOTE: 1064nm tweezer light oscillates at about 282 THz >> kHz oscillations of the bead.
        # This means we do not do the above (which would be proper).
        # Instead, the cos²(θ) oscillation is averaged to ½ in the potential Trap.Utw = -(Re α/4)|E|²
        # (and Tweezer.potential), whose gradient is the force.
        return  self.E_field_amplitude(x, y, z) * np.cos(self.E_field_phase(z, t))

    ################################################################################################
    # FORCE ELEMENT INTERFACE (see levisim.physics.fields)
    # ----------------------------------------------------------------------------------------------
    @staticmethod
    def _as_jones_vector(polarisation):
        e = np.asarray(polarisation, dtype=complex)
        if e.shape == (2,):
            e = np.array([e[0], e[1], 0.0], dtype=complex)
        if e.shape != (3,) or not np.all(np.isfinite(e)):
            raise ValueError(f'polarisation must be a Jones vector (Ex, Ey) or a 3-vector, not {polarisation}')
        norm = np.linalg.norm(e)
        if norm == 0:
            raise ValueError('polarisation must not be zero')
        if abs(e[2]) > 1e-12 * norm:
            raise ValueError('the polarisation of a Tweezer (propagating along z) must lie in the x-y plane')
        e = e / norm
        if not np.any(np.imag(e)):
            # a linear polarisation stays a real vector
            return np.real(e)
        return e

    @staticmethod
    def elliptical_polarisation(ψ, ζ=0.0):
        """
        Jones vector ê = cos ψ·ê1 + i sin ψ·ê2 of an elliptical polarisation with ellipticity angle ψ
        (0: linear along ê1, π/4: circular) and major axis ê1 = (-sin ζ, cos ζ, 0) at the angle ζ
        from levisim's y axis, ê2 = ẑ × ê1. The light's spin Im(ê* × ê) is sin 2ψ·ẑ, so ψ > 0 turns
        a particle about +z, the propagation direction (as Rudolph et al., Phys. Rev. A 103, 043514
        (2021), Eq. (12), whose ζ is measured from x towards -y)
        [·]
        """
        e1 = np.array([-np.sin(ζ), np.cos(ζ), 0.0])
        e2 = np.cross([0.0, 0.0, 1.0], e1)
        return np.cos(ψ) * e1 + 1j * np.sin(ψ) * e2

    @property
    def has_default_polarisation(self):
        """Whether no `polarisation` was given, so that the light is linearly polarised along y [bool]"""
        return getattr(self, '_polarisation', None) is None

    @property
    def polarisation(self):
        """
        Unit polarisation vector of the tweezer light at the focus, in the lab frame: by default
        linear along y (θ rotates the cavity axis, not the polarisation); a complex Jones vector
        for circular or elliptical light (`Tweezer(polarisation=...)`)
        [·]
        """
        if self.has_default_polarisation:
            return np.array([0.0, 1.0, 0.0])
        return self._polarisation.copy()

    @property
    def spin_density(self):
        """
        Im(ê* × ê): the light's spin per unit intensity, (0, 0, sin 2ψ) for an elliptical
        polarisation of ellipticity angle ψ, zero for linear light
        [·]
        """
        e = np.asarray(self.polarisation, dtype=complex)
        return np.imag(np.cross(np.conj(e), e))

    def field_vector(self, r):
        """
        Complex amplitude vector of the tweezer field at r = (x, y, z), E_field_amplitude(r)·ê (the
        phase k·z + Gouy, common to all components, is left out: it does not enter the torques)
        [V/m]
        """
        x, y, z = as_position(r)
        return self.E_field_amplitude(x, y, z) * np.asarray(self.polarisation, dtype=complex)

    def lab_effective_polarisability(self, particle, orientation=None):
        """
        Lab-frame effective polarisability tensor of the particle at this tweezer's wavenumber,
        R α_eff,body Rᵀ for `orientation` (default the particle's own); α_eff·𝟙 for a sphere of
        isotropic material
        [complex Fm²]
        """
        if _has_scalar_polarisability(particle):
            α = _scalar_polarisability(particle, self.λ)
            return (α / (1 - 1j * (self.k**3 / (6*π*ε0)) * α)) * np.eye(3)
        return particle.lab_tensor(particle.body_effective_polarisability_tensor(self.k), orientation)

    def torque(self, r, t, particle, orientation=None):
        """
        Time-averaged optical torque ½ Re(p* × E) - k³/(12πε0)·Im(p* × p) on the particle at r,
        p = α_eff,lab E (`levisim.physics.rotation.optical_torque`, with the recoil of the radiated
        angular momentum); `orientation` (a unit quaternion) defaults to the particle's own. It
        contains the alignment torque of an anisotropic polarisability and the spin torque of
        circularly or elliptically polarised light: on a sphere the absorbed power over ω, on a
        lossless anisotropic particle k³E0²(α_1 - α_2)²/(24πε0) in circular light. t is not used.
        [N·m]
        """
        from levisim.physics.rotation import optical_torque
        α = self.lab_effective_polarisability(particle, orientation)
        return optical_torque(α, self.field_vector(r), self.k)

    def torque_stiffness(self, particle, orientation=None, r0=None):
        """
        Torque stiffness K_ij = -∂τ_i/∂θ_j of `torque` for small rotations θ about the lab axes at
        `orientation` (default the particle's own) and position r0 (default the focus) ::

            K_ij = -½ Re((∂_j α E)* × E)_i + k³/(12πε0)·Im(∂_j p* × p + p* × ∂_j p)_i,
            ∂_j p = ∂_j α E,   ∂_j α = G_j α - α G_j

        For linear polarisation along y and a particle whose principal axes lie along the lab axes
        it is diag(½E0²(α_y - α_z), 0, ½E0²(α_y - α_x)) with Re α_eff (the second term adds the relative
        2(k³α/(6πε0))², 6e-4 for silica of radius 80 nm): rotations about x and z are confined when the most
        polarisable axis is along the polarisation, and rotation about the polarisation is free.
        [N·m/rad]
        """
        from levisim.physics.rotation import rotated_tensor_derivatives
        r0 = np.zeros(3) if r0 is None else as_position(r0)
        E = self.field_vector(r0)
        α = self.lab_effective_polarisability(particle, orientation)
        dα, _ = rotated_tensor_derivatives(α)
        K = np.zeros((3, 3))
        p = α @ E
        c = self.k**3 / (12 * π * ε0)
        for j in range(3):
            dp = dα[j] @ E
            K[:, j] = -0.5 * np.real(np.cross(np.conj(dp), E)) + c * np.imag(
                np.cross(np.conj(dp), p) + np.cross(np.conj(p), dp)
            )
        return K

    def recoil_torque_noise(self, particle, orientation=None, r0=None):
        """
        Two-sided recoil torque noise of the scattered tweezer light, S_τ = ħk³/(12πε0)·Re(M M†)
        (Rudolph et al., Phys. Rev. A 103, 043514 (2021), Eq. (31b)), and of the absorbed light, ħ² times
        the absorption rate about the axes across the polarisation of a sphere
        (`levisim.physics.rotation.recoil_torque_noise`), the rotational counterpart of `noise`. Zero for
        a lossless sphere of isotropic material.
        [N²·m²/Hz]
        """
        from levisim.physics.rotation import recoil_torque_noise
        r0 = np.zeros(3) if r0 is None else as_position(r0)
        α = self.lab_effective_polarisability(particle, orientation)
        return recoil_torque_noise(α, self.field_vector(r0), self.k)

    def torque_noise(self, particle, orientation=None, r0=None):
        """
        The element's torque noise (`ForceElement.torque_noise`): `recoil_torque_noise`
        [N²·m²/Hz]
        """
        return self.recoil_torque_noise(particle, orientation, r0)

    def effective_polarisability(self, particle):
        """
        Effective polarisability of the particle at this tweezer's wavenumber, including the
        radiation reaction: α_eff = α / (1 - i k³α/(6πε0)) (`Trap.α_eff`) for an isotropic sphere.
        For any other particle (a non-spherical shape, a birefringent material or a tabulated
        particle) it is ê*·α_eff·ê, the lab-frame tensor α_eff = α_lab (𝟙 - i k³α_lab/(6πε0))⁻¹ of the
        particle's current orientation projected on the polarisation ê (`polarisation`, by default ŷ;
        `Particle.effective_polarisability_along`).
        [complex Fm²]
        """
        if _has_scalar_polarisability(particle):
            α = _scalar_polarisability(particle, self.λ)
            return α / (1 - 1j * (self.k**3 / (6*π*ε0)) * α)
        return particle.effective_polarisability_along(self.polarisation, self.k)

    def _recoil_weights(self, particle):
        """
        (‖α_eff ê‖, c) with the 3×3 matrix c_ij of the weights of the photon-recoil force noise (see
        `noise`)
        [Fm², ·]
        """
        ê = self.polarisation
        if _has_scalar_polarisability(particle):
            # the dipole of an isotropic particle lies along the polarisation
            α = self.effective_polarisability(particle)
            magnitude, p_hat, Im_α = abs(α), ê, np.imag(α)
        else:
            p = self.lab_effective_polarisability(particle) @ ê
            magnitude = float(np.linalg.norm(p))
            p_hat = p / magnitude if magnitude > 0 else ê
            Im_α = np.imag(np.vdot(ê, p))
        # photons taken from the beam per scattered photon, σ_ext/σ_sca: 1 without absorption
        photons = 6*π*ε0 * Im_α / (self.k**3 * magnitude**2) if magnitude > 0 else 1.0
        A = 1 - 1 / (self.k * self.zR)
        weights = 2 * np.eye(3) - np.real(np.outer(p_hat, np.conj(p_hat)))
        weights[2, 2] += 5 * A**2 * photons
        return magnitude, weights

    def recoil_coefficients(self, particle):
        """
        (‖α_eff ê‖, (c_x, c_y, c_z)): the polarisability and direction weights of the
        photon-recoil force noise, S_jj = π ħ/(15 ε0)·(‖α_eff ê‖·E0/2π)²·k⁵·c_j (the diagonal of `noise`)

        The induced dipole p ∝ α_eff ê radiates with the pattern ``1 - |p̂·n|²``, whose mean of n_j² is
        ``(2 - |p̂_j|²)/5``. Each photon taken from the beam adds the momentum ħkA along z, the one of the
        scattering force (`Trap.F_scattering`), with the Gouy factor A = 1 - 1/(k zR) of the focus. So ::

            c_j = 2 - |p̂_j|² + 5 A² (σ_ext/σ_sca) δ_jz,   |p̂_j|² = |(α_eff ê)_j|²/‖α_eff ê‖²

        With the dipole along the polarisation y (an isotropic particle: then the first entry is
        ``|α_eff|``) this is (2, 1, 2 + 5A² σ_ext/σ_sca), where σ_ext/σ_sca is 1 without absorption:
        (2, 1, 6.44) for a lossless particle in the default tweezer. The plane-wave limit A = 1 gives
        the (2, 1, 7) of Piotrowski et al., Nat. Phys. 19, 1009 (2023), Eq. (4); the factor A is that
        of Tebbenjohanns et al., Phys. Rev. A 100, 043821 (2019), Eq. (4c).
        [Fm², ·]
        """
        magnitude, weights = self._recoil_weights(particle)
        return magnitude, np.diag(weights).copy()

    @property
    def finite_difference_step(self):
        """
        1e-4 of the waist w0 (as `Trap.Ωj_at_z_eq`)
        [m]
        """
        return 1e-4 * self.w0

    def potential(self, r, particle):
        """
        Cycle-averaged dipole energy of the particle in the tweezer field, ``-(Re α_eff / 4) |E(r)|²``,
        the potential whose gradient is `force` (`Trap.Utw`; levisim <= 0.1 returned the peak energy
        ``-(Re α_eff / 2) |E(r)|²``, twice this)
        [J]
        """
        x, y, z = r
        return -(np.real(self.effective_polarisability(particle)) / 4) * self.E_field_amplitude(x, y, z)**2

    def force(self, r, t, particle):
        """
        Gradient force of the tweezer, (Ftw,x, Ftw,y, Ftw,z) = -∇`potential`, with exactly the
        arithmetic of `Trap.Ftw`; t is not used
        [N]
        """
        x, y, z = r
        U = self.potential(r, particle)
        wx = self.wx(z)
        wy = self.wy(z)
        wz = self.wz(z)
        ellipse = self.ellipse(x, y, z)
        return np.array([
            (4 * x / wx**2) * U,
            (4 * y / wy**2) * U,
            (4 * z / wz**2) * U * (1 - 2 * ellipse),
        ])

    def stiffness(self, r0=None, particle=None):
        """
        Stiffness tensor K_ij = -∂Ftw,i/∂r_j at r0
        [N/m]

        At the focus (r0 = None or the origin) in closed form, K = Re(α_eff) E0² diag(1/wx0², 1/wy0²,
        1/wz0²) (`Trap.kx`, `ky`, `kz`); elsewhere from central differences of `force` with step
        1e-4·w0.
        """
        if r0 is None or not np.any(as_position(r0)):
            α = np.real(self.effective_polarisability(particle))
            return np.diag([
                α * self.E0**2 / self.wx0**2,
                α * self.E0**2 / self.wy0**2,
                α * self.E0**2 / self.wz0**2,
            ])
        return super().stiffness(r0, particle)

    def noise(self, particle):
        """
        Photon-recoil force noise of the tweezer light scattered and absorbed by the particle,
        two-sided, as a 3×3 matrix
        [N²/Hz]

        ::

            S_ij = π ħ/(15 ε0) · (‖α_eff ê‖ · E0/2π)² · k⁵ · c_ij
            c_ij = 2 δ_ij - Re(p̂_i p̂_j*) + 5 A² (σ_ext/σ_sca) δ_iz δ_jz,   p̂ = α_eff ê/‖α_eff ê‖

        The first two terms come from the emission pattern of the induced dipole, the last from the
        photons taken from the beam (`recoil_coefficients`, the diagonal of c_ij). For an isotropic
        particle ``‖α_eff ê‖ = |α_eff|``, and with the default polarisation (y) the matrix is diagonal;
        a dipole that lies between two axes correlates the forces along them.

        It is the force noise that heats a mode of frequency Ωj at the rate S_jj/(2 m ħ Ωj) phonons
        per second, `Trap.photon_recoil_heating_rates` (Piotrowski et al., Nat. Phys. 19, 1009 (2023), Eq. (4),
        for A = 1; Jain et al., Phys. Rev. Lett. 116, 243601 (2016) for the two axes across the beam). `Trap.theory`,
        `Trap.T_eff` and the simulations without a cavity leave it out, with a LevisimWarning where it matters, unless
        the attribute noise_in_simulation of the tweezer is set to True.
        """
        α, weights = self._recoil_weights(particle)
        prefactor = π * ħ / (15 * ε0) * (α * self.E0 / (2*π))**2 * self.k**5
        return prefactor * weights

    def __repr__(self):
        return (f'Tweezer(Power={self.Power / mW:.6g} mW, λ={self.λ / nm:.6g} nm, '
                f'wx0={self.wx0 / μm:.6g} μm, wy0={self.wy0 / μm:.6g} μm)')
