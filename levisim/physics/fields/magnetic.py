"""
Magnetic force elements for a magnetisable (diamagnetic or weakly paramagnetic) particle in a static
field: `MagneticTrap`, and `EddyCurrentDamping` for a conducting particle

A particle of volume V and small volume susceptibility (χ of magnitude ≪ 1) in a static field B acquires the
moment m_B = V χ_eff B/μ0 and has the energy ::

    U = -(V / 2μ0) B·χ_eff·B

(Simon and Geim, J. Appl. Phys. 87, 6200 (2000), doi:10.1063/1.372654; Simon, Heflinger and Geim,
Am. J. Phys. 69, 702-713 (2001), doi:10.1119/1.1375157; Hsu et al., Sci. Rep. 6, 30125 (2016),
doi:10.1038/srep30125, Eq. (5); Slezak et al., New J. Phys. 20, 063028 (2018),
doi:10.1088/1367-2630/aacac1). χ_eff is the susceptibility corrected for the
particle's own demagnetising field, χ_eff = χ (𝟙 + N χ)⁻¹ in the body frame, with N = diag(N_x,
N_y, N_z) the demagnetising factors of its shape (Landau and Lifshitz, Electrodynamics of Continuous
Media, Vol. 8, 2nd ed. (Pergamon, 1984), Ch. II §8); for an ellipsoid these equal the depolarisation
factors of electrostatics (`levisim.physics.shapes.depolarisation_factors`; 1/3 for a sphere). For a
diamagnet the correction is of relative size -χ/3 ~ 10⁻⁵ - 10⁻⁴. An anisotropic material (pyrolytic
graphite) has a body-frame tensor χ, turned into the lab frame by the particle's (fixed) orientation.

With a `Gravity` element a diamagnet (χ < 0) levitates where the magnetic force balances its weight,
which needs (for isotropic χ and the field along the vertical ŷ) ::

    |B ∂B/∂y| = μ0 ρ g / |χ_eff|    (the levitation condition, e.g. 2400 T²/m for silica)

with B falling upwards, B ∂B/∂y < 0: a diamagnet is pushed towards the weaker field (a paramagnet, χ > 0,
towards the stronger one, so it needs B ∂B/∂y > 0). The condition is independent of the particle's size, as
are the trap frequencies Ω_j² = (-χ/2μ0ρ) ∂²B²/∂r_j² (B² = B·B).
`Trap.magnetic_trap_report` solves for the equilibrium and reports the stiffness, frequencies, the
levitation margin and the trap depth; see the guide page "Magnetic levitation".

The field comes from any `levisim.physics.fields.magnetic_sources.MagneticFieldSource` (its B, gradB
and hessB), so the force and the stiffness tensor are analytic in the field derivatives ::

    F_k = (V/μ0) Σ_ij J_ik χ_ij B_j,
    K_kl = -∂F_k/∂r_l = -(V/μ0) [ (Jᵀ χ J)_kl + Σ_i (χ B)_i H_ikl ]

with J_ij = ∂B_i/∂r_j and H_ijk = ∂²B_i/∂r_j∂r_k.
"""

import warnings

import numpy as np

from levisim.core.constants import kB, μ0
from levisim.core.utils import state_token
from levisim.core.warnings import LevisimWarning, user_stacklevel
from levisim.physics.fields.base import ForceElement, as_position
from levisim.physics.fields.magnetic_sources import MagneticFieldSource
from levisim.physics.material import _as_conductivity

__all__ = [
    'EddyCurrentDamping',
    'MagneticTrap',
    'demagnetising_factors_of',
    'effective_susceptibility',
    'find_escape_saddle',
    'static_energy',
]


def demagnetising_factors_of(particle):
    """
    The body-frame demagnetising factors (N_x, N_y, N_z) of a particle's shape: its
    `depolarisation_factors` (ellipsoids, spheroids, cylinders, dumbbells), or (1/3, 1/3, 1/3) for a
    `Sphere`
    [·]
    """
    factors = getattr(particle, 'depolarisation_factors', None)
    if factors is not None:
        return np.asarray(factors, dtype=float)
    from levisim.physics.particle import Sphere
    if isinstance(particle, Sphere):
        return np.full(3, 1 / 3)
    raise ValueError(
        f'No demagnetising factors known for a {type(particle).__name__}: give MagneticTrap(..., '
        'demagnetising_factors=(N_x, N_y, N_z)) or shape_correction=False'
    )


def effective_susceptibility(χ, N):
    """
    The shape-corrected susceptibility χ_eff = χ (𝟙 + N χ)⁻¹ (body frame) of a uniformly magnetised
    ellipsoid with demagnetising factors N = (N_x, N_y, N_z), so that its moment in an applied field
    B is V χ_eff B/μ0
    [·]
    """
    χ = np.asarray(χ, dtype=float)
    χ = χ * np.eye(3) if χ.ndim == 0 else χ
    return χ @ np.linalg.inv(np.eye(3) + np.diag(np.asarray(N, dtype=float)) @ χ)


class MagneticTrap(ForceElement):
    """
    A static magnetic field acting on a magnetisable particle through U = -(V/2μ0) B·χ_eff·B (see the
    module docstring)

    ::

        MagneticTrap(source, shape_correction=True, demagnetising_factors=None)

    - source: a `MagneticFieldSource` (`LocalFieldExpansion`, `MultipoleField`, `CurrentLoop`,
      `CoilPair`, `CuboidMagnet`, `FieldSum`, `CallableField`), positioned in the trap's coordinates
    - shape_correction [True]: use χ_eff = χ(𝟙 + Nχ)⁻¹ with the particle's demagnetising factors N;
      False uses the bare material χ (as Hsu et al. and Slezak et al. do; the relative difference is about -χ/3)
    - demagnetising_factors: override N = (N_x, N_y, N_z) in the body frame (default: from the
      particle's shape, see `demagnetising_factors_of`)

    The susceptibility is the particle material's `χ_m` (scalar or body-frame tensor), in the lab frame
    through the particle's orientation. The element is conservative; it adds no noise or damping
    (see `EddyCurrentDamping` for a conductor). A particle with a remanent magnetisation (a magnet) is
    not handled here, and a material without a susceptibility (χ_m = 0, the default of `Material`)
    feels no force, which a `LevisimWarning` says.
    """

    is_conservative = True
    orientation_dependent_force = True
    _state_children = ('source',)

    def __init__(self, source, shape_correction=True, demagnetising_factors=None):
        if not isinstance(source, MagneticFieldSource):
            raise TypeError(f'source must be a MagneticFieldSource, not {type(source).__name__}')
        self.source = source
        self.shape_correction = bool(shape_correction)
        self.demagnetising_factors = (
            None if demagnetising_factors is None else np.asarray(demagnetising_factors, dtype=float).reshape(3)
        )

    @property
    def finite_difference_step(self):
        """Step of the base class's central differences (not used: the stiffness is analytic) [m]"""
        return 1e-6 * self.source.length_scale

    def missing_physics(self, particle):
        """Any force at all, if the particle's material has no magnetic susceptibility"""
        if np.any(particle.material.χ_m_tensor):
            return ''
        return (
            f'MagneticTrap exerts no force on this particle, whose material {particle.material.name!r} has no magnetic'
            ' susceptibility (χ_m = 0): give it one, e.g. material.replace(χ_m=-1e-5) for a typical diamagnet'
        )

    # ----------------------------------------------------------------------------------------------
    # the particle's response
    # ----------------------------------------------------------------------------------------------
    def _check_particle(self, particle):
        if particle is None:
            raise ValueError('MagneticTrap needs the particle (its volume and susceptibility): pass particle=...')
        if getattr(particle.material, 'magnetisation', None) is not None:
            raise NotImplementedError(
                'MagneticTrap treats induced magnetisation only; a particle with a remanent magnetisation '
                '(a permanent magnet) is not supported yet'
            )

    def body_susceptibility(self, particle):
        """
        Effective susceptibility tensor of the particle in its body frame (shape-corrected if
        shape_correction)
        [·]
        """
        self._check_particle(particle)
        χ = np.asarray(particle.material.χ_m_tensor, dtype=float)
        if not self.shape_correction:
            return χ
        N = self.demagnetising_factors if self.demagnetising_factors is not None else demagnetising_factors_of(particle)
        return effective_susceptibility(χ, N)

    def susceptibility(self, particle, orientation=None):
        """
        Effective susceptibility tensor of the particle in the lab frame, R χ_eff Rᵀ, for
        `orientation` (default the particle's own)
        [·]
        """
        χ_body = self.body_susceptibility(particle)
        χ = np.asarray(particle.lab_tensor(χ_body, orientation), dtype=float)
        return χ * np.eye(3) if χ.ndim == 0 else χ

    def _response(self, particle, orientation=None):
        """
        V/μ0 and the lab-frame χ_eff, cached for the last particle when orientation is None
        (recomputed if an attribute of the particle or a setting of this element changes), since
        a simulation calls this every step
        """
        if orientation is not None:
            return (particle.V / μ0, self.susceptibility(particle, orientation))
        key = (
            state_token(particle), particle.orientation.tobytes(),
            self.shape_correction, None if self.demagnetising_factors is None else self.demagnetising_factors.tobytes(),
        )
        cached = self.__dict__.get('_response_cache')
        if cached is not None and cached[0] == key:
            return cached[1]
        value = (particle.V / μ0, self.susceptibility(particle))
        self.__dict__['_response_cache'] = (key, value)
        return value

    # ----------------------------------------------------------------------------------------------
    # ForceElement interface
    # ----------------------------------------------------------------------------------------------
    def magnetic_moment(self, r, particle, orientation=None):
        """
        Induced magnetic moment V χ_eff B/μ0 at r for `orientation` (default the particle's own)
        [A·m²]
        """
        scale, χ = self._response(particle, orientation)
        return scale * χ @ self.source.B(as_position(r))

    def potential(self, r, particle, orientation=None):
        """
        U = -(V/2μ0) B·χ_eff·B
        [J]
        """
        scale, χ = self._response(particle, orientation)
        B = self.source.B(as_position(r))
        return -0.5 * scale * float(B @ χ @ B)

    def force(self, r, t, particle, orientation=None):
        """
        F = (V/μ0) Jᵀ χ_eff B (J_ij = ∂B_i/∂r_j)
        [N]
        """
        r = as_position(r)
        scale, χ = self._response(particle, orientation)
        B = self.source.B(r)
        J = self.source.gradB(r)
        return scale * (J.T @ (χ @ B))

    def stiffness(self, r0=None, particle=None):
        """
        K_kl = -∂F_k/∂r_l = -(V/μ0) [(Jᵀ χ J)_kl + Σ_i (χ B)_i H_ikl] at r0 (default the origin),
        from the field and its first and second derivatives (exact for the polynomial sources)
        [N/m]
        """
        r0 = np.zeros(3) if r0 is None else as_position(r0)
        scale, χ = self._response(particle)
        B = self.source.B(r0)
        J = self.source.gradB(r0)
        H = self.source.hessB(r0)
        K = -scale * (J.T @ χ @ J + np.einsum('i,ikl->kl', χ @ B, H))
        return 0.5 * (K + K.T)

    def torque(self, r, t, particle, orientation=None):
        """
        Torque m_B × B on the induced moment for `orientation` (zero for an isotropic χ)
        [N·m]
        """
        r = as_position(r)
        B = self.source.B(r)
        return np.cross(self.magnetic_moment(r, particle, orientation), B)

    def torque_stiffness(self, particle, orientation=None, r0=None):
        """
        Torque stiffness K_ij = -∂τ_i/∂θ_j of `torque` for small rotations θ about the lab axes at
        `orientation` (default the particle's own) and position r0 (default the origin)
        [N·m/rad]
        """
        from levisim.physics.rotation import rotated_tensor_derivatives
        r0 = np.zeros(3) if r0 is None else as_position(r0)
        scale, χ = self._response(particle, orientation)
        B = self.source.B(r0)
        dχ, _ = rotated_tensor_derivatives(χ)
        K = np.zeros((3, 3))
        for j in range(3):
            K[:, j] = -scale * np.cross(dχ[j] @ B, B)
        return K

    # ----------------------------------------------------------------------------------------------
    # levitation
    # ----------------------------------------------------------------------------------------------
    def susceptibility_along(self, particle, direction):
        """
        χ_eff projected on a unit field direction b̂, b̂·χ_eff·b̂ (the susceptibility that the energy
        -(V/2μ0) χ B² sees for a field along b̂)
        [·]
        """
        b = np.asarray(direction, dtype=float)
        b = b / np.linalg.norm(b)
        return float(b @ self.susceptibility(particle) @ b)

    def required_B_gradB(self, particle, g=None, field_direction=None):
        """
        Magnitude of the field-gradient product B ∂B/∂h along the upward vertical that holds the particle
        against gravity, μ0 ρ g / ``|χ|``, with χ the effective susceptibility along the field direction (for
        an isotropic particle field_direction is not needed). The field has to fall upwards for a
        diamagnet (B ∂B/∂h < 0) and to rise for a paramagnet
        [T²/m]
        """
        from levisim.core.constants import g as g_earth
        g = g_earth if g is None else float(g)
        χ = self.susceptibility(particle)
        if field_direction is None:
            if not np.allclose(χ, χ[0, 0] * np.eye(3), rtol=1e-12, atol=0):
                raise ValueError('an anisotropic particle needs field_direction (the direction of B at the particle)')
            χ_B = χ[0, 0]
        else:
            χ_B = self.susceptibility_along(particle, field_direction)
        if χ_B == 0:
            raise ValueError('cannot compute required_B_gradB for a particle with zero magnetic susceptibility (χ_B = 0)')
        return μ0 * particle.ρ * g / abs(χ_B)

    def __repr__(self):
        return f'MagneticTrap({self.source!r}, shape_correction={self.shape_correction})'


class EddyCurrentDamping(ForceElement):
    """
    Eddy-current damping of a conducting sphere moving through a field gradient, with its thermal
    force noise

    A sphere of radius R and conductivity σ moving with velocity v through a field of Jacobian J sees,
    in its own frame, the uniform field change Ḃ = J v. The induced electric field E = -½ Ḃ × r (which
    is tangential at the surface, so no surface charge is needed) dissipates P = σ ∫E·E dV =
    (2π/15) σ R⁵ Ḃ·Ḃ, so the friction tensor is γ = (2π/15) σ R⁵ JᵀJ and the damping rates, in levisim's
    F = -Γ·p form, are ::

        Γ = γ/m = σ R² JᵀJ / (10 ρ)

    the low-frequency (skin depth ≫ R), small-particle (B varies little over the sphere) limit: Eq. (4)
    of Xiong et al., Commun. Phys. 8, 80 (2025), doi:10.1038/s42005-025-02010-7,
    γ_ij = (2π/15m) σR⁵ Σ_n ∂B_n/∂i ∂B_n/∂j (there also checked against a finite-element simulation).
    The Lorentz force ∫ j × (B0 + J r) dV of these currents is -(2π/15) σ R⁵ (Jᵀ Ḃ - Ḃ tr J), the same
    γ since tr J = ∇·B = 0. tests/test_eddy_current_numerical.py checks γ independently: it solves for
    the induced currents in another gauge by minimising the dissipation over polynomial potentials and
    integrates the Lorentz force (agreement to 1e-9).

    An anisotropic conductor (a tensor σ, e.g. `PYROLYTIC_GRAPHITE`) builds up surface charges, which
    keep the currents j = c × r tangential. The currents of a field change along a principal axis of σ
    flow in the plane of the other two, whose resistivities are in series: 2σ_bσ_c/(σ_b + σ_c) takes
    the place of σ for this component of Ḃ. In a sphere of graphite only a field change along the c
    axis drives the currents of the well conducting sheets; for the others the layers block them.

    The fluctuating force of the same dissipation at the conductor's temperature T,
    〈F_i F_j〉 = 2 kB T γ_ij δ(t - t'), is added in the time-domain simulation (noise_in_simulation).

    The same currents brake the rotation. Turning with the angular velocity ω in a field B, the sphere sees
    Ḃ = J v - ω × B, so that its current moment -c Ḃ, c = (2π/15) σ R⁵ (a tensor for an anisotropic conductor,
    `moment_tensor`), gives the force and the torque ::

        F = -Jᵀ c Ḃ,    τ = B × c Ḃ,

    in a uniform field the spin-down rate c B²/I = σB²/(4ρ) of the rotation across B, for every radius (none
    about B). `RigidBodySimulation` uses this 6×6 friction (`rigid_body_friction_tensor`) with the noise of the
    fluctuating moment, at the orientation that the particle has at each step. A translation alone sees only its part JᵀJ: `Trap` and `FreeSpaceSimulation` use
    the diagonal of Γ (`damping_rates`); the off-diagonal part is in `damping_tensor`.

    - source: the `MagneticFieldSource` (normally the MagneticTrap's)
    - position: where B and J are evaluated, normally the equilibrium (default the origin) [m]
    - conductivity: σ [S/m], a number or a symmetric 3×3 body-frame tensor; default the particle
      material's `conductivity`
    - temperature: T of the conductor [K] (default 300 K)
    """

    simulation_group = 'damping'
    noise_in_simulation = True
    _state_children = ('source',)

    def __init__(self, source, position=(0.0, 0.0, 0.0), conductivity=None, temperature=300.0):
        if not isinstance(source, MagneticFieldSource):
            raise TypeError(f'source must be a MagneticFieldSource, not {type(source).__name__}')
        self.source = source
        self.position = as_position(position)
        self.conductivity = None if conductivity is None else _as_conductivity(conductivity)
        self.temperature = float(temperature)

    def _circular_conductivity(self, particle):
        """
        The body-frame tensor whose component along a principal axis a of σ is the conductivity 2σ_bσ_c/(σ_b + σ_c)
        of the currents around a, in the plane of the axes b and c (σ itself for an isotropic conductor)
        [S/m]
        """
        σ = self.conductivity if self.conductivity is not None else getattr(particle.material, 'conductivity', None)
        if σ is None or not np.any(σ):
            raise ValueError(
                'EddyCurrentDamping needs a conductivity: the particle material has none, pass conductivity=... [S/m]'
            )
        if np.ndim(σ) == 0:
            return σ * np.eye(3)
        principal, axes = np.linalg.eigh(σ)
        b, c = np.roll(principal, -1), np.roll(principal, -2)
        around = np.divide(2 * b * c, b + c, out=np.zeros(3), where=b + c > 0)
        return (axes * around) @ axes.T

    def moment_tensor(self, particle, orientation=None):
        """
        The lab-frame tensor c of the sphere: a field that changes at the rate Ḃ in its frame induces the
        moment -c Ḃ and dissipates the power Ḃ·c Ḃ. c = (2π/15) σ R⁵ for an isotropic conductor; for an
        anisotropic one 2σ_bσ_c/(σ_b + σ_c) stands for σ along its principal axis a, and c turns with the
        orientation (a quaternion, default the particle's own)
        [A·m²·s/T]
        """
        from levisim.physics.particle import Sphere
        if not isinstance(particle, Sphere):
            raise NotImplementedError('EddyCurrentDamping is written for a sphere only')
        return (2 * np.pi / 15) * particle.r**5 * particle.lab_tensor(self._circular_conductivity(particle), orientation)

    def friction_tensor(self, particle):
        """
        γ = Jᵀ c J with c = (2π/15) σ R⁵ (`moment_tensor`), so that F = -γ v
        [kg/s]
        """
        J = self.source.gradB(self.position)
        return J.T @ self.moment_tensor(particle) @ J

    def field_change_matrix(self):
        """
        The 3×6 matrix M of the field change Ḃ = J v - ω × B = M·(v, ω) that a body with velocity v and angular
        velocity ω sees at `position` (lab frame); Mᵀ turns a moment m into its force ∇(m·B) and torque m × B
        [T/m] (columns 1-3), [T] (columns 4-6)
        """
        Bx, By, Bz = self.source.B(self.position)
        return np.hstack([self.source.gradB(self.position), [[0, -Bz, By], [Bz, 0, -Bx], [-By, Bx, 0]]])

    def rigid_body_friction_tensor(self, particle, orientation=None):
        """
        6×6 friction matrix Mᵀ c M of the translation and the rotation (M: `field_change_matrix`, c:
        `moment_tensor`), so that (F, τ) = -γ·(v, ω) in the lab frame. Its blocks are the
        `friction_tensor` Jᵀ c J [kg/s], the rotational friction, c (B²𝟙 - BBᵀ) for an isotropic
        conductor [N·m·s], and the coupling of the two [N·s] (the off-diagonal blocks, zero without a
        field gradient or at a field zero)
        """
        M = self.field_change_matrix()
        return M.T @ self.moment_tensor(particle, orientation) @ M

    def damping_tensor(self, particle):
        """
        Γ = γ/m = Jᵀ σ J R² / (10 ρ) (σ as in `moment_tensor`), F = -Γ·p
        [2π·Hz]
        """
        return self.friction_tensor(particle) / particle.m

    def damping_rates(self, particle=None):
        """
        Diagonal of `damping_tensor`, (Γx, Γy, Γz)
        [2π·Hz]
        """
        return np.diag(self.damping_tensor(particle)).copy()

    def force(self, r, t, particle):
        """
        Zero: the eddy-current force depends on the momentum only, see `damping_rates`
        [N]
        """
        return np.zeros(3)

    def stiffness(self, r0=None, particle=None):
        """Zero [N/m]"""
        return np.zeros((3, 3))

    def noise(self, particle):
        """
        Two-sided force noise of the dissipation, 2 kB T γ (diagonal part, as the damping in `Trap`)
        [N²/Hz]
        """
        return np.diag(2 * kB * self.temperature * np.diag(self.friction_tensor(particle)))

    def __repr__(self):
        return (
            f'EddyCurrentDamping(source={type(self.source).__name__}, position={self.position.tolist()} m, '
            f'conductivity={self.conductivity}, temperature={self.temperature} K)'
        )


####################################################################################################
# The report of a Trap holding a MagneticTrap
# --------------------------------------------------------------------------------------------------
_STATIC_GROUPS = ('field', 'recoil', 'gravity')


def _static_elements(trap):
    return [element for element in trap.fields if element.simulation_group in _STATIC_GROUPS]


def _total_stiffness(trap, r):
    """The stiffness tensor -∂F/∂r of the trap's `static_force` at r [N/m]"""
    return trap._static_stiffness(r)


def _gravity_vector(trap):
    """The summed gravitational acceleration vector of the trap's Gravity elements [m/s²] (zero if none)"""
    from levisim.physics.fields.elements import Gravity
    return sum((element.g * element.direction for element in trap.fields_of_type(Gravity)), np.zeros(3))


def _vertical_line_guess(trap, element, r_start, scan_range, n=801):
    """
    The stable force-balance point along the vertical line through r_start (the root of the vertical
    static force with a restoring slope) nearest to r_start, or r_start if there is none or no gravity
    """
    g_vec = _gravity_vector(trap)
    if not np.any(g_vec):
        return r_start
    up = -g_vec / np.linalg.norm(g_vec)
    s = np.linspace(-scan_range, scan_range, n)
    F_up = np.array([trap.static_force(r_start + si * up) @ up for si in s])
    roots = []
    for i in range(n - 1):
        if np.isfinite(F_up[i]) and np.isfinite(F_up[i + 1]) and F_up[i] > 0 >= F_up[i + 1]:
            # restoring: the upward force falls through zero as the particle rises
            roots.append(s[i] - F_up[i] * (s[i + 1] - s[i]) / (F_up[i + 1] - F_up[i]))
    if not roots:
        return r_start
    best = min(roots, key=abs)
    return r_start + best * up


def find_static_equilibrium(trap, r_guess, scan_range, max_iterations=60, tolerance=None):
    """
    Root of the trap's static force near r_guess by Newton's method on the analytic stiffness,
    r ← r + K⁻¹ F, with steps limited to scan_range/10; first moved to the stable force balance on the
    vertical line through r_guess (if the trap has gravity), unless r_guess already is next to a stable
    balance (within scan_range/400, the resolution of the scan of this line)
    [m]
    """
    element_scale = scan_range
    tolerance = 1e-12 * element_scale if tolerance is None else tolerance
    r = as_position(r_guess)
    K = _total_stiffness(trap, r)
    holds = np.all(np.linalg.eigvalsh(0.5 * (K + K.T)) > 0)
    if not holds or np.linalg.norm(np.linalg.solve(K, trap.static_force(r))) > scan_range / 400:
        r = _vertical_line_guess(trap, None, r, scan_range)
    for _ in range(max_iterations):
        F = trap.static_force(r)
        K = _total_stiffness(trap, r)
        try:
            step = np.linalg.solve(K, F)
        except np.linalg.LinAlgError:
            step = np.linalg.lstsq(K, F, rcond=None)[0]
        norm = np.linalg.norm(step)
        if norm > scan_range / 10:
            step *= (scan_range / 10) / norm
        r = r + step
        if norm < tolerance:
            return r
    raise RuntimeError(
        f'find_static_equilibrium did not converge from {np.asarray(r_guess).tolist()} (last step {norm:.3g} m)'
    )


def _ray_length(r_eq, direction, scan_range, bounds):
    """The length of a ray from r_eq: scan_range, or up to where it leaves the box `bounds` [m]"""
    if bounds is None:
        return scan_range
    lower, upper = _search_volume(r_eq, scan_range, bounds)
    with np.errstate(divide='ignore', invalid='ignore'):
        return float(np.nanmin(np.where(direction > 0, upper - r_eq, lower - r_eq) / np.where(direction == 0, np.nan, direction)))


def _ray_depth(trap, r_eq, direction, length, n=400):
    """Work W(s) = -∫₀ˢ F·d̂ ds' along a ray from r_eq; returns (max W, whether the maximum is at the end)"""
    s = np.linspace(0.0, length, n)
    F_along = np.array([trap.static_force(r_eq + si * direction) @ direction for si in s])
    W = -np.concatenate([[0.0], np.cumsum(0.5 * (F_along[1:] + F_along[:-1]) * np.diff(s))])
    i = int(np.argmax(W))
    return float(W[i]), i == n - 1


def static_energy(trap, points):
    """
    Potential energy of the trap's static (field, recoil, gravity) elements at each of `points`, shape
    (N, 3) or (3,), from the elements' `potential` (vectorised for `MagneticTrap`, `Gravity` and
    `HarmonicPotential`, point by point for the others)
    [J]

    Raises NotImplementedError if an element has no potential energy (e.g. it is not conservative).
    """
    from levisim.physics.fields.elements import Gravity, HarmonicPotential
    points = np.asarray(points, dtype=float)
    single = points.ndim == 1
    points = np.atleast_2d(points)
    particle = trap.bead
    U = np.zeros(len(points))
    for element in _static_elements(trap):
        if isinstance(element, MagneticTrap):
            scale, χ = element._response(particle)
            B = np.asarray(element.source.B(points), dtype=float).reshape(len(points), 3)
            U += -0.5 * scale * np.einsum('ni,ij,nj->n', B, χ, B)
        elif isinstance(element, Gravity):
            U += -particle.m * element.g * (points @ element.direction)
        elif isinstance(element, HarmonicPotential):
            d = points - element.centre
            U += 0.5 * np.einsum('ni,ij,nj->n', d, element.K, d)
        else:
            U += np.array([element.potential(point, particle) for point in points])
    return float(U[0]) if single else U


def _search_volume(r_eq, scan_range, bounds):
    """
    The lower and the upper corner of the search volume: bounds, or the cube of half-width scan_range
    around r_eq
    [m]
    """
    if bounds is None:
        return r_eq - float(scan_range), r_eq + float(scan_range)
    lower, upper = (as_position(corner) for corner in bounds)
    if not np.all((lower < r_eq) & (r_eq < upper)):
        raise ValueError(f'bounds from {lower.tolist()} to {upper.tolist()} m do not enclose the equilibrium '
                         f'at {r_eq.tolist()} m')
    return lower, upper


def _component_reaches_boundary(below, centre_index):
    """Whether the connected (6-neighbour) component of `below` holding centre_index touches the box faces"""
    from scipy import ndimage
    labels, _ = ndimage.label(below)
    label = labels[centre_index]
    if label == 0:
        return False
    faces = (labels[0], labels[-1], labels[:, 0], labels[:, -1], labels[:, :, 0], labels[:, :, -1])
    return any(np.any(face == label) for face in faces)


def _escape_grid(trap, r_eq, lower, upper, n):
    """
    The axes of a grid of n nodes per axis between the corners that has a node at r_eq, the index of
    this node, and the static energy at all nodes above that at r_eq [J]
    """
    axes, centre = [], []
    for low, middle, high in zip(lower, r_eq, upper):
        below = int(np.clip(round((n - 1) * (middle - low) / (high - low)), 1, n - 2))
        axes.append(np.concatenate([np.linspace(low, middle, below + 1), np.linspace(middle, high, n - below)[1:]]))
        centre.append(below)
    nodes = np.stack(np.meshgrid(*axes, indexing='ij'), axis=-1)
    U = static_energy(trap, nodes.reshape(-1, 3)).reshape(nodes.shape[:3]) - static_energy(trap, r_eq)
    return axes, tuple(centre), U


def _lowest_grid_level(U, centre):
    """
    The minimax energy over all 6-neighbour grid paths from the node `centre` to a face, i.e. the lowest
    level whose basin {U ≤ level} around `centre` reaches a face (bisection over the sorted node
    energies), and the node at this level next to the basin below it
    """
    from scipy import ndimage
    levels = np.unique(U[np.isfinite(U)])
    levels = levels[levels >= U[centre]]
    low, high = 0, len(levels) - 1
    if not _component_reaches_boundary(U <= levels[high], centre):
        raise RuntimeError('find_escape_saddle: the region around r_eq never reaches the faces of the search volume')
    while low < high:
        middle = (low + high) // 2
        if _component_reaches_boundary(U <= levels[middle], centre):
            high = middle
        else:
            low = middle + 1
    level = levels[low]
    basin = _basin(U, centre, level)
    basin[centre] = True
    candidates = np.argwhere((U == level) & ndimage.binary_dilation(basin))
    if len(candidates) == 0:
        candidates = np.argwhere(U == level)
    return float(level), tuple(candidates[0])


def _nearest_node(r, axes):
    """The index of the node of the grid that is closest to r"""
    return tuple(int(np.argmin(np.abs(axis - x))) for axis, x in zip(axes, r))


def _way_down(trap, r_eq, r_start, U_start, basin, axes, max_steps=1000):
    """
    Where a path of short steps that only goes down in energy leads from r_start: 'in' if it comes to r_eq, or
    to the grid nodes `basin` without rising above U_start [J], 'out' if it leaves the volume of the grid, and
    otherwise the node of the grid closest to its end, in another hollow. Each step d solves (K + μ)d = F, with μ
    just large enough that |d| is at most half a grid spacing and the energy falls along all of d: Newton's
    method near a minimum, steepest descent on steep ground
    """
    step = 0.5 * min(np.min(np.diff(axis)) for axis in axes)
    r = np.array(r_start, dtype=float)
    U = static_energy(trap, r)
    round_off = 1e-9 * abs(U_start - U) + 1e-12 * abs(U_start)
    for _ in range(max_steps):
        if np.linalg.norm(r - r_eq) < 1e-4 * step:
            return 'in'
        nearest = _nearest_node(r, axes)
        if basin[nearest]:
            node = np.array([axis[i] for axis, i in zip(axes, nearest)])
            if np.all(static_energy(trap, r + np.linspace(0, 1, 9)[:, None] * (node - r)) <= U_start + round_off):
                return 'in'
        F = trap.static_force(r)
        K = _total_stiffness(trap, r)
        λ, modes = np.linalg.eigh(0.5 * (K + K.T))
        μ = max(0.0, np.linalg.norm(F) / step - λ[0]) + 1e-12 * np.max(np.abs(λ))
        d = modes @ ((modes.T @ F) / (λ + μ))
        while np.linalg.norm(d) > 1e-7 * step and static_energy(trap, r + d) > U:
            d = d / 2
        if np.linalg.norm(d) <= 1e-7 * step:
            break
        r = r + d
        U = static_energy(trap, r)
        if not _is_inside(r, axes):
            return 'out'
    return _nearest_node(r, axes)


def _is_inside(r, axes):
    """Whether r lies in the volume of the grid"""
    return all(axis[0] <= x <= axis[-1] for axis, x in zip(axes, r))


def _basin(U, centre, level):
    """The nodes that are connected to the node `centre` below the energy `level`"""
    from scipy import ndimage
    labels, _ = ndimage.label(U < level)
    return labels == labels[centre] if labels[centre] else np.zeros_like(U, dtype=bool)


def _climb_to_saddle(trap, r, reach, max_iterations):
    """
    The saddle point r [m] to which steps from r lead, and the eigenvalues [N/m] and modes of the stiffness there;
    None if they do not converge, or to a point without exactly one unstable direction

    The steps (at most `reach` long [m]) are those of Newton's method, r ← r + K⁻¹F, but always up in energy along
    the softest mode of K and down along the others, so that they cannot end on a ridge between two saddles
    """
    def is_flat(λ):
        # no stiffness along this mode: a field with an axis of symmetry has a ring of saddles
        return np.abs(λ) < 1e-9 * np.max(np.abs(λ))

    for _ in range(max_iterations):
        K = _total_stiffness(trap, r)
        λ, modes = np.linalg.eigh(0.5 * (K + K.T))
        along_modes = np.array([-1, 1, 1]) * (modes.T @ trap.static_force(r))
        step = modes @ np.where(is_flat(λ), 0, along_modes / np.where(is_flat(λ), 1, np.abs(λ)))
        norm = np.linalg.norm(step)
        r = r + step * min(1.0, reach / norm if norm > 0 else 1.0)
        if norm < 1e-10 * reach:
            K = _total_stiffness(trap, r)
            λ, modes = np.linalg.eigh(0.5 * (K + K.T))
            return (r, λ, modes) if np.sum((λ < 0) & ~is_flat(λ)) == 1 else None
    return None


def _ways_down(trap, r_eq, U_eq, saddle, axes, centre, U):
    """The energy of a `_climb_to_saddle` above U_eq [J], and where the ways down on its two sides lead (`_way_down`)"""
    r, λ, modes = saddle
    spacing = max(np.max(np.diff(axis)) for axis in axes)
    U_saddle = static_energy(trap, r)
    # so far below the saddle that no step of the grid leads across it
    basin = _basin(U, centre, U_saddle - U_eq + 0.5 * λ[0] * spacing**2)
    aside = 0.1 * min(spacing, np.linalg.norm(r - r_eq)) * modes[:, 0]
    return float(U_saddle - U_eq), [_way_down(trap, r_eq, r + side * aside, U_saddle, basin, axes) for side in (1, -1)]


def _saddle_near_node(trap, r_eq, U_eq, r_node, axes, centre, U, max_iterations):
    """
    The saddle point within 3 grid spacings of r_node, its energy above U_eq [J] and the eigenvalues of the
    stiffness there [N/m]; None unless it leads down to r_eq on one side only. The climb starts a little off the
    node, where the symmetry of a field could hold it on a ridge
    """
    spacing = max(np.max(np.diff(axis)) for axis in axes)
    saddle = _climb_to_saddle(trap, r_node + spacing * np.array([0.3, 0.2, 0.1]), 2 * spacing, max_iterations)
    if saddle is None or np.linalg.norm(saddle[0] - r_node) > 3 * spacing or not _is_inside(saddle[0], axes):
        return None
    barrier, ways = _ways_down(trap, r_eq, U_eq, saddle, axes, centre, U)
    return (saddle[0], barrier, saddle[1]) if ways.count('in') == 1 else None


def _saddle_beside_equilibrium(trap, r_eq, U_eq, axes, centre, U, U_max, max_iterations):
    """
    The lowest saddle point below U_max [J] that leads from r_eq out of the trap, as in `_saddle_near_node`, found
    from the first crest of the energy on each of the six half-lines along the normal modes at r_eq; None if there is
    none. A trap that is about to open has such a saddle, and closer to r_eq than the next node of the grid
    """
    K = _total_stiffness(trap, r_eq)
    _, modes = np.linalg.eigh(0.5 * (K + K.T))
    spacing = max(np.max(np.diff(axis)) for axis in axes)
    box = tuple(np.array([axis[end] for axis in axes]) for end in (0, -1))
    lowest = None
    for direction in np.concatenate([modes.T, -modes.T]):
        s = _ray_length(r_eq, direction, None, box) * np.geomspace(1e-4, 1, 301)
        falls = np.flatnonzero(np.diff(static_energy(trap, r_eq + s[:, None] * direction)) < 0)
        if not falls.size:
            continue
        crest = s[falls[0]]
        # a little beside the line, where the symmetry of a field could hold the steps on a ridge
        beside = r_eq + crest * (direction + modes @ np.array([0.03, 0.02, 0.01]))
        saddle = _climb_to_saddle(trap, beside, min(2 * spacing, crest), max_iterations)
        if saddle is None or not _is_inside(saddle[0], axes) or static_energy(trap, saddle[0]) - U_eq >= U_max:
            continue
        barrier, ways = _ways_down(trap, r_eq, U_eq, saddle, axes, centre, U)
        # the way on the other side leads out, at once or from another hollow without rising above the saddle again
        if 'in' in ways and any(way == 'out' or way != 'in' and _component_reaches_boundary(U <= barrier, way) for way in ways):
            lowest, U_max = (saddle[0], barrier, saddle[1]), barrier * (1 - 1e-9)
    return lowest


def _lowest_exit(trap, r_eq, U_eq, axes, centre, U, U_max):
    """
    The point of the faces with the lowest energy (above U_eq, and below U_max) from which a way that only goes
    down leads to r_eq, and this energy [J]; None if there is none. The energy is minimised on each face from
    every node that is lower than its neighbours on the face, a little off the node so that the symmetry of a
    field cannot hold it on a ridge
    """
    from scipy import ndimage
    from scipy.optimize import minimize
    lower, upper = (np.array([axis[end] for axis in axes]) for end in (0, -1))
    middle, half = 0.5 * (lower + upper), 0.5 * (upper - lower)
    spacing = max(np.max(np.diff(axis)) for axis in axes)
    exits = []
    for axis in range(3):
        others = [k for k in range(3) if k != axis]
        for end, wall in ((0, lower[axis]), (-1, upper[axis])):
            face = np.take(U, end, axis=axis)
            starts = np.argwhere((face == ndimage.minimum_filter(face, size=3, mode='nearest')) & np.isfinite(face))
            starts = sorted(starts.tolist(), key=lambda index: face[tuple(index)])[:12]

            def point(u):
                r = np.empty(3)
                r[axis], r[others] = wall, middle[others] + half[others] * u
                return r

            def energy_and_slope(u):
                r = point(u)
                return (static_energy(trap, r) - U_eq) / U_max, -trap.static_force(r)[others] * half[others] / U_max

            for index in starts:
                r = np.array([axes[k][i] for k, i in zip(others, index)]) + spacing * np.array([0.3, 0.2])
                found = minimize(energy_and_slope, np.clip((r - middle[others]) / half[others], -1, 1), jac=True,
                                 method='L-BFGS-B', bounds=[(-1, 1)] * 2, options={'ftol': 1e-15, 'gtol': 1e-10})
                exits.append((float(found.fun) * U_max, point(np.clip(found.x, -1, 1))))
    for energy, r in sorted(exits, key=lambda item: item[0]):
        if energy > U_max:
            break
        # the node at the exit itself, which rounding can put below it, may lie behind a crest that the grid does not see
        basin = _basin(U, centre, energy * (1 - 1e-9))
        if _way_down(trap, r_eq, r, static_energy(trap, r), basin, axes) == 'in':
            return r, energy
    return None


def find_escape_saddle(trap, r_eq, scan_range, grid_points=41, refine=True, max_iterations=50, bounds=None):
    """
    The lowest energy barrier for escape from the equilibrium r_eq out of a box around it, and the
    saddle point that sets it, as a dict

    The box is the cube of half-width scan_range [m] around r_eq, or reaches from bounds[0] to bounds[1],
    two corners [m] (e.g. the gap between two pole pieces, which the particle cannot leave).

    1. The static energy U (`static_energy`) on a grid of grid_points³ nodes (odd; r_eq is a node) gives
       the minimax energy of all 6-neighbour grid paths from r_eq to a face: the lowest level U* for
       which the connected region {U ≤ U*} around r_eq reaches a face (a bisection over the sorted node
       energies, with `scipy.ndimage.label`). The node at that level is the grid saddle.
    2. Newton's method on the analytic stiffness, r ← r + K⁻¹F, refines it, always uphill along the softest
       mode of K and downhill along the others. The result is accepted if it converges within three grid
       spacings to a point of the search volume with exactly one negative stiffness
       eigenvalue (an index-1 saddle), from which the way down leads to r_eq on one side only. A trap that
       is about to open has its saddle closer to r_eq than the next node, so the same steps also start at
       the first crests of U on the lines through r_eq along its normal modes. The saddles they lead to
       count if one way down leads to r_eq, and the other out of the box without rising above the saddle.
    3. The way out can also end on a face where the energy still rises, often through a valley that is
       narrower than the grid. So U is also minimised continuously on each face, and the lowest of these
       points counts from which a way that only goes down leads back to the region of r_eq: to come there
       takes no more than its energy.
    4. The lowest of these is the barrier, exact to the convergence of the searches. If there is none, the
       search is repeated on grids 2 and 4 times finer; if two of them do not agree within 1 % either, a
       `LevisimWarning` says that the barrier is the value of the grid, which is too high as a rule.

    If the way out ends on a face, the true barrier lies outside the box: the result is a lower bound
    ('is_lower_bound' True, no saddle). Any path out of the trap, the rays of `magnetic_trap_report`
    included, crosses an energy at least as high as the minimax, so the barrier is never above the ray
    estimate (to the resolution of the ray integration).

    refine=False gives the grid value of step 1 alone.

    Keys:

    - 'barrier' [J]: U(saddle) - U(r_eq) (or the lower bound, or the grid value if not refined)
    - 'saddle' [m]: the saddle point (None for a lower bound)
    - 'exit' [m]: the point of the face that sets a lower bound (None for a saddle)
    - 'grid_barrier' [J] and 'grid_saddle' [m]: the values of the last grid before refinement
    - 'is_lower_bound' [bool], 'refined' [bool] (whether Newton's method converged to the saddle)
    - 'saddle_stiffness_eigenvalues' [N/m]: eigenvalues of the symmetrised stiffness at the saddle
      (None for a lower bound)
    - 'direction' [·]: unit vector from r_eq to the saddle (or to the point that sets the lower bound)
    """
    grid_points = int(grid_points)
    if grid_points < 5 or grid_points % 2 == 0:
        raise ValueError(f'grid_points must be an odd number ≥ 5, not {grid_points}')
    r_eq = as_position(r_eq)
    lower, upper = _search_volume(r_eq, scan_range, bounds)
    U_eq = static_energy(trap, r_eq)

    saddle = exit_ = None
    previous = np.inf
    for n in (grid_points, 2 * grid_points - 1, 4 * grid_points - 3) if refine else (grid_points,):
        axes, centre, U = _escape_grid(trap, r_eq, lower, upper, n)
        level, node = _lowest_grid_level(U, centre)
        grid_saddle = np.array([axis[i] for axis, i in zip(axes, node)])
        on_face = any(i in (0, n - 1) for i in node)
        if not refine:
            break
        saddle = _saddle_near_node(trap, r_eq, U_eq, grid_saddle, axes, centre, U, max_iterations)
        found = saddle[1] * (1 - 1e-9) if saddle else np.inf
        saddle = _saddle_beside_equilibrium(trap, r_eq, U_eq, axes, centre, U, found, max_iterations) or saddle
        # a grid path can miss a wall between two nodes, hence the margin
        highest = max(1.1 * level, saddle[1] if saddle else 0.0)
        exit_ = _lowest_exit(trap, r_eq, U_eq, axes, centre, U, highest) if highest > 0 else None
        if saddle is not None or exit_ is not None or abs(level - previous) <= 0.01 * level:
            break
        previous = level
    else:
        warnings.warn(
            f'The escape barrier {level:.3g} J is the value of a grid with {n} nodes per axis: neither the saddle '
            f'point nor the point where the cheapest way leaves the search volume could be refined, so the true '
            f'barrier is lower as a rule. Try a smaller scan_range, or more grid_points.', LevisimWarning,
            stacklevel=user_stacklevel())

    out = {
        'barrier': level,
        'saddle': None if on_face else grid_saddle,
        'exit': grid_saddle if on_face else None,
        'grid_barrier': level,
        'grid_saddle': grid_saddle,
        'is_lower_bound': on_face,
        'refined': False,
        'saddle_stiffness_eigenvalues': None,
    }
    if saddle is not None and (exit_ is None or saddle[1] <= exit_[1]):
        out.update(barrier=saddle[1], saddle=saddle[0], exit=None, is_lower_bound=False, refined=True,
                   saddle_stiffness_eigenvalues=saddle[2])
    elif exit_ is not None:
        out.update(barrier=exit_[1], saddle=None, exit=exit_[0], is_lower_bound=True)
    elif not on_face:
        K = _total_stiffness(trap, grid_saddle)
        out['saddle_stiffness_eigenvalues'] = np.linalg.eigvalsh(0.5 * (K + K.T))
    offset = (out['exit'] if out['saddle'] is None else out['saddle']) - r_eq
    out['direction'] = offset / np.linalg.norm(offset) if np.linalg.norm(offset) > 0 else offset
    return out


def magnetic_trap_report(trap, element=None, r_guess=None, scan_range=None, trap_depth_method='saddle',
                         saddle_grid_points=41, bounds=None):
    """
    Characteristics of a trap holding a `MagneticTrap` (normally with `Gravity`, possibly with other
    elements such as a tweezer), as a dict:

    - 'equilibrium' [m]: root of the total static force (`find_static_equilibrium`, from r_guess,
      default the trap's linearisation point, after a scan of the vertical line through it)
    - 'B' [T], 'B_magnitude' [T], 'gradB' [T/m]: the field and its Jacobian there
    - 'χ_eff' [·]: the lab-frame effective susceptibility tensor; 'χ_along_B' its projection on B̂
    - 'magnetic_force' [N] and 'weight' [N] (m g, 0 without gravity) at the equilibrium
    - 'required_B_gradB' [T²/m]: μ0 ρ g divided by the magnitude of χ_along_B, the levitation condition (None without gravity)
    - 'B_gradB' [T²/m]: sign(χ)·B ∂B/∂h, with B ∂B/∂h = ½ ∂(B·B)/∂h along the upward vertical at the
      equilibrium: positive when it lifts the particle, i.e. for a diamagnet where B falls upwards (equal
      to 'required_B_gradB' when the field alone holds the weight)
    - 'levitation_margin' [·]: the largest upward magnetic force on the vertical line through the
      equilibrium (± scan_range, or inside bounds) divided by the weight; ≥ 1 means the field can hold
      the particle
    - 'stiffness' [N/m] (all static elements) and 'magnetic_stiffness' [N/m] (this element) at the
      equilibrium; 'Ω_axes' [2π·Hz] = √(K_jj/m) (nan for a non-restoring axis);
      'Ω_normal_modes' [2π·Hz] and 'normal_modes' (columns) from the eigen-decomposition of K/m;
      'stable' (all eigenvalues of K positive); 'coupling_stiffness' [N/m]: the off-diagonal part of K,
      which `Trap(linearisation_point=...)` turns into `intra_trap_couplings`
    - 'trap_depth' [J]: the energy barrier for escape from the equilibrium, by `trap_depth_method`:
      'saddle' (default) the lowest barrier over all paths out of the cube of half-width scan_range
      (or out of bounds), from the search `find_escape_saddle` (a grid of saddle_grid_points³ nodes,
      then refined); 'rays' the ray estimate below (the value of levisim before the saddle search).
      'trap_depth_direction' (unit vector towards the saddle, or along the lowest ray) and
      'trap_depth_is_lower_bound' (True if the energy still rises where the cheapest way leaves the
      search volume, so that the barrier lies beyond it) belong to the same method;
      'trap_depth_method' records it
    - 'trap_depth_rays' [J]: the smallest energy barrier along rays from the equilibrium in the ±
      normal-mode and ± vertical directions, an upper bound on the saddle-point barrier (which can lie
      off these rays); 'trap_depth_rays_direction' and 'trap_depth_rays_is_lower_bound' (True if the
      barrier along that ray lies beyond scan_range)
    - 'saddle_point' [m]: the saddle point that sets the barrier, None for a lower bound or with
      trap_depth_method='rays'; 'saddle_refined' (whether Newton's method converged to an index-1
      saddle) and 'saddle_search' (the full `find_escape_saddle` dict, or None)
    - 'eddy_damping_rates' [2π·Hz]: diagonal Γ of eddy-current damping at the equilibrium if the
      particle is a sphere of a conducting material, isotropic or not (else None)

    scan_range defaults to the field source's length_scale [m], and the search volume to the cube of
    this half-width around the equilibrium. bounds = (lower corner, upper corner) [m] gives the volume
    in the coordinates of the trap instead, which is needed where the particle cannot go everywhere
    around the equilibrium: between two pole pieces a sagging particle is nearer to the lower one.
    A ValueError is raised if the equilibrium is outside. The saddle search needs the potential
    energy of every static element (`static_energy`); if one has none, the report falls back to the
    rays and says so in 'trap_depth_method'.
    """
    from levisim.physics.fields.elements import Gravity
    if trap_depth_method not in ('saddle', 'rays'):
        raise ValueError(f"trap_depth_method must be 'saddle' or 'rays', not {trap_depth_method!r}")
    if element is None:
        elements = trap.fields_of_type(MagneticTrap)
        if not elements:
            raise ValueError('This Trap has no MagneticTrap in its fields')
        element = elements[0]
    particle = trap.bead
    scan_range = element.source.length_scale if scan_range is None else float(scan_range)
    r_guess = trap.linearisation_point if r_guess is None else as_position(r_guess)
    r_eq = find_static_equilibrium(trap, r_guess, scan_range)
    _search_volume(r_eq, scan_range, bounds)          # refuses an equilibrium outside bounds

    B = element.source.B(r_eq)
    J = element.source.gradB(r_eq)
    B_norm = float(np.linalg.norm(B))
    χ = element.susceptibility(particle)
    χ_B = element.susceptibility_along(particle, B) if B_norm > 0 else float(np.trace(χ) / 3)
    m = particle.m

    g_vec = _gravity_vector(trap)
    has_gravity = bool(trap.fields_of_type(Gravity)) and bool(np.any(g_vec))
    weight = m * float(np.linalg.norm(g_vec))
    out = {
        'equilibrium': r_eq,
        'B': B,
        'B_magnitude': B_norm,
        'gradB': J,
        'χ_eff': χ,
        'χ_along_B': χ_B,
        'magnetic_force': element.force(r_eq, 0.0, particle),
        'weight': weight,
    }
    if has_gravity:
        up = -g_vec / np.linalg.norm(g_vec)
        out['required_B_gradB'] = μ0 * particle.ρ * float(np.linalg.norm(g_vec)) / abs(χ_B)
        # Effective upward B·∇B projected through χ_eff so that B_gradB == required_B_gradB when
        # magnetic force balances gravity, for both isotropic and anisotropic (e.g. tilted graphite)
        # materials: reduces to sign(χ_B) * (up · Jᵀ B) in the isotropic limit.
        out['B_gradB'] = float((up @ (J.T @ (χ @ B))) / abs(χ_B)) if χ_B != 0.0 else 0.0
        s = np.linspace(-_ray_length(r_eq, -up, scan_range, bounds), _ray_length(r_eq, up, scan_range, bounds), 801)
        F_up = np.array([element.force(r_eq + si * up, 0.0, particle) @ up for si in s])
        out['levitation_margin'] = float(np.nanmax(F_up) / weight)
    else:
        out['required_B_gradB'] = out['B_gradB'] = out['levitation_margin'] = None

    K = _total_stiffness(trap, r_eq)
    K = 0.5 * (K + K.T)
    out['stiffness'] = K
    out['magnetic_stiffness'] = element.stiffness(r_eq, particle)
    with np.errstate(invalid='ignore'):
        out['Ω_axes'] = np.sqrt(np.diag(K) / m)
    λ, modes = np.linalg.eigh(K / m)
    with np.errstate(invalid='ignore'):
        out['Ω_normal_modes'] = np.sqrt(λ)
    out['normal_modes'] = modes
    out['stable'] = bool(np.all(λ > 0))
    coupling = K.copy()
    np.fill_diagonal(coupling, 0.0)
    out['coupling_stiffness'] = coupling

    directions = [modes[:, j] * sign for j in range(3) for sign in (1, -1)]
    if has_gravity:
        directions += [up, -up]
    depths = [(*_ray_depth(trap, r_eq, d, _ray_length(r_eq, d, scan_range, bounds)), d) for d in directions]
    depth, beyond, direction = min(depths, key=lambda item: item[0])
    out['trap_depth_rays'] = depth
    out['trap_depth_rays_direction'] = direction
    out['trap_depth_rays_is_lower_bound'] = beyond
    out['trap_depth'] = depth
    out['trap_depth_direction'] = direction
    out['trap_depth_is_lower_bound'] = beyond
    out['trap_depth_method'] = 'rays'
    out['saddle_point'] = None
    out['saddle_refined'] = False
    out['saddle_search'] = None
    if trap_depth_method == 'saddle':
        try:
            saddle = find_escape_saddle(trap, r_eq, scan_range, grid_points=saddle_grid_points, bounds=bounds)
        except NotImplementedError as error:
            out['trap_depth_method'] = f'rays (no saddle search: {error})'
        else:
            out['saddle_search'] = saddle
            out['trap_depth'] = saddle['barrier']
            out['trap_depth_direction'] = saddle['direction']
            out['trap_depth_is_lower_bound'] = saddle['is_lower_bound']
            out['trap_depth_method'] = 'saddle'
            out['saddle_point'] = saddle['saddle']
            out['saddle_refined'] = saddle['refined']

    out['eddy_damping_rates'] = None
    if getattr(particle.material, 'is_conductor', False):
        try:
            out['eddy_damping_rates'] = EddyCurrentDamping(element.source, r_eq).damping_rates(particle)
        except NotImplementedError:
            pass  # EddyCurrentDamping is written for a sphere only
    return out


def magnetic_trap_report_str(report):
    """A `magnetic_trap_report` dict as a printable summary"""
    from levisim.core.units import Hz, μm
    r = report
    lines = [
        f'  equilibrium = {np.array2string(r["equilibrium"] / μm, precision=4)} μm',
        f'  |B| = {r["B_magnitude"]:.4g} T, χ_eff along B = {r["χ_along_B"]:.4g}',
    ]
    if r['required_B_gradB'] is not None:
        lines.append(
            f'  levitation: sign(χ)·B∂B/∂h = {r["B_gradB"]:.5g} T²/m (needed {r["required_B_gradB"]:.5g} T²/m), '
            f'margin = {r["levitation_margin"]:.4g}'
        )
    lines.append(f'  Ω_axes/2π = {np.array2string(r["Ω_axes"] / Hz, precision=5)} Hz')
    lines.append(f'  normal modes Ω/2π = {np.array2string(r["Ω_normal_modes"] / Hz, precision=5)} Hz, stable = {r["stable"]}')
    method = r.get('trap_depth_method', 'rays')
    if method == 'saddle':
        lines.append(
            f'  trap depth = {r["trap_depth"]:.4g} J = {r["trap_depth"] / kB:.4g} K·kB'
            + (' (lower bound: no saddle within the scan range)' if r['trap_depth_is_lower_bound'] else
               f' (saddle at {np.array2string(r["saddle_point"] / μm, precision=4)} μm)')
        )
        lines.append(
            f'  ray estimate ≈ {r["trap_depth_rays"]:.4g} J = {r["trap_depth_rays"] / kB:.4g} K·kB'
            + (' (lower bound)' if r['trap_depth_rays_is_lower_bound'] else '')
        )
    else:
        lines.append(
            f'  trap depth ≈ {r["trap_depth"]:.4g} J = {r["trap_depth"] / kB:.4g} K·kB'
            + (' (lower bound)' if r['trap_depth_is_lower_bound'] else '')
        )
    if r['eddy_damping_rates'] is not None:
        lines.append(f'  eddy-current damping Γ/2π = {np.array2string(r["eddy_damping_rates"] / Hz, precision=4)} Hz')
    return '\n'.join(lines)
