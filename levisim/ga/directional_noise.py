"""
A directional noise bath as linear maps on the x-y plane

J. M. H. Gosling, A. Pontin, J. H. Iacoponi, P. F. Barker and T. S. Monteiro, *Sensing directional
noise baths in levitated optomechanics*, Phys. Rev. Research 6, 013129 (2024).

In levisim's free-space model the bead feels an isotropic thermal force of spectral density S_th
and a white force of density β² S_th along one direction u in the x-y plane. In the Euclidean
algebra of that plane:

    u = R x R~,  R = exp(-ψ e_xy / 2)         the direction, x turned through ψ by a rotor
    D = S_th (1 + β² u (u|·))                 force noise: the identity plus one dyad
    χ(ω) = Σ_j χ_j(ω) e_j (e_j|·)             the response, diagonal in the trap axes
    S(ω) = χ* D χᵀ                            the spectral map of the displacement

S(ω) is a Hermitian map on vectors. Its real symmetric part is an ellipse, whose tilt is set by
the co-spectrum C_xy = Re S_xy; its antisymmetric part is a bivector on e_xy, the sense in
which the motion in that band circulates (its coefficient is levisim's quad-spectrum Q_xy = -Im S_xy). Mirroring
the force direction, ψ → -ψ, leaves S_xx and S_yy unchanged and reverses both the tilt and the
circulation: the PSDs cannot tell the quadrant of the force, the cross-spectrum can.
"""
import numpy as np
from numga import Algebra, NumpyContext, stack

__all__ = [
    'plane', 'mv', 'Vector', 'force_direction', 'force_noise_map', 'susceptibility_map',
    'spectral_map', 'cross_spectrum', 'circulation', 'motion_ellipse', 'covariance_map',
]

plane = Algebra('x+y+')
_context = NumpyContext(plane, dtype=np.complex128)
mv = _context.multivector
Vector = plane.gatype.vector()
_axes = stack((mv.x, mv.y))


def force_direction(ψ):
    """
    The unit vector at angle ψ from x towards y, by turning x with the rotor exp(-ψ e_xy / 2)
    """
    rotor = (mv.xy * (-0.5 * np.asarray(ψ))).exp()
    return rotor >> mv.x


def force_noise_map(Sth, β, ψ):
    """
    The force noise as a map on vectors, D = S_th (1 + β² u (u|·)): two-sided, in N²/Hz
    """
    u = force_direction(ψ)
    return Sth * (Vector + β**2 * (u * (u | Vector)))


def susceptibility_map(trap, ω, conjugate=False):
    """
    χ(ω) = Σ_j χ_j(ω) e_j (e_j|·) with levisim's χ_j = 1/(m (Ω_j² - ω² + iΓ_j ω)), batched over ω
    [m/N]
    """
    theory = trap.theory
    χ = np.stack([theory.χx(np.asarray(ω)), theory.χy(np.asarray(ω))], axis=-1)
    if conjugate:
        χ = np.conj(χ)
    dyads = _axes * (_axes | Vector)                 # [2] Vector <- Vector
    return (χ * dyads).sum(axis=-1)


def spectral_map(trap, ω, one_sided=None):
    """
    S(ω) = χ* D χᵀ, the spectral density of the x-y displacement as a map on vectors, batched over
    ω: e_i | S(e_j) is levisim's S_ij(ω). One-sided (twice the two-sided density, for ω > 0) when
    `trap.theory` is, which is levisim's default.
    [m²/Hz]
    """
    one_sided = trap.theory.one_sided if one_sided is None else one_sided
    D = (2 if one_sided else 1) * force_noise_map(trap.Sth, trap.β, trap.ψ)
    χ = susceptibility_map(trap, ω)
    return susceptibility_map(trap, ω, conjugate=True)(D(χ))


def _matrix(S):
    """The 2x2 coefficient matrix [..., out, in] of a map on vectors"""
    return S.kernel


def cross_spectrum(S):
    """
    S_xy = x | S(y), complex: levisim's `SpectralDensityTheory.Sxy`
    [m²/Hz]
    """
    return (mv.x | S(mv.y)).kernel[..., 0]


def circulation(S):
    """
    The bivector part of the spectral map, ½ Σ_j e_j ∧ S(e_j) = -i Im S_xy e_xy, returned as the
    real coefficient -Im S_xy: levisim's quad-spectrum Q_xy (`SpectralDensityTheory.Qxy`)
    [m²/Hz]
    """
    bivector = 0.5 * (_axes ^ S[..., None](_axes)).sum(axis=-1)
    return np.imag(bivector.kernel[..., 0])


def motion_ellipse(S):
    """
    The ellipse of the symmetric part of S: (semi-major, semi-minor, tilt) with the semi-axes the
    square roots of its eigenvalues [m/√Hz] and the tilt of the major axis from x [rad]
    """
    matrix = np.real(_matrix(S))
    matrix = 0.5 * (matrix + np.swapaxes(matrix, -1, -2))
    values, vectors = np.linalg.eigh(matrix)
    major = vectors[..., :, 1]
    tilt = np.arctan2(major[..., 1], major[..., 0])
    tilt = (tilt + np.pi / 2) % np.pi - np.pi / 2
    return np.sqrt(np.clip(values[..., 1], 0, None)), np.sqrt(np.clip(values[..., 0], 0, None)), tilt


def covariance_map(trap, num_points=800_001):
    """
    The equal-time covariance of the displacement, ∫ S(ω) dω/2π of the one-sided density over ω > 0, as a real
    symmetric 2x2 matrix: the ellipse of the cloud the bead draws in the x-y plane
    [m²]
    """
    ω = np.linspace(0.0, 6 * max(trap.Ωx, trap.Ωy), num_points)
    matrix = np.real(_matrix(spectral_map(trap, ω, one_sided=True)))
    return np.trapezoid(matrix, ω, axis=0) / (2 * np.pi)
