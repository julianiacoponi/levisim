"""
A directional noise bath: a covariance is a map from readouts to displacements

J. M. H. Gosling, A. Pontin, J. H. Iacoponi, P. F. Barker and T. S. Monteiro, *Sensing directional
noise baths in levitated optomechanics*, Phys. Rev. Research 6, 013129 (2024).

In levisim's free-space model the bead feels an isotropic thermal force of spectral density S_th
and a white force of density β² S_th along one direction u in the x-y plane. Displacements and
forces are carried directions (`Antivector-`); the detector's quadrants are readouts, the planes
x and y (`Vector+`). A noise is then what the articles of numga call a covariance: a map from a
readout to a direction, whose pairing with a second readout is the correlation of the two.

    u = R >> x,  R = exp(-ψ xy / 2)             the force direction, the axis x turned through ψ
    D = S_th (dual + β² u (· & u))              force noise: the metric's map plus one dyad
    χ(ω) = Σ_j χ_j(ω) axis_j (covector_j & ·)   the response, a map from a force to a displacement
    S(ω) = χ*(D(χ.adjugate()))                  the displacement noise: D carried forward by χ

`x & S(y)` is levisim's S_xy(ω). The metric of the plane enters once, in the isotropic part of D;
the response and its adjugate carry the noise forward without it.

The thermal force is isotropic for a sphere in a gas. A body of another shape feels a different drag,
and so a different noise, along x and y, and so does a charge between noisy electrodes. Then the two
axes have densities S_x and S_y of their own, and the isotropic part of D gives way to two dyads:

    D = Σ_j S_j axis_j (· & axis_j) + β² S_th u (· & u)

S(ω) is Hermitian. Its real symmetric part is an ellipse, whose tilt is set by the co-spectrum
C_xy = Re S_xy; its antisymmetric part is the sense in which the motion in that band circulates
(levisim's quad-spectrum Q_xy = -Im S_xy). Mirroring the force direction, ψ → -ψ, leaves S_xx and
S_yy unchanged and reverses both the tilt and the circulation: the PSDs cannot tell the quadrant
of the force, the cross-spectrum can. Asking which readout has the greatest variance, as the
ellipse does, needs a rule for comparing readouts: the metric of the plane, named where it is used.
"""
import numpy as np
from numga import Algebra, NumpyContext, stack

__all__ = [
    'plane', 'mv', 'Readout', 'Direction', 'covectors', 'axes', 'force_direction', 'force_noise_map',
    'susceptibility_map', 'spectral_map', 'readings', 'cross_spectrum', 'circulation', 'motion_ellipse', 'covariance_map',
]

plane = Algebra('x+y+')
_context = NumpyContext(plane, dtype=np.complex128)
mv = _context.multivector
Readout = plane.gatype.vector()                                      # Vector+
Direction = plane.gatype.antivector()                                # Antivector-
covectors = stack((mv.x, mv.y))                                      # [2] Vector+
axes = covectors.dual()                                              # [2] Antivector-


def force_direction(ψ):
    """
    The unit direction (`[...] Antivector-`) at angle ψ from x towards y: the axis x turned by the
    rotor exp(-ψ xy / 2)
    """
    turn = (mv.xy * (-0.5 * np.asarray(ψ))).exp()                     # [...] Even+
    return turn >> axes[0]


def force_noise_map(Sth, β, ψ, S_axes=None):
    """
    The force noise (`Antivector- <- Vector+`), S_th (dual + β² u (· & u)): two-sided, in N²/Hz. With
    `S_axes` = (S_x, S_y) the noise that has no direction of its own is Σ_j S_j axis_j (· & axis_j)
    instead of S_th dual
    """
    u = force_direction(ψ)                                            # [] Antivector-
    undirected = Sth * Readout.dual() if S_axes is None else (np.asarray(S_axes) * (axes * (Readout & axes))).sum(axis=-1)
    return undirected + β**2 * Sth * (u * (Readout & u))


def susceptibility_map(trap, ω, conjugate=False):
    """
    The response (`[...] Antivector- <- Antivector-`) from a force to a displacement, diagonal in
    the trap axes, with levisim's χ_j = 1/(m (Ω_j² - ω² + iΓ_j ω)), batched over ω
    [m/N]
    """
    theory = trap.theory
    χ = np.stack([theory.χx(np.asarray(ω)), theory.χy(np.asarray(ω))], axis=-1)
    if conjugate:
        χ = np.conj(χ)
    dyads = axes * (covectors & Direction)                           # [2] Antivector- <- Antivector-
    return (χ * dyads).sum(axis=-1)


def spectral_map(trap, ω, one_sided=None):
    """
    S(ω) = χ*(D(χ.adjugate())) (`[...] Antivector- <- Vector+`), the spectral density of the x-y
    displacement, batched over ω: `covector_i & S(covector_j)` is levisim's S_ij(ω), with the force
    noise that `trap.theory` counts along each axis: the gas, and elements such as noisy electrodes.
    One-sided (twice the two-sided density, for ω > 0) when `trap.theory` is, which is levisim's default.
    [m²/Hz]
    """
    theory = trap.theory
    one_sided = theory.one_sided if one_sided is None else one_sided
    S_axes = np.array([theory.Sffx - theory.Sdirx, theory.Sffy - theory.Sdiry])    # what is left without the directed force
    D = (2 if one_sided else 1) / (2 if theory.one_sided else 1) * force_noise_map(theory.Sth, trap.β, trap.ψ, S_axes)       # Antivector- <- Vector+
    χ = susceptibility_map(trap, ω)                                               # [...] Antivector- <- Antivector-
    return susceptibility_map(trap, ω, conjugate=True)(D(χ.adjugate()))


def readings(S):
    """
    The four readings `covector_i & S(covector_j)` of a noise map, (..., 2, 2): levisim's S_ij
    """
    return (covectors[:, None] & S[..., None, None](covectors[None, :])).to_array()


def cross_spectrum(S):
    """
    S_xy = `x & S(y)`, complex: levisim's `SpectralDensityTheory.Sxy`
    [m²/Hz]
    """
    return (mv.x & S(mv.y)).to_array()


def circulation(S):
    """
    The antisymmetric part of the noise map, ½ (x & S(y) - y & S(x)) = i Im S_xy, returned as the
    real number -Im S_xy: levisim's quad-spectrum Q_xy (`SpectralDensityTheory.Qxy`)
    [m²/Hz]
    """
    return -np.imag(0.5 * ((mv.x & S(mv.y)) - (mv.y & S(mv.x))).to_array())


def motion_ellipse(S):
    """
    The ellipse of the symmetric part of S: (semi-major, semi-minor, tilt) with the semi-axes the
    square roots of its extreme variances [m/√Hz] and the tilt of the major axis from x [rad].
    Readouts are compared by the Euclidean metric of the plane, in which x and y are unit readouts.
    """
    matrix = np.real(readings(S))
    matrix = 0.5 * (matrix + np.swapaxes(matrix, -1, -2))
    values, vectors = np.linalg.eigh(matrix)
    major = vectors[..., :, 1]
    tilt = np.arctan2(major[..., 1], major[..., 0])
    tilt = (tilt + np.pi / 2) % np.pi - np.pi / 2
    return np.sqrt(np.clip(values[..., 1], 0, None)), np.sqrt(np.clip(values[..., 0], 0, None)), tilt


def covariance_map(trap, num_points=8_001):
    """
    The equal-time covariance of the displacement, ∫ S(ω) dω/2π of the one-sided density over
    ω > 0, as its four real readings (2, 2): the ellipse of the cloud the bead draws in the plane.
    Uses a sinh-mapped peak-refined frequency grid around Ω_x and Ω_y so high-Q resonances (e.g.
    at 1e-6 mbar with no feedback) are integrated accurately without stepping over the peaks.
    [m²]
    """
    Ω_max = max(float(trap.Ωx), float(trap.Ωy))
    Γ_max = max(float(trap.Γx), float(trap.Γy))
    ω_max = max(50.0 * Ω_max, Ω_max + 500.0 * Γ_max)
    n_side = max(251, int(num_points) // 5)
    grids = [np.linspace(0.0, 6.0 * Ω_max, max(501, n_side))]
    for Ω, Γ in ((float(trap.Ωx), float(trap.Γx)), (float(trap.Ωy), float(trap.Γy))):
        hw = max(0.5 * Γ, 1e-12 * max(Ω, 1.0))
        u_lo = np.linspace(0.0, np.arcsinh(Ω / hw), n_side)
        u_hi = np.linspace(0.0, np.arcsinh((ω_max - Ω) / hw), n_side)
        grids.append(Ω - hw * np.sinh(u_lo))
        grids.append(Ω + hw * np.sinh(u_hi))
    ω = np.unique(np.clip(np.concatenate(grids), 0.0, ω_max))
    return np.trapezoid(np.real(readings(spectral_map(trap, ω, one_sided=True))), ω, axis=0) / (2 * np.pi)
