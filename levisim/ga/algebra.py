"""
The spacetime algebra used by levisim.ga, and the observer split of the Faraday bivector

Signature (x+, y+, z+, t-), numga's `STA`. In the lab frame, a spatial direction a is carried by the
relative vector a·(e_i e_t), a timelike bivector, and the electromagnetic field is one bivector

    F = E + I·ZH,        I = e_x e_y e_z e_t,   I² = -1

where E [V/m] sits on the timelike planes (xt, yt, zt) and ZH [V/m] (Z the wave impedance of the
medium; ZH = cB in vacuum) sits on the spatial planes (yz, zx, xy) = I·(xt, yt, zt). Everything
levisim computes from the two vector fields follows from products of F:

    F²          = (E² - (ZH)²) + 2 (E·ZH) I      the two Lorentz invariants
    ½ F e_t F   = S - u e_t                      energy density u and energy flow S (times ε)
    ½ (E E* - E* E) = E ∧ E*                     the plane and sense in which E rotates (spin)

Time-harmonic fields are complex phasors with the convention exp(-iωt) of levisim's
`FocussingOptics`: the context is complex, and the physical field at phase φ = ωt is
`snapshot(F, φ)` = Re(F exp(-iφ)). The imaginary unit i of the phasor is kept apart from the
pseudoscalar I: i turns the field in time, I turns electric into magnetic.
"""
import numpy as np
from numga import NumpyContext, stack
from numga.algebras import STA

__all__ = [
    'STA', 'context', 'mv', 'Bivector', 'I', 'time', 'electric_planes', 'magnetic_planes',
    'electric_part', 'magnetic_part', 'faraday', 'relative', 'electric', 'magnetic', 'conjugate',
    'snapshot', 'invariants', 'mean_invariants', 'energy_flow', 'mean_energy_flow',
    'relative_wedge', 'spin',
]

context = NumpyContext(STA, dtype=np.complex128)
mv = context.multivector
Bivector = STA.gatype.bivector()

# the lab observer's time direction, the pseudoscalar, and the two triples of planes
time = mv.t
I = mv.xyzt
electric_planes = stack((mv.xt, mv.yt, mv.zt))   # relative vectors: a spatial direction swept through time
magnetic_planes = stack((mv.yz, mv.zx, mv.xy))   # = I * electric_planes

# observer split as two linear maps on bivectors (extensors): F = electric_part(F) + magnetic_part(F)
electric_part = -(Bivector.commutator(time) ^ time)
magnetic_part = Bivector - electric_part


def faraday(E, ZH):
    """
    The Faraday bivector F = E + I·ZH from Cartesian component arrays of shape (..., 3)
    [V/m]
    """
    E, ZH = np.broadcast_arrays(np.asarray(E, dtype=complex), np.asarray(ZH, dtype=complex))
    # numga orders the bivector blades of STA as (yz, zx, xy, xt, yt, zt)
    return mv.bivector(np.concatenate([ZH, E], axis=-1))


def relative(a):
    """
    A spatial vector with components a (..., 3) as a relative vector a_i e_i e_t (a field with ZH = 0)
    """
    return faraday(a, np.zeros(3))


def _coefficients(F):
    """The six bivector coefficients (yz, zx, xy, xt, yt, zt) of F, whatever subspace numga narrowed it to"""
    return (F + mv.bivector(np.zeros(6, dtype=complex))).kernel


def electric(F):
    """
    Cartesian components (..., 3) of the electric part of F
    [V/m]
    """
    return _coefficients(F)[..., 3:]


def magnetic(F):
    """
    Cartesian components (..., 3) of ZH, the magnetic part of F
    [V/m]
    """
    return _coefficients(F)[..., :3]


def conjugate(F):
    """Complex conjugate of the phasor (the field run backwards in time), not a geometric operation"""
    return mv.bivector(np.conj(_coefficients(F)))


def snapshot(F, phase):
    """
    The real field at phase φ = ωt of the optical cycle, Re(F exp(-iφ))
    phase: scalar or array broadcastable against the batch shape of F
    """
    coefficients = _coefficients(F) * np.exp(-1j * np.asarray(phase))[..., None]
    return mv.bivector(np.real(coefficients).astype(complex))


def _scalar_and_pseudoscalar(even):
    """(grade 0, grade 4) coefficients of an even multivector"""
    kernel = (even + mv.scalar_pseudoscalar(np.zeros(2, dtype=complex))).kernel
    return kernel[..., 0], kernel[..., 1]


def invariants(F):
    """
    The two Lorentz invariants of a real field, read off F² = (E² - (ZH)²) + 2 (E·ZH) I
    Both vanish for a plane wave: light is a null bivector
    [V²/m²]
    """
    scalar, pseudoscalar = _scalar_and_pseudoscalar(_even_part(F * F))
    return np.real(scalar), np.real(pseudoscalar)


def _even_part(product):
    """Grades 0 and 4 of a product of two bivectors (grade 2 is their commutator)"""
    return product.select_subspace(STA.subspace.scalar_pseudoscalar())


def mean_invariants(F):
    """
    Cycle averages of the two invariants for a phasor F: ½ Re(F F*) on grades 0 and 4, that is
    ½ (E·E* - ZH·ZH*) and Re(E·ZH*)
    [V²/m²]
    """
    scalar, pseudoscalar = _scalar_and_pseudoscalar(_even_part(F * conjugate(F)))
    return 0.5 * np.real(scalar), 0.5 * np.real(pseudoscalar)


def _flow_components(vector):
    """(u, S) from the vector S - u e_t"""
    kernel = (vector + mv.vector(np.zeros(4, dtype=complex))).kernel
    return -np.real(kernel[..., 3]), np.real(kernel[..., :3])


def energy_flow(F):
    """
    (u, S) of a real field from the energy-momentum vector ½ F e_t F = S - u e_t:
    u = ½ (E² + (ZH)²) and S = E × ZH, to be multiplied by ε (so that εu is J/m³ and ε v S is W/m²)
    [V²/m²]
    """
    return _flow_components((F * time * F).select_subspace(STA.subspace.vector()) * 0.5)


def mean_energy_flow(F):
    """
    Cycle-averaged (u, S) of a phasor: ¼ Re(F e_t F*) = ¼ (E·E* + ZH·ZH*) and ½ Re(E × ZH*)
    [V²/m²]
    """
    return _flow_components((F * time * conjugate(F)).select_subspace(STA.subspace.vector()) * 0.25)


def relative_wedge(a, b):
    """
    a ∧ b of two relative vectors: the spatial plane they span, I·(a × b), as half their commutator
    """
    return a.commutator(b)


def spin(F):
    """
    The bivector Im(E* ∧ E): the plane in which the electric field vector turns during the optical
    cycle, with the area of its polarisation ellipse (times 2/π) as magnitude.
    Returned as the Cartesian components (yz, zx, xy) of that plane, equal to Im(E* × E) and so
    proportional to the electric spin density of the light.
    [V²/m²]
    """
    E = electric_part(F)
    plane = relative_wedge(conjugate(E), E)
    return np.imag(magnetic(plane))
