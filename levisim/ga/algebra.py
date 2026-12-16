"""
The spacetime algebra of levisim.ga: fields, the directions they act along, and how the two pair

Signature (x+, y+, z+, t-), numga's `STA`. Every quantity has a grade and an orientation fixed by
how it is constructed (numga's articles "Why orientation" and "Complementarity"):

    Covector    Vector+        wavefronts, gradients, the planes x, y, z, t that read a coordinate
    Field       Bivector+      the electromagnetic field: three magnetic planes, three electric ones
    Rate        Bivector+      a rate of turning, the generator of a rotation (spatial planes)
    Direction   Antivector-    positions, displacements, dipole moments, forces: what is carried
    Excitation  Antibivector-  what a medium answers a field with; also every patch a field is read on
    Torque      Antibivector-  the patch swept by an axis in time: what pairs with a Rate to give power

An electric field is never a vector here. It is the part of the Field on the planes that contain
time, and an observer reads it along a direction by pairing the field with the patch which that
direction sweeps out in time:

    E along d   =  field & (d & time)                    Scalar+
    ZH on a plane  =  field & plane.dual()               Scalar+

All scalar measurements have that form, an extrinsic factor & an intrinsic one, and need no metric.
The metric of spacetime enters once, in the vacuum's constitutive map from a field to its
excitation, `vacuum = Field.dual()`, and everything quadratic follows from the pair::

    (field & excitation) / 2                             minus the Lagrangian, ½((ZH)² - E²)
    (field & field) / 2                                  E·ZH, an intrinsic scalar: a mirror reverses it
    stress_energy(field, excitation)                     the map from a spacetime direction to the
                                                         current of energy and momentum along it

Time-harmonic fields are complex phasors with the convention exp(-iωt) of levisim's
`FocussingOptics`: the context is complex, and the physical field at phase φ = ωt is
`snapshot(field, φ)` = Re(field exp(-iφ)). The phasor's i turns the field in time and is kept apart
from the geometry. Fields are in V/m with the magnetic planes carrying ZH (Z the wave impedance;
ZH = cB in vacuum), so energy densities come out in V²/m², to be multiplied by ε.

Coordinates enter once, in `direction` and `faraday`, and leave once, through the readings
`components`, `electric` and `magnetic`.
"""
import numpy as np
from numga import Algebra, NumpyContext, stack
from numga.algebras import STA

__all__ = [
    'STA', 'context', 'mv', 'Covector', 'Field', 'Excitation', 'Event', 'Direction', 'Rate', 'Torque',
    'time', 'axes', 'covectors', 'magnetic_planes', 'swept_planes', 'patches', 'torque_patches',
    'field_along', 'vacuum', 'electric_part', 'magnetic_part', 'electric_direction',
    'direction', 'covector', 'components', 'faraday', 'polarisability', 'dipole_energy', 'electric', 'magnetic', 'conjugate', 'snapshot',
    'stress_energy', 'invariants', 'mean_invariants', 'energy_flow', 'mean_energy_flow', 'mean_flux', 'spin', 'spin_patch',
]

ga = STA
context = NumpyContext(ga, dtype=np.complex128)
mv = context.multivector
_space = Algebra('x+y+z+')

Covector = ga.gatype.vector()                                        # Vector+
Field = ga.gatype.bivector()                                         # Bivector+
Excitation = ga.gatype.antibivector()                                # Antibivector-
Event = ga.gatype.antivector()                                       # Antivector-
# Positions, dipole moments and forces are spatial directions: antivectors orthogonal to time.
Direction = Covector.derive.within(_space).derive.dual               # Antivector-
Rate = Field.derive.within(_space)                                   # Bivector+
Torque = Rate.derive.dual                                            # Antibivector-

# The lab observer's direction in time pairs to one with t, because t squares to minus one.
time = -mv.t.dual()                                                  # [] Antivector-
covectors = stack((mv.x, mv.y, mv.z))                                # [3] Vector+
axes = covectors.dual()                                              # [3] Antivector-
magnetic_planes = stack((mv.yz, mv.zx, mv.xy))                       # [3] Bivector+
# Worldsheet patches read the electric components, spatial patches the magnetic ones.
swept_planes = axes & time                                           # [3] Antibivector-
patches = magnetic_planes.dual()                                     # [3] Antibivector-
# The patch an axis sweeps in time is also what a rate of turning about that axis pairs with.
torque_patches = patches                                             # [3] Antibivector-

# The field whose electric reading along every direction is that direction's own component.
field_along = (Direction & time).dual()                              # Field+ <- Direction-
# The vacuum answers a field with its dual; this is where the metric enters.
vacuum = Field.dual()                                                # Excitation- <- Field+
# The observer's split: reflecting in t reverses the planes that contain time and keeps the rest.
_reflected = mv.t * Field * mv.t.inverse()                           # Field+ <- Field+
magnetic_part = (Field + _reflected) / 2                             # Field+ <- Field+
electric_part = (Field - _reflected) / 2                             # Field+ <- Field+
# The direction along which a field's electric readings are largest: `field_along`, undone.
electric_direction = (axes * (Field & swept_planes)).sum(axis=-1)    # Direction- <- Field+


def direction(values):
    """
    Cartesian components (..., 3) enter as a spatial direction (`[...] Antivector-`): a position
    [m], a dipole moment [C·m], a force [N]
    """
    return (axes * np.asarray(values, dtype=complex)).sum(axis=-1)


def covector(values):
    """
    Cartesian components (..., 3) enter as a spatial covector (`[...] Vector+`): a wavefront normal
    or wavevector [1/m], a polarisation plane, a gradient
    """
    return (covectors * np.asarray(values, dtype=complex)).sum(axis=-1)


def components(d):
    """
    The coordinate planes x, y, z read a direction (`[...] Antivector-`) back as components (..., 3)
    """
    return (covectors & d[..., None]).to_array()


def faraday(E, ZH):
    """
    The field (`[...] Bivector+`) whose electric readings along x, y, z are E and whose readings on
    the planes yz, zx, xy are ZH, both (..., 3)
    [V/m]
    """
    E, ZH = np.broadcast_arrays(np.asarray(E, dtype=complex), np.asarray(ZH, dtype=complex))
    return field_along(direction(E)) + (magnetic_planes * ZH).sum(axis=-1)


def electric(field):
    """
    The electric readings of a field along x, y and z, (..., 3): `field & (axes & time)`
    [V/m]
    """
    return (field[..., None] & swept_planes).to_array()


def magnetic(field):
    """
    The readings of a field on the spatial patches of yz, zx and xy, (..., 3): ZH
    [V/m]
    """
    return (field[..., None] & patches).to_array()


def conjugate(element):
    """The complex conjugate of a phasor (the same motion run backwards in time): not a geometric operation"""
    return mv(element.gatype, np.conj(element.kernel))


def snapshot(field, phase):
    """
    The real field (`[...] Bivector+`) at phase φ = ωt of the optical cycle, Re(field exp(-iφ));
    `phase` broadcasts against the shape of `field`
    """
    turned = (field + mv(Field, np.zeros(6))).kernel * np.exp(-1j * np.asarray(phase))[..., None]
    return mv(Field, np.real(turned).astype(complex))


def polarisability(α):
    """
    An isotropic particle answers a field with a dipole moment along its electric direction: the
    duality map (`Antivector- <- Bivector+`) from the field to the dipole it induces
    [C·m per V/m]
    """
    return α * electric_direction


def dipole_energy(field, dipole):
    """
    The reading of a field on the patch that a dipole sweeps in time, `field & (dipole & time)`:
    E·p. Minus a quarter of its real part, with the conjugate field, is the cycle-averaged energy
    of an induced dipole.
    [J]
    """
    return (field & (dipole & time)).to_array()


def stress_energy(field, excitation):
    """
    The Minkowski stress-energy map (`[...] Antivector- <- Antivector-`) sends a spacetime direction
    to the current of energy and momentum that `field` and `excitation` carry along it
    """
    negative_lagrangian = (field & excitation) / 2                   # [...] Scalar+
    return negative_lagrangian * Event - ((Event & field) ^ excitation)


def invariants(field):
    """
    The two invariants of a real field: E² - (ZH)², minus the pairing of the field with its vacuum
    excitation, and 2 E·ZH, the pairing of the field with itself, which is an intrinsic scalar and
    changes sign in a mirror. Both vanish for a plane wave.
    [V²/m²]
    """
    lagrangian = -(field & vacuum(field)).to_array()
    handed = (field & field).to_array()
    return np.real(lagrangian), np.real(handed)


def mean_invariants(field):
    """
    Cycle averages of the two invariants for a phasor: ½(E·E* - ZH·ZH*) and Re(E·ZH*)
    [V²/m²]
    """
    other = conjugate(field)
    return -0.5 * np.real((field & vacuum(other)).to_array()), 0.5 * np.real((field & other).to_array())


def energy_flow(field):
    """
    (u, S) of a real field: the energy current that the stress-energy map sends the observer's time
    direction to, read by the slice t (u = ½(E² + (ZH)²)) and by the planes x, y, z (S = E × ZH)
    [V²/m²]
    """
    current = Covector & stress_energy(field, vacuum(field))        # [...] Scalar+ <- (Vector+, Antivector-)
    return _flow_of(current)


def mean_energy_flow(field):
    """
    Cycle-averaged (u, S) of a phasor, from the stress-energy map of the field with the excitation
    of its conjugate: ¼(E·E* + ZH·ZH*) and ½ Re(E × ZH*)
    [V²/m²]
    """
    current = Covector & stress_energy(field, vacuum(conjugate(field)))
    u, S = _flow_of(current)
    return 0.5 * u, 0.5 * S


def mean_flux(field, wavefront):
    """
    The cycle-averaged energy crossing a surface whose crossing direction is the covector
    `wavefront` (`[...] Vector+`): the observer's energy current read by that plane, ½ Re(E × ZH*)·n
    [V²/m²]
    """
    current = Covector & stress_energy(field, vacuum(conjugate(field)))   # [...] Scalar+ <- (Vector+, Antivector-)
    return 0.5 * np.real(current(wavefront, time).to_array())


def _flow_of(current):
    u = current(mv.t, time).to_array()
    S = np.stack([current(covectors[i], time).to_array() for i in range(3)], axis=-1)
    return np.real(u), np.real(S)


def spin_patch(field):
    """
    The patch (`[...] Antibivector-`) that the electric direction of a phasor sweeps as it turns
    through the optical cycle: the join of the conjugate direction with the direction. It is
    intrinsic, like every angular momentum, and imaginary for a real sense of turning.
    """
    along = electric_direction(field)                                # [...] Antivector-
    return conjugate(along) & along


def spin(field):
    """
    The sense and size of the turning of the electric field, read by the planes yz, zx, xy:
    Im(E* × E) as components (..., 3), proportional to the electric spin density of the light
    [V²/m²]
    """
    return np.imag((magnetic_planes & spin_patch(field)[..., None]).to_array())
