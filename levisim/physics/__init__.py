"""
levisim.physics
===============
A module to handle all the physics involved in levitation
"""


__all__ = [
    'Bead',
    'Casimir',
    'Cavity',
    'Coulomb',
    'Cylinder',
    'DarkFocusTweezer',
    'Disk',
    'Dumbbell',
    'EddyCurrentDamping',
    'Ellipsoid',
    'Feedback',
    'FocalExpansion',
    'FocussingOptics',
    'ForceElement',
    'Gas',
    'Gravity',
    'HarmonicPotential',
    'Interaction',
    'Kick',
    'MagneticTrap',
    'Material',
    'MeissnerImagePlane',
    'MissingOpticalFieldError',
    'NewtonianGravity',
    'OpticalBinding',
    'Particle',
    'PaulTrap',
    'PhotonRecoil',
    'RefractiveIndexTable',
    'Rod',
    'Sphere',
    'Spheroid',
    'TabulatedParticle',
    'Trap',
    'Tweezer',
    'UniformElectricField',
    'VectorialTweezer',
    'coherent_scattering',
    'cross_check_kick_indices',
    'find_kicks',
    'gas_damping',
    'generate_kick_list',
    'materials',
    'mie',
    'polarisation_matrix',
    'rotation',
]


from levisim.physics import coherent_scattering, gas_damping, materials, mie, rotation
from levisim.physics.bead import Bead
from levisim.physics.cavity import Cavity
from levisim.physics.dark_focus import DarkFocusTweezer
from levisim.physics.fields import (
    EddyCurrentDamping,
    Feedback,
    ForceElement,
    Gravity,
    HarmonicPotential,
    MagneticTrap,
    MeissnerImagePlane,
    PaulTrap,
    PhotonRecoil,
    UniformElectricField,
)
from levisim.physics.focal_expansion import FocalExpansion, polarisation_matrix
from levisim.physics.focussing_optics import FocussingOptics
from levisim.physics.gas import Gas
from levisim.physics.interactions import (
    Casimir,
    Coulomb,
    Interaction,
    NewtonianGravity,
    OpticalBinding,
)
from levisim.physics.kick import (
    Kick,
    cross_check_kick_indices,
    find_kicks,
    generate_kick_list,
)
from levisim.physics.material import Material, RefractiveIndexTable
from levisim.physics.particle import Particle, Sphere
from levisim.physics.shapes import Cylinder, Disk, Dumbbell, Ellipsoid, Rod, Spheroid
from levisim.physics.tabulated import TabulatedParticle
from levisim.physics.trap import MissingOpticalFieldError, Trap
from levisim.physics.tweezer import Tweezer
from levisim.physics.vectorial_tweezer import VectorialTweezer
