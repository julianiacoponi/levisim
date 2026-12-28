"""
levisim.ga: the fields of levisim written in geometric algebra, on numga

numga (https://github.com/EelcoHoogendoorn/numga, https://numga.org) provides multivectors and the
linear maps between them (extensors) on NumPy, each typed by grade and by orientation. This
subpackage restates eleven pieces of levisim's physics in that language, in the style of numga's
articles on orientation and complementarity, and checks each against the existing vector-calculus
code. Fields, rates and readouts are extrinsic; positions, dipoles, forces, torques and states are
intrinsic; and every scalar is one of the first kind paired with one of the second.

    algebra              the types of the spacetime algebra and the pairings between them
    tweezer_focus        the focussed tweezer field as three weighted fields, and the trap it makes
    coherent_scattering  the bead's dipole field, the cavity standing wave and their pairing
    directional_noise    the directed force and the covariance map it produces, read by two readouts
    array_modes          an array in one cavity mode: a diagonal stiffness plus one dyad of the light's readout
    dark_focus           the bottle beam as one paraxial plane wave with a two-mode envelope
    paul_trap            the rf saddle as a quadric, and stability from one linear map
    diamagnetic          a field of planes, the moment it induces, and the slope of their pairing
    optical_binding      two particles in each other's dipole fields, and the net force on the pair
    libration            the torque of light on an anisotropic particle as an intrinsic patch
    gravity_entanglement two masses coupled by gravity: a generator and the state it carries, in Cl(3, 2)

numga is an optional dependency: `pip install "levisim[ga]"`. Nothing else in levisim imports this
subpackage, so levisim works unchanged without it. See levisim/ga/README.md for the mathematics.
"""
try:
    import numga  # noqa: F401
except ImportError as error:  # pragma: no cover - exercised only without the optional dependency
    raise ImportError(
        'levisim.ga needs numga (geometric algebra with extensors) and Python 3.11 or newer: '
        'pip install "levisim[ga]", or pip install numga'
    ) from error

from levisim.ga import (  # noqa: E402,F401
    algebra, array_modes, coherent_scattering, dark_focus, diamagnetic, directional_noise, gravity_entanglement, libration,
    optical_binding, paul_trap, tweezer_focus,
)

__all__ = [
    'algebra', 'array_modes', 'coherent_scattering', 'dark_focus', 'diamagnetic', 'directional_noise', 'gravity_entanglement', 'libration',
    'optical_binding', 'paul_trap', 'tweezer_focus',
]
