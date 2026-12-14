"""
levisim.ga: the fields of levisim written in geometric algebra, on numga

numga (https://github.com/EelcoHoogendoorn/numga, https://numga.org) provides multivectors and the
linear maps between them (extensors) on NumPy. This subpackage restates ten pieces of levisim's
physics in that language and checks each against the existing vector-calculus code:

    tweezer_focus        the focussed tweezer field as one Faraday bivector F = E + I·ZH
    coherent_scattering  the bead's dipole radiation, the cavity standing wave and their overlap
    directional_noise    the directed stochastic force and the x-y spectral map it produces
    array_modes          an array in one cavity mode: a diagonal map plus one dyad, and its bright mode
    dark_focus           the bottle beam as a paraxial null bivector with a two-mode envelope
    paul_trap            the rf quadrupole as a reflection, and stability from one linear map
    diamagnetic          levitation in the square of a linear field map, against gravity
    optical_binding      two particles in each other's dipole fields, and the net force on the pair
    libration            the torque of light on an anisotropic particle as a bivector

numga is an optional dependency: `pip install "levisim[ga]"`. Nothing else in levisim imports this
subpackage, so levisim works unchanged without it. See levisim/ga/README.md for the mathematics.
"""
try:
    import numga  # noqa: F401
except ImportError as error:  # pragma: no cover - exercised only without the optional dependency
    raise ImportError(
        'levisim.ga needs numga (geometric algebra with extensors): pip install "levisim[ga]", '
        'or pip install numga'
    ) from error

from levisim.ga import (  # noqa: E402,F401
    algebra, array_modes, coherent_scattering, dark_focus, diamagnetic, directional_noise, libration, optical_binding, paul_trap,
    tweezer_focus,
)

__all__ = [
    'algebra', 'array_modes', 'coherent_scattering', 'dark_focus', 'diamagnetic', 'directional_noise', 'libration', 'optical_binding',
    'paul_trap', 'tweezer_focus',
]
