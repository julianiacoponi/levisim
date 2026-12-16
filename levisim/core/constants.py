"""
Physical constants (CODATA 2022) and the properties of air used throughout levisim

The constants are literals, not imported from scipy.constants, whose CODATA edition depends on the
installed scipy (CODATA 2018 up to scipy 1.14): the JS web labs (``levisim/web/static``), the GA page
(``docs/ga/js``) and the Fortran engine (``fortran/src/constants.f90``) carry the same digits, and
tests/test_core_constants_units.py checks that they do.
"""

from math import pi as π

ħ = 1.0545718176461565e-34  # Planck's reduced constant h/2π, h = 6.62607015e-34 exact [J·s]
c = 299792458.0  # speed of light, exact [m/s]
kB = 1.380649e-23  # Boltzmann constant, exact [J/K]
e = 1.602176634e-19  # elementary charge, exact [C]
u = 1.66053906892e-27  # atomic mass constant [kg]
ε0 = 8.8541878188e-12  # vacuum permittivity [F/m]
μ0 = 1.25663706127e-6  # vacuum permeability [H/m]
G = 6.6743e-11  # Newtonian constant of gravitation [m³/(kg·s²)]
g = 9.80665  # standard acceleration of gravity, exact [m/s²]
zero_Celsius = 273.15  # 0 °C [K]
Avogadro = 6.02214076e23  # Avogadro constant, exact [1/mol]

absolute_zero = -zero_Celsius  # 0 K in °C
T_lab = 21.5 - absolute_zero  # gas temperature (actual lab temperature) [K]

# physical constants of air as a gas
d_air = 0.372e-9  # diameter of air molecule [m]
ξ_air = 18.27e-6  # viscosity of air [kg/m/s] = [Pa·s]
m_air = 4.8e-26  # mass of air molecule [kg]

# number of photons contributing to noise / the dynamic part of a photon field
shot_noise = 0

# positions of beads in a cavity standing wave
# as a phase Φ, where Φ/2π = x0/λ
antinode, halfnode, node = 0, π/4, π/2
# Φ = k·x0
# k = 2π/λ
# Φ = (antinode, halfnode, node)
# x0 = (0, 0.125, 0.25)λ


# ------------------------------------------------------------------
# Public names exported by this module (G is imported by name only: `from levisim import *` and
# `from levisim.core import *` do not bind it, as notebooks use G for other things).
# ------------------------------------------------------------------
__all__ = [
    'Avogadro',
    'T_lab',
    'absolute_zero',
    'antinode',
    'c',
    'd_air',
    'e',
    'g',
    'halfnode',
    'kB',
    'm_air',
    'node',
    'shot_noise',
    'u',
    'zero_Celsius',
    'ħ',
    'ε0',
    'μ0',
    'ξ_air',
    'π',
]
