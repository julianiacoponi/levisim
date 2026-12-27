"""
Ready-made parameter sets and MultiTrap fixtures (defaults, the Fortran comparison system, off-node
and phase-dependent systems), built on first use

NOTE on linear stability: not every preset has a steady state. With this module's
DEFAULT_gas_kwargs and DEFAULT_cavity_kwargs (MultiTrap.is_stable, max Re λ of the drift matrix;
docs/concepts/stability.md has a table, for the constructor-default cavity too):

- FORTRAN_toy_params (8×2) and PHASE_EQUAL_toy_params (1×2 to 4×2) are stable.
- PHASE_DEPENDENT_toy_params is stable for 1×2 and 2×2, and unstable for 3×2 (Re λ = +626 /s at
  290.7 kHz) and 4×2 (+8705 /s at 281.3 kHz): unequal tweezer phases make the cavity-mediated
  coupling non-reciprocal. With the closer-to-resonance Cavity() defaults 2×2 is unstable too.
- OFF_NODE_toy_params_pairs is unstable with two or more particles (2×2: +574 /s at 301.0 kHz).
- every OFF_NODE preset with three axes per particle (N×3) is statically unstable: toy_gz = 170 kHz
  pulls the slow z motion (Ωz = Ωx/10) through zero frequency (a real eigenvalue, Re λ ~ +4e5 /s).
- the physical defaults with the built-in tweezer phases (0°, 90°, 20°, ...) are unstable for 2×2
  (+2677 /s at 134.92 kHz) and 3×2; a second-tweezer phase outside 54.4°-125.6° (mod 180°), e.g.
  φn_dict={2: 30*degrees}, makes the 2×2 system stable.

MultiTrap issues a LevisimWarning when it builds an unstable system; its spectra are then formal.
"""

import numpy as np
from copy import copy
from functools import lru_cache

from levisim.core.constants import π
from levisim.core.units import (
    degrees,
    metre, cm,
    second,
    kHz,
    mbar,
    K,
)
from levisim.multiphysics.multitrap import MultiTrap, ΩModel


__all__ = [
    # latex
    'latex_ω_units',

    # default
    'DEFAULT_ω_range',
    'DEFAULT_cavity_kwargs',
    'DEFAULT_gas_kwargs',
    'DEFAULT_Ω_model_pairs',
    'OFF_NODE_toy_params_equal_spacing',
    'FORTRAN_Ω_model_equal_spacing_simple',
    'DEFAULT_Ω_model_equal_spacing_simple',
    'DEFAULT_Ω_model_equal_spacing',

    # to match the fortran code
    'FORTRAN_ω_range',
    'FORTRAN_Ω_model_pairs',
    'FORTRAN_toy_params',

    # for off-node tests (including z-axis and mech-mech-couplings)
    'OFF_NODE_toy_params_pairs',
    'OFF_NODE_toy_params_equal_spacing_simple',

    # with phase dependence
    'PHASE_EQUAL_toy_params',
    'PHASE_DEPENDENT_toy_params',
]

# NOTE: 'FORTRAN_8x2', 'PHASE_EQUAL_xy_dict' and 'PHASE_DEPENDENT_xy_dict' are deliberately
# absent from __all__ above. They are built lazily by the module __getattr__ at the bottom of
# this file, and `from ... import *` resolves every name in __all__ eagerly - which would
# construct all 17 MultiTrap instances again and defeat the point. They remain accessible as
# attributes (`shelf.FORTRAN_8x2`, `from levisim import FORTRAN_8x2`, etc.).

latex_ω_units = {
    +2: r'[($2\pi\cdot$Hz)$^{\mathregular{2}}$]',
    +1: r'[$2\pi\cdot$Hz]',
    -1: r'[($2\pi\cdot$Hz)$^{\mathregular{-1}}$]',
    -2: r'[($2\pi\cdot$Hz)$^{\mathregular{-2}}$]',
}


####################################################################################################
# Default setup kwargs
# --------------------------------------------------------------------------------------------------
# vth = 500 m/s is the round "speed of air" of the legacy Fortran code (fortran/3DEQRom.f90 in the
# initial commits: "v = speed of air=500 m/s") that levisim was first built to reproduce, kept so the
# default MultiTrap numbers stay unchanged. It is a legacy value, not a measured or fitted one: the
# Maxwell-Boltzmann mean speed of air at 300 K is √(8 kB T/π m_air) ≈ 469 m/s, so these defaults damp
# (Γth, and the gas-damping matrices of every particle shape) 6.7% more than Gas(P, T) alone would.
DEFAULT_gas_kwargs = dict(
    P=1e-6*mbar,
    T=300*K,
    vth=500*metre/second,
)
DEFAULT_cavity_kwargs = dict(
    Δ=-450*kHz,
    L=0.96*cm,
    Finesse=40_000,
    θhom=π/4,
)


# mimics fortran code
# NOTE: the Ω_model dicts below are built from levisim.multiphysics.multitrap.ΩModel (the one
# implementation of the frequency models); .as_toy_params() gives the dict form that is splatted
# into the toy_params dicts, so these names keep their previous values
FORTRAN_Ω_model_pairs = ΩModel(
    'pairs',
    Ω_first=312*kHz,
    Ω_intrapair_gap=1.5*kHz,
    Ω_interpair_gap=15*kHz,
).as_toy_params()
FORTRAN_toy_params = dict(
    **FORTRAN_Ω_model_pairs,
    toy_gx=-40*kHz,
    toy_gy=-40*kHz,
    Γ_formula='fortran',
)

FORTRAN_Ω_model_equal_spacing_simple = ΩModel(
    'equal spacing: simple',
    Ω_start=312*kHz,
    Ω_gap=7*kHz,
).as_toy_params()


# for mimicking trapping away from the node
DEFAULT_Ω_model_pairs = ΩModel(
    'pairs',
    Ω_first=305*kHz,
    Ω_intrapair_gap=2.5*kHz,
    Ω_interpair_gap=7*kHz,
).as_toy_params()
DEFAULT_Ω_model_equal_spacing = ΩModel(
    'equal spacing',
    Ω_mid=275*kHz,
    Ω_span=50*kHz,
).as_toy_params()
DEFAULT_Ω_model_equal_spacing_simple = ΩModel(
    'equal spacing: simple',
    Ω_start=305*kHz,
    Ω_gap=7*kHz,
).as_toy_params()


# NOTE: off-node presets - unstable with two or more particles (pairs), and statically unstable with
# three axes per particle (the z optical spring exceeds Ωz); see the module docstring
OFF_NODE_coupling_and_phase_params = dict(
    toy_gx=-40*kHz,
    toy_gy=-40*kHz,
    # non-zero z and mech-mech couplings
    toy_gz=+170*kHz,

    toy_gxy=-2*kHz,
    toy_gxz=-15*kHz,
    toy_gyz=-15*kHz,

    # on-off 45 degree phase difference
    φ_odd_n=0*degrees,
    φ_even_n=45*degrees,
)

OFF_NODE_toy_params_pairs = dict(
    **DEFAULT_Ω_model_pairs,
    **OFF_NODE_coupling_and_phase_params,
    # toy_gx=-40*kHz,
    # toy_gy=-40*kHz,
    # # non-zero z and mech-mech couplings
    # toy_gz=+170*kHz,

    # toy_gxy=-2*kHz,
    # toy_gxz=-15*kHz,
    # toy_gyz=-15*kHz,

    # # on-off 45 degree phase difference
    # φ_odd_n=0*degrees,
    # φ_even_n=45*degrees,
)
OFF_NODE_toy_params_equal_spacing = dict(
    **DEFAULT_Ω_model_equal_spacing,
    toy_gx=-40*kHz,
    toy_gy=-40*kHz,
    # non-zero z and mech-mech couplings
    toy_gz=+170*kHz,

    toy_gxy=-2*kHz,
    toy_gxz=-15*kHz,
    toy_gyz=-15*kHz,

    # on-off 45 degree phase difference
    φ_odd_n=0*degrees,
    φ_even_n=45*degrees,
)
OFF_NODE_toy_params_equal_spacing_simple = dict(
    **DEFAULT_Ω_model_equal_spacing_simple,
    toy_gx=-40*kHz,
    toy_gy=-40*kHz,
    # non-zero z and mech-mech couplings
    toy_gz=+170*kHz,

    toy_gxy=-2*kHz,
    toy_gxz=-15*kHz,
    toy_gyz=-15*kHz,

    # on-off 45 degree phase difference
    φ_odd_n=0*degrees,
    φ_even_n=45*degrees,
)

PHASE_EQUAL_toy_params = dict(
    **DEFAULT_Ω_model_pairs,
    gjn_dict=dict(
        x1=-40*kHz,
        y1=-39*kHz,

        x2=-38*kHz,
        y2=-37*kHz,

        x3=-36*kHz,
        y3=-35*kHz,

        x4=-34*kHz,
        y4=-33*kHz,
    ),
    φn_dict={
        1: 0*degrees,
        2: 0*degrees,
        3: 0*degrees,
        4: 0*degrees,
    },
)
# NOTE: unstable for 3×2 and 4×2 (non-reciprocal cavity coupling between unequal phases); see the
# module docstring
PHASE_DEPENDENT_toy_params = copy(PHASE_EQUAL_toy_params)
PHASE_DEPENDENT_toy_params['φn_dict'] = {
    1: 0*degrees,
    2: 30*degrees,
    3: 60*degrees,
    4: 90*degrees,
}

####################################################################################################
# `MultiTrap` instances
# --------------------------------------------------------------------------------------------------
FORTRAN_ω_range = np.arange(0, 400, 0.5) * kHz
DEFAULT_ω_range = np.arange(250, 320 + 0.05, 0.05) * kHz

PHASE_SYSTEMS = [
    '1×2',
    '2×2',
    '3×2',
    '4×2',
]


####################################################################################################
# Lazily-built `MultiTrap` instances
# --------------------------------------------------------------------------------------------------
# NOTE: these used to be built at module import time. Because the __init__ files re-export this
# module with `import *`, that meant a plain `import levisim` constructed 17 MultiTrap instances
# and read power-series pickle files from notebooks/, which are not part of the repo - so the
# import failed outright on a fresh clone. They are now built on first access and cached.
# --------------------------------------------------------------------------------------------------
@lru_cache(maxsize=None)
def _build_FORTRAN_8x2():
    """
    Builds the 8-trap, 2-Cartesian-axis system that mimics the fortran code
    """
    return MultiTrap(
        num_traps=8,
        Cartesian_axes_per_trap=2,
        ω_range=FORTRAN_ω_range,
        gas_kwargs=DEFAULT_gas_kwargs,
        cavity_kwargs=DEFAULT_cavity_kwargs,
        toy_params=FORTRAN_toy_params,
    )


@lru_cache(maxsize=None)
def _build_phase_xy_dict(phase_dependent):
    """
    Builds the {system: {phase sign convention: MultiTrap}} dictionary for the x-y systems

    phase_dependent=False uses PHASE_EQUAL_toy_params, True uses PHASE_DEPENDENT_toy_params.
    """
    toy_params = PHASE_DEPENDENT_toy_params if phase_dependent else PHASE_EQUAL_toy_params
    xy_dict = {}
    for system in PHASE_SYSTEMS:
        N, d = (int(_) for _ in system.split('×'))
        xy_dict[system] = {}
        for sign in [+1, -1]:
            xy_dict[system][sign] = MultiTrap(
                num_traps=N,
                Cartesian_axes_per_trap=d,
                ω_range=DEFAULT_ω_range,
                gas_kwargs=DEFAULT_gas_kwargs,
                cavity_kwargs=DEFAULT_cavity_kwargs,
                toy_params=toy_params,
                tweezer_phase_sign_convention=sign,
                load_in_power_series=N * d <= 6,
            )
    return xy_dict


# maps each lazily-built module attribute to the function that builds it
_LAZY_ATTRIBUTES = {
    'FORTRAN_8x2': _build_FORTRAN_8x2,
    'PHASE_EQUAL_xy_dict': lambda: _build_phase_xy_dict(phase_dependent=False),
    'PHASE_DEPENDENT_xy_dict': lambda: _build_phase_xy_dict(phase_dependent=True),
}


def __getattr__(name):
    """
    Builds the heavy `MultiTrap` fixtures on first attribute access (PEP 562)

    Python calls this only for names not already in the module globals, so once a fixture has
    been built it is cached in globals() and this function is not consulted for it again.
    """
    if name not in _LAZY_ATTRIBUTES:
        raise AttributeError(f'module {__name__!r} has no attribute {name!r}')
    value = _LAZY_ATTRIBUTES[name]()
    globals()[name] = value
    return value


def __dir__():
    """
    Includes the lazily-built fixtures in dir(), which __getattr__ alone would hide
    """
    return sorted(set(globals()) | set(_LAZY_ATTRIBUTES))
