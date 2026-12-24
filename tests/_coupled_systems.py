"""
Small systems with every kind of coupling and damping of `MultiTrap`, for the tests that compare its calculation methods
"""
import numpy as np

from levisim.core.units import Hz, kHz
from levisim.multiphysics.multitrap import MultiTrap
from levisim.multiphysics.utils.shelf import (
    DEFAULT_cavity_kwargs,
    DEFAULT_gas_kwargs,
    OFF_NODE_toy_params_pairs,
    PHASE_DEPENDENT_toy_params,
)

# around the resonances of x and y (298 to 307.5 kHz) at both signs of the frequency, and that of z (30.5 kHz)
FREQUENCIES = np.concatenate([np.arange(-309.2, -262, 5.9), np.arange(24, 36, 2.3), np.arange(262, 312, 3.7)]) * kHz

# {name: (number of traps, axes per trap, toy parameters)}
COUPLED_SYSTEMS = {
    'unequal tweezer phases': (2, 2, PHASE_DEPENDENT_toy_params),
    'x, y and z of a bead coupled': (1, 3, OFF_NODE_toy_params_pairs),
    'x and y of a bead coupled, unequal phases': (2, 2, dict(PHASE_DEPENDENT_toy_params, toy_gxy=-12*kHz)),
    'non-reciprocal between beads': (2, 2, dict(
        PHASE_DEPENDENT_toy_params, g_direct={('x1', 'x2'): (3*kHz, -1*kHz), ('y1', 'x2'): 2*kHz},
    )),
    'two non-reciprocal pairs': (4, 1, dict(
        PHASE_DEPENDENT_toy_params, g_direct={('x1', 'x2'): (3*kHz, -1*kHz), ('x3', 'x4'): (-2*kHz, 4*kHz)},
    )),
    'a damping for each motion': (2, 2, dict(
        PHASE_DEPENDENT_toy_params, use_Γ_formula=False, Γjn_dict={'x1': 100*Hz, 'y1': 300*Hz, 'x2': 700*Hz, 'y2': 1500*Hz},
    )),
}


def coupled_system(name, **kwargs):
    num_traps, axes, toy_params = COUPLED_SYSTEMS[name]
    return MultiTrap(
        num_traps=num_traps, Cartesian_axes_per_trap=axes, toy_params=toy_params, ω_range=FREQUENCIES,
        gas_kwargs=DEFAULT_gas_kwargs, cavity_kwargs=DEFAULT_cavity_kwargs, load_in_power_series=True, **kwargs,
    )
