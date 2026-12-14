"""
levisim.multiphysics.utils
==========================
A module for helpful utilities for plotting and analysing multiphysics
"""

# Every submodule below declares its own __all__, so these wildcard imports have a
# bounded, declared surface. __all__ here restates that surface, so `from levisim.multiphysics.utils import *`
# and dir() agree and a reader can see what the package exports without opening each file.
__all__ = [
    'DEFAULT_cavity_kwargs',
    'DEFAULT_gas_kwargs',
    'DEFAULT_Ω_model_pairs',
    'OFF_NODE_toy_params_equal_spacing',
    'FORTRAN_Ω_model_equal_spacing_simple',
    'DEFAULT_Ω_model_equal_spacing_simple',
    'DEFAULT_Ω_model_equal_spacing',
    'DEFAULT_ω_range',
    'FORTRAN_toy_params',
    'FORTRAN_Ω_model_pairs',
    'FORTRAN_ω_range',
    'OFF_NODE_toy_params_equal_spacing_simple',
    'OFF_NODE_toy_params_pairs',
    'PHASE_DEPENDENT_toy_params',
    'PHASE_EQUAL_toy_params',
    'animate_spectra',
    'calculate_phonons_and_temperatures_from_PSD',
    'calculate_spectra_across_y_range_for_one_frame',
    'calculate_spectra_for_all_frames',
    'display_gif',
    'generate_heatmap_animation_frames',
    'generate_slices_animation_frames',
    'latex_ω_units',
    'spectrum_type_to_latex',
    'spectrum_type_to_units',
    'title_string_for_one_frame',
]

from levisim.multiphysics.utils.animations import *
from levisim.multiphysics.utils.shelf import *


def __getattr__(name):
    """
    Forwards the lazily-built `shelf` fixtures (PEP 562)

    `FORTRAN_8x2`, `PHASE_EQUAL_xy_dict` and `PHASE_DEPENDENT_xy_dict` are built on first
    access rather than at import time, so they are not re-exported by the `import *` above.
    Forwarding them here keeps `from levisim.multiphysics.utils import FORTRAN_8x2` working as it always did.
    """
    from levisim.multiphysics.utils import shelf
    if name in shelf._LAZY_ATTRIBUTES:
        return getattr(shelf, name)
    raise AttributeError(f'module {__name__!r} has no attribute {name!r}')
