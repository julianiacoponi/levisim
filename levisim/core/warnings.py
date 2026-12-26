"""
LevisimWarning: the category of the warnings levisim issues through Python's `warnings` module

Conditions the user should act on (an unstable system, a non-finite spectrum, a model used outside
its validity) are issued as a LevisimWarning, so they are shown by default, can be filtered, e.g.
``warnings.filterwarnings('ignore', category=LevisimWarning)``, and tested with ``pytest.warns``.
The logger (levisim.core.logger) carries only DEBUG/INFO diagnostics and ERROR records before raising.
"""

import math
import sys

__all__ = [
    'LevisimWarning',
]


class LevisimWarning(UserWarning):
    """A condition the user should know about: the result may be unphysical or inaccurate"""


def user_stacklevel():
    """
    The `stacklevel` with which a ``warnings.warn`` in the calling function points at the first line
    outside levisim (and its Fortran bindings), for a warning that the user's code reaches directly as
    well as through other parts of levisim
    """
    frame, level = sys._getframe(1), 1
    while frame.f_back is not None and frame.f_globals.get('__name__', '').split('.')[0] in ('levisim', 'levisim_fortran'):
        frame, level = frame.f_back, level + 1
    return level


def rounded_down(value, digits=2):
    """
    A positive number as text with `digits` significant digits, for a message that recommends "at most" this value: rounded
    down, so that the number that the user reads and types is small enough itself
    """
    unit = 10.0**(math.floor(math.log10(value)) + 1 - digits)
    return f'{math.floor(value / unit * (1 + 1e-12)) * unit:.{digits}g}'
