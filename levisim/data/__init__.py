"""
levisim.data
============
A module to handle the data of the time trace produced by simulation or experiment
"""

__all__ = [
    'Simulation',
    'Experiment',
    'Trace',
    'TracePair',
]

from levisim.data.experiment import Experiment
from levisim.data.trace import Trace, TracePair


def __getattr__(name):
    """Lazily resolve deprecated `Simulation` to break the `data <-> simulation` import cycle."""
    if name == 'Simulation':
        from levisim.data.simulation import Simulation
        globals()['Simulation'] = Simulation
        return Simulation
    raise AttributeError(f'module {__name__!r} has no attribute {name!r}')
