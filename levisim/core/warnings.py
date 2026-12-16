"""
LevisimWarning: the category of the warnings levisim issues through Python's `warnings` module

Conditions the user should act on (an unstable system, a non-finite spectrum, a model used outside
its validity) are issued as a LevisimWarning, so they are shown by default, can be filtered, e.g.
``warnings.filterwarnings('ignore', category=LevisimWarning)``, and tested with ``pytest.warns``.
The logger (levisim.core.logger) carries only DEBUG/INFO diagnostics and ERROR records before raising.
"""

__all__ = [
    'LevisimWarning',
]


class LevisimWarning(UserWarning):
    """A condition the user should know about: the result may be unphysical or inaccurate"""
