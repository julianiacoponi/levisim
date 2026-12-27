"""
Step-like impulses (Kick) on the levitated bead
"""

import warnings

import numpy as np

from levisim.core.constants import c
from levisim.core.warnings import LevisimWarning, user_stacklevel
from levisim.core.units import (
    degrees,
    fN,
    keV,
    ms,
    ns,
)
from levisim.physics.fields.base import ForceElement

__all__ = [
    'Kick',
    'generate_kick_list',
    'cross_check_kick_indices',
    'find_kicks',
]


class Kick(ForceElement):
    """
    Step-like impulses on the levitated bead

    Kicks are given to a `Trap` (kicks=[...]) and act in the simulators; the kicks in a measured
    kick-monitor trace are found by `find_kicks`.

    As a `ForceElement`, a kick is a constant force F0 (cos θ, sin θ, 0) in the x-y plane during
    start ≤ t < end, with F0 = K·pth/duration and pth the gas's thermal momentum. Kicks that overlap
    add up. The simulators apply the kick force averaged over each time step (`Trap.kick_impulse`), so
    a kick delivers the momentum K·pth for any start, duration and time step, also when it is much
    shorter than a step.

    Keyword arguments (defaults in brackets)::

        start [0]: start time [s]
        duration [100 ns]: length of the pulse, > 0 [s]
        K [10]: momentum given to the bead, in units of the gas's thermal momentum pth = m·vth
        θ [45°]: direction in the x-y plane, from x towards y [rad]
    """

    simulation_group = 'kick'
    _ALLOWED_KWARGS = frozenset({'start', 'duration', 'K', 'θ'})

    def __init__(
        self,
        **kwargs,
    ) -> None:
        unknown = set(kwargs) - self._ALLOWED_KWARGS
        if unknown:
            raise TypeError(f'Kick() got unexpected keyword argument(s): {sorted(unknown)}')
        self.start = kwargs.get('start', 0.0*ms)
        self.duration = kwargs.get('duration', 100*ns)
        if not np.isfinite(self.start):
            raise ValueError(f'Kick start must be a finite time [s], not {self.start}')
        if not (np.isfinite(self.duration) and self.duration > 0):
            raise ValueError(
                f'Kick duration must be positive and finite [s], not {self.duration}; for an instantaneous '
                f'kick use a duration shorter than the time step (the momentum K·pth is the same)'
            )

        self.K = kwargs.get('K', 10)  # multiple of the gas's thermal momentum pth = m.vth
        self.θ = kwargs.get('θ', 45*degrees)

        # set these in the simulation loop, once comparison to a gas molecule momentum can be made
        self.p = None
        self.F0 = None
        self.Fx = None
        self.Fy = None

    @property
    def end(self):
        """End of the pulse, start + duration [s]"""
        return self.start + self.duration

    @property
    def info(self):
        """
        Prints information on the Kick instance
        """
        print(self.info_str)

    @property
    def info_str(self):
        """
        String describing the Kick instance. F0, Fx, Fy and p are n/a until the kick has acted in a
        `Trap`, whose gas gives the thermal momentum pth
        """
        F0 = f'{self.F0 / fN:.1f} fN' if self.F0 is not None else 'n/a'
        Fx = f'{self.Fx / fN:.1f} fN' if self.Fx is not None else 'n/a'
        Fy = f'{self.Fy / fN:.1f} fN' if self.Fy is not None else 'n/a'

        p = f'{self.p:.5e} kg·m/s' if self.p is not None else 'n/a'
        p_keVc = f'{self.p / (keV/c):.1f} keV/c' if self.p is not None else 'n/a'
        return (
            f'Kick(id={id(self)}'
            f'\n    start = {self.start / ms:.6f} ms'
            f'\n    end = {self.end / ms:.6f} ms'
            f'\n    duration = {self.duration / ms:.6f} ms'
            f'\n    K = {self.K :.1f}'
            f'\n    θ = {self.θ / degrees:.1f}°'
            f'\n    F0 = {F0}'
            f'\n    Fx = {Fx}'
            f'\n    Fy = {Fy}'
            f'\n    p = {p}'
            f'\n    p = {p_keVc}'
            f'\n)'
        )
    def is_active(self, t):
        """Whether the kick acts at time t, start ≤ t < end"""
        return self.start <= t < self.end

    def force(self, r, t, particle, gas=None):
        """
        F0 (cos θ, sin θ, 0) while the kick is active, else zero, with F0 = K·pth/duration and pth
        the thermal momentum of `gas` (needed; a Trap passes its own)
        [N]
        """
        if not self.is_active(t):
            return np.zeros(3)
        if gas is None:
            raise ValueError('Kick.force needs the gas: its momentum is K times the gas thermal momentum pth')
        F0 = self.K * gas.pth / self.duration
        return np.array([F0 * np.cos(self.θ), F0 * np.sin(self.θ), 0.0])

    def stiffness(self, r0=None, particle=None):
        """
        Zero: a kick does not depend on position
        [N/m]
        """
        return np.zeros((3, 3))

    def __repr__(self):
        return f'Kick(start={self.start}, duration={self.duration}, K={self.K}, θ={self.θ})'


def _per_kick_values(values, num_kicks, name):
    """
    Returns `values` as a list of length num_kicks: a scalar (int, float or numpy scalar) is repeated,
    a sequence must already have num_kicks entries
    """
    if np.ndim(values) == 0:
        return [values for _ in range(num_kicks)]
    values = list(values)
    if len(values) != num_kicks:
        raise ValueError(f'{name} has {len(values)} entries, expected {num_kicks}')
    return values


def generate_kick_list(
    num_kicks=None,
    starts=None,
    durations=None,
    strengths=None,  # multiple of the thermal gas momentum
    angles=None,  # radians in x-y plane
):
    """
    Provides a list of Kicks that can be assigned to the kicks attribute of a Trap instance

    starts [s], durations [s], strengths (`Kick.K`) [·] and angles (`Kick.θ`) [rad] are each one number
    for all kicks or a sequence of num_kicks numbers; all four are needed. Without num_kicks the list
    is empty.
    """
    if num_kicks is None:
        return []

    num_kicks = int(num_kicks)
    starts = _per_kick_values(starts, num_kicks, 'starts')
    durations = _per_kick_values(durations, num_kicks, 'durations')
    strengths = _per_kick_values(strengths, num_kicks, 'strengths')
    angles = _per_kick_values(angles, num_kicks, 'angles')

    return [
        Kick(
            start=starts[ii],
            duration=durations[ii],
            K=strengths[ii],
            θ=angles[ii],
        )
        for ii in range(num_kicks)
    ]


def cross_check_kick_indices(indices_a, indices_b, tolerance=10):
    """
    Indices of indices_a that have a partner in indices_b within ±tolerance samples (sorted)
    Used by find_kicks to flag detections that only one of its two methods finds.
    [samples]
    """
    indices_b = np.sort(np.asarray(indices_b))
    confirmed = [
        i for i in np.sort(np.asarray(indices_a))
        if len(indices_b) and np.min(np.abs(indices_b - i)) <= tolerance
    ]
    return np.array(confirmed, dtype=int)


def _largest_pulses(score, height, n, tolerance):
    """
    (indices, starts) of the n pulses with the largest positive `score`, in order of time; fewer if
    there are no more

    Each search takes the sample i of the largest score with the whole pulse around it: the samples at
    which `height` exceeds height[i]/2, with gaps of at most `tolerance` samples. The pulse, and
    `tolerance` samples on either side of it, are left out of the following searches.
    """
    score = np.array(score, dtype=float)
    pulses = []
    for _ in range(n):
        i = int(np.argmax(score))
        if not score[i] > 0:
            break
        above = np.flatnonzero(height > height[i] / 2)
        runs = np.split(above, np.flatnonzero(np.diff(above) > tolerance) + 1)
        start, stop = next((run[0], run[-1]) for run in runs if run[0] <= i <= run[-1])
        score[max(0, start - tolerance):stop + tolerance + 1] = 0
        pulses.append((i, start))
    return np.array(sorted(pulses), dtype=int).reshape(-1, 2).T


def find_kicks(
    kick_trace,
    number_of_kicks_to_look_for,
    plot=True,
    tolerance=10,
):
    """
    Finds the times of the n largest kicks of either sign in a kick-monitor trace, by two methods:
    1. the largest distances from the baseline (the median of the trace), and 2. the steepest rises
    away from it (the last sample before the largest step). A kick may last any number of samples, and
    counts once: samples above half its height with gaps of at most `tolerance` samples belong to the
    same kick, and kicks closer than that are not told apart. The kicks must fill less than half of
    the trace.
    Issues a LevisimWarning if fewer than n kicks start where a steepest rise is (see
    cross_check_kick_indices, ±tolerance samples).
    Returns (kick_times, kick_times_2, kick_voltages) for methods 1 and 2, each in order of time and
    with fewer than n entries if the trace holds fewer kicks.
    [s, s, units of the trace]
    """
    n = number_of_kicks_to_look_for

    height = np.abs(kick_trace.values - np.median(kick_trace.values))
    kick_indices, kick_starts = _largest_pulses(height, height, n, tolerance)
    # the baseline before the first sample, for a kick that the trace starts with
    rises = np.diff(height, prepend=0.0)
    kick_indices_2 = np.maximum(_largest_pulses(rises, height, n, tolerance)[0] - 1, 0)

    confirmed = cross_check_kick_indices(kick_starts, kick_indices_2, tolerance)
    if len(confirmed) < n:
        warnings.warn(
            f'find_kicks: only {len(confirmed)} of {n} kicks were found by both the max and the steepest-rise '
            f'sorting (within {tolerance} samples); the others may be spurious or missing',
            LevisimWarning, stacklevel=user_stacklevel(),
        )

    kick_times = kick_trace.time_array[kick_indices]
    kick_times_2 = kick_trace.time_array[kick_indices_2]
    kick_voltages = kick_trace.values[kick_indices]

    if plot:
        import matplotlib.pyplot as plt
        for kick_time, kick_voltage in zip(kick_times, kick_voltages):
            plt.vlines(kick_time, 0, kick_voltage)

        plt.plot(0, 0, '-')
        plt.plot(np.max(kick_trace.time_array), 0, '-')
        plt.plot(kick_times, kick_voltages, 'x', label='largest distances from the median')
        plt.plot(kick_times_2, kick_trace.values[kick_indices_2], 'x', label='steepest rises')
        plt.title(f'Looking for {n} kicks...')
        plt.legend()
        plt.show()

    return kick_times, kick_times_2, kick_voltages
