"""
General helpers: pickling, time arrays and slices, signal filtering, square roots of noise covariances,
and state versions for caches
"""

import itertools
import pickle

import numpy as np

from levisim.core.logger import logger
from levisim.core.units import kiloHz, megaHz


__all__ = [
    # binary pickle files
    'save_variable_to_pickle',
    'load_variable_from_pickle',

    # time arrays
    'generate_time_array',
    'time_slice',

    # signal processing
    'apply_filter',
    'calculate_contrast',

    # noise covariances
    'symmetric_root',
    'independent_noises',
]


####################################################################################################
# state versions, for caches keyed on mutable objects
# --------------------------------------------------------------------------------------------------

# one process-wide counter, so that an (id, version) pair is never reused: a new object that gets the
# id of a garbage-collected one also gets a version that object never had
_state_versions = itertools.count(1)


class StateVersioned:
    """
    Mixin that stamps an instance with a new, process-wide unique `_state_version` on every
    attribute assignment, so that a cache can be keyed on `state_token` instead of on a hand-picked
    list of parameters. A subclass that holds other `StateVersioned` objects names those attributes
    in `_state_children`. In-place changes to a mutable attribute (``element.centre[0] = ...``) are
    not seen: assign the attribute instead.
    """

    _state_version = 0
    _state_children = ()

    def __setattr__(self, name, value):
        super().__setattr__(name, value)
        object.__setattr__(self, '_state_version', next(_state_versions))


def replaced(obj, base, names):
    """
    The first of the attributes `names` of the class `base` that a subclass, or obj itself, replaces by its own, '' if none is

    For code that does the work of some methods of `base` in another way, such as a compiled time loop, and would otherwise
    ignore the replacement.
    """
    classes = type(obj).__mro__
    own = classes[:classes.index(base)] if base in classes else classes
    return next((name for name in names if name in getattr(obj, '__dict__', ()) or any(name in vars(cls) for cls in own)), '')


def state_token(obj):
    """
    Hashable token (id, state version, tokens of its `_state_children`) that changes whenever an
    attribute of `obj`, or of a `StateVersioned` object it holds, is assigned
    """
    token = (id(obj), getattr(obj, '_state_version', None))
    for name in getattr(obj, '_state_children', ()):
        value = getattr(obj, name, None)
        for item in value if isinstance(value, (list, tuple)) else (value,):
            token += (state_token(item),)
    return token


####################################################################################################
# binary pickle files
# --------------------------------------------------------------------------------------------------

def save_variable_to_pickle(variable, save_name='default.pickle'):
    """Save any given python variable to a binary file"""
    logger.info('Saving variable to "{}"', save_name)
    with open(save_name, 'wb') as file:  # 'wb' = write binary
        pickle.dump(variable, file)


def load_variable_from_pickle(save_name):
    """Load any previously saved python variable from a binary file"""
    logger.debug('Loading variable from "{}"', save_name)
    with open(save_name, 'rb') as file:  # 'rb' = read binary
        variable = pickle.load(file)
    return variable


####################################################################################################
# time arrays
# --------------------------------------------------------------------------------------------------
def generate_time_array(start_time, end_time, num_samples):
    """Returns a `num_samples + 1` length array of time values, i.e. including `end_time`"""
    return np.linspace(start_time, end_time, num_samples + 1, endpoint=True)


def whole_steps(value, step):
    """
    The number of whole steps in value, ⌊value / step⌋

    A quotient within 1e-6 below an integer counts as that integer, because the multiples of a decimal step
    are not exact in floating point: 13e-6 // 1e-6 is 12.
    [·]
    """
    return int(np.floor(value / step + 1e-6))


def time_slice(array, start_time, end_time, Δt):
    """
    Returns a slice of a time series `array` (of resolution `Δt`)
    from a given `start_time` to `end_time`
    """
    return array[whole_steps(start_time, Δt):whole_steps(end_time, Δt)]


####################################################################################################
# signal processing
# --------------------------------------------------------------------------------------------------
def apply_filter(signal, Nyquist_freq, centre_freq, filter_type, bandwidth, plot=True):
    """
    Zero-phase (forward-backward) band-pass filtering of a signal
    filter_type: 'butter' (5th-order Butterworth band-pass of the given bandwidth) or 'iirpeak'
    (2nd-order IIR peak of quality factor centre_freq / bandwidth)
    The filter is applied as second-order sections (scipy.signal.sosfiltfilt), which avoids the
    round-off problems of the transfer-function (b, a) form for high orders or narrow bands.
    plot: show the frequency response of one pass, h(f), and that of the filter as applied: the backward
    pass multiplies by ``h*``, so it has gain ``|h|²`` (-6 dB at the edges of the band) and no phase
    [units of signal]
    """
    # imported here, not at the top: scipy.signal takes about half a second to import
    import scipy.signal

    logger.debug('Filtering a signal of {} samples with Nyquist frequency {} MHz', len(signal), Nyquist_freq / megaHz)

    if filter_type == 'butter':
        order = 5
        logger.debug('Making a {} kHz Butterworth bandpass filter, centred at {} kHz (order {})', bandwidth / kiloHz, centre_freq / kiloHz, order)
        lowcut = centre_freq - bandwidth / 2
        highcut = centre_freq + bandwidth / 2
        low, high = lowcut / Nyquist_freq, highcut / Nyquist_freq
        sos = scipy.signal.butter(order, [low, high], btype='band', output='sos')

    elif filter_type == 'iirpeak':
        Q_factor = centre_freq / bandwidth
        logger.debug('Making a {} kHz linewidth IIR peak filter, centred at {} kHz (Q = {})', bandwidth / kiloHz, centre_freq / kiloHz, Q_factor)
        b, a = scipy.signal.iirpeak(centre_freq, Q_factor, fs=2*Nyquist_freq)
        sos = scipy.signal.tf2sos(b, a)

    else:
        raise ValueError(f"Unknown filter_type {filter_type!r}; expected 'butter' or 'iirpeak'")

    if plot:
        import matplotlib.pyplot as plt
        # finer around the band, where the phase turns by 180° per pole; without 0 and the Nyquist frequency,
        # where the response is zero and has no phase
        freq = np.linspace(0, Nyquist_freq, 514)
        freq = np.union1d(freq, np.clip(centre_freq + bandwidth * np.linspace(-3, 3, 301), 0, Nyquist_freq))[1:-1]
        freq, h = scipy.signal.sosfreqz(sos, worN=freq, fs=2*Nyquist_freq)
        _, ax = plt.subplots(2, 1, figsize=(8, 6))
        for response, label, colour in ((h, 'one pass', 'lightgrey'), (abs(h)**2, 'both passes, as applied', 'blue')):
            ax[0].plot(freq, 20*np.log10(np.maximum(abs(response), 1e-5)), color=colour, label=label)
            ax[1].plot(freq, np.unwrap(np.angle(response, deg=True), period=360), color=colour, label=label)
        ax[0].set_title('Frequency Response')
        ax[0].set_ylabel('Amplitude [dB]')
        ax[0].grid(True)
        ax[0].legend()
        ax[1].set_ylabel('Angle [degrees]')
        ax[1].set_xlabel('Frequency [Hz]')
        ax[1].grid(True)
        plt.show()

    return scipy.signal.sosfiltfilt(sos, signal)


def calculate_contrast(data):
    """
    Calculates the ratio of the largest magnitude to the root-mean-square of given data,
    ``max|x| / √〈|x|²〉``
    [·]
    """
    data = np.asarray(data)
    # as floats, because the squares of 16-bit counts overflow
    magnitude = np.abs(data) if np.iscomplexobj(data) else np.abs(data.astype(float))
    return np.max(magnitude) / np.sqrt(np.mean(magnitude**2))


_LAZY_KICK_HELPERS = ('generate_kick_list', 'cross_check_kick_indices', 'find_kicks')


def __getattr__(name):
    """Lazy re-export of kick helpers (moved to levisim.physics.kick to keep core leaf-level)."""
    if name in _LAZY_KICK_HELPERS:
        from levisim.physics import kick
        return getattr(kick, name)
    raise AttributeError(f'module {__name__!r} has no attribute {name!r}')


####################################################################################################
# noise covariances
# --------------------------------------------------------------------------------------------------
def symmetric_root(S):
    """
    The symmetric root R = V·√w·Vᵀ of a symmetric positive semi-definite matrix S = V·w·Vᵀ, R·R = S

    Every L with L·Lᵀ = S makes correlated noise out of independent random numbers. V·√w is one, but the signs of
    eigenvectors, and their choice for equal eigenvalues, are up to the LAPACK library, so that a seeded simulation would
    differ from one machine to the next. R is unique. Negative eigenvalues, from round-off, count as zero.
    """
    S = np.asarray(S, dtype=float)
    diagonal = np.diag(S)
    if np.max(np.abs(S - np.diag(diagonal)), initial=0) <= 1e-12 * np.max(np.abs(diagonal), initial=0):
        return np.diag(np.sqrt(np.clip(diagonal, 0, None)))
    w, V = np.linalg.eigh((S + S.T) / 2)
    return (V * np.sqrt(np.clip(w, 0, None))) @ V.T


def independent_noises(S):
    """
    Independent white noises that together have the matrix S of spectral densities (n×n): their spectral densities, the
    diagonal of S, and their directions, the columns of its `symmetric_root` divided by the root of these densities, so that
    S = D·diag(densities)·Dᵀ. Without off-diagonal elements the directions are the axes. A noise of density 0 is along its axis.
    """
    densities = np.clip(np.diag(S), 0, None).astype(float)
    quiet = densities == 0
    directions = np.where(quiet, 0, symmetric_root(S)) / np.sqrt(np.where(quiet, 1, densities))
    return densities, directions + np.diag(quiet.astype(float))
