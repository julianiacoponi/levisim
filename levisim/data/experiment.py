"""
Experimental time traces (Experiment), loaded from .mat or .bin files
"""

import warnings
from pathlib import Path

import numpy as np

from scipy.io import loadmat


from levisim.core.units import (
    megasamples,
    ms, ns,
    megaHz,
)
from levisim.core.logger import logger
from levisim.core.warnings import LevisimWarning, user_stacklevel
from levisim.physics.trap import Trap
from levisim.data.trace import Trace


class Experiment:
    """
    The time traces of an experimental run, loaded from a file

    ``Experiment(data_path, **kwargs)``. The file is either

    - a .mat file with the channels in volts, their 'Length' and the sample interval 'Tinterval' [s], or
    - a .bin file of interleaved 16-bit samples, with a streaming_parameter.log beside it that gives the
      sample rate and the number of channels. The samples are counts of the digitiser. What one count is
      worth is not read from the log (whose other fields are not used): give `volts_per_count`, or the
      traces stay in counts.

    Keyword arguments (defaults in brackets)::

        channel_dict [see load_matfile, load_binfile]: the channel of each trace, e.g. {'x': 'B', 'y': 'A'}
        V_per_m_calibrations_dict [{}]: calibrations {axis: V/m}; these traces are converted to metres
        volts_per_count [None]: the volts of one count of a .bin file, e.g. 2/32767 for a ±2 V range
        trap [Trap()]: the model of the trap. The mass of its bead goes into the temperatures of a
            SpectralDensityEstimate, which warns if it has to use the default, a silica bead of 60 nm radius
    """

    _ALLOWED_KWARGS = frozenset({'channel_dict', 'V_per_m_calibrations_dict', 'volts_per_count', 'trap'})

    def __init__(
        self,
        data_path,
        **kwargs,
    ):
        unknown = set(kwargs) - self._ALLOWED_KWARGS
        if unknown:
            raise TypeError(f'{type(self).__name__}() got unexpected keyword argument(s): {sorted(unknown)}')
        self.data_path = data_path

        self.channel_dict = kwargs.get('channel_dict', None)
        self.V_per_m_calibrations_dict = kwargs.get('V_per_m_calibrations_dict', {})
        self.volts_per_count = kwargs.get('volts_per_count', None)
        self.trap = kwargs.get('trap', Trap())
        self.trap_is_default = 'trap' not in kwargs

        path = Path(self.data_path)
        self.file_name = path.name
        self.file_extension = path.suffix.lstrip('.')

        self.traces = {}
        self.load_data()

    @property
    def info(self):
        """
        Prints information on the Experiment instance
        """
        print(self.info_str)

    @property
    def info_str(self):
        """
        String describing the Experiment instance
        """
        return (
            f'Experiment(id={id(self)}'
            f'\n    file_name = {self.file_name}'
            f'\n    channel_dict = {self.channel_dict}'
            f'\n    V_per_m_calibrations_dict = {self.V_per_m_calibrations_dict}'
            f'\n    volts_per_count = {self.volts_per_count}'
            f'\n'
            f'\n    num_samples = {self.num_samples / megasamples:.6f} megasamples'
            f'\n    Δt = {self.Δt / ns:.6f} ns'
            f'\n'
            f'\n    sample_rate = {self.sample_rate:.6f} Hz'
            f'\n    Nyquist_frequency = {self.Nyquist_frequency / megaHz:.6f} MHz'
            f'\n'
            f'\n    time_length = {self.time_length / ms:.6f} ms'
            f'\n    min_Δf = {self.min_Δf:.6f} Hz'
            f'\n)'
        )

    @property
    def time_length(self):
        """ Time length of the experimental run (seconds) """
        return self.num_samples * self.Δt

    @property
    def min_Δf(self):
        """ Minimum frequency resolution the time trace is capable of producing (Hertz) """
        return 1 / self.time_length

    @property
    def sample_rate(self):
        """ Sample rate of the experiment - how many samples are taken per second? (samples/second) """
        return 1 / self.Δt

    @property
    def Nyquist_frequency(self):
        """
        The Nyquist frequency, a.k.a. the bandwidth of the experimental data collection
        This will be the largest frequency in the spectral density estimate
        NOTE: https://en.wikipedia.org/wiki/Nyquist_frequency
        """
        return self.sample_rate / 2

    @property
    def time_array(self):
        """ Array of all the time steps in the experimental data """
        return np.arange(self.num_samples) * self.Δt

    def load_data(self):
        """
        Runs correct load function given the `file_extension`
        The aim of each of these functions is
        - to acquire `num_samples` and `Δt`
        - to assign the trace data to the traces dict
        """
        # NOTE: the loaders were called while *building* a dict of their results, so loading a .mat
        # file also ran load_binfile (and vice versa), which fails; look the loader up first instead
        loaders = {
            'mat': self.load_matfile,
            'bin': self.load_binfile,
        }
        if self.file_extension not in loaders:
            msg = f'Unsupported file extension {self.file_extension!r}; expected one of {list(loaders)}'
            logger.error(msg)
            raise ValueError(msg)
        logger.info('Loading experiment data from {}', self.data_path)
        loaders[self.file_extension]()
        logger.info(
            'Loaded {} samples per channel at Δt = {:.4g} ns ({:.4g} ms) into traces {}',
            self.num_samples, self.Δt / ns, self.time_length / ms, list(self.traces),
        )
        logger.debug('Channels: {}', self.channel_dict)


    def load_matfile(self):
        """ Load time traces from a .mat file """
        if self.channel_dict is None:
            # these are letters corresponding to data capture channels on the Picoscope
            # e.g. 4 channels A, B, C & D (channel C is unused here)
            self.channel_dict = {
                'x': 'B',
                'y': 'A',
                'kick': 'D',
            }

        matfile_data = loadmat(self.data_path)
        self.num_samples = matfile_data['Length'][0, 0]
        self.Δt = matfile_data['Tinterval'][0, 0]

        for axis, channel in self.channel_dict.items():
            trace_values = matfile_data[channel][:, 0]
            self.assign_trace(trace_values, 0, self.time_length, axis, 'V')

    def load_binfile(self):
        """
        Load time traces from a .bin file - adapted from optoanalysis.DataObject.load_time_data

        The traces are in counts, or in volts if volts_per_count is given.
        """
        if self.channel_dict is None:
            # these are channel numbers relative to the total number captured
            # e.g. 4 channels 0, 1, 2, & 3 (channel 2 is unused here)
            self.channel_dict = {
                'x': 0,
                'y': 1,
                'kick': 3,
            }

        # get the streaming parameters - sample rate, number of channels
        streaming_params_file = Path(self.data_path).parent / 'streaming_parameter.log'
        with open(streaming_params_file, 'r') as file:
            for line in file:
                _, sample_rate, num_channels, _, _ = line.split(';')[0:]
                num_channels = int(num_channels)
                # slightly roundabout way, oh well
                self.Δt = 1 / float(sample_rate)

        data = np.fromfile(self.data_path, dtype='int16')
        # NOTE: num_samples was never set for .bin files, so time_length (used just below) raised
        self.num_samples = len(data) // num_channels

        if self.volts_per_count is None and any(self.V_per_m_calibrations_dict.get(axis) for axis in self.channel_dict):
            warnings.warn(
                f'Experiment: {self.file_name} holds digitiser counts, not volts, so dividing them by'
                ' V_per_m_calibrations_dict gives metres only if the calibrations are in counts/m; for calibrations'
                ' in V/m give volts_per_count, e.g. 2/32767 for a ±2 V range',
                LevisimWarning, stacklevel=user_stacklevel(),
            )

        for axis, channel in self.channel_dict.items():
            trace_values = data[channel:len(data):num_channels]
            if self.volts_per_count is None:
                self.assign_trace(trace_values, 0, self.time_length, axis, 'counts')
            else:
                self.assign_trace(trace_values * self.volts_per_count, 0, self.time_length, axis, 'V')


    def assign_trace(self, values, start, end, axis, units):
        """ Assign the values of a trace to the trace dict according to the channel dict """
        V_per_m = self.V_per_m_calibrations_dict.get(axis)
        if V_per_m:
            # converts Volts (or counts, with a calibration in counts/m) to metres
            values = values / V_per_m
            units = 'm'

        self.traces[axis] = Trace(
            values,
            start, end, self.Δt,
            axis, units, self,
        )


