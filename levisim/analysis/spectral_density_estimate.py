"""
Spectral density estimates (PSDs and CSDs) of recorded time traces, by Bartlett's method

References:

    - Bendat & Piersol, *Random Data: Analysis and Measurement Procedures*, 4th ed. (Wiley, 2010),
      Ch. 5 (§5.2), Ch. 9 (Table 9.6), Ch. 11 (§§11.2, 11.5–11.6)
    - Clerk et al., *Rev. Mod. Phys.* **82**, 1155 (2010), Sec. II (classical vs. quantum
      symmetrised/unsymmetrised spectral densities)
    - Gosling et al., *Phys. Rev. Research* **6**, 013129 (2024) (directional cross-spectra)
"""

import warnings

import numpy as np

from levisim.core.constants import kB
from levisim.core.units import (
    nm,
    ms,
    Hz, kHz,
)
from levisim.core.logger import logger
from levisim.core.utils import whole_steps
from levisim.core.warnings import LevisimWarning, user_stacklevel


class SpectralDensityEstimate:
    """
    Estimates S_AB, i.e. the spectral density:

    - PSD (Power Spectral Density), if B=A, e.g. Sxx, Syy etc.
    - CSD (Cross-correlation Spectral Density), if B≠A, e.g. Sxy etc.

    Bartlett's method: the traces are cut into `num_segments` segments, each is (optionally) windowed and
    Fourier transformed, and the periodograms X*_i(f) Y_i(f) are averaged. The segments do not overlap,
    unless `overlap` is given (Welch's method): then they keep the length set by num_segments, and as many
    as fit are averaged, each starting (1 - overlap) of a segment after the one before.
    Normalised so that, for the default rectangular window, the two-sided estimate obeys Parseval
    exactly: Σ S(f_k) Δf = 〈a b〉 over the averaged samples. Units: [A][B]/Hz, e.g. m²/Hz.

    Any trace in source.traces can be used, e.g. 'x', 'y', 'z', the momenta 'px', 'py', 'pz'
    (FreeSpaceSimulation(store_momenta=True)) or the radial 'r' = √(x² + y²)
    (FreeSpaceSimulation(store_radial=True)); pass multi-character axes as a tuple, e.g. ('px', 'px').
    A PSD of 'x', 'y' or 'z' is fitted automatically (fit_PSD) when the source has a Trap.
    NOTE: momentum spectra follow from the position ones, Spp(ω) = m²ω² Sxx(ω) (since p = m dx/dt);
    the radial trace r(t) is a non-linear function of x² and y², so its spectrum has no line at Ωx or Ωy
    but at 2Ωx, 2Ωy, 2(Ωx ± Ωy) and higher even orders, near-DC power from the slow changes of the
    amplitudes, and no single Lorentzian form.

    Ensembles: the periodograms can also be averaged over independent members of an ensemble
    (Bartlett's method over members × segments). Either pass a list of sources (e.g. seeded
    FreeSpaceSimulation runs of the same length and Δt), or a source with trajectories (a
    CavitySimulation) and `ensemble=True` (every trajectory) or `ensemble=[k0, k1, ...]` (those
    trajectories). The estimate's values are then the ensemble average, averaging_time is the total
    averaged time (members × the time that the segments of one member cover), and the per-segment arrays
    (fft_per_segment_A/B, SDs_per_segment, covariance matrices) gain a leading ensemble axis of
    length num_ensemble_members. Without an ensemble nothing changes.

    Keyword arguments: one of num_segments, num_samples_per_segment and desired_Δf [Hz], see
    define_averaging_variables; one_sided [None => one-sided for real traces, two-sided for complex ones];
    window [None => rectangular], see make_window; fit [True] and fit_PSD_kwargs, see
    fit_PSD; num_segments_to_average; overlap [0] (the fraction of its length, in [0, 1), that a segment
    shares with the next; see effective_averages); subtract_segment_mean [False] (subtract each segment's
    mean before windowing); keep_segments [False] (True stores the per-segment arrays, which hold
    members × samples complex numbers each); debug.
    """

    _ALLOWED_KWARGS = frozenset({
        'window', 'fit', 'fit_PSD_kwargs', 'num_segments_to_average', 'overlap', 'subtract_segment_mean', 'keep_segments',
        'debug',
    })

    # fit_PSD gives no result for a narrower line, whose width and height depend on the window more than a little
    min_bins_per_linewidth = 3

    properties = [
        'Axes',
        'Type',
        'One Sided',

        'Num. Segments',
        'Num. Segments to Average',

        'Segment Width (Samples/Segment)',
        'Length of Freq. Range (# of Freq. bins)',

        'Segment Time, 1/Δf (ms)',
        'Frequency Step, Δf (Hz)',

        'Averaging time (ms)',
        'Measurement bandwidth (Hz)',

        'Ω (kHz)',
        # 'Γ (kHz)',

        'Temperature, via Area (K)',
        'Variance, σ² via Area (nm²)',
        'St.Dev., σ, via Area (nm)',

        'Window',

        'simulation',
        'id(simulation)',

        'self',
        'id(self)',
    ]

    def __init__(
        self,

        # a simulation, an Experiment or a TracePair
        source,

        # a string of the two axes to get the spectrum of, e.g. 'xx' for Sxx, 'xy' for Sxy
        # if the axes are more than one character, can be a tuple e.g. ('x-axis', 'y-axis')
        AB,

        # into what number of segments should the time traces be divided, such that each segment
        # is then averaged?
        # the larger this number, the larger the frequency bin, hence: the "smoother" the spectra
        num_segments=None,

        num_samples_per_segment=None,

        desired_Δf=None,


        # NOTE: One-sided vs. Two-sided spectra
        # Bendat & Piersol, *Random Data: Analysis and Measurement Procedures*, 4th ed. (2010), Ch. 5 (§5.2)
        # See also Clerk et al., *Rev. Mod. Phys.* 82, 1155 (2010), Sec. II for quantum symmetrised/unsymmetrised PSDs

        # Spectra calculated directly from FFTs are 'two-sided'
        # i.e. with (classically symmetrical!) positive and negative frequency parts
        # 'One-sided' spectra keep only the positive half, keeping the same area by doubling its value

        # Two-sided example:
        # Tsaturyan, Barg, Polzik, Schliesser -- Ultracoherent nanomechanical resonators via soft clamping and dissipation dilution
        # http://dx.doi.org/10.1038/nnano.2017.101, Eq.10
        # Two-sided assumes Sth = 2m kbT (Ω / Q) = 2m kbT Γ
        # where Q = Ω/Γ is the quality factor of the damped harmonic oscillations
        # It is the default for np.fft.fft
        # Stems from analytic/physical resutls relating to Langevin force noises
        # https://en.wikipedia.org/wiki/Langevin_equation

        # One-sided:
        # Liang et al. -- Yoctonewton force detection based on optically levitated oscillator
        # https://doi.org/10.1016/j.fmre.2022.09.021, Eq. 4
        # One-sided spectra double the spectral floor, therefore Sth = 4m kbT Γ
        # It is used a lot in signal processing as it throws away the (sometimes confusing) concept of negative frequencies
        # Hence it's more practical for measurement and simulations
        one_sided=None,

        # None: one source; True (every trajectory of the source) or a sequence of trajectory
        # indices: an ensemble average (see the class docstring). A list of sources is an ensemble too.
        ensemble=None,

        **kwargs,
    ):
        unknown = set(kwargs) - self._ALLOWED_KWARGS
        if unknown:
            raise TypeError(
                f'{type(self).__name__}() got unexpected keyword argument(s): {sorted(unknown)}'
                ' (the arguments of the fit, e.g. fit_range, go into fit_PSD_kwargs)'
            )
        self.debug = kwargs.get('debug', False)
        members = self._ensemble_members(source, ensemble)
        self.is_ensemble = members is not None
        if members is None:
            members = [source]
        else:
            source = members[0]
        self.source = source
        self.members = members
        self.num_ensemble_members = len(members)

        A, B = AB
        self.AB = AB
        self.A, self.B = source.traces[A], source.traces[B]
        trace_pairs = [(self.A, self.B)] + [(m.traces[A], m.traces[B]) for m in members[1:]]
        is_complex = any(np.iscomplexobj(tA.values) or np.iscomplexobj(tB.values) for tA, tB in trace_pairs)
        if one_sided is None:
            self.one_sided = not is_complex
        else:
            self.one_sided = bool(one_sided)
            if self.one_sided and is_complex:
                warnings.warn(
                    'SpectralDensityEstimate: one_sided=True on complex traces discards negative '
                    'frequencies (f < 0) and breaks Parseval\'s theorem; pass one_sided=False (or '
                    'leave one_sided=None) for a two-sided spectrum.',
                    LevisimWarning, stacklevel=user_stacklevel(),
                )

        if A == B:
            self.type = 'PSD'
        else:
            self.type = 'CSD'

        self.define_averaging_variables(num_segments, num_samples_per_segment, desired_Δf)
        self.overlap = float(kwargs.get('overlap', 0.0))
        if not (0.0 <= self.overlap < 1.0):
            raise ValueError(f'overlap must be in [0, 1), not {self.overlap!r}')
        self.segment_step = max(1, int(round(self.num_samples_per_segment * (1.0 - self.overlap))))
        if self.overlap > 0.0:
            self.num_segments = max(1, 1 + (self.source.num_samples - self.num_samples_per_segment) // self.segment_step)
        self.halfway_index = int(self.num_samples_per_segment // 2)

        # include this to be able to use a subset of the segments
        self.num_segments_to_average = min(
            int(kwargs.get('num_segments_to_average', self.num_segments)),
            self.num_segments,
        )
        if self.num_segments_to_average < 1:
            raise ValueError(f'num_segments_to_average must be at least 1, not {self.num_segments_to_average}')
        # the time that the averaged segments cover: the samples that overlapping segments share count once
        num_averaged_samples = self.num_samples_per_segment + (self.num_segments_to_average - 1) * self.segment_step
        self.averaging_time = self.num_ensemble_members * num_averaged_samples * self.source.Δt
        self.measurement_bandwidth = 1 / self.averaging_time

        # NOTE: answer to "figure out best window?": there is no single best one - a window trades
        # leakage (dynamic range far from a peak) against resolution and variance. The rectangular
        # window (default, unchanged) has the best resolution and is unbiased for white noise, but its
        # -13 dB, 1/f² sidelobes leak a sharp, high-Q peak into the wings; Hann or Blackman-Harris
        # (-92 dB sidelobes) are better for measuring a weak floor next to a strong, narrow peak.
        # `window` takes any scipy.signal.get_window spec (e.g. 'hann', 'blackmanharris') or an array.
        # It is normalised to unit mean square, w / √〈w²〉, which preserves the level (and area) of
        # broadband PSDs. Jon's Blackman-Harris normalisation, 1/((287/800)√2), is this to 0.1%:
        # 287/800 = 0.35875 is the window's mean (a0), and 0.35875·√2 = 0.50735 vs √〈w²〉 = 0.50790
        # (4096-sample periodic window).
        self.window_spec = kwargs.get('window', None)
        self.window = self.make_window(self.window_spec, self.num_samples_per_segment)

        # initialise the arrays to sum each data segment's periodogram
        seg_len = self.num_samples_per_segment
        n_avg = self.num_segments_to_average
        step = self.segment_step
        segment_SDs = np.zeros(seg_len, dtype=complex)
        subtract_segment_mean = kwargs.get('subtract_segment_mean', False)
        keep_segments = kwargs.get('keep_segments', False)
        K = self.num_ensemble_members

        # the length of SDs_per_segment depends on whether the final spectral density we want
        # is one-sided or two-sided (matches np.fft.rfftfreq: seg_len // 2 + 1, keeping Nyquist
        # for even seg_len so Parseval holds exactly)
        one_sided_len = seg_len // 2 + 1
        final_num_samples_per_segment = one_sided_len if self.one_sided else seg_len
        if keep_segments:
            fft_A = np.zeros([K, self.num_segments, seg_len], dtype=complex)
            fft_B = np.zeros([K, self.num_segments, seg_len], dtype=complex)
            SDs = np.zeros([K, self.num_segments, final_num_samples_per_segment], dtype=complex)
            time_array = self.source.time_array
            self.time_arrays_per_segment = np.zeros([self.num_segments, seg_len])
            if self.type != 'PSD':
                covariances = np.zeros([K, self.num_segments, 2, 2])
                norm_covariances = np.zeros([K, self.num_segments, 2, 2])

        def _extract_segments(values):
            """View/copy of shape (n_avg, seg_len) for segments starting at s * step."""
            if step == seg_len:
                return np.asarray(values[:n_avg * seg_len]).reshape(n_avg, seg_len)
            view = np.lib.stride_tricks.sliding_window_view(values, seg_len)
            return view[0:n_avg * step:step]

        def _rfft_to_full(rfft_arr, is_hermitian_product=False):
            """Reconstruct full length-seg_len FFT/periodogram from rfft output via Hermitian symmetry."""
            n_rfft = rfft_arr.shape[-1]
            full = np.empty(rfft_arr.shape[:-1] + (seg_len,), dtype=np.complex128)
            full[..., :n_rfft] = rfft_arr
            neg_end = seg_len // 2 if seg_len % 2 == 0 else n_rfft
            if neg_end > 1:
                full[..., n_rfft:] = np.conj(rfft_arr[..., neg_end - 1:0:-1])
            return full

        for member, (trace_A, trace_B) in enumerate(trace_pairs):
            segs_A = _extract_segments(trace_A.values)
            same_trace = trace_B is trace_A
            segs_B = segs_A if same_trace else _extract_segments(trace_B.values)

            if subtract_segment_mean:
                segs_A = segs_A - segs_A.mean(axis=1, keepdims=True)
                segs_B = segs_A if same_trace else (segs_B - segs_B.mean(axis=1, keepdims=True))

            if np.ndim(self.window) != 0 or self.window != 1:
                segs_A = segs_A * self.window
                segs_B = segs_A if same_trace else (segs_B * self.window)

            if keep_segments and self.type != 'PSD':
                for segment_index in range(n_avg):
                    pair = np.array([segs_A[segment_index], segs_B[segment_index]])
                    covariances[member, segment_index] = np.cov(pair)
                    norm_covariances[member, segment_index] = np.corrcoef(pair)

            is_real = (not np.iscomplexobj(segs_A)) and (not np.iscomplexobj(segs_B))
            if is_real:
                rfft_A = np.fft.rfft(segs_A, axis=1)
                rfft_B = rfft_A if same_trace else np.fft.rfft(segs_B, axis=1)
                rfft_SD = np.conj(rfft_A) * rfft_B
                segment_SDs += _rfft_to_full(rfft_SD.sum(axis=0))
                if keep_segments:
                    full_fft_A = _rfft_to_full(rfft_A)
                    full_fft_B = full_fft_A if same_trace else _rfft_to_full(rfft_B)
                    fft_A[member, :n_avg] = full_fft_A
                    fft_B[member, :n_avg] = full_fft_B
                    if self.one_sided:
                        SDs[member, :n_avg] = 2 * rfft_SD[:, :one_sided_len]
                        SDs[member, :n_avg, 0] = rfft_SD[:, 0]
                        if seg_len % 2 == 0:
                            SDs[member, :n_avg, -1] = rfft_SD[:, -1]
                    else:
                        SDs[member, :n_avg] = np.fft.fftshift(_rfft_to_full(rfft_SD), axes=1)
            else:
                batch_fft_A = np.fft.fft(segs_A, axis=1)
                batch_fft_B = batch_fft_A if same_trace else np.fft.fft(segs_B, axis=1)
                batch_SD = np.conj(batch_fft_A) * batch_fft_B
                segment_SDs += batch_SD.sum(axis=0)
                if keep_segments:
                    fft_A[member, :n_avg] = batch_fft_A
                    fft_B[member, :n_avg] = batch_fft_B
                    if self.one_sided:
                        SDs[member, :n_avg] = 2 * batch_SD[:, :one_sided_len]
                        SDs[member, :n_avg, 0] = batch_SD[:, 0]
                        if seg_len % 2 == 0:
                            SDs[member, :n_avg, -1] = batch_SD[:, seg_len // 2]
                    else:
                        SDs[member, :n_avg] = np.fft.fftshift(batch_SD, axes=1)

            if keep_segments and member == 0:
                self.time_arrays_per_segment[:n_avg] = _extract_segments(time_array)

        if keep_segments:
            # normalise per-segment periodograms to [A][B]/Hz matching self.values
            SDs *= source.Δt**2 / self.segment_time
            # without an ensemble the per-segment arrays keep their single-source shapes
            pick = (lambda a: a) if self.is_ensemble else (lambda a: a[0])
            self.fft_per_segment_A = pick(fft_A)
            self.fft_per_segment_B = pick(fft_B)
            self.SDs_per_segment = pick(SDs)
            if self.type != 'PSD':
                self.covariance_matrices_per_segment = pick(covariances)
                self.norm_covariance_matrices_per_segment = pick(norm_covariances)
        else:
            self.fft_per_segment_A = self.fft_per_segment_B = self.SDs_per_segment = None
            self.time_arrays_per_segment = None

        # 2010 - Bendat, Piersol - Random Data Analysis and Measurement Procedures - Eq. 11.98, p386
        # normalisation equivalent to
        # 1 / (num_segments * segment_time)
        # 1 / (num_samples * Δt)
        # 1 /  source.time_length

        # if num_segments_to_average != num_segments, the above need a further factor of
        # 1 / (num_segments_to_average / num_segments)
        # i.e. convert num_segments to num_segments_to_average (of every member of an ensemble)
        # NOTE: this counts every segment in full, also where they overlap (unlike averaging_time)

        # then, apply the factor of Δt - for each FFT, so Δt**2 ! - outside the loop, for efficiency
        normalisation = source.Δt**2 / (K * (n_avg * self.segment_time))
        # overall, equivalent to
        # Δt / num_samples (if num_segments_to_average = num_segments)
        # i.e. doesn't depend on the number of segments!
        # (if num_segments_to_average ≠ num_segments, then it does!)

        # generate the frequency range for the selected num_samples_per_segment and Δt, units are Hz!
        # zero first, then positive, then most negative, toward zero again (weird right?)
        fftfreqs = np.fft.fftfreq(self.num_samples_per_segment, d=source.Δt)

        # adapted from the np.fft.fftfreq docstring:
        # m = num_samples_per_segment
        # fftfreqs = [0, 1, ...,   m/2-1,     -m/2, ..., -1] / (m*Δt)   if m is even
        # fftfreqs = [0, 1, ..., (m-1)/2, -(m-1)/2, ..., -1] / (m*Δt)   if m is odd

        fft_spectrum = two_sided_spectrum = normalisation * segment_SDs
        # the two-sided values in np.fft.fftfreq order (f = 0 first), before any reordering
        self.fft_order_values = two_sided_spectrum

        # NOTE: Random Data (Bendat, Piersol) bottom of p387 describes how the 0 + Nyquist frequencies suffer from errors and are usually discarded!
        # (the frequencies and values are also available together as the 2D array self.spectrum)
        if self.one_sided:
            # Keep [0, Δf, ..., (m-1)/2·Δf] (odd m) or [0, Δf, ..., m/2·Δf] (even m), length m // 2 + 1
            self.freq_range = np.fft.rfftfreq(seg_len, d=source.Δt)
            # One-sided spectra double the interior bins 0 < f < f_Nyq; the self-conjugate DC (f = 0)
            # and even-m Nyquist (f = f_Nyq) bins have no negative-frequency partners and are NOT doubled.
            self.values = 2 * two_sided_spectrum[:one_sided_len]
            self.values[0] = two_sided_spectrum[0]
            if seg_len % 2 == 0:
                self.values[-1] = two_sided_spectrum[seg_len // 2]
        else:
            # reorder the frequencies monotonically: negative first, 0 in the middle, then positive
            self.freq_range = np.fft.fftshift(fftfreqs)
            self.values = np.fft.fftshift(fft_spectrum)

        # fit the PSD automatically for the position axes of a source that has a Trap
        trap = getattr(source, 'trap', None)
        if self.type == 'PSD' and trap is not None and self.A.axis in trap.Γj and kwargs.get('fit', True):
            fit_PSD_kwargs = kwargs.get('fit_PSD_kwargs', {})
            self.fit_PSD(**fit_PSD_kwargs)

    @staticmethod
    def _ensemble_members(source, ensemble):
        """The sources of an ensemble estimate, or None for a single source"""
        if isinstance(source, (list, tuple)):
            if ensemble is not None:
                raise ValueError('pass either a list of sources or ensemble=..., not both')
            members = list(source)
        elif ensemble is None or ensemble is False:
            return None
        else:
            if not hasattr(source, 'trajectory') or not hasattr(source, 'num_trajectories'):
                raise ValueError(
                    f'ensemble={ensemble!r} needs a source with trajectories (e.g. a CavitySimulation); '
                    'for independent runs pass a list of sources instead'
                )
            indices = range(source.num_trajectories) if ensemble is True else [int(k) for k in ensemble]
            members = [source.trajectory(k) for k in indices]
        if not members:
            raise ValueError('an ensemble needs at least one member')
        first = members[0]
        for member in members[1:]:
            if member.Δt != first.Δt or member.num_samples != first.num_samples:
                raise ValueError('every member of an ensemble needs the same Δt and num_samples')
        return members

    @staticmethod
    def make_window(window, num_samples):
        """
        Segment window, normalised to unit mean square so that broadband PSD levels are preserved
        window: None or 'rectangular' => 1 (no window); a scipy.signal.get_window spec, e.g. 'hann',
        'blackmanharris', ('tukey', 0.25); or an array of length num_samples
        [·]
        """
        if window is None or (isinstance(window, str) and window in ('rectangular', 'boxcar')):
            return 1
        if isinstance(window, (str, tuple)):
            # imported here, not at the top: scipy.signal takes about half a second to import
            import scipy.signal
            w = scipy.signal.get_window(window, int(num_samples), fftbins=True)
        else:
            w = np.asarray(window, dtype=float)
            if len(w) != num_samples:
                raise ValueError(f'window has {len(w)} samples, segments have {num_samples}')
        return w / np.sqrt(np.mean(w**2))

    @property
    def spectrum(self):
        """
        The frequencies and values as one 2D array, shape (len(freq_range), 2): [[f, S(f)], ...]
        (complex dtype, since a CSD is complex)
        [Hz, units²/Hz]
        """
        return np.column_stack((self.freq_range, self.values))

    @property
    def info(self):
        """
        Prints info on the spectral density estimate
        """
        units_A, units_B = (getattr(trace, 'units', 'm') for trace in (self.A, self.B))
        in_metres = units_A == units_B == 'm'
        units2 = 'm²' if in_metres else f'({units_A})²' if units_A == units_B else f'({units_A})({units_B})'
        fit_str = ''
        if self.type == 'PSD':
            if getattr(self, 'Afit', None) is not None:
                fit_str += (
                    f'\n    Afit = {self.Afit:.3e} ± {self.Afit_sd:.3e} {units2}/s²'
                    f'\n    Ωfit = {self.Ωfit / kHz:.3f} ± {self.Ωfit_sd / kHz:.3f} kHz'
                    f'\n    Γfit = {self.Γfit / kHz:.3f} ± {self.Γfit_sd / kHz:.3f} kHz'
                    f'\n'
                )
            T_area = self.temperature_via_area if in_metres else None
            T_fit = self.temperature_via_fit if in_metres else None
            if T_area is not None:
                fit_str += f'\n    temperature_via_area = {T_area:.3f} K'
            if T_fit is not None:
                fit_str += f'\n    temperature_via_fit = {T_fit:.3f} K'
            if fit_str:
                fit_str += '\n'
        area = self.area
        σ = np.sqrt(area) if area >= 0 else np.nan
        if in_metres:
            area_str = f'\n    Var = Area = {area / nm**2:.3f} nm²\n    σ = √Area = {σ / nm:.3f} nm'
        else:
            area_str = f'\n    Var = Area = {area:.4g} {units2}\n    σ = √Area = {σ:.4g} √{units2}'
        print(
            f'SpectralDensityEstimate(id={id(self)}'
            f'\n    S_AB = S_{self.AB}'
            f'\n    type = {self.type}'
            f'\n    one_sided = {self.one_sided}'
            f'\n'
            f'\n    num_segments = {self.num_segments}'
            f'\n    num_segments_to_average = {self.num_segments_to_average}'
            f'\n    effective_averages = {self.effective_averages:.1f} (overlap = {self.overlap:g})'
            f'\n'
            f'\n    num_samples_per_segment = {self.num_samples_per_segment}'
            f'\n    len(freq_range) = {len(self.freq_range)}'
            f'\n'
            f'\n    segment_time = {self.segment_time / ms:.3f} ms'
            f'\n    Δf = {self.Δf:.3f} Hz'
            f'\n'
            f'\n    averaging_time = {self.averaging_time / ms:.3f} ms'
            f'\n    measurement_bandwidth = {self.measurement_bandwidth:.3f} Hz'
            f'\n    window = {self.window}'
            f'\n'
            f'{area_str}'
            f'\n'
            f'{fit_str}'
            f'\n    type(source)={type(self.source)}'
            f'\n    id(source)={id(self.source)}'
            f'\n)'
        )
        return

    def define_averaging_variables(self, num_segments, num_samples_per_segment, desired_Δf):
        """
        Given one of the three::

            - num_segments (to divide the time trace into)
            or
            - num_samples_per_segment (how many time step samples of the time trace do we want to have per segment?)
            or
            - desired_Δf (how big a frequency bin size do we want?)

        the other two can be derived.
        (NOTE: I do not do any zero-padding of the data!)

        In particular, the frequency bin size can be seen as::

            Δf = frequency step size for each segmented PSD estimate
            Δf = 1 / segment_time
            equivalent to
            Δf = num_segments / time_length
            Δf = sample_rate / num_samples_per_segment (where sample_rate = 1 / Δt)
            Δf = the index-to-frequency(Hz) conversion factor, in Hertz

        Also, in particular::

            segment_time = time length of each segment, equivalent to:
            segment_time = 1 / Δf
            segment_time = num_samples_per_segment * Δt
            segment_time = time_length / num_segments
            segment_time = the frequency(Hz)-to-index conversion factor, in seconds
        """

        # ensure only one of these 3 args is given
        self.desired_Δf = desired_Δf
        if np.sum([bool(num_segments), bool(num_samples_per_segment), bool(desired_Δf)]) != 1:
            raise ValueError(
                f'Only 1 of these 3 kwargs should be specified! '
                f'{num_segments=}, {num_samples_per_segment=}, {desired_Δf=}'
            )

        # NOTE: my use of int() throughout means the floor is taken when perfect ratios aren't acheived
        if num_segments is not None:
            self.num_segments = int(num_segments)
            self.num_samples_per_segment = int(self.source.num_samples // num_segments)

        elif num_samples_per_segment is not None:
            self.num_samples_per_segment = int(num_samples_per_segment)
            self.num_segments = int(self.source.num_samples // num_samples_per_segment)

        elif desired_Δf is not None:
            self.num_segments = whole_steps(desired_Δf, self.source.min_Δf)
            if self.num_segments < 1:
                raise ValueError('Frequency bin size cannot be smaller than 1 / time_length!')
            self.num_samples_per_segment = int(self.source.num_samples // self.num_segments)

            # NOTE: since I am not implementing any zero-padding, the frequency bin size is limited
            # by integer ratios of the number of samples.
            # thus, the Δf kwarg is more of a 'suggestion', hence qualifying it with 'desired'

        if self.num_segments < 1 or self.num_samples_per_segment < 1:
            raise ValueError(
                f'a trace of {self.source.num_samples} samples cannot be cut into segments of at least 1 sample with'
                f' {num_segments=}, {num_samples_per_segment=}, {desired_Δf=}'
            )
        self.Δf = 1 / self.segment_time

    @property
    def segment_time(self):
        """ Time length of a segment of the time trace that a one-shot spectral density estimate is made from """
        return self.num_samples_per_segment * self.source.Δt

    def _overlapping_windows(self):
        """
        For each distance of j segments whose samples overlap: the weight (2 - δ_j0) (1 - j/n) of these pairs
        in the variance of a mean over n segments, and the windows of the two segments where they overlap
        """
        M, step, n = self.num_samples_per_segment, self.segment_step, self.num_segments_to_average
        w = np.ones(M) * self.window
        for j in range(min(n, (M - 1) // step + 1)):
            yield (2 if j else 1) * (1 - j / n), w[j*step:], w[:M - j*step]

    @property
    def effective_averages(self):
        """
        The number of independent segments that would give each bin the scatter of this estimate

        The relative standard deviation of a bin is 1/√effective_averages. Without overlap this is the number
        of averaged segments, num_segments_to_average × num_ensemble_members. Overlapping segments share
        samples: two of them that start j·D samples apart have correlated transforms, and the average of n is
        worth fewer independent ones (Welch, IEEE Trans. Audio Electroacoust. **15**, 70 (1967))::

            n / [1 + 2 Σ_j (1 - j/n) ρ_j²],   ρ_j = Σ_k w_k w_(k+jD) / Σ_k w_k²

        [·]
        """
        correlation = sum(
            weight * (np.dot(w1, w2) / self.num_samples_per_segment)**2
            for weight, w1, w2 in self._overlapping_windows()
        )
        return self.num_ensemble_members * self.num_segments_to_average / correlation

    @property
    def Ω(self):
        """
        Estimates the resonant frequency (rad/s)
        by finding the numerical peak of the spectrum on strictly positive frequencies (skipping DC)
        """
        if self.type != 'PSD':
            return None
        # skip the DC bin (index 0 if one_sided, halfway_index if fftshift-ed two_sided)
        # and search the positive-frequency half
        start = 1 if self.one_sided else self.halfway_index + 1
        vals = np.real(self.values[start:])
        if len(vals) == 0:
            return None
        return np.abs(self.freq_range[vals.argmax() + start] * Hz)

    @property
    def Γ(self):
        """
        The full width at half maximum of the resonance line (rad/s), Γfit of fit_PSD; None if there is no fit

        It is not read off the spectrum itself, because the scatter of the bins raises the maximum, and with it
        the half maximum.
        """
        return getattr(self, 'Γfit', None)

    @property
    def area(self):
        """
        Discrete Parseval area under the spectral density estimate: Σ Re(S(f_k)) Δf.
        Uses a Riemann sum rather than the trapezoidal rule so the DC bin (f = 0) is not halved.
        This is the mean square of the whole trace, with any detection floor up to the Nyquist frequency:
        its variance, unless the trace kept its mean (zero_mean=False).
        [units of the trace]²
        """
        return float(np.sum(np.real(self.values)) * self.Δf)

    @property
    def temperature_via_area(self):
        """
        NOTE: Bendat, Piersol -- Random Data - Analysis and Measurement Procedures, 4th ed. (2010),
        Ch. 5 (§5.2), p147, Eq 5.125 ::

            Area under PSD = Var(x) =〈x²〉
            〈x²〉= (1/2π) ∫ Sxx(Ω)dΩ
            〈x²〉= ∫ Sxx(f)df = ∫ Gxx(f)df
            For two-sided Sxx, the limits are -∞ to +∞
            For one-sided Gxx = 2 * Sxx, the limits are 0 to +∞

        Equipartition theorem ::

            ½mΩ²〈x²〉 = ½kb*T

        Therefore expecting T = (mΩ² / kb) * Area

        with Ω = Ωfit, or the Ωj of the trap if there is no fit. Along an axis with the rf field of a
        `PaulTrap`, `Trap.equipartition_factor` replaces mΩ² / kb.

        A white detection floor G (one-sided) adds G f_Nyq to the area. The `detection_floor` of a simulation
        is known and is subtracted. The floor of a measured trace is not known here, and makes T too high by
        mΩ² G f_Nyq / kb: use temperature_via_fit, where the floor is fitted.

        NOTE: the mean of a trace must not count, since Var(z) =〈z²〉- 〈z〉². A Trace has its mean
        subtracted, unless it was made with zero_mean=False

        None, with a LevisimWarning, if the trace is not in metres.
        [K]
        """
        if self.type != 'PSD':
            return None

        trap = getattr(self.source, 'trap', None)
        if trap is None:
            return None

        axis = self.A.axis
        if getattr(self, 'Ωfit', None) is not None:
            Ω = self.Ωfit
        elif axis in trap.Ωj:
            Ω = trap.Ωj[axis]
        else:
            return None

        if not self._gives_a_temperature():
            return None

        # the floor of a simulation, averaged over the members of an ensemble; Var = G/2Δt = G f_Nyq
        simulations = [getattr(member.traces[self.AB[0]], 'source', None) for member in self.members]
        floor = np.mean([s.detection_floor_for(axis) if hasattr(s, 'detection_floor_for') else 0 for s in simulations])

        equipartition_factor, _ = self._equipartition(Ω)
        return equipartition_factor * (self.area - floor * self.source.Nyquist_frequency)

    def _equipartition(self, Ω):
        """
        (T/〈x²〉, share of 〈x²〉 in the line at Ω): (mΩ²/kB, 1), or along an axis with the rf field of a `PaulTrap` those
        of the driven motion, which has further lines at the micromotion frequencies (`Trap.equipartition_factor`)
        """
        trap = self.source.trap
        return trap._rf_thermal_motion().get(self.A.axis, (trap.bead.m * Ω**2 / kB, 1.0))

    def _gives_a_temperature(self):
        """
        Whether the trace is a position in metres; LevisimWarning if not, or if the bead's mass is a guess
        """
        units = getattr(self.A, 'units', 'm')
        if units != 'm':
            warnings.warn(
                f'SpectralDensityEstimate: the trace {self.A.axis!r} is in {units}, not in metres, so its temperature'
                ' is None; calibrate the trace first, e.g. with the V_per_m_calibrations_dict of an Experiment',
                LevisimWarning, stacklevel=user_stacklevel(),
            )
        elif getattr(self.source, 'trap_is_default', False):
            warnings.warn(
                f'SpectralDensityEstimate: the temperature uses the mass of the default bead, {self.source.trap.bead.m:.3g} kg,'
                ' because the Experiment was given no trap; pass Experiment(..., trap=...) with your bead',
                LevisimWarning, stacklevel=user_stacklevel(),
            )
        return units == 'm'

    def frequency_to_index(
        self,
        lower_bound_Hz,
        upper_bound_Hz,
    ):
        """
        Converts a lower and upper frequency bound (in Hz) into the indices of the arrays of the spectral estimate
        """
        if not (lower_bound_Hz < upper_bound_Hz):
            raise ValueError(f'lower_bound_Hz ({lower_bound_Hz}) must be < upper_bound_Hz ({upper_bound_Hz})')

        # the maximum frequency that can be estimated (for a given sample rate = 1/Δt) is the Nyquist frequency = sample_rate / 2
        f_Nyq = self.source.Nyquist_frequency

        # the lower bound, if negative, can be equal to the Nyquist frequency;
        # the upper bound may equal f_Nyq (slicing up to the highest retained frequency bin)
        if not (-f_Nyq <= lower_bound_Hz < f_Nyq):
            raise ValueError(f'lower_bound_Hz ({lower_bound_Hz}) out of range [-{f_Nyq}, {f_Nyq})')
        if not (-f_Nyq < upper_bound_Hz <= f_Nyq):
            raise ValueError(f'upper_bound_Hz ({upper_bound_Hz}) out of range (-{f_Nyq}, {f_Nyq}]')

        # Δf converts index-to-frequency(Hz)
        # 1/Δf converts frequency(Hz)-to-index
        # a bound between two bins is taken to the lower one
        lower_index = whole_steps(lower_bound_Hz, self.Δf)
        upper_index = whole_steps(upper_bound_Hz, self.Δf)

        if self.one_sided:
            # for one-sided spectra, I throw away the negative frequencies, leaving:
            # freq_range = [0, Δf, 2Δf, ... nΔf], len = n + 1 for n = num_samples_per_segment // 2
            if lower_bound_Hz < 0 or upper_bound_Hz < 0:
                raise ValueError(f'One-sided frequency bounds must be non-negative, got ({lower_bound_Hz}, {upper_bound_Hz})')
            return lower_index, upper_index

        # for two-sided spectra, I reorder the frequencies to be:
        # freq_range = [-nΔf, -(n-1)Δf, ..., -2Δf, -Δf, 0, Δf, 2Δf, ... (n-1)Δf], len = 2n = num_samples_per_segment
        # (and nΔf at the end if num_samples_per_segment = 2n + 1)
        # so, if the bounds are negative, then the indices will be negative too
        # so adding this to the halfway index will give the desired index
        return self.halfway_index + lower_index, self.halfway_index + upper_index

    def get_plot_points(
        self,
        lower_bound_Hz,
        upper_bound_Hz,
    ):
        """
        Returns the portions of the arrays given by the lower and upper frequency bounds
        """
        lb, ub = self.frequency_to_index(lower_bound_Hz, upper_bound_Hz)
        freqs = self.freq_range[lb:ub]
        values = self.values[lb:ub]
        return freqs, values

    def fit_PSD(
        self,
        # where to start [Hz]; None: at the highest bin, with the width that the area under the line gives
        Γ0=None,
        Ω0=None,
        # the range of Hz values in which to look for the line; None defaults to (1 kHz, min(500 kHz, f_Nyq))
        fit_range=None,
        debug=False,
    ):
        """
        Fits the resonance line of a PSD with a Lorentzian on a white floor

        ::

            S(ω) = A Γ / ((Ω² - ω²)² + Γ²ω²) + floor

        with fit_lorentzian_psd (relative residuals, because the scatter of a PSD estimate is proportional
        to its mean), on Ω ± 10 linewidths around the highest bin. If another line is higher or that close,
        give a `fit_range` that holds only the line you want.

        Sets, in angular variables and in the sidedness of the estimate, each with a standard deviation
        (`Afit_sd` etc.):

            - Afit = 2 kB T_eff / m (two-sided), 4 kB T_eff / m (one-sided), see temperature_via_fit [m²/s²]
            - Γfit, the damping rate [rad/s]. A segment of finite length broadens the line, to
              Γ + (w_first² + w_last²)/T_segment for a window w of unit mean square, i.e. Γ + 2/T_segment
              for the rectangular window; this broadening is subtracted. What is left for a line of 3 bins
              is at most 1 % (rectangular), 1.5 % (Hann) and 3 % (Blackman-Harris)
            - Ωfit, the resonant frequency [rad/s]
            - floor_fit, the floor under the line; it includes what the window leaks of the line [m²/Hz]

        The standard deviations are those of the scatter of the bins of a harmonic oscillator, given the number
        of segments, their overlap and the window. They hold for about 5 averages or more: with fewer, the
        relative residuals favour the bins that are low by chance. A frequency that wanders during the run,
        e.g. with the amplitude of an uncooled motion along another axis (anharmonic trap), widens the line and
        moves it by more than these.
        `fit_params` are A, Γ, Ω and the floor of the line as it stands in the estimate (Γ not corrected)
        in Hz, the arguments of `fitting_func`.

        If there is no clear line, or it is narrower than `min_bins_per_linewidth` = 3 frequency bins, all of
        these are None, with a LevisimWarning.
        """
        if self.type != 'PSD':
            return None

        if fit_range is None:
            f_Nyq = self.source.Nyquist_frequency
            f_max = min(500_000.0, f_Nyq)
            f_min = 1_000.0 if f_max > 1_000.0 else min(self.Δf, 0.1 * f_max)
            fit_range = (f_min, f_max)

        self.fit_range = fit_range

        if not self._fit_line(Γ0, Ω0, debug):
            self.fit_params = self.fit_params_covariance_matrix = self.fit_params_st_devs = None
            self.Afit = self.Γfit = self.Ωfit = self.floor_fit = None
            self.Afit_sd = self.Γfit_sd = self.Ωfit_sd = self.floor_fit_sd = None
            warnings.warn(
                f'SpectralDensityEstimate: S_{"".join(self.AB)} has no clear line between {fit_range[0]:g} and {fit_range[1]:g} Hz'
                f' that is wider than {self.min_bins_per_linewidth} frequency bins of {self.Δf:.4g} Hz, so Afit, Γfit,'
                ' Ωfit and temperature_via_fit are None. A narrow line needs longer segments (fewer num_segments, or a'
                ' longer trace), and one of several lines a fit_range of its own; pass fit=False if you only need the'
                ' spectrum',
                LevisimWarning, stacklevel=user_stacklevel(),
            )

    @staticmethod
    def fitting_func(f, A, Γ, Ω, floor=0.0):
        """ The line that fit_PSD fits, for f, Γ and Ω in Hz (see Trap.A_Hz for the amplitude) """
        return A * Γ / ((Ω**2 - f**2)**2 + (Γ*f)**2) + floor

    def _fit_line(self, Γ0, Ω0, debug):
        """ Does the work of fit_PSD and returns whether it found a line """
        # imported here, because measured_spectra imports this module (through spectral_estimates)
        from levisim.analysis.measured_spectra import fit_lorentzian_psd

        sidedness = 2 if self.one_sided else 1
        freqs, PSD_vals = self.get_plot_points(*self.fit_range)
        # a PSD is real; the values are stored as complex (shared with the CSD code path)
        freqs, PSD_vals = freqs[freqs > 0], np.real(PSD_vals)[freqs > 0]
        if len(freqs) < 5 or np.ptp(PSD_vals) == 0:
            return False

        if Ω0 is None:
            Ω0 = freqs[np.argmax(PSD_vals)]
        if Γ0 is None:
            # the area under a Lorentzian is π/2 times its height times its width
            above_floor = PSD_vals - np.median(PSD_vals)
            Γ0 = 2 / np.pi * np.sum(above_floor) * self.Δf / np.max(above_floor)
        if debug:
            logger.debug(
                'fit_PSD: range={}, freqs from {} to {} Hz, starting values Γ0={:.3f} Hz, Ω0={:.3f} Hz',
                self.fit_range, min(freqs), max(freqs), Γ0, Ω0,
            )

        Ω, Γ = Ω0 * Hz, max(Γ0, 2 * self.Δf) * Hz
        try:
            # without a line the fit can run away and overflow; such a result is refused below
            with np.errstate(all='ignore'):
                for _ in range(3):
                    band = np.abs(freqs - Ω / Hz) <= 10 * max(Γ / Hz, self.Δf)
                    # the one-sided spectrum is G = 2 · amplitude · |χ|² + floor
                    Ω, Γ, amplitude, floor = fit_lorentzian_psd(freqs[band], 2 / sidedness * PSD_vals[band], Ω, Γ)
                # fit params are all in Hz, since the PSDs curves x-axis values are in Hz
                fit_params = np.array([sidedness * amplitude / Γ / Hz**3, Γ / Hz, Ω / Hz, sidedness / 2 * floor])
                covariance_matrix = self._fit_covariance_matrix(freqs[band], *fit_params)
                # the diagonal elements of the covariance matrix are the variances of the fit parameters
                st_devs = np.sqrt(np.diag(covariance_matrix))
        except (ValueError, RuntimeError, np.linalg.LinAlgError):
            return False

        resolved = Γ / Hz >= self.min_bins_per_linewidth * self.Δf
        significant = np.all(st_devs[:2] < 0.5 * fit_params[:2])
        # the fit can end on a weaker line beside the one it started from
        highest = freqs[band][np.argmax(PSD_vals[band])]
        on_the_line = freqs[0] <= Ω / Hz <= freqs[-1] and abs(Ω / Hz - highest) < 2 * Γ / Hz
        if not (resolved and significant and on_the_line):
            return False

        self.fit_params, self.fit_params_covariance_matrix, self.fit_params_st_devs = fit_params, covariance_matrix, st_devs

        # convert the amplitude to angular variables like Γ and Ω. The Lorentzian Γ/((Ω²-ω²)²+Γ²ω²)
        # has dimensions time³, so this needs (2π)³ (see Trap.A_Hz).
        # Afit is then directly comparable to 2 kB T_eff / m (Trap.A at T_eff), ×2 if one-sided.
        to_angular = np.array([Hz**3, Hz, Hz, 1])
        self.Afit, self.Γfit, self.Ωfit, self.floor_fit = fit_params * to_angular
        self.Afit_sd, self.Γfit_sd, self.Ωfit_sd, self.floor_fit_sd = st_devs * to_angular

        # The autocorrelation of the trace falls as exp(-Γτ/2), and in the estimate it is multiplied by that
        # of the window, which starts as 1 - (w_first² + w_last²)/2 · τ/T_segment.
        window = np.ones(self.num_samples_per_segment) * self.window
        self.Γfit -= (window[0]**2 + window[-1]**2) / self.segment_time
        return True

    def _fit_covariance_matrix(self, freqs, A, Γ, Ω, floor):
        """
        Covariance matrix of fit_params, from the scatter of the estimate in the fitted bins

        The standard deviation of a PSD estimate is proportional to its mean, S(p), so with the relative
        derivatives J = ∂S/∂p / S the covariance matrix of the parameters p is ε² (JᵀJ)⁻¹. For n independent
        segments without a window ε² = 1/n. A window correlates neighbouring bins, and overlap correlates
        the segments; for a line that is smooth on the scale of a few bins they give, with segments of M
        samples that start every D samples and a window of unit mean square::

            ε² = 1/n Σ_j (2 - δ_j0) (1 - j/n) Σ_k w_k² w_(k+jD)² / M
        """
        denominator = (Ω**2 - freqs**2)**2 + (Γ*freqs)**2
        line = A * Γ / denominator
        # derivatives with respect to p/scale, so that JᵀJ is well conditioned
        scale = np.array([A, Γ, Ω, np.min(line + floor)])
        J = np.column_stack([
            line,
            line * (1 - 2 * (Γ*freqs)**2 / denominator),
            line * -4 * Ω**2 * (Ω**2 - freqs**2) / denominator,
            np.full_like(freqs, scale[3]),
        ]) / (line + floor)[:, None]

        ε2 = sum(weight * np.sum(w1**2 * w2**2) for weight, w1, w2 in self._overlapping_windows())
        ε2 /= self.num_samples_per_segment * self.num_segments_to_average * self.num_ensemble_members
        return ε2 * np.linalg.inv(J.T @ J) * np.outer(scale, scale)

    @property
    def temperature_via_fit(self):
        """
        Effective temperature from the fitted PSD amplitude

        Afit = 2 kB T_eff / m (two-sided), 4 kB T_eff / m (one-sided)

        i.e. T_eff = mΩfit²/kB times the variance in the fitted line, Afit/2Ωfit² (Afit/4Ωfit²). Along an axis with
        the rf field of a `PaulTrap`, `Trap.equipartition_factor` replaces mΩfit²/kB, and the variance includes the
        share in the micromotion lines beside the fitted one.

        None if there is no fit, and, with a LevisimWarning, if the trace is not in metres.
        [K]
        """
        if self.type != 'PSD' or getattr(self, 'Afit', None) is None:
            return None
        trap = getattr(self.source, 'trap', None)
        if trap is None or not self._gives_a_temperature():
            return None
        sidedness = 2 if self.one_sided else 1
        equipartition_factor, share = self._equipartition(self.Ωfit)
        return equipartition_factor * self.Afit / (2 * sidedness * self.Ωfit**2) / share
