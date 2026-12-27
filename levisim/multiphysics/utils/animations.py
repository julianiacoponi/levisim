"""
Animations of the spectra of a MultiTrap as its parameters are varied (heatmaps and slices)
"""

from copy import deepcopy
import io
from pathlib import Path
import tempfile
import warnings

import numpy as np
from tqdm import tqdm

from levisim.core.logger import logger
from levisim.core.constants import ħ, kB
from levisim.core.units import Hz
from levisim.core.warnings import LevisimWarning, user_stacklevel
from levisim.core.colours import discrete_viridis, discrete_plasma, discrete_magma

from levisim.multiphysics.multitrap import MultiTrap
from levisim.multiphysics.enums.quantum_linear_theory_method import QuantumLinearTheoryMethod
from levisim.multiphysics.enums.spectrum import SpectrumType
from levisim.multiphysics.enums.parameter import ParameterType


__all__ = [
    'spectrum_type_to_latex',
    'spectrum_type_to_units',
    'calculate_phonons_and_temperatures_from_PSD',
    'calculate_spectra_across_y_range_for_one_frame',
    'title_string_for_one_frame',
    'calculate_spectra_for_all_frames',

    'generate_heatmap_animation_frames',
    'generate_slices_animation_frames',
    'animate_spectra',
    'display_gif',
]


def spectrum_type_to_latex(spectrum_type, **kwargs):
    """
    Returns a latex symbol string given a choice of spectrum
    """
    if spectrum_type == SpectrumType.HETERODYNE:
        return '$S_{het}$'

    if spectrum_type == SpectrumType.HOMODYNE:
        return '$S_{hom}$'

    PSD_label = kwargs.get('PSD_label')
    j, n = PSD_label[0], PSD_label[1:]
    sub = f'{j}_{n} {j}_{n}'
    return f'$S_{{{sub}}}$'


def spectrum_type_to_units(spectrum_type):
    """
    Returns a units string given a choice of spectrum

    The optical spectra are those of the field that leaves the cavity, a flux of photons, so they have no
    dimension (photons/s per Hz) and shot noise is 1.
    """
    if spectrum_type.is_optical:
        return '[shot-noise units]'
    return '[m²/Hz]'


def calculate_area(mtrap, values):
    """
    Take the area under the given spectral values, one per frequency of `mtrap.ω_range` in its order
    """
    order = np.argsort(mtrap.ω_range)
    return np.trapezoid(np.asarray(values)[order], mtrap.ω_range[order] / Hz)


def estimate_area_error(mtrap, label):
    """
    Estimate the relative error of the area under the PSD of a dimension on the grid `mtrap.ω_range`

    Every eigenvalue λ of the drift matrix gives a Lorentzian line at Im λ of full width 2|Re λ|, whose
    trapezoidal sum on the grid is compared with its integral. A line that the grid does not hold counts as 1,
    and one that a single point of a coarse grid hits as more. The lines are weighted by the participation of
    the dimension in that normal mode over the width (their area if every dimension is heated alike), so a
    line in which it takes no part does not count.
    """
    ω = np.sort(mtrap.ω_range)
    λ, modes = np.linalg.eig(mtrap.drift_matrix)
    b = 2 + 2 * mtrap.label_to_index[label]     # the operators are a, a†, then b, b† of every dimension
    participation = np.sum(np.abs(modes[b:b + 2] * np.linalg.pinv(modes)[:, b:b + 2].T), axis=0)
    width = 2 * np.maximum(np.abs(λ.real), mtrap.stability_tolerance)
    area = participation / width

    # the integrals over all ω, or over the half line that the range is on
    side = 1 if ω[0] >= 0 else -1 if ω[-1] <= 0 else 0
    integral = 0.5 + side * np.arctan(2 * λ.imag / width) / np.pi if side else np.ones(len(λ))
    on_grid = np.array([
        np.trapezoid(w / (2 * np.pi) / ((ω - centre)**2 + (w / 2)**2), ω) for w, centre in zip(width, λ.imag)
    ])
    return np.sum(area * np.abs(on_grid - integral)) / np.sum(area * integral)


def calculate_phonons_and_temperatures_from_PSD(mtrap, Sqq_values, label, zpf_scaled=False):
    """
    Take the area under the given PSD to find the number of phonons and temperature

    The grid has to hold the lines of the dimension and their wings, with steps well below the full widths
    2|Re λ| of the lines at Im λ (λ: `mtrap.drift_eigenvalues`), of which those of dark modes can be tens of
    hertz wide or less. A LevisimWarning is issued if the area on this grid is wrong by more than about 5 %.
    `mean_phonon_numbers(steady_state_covariance(mtrap))` needs no grid: it gives the photon number of the
    cavity, then the phonon number of every dimension. It averages over position and momentum, whose variances
    a strong coupling makes different, whereas the area below is that of the position alone.

    Args:
        mtrap: the MultiTrap that the spectrum belongs to
        Sqq_values: position PSD S_qq(ω) at the frequencies `mtrap.ω_range`, in their order
        label: the dimension, e.g. 'x1'
        zpf_scaled: whether the PSD is in units of the squared zero-point motion per Hz, not m²/Hz

    Returns:
        the mean phonon number n, the temperature n ħΩ/kB and the temperature from equipartition [K]

    ::

        - MultiTrap's position PSD S_QQ(ω) is an unsymmetrized quantum PSD:
            ∫_0^∞ S_QQ(ω) dω/(2π) = n + 1   (Stokes / emission sideband)
            ∫_{-∞}^0 S_QQ(ω) dω/(2π) = n    (anti-Stokes / absorption sideband)
            ∫_{-∞}^∞ S_QQ(ω) dω/(2π) = 2n + 1
            ∴
            n = area_+ - 1  (positive-only ω_range)
            n = ½(area - 1) (two-sided ω_range)
        - area under (two-sided) PSD of variable = variance of variable
            〈q²〉= (1/2π) ∫ Sqq(Ω)dΩ = (2n + 1) x_zpf²
        - equipartition theorem states: kinetic energy from oscillation = thermal energy
            ½mΩ²〈q²〉 = ½kB×T
            ∴
            T = (mΩ² / kB) × 〈q²〉
    """
    jn = mtrap.dimensions[label]
    ħΩ = ħ * jn.Ω

    area_error = estimate_area_error(mtrap, label)
    if area_error > 0.05:
        warnings.warn(
            f'The grid ω_range does not cover the lines of {label}, or its steps are too large for them: the area under'
            f' the PSD is wrong by about {area_error:.0%}, and with it the phonon number and the temperatures. Use steps'
            ' well below the linewidths 2|Re λ| around the frequencies Im λ of mtrap.drift_eigenvalues, or'
            ' mean_phonon_numbers(steady_state_covariance(mtrap)), which needs no grid.',
            LevisimWarning, stacklevel=user_stacklevel(),
        )

    # convert Sqq(Ω)dΩ to Sqq(f)df with Hz = 2π
    raw_area = calculate_area(mtrap, Sqq_values)
    raw_SQQ = raw_area if zpf_scaled else raw_area / jn.zpf**2

    if np.min(mtrap.ω_range) >= 0:
        # positive-frequency (Stokes) sideband integrates to n + 1, not (2n + 1)/2
        phonons = raw_SQQ - 1.0
        SQQ_area = 2.0 * phonons + 1.0
    elif np.max(mtrap.ω_range) <= 0:
        # negative-frequency (anti-Stokes) sideband integrates to n
        phonons = raw_SQQ
        SQQ_area = 2.0 * phonons + 1.0
    else:
        # two-sided integral spans both ±Ω sidebands: ∫_{-∞}^∞ S_QQ dω/(2π) = 2n + 1
        SQQ_area = raw_SQQ
        phonons = 0.5 * (SQQ_area - 1.0)

    q_variance = SQQ_area * jn.zpf**2
    temperature_via_phonons = phonons * ħΩ / kB

    equipartition_factor = jn.m * jn.Ω**2 / kB
    temperature_via_variance = equipartition_factor * q_variance

    return phonons, temperature_via_phonons, temperature_via_variance


def update_parameter_in_multitrap_kwargs(multitrap_kwargs, parameter, new_value):
    """
    Updates the given parameter from `Multitrap` instance to the given value
    """
    multitrap_kwargs = deepcopy(multitrap_kwargs)
    logger.debug(f'Updating {parameter.type} to {new_value / parameter.units:{parameter.format_specifier}}{parameter.unit_symbol}')

    if parameter.type == ParameterType.LIGHT_MECH_COUPLING:
        if not multitrap_kwargs.get('toy_params'):
            raise ValueError('The light-mechanical coupling can only be set for toy parameters: a physical system calculates its own')
        multitrap_kwargs['toy_params']['toy_gx'] = new_value
        multitrap_kwargs['toy_params']['toy_gy'] = new_value

    elif parameter.type == ParameterType.PHASE_OF_2ND_TWEEZER:
        # MultiTrap reads tweezer phases from φn_dict (toy_params['φn_dict'] for toy parameters,
        # the φn_dict keyword for physical ones); a 'φ2' key used to be set here, which MultiTrap
        # ignores, so every frame showed the same system
        toy_params = multitrap_kwargs.get('toy_params')
        if toy_params:
            # keep the other traps' phases, which default to φ_odd_n / φ_even_n
            φn_dict = {
                n: toy_params.get('φn_dict', {}).get(n, toy_params.get('φ_odd_n' if n % 2 else 'φ_even_n', 0.0))
                for n in range(1, multitrap_kwargs['num_traps'] + 1)
            }
            φn_dict[2] = new_value
            toy_params['φn_dict'] = φn_dict
        else:
            multitrap_kwargs['φn_dict'] = {**multitrap_kwargs.get('φn_dict', {}), 2: new_value}

    elif parameter.type == ParameterType.HOMODYNE_ANGLE:
        multitrap_kwargs['cavity_kwargs']['θhom'] = new_value

    elif parameter.type == ParameterType.CAVITY_DETUNING:
        multitrap_kwargs['cavity_kwargs']['Δ'] = new_value

    elif parameter.type == ParameterType.OPTICAL_DAMPING:
        multitrap_kwargs['cavity_kwargs']['κ'] = new_value

    elif parameter.type == ParameterType.AIR_PRESSURE:
        multitrap_kwargs['gas_kwargs']['P'] = new_value
    elif parameter.type == ParameterType.AIR_TEMPERATURE:
        multitrap_kwargs['gas_kwargs']['T'] = new_value

    elif parameter.type == ParameterType.EVALUATION_ORDER:
        multitrap_kwargs['evaluation_order'] = int(new_value)

        # change the calculation method depending on whether evaluating at highest order or not
        axes = multitrap_kwargs['Cartesian_axes_per_trap']
        axes_count = int(axes) if isinstance(axes, (int, np.integer)) else len(axes)
        num_dimensions = multitrap_kwargs['num_traps'] * axes_count
        if multitrap_kwargs['evaluation_order'] == num_dimensions:
            multitrap_kwargs['QLT_method'] = QuantumLinearTheoryMethod.NUMERICAL_HYBRIDISATION
        elif multitrap_kwargs['evaluation_order'] < num_dimensions:
            multitrap_kwargs['QLT_method'] = QuantumLinearTheoryMethod.POWER_SERIES_HYBRIDISATION

    else:
        msg = f'update_parameter_in_multitrap_kwargs does not know how to set {parameter.type!r}'
        logger.error(msg)
        raise ValueError(msg)

    return multitrap_kwargs


def calculate_spectra_across_y_range_for_one_frame(
    multitrap_kwargs,
    spectrum_type,
    y,
    frame,
    frame_value,
    method=QuantumLinearTheoryMethod.NUMERICAL_HYBRIDISATION,
    **kwargs,
):
    """
    Given a value of the frame variable, returns a spectrum calculated at each value in the
    y-variable's range

    `spectrum_type` is HETERODYNE, HOMODYNE or POSITION_PSD (of the dimension `PSD_label`); ValueError for others.
    """
    if spectrum_type == SpectrumType.POSITION_PSD:
        PSD_label = kwargs.get('PSD_label', 'x1')
    elif not spectrum_type.is_optical:
        raise ValueError(f'The animations show homodyne and heterodyne spectra and position PSDs, not {spectrum_type!r}')

    # define the value for this frame
    multitrap_kwargs = update_parameter_in_multitrap_kwargs(multitrap_kwargs, frame, frame_value)

    # calculate the spectrum at each y-value
    spectra_across_y_range = np.zeros(shape=(len(multitrap_kwargs['ω_range']), len(y.range)))

    area_across_y_range = []
    phonons_across_y_range = []
    T_ph_across_y_range = []
    T_var_across_y_range = []

    for yy, y_value in enumerate(y.range):
        multitrap_kwargs = update_parameter_in_multitrap_kwargs(multitrap_kwargs, y, y_value)
        # an EVALUATION_ORDER parameter picks the method through multitrap_kwargs['QLT_method']
        QLT_method = multitrap_kwargs.pop('QLT_method', method)
        mtrap = MultiTrap(**multitrap_kwargs)

        if spectrum_type == SpectrumType.HETERODYNE:
            spectra_across_y_range[:, yy] = mtrap.heterodyne_spectrum(QLT_method)
            area = calculate_area(mtrap, spectra_across_y_range[:, yy])
            area_across_y_range.append(area)

        elif spectrum_type == SpectrumType.HOMODYNE:
            spectra_across_y_range[:, yy] = mtrap.homodyne_spectrum(QLT_method)
            area = calculate_area(mtrap, spectra_across_y_range[:, yy])
            area_across_y_range.append(area)

        elif spectrum_type == SpectrumType.POSITION_PSD:
            # in m²/Hz, as calculate_phonons_and_temperatures_from_PSD divides by the zpf²
            _, psd_dict = mtrap.all_position_power_spectra(QLT_method, zpf_scaled=False)
            spectra_across_y_range[:, yy] = psd_dict[PSD_label]

            ph, T_ph, T_var = calculate_phonons_and_temperatures_from_PSD(
                mtrap,
                spectra_across_y_range[:, yy],
                PSD_label,
            )
            phonons_across_y_range.append(ph)
            T_ph_across_y_range.append(T_ph)
            T_var_across_y_range.append(T_var)

    info_for_one_frame = {
        'Area': area_across_y_range,
        'Phonons': phonons_across_y_range,
        'Temperature via phonons': T_ph_across_y_range,
        'Temperature via variance': T_var_across_y_range,
    }

    return spectra_across_y_range.T, info_for_one_frame


def parameter_values(mtrap):
    """
    The values that the parameters of the animations have in a MultiTrap, as {ParameterType: value}

    Without the phase of the second tweezer if there is none, and without the light-mechanical coupling if
    it is not the same for every x and y dimension.
    """
    values = {
        ParameterType.CAVITY_DETUNING: mtrap.cavity.Δ,
        ParameterType.OPTICAL_DAMPING: mtrap.cavity.κ,
        ParameterType.AIR_PRESSURE: mtrap.gas.P,
        ParameterType.AIR_TEMPERATURE: mtrap.gas.T,
        ParameterType.HOMODYNE_ANGLE: mtrap.cavity.θhom,
        ParameterType.EVALUATION_ORDER: mtrap.evaluation_order,
    }
    if mtrap.num_traps > 1:
        values[ParameterType.PHASE_OF_2ND_TWEEZER] = mtrap.φn_dict[2]
    couplings = {dim.g for label, dim in mtrap.dimensions.items() if label[0] in 'xy'}
    if len(couplings) == 1:
        values[ParameterType.LIGHT_MECH_COUPLING] = couplings.pop()
    return values


def title_string_for_one_frame(
    multitrap_kwargs,
    spectrum_type,
    y, frame, frame_value,
    all_parameters,
    **kwargs,
):
    """
    The title of one frame: the system, the two parameters that vary, and the values of the others of
    `all_parameters` in that system (see `parameter_values`)
    """
    frame_kwargs = update_parameter_in_multitrap_kwargs(multitrap_kwargs, frame, frame_value)
    method = frame_kwargs.pop('QLT_method', kwargs.get('method'))
    with warnings.catch_warnings():
        # the calculation of the frame has already issued them
        warnings.simplefilter('ignore', LevisimWarning)
        values = parameter_values(MultiTrap(**frame_kwargs))
    left_out = {y.type, frame.type}
    if spectrum_type != SpectrumType.HOMODYNE:
        left_out.add(ParameterType.HOMODYNE_ANGLE)
    if method != QuantumLinearTheoryMethod.POWER_SERIES_HYBRIDISATION:
        left_out.add(ParameterType.EVALUATION_ORDER)
    others = [param for _type, param in all_parameters.items() if _type in values and _type not in left_out]
    symbols_str = ', '.join(param.symbol for param in others)
    values_str = ', '.join(
        f'{values[param.type] / param.units:{param.format_specifier}}{param.unit_symbol}' for param in others
    )
    others_str = f'\n({symbols_str})=({values_str})' if others else ''

    return (
        f'{multitrap_kwargs["num_traps"]}×{multitrap_kwargs["Cartesian_axes_per_trap"]} system'
        f'\n'
        f'{spectrum_type_to_latex(spectrum_type, **kwargs)}(ω, {y.symbol})'
        f' at '
        f'{frame.symbol}'
        f'='
        f'{frame_value / frame.units:{frame.format_specifier}}{frame.unit_symbol}'
        f'{others_str}'
    )


def calculate_spectra_for_all_frames(
    multitrap_kwargs,
    spectrum_type,
    y, frame,
    **kwargs,
):
    """
    Calculates the spectra across the y range for every frame value

    Returns (spectra per frame, their global (min, max), info per frame).
    """
    all_spectra = []
    info_for_all_frames = []
    global_min = float('inf')
    global_max = float('-inf')
    description = f'{repr(frame.type)} calculation'
    for frame_value in tqdm(frame.range, desc=description):
        spectra, info_for_one_frame = calculate_spectra_across_y_range_for_one_frame(
            multitrap_kwargs,
            spectrum_type,
            y,
            frame,
            frame_value,
            **kwargs,
        )
        info_for_all_frames.append(info_for_one_frame)
        all_spectra.append(spectra)
        global_min = min(global_min, spectra.min())
        global_max = max(global_max, spectra.max())

    limits = global_min, global_max

    return all_spectra, limits, info_for_all_frames


def generate_heatmap_animation_frames(
    multitrap_kwargs,
    all_parameters,
    x, y, frame,
    spectrum_type,

    all_spectra_by_frame,
    limits,
    info_for_all_frames,

    **kwargs,
):
    """
    Draws a heatmap of the spectra over frequency and the y parameter for each frame value

    Returns (fig, animation frames).
    """

    import matplotlib.colors as mcolors
    import matplotlib.pyplot as plt

    global_min, global_max = limits

    if spectrum_type == SpectrumType.HOMODYNE:
        squeezed_threshold = 1
        norm_positive = mcolors.LogNorm(
            vmin=squeezed_threshold,
            vmax=max(global_max, squeezed_threshold * 1.01),
        )
    else:
        vmin_safe = global_min if global_min > 0 else 1e-30
        vmax_safe = max(global_max, vmin_safe * 10.0)
        norm = mcolors.LogNorm(vmin=vmin_safe, vmax=vmax_safe)

    animation_frames = []
    fig, heatmap_ax = plt.subplots(figsize=(8, 8), dpi=200)
    heatmap_ax.set_xlabel('Frequency, ω/2π [kHz]')
    heatmap_ax.set_ylabel(f'{y.symbol} {y.unit_string}')
    if spectrum_type == SpectrumType.HOMODYNE:
        fig.subplots_adjust(bottom=0.2, top=0.88)
    else:
        fig.subplots_adjust(top=0.88)

    for ii, frame_value in enumerate(frame.range):
        title_str = title_string_for_one_frame(
            multitrap_kwargs,
            spectrum_type,
            y, frame,
            frame_value,
            all_parameters,
            **kwargs,
        )
        title = heatmap_ax.text(
            # position above the plot
            0.5, 1.03,
            title_str,
            size='small',
            ha='center',
            transform=heatmap_ax.transAxes,
        )

        # next, generate the heatmap frames
        if spectrum_type == SpectrumType.HOMODYNE:
            S_hom = all_spectra_by_frame[ii]

            # split into squeezed and non-squeezed
            non_squeezed = np.where(S_hom >= squeezed_threshold, S_hom, np.nan)
            squeezed = np.where(S_hom < squeezed_threshold, S_hom, np.nan)

            # plot non-squeezed values on a log scale
            pc_positive = heatmap_ax.pcolormesh(
                x,
                y.axis_range,
                non_squeezed,
                cmap='Wistia_r',
                norm=norm_positive,
                shading='nearest',
            )
            # plot squeezed values on a linear scale
            pc_negative = heatmap_ax.pcolormesh(
                x,
                y.axis_range,
                squeezed,
                cmap='coolwarm',
                # (a colour scale needs a range even if the light is squeezed nowhere)
                vmin=min(global_min, 0.99 * squeezed_threshold),
                vmax=squeezed_threshold,
                shading='nearest',
            )
            animation_frames.append([pc_positive, pc_negative, title])

        else:
            pc_mesh = heatmap_ax.pcolormesh(
                x,
                y.axis_range,
                all_spectra_by_frame[ii],
                shading='nearest',
                norm=norm,
                cmap='plasma' if spectrum_type == SpectrumType.HETERODYNE else 'viridis',
            )
            animation_frames.append([pc_mesh, title])

    # lastly, add legend/colourbar outside of frame loop
    if spectrum_type == SpectrumType.HOMODYNE:
        # [left, bottom, width, height]
        cax_positive = fig.add_axes([0.1, 0.05, 0.35, 0.03])
        cbar_positive = plt.colorbar(pc_positive, cax=cax_positive, orientation='horizontal')
        cbar_positive.ax.xaxis.set_label_position('top')
        cbar_positive.set_label('Non-Squeezed $S_{hom} ≥ 1$')

        cax_negative = fig.add_axes([0.5, 0.05, 0.35, 0.03])
        cbar_negative = plt.colorbar(pc_negative, cax=cax_negative, orientation='horizontal')
        cbar_negative.ax.xaxis.set_label_position('top')
        cbar_negative.set_label('Squeezed $S_{hom} < 1$')
    else:
        cbar = fig.colorbar(pc_mesh, ax=heatmap_ax, location='right', pad=0.1)
        cbar.set_label(f'{spectrum_type_to_latex(spectrum_type, **kwargs)} {spectrum_type_to_units(spectrum_type)}')

    return fig, animation_frames


def generate_slices_animation_frames(
    multitrap_kwargs,
    all_parameters,
    x, y, frame,
    spectrum_type,

    all_spectra_by_frame,
    limits,
    info_for_all_frames,

    **kwargs,
):
    """
    Draws the spectrum for each y value, with its area (optical spectra) or phonons and temperatures
    (position PSDs) below, for each frame value

    Returns (fig, animation frames).
    """
    import matplotlib.pyplot as plt

    global_min, global_max = limits

    figsize = kwargs.get('figsize', (6, 6))
    dpi = kwargs.get('dpi', 150)
    fig = plt.figure(layout='constrained', figsize=figsize, dpi=dpi)
    if spectrum_type.is_optical:
        if spectrum_type == SpectrumType.HETERODYNE:
            colours = discrete_plasma[len(y.axis_range)]
        elif spectrum_type == SpectrumType.HOMODYNE:
            colours = discrete_magma[len(y.axis_range)]

        ax_dict = fig.subplot_mosaic(
            [
                ['spectra', 'spectra', 'spectra'],
                ['spectra', 'spectra', 'spectra'],
                ['spectra', 'spectra', 'spectra'],
                ['Area', 'Area', 'Area'],
                ['Area', 'Area', 'Area'],
                ['frame', 'frame', 'frame'],
            ],
        )

    else:
        colours = discrete_viridis[len(y.axis_range)]
        ax_dict = fig.subplot_mosaic(
            [
                ['spectra', 'spectra', 'spectra'],
                ['spectra', 'spectra', 'spectra'],
                ['spectra', 'spectra', 'spectra'],
                ['Phonons', 'Temperature via phonons', 'Temperature via variance'],
                ['Phonons', 'Temperature via phonons', 'Temperature via variance'],
                ['frame', 'frame', 'frame'],
            ],
        )

    spectrum_ax = ax_dict['spectra']
    spectrum_ax.grid(True)
    spectrum_ax.set_yscale('log')
    spectrum_ax.set_xlabel('Frequency, ω/2π [kHz]')
    spectrum_ax.set_ylabel(f'{spectrum_type_to_latex(spectrum_type, **kwargs)}(ω) {spectrum_type_to_units(spectrum_type)}')

    frame_ax = ax_dict['frame']
    frame_ax.grid(True)
    frame_ax.set_yticks(ticks=[1], labels=[f'{frame.symbol}'])
    frame_ax.set_xlabel(f'{frame.unit_string}')

    if spectrum_type.is_optical:
        info_keys = ['Area']
    else:
        info_keys = [
            'Phonons',
            'Temperature via phonons',
            'Temperature via variance',
        ]
    for key in info_keys:
        info_ax = ax_dict[key]
        info_ax.set_title(f'(Normalised)\n{key}', size='small')
        info_ax.set_xlabel(f'{repr(y.type)}')
        info_ax.set_yscale('log')
        info_ax.set_ylim(1e-1, 1e1)
        info_ax.tick_params(axis='y', labelsize='x-small')
        info_ax.set_xticks(y.range)
        info_ax.grid(True)

    animation_frames = []
    for frame_index, frame_value in enumerate(frame.range):
        title_str = title_string_for_one_frame(
            multitrap_kwargs,
            spectrum_type,
            y, frame,
            frame_value,
            all_parameters,
            **kwargs,
        )
        title = spectrum_ax.text(
            # position above the plot
            0.5, 1.03,
            title_str,
            # size='large',
            ha='center',
            transform=spectrum_ax.transAxes,
        )
        frame_components = [title]

        frame_bar_container = frame_ax.barh(1, frame_value / frame.units, color='k')
        frame_bar = frame_bar_container.get_children()[0]
        frame_components.append(frame_bar)

        # plot in reverse order so highest order is on top
        for y_index, spectrum in enumerate(all_spectra_by_frame[frame_index]):
            line, = spectrum_ax.plot(
                x, spectrum,
                color=colours[y_index],
                # lw=8 - 2 * y_index,
                # ls=next(linestyles),
                label=f'{y.range[y_index] / y.units:{y.format_specifier}}' if frame_index == 0 else '',
            )
            frame_components.append(line)

        for key in info_keys:
            info_ax = ax_dict[key]
            max_order_info = info_for_all_frames[frame_index][key][-1]
            for y_index, info in enumerate(info_for_all_frames[frame_index][key]):
                bar_container = info_ax.bar(
                    y.range[y_index],
                    info / max_order_info,
                    color=colours[y_index],
                )
                bar = bar_container.get_children()[0]
                frame_components.append(bar)

        animation_frames.append(frame_components)

    spectrum_ax.legend(
        title=f'{repr(y.type)} {y.unit_string}',
        prop={'size': 'x-small'},
    )

    return fig, animation_frames


def animate_spectra(
    animation_type,
    multitrap_kwargs,
    all_parameters,
    x, y, frame,
    spectrum_type,
    **kwargs,
):
    """
    Animates the spectra as the frame parameter is varied, as a 'heatmap' or 'slices' animation

    Saved as an .mp4 if save_mp4=True. Returns the matplotlib ArtistAnimation.
    """
    from matplotlib.animation import ArtistAnimation

    all_spectra_by_frame, limits, info_for_all_frames = calculate_spectra_for_all_frames(
        multitrap_kwargs,
        spectrum_type,
        y, frame,
        **kwargs,
    )

    frame_func = {
        'heatmap': generate_heatmap_animation_frames,
        'slices': generate_slices_animation_frames,
    }[animation_type]

    fig, animation_frames = frame_func(
        multitrap_kwargs,
        all_parameters,
        x, y, frame,
        spectrum_type,

        all_spectra_by_frame,
        limits,
        info_for_all_frames,

        **kwargs,
    )

    # make each animation 5s long
    interval = kwargs.get('animation_length_ms', 5_000) // len(frame.range)
    logger.debug('Animation frame interval = {} ms', interval)
    if kwargs.get('reverse_animation', False):
        animation_frames = animation_frames[::-1]
    animation = ArtistAnimation(fig, animation_frames, interval=interval, blit=False)

    if kwargs.get('save_mp4', False):
        if spectrum_type.is_optical:
            label = repr(spectrum_type)
        else:
            label = f'{kwargs.get("PSD_label")} PSD'

        num_traps = multitrap_kwargs['num_traps']
        Cartesian_axes_per_trap = multitrap_kwargs['Cartesian_axes_per_trap']
        axes_count = (
            int(Cartesian_axes_per_trap)
            if isinstance(Cartesian_axes_per_trap, (int, np.integer))
            else len(Cartesian_axes_per_trap)
        )
        N = num_traps * axes_count

        save_name = (
            f'{N}D'
            f' {num_traps}x{axes_count} system'
            f' - {repr(y.type)} vs {repr(frame.type)}'
            f' {label}'
            f' {animation_type}'
            f'.mp4'
        )
        animation.save(save_name, writer='ffmpeg')

    return animation


def display_gif(anim, fps=15, dpi=140, *, max_colors=192, close_figure=True):
    """
    Render a matplotlib animation to an in-memory GIF and wrap it in ``IPython.display.Image``.

    Unlike HTML5 video or JSHTML widgets, an embedded GIF plays natively in GitHub's ``.ipynb``
    viewer as well as JupyterLab / VS Code notebooks.

    Args:
        anim: A matplotlib ``Animation`` (e.g. ``FuncAnimation`` or ``ArtistAnimation``).
        fps: Frames per second for the GIF (default 15).
        dpi: Resolution in dots per inch (default 140).
        max_colors: Optional palette size (2–256) for Pillow ``FASTOCTREE`` quantization
            without dithering (default 192). Pass ``None`` to skip re-quantization.
        close_figure: If True (default), close ``anim._fig`` after rendering so Jupyter does not
            also display a duplicate static frame below the GIF.

    Returns:
        ``IPython.display.Image(data=gif_bytes, format='gif')`` when IPython is available, or the
        raw ``bytes`` of the GIF otherwise.
    """
    import matplotlib.pyplot as plt
    from matplotlib.animation import PillowWriter

    with tempfile.TemporaryDirectory() as tmpdir:
        gif_path = Path(tmpdir) / 'animation.gif'
        anim.save(str(gif_path), writer=PillowWriter(fps=fps), dpi=dpi)
        if max_colors is not None:
            from PIL import Image as PILImage

            with PILImage.open(gif_path) as im:
                duration = im.info.get('duration', int(round(1000 / fps)))
                frames = []
                for idx in range(getattr(im, 'n_frames', 1)):
                    im.seek(idx)
                    rgb = im.convert('RGB')
                    frames.append(
                        rgb.quantize(
                            colors=int(max_colors),
                            method=PILImage.Quantize.FASTOCTREE,
                            dither=PILImage.Dither.NONE,
                        )
                    )
            buf = io.BytesIO()
            frames[0].save(
                buf,
                format='GIF',
                save_all=True,
                append_images=frames[1:],
                duration=duration,
                loop=0,
                optimize=True,
            )
            gif_bytes = buf.getvalue()
        else:
            gif_bytes = gif_path.read_bytes()

    if close_figure and getattr(anim, '_fig', None) is not None:
        plt.close(anim._fig)

    try:
        from IPython.display import Image
        return Image(data=gif_bytes, format='gif')
    except ImportError:
        return gif_bytes
