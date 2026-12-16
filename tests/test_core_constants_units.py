"""
Core physical constants and unit-conversion conventions.

`levisim.core.constants` re-exports scipy's constants under physics symbols, and
`levisim.core.units` stores conversion factors as plain floats (with the angular-frequency
family folding in a factor of 2*pi).
"""
import math

import pytest
import scipy.constants

from levisim.core import constants, units


def test_scipy_constants_are_aliased_correctly():
    assert constants.π == scipy.constants.pi
    assert constants.ħ == scipy.constants.hbar
    assert constants.c == scipy.constants.speed_of_light
    assert constants.kB == scipy.constants.Boltzmann
    assert constants.e == scipy.constants.elementary_charge
    assert constants.u == scipy.constants.atomic_mass
    assert constants.ε0 == scipy.constants.epsilon_0
    assert constants.μ0 == scipy.constants.mu_0
    assert constants.g == scipy.constants.g
    assert constants.Avogadro == scipy.constants.Avogadro


def test_absolute_zero_and_lab_temperature():
    assert constants.absolute_zero == -scipy.constants.zero_Celsius
    assert constants.T_lab == 21.5 + scipy.constants.zero_Celsius


def test_standing_wave_phase_positions():
    """Phases are given as Phi = k*x0, so a node sits a quarter wavelength from an antinode."""
    assert constants.antinode == 0
    assert constants.halfnode == math.pi / 4
    assert constants.node == math.pi / 2


def test_si_prefixes():
    assert units.metre == 1
    assert units.cm == 1e-2
    assert units.mm == 1e-3
    assert units.nm == 1e-9
    assert units.pm == 1e-12


def test_time_prefixes():
    assert units.second == 1
    assert units.ms == 1e-3
    assert units.ns == 1e-9


def test_megasamples_is_the_name_trace_info_relies_on():
    assert units.megasamples == 1e6


def test_angular_frequency_family_carries_the_factor_of_two_pi():
    assert units.Hz == pytest.approx(2 * math.pi)
    assert units.kHz == pytest.approx(1e3 * 2 * math.pi)
    assert units.MHz == pytest.approx(1e6 * 2 * math.pi)
    assert units.GHz == pytest.approx(1e9 * 2 * math.pi)
    assert units.THz == pytest.approx(1e12 * 2 * math.pi)


def test_plain_hertz_family_does_not():
    assert units.hertz == 1
    assert units.kiloHz == 1e3
    assert units.megaHz == 1e6
    assert units.gigaHz == 1e9
    assert units.teraHz == 1e12


def test_mass_prefixes_are_relative_to_grams():
    assert units.kg == 1
    assert units.grams == 1e-3
    assert units.ng == pytest.approx(1e-12)
    assert units.fg == pytest.approx(1e-18)


def test_pressure_conversions():
    assert units.bar == 100_000
    assert units.mbar == pytest.approx(100)
    assert units.torr == pytest.approx(101325 / 760)


def test_xmgrace_style_falls_back_from_arial_without_findfont_warnings(caplog):
    """#177: Arial heads a sans-serif fallback list ending in DejaVu Sans (matplotlib's bundled font)"""
    import logging

    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt

    from levisim.core.plotting import set_plt_rcParams_to_xmgrace_style
    try:
        set_plt_rcParams_to_xmgrace_style()
        assert plt.rcParams['font.sans-serif'][0] == 'Arial' and plt.rcParams['font.sans-serif'][-1] == 'DejaVu Sans'
        with caplog.at_level(logging.WARNING, logger='matplotlib.font_manager'):
            fig, ax = plt.subplots()
            ax.set_title('x')
            fig.canvas.draw()
            plt.close(fig)
        assert not [r for r in caplog.records if 'findfont' in r.getMessage()]
    finally:
        plt.style.use('default')
