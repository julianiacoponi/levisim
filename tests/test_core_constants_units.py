"""
Core physical constants and unit-conversion conventions.

`levisim.core.constants` holds the CODATA 2022 constants as literals under physics symbols, and
`levisim.core.units` stores conversion factors as plain floats (with the angular-frequency
family folding in a factor of 2*pi).
"""
import math
import re
from pathlib import Path

import pytest
import scipy
import scipy.constants

from levisim.core import constants, units

ROOT = Path(__file__).resolve().parents[1]
# CODATA 2022 from scipy 1.15
SCIPY_CODATA_2022 = tuple(int(x) for x in scipy.__version__.split('.')[:2]) >= (1, 15)


def test_exact_constants_agree_with_scipy():
    """The SI-exact constants (and those derived from them) are the same in every CODATA edition."""
    assert constants.π == scipy.constants.pi
    assert constants.ħ == scipy.constants.hbar
    assert constants.c == scipy.constants.speed_of_light
    assert constants.kB == scipy.constants.Boltzmann
    assert constants.e == scipy.constants.elementary_charge
    assert constants.g == scipy.constants.g
    assert constants.Avogadro == scipy.constants.Avogadro


@pytest.mark.skipif(not SCIPY_CODATA_2022, reason='scipy < 1.15 carries CODATA 2018')
def test_measured_constants_are_codata_2022():
    assert constants.u == scipy.constants.atomic_mass
    assert constants.ε0 == scipy.constants.epsilon_0
    assert constants.μ0 == scipy.constants.mu_0
    assert constants.G == scipy.constants.G


# engine file -> {name of the constant there: its name in levisim.core.constants}
ENGINE_CONSTANTS = {
    'levisim/web/static/free_space_tweezer/tweezer_physics.js': {'HBAR': 'ħ', 'C': 'c', 'KB': 'kB', 'EPS0': 'ε0'},
    'levisim/web/static/coherent_scattering_cavity/cavity_physics.js': {'HBAR': 'ħ', 'C': 'c', 'KB': 'kB', 'EPS0': 'ε0'},
    'levisim/web/static/magnetic_trap/magnetic_physics.js': {'MU0': 'μ0', 'G_ACCEL': 'g', 'KB': 'kB'},
    'levisim/web/static/paul_trap/paul_physics.js': {'E_CHARGE': 'e', 'KB': 'kB', 'G_ACCEL': 'g'},
    'levisim/web/static/two_tone_entanglement/two_tone_physics.js': {'HBAR': 'ħ', 'KB': 'kB'},
    'levisim/web/static/dark_focus_tweezer/dark_focus_physics.js': {'KB': 'kB', 'C_LIGHT': 'c'},
    'docs/ga/js/magnetic.js': {'MU0': 'μ0', 'G0': 'g'},
    'docs/ga/js/array.js': {'HBAR': 'ħ', 'KB': 'kB'},
    'fortran/src/constants.f90': {'hbar': 'ħ', 'c_light': 'c', 'kB': 'kB', 'eps0': 'ε0'},
}


@pytest.mark.parametrize('path', sorted(ENGINE_CONSTANTS))
def test_every_engine_carries_the_python_constants(path):
    """The JS labs, the GA page and the Fortran engine hard-code the CODATA 2022 digits of
    levisim.core.constants, to full double precision (a literal, not an expression such as 4π·1e-7)."""
    if not (ROOT / path).is_file():
        pytest.skip(f'{path} not present (e.g. a test run against an installed wheel)')
    text = (ROOT / path).read_text(encoding='utf-8')
    for name, python_name in ENGINE_CONSTANTS[path].items():
        found = re.findall(rf'\b{name}\s*=\s*([-+0-9.eE]+)(?:_dp)?\s*[;,!\n/]', text)
        assert found, f'{path}: no literal value for {name}'
        for literal in found:
            assert float(literal) == getattr(constants, python_name), (path, name, literal)


def test_no_engine_carries_other_digits_of_a_constant():
    """
    A number of a JavaScript or Fortran file within 0.5 % of a constant is that constant: this finds 3e8, 9.81, 1.38e-23
    and older CODATA digits, also in files that are missing in the list above
    """
    engines = [path for folder, pattern in (('levisim/web/static', '*.js'), ('docs/ga/js', '*.js'), ('fortran', '*.f90'))
               for path in (ROOT / folder).rglob(pattern) if 'vendor' not in path.parts]
    if not engines:
        pytest.skip('no sources of the engines here (e.g. a test run against an installed wheel)')
    number = re.compile(r'(?<![\w.])(\d+\.?\d*(?:[eE][-+]?\d+)?)(?:_dp)?(?![\w.])')
    found = set()
    for path in engines:
        for literal in set(number.findall(path.read_text(encoding='utf-8'))):
            for name in ('ħ', 'kB', 'e', 'ε0', 'μ0', 'c', 'g', 'G', 'u'):
                value = getattr(constants, name)
                if abs(float(literal) / value - 1) < 0.005:
                    assert float(literal) == value, (path.relative_to(ROOT), name, literal)
                    found.add(name)
    assert found >= {'ħ', 'kB', 'e', 'ε0', 'μ0', 'c', 'g'}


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
    assert units.ng == pytest.approx(1e-12, rel=1e-12, abs=0)
    assert units.fg == pytest.approx(1e-18, rel=1e-12, abs=0)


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


def test_dark_style_keeps_the_xmgrace_fonts_and_ticks_on_a_dark_background():
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    from matplotlib.colors import to_hex

    from levisim.core.plotting import (DARK_BACKGROUND, DARK_CMAP_NAME, DARK_LINE_COLOURS, set_plt_rcParams_to_dark_style,
                                       set_plt_rcParams_to_xmgrace_style)
    try:
        set_plt_rcParams_to_dark_style()
        set_plt_rcParams_to_dark_style()    # registering the colour map twice is harmless
        rc = plt.rcParams
        assert rc['font.sans-serif'][0] == 'Arial' and rc['xtick.direction'] == 'in' and rc['mathtext.fontset'] == 'cm'
        assert rc['figure.dpi'] == 180 and rc['lines.linewidth'] == plt.rcParams['lines.linewidth'] == 1.6
        assert to_hex(rc['axes.facecolor']) == DARK_BACKGROUND == to_hex(rc['savefig.facecolor'])
        assert [to_hex(c) for c in rc['axes.prop_cycle'].by_key()['color']] == DARK_LINE_COLOURS
        assert rc['image.cmap'] == DARK_CMAP_NAME
        cmap = matplotlib.colormaps[DARK_CMAP_NAME]
        assert to_hex(cmap(0.0)) == '#0b1220' and to_hex(cmap(1.0)) == '#ffe3d9'
        assert DARK_CMAP_NAME + '_r' in matplotlib.colormaps
        set_plt_rcParams_to_xmgrace_style()
        assert to_hex(plt.rcParams['axes.facecolor']) == '#ffffff' and plt.rcParams['image.cmap'] == 'viridis'
    finally:
        plt.style.use('default')
