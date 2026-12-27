"""The pages of the cavity lab and of the tweezer lab, used as a visitor uses them.

Each lab's own index.html and app.js run in node (web_page_harness.py). The tests press the presets, move the sliders
and drag the parts on the bench, then compare the numbers and curves that the page shows with those that the Python
library gives for the parameters which the visitor has set. Needs node and the ``three`` npm package (``npm ci``).
"""

import json
import re

import numpy as np
import pytest
import web_page_harness
from scipy.constants import c, epsilon_0 as ε0, hbar as ħ, pi as π

from levisim.web.server import compute_cavity_spectra, compute_tweezer_spectra, run_tweezer_simulation

pytestmark = [
    pytest.mark.web,
    pytest.mark.skipif(not web_page_harness.available(), reason='needs node and the three npm package (npm ci)'),
]


PREFIXES = {'mK': 1e3, 'μK': 1e6, 'mHz': 1e3}   # units smaller than those of the telemetry


def shows(text: str, value: float | None) -> bool:
    """True if the number at the start of the read-out `text` is `value`, rounded to the digits shown; a dash for None"""
    if value is None:
        return text == '—'
    value *= PREFIXES.get(text.split()[-1], 1)
    number = re.match(r'[+-]?\d+(?:\.\d+)?(?:e[+-]?\d+)?', text).group()
    mantissa, _, exponent = number.partition('e')
    last_digit = 10.0 ** (int(exponent or 0) - len(mantissa.partition('.')[2]))
    return abs(float(number) - value) <= 0.501 * last_digit


# --------------------------------------------------------------------------------------------------
# Cavity lab
# --------------------------------------------------------------------------------------------------

# the page's parameters after loading, as a visitor reads them from the controls
QUICKSTART = dict(
    mode='physical', num_traps=2, axes_per_trap=2, delta_kHz=-450.0, finesse=40_000.0, phi_sw_pi=0.5, theta_hom_deg=45.0,
    phi_deg_list=[0.0, 30.0], theta_deg_list=[45.0, 45.0], power_mW=485.0, pressure_mbar=1e-6, photon_recoil=True, auto_freq=True,
)
COMB = dict(
    mode='comb', num_traps=8, axes_per_trap=2, delta_kHz=-450.0, finesse=40_000.0, theta_hom_deg=45.0, pressure_mbar=1e-6,
    phi_deg_list=[0.0] * 8, comb_mid_kHz=300.0, comb_span_kHz=100.0, comb_g_kHz=-40.0, f_min_kHz=100.0, f_max_kHz=400.0,
    num_points=260, auto_freq=True,
)
PIEZO, STAGE, WAVEPLATE, MODULATOR, LO, GAUGE = (
    'Cavity HR Mirror', 'Standing-Wave Position Stage', 'λ/2 Tweezer', '2nd Tweezer Phase Modulator', 'Local Oscillator', 'UHV Chamber Pressure Gauge',
)

# what a visitor does: (preset, JavaScript, the parameters that the numbers and the curves must then belong to)
CAVITY_ACTIONS = {
    'open the page': ('quickstart_2x2', '', QUICKSTART),
    'drag the detuning mirror': ('quickstart_2x2', f'drag("{PIEZO}", 20, 0)', {**QUICKSTART, 'delta_kHz': -380.0}),
    'drag the standing-wave stage': ('quickstart_2x2', f'drag("{STAGE}", -50, 0)', {**QUICKSTART, 'phi_sw_pi': 0.39}),
    'drag the waveplate to 20 deg': ('quickstart_2x2', f'drag("{WAVEPLATE}", -25 / 0.45, 0)', {**QUICKSTART, 'theta_deg_list': [20.0, 20.0]}),
    'drag the modulator to 90 deg': ('quickstart_2x2', f'drag("{MODULATOR}", 80, 0)', {**QUICKSTART, 'phi_deg_list': [0.0, 90.0]}),
    'drag the modulator from 90 to 0 deg': ('unstable_90', f'drag("{MODULATOR}", -120, 0)', {**QUICKSTART, 'phi_deg_list': [0.0, 0.0]}),
    'drag the local oscillator': ('quickstart_2x2', f'drag("{LO}", 20, 0)', {**QUICKSTART, 'theta_hom_deg': 58.0}),
    'drag the pressure gauge': ('quickstart_2x2', f'drag("{GAUGE}", 40, 0)', {**QUICKSTART, 'pressure_mbar': 1e-5}),
    'detuning slider': ('quickstart_2x2', "page.set('sl-delta', -300)", {**QUICKSTART, 'delta_kHz': -300.0}),
    'finesse slider': ('quickstart_2x2', "page.set('sl-finesse', 60)", {**QUICKSTART, 'finesse': 60_000.0}),
    'standing-wave slider': ('quickstart_2x2', "page.set('sl-phi-sw', 0.3)", {**QUICKSTART, 'phi_sw_pi': 0.3}),
    'homodyne slider': ('quickstart_2x2', "page.set('sl-theta-hom', 100)", {**QUICKSTART, 'theta_hom_deg': 100.0}),
    'power slider': ('quickstart_2x2', "page.set('sl-power', 800)", {**QUICKSTART, 'power_mW': 800.0}),
    'pressure slider': ('quickstart_2x2', "page.set('sl-logp', -3.5)", {**QUICKSTART, 'pressure_mbar': 10**-3.5}),
    'recoil box off': ('quickstart_2x2', "page.set('chk-recoil', false)", {**QUICKSTART, 'photon_recoil': False}),
    'third bead': ('quickstart_2x2', "page.set('sl-ntrap', 3)", {**QUICKSTART, 'num_traps': 3, 'phi_deg_list': [0.0, 30.0, 20.0], 'theta_deg_list': [45.0] * 3}),
    'one axis': ('quickstart_2x2', "page.set('sel-axes', '1')", {**QUICKSTART, 'axes_per_trap': 1}),
    'three axes': ('quickstart_2x2', "page.set('sel-axes', '3')", {**QUICKSTART, 'axes_per_trap': 3}),
    'phase of tweezer 2 to 270 deg': ('quickstart_2x2', "tweezer('phi', 1, 270)", {**QUICKSTART, 'phi_deg_list': [0.0, 270.0]}),
    'polarisation of tweezer 1 to 70 deg': ('quickstart_2x2', "tweezer('theta', 0, 70)", {**QUICKSTART, 'theta_deg_list': [70.0, 45.0]}),
    'pushed out along z': (
        'quickstart_2x2', "page.set('sl-delta', -50); page.set('sl-phi-sw', 0.1); tweezer('phi', 1, 90)",
        {**QUICKSTART, 'delta_kHz': -50.0, 'phi_sw_pi': 0.1, 'phi_deg_list': [0.0, 90.0]},
    ),
    'four-bead comb': ('prr8_4p', '', {**COMB, 'num_traps': 4, 'num_points': 280}),
    'eight-bead comb': ('prr8_8p', '', COMB),
}


@pytest.fixture(scope='module')
def cavity_page():
    """What the page of the cavity lab shows after each of CAVITY_ACTIONS, from the start of its preset"""
    actions = ',\n'.join(f'{name!r}: ["{preset}", () => {{ {js}; }}]' for name, (preset, js, _) in CAVITY_ACTIONS.items())
    return web_page_harness.run('coherent_scattering_cavity', f"""
    /** Moves the φ or θ slider of tweezer `index` (from 0) in the box of the tweezers' own controls */
    const tweezer = (angle, index, value) => {{
      const slider = document.querySelector(`[data-pt-${{angle}}="${{index}}"]`);
      slider.value = value;
      slider.dispatchEvent(new Event('input', {{ bubbles: true }}));
    }};
    for (const [name, [preset, act]] of Object.entries({{ {actions} }})) {{
      await page.preset(preset);
      act();
      out[name] = {{ readouts: readouts(), optical: curves('optical'), motional: curves('motional'),
        phi2: [page.byId('sl-phi2').value, page.text('val-phi2')] }};
    }}
    """)


@pytest.mark.parametrize('action', CAVITY_ACTIONS)
def test_cavity_page_shows_the_physics_of_the_settings(cavity_page, action):
    """After each action the numbers and curves on the page are MultiTrap's for the settings that the visitor made"""
    page = cavity_page[action]
    python = compute_cavity_spectra(CAVITY_ACTIONS[action][2])
    telemetry, shown = dict(python['telemetry']), page['readouts']
    assert shown['ro-stable'].startswith('STABLE' if telemetry['is_stable'] else 'UNSTABLE')
    if 'y1' not in python['S_pos']:
        telemetry |= {'gy1_kHz': None, 'gxy1_kHz': None, 'mode_angle_deg': None}
    if telemetry['static_unstable']:
        assert shown['ro-stable'] == f'UNSTABLE (pushed out along {", ".join(telemetry["static_unstable_axes"])})'
        telemetry['mode_angle_deg'] = None
    for readout, key in (('ro-growth', 'max_growth_rate'), ('ro-kappa', 'kappa_kHz'), ('ro-gx', 'gx1_kHz'), ('ro-gy', 'gy1_kHz'),
                         ('ro-gxy', 'gxy1_kHz'), ('ro-ncav', 'n_cav'), ('ro-rot', 'mode_angle_deg')):
        assert shows(shown[readout], telemetry[key]), (readout, shown[readout], telemetry[key])
    phonons = dict(re.findall(r'([xyz])₁ (\S+)', shown['ro-phonons']))
    occupations = telemetry['occupations'] or {}
    assert set(phonons) == {label[0] for label in occupations if label.endswith('1')}
    for axis, text in phonons.items():
        assert shows(text, occupations[f'{axis}1']), (axis, text, occupations[f'{axis}1'])

    drawn = {'S_hh (homodyne)': python['S_hh'], 'S_het (heterodyne)': python['S_het'],
             **{f'S_{label}{label}': values for label, values in python['S_pos'].items()}}
    curves = {**page['optical'], **page['motional']}
    assert set(curves) == set(drawn)
    for label, values in drawn.items():
        np.testing.assert_allclose(curves[label]['y'], values, rtol=1e-4, err_msg=label)


def test_cavity_page_without_a_restoring_force():
    """
    When the static cavity field empties the traps along an axis that is modelled, there is no spectrum. The page and the
    sign on the bench name the axis and give no growth rate.
    """
    out = web_page_harness.run('coherent_scattering_cavity', """
    page.set('sel-axes', '3'); page.set('sl-delta', 150); page.set('sl-phi-sw', 0.1); page.set('sl-phi2', 0);
    page.frames(2);
    out.readouts = readouts();
    out.pill = page.text('stability-pill');
    out.sign = lab.sceneApp.warningSign.userData.state();
    out.panels = Object.values(lab.workspace.rawPanels).map(panel => [panel.title, panel.emptyText, panel.xs.length]);
    """)
    assert out['readouts']['ro-stable'] == 'UNSTABLE (pushed out along z)'
    assert out['pill'] == 'Unstable (pushed out along z)'
    assert [out['readouts'][name] for name in ('ro-growth', 'ro-phonons', 'ro-rot')] == ['—'] * 3
    assert out['sign']['active'] and out['sign']['subtitle'].endswith('along z')
    assert out['panels']
    for title, text, points in out['panels']:
        assert points == 0 and text.endswith('out of its trap along z'), title


def test_the_sign_of_the_cavity_lab_advises_what_helps():
    """
    What the sign advises against an instability helps: against a growing mode another phase of the second tweezer or
    more red detuning (with less, at -300 kHz, the mode grows faster), and against a cavity field that empties the traps
    the node or more detuning
    """
    out = web_page_harness.run('coherent_scattering_cavity', """
    const look = (set) => {
      for (const [id, value] of Object.entries(set)) page.set(id, value);
      page.frames(2);
      const { is_stable, static_unstable, max_growth_rate } = lab.compute(lab.state.params).telemetry;
      return { is_stable, static_unstable, max_growth_rate, hint: lab.sceneApp.warningSign.userData.state().hint };
    };
    const growing = { 'sl-phi2': 90, 'sl-delta': -450 }, emptied = { 'sl-phi2': 90, 'sl-delta': -50, 'sl-phi-sw': 0.1 };
    out.growing = [growing, { 'sl-phi2': 150 }, { ...growing, 'sl-delta': -700 }, { ...growing, 'sl-delta': -300 }].map(look);
    out.emptied = [emptied, { 'sl-phi-sw': 0.5 }, { ...emptied, 'sl-delta': -450 }].map(look);
    """)
    growing, other_phase, more_red, less_red = out['growing']
    assert growing['max_growth_rate'] > 0 and growing['hint'] == 'MOVE φ₂ TOWARDS 0° OR 180°, OR DETUNE FURTHER TO THE RED'
    assert other_phase['is_stable'] and more_red['is_stable'] and less_red['max_growth_rate'] > 2 * growing['max_growth_rate']
    emptied, at_the_node, detuned = out['emptied']
    assert emptied['static_unstable'] and emptied['hint'] == 'MOVE THE TRAP TOWARDS THE NODE OR DETUNE FURTHER'
    assert not at_the_node['static_unstable'] and not detuned['static_unstable']


@pytest.mark.parametrize('delta_kHz', [-450.0, -200.0])
def test_cavity_page_says_where_the_cross_spectrum_cancels(delta_kHz):
    """
    One particle: Re S_x1y1 is smallest where the two x-y couplings cancel, at a standing-wave phase that depends on the
    detuning. The page gives that place in the plot's title and beside the slider; two particles have none.
    """
    phases = np.arange(0.2, 0.35, 0.0025)
    largest = [np.max(np.abs(compute_cavity_spectra(
        {'num_traps': 1, 'delta_kHz': delta_kHz, 'phi_sw_pi': phase, 'auto_freq': True})['S_x1y1_re'])) for phase in phases]
    place = phases[np.argmin(largest)]
    out = web_page_harness.run('coherent_scattering_cavity', f"""
    const title = () => lab.workspace.rawPanels.cross.title;
    page.set('sl-delta', {delta_kHz});
    out.two = [title(), (page.set('sl-phi-sw', {place}), page.text('val-phi-sw'))];
    await page.preset('prr5_node');
    page.set('sl-delta', {delta_kHz});
    out.one = [title(), (page.set('sl-phi-sw', {place}), page.text('val-phi-sw')), (page.set('sl-phi-sw', {place} + 0.03), page.text('val-phi-sw'))];
    """)
    assert 'cancel' not in out['two'][0] + out['two'][1]
    title, here, away = out['one']
    assert float(re.search(r'cancels near ([\d.]+)π', title).group(1)) == pytest.approx(place, abs=0.004)
    assert here.endswith('(cancel!)') and 'cancel' not in away


def test_comb_greys_out_the_controls_that_it_does_not_use():
    """The mode comb has given frequencies and is heated by the gas alone: tweezer power and recoil change nothing in it"""
    out = web_page_harness.run('coherent_scattering_cavity', """
    const disabled = () => ['sl-power', 'chk-recoil', 'sl-delta', 'sl-logp'].map(id => page.byId(id).disabled);
    out.physical = disabled();
    await page.preset('prr8_4p');
    out.comb = disabled();
    const { compute, state } = lab;
    out.unused = ['power_mW', 'photon_recoil'].map(key => JSON.stringify(compute({ ...state.params, [key]: 0 }).S_hh) === JSON.stringify(compute(state.params).S_hh));
    await page.preset('quickstart_2x2');
    out.back = disabled();
    """)
    assert out['unused'] == [True, True]
    assert out['comb'] == [True, True, False, False]
    assert out['physical'] == out['back'] == [False] * 4


def test_the_second_tweezers_phase_runs_over_the_full_circle(cavity_page):
    """The φ₂ slider, from which the operating-point map takes its marker, follows the tweezer's own control past 180°"""
    assert cavity_page['phase of tweezer 2 to 270 deg']['phi2'] == ['270', '270.0°']


def test_piotrowski_preset_is_the_experiment_of_the_paper():
    """
    The parameters that Piotrowski 2023 state (arXiv 2209.15326, main text and Methods) give the frequencies and the
    linewidth that they measure and the recoil heating that they calculate. Their Eq. (1) gives more than twice the
    couplings that they fit; the page shows the couplings of Eq. (1) and says beside the preset what follows.
    """
    out = web_page_harness.run('coherent_scattering_cavity', """
    const { buildCavitySystem } = await import(new URL('./cavity_physics.js', PAGE_URL).href);
    const note = () => page.byId('preset-note').hidden ? null : page.text('preset-note');
    await page.preset('piotrowski2023_2d');
    Object.assign(out, { note: note(), readouts: readouts(), params: lab.state.params });
    out.recoil_kHz = Object.fromEntries(buildCavitySystem(lab.state.params).dims.map(d => [d.label, d.Grec / (2e3 * Math.PI)]));
    await page.preset('quickstart_2x2');
    out.next_note = note();
    """)
    # the paper's x axis is along the polarisation, levisim's y
    telemetry = compute_cavity_spectra(out['params'])['telemetry']
    Ω_kHz = {d['label']: d['omega_kHz'] for d in telemetry['dimensions']}
    assert Ω_kHz['y1'] == pytest.approx(224, abs=2) and Ω_kHz['x1'] == pytest.approx(268, abs=2)
    assert telemetry['kappa_kHz'] == pytest.approx(330, abs=9) and shows(out['readouts']['ro-kappa'], telemetry['kappa_kHz'])
    assert out['recoil_kHz']['y1'] == pytest.approx(0.825, rel=0.01) and out['recoil_kHz']['x1'] == pytest.approx(1.379, rel=0.01)

    # Eq. (1) with P = 1.2 W, waists of 1.023 and 0.856 μm, 3.4 fg, R = 71.5 nm, n = 1.439, w_c = 48 μm, L = 6.4 mm, θ = 45°
    α = 4 * π * ε0 * 71.5e-9**3 * (1.439**2 - 1) / (1.439**2 + 2)
    E0 = np.sqrt(4 * 1.2 / (π * ε0 * c * 1.023e-6 * 0.856e-6))
    k, V = 2 * π / 1550e-9, π * 48e-6**2 * 6.4e-3 / 4
    G0 = α * E0 * np.sqrt(c * k / (2 * ħ * ε0 * V))
    g_kHz = {axis: G0 / 2 * np.sin(π / 4) * np.cos(π / 4) * k * np.sqrt(ħ / (2 * 3.4e-18 * 2 * π * f)) / (2e3 * π) for axis, f in (('y', 224e3), ('x', 268e3))}
    for axis, g in g_kHz.items():
        assert abs(float(out['readouts'][f'ro-g{axis}'].split()[0])) == pytest.approx(g, rel=0.005)
        assert f'{g:.0f} kHz for {axis}' in out['note']
    assert f"{g_kHz['y'] / 14.1:.1f} and {g_kHz['x'] / 15.4:.1f} times" in out['note']
    n = telemetry['occupations']
    assert f"{n['y1']:.2f} (y) and {n['x1']:.2f} (x)" in out['note'] and out['readouts']['ro-phonons'] == f"x₁ {n['x1']:.2f} · y₁ {n['y1']:.2f}"
    assert out['next_note'] is None


# --------------------------------------------------------------------------------------------------
# Tweezer lab
# --------------------------------------------------------------------------------------------------

# the page's parameters after loading, as a visitor reads them from the controls
GOSLING = dict(
    power_mW=485.0, wavelength_nm=1064.0, wx0_um=0.9276, wy0_um=1.0679, radius_nm=60.1, pressure_mbar=4e-3, photon_recoil=False,
    use_malitson=False, gamma_fbx_kHz=2.1, gamma_fby_kHz=2.5, gamma_fbz_kHz=0.2, beta=2**0.5, psi_deg=45.0, detection_floor=1e-27,
)
LASER, ELLIPTICITY, ELECTRODES, FEEDBACK = (
    '1064 nm Trapping Laser', 'λ/2 Ellipticity Waveplate', '4-Electrode Force Stage', 'Feedback Cold-Damping Controller',
)

# what a visitor does: (preset, JavaScript, the parameters that the numbers and the curves must then belong to)
TWEEZER_ACTIONS = {
    'open the page': ('prr6_pos', '', GOSLING),
    'mirrored force': ('prr6_neg', '', {**GOSLING, 'psi_deg': -45.0}),
    'thermal': ('thermal', '', {**GOSLING, 'beta': 0.0, 'gamma_fbx_kHz': 0.5, 'gamma_fby_kHz': 0.5}),
    'deep cooling': ('deep_cool', '', {**GOSLING, 'pressure_mbar': 1e-5, 'gamma_fbx_kHz': 6.5, 'gamma_fby_kHz': 7.2, 'beta': 0.4, 'detection_floor': 1e-29}),
    'photon recoil': ('recoil', '', {**GOSLING, 'radius_nm': 75.0, 'power_mW': 650.0, 'photon_recoil': True}),
    'recoil in ultra-high vacuum': (
        'recoil', "page.set('sl-logp', -7)", {**GOSLING, 'radius_nm': 75.0, 'power_mW': 650.0, 'photon_recoil': True, 'pressure_mbar': 1e-7},
    ),
    'power slider': ('prr6_pos', "page.set('sl-power', 800)", {**GOSLING, 'power_mW': 800.0}),
    'wavelength slider': ('prr6_pos', "page.set('sl-lambda', 1550)", {**GOSLING, 'wavelength_nm': 1550.0}),
    'waist slider, x': ('prr6_pos', "page.set('sl-wx', 0.8)", {**GOSLING, 'wx0_um': 0.8}),
    'waist slider, y': ('prr6_pos', "page.set('sl-wy', 1.2)", {**GOSLING, 'wy0_um': 1.2}),
    'radius slider': ('prr6_pos', "page.set('sl-radius', 85)", {**GOSLING, 'radius_nm': 85.0}),
    'pressure slider': ('prr6_pos', "page.set('sl-logp', -1.5)", {**GOSLING, 'pressure_mbar': 10**-1.5}),
    'feedback slider, x': ('prr6_pos', "page.set('sl-gfbx', 0.05)", {**GOSLING, 'gamma_fbx_kHz': 0.05}),
    'feedback slider, y': ('prr6_pos', "page.set('sl-gfby', 7)", {**GOSLING, 'gamma_fby_kHz': 7.0}),
    'feedback slider, z': ('prr6_pos', "page.set('sl-gfbz', 1.5)", {**GOSLING, 'gamma_fbz_kHz': 1.5}),
    'no feedback at all': (
        'prr6_pos', "for (const axis of 'xyz') page.set(`sl-gfb${axis}`, 0)", {**GOSLING, 'gamma_fbx_kHz': 0.0, 'gamma_fby_kHz': 0.0, 'gamma_fbz_kHz': 0.0},
    ),
    'strength of the directed force': ('prr6_pos', "page.set('sl-beta', 3)", {**GOSLING, 'beta': 3.0}),
    'angle of the directed force': ('prr6_pos', "page.set('sl-psi', 20)", {**GOSLING, 'psi_deg': 20.0}),
    'detection floor slider': ('prr6_pos', "page.set('sl-floor', -24)", {**GOSLING, 'detection_floor': 1e-24}),
    'recoil box': ('prr6_pos', "page.set('chk-recoil', true)", {**GOSLING, 'photon_recoil': True}),
    'Malitson box': ('prr6_pos', "page.set('chk-malitson', true)", {**GOSLING, 'use_malitson': True}),
    'drag the laser': ('prr6_pos', f'drag("{LASER}", 50, 0)', {**GOSLING, 'power_mW': 645.0}),
    'drag the waveplate': ('prr6_pos', f'drag("{ELLIPTICITY}", 40, 0)', {**GOSLING, 'wx0_um': 1.0156}),
    'drag the electrodes': ('prr6_pos', f'drag("{ELECTRODES}", -100, 0)', {**GOSLING, 'psi_deg': -20.0}),
    'drag the pressure gauge': ('prr6_pos', f'drag("{GAUGE}", -40, 0)', {**GOSLING, 'pressure_mbar': 4e-4}),
    'drag the feedback box': ('prr6_pos', f'drag("{FEEDBACK}", 40, 0)', {**GOSLING, 'gamma_fbx_kHz': 3.9, 'gamma_fby_kHz': 4.57}),
}


@pytest.fixture(scope='module')
def tweezer_page():
    """What the page of the tweezer lab shows after each of TWEEZER_ACTIONS, from the start of its preset"""
    actions = ',\n'.join(f'{name!r}: ["{preset}", () => {{ {js}; }}]' for name, (preset, js, _) in TWEEZER_ACTIONS.items())
    return web_page_harness.run('free_space_tweezer', f"""
    for (const [name, [preset, act]] of Object.entries({{ {actions} }})) {{
      await page.preset(preset);
      act();
      out[name] = {{ readouts: readouts(), curves: {{ ...curves('psd'), ...curves('cross'), ...curves('optical') }} }};
    }}
    """)


@pytest.mark.parametrize('action', TWEEZER_ACTIONS)
def test_tweezer_page_shows_the_physics_of_the_settings(tweezer_page, action):
    """After each action the numbers and curves on the page are Trap's for the settings that the visitor made"""
    shown, curves = tweezer_page[action]['readouts'], tweezer_page[action]['curves']
    window = dict(f_min_kHz=curves['Sxx']['x'][0], f_max_kHz=curves['Sxx']['x'][-1])
    python = compute_tweezer_spectra({**TWEEZER_ACTIONS[action][2], **window})
    telemetry = python['telemetry']
    for readout, key in (('ro-fx', 'fx_kHz'), ('ro-fy', 'fy_kHz'), ('ro-fz', 'fz_kHz'), ('ro-gth', 'gamma_th_Hz'), ('ro-tx', 'T_eff_x_K'),
                         ('ro-ty', 'T_eff_y_K'), ('ro-tz', 'T_eff_z_K'), ('ro-coh', 'coherence_xy'), ('ro-zeq', 'z_eq_nm'), ('ro-depth', 'depth_kT')):
        assert shows(shown[readout], telemetry[key]), (readout, shown[readout], telemetry[key])
    for axis in 'xyz':   # the three lines are inside the plotted window
        assert window['f_min_kHz'] < telemetry[f'f{axis}_kHz'] < window['f_max_kHz'], axis

    drawn = {'Sxx': 'Sxx', 'Syy': 'Syy', 'Szz': 'Szz', 'x arm': 'S_opt_x', 'y arm': 'S_opt_y', 'z arm': 'S_opt_z',
             'Cxy (co-spectrum)': 'Cxy', 'Qxy (quadrature)': 'Qxy'}
    assert set(curves) == {*drawn, 'sim Sxx', 'sim Syy', 'sim Cxy'}
    for label, key in drawn.items():
        np.testing.assert_allclose(curves[label]['x'], python['f_kHz'], rtol=1e-9)
        np.testing.assert_allclose(curves[label]['y'], python[key], rtol=1e-6, atol=1e-9 * np.abs(python[key]).max(), err_msg=label)
    # the dots of the simulated estimate scatter about the curves
    for key in ('Sxx', 'Syy'):
        dots = curves[f'sim {key}']
        assert np.mean(np.array(dots['y']) / np.interp(dots['x'], python['f_kHz'], python[key])) == pytest.approx(1.0, abs=0.06), key


def test_tweezer_page_opens_with_the_feedback_that_its_controls_show(tweezer_page):
    """
    The page damps z by 0.2 kHz unless the visitor changes it, and shows the slider and the temperature that go with it:
    300 K times Γ_th / (Γ_th + Γ_fb). Without feedback and directed force all three axes are at the gas temperature.
    """
    Γth_Hz = compute_tweezer_spectra(GOSLING)['telemetry']['gamma_th_Hz']
    assert Γth_Hz == pytest.approx(4.332, rel=1e-3)
    assert shows(tweezer_page['open the page']['readouts']['ro-tz'], 300 * Γth_Hz / (Γth_Hz + 200))
    out = web_page_harness.run('free_space_tweezer', """
    const row = (id) => [page.byId(id).value, page.text(id.replace('sl-', 'val-'))];
    out.opened = ['sl-gfbx', 'sl-gfby', 'sl-gfbz'].map(row);
    for (const id of ['sl-gfbx', 'sl-gfby', 'sl-gfbz', 'sl-beta']) page.set(id, 0);
    out.gas_alone = ['ro-tx', 'ro-ty', 'ro-tz'].map(id => page.text(id));
    """)
    assert out['opened'] == [['2.1', '2.10 kHz'], ['2.5', '2.50 kHz'], ['0.2', '0.20 kHz']]
    assert out['gas_alone'] == ['300.00 K'] * 3


def test_tweezer_page_says_when_its_model_does_not_apply():
    """
    The page and the sign on the table tell a trapped particle from one that the light pushes out of the focus (r = 120 nm
    with photon recoil), and warn of a trap of 5 k_B T and of a temperature below the zero-point energy (2.2 against 3.8 μK)
    """
    out = web_page_harness.run('free_space_tweezer', """
    const look = () => {
      page.frames(2);
      const { active, subtitle, hint } = lab.sceneApp.warningSign.userData.state();
      return { note: page.byId('tel-note').hidden ? null : page.text('tel-note'), sign: { active, subtitle, hint }, readouts: readouts(),
        warned: ['ro-tx', 'ro-ty', 'ro-tz', 'ro-depth'].filter(id => page.byId(id).className.includes('warn')) };
    };
    const without_feedback = () => ['sl-gfbx', 'sl-gfby', 'sl-gfbz'].forEach(id => page.set(id, 0));
    out.opened = look();
    page.set('sl-radius', 120); page.set('chk-recoil', true);
    out.pushed_out = look();
    await page.preset('thermal');
    page.set('sl-radius', 40); page.set('sl-power', 100); page.set('sl-wx', 1); page.set('sl-wy', 1); page.set('sl-logp', 0); without_feedback();
    out.shallow = look();
    await page.preset('thermal');
    page.set('sl-logp', -7); page.set('sl-gfbx', 15);
    out.too_cold = look();
    page.set('chk-recoil', true);
    out.heated_by_the_light = look();
    """)
    trapped = {'active': False, 'subtitle': 'Trapped, all motions damped', 'hint': ''}
    assert out['opened']['note'] is None and out['opened']['sign'] == trapped and out['opened']['warned'] == []

    pushed_out = out['pushed_out']
    assert pushed_out['sign'] == {'active': True, 'subtitle': 'The scattering force pushes the particle out of the focus', 'hint': 'USE A SMALLER SPHERE OR A TIGHTER FOCUS'}
    assert 'pushes the particle out of the focus' in pushed_out['note']
    assert {pushed_out['readouts'][name] for name in ('ro-fx', 'ro-fy', 'ro-fz', 'ro-tx', 'ro-ty', 'ro-tz', 'ro-coh', 'ro-depth')} == {'—'}
    assert pushed_out['readouts']['ro-zeq'] == 'escaped'

    shallow = out['shallow']
    assert shallow['note'].startswith('The trap is only 5.1 k_B T deep') and shallow['warned'] == ['ro-depth']
    assert not shallow['sign']['active'] and shallow['sign']['subtitle'] == 'Only 5.1 k_B T deep: the particle can escape'

    cold = out['too_cold']
    assert cold['readouts']['ro-tx'] == '2.17 μK' and cold['warned'] == ['ro-tx'] and cold['sign'] == trapped
    assert cold['note'].startswith('k_B T_eff of x is below the zero-point energy ħΩ/2')
    assert out['heated_by_the_light']['note'] is None and out['heated_by_the_light']['warned'] == []


def test_tweezer_page_draws_the_run_of_the_python_server():
    """
    The button for the Python simulation draws the spectra of that run as dots, and says how long it was. The dots go when
    a slider moves; a run whose settings were changed meanwhile is not drawn, and a refusal is shown in the server's words.
    """
    run = run_tweezer_simulation({'num_samples': 20_000, 'num_segments': 4})
    out = web_page_harness.run('free_space_tweezer', f"""
    const answer = (ok, body) => {{ globalThis.fetch = async () => ({{ ok, json: async () => body }}); }};
    const dots = () => Object.fromEntries(Object.entries({{ ...curves('psd'), ...curves('cross') }}).filter(([key]) => key.startsWith('sim ')));
    const look = () => ({{ dots: dots(), status: page.text('rk-status'), hidden: page.byId('rk-status').hidden,
      labels: lab.workspace.rawPanels.psd.series.filter(s => s.dots).map(s => s.label) }});
    out.before = look();
    answer(true, {json.dumps(run)});
    await page.click('btn-run-rk');
    out.drawn = look();
    page.set('sl-power', 600);
    out.moved = look();
    globalThis.fetch = async () => {{ page.set('sl-power', 700); return {{ ok: true, json: async () => ({json.dumps(run)}) }}; }};
    await page.click('btn-run-rk');
    out.changed = look();
    answer(false, {{ error: 'nothing to simulate' }});
    await page.click('btn-run-rk');
    out.refused = look();
    """)
    drawn = out['drawn']
    assert drawn['labels'] == ['Python run Sxx', 'Python run Syy']
    assert drawn['status'].startswith('Python run of 4 ms, 53 damping times 1/Γ') and 'about 19 %' in drawn['status']
    f = np.array(run['f_kHz'])
    for key, dots in drawn['dots'].items():
        values = np.array(run[key.removeprefix('sim ')])
        near = np.abs(f - 156.34) < 1.5   # further from the lines a dot can be the average of several bins
        at = [int(np.argmin(np.abs(np.array(dots['x']) - x))) for x in f[near]]
        np.testing.assert_allclose(np.array(dots['x'])[at], f[near])
        np.testing.assert_allclose(np.array(dots['y'])[at], values[near])
    assert out['moved']['hidden'] and out['moved']['labels'] == out['before']['labels'] == ['simulated Sxx', 'simulated Syy']
    assert 'run it again' in out['changed']['status'] and out['changed']['labels'] == out['before']['labels']
    assert out['refused']['status'] == 'Python simulation: nothing to simulate'


# records a trace on the page to its end, or until `stop(fraction recorded)` is true
RECORD = """
Date.now = () => 123456;   // the page takes the seed of a recording from the clock
const record = async (stop = () => false) => {
  await page.click('btn-record-trace');
  do page.frames(1); while (/^Recording \\d/.test(page.text('rec-status')) && !stop(page.byId('trace-progress').value));
};
const estimated = () => ({
  dots: Object.fromEntries(Object.entries({ ...curves('psd'), ...curves('cross') }).filter(([key]) => key.startsWith('sim '))),
  labels: lab.workspace.rawPanels.psd.series.filter(s => s.dots).map(s => s.label),
  status: page.text('rec-status'), mode: page.text('trace-mode'), readouts: readouts(),
});
"""


def test_tweezer_page_estimates_the_recording_that_its_curves_predict():
    """
    A recording's dots lie on the curves, also where the detection floor is larger than the motion, and σx is the rms motion
    without that floor. Overlapping segments cover the recording once and are worth fewer independent ones.
    """
    out = web_page_harness.run('free_space_tweezer', RECORD + """
    page.set('sl-floor', -23.2); page.set('sl-psi', 30);
    await record();
    page.set('sl-sde-ov', 50); page.set('sl-sde-navg', 31); page.set('sel-sde-win', 'hann');
    Object.assign(out, estimated());
    """)
    settings = {**GOSLING, 'detection_floor': 10**-23.2, 'psi_deg': 30.0}
    theory = compute_tweezer_spectra(settings)
    tel, shown = theory['telemetry'], out['readouts']
    assert out['labels'] == ['estimate (hann, K=31) Sxx', 'estimate (hann, K=31) Syy']
    assert out['status'].startswith('Recorded 0.100 s') and 'choose' not in out['status']
    σx_nm = 1e9 * np.sqrt(1.380649e-23 * tel['T_eff_x_K'] / (tel['mass_fg'] * 1e-18)) / (2e3 * np.pi * tel['fx_kHz'])
    assert float(shown['ro-sde-sigx'].split()[0]) == pytest.approx(σx_nm, rel=0.06)   # with the floor it is 1.6 times that
    assert (shown['ro-sde-tavg'], shown['ro-sde-bw'], shown['ro-sde-keff']) == ('6.2 / 100.0 ms', '10.00 Hz', '29.4 · 18 %')
    for key in ('Sxx', 'Syy', 'Cxy'):
        f, dots = np.array(out['dots'][f'sim {key}']['x']), np.array(out['dots'][f'sim {key}']['y'])
        curve = np.interp(f, theory['f_kHz'], theory[key])
        assert np.dot(dots, curve) / np.dot(curve, curve) == pytest.approx(1.0, abs=0.25), key
        if key != 'Cxy':
            wing = (f > 60) & (f < 110)
            assert np.mean(dots[wing] / curve[wing]) == pytest.approx(1.0, abs=0.1), key


def test_tweezer_page_shows_the_top_of_a_narrow_line():
    """With 0.05 kHz of feedback the lines are 54 Hz wide: the dots of 0.1 s in one segment (10 Hz per bin) reach their peaks"""
    out = web_page_harness.run('free_space_tweezer', RECORD + """
    page.set('sl-gfbx', 0.05); page.set('sl-gfby', 0.05); page.set('sl-sde-segs', 1);
    await record();
    Object.assign(out, estimated());
    """)
    theory = compute_tweezer_spectra({**GOSLING, 'gamma_fbx_kHz': 0.05, 'gamma_fby_kHz': 0.05})
    for key in ('Sxx', 'Syy'):
        dots = out['dots'][f'sim {key}']
        assert len(dots['x']) < 360   # the monitor would leave some out
        assert 1.0 < max(dots['y']) / max(theory[key]) < 6.0, key   # the highest of a few bins with a scatter of 100 %


def test_tweezer_page_drops_a_recording_when_the_settings_change():
    """Dots, read-outs and frozen trace of a recording go when a slider moves, after the recording or while it runs"""
    out = web_page_harness.run('free_space_tweezer', RECORD + """
    await record();
    out.recorded = estimated();
    page.set('sl-power', 800); page.set('sl-sde-segs', 8);
    out.moved_after = estimated();
    await record(fraction => fraction > 0.3);
    page.set('sl-power', 600);
    page.frames(200);
    out.moved_during = { ...estimated(), record: page.byId('btn-record-trace').disabled, stop: page.byId('btn-stop-trace').disabled };
    await record();
    out.again = estimated();
    """)
    assert out['recorded']['labels'][0].startswith('estimate') and out['recorded']['mode'].startswith('■ Recorded')
    for moment in ('moved_after', 'moved_during'):
        seen = out[moment]
        assert seen['labels'] == ['simulated Sxx', 'simulated Syy'], moment
        assert seen['status'] == 'Recording dropped: the settings changed' and seen['mode'] == '● Live', moment
        assert {seen['readouts'][name] for name in ('ro-sde-df', 'ro-sde-tavg', 'ro-sde-sigx', 'ro-sde-bw', 'ro-sde-keff')} == {'—'}, moment
    assert (out['moved_during']['record'], out['moved_during']['stop']) == (False, True)
    dots = out['again']['dots']['sim Sxx']
    assert dots['x'][int(np.argmax(dots['y']))] == pytest.approx(compute_tweezer_spectra({**GOSLING, 'power_mW': 600.0})['telemetry']['fx_kHz'], rel=0.02)


def test_tweezer_page_warns_of_lines_above_half_the_sample_rate():
    """Lines at 803 and 736 kHz, sampled at 1 MHz, appear at 197 and 264 kHz: the page says so, and not at 2 MHz"""
    out = web_page_harness.run('free_space_tweezer', RECORD + """
    page.set('sl-power', 1500); page.set('sl-wx', 0.55); page.set('sl-wy', 0.6);
    await record();
    out.folded = page.text('rec-status');
    page.set('sel-rec-fs', '2000000');
    await record();
    out.resolved = page.text('rec-status');
    """)
    assert 'f_x = 803 kHz is above f_s/2 = 500 kHz and appears at 197 kHz: choose a higher f_s' in out['folded']
    assert 'f_y = 736 kHz is above f_s/2 = 500 kHz and appears at 264 kHz' in out['folded']
    assert out['resolved'].startswith('Recorded 0.100 s · 200k pts') and 'choose' not in out['resolved']
