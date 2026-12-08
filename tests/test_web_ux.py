"""Tests of the tool panels of the web labs (levisim/web/static/ux): part of every lab, shown or hidden
from the Tools box, with ``?ux=`` in a lab's address choosing which are shown at first"""

import json
import re
import shutil
import subprocess

import pytest

from levisim.web.server import STATIC_DIR, dispatch_request

NODE = shutil.which('node')
UX_DIR = STATIC_DIR / 'ux'
OPTIONS = ('map', 'missions', 'compare', 'tour', 'palette', 'listen')

# lab directory -> (physics module, its function, its default parameters)
LABS = {
    'free_space_tweezer': ('tweezer_physics.js', 'computeTweezerSpectraJS', 'DEFAULT_TWEEZER_PARAMS'),
    'coherent_scattering_cavity': ('cavity_physics.js', 'computeCavitySpectraJS', 'DEFAULT_CAVITY_PARAMS'),
    'paul_trap': ('paul_physics.js', 'computePaulSpectraJS', 'DEFAULT_PAUL_PARAMS'),
    'magnetic_trap': ('magnetic_physics.js', 'computeMagneticSpectraJS', 'DEFAULT_MAGNETIC_PARAMS'),
    'two_tone_entanglement': ('two_tone_physics.js', 'computeTwoToneStateJS', 'DEFAULT_TWO_TONE_PARAMS'),
    'dark_focus_tweezer': ('dark_focus_physics.js', 'computeDarkFocusStateJS', 'DEFAULT_DARK_FOCUS_PARAMS'),
}


def _read(*parts: str) -> str:
    return STATIC_DIR.joinpath(*parts).read_text(encoding='utf-8')


def _node(script: str) -> dict:
    res = subprocess.run(['node', '--input-type=module', '-e', script], capture_output=True, text=True, check=True)
    return json.loads(res.stdout)


def test_tool_modules_are_served_and_no_preview_gallery_remains():
    """Every panel's module comes from the same static handler as the labs; the preview gallery is gone"""
    for option in OPTIONS:
        status, ctype, _, _ = dispatch_request('GET', f'/ux/{option}.js')
        assert status == 200 and 'javascript' in ctype
    for name in ('loader.js', 'core.js', 'content.js', 'ux.css'):
        assert dispatch_request('GET', f'/ux/{name}')[0] == 200
    assert not (UX_DIR / 'index.html').exists()
    assert 'href="./ux/"' not in _read('index.html')


def test_loader_knows_every_option():
    loader = _read('ux', 'loader.js')
    for option in OPTIONS:
        assert re.search(rf"\b{option}:\s+\{{ title: ", loader), option
        assert f"import('./{option}.js')" in loader
        assert 'export function attach(lab)' in _read('ux', f'{option}.js')


@pytest.mark.parametrize('lab', sorted(LABS))
def test_each_lab_loads_every_tool_panel_through_its_handle(lab):
    """Every lab loads all the panels; ?ux= only chooses which are shown at first"""
    app = _read(lab, 'app.js')
    assert "import { publishLab } from '../shared/lab_handle.js';" in app
    assert f"key: '{lab}', state, workspace, sceneApp, recomputeAndRender, syncSlidersFromState," in app
    assert f'compute: {LABS[lab][1]},' in app
    assert 'btn.dataset.preset = key;' in app
    handle = _read('shared', 'lab_handle.js')
    assert "new URLSearchParams(window.location.search).get('ux')" in handle
    # loaded unconditionally, not only when the address asks for it
    body = handle.split('export function publishLab(handle) {')[1]
    assert "handle.uxReady = import('../ux/loader.js')" in body and 'if (wanted)' not in body


def test_tools_box_shows_hides_and_minimises_the_panels():
    """The Tools box has one toggle per panel and a minimise button; the choice is remembered"""
    loader = _read('ux', 'loader.js')
    assert "const box = el('section', 'ux-tools');" in loader
    assert "panel.classList.toggle('ux-off', !on);" in loader
    assert "dock().classList.toggle('minimised', Boolean(choice.minimised));" in loader
    assert "window.localStorage.setItem(STORE_KEY, JSON.stringify(choice))" in loader
    # a hidden panel stops its sound, and the tour and palette leave the keyboard alone
    assert "attached[name].setOn(false)" in loader
    assert "root.classList.contains('ux-off') || root.closest('.ux-dock.minimised')" in _read('ux', 'tour.js')
    assert "!root.classList.contains('ux-off')" in _read('ux', 'palette.js')
    css = _read('ux', 'ux.css')
    for rule in ('.ux-panel.ux-off { display: none; }', '.ux-dock.minimised { width: auto; bottom: auto; }',
                 'grid-template-columns: repeat(2, minmax(0, 1fr));'):
        assert rule in css
    # roomier heads: the subtitle has a line of its own instead of being cut off beside the title
    assert '.ux-panel-tag { order: 3; flex: 0 0 100%;' in css
    assert 'text-overflow: ellipsis' not in css.split('.ux-panel-tag {')[1].split('}')[0]


def test_controls_drawer_can_be_minimised_to_its_title_bar():
    """The drawer on the right folds to its title bar; the 3D view does not move when it does"""
    common = _read('shared', 'lab_common.js')
    assert "fold.className = 'drawer-fold';" in common
    assert "drawer.classList.toggle('minimised')" in common
    view = common.split('const applyViewOffset = () => {')[1].split('};')[0]
    assert 'minimised' not in view and 'collapsed' not in view and 'offsetWidth' not in view
    css = _read('shared', 'lab_ui.css')
    assert '.drawer.minimised .drawer-body { display: none; }' in css
    for lab in LABS:
        assert 'class="drawer-header"' in _read(lab, 'index.html')


@pytest.mark.skipif(NODE is None, reason='node is not installed')
def test_content_refers_only_to_controls_presets_plots_and_views_that_exist():
    """Every control, preset, plot and camera view named by a map, mission or tour is in its lab"""
    script = f"""
    import {{ MAPS, MISSIONS, TOURS, VOICES }} from {json.dumps(str(UX_DIR / 'content.js'))};
    const out = {{}};
    for (const lab of Object.keys(TOURS)) {{
      out[lab] = {{
        maps: (MAPS[lab] || []).map(m => ({{ id: m.id, controls: [m.x.control, m.y.control] }})),
        missions: (MISSIONS[lab] || []).map(m => ({{ id: m.id, preset: m.start.preset, controls: m.solution.map(s => s[0]),
          texts: [m.title, m.brief, m.hint, m.debrief].every(t => typeof t === 'string' && t.length > 10 || t === m.title) }})),
        tour: (TOURS[lab] || []).map(s => ({{ preset: s.preset || null, controls: (s.set || []).map(x => x[0]), plots: s.plots || [], cam: s.cam || null }})),
        voices: typeof VOICES[lab] === 'function',
      }};
    }}
    console.log(JSON.stringify(out));
    """
    content = _node(script)
    assert sorted(content) == sorted(LABS)
    for lab, entry in content.items():
        page = _read(lab, 'index.html')
        app = _read(lab, 'app.js')
        controls = set(re.findall(r'<input[^>]*\bid="([^"]+)"', page))
        presets = set(re.findall(r"^  (\w+): \{$", app[app.index('const PRESETS'):app.index('const PLOT_CATALOG')], flags=re.M))
        plots = set(re.findall(r"\{ id: '(\w+)'", app[app.index('const PLOT_CATALOG'):app.index('const DEFAULT_TABS')]))
        cams = set(re.findall(r'data-cam="([^"]+)"', page))
        assert len(entry['maps']) >= 2 and len(entry['missions']) == 3 and len(entry['tour']) == 5 and entry['voices']
        for m in entry['maps']:
            assert set(m['controls']) <= controls, (lab, m)
        for m in entry['missions']:
            assert m['preset'] in presets and set(m['controls']) <= controls and m['texts'], (lab, m)
        for step in entry['tour']:
            assert step['preset'] is None or step['preset'] in presets, (lab, step)
            assert set(step['controls']) <= controls and set(step['plots']) <= plots, (lab, step)
            assert step['cam'] is None or step['cam'] in cams, (lab, step)


@pytest.mark.skipif(NODE is None, reason='node is not installed')
@pytest.mark.parametrize('lab', sorted(LABS))
def test_maps_evaluate_on_the_lab_physics(lab):
    """Each map gives finite values over part of its plane, and leaves the lab's parameters untouched"""
    module, function, defaults = LABS[lab]
    page = _read(lab, 'index.html')
    ranges = {}
    for tag in re.findall(r'<input[^>]*type="range"[^>]*>', page):
        attrs = dict(re.findall(r'(\w+)="([^"]*)"', tag))
        ranges[attrs['id']] = (float(attrs['min']), float(attrs['max']))
    script = f"""
    import {{ MAPS }} from {json.dumps(str(UX_DIR / 'content.js'))};
    import {{ {function}, {defaults} }} from {json.dumps(str(STATIC_DIR / lab / module))};
    const ranges = {json.dumps(ranges)};
    const base = {{ ...{defaults} }};
    const frozen = JSON.stringify(base);
    const out = [];
    for (const map of MAPS[{json.dumps(lab)}]) {{
      const [x0, x1] = ranges[map.x.control];
      const [y0, y1] = ranges[map.y.control];
      let finite = 0, excluded = 0, total = 0;
      for (let i = 0; i < 7; i++) for (let j = 0; j < 7; j++) {{
        const p = {{ ...base }};
        map.x.set(p, x0 + ((i + 0.5) / 7) * (x1 - x0));
        map.y.set(p, y0 + ((j + 0.5) / 7) * (y1 - y0));
        const tel = {function}({{ ...p, num_points: 24, num_sweep: 8 }}).telemetry;
        total += 1;
        if (map.bad && map.bad(tel)) excluded += 1;
        else if (Number.isFinite(map.value(tel))) finite += 1;
      }}
      out.push({{ id: map.id, finite, excluded, total, untouched: JSON.stringify(base) === frozen }});
    }}
    console.log(JSON.stringify(out));
    """
    for result in _node(script):
        assert result['untouched'], result
        assert result['finite'] + result['excluded'] == result['total'], result
        assert result['finite'] >= 5, result


# The labs' slider handlers (app.js), for the controls that the tours and missions set
CONTROL_SETTERS = """
const SETTERS = {
  'sl-power': (p, v, lab) => { p.power_mW = v; if (lab !== 'dark_focus_tweezer' && 'auto_freq' in p) p.auto_freq = true; },
  'sl-wx': (p, v) => { p.wx0_um = v; }, 'sl-wy': (p, v) => { p.wy0_um = v; },
  'sl-logp': (p, v) => { p.pressure_mbar = 10 ** v; },
  'sl-gfbx': (p, v) => { p.gamma_fbx_kHz = v; }, 'sl-gfby': (p, v) => { p.gamma_fby_kHz = v; },
  'sl-psi': (p, v) => { p.psi_deg = v; }, 'sl-beta': (p, v) => { p.beta = v; },
  'sl-delta': (p, v) => { p.delta_kHz = v; },
  'sl-phi-sw': (p, v) => { p.mode = 'physical'; p.phi_sw_pi = v; },
  'sl-theta-tw': (p, v) => { p.mode = 'physical'; p.theta_tw_deg = v; if (Array.isArray(p.theta_deg_list)) p.theta_deg_list = p.theta_deg_list.map(() => v); },
  'sl-phi2': (p, v) => { p.phi2_deg = v; if (Array.isArray(p.phi_deg_list) && p.phi_deg_list.length > 1) { p.phi_deg_list = [...p.phi_deg_list]; p.phi_deg_list[1] = v; } },
  'sl-vrf': (p, v) => { p.V_rf = v; }, 'sl-frf': (p, v) => { p.f_rf_kHz = v; }, 'sl-udc': (p, v) => { p.U_dc = v; },
  'sl-charge': (p, v) => { p.charge_e = Math.round(v); }, 'sl-stray': (p, v) => { p.E_stray_V_m = v; },
  'sl-grad': (p, v) => { p.b_grad_T_m = v; }, 'sl-gap': (p, v) => { p.gap_mm = v; },
  'sl-radius': (p, v, lab) => { if (lab === 'magnetic_trap') p.radius_um = v; else p.radius_nm = v; },
  'sl-grav': (p, v) => { p.gravity_g = v; },
  'sl-ratio': (p, v) => { p.ratio = v; }, 'sl-gscale': (p, v) => { p.gamma_scale = v; }, 'sl-cscale': (p, v) => { p.coupling_scale = v; },
  'sl-na': (p, v) => { p.na = v; }, 'sl-phase': (p, v) => { p.phase_deg = v; }, 'sl-gw': (p, v) => { p.gauss_weight = v; },
  'sl-np': (p, v) => { p.n_particle = v; }, 'sl-nm': (p, v) => { p.n_medium = v; }, 'sl-eta': (p, v) => { p.viscosity_mPas = v; },
};
"""


def _evaluate_content(lab):
    module, function, _ = LABS[lab]
    script = f"""
    import fs from 'fs';
    import * as phys from {json.dumps(str(STATIC_DIR / lab / module))};
    import {{ MISSIONS, TOURS, VOICES }} from {json.dumps(str(UX_DIR / 'content.js'))};
    {CONTROL_SETTERS}
    const lab = {json.dumps(lab)};
    const app = fs.readFileSync({json.dumps(str(STATIC_DIR / lab / 'app.js'))}, 'utf8');
    const starts = ['function multipoleField', 'const SLEZAK_2018', 'const PRESETS'].map(k => app.indexOf(k)).filter(i => i >= 0);
    const chunk = app.slice(Math.min(...starts), app.indexOf('const PLOT_CATALOG'));
    const names = Object.keys(phys);
    const PRESETS = new Function(...names, chunk + '\\nreturn PRESETS;')(...names.map(k => phys[k]));
    const run = (preset, set) => {{
      const p = structuredClone(PRESETS[preset].params);
      for (const [id, v] of set || []) SETTERS[id](p, v, lab);
      return {{ p, t: phys.{function}({{ ...p, num_points: 24, num_sweep: 8 }}).telemetry }};
    }};
    let preset = null;
    const tour = TOURS[lab].map((step) => {{
      if (step.preset) preset = step.preset;
      const {{ p, t }} = run(preset, step.set);
      const text = step.text(t, p);
      return {{ title: step.title, holds: step.holds ? Boolean(step.holds(t, p)) : null, text }};
    }});
    const missions = MISSIONS[lab].map((m) => {{
      const met = ({{ p, t }}) => {{
        const v = m.metric(t, p);
        return (m.direction === 'below' ? v < m.target : v > m.target) && (!m.also || Boolean(m.also(t, p)));
      }};
      const start = run(m.start.preset, m.start.set);
      const solved = run(m.start.preset, [...(m.start.set || []), ...m.solution]);
      return {{ id: m.id, startMet: met(start), solved: met(solved) }};
    }});
    const base = run(Object.keys(PRESETS)[0]);
    const v = VOICES[lab](base.t, base.p);
    const voices = {{ factor: v.factor > 0, ok: v.voices.every(x => typeof x.name === 'string' && Number.isFinite(x.hz) && Math.abs(x.pan) <= 1) }};
    console.log(JSON.stringify({{ tour, missions, voices }}));
    """
    return _node(script)


@pytest.mark.skipif(NODE is None, reason='node is not installed')
@pytest.mark.parametrize('lab', sorted(LABS))
def test_tours_missions_and_voices_hold_on_the_lab_physics(lab):
    """Each tour step says what the lab's physics does there (every step of the dark-focus tour states
    what it takes for granted), every mission starts unsolved and is solved by its own solution, and
    Listen has voices to play"""
    res = _evaluate_content(lab)
    for step in res['tour']:
        assert step['holds'] is not False, (lab, step)
        if lab == 'dark_focus_tweezer':
            assert step['holds'] is True, step
        assert 'NaN' not in step['text'] and 'undefined' not in step['text'], step
    for mission in res['missions']:
        assert not mission['startMet'] and mission['solved'], (lab, mission)
    assert res['voices'] == {'factor': True, 'ok': True}


def test_plot_workspace_has_the_hooks_the_options_use():
    workspace = _read('shared', 'plot_workspace.js')
    assert 'onRender(listener) {' in workspace and 'setPanelTransform(transform) {' in workspace
    # a lab without options draws exactly what it is given
    assert 'this.lastPanels = this.panelTransform ? this.panelTransform(this.rawPanels) : this.rawPanels;' in workspace
