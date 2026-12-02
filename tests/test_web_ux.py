"""Tests of the UX options of the web labs (levisim/web/static/ux), loaded with ``?ux=`` in a lab's address"""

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
}


def _read(*parts: str) -> str:
    return STATIC_DIR.joinpath(*parts).read_text(encoding='utf-8')


def _node(script: str) -> dict:
    res = subprocess.run(['node', '--input-type=module', '-e', script], capture_output=True, text=True, check=True)
    return json.loads(res.stdout)


def test_ux_gallery_and_modules_are_served():
    """The gallery page and every option's module come from the same static handler as the labs"""
    status, ctype, body, _ = dispatch_request('GET', '/ux/')
    assert status == 200 and ctype.startswith('text/html')
    page = body.decode('utf-8')
    for option in OPTIONS:
        assert f"['{option}'," in page
        status, ctype, _, _ = dispatch_request('GET', f'/ux/{option}.js')
        assert status == 200 and 'javascript' in ctype
    for name in ('loader.js', 'core.js', 'content.js', 'ux.css'):
        assert dispatch_request('GET', f'/ux/{name}')[0] == 200
    # the landing page links to the gallery
    assert 'href="./ux/"' in _read('index.html')


def test_loader_knows_every_option():
    loader = _read('ux', 'loader.js')
    for option in OPTIONS:
        assert re.search(rf"\b{option}:\s+\{{ title: ", loader), option
        assert f"import('./{option}.js')" in loader
        assert 'export function attach(lab)' in _read('ux', f'{option}.js')


@pytest.mark.parametrize('lab', sorted(LABS))
def test_each_lab_publishes_its_handle(lab):
    """A lab without ?ux= loads nothing extra; with it, the options reach the lab through one handle"""
    app = _read(lab, 'app.js')
    assert "import { publishLab } from '../shared/lab_handle.js';" in app
    assert f"key: '{lab}', state, workspace, sceneApp, recomputeAndRender, syncSlidersFromState," in app
    assert f'compute: {LABS[lab][1]},' in app
    assert 'btn.dataset.preset = key;' in app
    handle = _read('shared', 'lab_handle.js')
    assert "new URLSearchParams(window.location.search).get('ux')" in handle
    assert "import('../ux/loader.js')" in handle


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


def test_plot_workspace_has_the_hooks_the_options_use():
    workspace = _read('shared', 'plot_workspace.js')
    assert 'onRender(listener) {' in workspace and 'setPanelTransform(transform) {' in workspace
    # a lab without options draws exactly what it is given
    assert 'this.lastPanels = this.panelTransform ? this.panelTransform(this.rawPanels) : this.rawPanels;' in workspace
