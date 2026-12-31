"""Behavioral tests for shared web-lab modules, plots, UX panels, guides, and references.

Runs purely with Python + Node.js (zero Three.js / npm install dependency).
"""

import importlib
import json
import re
import shutil
from pathlib import Path

import pytest
from conftest import NODE, node_json, run_node

from levisim.web.server import STATIC_DIR, dispatch_request

pytestmark = pytest.mark.web

UX_DIR = STATIC_DIR / 'ux'
OPTIONS = ('map', 'missions', 'compare', 'tour', 'palette', 'listen')

# lab directory -> (physics module, compute function, default params, scene module)
LABS = {
    'free_space_tweezer': ('tweezer_physics.js', 'computeTweezerSpectraJS', 'DEFAULT_TWEEZER_PARAMS', 'tweezer_scene.js'),
    'coherent_scattering_cavity': ('cavity_physics.js', 'computeCavitySpectraJS', 'DEFAULT_CAVITY_PARAMS', 'cavity_scene.js'),
    'paul_trap': ('paul_physics.js', 'computePaulSpectraJS', 'DEFAULT_PAUL_PARAMS', 'paul_scene.js'),
    'magnetic_trap': ('magnetic_physics.js', 'computeMagneticSpectraJS', 'DEFAULT_MAGNETIC_PARAMS', 'magnetic_scene.js'),
    'two_tone_entanglement': ('two_tone_physics.js', 'computeTwoToneStateJS', 'DEFAULT_TWO_TONE_PARAMS', 'two_tone_scene.js'),
    'dark_focus_tweezer': ('dark_focus_physics.js', 'computeDarkFocusStateJS', 'DEFAULT_DARK_FOCUS_PARAMS', 'dark_focus_scene.js'),
}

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


def _read(*parts: str) -> str:
    return STATIC_DIR.joinpath(*parts).read_text(encoding='utf-8')


# --------------------------------------------------------------------------------------------------
# Shared JS syntax, plotting axes, resonance grids, plot workspace, and schematics
# --------------------------------------------------------------------------------------------------
def test_shared_js_modules_syntax():
    if NODE is None:
        pytest.skip('node is not installed')
    shared_js = sorted((STATIC_DIR / 'shared').glob('*.js')) + sorted(UX_DIR.glob('*.js'))
    assert len(shared_js) >= 10
    for path in shared_js:
        run_node('--check', path)


def test_plot_axes_never_cut_a_curve_off():
    """Whatever limits a lab passes, the resolved window contains every plotted sample."""
    axes_js = json.dumps(str(STATIC_DIR / 'shared' / 'plot_axes.js'))
    out = node_json(f"""
    import {{ resolvePanelAxes, clippedFraction }} from {axes_js};
    let seed = 7; const rnd = () => {{ seed = (seed * 1664525 + 1013904223) >>> 0; return seed / 4294967296; }};
    let worst = 0;
    for (let n = 0; n < 400; n++) {{
      const N = 5 + Math.floor(rnd() * 200);
      const logY = rnd() < 0.5;
      const x0 = (rnd() - 0.5) * 1e3, dx = Math.pow(10, -3 + 6 * rnd());
      const xs = Array.from({{ length: N }}, (_, i) => x0 + i * dx);
      const scale = Math.pow(10, -30 + 40 * rnd());
      const series = Array.from({{ length: 1 + Math.floor(rnd() * 4) }}, () => ({{
        ys: xs.map(() => (logY ? scale * Math.pow(10, 12 * rnd()) : scale * (rnd() - 0.5) * 2)),
      }}));
      const panel = {{ logY, xs, series, yMin: logY ? -3 : -scale * 1e-3, yMax: logY ? -2 : scale * 1e-3,
        symmetricY: rnd() < 0.3, zeroLine: rnd() < 0.3 }};
      if (rnd() < 0.3) panel.series.push({{ xs: [x0 - 3 * N * dx], ys: [logY ? scale : 0], dots: true }});
      const axes = resolvePanelAxes(panel);
      worst = Math.max(worst, clippedFraction(panel, axes));
      const marker = panel.series.find(s => s.dots);
      if (marker && !(axes.xMin < marker.xs[0])) worst = 1;
    }}
    const hint = resolvePanelAxes({{ xs: [0, 1], series: [{{ ys: [0.1, 0.2] }}], yMin: 0, yMax: 2.2 }});
    const log = resolvePanelAxes({{ logY: true, xs: [0, 1, 2], series: [{{ ys: [3e-19, 2e-9, 0] }}] }});
    console.log(JSON.stringify({{ worst, hint, log }}));
    """)
    assert out['worst'] == 0
    assert out['hint']['yMin'] <= 0 and out['hint']['yMax'] >= 2.2
    assert out['log']['yMin'] <= -19 and out['log']['yMax'] >= -8
    assert all(float(t).is_integer() for t in out['log']['yTicks'])


def test_resonance_grid_resolves_a_line_narrower_than_the_spacing():
    grid_js = json.dumps(str(STATIC_DIR / 'shared' / 'frequency_grid.js'))
    out = node_json(f"""
    import {{ resonanceGrid }} from {grid_js};
    const f0 = 96.9, width = 1e-6;
    const grid = resonanceGrid(1.0, 180.0, 300, [[f0, width], [-1, 1], [NaN, 1]]);
    const sorted = grid.every((f, i) => i === 0 || f >= grid[i - 1]);
    const nearest = Math.min(...grid.map(f => Math.abs(f - f0)));
    const within = grid.filter(f => Math.abs(f - f0) <= width).length;
    console.log(JSON.stringify({{ n: grid.length, sorted, nearest, within, lo: grid[0], hi: grid[grid.length - 1] }}));
    """)
    assert out['sorted'] and out['lo'] == 1.0 and out['hi'] == 180.0
    assert out['nearest'] == 0.0
    assert out['within'] >= 9 and out['n'] > 300


def test_plot_workspace_tabs_are_free_subsets_of_the_catalogue():
    """The workspace model without a browser: any subset per tab, limit of four, persistent tabs."""
    ws_js = json.dumps(str(STATIC_DIR / 'shared' / 'plot_workspace.js'))
    out = node_json(f"""
    const noop = () => {{}};
    const node = () => ({{ addEventListener: noop, classList: {{ toggle: noop, contains: () => false, add: noop, remove: noop }}, style: {{}}, append: noop, appendChild: noop, remove: noop, querySelectorAll: () => [], textContent: '' }});
    globalThis.document = {{ getElementById: () => null, addEventListener: noop, createElement: node, body: node(), activeElement: null }};
    globalThis.window = {{ addEventListener: noop, innerWidth: 1440, innerHeight: 900, devicePixelRatio: 1 }};
    const {{ PlotWorkspace }} = await import({ws_js});
    const store = {{}};
    const storage = {{ getItem: k => (k in store ? store[k] : null), setItem: (k, v) => {{ store[k] = v; }} }};
    const drawn = [];
    const monitor = {{ render: (payload) => drawn.push(payload), resetSpectrogram: noop, drawTo: noop }};
    const catalog = ['a', 'b', 'c', 'd', 'e', 'f'].map(id => ({{ id, label: id.toUpperCase() }}));
    const make = () => new PlotWorkspace({{ labKey: 'test', monitor, catalog, defaultTabs: [{{ panels: ['a', 'b'] }}, {{ panels: ['c'] }}], storage, plotsButton: null, popoutButton: null, spectrogramButton: null }});
    const ws = make();
    const curve = (label) => ({{ ys: [1, 2, 3], label }});
    const panels = Object.fromEntries(catalog.map(c => [c.id, {{ title: c.id, xs: [0, 1, 2], series: [curve('p'), curve('q')] }}]));
    ws.render({{ title: 't' }}, panels);
    const first = drawn[drawn.length - 1];
    ws.togglePanel('e'); ws.togglePanel('f');
    const fifthRefused = ws.togglePanel('d') === false;
    ws.togglePanel('a');
    ws.movePanel('f', -1);
    ws.toggleSeries('b', 'q');
    const afterEdit = drawn[drawn.length - 1];
    const newTab = ws.addTab(['d', 'a']);
    ws.renameTab(newTab, 'mine');
    ws.focusPanels(['c']);
    const focused = ws.activePanelIds();
    const reloaded = make();
    console.log(JSON.stringify({{
      firstPanels: first.panels.map(p => p.title), firstTabs: first.tabs.map(t => [t.name, t.active]),
      fifthRefused, edited: afterEdit.panels.map(p => p.title),
      hidden: afterEdit.panels.find(p => p.title === 'b').series.map(s => Boolean(s.hidden)),
      focused, tabsAfterReload: reloaded.state.tabs.map(t => [reloaded._tabName(t), t.panels]),
      audit: ws.audit(),
    }}));
    """)
    assert out['firstPanels'] == ['a', 'b']
    assert out['firstTabs'] == [['A + B', True], ['C', False]]
    assert out['fifthRefused'] is True
    assert out['edited'] == ['b', 'f', 'e']
    assert out['hidden'] == [False, True]
    assert out['focused'] == ['c']
    assert out['tabsAfterReload'] == [['B + F + E', ['b', 'f', 'e']], ['C', ['c']], ['mine', ['d', 'a']]]
    assert all(v == 0 for tab in out['audit'].values() for v in tab.values())


def test_cavity_sheet_draws_one_tweezer_beam_and_particle_per_trap(tmp_path):
    """The cavity schematic sheet draws one beam per trapped particle for N = 1..8."""
    if NODE is None:
        pytest.skip('node is not installed')
    for name in ('schematics.js', 'component_icons.js', 'optics_icons.js'):
        shutil.copy(STATIC_DIR / 'shared' / name, tmp_path / name)
    (tmp_path / 'package.json').write_text('{"type": "module"}', encoding='utf-8')
    (tmp_path / 'draw_all.js').write_text("""
import * as sch from './schematics.js';
const BEAMS = new Set(['#e0001b', '#ff7a00', '#0ea5e9', '#12a150', '#1f6fe0', '#8a2be2']);
function mockContext(counter) {
  const state = { strokeStyle: '#000', lineWidth: 1 };
  const gradient = { addColorStop() {} };
  return new Proxy(state, {
    get(target, prop) {
      if (prop in target) return target[prop];
      if (prop === 'measureText') return (s) => ({ width: 10 * String(s).length });
      if (prop.startsWith('create')) return () => gradient;
      if (prop === 'stroke') return () => { if (BEAMS.has(String(target.strokeStyle)) && target.lineWidth >= 4) counter.beams += 1; };
      return () => {};
    },
    set(target, prop, value) { target[prop] = value; return true; },
  });
}
const out = {};
for (const name of ['drawTweezerSchematic', 'drawPaulSchematic', 'drawMagneticSchematic', 'drawTwoToneSchematic']) {
  const c = { beams: 0 };
  const ctx = mockContext(c);
  sch.drawStickerSheet(ctx, 1024, 640, 'T');
  sch[name](ctx, 1024, 640);
  out[name] = c.beams;
}
out.cavity = [];
out.layout = [];
for (let n = 1; n <= 8; n++) {
  const c = { beams: 0 };
  sch.drawCavitySchematic(mockContext(c), 1024, 640, { num_traps: n });
  out.cavity.push(c.beams);
  const lay = sch.cavityArrayLayout(n);
  out.layout.push([lay.n, lay.offsets.length, Math.max(...lay.offsets.map(Math.abs))]);
}
console.log(JSON.stringify(out));
""", encoding='utf-8')
    out = json.loads(run_node('draw_all.js', cwd=tmp_path).stdout)
    assert all(out[name] > 0 for name in ('drawTweezerSchematic', 'drawPaulSchematic', 'drawMagneticSchematic', 'drawTwoToneSchematic'))
    assert out['cavity'] == [3 + n for n in range(1, 9)]
    for n, (laid_out, beams, half_span) in enumerate(out['layout'], start=1):
        assert laid_out == n and beams == n and half_span <= 80


# --------------------------------------------------------------------------------------------------
# Rich text, text sizing, references, and registered places
# --------------------------------------------------------------------------------------------------
def test_subscripts_are_real_subscripts(tmp_path):
    if NODE is None:
        pytest.skip('node is not installed')
    shutil.copy(STATIC_DIR / 'shared' / 'rich_text.js', tmp_path / 'rich_text.js')
    (tmp_path / 'package.json').write_text('{"type": "module"}', encoding='utf-8')
    (tmp_path / 'check.js').write_text("""
import { richHTML, unicodeSubscripts } from './rich_text.js';
console.log(JSON.stringify([richHTML('E_N = 0.3'), richHTML('G_+ / G_−'), richHTML('T_{eff,x}'), richHTML('num_traps'),
  richHTML('θ_hom'), unicodeSubscripts('f_s = 1 MHz'), unicodeSubscripts('g_y')]));
""", encoding='utf-8')
    assert json.loads(run_node('check.js', cwd=tmp_path).stdout) == [
        'E<sub>N</sub> = 0.3', 'G<sub>+</sub> / G<sub>−</sub>', 'T<sub>eff,x</sub>', 'num_traps',
        'θ<sub>hom</sub>', 'fₛ = 1 MHz', 'g_y',
    ]


def test_text_size_is_applied_and_remembered():
    out = node_json(f"""
    const store = {{}};
    globalThis.localStorage = {{ getItem: k => (k in store ? store[k] : null), setItem: (k, v) => {{ store[k] = String(v); }} }};
    const props = {{}};
    globalThis.document = {{ documentElement: {{ style: {{ setProperty: (k, v) => {{ props[k] = v; }} }}, dataset: {{}} }} }};
    globalThis.window = {{ dispatchEvent: () => true }};
    globalThis.Event = class {{ constructor(t) {{ this.type = t; }} }};
    const m = await import({json.dumps((STATIC_DIR / 'shared' / 'text_size.js').as_uri())});
    const first = m.storedTextSize();
    m.applyTextSize(first);
    const before = props['--ui-text'];
    m.applyTextSize('large', true);
    console.log(JSON.stringify({{ first, before, after: props['--ui-text'], stored: m.storedTextSize() }}));
    """)
    assert out == {'first': 'standard', 'before': '1.35', 'after': '1.5', 'stored': 'large'}


def test_papers_are_sorted_into_kinds_and_each_lab_has_its_own():
    got = node_json(
        f"import({json.dumps((STATIC_DIR / 'shared' / 'references.js').as_uri())}).then(m => "
        "console.log(JSON.stringify({ kinds: m.KINDS, refs: m.REFERENCES, "
        "byLab: Object.fromEntries(" + json.dumps(list(LABS)) + ".map(l => [l, m.referencesByKind(l).map(g => [g.kind, g.papers.map(p => p.key)])])) })))"
    )
    kinds = [k['id'] for k in got['kinds']]
    assert kinds == ['experiment', 'proposal', 'foundation']
    for r in got['refs']:
        assert r['kind'] in kinds and r['use'] and set(r['labs']) <= set(LABS), r['key']
        if 'abstract' in r:
            assert r['licence']['name'].startswith('CC BY ') and 'NC' not in r['licence']['name'], r['key']
        else:
            assert r.get('summary'), r['key']
    by_lab = got['byLab']
    for lab in LABS:
        assert by_lab[lab][0][0] == 'experiment', lab


def test_registered_places_are_unique_sorted_and_fly_the_camera():
    got = node_json(f"""
    const flown = [];
    globalThis.window = {{ levisimPlaces: [
      {{ id: 'b', label: 'B', order: 50, run: () => flown.push('run b') }},
      {{ id: 'a', label: 'A', order: 10, view: {{ pos: [1, 2, 3], target: [0, 0, 0] }}, run: () => flown.push('run a') }},
      {{ id: 'b', label: 'B2', order: 5, run: () => flown.push('run b2') }},
    ] }};
    const src = (await import('fs')).readFileSync({json.dumps(str(STATIC_DIR / 'shared' / 'lab_common.js'))}, 'utf8');
    const body = src.split('export function registeredPlaces() {{')[1].split('\\n}}\\n')[0];
    const chromeScene = {{ diegetic: {{ flyTo: (pos) => flown.push('fly ' + pos.join(',')) }} }};
    const registeredPlaces = new Function('chromeScene', 'window', body);
    const items = registeredPlaces(chromeScene, globalThis.window);
    items.forEach(it => it.run());
    console.log(JSON.stringify({{ labels: items.map(i => i.label), flown }}));
    """)
    assert got['labels'] == ['B2', 'A'] and got['flown'] == ['run b2', 'fly 1,2,3', 'run a']


# --------------------------------------------------------------------------------------------------
# UX tool modules, parameter maps, tours, missions, voices, and robot guide physics
# --------------------------------------------------------------------------------------------------
def test_tool_modules_are_served_and_no_preview_gallery_remains():
    for option in OPTIONS:
        status, ctype, _, _ = dispatch_request('GET', f'/ux/{option}.js')
        assert status == 200 and 'javascript' in ctype
    for name in ('loader.js', 'core.js', 'content.js', 'ux.css', 'robot.js', 'robot_script.js'):
        assert dispatch_request('GET', f'/ux/{name}')[0] == 200
    assert not (UX_DIR / 'index.html').exists()


def test_content_refers_only_to_controls_presets_plots_and_views_that_exist():
    content = node_json(f"""
    import {{ MAPS, MISSIONS, TOURS, VOICES }} from {json.dumps(str(UX_DIR / 'content.js'))};
    const out = {{}};
    for (const lab of Object.keys(TOURS)) {{
      out[lab] = {{
        maps: (MAPS[lab] || []).map(m => ({{ id: m.id, controls: [m.x.control, m.y.control] }})),
        missions: (MISSIONS[lab] || []).map(m => ({{ id: m.id, preset: m.start.preset, controls: m.solution.map(s => s[0]),
          texts: [m.title, m.brief, m.hint, m.debrief].every(t => typeof t === 'string' && (t.length > 10 || t === m.title)) }})),
        tour: (TOURS[lab] || []).map(s => ({{ preset: s.preset || null, controls: (s.set || []).map(x => x[0]), plots: s.plots || [], cam: s.cam || null }})),
        voices: typeof VOICES[lab] === 'function',
      }};
    }}
    console.log(JSON.stringify(out));
    """)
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


@pytest.mark.parametrize('lab', sorted(LABS))
def test_maps_evaluate_on_the_lab_physics(lab):
    module, function, defaults, _ = LABS[lab]
    page = _read(lab, 'index.html')
    ranges = {}
    for tag in re.findall(r'<input[^>]*type="range"[^>]*>', page):
        attrs = dict(re.findall(r'(\w+)="([^"]*)"', tag))
        ranges[attrs['id']] = (float(attrs['min']), float(attrs['max']))
    results = node_json(f"""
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
    """)
    for result in results:
        assert result['untouched'], result
        assert result['finite'] + result['excluded'] == result['total'], result
        assert result['finite'] >= 5, result


@pytest.mark.parametrize('lab', sorted(LABS))
def test_tours_missions_and_voices_hold_on_the_lab_physics(lab):
    module, function, _, _ = LABS[lab]
    res = node_json(f"""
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
    """)
    for step in res['tour']:
        assert step['holds'] is not False, (lab, step)
        if lab == 'dark_focus_tweezer':
            assert step['holds'] is True, step
        assert 'NaN' not in step['text'] and 'undefined' not in step['text'], step
    for mission in res['missions']:
        assert not mission['startMet'] and mission['solved'], (lab, mission)
    assert res['voices'] == {'factor': True, 'ok': True}


def test_every_lab_has_a_robot_and_a_script_that_fits_its_page():
    content = node_json(f"""
    import {{ ROBOT_GUIDES }} from {json.dumps(str(UX_DIR / 'robot_script.js'))};
    const out = {{}};
    for (const [lab, g] of Object.entries(ROBOT_GUIDES)) {{
      out[lab] = {{
        robot: g.robot, accent: g.accent, spots: g.spots,
        lines: [g.hello, g.action.line, g.invite, g.farewell, g.tagline],
        steps: g.steps.map(s => ({{ title: s.title, quip: s.quip, tryIt: s.tryIt || '', preset: s.preset || null,
          controls: (s.set || []).map(x => x[0]), plots: s.plots || [], cam: s.cam || null,
          say: typeof s.say === 'function' }})),
      }};
    }}
    console.log(JSON.stringify(out));
    """)
    assert sorted(content) == sorted(LABS)
    assert len(set(g['robot'] for g in content.values())) == len(LABS)
    for lab, g in content.items():
        page = _read(lab, 'index.html')
        app = _read(lab, 'app.js')
        controls = set(re.findall(r'<input[^>]*\bid="([^"]+)"', page))
        presets = set(re.findall(r"^  (\w+): \{$", app[app.index('const PRESETS'):app.index('const PLOT_CATALOG')], flags=re.M))
        plots = set(re.findall(r"\{ id: '(\w+)'", app[app.index('const PLOT_CATALOG'):app.index('const DEFAULT_TABS')]))
        cams = set(re.findall(r'data-cam="([^"]+)"', page))
        assert 6 <= len(g['steps']) <= 9 and g['steps'][0]['preset'] is not None, lab
        assert 'bench' in cams
        for step in g['steps']:
            assert step['preset'] is None or step['preset'] in presets, (lab, step)
            assert set(step['controls']) <= controls and set(step['plots']) <= plots, (lab, step)
            assert step['cam'] is None or step['cam'] in cams, (lab, step)
            assert step['say'] and len(step['title']) > 3 and len(step['quip']) > 20, (lab, step)


@pytest.mark.parametrize('lab', sorted(LABS))
def test_robot_steps_hold_on_the_lab_physics(lab):
    module, function, _, _ = LABS[lab]
    steps = node_json(f"""
    import fs from 'fs';
    import * as phys from {json.dumps(str(STATIC_DIR / lab / module))};
    import {{ ROBOT_GUIDES }} from {json.dumps(str(UX_DIR / 'robot_script.js'))};
    import {{ richHTML }} from {json.dumps(str(STATIC_DIR / 'shared' / 'rich_text.js'))};
    {CONTROL_SETTERS}
    const app = fs.readFileSync({json.dumps(str(STATIC_DIR / lab / 'app.js'))}, 'utf8');
    const starts = ['function multipoleField', 'const SLEZAK_2018', 'const PRESETS'].map(k => app.indexOf(k)).filter(i => i >= 0);
    const chunk = app.slice(Math.min(...starts), app.indexOf('const PLOT_CATALOG'));
    const names = Object.keys(phys);
    const PRESETS = new Function(...names, chunk + '\\nreturn PRESETS;')(...names.map(k => phys[k]));
    const out = [];
    let preset = null;
    for (const step of ROBOT_GUIDES[{json.dumps(lab)}].steps) {{
      if (step.preset) preset = step.preset;
      const p = structuredClone(PRESETS[preset].params);
      for (const [id, v] of step.set || []) SETTERS[id](p, v, {json.dumps(lab)});
      const t = phys.{function}({{ ...p, num_points: 24, num_sweep: 8 }}).telemetry;
      const text = step.say(t, p);
      const shown = [step.title, text, step.quip, step.tryIt || ''].map(richHTML).join(' ');
      out.push({{ title: step.title, holds: step.holds ? Boolean(step.holds(t, p)) : true, text, underscores: shown.includes('_') }});
    }}
    console.log(JSON.stringify(out));
    """)
    for step in steps:
        assert step['holds'], (lab, step['title'], step['text'])
        assert not step['underscores'], (lab, step['title'])
        assert 'NaN' not in step['text'] and 'undefined' not in step['text'], step


def test_every_paper_notebook_is_linked_from_the_labs_and_every_link_exists():
    """The labs' papers window links each paper to its notebooks (`references.js`, `notebooksFor`)."""
    from pathlib import Path

    notebooks = Path(__file__).resolve().parents[1] / 'notebooks'
    if not notebooks.is_dir():
        pytest.skip('notebooks/ not present (e.g. sdist/wheel run)')
    refs = _read('shared', 'references.js')
    linked = set(re.findall(r"(?:path|notebook): '([^']+\.ipynb)'", refs))
    assert linked, 'no notebook links found in references.js'
    missing = sorted(p for p in linked if not (notebooks / p).is_file())
    assert not missing, f'references.js links notebooks that do not exist: {missing}'
    papers = {p.relative_to(notebooks).as_posix() for p in (notebooks / 'papers').rglob('*.ipynb')}
    unlinked = sorted(papers - linked)
    assert not unlinked, f'paper notebooks with no link from any lab paper: {unlinked}'
    # the links are rendered in the papers window and counted in the inbox
    assert 'paper-nb-link' in _read('shared', 'papers_window.js')
    assert 'notebooksFor' in _read('shared', 'paper_inbox.js')


# --------------------------------------------------------------------------------------------------
# Presets: every preset of every lab shows the regime its label advertises
# --------------------------------------------------------------------------------------------------

def _paul_q(t):
    return max(abs(q) for q in t['q'])


# lab -> preset -> check of the telemetry of the lab's own physics module for that preset
PRESET_REGIMES = {
    'free_space_tweezer': {
        'prr6_pos': lambda t: t['trapped'] and t['coherence_xy'] > 0,
        'prr6_neg': lambda t: t['trapped'] and t['coherence_xy'] > 0,
        'thermal': lambda t: t['trapped'] and t['coherence_xy'] == 0,
        'deep_cool': lambda t: t['trapped'] and max(t['T_eff_x_K'], t['T_eff_y_K']) < 1e-2,
        'recoil': lambda t: t['trapped'] and t['z_eq_nm'] > 0,
    },
    'coherent_scattering_cavity': {
        'quickstart_2x2': lambda t: t['is_stable'],
        'unstable_90': lambda t: not t['is_stable'],
        'prr5_node': lambda t: t['is_stable'] and abs(t['gxy1_kHz']) < 1e-9,
        # the x-like normal mode keeps its orientation where the two x-y couplings cancel
        'prr5_cancel': lambda t: t['is_stable'] and abs(t['mode_angle_deg']) < 0.02 and abs(t['gxy1_kHz']) > 0.5,
        'prr5_anti': lambda t: t['is_stable'] and abs(t['mode_angle_deg']) > 1,
        'delic2020_ground': lambda t: t['is_stable'] and t['occupations']['x1'] < 1,
        'piotrowski2023_2d': lambda t: t['is_stable'] and max(t['occupations']['x1'], t['occupations']['y1']) < 1,
        'prr8_4p': lambda t: t['is_stable'],
        'prr8_8p': lambda t: t['is_stable'],
    },
    'paul_trap': {
        'linear_stable': lambda t: t['is_stable'],
        'near_boundary': lambda t: t['is_stable'] and 0.8 < _paul_q(t) < 0.9,
        'mathieu_unstable': lambda t: not t['is_stable'] and _paul_q(t) > 0.91,
        'ring_3d': lambda t: t['is_stable'] and t['q'][2] == pytest.approx(-2 * t['q'][0]),
        'stray_micromotion': lambda t: t['is_stable'] and t['x_micromotion_um'] > 0,
    },
    'magnetic_trap': {
        'slezak_thermal': lambda t: t['is_levitated'],
        'slezak_uhv': lambda t: t['is_levitated'],
        'hsu_nanodiamond': lambda t: t['is_levitated'],
        'graphite': lambda t: t['is_levitated'],
        'bismuth': lambda t: t['is_levitated'] and t['gamma_eddy_y_Hz'] > 10 * t['gamma_gas_Hz'],   # called eddy-damped
        'drop_escape': lambda t: not t['is_levitated'],
    },
    'two_tone_entanglement': {
        'entangled_balanced': lambda t: t['stable'] and t['E_N'] > 0,
        'deplano2025': lambda t: t['stable'] and t['E_N'] == 0,
        'strong_coop': lambda t: t['stable'] and t['E_N'] > 0.5,
        'beat_destroyed': lambda t: t['E_N'] == 0,
        'parametric_unstable': lambda t: not t['stable'],
    },
    'dark_focus_tweezer': {
        # radiation pressure is not in the model: it must be small, but for the large sphere of the paper
        'small_sphere': lambda t: t['trapped'] and t['scattering_ratio'] < 0.1,
        'almeida2023': lambda t: t['trapped'] and t['scattering_ratio'] > 0.5,
        'tight_bottle': lambda t: t['trapped'] and t['scattering_ratio'] < 0.1,
        'phase_detuned': lambda t: t['trapped'] and t['barrier_z_kT'] < 40,
        'pure_lg_lost': lambda t: not t['trapped'],
        'high_index_unstable': lambda t: not t['trapped'],
    },
}


def _presets_script(lab: str) -> str:
    """The lab's app.js up to its PRESETS table, importing only its physics module, then the
    telemetry of each preset from that module."""
    physics, compute = LABS[lab][0], LABS[lab][1]
    src = _read(lab, 'app.js')
    head = src[:src.index('\n};\n', src.index('const PRESETS = {')) + 4]

    def keep_physics(m):
        return m.group(0).replace(m.group(1), str(STATIC_DIR / lab / physics)) if m.group(1) == f'./{physics}' else ''

    head = re.sub(r"^import[^;]*?from '([^']+)';\n", keep_physics, head, flags=re.M | re.S)
    return head + f"""
const out = {{}};
for (const [key, preset] of Object.entries(PRESETS)) out[key] = {compute}(preset.params).telemetry;
console.log(JSON.stringify(out));
"""


@pytest.mark.parametrize('lab', sorted(PRESET_REGIMES))
def test_every_preset_shows_the_regime_of_its_label(lab):
    """Each preset of each lab, evaluated by the lab's own physics module, is in the regime its label
    claims (stable/unstable, trapped/lost, levitated, E_N > 0, Mathieu q)."""
    telemetry = node_json(_presets_script(lab))
    assert set(telemetry) == set(PRESET_REGIMES[lab]), 'a preset was added or removed: state its regime here'
    wrong = [key for key, holds in PRESET_REGIMES[lab].items() if not holds(telemetry[key])]
    assert not wrong, {key: telemetry[key] for key in wrong}


def test_monitor_screen_text_scale_spectrogram_hover_legend_and_log_guards(tmp_path):
    """Regression coverage for B-01, B-08, B-09, B-10, B-11, B-14, B-17 in monitor_screen.js."""
    if NODE is None:
        pytest.skip('node is not installed')
    for name in ('monitor_screen.js', 'plot_axes.js', 'rich_text.js', 'levibots_brand.js', 'cables.js'):
        shutil.copy(STATIC_DIR / 'shared' / name, tmp_path / name)
    (tmp_path / 'three_stub.js').write_text("""
export class Vector3 {
  constructor(x = 0, y = 0, z = 0) { this.x = x; this.y = y; this.z = z; this.isVector3 = true; }
  copy(v) { this.x = v.x; this.y = v.y; this.z = v.z; return this; }
  set(x, y, z) { this.x = x; this.y = y; this.z = z; return this; }
  clone() { return new Vector3(this.x, this.y, this.z); }
  normalize() { return this; }
  addScaledVector() { return this; }
}
export class Quaternion { setFromUnitVectors() { return this; } }
export class Color { constructor() {} setHex() {} }
export class Group { constructor() { this.position = new Vector3(); this.rotation = { x: 0, y: 0, z: 0 }; this.quaternion = new Quaternion(); this.userData = {}; } add() {} }
export class Object3D extends Group {}
export class Mesh extends Group { constructor() { super(); this.userData = {}; } }
export class MeshStandardMaterial { constructor() { this.color = new Color(); } }
export class MeshBasicMaterial { constructor() { this.color = new Color(); } }
export class PlaneGeometry {}
export class CylinderGeometry {}
export class SphereGeometry {}
export class CanvasTexture { constructor() { this.needsUpdate = false; } }
export class RoundedBoxGeometry {}
export class Curve {}
export const SRGBColorSpace = 'srgb';
export const FrontSide = 0;
""", encoding='utf-8')
    for fname in ('monitor_screen.js', 'cables.js'):
        p = tmp_path / fname
        txt = p.read_text(encoding='utf-8')
        txt = txt.replace("'three'", "'./three_stub.js'")
        txt = txt.replace("'three/addons/geometries/RoundedBoxGeometry.js'", "'./three_stub.js'")
        p.write_text(txt, encoding='utf-8')
    (tmp_path / 'package.json').write_text('{"type": "module"}', encoding='utf-8')
    (tmp_path / 'check_monitor.js').write_text("""
import { SpectrumMonitor } from './monitor_screen.js';

function makeCtx() {
  const texts = [];
  const arcs = [];
  const lines = [];
  const state = {
    fillStyle: '#000', strokeStyle: '#000', lineWidth: 1, font: '14px sans-serif',
    textAlign: 'left', textBaseline: 'alphabetic', globalAlpha: 1,
  };
  let curMove = null;
  const ctx = new Proxy(state, {
    get(target, prop) {
      if (prop in target) return target[prop];
      if (prop === 'measureText') return (s) => ({ width: 8 * String(s).length });
      if (prop === 'fillText') return (t, x, y) => texts.push({ text: String(t), x, y, fill: target.fillStyle, align: target.textAlign });
      if (prop === 'arc') return (x, y, r) => arcs.push({ x, y, r, fill: target.fillStyle });
      if (prop === 'moveTo') return (x, y) => { curMove = { x, y }; };
      if (prop === 'lineTo') return (x, y) => { if (curMove) lines.push({ x0: curMove.x, y0: curMove.y, x1: x, y1: y, stroke: target.strokeStyle }); curMove = { x, y }; };
      if (prop === 'createLinearGradient' || prop === 'createRadialGradient') return () => ({ addColorStop() {} });
      return () => {};
    },
    set(target, prop, v) { target[prop] = v; return true; },
  });
  return { ctx, texts, arcs, lines };
}

function makeCanvas(w, h) {
  const rec = makeCtx();
  return { width: w, height: h, clientWidth: w, clientHeight: h, getContext: () => rec.ctx, _rec: rec };
}

globalThis.document = { createElement: () => makeCanvas(1024, 640) };
const mats = { anodizedRing: {}, stainless: {}, anodized: {} };
const mon = new SpectrumMonitor(mats);

// B-01: _fitText returns '' when maxWidth <= 0, and 2-panel pop-out draws at textScale 2.0
const fitZero = mon._fitText(makeCtx().ctx, 'LONG TITLE', 0);
const fitNeg = mon._fitText(makeCtx().ctx, 'LONG TITLE', -20);
const popCanvas = makeCanvas(500, 334);
const twoPanelPayload = {
  title: 'TEST', statusText: 'OK', statusColor: '#fbbf24', footer: 'f',
  panels: [
    { title: 'PANEL_A', xs: [0, 1, 2], logY: false, series: [{ ys: [1, 2, 3], label: 's1', colorIndex: 0 }] },
    { title: 'PANEL_B', xs: [0, 1, 2], logY: false, series: [{ ys: [3, 2, 1], label: 's2', colorIndex: 1 }] },
  ],
};
mon.drawTo(popCanvas, twoPanelPayload, null, { textScale: 2.0, cssWidth: 500, cssHeight: 334 });
const drawnTitlesAt2x = popCanvas._rec.texts.map(t => t.text).filter(t => t.includes('PANEL_'));

// B-08: _colormapRGB(NaN) -> dark bg; unnormalized slices; x-range reset; first visible series
const nanColor = mon._colormapRGB(NaN);
mon.setSpectrogram(true);
const specBase = (amp, xHi, hidden0 = false) => ({
  title: 'SPEC', spectrogramResetKey: 'same',
  panels: [
    {
      title: 'P', xLabel: 'f (kHz)', logY: true, xs: [0, xHi / 2, xHi],
      series: [
        { ys: [amp, amp * 10, amp], label: 'S0', hidden: hidden0 },
        { ys: [amp * 1e-4, amp * 1e-3, amp * 1e-4], label: 'S1', hidden: false },
      ],
    },
    { kind: 'spectrogram' },
  ],
});
mon.render(specBase(1e-10, 100));
mon.render(specBase(1e-14, 100));
const slice0Max = Math.max(...mon.spectrogramHistory[0]);
const slice1Max = Math.max(...mon.spectrogramHistory[1]);
const histCountSameX = mon.spectrogramHistory.length;
// Changing xHi resets history even with identical spectrogramResetKey
mon.render(specBase(1e-14, 200));
const histCountAfterXChange = mon.spectrogramHistory.length;
// Hidden series[0] is skipped in favor of visible series[1]
mon.render(specBase(1e-10, 200, true));
const visibleTitle = mon.spectrogramRange.title;
// Degenerate xHi === xLo is ignored
const beforeDeg = mon.spectrogramHistory.length;
mon.render(specBase(1e-10, 0));
const afterDeg = mon.spectrogramHistory.length;

// B-09: hover.y scales by logicalH / cssH when canvas aspect differs from CSS box
const squishCanvas = makeCanvas(400, 300);
squishCanvas.clientWidth = 100;
squishCanvas.clientHeight = 300;
mon.drawTo(squishCanvas, twoPanelPayload, { x: 50, y: 80 }, { textScale: 1, cssWidth: 100, cssHeight: 300 });
const squishHoverTexts = squishCanvas._rec.texts.map(t => t.text).filter(t => t.startsWith('s1:') || t.startsWith('s2:'));

// B-10: hover out-of-domain does not fabricate curve values; scatter-only panel shows nearest point
const oodCanvas = makeCanvas(800, 500);
const oodPayload = {
  title: 'OOD', panels: [{
    title: 'POT', xs: [-1, 0, 1], hoverUnit: 'μm', logY: false,
    series: [
      { ys: [10, 0, 10], label: 'short_curve' },
      { xs: [-3, 0, 3], ys: [20, 0, 20], label: 'long_curve' },
    ],
  }],
};
// Hover near x = 2.5 (inside [-3, 3] but outside [-1, 1])
mon.drawTo(oodCanvas, oodPayload, { x: 700, y: 250 }, { textScale: 1, cssWidth: 800, cssHeight: 500 });
const oodHover = oodCanvas._rec.texts.map(t => t.text).filter(t => t.includes('curve:'));

const eigCanvas = makeCanvas(800, 500);
const eigPayload = {
  title: 'EIG', panels: [{
    title: 'EIGEN', logY: false, xMin: -10, xMax: 10,
    series: [{ xs: [0], ys: [100], label: 'damped', dots: true }],
  }],
};
// Point (0, 100) is near center of plot
mon.drawTo(eigCanvas, eigPayload, { x: 430, y: 250 }, { textScale: 1, cssWidth: 800, cssHeight: 500 });
const eigHover = eigCanvas._rec.texts.map(t => t.text).filter(t => t.startsWith('damped:'));

// B-11: multi-row legend '+ N more' never overflows x0 + w (4-panel 8-bead comb layout)
const legCanvas = makeCanvas(600, 420);
const manySeries = Array.from({ length: 16 }, (_, i) => ({ ys: [1, 2], label: `S_x${i + 1}x${i + 1}`, colorIndex: i }));
const combPanel = { title: 'M', xs: [0, 1], logY: false, series: manySeries };
mon.drawTo(legCanvas, { title: 'COMB', panels: [combPanel, combPanel, combPanel, combPanel] }, null, { textScale: 1, cssWidth: 600, cssHeight: 420 });
const moreItem = legCanvas._rec.texts.find(t => t.text.includes('more'));
const moreRightEdge = moreItem ? moreItem.x + 8 * moreItem.text.length : 0;

// B-14: Light xmgrace status color remapping + colorLight support
mon.setTheme('xmgrace');
const lightCanvas = makeCanvas(800, 500);
mon.drawTo(lightCanvas, {
  title: 'LIGHT', statusText: 'PYTHON', statusColor: '#fbbf24',
  panels: [{ title: 'P', xs: [0, 1], logY: false, series: [{ ys: [1, 2], label: 'A', color: '#94a3b8', colorLight: '#475569' }] }],
});
const lightStatusFill = lightCanvas._rec.texts.find(t => t.text === 'PYTHON')?.fill;
const lightLegendFill = lightCanvas._rec.texts.find(t => t.text.includes('A'))?.fill;

// B-17: log-Y skips non-positive scatter dots and non-positive floorValue
const logCanvas = makeCanvas(800, 500);
mon.drawTo(logCanvas, {
  title: 'LOG', panels: [{
    title: 'L', xs: [0, 1, 2], logY: true, floorValue: 0,
    series: [
      { ys: [1e-10, 1e-8, 1e-10], label: 'line' },
      { xs: [0, 1, 2], ys: [-5, 0, 1e-9], label: 'dots', dots: true },
    ],
  }],
});
// 1 arc for positive dot (status pill not present -> 0 status arcs)
const logDotCount = logCanvas._rec.arcs.length;

console.log(JSON.stringify({
  fitZero, fitNeg, drawnTitlesAt2x, nanColor,
  sliceDiff: slice0Max - slice1Max, histCountSameX, histCountAfterXChange, visibleTitle,
  degIgnored: beforeDeg === afterDeg,
  squishHoverTexts, oodHover, eigHover,
  moreFound: Boolean(moreItem), moreRightEdge,
  lightStatusFill, lightLegendFill, logDotCount,
}));
""", encoding='utf-8')
    out = json.loads(run_node('check_monitor.js', cwd=tmp_path).stdout)
    assert out['fitZero'] == '' and out['fitNeg'] == ''
    assert len(out['drawnTitlesAt2x']) == 2
    assert out['nanColor'] == [8, 12, 36]
    assert out['sliceDiff'] == pytest.approx(4.0, abs=0.1)
    assert out['histCountSameX'] == 2 and out['histCountAfterXChange'] == 1
    assert out['visibleTitle'] == 'S1'
    assert out['degIgnored'] is True
    assert any(t.startswith('s1:') for t in out['squishHoverTexts'])
    assert any(t.startswith('long_curve:') for t in out['oodHover'])
    assert not any(t.startswith('short_curve:') for t in out['oodHover'])
    assert len(out['eigHover']) == 1
    assert out['moreFound'] is True and out['moreRightEdge'] <= 820
    assert out['lightStatusFill'] == '#b45309'
    assert out['lightLegendFill'] == '#475569'
    assert out['logDotCount'] == 1


def test_plot_workspace_popout_cleanup_spectrogram_rename_and_ghost_keys():
    """Regression coverage for B-05, B-07, B-15, B-18, B-21 in plot_workspace.js."""
    ws_js = json.dumps(str(STATIC_DIR / 'shared' / 'plot_workspace.js'))
    out = node_json(f"""
    const noop = () => {{}};
    const docListeners = new Set();
    function makeNode(tag = 'div') {{
      const kids = [];
      return {{
        tagName: tag.toUpperCase(), className: '', style: {{}}, dataset: {{}}, hidden: false, disabled: false,
        textContent: '', value: '', title: '', children: kids, childNodes: kids,
        clientWidth: 600, clientHeight: 400, offsetWidth: 600,
        classList: {{ toggle: noop, contains: () => false, add: noop, remove: noop }},
        setAttribute: noop, addEventListener: noop, remove: noop, contains: () => false,
        append(...items) {{ kids.push(...items); }},
        appendChild(it) {{ kids.push(it); return it; }},
        querySelector: () => null, querySelectorAll: () => [],
        getBoundingClientRect: () => ({{ left: 0, top: 0, width: 600, height: 400 }}),
      }};
    }}
    globalThis.document = {{
      getElementById: () => null,
      addEventListener: (ev, fn) => {{ if (ev === 'pointerdown') docListeners.add(fn); }},
      removeEventListener: (ev, fn) => {{ if (ev === 'pointerdown') docListeners.delete(fn); }},
      createElement: (tag) => makeNode(tag),
      body: makeNode('body'),
      activeElement: null,
    }};
    globalThis.window = {{ addEventListener: noop, innerWidth: 1440, innerHeight: 900, devicePixelRatio: 1 }};
    const {{ PlotWorkspace }} = await import({ws_js});
    const store = {{}};
    const storage = {{ getItem: k => (k in store ? store[k] : null), setItem: (k, v) => {{ store[k] = v; }} }};
    let specResets = 0;
    const monitor = {{
      themeKey: 'rf', powerOn: true,
      setTheme(k) {{ this.themeKey = k; }},
      render: noop, drawTo: noop,
      resetSpectrogram() {{ specResets += 1; }},
    }};
    const catalog = ['a', 'b', 'c'].map(id => ({{ id, label: id.toUpperCase() }}));
    const ws = new PlotWorkspace({{
      labKey: 'r2test', monitor, catalog,
      defaultTabs: [{{ panels: ['a'] }}, {{ panels: ['b'] }}],
      storage, plotsButton: null, popoutButton: null, spectrogramButton: null,
    }});
    ws.render({{ title: 't' }}, {{
      a: {{ title: 'A', xs: [0, 1], series: [{{ ys: [1, 2], label: 'S' }}] }},
      b: {{ title: 'B', xs: [0, 1], series: [{{ ys: [1, 2], label: 'S' }}] }},
    }});

    // B-05: open & close pop-out window leaks 0 document pointerdown listeners
    const beforeListeners = docListeners.size;
    const win = ws.openWindow(ws.state.tabs[0].id, {{ settings: true }});
    const duringListeners = docListeners.size;
    // B-18: renameTab does not wipe win.settings DOM
    const sentinel = {{ tag: 'sentinel' }};
    win.settings.childNodes.push(sentinel);
    ws.renameTab(ws.state.tabs[0].id, 'Custom');
    const settingsPreserved = win.settings.childNodes.includes(sentinel);
    // B-15: setTheme updates open window signature
    const sigBeforeTheme = win.signature;
    monitor.setTheme('xmgrace');
    const sigAfterTheme = win.signature;
    ws._closeWindow(win.id);
    const afterListeners = docListeners.size;

    // B-07: addTab with activate:false and toggleSpectrogram on non-active tab do not reset spectrogram
    const resetsBefore = specResets;
    const tab3 = ws.addTab(['c'], '', {{ activate: false }});
    const activeUnchanged = ws.state.active === ws.state.tabs[0].id;
    const nonActiveToggle = ws.toggleSpectrogram(ws.state.tabs[1].id);
    const resetsAfter = specResets;

    // B-21: __ghost__ hidden keys are stripped on _save and removable via clearHiddenKeys
    ws.toggleSeries('a', '__ghost__A::S');
    ws.toggleSeries('a', 'S');
    const saved = JSON.parse(store['levisim_web_plots_v1_r2test']);
    const savedHiddenA = saved.tabs[0].hidden.a || [];
    ws.clearHiddenKeys(k => k.startsWith('__ghost__A::'));
    const memHiddenA = ws.state.tabs[0].hidden.a || [];

    console.log(JSON.stringify({{
      beforeListeners, duringListeners, afterListeners,
      settingsPreserved, themeChangedSig: sigBeforeTheme !== sigAfterTheme,
      activeUnchanged, nonActiveToggle, resetsDelta: resetsAfter - resetsBefore,
      savedHiddenA, memHiddenA,
    }}));
    """)
    assert out['beforeListeners'] == 0 and out['duringListeners'] == 1 and out['afterListeners'] == 0
    assert out['settingsPreserved'] is True
    assert out['themeChangedSig'] is True
    assert out['activeUnchanged'] is True and out['nonActiveToggle'] is False and out['resetsDelta'] == 0
    assert out['savedHiddenA'] == ['S'] and out['memHiddenA'] == ['S']


def test_compare_unit_conversion_and_light_palette():
    """Regression coverage for B-04, B-14, B-21 in ux/compare.js."""
    cmp_js = json.dumps(str(UX_DIR / 'compare.js'))
    out = node_json(f"""
    const noop = () => {{}};
    function makeNode(tag = 'div') {{
      const listeners = {{}};
      return {{
        tagName: tag.toUpperCase(), className: '', style: {{}}, dataset: {{}}, hidden: false, disabled: false,
        textContent: '', firstChild: null,
        classList: {{ toggle: noop, contains: () => false, add: noop, remove: noop }},
        setAttribute: noop, remove: noop,
        addEventListener(ev, fn) {{ (listeners[ev] = listeners[ev] || []).push(fn); }},
        click() {{ (listeners.click || []).forEach(fn => fn()); }},
        append: noop, appendChild: noop,
      }};
    }}
    globalThis.document = {{
      createElement: (t) => makeNode(t),
      getElementById: () => null,
      querySelector: () => null,
      body: makeNode('body'),
    }};
    globalThis.window = {{ addEventListener: noop, dispatchEvent: noop }};
    const {{ attach }} = await import({cmp_js});
    let currentTransform = null;
    const cleared = [];
    const lab = {{
      workspace: {{
        rawPanels: {{
          potential: {{ xLabel: 'Vertical position y (μm)', yLabel: 'U(y) / k_B (K)', hoverUnit: 'μm', logY: false, xs: [-75, 0, 75], series: [{{ label: 'U', ys: [10, 0, 10] }}] }},
          psd: {{ xLabel: 'ω / 2π (Hz)', yLabel: 'PSD', hoverUnit: 'Hz', logY: true, xs: [1, 2], series: [{{ label: 'Sxx', ys: [1e-10, 1e-9] }}] }},
        }},
        setPanelTransform(fn) {{ currentTransform = fn; }},
        clearHiddenKeys(pred) {{ cleared.push(pred('__ghost__A::U')); }},
        onRender: () => noop,
      }},
      compute: () => ({{ telemetry: {{}} }}),
      state: {{ params: {{}} }},
    }};
    const ui = attach(lab);
    ui.pin();
    const outPanels = currentTransform({{
      potential: {{ xLabel: 'Vertical position y (mm)', yLabel: 'U(y) / k_B (K)', hoverUnit: 'mm', logY: false, xs: [-1, 0, 1], series: [{{ label: 'U', ys: [5, 0, 5] }}] }},
      psd: {{ xLabel: 'ω / 2π (Hz)', yLabel: 'DIFFERENT_Y', hoverUnit: 'Hz', logY: true, xs: [1, 2], series: [{{ label: 'Sxx', ys: [1, 2] }}] }},
    }});
    const ghostPot = outPanels.potential.series.find(s => s.ghost);
    const ghostPsd = outPanels.psd.series.find(s => s.ghost);
    console.log(JSON.stringify({{
      xs: ghostPot.xs, key: ghostPot.key, colorLight: ghostPot.colorLight,
      skippedIncompatibleY: !ghostPsd,
    }}));
    """)
    assert out['xs'] == pytest.approx([-0.075, 0.0, 0.075], rel=1e-12, abs=0)
    assert out['key'] == '__ghost__A::U'
    assert out['colorLight'] == '#475569'
    assert out['skippedIncompatibleY'] is True


def test_lab_apps_fetch_race_guards_labels_and_schematic_zindex():
    """Regression coverage for B-06, B-12, B-13, B-19, B-20 across lab app.js & lab_common.js."""
    for lab in LABS:
        src = _read(lab, 'app.js')
        assert 'AbortController' in src and 'fetchSeq' in src, f'{lab}/app.js missing B-06 fetch race guard'
        assert 'skipSpectrogramPush: true' in src, f'{lab}/app.js missing skipSpectrogramPush on Python callback'

    # B-12: Two-Tone footer guards unstable sentinels and does not clamp ratio to 0.94
    tt = _read('two_tone_entanglement', 'app.js')
    assert "stable ? tel.nu_tilde_floquet.toFixed(3) : '∞'" in tt
    assert "stable ? tel.duan_ratio_floquet.toFixed(2) : '∞'" in tt
    assert 'Math.min(0.94, p.ratio)' not in tt
    assert 'G_+/G_− ≥ 1: unstable' in tt

    # B-13: Magnetic Trap potential title avoids double negative and handles unlevitated state
    mag = _read('magnetic_trap', 'app.js')
    assert 'Math.abs(tel.y_eq_um)' in mag
    assert 'no levitated equilibrium in gap' in mag

    # B-19: Schematic pop-out raises z-index on open and pointerdown
    common = _read('shared', 'lab_common.js')
    assert 'raiseWindow(schemOverlay)' in common

    # B-20: Dark Focus panels all specify hoverUnit and handle untrapped kurtosis title
    df = _read('dark_focus_tweezer', 'app.js')
    assert df.count("hoverUnit: 'Hz'") >= 1 and df.count("hoverUnit: 'μm'") >= 3
    assert 'unconfined' in df


def test_links_under_the_lab_titles_lead_to_sections_of_the_docs():
    """A descriptor under a lab's title links to a page of the docs and, where it names one, to a heading of that page"""
    docs = Path(__file__).resolve().parent.parent / 'docs'
    if not docs.is_dir():
        pytest.skip('docs/ not present (a run against an installed wheel)')
    source = (STATIC_DIR / 'shared' / 'lab_common.js').read_text(encoding='utf-8')
    links = re.findall(r"'((?:guide/|concepts/|interactive_labs)[^']*)'", source)
    assert len(links) == 6
    for link in links:
        page, _, anchor = link.partition('#')
        titles = re.findall(r'^#+ (.+)$', (docs / page).with_suffix('.md').read_text(encoding='utf-8'), re.M)
        assert anchor in {'', *(re.sub(r'[^a-z0-9]+', '-', title.lower()).strip('-') for title in titles)}, link
    classes = re.findall(r"API\('([\w.]+)', '(\w+)'\)", source)
    assert len(classes) == 5
    for module, name in classes:
        assert getattr(importlib.import_module(module), name).__module__ == module, name
