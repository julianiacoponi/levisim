"""Tests for shared levisim-web features: mobile UX, light/dark themes, Arial xmgrace, spectrogram,
3D caution warning sign, clickable bench schematic sticker, data-ranged plot axes, and the plot
workspace (tabs, free choice of plots, pop-out windows)."""

from pathlib import Path
import json
import re
import shutil
import subprocess
import pytest

STATIC_DIR = Path(__file__).resolve().parents[1] / 'levisim' / 'web' / 'static'


def test_shared_js_modules_syntax():
    if shutil.which('node') is None:
        pytest.skip('node not installed')
    shared_js = sorted((STATIC_DIR / 'shared').glob('*.js'))
    assert len(shared_js) >= 5
    for path in shared_js:
        res = subprocess.run(['node', '--check', str(path)], capture_output=True, text=True)
        assert res.returncode == 0, f'JS syntax error in {path}: {res.stderr}'


def test_xmgrace_uses_arial_font():
    text = (STATIC_DIR / 'shared' / 'monitor_screen.js').read_text(encoding='utf-8')
    assert "font: 'Arial, Helvetica, sans-serif'" in text


def test_spectrogram_and_reset_key_present():
    text = (STATIC_DIR / 'shared' / 'monitor_screen.js').read_text(encoding='utf-8')
    assert 'setSpectrogram(' in text
    assert 'resetSpectrogram(' in text
    assert 'spectrogramResetKey' in text
    assert '_drawSpectrogramPanel(' in text


def test_warning_sign_and_bench_sticker_exported():
    bench = (STATIC_DIR / 'shared' / 'optics_bench.js').read_text(encoding='utf-8')
    assert 'export function createWarningSign(' in bench
    assert 'export function createBenchSticker(' in bench


def test_light_mode_and_mobile_css_present():
    css = (STATIC_DIR / 'shared' / 'lab_ui.css').read_text(encoding='utf-8')
    assert 'body.theme-light' in css
    assert '@media (max-width: 900px)' in css
    common = (STATIC_DIR / 'shared' / 'lab_common.js').read_text(encoding='utf-8')
    assert 'window.innerWidth <= 900' in common
    assert 'applyLabThemeToScene' in common


LABS = ('free_space_tweezer', 'coherent_scattering_cavity', 'paul_trap', 'magnetic_trap', 'two_tone_entanglement')


def _node(script: str) -> dict:
    if shutil.which('node') is None:
        pytest.skip('node not installed')
    res = subprocess.run(['node', '--input-type=module', '-e', script], capture_output=True, text=True)
    assert res.returncode == 0, res.stderr
    return json.loads(res.stdout)


def test_plot_axes_never_cut_a_curve_off():
    """Whatever limits a lab passes, the resolved window contains every plotted sample."""
    axes_js = json.dumps(str(STATIC_DIR / 'shared' / 'plot_axes.js'))
    out = _node(f"""
    import {{ resolvePanelAxes, clippedFraction }} from {axes_js};
    let seed = 7; const rnd = () => {{ seed = (seed * 1664525 + 1013904223) >>> 0; return seed / 4294967296; }};
    let worst = 0; const cases = [];
    for (let n = 0; n < 400; n++) {{
      const N = 5 + Math.floor(rnd() * 200);
      const logY = rnd() < 0.5;
      const x0 = (rnd() - 0.5) * 1e3, dx = Math.pow(10, -3 + 6 * rnd());
      const xs = Array.from({{ length: N }}, (_, i) => x0 + i * dx);
      const scale = Math.pow(10, -30 + 40 * rnd());
      const series = Array.from({{ length: 1 + Math.floor(rnd() * 4) }}, () => ({{
        ys: xs.map(() => (logY ? scale * Math.pow(10, 12 * rnd()) : scale * (rnd() - 0.5) * 2)),
      }}));
      // limits that are far too narrow on purpose
      const panel = {{ logY, xs, series, yMin: logY ? -3 : -scale * 1e-3, yMax: logY ? -2 : scale * 1e-3,
        symmetricY: rnd() < 0.3, zeroLine: rnd() < 0.3 }};
      // a marker off the common grid, as the operating point of a stability diagram
      if (rnd() < 0.3) panel.series.push({{ xs: [x0 - 3 * N * dx], ys: [logY ? scale : 0], dots: true }});
      const axes = resolvePanelAxes(panel);
      const f = clippedFraction(panel, axes);
      worst = Math.max(worst, f);
      const marker = panel.series.find(s => s.dots);
      if (marker && !(axes.xMin < marker.xs[0])) worst = 1;
      if (n < 3) cases.push(axes);
    }}
    const hint = resolvePanelAxes({{ xs: [0, 1], series: [{{ ys: [0.1, 0.2] }}], yMin: 0, yMax: 2.2 }});
    const log = resolvePanelAxes({{ logY: true, xs: [0, 1, 2], series: [{{ ys: [3e-19, 2e-9, 0] }}] }});
    console.log(JSON.stringify({{ worst, hint, log }}));
    """)
    assert out['worst'] == 0
    # limits passed by a lab are kept as a minimum window
    assert out['hint']['yMin'] <= 0 and out['hint']['yMax'] >= 2.2
    # a logarithmic axis ends on whole decades with headroom, and ignores the non-positive sample
    assert out['log']['yMin'] <= -19 and out['log']['yMax'] >= -8
    assert all(float(t).is_integer() for t in out['log']['yTicks'])


def test_resonance_grid_resolves_a_line_narrower_than_the_spacing():
    grid_js = json.dumps(str(STATIC_DIR / 'shared' / 'frequency_grid.js'))
    out = _node(f"""
    import {{ resonanceGrid }} from {grid_js};
    const f0 = 96.9, width = 1e-6;
    const grid = resonanceGrid(1.0, 180.0, 300, [[f0, width], [-1, 1], [NaN, 1]]);
    const sorted = grid.every((f, i) => i === 0 || f >= grid[i - 1]);
    const nearest = Math.min(...grid.map(f => Math.abs(f - f0)));
    const within = grid.filter(f => Math.abs(f - f0) <= width).length;
    console.log(JSON.stringify({{ n: grid.length, sorted, nearest, within, lo: grid[0], hi: grid[grid.length - 1] }}));
    """)
    assert out['sorted'] and out['lo'] == 1.0 and out['hi'] == 180.0
    assert out['nearest'] == 0.0          # the line centre itself is a grid point
    assert out['within'] >= 9             # and its half-width is sampled on both sides
    assert out['n'] > 300


def test_plot_workspace_tabs_are_free_subsets_of_the_catalogue():
    """The workspace model without a browser: any subset per tab, a limit of four, tabs that persist."""
    ws_js = json.dumps(str(STATIC_DIR / 'shared' / 'plot_workspace.js'))
    out = _node(f"""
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
    const fifthRefused = ws.togglePanel('d') === false;       // four plots: the tab is full
    ws.togglePanel('a');                                        // any plot can leave again
    ws.movePanel('f', -1);
    ws.toggleSeries('b', 'q');
    const afterEdit = drawn[drawn.length - 1];
    const newTab = ws.addTab(['d', 'a']);
    ws.renameTab(newTab, 'mine');
    ws.focusPanels(['c']);
    const focused = ws.activePanelIds();
    const reloaded = make();                                    // a second visit: the layout is restored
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


@pytest.mark.parametrize('lab', LABS)
def test_every_lab_offers_free_plot_selection_tabs_and_popouts(lab):
    html = (STATIC_DIR / lab / 'index.html').read_text(encoding='utf-8')
    app = (STATIC_DIR / lab / 'app.js').read_text(encoding='utf-8')
    # the fixed "Plots: A + B" select and the single pop-out overlay are gone
    assert 'id="sel-view"' not in html and 'id="popout-overlay"' not in html
    assert 'id="btn-plots"' in html and 'id="btn-popout"' in html and 'id="btn-spectrogram"' in html
    assert 'monitorView' not in app
    assert 'new PlotWorkspace(' in app and f"labKey: '{lab}'" in app
    catalogue = re.search(r'const PLOT_CATALOG = \[(.*?)\n\];', app, flags=re.S).group(1)
    ids = re.findall(r"\{ id: '([a-z_]+)'", catalogue)
    assert len(ids) >= 2 and len(set(ids)) == len(ids)
    tabs = re.search(r'const DEFAULT_TABS = \[(.*?)\];', app, flags=re.S).group(1)
    for panel_list in re.findall(r"panels: \[([^\]]*)\]", tabs):
        tab_ids = re.findall(r"'([a-z_]+)'", panel_list)
        assert 1 <= len(tab_ids) <= 4 and set(tab_ids) <= set(ids)
    # every catalogue entry is built by the lab
    for plot_id in ids:
        assert re.search(rf"panels\.{plot_id}\b|\b{plot_id}: \{{|panels\[`motional_", app), plot_id


def test_light_mode_is_a_studio_scene_not_a_brighter_darkroom():
    materials = (STATIC_DIR / 'shared' / 'optics_materials.js').read_text(encoding='utf-8')
    block = re.search(r'export const LAB_THEMES = \{(.*?)\n\};', materials, flags=re.S).group(1)
    dark, light = block.split('light: {')

    def number(text, key):
        return float(re.search(rf'{key}: ([0-9.]+)', text).group(1))

    for key in ('exposure', 'environmentIntensity', 'bloomStrength', 'fill', 'hemi'):
        assert number(light, key) < number(dark, key), key
    assert 'NeutralToneMapping' in light and 'ACESFilmicToneMapping' in dark
    # additive beams are drawn with normal blending under studio light, and the table top is swapped
    assert 'mat.blending = THREE.NormalBlending' in materials
    assert "makeBreadboardTextures('silver'" in materials
    css = (STATIC_DIR / 'shared' / 'lab_ui.css').read_text(encoding='utf-8')
    light_css = css.split('body.theme-light {')[1].split('}')[0]
    assert '--active-bg: #15181d' in light_css and '--blur: none' in light_css


@pytest.mark.parametrize('lab', LABS)
def test_schematic_sticker_sits_in_front_with_the_warning_sign_behind_it(lab):
    scene = next((STATIC_DIR / lab).glob('*_scene.js')).read_text(encoding='utf-8')
    assert 'frontRightPropLayout(' in scene
    assert 'createWarningSign(this.mats, props.sign.position, props.sign.rotationY)' in scene
    assert '...props.sticker,' in scene
    assert "from '../shared/schematics.js'" in scene
    bench = (STATIC_DIR / 'shared' / 'optics_bench.js').read_text(encoding='utf-8')
    layout = bench.split('export function frontRightPropLayout(')[1].split('\n}\n')[0]
    # right of the table centre, at the front edge, and the sign just behind it, at twice its old size
    assert 'centreX = 2.7' in layout
    assert 'tableDepth / 2 - stickerDepth / 2' in layout
    assert 'z - stickerDepth / 2 - 0.30 - 0.36' in layout
    assert 'export const SIGN_SCALE = 2.0;' in bench


def test_bench_view_is_centred_and_fitted_to_the_area_the_drawer_leaves_free():
    """The view offset centres the bench beside the open drawer; a narrow free area zooms the camera out"""
    source = (STATIC_DIR / 'shared' / 'lab_common.js').read_text(encoding='utf-8')
    assert 'camera.setViewOffset(w, h, shift, 0, w, h)' in source
    assert 'export const FREE_ASPECT = 1.4;' in source
    assert 'sceneApp.camera.zoom = Math.min(1, Math.max(MIN_VIEW_ZOOM, freeAspect / FREE_ASPECT));' in source


def test_schematics_use_levisims_own_icons_and_show_no_live_values():
    """The bench sheets draw levisim's own icons (no third-party artwork) and no parameter values"""
    text = (STATIC_DIR / 'shared' / 'schematics.js').read_text(encoding='utf-8')
    for name in ('drawTweezerSchematic', 'drawPaulSchematic', 'drawMagneticSchematic', 'drawTwoToneSchematic'):
        # these sheets take no state: they show the layout, not values that would not follow the controls
        assert f'export function {name}(ctx) {{' in text
    # the cavity sheet takes the number of trapped particles, which changes its layout, and nothing else
    assert "export function drawCavitySchematic(ctx, W = 1024, H = 640, { num_traps = 2 } = {}) {" in text
    assert 'export function drawStickerSheet(ctx, W, H, title) {' in text
    benches = text.split('export function drawTweezerSchematic(')[1]
    assert 'info' not in benches
    cavity = benches.split('export function drawCavitySchematic(')[1].split('\nexport function ')[0]
    others = benches.replace(cavity, '')
    assert '${' not in others
    assert cavity.count('${') == 1 and '`${lay.n} tweezers`' in cavity
    # no ComponentLibrary artwork, licence or credit is shipped
    assert not (STATIC_DIR / 'shared' / 'componentlibrary').exists()
    icons = (STATIC_DIR / 'shared' / 'component_icons.js').read_text(encoding='utf-8')
    drawn = (STATIC_DIR / 'shared' / 'optics_icons.js').read_text(encoding='utf-8')
    for source in (text, icons, drawn):
        assert 'ComponentLibrary' not in source and '.png' not in source
    # the sticker is printed paper lit by the room, without a glow of its own, and is redrawn only
    # when its layout changes
    bench = (STATIC_DIR / 'shared' / 'optics_bench.js').read_text(encoding='utf-8')
    sticker = bench.split('export function createBenchSticker(')[1].split('\n}\n')[0]
    assert 'emissive:' not in sticker and 'emissiveIntensity' not in sticker
    assert 'if (key === layoutKey) return;' in sticker
    assert "new CustomEvent('levisim:schematic-redrawn')" in sticker
    common = (STATIC_DIR / 'shared' / 'lab_common.js').read_text(encoding='utf-8')
    assert "document.addEventListener('levisim:schematic-redrawn', refreshSchematicPopout);" in common
    scene = (STATIC_DIR / 'coherent_scattering_cavity' / 'cavity_scene.js').read_text(encoding='utf-8')
    assert 'layoutOf: (state) => state.num_traps,' in scene
    assert 'this.benchSticker.userData.redraw({ num_traps: params.num_traps });' in scene
    if shutil.which('node') is not None:
        for name in ('schematics.js', 'component_icons.js', 'optics_icons.js'):
            res = subprocess.run(['node', '--check', str(STATIC_DIR / 'shared' / name)], capture_output=True, text=True)
            assert res.returncode == 0, res.stderr


_DRAW_ALL_SHEETS = """
import * as sch from './schematics.js';
// a canvas context that draws nothing and counts the beams (strokes of 4 px or more in a beam colour)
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
"""


def test_cavity_sheet_draws_one_tweezer_beam_and_particle_per_trap(tmp_path):
    """The cavity sheet's tweezer array has one beam per trapped particle for N = 1..8, within the cavity"""
    if shutil.which('node') is None:
        pytest.skip('node is not installed')
    for name in ('schematics.js', 'component_icons.js', 'optics_icons.js'):
        shutil.copy(STATIC_DIR / 'shared' / name, tmp_path / name)
    (tmp_path / 'package.json').write_text('{"type": "module"}', encoding='utf-8')
    (tmp_path / 'draw_all.js').write_text(_DRAW_ALL_SHEETS, encoding='utf-8')
    res = subprocess.run(['node', 'draw_all.js'], cwd=tmp_path, capture_output=True, text=True)
    assert res.returncode == 0, res.stderr
    out = json.loads(res.stdout)
    # the other sheets draw their beams too
    assert all(out[name] > 0 for name in ('drawTweezerSchematic', 'drawPaulSchematic', 'drawMagneticSchematic',
                                          'drawTwoToneSchematic'))
    # three beams that do not depend on N (cavity output, detector y, local oscillator) plus one per tweezer
    assert out['cavity'] == [3 + n for n in range(1, 9)]
    for n, (laid_out, beams, half_span) in enumerate(out['layout'], start=1):
        assert laid_out == n and beams == n
        # all particles sit between the cavity mirrors (±100 px of the sheet around the cavity centre)
        assert half_span <= 80


@pytest.mark.parametrize('lab', ['paul_trap', 'magnetic_trap', 'two_tone_entanglement'])
def test_every_beam_starts_at_a_laser_head(lab):
    scene = next((STATIC_DIR / lab).glob('*_scene.js')).read_text(encoding='utf-8')
    assert 'createLaserHeadAt(this.mats, ' in scene


def test_table_stands_on_legs_in_a_room_with_a_floor():
    bench = (STATIC_DIR / 'shared' / 'optics_bench.js').read_text(encoding='utf-8')
    assert 'export const FLOOR_Y = -4.2;' in bench and 'mesh.userData.legs = legs;' in bench
    room = (STATIC_DIR / 'shared' / 'optics_materials.js').read_text(encoding='utf-8')
    assert 'const floorY = -4.2;' in room and 'sideWall' in room


@pytest.mark.parametrize('lab', ['free_space_tweezer', 'coherent_scattering_cavity', 'paul_trap', 'magnetic_trap',
                                 'two_tone_entanglement'])
def test_monitor_is_half_as_large_again(lab):
    scene = next((STATIC_DIR / lab).glob('*_scene.js')).read_text(encoding='utf-8')
    monitor = scene.split('new SpectrumMonitor(this.mats, {')[1].split('});')[0]
    assert 'width: 7.28' in monitor and 'height: 4.68' in monitor


def test_toolbar_and_panels_have_colour_zones():
    css = (STATIC_DIR / 'shared' / 'lab_ui.css').read_text(encoding='utf-8')
    for zone in ('controls', 'plots', 'ux', 'view'):
        assert f'--zone-{zone}:' in css
    common = (STATIC_DIR / 'shared' / 'lab_common.js').read_text(encoding='utf-8')
    assert 'export function groupToolbarByZone(' in common and 'groupToolbarByZone();' in common


