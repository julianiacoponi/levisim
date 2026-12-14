"""Tests of the shared chrome of the web labs: the labs menu, the fixed 3D view, the floating
windows (stability, telemetry, plots, schematic), the engine badge, the warning sign's text, the
text size, the groups of the tool panels, and the free-space tweezer's trace recorder."""

import json
import shutil
import subprocess

import pytest

from levisim.web.server import STATIC_DIR

import web_scene_harness as harness

LABS = ('free_space_tweezer', 'coherent_scattering_cavity', 'paul_trap', 'magnetic_trap', 'two_tone_entanglement',
        'dark_focus_tweezer')
NODE = shutil.which('node')


def _read(*parts: str) -> str:
    return STATIC_DIR.joinpath(*parts).read_text(encoding='utf-8')


def test_labs_menu_lists_every_lab_and_the_way_back():
    common = _read('shared', 'lab_common.js')
    for lab in LABS:
        assert f"['{lab}', " in common
        # each lab's toolbar has the link that the menu replaces
        assert '<a class="pill-link" href="../">Labs</a>' in _read(lab, 'index.html')
    assert "home.textContent = '← All labs';" in common
    assert "item.setAttribute('aria-current', 'page');" in common
    assert 'installLabMenu();\n  groupToolbarByZone();' in common
    assert '.lab-nav-menu {' in _read('shared', 'lab_ui.css')


def test_folding_a_panel_away_does_not_move_the_3d_view():
    common = _read('shared', 'lab_common.js')
    view = common.split('const applyViewOffset = () => {')[1].split('};')[0]
    assert 'DRAWER_WIDTH + 14' in view and 'TOOL_COLUMN_WIDTH + 14' in view
    assert 'MutationObserver' not in common.split('const applyViewOffset = () => {')[1].split('// 2. Light')[0]


def test_stability_and_telemetry_share_one_status_window():
    common = _read('shared', 'lab_common.js')
    assert 'const statusWindows = installStatusWindows(sceneApp);' in common
    status = common.split('export function installStatusWindows(')[1].split('\n}\n')[0]
    assert "id: 'status-window'," in status and "btn.textContent = 'Status';" in status
    assert "'stability-window'" not in common and "'telemetry-window'" not in common
    # the telemetry also goes, at all times, to the screen under the warning sign
    assert 'sign.userData.setTelemetry([...readTelemetryRows(telemetryBox), ...engineRow()])' in status
    # the window repeats the warning sign's reason and advice
    assert 'sign.userData.setWarning = (active, subtitle = \'\', tSec = 0, advice = \'\') => {' in common
    floating = _read('shared', 'float_window.js')
    for name in ('export function createFloatWindow(', 'export function addResizeGrip(', 'export function keepInViewport(',
                 'export function makeDraggable('):
        assert name in floating
    for lab in LABS:
        page = _read(lab, 'index.html')
        assert 'Telemetry</div>' in page   # the section that moves into the telemetry window
        if lab != 'free_space_tweezer':
            assert 'id="stability-pill"' in page


def test_plot_and_schematic_popouts_resize_and_follow_the_screen_type():
    workspace = _read('shared', 'plot_workspace.js')
    assert 'addResizeGrip(root, { minWidth: 360, minHeight: 240 });' in workspace
    assert "monitor.setTheme = (key) => { setTheme(key); this._redraw({ skipSpectrogramPush: true }); };" in workspace
    assert 'keepInViewport(win.root' in workspace
    common = _read('shared', 'lab_common.js')
    assert 'addResizeGrip(schemOverlay, { widthOnly: true, minWidth: 360 });' in common
    css = _read('shared', 'lab_ui.css')
    assert '.float-grip {' in css and 'resize: both' not in css


def test_engine_badge_says_where_the_physics_runs():
    for lab in LABS:
        page = _read(lab, 'index.html')
        assert '>Physics: in browser</span>' in page and 'It is not a frame rate.' in page
        assert '60 FPS JS' not in page and '60 FPS JS' not in _read(lab, 'app.js')


def test_warning_sign_fits_its_text_and_gives_each_lab_its_own_advice():
    bench = _read('shared', 'optics_bench.js')
    assert 'function fitText(ctx, text, x, y, maxWidth,' in bench and 'function fitLines(ctx, text, maxWidth,' in bench
    assert "g.userData.setWarning = (active, subtitle = '', tSec = 0, hint = '') => {" in bench
    assert "ctx.fillText('CAUTION: UNSTABLE'" not in bench
    for scene in ('coherent_scattering_cavity/cavity_scene.js', 'paul_trap/paul_scene.js',
                  'magnetic_trap/magnetic_scene.js', 'two_tone_entanglement/two_tone_scene.js'):
        source = _read(*scene.split('/'))
        assert ".userData.setWarning(!" in source and ", t, '" in source


def test_record_trace_streams_into_the_time_trace_and_can_be_stopped():
    page = _read('free_space_tweezer', 'index.html')
    assert 'id="btn-stop-trace"' in page
    app = _read('free_space_tweezer', 'app.js')
    assert 'createFreeSpaceTraceRecorder(state.params, {' in app
    assert 'panels.traces = recordingTracesPanel();' in app
    assert "if (btnStop) btnStop.addEventListener('click', finishRecording);" in app
    # a Time Trace panel of its own: live, paused, recording (the plot fills out the whole duration)
    # and recorded (frozen until 'Resume live trace')
    for id_ in ('trace-mode', 'btn-trace-pause', 'btn-trace-live', 'trace-progress'):
        assert f'id="{id_}"' in page, id_
    assert "if (!lastSpectra || traceView.mode !== 'live') return;" in app
    assert "setTraceView('recorded');" in app and "panels.traces = recordedTracesPanel();" in app
    assert 'xMax: rec.duration_s * 1e3,' in app
    assert "const divider = el('span', 'pw-divider');" in _read('shared', 'plot_workspace.js')
    assert 'computeTrapProperties' not in _read('free_space_tweezer', 'tweezer_physics.js')


@pytest.mark.skipif(NODE is None, reason='node is not installed')
def test_recorded_trace_has_the_trap_frequency_and_thermal_variance(tmp_path):
    """The exact discretisation reproduces Ω_x and k_B T_eff / (m Ω²) at any sample rate"""
    for name in ('tweezer_physics.js',):
        shutil.copy(STATIC_DIR / 'free_space_tweezer' / name, tmp_path / name)
    (tmp_path / 'package.json').write_text('{"type": "module"}', encoding='utf-8')
    (tmp_path / 'check.js').write_text("""
import * as P from './tweezer_physics.js';
const KB = 1.380649e-23;
const out = {};
for (const fs of [500000, 1000000, 2000000]) {
  let ratio = 0;
  for (let k = 0; k < 8; k++) {
    const r = P.simulateFreeSpaceTraceJS({}, { duration_s: 0.04, fs_Hz: fs, seed: 31 + k });
    let v = 0; for (let i = 0; i < r.num_samples; i++) v += r.x[i] ** 2;
    ratio += v / r.num_samples / (KB * r.trap.TeffX / (r.trap.m * r.trap.Ox ** 2)) / 8;
  }
  out[fs] = ratio;
}
const r = P.simulateFreeSpaceTraceJS({}, { duration_s: 0.1, fs_Hz: 1000000, seed: 5 });
const est = P.estimateSpectralDensityJS(r.x, r.x, r.dt, { num_segments: 16, overlap: 0, window: 'rectangular',
  subtract_segment_mean: false, num_segments_to_average: 16, one_sided: true });
let im = 1; for (let i = 1; i < est.values_re.length; i++) if (est.values_re[i] > est.values_re[im]) im = i;
out.peak_kHz = est.freq_kHz[im]; out.fx_kHz = r.trap.Ox / 2 / Math.PI / 1e3; out.df_kHz = est.df_Hz / 1e3;
// recording in chunks gives the same samples as all at once
const a = P.createFreeSpaceTraceRecorder({}, { duration_s: 0.01, fs_Hz: 1000000, seed: 9 });
const b = P.createFreeSpaceTraceRecorder({}, { duration_s: 0.01, fs_Hz: 1000000, seed: 9 });
a.step(a.num_samples); while (!b.done) b.step(777);
out.chunked_equal = a.x.every((v, i) => v === b.x[i]) && b.count === b.num_samples;
console.log(JSON.stringify(out));
""", encoding='utf-8')
    res = subprocess.run(['node', 'check.js'], cwd=tmp_path, capture_output=True, text=True)
    assert res.returncode == 0, res.stderr
    out = json.loads(res.stdout)
    for fs in ('500000', '1000000', '2000000'):
        assert out[fs] == pytest.approx(1.0, abs=0.15), (fs, out[fs])
    # the peak of one noisy periodogram scatters by about the linewidth, not by one bin
    assert abs(out['peak_kHz'] - out['fx_kHz']) <= max(4 * out['df_kHz'], 0.005 * out['fx_kHz'])
    assert out['chunked_equal']


def test_toolbar_is_gathered_into_groups_with_icons():
    common = _read('shared', 'lab_common.js')
    for needle in ("reset.id = 'btn-reset-view';", "id: 'btn-goto',", "id: 'btn-chamber',", 'export function setThemeIcon(btn, mode) {',
                   "if (brand && btnLight) brand.after(btnLight);", "for (const id of ['btn-traces', 'sel-theme', 'btn-mon-power', 'btn-spectrogram', 'btn-popout']) {",
                   'consolidateToolbar();\n  installTextSizeMenu();\n  installBrandLinks();\n  installLabMenu();\n  groupToolbarByZone();\n  trackToolbarHeight();'):
        assert needle in common, needle
    # panels sit below the toolbar however tall it is
    assert 'top: calc(var(--topbar-bottom, 54px) + 10px)' in _read('shared', 'lab_ui.css')
    assert 'top: calc(var(--topbar-bottom, 54px) + 12px)' in _read('ux', 'ux.css')


def test_monitor_click_opens_a_plot_window_with_tabs_and_settings():
    monitor = _read('shared', 'monitor_screen.js')
    assert 'if (this.onScreenClick) {\n      this.onScreenClick();' in monitor
    workspace = _read('shared', 'plot_workspace.js')
    for needle in ('monitor.onScreenClick = () => this.openWindow(this.state.active);', "const strip = el('div', 'pw-tabs');",
                   "const settings = el('aside', 'pw-settings');", "section('This tab')", "section('Screen')", "section('All tabs')",
                   "btnNew.title = 'Open another window (on another tab)';"):
        assert needle in workspace, needle
    assert '_buildPopover' not in workspace and 'plots-popover' not in _read('shared', 'lab_ui.css')
    for lab in LABS:
        assert "hint: 'Click a tab to switch plots, or the screen to open the plots in a window'," in \
            next((STATIC_DIR / lab).glob('*_scene.js')).read_text(encoding='utf-8')


def test_no_prr_citations_and_papers_with_dois():
    import re
    refs = _read('shared', 'references.js')
    dois = re.findall(r"doi: '([^']+)'", refs)
    assert len(dois) == len(set(dois)) >= 50 and '10.1103/wrd3-t5cf' in dois
    # most of the papers come from the levitated-optomechanics community since 2010
    years = [int(y) for y in re.findall(r"key: '[^']+ (\d{4})'", refs)]
    assert sum(y >= 2010 for y in years) > 0.6 * len(years)
    for site in ('https://www.ucloptomechanics.com/', 'https://romeroisartgroup.com/'):
        assert f"url: '{site}'" in refs
    for lab in LABS:
        for path in (STATIC_DIR / lab).glob('*'):
            if path.suffix in ('.js', '.html'):
                assert 'PRR' not in path.read_text(encoding='utf-8'), path
    assert 'installReferences(currentLabKey(), installPapersWindow(currentLabKey()));' in _read('shared', 'lab_common.js')


@pytest.mark.skipif(NODE is None, reason='node is not installed')
def test_subscripts_are_real_subscripts(tmp_path):
    shutil.copy(STATIC_DIR / 'shared' / 'rich_text.js', tmp_path / 'rich_text.js')
    (tmp_path / 'package.json').write_text('{"type": "module"}', encoding='utf-8')
    (tmp_path / 'check.js').write_text("""
import { richHTML, unicodeSubscripts } from './rich_text.js';
console.log(JSON.stringify([richHTML('E_N = 0.3'), richHTML('G_+ / G_−'), richHTML('T_{eff,x}'), richHTML('num_traps'),
  richHTML('θ_hom'), unicodeSubscripts('f_s = 1 MHz'), unicodeSubscripts('g_y')]));
""", encoding='utf-8')
    res = subprocess.run(['node', 'check.js'], cwd=tmp_path, capture_output=True, text=True)
    assert res.returncode == 0, res.stderr
    assert json.loads(res.stdout) == ['E<sub>N</sub> = 0.3', 'G<sub>+</sub> / G<sub>−</sub>', 'T<sub>eff,x</sub>', 'num_traps',
                                      'θ<sub>hom</sub>', 'fₛ = 1 MHz', 'g_y']
    common = _read('shared', 'lab_common.js')
    assert 'installSubscripts();' in common
    for f in ('monitor_screen.js', 'optics_bench.js'):
        assert "enableRichText(" in _read('shared', f)


def test_text_size_menu_has_five_sizes_round_a_larger_standard():
    sizes = _read('shared', 'text_size.js')
    # the standard is the old 'Extra large' (1.35), with two sizes below it and two above
    for row in ("['smaller', 'Smaller', 1.08],", "['small', 'Small', 1.2],", "['standard', 'Standard', 1.35],",
                "['large', 'Large', 1.5],", "['larger', 'Larger', 1.68],"):
        assert row in sizes
    assert "export const DEFAULT_TEXT_SIZE = 'standard';" in sizes
    assert "export const TEXT_SIZE_KEY = 'levisim_web_text_size_v2';" in sizes
    common = _read('shared', 'lab_common.js')
    assert 'consolidateToolbar();\n  installTextSizeMenu();' in common
    assert "id: 'btn-text-size'," in common
    css = _read('shared', 'lab_ui.css')
    assert ':root { --ui-text: 1.35; }' in css
    # no font size is left out of the factor, in the labs' stylesheets and in their pages
    import re
    for text in (css, _read('ux', 'ux.css'), *(_read(lab, 'index.html') for lab in LABS),
                 *(_read(lab, 'app.js') for lab in LABS)):
        assert not re.search(r'font-size:\s*[\d.]+px', text)
        assert not re.search(r'\bfont:\s*(?:\d{3}\s+)?[\d.]+px', text)


@pytest.mark.skipif(NODE is None, reason='needs node')
def test_text_size_is_applied_and_remembered():
    script = f"""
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
    """
    out = subprocess.run([NODE, '--input-type=module', '-e', script], capture_output=True, text=True, timeout=60)
    assert out.returncode == 0, out.stderr
    got = json.loads(out.stdout.strip().splitlines()[-1])
    assert got == {'first': 'standard', 'before': '1.35', 'after': '1.5', 'stored': 'large'}


def test_tool_panels_come_in_two_named_groups():
    loader = _read('ux', 'loader.js')
    assert "{ id: 'guides',  title: 'Guides & missions'," in loader
    assert "{ id: 'explore', title: 'Explore & measure'," in loader
    import re
    groups = dict(re.findall(r"^  (\w+):\s+\{[^\n]*group: '(\w+)'", loader, re.M))
    assert groups == {'tour': 'guides', 'robot': 'guides', 'missions': 'guides',
                      'map': 'explore', 'compare': 'explore', 'listen': 'explore', 'palette': 'explore'}
    assert ".ux-tools-group-title {" in _read('ux', 'ux.css')


def test_robot_next_button_is_legible_in_both_themes():
    css = _read('ux', 'ux.css')
    rule = css.split('.ux-robot-nav .ux-btn.primary {')[1].split('}')[0]
    # tinted over the bubble's own colour (light in the light theme), never the dark active fill
    assert 'background: color-mix(in srgb, var(--robot-accent) 24%, var(--panel-solid' in rule
    assert 'color: var(--text-strong);' in rule


def test_dark_focus_lab_has_the_shared_chrome():
    app = _read('dark_focus_tweezer', 'app.js')
    assert "key: 'dark_focus_tweezer', state, workspace, sceneApp, recomputeAndRender, syncSlidersFromState," in app
    assert 'btn.dataset.preset = key;' in app
    scene = _read('dark_focus_tweezer', 'dark_focus_scene.js')
    assert 'userData.setState' not in scene and 'this.warningSign.userData.setWarning(!trapped' in scene
    assert 'handleScreenClick' not in scene and 'this.monitor.handleClick(hit)' in scene
    assert 'width: 7.28,\n      height: 4.68,' in scene
    refs = _read('shared', 'references.js')
    assert "key: 'Almeida 2023'," in refs and "doi: '10.1103/PhysRevLett.131.163601'," in refs


def _papers():
    """REFERENCES of shared/references.js, read in node"""
    script = f"import({json.dumps((STATIC_DIR / 'shared' / 'references.js').as_uri())}).then(m => " \
             "console.log(JSON.stringify({ kinds: m.KINDS, refs: m.REFERENCES, " \
             "byLab: Object.fromEntries(" + json.dumps(list(LABS)) + ".map(l => [l, m.referencesByKind(l).map(g => [g.kind, g.papers.map(p => p.key)])])) })))"
    out = subprocess.run([NODE, '--input-type=module', '-e', script], capture_output=True, text=True, timeout=60)
    assert out.returncode == 0, out.stderr
    return json.loads(out.stdout)


@pytest.mark.skipif(NODE is None, reason='needs node')
def test_papers_are_sorted_into_kinds_and_each_lab_has_its_own():
    got = _papers()
    kinds = [k['id'] for k in got['kinds']]
    assert kinds == ['experiment', 'proposal', 'foundation']
    assert [k['name'] for k in got['kinds']] == ['Experiments', 'Proposals', 'Foundations']
    for r in got['refs']:
        assert r['kind'] in kinds, r['key']
        assert r['use'] and set(r['labs']) <= set(LABS), r['key']
        # an abstract only for a paper under CC BY (with its licence); our own summary otherwise
        if 'abstract' in r:
            assert r['licence']['name'].startswith('CC BY ') and 'creativecommons.org/licenses/by/' in r['licence']['url'], r['key']
            assert 'NC' not in r['licence']['name']
        else:
            assert r.get('summary'), r['key']
    by_lab = got['byLab']
    # the Paul trap lab is built on a Paul-trap experiment and on the Mathieu theory, not only on gas damping
    def has(lab, kind, keys):
        got_keys = dict((k, v) for k, v in by_lab[lab]).get(kind, [])
        return all(k in got_keys for k in keys)
    assert has('paul_trap', 'experiment', ['Dania 2024', 'Millen 2015', 'Dania 2022'])
    assert has('paul_trap', 'foundation', ['Paul 1990', 'Leibfried 2003', 'Cavalleri 2010'])
    assert has('magnetic_trap', 'experiment', ['Slezak 2018', 'Hsu 2016', 'Houlton 2018', 'Hofer 2023'])
    assert has('magnetic_trap', 'foundation', ['Berry 1997'])
    assert has('dark_focus_tweezer', 'experiment', ['Almeida 2023']) and has('dark_focus_tweezer', 'proposal', ['Melo 2020'])
    assert has('coherent_scattering_cavity', 'experiment', ['Pontin 2023', 'Delić 2019', 'Windey 2019', 'Delić 2020', 'Ranfagni 2021'])
    assert has('coherent_scattering_cavity', 'proposal', ['Iacoponi 2026'])
    assert has('two_tone_entanglement', 'foundation', ['Simon 2000', 'Duan 2000', 'Vidal 2002', 'Einstein 1935'])
    assert has('free_space_tweezer', 'experiment', ['Gosling 2024', 'Gieseler 2012', 'Tebbenjohanns 2021', 'Magrini 2021'])
    for lab in LABS:
        # every lab rests on at least one experiment
        assert by_lab[lab][0][0] == 'experiment', lab


def test_papers_window_opens_from_the_inbox_event_and_the_drawer():
    window = _read('shared', 'papers_window.js')
    assert "export const OPEN_PAPERS_EVENT = 'levisim:open-papers';" in window
    assert 'window.addEventListener(OPEN_PAPERS_EVENT, (ev) => open((ev && ev.detail && ev.detail.key) || \'\'));' in window
    assert "openByDefault: false," in window
    common = _read('shared', 'lab_common.js')
    assert 'installReferences(currentLabKey(), installPapersWindow(currentLabKey()));' in common
    assert "key.addEventListener('click', () => papers.open(r.key));" in common
    assert 'paper-nb-inline' in common
    assert 'papers-nb-filter' in window and 'paper-nb-link' in window and 'paper-nb-gh' in window
    inbox = _read('shared', 'paper_inbox.js')
    assert 'notebookCount' in inbox and 'notebooksFor' in inbox
    css = _read('shared', 'lab_ui.css')
    for kind, zone in (('experiment', 'plots'), ('proposal', 'ux'), ('foundation', 'controls')):
        assert f'.kind-{kind}' in css and f'var(--zone-{zone})' in css.split(f'.kind-{kind}')[1].split('}')[0]


def test_plot_window_settings_button_is_labelled():
    workspace = _read('shared', 'plot_workspace.js')
    assert "btnSettings.innerHTML = `${GEAR_SVG}<span>Settings</span>`;" in workspace
    assert "el('button', 'pw-icon', '⚙')" not in workspace
    assert '.plot-window.settings-open .pw-settings-btn { background: var(--zone-plots);' in _read('shared', 'lab_ui.css')


def test_warning_sign_opens_the_status_window_and_only_the_monitor_screen_is_clickable():
    common = _read('shared', 'lab_common.js')
    status = common.split('export function installStatusWindows(')[1].split('\n}\n')[0]
    assert 'onClick: () => win.show(),' in status
    for lab in LABS:
        scenes = [p for p in (STATIC_DIR / lab).glob('*_scene.js')]
        assert scenes, lab
        text = scenes[0].read_text(encoding='utf-8')
        assert 'object: this.monitor.screenMesh,' in text, lab
        assert 'object: this.monitor.group,' not in text, lab


def test_go_to_menu_lists_every_registered_place():
    common = _read('shared', 'lab_common.js')
    assert 'registeredPlaces(),\n      ),' in common
    assert "registerPlace({ id: 'schematic', label: 'Schematic sticker'" in common
    assert "registerPlace({ id: 'stability-sign'," in common


@pytest.mark.skipif(NODE is None, reason='needs node')
def test_registered_places_are_unique_sorted_and_fly_the_camera():
    script = f"""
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
    console.log(JSON.stringify({{ labels: items.map(i => i.label), sections: items.map(i => i.section), flown }}));
    """
    out = subprocess.run([NODE, '--input-type=module', '-e', script], capture_output=True, text=True, timeout=60)
    assert out.returncode == 0, out.stderr
    got = json.loads(out.stdout.strip().splitlines()[-1])
    assert got['labels'] == ['B2', 'A'] and got['flown'] == ['run b2', 'fly 1,2,3', 'run a']


def test_papers_has_its_own_toolbar_button_and_the_numbers_clear_the_line():
    window = _read('shared', 'papers_window.js')
    assert "toolbarBtn.id = 'btn-papers';" in window
    assert 'drawerBtn.parentNode.insertBefore(toolbarBtn, drawerBtn);' in window
    assert "onToggle: (isOpen) => { if (toolbarBtn) toolbarBtn.classList.toggle('active', isOpen); }," in window
    css = _read('shared', 'lab_ui.css')
    rule = css.split('.papers-list {\n  border-left:')[1].split('}')[0]
    assert 'padding-left: calc(2.1em + 4px);' in rule and 'font-size: calc(11px * var(--ui-text, 1));' in rule


needs_node = pytest.mark.skipif(not harness.available(), reason='node or the three package not available')


@needs_node
@pytest.mark.parametrize('lab', LABS)
def test_warning_sign_has_one_screen_for_state_and_telemetry(lab):
    """The sign's one screen draws the state (STABLE or CAUTION: UNSTABLE, with the reason) and the
    telemetry readouts together, redraws only when either changes, and is lit when stable too"""
    out = harness.run(lab, r"""
    const sign = app.warningSign;
    const rows = [{ k: 'Ω_{x} / 2π', v: '156.3 kHz', tone: '' }, { k: 'Status', v: 'Stable', tone: 'good' },
                  { k: 'T_{eff,x}', v: '1.2 mK', tone: '' }, { k: 'Escape', v: 'yes', tone: 'bad' }];
    globalThis.__TEXTS__ = [];
    out.first = sign.userData.setTelemetry(rows);
    out.stableTexts = globalThis.__TEXTS__.slice();
    out.again = sign.userData.setTelemetry(rows.map(r => ({ ...r })));
    const screen = sign.userData.screen;
    out.stableGlow = screen.material.emissiveIntensity;
    globalThis.__TEXTS__ = [];
    sign.userData.setWarning(true, 'Re λ = +12 /s', 0, 'Lower the drive');
    out.unstableTexts = globalThis.__TEXTS__.slice();
    out.screens = sign.children.filter(c => c.isMesh && c.geometry.type === 'PlaneGeometry').length;
    """)
    assert out['first'] is True and out['again'] is False
    stable = ' '.join(out['stableTexts'])
    assert 'STABLE' in stable and 'TELEMETRY' in stable and '156.3 kHz' in stable and '1.2 mK' in stable
    unstable = ' '.join(out['unstableTexts'])
    assert 'CAUTION: UNSTABLE' in unstable and 'Re λ = +12 /s' in unstable and 'Lower the drive' in unstable and '156.3 kHz' in unstable
    assert out['screens'] == 1 and out['stableGlow'] >= 0.4

def test_plot_windows_resize_from_any_corner_export_and_size_their_text():
    floating = _read('shared', 'float_window.js')
    assert "corners = ['se', 'sw', 'ne', 'nw']" in floating
    css = _read('shared', 'lab_ui.css')
    for c in ('.float-grip-sw {', '.float-grip-ne {', '.float-grip-nw {', '.pw-export-btn {', '.pw-export-menu {'):
        assert c in css
    workspace = _read('shared', 'plot_workspace.js')
    assert 'buttons.append(divider, btnExport, textBox, btnSettings, btnNew, btnClose);' in workspace
    assert "[['png', 'PNG'], ['jpeg', 'JPEG'], ['webp', 'WebP']]" in workspace
    assert 'exportWindow(win, format = ' in workspace and 'a.download = name;' in workspace
    assert 'export const PLOT_TEXT_SCALES = [0.8, 1, 1.2, 1.4, 1.7, 2];' in workspace
    assert "{ textScale: this.plotTextScale() }" in workspace
    assert 'const logicalW = Math.max(820, cssW * 1.35) / Math.max(0.5, textScale);' in _read('shared', 'monitor_screen.js')
