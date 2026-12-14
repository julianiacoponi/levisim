"""Tests of the Robot guide option (levisim/web/static/ux/robot.js, robot_script.js): registered and
off by default, one robot per lab with a script whose controls, presets, plots and views exist in that
lab, whose statements hold on the lab's physics, and a placement check that keeps the robot clear of
the experiment as the bench camera sees it"""

import json
import os
import re
import shutil
import subprocess

import pytest

from levisim.web.server import STATIC_DIR

NODE = shutil.which('node')
NPM = shutil.which('npm')
UX_DIR = STATIC_DIR / 'ux'
LABS = {
    'free_space_tweezer': ('tweezer_physics.js', 'computeTweezerSpectraJS', 'tweezer_scene.js'),
    'coherent_scattering_cavity': ('cavity_physics.js', 'computeCavitySpectraJS', 'cavity_scene.js'),
    'paul_trap': ('paul_physics.js', 'computePaulSpectraJS', 'paul_scene.js'),
    'magnetic_trap': ('magnetic_physics.js', 'computeMagneticSpectraJS', 'magnetic_scene.js'),
    'two_tone_entanglement': ('two_tone_physics.js', 'computeTwoToneStateJS', 'two_tone_scene.js'),
    'dark_focus_tweezer': ('dark_focus_physics.js', 'computeDarkFocusStateJS', 'dark_focus_scene.js'),
}

# The labs' slider handlers (app.js) for the controls that the scripts set
SETTERS = """
const SETTERS = {
  'sl-power': (p, v) => { p.power_mW = v; if ('auto_freq' in p) p.auto_freq = true; },
  'sl-wx': (p, v) => { p.wx0_um = v; }, 'sl-wy': (p, v) => { p.wy0_um = v; },
  'sl-logp': (p, v) => { p.pressure_mbar = 10 ** v; },
  'sl-gfbx': (p, v) => { p.gamma_fbx_kHz = v; }, 'sl-gfby': (p, v) => { p.gamma_fby_kHz = v; },
  'sl-psi': (p, v) => { p.psi_deg = v; }, 'sl-beta': (p, v) => { p.beta = v; },
  'sl-delta': (p, v) => { p.delta_kHz = v; },
  'sl-phi-sw': (p, v) => { p.mode = 'physical'; p.phi_sw_pi = v; },
  'sl-phi2': (p, v) => { p.phi2_deg = v; if (Array.isArray(p.phi_deg_list) && p.phi_deg_list.length > 1) p.phi_deg_list[1] = v; },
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


def _node(script: str, cwd=None):
    res = subprocess.run([NODE, '--input-type=module', '-e', script], capture_output=True, text=True, check=True, cwd=cwd)
    return json.loads(res.stdout)


def _script_summary():
    script = f"""
    import {{ ROBOT_GUIDES }} from {json.dumps(str(UX_DIR / 'robot_script.js'))};
    const out = {{}};
    for (const [lab, g] of Object.entries(ROBOT_GUIDES)) {{
      out[lab] = {{
        robot: g.robot, name: g.name, accent: g.accent, bench: g.bench, spots: g.spots, entrance: g.entrance,
        action: g.action.kind, lines: [g.hello, g.action.line, g.invite, g.farewell, g.tagline],
        steps: g.steps.map(s => ({{ title: s.title, quip: s.quip, tryIt: s.tryIt || '', preset: s.preset || null,
          controls: (s.set || []).map(x => x[0]), plots: s.plots || [], cam: s.cam || null,
          say: typeof s.say === 'function', holds: typeof s.holds === 'function' }})),
      }};
    }}
    console.log(JSON.stringify(out));
    """
    return _node(script)


def test_every_lab_opens_with_only_the_robot_shown():
    loader = _read('ux', 'loader.js')
    assert re.search(r"\brobot:\s+\{ title: 'Robot guide'", loader)
    assert "import('./robot.js')" in loader and 'defaultShown: true' in loader
    assert 'export function attach(lab)' in _read('ux', 'robot.js')
    # no remembered choice: each lab opens with the column open and the robot alone shown
    assert '? { shown: defaultShown(), minimised: false }' in loader
    assert 'localStorage' not in loader
    assert "attached[name].shown()" in loader and "attached[name].setOn(false)" in loader
    # and the controls drawer open (not restored minimised)
    assert 'DRAWER_MINIMISED_KEY' not in _read('shared', 'lab_common.js')
    if NODE is not None:
        shown = _node(f"import {{ defaultShown, UX_OPTIONS }} from {json.dumps(str(UX_DIR / 'loader.js'))};"
                      "console.log(JSON.stringify({ shown: defaultShown(), all: Object.keys(UX_OPTIONS) }));")
        assert shown['shown'] == ['robot'] and len(shown['all']) == 7


@pytest.mark.skipif(NODE is None, reason='node is not installed')
def test_every_lab_has_a_robot_and_a_script_that_fits_its_page():
    content = _script_summary()
    assert sorted(content) == sorted(LABS)
    robots_js = _read('shared', 'lab_robots.js')
    builders = dict(re.findall(r'^  (\w+): (create\w+),$', robots_js, flags=re.M))
    assert len(set(g['robot'] for g in content.values())) == len(LABS)   # one robot each
    robot_js = _read('ux', 'robot.js')
    for lab, g in content.items():
        assert g['robot'] in builders, lab
        assert f"  {lab}: '{g['robot']}'," in robots_js      # LAB_ROBOT_FOR agrees
        assert re.fullmatch(r'#[0-9a-f]{6}', g['accent'])
        # the ways of travelling are in the shelf module, the jobs in the guide
        assert re.search(rf"\b{g['entrance']}: [\d.]+", _read('shared', 'robot_shelf.js').split('export const TRAVEL_S')[1].split('};')[0])
        assert f"{g['action']}:" in robot_js
        assert all(isinstance(t, str) and len(t) > 15 for t in g['lines']), lab
        # the bench camera from which the spots were checked is the lab's own bench bookmark
        scene = _read(lab, LABS[lab][2])
        bench = re.search(r"^  bench:\s+\{ pos: \[([^\]]+)\],\s+target: \[([^\]]+)\] \}", scene, flags=re.M)
        assert [float(v) for v in bench.group(1).split(',')] == pytest.approx(g['bench']['pos'])
        assert [float(v) for v in bench.group(2).split(',')] == pytest.approx(g['bench']['target'])
        assert g['spots'] and all(abs(s['x']) < 8.6 and abs(s['z']) < 5.3 and 0.5 <= s['scale'] <= 1.6 for s in g['spots'])
        # controls, presets, plots and views named by the steps exist in the lab
        page = _read(lab, 'index.html')
        app = _read(lab, 'app.js')
        controls = set(re.findall(r'<input[^>]*\bid="([^"]+)"', page))
        presets = set(re.findall(r"^  (\w+): \{$", app[app.index('const PRESETS'):app.index('const PLOT_CATALOG')], flags=re.M))
        plots = set(re.findall(r"\{ id: '(\w+)'", app[app.index('const PLOT_CATALOG'):app.index('const DEFAULT_TABS')]))
        cams = set(re.findall(r'data-cam="([^"]+)"', page))
        assert 6 <= len(g['steps']) <= 9, lab
        assert g['steps'][0]['preset'] is not None, lab
        assert 'bench' in cams
        for step in g['steps']:
            assert step['preset'] is None or step['preset'] in presets, (lab, step)
            assert set(step['controls']) <= controls and set(step['plots']) <= plots, (lab, step)
            assert step['cam'] is None or step['cam'] in cams, (lab, step)
            assert step['say'] and len(step['title']) > 3 and len(step['quip']) > 20, (lab, step)
            for text in (step['title'], step['quip'], step['tryIt']):
                assert 'PRR' not in text


@pytest.mark.skipif(NODE is None, reason='node is not installed')
@pytest.mark.parametrize('lab', sorted(LABS))
def test_robot_steps_hold_on_the_lab_physics(lab):
    """Each step is evaluated at its setting (the last preset, then its controls); what its text takes
    for granted holds, and the text has its numbers"""
    module, function, _ = LABS[lab]
    script = f"""
    import fs from 'fs';
    import * as phys from {json.dumps(str(STATIC_DIR / lab / module))};
    import {{ ROBOT_GUIDES }} from {json.dumps(str(UX_DIR / 'robot_script.js'))};
    import {{ richHTML }} from {json.dumps(str(STATIC_DIR / 'shared' / 'rich_text.js'))};
    {SETTERS}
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
    const g = ROBOT_GUIDES[{json.dumps(lab)}];
    out.push({{ title: 'lines', holds: true, text: '0', underscores: [g.hello, g.action.line, g.invite, g.farewell, g.tagline].map(richHTML).join(' ').includes('_') }});
    console.log(JSON.stringify(out));
    """
    for step in _node(script):
        assert step['holds'], (lab, step['title'], step['text'])
        assert not step['underscores'], (lab, step['title'])     # every subscript is shown as one
        assert 'NaN' not in step['text'] and 'undefined' not in step['text'] and 'PRR' not in step['text'], step
        assert re.search(r'\d', step['text']) or step['title'] == 'What the detector sees', step


def test_speech_bubble_style_is_theme_aware():
    css = _read('ux', 'ux.css')
    for rule in ('.ux-robot-bubble {', '.ux-robot-bubble.open { display: block;', '--robot-accent',
                 '.ux-robot-bubble[data-tail="right"]::before', '.ux-robot-bubble[data-tail="left"]::before',
                 'body.theme-light .ux-robot-bubble'):
        assert rule in css, rule
    robot = _read('ux', 'robot.js')
    # the arrow keys are taken only while the bubble is open, ahead of the tour's own handler
    assert "if (!state.open || !state.robot) return;" in robot and '}, true);' in robot
    assert 'richHTML(text)' in robot          # real subscripts in the bubble


@pytest.fixture(scope='module')
def placement_dir(tmp_path_factory):
    if NODE is None:
        pytest.skip('node is not installed')
    work = tmp_path_factory.mktemp('robot_guide')
    (work / 'package.json').write_text('{"type": "module"}', encoding='utf-8')
    # the lab scenes and everything they import, without the images
    shutil.copytree(STATIC_DIR, work, dirs_exist_ok=True,
                    ignore=shutil.ignore_patterns('*.png', '*.webp', '*.jpg', '*.svg', '*.ico', 'landing', 'brand'))
    existing = os.environ.get('LEVISIM_THREE_NODE_MODULES')
    three_dir = os.environ.get('LEVISIM_THREE_DIR')   # the three package itself, as for the offline server
    if existing and os.path.isdir(os.path.join(existing, 'three')):
        os.symlink(existing, work / 'node_modules')
    elif three_dir and os.path.isfile(os.path.join(three_dir, 'package.json')):
        (work / 'node_modules').mkdir()
        os.symlink(three_dir, work / 'node_modules' / 'three')
    else:
        if NPM is None:
            pytest.skip('npm is not installed, so three cannot be fetched')
        env = dict(os.environ, npm_config_cache=str(work / '.npm-cache'))
        res = subprocess.run([NPM, 'install', '--no-save', '--no-audit', '--no-fund', 'three@0.187.0'],
                             cwd=work, capture_output=True, text=True, env=env, timeout=300)
        if res.returncode != 0:
            pytest.skip(f'three could not be installed with npm: {res.stderr.strip()[-200:]}')
    return work


def test_placement_keeps_the_robot_clear_of_the_experiment(placement_dir):
    """On a table with a chamber in the middle: a spot on the chamber is in its way, a spot between
    the bench camera and the chamber hides it, and a spot to the side is clear"""
    script = """
    import * as THREE from 'three';
    import { benchLayout, checkSpot, chooseSpot } from './ux/robot.js';
    import { LAB_ROBOTS } from './shared/lab_robots.js';
    const scene = new THREE.Scene();
    const table = new THREE.Mesh(new THREE.BoxGeometry(17.2, 0.56, 10.6), new THREE.MeshStandardMaterial());
    table.position.y = -0.28;
    scene.add(table);
    const chamber = new THREE.Mesh(new THREE.BoxGeometry(1.2, 1.0, 2), new THREE.MeshStandardMaterial());
    chamber.position.set(0, 0.5, 0);
    scene.add(chamber);
    const sceneApp = { scene, chamber };
    const bench = { pos: [0.69, 9.94, 22.4], target: [0.40, 1.75, -0.80] };
    const layout = benchLayout(sceneApp);
    const robot = LAB_ROBOTS.goggleBot();
    const onIt = checkSpot(robot, { x: 0.5, z: 0.5, yaw: 0, scale: 1 }, layout, bench);
    const inFront = checkSpot(robot, { x: 0.2, z: 2.2, yaw: 0, scale: 1 }, layout, bench);
    const aside = checkSpot(robot, { x: -5, z: -2, yaw: 0.5, scale: 1 }, layout, bench);
    const chosen = chooseSpot(robot, [{ x: 0.5, z: 0.5, yaw: 0, scale: 1 }, { x: -5, z: -2, yaw: 0.5, scale: 1 }], layout, bench);
    console.log(JSON.stringify({ found: Boolean(layout.table), n: layout.obstacles.length, key: layout.obstacles[0].key,
      onIt, inFront, aside, chosenX: chosen.spot.x }));
    """
    res = _node(script, cwd=placement_dir)
    assert res['found'] and res['n'] == 1 and res['key']
    assert not res['onIt']['ok'] and 'in the way of chamber' in res['onIt']['reason']
    assert not res['inFront']['ok'] and 'hides chamber' in res['inFront']['reason']
    assert res['aside']['ok'] and res['aside']['hidden'] == 0
    assert res['chosenX'] == -5


# A DOM just big enough for the lab scenes' builders: canvases whose 2D context ignores drawing
SCENE_STUB = """
const ctx = new Proxy({}, {
  get(target, key) {
    if (key in target) return target[key];
    if (key === 'measureText') return () => ({ width: 10 });
    if (key === 'getImageData' || key === 'createImageData') {
      return (a, b, w, h) => { const W = w ?? a, H = h ?? b; return { width: W, height: H, data: new Uint8ClampedArray(Math.max(1, W * H * 4)) }; };
    }
    if (key === 'createLinearGradient' || key === 'createRadialGradient' || key === 'createPattern') return () => ({ addColorStop() {} });
    return () => {};
  },
  set(target, key, value) { target[key] = value; return true; },
});
const canvas = () => ({ width: 4, height: 4, style: {}, getContext: () => ctx, addEventListener() {}, removeEventListener() {} });
globalThis.document = { createElement: (tag) => (String(tag).toLowerCase() === 'canvas' ? canvas() : { style: {}, appendChild() {}, addEventListener() {} }) };
globalThis.window = { devicePixelRatio: 1, addEventListener() {}, removeEventListener() {} };
globalThis.requestAnimationFrame = () => 0;
"""


def test_each_robot_has_a_clear_spot_on_its_lab_bench(placement_dir):
    """Each lab's own bench, built from its scene module, leaves the robot's first spot clear: nothing
    in its footprint, no scene handle hidden from the bench camera, and the robot itself in view"""
    files = {lab: entry[2] for lab, entry in LABS.items()}
    script = SCENE_STUB + f"""
    const THREE = await import('three');
    const {{ createOpticsMaterials }} = await import('./shared/optics_materials.js');
    const {{ benchLayout, checkSpot }} = await import('./ux/robot.js');
    const {{ ROBOT_GUIDES }} = await import('./ux/robot_script.js');
    const {{ LAB_ROBOTS }} = await import('./shared/lab_robots.js');
    const files = {json.dumps(files)};
    const out = {{}};
    for (const [lab, file] of Object.entries(files)) {{
      const mod = await import(`./${{lab}}/${{file}}`);
      const cls = Object.values(mod).find(v => typeof v === 'function' && v.prototype && v.prototype._animate);
      const s = Object.create(cls.prototype);
      Object.assign(s, {{ scene: new THREE.Scene(), camera: new THREE.PerspectiveCamera(34, 16 / 9, 0.1, 100),
        mats: createOpticsMaterials(3.8, 2.4), renderer: {{ capabilities: {{ getMaxAnisotropy: () => 8 }}, domElement: {{}} }},
        callbacks: {{}}, beams: [], probeBeams: [], container: {{ clientWidth: 1600, clientHeight: 900 }} }});
      const methods = Object.getOwnPropertyNames(cls.prototype).filter(n => n.startsWith('_build'));
      const order = ['_buildLights', ...methods.filter(m => m !== '_buildLights' && m !== '_buildBenchEquipment'), '_buildBenchEquipment'];
      for (const m of order) if (methods.includes(m)) s[m]();
      const bench = Object.entries(mod).find(([k]) => k.endsWith('_BOOKMARKS'))[1].bench;
      const g = ROBOT_GUIDES[lab];
      const layout = benchLayout(s);
      const report = checkSpot(LAB_ROBOTS[g.robot](), g.spots[0], layout, g.bench);
      out[lab] = {{ ...report, keys: layout.obstacles.filter(o => o.key).length, benchMatches: JSON.stringify(bench) === JSON.stringify(g.bench) }};
    }}
    console.log(JSON.stringify(out));
    """
    res = subprocess.run([NODE, '--input-type=module', '-e', script], capture_output=True, text=True, cwd=placement_dir)
    assert res.returncode == 0, res.stderr[-2000:]
    out = json.loads(res.stdout.strip().splitlines()[-1])
    assert sorted(out) == sorted(LABS)
    for lab, report in out.items():
        assert report['ok'], (lab, report['reason'])
        # ok means no scene handle is hidden at all; a few points of unnamed objects (at most 12) may be
        assert report['hidden'] <= 12 and report['visible'] >= 0.7 and report['keys'] >= 5, (lab, report)
        assert report['benchMatches'], lab



# ---------------------------------------------------------------------------------------------
# The robot shelf (shared/robot_shelf.js) and the journeys to and from it
# ---------------------------------------------------------------------------------------------

def test_shelf_is_built_in_every_lab_whatever_the_guide_shows():
    """robot.js puts the shelf in the scene as soon as it is attached, which the loader does in every
    lab even when the Robot guide is hidden; the labs' own code never builds it"""
    robot = _read('ux', 'robot.js')
    body = robot.split('export function attach(lab) {')[1]
    head = body.split('function setStatus()')[0]
    assert 'shelf = createRobotShelf(sceneApp.mats || {});' in head and 'sceneApp.scene.add(shelf);' in head
    assert "robot:    { title: 'Robot guide'" in _read('ux', 'loader.js')
    for path in list(STATIC_DIR.glob('*/app.js')) + list(STATIC_DIR.glob('*/*_scene.js')):
        assert 'robot_shelf.js' not in path.read_text(encoding='utf-8'), path
    # the titles of the shelf's menu are those of the labs menu
    common = _read('shared', 'lab_common.js')
    shelf = _read('shared', 'robot_shelf.js')
    for lab, title in re.findall(r"^  \['(\w+)', '([^']+)',", common, flags=re.M):
        assert f"  {lab}: '{title}'," in shelf, lab


def test_shelf_holds_the_six_robots_at_a_stated_cost(placement_dir):
    script = """
    import * as THREE from 'three';
    import { createRobotShelf, SHELF, SHELF_SLOTS, ROBOT_NAMES } from './shared/robot_shelf.js';
    import { LAB_ROBOT_FOR } from './shared/lab_robots.js';
    const shelf = createRobotShelf();
    const out = { triangles: shelf.userData.triangles, drawCalls: shelf.userData.drawCalls, slots: {} };
    shelf.updateMatrixWorld(true);
    for (const [lab, slot] of Object.entries(shelf.userData.slots)) {
      const local = new THREE.Box3().setFromObject(slot.robot);
      out.slots[lab] = { key: slot.key, expected: LAB_ROBOT_FOR[lab], docked: slot.docked, scale: slot.scale,
        height: local.max.y - local.min.y, name: ROBOT_NAMES[slot.key], baked: slot.baked, ticks: typeof slot.robot.userData.tick === 'function' };
    }
    for (let t = 0; t < 3; t += 0.5) shelf.userData.tick(t);
    out.slotHeight = SHELF.slotHeight;
    out.tiers = Object.values(SHELF_SLOTS).map(([tier, side]) => `${tier}${side}`).sort();
    console.log(JSON.stringify(out));
    """
    res = _node(script, cwd=placement_dir)
    assert sorted(res['slots']) == sorted(LABS)
    assert len(set(res['tiers'])) == 6          # one place each
    for lab, slot in res['slots'].items():
        assert slot['key'] == slot['expected'] and slot['docked'] and slot['ticks'] and slot['name'], (lab, slot)
        assert 0.4 < slot['scale'] <= 1.0 and slot['height'] <= res['slotHeight'] + 1e-6, (lab, slot)
        assert slot['baked']['after'] < slot['baked']['before'], (lab, slot['baked'])
    # bigger than the first shelf (robots at most 0.6 of their size, 0.33 to 0.6), most of them near
    # full size; the narrow ones are held back by the slot height, the wide ones by its width
    scales = sorted(slot['scale'] for slot in res['slots'].values())
    assert scales[0] > 0.4 and scales[2] > 0.9, scales
    # the cost of the dock with its robots, in every lab: about 31k triangles in about 310 meshes
    # (the rotor rigs are kept apart, as they move; they are hidden while the robots stand on the dock;
    # the parts that move in the character select's shows, Ali's faces, Quentin's arms and the twins'
    # top half, are kept apart too; Quentin's cables are redrawn as his hands move, and his jacks spark)
    assert res['triangles'] < 33700 and res['drawCalls'] < 330, res


def test_shelf_stands_clear_on_the_right_and_every_robot_on_it_is_seen(placement_dir):
    """In every lab, with the room: the hangar is on the right-hand side, in the laser-enclosure frame,
    clear of the table, the rest of the room's furniture and what must stay in view; from the lab's
    opening overview (free view 1.4 or 1.8 wide) the head and middle of every robot on it are in the
    view and in plain sight, and from the bench camera the hangar hides nothing of the experiment"""
    files = {lab: entry[2] for lab, entry in LABS.items()}
    script = SCENE_STUB + f"""
    const THREE = await import('three');
    const {{ createOpticsMaterials, buildDarkroomBackdrop }} = await import('./shared/optics_materials.js');
    const {{ ROOM_KEEP_CLEAR }} = await import('./shared/lab_room.js');
    const {{ benchLayout }} = await import('./ux/robot.js');
    const {{ createRobotShelf, dockView, OVERVIEW_CAMERA }} = await import('./shared/robot_shelf.js');
    const files = {json.dumps(files)};
    const finite = (o) => {{ const b = new THREE.Box3().setFromObject(o); return Number.isFinite(b.min.x) && Number.isFinite(b.max.y); }};
    const out = {{}};
    for (const [lab, file] of Object.entries(files)) {{
      const mod = await import(`./${{lab}}/${{file}}`);
      const cls = Object.values(mod).find(v => typeof v === 'function' && v.prototype && v.prototype._animate);
      const s = Object.create(cls.prototype);
      Object.assign(s, {{ scene: new THREE.Scene(), camera: new THREE.PerspectiveCamera(34, 16 / 9, 0.1, 100),
        mats: createOpticsMaterials(3.8, 2.4), renderer: {{ capabilities: {{ getMaxAnisotropy: () => 8 }}, domElement: {{}} }},
        callbacks: {{}}, beams: [], probeBeams: [], container: {{ clientWidth: 1600, clientHeight: 900 }} }});
      const methods = Object.getOwnPropertyNames(cls.prototype).filter(n => n.startsWith('_build'));
      const order = ['_buildLights', ...methods.filter(m => m !== '_buildLights' && m !== '_buildBenchEquipment'), '_buildBenchEquipment'];
      for (const m of order) if (methods.includes(m)) s[m]();
      const backdrop = buildDarkroomBackdrop(s.scene);
      const layout = benchLayout(s);
      const shelf = createRobotShelf(s.mats);
      s.scene.add(shelf);
      s.scene.updateMatrixWorld(true);
      const bench = Object.entries(mod).find(([k]) => k.endsWith('_BOOKMARKS'))[1].bench;
      const camPos = new THREE.Vector3(...bench.pos);
      const box = new THREE.Box3().setFromObject(shelf);
      const items = (backdrop.userData.surroundings || backdrop.children.find(c => c.userData.items) || {{ userData: {{ items: [] }} }}).userData.items;
      const overlaps = items.filter(it => !/enclosure frame/.test(it.name) && box.intersectsBox(new THREE.Box3(new THREE.Vector3(...it.min), new THREE.Vector3(...it.max)))).map(it => it.name);
      const exp = ROOM_KEEP_CLEAR.experiment;
      const inExperiment = box.intersectsBox(new THREE.Box3(new THREE.Vector3(...exp.min), new THREE.Vector3(...exp.max)));
      const shelfMeshes = new Set(); shelf.traverse(o => {{ if (o.isMesh) shelfMeshes.add(o); }});
      const others = []; s.scene.traverse(o => {{ if (o.isMesh && o.visible && !shelfMeshes.has(o) && finite(o)) others.push(o); }});
      const rc = new THREE.Raycaster();
      const overview = new THREE.Vector3(...OVERVIEW_CAMERA.pos);
      const cams = [1.4, 1.8].map(a => {{ const c = new THREE.PerspectiveCamera(34, a, 0.1, 100); c.position.copy(overview); c.lookAt(...OVERVIEW_CAMERA.target); c.updateMatrixWorld(); c.updateProjectionMatrix(); return c; }});
      const robots = {{}};
      for (const [slotLab, slot] of Object.entries(shelf.userData.slots)) {{
        const b = new THREE.Box3().setFromObject(slot.robot);
        const pts = [b.getCenter(new THREE.Vector3()), new THREE.Vector3((b.min.x + b.max.x) / 2, b.min.y + 0.85 * (b.max.y - b.min.y), (b.min.z + b.max.z) / 2)];
        let inView = true, clear = true, fromDock = true;
        const dockCam = new THREE.Vector3(...dockView().pos);
        for (const p of pts) {{
          rc.set(dockCam, p.clone().sub(dockCam).normalize()); rc.far = p.distanceTo(dockCam) - 0.05;
          if (rc.intersectObjects(others, false).length) fromDock = false;
          for (const c of cams) {{ const v = p.clone().project(c); if (Math.abs(v.x) > 0.95 || Math.abs(v.y) > 0.95) inView = false; }}
          rc.set(overview, p.clone().sub(overview).normalize()); rc.far = p.distanceTo(overview) - 0.05;
          if (rc.intersectObjects(others, false).length) clear = false;
        }}
        robots[slotLab] = {{ inView, clear, fromDock }};
      }}
      // what the shelf could hide: the sample points of everything on the table
      let hidden = 0;
      const shelfList = [...shelfMeshes];
      for (const o of layout.obstacles) for (const p of o.pts) {{
        rc.set(camPos, p.clone().sub(camPos).normalize()); rc.far = p.distanceTo(camPos) - 1e-3;
        if (rc.intersectObjects(shelfList, false).length) hidden += 1;
      }}
      out[lab] = {{ min: box.min.toArray(), max: box.max.toArray(), table: [layout.table.min.toArray(), layout.table.max.toArray()],
        overlaps, inExperiment, robots, hidden, items: items.length, obstacles: layout.obstacles.length }};
    }}
    console.log(JSON.stringify(out));
    """
    res = subprocess.run([NODE, '--input-type=module', '-e', script], capture_output=True, text=True, cwd=placement_dir)
    assert res.returncode == 0, res.stderr[-2000:]
    out = json.loads(res.stdout.strip().splitlines()[-1])
    assert sorted(out) == sorted(LABS)
    for lab, r in out.items():
        (x0, y0, z0), (x1, y1, z1) = r['min'], r['max']
        (tx0, _, tz0), (tx1, _, tz1) = r['table']
        assert x0 > 0, (lab, 'the shelf belongs on the right-hand side of the room')
        assert x0 > tx1 - 2 and z1 < tz0 - 2, (lab, 'clear of the table')   # behind it and to its right
        assert not r['overlaps'] and not r['inExperiment'], (lab, r['overlaps'])
        assert r['hidden'] == 0, (lab, r['hidden'])
        assert r['items'] >= 8 and r['obstacles'] >= 50 and len(r['robots']) == 6, (lab, r['items'], r['obstacles'])
        for slot_lab, seen in r['robots'].items():
            assert seen['inView'] and seen['clear'], (lab, slot_lab, seen)
            assert seen['fromDock'], (lab, slot_lab, 'seen from the camera of the character select')


def _shelf_logic(script_body, cwd):
    script = """
    import { travelPose, TRAVEL_S, shelfMenu, LAB_TITLES, ROBOT_NAMES } from './shared/robot_shelf.js';
    import { OpeningSequence } from './ux/robot.js';
    import { ROBOT_GUIDES } from './ux/robot_script.js';
    """ + script_body
    return _node(script, cwd=cwd)


def test_each_robot_travels_in_its_own_way(placement_dir):
    """Every journey starts where the robot is and ends at its place, flown on drone rotors that
    unfold on take-off and fold away on landing; on the way Freida is also under a canopy, Ali hangs
    from crane cables, Quentin jiggles with micromotion, Magnus walks his cable, Anti & Stokes
    vanish through a tunnel and reappear, and Nyx flaps"""
    res = _shelf_logic("""
    const from = { pos: [8.6, 3.0, -9.0], yaw: -0.33, scale: 0.5 };
    const to = { pos: [-5, 0, -3], yaw: 0.7, scale: 1 };
    const out = {};
    for (const [lab, g] of Object.entries(ROBOT_GUIDES)) {
      const kind = g.entrance;
      const samples = Array.from({ length: 41 }, (_, i) => travelPose(kind, from, to, i / 40));
      const start = travelPose(kind, from, to, 0), end = travelPose(kind, from, to, 1);
      const dist = (a, b) => Math.hypot(...a.map((v, i) => v - b[i]));
      out[lab] = { kind, seconds: TRAVEL_S[kind],
        startOk: dist(start.pos, from.pos) < 1e-6 && Math.abs(start.scale - from.scale) < 1e-6,
        endOk: dist(end.pos, to.pos) < 1e-6 && Math.abs(end.scale - to.scale) < 1e-6 && Math.abs(Math.sin(end.yaw - to.yaw)) < 1e-6,
        maxY: Math.max(...samples.map(p => p.pos[1])), minScale: Math.min(...samples.map(p => p.scale)),
        canopy: samples.some(p => p.canopy > 0), canopyBeforeApex: samples.slice(0, 14).some(p => p.canopy > 0),
        cables: samples.slice(1, 40).every(p => p.cables), cable: samples.slice(1, 40).every(p => p.cable),
        jiggle: samples.slice(4, 37).every(p => p.jiggle > 0), walk: samples.slice(1, 40).every(p => p.walk), flap: samples.slice(1, 30).every(p => p.flap > 0.9),
        rotors: samples.map(p => p.rotors),
        lev: samples.slice(2, 39).every(p => p.lev > 0.9),
        onlyEnds: samples.every(p => dist(p.pos, from.pos) < 1e-9 || dist(p.pos, to.pos) < 1e-9),
        spook: samples.some(p => p.spook > 0.5),
        flapStart: samples.slice(1, 11).every(p => p.flap > 0.9), spreadMid: samples.slice(13, 24).every(p => p.spread > 0.9),
        dive: samples.slice(26, 36).some(p => p.pitch > 0.3), flare: samples.slice(37, 40).some(p => p.pitch < -0.1) };
    }
    console.log(JSON.stringify(out));
    """, placement_dir)
    expected = {'free_space_tweezer': 'parachute', 'coherent_scattering_cavity': 'crane', 'paul_trap': 'jiggle',
                'magnetic_trap': 'maglev', 'two_tone_entanglement': 'apparate', 'dark_focus_tweezer': 'swoop'}
    for lab, r in res.items():
        assert r['kind'] == expected[lab] and r['startOk'] and r['endOk'] and 1.5 <= r['seconds'] <= 6, (lab, r)
    assert res['free_space_tweezer']['canopy'] and not res['free_space_tweezer']['canopyBeforeApex']
    assert res['free_space_tweezer']['maxY'] > 6.9
    assert res['coherent_scattering_cavity']['cables'] and abs(res['coherent_scattering_cavity']['maxY'] - 6.5) < 1e-9
    assert res['paul_trap']['jiggle'] and res['paul_trap']['maxY'] > 3
    for lab, r in res.items():
        rotors = r['rotors']   # 41 samples over the journey
        if r['kind'] in ('maglev', 'swoop', 'apparate'):
            assert all(u == 0 for u in rotors), (lab, 'no rotors: field lines, wings or a quantum jump')
            continue
        assert rotors[0] == 0 and rotors[-1] == 0, (lab, 'rotors folded at both ends')
        assert all(abs(u - 1) < 1e-9 for u in rotors[16:25]), (lab, 'rotors out and spinning in flight')
        if r['kind'] != 'crane':   # Ali's cables do the lifting and lowering: his rotors open only up high
            assert all(abs(u - 1) < 1e-9 for u in rotors[6:32]), (lab, 'rotors out for most of the way')
        assert all(0 <= u <= 1 for u in rotors), lab
        assert all(rotors[i + 1] >= rotors[i] - 1e-12 for i in range(20)), (lab, 'unfold on take-off')
        assert all(rotors[i + 1] <= rotors[i] + 1e-12 for i in range(20, 40)), (lab, 'fold on landing')
    robot = _read('ux', 'robot.js')
    assert 'rs.rotors = pose.rotors;' in robot and robot.count('rs.rotors = 0;') >= 2   # in flight; landed and docked
    assert 'travelPose(tr.kind, tr.from, tr.to, u, tr.route)' in robot   # along the planned route
    m = res['magnetic_trap']
    assert m['lev'] and m['maxY'] > 1.5 and not m['walk']
    a = res['two_tone_entanglement']
    assert a['minScale'] < 0.01 and a['onlyEnds'] and a['spook']
    n = res['dark_focus_tweezer']
    assert n['maxY'] > 2 and n['flapStart'] and n['spreadMid'] and n['dive'] and n['flare']


def test_opening_lines_move_only_when_the_visitor_says_so(placement_dir):
    """The opening lines (hello, job, invitation) never move on by themselves: → steps on, ← back,
    and nothing else changes the line on show; robot.js keeps no timer on the text"""
    res = _shelf_logic("""
    const lines = [{ key: 'hello', text: 'Hello there.' }, { key: 'job', text: 'Doing my job.' }, { key: 'invite', text: 'Shall I show you?' }];
    const s = new OpeningSequence(lines);
    const log = [['start', s.start()]];
    log.push(['back at the start', s.back()]);
    log.push(['forward', s.forward()]);
    log.push(['forward', s.forward()]);
    log.push(['forward at the end', s.forward()]);
    log.push(['back', s.back()]);
    log.push(['show the job again', s.show(1)]);
    console.log(JSON.stringify({ log, update: typeof s.update }));
    """, placement_dir)
    assert res['update'] == 'undefined'          # no clock-driven update any more
    assert [k for _, k in res['log']] == ['hello', 'hello', 'job', 'invite', 'invite', 'job', 'job']
    robot = _read('ux', 'robot.js')
    assert 'readingSeconds' not in robot and 'setTimeout(' not in robot and 'opening.update' not in robot
    assert "if (state.mode === 'hello' || state.mode === 'job') openingForward();" in robot
    assert "if (OPENING_MODES.includes(state.mode)) openingBack();" in robot
    assert "else if (ev.key === 'ArrowLeft' && back.style.display !== 'none' && !back.disabled) back.click();" in robot


def test_shelf_menu_offers_a_visit_or_a_call(placement_dir):
    res = _shelf_logic("""
    const out = {};
    for (const here of Object.keys(LAB_TITLES)) for (const lab of Object.keys(LAB_TITLES)) out[`${here}>${lab}`] = shelfMenu(here, lab);
    console.log(JSON.stringify({ out, names: ROBOT_NAMES, guides: Object.fromEntries(Object.entries(ROBOT_GUIDES).map(([k, g]) => [k, g.name])) }));
    """, placement_dir)
    for pair, items in res['out'].items():
        here, lab = pair.split('>')
        name = res['guides'][lab]
        if here == lab:
            assert items == [{'kind': 'call', 'label': f'Call {name}'}], pair
        else:
            visit, stay = items
            assert visit['kind'] == 'visit' and name in visit['label'] and visit['label'].startswith('Visit ')
            assert visit['href'] == f'../{lab}/?ux=robot' and (STATIC_DIR / lab / 'index.html').exists()
            assert stay == {'kind': 'stay', 'label': 'Stay here'}
    robot = _read('ux', 'robot.js')
    # a click on the dock goes through the scene's own hover and click handling where there is one
    assert 'diegetic.register(config)' in robot and 'highlightRing: slot.ring' in robot
    assert 'object: frameObj,' in robot and "title: 'levibots'," in robot
    assert "document.querySelector('.ux-tool[data-option=\"robot\"]')" in robot


# ---------------------------------------------------------------------------------------------
# Round three: new names, a bigger levibots dock and its character select
# ---------------------------------------------------------------------------------------------

OLD_NAMES = ('Alfie', 'Kinny', 'Ellen', 'Iris', 'dewarBot', 'createDewarBot')
NEW_NAMES = {'free_space_tweezer': 'Freida', 'coherent_scattering_cavity': 'Ali', 'paul_trap': 'Quentin',
             'magnetic_trap': 'Magnus', 'two_tone_entanglement': 'Anti & Stokes', 'dark_focus_tweezer': 'Nyx'}


def test_robots_go_by_their_new_names_everywhere():
    """No page, script or style of the web labs, nor any test but this one, still uses the old names"""
    paths = [p for p in STATIC_DIR.rglob('*') if p.is_file() and p.suffix in ('.js', '.html', '.css', '.md', '.json')
             and 'node_modules' not in p.parts]
    paths += [p for p in (STATIC_DIR.parents[2] / 'tests').glob('*.py') if p.name != 'test_web_robot_guides.py']
    for path in paths:
        text = path.read_text(encoding='utf-8', errors='ignore')
        for name in OLD_NAMES:
            assert not re.search(rf'\b{name}\b', text), (path.name, name)
    content = _script_summary()
    assert {lab: g['name'] for lab, g in content.items()} == NEW_NAMES
    shelf = _read('shared', 'robot_shelf.js')
    for name in NEW_NAMES.values():
        assert f"'{name}'" in shelf, name
    script = _read('ux', 'robot_script.js')
    # Freida is a she, Ali, Quentin and Magnus are he
    assert 'Free-space Freida' in script and 'Ali for short, alignment for long' in script


def test_robots_stand_bigger_on_their_benches():
    """The first spot of every robot is at least as big as before; all but Ali (whose gantry spans
    most of the crowded cavity bench) are bigger, and Freida, who stands on the right of her table at
    0.84 of her size (the front of the table, where she stood at 0.7, is her fallback)"""
    before = {'free_space_tweezer': 1, 'coherent_scattering_cavity': 0.5, 'paul_trap': 1, 'magnetic_trap': 0.85,
              'two_tone_entanglement': 1, 'dark_focus_tweezer': 1}
    content = _script_summary()
    for lab, g in content.items():
        if lab == 'free_space_tweezer':
            # a size up on the right of the table, with the front of the table (0.7) as the fallbacks
            assert g['spots'][0]['scale'] >= 0.84 and all(sp['z'] > 3.5 for sp in g['spots'][1:]), g['spots']
            continue
        scale = g['spots'][0]['scale']
        assert scale >= before[lab], lab
        if lab != 'coherent_scattering_cavity':
            assert scale > before[lab], lab


def test_dock_is_labelled_lab_robots_and_frames_a_camera_view(placement_dir):
    res = _node(SCENE_STUB + """
    const THREE = await import('three');
    const { createRobotShelf, SHELF, SIGN_TEXT, dockView } = await import('./shared/robot_shelf.js');
    const shelf = createRobotShelf();
    shelf.updateMatrixWorld(true);
    const frame = shelf.userData.frame;
    const view = dockView();
    const cam = new THREE.PerspectiveCamera(34, 16 / 9, 0.1, 100);
    cam.position.fromArray(view.pos); cam.lookAt(...view.target); cam.updateMatrixWorld(); cam.updateProjectionMatrix();
    const box = new THREE.Box3().setFromObject(shelf);
    const corners = [];
    // from just below the lowest tier (the legs below it may run off the screen) to the top of the sign
    for (const x of [box.min.x, box.max.x]) for (const y of [SHELF.tiers[0] - 0.4, box.max.y]) for (const z of [box.min.z, box.max.z]) corners.push(new THREE.Vector3(x, y, z).project(cam));
    console.log(JSON.stringify({ sign: SIGN_TEXT, frameMeshes: (() => { let n = 0; frame.traverse(o => { if (o.isMesh) n += 1; }); return n; })(),
      inFrame: frame.parent === shelf, width: SHELF.width, top: SHELF.top,
      span: [Math.min(...corners.map(c => c.y)), Math.max(...corners.map(c => c.y))],
      inView: corners.every(c => Math.abs(c.x) < 1 && Math.abs(c.y) < 1), setFlourish: typeof shelf.userData.setFlourish }));
    """, cwd=placement_dir)
    assert res['sign'] == 'levibots'
    assert res['inFrame'] and res['frameMeshes'] >= 3 and res['setFlourish'] == 'function'
    assert res['width'] > 5.5 and res['top'] > 4.35            # a hangar of bays, with bays to spare
    # the whole hangar is in the view of the character select (out of focus behind its turntable), filling most of its height
    assert res['inView'] and res['span'][1] - res['span'][0] > 1.2, {k: res[k] for k in ('span', 'inView')}


FAKE_DOM = r"""
class FakeEl {
  constructor(tag) { this.tagName = String(tag).toUpperCase(); this.children = []; this.parentNode = null; this.listeners = {};
    this.dataset = {}; this.attrs = {}; this._text = ''; this.id = ''; this.type = ''; this.href = '';
    const self = this; this._cls = new Set();
    this.classList = { add: (...c) => c.forEach(x => self._cls.add(x)), remove: (...c) => c.forEach(x => self._cls.delete(x)),
      contains: (c) => self._cls.has(c), toggle: (c, f) => { const on = f === undefined ? !self._cls.has(c) : f; if (on) self._cls.add(c); else self._cls.delete(c); return on; } };
    this.style = { setProperty(k, v) { this[k] = v; } }; }
  get className() { return [...this._cls].join(' '); }
  set className(v) { this._cls = new Set(String(v).split(/\s+/).filter(Boolean)); }
  get textContent() { return this._text + this.children.map(c => c.textContent).join(''); }
  set textContent(v) { this._text = String(v); this.children.forEach(c => { c.parentNode = null; }); this.children = []; }
  set innerHTML(v) { this.textContent = String(v).replace(/<[^>]*>/g, ''); }
  get innerHTML() { return this.textContent; }
  appendChild(n) { if (n.parentNode) n.parentNode.removeChild(n); n.parentNode = this; this.children.push(n); return n; }
  append(...ns) { ns.forEach(n => this.appendChild(typeof n === 'string' ? Object.assign(new FakeEl('#text'), { _text: n }) : n)); }
  removeChild(n) { this.children = this.children.filter(c => c !== n); n.parentNode = null; return n; }
  contains(n) { while (n) { if (n === this) return true; n = n.parentNode; } return false; }
  setAttribute(k, v) { this.attrs[k] = String(v); } getAttribute(k) { return this.attrs[k] ?? null; }
  addEventListener(t, f) { (this.listeners[t] = this.listeners[t] || []).push(f); } removeEventListener() {}
  dispatch(t, ev = {}) { for (const f of this.listeners[t] || []) f(ev); }
  click() { this.dispatch('click', { target: this }); } focus() {}
  get offsetWidth() { return 200; } get offsetHeight() { return 100; }
  getBoundingClientRect() { return { left: 0, top: 0, right: 1440, bottom: 900, width: 1440, height: 900 }; }
  querySelector() { return null; } querySelectorAll() { return []; }
  all() { return [this, ...this.children.flatMap(c => c.all())]; }
}
const camClicks = [];
const body = new FakeEl('body');
const benchBtn = new FakeEl('button'); benchBtn.dataset.cam = 'bench'; benchBtn.click = () => camClicks.push('bench');
globalThis.document = { body, createElement: (t) => new FakeEl(t),
  getElementById: (id) => body.all().find(n => n.id === id) || null,
  querySelector: (sel) => (sel === '[data-cam="bench"]' ? benchBtn : null), querySelectorAll: () => [], addEventListener() {} };
const winListeners = {};
const assigned = [];
globalThis.window = globalThis;
Object.assign(globalThis, { innerWidth: 1440, innerHeight: 900, devicePixelRatio: 1,
  addEventListener: (t, f) => { (winListeners[t] = winListeners[t] || []).push(f); }, removeEventListener() {},
  dispatchEvent: (ev) => { for (const f of winListeners[ev.type] || []) { f(ev); if (ev._stopped) break; } return true; },
  requestAnimationFrame: () => 0 });
Object.defineProperty(globalThis, 'location', { value: { pathname: '/paul_trap/', search: '', assign: (h) => assigned.push(h) }, configurable: true });
const key = (k) => { const ev = { type: 'keydown', key: k, target: body, preventDefault() {}, stopPropagation() { ev._stopped = true; } }; window.dispatchEvent(ev); };
"""


def test_dock_character_select_moves_and_goes_where_it_says(placement_dir):
    """Clicking the dock (its frame or a robot on it) or the Labs menu's 'Meet the levibots' flies
    the camera to the dock and opens six cards; ←/→ (and click) move the highlight, which makes that
    robot flourish; Enter visits that robot's lab with it as the guide, or calls this lab's own robot;
    Escape or Back flies back to the bench"""
    res = _node(FAKE_DOM + """
    const THREE = await import('three');
    const { attach } = await import('./ux/robot.js');
    const { dockView, LAB_TITLES } = await import('./shared/robot_shelf.js');
    const regs = [], flights = [];
    const camera = new THREE.PerspectiveCamera(34, 16 / 9, 0.1, 100);
    const sceneApp = { scene: new THREE.Scene(), mats: {}, camera, controls: { target: new THREE.Vector3(), update() {} },
      diegetic: { register: (c) => regs.push(c), flyTo: (pos, target) => flights.push([pos, target]) } };
    const lab = { key: 'paul_trap', sceneApp, workspace: { onRender: () => () => {} } };
    const g = attach(lab);
    const slots = g.shelf.userData.slots;
    const flourishing = () => Object.entries(slots).filter(([, s]) => s.flourish).map(([k]) => k);
    const look = () => ({ open: g.select.open, shown: g.menu.parentNode === document.body, lab: g.select.cards[g.select.index].dataset.lab,
      go: g.menu.all().find(n => n.classList.contains('ux-dock-go')).textContent, flourish: flourishing() });
    const log = {};
    log.titles = regs.map(r => r.title);
    log.dockTarget = regs.find(r => r.title === 'levibots').object.name;
    log.cards = g.select.cards.map(c => ({ lab: c.dataset.lab, accent: c.style['--robot-accent'], text: c.children.map(n => n.textContent) }));
    regs.find(r => r.title === 'levibots').onClick({});
    log.frameClick = { ...look(), flight: flights[flights.length - 1], view: dockView() };
    key('ArrowRight'); log.right = look();
    key('Enter'); log.enter = { ...look(), assigned: [...assigned] };
    window.dispatchEvent(new CustomEvent('levisim:open-robot-dock')); log.event = look();
    key('Escape'); log.escape = { ...look(), camClicks: [...camClicks] };
    regs.find(r => r.title === 'Anti & Stokes').onClick({}); log.robotClick = look();
    key('ArrowLeft'); key('ArrowLeft'); key('ArrowLeft'); key('ArrowLeft'); key('ArrowLeft'); log.wrap = look();
    g.select.cards[3].click(); log.cardClick = { ...look(), bio: g.select.cards[3].classList.contains('show-bio') };
    g.select.cards[3].click(); log.bioAgain = g.select.cards[3].classList.contains('show-bio');
    const arrows = g.menu.all().filter(n => n.classList.contains('ux-dock-arrow'));
    log.arrows = arrows.length; arrows[1].click(); log.nextArrow = look(); arrows[0].click(); log.prevArrow = look();
    log.front = g.select.cards[3].style.transform; log.side = g.select.cards[0].style.transform;
    g.menu.all().find(n => n.classList.contains('ux-dock-back')).click(); log.back = { ...look(), camClicks: [...camClicks] };
    log.targets = Object.fromEntries(g.select.cards.map((c, i) => [c.dataset.lab, g.selectTarget(i)]));
    log.titlesMap = LAB_TITLES;
    console.log(JSON.stringify(log));
    process.exit(0);
    """, cwd=placement_dir)
    order = ['free_space_tweezer', 'coherent_scattering_cavity', 'paul_trap', 'magnetic_trap', 'two_tone_entanglement', 'dark_focus_tweezer']
    heads = [t for t in res['titles'] if '<span' in t]
    assert res['titles'][0] == 'levibots' and sorted(t for t in res['titles'][1:] if t not in heads) == sorted(NEW_NAMES.values())
    # each of Anti & Stokes's heads names itself, in its tone's colour
    assert len(heads) == 2 and '>Anti</span>' in heads[0] and '>Stokes</span>' in heads[1]
    # of the dock itself only the levibots sign takes a click (not the cabinet or its shelves)
    assert res['dockTarget'] == 'dock-frame'   # the whole hangar takes a click
    assert [c['lab'] for c in res['cards']] == order
    for card in res['cards']:
        name, title, bio = card['text']
        assert name == NEW_NAMES[card['lab']] and title.startswith(res['titlesMap'][card['lab']]) and len(bio) > 30, card
        assert re.fullmatch(r'#[0-9a-f]{6}', card['accent']), card
    f = res['frameClick']
    assert f['open'] and f['shown'] and f['lab'] == 'paul_trap' and f['go'] == 'Call Quentin' and f['flourish'] == ['paul_trap']
    assert f['flight'] == [f['view']['pos'], f['view']['target']]
    assert res['right']['lab'] == 'magnetic_trap' and res['right']['flourish'] == ['magnetic_trap']
    assert res['right']['go'] == 'Visit Magneto-gravitational trap with Magnus'
    assert res['enter']['assigned'] == ['../magnetic_trap/?ux=robot'] and not res['enter']['open']
    assert res['event']['open'] and res['event']['lab'] == 'paul_trap'          # the Labs-menu entry
    assert not res['escape']['open'] and not res['escape']['shown'] and res['escape']['flourish'] == [] and res['escape']['camClicks'] == ['bench']
    assert res['robotClick']['lab'] == 'two_tone_entanglement' and res['robotClick']['go'] == 'Visit Two-tone entanglement with Anti & Stokes'
    assert res['wrap']['lab'] == 'dark_focus_tweezer'                           # five steps left from 4 wraps round to 5
    assert res['cardClick']['lab'] == 'magnetic_trap' and res['cardClick']['bio'] and not res['bioAgain']
    # a turntable: ‹ › arrows turn it, the robot at the front stands in the middle and the rest round it
    assert res['arrows'] == 2 and res['nextArrow']['lab'] == 'two_tone_entanglement' and res['prevArrow']['lab'] == 'magnetic_trap'
    assert 'translate3d(0.0px, 0.0px, 0.0px) scale(1.000)' in res['front'] and 'scale(1.000)' not in res['side']
    assert not res['back']['open'] and res['back']['camClicks'] == ['bench', 'bench']
    for lab, target in res['targets'].items():
        if lab == 'paul_trap':
            assert target == {'kind': 'call', 'label': 'Call Quentin'}
        else:
            assert target['kind'] == 'visit' and target['href'] == f'../{lab}/?ux=robot', target


def test_labs_menu_has_meet_the_lab_robots():
    common = _read('shared', 'lab_common.js')
    menu = common.split('export function installLabMenu')[1].split('\n}\n')[0]
    assert "robotsName.textContent = 'Meet the levibots';" in menu
    assert "window.dispatchEvent(new CustomEvent('levisim:open-robot-dock'))" in menu
    assert "robots.className = 'lab-nav-item lab-nav-robots';" in menu
    robot = _read('ux', 'robot.js')
    assert "window.addEventListener('levisim:open-robot-dock', () => openRobotDock(lab.key));" in robot
    css = _read('ux', 'ux.css')
    for cls in ('.ux-dock-select', '.ux-dock-card', '.ux-dock-card.selected', 'body.theme-light .ux-dock-card'):
        assert cls in css, cls
    block = css.split('.ux-dock-select {')[1].split('@media')[0]
    sizes = re.findall(r'font-size:\s*([^;]+);', block)
    assert sizes and all(v.startswith('calc(') and 'var(--ui-text, 1)' in v for v in sizes), sizes


# ---------------------------------------------------------------------------------------------
# Round four: the levibots, text that waits for the visitor, a working Finish, routes round the bench
# ---------------------------------------------------------------------------------------------

def _lab_scene_js(lab):
    """JS that builds `lab`'s scene from its scene module into `s` (as the placement tests do)."""
    return f"""
    const THREE = await import('three');
    const {{ createOpticsMaterials, buildDarkroomBackdrop }} = await import('./shared/optics_materials.js');
    const mod = await import('./{lab}/{LABS[lab][2]}');
    const cls = Object.values(mod).find(v => typeof v === 'function' && v.prototype && v.prototype._animate);
    const s = Object.create(cls.prototype);
    Object.assign(s, {{ scene: new THREE.Scene(), camera: new THREE.PerspectiveCamera(34, 16 / 9, 0.1, 100),
      mats: createOpticsMaterials(3.8, 2.4), renderer: {{ capabilities: {{ getMaxAnisotropy: () => 8 }}, domElement: {{}} }},
      callbacks: {{}}, beams: [], probeBeams: [], container: {{ clientWidth: 1600, clientHeight: 900 }} }});
    const methods = Object.getOwnPropertyNames(cls.prototype).filter(n => n.startsWith('_build'));
    const order = ['_buildLights', ...methods.filter(m => m !== '_buildLights' && m !== '_buildBenchEquipment'), '_buildBenchEquipment'];
    for (const m of order) if (methods.includes(m)) s[m]();
    buildDarkroomBackdrop(s.scene);
    """


CANVAS_IN_FAKE_DOM = r"""
const ctx2d = new Proxy({}, { get(t, k) { if (k in t) return t[k]; if (k === 'measureText') return () => ({ width: 10 });
  if (k === 'getImageData' || k === 'createImageData') return (a, b, w, h) => { const W = w ?? a, H = h ?? b; return { width: W, height: H, data: new Uint8ClampedArray(Math.max(1, W * H * 4)) }; };
  if (k === 'createLinearGradient' || k === 'createRadialGradient' || k === 'createPattern') return () => ({ addColorStop() {} });
  return () => {}; }, set(t, k, v) { t[k] = v; return true; } });
const makeEl = document.createElement;
document.createElement = (tag) => (String(tag).toLowerCase() === 'canvas' ? Object.assign(makeEl('canvas'), { width: 4, height: 4, getContext: () => ctx2d }) : makeEl(tag));
let clock = 100; const frames = [];
Object.defineProperty(globalThis, 'performance', { value: { now: () => clock * 1000 }, configurable: true });
globalThis.requestAnimationFrame = (fn) => { frames.push(fn); return frames.length; };
const run = (sec) => { for (let i = 0, n = Math.round(sec * 60); i < n; i++) { clock += 1 / 60; const f = frames.shift(); if (f) f(); } };
"""


def test_robot_lands_waits_for_clicks_finishes_and_goes_home(placement_dir):
    """In the free-space tweezer lab, as the page runs it: Freida flies in round the bench and lands at
    the front of the table; her parachute comes down behind her, lies there, and is reeled into her
    pack; her job starts once it is in, while her first line stays up until the visitor clicks. The
    visitor clicks through the tutorial to Finish, which ends it with the farewell, and 'Back to the
    dock' flies her home. The dock is a place of the toolbar's Go to menu"""
    res = _node(FAKE_DOM + CANVAS_IN_FAKE_DOM + _lab_scene_js('free_space_tweezer') + """
    const { attach } = await import('./ux/robot.js');
    const T = new Proxy({}, { get: (t, k) => (k === Symbol.toPrimitive ? () => 1 : 1) });
    const lab = { key: 'free_space_tweezer', sceneApp: s, state: { params: new Proxy({}, { get: () => 1 }) },
      compute: () => ({ telemetry: T }), workspace: { onRender: () => () => {}, focusPanels() {} } };
    const ui = attach(lab);
    const out = { canopy: [] };
    const shown = () => ui.bubble.all().filter(n => n.parentNode && n.parentNode.classList.contains('ux-robot-nav') && n.style.display !== 'none').map(n => n.textContent);
    const button = (label) => ui.bubble.all().find(n => n.tagName === 'BUTTON' && n.textContent === label && n.style.display !== 'none');
    run(0.2);
    ui.shown();
    out.route = ui.state.travel.route;
    let landed = null;
    for (let i = 0; i < 60 * 12 && ui.state.phase !== 'landed'; i++) run(1 / 60);
    landed = clock;
    out.spot = ui.state.spot;
    let jobAt = null;
    for (let i = 0; i < 60 * 4; i++) {
      run(1 / 60);
      const w = clock - landed;
      const c = ui.state.props && ui.state.props.getObjectByName('canopy');
      if (c) {
        const p = c.getWorldPosition(new THREE.Vector3());
        const local = ui.state.robot.worldToLocal(p.clone());
        out.canopy.push([w, local.z, p.y, c.scale.x]);
      }
      if (jobAt === null && ui.state.jobT0 !== null) jobAt = w;
    }
    out.jobAt = jobAt;
    out.propsGone = ui.state.props === null;
    run(60);
    out.after60 = ui.state.mode;
    out.helloButtons = shown();
    button('→').click(); out.second = ui.state.mode;
    button('→').click(); out.third = ui.state.mode;
    button('Show me').click(); out.firstStep = [ui.state.mode, ui.state.step];
    const n = ui.guide.steps.length;
    for (let k = 1; k < n; k++) button('Next →').click();
    out.lastStep = [ui.state.step, shown()];
    button('Finish').click();
    out.bye = { mode: ui.state.mode, open: ui.state.open, say: ui.bubble.all().find(x => x.classList.contains('ux-robot-say')).textContent, buttons: shown() };
    out.farewell = ui.guide.farewell;
    button('Back to the hangar').click();
    out.home = ui.state.phase;
    run(8);
    out.docked = [ui.state.phase, ui.shelf.userData.slots.free_space_tweezer.docked];
    const place = (window.levisimPlaces || []).find(p => p.id === 'levibots');
    out.place = place && { label: place.label, order: place.order };
    place.run(); out.placeOpens = ui.select.open;
    console.log(JSON.stringify(out));
    process.exit(0);
    """, cwd=placement_dir)
    assert res['route']['clear'], res['route']
    assert res['spot']['z'] > 3.5, res['spot']                     # the front of the table
    # the parachute: behind her and down on the table, then reeled up into her pack, and gone
    behind = [c for c in res['canopy'] if 0.9 <= c[0] <= 1.5]
    assert behind and all(z < -0.8 and y < 0.4 for _, z, y, _ in behind), behind
    reel = [c for c in res['canopy'] if c[0] > 2.3]
    assert reel and reel[-1][3] < 0.3 and reel[-1][1] > -0.7, reel[-1:]   # small, and at her back
    assert res['propsGone'] and 2.8 <= res['jobAt'] <= 3.1, res['jobAt']   # the job once it is in
    # the text waits for the visitor
    assert res['after60'] == 'hello' and res['helloButtons'] == ['→']
    assert res['second'] == 'job' and res['third'] == 'invite' and res['firstStep'] == ['step', 0]
    assert res['lastStep'][1] == ['← Back', 'Skip', 'Finish']
    bye = res['bye']
    assert bye['mode'] == 'bye' and bye['open'] and bye['say'] == res['farewell'], bye
    assert bye['buttons'] == ['←', 'Start again', 'Back to the hangar'], bye
    assert res['home'] == 'travel-out' and res['docked'] == ['away', True]
    assert res['place'] == {'label': 'levibots hangar', 'order': 60} and res['placeOpens']


@pytest.mark.parametrize('lab', sorted(LABS))
def test_journeys_go_round_what_is_in_the_way(placement_dir, lab):
    """Both ways between the dock and the robot's first spot, the robot (its body turned as it flies,
    and its rotors while they are out) meets none of the solids of the room or the bench: not the
    monitor, the chamber, the sign or the props. The straight way would, in all but the cavity lab"""
    res = _node(SCENE_STUB + _lab_scene_js(lab) + f"""
    const {{ createRobotShelf, journeyHits, planRoute }} = await import('./shared/robot_shelf.js');
    const {{ travelSolids, robotSize }} = await import('./ux/robot.js');
    const {{ ROBOT_GUIDES }} = await import('./ux/robot_script.js');
    const shelf = createRobotShelf(s.mats); s.scene.add(shelf); shelf.userData.tick(0);
    const g = ROBOT_GUIDES['{lab}'];
    const dock = shelf.userData.placeOf('{lab}');
    const robot = shelf.userData.undock('{lab}');
    const size = robotSize(robot);
    const sp = g.spots[0];
    const spot = {{ pos: [sp.x, 0, sp.z], yaw: sp.yaw, scale: sp.scale }};
    const solids = travelSolids(s, [shelf, robot]);
    const out = {{ solids: solids.length, straight: 0, ways: {{}} }};
    for (const [way, a, b] of [['in', dock, spot], ['out', spot, dock]]) {{
      const route = planRoute(g.entrance, a, b, solids, size);
      out.straight += journeyHits(g.entrance, a, b, null, solids, size).length;
      out.ways[way] = {{ route, hits: journeyHits(g.entrance, a, b, route, solids, size) }};
    }}
    console.log(JSON.stringify(out));
    """, cwd=placement_dir)
    assert res['solids'] > 100
    for way, r in res['ways'].items():
        assert r['route']['clear'] and r['hits'] == [], (lab, way, r)
    # (from the hangar at the back on the right, some robots' straight journeys are clear anyway)


def test_levibots_sign_is_on_the_front_face_only(placement_dir):
    res = _node(SCENE_STUB + """
    const THREE = await import('three');
    const { createRobotShelf, SIGN_TEXT } = await import('./shared/robot_shelf.js');
    const shelf = createRobotShelf();
    const sign = shelf.getObjectByName('dock-sign');
    const mats = Array.isArray(sign.material) ? sign.material : [sign.material];
    console.log(JSON.stringify({ text: SIGN_TEXT, n: mats.length, maps: mats.map(m => Boolean(m.map)), front: sign.position.z > 0 }));
    """, cwd=placement_dir)
    assert res['text'] == 'levibots'
    # BoxGeometry faces: +x, -x, +y, -y, +z (the dock's front), -z (its back)
    assert res['n'] == 6 and res['maps'] == [False, False, False, False, True, False] and res['front'], res


def test_speech_bubble_and_select_stand_above_floating_windows():
    """The plot and status windows count their z-index up from 41 each time one is raised, so the
    bubble (with its Finish button) and the character select stand far above them, under the menus"""
    css = _read('ux', 'ux.css')
    for sel in ('.ux-robot-bubble {', '.ux-dock-select {'):
        block = css.split(sel)[1].split('}')[0]
        z = int(re.search(r'z-index:\s*(\d+)', block).group(1))
        assert 10000 <= z < 100000, (sel, z)
    assert 'let zTop = 40;' in _read('shared', 'float_window.js')


def test_ali_stands_as_tall_as_the_cavity_optics():
    """On the cavity bench Ali is about as tall as the beamsplitter cube on its post"""
    import web_scene_harness as harness
    if not harness.available():
        pytest.skip('node or the three package not available')
    out = harness.run('coherent_scattering_cavity', r"""
    const { ROBOT_GUIDES } = await import(SHARED_DIR + '../ux/robot_script.js');
    const { LAB_ROBOTS } = await import(SHARED_DIR + 'lab_robots.js');
    const spot = ROBOT_GUIDES[LAB].spots[0];
    const ali = LAB_ROBOTS.gantryBot();
    out.ali = new THREE.Box3().setFromObject(ali).max.y * spot.scale;
    let top = 0;
    app.scene.traverse(o => { if (o.isMesh && o.material === app.mats.pbsGlass) top = Math.max(top, new THREE.Box3().setFromObject(o).max.y); });
    out.cube = top;
    """)
    assert out['cube'] > 1.5, out
    # a head taller than the cube: the robots stand a size up on the table, to read well from the bench
    assert out['cube'] < out['ali'] < 1.4 * out['cube'], out


def test_bubble_has_a_close_box_and_the_robot_brings_it_back():
    robot = _read('ux', 'robot.js')
    assert "const closeX = el('button', 'ux-robot-close', '×');" in robot
    assert 'who.append(whoName, whoStep, closeX);' in robot
    assert "else if (ev.key === 'Escape') dismissBubble();" in robot
    # clicking this lab's robot on the bench reopens the bubble at the same step and place
    assert 'if (!state.open && !reopenBubble())' in robot
    assert 'bubble.style.left = c.left; bubble.style.top = c.top;' in robot
    # the bubble is placed from the robot's resting box while it is on the bench, so that a robot
    # turning at its job (Freida) does not pull the buttons away from the pointer
    assert "const rest = state.phase === 'landed' ? state.restBox : null;" in robot
    assert '.ux-robot-close {' in _read('ux', 'ux.css')


def test_levibot_cards_match_the_robots():
    if NODE is None:
        pytest.skip('node is not installed')
    out = _node(f"""
    import {{ LEVIBOT_CARDS }} from {json.dumps(str(STATIC_DIR / 'shared' / 'levibots_brand.js'))};
    import {{ ROBOT_GUIDES }} from {json.dumps(str(STATIC_DIR / 'ux' / 'robot_script.js'))};
    console.log(JSON.stringify({{ cards: LEVIBOT_CARDS, guides: Object.fromEntries(Object.entries(ROBOT_GUIDES).map(([k, g]) => [k, [g.name, g.accent]])) }}));
    """)
    assert set(out['cards']) == set(out['guides'])
    for lab, (name, accent) in out['guides'].items():
        assert out['cards'][lab]['name'] == name and out['cards'][lab]['accent'] == accent, lab
    shelf = _read('shared', 'robot_shelf.js')
    assert 'drawLevibotsLogo(ctx, 256, 50, 82, { dark: true });' in shelf
    assert 'whenLevibotsLogoReady(() => { draw(); tex.needsUpdate = true; });' in shelf
