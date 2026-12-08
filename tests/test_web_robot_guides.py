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


def test_robot_option_is_registered_and_off_by_default():
    loader = _read('ux', 'loader.js')
    assert re.search(r"\brobot:\s+\{ title: 'Robot guide'", loader)
    assert "import('./robot.js')" in loader and 'defaultShown: false' in loader
    assert 'export function attach(lab)' in _read('ux', 'robot.js')
    # a visitor's remembered choice is kept; without one, the defaults leave the robot out
    assert '(loadChoice() || { shown: defaultShown(), minimised: false })' in loader
    assert "attached[name].shown()" in loader and "attached[name].setOn(false)" in loader
    if NODE is not None:
        shown = _node(f"import {{ defaultShown, UX_OPTIONS }} from {json.dumps(str(UX_DIR / 'loader.js'))};"
                      "console.log(JSON.stringify({ shown: defaultShown(), all: Object.keys(UX_OPTIONS) }));")
        assert 'robot' in shown['all'] and 'robot' not in shown['shown']
        assert set(shown['all']) - set(shown['shown']) == {'robot'}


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
        assert f"{g['entrance']}:" in robot_js and f"{g['action']}:" in robot_js
        assert all(isinstance(t, str) and len(t) > 15 for t in g['lines']), lab
        # the bench camera from which the spots were checked is the lab's own bench bookmark
        scene = _read(lab, LABS[lab][2])
        bench = re.search(r"^  bench:\s+\{ pos: \[([^\]]+)\],\s+target: \[([^\]]+)\] \}", scene, flags=re.M)
        assert [float(v) for v in bench.group(1).split(',')] == pytest.approx(g['bench']['pos'])
        assert [float(v) for v in bench.group(2).split(',')] == pytest.approx(g['bench']['target'])
        assert g['spots'] and all(abs(s['x']) < 8.6 and abs(s['z']) < 5.3 and 0.5 <= s['scale'] <= 1 for s in g['spots'])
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
    for sub, name in (('shared', 'lab_robots.js'), ('shared', 'rich_text.js'), ('ux', 'robot.js'),
                      ('ux', 'robot_script.js'), ('ux', 'core.js')):
        (work / sub).mkdir(exist_ok=True)
        shutil.copy(STATIC_DIR / sub / name, work / sub / name)
    existing = os.environ.get('LEVISIM_THREE_NODE_MODULES')
    if existing and os.path.isdir(os.path.join(existing, 'three')):
        os.symlink(existing, work / 'node_modules')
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
    const bench = { pos: [0.35, 7.4, 15.2], target: [0.15, 1.75, -0.8] };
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
