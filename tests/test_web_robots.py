"""Tests of the optional robot lab workers (levisim/web/static/shared/lab_robots.js): each builder
runs in node with the same three.js release as the labs, has an animation hook, and stays within
its triangle budget. The labs load three from a CDN, so the test installs its own copy with npm
into a temporary directory (or uses LEVISIM_THREE_DIR, the three package, or LEVISIM_THREE_NODE_MODULES, a
node_modules directory that already contains three) and is skipped when neither node nor three can be had"""

import json
import os
import shutil
import subprocess

import pytest

from levisim.web.server import STATIC_DIR

NODE = shutil.which('node')
NPM = shutil.which('npm')
THREE_VERSION = '0.187.0'
TRIANGLE_BUDGET = 6000
ROBOTS = ('goggleBot', 'gantryBot', 'quadBot', 'spiderBot', 'twinToneBot', 'nightOwlBot')


@pytest.fixture(scope='module')
def robot_dir(tmp_path_factory):
    if NODE is None:
        pytest.skip('node is not installed')
    work = tmp_path_factory.mktemp('robots')
    (work / 'package.json').write_text('{"type": "module"}', encoding='utf-8')
    shutil.copy(STATIC_DIR / 'shared' / 'lab_robots.js', work / 'lab_robots.js')
    existing = os.environ.get('LEVISIM_THREE_NODE_MODULES')
    three_dir = os.environ.get('LEVISIM_THREE_DIR')   # the three package itself, as for the offline server
    if existing and (os.path.isdir(os.path.join(existing, 'three'))):
        os.symlink(existing, work / 'node_modules')
    elif three_dir and os.path.isfile(os.path.join(three_dir, 'package.json')):
        (work / 'node_modules').mkdir()
        os.symlink(three_dir, work / 'node_modules' / 'three')
    else:
        if NPM is None:
            pytest.skip('npm is not installed, so three cannot be fetched')
        env = dict(os.environ, npm_config_cache=str(work / '.npm-cache'))
        res = subprocess.run([NPM, 'install', '--no-save', '--no-audit', '--no-fund', f'three@{THREE_VERSION}'],
                             cwd=work, capture_output=True, text=True, env=env, timeout=300)
        if res.returncode != 0:
            pytest.skip(f'three could not be installed with npm: {res.stderr.strip()[-200:]}')
    return work


def _robot_report(work):
    script = """
import { LAB_ROBOTS, countTriangles } from './lab_robots.js';
const out = {};
for (const [key, build] of Object.entries(LAB_ROBOTS)) {
  const g = build();
  const ticks = typeof g.userData.tick === 'function';
  if (ticks) for (const t of [0, 0.37, 1.9, 12.5]) g.userData.tick(t);
  g.updateMatrixWorld(true);
  let minY = Infinity, maxY = -Infinity, finite = true;
  g.traverse((o) => {
    if (!o.isMesh) return;
    o.geometry.computeBoundingBox();
    const b = o.geometry.boundingBox.clone().applyMatrix4(o.matrixWorld);
    finite = finite && [b.min.x, b.min.y, b.min.z, b.max.x, b.max.y, b.max.z].every(Number.isFinite);
    minY = Math.min(minY, b.min.y); maxY = Math.max(maxY, b.max.y);
  });
  out[key] = { name: g.userData.robotName, ticks, triangles: countTriangles(g), minY, maxY, finite,
    state: typeof g.userData.state === 'object' && g.userData.state !== null };
}
console.log(JSON.stringify(out));
"""
    res = subprocess.run([NODE, '--input-type=module', '-e', script], cwd=work, capture_output=True, text=True,
                         check=True)
    return json.loads(res.stdout)


def test_robot_builders_build_animate_and_fit_the_budget(robot_dir):
    report = _robot_report(robot_dir)
    assert sorted(report) == sorted(ROBOTS)
    for key, robot in report.items():
        assert robot['name'], key
        assert robot['ticks'], key
        assert robot['finite'] and robot['state'], key
        assert 0 < robot['triangles'] < TRIANGLE_BUDGET, (key, robot['triangles'])
        # Standing on y = 0 (a foot's screw thread may dip into a table hole) and 1 to 2.6 units tall
        assert -0.15 < robot['minY'] < 0.05, (key, robot['minY'])
        assert 1.0 < robot['maxY'] < 2.7, (key, robot['maxY'])


def test_robots_reach_the_labs_only_through_the_robot_guide():
    """No lab's own code imports the robots: they come in through the Robot guide option alone"""
    for path in list(STATIC_DIR.glob('*/app.js')) + list(STATIC_DIR.glob('*/*_scene.js')):
        assert 'lab_robots.js' not in path.read_text(encoding='utf-8'), path
    assert "from '../shared/lab_robots.js'" in (STATIC_DIR / 'ux' / 'robot.js').read_text(encoding='utf-8')


def _node(work, script):
    res = subprocess.run([NODE, '--input-type=module', '-e', script], cwd=work, capture_output=True, text=True, check=True)
    return json.loads(res.stdout)


def test_quentin_is_a_quadrupole_trap_with_four_golden_rods(robot_dir):
    """Quentin (paul_trap) is built round four parallel golden rods at the corners of a square, with
    a golden ring electrode and endcaps, and his rf drive (state.rf) makes the rods glow and his
    particle jiggle harder"""
    out = _node(robot_dir, """
import * as THREE from 'three';
import { LAB_ROBOTS, LAB_ROBOT_FOR } from './lab_robots.js';
const g = LAB_ROBOTS.quadBot();
g.updateMatrixWorld(true);
const gold = (o) => o.material && o.material.color && o.material.color.getHexString() === 'ffc83d';
const rods = [], gilded = { torus: 0, cone: 0 };
g.traverse((o) => {
  if (!o.isMesh || !gold(o)) return;
  const t = o.geometry.type, p = o.geometry.parameters;
  const len = p.height ?? p.length;   // 'height' since three r170
  if (t === 'CapsuleGeometry' && len > 0.6) {
    const up = new THREE.Vector3(0, 1, 0).applyQuaternion(o.getWorldQuaternion(new THREE.Quaternion()));
    const c = o.getWorldPosition(new THREE.Vector3());
    rods.push({ x: c.x, z: c.z, vertical: Math.abs(up.y) > 0.999, length: len });
  }
  if (t === 'TorusGeometry') gilded.torus += 1;
  if (t === 'ConeGeometry') gilded.cone += 1;
});
const rodMat = (() => { let m = null; g.traverse(o => { if (!m && o.isMesh && gold(o) && o.geometry.type === 'CapsuleGeometry') m = o.material; }); return m; })();
const glow = (rf) => { g.userData.state.rf = rf; g.userData.tick(0.3); return rodMat.emissiveIntensity; };
console.log(JSON.stringify({ name: g.userData.robotName, lab: LAB_ROBOT_FOR.paul_trap, rods, gilded,
  state: g.userData.state, low: glow(0), high: glow(1) }));
""")
    assert out['name'] == 'Quentin' and out['lab'] == 'quadBot'
    rods = out['rods']
    assert len(rods) == 4 and all(r['vertical'] for r in rods), rods
    radii = [(r['x'] ** 2 + r['z'] ** 2) ** 0.5 for r in rods]
    assert max(radii) - min(radii) < 1e-6 and min(radii) > 0.1          # the corners of a square round the axis
    assert sorted((r['x'] > 0, r['z'] > 0) for r in rods) == [(False, False), (False, True), (True, False), (True, True)]
    assert out['gilded']['torus'] >= 1 and out['gilded']['cone'] >= 2    # ring electrode, endcaps
    assert 'rf' in out['state'] and out['high'] > out['low']


def test_robots_that_fly_on_rotors_unfold_them_and_fold_them_away(robot_dir):
    """Freida, Ali and Quentin carry a drone rig: hidden at rest (state.rotors = 0), arms swung out
    and propellers spinning when state.rotors = 1, and folded away again afterwards. Magnus rides his
    own field lines, Nyx flies on her wings and Anti & Stokes jump: they have no rotors"""
    out = _node(robot_dir, """
import { LAB_ROBOTS } from './lab_robots.js';
const out = {};
for (const [key, build] of Object.entries(LAB_ROBOTS)) {
  const g = build();
  const rig = g.userData.rotorRig;
  if (!rig) { out[key] = null; continue; }
  const props = []; rig.traverse(o => { if (o.isGroup && o.parent && o.parent.parent && o.parent.parent.parent === rig) props.push(o); });
  const look = (u, t) => { g.userData.state.rotors = u; g.userData.tick(t);
    const hinges = rig.children.map(p => p.children[0]);
    return { visible: rig.visible, fold: Math.max(...hinges.map(h => Math.abs(h.rotation.z))), spin: props.map(p => p.rotation.y) }; };
  const rest = look(0, 1.0), out1 = look(1, 2.0), out2 = look(1, 2.05), back = look(0, 3.0);
  out[key] = { arms: rig.children.length, rest, open: out1, spun: out2.spin.some((v, i) => Math.abs(v - out1.spin[i]) > 1e-3), back };
}
console.log(JSON.stringify(out));
""")
    assert sorted(out) == sorted(ROBOTS)
    assert {k for k, r in out.items() if r is None} == {'spiderBot', 'nightOwlBot', 'twinToneBot'}
    for key, r in out.items():
        if r is None:
            continue
        assert r['arms'] >= 2, key
        assert not r['rest']['visible'] and not r['back']['visible'], key
        assert r['open']['visible'] and r['open']['fold'] < 1e-6 and r['spun'], (key, r)


def test_magnus_levitates_nyx_spreads_her_wings_and_anti_and_stokes_are_cold_and_hot(robot_dir):
    out = _node(robot_dir, """
import * as THREE from 'three';
import { LAB_ROBOTS } from './lab_robots.js';
const mag = LAB_ROBOTS.spiderBot();
const lev = mag.userData.levitation;
mag.userData.tick(1); const restVisible = lev.visible;
mag.userData.state.lev = 1; mag.userData.state.levReach = 2; mag.userData.tick(1.2);
const owl = LAB_ROBOTS.nightOwlBot();
owl.userData.state.spread = 1; owl.userData.tick(0.3);
const wings = []; owl.traverse(o => { if (o.isGroup && Math.abs(o.position.x) > 0.2 && Math.abs(o.position.y - 1.04) < 1e-6) wings.push(Math.abs(o.rotation.z)); });
const twin = LAB_ROBOTS.twinToneBot();
let ice = 0, fire = 0;
twin.traverse(o => { if (o.isMesh && o.material && o.material.transmission > 0) ice += 1; if (o.isMesh && o.material && o.material.blending === THREE.AdditiveBlending && /ff/.test(o.material.color.getHexString())) fire += 1; });
console.log(JSON.stringify({ restVisible, levVisible: lev.visible, reach: lev.scale.y, perch: Boolean(owl.userData.perch), wings, ice, fire }));
""")
    assert out['restVisible'] is False and out['levVisible'] and out['reach'] > 2
    assert out['perch'] and len(out['wings']) == 2 and min(out['wings']) > 1.0
    assert out['ice'] >= 8 and out['fire'] >= 8


def test_magnus_is_a_walking_horseshoe_magnet(robot_dir):
    """Magnus (magnetic_trap) is magnetic through and through: a horseshoe magnet with a red north and
    a blue south arm, a diamagnetic bead floating between his pole pieces, field lines with iron
    filings running along them, and a compass for an eye; his walk is still his lab action"""
    out = _node(robot_dir, """
import * as THREE from 'three';
import { LAB_ROBOTS, LAB_ROBOT_FOR } from './lab_robots.js';
const g = LAB_ROBOTS.spiderBot();
g.updateMatrixWorld(true);
const hex = (o) => o.material && o.material.color ? o.material.color.getHexString() : '';
let red = 0, blue = 0, fieldLines = 0, cones = { red: 0, blue: 0 };
g.traverse((o) => {
  if (!o.isMesh) return;
  if (hex(o) === 'd8262b') red += 1;
  if (hex(o) === '2457d6') blue += 1;
  if (o.name === 'field-line') fieldLines += 1;
  if (o.geometry.type === 'ConeGeometry') { if (hex(o) === 'd8262b') cones.red += 1; if (hex(o) === '2457d6') cones.blue += 1; }
});
const bead = g.userData.bead;
const filing = (() => { let f = null; g.traverse(o => { if (!f && o.isMesh && hex(o) === '2b2e33') f = o; }); return f; })();
const at = (t) => { g.userData.tick(t); g.updateMatrixWorld(true); return { bead: bead.getWorldPosition(new THREE.Vector3()).toArray(), filing: filing.position.toArray() }; };
const a = at(0.2), b = at(1.1);
const needle = (() => { let n = null; g.traverse(o => { if (!n && o.isGroup && o.children.some(c => c.geometry && c.geometry.type === 'ConeGeometry')) n = o; }); return n; })();
g.userData.tick(0.2); const n1 = needle.rotation.z; g.userData.tick(0.9); const n2 = needle.rotation.z;
// the pole pieces: the stainless boxes either side of the bead
const poles = []; g.traverse(o => { if (o.isMesh && o.geometry.type === 'BoxGeometry' && o.geometry.parameters.width === 0.09 && o.geometry.parameters.depth === 0.13) poles.push(o.getWorldPosition(new THREE.Vector3()).toArray()); });
console.log(JSON.stringify({ name: g.userData.robotName, key: LAB_ROBOT_FOR.magnetic_trap, red, blue, fieldLines, cones, a, b, poles, needle: [n1, n2], state: g.userData.state }));
""")
    assert out['name'] == 'Magnus' and out['key'] == 'spiderBot'
    assert out['red'] >= 4 and out['blue'] >= 4, out                 # arms, arcs, knees, needle halves
    assert out['cones'] == {'red': 1, 'blue': 1}                      # the compass needle: north red, south blue
    assert out['fieldLines'] >= 3
    poles = out['poles']
    assert len(poles) == 2 and poles[0][0] * poles[1][0] < 0, poles   # one either side
    bx, by, bz = out['a']['bead']
    assert min(p[0] for p in poles) < bx < max(p[0] for p in poles) and abs(by - poles[0][1]) < 0.1, (out['a'], poles)
    assert out['a']['bead'][1] != out['b']['bead'][1]                 # it bobs in its trap
    assert out['a']['filing'] != out['b']['filing']                   # the filings run along the field lines
    assert out['needle'][0] != out['needle'][1]                       # the needle hunts
    assert 'walk' in out['state'] and 'field' in out['state']


def test_freida_fires_her_jets_for_take_off_and_landing(robot_dir):
    """Freida's two jets are dark at rest and lit, flickering, at full thrust; the journey's thrust
    is full at lift-off and touch-down and off in mid-flight"""
    script = """
import { LAB_ROBOTS } from './lab_robots.js';
const g = LAB_ROBOTS.goggleBot();
const lit = () => g.userData.jets.map(j => j.visible);
const out = { jets: g.userData.jets.length, thrust0: g.userData.state.thrust };
g.userData.tick(0.5); out.rest = lit();
g.userData.state.thrust = 1; g.userData.tick(0.5); out.full = lit();
const a = g.userData.jets[0].scale.y; g.userData.tick(0.53); out.flicker = Math.abs(g.userData.jets[0].scale.y - a) > 1e-4;
console.log(JSON.stringify(out));
"""
    res = subprocess.run([NODE, '--input-type=module', '-e', script], cwd=robot_dir, capture_output=True, text=True, timeout=120)
    assert res.returncode == 0, res.stderr[-2000:]
    out = json.loads(res.stdout.strip().splitlines()[-1])
    assert out['jets'] == 2 and out['thrust0'] == 0
    assert out['rest'] == [False, False] and out['full'] == [True, True] and out['flicker']
    src = (STATIC_DIR / 'ux' / 'robot.js').read_text(encoding='utf-8')
    body = src.split('export function jetThrust(u) {')[1].split('\n}\n')[0]
    thrust = {}
    for u in (0.0, 0.1, 0.5, 0.99, 1.0):
        res = subprocess.run([NODE, '-e', f'const smooth = (u) => {{ const v = Math.min(1, Math.max(0, u)); return v * v * (3 - 2 * v); }};'
                              f'function jetThrust(u) {{{body}\n}}; console.log(jetThrust({u}))'], capture_output=True, text=True, timeout=30)
        thrust[u] = float(res.stdout)
    assert thrust[0.0] == 1 and thrust[0.1] == 1 and thrust[0.5] == 0 and thrust[0.99] > 0.9 and thrust[1.0] == 1
    assert "if ('thrust' in rs) rs.thrust = jetThrust(" in src
