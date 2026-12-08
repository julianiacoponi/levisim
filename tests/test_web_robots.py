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
ROBOTS = ('goggleBot', 'gantryBot', 'dewarBot', 'spiderBot', 'twinToneBot', 'nightOwlBot')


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
