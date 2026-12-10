"""Tests of the web labs' round after the trophies: the opening overview and the levibots hangar, the
character select in the foreground, Nyx's look round, the missions' medals and reset, and the papers
as timelines that fold away"""

import json
import re
import shutil
import subprocess
from pathlib import Path

import pytest

from levisim.web.server import STATIC_DIR

ROOT = Path(__file__).resolve().parents[1]
NODE = shutil.which('node')
needs_node = pytest.mark.skipif(NODE is None or not (ROOT / 'node_modules' / 'three').exists(), reason='needs node and three')


def _read(*parts):
    return STATIC_DIR.joinpath(*parts).read_text(encoding='utf-8')


def _node(script):
    res = subprocess.run([NODE, '--input-type=module', '-e', script], capture_output=True, text=True, check=True, cwd=ROOT)
    return json.loads(res.stdout.strip().splitlines()[-1])


STUB = """
const ctx = new Proxy({}, { get(t, k) { if (k in t) return t[k]; if (k === 'measureText') return () => ({ width: 10 });
  if (k === 'createLinearGradient' || k === 'createRadialGradient') return () => ({ addColorStop() {} }); return () => {}; }, set(t, k, v) { t[k] = v; return true; } });
globalThis.document = { createElement: () => ({ width: 4, height: 4, style: {}, getContext: () => ctx }) };
globalThis.window = { devicePixelRatio: 1, addEventListener() {} };
"""


@needs_node
def test_hangar_has_bays_to_spare_and_nyx_looks_round_on_its_perch():
    shelf = json.dumps(str(STATIC_DIR / 'shared' / 'robot_shelf.js'))
    out = _node(STUB + f"""
    const S = await import({shelf});
    const g = S.createRobotShelf();
    let spare = 0; g.traverse(o => {{ if (o.name === 'dock-spare-bay') spare++; }});
    g.userData.setFlourish('dark_focus_tweezer');
    const nyx = g.userData.slots.dark_focus_tweezer;
    const seen = [];
    for (let i = 0; i <= 80; i++) {{ g.userData.tick(10 + i * 0.05); const rs = nyx.robot.userData.state; seen.push([+rs.flap.toFixed(3), +rs.turn.toFixed(3), nyx.robot.position.y, nyx.robot.rotation.y]); }}
    console.log(JSON.stringify({{ spare, bays: S.SHELF.columns * S.SHELF.tiers.length, slots: Object.keys(S.SHELF_SLOTS).length,
      flap: Math.max(...seen.map(s => s[0])), turn: Math.max(...seen.map(s => s[1])), still: seen.every(s => s[2] === 0 && s[3] === 0), last: seen[seen.length - 1],
      overview: S.OVERVIEW_CAMERA }}));
    """)
    assert out['bays'] == 12 and out['slots'] == 6 and out['spare'] == 6
    # Nyx beats its wings, turns its head half round and back, and the perch stays put (no hop, no twirl)
    assert out['flap'] > 0.9 and abs(out['turn'] - 3.1416) < 0.01 and out['still']
    # the overview is above and to the left of the table
    assert out['overview']['pos'][0] < -8 and out['overview']['pos'][1] > 10


def test_lab_opens_on_the_overview_and_the_first_robot_is_watched_from_it():
    common = _read('shared', 'lab_common.js')
    assert 'openOnOverview(sceneApp);' in common and "id: 'overview'" in common
    robot = _read('ux', 'robot.js')
    assert "if (state.calls++ === 0 && window.__LEVISIM_OPENED_ON_OVERVIEW__) state.benchOnLand = true;" in robot
    assert "if (state.benchOnLand) { state.benchOnLand = false; flyTo('bench'); }" in robot


def test_character_select_is_a_foreground_over_the_lab_out_of_focus():
    css = _read('ux', 'ux.css')
    block = css[css.index('.ux-dock-select {'):]
    block = block[:block.index('}')]
    assert 'position: fixed; inset: 0;' in block and 'backdrop-filter: blur(' in block
    assert 'border:' not in block and 'border-radius' not in block
    assert '.ux-dock-spot::before' in css   # the lamp in the ceiling the beam comes from
    assert "menu.append(spot, menuHead, stage, menuFoot);" in _read('ux', 'robot.js')


def test_missions_are_bronze_silver_gold_and_restart_warns_before_it_resets_the_trophies():
    missions = _read('ux', 'missions.js')
    assert "export const MEDAL_NAMES = ['Bronze', 'Silver', 'Gold'];" in missions
    assert 'Are you sure you want to reset? Your trophies will be removed' in missions
    assert "window.dispatchEvent(new CustomEvent('levisim:missions-reset'" in missions
    # the buttons are made once per state of the mission, not on every update (they could not be clicked)
    assert "if (m && view.key === key && view.fill) { updateGauge(state || evaluate(m)); return; }" in missions
    podium = _read('shared', 'trophy_podium.js')
    assert 'window.addEventListener(MISSIONS_RESET_EVENT' in podium


def test_papers_fold_away_by_kind_and_run_as_timelines():
    win = _read('shared', 'papers_window.js')
    assert 'export function appendTimeline(' in win and 'export function makeCollapsible(' in win
    common = _read('shared', 'lab_common.js')
    assert 'makeCollapsible(part, head, g.papers);' in common and 'appendTimeline(list, g.papers' in common
    refs = _read('shared', 'references.js')
    assert 'papers: byYear(refs.filter(r => r.kind === k.id))' in refs
    page = _read('index.html')
    assert page.count('<details class="ref-group kind-') == 3
