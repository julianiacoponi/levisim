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
    assert 'position: fixed; inset: 0;' in block and 'backdrop-filter: blur(2.5px)' in block   # the hangar shows through
    assert 'border:' not in block and 'border-radius' not in block
    assert '.ux-dock-spot::before' in css   # the lamp in the ceiling the beam comes from
    assert "menu.append(spot, menuHead, stage, menuFoot);" in _read('ux', 'robot.js')


def test_missions_are_bronze_silver_gold_and_restart_warns_before_it_resets_the_trophies():
    missions = _read('ux', 'missions.js')
    assert "export const MEDAL_NAMES = ['Bronze', 'Silver', 'Gold'];" in missions
    assert 'Are you sure you want to reset this mission?' in missions and 'resetAll(m.id)' in missions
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


# Round F

def test_papers_run_newest_first():
    refs = _read('shared', 'references.js')
    assert 'paperYear(b) - paperYear(a)' in refs


def test_restart_resets_only_its_own_mission():
    missions = _read('ux', 'missions.js')
    assert "if (done.has(m.id)) { run.confirming = true; renderDetail(); }" in missions
    assert 'resetAll(m.id)' in missions and 'if (id) done.delete(id); else done.clear();' in missions


def test_character_select_shows_the_live_models_and_the_hangar_behind():
    robot = _read('ux', 'robot.js')
    assert 'if (select.open) renderLivePortraits();' in robot
    assert 'function sit(shot, fn)' in robot
    # the whole hangar takes a click, not only its sign
    assert 'const frameObj = shelf.userData.frame || shelf.userData.sign;' in robot


def test_toolbar_has_a_hangar_button_for_the_schematic_and_go_to_has_sections():
    common = _read('shared', 'lab_common.js')
    assert "hangar.id = 'btn-hangar';" in common and 'hidden.appendChild(schem);' in common
    assert "['experiment', 'The experiment']" in common and "h.className = 'tb-menu-header';" in common
    # where the physics is computed is on the telemetry screens, not in the toolbar
    assert 'topbar-physics' not in common


def test_whiteboard_closes_on_escape_from_anywhere():
    wb = _read('shared', 'whiteboard_draw.js')
    assert "window.addEventListener('keydown', this._onKey);" in wb and "window.removeEventListener('keydown', this._onKey);" in wb


def test_plot_tabs_all_stay_in_the_strip_with_a_count():
    ws = _read('shared', 'plot_workspace.js')
    assert "el('span', 'pw-tab-count'," in ws
    css = _read('shared', 'lab_ui.css')
    assert '.pw-tabs { flex: 1 1 auto; min-width: 0; display: flex; gap: 3px; overflow: hidden;' in css


def test_cavity_lab_sets_phase_and_polarisation_per_tweezer_and_looks_down_on_one_particle():
    page = _read('coherent_scattering_cavity', 'index.html')
    for sid in ('sl-theta-tw', 'sl-phi2'):
        i = page.index(f'id="{sid}"')
        assert page.rindex('<div class="ctrl ctrl-linked" hidden>', 0, i) > page.rindex('<div class="ctrl"', 0, i) - 1
    app = _read('coherent_scattering_cavity', 'app.js')
    assert "if (btn.dataset.cam === 'focus' && state.params.num_traps === 1) sceneApp.flyToTrapTop();" in app


def test_paper_tray_has_a_stack_and_sticky_note_per_kind():
    inbox = _read('shared', 'paper_inbox.js')
    assert "note.name = 'inbox-note';" in inbox and 'export const INBOX_SIZE = { width: 1.5, height: 0.32, depth: 0.74 };' in inbox


# Round G

def test_select_leaves_the_toolbar_usable_and_names_stand_out():
    css = _read('ux', 'ux.css')
    assert 'top: calc(var(--topbar-bottom, 70px) + 4px); z-index: 50001;' in css
    assert 'body.ux-dock-select-open .tb-menu, body.ux-dock-select-open .lab-nav-menu { z-index: 50010; }' in css
    assert 'body.theme-light .ux-dock-name { background: rgba(255, 255, 255, 0.94);' in css
    robot = _read('ux', 'robot.js')
    assert "closest('.tb-menu-item, .lab-nav-item, #btn-reset-view, [data-cam], #btn-schematic, .pill-link')) closeRobotDock(false);" in robot


def test_podium_bands_sit_below_the_step_tops_and_groups_lead_the_landing_papers():
    assert 'at: [st.x, st.h - 0.022, 0]' in _read('shared', 'trophy_podium.js')
    page = _read('index.html')
    assert page.index('id="groups"') < page.index('id="papers"')
