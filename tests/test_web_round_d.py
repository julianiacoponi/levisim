"""Tests of the web labs' round of changes after the papers overhaul: the trophy podium, the toolbar's
logo and links, the Status window styled as the sign's screen, the levibots logo and stickers, and
Anti and Stokes's colours"""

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
    return (STATIC_DIR.joinpath(*parts)).read_text(encoding='utf-8')


def _node(script: str):
    res = subprocess.run([NODE, '--input-type=module', '-e', script], capture_output=True, text=True, check=True, cwd=ROOT)
    return json.loads(res.stdout)


@needs_node
def test_trophy_podium_has_three_steps_and_a_trophy_per_mission_done():
    podium = json.dumps(str(STATIC_DIR / 'shared' / 'trophy_podium.js'))
    out = _node(f"""
    const store = {{}};
    globalThis.window = globalThis;
    globalThis.localStorage = {{ getItem: (k) => store[k] ?? null, setItem: (k, v) => {{ store[k] = String(v); }} }};
    const listeners = {{}};
    globalThis.addEventListener = (t, f) => {{ (listeners[t] = listeners[t] || []).push(f); }};
    const P = await import({podium});
    const g = P.createTrophyPodium('paul_trap');
    const out = {{ steps: g.userData.tops.map(t => [t.x, t.y]), start: g.userData.count, trophies0: g.children.filter(c => c.name === 'trophy').length }};
    store[P.MISSIONS_STORE_KEY] = JSON.stringify({{ paul_trap: ['edge', 'slow_loss'] }});
    store[P.TROPHY_TITLES_KEY] = JSON.stringify({{ paul_trap: {{ edge: 'Walk the stability edge' }} }});
    for (const f of listeners[P.MISSION_DONE_EVENT] || []) f({{}});
    out.after = g.userData.count;
    const trophies = g.children.filter(c => c.name === 'trophy');
    out.trophies = trophies.map(t => [t.userData.missionId, t.userData.title, t.userData.medal, +t.position.x.toFixed(2)]).sort((a, b) => a[3] - b[3]);
    const cup = trophies[0].children.find(c => c.geometry && c.geometry.type === 'CylinderGeometry' && c.material.transparent);
    out.cup = cup.material.color.getHex();
    out.handles = trophies[0].children.filter(c => c.name === 'trophy:handle').map(h => h.position.y);
    trophies[0].userData.animate(1.234);
    out.handles2 = trophies[0].children.filter(c => c.name === 'trophy:handle').map(h => h.position.y);
    out.currents = trophies[0].children.filter(c => c.name === 'trophy:current').length;
    out.height = trophies[0].userData.height;
    out.meshes = 0; g.traverse(o => {{ if (o.isMesh && o.parent === g && o.name !== 'trophy') out.meshes++; }});
    out.place = P.TROPHY_PLACE;
    console.log(JSON.stringify(out));
    """)
    # a podium: the first step (gold) in the middle and highest, the second (silver) on the left, the third (bronze) on the right
    (x1, y1), (x2, y2), (x3, y3) = out['steps']
    assert x1 == 0 and x2 < 0 < x3 and y1 > y2 > y3
    assert out['start'] == 0 and out['trophies0'] == 0
    assert out['after'] == 2
    # the lab's missions are bronze, silver and gold in order: the first two done stand on the
    # silver step (left) and the bronze step (right), named from the Missions panel
    assert out['trophies'] == [['slow_loss', 'Lose it at small q', 'silver', -0.86], ['edge', 'Ride the edge', 'bronze', 0.86]]
    assert out['cup'] == 0x38bdf8                       # the Paul trap's own colour
    assert out['currents'] == 2 and out['handles'] != out['handles2']   # the handles float, held by current
    assert out['meshes'] <= 3      # the podium itself is three draw calls (steps, bands, numbers)
    assert out['place'] == {'id': 'trophies', 'label': 'Trophy podium', 'order': 45}


def test_podium_stands_above_the_whiteboard_and_opens_the_missions():
    room = _read('shared', 'lab_room.js')
    assert 'const podium = createTrophyPodium(lab, { slots: 3 });' in room
    assert "registerPlace({ ...TROPHY_PLACE, run: () => openTrophyPodium(group), view: trophyPodiumView(podium) });" in room
    assert "const toggle = document.querySelector('.ux-tool[data-option=\"missions\"]');" in room
    missions = _read('ux', 'missions.js')
    assert "window.dispatchEvent(new CustomEvent('levisim:mission-done'" in missions


@needs_node
def test_toolbar_title_is_plain_and_its_descriptors_link_to_the_docs_or_the_papers():
    common = json.dumps(str(STATIC_DIR / 'shared' / 'lab_common.js'))
    labs = ['free_space_tweezer', 'coherent_scattering_cavity', 'paul_trap', 'magnetic_trap', 'two_tone_entanglement', 'dark_focus_tweezer']
    subs = {lab: re.search(r'class="brand-sub">([^<]*)<', _read(lab, 'index.html')).group(1).replace('&amp;', '&') for lab in labs}
    out = _node(f"""
    globalThis.window = {{ location: {{ pathname: '/' }} }};
    const m = await import({common});
    const subs = {json.dumps(subs)};
    const out = {{}};
    for (const [lab, sub] of Object.entries(subs)) out[lab] = sub.split(/\\s*·\\s*/).flatMap(p => p.split(/\\s*&\\s*/)).map(t => [t, m.brandLink(t)]);
    console.log(JSON.stringify(out));
    """)
    for lab, terms in out.items():
        for term, target in terms:
            assert target, (lab, term)
            assert target['href'].startswith(('https://julianiacoponi.github.io/levisim/', 'https://doi.org/10.')), (lab, term, target)
    common = _read('shared', 'lab_common.js')
    # the title at the top left stays plain text, not a logo or a link
    assert 'installBrandLinks();' in common and 'brand-logo' not in common
    # where the physics is computed is on the telemetry screens (the Status window and the sign), not the toolbar
    assert "row.className = 'status-engine';" in common and '...engineRow()' in common


def test_status_window_looks_like_the_signs_screen_in_dark_and_light():
    common = _read('shared', 'lab_common.js')
    assert "screen.className = 'status-screen';" in common
    assert "word.textContent = active ? 'CAUTION: UNSTABLE' : 'STABLE';" in common
    css = _read('shared', 'lab_ui.css')
    assert '.status-screen {' in css and 'body.theme-light .status-screen {' in css
    assert '.float-status[data-state="unstable"] .status-word' in css


def test_levibots_logo_light_and_dark_with_the_v_no_taller_than_the_letters():
    for k in ('light', 'dark'):
        svg = _read('brand', f'levibots_logo_{k}.svg')
        assert 'aria-label="levibots"' in svg and 'id="robot-o"' in svg and 'id="cone"' in svg
    geometry = json.loads((ROOT / 'docs' / 'brand' / 'logo_geometry.json').read_text())
    # the v of the logos is the font's own v, which stands at the x-height (below the ascenders)
    assert geometry['frame']['x_height']['em'] < geometry['frame']['ascender']['em']
    brand = _read('shared', 'levibots_brand.js')
    assert "if (ch === 'V') drawV(ctx, mid, base, size * 0.55);" in brand
    for motto in ('FREEDOM IS A TRAP', 'KEEPS YOU IN LINE', 'NIGHT VISIONARY'):
        assert f"motto: '{motto}'" in brand
    assert brand.count('drawCursor(ctx,') >= 2
    # every visible LEVIBOTS is lower case now
    for f in (('ux', 'robot.js'), ('shared', 'lab_common.js'), ('ux', 'robot_script.js'), ('shared', 'robot_shelf.js')):
        assert not re.search(r'(?<![A-Za-z_])LEVIBOTS(?![A-Za-z_])', _read(*f)), f


def test_anti_and_stokes_are_red_and_blue_and_speak_in_their_colours():
    robots = _read('shared', 'lab_robots.js')
    assert 'const shell = s < 0 ? redShell : blueShell;' in robots and 'frostShell' not in robots
    script = _read('ux', 'robot_script.js')
    assert 'Stokes: “We tunnelled in!” Anti: “We used the door. He just likes saying that.”' in script
    assert 'confusing' in script
    css = _read('ux', 'ux.css')
    assert '.ux-robot-bubble .spk-anti' in css and '.ux-robot-bubble .spk-stokes' in css


@needs_node
def test_speaker_lines_are_coloured():
    robot = json.dumps(str(STATIC_DIR / 'ux' / 'robot.js'))
    out = _node(f"""
    globalThis.window = globalThis; globalThis.document = {{ createElement: () => ({{ style: {{}} }}) }};
    const m = await import({robot});
    console.log(JSON.stringify(m.speakersHTML('Anti: “Cold.” Stokes: “Hot.” Both: “Correlated.”')));
    """)
    assert out.count('<span class="spk spk-anti"><b>Anti:</b> “Cold.”</span>') == 1
    assert 'spk-stokes' in out and 'spk-both' in out
