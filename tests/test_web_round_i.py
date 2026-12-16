"""
Round I of the web labs: the logo themes, |levisim> becoming |levilabs> on the landing page, the
robots' shows (Ali's face and rail, Quentin's cables and jolt, Anti & Stokes as a spin-1/2), the
levibots box and the timetable.
"""

import json
import shutil
import subprocess
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
STATIC = ROOT / 'levisim' / 'web' / 'static'
NODE = shutil.which('node')
needs_node = pytest.mark.skipif(NODE is None, reason='node is not installed')
# the robots are three.js models: these need the three package too (./node_modules/three, as round E's)
needs_three = pytest.mark.skipif(NODE is None or not (ROOT / 'node_modules' / 'three').exists(), reason='needs node and three')


def _node(script):
    res = subprocess.run([NODE, '--input-type=module', '-e', script], capture_output=True, text=True, check=True, cwd=ROOT)
    return json.loads(res.stdout.strip().splitlines()[-1])


def test_logo_themes_blend_smoothly_in_oklab():
    sys.path.insert(0, str(ROOT / 'docs' / 'brand'))
    try:
        import make_lab_logos as L
    finally:
        sys.path.pop(0)
    pal = L.THEMES['soft-spectrum']['v']
    # the ends are the palette's own colours, and neighbouring samples change only a little
    assert L.smooth(pal, 0) == pal[0][1] and L.smooth(pal, 1) == pal[-1][1]
    samples = [L._oklab(L.smooth(pal, i / 200)) for i in range(201)]
    steps = [sum((a - b) ** 2 for a, b in zip(p, q)) ** 0.5 for p, q in zip(samples, samples[1:])]
    assert max(steps) < 0.02
    for theme in L.THEMES:
        svg = L.themed_word('levilabs', theme, True)
        assert f'url(#lv-cursor)' in svg and ('id="lv-bloom"' in svg) == (L.THEMES[theme]['bloom'] > 0), theme


def test_landing_logo_lifts_sim_away_and_lowers_labs_in():
    page = (STATIC / 'index.html').read_text(encoding='utf-8')
    for pid in ('lgd', 'lgl'):
        start = page.index(f'<svg id="{pid}"')
        svg = page[start:page.index('</svg>', start)]
        assert svg.count('class="lg-out ') == 3 and svg.count('class="lg-in ') == 4   # s ı m out; l a b s in
        assert 'class="lg-slide"' in svg and f'.play #{pid} .lg-slide {{ transform: translateX(' in svg
        assert 'prefers-reduced-motion' in svg


@needs_three
def test_robot_shows_ali_quentin_and_the_twins():
    shelf = json.dumps(str(STATIC / 'shared' / 'robot_shelf.js'))
    out = _node("""
    globalThis.document = { createElement: () => ({ width: 4, height: 4, style: {}, getContext: () => null }) };
    globalThis.window = { devicePixelRatio: 1, addEventListener() {} };
    const S = await import(""" + shelf + """);
    const g = S.createRobotShelf();
    const slots = g.userData.slots;
    const find = (key) => Object.values(slots).find(s => s.key === key);
    // Ali: runs along his rail, and pulls more than one face
    const ali = find('gantryBot');
    const trolleyX = new Set(), faces = new Set();
    for (let i = 0; i <= 80; i++) {
      S.showOff(ali, i * 0.1, 1); ali.robot.userData.tick(i * 0.1);
      faces.add(ali.robot.userData.state.face);
      ali.robot.traverse(o => { if (o.isGroup && o.children.length > 10 && Math.abs(o.position.x) > 0) trolleyX.add(Math.round(o.position.x * 10)); });
    }
    // Quentin: his cable is redrawn as his hand comes up, and the jolt when it clicks in
    const q = find('quadBot');
    const live = []; q.robot.traverse(o => { if (o.isMesh && o.userData.live) live.push(o); });
    q.robot.userData.state.plug = 0; q.robot.userData.tick(1); const g0 = live[0].geometry;
    q.robot.userData.state.plug = 1; q.robot.userData.tick(1.1); const g1 = live[0].geometry;
    let shock = 0; for (let i = 0; i <= 80; i++) { S.showOff(q, i * 0.05, 1); shock = Math.max(shock, q.robot.userData.state.shock); }
    // the twins: one turn of the top half carries the heads half round (swapped), two turns home
    const tw = find('twinToneBot');
    const at = (p) => { S.showOff(tw, p, 1); const s = tw.robot.userData.state; return { spin: s.spin, swap: s.swap, top: s.top }; };
    let minTop = 1; for (let i = 0; i <= 120; i++) minTop = Math.min(minTop, at(1 + i * 0.07).top);
    console.log(JSON.stringify({ rail: trolleyX.size, faces: faces.size, live: live.length, redrawn: g0 !== g1,
      shock, mid: at(1 + 0.2 + 3.4 / 2), end: at(1 + 3.7), swappedLater: at(1 + 5.5), minTop }));
    """)
    assert out['rail'] > 5 and out['faces'] >= 4
    assert out['live'] == 2 and out['redrawn'] and out['shock'] > 0.9
    assert abs(out['mid']['spin'] - 2 * 3.14159) < 0.05 and abs(out['mid']['swap'] - 3.14159) < 0.05
    assert abs(out['end']['spin'] - 4 * 3.14159) < 0.05 and abs((out['end']['swap'] % (2 * 3.14159))) < 0.05
    assert abs(out['swappedLater']['swap'] - 3.14159) < 0.01 and out['minTop'] < 0.05


def test_levibots_box_and_the_timetable():
    common = (STATIC / 'shared' / 'lab_common.js').read_text(encoding='utf-8')
    assert "box.className = 'topbar-group topbar-bots';" in common
    timetable = (STATIC / 'shared' / 'ga_timetable.js').read_text(encoding='utf-8')
    assert "title: 'Timetable'" in timetable and "label: 'Timetable'" in timetable and 'Door timetable' not in timetable
    assert 'beautiful data visualisation' in timetable


def test_g_wedge_a_logo_favicons_and_ident():
    sys.path.insert(0, str(ROOT / 'docs' / 'brand'))
    try:
        import make_ga_logo as GA
    finally:
        sys.path.pop(0)
    Gm = GA.geometry()
    # g and a stand the same ink gap from the wedge
    left = Gm['cone_c'][0] + Gm['dx'] - Gm['w'] / 2
    right = Gm['cone_c'][0] + Gm['dx'] + Gm['w'] / 2
    assert abs((left - Gm['gbox'][2]) - (Gm['abox'][0] - right)) < 1.0
    for tone in ('light', 'dark'):
        ident = (ROOT / 'docs' / 'ga' / 'brand' / f'ga_ident_{tone}.svg').read_text(encoding='utf-8')
        pid = 'idd' if tone == 'dark' else 'idl'
        # levisim's letters lift away, the v turns round into the wedge, |g∧a> grows, g and a drop in; it loops
        for part in ('lift', 'turn', 'grow', 'drop', 'stage'):
            assert f'@keyframes {pid}-{part} ' in ident and f'animation:{pid}-{part} 7.0s linear infinite both' in ident
        assert ident.count('class="lift ') == 6 and ident.count('class="drop ') == 2
        assert (ROOT / 'docs' / '_static' / 'brand' / 'idents' / f'ga_ident_{tone}.gif').is_file()
