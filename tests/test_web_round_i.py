"""
Round I of the web labs: the logo themes, |levisim> becoming |levilabs> on the landing page, the
robots' shows (Ali's face and rail, Quentin's cables and jolt, Anti & Stokes as a spin-1/2), the
levibots box and the timetable.
"""

import json
import re
import sys
from pathlib import Path
from xml.etree import ElementTree

import pytest
from conftest import NODE, node_json

ROOT = Path(__file__).resolve().parents[1]
STATIC = ROOT / 'levisim' / 'web' / 'static'
needs_node = pytest.mark.skipif(NODE is None, reason='node is not installed')
# the robots are three.js models: these need the three package too (./node_modules/three, as round E's)
needs_three = pytest.mark.skipif(NODE is None or not (ROOT / 'node_modules' / 'three').exists(), reason='needs node and three')


@pytest.fixture(scope='module')
def L():
    """docs/brand/make_lab_logos.py"""
    sys.path.insert(0, str(ROOT / 'docs' / 'brand'))
    try:
        import make_lab_logos
    finally:
        sys.path.pop(0)
    return make_lab_logos


def test_logo_themes_blend_smoothly_in_oklab(L):
    pal = L.THEMES['soft-spectrum']['v']
    # the ends are the palette's own colours, and neighbouring samples change only a little
    assert L.smooth(pal, 0) == pal[0][1] and L.smooth(pal, 1) == pal[-1][1]
    samples = [L._oklab(L.smooth(pal, i / 200)) for i in range(201)]
    steps = [sum((a - b) ** 2 for a, b in zip(p, q)) ** 0.5 for p, q in zip(samples, samples[1:])]
    assert max(steps) < 0.02
    for theme in L.THEMES:
        svg = L.themed_word('levilabs', theme, True)
        assert 'url(#lv-cursor)' in svg and ('id="lv-bloom"' in svg) == (L.THEMES[theme]['bloom'] > 0), theme


def _landing_logo(pid):
    """The landing page's logo as it stands in the page, for the dark ('lgd') or the light theme ('lgl')"""
    page = (STATIC / 'index.html').read_text(encoding='utf-8')
    start = page.index(f'<svg id="{pid}"')
    return page[start:page.index('</svg>', start) + len('</svg>')]


def _shown(drawing, clock, way):
    """
    The letters, the cursors and the ket that are there `clock` seconds after the pointer has arrived (`way` '--go') or
    left ('--back'), each as its extent in x
    """
    found = {'letters': [], 'cursors': [], 'ket': []}

    def walk(el, dx):
        kind = el.get('class', '')
        if el.tag.endswith('}defs') or el.get('filter'):   # (the light of the last cursor is a blurred copy of it)
            return
        if 'lg-in' in kind or 'lg-out' in kind:
            time = float(re.search(rf'{way}:([\d.]+)s', el.get('style')).group(1))
            under_the_pointer = (clock >= time) == (way == '--go')
            if under_the_pointer == ('lg-out' in kind):
                return
        moved = re.match(r'translate\((-?[\d.]+)\)', el.get('transform', ''))
        dx += float(moved.group(1)) if moved else 0
        if el.tag.endswith('}rect'):
            found['cursors'].append((float(el.get('x')) + dx, float(el.get('x')) + float(el.get('width')) + dx))
        elif el.tag.endswith('}path'):
            x = [float(x) + dx for x in re.findall(r'(-?[\d.]+) -?[\d.]+', el.get('d'))]
            found['ket' if el.get('fill') == 'none' else 'letters'].append((min(x), max(x)))
        for child in el:
            walk(child, dx)

    walk(drawing, 0.0)
    return found


@pytest.mark.parametrize('pid', ['lgd', 'lgl'])
def test_landing_logo_types_labs_with_one_cursor_right_behind_the_last_letter(L, pid):
    svg = _landing_logo(pid)
    assert L.B.same_drawing(svg, L.landing_logo_svg(dark=pid == 'lgd')), 'run: python docs/brand/make_lab_logos.py'
    drawing = ElementTree.fromstring(svg)
    counts = {}
    for way in ('--go', '--back'):
        counts[way] = []
        for i in range(125):
            now = _shown(drawing, 0.01 * i, way)
            last = max(right for _, right in now['letters'])
            (left, right), = now['cursors']
            bar, chevron = sorted(now['ket'])
            assert 0 < left - last < 40 and 30 < chevron[0] - right < 60 and bar[1] < min(now['letters'])[0], (way, i)
            if counts[way][-1:] != [len(now['letters'])]:
                counts[way].append(len(now['letters']))
    # levisim, levisi, levis, levi, levil, levila, levilab, levilabs, and the same way back
    assert counts['--go'] == [7, 6, 5, 4, 5, 6, 7, 8] == counts['--back'][::-1]


@pytest.mark.parametrize('pid', ['lgd', 'lgl'])
def test_landing_logo_cursor_flashes_three_times_and_rests_for_three_beats(pid):
    svg = _landing_logo(pid)
    length, wait = map(float, re.search(rf'animation: {pid}-rest ([\d.]+)s step-end ([\d.]+)s infinite', svg).groups())
    frames = re.search(rf'@keyframes {pid}-rest {{ (.*?) {{ opacity: 0; }} (.*?) {{ opacity: 1; }} }}', svg).groups()
    off, on = ([length * float(t) / 100 for t in part.replace('%', '').split(',')] for part in frames)
    beat = length / 6
    assert off == pytest.approx([0, beat, 2 * beat], abs=1e-3)
    assert on == pytest.approx([beat / 2, 3 * beat / 2, 5 * beat / 2], abs=1e-3)
    # not before 'sim' is typed back, and not under the pointer
    assert wait > max(float(t) for t in re.findall(r'--back:([\d.]+)s', svg))
    assert f'a:is(:hover, :focus-visible) > #{pid} .lg-rest {{ animation: none; }}' in svg


@needs_three
def test_robot_shows_ali_quentin_and_the_twins():
    shelf = json.dumps(str(STATIC / 'shared' / 'robot_shelf.js'))
    out = node_json("""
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
