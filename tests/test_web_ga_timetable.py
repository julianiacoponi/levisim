"""The timetable on the labs' door (shared/ga_timetable.js) and the page it links to (docs/ga):
every seminar is a scene of the page, every lab has at least one, and the page links back to labs
that exist."""

import json
import re
import shutil
import subprocess
from pathlib import Path

import pytest

from levisim.web.server import STATIC_DIR

NODE = shutil.which('node')
REPO = Path(__file__).resolve().parents[1]
PAGE = REPO / 'docs' / 'ga' / 'index.html'
LABS = ['free_space_tweezer', 'coherent_scattering_cavity', 'paul_trap', 'magnetic_trap', 'two_tone_entanglement', 'dark_focus_tweezer']


def _timetable():
    script = f"import({json.dumps((STATIC_DIR / 'shared' / 'ga_timetable.js').as_uri())}).then(m => " \
             "console.log(JSON.stringify({ scenes: m.GA_SCENES, times: m.GA_SCENES.map((s, i) => m.seminarTime(i)), " \
             "byLab: Object.fromEntries(" + json.dumps(LABS) + ".map(l => [l, m.scenesFor(l).map(s => s.id)])), " \
             "site: m.gaUrl('libration', { protocol: 'https:', origin: 'https://example.org', pathname: '/levisim/labs/paul_trap/index.html' }), " \
             "local: m.gaUrl('libration', { protocol: 'http:', origin: 'http://localhost:8000', pathname: '/paul_trap/' }), " \
             "page: m.gaUrl('', null) })))"
    out = subprocess.run([NODE, '--input-type=module', '-e', script], capture_output=True, text=True, timeout=60)
    assert out.returncode == 0, out.stderr
    return json.loads(out.stdout)


@pytest.mark.skipif(NODE is None, reason='needs node')
def test_every_seminar_is_a_scene_of_the_page_and_every_lab_has_one():
    got = _timetable()
    ids = [s['id'] for s in got['scenes']]
    sections = re.findall(r'<section class="scene" id="([a-z-]+)">', PAGE.read_text(encoding='utf-8'))
    assert ids == sections and len(ids) == 10
    assert got['times'][0] == '09:00' and got['times'][-1] == '13:30'
    for lab in LABS:
        assert got['byLab'][lab], lab
    assert {lab for s in got['scenes'] for lab in s['labs']} <= set(LABS)


@pytest.mark.skipif(NODE is None, reason='needs node')
def test_links_are_relative_on_the_published_site_and_absolute_elsewhere():
    got = _timetable()
    assert got['site'] == 'https://example.org/levisim/ga/index.html#libration'
    assert got['local'] == 'https://julianiacoponi.github.io/levisim/ga/index.html#libration'
    assert got['page'] == 'https://julianiacoponi.github.io/levisim/ga/index.html'


def test_the_room_tapes_the_timetable_to_the_door_and_the_page_links_back():
    room = (STATIC_DIR / 'shared' / 'lab_room.js').read_text(encoding='utf-8')
    assert "from './ga_timetable.js';" in room
    assert "sheetMesh.name = 'timetable:sheet';" in room and 'connectTimetable(surroundings, app)' in room
    assert 'registerPlace({ ...TIMETABLE_PLACE' in room
    assert '.timetable-sheet' in (STATIC_DIR / 'shared' / 'lab_ui.css').read_text(encoding='utf-8')
    linked = set(re.findall(r'https://julianiacoponi\.github\.io/levisim/labs/([a-z_]+)/index\.html', PAGE.read_text(encoding='utf-8')))
    assert linked and linked <= set(LABS)
    for lab in linked:
        assert (STATIC_DIR / lab / 'index.html').exists()
