"""Tests of the lab room's second round: the whiteboard visitors draw on (shared/whiteboard_draw.js),
the PAPERS in-tray (shared/paper_inbox.js), the places they add to the toolbar's Go to menu
(window.levisimPlaces), the stickers on the back of the monitor (shared/monitor_screen.js), and the
vacuum line from the pump station under the table to the experiment (shared/lab_room.js).
Each lab's real scene is built in node (tests/web_scene_harness.py), with a small fake DOM where the
whiteboard's tools need one."""

import re

import pytest

import test_web_cables as cables_test
import web_scene_harness as harness
from levisim.web.server import STATIC_DIR

LABS = ('free_space_tweezer', 'coherent_scattering_cavity', 'paul_trap', 'magnetic_trap', 'two_tone_entanglement',
        'dark_focus_tweezer')
needs_node = pytest.mark.skipif(not harness.available(), reason='node or the three package (LEVISIM_THREE_DIR) not available')

# A fake DOM with elements that hold children, attributes, classes and listeners, and a 2D context
# that records what is drawn (with the stroke style and width at the time), for the whiteboard.
FAKE_DOM = r"""
const listeners = new WeakMap();
const mkEl = (tag) => {
  const el = {
    tagName: String(tag).toUpperCase(), children: [], parentNode: null, style: {}, attrs: {}, textContent: '', className: '', id: '',
    title: '', type: '',
    classList: {
      _s: new Set(),
      add(...c) { c.forEach(x => this._s.add(x)); }, remove(...c) { c.forEach(x => this._s.delete(x)); },
      toggle(c, on) { const v = on === undefined ? !this._s.has(c) : on; if (v) this._s.add(c); else this._s.delete(c); return v; },
      contains(c) { return this._s.has(c); },
    },
    setAttribute(k, v) { this.attrs[k] = String(v); }, getAttribute(k) { return this.attrs[k] ?? null; },
    appendChild(c) { c.parentNode = this; this.children.push(c); return c; },
    append(...cs) { cs.forEach(c => this.appendChild(c)); },
    remove() { if (this.parentNode) { const p = this.parentNode; p.children = p.children.filter(c => c !== this); this.parentNode = null; } },
    contains(x) { for (let n = x; n; n = n.parentNode) if (n === this) return true; return false; },
    addEventListener(type, fn) { if (!listeners.has(this)) listeners.set(this, {}); const m = listeners.get(this); (m[type] = m[type] || []).push(fn); },
    removeEventListener() {},
    dispatch(type, ev = {}) { const m = listeners.get(this) || {}; for (const fn of m[type] || []) fn({ type, target: this, preventDefault() {}, stopPropagation() {}, ...ev }); },
    click() { this.dispatch('click'); },
    setPointerCapture() {}, releasePointerCapture() {},
    getBoundingClientRect: () => ({ left: 0, top: 0, width: 1440, height: 900, right: 1440, bottom: 900 }),
    querySelectorAll(sel) { const out = []; const walk = (n) => { for (const c of n.children) { if (matches(c, sel)) out.push(c); walk(c); } }; walk(this); return out; },
  };
  return el;
};
const matches = (el, sel) => {
  const m = /^\[data-([\w-]+)(?:="([^"]*)")?\]$/.exec(sel);
  if (m) return el.attrs[`data-${m[1]}`] !== undefined && (m[2] === undefined || el.attrs[`data-${m[1]}`] === m[2]);
  if (sel.startsWith('.')) return String(el.className).split(/\s+/).includes(sel.slice(1));
  return el.tagName === sel.toUpperCase();
};
const fakeDoc = { createElement: mkEl, head: mkEl('head'), body: mkEl('body'), getElementById: () => null };
const recorder = () => {
  const log = [];
  const state = { strokeStyle: '#000', fillStyle: '#000', lineWidth: 1, globalCompositeOperation: 'source-over' };
  const ctx = new Proxy(state, {
    get(t, k) {
      if (k in t) return t[k];
      if (k === 'log') return log;
      if (k === 'measureText') return (s) => ({ width: 7 * String(s).length });
      if (k === 'createLinearGradient' || k === 'createRadialGradient') return () => ({ addColorStop() {} });
      return (...args) => { log.push({ op: String(k), args, strokeStyle: t.strokeStyle, fillStyle: t.fillStyle, lineWidth: t.lineWidth }); };
    },
    set(t, k, v) { t[k] = v; return true; },
  });
  return ctx;
};
// the storages must never be touched
const touched = [];
const storage = (name) => new Proxy({}, { get(_, k) { touched.push(`${name}.${String(k)}`); return () => null; } });
Object.defineProperty(globalThis, 'localStorage', { value: storage('localStorage'), configurable: true });
Object.defineProperty(globalThis, 'sessionStorage', { value: storage('sessionStorage'), configurable: true });
"""


def test_places_drawing_and_stickers_are_wired_in_the_sources():
    room = (STATIC_DIR / 'shared' / 'lab_room.js').read_text(encoding='utf-8')
    draw = (STATIC_DIR / 'shared' / 'whiteboard_draw.js').read_text(encoding='utf-8')
    monitor = (STATIC_DIR / 'shared' / 'monitor_screen.js').read_text(encoding='utf-8')
    # the drawing lives in memory only: never in a storage, so it is gone when the visitor comes back
    for src in (room, draw):
        assert 'localStorage' not in src.replace("localStorage or\n", '') and 'sessionStorage' not in src.replace('sessionStorage):', '')
    assert re.search(r"^const boards = new Map\(\);", draw, flags=re.M)
    assert "registerPlace({ ...WHITEBOARD_PLACE, run: () => openWhiteboard(group) });" in room
    assert "id: 'papers', label: 'Papers tray', order: 40, run: () => openPapers()," in room
    assert "export const WHITEBOARD_PLACE = { id: 'whiteboard', label: 'Whiteboard', order: 50 };" in draw
    assert "(window.levisimPlaces = window.levisimPlaces || [])" in draw
    # pointer events cover mouse, pen and touch; the overlay stops the page from scrolling under a finger
    for ev in ('pointerdown', 'pointermove', 'pointerup', 'pointercancel'):
        assert f"overlay.addEventListener('{ev}'" in draw
    assert 'touch-action: none' in draw
    # new font sizes follow the text-size menu
    for size in re.findall(r'font(?:-size)?:[^;]*?(\d+px)', draw.split('const CSS = `')[1].split('`;')[0]):
        pass
    css = draw.split('const CSS = `')[1].split('`;')[0]
    assert not re.search(r'font-size:\s*\d', css) and not re.search(r'font:\s*\d{3}\s+\d', css)
    assert "this.backStickers = createBackStickers(width, height, 0.18);" in monitor


_PROBE = FAKE_DOM + r"""
const room = app.backdrop.userData.surroundings;
const R = await import(SHARED_DIR + 'lab_room.js');
const WB = await import(SHARED_DIR + 'whiteboard_draw.js');
const PI = await import(SHARED_DIR + 'paper_inbox.js');
const within = (o, g) => { for (let p = o; p; p = p.parent) if (p === g) return true; return false; };
const visible = (o) => { for (let p = o; p; p = p.parent) if (!p.visible) return false; return true; };

// --- places in the Go to menu
const places = globalThis.levisimPlaces || [];
out.places = places.map(p => ({ id: p.id, label: p.label, order: p.order, run: typeof p.run, view: p.view || null }));
globalThis.__EVENTS__ = [];
places.find(p => p.id === 'papers').run();
out.papersEvents = globalThis.__EVENTS__.slice();

// --- the hover controls, once the lab has published its handle
const cam0 = new THREE.PerspectiveCamera(); cam0.position.set(...bookmarks.bench.pos); cam0.updateMatrixWorld();
globalThis.__LEVISIM_LAB__ = { key: LAB, sceneApp: app };
app.scene.onBeforeRender(app.renderer, app.scene, cam0);
const wb = room.userData.whiteboard;
const wbItem = app.diegetic.items.find(it => it.object === wb.mesh);
out.wbItem = wbItem ? { title: wbItem.title, outline: wbItem.highlightRing === wb.outline } : null;

// --- the whiteboard: open from the Go to menu, draw, rub out, clear, restore, close, reopen
const board = wb.board;
const ctx = recorder();
board.ctx = ctx;
out.boardSize = [board.canvas.width, board.canvas.height];
out.printedAtStart = board.edited === false;
globalThis.document = fakeDoc;
const startPos = app.camera.position.toArray(), startTarget = app.controls.target.toArray();
places.find(p => p.id === 'whiteboard').run();
const session = wb.session;
out.opened = session && session.isOpen;
out.overlay = fakeDoc.body.children.length;
const overlay = session.overlay;
out.buttons = {
  colours: overlay.querySelectorAll('[data-tool="pen"]').length,
  sizes: overlay.querySelectorAll('[data-size]').length,
  eraser: overlay.querySelectorAll('[data-tool="erase"]').length,
  actions: overlay.querySelectorAll('[data-action]').map(b => b.attrs['data-action']),
};
out.controlsDisabled = app.controls.enabled === false;
const view = WB.boardView(wb.mesh, { fov: app.camera.fov });
out.flyTo = app.diegetic.camAnim ? app.diegetic.camAnim.endPos.toArray().map(v => +v.toFixed(3)) : null;
out.boardViewPos = view.pos.map(v => +v.toFixed(3));
// the camera as it is once it has flown in
app.camera.position.set(...view.pos); app.camera.lookAt(new THREE.Vector3(...view.target)); app.camera.updateMatrixWorld();
const toScreen = (u, v) => {
  wb.mesh.geometry.computeBoundingBox(); const bb = wb.mesh.geometry.boundingBox;
  const p = new THREE.Vector3(bb.min.x + (bb.max.x - bb.min.x) * u, bb.min.y + (bb.max.y - bb.min.y) * v, 0).applyMatrix4(wb.mesh.matrixWorld).project(app.camera);
  return { clientX: (p.x + 1) / 2 * 1440, clientY: (1 - p.y) / 2 * 900, pointerId: 1 };
};
const strokesSince = (n) => ctx.log.slice(n).filter(e => e.op === 'stroke' || e.op === 'fill');
let n0 = ctx.log.length;
overlay.dispatch('pointerdown', toScreen(0.25, 0.5));
overlay.dispatch('pointermove', toScreen(0.35, 0.55));
overlay.dispatch('pointermove', toScreen(0.45, 0.6));
overlay.dispatch('pointerup', { pointerId: 1 });
const pen = strokesSince(n0);
const firstMove = ctx.log.slice(n0).find(e => e.op === 'arc' || e.op === 'moveTo');
out.pen = { n: pen.length, styles: [...new Set(pen.map(e => e.op === 'fill' ? e.fillStyle : e.strokeStyle))], widths: [...new Set(pen.filter(e => e.op === 'stroke').map(e => e.lineWidth))],
  start: firstMove ? firstMove.args.slice(0, 2).map(v => Math.round(v)) : null };
out.editedAfterPen = board.edited;
// a red bold marker, then the eraser over the printed diagram
overlay.querySelectorAll('[data-colour="red"]')[0].click();
overlay.querySelectorAll('[data-size="bold"]')[0].click();
n0 = ctx.log.length;
overlay.dispatch('pointerdown', toScreen(0.6, 0.3)); overlay.dispatch('pointermove', toScreen(0.7, 0.3)); overlay.dispatch('pointerup', { pointerId: 1 });
out.red = [...new Set(strokesSince(n0).filter(e => e.op === 'stroke').map(e => `${e.strokeStyle}/${e.lineWidth}`))];
overlay.querySelectorAll('[data-tool="erase"]')[0].click();
out.eraserOn = overlay.querySelectorAll('[data-tool="erase"]')[0].classList.contains('on');
n0 = ctx.log.length;
overlay.dispatch('pointerdown', toScreen(0.2, 0.7)); overlay.dispatch('pointermove', toScreen(0.5, 0.7)); overlay.dispatch('pointerup', { pointerId: 1 });
out.erase = [...new Set(strokesSince(n0).filter(e => e.op === 'stroke').map(e => `${e.strokeStyle}/${e.lineWidth}`))];
// a pointer off the board draws nothing
n0 = ctx.log.length;
overlay.dispatch('pointerdown', { clientX: 2, clientY: 2, pointerId: 2 });
out.offBoard = strokesSince(n0).length;
// clear, and restore the lab's own board
n0 = ctx.log.length;
overlay.querySelectorAll('[data-action="clear"]')[0].click();
out.clear = ctx.log.slice(n0).filter(e => e.op === 'fillRect').map(e => `${e.fillStyle} ${e.args.join(',')}`);
globalThis.__TEXTS__ = [];
n0 = ctx.log.length;
overlay.querySelectorAll('[data-action="restore"]')[0].click();
out.restoreFill = ctx.log.slice(n0).filter(e => e.op === 'fillRect').map(e => `${e.fillStyle} ${e.args.join(',')}`)[0];
out.restoreTexts = globalThis.__TEXTS__.length + ctx.log.slice(n0).filter(e => e.op === 'fillText').length;
out.editedAfterRestore = board.edited;
// draw again, then Done: the tools go, the camera flies back to where it was
overlay.dispatch('pointerdown', toScreen(0.5, 0.5)); overlay.dispatch('pointerup', { pointerId: 1 });
const logLength = ctx.log.length;
overlay.querySelectorAll('[data-action="done"]')[0].click();
out.closed = !session.isOpen && fakeDoc.body.children.length === 0 && app.controls.enabled === true;
out.flyBack = app.diegetic.camAnim ? app.diegetic.camAnim.endPos.toArray().map(v => +v.toFixed(3)) : null;
out.startPos = startPos.map(v => +v.toFixed(3));
// reopen: the same board, with the drawing still on it (nothing redrawn over it)
places.find(p => p.id === 'whiteboard').run();
out.reopened = session.isOpen && wb.session === session && session.board === board && board.edited === true && ctx.log.length === logLength;
session.close();
// a rebuilt room in the same visit shows the same board
const again = R.buildLabSurroundings({ lab: LAB });
out.sameBoardAfterRebuild = again.userData.whiteboard.board === board && again.userData.whiteboard.mesh.material.map === board.texture && board.edited === true;
out.storageTouched = touched;
"""


_cache = {}


def _scene(lab):
    if lab not in _cache:
        _cache[lab] = harness.run(lab, _PROBE)
    return _cache[lab]


@needs_node
@pytest.mark.parametrize('lab', LABS)
def test_whiteboard_and_papers_tray_are_places_in_the_go_to_menu(lab):
    out = _scene(lab)
    places = {p['id']: p for p in out['places']}
    assert len(places) == len(out['places']), 'place ids are unique'
    assert places['whiteboard']['label'] == 'Whiteboard' and places['whiteboard']['order'] == 50 and places['whiteboard']['run'] == 'function'
    pt = places['papers']
    assert pt['label'] == 'Papers tray' and pt['order'] == 40 and pt['run'] == 'function'
    assert len(pt['view']['pos']) == 3 and len(pt['view']['target']) == 3
    assert out['papersEvents'] == ['levisim:open-papers']
    assert out['wbItem'] == {'title': 'Whiteboard — click to draw', 'outline': True}


@needs_node
@pytest.mark.parametrize('lab', LABS)
def test_whiteboard_draws_rubs_out_clears_restores_and_keeps_the_drawing_in_a_visit(lab):
    out = _scene(lab)
    assert out['boardSize'] == [1024, 512] and out['printedAtStart']
    assert out['opened'] and out['overlay'] == 1 and out['controlsDisabled']
    assert out['buttons'] == {'colours': 4, 'sizes': 3, 'eraser': 1, 'actions': ['clear', 'restore', 'done']}
    assert out['flyTo'] == out['boardViewPos']
    # the default black medium marker, starting where the pointer went down (a quarter across, half down)
    assert out['pen']['n'] >= 2 and out['pen']['styles'] == ['#111827'] and out['pen']['widths'] == [8]
    assert abs(out['pen']['start'][0] - 256) <= 3 and abs(out['pen']['start'][1] - 256) <= 3
    assert out['editedAfterPen']
    assert out['red'] == ['#dc2626/14']
    # the eraser paints the clean board's colour, wide, over anything, the printed diagram included
    assert out['eraserOn'] and out['erase'] == ['#f7f8f8/42']
    assert out['offBoard'] == 0
    assert out['clear'] == ['#f7f8f8 0,0,1024,512']
    assert out['restoreFill'] == '#f7f8f8 0,0,1024,512' and out['restoreTexts'] > 3 and out['editedAfterRestore'] is False
    assert out['closed'] and out['flyBack'] == out['startPos']
    assert out['reopened'] and out['sameBoardAfterRebuild']
    # the room only reads (the trophy podium reads which missions are done); it never writes
    assert all(k == 'localStorage.getItem' for k in out['storageTouched']), out['storageTouched']


@needs_node
def test_whiteboard_starts_afresh_on_a_new_visit():
    """A new page (a new node process here) starts from the lab's printed board"""
    probe = FAKE_DOM + r"""
    const wb = app.backdrop.userData.surroundings.userData.whiteboard;
    out.edited = wb.board.edited; out.session = wb.session;
    """
    first = _scene('paul_trap')
    assert first['reopened']
    fresh = harness.run('paul_trap', probe)
    assert fresh == {'edited': False, 'session': None}


_TRAY_PROBE = r"""
const room = app.backdrop.userData.surroundings;
const inbox = room.userData.paperInbox;
const PI = await import(SHARED_DIR + 'paper_inbox.js');
inbox.updateMatrixWorld(true);
const plastic = inbox.children.find(o => o.isMesh && o.material.name === 'inbox-tray');
out.plastic = plastic ? { transparent: plastic.material.transparent, opacity: plastic.material.opacity } : null;
// the shape, in the tray's own frame: tall at the back, low at the front, with a scooped notch
const P = plastic.geometry.attributes.position, D = inbox.userData.depth || PI.INBOX_SIZE.depth, W = PI.INBOX_SIZE.width;
let back = 0, frontSide = 0, frontMid = 0;
for (let i = 0; i < P.count; i++) {
  const x = P.getX(i), y = P.getY(i), z = P.getZ(i);
  if (z < -D / 2 + 0.05) back = Math.max(back, y);
  if (z > D / 2 - 0.06 && Math.abs(x) > 0.3) frontSide = Math.max(frontSide, y);
  if (z > D / 2 - 0.06 && Math.abs(x) < 0.05) frontMid = Math.max(frontMid, y);
}
out.heights = { back: +back.toFixed(3), frontSide: +frontSide.toFixed(3), frontMid: +frontMid.toFixed(3) };
const label = inbox.userData.label;
const n = new THREE.Vector3(0, 0, 1).transformDirection(label.matrixWorld);
out.labelFacesRoom = n.z > 0.9;
out.labelText = globalThis.__TEXTS__.includes('PAPERS');
out.stacks = inbox.userData.papers.length;
out.drawCalls = 0; inbox.traverse(o => { if (o.isMesh) out.drawCalls++; });
"""


@needs_node
@pytest.mark.parametrize('lab', LABS)
def test_papers_tray_is_a_translucent_office_in_tray_labelled_papers(lab):
    out = harness.run(lab, _TRAY_PROBE)
    assert out['plastic']['transparent'] and 0.4 < out['plastic']['opacity'] < 0.9
    h = out['heights']
    assert h['back'] > 0.3 and h['frontSide'] < 0.2 and h['back'] > 1.6 * h['frontSide']      # sides sweep down
    assert h['frontMid'] < h['frontSide'] - 0.05                                            # the scooped notch
    assert out['labelFacesRoom'] and out['labelText']
    assert out['stacks'] >= 1
    assert out['drawCalls'] <= 6 + 2 * out['stacks']


_STICKER_PROBE = r"""
const mon = app.monitor;
mon.group.updateMatrixWorld(true);
const decal = mon.backStickers;
out.name = decal.name;
const n = new THREE.Vector3(0, 0, 1).transformDirection(decal.matrixWorld);
const ns = new THREE.Vector3(0, 0, 1).transformDirection(mon.screenMesh.matrixWorld);
out.dot = +n.dot(ns).toFixed(3);
out.localZ = +decal.position.z.toFixed(3);
out.frontSide = decal.material.side === THREE.FrontSide;
const c = new THREE.Vector3().setFromMatrixPosition(decal.matrixWorld);
const bench = new THREE.Vector3(...bookmarks.bench.pos);
out.facesAwayFromBench = n.dot(bench.clone().sub(c)) < 0;
// from behind the monitor, the decal is the first thing a ray to its centre (and to points on it) meets
const behind = c.clone().addScaledVector(n, 5).add(new THREE.Vector3(0, 0.5, 0));
const solid = []; app.scene.traverse(o => { if (o.isMesh) solid.push(o); });
const rc = new THREE.Raycaster();
let seen = 0, total = 0;
decal.geometry.computeBoundingBox(); const bb = decal.geometry.boundingBox;
for (const u of [0.2, 0.5, 0.8]) for (const v of [0.25, 0.5, 0.75]) {
  const p = new THREE.Vector3(bb.min.x + (bb.max.x - bb.min.x) * u, bb.min.y + (bb.max.y - bb.min.y) * v, 0).applyMatrix4(decal.matrixWorld);
  rc.set(behind, p.clone().sub(behind).normalize()); rc.far = p.distanceTo(behind) + 0.01;
  const hit = rc.intersectObjects(solid, false)[0];
  total++; if (hit && hit.object === decal) seen++;
}
out.seenFromBehind = [seen, total];
// from the bench camera, the screen is in front of it: a ray to the decal's centre meets the monitor first
rc.set(bench, c.clone().sub(bench).normalize()); rc.far = c.distanceTo(bench) + 0.01;
const first = rc.intersectObjects(solid, false)[0];
out.benchHitsDecal = first ? first.object === decal : null;
// nothing else of the stickers is on the monitor's front
out.decals = []; mon.group.traverse(o => { if (o.isMesh && o.material && o.material.name === 'monitor-stickers') out.decals.push(o.name); });
out.texts = ['|levisim⟩', 'SIX LABS', 'levisim'].filter(t => globalThis.__TEXTS__.includes(t));
out.allTexts = globalThis.__TEXTS__.slice();
const { LEVIBOT_CARDS } = await import(SHARED_DIR + 'levibots_brand.js');
out.card = LEVIBOT_CARDS[LAB];
"""


@needs_node
@pytest.mark.parametrize('lab', LABS)
def test_monitor_has_levisim_and_levibot_stickers_on_its_back_only(lab):
    out = harness.run(lab, _STICKER_PROBE)
    assert out['name'] == 'monitor:back-stickers' and out['decals'] == ['monitor:back-stickers']
    assert out['dot'] < -0.99 and out['localZ'] < -0.18 and out['frontSide']
    assert out['facesAwayFromBench'] and out['benchHitsDecal'] is False
    assert out['seenFromBehind'][0] >= 8
    # the logo, the six labs, and the lab's own robot twice (a badge and a label); no |levisim⟩ any more
    assert out['texts'] == ['SIX LABS', 'levisim']
    card = out['card']
    assert card['name'].upper() in out['allTexts'] and card['motto'] in out['allTexts']
    # the label's name in a ket, |name█⟩, with levisim's red cursor before the ⟩
    name = card['name'].lower().replace(' & ', '&')
    assert f'|{name}' in out['allTexts'] and '⟩' in out['allTexts']


_VACUUM_PROBE = 'const CHECK_ROOM = true;\n' + cables_test.PROBE + r"""
const vl = room.userData.vacuumLine;
out.valve = vl.valve;
const vp = new THREE.Vector3().setFromMatrixPosition(vl.port.matrixWorld);
out.valvePort = vp.toArray().map(v => +v.toFixed(3));
if (app.chamber) { const b = new THREE.Box3().setFromObject(app.chamber); out.chamber = [b.min.toArray(), b.max.toArray()]; }
out.vacuum = out.cables.filter(c => /^(vacuum-|under-table)/.test(c.from) || /^(vacuum-|under-table)/.test(c.to));
delete out.cables;
"""


@needs_node
@pytest.mark.parametrize('lab', LABS)
def test_vacuum_line_runs_from_the_pump_station_under_the_table_to_the_experiment(lab):
    out = harness.run(lab, _VACUUM_PROBE, timeout=600)
    pairs = [(c['from'], c['to']) for c in out['vacuum']]
    assert pairs == [('vacuum-cross:test-line', 'test-chamber:port'), ('vacuum-cross:main-line', 'vacuum-line:elbow-1-in'),
                     ('vacuum-line:elbow-1-out', 'vacuum-line:elbow-2-in'), ('vacuum-line:elbow-2-out', 'under-table:valve')] \
        or sorted(pairs) == sorted([('vacuum-cross:test-line', 'test-chamber:port'), ('vacuum-cross:main-line', 'vacuum-line:elbow-1-in'),
                                    ('vacuum-line:elbow-1-out', 'vacuum-line:elbow-2-in'), ('vacuum-line:elbow-2-out', 'under-table:valve')])
    problems = [f"{c['from']} -> {c['to']}: {p}" for c in out['vacuum'] for p in c['problems']]
    assert not problems, '\n'.join(problems)
    x, y, z = out['valvePort']
    assert y < -0.56 - 0.5                                       # under the table's top
    if out['valve']['chamber']:
        (x0, _, z0), (x1, _, z1) = out['chamber']
        assert x0 + 0.5 < x < x1 - 0.5 and z0 + 0.5 < z < z1 - 0.5, (out['valvePort'], out['chamber'])
    else:
        assert lab == 'dark_focus_tweezer' and 'chamber' not in out


_ROOM_ON_BENCH_PROBE = r"""
const RB = await import(SHARED_DIR + '../ux/robot.js');
const room = app.backdrop.userData.surroundings;
const inbox = room.userData.paperInbox;
const within = (o, g) => { for (let p = o; p; p = p.parent) if (p === g) return true; return false; };
const layout = RB.benchLayout(app);
const roomBoxes = [];
room.traverse(o => { if (o.isMesh && !(inbox && within(o, inbox))) roomBoxes.push([o.material.name || o.name, new THREE.Box3().setFromObject(o)]); });
out.onBench = [];
for (const ob of layout.obstacles) {
  for (const [name, b] of roomBoxes) if (b.equals(ob.box)) out.onBench.push([name, b.min.toArray(), b.max.toArray()]);
}
"""


@needs_node
@pytest.mark.parametrize('lab', LABS)
def test_no_room_object_but_the_papers_tray_stands_on_the_bench(lab):
    """The robot's planner (ux/robot.js benchLayout) counts every mesh over the table that reaches up to
    its top as an obstacle on the bench, so no mesh of the room may: the pump station's handwheels and
    the under-table valve's handwheel once merged into one red mesh that spanned the table."""
    out = harness.run(lab, _ROOM_ON_BENCH_PROBE, timeout=600)
    assert out['onBench'] == [], out['onBench']
