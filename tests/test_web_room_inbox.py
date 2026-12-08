"""Tests of the lab room's per-lab whiteboards, its ceiling (hidden from above) and its paper inbox
(shared/lab_room.js, shared/paper_inbox.js), on the real scenes of all six labs built in node"""

import re

import pytest

import web_scene_harness as harness
from levisim.web.server import STATIC_DIR

LABS = ('free_space_tweezer', 'coherent_scattering_cavity', 'paul_trap', 'magnetic_trap', 'two_tone_entanglement',
        'dark_focus_tweezer')

# a line that only the lab's own whiteboard writes
WHITEBOARD_MARK = {
    'free_space_tweezer': 'Ω_z < Ω_y < Ω_x',
    'coherent_scattering_cavity': 'N beads → N normal modes',
    'paul_trap': 'q = 2κQV / (mr_0²Ω_rf²)',
    'magnetic_trap': 'U = −χVB²/(2μ_0) + mgy',
    'two_tone_entanglement': 'tanh r = G₊ / G₋',
    'dark_focus_tweezer': 'V ∝ ρ⁴  (quartic)',
}

needs_node = pytest.mark.skipif(not harness.available(), reason='node or the three package (LEVISIM_THREE_DIR) not available')


def test_room_sources_wire_the_whiteboards_ceiling_and_inbox():
    room = (STATIC_DIR / 'shared' / 'lab_room.js').read_text(encoding='utf-8')
    inbox = (STATIC_DIR / 'shared' / 'paper_inbox.js').read_text(encoding='utf-8')
    materials = (STATIC_DIR / 'shared' / 'optics_materials.js').read_text(encoding='utf-8')
    assert 'export function labKeyFromLocation()' in room
    assert 'export function buildLabSurroundings({ lab = labKeyFromLocation() } = {})' in room
    assert 'whiteboardFor(lab, (ctx) => drawWhiteboard(ctx, lab))' in room
    assert set(re.findall(r'^  (\w+): drawWhiteboard\w+,$', room, flags=re.M)) == set(LABS)
    assert 'export function installRoomHooks(scene, surroundings)' in room
    assert 'installRoomHooks(scene, surroundings);' in materials
    assert "from './references.js'" in inbox and 'referencesFor(lab)' in inbox
    assert "OPEN_PAPERS_EVENT = 'levisim:open-papers'" in inbox
    # the room and the inbox stay off the robots' table top and off the robot shelf on the right
    assert 'inbox.position.set(cx - 1.45, sy + 0.04, sz + 0.02);' in room


def test_three_calls_the_scene_hook_before_projecting_also_through_the_composer():
    """The ceiling is hidden in scene.onBeforeRender: three calls it in every renderer.render, after
    updating the camera and before culling, and the composer's RenderPass renders through it"""
    if harness.three_dir() is None:
        pytest.skip('the three package (LEVISIM_THREE_DIR) not available')
    three = harness.three_dir()
    renderer = (three / 'build' / 'three.module.js').read_text(encoding='utf-8')
    call = renderer.index('scene.onBeforeRender( _this, scene, camera, _currentRenderTarget )')
    assert renderer.rindex('camera.updateMatrixWorld()', 0, call) < call < renderer.index('_projScreenMatrix.multiplyMatrices', call)
    render_pass = (three / 'examples' / 'jsm' / 'postprocessing' / 'RenderPass.js').read_text(encoding='utf-8')
    assert 'renderer.render( this.scene, this.camera )' in render_pass


@needs_node
def test_each_lab_draws_its_own_whiteboard_and_the_generic_one_elsewhere():
    out = harness.run('', """
    const room = await import(SHARED_DIR + 'lab_room.js');
    out.keys = room.LAB_KEYS;
    out.texts = {};
    for (const lab of [...room.LAB_KEYS, '']) {
      globalThis.__TEXTS__ = [];
      room.drawWhiteboard(document.createElement('canvas').getContext('2d'), lab);
      out.texts[lab || 'generic'] = globalThis.__TEXTS__;
    }
    for (const lab of room.LAB_KEYS) {
      globalThis.location.pathname = `/${lab}/index.html`;
      out[`detected_${lab}`] = room.labKeyFromLocation();
    }
    globalThis.location.pathname = '/';
    out.detected_root = room.labKeyFromLocation();
    """, scene=False)
    assert sorted(out['keys']) == sorted(LABS)
    for lab in LABS:
        texts = out['texts'][lab]
        assert WHITEBOARD_MARK[lab] in texts, (lab, texts)
        for other, mark in WHITEBOARD_MARK.items():
            if other != lab:
                assert mark not in texts
        # subscripts are written as x_y for the canvas' rich text, never shown as a literal underscore word
        assert all('__' not in t for t in texts)
        assert out[f'detected_{lab}'] == lab
    assert 'Q = Ω_z / γ' in out['texts']['generic']
    assert out['detected_root'] == ''


_PROBE = r"""
const room = app.backdrop.userData.surroundings;
const inbox = room.userData.paperInbox;
const ceiling = room.userData.ceiling;
const { referencesFor } = await import(SHARED_DIR + 'references.js');
const PI = await import(SHARED_DIR + 'paper_inbox.js');
const within = (o, g) => { for (let p = o; p; p = p.parent) if (p === g) return true; return false; };
const visible = (o) => { for (let p = o; p; p = p.parent) if (!p.visible) return false; return true; };
out.lab = room.userData.lab;
out.whiteboard = room.userData.items.find(it => it.name.startsWith('Whiteboard')).name;

// the inbox: one stack per paper, coloured by kind
const refs = referencesFor(LAB);
out.papers = inbox.userData.papers.map(p => [p.key, p.colour]);
out.expected = refs.map(r => [r.key, PI.KIND_COLOURS[r.kind] ?? PI.NEUTRAL_COLOUR]);
const box = new THREE.Box3().setFromObject(inbox);
out.inboxBox = [box.min.toArray(), box.max.toArray()];

// clear of everything but the shelf it stands on: no triangle of any other mesh enters its box
const inner = box.clone().expandByScalar(-0.01);
const tri = new THREE.Triangle(), a = new THREE.Vector3(), b = new THREE.Vector3(), c = new THREE.Vector3(), m = new THREE.Matrix4();
out.clashes = [];
app.scene.updateMatrixWorld(true);
app.scene.traverse(o => {
  if (!o.isMesh || within(o, inbox) || !visible(o) || (o.material && o.material.name === 'room-shelf')) return;
  const g = o.geometry, P = g.attributes.position, I = g.index;
  const n = I ? I.count : P.count;
  const mats = [];
  if (o.isInstancedMesh) for (let k = 0; k < o.count; k++) { o.getMatrixAt(k, m); mats.push(m.clone().premultiply(o.matrixWorld)); }
  else mats.push(o.matrixWorld);
  const bb = new THREE.Box3();
  for (const M of mats) {
    if (!g.boundingBox) g.computeBoundingBox();
    bb.copy(g.boundingBox).applyMatrix4(M);
    if (!bb.intersectsBox(inner)) continue;
    for (let i = 0; i < n; i += 3) {
      const i0 = I ? I.getX(i) : i, i1 = I ? I.getX(i + 1) : i + 1, i2 = I ? I.getX(i + 2) : i + 2;
      tri.set(a.fromBufferAttribute(P, i0).applyMatrix4(M), b.fromBufferAttribute(P, i1).applyMatrix4(M), c.fromBufferAttribute(P, i2).applyMatrix4(M));
      if (inner.intersectsTriangle(tri)) { out.clashes.push(o.name || o.material.name || g.type); break; }
    }
  }
});

// in view from the bench camera, and hidden by nothing: covers and label sampled
const solid = [];
app.scene.traverse(o => {
  if (!o.isMesh || !visible(o)) return;
  const ms = Array.isArray(o.material) ? o.material : [o.material];
  if (ms.some(x => x.isShaderMaterial) || ms.every(x => x.transparent && (x.opacity < 0.5 || x.blending === THREE.AdditiveBlending))) return;
  solid.push(o);
});
const targets = [];
for (const s of inbox.userData.papers) {
  s.mesh.geometry.computeBoundingBox(); const bb = s.mesh.geometry.boundingBox;
  for (let i = 0; i <= 4; i++) for (let j = 0; j <= 4; j++)
    targets.push(new THREE.Vector3(bb.min.x + (bb.max.x - bb.min.x) * (0.1 + 0.2 * i), bb.max.y + 0.001, bb.min.z + (bb.max.z - bb.min.z) * (0.1 + 0.2 * j)).applyMatrix4(s.mesh.matrixWorld));
}
const label = inbox.children.find(o => o.material && o.material.name === 'inbox-label');
for (let i = 0; i <= 4; i++) for (let j = 0; j <= 2; j++)
  targets.push(new THREE.Vector3(-0.25 + 0.125 * i, -0.05 + 0.05 * j, 0.001).applyMatrix4(label.matrixWorld));
const rc = new THREE.Raycaster();
out.views = [];
for (const [aspect, zoom] of [[1.4, 1], [1.78, 1], [2.2, 1], [1.4, 0.7]]) {
  const cam = new THREE.PerspectiveCamera(app.camera.fov, aspect, 0.1, 100); cam.zoom = zoom;
  cam.position.set(...bookmarks.bench.pos); cam.lookAt(new THREE.Vector3(...bookmarks.bench.target));
  cam.updateMatrixWorld(); cam.updateProjectionMatrix();
  const fr = new THREE.Frustum().setFromProjectionMatrix(new THREE.Matrix4().multiplyMatrices(cam.projectionMatrix, cam.matrixWorldInverse));
  let inView = 0, seen = 0;
  for (const p of targets) {
    if (!fr.containsPoint(p)) continue; inView++;
    const dir = p.clone().sub(cam.position); const dist = dir.length(); rc.set(cam.position, dir.normalize()); rc.far = dist - 0.005;
    if (!rc.intersectObjects(solid, false).some(h => !within(h.object, inbox))) seen++;
  }
  out.views.push({ aspect, zoom, n: targets.length, inView, seen });
}

// hover and click through the lab's DiegeticController, once the lab has published its handle
const renderCam = new THREE.PerspectiveCamera(); renderCam.position.set(...bookmarks.bench.pos); renderCam.updateMatrixWorld();
app.scene.onBeforeRender(app.renderer, app.scene, renderCam);
out.connectedWithoutHandle = inbox.userData.connected;
globalThis.__LEVISIM_LAB__ = { key: LAB, sceneApp: app };
app.scene.onBeforeRender(app.renderer, app.scene, renderCam);
app.scene.onBeforeRender(app.renderer, app.scene, renderCam);
out.connected = inbox.userData.connected;
const items = app.diegetic.items.filter(it => it.object === inbox);
out.registrations = items.length;
const item = items[0];
out.title = item.title; out.hint = item.hint;
out.highlightIsOutline = item.highlightRing === inbox.userData.highlight;
out.highlightBefore = inbox.userData.highlight.visible;
app.diegetic._setHighlight(item);
out.highlightOnHover = inbox.userData.highlight.visible;
app.diegetic._setHighlight(null);
globalThis.__EVENTS__ = [];
item.onClick(null);
out.events = globalThis.__EVENTS__;
// the hover ray test of the controller finds the tray where the camera looks at it
const look = new THREE.Vector3(); box.getCenter(look);
const hoverCam = new THREE.PerspectiveCamera(34, 1.6, 0.1, 100); hoverCam.position.set(...bookmarks.bench.pos); hoverCam.lookAt(look); hoverCam.updateMatrixWorld();
app.diegetic.camera = hoverCam; app.diegetic.pointer.set(0, 0);
const hitItem = app.diegetic._hitTest(); out.hoverHit = Boolean(hitItem && hitItem.object === inbox); out.hoverDebug = [hitItem && hitItem.title, app.diegetic.items.length];

// the ceiling: drawn from below, hidden at or above it
const at = (x, y, z) => { renderCam.position.set(x, y, z); renderCam.updateMatrixWorld(); app.scene.onBeforeRender(app.renderer, app.scene, renderCam); return ceiling.visible; };
out.ceilingMeshes = ceiling.children.length;
out.ceiling = { bench: at(...bookmarks.bench.pos), below: at(0, 2, 4), near: at(0, 14.5, 4), above: at(0, 22, 12), back: at(...bookmarks.bench.pos) };
"""


@needs_node
@pytest.mark.parametrize('lab', LABS)
def test_paper_inbox_and_ceiling_in_each_lab(lab):
    out = harness.run(lab, _PROBE)
    assert out['lab'] == lab
    # one stack per paper of the lab, in the colour of its kind (neutral while kinds are missing)
    assert out['papers'] == out['expected'] and len(out['papers']) >= 1
    lo, hi = out['inboxBox']
    assert hi[2] < -11.0 and lo[0] < -4.0 and hi[0] < -3.9, out['inboxBox']     # back wall shelf, left of centre
    assert lo[1] > 5.0                                                          # above the table and its robots
    assert out['clashes'] == []
    for view in out['views']:
        assert view['inView'] == view['n'], view
        assert view['seen'] >= 0.9 * view['n'], view
    # hover and click
    assert out['connectedWithoutHandle'] is False and out['connected'] is True
    assert out['registrations'] == 1
    assert out['title'] == 'Papers — click to read'
    assert out['hint'] == ' · '.join(p[0] for p in out['papers'])
    assert out['highlightIsOutline'] and not out['highlightBefore'] and out['highlightOnHover']
    assert out['events'] == ['levisim:open-papers']
    assert out['hoverHit'], out['hoverDebug']
    # the ceiling
    assert out['ceilingMeshes'] == 4
    assert out['ceiling'] == {'bench': True, 'below': True, 'near': False, 'above': False, 'back': True}


@needs_node
def test_inbox_colours_by_kind_with_a_neutral_fallback_and_chains_the_scene_hook():
    out = harness.run('', """
    const PI = await import(SHARED_DIR + 'paper_inbox.js');
    const room = await import(SHARED_DIR + 'lab_room.js');
    const papers = [{ key: 'A 2020', kind: 'experiment' }, { key: 'B 2021', kind: 'proposal' }, { key: 'C 2022', kind: 'foundation' }, { key: 'D 2023' }];
    const inbox = PI.createPaperInbox('', { papers });
    out.colours = inbox.userData.papers.map(p => p.colour);
    out.expected = [PI.KIND_COLOURS.experiment, PI.KIND_COLOURS.proposal, PI.KIND_COLOURS.foundation, PI.NEUTRAL_COLOUR];
    // an earlier scene.onBeforeRender keeps running after installRoomHooks
    const scene = new THREE.Scene();
    let earlier = 0;
    scene.onBeforeRender = () => { earlier += 1; };
    const surroundings = room.buildLabSurroundings({ lab: 'paul_trap' });
    scene.add(surroundings);
    room.installRoomHooks(scene, surroundings);
    room.installRoomHooks(scene, surroundings);
    const cam = new THREE.PerspectiveCamera(); cam.position.set(0, 30, 0); cam.updateMatrixWorld();
    scene.onBeforeRender(null, scene, cam);
    out.earlier = earlier; out.hidden = !surroundings.userData.ceiling.visible;
    """, scene=False)
    assert out['colours'] == out['expected']
    assert len(set(out['colours'])) == 4
    assert out['earlier'] == 1 and out['hidden']
