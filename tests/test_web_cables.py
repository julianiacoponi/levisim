"""Every cable in the web labs' 3D scenes (and in the lab room around them) plugs into its ports.

Each lab's real scene is built in node (tests/web_scene_harness.py). Every cable carries
userData.cable = { from, to, curve, radius, ... } (shared/cables.js) and every connector a port
(userData.port). For every cable the tests check that

* both ends are on their ports (within CABLE_END_TOLERANCE), and leave them along the port's axis;
* the cable passes through no solid (its centre line and four lines along its skin are ray-cast
  against every visible, opaque mesh of the scene);
* where it lies on something, it lies on it (it does not sink into the table or a shelf);
* it never hangs free (nothing under it, or beside it for cables clipped to a wall) for longer than
  its maxSpan between two supports, or, hanging from a connector, for much longer than its fall
  (rigid lines, such as vacuum bellows, are exempt).

The room around the table is the same in every lab, so its cables are checked in one (ROOM_LAB).
The tests also list each lab's cables, so that one that goes missing is noticed, and check that every
tube on the bench belongs to a tagged cable.
"""

import pytest

import web_scene_harness as harness

pytestmark = pytest.mark.skipif(not harness.available(), reason='needs node and the three npm package')

ROOM = {
    ('wall:gland-left-1', 'wall:gland-right-1'),
    ('wall:gland-left-2', 'wall:gland-right-2'),
    ('wall:gland-left-3', 'rack:entry-1'),
    ('wall:gland-left-4', 'rack:entry-2'),
    ('wall:gland-left-5', 'rack:entry-3'),
    ('laser-lamp:conduit', 'wall:junction-box'),
    ('wall:gland-right-3', 'backing-pump:power'),
    ('gas-regulator:outlet', 'turbo:vent'),
    ('turbo:foreline', 'backing-pump:inlet'),
    ('vacuum-cross:test-line', 'test-chamber:port'),
    ('vacuum-cross:main-line', 'vacuum-line:elbow-1-in'),
    ('vacuum-line:elbow-1-out', 'vacuum-line:elbow-2-in'),
    ('vacuum-line:elbow-2-out', 'under-table:valve'),
    ('fibre-launch:fc', 'fibre-meter:fc'),
}

EXPECTED = {
    'free_space_tweezer': {
        ('pd-x1:out', 'monitor:in2'),
        ('pd-y1:out', 'monitor:in1'),
        ('chamber:electrodes', 'daq:out'),
        ('daq:monitor', 'monitor:in3'),
    },
    'coherent_scattering_cavity': {
        ('pd-1:out', 'monitor:in1'),
        ('pd-2:out', 'monitor:in2'),
        ('eom-driver:out', 'eom:crystal'),
    },
    'paul_trap': {
        ('rf-resonator:out', 'chamber:rf'),
        ('pd:out', 'monitor:in1'),
    },
    'magnetic_trap': {
        ('gap-controller:out', 'chamber:gap-drive'),
        ('pd:out', 'monitor:in1'),
    },
    'two_tone_entanglement': {
        ('pd:out', 'monitor:in1'),
    },
    'dark_focus_tweezer': {
        ('qpd:out', 'monitor:in1'),
    },
}

PROBE = r"""
const C = await import(SHARED_DIR + 'cables.js');
app.scene.updateMatrixWorld(true);
const visible = (o) => { for (let p = o; p; p = p.parent) if (!p.visible) return false; return true; };
const inCable = (o) => { for (let p = o; p; p = p.parent) if (p.userData && p.userData.cable) return true; return false; };
const opaque = (m) => !(m.visible === false || m.isShaderMaterial || m.blending === THREE.AdditiveBlending
  || (m.transparent && m.opacity < 0.3 && !m.transmission));
const ports = new Map();
const cables = [];
const solids = [];
const looseTubes = [];
app.scene.traverse((o) => {
  if (o.userData.port) { if (!ports.has(o.userData.port)) ports.set(o.userData.port, []); ports.get(o.userData.port).push(o); }
  if (o.userData.cable) cables.push(o);
  if (!o.isMesh || !visible(o) || inCable(o)) return;
  if (o.geometry.type === 'TubeGeometry') looseTubes.push(o.name || o.parent?.name || '?');
  const mats = Array.isArray(o.material) ? o.material : [o.material];
  if (!mats.some(opaque)) return;
  if (/^room-cable/.test(o.name)) return;            // the room's cables (merged), checked as cables
  for (const m of mats) m.side = THREE.DoubleSide;
  solids.push(o);
});
const ray = new THREE.Raycaster();
const describe = (h) => {
  const o = h.object; const p = h.point;
  return `${o.name || o.geometry.type}${o.parent && o.parent.name ? ' in ' + o.parent.name : ''} at (${p.x.toFixed(2)}, ${p.y.toFixed(2)}, ${p.z.toFixed(2)})`;
};
const firstHit = (origin, dir, far) => {
  ray.set(origin, dir); ray.near = 0; ray.far = far;
  const hits = ray.intersectObjects(solids, false);
  return hits.length ? hits[0] : null;
};
const DOWN = new THREE.Vector3(0, -1, 0);
const SIDES = [new THREE.Vector3(1, 0, 0), new THREE.Vector3(-1, 0, 0), new THREE.Vector3(0, 0, 1), new THREE.Vector3(0, 0, -1)];
out.ports = [...ports.keys()];
out.duplicatePorts = [...ports.entries()].filter(([, v]) => v.length > 1).map(([k]) => k);
out.looseTubes = looseTubes;
const room = app.backdrop?.userData?.surroundings;
const inRoom = (o) => { for (let p = o; p; p = p.parent) if (p === room) return true; return false; };
out.cables = cables.map((o) => {
  const c = o.userData.cable;
  const curve = c.curve;
  const W = o.matrixWorld;
  const at = (t) => curve.getPointAt(t).applyMatrix4(W);
  const tangent = (t) => curve.getTangentAt(t).transformDirection(W);
  const rec = { from: c.from, to: c.to, room: inRoom(o), problems: [] };
  if (rec.room && !CHECK_ROOM) return rec;           // the room is the same in every lab
  const len = curve.getLength();
  rec.length = +len.toFixed(2);
  // the ends, on their ports and along their axes
  for (const [name, t, sign] of [[c.from, 0, 1], [c.to, 1, -1]]) {
    const ps = ports.get(name);
    if (!ps) { rec.problems.push(`no port named ${name}`); continue; }
    const f = C.portFrame(ps[0]);
    const d = at(t).distanceTo(f.position);
    const align = tangent(t).multiplyScalar(sign).dot(f.direction);
    rec[t === 0 ? 'endFrom' : 'endTo'] = +d.toFixed(4);
    if (d > C.CABLE_END_TOLERANCE) rec.problems.push(`end ${d.toFixed(3)} from port ${name}`);
    if (align < 0.95) rec.problems.push(`leaves port ${name} at an angle (cos ${align.toFixed(2)})`);
  }
  // samples along the cable
  const n = Math.max(20, Math.ceil(len / (rec.room ? 0.05 : 0.02)));
  const pts = []; const tans = [];
  for (let i = 0; i <= n; i++) { pts.push(at(i / n)); tans.push(tangent(i / n)); }
  const r = c.radius;
  const crossings = new Set();
  for (let i = 0; i < n; i++) {
    const s = (i + 0.5) / n * len;
    const nearEnd = Math.min(s, len - s);
    if (nearEnd < 0.16) continue;                    // under the plug
    const a = pts[i], b = pts[i + 1];
    const seg = b.clone().sub(a); const L = seg.length(); seg.normalize();
    const lines = [new THREE.Vector3()];
    if (nearEnd > 0.3) {
      const n1 = new THREE.Vector3().crossVectors(seg, new THREE.Vector3(0, 1, 0));
      if (n1.lengthSq() < 1e-6) n1.set(1, 0, 0);
      n1.normalize();
      const n2 = new THREE.Vector3().crossVectors(n1, seg).normalize();
      for (const v of [n1, n2]) for (const k of [0.8, -0.8]) lines.push(v.clone().multiplyScalar(k * r));
    }
    for (const off of lines) {
      const h = firstHit(a.clone().add(off), seg, L);
      if (h) crossings.add(describe(h));
    }
  }
  if (crossings.size) rec.problems.push(`passes through ${[...crossings].slice(0, 4).join('; ')}`);
  // supported or hanging; never sunk into what it lies on
  // runs of samples with nothing under them: between two supports a run may be at most maxSpan
  // long; a run from a port (a cable hanging from its connector) may be longer, as long as it is
  // mostly a fall: at most 1.3 times its drop plus 0.8
  let sunk = null;
  const free = [];
  for (let i = 0; i <= n; i++) {
    const s = i / n * len;
    const down = firstHit(pts[i], DOWN, r + 0.6);
    let supported = down && down.distance <= r + 0.03;
    if (down && down.distance < r - 0.012 && Math.min(s, len - s) > 0.3) sunk = sunk ?? `${describe(down)} (${(r - down.distance).toFixed(3)} deep)`;
    if (!supported && c.clipped) for (const d of SIDES) { const h = firstHit(pts[i], d, r + 0.03); if (h) { supported = true; break; } }
    free.push(!supported);
  }
  if (sunk) rec.problems.push(`sinks into ${sunk}`);
  let maxRun = 0;
  for (let i = 0; i <= n;) {
    if (!free[i]) { i++; continue; }
    let j = i; while (j < n && free[j + 1]) j++;
    const runLen = (j - i) / n * len;
    const fromPort = i / n * len < 0.4 || (n - j) / n * len < 0.4;
    const drop = Math.abs(pts[i].y - pts[j].y);
    const allowed = fromPort ? Math.max(c.maxSpan, 1.3 * drop + 0.8) : c.maxSpan;
    maxRun = Math.max(maxRun, runLen);
    if (!c.rigid && runLen > allowed) rec.problems.push(`hangs free for ${runLen.toFixed(2)} (most ${allowed.toFixed(2)})${fromPort ? ' from its port' : ''}`);
    i = j + 1;
  }
  rec.maxFreeSpan = +maxRun.toFixed(2);
  return rec;
});
"""

ROOM_LAB = 'paul_trap'     # the lab whose scene is used to check the room's cables (the same in every lab)
_cache = {}


def _scene(lab):
    if lab not in _cache:
        _cache[lab] = harness.run(lab, f'const CHECK_ROOM = {str(lab == ROOM_LAB).lower()};\n' + PROBE, timeout=600)
    return _cache[lab]


@pytest.mark.parametrize('lab', sorted(EXPECTED))
def test_every_cable_plugs_into_its_ports_and_rests_on_something(lab):
    out = _scene(lab)
    assert out['cables'], f'{lab}: no tagged cables'
    problems = [f"{c['from']} -> {c['to']}: {p}" for c in out['cables'] for p in c['problems']]
    assert not problems, f'{lab}:\n' + '\n'.join(problems)


@pytest.mark.parametrize('lab', sorted(EXPECTED))
def test_each_lab_has_its_cables_and_no_loose_tubes(lab):
    out = _scene(lab)
    pairs = {(c['from'], c['to']) for c in out['cables']}
    assert pairs == EXPECTED[lab] | ROOM, f'{lab}: missing {sorted(EXPECTED[lab] | ROOM - pairs)}, extra {sorted(pairs - EXPECTED[lab] - ROOM)}'
    assert not out['duplicatePorts'], f'{lab}: port names used twice: {out["duplicatePorts"]}'
    assert not out['looseTubes'], f'{lab}: tubes outside any tagged cable: {out["looseTubes"]}'
