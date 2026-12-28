// UX option "robot": the lab's robot guide. When it is switched on, the robot of the lab
// (shared/lab_robots.js) arrives on a free spot of the optical table, does a small job on the bench,
// and then leads a tutorial of the lab's physics in speech bubbles that follow it on the screen. Each
// step sets the lab up through the same helpers as the guided tour (preset, controls, plots, camera),
// so the visitor sees what the robot is talking about. The scripts are in robot_script.js.
import * as THREE from 'three';
import { FLOOR_Y } from '../shared/optics_bench.js';
import { LAB_ROBOT_FOR, buildOwlPerch, createRobotMaterials } from '../shared/lab_robots.js';
import { photonTransfer, quantumSparkle } from '../shared/quantum_jump.js';
export { quantumSparkle };
import { BAY_FRACTION, outsideBay, LAB_TITLES, ROBOT_NAMES, SHELF, SHELF_SLOTS, TRAVEL_S, buildShelfRobot, createRobotShelf, dockView, planRoute, shelfMenu, showOff, travelPose } from '../shared/robot_shelf.js';
import { richHTML } from '../shared/rich_text.js';

// Lines with speakers ("Anti: “…” Stokes: “…”"): each speaker's line in their own colour, Anti in
// red and Stokes in blue (the colours of their tones), and lines said together in purple.
const SPEAKER_CLASS = { Anti: 'spk-anti', Stokes: 'spk-stokes', Both: 'spk-both' };
export function speakersHTML(html) {
  return String(html).replace(/\b(Anti|Stokes|Both): “([^”]*)”/g,
    (m, who, said) => `<span class="spk ${SPEAKER_CLASS[who]}"><b>${who}:</b> “${said}”</span>`);
}
import { drawBotEmblem } from '../shared/levibots_brand.js';
import { ROBOT_GUIDES } from './robot_script.js';
import { clickPreset, dockPanel, el, flyTo, onUpdate, setControl, telemetry } from './core.js';
import { makeDraggable } from '../shared/float_window.js';

/* ---------------------------------------------------------------------------------------------
 * Where the robot may stand: on the table top, clear of every object on it (beams included), in
 * view of the bench camera, and hiding nothing of the experiment from that camera. The same check
 * is used offline to choose the spots in robot_script.js and in the page when the robot arrives,
 * so a spot that a later change to the bench has filled is passed over for the next one.
 * ------------------------------------------------------------------------------------------- */

// properties of a lab scene that are not things on the bench
const NOT_EQUIPMENT = new Set(['scene', 'camera', 'renderer', 'controls', 'composer', 'container', 'callbacks',
  'mats', 'clock', 'diegetic', 'bloomPass', 'backdrop', 'room']);

function topAncestor(obj, scene) {
  let o = obj;
  while (o.parent && o.parent !== scene) o = o.parent;
  return o;
}

function shownInScene(obj) {
  for (let o = obj; o; o = o.parent) if (o.visible === false) return false;
  return true;
}

/**
 * The table top and the objects on it, from the lab's scene: { table: Box3, obstacles: [{ box, pts,
 * key, name }] }. `key` objects (those the scene keeps a handle on, such as the chamber, the monitor,
 * the sign and the sticker) may not be hidden at all; `pts` are sample points of each object.
 */
export function benchLayout(sceneApp, exclude = null) {
  const scene = sceneApp.scene;
  scene.updateMatrixWorld(true);
  const keyRoots = new Map();
  for (const [prop, value] of Object.entries(sceneApp)) {
    if (!value || NOT_EQUIPMENT.has(prop)) continue;
    for (const c of [value, value.group, value.mesh, value.root]) {
      if (c && c.isObject3D && c !== scene && c.parent) keyRoots.set(topAncestor(c, scene), prop);
    }
  }
  let table = null;
  const meshes = [];
  scene.traverse((o) => {
    if (!o.isMesh || !shownInScene(o)) return;
    if (exclude && topAncestor(o, scene) === exclude) return;
    if (!o.geometry.boundingBox) o.geometry.computeBoundingBox();
    const box = o.isInstancedMesh ? new THREE.Box3().setFromObject(o) : o.geometry.boundingBox.clone().applyMatrix4(o.matrixWorld);
    if (box.isEmpty() || !Number.isFinite(box.min.x) || !Number.isFinite(box.max.y)) return;
    if (box.max.x - box.min.x > 12 && Math.abs(box.max.y) < 0.05) {
      table = table ? table.union(box) : box.clone();
      return;
    }
    meshes.push([o, box]);
  });
  if (!table) return null;
  const obstacles = [];
  const centre = new THREE.Vector3();
  for (const [o, box] of meshes) {
    box.getCenter(centre);
    if (box.max.y < -0.02 || box.max.x - box.min.x > 12) continue;   // the table's legs, the floor
    if (centre.x < table.min.x || centre.x > table.max.x || centre.z < table.min.z || centre.z > table.max.z) continue;   // the room
    const pos = o.geometry.attributes.position;
    const pts = [centre.clone()];
    const stride = Math.max(1, Math.floor(pos.count / 24));
    for (let i = 0; i < pos.count; i += stride) pts.push(new THREE.Vector3().fromBufferAttribute(pos, i).applyMatrix4(o.matrixWorld));
    const root = topAncestor(o, scene);
    const keyName = keyRoots.get(root);
    obstacles.push({ box, pts, key: Boolean(keyName) || box.max.y > 3.0, name: keyName || root.name || o.name || 'object' });
  }
  return { table, obstacles };
}

/**
 * What a robot travelling between the dock and the bench must keep out of: the boxes ({ min, max,
 * name }) of every shown mesh of the scene, the chamber, the monitor, the sign, the props on the
 * table and the room's furniture, but not the table top, the floor, walls and ceiling (wider than
 * 12), the light of the beams (additive glows), nor what is in `exclude` (the dock, the robot).
 */
export function travelSolids(sceneApp, exclude = []) {
  const scene = sceneApp.scene;
  scene.updateMatrixWorld(true);
  const skip = new Set();
  for (const root of exclude) if (root) root.traverse((o) => skip.add(o));
  const solids = [];
  scene.traverse((o) => {
    if (!o.isMesh || skip.has(o) || !shownInScene(o)) return;
    const mats = Array.isArray(o.material) ? o.material : [o.material];
    if (mats.every(m => m && (m.blending === THREE.AdditiveBlending || (m.transparent && m.opacity < 0.3)))) return;
    if (!o.geometry.boundingBox) o.geometry.computeBoundingBox();
    const box = o.isInstancedMesh ? new THREE.Box3().setFromObject(o) : o.geometry.boundingBox.clone().applyMatrix4(o.matrixWorld);
    if (box.isEmpty() || ![box.min.x, box.min.y, box.min.z, box.max.x, box.max.y, box.max.z].every(Number.isFinite)) return;
    if (box.max.x - box.min.x > 12 || box.max.z - box.min.z > 12) return;   // table top, floor, walls, ceiling
    if (box.max.y < 0.22) return;   // flat on the table (cables lying on it, base plates), or under it: stepped over
    const root = topAncestor(o, scene);
    solids.push({ min: box.min.toArray(), max: box.max.toArray(), name: [o.name, o.parent && o.parent.name, root.name].filter(Boolean).join('<') || ('mesh@' + box.getCenter(new THREE.Vector3()).toArray().map(v => v.toFixed(1)).join(',')) });
  });
  return solids;
}

/**
 * A robot's shape at scale 1 for its journeys: its body, a box from x0 to x1 and z0 to z1 (along
 * its own x and z) and of height `height` with the rotors folded away; and the rotors when out, a thin
 * slab of half-width rotorR from rotorY0 to rotorY1 (all relative to its feet).
 */
export function robotSize(robot) {
  const keep = { pos: robot.position.clone(), rot: robot.rotation.clone(), scale: robot.scale.clone(), rotors: robot.userData.state.rotors || 0 };
  const parent = robot.parent;
  if (parent) parent.remove(robot);
  robot.position.set(0, 0, 0); robot.rotation.set(0, 0, 0); robot.scale.setScalar(1);
  const rig = robot.userData.rotorRig || null;
  const inRig = (o) => { for (let p = o; p; p = p.parent) if (p === rig) return true; return false; };
  const v = new THREE.Vector3();
  const each = (want, fn) => robot.traverse((o) => {
    if (!o.isMesh || !shownInScene(o) || want !== inRig(o)) return;
    if (o.isInstancedMesh) {
      const box = new THREE.Box3().setFromObject(o);
      fn(box.min); fn(box.max);
      return;
    }
    const pos = o.geometry.attributes.position;
    for (let i = 0; i < pos.count; i++) fn(v.fromBufferAttribute(pos, i).applyMatrix4(o.matrixWorld));
  });
  robot.userData.state.rotors = 0;
  robot.userData.tick(0);
  robot.updateMatrixWorld(true);
  const out = { x0: 0, x1: 0, z0: 0, z1: 0, height: 0, rotorR: 0, rotorY0: Infinity, rotorY1: -Infinity };
  each(false, (p) => { out.x0 = Math.min(out.x0, p.x); out.x1 = Math.max(out.x1, p.x); out.z0 = Math.min(out.z0, p.z); out.z1 = Math.max(out.z1, p.z); out.height = Math.max(out.height, p.y); });
  if (rig) {
    robot.userData.state.rotors = 1;
    robot.userData.tick(0);
    robot.updateMatrixWorld(true);
    each(true, (p) => { out.rotorR = Math.max(out.rotorR, Math.hypot(p.x, p.z)); out.rotorY0 = Math.min(out.rotorY0, p.y); out.rotorY1 = Math.max(out.rotorY1, p.y); });
  }
  if (!Number.isFinite(out.rotorY0)) { out.rotorY0 = 0; out.rotorY1 = 0; }
  robot.userData.state.rotors = keep.rotors;
  robot.userData.tick(0);
  robot.position.copy(keep.pos); robot.rotation.copy(keep.rot); robot.scale.copy(keep.scale);
  if (parent) parent.add(robot);
  return out;
}

/** Puts `robot` at `spot` ({ x, z, yaw, scale }) and returns its bounding box. */
export function placeRobot(robot, spot) {
  robot.position.set(spot.x, 0, spot.z);
  robot.rotation.set(0, spot.yaw || 0, 0);
  robot.scale.setScalar(spot.scale || 1);
  robot.updateMatrixWorld(true);
  return new THREE.Box3().setFromObject(robot);
}

/**
 * Whether the robot may stand at `spot`: { ok, reason, hidden, height, visible } where `hidden`
 * counts the sample points of other objects that it hides from the bench camera `bench`
 * ({ pos, target }), `height` is its height on the screen (a fraction of the view) and `visible` the
 * fraction of the robot that the camera sees.
 */
export function checkSpot(robot, spot, layout, bench, { margin = 0.15, aspects = [1.4, 1.8], maxHidden = 12, maxFraction = 0.05, minVisible = 0.7 } = {}) {
  const rb = placeRobot(robot, spot);
  // Nyx's open hatch is wider than her folded wings.
  if (robot.userData.perch) {
    const doors = new THREE.Box3(new THREE.Vector3(-.64,0,-.32),new THREE.Vector3(.64,.022,.32));
    rb.union(doors.applyMatrix4(robot.matrixWorld));
  }
  const { table, obstacles } = layout;
  if (rb.min.x < table.min.x + 0.1 || rb.max.x > table.max.x - 0.1 || rb.min.z < table.min.z + 0.1 || rb.max.z > table.max.z - 0.1) {
    return { ok: false, unsafe: true, reason: 'off the table' };
  }
  const g = rb.clone().expandByVector(new THREE.Vector3(margin, 0, margin));
  for (const o of obstacles) {
    if (g.min.x < o.box.max.x && g.max.x > o.box.min.x && g.min.z < o.box.max.z && g.max.z > o.box.min.z && o.box.min.y < rb.max.y) {
      return { ok: false, unsafe: true, reason: `in the way of ${o.name}` };
    }
  }
  const camPos = new THREE.Vector3(...bench.pos);
  let height = 0;
  for (const aspect of aspects) {
    const cam = new THREE.PerspectiveCamera(34, aspect, 0.1, 100);
    cam.position.copy(camPos);
    cam.lookAt(...bench.target);
    cam.updateMatrixWorld();
    let y0 = Infinity, y1 = -Infinity;
    for (const x of [rb.min.x, rb.max.x]) for (const y of [rb.min.y, rb.max.y]) for (const z of [rb.min.z, rb.max.z]) {
      const v = new THREE.Vector3(x, y, z).project(cam);
      if (Math.abs(v.x) > 0.94 || Math.abs(v.y) > 0.94) return { ok: false, reason: 'out of the bench view' };
      y0 = Math.min(y0, v.y);
      y1 = Math.max(y1, v.y);
    }
    height = (y1 - y0) / 2;
  }
  const ray = new THREE.Ray();
  const hit = new THREE.Vector3();
  let hidden = 0;
  for (const o of obstacles) {
    let k = 0;
    for (const p of o.pts) {
      ray.origin.copy(camPos);
      ray.direction.copy(p).sub(camPos).normalize();
      if (ray.intersectBox(rb, hit) && hit.distanceTo(camPos) < p.distanceTo(camPos) - 1e-3) k += 1;
    }
    hidden += k;
    if (k && (o.key || k / o.pts.length > maxFraction)) return { ok: false, reason: `hides ${o.name}`, hidden };
  }
  if (hidden > maxHidden) return { ok: false, reason: 'hides too much', hidden };
  // and the robot itself must be seen: its head, and most of it, in clear view of the bench camera
  // (each object counts as its whole bounding box here, so a robot behind a glass chamber is out)
  const own = [];
  robot.traverse((o) => {
    if (!o.isMesh) return;
    const pos = o.geometry.attributes.position;
    const stride = Math.max(1, Math.floor(pos.count / 3));
    for (let i = 0; i < pos.count; i += stride) own.push(new THREE.Vector3().fromBufferAttribute(pos, i).applyMatrix4(o.matrixWorld));
  });
  const headPoint = robot.localToWorld(new THREE.Vector3(0, robot.userData.height * 0.92, 0));
  const blocked = (p) => {
    ray.origin.copy(camPos);
    ray.direction.copy(p).sub(camPos).normalize();
    const d = p.distanceTo(camPos) - 0.05;
    return obstacles.some(o => o.box.max.y > 0.05 && ray.intersectBox(o.box, hit) && hit.distanceTo(camPos) < d);
  };
  if (blocked(headPoint)) return { ok: false, reason: 'its head is out of sight', hidden };
  const step = Math.max(1, Math.floor(own.length / 80));
  let seen = 0, total = 0;
  for (let i = 0; i < own.length; i += step) { total += 1; if (!blocked(own[i])) seen += 1; }
  const visible = total ? seen / total : 1;
  if (visible < minVisible) return { ok: false, reason: 'mostly out of sight', hidden, visible };
  return { ok: true, reason: '', hidden, height, visible };
}

/** The first of `spots` at which the robot may stand ({ spot, report }), preferring a clear view. */
export function chooseSpot(robot, spots, layout, bench) {
  if (!layout) return { spot: null, report: { ok: false, reason: 'no table found' } };
  let fallback;
  for (const spot of spots) {
    const report = checkSpot(robot, spot, layout, bench);
    if (report.ok) return { spot, report };
    if (!report.unsafe) fallback ??= { spot, report };
  }
  // Search near the chosen place before accepting a partially obscured view.
  for (const factor of [.9,.75,.6]) for (const base of spots) {
    for (const [dx,dz] of [[0,0],[-.45,0],[.45,0],[0,-.55],[0,.55]]) {
      const spot = {...base, x:base.x+dx, z:base.z+dz, scale:(base.scale||1)*factor};
      const report = checkSpot(robot,spot,layout,bench);
      if (report.ok) return {spot,report};
      if (!report.unsafe) fallback ??= { spot, report };
    }
  }
  return fallback ?? { spot: null, report: { ok: false, reason: 'no clear landing area' } };
}

/* ---------------------------------------------------------------------------------------------
 * The show: the journey from the dock, the job, and the speech bubble
 * ------------------------------------------------------------------------------------------- */

const ACTION_S = { tweak: 4.6, lower: 4.4, rf: 4.2, walk: 4.6, tones: 3.0, slm: 5.0 };
// after landing, the parachute folds (or the cables go back up) while the robot says hello
const LANDING_S = 1.6;

const smooth = (u) => { const v = Math.min(1, Math.max(0, u)); return v * v * (3 - 2 * v); };
const lerpAngle = (a, b, u) => a + Math.atan2(Math.sin(b - a), Math.cos(b - a)) * u;

/**
 * The robot's opening lines (hello, the line said during its job, the invitation). They move on
 * only when the visitor clicks → (or presses the arrow key), never by themselves, and ← shows an
 * earlier line again. What the robot does (landing, its job) runs on its own clock, whichever
 * line is on show.
 *   lines   [{ key, text }]
 */
export class OpeningSequence {
  constructor(lines) {
    this.lines = lines;
    this.index = -1;
  }

  get key() { return this.index >= 0 ? this.lines[this.index].key : null; }

  start() { this.index = 0; return this.key; }

  /** Shows line `i` (as when the job is replayed). */
  show(i) { this.index = Math.max(0, Math.min(this.lines.length - 1, i)); return this.key; }

  forward() { if (this.index < this.lines.length - 1) this.index += 1; return this.key; }

  back() { if (this.index > 0) this.index -= 1; return this.key; }
}

// After a parachute landing: the canopy comes down behind the robot and collapses (to FOLD_S),
// lies there a moment, then is reeled back into the pack on its back (from REEL_S to PARACHUTE_S)
const FOLD_S = 1.1;
const REEL_S = 1.6;
const PARACHUTE_S = 2.9;
const CANOPY_LINES = 6;

/** Strings rope `mesh` (a unit-high cylinder) between two points of its parent. */
function stringRope(mesh, a, b) {
  const d = b.clone().sub(a);
  const len = Math.max(1e-4, d.length());
  mesh.position.copy(a).addScaledVector(d, 0.5);
  mesh.quaternion.setFromUnitVectors(new THREE.Vector3(0, 1, 0), d.multiplyScalar(1 / len));
  mesh.scale.set(1, len, 1);
}

/**
 * The parachute's pose after landing, at time w (s) since touch-down, in the robot's own frame:
 * { pos, tilt, flat, size, spin } of the canopy (tilt about the robot's x: it settles a little tipped back,
 * a flattened dome on the table behind the robot).
 */
export function parachutePose(w, height, pack) {
  const up = new THREE.Vector3(0, height + 1.1, 0);
  const down = new THREE.Vector3(0, 0.19, -1.1);   // on the table, behind the robot
  const bag = new THREE.Vector3(...pack);
  if (w < FOLD_S) {
    const k = smooth(w / FOLD_S);
    const pos = up.clone().lerp(down, k);
    pos.y += 0.35 * Math.sin(Math.PI * k);   // it billows once as it goes
    return { pos, tilt: -0.18 * k, flat: 0.55 - 0.43 * k, size: 1 - 0.15 * k, spin: 0 };
  }
  if (w < REEL_S) {
    const k = (w - FOLD_S) / (REEL_S - FOLD_S);
    return { pos: down.clone(), tilt: -0.18, flat: 0.12 + 0.02 * Math.sin(6 * Math.PI * k), size: 0.85, spin: 0 };
  }
  const k = smooth((w - REEL_S) / (PARACHUTE_S - REEL_S));
  const pos = down.clone().lerp(bag, k);
  pos.y += 0.5 * Math.sin(Math.PI * k);   // up over its back, and in
  return { pos, tilt: -0.18 * (1 - k), flat: 0.12, size: Math.max(0.02, 0.85 * (1 - k)), spin: 5 * Math.PI * k };
}

/**
 * The thrust of a robot's jets over a journey (u from 0 to 1): full for the lift-off (to u = 0.12)
 * and dying away by u = 0.22; off in mid-flight; building from u = 0.8 to full at touch-down.
 */
export function jetThrust(u) {
  if (u < 0.12) return 1;
  if (u < 0.22) return 1 - smooth((u - 0.12) / 0.1);
  if (u > 0.8) return smooth((u - 0.8) / 0.2);
  return 0;
}

/**
 * Nyx's perch on the bench, Thunderbirds-style: at `spot` a hatch in the table top slides open and
 * the perch rises out of the table on its post; set(u) poses it (0: closed and down; 1: up).
 */
export function perchLift(spot, mats = {}) {
  const g = new THREE.Group();
  g.name = 'perch-lift';
  g.position.set(spot.x, 0, spot.z);
  g.rotation.y = spot.yaw || 0;
  g.scale.setScalar(spot.scale || 1);
  const m = createRobotMaterials(mats);
  const hole = new THREE.Mesh(new THREE.PlaneGeometry(0.62, 0.62), new THREE.MeshBasicMaterial({ color: 0x020305 }));
  hole.rotation.x = -Math.PI / 2;
  hole.position.y = 0.003;
  g.add(hole);
  const doorMat = m.anodized;
  const doors = [-1, 1].map((sx) => {
    const d = new THREE.Mesh(new THREE.BoxGeometry(0.31, 0.02, 0.64), doorMat);
    d.position.set(sx * 0.155, 0.012, 0);
    d.userData.sx = sx;
    g.add(d);
    return d;
  });
  const rim = new THREE.Mesh(new THREE.TorusGeometry(0.44, 0.012, 4, 4), m.stainless);
  rim.rotation.set(Math.PI / 2, 0, Math.PI / 4);
  rim.position.y = 0.006;
  g.add(rim);
  const perch = buildOwlPerch(new THREE.Group(), m);
  g.add(perch);
  g.userData.perch = perch;
  g.userData.set = (u) => {
    const k = Math.min(1, Math.max(0, u));
    const open = smooth(k / 0.3);
    for (const d of doors) d.position.x = d.userData.sx * (0.155 + 0.33 * open);
    hole.visible = open > 0.01;
    perch.position.y = -0.78 * (1 - smooth((k - 0.3) / 0.7));
    perch.visible = k > 0.25;
  };
  g.userData.set(0);
  return g;
}

/** Throw-away props of a journey (parachute, crane cables), as children of the robot. */
function travelProps(kind, height, pack = null) {
  const g = new THREE.Group();
  if (kind === 'parachute') {
    const canopy = new THREE.Mesh(new THREE.SphereGeometry(0.95, 16, 6, 0, Math.PI * 2, 0, Math.PI / 2),
      new THREE.MeshStandardMaterial({ color: 0xff7a1a, roughness: 0.7, side: THREE.DoubleSide }));
    canopy.position.y = height + 1.1;
    canopy.scale.set(1, 0.55, 1);
    canopy.name = 'canopy';
    g.add(canopy);
    const line = new THREE.MeshStandardMaterial({ color: 0xe8e8e8, roughness: 0.6 });
    const ropes = [];
    for (let k = 0; k < CANOPY_LINES; k++) {
      const rope = new THREE.Mesh(new THREE.CylinderGeometry(0.008, 0.008, 1, 4), line);
      rope.name = 'canopy-line';
      g.add(rope);
      ropes.push(rope);
    }
    const harness = new THREE.Vector3(...(pack || [0, height * 0.75, 0]));
    const rim = new THREE.Vector3();
    g.userData.layout = (pose) => {
      canopy.position.copy(pose.pos);
      canopy.rotation.set(pose.tilt, pose.spin, 0, 'YXZ');
      canopy.scale.set(pose.size, pose.flat * pose.size, pose.size);
      canopy.updateMatrix();
      ropes.forEach((rope, k) => {
        const a = (k / CANOPY_LINES) * Math.PI * 2;
        rim.set(0.9 * Math.cos(a), 0, 0.9 * Math.sin(a)).applyMatrix4(canopy.matrix);
        stringRope(rope, harness, rim);
      });
    };
    g.userData.layout({ pos: new THREE.Vector3(0, height + 1.1, 0), tilt: 0, flat: 0.55, size: 1, spin: 0 });
  } else if (kind === 'crane') {
    const mat = new THREE.MeshStandardMaterial({ color: 0x9aa3ad, metalness: 0.6, roughness: 0.4 });
    for (const x of [-1.15, 1.15]) {
      const cable = new THREE.Mesh(new THREE.CylinderGeometry(0.018, 0.018, 1, 5), mat);
      cable.geometry.translate(0, 0.5, 0);
      cable.position.set(x, height - 0.2, 0);
      cable.scale.y = 30;
      g.add(cable);
    }
  }
  g.visible = false;
  return g;
}

/** Magnus's cable, strung along his route from where he starts to where he is going. */
function threadCable(kind, from, to, route) {
  const pts = [];
  for (let i = 0; i <= 40; i++) {
    const p = travelPose(kind, from, to, i / 40, route);
    pts.push(new THREE.Vector3(...p.pos).add(new THREE.Vector3(0, 0.3 * p.scale, 0)));
  }
  const curve = new THREE.CatmullRomCurve3(pts);
  const mesh = new THREE.Mesh(new THREE.TubeGeometry(curve, 80, 0.02, 5, false),
    new THREE.MeshStandardMaterial({ color: 0x12151a, roughness: 0.6 }));
  mesh.name = 'thread-cable';
  return mesh;
}

function disposeTree(obj) {
  obj.traverse((o) => {
    if (o.geometry) o.geometry.dispose();
    if (o.material) (Array.isArray(o.material) ? o.material : [o.material]).forEach(m => m.dispose());
  });
}

/** The robot's pose as a journey's start: { pos, yaw, scale } */
function poseOf(robot) {
  return { pos: robot.position.toArray(), yaw: robot.rotation.y, scale: robot.scale.x };
}

export function attach(lab) {
  const guide = ROBOT_GUIDES[lab.key] || null;
  const { root, body } = dockPanel({ id: 'robot', title: 'Robot guide', tag: guide ? `${guide.name}: ${guide.tagline}` : 'no robot works in this lab' });
  const status = el('div', 'ux-note');
  const row = el('div', 'ux-robot-row');
  const callBtn = el('button', 'ux-btn primary', guide ? `Call ${guide.name}` : 'No robot');
  const jobBtn = el('button', 'ux-btn', 'Replay the job');
  const tutBtn = el('button', 'ux-btn', 'Tutorial');
  for (const b of [callBtn, jobBtn, tutBtn]) b.type = 'button';
  row.append(callBtn, jobBtn, tutBtn);
  body.append(status, row);

  const bubble = el('div', 'ux-robot-bubble');
  bubble.setAttribute('role', 'dialog');
  const who = el('div', 'ux-robot-who');
  const whoName = el('span', 'ux-robot-name', guide ? guide.name : '');
  const whoStep = el('span', 'ux-robot-count');
  // × closes the bubble but leaves the robot on the bench: clicking the robot brings it back
  const closeX = el('button', 'ux-robot-close', '×');
  closeX.type = 'button';
  closeX.title = 'Close (click the robot to bring this back)';
  closeX.setAttribute('aria-label', 'Close the speech bubble');
  who.append(whoName, whoStep, closeX);
  const title = el('div', 'ux-robot-title');
  const say = el('div', 'ux-robot-say');
  const quip = el('div', 'ux-robot-quip');
  const tryIt = el('div', 'ux-robot-try');
  const nav = el('div', 'ux-robot-nav');
  const back = el('button', 'ux-btn', '← Back');
  const skip = el('button', 'ux-btn ux-robot-skip', 'Skip');
  const next = el('button', 'ux-btn primary', 'Next →');
  for (const b of [back, skip, next]) b.type = 'button';
  nav.append(back, skip, next);
  bubble.append(who, title, say, quip, tryIt, nav);
  if (guide) bubble.style.setProperty('--robot-accent', guide.accent);

  const sceneApp = lab.sceneApp;
  const state = {
    robot: null, spot: null, table: null, report: null, phase: 'away', step: -1, open: false,
    props: null, cable: null, raf: 0, mode: 'none', shown: false, travel: null, landedAt: 0, jobT0: null, jobDue: false, opening: null, size: null, benchOnLand: false,
  };
  // Keep animation time continuous across tab suspensions and shader compilation.
  let lastFrame, animationTime = 0;
  const now = () => animationTime;
  const opening = guide ? new OpeningSequence([
    { key: 'hello', text: guide.hello },
    { key: 'job', text: guide.action.line },
    { key: 'invite', text: guide.invite },
  ]) : null;
  state.opening = opening;

  // The shelf, with every lab's robot on it, is part of the room whether or not the guide is shown
  let shelf = null;
  if (sceneApp && sceneApp.scene) {
    shelf = createRobotShelf(sceneApp.mats || {});
    sceneApp.scene.add(shelf);
  }

  function setStatus() {
    if (!guide) { status.textContent = 'This lab has no robot guide.'; return; }
    const out = state.robot && state.phase !== 'travel-out';
    if (!state.robot) status.textContent = `${guide.name} is in the levibots hangar. Call ${guide.name} (or click ${guide.name} in the hangar) to watch the journey to the bench, the job there, and a tutorial of this lab.`;
    else if (!out) status.textContent = `${guide.name} is on the way back to the levibots hangar.`;
    else status.textContent = `${guide.name} is on the bench${state.report && !state.report.ok ? ` (the usual spots are taken: ${state.report.reason})` : ''}. Use ← → in the speech bubble, or Esc to close it.`;
    callBtn.textContent = out ? `Send ${guide.name} home` : `Call ${guide.name}`;
    jobBtn.disabled = !out || state.phase === 'travel-in';
    tutBtn.disabled = !out || state.phase === 'travel-in';
  }

  /* --- the bubble --- */
  function showBubble(mode) {
    state.mode = mode;
    state.open = true;
    if (!bubble.parentNode) document.body.appendChild(bubble);
    bubble.classList.add('open');
    renderBubble();
  }
  /** Closes the bubble on purpose (× or Esc): what it said, and where it was, are kept for reopenBubble. */
  function dismissBubble() {
    if (!state.open) return;
    state.closed = { mode: state.mode, place: state.bubblePlace ? { ...state.bubblePlace } : null,
      left: bubble.style.left, top: bubble.style.top, tail: bubble.dataset.tail };
    closeBubble();
  }
  /** Brings back the bubble closed by dismissBubble, at the same step and the same place on the screen. */
  function reopenBubble() {
    const c = state.closed;
    if (!c || !state.robot || state.phase !== 'landed') return false;
    state.closed = null;
    showBubble(c.mode);
    poseRobot();
    if (c.left) { bubble.style.left = c.left; bubble.style.top = c.top; bubble.dataset.tail = c.tail || 'none'; }
    state.bubblePlace = c.place;
    return true;
  }
  closeX.addEventListener('click', (ev) => { ev.stopPropagation(); dismissBubble(); });
  function closeBubble() {
    state.open = false;
    state.bubblePlace = null;
    state.mode = 'none';
    bubble.classList.remove('open');
  }

  function setText(node, text) { node.innerHTML = text ? speakersHTML(richHTML(text)) : ''; node.style.display = text ? '' : 'none'; }

  const OPENING_MODES = ['hello', 'job', 'invite'];
  function renderBubble() {
    if (!guide || !state.open) return;
    const steps = guide.steps;
    back.style.display = 'none';
    skip.style.display = 'none';
    next.style.display = '';
    back.disabled = false;
    whoStep.textContent = '';
    setText(title, '');
    setText(quip, '');
    setText(tryIt, '');
    bubble.dataset.mode = state.mode;
    if (OPENING_MODES.includes(state.mode)) {
      // the opening lines: ← and → step between them, as do the arrow keys
      const i = OPENING_MODES.indexOf(state.mode);
      whoStep.textContent = `${i + 1} / ${OPENING_MODES.length}`;
      setText(say, state.mode === 'hello' ? guide.hello : state.mode === 'job' ? guide.action.line : guide.invite);
      back.textContent = '←';
      back.title = 'Back to what I said before';
      back.style.display = i > 0 ? '' : 'none';
      if (state.mode === 'invite') {
        next.textContent = 'Show me';
        skip.textContent = 'Not now';
        skip.style.display = '';
      } else {
        next.textContent = '→';
        next.title = 'On to what I say next';
      }
    } else if (state.mode === 'step') {
      const step = steps[state.step];
      whoStep.textContent = `${state.step + 1} / ${steps.length}`;
      setText(title, step.title);
      setText(say, step.say(telemetry(lab), lab.state.params));
      setText(quip, step.quip);
      setText(tryIt, step.tryIt ? `Try it: ${step.tryIt}` : '');
      back.textContent = '← Back';
      back.title = '';
      back.style.display = '';
      back.disabled = state.step === 0;
      skip.textContent = 'Skip';
      skip.style.display = '';
      next.textContent = state.step === steps.length - 1 ? 'Finish' : 'Next →';
      next.title = '';
    } else if (state.mode === 'bye') {
      // the end of the tutorial: the farewell, and the way home
      setText(say, guide.farewell);
      back.textContent = '←';
      back.title = 'Back to the last step';
      back.style.display = '';
      skip.textContent = 'Start again';
      skip.style.display = '';
      next.textContent = 'Back to the hangar';
      next.title = `${guide.name} flies back to the levibots hangar`;
    } else if (state.mode === 'later') {
      setText(say, `No rush! Press Tutorial in the Robot guide panel whenever you like. I’ll be right here.`);
      next.textContent = 'OK';
      next.title = '';
    }
  }

  function poseRobot() {
    if (!state.robot || !guide) return;
    const s = state.robot.userData.state;
    const step = state.mode === 'step' ? guide.steps[state.step] : null;
    if (step && step.pose) Object.assign(s, step.pose);
    if (guide.robot === 'twinToneBot' && state.mode === 'step') {
      const t = telemetry(lab);
      s.entangle = Math.min(1, (t.en_floquet || 0) / 0.8);
    }
    if (guide.robot === 'nightOwlBot' && state.mode === 'step') {
      // Nyx's eyes show the lab's own bottle: their centres are as bright as the lab's dark core
      // is not, and the wing gratings sit at the lab's phase
      const t = telemetry(lab);
      s.core = Math.min(1, Math.max(0, t.dark_core_ratio || 0));
      s.phase = ((lab.state.params.phase_deg || 0) % 360) / 180;
    }
  }

  function goStep(index) {
    if (!guide) return;
    const steps = guide.steps;
    state.step = Math.max(0, Math.min(steps.length - 1, index));
    const step = steps[state.step];
    if (step.preset) clickPreset(step.preset);
    for (const [id, value] of step.set || []) setControl(id, value);
    if (step.plots && lab.workspace.focusPanels) lab.workspace.focusPanels(step.plots);
    if (step.cam) flyTo(step.cam);
    showBubble('step');
    poseRobot();
  }

  /* --- the opening lines: they move on only when the visitor clicks (or presses an arrow key) --- */
  function showOpening() {
    if (opening && opening.key) showBubble(opening.key);
  }
  function openingForward() { opening.forward(); showOpening(); }
  function openingBack() { opening.back(); showOpening(); }
  function finishTutorial() { showBench(); showBubble('bye'); }

  next.addEventListener('click', () => {
    if (state.mode === 'hello' || state.mode === 'job') openingForward();
    else if (state.mode === 'invite') goStep(0);
    else if (state.mode === 'step') {
      if (state.step < guide.steps.length - 1) goStep(state.step + 1);
      else finishTutorial();   // Finish
    } else if (state.mode === 'bye') sendHome();   // back to the dock
    else if (state.mode === 'later') closeBubble();
  });
  back.addEventListener('click', () => {
    if (OPENING_MODES.includes(state.mode)) openingBack();
    else if (state.mode === 'step' && state.step > 0) goStep(state.step - 1);
    else if (state.mode === 'bye') goStep(guide.steps.length - 1);
  });
  skip.addEventListener('click', () => {
    if (state.mode === 'invite') showBubble('later');
    else if (state.mode === 'bye') goStep(0);   // start again
    else closeBubble();
  });

  // The arrow keys belong to the bubble only while it is open; the capture phase keeps them from
  // also stepping the guided tour underneath.
  window.addEventListener('keydown', (ev) => {
    if (!state.open || !state.robot || select.open) return;
    const t = ev.target;
    if (t && (t.tagName === 'INPUT' || t.tagName === 'SELECT' || t.tagName === 'TEXTAREA' || t.isContentEditable)) return;
    if (ev.metaKey || ev.ctrlKey || ev.altKey) return;
    let handled = true;
    if (ev.key === 'ArrowRight' && next.style.display !== 'none') next.click();
    else if (ev.key === 'ArrowLeft' && back.style.display !== 'none' && !back.disabled) back.click();
    else if (ev.key === 'Escape') dismissBubble();
    else handled = false;
    if (handled) { ev.preventDefault(); ev.stopPropagation(); }
  }, true);

  /* --- placing the bubble next to the robot's head, every frame --- */
  const head = new THREE.Vector3();
  const robotBox = new THREE.Box3();
  const corner = new THREE.Vector3();
  function screenRect() {
    const canvas = sceneApp && sceneApp.renderer && sceneApp.renderer.domElement;
    return canvas && canvas.getBoundingClientRect ? canvas.getBoundingClientRect() : null;
  }
  // a typical bubble's height (px), from which its fixed bottom edge is set beside the robot's head
  const BUBBLE_REF_H = 190;
  let pointerOnBubble = false;
  // A bubble the visitor has dragged stays where they put it, from step to step, instead of
  // following the robot; a double click on its title bar hands it back to the robot.
  const dragBubble = {
    raise: false,
    onStart: () => { state.pinned = {}; bubble.dataset.tail = 'none'; },
    onEnd: () => {
      const r = bubble.getBoundingClientRect();
      state.pinned = { left: r.left, bottom: r.bottom };
    },
    onReset: () => { state.pinned = null; state.bubblePlace = null; placeBubble(); },
  };
  for (const handle of [who, title]) makeDraggable(bubble, handle, dragBubble);
  function placeBubble() {
    if (!state.open || !state.robot) return;
    if (state.pinned) {
      if (state.pinned.bottom === undefined) return;   // being dragged
      // its bottom edge is what stays put, so that its buttons do not move as its text changes
      const w = bubble.offsetWidth, h = bubble.offsetHeight;
      const left = Math.max(80 - w, Math.min(window.innerWidth - 80, state.pinned.left));
      const top = Math.max(0, Math.min(window.innerHeight - 38, state.pinned.bottom - h));
      bubble.style.left = `${Math.round(left)}px`;
      bubble.style.top = `${Math.round(top)}px`;
      bubble.dataset.tail = 'none';
      return;
    }
    const rect = screenRect();
    if (!rect) return;
    let minLeft = rect.left + 8;
    const dockEl = document.getElementById('ux-dock');
    if (dockEl && !dockEl.classList.contains('minimised') && dockEl.querySelector('.ux-tools, .ux-panel:not(.ux-off)')) {
      const d = dockEl.getBoundingClientRect();
      if (d.right > minLeft && d.width < rect.width * 0.6) minLeft = d.right + 10;
    }
    let maxRight = Math.min(rect.right, window.innerWidth) - 8;
    // and left of the controls drawer, when it is open
    const drawerEl = document.getElementById('drawer') || document.getElementById('controls-drawer');
    if (drawerEl && !drawerEl.classList.contains('collapsed') && !drawerEl.classList.contains('minimised') && !drawerEl.classList.contains('moved')) {
      const d = drawerEl.getBoundingClientRect();
      if (d.width > 0 && d.left < maxRight && d.width < rect.width * 0.6) maxRight = d.left - 10;
    }
    const w = bubble.offsetWidth;
    const h = bubble.offsetHeight;
    // On the bench the bubble is placed from the robot's resting box, not from where its parts are
    // this frame: a robot that turns or bobs at its job must not drag its buttons away from the pointer
    const rest = state.phase === 'landed' ? state.restBox : null;
    if (rest) head.set((rest.min.x + rest.max.x) / 2, rest.min.y + 0.92 * (rest.max.y - rest.min.y), (rest.min.z + rest.max.z) / 2);
    else { head.set(0, state.robot.userData.height * 0.92, 0); state.robot.localToWorld(head); }
    head.project(sceneApp.camera);
    const px = rect.left + ((head.x + 1) / 2) * rect.width;
    const py = rect.top + ((1 - head.y) / 2) * rect.height;
    const inView = head.z < 1 && px > rect.left && px < rect.right && py > rect.top && py < rect.bottom;
    let left, top, side;
    if (inView) {
      // beside the whole robot, not over it: its extent on the screen from its bounding box
      if (rest) robotBox.copy(rest); else robotBox.setFromObject(state.robot);
      let sx0 = px, sx1 = px;
      for (const x of [robotBox.min.x, robotBox.max.x]) for (const y of [robotBox.min.y, robotBox.max.y]) for (const z of [robotBox.min.z, robotBox.max.z]) {
        corner.set(x, y, z).project(sceneApp.camera);
        const cx = rect.left + ((corner.x + 1) / 2) * rect.width;
        sx0 = Math.min(sx0, cx);
        sx1 = Math.max(sx1, cx);
      }
      const roomRight = maxRight - (sx1 + 18);
      const roomLeft = (sx0 - 18) - minLeft;
      side = roomRight >= w || roomRight >= roomLeft ? 'right' : 'left';
      left = side === 'right' ? sx1 + 18 : sx0 - 18 - w;
      // the bubble hangs from a fixed bottom edge, so that its buttons stay put as its text grows
      // or shrinks from one step to the next
      top = py + 0.35 * BUBBLE_REF_H - h;
    } else {
      side = 'none';
      left = minLeft;
      top = rect.bottom - h - 70;
    }
    left = Math.max(minLeft, Math.min(maxRight - w, left));
    top = Math.max(rect.top + 8, Math.min(Math.min(rect.bottom, window.innerHeight) - h - 8, top));
    const bottom = top + h;
    // Keep still while the pointer is on the bubble (or a button is held down), and do not follow the
    // robot's small idle motions: a button that moves between press and release loses its click.
    const last = state.bubblePlace;
    if (last && (pointerOnBubble || (Math.abs(left - last.left) < 14 && Math.abs(bottom - last.bottom) < 14 && side === last.side))) {
      if (last.h !== h) { bubble.style.top = `${Math.round(last.bottom - h)}px`; last.h = h; }
      return;
    }
    state.bubblePlace = { left, bottom, side, h };
    bubble.style.left = `${Math.round(left)}px`;
    bubble.style.top = `${Math.round(top)}px`;
    bubble.dataset.tail = side;
    bubble.style.setProperty('--tail-y', `${Math.round(Math.max(18, Math.min(h - 18, py - top)))}px`);
  }
  bubble.addEventListener('pointerenter', () => { pointerOnBubble = true; });
  bubble.addEventListener('pointerleave', () => { pointerOnBubble = false; });

  /* --- the job on the bench --- */
  function startJobMotion() { state.jobT0 = now(); }
  // Both wheeled guides follow an axle arc. With radius in robot units
  // the encoder distances used by wheels and treads stay independent of scale.
  function rollOnBench(turn,radius) {
    const {robot,spot} = state;
    const rs = robot.userData.state;
    const yaw = spot.yaw+turn;
    robot.rotation.y = yaw;
    robot.position.x = spot.x+spot.scale*radius*(Math.cos(spot.yaw)-Math.cos(yaw));
    robot.position.z = spot.z+spot.scale*radius*(Math.sin(yaw)-Math.sin(spot.yaw));
    rs.steer = turn;
    rs.drive = radius*turn;
  }
  function finishJobMotion() {
    if (!state.robot || state.jobT0 === null) return;
    const a = guide.action;
    const rs = state.robot.userData.state;
    state.robot.rotation.y = state.spot.yaw;
    if (a.kind === 'walk') rs.walk = 0;
    if (a.kind === 'tweak' || a.kind === 'tones') rollOnBench(0,0);
    if (a.kind === 'tweak') rs.tweak = 0;
    if (a.kind === 'lower') { rs.lower = 0; rs.reading = 0; }
    if (a.kind === 'rf') { rs.rf = 0.4; rs.show = 0; }
    if (a.kind === 'tones') { rs.beams = 1; rs.entangle = 0.8; }
    if (a.kind === 'slm') { rs.spread = 0; rs.turn = 0; rs.core = 0; rs.phase = 1; }
    state.jobT0 = null;
  }
  // A return request may arrive halfway through a job. Keep the current
  // pose and retrace the same supported steps or wheel arc before liftoff.
  function parkForDeparture() {
    if (state.jobT0 === null) return null;
    const rs = state.robot.userData.state;
    const { walk, tweak, steer, lower, reading, rf, show, turn, spread, core, phase, beams, entangle } = rs;
    switch (guide.action.kind) {
      case 'walk':
        return { duration: 1.48*walk, pose(k) { rs.walk = k*walk; } };
      case 'tweak':
        return { duration: .68, pose(k) { rollOnBench(k*steer,.105); rs.tweak = k*tweak; } };
      case 'lower':
        return { duration: .64, pose(k) { rs.lower = k*lower; rs.reading = k*k*reading; } };
      case 'rf':
        return { duration: .32, pose(k) { rs.rf = .4+k*(rf-.4); rs.show = k*show; } };
      case 'tones':
        return { duration: .36, pose(k) {
          rollOnBench(k*steer,.21);
          rs.beams = k*beams;
          rs.entangle = .8+k*(entangle-.8);
        } };
      case 'slm':
        return { duration: .59, pose(k) {
          rs.turn = k*turn;
          rs.spread = k*spread;
          rs.core = k*core;
          rs.phase = 1-k*(1-phase);
        } };
    }
  }
  function jobFrame(t) {
    const a = guide.action;
    const w = t - state.jobT0;
    const T = ACTION_S[a.kind];
    if (w >= T) { finishJobMotion(); return; }
    const robot = state.robot;
    const s = state.spot;
    const rs = robot.userData.state;
    const look = a.look ? Math.atan2(a.look[0] - s.x, a.look[2] - s.z) : s.yaw;
    if (a.kind === 'tweak') {
      const turn = smooth(w/1.26)*smooth((T-w)/1.26);
      rollOnBench((lerpAngle(s.yaw,look,1)-s.yaw)*turn,.105);
      rs.tweak = smooth((w-.85)/.48)*smooth((T-w-.85)/.48);
    } else if (a.kind === 'lower') {
      // The crane parks the carriage, then lowers the gripper and checks
      // the height with its side laser, leaving both columns planted.
      rs.lower = smooth(w/1.54)*smooth((T-w)/1.54);
      rs.reading = smooth((w-1.13)/.52)*smooth((T-w-1.07)/.48);
      rs.showTime = w;
    } else if (a.kind === 'rf') {
      // the rf drive turns up (the rods glow, the particle jiggles harder, the smile grows), the
      // particle is lit for show, and the drive goes back to where it idles
      const up = smooth(w / 1.0) * (1 - smooth((w - (T - 1.0)) / 1.0));
      rs.rf = 0.4 + 0.6 * up;
      rs.show = smooth((w - 0.4) / 0.8) * (1 - smooth((w - (T - 0.8)) / 0.8));
    } else if (a.kind === 'walk') {
      rs.pivot = lerpAngle(s.yaw,look,1)-s.yaw;
      rs.walk = Math.min(1,Math.min(w,T-w)/1.94);
    } else if (a.kind === 'tones') {
      const turn = .235*Math.sin(2*Math.PI*w/T)*Math.sin(Math.PI*w/T);
      rollOnBench(turn,.21);
      rs.beams = smooth(w / 1.0);
      rs.entangle = 0.8 * smooth(w / T);
    } else if (a.kind === 'slm') {
      // the head turns to the SLM (an owl turns its head, not its body), the wing gratings turn
      // the phase through half a turn, and the centres of the eyes go dark as θ reaches 180°
      const turn = smooth(w / 1.0) * (1 - smooth((w - (T - 1.0)) / 1.0));
      rs.turn = lerpAngle(0, look - s.yaw, turn);
      rs.spread = .29*turn;
      rs.phase = smooth((w - 1.0) / (T - 2.2));
      rs.core = 0.5 * (1 + Math.cos(Math.PI * rs.phase));
    }
  }

  /* --- journeys between the dock and the table --- */
  function clearProps() {
    if (state.props) { if (state.props.parent) state.props.parent.remove(state.props); disposeTree(state.props); state.props = null; }
    if (state.cable) { if (state.cable.parent) state.cable.parent.remove(state.cable); disposeTree(state.cable); state.cable = null; }
  }
  function clearJump() {
    if (!state.fx) return;
    for (const fx of state.fx) { sceneApp.scene.remove(fx); disposeTree(fx); }
    state.fx = null;
  }
  function startTravel(dir, from, to) {
    clearJump();
    clearProps();
    let kind = guide.entrance;
    // round the monitor, the chamber and everything else in the way (see planRoute)
    if (!state.size) state.size = robotSize(state.robot);
    const solids = travelSolids(sceneApp, [shelf, state.robot, state.perchLift]);
    const route = planRoute(kind,from,to,solids,state.size,state.table);
    // Never fly through an obstacle when the route search fails.
    if (!route.clear) kind = 'apparate';
    state.travel = { dir, kind, from, to, route, t0: now(), T: TRAVEL_S[kind] + .65 };
    state.props = travelProps(kind, state.robot.userData.height, state.robot.userData.backpack || null);
    state.robot.add(state.props);
    if (kind === 'thread') { state.cable = threadCable(kind, from, to, route); sceneApp.scene.add(state.cable); }
    // a quantum jump leaves a sparkle where they vanish and one where they appear
    if (kind === 'apparate') {
      const source = from.dock ? outsideBay(from) : from;
      const target = to.dock ? outsideBay(to) : to;
      state.fx = [quantumSparkle(source.pos,source.scale,true),
        quantumSparkle(target.pos,target.scale),photonTransfer(source,target)];
      for (const fx of state.fx) sceneApp.scene.add(fx);
    }
    // Nyx's perch rises out of the table for an arrival (it is already up for a departure); the
    // robot's own perch stays on the dock
    if (guide.robot === 'nightOwlBot') {
      const spot = dir === 'in' ? state.spot : { x: from.pos[0], z: from.pos[2], yaw: from.yaw, scale: from.scale };
      if (!state.perchLift) { state.perchLift = perchLift(spot, sceneApp.mats || {}); sceneApp.scene.add(state.perchLift); }
      if (state.robot.userData.perch) state.robot.userData.perch.visible = false;
    }
    state.phase = dir === 'in' ? 'travel-in' : 'travel-out';
    state.benchOnLand = true;
  }
  // Orbiting or zooming during the trip gives control back to the user.
  sceneApp?.controls?.addEventListener?.('start',() => {
    if (!state.travel) return;
    state.benchOnLand = false;
    state.travel.framed = true;
    if (sceneApp.diegetic) sceneApp.diegetic.camAnim = null;
  });
  function travelFrame(t) {
    const tr = state.travel;
    const u = (t - tr.t0) / tr.T;
    // Frame the hangar and the front-left pad together once, after warm-up.
    // On departure pull back while the guide puts its tools away.
    if (!tr.framed) {
      tr.framed = true;
      if (sceneApp.diegetic?.flyTo) {
        const {camera,diegetic} = sceneApp;
        const zoom = lab.fitGuideBench?.() ?? camera.zoom;
        // Leave room above the preview toolbar for the ripple on the floor.
        // Hold this same wide shot throughout the crossing.
        const lift = 'levReach' in state.robot.userData.state;
        const showFloor = lab.botPreview && lift;
        const pad = Math.min(1.3,Math.max(showFloor ? .92 : 1,1.34*zoom/camera.aspect));
        // Look past the right corner of the bench so the book and desk
        // don't hide the field's footprint below the hangar.
        const target = lift ? [2.4,showFloor ? 1.54 : .87,-.28] : [.7,2.14,-.28];
        const wide = lift ? [-6.4,11.4,29.8] : [-15,11,26.8];
        const pos = wide.map((v,i)=>target[i]+(v-target[i])*pad);
        sceneApp.cameraTargetPos = null;
        diegetic.flyTo(pos,target,1150,{ easeIn: true });
        tr.overview = diegetic.camAnim;
      }
    } else if (sceneApp.cameraTargetPos ||
        (sceneApp.diegetic?.camAnim && sceneApp.diegetic.camAnim !== tr.overview)) {
      state.benchOnLand = false;  // A bookmark picked during the trip wins.
    }
    if (tr.park) {
      tr.park.pose(smooth((tr.t0-t)/tr.park.duration));
      if (u < 0) return;
      tr.park = null;
    }
    const pose = travelPose(tr.kind, tr.from, tr.to, u, tr.route);
    const robot = state.robot;
    const rs = robot.userData.state;
    robot.position.fromArray(pose.pos);
    robot.rotation.set(pose.pitch || 0, pose.yaw, pose.roll, 'YXZ');
    robot.scale.setScalar(Math.max(0.001, pose.scale));
    rs.rotors = pose.rotors;
    if ('levReach' in rs) {
      const [x,y,z] = pose.pos;
      rs.levReach = Math.max(0,y-FLOOR_Y)/pose.scale;
      // Keep the lower projection on the floor. The higher one follows the
      // shelf or the desk, with the inward edge normal expressed in world axes.
      const edge = rs.levEdge ??= {};
      if (pose.inBay) {
        const dock = tr.dir==='in' ? tr.from : tr.to;
        edge.nx = -Math.sin(SHELF.yaw);
        edge.nz = -Math.cos(SHELF.yaw);
        edge.inset = (SHELF.depth/2+(x-SHELF.centre[0])*edge.nx+(z-SHELF.centre[1])*edge.nz)/pose.scale;
        edge.reach = Math.max(0,y-dock.pos[1])/pose.scale;
        edge.band = .4/pose.scale;
      } else if (state.table) {
        const {min,max} = state.table;
        const left = x-min.x, right = max.x-x, back = z-min.z, front = max.z-z;
        const inset = Math.min(left,right,back,front);
        edge.inset = inset/pose.scale;
        edge.nx = inset===left ? 1 : inset===right ? -1 : 0;
        edge.nz = edge.nx ? 0 : inset===back ? 1 : -1;
        edge.reach = Math.max(0,y-max.y)/pose.scale;
        edge.band = null;
      } else rs.levEdge = null;
      if ('charge' in rs) rs.charge = pose.charge || 0;
      else {
        rs.lev = pose.lev || 0;
        rs.splay = pose.splay || 0;
      }
    }
    if ('spread' in rs) rs.spread = pose.spread || 0;
    if (state.fx) {
      const k = (u-(tr.from.dock ? BAY_FRACTION : 0))/(tr.from.dock || tr.to.dock ? 1-BAY_FRACTION : 1);
      state.fx[0].userData.set((k-.01)/.38);
      state.fx[1].userData.set((k-.59)/.38);
      state.fx[2].userData.set((k-.34)/.30);
    }
    if (state.perchLift) {
      const k = Math.min(1, Math.max(0, u));
      // up before the owl comes in to land; down once it has flown
      state.perchLift.userData.set(tr.dir === 'in' ? (k - 0.2) / 0.5 : 1 - (k - 0.25) / 0.45);
    }
    // jets (Freida's): a burst to lift off, and a burn to slow the last of the descent
    if ('thrust' in rs) {
      // Time the burn to the flying portion only. Sliding in the bay used
      // to consume most of the take-off burst.
      const progress = (u-(tr.from.dock ? BAY_FRACTION : 0))/(1-BAY_FRACTION);
      rs.clearance = Math.max(0,pose.pos[1])/Math.max(.05,pose.scale);
      rs.thrust = pose.inBay ? 0 : jetThrust(progress) * smooth(rs.clearance/.22);
    }
    if ('flap' in rs) rs.flap = pose.flap;
    if ('walk' in rs) rs.walk = pose.walk;
    if (state.props) {
      state.props.visible = tr.kind === 'parachute' ? pose.canopy > 0 : pose.cables;
      if (pose.cables) {
        const f = (u-(tr.from.dock ? BAY_FRACTION : 0))/(1-BAY_FRACTION);
        // Hook the load before it rises and reel up after setting it down.
        const latched = smooth(f/.076)*(tr.to.dock ? smooth((1-f)/.076) : 1);
        state.props.position.y = (1-latched)*15/pose.scale;
      }
      if (pose.cables) for (const cable of state.props.children) {
        cable.rotation.x = -pose.pitch;
        cable.scale.y = Math.max(.01, (15-pose.pos[1])/pose.scale - cable.position.y);
      }
      if (tr.kind === 'parachute') state.props.scale.setScalar(Math.max(0.05, pose.canopy));
    }
    if (u >= 1) {
      robot.rotation.set(0, tr.to.yaw, 0, 'YXZ');
      state.travel = null;
      clearJump();
      if ('levReach' in rs) rs.levEdge = null;
      if ('lev' in rs) rs.lev = 0;
      if ('spread' in rs) rs.spread = 0;
      if (tr.dir === 'in') land(t);
      else docked();
    }
  }
  function land(t) {
    state.phase = 'landed';
    state.landedAt = t;
    if (state.benchOnLand && !select.pending) showBench();
    state.benchOnLand = false;
    // the robot's resting box, widened to the same reach whichever way it turns (see placeBubble)
    const props = state.props && state.props.parent === state.robot ? state.props : null;
    if (props) state.robot.remove(props);   // the parachute or cables are not the robot
    state.robot.updateMatrixWorld(true);
    const box = new THREE.Box3().setFromObject(state.robot);
    if (props) state.robot.add(props);
    const c = box.getCenter(new THREE.Vector3());
    const reach = Math.max(box.max.x - c.x, box.max.z - c.z, c.x - box.min.x, c.z - box.min.z);
    state.restBox = new THREE.Box3(new THREE.Vector3(c.x - reach, box.min.y, c.z - reach), new THREE.Vector3(c.x + reach, box.max.y, c.z + reach));
    if (state.cable) { sceneApp.scene.remove(state.cable); disposeTree(state.cable); state.cable = null; }
    opening.start();
    state.jobDue = true;   // the job starts once the landing is over, whatever is on show
    if (!select.pending) showOpening();
    setStatus();
  }
  function landingFrame(t) {
    // the parachute folds and the crane cables go back up while the robot says hello
    const v = (t - state.landedAt) / LANDING_S;
    if (state.props) {
      if (state.props.userData.layout) {
        // down behind the robot, a moment on the table, then reeled into its pack
        const w = t - state.landedAt;
        state.props.scale.setScalar(1);
        state.props.userData.layout(parachutePose(w, state.robot.userData.height, state.robot.userData.backpack || [0, state.robot.userData.height * 0.75, 0]));
        if (w >= PARACHUTE_S) clearProps();
      } else {
        state.props.position.y = 9*smooth(v);
        if (v >= 1) clearProps();
      }
    }
    const rs = state.robot.userData.state;
    rs.rotors = 0;
    // the landing burn dies away just after touch-down
    if ('thrust' in rs) rs.thrust = 0;
    if (guide.entrance === 'thread') rs.walk = 0;
    if (guide.entrance === 'glide' || guide.entrance === 'swoop') rs.flap = 0;
  }
  function docked() {
    clearProps();
    const rs = state.robot.userData.state;
    if ('walk' in rs) rs.walk = 0;
    if ('flap' in rs) rs.flap = 0;
    rs.rotors = 0;
    if ('thrust' in rs) rs.thrust = 0;
    if (state.perchLift) {   // its materials are the scene's own: only its geometry is let go
      sceneApp.scene.remove(state.perchLift);
      state.perchLift.traverse((o) => { if (o.geometry) o.geometry.dispose(); });
      state.perchLift = null;
    }
    if (state.robot.userData.perch) state.robot.userData.perch.visible = true;
    if (shelf) shelf.userData.dock(lab.key);
    if (!select.pending && state.benchOnLand) showBench();
    state.benchOnLand = false;
    state.robot = null;
    state.closed = null;
    state.phase = 'away';
    state.jobT0 = null;
    closeBubble();
    if (bubble.parentNode) bubble.parentNode.removeChild(bubble);
    setStatus();
  }

  /* --- every frame: the dock idles, and the robot that is out does what it is doing --- */
  function frame() {
    state.raf = 0;
    const wall = (window.performance ? window.performance.now() : Date.now()) / 1000;
    animationTime += Math.min(.067, Math.max(0, wall - (lastFrame ?? wall)));
    lastFrame = wall;
    const t = now();
    if (shelf) shelf.userData.tick(t);
    if (select.open) renderLivePortraits();
    const robot = state.robot;
    if (robot) {
      if (state.travel) travelFrame(t);
      else {
        if (state.phase === 'landed' && (state.props || t - state.landedAt < LANDING_S + 0.1)) landingFrame(t);
        if (state.jobDue && t - state.landedAt >= (guide.entrance === 'parachute' ? PARACHUTE_S : LANDING_S)) { state.jobDue = false; startJobMotion(); }
        if (state.jobT0 !== null) jobFrame(t);
      }
      if (state.robot) state.robot.userData.tick(t);
      placeBubble();
    }
    // Finish the flight (including folding the canopy or retrieving the
    // crane) before moving the camera. Docking removes state.robot entirely.
    if (select.pending && !flightBusy()) openRobotDock(select.pending);
    if (!lab.botPreview) state.raf = (window.requestAnimationFrame || setTimeout)(frame);
  }

  function call() {
    if (!guide || !sceneApp || !sceneApp.scene || !shelf) return;
    if (state.robot && state.phase !== 'travel-out') return;
    let from;
    if (!state.robot) {
      state.robot = shelf.userData.undock(lab.key);
      from = shelf.userData.placeOf(lab.key);
    } else {
      from = poseOf(state.robot);   // turned round on the way home
    }
    const robot = state.robot;
    const layout = benchLayout(sceneApp, robot);
    const { spot, report } = chooseSpot(robot, guide.spots, layout, guide.bench);
    state.table = layout?.table;
    state.spot = spot;
    state.report = report;
    if (!spot) {
      if (!state.travel) docked();
      setStatus();
      status.textContent = 'No clear landing area. Move the equipment and call again.';
      return;
    }
    robot.position.fromArray(from.pos);
    robot.rotation.set(0, from.yaw, 0);
    robot.scale.setScalar(from.scale);
    if (guide.robot === 'spiderBot') robot.userData.state.walk = 0;
    state.jobT0 = null;
    state.jobDue = false;
    closeBubble();
    // The camera comes down to the bench after landing.
    startTravel('in', from, { pos: [spot.x, 0, spot.z], yaw: spot.yaw || 0, scale: spot.scale || 1 });
    setStatus();
  }

  function sendHome() {
    if (!state.robot || state.phase === 'travel-out' || !shelf) return;
    const park = parkForDeparture();
    finishJobMotion();
    state.jobDue = false;
    closeBubble();
    const rs = state.robot.userData.state;
    if (guide.robot === 'twinToneBot') rs.beams = 0;
    startTravel('out', poseOf(state.robot), shelf.userData.placeOf(lab.key));
    if (park?.duration) {
      state.props.visible = false;
      state.travel.park = park;
      state.travel.t0 += park.duration;
      park.pose(1);
    }
    setStatus();
  }

  callBtn.addEventListener('click', () => (state.robot && state.phase !== 'travel-out' ? sendHome() : call()));
  function replayJob() {
    if (!state.robot || state.travel) return;
    state.jobDue = false;
    finishJobMotion();
    startJobMotion();
  }
  jobBtn.addEventListener('click', () => {
    if (!state.robot || state.travel) return;
    replayJob();
    opening.show(1);
    showOpening();
  });
  tutBtn.addEventListener('click', () => { if (state.robot && !state.travel) goStep(0); });

  /* --- the levibots dock: clicking it (or 'Meet the levibots' in the Labs menu, or 'levibots dock' in
   * the Go to menu) flies the camera to
   * the dock and opens a character select, one card per robot; the arrow keys or a click move the
   * highlight (the highlighted robot does a little flourish on its tier), Enter or the button visits
   * that robot's lab with it as the guide (or calls this lab's robot to the bench), and Escape or
   * Back flies the camera back to the bench --- */
  const DOCK_LABS = Object.keys(SHELF_SLOTS);
  const select = { open: false, pending: null, index: 0, rot: 0, cards: [], dragging: false };
  const menu = el('div', 'ux-dock-select');
  menu.setAttribute('role', 'dialog');
  menu.setAttribute('aria-label', 'levibots: choose a robot');
  // the carousel: the robots stand on a turntable, the one at the front under a spotlight
  const stage = el('div', 'ux-dock-stage');
  stage.append(el('div', 'ux-dock-floor'));
  // the spotlight comes down from the lab's ceiling, out of focus behind, onto the robot in front
  const spot = el('div', 'ux-dock-spot');
  const cardRow = el('div', 'ux-dock-cards');
  cardRow.setAttribute('role', 'listbox');
  const prevBtn = el('button', 'ux-dock-arrow prev', '‹');
  prevBtn.type = 'button';
  prevBtn.setAttribute('aria-label', 'Turn to the previous robot');
  const nextBtn = el('button', 'ux-dock-arrow next', '›');
  nextBtn.type = 'button';
  nextBtn.setAttribute('aria-label', 'Turn to the next robot');
  stage.append(cardRow, prevBtn, nextBtn);
  const menuFoot = el('div', 'ux-dock-foot');
  const goBtn = el('button', 'ux-btn primary ux-dock-go');
  goBtn.type = 'button';
  const backBtn = el('button', 'ux-btn ux-dock-back', '← Back');
  backBtn.type = 'button';
  const hint = el('span', 'ux-dock-hint', '← → or drag to turn · click a robot for its story · Enter go · Esc back');
  menuFoot.append(backBtn, hint);
  const meter = el('output','ux-dock-fps','FPS');
  meter.setAttribute('aria-live','off');
  if (!lab.botPreview) menuFoot.append(meter);
  menu.append(spot, stage, menuFoot);
  for (const [i, slotLab] of DOCK_LABS.entries()) {
    const g = ROBOT_GUIDES[slotLab] || {};
    const card = el('button', 'ux-dock-card');
    card.type = 'button';
    card.setAttribute('role', 'option');
    card.dataset.lab = slotLab;
    card.style.setProperty('--robot-accent', g.accent || '#8ab4ff');
    const portrait = el('span', 'ux-dock-portrait');
    card.portrait = portrait;
    // the robot's story, which comes up when it is clicked, holds the button that calls it or visits its lab
    const bio = el('span', 'ux-dock-bio', g.bio || '');
    card.bio = bio;
    card.append(
      el('span', 'ux-dock-name', ROBOT_NAMES[LAB_ROBOT_FOR[slotLab]]),
      el('span', 'ux-dock-lab', slotLab === lab.key ? `${LAB_TITLES[slotLab]} · this lab` : LAB_TITLES[slotLab]),
      bio,
    );
    card.insertBefore ? card.insertBefore(portrait, card.firstChild) : null;
    // a click on a robot at the side turns it to the front and tells its story; a click on the robot
    // at the front shows or hides its story
    card.addEventListener('click', () => {
      if (select.dragMoved) return;
      if (select.index === i) card.classList.toggle('show-bio');
      else { highlight(i); card.classList.add('show-bio'); }
    });
    cardRow.appendChild(card);
    select.cards.push(card);
  }
  prevBtn.addEventListener('click', () => highlight(select.index - 1));
  nextBtn.addEventListener('click', () => highlight(select.index + 1));
  /** Places the robots round the turntable for a turn of `rot` (in robots; the front one is rot). */
  function layoutCarousel(rot = select.rot) {
    const n = DOCK_LABS.length;
    const width = window.innerWidth || 1200;
    const R = Math.min(500, width * (width <= 640 ? .48 : width <= 900 ? .42 : .35));
    select.cards.forEach((card, i) => {
      let d = ((i - rot) % n + n) % n;
      if (d > n / 2) d -= n;
      const a = (d / n) * 2 * Math.PI;
      const x = Math.sin(a) * R, z = (Math.cos(a) - 1) * R * 0.9;
      const front = Math.max(0, Math.cos(a));
      card.style.transform = `translate(-50%, 0) translate3d(${x.toFixed(1)}px, ${(-z * 0.12).toFixed(1)}px, ${z.toFixed(1)}px) scale(${(0.7 + 0.3 * front).toFixed(3)})`;
      card.style.zIndex = String(Math.round(100 + 100 * Math.cos(a)));
      card.style.opacity = (0.15 + 0.85 * (0.5 + 0.5 * Math.cos(a)) ** 1.5).toFixed(3);
      card.style.setProperty('--front', front.toFixed(3));
    });
  }
  // dragging the turntable turns it; letting go settles on the nearest robot
  const SPACING = 150;
  stage.addEventListener('pointerdown', (ev) => {
    if (ev.target && ev.target.closest && ev.target.closest('.ux-dock-arrow')) return;
    select.dragging = { x: ev.clientX, rot: select.rot };
    select.dragMoved = false;
  });
  window.addEventListener('pointermove', (ev) => {
    if (!select.dragging || !select.open) return;
    const dx = ev.clientX - select.dragging.x;
    if (Math.abs(dx) > 6) { select.dragMoved = true; menu.classList.add('dragging'); }
    if (select.dragMoved) { select.rot = select.dragging.rot - dx / SPACING; layoutCarousel(); }
  });
  window.addEventListener('pointerup', () => {
    if (!select.dragging) return;
    const moved = select.dragMoved;
    select.dragging = false;
    menu.classList.remove('dragging');
    if (moved) highlight(Math.round(select.rot));   // (the click that ends a drag is ignored; the next press clears it)
  });
  // Use one fixed WebGL buffer. The front portrait gets the full resolution,
  // while smaller side portraits use just a corner of the same buffer.
  const portraitHeight = 540, sideHeight = 300, portraitAspect = 5 / 6;
  // Animation envelopes in model space. Reserve room above a resting pose
  // for the jets, the twins' jump, the magnetic lift and Nyx's wing tips.
  const showHeight = { goggleBot: 2.5, twinToneBot: 2.55, nightOwlBot: 2.14 };
  const headroom = { goggleBot: .042, twinToneBot: .035, spiderBot: .035 };
  /** The live robots pose in their own lighting. Emblems stand in without WebGL. */
  function renderPortraits() {
    if (select.studio || !shelf || typeof document === 'undefined') return;
    select.studio = { shots: [], frame: 0 };
    try {
      const canvas = document.createElement('canvas');
      if (!canvas.getContext || typeof THREE.WebGLRenderer !== 'function') throw new Error('no WebGL');
      const renderer = new THREE.WebGLRenderer({ canvas, alpha: true, antialias: true });
      renderer.setPixelRatio(1);
      renderer.setSize(portraitHeight * portraitAspect, portraitHeight, false);
      renderer.setScissorTest(true);
      renderer.outputColorSpace = THREE.SRGBColorSpace;
      renderer.toneMapping = THREE.ACESFilmicToneMapping;
      select.studio.renderer = renderer;
      for (const [i, slotLab] of DOCK_LABS.entries()) {
        let slot = shelf.userData.slots[slotLab];
        if (!slot || !slot.robot) continue;
        // Never reparent the active guide or measure its in-flight bounds.
        // Reuse a single independent portrait across entries and departures.
        if (slotLab === lab.key) slot = { key: slot.key, robot: buildShelfRobot(slot.key), portrait: true };
        const scene = new THREE.Scene();
        const accent = new THREE.Color((ROBOT_GUIDES[slotLab] || {}).accent || '#8ab4ff');
        scene.add(new THREE.HemisphereLight(0xe8eeff, 0x2a3140, 2.4));
        const key = new THREE.DirectionalLight(0xffffff, 3.4);
        key.position.set(2, 4, 5);
        scene.add(key);
        const rim = new THREE.DirectionalLight(accent, 2.2);
        rim.position.set(-3, 2, -4);
        scene.add(rim);
        const holder = new THREE.Group();
        holder.rotation.y = 0.35;
        scene.add(holder);
        if (slot.portrait) holder.add(slot.robot);
        const camera = new THREE.PerspectiveCamera(26, portraitAspect, 0.05, 60);
        // framed once, on the robot at rest
        const shot = { slot, scene, holder, camera, ctx: null };
        sit(shot, (bot) => {
          bot.position.set(0, 0, 0);
          bot.rotation.set(0, 0, 0);
          holder.updateMatrixWorld(true);
          // framed on what shows (the folded rotors and unlit jets would make a robot look small)
          const box = new THREE.Box3();
          bot.traverseVisible((o) => { if (o.isMesh) box.expandByObject(o); });
          const c = box.getCenter(new THREE.Vector3());
          const size = box.getSize(new THREE.Vector3());
          const restHeight = Math.max(size.y, size.x / portraitAspect);
          const h = Math.max(restHeight * 1.14, showHeight[slot.key] || 0);
          const dist = h / (2 * Math.tan(THREE.MathUtils.degToRad(camera.fov / 2)));
          // a little room above, for hops and hovers
          camera.position.set(c.x, c.y + 0.16 * h, c.z + dist);
          camera.lookAt(c.x, c.y + (headroom[slot.key] || .015) * h, c.z);
        });
        const cv = document.createElement('canvas');
        shot.ctx = cv.getContext('2d');
        select.cards[i].portrait.appendChild(cv);
        select.cards[i].classList.add('has-portrait');
        select.studio.shots.push(shot);
      }
      renderLivePortraits(true);
    } catch (e) {
      select.studio.shots = [];
      for (const [i, slotLab] of DOCK_LABS.entries()) {
        const cv = document.createElement('canvas');
        if (!cv.getContext) continue;
        cv.width = 220; cv.height = 220;
        const ctx = cv.getContext('2d');
        if (!ctx || typeof ctx.arc !== 'function') continue;
        ctx.translate(110, 110);
        drawBotEmblem(ctx, slotLab, 90);
        select.cards[i].portrait.appendChild(cv);
      }
    }
  }

  /** Puts a robot in a studio's holder for `fn`, keeping its own hop and turn, then puts it back. */
  function sit(shot, fn) {
    const bot = shot.slot.robot;
    if (shot.slot.portrait) return fn(bot);
    const parent = bot.parent;
    shot.holder.add(bot);
    try { fn(bot); } finally {
      parent.add(bot);
      bot.updateMatrixWorld(true);
    }
  }

  /** Renders the live robots onto their cards. */
  function renderLivePortraits(initial = false) {
    const studio = select.studio;
    if (!studio || !studio.renderer || !studio.shots.length) return;
    studio.frame += 1;

    const r = studio.renderer;
    const nowS = now();
    if (!lab.botPreview && !initial) {
      const elapsed = performance.now() - select.sampleStart;
      select.frames++;
      if (elapsed >= 600) {
        const ms = elapsed / select.frames;
        meter.value = Math.round(1000/ms) + ' FPS · ' + ms.toFixed(1) + ' ms';
        select.sampleStart += elapsed;
        select.frames = 0;
      }
    }
    for (const [i,shot] of studio.shots.entries()) {
      // Keep the active gesture at the display rate. Stagger background
      // portraits so six canvases never need refreshing on one live frame.
      if (!initial && i !== select.index && (studio.frame+i)%6 !== 0) continue;
      const height = i === select.index ? portraitHeight : sideHeight;
      const width = height * portraitAspect;
      const cv = shot.ctx.canvas;
      if (cv.height !== height) {
        cv.width = width;
        cv.height = height;
      }
      r.setViewport(0, 0, width, height);
      r.setScissor(0, 0, width, height);
      sit(shot, (bot) => {
        if (shot.slot.portrait) {
          const picked = i === select.index;
          showOff(shot.slot,picked ? nowS-select.pickedAt : -1,picked ? 1 : 0);
          bot.userData.tick(nowS);
        }
        shot.holder.updateMatrixWorld(true);
        r.render(shot.scene, shot.camera);
      });
      shot.ctx.clearRect(0, 0, width, height);
      // WebGL's origin is at the bottom, canvas 2D's is at the top.
      shot.ctx.drawImage(r.domElement, 0, portraitHeight - height, width, height, 0, 0, width, height);
    }
  }


  /** What Enter does for the highlighted robot: { kind: 'call' | 'visit', label, href? } */
  function selectTarget(index = select.index) {
    const target = shelfMenu(lab.key, DOCK_LABS[index])[0];
    if (lab.botPreview && target.kind === 'visit') target.href += '&bots';
    return target;
  }
  function highlight(index) {
    const n = DOCK_LABS.length;
    // the turntable turns the short way round to the robot, from wherever it is now
    let step = ((index - select.rot) % n + n) % n;
    if (step > n / 2) step -= n;
    select.rot += step;
    select.index = (index % n + n) % n;
    select.pickedAt = now();
    const slotLab = DOCK_LABS[select.index];
    select.cards.forEach((c, i) => {
      c.classList.toggle('selected', i === select.index);
      c.setAttribute('aria-selected', String(i === select.index));
      if (i !== select.index) c.classList.remove('show-bio');
    });
    layoutCarousel();
    if (select.open && select.cards[select.index].focus) select.cards[select.index].focus({ preventScroll: true });
    menu.style.setProperty('--robot-accent', (ROBOT_GUIDES[slotLab] || {}).accent || '#8ab4ff');
    const target = selectTarget();
    goBtn.textContent = target.label;
    goBtn.dataset.kind = target.kind;
    const front = select.cards[select.index];
    if (front && front.bio && goBtn.parentNode !== front.bio) front.bio.appendChild(goBtn);
    if (shelf) shelf.userData.setFlourish(slotLab === lab.key ? null : slotLab);
  }
  // The guide view keeps the front-left pad inside the frame without
  // changing the lab's own bench bookmark.
  function showBench() {
    if (!guide || !sceneApp?.camera) return flyTo('bench');
    const {pos,target} = guide.bench;
    const zoom = lab.fitGuideBench?.() ?? sceneApp.camera.zoom;
    const extra = Math.min(1.46,Math.max(1,1.36*zoom/sceneApp.camera.aspect));
    flyCamera(pos.map((v,i) => target[i]+(v-target[i])*extra),target);
  }
  function flyCamera(pos, target) {
    const d = sceneApp && sceneApp.diegetic;
    if (d && typeof d.flyTo === 'function') { d.flyTo(pos, target, 1050, { easeIn: true }); return; }
    if (sceneApp && sceneApp.camera) {
      sceneApp.camera.position.fromArray(pos);
      if (sceneApp.controls && sceneApp.controls.target) { sceneApp.controls.target.fromArray(target); if (sceneApp.controls.update) sceneApp.controls.update(); }
      else sceneApp.camera.lookAt(...target);
    }
  }
  // Put the actual hangar sign between the toolbar and the carousel.
  // Keep the camera parallel to its face, including on narrow viewports.
  function frameHangar() {
    if (!select.open || !sceneApp.camera) return;
    const sign = shelf.userData.sign;
    const { width, height, top } = menu.getBoundingClientRect();
    const screenH = height + top;
    const { camera } = sceneApp;
    const focal = screenH * (lab.botPreview ? 1 : camera.zoom) / (2 * Math.tan(camera.fov * Math.PI / 360));
    const signW = Math.min(width*.52, height*.47, 370);
    const {width:w, height:h} = sign.geometry.parameters;
    const depth = focal * w / signW;
    const lift = (screenH/2 - top - 12) * depth/focal - h/2;
    const view = dockView({distance:depth + sign.position.z,turn:0,rise:0});
    const centre = sign.getWorldPosition(new THREE.Vector3());
    view.target[1] = view.pos[1] = centre.y - lift;
    const space = signW*h/w + 22;
    menu.style.setProperty('--sign-space', space + 'px');
    document.body.style.setProperty('--hangar-blur-top', (top + space - 8) + 'px');
    layoutCarousel();
    flyCamera(view.pos,view.target);
  }
  // The toolbar can wrap or lose a row when its logo is hidden.
  if (typeof ResizeObserver !== 'undefined') new ResizeObserver(frameHangar).observe(menu, { box: 'border-box' });
  else window.addEventListener('resize', frameHangar);
  // The travelling bot speaks from the HUD so its line stays readable
  // even when it is high overhead or has vanished in a quantum jump.
  const reply = el('div', 'ux-flight-reply');
  reply.setAttribute('role','status');
  reply.setAttribute('aria-live','polite');
  const line = el('span','ux-flight-line');
  if (guide) {
    reply.style.setProperty('--robot-accent',guide.accent);
    reply.append(el('strong','ux-flight-name',guide.name),line);
  }
  function flightBusy() {
    return !!state.travel || (state.phase === 'landed' && !!state.props?.visible);
  }
  function cancelPendingDock() {
    select.pending = null;
    reply.remove();
  }
  function openRobotDock(slotLab = lab.key) {
    if (!shelf) return;
    if (flightBusy()) {
      // Remember the requested portrait. Repeated clicks update the choice
      // without restarting the journey or stacking timers.
      select.pending = slotLab;
      const message = guide.hangar[state.travel?.dir || 'in'];
      if (!reply.parentNode) document.body.appendChild(reply);
      if (line.textContent !== message) line.textContent = message;
      return;
    }
    cancelPendingDock();
    closeBubble();
    const i = DOCK_LABS.indexOf(slotLab);
    if (!menu.parentNode) document.body.appendChild(menu);
    menu.classList.add('open');
    select.open = true;
    select.sampleStart = performance.now();
    select.frames = 0;
    if (document.body && document.body.classList) document.body.classList.add('ux-dock-select-open');
    frameHangar();
    select.rot = i >= 0 ? i : 0;
    highlight(i >= 0 ? i : 0);
    renderPortraits();
    (select.cards[select.index].focus || (() => {})).call(select.cards[select.index]);
  }
  function closeRobotDock(toBench = true) {
    cancelPendingDock();
    if (!select.open) return;
    select.open = false;
    menu.classList.remove('open');
    if (document.body && document.body.classList) document.body.classList.remove('ux-dock-select-open');
    if (menu.parentNode) menu.parentNode.removeChild(menu);
    if (shelf) shelf.userData.setFlourish(null);
    if (toBench) {
      showBench();
      if (!lab.botPreview && state.phase === 'landed' && !state.closed && state.opening.key) showOpening();
    }
  }
  function activate() {
    const target = selectTarget();
    if (target.kind === 'visit') { closeRobotDock(false); window.location.assign(target.href); return; }
    closeRobotDock(true);
    callFromShelf();
  }
  goBtn.addEventListener('click', (ev) => { if (ev && ev.stopPropagation) ev.stopPropagation(); activate(); });
  // the toolbar stays in use above the select: a place, a view or a lab picked there leaves the select
  // (the camera goes where it was asked to, not back to the bench); the theme and text size do not
  if (typeof document !== 'undefined' && document.addEventListener) {
    document.addEventListener('click', (ev) => {
      if ((!select.open && !select.pending) || !ev.target || !ev.target.closest) return;
      if (ev.target.closest('.tb-menu-item, .lab-nav-item, #btn-reset-view, [data-cam], #btn-schematic, .pill-link')) closeRobotDock(false);
    }, true);
  }
  backBtn.addEventListener('click', () => closeRobotDock(true));
  function callFromShelf() {
    // the guide starts with its panel shown, as when it is switched on in the Tools box
    const toggle = document.querySelector('.ux-tool[data-option="robot"]');
    if (root.classList.contains('ux-off') && toggle) toggle.click();
    else call();
  }
  window.addEventListener('keydown', (ev) => {
    if (select.pending && ev.key === 'Escape') cancelPendingDock();
    if (!select.open) return;
    if (ev.metaKey || ev.ctrlKey || ev.altKey) return;
    let handled = true;
    if (ev.key === 'ArrowRight' || ev.key === 'ArrowDown') highlight(select.index + 1);
    else if (ev.key === 'ArrowLeft' || ev.key === 'ArrowUp') highlight(select.index - 1);
    else if (ev.key === 'Enter' || ev.key === ' ') activate();
    else if (ev.key === 'Escape') closeRobotDock(true);
    else handled = false;
    if (handled) { ev.preventDefault(); ev.stopPropagation(); }
  }, true);
  window.addEventListener('levisim:open-robot-dock', () => openRobotDock(lab.key));
  // a place of the toolbar's Go to menu (shared/lab_common.js reads window.levisimPlaces when it opens)
  if (shelf) {
    window.levisimPlaces = (window.levisimPlaces || []).filter(p => p.id !== 'levibots');
    window.levisimPlaces.push({ id: 'levibots', label: 'levibots hangar', order: 60, run: () => openRobotDock(lab.key) });
  }

  if (shelf) {
    const diegetic = sceneApp.diegetic;
    // the whole hangar (its frame, bays and sign) takes a click to the character select; a robot on
    // it is registered after it, so a click on a robot is the robot's
    const frameObj = shelf.userData.frame || shelf.userData.sign;
    if (frameObj && diegetic && typeof diegetic.register === 'function') {
      diegetic.register({
        object: frameObj,
        title: 'levibots',
        hint: 'Click to meet the levibots',
        getValue: () => `${Object.values(shelf.userData.slots).filter(sl => sl.docked).length} in the hangar`,
        onClick: () => openRobotDock(lab.key),
      });
    }
    for (const [slotLab, slot] of Object.entries(shelf.userData.slots)) {
      const name = ROBOT_NAMES[slot.key];
      const config = {
        object: slot.robot,
        title: name,
        hint: slotLab === lab.key ? `Click to meet ${name}` : `Guide of the ${LAB_TITLES[slotLab]} lab. Click to meet`,
        getValue: () => (slot.docked ? 'In the levibots hangar' : (slotLab === lab.key && state.robot && !state.open ? 'Click to hear more' : 'Out guiding')),
        highlightRing: slot.ring,
        // this lab's robot, out on the bench: a click brings back its speech bubble
        onClick: () => {
          if (slotLab === lab.key && state.robot && !slot.docked && state.phase === 'landed') {
            if (!state.open && !reopenBubble()) { if (state.step >= 0) showBubble('step'); else { opening.start(); showOpening(); } }
            return;
          }
          openRobotDock(slotLab);
        },
      };
      if (diegetic && typeof diegetic.register === 'function') {
        diegetic.register(config);
        // a two-headed robot: each head names itself under the pointer (registered after the body,
        // so the head's meshes answer with the head's name)
        for (const head of slot.robot.userData.heads || []) {
          diegetic.register({
            ...config,
            object: head.object,
            title: `<span style="color:${head.colour}">${head.name}</span> <span class="dt-of">of ${name}</span>`,
            getValue: () => head.note,
          });
        }
      }
      slot.config = config;
    }
    // without the scene's diegetic controls, a click on the dock is found here
    const canvas = sceneApp.renderer && sceneApp.renderer.domElement;
    if ((!diegetic || typeof diegetic.register !== 'function') && canvas && canvas.addEventListener) {
      const ray = new THREE.Raycaster();
      const ndc = new THREE.Vector2();
      let down = null;
      canvas.addEventListener('pointerdown', (ev) => { down = [ev.clientX, ev.clientY]; });
      canvas.addEventListener('pointerup', (ev) => {
        if (!down || Math.hypot(ev.clientX - down[0], ev.clientY - down[1]) > 4) return;
        const rect = canvas.getBoundingClientRect();
        ndc.set(((ev.clientX - rect.left) / rect.width) * 2 - 1, -((ev.clientY - rect.top) / rect.height) * 2 + 1);
        ray.setFromCamera(ndc, sceneApp.camera);
        for (const [slotLab, slot] of Object.entries(shelf.userData.slots)) {
          if (slot.docked && ray.intersectObject(slot.robot, true).length) { openRobotDock(slotLab); return; }
        }
        if (frameObj && ray.intersectObject(frameObj, true).length) openRobotDock(lab.key);
      });
    }
  }

  // numbers in the bubble follow the lab, as in the tour
  onUpdate(lab, () => { if (state.mode === 'step') { renderBubble(); poseRobot(); } });
  setStatus();
  // The preview drives the guide just before each live draw. Its clock stays
  // at zero during shader compilation, even when the first draw takes seconds.
  if (!lab.botPreview) frame();

  return {
    frame, guide, state, shelf, opening, call, sendHome, showBench, replayJob, goStep, openRobotDock, closeRobotDock, selectTarget, select, menu, bubble,
    /** called by the Tools box when the panel is hidden: the robot goes back to the dock */
    setOn(on) { if (!on) { state.shown = false; sendHome(); } },
    /** called by the Tools box whenever the panel is shown: the robot comes when it was hidden before */
    shown() {
      if (state.shown || root.classList.contains('ux-off')) return;
      state.shown = true;
      call();
    },
  };
}
