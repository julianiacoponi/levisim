// UX option "robot": the lab's robot guide. When it is switched on, the robot of the lab
// (shared/lab_robots.js) arrives on a free spot of the optical table, does a small job on the bench,
// and then leads a tutorial of the lab's physics in speech bubbles that follow it on the screen. Each
// step sets the lab up through the same helpers as the guided tour (preset, controls, plots, camera),
// so the visitor sees what the robot is talking about. The scripts are in robot_script.js.
import * as THREE from 'three';
import { LAB_ROBOT_FOR } from '../shared/lab_robots.js';
import { LAB_TITLES, ROBOT_NAMES, SHELF_SLOTS, TRAVEL_S, createRobotShelf, dockView, shelfMenu, travelPose } from '../shared/robot_shelf.js';
import { richHTML } from '../shared/rich_text.js';
import { ROBOT_GUIDES } from './robot_script.js';
import { clickPreset, dockPanel, el, flyTo, onUpdate, setControl, telemetry } from './core.js';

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
    const box = new THREE.Box3().setFromObject(o);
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
  const { table, obstacles } = layout;
  if (rb.min.x < table.min.x + 0.1 || rb.max.x > table.max.x - 0.1 || rb.min.z < table.min.z + 0.1 || rb.max.z > table.max.z - 0.1) {
    return { ok: false, reason: 'off the table' };
  }
  const g = rb.clone().expandByVector(new THREE.Vector3(margin, 0, margin));
  for (const o of obstacles) {
    if (g.min.x < o.box.max.x && g.max.x > o.box.min.x && g.min.z < o.box.max.z && g.max.z > o.box.min.z && o.box.min.y < rb.max.y) {
      return { ok: false, reason: `in the way of ${o.name}` };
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

/** The first of `spots` at which the robot may stand ({ spot, report }), or the first spot if none. */
export function chooseSpot(robot, spots, layout, bench) {
  if (!layout) return { spot: spots[0], report: { ok: false, reason: 'no table found' } };
  for (const spot of spots) {
    const report = checkSpot(robot, spot, layout, bench);
    if (report.ok) return { spot, report };
  }
  return { spot: spots[0], report: checkSpot(robot, spots[0], layout, bench) };
}

/* ---------------------------------------------------------------------------------------------
 * The show: the journey from the shelf, the job, and the speech bubble
 * ------------------------------------------------------------------------------------------- */

const ACTION_S = { tweak: 4.6, lower: 4.4, rf: 4.2, walk: 4.6, tones: 3.0, slm: 5.0 };
// after landing, the parachute folds (or the cables go back up) while the robot says hello
const LANDING_S = 1.6;

const smooth = (u) => { const v = Math.min(1, Math.max(0, u)); return v * v * (3 - 2 * v); };
const lerpAngle = (a, b, u) => a + Math.atan2(Math.sin(b - a), Math.cos(b - a)) * u;

/** How long an opening line stays up before it moves on by itself: time to read it, at least. */
export function readingSeconds(text) {
  return 3.5 + 0.06 * String(text || '').length;
}

/**
 * The robot's opening lines (hello, the line said during its job, the invitation) and what moves
 * them on. A line moves on by itself only once it has been up long enough to read and the motion
 * that goes with it is over, and only while it is the newest line; the visitor can step forward at
 * any time (which finishes the motion of the line being left) and back to an earlier line (which
 * shows it again without replaying anything, and holds the lines until they step forward again).
 *   lines   [{ key, text, motion }]: motion in seconds, started when the line is first reached
 * update(t), forward(t) and back(t) return the events for the caller: 'begin:<key>' when a line's
 * motion should start, 'finish:<key>' when it should be cut short.
 */
export class OpeningSequence {
  constructor(lines) {
    this.lines = lines;
    this.index = -1;
    this.reached = -1;
    this.shownAt = 0;
    this.motionEnds = lines.map(() => null);
  }

  get key() { return this.index >= 0 ? this.lines[this.index].key : null; }

  _reach(i, t, events) {
    if (i > this.reached) {
      this.reached = i;
      this.motionEnds[i] = t + (this.lines[i].motion || 0);
      if (this.lines[i].motion) events.push(`begin:${this.lines[i].key}`);
    }
    this.index = i;
    this.shownAt = t;
    return events;
  }

  start(t) { this.index = -1; this.reached = -1; this.motionEnds = this.lines.map(() => null); return this._reach(0, t, []); }

  /** Jumps straight to line `i` (as when the job is replayed), starting its motion again. */
  replay(i, t) {
    this.reached = i - 1;
    return this._reach(i, t, []);
  }

  /** The motion of the line on show is still running at time t */
  moving(t) { return this.index >= 0 && this.motionEnds[this.index] !== null && t < this.motionEnds[this.index]; }

  ready(t) {
    const line = this.lines[this.index];
    return this.index === this.reached && this.index < this.lines.length - 1
      && t - this.shownAt >= readingSeconds(line.text) && !this.moving(t);
  }

  update(t) { return this.ready(t) ? this._reach(this.index + 1, t, []) : []; }

  forward(t) {
    if (this.index >= this.lines.length - 1) return [];
    const events = [];
    if (this.index === this.reached && this.moving(t)) {
      events.push(`finish:${this.lines[this.index].key}`);
      this.motionEnds[this.index] = t;
    }
    return this._reach(this.index + 1, t, events);
  }

  back(t) {
    if (this.index <= 0) return [];
    this.index -= 1;
    this.shownAt = t;
    return [];
  }
}

/** Throw-away props of a journey (parachute, crane cables), as children of the robot. */
function travelProps(kind, height) {
  const g = new THREE.Group();
  if (kind === 'parachute') {
    const canopy = new THREE.Mesh(new THREE.SphereGeometry(0.95, 16, 6, 0, Math.PI * 2, 0, Math.PI / 2),
      new THREE.MeshStandardMaterial({ color: 0xff7a1a, roughness: 0.7, side: THREE.DoubleSide }));
    canopy.position.y = height + 1.1;
    canopy.scale.set(1, 0.55, 1);
    canopy.name = 'canopy';
    g.add(canopy);
    const line = new THREE.MeshStandardMaterial({ color: 0xe8e8e8, roughness: 0.6 });
    for (let k = 0; k < 6; k++) {
      const a = (k / 6) * Math.PI * 2;
      const top = new THREE.Vector3(0.9 * Math.cos(a), height + 1.1, 0.9 * Math.sin(a));
      const bottom = new THREE.Vector3(0, height * 0.75, 0);
      const dir = top.clone().sub(bottom);
      const rope = new THREE.Mesh(new THREE.CylinderGeometry(0.008, 0.008, dir.length(), 4), line);
      rope.position.copy(bottom).addScaledVector(dir, 0.5);
      rope.quaternion.setFromUnitVectors(new THREE.Vector3(0, 1, 0), dir.normalize());
      g.add(rope);
    }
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

/** Magnus's cable, strung from where he starts to where he is going, sagging a little. */
function threadCable(from, to) {
  const a = new THREE.Vector3(...from.pos).add(new THREE.Vector3(0, 0.3 * from.scale, 0));
  const b = new THREE.Vector3(...to.pos).add(new THREE.Vector3(0, 0.3 * to.scale, 0));
  const mid = a.clone().lerp(b, 0.5);
  mid.y -= 0.12 * a.distanceTo(b);
  const curve = new THREE.QuadraticBezierCurve3(a, mid, b);
  const mesh = new THREE.Mesh(new THREE.TubeGeometry(curve, 40, 0.02, 5, false),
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
  who.append(whoName, whoStep);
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
    robot: null, spot: null, report: null, phase: 'away', step: -1, open: false,
    props: null, cable: null, raf: 0, mode: 'none', shown: false, travel: null, landedAt: 0, jobT0: null, opening: null,
  };
  const now = () => (window.performance ? window.performance.now() : Date.now()) / 1000;
  const opening = guide ? new OpeningSequence([
    { key: 'hello', text: guide.hello, motion: LANDING_S },
    { key: 'job', text: guide.action.line, motion: ACTION_S[guide.action.kind] },
    { key: 'invite', text: guide.invite, motion: 0 },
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
    if (!state.robot) status.textContent = `${guide.name} is on the robot shelf. Call ${guide.name} (or click ${guide.name} on the shelf) to watch the journey to the bench, the job there, and a tutorial of this lab.`;
    else if (!out) status.textContent = `${guide.name} is on the way back to the shelf.`;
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
  function closeBubble() {
    state.open = false;
    state.mode = 'none';
    bubble.classList.remove('open');
  }

  function setText(node, text) { node.innerHTML = text ? richHTML(text) : ''; node.style.display = text ? '' : 'none'; }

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
      setText(say, guide.farewell);
      next.textContent = 'Start again';
      skip.textContent = 'Back to the shelf';
      skip.style.display = '';
    } else if (state.mode === 'later') {
      setText(say, `No rush! Press Tutorial in the Robot guide panel whenever you like. I’ll be right here.`);
      next.style.display = 'none';
    }
  }

  function poseRobot() {
    if (!state.robot || !guide) return;
    const s = state.robot.userData.state;
    const step = state.mode === 'step' ? guide.steps[state.step] : null;
    if (step && step.pose) Object.assign(s, step.pose);
    if (guide.robot === 'twinToneBot' && state.mode === 'step') {
      const t = telemetry(lab);
      s.entangle = Math.min(1, (t.E_N || 0) / 0.8);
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

  /* --- the opening lines --- */
  function handleEvents(events) {
    for (const ev of events) {
      if (ev === 'begin:job') startJobMotion();
      else if (ev === 'finish:job') finishJobMotion();
    }
  }
  function showOpening() {
    if (opening && opening.key) showBubble(opening.key);
  }
  function openingForward() { handleEvents(opening.forward(now())); showOpening(); }
  function openingBack() { opening.back(now()); showOpening(); }

  next.addEventListener('click', () => {
    if (state.mode === 'hello' || state.mode === 'job') openingForward();
    else if (state.mode === 'invite') goStep(0);
    else if (state.mode === 'step') {
      if (state.step < guide.steps.length - 1) goStep(state.step + 1);
      else { flyTo('bench'); showBubble('bye'); }
    } else if (state.mode === 'bye') goStep(0);
  });
  back.addEventListener('click', () => {
    if (OPENING_MODES.includes(state.mode)) openingBack();
    else if (state.mode === 'step' && state.step > 0) goStep(state.step - 1);
  });
  skip.addEventListener('click', () => {
    if (state.mode === 'invite') { showBubble('later'); window.setTimeout(() => { if (state.mode === 'later') closeBubble(); }, 4500); }
    else if (state.mode === 'bye') sendHome();   // the tutorial is over: back to the shelf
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
    else if (ev.key === 'Escape') closeBubble();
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
  function placeBubble() {
    if (!state.open || !state.robot) return;
    const rect = screenRect();
    if (!rect) return;
    let minLeft = rect.left + 8;
    const dockEl = document.getElementById('ux-dock');
    if (dockEl && !dockEl.classList.contains('minimised')) {
      const d = dockEl.getBoundingClientRect();
      if (d.right > minLeft && d.width < rect.width * 0.6) minLeft = d.right + 10;
    }
    const maxRight = Math.min(rect.right, window.innerWidth) - 8;
    const w = bubble.offsetWidth;
    const h = bubble.offsetHeight;
    head.set(0, state.robot.userData.height * 0.92, 0);
    state.robot.localToWorld(head);
    head.project(sceneApp.camera);
    const px = rect.left + ((head.x + 1) / 2) * rect.width;
    const py = rect.top + ((1 - head.y) / 2) * rect.height;
    const inView = head.z < 1 && px > rect.left && px < rect.right && py > rect.top && py < rect.bottom;
    let left, top, side;
    if (inView) {
      // beside the whole robot, not over it: its extent on the screen from its bounding box
      robotBox.setFromObject(state.robot);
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
      top = py - 0.35 * h;
    } else {
      side = 'none';
      left = minLeft;
      top = rect.bottom - h - 70;
    }
    left = Math.max(minLeft, Math.min(maxRight - w, left));
    top = Math.max(rect.top + 8, Math.min(Math.min(rect.bottom, window.innerHeight) - h - 8, top));
    bubble.style.left = `${Math.round(left)}px`;
    bubble.style.top = `${Math.round(top)}px`;
    bubble.dataset.tail = side;
    bubble.style.setProperty('--tail-y', `${Math.round(Math.max(18, Math.min(h - 18, py - top)))}px`);
  }

  /* --- the job on the bench --- */
  function startJobMotion() { state.jobT0 = now(); }
  function finishJobMotion() {
    if (!state.robot || state.jobT0 === null) return;
    const a = guide.action;
    const rs = state.robot.userData.state;
    state.robot.rotation.y = state.spot.yaw;
    if (a.kind === 'walk') rs.walk = 0;
    if (a.kind === 'tweak') rs.tweak = 0;
    if (a.kind === 'lower') rs.lower = 0;
    if (a.kind === 'rf') { rs.rf = 0.4; rs.show = 0; }
    if (a.kind === 'tones') { rs.beams = 1; rs.entangle = 0.8; }
    if (a.kind === 'slm') { rs.turn = 0; rs.core = 0; rs.phase = 1; }
    state.jobT0 = null;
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
      const turn = smooth(w / 0.8) * (1 - smooth((w - (T - 0.9)) / 0.8));
      robot.rotation.y = lerpAngle(s.yaw, look, turn);
      rs.tweak = w > 0.8 && w < T - 0.9 ? 1 : 0;
    } else if (a.kind === 'lower') {
      rs.lower = smooth(w / 1.5) * (1 - smooth((w - (T - 1.5)) / 1.5));
    } else if (a.kind === 'rf') {
      // the rf drive turns up (the rods glow, the particle jiggles harder, the smile grows), the
      // particle is lit for show, and the drive goes back to where it idles
      const up = smooth(w / 1.0) * (1 - smooth((w - (T - 1.0)) / 1.0));
      rs.rf = 0.4 + 0.6 * up;
      rs.show = smooth((w - 0.4) / 0.8) * (1 - smooth((w - (T - 0.8)) / 0.8));
    } else if (a.kind === 'walk') {
      const turn = smooth(w / 1.8) * (1 - smooth((w - (T - 1.8)) / 1.8));
      robot.rotation.y = lerpAngle(s.yaw, look, turn);
      rs.walk = w < 1.8 || w > T - 1.8 ? 1 : 0;
    } else if (a.kind === 'tones') {
      rs.beams = smooth(w / 1.0);
      rs.entangle = 0.8 * smooth(w / T);
    } else if (a.kind === 'slm') {
      // the head turns to the SLM (an owl turns its head, not its body), the wing gratings turn
      // the phase through half a turn, and the centres of the eyes go dark as θ reaches 180°
      const turn = smooth(w / 1.0) * (1 - smooth((w - (T - 1.0)) / 1.0));
      rs.turn = lerpAngle(0, look - s.yaw, turn);
      rs.phase = smooth((w - 1.0) / (T - 2.2));
      rs.core = 0.5 * (1 + Math.cos(Math.PI * rs.phase));
    }
  }

  /* --- journeys between the shelf and the table --- */
  function clearProps() {
    if (state.props) { if (state.props.parent) state.props.parent.remove(state.props); disposeTree(state.props); state.props = null; }
    if (state.cable) { if (state.cable.parent) state.cable.parent.remove(state.cable); disposeTree(state.cable); state.cable = null; }
  }
  function startTravel(dir, from, to) {
    clearProps();
    const kind = guide.entrance;
    state.travel = { dir, kind, from, to, t0: now(), T: TRAVEL_S[kind] };
    state.props = travelProps(kind, state.robot.userData.height);
    state.robot.add(state.props);
    if (kind === 'thread') { state.cable = threadCable(from, to); sceneApp.scene.add(state.cable); }
    state.phase = dir === 'in' ? 'travel-in' : 'travel-out';
  }
  function travelFrame(t) {
    const tr = state.travel;
    const u = (t - tr.t0) / tr.T;
    const pose = travelPose(tr.kind, tr.from, tr.to, u);
    const robot = state.robot;
    const rs = robot.userData.state;
    robot.position.fromArray(pose.pos);
    robot.rotation.set(0, pose.yaw, pose.roll);
    robot.scale.setScalar(Math.max(0.001, pose.scale));
    rs.rotors = pose.rotors;
    if ('flap' in rs) rs.flap = pose.flap;
    if ('walk' in rs) rs.walk = pose.walk;
    if (state.props) {
      state.props.visible = tr.kind === 'parachute' ? pose.canopy > 0 : pose.cables;
      if (tr.kind === 'parachute') state.props.scale.setScalar(Math.max(0.05, pose.canopy));
    }
    if (u >= 1) {
      robot.rotation.set(0, tr.to.yaw, 0);
      state.travel = null;
      if (tr.dir === 'in') land(t);
      else docked();
    }
  }
  function land(t) {
    state.phase = 'landed';
    state.landedAt = t;
    if (state.cable) { sceneApp.scene.remove(state.cable); disposeTree(state.cable); state.cable = null; }
    handleEvents(opening.start(t));
    showOpening();
    setStatus();
  }
  function landingFrame(t) {
    // the parachute folds and the crane cables go back up while the robot says hello
    const v = (t - state.landedAt) / LANDING_S;
    if (state.props) {
      if (guide.entrance === 'parachute') state.props.scale.set(1, Math.max(0.02, 1 - v), 1);
      else state.props.position.y += 0.08;
      if (v >= 1) clearProps();
    }
    const rs = state.robot.userData.state;
    rs.rotors = 0;
    if (guide.entrance === 'thread') rs.walk = 0;
    if (guide.entrance === 'glide') rs.flap = 0;
  }
  function docked() {
    clearProps();
    const rs = state.robot.userData.state;
    if ('walk' in rs) rs.walk = 0;
    if ('flap' in rs) rs.flap = 0;
    rs.rotors = 0;
    if (shelf) shelf.userData.dock(lab.key);
    state.robot = null;
    state.phase = 'away';
    state.jobT0 = null;
    closeBubble();
    if (bubble.parentNode) bubble.parentNode.removeChild(bubble);
    setStatus();
  }

  /* --- every frame: the shelf idles, and the robot that is out does what it is doing --- */
  function frame() {
    state.raf = 0;
    const t = now();
    if (shelf) shelf.userData.tick(t);
    const robot = state.robot;
    if (robot) {
      if (state.travel) travelFrame(t);
      else {
        if (state.phase === 'landed' && t - state.landedAt < LANDING_S + 0.1) landingFrame(t);
        if (state.jobT0 !== null) jobFrame(t);
        if (OPENING_MODES.includes(state.mode)) {
          const events = opening.update(t);
          if (events.length || opening.key !== state.mode) { handleEvents(events); showOpening(); }
        }
      }
      if (state.robot) state.robot.userData.tick(t);
      placeBubble();
    }
    state.raf = (window.requestAnimationFrame || setTimeout)(frame);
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
    const layout = benchLayout(sceneApp);
    const { spot, report } = chooseSpot(robot, guide.spots, layout, guide.bench);
    state.spot = spot;
    state.report = report;
    robot.position.fromArray(from.pos);
    robot.rotation.set(0, from.yaw, 0);
    robot.scale.setScalar(from.scale);
    if (guide.robot === 'spiderBot') robot.userData.state.walk = 0;
    state.jobT0 = null;
    closeBubble();
    flyTo('bench');
    startTravel('in', from, { pos: [spot.x, 0, spot.z], yaw: spot.yaw || 0, scale: spot.scale || 1 });
    setStatus();
  }

  function sendHome() {
    if (!state.robot || state.phase === 'travel-out' || !shelf) return;
    finishJobMotion();
    closeBubble();
    const rs = state.robot.userData.state;
    if (guide.robot === 'twinToneBot') rs.beams = 0;
    startTravel('out', poseOf(state.robot), shelf.userData.placeOf(lab.key));
    setStatus();
  }

  callBtn.addEventListener('click', () => (state.robot && state.phase !== 'travel-out' ? sendHome() : call()));
  jobBtn.addEventListener('click', () => {
    if (!state.robot || state.travel) return;
    handleEvents(opening.replay(1, now()));
    showOpening();
  });
  tutBtn.addEventListener('click', () => { if (state.robot && !state.travel) goStep(0); });

  /* --- the robot dock: clicking it (or 'Meet the lab robots' in the Labs menu) flies the camera to
   * the dock and opens a character select, one card per robot; the arrow keys or a click move the
   * highlight (the highlighted robot does a little flourish on its tier), Enter or the button visits
   * that robot's lab with it as the guide (or calls this lab's robot to the bench), and Escape or
   * Back flies the camera back to the bench --- */
  const DOCK_LABS = Object.keys(SHELF_SLOTS);
  const select = { open: false, index: 0, cards: [] };
  const menu = el('div', 'ux-dock-select');
  menu.setAttribute('role', 'dialog');
  menu.setAttribute('aria-label', 'Lab Robots: choose a robot');
  const menuHead = el('div', 'ux-dock-head');
  menuHead.append(el('span', 'ux-dock-title', 'Lab Robots'), el('span', 'ux-dock-hint', '← → choose · Enter go · Esc back'));
  const cardRow = el('div', 'ux-dock-cards');
  cardRow.setAttribute('role', 'listbox');
  const menuFoot = el('div', 'ux-dock-foot');
  const goBtn = el('button', 'ux-btn primary ux-dock-go');
  goBtn.type = 'button';
  const backBtn = el('button', 'ux-btn ux-dock-back', '← Back');
  backBtn.type = 'button';
  menuFoot.append(backBtn, goBtn);
  menu.append(menuHead, cardRow, menuFoot);
  for (const [i, slotLab] of DOCK_LABS.entries()) {
    const g = ROBOT_GUIDES[slotLab] || {};
    const card = el('button', 'ux-dock-card');
    card.type = 'button';
    card.setAttribute('role', 'option');
    card.dataset.lab = slotLab;
    card.style.setProperty('--robot-accent', g.accent || '#8ab4ff');
    card.append(
      el('span', 'ux-dock-name', ROBOT_NAMES[LAB_ROBOT_FOR[slotLab]]),
      el('span', 'ux-dock-lab', slotLab === lab.key ? `${LAB_TITLES[slotLab]} · this lab` : LAB_TITLES[slotLab]),
      el('span', 'ux-dock-bio', g.bio || ''),
    );
    card.addEventListener('click', () => { if (select.index === i) activate(); else highlight(i); });
    cardRow.appendChild(card);
    select.cards.push(card);
  }

  /** What Enter does for the highlighted robot: { kind: 'call' | 'visit', label, href? } */
  function selectTarget(index = select.index) {
    return shelfMenu(lab.key, DOCK_LABS[index])[0];
  }
  function highlight(index) {
    select.index = (index + DOCK_LABS.length) % DOCK_LABS.length;
    const slotLab = DOCK_LABS[select.index];
    select.cards.forEach((c, i) => { c.classList.toggle('selected', i === select.index); c.setAttribute('aria-selected', String(i === select.index)); });
    menu.style.setProperty('--robot-accent', (ROBOT_GUIDES[slotLab] || {}).accent || '#8ab4ff');
    const target = selectTarget();
    goBtn.textContent = target.label;
    goBtn.dataset.kind = target.kind;
    if (shelf) shelf.userData.setFlourish(slotLab);
  }
  function flyCamera(pos, target) {
    const d = sceneApp && sceneApp.diegetic;
    if (d && typeof d.flyTo === 'function') { d.flyTo(pos, target, 900); return; }
    if (sceneApp && sceneApp.camera) {
      sceneApp.camera.position.fromArray(pos);
      if (sceneApp.controls && sceneApp.controls.target) { sceneApp.controls.target.fromArray(target); if (sceneApp.controls.update) sceneApp.controls.update(); }
      else sceneApp.camera.lookAt(...target);
    }
  }
  function openRobotDock(slotLab = lab.key) {
    if (!shelf) return;
    closeBubble();
    const i = DOCK_LABS.indexOf(slotLab);
    const view = dockView();
    flyCamera(view.pos, view.target);
    if (!menu.parentNode) document.body.appendChild(menu);
    menu.classList.add('open');
    select.open = true;
    highlight(i >= 0 ? i : 0);
    (select.cards[select.index].focus || (() => {})).call(select.cards[select.index]);
  }
  function closeRobotDock(toBench = true) {
    if (!select.open) return;
    select.open = false;
    menu.classList.remove('open');
    if (menu.parentNode) menu.parentNode.removeChild(menu);
    if (shelf) shelf.userData.setFlourish(null);
    if (toBench) flyTo('bench');
  }
  function activate() {
    const target = selectTarget();
    if (target.kind === 'visit') { closeRobotDock(false); window.location.assign(target.href); return; }
    closeRobotDock(true);
    callFromShelf();
  }
  goBtn.addEventListener('click', activate);
  backBtn.addEventListener('click', () => closeRobotDock(true));
  function callFromShelf() {
    // the guide starts with its panel shown, as when it is switched on in the Tools box
    const toggle = document.querySelector('.ux-tool[data-option="robot"]');
    if (root.classList.contains('ux-off') && toggle) toggle.click();
    else call();
  }
  window.addEventListener('keydown', (ev) => {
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

  if (shelf) {
    const diegetic = sceneApp.diegetic;
    const frameObj = shelf.userData.frame;
    if (frameObj && diegetic && typeof diegetic.register === 'function') {
      diegetic.register({
        object: frameObj,
        title: 'Lab Robots',
        hint: 'Click to meet the lab robots',
        getValue: () => `${Object.values(shelf.userData.slots).filter(sl => sl.docked).length} on the dock`,
        onClick: () => openRobotDock(lab.key),
      });
    }
    for (const [slotLab, slot] of Object.entries(shelf.userData.slots)) {
      const name = ROBOT_NAMES[slot.key];
      const config = {
        object: slot.robot,
        title: name,
        hint: slotLab === lab.key ? `Click to meet ${name}` : `Guide of the ${LAB_TITLES[slotLab]} lab. Click to meet`,
        getValue: () => (slot.docked ? 'On the robot dock' : 'Out guiding'),
        highlightRing: slot.ring,
        onClick: () => openRobotDock(slotLab),
      };
      if (diegetic && typeof diegetic.register === 'function') diegetic.register(config);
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
  frame();

  return {
    guide, state, shelf, opening, call, sendHome, goStep, openRobotDock, closeRobotDock, selectTarget, select, menu, bubble,
    /** called by the Tools box when the panel is hidden: the robot goes back to the shelf */
    setOn(on) { if (!on) { state.shown = false; sendHome(); } },
    /** called by the Tools box whenever the panel is shown: the robot comes when it was hidden before */
    shown() {
      if (state.shown || root.classList.contains('ux-off')) return;
      state.shown = true;
      call();
    },
  };
}
