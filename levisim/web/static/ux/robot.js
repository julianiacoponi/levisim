// UX option "robot": the lab's robot guide. When it is switched on, the robot of the lab
// (shared/lab_robots.js) arrives on a free spot of the optical table, does a small job on the bench,
// and then leads a tutorial of the lab's physics in speech bubbles that follow it on the screen. Each
// step sets the lab up through the same helpers as the guided tour (preset, controls, plots, camera),
// so the visitor sees what the robot is talking about. The scripts are in robot_script.js.
import * as THREE from 'three';
import { LAB_ROBOTS } from '../shared/lab_robots.js';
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
 * The show: arrival, the job, and the speech bubble
 * ------------------------------------------------------------------------------------------- */

const ARRIVAL_S = { parachute: 3.4, crane: 3.2, vapour: 3.0, thread: 3.6, tunnel: 1.8, glide: 3.4 };
const ACTION_S = { tweak: 4.6, lower: 4.4, vent: 4.0, walk: 4.6, tones: 3.0, slm: 5.0 };

const smooth = (u) => { const v = Math.min(1, Math.max(0, u)); return v * v * (3 - 2 * v); };
const lerpAngle = (a, b, u) => a + Math.atan2(Math.sin(b - a), Math.cos(b - a)) * u;

/** Throw-away props of an arrival (parachute, cables, thread), as children of the robot. */
function arrivalProps(kind, height) {
  const g = new THREE.Group();
  if (kind === 'parachute') {
    const canopy = new THREE.Mesh(new THREE.SphereGeometry(0.95, 16, 6, 0, Math.PI * 2, 0, Math.PI / 2),
      new THREE.MeshStandardMaterial({ color: 0xff7a1a, roughness: 0.7, side: THREE.DoubleSide }));
    canopy.position.y = height + 1.1;
    canopy.scale.set(1, 0.55, 1);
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
  } else if (kind === 'crane' || kind === 'thread') {
    const mat = new THREE.MeshStandardMaterial({ color: kind === 'thread' ? 0x12151a : 0x9aa3ad, metalness: 0.6, roughness: 0.4 });
    const xs = kind === 'crane' ? [-1.15, 1.15] : [0];
    for (const x of xs) {
      const cable = new THREE.Mesh(new THREE.CylinderGeometry(0.018, 0.018, 1, 5), mat);
      cable.geometry.translate(0, 0.5, 0);
      cable.position.set(x, kind === 'crane' ? height - 0.2 : 0.75, kind === 'thread' ? -0.2 : 0);
      cable.scale.y = 14;
      g.add(cable);
    }
  }
  return g;
}

function disposeTree(obj) {
  obj.traverse((o) => {
    if (o.geometry) o.geometry.dispose();
    if (o.material) (Array.isArray(o.material) ? o.material : [o.material]).forEach(m => m.dispose());
  });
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
    robot: null, spot: null, report: null, phase: 'away', t0: 0, actionT0: 0, step: -1, open: false,
    props: null, raf: 0, mode: 'none', shown: false,
  };
  const now = () => (window.performance ? window.performance.now() : Date.now()) / 1000;

  function setStatus() {
    if (!guide) { status.textContent = 'This lab has no robot guide.'; return; }
    if (!state.robot) status.textContent = `${guide.name} is off duty. Call ${guide.name} to watch the arrival, the job on the bench, and a tutorial of this lab.`;
    else status.textContent = `${guide.name} is on the bench${state.report && !state.report.ok ? ` (the usual spots are taken: ${state.report.reason})` : ''}. Use ← → in the speech bubble, or Esc to close it.`;
    callBtn.textContent = state.robot ? `Send ${guide.name} home` : `Call ${guide.name}`;
    jobBtn.disabled = !state.robot;
    tutBtn.disabled = !state.robot;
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

  function renderBubble() {
    if (!guide || !state.open) return;
    const steps = guide.steps;
    back.style.display = 'none';
    skip.style.display = 'none';
    next.style.display = '';
    whoStep.textContent = '';
    setText(title, '');
    setText(quip, '');
    setText(tryIt, '');
    if (state.mode === 'hello') { setText(say, guide.hello); next.style.display = 'none'; }
    else if (state.mode === 'job') { setText(say, guide.action.line); next.style.display = 'none'; }
    else if (state.mode === 'invite') {
      setText(say, guide.invite);
      next.textContent = 'Show me';
      skip.textContent = 'Not now';
      skip.style.display = '';
    } else if (state.mode === 'step') {
      const step = steps[state.step];
      whoStep.textContent = `${state.step + 1} / ${steps.length}`;
      setText(title, step.title);
      setText(say, step.say(telemetry(lab), lab.state.params));
      setText(quip, step.quip);
      setText(tryIt, step.tryIt ? `Try it: ${step.tryIt}` : '');
      back.style.display = '';
      back.disabled = state.step === 0;
      skip.textContent = 'Skip';
      skip.style.display = '';
      next.textContent = state.step === steps.length - 1 ? 'Finish' : 'Next →';
    } else if (state.mode === 'bye') {
      setText(say, guide.farewell);
      next.textContent = 'Start again';
      skip.textContent = 'Close';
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

  next.addEventListener('click', () => {
    if (state.mode === 'invite') goStep(0);
    else if (state.mode === 'step') {
      if (state.step < guide.steps.length - 1) goStep(state.step + 1);
      else { flyTo('bench'); showBubble('bye'); }
    } else if (state.mode === 'bye') goStep(0);
  });
  back.addEventListener('click', () => { if (state.mode === 'step' && state.step > 0) goStep(state.step - 1); });
  skip.addEventListener('click', () => {
    if (state.mode === 'invite') { showBubble('later'); window.setTimeout(() => { if (state.mode === 'later') closeBubble(); }, 4500); }
    else closeBubble();
  });

  // The arrow keys belong to the bubble only while it is open; the capture phase keeps them from
  // also stepping the guided tour underneath.
  window.addEventListener('keydown', (ev) => {
    if (!state.open || !state.robot) return;
    const t = ev.target;
    if (t && (t.tagName === 'INPUT' || t.tagName === 'SELECT' || t.tagName === 'TEXTAREA' || t.isContentEditable)) return;
    if (ev.metaKey || ev.ctrlKey || ev.altKey) return;
    let handled = true;
    if (ev.key === 'ArrowRight' && next.style.display !== 'none') next.click();
    else if (ev.key === 'ArrowLeft' && state.mode === 'step') back.click();
    else if (ev.key === 'Escape') closeBubble();
    else handled = false;
    if (handled) { ev.preventDefault(); ev.stopPropagation(); }
  }, true);

  /* --- placing the bubble next to the robot's head, every frame --- */
  const head = new THREE.Vector3();
  const robotBox = new THREE.Box3();
  const corner = new THREE.Vector3();
  function placeBubble() {
    if (!state.open || !state.robot) return;
    const canvas = sceneApp.renderer && sceneApp.renderer.domElement;
    if (!canvas) return;
    const rect = canvas.getBoundingClientRect();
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

  /* --- arrival and job --- */
  function animate() {
    state.raf = 0;
    const robot = state.robot;
    if (!robot) return;
    const t = now();
    const s = state.spot;
    const scale = s.scale || 1;
    const rs = robot.userData.state;
    const kind = guide.entrance;
    const arrive = ARRIVAL_S[kind];
    const u = (t - state.t0) / arrive;
    if (state.phase === 'arriving') {
      const e = smooth(u);
      robot.position.set(s.x, 0, s.z);
      robot.rotation.y = s.yaw;
      robot.scale.setScalar(scale);
      if (kind === 'parachute') {
        robot.position.y = 7 * (1 - e);
        robot.rotation.z = 0.12 * Math.sin(3 * t) * (1 - e);
      } else if (kind === 'crane') {
        robot.position.y = 6.5 * (1 - e);
      } else if (kind === 'vapour') {
        robot.position.y = 5 * (1 - e);
        rs.vent = 1;
      } else if (kind === 'thread') {
        const fall = Math.min(1, u / 0.7);
        robot.position.y = 6.5 * (1 - smooth(fall)) + (fall >= 1 ? 0.35 * Math.exp(-6 * (u - 0.7)) * Math.abs(Math.sin(12 * (u - 0.7))) : 0);
        rs.walk = 0;
      } else if (kind === 'glide') {
        // a long, flapping glide down from the dark at the back of the room
        robot.position.set(s.x - 3.0 * (1 - e), 5.5 * (1 - e) * (1 - e), s.z - 4.0 * (1 - e));
        robot.rotation.z = 0.18 * Math.sin(2.2 * t) * (1 - e);
        rs.flap = 1 - smooth((u - 0.75) / 0.25);
      } else if (kind === 'tunnel') {
        const k = Math.min(1, u);
        robot.scale.setScalar(scale * Math.max(0.02, k + 0.15 * Math.sin(Math.PI * k)));
        robot.rotation.y = s.yaw + 2 * Math.PI * (1 - smooth(u));
      }
      if (u >= 1) {
        robot.position.y = 0;
        robot.rotation.z = 0;
        robot.scale.setScalar(scale);
        robot.rotation.y = s.yaw;
        state.phase = 'landed';
        state.actionT0 = t;
        showBubble('hello');
      }
    } else if (state.phase === 'landed') {
      // the arrival props go away while the robot says hello
      const v = (t - state.actionT0) / 1.6;
      if (state.props) {
        if (kind === 'parachute') state.props.children.forEach(c => { c.scale.y = Math.max(0.02, (c.geometry.type === 'SphereGeometry' ? 0.55 : 1) * (1 - v)); });
        else state.props.children.forEach(c => { c.position.y += 0.08; });
        if (v >= 1) { robot.remove(state.props); disposeTree(state.props); state.props = null; }
      }
      if (kind === 'vapour') rs.vent = 0.35 + 0.65 * (1 - Math.min(1, v));
      if (kind === 'thread') rs.walk = 0;
      if (v >= 2.0) startJob();
    } else if (state.phase === 'job') {
      const a = guide.action;
      const w = t - state.actionT0;
      const T = ACTION_S[a.kind];
      const look = a.look ? Math.atan2(a.look[0] - s.x, a.look[2] - s.z) : s.yaw;
      if (a.kind === 'tweak') {
        const turn = smooth(w / 0.8) * (1 - smooth((w - (T - 0.9)) / 0.8));
        robot.rotation.y = lerpAngle(s.yaw, look, turn);
        rs.tweak = w > 0.8 && w < T - 0.9 ? 1 : 0;
      } else if (a.kind === 'lower') {
        rs.lower = smooth(w / 1.5) * (1 - smooth((w - (T - 1.5)) / 1.5));
      } else if (a.kind === 'vent') {
        rs.vent = w < T - 0.5 ? 1 : 0.35;
        rs.show = smooth(w / 0.8) * (1 - smooth((w - (T - 0.8)) / 0.8));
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
      if (w >= T) {
        robot.rotation.y = s.yaw;
        if (a.kind === 'walk') rs.walk = 0;
        if (a.kind === 'tweak') rs.tweak = 0;
        if (a.kind === 'slm') { rs.turn = 0; rs.core = 0; rs.phase = 1; }
        state.phase = 'ready';
        showBubble('invite');
      }
    }
    robot.userData.tick(t);
    placeBubble();
    state.raf = (window.requestAnimationFrame || setTimeout)(animate);
  }

  function startJob() {
    state.phase = 'job';
    state.actionT0 = now();
    showBubble('job');
  }

  function call() {
    if (!guide || state.robot || !sceneApp || !sceneApp.scene) return;
    const robot = LAB_ROBOTS[guide.robot](sceneApp.mats || {});
    const layout = benchLayout(sceneApp);
    const { spot, report } = chooseSpot(robot, guide.spots, layout, guide.bench);
    state.robot = robot;
    state.spot = spot;
    state.report = report;
    placeRobot(robot, spot);
    if (guide.robot === 'spiderBot') robot.userData.state.walk = 0;
    state.props = arrivalProps(guide.entrance, robot.userData.height);
    robot.add(state.props);
    sceneApp.scene.add(robot);
    flyTo('bench');
    state.phase = 'arriving';
    state.t0 = now();
    closeBubble();
    setStatus();
    if (!state.raf) animate();
  }

  function sendHome() {
    if (!state.robot) return;
    if (state.raf && window.cancelAnimationFrame) window.cancelAnimationFrame(state.raf);
    state.raf = 0;
    sceneApp.scene.remove(state.robot);
    disposeTree(state.robot);
    state.robot = null;
    state.props = null;
    state.phase = 'away';
    closeBubble();
    if (bubble.parentNode) bubble.parentNode.removeChild(bubble);
    setStatus();
  }

  callBtn.addEventListener('click', () => (state.robot ? sendHome() : call()));
  jobBtn.addEventListener('click', () => { if (state.robot && state.phase !== 'arriving') startJob(); });
  tutBtn.addEventListener('click', () => { if (state.robot && state.phase !== 'arriving') goStep(0); });

  // numbers in the bubble follow the lab, as in the tour
  onUpdate(lab, () => { if (state.mode === 'step') { renderBubble(); poseRobot(); } });
  setStatus();

  return {
    guide, state, call, sendHome, goStep,
    /** called by the Tools box when the panel is hidden: the robot goes home */
    setOn(on) { if (!on) { state.shown = false; sendHome(); } },
    /** called by the Tools box whenever the panel is shown: the robot comes when it was hidden before */
    shown() {
      if (state.shown || root.classList.contains('ux-off')) return;
      state.shown = true;
      call();
    },
  };
}
