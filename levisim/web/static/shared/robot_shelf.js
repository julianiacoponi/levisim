/**
 * The robot shelf: a free-standing dock, 'Lab Robots', in the right-hand corner of the lab room where
 * the six lab robots (shared/lab_robots.js) stand when they are not guiding, two to a tier. It is in every lab
 * whenever the page is open; the Robot guide (ux/robot.js) takes the lab's own robot from it and
 * puts it back. Its place was chosen with ray tests from the bench camera of every lab (see
 * tests/test_web_robot_guides.py): in the band of the room between the right-hand edge of the
 * monitor and the right-hand edge of the view, behind the table, clear of the gas cylinder and the
 * vacuum cart, so that it hides nothing of the experiment and every robot on it can be seen.
 *
 * Small robots seen from across the room do not need a hundred separate meshes each: the parts of
 * a robot that never move are merged into one mesh per material (bakeStaticParts), which keeps the
 * triangles and cuts the draw calls.
 */
import * as THREE from 'three';
import { mergeGeometries } from 'three/addons/utils/BufferGeometryUtils.js';
import { LAB_ROBOTS, LAB_ROBOT_FOR, countTriangles } from './lab_robots.js';

/** The bench camera of every lab (each scene's 'bench' bookmark) */
export const BENCH_CAMERA = { pos: [0.35, 7.4, 15.2], target: [0.15, 1.75, -0.80] };

/** The labs by directory, with the titles of the labs menu (lab_common.js) */
export const LAB_TITLES = {
  free_space_tweezer: 'Free-space optical tweezer',
  coherent_scattering_cavity: 'Coherent-scattering cavity',
  paul_trap: 'Quadrupole Paul trap',
  magnetic_trap: 'Magneto-gravitational trap',
  two_tone_entanglement: 'Two-tone entanglement',
  dark_focus_tweezer: 'Dark focus tweezer',
};

/** Names of the robots, as in their guides */
export const ROBOT_NAMES = {
  goggleBot: 'Freida', gantryBot: 'Ali', quadBot: 'Quentin', spiderBot: 'Magnus', twinToneBot: 'Anti & Stokes', nightOwlBot: 'Nyx',
};

/** Accent colour of each robot, as in its guide (ux/robot_script.js) */
export const ACCENTS = {
  goggleBot: 0xff7a1a, gantryBot: 0xf2b705, quadBot: 0x38e1ff,
  spiderBot: 0x3dff7a, twinToneBot: 0xb04dff, nightOwlBot: 0xff4d6d,
};

// The shelf stands on the floor, turned to face the bench camera.
const FLOOR_Y = -4.2;
const CENTRE = [8.4, -8.6];
export const SHELF = {
  centre: CENTRE,
  yaw: Math.atan2(BENCH_CAMERA.pos[0] - CENTRE[0], BENCH_CAMERA.pos[2] - CENTRE[1]),
  width: 2.5,              // outer width
  depth: 0.85,
  tiers: [-0.2, 1.7, 3.6], // heights of the three tier surfaces
  top: 5.5,
  slotWidth: 1.13,         // most width and height a robot may take on its tier
  slotHeight: 1.78,
  scaleCap: 1.0,           // and the most it is scaled to
};

/**
 * The camera of the character select: { pos, target } from which the dock, from just below its
 * lowest tier to the top of its sign, fills the upper part of a 34° view, the lower part being left
 * to the menu's cards. The camera stands off to the right of the dock's front, beyond the table's
 * right-hand edge, from where nothing of any lab's bench is between it and the robots (checked in
 * tests/test_web_robot_guides.py).
 */
export function dockView({ distance = 16, turn = 0.4, rise = 2 } = {}) {
  const [cx, cz] = SHELF.centre;
  const low = SHELF.tiers[0] - 0.4;
  const high = SHELF.top + 0.55;   // the sign
  const midY = (low + high) / 2;
  const half = Math.tan((17 * Math.PI) / 180) * distance;   // half the height of the view there
  const a = SHELF.yaw + turn;
  return { pos: [cx + distance * Math.sin(a), midY + rise, cz + distance * Math.cos(a)], target: [cx, midY - 0.24 * half, cz] };
}

/** Where each lab's robot stands: [tier, side], side -1 on the left and +1 on the right */
export const SHELF_SLOTS = {
  free_space_tweezer: [2, -1],
  coherent_scattering_cavity: [2, 1],
  paul_trap: [1, -1],
  magnetic_trap: [1, 1],
  two_tone_entanglement: [0, -1],
  dark_focus_tweezer: [0, 1],
};

/**
 * What clicking a robot on the shelf offers, from the lab `here`: for the lab's own robot a call to
 * start the guide, for another lab's a visit to that lab with its guide started, or staying here.
 */
export function shelfMenu(here, lab) {
  const name = ROBOT_NAMES[LAB_ROBOT_FOR[lab]];
  if (lab === here) return [{ kind: 'call', label: `Call ${name}` }];
  return [
    { kind: 'visit', label: `Visit ${LAB_TITLES[lab]} with ${name}`, href: `../${lab}/?ux=robot` },
    { kind: 'stay', label: 'Stay here' },
  ];
}


/* ---------------------------------------------------------------------------------------------
 * Merging what does not move
 * ------------------------------------------------------------------------------------------- */

function localKey(mesh) {
  mesh.updateMatrix();
  return `${mesh.visible ? 1 : 0}|${mesh.matrix.elements.map(v => v.toFixed(5)).join(',')}`;
}

/**
 * Merges the meshes of `robot` that no tick moves, scales or hides within their own group, under
 * any of the robot's states, into one mesh per material and group (a head that turns keeps its
 * eyes, merged into the head); what moves on its own is left as it is. Materials are shared, not
 * copied, so a tick that dims an LED still dims it. Returns { before, after }, the numbers of meshes.
 */
export function bakeStaticParts(robot) {
  const state = robot.userData.state || {};
  const initial = { ...state };
  const variants = [initial, Object.fromEntries(Object.keys(initial).map(k => [k, 0])), Object.fromEntries(Object.keys(initial).map(k => [k, 1]))];
  const times = [0, 0.37, 1.13, 2.9, 4.41, 7.3, 11.05];
  const meshes = [];
  robot.traverse((o) => { if (o.isMesh) meshes.push(o); });
  const keys = new Map();
  const moving = new Set();
  for (const variant of variants) {
    Object.assign(state, variant);
    for (const t of times) {
      robot.userData.tick(t);
      for (const m of meshes) {
        if (moving.has(m)) continue;
        const k = localKey(m);
        if (!keys.has(m)) keys.set(m, k);
        else if (keys.get(m) !== k) moving.add(m);
      }
    }
  }
  Object.assign(state, initial);
  robot.userData.tick(0);

  const bins = new Map();   // parent -> material -> geometries
  for (const m of meshes) {
    if (moving.has(m) || !m.visible || Array.isArray(m.material) || !m.parent) continue;
    m.updateMatrix();
    const g = m.geometry.clone();
    g.applyMatrix4(m.matrix);
    for (const name of Object.keys(g.attributes)) if (!['position', 'normal', 'uv'].includes(name)) g.deleteAttribute(name);
    if (!g.attributes.uv) g.setAttribute('uv', new THREE.Float32BufferAttribute(new Float32Array(g.attributes.position.count * 2), 2));
    if (!g.index) g.setIndex([...Array(g.attributes.position.count).keys()]);
    g.clearGroups();
    if (!bins.has(m.parent)) bins.set(m.parent, new Map());
    const byMat = bins.get(m.parent);
    if (!byMat.has(m.material)) byMat.set(m.material, []);
    byMat.get(m.material).push(g);
    m.parent.remove(m);
  }
  for (const [parent, byMat] of bins) {
    for (const [material, geos] of byMat) {
      const merged = new THREE.Mesh(geos.length > 1 ? mergeGeometries(geos, false) : geos[0], material);
      if (geos.length > 1) for (const g of geos) g.dispose();
      merged.name = 'baked';
      merged.castShadow = true;
      merged.receiveShadow = true;
      parent.add(merged);
    }
  }
  robot.updateMatrixWorld(true);
  let after = 0;
  robot.traverse((o) => { if (o.isMesh) after += 1; });
  return { before: meshes.length, after };
}

/** Sets whether a robot casts and receives shadows (on in the experiment, off on the shelf). */
export function setRobotShadows(robot, on) {
  robot.traverse((o) => { if (o.isMesh) { o.castShadow = on; o.receiveShadow = on; } });
}

/* ---------------------------------------------------------------------------------------------
 * The shelf
 * ------------------------------------------------------------------------------------------- */

/** What the sign on top of the dock says */
export const SIGN_TEXT = 'Lab Robots';

function signTexture() {
  if (typeof document === 'undefined') return null;
  const canvas = document.createElement('canvas');
  canvas.width = 256;
  canvas.height = 48;
  const ctx = canvas.getContext && canvas.getContext('2d');
  if (!ctx || typeof ctx.fillText !== 'function') return null;
  ctx.fillStyle = '#0b1018';
  ctx.fillRect(0, 0, 256, 48);
  ctx.fillStyle = '#ffd24a';
  for (let i = -2; i < 18; i++) { ctx.beginPath(); ctx.moveTo(i * 16, 48); ctx.lineTo(i * 16 + 8, 48); ctx.lineTo(i * 16 + 20, 40); ctx.lineTo(i * 16 + 12, 40); ctx.fill(); }
  ctx.font = '700 22px Arial, Helvetica, sans-serif';
  ctx.textAlign = 'center';
  ctx.textBaseline = 'middle';
  ctx.fillStyle = '#e8eef8';
  ctx.fillText(SIGN_TEXT, 128, 20);
  const tex = new THREE.CanvasTexture(canvas);
  tex.colorSpace = THREE.SRGBColorSpace;
  return tex;
}

/**
 * Builds the shelf with every lab's robot on it. `mats` are the lab's optics materials (the robots
 * use them too). Returns a group whose userData has:
 *   slots     { lab: { robot, anchor, scale, ring, pad, docked } }
 *   tick(t)   idles the robots that are on the shelf, and lights the empty places
 *   placeOf(lab)  { pos, yaw, scale } of a robot's place, in the room
 *   undock(lab)   takes the robot off the shelf into the scene, keeping where it is; returns it
 *   dock(lab)     puts it back in its place
 *   triangles, drawCalls
 */
export function createRobotShelf(mats = {}) {
  const group = new THREE.Group();
  group.name = 'robot-shelf';
  group.position.set(SHELF.centre[0], FLOOR_Y, SHELF.centre[1]);
  group.rotation.y = SHELF.yaw;

  const frame = new THREE.MeshStandardMaterial({ color: 0x1a2130, metalness: 0.55, roughness: 0.4 });
  const board = new THREE.MeshStandardMaterial({ color: 0x232b38, metalness: 0.6, roughness: 0.35 });
  const post = mats.stainless || new THREE.MeshStandardMaterial({ color: 0xd9e2ec, metalness: 0.94, roughness: 0.16 });
  const brass = mats.brass || new THREE.MeshStandardMaterial({ color: 0xd7a852, metalness: 0.93, roughness: 0.22 });
  const W = SHELF.width, D = SHELF.depth, top = SHELF.top - FLOOR_Y;
  // the frame and sign are one group, so that a click on them can be told from a click on a robot
  const frameGroup = new THREE.Group();
  frameGroup.name = 'dock-frame';
  group.add(frameGroup);
  const addTo = (parent) => (geo, mat, x, y, z) => { const m = new THREE.Mesh(geo, mat); m.position.set(x, y, z); parent.add(m); return m; };
  const addFrame = addTo(frameGroup);
  const add = addTo(group);

  // a closed cabinet below the first tier (out of sight behind the table), posts and boards above
  const base = -FLOOR_Y + SHELF.tiers[0] - 0.06;
  addFrame(new THREE.BoxGeometry(W, base, D), frame, 0, base / 2, 0);
  for (const s of [-1, 1]) addFrame(new THREE.BoxGeometry(0.03, base - 0.3, 0.02), board, s * W / 4, base / 2, D / 2 + 0.01);
  for (const s of [-1, 1]) addFrame(new THREE.BoxGeometry(0.06, 0.22, 0.05), brass, s * 0.12, base * 0.62, D / 2 + 0.03);
  for (const sx of [-1, 1]) for (const sz of [-1, 1]) {
    addFrame(new THREE.CylinderGeometry(0.045, 0.045, top - base, 10), post, sx * (W / 2 - 0.06), (top + base) / 2, sz * (D / 2 - 0.06));
  }
  addFrame(new THREE.BoxGeometry(W, top - base, 0.03), frame, 0, (top + base) / 2, -D / 2 + 0.015);
  for (const y of [...SHELF.tiers.slice(1), SHELF.top]) addFrame(new THREE.BoxGeometry(W, 0.07, D), board, 0, y - FLOOR_Y - 0.035, 0);
  addFrame(new THREE.BoxGeometry(W, 0.07, D), board, 0, base + 0.035, 0);

  // the sign on top
  const signTex = signTexture();
  const signMat = new THREE.MeshStandardMaterial({ color: signTex ? 0xffffff : 0x0b1018, map: signTex, emissive: 0xffffff, emissiveMap: signTex, emissiveIntensity: signTex ? 0.55 : 0, roughness: 0.6 });
  addFrame(new THREE.BoxGeometry(W * 0.9, W * 0.9 * 48 / 256 * 1.15, 0.05), signMat, 0, top + 0.06 + W * 0.9 * 48 / 256 * 0.575, D / 2 - 0.1);

  const slots = {};
  const tmp = new THREE.Box3();
  for (const [lab, [tier, side]] of Object.entries(SHELF_SLOTS)) {
    const key = LAB_ROBOT_FOR[lab];
    const robot = LAB_ROBOTS[key](mats);
    const baked = bakeStaticParts(robot);
    robot.updateMatrixWorld(true);
    tmp.setFromObject(robot);
    const w = Math.max(tmp.max.x - tmp.min.x, 0.6 * (tmp.max.z - tmp.min.z));
    const h = tmp.max.y - tmp.min.y;
    const scale = Math.min(SHELF.scaleCap, SHELF.slotWidth / w, SHELF.slotHeight / h);
    const y = SHELF.tiers[tier] - FLOOR_Y;
    const x = side * W / 4;
    // the robot's own origin, set so that its footprint is centred on its place
    const anchor = new THREE.Group();
    anchor.position.set(x - scale * (tmp.min.x + tmp.max.x) / 2, y, -scale * (tmp.min.z + tmp.max.z) / 2 + 0.04);
    anchor.scale.setScalar(scale);
    group.add(anchor);
    const accent = ACCENTS[key] || 0xffffff;
    const padR = Math.min(0.48, SHELF.slotWidth * 0.42);
    const pad = add(new THREE.CylinderGeometry(padR, padR + 0.02, 0.025, 24), new THREE.MeshStandardMaterial({ color: 0x0c1118, emissive: accent, emissiveIntensity: 0.15, roughness: 0.5 }), x, y + 0.012, 0.04);
    const ring = add(new THREE.TorusGeometry(padR + 0.06, 0.025, 6, 32), new THREE.MeshBasicMaterial({ color: accent }), x, y + 0.03, 0.04);
    ring.rotation.x = Math.PI / 2;
    ring.visible = false;
    anchor.add(robot);
    setRobotShadows(robot, false);
    if (key === 'spiderBot') robot.userData.state.walk = 0;
    slots[lab] = { robot, anchor, scale, pad, ring, docked: true, key, baked };
  }

  const world = new THREE.Vector3();
  const quat = new THREE.Quaternion();
  const euler = new THREE.Euler();
  group.userData.slots = slots;
  group.userData.tick = (t) => {
    let k = 0;
    for (const slot of Object.values(slots)) {
      k += 1;
      // an empty place breathes in its robot's colour, waiting for it to come back
      slot.pad.material.emissiveIntensity = slot.docked ? 0.15 : 0.5 + 0.4 * Math.sin(3 * t);
      if (slot.docked) {
        slot.robot.userData.tick(t + 1.7 * k);
        // the robot picked in the character select shows off: a hop and a little twirl
        const f = slot.flourish ? 1 : 0;
        slot.flourishLevel = (slot.flourishLevel || 0) + (f - (slot.flourishLevel || 0)) * 0.15;
        const level = slot.flourishLevel;
        slot.robot.position.y = level * 0.18 * Math.abs(Math.sin(5.5 * t)) / slot.scale;
        slot.robot.rotation.y = level * 0.45 * Math.sin(2.6 * t);
        slot.ring.visible = slot.flourish || slot.hovered || false;
      }
    }
  };
  /** Marks `lab`'s robot as the one picked in the character select (null for none) */
  group.userData.setFlourish = (lab) => {
    for (const [key, slot] of Object.entries(slots)) slot.flourish = key === lab;
  };
  group.userData.frame = frameGroup;
  group.userData.placeOf = (lab) => {
    const slot = slots[lab];
    group.updateMatrixWorld(true);
    slot.anchor.getWorldPosition(world);
    slot.anchor.getWorldQuaternion(quat);
    euler.setFromQuaternion(quat, 'YXZ');
    return { pos: world.toArray(), yaw: euler.y, scale: slot.scale };
  };
  group.userData.undock = (lab) => {
    const slot = slots[lab];
    if (!slot.docked) return slot.robot;
    const scene = group.parent;
    group.updateMatrixWorld(true);
    const place = group.userData.placeOf(lab);
    slot.anchor.remove(slot.robot);
    if (scene) scene.add(slot.robot);
    slot.robot.position.fromArray(place.pos);
    slot.robot.rotation.set(0, place.yaw, 0);
    slot.robot.scale.setScalar(place.scale);
    slot.robot.updateMatrixWorld(true);
    slot.docked = false;
    setRobotShadows(slot.robot, true);
    return slot.robot;
  };
  group.userData.dock = (lab) => {
    const slot = slots[lab];
    if (slot.docked) return;
    if (slot.robot.parent) slot.robot.parent.remove(slot.robot);
    slot.robot.position.set(0, 0, 0);
    slot.robot.rotation.set(0, 0, 0);
    slot.robot.scale.setScalar(1);
    slot.anchor.add(slot.robot);
    slot.docked = true;
    setRobotShadows(slot.robot, false);
  };
  group.userData.triangles = countTriangles(group);
  let calls = 0;
  group.traverse((o) => { if (o.isMesh) calls += 1; });
  group.userData.drawCalls = calls;
  return group;
}

/* ---------------------------------------------------------------------------------------------
 * Travelling between the shelf and the table, each robot in its own way
 * ------------------------------------------------------------------------------------------- */

/** Seconds that each way of travelling takes */
export const TRAVEL_S = { parachute: 4.4, crane: 4.8, jiggle: 4.2, thread: 4.6, tunnel: 3.8, glide: 4.0 };

const smooth = (u) => { const v = Math.min(1, Math.max(0, u)); return v * v * (3 - 2 * v); };
const lerp = (a, b, u) => a + (b - a) * u;
const lerpAngle = (a, b, u) => a + Math.atan2(Math.sin(b - a), Math.cos(b - a)) * u;

/**
 * Where a robot is at fraction `u` (0 to 1) of a journey from `from` to `to` ({ pos, yaw, scale }),
 * travelling as `kind`: { pos, yaw, roll, scale, rotors, canopy, cables, cable, jiggle, flap, walk }.
 * Every robot flies on its little rotors: they unfold over the first eighth of the journey, spin
 * on the way, and fold away over the last eighth (rotors, 0 to 1). The way it travels keeps its
 * character on top of that:
 *   parachute  a hop up from the start, then down under a canopy as well (Freida)
 *   crane      up on two cables to the ceiling, across, and down (Ali)
 *   jiggle     an arc with a nervous jiggle of micromotion on it (Quentin)
 *   thread     along his own cable, strung from start to end, legs walking (Magnus)
 *   tunnel     an arc, with a quantum tunnel through the middle of it: gone, and back (Anti & Stokes)
 *   glide      a flapping glide (Nyx)
 */
export function travelPose(kind, from, to, u) {
  const t = Math.min(1, Math.max(0, u));
  const e = smooth(t);
  const [x0, y0, z0] = from.pos;
  const [x1, y1, z1] = to.pos;
  const heading = Math.atan2(x1 - x0, z1 - z0);
  const out = { pos: [lerp(x0, x1, e), lerp(y0, y1, e), lerp(z0, z1, e)], yaw: from.yaw, roll: 0,
    scale: lerp(from.scale, to.scale, e), rotors: smooth(t / 0.125) * (1 - smooth((t - 0.875) / 0.125)),
    canopy: 0, cables: false, cable: false, jiggle: 0, flap: 0, walk: 0 };
  // turn to face the way, and at the end the way the robot stands
  out.yaw = lerpAngle(lerpAngle(from.yaw, heading, smooth(t / 0.2)), to.yaw, smooth((t - 0.8) / 0.2));
  if (kind === 'parachute') {
    const apex = Math.max(y0, y1) + 4.0;
    if (t < 0.35) {
      const k = t / 0.35;
      const h = 0.4 * smooth(k);
      out.pos = [lerp(x0, x1, h), lerp(y0, apex, Math.sin(k * Math.PI / 2)), lerp(z0, z1, h)];
    } else {
      const k = (t - 0.35) / 0.65;
      const h = 0.4 + 0.6 * smooth(k);
      out.pos = [lerp(x0, x1, h), lerp(apex, y1, smooth(k)), lerp(z0, z1, h)];
      out.canopy = Math.min(1, (t - 0.35) / 0.06);
      out.roll = 0.12 * Math.sin(9 * t) * (1 - k);
    }
  } else if (kind === 'crane') {
    const high = 6.5;
    const h = smooth((t - 0.3) / 0.4);
    const y = t < 0.3 ? lerp(y0, high, smooth(t / 0.3)) : t < 0.7 ? high : lerp(high, y1, smooth((t - 0.7) / 0.3));
    out.pos = [lerp(x0, x1, h), y, lerp(z0, z1, h)];
    out.cables = true;
  } else if (kind === 'jiggle') {
    const arc = Math.sin(Math.PI * t);
    out.pos[1] += 2.5 * arc;
    out.pos[0] += 0.07 * arc * Math.sin(41 * t);
    out.pos[2] += 0.07 * arc * Math.cos(37 * t);
    out.jiggle = 1;
  } else if (kind === 'thread') {
    out.cable = true;
    out.walk = 1;
  } else if (kind === 'tunnel') {
    // the arc of a flight, but through the middle of it they tunnel: gone, and back further on
    out.pos[1] += 2.2 * Math.sin(Math.PI * t);
    const gone = smooth((t - 0.36) / 0.08) * (1 - smooth((t - 0.56) / 0.08));
    out.scale *= Math.max(0.001, 1 - gone);
    out.yaw += 4 * Math.PI * smooth((t - 0.36) / 0.28);
  } else if (kind === 'glide') {
    out.pos[1] += 2.0 * Math.sin(Math.PI * t);
    out.flap = t < 0.85 ? 1 : 1 - smooth((t - 0.85) / 0.15);
    out.roll = 0.18 * Math.sin(2.6 * Math.PI * t) * (1 - e);
  }
  return out;
}
