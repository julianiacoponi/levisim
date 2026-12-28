/**
 * The levibots hangar: a big dock of bays in the laser-enclosure frame in the right-hand back corner
 * of the lab room, where the lab robots (shared/lab_robots.js) stand when they are not guiding, with
 * bays to spare for more robots. It is in every lab whenever the page is open; the Robot guide
 * (ux/robot.js) takes the lab's own robot from it and puts it back. It is in sight from the lab's
 * opening view (OVERVIEW_CAMERA), from above and to the left of the table, and the character
 * select looks at it (dockView).
 *
 * Small robots seen from across the room do not need a hundred separate meshes each: the parts of
 * a robot that never move are merged into one mesh per material (bakeStaticParts), which keeps the
 * triangles and cuts the draw calls.
 */
import * as THREE from 'three';
import { detailRover } from './rover_detail.js';
import { drawLevibotsLogo, whenLevibotsLogoReady } from './levibots_brand.js';
import { mergeGeometries } from 'three/addons/utils/BufferGeometryUtils.js';
import { LAB_ROBOTS, LAB_ROBOT_FOR, countTriangles } from './lab_robots.js';

/** The bench camera of every lab (each scene's 'bench' bookmark) */
export const BENCH_CAMERA = { pos: [0.69, 9.94, 22.4], target: [0.40, 1.75, -0.80] };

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

/**
 * The view a lab opens on: from above and to the left of the table, far enough back to take in the
 * whole bench and, in the distance on the right, the levibots hangar. Reset view goes to the bench.
 */
export const OVERVIEW_CAMERA = { pos: [-13.0, 14.0, 20.0], target: [7.6, 0.3, -6.0] };

// The hangar stands on the floor in the laser-enclosure frame at the back on the right (where the
// background optical table was), turned a little towards the room.
const FLOOR_Y = -4.2;
const CENTRE = [18.0, -9.35];
export const SHELF = {
  centre: CENTRE,
  yaw: -0.2,
  columns: 4,              // bays across each tier
  columnWidth: 1.45,
  width: 4 * 1.45 + 0.3,   // outer width
  depth: 0.95,
  tiers: [-0.2, 1.7, 3.6], // heights of the three tier surfaces
  top: 5.5,
  slotWidth: 1.13,         // most width and height a robot may take in its bay
  slotHeight: 1.78,
  scaleCap: 1.0,           // and the most it is scaled to
};

/**
 * The camera of the character select: { pos, target }, in front of the hangar and a little to its
 * left, looking at the bays, which are behind the turntable of the select, out of focus.
 */
export function dockView({ distance = 14, turn = -0.12, rise = 0.15 } = {}) {
  const [cx, cz] = SHELF.centre;
  const low = SHELF.tiers[0] - 0.4;
  const high = SHELF.top + 0.9;   // the sign
  const midY = (low + high) / 2;
  const a = SHELF.yaw + turn;
  return { pos: [cx + distance * Math.sin(a), midY + rise, cz + distance * Math.cos(a)], target: [cx, midY, cz] };
}

/** Where each lab's robot stands: [tier, bay], bays counted from the left; the rest are free */
export const SHELF_SLOTS = {
  free_space_tweezer: [2, 0],
  coherent_scattering_cavity: [2, 1],
  paul_trap: [2, 2],
  magnetic_trap: [2, 3],
  two_tone_entanglement: [1, 1],
  dark_focus_tweezer: [1, 2],
};

/** The x of a bay's centre, in the hangar's frame */
export function bayX(bay) {
  return (bay - (SHELF.columns - 1) / 2) * SHELF.columnWidth;
}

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
  // meshes whose geometry a tick rebuilds (Quentin's cables) are never merged
  for (const m of meshes) if (m.userData.emitter || m.userData.live || m.userData.blink || m.isInstancedMesh || m.material.vertexColors) moving.add(m);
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
  robot.traverse((o) => { if (o.isMesh && !o.userData.emitter) { o.castShadow = on; o.receiveShadow = on; } });
  // The projected field is light. Its batched filaments must never darken the desk.
  if (on) robot.userData.levitation?.traverse(o => { o.castShadow = o.receiveShadow = false; });
}

/* ---------------------------------------------------------------------------------------------
 * The shelf
 * ------------------------------------------------------------------------------------------- */

/** What the sign on top of the dock says */
export const SIGN_TEXT = 'levibots';

// The local guide also needs a portrait rig: its real rig may be carrying
// a parachute, crane or other travelling props when the selector opens.
export function buildShelfRobot(key, mats = {}) {
  const robot = LAB_ROBOTS[key](mats);
  if (key === 'goggleBot') detailRover(robot);
  if (typeof document !== 'undefined' && document.body?.hasAttribute?.('data-bots')) {
    // One transmitting lens would force a second render of the entire room.
    robot.traverse(o => { if (o.material?.transmission) o.material.transmission = 0; });
  }
  robot.userData.baked = bakeStaticParts(robot);
  robot.userData.levitation?.userData.prepareUpper();
  if (key === 'spiderBot') robot.userData.state.walk = 0;
  robot.userData.tick(0);
  return robot;
}

function signTexture() {
  if (typeof document === 'undefined') return null;
  const canvas = document.createElement('canvas');
  canvas.width = 512;
  canvas.height = 110;
  const ctx = canvas.getContext && canvas.getContext('2d');
  if (!ctx || typeof ctx.fillText !== 'function') return null;
  const draw = () => {
    ctx.fillStyle = '#0b1018';
    ctx.fillRect(0, 0, 512, 110);
    ctx.fillStyle = '#ffd24a';
    for (let i = -2; i < 36; i++) { ctx.beginPath(); ctx.moveTo(i * 16, 110); ctx.lineTo(i * 16 + 8, 110); ctx.lineTo(i * 16 + 20, 100); ctx.lineTo(i * 16 + 12, 100); ctx.fill(); }
    // the levibots logo, in levisim's font and style (shared/levibots_brand.js)
    drawLevibotsLogo(ctx, 256, 50, 82, { dark: true });
  };
  draw();
  const tex = new THREE.CanvasTexture(canvas);
  // drawn again with the logo's SVG once it has loaded
  whenLevibotsLogoReady(() => { draw(); tex.needsUpdate = true; });
  tex.colorSpace = THREE.SRGBColorSpace;
  tex.anisotropy = 4;
  return tex;
}

/** An owl's look behind: 0 to 1 (half a turn) and back over u = 0 to 1, holding at the back */
export function owlTurn(u) {
  const sm = (v) => { const x = Math.min(1, Math.max(0, v)); return x * x * (3 - 2 * x); };
  return u < 0.3 ? sm(u / 0.3) : u < 0.7 ? 1 : sm((1 - u) / 0.3);
}

const ease = (u) => { const v = Math.min(1, Math.max(0, u)); return v * v * (3 - 2 * v); };
/** 0 to 1 over [a, b] of p, eased; 0 before, 1 after */
const span = (p, a, b) => ease((p - a) / (b - a));
/** up over [a, b], down over [c, d] */
const hump = (p, a, b, c, d) => span(p, a, b) * (1 - span(p, c, d));

// A repeatable set of measurements, independent of the display frame rate.
// Alternate longer sweeps with small corrections and an occasional second tap.
// [elapsed seconds, rail mark, probe depth, check again]
const readings = [
  [0,0,0], [1.95,.79,.53], [3.42,.52,.65,true], [5.87,-.86,.42],
  [7.6,-.4,.69,true], [9.9,.26,.56], [11.4,.88,.62], [14.1,-.71,.49,true], [16,0,.6],
];
function measure(rs, time) {
  const t = time % readings.at(-1)[0];
  const i = readings.findIndex(([end]) => end > t);
  const [start,from] = readings[i-1];
  const [end,to,depth,recheck] = readings[i];
  const u = (t-start)/(end-start);
  const move = span(u,0,.35);
  const nudge = hump(u,.24,.35,.36,.48);
  rs.rail = from+(to-from)*move + Math.sign(to-from)*.055*nudge;
  rs.travel = Math.sign(to-from)*Math.sin(Math.PI*move);
  rs.probe = depth*hump(u,.31,.57,.79,.99) + .05*hump(u,.47,.54,.54,.63)
    - (recheck ? .105*hump(u,.61,.68,.69,.76) : 0);
  rs.reading = hump(u,.39,.61,.8,.9);
}

/**
 * The show each robot puts on when it is picked in the character select, `p` seconds after it was
 * picked (-1 for none), faded in and out by `level` (0 to 1). Sets the robot's own state and its
 * pose in its place (position, turn and size, in its own units), before its tick:
 *   Freida   rolls back and forth on her tracks, twirls right round, and bounces on her jets
 *   Ali      no hop: the hoist bounces on its spring and the screen pulls one face after another
 *   Quentin  plugs his cable arms into his head, which loses him his particle; he looks sad, unplugs,
 *            and the particle zips back in
 *   Magnus   sticks his legs out of his body, then hovers on his field lines, as when he travels
 *   Anti & Stokes  drive an arc, demonstrate a half spin and exchange places twice
 *   Nyx      spread wings, turn, invert the face, then groom a wing
 */
export function showOff(slot, p, level = 1) {
  const r = slot.robot, rs = r.userData.state || {};
  const L = Math.min(1, Math.max(0, level));
  r.position.set(0, 0, 0);
  r.rotation.set(0, 0, 0);
  r.scale.setScalar(1);
  const on = p >= 0 && L > 0.001;
  // Fade a completed turn to its nearest resting orientation. Interpolating
  // a full 2π or 4π back to zero makes the outgoing portrait spin wildly.
  const blendTurn = angle => angle - (1-L)*Math.atan2(Math.sin(angle),Math.cos(angle));
  switch (slot.key) {
    case 'goggleBot': {
      const q = on ? p % 13 : -1;
      const roll = q >= 0 && q < 1.8 ? Math.sin(2 * Math.PI * q / 0.9) * Math.sin(Math.PI * q / 1.8) : 0;
      r.position.z = L * 0.3 * roll;
      r.rotation.y = blendTurn(2*Math.PI*span(q,1.9,3.1));
      rs.drive = r.position.z;
      // Keep the marked links in phase across full turns.
      rs.steer = r.rotation.y + (on ? Math.floor(p/13)*2*Math.PI : 0);
      // Hold up the beam profiler, point at the drifting spot and centre it.
      rs.present = L * hump(q,5.25,6.35,9.25,10.12);
      rs.point = L * hump(q,5.84,6.88,8.94,9.68);
      rs.align = span(q,7.46,8.69);
      rs.scan = Math.min(3.43,Math.max(0,q-5.3));
      // Two burns, a short coast between them, then a soft touchdown.
      const hop = Math.sin(Math.PI * (q - 3.2) / .85);
      r.position.y = L * hump(q,3.2,3.26,4.84,4.9) * .42 * hop*hop;
      rs.clearance = r.position.y;
      rs.thrust = L * hump(q,3.14,3.35,4.78,4.97) * (1-.32*hop**4);
      break;
    }
    case 'gantryBot': {
      const q = on ? p % 19.5 : 0;
      rs.play = on ? L : 0;
      rs.showTime = Math.min(q,16);
      measure(rs, q < 16 ? q : 0);
      rs.face = Math.floor(rs.showTime / 1.25) % 7;
      break;
    }
    case 'quadBot': {
      // up go the hands (1.4 s), click into the jacks: a jolt; the particle slips away; a sulk;
      // the hands come down and the particle zips back home
      const q = on ? p % 9.7 : -1;
      rs.plug = L * hump(q, 0, 1.4, 4.4, 5.2);
      rs.shock = L * hump(q, 1.3, 1.42, 1.9, 2.4);
      rs.lost = L * (span(q, 1.7, 2.6) * (1 - span(q, 5.2, 5.45)));
      rs.sad = L * hump(q, 2.5, 3.1, 5.2, 5.6);
      rs.rf = 0.4 + 0.6 * L * hump(q, 1.3, 1.45, 1.6, 2.0);
      // a little hop for joy when it is back
      r.position.y = L * 0.12 * Math.max(0, Math.sin(Math.PI * Math.min(1, Math.max(0, (q - 5.5) / 0.45))));
      break;
    }
    case 'spiderBot': {
      const q = on ? p % 9.35 : -1;
      // Energise the field while the last tripod is still supporting him.
      rs.splay = L * hump(q,.12,1.58,4.35,5.86);
      rs.lev = L * hump(q,.08,.84,5.18,5.94);
      const hover = L * hump(q,1.56,2.24,3.54,4.32);
      r.position.y = hover * (0.45 + 0.04 * Math.sin(5 * p));
      r.rotation.y = hover * 0.5 * Math.sin(Math.PI * Math.min(1, Math.max(0, (q - 1.0) / 3.5)));
      rs.levReach = r.position.y;
      break;
    }
    case 'twinToneBot': {
      const q = on ? p % 12.6 : -1;
      // Drive an arc, reverse through the centre, then return to the start.
      // Both wheels roll without slipping, even when the axle changes heading.
      const turn = L * (.63*hump(q,.12,1.27,1.38,2.52) - .59*hump(q,2.52,3.75,3.82,4.94));
      const radius = .43;
      r.position.set(radius*(1-Math.cos(turn)),0,radius*Math.sin(turn));
      r.rotation.y = turn;
      rs.drive = radius*turn;
      rs.steer = turn;
      const theta = 4*Math.PI*span(q,1.2,4.6);
      rs.spin = blendTurn(theta);
      // The spin-½ demonstration is followed by two short-range jumps.
      const jump = q < 6.7 ? (q-4.91)/1.42 : (q-7.11)/1.42;
      rs.jump = L>.5 && jump>0 && jump<1 ? jump : 0;
      rs.top = 1 - L*hump(jump,.13,.46,.54,.87);
      rs.exchange = L*hump(q,5.08,6.16,7.28,8.36);
      rs.swap = blendTurn(q < 4.9 ? theta/2 : q >= 5.62 && q < 7.82 ? Math.PI : 0);
      rs.pump = L*hump(q,.16,.97,8.68,9.2);
      break;
    }
    case 'nightOwlBot': {
      const q = on ? p % 20 : -1;
      // A single, unhurried opening beat uses local show time. Changing the
      // blend weight never changes the phase of a running oscillator.
      rs.flap = L*hump(q,.12,.94,2.08,2.98);
      rs.lift = L;
      rs.showTime = Math.max(0,q);
      // A brisk full swivel, then one slow inversion of the eyes and ears.
      rs.turn = blendTurn(2*Math.PI*span(q,3.2,6.32));
      rs.invert = L*hump(q,7.42,9.65,10.6,12.95);
      rs.preen = L*hump(q,13.38,14.48,15.92,16.98);
      rs.nod = rs.preen*(.5+.5*Math.cos((q-14.68)*7.4));
      break;
    }
    default: {
      r.position.y = L * 0.18 * Math.abs(Math.sin(5.5 * Math.max(0, p)));
      r.rotation.y = L * 0.45 * Math.sin(2.6 * Math.max(0, p));
    }
  }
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

  // a closed cabinet below the first tier, then posts at the ends and between the bays, a back
  // panel and the tier boards above; strip lights under each board light the bay below
  const base = -FLOOR_Y + SHELF.tiers[0] - 0.06;
  addFrame(new THREE.BoxGeometry(W, base, D), frame, 0, base / 2, 0);
  for (let c = 0; c < SHELF.columns; c++) addFrame(new THREE.BoxGeometry(0.03, base - 0.3, 0.02), board, bayX(c), base / 2, D / 2 + 0.01);
  for (let c = 0; c <= SHELF.columns; c++) {
    const x = (c - SHELF.columns / 2) * SHELF.columnWidth;
    const r = c === 0 || c === SHELF.columns ? 0.055 : 0.03;
    for (const sz of [-1, 1]) addFrame(new THREE.CylinderGeometry(r, r, top - base, 8), post, x, (top + base) / 2, sz * (D / 2 - 0.06));
  }
  addFrame(new THREE.BoxGeometry(W, top - base, 0.03), frame, 0, (top + base) / 2, -D / 2 + 0.015);
  for (const y of [...SHELF.tiers.slice(1), SHELF.top]) addFrame(new THREE.BoxGeometry(W, 0.07, D), board, 0, y - FLOOR_Y - 0.035, 0);
  addFrame(new THREE.BoxGeometry(W, 0.07, D), board, 0, base + 0.035, 0);
  const strip = new THREE.MeshBasicMaterial({ color: 0xbfe3ff });
  for (const y of [...SHELF.tiers.slice(1), SHELF.top]) addFrame(new THREE.BoxGeometry(W - 0.3, 0.02, 0.05), strip, 0, y - FLOOR_Y - 0.08, D / 2 - 0.12);

  // the sign on top
  const signTex = signTexture();
  const signMat = new THREE.MeshStandardMaterial({ color: signTex ? 0xffffff : 0x0b1018, map: signTex, emissive: 0xffffff, emissiveMap: signTex, emissiveIntensity: signTex ? 1.05 : 0, roughness: 0.6 });
  // the name on the front face only (+z, the dock's front): the back, edges and top are plain
  const signW = 3.4, signH = signW * 110 / 512;
  const sign = addFrame(new THREE.BoxGeometry(signW, signH, 0.05), [frame, frame, frame, frame, signMat, frame], 0, top + 0.06 + signH / 2, D / 2 - 0.1);
  sign.name = 'dock-sign';
  const lightPipe = new THREE.MeshBasicMaterial({color:0xc8edff, toneMapped:false});
  for (const side of [-1,1]) {
    addFrame(new THREE.BoxGeometry(.018,signH*.82,.025),lightPipe,
      side*(signW/2-.035),sign.position.y,sign.position.z+.03);
  }

  // the bays to spare: a dim pad each, for the robots still to come
  const taken = new Set(Object.values(SHELF_SLOTS).map(([t, c]) => `${t}:${c}`));
  const spareMat = new THREE.MeshStandardMaterial({ color: 0x0c1118, emissive: 0x4a5568, emissiveIntensity: 0.18, roughness: 0.5 });
  const spareGeo = new THREE.CylinderGeometry(0.4, 0.42, 0.025, 20);
  for (let t = 0; t < SHELF.tiers.length; t++) for (let c = 0; c < SHELF.columns; c++) {
    if (taken.has(`${t}:${c}`)) continue;
    addFrame(spareGeo, spareMat, bayX(c), SHELF.tiers[t] - FLOOR_Y + 0.012, 0.04).name = 'dock-spare-bay';
  }

  const slots = {};
  const tmp = new THREE.Box3();
  for (const [lab, [tier, bay]] of Object.entries(SHELF_SLOTS)) {
    const key = LAB_ROBOT_FOR[lab];
    const robot = buildShelfRobot(key,mats);
    const baked = robot.userData.baked;
    robot.updateMatrixWorld(true);
    tmp.setFromObject(robot);
    const w = Math.max(tmp.max.x - tmp.min.x, 0.6 * (tmp.max.z - tmp.min.z));
    const h = tmp.max.y - tmp.min.y;
    const scale = Math.min(SHELF.scaleCap, SHELF.slotWidth / w, 1.63 / h,
      (SHELF.depth - .08) / (tmp.max.z - tmp.min.z));
    const y = SHELF.tiers[tier] - FLOOR_Y;
    const x = bayX(bay);
    // the robot's own origin, set so that its footprint is centred on its place
    const anchor = new THREE.Group();
    anchor.position.set(x - scale * (tmp.min.x + tmp.max.x) / 2, y + .028, -scale * (tmp.min.z + tmp.max.z) / 2 + .015);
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
    slots[lab] = { robot, anchor, scale, pad, ring, docked: true, key, baked };
  }

  const world = new THREE.Vector3();
  const quat = new THREE.Quaternion();
  const euler = new THREE.Euler();
  group.userData.slots = slots;
  let lastTick;
  group.userData.tick = (t) => {
    const ease = 1 - Math.exp(-10 * Math.max(0,Math.min(.1,t-(lastTick ?? t))));
    lastTick = t;
    for (const slot of Object.values(slots)) {
      // an empty place breathes in its robot's colour, waiting for it to come back
      slot.pad.material.emissiveIntensity = slot.docked ? 0.15 : 0.5 + 0.4 * Math.sin(3 * t);
      if (slot.docked) {
        const f = slot.flourish ? 1 : 0;
        slot.flourishLevel = (slot.flourishLevel || 0) + (f - (slot.flourishLevel || 0)) * ease;
        // the clock of the show starts when the robot is picked, and runs on while it winds down
        if (slot.flourish && slot.flourishT0 == null) slot.flourishT0 = t;
        if (!slot.flourish && slot.flourishLevel < 0.01) slot.flourishT0 = null;
        const p = slot.flourishT0 == null ? -1 : t - slot.flourishT0;
        showOff(slot, p, slot.flourishLevel);
        slot.robot.userData.tick(t);
        slot.ring.visible = slot.flourish || slot.hovered || false;
      }
    }
  };
  /** Marks `lab`'s robot as the one picked in the character select (null for none) */
  group.userData.setFlourish = (lab) => {
    for (const [key, slot] of Object.entries(slots)) slot.flourish = key === lab;
  };
  group.userData.frame = frameGroup;
  /** the levibots sign: with the robots, the only parts of the dock that take a click */
  group.userData.sign = sign;
  group.userData.placeOf = (lab) => {
    const slot = slots[lab];
    group.updateMatrixWorld(true);
    slot.anchor.getWorldPosition(world);
    slot.anchor.getWorldQuaternion(quat);
    euler.setFromQuaternion(quat, 'YXZ');
    return { pos: world.toArray(), yaw: euler.y, scale: slot.scale, dock: true };
  };
  group.userData.undock = (lab) => {
    const slot = slots[lab];
    if (!slot.docked) return slot.robot;
    // the show stops: the robot leaves with its state at rest
    showOff(slot, -1, 0);
    slot.flourishT0 = null;
    slot.flourishLevel = 0;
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
export const TRAVEL_S = { parachute: 4.4, crane: 4.8, jiggle: 4.2, thread: 4.6, tunnel: 3.8, glide: 4.0, maglev: 4.6, swoop: 4.4, apparate: 3.6 };

const smooth = ease;
// Zero velocity and acceleration at both ends of a translation.
function glide(u) {
  const x = THREE.MathUtils.clamp(u,0,1);
  return x*x*x*(10+x*(6*x-15));
}

export const BAY_FRACTION = .16;
export function outsideBay(dock) {
  const [x,y,z] = dock.pos;
  return { ...dock, dock:false, pos:[x+2.5*Math.sin(dock.yaw),y+.045,z+2.5*Math.cos(dock.yaw)] };
}
const lerp = (a, b, u) => a + (b - a) * u;
const lerpAngle = (a, b, u) => a + Math.atan2(Math.sin(b - a), Math.cos(b - a)) * u;

/**
 * Where a robot is at fraction `u` (0 to 1) of a journey from `from` to `to` ({ pos, yaw, scale }),
 * travelling as `kind`: { pos, yaw, roll, scale, rotors, canopy, cables, cable, jiggle, flap, walk }.
 * The same poses are sampled for obstacle checks and used for rendering.
 *   parachute  jet-assisted launch, canopy descent and braking burn (Freida)
 *   crane      lift and swing on two cables (Ali)
 *   jiggle     RF levitation with micromotion (Quentin)
 *   maglev     staggered foot lift into the magnetic field (Magnus)
 *   apparate   collapse and reappear on paired light pulses (Anti & Stokes)
 *   swoop      wingbeats, glide and landing flare (Nyx)
 */
export function travelPose(kind, from, to, u, route = null) {
  const t = Math.min(1, Math.max(0, u));
  // Slide normal to the shelf in the resting pose. Only start rising, turning,
  // growing or deploying wings once the entire body has cleared the lip.
  if (from.dock || to.dock) {
    const leaving = !!from.dock;
    const dock = leaving ? from : to;
    const step = leaving ? t : 1-t;
    const outside = outsideBay(dock);
    const duration = BAY_FRACTION;
    if (step <= duration) {
      const pose = travelPose(kind, outside, outside, 0);
      // Ease across the lip while both projections are lit. Accelerate
      // into open space once the floor is carrying the guide's weight.
      const slide = step/duration;
      const k = kind==='jiggle' || kind==='maglev'
        ? .32*glide(slide/.68) + .68*glide((slide-.39)/.61)
        : glide(slide);
      pose.pos = dock.pos.map((v,i) => i === 1 ? v : lerp(v,outside.pos[i],k));
      if (kind === 'jiggle') {
        // Get the coil clear of the pad before the field curls over its edge.
        pose.pos[1] += .045*smooth((step-.018)/.024);
        return { ...pose, yaw:dock.yaw, inBay:true, charge:smooth(step/.03) };
      }
      if (kind === 'maglev') {
        pose.pos[1] += .045*smooth((step-.035)/.04);
        return { ...pose, yaw:dock.yaw, inBay:true, lev:smooth(step/.03), splay:smooth(step/.06) };
      }
      pose.pos[1] += .045*smooth(step/.04);
      return { ...pose, yaw:dock.yaw, rotors:0, cables:false, flap:0, lev:0, inBay:true };
    }

    const f = (step-duration)/(1-duration);
    const pose = leaving ? travelPose(kind,outside,to,f,route) : travelPose(kind,from,outside,1-f,route);
    if (kind === 'maglev') {
      // The shelf end is already airborne after sliding clear of the bay.
      pose.splay = smooth((1-f)/.10);
      pose.lev = smooth((1-f)/.045);
    }
    if (kind === 'jiggle') pose.charge = smooth((1-f)/.05);
    if (!leaving) pose.canopy *= smooth(f/.18);
    return pose;
  }
  // Leave and approach the table vertically, with yaw and tilt settled at contact.
  const e = glide((t-.085)/.83);
  const clear = smooth((t-.10)/.14) * smooth((.90-t)/.14);
  const [x0, y0, z0] = from.pos;
  const [x1, y1, z1] = to.pos;
  const lift = (route && route.lift) || 0;
  // the ground track: straight, or bent round an obstacle through route.via ([x, z]), a quadratic
  // curve whose middle passes through via
  const via = route && route.via;
  const cx = via ? 2 * via[0] - (x0 + x1) / 2 : (x0 + x1) / 2;
  const cz = via ? 2 * via[1] - (z0 + z1) / 2 : (z0 + z1) / 2;
  const tx = (h) => (1 - h) * (1 - h) * x0 + 2 * (1 - h) * h * cx + h * h * x1;
  const tz = (h) => (1 - h) * (1 - h) * z0 + 2 * (1 - h) * h * cz + h * h * z1;
  const heading = Math.atan2(2 * (1 - e) * (cx - x0) + 2 * e * (x1 - cx), 2 * (1 - e) * (cz - z0) + 2 * e * (z1 - cz));
  const out = { pos: [tx(e), lerp(y0, y1, e), tz(e)], yaw: from.yaw, roll: 0,
    scale: lerp(from.scale, to.scale, e), rotors: 0,
    canopy: 0, cables: false, cable: false, jiggle: 0, flap: 0, walk: 0, spread: 0, pitch: 0, lev: 0, spook: 0 };
  // turn to face the way, and at the end the way the robot stands
  out.yaw = lerpAngle(lerpAngle(from.yaw, heading, smooth((t-.10)/.16)), to.yaw, smooth((t-.74)/.16));
  const arc = Math.sin(Math.PI * smooth(t));
  // Keep the crossing continuous through the apex. A separate lift curve
  // lets the load settle vertically after lateral braking has finished.
  const bank = Math.sin(2*Math.PI*t)*clear;
  if (kind === 'parachute') {
    const apex = Math.max(y0,y1)+3.6+lift;
    const rise = glide(t/.37);
    const descent = smooth((t-.37)/.63);
    out.pos[1] = lerp(lerp(y0,apex,rise),y1,descent);
    out.canopy = smooth((t-.32)/.115);
    out.pitch = .17*bank*(1-.5*out.canopy);
    out.roll = .095*Math.sin(13*t)*clear*out.canopy;
  } else if (kind === 'crane') {
    const high = 5.85+lift;
    const h = glide((t-.18)/.64);
    out.pos = [tx(h),lerp(lerp(y0,high,glide((t-.076)/.27)),y1,glide((t-.65)/.276)),tz(h)];
    out.cables = true;
    // The hoist lags the trolley on acceleration, then swings through
    // vertical on braking. The small residual swing dies before touchdown.
    out.pitch = -.075*bank+.035*Math.sin(6*Math.PI*t)*clear;
    out.yaw = lerpAngle(from.yaw,to.yaw,glide((t-.23)/.54));
  } else if (kind === 'jiggle') {
    // A quadrupole field catches Quentin before the first lift. The
    // micromotion rides on a slower, critically braked descent.
    const altitude = glide((t-.05)/.215)*glide((.95-t)/.24);
    out.charge = smooth(t/.05)*smooth((1-t)/.05);
    out.pos[1] += (3.2+lift)*altitude + .064*Math.sin(13*Math.PI*t)*clear;
    out.pos[0] += .046*clear*Math.sin(41*t);
    out.pos[2] += .035*clear*Math.cos(37*t);
    out.jiggle = clear;
    out.roll = .038*clear*Math.sin(28*t);
    out.pitch = .115*bank;
  } else if (kind === 'thread') {
    out.pos[1] += lift * arc;
    // a spider walks any way it likes: it turns little by little, not on the spot
    out.yaw = lerpAngle(from.yaw, to.yaw, e);
    out.cable = true;
    out.walk = 1;
  } else if (kind === 'tunnel') {
    // the arc of a flight, but through the middle of it they tunnel: gone, and back further on
    out.pos[1] += (2.2 + lift) * arc;
    const gone = smooth((t - 0.36) / 0.08) * (1 - smooth((t - 0.56) / 0.08));
    out.scale *= Math.max(0.001, 1 - gone);
    out.yaw += 4 * Math.PI * smooth((t - 0.36) / 0.28);
  } else if (kind === 'maglev') {
    // Magnus rises on his own field, floats across on it, and settles: no rotors
    const bump = glide((t-.077)/.185) * glide((.923-t)/.185);
    const h = glide((t - 0.1) / 0.8);
    out.pos = [tx(h), lerp(y0, y1, h) + (1.5 + lift) * bump + 0.06 * Math.sin(7 * Math.PI * t) * bump, tz(h)];
    out.scale = lerp(from.scale, to.scale, h);
    out.rotors = 0;
    const edge = Math.min(t,1-t);
    out.lev = smooth(edge/.045);
    out.splay = smooth(edge/.10);
    out.pitch = .066*bank;
    // he turns only once he is up and moving, and back to his stance before he settles
    out.yaw = lerpAngle(lerpAngle(from.yaw, heading, smooth((t - 0.15) / 0.15)), to.yaw, smooth((t - 0.68) / 0.12));
  } else if (kind === 'swoop') {
    // an owl's flight, on its wings alone: a drop off the perch and a few beats up, a long glide
    // with the wings held out, a stoop (the dive, wings half tucked) and a flare, nose up, to land
    const A = 2.4 + lift;
    const pitch = -.2*Math.sin(Math.PI*smooth(t/.3))
      + .42*Math.sin(Math.PI*smooth((t-.62)/.28))
      - .24*Math.sin(Math.PI*smooth((t-.9)/.1));
    out.flap = (1-smooth((t-.22)/.12)+smooth((t-.80)/.10))*smooth(t/.12)*smooth((1-t)/.12);
    out.spread = smooth((t-.18)/.16)*(1-.65*smooth((t-.54)/.16)) + .4*smooth((t-.79)/.09);
    out.spread *= smooth((1-t)/.13);
    out.pitch = pitch*clear;
    out.pos[1] = lerp(y0,y1,e) + A*glide(t/.27)*glide((1-t)/.34) + .12*Math.sin(6*Math.PI*t)*clear;
    out.roll = 0.22 * Math.sin(2 * Math.PI * t) * smooth((t - 0.25) / 0.1) * (1 - smooth((t - 0.6) / 0.1));
    out.rotors = 0;
  } else if (kind === 'apparate') {
    // a quantum jump: they shimmer, twist and shrink to nothing where they are, and pop out of
    // nothing where they are going, with nothing in between
    const gone = t >= 0.5;
    const [px, py, pz] = gone ? to.pos : from.pos;
    out.pos = [px, py, pz];
    const vanish = smooth((t - 0.16) / 0.2);
    const appear = smooth((t - 0.62) / 0.2);
    const k = gone ? appear : 1 - vanish;
    const scale = gone ? to.scale : from.scale;
    out.scale = k * scale;
    // Collapse about the cavity, then lower the wheels onto the surface.
    out.pos[1] += scale*(.95*(1-k)+.13*Math.sin(Math.PI*k));
    // Turn only once the footprint fits inside the landing pad.
    const spin = smooth((.62-k)/.62) * Math.PI;
    out.yaw = gone ? to.yaw - spin : from.yaw + spin;
    out.spook = Math.max(Math.sin(Math.PI * Math.min(1, Math.max(0, (t - 0.06) / 0.36))), Math.sin(Math.PI * Math.min(1, Math.max(0, (t - 0.56) / 0.36))));
    out.rotors = 0;
  } else if (kind === 'glide') {
    out.pos[1] += (2.0 + lift) * arc;
    out.flap = t < 0.85 ? 1 : 1 - smooth((t - 0.85) / 0.15);
    out.roll = 0.18 * Math.sin(2.6 * Math.PI * t) * (1 - e);
  }
  return out;
}

/* ---------------------------------------------------------------------------------------------
 * Routes round what is in the way. A journey is sampled, and at each sample the robot is a box:
 * its footprint (wider while its rotors are out) times its height, at the scale it has there. A
 * route is clear when no such box meets a solid of the room or the bench (boxes { min, max }; the
 * caller leaves out the dock and the robot itself). The routes tried bend the ground track to one
 * side or the other and lift the flight, cheapest first.
 * ------------------------------------------------------------------------------------------- */

const ROUTE_SAMPLES = 144;
const ROUTE_MARGIN = 0.06;

/**
 * The boxes that a robot of shape `size` (see robotSize in ux/robot.js: its body, and its rotors
 * when out) fills at a pose: [{ min, max }], the body's footprint turned with the robot.
 */
export function poseBoxes(pose, size) {
  if (pose.scale < 0.001) return [];   // tunnelling: not there at all
  const k = pose.scale, m = ROUTE_MARGIN;
  const [x, y, z] = pose.pos;
  const rotation = new THREE.Euler(pose.pitch||0, pose.yaw, pose.roll||0, 'YXZ');
  const turn = new THREE.Matrix4().makeRotationFromEuler(rotation);
  const wing = Math.max(pose.spread||0, pose.flap||0) * .51;
  const bounds = new THREE.Box3(
    new THREE.Vector3(size.x0-wing,0,size.z0), new THREE.Vector3(size.x1+wing,size.height,size.z1)
  ).applyMatrix4(turn);
  const lo = bounds.min, hi = bounds.max;
  const boxes = [{min:[x+lo.x*k-m,y+lo.y*k,z+lo.z*k-m],max:[x+hi.x*k+m,y+hi.y*k,z+hi.z*k+m]}];
  if (pose.canopy > .01) {
    const r = pose.canopy*k;
    boxes.push({min:[x-r,y+size.height*k,z-r],max:[x+r,y+(size.height+1.7)*k,z+r]});
  }
  if (pose.rotors > 0.01 && size.rotorR > 0) {
    const r = size.rotorR * (0.55 + 0.45 * pose.rotors) * k + m;   // the arms swing out as they unfold
    boxes.push({ min: [x - r, y + size.rotorY0 * k - m, z - r], max: [x + r, y + size.rotorY1 * k + m, z + r] });
  }
  return boxes;
}

/** The solids that the robot meets at fraction u of the journey: [name, ...] (empty when clear). */
export function routeHits(kind, from, to, route, solids, size, u) {
  const hits = [];
  const pose = travelPose(kind,from,to,u,route);
  const boxes = poseBoxes(pose,size);
  // A body can clear the chamber while its field runs straight through it.
  // Reserve the entire column below each levitating guide.
  if (pose.lev || pose.charge) {
    const [x,y,z] = pose.pos;
    const r = (pose.lev ? .88 : .56)*pose.scale + ROUTE_MARGIN;
    boxes.push({min:[x-r,FLOOR_Y,z-r],max:[x+r,y,z+r]});
  }
  for (const a of boxes) {
    for (const b of solids) {
      if (a.max[0] > b.min[0] && a.min[0] < b.max[0] && a.max[1] > b.min[1] && a.min[1] < b.max[1] && a.max[2] > b.min[2] && a.min[2] < b.max[2]) hits.push(b.name || 'solid');
    }
  }
  return hits;
}

/** Every sample of the journey that meets a solid: [{ u, hits }] including the dock and table by default. */
export function journeyHits(kind, from, to, route, solids, size, { ends = 0 } = {}) {
  const out = [];
  for (let i = 0; i <= ROUTE_SAMPLES; i++) {
    const u = i / ROUTE_SAMPLES;
    if (u < ends || u > 1 - ends) continue;
    const hits = routeHits(kind, from, to, route, solids, size, u);
    if (hits.length) out.push({ u, hits });
  }
  return out;
}

/**
 * The cheapest clear route of a journey: { via, lift, clear }. via is null for the straight track;
 * when nothing tried is clear, the route that meets least is returned with clear = false.
 */
export function planRoute(kind, from, to, solids, size, table = null) {
  const [x0, , z0] = from.pos;
  const [x1, , z1] = to.pos;
  const dx = x1 - x0, dz = z1 - z0;
  const len = Math.hypot(dx, dz) || 1;
  const nx = -dz / len, nz = dx / len;   // across the straight track
  const mx = (x0 + x1) / 2, mz = (z0 + z1) / 2;
  const sides = [0, 1.5, -1.5, 3, -3, 4.5, -4.5, 6, -6];
  const lifts = kind === 'thread' ? [0, 0.5, 1] : [0, 1, 2, 3.5, 5];
  const tries = [];
  // Swing the field around the front-right corner before approaching the
  // pad. This leaves an unobstructed stretch of floor for the contact wave.
  if (table && (kind==='maglev' || kind==='jiggle')) {
    for (const offset of [.15,.8,1.5]) {
      tries.push({via:[table.max.x+2,table.max.z+offset],lift:0,cost:offset});
    }
  }
  for (const d of sides) for (const lift of lifts) tries.push({ via: d ? [mx + d * nx, mz + d * nz] : null, lift, cost: Math.abs(d) + 1.2 * lift });
  tries.sort((a, b) => a.cost - b.cost);
  let best = null;
  for (const tr of tries) {
    const hits = [];
    for (let i=0;i<=ROUTE_SAMPLES;i++) {
      if (routeHits(kind,from,to,tr,solids,size,i/ROUTE_SAMPLES).length) hits.push(i);
      if (best && hits.length >= best.n) break;
    }
    if (!hits.length) return { via: tr.via, lift: tr.lift, clear: true };
    if (!best || hits.length < best.n) best = { via: tr.via, lift: tr.lift, clear: false, n: hits.length };
  }
  return { via: best.via, lift: best.lift, clear: false };
}
