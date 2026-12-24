/**
 * The laboratory around the optical table, shared by every levisim web lab: an electronics rack,
 * a whiteboard and a shelf of optics on the back wall, the door of the laser controlled area with
 * its warning lamp and goggles, a cable tray, a vacuum cart and a gas cylinder by the wall, a
 * second (background) optical table, and the ceiling with light panels and filter units.
 *
 * The room is scenery: it never casts shadows, it is built from a handful of merged meshes (one
 * per material) so that it costs a few draw calls, and everything in it stands behind the back
 * edge of the table (z < -6) or well to its side (|x| > 10), so that from the bench views it can
 * never come between the camera and the experiment or the monitor. tests/test_web_general.py
 * checks the triangle budget and the sight lines.
 */
import * as THREE from 'three';
import { mergeGeometries } from 'three/addons/utils/BufferGeometryUtils.js';
import { enableRichText } from './rich_text.js';
import { createPaperInbox, connectPaperInbox, openPapers } from './paper_inbox.js';
import { WHITEBOARD_PLACE, WhiteboardSession, registerPlace, whiteboardFor } from './whiteboard_draw.js';
import { TROPHY_PLACE, createTrophyPodium } from './trophy_podium.js';
import { addPort, cableGeometries } from './cables.js';
import { TIMETABLE_PLACE, TIMETABLE_PX, drawTimetable, openTimetable } from './ga_timetable.js';

/** Height of the floor and position of the back wall (as in buildDarkroomBackdrop). */
export const ROOM_FLOOR_Y = -4.2;
export const ROOM_BACK_WALL_Z = -12.5;
/** Height of the ceiling, and how far below it the camera must be for the ceiling to be drawn. */
export const ROOM_CEILING_Y = 15.0;
export const CEILING_MARGIN = 0.75;

/**
 * Most triangles the surroundings may add to a lab (the experiments themselves use 30k to 70k);
 * raised from 9000 for the pump station's manifold, the vacuum line under the table and the in-tray.
 */
export const ROOM_TRIANGLE_BUDGET = 10500;

/**
 * What the room must leave in plain sight from the bench views: the monitor screen (centre and
 * size; the same in every lab) and the volume above the table where the experiments stand.
 */
export const ROOM_KEEP_CLEAR = {
  monitor: { centre: [2.45, 3.6, -4.3], size: [7.28, 4.68] },
  experiment: { min: [-8.8, 0.0, -5.4], max: [8.8, 4.5, 5.4] },
};

/**
 * Where the vacuum line from the pump station comes up under the table: below the experiment's
 * vacuum chamber, where a gate valve on a feedthrough through the breadboard pumps it; or, in a lab
 * without a vacuum chamber (the dark focus tweezer traps in a liquid), a closed valve under the
 * table. x and z of the valve's axis, in the room's (and the table's) frame.
 */
export const VACUUM_FEEDTHROUGH = {
  free_space_tweezer: { x: 0.0, z: 1.22, chamber: true },
  coherent_scattering_cavity: { x: -1.65, z: 0.85, chamber: true },
  paul_trap: { x: -1.45, z: 0.85, chamber: true },
  magnetic_trap: { x: -1.45, z: 0.85, chamber: true },
  two_tone_entanglement: { x: -1.55, z: 0.85, chamber: true },
  dark_focus_tweezer: { x: 0.6, z: 1.15, chamber: false },
  '': { x: -1.45, z: 0.85, chamber: true },
};
/**
 * Where the PAPERS tray stands on the optical table: square in the table's front-right corner, as
 * big as the schematic sticker (about 3.2 wide), its front 0.25 in from the table's front edge and
 * its right side 0.25 in from the right edge (the tables are 17.2-17.6 by 10.6-10.8). `yaw` turns
 * it about the vertical (0: its front, and the PAPERS label, face the room's front, +z). The bench
 * views are framed to take in the whole front of the table, corner included. The place keeps clear
 * of the bench's optics, cables, chamber, monitor, sign and sticker and of each robot's first spot
 * and its journeys, hides none of them from the bench camera and is hidden by none
 * (tests/test_web_room_inbox.py).
 */
export const PAPERS_TRAY_ON_TABLE = { x: 6.75, z: 4.23, scale: 2.13, yaw: 0 };

/** Labs whose tray stands elsewhere (none at present: the corner is clear in all six). */
export const PAPERS_TRAY_LAB_PLACES = { free_space_tweezer: { x: 6.75, z: 4.36, scale: 2.13, yaw: 0, depth: 0.62 } };

/** The tray's place in `lab` (the common place unless the lab has its own). */
export function papersTrayPlace(lab) {
  return PAPERS_TRAY_LAB_PLACES[lab] || PAPERS_TRAY_ON_TABLE;
}

/**
 * Stands the PAPERS tray at `place` on the table, its feet on the table top (y = 0), turned by
 * `place.yaw` (or, for a place with `faces`, towards that point); its opaque parts cast shadows.
 */
export function placePapersTray(tray, place = PAPERS_TRAY_ON_TABLE) {
  tray.position.set(place.x, 0, place.z);
  const yaw = place.faces ? Math.atan2(place.faces[0] - place.x, place.faces[2] - place.z) : (place.yaw || 0);
  tray.rotation.set(0, yaw, 0);
  tray.scale.setScalar(place.scale);
  tray.traverse((o) => {
    if (!o.isMesh) return;
    const ms = Array.isArray(o.material) ? o.material : [o.material];
    o.castShadow = ms.every(m => !m.transparent);
    o.receiveShadow = true;
  });
  tray.updateMatrixWorld(true);
  return tray;
}

/** The Go to menu's view of the tray at `place`: from in front of it, a little above, towards the camera. */
export function papersTrayView(place = PAPERS_TRAY_ON_TABLE) {
  const yaw = place.faces ? Math.atan2(place.faces[0] - place.x, place.faces[2] - place.z) : (place.yaw || 0);
  const r = 5.6;
  return {
    pos: [+(place.x + r * Math.sin(yaw) - 0.5).toFixed(3), 2.6, +(place.z + r * Math.cos(yaw)).toFixed(3)],
    target: [place.x, 0.3, place.z],
  };
}

/** Underside of the optical table's top (the tables are 0.56 thick, their top at y = 0). */
export const TABLE_UNDERSIDE_Y = -0.56;

/**
 * Waypoints with tight corners: each corner of the polyline gets a point `r` before it and `r`
 * after it, so that a smoothPath (which rounds each corner from leg middle to leg middle) bends
 * there in a short radius rather than sweeping across long legs.
 */
function tightCorners(points, r = 0.25) {
  const v = points.map(p => new THREE.Vector3(...p));
  const out = [v[0]];
  for (let i = 1; i < v.length - 1; i++) {
    const a = v[i - 1], c = v[i], b = v[i + 1];
    const u1 = c.clone().sub(a), u2 = b.clone().sub(c);
    const ra = Math.min(r, u1.length() / 2.5), rb2 = Math.min(r, u2.length() / 2.5);
    out.push(c.clone().addScaledVector(u1.normalize(), -ra), c, c.clone().addScaledVector(u2.normalize(), rb2));
  }
  out.push(v[v.length - 1]);
  return out.map(p => p.toArray());
}

// Colours of each room material in Dark Mode and Light Mode. Light Mode is a studio-lit cleanroom
// (see LAB_THEMES), so painted surfaces go pale there while instruments and metal keep their
// own colours, which reads as the same room under different light.
const PALETTE = {
  rack:        { dark: 0x1a212d, light: 0x3a3f47, roughness: 0.55, metalness: 0.45 },
  rail:        { dark: 0x7c8595, light: 0x9aa1aa, roughness: 0.35, metalness: 0.85 },
  handle:      { dark: 0x9aa3b2, light: 0xb4bac2, roughness: 0.30, metalness: 0.90 },
  rubber:      { dark: 0x0b0e13, light: 0x1c1f24, roughness: 0.90, metalness: 0.00 },
  frame:       { dark: 0x5f6876, light: 0xa3a9b0, roughness: 0.40, metalness: 0.75 },
  door:        { dark: 0x243042, light: 0x8e9aa8, roughness: 0.60, metalness: 0.25 },
  doorFrame:   { dark: 0x313c4f, light: 0x6f7883, roughness: 0.50, metalness: 0.40 },
  glassDark:   { dark: 0x06080c, light: 0x23272d, roughness: 0.12, metalness: 0.20 },
  shelf:       { dark: 0x3a4456, light: 0xb9bec4, roughness: 0.55, metalness: 0.35 },
  boxWhite:    { dark: 0x8f959e, light: 0xf2f3f4, roughness: 0.70, metalness: 0.00 },
  anodised:    { dark: 0x101318, light: 0x1a1d22, roughness: 0.38, metalness: 0.60 },
  steel:       { dark: 0x8b939e, light: 0xb7bcc2, roughness: 0.32, metalness: 0.88 },
  tray:        { dark: 0x56606d, light: 0x8d949c, roughness: 0.45, metalness: 0.75 },
  cableBlack:  { dark: 0x0c0f14, light: 0x1d2025, roughness: 0.60, metalness: 0.00 },
  cableBlue:   { dark: 0x1e4f9c, light: 0x2f63c4, roughness: 0.55, metalness: 0.00 },
  cableYellow: { dark: 0xc9a227, light: 0xe8bb2a, roughness: 0.50, metalness: 0.00 },
  cableSteel:  { dark: 0x8b939e, light: 0xb7bcc2, roughness: 0.32, metalness: 0.88 },
  cylinder:    { dark: 0x1d2129, light: 0x2c3036, roughness: 0.45, metalness: 0.35 },
  brass:       { dark: 0xa8813a, light: 0xc39a4a, roughness: 0.30, metalness: 0.90 },
  pumpBody:    { dark: 0x2f3c52, light: 0x3d5a80, roughness: 0.45, metalness: 0.30 },
  tableSide:   { dark: 0x151a22, light: 0x2d3138, roughness: 0.55, metalness: 0.50 },
  ceiling:     { dark: 0x121a28, light: 0xdcdfe2, roughness: 0.90, metalness: 0.00 },
  ceilingGrid: { dark: 0x1c2535, light: 0xbfc3c8, roughness: 0.60, metalness: 0.40 },
  filterUnit:  { dark: 0x2a3446, light: 0xe8eaec, roughness: 0.50, metalness: 0.30 },
  valveRed:    { dark: 0xb91c1c, light: 0xdc2626, roughness: 0.40, metalness: 0.20 },
  // the same red for the under-table valve's handwheel, as its own material so that it is not merged
  // with the pump station's handwheels into one mesh that spans the table (and stands on the bench)
  valveRedLow: { dark: 0xb91c1c, light: 0xdc2626, roughness: 0.40, metalness: 0.20 },
  gaugeGlass:  { dark: 0x9fb4c8, light: 0xc8d6e2, roughness: 0.10, metalness: 0.10 },
  goggleLens:  { dark: 0xc2410c, light: 0xea580c, roughness: 0.15, metalness: 0.10 },
  goggleLens2: { dark: 0x15803d, light: 0x16a34a, roughness: 0.15, metalness: 0.10 },
};

// Self-lit surfaces: the ceiling panels light the room's look, not the scene (the lab's own lights
// and environment map do that), so they are emissive materials with no light attached.
const GLOW = {
  ceilingPanel: { colour: 0xe8f1ff, dark: 0.85, light: 1.15 },
};

const HAND = '600 22px "Marker Felt", "Segoe Print", "Bradley Hand", "Comic Sans MS", cursive';
const MONO = 'ui-monospace, Menlo, Consolas, monospace';
const SANS = 'Arial, Helvetica, sans-serif';

/** A canvas for a texture, or null where there is no DOM (node tests build the geometry only). */
function makeCanvas(w, h) {
  if (typeof document === 'undefined' || !document.createElement) return null;
  const c = document.createElement('canvas');
  c.width = w;
  c.height = h;
  return c.getContext ? c : null;
}

function canvasTexture(canvas, { repeat = null } = {}) {
  const tex = new THREE.CanvasTexture(canvas);
  tex.colorSpace = THREE.SRGBColorSpace;
  tex.anisotropy = 4;
  if (repeat) {
    tex.wrapS = THREE.RepeatWrapping;
    tex.wrapT = THREE.RepeatWrapping;
    tex.repeat.set(repeat[0], repeat[1]);
  }
  return tex;
}

// ---------------------------------------------------------------------------------------------
// Canvas drawings (all small: the largest is 512 x 256)

// Layout of the instruments in the rack, in pixels of its 192 x 704 front-panel canvas, top down.
const RACK_PX = { w: 192, h: 704 };
const RACK_UNITS = [
  { name: 'oscilloscope', top: 12, bottom: 172 },
  { name: 'function generator', top: 178, bottom: 252 },
  { name: 'lock-in amplifier', top: 258, bottom: 356 },
  { name: 'BNC patch panel', top: 362, bottom: 394 },
  { name: 'power supply', top: 400, bottom: 468 },
  { name: 'piezo driver', top: 474, bottom: 542 },
  { name: 'vent', top: 548, bottom: 598 },
  { name: 'control computer', top: 604, bottom: 696 },
];
// Indicator LEDs on the rack, [x px, y px, colour], drawn as small glowing beads in front of it.
const RACK_LEDS = [
  [176, 160, 0x22c55e], [176, 240, 0x22c55e], [160, 240, 0x38bdf8], [176, 344, 0x22c55e],
  [160, 344, 0xf59e0b], [176, 456, 0x22c55e], [176, 530, 0xf59e0b], [176, 620, 0x22c55e],
  [176, 640, 0x38bdf8], [20, 684, 0x22c55e],
];

function drawRackFront(ctx, glow) {
  const { w, h } = RACK_PX;
  // `glow` draws only what is lit (screens, displays), for the emissive map; the rest stays black
  ctx.fillStyle = glow ? '#000' : '#0c0f14';
  ctx.fillRect(0, 0, w, h);
  const panel = (u, colour) => {
    if (glow) return;
    ctx.fillStyle = colour;
    ctx.fillRect(4, u.top, w - 8, u.bottom - u.top);
    ctx.strokeStyle = 'rgba(255,255,255,0.10)';
    ctx.lineWidth = 1;
    ctx.strokeRect(4.5, u.top + 0.5, w - 9, u.bottom - u.top - 1);
  };
  const knob = (x, y, r, colour = '#9aa3b2') => {
    if (glow) return;
    ctx.fillStyle = '#0b0d11';
    ctx.beginPath(); ctx.arc(x, y, r + 1.5, 0, 2 * Math.PI); ctx.fill();
    ctx.fillStyle = colour;
    ctx.beginPath(); ctx.arc(x, y, r, 0, 2 * Math.PI); ctx.fill();
  };
  const bnc = (x, y) => {
    if (glow) return;
    ctx.fillStyle = '#c8ccd2';
    ctx.beginPath(); ctx.arc(x, y, 4, 0, 2 * Math.PI); ctx.fill();
    ctx.fillStyle = '#1b1e23';
    ctx.beginPath(); ctx.arc(x, y, 1.6, 0, 2 * Math.PI); ctx.fill();
  };
  const display = (x, y, dw, dh, text, colour, size = 13) => {
    ctx.fillStyle = glow ? '#000' : '#05070a';
    ctx.fillRect(x, y, dw, dh);
    ctx.fillStyle = colour;
    ctx.font = `700 ${size}px ${MONO}`;
    ctx.textAlign = 'left';
    ctx.textBaseline = 'middle';
    ctx.fillText(text, x + 4, y + dh / 2 + 1);
  };
  const [osc, fgen, lockin, patch, psu1, psu2, vent, pc] = RACK_UNITS;

  // Oscilloscope: graticule screen with a ring-down and its drive tone, knobs to the right
  panel(osc, '#2a3038');
  const sx = 12, sy = osc.top + 10, sw = 118, sh = 92;
  ctx.fillStyle = glow ? '#06121c' : '#071019';
  ctx.fillRect(sx, sy, sw, sh);
  ctx.strokeStyle = glow ? 'rgba(120,160,200,0.35)' : 'rgba(120,160,200,0.25)';
  ctx.lineWidth = 1;
  for (let i = 1; i < 10; i++) { ctx.beginPath(); ctx.moveTo(sx + (i * sw) / 10, sy); ctx.lineTo(sx + (i * sw) / 10, sy + sh); ctx.stroke(); }
  for (let j = 1; j < 8; j++) { ctx.beginPath(); ctx.moveTo(sx, sy + (j * sh) / 8); ctx.lineTo(sx + sw, sy + (j * sh) / 8); ctx.stroke(); }
  const trace = (colour, f) => {
    ctx.strokeStyle = colour;
    ctx.lineWidth = 1.6;
    ctx.beginPath();
    for (let i = 0; i <= sw; i++) {
      const y = sy + sh / 2 - f(i / sw) * (sh * 0.4);
      if (i === 0) ctx.moveTo(sx + i, y); else ctx.lineTo(sx + i, y);
    }
    ctx.stroke();
  };
  trace('#facc15', t => Math.exp(-3.2 * t) * Math.sin(2 * Math.PI * 9 * t));
  trace('#22d3ee', t => 0.35 * Math.sin(2 * Math.PI * 9 * t + 0.6) - 0.45);
  for (let i = 0; i < 3; i++) for (let j = 0; j < 2; j++) knob(148 + j * 20, osc.top + 26 + i * 26, 6);
  for (let i = 0; i < 4; i++) bnc(20 + i * 30, osc.bottom - 30 + 22);
  if (!glow) {
    ctx.fillStyle = '#c7ced8'; ctx.font = `600 9px ${SANS}`; ctx.textAlign = 'left';
    ctx.fillText('DIGITAL OSCILLOSCOPE  4 GS/s', 12, osc.top + 116);
  }

  // Function generator: frequency readout, keypad, outputs
  panel(fgen, '#c9cdd2');
  display(10, fgen.top + 10, 104, 24, '1.000 000 MHz', '#7dd3fc', 12);
  if (!glow) {
    ctx.fillStyle = '#3f4650';
    for (let i = 0; i < 4; i++) for (let j = 0; j < 3; j++) ctx.fillRect(122 + j * 13, fgen.top + 8 + i * 15, 10, 11);
    ctx.fillStyle = '#4b5563'; ctx.font = `700 9px ${SANS}`; ctx.textAlign = 'left';
    ctx.fillText('FUNCTION / ARB GENERATOR', 10, fgen.top + 50);
  }
  knob(92, fgen.top + 58, 8, '#6b7280');
  bnc(20, fgen.top + 64); bnc(44, fgen.top + 64);

  // Lock-in amplifier: R and theta displays
  panel(lockin, '#1f252d');
  display(10, lockin.top + 10, 80, 22, 'R 1.27mV', '#fb923c', 11);
  display(96, lockin.top + 10, 72, 22, 'θ 12.4°', '#fb923c', 11);
  for (let i = 0; i < 6; i++) knob(18 + i * 26, lockin.top + 54, 7);
  for (let i = 0; i < 5; i++) bnc(18 + i * 30, lockin.top + 82);
  if (!glow) {
    ctx.fillStyle = '#c7ced8'; ctx.font = `700 8px ${SANS}`; ctx.textAlign = 'left';
    ctx.fillText('LOCK-IN AMPLIFIER  DC-50 MHz', 96, lockin.top + 82);
  }

  // Patch panel of BNC feed-throughs
  panel(patch, '#14181e');
  for (let i = 0; i < 10; i++) bnc(16 + i * 17, patch.top + 16);

  // Two bench power supplies
  for (const [u, v, a] of [[psu1, '24.00V', '0.52A'], [psu2, '150.0V', '0.01A']]) {
    panel(u, '#d4d7db');
    display(10, u.top + 10, 66, 22, v, '#f87171', 12);
    display(80, u.top + 10, 58, 22, a, '#4ade80', 12);
    knob(30, u.top + 50, 8, '#374151'); knob(62, u.top + 50, 8, '#374151');
    bnc(110, u.top + 50); bnc(130, u.top + 50);
  }

  // Ventilation blank
  panel(vent, '#171b21');
  if (!glow) {
    ctx.fillStyle = '#07090c';
    for (let i = 0; i < 14; i++) ctx.fillRect(14 + i * 12, vent.top + 10, 6, vent.bottom - vent.top - 20);
  }

  // Control computer
  panel(pc, '#20262e');
  if (!glow) {
    ctx.fillStyle = '#0d1014';
    ctx.fillRect(12, pc.top + 14, 110, 18);
    ctx.fillRect(12, pc.top + 40, 110, 18);
    ctx.fillStyle = '#9aa3b2'; ctx.font = `600 9px ${SANS}`; ctx.textAlign = 'left';
    ctx.fillText('DAQ / CONTROL PC', 12, pc.top + 78);
  }
}

// --- Whiteboards: one for each lab, in marker on a 512 x 256 board ------------------------------

/** The labs, by the folder each is served from (also their keys in shared/references.js). */
export const LAB_KEYS = ['free_space_tweezer', 'coherent_scattering_cavity', 'paul_trap', 'magnetic_trap',
  'two_tone_entanglement', 'dark_focus_tweezer'];

/** The lab of the page this runs in (from its address, e.g. /paul_trap/), or '' outside a lab. */
export function labKeyFromLocation() {
  const path = (typeof location !== 'undefined' && location && location.pathname) || '';
  return path.split('/').find(part => LAB_KEYS.includes(part)) || '';
}

const BLUE = '#1d4ed8', RED = '#dc2626', INK = '#111827', GREEN = '#047857', ORANGE = '#c2410c';
const hand = (px) => HAND.replace('22px', `${px}px`);

/** The board itself: off-white, with faint ghosts of earlier, half-wiped work. */
function boardBase(ctx) {
  enableRichText(ctx);   // 'Ω_z' is written with a real subscript
  ctx.fillStyle = '#f7f8f8';
  ctx.fillRect(0, 0, 512, 256);
  ctx.strokeStyle = 'rgba(80,90,110,0.10)';
  ctx.lineWidth = 10;
  for (const [x, y, w] of [[300, 40, 150], [330, 222, 120], [60, 20, 90]]) {
    ctx.beginPath(); ctx.moveTo(x, y); ctx.bezierCurveTo(x + w / 3, y - 8, x + (2 * w) / 3, y + 8, x + w, y); ctx.stroke();
  }
  ctx.lineCap = 'round';
  ctx.lineJoin = 'round';
  ctx.textAlign = 'left';
  ctx.textBaseline = 'alphabetic';
}

function text(ctx, s, x, y, colour = INK, px = 20) {
  ctx.fillStyle = colour;
  ctx.font = hand(px);
  ctx.fillText(s, x, y);
}

function axes(ctx, ox, oy, w, h, colour = BLUE) {
  ctx.strokeStyle = colour;
  ctx.lineWidth = 2.6;
  ctx.beginPath(); ctx.moveTo(ox, oy - h); ctx.lineTo(ox, oy); ctx.lineTo(ox + w, oy); ctx.stroke();
  ctx.beginPath(); ctx.moveTo(ox + w - 7, oy - 4); ctx.lineTo(ox + w, oy); ctx.lineTo(ox + w - 7, oy + 4); ctx.stroke();
}

/** Marker curve of y = f(t), t in [0, 1], over the box (ox, oy) - (ox + w, oy - h), slightly shaky. */
function curve(ctx, f, ox, oy, w, h, colour, width = 2.8, dash = null) {
  ctx.strokeStyle = colour;
  ctx.lineWidth = width;
  ctx.setLineDash(dash || []);
  ctx.beginPath();
  for (let i = 0; i <= 120; i++) {
    const t = i / 120;
    const y = oy - h * f(t) - 0.6 * Math.sin(37 * t + w);
    if (i === 0) ctx.moveTo(ox + w * t, y); else ctx.lineTo(ox + w * t, y);
  }
  ctx.stroke();
  ctx.setLineDash([]);
}

function arrow(ctx, x0, y0, x1, y1, colour, width = 2.2) {
  ctx.strokeStyle = colour;
  ctx.lineWidth = width;
  ctx.beginPath(); ctx.moveTo(x0, y0); ctx.lineTo(x1, y1); ctx.stroke();
  const a = Math.atan2(y1 - y0, x1 - x0);
  ctx.beginPath();
  ctx.moveTo(x1 - 8 * Math.cos(a - 0.45), y1 - 8 * Math.sin(a - 0.45)); ctx.lineTo(x1, y1);
  ctx.lineTo(x1 - 8 * Math.cos(a + 0.45), y1 - 8 * Math.sin(a + 0.45));
  ctx.stroke();
}

function dot(ctx, x, y, r, colour = INK) {
  ctx.fillStyle = colour;
  ctx.beginPath(); ctx.arc(x, y, r, 0, 2 * Math.PI); ctx.fill();
}

const lorentz = (t, t0, g) => 1 / (1 + ((t - t0) / g) ** 2);

/** Generic board (outside a lab): a Lorentzian with its width, and the cavity cooling condition. */
function drawWhiteboardGeneric(ctx) {
  boardBase(ctx);
  const ox = 26, oy = 212, pw = 230, ph = 160;
  axes(ctx, ox, oy, pw + 8, ph + 6);
  curve(ctx, t => 0.03 + 0.9 * lorentz(t, 0.52, 0.06), ox, oy, pw, ph, BLUE);
  const x0 = ox + pw * 0.52, g = pw * 0.06, half = oy - ph * 0.48;
  arrow(ctx, x0, half, x0 + g, half, RED); arrow(ctx, x0, half, x0 - g, half, RED);
  text(ctx, 'γ', x0 + g + 6, half + 6, RED);
  text(ctx, 'Ω', ox + pw + 2, oy + 24, BLUE);
  text(ctx, 'Ω_z', x0 - 12, oy + 24, BLUE);
  ctx.save(); ctx.translate(ox - 8, oy - ph / 2 + 30); ctx.rotate(-Math.PI / 2); text(ctx, 'S_xx(Ω)', 0, 0, BLUE); ctx.restore();
  text(ctx, 'S_xx(Ω) ∝ γ / [(Ω_z² − Ω²)² + γ²Ω²]', 262, 52, INK, 16);
  text(ctx, 'Q = Ω_z / γ', 300, 92);
  text(ctx, 'cavity: Δ ≈ −Ω_z  → cooling', 268, 140, GREEN);
  ctx.strokeStyle = INK; ctx.lineWidth = 2.5;
  ctx.beginPath(); ctx.arc(300, 196, 22, -0.9, 0.9); ctx.stroke();
  ctx.beginPath(); ctx.arc(440, 196, 22, Math.PI - 0.9, Math.PI + 0.9); ctx.stroke();
  curve(ctx, t => 0.5 + 0.5 * Math.sin(2 * Math.PI * 2.3 * t), 324, 204, 92, 16, 'rgba(220,38,38,0.8)', 2);
  dot(ctx, 370, 196, 5);
}

/** Free-space tweezer: the harmonic well, the three motional peaks, feedback, and a directional force. */
function drawWhiteboardTweezer(ctx) {
  boardBase(ctx);
  // harmonic well with the particle at the bottom
  curve(ctx, t => 4 * (t - 0.5) ** 2, 22, 120, 110, 90, BLUE);
  dot(ctx, 77, 118, 6, RED);
  text(ctx, 'U = ½mΩ_x²x²', 18, 24, BLUE, 17);
  // the PSD: three Lorentzians, Ω_z (axial, lowest) < Ω_y < Ω_x
  const ox = 160, oy = 120, w = 190, h = 92;
  axes(ctx, ox, oy, w, h + 4);
  curve(ctx, t => 0.04 + 0.85 * lorentz(t, 0.16, 0.025) + 0.7 * lorentz(t, 0.66, 0.025) + 0.95 * lorentz(t, 0.8, 0.025), ox, oy, w - 6, h, BLUE);
  text(ctx, 'Ω_z', ox + 18, oy + 20, BLUE, 16); text(ctx, 'Ω_y', ox + 113, oy + 20, BLUE, 16); text(ctx, 'Ω_x', ox + 143, oy + 20, BLUE, 16);
  text(ctx, 'S_qq(Ω)', ox + 6, oy - h - 4, BLUE, 16);
  text(ctx, 'Ω_z < Ω_y < Ω_x', 372, 40, INK, 18);
  // feedback loop: detector -> filter -> electrodes -> particle
  ctx.strokeStyle = GREEN; ctx.lineWidth = 2.4;
  ctx.strokeRect(372, 66, 56, 26); ctx.strokeRect(446, 66, 56, 26);
  text(ctx, 'QPD', 380, 86, GREEN, 16); text(ctx, 'phase', 450, 86, GREEN, 15);
  arrow(ctx, 428, 79, 446, 79, GREEN);
  arrow(ctx, 474, 92, 474, 120, GREEN); arrow(ctx, 474, 120, 400, 120, GREEN); arrow(ctx, 400, 120, 400, 92, GREEN);
  text(ctx, 'feedback cooling', 398, 140, GREEN, 15);
  // directional force noise (Gosling 2024)
  arrow(ctx, 60, 214, 112, 178, RED);
  ctx.strokeStyle = INK; ctx.lineWidth = 2;
  ctx.beginPath(); ctx.moveTo(60, 214); ctx.lineTo(126, 214); ctx.stroke();
  ctx.beginPath(); ctx.arc(60, 214, 30, -0.6, 0); ctx.stroke();
  text(ctx, 'ψ', 96, 208, INK, 16); text(ctx, 'F', 116, 178, RED, 18);
  text(ctx, 'force along ψ:  S_{FxFy} = ½ S_FF sin 2ψ', 150, 200, INK, 17);
  text(ctx, '→ x–y cross-spectrum  (Gosling 2024)', 150, 232, RED, 16);
}

/** Cavity: tweezer array along the cavity axis, coherent scattering, and the comb of normal modes. */
function drawWhiteboardCavity(ctx) {
  boardBase(ctx);
  // cavity mirrors, standing wave and three tweezers from below
  ctx.strokeStyle = INK; ctx.lineWidth = 2.8;
  ctx.beginPath(); ctx.arc(14, 70, 40, -0.75, 0.75); ctx.stroke();
  ctx.beginPath(); ctx.arc(254, 70, 40, Math.PI - 0.75, Math.PI + 0.75); ctx.stroke();
  curve(ctx, t => 0.5 + 0.5 * Math.sin(2 * Math.PI * 4.5 * t), 54, 80, 160, 20, 'rgba(220,38,38,0.85)', 2.2);
  for (const x of [88, 134, 180]) {
    ctx.strokeStyle = 'rgba(220,38,38,0.55)'; ctx.lineWidth = 2;
    ctx.beginPath(); ctx.moveTo(x - 12, 136); ctx.lineTo(x, 70); ctx.lineTo(x + 12, 136); ctx.stroke();
    dot(ctx, x, 70, 5);
  }
  text(ctx, 'κ', 222, 34, INK, 20);
  text(ctx, 'tweezers scatter into the cavity', 20, 160, RED, 15);
  text(ctx, 'Δ = ω_L − ω_c', 290, 34);
  text(ctx, 'κ: cavity linewidth', 290, 62, INK, 17);
  text(ctx, 'Δ ≈ −Ω: cools the beads', 290, 90, GREEN, 17);
  // N beads -> N hybridised normal modes: a comb of peaks
  const ox = 292, oy = 222, w = 200, h = 82;
  axes(ctx, ox, oy, w, h);
  curve(ctx, t => 0.04 + 0.8 * lorentz(t, 0.25, 0.02) + 0.5 * lorentz(t, 0.42, 0.02) + 0.65 * lorentz(t, 0.58, 0.02) + 0.9 * lorentz(t, 0.8, 0.02), ox, oy, w - 6, h - 6, BLUE);
  text(ctx, 'N beads → N normal modes', 290, 128, BLUE, 17);
  text(ctx, 'Ω', ox + w - 6, oy + 20, BLUE, 16);
  text(ctx, 'hybridised', 30, 210, BLUE, 16);
  arrow(ctx, 120, 205, 286, 190, BLUE, 1.8);
}

/** Paul trap: the first stability region of a linear trap (x and y together) and the secular frequency. */
function drawWhiteboardPaul(ctx) {
  boardBase(ctx);
  // x is stable for a_0(q) < a < b_1(q), and y (a → −a) for −b_1(q) < a < −a_0(q); both together
  // fill the lens between ±min(b_1(q), −a_0(q)), whose tip is q_max ≈ 0.908 on a = 0
  const ox = 34, oy = 128, sx = 240, sy = 300;            // q in [0, 1.05], a in [-0.33, 0.33]
  const X = q => ox + sx * q, Y = a => oy - sy * a;
  const a0 = q => -q * q / 2 + 7 * q ** 4 / 128;
  const b1 = q => 1 - q - q * q / 8 + q ** 3 / 64 - q ** 4 / 1536;
  const top = q => Math.max(0, Math.min(b1(q), -a0(q)));
  ctx.fillStyle = 'rgba(29,78,216,0.18)';
  ctx.beginPath();
  for (let i = 0; i <= 80; i++) { const q = 0.908 * i / 80; if (i === 0) ctx.moveTo(X(q), Y(top(q))); else ctx.lineTo(X(q), Y(top(q))); }
  for (let i = 80; i >= 0; i--) { const q = 0.908 * i / 80; ctx.lineTo(X(q), Y(-top(q))); }
  ctx.closePath(); ctx.fill();
  ctx.strokeStyle = BLUE; ctx.lineWidth = 2.6;
  for (const sgn of [1, -1]) {
    ctx.beginPath();
    for (let i = 0; i <= 80; i++) { const q = 0.908 * i / 80; const yy = Y(sgn * top(q)); if (i === 0) ctx.moveTo(X(q), yy); else ctx.lineTo(X(q), yy); }
    ctx.stroke();
  }
  ctx.strokeStyle = INK; ctx.lineWidth = 2.2;
  ctx.beginPath(); ctx.moveTo(X(0), Y(0.33)); ctx.lineTo(X(0), Y(-0.33)); ctx.moveTo(X(0), Y(0)); ctx.lineTo(X(1.05), Y(0)); ctx.stroke();
  dot(ctx, X(0.908), Y(0), 5, RED);
  dot(ctx, X(0.3), Y(0), 4, GREEN);
  text(ctx, 'q_max ≈ 0.908', X(0.6), Y(0) + 76, RED, 17);
  arrow(ctx, X(0.82), Y(0) + 58, X(0.9), Y(0) + 8, RED, 1.8);
  text(ctx, 'q', X(1.05) + 4, Y(0) + 6, INK); text(ctx, 'a', X(0) - 20, Y(0.29), INK);
  text(ctx, 'x and y stable', X(0.44), Y(-0.035), BLUE, 14);
  text(ctx, 'b_1(q)', X(0.8), Y(0.17), BLUE, 15); text(ctx, '−a_0(q)', X(0.26), Y(0.15), BLUE, 15);
  // secular frequency for a = 0, q ≪ 1
  // as in paul_physics.js: κ is the trap's geometric efficiency (κ_geom), V the rf amplitude
  text(ctx, 'q = 2κQV / (mr_0²Ω_rf²)', 296, 44, INK, 18);
  text(ctx, 'a = 0,  q ≪ 1:', 300, 92, INK, 18);
  text(ctx, 'Ω ≈ (q / 2√2) Ω_rf', 316, 126, GREEN, 21);
  text(ctx, 'sidebands at Ω_rf ± Ω', 300, 176, ORANGE, 18);
  text(ctx, 'micromotion ∝ stray E', 300, 208, ORANGE, 17);
}

/** Magnetic trap: the diamagnetic energy, the field of the pole pieces, and the sagged well. */
function drawWhiteboardMagnetic(ctx) {
  boardBase(ctx);
  text(ctx, 'U = −χVB²/(2μ_0) + mgy', 18, 36, INK, 21);
  text(ctx, 'χ < 0: drawn to low |B|', 22, 66, GREEN, 17);
  // four pole pieces round the gap, and field lines
  ctx.strokeStyle = INK; ctx.lineWidth = 2.6;
  for (const [x, y, rot] of [[60, 110, 0.785], [150, 110, -0.785], [60, 200, -0.785], [150, 200, 0.785]]) {
    ctx.save(); ctx.translate(x, y); ctx.rotate(rot); ctx.strokeRect(-20, -14, 40, 28); ctx.restore();
  }
  text(ctx, 'N', 52, 117, RED, 16); text(ctx, 'S', 143, 117, BLUE, 16); text(ctx, 'S', 52, 207, BLUE, 16); text(ctx, 'N', 143, 207, RED, 16);
  ctx.strokeStyle = 'rgba(29,78,216,0.6)'; ctx.lineWidth = 1.8;
  for (const k of [0, 1]) {
    ctx.beginPath(); ctx.moveTo(78, 128 + k * 54); ctx.quadraticCurveTo(105, 155, 132, 128 + k * 54); ctx.stroke();
  }
  dot(ctx, 105, 166, 5, GREEN);
  arrow(ctx, 105, 170, 105, 196, INK, 1.8); text(ctx, 'g', 110, 196, INK, 15);
  text(ctx, 'pole-piece multipoles', 22, 246, INK, 15);
  // the well U(y): a parabola tilted by gravity, its minimum below the field zero
  const ox = 250, oy = 226, w = 230, h = 108;
  axes(ctx, ox, oy, w, h);
  const yeq = 0.38;
  curve(ctx, t => Math.min(1, 3.4 * (t - 0.5) ** 2 + 0.9 * (t - 0.5) + 0.25), ox, oy, w - 6, h - 8, BLUE);
  ctx.setLineDash([5, 5]); ctx.strokeStyle = RED; ctx.lineWidth = 1.8;
  ctx.beginPath(); ctx.moveTo(ox + (w - 6) * yeq, oy); ctx.lineTo(ox + (w - 6) * yeq, oy - h + 10); ctx.stroke();
  ctx.setLineDash([]);
  ctx.beginPath(); ctx.moveTo(ox + (w - 6) * 0.5, oy); ctx.lineTo(ox + (w - 6) * 0.5, oy - 12); ctx.strokeStyle = INK; ctx.stroke();
  text(ctx, 'y_eq', ox + (w - 6) * yeq - 30, oy + 22, RED, 17); text(ctx, 'B = 0', ox + (w - 6) * 0.5 - 4, oy + 22, INK, 15);
  text(ctx, 'y', ox + w - 4, oy + 20, BLUE); text(ctx, 'U(y)', ox + 6, oy - h - 4, BLUE, 17);
  text(ctx, 'gravity: y_eq below the zero', 252, 64, RED, 16);
  text(ctx, '→ Ω_x, Ω_y, Ω_z all distinct', 252, 90, BLUE, 16);
}

/** Two-tone: red and blue tones about the cavity, the Bogoliubov mode, and the entanglement. */
function drawWhiteboardTwoTone(ctx) {
  boardBase(ctx);
  const ox = 24, oy = 120, w = 250, h = 80;
  axes(ctx, ox, oy, w, h + 6, INK);
  curve(ctx, t => 0.04 + 0.9 * lorentz(t, 0.5, 0.07), ox, oy, w - 8, h, 'rgba(17,24,39,0.7)', 2.2);
  const xr = ox + (w - 8) * 0.24, xb = ox + (w - 8) * 0.76, xc = ox + (w - 8) * 0.5;
  arrow(ctx, xr, oy, xr, oy - h - 4, RED, 3); arrow(ctx, xb, oy, xb, oy - h - 4, BLUE, 3);
  text(ctx, 'ω_c − Ω_m', xr - 34, oy + 22, RED, 16); text(ctx, 'ω_c + Ω_m', xb - 30, oy + 22, BLUE, 16);
  text(ctx, 'ω_c', xc - 10, oy + 22, INK, 16);
  text(ctx, 'G₋', xr + 6, oy - h + 6, RED, 18); text(ctx, 'G₊', xb + 6, oy - h + 6, BLUE, 18);
  text(ctx, 'Ω_m = (Ω_x + Ω_y)/2', 300, 36, INK, 18);
  text(ctx, 'β = a cosh r + b† sinh r', 300, 70, BLUE, 17);
  text(ctx, 'tanh r = G₊ / G₋', 300, 104, BLUE, 19);
  text(ctx, 'β cooled → x, y two-mode squeezed', 24, 172, GREEN, 17);
  text(ctx, 'E_N = 2r', 40, 222, RED, 26);
  text(ctx, '(ideal, RWA)', 162, 222, INK, 16);
  text(ctx, 'PPT: entangled ⇔ ν₋ < 1', 300, 214, INK, 17);
  ctx.strokeStyle = RED; ctx.lineWidth = 2.2; ctx.strokeRect(30, 194, 116, 38);
}

/** Dark focus: the bottle beam's dark core, the repulsion of a low-index particle, the quartic well of a small sphere. */
function drawWhiteboardDarkFocus(ctx) {
  boardBase(ctx);
  // intensity across the focus: a ring with a dark core, I ∝ ρ⁴ near the axis
  const ox = 24, oy = 110, w = 200, h = 80;
  axes(ctx, ox, oy, w, h + 6, INK);
  const ring = t => { const r = (t - 0.5) * 4.4; return Math.min(1, 0.55 * r ** 4 * Math.exp(-r * r + 2) / 2.2); };
  curve(ctx, ring, ox, oy, w - 8, h, ORANGE);
  dot(ctx, ox + (w - 8) * 0.5, oy - 8, 6, BLUE);
  text(ctx, 'I(ρ)', ox + 6, oy - h - 2, ORANGE, 17); text(ctx, 'ρ', ox + w - 4, oy + 18, INK, 17);
  text(ctx, 'dark core', ox + (w - 8) * 0.5 - 38, oy + 22, BLUE, 15);
  text(ctx, 'Gauss + LG (p = 1), phase θ = π', 250, 30, INK, 17);
  text(ctx, 'n_p < n_m: pushed to the dark', 250, 62, GREEN, 18);
  text(ctx, 'R ≪ w₀:  V ∝ ρ⁴', 250, 96, BLUE, 20);
  // flat-topped position distribution against a Gaussian
  const px = 260, py = 226, pw = 220, ph = 80;
  axes(ctx, px, py, pw, ph + 4, INK);
  curve(ctx, t => Math.exp(-(((t - 0.5) * 3.2) ** 4)), px, py, pw - 8, ph, BLUE);
  curve(ctx, t => Math.exp(-(((t - 0.5) * 3.2) ** 2) * 1.25), px, py, pw - 8, ph, 'rgba(17,24,39,0.5)', 2, [6, 5]);
  text(ctx, 'P(x) ∝ exp(−V/k_BT): flat-topped', 24, 160, BLUE, 17);
  text(ctx, 'kurtosis < 3', 24, 196, RED, 20);
  text(ctx, 'Gaussian', 404, 156, 'rgba(17,24,39,0.6)', 14);
}

const WHITEBOARDS = {
  free_space_tweezer: drawWhiteboardTweezer,
  coherent_scattering_cavity: drawWhiteboardCavity,
  paul_trap: drawWhiteboardPaul,
  magnetic_trap: drawWhiteboardMagnetic,
  two_tone_entanglement: drawWhiteboardTwoTone,
  dark_focus_tweezer: drawWhiteboardDarkFocus,
};

/** Draws the whiteboard of `lab` (or the generic one) on a 512 x 256 context. */
export function drawWhiteboard(ctx, lab = '') {
  (WHITEBOARDS[lab] || drawWhiteboardGeneric)(ctx);
}

/** ISO 7010 W004-style laser warning triangle, centred at (cx, cy) with side s. */
function drawLaserTriangle(ctx, cx, cy, s) {
  const h = (s * Math.sqrt(3)) / 2;
  ctx.fillStyle = '#facc15';
  ctx.strokeStyle = '#111';
  ctx.lineWidth = s * 0.07;
  ctx.lineJoin = 'round';
  ctx.beginPath(); ctx.moveTo(cx, cy - (2 * h) / 3); ctx.lineTo(cx + s / 2, cy + h / 3); ctx.lineTo(cx - s / 2, cy + h / 3); ctx.closePath();
  ctx.fill(); ctx.stroke();
  // starburst with a beam leaving it to the left
  const r = s * 0.11, sy = cy + h * 0.06;
  ctx.fillStyle = '#111';
  ctx.beginPath(); ctx.arc(cx + s * 0.06, sy, r * 0.45, 0, 2 * Math.PI); ctx.fill();
  ctx.lineWidth = s * 0.025;
  for (let k = 0; k < 12; k++) {
    const a = (k * Math.PI) / 6, len = k % 2 ? r * 1.0 : r * 1.6;
    ctx.beginPath(); ctx.moveTo(cx + s * 0.06 + Math.cos(a) * r * 0.6, sy + Math.sin(a) * r * 0.6);
    ctx.lineTo(cx + s * 0.06 + Math.cos(a) * len, sy + Math.sin(a) * len); ctx.stroke();
  }
  ctx.lineWidth = s * 0.04;
  ctx.beginPath(); ctx.moveTo(cx + s * 0.06 - r * 0.6, sy); ctx.lineTo(cx - s * 0.3, sy); ctx.stroke();
}

function drawDoorSign(ctx) {
  const W = 256, H = 160;
  ctx.fillStyle = '#facc15';
  ctx.fillRect(0, 0, W, H);
  ctx.fillStyle = '#111';
  ctx.fillRect(6, 6, W - 12, H - 12);
  ctx.fillStyle = '#fde047';
  ctx.fillRect(10, 10, W - 20, H - 20);
  drawLaserTriangle(ctx, 56, 70, 76);
  ctx.fillStyle = '#111';
  ctx.textAlign = 'left';
  ctx.textBaseline = 'alphabetic';
  ctx.font = `800 21px ${SANS}`;
  ctx.fillText('LASER', 104, 48);
  ctx.fillText('CONTROLLED', 104, 72);
  ctx.fillText('AREA', 104, 96);
  ctx.font = `700 11px ${SANS}`;
  ctx.fillText('Authorised personnel only', 22, 126);
  ctx.fillText('Eye protection must be worn', 22, 142);
}

function drawLaserLamp(ctx, glow) {
  const W = 256, H = 96;
  ctx.fillStyle = glow ? '#000' : '#1a0507';
  ctx.fillRect(0, 0, W, H);
  if (!glow) {
    ctx.strokeStyle = '#3b0d12';
    ctx.lineWidth = 4;
    ctx.strokeRect(6, 6, W - 12, H - 12);
  }
  ctx.fillStyle = glow ? '#ff2a3a' : '#ff4655';
  ctx.font = `900 46px ${SANS}`;
  ctx.textAlign = 'center';
  ctx.textBaseline = 'middle';
  ctx.fillText('LASER ON', W / 2, H / 2 + 2);
}

function drawBreadboardHole(ctx) {
  ctx.fillStyle = '#20252d';
  ctx.fillRect(0, 0, 32, 32);
  ctx.fillStyle = '#07090c';
  ctx.beginPath(); ctx.arc(16, 16, 4.5, 0, 2 * Math.PI); ctx.fill();
}

// ---------------------------------------------------------------------------------------------
// Geometry collection: every solid part is transformed into room coordinates and binned by
// material; each bin becomes one merged mesh. Each named item keeps its triangle count and
// bounding box, for the tests and the report.

class RoomBuilder {
  constructor() {
    this.bins = new Map();
    this.items = [];
    this.extraMeshes = [];
    this.cableMarkers = [];
    this._m = new THREE.Matrix4();
    this._q = new THREE.Quaternion();
    this._e = new THREE.Euler();
  }

  item(name) {
    const rec = { name, triangles: 0, box: new THREE.Box3() };
    this.items.push(rec);
    this.current = rec;
    return rec;
  }

  _record(geo) {
    geo.computeBoundingBox();
    this.current.box.union(geo.boundingBox);
    const n = geo.index ? geo.index.count / 3 : geo.attributes.position.count / 3;
    this.current.triangles += n;
  }

  _place(geo, x, y, z, rot = [0, 0, 0]) {
    this._e.set(rot[0], rot[1], rot[2]);
    this._q.setFromEuler(this._e);
    this._m.compose(new THREE.Vector3(x, y, z), this._q, new THREE.Vector3(1, 1, 1));
    geo.applyMatrix4(this._m);
    return geo;
  }

  add(mat, geo, x = 0, y = 0, z = 0, rot) {
    // merged parts must share attributes: drop anything other than position, normal and uv
    const g = geo.index ? geo : geo;
    for (const key of Object.keys(g.attributes)) if (!['position', 'normal', 'uv'].includes(key)) g.deleteAttribute(key);
    if (!g.index) g.setIndex([...Array(g.attributes.position.count).keys()]);
    this._place(g, x, y, z, rot);
    this._record(g);
    if (!this.bins.has(mat)) this.bins.set(mat, []);
    this.bins.get(mat).push(g);
    return g;
  }

  box(mat, w, h, d, x, y, z, rot) { return this.add(mat, new THREE.BoxGeometry(w, h, d), x, y, z, rot); }

  cyl(mat, rTop, rBottom, h, seg, x, y, z, rot) {
    return this.add(mat, new THREE.CylinderGeometry(rTop, rBottom, h, seg), x, y, z, rot);
  }

  tube(mat, points, radius, segments = 20, radial = 5) {
    const curve = new THREE.CatmullRomCurve3(points.map(p => new THREE.Vector3(...p)));
    return this.add(mat, new THREE.TubeGeometry(curve, segments, radius, radial, false));
  }

  /**
   * A cable from port `from` to port `to` (see shared/cables.js): its tube and boots in `mat`, its
   * plugs in `plugMat`. An empty marker object carries its userData.cable, for the tests.
   */
  cable(mat, from, to, options = {}, plugMat = mat) {
    const { tube, sleeves, boots, meta } = cableGeometries(from, to, { radial: 5, maxTurn: 0.45, ...options });
    this.add(mat, tube);
    for (const g of sleeves) this.add(plugMat, g);
    for (const g of boots) this.add(mat, g);
    const marker = new THREE.Object3D();
    marker.name = `cable:${meta.from}->${meta.to}`;
    marker.userData.cable = meta;
    this.cableMarkers.push(marker);
    return meta;
  }

  /** A separate group of meshes (kept as it is, e.g. an interactive prop); counted towards the current item. */
  object(obj) {
    obj.updateMatrixWorld(true);
    obj.traverse((o) => {
      if (!o.isMesh) return;
      const g = o.geometry.clone();
      g.applyMatrix4(o.matrixWorld);
      this._record(g);
    });
    this.extraMeshes.push(obj);
    return obj;
  }

  /** A separate mesh (a textured face, or an instanced set); counted towards the current item. */
  mesh(obj) {
    obj.updateMatrixWorld(true);
    const g = obj.geometry.clone();
    if (obj.isInstancedMesh) {
      const m = new THREE.Matrix4();
      const per = g.index ? g.index.count / 3 : g.attributes.position.count / 3;
      g.computeBoundingBox();
      for (let i = 0; i < obj.count; i++) {
        obj.getMatrixAt(i, m);
        const b = g.boundingBox.clone().applyMatrix4(m);
        this.current.box.union(b);
      }
      this.current.triangles += per * obj.count;
    } else {
      g.applyMatrix4(obj.matrixWorld);
      this._record(g);
    }
    this.extraMeshes.push(obj);
    return obj;
  }
}

function texturedPlane(material, w, h, x, y, z, rotY = 0) {
  const m = new THREE.Mesh(new THREE.PlaneGeometry(w, h), material);
  m.position.set(x, y, z);
  m.rotation.y = rotY;
  return m;
}

// ---------------------------------------------------------------------------------------------

/**
 * Builds the furnished laboratory around the table. Returns a group with
 * `userData.applyTheme(mode)` (called by buildDarkroomBackdrop's own applyTheme) and
 * `userData.items`, a list of { name, triangles, box } for each piece of furniture.
 */
export function buildLabSurroundings({ lab = labKeyFromLocation() } = {}) {
  const F = ROOM_FLOOR_Y;
  const WZ = ROOM_BACK_WALL_Z;
  const group = new THREE.Group();
  group.name = 'lab-surroundings';
  const rb = new RoomBuilder();

  const mats = {};
  for (const [key, p] of Object.entries(PALETTE)) {
    mats[key] = new THREE.MeshStandardMaterial({ color: p.dark, roughness: p.roughness, metalness: p.metalness });
    mats[key].name = `room-${key}`;
  }
  const glowMats = {};
  for (const [key, p] of Object.entries(GLOW)) {
    glowMats[key] = new THREE.MeshStandardMaterial({ color: 0x000000, emissive: p.colour, emissiveIntensity: p.dark, roughness: 0.9, metalness: 0 });
    glowMats[key].name = `room-${key}`;
  }
  // Textured faces: [material, dark-mode tint, light-mode tint, dark emissive, light emissive]
  const faces = [];
  const faceMaterial = (canvas, { glowCanvas = null, emissive = 0xffffff, tint = [0x8d939b, 0xffffff], glow = [0, 0], roughness = 0.6, repeat = null } = {}) => {
    const mat = new THREE.MeshStandardMaterial({ color: tint[0], roughness, metalness: 0.0 });
    if (canvas) mat.map = canvasTexture(canvas, { repeat });
    if (glowCanvas) {
      mat.emissiveMap = canvasTexture(glowCanvas);
      mat.emissive = new THREE.Color(emissive);
      mat.emissiveIntensity = glow[0];
    }
    faces.push({ mat, tint, glow });
    return mat;
  };

  // --- Electronics rack (back wall, left of the whiteboard) ------------------------------------
  {
    rb.item('Electronics rack (oscilloscope, function generator, lock-in, supplies)');
    const cx = -7.3, w = 2.8, h = 9.0, d = 1.4;
    const cz = WZ + 0.15 + d / 2;
    const front = cz + d / 2;
    rb.box(mats.rack, w, h, d, cx, F + 0.25 + h / 2, cz);
    // castors, front rails and the handles of each instrument
    for (const sx of [-1, 1]) for (const sz of [-1, 1]) rb.cyl(mats.rubber, 0.12, 0.12, 0.12, 8, cx + sx * (w / 2 - 0.25), F + 0.12, cz + sz * (d / 2 - 0.25), [Math.PI / 2, 0, 0]);
    const inW = 2.3, inH = 8.4, top = F + 0.25 + h - 0.3;
    for (const sx of [-1, 1]) rb.box(mats.rail, 0.1, inH + 0.1, 0.06, cx + sx * (inW / 2 + 0.05), top - inH / 2, front + 0.02);
    for (const u of RACK_UNITS.slice(0, 6)) {
      const yc = top - ((u.top + u.bottom) / 2 / RACK_PX.h) * inH;
      const hh = ((u.bottom - u.top) / RACK_PX.h) * inH * 0.6;
      for (const sx of [-1, 1]) rb.box(mats.handle, 0.05, hh, 0.12, cx + sx * (inW / 2 - 0.06), yc, front + 0.07);
    }
    const face = makeCanvas(RACK_PX.w, RACK_PX.h);
    const glow = makeCanvas(RACK_PX.w, RACK_PX.h);
    if (face) drawRackFront(face.getContext('2d'), false);
    if (glow) drawRackFront(glow.getContext('2d'), true);
    const rackMat = faceMaterial(face, { glowCanvas: glow, tint: [0xb8bec6, 0xffffff], glow: [1.0, 0.85], roughness: 0.45 });
    rb.mesh(texturedPlane(rackMat, inW, inH, cx, top - inH / 2, front + 0.005));
    // the indicator LEDs, as one instanced set of beads that bloom in Dark Mode
    const ledMat = new THREE.MeshBasicMaterial({ color: 0xffffff, toneMapped: false });
    ledMat.name = 'room-leds';
    const leds = new THREE.InstancedMesh(new THREE.SphereGeometry(0.045, 6, 4), ledMat, RACK_LEDS.length);
    const m = new THREE.Matrix4();
    RACK_LEDS.forEach(([px, py, col], i) => {
      m.makeTranslation(cx - inW / 2 + (px / RACK_PX.w) * inW, top - (py / RACK_PX.h) * inH, front + 0.03);
      leds.setMatrixAt(i, m);
      leds.setColorAt(i, new THREE.Color(col).multiplyScalar(1.6));
    });
    leds.userData.colours = RACK_LEDS.map(l => l[2]);
    group.userData.leds = leds;
    rb.mesh(leds);
  }

  // --- Whiteboard with a Lorentzian, and a shelf of optics above it ----------------------------
  {
    rb.item(`Whiteboard (${lab ? lab.replace(/_/g, ' ') : 'Lorentzian PSD, cavity cooling'} notes)`);
    const cx = -3.3, cy = 3.45, w = 4.4, h = 2.3, z = WZ + 0.06;
    rb.box(mats.frame, w + 0.16, 0.08, 0.1, cx, cy + h / 2 + 0.04, z);
    rb.box(mats.frame, w + 0.16, 0.08, 0.1, cx, cy - h / 2 - 0.04, z);
    for (const sx of [-1, 1]) rb.box(mats.frame, 0.08, h, 0.1, cx + sx * (w / 2 + 0.04), cy, z);
    rb.box(mats.frame, w * 0.7, 0.06, 0.22, cx, cy - h / 2 - 0.1, z + 0.08);     // pen tray
    rb.box(mats.cableBlue, 0.3, 0.05, 0.05, cx - 0.6, cy - h / 2 - 0.05, z + 0.12);  // markers
    rb.box(mats.anodised, 0.3, 0.05, 0.05, cx - 0.15, cy - h / 2 - 0.05, z + 0.12);
    // the board's picture is the lab's canvas in shared/whiteboard_draw.js, which visitors draw on;
    // it is kept for the rest of the visit, so a rebuilt room shows what was drawn
    const board = whiteboardFor(lab, (ctx) => drawWhiteboard(ctx, lab));
    const boardMat = faceMaterial(null, { tint: [0xa2a8b0, 0xffffff], roughness: 0.25 });
    if (board) boardMat.map = board.texture;
    const boardMesh = texturedPlane(boardMat, w, h, cx, cy, z + 0.051);
    boardMesh.name = 'whiteboard:face';
    rb.mesh(boardMesh);
    // the hover highlight: an outline round the frame, shown by the DiegeticController
    const outline = new THREE.LineSegments(
      new THREE.EdgesGeometry(new THREE.BoxGeometry(w + 0.34, h + 0.34, 0.02)),
      new THREE.LineBasicMaterial({ color: 0x38bdf8, toneMapped: false }),
    );
    outline.name = 'whiteboard:highlight';
    outline.position.set(cx, cy, z + 0.08);
    outline.visible = false;
    group.add(outline);
    group.userData.whiteboard = { mesh: boardMesh, board, outline, lab, session: null, connected: false };
    registerPlace({ ...WHITEBOARD_PLACE, run: () => openWhiteboard(group) });

    rb.item('Trophy shelf: the podium of the lab\'s missions, a trophy for each one done');
    const sy = 5.3, sw = 4.6, sd = 0.75, sz = WZ + 0.05 + sd / 2;
    rb.box(mats.shelf, sw, 0.08, sd, cx, sy, sz);
    for (const sx of [-1, 1]) rb.box(mats.shelf, 0.06, 0.45, 0.6, cx + sx * (sw / 2 - 0.3), sy - 0.26, WZ + 0.35);
    // the podium stands on the shelf (shared/trophy_podium.js); a click on it opens the Missions,
    // and the Go to menu flies to it
    const podium = createTrophyPodium(lab, { slots: 3 });
    podium.position.set(cx, sy + 0.04, sz);
    group.add(podium);
    group.userData.trophyPodium = podium;
    registerPlace({ ...TROPHY_PLACE, run: () => openTrophyPodium(group), view: trophyPodiumView(podium) });

    // the PAPERS tray: on the optical table, not in the room's group, since it is a prop of the
    // bench (buildDarkroomBackdrop adds it to the bench's group); the Go to menu flies to it
    const trayPlace = papersTrayPlace(lab);
    // (the tray is shallower where a deeper one would hide part of the experiment from the bench)
    const inbox = createPaperInbox(lab, { depth: trayPlace.depth });
    placePapersTray(inbox, trayPlace);
    group.userData.paperInbox = inbox;
    registerPlace({ id: 'papers', label: 'Papers tray', order: 40, run: () => openPapers(), view: papersTrayView(trayPlace) });
  }

  // --- Door of the laser controlled area, its lamp and goggles ---------------------------------
  {
    rb.item('Door with "Laser controlled area" sign');
    const cx = -13.3, w = 3.9, h = 9.6, z = WZ;
    const cy = F + h / 2;
    rb.box(mats.door, w, h, 0.12, cx, cy, z + 0.06);
    rb.box(mats.doorFrame, 0.22, h + 0.22, 0.28, cx - w / 2 - 0.11, cy + 0.11, z + 0.14);
    rb.box(mats.doorFrame, 0.22, h + 0.22, 0.28, cx + w / 2 + 0.11, cy + 0.11, z + 0.14);
    rb.box(mats.doorFrame, w + 0.44, 0.22, 0.28, cx, F + h + 0.11, z + 0.14);
    rb.box(mats.steel, 0.12, 0.12, 0.2, cx + w / 2 - 0.45, F + 4.5, z + 0.2);          // lever handle
    rb.box(mats.steel, 0.7, 0.09, 0.09, cx + w / 2 - 0.75, F + 4.5, z + 0.32);
    rb.box(mats.steel, w - 0.3, 0.9, 0.02, cx, F + 0.55, z + 0.13);                     // kick plate
    rb.box(mats.glassDark, 0.8, 2.2, 0.02, cx, F + 7.4, z + 0.13);                      // blacked-out vision panel
    rb.box(mats.doorFrame, 0.9, 2.3, 0.01, cx, F + 7.4, z + 0.125);
    rb.box(mats.steel, 1.2, 0.18, 0.25, cx - w / 2 + 0.8, F + h - 0.25, z + 0.2);      // door closer
    const sign = makeCanvas(256, 160);
    if (sign) drawDoorSign(sign.getContext('2d'));
    const signMat = faceMaterial(sign, { tint: [0x9aa0a8, 0xffffff], roughness: 0.4 });
    rb.mesh(texturedPlane(signMat, 1.9, 1.19, cx, F + 5.3, z + 0.125));

    // the timetable taped to the door (shared/ga_timetable.js): the ten geometric-algebra scenes as
    // a morning of seminars, this lab's ones highlighted; a click flies here and opens it to read
    rb.item('Timetable of the geometric-algebra seminars, taped to the door');
    const sheet = makeCanvas(TIMETABLE_PX.w, TIMETABLE_PX.h);
    if (sheet) drawTimetable(sheet.getContext('2d'), lab);
    const sheetMat = faceMaterial(sheet, { tint: [0xb4b9c0, 0xffffff], roughness: 0.75 });
    const tw = 1.5, th = 2.0, tx = cx - 0.4, ty = F + 3.15;
    const sheetMesh = texturedPlane(sheetMat, tw, th, tx, ty, z + 0.128);
    sheetMesh.rotation.z = -0.035;
    sheetMesh.name = 'timetable:sheet';
    rb.mesh(sheetMesh);
    const sheetOutline = new THREE.LineSegments(
      new THREE.EdgesGeometry(new THREE.BoxGeometry(tw + 0.16, th + 0.16, 0.02)),
      new THREE.LineBasicMaterial({ color: 0x38bdf8, toneMapped: false }),
    );
    sheetOutline.name = 'timetable:highlight';
    sheetOutline.position.set(tx, ty, z + 0.15);
    sheetOutline.rotation.z = -0.035;
    sheetOutline.visible = false;
    group.add(sheetOutline);
    group.userData.timetable = { mesh: sheetMesh, outline: sheetOutline, lab, connected: false,
      view: { pos: [+(tx + 0.5).toFixed(3), +(ty + 0.3).toFixed(3), +(z + 4.4).toFixed(3)], target: [tx, ty, z] } };
    registerPlace({ ...TIMETABLE_PLACE, run: () => openDoorTimetable(group), view: group.userData.timetable.view });

    rb.item('"LASER ON" warning lamp');
    const lx = -10.3, ly = 4.75, lz = WZ + 0.2;
    rb.box(mats.rack, 1.5, 0.62, 0.3, lx, ly, lz);
    // its supply: a conduit up the wall from the top of the lamp into a junction box under the tray
    rb.box(mats.rack, 0.3, 0.3, 0.14, lx, 6.1, WZ + 0.07);
    const lampConduit = addPort(group, 'laser-lamp:conduit', [lx, ly + 0.31, WZ + 0.08], [0, 1, 0], { kind: 'gland' });
    const junction = addPort(group, 'wall:junction-box', [lx, 5.95, WZ + 0.08], [0, -1, 0], { kind: 'gland' });
    rb.cable(mats.cableBlack, lampConduit, junction, { radius: 0.05, clipped: true });
    const lamp = makeCanvas(256, 96);
    const lampGlow = makeCanvas(256, 96);
    if (lamp) drawLaserLamp(lamp.getContext('2d'), false);
    if (lampGlow) drawLaserLamp(lampGlow.getContext('2d'), true);
    const lampMat = faceMaterial(lamp, { glowCanvas: lampGlow, tint: [0xffffff, 0xffffff], glow: [2.2, 1.3], roughness: 0.2 });
    group.userData.laserLamp = lampMat;
    rb.mesh(texturedPlane(lampMat, 1.36, 0.51, lx, ly, lz + 0.151));

    rb.item('Laser safety goggles on a hook rail');
    const gy = 2.4;
    rb.box(mats.frame, 1.4, 0.1, 0.08, lx, gy + 0.35, WZ + 0.04);
    for (const [dx, lens] of [[-0.35, mats.goggleLens], [0.35, mats.goggleLens2]]) {
      rb.cyl(mats.steel, 0.025, 0.025, 0.18, 5, lx + dx, gy + 0.33, WZ + 0.13, [Math.PI / 2, 0, 0]);
      rb.box(mats.cableBlack, 0.06, 0.34, 0.02, lx + dx, gy + 0.16, WZ + 0.2);       // strap
      rb.box(lens, 0.56, 0.22, 0.12, lx + dx, gy - 0.08, WZ + 0.2);                  // visor
      rb.box(mats.cableBlack, 0.6, 0.05, 0.14, lx + dx, gy + 0.04, WZ + 0.2);        // brow
    }
  }

  // --- Cable tray along the back wall. Its cables come out of the wall through glands just past the
  //     ends of the tray and lie on its rungs, each in its own lane; three drop out of it, between
  //     the rungs, into the top of the rack, and one runs down the wall to the vacuum cart -------
  const trayY = 6.4, trayZ = WZ + 0.45, trayX0 = -16, trayX1 = 18;
  const rungTop = trayY - 0.09 + 0.02;
  const onRungs = (r) => rungTop + r + 0.003;
  const gland = (name, x, y, r) => {
    rb.cyl(mats.tray, r + 0.04, r + 0.04, 0.06, 6, x, y, WZ + 0.03, [Math.PI / 2, 0, 0]);
    return addPort(group, name, [x, y, WZ + 0.06], [0, 0, 1], { kind: 'gland' });
  };
  // [left gland, lane (z), radius, material]; glands further from the end of the tray serve lanes
  // further from the wall, so that no two cables cross on their way to the wall
  const lanes = {
    yellowRack: { z: WZ + 0.24, r: 0.03, mat: mats.cableYellow, left: 1 },
    black:      { z: WZ + 0.36, r: 0.05, mat: mats.cableBlack, left: 2, right: 1 },
    blackDrop:  { z: WZ + 0.465, r: 0.045, mat: mats.cableBlack, left: 3, right: 2 },
    blue:       { z: WZ + 0.56, r: 0.04, mat: mats.cableBlue, left: 4, right: 3 },
    blueRack:   { z: WZ + 0.65, r: 0.035, mat: mats.cableBlue, left: 5 },
  };
  const leftGlandX = (k) => trayX0 - 0.05 - 0.2 * k;
  const rightGlandX = (k) => trayX1 + 0.05 + 0.2 * k;
  // waypoints out of a gland at `gx` into `lane` (round a tight corner) and along the tray to `xEnd`
  const intoTray = (gx, lane, xEnd) => {
    const y = onRungs(lane.r), s = Math.sign(xEnd - gx);
    return [[gx, y, lane.z - 0.07], [gx, y, lane.z], [gx + 0.07 * s, y, lane.z], [xEnd, y, lane.z]];
  };
  {
    rb.item('Cable tray with cables');
    const y = trayY, z = trayZ, x0 = trayX0, x1 = trayX1;
    for (const dz of [-0.28, 0.28]) rb.box(mats.tray, x1 - x0, 0.22, 0.04, (x0 + x1) / 2, y, z + dz);
    const rungs = new THREE.InstancedMesh(new THREE.BoxGeometry(0.06, 0.04, 0.56), mats.tray, Math.floor((x1 - x0) / 1.0));
    const m = new THREE.Matrix4();
    for (let i = 0; i < rungs.count; i++) { m.makeTranslation(x0 + 0.5 + i, y - 0.09, z); rungs.setMatrixAt(i, m); }
    rb.mesh(rungs);
    for (let i = 0; i < 6; i++) rb.box(mats.tray, 0.05, 0.5, 0.05, x0 + 2 + i * 6.2, y + 0.3, WZ + 0.05);   // hangers

    // two cables along the whole tray, wall to wall
    const names = { black: 1, blue: 2 };
    for (const key of ['black', 'blue']) {
      const lane = lanes[key];
      const gl = leftGlandX(lane.left), gr = rightGlandX(lane.right);
      const a = gland(`wall:gland-left-${names[key]}`, gl, onRungs(lane.r), lane.r);
      const b = gland(`wall:gland-right-${names[key]}`, gr, onRungs(lane.r), lane.r);
      rb.cable(lane.mat, a, b, {
        radius: lane.r, clipped: true,
        via: [...intoTray(gl, lane, x0 + 0.05), ...intoTray(gr, lane, x1 - 0.05).reverse()],
      });
    }

    // three cables from the left glands, out between the rungs into a brush strip on top of the rack
    const rackTop = F + 0.25 + 9.0;
    rb.box(mats.rubber, 0.9, 0.03, 0.62, -7.0, rackTop + 0.015, WZ + 0.45);
    [['blackDrop', -7.0, 1], ['blueRack', -7.2, 2], ['yellowRack', -6.8, 3]].forEach(([key, dx, k]) => {
      const lane = lanes[key];
      const gl = leftGlandX(lane.left);
      const yl = onRungs(lane.r);
      const a = gland(`wall:gland-left-${k + 2}`, gl, yl, lane.r);
      const b = addPort(group, `rack:entry-${k}`, [dx, rackTop + 0.03, lane.z], [0, 1, 0], { kind: 'gland' });
      rb.cable(lane.mat, a, b, {
        radius: lane.r, clipped: true,
        via: [...intoTray(gl, lane, x0 + 0.05), [dx - 0.3, yl, lane.z], [dx, yl, lane.z], [dx, yl - 0.3, lane.z], [dx, rackTop + 0.45, lane.z]],
      });
    });
  }

  let turboInlet = null;
  let crossMain = null;
  // --- Vacuum cart (turbo pump, backing pump) and a gas cylinder by the wall ------------------
  {
    rb.item('Turbo pump cart (turbo, backing pump, bellows)');
    const cx = 11.8, cz = WZ + 2.4, w = 2.4, d = 1.6;
    for (const yy of [F + 0.55, F + 3.1]) rb.box(mats.steel, w, 0.08, d, cx, yy, cz);
    for (const sx of [-1, 1]) for (const sz of [-1, 1]) {
      rb.box(mats.steel, 0.07, 2.75, 0.07, cx + sx * (w / 2 - 0.05), F + 1.75, cz + sz * (d / 2 - 0.05));
      rb.cyl(mats.rubber, 0.16, 0.16, 0.1, 8, cx + sx * (w / 2 - 0.2), F + 0.16, cz + sz * (d / 2 - 0.2), [Math.PI / 2, 0, 0]);
    }
    rb.box(mats.steel, 0.07, 0.07, d, cx - w / 2 - 0.25, F + 3.6, cz);                  // push handle
    for (const sz of [-1, 1]) rb.box(mats.steel, 0.3, 0.07, 0.07, cx - w / 2 - 0.1, F + 3.6, cz + sz * (d / 2 - 0.05));
    rb.box(mats.pumpBody, 1.5, 1.0, 1.0, cx + 0.2, F + 1.1, cz);                       // backing (scroll) pump
    rb.box(mats.boxWhite, 0.9, 0.3, 0.02, cx + 0.2, F + 1.2, cz + 0.51);
    rb.cyl(mats.steel, 0.42, 0.42, 1.15, 16, cx + 0.3, F + 3.72, cz);                 // turbo pump
    rb.cyl(mats.steel, 0.58, 0.58, 0.1, 16, cx + 0.3, F + 4.32, cz);                   // ISO-K inlet flange
    rb.cyl(mats.anodised, 0.44, 0.44, 0.16, 16, cx + 0.3, F + 3.24, cz);
    rb.box(mats.anodised, 0.6, 0.5, 0.5, cx - 0.65, F + 3.4, cz);                       // turbo controller
    // the foreline: a flexible bellows from the side of the turbo pump, round the outside of the
    // shelves, into the side of the backing pump
    rb.cyl(mats.steel, 0.12, 0.12, 0.08, 12, cx + 0.3 + 0.46, F + 3.32, cz, [0, 0, Math.PI / 2]);
    rb.cyl(mats.steel, 0.12, 0.12, 0.08, 12, cx + 0.95 + 0.04, F + 1.3, cz, [0, 0, Math.PI / 2]);
    const foreline = addPort(group, 'turbo:foreline', [cx + 0.3 + 0.5, F + 3.32, cz], [1, 0, 0], { kind: 'flange' });
    const pumpInlet = addPort(group, 'backing-pump:inlet', [cx + 0.95 + 0.08, F + 1.3, cz], [1, 0, 0], { kind: 'flange' });
    rb.cable(mats.cableSteel, foreline, pumpInlet, {
      radius: 0.09, radial: 6, rigid: true,
      via: [[cx + 1.45, F + 3.32, cz], [cx + 1.45, F + 2.9, cz], [cx + 1.45, F + 1.7, cz], [cx + 1.45, F + 1.3, cz]],
    }, mats.steel);
    // the backing pump's mains lead, on a socket on its back
    rb.box(mats.anodised, 0.3, 0.22, 0.04, cx + 0.2, F + 0.85, cz - 0.52);
    const pumpPower = addPort(group, 'backing-pump:power', [cx + 0.2, F + 0.85, cz - 0.54], [0, 0, -1], { kind: 'power' });
    // on the turbo pump's inlet, a gate valve (pneumatic actuator to the front), and above it a
    // six-way cross: an ion gauge on top, a Pirani gauge and a dial gauge to the front, the line to
    // the test chamber to the right and, through a right-angle valve, the line to the bench on the left
    rb.item('Pump station manifold (gate valve, cross, ion and Pirani gauges, valves, gauge controller)');
    const tx = cx + 0.3, top = F + 4.37;
    rb.box(mats.steel, 0.66, 0.24, 0.66, tx, top + 0.12, cz);                            // gate valve
    rb.box(mats.steel, 0.24, 0.18, 0.28, tx, top + 0.12, cz + 0.46);                     // its bonnet
    rb.cyl(mats.anodised, 0.09, 0.09, 0.36, 12, tx, top + 0.12, cz + 0.78, [Math.PI / 2, 0, 0]);   // actuator
    rb.cyl(mats.valveRed, 0.05, 0.05, 0.06, 8, tx, top + 0.12, cz + 0.99, [Math.PI / 2, 0, 0]);
    const yc = top + 0.6;                                                                  // centre of the cross
    rb.cyl(mats.steel, 0.15, 0.15, 0.72, 10, tx, yc, cz);                                  // vertical tube
    for (const yy of [top + 0.26, top + 0.94]) rb.cyl(mats.steel, 0.22, 0.22, 0.04, 10, tx, yy, cz);
    rb.cyl(mats.steel, 0.15, 0.15, 1.04, 10, tx, yc, cz, [0, 0, Math.PI / 2]);             // left-right tube
    // the ion gauge: a glass envelope on the top flange, with its cap
    rb.cyl(mats.gaugeGlass, 0.09, 0.09, 0.34, 12, tx, top + 1.13, cz);
    rb.cyl(mats.anodised, 0.1, 0.1, 0.08, 12, tx, top + 1.34, cz);
    // the front arm: a Pirani gauge head and a dial gauge looking at the bench
    rb.cyl(mats.steel, 0.09, 0.09, 0.34, 12, tx, yc, cz + 0.3, [Math.PI / 2, 0, 0]);
    rb.cyl(mats.steel, 0.16, 0.16, 0.06, 10, tx, yc, cz + 0.49, [Math.PI / 2, 0, 0]);       // dial gauge
    rb.cyl(mats.boxWhite, 0.135, 0.135, 0.01, 10, tx, yc, cz + 0.525, [Math.PI / 2, 0, 0]);
    rb.box(mats.valveRed, 0.016, 0.11, 0.008, tx + 0.02, yc + 0.035, cz + 0.532, [0, 0, -0.6]);
    rb.cyl(mats.steel, 0.06, 0.06, 0.26, 10, tx + 0.2, yc + 0.17, cz + 0.12, [0, 0, -0.9]);
    rb.box(mats.anodised, 0.16, 0.16, 0.16, tx + 0.31, yc + 0.27, cz + 0.12);              // Pirani head
    // the right arm's flange (to the test chamber)
    rb.cyl(mats.steel, 0.21, 0.21, 0.04, 10, tx + 0.54, yc, cz, [0, 0, Math.PI / 2]);
    const crossTest = addPort(group, 'vacuum-cross:test-line', [tx + 0.56, yc, cz], [1, 0, 0], { kind: 'flange' });
    // the left arm: a right-angle valve with its handwheel on top, and the bench line's flange
    rb.box(mats.steel, 0.3, 0.3, 0.3, tx - 0.67, yc, cz);
    rb.cyl(mats.steel, 0.035, 0.035, 0.2, 8, tx - 0.67, yc + 0.25, cz);
    rb.add(mats.valveRed, new THREE.TorusGeometry(0.11, 0.022, 4, 12), tx - 0.67, yc + 0.35, cz, [Math.PI / 2, 0, 0]);
    rb.cyl(mats.steel, 0.15, 0.15, 0.16, 12, tx - 0.9, yc, cz, [0, 0, Math.PI / 2]);
    rb.cyl(mats.steel, 0.21, 0.21, 0.04, 10, tx - 0.99, yc, cz, [0, 0, Math.PI / 2]);
    crossMain = addPort(group, 'vacuum-cross:main-line', [tx - 1.01, yc, cz], [-1, 0, 0], { kind: 'flange' });
    turboInlet = crossTest;
    // the gauge controller on the cart's lower shelf, reading the pressure
    rb.box(mats.anodised, 0.5, 0.34, 0.42, cx - 0.88, F + 0.59 + 0.17, cz);
    const gface = makeCanvas(128, 48), gglow = makeCanvas(128, 48);
    const drawGauge = (ctx, glow) => {
      ctx.fillStyle = glow ? '#000' : '#05070a'; ctx.fillRect(0, 0, 128, 48);
      ctx.fillStyle = '#4ade80'; ctx.font = `700 20px ${MONO}`; ctx.textAlign = 'center'; ctx.textBaseline = 'middle';
      ctx.fillText('2.1E-7', 64, 18);
      ctx.fillStyle = glow ? '#16a34a' : '#86efac'; ctx.font = `600 11px ${MONO}`; ctx.fillText('mbar  IG1', 64, 38);
    };
    if (gface) drawGauge(gface.getContext('2d'), false);
    if (gglow) drawGauge(gglow.getContext('2d'), true);
    const gaugeMat = faceMaterial(gface, { glowCanvas: gglow, tint: [0xffffff, 0xffffff], glow: [1.1, 0.8], roughness: 0.3 });
    rb.mesh(texturedPlane(gaugeMat, 0.36, 0.135, cx - 0.88, F + 0.59 + 0.2, cz + 0.212));

    rb.item('Gas cylinder (N2) chained to the wall, with regulator');
    const gx = 9.4, gz = WZ + 0.55, gr = 0.42, gh = 6.2;
    rb.cyl(mats.cylinder, gr, gr, gh, 14, gx, F + gh / 2, gz);
    rb.add(mats.cylinder, new THREE.SphereGeometry(gr, 14, 5, 0, 2 * Math.PI, 0, Math.PI / 2), gx, F + gh, gz);
    rb.cyl(mats.brass, 0.08, 0.1, 0.35, 8, gx, F + gh + gr + 0.1, gz);                 // valve
    rb.cyl(mats.brass, 0.17, 0.17, 0.14, 10, gx + 0.18, F + gh + gr + 0.25, gz, [0, 0, Math.PI / 2]);  // regulator
    rb.cyl(mats.steel, 0.13, 0.13, 0.05, 10, gx + 0.18, F + gh + gr + 0.48, gz + 0.06, [Math.PI / 2, 0, 0]);  // gauge
    for (const yy of [F + 2.2, F + 4.6]) {
      rb.add(mats.steel, new THREE.TorusGeometry(gr + 0.04, 0.025, 4, 14, Math.PI), gx, yy, gz, [Math.PI / 2, 0, 0]);   // chain
      rb.box(mats.frame, 1.1, 0.14, 0.1, gx, yy, WZ + 0.05);
    }
    // the purge line: a hose from the regulator's outlet down beside the cylinder, over the back of
    // the cart's upper shelf to the vent valve on the back of the turbo pump
    const ry = F + gh + gr + 0.25;
    rb.cyl(mats.brass, 0.04, 0.04, 0.08, 8, gx + 0.29, ry, gz, [0, 0, Math.PI / 2]);
    const outlet = addPort(group, 'gas-regulator:outlet', [gx + 0.33, ry, gz], [1, 0, 0], { kind: 'hose' });
    rb.cyl(mats.brass, 0.06, 0.06, 0.1, 8, cx + 0.3, F + 3.55, cz - 0.45, [Math.PI / 2, 0, 0]);
    const vent = addPort(group, 'turbo:vent', [cx + 0.3, F + 3.55, cz - 0.5], [0, 0, -1], { kind: 'hose' });
    const shelfTop = F + 3.14;
    rb.cable(mats.cableBlack, outlet, vent, {
      radius: 0.03,
      via: [[gx + 0.62, ry - 0.1, gz], [gx + 0.62, ry - 0.6, gz + 0.05], [gx + 0.62, shelfTop + 0.5, gz + 0.1],
        [cx - 0.1, shelfTop + 0.12, cz - 0.72], [cx + 0.1, shelfTop + 0.033, cz - 0.7], [cx + 0.3, shelfTop + 0.033, cz - 0.7]],
    }, mats.brass);
    // the cart's mains lead: from the right-hand glands along the tray, down the wall, along the
    // floor under the cart and up into the backing pump
    {
      const lane = lanes.blackDrop;
      const gr = rightGlandX(lane.right);
      const yl = onRungs(lane.r);
      const a = gland('wall:gland-right-3', gr, yl, lane.r);
      const px = cx + 0.2, wallZ = WZ + 0.06, skirtZ = WZ + 0.19;
      rb.cable(mats.cableBlack, a, pumpPower, {
        radius: lane.r, clipped: true,
        via: [...intoTray(gr, lane, trayX1 - 0.05),
          [px + 0.3, yl, lane.z], [px, yl, lane.z], [px, yl - 0.3, lane.z], [px, yl - 0.55, wallZ],
          [px, yl - 0.9, wallZ], [px, F + 0.75, wallZ], [px, F + 0.6, skirtZ], [px, F + lane.r + 0.003, skirtZ],
          [px, F + lane.r + 0.003, WZ + 0.6], [px, F + lane.r + 0.003, cz - 1.0], [px, F + 0.85, cz - 1.0]],
      });
    }
  }

  // --- A second optical table in the background (right) -----------------------------------------
  {
    rb.item('Test chamber on a stand, in the laser-enclosure frame that houses the levibots hangar');
    // the frame of a laser enclosure, where a background optical table stood: the levibots hangar
    // (shared/robot_shelf.js) stands in it now, with the small test chamber at its left
    const x0 = 13.6, w = 7.8, d = 4.6, z = WZ + 1.0 + d / 2 + 0.2, top = -0.15;
    const cx = x0 + w / 2;
    rb.cyl(mats.steel, 0.05, 0.05, top - F, 6, x0 + 0.8, (top + F) / 2, z + 1.5);
    rb.cyl(mats.anodised, 0.4, 0.45, 0.06, 12, x0 + 0.8, F + 0.03, z + 1.5);
    rb.box(mats.anodised, 0.7, 0.05, 0.7, x0 + 0.8, top - 0.025, z + 1.5);
    // a small test chamber pumped by the turbo cart: a pot on a stand, with a side port and a viewport
    const tcx = x0 + 0.8, tcz = z + 1.5, tcy = top + 0.5;
    rb.cyl(mats.anodised, 0.16, 0.2, 0.15, 10, tcx, top + 0.075, tcz);
    rb.cyl(mats.steel, 0.3, 0.3, 0.6, 10, tcx, tcy, tcz);
    rb.cyl(mats.steel, 0.36, 0.36, 0.06, 10, tcx, tcy + 0.33, tcz);
    rb.cyl(mats.steel, 0.12, 0.12, 0.2, 10, tcx - 0.38, tcy, tcz, [0, 0, Math.PI / 2]);
    rb.cyl(mats.steel, 0.2, 0.2, 0.05, 12, tcx - 0.495, tcy, tcz, [0, 0, Math.PI / 2]);
    const chamberPort = addPort(group, 'test-chamber:port', [tcx - 0.52, tcy, tcz], [-1, 0, 0], { kind: 'flange' });
    rb.cable(mats.cableSteel, turboInlet, chamberPort, {
      radius: 0.1, radial: 6, rigid: true,
      via: [[12.95, 0.77, WZ + 2.4], [13.15, 0.66, WZ + 2.9], [13.3, tcy + 0.05, tcz - 0.25], [13.55, tcy, tcz]],
    }, mats.steel);
    rb.item('Laser-enclosure frame (curtain rail on posts), which houses the levibots hangar');
    // the black curtain rail of the enclosure, on posts from the floor
    rb.box(mats.tray, w, 0.1, 0.1, cx, 7.0, z + d / 2);
    rb.box(mats.tray, 0.1, 0.1, d, x0, 7.0, z);
    for (const sx of [-1, 1]) rb.box(mats.tray, 0.08, 7.0 - F, 0.08, cx + sx * (w / 2 - 0.05), (7.0 + F) / 2, z + d / 2);
  }

  // --- The vacuum line: from the pump station's left arm, behind the cart's push handle and down to
  //     an elbow on the floor; along the floor beside the table to a second elbow; and under the
  //     table to a gate valve under the experiment's chamber. Each run is a bellows between two
  //     flanges; the elbows stand on small floor brackets. ------------------------------------------
  {
    const vt = VACUUM_FEEDTHROUGH[lab] || VACUUM_FEEDTHROUGH[''];
    const U = TABLE_UNDERSIDE_Y;
    const r = 0.11, Fr = F + 0.2, xs = 10.3, zBack = crossMain.position.z - 0.98;
    const elbow = (name, x, z, inDir, outDir) => {
      rb.cyl(mats.steel, 0.15, 0.15, 0.22, 10, x, Fr, z);                                   // elbow body
      rb.box(mats.anodised, 0.4, Fr - F - 0.12, 0.4, x, F + (Fr - F - 0.12) / 2, z);        // floor bracket
      const fl = (d) => rb.cyl(mats.steel, 0.17, 0.17, 0.04, 10, x + d[0] * 0.2, Fr + d[1] * 0.2, z + d[2] * 0.2,
        d[1] ? [0, 0, 0] : (d[0] ? [0, 0, Math.PI / 2] : [Math.PI / 2, 0, 0]));
      fl(inDir); fl(outDir);
      for (const d of [inDir, outDir]) {
        rb.cyl(mats.steel, 0.12, 0.12, 0.2, 8, x + d[0] * 0.1, Fr + d[1] * 0.1, z + d[2] * 0.1,
          d[1] ? [0, 0, 0] : (d[0] ? [0, 0, Math.PI / 2] : [Math.PI / 2, 0, 0]));
      }
      return [addPort(group, `vacuum-line:${name}-in`, [x + inDir[0] * 0.22, Fr + inDir[1] * 0.22, z + inDir[2] * 0.22], inDir, { kind: 'flange' }),
        addPort(group, `vacuum-line:${name}-out`, [x + outDir[0] * 0.22, Fr + outDir[1] * 0.22, z + outDir[2] * 0.22], outDir, { kind: 'flange' })];
    };
    const lines = [];

    rb.item('Vacuum line, behind the pump cart (bellows down to a floor elbow)');
    const [e1in, e1out] = elbow('elbow-1', xs, zBack, [0, 1, 0], [0, 0, 1]);
    const ys = crossMain.position.y, zs = crossMain.position.z;
    lines.push(rb.cable(mats.cableSteel, crossMain, e1in, {
      radius: r, radial: 6, rigid: true,
      via: tightCorners([[crossMain.position.x - 0.3, ys, zs], [xs, ys, zs], [xs, ys, zBack], [xs, Fr + 0.6, zBack]], 0.25),
    }, mats.steel));

    rb.item('Vacuum line, along the floor right of the table (bellows between floor elbows)');
    const [e2in, e2out] = elbow('elbow-2', xs, vt.z, [0, 0, -1], [-1, 0, 0]);
    lines.push(rb.cable(mats.cableSteel, e1out, e2in, { radius: r, radial: 6, rigid: true }, mats.steel));

    rb.item('Vacuum line, under the table (bellows up to a gate valve under the experiment)');
    rb.cyl(mats.steel, 0.27, 0.27, 0.04, 12, vt.x, U - 0.02, vt.z);                 // flange under the breadboard
    rb.cyl(mats.steel, 0.13, 0.13, 0.26, 10, vt.x, U - 0.17, vt.z);                 // nipple
    rb.cyl(mats.steel, 0.22, 0.22, 0.04, 10, vt.x, U - 0.32, vt.z);
    rb.box(mats.steel, 0.46, 0.3, 0.46, vt.x, U - 0.49, vt.z);                        // gate valve
    rb.box(mats.steel, 0.34, 0.16, 0.2, vt.x + 0.39, U - 0.49, vt.z);                 // its bonnet, and the handwheel
    rb.cyl(mats.steel, 0.03, 0.03, 0.14, 6, vt.x + 0.62, U - 0.49, vt.z, [0, 0, Math.PI / 2]);
    rb.add(mats.valveRedLow, new THREE.TorusGeometry(0.13, 0.024, 4, 12), vt.x + 0.69, U - 0.49, vt.z, [0, Math.PI / 2, 0]);
    rb.cyl(mats.steel, 0.22, 0.22, 0.05, 10, vt.x, U - 0.665, vt.z);
    const valvePort = addPort(group, 'under-table:valve', [vt.x, U - 0.69, vt.z], [0, -1, 0], { kind: 'flange' });
    lines.push(rb.cable(mats.cableSteel, e2out, valvePort, {
      radius: r, radial: 6, rigid: true,
      via: tightCorners([[xs - 0.5, Fr, vt.z], [vt.x, Fr, vt.z], [vt.x, U - 1.1, vt.z]], 0.3),
    }, mats.steel));
    group.userData.vacuumLine = { lines, valve: { x: vt.x, z: vt.z, chamber: vt.chamber }, port: valvePort };
  }

  // --- Ceiling with light panels and fan filter (HEPA) units --------------------------------------
  {
    rb.item('Ceiling with light panels and HEPA fan filter units');
    const cy = ROOM_CEILING_Y;
    const ceiling = new THREE.PlaneGeometry(56, 46);
    rb.add(mats.ceiling, ceiling, 0, cy, 10.5, [Math.PI / 2, 0, 0]);
    for (let i = -6; i <= 6; i++) rb.box(mats.ceilingGrid, 0.06, 0.04, 46, i * 4.0, cy - 0.02, 10.5);
    for (let j = 0; j <= 10; j++) rb.box(mats.ceilingGrid, 56, 0.04, 0.06, 0, cy - 0.02, -10.5 + j * 4.0);
    for (let i = -2; i <= 2; i++) for (const zc of [-6.5, 1.5, 9.5]) rb.box(glowMats.ceilingPanel, 3.6, 0.06, 1.6, i * 8.0 + 2.0, cy - 0.05, zc);
    for (const [fx, fz] of [[-10, -2.5], [10, -2.5], [-10, 5.5], [10, 5.5]]) {
      rb.box(mats.filterUnit, 3.8, 0.5, 3.8, fx, cy - 0.25, fz);
      rb.box(mats.ceilingGrid, 3.2, 0.02, 3.2, fx, cy - 0.51, fz);
    }
  }

  // --- assemble: one mesh per material, plus the textured faces and instanced sets ---------------
  // The ceiling's materials are its own, so its merged meshes form a group of their own, which
  // installRoomHooks hides whenever the camera is at or above the ceiling.
  const ceilingMats = new Set([mats.ceiling, mats.ceilingGrid, mats.filterUnit, glowMats.ceilingPanel]);
  const ceilingGroup = new THREE.Group();
  ceilingGroup.name = 'lab-ceiling';
  group.add(ceilingGroup);
  group.userData.ceiling = ceilingGroup;
  for (const [mat, geos] of rb.bins) {
    const merged = mergeGeometries(geos, false);
    for (const g of geos) g.dispose();
    const mesh = new THREE.Mesh(merged, mat);
    mesh.name = mat.name;
    mesh.matrixAutoUpdate = false;
    (ceilingMats.has(mat) ? ceilingGroup : group).add(mesh);
  }
  for (const obj of rb.extraMeshes) group.add(obj);
  for (const marker of rb.cableMarkers) group.add(marker);
  group.traverse((o) => { o.castShadow = false; o.receiveShadow = false; });

  group.userData.lab = lab;
  group.userData.items = rb.items.map(it => ({ name: it.name, triangles: it.triangles, min: it.box.min.toArray(), max: it.box.max.toArray() }));
  group.userData.applyTheme = (mode) => {
    const isLight = mode === 'light';
    for (const [key, p] of Object.entries(PALETTE)) mats[key].color.setHex(isLight ? p.light : p.dark);
    for (const [key, p] of Object.entries(GLOW)) glowMats[key].emissiveIntensity = isLight ? p.light : p.dark;
    if (group.userData.paperInbox && group.userData.paperInbox.userData.applyTheme) group.userData.paperInbox.userData.applyTheme(mode);
    for (const f of faces) {
      f.mat.color.setHex(isLight ? f.tint[1] : f.tint[0]);
      if (f.mat.emissiveMap) f.mat.emissiveIntensity = isLight ? f.glow[1] : f.glow[0];
    }
  };
  return group;
}

/**
 * Hooks the room into the scene's rendering: before each render (also through an EffectComposer,
 * whose RenderPass calls renderer.render), the ceiling is hidden when the camera is at or above
 * it, so that a view from above looks into the room rather than at the back of the ceiling; and
 * the paper inbox is registered with the lab's DiegeticController as soon as the lab has published
 * its handle (window.__LEVISIM_LAB__, see shared/lab_handle.js). Chains any earlier
 * scene.onBeforeRender.
 */
export function installRoomHooks(scene, surroundings) {
  if (!scene || !surroundings || surroundings.userData.hooksInstalled) return;
  surroundings.userData.hooksInstalled = true;
  const ceiling = surroundings.userData.ceiling;
  const inbox = surroundings.userData.paperInbox;
  const wb = surroundings.userData.whiteboard;
  const podium = surroundings.userData.trophyPodium;
  const sheet = surroundings.userData.timetable;
  const eye = new THREE.Vector3();
  const previous = scene.onBeforeRender;
  scene.onBeforeRender = function (renderer, sc, camera, ...rest) {
    if (ceiling && camera) {
      camera.getWorldPosition(eye);
      ceiling.visible = eye.y < ROOM_CEILING_Y - CEILING_MARGIN;
    }
    if (typeof window !== 'undefined' && ((inbox && !inbox.userData.connected) || (wb && !wb.connected) || (podium && !podium.userData.connected) || (sheet && !sheet.connected))) {
      const handle = window.__LEVISIM_LAB__;
      const app = handle && handle.sceneApp;
      if (app && app.scene === scene && app.diegetic) {
        if (inbox && !inbox.userData.connected) connectPaperInbox(inbox, app.diegetic);
        if (wb && !wb.connected) connectWhiteboard(surroundings, app);
        if (podium && !podium.userData.connected) connectTrophyPodium(surroundings, app);
        if (sheet && !sheet.connected) connectTimetable(surroundings, app);
      }
    }
    if (typeof previous === 'function') return previous.call(this, renderer, sc, camera, ...rest);
    return undefined;
  };
}

/** The whiteboard's drawing session in the lab of `app` (made on first use). */
function whiteboardSession(surroundings, app) {
  const wb = surroundings && surroundings.userData.whiteboard;
  if (!wb || !wb.board) return null;
  if (!wb.session && app) wb.session = new WhiteboardSession(app, wb.mesh, wb.board);
  return wb.session;
}

/** Registers the whiteboard with the lab's DiegeticController: hover outline and tooltip, click to draw. */
export function connectWhiteboard(surroundings, app) {
  const wb = surroundings && surroundings.userData.whiteboard;
  if (!wb || wb.connected || !app || !app.diegetic || typeof app.diegetic.register !== 'function') return false;
  app.diegetic.register({
    object: wb.mesh,
    highlightRing: wb.outline,
    title: 'Whiteboard — click to draw',
    hint: 'Markers, eraser, clear, or put the lab\'s own board back',
    onClick: () => openWhiteboard(surroundings, app),
  });
  wb.connected = true;
  return true;
}

/** Where the camera stands to look at the trophy podium on its shelf above the whiteboard. */
export function trophyPodiumView(podium) {
  const p = podium.position;
  return { pos: [+(p.x + 0.5).toFixed(3), +(p.y + 1.5).toFixed(3), +(p.z + 5.8).toFixed(3)], target: [p.x, +(p.y + 0.5).toFixed(3), p.z] };
}

/** Registers the trophy podium with the lab's DiegeticController: a click flies to it and opens the Missions. */
export function connectTrophyPodium(surroundings, app) {
  const podium = surroundings && surroundings.userData.trophyPodium;
  if (!podium || podium.userData.connected || !app || !app.diegetic || typeof app.diegetic.register !== 'function') return false;
  app.diegetic.register({
    object: podium,
    highlightRing: podium.userData.outline,
    title: 'Trophy podium',
    getValue: () => `${podium.userData.count} of ${podium.userData.tops.length} missions done`,
    hint: 'A trophy for each mission done. Click to fly here and open the Missions',
    onClick: () => openTrophyPodium(surroundings, app),
  });
  podium.userData.connected = true;
  return true;
}

/** Flies to the trophy podium and opens the Missions panel (the Go to menu's 'Trophy podium'). */
export function openTrophyPodium(surroundings, app = null) {
  const podium = surroundings && surroundings.userData.trophyPodium;
  if (!podium) return;
  const handle = typeof window !== 'undefined' ? window.__LEVISIM_LAB__ : null;
  const sceneApp = app || (handle && handle.sceneApp);
  const view = trophyPodiumView(podium);
  if (sceneApp && sceneApp.diegetic && typeof sceneApp.diegetic.flyTo === 'function') sceneApp.diegetic.flyTo(view.pos, view.target, 800);
  if (typeof document !== 'undefined') {
    const toggle = document.querySelector('.ux-tool[data-option="missions"]');
    const panel = document.querySelector('.ux-panel[data-ux="missions"]');
    if (toggle && (!panel || panel.classList.contains('ux-off'))) toggle.click();
  }
}

/** Registers the door's timetable with the lab's DiegeticController: hover outline and tooltip, click to read it. */
export function connectTimetable(surroundings, app) {
  const sheet = surroundings && surroundings.userData.timetable;
  if (!sheet || sheet.connected || !app || !app.diegetic || typeof app.diegetic.register !== 'function') return false;
  app.diegetic.register({
    object: sheet.mesh,
    highlightRing: sheet.outline,
    title: 'Timetable on the door',
    hint: 'Geometric-algebra seminars: click to read it, then pick one to open its animation in a new tab',
    onClick: () => openDoorTimetable(surroundings, app),
  });
  sheet.connected = true;
  return true;
}

/** Flies to the door and opens the timetable to read (the Go to menu's 'Timetable'). */
export function openDoorTimetable(surroundings, app = null) {
  const sheet = surroundings && surroundings.userData.timetable;
  if (!sheet) return null;
  const handle = typeof window !== 'undefined' ? window.__LEVISIM_LAB__ : null;
  const sceneApp = app || (handle && handle.sceneApp);
  if (sceneApp && sceneApp.diegetic && typeof sceneApp.diegetic.flyTo === 'function') sceneApp.diegetic.flyTo(sheet.view.pos, sheet.view.target, 800);
  return openTimetable(sheet.lab);
}

/** Flies in to the whiteboard and opens its drawing tools (the Go to menu's 'Whiteboard'). */
export function openWhiteboard(surroundings, app = null) {
  const handle = typeof window !== 'undefined' ? window.__LEVISIM_LAB__ : null;
  const sceneApp = app || (handle && handle.sceneApp);
  const session = whiteboardSession(surroundings, sceneApp);
  if (session) session.open();
  return session;
}

/** Number of triangles drawn by a group (instanced meshes count every instance). */
export function countTriangles(root) {
  let n = 0;
  root.traverse((o) => {
    if (!o.isMesh || !o.geometry) return;
    const g = o.geometry;
    const per = g.index ? g.index.count / 3 : g.attributes.position.count / 3;
    n += per * (o.isInstancedMesh ? o.count : 1);
  });
  return n;
}
