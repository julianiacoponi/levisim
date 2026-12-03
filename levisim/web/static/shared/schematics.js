/**
 * Bench schematics of the levisim web labs, drawn on a 2D canvas for the table sticker and its
 * pop-out.
 *
 * The optics and electronics are levisim's own icons (optics_icons.js); vacuum chambers, Paul-trap
 * rods, magnet pole pieces and the particles are drawn here in the same manner. Each sheet draws
 * its chamber first, then the beams, then the components over them, and every beam starts and ends
 * inside a component, so that no line of light is broken. The sheets show the layout only, with no
 * parameter values; the cavity sheet follows the number of trapped particles, which changes it.
 */

import { icon } from './component_icons.js';

const INK = '#16181c';
const FONT = 'Arial, Helvetica, sans-serif';
export const BEAM_RED = '#e0001b';

function rr(ctx, x, y, w, h, r) {
  const q = Math.min(r, w / 2, h / 2);
  ctx.beginPath();
  ctx.moveTo(x + q, y);
  ctx.lineTo(x + w - q, y);
  ctx.arcTo(x + w, y, x + w, y + q, q);
  ctx.lineTo(x + w, y + h - q);
  ctx.arcTo(x + w, y + h, x + w - q, y + h, q);
  ctx.lineTo(x + q, y + h);
  ctx.arcTo(x, y + h, x, y + h - q, q);
  ctx.lineTo(x, y + q);
  ctx.arcTo(x, y, x + q, y, q);
  ctx.closePath();
}

function vGrad(ctx, y0, y1, stops) {
  const g = ctx.createLinearGradient(0, y0, 0, y1);
  stops.forEach(([t, c]) => g.addColorStop(t, c));
  return g;
}

function hGrad(ctx, x0, x1, stops) {
  const g = ctx.createLinearGradient(x0, 0, x1, 0);
  stops.forEach(([t, c]) => g.addColorStop(t, c));
  return g;
}

/** Runs `draw` in a frame centred on (cx, cy) and turned by `deg` degrees. */
function at(ctx, cx, cy, deg, draw) {
  ctx.save();
  ctx.translate(cx, cy);
  if (deg) ctx.rotate((deg * Math.PI) / 180);
  draw();
  ctx.restore();
}

/** Label: black Arial on a white, part-opaque box so that it stays legible over beams. */
export function label(ctx, str, x, y, { size = 22, weight = 700, align = 'center', color = INK, box = true } = {}) {
  ctx.save();
  ctx.font = `${weight} ${size}px ${FONT}`;
  ctx.textAlign = align;
  ctx.textBaseline = 'middle';
  if (box) {
    const w = ctx.measureText(str).width;
    const left = align === 'center' ? x - w / 2 : (align === 'right' ? x - w : x);
    ctx.fillStyle = 'rgba(255, 255, 255, 0.8)';
    ctx.fillRect(left - 4, y - size * 0.62, w + 8, size * 1.24);
  }
  ctx.fillStyle = color;
  ctx.fillText(str, x, y);
  ctx.restore();
}

/** Laser beam along a polyline: a solid coloured line with a paler core. */
export function beam(ctx, pts, { color = BEAM_RED, width = 9, dashed = false } = {}) {
  ctx.save();
  ctx.lineJoin = 'miter';
  ctx.lineCap = 'butt';
  if (dashed) ctx.setLineDash([14, 9]);
  const path = () => {
    ctx.beginPath();
    pts.forEach(([x, y], i) => (i === 0 ? ctx.moveTo(x, y) : ctx.lineTo(x, y)));
  };
  ctx.strokeStyle = color;
  ctx.lineWidth = width;
  path();
  ctx.stroke();
  ctx.globalAlpha = 0.45;
  ctx.strokeStyle = '#ffffff';
  ctx.lineWidth = width * 0.3;
  path();
  ctx.stroke();
  ctx.restore();
}

/** Focused beam: a cone narrowing from half-height `h0` at x0 to a waist at x1 (horizontal axis). */
export function focus(ctx, x0, x1, y, h0, { color = BEAM_RED, waist = 3 } = {}) {
  ctx.save();
  ctx.fillStyle = color;
  ctx.globalAlpha = 0.85;
  ctx.beginPath();
  ctx.moveTo(x0, y - h0);
  ctx.lineTo(x1, y - waist);
  ctx.lineTo(x1, y + waist);
  ctx.lineTo(x0, y + h0);
  ctx.closePath();
  ctx.fill();
  ctx.restore();
}

/** Electrical connection: thin black line with square corners. */
export function wire(ctx, pts, { color = INK, width = 3, dashed = false } = {}) {
  ctx.save();
  ctx.strokeStyle = color;
  ctx.lineWidth = width;
  ctx.lineJoin = 'round';
  if (dashed) ctx.setLineDash([9, 7]);
  ctx.beginPath();
  pts.forEach(([x, y], i) => (i === 0 ? ctx.moveTo(x, y) : ctx.lineTo(x, y)));
  ctx.stroke();
  ctx.restore();
}







/** Electronics or instrument box: light metal with a name, e.g. EOM, RF source, analyser. */
export function box(ctx, cx, cy, w, h, lines, { top = '#fbfbfc', bottom = '#c9ced5', edge = '#3f444b', size = 19, color = INK } = {}) {
  ctx.save();
  ctx.fillStyle = vGrad(ctx, cy - h / 2, cy + h / 2, [[0, top], [1, bottom]]);
  rr(ctx, cx - w / 2, cy - h / 2, w, h, 6);
  ctx.fill();
  ctx.strokeStyle = edge;
  ctx.lineWidth = 2.5;
  ctx.stroke();
  ctx.restore();
  const n = lines.length;
  lines.forEach((t, i) => label(ctx, t, cx, cy + (i - (n - 1) / 2) * (size + 4), { size, box: false, color, weight: i === 0 ? 700 : 600 }));
}

/** Vacuum chamber: steel octagon with a pale interior. */
export function chamber(ctx, cx, cy, r) {
  ctx.save();
  const path = (rad) => {
    ctx.beginPath();
    for (let k = 0; k < 8; k++) {
      const a = Math.PI / 8 + (k * Math.PI) / 4;
      const x = cx + rad * Math.cos(a);
      const y = cy + rad * Math.sin(a);
      if (k === 0) ctx.moveTo(x, y); else ctx.lineTo(x, y);
    }
    ctx.closePath();
  };
  path(r);
  ctx.fillStyle = vGrad(ctx, cy - r, cy + r, [[0, '#d6dbe1'], [0.5, '#9aa2ac'], [1, '#6e7680']]);
  ctx.fill();
  ctx.strokeStyle = '#3f444b';
  ctx.lineWidth = 2.5;
  ctx.stroke();
  path(r - 13);
  ctx.fillStyle = '#f6f8fa';
  ctx.fill();
  ctx.strokeStyle = '#59606a';
  ctx.lineWidth = 1.5;
  ctx.stroke();
  ctx.restore();
}

/** Small shaded sphere: the levitated particle. */
export function sphere(ctx, cx, cy, r = 10, color = '#2a9df4') {
  ctx.save();
  const g = ctx.createRadialGradient(cx - r * 0.35, cy - r * 0.4, r * 0.1, cx, cy, r);
  g.addColorStop(0, '#ffffff');
  g.addColorStop(0.35, color);
  g.addColorStop(1, '#0d2b45');
  ctx.fillStyle = g;
  ctx.beginPath();
  ctx.arc(cx, cy, r, 0, Math.PI * 2);
  ctx.fill();
  ctx.restore();
}


/** Electrode seen end-on: a metal disc with an optional name. */
export function rod(ctx, cx, cy, r = 24, { color = '#d9a441', text = '' } = {}) {
  ctx.save();
  const g = ctx.createRadialGradient(cx - r * 0.35, cy - r * 0.4, r * 0.1, cx, cy, r);
  g.addColorStop(0, '#ffffff');
  g.addColorStop(0.4, color);
  g.addColorStop(1, '#4a3a17');
  ctx.fillStyle = g;
  ctx.beginPath();
  ctx.arc(cx, cy, r, 0, Math.PI * 2);
  ctx.fill();
  ctx.strokeStyle = '#3f444b';
  ctx.lineWidth = 2;
  ctx.stroke();
  ctx.restore();
  if (text) label(ctx, text, cx, cy, { size: 20, box: false, weight: 800 });
}

/** Magnet pole piece: red (N) or blue (S) block with its letter, turned by `deg`. */
export function pole(ctx, cx, cy, w, h, letter, deg = 0) {
  const north = letter === 'N';
  at(ctx, cx, cy, deg, () => {
    ctx.fillStyle = vGrad(ctx, -h / 2, h / 2, north ? [[0, '#ff8f8f'], [0.5, '#d51f2c'], [1, '#8f0f18']]
      : [[0, '#9cc4ff'], [0.5, '#2563c9'], [1, '#12357a']]);
    rr(ctx, -w / 2, -h / 2, w, h, 5);
    ctx.fill();
    ctx.strokeStyle = '#1b1d21';
    ctx.lineWidth = 2;
    ctx.stroke();
  });
  label(ctx, letter, cx, cy, { size: 24, box: false, color: '#ffffff', weight: 800 });
}



/** White sticker sheet with a hairline frame, a title and the levisim name. */
export function drawStickerSheet(ctx, W, H, title) {
  ctx.fillStyle = '#ffffff';
  ctx.fillRect(0, 0, W, H);
  ctx.strokeStyle = '#16181c';
  ctx.lineWidth = 4;
  rr(ctx, 8, 8, W - 16, H - 16, 18);
  ctx.stroke();
  label(ctx, title, 34, 44, { size: 25, align: 'left', box: false, weight: 800 });
  label(ctx, 'levisim', 34, H - 30, { size: 15, align: 'left', box: false, weight: 600, color: '#5b626c' });
  label(ctx, 'click to enlarge', W - 34, H - 30, { size: 15, align: 'right', box: false, weight: 600, color: '#5b626c' });
}

/* ============================================================================
 * The five benches (canvas 1024 × 640)
 * Icon orientations: lasers emit to the right, mirrors reflect to the left, the photodiode takes
 * light from the right, the cube's diagonal runs top-left to bottom-right. Order of drawing:
 * chamber, beams, components, particles, labels.
 * ========================================================================== */

const LASER_W = 132;

/** Centre of a laser icon whose output is at (x, y), emitting along `deg` (0 = right, -90 = up). */
function laserCentre(x, y, deg = 0, w = LASER_W) {
  const r = (deg * Math.PI) / 180;
  return [x - (w / 2) * Math.cos(r), y - (w / 2) * Math.sin(r)];
}

/** A laser icon whose output is at (x, y), emitting along `deg`. */
function laserAt(ctx, x, y, deg = 0, name = 'laser', w = LASER_W, tint = undefined) {
  const [lx, ly] = laserCentre(x, y, deg, w);
  icon(ctx, name, lx, ly, { w, deg, tint });
}

/** Free-space optical tweezer: laser, λ/2 and PBS, in-vacuum objective pair, split detection. */
export function drawTweezerSchematic(ctx) {
  const y = 300;
  const [lx] = laserCentre(172, y);
  chamber(ctx, 530, y, 128);
  // laser to the first objective, second objective to the 50:50 cube, and on to the detectors
  beam(ctx, [[lx, y], [460, y]]);
  beam(ctx, [[600, y], [890, y]]);
  beam(ctx, [[742, y], [742, 146]]);
  focus(ctx, 460, 530, y, 30);
  focus(ctx, 600, 530, y, 30);

  laserAt(ctx, 172, y);
  label(ctx, 'Trapping laser', 106, y + 72);
  icon(ctx, 'halfWave', 240, y, { h: 86 });
  label(ctx, 'λ/2', 240, y + 62);
  icon(ctx, 'cube', 330, y, { h: 62 });
  label(ctx, 'PBS', 330, y + 54);
  icon(ctx, 'lens', 460, y, { h: 86 });
  icon(ctx, 'lens', 600, y, { h: 86 });

  for (const [dx, dy] of [[-34, -44], [34, -44], [-34, 44], [34, 44]]) rod(ctx, 530 + dx, y + dy, 13);
  sphere(ctx, 530, y, 11);
  label(ctx, 'Vacuum chamber', 530, y - 150, { size: 19 });

  icon(ctx, 'cube', 742, y, { h: 62, deg: 90 });
  label(ctx, '50:50', 742, y + 54);
  icon(ctx, 'photodiode', 890, y, { h: 70, flip: true });
  label(ctx, 'Detector x', 892, y - 56);
  icon(ctx, 'photodiode', 742, 146, { h: 70, deg: 90 });
  label(ctx, 'Detector y', 742, 90);

  wire(ctx, [[918, y], [962, y], [962, 470], [930, 470]]);
  wire(ctx, [[770, 146], [990, 146], [990, 500], [930, 500]]);
  icon(ctx, 'spectrumAnalyser', 832, 486, { w: 190 });
  label(ctx, 'Spectrum analyser', 832, 548, { size: 18 });
  wire(ctx, [[737, 486], [664, 486]]);
  icon(ctx, 'servo', 630, 486, { h: 66 });
  label(ctx, 'Feedback', 630, 540, { size: 18 });
  wire(ctx, [[597, 486], [530, 486], [530, y + 128]]);
}

/** Particle positions along the cavity axis, and the drawing sizes that suit their number. */
export function cavityArrayLayout(numTraps = 2) {
  const n = Math.max(1, Math.min(8, Math.round(Number(numTraps) || 1)));
  const pitch = n > 1 ? Math.min(80, 160 / (n - 1)) : 0;
  const offsets = Array.from({ length: n }, (_, i) => (i - (n - 1) / 2) * pitch);
  const spread = pitch * (n - 1);
  return {
    n,
    pitch,
    offsets,
    radius: n <= 4 ? 10 : 8,
    beamWidth: n <= 4 ? 6 : 4.5,
    lensWidth: Math.min(200, Math.max(128, spread + 70)),
    arrayWidth: Math.max(90, spread + 50),
  };
}

/**
 * Coherent-scattering cavity: N tweezers from one laser, through one objective, hold N particles
 * along the axis of a Fabry-Pérot cavity; the cavity output is read out by homodyne detection.
 */
export function drawCavitySchematic(ctx, W = 1024, H = 640, { num_traps = 2 } = {}) {
  const y = 270;
  const cx = 400;
  const lay = cavityArrayLayout(num_traps);
  const arrayY = 520;
  const lensY = 362;
  const [, loY] = laserCentre(742, 474, -90, 104);

  chamber(ctx, cx, y, 162);
  // standing wave between the mirrors
  ctx.save();
  ctx.fillStyle = 'rgba(224, 0, 27, 0.20)';
  ctx.fillRect(cx - 100, y - 15, 200, 30);
  ctx.strokeStyle = BEAM_RED;
  ctx.lineWidth = 2.5;
  ctx.beginPath();
  for (let x = cx - 100; x <= cx + 100; x += 2) {
    const sy = y + Math.sin(((x - cx + 100) / 200) * Math.PI * 8) * 13;
    if (x === cx - 100) ctx.moveTo(x, sy); else ctx.lineTo(x, sy);
  }
  ctx.stroke();
  ctx.restore();

  // cavity output to the 50:50 cube and the two detectors; local oscillator from below
  beam(ctx, [[cx + 112, y], [742, y], [890, y]]);
  beam(ctx, [[742, y], [742, 136]]);
  beam(ctx, [[742, loY], [742, y]], { color: '#ff7a00' });

  // N tweezers: one objective, then one beam per particle, drawn over the glass
  icon(ctx, 'lens', cx, lensY, { h: lay.lensWidth, deg: 90 });
  for (const dx of lay.offsets) beam(ctx, [[cx + dx, arrayY], [cx + dx, y]], { width: lay.beamWidth });
  icon(ctx, 'tweezerArray', cx, arrayY + 50, { w: 100, h: lay.arrayWidth, deg: -90, n: lay.n, pitch: lay.pitch });
  label(ctx, lay.n === 1 ? 'Tweezer' : `${lay.n} tweezers`, cx - lay.arrayWidth / 2 - 16, arrayY + 50, { size: 18, align: 'right' });

  icon(ctx, 'curvedMirror', cx - 112, y, { h: 96, flip: true });
  icon(ctx, 'curvedMirror', cx + 112, y, { h: 96 });
  for (const dx of lay.offsets) sphere(ctx, cx + dx, y, lay.radius);
  label(ctx, 'Cavity', cx, y - 92, { size: 19 });

  icon(ctx, 'cube', 742, y, { h: 62, deg: 90 });
  label(ctx, '50:50', 800, y + 46, { size: 18 });
  icon(ctx, 'photodiode', 890, y, { h: 70, flip: true });
  icon(ctx, 'photodiode', 742, 136, { h: 70, deg: 90 });
  laserAt(ctx, 742, 474, -90, 'laser', 104, '#ff7a00');
  label(ctx, 'Local oscillator', 800, 534, { size: 18, align: 'left' });

  wire(ctx, [[918, y], [950, y], [950, 396]]);
  wire(ctx, [[770, 136], [990, 136], [990, 430], [982, 430]]);
  icon(ctx, 'difference', 950, 430, { h: 64 });
  label(ctx, 'Homodyne', 950, 486, { size: 18 });
}

/** Quadrupole Paul trap: four rf rods end-on, probe beam and scattered-light detector. */
export function drawPaulSchematic(ctx) {
  const y = 290;
  const cx = 500;
  const probe = '#0ea5e9';
  const [lx] = laserCentre(172, y);
  chamber(ctx, cx, y, 156);
  beam(ctx, [[lx, y], [866, y]], { color: probe, width: 6 });
  laserAt(ctx, 172, y, 0, 'laser', LASER_W, probe);
  label(ctx, 'Probe laser', 106, y + 72);

  const amber = '#e2a93b';
  const blue = '#6aa3e8';
  const rods = [[-62, -62, amber, '+'], [62, 62, amber, '+'], [62, -62, blue, '−'], [-62, 62, blue, '−']];
  wire(ctx, [[368, 496], [cx - 62, 496], [cx - 62, y + 90]]);
  for (const [dx, dy, col, sign] of rods) rod(ctx, cx + dx, y + dy, 26, { color: col, text: sign });
  sphere(ctx, cx, y, 11);
  label(ctx, 'rf quadrupole', cx, y - 178, { size: 19 });

  icon(ctx, 'signalGenerator', 190, 496, { h: 70 });
  label(ctx, 'rf source', 190, 552, { size: 18 });
  wire(ctx, [[225, 496], [278, 496]]);
  icon(ctx, 'hvAmplifier', 320, 496, { h: 76 });
  label(ctx, 'HV amplifier', 320, 552, { size: 18 });

  icon(ctx, 'photodiode', 866, y, { h: 70, flip: true });
  label(ctx, 'Detector', 868, y - 56);
  wire(ctx, [[894, y], [930, y], [930, 446]]);
  icon(ctx, 'spectrumAnalyser', 860, 492, { w: 190 });
  label(ctx, 'Spectrum analyser', 860, 554, { size: 18 });
}

/** Magneto-gravitational trap: four pole pieces around the particle, probe beam through the gap. */
export function drawMagneticSchematic(ctx) {
  const y = 290;
  const cx = 500;
  const green = '#12a150';
  chamber(ctx, cx, y, 156);
  beam(ctx, [[120, y], [866, y]], { color: green, width: 6 });
  icon(ctx, 'diodeGreen', 120, y, { w: 132 });
  label(ctx, 'Probe laser', 120, y + 56);

  // four pole pieces at the corners of the trapping region; the beam passes through the gap
  pole(ctx, cx - 60, y - 60, 88, 56, 'N', 45);
  pole(ctx, cx + 60, y + 60, 88, 56, 'N', 45);
  pole(ctx, cx + 60, y - 60, 88, 56, 'S', -45);
  pole(ctx, cx - 60, y + 60, 88, 56, 'S', -45);
  sphere(ctx, cx, y + 9, 11, '#19b36b');
  label(ctx, 'Pole pieces', cx, y - 178, { size: 19 });

  // gravity
  wire(ctx, [[cx + 196, y + 34], [cx + 196, y + 96]], { width: 4 });
  ctx.fillStyle = INK;
  ctx.beginPath();
  ctx.moveTo(cx + 196, y + 114);
  ctx.lineTo(cx + 186, y + 92);
  ctx.lineTo(cx + 206, y + 92);
  ctx.closePath();
  ctx.fill();
  label(ctx, 'g', cx + 218, y + 74, { size: 26, box: false });

  icon(ctx, 'photodiode', 866, y, { h: 70, flip: true });
  label(ctx, 'Detector', 868, y - 56);
  wire(ctx, [[894, y], [930, y], [930, 446]]);
  icon(ctx, 'spectrumAnalyser', 860, 492, { w: 190 });
  label(ctx, 'Spectrum analyser', 860, 554, { size: 18 });
}

/** Two-tone entanglement: red and blue tones combined onto a particle in a cavity. */
export function drawTwoToneSchematic(ctx) {
  const y = 250;
  const cx = 640;
  const red = BEAM_RED;
  const blue = '#1f6fe0';
  const both = '#8a2be2';
  const [lx] = laserCentre(150, 0, 0, 112);

  chamber(ctx, cx, y, 150);
  ctx.save();
  ctx.fillStyle = 'rgba(224, 0, 27, 0.20)';
  ctx.fillRect(cx - 92, y - 15, 184, 30);
  ctx.restore();

  beam(ctx, [[lx, 470], [330, 470]], { color: red });
  beam(ctx, [[lx, 370], [330, 370], [330, 470]], { color: blue });
  beam(ctx, [[330, 470], [cx, 470], [cx, y]], { color: both });
  beam(ctx, [[cx + 104, y], [906, y]]);

  icon(ctx, 'curvedMirror', cx - 104, y, { h: 92, flip: true });
  icon(ctx, 'curvedMirror', cx + 104, y, { h: 92 });
  sphere(ctx, cx, y, 11);
  label(ctx, 'Cavity', cx, y - 84, { size: 19 });

  laserAt(ctx, 150, 470, 0, 'laser', 112);
  label(ctx, 'Red tone (−Ω)', 94, 528, { size: 18 });
  laserAt(ctx, 150, 370, 0, 'laser', 112, blue);
  label(ctx, 'Blue tone (+Ω)', 94, 312, { size: 18 });
  icon(ctx, 'aom', 236, 370, { h: 50 });
  label(ctx, 'AOM', 236, 330, { size: 17 });
  icon(ctx, 'mirror', 330, 370, { h: 70, deg: -45 });
  icon(ctx, 'cube', 330, 470, { h: 58 });
  icon(ctx, 'mirror', cx, 470, { h: 70, deg: 45 });

  icon(ctx, 'photodiode', 906, y, { h: 70, flip: true });
  label(ctx, 'Heterodyne', 906, y - 56);
}

/** Dark focus tweezer (Almeida et al., PRL 2023): 780 nm laser -> PBS -> SLM -> NA obj -> clove oil -> QPD. */
export function drawDarkFocusSchematic(ctx, W, H, info = {}) {
  const y = 310;
  const yTop = 185;
  const cx = 560;
  const trapRed = BEAM_RED;
  const probeAmber = '#d97706';

  // Trap arm: Laser -> PBS -> SLM -> Objective -> Sample
  beam(ctx, [[165, y], [305, y]], { color: trapRed, width: 9 });
  beam(ctx, [[305, y], [305, yTop], [420, yTop], [420, y]], { color: trapRed, width: 8 });
  beam(ctx, [[420, y], [cx - 72, y]], { color: trapRed, width: 9 });
  // Weak probe arm: PBS straight through to sample -> collection objective -> Pol -> QPD
  beam(ctx, [[305, y], [cx - 72, y]], { color: probeAmber, width: 5, dashed: true });
  beam(ctx, [[cx + 72, y], [855, y]], { color: probeAmber, width: 5, dashed: true });

  // Optical bottle focus cones inside sample cell
  focus(ctx, cx - 70, cx, y, 22, { color: trapRed, waist: 9 });
  focus(ctx, cx + 70, cx, y, 16, { color: probeAmber, waist: 5 });

  // Sample cuvette (clove oil n_m = 1.53)
  ctx.save();
  ctx.fillStyle = 'rgba(251, 191, 36, 0.16)';
  ctx.strokeStyle = '#92400e';
  ctx.lineWidth = 3;
  rr(ctx, cx - 54, y - 62, 108, 124, 10);
  ctx.fill();
  ctx.stroke();
  // Dark focus ring + trapped silica sphere
  ctx.strokeStyle = trapRed;
  ctx.lineWidth = 4;
  ctx.beginPath();
  ctx.arc(cx, y, 22, 0, Math.PI * 2);
  ctx.stroke();
  ctx.restore();

  const trapped = info.trapped !== undefined ? Boolean(info.trapped) : true;
  sphere(ctx, cx, y + (trapped ? 0 : 28), 9, trapped ? '#0ea5e9' : '#e0001b');
  label(ctx, 'Clove oil sample', cx, y - 84, { size: 19 });
  label(ctx, `NA ${info.na || '0.46'}`, cx - 64, y + 84, { size: 17 });
  label(ctx, 'NA 0.4', cx + 78, y + 84, { size: 17 });

  // Components
  laser(ctx, 102, y, { w: 136, h: 62, lines: ['780 nm', 'cw laser'], band: trapRed });
  cube(ctx, 305, y, 52, { diag: '/' });
  label(ctx, 'PBS', 305, y + 48, { size: 18 });

  // SLM box on top-left corner
  box(ctx, 305, yTop, 118, 54, ['SLM', `θ = ${info.theta || '180°'}`], { top: '#e0f2fe', bottom: '#bae6fd', edge: '#0369a1' });
  mirror(ctx, 420, yTop, -45);
  cube(ctx, 420, y, 48, { diag: '\\' });
  label(ctx, 'Mode CCD', 420, y + 54, { size: 17 });

  // Polarizer + QPD + Spectrum analyser
  box(ctx, 742, y, 42, 68, ['Pol'], { top: '#dcfce7', bottom: '#bbf7d0', edge: '#15803d' });
  detector(ctx, 868, y);
  label(ctx, 'QPD', 868, y - 50, { size: 19 });
  wire(ctx, [[900, y], [932, y], [932, 485]]);
  box(ctx, 840, 526, 220, 78, ['Spectrum analyser', `f_c = ${info.fc || '13.4 Hz'}`]);

  label(ctx, 'G(0,0) + exp(iθ) LG(0,1) optical bottle', 48, 526, { size: 19, align: 'left' });
  lamp(ctx, 46, 96, trapped, trapped ? 'Dark Focus Trapped' : 'Trap Lost', { size: 20 });
}
