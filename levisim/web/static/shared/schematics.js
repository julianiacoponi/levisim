/**
 * Bench schematics of the levisim web labs, drawn on a 2D canvas for the table sticker and its
 * pop-out.
 *
 * The look follows the optics diagrams common in the field's papers (the style of Alexander
 * Franzen's ComponentLibrary for Inkscape and Illustrator): softly shaded component glyphs, solid
 * red beams, black Arial labels on white. Every glyph here is drawn from scratch with canvas
 * gradients; no ComponentLibrary artwork is included, because its CC BY-NC licence does not fit
 * this GPL package.
 */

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

/** Laser head: charcoal housing with a coloured band at the emitting end and a white name. */
export function laser(ctx, cx, cy, { w = 150, h = 66, deg = 0, lines = ['Laser'], band = BEAM_RED } = {}) {
  at(ctx, cx, cy, deg, () => {
    ctx.fillStyle = vGrad(ctx, -h / 2, h / 2, [[0, '#6a6f77'], [0.45, '#3a3d43'], [1, '#17181b']]);
    rr(ctx, -w / 2, -h / 2, w, h, 6);
    ctx.fill();
    ctx.strokeStyle = '#0c0d0f';
    ctx.lineWidth = 2;
    ctx.stroke();
    // coloured band at the output end
    ctx.fillStyle = vGrad(ctx, -h / 2, h / 2, [[0, '#ffffff'], [0.18, band], [1, band]]);
    ctx.globalAlpha = 0.95;
    ctx.fillRect(w / 2 - 22, -h / 2 + 2, 14, h - 4);
    ctx.globalAlpha = 1;
    // aperture
    ctx.fillStyle = '#0c0d0f';
    ctx.fillRect(w / 2 - 1, -7, 7, 14);
  });
  const n = lines.length;
  lines.forEach((t, i) => {
    // keep the name clear of the coloured band at the output end
    const dx = deg === 0 ? -9 : (deg === 180 ? 9 : 0);
    const dy = deg === -90 ? 9 : (deg === 90 ? -9 : 0);
    label(ctx, t, cx + dx, cy + dy + (i - (n - 1) / 2) * 23, { size: 19, color: '#ffffff', box: false });
  });
}

/** Plane mirror: pale glass with a dark reflecting back, turned by `deg` (0 = vertical). */
export function mirror(ctx, cx, cy, deg = 45, { len = 64, thick = 11 } = {}) {
  at(ctx, cx, cy, deg, () => {
    ctx.fillStyle = hGrad(ctx, -thick / 2, thick / 2, [[0, '#e9f3fb'], [0.6, '#a9c7e0'], [1, '#6f93b4']]);
    ctx.fillRect(-thick / 2, -len / 2, thick, len);
    ctx.fillStyle = '#2c3e50';
    ctx.fillRect(thick / 2 - 3, -len / 2, 3, len);
    ctx.strokeStyle = '#3d5a75';
    ctx.lineWidth = 1.5;
    ctx.strokeRect(-thick / 2, -len / 2, thick, len);
  });
}

/** Beam-splitter cube: pale blue glass with its diagonal coating ('/' or '\\'). */
export function cube(ctx, cx, cy, size = 58, { diag = '/' } = {}) {
  const s = size / 2;
  ctx.save();
  ctx.fillStyle = vGrad(ctx, cy - s, cy + s, [[0, '#f2f9fd'], [1, '#b7d7ea']]);
  ctx.globalAlpha = 0.9;
  ctx.fillRect(cx - s, cy - s, size, size);
  ctx.globalAlpha = 1;
  ctx.strokeStyle = '#4f7f9f';
  ctx.lineWidth = 2.5;
  ctx.strokeRect(cx - s, cy - s, size, size);
  ctx.beginPath();
  if (diag === '/') { ctx.moveTo(cx - s, cy + s); ctx.lineTo(cx + s, cy - s); }
  else { ctx.moveTo(cx - s, cy - s); ctx.lineTo(cx + s, cy + s); }
  ctx.stroke();
  ctx.restore();
}

/** Biconvex lens seen edge-on; `deg` = 0 for a beam travelling horizontally. */
export function lens(ctx, cx, cy, { h = 92, w = 24, deg = 0 } = {}) {
  at(ctx, cx, cy, deg, () => {
    const bulge = w / 2;
    ctx.beginPath();
    ctx.moveTo(0, -h / 2);
    ctx.quadraticCurveTo(bulge * 2, 0, 0, h / 2);
    ctx.quadraticCurveTo(-bulge * 2, 0, 0, -h / 2);
    ctx.closePath();
    ctx.fillStyle = hGrad(ctx, -bulge, bulge, [[0, '#f4fbff'], [0.5, '#c4e2f4'], [1, '#8fbcd9']]);
    ctx.globalAlpha = 0.92;
    ctx.fill();
    ctx.globalAlpha = 1;
    ctx.strokeStyle = '#4f7f9f';
    ctx.lineWidth = 2.5;
    ctx.stroke();
  });
}

/** Wave plate or thin optic: a slim coloured slab. */
export function plate(ctx, cx, cy, { h = 78, w = 12, deg = 0, color = '#f3d98a', edge = '#a8842a' } = {}) {
  at(ctx, cx, cy, deg, () => {
    ctx.fillStyle = hGrad(ctx, -w / 2, w / 2, [[0, '#ffffff'], [0.35, color], [1, color]]);
    ctx.fillRect(-w / 2, -h / 2, w, h);
    ctx.strokeStyle = edge;
    ctx.lineWidth = 2;
    ctx.strokeRect(-w / 2, -h / 2, w, h);
  });
}

/**
 * Photodetector: black half-dome on a small base. `deg` turns it; at 0 the flat sensitive face
 * looks to the left (towards a beam arriving from the left).
 */
export function detector(ctx, cx, cy, { deg = 0, r = 30 } = {}) {
  at(ctx, cx, cy, deg, () => {
    ctx.fillStyle = vGrad(ctx, -r, r, [[0, '#8a8f97'], [1, '#4b4f56']]);
    rr(ctx, r * 0.55, -r * 0.42, r * 0.75, r * 0.84, 3);
    ctx.fill();
    const g = ctx.createRadialGradient(r * 0.25, -r * 0.35, 2, 0, 0, r);
    g.addColorStop(0, '#6b6f76');
    g.addColorStop(0.5, '#25272b');
    g.addColorStop(1, '#08090a');
    ctx.fillStyle = g;
    ctx.beginPath();
    ctx.arc(0, 0, r, -Math.PI / 2, Math.PI / 2);
    ctx.closePath();
    ctx.fill();
    ctx.fillStyle = '#ff9d2e';
    ctx.fillRect(-3, -r * 0.55, 4, r * 1.1);
  });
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

/** Curved cavity mirror; `facing` is the side of its concave, coated face. */
export function cavityMirror(ctx, cx, cy, { h = 96, facing = 'right', deg = 0 } = {}) {
  at(ctx, cx, cy, deg, () => {
    const s = facing === 'right' ? 1 : -1;
    ctx.beginPath();
    ctx.moveTo(-s * 16, -h / 2);
    ctx.lineTo(s * 8, -h / 2);
    ctx.quadraticCurveTo(-s * 6, 0, s * 8, h / 2);
    ctx.lineTo(-s * 16, h / 2);
    ctx.closePath();
    ctx.fillStyle = hGrad(ctx, -16, 16, s > 0 ? [[0, '#eef6fb'], [1, '#9cc3de']] : [[0, '#9cc3de'], [1, '#eef6fb']]);
    ctx.fill();
    ctx.strokeStyle = '#4f7f9f';
    ctx.lineWidth = 2;
    ctx.stroke();
    // coated face
    ctx.beginPath();
    ctx.moveTo(s * 8, -h / 2);
    ctx.quadraticCurveTo(-s * 6, 0, s * 8, h / 2);
    ctx.strokeStyle = '#1f3f77';
    ctx.lineWidth = 4;
    ctx.stroke();
  });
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

/** Status lamp with a caption: green when `ok`, red otherwise. */
export function lamp(ctx, x, y, ok, text, { size = 21 } = {}) {
  sphere(ctx, x, y, 11, ok ? '#19b36b' : '#e0001b');
  label(ctx, text, x + 20, y + 1, { size, align: 'left', color: ok ? '#0b6e42' : '#b00015' });
}

/** White sticker sheet with a hairline frame, a title and a credit line. */
export function drawStickerSheet(ctx, W, H, title, credit) {
  ctx.fillStyle = '#ffffff';
  ctx.fillRect(0, 0, W, H);
  ctx.strokeStyle = '#16181c';
  ctx.lineWidth = 4;
  rr(ctx, 8, 8, W - 16, H - 16, 18);
  ctx.stroke();
  label(ctx, title, 34, 44, { size: 25, align: 'left', box: false, weight: 800 });
  if (credit) label(ctx, credit, 34, H - 34, { size: 16, align: 'left', box: false, weight: 600, color: '#5b626c' });
  label(ctx, 'click to enlarge', W - 34, H - 34, { size: 16, align: 'right', box: false, weight: 600, color: '#5b626c' });
}

/* ============================================================================
 * The five benches (canvas 1024 × 640)
 * ========================================================================== */

/** Free-space optical tweezer: laser, λ/2 and PBS, in-vacuum objective pair, split detection. */
export function drawTweezerSchematic(ctx, W, H, info = {}) {
  const y = 318;
  beam(ctx, [[185, y], [455, y]]);
  beam(ctx, [[605, y], [880, y]]);
  beam(ctx, [[742, y], [742, 168]]);
  chamber(ctx, 530, y, 128);
  focus(ctx, 462, 530, y, 30);
  focus(ctx, 598, 530, y, 30);

  laser(ctx, 112, y, { lines: ['Trapping', info.power || '400 mW'] });
  plate(ctx, 240, y);
  label(ctx, 'λ/2', 240, y + 62);
  cube(ctx, 328, y, 58, { diag: '/' });
  label(ctx, 'PBS', 328, y + 52);
  lens(ctx, 458, y, { h: 84 });
  lens(ctx, 602, y, { h: 84 });

  // four electrodes around the trapped sphere
  for (const [dx, dy] of [[-34, -44], [34, -44], [-34, 44], [34, 44]]) rod(ctx, 530 + dx, y + dy, 13);
  sphere(ctx, 530, y, 11);
  label(ctx, info.pressure || '1e-2 mbar', 530, y - 150, { size: 20 });
  label(ctx, `force angle ψ = ${info.psi || '+45°'}`, 380, y + 150, { size: 20 });

  cube(ctx, 742, y, 58, { diag: '\\' });
  label(ctx, '50:50', 742, y + 52);
  detector(ctx, 892, y);
  label(ctx, 'Detector x', 902, y - 52);
  detector(ctx, 742, 156, { deg: -90 });
  label(ctx, 'Detector y', 742, 96);

  // signals to the analyser, feedback to the electrodes
  wire(ctx, [[926, y], [962, y], [962, 500], [900, 500]]);
  wire(ctx, [[772, 136], [990, 136], [990, 528], [900, 528]]);
  wire(ctx, [[700, 514], [530, 514], [530, y + 118]]);
  box(ctx, 800, 514, 200, 76, ['Spectrum analyser', 'and feedback']);
}

/** Coherent-scattering cavity: tweezer array into a Fabry-Pérot cavity, homodyne read-out. */
export function drawCavitySchematic(ctx, W, H, info = {}) {
  const y = 286;
  const cx = 410;
  const n = Math.max(1, Math.min(8, info.num_traps || 2));

  beam(ctx, [[cx + 108, y], [712, y]]);
  beam(ctx, [[770, y], [880, y]]);
  beam(ctx, [[742, y - 29], [742, 150]]);
  beam(ctx, [[742, 505], [742, y + 29]], { color: '#ff7a00' });
  chamber(ctx, cx, y, 168);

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
  cavityMirror(ctx, cx - 110, y, { facing: 'right' });
  cavityMirror(ctx, cx + 110, y, { facing: 'left' });
  label(ctx, `Finesse ${info.finesse || '40k'}`, cx, y - 92, { size: 19 });

  // tweezers from below, one per particle
  const span = n === 1 ? 0 : Math.min(150, 34 * (n - 1));
  for (let i = 0; i < n; i++) {
    const bx = cx + (n === 1 ? 0 : -span / 2 + (i / (n - 1)) * span);
    beam(ctx, [[bx, 512], [bx, y + 6]], { width: 6 });
    sphere(ctx, bx, y, 10);
  }
  lens(ctx, cx, 392, { h: Math.max(84, span + 60), w: 20, deg: 90 });
  laser(ctx, cx, 548, { w: 70, h: 210, deg: -90, lines: [`${n} tweezer${n > 1 ? 's' : ''}  φ, θ`] });

  cube(ctx, 742, y, 58, { diag: '\\' });
  label(ctx, '50:50', 800, y + 46, { size: 19 });
  detector(ctx, 892, y);
  detector(ctx, 742, 138, { deg: -90 });
  box(ctx, 742, 540, 150, 66, ['Local oscillator', `θ = ${info.theta_hom || '45°'}`], { size: 18 });

  wire(ctx, [[926, y], [962, y], [962, 420]]);
  wire(ctx, [[772, 118], [990, 118], [990, 420]]);
  box(ctx, 932, 462, 150, 84, ['Homodyne', 'difference', 'spectrum'], { size: 17 });

  const ok = !info.stable || info.stable === 'STABLE';
  lamp(ctx, 46, 96, ok, ok ? 'Stable' : (info.stable || 'Unstable'), { size: 20 });
}

/** Quadrupole Paul trap: four rf rods end-on, probe beam and scattered-light detector. */
export function drawPaulSchematic(ctx, W, H, info = {}) {
  const y = 300;
  const cx = 500;
  beam(ctx, [[185, y], [845, y]], { width: 6 });
  chamber(ctx, cx, y, 162);
  beam(ctx, [[cx - 149, y], [cx + 149, y]], { width: 6 });

  laser(ctx, 112, y, { lines: ['Probe', 'laser'] });

  const amber = '#e2a93b';
  const blue = '#6aa3e8';
  const rods = [[-64, -64, amber, '+'], [64, 64, amber, '+'], [64, -64, blue, '−'], [-64, 64, blue, '−']];
  wire(ctx, [[270, 472], [270, y + 44], [cx - 151, y + 44]]);
  for (const [dx, dy, col, sign] of rods) rod(ctx, cx + dx, y + dy, 27, { color: col, text: sign });
  sphere(ctx, cx, y, 11);
  label(ctx, `Q = ${info.charge || '400 e'}`, cx, y + 36, { size: 19 });
  label(ctx, `${(info.trap_type || 'linear')} trap`, cx, y - 186, { size: 20 });

  box(ctx, 270, 514, 210, 84, ['rf drive', `${info.V_rf || '350 V'}  ${info.f_rf || '15 kHz'}`], { top: '#fff7e0', bottom: '#f0cf80', edge: '#8a6414' });

  detector(ctx, 858, y);
  label(ctx, 'Detector', 868, y - 52);
  wire(ctx, [[892, y], [930, y], [930, 470]]);
  box(ctx, 860, 514, 200, 84, ['Spectrum analyser', 'Mathieu a, q']);

  const ok = !info.stable || info.stable === 'STABLE';
  lamp(ctx, 46, 96, ok, ok ? 'Stable' : (info.stable || 'Unstable'), { size: 20 });
}

/** Magneto-gravitational trap: four pole pieces around the particle, probe beam through the gap. */
export function drawMagneticSchematic(ctx, W, H, info = {}) {
  const y = 300;
  const cx = 500;
  const green = '#12a150';
  beam(ctx, [[185, y], [845, y]], { color: green, width: 6 });
  chamber(ctx, cx, y, 162);
  beam(ctx, [[cx - 149, y], [cx + 149, y]], { color: green, width: 6 });

  laser(ctx, 112, y, { lines: ['Probe', 'laser'], band: green });

  // four pole pieces at the corners of the trapping region; the beam passes through the gap
  pole(ctx, cx - 62, y - 62, 92, 58, 'N', 45);
  pole(ctx, cx + 62, y + 62, 92, 58, 'N', 45);
  pole(ctx, cx + 62, y - 62, 92, 58, 'S', -45);
  pole(ctx, cx - 62, y + 62, 92, 58, 'S', -45);

  // gravity
  wire(ctx, [[cx + 200, y + 34], [cx + 200, y + 96]], { width: 4 });
  ctx.fillStyle = INK;
  ctx.beginPath();
  ctx.moveTo(cx + 200, y + 114);
  ctx.lineTo(cx + 190, y + 92);
  ctx.lineTo(cx + 210, y + 92);
  ctx.closePath();
  ctx.fill();
  label(ctx, 'g', cx + 222, y + 74, { size: 26, box: false });

  const levitated = !info.status || info.status === 'LEVITATED';
  sphere(ctx, cx, y + (levitated ? 9 : 40), 11, levitated ? '#19b36b' : '#e0001b');
  label(ctx, info.material || 'Graphite', cx, y - 186, { size: 20 });
  label(ctx, `Field gradient ${info.grad || '380 T/m'}`, 40, 490, { size: 20, align: 'left' });
  label(ctx, `Sag below the field zero ${info.yeq || '−12 μm'}`, 40, 520, { size: 20, align: 'left' });
  label(ctx, `Levitation margin ${info.margin || '3.2×'}`, 40, 550, { size: 20, align: 'left' });

  detector(ctx, 858, y);
  label(ctx, 'Detector', 868, y - 52);
  wire(ctx, [[892, y], [930, y], [930, 470]]);
  box(ctx, 860, 514, 200, 84, ['Spectrum', 'analyser']);

  lamp(ctx, 46, 96, levitated, levitated ? 'Levitated' : 'Dropped', { size: 20 });
}

/** Two-tone entanglement: red and blue tweezer tones combined onto a particle in a cavity. */
export function drawTwoToneSchematic(ctx, W, H, info = {}) {
  const y = 286;
  const cx = 610;
  const red = BEAM_RED;
  const blue = '#1f6fe0';
  const both = '#8a2be2';

  // tones: red straight through the combiner, blue folded in from above
  beam(ctx, [[185, 520], [330, 520]], { color: red });
  beam(ctx, [[185, 420], [330, 420], [330, 491]], { color: blue });
  beam(ctx, [[359, 520], [cx, 520], [cx, y + 8]], { color: both });
  beam(ctx, [[cx + 104, y], [870, y]]);
  chamber(ctx, cx, y, 160);
  beam(ctx, [[cx, y + 147], [cx, y + 8]], { color: both });

  ctx.save();
  ctx.fillStyle = 'rgba(224, 0, 27, 0.20)';
  ctx.fillRect(cx - 96, y - 15, 192, 30);
  ctx.restore();
  cavityMirror(ctx, cx - 106, y, { facing: 'right' });
  cavityMirror(ctx, cx + 106, y, { facing: 'left' });
  sphere(ctx, cx, y, 11);
  label(ctx, `C = ${info.C || '8.0'}`, cx, y - 92, { size: 19 });

  laser(ctx, 112, 520, { lines: ['Red tone', '−Ω'], band: red });
  laser(ctx, 112, 420, { lines: ['Blue tone', '+Ω'], band: blue });
  mirror(ctx, 330, 420, -45);
  cube(ctx, 330, 520, 58, { diag: '\\' });
  mirror(ctx, cx, 520, 45);
  label(ctx, `G+ / G− = ${info.ratio || '0.45'}`, 470, 556, { size: 19 });

  detector(ctx, 884, y);
  label(ctx, 'Heterodyne', 884, y - 52);

  // phase-space sketch of the two-mode state
  const px = 170;
  const py = 210;
  ctx.save();
  ctx.strokeStyle = '#59606a';
  ctx.lineWidth = 2;
  ctx.beginPath();
  ctx.moveTo(px - 84, py); ctx.lineTo(px + 84, py);
  ctx.moveTo(px, py - 84); ctx.lineTo(px, py + 84);
  ctx.stroke();
  ctx.setLineDash([6, 5]);
  ctx.beginPath();
  ctx.arc(px, py, 40, 0, Math.PI * 2);
  ctx.stroke();
  ctx.setLineDash([]);
  ctx.translate(px, py);
  ctx.rotate(-Math.PI / 4);
  ctx.fillStyle = info.entangled ? 'rgba(25, 179, 107, 0.35)' : 'rgba(120, 128, 138, 0.30)';
  ctx.strokeStyle = info.entangled ? '#0b6e42' : '#59606a';
  ctx.lineWidth = 3;
  ctx.beginPath();
  ctx.ellipse(0, 0, info.entangled ? 70 : 46, info.entangled ? 20 : 38, 0, 0, Math.PI * 2);
  ctx.fill();
  ctx.stroke();
  ctx.restore();
  label(ctx, `log-negativity ${info.E_N || '0.00'}`, px, py + 108, { size: 19 });

  const stable = !info.status || !/UNSTABLE/.test(info.status);
  const text = !stable ? 'Unstable' : (info.entangled ? 'Entangled' : 'Separable');
  lamp(ctx, 46, 96, stable && Boolean(info.entangled), text, { size: 20 });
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
