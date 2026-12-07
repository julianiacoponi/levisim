// Original optics icons for the bench schematics, in two styles, drawn with canvas paths only.
//   'shaded'  soft gradients and highlights, close in feeling to the usual laser-optics clip art
//   'flat'    outlined line-art with plain fills, in the manner of journal figures
// Every icon is drawn in a w × h box centred on the origin, in the orientation the schematics
// expect: lasers emit to the right, mirrors reflect to the left, photodiodes take light from the
// right, the cube's diagonal runs from top-left to bottom-right, the servo points left and the
// amplifier right. Written for levisim (GPL-3.0); no third-party artwork.

const INK = '#16181c';

// natural proportions (width / height), the same as the icons they replace
export const ICON_ASPECT = {
  laser: 1.34, diodeGreen: 1.79, mirror: 0.37, curvedMirror: 0.37, cube: 1.0, halfWave: 0.22,
  lens: 0.40, photodiode: 0.70, spectrumAnalyser: 2.32, servo: 0.87, difference: 1.0,
  signalGenerator: 1.0, hvAmplifier: 0.87, aom: 1.61,
};

function rr(ctx, x, y, w, h, r) {
  const q = Math.max(0, Math.min(r, w / 2, h / 2));
  ctx.beginPath();
  ctx.moveTo(x + q, y);
  ctx.arcTo(x + w, y, x + w, y + h, q);
  ctx.arcTo(x + w, y + h, x, y + h, q);
  ctx.arcTo(x, y + h, x, y, q);
  ctx.arcTo(x, y, x + w, y, q);
  ctx.closePath();
}
function lin(ctx, x0, y0, x1, y1, stops) {
  const g = ctx.createLinearGradient(x0, y0, x1, y1);
  stops.forEach(([t, c]) => g.addColorStop(t, c));
  return g;
}
function rad(ctx, x, y, r0, r1, stops) {
  const g = ctx.createRadialGradient(x, y, r0, x, y, r1);
  stops.forEach(([t, c]) => g.addColorStop(t, c));
  return g;
}
function strokeInk(ctx, lw) { ctx.lineWidth = lw; ctx.strokeStyle = INK; ctx.lineJoin = 'round'; ctx.lineCap = 'round'; ctx.stroke(); }

// glass, steel and dark-anodised fills of the shaded style
const GLASS = (ctx, x0, y0, x1, y1) => lin(ctx, x0, y0, x1, y1, [[0, '#9fb3c8'], [0.45, '#f4f8fb'], [0.55, '#ffffff'], [1, '#8ea4ba']]);
const STEEL = (ctx, y0, y1) => lin(ctx, 0, y0, 0, y1, [[0, '#c9ced6'], [0.35, '#f3f5f7'], [0.6, '#b9c0c9'], [1, '#8e959f']]);
const DARK = (ctx, y0, y1) => lin(ctx, 0, y0, 0, y1, [[0, '#5a606b'], [0.3, '#2e333b'], [0.7, '#1c2026'], [1, '#3a3f48']]);

function sine(ctx, x0, x1, y, amp, periods = 1) {
  ctx.beginPath();
  for (let i = 0; i <= 48; i++) {
    const t = i / 48;
    const x = x0 + t * (x1 - x0);
    const yy = y - amp * Math.sin(t * periods * 2 * Math.PI);
    if (i === 0) ctx.moveTo(x, yy); else ctx.lineTo(x, yy);
  }
}

/* ------------------------------------------------------------------------------------------ */
const SHADED = {
  laser(ctx, w, h, { tint = '#e0001b' } = {}) {
    const lw = h * 0.035;
    const x0 = -w / 2 + lw;
    const bodyW = w * 0.80;
    const y0 = -h * 0.38;
    const bh = h * 0.76;
    rr(ctx, x0, y0, bodyW, bh, h * 0.07);
    ctx.fillStyle = DARK(ctx, y0, y0 + bh);
    ctx.fill();
    strokeInk(ctx, lw);
    // cooling fins along the top
    ctx.strokeStyle = 'rgba(255,255,255,0.22)';
    ctx.lineWidth = h * 0.022;
    for (let i = 0; i < 6; i++) {
      const fx = x0 + bodyW * (0.12 + i * 0.09);
      ctx.beginPath(); ctx.moveTo(fx, y0 + bh * 0.10); ctx.lineTo(fx, y0 + bh * 0.30); ctx.stroke();
    }
    // colour band: the wavelength
    const by = -h * 0.06;
    ctx.fillStyle = lin(ctx, 0, by - h * 0.09, 0, by + h * 0.09, [[0, 'rgba(255,255,255,0)'], [0.5, tint], [1, 'rgba(255,255,255,0)']]);
    ctx.fillRect(x0 + bodyW * 0.08, by - h * 0.09, bodyW * 0.84, h * 0.18);
    // status lamp
    ctx.beginPath(); ctx.arc(x0 + bodyW * 0.14, y0 + bh * 0.78, h * 0.045, 0, 2 * Math.PI);
    ctx.fillStyle = '#34d399'; ctx.fill();
    // output head with aperture
    const hx = x0 + bodyW - lw / 2;
    const hw = w / 2 - hx - lw;
    rr(ctx, hx, -h * 0.20, hw, h * 0.40, h * 0.04);
    ctx.fillStyle = STEEL(ctx, -h * 0.2, h * 0.2);
    ctx.fill();
    strokeInk(ctx, lw);
    ctx.beginPath(); ctx.arc(hx + hw * 0.62, 0, h * 0.075, 0, 2 * Math.PI);
    ctx.fillStyle = rad(ctx, hx + hw * 0.62, 0, 0, h * 0.075, [[0, '#ffffff'], [0.45, tint], [1, '#3b0a0a']]);
    ctx.fill();
    strokeInk(ctx, lw * 0.6);
  },

  diodeGreen(ctx, w, h, { tint = '#16a34a' } = {}) {
    // a TO-can laser diode, side view: leads, flange, can, window
    const lw = h * 0.04;
    ctx.strokeStyle = '#6b7280';
    ctx.lineWidth = h * 0.05;
    for (const dy of [-0.16, 0, 0.16]) { ctx.beginPath(); ctx.moveTo(-w / 2 + lw, dy * h); ctx.lineTo(-w * 0.22, dy * h); ctx.stroke(); }
    rr(ctx, -w * 0.24, -h * 0.40, w * 0.07, h * 0.80, h * 0.03);
    ctx.fillStyle = STEEL(ctx, -h * 0.4, h * 0.4); ctx.fill(); strokeInk(ctx, lw);
    rr(ctx, -w * 0.17, -h * 0.29, w * 0.42, h * 0.58, h * 0.05);
    ctx.fillStyle = STEEL(ctx, -h * 0.29, h * 0.29); ctx.fill(); strokeInk(ctx, lw);
    rr(ctx, w * 0.25, -h * 0.20, w * 0.13, h * 0.40, h * 0.05);
    ctx.fillStyle = GLASS(ctx, 0, -h * 0.2, 0, h * 0.2); ctx.fill(); strokeInk(ctx, lw);
    ctx.beginPath(); ctx.arc(w * 0.44, 0, h * 0.06, 0, 2 * Math.PI);
    ctx.fillStyle = rad(ctx, w * 0.44, 0, 0, h * 0.06, [[0, '#ffffff'], [0.5, tint], [1, tint]]);
    ctx.fill();
    // a band of the beam colour around the can
    ctx.fillStyle = tint;
    ctx.fillRect(-w * 0.08, -h * 0.29, w * 0.05, h * 0.58);
  },

  mirror(ctx, w, h) {
    const lw = h * 0.016;
    const gx = -w / 2 + lw;
    const gw = w * 0.62;
    rr(ctx, gx, -h / 2 + lw, gw, h - 2 * lw, w * 0.06);
    ctx.fillStyle = GLASS(ctx, gx, 0, gx + gw, 0); ctx.fill(); strokeInk(ctx, lw);
    // dielectric coating on the reflecting face
    ctx.fillStyle = lin(ctx, 0, -h / 2, 0, h / 2, [[0, '#3b82f6'], [0.5, '#bfdbfe'], [1, '#3b82f6']]);
    ctx.fillRect(gx + lw * 0.5, -h / 2 + lw * 2, w * 0.09, h - 4 * lw);
    // dark mount behind
    rr(ctx, gx + gw, -h * 0.44, w / 2 - lw - (gx + gw), h * 0.88, w * 0.05);
    ctx.fillStyle = DARK(ctx, -h * 0.44, h * 0.44); ctx.fill(); strokeInk(ctx, lw);
  },

  curvedMirror(ctx, w, h) {
    const lw = h * 0.016;
    const gx = -w / 2 + lw;
    const gw = w * 0.62;
    const sag = w * 0.22;
    ctx.beginPath();
    ctx.moveTo(gx, -h / 2 + lw);
    ctx.lineTo(gx + gw, -h / 2 + lw);
    ctx.lineTo(gx + gw, h / 2 - lw);
    ctx.lineTo(gx, h / 2 - lw);
    ctx.quadraticCurveTo(gx + 2 * sag, 0, gx, -h / 2 + lw);
    ctx.closePath();
    ctx.fillStyle = GLASS(ctx, gx, 0, gx + gw, 0); ctx.fill(); strokeInk(ctx, lw);
    ctx.beginPath();
    ctx.moveTo(gx, -h / 2 + 3 * lw);
    ctx.quadraticCurveTo(gx + 2 * sag, 0, gx, h / 2 - 3 * lw);
    ctx.strokeStyle = '#3b82f6'; ctx.lineWidth = w * 0.08; ctx.stroke();
    rr(ctx, gx + gw, -h * 0.44, w / 2 - lw - (gx + gw), h * 0.88, w * 0.05);
    ctx.fillStyle = DARK(ctx, -h * 0.44, h * 0.44); ctx.fill(); strokeInk(ctx, lw);
  },

  cube(ctx, w, h) {
    const lw = h * 0.035;
    const s = Math.min(w, h) - 2 * lw;
    rr(ctx, -s / 2, -s / 2, s, s, s * 0.05);
    ctx.fillStyle = lin(ctx, -s / 2, -s / 2, s / 2, s / 2, [[0, '#f4f8fb'], [0.5, '#c8d6e3'], [1, '#93a9bf']]);
    ctx.fill(); strokeInk(ctx, lw);
    // inner bevel highlight
    rr(ctx, -s / 2 + 2 * lw, -s / 2 + 2 * lw, s - 4 * lw, s - 4 * lw, s * 0.03);
    ctx.strokeStyle = 'rgba(255,255,255,0.75)'; ctx.lineWidth = lw * 0.6; ctx.stroke();
    // coated diagonal
    ctx.beginPath(); ctx.moveTo(-s / 2, -s / 2); ctx.lineTo(s / 2, s / 2);
    ctx.strokeStyle = '#3b82f6'; ctx.lineWidth = lw * 1.6; ctx.stroke();
    ctx.beginPath(); ctx.moveTo(-s / 2, -s / 2); ctx.lineTo(s / 2, s / 2); strokeInk(ctx, lw * 0.7);
  },

  halfWave(ctx, w, h) {
    const lw = h * 0.014;
    rr(ctx, -w / 2 + lw, -h / 2 + lw, w - 2 * lw, h - 2 * lw, w * 0.15);
    ctx.fillStyle = lin(ctx, -w / 2, 0, w / 2, 0, [[0, '#f59e0b'], [0.45, '#fef3c7'], [1, '#d97706']]);
    ctx.fill(); strokeInk(ctx, lw * 1.4);
    ctx.beginPath(); ctx.moveTo(0, -h * 0.40); ctx.lineTo(0, h * 0.40);
    ctx.setLineDash([h * 0.05, h * 0.04]); ctx.strokeStyle = 'rgba(120,53,15,0.7)'; ctx.lineWidth = lw; ctx.stroke(); ctx.setLineDash([]);
  },

  lens(ctx, w, h) {
    const lw = h * 0.016;
    const t = w / 2 - lw;
    ctx.beginPath();
    ctx.moveTo(0, -h / 2 + lw);
    ctx.quadraticCurveTo(t * 2, 0, 0, h / 2 - lw);
    ctx.quadraticCurveTo(-t * 2, 0, 0, -h / 2 + lw);
    ctx.closePath();
    ctx.fillStyle = GLASS(ctx, -t, 0, t, 0); ctx.fill(); strokeInk(ctx, lw * 1.4);
    ctx.beginPath(); ctx.moveTo(-t * 0.3, -h * 0.32); ctx.quadraticCurveTo(-t * 0.55, 0, -t * 0.3, h * 0.32);
    ctx.strokeStyle = 'rgba(255,255,255,0.9)'; ctx.lineWidth = lw * 1.5; ctx.stroke();
  },

  photodiode(ctx, w, h) {
    // detector head: dark body, steel can, glass window facing right with the sensor behind
    const lw = h * 0.025;
    rr(ctx, -w / 2 + lw, -h * 0.45, w * 0.32, h * 0.90, w * 0.06);
    ctx.fillStyle = DARK(ctx, -h * 0.45, h * 0.45); ctx.fill(); strokeInk(ctx, lw);
    rr(ctx, -w * 0.18, -h * 0.30, w * 0.42, h * 0.60, w * 0.05);
    ctx.fillStyle = STEEL(ctx, -h * 0.3, h * 0.3); ctx.fill(); strokeInk(ctx, lw);
    ctx.beginPath();
    ctx.moveTo(w * 0.24, -h * 0.22);
    ctx.quadraticCurveTo(w * 0.62, 0, w * 0.24, h * 0.22);
    ctx.closePath();
    ctx.fillStyle = GLASS(ctx, w * 0.24, 0, w * 0.45, 0); ctx.fill(); strokeInk(ctx, lw);
    rr(ctx, w * 0.10, -h * 0.12, w * 0.12, h * 0.24, w * 0.02);
    ctx.fillStyle = lin(ctx, 0, -h * 0.12, 0, h * 0.12, [[0, '#7c3aed'], [0.5, '#c4b5fd'], [1, '#4c1d95']]);
    ctx.fill(); strokeInk(ctx, lw * 0.6);
  },

  spectrumAnalyser(ctx, w, h) {
    const lw = h * 0.03;
    rr(ctx, -w / 2 + lw, -h / 2 + lw, w - 2 * lw, h - 2 * lw, h * 0.10);
    ctx.fillStyle = lin(ctx, 0, -h / 2, 0, h / 2, [[0, '#fbfbfc'], [1, '#c9ced5']]); ctx.fill(); strokeInk(ctx, lw);
    const sx = -w * 0.43;
    const sw = w * 0.50;
    rr(ctx, sx, -h * 0.34, sw, h * 0.68, h * 0.06);
    ctx.fillStyle = '#0b1220'; ctx.fill(); strokeInk(ctx, lw * 0.6);
    // a spectrum with one line
    ctx.beginPath();
    for (let i = 0; i <= 60; i++) {
      const t = i / 60;
      const x = sx + sw * (0.06 + 0.88 * t);
      const peak = 1 / (1 + ((t - 0.58) / 0.04) ** 2);
      const y = h * 0.24 - h * 0.08 * (1 - t) - h * 0.46 * peak;
      if (i === 0) ctx.moveTo(x, y); else ctx.lineTo(x, y);
    }
    ctx.strokeStyle = '#22d3ee'; ctx.lineWidth = lw * 0.8; ctx.stroke();
    // knob and keys
    ctx.beginPath(); ctx.arc(w * 0.33, 0, h * 0.16, 0, 2 * Math.PI);
    ctx.fillStyle = rad(ctx, w * 0.31, -h * 0.04, 0, h * 0.16, [[0, '#f3f5f7'], [1, '#7b828c']]); ctx.fill(); strokeInk(ctx, lw * 0.6);
    ctx.fillStyle = '#9aa1ab';
    for (let r = 0; r < 3; r++) for (let c = 0; c < 2; c++) ctx.fillRect(w * 0.12 + c * w * 0.06, -h * 0.28 + r * h * 0.20, w * 0.045, h * 0.12);
  },

  servo(ctx, w, h) {
    const lw = h * 0.03;
    ctx.beginPath(); ctx.moveTo(-w / 2 + lw, 0); ctx.lineTo(w / 2 - lw, -h / 2 + lw); ctx.lineTo(w / 2 - lw, h / 2 - lw); ctx.closePath();
    ctx.fillStyle = lin(ctx, -w / 2, -h / 2, w / 2, h / 2, [[0, '#f3f5f7'], [0.5, '#d7dce3'], [1, '#9aa1ab']]); ctx.fill(); strokeInk(ctx, lw);
    // feedback loop: an arrow going round
    const cx = w * 0.16;
    const r = h * 0.17;
    ctx.beginPath(); ctx.arc(cx, 0, r, -0.2 * Math.PI, 1.45 * Math.PI);
    ctx.strokeStyle = INK; ctx.lineWidth = lw * 1.1; ctx.stroke();
    const a = 1.45 * Math.PI;
    const tx = cx + r * Math.cos(a);
    const ty = r * Math.sin(a);
    ctx.beginPath(); ctx.moveTo(tx + h * 0.08, ty); ctx.lineTo(tx - h * 0.02, ty - h * 0.07); ctx.lineTo(tx - h * 0.02, ty + h * 0.07); ctx.closePath();
    ctx.fillStyle = INK; ctx.fill();
  },

  difference(ctx, w, h) {
    const lw = h * 0.03;
    const r = Math.min(w, h) / 2 - lw;
    ctx.beginPath(); ctx.arc(0, 0, r, 0, 2 * Math.PI);
    ctx.fillStyle = rad(ctx, -r * 0.3, -r * 0.35, r * 0.1, r * 1.2, [[0, '#ffffff'], [1, '#a3aab4']]); ctx.fill(); strokeInk(ctx, lw);
    ctx.fillStyle = INK; ctx.fillRect(-r * 0.5, -r * 0.07, r, r * 0.14);
  },

  signalGenerator(ctx, w, h) {
    const lw = h * 0.03;
    const r = Math.min(w, h) / 2 - lw;
    ctx.beginPath(); ctx.arc(0, 0, r, 0, 2 * Math.PI);
    ctx.fillStyle = rad(ctx, -r * 0.3, -r * 0.35, r * 0.1, r * 1.2, [[0, '#ffffff'], [1, '#a3aab4']]); ctx.fill(); strokeInk(ctx, lw);
    sine(ctx, -r * 0.6, r * 0.6, 0, r * 0.35);
    ctx.strokeStyle = '#b45309'; ctx.lineWidth = lw * 1.6; ctx.lineCap = 'round'; ctx.stroke();
  },

  hvAmplifier(ctx, w, h) {
    const lw = h * 0.03;
    ctx.beginPath(); ctx.moveTo(w / 2 - lw, 0); ctx.lineTo(-w / 2 + lw, -h / 2 + lw); ctx.lineTo(-w / 2 + lw, h / 2 - lw); ctx.closePath();
    ctx.fillStyle = lin(ctx, -w / 2, -h / 2, w / 2, h / 2, [[0, '#fef3c7'], [0.5, '#fcd34d'], [1, '#d97706']]); ctx.fill(); strokeInk(ctx, lw);
    // lightning bolt
    const s = h * 0.30;
    ctx.beginPath();
    ctx.moveTo(-w * 0.12 + s * 0.15, -s); ctx.lineTo(-w * 0.12 - s * 0.35, s * 0.1); ctx.lineTo(-w * 0.12 + s * 0.02, s * 0.1);
    ctx.lineTo(-w * 0.12 - s * 0.18, s); ctx.lineTo(-w * 0.12 + s * 0.42, -s * 0.18); ctx.lineTo(-w * 0.12 + s * 0.05, -s * 0.18); ctx.closePath();
    ctx.fillStyle = INK; ctx.fill();
  },

  aom(ctx, w, h) {
    const lw = h * 0.03;
    // crystal
    rr(ctx, -w * 0.42, -h * 0.16, w * 0.84, h * 0.60, h * 0.04);
    ctx.fillStyle = GLASS(ctx, -w * 0.42, -h * 0.16, w * 0.42, h * 0.44); ctx.fill(); strokeInk(ctx, lw);
    // acoustic wavefronts
    ctx.strokeStyle = 'rgba(59,130,246,0.45)'; ctx.lineWidth = lw * 0.7;
    for (let i = 0; i < 7; i++) { const x = -w * 0.33 + i * w * 0.11; ctx.beginPath(); ctx.moveTo(x, -h * 0.10); ctx.lineTo(x, h * 0.38); ctx.stroke(); }
    // piezo transducer and rf connector on top
    rr(ctx, -w * 0.30, -h * 0.30, w * 0.60, h * 0.14, h * 0.02);
    ctx.fillStyle = lin(ctx, 0, -h * 0.3, 0, -h * 0.16, [[0, '#fde68a'], [1, '#b45309']]); ctx.fill(); strokeInk(ctx, lw);
    rr(ctx, -w * 0.05, -h * 0.48, w * 0.10, h * 0.18, h * 0.02);
    ctx.fillStyle = STEEL(ctx, -h * 0.48, -h * 0.30); ctx.fill(); strokeInk(ctx, lw);
  },
};

/* ------------------------------------------------------------------------------------------ */
// flat line-art: one ink weight, plain fills
const F = { glass: '#dceaf7', steel: '#e5e7eb', dark: '#3b4250', amber: '#fcd34d', paper: '#ffffff' };
function fl(ctx, fill, lw) { if (fill) { ctx.fillStyle = fill; ctx.fill(); } strokeInk(ctx, lw); }

const FLAT = {
  laser(ctx, w, h, { tint = '#e0001b' } = {}) {
    const lw = h * 0.05;
    const bw = w * 0.82;
    ctx.beginPath(); ctx.rect(-w / 2 + lw, -h * 0.34, bw, h * 0.68); fl(ctx, F.dark, lw);
    // output nose
    ctx.beginPath(); ctx.rect(-w / 2 + lw + bw, -h * 0.14, w - 2 * lw - bw, h * 0.28); fl(ctx, F.steel, lw);
    // the beam inside, as a coloured line with an arrow
    ctx.beginPath(); ctx.moveTo(-w * 0.32, 0); ctx.lineTo(w * 0.22, 0);
    ctx.strokeStyle = tint; ctx.lineWidth = h * 0.09; ctx.lineCap = 'butt'; ctx.stroke();
    ctx.beginPath(); ctx.moveTo(w * 0.30, 0); ctx.lineTo(w * 0.18, -h * 0.11); ctx.lineTo(w * 0.18, h * 0.11); ctx.closePath();
    ctx.fillStyle = tint; ctx.fill();
  },
  diodeGreen(ctx, w, h, { tint = '#16a34a' } = {}) {
    const lw = h * 0.06;
    for (const dy of [-0.15, 0.15]) { ctx.beginPath(); ctx.moveTo(-w / 2 + lw, dy * h); ctx.lineTo(-w * 0.28, dy * h); strokeInk(ctx, lw); }
    ctx.beginPath(); ctx.rect(-w * 0.28, -h * 0.38, w * 0.08, h * 0.76); fl(ctx, F.steel, lw);
    ctx.beginPath(); ctx.rect(-w * 0.20, -h * 0.28, w * 0.48, h * 0.56); fl(ctx, F.steel, lw);
    ctx.beginPath(); ctx.moveTo(w * 0.28, -h * 0.18); ctx.lineTo(w * 0.40, -h * 0.18); ctx.lineTo(w * 0.40, h * 0.18); ctx.lineTo(w * 0.28, h * 0.18); fl(ctx, F.glass, lw);
    // the diode symbol on the can
    const cx = w * 0.04;
    ctx.beginPath(); ctx.moveTo(cx - h * 0.12, -h * 0.13); ctx.lineTo(cx + h * 0.10, 0); ctx.lineTo(cx - h * 0.12, h * 0.13); ctx.closePath();
    ctx.fillStyle = tint; ctx.fill();
    ctx.beginPath(); ctx.moveTo(cx + h * 0.10, -h * 0.13); ctx.lineTo(cx + h * 0.10, h * 0.13); ctx.strokeStyle = tint; ctx.lineWidth = lw; ctx.stroke();
  },
  mirror(ctx, w, h) {
    // the textbook mirror: a reflecting line with hatching on its back
    const lw = h * 0.022;
    const x = -w * 0.18;
    ctx.beginPath(); ctx.rect(x - w * 0.14, -h / 2 + lw, w * 0.28, h - 2 * lw); fl(ctx, F.glass, lw);
    ctx.beginPath(); ctx.moveTo(x - w * 0.14, -h / 2 + lw); ctx.lineTo(x - w * 0.14, h / 2 - lw);
    ctx.strokeStyle = INK; ctx.lineWidth = w * 0.10; ctx.stroke();
    ctx.beginPath();
    for (let y = -h / 2 + h * 0.06; y < h / 2 - h * 0.02; y += h * 0.085) { ctx.moveTo(x + w * 0.14, y); ctx.lineTo(w / 2 - lw, y + h * 0.07); }
    strokeInk(ctx, lw);
  },
  curvedMirror(ctx, w, h) {
    const lw = h * 0.022;
    const x = -w * 0.18;
    const sag = w * 0.16;
    ctx.beginPath();
    ctx.moveTo(x - w * 0.14, -h / 2 + lw);
    ctx.lineTo(x + w * 0.14, -h / 2 + lw); ctx.lineTo(x + w * 0.14, h / 2 - lw); ctx.lineTo(x - w * 0.14, h / 2 - lw);
    ctx.quadraticCurveTo(x - w * 0.14 + 2 * sag, 0, x - w * 0.14, -h / 2 + lw);
    fl(ctx, F.glass, lw);
    ctx.beginPath(); ctx.moveTo(x - w * 0.14, -h / 2 + lw); ctx.quadraticCurveTo(x - w * 0.14 + 2 * sag, 0, x - w * 0.14, h / 2 - lw);
    ctx.strokeStyle = INK; ctx.lineWidth = w * 0.10; ctx.stroke();
    ctx.beginPath();
    for (let y = -h / 2 + h * 0.06; y < h / 2 - h * 0.02; y += h * 0.085) { ctx.moveTo(x + w * 0.14, y); ctx.lineTo(w / 2 - lw, y + h * 0.07); }
    strokeInk(ctx, lw);
  },
  cube(ctx, w, h) {
    const lw = h * 0.045;
    const s = Math.min(w, h) - 2 * lw;
    ctx.beginPath(); ctx.rect(-s / 2, -s / 2, s, s); fl(ctx, F.glass, lw);
    ctx.beginPath(); ctx.moveTo(-s / 2, -s / 2); ctx.lineTo(s / 2, s / 2); strokeInk(ctx, lw * 1.2);
  },
  halfWave(ctx, w, h) {
    const lw = h * 0.02;
    ctx.beginPath(); ctx.rect(-w / 2 + lw, -h / 2 + lw, w - 2 * lw, h - 2 * lw); fl(ctx, F.amber, lw * 1.5);
    ctx.beginPath(); ctx.moveTo(0, -h * 0.42); ctx.lineTo(0, h * 0.42);
    ctx.setLineDash([h * 0.06, h * 0.05]); strokeInk(ctx, lw); ctx.setLineDash([]);
  },
  lens(ctx, w, h) {
    const lw = h * 0.022;
    const t = w / 2 - lw;
    ctx.beginPath(); ctx.moveTo(0, -h / 2 + lw); ctx.quadraticCurveTo(t * 2, 0, 0, h / 2 - lw); ctx.quadraticCurveTo(-t * 2, 0, 0, -h / 2 + lw); ctx.closePath();
    fl(ctx, F.glass, lw * 1.4);
    ctx.beginPath(); ctx.moveTo(0, -h * 0.42); ctx.lineTo(0, h * 0.42); ctx.strokeStyle = 'rgba(22,24,28,0.35)'; ctx.lineWidth = lw; ctx.stroke();
  },
  photodiode(ctx, w, h) {
    // the D-shaped detector of optics diagrams, flat face towards the light, leads behind
    const lw = h * 0.035;
    for (const dy of [-0.14, 0.14]) { ctx.beginPath(); ctx.moveTo(-w / 2 + lw, dy * h); ctx.lineTo(-w * 0.18, dy * h); strokeInk(ctx, lw); }
    ctx.beginPath();
    ctx.moveTo(w * 0.40, -h * 0.40); ctx.lineTo(w * 0.40, h * 0.40);
    ctx.bezierCurveTo(-w * 0.36, h * 0.40, -w * 0.36, -h * 0.40, w * 0.40, -h * 0.40);
    fl(ctx, F.dark, lw);
    ctx.beginPath(); ctx.moveTo(w * 0.40, -h * 0.30); ctx.lineTo(w * 0.40, h * 0.30); ctx.strokeStyle = '#a78bfa'; ctx.lineWidth = w * 0.10; ctx.stroke();
  },
  spectrumAnalyser(ctx, w, h) {
    const lw = h * 0.035;
    ctx.beginPath(); ctx.rect(-w / 2 + lw, -h / 2 + lw, w - 2 * lw, h - 2 * lw); fl(ctx, F.paper, lw);
    const sx = -w * 0.42;
    const sw = w * 0.50;
    ctx.beginPath(); ctx.rect(sx, -h * 0.32, sw, h * 0.64); fl(ctx, F.paper, lw * 0.8);
    ctx.beginPath();
    for (let i = 0; i <= 60; i++) {
      const t = i / 60;
      const x = sx + sw * (0.06 + 0.88 * t);
      const peak = 1 / (1 + ((t - 0.58) / 0.04) ** 2);
      const y = h * 0.22 - h * 0.06 * (1 - t) - h * 0.44 * peak;
      if (i === 0) ctx.moveTo(x, y); else ctx.lineTo(x, y);
    }
    strokeInk(ctx, lw * 0.8);
    for (const [x, y] of [[w * 0.18, -h * 0.12], [w * 0.32, -h * 0.12], [w * 0.18, h * 0.16], [w * 0.32, h * 0.16]]) {
      ctx.beginPath(); ctx.arc(x, y, h * 0.08, 0, 2 * Math.PI); fl(ctx, F.steel, lw * 0.8);
    }
  },
  servo(ctx, w, h) {
    const lw = h * 0.035;
    ctx.beginPath(); ctx.rect(-w / 2 + lw, -h * 0.34, w - 2 * lw, h * 0.68); fl(ctx, F.paper, lw);
    ctx.fillStyle = INK; ctx.font = `700 ${Math.round(h * 0.30)}px Arial, Helvetica, sans-serif`;
    ctx.textAlign = 'center'; ctx.textBaseline = 'middle'; ctx.fillText('PID', 0, h * 0.02);
    // output on the left
    ctx.beginPath(); ctx.moveTo(-w / 2 + lw, 0); ctx.lineTo(-w / 2 + lw + h * 0.10, -h * 0.08); ctx.lineTo(-w / 2 + lw + h * 0.10, h * 0.08); ctx.closePath(); ctx.fill();
  },
  difference(ctx, w, h) {
    const lw = h * 0.045;
    const r = Math.min(w, h) / 2 - lw;
    ctx.beginPath(); ctx.arc(0, 0, r, 0, 2 * Math.PI); fl(ctx, F.paper, lw);
    ctx.beginPath(); ctx.moveTo(-r * 0.5, 0); ctx.lineTo(r * 0.5, 0); strokeInk(ctx, lw * 1.6);
  },
  signalGenerator(ctx, w, h) {
    const lw = h * 0.045;
    ctx.beginPath(); ctx.rect(-w / 2 + lw, -h * 0.36, w - 2 * lw, h * 0.72); fl(ctx, F.paper, lw);
    sine(ctx, -w * 0.32, w * 0.32, 0, h * 0.20, 1.5);
    strokeInk(ctx, lw * 1.2);
  },
  hvAmplifier(ctx, w, h) {
    const lw = h * 0.035;
    ctx.beginPath(); ctx.moveTo(w / 2 - lw, 0); ctx.lineTo(-w / 2 + lw, -h / 2 + lw); ctx.lineTo(-w / 2 + lw, h / 2 - lw); ctx.closePath();
    fl(ctx, F.paper, lw);
    ctx.fillStyle = INK; ctx.font = `700 ${Math.round(h * 0.24)}px Arial, Helvetica, sans-serif`;
    ctx.textAlign = 'center'; ctx.textBaseline = 'middle'; ctx.fillText('HV', -w * 0.14, h * 0.02);
  },
  aom(ctx, w, h) {
    const lw = h * 0.04;
    ctx.beginPath(); ctx.rect(-w * 0.42, -h * 0.14, w * 0.84, h * 0.58); fl(ctx, F.glass, lw);
    ctx.beginPath(); ctx.rect(-w * 0.30, -h * 0.30, w * 0.60, h * 0.16); fl(ctx, F.amber, lw);
    ctx.beginPath(); ctx.moveTo(0, -h * 0.30); ctx.lineTo(0, -h * 0.47); strokeInk(ctx, lw);
    ctx.beginPath();
    for (let i = 0; i < 6; i++) { const x = -w * 0.30 + i * w * 0.12; ctx.moveTo(x, -h * 0.06); ctx.lineTo(x, h * 0.36); }
    ctx.strokeStyle = 'rgba(22,24,28,0.45)'; ctx.lineWidth = lw * 0.6; ctx.setLineDash([h * 0.05, h * 0.04]); ctx.stroke(); ctx.setLineDash([]);
  },
};

export const ICON_STYLES = { shaded: SHADED, flat: FLAT };

/** Draws icon `name` of `style` in a w × h box centred on the origin of the current transform. */
export function drawOpticsIcon(ctx, style, name, w, h, options = {}) {
  const set = ICON_STYLES[style];
  const draw = set && set[name];
  if (!draw) return false;
  ctx.save();
  draw(ctx, w, h, options);
  ctx.restore();
  return true;
}
