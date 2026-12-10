/**
 * The levibots brand: the logo, |levibots⟩, drawn by docs/brand/make_levibots_logo.py in levisim's
 * own font and style (brand/levibots_logo_{light,dark}.svg: the focus-v at the x-height with its
 * trapped pearl, the pearl dots of the i, the red cursor, and a robot's head for the 'o'), put on a
 * canvas by drawLevibotsLogo (a drawn stand-in until the SVG has loaded); and two stickers for each
 * lab's robot, for the back of the monitor: a die-cut round badge with the robot's emblem, and a
 * rectangular label with its name in a ket. Both stickers end the name with levisim's red cursor.
 * Used by the levibots dock's sign (shared/robot_shelf.js), the character select (ux/robot.js)
 * and the monitor's back (shared/monitor_screen.js).
 */

/** Each lab's robot: its name, its accent (as in ux/robot_script.js), and a motto for its label. */
export const LEVIBOT_CARDS = {
  free_space_tweezer: { name: 'Freida', accent: '#ff7a1a', motto: 'FREEDOM IS A TRAP', lab: 'FREE-SPACE TWEEZER' },
  coherent_scattering_cavity: { name: 'Ali', accent: '#f2b705', motto: 'KEEPS YOU IN LINE', lab: 'CS CAVITY' },
  paul_trap: { name: 'Quentin', accent: '#38e1ff', motto: 'MIND THE MICROMOTION', lab: 'PAUL TRAP' },
  magnetic_trap: { name: 'Magnus', accent: '#3dff7a', motto: 'POLES APART', lab: 'MAGNETIC TRAP' },
  two_tone_entanglement: { name: 'Anti & Stokes', accent: '#b04dff', motto: 'COLD · HOT · CORRELATED', lab: 'TWO-TONE' },
  dark_focus_tweezer: { name: 'Nyx', accent: '#ff4d6d', motto: 'NIGHT VISIONARY', lab: 'DARK FOCUS' },
};

const MONO = '"DejaVu Sans Mono", "JetBrains Mono", "SF Mono", ui-monospace, Menlo, Consolas, monospace';
/** levisim's red: the laser, and the cursor at the end of a name */
export const CURSOR_RED = '#e8452c';

/** The logo's files (docs/brand/make_levibots_logo.py writes them), for <img> and for canvases. */
export const LEVIBOTS_LOGO_URLS = {
  light: new URL('../brand/levibots_logo_light.svg', import.meta.url).href,
  dark: new URL('../brand/levibots_logo_dark.svg', import.meta.url).href,
};
const logoImages = {};
const logoWaiting = [];
function loadLogos() {
  if (typeof Image === 'undefined' || typeof document === 'undefined' || logoImages.dark) return;
  for (const [k, url] of Object.entries(LEVIBOTS_LOGO_URLS)) {
    const img = new Image();
    img.onload = () => {
      img.ready = true;
      if (Object.values(logoImages).every(i => i.ready)) logoWaiting.splice(0).forEach(fn => { try { fn(); } catch (e) { /* a canvas that is gone */ } });
    };
    img.src = url;
    logoImages[k] = img;
  }
}
/** Calls fn once the logo's SVGs have loaded (canvases drawn before then redraw with it). */
export function whenLevibotsLogoReady(fn) {
  loadLogos();
  if (logoImages.dark && Object.values(logoImages).every(i => i.ready)) fn();
  else logoWaiting.push(fn);
}
const SANS = 'Arial, Helvetica, sans-serif';

/** levisim's tweezer 'v': a red cone narrowing to its focus, with a pearl trapped there. */
function drawV(ctx, x, base, h) {
  const w = h * 0.86;
  const g = ctx.createLinearGradient(0, base, 0, base - h);
  g.addColorStop(0, '#e8452c');
  g.addColorStop(1, '#f07a62');
  ctx.fillStyle = g;
  const t = w * 0.26;   // the arms' width
  ctx.beginPath();
  ctx.moveTo(x - w / 2, base - h);
  ctx.lineTo(x - w / 2 + t, base - h);
  ctx.lineTo(x, base - h * 0.2);
  ctx.lineTo(x + w / 2 - t, base - h);
  ctx.lineTo(x + w / 2, base - h);
  ctx.lineTo(x + w * 0.12, base);
  ctx.lineTo(x - w * 0.12, base);
  ctx.closePath();
  ctx.fill();
  const r = h * 0.16;
  const glow = ctx.createRadialGradient(x, base - r * 0.9, 0, x, base - r * 0.9, r * 2.6);
  glow.addColorStop(0, 'rgba(255, 200, 180, 0.55)');
  glow.addColorStop(1, 'rgba(255, 120, 90, 0)');
  ctx.fillStyle = glow;
  ctx.beginPath(); ctx.arc(x, base - r * 0.9, r * 2.6, 0, 2 * Math.PI); ctx.fill();
  const pearl = ctx.createRadialGradient(x - r * 0.35, base - r * 1.25, r * 0.05, x, base - r * 0.9, r);
  pearl.addColorStop(0, '#ffffff');
  pearl.addColorStop(1, '#d9dee5');
  ctx.fillStyle = pearl;
  ctx.beginPath(); ctx.arc(x, base - r * 0.9, r, 0, 2 * Math.PI); ctx.fill();
}

/** The robot's head that stands for the 'o': a rounded visor with two eyes, and an antenna. */
function drawBotHead(ctx, x, base, h, { ink, eye = '#38e1ff', led = '#ff4d6d' }) {
  const w = h * 0.86, hh = h * 0.84;
  const top = base - hh;
  ctx.fillStyle = ink;
  const r = hh * 0.34;
  ctx.beginPath();
  ctx.moveTo(x - w / 2 + r, top);
  ctx.arcTo(x + w / 2, top, x + w / 2, base, r);
  ctx.arcTo(x + w / 2, base, x - w / 2, base, r);
  ctx.arcTo(x - w / 2, base, x - w / 2, top, r);
  ctx.arcTo(x - w / 2, top, x + w / 2, top, r);
  ctx.closePath();
  ctx.fill();
  // the visor
  ctx.fillStyle = '#0a1220';
  const vw = w * 0.74, vh = hh * 0.44, vy = top + hh * 0.24;
  ctx.beginPath();
  ctx.moveTo(x - vw / 2 + vh / 2, vy);
  ctx.arcTo(x + vw / 2, vy, x + vw / 2, vy + vh, vh / 2);
  ctx.arcTo(x + vw / 2, vy + vh, x - vw / 2, vy + vh, vh / 2);
  ctx.arcTo(x - vw / 2, vy + vh, x - vw / 2, vy, vh / 2);
  ctx.arcTo(x - vw / 2, vy, x + vw / 2, vy, vh / 2);
  ctx.closePath();
  ctx.fill();
  ctx.fillStyle = eye;
  for (const s of [-1, 1]) { ctx.beginPath(); ctx.arc(x + s * vw * 0.22, vy + vh / 2, vh * 0.26, 0, 2 * Math.PI); ctx.fill(); }
  // the antenna, with its LED
  ctx.strokeStyle = ink;
  ctx.lineWidth = Math.max(2, h * 0.07);
  ctx.beginPath(); ctx.moveTo(x, top); ctx.lineTo(x, top - h * 0.24); ctx.stroke();
  ctx.fillStyle = led;
  ctx.beginPath(); ctx.arc(x, top - h * 0.28, h * 0.08, 0, 2 * Math.PI); ctx.fill();
}

/**
 * Draws the levibots logo centred at (cx, cy), `height` tall (the ket's), on a dark ground when
 * `dark` (light letters) or a light one: |le v ib (head) ts █⟩. Returns its width.
 */
export function drawLevibotsLogo(ctx, cx, cy, height, { dark = true, cursor = true } = {}) {
  loadLogos();
  const img = logoImages[dark ? 'dark' : 'light'];
  if (img && img.ready && img.naturalWidth && typeof ctx.drawImage === 'function') {
    const w = height * img.naturalWidth / img.naturalHeight;
    ctx.drawImage(img, cx - w / 2, cy - height / 2, w, height);
    return w;
  }
  const ink = dark ? '#eceef1' : '#1c2230';
  const ketInk = '#7d838b';
  const size = height * 0.42;            // the letters' x-height-ish font size
  ctx.save();
  ctx.font = `800 ${size}px ${MONO}`;
  ctx.textBaseline = 'alphabetic';
  ctx.textAlign = 'left';
  const adv = ctx.measureText('m').width || size * 0.6;
  // glyphs: letters as text, 'v' and 'o' drawn
  const glyphs = ['l', 'e', 'V', 'i', 'b', 'O', 't', 's'];
  const gap = adv * 0.04;
  const wordW = glyphs.length * (adv + gap) + (cursor ? adv * 0.8 : 0);
  const ketPad = adv * 0.5;
  const totalW = ketPad + wordW + adv * 0.3 + adv * 0.6;
  const x0 = cx - totalW / 2;
  const base = cy + size * 0.36;
  // the ket: a bar, and an angle on the right
  ctx.strokeStyle = ketInk;
  ctx.lineWidth = Math.max(2, height * 0.022);
  ctx.lineJoin = 'miter';
  ctx.beginPath();
  ctx.moveTo(x0, cy - height / 2); ctx.lineTo(x0, cy + height / 2);
  const xr = x0 + totalW - adv * 0.6;
  ctx.moveTo(xr, cy - height / 2); ctx.lineTo(xr + adv * 0.6, cy); ctx.lineTo(xr, cy + height / 2);
  ctx.stroke();
  let x = x0 + ketPad;
  for (const ch of glyphs) {
    const mid = x + adv / 2;
    // the v and the head stand at the x-height, as levisim's v does: no taller than the e
    if (ch === 'V') drawV(ctx, mid, base, size * 0.55);
    else if (ch === 'O') drawBotHead(ctx, mid, base, size * 0.55, { ink });
    else {
      ctx.fillStyle = ink;
      ctx.fillText(ch, x, base);
      if (ch === 'i') {
        // the i's dot is a trapped pearl, as in levisim's logo
        const r = size * 0.09;
        const py = base - size * 0.86;
        const halo = ctx.createRadialGradient(mid, py, 0, mid, py, r * 3.2);
        halo.addColorStop(0, 'rgba(255, 210, 190, 0.5)');
        halo.addColorStop(1, 'rgba(255, 150, 120, 0)');
        ctx.fillStyle = halo;
        ctx.beginPath(); ctx.arc(mid, py, r * 3.2, 0, 2 * Math.PI); ctx.fill();
      }
    }
    x += adv + gap;
  }
  if (cursor) {
    ctx.fillStyle = CURSOR_RED;
    ctx.fillRect(x + adv * 0.08, base - size * 0.55, adv * 0.5, size * 0.55);
  }
  ctx.restore();
  return totalW;
}

/** The emblem of a lab's robot in a circle of radius r centred at the origin. */
export function drawBotEmblem(ctx, lab, r) {
  const c = LEVIBOT_CARDS[lab];
  const A = c ? c.accent : '#94a3b8';
  ctx.save();
  ctx.lineCap = 'round';
  ctx.lineJoin = 'round';
  const k = r / 100;
  ctx.scale(k, k);
  const circle = (x, y, rr, fill) => { ctx.fillStyle = fill; ctx.beginPath(); ctx.arc(x, y, rr, 0, 2 * Math.PI); ctx.fill(); };
  if (lab === 'free_space_tweezer') {
    // Freida: a white dome head behind orange laser goggles, a cyan camera eye
    circle(0, 8, 62, '#eef1f4');
    ctx.fillStyle = A;
    ctx.beginPath(); ctx.ellipse(0, 0, 70, 24, 0, 0, 2 * Math.PI); ctx.fill();
    ctx.fillStyle = 'rgba(255,255,255,0.35)';
    ctx.beginPath(); ctx.ellipse(-22, -7, 22, 6, -0.2, 0, 2 * Math.PI); ctx.fill();
    circle(0, 0, 15, '#0a1220'); circle(0, 0, 8, '#38e1ff');
    ctx.strokeStyle = '#1c2230'; ctx.lineWidth = 5;
    ctx.beginPath(); ctx.moveTo(16, -52); ctx.lineTo(26, -82); ctx.stroke();
    circle(27, -86, 8, '#ff4d6d');
  } else if (lab === 'coherent_scattering_cavity') {
    // Ali: a yellow gantry beam with a hook, lowering a round mirror mount
    ctx.fillStyle = A; ctx.fillRect(-78, -66, 156, 22);
    ctx.fillStyle = '#1c2230';
    for (let i = -3; i <= 3; i++) { ctx.beginPath(); ctx.moveTo(i * 22 - 8, -66); ctx.lineTo(i * 22 + 4, -66); ctx.lineTo(i * 22 - 4, -44); ctx.lineTo(i * 22 - 16, -44); ctx.fill(); }
    ctx.strokeStyle = '#9aa3ad'; ctx.lineWidth = 4;
    ctx.beginPath(); ctx.moveTo(0, -44); ctx.lineTo(0, 0); ctx.stroke();
    ctx.strokeStyle = '#d7a852'; ctx.lineWidth = 7;
    ctx.beginPath(); ctx.arc(0, 32, 34, 0, 2 * Math.PI); ctx.stroke();
    const m = ctx.createRadialGradient(-10, 22, 2, 0, 32, 30);
    m.addColorStop(0, '#ffffff'); m.addColorStop(1, '#9fb4c8');
    circle(0, 32, 27, m);
    ctx.strokeStyle = '#ff2a3a'; ctx.lineWidth = 5;
    ctx.beginPath(); ctx.moveTo(-90, 32); ctx.lineTo(-30, 32); ctx.stroke();
  } else if (lab === 'paul_trap') {
    // Quentin: the four golden rods seen end on, and the glowing particle between them
    for (const [x, y] of [[-40, -40], [40, -40], [-40, 40], [40, 40]]) {
      const g = ctx.createRadialGradient(x - 8, y - 8, 2, x, y, 26);
      g.addColorStop(0, '#fff3c4'); g.addColorStop(0.5, '#e0b04a'); g.addColorStop(1, '#8a6417');
      circle(x, y, 24, g);
    }
    const p = ctx.createRadialGradient(0, 0, 0, 0, 0, 26);
    p.addColorStop(0, '#ffffff'); p.addColorStop(0.3, A); p.addColorStop(1, 'rgba(56, 225, 255, 0)');
    circle(0, 0, 26, p);
    ctx.strokeStyle = A; ctx.lineWidth = 4;
    ctx.beginPath(); ctx.ellipse(0, 0, 20, 8, Math.PI / 4, 0, 2 * Math.PI); ctx.stroke();
  } else if (lab === 'magnetic_trap') {
    // Magnus: a horseshoe magnet, red north and blue south, with green field lines and a bead
    ctx.strokeStyle = A; ctx.lineWidth = 4;
    for (const h of [40, 62, 84]) { ctx.beginPath(); ctx.moveTo(-34, -30); ctx.bezierCurveTo(-34 - h * 0.4, -30 - h, 34 + h * 0.4, -30 - h, 34, -30); ctx.stroke(); }
    ctx.lineWidth = 30; ctx.lineCap = 'butt';
    ctx.strokeStyle = '#d8262b';
    ctx.beginPath(); ctx.moveTo(-34, -30); ctx.lineTo(-34, 22); ctx.arc(0, 22, 34, Math.PI, Math.PI / 2, true); ctx.stroke();
    ctx.strokeStyle = '#2457d6';
    ctx.beginPath(); ctx.arc(0, 22, 34, Math.PI / 2, 0, true); ctx.lineTo(34, -30); ctx.stroke();
    ctx.fillStyle = '#f2f4f7'; ctx.fillRect(-49, -48, 30, 18); ctx.fillRect(19, -48, 30, 18);
    ctx.fillStyle = '#1c2230'; ctx.font = `800 16px ${SANS}`; ctx.textAlign = 'center'; ctx.textBaseline = 'middle';
    ctx.fillText('N', -34, -39); ctx.fillText('S', 34, -39);
    const b = ctx.createRadialGradient(0, -12, 0, 0, -12, 16);
    b.addColorStop(0, '#ffffff'); b.addColorStop(1, 'rgba(125, 255, 176, 0)');
    circle(0, -12, 16, b);
  } else if (lab === 'two_tone_entanglement') {
    // Anti & Stokes: red Anti with a snowflake (the cold one) and blue Stokes with a flame (the hot one)
    circle(-38, 14, 36, '#c8323c'); circle(38, 14, 36, '#2f5fd6');
    for (const s of [-1, 1]) { ctx.fillStyle = '#0a1220'; ctx.fillRect(s * 38 - 22, 4, 44, 18); ctx.fillStyle = '#7ff3ff'; circle(s * 38 - 9, 13, 4, '#7ff3ff'); circle(s * 38 + 9, 13, 4, '#7ff3ff'); }
    ctx.strokeStyle = '#d6f3ff'; ctx.lineWidth = 4;
    for (let i = 0; i < 3; i++) { const a = i * Math.PI / 3; ctx.beginPath(); ctx.moveTo(-38 - 16 * Math.cos(a), -44 - 16 * Math.sin(a)); ctx.lineTo(-38 + 16 * Math.cos(a), -44 + 16 * Math.sin(a)); ctx.stroke(); }
    const f = ctx.createLinearGradient(0, -24, 0, -78);
    f.addColorStop(0, '#ff3b1a'); f.addColorStop(0.5, '#ffd23a'); f.addColorStop(1, '#fff4c2');
    ctx.fillStyle = f;
    ctx.beginPath(); ctx.moveTo(24, -24); ctx.bezierCurveTo(18, -46, 30, -52, 34, -78); ctx.bezierCurveTo(42, -58, 56, -46, 52, -24); ctx.closePath(); ctx.fill();
    ctx.strokeStyle = '#b04dff'; ctx.lineWidth = 5;
    ctx.beginPath(); ctx.moveTo(-6, 52); ctx.bezierCurveTo(-2, 40, 2, 64, 6, 52); ctx.stroke();
  } else if (lab === 'dark_focus_tweezer') {
    // Nyx: an owl's face, two red-ringed bottle-beam eyes, ear tufts and a brass beak
    ctx.fillStyle = '#26304a';
    ctx.beginPath(); ctx.ellipse(0, 6, 78, 70, 0, 0, 2 * Math.PI); ctx.fill();
    ctx.beginPath(); ctx.moveTo(-70, -26); ctx.lineTo(-58, -92); ctx.lineTo(-30, -52); ctx.fill();
    ctx.beginPath(); ctx.moveTo(70, -26); ctx.lineTo(58, -92); ctx.lineTo(30, -52); ctx.fill();
    for (const s of [-1, 1]) {
      circle(s * 32, 0, 28, '#05080c');
      ctx.strokeStyle = A; ctx.lineWidth = 8; ctx.beginPath(); ctx.arc(s * 32, 0, 18, 0, 2 * Math.PI); ctx.stroke();
      circle(s * 32, 0, 5, '#ffffff');
    }
    ctx.fillStyle = '#d7a852';
    ctx.beginPath(); ctx.moveTo(-9, 26); ctx.lineTo(9, 26); ctx.lineTo(0, 46); ctx.closePath(); ctx.fill();
  }
  ctx.restore();
}

/** levisim's red block cursor, w by h, its top-left at (x, y); with a dark rim when `rim`. */
function drawCursor(ctx, x, y, w, h, rim = true) {
  if (rim) { ctx.fillStyle = '#0b1018'; ctx.fillRect(x - 1.5, y - 1.5, w + 3, h + 3); }
  ctx.fillStyle = CURSOR_RED;
  ctx.fillRect(x, y, w, h);
}

/** Sticker style A for `lab`'s robot: a round die-cut badge, its emblem, and its name on a ribbon. */
export function drawBotBadge(ctx, lab, r) {
  const c = LEVIBOT_CARDS[lab];
  if (!c) return;
  ctx.save();
  const bg = ctx.createRadialGradient(0, -r * 0.3, r * 0.1, 0, 0, r);
  bg.addColorStop(0, '#1c2638');
  bg.addColorStop(1, '#0b1018');
  ctx.fillStyle = bg;
  ctx.beginPath(); ctx.arc(0, 0, r, 0, 2 * Math.PI); ctx.fill();
  ctx.strokeStyle = c.accent;
  ctx.lineWidth = r * 0.07;
  ctx.beginPath(); ctx.arc(0, 0, r * 0.93, 0, 2 * Math.PI); ctx.stroke();
  ctx.save();
  ctx.translate(0, -r * 0.08);
  drawBotEmblem(ctx, lab, r * 0.62);
  ctx.restore();
  // the ribbon with the name
  const rw = r * 1.7, rh = r * 0.36, ry = r * 0.5;
  ctx.fillStyle = c.accent;
  ctx.beginPath();
  ctx.moveTo(-rw / 2, ry); ctx.lineTo(rw / 2, ry); ctx.lineTo(rw / 2 - rh * 0.3, ry + rh / 2); ctx.lineTo(rw / 2, ry + rh);
  ctx.lineTo(-rw / 2, ry + rh); ctx.lineTo(-rw / 2 + rh * 0.3, ry + rh / 2); ctx.closePath();
  ctx.fill();
  ctx.fillStyle = '#0b1018';
  ctx.textAlign = 'center';
  ctx.textBaseline = 'middle';
  let fs = rh * 0.62;
  ctx.font = `900 ${fs}px ${SANS}`;
  const nameW = () => ctx.measureText(c.name.toUpperCase()).width + fs * 0.75;
  while (fs > 8 && nameW() > rw * 0.78) { fs -= 1; ctx.font = `900 ${fs}px ${SANS}`; }
  // the name, then levisim's red cursor (with a dark rim, so it holds on a red or orange ribbon)
  const tw = ctx.measureText(c.name.toUpperCase()).width;
  const x0 = -(tw + fs * 0.75) / 2;
  ctx.textAlign = 'left';
  ctx.fillText(c.name.toUpperCase(), x0, ry + rh / 2 + 1);
  drawCursor(ctx, x0 + tw + fs * 0.15, ry + rh / 2 - fs * 0.36, fs * 0.5, fs * 0.72);
  ctx.restore();
}

/** Sticker style B for `lab`'s robot: a label with its name in a ket, its lab and its motto. */
export function drawBotLabel(ctx, lab, w, h) {
  const c = LEVIBOT_CARDS[lab];
  if (!c) return;
  ctx.save();
  ctx.beginPath();
  ctx.rect(-w / 2, -h / 2, w, h);
  ctx.clip();
  ctx.fillStyle = '#f5f1e6';
  ctx.fillRect(-w / 2, -h / 2, w, h);
  // a strip in the robot's colour, with hazard stripes, along the top
  const sh = h * 0.2;
  ctx.fillStyle = c.accent;
  ctx.fillRect(-w / 2, -h / 2, w, sh);
  ctx.fillStyle = 'rgba(11, 16, 24, 0.85)';
  for (let x = -w / 2 - sh; x < w / 2 + sh; x += sh * 0.9) {
    ctx.beginPath(); ctx.moveTo(x, -h / 2 + sh); ctx.lineTo(x + sh * 0.45, -h / 2 + sh); ctx.lineTo(x + sh * 0.9, -h / 2); ctx.lineTo(x + sh * 0.45, -h / 2); ctx.fill();
  }
  ctx.fillStyle = '#0b1018';
  ctx.textAlign = 'left';
  ctx.textBaseline = 'middle';
  let hs = h * 0.11;
  ctx.font = `800 ${hs}px ${SANS}`;
  const head = `levibot · ${c.lab}`;
  while (hs > 7 && ctx.measureText(head).width > w * 0.94 - h * 0.7) { hs -= 0.5; ctx.font = `800 ${hs}px ${SANS}`; }
  ctx.fillText(head, -w / 2 + w * 0.06, -h / 2 + sh + h * 0.12);
  // the name in a ket, as in the logo
  // the name in a ket with levisim's red cursor before the ⟩: |freida█⟩
  let fs = h * 0.3;
  ctx.font = `800 ${fs}px ${MONO}`;
  const text = c.name.toLowerCase().replace(/ & /g, '&');
  const textRoom = w * 0.88 - h * 0.66;   // from the left margin to the emblem
  const width = () => ctx.measureText(`|${text}`).width + fs * 0.62 + ctx.measureText('⟩').width;
  while (fs > 10 && width() > textRoom) { fs -= 1; ctx.font = `800 ${fs}px ${MONO}`; }
  const x0 = -w / 2 + w * 0.06;
  ctx.fillStyle = '#1c2230';
  ctx.fillText(`|${text}`, x0, h * 0.08);
  const xc = x0 + ctx.measureText(`|${text}`).width + fs * 0.06;
  drawCursor(ctx, xc, h * 0.08 - fs * 0.3, fs * 0.46, fs * 0.6, false);
  ctx.fillStyle = '#1c2230';
  ctx.fillText('⟩', xc + fs * 0.56, h * 0.08);
  // the motto, made to fit beside the emblem
  ctx.fillStyle = c.accent;
  let ms = h * 0.1;
  ctx.font = `800 ${ms}px ${SANS}`;
  while (ms > 6 && ctx.measureText(c.motto).width > textRoom) { ms -= 0.5; ctx.font = `800 ${ms}px ${SANS}`; }
  ctx.fillText(c.motto, x0, h * 0.34);
  // the emblem on the right
  ctx.save();
  ctx.translate(w / 2 - h * 0.36, h * 0.08);
  ctx.fillStyle = '#0b1018';
  ctx.beginPath(); ctx.arc(0, 0, h * 0.3, 0, 2 * Math.PI); ctx.fill();
  drawBotEmblem(ctx, lab, h * 0.22);
  ctx.restore();
  ctx.restore();
}
