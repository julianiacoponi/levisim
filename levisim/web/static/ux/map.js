// UX option "map": a map of one figure of merit over two of the lab's parameters, with the
// operating point drawn on it. Dragging the point moves both controls of the lab at once.
import { MAPS } from './content.js';
import { control, controlRange, dockPanel, el, fmt, isLight, onUpdate, setControl, telemetry } from './core.js';
import { linearTicks } from '../shared/plot_axes.js';
import { enableRichText } from '../shared/rich_text.js';

const NX = 44;
const NY = 30;
const CSS_W = 324;
const CSS_H = 252;
const MARGIN = { left: 46, right: 58, top: 12, bottom: 36 };
const CHUNK_MS = 10;

// colour stops of the two palettes (dark to bright; cold to warm)
const PALETTES = {
  sequential: [[13, 8, 56], [62, 20, 118], [130, 34, 129], [198, 62, 104], [245, 125, 65], [252, 211, 110]],
  diverging: [[33, 72, 160], [112, 160, 214], [236, 236, 232], [228, 138, 106], [170, 30, 44]],
};

function paletteColour(stops, t) {
  const u = Math.min(1, Math.max(0, t)) * (stops.length - 1);
  const i = Math.min(stops.length - 2, Math.floor(u));
  const f = u - i;
  const c = stops[i].map((v, k) => Math.round(v + f * (stops[i + 1][k] - v)));
  return `rgb(${c[0]},${c[1]},${c[2]})`;
}

export function attach(lab) {
  const maps = MAPS[lab.key] || [];
  const { body } = dockPanel({ id: 'map', title: 'Operating-point map', tag: 'drag the point' });
  if (!maps.length) {
    body.append(el('p', 'ux-note', 'No map is defined for this lab.'));
    return { maps };
  }

  const select = el('select', 'ux-select');
  maps.forEach((m, i) => {
    const opt = el('option', '', m.title);
    opt.value = String(i);
    select.appendChild(opt);
  });
  const canvas = el('canvas', 'ux-map-canvas');
  const readout = el('div', 'ux-map-readout');
  const blurb = el('p', 'ux-note');
  body.append(select, canvas, readout, blurb);

  const dpr = Math.min(2, window.devicePixelRatio || 1);
  canvas.width = Math.round(CSS_W * dpr);
  canvas.height = Math.round(CSS_H * dpr);
  canvas.style.aspectRatio = `${CSS_W} / ${CSS_H}`;
  const ctx = enableRichText(canvas.getContext('2d'));

  const view = {
    def: maps[0],
    values: new Float64Array(NX * NY).fill(NaN),
    bad: new Uint8Array(NX * NY),
    known: new Uint8Array(NX * NY),
    order: [],        // cells in the order they are computed: every other one first, then the rest
    next: 0,
    done: false,
    key: '',
    vMin: 0, vMax: 1,
    timer: null,
    dragging: false,
  };

  const axis = (a) => {
    const r = controlRange(a.control);
    return { min: a.min ?? r.min, max: a.max ?? r.max, value: r.value };
  };
  const plot = () => ({ x: MARGIN.left, y: MARGIN.top, w: CSS_W - MARGIN.left - MARGIN.right, h: CSS_H - MARGIN.top - MARGIN.bottom });

  /** Parameters of the lab with the two mapped controls put at (xv, yv). */
  const paramsAt = (xv, yv) => {
    const p = { ...lab.state.params };
    view.def.x.set(p, xv);
    view.def.y.set(p, yv);
    return p;
  };

  // The map depends on every parameter except the two it spans: this key changes when it must be redone
  const mapKey = () => {
    const ax = axis(view.def.x);
    const ay = axis(view.def.y);
    return `${view.def.id}|${JSON.stringify(paramsAt(ax.min, ay.min))}`;
  };

  for (const coarse of [true, false]) {
    for (let j = 0; j < NY; j++) {
      for (let i = 0; i < NX; i++) {
        if ((i % 2 === 0 && j % 2 === 0) === coarse) view.order.push(j * NX + i);
      }
    }
  }

  const computeChunk = () => {
    view.timer = null;
    const ax = axis(view.def.x);
    const ay = axis(view.def.y);
    const t0 = performance.now();
    while (view.next < view.order.length && performance.now() - t0 < CHUNK_MS) {
      const k = view.order[view.next];
      const i = k % NX;
      const j = (k - i) / NX;
      const xv = ax.min + ((i + 0.5) / NX) * (ax.max - ax.min);
      const yv = ay.min + ((j + 0.5) / NY) * (ay.max - ay.min);
      let v = NaN;
      let bad = 0;
      try {
        const tel = lab.compute({ ...paramsAt(xv, yv), num_points: 24, num_sweep: 8 }).telemetry;
        bad = view.def.bad && view.def.bad(tel) ? 1 : 0;
        v = view.def.value(tel);
      } catch (_) {
        bad = 1;
      }
      view.values[k] = Number.isFinite(v) ? v : NaN;
      view.bad[k] = bad;
      view.known[k] = 1;
      view.next += 1;
    }
    view.done = view.next >= view.order.length;
    rescale();
    draw();
    if (!view.done) view.timer = setTimeout(computeChunk, 0);
  };

  // A cell not computed yet is shown with the value of the coarse cell that covers it (-1 if none)
  const cellSource = (i, j) => {
    const k = j * NX + i;
    if (view.known[k]) return k;
    const parent = (j - (j % 2)) * NX + (i - (i % 2));
    return view.known[parent] ? parent : -1;
  };

  const rescale = () => {
    if (view.def.range) { [view.vMin, view.vMax] = view.def.range; return; }
    let lo = Infinity;
    let hi = -Infinity;
    for (let k = 0; k < NX * NY; k++) {
      const v = view.values[k];
      if (!view.known[k] || view.bad[k] || !Number.isFinite(v)) continue;
      if (v < lo) lo = v;
      if (v > hi) hi = v;
    }
    if (!(hi > lo)) { hi = Number.isFinite(lo) ? lo + 1 : 1; lo = Number.isFinite(lo) ? lo : 0; }
    if (view.def.palette === 'diverging') { const m = Math.max(Math.abs(lo), Math.abs(hi)); lo = -m; hi = m; }
    view.vMin = lo;
    view.vMax = hi;
  };

  const restart = () => {
    if (view.timer) clearTimeout(view.timer);
    view.next = 0;
    view.done = false;
    view.values.fill(NaN);
    view.bad.fill(0);
    view.known.fill(0);
    view.key = mapKey();
    view.timer = setTimeout(computeChunk, 0);
  };

  const draw = () => {
    const light = isLight();
    const ink = light ? '#15181d' : '#e2e8f0';
    const faint = light ? 'rgba(17,20,24,0.55)' : 'rgba(226,232,240,0.6)';
    const stops = PALETTES[view.def.palette || 'sequential'];
    const r = plot();
    const ax = axis(view.def.x);
    const ay = axis(view.def.y);
    ctx.setTransform(dpr, 0, 0, dpr, 0, 0);
    ctx.clearRect(0, 0, CSS_W, CSS_H);
    ctx.fillStyle = light ? '#ffffff' : '#0b1220';
    ctx.fillRect(0, 0, CSS_W, CSS_H);

    // cells
    const cw = r.w / NX;
    const ch = r.h / NY;
    for (let j = 0; j < NY; j++) {
      for (let i = 0; i < NX; i++) {
        const k = cellSource(i, j);
        const x = r.x + i * cw;
        const y = r.y + r.h - (j + 1) * ch;
        if (k < 0) ctx.fillStyle = light ? '#e6e8eb' : '#141d2e';
        else if (view.bad[k]) ctx.fillStyle = light ? '#3b3f46' : '#05070c';
        else if (!Number.isFinite(view.values[k])) ctx.fillStyle = light ? '#c9ccd1' : '#232c3d';
        else ctx.fillStyle = paletteColour(stops, (view.values[k] - view.vMin) / (view.vMax - view.vMin));
        ctx.fillRect(x, y, cw + 0.6, ch + 0.6);
      }
    }

    // contour of the threshold, and the edge of the excluded region
    const side = (i, j) => {
      const k = cellSource(i, j);
      if (k < 0) return 0;
      if (view.bad[k]) return -1;
      return view.def.contour && Number.isFinite(view.values[k]) ? (view.values[k] >= view.def.contour.level ? 2 : 1) : 0;
    };
    ctx.lineWidth = 1.6;
    ctx.beginPath();
    for (let j = 0; j < NY; j++) {
      for (let i = 0; i < NX; i++) {
        const s = side(i, j);
        if (i + 1 < NX && side(i + 1, j) !== s) {
          const x = r.x + (i + 1) * cw;
          ctx.moveTo(x, r.y + r.h - j * ch);
          ctx.lineTo(x, r.y + r.h - (j + 1) * ch);
        }
        if (j + 1 < NY && side(i, j + 1) !== s) {
          const y = r.y + r.h - (j + 1) * ch;
          ctx.moveTo(r.x + i * cw, y);
          ctx.lineTo(r.x + (i + 1) * cw, y);
        }
      }
    }
    ctx.strokeStyle = light ? '#15181d' : '#f8fafc';
    ctx.stroke();

    // frame, ticks and labels
    ctx.strokeStyle = ink;
    ctx.lineWidth = 1.2;
    ctx.strokeRect(r.x, r.y, r.w, r.h);
    ctx.fillStyle = ink;
    ctx.font = '10px ui-monospace, Menlo, monospace';
    ctx.textAlign = 'center';
    ctx.textBaseline = 'top';
    const tickText = (a, v) => (a.tick ? a.tick(v) : fmt(v, 3));
    for (const t of linearTicks(ax.min, ax.max, { target: 5 }).ticks) {
      const x = r.x + ((t - ax.min) / (ax.max - ax.min)) * r.w;
      ctx.beginPath(); ctx.moveTo(x, r.y + r.h); ctx.lineTo(x, r.y + r.h + 4); ctx.stroke();
      ctx.fillText(tickText(view.def.x, t), x, r.y + r.h + 6);
    }
    ctx.textAlign = 'right';
    ctx.textBaseline = 'middle';
    for (const t of linearTicks(ay.min, ay.max, { target: 5 }).ticks) {
      const y = r.y + r.h - ((t - ay.min) / (ay.max - ay.min)) * r.h;
      ctx.beginPath(); ctx.moveTo(r.x - 4, y); ctx.lineTo(r.x, y); ctx.stroke();
      ctx.fillText(tickText(view.def.y, t), r.x - 6, y);
    }
    ctx.font = '600 10.5px -apple-system, "Segoe UI", sans-serif';
    ctx.textAlign = 'center';
    ctx.textBaseline = 'bottom';
    ctx.fillText(view.def.x.label, r.x + r.w / 2, CSS_H - 3);
    ctx.save();
    ctx.translate(10, r.y + r.h / 2);
    ctx.rotate(-Math.PI / 2);
    ctx.textBaseline = 'middle';
    ctx.fillText(view.def.y.label, 0, 0);
    ctx.restore();

    // colour bar
    const bx = r.x + r.w + 10;
    const bw = 10;
    for (let k = 0; k < r.h; k++) {
      ctx.fillStyle = paletteColour(stops, 1 - k / (r.h - 1));
      ctx.fillRect(bx, r.y + k, bw, 1.5);
    }
    ctx.strokeRect(bx, r.y, bw, r.h);
    ctx.font = '10px ui-monospace, Menlo, monospace';
    ctx.textAlign = 'left';
    ctx.fillStyle = ink;
    ctx.textBaseline = 'top';
    ctx.fillText(fmt(view.vMax, 2), bx + bw + 4, r.y);
    ctx.textBaseline = 'bottom';
    ctx.fillText(fmt(view.vMin, 2), bx + bw + 4, r.y + r.h);
    if (view.def.contour) {
      const t = (view.def.contour.level - view.vMin) / (view.vMax - view.vMin);
      if (t > 0.04 && t < 0.96) {
        const y = r.y + r.h * (1 - t);
        ctx.beginPath(); ctx.moveTo(bx - 2, y); ctx.lineTo(bx + bw + 2, y); ctx.stroke();
        ctx.textBaseline = 'middle';
        ctx.fillText(view.def.contour.label, bx + bw + 4, y);
      }
    }

    // operating point
    const px = r.x + ((ax.value - ax.min) / (ax.max - ax.min)) * r.w;
    const py = r.y + r.h - ((ay.value - ay.min) / (ay.max - ay.min)) * r.h;
    ctx.save();
    ctx.beginPath(); ctx.rect(r.x, r.y, r.w, r.h); ctx.clip();
    ctx.strokeStyle = faint;
    ctx.lineWidth = 1;
    ctx.setLineDash([3, 3]);
    ctx.beginPath(); ctx.moveTo(px, r.y); ctx.lineTo(px, r.y + r.h); ctx.moveTo(r.x, py); ctx.lineTo(r.x + r.w, py); ctx.stroke();
    ctx.restore();
    ctx.setLineDash([]);
    ctx.beginPath(); ctx.arc(px, py, 6.5, 0, 2 * Math.PI);
    ctx.fillStyle = '#ffffff'; ctx.fill();
    ctx.lineWidth = 2.2; ctx.strokeStyle = '#111418'; ctx.stroke();
    ctx.beginPath(); ctx.arc(px, py, 2.4, 0, 2 * Math.PI);
    ctx.fillStyle = light ? '#c1121f' : '#f43f5e'; ctx.fill();
  };

  const updateReadout = () => {
    const tel = telemetry(lab);
    const ax = axis(view.def.x);
    const ay = axis(view.def.y);
    const excluded = view.def.bad && view.def.bad(tel);
    const tx = view.def.x.tick ? view.def.x.tick(ax.value) : fmt(ax.value, 4);
    const ty = view.def.y.tick ? view.def.y.tick(ay.value) : fmt(ay.value, 4);
    readout.textContent =
      `${view.def.x.short || view.def.x.label} = ${tx}   ${view.def.y.short || view.def.y.label} = ${ty}\n` +
      (excluded ? view.def.badLabel || 'excluded' : `${view.def.valueLabel} = ${fmt(view.def.value(tel), 4)}`);
    readout.style.whiteSpace = 'pre';
  };

  const refresh = () => {
    if (mapKey() !== view.key) restart();
    else draw();
    updateReadout();
  };

  const pick = (ev) => {
    const box = canvas.getBoundingClientRect();
    const sx = CSS_W / (box.width || CSS_W);
    const r = plot();
    const fx = Math.min(1, Math.max(0, ((ev.clientX - box.left) * sx - r.x) / r.w));
    const fy = Math.min(1, Math.max(0, 1 - ((ev.clientY - box.top) * sx - r.y) / r.h));
    const ax = axis(view.def.x);
    const ay = axis(view.def.y);
    setControl(view.def.x.control, ax.min + fx * (ax.max - ax.min));
    setControl(view.def.y.control, ay.min + fy * (ay.max - ay.min));
  };
  canvas.addEventListener('pointerdown', (ev) => { view.dragging = true; canvas.setPointerCapture(ev.pointerId); pick(ev); });
  canvas.addEventListener('pointermove', (ev) => { if (view.dragging) pick(ev); });
  const release = () => { view.dragging = false; };
  canvas.addEventListener('pointerup', release);
  canvas.addEventListener('pointercancel', release);

  const choose = (index) => {
    view.def = maps[index];
    blurb.textContent = view.def.blurb || '';
    if (view.def.before) view.def.before({ setControl, control });
    restart();
    updateReadout();
  };
  select.addEventListener('change', () => choose(Number(select.value)));
  if (maps.length < 2) select.style.display = 'none';

  onUpdate(lab, refresh);
  choose(0);
  return { maps, view, canvas, choose, refresh, pick };
}
