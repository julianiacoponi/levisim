// UX option "compare": pin the present curves and numbers, change the lab, and see both.
// Pinned curves are drawn dashed on every plot (the 3D monitor and the pop-out windows alike),
// and a table lists the telemetry that differs.
import { dockPanel, el, fmt, onUpdate, telemetry } from './core.js';

const PIN_COLOURS = ['#94a3b8', '#d97706', '#a855f7'];
const PIN_COLOURS_LIGHT = ['#475569', '#b45309', '#7e22ce'];
const LETTERS = ['A', 'B', 'C'];
const MAX_ROWS = 14;

const X_UNIT_SCALES = {
  nm: 1e-9, 'μm': 1e-6, um: 1e-6, mm: 1e-3, m: 1,
  Hz: 1, kHz: 1e3, MHz: 1e6,
  ms: 1e-3, s: 1,
};
const X_UNIT_GROUPS = {
  nm: 'len', 'μm': 'len', um: 'len', mm: 'len', m: 'len',
  Hz: 'freq', kHz: 'freq', MHz: 'freq',
  ms: 'time', s: 'time',
};

function extractXUnit(panel) {
  if (panel.hoverUnit && X_UNIT_SCALES[panel.hoverUnit]) return panel.hoverUnit;
  const m = String(panel.xLabel || '').match(/\(([^)]+)\)\s*$/);
  if (m && X_UNIT_SCALES[m[1].trim()]) return m[1].trim();
  return '';
}

function xConversionFactor(fromPanel, toPanel) {
  const uFrom = extractXUnit(fromPanel);
  const uTo = extractXUnit(toPanel);
  if (!uFrom || !uTo || uFrom === uTo) return 1;
  if (X_UNIT_GROUPS[uFrom] !== X_UNIT_GROUPS[uTo]) return null;
  return X_UNIT_SCALES[uFrom] / X_UNIT_SCALES[uTo];
}

function flatten(tel) {
  const out = {};
  for (const [key, value] of Object.entries(tel || {})) {
    if (typeof value === 'number' || typeof value === 'boolean') out[key] = value;
    else if (Array.isArray(value) && value.every(v => typeof v === 'number' || typeof v === 'boolean')) {
      value.forEach((v, i) => { out[`${key}[${i}]`] = v; });
    }
  }
  return out;
}

function prettyKey(key) {
  return key.replace(/_/g, ' ').replace(/\bkHz\b/, '(kHz)').replace(/\bHz\b/, '(Hz)').replace(/ K$/, ' (K)').replace(/ um$/, ' (μm)').replace(/ deg$/, ' (°)');
}

function copyPanels(panels) {
  const out = {};
  for (const [id, panel] of Object.entries(panels || {})) {
    out[id] = {
      xs: panel.xs ? Array.from(panel.xs) : null,
      xLabel: panel.xLabel || '',
      yLabel: panel.yLabel || '',
      hoverUnit: panel.hoverUnit || '',
      logY: Boolean(panel.logY),
      series: (panel.series || []).filter(s => s.ys && !s.dots && !s.ghost).map(s => ({
        label: s.label, ys: Array.from(s.ys), xs: s.xs ? Array.from(s.xs) : null,
      })),
    };
  }
  return out;
}

export function attach(lab) {
  const { root, body } = dockPanel({ id: 'compare', title: 'Pin and compare', tag: 'ghost curves and differences' });
  const pins = [];

  const row = el('div', 'ux-row');
  const pinBtn = el('button', 'ux-btn primary', 'Pin this state');
  const clearBtn = el('button', 'ux-btn', 'Clear');
  pinBtn.type = 'button';
  clearBtn.type = 'button';
  row.append(pinBtn, clearBtn);
  const pinList = el('div', 'ux-pins');
  const table = el('table', 'ux-delta');
  const note = el('p', 'ux-note', 'Pin a state, then change anything: the pinned curves stay on the plots as dashed lines.');
  body.append(row, pinList, table, note);

  const transform = (panels) => {
    if (!pins.length) return panels;
    const out = {};
    for (const [id, panel] of Object.entries(panels)) {
      const ghosts = [];
      for (const pin of pins) {
        const kept = pin.panels[id];
        if (!kept) continue;
        if (Boolean(kept.logY) !== Boolean(panel.logY)) continue;
        if (kept.yLabel && panel.yLabel && kept.yLabel !== panel.yLabel) continue;
        const xFactor = xConversionFactor(kept, panel);
        if (xFactor === null) continue;
        for (const s of kept.series) {
          const baseXs = s.xs || kept.xs || panel.xs;
          const xs = (xFactor !== 1 && baseXs) ? baseXs.map(v => v * xFactor) : baseXs;
          ghosts.push({
            ys: s.ys, xs, label: `${pin.letter} · ${s.label}`,
            key: `__ghost__${pin.letter}::${s.label}`,
            color: pin.colour, colorLight: pin.colourLight, dashed: true, lineWidth: 1.6, ghost: true,
          });
        }
      }
      out[id] = ghosts.length ? { ...panel, series: [...(panel.series || []), ...ghosts] } : panel;
    }
    return out;
  };

  const presetName = () => {
    const btn = document.querySelector('.preset-btn.active');
    return btn && btn.firstChild ? btn.firstChild.textContent.trim() : 'custom';
  };

  const renderPins = () => {
    pinList.textContent = '';
    for (const pin of pins) {
      const line = el('div', 'ux-pin');
      const swatch = el('span', 'ux-pin-swatch');
      swatch.style.borderTopColor = pin.colour;
      const remove = el('button', 'ux-fold', '×');
      remove.type = 'button';
      remove.title = 'Remove this pin';
      remove.addEventListener('click', () => {
        pins.splice(pins.indexOf(pin), 1);
        if (lab.workspace && lab.workspace.clearHiddenKeys) {
          lab.workspace.clearHiddenKeys(k => k.startsWith(`__ghost__${pin.letter}::`));
        }
        refresh(true);
      });
      line.append(swatch, el('span', 'ux-pin-name', `${pin.letter} · ${pin.name}`), remove);
      pinList.appendChild(line);
    }
    pinBtn.disabled = pins.length >= LETTERS.length;
    clearBtn.disabled = pins.length === 0;
    note.style.display = pins.length ? 'none' : '';
  };

  const renderTable = () => {
    table.textContent = '';
    if (!pins.length) return;
    const now = flatten(telemetry(lab));
    const head = el('tr');
    head.append(el('th', '', 'quantity'), ...pins.map(p => el('th', '', p.letter)), el('th', '', 'now'));
    table.appendChild(head);
    let rows = 0;
    for (const key of Object.keys(now)) {
      const values = pins.map(p => p.tel[key]);
      const differs = values.some(v => {
        if (typeof v !== typeof now[key]) return true;
        if (typeof v === 'boolean') return v !== now[key];
        const scale = Math.max(Math.abs(v), Math.abs(now[key]), 1e-300);
        return Math.abs(v - now[key]) / scale > 5e-4;
      });
      if (!differs) continue;
      if (rows >= MAX_ROWS) break;
      rows += 1;
      const tr = el('tr');
      const last = values[values.length - 1];
      const cell = el('td', '', fmt(now[key], 4));
      if (typeof now[key] === 'number' && typeof last === 'number') cell.className = now[key] > last ? 'up' : 'down';
      tr.append(el('td', '', prettyKey(key)), ...values.map(v => el('td', '', fmt(v, 4))), cell);
      table.appendChild(tr);
    }
    if (!rows) {
      const tr = el('tr');
      const td = el('td', '', 'no difference from the pinned state');
      td.colSpan = pins.length + 2;
      tr.appendChild(td);
      table.appendChild(tr);
    }
  };

  function refresh(redraw = false) {
    renderPins();
    if (redraw) lab.workspace.setPanelTransform(pins.length ? transform : null);
    renderTable();
  }

  function pin() {
    if (pins.length >= LETTERS.length) return null;
    const letter = LETTERS.find(l => !pins.some(p => p.letter === l));
    const idx = LETTERS.indexOf(letter);
    const entry = {
      letter,
      colour: PIN_COLOURS[idx],
      colourLight: PIN_COLOURS_LIGHT[idx],
      name: presetName(),
      panels: copyPanels(lab.workspace.rawPanels),
      tel: flatten(telemetry(lab)),
    };
    pins.push(entry);
    refresh(true);
    return entry;
  }

  pinBtn.addEventListener('click', pin);
  clearBtn.addEventListener('click', () => {
    pins.length = 0;
    if (lab.workspace && lab.workspace.clearHiddenKeys) {
      lab.workspace.clearHiddenKeys(k => k.startsWith('__ghost__'));
    }
    refresh(true);
  });
  onUpdate(lab, renderTable);
  refresh(false);
  return { root, pins, pin, refresh, table };
}
