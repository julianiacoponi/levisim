// UX option "compare": pin the present curves and numbers, change the lab, and see both.
// Pinned curves are drawn dashed on every plot (the 3D monitor and the pop-out windows alike),
// and a table lists the telemetry that differs.
import { dockPanel, el, fmt, onUpdate, telemetry } from './core.js';

const PIN_COLOURS = ['#94a3b8', '#d97706', '#a855f7'];
const LETTERS = ['A', 'B', 'C'];
const MAX_ROWS = 14;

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
        for (const s of kept.series) {
          ghosts.push({
            ys: s.ys, xs: s.xs || kept.xs || panel.xs, label: `${pin.letter} · ${s.label}`,
            color: pin.colour, dashed: true, lineWidth: 1.6, ghost: true,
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
      remove.addEventListener('click', () => { pins.splice(pins.indexOf(pin), 1); refresh(true); });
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
    const entry = {
      letter,
      colour: PIN_COLOURS[LETTERS.indexOf(letter)],
      name: presetName(),
      panels: copyPanels(lab.workspace.rawPanels),
      tel: flatten(telemetry(lab)),
    };
    pins.push(entry);
    refresh(true);
    return entry;
  }

  pinBtn.addEventListener('click', pin);
  clearBtn.addEventListener('click', () => { pins.length = 0; refresh(true); });
  onUpdate(lab, renderTable);
  refresh(false);
  return { root, pins, pin, refresh, table };
}
