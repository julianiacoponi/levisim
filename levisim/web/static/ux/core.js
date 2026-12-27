import { makeDraggable } from '../shared/float_window.js';

// Shared helpers of the UX options: reaching a lab's controls, reading its telemetry, and the dock
// on the left of the window in which the options put their panels.

// What the physics functions leave out when only the telemetry is wanted: frequency resolution, or every spectrum
export const FAST = { num_points: 24, num_sweep: 8, telemetry_only: true };

/** Telemetry of the lab at its present parameters, or with some of them overridden. */
export function telemetry(lab, overrides = null) {
  return lab.compute({ ...lab.state.params, ...(overrides || {}), ...FAST }).telemetry;
}

export function control(id) {
  return document.getElementById(id);
}

/** { min, max, step, value } of a range input, as numbers. */
export function controlRange(id) {
  const el = control(id);
  if (!el) return null;
  return { min: parseFloat(el.min), max: parseFloat(el.max), step: parseFloat(el.step) || 0, value: parseFloat(el.value) };
}

/** Text of the label that the lab shows next to a control. */
export function controlLabel(id) {
  const el = control(id);
  if (!el) return id;
  const box = el.closest('.ctrl') || el.closest('label') || el.parentElement;
  const label = box && (box.querySelector('.ctrl-label') || box.querySelector('label') || box);
  const text = label ? label.textContent.replace(/\s+/g, ' ').trim() : '';
  return text || id;
}

/**
 * Sets a slider, select or checkbox of the lab and fires the events the lab listens to, so that
 * the change goes through the lab's own handlers exactly as a user's would.
 */
export function setControl(id, value) {
  const el = control(id);
  if (!el) return false;
  if (el.type === 'checkbox') {
    if (el.checked === Boolean(value)) return true;
    el.checked = Boolean(value);
  } else if (el.tagName === 'SELECT') {
    el.value = String(value);
  } else {
    const lo = parseFloat(el.min);
    const hi = parseFloat(el.max);
    let v = Number(value);
    if (Number.isFinite(lo)) v = Math.max(lo, v);
    if (Number.isFinite(hi)) v = Math.min(hi, v);
    el.value = String(v);
  }
  el.dispatchEvent(new Event('input', { bubbles: true }));
  el.dispatchEvent(new Event('change', { bubbles: true }));
  return true;
}

export function clickPreset(key) {
  const btn = document.querySelector(`.preset-btn[data-preset="${key}"]`);
  if (btn) btn.click();
  return Boolean(btn);
}

export function flyTo(cam) {
  const btn = document.querySelector(`[data-cam="${cam}"]`);
  if (btn) btn.click();
  return Boolean(btn);
}

/** Calls `fn()` once per animation frame at most, after any render of the lab's plots. */
export function onUpdate(lab, fn) {
  let queued = false;
  const run = () => { queued = false; fn(); };
  return lab.workspace.onRender(() => {
    if (queued) return;
    queued = true;
    (window.requestAnimationFrame || setTimeout)(run);
  });
}

export function el(tag, className = '', text = '') {
  const node = document.createElement(tag);
  if (className) node.className = className;
  if (text) node.textContent = text;
  return node;
}

export function isLight() {
  return document.body.classList.contains('theme-light');
}

/** The column on the left of the window that holds the option panels. */
export function dock() {
  let node = document.getElementById('ux-dock');
  if (!node) {
    node = el('aside', 'ux-dock');
    node.id = 'ux-dock';
    document.body.appendChild(node);
  }
  return node;
}

/**
 * Lets a box of the dock be dragged out of the column by its title bar `head`: it leaves the column
 * (the boxes under it close up) and floats over the page, in front of whatever it is dropped on; a
 * double click on the bar puts it back in its place in the column.
 */
export function makeUndockable(root, head) {
  let home = null;   // marks the box's place in the column while it is out of it
  makeDraggable(root, head, {
    fitHeight: true,
    keepInView: true,
    onStart: () => {
      if (home) return;
      home = document.createComment('undocked');
      root.before(home);
      document.body.appendChild(root);
      root.classList.add('ux-floating');
    },
    onReset: () => {
      root.classList.remove('ux-floating');
      if (home) home.replaceWith(root);
      home = null;
    },
  });
}

/** A titled, collapsible panel in the dock; returns { root, body }. */
export function dockPanel({ id, title, tag = '' }) {
  const root = el('section', 'ux-panel');
  root.dataset.ux = id;
  const head = el('header', 'ux-panel-head');
  const name = el('span', 'ux-panel-title', title);
  const badge = el('span', 'ux-panel-tag', tag);
  const fold = el('button', 'ux-fold', '–');
  fold.type = 'button';
  fold.title = 'Collapse';
  head.append(name, badge, fold);
  const body = el('div', 'ux-panel-body');
  root.append(head, body);
  fold.addEventListener('click', () => {
    const folded = root.classList.toggle('folded');
    fold.textContent = folded ? '+' : '–';
  });
  dock().appendChild(root);
  makeUndockable(root, head);
  window.dispatchEvent(new Event('resize'));   // the 3D view is centred in what the dock leaves free
  return { root, body };
}

const SUPERSCRIPT = { 0: '⁰', 1: '¹', 2: '²', 3: '³', 4: '⁴', 5: '⁵', 6: '⁶', 7: '⁷', 8: '⁸', 9: '⁹', '-': '⁻' };

/** A number to `digits` significant figures, as 1.23 or 1.23×10⁻⁵, with a true minus sign. */
export function fmt(value, digits = 3) {
  if (value === null || value === undefined || Number.isNaN(value)) return '–';
  if (typeof value === 'boolean') return value ? 'yes' : 'no';
  if (typeof value !== 'number') return String(value);
  if (!Number.isFinite(value)) return value > 0 ? '∞' : '−∞';
  const a = Math.abs(value);
  if (a !== 0 && (a < 1e-3 || a >= 1e5)) {
    const [m, e] = value.toExponential(Math.max(0, digits - 1)).split('e');
    const exponent = String(Number(e)).split('').map(c => SUPERSCRIPT[c]).join('');
    return `${Number(m)}×10${exponent}`.replace('-', '−');
  }
  return String(Number(value.toPrecision(digits))).replace('-', '−');
}
