// Floating windows of the web labs: a title bar to drag by, a grip to resize from, a minimise
// button, and a position and size that stay inside the browser window when it changes size. Used
// for the stability and telemetry pop-outs (lab_common.js), and the grip and the clamping also for
// the plot windows (plot_workspace.js) and the schematic pop-out.

function el(tag, className = '', text = '') {
  const node = document.createElement(tag);
  if (className) node.className = className;
  if (text) node.textContent = text;
  return node;
}

let zTop = 40;
/** Brings a floating window in front of the others. */
export function raiseWindow(root) {
  zTop += 1;
  root.style.zIndex = String(zTop);
}

/**
 * Keeps a fixed-position window inside the viewport: it is shrunk if it is now larger than the
 * viewport, and moved back if its title bar has left it.
 */
export function keepInViewport(root, { margin = 8, minWidth = 220, minHeight = 120 } = {}) {
  if (!root || !root.isConnected || root.hidden) return;
  const vw = window.innerWidth, vh = window.innerHeight;
  const r = root.getBoundingClientRect();
  if (r.width > vw - 2 * margin) root.style.width = `${Math.max(minWidth, vw - 2 * margin)}px`;
  if (root.style.height && r.height > vh - 2 * margin) root.style.height = `${Math.max(minHeight, vh - 2 * margin)}px`;
  const r2 = root.getBoundingClientRect();
  const left = Math.max(margin, Math.min(vw - r2.width - margin, r2.left));
  const top = Math.max(margin, Math.min(vh - Math.min(r2.height, 40) - margin, r2.top));
  root.style.left = `${left}px`;
  root.style.top = `${top}px`;
  root.style.right = 'auto';
  root.style.bottom = 'auto';
}

/** Makes `root` draggable by `handle` (buttons in the handle still work as buttons). */
export function makeDraggable(root, handle, { onEnd = null } = {}) {
  let drag = null;
  handle.style.touchAction = 'none';
  handle.addEventListener('pointerdown', (ev) => {
    if (ev.target.closest('button, select, input, a')) return;
    const r = root.getBoundingClientRect();
    drag = { x: ev.clientX, y: ev.clientY, left: r.left, top: r.top };
    root.style.left = `${r.left}px`;
    root.style.top = `${r.top}px`;
    root.style.right = 'auto';
    root.style.bottom = 'auto';
    handle.setPointerCapture(ev.pointerId);
    raiseWindow(root);
  });
  handle.addEventListener('pointermove', (ev) => {
    if (!drag) return;
    const left = Math.max(-root.offsetWidth + 80, Math.min(window.innerWidth - 80, drag.left + ev.clientX - drag.x));
    const top = Math.max(0, Math.min(window.innerHeight - 38, drag.top + ev.clientY - drag.y));
    root.style.left = `${left}px`;
    root.style.top = `${top}px`;
  });
  const end = (ev) => {
    if (!drag) return;
    drag = null;
    try { handle.releasePointerCapture(ev.pointerId); } catch (_) { /* ignore */ }
    if (onEnd) onEnd();
  };
  handle.addEventListener('pointerup', end);
  handle.addEventListener('pointercancel', end);
}

/**
 * Adds grips at the four corners of `root` that resize it from that corner (the opposite corner
 * stays put); only its width when `widthOnly`, for content whose height follows its width, such as
 * a schematic. Returns the bottom-right grip.
 */
export function addResizeGrip(root, { minWidth = 260, minHeight = 160, widthOnly = false, onResize = null, onEnd = null,
  corners = ['se', 'sw', 'ne', 'nw'] } = {}) {
  let main = null;
  for (const corner of corners) {
    const grip = el('span', corner === 'se' ? 'float-grip' : `float-grip float-grip-${corner}`);
    grip.dataset.corner = corner;
    grip.title = 'Drag to resize';
    grip.setAttribute('aria-hidden', 'true');
    root.appendChild(grip);
    if (corner === 'se') main = grip;
    const west = corner.includes('w'), north = corner.includes('n');
    let start = null;
    grip.addEventListener('pointerdown', (ev) => {
      ev.preventDefault();
      ev.stopPropagation();
      const r = root.getBoundingClientRect();
      start = { x: ev.clientX, y: ev.clientY, w: r.width, h: r.height, left: r.left, top: r.top, right: r.right, bottom: r.bottom };
      root.style.left = `${r.left}px`;
      root.style.top = `${r.top}px`;
      root.style.right = 'auto';
      root.style.bottom = 'auto';
      grip.setPointerCapture(ev.pointerId);
      raiseWindow(root);
    });
    grip.addEventListener('pointermove', (ev) => {
      if (!start) return;
      const dx = ev.clientX - start.x, dy = ev.clientY - start.y;
      // the edges that move follow the pointer; the opposite edges stay where they were
      const maxW = west ? start.right - 4 : window.innerWidth - start.left - 4;
      const w = Math.max(minWidth, Math.min(maxW, start.w + (west ? -dx : dx)));
      root.style.width = `${w}px`;
      if (west) root.style.left = `${start.right - w}px`;
      if (!widthOnly) {
        const maxH = north ? start.bottom - 4 : window.innerHeight - start.top - 4;
        const h = Math.max(minHeight, Math.min(maxH, start.h + (north ? -dy : dy)));
        root.style.height = `${h}px`;
        if (north) root.style.top = `${start.bottom - h}px`;
      }
      if (onResize) onResize();
    });
    const end = (ev) => {
      if (!start) return;
      start = null;
      try { grip.releasePointerCapture(ev.pointerId); } catch (_) { /* ignore */ }
      if (onEnd) onEnd();
    };
    grip.addEventListener('pointerup', end);
    grip.addEventListener('pointercancel', end);
  }
  return main;
}

/**
 * A floating window with a title bar (drag), a minimise button that folds it to that bar, a close
 * button, and a resize grip; its position, size and state are remembered under `storageKey`.
 * `rect` gives its first place: { left | right, top | bottom, width, height } in px.
 * Returns { root, body, show, hide, toggle, isOpen }.
 */
export function createFloatWindow({ id, title, className = '', rect = {}, storageKey = '', openByDefault = true, onToggle = null }) {
  const root = el('section', `float-window ${className}`.trim());
  root.id = id;
  const bar = el('header', 'float-bar');
  const name = el('span', 'float-title', title);
  const btnMin = el('button', 'float-btn', '–');
  const btnClose = el('button', 'float-btn', '×');
  btnMin.type = 'button';
  btnClose.type = 'button';
  btnClose.title = 'Close (the toolbar button opens it again)';
  bar.append(name, btnMin, btnClose);
  const body = el('div', 'float-body');
  root.append(bar, body);
  document.body.appendChild(root);

  let saved = null;
  try { saved = storageKey ? JSON.parse(window.localStorage.getItem(storageKey)) : null; } catch (_) { saved = null; }
  const place = saved && saved.rect ? saved.rect : rect;
  for (const k of ['left', 'right', 'top', 'bottom']) if (place[k] !== undefined) root.style[k] = `${place[k]}px`;
  if (place.width) root.style.width = `${place.width}px`;
  if (place.height) root.style.height = `${place.height}px`;
  let open = saved && typeof saved.open === 'boolean' ? saved.open : openByDefault;
  let minimised = Boolean(saved && saved.minimised);

  const save = () => {
    if (!storageKey) return;
    const r = root.getBoundingClientRect();
    const keep = open && r.width > 0
      ? { left: Math.round(r.left), top: Math.round(r.top), width: Math.round(r.width), height: minimised ? undefined : (root.style.height ? Math.round(r.height) : undefined) }
      : (saved && saved.rect) || rect;
    try { window.localStorage.setItem(storageKey, JSON.stringify({ open, minimised, rect: keep })); } catch (_) { /* ignore */ }
  };
  const sync = () => {
    root.hidden = !open;
    root.classList.toggle('minimised', minimised);
    btnMin.textContent = minimised ? '+' : '–';
    btnMin.title = minimised ? 'Show' : 'Minimise to the title bar';
    if (onToggle) onToggle(open);
    if (open) keepInViewport(root);
  };
  btnMin.addEventListener('click', () => { minimised = !minimised; sync(); save(); });
  btnClose.addEventListener('click', () => { open = false; sync(); save(); });
  root.addEventListener('pointerdown', () => raiseWindow(root));
  makeDraggable(root, bar, { onEnd: save });
  addResizeGrip(root, { minWidth: 200, minHeight: 90, onEnd: save });
  window.addEventListener('resize', () => { if (open) keepInViewport(root); });

  const api = {
    root,
    body,
    show: () => { open = true; minimised = false; sync(); raiseWindow(root); save(); },
    hide: () => { open = false; sync(); save(); },
    toggle: () => (open ? api.hide() : api.show()),
    isOpen: () => open,
  };
  sync();
  return api;
}
