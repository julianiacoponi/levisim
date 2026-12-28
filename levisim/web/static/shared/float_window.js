// Floating windows of the web labs: a title bar to drag by (makeDraggable, which also moves the
// controls drawer, the tool panels and the robot's speech bubble), a grip to resize from, a minimise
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
  if (!r.width) return;   // not shown (display: none): it has no place to correct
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

// how far (px) the pointer moves before a press on a title bar becomes a drag
const DRAG_THRESHOLD = 4;
// what in a title bar keeps its own press: everything else in the bar (its text, its gaps) drags
const NOT_A_HANDLE = 'button, select, input, textarea, a, label, summary';

/**
 * Makes `root` draggable by `handle`, its title bar: by the title's text and by any empty space of
 * the bar, while its buttons still work as buttons. Until the pointer has moved a few pixels
 * nothing changes, so a click on the bar leaves the box where the page put it.
 *   onStart()   just before the box first moves in a drag (it may be moved in the document here)
 *   onEnd()     after a drag
 *   onReset()   a double click on the bar: put the box back where the page keeps it
 *   keepSize    'width' | 'both': write the size it has now on it, for a box sized by the edges
 *               (left and right, or top and bottom) that dragging takes away
 *   fitHeight   keep it no taller than the space left under its top edge, so that a tall box dragged
 *               down can still be scrolled to its end
 *   keepInView  bring it back inside the window when the window changes size
 *   raise       bring it in front of the other boxes
 * A box that has been dragged carries the class `moved`.
 */
export function makeDraggable(root, handle, {
  onStart = null, onEnd = null, onReset = null, keepSize = '', fitHeight = false, keepInView = false, raise = true,
} = {}) {
  let drag = null;
  const fit = () => {
    if (fitHeight) root.style.maxHeight = `${Math.max(160, window.innerHeight - parseFloat(root.style.top) - 8)}px`;
  };
  handle.classList.add('drag-handle');
  handle.style.touchAction = 'none';
  const begin = (ev) => {
    const r = root.getBoundingClientRect();
    drag.left = r.left;
    drag.top = r.top;
    drag.moving = true;
    if (onStart) onStart();
    if (keepSize) root.style.width = `${r.width}px`;
    if (keepSize === 'both') root.style.height = `${r.height}px`;
    root.classList.add('moved');
    root.style.left = `${r.left}px`;
    root.style.top = `${r.top}px`;
    root.style.right = 'auto';
    root.style.bottom = 'auto';
    // onStart may have moved the box in the document, which drops the pointer capture
    try { handle.setPointerCapture(ev.pointerId); } catch (_) { /* ignore */ }
    if (raise) raiseWindow(root);
  };
  handle.addEventListener('pointerdown', (ev) => {
    if (ev.button || ev.target.closest(NOT_A_HANDLE)) return;
    drag = { x: ev.clientX, y: ev.clientY, left: 0, top: 0, moving: false };
    try { handle.setPointerCapture(ev.pointerId); } catch (_) { /* ignore */ }
  });
  handle.addEventListener('pointermove', (ev) => {
    if (!drag) return;
    const dx = ev.clientX - drag.x, dy = ev.clientY - drag.y;
    if (!drag.moving) {
      if (Math.hypot(dx, dy) < DRAG_THRESHOLD) return;
      begin(ev);
    }
    const left = Math.max(-root.offsetWidth + 80, Math.min(window.innerWidth - 80, drag.left + dx));
    const top = Math.max(0, Math.min(window.innerHeight - 38, drag.top + dy));
    root.style.left = `${left}px`;
    root.style.top = `${top}px`;
    fit();
  });
  const end = (ev) => {
    if (!drag) return;
    const moved = drag.moving;
    drag = null;
    try { handle.releasePointerCapture(ev.pointerId); } catch (_) { /* ignore */ }
    if (moved && onEnd) onEnd();
  };
  handle.addEventListener('pointerup', end);
  handle.addEventListener('pointercancel', end);
  if (onReset) {
    if (!handle.title) handle.title = 'Drag to move · double-click to put it back';
    handle.addEventListener('dblclick', (ev) => {
      if (ev.target.closest(NOT_A_HANDLE) || !root.classList.contains('moved')) return;
      clearPlace(root);
      onReset();
    });
  }
  if (keepInView) window.addEventListener('resize', () => { if (root.classList.contains('moved')) { keepInViewport(root); fit(); } });
}

/** Forgets where a box was dragged to: its place and size come from the page's styles again. */
export function clearPlace(root) {
  root.classList.remove('moved');
  for (const k of ['left', 'top', 'right', 'bottom', 'width', 'height', 'maxHeight', 'zIndex']) root.style[k] = '';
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
