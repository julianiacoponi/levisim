/**
 * Drawing on the lab room's whiteboard.
 *
 * The board's picture is one canvas per lab, kept here at module level (never in localStorage or
 * sessionStorage): what a visitor draws stays on the board while they are in the lab, through
 * closing and opening the board, camera moves and a rebuilt room, and is gone when they leave the
 * lab and come back, since the page, and with it this module, is loaded afresh.
 *
 * Clicking the board (or 'Whiteboard' in the toolbar's Go to menu, window.levisimPlaces) flies the
 * camera in to face it and lays a tool overlay over the view: marker colours and sizes, an eraser
 * (which rubs out the printed diagram too), clear, restore the lab's own board, and Done, which
 * flies back to where the camera was. Strokes go straight onto the board's canvas texture, so they
 * show in 3D; pointer events cover mouse, pen and touch.
 */
import { makeDraggable } from './float_window.js';
import * as THREE from 'three';

/** Pixels of the board's canvas (twice the printed drawing's 512 x 256, for crisp strokes). */
export const BOARD_PX = { width: 1024, height: 512 };
/** The colour of the clean board, which the eraser paints. */
export const BOARD_COLOUR = '#f7f8f8';
/** Marker colours and sizes (in board pixels) offered by the tools. */
export const MARKERS = [
  { id: 'black', label: 'Black', colour: '#111827' },
  { id: 'blue', label: 'Blue', colour: '#1d4ed8' },
  { id: 'red', label: 'Red', colour: '#dc2626' },
  { id: 'green', label: 'Green', colour: '#047857' },
];
export const SIZES = [
  { id: 'fine', label: 'Fine', px: 4 },
  { id: 'medium', label: 'Medium', px: 8 },
  { id: 'bold', label: 'Bold', px: 14 },
];
export const ERASER_PX = 42;
export const WHITEBOARD_PLACE = { id: 'whiteboard', label: 'Whiteboard', order: 50 };

// lab -> { canvas, ctx, texture, drawPrinted, edited }: the boards of this page
const boards = new Map();

/** Replaces the board's picture by the lab's printed drawing (drawn at 512 x 256, scaled). */
function printBoard(board) {
  const { ctx } = board;
  ctx.save();
  ctx.setTransform(1, 0, 0, 1, 0, 0);
  ctx.globalCompositeOperation = 'source-over';
  ctx.fillStyle = BOARD_COLOUR;
  ctx.fillRect(0, 0, BOARD_PX.width, BOARD_PX.height);
  ctx.scale(BOARD_PX.width / 512, BOARD_PX.height / 256);
  board.drawPrinted(ctx);
  ctx.restore();
  board.edited = false;
  if (board.texture) board.texture.needsUpdate = true;
}

/**
 * The board of `lab`: its canvas, 2D context and CanvasTexture, made on first use with the lab's
 * printed drawing (`drawPrinted(ctx)` draws it at 512 x 256) and the same object for the rest of
 * the visit. Null where there is no canvas (node without a DOM).
 */
export function whiteboardFor(lab, drawPrinted) {
  const key = lab || '';
  if (boards.has(key)) return boards.get(key);
  if (typeof document === 'undefined' || !document.createElement) return null;
  const canvas = document.createElement('canvas');
  canvas.width = BOARD_PX.width;
  canvas.height = BOARD_PX.height;
  const ctx = canvas.getContext && canvas.getContext('2d');
  if (!ctx) return null;
  const board = { lab: key, canvas, ctx, texture: null, drawPrinted, edited: false };
  printBoard(board);
  const texture = new THREE.CanvasTexture(canvas);
  texture.colorSpace = THREE.SRGBColorSpace;
  texture.anisotropy = 4;
  board.texture = texture;
  boards.set(key, board);
  return board;
}

/** Forgets every board (for tests: what a new visit to the page starts from). */
export function _forgetBoards() { boards.clear(); }

/** Draws a marker stroke through `points` ([[x, y], ...] in board pixels). */
export function drawStroke(board, points, { colour = MARKERS[0].colour, size = SIZES[1].px, erase = false } = {}) {
  if (!board || !points.length) return;
  const { ctx } = board;
  ctx.save();
  ctx.globalCompositeOperation = 'source-over';
  ctx.strokeStyle = erase ? BOARD_COLOUR : colour;
  ctx.fillStyle = ctx.strokeStyle;
  ctx.lineWidth = erase ? ERASER_PX : size;
  ctx.lineCap = 'round';
  ctx.lineJoin = 'round';
  if (points.length === 1) {
    ctx.beginPath();
    ctx.arc(points[0][0], points[0][1], ctx.lineWidth / 2, 0, 2 * Math.PI);
    ctx.fill();
  } else {
    ctx.beginPath();
    ctx.moveTo(points[0][0], points[0][1]);
    for (let i = 1; i < points.length; i++) ctx.lineTo(points[i][0], points[i][1]);
    ctx.stroke();
  }
  ctx.restore();
  board.edited = true;
  if (board.texture) board.texture.needsUpdate = true;
}

/** Wipes the board clean. */
export function clearBoard(board) {
  if (!board) return;
  const { ctx } = board;
  ctx.save();
  ctx.setTransform(1, 0, 0, 1, 0, 0);
  ctx.globalCompositeOperation = 'source-over';
  ctx.fillStyle = BOARD_COLOUR;
  ctx.fillRect(0, 0, BOARD_PX.width, BOARD_PX.height);
  ctx.restore();
  board.edited = true;
  if (board.texture) board.texture.needsUpdate = true;
}

/** Puts the lab's own printed board back. */
export function restoreBoard(board) {
  if (board) printBoard(board);
}

/** Board pixel under a ray hit on the board's face (uv from three's raycaster). */
export function boardPixel(uv) {
  return [uv.x * BOARD_PX.width, (1 - uv.y) * BOARD_PX.height];
}

/**
 * The camera's place to face a board mesh: centred on it, far enough back for the board to fill
 * about 80% of a 34° view's height. Returns { pos, target } as arrays.
 */
export function boardView(mesh, { fov = 34, fill = 0.8 } = {}) {
  mesh.updateWorldMatrix(true, false);
  const centre = new THREE.Vector3().setFromMatrixPosition(mesh.matrixWorld);
  const normal = new THREE.Vector3(0, 0, 1).transformDirection(mesh.matrixWorld);
  mesh.geometry.computeBoundingBox();
  const bb = mesh.geometry.boundingBox;
  const h = bb.max.y - bb.min.y, w = bb.max.x - bb.min.x;
  const t = Math.tan(THREE.MathUtils.degToRad(fov) / 2);
  const dist = Math.max(h / 2 / fill / t, w / 2 / fill / (t * 1.4));
  return { pos: centre.clone().addScaledVector(normal, dist).toArray(), target: centre.toArray() };
}

// --- the tool overlay -------------------------------------------------------------------------

const STYLE_ID = 'levisim-whiteboard-style';
const CSS = `
.wb-overlay { position: fixed; inset: 0; z-index: 60; touch-action: none; cursor: crosshair; }
.wb-overlay.erasing { cursor: cell; }
.wb-tools {
  position: absolute; left: 50%; bottom: 18px; transform: translateX(-50%);
  display: flex; flex-wrap: wrap; align-items: center; justify-content: center; gap: 8px;
  max-width: calc(100vw - 24px); padding: 8px 10px; border-radius: 14px;
  background: rgba(15, 23, 36, 0.86); border: 1px solid rgba(148, 163, 184, 0.35);
  box-shadow: 0 10px 30px rgba(0, 0, 0, 0.45); cursor: default;
  font: 600 calc(12px * var(--ui-text, 1)) -apple-system, BlinkMacSystemFont, 'Segoe UI', Arial, sans-serif; color: #e5ebf3;
}
.wb-tools .wb-group { display: flex; gap: 6px; align-items: center; padding: 0 6px; border-right: 1px solid rgba(148, 163, 184, 0.25); }
.wb-tools .wb-group:last-child { border-right: 0; }
.wb-tools button {
  appearance: none; border: 1px solid rgba(148, 163, 184, 0.4); background: rgba(30, 41, 59, 0.9); color: inherit;
  min-width: 34px; height: 34px; padding: 0 10px; border-radius: 9px; cursor: pointer;
  font: inherit; font-size: calc(12px * var(--ui-text, 1));
}
.wb-tools button.on { border-color: #38bdf8; box-shadow: 0 0 0 2px rgba(56, 189, 248, 0.45) inset; }
.wb-tools button.swatch { width: 30px; min-width: 30px; padding: 0; border-radius: 50%; }
.wb-tools button.size span { display: inline-block; background: currentColor; border-radius: 50%; vertical-align: middle; }
.wb-tools button.done { background: #0ea5e9; border-color: #0ea5e9; color: #04111c; }
.wb-hint { position: absolute; left: 50%; top: 14px; transform: translateX(-50%); padding: 5px 12px; border-radius: 999px;
  background: rgba(15, 23, 36, 0.78); color: #cbd5e1; font: 600 calc(12px * var(--ui-text, 1)) -apple-system, Arial, sans-serif; pointer-events: none; }
body.theme-light .wb-tools { background: rgba(250, 250, 249, 0.94); color: #15181d; border-color: rgba(17, 20, 24, 0.2); }
body.theme-light .wb-tools button { background: #fff; border-color: rgba(17, 20, 24, 0.25); }
body.theme-light .wb-hint { background: rgba(250, 250, 249, 0.9); color: #334155; }
`;

function ensureStyle(doc) {
  if (!doc.head || (doc.getElementById && doc.getElementById(STYLE_ID))) return;
  const style = doc.createElement('style');
  style.id = STYLE_ID;
  style.textContent = CSS;
  doc.head.appendChild(style);
}

function button(doc, parent, { label, title, cls = '', data = {}, onClick }) {
  const b = doc.createElement('button');
  b.type = 'button';
  b.className = cls;
  if (label !== undefined) b.textContent = label;
  if (title) { b.title = title; b.setAttribute('aria-label', title); }
  for (const [k, v] of Object.entries(data)) b.setAttribute(`data-${k}`, v);
  b.addEventListener('click', (ev) => { if (ev && ev.stopPropagation) ev.stopPropagation(); onClick(); });
  parent.appendChild(b);
  return b;
}

/**
 * A whiteboard session for one board mesh in a lab scene: open() flies in and shows the tools,
 * close() hides them and flies back. `sceneApp` is the lab's scene (camera, controls, renderer,
 * diegetic); `board` the board's canvas record (whiteboardFor).
 */
export class WhiteboardSession {
  constructor(sceneApp, mesh, board, { doc = (typeof document !== 'undefined' ? document : null) } = {}) {
    this.app = sceneApp;
    this.mesh = mesh;
    this.board = board;
    this.doc = doc;
    this.isOpen = false;
    this.tool = { mode: 'pen', colour: MARKERS[0].colour, size: SIZES[1].px };
    this.overlay = null;
    this.stroke = null;
    this.raycaster = new THREE.Raycaster();
    this.pointer = new THREE.Vector2();
    this.returnView = null;
  }

  /** The board pixel under a client point, or null off the board. */
  pixelAt(clientX, clientY) {
    const cam = this.app.camera;
    const el = this.app.renderer && this.app.renderer.domElement;
    const rect = el && el.getBoundingClientRect ? el.getBoundingClientRect() : { left: 0, top: 0, width: 1, height: 1 };
    this.pointer.set(((clientX - rect.left) / rect.width) * 2 - 1, -((clientY - rect.top) / rect.height) * 2 + 1);
    this.raycaster.setFromCamera(this.pointer, cam);
    const hit = this.raycaster.intersectObject(this.mesh, false)[0];
    return hit && hit.uv ? boardPixel(hit.uv) : null;
  }

  _fly(view, ms = 650) {
    const d = this.app.diegetic;
    if (d && d.flyTo) d.flyTo(view.pos, view.target, ms);
    else {
      this.app.camera.position.set(...view.pos);
      if (this.app.controls) { this.app.controls.target.set(...view.target); this.app.controls.update && this.app.controls.update(); }
    }
  }

  open() {
    if (this.isOpen) return;
    this.isOpen = true;
    const cam = this.app.camera, controls = this.app.controls;
    this.returnView = { pos: cam.position.toArray(), target: controls ? controls.target.toArray() : [0, 0, 0] };
    this._fly(boardView(this.mesh, { fov: cam.fov || 34 }));
    if (controls) controls.enabled = false;
    if (this.doc) this._buildOverlay();
    // Escape leaves the whiteboard, wherever the focus is
    if (typeof window !== 'undefined' && window.addEventListener) {
      this._onKey = (ev) => { if (ev.key === 'Escape' && this.isOpen) { ev.preventDefault(); this.close(); } };
      window.addEventListener('keydown', this._onKey);
    }
  }

  close() {
    if (!this.isOpen) return;
    this.isOpen = false;
    if (this._onKey && typeof window !== 'undefined') { window.removeEventListener('keydown', this._onKey); this._onKey = null; }
    this.stroke = null;
    if (this.overlay) { this.overlay.remove(); this.overlay = null; }
    if (this.app.controls) this.app.controls.enabled = true;
    if (this.returnView) this._fly(this.returnView);
  }

  setTool(mode, opts = {}) {
    this.tool = { ...this.tool, mode, ...opts };
    this._syncButtons();
  }

  _syncButtons() {
    if (!this.overlay) return;
    this.overlay.classList.toggle('erasing', this.tool.mode === 'erase');
    for (const b of this.toolButtons) {
      const on = (b.kind === 'colour' && this.tool.mode === 'pen' && b.value === this.tool.colour)
        || (b.kind === 'size' && b.value === this.tool.size)
        || (b.kind === 'erase' && this.tool.mode === 'erase');
      b.el.classList.toggle('on', on);
      b.el.setAttribute('aria-pressed', on ? 'true' : 'false');
    }
  }

  _buildOverlay() {
    const doc = this.doc;
    ensureStyle(doc);
    const overlay = doc.createElement('div');
    overlay.className = 'wb-overlay';
    overlay.setAttribute('role', 'dialog');
    overlay.setAttribute('aria-label', 'Whiteboard');
    const hint = doc.createElement('div');
    hint.className = 'wb-hint';
    hint.textContent = 'Draw on the board · Done to go back';
    overlay.appendChild(hint);
    const tools = doc.createElement('div');
    tools.className = 'wb-tools';
    overlay.appendChild(tools);
    this.toolButtons = [];
    if (tools.classList && tools.addEventListener) {   // the bar of markers is moved by its gaps and edges
      makeDraggable(tools, tools, { raise: false, keepInView: false, onStart: () => { tools.style.transform = 'none'; }, onReset: () => { tools.style.transform = ''; } });
    }
    const g1 = doc.createElement('div'); g1.className = 'wb-group'; tools.appendChild(g1);
    for (const m of MARKERS) {
      const el = button(doc, g1, { title: `${m.label} marker`, cls: 'swatch', data: { tool: 'pen', colour: m.id },
        onClick: () => this.setTool('pen', { colour: m.colour }) });
      el.style.background = m.colour;
      this.toolButtons.push({ el, kind: 'colour', value: m.colour });
    }
    const g2 = doc.createElement('div'); g2.className = 'wb-group'; tools.appendChild(g2);
    for (const s of SIZES) {
      const el = button(doc, g2, { title: `${s.label} line`, cls: 'size', data: { size: s.id }, onClick: () => this.setTool(this.tool.mode, { size: s.px }) });
      const dotEl = doc.createElement('span');
      const d = Math.round(4 + s.px * 0.9);
      dotEl.style.width = `${d}px`; dotEl.style.height = `${d}px`;
      el.appendChild(dotEl);
      this.toolButtons.push({ el, kind: 'size', value: s.px });
    }
    const g3 = doc.createElement('div'); g3.className = 'wb-group'; tools.appendChild(g3);
    const eraser = button(doc, g3, { label: 'Eraser', title: 'Eraser (rubs out anything on the board)', data: { tool: 'erase' }, onClick: () => this.setTool('erase') });
    this.toolButtons.push({ el: eraser, kind: 'erase' });
    button(doc, g3, { label: 'Clear', title: 'Wipe the board clean', data: { action: 'clear' }, onClick: () => clearBoard(this.board) });
    button(doc, g3, { label: 'Restore', title: "Put the lab's own board back", data: { action: 'restore' }, onClick: () => restoreBoard(this.board) });
    const g4 = doc.createElement('div'); g4.className = 'wb-group'; tools.appendChild(g4);
    button(doc, g4, { label: 'Done', title: 'Done: back to the bench', cls: 'done', data: { action: 'done' }, onClick: () => this.close() });

    // strokes: pointer events (mouse, pen and touch) on the overlay, mapped onto the board by ray
    const down = (ev) => {
      if (ev.target && tools.contains && tools.contains(ev.target)) return;
      const p = this.pixelAt(ev.clientX, ev.clientY);
      if (!p) return;
      if (ev.preventDefault) ev.preventDefault();
      if (overlay.setPointerCapture && ev.pointerId !== undefined) { try { overlay.setPointerCapture(ev.pointerId); } catch (_) { /* ignore */ } }
      this.stroke = { id: ev.pointerId, last: p };
      drawStroke(this.board, [p], this._strokeStyle());
    };
    const move = (ev) => {
      if (!this.stroke || (ev.pointerId !== undefined && ev.pointerId !== this.stroke.id)) return;
      const events = ev.getCoalescedEvents ? ev.getCoalescedEvents() : [ev];
      const pts = [this.stroke.last];
      for (const e of (events.length ? events : [ev])) {
        const p = this.pixelAt(e.clientX, e.clientY);
        if (p) pts.push(p);
      }
      if (pts.length > 1) {
        drawStroke(this.board, pts, this._strokeStyle());
        this.stroke.last = pts[pts.length - 1];
      }
    };
    const up = () => { this.stroke = null; };
    overlay.addEventListener('pointerdown', down);
    overlay.addEventListener('pointermove', move);
    overlay.addEventListener('pointerup', up);
    overlay.addEventListener('pointercancel', up);
    overlay.addEventListener('keydown', (ev) => { if (ev.key === 'Escape') this.close(); });
    this.handlers = { down, move, up };
    doc.body.appendChild(overlay);
    this.overlay = overlay;
    this._syncButtons();
  }

  _strokeStyle() {
    return this.tool.mode === 'erase' ? { erase: true } : { colour: this.tool.colour, size: this.tool.size };
  }
}

/** Adds (or replaces, by id) a place in the toolbar's Go to menu (window.levisimPlaces). */
export function registerPlace(place) {
  if (typeof window === 'undefined') return;
  const list = (window.levisimPlaces = window.levisimPlaces || []);
  const i = list.findIndex(p => p && p.id === place.id);
  if (i >= 0) list.splice(i, 1);
  list.push(place);
}
