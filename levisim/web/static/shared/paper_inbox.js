/**
 * The paper inbox: a desk letter tray on the back-wall shelf of the lab room, with one stack of
 * paper for each paper the lab is built on (shared/references.js), coloured by the paper's kind.
 * Hovering it shows "Papers — click to read"; clicking it asks the page to open its papers window
 * (the event 'levisim:open-papers' on window).
 */
import * as THREE from 'three';
import { referencesFor } from './references.js';

/** Colours of the top sheet of a stack, by the kind of paper; NEUTRAL when a paper has no kind. */
export const KIND_COLOURS = {
  experiment: 0x2563eb,
  proposal: 0xf59e0b,
  foundation: 0x16a34a,
};
export const NEUTRAL_COLOUR = 0xe5e7eb;
export const OPEN_PAPERS_EVENT = 'levisim:open-papers';

/** Size of the tray (x along the shelf, y up, z into the room). */
export const INBOX_SIZE = { width: 1.5, height: 0.32, depth: 0.62 };

export function kindColour(paper) {
  return (paper && KIND_COLOURS[paper.kind]) ?? NEUTRAL_COLOUR;
}

/** Asks the page to open the papers window. */
export function openPapers() {
  if (typeof window !== 'undefined' && window.dispatchEvent && typeof CustomEvent !== 'undefined') {
    window.dispatchEvent(new CustomEvent(OPEN_PAPERS_EVENT));
  }
}

function labelTexture() {
  if (typeof document === 'undefined' || !document.createElement) return null;
  const canvas = document.createElement('canvas');
  canvas.width = 128;
  canvas.height = 32;
  const ctx = canvas.getContext && canvas.getContext('2d');
  if (!ctx) return null;
  ctx.fillStyle = '#f4f1e8';
  ctx.fillRect(0, 0, 128, 32);
  ctx.strokeStyle = '#1f2937';
  ctx.lineWidth = 2;
  ctx.strokeRect(2, 2, 124, 28);
  ctx.fillStyle = '#111827';
  ctx.font = '700 20px Arial, Helvetica, sans-serif';
  ctx.textAlign = 'center';
  ctx.textBaseline = 'middle';
  ctx.fillText('Papers', 64, 17);
  const tex = new THREE.CanvasTexture(canvas);
  tex.colorSpace = THREE.SRGBColorSpace;
  return tex;
}

/**
 * Builds the tray for `lab` (its papers from referencesFor(lab), or `papers` if given), with its
 * front centred at the origin of the returned group, standing on y = 0 and facing +z.
 */
export function createPaperInbox(lab, { papers = null } = {}) {
  const list = papers || (lab ? referencesFor(lab) : []);
  const { width: W, height: H, depth: D } = INBOX_SIZE;
  const group = new THREE.Group();
  group.name = 'paper-inbox';

  const plastic = new THREE.MeshStandardMaterial({ color: 0x1f2329, roughness: 0.45, metalness: 0.1, name: 'inbox-tray' });
  const paperMat = new THREE.MeshStandardMaterial({ color: 0xf2f0ea, roughness: 0.85, metalness: 0.0, name: 'inbox-paper' });
  const box = (mat, w, h, d, x, y, z) => {
    const m = new THREE.Mesh(new THREE.BoxGeometry(w, h, d), mat);
    m.position.set(x, y, z);
    group.add(m);
    return m;
  };
  // the tray: base, back, two sides, and a low front lip with a finger notch's worth of gap
  const t = 0.03;
  box(plastic, W, t, D, 0, t / 2, 0);
  box(plastic, W, H, t, 0, H / 2, -D / 2 + t / 2);
  for (const s of [-1, 1]) box(plastic, t, H, D, s * (W / 2 - t / 2), H / 2, 0);
  box(plastic, W, H * 0.42, t, 0, H * 0.21, D / 2 - t / 2);

  // one stack for each paper, side by side, a little uneven, its top sheet in the colour of its kind
  const n = Math.max(1, list.length);
  const gap = 0.05;
  const sw = Math.min(0.62, (W - 2 * t - gap * (n + 1)) / n);
  const stacks = [];
  list.forEach((paper, i) => {
    const used = n * sw + (n + 1) * gap;
    const x = -used / 2 + gap + sw / 2 + i * (sw + gap);
    const h = 0.07 + 0.035 * ((i * 7) % 3);
    const pile = box(paperMat, sw, h, D * 0.78, x, t + h / 2, 0.0);
    pile.rotation.y = 0.04 * (i % 2 ? 1 : -1);
    const colour = kindColour(paper);
    const coverMat = new THREE.MeshStandardMaterial({ color: colour, roughness: 0.6, metalness: 0.0, name: 'inbox-cover' });
    const cover = box(coverMat, sw * 1.01, 0.012, D * 0.79, x, t + h + 0.006, 0.0);
    cover.rotation.y = pile.rotation.y;
    // the paper's first page lifts a little at the front, as on a real stack
    const flap = box(coverMat, sw * 0.98, 0.012, 0.12, x, t + h + 0.025, D * 0.33);
    flap.rotation.x = -0.25;
    stacks.push({ key: paper.key, kind: paper.kind || null, colour, mesh: cover });
  });

  // the 'Papers' label on the front lip
  const tex = labelTexture();
  const labelMat = new THREE.MeshStandardMaterial({ color: 0xffffff, map: tex, roughness: 0.6, name: 'inbox-label' });
  const label = new THREE.Mesh(new THREE.PlaneGeometry(0.56, 0.14), labelMat);
  label.position.set(0, H * 0.21, D / 2 + 0.002);
  group.add(label);

  // the hover highlight: a glowing outline of the tray, shown by the DiegeticController
  const outline = new THREE.LineSegments(
    new THREE.EdgesGeometry(new THREE.BoxGeometry(W + 0.06, H + 0.1, D + 0.06)),
    new THREE.LineBasicMaterial({ color: 0x38bdf8, toneMapped: false }),
  );
  outline.position.y = (H + 0.1) / 2 - 0.02;
  outline.visible = false;
  group.add(outline);

  group.traverse((o) => { o.castShadow = false; o.receiveShadow = false; });
  group.userData.lab = lab;
  group.userData.papers = stacks;
  group.userData.highlight = outline;
  group.userData.connected = false;
  return group;
}

/** The tooltip and the click of the tray, as a DiegeticController item (see shared/diegetic_ux.js). */
export function paperInboxControl(inbox) {
  const keys = inbox.userData.papers.map(p => p.key).join(' · ');
  return {
    object: inbox,
    highlightRing: inbox.userData.highlight,
    title: 'Papers — click to read',
    hint: keys || 'The papers behind the labs',
    onClick: () => openPapers(),
  };
}

/**
 * Registers the tray with the lab's DiegeticController (hover highlight and tooltip, click to open
 * the papers). Returns true once it is registered.
 */
export function connectPaperInbox(inbox, diegetic) {
  if (!inbox || inbox.userData.connected || !diegetic || typeof diegetic.register !== 'function') return false;
  diegetic.register(paperInboxControl(inbox));
  inbox.userData.connected = true;
  return true;
}
