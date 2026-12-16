/**
 * The paper inbox: a stackable office in-tray of translucent plastic, labelled PAPERS, on the
 * optical table, with a stack of paper for each kind of paper the lab is built on (experiments,
 * proposals, foundations: two or three stacks, from shared/references.js), each as tall as its
 * papers are many, with a sticky note on top in the kind's colour (the colours of the Papers lists).
 * Hovering it shows "Papers — click to read"; clicking it asks the page to open its papers window
 * (the event 'levisim:open-papers' on window).
 */
import * as THREE from 'three';
import { mergeGeometries } from 'three/addons/utils/BufferGeometryUtils.js';
import { notebooksFor, referencesFor } from './references.js';

/** Colours of the sticky note on a stack, by the kind of paper (as in the Papers lists: experiments
 *  cyan, proposals violet, foundations amber); NEUTRAL for papers with no kind. */
export const KIND_COLOURS = {
  experiment: 0x22d3ee,
  proposal: 0xa78bfa,
  foundation: 0xf5a524,
};
const KIND_ORDER = ['experiment', 'proposal', 'foundation'];
const KIND_NOTES = { experiment: 'Experiments', proposal: 'Proposals', foundation: 'Foundations' };
export const NEUTRAL_COLOUR = 0x94a3b8;
export const OPEN_PAPERS_EVENT = 'levisim:open-papers';

/** Size of the tray (x along the shelf, y up, z into the room). */
export const INBOX_SIZE = { width: 1.5, height: 0.32, depth: 0.74 };

export function kindColour(paper) {
  return (paper && KIND_COLOURS[paper.kind]) ?? NEUTRAL_COLOUR;
}

/** Asks the page to open the papers window. */
export function openPapers() {
  if (typeof window !== 'undefined' && window.dispatchEvent && typeof CustomEvent !== 'undefined') {
    window.dispatchEvent(new CustomEvent(OPEN_PAPERS_EVENT));
  }
}

/** The tray's plastic: translucent, smoke blue (dark mode) or sky blue (light mode). */
export const TRAY_PLASTIC = { dark: 0x2f7fbf, light: 0x38a3e0, opacity: 0.62 };

function labelTexture() {
  if (typeof document === 'undefined' || !document.createElement) return null;
  const canvas = document.createElement('canvas');
  canvas.width = 256;
  canvas.height = 64;
  const ctx = canvas.getContext && canvas.getContext('2d');
  if (!ctx) return null;
  // a white label strip, printed in heavy capitals, as stuck on an office tray
  ctx.fillStyle = '#fbfaf6';
  ctx.fillRect(0, 0, 256, 64);
  ctx.strokeStyle = '#0f172a';
  ctx.lineWidth = 4;
  ctx.strokeRect(4, 4, 248, 56);
  ctx.fillStyle = '#0f172a';
  ctx.font = '900 40px Arial, Helvetica, sans-serif';
  ctx.textAlign = 'center';
  ctx.textBaseline = 'middle';
  ctx.fillText('PAPERS', 128, 34);
  const tex = new THREE.CanvasTexture(canvas);
  tex.colorSpace = THREE.SRGBColorSpace;
  return tex;
}

/** A sticky note: the kind's colour, its name and how many papers are in the stack, in pen. */
function noteTexture(text, colour, count) {
  if (typeof document === 'undefined' || !document.createElement) return null;
  const canvas = document.createElement('canvas');
  canvas.width = 128;
  canvas.height = 128;
  const ctx = canvas.getContext && canvas.getContext('2d');
  if (!ctx || typeof ctx.fillText !== 'function') return null;
  ctx.fillStyle = `#${colour.toString(16).padStart(6, '0')}`;
  ctx.fillRect(0, 0, 128, 128);
  ctx.fillStyle = 'rgba(0,0,0,0.08)';
  ctx.fillRect(0, 0, 128, 18);   // the gummed strip
  ctx.fillStyle = '#111827';
  ctx.textAlign = 'center';
  ctx.textBaseline = 'middle';
  ctx.font = '700 19px "Comic Sans MS", "Segoe Print", cursive, sans-serif';
  ctx.fillText(text, 64, 58);
  ctx.font = '700 30px "Comic Sans MS", "Segoe Print", cursive, sans-serif';
  ctx.fillText(String(count), 64, 94);
  const tex = new THREE.CanvasTexture(canvas);
  tex.colorSpace = THREE.SRGBColorSpace;
  return tex;
}

/**
 * The tray's side wall, in the side's own plane (x along the tray's depth, front at +D/2; y up):
 * tall at the back, sweeping down in a curve to the low front, with a stacking step at the back.
 */
function sideShape(D, H, Hf) {
  const s = new THREE.Shape();
  s.moveTo(-D / 2, 0);
  s.lineTo(D / 2, 0);
  s.lineTo(D / 2, Hf);
  s.quadraticCurveTo(D * 0.05, Hf + 0.01, -D / 2 + 0.12, H - 0.02);
  s.lineTo(-D / 2 + 0.06, H);
  s.lineTo(-D / 2, H);
  s.closePath();
  return s;
}

/** The front lip, seen from the front: Hf tall, with a scooped finger notch in the middle of its top. */
function lipShape(W, Hf, scoopHalf, scoopDepth) {
  const s = new THREE.Shape();
  s.moveTo(-W / 2, 0);
  s.lineTo(W / 2, 0);
  s.lineTo(W / 2, Hf);
  s.lineTo(scoopHalf, Hf);
  s.bezierCurveTo(scoopHalf * 0.55, Hf, scoopHalf * 0.45, Hf - scoopDepth, 0, Hf - scoopDepth);
  s.bezierCurveTo(-scoopHalf * 0.45, Hf - scoopDepth, -scoopHalf * 0.55, Hf, -scoopHalf, Hf);
  s.lineTo(-W / 2, Hf);
  s.closePath();
  return s;
}

/**
 * Builds the tray for `lab` (its papers from referencesFor(lab), or `papers` if given), with its
 * front centred at the origin of the returned group, standing on y = 0 and facing +z: a stackable
 * office in-tray in translucent coloured plastic, with sides sweeping down to a low front lip with a
 * scooped finger notch, a 'PAPERS' label on the lip, and one stack of paper per paper of the lab.
 */
export function createPaperInbox(lab, { papers = null, depth = null } = {}) {
  const list = papers || (lab ? referencesFor(lab) : []);
  const { width: W, height: H } = INBOX_SIZE;
  const D = depth || INBOX_SIZE.depth;
  const Hf = 0.17, t = 0.025;
  const group = new THREE.Group();
  group.name = 'paper-inbox';

  const plastic = new THREE.MeshStandardMaterial({
    color: TRAY_PLASTIC.dark, roughness: 0.22, metalness: 0.0,
    transparent: true, opacity: TRAY_PLASTIC.opacity, depthWrite: false, side: THREE.DoubleSide, name: 'inbox-tray',
  });
  const rim = new THREE.MeshStandardMaterial({ color: 0x1d4f7a, roughness: 0.3, metalness: 0.0, name: 'inbox-rim' });
  const paperMat = new THREE.MeshStandardMaterial({ color: 0xf2f0ea, roughness: 0.85, metalness: 0.0, name: 'inbox-paper' });
  // the tray's parts are collected per material and merged, so the tray costs a few draw calls
  const parts = new Map();
  const part = (geo, mat, x = 0, y = 0, z = 0, rot = null) => {
    const m = new THREE.Object3D();
    m.position.set(x, y, z);
    if (rot) m.rotation.set(...rot);
    m.updateMatrix();
    const g = (geo.index ? geo.toNonIndexed() : geo.clone()).applyMatrix4(m.matrix);
    g.clearGroups();
    for (const key of Object.keys(g.attributes)) if (!['position', 'normal', 'uv'].includes(key)) g.deleteAttribute(key);
    if (!parts.has(mat)) parts.set(mat, []);
    parts.get(mat).push(g);
    return m;
  };
  const box = (mat, w, h, d, x, y, z, rot) => part(new THREE.BoxGeometry(w, h, d), mat, x, y, z, rot);

  // base, with a raised rim round it and four small feet, so trays stack on one another
  box(plastic, W, t, D, 0, 0.012 + t / 2, 0);
  for (const sx of [-1, 1]) for (const sz of [-1, 1]) box(rim, 0.1, 0.012, 0.1, sx * (W / 2 - 0.08), 0.006, sz * (D / 2 - 0.08));
  // the two sides: the profile extruded through the wall's thickness, turned to run front to back
  const sideGeo = new THREE.ExtrudeGeometry(sideShape(D, H, Hf), { depth: t, bevelEnabled: false, curveSegments: 5 });
  sideGeo.rotateY(-Math.PI / 2);                         // profile x -> z (front at +z), extrusion -> -x
  for (const sx of [-1, 1]) part(sideGeo, plastic, sx * (W / 2) + (sx > 0 ? 0 : t), 0.012, 0);
  // the back, and the stacking lugs on its top corners
  box(plastic, W, H, t, 0, 0.012 + H / 2, -D / 2 + t / 2);
  for (const sx of [-1, 1]) box(rim, 0.08, 0.05, 0.1, sx * (W / 2 - 0.04), 0.012 + H + 0.025, -D / 2 + 0.05);
  box(rim, W, 0.02, 0.03, 0, 0.012 + H, -D / 2 + t / 2);
  // the front lip with its scooped finger notch, leaning a little forward
  const lipGeo = new THREE.ExtrudeGeometry(lipShape(W, Hf, 0.34, 0.07), { depth: t, bevelEnabled: false, curveSegments: 6 });
  part(lipGeo, plastic, 0, 0.012, D / 2 - t, [0.12, 0, 0]);
  // a rolled rim along the lip's top edges, either side of the notch
  for (const sx of [-1, 1]) {
    part(new THREE.CylinderGeometry(0.014, 0.014, W / 2 - 0.34, 6), rim,
      sx * (W / 4 + 0.17), 0.012 + Hf * Math.cos(0.12), D / 2 - t / 2 + Hf * Math.sin(0.12), [0, 0, Math.PI / 2]);
  }

  // a stack for each kind of paper, side by side, a little uneven, as tall as it has papers, with a
  // sticky note in the kind's colour on its top sheet (the top sheets are meshes of their own, which
  // the tests sample)
  const kinds = [...KIND_ORDER.filter(k => list.some(p => p.kind === k)), ...(list.some(p => !KIND_COLOURS[p.kind]) ? [null] : [])];
  const n = Math.max(1, kinds.length);
  const gap = 0.07;
  const sw = Math.min(0.42, (W - 2 * t - gap * (n + 1)) / n);
  const stacks = [];
  const floor = 0.012 + t;
  kinds.forEach((kind, i) => {
    const papersHere = list.filter(p => (kind ? p.kind === kind : !KIND_COLOURS[p.kind]));
    const used = n * sw + (n + 1) * gap;
    const x = -used / 2 + gap + sw / 2 + i * (sw + gap);
    const h = Math.min(H * 0.8, 0.035 + 0.009 * papersHere.length);
    const turn = 0.05 * (i % 2 ? 1 : -1);
    const sd = D * 0.62;
    box(paperMat, sw, h, sd, x, floor + h / 2, -0.02, [0, turn, 0]);
    const top = new THREE.Mesh(new THREE.BoxGeometry(sw * 1.01, 0.006, sd * 1.01), paperMat);
    top.position.set(x, floor + h + 0.003, -0.02);
    top.rotation.y = turn;
    top.name = 'inbox-cover';
    group.add(top);
    // the sticky note, in the kind's colour, with the kind written on it, stuck on at a slant
    const colour = kind ? KIND_COLOURS[kind] : NEUTRAL_COLOUR;
    const noteTex = noteTexture(kind ? KIND_NOTES[kind] : 'Papers', colour, papersHere.length);
    const note = new THREE.Mesh(new THREE.PlaneGeometry(sw * 0.8, sw * 0.8),
      new THREE.MeshStandardMaterial({ color: noteTex ? 0xffffff : colour, map: noteTex, roughness: 0.7, name: 'inbox-note' }));
    note.rotation.set(-Math.PI / 2, 0, turn + 0.12 * (i % 2 ? -1 : 1));
    note.position.set(x, floor + h + 0.008, 0.02);
    note.name = 'inbox-note';
    group.add(note);
    stacks.push({ kind, colour, count: papersHere.length, keys: papersHere.map(p => p.key), mesh: top, note });
  });
  for (const [mat, geos] of parts) {
    const merged = new THREE.Mesh(mergeGeometries(geos, false), mat);
    merged.name = mat.name;
    group.add(merged);
    for (const g of geos) g.dispose();
  }

  // the 'PAPERS' label on the front of the lip, below the notch
  const tex = labelTexture();
  const labelMat = new THREE.MeshStandardMaterial({ color: 0xffffff, map: tex, roughness: 0.6, name: 'inbox-label' });
  const label = new THREE.Mesh(new THREE.PlaneGeometry(0.56, 0.14), labelMat);
  label.name = 'inbox-label';
  const lift = 0.012 + 0.075;
  label.position.set(0, lift * Math.cos(0.12), D / 2 + 0.004 + lift * Math.sin(0.12));
  label.rotation.x = 0.12;
  group.add(label);

  // the hover highlight: a glowing outline of the tray, shown by the DiegeticController
  const outline = new THREE.LineSegments(
    new THREE.EdgesGeometry(new THREE.BoxGeometry(W + 0.06, H + 0.12, D + 0.08)),
    new THREE.LineBasicMaterial({ color: 0x38bdf8, toneMapped: false }),
  );
  outline.position.y = (H + 0.12) / 2;   // from the surface it stands on, not into it
  outline.visible = false;
  group.add(outline);

  group.traverse((o) => { o.castShadow = false; o.receiveShadow = false; });
  group.userData.lab = lab;
  group.userData.depth = D;
  group.userData.papers = stacks;
  group.userData.notebookCount = list.filter(p => notebooksFor(p).length > 0).length;
  group.userData.highlight = outline;
  group.userData.label = label;
  group.userData.connected = false;
  group.userData.applyTheme = (mode) => { plastic.color.setHex(mode === 'light' ? TRAY_PLASTIC.light : TRAY_PLASTIC.dark); };
  return group;
}

/** The tooltip and the click of the tray, as a DiegeticController item (see shared/diegetic_ux.js). */
export function paperInboxControl(inbox) {
  const parts = inbox.userData.papers.map(p => `${p.count} ${p.kind ? KIND_NOTES[p.kind].toLowerCase() : 'papers'}`);
  const nbCount = inbox.userData.notebookCount || 0;
  if (nbCount > 0) parts.push(`${nbCount} ${nbCount === 1 ? 'notebook' : 'notebooks'}`);
  const keys = parts.join(' · ');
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
