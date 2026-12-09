/**
 * The paper inbox: a stackable office in-tray of translucent plastic, labelled PAPERS, on the
 * back-wall shelf of the lab room, with one stack of paper for each paper the lab is built on
 * (shared/references.js), its top sheet coloured by the paper's kind.
 * Hovering it shows "Papers — click to read"; clicking it asks the page to open its papers window
 * (the event 'levisim:open-papers' on window).
 */
import * as THREE from 'three';
import { mergeGeometries } from 'three/addons/utils/BufferGeometryUtils.js';
import { referencesFor } from './references.js';

/** Colours of the top sheet of a stack, by the kind of paper; NEUTRAL when a paper has no kind. */
export const KIND_COLOURS = {
  experiment: 0x2563eb,
  proposal: 0xf59e0b,
  foundation: 0x16a34a,
};
export const NEUTRAL_COLOUR = 0x94a3b8;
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
export function createPaperInbox(lab, { papers = null } = {}) {
  const list = papers || (lab ? referencesFor(lab) : []);
  const { width: W, height: H, depth: D } = INBOX_SIZE;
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

  // one stack for each paper, side by side, a little uneven, its top sheet in the colour of its kind
  // (the top sheets are meshes of their own, which the tests sample; the flaps are merged by colour)
  const n = Math.max(1, list.length);
  const gap = 0.05;
  const sw = Math.min(0.62, (W - 2 * t - gap * (n + 1)) / n);
  const stacks = [];
  const floor = 0.012 + t;
  const coverMats = new Map();
  list.forEach((paper, i) => {
    const used = n * sw + (n + 1) * gap;
    const x = -used / 2 + gap + sw / 2 + i * (sw + gap);
    const h = 0.07 + 0.035 * ((i * 7) % 3);
    const turn = 0.04 * (i % 2 ? 1 : -1);
    box(paperMat, sw, h, D * 0.74, x, floor + h / 2, -0.02, [0, turn, 0]);
    const colour = kindColour(paper);
    if (!coverMats.has(colour)) coverMats.set(colour, new THREE.MeshStandardMaterial({ color: colour, roughness: 0.6, metalness: 0.0, name: 'inbox-cover' }));
    const coverMat = coverMats.get(colour);
    const cover = new THREE.Mesh(new THREE.BoxGeometry(sw * 1.01, 0.012, D * 0.75), coverMat);
    cover.position.set(x, floor + h + 0.006, -0.02);
    cover.rotation.y = turn;
    cover.name = 'inbox-cover';
    group.add(cover);
    // the paper's first page lifts a little at the front, as on a real stack
    box(coverMat, sw * 0.98, 0.012, 0.12, x, floor + h + 0.025, D * 0.3, [-0.25, 0, 0]);
    stacks.push({ key: paper.key, kind: paper.kind || null, colour, mesh: cover });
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
  group.userData.papers = stacks;
  group.userData.highlight = outline;
  group.userData.label = label;
  group.userData.connected = false;
  group.userData.applyTheme = (mode) => { plastic.color.setHex(mode === 'light' ? TRAY_PLASTIC.light : TRAY_PLASTIC.dark); };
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
