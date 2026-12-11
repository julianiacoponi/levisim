/**
 * The trophy podium above the whiteboard: a three-step podium with a place for each of the lab's
 * missions, which are bronze, silver and gold in their order in the Missions panel: gold on the
 * middle step (the tallest), silver on the left, bronze on the right. A trophy stands on its step
 * once its mission is done. Every trophy is the same levisim cup, in the lab's own colour, as in the
 * logo's 'v': a cone open upwards with its pearl trapped at the focus, its stem, base and rim in the
 * medal's metal, its two handles floating beside it, held there by a crackle of current, and a
 * plaque that names the achievement. Missions done are read from the Missions panel's store
 * (ux/missions.js, which sends 'levisim:mission-done' when one is done, and 'levisim:missions-reset'
 * when the missions are reset), so the podium is right on every visit, with or without the panel.
 */
import * as THREE from 'three';
import { MISSIONS } from '../ux/content.js';

export const MISSIONS_STORE_KEY = 'levisim_ux_missions_v1';
export const TROPHY_TITLES_KEY = 'levisim_ux_mission_titles_v1';
export const MISSION_DONE_EVENT = 'levisim:mission-done';
export const MISSIONS_RESET_EVENT = 'levisim:missions-reset';

/** The medals, in the order of a lab's missions */
export const MEDALS = [
  { id: 'bronze', name: 'Bronze', color: 0xc07a3a, css: '#cd7f32' },
  { id: 'silver', name: 'Silver', color: 0xd4d9df, css: '#c0c6cc' },
  { id: 'gold', name: 'Gold', color: 0xe0b23c, css: '#e5b93b' },
];
/** The medal of the i-th mission of a lab */
export function medalOf(i) { return MEDALS[Math.min(MEDALS.length - 1, Math.max(0, i))]; }

/** Each lab's own colour (its card on the landing page), for the cups of its trophies */
export const LAB_COLOURS = {
  free_space_tweezer: 0xf43f5e,
  coherent_scattering_cavity: 0xf59e0b,
  paul_trap: 0x38bdf8,
  magnetic_trap: 0x10b981,
  two_tone_entanglement: 0xa855f7,
  dark_focus_tweezer: 0x84cc16,
};
export const TROPHY_PLACE = { id: 'trophies', label: 'Trophy podium', order: 45 };

// the steps: 1st (gold) in the middle and tallest, 2nd (silver) on the left, 3rd (bronze) on the
// right; low enough that the trophies clear the cable tray along the wall above the shelf
const TROPHY_SCALE = 0.8;
const STEPS = [
  { x: 0, h: 0.26, label: '1' },
  { x: -0.86, h: 0.17, label: '2' },
  { x: 0.86, h: 0.1, label: '3' },
];
const STEP_W = 0.84, STEP_D = 0.56;

function readJSON(key) {
  try { return JSON.parse(window.localStorage.getItem(key)) || {}; } catch (_) { return {}; }
}

/** The missions done in `lab`, in the order of the lab's missions: [{ id, title, index, medal }]. */
export function missionsDone(lab) {
  if (typeof window === 'undefined') return [];
  const ids = new Set(readJSON(MISSIONS_STORE_KEY)[lab] || []);
  const titles = readJSON(TROPHY_TITLES_KEY)[lab] || {};
  const list = MISSIONS[lab] || [];
  const known = list.map((m, index) => ({ id: m.id, title: m.title, index, medal: medalOf(index) })).filter(m => ids.has(m.id));
  // (a mission no longer in the panel keeps its trophy, after the others)
  const extra = [...ids].filter(id => !list.some(m => m.id === id))
    .map((id, k) => ({ id, title: titles[id] || String(id).replace(/_/g, ' '), index: list.length + k, medal: medalOf(list.length + k) }));
  return [...known, ...extra];
}

function canvasTexture(w, h, draw) {
  if (typeof document === 'undefined') return null;
  const c = document.createElement('canvas');
  c.width = w; c.height = h;
  const ctx = c.getContext && c.getContext('2d');
  if (!ctx || typeof ctx.fillText !== 'function') return null;
  draw(ctx, w, h);
  const tex = new THREE.CanvasTexture(c);
  tex.colorSpace = THREE.SRGBColorSpace;
  tex.anisotropy = 4;
  return tex;
}

/** The plaque on a trophy's base, in the medal's metal: '|gold⟩' (or silver, bronze) and what was achieved. */
function plaqueTexture(medal, title) {
  const tones = { bronze: ['#e8b07a', '#c07a3a', '#8a5222'], silver: ['#f4f6f8', '#c5cbd2', '#98a0a9'], gold: ['#f3dc8a', '#d4ac3e', '#a8842a'] }[medal.id];
  return canvasTexture(320, 120, (ctx, w, h) => {
    const g = ctx.createLinearGradient(0, 0, w, h);
    g.addColorStop(0, tones[0]); g.addColorStop(0.5, tones[1]); g.addColorStop(1, tones[2]);
    ctx.fillStyle = g;
    ctx.fillRect(0, 0, w, h);
    ctx.strokeStyle = '#6b5214'; ctx.lineWidth = 5; ctx.strokeRect(5, 5, w - 10, h - 10);
    ctx.fillStyle = '#2b2108';
    ctx.textAlign = 'center';
    ctx.textBaseline = 'middle';
    ctx.font = '800 22px "DejaVu Sans Mono", ui-monospace, monospace';
    ctx.fillText(`|${medal.id}⟩`, w / 2, 30);
    // the achievement, in up to two lines that fit
    const words = String(title).split(/\s+/);
    let size = 30, lines;
    for (; size >= 14; size -= 2) {
      ctx.font = `700 ${size}px Arial, Helvetica, sans-serif`;
      lines = [''];
      for (const wd of words) {
        const t = lines[lines.length - 1] ? `${lines[lines.length - 1]} ${wd}` : wd;
        if (ctx.measureText(t).width <= w - 30) lines[lines.length - 1] = t;
        else lines.push(wd);
      }
      if (lines.length <= 2 && lines.every(l => ctx.measureText(l).width <= w - 30)) break;
    }
    lines.slice(0, 2).forEach((l, i, a) => ctx.fillText(l, w / 2, a.length === 1 ? 78 : 64 + i * (size + 2)));
  });
}

/** The steps' numbers, side by side in one texture (one 128-pixel square each). */
function stepNumbersTexture(labels) {
  return canvasTexture(128 * labels.length, 128, (ctx, w, h) => {
    ctx.fillStyle = '#0f172a';
    ctx.fillRect(0, 0, w, h);
    ctx.font = '900 84px "DejaVu Sans Mono", ui-monospace, monospace';
    ctx.textAlign = 'center';
    ctx.textBaseline = 'middle';
    // each number in its step's medal: 1 gold, 2 silver, 3 bronze
    const ink = ['#e5b93b', '#c0c6cc', '#cd7f32'];
    labels.forEach((l, i) => { ctx.fillStyle = ink[i] || '#e8452c'; ctx.fillText(l, 128 * i + 64, h / 2 + 4); });
  });
}

/** Geometries, each moved to its place (and its uvs to a part of a texture), merged into one, so that
 *  the podium costs one draw call per material. parts: [{ geo, at: [x, y, z], uv?: [u0, du] }] */
function mergeParts(parts) {
  const pos = [], nor = [], uvs = [];
  for (const { geo, at, uv } of parts) {
    const g = (geo.index ? geo.toNonIndexed() : geo);
    g.translate(at[0], at[1], at[2]);
    pos.push(...g.attributes.position.array);
    nor.push(...g.attributes.normal.array);
    const u = g.attributes.uv.array;
    for (let i = 0; i < u.length; i += 2) uvs.push(uv ? uv[0] + uv[1] * u[i] : u[i], u[i + 1]);
  }
  const out = new THREE.BufferGeometry();
  out.setAttribute('position', new THREE.Float32BufferAttribute(pos, 3));
  out.setAttribute('normal', new THREE.Float32BufferAttribute(nor, 3));
  out.setAttribute('uv', new THREE.Float32BufferAttribute(uvs, 2));
  return out;
}

/**
 * One levisim trophy, about 0.62 tall, standing on y = 0: its cup in `cupColour` (the lab's), its
 * metal in `metal` (the medal's), `plaque` its plaque's texture. The handles float free of the cup
 * with a flicker of current between them; userData.animate(t) moves them (the podium calls it as it
 * is drawn).
 */
export function createTrophy(plaque = null, { cupColour = 0xe8452c, metal = 0xd8b24a } = {}) {
  const g = new THREE.Group();
  g.name = 'trophy';
  const metalMat = new THREE.MeshStandardMaterial({ color: metal, metalness: 0.95, roughness: 0.26 });
  const base = new THREE.MeshStandardMaterial({ color: 0x1b2230, metalness: 0.3, roughness: 0.6 });
  const cup = new THREE.MeshStandardMaterial({ color: cupColour, emissive: cupColour, emissiveIntensity: 0.4, metalness: 0.2, roughness: 0.35, transparent: true, opacity: 0.9, side: THREE.DoubleSide });
  const pearl = new THREE.MeshStandardMaterial({ color: 0xf2f4f7, emissive: 0xffe7dc, emissiveIntensity: 0.35, roughness: 0.15, metalness: 0.1 });
  const add = (parent, geo, mat, y) => { const m = new THREE.Mesh(geo, mat); m.position.y = y; parent.add(m); return m; };
  add(g, new THREE.BoxGeometry(0.34, 0.12, 0.26), base, 0.06);
  if (plaque) {
    const p = new THREE.Mesh(new THREE.PlaneGeometry(0.3, 0.1), new THREE.MeshStandardMaterial({ map: plaque, metalness: 0.6, roughness: 0.4 }));
    p.position.set(0, 0.06, 0.131);
    p.name = 'trophy:plaque';
    g.add(p);
  }
  add(g, new THREE.CylinderGeometry(0.1, 0.12, 0.03, 16), metalMat, 0.135);
  add(g, new THREE.CylinderGeometry(0.022, 0.035, 0.16, 10), metalMat, 0.23);
  add(g, new THREE.SphereGeometry(0.035, 10, 8), metalMat, 0.31);
  // the cup: the logo's cone, open upwards, narrowing to its focus, with a rim of the medal's metal
  add(g, new THREE.CylinderGeometry(0.15, 0.03, 0.24, 20, 1, true), cup, 0.45);
  add(g, new THREE.TorusGeometry(0.15, 0.012, 6, 24), metalMat, 0.57).rotation.x = Math.PI / 2;
  // the handles, free of the cup: each a C of metal floating a little way out, bobbing and tilting,
  // tied to the cup by two flickering threads of current
  const handles = [];
  const sparkMat = new THREE.LineBasicMaterial({ color: 0xbfe9ff, transparent: true, opacity: 0.9, toneMapped: false });
  for (const s of [-1, 1]) {
    const h = add(g, new THREE.TorusGeometry(0.06, 0.012, 6, 14, Math.PI * 1.2), metalMat, 0.47);
    h.position.x = s * 0.2;
    h.rotation.z = s > 0 ? -Math.PI * 0.6 : Math.PI * 0.4;
    h.name = 'trophy:handle';
    const geo = new THREE.BufferGeometry();
    geo.setAttribute('position', new THREE.BufferAttribute(new Float32Array(2 * 4 * 2 * 3), 3));
    const spark = new THREE.LineSegments(geo, sparkMat);
    spark.name = 'trophy:current';
    spark.frustumCulled = false;
    g.add(spark);
    handles.push({ mesh: h, side: s, spark, seed: s > 0 ? 1.7 : 0.3 });
  }
  // the pearl, trapped at the focus, and its soft light
  const bead = add(g, new THREE.SphereGeometry(0.035, 14, 10), pearl, 0.37);
  bead.name = 'trophy:pearl';
  const c = new THREE.Color(cupColour);
  const glowTex = canvasTexture(64, 64, (ctx, w, h) => {
    const rg = ctx.createRadialGradient(w / 2, h / 2, 0, w / 2, h / 2, w / 2);
    rg.addColorStop(0, `rgba(${Math.round(255 * c.r)},${Math.round(255 * c.g)},${Math.round(255 * c.b)},0.8)`);
    rg.addColorStop(1, 'rgba(0,0,0,0)');
    ctx.fillStyle = rg; ctx.fillRect(0, 0, w, h);
  });
  if (glowTex) {
    const glow = new THREE.Sprite(new THREE.SpriteMaterial({ map: glowTex, transparent: true, depthWrite: false, blending: THREE.AdditiveBlending }));
    glow.scale.setScalar(0.18);
    glow.position.y = 0.37;
    g.add(glow);
  }
  /** moves the floating handles and redraws the current that holds them, at time t (s) */
  g.userData.animate = (t) => {
    for (const hd of handles) {
      const bob = 0.012 * Math.sin(2.2 * t + hd.seed * 3);
      const out = 0.2 + 0.008 * Math.sin(1.3 * t + hd.seed);
      hd.mesh.position.set(hd.side * out, 0.47 + bob, 0);
      hd.mesh.rotation.y = 0.12 * Math.sin(1.7 * t + hd.seed);
      // two jagged threads from the cup's side to the handle, re-drawn a few times a second
      const arr = hd.spark.geometry.attributes.position.array;
      const tick = Math.floor(t * 14 + hd.seed * 10);
      let k = 0;
      for (const dy of [0.05, -0.05]) {
        const x0 = hd.side * 0.125, x1 = hd.side * (out - 0.05), y0 = 0.47 + dy * 0.8, y1 = 0.47 + bob + dy;
        let px = x0, py = y0, pz = 0;
        for (let i = 1; i <= 4; i++) {
          const u = i / 4;
          const r = (n) => { const v = Math.sin((tick + n) * 12.9898 + hd.seed * 78.233 + dy * 100) * 43758.5453; return v - Math.floor(v) - 0.5; };
          const nx = x0 + (x1 - x0) * u, ny = y0 + (y1 - y0) * u + (i < 4 ? 0.025 * r(i) : 0), nz = i < 4 ? 0.025 * r(i + 7) : 0;
          arr[k++] = px; arr[k++] = py; arr[k++] = pz;
          arr[k++] = nx; arr[k++] = ny; arr[k++] = nz;
          px = nx; py = ny; pz = nz;
        }
      }
      hd.spark.geometry.attributes.position.needsUpdate = true;
      hd.spark.material.opacity = 0.55 + 0.45 * Math.abs(Math.sin(31 * t + hd.seed));
    }
  };
  g.userData.animate(0);
  g.userData.height = 0.62;
  return g;
}

/**
 * The podium of `lab`, standing on y = 0 and facing +z, with `slots` places (three: one per mission
 * of a lab). userData.refresh() puts a trophy on the step of each mission done; userData.count is
 * how many there are; userData.hit is the mesh to click.
 */
export function createTrophyPodium(lab, { slots = 3 } = {}) {
  const group = new THREE.Group();
  group.name = 'trophy-podium';
  const stone = new THREE.MeshStandardMaterial({ color: 0xe9edf2, roughness: 0.55, metalness: 0.05 });
  const trim = new THREE.MeshStandardMaterial({ color: 0xd8b24a, metalness: 0.9, roughness: 0.3 });
  const steps = STEPS.slice(0, Math.max(1, Math.min(STEPS.length, slots)));
  // the steps, their gold bands and their numbers: three meshes in all (each band's top a little
  // below its step's top, so that the two never share a plane and flicker)
  const blocks = new THREE.Mesh(mergeParts(steps.map(st => ({ geo: new THREE.BoxGeometry(STEP_W, st.h, STEP_D), at: [st.x, st.h / 2, 0] }))), stone);
  blocks.name = 'trophy-podium:steps';
  const bands = new THREE.Mesh(mergeParts(steps.map(st => ({ geo: new THREE.BoxGeometry(STEP_W + 0.01, 0.025, STEP_D + 0.01), at: [st.x, st.h - 0.022, 0] }))), trim);
  bands.name = 'trophy-podium:bands';
  group.add(blocks, bands);
  const numbers = stepNumbersTexture(steps.map(st => st.label));
  if (numbers) {
    const n = steps.length;
    const faces = new THREE.Mesh(
      mergeParts(steps.map((st, i) => {
        const a = Math.min(0.16, st.h * 0.8);
        return { geo: new THREE.PlaneGeometry(a, a), at: [st.x, st.h * 0.45, STEP_D / 2 + 0.002], uv: [i / n, 1 / n] };
      })),
      new THREE.MeshStandardMaterial({ map: numbers, roughness: 0.5 }),
    );
    faces.name = 'trophy-podium:numbers';
    group.add(faces);
  }
  const tops = steps.map(st => ({ x: st.x, y: st.h, trophy: null }));
  // the outline the pointer lights (the DiegeticController shows it)
  const outline = new THREE.LineSegments(
    new THREE.EdgesGeometry(new THREE.BoxGeometry(STEP_W * 3 + 0.3, 0.85, STEP_D + 0.2)),
    new THREE.LineBasicMaterial({ color: 0xfacc15, toneMapped: false }),
  );
  outline.position.y = 0.42;
  outline.visible = false;
  outline.name = 'trophy-podium:highlight';
  group.add(outline);
  group.userData.outline = outline;
  group.userData.tops = tops;
  group.userData.count = 0;
  group.userData.lab = lab;
  // the steps by medal: gold in the middle (step 0), silver on the left (1), bronze on the right (2)
  const STEP_OF = { gold: 0, silver: 1, bronze: 2 };
  const cupColour = LAB_COLOURS[lab] || 0xe8452c;
  group.userData.refresh = () => {
    const done = missionsDone(lab);
    const onStep = new Map();
    for (const m of done) {
      const i = STEP_OF[m.medal.id];
      if (i != null && i < tops.length && !onStep.has(i)) onStep.set(i, m);
    }
    tops.forEach((top, i) => {
      const m = onStep.get(i);
      if (m && (!top.trophy || top.trophy.userData.missionId !== m.id)) {
        if (top.trophy) group.remove(top.trophy);
        top.trophy = createTrophy(plaqueTexture(m.medal, m.title), { cupColour, metal: m.medal.color });
        top.trophy.userData.missionId = m.id;
        top.trophy.userData.title = m.title;
        top.trophy.userData.medal = m.medal.id;
        top.trophy.position.set(top.x, top.y, 0.02);
        top.trophy.scale.setScalar(TROPHY_SCALE);
        group.add(top.trophy);
      } else if (!m && top.trophy) {
        group.remove(top.trophy);
        top.trophy = null;
      }
    });
    group.userData.count = done.length;
    return done.length;
  };
  // the floating handles move as the podium is drawn (the steps' mesh is drawn every frame it is in view)
  const clock = () => (typeof performance !== 'undefined' ? performance.now() : Date.now()) / 1000;
  blocks.onBeforeRender = () => {
    const t = clock();
    for (const top of tops) if (top.trophy) top.trophy.userData.animate(t);
  };
  group.userData.refresh();
  if (typeof window !== 'undefined' && window.addEventListener) {
    window.addEventListener(MISSION_DONE_EVENT, () => group.userData.refresh());
    window.addEventListener(MISSIONS_RESET_EVENT, () => group.userData.refresh());
    window.addEventListener('storage', (ev) => { if (!ev || ev.key === MISSIONS_STORE_KEY) group.userData.refresh(); });
  }
  return group;
}
