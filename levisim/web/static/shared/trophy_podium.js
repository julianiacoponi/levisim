/**
 * The trophy podium above the whiteboard: a three-step podium (1st in the middle, 2nd on the left,
 * 3rd on the right) with a place for each of the lab's missions, and a trophy on a step for each
 * mission done. Every trophy is the same levisim cup: a red tweezer cone, as in the logo's 'v', with
 * its pearl trapped at the focus, on a gold stem and a dark base with a plaque that names what was
 * achieved. Missions done are read from the Missions panel's store (ux/missions.js, which also keeps
 * each mission's title for the plaques and sends 'levisim:mission-done' when one is done), so the
 * podium is right on every visit, with or without the Missions panel open.
 */
import * as THREE from 'three';

export const MISSIONS_STORE_KEY = 'levisim_ux_missions_v1';
export const TROPHY_TITLES_KEY = 'levisim_ux_mission_titles_v1';
export const MISSION_DONE_EVENT = 'levisim:mission-done';
export const TROPHY_PLACE = { id: 'trophies', label: 'Trophy podium', order: 45 };

// the steps, in mission order: 1st in the middle (tallest), 2nd on the left, 3rd on the right; low
// enough that the trophies clear the cable tray along the wall above the shelf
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

/** The missions done in `lab`, in the order they were done: [{ id, title }]. */
export function missionsDone(lab) {
  if (typeof window === 'undefined') return [];
  const ids = (readJSON(MISSIONS_STORE_KEY)[lab] || []);
  const titles = readJSON(TROPHY_TITLES_KEY)[lab] || {};
  return ids.map(id => ({ id, title: titles[id] || String(id).replace(/_/g, ' ') }));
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

/** The plaque on a trophy's base: brass, with 'MISSION n' and what was achieved. */
function plaqueTexture(n, title) {
  return canvasTexture(320, 120, (ctx, w, h) => {
    const g = ctx.createLinearGradient(0, 0, w, h);
    g.addColorStop(0, '#e9cf7a'); g.addColorStop(0.5, '#c9a43f'); g.addColorStop(1, '#a8842a');
    ctx.fillStyle = g;
    ctx.fillRect(0, 0, w, h);
    ctx.strokeStyle = '#6b5214'; ctx.lineWidth = 5; ctx.strokeRect(5, 5, w - 10, h - 10);
    ctx.fillStyle = '#2b2108';
    ctx.textAlign = 'center';
    ctx.textBaseline = 'middle';
    ctx.font = '800 22px "DejaVu Sans Mono", ui-monospace, monospace';
    ctx.fillText(`|mission ${n}⟩`, w / 2, 30);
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
    ctx.fillStyle = '#e8452c';
    ctx.font = '900 84px "DejaVu Sans Mono", ui-monospace, monospace';
    ctx.textAlign = 'center';
    ctx.textBaseline = 'middle';
    labels.forEach((l, i) => ctx.fillText(l, 128 * i + 64, h / 2 + 4));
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

/** One levisim trophy, about 0.62 tall, standing on y = 0; `plaque` is its plaque's texture. */
export function createTrophy(plaque = null) {
  const g = new THREE.Group();
  g.name = 'trophy';
  const gold = new THREE.MeshStandardMaterial({ color: 0xd8b24a, metalness: 0.95, roughness: 0.28 });
  const base = new THREE.MeshStandardMaterial({ color: 0x1b2230, metalness: 0.3, roughness: 0.6 });
  const red = new THREE.MeshStandardMaterial({ color: 0xe8452c, emissive: 0xe8452c, emissiveIntensity: 0.45, metalness: 0.2, roughness: 0.35, transparent: true, opacity: 0.9 });
  const pearl = new THREE.MeshStandardMaterial({ color: 0xf2f4f7, emissive: 0xffd9cc, emissiveIntensity: 0.35, roughness: 0.15, metalness: 0.1 });
  const add = (geo, mat, y) => { const m = new THREE.Mesh(geo, mat); m.position.y = y; g.add(m); return m; };
  add(new THREE.BoxGeometry(0.34, 0.12, 0.26), base, 0.06);
  if (plaque) {
    const p = new THREE.Mesh(new THREE.PlaneGeometry(0.3, 0.1), new THREE.MeshStandardMaterial({ map: plaque, metalness: 0.6, roughness: 0.4 }));
    p.position.set(0, 0.06, 0.131);
    p.name = 'trophy:plaque';
    g.add(p);
  }
  add(new THREE.CylinderGeometry(0.1, 0.12, 0.03, 16), gold, 0.135);
  add(new THREE.CylinderGeometry(0.022, 0.035, 0.16, 10), gold, 0.23);
  add(new THREE.SphereGeometry(0.035, 10, 8), gold, 0.31);
  // the cup: the logo's red cone, open upwards, narrowing to its focus, with a gold rim and handles
  add(new THREE.CylinderGeometry(0.15, 0.03, 0.24, 20, 1, true), red, 0.45).material.side = THREE.DoubleSide;
  add(new THREE.TorusGeometry(0.15, 0.012, 6, 24), gold, 0.57).rotation.x = Math.PI / 2;
  for (const s of [-1, 1]) {
    const h = add(new THREE.TorusGeometry(0.06, 0.012, 6, 14, Math.PI * 1.2), gold, 0.47);
    h.position.x = s * 0.15;
    h.rotation.z = s > 0 ? -Math.PI * 0.6 : Math.PI * 0.4;
  }
  // the pearl, trapped at the focus, and its soft red light
  const bead = add(new THREE.SphereGeometry(0.035, 14, 10), pearl, 0.37);
  bead.name = 'trophy:pearl';
  const glowTex = canvasTexture(64, 64, (ctx, w, h) => {
    const rg = ctx.createRadialGradient(w / 2, h / 2, 0, w / 2, h / 2, w / 2);
    rg.addColorStop(0, 'rgba(255,120,90,0.8)'); rg.addColorStop(1, 'rgba(232,69,44,0)');
    ctx.fillStyle = rg; ctx.fillRect(0, 0, w, h);
  });
  if (glowTex) {
    const glow = new THREE.Sprite(new THREE.SpriteMaterial({ map: glowTex, transparent: true, depthWrite: false, blending: THREE.AdditiveBlending }));
    glow.scale.setScalar(0.18);
    glow.position.y = 0.37;
    g.add(glow);
  }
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
  // the steps, their gold bands and their numbers: three meshes in all
  const blocks = new THREE.Mesh(mergeParts(steps.map(st => ({ geo: new THREE.BoxGeometry(STEP_W, st.h, STEP_D), at: [st.x, st.h / 2, 0] }))), stone);
  blocks.name = 'trophy-podium:steps';
  const bands = new THREE.Mesh(mergeParts(steps.map(st => ({ geo: new THREE.BoxGeometry(STEP_W + 0.01, 0.025, STEP_D + 0.01), at: [st.x, st.h - 0.0125, 0] }))), trim);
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
  group.userData.refresh = () => {
    const done = missionsDone(lab).slice(0, tops.length);
    tops.forEach((top, i) => {
      const m = done[i];
      if (m && (!top.trophy || top.trophy.userData.missionId !== m.id)) {
        if (top.trophy) group.remove(top.trophy);
        top.trophy = createTrophy(plaqueTexture(i + 1, m.title));
        top.trophy.userData.missionId = m.id;
        top.trophy.userData.title = m.title;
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
  group.userData.refresh();
  if (typeof window !== 'undefined' && window.addEventListener) {
    window.addEventListener(MISSION_DONE_EVENT, () => group.userData.refresh());
    window.addEventListener('storage', (ev) => { if (!ev || ev.key === MISSIONS_STORE_KEY) group.userData.refresh(); });
  }
  return group;
}
