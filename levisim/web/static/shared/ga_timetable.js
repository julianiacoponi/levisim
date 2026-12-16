// The timetable taped to the door of every lab: the eleven scenes of "levisim in geometric algebra"
// (docs/ga, built from levisim.ga) set out as a morning of seminars in "room GA". The sheet on the
// door is a canvas texture drawn by drawTimetable; a click on it flies the camera to the door and
// opens the same timetable as a window, where each row opens its scene in a new tab. The seminars
// that belong to the lab you are standing in are marked with a highlighter.
import { createFloatWindow, raiseWindow } from './float_window.js';

/** Where the documentation site is published; the geometric-algebra page is its ga/index.html. */
export const GA_SITE = 'https://julianiacoponi.github.io/levisim/';

/**
 * The eleven scenes, in the order of the page's menu. `id` is the scene's address on the page
 * (ga/index.html#id), `labs` the web labs whose physics it shows, `blurb` one line for the window.
 */
export const GA_SCENES = [
  { id: 'tweezer-focus', title: 'Anatomy of a tweezer focus', short: 'Tweezer focus', labs: ['free_space_tweezer'],
    blurb: 'The focused beam as one bivector field: energy flow, electric against magnetic, spin.' },
  { id: 'paul-trap', title: 'The Paul trap', short: 'Paul trap', labs: ['paul_trap'],
    blurb: 'A saddle that flips before the particle can fall, and the edge where it no longer holds.' },
  { id: 'diamagnetic-levitation', title: 'Diamagnetic levitation', short: 'Diamagnetic levitation', labs: ['magnetic_trap'],
    blurb: 'Hanging just below a zero of the magnetic field, under gravity.' },
  { id: 'dark-focus', title: 'The dark focus', short: 'Dark focus', labs: ['dark_focus_tweezer'],
    blurb: 'Two modes that cancel at the focus, making a bottle of light around a dark point.' },
  { id: 'four-traps', title: 'Four traps, one grammar', short: 'Four traps', labs: ['free_space_tweezer', 'dark_focus_tweezer', 'paul_trap', 'magnetic_trap'],
    blurb: 'The tweezer, the dark focus, the Paul trap and the magnetic trap drawn by the same rules.' },
  { id: 'coherent-scattering', title: 'Coherent scattering into a cavity', short: 'Coherent scattering', labs: ['coherent_scattering_cavity', 'two_tone_entanglement'],
    blurb: 'The bead’s dipole radiation meets the cavity’s standing wave; couplings against Φ and θ.' },
  { id: 'array-bright-mode', title: 'The bright mode of an array', short: 'Array bright mode', labs: ['coherent_scattering_cavity', 'two_tone_entanglement'],
    blurb: 'N particles in one cavity: one collective mode the light sees, and the dark ones it does not.' },
  { id: 'directional-noise', title: 'A directional noise bath', short: 'Directional noise', labs: ['free_space_tweezer'],
    blurb: 'A force along one direction, read from the tilt and turning of the motion in each band.' },
  { id: 'optical-binding', title: 'Optical binding', short: 'Optical binding', labs: [],
    blurb: 'Two particles in each other’s scattered light: binding, and a push that is not mutual.' },
  { id: 'libration', title: 'Libration and rotation', short: 'Libration', labs: ['free_space_tweezer'],
    blurb: 'A dumbbell rocking about the polarisation, then spinning when the light turns circular.' },
  { id: 'gravity-entanglement', title: 'Entangled by gravity', short: 'Gravity', labs: [],
    blurb: 'Two masses and one rotor on their phase planes: how much gravity entangles them, and what survives.' },
];

/** The time of seminar `index` on the sheet: half-hour slots from 09:00. */
export function seminarTime(index) {
  const minutes = 9 * 60 + 30 * index;
  return `${String(Math.floor(minutes / 60)).padStart(2, '0')}:${String(minutes % 60).padStart(2, '0')}`;
}

/** The scenes that show the physics of `lab` (none for an unknown lab). */
export function scenesFor(lab = '') {
  return GA_SCENES.filter(s => s.labs.includes(lab));
}

/**
 * The address of a scene (or of the page, with no id). On the published site the labs are at
 * labs/<lab>/ and the page at ga/, so the link is relative there; anywhere else (the local lab
 * server has no ga/ folder) it goes to the published page.
 */
export function gaUrl(id = '', location = (typeof window !== 'undefined' ? window.location : null)) {
  const hash = id ? `#${id}` : '';
  const path = location && typeof location.pathname === 'string' ? location.pathname : '';
  const at = path.indexOf('/labs/');
  if (location && at >= 0 && /^https?:$/.test(location.protocol || '')) return `${location.origin}${path.slice(0, at)}/ga/index.html${hash}`;
  return `${GA_SITE}ga/index.html${hash}`;
}

/** Size of the door sheet's canvas, in pixels (3:4, like a sheet of paper). */
export const TIMETABLE_PX = { w: 384, h: 512 };

/** Draws the sheet that is taped to the door: a printed timetable with this lab's seminars highlighted. */
export function drawTimetable(ctx, lab = '') {
  const { w: W, h: H } = TIMETABLE_PX;
  const SANS = 'Arial, Helvetica, sans-serif';
  const HAND = '"Marker Felt", "Segoe Print", "Bradley Hand", "Comic Sans MS", cursive';
  ctx.fillStyle = '#f6f1e3';
  ctx.fillRect(0, 0, W, H);
  // a fold across the middle and a slightly darker foot, so that it reads as paper
  const shade = ctx.createLinearGradient(0, 0, 0, H);
  shade.addColorStop(0, 'rgba(0,0,0,0)'); shade.addColorStop(0.5, 'rgba(0,0,0,0.05)'); shade.addColorStop(0.52, 'rgba(0,0,0,0)'); shade.addColorStop(1, 'rgba(0,0,0,0.07)');
  ctx.fillStyle = shade;
  ctx.fillRect(0, 0, W, H);
  // strips of tape at the top corners
  ctx.fillStyle = 'rgba(214, 196, 120, 0.85)';
  ctx.save(); ctx.translate(34, 14); ctx.rotate(-0.5); ctx.fillRect(-36, -11, 72, 22); ctx.restore();
  ctx.save(); ctx.translate(W - 34, 14); ctx.rotate(0.5); ctx.fillRect(-36, -11, 72, 22); ctx.restore();
  // the heading
  ctx.fillStyle = '#16233b';
  ctx.textAlign = 'left';
  ctx.textBaseline = 'alphabetic';
  ctx.font = `800 25px ${SANS}`;
  ctx.fillText('GEOMETRIC ALGEBRA', 24, 62);
  ctx.font = `700 15px ${SANS}`;
  ctx.fillText('seminars · room GA · beautiful data visualisation', 24, 84, W - 48);
  ctx.fillStyle = '#b45309';
  ctx.fillRect(24, 94, W - 48, 3);
  // the ten rows
  const mine = new Set(scenesFor(lab).map(s => s.id));
  const top = 112, rowH = 34;
  GA_SCENES.forEach((scene, index) => {
    const y = top + index * rowH;
    if (mine.has(scene.id)) {
      ctx.fillStyle = 'rgba(250, 204, 21, 0.72)';
      ctx.save(); ctx.translate(W / 2, y + rowH / 2); ctx.rotate(index % 2 ? 0.008 : -0.008); ctx.fillRect(-W / 2 + 16, -rowH / 2 + 3, W - 32, rowH - 6); ctx.restore();
    }
    ctx.strokeStyle = 'rgba(22, 35, 59, 0.22)';
    ctx.lineWidth = 1;
    ctx.beginPath(); ctx.moveTo(24, y + rowH); ctx.lineTo(W - 24, y + rowH); ctx.stroke();
    ctx.fillStyle = '#16233b';
    ctx.font = `700 15px ${SANS}`;
    ctx.fillText(seminarTime(index), 26, y + 23);
    ctx.font = `600 16px ${SANS}`;
    ctx.fillText(scene.short, 84, y + 23);
  });
  // a note in marker pen
  ctx.fillStyle = '#b91c1c';
  ctx.font = `600 19px ${HAND}`;
  ctx.save(); ctx.translate(26, H - 22); ctx.rotate(-0.03);
  ctx.fillText(mine.size ? 'yellow = this lab.  All welcome!' : 'All welcome!', 0, 0);
  ctx.restore();
}

let timetableWindow = null;

function el(tag, className = '', text = '') {
  const node = document.createElement(tag);
  if (className) node.className = className;
  if (text) node.textContent = text;
  return node;
}

/**
 * Opens the timetable as a window (made on first use): the sheet from the door at reading size,
 * each seminar a link that opens its scene in a new tab. Returns the window's api, or null where
 * there is no page.
 */
export function openTimetable(lab = '') {
  if (typeof document === 'undefined') return null;
  if (!timetableWindow) {
    // it opens small (the sheet scrolls inside it); it can be dragged larger from a corner
    const width = Math.min(340, Math.max(260, window.innerWidth - 24));
    const height = Math.min(400, Math.max(260, window.innerHeight - 160));
    timetableWindow = createFloatWindow({
      id: 'ga-timetable', title: 'Timetable', className: 'float-timetable', openByDefault: false,
      rect: { left: Math.max(12, Math.round((window.innerWidth - width) / 2)), top: 84, width, height },
    });
    const sheet = el('div', 'timetable-sheet');
    sheet.append(el('p', 'timetable-kicker', 'g∧a · levisim in'), el('h2', 'timetable-title', 'Geometric algebra'),
      el('p', 'timetable-sub', 'Ten seminars in room GA on levisim’s physics in geometric algebra, each with beautiful data visualisation: animated scenes, working-point maps and live plots. Each opens in a new tab.'));
    const list = el('ol', 'timetable-list');
    const mine = new Set(scenesFor(lab).map(s => s.id));
    GA_SCENES.forEach((scene, index) => {
      const item = el('li', mine.has(scene.id) ? 'timetable-row mine' : 'timetable-row');
      const link = el('a', 'timetable-link');
      link.href = gaUrl(scene.id);
      link.target = '_blank';
      link.rel = 'noopener';
      link.dataset.scene = scene.id;
      const text = el('span', 'timetable-text');
      text.append(el('span', 'timetable-name', scene.title), el('span', 'timetable-blurb', scene.blurb));
      link.append(el('span', 'timetable-time', seminarTime(index)), text);
      if (mine.has(scene.id)) link.append(el('span', 'timetable-tag', 'this lab'));
      item.append(link);
      list.append(item);
    });
    const all = el('a', 'timetable-all', 'Open the whole page ↗');
    all.href = gaUrl();
    all.target = '_blank';
    all.rel = 'noopener';
    sheet.append(list, all);
    timetableWindow.body.append(sheet);
  }
  timetableWindow.show();
  raiseWindow(timetableWindow.root);
  return timetableWindow;
}

/** The timetable's entry in the "Go to" menu (lab_room.js adds `run` and `view`). */
export const TIMETABLE_PLACE = { id: 'timetable', label: 'Timetable', order: 45 };
