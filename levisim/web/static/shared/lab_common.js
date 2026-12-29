/**
 * Shared UI helpers for levisim Three.js laboratories:
 *   - Mobile-first drawer auto-collapse (keeps 3D bench unobstructed on phones/tablets)
 *   - Light / Dark lab theme toggle synced across CSS + Three.js scene + localStorage
 *   - Clickable 3D Bench Schematic Sticker + 2D Pop-Out modal
 *
 * The monitor's plots, tabs, pop-out windows and spectrogram are handled by plot_workspace.js,
 * and the schematics are drawn by schematics.js.
 */
import { applyLabThemeToScene } from './optics_materials.js';
import { addResizeGrip, createFloatWindow, keepInViewport, makeDraggable, raiseWindow } from './float_window.js';
import { startFpsMeter } from './fps_meter.js';
import { installSubscripts } from './rich_text.js';
import { REFERENCES, doiUrl, groupsFor, notebooksFor, referencesByKind } from './references.js';
import { OVERVIEW_CAMERA } from './robot_shelf.js';
import { LEVIBOTS_LOGO_URLS, drawBotBadge } from './levibots_brand.js';
import { appendTimeline, groupsSection, installPapersWindow, instTag, kindChip, makeCollapsible } from './papers_window.js';
import { DEFAULT_TEXT_SIZE, TEXT_SIZES, applyTextSize, storedTextSize } from './text_size.js';

const THEME_STORAGE_KEY = 'levisim_web_theme';
// full widths (px) of the controls drawer (lab_ui.css .drawer) and of the tool column (ux.css .ux-dock)
const DRAWER_WIDTH = 326;
const TOOL_COLUMN_WIDTH = 348;

// Narrowest free-area aspect ratio (width / height) that shows a bench view in full, and the
// furthest the camera may zoom out to keep that width in view.
export const FREE_ASPECT = 1.4;
export const MIN_VIEW_ZOOM = 0.55;

// The labs, for the menu that switches between them: [directory, name, one line on it]
export const LABS = [
  ['free_space_tweezer', 'Free-space optical tweezer', 'One particle, feedback cooling, split detection'],
  ['coherent_scattering_cavity', 'Coherent-scattering cavity', 'N tweezers along a cavity, homodyne read-out'],
  ['paul_trap', 'Quadrupole Paul trap', 'Mathieu stability of a charged particle'],
  ['magnetic_trap', 'Magneto-gravitational trap', 'A diamagnet levitated between pole pieces'],
  ['two_tone_entanglement', 'Two-tone entanglement', 'Red and blue tones, Gaussian entanglement'],
  ['dark_focus_tweezer', 'Dark focus tweezer', 'A low-index sphere held in an optical bottle'],
];

/** The 'o' of the levibots logo: a robot's head with a visor, cyan eyes and an antenna (as an <svg>). */
export const BOT_HEAD_SVG = '<svg viewBox="0 0 32 32" width="30" height="30" aria-hidden="true">'
  + '<path d="M16 9.5V4.6" stroke="currentColor" stroke-width="1.8" stroke-linecap="round"/><circle cx="16" cy="3.6" r="2.3" fill="#ff4d6d"/>'
  + '<rect x="4.5" y="9" width="23" height="20" rx="6" fill="currentColor"/>'
  + '<rect x="7.5" y="15" width="17" height="7.5" rx="3.75" fill="#0d1522"/>'
  + '<circle cx="12.5" cy="18.75" r="1.9" fill="#38e1ff"/><circle cx="19.5" cy="18.75" r="1.9" fill="#38e1ff"/></svg>';

/** A lab's levibot sticker (the round badge of the robot that guides it), as a small canvas. */
export function labBotSticker(lab, size = 30) {
  const box = document.createElement('span');
  box.className = 'lab-nav-sticker';
  if (typeof document === 'undefined') return box;
  const c = document.createElement('canvas');
  const dpr = Math.min(3, (typeof window !== 'undefined' && window.devicePixelRatio) || 1);
  c.width = c.height = Math.round(size * dpr * 1.25);
  c.style.width = c.style.height = `${size}px`;
  const ctx = c.getContext && c.getContext('2d');
  if (ctx) {
    try {
      ctx.translate(c.width / 2, c.height / 2);
      drawBotBadge(ctx, lab, c.width * 0.47);
    } catch (_) { /* a canvas without text support: the sticker stays blank */ }
  }
  box.appendChild(c);
  return box;
}

/**
 * Replaces the toolbar's plain "Labs" link with a menu: back to the page of all labs, or straight
 * to another lab, with the present one marked.
 */
/** The documentation site, and where in it each descriptor under a lab's title is explained. */
export const DOCS_URL = 'https://julianiacoponi.github.io/levisim/';
const API = (mod, cls) => `_autosummary/${mod}.html${cls ? `#${mod}.${cls}` : ''}`;
export const BRAND_LINKS = {
  Trap: API('levisim.physics.trap', 'Trap'),
  SpectralDensityTheory: API('levisim.analysis.spectral_density_theory', 'SpectralDensityTheory'),
  MultiTrap: API('levisim.multiphysics.multitrap', 'MultiTrap'),
  QLT: 'concepts/calculation_methods.html',
  PaulTrap: API('levisim.physics.fields.electric', 'PaulTrap'),
  'Mathieu Floquet': 'guide/paul_traps.html#mathieu-parameters-and-stability',
  Micromotion: 'guide/paul_traps.html#micromotion-sag-and-electrode-heating',
  MagneticTrap: API('levisim.physics.fields.magnetic', 'MagneticTrap'),
  'Two-Mode Squeezing': 'guide/two_tone_entanglement.html',
  'Optical Bottle': 'interactive_labs.html#structured-dark-focus-tweezer',
  'Non-Gaussian': 'interactive_labs.html#structured-dark-focus-tweezer',
};
// descriptors that name an idea from a paper rather than from the docs
const BRAND_PAPERS = { PPT: 'Simon 2000' };

/** The address a descriptor under a lab's title links to: a page of the docs, or a paper's DOI. */
export function brandLink(term) {
  const t = String(term).trim();
  if (BRAND_LINKS[t]) return { href: DOCS_URL + BRAND_LINKS[t], kind: 'docs', title: `${t} in the levisim docs` };
  const key = BRAND_PAPERS[t] || t.replace(/\s+et al\.?/, '');
  const paper = REFERENCES.find(r => r.key === key);
  if (paper) return { href: doiUrl(paper.doi), kind: 'paper', title: `${paper.key}: ${paper.title}` };
  return null;
}

/**
 * Under the lab's title at the top left of the toolbar (which stays plain text): each descriptor a
 * link to where the docs explain it, or to the paper it cites.
 */
export function installBrandLinks(root = document) {
  const sub = root.querySelector('.topbar .brand-sub');
  if (sub && !sub.querySelector('a')) {
    const parts = sub.textContent.split(/\s*·\s*/);
    sub.textContent = '';
    parts.forEach((part, i) => {
      if (i) sub.append(' · ');
      part.split(/\s*&\s*/).forEach((term, j) => {
        if (j) sub.append(' & ');
        const target = brandLink(term);
        if (!target) { sub.append(term); return; }
        const a = document.createElement('a');
        a.className = `brand-link brand-link-${target.kind}`;
        a.href = target.href;
        a.target = '_blank';
        a.rel = 'noopener';
        a.title = target.title;
        a.textContent = term;
        sub.append(a);
      });
    });
  }
}

export function installLabMenu(root = document) {
  const link = root.querySelector('.topbar a.pill-link[href="../"]');
  if (!link || root.querySelector('.lab-nav')) return null;
  const here = (window.location.pathname.split('/').filter(Boolean).slice(-1)[0] || '').replace(/\.html$/, '');
  const current = LABS.some(([dir]) => dir === here) ? here : (LABS.find(([dir]) => window.location.pathname.includes(`/${dir}/`)) || [''])[0];

  const nav = document.createElement('span');
  nav.className = 'lab-nav';
  const btn = document.createElement('button');
  btn.type = 'button';
  btn.className = 'pill-btn lab-nav-btn';
  btn.textContent = 'Labs ▾';
  btn.title = 'Go back to all labs, or switch to another lab';
  btn.setAttribute('aria-haspopup', 'menu');
  btn.setAttribute('aria-expanded', 'false');
  const menu = document.createElement('div');
  menu.className = 'lab-nav-menu';
  menu.setAttribute('role', 'menu');
  menu.hidden = true;
  const home = document.createElement('a');
  home.className = 'lab-nav-home';
  home.href = '../';
  home.setAttribute('role', 'menuitem');
  home.textContent = '← All labs';
  const switchHead = document.createElement('div');
  switchHead.className = 'lab-nav-head';
  switchHead.textContent = 'Switch to';
  menu.append(home, switchHead);
  for (const [dir, name, line] of LABS) {
    const item = document.createElement('a');
    item.className = 'lab-nav-item';
    item.href = `../${dir}/`;
    item.setAttribute('role', 'menuitem');
    const title = document.createElement('span');
    title.className = 'lab-nav-name';
    title.textContent = name;
    const sub = document.createElement('span');
    sub.className = 'lab-nav-line';
    sub.textContent = dir === current ? `${line} · this lab` : line;
    const text = document.createElement('span');
    text.className = 'lab-nav-text';
    text.append(title, sub);
    item.append(labBotSticker(dir), text);
    item.classList.add('with-sticker');
    if (dir === current) {
      item.classList.add('current');
      item.setAttribute('aria-current', 'page');
    }
    menu.appendChild(item);
  }
  // the robots of the labs: the robot dock of this room, with its character select
  const robots = document.createElement('button');
  robots.type = 'button';
  robots.className = 'lab-nav-item lab-nav-robots';
  robots.setAttribute('role', 'menuitem');
  const robotsName = document.createElement('span');
  robotsName.className = 'lab-nav-name';
  robotsName.textContent = 'Meet the levibots';
  const robotsLine = document.createElement('span');
  robotsLine.className = 'lab-nav-line';
  robotsLine.textContent = 'the levibots’ dock: pick a guide, visit their lab';
  const robotsText = document.createElement('span');
  robotsText.className = 'lab-nav-text';
  robotsText.append(robotsName, robotsLine);
  const head = document.createElement('span');
  head.className = 'lab-nav-sticker lab-nav-bothead';
  head.innerHTML = BOT_HEAD_SVG;
  robots.append(head, robotsText);
  robots.classList.add('with-sticker');
  menu.append(Object.assign(document.createElement('div'), { className: 'lab-nav-head', textContent: 'Robots' }), robots);
  nav.append(btn);
  link.replaceWith(nav);
  document.body.appendChild(menu);   // outside the toolbar, which scrolls sideways on phones

  const close = () => { menu.hidden = true; btn.setAttribute('aria-expanded', 'false'); btn.classList.remove('active'); };
  const open = () => {
    const r = btn.getBoundingClientRect();
    menu.style.left = `${Math.max(8, Math.min(r.left, window.innerWidth - 328))}px`;
    menu.style.top = `${r.bottom + 6}px`;
    menu.hidden = false;
    btn.setAttribute('aria-expanded', 'true');
    btn.classList.add('active');
  };
  btn.addEventListener('click', (ev) => { ev.stopPropagation(); if (menu.hidden) open(); else close(); });
  document.addEventListener('pointerdown', (ev) => { if (!menu.hidden && !menu.contains(ev.target) && !btn.contains(ev.target)) close(); });
  document.addEventListener('keydown', (ev) => { if (ev.key === 'Escape') close(); });
  window.addEventListener('resize', close);
  robots.addEventListener('click', () => { close(); window.dispatchEvent(new CustomEvent('levisim:open-robot-dock')); });
  return { nav, menu, open, close };
}

/** Bottom edge of the toolbar in px (see trackToolbarHeight). */
function toolbarBottom() {
  const v = parseFloat(getComputedStyle(document.documentElement).getPropertyValue('--topbar-bottom'));
  return Number.isFinite(v) ? v : 54;
}

/** The lab's directory name (e.g. 'paul_trap'), from the page address. */
function currentLabKey() {
  return (LABS.find(([dir]) => window.location.pathname.includes(`/${dir}/`)) || ['lab'])[0];
}

/** A readout card's label as text, its <sub>s written _{…} for the canvas's rich text. */
function readoutLabel(el) {
  let out = '';
  for (const n of el.childNodes) {
    if (n.nodeType === 3) out += n.textContent;
    else if (n.tagName === 'SUB') out += `_{${n.textContent}}`;
    else out += readoutLabel(n);
  }
  return out.replace(/\s+/g, ' ').trim();
}

/** The readouts of `root` (its .readout-card elements) as [{ k, v, tone }] for the sign's screen. */
export function readTelemetryRows(root) {
  if (!root) return [];
  return Array.from(root.querySelectorAll('.readout-card')).map((card) => {
    const k = card.querySelector('.readout-k'), v = card.querySelector('.readout-v');
    const cls = v ? v.className : '';
    const tone = /\bbad\b/.test(cls) ? 'bad' : (/\bgood\b/.test(cls) ? 'good' : (/\bwarn\b/.test(cls) ? 'warn' : ''));
    return { k: k ? readoutLabel(k) : '', v: v ? v.textContent.replace(/\s+/g, ' ').trim() : '', tone };
  });
}

/**
 * Moves the lab's stability state (the toolbar pill, with the reason and advice of the warning
 * sign) and its telemetry (the drawer section) into one floating Status window, with one toolbar
 * button that opens or closes it. The telemetry is also shown, at all times, on the screen under
 * the warning sign on the table. Returns { status, stability, telemetry } (the window, or null;
 * stability and telemetry name the same window, kept for older callers).
 */
export function installStatusWindows(sceneApp) {
  const lab = currentLabKey();
  const pill = document.getElementById('stability-pill');
  const drawer = document.getElementById('drawer') || document.getElementById('controls-drawer');
  const section = drawer && Array.from(drawer.querySelectorAll('.section'))
    .find(sec => /telemetry/i.test((sec.querySelector('.section-title') || {}).textContent || ''));
  const out = { status: null, stability: null, telemetry: null };
  if (!pill && !section) return out;

  let btn = null;
  const win = createFloatWindow({
    id: 'status-window',
    title: pill ? 'Stability & telemetry' : 'Telemetry',
    className: 'float-status float-stability float-telemetry',
    rect: { top: toolbarBottom() + 12, left: Math.max(380, Math.round(window.innerWidth / 2 - 170)), width: 340 },
    storageKey: `levisim_window_status_${lab}`,
    // closed until asked for: the sign on the table shows the stability and telemetry already
    openByDefault: false,
    onToggle: (open) => { if (btn) btn.classList.toggle('active', open); },
  });
  btn = document.createElement('button');
  btn.type = 'button';
  btn.className = 'pill-btn status-window-btn';
  btn.textContent = 'Status';
  btn.title = pill ? 'Show or hide the stability and telemetry window' : 'Show or hide the telemetry window';
  btn.addEventListener('click', () => win.toggle());
  btn.classList.toggle('active', win.isOpen());

  const sign = sceneApp && sceneApp.warningSign;
  // the window looks like the sign's screen on the table: the state in big letters with its icon
  // (a tick for STABLE, a warning triangle for CAUTION: UNSTABLE), the reason and the advice in the
  // state's colour, and the telemetry below a rule; dark like the sign, or light with the theme
  const screen = document.createElement('div');
  screen.className = 'status-screen';
  win.body.append(screen);
  win.root.dataset.state = 'stable';
  if (pill) {
    const head = document.createElement('div');
    head.className = 'float-status-head';
    head.textContent = 'Stability';
    const stateRow = document.createElement('div');
    stateRow.className = 'status-state';
    const icon = document.createElement('span');
    icon.className = 'status-icon';
    icon.setAttribute('aria-hidden', 'true');
    icon.textContent = '✓';
    const word = document.createElement('span');
    word.className = 'status-word';
    word.textContent = 'STABLE';
    stateRow.append(icon, word);
    screen.append(head, stateRow, pill);
    const detail = document.createElement('div');
    detail.className = 'float-stability-detail';
    const hint = document.createElement('div');
    hint.className = 'float-stability-hint';
    screen.append(detail, hint);
    // the window repeats what the warning sign on the table says: the reason, and the advice
    if (sign && typeof sign.userData.setWarning === 'function') {
      const setWarning = sign.userData.setWarning;
      sign.userData.setWarning = (active, subtitle = '', tSec = 0, advice = '', look = {}) => {
        setWarning(active, subtitle, tSec, advice, look);
        if (detail.textContent !== subtitle) detail.textContent = subtitle;
        // a lab may colour the reason and make it big (the two-tone lab: entangled or separable)
        const colour = !active && look && look.colour ? look.colour : '';
        if (detail.style.color !== colour) detail.style.color = colour;
        detail.classList.toggle('big', Boolean(!active && look && look.big));
        const h = active ? advice : '';
        if (hint.textContent !== h) hint.textContent = h;
        win.root.classList.toggle('alert', Boolean(active));
        const st = active ? 'unstable' : 'stable';
        if (win.root.dataset.state !== st) {
          win.root.dataset.state = st;
          icon.textContent = active ? '⚠' : '✓';
          word.textContent = active ? 'CAUTION: UNSTABLE' : 'STABLE';
        }
      };
    }
  }
  let telemetryBox = null;
  if (section) {
    const titleEl = section.querySelector('.section-title');
    const head = document.createElement('div');
    head.className = 'float-status-head';
    head.textContent = titleEl ? titleEl.textContent.replace(/\s+/g, ' ').trim() : 'Telemetry';
    telemetryBox = document.createElement('div');
    telemetryBox.className = 'float-telemetry-body';
    if (titleEl) titleEl.remove();
    while (section.firstChild) telemetryBox.appendChild(section.firstChild);
    section.remove();
    if (pill) head.classList.add('status-rule');
    screen.append(head, telemetryBox);
  }
  out.status = out.stability = out.telemetry = win;

  // where the physics is computed is shown on the telemetry screens (this window and the sign), not
  // in the toolbar
  const badge = document.getElementById('engine-badge');
  let fps = null;
  if (badge) {
    const row = document.createElement('div');
    row.className = 'status-engine';
    row.appendChild(badge);
    // beside it, how often the 3D view is redrawn
    fps = document.createElement('span');
    fps.className = 'engine-badge fps-badge';
    fps.title = 'Frame rate: how many times a second the 3D view is redrawn on this computer';
    fps.textContent = '– fps';
    row.appendChild(fps);
    screen.append(row);
  }
  const engineRow = () => (badge ? [{ k: 'Physics', v: `${badge.textContent.replace(/^Physics:\s*/, '')} · ${fps.textContent}`, tone: badge.classList.contains('python') ? 'good' : '' }] : []);

  let onFps = null;
  if (fps) {
    startFpsMeter((rate) => {
      const text = `${rate} fps`;
      if (fps.textContent === text) return;
      fps.textContent = text;
      if (onFps) onFps();
    });
  }

  // the telemetry screen under the warning sign follows the readouts, whether the window is open or not
  if (sign && telemetryBox && typeof sign.userData.setTelemetry === 'function') {
    const push = () => sign.userData.setTelemetry([...readTelemetryRows(telemetryBox), ...engineRow()]);
    push();
    if (badge && typeof MutationObserver !== 'undefined') new MutationObserver(() => push()).observe(badge, { childList: true, characterData: true, subtree: true, attributes: true });
    if (typeof MutationObserver !== 'undefined') {
      let queued = false;
      new MutationObserver(() => {
        if (queued) return;
        queued = true;
        (window.requestAnimationFrame || setTimeout)(() => { queued = false; push(); });
      }).observe(telemetryBox, { subtree: true, childList: true, characterData: true, attributes: true, attributeFilter: ['class'] });
    }
    out.pushTelemetry = push;
    onFps = push;
  }

  // the button joins the status cluster of the toolbar (with the engine badge)
  const cluster = document.querySelector('.zone-cluster.zone-status')
    || (document.getElementById('engine-badge') || {}).parentElement;
  if (cluster) cluster.appendChild(btn);
  // clicking the warning sign on the table opens the window; the sign is also a place of the Go to menu
  if (sign) {
    const d = sceneApp.diegetic;
    const label = pill ? 'Stability alarm' : 'Status sign';
    if (d && typeof d.register === 'function') {
      d.register({
        object: sign,
        title: label,
        hint: pill ? 'Click to open the stability & telemetry window' : 'Click to open the telemetry window',
        onClick: () => win.show(),
      });
    }
    registerPlace({ id: 'stability-sign', label, order: 30, run: () => win.show() });
  }
  return out;
}

// Small inline icons for the toolbar (stroke icons that take the text colour)
const ICON = {
  text: '<svg viewBox="0 0 24 24" width="17" height="17" aria-hidden="true"><path d="M2.5 19 8 5h1.6l5.5 14M4.6 14h8.4" fill="none" stroke="currentColor" stroke-width="2" stroke-linecap="round" stroke-linejoin="round"/><path d="M15.6 19l3.3-8.4h1l3.3 8.4M16.9 16h5" fill="none" stroke="currentColor" stroke-width="1.7" stroke-linecap="round" stroke-linejoin="round"/></svg>',
  reset: '<svg viewBox="0 0 24 24" width="15" height="15" aria-hidden="true"><path d="M4 12a8 8 0 1 0 2.4-5.7" fill="none" stroke="currentColor" stroke-width="2.2" stroke-linecap="round"/><path d="M4 4v4.6h4.6" fill="none" stroke="currentColor" stroke-width="2.2" stroke-linecap="round" stroke-linejoin="round"/></svg>',
  sun: '<svg viewBox="0 0 24 24" width="16" height="16" aria-hidden="true"><circle cx="12" cy="12" r="4.2" fill="none" stroke="currentColor" stroke-width="2"/><g stroke="currentColor" stroke-width="2" stroke-linecap="round"><path d="M12 2.5v2.4M12 19.1v2.4M2.5 12h2.4M19.1 12h2.4M5.3 5.3l1.7 1.7M17 17l1.7 1.7M5.3 18.7 7 17M17 7l1.7-1.7"/></g></svg>',
  moon: '<svg viewBox="0 0 24 24" width="16" height="16" aria-hidden="true"><path d="M20 14.5A8.5 8.5 0 0 1 9.5 4a8.5 8.5 0 1 0 10.5 10.5Z" fill="none" stroke="currentColor" stroke-width="2" stroke-linejoin="round"/></svg>',
  pin: '<svg viewBox="0 0 24 24" width="14" height="14" aria-hidden="true"><path d="M12 21s-6.5-6.1-6.5-11A6.5 6.5 0 0 1 18.5 10c0 4.9-6.5 11-6.5 11Z" fill="none" stroke="currentColor" stroke-width="2"/><circle cx="12" cy="10" r="2.3" fill="currentColor"/></svg>',
  chamber: '<svg viewBox="0 0 24 24" width="14" height="14" aria-hidden="true"><path d="M8 3h8l5 5v8l-5 5H8l-5-5V8Z" fill="none" stroke="currentColor" stroke-width="2" stroke-linejoin="round"/><circle cx="12" cy="12" r="2" fill="currentColor"/></svg>',
};

/** Sets the theme button's icon: a moon in the darkroom, a sun under studio light. */
export function setThemeIcon(btn, mode) {
  if (!btn) return;
  const light = mode === 'light';
  btn.innerHTML = light ? ICON.sun : ICON.moon;
  btn.title = light ? 'Studio light (click for the darkroom)' : 'Darkroom (click for studio light)';
  btn.setAttribute('aria-label', btn.title);
  btn.classList.add('icon-btn', 'theme-btn');
}

/** The "Aa" toolbar button: a menu of the text sizes, each shown at its own size. */
export function installTextSizeMenu(root = document) {
  if (root.getElementById && root.getElementById('btn-text-size')) return null;
  applyTextSize(storedTextSize());
  const btn = menuButton({
    id: 'btn-text-size',
    html: ICON.text,
    title: 'Text size',
    items: () => TEXT_SIZES.map(([key, name, scale]) => ({
      label: key === DEFAULT_TEXT_SIZE ? `${name} (default)` : name,
      scale,
      active: key === storedTextSize(),
      run: () => applyTextSize(key, true),
    })),
  });
  btn.classList.add('icon-btn', 'text-size-btn');
  btn.setAttribute('aria-label', 'Text size');
  const theme = root.getElementById ? root.getElementById('btn-light-mode') : null;
  const brand = root.querySelector('.topbar .brand');
  if (theme) theme.after(btn);
  else if (brand) brand.after(btn);
  else return null;
  return btn;
}

// The scene of the page, once initSharedLabChrome has run (the Go to menu flies its camera)
let chromeScene = null;

/**
 * The clickable places that modules registered for the Go to menu: each pushes
 * { id, label, order?, run?, view?: { pos, target } } onto window.levisimPlaces, at any time. A
 * later entry with the same id replaces an earlier one; the menu lists them by order. With a view,
 * the camera flies there first; run() then does the rest (opens the board, the papers...).
 */
export function registeredPlaces() {
  const list = (typeof window !== 'undefined' && Array.isArray(window.levisimPlaces)) ? window.levisimPlaces : [];
  const byId = new Map();
  for (const p of list) if (p && p.id && p.label) byId.set(p.id, p);
  // the section of the Go to menu of each place that does not say its own (see GOTO_SECTIONS)
  const sections = {
    'trap-top': 'experiment', schematic: 'experiment',
    'stability-sign': 'room', papers: 'room', trophies: 'room', whiteboard: 'room',
    overview: 'lab', levibots: 'lab',
  };
  return Array.from(byId.values())
    .sort((a, b) => (a.order ?? 100) - (b.order ?? 100))
    .map(p => ({
      label: p.label,
      section: p.section || sections[p.id] || 'room',
      run: () => {
        const d = chromeScene && chromeScene.diegetic;
        if (p.view && d && typeof d.flyTo === 'function') d.flyTo(p.view.pos, p.view.target, 680);
        if (typeof p.run === 'function') p.run();
      },
    }));
}

/**
 * The sections of the Go to menu, in order, and the section of each place that does not say its own:
 * the experiment (views of it, and its schematic), the room around it, and the lab as a whole.
 */
export const GOTO_SECTIONS = [
  ['experiment', 'The experiment'],
  ['room', 'Around the room'],
  ['lab', 'The lab and the levibots'],
];

/** The Go to menu's items in its sections, each section headed by its name. */
export function gotoItems(cameraItems, places) {
  const all = [...cameraItems.map(it => ({ ...it, section: 'experiment' })), ...places];
  const out = [];
  for (const [id, name] of GOTO_SECTIONS) {
    const items = all.filter(it => (it.section || 'room') === id);
    if (!items.length) continue;
    out.push({ header: name });
    out.push(...items);
  }
  return out;
}

/** Adds a place to the Go to menu (see registeredPlaces). */
export function registerPlace(place) {
  (window.levisimPlaces = window.levisimPlaces || []).push(place);
}

/** A toolbar button that opens a small menu; `items()` gives [{ label, sub?, active?, run }]. */
function menuButton({ id, html, title, items }) {
  const btn = document.createElement('button');
  btn.type = 'button';
  btn.id = id;
  btn.className = 'pill-btn tb-menu-btn';
  btn.innerHTML = html;
  btn.title = title;
  btn.setAttribute('aria-haspopup', 'menu');
  const menu = document.createElement('div');
  menu.className = 'lab-nav-menu tb-menu';
  menu.setAttribute('role', 'menu');
  menu.hidden = true;
  document.body.appendChild(menu);
  const close = () => { menu.hidden = true; btn.classList.remove('open'); };
  const open = () => {
    menu.textContent = '';
    for (const it of items()) {
      if (it.header) {
        const h = document.createElement('div');
        h.className = 'tb-menu-header';
        h.textContent = it.header;
        menu.append(h);
        continue;
      }
      const a = document.createElement('button');
      a.type = 'button';
      a.className = 'lab-nav-item tb-menu-item' + (it.active ? ' current' : '');
      a.setAttribute('role', 'menuitem');
      const name = document.createElement('span');
      name.className = 'lab-nav-name';
      name.textContent = it.label;
      if (it.scale) name.style.fontSize = `${(13 * it.scale).toFixed(1)}px`;
      a.append(name);
      if (it.sub) {
        const sub = document.createElement('span');
        sub.className = 'lab-nav-line';
        sub.textContent = it.sub;
        a.append(sub);
      }
      a.addEventListener('click', () => { close(); it.run(); });
      menu.append(a);
    }
    const r = btn.getBoundingClientRect();
    menu.style.left = `${Math.max(8, Math.min(r.left, window.innerWidth - 268))}px`;
    menu.style.top = `${r.bottom + 6}px`;
    menu.hidden = false;
    btn.classList.add('open');
  };
  btn.addEventListener('click', (ev) => { ev.stopPropagation(); if (menu.hidden) open(); else close(); });
  document.addEventListener('pointerdown', (ev) => { if (!menu.hidden && !menu.contains(ev.target) && !btn.contains(ev.target)) close(); });
  document.addEventListener('keydown', (ev) => { if (ev.key === 'Escape') close(); });
  window.addEventListener('resize', close);
  return btn;
}

/**
 * Gathers the toolbar into a few groups: the theme icon beside the title; the view (reset, a menu
 * of places to look at, a menu of chamber modes, the schematic); the plots (one button: the plot
 * windows hold the screen type, the monitor, the spectrogram and the traces); the status; the
 * controls. The original buttons stay in the page, hidden, so every handler of the lab (and of
 * the tool panels, which click them) keeps working.
 */
export function consolidateToolbar(root = document) {
  const bar = root.querySelector('.topbar');
  if (!bar || bar.dataset.consolidated) return;
  bar.dataset.consolidated = '1';
  const hidden = document.createElement('div');
  hidden.className = 'toolbar-hidden';
  hidden.hidden = true;
  document.body.appendChild(hidden);

  // the theme icon goes beside the title
  const brand = bar.querySelector('.brand');
  const btnLight = document.getElementById('btn-light-mode');
  if (brand && btnLight) brand.after(btnLight);

  // views: "Reset view" (the bench view) and a menu of the other places
  const cams = Array.from(bar.querySelectorAll('[data-cam]'));
  const home = cams.find(b => b.dataset.cam === 'bench') || cams[0];
  const anchor = cams[0] || null;
  const added = [];
  if (home) {
    const reset = document.createElement('button');
    reset.type = 'button';
    reset.id = 'btn-reset-view';
    reset.className = 'pill-btn icon-text-btn';
    reset.innerHTML = `${ICON.reset}<span>Reset view</span>`;
    reset.title = 'Back to the view of the whole bench';
    reset.addEventListener('click', () => home.click());
    added.push(reset);
  }
  const places = cams.filter(b => b !== home);
  if (places.length) {
    added.push(menuButton({
      id: 'btn-goto',
      html: `${ICON.pin}<span>Go to ▾</span>`,
      title: 'Look at a part of the experiment, or go to something you can click in the room',
      items: () => gotoItems(
        places.map(b => ({ label: b.textContent.trim(), active: b.classList.contains('active'), run: () => b.click() })),
        registeredPlaces(),
      ),
    }));
  }
  const selChamber = document.getElementById('sel-chamber');
  if (selChamber) {
    const label = () => (selChamber.selectedOptions[0] || {}).textContent || '';
    const short = (t) => t.replace(/^Chamber:\s*/, '');
    const chamberBtn = menuButton({
      id: 'btn-chamber',
      html: `${ICON.chamber}<span>Chamber ▾</span>`,
      title: 'How the vacuum chamber is drawn',
      items: () => Array.from(selChamber.options).map(o => ({
        label: short(o.textContent),
        active: o.value === selChamber.value,
        run: () => { selChamber.value = o.value; selChamber.dispatchEvent(new Event('change', { bubbles: true })); },
      })),
    });
    chamberBtn.title = `Vacuum chamber: ${short(label())}`;
    selChamber.addEventListener('change', () => { chamberBtn.title = `Vacuum chamber: ${short(label())}`; });
    added.push(chamberBtn);
  }
  // the levibots hangar has a button of its own, where the schematic's was (the schematic opens from
  // the sticker on the table, or Go to ▸ Schematic sticker)
  const hangar = document.createElement('button');
  hangar.type = 'button';
  hangar.id = 'btn-hangar';
  hangar.className = 'pill-btn levibots-btn';
  hangar.title = 'levibots: go to the hangar and pick a robot';
  hangar.setAttribute('aria-label', 'levibots: go to the hangar and pick a robot');
  for (const tone of ['dark', 'light']) {
    const img = document.createElement('img');
    img.className = `levibots-btn-logo on-${tone}`;
    img.src = LEVIBOTS_LOGO_URLS[tone];
    img.alt = '';
    hangar.appendChild(img);
  }
  hangar.addEventListener('click', () => window.dispatchEvent(new CustomEvent('levisim:open-robot-dock')));
  const schem = document.getElementById('btn-schematic');
  if (schem) { schem.after(hangar); hidden.appendChild(schem); }
  else added.push(hangar);
  if (anchor) for (const b of added) anchor.before(b);
  for (const b of cams) hidden.appendChild(b);
  if (selChamber) hidden.appendChild(selChamber);
  // the plot settings live in the plot windows now
  for (const id of ['btn-traces', 'sel-theme', 'btn-mon-power', 'btn-spectrogram', 'btn-popout']) {
    const elm = document.getElementById(id);
    if (elm) hidden.appendChild(elm);
  }
}

/**
 * Keeps the drawer and the tool column below the toolbar, however tall the toolbar is (it wraps
 * onto more rows in a narrow window): its height is written to the CSS variable --topbar-bottom.
 */
export function trackToolbarHeight(root = document) {
  const bar = root.querySelector('.topbar');
  if (!bar) return;
  const update = () => {
    const r = bar.getBoundingClientRect();
    document.documentElement.style.setProperty('--topbar-bottom', `${Math.ceil(r.bottom)}px`);
    // in a narrow window the last box can drop to a row of its own, where it keeps to the right
    const groups = bar.querySelectorAll('.topbar-group');
    const last = groups[groups.length - 1], before = groups[groups.length - 2];
    if (before) bar.classList.toggle('wrapped', last.offsetTop >= before.offsetTop + before.offsetHeight);
  };
  update();
  if (typeof ResizeObserver !== 'undefined') new ResizeObserver(update).observe(bar);
  window.addEventListener('resize', update);
}

/**
 * A "Papers" section at the end of the controls drawer: the lab's papers in groups by kind
 * (experiments, proposals, foundations, each with its coloured chip), with DOI links; a paper's
 * name, or "Read the papers", opens the papers window (papers_window.js) at it.
 */
export function installReferences(lab = currentLabKey(), papers = null) {
  const drawer = document.getElementById('drawer') || document.getElementById('controls-drawer');
  const body = drawer && drawer.querySelector('.drawer-body');
  const groups = referencesByKind(lab);
  if (!body || !groups.length || body.querySelector('.papers-section')) return null;
  const section = document.createElement('div');
  section.className = 'section papers-section';
  const title = document.createElement('div');
  title.className = 'section-title';
  title.textContent = 'Papers';
  section.appendChild(title);
  if (papers) {
    const read = document.createElement('button');
    read.type = 'button';
    read.className = 'papers-read-btn';
    read.textContent = 'Read the papers';
    read.title = 'Open the papers window: abstracts or summaries, and DOI links';
    read.addEventListener('click', () => papers.open());
    section.appendChild(read);
  }
  // the research groups first (each with its institution), then the papers by kind
  const labGroups = groupsFor(lab);
  if (labGroups.length) {
    const gs = groupsSection(labGroups);
    gs.id = 'drawer-groups';
    gs.classList.add('papers-kind-part', 'drawer-groups');
    section.appendChild(gs);
  }
  for (const g of groups) {
    // each kind folds away under its chip (a click on the chip's row), and lists its papers as a timeline
    const part = document.createElement('div');
    part.className = `papers-kind-part kind-${g.kind}`;
    const head = document.createElement('div');
    head.className = 'papers-kind-head';
    const chip = kindChip(g.kind, g.name);
    chip.title = g.blurb;
    head.appendChild(chip);
    const list = document.createElement('ol');
    list.className = `papers-list kind-${g.kind}`;
    appendTimeline(list, g.papers, (r) => {
      const li = document.createElement('li');
      const key = document.createElement(papers ? 'button' : 'span');
      key.className = 'paper-key';
      key.textContent = r.key;
      if (papers) {
        key.type = 'button';
        key.title = 'Open this paper in the papers window';
        key.addEventListener('click', () => papers.open(r.key));
      }
      const what = document.createElement('span');
      what.className = 'paper-title';
      what.textContent = r.title;
      const where = document.createElement('span');
      where.className = 'paper-where';
      where.textContent = `${r.authors}, ${r.journal}`;
      const link = document.createElement('a');
      link.className = 'paper-doi';
      link.href = doiUrl(r.doi);
      link.target = '_blank';
      link.rel = 'noopener';
      link.textContent = `doi:${r.doi}`;
      li.append(key, instTag(r.inst, 'the first author’s institution'), what, where, link);
      const nbs = notebooksFor(r);
      if (nbs.length) {
        const nbLink = document.createElement('a');
        nbLink.className = 'paper-nb-inline';
        nbLink.href = nbs[0].docsUrl || nbs[0].githubUrl;
        nbLink.target = '_blank';
        nbLink.rel = 'noopener';
        nbLink.title = 'Open rendered Jupyter notebook';
        nbLink.textContent = 'Notebook ↗';
        li.append(' ', nbLink);
      }
      return li;
    });
    part.append(head, list);
    makeCollapsible(part, head, g.papers);
    section.appendChild(part);
  }
  body.appendChild(section);
  return section;
}

const TOOLBAR_ZONES = [
  ['zone-view', 'View', (el) => el.matches('.pill-link, .lab-nav, #btn-reset-view, #btn-goto, #btn-chamber, [data-cam], #sel-chamber, #btn-schematic')],
  ['zone-status', '', (el) => el.matches('#stability-pill, #engine-badge')],
  ['zone-plots', '', (el) => el.matches('#btn-plots, #btn-traces, #sel-theme, #btn-mon-power, #btn-spectrogram, #btn-popout')],
  ['zone-controls', '', (el) => el.matches('#btn-drawer')],
];

/** Gathers the toolbar's buttons into one cluster per colour zone, keeping their order. */
export function groupToolbarByZone(root = document) {
  const bar = root.querySelector('.topbar');
  if (!bar || bar.dataset.zoned) return;
  bar.dataset.zoned = '1';
  const groups = Array.from(bar.querySelectorAll('.topbar-group'));
  const clusters = {};
  for (const group of groups) {
    for (const el of Array.from(group.children)) {
      const zone = TOOLBAR_ZONES.find(([, , test]) => test(el));
      if (!zone) continue;
      const [cls, title] = zone;
      if (!clusters[cls]) {
        const box = document.createElement('span');
        box.className = `zone-cluster ${cls}`;
        if (title) {
          const tag = document.createElement('span');
          tag.className = 'zone-cluster-label';
          tag.textContent = title;
          box.appendChild(tag);
        }
        clusters[cls] = { box, group };
        group.insertBefore(box, el);
      }
      clusters[cls].box.appendChild(el);
    }
  }
  // the levibots button stands in a box of its own, between the toolbar's two boxes
  const hangar = bar.querySelector('#btn-hangar');
  if (hangar && groups.length) {
    const box = document.createElement('div');
    box.className = 'topbar-group topbar-bots';
    box.appendChild(hangar);
    groups[0].after(box);
  }
}

/** Puts the camera on the opening overview of the lab, and adds 'Overview' to the Go to menu. */
export function openOnOverview(sceneApp) {
  if (!sceneApp || !sceneApp.camera) return false;
  registerPlace({
    id: 'overview', label: 'Overview: the lab and the levibots hangar', order: 1, view: OVERVIEW_CAMERA,
  });
  const params = typeof window !== 'undefined' && window.location ? new URLSearchParams(window.location.search || '') : null;
  if (params && params.get('view') === 'bench') return false;
  sceneApp.camera.position.fromArray(OVERVIEW_CAMERA.pos);
  if (sceneApp.controls && sceneApp.controls.target) {
    sceneApp.controls.target.fromArray(OVERVIEW_CAMERA.target);
    if (sceneApp.controls.update) sceneApp.controls.update();
  } else sceneApp.camera.lookAt(...OVERVIEW_CAMERA.target);
  if (typeof window !== 'undefined') window.__LEVISIM_OPENED_ON_OVERVIEW__ = true;
  return true;
}

/**
 * Initialises mobile auto-collapse, the Light/Dark mode toggle and the 2D Schematic Pop-Out modal
 * for any levisim web lab.
 */
export function initSharedLabChrome(sceneApp, {
  onThemeChange = null,
} = {}) {
  chromeScene = sceneApp;

  // 0. The labs menu (back to all labs, or to another lab), then the colour zones of the toolbar:
  // the buttons are gathered into labelled clusters (view, status, plots, controls) that take the
  // colour of the panel they belong to (lab_ui.css, "Colour zones")
  installSubscripts();
  consolidateToolbar();
  installTextSizeMenu();
  installBrandLinks();
  installLabMenu();
  groupToolbarByZone();
  trackToolbarHeight();
  const drawer = document.getElementById('drawer') || document.getElementById('controls-drawer');
  const btnDrawer = document.getElementById('btn-drawer');

  // 1. Mobile optimization: collapse slider drawer on narrow viewports so 3D bench isn't blocked
  if (drawer && window.innerWidth <= 900) {
    drawer.classList.add('collapsed');
    if (btnDrawer) btnDrawer.classList.remove('active');
  }

  // 1a. Minimise: a button in the drawer's title bar folds the drawer to that bar, as the tool
  // panels on the left fold to theirs, so that the bench behind it is free without losing the drawer
  if (drawer) {
    const head = drawer.querySelector('.drawer-header');
    if (head && !head.querySelector('.drawer-fold')) {
      const fold = document.createElement('button');
      fold.type = 'button';
      fold.className = 'drawer-fold';
      const sync = () => {
        const minimised = drawer.classList.contains('minimised');
        fold.textContent = minimised ? '+' : '–';
        fold.title = minimised ? 'Show the controls' : 'Minimise the controls';
        fold.setAttribute('aria-expanded', String(!minimised));
      };
      // every lab opens with the drawer open (on a wide window): a fold lasts until the page is left
      fold.addEventListener('click', () => {
        const minimised = drawer.classList.toggle('minimised');
        sync();
      });
      head.appendChild(fold);
      sync();
    }
    // moved by its title bar, like every other box; a double click puts it back on the right
    if (head) {
      makeDraggable(drawer, head, {
        keepSize: 'width',
        fitHeight: true,
        keepInView: true,
        // it was as tall as the space between its top and bottom edges: the same height, unfolded
        onStart: () => { if (!drawer.classList.contains('moved')) drawer.style.height = `${Math.max(240, window.innerHeight - toolbarBottom() - 24)}px`; },
        onReset: () => {},
      });
    }
  }

  // 1b. Centre the 3D bench in the part of the window between the controls drawer (right) and the
  // tool column (left). The view is framed for both panels at their full widths, whether they are
  // open, minimised or closed, so that folding a panel away never moves the bench: only a change
  // of the window's size does.
  const applyViewOffset = () => {
    if (!sceneApp || !sceneApp.camera || !sceneApp.camera.setViewOffset) return;
    const w = (sceneApp.container && sceneApp.container.clientWidth) || window.innerWidth;
    const h = (sceneApp.container && sceneApp.container.clientHeight) || window.innerHeight;
    const wide = window.innerWidth > 900;
    const right = wide ? DRAWER_WIDTH + 14 : 0;
    const left = wide ? TOOL_COLUMN_WIDTH + 14 : 0;
    const shift = Math.round((right - left) / 2);
    if (shift !== 0) sceneApp.camera.setViewOffset(w, h, shift, 0, w, h);
    else sceneApp.camera.clearViewOffset();
    // The bench views are framed for a free area at least FREE_ASPECT wide. In a narrower one the
    // camera zooms out so that the same width of table stays in view, rather than letting the
    // sides (and the sticker) slide under the drawer.
    const freeAspect = Math.max(w - right - left, 1) / Math.max(h, 1);
    sceneApp.camera.zoom = Math.min(1, Math.max(MIN_VIEW_ZOOM, freeAspect / FREE_ASPECT));
    sceneApp.camera.updateProjectionMatrix();
  };
  applyViewOffset();
  window.addEventListener('resize', applyViewOffset);

  // 1c. The lab opens on the overview: from above and to the left of the table, with the levibots
  // hangar in the distance (Reset view goes to the bench); the overview is in the Go to menu too
  openOnOverview(sceneApp);

  // 2. Light / Dark Mode toggle (persisted across labs)
  const btnLight = document.getElementById('btn-light-mode');
  const selTheme = document.getElementById('sel-theme');
  // The dark "RF Analyzer" screen is the default of the darkroom; under studio light the white
  // xmgrace screen takes its place, unless the user has picked a screen themself.
  let screenChosenByUser = false;
  if (selTheme) selTheme.addEventListener('change', () => { screenChosenByUser = true; });
  const setScreen = (key) => {
    if (!selTheme || !sceneApp || !sceneApp.monitor || selTheme.value === key) return;
    selTheme.value = key;
    sceneApp.monitor.setTheme(key);
  };

  const applyMode = (mode) => {
    const isLight = mode === 'light';
    document.body.classList.toggle('theme-light', isLight);
    setThemeIcon(btnLight, mode);
    applyLabThemeToScene(sceneApp, mode);
    if (!screenChosenByUser && selTheme) {
      if (isLight && selTheme.value === 'rf') setScreen('xmgrace');
      else if (!isLight && selTheme.value === 'xmgrace') setScreen('rf');
    }
    try { localStorage.setItem(THEME_STORAGE_KEY, mode); } catch (_) { /* ignore */ }
    if (onThemeChange) onThemeChange(mode);
  };

  let savedMode = 'dark';
  try {
    const stored = localStorage.getItem(THEME_STORAGE_KEY);
    if (stored === 'light' || stored === 'dark') savedMode = stored;
  } catch (_) { /* ignore */ }
  applyMode(savedMode);

  if (btnLight) {
    btnLight.addEventListener('click', () => {
      const next = document.body.classList.contains('theme-light') ? 'dark' : 'light';
      applyMode(next);
    });
  }

  // 3. Schematic Pop-Out modal (opened from 3D table sticker click or topbar button)
  const schemOverlay = document.getElementById('schematic-popout');
  const schemCanvas = document.getElementById('schematic-canvas');
  const btnSchem = document.getElementById('btn-schematic');
  const btnCloseSchem = document.getElementById('btn-close-schematic');

  const openSchematic = (forceOpen = null) => {
    if (!schemOverlay) return;
    const shouldOpen = forceOpen === null ? !schemOverlay.classList.contains('open') : Boolean(forceOpen);
    schemOverlay.classList.toggle('open', shouldOpen);
    if (btnSchem) btnSchem.classList.toggle('active', shouldOpen);
    if (shouldOpen) raiseWindow(schemOverlay);
    if (shouldOpen && sceneApp && sceneApp.benchSticker && schemCanvas) {
      sceneApp.benchSticker.userData.copyToCanvas(schemCanvas);
    }
  };

  if (btnSchem) btnSchem.addEventListener('click', () => openSchematic());
  registerPlace({ id: 'schematic', label: 'Schematic sticker', order: 20, run: () => openSchematic(true) });
  if (btnCloseSchem) btnCloseSchem.addEventListener('click', () => openSchematic(false));

  // the schematic pop-out can be moved by its title bar and resized from its corner (the drawing
  // keeps its proportions, so only the width is set), and stays on screen when the window changes
  if (schemOverlay) {
    const bar = schemOverlay.querySelector('.popout-bar');
    if (bar) makeDraggable(schemOverlay, bar);
    addResizeGrip(schemOverlay, { widthOnly: true, minWidth: 360 });
    schemOverlay.addEventListener('pointerdown', () => raiseWindow(schemOverlay));
    window.addEventListener('resize', () => { if (schemOverlay.classList.contains('open')) keepInViewport(schemOverlay, { minWidth: 360 }); });
  }

  const refreshSchematicPopout = () => {
    if (schemOverlay && schemOverlay.classList.contains('open') && sceneApp && sceneApp.benchSticker && schemCanvas) {
      sceneApp.benchSticker.userData.copyToCanvas(schemCanvas);
    }
  };
  // a sheet that follows the layout (the cavity's particle number) is redrawn while the pop-out is open
  document.addEventListener('levisim:schematic-redrawn', refreshSchematicPopout);

  // 4. The stability state and the telemetry, together in one Status window, apart from the plots
  // and the controls (and the telemetry on the screen under the warning sign)
  const statusWindows = installStatusWindows(sceneApp);
  installReferences(currentLabKey(), installPapersWindow(currentLabKey()));

  return {
    statusWindows,
    applyMode,
    applyViewOffset,
    openSchematic,
    refreshSchematicPopout,
  };
}
