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
import { addResizeGrip, createFloatWindow, keepInViewport, makeDraggable } from './float_window.js';

const THEME_STORAGE_KEY = 'levisim_web_theme';
const DRAWER_MINIMISED_KEY = 'levisim_web_drawer_minimised';
// full widths (px) of the controls drawer (lab_ui.css .drawer) and of the tool column (ux.css .ux-dock)
const DRAWER_WIDTH = 326;
const TOOL_COLUMN_WIDTH = 348;

// Narrowest free-area aspect ratio (width / height) that shows a bench view in full, and the
// furthest the camera may zoom out to keep that width in view.
export const FREE_ASPECT = 1.4;
export const MIN_VIEW_ZOOM = 0.55;

// The five labs, for the menu that switches between them: [directory, name, one line on it]
export const LABS = [
  ['free_space_tweezer', 'Free-space optical tweezer', 'One particle, feedback cooling, split detection'],
  ['coherent_scattering_cavity', 'Coherent-scattering cavity', 'N tweezers along a cavity, homodyne read-out'],
  ['paul_trap', 'Quadrupole Paul trap', 'Mathieu stability of a charged particle'],
  ['magnetic_trap', 'Magneto-gravitational trap', 'A diamagnet levitated between pole pieces'],
  ['two_tone_entanglement', 'Two-tone entanglement', 'Red and blue tones, Gaussian entanglement'],
];

/**
 * Replaces the toolbar's plain "Labs" link with a menu: back to the page of all labs, or straight
 * to another lab, with the present one marked.
 */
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
  const head = document.createElement('div');
  head.className = 'lab-nav-head';
  head.textContent = 'Switch to';
  menu.append(home, head);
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
    item.append(title, sub);
    if (dir === current) {
      item.classList.add('current');
      item.setAttribute('aria-current', 'page');
    }
    menu.appendChild(item);
  }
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
  return { nav, menu, open, close };
}

/** The lab's directory name (e.g. 'paul_trap'), from the page address. */
function currentLabKey() {
  return (LABS.find(([dir]) => window.location.pathname.includes(`/${dir}/`)) || ['lab'])[0];
}

/**
 * Moves the lab's stability state (the toolbar pill, with the reason and advice of the warning
 * sign) and its telemetry (the drawer section) into floating windows, with a toolbar button for
 * each that opens or closes it. Returns { stability, telemetry } (either may be null).
 */
export function installStatusWindows(sceneApp) {
  const lab = currentLabKey();
  const out = { stability: null, telemetry: null };
  const buttons = [];
  const toggleButton = (label, win, title) => {
    const btn = document.createElement('button');
    btn.type = 'button';
    btn.className = 'pill-btn status-window-btn';
    btn.textContent = label;
    btn.title = title;
    btn.addEventListener('click', () => win.toggle());
    buttons.push(btn);
    return btn;
  };

  const pill = document.getElementById('stability-pill');
  if (pill) {
    let btn = null;
    const win = createFloatWindow({
      id: 'stability-window',
      title: 'Stability',
      className: 'float-status float-stability',
      rect: { top: 74, left: Math.max(380, Math.round(window.innerWidth / 2 - 160)), width: 320 },
      storageKey: `levisim_window_stability_${lab}`,
      onToggle: (open) => { if (btn) btn.classList.toggle('active', open); },
    });
    btn = toggleButton('Stability', win, 'Show or hide the stability window');
    btn.classList.toggle('active', win.isOpen());
    win.body.appendChild(pill);
    const detail = document.createElement('div');
    detail.className = 'float-stability-detail';
    const hint = document.createElement('div');
    hint.className = 'float-stability-hint';
    win.body.append(detail, hint);
    // the window repeats what the warning sign on the table says: the reason, and the advice
    const sign = sceneApp && sceneApp.warningSign;
    if (sign && typeof sign.userData.setWarning === 'function') {
      const setWarning = sign.userData.setWarning;
      sign.userData.setWarning = (active, subtitle = '', tSec = 0, advice = '') => {
        setWarning(active, subtitle, tSec, advice);
        if (detail.textContent !== subtitle) detail.textContent = subtitle;
        const h = active ? advice : '';
        if (hint.textContent !== h) hint.textContent = h;
        win.root.classList.toggle('alert', Boolean(active));
      };
    }
    out.stability = win;
  }

  const drawer = document.getElementById('drawer') || document.getElementById('controls-drawer');
  const section = drawer && Array.from(drawer.querySelectorAll('.section'))
    .find(sec => /telemetry/i.test((sec.querySelector('.section-title') || {}).textContent || ''));
  if (section) {
    let btn = null;
    const titleEl = section.querySelector('.section-title');
    const win = createFloatWindow({
      id: 'telemetry-window',
      title: titleEl ? titleEl.textContent.replace(/\s+/g, ' ').trim() : 'Telemetry',
      className: 'float-status float-telemetry',
      rect: { top: Math.max(120, window.innerHeight - 330), left: Math.min(376, Math.max(8, window.innerWidth - 340)), width: 330 },
      storageKey: `levisim_window_telemetry_${lab}`,
      onToggle: (open) => { if (btn) btn.classList.toggle('active', open); },
    });
    btn = toggleButton('Telemetry', win, 'Show or hide the telemetry window');
    btn.classList.toggle('active', win.isOpen());
    if (titleEl) titleEl.remove();
    while (section.firstChild) win.body.appendChild(section.firstChild);
    section.remove();
    out.telemetry = win;
  }

  // the buttons join the status cluster of the toolbar (with the engine badge)
  const cluster = document.querySelector('.zone-cluster.zone-status')
    || (document.getElementById('engine-badge') || {}).parentElement;
  for (const b of buttons) if (cluster) cluster.appendChild(b);
  return out;
}

const TOOLBAR_ZONES = [
  ['zone-view', 'View', (el) => el.matches('.pill-link, .lab-nav, [data-cam], #sel-chamber, #btn-schematic, #btn-light-mode')],
  ['zone-status', '', (el) => el.matches('#stability-pill, #engine-badge')],
  ['zone-plots', 'Plots', (el) => el.matches('#btn-plots, #btn-traces, #sel-theme, #btn-mon-power, #btn-spectrogram, #btn-popout')],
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
}

/**
 * Initialises mobile auto-collapse, the Light/Dark mode toggle and the 2D Schematic Pop-Out modal
 * for any levisim web lab.
 */
export function initSharedLabChrome(sceneApp, {
  onThemeChange = null,
} = {}) {

  // 0. The labs menu (back to all labs, or to another lab), then the colour zones of the toolbar:
  // the buttons are gathered into labelled clusters (view, status, plots, controls) that take the
  // colour of the panel they belong to (lab_ui.css, "Colour zones")
  installLabMenu();
  groupToolbarByZone();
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
      try { if (localStorage.getItem(DRAWER_MINIMISED_KEY) === '1') drawer.classList.add('minimised'); } catch (_) { /* ignore */ }
      fold.addEventListener('click', () => {
        const minimised = drawer.classList.toggle('minimised');
        try { localStorage.setItem(DRAWER_MINIMISED_KEY, minimised ? '1' : '0'); } catch (_) { /* ignore */ }
        sync();
      });
      head.appendChild(fold);
      sync();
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
    if (btnLight) {
      btnLight.textContent = isLight ? 'Mode: Light' : 'Mode: Dark';
      btnLight.classList.toggle('active', isLight);
    }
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
    if (shouldOpen && sceneApp && sceneApp.benchSticker && schemCanvas) {
      sceneApp.benchSticker.userData.copyToCanvas(schemCanvas);
    }
  };

  if (btnSchem) btnSchem.addEventListener('click', () => openSchematic());
  if (btnCloseSchem) btnCloseSchem.addEventListener('click', () => openSchematic(false));

  // the schematic pop-out can be moved by its title bar and resized from its corner (the drawing
  // keeps its proportions, so only the width is set), and stays on screen when the window changes
  if (schemOverlay) {
    const bar = schemOverlay.querySelector('.popout-bar');
    if (bar) makeDraggable(schemOverlay, bar);
    addResizeGrip(schemOverlay, { widthOnly: true, minWidth: 360 });
    window.addEventListener('resize', () => { if (schemOverlay.classList.contains('open')) keepInViewport(schemOverlay, { minWidth: 360 }); });
  }

  const refreshSchematicPopout = () => {
    if (schemOverlay && schemOverlay.classList.contains('open') && sceneApp && sceneApp.benchSticker && schemCanvas) {
      sceneApp.benchSticker.userData.copyToCanvas(schemCanvas);
    }
  };
  // a sheet that follows the layout (the cavity's particle number) is redrawn while the pop-out is open
  document.addEventListener('levisim:schematic-redrawn', refreshSchematicPopout);

  // 4. The stability state and the telemetry, each in a window of its own, apart from the plots and
  // the controls
  const statusWindows = installStatusWindows(sceneApp);

  return {
    statusWindows,
    applyMode,
    applyViewOffset,
    openSchematic,
    refreshSchematicPopout,
  };
}
