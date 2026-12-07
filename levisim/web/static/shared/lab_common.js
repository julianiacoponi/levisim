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

const THEME_STORAGE_KEY = 'levisim_web_theme';
const DRAWER_MINIMISED_KEY = 'levisim_web_drawer_minimised';

// Narrowest free-area aspect ratio (width / height) that shows a bench view in full, and the
// furthest the camera may zoom out to keep that width in view.
export const FREE_ASPECT = 1.4;
export const MIN_VIEW_ZOOM = 0.55;

const TOOLBAR_ZONES = [
  ['zone-view', 'View', (el) => el.matches('.pill-link, [data-cam], #sel-chamber, #btn-schematic, #btn-light-mode')],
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

  // 0. Colour zones of the toolbar: the buttons are gathered into labelled clusters (view, status,
  // plots, controls) that take the colour of the panel they belong to (lab_ui.css, "Colour zones")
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

  // 1b. Centre the 3D bench in the part of the window that the controls drawer leaves free.
  // Without this the right-hand quarter of the bench, including the front-right corner with the
  // schematic sticker, sits underneath the drawer.
  const applyViewOffset = () => {
    if (!sceneApp || !sceneApp.camera || !sceneApp.camera.setViewOffset) return;
    const w = (sceneApp.container && sceneApp.container.clientWidth) || window.innerWidth;
    const h = (sceneApp.container && sceneApp.container.clientHeight) || window.innerHeight;
    const open = Boolean(drawer) && !drawer.classList.contains('collapsed')
      && !drawer.classList.contains('minimised') && window.innerWidth > 900;
    const right = open ? (drawer.offsetWidth || 326) + 14 : 0;
    // an optional dock of panels on the left (the UX options) takes its share of the window too
    const dockEl = document.getElementById('ux-dock');
    const left = dockEl && window.innerWidth > 900 ? (dockEl.offsetWidth || 348) + 14 : 0;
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
  if (drawer && typeof MutationObserver !== 'undefined') {
    new MutationObserver(applyViewOffset).observe(drawer, { attributes: true, attributeFilter: ['class'] });
  }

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

  const refreshSchematicPopout = () => {
    if (schemOverlay && schemOverlay.classList.contains('open') && sceneApp && sceneApp.benchSticker && schemCanvas) {
      sceneApp.benchSticker.userData.copyToCanvas(schemCanvas);
    }
  };
  // a sheet that follows the layout (the cavity's particle number) is redrawn while the pop-out is open
  document.addEventListener('levisim:schematic-redrawn', refreshSchematicPopout);

  return {
    applyMode,
    applyViewOffset,
    openSchematic,
    refreshSchematicPopout,
  };
}
