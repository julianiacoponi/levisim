/**
 * Plot workspace of a levisim web lab: which plots the monitor shows, on which tab, and which tabs
 * are popped out into their own 2D windows.
 *
 * A lab hands over a catalogue of the plots it can draw. The user then composes tabs freely: any
 * subset of the catalogue, in any order, up to MAX_PANELS_PER_SCREEN per tab, with individual
 * curves switched on and off. Every tab can be popped out, so several windows can be open at once,
 * each following the live data. The layout is remembered per lab in localStorage.
 *
 *   const workspace = new PlotWorkspace({ labKey, monitor, catalog, defaultTabs });
 *   workspace.render(base, panels)   // base: { title, statusText, statusColor, footer, spectrogramResetKey }
 *                                    // panels: { [catalogueId]: panel } (see monitor_screen.js)
 */
import { MAX_PANELS_PER_SCREEN, clippedFraction, resolvePanelAxes } from './plot_axes.js';
import { addResizeGrip, keepInViewport, makeDraggable, raiseWindow } from './float_window.js';

// A gear for the plot windows' settings button (drawn, so it is crisp at every size and theme)
// the plots' text sizes in the windows (factors), and where the choice is remembered
export const PLOT_TEXT_SCALES = [0.8, 1, 1.2, 1.4, 1.7, 2];
const PLOT_TEXT_KEY = 'levisim_plot_text_scale';
const EXPORT_SVG = '<svg viewBox="0 0 24 24" width="16" height="16" aria-hidden="true"><path d="M12 3v11m0 0-4.5-4.5M12 14l4.5-4.5M4 15v4a2 2 0 0 0 2 2h12a2 2 0 0 0 2-2v-4" fill="none" stroke="currentColor" stroke-width="2.2" stroke-linecap="round" stroke-linejoin="round"/></svg>';
const GEAR_SVG = '<svg viewBox="0 0 24 24" width="16" height="16" aria-hidden="true"><path fill="currentColor" fill-rule="evenodd" d="M10.3 2h3.4l.5 2.6a7.6 7.6 0 0 1 1.9 1.1l2.5-.9 1.7 2.9-2 1.7a7.6 7.6 0 0 1 0 2.2l2 1.7-1.7 2.9-2.5-.9a7.6 7.6 0 0 1-1.9 1.1l-.5 2.6h-3.4l-.5-2.6a7.6 7.6 0 0 1-1.9-1.1l-2.5.9-1.7-2.9 2-1.7a7.6 7.6 0 0 1 0-2.2l-2-1.7 1.7-2.9 2.5.9a7.6 7.6 0 0 1 1.9-1.1ZM12 8.6a3.4 3.4 0 1 0 0 6.8 3.4 3.4 0 0 0 0-6.8Z"/></svg>';

const STORAGE_PREFIX = 'levisim_web_plots_v1_';
const SPECTROGRAM_ID = '__spectrogram__';

let uidCounter = 0;
function uid() {
  uidCounter += 1;
  return `t${Date.now().toString(36)}${uidCounter}`;
}

function el(tag, className, text) {
  const node = document.createElement(tag);
  if (className) node.className = className;
  if (text !== undefined) node.textContent = text;
  return node;
}

export class PlotWorkspace {
  constructor({
    labKey,
    monitor,
    catalog,
    defaultTabs,
    plotsButton = document.getElementById('btn-plots'),
    popoutButton = document.getElementById('btn-popout'),
    spectrogramButton = document.getElementById('btn-spectrogram'),
    onLayoutChange = null,
    storage = null,
  }) {
    this.labKey = labKey;
    this.monitor = monitor;
    this.catalog = catalog.slice();
    this.catalogById = Object.fromEntries(this.catalog.map(c => [c.id, c]));
    this.defaultTabs = defaultTabs;
    this.onLayoutChange = onLayoutChange;
    this.plotsButton = plotsButton;
    this.popoutButton = popoutButton;
    this.spectrogramButton = spectrogramButton;
    this.storage = storage || (() => { try { return window.localStorage; } catch (_) { return null; } })();

    this.lastBase = null;
    this.lastPanels = {};
    this.windows = new Map();   // tab id -> { root, canvas, hover }
    this.renderListeners = new Set();
    this.panelTransform = null;
    this.rawPanels = {};

    this._load();

    if (monitor) monitor.onTabClick = (id) => this.selectTab(id);
    // a new screen type restyles the popped-out windows at once, not only at the next update
    if (monitor && typeof monitor.setTheme === 'function') {
      const setTheme = monitor.setTheme.bind(monitor);
      monitor.setTheme = (key) => {
        setTheme(key);
        this._redraw({ skipSpectrogramPush: true });
        for (const win of this.windows.values()) this._buildWindowChrome(win);
      };
    }
    // windows stay inside the browser window when it is resized (or a phone is turned)
    window.addEventListener('resize', () => {
      for (const win of this.windows.values()) keepInViewport(win.root, { minWidth: 300, minHeight: 220 });
    });
    if (plotsButton) plotsButton.addEventListener('click', (ev) => { ev.stopPropagation(); this.openWindow(this.state.active); });
    // a click on the 3D monitor (outside its tab strip) opens the plots in a window
    if (monitor) monitor.onScreenClick = () => this.openWindow(this.state.active);
    if (popoutButton) popoutButton.addEventListener('click', () => this.togglePopOut(this.state.active));
    if (spectrogramButton) spectrogramButton.addEventListener('click', () => this.toggleSpectrogram());

    // Console helper: fraction of plotted samples outside each frame (all zeros when nothing is cut off).
    window.__LEVISIM_PLOT_AUDIT__ = () => this.audit();
    this._syncButtons();
  }

  // ---------------------------------------------------------------- state

  _freshState() {
    const tabs = this.defaultTabs.map(t => ({
      id: uid(),
      name: t.name || '',
      auto: !t.name,
      panels: t.panels.filter(id => this.catalogById[id]).slice(0, MAX_PANELS_PER_SCREEN),
      spectrogram: Boolean(t.spectrogram),
      hidden: {},
    }));
    return { tabs, active: tabs[0].id };
  }

  _load() {
    this.state = this._freshState();
    if (!this.storage) return;
    try {
      const raw = this.storage.getItem(STORAGE_PREFIX + this.labKey);
      if (!raw) return;
      const saved = JSON.parse(raw);
      if (!saved || !Array.isArray(saved.tabs) || saved.tabs.length === 0) return;
      const tabs = saved.tabs.map(t => ({
        id: String(t.id || uid()),
        name: String(t.name || ''),
        auto: Boolean(t.auto),
        panels: (t.panels || []).filter(id => this.catalogById[id]).slice(0, MAX_PANELS_PER_SCREEN),
        spectrogram: Boolean(t.spectrogram),
        hidden: t.hidden && typeof t.hidden === 'object' ? t.hidden : {},
      }));
      this.state = { tabs, active: tabs.some(t => t.id === saved.active) ? saved.active : tabs[0].id };
    } catch (_) { /* a damaged entry falls back to the defaults */ }
  }

  _save() {
    if (!this.storage) return;
    try {
      const cleanTabs = this.state.tabs.map(t => {
        const hidden = {};
        for (const [pid, list] of Object.entries(t.hidden || {})) {
          const kept = (list || []).filter(k => !String(k).startsWith('__ghost__'));
          if (kept.length) hidden[pid] = kept;
        }
        return { ...t, hidden };
      });
      this.storage.setItem(STORAGE_PREFIX + this.labKey, JSON.stringify({ ...this.state, tabs: cleanTabs }));
    } catch (_) { /* ignore */ }
  }

  /** Removes matching hidden-series keys from all tabs (used when transient compare pins are cleared). */
  clearHiddenKeys(predicate) {
    let changed = false;
    for (const tab of this.state.tabs) {
      for (const [pid, list] of Object.entries(tab.hidden || {})) {
        const kept = (list || []).filter(k => !predicate(k));
        if (kept.length !== (list || []).length) {
          changed = true;
          if (kept.length) tab.hidden[pid] = kept; else delete tab.hidden[pid];
        }
      }
    }
    if (changed) this._save();
  }

  _tab(id = this.state.active) {
    return this.state.tabs.find(t => t.id === id) || this.state.tabs[0];
  }

  _tabName(tab) {
    if (!tab.auto && tab.name) return tab.name;
    const labels = tab.panels.map(id => (this.catalogById[id].short || this.catalogById[id].label));
    if (tab.spectrogram) labels.push('Spectrogram');
    return labels.length ? labels.join(' + ') : 'Empty tab';
  }

  _changed({ rebuild = true } = {}) {
    this._save();
    this._syncButtons();
    for (const win of this.windows.values()) this._buildWindowChrome(win, { force: rebuild });
    this._redraw({ skipSpectrogramPush: true });
    if (this.onLayoutChange) this.onLayoutChange(this);
  }

  // ---------------------------------------------------------------- queries

  /** Catalogue ids currently drawn somewhere: on the active tab or in a pop-out window. */
  visiblePanelIds() {
    const ids = new Set(this._tab().panels);
    for (const tabId of this._windowTabIds()) {
      const tab = this.state.tabs.find(t => t.id === tabId);
      if (tab) tab.panels.forEach(id => ids.add(id));
    }
    return ids;
  }

  isPanelVisible(id) {
    return this.visiblePanelIds().has(id);
  }

  activePanelIds() {
    return this._tab().panels.slice();
  }

  // ---------------------------------------------------------------- actions

  selectTab(id) {
    if (!this.state.tabs.some(t => t.id === id) || id === this.state.active) return;
    this.state.active = id;
    if (this.monitor) this.monitor.resetSpectrogram();
    this._changed();
  }

  addTab(panels = [], name = '', { activate = true } = {}) {
    if (this.state.tabs.length >= 8) return null;
    const used = new Set(this.state.tabs.flatMap(t => t.panels));
    // a new tab starts with the first plot that no other tab shows yet
    const initial = panels.length ? panels : this.catalog.filter(c => !used.has(c.id)).slice(0, 1).map(c => c.id);
    const tab = { id: uid(), name, auto: !name, panels: initial.slice(0, MAX_PANELS_PER_SCREEN), spectrogram: false, hidden: {} };
    this.state.tabs.push(tab);
    if (activate) {
      this.state.active = tab.id;
      if (this.monitor) this.monitor.resetSpectrogram();
    }
    this._changed();
    return tab.id;
  }

  removeTab(id) {
    if (this.state.tabs.length <= 1) return;
    const idx = this.state.tabs.findIndex(t => t.id === id);
    if (idx < 0) return;
    this.state.tabs.splice(idx, 1);
    const fallback = this.state.tabs[Math.max(0, idx - 1)].id;
    if (this.state.active === id) this.state.active = fallback;
    // a window on the removed tab moves to the tab before it
    for (const win of this.windows.values()) if (win.tabId === id) win.tabId = fallback;
    this._changed();
  }

  renameTab(id, name) {
    const tab = this._tab(id);
    const clean = String(name || '').trim().slice(0, 28);
    tab.name = clean;
    tab.auto = clean === '';
    this._save();
    this._syncButtons();
    for (const win of this.windows.values()) this._buildWindowChrome(win, { skipSettings: true });
    this._redraw({ skipSpectrogramPush: true });
    if (this.onLayoutChange) this.onLayoutChange(this);
  }

  _slotsUsed(tab) {
    return tab.panels.length + (tab.spectrogram ? 1 : 0);
  }

  togglePanel(panelId, tabId = this.state.active) {
    const tab = this._tab(tabId);
    const at = tab.panels.indexOf(panelId);
    if (at >= 0) tab.panels.splice(at, 1);
    else if (this.catalogById[panelId] && this._slotsUsed(tab) < MAX_PANELS_PER_SCREEN) tab.panels.push(panelId);
    else return false;
    if (tab.id === this.state.active && this.monitor) this.monitor.resetSpectrogram();
    this._changed();
    return true;
  }

  movePanel(panelId, direction, tabId = this.state.active) {
    const tab = this._tab(tabId);
    const at = tab.panels.indexOf(panelId);
    const to = at + direction;
    if (at < 0 || to < 0 || to >= tab.panels.length) return;
    [tab.panels[at], tab.panels[to]] = [tab.panels[to], tab.panels[at]];
    if (tab.id === this.state.active && this.monitor) this.monitor.resetSpectrogram();
    this._changed();
  }

  /** Replaces the plots of the active tab (used by lab presets that call for a particular view). */
  showPanels(panelIds) {
    const tab = this._tab();
    tab.panels = panelIds.filter(id => this.catalogById[id]).slice(0, MAX_PANELS_PER_SCREEN - (tab.spectrogram ? 1 : 0));
    if (this.monitor) this.monitor.resetSpectrogram();
    this._changed();
  }

  /**
   * Brings a set of plots into view: selects the tab that shows exactly these, failing that a tab
   * that includes them all, and only if there is none replaces the plots of the active tab.
   */
  focusPanels(panelIds) {
    const ids = panelIds.filter(id => this.catalogById[id]);
    const exact = this.state.tabs.find(t => t.panels.length === ids.length && ids.every(id => t.panels.includes(id)));
    const containing = exact || this.state.tabs.find(t => ids.every(id => t.panels.includes(id)));
    if (containing) this.selectTab(containing.id);
    else this.showPanels(ids);
  }

  /** Makes sure a plot is on screen, adding it to the active tab if it is on no visible tab. */
  ensureVisible(panelId) {
    if (this.isPanelVisible(panelId)) return;
    const tab = this._tab();
    if (this._slotsUsed(tab) >= MAX_PANELS_PER_SCREEN) tab.panels.pop();
    tab.panels.push(panelId);
    this._changed();
  }

  toggleSeries(panelId, seriesKey, tabId = this.state.active) {
    const tab = this._tab(tabId);
    const list = tab.hidden[panelId] || [];
    const at = list.indexOf(seriesKey);
    if (at >= 0) list.splice(at, 1); else list.push(seriesKey);
    if (list.length) tab.hidden[panelId] = list; else delete tab.hidden[panelId];
    this._changed();
  }

  toggleSpectrogram(tabId = this.state.active) {
    const tab = this._tab(tabId);
    if (!tab.spectrogram && tab.id !== this.state.active) return false;
    if (!tab.spectrogram && this._slotsUsed(tab) >= MAX_PANELS_PER_SCREEN) return false;
    tab.spectrogram = !tab.spectrogram;
    if (tab.id === this.state.active && this.monitor) this.monitor.resetSpectrogram();
    this._changed();
    return true;
  }

  reset() {
    for (const id of Array.from(this.windows.keys())) this._closeWindow(id);
    this.state = this._freshState();
    if (this.monitor) this.monitor.resetSpectrogram();
    this._changed();
  }

  // ---------------------------------------------------------------- drawing

  _panelsFor(tab, { withSpectrogram = true } = {}) {
    const out = [];
    for (const id of tab.panels) {
      const panel = this.lastPanels[id];
      if (!panel) {
        out.push({ title: (this.catalogById[id] || { label: id }).label.toUpperCase(), series: [], xs: [0, 1],
          emptyText: 'not available at the current settings' });
        continue;
      }
      const hidden = tab.hidden[id];
      if (hidden && hidden.length) {
        out.push({ ...panel, series: panel.series.map(s => (hidden.includes(s.key || s.label) ? { ...s, hidden: true } : s)) });
      } else {
        out.push(panel);
      }
    }
    if (tab.spectrogram && withSpectrogram) out.push({ kind: 'spectrogram' });
    return out;
  }

  /**
   * Draws the current data: the active tab on the 3D monitor and every popped-out tab in its window.
   * `panels` maps catalogue ids to panel objects; an id that is missing shows as "not available".
   */
  render(base, panels, opts = {}) {
    this.lastBase = base;
    this.rawPanels = panels || {};
    this.lastPanels = this.panelTransform ? this.panelTransform(this.rawPanels) : this.rawPanels;
    this._redraw(opts);
    for (const win of this.windows.values()) this._buildWindowChrome(win);   // new curves give new chips
    for (const listener of this.renderListeners) listener(base, this.rawPanels);
  }

  /** Calls `listener(base, panels)` after every render; returns a function that removes it. */
  onRender(listener) {
    this.renderListeners.add(listener);
    return () => this.renderListeners.delete(listener);
  }

  /**
   * Sets a function applied to the panels of every render before they are drawn (null for none),
   * and redraws; a layer such as a pinned comparison adds its curves through it.
   */
  setPanelTransform(transform) {
    this.panelTransform = transform || null;
    if (this.lastBase) {
      this.lastPanels = this.panelTransform ? this.panelTransform(this.rawPanels || {}) : (this.rawPanels || {});
      this._redraw({ skipSpectrogramPush: true });
      for (const win of this.windows.values()) this._buildWindowChrome(win);   // new curves give new chips
    }
  }

  _redraw(opts = {}) {
    if (!this.lastBase) return;
    const active = this._tab();
    if (this.monitor) {
      this.monitor.render({
        ...this.lastBase,
        spectrogramResetKey: `${this.lastBase.spectrogramResetKey || ''}|${active.id}|${active.panels[0] || ''}`,
        tabs: this.state.tabs.map(t => ({ id: t.id, name: this._tabName(t), active: t.id === active.id, poppedOut: this._windowTabIds().has(t.id) })),
        panels: this._panelsFor(active),
      }, opts);
    }
    for (const win of this.windows.values()) this._drawWindow(win);
  }

  _drawWindow(win) {
    const tab = this.state.tabs.find(t => t.id === win.tabId);
    if (!win || !tab || !this.lastBase || !this.monitor) return;
    // the rolling spectrogram belongs to the 3D screen's active tab; a window shows its plots only
    const isActive = tab.id === this.state.active;
    this.monitor.drawTo(win.canvas, { ...this.lastBase, panels: this._panelsFor(tab, { withSpectrogram: isActive }) }, win.hover,
      { textScale: this.plotTextScale(), cssWidth: win.canvas.clientWidth || null, cssHeight: win.canvas.clientHeight || null });
  }

  /** The text size of the plots in the windows (a factor; see PLOT_TEXT_SCALES), remembered per browser. */
  plotTextScale() {
    if (this._plotTextScale) return this._plotTextScale;
    let v = NaN;
    try { v = parseFloat(this.storage.getItem(PLOT_TEXT_KEY)); } catch (_) { /* ignore */ }
    this._plotTextScale = PLOT_TEXT_SCALES.includes(v) ? v : 1;
    return this._plotTextScale;
  }

  /** Steps the plots' text size up (+1) or down (-1); redraws every window. */
  stepPlotTextScale(dir) {
    const i = PLOT_TEXT_SCALES.indexOf(this.plotTextScale());
    const next = PLOT_TEXT_SCALES[Math.max(0, Math.min(PLOT_TEXT_SCALES.length - 1, i + dir))];
    this._plotTextScale = next;
    try { this.storage.setItem(PLOT_TEXT_KEY, String(next)); } catch (_) { /* ignore */ }
    for (const win of this.windows.values()) { this._drawWindow(win); this._syncTextButtons(win); }
    return next;
  }

  _syncTextButtons(win) {
    const k = this.plotTextScale();
    const label = win.root.querySelector('.pw-text-value');
    if (label) label.textContent = `${Math.round(k * 100)}%`;
    const down = win.root.querySelector('.pw-text-down'), up = win.root.querySelector('.pw-text-up');
    if (down) down.disabled = k <= PLOT_TEXT_SCALES[0];
    if (up) up.disabled = k >= PLOT_TEXT_SCALES[PLOT_TEXT_SCALES.length - 1];
  }

  /**
   * Draws the window's tab into a new canvas `scale` times the window's size and saves it as an
   * image file of `format` ('png', 'jpeg' or 'webp'). Returns the file name.
   */
  exportWindow(win, format = 'png', scale = 2) {
    const tab = this.state.tabs.find(t => t.id === win.tabId);
    if (!tab || !this.lastBase || !this.monitor) return null;
    const cssW = Math.max(200, win.canvas.clientWidth || 800), cssH = Math.max(140, win.canvas.clientHeight || 460);
    const out = document.createElement('canvas');
    out.width = Math.round(cssW * scale);
    out.height = Math.round(cssH * scale);
    const isActive = tab.id === this.state.active;
    this.monitor.drawTo(out, { ...this.lastBase, panels: this._panelsFor(tab, { withSpectrogram: isActive }) }, null,
      { textScale: this.plotTextScale(), cssWidth: cssW, cssHeight: cssH });
    const type = { png: 'image/png', jpeg: 'image/jpeg', webp: 'image/webp' }[format] || 'image/png';
    const ext = format === 'jpeg' ? 'jpg' : (type === 'image/png' ? 'png' : format);
    const safe = (str) => String(str).toLowerCase().replace(/[^a-z0-9]+/g, '-').replace(/^-|-$/g, '') || 'plots';
    const stamp = new Date().toISOString().slice(0, 19).replace(/[:T]/g, '-');
    const name = `levisim-${safe(this.labKey)}-${safe(this._tabName(tab))}-${stamp}.${ext}`;
    const save = (url, revoke) => {
      const a = document.createElement('a');
      a.href = url;
      a.download = name;
      document.body.appendChild(a);
      a.click();
      a.remove();
      if (revoke) setTimeout(() => URL.revokeObjectURL(url), 4000);
    };
    if (out.toBlob) out.toBlob((blob) => { if (blob) save(URL.createObjectURL(blob), true); }, type, 0.95);
    else save(out.toDataURL(type, 0.95), false);
    return name;
  }

  /** { tabName: { plotTitle: fraction of samples outside the frame } } for every tab. */
  audit() {
    const report = {};
    for (const tab of this.state.tabs) {
      const entry = {};
      for (const panel of this._panelsFor(tab, { withSpectrogram: false })) {
        entry[panel.title || '?'] = clippedFraction(panel, resolvePanelAxes(panel));
      }
      report[this._tabName(tab)] = entry;
    }
    return report;
  }

  // ---------------------------------------------------------------- plot windows
  //
  // A plot window shows one tab at a time, chosen from its own strip of tabs (as the 3D screen
  // does), and has a settings panel with everything about the plots: which plots and curves a tab
  // shows and in which order, the tab's name, the spectrogram, the screen type and the monitor.
  // Several windows can be open, each on a tab of its own choosing.

  /** Ids of the tabs that some window shows. */
  _windowTabIds() {
    return new Set([...this.windows.values()].map(w => w.tabId));
  }

  _windowShowing(tabId) {
    for (const win of this.windows.values()) if (win.tabId === tabId) return win;
    return null;
  }

  /** Opens a window on `tabId` (or brings forward the one that shows it); returns it. */
  openWindow(tabId = this.state.active, { settings = false } = {}) {
    let win = this._windowShowing(tabId);
    if (!win) win = this._openWindow(tabId);
    if (!win) return null;
    if (settings) this._setSettingsOpen(win, true);
    this._raise(win);
    this._changed({ rebuild: false });
    return win;
  }

  togglePopOut(tabId = this.state.active) {
    const win = this._windowShowing(tabId);
    if (win) this._closeWindow(win.id);
    else this._openWindow(tabId);
    this._changed();
  }

  popOutAll() {
    for (const tab of this.state.tabs) if (!this._windowShowing(tab.id)) this._openWindow(tab.id);
    this._changed();
  }

  _openWindow(tabId) {
    const tab = this.state.tabs.find(t => t.id === tabId);
    if (!tab) return null;
    const k = this.windows.size;
    const width = Math.max(420, Math.min(860, window.innerWidth - 420));
    const height = Math.round(width * 0.58) + 44;
    PlotWorkspace.windowSeq = (PlotWorkspace.windowSeq || 0) + 1;
    const id = `w${PlotWorkspace.windowSeq}`;

    const root = el('div', 'plot-window');
    root.style.width = `${width}px`;
    root.style.height = `${height}px`;
    root.style.left = `${Math.max(8, Math.round((window.innerWidth - width) / 2) + 30 * k)}px`;
    root.style.top = `${Math.max(70, window.innerHeight - height - 60 - 30 * k)}px`;

    const bar = el('div', 'plot-window-bar');
    const strip = el('div', 'pw-tabs');
    const buttons = el('span', 'plot-window-buttons');
    // the settings button is labelled (a gear and the word), in the plots' colour, and filled while
    // the settings are open
    const btnSettings = el('button', 'pw-settings-btn');
    btnSettings.type = 'button';
    btnSettings.innerHTML = `${GEAR_SVG}<span>Settings</span>`;
    btnSettings.title = 'Plot settings: what this tab shows, the curves, the spectrogram and the screen';
    btnSettings.setAttribute('aria-label', 'Plot settings');
    btnSettings.setAttribute('aria-expanded', 'false');
    // Export: this tab as an image, in a format (and at a size) chosen from a small menu
    const btnExport = el('button', 'pw-export-btn');
    btnExport.type = 'button';
    btnExport.innerHTML = `${EXPORT_SVG}<span>Export</span>`;
    btnExport.title = 'Save this tab as an image file';
    btnExport.setAttribute('aria-haspopup', 'menu');
    // the plots' text size: smaller, the size now, larger
    const textBox = el('span', 'pw-text-size');
    textBox.title = 'Text size of the plots';
    const btnTextDown = el('button', 'pw-icon pw-text-down', 'A−');
    btnTextDown.title = 'Smaller text in the plots';
    const textValue = el('span', 'pw-text-value', '100%');
    const btnTextUp = el('button', 'pw-icon pw-text-up', 'A+');
    btnTextUp.title = 'Larger text in the plots';
    for (const b of [btnTextDown, btnTextUp, btnExport]) b.type = 'button';
    textBox.append(btnTextDown, textValue, btnTextUp);
    const btnNew = el('button', 'pw-icon', '⧉');
    btnNew.title = 'Open another window (on another tab)';
    const btnClose = el('button', 'pw-icon', '×');
    btnClose.title = 'Close this window';
    // a rule between the tabs and the window's own buttons, so Export does not read as a tab
    const divider = el('span', 'pw-divider');
    divider.setAttribute('aria-hidden', 'true');
    buttons.append(divider, btnExport, textBox, btnSettings, btnNew, btnClose);
    bar.append(strip, buttons);

    const main = el('div', 'pw-main');
    const canvas = el('canvas', 'popout-canvas plot-window-canvas');
    const settings = el('aside', 'pw-settings');
    main.append(canvas, settings);
    root.append(bar, main);
    document.body.appendChild(root);

    const win = { id, tabId, root, canvas, strip, settings, settingsOpen: false, hover: null, signature: '' };
    this.windows.set(id, win);
    addResizeGrip(root, { minWidth: 360, minHeight: 240 });
    makeDraggable(root, bar, { keepSize: 'both' });

    const fit = () => {
      const dpr = Math.min(2, window.devicePixelRatio || 1);
      const w = Math.max(1, canvas.clientWidth || width);
      const h = Math.max(1, canvas.clientHeight || (height - 44));
      if (canvas.width !== Math.round(w * dpr) || canvas.height !== Math.round(h * dpr)) {
        canvas.width = Math.round(w * dpr);
        canvas.height = Math.round(h * dpr);
      }
      this._drawWindow(win);
    };
    if (typeof ResizeObserver !== 'undefined') {
      win.observer = new ResizeObserver(fit);
      win.observer.observe(canvas);
    }

    btnTextDown.addEventListener('click', () => this.stepPlotTextScale(-1));
    btnTextUp.addEventListener('click', () => this.stepPlotTextScale(+1));
    const exportMenu = el('div', 'pw-export-menu');
    exportMenu.setAttribute('role', 'menu');
    exportMenu.hidden = true;
    const fmtRow = el('div', 'pw-export-row');
    fmtRow.append(el('span', 'pw-export-label', 'Format'));
    const fmts = {};
    for (const [key, label] of [['png', 'PNG'], ['jpeg', 'JPEG'], ['webp', 'WebP']]) {
      const b = el('button', 'pw-chip', label);
      b.type = 'button';
      b.addEventListener('click', () => { win.exportFormat = key; syncExport(); });
      fmts[key] = b;
      fmtRow.append(b);
    }
    const sizeRow = el('div', 'pw-export-row');
    sizeRow.append(el('span', 'pw-export-label', 'Size'));
    const sizes = {};
    for (const k of [1, 2, 3]) {
      const b = el('button', 'pw-chip', `${k}×`);
      b.type = 'button';
      b.title = `${k} times the window's size on screen`;
      b.addEventListener('click', () => { win.exportScale = k; syncExport(); });
      sizes[k] = b;
      sizeRow.append(b);
    }
    const btnSave = el('button', 'pw-export-save', 'Save image');
    btnSave.type = 'button';
    exportMenu.append(fmtRow, sizeRow, btnSave);
    root.appendChild(exportMenu);
    win.exportFormat = 'png';
    win.exportScale = 2;
    const syncExport = () => {
      for (const [k, b] of Object.entries(fmts)) b.classList.toggle('on', k === win.exportFormat);
      for (const [k, b] of Object.entries(sizes)) b.classList.toggle('on', Number(k) === win.exportScale);
    };
    syncExport();
    btnExport.addEventListener('click', (ev) => {
      ev.stopPropagation();
      exportMenu.hidden = !exportMenu.hidden;
      btnExport.classList.toggle('active', !exportMenu.hidden);
    });
    btnSave.addEventListener('click', () => {
      this.exportWindow(win, win.exportFormat, win.exportScale);
      exportMenu.hidden = true;
      btnExport.classList.remove('active');
    });
    win.onDocPointerDown = (ev) => {
      if (!exportMenu.hidden && !exportMenu.contains(ev.target) && !btnExport.contains(ev.target)) { exportMenu.hidden = true; btnExport.classList.remove('active'); }
    };
    document.addEventListener('pointerdown', win.onDocPointerDown);
    this._syncTextButtons(win);
    btnClose.addEventListener('click', () => { this._closeWindow(id); this._changed({ rebuild: false }); });
    btnSettings.addEventListener('click', () => this._setSettingsOpen(win, !win.settingsOpen));
    btnNew.addEventListener('click', () => {
      // the new window opens on a tab that no window shows yet (a new one if every tab is shown)
      const shown = this._windowTabIds();
      const free = this.state.tabs.find(t => !shown.has(t.id));
      const next = free ? free.id : this.addTab();
      if (next) this.openWindow(next);
    });
    root.addEventListener('pointerdown', () => this._raise(win));
    canvas.addEventListener('pointermove', (ev) => {
      const rect = canvas.getBoundingClientRect();
      win.hover = { x: ev.clientX - rect.left, y: ev.clientY - rect.top };
      this._drawWindow(win);
    });
    canvas.addEventListener('pointerleave', () => { win.hover = null; this._drawWindow(win); });

    this._buildWindowChrome(win);
    fit();
    this._raise(win);
    return win;
  }

  _setSettingsOpen(win, open) {
    win.settingsOpen = Boolean(open);
    win.root.classList.toggle('settings-open', win.settingsOpen);
    if (win.settingsOpen && win.root.offsetWidth && win.root.offsetWidth < 540) {
      const targetW = Math.min((window.innerWidth || 900) - 16, 540);
      win.root.style.width = `${targetW}px`;
      keepInViewport(win.root, { minWidth: 360, minHeight: 240 });
    }
    const btn = win.root.querySelector('.pw-settings-btn');
    if (btn) btn.setAttribute('aria-expanded', String(win.settingsOpen));
    this._buildWindowChrome(win, { force: true });
  }

  /** Shows `tabId` in the window (the 3D screen keeps its own tab). */
  _showInWindow(win, tabId) {
    if (!this.state.tabs.some(t => t.id === tabId)) return;
    win.tabId = tabId;
    this._changed();
  }

  /** The tab strip and, when open, the settings panel of a window. */
  _buildWindowChrome(win, { force = false, skipSettings = false } = {}) {
    const tab = this.state.tabs.find(t => t.id === win.tabId) || this._tab();
    win.tabId = tab.id;
    const stripSig = this.state.tabs.map(t => `${t.id}:${this._tabName(t)}`).join('|') + `#${win.tabId}@${this.state.active}`;
    if (force || stripSig !== win.stripSignature) {
      win.stripSignature = stripSig;
      win.strip.textContent = '';
      const count = el('span', 'pw-tab-count', `${this.state.tabs.length} tab${this.state.tabs.length === 1 ? '' : 's'}`);
      count.title = 'How many tabs there are; each one narrows to fit, none goes out of sight';
      win.strip.append(count);
      for (const t of this.state.tabs) {
        const b = el('button', 'pw-tab' + (t.id === win.tabId ? ' active' : ''), this._tabName(t));
        b.title = `${this._tabName(t)}: ` + (t.id === this.state.active ? 'also on the 3D screen' : 'show this tab here');
        if (t.id === this.state.active) b.classList.add('on-screen');
        b.addEventListener('click', () => this._showInWindow(win, t.id));
        win.strip.append(b);
      }
      const add = el('button', 'pw-tab pw-tab-add', '+');
      add.title = 'Add a tab and show it here';
      add.disabled = this.state.tabs.length >= 8;
      add.addEventListener('click', () => {
        const id = this.addTab([], '', { activate: false });
        if (id) { win.tabId = id; this._changed(); }
      });
      win.strip.append(add);
    }
    if (!win.settingsOpen) { win.settings.textContent = ''; win.signature = ''; return; }
    const btnTraces = document.getElementById('btn-traces');
    const tracesOn = btnTraces ? (btnTraces.classList.contains('active') ? 1 : 0) : 0;
    const monTheme = this.monitor ? (this.monitor.themeKey || '') : '';
    const monPower = this.monitor ? (this.monitor.powerOn ? 1 : 0) : 1;
    const sig = `${tab.id}|${tab.id === this.state.active ? 1 : 0}|${tab.panels.join(',')}|${tab.spectrogram}|${JSON.stringify(tab.hidden)}|`
      + tab.panels.map(id => this._seriesKeys(id).map(s => s.key).join(',')).join(';')
      + `|${this.windows.size}|${this.state.tabs.length}|${monTheme}|${monPower}|${tracesOn}`;
    if (skipSettings) { win.signature = sig; return; }
    if (!force && sig === win.signature) return;
    win.signature = sig;
    this._buildSettings(win, tab);
  }

  _buildSettings(win, tab) {
    const box = win.settings;
    const focusName = document.activeElement && document.activeElement.classList.contains('pw-name') && box.contains(document.activeElement);
    box.textContent = '';
    const section = (title) => { const s = el('section', 'pw-section'); s.append(el('h4', 'pw-section-title', title)); box.append(s); return s; };

    // this tab: name, plots in order, curves, spectrogram
    const tabSec = section('This tab');
    const name = el('input', 'pw-name');
    name.type = 'text';
    name.maxLength = 28;
    name.placeholder = this._tabName({ ...tab, auto: true });
    name.value = tab.auto ? '' : tab.name;
    name.title = 'Name of this tab (leave empty to name it after its plots)';
    name.addEventListener('input', () => this.renameTab(tab.id, name.value));
    tabSec.append(name);
    const full = this._slotsUsed(tab) >= MAX_PANELS_PER_SCREEN;
    const list = el('div', 'pw-list');
    const ordered = [...tab.panels.map(id => this.catalogById[id]), ...this.catalog.filter(c => !tab.panels.includes(c.id))];
    for (const item of ordered) {
      const position = tab.panels.indexOf(item.id);
      const on = position >= 0;
      const line = el('div', 'pw-item' + (on ? ' on' : ''));
      const label = el('label', 'pw-check');
      const check = el('input');
      check.type = 'checkbox';
      check.checked = on;
      check.disabled = !on && full;
      check.addEventListener('change', () => this.togglePanel(item.id, tab.id));
      label.append(check, el('span', 'pw-order', on ? String(position + 1) : ''), el('span', 'pw-label', item.label));
      line.append(label);
      if (on && tab.panels.length > 1) {
        const up = el('button', 'pw-mini', '↑');
        const down = el('button', 'pw-mini', '↓');
        up.title = 'Move earlier';
        down.title = 'Move later';
        up.disabled = position === 0;
        down.disabled = position === tab.panels.length - 1;
        up.addEventListener('click', () => this.movePanel(item.id, -1, tab.id));
        down.addEventListener('click', () => this.movePanel(item.id, +1, tab.id));
        line.append(up, down);
      }
      list.append(line);
      if (on) {
        const keys = this._seriesKeys(item.id);
        if (keys.length > 1) {
          const chips = el('div', 'pw-chips');
          const hidden = tab.hidden[item.id] || [];
          for (const sk of keys) {
            const chip = el('button', 'pw-chip' + (hidden.includes(sk.key) ? '' : ' on'), sk.label);
            chip.title = 'Show or hide this curve';
            chip.addEventListener('click', () => this.toggleSeries(item.id, sk.key, tab.id));
            chips.append(chip);
          }
          list.append(chips);
        }
      }
    }
    const isActiveTab = tab.id === this.state.active;
    const sLine = el('div', 'pw-item' + (tab.spectrogram ? ' on' : ''));
    sLine.title = isActiveTab
      ? 'Show a rolling spectrogram of plot 1'
      : 'Only available on the active 3D screen tab — click "Show on the 3D screen" first';
    const sLabel = el('label', 'pw-check');
    const sBox = el('input');
    sBox.type = 'checkbox';
    sBox.checked = tab.spectrogram;
    sBox.disabled = !tab.spectrogram && (full || !isActiveTab);
    sBox.addEventListener('change', () => this.toggleSpectrogram(tab.id));
    sLabel.append(sBox, el('span', 'pw-order', ''), el('span', 'pw-label',
      isActiveTab ? 'Live spectrogram of plot 1' : 'Live spectrogram (3D screen tab only)'));
    sLine.append(sLabel);
    list.append(sLine);
    tabSec.append(list);
    tabSec.append(el('p', 'pw-note', full ? `This tab is full (${MAX_PANELS_PER_SCREEN} plots): add a tab with + for more.`
      : `Up to ${MAX_PANELS_PER_SCREEN} plots per tab.`));
    const tabRow = el('div', 'pw-row');
    const onScreen = el('button', 'pill-btn' + (tab.id === this.state.active ? ' active' : ''), tab.id === this.state.active ? 'On the 3D screen' : 'Show on the 3D screen');
    onScreen.addEventListener('click', () => this.selectTab(tab.id));
    tabRow.append(onScreen);
    if (this.state.tabs.length > 1) {
      const remove = el('button', 'pill-btn', 'Remove tab');
      remove.addEventListener('click', () => this.removeTab(tab.id));
      tabRow.append(remove);
    }
    tabSec.append(tabRow);

    // the monitor: screen type, power, live traces where the lab has them
    const scr = section('Screen');
    const selTheme = document.getElementById('sel-theme');
    if (selTheme) {
      const sel = el('select', 'pill-select pw-select');
      for (const o of selTheme.options) {
        const opt = el('option', '', o.textContent.replace(/^Screen:\s*/, ''));
        opt.value = o.value;
        sel.append(opt);
      }
      sel.value = selTheme.value;
      sel.title = 'Look of the screen and of these windows';
      sel.addEventListener('change', () => {
        selTheme.value = sel.value;
        selTheme.dispatchEvent(new Event('change', { bubbles: true }));
      });
      const lab = el('label', 'pw-field');
      lab.append(el('span', 'pw-field-k', 'Screen type'), sel);
      scr.append(lab);
    }
    const scrRow = el('div', 'pw-row');
    for (const [btnId, text] of [['btn-mon-power', null], ['btn-traces', null]]) {
      const src = document.getElementById(btnId);
      if (!src) continue;
      const b = el('button', 'pill-btn' + (src.classList.contains('active') ? ' active' : ''), text || src.textContent);
      b.addEventListener('click', () => {
        src.click();
        for (const w of this.windows.values()) this._buildWindowChrome(w, { force: true });
      });
      scrRow.append(b);
    }
    if (scrRow.childNodes.length) scr.append(scrRow);

    // layout of all tabs
    const lay = section('All tabs');
    const layRow = el('div', 'pw-row');
    const all = el('button', 'pill-btn', 'A window for every tab');
    all.addEventListener('click', () => this.popOutAll());
    const reset = el('button', 'pill-btn', 'Reset tabs');
    reset.title = 'Back to the default tabs of this lab';
    reset.addEventListener('click', () => this.reset());
    layRow.append(all, reset);
    lay.append(layRow);
    lay.append(el('p', 'pw-note', 'Click the monitor in the lab to open a window; its tabs can also be clicked on the 3D screen.'));

    if (focusName) {
      const again = box.querySelector('.pw-name');
      if (again) { again.focus(); again.setSelectionRange(again.value.length, again.value.length); }
    }
  }

  _raise(win) {
    raiseWindow(win.root);   // one stacking order for every floating window of the lab
  }

  _closeWindow(winId) {
    const win = this.windows.get(winId);
    if (!win) return;
    if (win.onDocPointerDown) document.removeEventListener('pointerdown', win.onDocPointerDown);
    if (win.observer) win.observer.disconnect();
    win.root.remove();
    this.windows.delete(winId);
  }

  // ---------------------------------------------------------------- top-bar buttons

  _syncButtons() {
    const tab = this._tab();
    if (this.plotsButton) {
      this.plotsButton.textContent = 'Plots';
      this.plotsButton.title = 'Open the plots in a window, with their tabs and settings';
      this.plotsButton.classList.toggle('active', this.windows.size > 0);
    }
    if (this.popoutButton) {
      const out = Boolean(this._windowShowing(tab.id));
      this.popoutButton.textContent = out ? 'Dock Tab' : 'Pop Out Tab';
      this.popoutButton.classList.toggle('active', out);
    }
    if (this.spectrogramButton) {
      this.spectrogramButton.textContent = tab.spectrogram ? 'Spectrogram: ON' : 'Spectrogram: OFF';
      this.spectrogramButton.classList.toggle('active', tab.spectrogram);
    }
  }

  /** The old "Plots" menu: now the settings panel of a plot window. */
  togglePopover(force) {
    if (force === false) return;
    this.openWindow(this.state.active, { settings: true });
  }

  _seriesKeys(panelId) {
    const panel = this.lastPanels[panelId];
    if (!panel || !panel.series) return [];
    const seen = new Set();
    const out = [];
    for (const s of panel.series) {
      const key = s.key || s.label;
      if (!key || seen.has(key)) continue;
      seen.add(key);
      out.push({ key, label: s.label || key });
    }
    return out;
  }
}
