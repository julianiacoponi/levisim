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
import { addResizeGrip, keepInViewport, raiseWindow } from './float_window.js';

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
    this.popover = null;
    this.seriesSignature = '';

    this._load();

    if (monitor) monitor.onTabClick = (id) => this.selectTab(id);
    // a new screen type restyles the popped-out windows at once, not only at the next update
    if (monitor && typeof monitor.setTheme === 'function') {
      const setTheme = monitor.setTheme.bind(monitor);
      monitor.setTheme = (key) => { setTheme(key); this._redraw({ skipSpectrogramPush: true }); };
    }
    // windows stay inside the browser window when it is resized (or a phone is turned)
    window.addEventListener('resize', () => {
      for (const win of this.windows.values()) keepInViewport(win.root, { minWidth: 300, minHeight: 220 });
    });
    if (plotsButton) plotsButton.addEventListener('click', (ev) => { ev.stopPropagation(); this.togglePopover(); });
    if (popoutButton) popoutButton.addEventListener('click', () => this.togglePopOut(this.state.active));
    if (spectrogramButton) spectrogramButton.addEventListener('click', () => this.toggleSpectrogram());
    document.addEventListener('pointerdown', (ev) => {
      if (!this.popover || !this.popover.classList.contains('open')) return;
      if (this.popover.contains(ev.target) || (plotsButton && plotsButton.contains(ev.target))) return;
      this.togglePopover(false);
    });
    document.addEventListener('keydown', (ev) => { if (ev.key === 'Escape') this.togglePopover(false); });
    window.addEventListener('resize', () => this._positionPopover());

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
    try { this.storage.setItem(STORAGE_PREFIX + this.labKey, JSON.stringify(this.state)); } catch (_) { /* ignore */ }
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
    if (rebuild) this._buildPopover();
    this._redraw({ skipSpectrogramPush: true });
    if (this.onLayoutChange) this.onLayoutChange(this);
  }

  // ---------------------------------------------------------------- queries

  /** Catalogue ids currently drawn somewhere: on the active tab or in a pop-out window. */
  visiblePanelIds() {
    const ids = new Set(this._tab().panels);
    for (const tabId of this.windows.keys()) {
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

  addTab(panels = [], name = '') {
    if (this.state.tabs.length >= 8) return null;
    const used = new Set(this.state.tabs.flatMap(t => t.panels));
    // a new tab starts with the first plot that no other tab shows yet
    const initial = panels.length ? panels : this.catalog.filter(c => !used.has(c.id)).slice(0, 1).map(c => c.id);
    const tab = { id: uid(), name, auto: !name, panels: initial.slice(0, MAX_PANELS_PER_SCREEN), spectrogram: false, hidden: {} };
    this.state.tabs.push(tab);
    this.state.active = tab.id;
    if (this.monitor) this.monitor.resetSpectrogram();
    this._changed();
    return tab.id;
  }

  removeTab(id) {
    if (this.state.tabs.length <= 1) return;
    const idx = this.state.tabs.findIndex(t => t.id === id);
    if (idx < 0) return;
    this._closeWindow(id);
    this.state.tabs.splice(idx, 1);
    if (this.state.active === id) this.state.active = this.state.tabs[Math.max(0, idx - 1)].id;
    this._changed();
  }

  renameTab(id, name) {
    const tab = this._tab(id);
    const clean = String(name || '').trim().slice(0, 28);
    tab.name = clean;
    tab.auto = clean === '';
    this._changed({ rebuild: false });
    this._refreshTabLabels();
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
    if (!tab.spectrogram && this._slotsUsed(tab) >= MAX_PANELS_PER_SCREEN) return false;
    tab.spectrogram = !tab.spectrogram;
    if (this.monitor) this.monitor.resetSpectrogram();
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
    this._refreshSeriesChips();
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
      this._refreshSeriesChips();
    }
  }

  _redraw(opts = {}) {
    if (!this.lastBase) return;
    const active = this._tab();
    if (this.monitor) {
      this.monitor.render({
        ...this.lastBase,
        spectrogramResetKey: `${this.lastBase.spectrogramResetKey || ''}|${active.id}|${active.panels[0] || ''}`,
        tabs: this.state.tabs.map(t => ({ id: t.id, name: this._tabName(t), active: t.id === active.id, poppedOut: this.windows.has(t.id) })),
        panels: this._panelsFor(active),
      }, opts);
    }
    for (const tabId of this.windows.keys()) this._drawWindow(tabId);
  }

  _drawWindow(tabId) {
    const win = this.windows.get(tabId);
    const tab = this.state.tabs.find(t => t.id === tabId);
    if (!win || !tab || !this.lastBase || !this.monitor) return;
    win.title.textContent = this._tabName(tab);
    // the rolling spectrogram belongs to the 3D screen's active tab; a window shows its plots only
    const isActive = tabId === this.state.active;
    this.monitor.drawTo(win.canvas, { ...this.lastBase, panels: this._panelsFor(tab, { withSpectrogram: isActive }) }, win.hover);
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

  // ---------------------------------------------------------------- pop-out windows

  togglePopOut(tabId = this.state.active) {
    if (this.windows.has(tabId)) this._closeWindow(tabId);
    else this._openWindow(tabId);
    this._changed();
  }

  popOutAll() {
    for (const tab of this.state.tabs) if (!this.windows.has(tab.id)) this._openWindow(tab.id);
    this._changed();
  }

  _openWindow(tabId) {
    const tab = this.state.tabs.find(t => t.id === tabId);
    if (!tab) return;
    const k = this.windows.size;
    const width = Math.max(320, Math.min(720, window.innerWidth - 380));
    const height = Math.round(width * 0.625) + 38;

    const root = el('div', 'plot-window');
    root.style.width = `${width}px`;
    root.style.height = `${height}px`;
    root.style.left = `${14 + 30 * k}px`;
    root.style.top = `${Math.max(64, window.innerHeight - height - 54 - 30 * k)}px`;

    const bar = el('div', 'popout-bar plot-window-bar');
    const title = el('span', 'plot-window-title', this._tabName(tab));
    const buttons = el('span', 'plot-window-buttons');
    const btnEdit = el('button', 'pill-btn', 'Plots');
    const btnClose = el('button', 'pill-btn', 'Close');
    btnEdit.title = 'Choose the plots of this window';
    buttons.append(btnEdit, btnClose);
    bar.append(title, buttons);

    const canvas = el('canvas', 'popout-canvas plot-window-canvas');
    root.append(bar, canvas);
    document.body.appendChild(root);

    const win = { root, canvas, title, hover: null };
    this.windows.set(tabId, win);
    // a visible grip at the corner to resize the window (the canvas follows, see fit below)
    addResizeGrip(root, { minWidth: 300, minHeight: 220 });

    const fit = () => {
      const dpr = Math.min(2, window.devicePixelRatio || 1);
      const w = Math.max(200, canvas.clientWidth || width);
      const h = Math.max(140, canvas.clientHeight || (height - 38));
      if (canvas.width !== Math.round(w * dpr) || canvas.height !== Math.round(h * dpr)) {
        canvas.width = Math.round(w * dpr);
        canvas.height = Math.round(h * dpr);
      }
      this._drawWindow(tabId);
    };
    if (typeof ResizeObserver !== 'undefined') {
      win.observer = new ResizeObserver(fit);
      win.observer.observe(root);
    }
    fit();

    btnClose.addEventListener('click', () => { this._closeWindow(tabId); this._changed(); });
    btnEdit.addEventListener('click', (ev) => {
      ev.stopPropagation();
      this.state.active = tabId;
      this._changed();
      this.togglePopover(true);
    });
    root.addEventListener('pointerdown', () => this._raise(win));

    // drag by the title bar
    let drag = null;
    bar.addEventListener('pointerdown', (ev) => {
      if (ev.target.closest('button')) return;
      drag = { x: ev.clientX, y: ev.clientY, left: root.offsetLeft, top: root.offsetTop };
      bar.setPointerCapture(ev.pointerId);
    });
    bar.addEventListener('pointermove', (ev) => {
      if (!drag) return;
      const left = Math.max(-root.offsetWidth + 80, Math.min(window.innerWidth - 80, drag.left + ev.clientX - drag.x));
      const top = Math.max(0, Math.min(window.innerHeight - 38, drag.top + ev.clientY - drag.y));
      root.style.left = `${left}px`;
      root.style.top = `${top}px`;
    });
    const endDrag = (ev) => { if (drag) { drag = null; try { bar.releasePointerCapture(ev.pointerId); } catch (_) { /* ignore */ } } };
    bar.addEventListener('pointerup', endDrag);
    bar.addEventListener('pointercancel', endDrag);

    // cursor read-out
    canvas.addEventListener('pointermove', (ev) => {
      const rect = canvas.getBoundingClientRect();
      win.hover = { x: ev.clientX - rect.left, y: ev.clientY - rect.top };
      this._drawWindow(tabId);
    });
    canvas.addEventListener('pointerleave', () => { win.hover = null; this._drawWindow(tabId); });
    this._raise(win);
  }

  _raise(win) {
    raiseWindow(win.root);   // one stacking order for every floating window of the lab
  }

  _closeWindow(tabId) {
    const win = this.windows.get(tabId);
    if (!win) return;
    if (win.observer) win.observer.disconnect();
    win.root.remove();
    this.windows.delete(tabId);
  }

  // ---------------------------------------------------------------- top-bar buttons

  _syncButtons() {
    const tab = this._tab();
    if (this.plotsButton) {
      this.plotsButton.textContent = `Plots: ${this._tabName(tab)} ▾`;
      this.plotsButton.title = 'Choose which plots the monitor shows, arrange them in tabs and pop tabs out';
    }
    if (this.popoutButton) {
      const out = this.windows.has(tab.id);
      this.popoutButton.textContent = out ? 'Dock Tab' : 'Pop Out Tab';
      this.popoutButton.classList.toggle('active', out);
    }
    if (this.spectrogramButton) {
      this.spectrogramButton.textContent = tab.spectrogram ? 'Spectrogram: ON' : 'Spectrogram: OFF';
      this.spectrogramButton.classList.toggle('active', tab.spectrogram);
    }
  }

  // ---------------------------------------------------------------- popover

  togglePopover(force) {
    if (!this.popover) {
      this.popover = el('div', 'plots-popover');
      document.body.appendChild(this.popover);
    }
    const open = force !== undefined ? Boolean(force) : !this.popover.classList.contains('open');
    this.popover.classList.toggle('open', open);
    if (this.plotsButton) this.plotsButton.classList.toggle('active', open);
    if (open) {
      this._buildPopover();
      this._positionPopover();
    }
  }

  _positionPopover() {
    if (!this.popover || !this.popover.classList.contains('open') || !this.plotsButton) return;
    if (window.innerWidth <= 900) {
      this.popover.style.left = '';
      this.popover.style.top = '';
      return;
    }
    const r = this.plotsButton.getBoundingClientRect();
    const width = this.popover.offsetWidth || 380;
    this.popover.style.left = `${Math.max(10, Math.min(window.innerWidth - width - 10, r.left))}px`;
    this.popover.style.top = `${r.bottom + 10}px`;
  }

  _refreshTabLabels() {
    if (!this.popover) return;
    this.popover.querySelectorAll('.pp-tab').forEach(btn => {
      const tab = this.state.tabs.find(t => t.id === btn.dataset.tab);
      const label = btn.querySelector('.pp-tab-name');
      if (tab && label) label.textContent = (this.windows.has(tab.id) ? '↗ ' : '') + this._tabName(tab);
    });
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

  _refreshSeriesChips() {
    if (!this.popover || !this.popover.classList.contains('open')) return;
    const tab = this._tab();
    const signature = tab.panels.map(id => `${id}:${this._seriesKeys(id).map(s => s.key).join(',')}`).join('|');
    if (signature !== this.seriesSignature) this._buildPopover();
  }

  _buildPopover() {
    if (!this.popover || !this.popover.classList.contains('open')) return;
    const pop = this.popover;
    const tab = this._tab();
    const focusName = document.activeElement && document.activeElement.classList.contains('pp-name');
    pop.textContent = '';
    this.seriesSignature = tab.panels.map(id => `${id}:${this._seriesKeys(id).map(s => s.key).join(',')}`).join('|');

    const head = el('div', 'pp-head');
    head.append(el('span', 'pp-title', 'Monitor plots'));
    const close = el('button', 'pp-icon', '×');
    close.title = 'Close';
    close.addEventListener('click', () => this.togglePopover(false));
    head.append(close);
    pop.append(head);

    // tabs
    const strip = el('div', 'pp-tabs');
    for (const t of this.state.tabs) {
      const btn = el('button', 'pp-tab' + (t.id === tab.id ? ' active' : ''));
      btn.dataset.tab = t.id;
      btn.append(el('span', 'pp-tab-name', (this.windows.has(t.id) ? '↗ ' : '') + this._tabName(t)));
      btn.addEventListener('click', () => this.selectTab(t.id));
      if (this.state.tabs.length > 1) {
        const x = el('span', 'pp-tab-x', '×');
        x.title = 'Remove this tab';
        x.addEventListener('click', (ev) => { ev.stopPropagation(); this.removeTab(t.id); });
        btn.append(x);
      }
      strip.append(btn);
    }
    const add = el('button', 'pp-tab pp-tab-add', '+ Tab');
    add.title = 'Add a tab';
    add.disabled = this.state.tabs.length >= 8;
    add.addEventListener('click', () => this.addTab());
    strip.append(add);
    pop.append(strip);

    // name + pop out
    const row = el('div', 'pp-row');
    const name = el('input', 'pp-name');
    name.type = 'text';
    name.maxLength = 28;
    name.placeholder = this._tabName({ ...tab, auto: true });
    name.value = tab.auto ? '' : tab.name;
    name.title = 'Name of this tab (leave empty to name it after its plots)';
    name.addEventListener('input', () => this.renameTab(tab.id, name.value));
    const pop1 = el('button', 'pill-btn' + (this.windows.has(tab.id) ? ' active' : ''), this.windows.has(tab.id) ? 'Dock' : 'Pop out');
    pop1.title = 'Open this tab in its own 2D window (several tabs can be open at once)';
    pop1.addEventListener('click', () => this.togglePopOut(tab.id));
    const popAll = el('button', 'pill-btn', 'Pop out all');
    popAll.title = 'Open every tab in its own window';
    popAll.addEventListener('click', () => this.popOutAll());
    row.append(name, pop1, popAll);
    pop.append(row);

    // plots of this tab, in order, then the rest of the catalogue
    const full = this._slotsUsed(tab) >= MAX_PANELS_PER_SCREEN;
    const list = el('div', 'pp-list');
    const ordered = [...tab.panels.map(id => this.catalogById[id]), ...this.catalog.filter(c => !tab.panels.includes(c.id))];
    for (const item of ordered) {
      const position = tab.panels.indexOf(item.id);
      const on = position >= 0;
      const line = el('div', 'pp-item' + (on ? ' on' : ''));
      const label = el('label', 'pp-check');
      const box = el('input');
      box.type = 'checkbox';
      box.checked = on;
      box.disabled = !on && full;
      box.addEventListener('change', () => this.togglePanel(item.id));
      label.append(box, el('span', 'pp-order', on ? String(position + 1) : ''), el('span', 'pp-label', item.label));
      line.append(label);
      if (on && tab.panels.length > 1) {
        const move = el('span', 'pp-move');
        const up = el('button', 'pp-icon', '↑');
        const down = el('button', 'pp-icon', '↓');
        up.title = 'Move earlier';
        down.title = 'Move later';
        up.disabled = position === 0;
        down.disabled = position === tab.panels.length - 1;
        up.addEventListener('click', () => this.movePanel(item.id, -1));
        down.addEventListener('click', () => this.movePanel(item.id, +1));
        move.append(up, down);
        line.append(move);
      }
      list.append(line);
      if (item.hint && !on) {
        list.append(el('div', 'pp-hint', item.hint));
      }
      if (on) {
        const keys = this._seriesKeys(item.id);
        if (keys.length > 1) {
          const chips = el('div', 'pp-series');
          const hidden = tab.hidden[item.id] || [];
          for (const s of keys) {
            const chip = el('button', 'pp-chip' + (hidden.includes(s.key) ? '' : ' on'), s.label);
            chip.title = 'Show or hide this curve';
            chip.addEventListener('click', () => this.toggleSeries(item.id, s.key));
            chips.append(chip);
          }
          list.append(chips);
        }
      }
    }
    // the spectrogram is one more thing a tab can show
    const sLine = el('div', 'pp-item' + (tab.spectrogram ? ' on' : ''));
    const sLabel = el('label', 'pp-check');
    const sBox = el('input');
    sBox.type = 'checkbox';
    sBox.checked = tab.spectrogram;
    sBox.disabled = !tab.spectrogram && full;
    sBox.addEventListener('change', () => this.toggleSpectrogram());
    sLabel.append(sBox, el('span', 'pp-order', ''), el('span', 'pp-label', 'Live spectrogram of plot 1'));
    sLine.append(sLabel);
    list.append(sLine);
    pop.append(list);

    const foot = el('div', 'pp-foot');
    foot.append(el('span', 'pp-note', full ? `This tab is full (${MAX_PANELS_PER_SCREEN} plots): add a tab for more`
      : `Up to ${MAX_PANELS_PER_SCREEN} plots per tab; tabs can also be clicked on the 3D screen`));
    const reset = el('button', 'pill-btn', 'Reset');
    reset.title = 'Back to the default tabs of this lab';
    reset.addEventListener('click', () => this.reset());
    foot.append(reset);
    pop.append(foot);

    if (focusName) {
      const again = pop.querySelector('.pp-name');
      if (again) { again.focus(); again.setSelectionRange(again.value.length, again.value.length); }
    }
    this._positionPopover();
  }
}
