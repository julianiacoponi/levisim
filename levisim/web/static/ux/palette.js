// UX option "palette": every control of the lab from the keyboard. Ctrl/⌘ K (or /) opens a list
// of commands collected from the page itself: presets, views, plot tabs, sliders, selects, switches.
// Typing words filters; a number after the words of a slider sets it ("pressure 1e-6").
import { controlLabel, controlRange, dockPanel, el, fmt, setControl } from './core.js';
import { makeDraggable } from '../shared/float_window.js';

const NUMBER = /^[-+−]?(\d+\.?\d*|\.\d+)(e[-+−]?\d+)?$/i;

function collectCommands(lab) {
  const commands = [];
  const add = (kind, text, run, detail = '') => commands.push({ kind, text, run, detail, hay: `${kind} ${text}`.toLowerCase() });

  for (const btn of document.querySelectorAll('.preset-btn')) {
    const name = (btn.firstChild && btn.firstChild.textContent ? btn.firstChild.textContent : btn.textContent).trim();
    const ref = btn.querySelector('.preset-ref');
    add('preset', name, () => btn.click(), ref ? ref.textContent : '');
  }
  for (const btn of document.querySelectorAll('[data-cam]')) {
    add('view', btn.textContent.trim() || btn.dataset.cam, () => btn.click());
  }
  const ws = lab.workspace;
  if (ws && ws.state && ws.state.tabs) {
    for (const tab of ws.state.tabs) add('plots', ws._tabName(tab), () => ws.selectTab(tab.id), 'monitor tab');
    for (const entry of ws.catalog || []) {
      add('plots', `only ${entry.label || entry.title || entry.id}`, () => ws.focusPanels([entry.id]), 'show this plot');
    }
  }
  for (const input of document.querySelectorAll('input[type="range"]')) {
    if (!input.id) continue;
    const r = controlRange(input.id);
    const label = controlLabel(input.id);
    commands.push({
      kind: 'set', text: label, slider: input.id, detail: `${fmt(r.min, 4)} … ${fmt(r.max, 4)} (now ${fmt(r.value, 4)})`,
      hay: `set ${label}`.toLowerCase(),
      run: (value) => { if (Number.isFinite(value)) setControl(input.id, value); else input.focus(); },
    });
  }
  for (const select of document.querySelectorAll('select')) {
    if (!select.id) continue;
    const label = controlLabel(select.id);
    for (const option of select.options) {
      add('choose', `${label}: ${option.textContent.trim()}`, () => setControl(select.id, option.value));
    }
  }
  for (const box of document.querySelectorAll('input[type="checkbox"]')) {
    if (!box.id) continue;
    add('switch', controlLabel(box.id), () => setControl(box.id, !box.checked), box.checked ? 'on' : 'off');
  }
  for (const [id, text] of [['btn-light-mode', 'Light / dark room'], ['btn-plots', 'Open the plots window'], ['btn-drawer', 'Show / hide the controls']]) {
    const btn = document.getElementById(id);
    if (btn) add('do', text, () => btn.click());
  }
  return commands;
}

/** Splits "pressure 1e-6" into the words to match and the number to apply (or NaN). */
export function parseQuery(query) {
  const tokens = query.trim().toLowerCase().split(/\s+/).filter(Boolean);
  let value = NaN;
  if (tokens.length && NUMBER.test(tokens[tokens.length - 1])) {
    value = Number(tokens.pop().replace(/−/g, '-'));
  }
  return { words: tokens, value };
}

export function attach(lab) {
  const { root, body } = dockPanel({ id: 'palette', title: 'Command palette', tag: 'Ctrl/⌘ K' });
  const open = el('button', 'ux-btn primary', 'Open the palette');
  open.type = 'button';
  const note = el('p', 'ux-note');
  note.textContent = 'Type a few letters of a preset, a view, a plot or a control. A number after a slider’s name sets it: “pressure 1e-6”, “detuning -300”.';
  body.append(open, note);

  const veil = el('div', 'ux-palette-veil');
  const box = el('div', 'ux-palette');
  const input = el('input', 'ux-palette-input');
  input.type = 'text';
  input.placeholder = 'Preset, view, plot, or “<control> <value>”';
  input.setAttribute('aria-label', 'Command');
  const listEl = el('div', 'ux-palette-list');
  const foot = el('div', 'ux-palette-foot', '↑ ↓ to choose · Enter to run · Esc to close');
  box.append(input, listEl, foot);
  veil.appendChild(box);
  document.body.appendChild(veil);
  // it has no title bar: the line at its foot is the part to drag it by
  makeDraggable(box, foot, { raise: false, keepSize: 'width', keepInView: true, onStart: () => { box.style.transform = 'none'; }, onReset: () => { box.style.transform = ''; } });
  foot.addEventListener('mousedown', (ev) => ev.preventDefault());   // the text box keeps the focus, and with it Esc and Enter

  const view = { commands: [], shown: [], selected: 0, value: NaN };

  const filter = () => {
    const { words, value } = parseQuery(input.value);
    view.value = value;
    view.shown = view.commands.filter(c => words.every(w => c.hay.includes(w)));
    // with a number typed, the sliders come first: they are what a number applies to
    if (Number.isFinite(value)) view.shown.sort((a, b) => Number(Boolean(b.slider)) - Number(Boolean(a.slider)));
    view.selected = 0;
    renderList();
  };

  const renderList = () => {
    listEl.textContent = '';
    view.shown.slice(0, 60).forEach((c, i) => {
      const row = el('div', 'ux-command' + (i === view.selected ? ' sel' : ''));
      const detail = c.slider && Number.isFinite(view.value) ? `→ ${fmt(view.value, 5)}` : c.detail;
      row.append(el('span', 'ux-command-kind', c.kind), el('span', 'ux-command-text', c.text), el('span', 'ux-command-detail', detail));
      row.addEventListener('click', () => runAt(i));
      listEl.appendChild(row);
    });
    if (!view.shown.length) listEl.append(el('div', 'ux-command', 'Nothing matches.'));
  };

  function show() {
    view.commands = collectCommands(lab);
    veil.classList.add('open');
    input.value = '';
    filter();
    input.focus();
  }
  function hide() {
    veil.classList.remove('open');
  }
  function runAt(index) {
    const command = view.shown[index];
    if (!command) return false;
    hide();
    command.run(view.value);
    return true;
  }
  /** Runs the first match of a query without opening the palette (also what Enter does). */
  function run(query) {
    view.commands = collectCommands(lab);
    input.value = query;
    filter();
    return runAt(0);
  }

  open.addEventListener('click', show);
  input.addEventListener('input', filter);
  input.addEventListener('keydown', (ev) => {
    if (ev.key === 'ArrowDown') { view.selected = Math.min(view.shown.length - 1, view.selected + 1); renderList(); ev.preventDefault(); }
    else if (ev.key === 'ArrowUp') { view.selected = Math.max(0, view.selected - 1); renderList(); ev.preventDefault(); }
    else if (ev.key === 'Enter') { runAt(view.selected); ev.preventDefault(); }
    else if (ev.key === 'Escape') { hide(); ev.preventDefault(); }
  });
  veil.addEventListener('pointerdown', (ev) => { if (ev.target === veil) hide(); });
  document.addEventListener('keydown', (ev) => {
    const typing = ev.target && (ev.target.tagName === 'INPUT' || ev.target.tagName === 'TEXTAREA' || ev.target.isContentEditable);
    if ((ev.metaKey || ev.ctrlKey) && ev.key.toLowerCase() === 'k') { ev.preventDefault(); if (veil.classList.contains('open')) hide(); else show(); }
    // '/' opens the palette only while its panel is shown; Ctrl/⌘ K always does
    else if (ev.key === '/' && !typing && !root.classList.contains('ux-off')) { ev.preventDefault(); show(); }
  });

  return { show, hide, run, view, collect: () => collectCommands(lab) };
}
