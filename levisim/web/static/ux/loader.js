// Loads the lab's tool panels (map, missions, compare, tour, palette, listen, robot) into the column
// on the left of the window, with a Tools box at the top that shows or hides each panel and minimises
// the whole column. An option with defaultShown: false is hidden for a visitor who has not chosen yet.
import { dock, el } from './core.js';

export const UX_OPTIONS = {
  map:      { title: 'Operating-point map', short: 'Map',      load: () => import('./map.js') },
  missions: { title: 'Missions',            short: 'Missions', load: () => import('./missions.js') },
  compare:  { title: 'Pin and compare',     short: 'Compare',  load: () => import('./compare.js') },
  tour:     { title: 'Guided tour',         short: 'Tour',     load: () => import('./tour.js') },
  palette:  { title: 'Command palette',     short: 'Commands', load: () => import('./palette.js') },
  listen:   { title: 'Listen',              short: 'Listen',   load: () => import('./listen.js') },
  robot:    { title: 'Robot guide',         short: 'Robot',    load: () => import('./robot.js'), defaultShown: false },
};

/** The options shown to a visitor who has not chosen yet. */
export function defaultShown() {
  return Object.keys(UX_OPTIONS).filter(name => UX_OPTIONS[name].defaultShown !== false);
}

const STORE_KEY = 'levisim-tool-panels';

function loadChoice() {
  try {
    const saved = JSON.parse(window.localStorage.getItem(STORE_KEY));
    if (saved && Array.isArray(saved.shown)) return saved;
  } catch (_) { /* no storage */ }
  return null;
}

function saveChoice(choice) {
  try { window.localStorage.setItem(STORE_KEY, JSON.stringify(choice)); } catch (_) { /* no storage */ }
}

function addStylesheet() {
  if (document.getElementById('ux-style')) return;
  const link = document.createElement('link');
  link.id = 'ux-style';
  link.rel = 'stylesheet';
  link.href = '../ux/ux.css';
  document.head.appendChild(link);
}

/** The panel that option `name` put in the dock. */
function panelOf(name) {
  return dock().querySelector(`.ux-panel[data-ux="${name}"]`);
}

/** The Tools box: one toggle per panel, and a button that minimises the column to this box. */
function addTools(choice, attached) {
  const box = el('section', 'ux-tools');
  const head = el('header', 'ux-tools-head');
  const title = el('span', 'ux-tools-title', 'Tools');
  const hint = el('span', 'ux-tools-hint', 'show or hide a panel');
  const fold = el('button', 'ux-fold', '–');
  fold.type = 'button';
  head.append(title, hint, fold);
  const grid = el('div', 'ux-tools-grid');
  box.append(head, grid);

  const toggles = {};
  const apply = () => {
    for (const name of Object.keys(UX_OPTIONS)) {
      const on = choice.shown.includes(name);
      const panel = panelOf(name);
      if (panel) panel.classList.toggle('ux-off', !on);
      toggles[name].classList.toggle('on', on);
      toggles[name].setAttribute('aria-pressed', String(on));
      // a hidden panel stops what it was doing (the sound, for one)
      if (!on && attached[name] && typeof attached[name].setOn === 'function') attached[name].setOn(false);
      // a shown panel that does something on arrival (the robot) is told so
      if (on && attached[name] && typeof attached[name].shown === 'function') attached[name].shown();
    }
    dock().classList.toggle('minimised', Boolean(choice.minimised));
    fold.textContent = choice.minimised ? '+' : '–';
    fold.title = choice.minimised ? 'Show the tool panels' : 'Minimise the tool panels';
    window.dispatchEvent(new Event('resize'));   // the 3D view is centred in what the column leaves free
  };
  for (const [name, option] of Object.entries(UX_OPTIONS)) {
    const t = el('button', 'ux-tool', option.short);
    t.type = 'button';
    t.dataset.option = name;
    t.title = option.title;
    t.addEventListener('click', () => {
      choice.shown = choice.shown.includes(name) ? choice.shown.filter(n => n !== name) : [...choice.shown, name];
      choice.minimised = false;
      saveChoice(choice);
      apply();
    });
    toggles[name] = t;
    grid.appendChild(t);
  }
  fold.addEventListener('click', () => {
    choice.minimised = !choice.minimised;
    saveChoice(choice);
    apply();
  });
  dock().prepend(box);
  return apply;
}

/**
 * Loads every panel into the lab and shows those in `shown` (all of them when null, unless the
 * visitor chose otherwise before); returns { name: instance }.
 */
export async function attachUX(lab, shown = null) {
  addStylesheet();
  const all = Object.keys(UX_OPTIONS);
  const choice = shown === null
    ? (loadChoice() || { shown: defaultShown(), minimised: false })
    : { shown: shown.includes('all') ? all : shown.filter(n => UX_OPTIONS[n]), minimised: false };
  document.body.classList.add('ux-on');
  const attached = {};
  for (const name of all) {
    try {
      const module = await UX_OPTIONS[name].load();
      attached[name] = module.attach(lab);
    } catch (err) {
      console.error(`levisim: tool panel "${name}" failed to start`, err);
    }
  }
  const apply = addTools(choice, attached);
  apply();
  lab.ux = attached;
  return attached;
}
