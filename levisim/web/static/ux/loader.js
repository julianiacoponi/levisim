// Loads the lab's tool panels (tour, robot, missions; map, compare, listen, palette) into the column
// on the left of the window, with a Tools box at the top that shows or hides each panel, in two
// groups, and minimises the whole column. Every lab opens with the column open and only the panels
// marked defaultShown (the robot guide) shown; the visitor's toggles last until the page is left.
import { dock, el, makeUndockable } from './core.js';

// The tool panels, in two groups: guides that lead the visitor through the lab (a tour, the robot,
// missions to solve), and tools to explore the parameters and measure (a map of the operating
// point, pinned curves to compare, the spectra as sound, a command palette).
export const UX_GROUPS = [
  { id: 'guides',  title: 'Guides & missions', hint: 'be shown round, or set a goal' },
  { id: 'explore', title: 'Explore & measure', hint: 'map, compare, listen, command' },
];

export const UX_OPTIONS = {
  tour:     { title: 'Guided tour',         short: 'Tour',     group: 'guides',  load: () => import('./tour.js') },
  robot:    { title: 'Robot guide',         short: 'Robot',    group: 'guides',  load: () => import('./robot.js'), defaultShown: true },
  missions: { title: 'Missions',            short: 'Missions', group: 'guides',  load: () => import('./missions.js') },
  map:      { title: 'Operating-point map', short: 'Map',      group: 'explore', load: () => import('./map.js') },
  compare:  { title: 'Pin and compare',     short: 'Compare',  group: 'explore', load: () => import('./compare.js') },
  listen:   { title: 'Listen',              short: 'Listen',   group: 'explore', load: () => import('./listen.js') },
  palette:  { title: 'Command palette',     short: 'Commands', group: 'explore', load: () => import('./palette.js') },
};

/** The panels a lab opens with (only the robot guide): the column is open, the rest hidden. */
export function defaultShown() {
  return Object.keys(UX_OPTIONS).filter(name => UX_OPTIONS[name].defaultShown === true);
}

function addStylesheet() {
  if (document.getElementById('ux-style')) return;
  const link = document.createElement('link');
  link.id = 'ux-style';
  link.rel = 'stylesheet';
  link.href = '../ux/ux.css';
  document.head.appendChild(link);
}

/** The panel that option `name` put in the dock (it may have been dragged out of it since). */
function panelOf(name) {
  return document.querySelector(`.ux-panel[data-ux="${name}"]`);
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
  box.append(head);
  // one labelled row of toggles per group
  const grids = {};
  for (const group of UX_GROUPS) {
    const section = el('div', 'ux-tools-group');
    section.dataset.group = group.id;
    const label = el('div', 'ux-tools-group-title', group.title);
    label.title = group.hint;
    const grid = el('div', 'ux-tools-grid');
    section.append(label, grid);
    box.append(section);
    grids[group.id] = grid;
  }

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
    box.classList.toggle('minimised', Boolean(choice.minimised));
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
      apply();
    });
    toggles[name] = t;
    (grids[option.group] || grids[UX_GROUPS[0].id]).appendChild(t);
  }
  fold.addEventListener('click', () => {
    choice.minimised = !choice.minimised;
    apply();
  });
  dock().prepend(box);
  makeUndockable(box, head);
  return apply;
}

/**
 * Loads every panel into the lab and shows those in `shown` (when null, those of defaultShown(): the
 * robot guide alone), with the column open; returns { name: instance }.
 */
export async function attachUX(lab, shown = null) {
  addStylesheet();
  const all = Object.keys(UX_OPTIONS);
  const choice = shown === null
    ? { shown: defaultShown(), minimised: false }
    : { shown: shown.includes('all') ? all : shown.filter(n => UX_OPTIONS[n]), minimised: false };
  document.body.classList.add('ux-on');
  const attached = {};
  // Fetch together but attach in the normal order so panels see their dependencies.
  if (lab.botPreview) choice.minimised = true;
  const loaded = lab.botPreview && await Promise.allSettled(all.map(name => UX_OPTIONS[name].load()));
  for (const [i, name] of all.entries()) {
    try {
      if (loaded && loaded[i].status === 'rejected') throw loaded[i].reason;
      const module = loaded ? loaded[i].value : await UX_OPTIONS[name].load();
      attached[name] = module.attach(lab);
      // hidden at once unless it is to be shown, so that the column does not flash every panel
      // while the rest load
      const panel = panelOf(name);
      if (panel) panel.classList.toggle('ux-off', !choice.shown.includes(name));
    } catch (err) {
      console.error(`levisim: tool panel "${name}" failed to start`, err);
    }
  }
  const apply = addTools(choice, attached);
  apply();
  lab.ux = attached;
  return attached;
}
