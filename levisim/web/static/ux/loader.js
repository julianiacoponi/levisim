// Loads the UX options named in the page address (?ux=map,missions,...) on top of a lab.
import { dock, el } from './core.js';

export const UX_OPTIONS = {
  map:      { title: 'Operating-point map', load: () => import('./map.js') },
  missions: { title: 'Missions',            load: () => import('./missions.js') },
  compare:  { title: 'Pin and compare',     load: () => import('./compare.js') },
  tour:     { title: 'Guided tour',         load: () => import('./tour.js') },
  palette:  { title: 'Command palette',     load: () => import('./palette.js') },
  listen:   { title: 'Listen',              load: () => import('./listen.js') },
};

function addStylesheet() {
  if (document.getElementById('ux-style')) return;
  const link = document.createElement('link');
  link.id = 'ux-style';
  link.rel = 'stylesheet';
  link.href = '../ux/ux.css';
  document.head.appendChild(link);
}

function addSwitcher(active) {
  const bar = el('nav', 'ux-switcher');
  bar.append(el('span', 'ux-switcher-label', 'UX preview'));
  for (const [name, option] of Object.entries(UX_OPTIONS)) {
    const on = active.includes(name);
    const next = on ? active.filter(n => n !== name) : [...active, name];
    const link = el('a', 'ux-switch' + (on ? ' on' : ''), option.title);
    link.dataset.option = name;
    link.href = next.length ? `?ux=${next.join(',')}` : '?';
    link.title = on ? 'Switch this option off' : 'Switch this option on as well';
    bar.appendChild(link);
  }
  const all = el('a', 'ux-switch gallery', 'All options ↗');
  all.href = '../ux/';
  bar.appendChild(all);
  dock().prepend(bar);
}

/** Attaches the named options to the lab; returns { name: instance }. */
export async function attachUX(lab, names) {
  addStylesheet();
  const wanted = names.includes('all') ? Object.keys(UX_OPTIONS) : names.filter(n => UX_OPTIONS[n]);
  document.body.classList.add('ux-on');
  addSwitcher(wanted);
  const attached = {};
  for (const name of wanted) {
    try {
      const module = await UX_OPTIONS[name].load();
      attached[name] = module.attach(lab);
    } catch (err) {
      console.error(`levisim: UX option "${name}" failed to start`, err);
    }
  }
  lab.ux = attached;
  window.dispatchEvent(new Event('resize'));
  return attached;
}
