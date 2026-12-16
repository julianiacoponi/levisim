// The papers window: the papers a lab is built on, in groups by kind (experiments, proposals,
// foundations), each with its authors, journal, DOI link, what the lab takes from it, and its
// abstract (for papers under CC BY, with the licence) or a short summary of our own. It opens from
// the paper inbox in the room (which sends the 'levisim:open-papers' event), from the Papers section
// of the controls drawer, or from code: open(key) shows the window at one paper.
import { createFloatWindow, raiseWindow } from './float_window.js';
import { doiUrl, groupsFor, notebooksFor, paperYear, referencesByKind } from './references.js';
import { richHTML } from './rich_text.js';

export const OPEN_PAPERS_EVENT = 'levisim:open-papers';

function el(tag, className = '', text = '') {
  const node = document.createElement(tag);
  if (className) node.className = className;
  if (text) node.textContent = text;
  return node;
}

/** The id of a paper's entry in the page ("ref-pontin-2023"). */
export function paperAnchor(key) {
  return `ref-${String(key).toLowerCase().normalize('NFD').replace(/[\u0300-\u036f]/g, '').replace(/[^a-z0-9]+/g, '-').replace(/^-|-$/g, '')}`;
}

/** A coloured chip naming a kind of paper (the colours are those of the lab's colour zones). */
export function kindChip(kind, name) {
  const chip = el('span', `paper-kind kind-${kind}`, name);
  return chip;
}

/**
 * Appends `papers` (in the order of a timeline) to `list` as a timeline: each item from
 * makeItem(paper), with the year marked on the line where a new year begins.
 */
export function appendTimeline(list, papers, makeItem) {
  list.classList.add('paper-timeline');
  let year = null;
  for (const p of papers) {
    const y = paperYear(p);
    const item = makeItem(p);
    item.classList.add('tl-item');
    item.dataset.year = String(y);
    if (y !== year) {
      item.classList.add('tl-new-year');
      const mark = el('span', 'tl-year', String(y));
      mark.setAttribute('aria-hidden', 'true');
      item.prepend(mark);
      year = y;
    }
    list.append(item);
  }
  return list;
}

/**
 * Makes `section` fold away under its heading `head`: a click on the heading (or Enter or Space on
 * it) hides or shows the rest of the section, and the heading says how many papers and years it holds.
 */
export function makeCollapsible(section, head, papers = null) {
  head.classList.add('papers-fold-head');
  head.setAttribute('role', 'button');
  head.tabIndex = 0;
  if (papers && papers.length) {
    const ys = papers.map(paperYear).filter(Boolean);
    const span = ys.length ? (Math.min(...ys) === Math.max(...ys) ? `${ys[0]}` : `${Math.max(...ys)}–${Math.min(...ys)}`) : '';
    head.append(el('span', 'papers-fold-count', `${papers.length} · ${span}`));
  }
  head.append(el('span', 'papers-fold-caret', '▾'));
  const sync = () => head.setAttribute('aria-expanded', String(!section.classList.contains('collapsed')));
  const toggle = (ev) => {
    if (ev && ev.target && ev.target.closest && ev.target.closest('a')) return;
    section.classList.toggle('collapsed');
    sync();
  };
  head.addEventListener('click', toggle);
  head.addEventListener('keydown', (ev) => { if (ev.key === 'Enter' || ev.key === ' ') { ev.preventDefault(); toggle(ev); } });
  sync();
  return section;
}

/** A small outlined tag with an institution's short name (as on levisim.ga's preset buttons). */
export function instTag(inst, what = 'institution') {
  if (!inst) return document.createTextNode('');
  const t = el('span', 'inst-tag', inst);
  t.title = `${inst}: ${what}`;
  return t;
}

/** One paper as an <article>: reference, use in the lab, abstract or summary (folded). */
export function paperEntry(paper, kindName) {
  const item = el('article', `paper-card kind-${paper.kind}`);
  item.id = `pw-${paperAnchor(paper.key)}`;
  item.dataset.key = paper.key;
  const head = el('div', 'paper-card-head');
  head.append(el('span', 'paper-key', paper.key), instTag(paper.inst, 'the first author’s institution'), kindChip(paper.kind, kindName));
  const title = el('div', 'paper-title', paper.title);
  const who = el('div', 'paper-where', `${paper.authors}, ${paper.journal}`);
  const nbs = notebooksFor(paper);
  item.dataset.hasNotebook = nbs.length ? '1' : '0';
  const actions = el('div', 'paper-actions');
  const link = el('a', 'paper-doi', `doi:${paper.doi}`);
  link.href = doiUrl(paper.doi);
  link.target = '_blank';
  link.rel = 'noopener';
  actions.append(link);
  for (const nb of nbs) {
    const nbLink = el('a', 'paper-nb-link', nb.label);
    nbLink.href = nb.docsUrl || nb.githubUrl;
    nbLink.target = '_blank';
    nbLink.rel = 'noopener';
    nbLink.title = 'Open rendered Jupyter notebook';
    actions.append(nbLink);
    if (nb.docsUrl) {
      const ghLink = el('a', 'paper-nb-gh', 'GitHub');
      ghLink.href = nb.githubUrl;
      ghLink.target = '_blank';
      ghLink.rel = 'noopener';
      ghLink.title = 'View notebook source on GitHub';
      actions.append(ghLink);
    }
  }
  const use = el('div', 'paper-use');
  use.innerHTML = `<strong>In the labs:</strong> ${richHTML(paper.use || '')}`;
  const more = el('details', 'paper-more');
  const summary = el('summary', '', paper.abstract ? 'Abstract' : 'Summary');
  const text = el('p', 'paper-text', paper.abstract || paper.summary || '');
  more.append(summary, text);
  if (paper.abstract && paper.licence) {
    const lic = el('p', 'paper-licence');
    lic.append('Abstract from the published paper, ');
    const a = el('a', '', paper.licence.name);
    a.href = paper.licence.url;
    a.target = '_blank';
    a.rel = 'noopener';
    lic.append(a, '.');
    more.append(lic);
  }
  item.append(head, title, who, actions, use, more);
  return item;
}

/** The research groups behind a lab's papers, each linking to the group's own page. */
export function groupsSection(groups) {
  const section = el('section', 'papers-group papers-groups');
  section.id = 'pw-groups';
  const h = el('h3', 'papers-group-title');
  h.append(el('span', 'paper-kind kind-group', 'Groups'), el('span', 'papers-group-blurb', 'the labs doing this physics today'));
  section.append(h);
  const list = el('ul', 'group-list');
  for (const g of groups) {
    const li = el('li', 'group-item');
    const a = el('a', 'group-link', g.name);
    a.href = g.url;
    a.target = '_blank';
    a.rel = 'noopener';
    li.append(a, instTag(g.inst, 'where the group is based'), el('span', 'group-place', ` · ${g.place}`), el('div', 'group-focus', g.focus));
    list.append(li);
  }
  section.append(list);
  makeCollapsible(section, h);
  return section;
}

/**
 * Builds the papers window of `lab` (closed at first) and listens for the open event; returns
 * { open(key?), win }.
 */
export function installPapersWindow(lab) {
  const groups = referencesByKind(lab);
  if (!groups.length) return null;
  // a "Papers" button in the toolbar, beside Plots and Controls, opens and closes the window
  let toolbarBtn = null;
  const win = createFloatWindow({
    id: 'papers-window',
    title: 'Papers',
    className: 'float-papers',
    rect: { top: 96, left: Math.max(8, Math.round(window.innerWidth / 2 - 230)), width: 460, height: Math.min(620, window.innerHeight - 140) },
    storageKey: `levisim_window_papers_${lab}`,
    openByDefault: false,
    onToggle: (isOpen) => { if (toolbarBtn) toolbarBtn.classList.toggle('active', isOpen); },
  });
  const drawerBtn = document.getElementById('btn-drawer');
  if (drawerBtn && drawerBtn.parentNode && !document.getElementById('btn-papers')) {
    toolbarBtn = el('button', 'pill-btn papers-btn', 'Papers');
    toolbarBtn.id = 'btn-papers';
    toolbarBtn.type = 'button';
    toolbarBtn.title = 'The papers this lab is built on: abstracts, summaries and DOI links';
    toolbarBtn.classList.toggle('active', win.isOpen());
    toolbarBtn.addEventListener('click', () => win.toggle());
    drawerBtn.parentNode.insertBefore(toolbarBtn, drawerBtn);
  }
  const intro = el('p', 'papers-intro', 'The papers this lab is built on. The groups doing this physics come first; open a paper for its abstract or a summary, and its DOI for the paper itself. Each tag is the institution of the group, or of the paper’s first author.');
  const legend = el('div', 'papers-legend');
  for (const g of groups) {
    const chip = kindChip(g.kind, g.name);
    chip.title = g.blurb;
    legend.append(chip);
  }
  const nbCount = groups.reduce((acc, g) => acc + g.papers.filter(p => notebooksFor(p).length > 0).length, 0);
  let nbFilterBtn = null;
  if (nbCount > 0) {
    nbFilterBtn = el('button', 'papers-nb-filter', `With notebook (${nbCount})`);
    nbFilterBtn.type = 'button';
    nbFilterBtn.title = 'Show only papers that have a Jupyter notebook';
    nbFilterBtn.setAttribute('aria-pressed', 'false');
    nbFilterBtn.addEventListener('click', () => {
      const active = win.body.classList.toggle('only-notebooks');
      nbFilterBtn.classList.toggle('active', active);
      nbFilterBtn.setAttribute('aria-pressed', String(active));
    });
    legend.append(nbFilterBtn);
  }
  win.body.append(intro, legend);
  // the research groups first, then the papers by kind
  const labGroups = groupsFor(lab);
  if (labGroups.length) win.body.append(groupsSection(labGroups));
  for (const g of groups) {
    const section = el('section', `papers-group kind-${g.kind}`);
    const h = el('h3', 'papers-group-title');
    h.append(kindChip(g.kind, g.name), el('span', 'papers-group-blurb', g.blurb));
    const list = el('div', 'papers-group-body');
    appendTimeline(list, g.papers, (paper) => paperEntry(paper, g.name));
    section.append(h, list);
    makeCollapsible(section, h, g.papers);
    win.body.append(section);
  }

  const open = (key = '') => {
    win.show();
    raiseWindow(win.root);
    if (!key) return;
    const item = win.body.querySelector(`[data-key="${CSS && CSS.escape ? CSS.escape(key) : key}"]`);
    if (!item) return;
    if (win.body.classList.contains('only-notebooks') && item.dataset.hasNotebook === '0') {
      win.body.classList.remove('only-notebooks');
      if (nbFilterBtn) {
        nbFilterBtn.classList.remove('active');
        nbFilterBtn.setAttribute('aria-pressed', 'false');
      }
    }
    const sec = item.closest && item.closest('.papers-group');
    if (sec && sec.classList.contains('collapsed')) { sec.classList.remove('collapsed'); const hd = sec.querySelector('.papers-fold-head'); if (hd) hd.setAttribute('aria-expanded', 'true'); }
    const more = item.querySelector('details');
    if (more) more.open = true;
    win.body.querySelectorAll('.paper-card.flash').forEach(n => n.classList.remove('flash'));
    item.classList.add('flash');
    if (item.scrollIntoView) item.scrollIntoView({ block: 'start', behavior: 'smooth' });
  };
  window.addEventListener(OPEN_PAPERS_EVENT, (ev) => open((ev && ev.detail && ev.detail.key) || ''));
  return { open, win };
}
