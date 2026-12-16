// Rebuilds the paper chips on the lab cards, the Papers section and the Research groups section of
// the landing page (levisim/web/static/index.html) from shared/references.js, so that the static page
// and the labs cite the same papers. Run from the repository root:  node scripts/build_landing_papers.mjs
import { readFileSync, writeFileSync } from 'node:fs';
import { fileURLToPath, pathToFileURL } from 'node:url';
import path from 'node:path';

const root = path.resolve(path.dirname(fileURLToPath(import.meta.url)), '..');
const stat = path.join(root, 'levisim/web/static');
const refs = await import(pathToFileURL(path.join(stat, 'shared/references.js')));
const { richHTML } = await import(pathToFileURL(path.join(stat, 'shared/rich_text.js')));
const { KINDS, REFERENCES, GROUPS, byYear, coreReferencesFor, notebooksFor, paperYear, referencesFor, doiUrl } = refs;

const LABS = [
  ['free_space_tweezer', 'Free-space optical tweezer'],
  ['coherent_scattering_cavity', 'Coherent-scattering cavity'],
  ['paul_trap', 'Quadrupole Paul trap'],
  ['magnetic_trap', 'Magneto-gravitational trap'],
  ['two_tone_entanglement', 'Two-tone entanglement cavity'],
  ['dark_focus_tweezer', 'Dark focus tweezer'],
];
const labName = Object.fromEntries(LABS);
const esc = (s) => String(s).replace(/&/g, '&amp;').replace(/</g, '&lt;').replace(/>/g, '&gt;').replace(/"/g, '&quot;');
const kindName = (k) => ({ experiment: 'Experiment', proposal: 'Proposal', foundation: 'Foundation' }[k]);
const anchor = (key) => `ref-${String(key).toLowerCase().normalize('NFD').replace(/[\u0300-\u036f]/g, '').replace(/[^a-z0-9]+/g, '-').replace(/^-|-$/g, '')}`;

function chip(r) {
  return `<a class="paper kind-${r.kind}" href="${doiUrl(r.doi)}" title="${kindName(r.kind)}: ${esc(r.title)}" target="_blank" rel="noopener">${esc(r.key)}</a>`;
}

function cardPapers(lab) {
  const core = coreReferencesFor(lab);
  const more = referencesFor(lab).length - core.length;
  const tail = more > 0 ? `<a class="paper paper-more" href="#papers" title="All the papers behind this lab, and the groups doing this physics">+${more} more</a>` : '';
  return `<div class="papers" aria-label="Papers">${core.map(chip).join('')}${tail}</div>`;
}

function entry(r, newYear) {
  const labs = r.labs.map(l => `<a class="lab-chip" href="./${l}/">${esc(labName[l])}</a>`).join('');
  const nbs = notebooksFor(r).map(nb => {
    const primary = `<a class="nb-chip" href="${nb.docsUrl || nb.githubUrl}" title="Open rendered Jupyter notebook" target="_blank" rel="noopener">${esc(nb.label)} ↗</a>`;
    const gh = nb.docsUrl ? `<a class="nb-gh" href="${nb.githubUrl}" title="View notebook source on GitHub" target="_blank" rel="noopener">GitHub</a>` : '';
    return primary + gh;
  }).join('');
  const text = r.abstract
    ? `<summary>Abstract</summary><p>${esc(r.abstract)}</p><p class="lic">Abstract from the published paper, <a href="${r.licence.url}" target="_blank" rel="noopener">${esc(r.licence.name)}</a>.</p>`
    : `<summary>Summary</summary><p>${esc(r.summary)}</p><p class="lic">A short summary written for levisim; the abstract is on the publisher’s page.</p>`;
  const y = paperYear(r);
  return `        <li id="${anchor(r.key)}" data-year="${y}"${newYear ? ' class="new-year"' : ''}>${newYear ? `<span class="tl-year" aria-hidden="true">${y}</span>` : ''}
          <span class="key">${esc(r.key)}${r.inst ? ` <i class="inst" title="${esc(r.inst)}: the first author’s institution">${esc(r.inst)}</i>` : ''}</span>
          <span class="cite">${esc(r.authors)}, “${esc(r.title)}”, <i>${esc(r.journal)}</i>.
          <a href="${doiUrl(r.doi)}" target="_blank" rel="noopener">${doiUrl(r.doi)}</a></span>
          <span class="labs">${labs}${nbs}</span>
          <details class="more">${text}<p class="use"><b>In the labs:</b> ${richHTML(r.use)}</p></details>
        </li>
`;
}

function groupsSection() {
  return `    <section class="refs groups" id="groups" aria-labelledby="groups-title">
      <h2 id="groups-title">Research groups</h2>
      <p class="note">The labs doing this physics today, in Europe and America: their own pages, with their people, papers and news.</p>
      <ul class="grouplist">
${GROUPS.map(g => `        <li><a href="${esc(g.url)}" target="_blank" rel="noopener">${esc(g.name)}</a>${g.inst ? ` <i class="inst" title="${esc(g.inst)}: where the group is based">${esc(g.inst)}</i>` : ''} <span class="place">${esc(g.place)}</span><span class="focus">${esc(g.focus)}</span><span class="labs">${g.labs.map(l => `<a class="lab-chip" href="./${l}/">${esc(labName[l])}</a>`).join('')}</span></li>
`).join('')}      </ul>
    </section>

`;
}

function papersSection() {
  const note = KINDS.map(k => `<span class="paper-kind kind-${k.id}">${k.name}</span> ${k.blurb}.`).join(' ');
  let html = `    <section class="refs" id="papers" aria-labelledby="papers-title">
      <h2 id="papers-title">Papers</h2>
      <p class="note">${note} Click a kind to fold its papers away; each kind runs as a timeline, newest first.</p>
`;
  // each kind folds away under its chip (a <details>), its papers a timeline, newest first
  for (const k of KINDS) {
    const list = byYear(REFERENCES.filter(r => r.kind === k.id));
    if (!list.length) continue;
    const ys = list.map(paperYear);
    html += `      <details class="ref-group kind-${k.id}" open>
      <summary class="ref-kind"><span class="paper-kind kind-${k.id}">${k.name}</span> <span class="ref-count">${list.length} papers · ${Math.max(...ys)}–${Math.min(...ys)}</span></summary>
      <ol class="reflist timeline kind-${k.id}">
${list.map((r, i) => entry(r, i === 0 || paperYear(list[i - 1]) !== paperYear(r))).join('')}      </ol>
      </details>
`;
  }
  html += `    </section>
`;
  return html;
}

const file = path.join(stat, 'index.html');
let page = readFileSync(file, 'utf8');
for (const [lab] of LABS) {
  const re = new RegExp(`(href="\\./${lab}/"[\\s\\S]*?)<div class="papers" aria-label="Papers">[\\s\\S]*?</div>`);
  if (!re.test(page)) throw new Error(`no card for ${lab}`);
  page = page.replace(re, (m, head) => head + cardPapers(lab));
}
const starts = [page.indexOf('    <section class="refs groups" id="groups"'), page.indexOf('    <section class="refs" id="papers"')].filter(i => i >= 0);
const start = starts.length ? Math.min(...starts) : -1;
const endMark = page.indexOf('\n    <footer>');
if (start < 0 || endMark < 0) throw new Error('no Papers section');
page = page.slice(0, start) + groupsSection() + papersSection() + page.slice(endMark);
writeFileSync(file, page);
console.log(`${REFERENCES.length} papers, ${GROUPS.length} groups`);
