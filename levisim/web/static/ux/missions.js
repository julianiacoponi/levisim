// UX option "missions": goals to reach with the lab's own controls, checked live on its telemetry.
import { MISSIONS } from './content.js';
import { clickPreset, controlRange, dockPanel, el, onUpdate, setControl, telemetry } from './core.js';

const STORE_KEY = 'levisim_ux_missions_v1';
// a lab's missions are bronze, silver and gold, in order (shared/trophy_podium.js: MEDALS)
export const MEDAL_NAMES = ['Bronze', 'Silver', 'Gold'];
const medalName = (i) => MEDAL_NAMES[Math.min(MEDAL_NAMES.length - 1, i)];
// each mission's title, for the plaque of its trophy on the podium above the whiteboard
const TITLES_KEY = 'levisim_ux_mission_titles_v1';

function loadDone() {
  try { return JSON.parse(window.localStorage.getItem(STORE_KEY)) || {}; } catch (_) { return {}; }
}

export function attach(lab) {
  const missions = MISSIONS[lab.key] || [];
  const { root, body } = dockPanel({ id: 'missions', title: 'Missions', tag: '' });
  const tag = root.querySelector('.ux-panel-tag');
  const store = loadDone();
  const done = new Set(store[lab.key] || []);
  const run = { index: -1, startValue: NaN, reached: false, hintShown: false, timer: null, confirming: false };

  const list = el('div', 'ux-mission-list');
  const detail = el('div');
  body.append(list, detail);

  // the titles of missions done on earlier visits, for their trophies' plaques
  try {
    const titles = JSON.parse(window.localStorage.getItem(TITLES_KEY)) || {};
    const mine = { ...(titles[lab.key] || {}) };
    for (const m of missions) if (done.has(m.id)) mine[m.id] = m.title;
    titles[lab.key] = mine;
    window.localStorage.setItem(TITLES_KEY, JSON.stringify(titles));
  } catch (_) { /* private mode */ }

  const saveDone = () => {
    store[lab.key] = [...done];
    try { window.localStorage.setItem(STORE_KEY, JSON.stringify(store)); } catch (_) { /* private mode */ }
  };

  const evaluate = (m) => {
    const tel = telemetry(lab);
    const params = lab.state.params;
    const value = m.metric(tel, params);
    const crossed = m.direction === 'below' ? value < m.target : value > m.target;
    const extra = m.also ? Boolean(m.also(tel, params)) : true;
    return { tel, value, crossed, extra, reached: crossed && extra };
  };

  const fraction = (m, value) => {
    const f = m.log ? (v) => Math.log10(Math.max(1e-300, v)) : (v) => v;
    const span = f(m.target) - f(run.startValue);
    if (!Number.isFinite(span) || span === 0) return 0;
    return Math.min(1, Math.max(0, (f(value) - f(run.startValue)) / span));
  };

  const medalTag = (i) => {
    const name = medalName(i);
    const tagEl = el('span', `ux-medal ux-medal-${name.toLowerCase()}`, name);
    tagEl.title = `${name} mission: its trophy is ${name.toLowerCase()}`;
    return tagEl;
  };

  const renderList = () => {
    list.textContent = '';
    missions.forEach((m, i) => {
      const btn = el('button', 'ux-mission' + (i === run.index ? ' active' : ''));
      btn.type = 'button';
      const title = el('div', 'ux-mission-title');
      title.append(el('span', 'ux-mission-tick', done.has(m.id) ? '✓' : ''), medalTag(i), el('span', '', m.title));
      btn.append(title);
      if (i === run.index) btn.append(el('div', 'ux-mission-brief', `${medalName(i)} mission. ${m.brief}`));
      btn.addEventListener('click', () => start(i));
      list.appendChild(btn);
    });
    tag.textContent = `${done.size} of ${missions.length} done`;
  };

  /** Forgets one mission done (its trophy leaves the podium), or every mission of the lab with no id. */
  const resetAll = (id = null) => {
    if (id) done.delete(id); else done.clear();
    saveDone();
    if (typeof window.dispatchEvent === 'function' && typeof CustomEvent === 'function') {
      window.dispatchEvent(new CustomEvent('levisim:missions-reset', { detail: { lab: lab.key } }));
    }
  };

  // the gauge and its text change with every update of the lab; the buttons are made once for each
  // state of the mission, so that they stay under the pointer and take a click
  const view = { gauge: null, fill: null, text: null, key: '' };
  const updateGauge = (state) => {
    const m = missions[run.index];
    if (!m || !view.fill) return;
    view.fill.className = 'ux-gauge-fill' + (run.reached ? ' done' : '');
    view.fill.style.width = `${Math.round(100 * (run.reached ? 1 : fraction(m, state.value)))}%`;
    const text = m.show(state.value, state.tel) + (m.also ? `   [${m.alsoText}: ${state.extra ? 'yes' : 'no'}]` : '');
    if (view.text.textContent !== text) view.text.textContent = text;
  };

  const renderDetail = (state = null) => {
    const m = missions[run.index];
    const key = `${run.index}|${run.reached}|${run.hintShown}|${run.confirming}`;
    if (m && view.key === key && view.fill) { updateGauge(state || evaluate(m)); return; }
    view.key = key;
    detail.textContent = '';
    if (!m) {
      view.fill = null;
      detail.append(el('p', 'ux-note', 'Pick a mission. Each one starts from a preset and is solved with the controls on the right. Bronze, silver and gold: each mission done puts a trophy on the podium above the whiteboard.'));
      return;
    }
    view.gauge = el('div', 'ux-gauge');
    view.fill = el('div', 'ux-gauge-fill');
    view.gauge.appendChild(view.fill);
    view.text = el('div', 'ux-gauge-text', '');
    const row = el('div', 'ux-row');
    row.style.marginTop = '8px';
    const restart = el('button', 'ux-btn', 'Restart');
    const hint = el('button', 'ux-btn', 'Hint');
    const show = el('button', 'ux-btn', 'Show me');
    for (const b of [restart, hint, show]) b.type = 'button';
    const won = done.has(m.id);
    restart.title = won ? `Start this mission again: its ${medalName(run.index).toLowerCase()} trophy is taken off the podium` : 'Start this mission again';
    // Restart starts this mission again; if it was done, it warns first that its trophy goes
    restart.addEventListener('click', () => {
      if (done.has(m.id)) { run.confirming = true; renderDetail(); }
      else start(run.index);
    });
    hint.addEventListener('click', () => { run.hintShown = true; renderDetail(); });
    show.addEventListener('click', () => showSolution());
    row.append(restart, hint, show);
    detail.append(view.gauge, view.text, row);
    if (run.confirming) {
      const box = el('div', 'ux-confirm');
      box.setAttribute('role', 'alertdialog');
      box.append(el('div', 'ux-confirm-text', `Are you sure you want to reset this mission? Your ${medalName(run.index).toLowerCase()} trophy for it will be removed (the other missions keep theirs).`));
      const yes = el('button', 'ux-btn ux-btn-danger', 'Reset this mission');
      const no = el('button', 'ux-btn', 'Cancel');
      yes.type = 'button';
      no.type = 'button';
      yes.addEventListener('click', () => { run.confirming = false; resetAll(m.id); renderList(); start(run.index); });
      no.addEventListener('click', () => { run.confirming = false; renderDetail(); });
      const r2 = el('div', 'ux-row');
      r2.append(yes, no);
      box.append(r2);
      detail.append(box);
    }
    if (run.hintShown && !run.reached) detail.append(el('div', 'ux-hint', m.hint));
    if (run.reached) detail.append(el('div', 'ux-debrief', `${medalName(run.index)} trophy won. ${m.debrief}`));
    updateGauge(state || evaluate(m));
  };

  const check = () => {
    const m = missions[run.index];
    if (!m) return null;
    const state = evaluate(m);
    if (state.reached && !run.reached) {
      run.reached = true;
      done.add(m.id);
      saveDone();
      // a trophy for the podium above the whiteboard (shared/trophy_podium.js)
      try {
        const titles = JSON.parse(window.localStorage.getItem(TITLES_KEY)) || {};
        titles[lab.key] = { ...(titles[lab.key] || {}), [m.id]: m.title };
        window.localStorage.setItem(TITLES_KEY, JSON.stringify(titles));
      } catch (_) { /* private mode */ }
      if (typeof window.dispatchEvent === 'function' && typeof CustomEvent === 'function') {
        window.dispatchEvent(new CustomEvent('levisim:mission-done', { detail: { lab: lab.key, id: m.id, title: m.title } }));
      }
      renderList();
    }
    renderDetail(state);
    return state;
  };

  function start(index) {
    if (run.timer) { clearInterval(run.timer); run.timer = null; }
    const m = missions[index];
    run.index = index;
    run.reached = false;
    run.hintShown = false;
    run.confirming = false;
    view.key = '';
    if (m.start && m.start.preset) clickPreset(m.start.preset);
    for (const [id, value] of (m.start && m.start.set) || []) setControl(id, value);
    run.startValue = m.metric(telemetry(lab), lab.state.params);
    renderList();
    renderDetail();
  }

  /** Moves the controls to one solution, in small steps so that the way there can be watched. */
  function showSolution({ instant = false } = {}) {
    const m = missions[run.index];
    if (!m) return;
    if (run.timer) { clearInterval(run.timer); run.timer = null; }
    const moves = m.solution.map(([id, to]) => ({ id, from: controlRange(id).value, to }));
    if (instant) {
      for (const mv of moves) setControl(mv.id, mv.to);
      check();
      return;
    }
    const steps = 36;
    let k = 0;
    run.timer = setInterval(() => {
      k += 1;
      const u = k / steps;
      const ease = u * u * (3 - 2 * u);
      for (const mv of moves) setControl(mv.id, mv.from + ease * (mv.to - mv.from));
      if (k >= steps) { clearInterval(run.timer); run.timer = null; }
    }, 28);
  }

  onUpdate(lab, check);
  renderList();
  renderDetail();
  return { missions, run, done, start, check, showSolution, evaluate, resetAll };
}
