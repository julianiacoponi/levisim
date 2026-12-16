// UX option "tour": a short guided walk through the lab. Each step sets the lab up (preset,
// controls, plots, camera) and says what to look at; the numbers in the text are live.
import { TOURS } from './content.js';
import { clickPreset, dockPanel, el, flyTo, onUpdate, setControl, telemetry } from './core.js';

export function attach(lab) {
  const steps = TOURS[lab.key] || [];
  const { root, body } = dockPanel({ id: 'tour', title: 'Guided tour', tag: '← → to step' });
  const tag = root.querySelector('.ux-panel-tag');
  const state = { index: -1 };

  const stepLabel = el('div', 'ux-tour-step');
  const title = el('div', 'ux-tour-title');
  const text = el('div', 'ux-tour-text');
  const tryIt = el('div', 'ux-tour-try');
  const nav = el('div', 'ux-tour-nav');
  const prev = el('button', 'ux-btn', '← Back');
  const next = el('button', 'ux-btn primary', 'Start');
  const dots = el('div', 'ux-tour-dots');
  prev.type = 'button';
  next.type = 'button';
  nav.append(prev, dots, next);
  body.append(stepLabel, title, text, tryIt, nav);

  const render = () => {
    const step = steps[state.index];
    dots.textContent = '';
    steps.forEach((_, i) => {
      const dot = el('button', 'ux-tour-dot' + (i === state.index ? ' on' : ''));
      dot.type = 'button';
      dot.title = steps[i].title;
      dot.addEventListener('click', () => go(i));
      dots.appendChild(dot);
    });
    prev.disabled = state.index <= 0;
    if (!step) {
      stepLabel.textContent = `${steps.length} steps`;
      title.textContent = 'A walk through this lab';
      text.textContent = 'Each step loads a setting, brings the relevant plots to the monitor, and says what to look at. You can change anything on the way; the numbers in the text follow.';
      tryIt.style.display = 'none';
      next.textContent = 'Start';
      return;
    }
    stepLabel.textContent = `Step ${state.index + 1} of ${steps.length}`;
    title.textContent = step.title;
    text.textContent = step.text(telemetry(lab), lab.state.params);
    tryIt.style.display = step.tryIt ? '' : 'none';
    tryIt.textContent = step.tryIt || '';
    next.textContent = state.index === steps.length - 1 ? 'Start again' : 'Next →';
    tag.textContent = '← → to step';
  };

  function go(index) {
    const target = ((index % steps.length) + steps.length) % steps.length;
    const step = steps[target];
    state.index = target;
    if (step.preset) clickPreset(step.preset);
    for (const [id, value] of step.set || []) setControl(id, value);
    if (step.plots && lab.workspace.focusPanels) lab.workspace.focusPanels(step.plots);
    if (step.cam) flyTo(step.cam);
    render();
  }

  prev.addEventListener('click', () => { if (state.index > 0) go(state.index - 1); });
  next.addEventListener('click', () => go(state.index + 1));
  document.addEventListener('keydown', (ev) => {
    const t = ev.target;
    if (t && (t.tagName === 'INPUT' || t.tagName === 'SELECT' || t.tagName === 'TEXTAREA' || t.isContentEditable)) return;
    if (ev.metaKey || ev.ctrlKey || ev.altKey) return;
    // the arrow keys belong to the tour only while its panel is in view
    if (root.classList.contains('ux-off') || root.closest('.ux-dock.minimised')) return;
    if (ev.key === 'ArrowRight') go(state.index + 1);
    else if (ev.key === 'ArrowLeft' && state.index > 0) go(state.index - 1);
  });

  onUpdate(lab, render);
  render();
  return { steps, state, go, render, text };
}
