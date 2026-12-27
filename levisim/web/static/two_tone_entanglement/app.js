/**
 * Application controller for the Two-Tone Entanglement Three.js Web Lab.
 */
import { DEFAULT_TWO_TONE_PARAMS, computeTwoToneStateJS } from './two_tone_physics.js';
import { TwoToneEntanglementScene } from './two_tone_scene.js';
import { initSharedLabChrome } from '../shared/lab_common.js';
import { PlotWorkspace } from '../shared/plot_workspace.js';
import { publishLab } from '../shared/lab_handle.js';

const PRESETS = {
  entangled_balanced: {
    label: 'Entangled (Γ×0.35, Balanced)',
    params: { ...DEFAULT_TWO_TONE_PARAMS, ratio: 0.45, gamma_scale: 0.35, coupling_scale: 1.0, balanced: true, beat_visibility: 0.0 },
  },
  deplano2025: {
    label: 'Deplano 2025 (Separable)',
    params: { ...DEFAULT_TWO_TONE_PARAMS, ratio: 0.35, gamma_scale: 1.0, coupling_scale: 1.0, balanced: false, beat_visibility: 0.0 },
  },
  strong_coop: {
    label: 'Strong Entanglement (Γ×0.15)',
    params: { ...DEFAULT_TWO_TONE_PARAMS, ratio: 0.58, gamma_scale: 0.15, coupling_scale: 1.2, balanced: true, beat_visibility: 0.0 },
  },
  beat_destroyed: {
    label: 'Intensity Beat (v=0.4)',
    params: { ...DEFAULT_TWO_TONE_PARAMS, ratio: 0.45, gamma_scale: 0.35, coupling_scale: 1.0, balanced: true, beat_visibility: 0.4 },
  },
  parametric_unstable: {
    label: 'Parametric Instability (G_+/G_−>1)',
    params: { ...DEFAULT_TWO_TONE_PARAMS, ratio: 1.04, gamma_scale: 0.35, coupling_scale: 1.0, balanced: true, beat_visibility: 0.0 },
  },
};

// Every plot the monitor can show; the user arranges any of them into tabs (plot_workspace.js)
const PLOT_CATALOG = [
  { id: 'en', label: 'Logarithmic negativity E_N against G_+/G_−', short: 'E_N' },
  { id: 'ppt', label: 'PPT symplectic eigenvalue ν̃− against G_+/G_−', short: 'PPT ν̃−' },
];
const DEFAULT_TABS = [{ panels: ['en', 'ppt'] }, { panels: ['en'] }, { panels: ['ppt'] }];

const state = {
  params: { ...PRESETS.entangled_balanced.params },
  backendAvailable: false,
  activePreset: 'entangled_balanced',
};

let sceneApp = null;
let workspace = null;
let pendingPythonTimer = null;
let fetchSeq = 0;
let fetchAbort = null;

function clamp(v, lo, hi) { return Math.max(lo, Math.min(hi, v)); }

function buildPanels(res) {
  const tel = res.telemetry;
  const sw = res.sweep;
  const p = state.params;
  const refs = [{ x: p.ratio, label: `G_+/G_− = ${p.ratio.toFixed(2)}` }];
  // the sweep has no value where its model has no steady state
  const unstableFrom = sw.ratios.find((_, i) => sw.nu_rwa[i] === null) ?? 1.0;
  const extraX = p.ratio > 0.94 || unstableFrom < 1.0
    ? { xMax: Math.max(1.05, p.ratio + 0.04), shadeX: { from: unstableFrom, label: unstableFrom < 1.0 ? 'unstable (beat)' : 'G_+/G_− ≥ 1: unstable' } }
    : {};
  const exactPoint = (value) => ({ xs: [p.ratio], ys: [value], label: 'exact, at this ratio', colorIndex: 4, dots: true, markerSize: 7 });
  return {
    en: {
      title: `LOGARITHMIC NEGATIVITY E_N(G_+/G_−) · quantum cooperativity C = ${tel.cooperativity.toFixed(2)}`,
      xLabel: 'Blue / red drive ratio G_+ / G_−',
      yLabel: 'E_N (nats)',
      logY: false,
      yMin: 0,
      yMax: 0.4,
      xs: sw.ratios,
      refs,
      ...extraX,
      series: [
        { ys: sw.E_N_rwa, label: 'rotating-wave model', colorIndex: 2, fill: true },
        { ys: sw.E_N_analytic, label: 'ideal reservoir', colorIndex: 0, dashed: true },
        ...(tel.stable_floquet ? [exactPoint(tel.en_floquet)] : []),
      ],
    },
    ppt: {
      title: 'PPT SYMPLECTIC EIGENVALUE ν̃− (entangled if and only if ν̃− < 1)',
      xLabel: 'Blue / red drive ratio G_+ / G_−',
      yLabel: 'ν̃− (vacuum = 1)',
      logY: false,
      yMin: 0.0,
      yMax: 2.2,
      xs: sw.ratios,
      refs,
      ...extraX,
      floorValue: 1.0,
      series: [
        { ys: sw.nu_rwa, label: 'rotating-wave model', colorIndex: 1 },
        { ys: sw.nu_analytic, label: 'ideal reservoir', colorIndex: 3, dashed: true },
        ...(tel.stable_floquet ? [exactPoint(tel.nu_tilde_floquet)] : []),
      ],
    },
  };
}

function buildBase(res) {
  const tel = res.telemetry;
  const p = state.params;
  const stable = tel.stable_floquet;
  const entangled = tel.is_entangled_floquet;
  const statusTxt = !stable
    ? 'PARAMETRIC UNSTABLE'
    : (entangled
      ? (res.engine === 'python-levisim' ? `ENTANGLED (E_N=${tel.en_floquet.toFixed(2)}) · PY` : `ENTANGLED (E_N=${tel.en_floquet.toFixed(2)})`)
      : 'SEPARABLE (E_N = 0)');
  const nuStr = stable ? tel.nu_tilde_floquet.toFixed(3) : '∞';
  const nxStr = stable ? tel.nx_floquet.toFixed(2) : '∞';
  const nyStr = stable ? tel.ny_floquet.toFixed(2) : '∞';
  const duanStr = stable ? tel.duan_ratio_floquet.toFixed(2) : '∞';
  return {
    title: 'LEVISIM · TWO-TONE COHERENT-SCATTERING ENTANGLEMENT',
    spectrogramResetKey: `${p.balanced ? 1 : 0}`,
    statusText: statusTxt,
    statusColor: !stable ? '#ef4444' : (entangled ? '#c084fc' : '#fb923c'),
    footer:
      `E_N=${tel.en_floquet.toFixed(3)}  ν̃−=${nuStr}  |  ` +
      `n_x=${nxStr}  n_y=${nyStr}  C=${tel.cooperativity.toFixed(2)}  Duan=${duanStr}`,
  };
}

function renderMonitor(res, opts = {}) {
  workspace.render(buildBase(res), buildPanels(res), opts);
}

function updateTelemetryDOM(tel) {
  const stable = tel.stable_floquet;
  const entangled = tel.is_entangled_floquet;
  const st = document.getElementById('ro-stable');
  st.textContent = !stable ? 'UNSTABLE' : (entangled ? 'ENTANGLED' : 'SEPARABLE');
  st.className = 'readout-v ' + (!stable ? 'bad' : (entangled ? 'good' : ''));
  st.style.color = !stable ? '' : (entangled ? '#c084fc' : '#fb923c');

  const pill = document.getElementById('stability-pill');
  if (pill) {
    pill.textContent = !stable ? 'Parametric Instability' : (entangled ? `Entangled · E_N = ${tel.en_floquet.toFixed(3)}` : 'Separable (E_N = 0)');
    pill.className = 'pill-btn ' + (!stable ? 'warn' : 'active');
  }
  document.getElementById('ro-en').textContent = tel.en_floquet.toFixed(4);
  document.getElementById('ro-nu').textContent = stable ? tel.nu_tilde_floquet.toFixed(4) : '∞';
  document.getElementById('ro-coop').textContent = `${tel.cooperativity.toFixed(2)} (ideal: > ${tel.threshold_C.toFixed(1)})`;
  document.getElementById('ro-nxy').textContent = stable ? `${tel.nx_floquet.toFixed(2)} / ${tel.ny_floquet.toFixed(2)}` : '∞';
  document.getElementById('ro-purity').textContent = stable ? tel.purity_floquet.toFixed(3) : '0';
  document.getElementById('ro-duan').textContent = stable ? `${tel.duan_ratio_floquet.toFixed(3)}${tel.duan_ratio_floquet < 1 ? ' ✓' : ''}` : '∞';
  document.getElementById('ro-rwa').textContent = tel.stable
    ? `${tel.E_N.toFixed(4)}${tel.rwa_valid ? '' : ' (not reliable here)'}`
    : 'no steady state';
}

function syncSlidersFromState() {
  const p = state.params;
  const set = (id, val, lbl, txt) => {
    const el = document.getElementById(id); if (el) el.value = val;
    const l = document.getElementById(lbl); if (l) l.textContent = txt;
  };
  set('sl-ratio', p.ratio, 'val-ratio', p.ratio.toFixed(2));
  set('sl-gscale', p.gamma_scale, 'val-gscale', `${p.gamma_scale.toFixed(2)}×`);
  set('sl-cscale', p.coupling_scale, 'val-cscale', `${p.coupling_scale.toFixed(2)}×`);
  set('sl-beat', p.beat_visibility, 'val-beat', p.beat_visibility.toFixed(2));
  set('sl-kappa', p.kappa_kHz, 'val-kappa', `${p.kappa_kHz.toFixed(0)} kHz`);
  document.getElementById('chk-balanced').checked = Boolean(p.balanced);
  document.getElementById('chk-fixedp').checked = Boolean(p.fixed_total_power);
}

function recomputeAndRender() {
  const res = computeTwoToneStateJS(state.params);
  sceneApp.syncVisuals(state.params, res.telemetry);
  renderMonitor(res);
  updateTelemetryDOM(res.telemetry);

  clearTimeout(pendingPythonTimer);
  if (fetchAbort) { fetchAbort.abort(); fetchAbort = null; }
  const mySeq = ++fetchSeq;
  if (state.backendAvailable) {
    pendingPythonTimer = setTimeout(async () => {
      const controller = new AbortController();
      fetchAbort = controller;
      try {
        const resp = await fetch('/api/two_tone/state', {
          method: 'POST', headers: { 'Content-Type': 'application/json' },
          body: JSON.stringify(state.params),
          signal: controller.signal,
        });
        if (!resp.ok || mySeq !== fetchSeq) return;
        const py = await resp.json();
        if (mySeq !== fetchSeq) return;
        renderMonitor(py, { skipSpectrogramPush: true });
        updateTelemetryDOM(py.telemetry);
      } catch (_) {}
    }, 95);
  }
}

async function detectPythonBackend() {
  const badge = document.getElementById('engine-badge');
  try {
    const res = await fetch('/api/health');
    if (res.ok) {
      const info = await res.json();
      if (info.ok && Array.isArray(info.labs) && info.labs.includes('two_tone_entanglement')) {
        state.backendAvailable = true;
        badge.textContent = 'Physics: Python levisim + browser';
        badge.classList.add('python');
        recomputeAndRender();
      }
    }
  } catch (_) {}
}

function initUI() {
  let sharedChrome = null;
  sceneApp = new TwoToneEntanglementScene(document.getElementById('viewport'), document.getElementById('diegetic-tooltip'), {
    onDeltaParam: (key, delta) => {
      if (key === 'ratio') state.params.ratio = clamp(state.params.ratio + delta, 0.02, 1.15);
      syncSlidersFromState();
      recomputeAndRender();
    },
    onOpenSchematic: () => sharedChrome && sharedChrome.openSchematic(true),
  });
  sharedChrome = initSharedLabChrome(sceneApp);
  workspace = new PlotWorkspace({
    labKey: 'two_tone_entanglement',
    monitor: sceneApp.monitor,
    catalog: PLOT_CATALOG,
    defaultTabs: DEFAULT_TABS,
  });

  const bind = (id, fn) => {
    document.getElementById(id).addEventListener('input', (ev) => {
      fn(parseFloat(ev.target.value));
      syncSlidersFromState();
      recomputeAndRender();
    });
  };
  bind('sl-ratio', v => { state.params.ratio = v; });
  bind('sl-gscale', v => { state.params.gamma_scale = v; });
  bind('sl-cscale', v => { state.params.coupling_scale = v; });
  bind('sl-beat', v => { state.params.beat_visibility = v; });
  bind('sl-kappa', v => { state.params.kappa_kHz = v; });

  document.getElementById('chk-balanced').addEventListener('change', (ev) => {
    state.params.balanced = ev.target.checked;
    recomputeAndRender();
  });
  document.getElementById('chk-fixedp').addEventListener('change', (ev) => {
    state.params.fixed_total_power = ev.target.checked;
    recomputeAndRender();
  });

  const presetBox = document.getElementById('preset-grid');
  Object.entries(PRESETS).forEach(([key, preset]) => {
    const btn = document.createElement('button');
    btn.className = 'preset-btn' + (key === state.activePreset ? ' active' : '');
    btn.dataset.preset = key;
    btn.textContent = preset.label;
    btn.addEventListener('click', () => {
      state.activePreset = key;
      state.params = { ...preset.params };
      presetBox.querySelectorAll('.preset-btn').forEach(b => b.classList.remove('active'));
      btn.classList.add('active');
      syncSlidersFromState();
      recomputeAndRender();
    });
    presetBox.appendChild(btn);
  });

  document.querySelectorAll('[data-cam]').forEach(btn => {
    btn.addEventListener('click', () => {
      document.querySelectorAll('[data-cam]').forEach(b => b.classList.remove('active'));
      btn.classList.add('active');
      sceneApp.flyToBookmark(btn.dataset.cam);
    });
  });

  document.getElementById('sel-chamber').addEventListener('change', (ev) => sceneApp.setChamberMode(ev.target.value));
  document.getElementById('sel-theme').addEventListener('change', (ev) => sceneApp.monitor.setTheme(ev.target.value));

  const btnMonPower = document.getElementById('btn-mon-power');
  btnMonPower.addEventListener('click', () => {
    const next = !sceneApp.monitor.powerOn;
    sceneApp.monitor.setPower(next);
    btnMonPower.classList.toggle('active', next);
    btnMonPower.textContent = next ? 'Monitor: ON' : 'Monitor: OFF';
  });

  const drawer = document.getElementById('drawer');
  const btnDrawer = document.getElementById('btn-drawer');
  btnDrawer.addEventListener('click', () => {
    const collapsed = drawer.classList.toggle('collapsed');
    btnDrawer.classList.toggle('active', !collapsed);
  });

  window.__LEVISIM_TWO_TONE__ = { state, workspace, sceneApp, recomputeAndRender };
  publishLab({
    key: 'two_tone_entanglement', state, workspace, sceneApp, recomputeAndRender, syncSlidersFromState,
    compute: computeTwoToneStateJS,
  });
  syncSlidersFromState();
  recomputeAndRender();
  detectPythonBackend();
}

initUI();
