/**
 * Application controller for the Two-Tone Entanglement Three.js Web Lab.
 */
import { DEFAULT_TWO_TONE_PARAMS, computeTwoToneStateJS } from './two_tone_physics.js';
import { TwoToneEntanglementScene } from './two_tone_scene.js';
import { initSharedLabChrome } from '../shared/lab_common.js';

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
    label: 'Parametric Instability (G+/G−>1)',
    params: { ...DEFAULT_TWO_TONE_PARAMS, ratio: 1.04, gamma_scale: 0.35, coupling_scale: 1.0, balanced: true, beat_visibility: 0.0 },
  },
};

const state = {
  params: { ...PRESETS.entangled_balanced.params },
  monitorView: 'combined',
  backendAvailable: false,
  activePreset: 'entangled_balanced',
};

let sceneApp = null;
let pendingPythonTimer = null;

function clamp(v, lo, hi) { return Math.max(lo, Math.min(hi, v)); }

function buildMonitorPayload(res) {
  const tel = res.telemetry;
  const sw = res.sweep;
  const p = state.params;
  const refs = [{ x: Math.min(0.94, p.ratio), label: `G+/G−=${p.ratio.toFixed(2)}` }];
  const panels = [];

  if (state.monitorView === 'combined' || state.monitorView === 'en') {
    const maxE = Math.max(0.4, ...sw.E_N_rwa, ...sw.E_N_analytic) * 1.18;
    panels.push({
      title: `LOGARITHMIC NEGATIVITY E_N(G_+/G_−) · Quantum Cooperativity C = ${tel.cooperativity.toFixed(2)}`,
      xLabel: state.monitorView === 'en' ? 'Blue / Red Drive Ratio G_+ / G_−' : '',
      yLabel: 'E_N (nats)',
      logY: false,
      yMin: 0,
      yMax: maxE,
      xs: sw.ratios,
      refs,
      series: [
        { ys: sw.E_N_rwa, label: 'RWA Lyapunov E_N', colorIndex: 2, fill: true },
        { ys: sw.E_N_analytic, label: 'Analytic Ideal E_N', colorIndex: 0, dashed: true },
      ],
    });
  }

  if (state.monitorView === 'combined' || state.monitorView === 'ppt') {
    panels.push({
      title: 'PPT SYMPLECTIC EIGENVALUE ν̃_− (Entangled iff ν̃_− < 1)',
      xLabel: 'Blue / Red Drive Ratio G_+ / G_−',
      yLabel: 'ν̃_− (vac = 1)',
      logY: false,
      yMin: 0.0,
      yMax: 2.2,
      xs: sw.ratios,
      refs,
      floorValue: 1.0,
      series: [
        { ys: sw.nu_rwa, label: 'RWA ν̃_−', colorIndex: 1 },
        { ys: sw.nu_analytic, label: 'Analytic ν̃_−', colorIndex: 3, dashed: true },
      ],
    });
  }

  const statusTxt = !tel.stable
    ? 'PARAMETRIC UNSTABLE'
    : (tel.is_entangled
      ? (res.engine === 'python-levisim' ? `ENTANGLED (E_N=${tel.E_N.toFixed(2)}) · PY` : `ENTANGLED (E_N=${tel.E_N.toFixed(2)})`)
      : 'SEPARABLE (E_N = 0)');

  return {
    title: 'LEVISIM · TWO-TONE COHERENT-SCATTERING ENTANGLEMENT (RWA)',
    spectrogramResetKey: `${state.monitorView}|${p.balanced ? 1 : 0}`,
    statusText: statusTxt,
    statusColor: !tel.stable ? '#ef4444' : (tel.is_entangled ? '#10b981' : '#38bdf8'),
    footer:
      `E_N=${tel.E_N.toFixed(3)}  ν̃_−=${tel.nu_tilde.toFixed(3)}  |  ` +
      `n_x=${tel.nx.toFixed(2)}  n_y=${tel.ny.toFixed(2)}  C=${tel.cooperativity.toFixed(2)}  Duan=${tel.duan_ratio.toFixed(2)}`,
    panels,
  };
}

function updateTelemetryDOM(tel) {
  const st = document.getElementById('ro-stable');
  st.textContent = !tel.stable ? 'UNSTABLE' : (tel.is_entangled ? 'ENTANGLED' : 'SEPARABLE');
  st.className = 'readout-v ' + (!tel.stable ? 'bad' : (tel.is_entangled ? 'good' : ''));

  const pill = document.getElementById('stability-pill');
  if (pill) {
    pill.textContent = !tel.stable ? 'Parametric Instability' : (tel.is_entangled ? `Entangled · E_N = ${tel.E_N.toFixed(3)}` : 'Separable (E_N = 0)');
    pill.className = 'pill-btn ' + (!tel.stable ? 'warn' : 'active');
  }
  document.getElementById('ro-en').textContent = tel.E_N.toFixed(4);
  document.getElementById('ro-nu').textContent = tel.stable ? tel.nu_tilde.toFixed(4) : '∞';
  document.getElementById('ro-coop').textContent = `${tel.cooperativity.toFixed(2)} (thr ${tel.threshold_C.toFixed(1)})`;
  document.getElementById('ro-nxy').textContent = tel.stable ? `${tel.nx.toFixed(2)} / ${tel.ny.toFixed(2)}` : '∞';
  document.getElementById('ro-purity').textContent = tel.purity.toFixed(3);
  document.getElementById('ro-duan').textContent = tel.stable ? `${tel.duan_ratio.toFixed(3)}${tel.duan_ratio < 1 ? ' ✓' : ''}` : '∞';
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
  sceneApp.monitor.render(buildMonitorPayload(res));
  updateTelemetryDOM(res.telemetry);

  if (state.backendAvailable) {
    clearTimeout(pendingPythonTimer);
    pendingPythonTimer = setTimeout(async () => {
      try {
        const resp = await fetch('/api/two_tone/state', {
          method: 'POST', headers: { 'Content-Type': 'application/json' },
          body: JSON.stringify(state.params),
        });
        if (!resp.ok) return;
        const py = await resp.json();
        sceneApp.monitor.render(buildMonitorPayload(py), { skipSpectrogramPush: true });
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
        badge.textContent = 'Python levisim + 60 FPS JS';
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
  document.getElementById('sel-view').addEventListener('change', (ev) => { state.monitorView = ev.target.value; recomputeAndRender(); });

  const btnMonPower = document.getElementById('btn-mon-power');
  btnMonPower.addEventListener('click', () => {
    const next = !sceneApp.monitor.powerOn;
    sceneApp.monitor.setPower(next);
    btnMonPower.classList.toggle('active', next);
    btnMonPower.textContent = next ? 'Monitor: ON' : 'Monitor: OFF';
  });

  const popout = document.getElementById('popout-overlay');
  const popoutCanvas = document.getElementById('popout-canvas');
  const btnPopout = document.getElementById('btn-popout');
  sceneApp.monitor.attachPopoutCanvas(popoutCanvas);
  const togglePopout = (force) => {
    const open = force !== undefined ? force : !popout.classList.contains('open');
    popout.classList.toggle('open', open);
    btnPopout.classList.toggle('active', open);
    if (open) recomputeAndRender();
  };
  btnPopout.addEventListener('click', () => togglePopout());
  document.getElementById('btn-popout-close').addEventListener('click', () => togglePopout(false));

  const drawer = document.getElementById('drawer');
  const btnDrawer = document.getElementById('btn-drawer');
  btnDrawer.addEventListener('click', () => {
    const collapsed = drawer.classList.toggle('collapsed');
    btnDrawer.classList.toggle('active', !collapsed);
  });

  window.__LEVISIM_TWO_TONE__ = { state, sceneApp, recomputeAndRender };
  syncSlidersFromState();
  recomputeAndRender();
  detectPythonBackend();
}

initUI();
