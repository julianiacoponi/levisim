/**
 * Application controller for the Diamagnetic Levitation Magnetic Trap Three.js Lab.
 */
import { DEFAULT_MAGNETIC_PARAMS, computeMagneticSpectraJS } from './magnetic_physics.js';
import { MagneticTrapScene } from './magnetic_scene.js';
import { initSharedLabChrome } from '../shared/lab_common.js';

const PRESETS = {
  graphite: {
    label: 'Pyrolytic Graphite',
    params: { ...DEFAULT_MAGNETIC_PARAMS, material: 'graphite', b_grad_T_m: 380, gap_mm: 1.0, radius_um: 5.0, gravity_g: 1.0 },
  },
  silica: {
    label: 'Fused Silica (High-Grad)',
    params: { ...DEFAULT_MAGNETIC_PARAMS, material: 'silica', b_grad_T_m: 1450, gap_mm: 0.6, radius_um: 3.0, gravity_g: 1.0 },
  },
  diamond: {
    label: 'Diamond Microsphere',
    params: { ...DEFAULT_MAGNETIC_PARAMS, material: 'diamond', b_grad_T_m: 1200, gap_mm: 0.8, radius_um: 4.0, gravity_g: 1.0 },
  },
  bismuth: {
    label: 'Bismuth (Eddy-Damped)',
    params: { ...DEFAULT_MAGNETIC_PARAMS, material: 'bismuth', b_grad_T_m: 800, gap_mm: 1.0, radius_um: 5.0, gravity_g: 1.0 },
  },
  drop_escape: {
    label: 'Gravity Drop (Unlevitated)',
    params: { ...DEFAULT_MAGNETIC_PARAMS, material: 'graphite', b_grad_T_m: 90, gap_mm: 1.0, radius_um: 5.0, gravity_g: 1.0 },
  },
};

const state = {
  params: { ...PRESETS.graphite.params },
  monitorView: 'combined',
  backendAvailable: false,
  activePreset: 'graphite',
};

let sceneApp = null;
let pendingPythonTimer = null;

function clamp(v, lo, hi) { return Math.max(lo, Math.min(hi, v)); }

function buildMonitorPayload(spectra) {
  const tel = spectra.telemetry;
  const refs = [
    { x: tel.fx_Hz, label: 'Ωx,z' },
    { x: tel.fy_Hz, label: 'Ωy' },
  ];

  const panels = [];
  if (state.monitorView === 'combined' || state.monitorView === 'psd') {
    const vals = [...spectra.Sxx, ...spectra.Syy].filter(v => Number.isFinite(v) && v > 0);
    const maxV = vals.length ? Math.max(...vals) : 1e-14;
    const minV = vals.length ? Math.min(...vals) : 1e-24;
    const yMax = Math.ceil(Math.log10(maxV)) + 0.4;
    const yMin = Math.max(yMax - 8.5, Math.floor(Math.log10(minV)) - 0.3);
    panels.push({
      title: `DIAMAGNETIC MOTION PSD · ${tel.material_name} (Gas + Eddy-Current Damping)`,
      xLabel: state.monitorView === 'psd' ? 'ω / 2π (Hz)' : '',
      yLabel: 'PSD (m²/Hz)',
      logY: true,
      yMin, yMax,
      xs: spectra.f_Hz,
      refs,
      series: [
        { ys: spectra.Sxx, label: 'Sxx / Szz', colorIndex: 0, fill: true },
        { ys: spectra.Syy, label: 'Syy (vertical)', colorIndex: 1 },
      ],
    });
  }

  if ((state.monitorView === 'combined' || state.monitorView === 'potential') && spectra.potential) {
    const pot = spectra.potential;
    const maxU = Math.max(1e-3, ...pot.U_K);
    panels.push({
      title: `MAGNETO-GRAVITATIONAL POTENTIAL U(y) / k_B · Equilibrium y_eq = ${tel.y_eq_um.toFixed(1)} μm`,
      xLabel: 'Vertical position y (mm)',
      yLabel: 'U(y) / k_B (K)',
      logY: false,
      yMin: 0,
      yMax: maxU * 1.12,
      xs: pot.y_mm,
      refs: [{ x: pot.y_eq_mm, label: 'y_eq' }],
      series: [
        { ys: pot.U_K, label: 'U(y)/k_B (K)', colorIndex: 2, fill: true },
      ],
    });
  }

  const statusTxt = tel.is_levitated
    ? (spectra.engine === 'python-levisim' ? 'LEVITATED · PYTHON' : 'LEVITATED')
    : 'NO LEVITATION (M < 1)';

  return {
    title: `LEVISIM · DIAMAGNETIC TRAP (${tel.material_name.toUpperCase()})`,
    spectrogramResetKey: `${state.monitorView}|${state.params.material}`,
    statusText: statusTxt,
    statusColor: tel.is_levitated ? '#10b981' : '#ef4444',
    footer:
      `Ωx,z=${tel.fx_Hz.toFixed(1)} Hz  Ωy=${tel.fy_Hz.toFixed(1)} Hz  |  ` +
      `y_eq=${tel.y_eq_um.toFixed(1)} μm  Margin=${tel.levitation_margin.toFixed(2)}×  Depth=${tel.trap_depth_K.toExponential(1)} K`,
    panels,
  };
}

function updateTelemetryDOM(tel) {
  const st = document.getElementById('ro-stable');
  st.textContent = tel.is_levitated ? `LEVITATED (${tel.levitation_margin.toFixed(2)}×)` : `DROPPED (${tel.levitation_margin.toFixed(2)}×)`;
  st.className = 'readout-v ' + (tel.is_levitated ? 'good' : 'bad');

  const pill = document.getElementById('stability-pill');
  if (pill) {
    pill.textContent = tel.is_levitated ? 'Diamagnet Levitated' : 'Gravity Escape (M < 1)';
    pill.className = 'pill-btn ' + (tel.is_levitated ? 'active' : 'warn');
  }
  document.getElementById('ro-fx').textContent = `${tel.fx_Hz.toFixed(2)} Hz`;
  document.getElementById('ro-fy').textContent = `${tel.fy_Hz.toFixed(2)} Hz`;
  document.getElementById('ro-yeq').textContent = `${tel.y_eq_um.toFixed(1)} μm`;
  document.getElementById('ro-depth').textContent = `${tel.trap_depth_K.toExponential(2)} K`;
  document.getElementById('ro-eddy').textContent = `${tel.gamma_eddy_y_Hz.toFixed(3)} Hz`;
  document.getElementById('ro-chi').textContent = tel.chi_eff.toExponential(2);
}

function syncSlidersFromState() {
  const p = state.params;
  const set = (id, val, lbl, txt) => {
    const el = document.getElementById(id); if (el) el.value = val;
    const l = document.getElementById(lbl); if (l) l.textContent = txt;
  };
  document.getElementById('sel-material').value = p.material;
  set('sl-grad', p.b_grad_T_m, 'val-grad', `${p.b_grad_T_m.toFixed(0)} T/m`);
  set('sl-gap', p.gap_mm, 'val-gap', `${p.gap_mm.toFixed(2)} mm`);
  set('sl-radius', p.radius_um, 'val-radius', `${p.radius_um.toFixed(1)} μm`);
  set('sl-grav', p.gravity_g, 'val-grav', `${p.gravity_g.toFixed(2)} g`);
  set('sl-logp', Math.log10(p.pressure_mbar), 'val-logp', `${p.pressure_mbar.toExponential(1)} mbar`);
  document.getElementById('chk-eddy').checked = Boolean(p.eddy_damping);
}

function recomputeAndRender() {
  const spectra = computeMagneticSpectraJS(state.params);
  sceneApp.syncVisuals(state.params, spectra.telemetry);
  sceneApp.monitor.render(buildMonitorPayload(spectra));
  updateTelemetryDOM(spectra.telemetry);

  if (state.backendAvailable) {
    clearTimeout(pendingPythonTimer);
    pendingPythonTimer = setTimeout(async () => {
      try {
        const res = await fetch('/api/magnetic/spectra', {
          method: 'POST', headers: { 'Content-Type': 'application/json' },
          body: JSON.stringify(state.params),
        });
        if (!res.ok) return;
        const py = await res.json();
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
      if (info.ok && Array.isArray(info.labs) && info.labs.includes('magnetic_trap')) {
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
  sceneApp = new MagneticTrapScene(document.getElementById('viewport'), document.getElementById('diegetic-tooltip'), {
    onDeltaParam: (key, delta) => {
      if (key === 'b_grad_T_m') state.params.b_grad_T_m = clamp(state.params.b_grad_T_m + delta, 20, 2500);
      syncSlidersFromState();
      recomputeAndRender();
    },
    onDeltaLogPressure: (dLog) => {
      state.params.pressure_mbar = Math.pow(10, clamp(Math.log10(state.params.pressure_mbar) + dLog, -8, -1));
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
  bind('sl-grad', v => { state.params.b_grad_T_m = v; });
  bind('sl-gap', v => { state.params.gap_mm = v; });
  bind('sl-radius', v => { state.params.radius_um = v; });
  bind('sl-grav', v => { state.params.gravity_g = v; });
  bind('sl-logp', v => { state.params.pressure_mbar = Math.pow(10, v); });

  document.getElementById('sel-material').addEventListener('change', (ev) => {
    state.params.material = ev.target.value;
    syncSlidersFromState();
    recomputeAndRender();
  });
  document.getElementById('chk-eddy').addEventListener('change', (ev) => {
    state.params.eddy_damping = ev.target.checked;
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

  window.__LEVISIM_MAGNETIC__ = { state, sceneApp, recomputeAndRender };
  syncSlidersFromState();
  recomputeAndRender();
  detectPythonBackend();
}

initUI();
