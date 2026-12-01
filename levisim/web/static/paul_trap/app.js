/**
 * Application controller for the Quadrupole Paul Trap Three.js Web Lab.
 */
import { DEFAULT_PAUL_PARAMS, computePaulSpectraJS } from './paul_physics.js';
import { PaulTrapScene } from './paul_scene.js';
import { initSharedLabChrome } from '../shared/lab_common.js';

const PRESETS = {
  linear_stable: {
    label: 'Linear Paul (Stable)',
    params: { ...DEFAULT_PAUL_PARAMS, trap_type: 'linear', V_rf: 120, f_rf_kHz: 20, U_dc: 4, charge_e: 400, E_stray_V_m: 0 },
  },
  near_boundary: {
    label: 'High-q Near Edge (q≈0.85)',
    params: { ...DEFAULT_PAUL_PARAMS, trap_type: 'linear', V_rf: 290, f_rf_kHz: 20, U_dc: 2, charge_e: 400, E_stray_V_m: 0 },
  },
  mathieu_unstable: {
    label: 'Mathieu Unstable (q>0.91)',
    params: { ...DEFAULT_PAUL_PARAMS, trap_type: 'linear', V_rf: 360, f_rf_kHz: 20, U_dc: 2, charge_e: 400, E_stray_V_m: 0 },
  },
  ring_3d: {
    label: '3D Ring / Endcap',
    params: { ...DEFAULT_PAUL_PARAMS, trap_type: 'ring', V_rf: 90, f_rf_kHz: 22, U_dc: 0, charge_e: 400, E_stray_V_m: 0 },
  },
  stray_micromotion: {
    label: 'Stray-Field Micromotion',
    params: { ...DEFAULT_PAUL_PARAMS, trap_type: 'linear', V_rf: 150, f_rf_kHz: 20, U_dc: 4, charge_e: 400, E_stray_V_m: 150 },
  },
};

const state = {
  params: { ...PRESETS.linear_stable.params },
  monitorView: 'combined',
  backendAvailable: false,
  activePreset: 'linear_stable',
};

let sceneApp = null;
let pendingPythonTimer = null;

function clamp(v, lo, hi) { return Math.max(lo, Math.min(hi, v)); }

function buildMonitorPayload(spectra) {
  const tel = spectra.telemetry;
  const p = state.params;
  const refs = [
    { x: tel.fx_kHz, label: 'Ωx' },
    { x: tel.fy_kHz, label: 'Ωy' },
    { x: tel.fz_kHz, label: 'Ωz' },
    { x: tel.f_rf_kHz, label: 'Ω_rf' },
  ];

  const panels = [];
  if (state.monitorView === 'combined' || state.monitorView === 'psd') {
    const vals = [...spectra.Sxx, ...spectra.Syy, ...spectra.Szz].filter(v => Number.isFinite(v) && v > 0);
    const maxV = vals.length ? Math.max(...vals) : 1e-12;
    const minV = vals.length ? Math.min(...vals) : 1e-24;
    const yMax = Math.ceil(Math.log10(maxV)) + 0.4;
    const yMin = Math.max(yMax - 9.0, Math.floor(Math.log10(minV)) - 0.3);
    panels.push({
      title: `PAUL TRAP MOTION PSD · Secular (Ω_j) & RF Micromotion Sidebands (Ω_rf ± Ω_j)`,
      xLabel: state.monitorView === 'psd' ? 'ω / 2π (kHz)' : '',
      yLabel: 'PSD (m²/Hz)',
      logY: true,
      yMin, yMax,
      xs: spectra.f_kHz,
      refs,
      series: [
        { ys: spectra.Sxx, label: 'Sxx', colorIndex: 0, fill: true },
        { ys: spectra.Syy, label: 'Syy', colorIndex: 1 },
        { ys: spectra.Szz, label: 'Szz', colorIndex: 2, dashed: true },
      ],
    });
  }

  if ((state.monitorView === 'combined' || state.monitorView === 'mathieu') && spectra.boundaries) {
    const b = spectra.boundaries;
    const opQx = Math.abs(tel.q[0]), opQy = Math.abs(tel.q[1]), opQz = Math.abs(tel.q[2]);
    panels.push({
      title: 'MATHIEU STABILITY DIAGRAM · First Region a₀(q) < a < b₁(q)',
      xLabel: '|q| (RF Mathieu parameter)',
      yLabel: 'a (DC parameter)',
      logY: false,
      zeroLine: true,
      yMin: -0.45,
      yMax: 0.55,
      xs: b.q,
      refs: [{ x: 0.908, label: 'q_max=0.908' }],
      series: [
        { ys: b.b1, label: 'b₁(q) upper', colorIndex: 0, lineWidth: 2.4 },
        { ys: b.a0, label: 'a₀(q) lower', colorIndex: 1, lineWidth: 2.4 },
        { xs: [opQx, opQy, opQz], ys: [tel.a[0], tel.a[1], tel.a[2]], label: 'Operating (|q|, a)', colorIndex: tel.is_stable ? 2 : 4, dots: true },
      ],
    });
  }

  const stableTxt = tel.is_stable
    ? (spectra.engine === 'python-levisim' ? 'MATHIEU STABLE · PYTHON' : 'MATHIEU STABLE')
    : `UNSTABLE (+${tel.max_growth_rate.toFixed(0)} /s)`;

  return {
    title: `LEVISIM · QUADRUPOLE PAUL TRAP (${p.trap_type.toUpperCase()})`,
    spectrogramResetKey: `${state.monitorView}|${p.trap_type}`,
    statusText: stableTxt,
    statusColor: tel.is_stable ? '#10b981' : '#ef4444',
    footer:
      `Ωx=${tel.fx_kHz.toFixed(2)} kHz  Ωy=${tel.fy_kHz.toFixed(2)} kHz  Ωz=${tel.fz_kHz.toFixed(2)} kHz  |  ` +
      `q=(${tel.q[0].toFixed(2)}, ${tel.q[1].toFixed(2)}, ${tel.q[2].toFixed(2)})  a_x=${tel.a[0].toFixed(3)}`,
    panels,
  };
}

function updateTelemetryDOM(tel) {
  const st = document.getElementById('ro-stable');
  st.textContent = tel.is_stable ? 'STABLE' : `UNSTABLE (+${tel.max_growth_rate.toFixed(0)} /s)`;
  st.className = 'readout-v ' + (tel.is_stable ? 'good' : 'bad');

  const pill = document.getElementById('stability-pill');
  if (pill) {
    pill.textContent = tel.is_stable ? 'Mathieu Stable' : `Mathieu Unstable (+${tel.max_growth_rate.toFixed(0)} /s)`;
    pill.className = 'pill-btn ' + (tel.is_stable ? 'active' : 'warn');
  }
  document.getElementById('ro-fx').textContent = `${tel.fx_kHz.toFixed(2)} kHz`;
  document.getElementById('ro-fy').textContent = `${tel.fy_kHz.toFixed(2)} kHz`;
  document.getElementById('ro-fz').textContent = `${tel.fz_kHz.toFixed(2)} kHz`;
  document.getElementById('ro-qx').textContent = `${tel.q[0].toFixed(3)} / ${tel.a[0].toFixed(3)}`;
  document.getElementById('ro-qz').textContent = `${tel.q[2].toFixed(3)} / ${tel.a[2].toFixed(3)}`;
  document.getElementById('ro-mm').textContent = `${tel.x_micromotion_um.toFixed(2)} μm`;
}

function syncSlidersFromState() {
  const p = state.params;
  const set = (id, val, lbl, txt) => {
    const el = document.getElementById(id); if (el) el.value = val;
    const l = document.getElementById(lbl); if (l) l.textContent = txt;
  };
  document.getElementById('sel-trap-type').value = p.trap_type;
  set('sl-vrf', p.V_rf, 'val-vrf', `${p.V_rf.toFixed(0)} V`);
  set('sl-frf', p.f_rf_kHz, 'val-frf', `${p.f_rf_kHz.toFixed(1)} kHz`);
  set('sl-udc', p.U_dc, 'val-udc', `${p.U_dc.toFixed(1)} V`);
  set('sl-r0', p.r0_mm, 'val-r0', `${p.r0_mm.toFixed(2)} mm`);
  set('sl-charge', p.charge_e, 'val-charge', `${p.charge_e} e`);
  set('sl-radius', p.radius_nm, 'val-radius', `${p.radius_nm.toFixed(0)} nm`);
  set('sl-stray', p.E_stray_V_m, 'val-stray', `${p.E_stray_V_m.toFixed(0)} V/m`);
  set('sl-logp', Math.log10(p.pressure_mbar), 'val-logp', `${p.pressure_mbar.toExponential(1)} mbar`);
}

function recomputeAndRender() {
  const spectra = computePaulSpectraJS(state.params);
  sceneApp.syncVisuals(state.params, spectra.telemetry);
  sceneApp.monitor.render(buildMonitorPayload(spectra));
  updateTelemetryDOM(spectra.telemetry);

  if (state.backendAvailable) {
    clearTimeout(pendingPythonTimer);
    pendingPythonTimer = setTimeout(async () => {
      try {
        const res = await fetch('/api/paul/spectra', {
          method: 'POST', headers: { 'Content-Type': 'application/json' },
          body: JSON.stringify(state.params),
        });
        if (!res.ok) return;
        const py = await res.json();
        py.boundaries = spectra.boundaries;
        sceneApp.monitor.render(buildMonitorPayload(py), { skipSpectrogramPush: true });
        updateTelemetryDOM(py.telemetry);
      } catch (_) { /* stay on JS */ }
    }, 95);
  }
}

async function detectPythonBackend() {
  const badge = document.getElementById('engine-badge');
  try {
    const res = await fetch('/api/health');
    if (res.ok) {
      const info = await res.json();
      if (info.ok && Array.isArray(info.labs) && info.labs.includes('paul_trap')) {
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
  sceneApp = new PaulTrapScene(document.getElementById('viewport'), document.getElementById('diegetic-tooltip'), {
    onDeltaParam: (key, delta) => {
      if (key === 'V_rf') state.params.V_rf = clamp(state.params.V_rf + delta, 20, 1400);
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
  bind('sl-vrf', v => { state.params.V_rf = v; });
  bind('sl-frf', v => { state.params.f_rf_kHz = v; });
  bind('sl-udc', v => { state.params.U_dc = v; });
  bind('sl-r0', v => { state.params.r0_mm = v; });
  bind('sl-charge', v => { state.params.charge_e = Math.round(v); });
  bind('sl-radius', v => { state.params.radius_nm = v; });
  bind('sl-stray', v => { state.params.E_stray_V_m = v; });
  bind('sl-logp', v => { state.params.pressure_mbar = Math.pow(10, v); });

  document.getElementById('sel-trap-type').addEventListener('change', (ev) => {
    state.params.trap_type = ev.target.value;
    syncSlidersFromState();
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

  window.__LEVISIM_PAUL__ = { state, sceneApp, recomputeAndRender };
  syncSlidersFromState();
  recomputeAndRender();
  detectPythonBackend();
}

initUI();
