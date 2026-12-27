/**
 * Application controller for the Quadrupole Paul Trap Three.js Web Lab.
 */
import { DEFAULT_PAUL_PARAMS, computePaulSpectraJS } from './paul_physics.js';
import { PaulTrapScene } from './paul_scene.js';
import { initSharedLabChrome } from '../shared/lab_common.js';
import { PlotWorkspace } from '../shared/plot_workspace.js';
import { publishLab } from '../shared/lab_handle.js';

const PRESETS = {
  linear_stable: {
    label: 'Linear Paul (Stable)',
    params: { ...DEFAULT_PAUL_PARAMS, trap_type: 'linear', V_rf: 120, f_rf_kHz: 20, U_dc: 4, charge_e: 400, E_stray_V_m: 0 },
  },
  near_boundary: {
    label: 'High-q Near Edge (q≈0.85)',
    params: { ...DEFAULT_PAUL_PARAMS, trap_type: 'linear', V_rf: 510, f_rf_kHz: 20, U_dc: 2, charge_e: 400, E_stray_V_m: 0 },
  },
  mathieu_unstable: {
    label: 'Mathieu Unstable (q>0.91)',
    params: { ...DEFAULT_PAUL_PARAMS, trap_type: 'linear', V_rf: 560, f_rf_kHz: 20, U_dc: 2, charge_e: 400, E_stray_V_m: 0 },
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

// Every plot the monitor can show; the user arranges any of them into tabs (plot_workspace.js)
const PLOT_CATALOG = [
  { id: 'psd', label: 'Motion spectra S_xx, S_yy, S_zz', short: 'Spectra' },
  { id: 'mathieu', label: 'Mathieu stability diagram', short: 'Mathieu' },
  { id: 'secular', label: 'Secular spectra (zoom on Ω_x, Ω_y, Ω_z)', short: 'Secular zoom' },
];
const DEFAULT_TABS = [{ panels: ['psd', 'mathieu'] }, { panels: ['secular'] }];

const state = {
  params: { ...PRESETS.linear_stable.params },
  backendAvailable: false,
  activePreset: 'linear_stable',
};

let sceneApp = null;
let workspace = null;
let pendingPythonTimer = null;
let fetchSeq = 0;
let fetchAbort = null;

function clamp(v, lo, hi) { return Math.max(lo, Math.min(hi, v)); }

// an unstable axis has no secular frequency and no mean position: its values are null
const kHz = f => (f === null ? 'unstable' : `${f.toFixed(2)} kHz`);
const signed = (v, digits) => (v === null ? '–' : v.toFixed(digits).replace('-', '−'));

function buildPanels(spectra) {
  const tel = spectra.telemetry;
  const panels = {};
  const secularRefs = [
    { x: tel.fx_kHz, label: 'Ω_x' },
    { x: tel.fy_kHz, label: 'Ω_y' },
    { x: tel.fz_kHz, label: 'Ω_z' },
  ].filter(r => r.x !== null);
  const refs = [...secularRefs, { x: tel.f_rf_kHz, label: 'Ω_rf' }];
  const series = [
    { ys: spectra.Sxx, label: 'Sxx', colorIndex: 0, fill: true },
    { ys: spectra.Syy, label: 'Syy', colorIndex: 1 },
    { ys: spectra.Szz, label: 'Szz', colorIndex: 2, dashed: true },
  ].filter(s => s.ys !== null);
  const lost = ['x', 'y', 'z'].filter((_, j) => !tel.stable_axes[j]).join(', ');
  panels.psd = {
    title: lost
      ? `MOTION SPECTRA · unstable along ${lost}: no stationary motion there`
      : 'MOTION SPECTRA · secular lines Ω_j and rf sidebands Ω_rf ± Ω_j',
    xLabel: 'ω / 2π (kHz)',
    yLabel: 'PSD (m²/Hz)',
    hoverUnit: 'kHz',
    logY: true,
    xs: spectra.f_kHz,
    refs,
    series,
  };

  // The same spectra, restricted to the band of the three secular frequencies
  const secular = secularRefs.map(r => r.x).filter(f => f > 0);
  if (secular.length) {
    const lo = Math.max(spectra.f_kHz[0], Math.min(...secular) * 0.6);
    const hi = Math.min(spectra.f_kHz[spectra.f_kHz.length - 1], Math.max(...secular) * 1.4);
    const keep = [];
    spectra.f_kHz.forEach((f, i) => { if (f >= lo && f <= hi) keep.push(i); });
    if (keep.length > 2) {
      panels.secular = {
        title: 'SECULAR SPECTRA · zoom on Ωx, Ωy, Ωz',
        xLabel: 'ω / 2π (kHz)',
        yLabel: 'PSD (m²/Hz)',
        hoverUnit: 'kHz',
        logY: true,
        xs: keep.map(i => spectra.f_kHz[i]),
        refs: secularRefs,
        series: series.map(s => ({ ...s, ys: keep.map(i => s.ys[i]) })),
      };
    }
  }

  if (spectra.boundaries) {
    const b = spectra.boundaries;
    const opQx = Math.abs(tel.q[0]), opQy = Math.abs(tel.q[1]), opQz = Math.abs(tel.q[2]);
    panels.mathieu = {
      title: 'MATHIEU STABILITY DIAGRAM · first region a₀(q) < a < b₁(q)',
      xLabel: '|q| (rf Mathieu parameter)',
      yLabel: 'a (dc parameter)',
      logY: false,
      zeroLine: true,
      yMin: -0.45,
      yMax: 0.55,
      xs: b.q,
      refs: [{ x: 0.908, label: 'q_max = 0.908' }],
      series: [
        { ys: b.b1, label: 'b₁(q) upper', colorIndex: 0, lineWidth: 2.4 },
        { ys: b.a0, label: 'a₀(q) lower', colorIndex: 1, lineWidth: 2.4 },
        { xs: [opQx, opQy, opQz], ys: [tel.a[0], tel.a[1], tel.a[2]], label: 'operating points (|q|, a)', colorIndex: tel.is_stable ? 2 : 4, dots: true },
      ],
    };
  }
  return panels;
}

function buildBase(spectra) {
  const tel = spectra.telemetry;
  const p = state.params;
  const stableTxt = tel.is_stable
    ? (spectra.engine === 'python-levisim' ? 'MATHIEU STABLE · PYTHON' : 'MATHIEU STABLE')
    : `UNSTABLE (+${tel.max_growth_rate.toFixed(0)} /s)`;
  return {
    title: `LEVISIM · QUADRUPOLE PAUL TRAP (${p.trap_type.toUpperCase()})`,
    spectrogramResetKey: p.trap_type,
    statusText: stableTxt,
    statusColor: tel.is_stable ? '#10b981' : '#ef4444',
    footer:
      `Ωx=${kHz(tel.fx_kHz)}  Ωy=${kHz(tel.fy_kHz)}  Ωz=${kHz(tel.fz_kHz)}  |  ` +
      `q=(${tel.q[0].toFixed(2)}, ${tel.q[1].toFixed(2)}, ${tel.q[2].toFixed(2)})  a_x=${tel.a[0].toFixed(3)}`,
  };
}

function renderMonitor(spectra, opts = {}) {
  workspace.render(buildBase(spectra), buildPanels(spectra), opts);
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
  document.getElementById('ro-fx').textContent = kHz(tel.fx_kHz);
  document.getElementById('ro-fy').textContent = kHz(tel.fy_kHz);
  document.getElementById('ro-fz').textContent = kHz(tel.fz_kHz);
  document.getElementById('ro-qx').textContent = `${tel.q[0].toFixed(3)} / ${tel.a[0].toFixed(3)}`;
  document.getElementById('ro-qz').textContent = `${tel.q[2].toFixed(3)} / ${tel.a[2].toFixed(3)}`;
  const v = tel.vertical_axis;
  document.getElementById('ro-shift').textContent = `x ${signed(tel.x_eq_stray_um, 2)} · ${v} ${signed(tel.sag_um, 2)} μm`;
  document.getElementById('ro-mm').textContent = `x ${signed(tel.x_micromotion_um, 3)} · ${v} ${signed(tel.sag_micromotion_um, 3)} μm`;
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
  renderMonitor(spectra);
  updateTelemetryDOM(spectra.telemetry);

  clearTimeout(pendingPythonTimer);
  if (fetchAbort) { fetchAbort.abort(); fetchAbort = null; }
  const mySeq = ++fetchSeq;
  if (state.backendAvailable) {
    pendingPythonTimer = setTimeout(async () => {
      const controller = new AbortController();
      fetchAbort = controller;
      try {
        const res = await fetch('/api/paul/spectra', {
          method: 'POST', headers: { 'Content-Type': 'application/json' },
          body: JSON.stringify(state.params),
          signal: controller.signal,
        });
        if (!res.ok || mySeq !== fetchSeq) return;
        const py = await res.json();
        if (mySeq !== fetchSeq) return;
        py.boundaries = spectra.boundaries;
        renderMonitor(py, { skipSpectrogramPush: true });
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
        badge.textContent = 'Physics: Python levisim + browser';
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
  workspace = new PlotWorkspace({
    labKey: 'paul_trap',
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

  window.__LEVISIM_PAUL__ = { state, workspace, sceneApp, recomputeAndRender };
  publishLab({
    key: 'paul_trap', state, workspace, sceneApp, recomputeAndRender, syncSlidersFromState,
    compute: computePaulSpectraJS,
  });
  syncSlidersFromState();
  recomputeAndRender();
  detectPythonBackend();
}

initUI();
