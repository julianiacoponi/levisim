/**
 * Application controller wiring the Free-Space Tweezer Three.js bench,
 * hybrid JS (60 FPS) / Python levisim backend physics, diegetic 3D controls,
 * precision drawer sliders, presets, and the in-game RF spectrum monitor.
 */
import {
  DEFAULT_TWEEZER_PARAMS,
  computeTweezerSpectraJS,
  estimateSpectralDensityJS,
  generateSyntheticEstimate,
  simulateFreeSpaceTraceJS,
} from './tweezer_physics.js';
import { FreeSpaceTweezerScene } from './tweezer_scene.js';
import { initSharedLabChrome } from '../shared/lab_common.js';

const PRESETS = {
  prr6_pos: {
    label: 'PRR 6 (+45°)',
    params: { ...DEFAULT_TWEEZER_PARAMS, psi_deg: 45, beta: Math.SQRT2, photon_recoil: false },
  },
  prr6_neg: {
    label: 'PRR 6 (−45°)',
    params: { ...DEFAULT_TWEEZER_PARAMS, psi_deg: -45, beta: Math.SQRT2, photon_recoil: false },
  },
  thermal: {
    label: 'Thermal (β=0)',
    params: { ...DEFAULT_TWEEZER_PARAMS, beta: 0.0, gamma_fbx_kHz: 0.5, gamma_fby_kHz: 0.5, photon_recoil: false },
  },
  deep_cool: {
    label: 'Deep Cooling',
    params: { ...DEFAULT_TWEEZER_PARAMS, pressure_mbar: 1e-5, gamma_fbx_kHz: 6.5, gamma_fby_kHz: 7.2, beta: 0.4, detection_floor: 1e-29 },
  },
  recoil: {
    label: 'Photon Recoil',
    params: { ...DEFAULT_TWEEZER_PARAMS, radius_nm: 75.0, power_mW: 650, photon_recoil: true },
  },
};

const state = {
  params: { ...DEFAULT_TWEEZER_PARAMS },
  monitorView: 'motional', // 'motional' | 'optical' | 'both'
  showSimulated: true,
  backendAvailable: false,
  usePythonBackend: false,
  pythonSimOverlay: null,
  activePreset: 'prr6_pos',
};

let pendingPythonTimer = null;
let sceneApp = null;
let lastSpectra = null;
let liveTraceTimer = null;

const liveTraceState = {
  enabled: false,
  len: 220,
  t_ms: Array.from({ length: 220 }, (_, i) => (i * 0.05)),
  x_nm: new Array(220).fill(0),
  y_nm: new Array(220).fill(0),
  x: 0, y: 0, vx: 0, vy: 0,
};

const sdeState = {
  duration_s: 0.10,
  fs_Hz: 1_000_000,
  num_segments: 16,
  overlap: 0.0,
  num_segments_to_average: 16,
  window: 'rectangular',
  subtract_segment_mean: false,
  one_sided: true,
  recordedTrace: null,
  estimateOverlay: null,
};

function stepLiveTrace(spectra) {
  if (!spectra || !spectra.telemetry) return;
  const tel = spectra.telemetry;
  const p = state.params;
  // Physical thermal rms in nm
  const kB = 1.380649e-23;
  const m = (4 / 3) * Math.PI * Math.pow(p.radius_nm * 1e-9, 3) * 2200;
  const wx = 2 * Math.PI * tel.fx_kHz * 1e3;
  const wy = 2 * Math.PI * tel.fy_kHz * 1e3;
  const sigX_nm = Math.sqrt((kB * Math.max(1e-3, tel.T_eff_x_K)) / (m * wx * wx)) * 1e9;
  const sigY_nm = Math.sqrt((kB * Math.max(1e-3, tel.T_eff_y_K)) / (m * wy * wy)) * 1e9;
  const gTotX = Math.max(20, 2 * Math.PI * (p.gamma_fbx_kHz * 1e3 + tel.gamma_th_Hz));
  const gTotY = Math.max(20, 2 * Math.PI * (p.gamma_fby_kHz * 1e3 + tel.gamma_th_Hz));
  const dtVis = 2.0e-6;
  const psi = (p.psi_deg * Math.PI) / 180;
  const randn = () => Math.sqrt(-2 * Math.log(Math.max(1e-9, Math.random()))) * Math.cos(2 * Math.PI * Math.random());

  for (let k = 0; k < 6; k++) {
    const nd = randn();
    const dampX = Math.exp(-gTotX * dtVis * 0.5);
    const dampY = Math.exp(-gTotY * dtVis * 0.5);
    const kickX = sigX_nm * wx * Math.sqrt(Math.max(0, 1 - dampX * dampX));
    const kickY = sigY_nm * wy * Math.sqrt(Math.max(0, 1 - dampY * dampY));
    liveTraceState.vx = liveTraceState.vx * dampX - wx * wx * liveTraceState.x * dtVis
      + kickX * (randn() + p.beta * Math.cos(psi) * nd) / Math.sqrt(1 + p.beta * p.beta);
    liveTraceState.vy = liveTraceState.vy * dampY - wy * wy * liveTraceState.y * dtVis
      + kickY * (randn() + p.beta * Math.sin(psi) * nd) / Math.sqrt(1 + p.beta * p.beta);
    liveTraceState.x += liveTraceState.vx * dtVis;
    liveTraceState.y += liveTraceState.vy * dtVis;
    liveTraceState.x_nm.shift();
    liveTraceState.x_nm.push(liveTraceState.x);
    liveTraceState.y_nm.shift();
    liveTraceState.y_nm.push(liveTraceState.y);
  }
}

function recomputeRecordedEstimate() {
  const rec = sdeState.recordedTrace;
  if (!rec) return;
  const opts = {
    num_segments: sdeState.num_segments,
    overlap: sdeState.overlap,
    window: sdeState.window,
    subtract_segment_mean: sdeState.subtract_segment_mean,
    num_segments_to_average: sdeState.num_segments_to_average,
    one_sided: sdeState.one_sided,
  };
  const sxx = estimateSpectralDensityJS(rec.x, rec.x, rec.dt, opts);
  const syy = estimateSpectralDensityJS(rec.y, rec.y, rec.dt, opts);
  const sxy = estimateSpectralDensityJS(rec.x, rec.y, rec.dt, opts);

  // Sync max segments-to-average slider with actual available segments
  const navgSl = document.getElementById('sl-sde-navg');
  if (navgSl) {
    navgSl.max = sxx.num_segments;
    if (sdeState.num_segments_to_average > sxx.num_segments) {
      sdeState.num_segments_to_average = sxx.num_segments;
    }
    navgSl.value = sxx.num_segments_to_average;
  }
  const navgVal = document.getElementById('val-sde-navg');
  if (navgVal) navgVal.textContent = `${sxx.num_segments_to_average} / ${sxx.num_segments}`;

  // Slice to display window [f_min, f_max] and downsample slightly for crisp plotting
  const fMin = state.params.f_min_kHz;
  const fMax = state.params.f_max_kHz;
  const fOut = [], sxxOut = [], syyOut = [], cxyOut = [];
  const inBand = [];
  for (let i = 0; i < sxx.freq_kHz.length; i++) {
    const fk = sxx.freq_kHz[i];
    if (fk >= fMin && fk <= fMax) inBand.push(i);
  }
  const stride = Math.max(1, Math.floor(inBand.length / 260));
  for (let j = 0; j < inBand.length; j += stride) {
    const i = inBand[j];
    fOut.push(sxx.freq_kHz[i]);
    sxxOut.push(Math.max(1e-36, sxx.values_re[i]));
    syyOut.push(Math.max(1e-36, syy.values_re[i]));
    cxyOut.push(sxy.values_re[i]);
  }
  sdeState.estimateOverlay = {
    f_kHz: fOut,
    Sxx: sxxOut,
    Syy: syyOut,
    Cxy: cxyOut,
    meta: sxx,
  };

  // Update Periodogram estimator readouts
  const setTxt = (id, v) => { const el = document.getElementById(id); if (el) el.textContent = v; };
  setTxt('ro-sde-df', `${sxx.df_Hz.toFixed(1)} Hz`);
  setTxt('ro-sde-tavg', `${sxx.segment_time_ms.toFixed(1)} / ${sxx.averaging_time_ms.toFixed(1)} ms`);
  setTxt('ro-sde-sigx', `${sxx.sigma_nm.toFixed(2)} nm`);
  setTxt('ro-sde-bw', `${sxx.measurement_bandwidth_Hz.toFixed(2)} Hz`);
}

function clamp(v, lo, hi) {
  return Math.max(lo, Math.min(hi, v));
}

function buildMonitorPayload(spectra, simDots) {
  const tel = spectra.telemetry;
  const p = state.params;
  const refs = [
    { x: tel.fz_kHz, label: 'Ωz' },
    { x: tel.fy_kHz, label: 'Ωy' },
    { x: tel.fx_kHz, label: 'Ωx' },
  ];

  const panels = [];

  if (state.monitorView === 'motional' || state.monitorView === 'both') {
    const psdSeries = [
      { ys: spectra.Sxx, label: 'Sxx (m²/Hz)', colorIndex: 0 },
      { ys: spectra.Syy, label: 'Syy (m²/Hz)', colorIndex: 1 },
      { ys: spectra.Szz, label: 'Szz', colorIndex: 3, dashed: true, lineWidth: 2.0 },
    ];
    if (state.showSimulated && simDots) {
      const lbl = sdeState.estimateOverlay ? `Est (${sdeState.window}, K=${sdeState.estimateOverlay.meta.num_segments_to_average})` : 'sim';
      psdSeries.push({ xs: simDots.f_kHz, ys: simDots.Sxx, label: lbl, colorIndex: 0, dots: true });
      psdSeries.push({ xs: simDots.f_kHz, ys: simDots.Syy, label: '', colorIndex: 1, dots: true });
    }
    const maxVal = Math.max(...spectra.Sxx, ...spectra.Syy, 1e-24);
    const yMax = Math.ceil(Math.log10(maxVal)) + 0.5;
    const yMin = Math.floor(Math.log10(Math.min(p.detection_floor, maxVal * 1e-5))) - 0.5;
    panels.push({
      title: 'MOTIONAL PSD · Sxx, Syy, Szz (one-sided)',
      xLabel: state.monitorView === 'both' ? '' : '',
      yLabel: 'PSD (m²/Hz)',
      logY: true,
      yMin,
      yMax,
      xs: spectra.f_kHz,
      refs,
      floorValue: p.detection_floor,
      series: psdSeries,
    });
  }

  if (state.monitorView === 'motional') {
    const maxC = Math.max(1e-26, ...spectra.Cxy.map(Math.abs), ...spectra.Qxy.map(Math.abs)) * 1.18;
    const cSeries = [
      { ys: spectra.Cxy, label: 'Cxy (co-spectrum)', colorIndex: 2 },
      { ys: spectra.Qxy, label: 'Qxy (quad)', colorIndex: 4, dashed: true, lineWidth: 2.0 },
    ];
    if (state.showSimulated && simDots) {
      cSeries.push({ xs: simDots.f_kHz, ys: simDots.Cxy, label: 'sim Cxy', colorIndex: 2, dots: true });
    }
    panels.push({
      title: `DIRECTIONAL CROSS-SPECTRUM · ψ = ${p.psi_deg >= 0 ? '+' : ''}${p.psi_deg.toFixed(1)}°, β = ${p.beta.toFixed(2)}`,
      xLabel: 'ω / 2π (kHz)',
      yLabel: 'Cxy (m²/Hz)',
      logY: false,
      zeroLine: true,
      yMin: -maxC,
      yMax: maxC,
      xs: spectra.f_kHz,
      refs,
      series: cSeries,
    });
  }

  if (state.monitorView === 'optical' || state.monitorView === 'both') {
    const maxOpt = Math.max(10, ...spectra.S_opt_x, ...spectra.S_opt_y);
    panels.push({
      title: 'OPTICAL BALANCED DETECTOR · Photocurrent PSD (Shot-Noise Units)',
      xLabel: 'ω / 2π (kHz)',
      yLabel: 'S_opt (SNU)',
      logY: true,
      yMin: -0.2,
      yMax: Math.max(2.0, Math.ceil(Math.log10(maxOpt)) + 0.4),
      xs: spectra.f_kHz,
      refs,
      floorValue: 1.0,
      series: [
        { ys: spectra.S_opt_x, label: 'x-arm (SNU)', colorIndex: 0, fill: true },
        { ys: spectra.S_opt_y, label: 'y-arm (SNU)', colorIndex: 1 },
        { ys: spectra.S_opt_z, label: 'z-arm', colorIndex: 3, dashed: true, lineWidth: 2.0 },
      ],
    });
  }

  if (state.monitorView === 'traces' || liveTraceState.enabled) {
    const maxXY = Math.max(
      1.0,
      ...liveTraceState.x_nm.map(Math.abs),
      ...liveTraceState.y_nm.map(Math.abs)
    ) * 1.2;
    const tracePanel = {
      title: 'LIVE STOCHASTIC TIME TRACES · x(t), y(t) (nm)',
      xLabel: 'Time (ms)',
      yLabel: 'Displacement (nm)',
      logY: false,
      zeroLine: true,
      yMin: -maxXY,
      yMax: maxXY,
      xs: liveTraceState.t_ms,
      refs: [],
      series: [
        { ys: liveTraceState.x_nm, label: 'x(t) nm', colorIndex: 0, lineWidth: 2.2 },
        { ys: liveTraceState.y_nm, label: 'y(t) nm', colorIndex: 1, lineWidth: 2.2 },
      ],
    };
    if (state.monitorView === 'traces') {
      panels.push(tracePanel);
    } else if (panels.length >= 2) {
      panels[1] = tracePanel;
    } else {
      panels.push(tracePanel);
    }
  }

  const engineTag = spectra.engine === 'python-levisim' ? 'PYTHON LEVISIM' : 'LIVE 60 FPS';
  return {
    title: 'LEVISIM · FREE-SPACE OPTICAL TWEEZER (Trap)',
    spectrogramResetKey: `${state.monitorView}|${liveTraceState.enabled ? 1 : 0}`,
    statusText: engineTag,
    statusColor: spectra.engine === 'python-levisim' ? '#fbbf24' : '#10b981',
    footer:
      `Ωx=${tel.fx_kHz.toFixed(1)} kHz  Ωy=${tel.fy_kHz.toFixed(1)} kHz  Ωz=${tel.fz_kHz.toFixed(1)} kHz  |  ` +
      `Teff,x=${tel.T_eff_x_K.toFixed(2)} K  Teff,y=${tel.T_eff_y_K.toFixed(2)} K  |  γxy=${tel.coherence_xy.toFixed(2)}  |  z_eq=${tel.z_eq_nm.toFixed(1)} nm`,
    panels,
  };
}

function updateTelemetryDOM(tel) {
  document.getElementById('ro-fx').textContent = `${tel.fx_kHz.toFixed(2)} kHz`;
  document.getElementById('ro-fy').textContent = `${tel.fy_kHz.toFixed(2)} kHz`;
  document.getElementById('ro-fz').textContent = `${tel.fz_kHz.toFixed(2)} kHz`;
  document.getElementById('ro-tx').textContent = tel.T_eff_x_K < 0.01 ? `${(tel.T_eff_x_K * 1e3).toFixed(2)} mK` : `${tel.T_eff_x_K.toFixed(2)} K`;
  document.getElementById('ro-ty').textContent = tel.T_eff_y_K < 0.01 ? `${(tel.T_eff_y_K * 1e3).toFixed(2)} mK` : `${tel.T_eff_y_K.toFixed(2)} K`;
  document.getElementById('ro-gth').textContent = tel.gamma_th_Hz < 0.1 ? `${(tel.gamma_th_Hz * 1e3).toFixed(2)} mHz` : `${tel.gamma_th_Hz.toFixed(2)} Hz`;
  document.getElementById('ro-coh').textContent = tel.coherence_xy.toFixed(3);
  document.getElementById('ro-zeq').textContent = `${tel.z_eq_nm.toFixed(1)} nm`;
}

function syncSlidersFromState() {
  const p = state.params;
  const set = (id, val, labelId, text) => {
    const el = document.getElementById(id);
    if (el) el.value = val;
    const lbl = document.getElementById(labelId);
    if (lbl) lbl.textContent = text;
  };
  set('sl-power', p.power_mW, 'val-power', `${p.power_mW.toFixed(0)} mW`);
  set('sl-lambda', p.wavelength_nm, 'val-lambda', `${p.wavelength_nm.toFixed(0)} nm`);
  set('sl-wx', p.wx0_um, 'val-wx', `${p.wx0_um.toFixed(3)} μm`);
  set('sl-wy', p.wy0_um, 'val-wy', `${p.wy0_um.toFixed(3)} μm`);
  set('sl-radius', p.radius_nm, 'val-radius', `${p.radius_nm.toFixed(1)} nm`);
  set('sl-logp', Math.log10(p.pressure_mbar), 'val-logp', `${p.pressure_mbar.toExponential(1)} mbar`);
  set('sl-gfbx', p.gamma_fbx_kHz, 'val-gfbx', `${p.gamma_fbx_kHz.toFixed(2)} kHz`);
  set('sl-gfby', p.gamma_fby_kHz, 'val-gfby', `${p.gamma_fby_kHz.toFixed(2)} kHz`);
  set('sl-beta', p.beta, 'val-beta', p.beta.toFixed(2));
  set('sl-psi', p.psi_deg, 'val-psi', `${p.psi_deg >= 0 ? '+' : ''}${p.psi_deg.toFixed(1)}°`);
  set('sl-floor', Math.log10(p.detection_floor), 'val-floor', `10^${Math.log10(p.detection_floor).toFixed(1)} m²/Hz`);

  document.getElementById('chk-recoil').checked = Boolean(p.photon_recoil);
  document.getElementById('chk-malitson').checked = Boolean(p.use_malitson);
  document.getElementById('chk-sim').checked = Boolean(state.showSimulated);
}

function recomputeAndRender() {
  // Always update instantaneously at 60 FPS with exact JS physics first
  const spectra = computeTweezerSpectraJS(state.params);
  lastSpectra = spectra;
  const simDots = sdeState.estimateOverlay || state.pythonSimOverlay || (state.showSimulated ? generateSyntheticEstimate(spectra, 40, 2026) : null);

  sceneApp.syncVisuals(state.params, spectra.telemetry);
  sceneApp.monitor.render(buildMonitorPayload(spectra, simDots));
  updateTelemetryDOM(spectra.telemetry);

  // If connected to local Python levisim-web server and enabled, verify/refresh via Python API
  if (state.backendAvailable && state.usePythonBackend) {
    clearTimeout(pendingPythonTimer);
    pendingPythonTimer = setTimeout(async () => {
      try {
        const res = await fetch('/api/tweezer/spectra', {
          method: 'POST',
          headers: { 'Content-Type': 'application/json' },
          body: JSON.stringify(state.params),
        });
        if (!res.ok) return;
        const pySpectra = await res.json();
        const pyDots = state.pythonSimOverlay || (state.showSimulated ? generateSyntheticEstimate(pySpectra, 40, 2026) : null);
        sceneApp.monitor.render(buildMonitorPayload(pySpectra, pyDots));
        updateTelemetryDOM(pySpectra.telemetry);
      } catch (_) {
        // Stay gracefully on JS engine if server disconnects
      }
    }, 80);
  }
}

async function detectPythonBackend() {
  const badge = document.getElementById('engine-badge');
  const rkBtn = document.getElementById('btn-run-rk');
  try {
    const res = await fetch('/api/health');
    if (res.ok) {
      const info = await res.json();
      if (info.ok) {
        state.backendAvailable = true;
        state.usePythonBackend = true;
        badge.textContent = 'Python levisim + 60 FPS JS';
        badge.classList.add('python');
        if (rkBtn) rkBtn.style.display = 'inline-flex';
        recomputeAndRender();
      }
    }
  } catch (_) {
    // Pure static GitHub Pages mode — 60 FPS JS engine active
  }
}

function initUI() {
  const container = document.getElementById('viewport');
  const tooltip = document.getElementById('diegetic-tooltip');

  sceneApp = new FreeSpaceTweezerScene(container, tooltip, {
    onDeltaParam: (key, delta) => {
      state.pythonSimOverlay = null;
      if (key === 'power_mW') state.params.power_mW = clamp(state.params.power_mW + delta, 50, 1500);
      if (key === 'wx0_um') state.params.wx0_um = clamp(state.params.wx0_um + delta, 0.55, 1.45);
      if (key === 'psi_deg') state.params.psi_deg = clamp(state.params.psi_deg + delta, -90, 90);
      syncSlidersFromState();
      recomputeAndRender();
    },
    onDeltaLogPressure: (dLog) => {
      state.pythonSimOverlay = null;
      const lp = clamp(Math.log10(state.params.pressure_mbar) + dLog, -7, 0);
      state.params.pressure_mbar = Math.pow(10, lp);
      syncSlidersFromState();
      recomputeAndRender();
    },
    onDeltaFeedback: (dkHz) => {
      state.pythonSimOverlay = null;
      state.params.gamma_fbx_kHz = clamp(state.params.gamma_fbx_kHz + dkHz, 0, 15);
      state.params.gamma_fby_kHz = clamp(state.params.gamma_fby_kHz + dkHz * 1.15, 0, 15);
      syncSlidersFromState();
      recomputeAndRender();
    },
    onOpenSchematic: () => { if (sharedChrome) sharedChrome.openSchematic(true); },
  });
  const sharedChrome = initSharedLabChrome(sceneApp);

  // Wire precision drawer sliders
  const bindSlider = (id, handler) => {
    document.getElementById(id).addEventListener('input', (ev) => {
      state.pythonSimOverlay = null;
      handler(parseFloat(ev.target.value));
      syncSlidersFromState();
      recomputeAndRender();
    });
  };
  bindSlider('sl-power', v => { state.params.power_mW = v; });
  bindSlider('sl-lambda', v => { state.params.wavelength_nm = v; });
  bindSlider('sl-wx', v => { state.params.wx0_um = v; });
  bindSlider('sl-wy', v => { state.params.wy0_um = v; });
  bindSlider('sl-radius', v => { state.params.radius_nm = v; });
  bindSlider('sl-logp', v => { state.params.pressure_mbar = Math.pow(10, v); });
  bindSlider('sl-gfbx', v => { state.params.gamma_fbx_kHz = v; });
  bindSlider('sl-gfby', v => { state.params.gamma_fby_kHz = v; });
  bindSlider('sl-beta', v => { state.params.beta = v; });
  bindSlider('sl-psi', v => { state.params.psi_deg = v; });
  bindSlider('sl-floor', v => { state.params.detection_floor = Math.pow(10, v); });

  document.getElementById('chk-recoil').addEventListener('change', (ev) => {
    state.pythonSimOverlay = null;
    state.params.photon_recoil = ev.target.checked;
    recomputeAndRender();
  });
  document.getElementById('chk-malitson').addEventListener('change', (ev) => {
    state.pythonSimOverlay = null;
    state.params.use_malitson = ev.target.checked;
    recomputeAndRender();
  });
  document.getElementById('chk-sim').addEventListener('change', (ev) => {
    state.showSimulated = ev.target.checked;
    recomputeAndRender();
  });

  // Paper preset buttons
  const presetBox = document.getElementById('preset-grid');
  Object.entries(PRESETS).forEach(([key, preset]) => {
    const btn = document.createElement('button');
    btn.className = 'preset-btn' + (key === state.activePreset ? ' active' : '');
    btn.textContent = preset.label;
    btn.addEventListener('click', () => {
      state.activePreset = key;
      state.pythonSimOverlay = null;
      state.params = { ...preset.params };
      presetBox.querySelectorAll('.preset-btn').forEach(b => b.classList.remove('active'));
      btn.classList.add('active');
      syncSlidersFromState();
      recomputeAndRender();
    });
    presetBox.appendChild(btn);
  });

  // Camera bookmarks
  document.querySelectorAll('[data-cam]').forEach(btn => {
    btn.addEventListener('click', () => {
      document.querySelectorAll('[data-cam]').forEach(b => b.classList.remove('active'));
      btn.classList.add('active');
      sceneApp.flyToBookmark(btn.dataset.cam);
    });
  });

  // Chamber visibility mode (Full / Cutaway / Open)
  const chamberSel = document.getElementById('sel-chamber');
  chamberSel.addEventListener('change', () => sceneApp.setChamberMode(chamberSel.value));

  // Monitor power On/Off toggle
  const btnMonPower = document.getElementById('btn-mon-power');
  btnMonPower.addEventListener('click', () => {
    const next = !sceneApp.monitor.powerOn;
    sceneApp.monitor.setPower(next);
    btnMonPower.classList.toggle('active', next);
    btnMonPower.textContent = next ? 'Monitor: ON' : 'Monitor: OFF';
  });

  // Monitor theme switcher (RF Analyzer / levisim xmgrace / Quantum OLED)
  const selTheme = document.getElementById('sel-theme');
  selTheme.addEventListener('change', () => sceneApp.monitor.setTheme(selTheme.value));

  // Monitor spectrum tab switcher (Motional+Cxy / Optical / Combined)
  const selView = document.getElementById('sel-view');
  selView.addEventListener('change', () => {
    state.monitorView = selView.value;
    recomputeAndRender();
  });

  // 2D Pop-Out Spectrum Analyzer Overlay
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

  popoutCanvas.addEventListener('mousemove', (ev) => {
    const rect = popoutCanvas.getBoundingClientRect();
    const px = ((ev.clientX - rect.left) / rect.width) * popoutCanvas.width;
    const norm = (px - 94) / (popoutCanvas.width - 120);
    sceneApp.monitor.hoverNormX = norm >= 0 && norm <= 1 ? norm : null;
    if (sceneApp.monitor.lastPayload) sceneApp.monitor.render(sceneApp.monitor.lastPayload, { skipSpectrogramPush: true });
  });
  popoutCanvas.addEventListener('mouseleave', () => {
    sceneApp.monitor.hoverNormX = null;
    if (sceneApp.monitor.lastPayload) sceneApp.monitor.render(sceneApp.monitor.lastPayload, { skipSpectrogramPush: true });
  });

  // Precision drawer collapse toggle
  const drawer = document.getElementById('drawer');
  const btnDrawer = document.getElementById('btn-drawer');
  btnDrawer.addEventListener('click', () => {
    const collapsed = drawer.classList.toggle('collapsed');
    btnDrawer.classList.toggle('active', !collapsed);
  });

  // Optional live Python stochastic Langevin simulation button (visible when levisim-web server is active)
  const rkBtn = document.getElementById('btn-run-rk');
  if (rkBtn) {
    rkBtn.addEventListener('click', async () => {
      rkBtn.disabled = true;
      rkBtn.textContent = 'Running Python Simulation...';
      try {
        const res = await fetch('/api/tweezer/simulate', {
          method: 'POST',
          headers: { 'Content-Type': 'application/json' },
          body: JSON.stringify(state.params),
        });
        if (res.ok) {
          state.pythonSimOverlay = await res.json();
          state.showSimulated = true;
          syncSlidersFromState();
          recomputeAndRender();
        }
      } finally {
        rkBtn.disabled = false;
        rkBtn.textContent = 'Run Python RK Simulation';
      }
    });
  }

  // Live stochastic time-traces ON/OFF toggle + 20 Hz animation pump
  const syncTraceTimer = () => {
    const active = liveTraceState.enabled || state.monitorView === 'traces';
    if (active && !liveTraceTimer) {
      liveTraceTimer = setInterval(() => {
        if (!lastSpectra) return;
        stepLiveTrace(lastSpectra);
        const simDots = sdeState.estimateOverlay || state.pythonSimOverlay || (state.showSimulated ? generateSyntheticEstimate(lastSpectra, 40, 2026) : null);
        sceneApp.monitor.render(buildMonitorPayload(lastSpectra, simDots), { skipSpectrogramPush: true });
      }, 55);
    } else if (!active && liveTraceTimer) {
      clearInterval(liveTraceTimer);
      liveTraceTimer = null;
    }
  };
  const btnTraces = document.getElementById('btn-traces');
  if (btnTraces) {
    btnTraces.addEventListener('click', () => {
      liveTraceState.enabled = !liveTraceState.enabled;
      btnTraces.textContent = liveTraceState.enabled ? 'Traces: ON' : 'Traces: OFF';
      btnTraces.classList.toggle('active', liveTraceState.enabled);
      syncTraceTimer();
      recomputeAndRender();
    });
  }
  document.getElementById('sel-view').addEventListener('change', () => syncTraceTimer());

  // Record Time Trace (T seconds) + Dynamic Periodogram / Welch Estimator controls
  const slRecDur = document.getElementById('sl-rec-dur');
  const selRecFs = document.getElementById('sel-rec-fs');
  const btnRecord = document.getElementById('btn-record-trace');
  const recStatus = document.getElementById('rec-status');
  if (slRecDur) {
    slRecDur.addEventListener('input', (ev) => {
      sdeState.duration_s = parseFloat(ev.target.value);
      document.getElementById('val-rec-dur').textContent = `${sdeState.duration_s.toFixed(2)} s`;
    });
  }
  if (selRecFs) {
    selRecFs.addEventListener('change', (ev) => {
      sdeState.fs_Hz = parseInt(ev.target.value, 10);
    });
  }
  if (btnRecord) {
    btnRecord.addEventListener('click', () => {
      btnRecord.disabled = true;
      if (recStatus) recStatus.textContent = 'Recording...';
      setTimeout(() => {
        sdeState.recordedTrace = simulateFreeSpaceTraceJS(state.params, {
          duration_s: sdeState.duration_s,
          fs_Hz: sdeState.fs_Hz,
          seed: (Date.now() & 0xffffff) || 2026,
        });
        state.showSimulated = true;
        document.getElementById('chk-sim').checked = true;
        recomputeRecordedEstimate();
        if (recStatus) recStatus.textContent = `${(sdeState.recordedTrace.num_samples / 1e3).toFixed(0)}k pts`;
        btnRecord.disabled = false;
        recomputeAndRender();
      }, 10);
    });
  }

  const updateEstimate = () => {
    if (!sdeState.recordedTrace) return;
    recomputeRecordedEstimate();
    recomputeAndRender();
  };
  const slSegs = document.getElementById('sl-sde-segs');
  if (slSegs) {
    slSegs.addEventListener('input', (ev) => {
      sdeState.num_segments = parseInt(ev.target.value, 10);
      sdeState.num_segments_to_average = sdeState.num_segments;
      document.getElementById('val-sde-segs').textContent = String(sdeState.num_segments);
      updateEstimate();
    });
  }
  const slOv = document.getElementById('sl-sde-ov');
  if (slOv) {
    slOv.addEventListener('input', (ev) => {
      const pct = parseInt(ev.target.value, 10);
      sdeState.overlap = pct / 100;
      document.getElementById('val-sde-ov').textContent = pct === 0 ? '0% (Bartlett)' : `${pct}% (Welch)`;
      updateEstimate();
    });
  }
  const slNavg = document.getElementById('sl-sde-navg');
  if (slNavg) {
    slNavg.addEventListener('input', (ev) => {
      sdeState.num_segments_to_average = parseInt(ev.target.value, 10);
      updateEstimate();
    });
  }
  const selWin = document.getElementById('sel-sde-win');
  if (selWin) {
    selWin.addEventListener('change', (ev) => {
      sdeState.window = ev.target.value;
      updateEstimate();
    });
  }
  const chkDemean = document.getElementById('chk-sde-demean');
  if (chkDemean) {
    chkDemean.addEventListener('change', (ev) => {
      sdeState.subtract_segment_mean = ev.target.checked;
      updateEstimate();
    });
  }
  const chkOneSided = document.getElementById('chk-sde-onesided');
  if (chkOneSided) {
    chkOneSided.addEventListener('change', (ev) => {
      sdeState.one_sided = ev.target.checked;
      updateEstimate();
    });
  }

  // Expose testing hook for automated visual/physics checks
  window.__LEVISIM_TWEEZER__ = { state, sdeState, liveTraceState, sceneApp, recomputeAndRender };

  syncSlidersFromState();
  recomputeAndRender();
  detectPythonBackend();
}

initUI();
