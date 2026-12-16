/**
 * Application controller wiring the Free-Space Tweezer Three.js bench,
 * hybrid JS (60 FPS) / Python levisim backend physics, diegetic 3D controls,
 * precision drawer sliders, presets, and the in-game RF spectrum monitor.
 */
import {
  DEFAULT_TWEEZER_PARAMS,
  computeTweezerSpectraJS,
  createFreeSpaceTraceRecorder,
  estimateSpectralDensityJS,
  generateSyntheticEstimate,
} from './tweezer_physics.js';
import { FreeSpaceTweezerScene } from './tweezer_scene.js';
import { initSharedLabChrome } from '../shared/lab_common.js';
import { PlotWorkspace } from '../shared/plot_workspace.js';
import { publishLab } from '../shared/lab_handle.js';

const PRESETS = {
  prr6_pos: {
    label: 'Gosling 2024 (+45°)',
    params: { ...DEFAULT_TWEEZER_PARAMS, psi_deg: 45, beta: Math.SQRT2, photon_recoil: false },
  },
  prr6_neg: {
    label: 'Gosling 2024 (−45°)',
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

// Every plot the monitor can show; the user arranges any of them into tabs (plot_workspace.js)
const PLOT_CATALOG = [
  { id: 'psd', label: 'Motional spectra S_xx, S_yy, S_zz', short: 'Motional' },
  { id: 'cross', label: 'Cross-spectra C_xy, Q_xy', short: 'Cxy' },
  { id: 'optical', label: 'Detector spectra (shot-noise units)', short: 'Optical' },
  { id: 'traces', label: 'Live time traces x(t), y(t)', short: 'Traces' },
];
const DEFAULT_TABS = [{ panels: ['psd', 'cross'] }, { panels: ['optical'] }, { panels: ['traces', 'psd'] }];

const state = {
  params: { ...DEFAULT_TWEEZER_PARAMS },
  showSimulated: true,
  backendAvailable: false,
  usePythonBackend: false,
  pythonSimOverlay: null,
  activePreset: 'prr6_pos',
};

let pendingPythonTimer = null;
let sceneApp = null;
let workspace = null;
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

// A recording in progress: the trace is integrated in chunks, one per animation frame, and the
// time-trace plot fills from left to right with it, over the whole duration, until it is complete or
// stopped; then the plot stays frozen on the recorded trace until the live trace is resumed.
const recording = { rec: null, frame: 0, chunk: 0 };
// what the time-trace plot shows: 'live' (the running trace), 'paused' (the live trace, frozen),
// 'recording' (filling with the recording) or 'recorded' (the finished recording, frozen)
const traceView = { mode: 'live' };
const TRACE_POINTS = 1400;   // buckets of the recorded trace drawn (a min and a max per bucket)

/** A recorded trace (or the part recorded so far) as plot points: a min and a max of x and y per
 *  bucket, in ms and nm, so that a long trace keeps its envelope. */
function bucketTrace(rec, count) {
  const per = Math.max(1, Math.ceil(count / TRACE_POINTS));
  const ts = [], xs = [], ys = [];
  for (let b = 0; b < count; b += per) {
    const e = Math.min(count, b + per);
    let xlo = Infinity, xhi = -Infinity, ylo = Infinity, yhi = -Infinity;
    for (let i = b; i < e; i++) {
      const x = rec.x[i], y = rec.y[i];
      if (x < xlo) xlo = x; if (x > xhi) xhi = x;
      if (y < ylo) ylo = y; if (y > yhi) yhi = y;
    }
    const t0 = b * rec.dt * 1e3, t1 = (e - 1) * rec.dt * 1e3;
    if (per === 1) { ts.push(t0); xs.push(xlo * 1e9); ys.push(ylo * 1e9); continue; }
    ts.push(t0, t1);
    xs.push(xlo * 1e9, xhi * 1e9);
    ys.push(ylo * 1e9, yhi * 1e9);
  }
  return { ts, xs, ys };
}

/** The vertical range of a recorded trace: four of its larger standard deviations either side. */
function traceSigma_nm(rec) {
  const tr = rec.trap;
  const kB = 1.380649e-23;
  return Math.max(Math.sqrt((kB * tr.TeffX) / (tr.m * tr.Ox * tr.Ox)), Math.sqrt((kB * tr.TeffY) / (tr.m * tr.Oy * tr.Oy))) * 1e9;
}

/** The time-trace plot of the recording in progress: it fills out the whole duration as it grows. */
function recordingTracesPanel() {
  const rec = recording.rec;
  const { ts, xs, ys } = bucketTrace(rec, rec.count);
  const sig = traceSigma_nm(rec);
  return {
    title: `● RECORDING · x(t), y(t) · ${(rec.count * rec.dt).toFixed(3)} of ${rec.duration_s.toFixed(2)} s`,
    xLabel: 'Time (ms)',
    yLabel: 'Displacement (nm)',
    hoverUnit: 'ms',
    logY: false,
    zeroLine: true,
    symmetricY: true,
    yMin: -4 * sig,
    yMax: 4 * sig,
    xMin: 0,
    xMax: rec.duration_s * 1e3,
    xs: ts.length ? ts : [0, 0],
    refs: [],
    series: [
      { ys: xs.length ? xs : [0, 0], label: 'x(t)', colorIndex: 0, lineWidth: 1.4 },
      { ys: ys.length ? ys : [0, 0], label: 'y(t)', colorIndex: 1, lineWidth: 1.4 },
    ],
  };
}

/** The finished recording, frozen on the time-trace plot until the live trace is resumed. */
function recordedTracesPanel() {
  const rec = sdeState.recordedTrace;
  const { ts, xs, ys } = bucketTrace(rec, rec.num_samples);
  const sig = traceSigma_nm(rec);
  return {
    title: `■ RECORDED · x(t), y(t) · ${rec.duration_s.toFixed(3)} s at ${(rec.fs_Hz / 1e6).toFixed(1)} MHz (frozen)`,
    xLabel: 'Time (ms)',
    yLabel: 'Displacement (nm)',
    hoverUnit: 'ms',
    logY: false,
    zeroLine: true,
    symmetricY: true,
    yMin: -4 * sig,
    yMax: 4 * sig,
    xs: ts,
    refs: [],
    series: [
      { ys: xs, label: 'x(t)', colorIndex: 0, lineWidth: 1.4 },
      { ys: ys, label: 'y(t)', colorIndex: 1, lineWidth: 1.4 },
    ],
  };
}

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
    // a stopped recording may be too short for the chosen number of segments
    num_segments: Math.max(1, Math.min(sdeState.num_segments, Math.floor(rec.num_samples / 256))),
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

function buildPanels(spectra, simDots) {
  const tel = spectra.telemetry;
  const p = state.params;
  const refs = [
    { x: tel.fz_kHz, label: 'Ω_z' },
    { x: tel.fy_kHz, label: 'Ω_y' },
    { x: tel.fx_kHz, label: 'Ω_x' },
  ];
  const panels = {};

  const psdSeries = [
    { ys: spectra.Sxx, label: 'Sxx', colorIndex: 0 },
    { ys: spectra.Syy, label: 'Syy', colorIndex: 1 },
    { ys: spectra.Szz, label: 'Szz', colorIndex: 3, dashed: true, lineWidth: 2.0 },
  ];
  if (state.showSimulated && simDots) {
    const lbl = sdeState.estimateOverlay ? `estimate (${sdeState.window}, K=${sdeState.estimateOverlay.meta.num_segments_to_average})` : 'simulated';
    psdSeries.push({ xs: simDots.f_kHz, ys: simDots.Sxx, label: `${lbl} Sxx`, key: 'sim Sxx', colorIndex: 0, dots: true });
    psdSeries.push({ xs: simDots.f_kHz, ys: simDots.Syy, label: `${lbl} Syy`, key: 'sim Syy', colorIndex: 1, dots: true });
  }
  panels.psd = {
    title: 'MOTIONAL SPECTRA · Sxx, Syy, Szz (one-sided)',
    xLabel: 'ω / 2π (kHz)',
    yLabel: 'PSD (m²/Hz)',
    hoverUnit: 'kHz',
    logY: true,
    xs: spectra.f_kHz,
    refs,
    floorValue: p.detection_floor,
    series: psdSeries,
  };

  const cSeries = [
    { ys: spectra.Cxy, label: 'Cxy (co-spectrum)', colorIndex: 2 },
    { ys: spectra.Qxy, label: 'Qxy (quadrature)', colorIndex: 4, dashed: true, lineWidth: 2.0 },
  ];
  if (state.showSimulated && simDots) {
    cSeries.push({ xs: simDots.f_kHz, ys: simDots.Cxy, label: 'simulated Cxy', key: 'sim Cxy', colorIndex: 2, dots: true });
  }
  panels.cross = {
    title: `DIRECTIONAL CROSS-SPECTRUM · ψ = ${p.psi_deg >= 0 ? '+' : ''}${p.psi_deg.toFixed(1)}°, β = ${p.beta.toFixed(2)}`,
    xLabel: 'ω / 2π (kHz)',
    yLabel: 'Cxy (m²/Hz)',
    hoverUnit: 'kHz',
    logY: false,
    zeroLine: true,
    symmetricY: true,
    xs: spectra.f_kHz,
    refs,
    series: cSeries,
  };

  panels.optical = {
    title: 'BALANCED DETECTOR · photocurrent spectra (shot-noise units)',
    xLabel: 'ω / 2π (kHz)',
    yLabel: 'S_opt (shot-noise units)',
    hoverUnit: 'kHz',
    logY: true,
    xs: spectra.f_kHz,
    refs,
    floorValue: 1.0,
    series: [
      { ys: spectra.S_opt_x, label: 'x arm', colorIndex: 0, fill: true },
      { ys: spectra.S_opt_y, label: 'y arm', colorIndex: 1 },
      { ys: spectra.S_opt_z, label: 'z arm', colorIndex: 3, dashed: true, lineWidth: 2.0 },
    ],
  };

  if (recording.rec) {
    panels.traces = recordingTracesPanel();
    return panels;
  }
  if (traceView.mode === 'recorded' && sdeState.recordedTrace) {
    panels.traces = recordedTracesPanel();
    return panels;
  }
  panels.traces = {
    title: traceView.mode === 'paused' ? '❚❚ PAUSED · LIVE STOCHASTIC TIME TRACES · x(t), y(t)' : '● LIVE STOCHASTIC TIME TRACES · x(t), y(t)',
    xLabel: 'Time (ms)',
    yLabel: 'Displacement (nm)',
    hoverUnit: 'ms',
    logY: false,
    zeroLine: true,
    symmetricY: true,
    yMin: -1.0,
    yMax: 1.0,
    xs: liveTraceState.t_ms,
    refs: [],
    series: [
      { ys: liveTraceState.x_nm, label: 'x(t)', colorIndex: 0, lineWidth: 2.2 },
      { ys: liveTraceState.y_nm, label: 'y(t)', colorIndex: 1, lineWidth: 2.2 },
    ],
  };
  return panels;
}

function buildBase(spectra) {
  const tel = spectra.telemetry;
  const engineTag = spectra.engine === 'python-levisim' ? 'PYTHON LEVISIM' : 'BROWSER PHYSICS';
  const untrapped = tel.trapped === false;
  const zEqStr = tel.z_eq_nm != null ? `${tel.z_eq_nm.toFixed(1)} nm` : 'escaped';
  return {
    title: 'LEVISIM · FREE-SPACE OPTICAL TWEEZER (Trap)',
    spectrogramResetKey: '',
    statusText: untrapped ? 'UNTRAPPED (BLOWOUT)' : engineTag,
    statusColor: untrapped ? '#ef4444' : (spectra.engine === 'python-levisim' ? '#fbbf24' : '#10b981'),
    footer:
      `Ω_x=${tel.fx_kHz.toFixed(1)} kHz  Ω_y=${tel.fy_kHz.toFixed(1)} kHz  Ω_z=${tel.fz_kHz.toFixed(1)} kHz  |  ` +
      `T_{eff,x}=${tel.T_eff_x_K.toFixed(2)} K  T_{eff,y}=${tel.T_eff_y_K.toFixed(2)} K  |  γ_xy=${tel.coherence_xy.toFixed(2)}  |  z_eq=${zEqStr}`,
  };
}

function renderMonitor(spectra, simDots, opts = {}) {
  workspace.render(buildBase(spectra), buildPanels(spectra, simDots), opts);
}

/**
 * Keeps the three mechanical lines inside the plotted frequency window: when a slider moves one
 * of them to the edge or out of it (or leaves the window far wider than the lines need), the
 * window is re-centred on them. Returns true when it changed.
 */
function trackFrequencyWindow(tel) {
  const lines = [tel.fx_kHz, tel.fy_kHz, tel.fz_kHz].filter(f => Number.isFinite(f) && f > 0);
  if (!lines.length) return false;
  const lo = Math.min(...lines);
  const hi = Math.max(...lines);
  const p = state.params;
  const span = p.f_max_kHz - p.f_min_kHz;
  const wantMin = Math.max(1, Math.floor(lo * 0.4));
  const wantMax = Math.max(wantMin + 10, Math.ceil((hi * 1.4) / 10) * 10);
  const inside = lo > p.f_min_kHz + 0.03 * span && hi < p.f_max_kHz - 0.08 * span;
  const tooWide = span > 3.0 * (wantMax - wantMin);
  if (inside && !tooWide) return false;
  p.f_min_kHz = wantMin;
  p.f_max_kHz = wantMax;
  return true;
}

function updateTelemetryDOM(tel) {
  document.getElementById('ro-fx').textContent = `${tel.fx_kHz.toFixed(2)} kHz`;
  document.getElementById('ro-fy').textContent = `${tel.fy_kHz.toFixed(2)} kHz`;
  document.getElementById('ro-fz').textContent = `${tel.fz_kHz.toFixed(2)} kHz`;
  document.getElementById('ro-tx').textContent = tel.T_eff_x_K < 0.01 ? `${(tel.T_eff_x_K * 1e3).toFixed(2)} mK` : `${tel.T_eff_x_K.toFixed(2)} K`;
  document.getElementById('ro-ty').textContent = tel.T_eff_y_K < 0.01 ? `${(tel.T_eff_y_K * 1e3).toFixed(2)} mK` : `${tel.T_eff_y_K.toFixed(2)} K`;
  document.getElementById('ro-gth').textContent = tel.gamma_th_Hz < 0.1 ? `${(tel.gamma_th_Hz * 1e3).toFixed(2)} mHz` : `${tel.gamma_th_Hz.toFixed(2)} Hz`;
  document.getElementById('ro-coh').textContent = tel.coherence_xy.toFixed(3);
  document.getElementById('ro-zeq').textContent = tel.z_eq_nm != null ? `${tel.z_eq_nm.toFixed(1)} nm` : 'escaped';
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

/**
 * Live time traces are integrated only while a tab or a pop-out window shows them: a 20 Hz pump
 * steps the trace and redraws. Also keeps the "Traces" button in step with the active tab.
 */
function syncTraceTimer() {
  if (!workspace) return;
  const active = workspace.isPanelVisible('traces');
  liveTraceState.enabled = active;
  const btnTraces = document.getElementById('btn-traces');
  if (btnTraces) {
    const onTab = workspace.activePanelIds().includes('traces');
    btnTraces.textContent = onTab ? 'Traces: ON' : 'Traces: OFF';
    btnTraces.classList.toggle('active', onTab);
  }
  if (active && !liveTraceTimer) {
    liveTraceTimer = setInterval(() => {
      if (!lastSpectra || traceView.mode !== 'live') return;   // paused, recording or recorded: frozen
      stepLiveTrace(lastSpectra);
      const simDots = sdeState.estimateOverlay || state.pythonSimOverlay || (state.showSimulated ? generateSyntheticEstimate(lastSpectra, 40, 2026) : null);
      renderMonitor(lastSpectra, simDots, { skipSpectrogramPush: true });
    }, 55);
  } else if (!active && liveTraceTimer) {
    clearInterval(liveTraceTimer);
    liveTraceTimer = null;
  }
}

function recomputeAndRender() {
  // Always update instantaneously at 60 FPS with exact JS physics first
  let spectra = computeTweezerSpectraJS(state.params);
  if (trackFrequencyWindow(spectra.telemetry)) {
    spectra = computeTweezerSpectraJS(state.params);
    if (sdeState.recordedTrace) recomputeRecordedEstimate();   // the estimate is cut to the window
  }
  lastSpectra = spectra;
  const simDots = sdeState.estimateOverlay || state.pythonSimOverlay || (state.showSimulated ? generateSyntheticEstimate(spectra, 40, 2026) : null);

  sceneApp.syncVisuals(state.params, spectra.telemetry);
  renderMonitor(spectra, simDots);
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
        renderMonitor(pySpectra, pyDots);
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
        badge.textContent = 'Physics: Python levisim + browser';
        badge.classList.add('python');
        if (rkBtn) rkBtn.style.display = 'inline-flex';
        recomputeAndRender();
      }
    }
  } catch (_) {
    // Pure static GitHub Pages mode: the physics runs in the browser only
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
  workspace = new PlotWorkspace({
    labKey: 'free_space_tweezer',
    monitor: sceneApp.monitor,
    catalog: PLOT_CATALOG,
    defaultTabs: DEFAULT_TABS,
    onLayoutChange: () => syncTraceTimer(),
  });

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
    btn.dataset.preset = key;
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

  // "Traces" button: adds the live time traces to the active tab, or takes them off it
  const btnTraces = document.getElementById('btn-traces');
  if (btnTraces) {
    btnTraces.addEventListener('click', () => {
      if (!workspace.togglePanel('traces') && !workspace.activePanelIds().includes('traces')) {
        workspace.ensureVisible('traces');   // the tab was full: the traces take the last slot
      }
      recomputeAndRender();
    });
  }
  syncTraceTimer();

  // The time trace's own controls: what the plot shows (live, paused, recording, recorded), a pause
  // button for the live trace, and a button back to the live trace after a recording
  const traceMode = document.getElementById('trace-mode');
  const btnTracePause = document.getElementById('btn-trace-pause');
  const btnTraceLive = document.getElementById('btn-trace-live');
  const traceProgress = document.getElementById('trace-progress');
  const TRACE_MODE_TEXT = { live: '● Live', paused: '❚❚ Paused', recording: '● Recording', recorded: '■ Recorded (frozen)' };
  const setTraceView = (mode) => {
    traceView.mode = mode;
    if (traceMode) { traceMode.textContent = TRACE_MODE_TEXT[mode]; traceMode.dataset.mode = mode; }
    if (btnTracePause) {
      btnTracePause.disabled = mode === 'recording' || mode === 'recorded';
      btnTracePause.textContent = mode === 'paused' ? '▶ Resume' : '❚❚ Pause';
      btnTracePause.title = mode === 'paused' ? 'Let the live trace run again' : 'Freeze the live trace where it is';
    }
    if (btnTraceLive) btnTraceLive.hidden = mode !== 'recorded';
    if (traceProgress) traceProgress.hidden = mode !== 'recording';
    if (lastSpectra) {
      const simDots = sdeState.estimateOverlay || state.pythonSimOverlay || (state.showSimulated ? generateSyntheticEstimate(lastSpectra, 40, 2026) : null);
      renderMonitor(lastSpectra, simDots, { skipSpectrogramPush: true });
    }
  };
  if (btnTracePause) btnTracePause.addEventListener('click', () => setTraceView(traceView.mode === 'paused' ? 'live' : 'paused'));
  if (btnTraceLive) btnTraceLive.addEventListener('click', () => setTraceView('live'));
  setTraceView('live');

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
  const btnStop = document.getElementById('btn-stop-trace');
  const setRecordingButtons = (on) => {
    if (btnRecord) btnRecord.disabled = on;
    if (btnStop) {
      btnStop.disabled = !on;
      btnStop.classList.toggle('active', on);
    }
  };

  // ends the recording, complete or stopped, and estimates the spectra from what was recorded
  const finishRecording = () => {
    const rec = recording.rec;
    if (!rec) return;
    cancelAnimationFrame(recording.frame);
    recording.rec = null;
    setRecordingButtons(false);
    const n = rec.count;
    if (n < 4096) {
      if (recStatus) recStatus.textContent = 'Stopped: too short to estimate';
      setTraceView('live');
      recomputeAndRender();
      return;
    }
    sdeState.recordedTrace = { ...rec, x: rec.x.subarray(0, n), y: rec.y.subarray(0, n), num_samples: n, duration_s: n * rec.dt };
    // the time-trace plot freezes on the finished recording until 'Resume live trace'
    setTraceView('recorded');
    state.showSimulated = true;
    document.getElementById('chk-sim').checked = true;
    recomputeRecordedEstimate();
    if (recStatus) recStatus.textContent = `${rec.done ? 'Recorded' : 'Stopped at'} ${(n * rec.dt).toFixed(3)} s · ${(n / 1e3).toFixed(0)}k pts`;
    recomputeAndRender();
  };

  const recordFrame = () => {
    const rec = recording.rec;
    if (!rec) return;
    rec.step(recording.chunk);
    if (recStatus) recStatus.textContent = `Recording ${(rec.count * rec.dt).toFixed(3)} / ${rec.duration_s.toFixed(2)} s`;
    if (traceProgress) traceProgress.value = rec.count / rec.num_samples;
    if (lastSpectra) {
      const simDots = sdeState.estimateOverlay || state.pythonSimOverlay || (state.showSimulated ? generateSyntheticEstimate(lastSpectra, 40, 2026) : null);
      renderMonitor(lastSpectra, simDots, { skipSpectrogramPush: true });
    }
    if (rec.done) finishRecording();
    else recording.frame = requestAnimationFrame(recordFrame);
  };

  if (btnRecord) {
    btnRecord.addEventListener('click', () => {
      if (recording.rec) return;
      const rec = createFreeSpaceTraceRecorder(state.params, {
        duration_s: sdeState.duration_s,
        fs_Hz: sdeState.fs_Hz,
        seed: (Date.now() & 0xffffff) || 2026,
      });
      recording.rec = rec;
      // the recording runs over a few seconds of the wall clock, so that the trace can be watched
      const wallSeconds = Math.min(6, Math.max(2, 20 * rec.duration_s));
      recording.chunk = Math.max(1, Math.ceil(rec.num_samples / (60 * wallSeconds)));
      setRecordingButtons(true);
      setTraceView('recording');
      // the time-trace plot comes into view on the monitor while recording
      if (!workspace.isPanelVisible('traces')) {
        if (!workspace.togglePanel('traces') && !workspace.activePanelIds().includes('traces')) workspace.ensureVisible('traces');
        syncTraceTimer();
      }
      recording.frame = requestAnimationFrame(recordFrame);
    });
  }
  if (btnStop) btnStop.addEventListener('click', finishRecording);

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
  window.__LEVISIM_TWEEZER__ = { state, workspace, sdeState, liveTraceState, sceneApp, recomputeAndRender };
  publishLab({
    key: 'free_space_tweezer', state, workspace, sceneApp, recomputeAndRender, syncSlidersFromState,
    compute: computeTweezerSpectraJS,
  });

  syncSlidersFromState();
  recomputeAndRender();
  detectPythonBackend();
}

initUI();
