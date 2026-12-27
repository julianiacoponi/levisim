/**
 * Application controller wiring the Coherent-Scattering Cavity Three.js bench,
 * hybrid JS (60 FPS LAM + Hessenberg QR eigenvalues) / Python levisim MultiTrap backend,
 * diegetic 3D optic controls, paper presets, and the in-game RF spectrum analyzer monitor.
 */
import {
  DEFAULT_CAVITY_PARAMS,
  computeCavitySpectraJS,
} from './cavity_physics.js';
import { CoherentScatteringCavityScene } from './cavity_scene.js';
import { initSharedLabChrome } from '../shared/lab_common.js';
import { PlotWorkspace } from '../shared/plot_workspace.js';
import { publishLab } from '../shared/lab_handle.js';

const PRESETS = {
  quickstart_2x2: {
    label: 'Quickstart 2×2 (φ₂=30°)',
    params: {
      ...DEFAULT_CAVITY_PARAMS,
      mode: 'physical', num_traps: 2, delta_kHz: -450, phi_sw_pi: 0.5, phi2_deg: 30,
      theta_hom_deg: 45, theta_tw_deg: 45, f_min_kHz: 125, f_max_kHz: 165,
    },
  },
  unstable_90: {
    label: 'Unstable 2×2 (φ₂=90°)',
    params: {
      ...DEFAULT_CAVITY_PARAMS,
      mode: 'physical', num_traps: 2, delta_kHz: -450, phi_sw_pi: 0.5, phi2_deg: 90,
      theta_hom_deg: 45, theta_tw_deg: 45, f_min_kHz: 125, f_max_kHz: 165,
    },
  },
  prr5_node: {
    label: 'Pontin 2023 Node (Φ=0.5π)',
    params: {
      ...DEFAULT_CAVITY_PARAMS,
      mode: 'physical', num_traps: 1, delta_kHz: -450, phi_sw_pi: 0.5, phi2_deg: 0,
      theta_hom_deg: 45, theta_tw_deg: 45, f_min_kHz: 125, f_max_kHz: 165,
    },
  },
  prr5_cancel: {
    label: 'Pontin 2023 Cancel (Φ=0.247π)',
    params: {
      ...DEFAULT_CAVITY_PARAMS,
      mode: 'physical', num_traps: 1, delta_kHz: -450, phi_sw_pi: 0.247, phi2_deg: 0,
      theta_hom_deg: 45, theta_tw_deg: 45, f_min_kHz: 125, f_max_kHz: 165,
    },
  },
  prr5_anti: {
    label: 'Pontin 2023 Off-Node (Φ=0.15π)',
    params: {
      ...DEFAULT_CAVITY_PARAMS,
      mode: 'physical', num_traps: 1, delta_kHz: -450, phi_sw_pi: 0.15, phi2_deg: 0,
      theta_hom_deg: 45, theta_tw_deg: 45, f_min_kHz: 125, f_max_kHz: 165,
    },
  },
  // the quantum ground state by coherent scattering, from the parameters that the papers state; levisim's
  // own model gives the couplings and the steady-state phonon numbers shown under Telemetry. Delić 2020 do
  // not give the waist of the cavity: 41.1 μm is from Toroš 2021, Table I, for the same experiment
  delic2020_ground: {
    label: 'Delić 2020 · ground state (1D, measured n̄ₓ = 0.43)',
    params: {
      ...DEFAULT_CAVITY_PARAMS,
      mode: 'physical', num_traps: 1, axes_per_trap: 1,
      wavelength_nm: 1064, power_mW: 400, tweezer_waists_um: [0.67, 0.77], radius_nm: 71.5,
      finesse: 73000, L_cm: 1.07, waist_um: 41.1, delta_kHz: -315, phi_sw_pi: 0.5, phi2_deg: 0,
      theta_tw_deg: 90, theta_hom_deg: 45, pressure_mbar: 1e-6, f_min_kHz: 180, f_max_kHz: 360,
    },
  },
  // arXiv 2209.15326, main text and Methods. The paper's x axis, along the polarisation, is levisim's y. The
  // density is that of 3.4 fg in a sphere of 143 nm, and eps_r is the square of the index 1.439
  piotrowski2023_2d: {
    label: 'Piotrowski 2023 · 2D ground state (measured n̄ = 0.83, 0.81)',
    note: 'Piotrowski 2023, with the parameters stated in the paper; y here is its x axis, along the polarisation. ' +
      'Its coupling formula gives |g|/2π = 35 kHz for y and 32 kHz for x, 2.5 and 2.1 times the 14.1 ± 2.7 and 15.4 ± 1.9 kHz ' +
      'fitted to the spectra. So the phonon numbers here, 0.22 (y) and 0.28 (x), are below the measured 0.83 ± 0.10 and 0.81 ± 0.12.',
    params: {
      ...DEFAULT_CAVITY_PARAMS,
      mode: 'physical', num_traps: 1, axes_per_trap: 2,
      wavelength_nm: 1550, power_mW: 1200, tweezer_waists_um: [0.856, 1.023], radius_nm: 71.5, density: 2221, eps_r: 2.0707,
      finesse: 70000, L_cm: 0.64, waist_um: 48, delta_kHz: -232, phi_sw_pi: 0.5, phi2_deg: 0,
      theta_tw_deg: 45, theta_hom_deg: 45, pressure_mbar: 5e-9, f_min_kHz: 170, f_max_kHz: 320,
    },
  },
  prr8_4p: {
    label: 'Iacoponi 2026 · 4-Bead Comb',
    params: {
      ...DEFAULT_CAVITY_PARAMS,
      mode: 'comb', num_traps: 4, delta_kHz: -450, phi2_deg: 0,
      comb_mid_kHz: 300, comb_span_kHz: 100, comb_g_kHz: -40,
      f_min_kHz: 140, f_max_kHz: 380, num_points: 280,
    },
  },
  prr8_8p: {
    label: 'Iacoponi 2026 · 8-Bead Comb',
    params: {
      ...DEFAULT_CAVITY_PARAMS,
      mode: 'comb', num_traps: 8, delta_kHz: -450, phi2_deg: 0,
      comb_mid_kHz: 300, comb_span_kHz: 100, comb_g_kHz: -40,
      f_min_kHz: 100, f_max_kHz: 400, num_points: 260,
    },
  },
};

// Every plot the monitor can show; the user arranges any of them into tabs (plot_workspace.js)
const PLOT_CATALOG = [
  { id: 'optical', label: 'Cavity output S_hh, S_het (shot-noise units)', short: 'Optical' },
  { id: 'motional', label: 'Motional spectra, all axes', short: 'Motional' },
  { id: 'motional_x', label: 'Motional spectra, x axes only', short: 'Motional x' },
  { id: 'motional_y', label: 'Motional spectra, y axes only', short: 'Motional y' },
  { id: 'motional_z', label: 'Motional spectra, z axes only', short: 'Motional z', hint: 'needs three axes per particle' },
  { id: 'cross', label: 'Cross-spectrum Re S_x1y1', short: 'Cross x1y1' },
  { id: 'eigen', label: 'Drift eigenvalues λ (stability map)', short: 'Eigenvalues' },
];
const DEFAULT_TABS = [
  { panels: ['optical', 'motional'] },
  { panels: ['cross'] },
  { panels: ['eigen', 'motional'] },
];

const state = {
  params: {
    ...PRESETS.quickstart_2x2.params,
    axes_per_trap: 2,
    auto_freq: true,
    phi_deg_list: [0, 30],
    theta_deg_list: [45, 45],
  },
  backendAvailable: false,
  usePythonBackend: false,
  activePreset: 'quickstart_2x2',
};

function ensurePerTweezerArrays() {
  const n = state.params.num_traps;
  // the phases of tweezers that have none yet; in the comb the tweezers are in phase
  const others = state.params.mode === 'comb' ? [0, 0, 0, 0, 0, 0] : [20, 30, 40, 50, 60, 70];
  const defPhis = [0, state.params.phi2_deg, ...others];
  if (!Array.isArray(state.params.phi_deg_list)) state.params.phi_deg_list = [];
  if (!Array.isArray(state.params.theta_deg_list)) state.params.theta_deg_list = [];
  while (state.params.phi_deg_list.length < n) {
    state.params.phi_deg_list.push(defPhis[state.params.phi_deg_list.length % defPhis.length]);
  }
  while (state.params.theta_deg_list.length < n) {
    state.params.theta_deg_list.push(state.params.theta_tw_deg);
  }
  state.params.phi_deg_list = state.params.phi_deg_list.slice(0, n);
  state.params.theta_deg_list = state.params.theta_deg_list.slice(0, n);
}

function renderPerTweezerControls() {
  const box = document.getElementById('per-tweezer-controls');
  if (!box) return;
  ensurePerTweezerArrays();
  const n = state.params.num_traps;
  box.innerHTML = '';
  for (let i = 0; i < n; i++) {
    const row = document.createElement('div');
    row.className = 'readout-card';
    row.style.padding = '6px 8px';
    const phiVal = state.params.phi_deg_list[i];
    const thVal = state.params.theta_deg_list[i];
    row.innerHTML = `
      <div style="display:flex;justify-content:space-between;align-items:center;font-family:var(--mono);font-size:calc(10.5px * var(--ui-text, 1));margin-bottom:4px;">
        <span style="color:var(--text-strong);font-weight:700;">Tweezer ${i + 1}</span>
        <span style="color:var(--accent);" id="pt-lbl-${i}">φ=${phiVal.toFixed(0)}° · θ=${thVal.toFixed(0)}°</span>
      </div>
      <div style="display:grid;grid-template-columns:1fr 1fr;gap:6px;align-items:center;">
        <label style="font-size:calc(10px * var(--ui-text, 1));color:var(--muted);">φ<sub>${i + 1}</sub>
          <input type="range" min="0" max="360" step="1" value="${phiVal}" data-pt-phi="${i}" style="width:100%;height:4px;accent-color:var(--accent);" />
        </label>
        <label style="font-size:calc(10px * var(--ui-text, 1));color:var(--muted);">θ<sub>${i + 1}</sub>
          <input type="range" min="5" max="90" step="1" value="${thVal}" data-pt-theta="${i}" style="width:100%;height:4px;accent-color:var(--emerald);" />
        </label>
      </div>
    `;
    box.appendChild(row);
  }
  box.querySelectorAll('[data-pt-phi]').forEach(el => {
    el.addEventListener('input', (ev) => {
      const idx = parseInt(ev.target.dataset.ptPhi, 10);
      const val = parseFloat(ev.target.value);
      state.params.phi_deg_list[idx] = val;
      if (idx === 1) {
        state.params.phi2_deg = val;
        const sl2 = document.getElementById('sl-phi2');
        const v2 = document.getElementById('val-phi2');
        if (sl2) sl2.value = val;
        if (v2) v2.textContent = `${val.toFixed(1)}°`;
      }
      const lbl = document.getElementById(`pt-lbl-${idx}`);
      if (lbl) lbl.textContent = `φ=${val.toFixed(0)}° · θ=${state.params.theta_deg_list[idx].toFixed(0)}°`;
      recomputeAndRender();
    });
  });
  box.querySelectorAll('[data-pt-theta]').forEach(el => {
    el.addEventListener('input', (ev) => {
      const idx = parseInt(ev.target.dataset.ptTheta, 10);
      const val = parseFloat(ev.target.value);
      state.params.mode = 'physical';
      state.params.theta_deg_list[idx] = val;
      if (idx === 0) state.params.theta_tw_deg = val;
      const lbl = document.getElementById(`pt-lbl-${idx}`);
      if (lbl) lbl.textContent = `φ=${state.params.phi_deg_list[idx].toFixed(0)}° · θ=${val.toFixed(0)}°`;
      syncSlidersFromState();
      recomputeAndRender();
    });
  });
}

/** Turns the polarisation of every tweezer to `deg` */
function setPolarisation(deg) {
  state.params.mode = 'physical';
  state.params.theta_tw_deg = deg;
  ensurePerTweezerArrays();
  state.params.theta_deg_list = state.params.theta_deg_list.map(() => deg);
  renderPerTweezerControls();
}

/** Sets the phase φ₂ of the second tweezer */
function setSecondPhase(deg) {
  state.params.phi2_deg = deg;
  ensurePerTweezerArrays();
  if (state.params.phi_deg_list.length > 1) state.params.phi_deg_list[1] = deg;
  renderPerTweezerControls();
}

let pendingPythonTimer = null;
let fetchSeq = 0;
let fetchAbort = null;
let sceneApp = null;
let workspace = null;

function clamp(v, lo, hi) {
  return Math.max(lo, Math.min(hi, v));
}

/** `value` with its unit, or a dash where the model has no such number; `sign` '+' marks positive numbers */
function fixed(value, digits, unit, sign = '') {
  return Number.isFinite(value) ? `${value >= 0 ? sign : ''}${value.toFixed(digits)}${unit}` : '—';
}

/** How an unstable system is lost: the growth rate, or the axis along which the static cavity field empties the trap */
function instability(tel) {
  if (tel.static_unstable) return `pushed out along ${tel.static_unstable_axes.join(', ')}`;
  return fixed(tel.max_growth_rate, 0, ' /s', '+');
}

/**
 * Standing-wave phase Φ/π at which the cavity-mediated and the direct coupling of x and y cancel, for one particle in
 * the plane: tan²Φ = -2 f(Δ)/(f(Ω - Δ) - f(Ω + Δ)), with f(d) = d/(d² + κ²/4) and the mean Ω of Ω_x and Ω_y; the first
 * goes as sin²Φ, the second as cos²Φ. null where they do not cancel.
 */
function cancellingPhase(tel) {
  const [x, y] = ['x1', 'y1'].map(label => tel.dimensions.find(d => d.label === label));
  if (state.params.mode === 'comb' || state.params.num_traps !== 1 || !x || !y) return null;
  const mean = (x.omega_kHz + y.omega_kHz) / 2;
  const f = (d) => d / (d * d + (tel.kappa_kHz * tel.kappa_kHz) / 4);
  const tan2 = (-2 * f(tel.delta_kHz)) / (f(mean - tel.delta_kHz) - f(mean + tel.delta_kHz));
  return tan2 > 0 ? Math.atan(Math.sqrt(tan2)) / Math.PI : null;
}

function buildPanels(spectra) {
  const tel = spectra.telemetry;
  const p = state.params;
  const dims = (tel.dimensions || []).filter(d => d.omega_kHz > 0);
  // a motion without a restoring force has no spectrum
  const emptyText = tel.static_unstable ? `no steady state: the cavity field pushes a particle out of its trap along ${tel.static_unstable_axes.join(', ')}` : '';
  const refs = dims.length <= 6
    ? dims.map(d => ({ x: d.omega_kHz, label: `Ω${d.label}` }))
    : dims.filter((_, i) => i % 2 === 0).map(d => ({ x: d.omega_kHz, label: '' }));
  const panels = {};

  panels.optical = {
    title: `CAVITY OUTPUT · θ_hom = ${p.theta_hom_deg.toFixed(0)}° (shot-noise units, 1 = shot noise)`,
    xLabel: 'ω / 2π (kHz)',
    yLabel: 'S_opt (shot-noise units)',
    hoverUnit: 'kHz',
    logY: true,
    xs: spectra.f_kHz,
    refs,
    emptyText,
    floorValue: 1.0,
    series: [
      { ys: spectra.S_hh, label: 'S_hh (homodyne)', colorIndex: 0, fill: true },
      { ys: spectra.S_het, label: 'S_het (heterodyne)', colorIndex: 1, dashed: true, lineWidth: 2.2 },
    ],
  };

  const posLabels = Object.keys(spectra.S_pos || {});
  const motional = (labels, title) => ({
    title,
    xLabel: 'ω / 2π (kHz)',
    yLabel: 'S_qq (q²/Hz)',
    hoverUnit: 'kHz',
    logY: true,
    xs: spectra.f_kHz,
    refs,
    emptyText,
    series: labels.map((lbl) => ({
      ys: spectra.S_pos[lbl],
      label: `S_${lbl}${lbl}`,
      colorIndex: posLabels.indexOf(lbl),
      lineWidth: posLabels.indexOf(lbl) < 2 ? 2.6 : 2.0,
    })),
  });
  if (posLabels.length) panels.motional = motional(posLabels, 'HYBRIDISED MOTIONAL SPECTRA (zero-point units)');
  for (const axis of ['x', 'y', 'z']) {
    const labels = posLabels.filter(lbl => lbl.startsWith(axis));
    if (labels.length) panels[`motional_${axis}`] = motional(labels, `MOTIONAL SPECTRA · ${axis} axes (zero-point units)`);
  }

  if (spectra.S_x1y1_re && posLabels.includes('x1') && posLabels.includes('y1')) {
    const cancels = cancellingPhase(tel);
    panels.cross = {
      title: p.mode === 'comb'
        ? 'CROSS-SPECTRUM Re S_x1y1(ω) (comb mode)'
        : `CROSS-SPECTRUM Re S_x1y1(ω) at Φ = ${p.phi_sw_pi.toFixed(3)}π`
          + (cancels === null ? '' : ` (cancels near ${cancels.toFixed(3)}π)`),
      xLabel: 'ω / 2π (kHz)',
      yLabel: 'Re S_x1y1 (q²/Hz)',
      hoverUnit: 'kHz',
      logY: false,
      zeroLine: true,
      symmetricY: true,
      xs: spectra.f_kHz,
      refs,
      emptyText,
      series: [{ ys: spectra.S_x1y1_re, label: 'Re S_x1y1', colorIndex: 2 }],
    };
  }

  // Mechanical eigenvalues of the drift matrix in the complex plane: a mode right of Re λ = 0 grows
  const eigs = spectra.mech_eigenvalues || [];
  if (eigs.length) {
    const stable = eigs.filter(e => !(e.re > 1e-4));
    const unstable = eigs.filter(e => e.re > 1e-4);
    const span = Math.max(1, ...eigs.map(e => Math.abs(e.re)));
    const series = [{ xs: stable.map(e => e.re), ys: stable.map(e => Math.abs(e.im)), label: 'damped modes', colorIndex: 2, dots: true }];
    if (unstable.length) {
      series.push({ xs: unstable.map(e => e.re), ys: unstable.map(e => Math.abs(e.im)), label: 'growing modes', color: '#ef4444', colorLight: '#dc2626', dots: true, markerSize: 5.6 });
    }
    panels.eigen = {
      title: 'DRIFT EIGENVALUES λ · mechanical modes',
      xLabel: 'Re λ (s⁻¹): growth rate',
      yLabel: 'Im λ / 2π (kHz)',
      logY: false,
      // always show a strip of the unstable half-plane, so that the boundary is in view
      xMin: -0.05 * span,
      xMax: 0.25 * span,
      shadeX: { from: 0, label: 'Re λ > 0: unstable' },
      series,
    };
  }
  return panels;
}

function buildBase(spectra) {
  const tel = spectra.telemetry;
  const p = state.params;
  const stableTxt = tel.is_stable
    ? (spectra.engine === 'python-levisim' ? 'STABLE · PYTHON' : 'STABLE')
    : `UNSTABLE (${instability(tel)})`;
  const axN = p.axes_per_trap || 2;
  const modeTag = p.mode === 'comb' ? `${p.num_traps}×${axN} COMB` : `${p.num_traps}×${axN} MultiTrap`;
  return {
    title: `LEVISIM · COHERENT SCATTERING CAVITY (${modeTag})`,
    spectrogramResetKey: `${p.mode}|${p.num_traps}|${axN}`,
    statusText: stableTxt,
    statusColor: tel.is_stable ? '#10b981' : '#ef4444',
    footer:
      `Δ/2π=${tel.delta_kHz.toFixed(0)} kHz  κ/2π=${tel.kappa_kHz.toFixed(0)} kHz  |  ` +
      `gx1=${fixed(tel.gx1_kHz, 1, ' kHz')}  gxy=${fixed(tel.gxy1_kHz, 2, ' kHz')}  |  ` +
      `Φ=${p.phi_sw_pi.toFixed(3)}π  φ₂=${p.phi2_deg.toFixed(0)}°  |α|²=${tel.n_cav.toExponential(1)}`,
  };
}

function renderMonitor(spectra, opts = {}) {
  workspace.render(buildBase(spectra), buildPanels(spectra), opts);
}

function updateTelemetryDOM(tel) {
  const stabEl = document.getElementById('ro-stable');
  stabEl.textContent = tel.is_stable ? 'STABLE' : `UNSTABLE (${instability(tel)})`;
  stabEl.className = 'readout-v ' + (tel.is_stable ? 'good' : 'bad');

  // the motions of the first particle that the model has: x, y and z, or fewer
  const has = (label) => tel.dimensions.some(d => d.label === label);
  document.getElementById('ro-kappa').textContent = `${tel.kappa_kHz.toFixed(1)} kHz`;
  document.getElementById('ro-gx').textContent = fixed(tel.gx1_kHz, 2, ' kHz');
  document.getElementById('ro-gy').textContent = has('y1') ? fixed(tel.gy1_kHz, 2, ' kHz') : '—';
  document.getElementById('ro-gxy').textContent = has('y1') ? fixed(tel.gxy1_kHz, 2, ' kHz') : '—';
  document.getElementById('ro-ncav').textContent = tel.n_cav.toExponential(2);
  const phon = document.getElementById('ro-phonons');
  if (phon) {
    const occ = tel.occupations;
    const mine = occ ? Object.entries(occ).filter(([k]) => /^[xyz]1$/.test(k)) : [];
    const fmt = (v) => (v < 100 ? v.toFixed(2) : v.toExponential(1));
    phon.textContent = mine.length ? mine.map(([k, v]) => `${k[0]}₁ ${fmt(v)}`).join(' · ') : '—';
    const ground = mine.some(([, v]) => v < 1);
    phon.className = 'readout-v' + (ground ? ' good' : '');
    phon.title = ground ? 'Below one phonon: the motional quantum ground state' : '';
  }
  const tilt = has('y1') && !tel.static_unstable ? tel.mode_angle_deg : NaN;
  document.getElementById('ro-rot').textContent = fixed(tilt, 2, '°', '+');
  document.getElementById('ro-growth').textContent = fixed(tel.max_growth_rate, 1, ' /s', '+');

  const banner = document.getElementById('stability-pill');
  if (banner) {
    banner.textContent = tel.is_stable ? 'Stable Steady State' : `Unstable (${tel.static_unstable ? '' : 'Re λ = '}${instability(tel)})`;
    banner.className = 'pill-btn ' + (tel.is_stable ? 'active' : 'warn');
  }
}

function syncSlidersFromState() {
  const p = state.params;
  const set = (id, val, labelId, text) => {
    const el = document.getElementById(id);
    if (el) el.value = val;
    const lbl = document.getElementById(labelId);
    if (lbl) lbl.textContent = text;
  };
  set('sl-delta', p.delta_kHz, 'val-delta', `${p.delta_kHz >= 0 ? '+' : ''}${p.delta_kHz.toFixed(0)} kHz`);
  set('sl-finesse', p.finesse / 1000, 'val-finesse', `${(p.finesse / 1000).toFixed(0)}k`);
  set('sl-phi-sw', p.phi_sw_pi, 'val-phi-sw', `${p.phi_sw_pi.toFixed(3)}π`);
  set('sl-theta-tw', p.theta_tw_deg, 'val-theta-tw', `${p.theta_tw_deg.toFixed(1)}°`);
  set('sl-theta-hom', p.theta_hom_deg, 'val-theta-hom', `${p.theta_hom_deg.toFixed(1)}°`);
  set('sl-phi2', p.phi2_deg, 'val-phi2', `${p.phi2_deg.toFixed(1)}°`);
  set('sl-ntrap', p.num_traps, 'val-ntrap', `${p.num_traps} bead${p.num_traps > 1 ? 's' : ''}`);
  set('sl-power', p.power_mW, 'val-power', `${p.power_mW.toFixed(0)} mW`);
  set('sl-logp', Math.log10(p.pressure_mbar), 'val-logp', `${p.pressure_mbar.toExponential(1)} mbar`);
  const axN = p.axes_per_trap || 2;
  set('sel-axes', String(axN), 'val-axes', axN === 1 ? '1D (x)' : (axN === 3 ? '3D (x, y, z)' : '2D (x, y)'));
  document.getElementById('chk-recoil').checked = Boolean(p.photon_recoil);
  // the comb has given frequencies and is heated by the gas alone: these two change nothing in it
  for (const id of ['sl-power', 'chk-recoil']) {
    const control = document.getElementById(id);
    const row = control.closest('.ctrl, .toggle-row');
    control.disabled = p.mode === 'comb';
    row.style.opacity = control.disabled ? '0.45' : '';
    row.title = control.disabled ? 'Not used by the mode comb: its frequencies are given, and only the gas heats it' : '';
  }
  document.getElementById('chk-mode-vec').checked = Boolean(sceneApp ? sceneApp.showModeVectors : true);
}

/** Marks the node, and the place where the couplings of x and y cancel, beside the slider of the standing-wave phase */
function labelStandingWavePhase(tel) {
  const phi = state.params.phi_sw_pi;
  const cancels = cancellingPhase(tel);
  const place = phi >= 0.495 ? ' (node)' : (cancels !== null && Math.abs(phi - cancels) < 0.01 ? ' (cancel!)' : '');
  document.getElementById('val-phi-sw').textContent = `${phi.toFixed(3)}π${place}`;
}

function recomputeAndRender() {
  const spectra = computeCavitySpectraJS(state.params);
  sceneApp.syncVisuals(state.params, spectra.telemetry);
  renderMonitor(spectra);
  updateTelemetryDOM(spectra.telemetry);
  labelStandingWavePhase(spectra.telemetry);

  clearTimeout(pendingPythonTimer);
  if (fetchAbort) { fetchAbort.abort(); fetchAbort = null; }
  const mySeq = ++fetchSeq;
  if (state.backendAvailable && state.usePythonBackend) {
    pendingPythonTimer = setTimeout(async () => {
      const controller = new AbortController();
      fetchAbort = controller;
      try {
        const res = await fetch('/api/cavity/spectra', {
          method: 'POST',
          headers: { 'Content-Type': 'application/json' },
          body: JSON.stringify(state.params),
          signal: controller.signal,
        });
        if (!res.ok || mySeq !== fetchSeq) return;
        const pySpectra = await res.json();
        if (mySeq !== fetchSeq) return;
        renderMonitor(pySpectra, { skipSpectrogramPush: true });
        updateTelemetryDOM(pySpectra.telemetry);
      } catch (_) {
        // Stay gracefully on JS engine
      }
    }, 95);
  }
}

async function detectPythonBackend() {
  const badge = document.getElementById('engine-badge');
  try {
    const res = await fetch('/api/health');
    if (res.ok) {
      const info = await res.json();
      if (info.ok && Array.isArray(info.labs) && info.labs.includes('coherent_scattering_cavity')) {
        state.backendAvailable = true;
        state.usePythonBackend = true;
        badge.textContent = 'Physics: Python levisim + browser';
        badge.classList.add('python');
        recomputeAndRender();
      }
    }
  } catch (_) {
    // Pure static GitHub Pages mode
  }
}

function initUI() {
  const container = document.getElementById('viewport');
  const tooltip = document.getElementById('diegetic-tooltip');

  sceneApp = new CoherentScatteringCavityScene(container, tooltip, {
    onDeltaParam: (key, delta) => {
      if (key === 'delta_kHz') state.params.delta_kHz = clamp(state.params.delta_kHz + delta, -800, 300);
      if (key === 'phi_sw_pi') {
        state.params.mode = 'physical';
        state.params.phi_sw_pi = clamp(state.params.phi_sw_pi + delta, 0.04, 0.50);
      }
      if (key === 'theta_tw_deg') setPolarisation(clamp(state.params.theta_tw_deg + delta, 5, 90));
      if (key === 'theta_hom_deg') state.params.theta_hom_deg = clamp(state.params.theta_hom_deg + delta, 0, 180);
      if (key === 'phi2_deg') setSecondPhase(clamp(state.params.phi2_deg + delta, 0, 360));
      syncSlidersFromState();
      recomputeAndRender();
    },
    onDeltaLogPressure: (dLog) => {
      const lp = clamp(Math.log10(state.params.pressure_mbar) + dLog, -9, -2);
      state.params.pressure_mbar = Math.pow(10, lp);
      syncSlidersFromState();
      recomputeAndRender();
    },
    onOpenSchematic: () => { if (sharedChrome) sharedChrome.openSchematic(true); },
    // the angles at the first trap go back to shown for one trap, hidden for more, when N changes
    onModeVectorsDefault: (shown) => { const box = document.getElementById('chk-mode-vec'); if (box) box.checked = shown; },
  });
  const sharedChrome = initSharedLabChrome(sceneApp);
  // Go to ▸ Above the first trap: looking down through the top porthole on the angles at its focus
  window.levisimPlaces = (window.levisimPlaces || []).filter(pl => pl.id !== 'trap-top');
  window.levisimPlaces.push({ id: 'trap-top', label: 'Above the first trap', order: 12, run: () => sceneApp.flyToTrapTop() });
  workspace = new PlotWorkspace({
    labKey: 'coherent_scattering_cavity',
    monitor: sceneApp.monitor,
    catalog: PLOT_CATALOG,
    defaultTabs: DEFAULT_TABS,
  });

  const bindSlider = (id, handler) => {
    document.getElementById(id).addEventListener('input', (ev) => {
      handler(parseFloat(ev.target.value));
      syncSlidersFromState();
      recomputeAndRender();
    });
  };
  bindSlider('sl-delta', v => { state.params.delta_kHz = v; });
  bindSlider('sl-finesse', v => { state.params.finesse = v * 1000; });
  bindSlider('sl-phi-sw', v => { state.params.mode = 'physical'; state.params.phi_sw_pi = v; });
  bindSlider('sl-theta-tw', setPolarisation);
  bindSlider('sl-theta-hom', v => { state.params.theta_hom_deg = v; });
  bindSlider('sl-phi2', setSecondPhase);
  bindSlider('sl-ntrap', v => {
    state.params.num_traps = Math.round(v);
    state.params.auto_freq = true;
    ensurePerTweezerArrays();
    renderPerTweezerControls();
  });
  const selAxes = document.getElementById('sel-axes');
  if (selAxes) {
    selAxes.addEventListener('change', (ev) => {
      state.params.axes_per_trap = parseInt(ev.target.value, 10);
      state.params.auto_freq = true;
      const lbl = document.getElementById('val-axes');
      if (lbl) lbl.textContent = state.params.axes_per_trap === 1 ? '1D (x)' : (state.params.axes_per_trap === 3 ? '3D (x, y, z)' : '2D (x, y)');
      recomputeAndRender();
    });
  }
  bindSlider('sl-power', v => { state.params.power_mW = v; state.params.auto_freq = true; });
  bindSlider('sl-logp', v => { state.params.pressure_mbar = Math.pow(10, v); });

  document.getElementById('chk-recoil').addEventListener('change', (ev) => {
    state.params.photon_recoil = ev.target.checked;
    recomputeAndRender();
  });
  document.getElementById('chk-mode-vec').addEventListener('change', (ev) => {
    sceneApp.setShowModeVectors(ev.target.checked);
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
      state.params = {
        ...preset.params,
        axes_per_trap: preset.params.axes_per_trap || 2,
        auto_freq: true,
        phi_deg_list: null,
        theta_deg_list: null,
      };
      ensurePerTweezerArrays();
      renderPerTweezerControls();
      const selAxesEl = document.getElementById('sel-axes');
      if (selAxesEl) selAxesEl.value = String(state.params.axes_per_trap);
      presetBox.querySelectorAll('.preset-btn').forEach(b => b.classList.remove('active'));
      btn.classList.add('active');
      const note = document.getElementById('preset-note');   // where the preset differs from its paper
      note.textContent = preset.note || '';
      note.hidden = !preset.note;
      // bring the plot that the preset is about into view (without rearranging the user's tabs
      // when one of them already shows it)
      if (key.startsWith('prr5_')) workspace.focusPanels(['cross']);
      else if (key.startsWith('prr8_')) workspace.focusPanels(['optical']);
      else workspace.focusPanels(['optical', 'motional']);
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
      // with one particle, the cavity focus is seen from straight above (through the top porthole),
      // where the mode angles in the plane of the trap are seen true (Pontin 2023)
      if (btn.dataset.cam === 'focus' && state.params.num_traps === 1) sceneApp.flyToTrapTop();
      else sceneApp.flyToBookmark(btn.dataset.cam);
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

  window.__LEVISIM_CAVITY__ = { state, workspace, sceneApp, recomputeAndRender };
  publishLab({
    key: 'coherent_scattering_cavity', state, workspace, sceneApp, recomputeAndRender, syncSlidersFromState,
    compute: computeCavitySpectraJS,
  });

  ensurePerTweezerArrays();
  renderPerTweezerControls();
  syncSlidersFromState();
  recomputeAndRender();
  detectPythonBackend();
}

initUI();
