/**
 * Application controller for the Structured Dark Focus Tweezer (DFT) Three.js Web Lab
 * (Almeida et al., Phys. Rev. Lett. 131, 163601 (2023)).
 */
import { DEFAULT_DARK_FOCUS_PARAMS, computeDarkFocusStateJS } from './dark_focus_physics.js';
import { DarkFocusTweezerScene } from './dark_focus_scene.js';
import { initSharedLabChrome } from '../shared/lab_common.js';
import { PlotWorkspace } from '../shared/plot_workspace.js';
import { publishLab } from '../shared/lab_handle.js';

// 18 mW and 1.55 mPa·s are choices of the lab: Almeida et al. state neither the power at the focus nor the viscosity
const PRESETS = {
  small_sphere: {
    label: 'Small sphere (R = 250 nm, NA=0.46)',
    params: { ...DEFAULT_DARK_FOCUS_PARAMS },
  },
  almeida2023: {
    label: 'Almeida 2023 sphere (R = 575 nm)',
    params: {
      ...DEFAULT_DARK_FOCUS_PARAMS,
      power_mW: 18.0, na: 0.46, phase_deg: 180.0, gauss_weight: 0.50,
      radius_nm: 575.0, n_particle: 1.45, n_medium: 1.53, viscosity_mPas: 1.55,
      shielding_demo: true,
    },
  },
  tight_bottle: {
    label: 'High-NA Tight Bottle (NA=0.80)',
    params: {
      ...DEFAULT_DARK_FOCUS_PARAMS,
      power_mW: 18.0, na: 0.80, phase_deg: 180.0, gauss_weight: 0.50,
      radius_nm: 200.0, n_particle: 1.45, n_medium: 1.53, viscosity_mPas: 1.55,
      shielding_demo: true,
    },
  },
  phase_detuned: {
    label: 'Phase Detuned (θ = 150°)',
    params: {
      ...DEFAULT_DARK_FOCUS_PARAMS,
      power_mW: 18.0, na: 0.46, phase_deg: 150.0, gauss_weight: 0.50,
      radius_nm: 250.0, n_particle: 1.45, n_medium: 1.53, viscosity_mPas: 1.55,
      shielding_demo: false,
    },
  },
  pure_lg_lost: {
    label: 'Pure LG01 Mode (Trap Lost)',
    params: {
      ...DEFAULT_DARK_FOCUS_PARAMS,
      power_mW: 18.0, na: 0.46, phase_deg: 180.0, gauss_weight: 0.0,
      radius_nm: 250.0, n_particle: 1.45, n_medium: 1.53, viscosity_mPas: 1.55,
      shielding_demo: false,
    },
  },
  high_index_unstable: {
    label: 'Silica in Water (n_p > n_m)',
    params: {
      ...DEFAULT_DARK_FOCUS_PARAMS,
      power_mW: 18.0, na: 0.46, phase_deg: 180.0, gauss_weight: 0.50,
      radius_nm: 250.0, n_particle: 1.45, n_medium: 1.33, viscosity_mPas: 0.89,
      shielding_demo: false,
    },
  },
};

// Every plot the monitor can show; the user arranges any of them into tabs (plot_workspace.js)
const PLOT_CATALOG = [
  { id: 'psd', label: 'Overdamped position PSD S_xx(f) & S_zz(f)', short: 'PSD' },
  { id: 'potential', label: 'Potential of the sphere V(x) & V(z)', short: 'Potential' },
  { id: 'pdf', label: 'Position PDF P(x) vs Gaussian', short: 'PDF' },
  { id: 'intensity', label: 'Optical bottle intensity I(x) & I(z)', short: 'Intensity' },
];
const DEFAULT_TABS = [
  { panels: ['psd', 'potential'] },
  { panels: ['pdf', 'intensity'] },
  { panels: ['psd'] },
  { panels: ['potential'] },
];

const state = {
  params: { ...PRESETS.small_sphere.params },
  backendAvailable: false,
  activePreset: 'small_sphere',
};

let sceneApp = null;
let workspace = null;
let pendingPythonTimer = null;
let fetchSeq = 0;
let fetchAbort = null;

function clamp(v, lo, hi) { return Math.max(lo, Math.min(hi, v)); }

/** toFixed with a true minus sign, and without the sign of a number that rounds to zero. */
function signed(v, digits) { return v.toFixed(digits).replace(/^-(?=0\.?0*$)/, '').replace('-', '−'); }

function buildPanels(res) {
  const tel = res.telemetry;
  const psdRefs = tel.trapped && tel.fc_x_Hz > 0
    ? [{ x: tel.fc_x_Hz, label: `f_{c,x} = ${tel.fc_x_Hz.toFixed(1)} Hz` }]
    : [];
  const potRefs = tel.trapped && tel.rho_bar_um > 0
    ? [{ x: -tel.rho_bar_um, label: 'wall' }, { x: tel.rho_bar_um, label: 'wall' }]
    : [];

  return {
    psd: {
      title: `OVERDAMPED POSITION PSD · f_{c,x} = ${tel.fc_x_Hz.toFixed(1)} Hz, f_{c,z} = ${tel.fc_z_Hz.toFixed(1)} Hz`,
      xLabel: 'Frequency f (Hz)',
      yLabel: 'S(f) (m²/Hz)',
      hoverUnit: 'Hz',
      logY: true,
      xs: res.f_Hz,
      refs: psdRefs,
      series: [
        { ys: res.Sxx, label: 'S_xx(f) radial', colorIndex: 0 },
        { ys: res.Szz, label: 'S_zz(f) axial', colorIndex: 1 },
        { ys: res.Sbg, label: 'QPD background', colorIndex: 3, dashed: true },
      ],
    },
    potential: {
      title: `POTENTIAL V / k_B T · escape barrier = ${tel.trap_depth_kT.toFixed(1)} k_B T`,
      xLabel: 'Displacement x (radial) or z (axial) (μm)',
      yLabel: 'V / k_B T',
      hoverUnit: 'μm',
      logY: false,
      zeroLine: true,
      xs: res.x_um,
      refs: potRefs,
      series: [
        { ys: res.V_x_kT, label: 'V(x, z_{eq}) radial', colorIndex: 2, fill: true },
        { xs: res.z_um, ys: res.V_z_kT, label: 'V(ρ_{eq}, z) axial', colorIndex: 0, dashed: true },
      ],
    },
    pdf: {
      title: tel.trapped
        ? `EQUILIBRIUM PDF P(x) · excess kurtosis κ = ${signed(tel.kurtosis_x, 2)}`
        : 'EQUILIBRIUM PDF P(x) · κ = — (unconfined)',
      xLabel: 'Radial position x (μm)',
      yLabel: 'P(x) (μm⁻¹)',
      hoverUnit: 'μm',
      logY: false,
      yMin: 0,
      xs: res.x_um,
      series: [
        { ys: res.pdf_x_um, label: 'Boltzmann P(x) in DFT', colorIndex: 2, fill: true },
        { ys: res.pdf_x_gauss_um, label: 'Gaussian fit (same σ_x)', colorIndex: 1, dashed: true },
      ],
    },
    intensity: {
      title: `BOTTLE BEAM INTENSITY I / I₀ · W = ${tel.bottle_width_um.toFixed(2)} μm, H = ${tel.bottle_height_um.toFixed(2)} μm`,
      xLabel: 'Coordinate x or z (μm)',
      yLabel: 'Normalized I / I₀',
      hoverUnit: 'μm',
      logY: false,
      yMin: 0,
      xs: res.x_um,
      series: [
        { ys: res.I_x_norm, label: 'I(x, z_{eq}) radial', colorIndex: 0, fill: true },
        { xs: res.z_um, ys: res.I_z_norm, label: 'I(ρ_{eq}, z) axial', colorIndex: 3, dashed: true },
      ],
    },
  };
}

function buildBase(res) {
  const tel = res.telemetry;
  const p = state.params;
  const statusTxt = tel.trapped
    ? (res.engine === 'python-levisim' ? `${tel.status} · PY` : tel.status)
    : tel.status;
  return {
    title: 'LEVISIM · STRUCTURED DARK FOCUS TWEEZER (ALMEIDA 2023)',
    spectrogramResetKey: `${p.na.toFixed(2)}_${p.gauss_weight.toFixed(2)}`,
    statusText: statusTxt,
    statusColor: tel.trapped ? '#10b981' : '#ef4444',
    footer:
      `f_{c,x}=${tel.fc_x_Hz.toFixed(1)} Hz  κ=${signed(tel.kurtosis_x, 2)}  |  ` +
      `W=${tel.bottle_width_um.toFixed(2)} μm  H=${tel.bottle_height_um.toFixed(2)} μm  ` +
      `barrier=${tel.trap_depth_kT.toFixed(1)} k_B T  m=${tel.m_ratio.toFixed(3)}`,
  };
}

function renderMonitor(res, opts = {}) {
  workspace.render(buildBase(res), buildPanels(res), opts);
}

function updateTelemetryDOM(tel) {
  const st = document.getElementById('ro-status');
  st.textContent = tel.trapped ? 'TRAPPED' : 'UNSTABLE';
  st.className = 'readout-v ' + (tel.trapped ? 'good' : 'bad');

  const pill = document.getElementById('stability-pill');
  if (pill) {
    pill.textContent = tel.trapped
      ? `Dark focus · f_{c,x} = ${tel.fc_x_Hz.toFixed(1)} Hz`
      : tel.status;
    pill.className = 'pill-btn ' + (tel.trapped ? 'active' : 'warn');
  }

  document.getElementById('ro-fc').textContent = tel.trapped ? `${tel.fc_x_Hz.toFixed(1)} Hz` : '0.0 Hz';
  document.getElementById('ro-kurt').textContent = tel.trapped ? signed(tel.kurtosis_x, 2) : '—';
  document.getElementById('ro-bottle').textContent = `${tel.bottle_width_um.toFixed(2)} × ${tel.bottle_height_um.toFixed(2)} μm`;
  document.getElementById('ro-depth').textContent = `${tel.trap_depth_kT.toFixed(1)} k_B T`;
  document.getElementById('ro-rms').textContent = tel.trapped
    ? `${tel.x_rms_nm.toFixed(0)} / ${tel.z_rms_nm.toFixed(0)} nm`
    : 'unconfined';
  // no stiffness for a ring around the axis, nor without a trap
  document.getElementById('ro-k').textContent = tel.kx_N_m !== null
    ? `${(tel.kx_N_m * 1e6).toPrecision(3)} / ${(tel.kz_N_m * 1e6).toPrecision(3)} μN/m`
    : '—';
  // radiation pressure is not in the potential; above a tenth of the restoring force that matters
  const push = document.getElementById('ro-push'), pushMatters = tel.scattering_ratio > 0.1;
  push.textContent = tel.scattering_ratio !== null ? `${(100 * tel.scattering_ratio).toFixed(0)} % of F_{max}` : '—';
  push.className = 'readout-v' + (pushMatters ? ' warn' : '');
  document.getElementById('push-note').hidden = !pushMatters;
  document.getElementById('ro-m').textContent = `${tel.m_ratio.toFixed(3)} (${tel.alpha_cm >= 0 ? '+' : ''}${tel.alpha_cm.toFixed(3)})`;
}

function syncSlidersFromState() {
  const p = state.params;
  const set = (id, val, lbl, txt) => {
    const el = document.getElementById(id); if (el) el.value = val;
    const l = document.getElementById(lbl); if (l) l.textContent = txt;
  };
  set('sl-power', p.power_mW, 'val-power', `${p.power_mW.toFixed(1)} mW`);
  set('sl-na', p.na, 'val-na', p.na.toFixed(2));
  set('sl-phase', p.phase_deg, 'val-phase', `${p.phase_deg.toFixed(0)}°`);
  set('sl-gw', p.gauss_weight, 'val-gw', p.gauss_weight.toFixed(2));
  set('sl-radius', p.radius_nm, 'val-radius', `${p.radius_nm.toFixed(0)} nm`);
  set('sl-np', p.n_particle, 'val-np', p.n_particle.toFixed(2));
  set('sl-nm', p.n_medium, 'val-nm', p.n_medium.toFixed(2));
  set('sl-eta', p.viscosity_mPas, 'val-eta', `${p.viscosity_mPas.toFixed(2)} mPa·s`);
  const chk = document.getElementById('chk-shielding');
  if (chk) chk.checked = Boolean(p.shielding_demo);
}

function recomputeAndRender() {
  const res = computeDarkFocusStateJS(state.params);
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
        const resp = await fetch('/api/dark_focus/state', {
          method: 'POST',
          headers: { 'Content-Type': 'application/json' },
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
      if (info.ok && Array.isArray(info.labs) && info.labs.includes('dark_focus_tweezer')) {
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
  sceneApp = new DarkFocusTweezerScene(
    document.getElementById('viewport'),
    document.getElementById('diegetic-tooltip'),
    {
      onDeltaParam: (key, delta) => {
        if (key === 'power_mW') state.params.power_mW = clamp(state.params.power_mW + delta, 1.0, 120.0);
        if (key === 'phase_deg') state.params.phase_deg = clamp(state.params.phase_deg + delta, 0.0, 360.0);
        if (key === 'na') state.params.na = clamp(state.params.na + delta, 0.25, 1.10);
        if (key === 'n_medium') state.params.n_medium = clamp(state.params.n_medium + delta, 1.00, 1.75);
        syncSlidersFromState();
        recomputeAndRender();
      },
      onOpenSchematic: () => sharedChrome && sharedChrome.openSchematic(true),
    }
  );
  sharedChrome = initSharedLabChrome(sceneApp);
  workspace = new PlotWorkspace({
    labKey: 'dark_focus_tweezer',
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
  bind('sl-power', v => { state.params.power_mW = v; });
  bind('sl-na', v => { state.params.na = v; });
  bind('sl-phase', v => { state.params.phase_deg = v; });
  bind('sl-gw', v => { state.params.gauss_weight = v; });
  bind('sl-radius', v => { state.params.radius_nm = v; });
  bind('sl-np', v => { state.params.n_particle = v; });
  bind('sl-nm', v => { state.params.n_medium = v; });
  bind('sl-eta', v => { state.params.viscosity_mPas = v; });

  document.getElementById('chk-shielding').addEventListener('change', (ev) => {
    state.params.shielding_demo = ev.target.checked;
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
    drawer.classList.toggle('collapsed');
    btnDrawer.classList.toggle('active', !drawer.classList.contains('collapsed'));
  });

  window.__LEVISIM_DARK_FOCUS__ = { state, sceneApp, workspace, recomputeAndRender, PRESETS };
  publishLab({
    key: 'dark_focus_tweezer', state, workspace, sceneApp, recomputeAndRender, syncSlidersFromState,
    compute: computeDarkFocusStateJS,
  });
  syncSlidersFromState();
  recomputeAndRender();
  detectPythonBackend();
}

window.addEventListener('DOMContentLoaded', initUI);
