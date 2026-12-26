/**
 * Application controller for the Diamagnetic Levitation Magnetic Trap Three.js Lab.
 */
import {
  DEFAULT_MAGNETIC_PARAMS, QUAD_GRADIENT_FACTOR, RESOLUTION_HZ, computeMagneticSpectraJS, levitationProblem,
} from './magnetic_physics.js';
import { MagneticTrapScene } from './magnetic_scene.js';
import { initSharedLabChrome } from '../shared/lab_common.js';
import { PlotWorkspace } from '../shared/plot_workspace.js';
import { publishLab } from '../shared/lab_handle.js';

/**
 * Pole-piece trap of a paper: the three multipole coefficients a2, a3, a4 [T] at the reference
 * radius r0 [μm] become the lab's gradient at the field zero, pole distance and coefficient ratios.
 */
function multipoleField(a2, a3, a4, r0_um) {
  return {
    field_model: 'multipole',
    b_grad_T_m: (QUAD_GRADIENT_FACTOR * Math.abs(a2)) / (r0_um * 1e-6),
    gap_mm: r0_um * 1e-3,
    a3_over_a2: a3 / a2,
    a4_over_a2: a4 / a2,
  };
}

// Slezak et al., New J. Phys. 20, 063028 (2018), doi:10.1088/1367-2630/aacac1: a silica microsphere
// of mean diameter 1.54 μm, with frequencies (59.6, 96.9, 7.01) Hz. The paper models its field by the
// three lowest multipoles but prints no coefficients; these are levisim's fit to its frequencies with
// r0 = 75 μm (notebooks/papers/magnetic/2018_slezak_magneto_gravitational_trap_njp.ipynb).
// ρ and χ of silica: Houlton et al., Rev. Sci. Instrum. 89, 125107 (2018), Table 1.
const SLEZAK_2018 = {
  ...DEFAULT_MAGNETIC_PARAMS,
  material: 'silica',
  ...multipoleField(-0.79363, 0.007238, 0.22319, 75.0),
  radius_um: 0.77,
  rho_kg_m3: 2200.0,
  temperature_K: 295.0,
  shape_correction: false,
  gravity_g: 1.0,
};
const TORR_IN_MBAR = 1.33322;

// Hsu et al., Sci. Rep. 6, 30125 (2016), doi:10.1038/srep30125: a nanodiamond cluster of mass 28 pg
// (a dense sphere of radius 1.24 μm), published coefficients a2 = -1.3 T, a3 = 0.018 T, a4 = 0.72 T
// at y0 = 75 μm, frequencies (104, 130, 9.6) Hz, high vacuum 7 × 10⁻⁸ mbar. The paper states no
// susceptibility for diamond; the lab's table value is used.
const HSU_2016 = {
  ...DEFAULT_MAGNETIC_PARAMS,
  material: 'diamond',
  ...multipoleField(-1.3, 0.018, 0.72, 75.0),
  radius_um: 1.24,
  temperature_K: 295.0,
  shape_correction: false,
  gravity_g: 1.0,
  pressure_mbar: 7e-8,
};

const PRESETS = {
  slezak_thermal: {
    label: 'Silica 1.54 μm · 10⁻⁴ Torr',
    ref: 'Slezak 2018',
    group: 'paper',
    params: { ...SLEZAK_2018, pressure_mbar: 1e-4 * TORR_IN_MBAR },
  },
  slezak_uhv: {
    label: 'Silica 1.54 μm · UHV 2×10⁻¹⁰ Torr',
    ref: 'Slezak 2018',
    group: 'paper',
    params: { ...SLEZAK_2018, pressure_mbar: 2.0e-10 * TORR_IN_MBAR },
  },
  hsu_nanodiamond: {
    label: 'Nanodiamond cluster 28 pg',
    ref: 'Hsu 2016',
    group: 'paper',
    params: { ...HSU_2016 },
  },
  graphite: {
    label: 'Pyrolytic Graphite',
    group: 'ideal',
    params: { ...DEFAULT_MAGNETIC_PARAMS, material: 'graphite', b_grad_T_m: 380, gap_mm: 1.0, radius_um: 5.0, gravity_g: 1.0 },
  },
  bismuth: {
    label: 'Bismuth (Eddy-Damped)',
    group: 'ideal',
    // at this pressure the gas damps ten times less than the eddy currents
    params: { ...DEFAULT_MAGNETIC_PARAMS, material: 'bismuth', b_grad_T_m: 800, gap_mm: 1.0, radius_um: 5.0, gravity_g: 1.0, pressure_mbar: 1e-6 },
  },
  drop_escape: {
    label: 'Gravity Drop (Unlevitated)',
    group: 'ideal',
    params: { ...DEFAULT_MAGNETIC_PARAMS, material: 'graphite', b_grad_T_m: 90, gap_mm: 1.0, radius_um: 5.0, gravity_g: 1.0 },
  },
};

// Every plot the monitor can show; the user arranges any of them into tabs (plot_workspace.js)
const PLOT_CATALOG = [
  { id: 'psd', label: 'Motion spectra S_xx, S_yy, S_zz', short: 'Spectra' },
  { id: 'potential', label: 'Potential well U(y)', short: 'Potential' },
  { id: 'field', label: 'Field magnitude |B|(y)', short: 'Field' },
];
const DEFAULT_TABS = [{ panels: ['psd', 'potential'] }, { panels: ['field'] }];

const state = {
  params: { ...PRESETS.slezak_thermal.params },
  backendAvailable: false,
  activePreset: 'slezak_thermal',
};

let sceneApp = null;
let workspace = null;
let pendingPythonTimer = null;
let fetchSeq = 0;
let fetchAbort = null;

function clamp(v, lo, hi) { return Math.max(lo, Math.min(hi, v)); }

function fmtHz(f) {
  return f >= 100 ? f.toFixed(1) : (f >= 10 ? f.toFixed(2) : f.toFixed(3));
}

function fmtMargin(tel) {
  return tel.levitation_margin === null ? 'no weight' : `${tel.levitation_margin.toFixed(2)}×`;
}

function buildPanels(spectra) {
  const tel = spectra.telemetry;
  const pot = spectra.potential;
  const multipole = tel.field_model === 'multipole';
  const distinctZ = Math.abs(tel.fz_Hz - tel.fx_Hz) > 1e-9 * Math.max(1, tel.fx_Hz);
  const panels = {};

  const refs = distinctZ
    ? [{ x: tel.fz_Hz, label: 'Ω_z' }, { x: tel.fx_Hz, label: 'Ω_x' }, { x: tel.fy_Hz, label: 'Ω_y' }]
    : [{ x: tel.fx_Hz, label: 'Ω_{x,z}' }, { x: tel.fy_Hz, label: 'Ω_y' }];
  const psdSeries = [
    { ys: spectra.Sxx, label: distinctZ ? 'Sxx (transverse)' : 'Sxx = Szz', colorIndex: 0, fill: true },
    { ys: spectra.Syy, label: 'Syy (vertical)', colorIndex: 1 },
  ];
  if (distinctZ) psdSeries.push({ ys: spectra.Szz, label: 'Szz (axial)', colorIndex: 2 });
  panels.psd = {
    title: `MOTION SPECTRA · ${tel.material_name} (gas${tel.gamma_eddy_y_Hz > 0 ? ' + eddy-current' : ''} damping) · resolution ${RESOLUTION_HZ} Hz`,
    xLabel: 'ω / 2π (Hz)',
    yLabel: 'PSD (m²/Hz)',
    hoverUnit: 'Hz',
    logY: true,
    xs: spectra.f_Hz,
    refs,
    series: psdSeries,
  };

  if (pot) {
    const useUm = Math.abs(pot.y_mm[0]) < 0.2;
    const k = useUm ? 1000.0 : 1.0;
    const ys = pot.y_mm.map(v => v * k);
    const unit = useUm ? 'μm' : 'mm';
    const dropped = tel.levitation_margin !== null && tel.levitation_margin < 1;
    panels.potential = {
      title: dropped
        ? 'POTENTIAL U(y) / k_B · no levitated equilibrium in gap'
        : `POTENTIAL U(y) / k_B · equilibrium ${Math.abs(tel.y_eq_um).toFixed(1)} μm ${tel.y_eq_um <= 0 ? 'below' : 'above'} the field zero`,
      xLabel: `Vertical position y (${unit})`,
      yLabel: 'U(y) / k_B (K)',
      hoverUnit: unit,
      logY: false,
      yMin: 0,
      xs: ys,
      refs: [{ x: pot.y_eq_mm * k, label: 'y_eq' }],
      series: [{ ys: pot.U_K, label: 'U(y) / k_B', colorIndex: 2, fill: true }],
    };
    panels.field = {
      title: multipole ? 'FIELD |B|(y) on the vertical axis · three-multipole pole-piece model' : 'FIELD |B|(y) on the vertical axis · linear quadrupole',
      xLabel: `Vertical position y (${unit})`,
      yLabel: '|B| (T)',
      hoverUnit: unit,
      logY: false,
      yMin: 0,
      xs: ys,
      refs: [{ x: pot.y_eq_mm * k, label: 'y_eq' }],
      series: [{ ys: pot.B_T, label: '|B|(y)', colorIndex: 3 }],
    };
  }
  return panels;
}

function buildBase(spectra) {
  const tel = spectra.telemetry;
  const problem = levitationProblem(state.params, tel);
  const statusTxt = problem ? problem.state
    : (spectra.engine === 'python-levisim' ? 'LEVITATED · PYTHON' : 'LEVITATED');
  return {
    title: `LEVISIM · MAGNETIC TRAP (${tel.material_name.toUpperCase()})`,
    spectrogramResetKey: `${state.params.material}|${state.params.field_model}`,
    statusText: statusTxt,
    statusColor: problem ? '#ef4444' : '#10b981',
    footer:
      `Ωx=${fmtHz(tel.fx_Hz)}  Ωy=${fmtHz(tel.fy_Hz)}  Ωz=${fmtHz(tel.fz_Hz)} Hz  |  ` +
      `y_eq=${tel.y_eq_um.toFixed(1)} μm  margin=${fmtMargin(tel)}  depth=${tel.trap_depth_K.toExponential(1)} K`,
  };
}

function renderMonitor(spectra, opts = {}) {
  workspace.render(buildBase(spectra), buildPanels(spectra), opts);
}

function updateTelemetryDOM(tel) {
  const st = document.getElementById('ro-stable');
  const problem = levitationProblem(state.params, tel);
  st.textContent = `${problem ? problem.state : 'LEVITATED'} (${fmtMargin(tel)})`;
  st.className = 'readout-v ' + (problem ? 'bad' : 'good');

  const pill = document.getElementById('stability-pill');
  if (pill) {
    pill.textContent = !problem ? 'Diamagnet Levitated' : (tel.is_levitated ? 'Touches the Pole Piece' : 'Not Levitated');
    pill.className = 'pill-btn ' + (problem ? 'warn' : 'active');
  }
  document.getElementById('ro-fx').textContent = `${fmtHz(tel.fx_Hz)} Hz`;
  document.getElementById('ro-fy').textContent = `${fmtHz(tel.fy_Hz)} Hz`;
  document.getElementById('ro-fz').textContent = `${fmtHz(tel.fz_Hz)} Hz`;
  document.getElementById('ro-yeq').textContent = `${tel.y_eq_um.toFixed(1)} μm`;
  document.getElementById('ro-depth').textContent = `${tel.trap_depth_K.toExponential(2)} K`;
  document.getElementById('ro-beq').textContent = `${tel.B_eq_T.toFixed(3)} T`;
  document.getElementById('ro-gas').textContent = `${tel.gamma_gas_Hz.toExponential(1)} Hz`;
  document.getElementById('ro-eddy').textContent = tel.gamma_eddy_y_Hz > 0 ? `${tel.gamma_eddy_y_Hz.toExponential(1)} Hz` : '0 Hz';
  document.getElementById('ro-chi').textContent = tel.chi_eff.toExponential(2);
  document.getElementById('ro-mass').textContent = `${tel.mass_kg.toExponential(2)} kg`;
}

function syncSlidersFromState() {
  const p = state.params;
  const multipole = p.field_model === 'multipole';
  const set = (id, val, lbl, txt) => {
    const el = document.getElementById(id); if (el) el.value = val;
    const l = document.getElementById(lbl); if (l) l.textContent = txt;
  };
  document.getElementById('sel-material').value = p.material;
  document.getElementById('sel-field').value = p.field_model;
  document.getElementById('lbl-grad').textContent = multipole ? 'Gradient at the field zero' : 'Field gradient b′';
  document.getElementById('lbl-gap').textContent = multipole ? 'Centre-to-pole distance y₀' : 'Pole half-gap';
  set('sl-grad', p.b_grad_T_m, 'val-grad', `${p.b_grad_T_m.toFixed(0)} T/m`);
  set('sl-gap', p.gap_mm, 'val-gap', p.gap_mm < 0.2 ? `${(p.gap_mm * 1000).toFixed(0)} μm` : `${p.gap_mm.toFixed(2)} mm`);
  set('sl-radius', p.radius_um, 'val-radius', `${p.radius_um.toFixed(2)} μm`);
  set('sl-grav', p.gravity_g, 'val-grav', `${p.gravity_g.toFixed(2)} g`);
  set('sl-logp', Math.log10(p.pressure_mbar), 'val-logp', `${p.pressure_mbar.toExponential(1)} mbar`);
  document.getElementById('chk-eddy').checked = Boolean(p.eddy_damping);
}

function recomputeAndRender() {
  const spectra = computeMagneticSpectraJS(state.params);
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
        const res = await fetch('/api/magnetic/spectra', {
          method: 'POST', headers: { 'Content-Type': 'application/json' },
          body: JSON.stringify(state.params),
          signal: controller.signal,
        });
        if (!res.ok || mySeq !== fetchSeq) return;
        const py = await res.json();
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
      if (info.ok && Array.isArray(info.labs) && info.labs.includes('magnetic_trap')) {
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
  sceneApp = new MagneticTrapScene(document.getElementById('viewport'), document.getElementById('diegetic-tooltip'), {
    onDeltaParam: (key, delta) => {
      if (key === 'b_grad_T_m') {
        // the knob moves the gradient by a fraction of its value, so that it works from 100 to 10⁴ T/m
        state.params.b_grad_T_m = clamp(state.params.b_grad_T_m * (1 + delta / 450), 30, 12000);
      }
      syncSlidersFromState();
      recomputeAndRender();
    },
    onDeltaLogPressure: (dLog) => {
      state.params.pressure_mbar = Math.pow(10, clamp(Math.log10(state.params.pressure_mbar) + dLog, -10, -1));
      syncSlidersFromState();
      recomputeAndRender();
    },
    onOpenSchematic: () => sharedChrome && sharedChrome.openSchematic(true),
  });
  sharedChrome = initSharedLabChrome(sceneApp);
  workspace = new PlotWorkspace({
    labKey: 'magnetic_trap',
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
  bind('sl-grad', v => { state.params.b_grad_T_m = v; });
  bind('sl-gap', v => { state.params.gap_mm = v; });
  bind('sl-radius', v => { state.params.radius_um = v; });
  bind('sl-grav', v => { state.params.gravity_g = v; });
  bind('sl-logp', v => { state.params.pressure_mbar = Math.pow(10, v); });

  document.getElementById('sel-material').addEventListener('change', (ev) => {
    state.params.material = ev.target.value;
    state.params.rho_kg_m3 = null;   // a paper's own density belongs to its preset's material
    syncSlidersFromState();
    recomputeAndRender();
  });
  document.getElementById('sel-field').addEventListener('change', (ev) => {
    state.params.field_model = ev.target.value;
    if (ev.target.value === 'multipole' && !state.params.a3_over_a2 && !state.params.a4_over_a2) {
      // no higher multipoles set yet: take the proportions of the Slezak et al. trap
      state.params.a3_over_a2 = SLEZAK_2018.a3_over_a2;
      state.params.a4_over_a2 = SLEZAK_2018.a4_over_a2;
    }
    syncSlidersFromState();
    recomputeAndRender();
  });
  document.getElementById('chk-eddy').addEventListener('change', (ev) => {
    state.params.eddy_damping = ev.target.checked;
    recomputeAndRender();
  });

  const presetBoxes = { paper: document.getElementById('preset-grid'), ideal: document.getElementById('preset-grid-ideal') };
  Object.entries(PRESETS).forEach(([key, preset]) => {
    const btn = document.createElement('button');
    btn.className = 'preset-btn' + (key === state.activePreset ? ' active' : '');
    btn.dataset.preset = key;
    btn.textContent = preset.label;
    if (preset.ref) {
      const ref = document.createElement('span');
      ref.className = 'preset-ref';
      ref.textContent = preset.ref;
      btn.appendChild(ref);
    }
    btn.addEventListener('click', () => {
      state.activePreset = key;
      state.params = { ...preset.params };
      document.querySelectorAll('.preset-btn').forEach(b => b.classList.remove('active'));
      btn.classList.add('active');
      syncSlidersFromState();
      recomputeAndRender();
    });
    presetBoxes[preset.group].appendChild(btn);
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

  window.__LEVISIM_MAGNETIC__ = { state, sceneApp, workspace, recomputeAndRender, PRESETS };
  publishLab({
    key: 'magnetic_trap', state, workspace, sceneApp, recomputeAndRender, syncSlidersFromState,
    compute: computeMagneticSpectraJS,
  });
  syncSlidersFromState();
  recomputeAndRender();
  detectPythonBackend();
}

initUI();
