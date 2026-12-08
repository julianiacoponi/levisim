/**
 * Pure-JavaScript physics engine for the Structured Dark Focus Tweezer (DFT) web lab.
 *
 * Implements the optical bottle beam superposition of Gaussian (l=0, p=0) and
 * Laguerre-Gauss (l=0, p=1) modes, repulsive gradient potential for low-index
 * particles (n_p < n_m), equilibrium non-Gaussian Boltzmann PDF, and overdamped
 * position PSD following:
 *   F. Almeida et al., "Trapping Microparticles in a Structured Dark Focus",
 *   Phys. Rev. Lett. 131, 163601 (2023).
 *
 * Mirrors `compute_dark_focus_state` in `levisim/web/server.py` (cross-verified
 * in `tests/test_web_dark_focus.py`).
 */

const KB = 1.380649e-23;
const C_LIGHT = 299792458.0;

export const DEFAULT_DARK_FOCUS_PARAMS = {
  power_mW: 18.0,
  wavelength_nm: 780.0,
  na: 0.46,
  phase_deg: 180.0,
  gauss_weight: 0.50,
  radius_nm: 575.0,
  n_particle: 1.45,
  n_medium: 1.53,
  viscosity_mPas: 1.55,
  temperature_K: 300.0,
  detection_floor: 1e-17,
  f_min_Hz: 1.0,
  f_max_Hz: 300.0,
  num_freq: 240,
  num_grid: 161,
  shielding_demo: true,
};

function trapezoid(y, x) {
  let acc = 0.0;
  for (let i = 1; i < y.length; i++) {
    acc += 0.5 * (y[i] + y[i - 1]) * (x[i] - x[i - 1]);
  }
  return acc;
}

/**
 * Evaluates the normalized bottle-beam intensity I(rho, z) / I0 at a single point.
 */
export function bottleIntensityNorm(rho, z, w0, zR, theta, wg, wlg) {
  const zeta = z / zR;
  const inv1pz2 = 1.0 / (1.0 + zeta * zeta);
  const xi2 = ((rho * rho) / (w0 * w0)) * inv1pz2;
  const gouy = Math.atan(zeta);
  const termLg = 1.0 - 2.0 * xi2;
  const interf = wg * wg + (wlg * wlg) * termLg * termLg + 2.0 * wg * wlg * termLg * Math.cos(theta - 2.0 * gouy);
  return inv1pz2 * Math.exp(-2.0 * xi2) * Math.max(0.0, interf);
}

/**
 * Computes the full Dark Focus Tweezer state, matching `compute_dark_focus_state` in Python.
 */
export function computeDarkFocusStateJS(rawParams = {}) {
  const p = { ...DEFAULT_DARK_FOCUS_PARAMS, ...rawParams };

  const power_mW = Math.max(0.5, Math.min(500.0, Number(p.power_mW)));
  const wavelength_nm = Math.max(400.0, Math.min(1600.0, Number(p.wavelength_nm)));
  const na = Math.max(0.20, Math.min(1.30, Number(p.na)));
  const phase_deg = Math.max(0.0, Math.min(360.0, Number(p.phase_deg)));
  const gauss_weight = Math.max(0.0, Math.min(1.0, Number(p.gauss_weight)));
  const radius_nm = Math.max(20.0, Math.min(1200.0, Number(p.radius_nm)));
  const n_particle = Math.max(1.00, Math.min(2.50, Number(p.n_particle)));
  const n_medium = Math.max(1.00, Math.min(2.00, Number(p.n_medium)));
  const viscosity_mPas = Math.max(0.05, Math.min(50.0, Number(p.viscosity_mPas)));
  const temperature_K = Math.max(50.0, Math.min(600.0, Number(p.temperature_K)));
  const detection_floor = Math.max(1e-24, Math.min(1e-12, Number(p.detection_floor)));
  const f_min_Hz = Math.max(0.1, Number(p.f_min_Hz));
  const f_max_Hz = Math.max(f_min_Hz + 1.0, Number(p.f_max_Hz));
  const num_freq = Math.max(32, Math.min(1000, Math.round(Number(p.num_freq))));
  let num_grid = Math.max(41, Math.min(401, Math.round(Number(p.num_grid))));
  if (num_grid % 2 === 0) num_grid += 1;

  const lam = wavelength_nm * 1e-9;
  const R = radius_nm * 1e-9;
  const P0 = power_mW * 1e-3;
  const eta = viscosity_mPas * 1e-3;
  const theta = (phase_deg * Math.PI) / 180.0;
  const kBT = KB * temperature_K;

  // Beam geometry (Almeida et al. 2023)
  const w0 = lam / (Math.PI * na);
  const zR = (n_medium * lam) / (Math.PI * na * na);
  const W_bottle = 2.0 * w0;
  const H_bottle = 2.0 * zR;
  const I0 = (2.0 * P0) / (Math.PI * w0 * w0);

  // Refractive index ratio & Clausius-Mossotti factor
  const m = n_particle / n_medium;
  const alpha = (m * m - 1.0) / (m * m + 2.0);

  // Finite-size Mie overlap suppression (reduces to 1 for R << w0)
  const rOverW = R / w0;
  const mieFactor = 1.0 / Math.pow(1.0 + rOverW * rOverW, 2);
  const V_scale = -(2.0 * Math.PI * n_medium * R * R * R / C_LIGHT) * alpha * I0 * mieFactor;

  const wg = Math.sqrt(Math.max(0.0, gauss_weight));
  const wlg = Math.sqrt(Math.max(0.0, 1.0 - gauss_weight));

  const x_max = 1.85 * w0;
  const z_max = 1.85 * zR;
  const x_m = new Array(num_grid);
  const z_m = new Array(num_grid);
  const x_um = new Array(num_grid);
  const z_um = new Array(num_grid);
  const I_x_norm = new Array(num_grid);
  const I_z_norm = new Array(num_grid);
  const V_x_kT = new Array(num_grid);
  const V_z_kT = new Array(num_grid);

  const I_origin_norm = bottleIntensityNorm(0.0, 0.0, w0, zR, theta, wg, wlg);

  for (let i = 0; i < num_grid; i++) {
    const frac = -1.0 + (2.0 * i) / (num_grid - 1);
    const xm = frac * x_max;
    const zm = frac * z_max;
    x_m[i] = xm;
    z_m[i] = zm;
    x_um[i] = xm * 1e6;
    z_um[i] = zm * 1e6;
    const ix = bottleIntensityNorm(Math.abs(xm), 0.0, w0, zR, theta, wg, wlg);
    const iz = bottleIntensityNorm(0.0, zm, w0, zR, theta, wg, wlg);
    I_x_norm[i] = ix;
    I_z_norm[i] = iz;
    V_x_kT[i] = (V_scale * (ix - I_origin_norm)) / kBT;
    V_z_kT[i] = (V_scale * (iz - I_origin_norm)) / kBT;
  }

  const mid = (num_grid - 1) >> 1;

  function findBarrier(V_arr, coord_arr) {
    const halfLen = V_arr.length - mid;
    if (halfLen > 2 && (V_arr[mid + 1] < -1e-9 || V_arr[mid + 2] < -1e-9)) {
      return { val: 0.0, coord: coord_arr[mid], idx: 0 };
    }
    let bestVal = 0.0;
    let bestIdx = 0;
    for (let k = 1; k < halfLen; k++) {
      const v = V_arr[mid + k];
      if (v < -1e-6) break;
      if (v > bestVal) {
        bestVal = v;
        bestIdx = k;
      } else if (bestVal > 0.5 && v < bestVal * 0.995) {
        break;
      }
    }
    return { val: bestVal, coord: coord_arr[mid + bestIdx], idx: bestIdx };
  }

  const barRho = findBarrier(V_x_kT, x_m);
  const barZ = findBarrier(V_z_kT, z_m);
  const trap_depth_kT = Math.min(barRho.val, barZ.val);
  const trapped = trap_depth_kT >= 3.0;

  const V_abs_J = Math.abs(V_scale);
  const kz_poly = (trapped && alpha < 0) ? (4.0 * V_abs_J) / (zR * zR) : 0.0;
  const krz_poly = (trapped && alpha < 0) ? (4.0 * V_abs_J) / (w0 * w0 * zR * zR) : 0.0;
  const kr_poly = (trapped && alpha < 0) ? (8.0 * V_abs_J) / (w0 * w0 * w0 * w0) : 0.0;

  const gamma0 = 6.0 * Math.PI * eta * R;
  const D_th = kBT / gamma0;

  const pdf_x_um = new Array(num_grid).fill(0.0);
  const pdf_x_gauss_um = new Array(num_grid).fill(0.0);
  const pdf_z_um = new Array(num_grid).fill(0.0);

  let x_rms = w0;
  let z_rms = zR;
  let kurtosis_x = 0.0;
  let k_eff_x = 0.0;
  let k_eff_z = 0.0;
  let fc_x_Hz = 0.0;
  let fc_z_Hz = 0.0;

  if (trapped && barRho.idx >= 2 && barZ.idx >= 2) {
    // Radial PDF inside bottle
    const i0x = mid - barRho.idx;
    const i1x = mid + barRho.idx;
    const lenX = i1x - i0x + 1;
    const wx = new Array(lenX);
    const xin = new Array(lenX);
    for (let k = 0; k < lenX; k++) {
      xin[k] = x_m[i0x + k];
      const v = Math.max(0.0, V_x_kT[i0x + k]);
      wx[k] = Math.exp(-Math.min(v, 700.0));
    }
    const Zx = trapezoid(wx, xin);
    if (Zx > 0) {
      const px = wx.map(v => v / Zx);
      const x2arr = px.map((pVal, k) => xin[k] * xin[k] * pVal);
      const x4arr = px.map((pVal, k) => xin[k] * xin[k] * xin[k] * xin[k] * pVal);
      const x2 = trapezoid(x2arr, xin);
      const x4 = trapezoid(x4arr, xin);
      x_rms = Math.sqrt(Math.max(x2, 1e-30));
      kurtosis_x = x2 > 0 ? (x4 / (x2 * x2) - 3.0) : 0.0;
      for (let k = 0; k < lenX; k++) pdf_x_um[i0x + k] = px[k] * 1e-6;
      const sigUm = x_rms * 1e6;
      const normG = 1.0 / (Math.sqrt(2.0 * Math.PI) * sigUm);
      for (let i = 0; i < num_grid; i++) {
        const u = x_um[i] / sigUm;
        pdf_x_gauss_um[i] = normG * Math.exp(-0.5 * u * u);
      }
    }

    // Axial PDF inside bottle
    const i0z = mid - barZ.idx;
    const i1z = mid + barZ.idx;
    const lenZ = i1z - i0z + 1;
    const wz = new Array(lenZ);
    const zin = new Array(lenZ);
    for (let k = 0; k < lenZ; k++) {
      zin[k] = z_m[i0z + k];
      const v = Math.max(0.0, V_z_kT[i0z + k]);
      wz[k] = Math.exp(-Math.min(v, 700.0));
    }
    const Zz = trapezoid(wz, zin);
    if (Zz > 0) {
      const pz = wz.map(v => v / Zz);
      const z2arr = pz.map((pVal, k) => zin[k] * zin[k] * pVal);
      const z2 = trapezoid(z2arr, zin);
      z_rms = Math.sqrt(Math.max(z2, 1e-30));
      for (let k = 0; k < lenZ; k++) pdf_z_um[i0z + k] = pz[k] * 1e-6;
    }

    k_eff_x = kBT / Math.max(x_rms * x_rms, 1e-30);
    k_eff_z = kBT / Math.max(z_rms * z_rms, 1e-30);
    fc_x_Hz = k_eff_x / (2.0 * Math.PI * gamma0);
    fc_z_Hz = k_eff_z / (2.0 * Math.PI * gamma0);
  }

  // Log-spaced frequency grid & overdamped Lorentzian PSDs
  const f_Hz = new Array(num_freq);
  const Sxx = new Array(num_freq);
  const Szz = new Array(num_freq);
  const Sbg = new Array(num_freq);
  const logF0 = Math.log10(f_min_Hz);
  const logF1 = Math.log10(f_max_Hz);
  const pi2 = Math.PI * Math.PI;
  for (let i = 0; i < num_freq; i++) {
    const f = Math.pow(10.0, logF0 + ((logF1 - logF0) * i) / (num_freq - 1));
    f_Hz[i] = f;
    Sxx[i] = D_th / (pi2 * (f * f + fc_x_Hz * fc_x_Hz)) + detection_floor;
    Szz[i] = D_th / (pi2 * (f * f + fc_z_Hz * fc_z_Hz)) + detection_floor;
    Sbg[i] = detection_floor;
  }

  let status = 'WEAK BARRIER (< 3 kBT)';
  if (trapped) status = 'TRAPPED IN DARK FOCUS';
  else if (m >= 1.0) status = 'UNSTABLE (n_p >= n_m, ATTRACTIVE)';
  else if (gauss_weight < 0.08) status = 'TRAP LOST (PURE LG BRIGHT CORE)';
  else if (Math.abs(phase_deg - 180.0) > 45.0) status = 'DARK CORE OPEN (PHASE DETUNED)';

  return {
    engine: 'js-60fps',
    f_Hz,
    Sxx,
    Szz,
    Sbg,
    x_um,
    z_um,
    I_x_norm,
    I_z_norm,
    V_x_kT,
    V_z_kT,
    pdf_x_um,
    pdf_x_gauss_um,
    pdf_z_um,
    telemetry: {
      trapped,
      status,
      m_ratio: m,
      alpha_cm: alpha,
      w0_um: w0 * 1e6,
      zR_um: zR * 1e6,
      bottle_width_um: W_bottle * 1e6,
      bottle_height_um: H_bottle * 1e6,
      dark_core_ratio: I_origin_norm,
      barrier_rho_kT: barRho.val,
      barrier_z_kT: barZ.val,
      trap_depth_kT,
      fc_x_Hz,
      fc_z_Hz,
      x_rms_nm: x_rms * 1e9,
      z_rms_nm: z_rms * 1e9,
      kurtosis_x,
      kz_N_m: kz_poly,
      krz_N_m3: krz_poly,
      kr_N_m3: kr_poly,
      k_eff_x_N_m: k_eff_x,
      gamma_Ns_m: gamma0,
      D_um2_s: D_th * 1e12,
      rho_bar_um: barRho.coord * 1e6,
      z_bar_um: barZ.coord * 1e6,
    },
  };
}
