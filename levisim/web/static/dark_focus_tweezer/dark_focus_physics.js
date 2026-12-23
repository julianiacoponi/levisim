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
  use_malitson: false,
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
 * Malitson (1965) Sellmeier refractive index of fused silica (SiO2), valid 0.21-3.71 μm.
 */
export function sio2RefractiveIndexMalitson(lambdaM) {
  const lamUm = lambdaM * 1e6;
  const B = [0.6961663, 0.4079426, 0.8974794];
  const Cs = [0.0684043, 0.1162414, 9.896161];
  const lam2 = lamUm * lamUm;
  let n2 = 1.0;
  for (let i = 0; i < 3; i++) {
    n2 += (B[i] * lam2) / (lam2 - Cs[i] * Cs[i]);
  }
  return Math.sqrt(n2);
}

/**
 * 2D minimax escape barrier (in kBT) from (rhoEq, zEq) to the outer boundary
 * of [0, 1.85 w0] x [-1.85 zR, 1.85 zR] in cylindrical (rho, z) coordinates.
 * Detects open dark cones (e.g. pure LG01 at gauss_weight = 0) where 1D cuts
 * can appear confined while a 2D diagonal path escapes at zero barrier.
 */
function escapeBarrier2DkT(rhoEq, zEq, IMin, V_scale, kBT, w0, zR, theta, wg, wlg) {
  const nR = 45, nZ = 89;
  const rMax = 1.85 * w0, zMax = 1.85 * zR;
  const V = new Float64Array(nR * nZ);
  let bestStart = 0, bestD2 = Infinity;
  for (let ir = 0; ir < nR; ir++) {
    const rho = (rMax * ir) / (nR - 1);
    const dr = (rho - rhoEq) / w0;
    for (let iz = 0; iz < nZ; iz++) {
      const z = -zMax + (2.0 * zMax * iz) / (nZ - 1);
      const idx = ir * nZ + iz;
      V[idx] = (V_scale * (bottleIntensityNorm(rho, z, w0, zR, theta, wg, wlg) - IMin)) / kBT;
      const dz = (z - zEq) / zR;
      const d2 = dr * dr + dz * dz;
      if (d2 < bestD2) { bestD2 = d2; bestStart = idx; }
    }
  }
  const total = nR * nZ;
  const dist = new Float64Array(total);
  dist.fill(Infinity);
  const visited = new Uint8Array(total);
  dist[bestStart] = Math.max(0.0, V[bestStart]);

  const hCost = [], hIdx = [];
  const push = (cost, idx) => {
    let i = hCost.length;
    hCost.push(cost); hIdx.push(idx);
    while (i > 0) {
      const p = (i - 1) >> 1;
      if (hCost[p] <= cost) break;
      hCost[i] = hCost[p]; hIdx[i] = hIdx[p];
      i = p;
    }
    hCost[i] = cost; hIdx[i] = idx;
  };
  const pop = () => {
    const cost = hCost[0], idx = hIdx[0];
    const lc = hCost.pop(), li = hIdx.pop();
    if (hCost.length > 0) {
      let i = 0;
      const n = hCost.length;
      while (true) {
        const l = 2 * i + 1, r = l + 1;
        let sm = i;
        if (l < n && hCost[l] < lc) sm = l;
        if (r < n && hCost[r] < (sm === i ? lc : hCost[l])) sm = r;
        if (sm === i) break;
        hCost[i] = hCost[sm]; hIdx[i] = hIdx[sm];
        i = sm;
      }
      hCost[i] = lc; hIdx[i] = li;
    }
    return [cost, idx];
  };

  push(dist[bestStart], bestStart);
  while (hCost.length > 0) {
    const [cost, idx] = pop();
    if (visited[idx]) continue;
    visited[idx] = 1;
    const ir = Math.floor(idx / nZ);
    const iz = idx - ir * nZ;
    // Outer boundary: rho = rMax or |z| = zMax (rho = 0 is the symmetry axis, not an escape face)
    if (ir === nR - 1 || iz === 0 || iz === nZ - 1) {
      return Math.max(0.0, cost);
    }
    const nbrs = [idx + nZ, idx - 1, idx + 1];
    if (ir > 0) nbrs.push(idx - nZ);
    for (let k = 0; k < nbrs.length; k++) {
      const nb = nbrs[k];
      if (visited[nb]) continue;
      const nbCost = cost >= V[nb] ? cost : V[nb];
      if (nbCost < dist[nb]) {
        dist[nb] = nbCost;
        push(nbCost, nb);
      }
    }
  }
  return 0.0;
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
  const use_malitson = Boolean(p.use_malitson);
  const n_particle = use_malitson
    ? sio2RefractiveIndexMalitson(wavelength_nm * 1e-9)
    : Math.max(1.00, Math.min(2.50, Number(p.n_particle)));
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

  // Locate the true 2D local minimum (rho_eq, z_eq) of I(rho, z) inside the central bottle
  // when repulsive (V_scale > 0); keeps exact z -> -z reflection symmetry for detuned theta.
  let rhoEq = 0.0;
  let zEq = 0.0;
  let I_min_norm = bottleIntensityNorm(0.0, 0.0, w0, zR, theta, wg, wlg);
  if (V_scale > 0.0) {
    const nRSearch = 41, nZSearch = 81;
    const rSearchMax = 0.85 * w0;
    const zSearchMax = 1.0 * zR;
    for (let ir = 0; ir < nRSearch; ir++) {
      const rho = (rSearchMax * ir) / (nRSearch - 1);
      for (let iz = 0; iz < nZSearch; iz++) {
        const z = -zSearchMax + (2.0 * zSearchMax * iz) / (nZSearch - 1);
        const val = bottleIntensityNorm(rho, z, w0, zR, theta, wg, wlg);
        if (val < I_min_norm - 1e-15) {
          I_min_norm = val;
          rhoEq = rho;
          zEq = z;
        }
      }
    }
    // Local coordinate refinement around (rhoEq, zEq)
    let dr = rSearchMax / (nRSearch - 1);
    let dz = (2.0 * zSearchMax) / (nZSearch - 1);
    for (let iter = 0; iter < 18; iter++) {
      for (const s of [-1, 1]) {
        const rTry = Math.max(0.0, Math.min(rSearchMax, rhoEq + s * dr));
        const vr = bottleIntensityNorm(rTry, zEq, w0, zR, theta, wg, wlg);
        if (vr < I_min_norm) { I_min_norm = vr; rhoEq = rTry; }
        const zTry = Math.max(-zSearchMax, Math.min(zSearchMax, zEq + s * dz));
        const vz = bottleIntensityNorm(rhoEq, zTry, w0, zR, theta, wg, wlg);
        if (vz < I_min_norm) { I_min_norm = vz; zEq = zTry; }
      }
      dr *= 0.5;
      dz *= 0.5;
    }
    if (rhoEq < 1e-6 * w0) rhoEq = 0.0;
    if (Math.abs(zEq) < 1e-6 * zR) zEq = 0.0;
    I_min_norm = bottleIntensityNorm(rhoEq, zEq, w0, zR, theta, wg, wlg);
  }

  for (let i = 0; i < num_grid; i++) {
    const frac = -1.0 + (2.0 * i) / (num_grid - 1);
    const xm = frac * x_max;
    const zm = frac * z_max;
    x_m[i] = xm;
    z_m[i] = zm;
    x_um[i] = xm * 1e6;
    z_um[i] = zm * 1e6;
    const ix = bottleIntensityNorm(Math.abs(xm), zEq, w0, zR, theta, wg, wlg);
    const iz = bottleIntensityNorm(rhoEq, zm, w0, zR, theta, wg, wlg);
    I_x_norm[i] = ix;
    I_z_norm[i] = iz;
    V_x_kT[i] = (V_scale * (ix - I_min_norm)) / kBT;
    V_z_kT[i] = (V_scale * (iz - I_min_norm)) / kBT;
  }

  const mid = (num_grid - 1) >> 1;

  function findBarrierFromIdx(V_arr, coord_arr, startIdx, dir) {
    let bestVal = 0.0;
    let bestIdx = startIdx;
    const n = V_arr.length;
    const i1 = startIdx + dir;
    const i2 = startIdx + 2 * dir;
    if (i1 >= 0 && i1 < n && V_arr[i1] < -1e-6) {
      return { val: 0.0, coord: coord_arr[startIdx], idx: startIdx };
    }
    if (i2 >= 0 && i2 < n && V_arr[i2] < -1e-6) {
      return { val: 0.0, coord: coord_arr[startIdx], idx: startIdx };
    }
    for (let idx = startIdx + dir; idx >= 0 && idx < n; idx += dir) {
      const v = V_arr[idx];
      if (v < -1e-6) break;
      if (v > bestVal) {
        bestVal = v;
        bestIdx = idx;
      } else if (bestVal > 0.5 && v < bestVal * 0.995) {
        break;
      }
    }
    return { val: bestVal, coord: coord_arr[bestIdx], idx: bestIdx };
  }

  // Nearest grid indices to (rhoEq, zEq)
  const rhoEqIdx = Math.min(num_grid - 1, Math.max(mid, Math.round(mid + (rhoEq / x_max) * mid)));
  const zEqIdx = Math.min(num_grid - 1, Math.max(0, Math.round(mid + (zEq / z_max) * mid)));

  let barRho = findBarrierFromIdx(V_x_kT, x_m, rhoEqIdx, +1);
  const barZPos = findBarrierFromIdx(V_z_kT, z_m, zEqIdx, +1);
  const barZNeg = findBarrierFromIdx(V_z_kT, z_m, zEqIdx, -1);
  let barZ = barZPos.val <= barZNeg.val ? barZPos : barZNeg;

  // Verify the 2D bottle is actually closed (rules out open dark cones like pure LG01)
  const bar2D = (V_scale > 0.0 && Math.min(barRho.val, barZ.val) >= 3.0)
    ? escapeBarrier2DkT(rhoEq, zEq, I_min_norm, V_scale, kBT, w0, zR, theta, wg, wlg)
    : 0.0;
  if (bar2D < 3.0) {
    barRho = { val: 0.0, coord: x_m[mid], idx: mid };
    barZ = { val: 0.0, coord: z_m[mid], idx: mid };
  }
  const trap_depth_kT = Math.min(barRho.val, barZ.val);
  const trapped = trap_depth_kT >= 3.0 && bar2D >= 3.0;
  if (!trapped) {
    // When untrapped (e.g. pure LG01 bright core or attractive m > 1), slice through origin (0, 0)
    rhoEq = 0.0;
    zEq = 0.0;
    I_min_norm = bottleIntensityNorm(0.0, 0.0, w0, zR, theta, wg, wlg);
    for (let i = 0; i < num_grid; i++) {
      const ix = bottleIntensityNorm(Math.abs(x_m[i]), 0.0, w0, zR, theta, wg, wlg);
      const iz = bottleIntensityNorm(0.0, z_m[i], w0, zR, theta, wg, wlg);
      I_x_norm[i] = ix;
      I_z_norm[i] = iz;
      V_x_kT[i] = (V_scale * (ix - I_min_norm)) / kBT;
      V_z_kT[i] = (V_scale * (iz - I_min_norm)) / kBT;
    }
  }

  const cTh = Math.cos(theta);
  const kz_poly = (trapped && alpha < 0)
    ? -2.0 * (1.0 + 6.0 * wg * wlg * cTh) * V_scale / (zR * zR)
    : 0.0;
  const krz_poly = (trapped && alpha < 0)
    ? -(4.0 + 8.0 * wlg * wlg + 32.0 * wg * wlg * cTh) * V_scale / (w0 * w0 * zR * zR)
    : 0.0;
  const kr_poly = (trapped && alpha < 0)
    ? 4.0 * (2.0 + 12.0 * wlg * wlg + 12.0 * wg * wlg * cTh) * V_scale / (w0 * w0 * w0 * w0)
    : 0.0;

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

  const xHalfSpan = barRho.idx - mid;
  const i0z = Math.min(zEqIdx, barZNeg.idx);
  const i1z = Math.max(zEqIdx, barZPos.idx);
  if (trapped && xHalfSpan >= 2 && (i1z - i0z) >= 4) {
    // Radial PDF inside bottle
    const i0x = Math.max(0, mid - xHalfSpan);
    const i1x = Math.min(num_grid - 1, mid + xHalfSpan);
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

    // Axial PDF inside bottle (centered around <z> for shifted dark foci)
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
      const zMean = trapezoid(pz.map((pVal, k) => zin[k] * pVal), zin);
      const zVar = trapezoid(pz.map((pVal, k) => (zin[k] - zMean) * (zin[k] - zMean) * pVal), zin);
      z_rms = Math.sqrt(Math.max(zVar, 1e-30));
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
      dark_core_ratio: I_min_norm,
      rho_eq_um: rhoEq * 1e6,
      z_eq_um: zEq * 1e6,
      barrier_2d_kT: bar2D,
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
