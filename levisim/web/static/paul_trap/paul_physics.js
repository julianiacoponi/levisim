/**
 * Exact ES module port of levisim.physics.fields.electric.PaulTrap:
 *   - Linear and 3D Ring/Endcap quadrupole geometries
 *   - Mathieu parameters (a_j, q_j)
 *   - Exact Floquet monodromy trace via RK4 (matching scipy DOP853 to < 1e-9)
 *   - Stability |Δ| ≤ 2 in every stability region, β unfolded into region n, and Floquet growth rates
 *   - Secular frequencies Ω_j = β_j Ω_rf / 2, excess micromotion from stray E-field,
 *     and one-sided secular + micromotion sideband PSDs.
 */

import { resonanceGrid } from '../shared/frequency_grid.js';

export const PI = Math.PI;
export const E_CHARGE = 1.602176634e-19;
export const KB = 1.380649e-23;
export const M_AIR = 4.8e-26;
export const HZ = 2.0 * PI;
export const KHZ = 1e3 * HZ;
export const MM = 1e-3;
export const NM = 1e-9;
export const MBAR = 100.0;

export const DEFAULT_PAUL_PARAMS = {
  trap_type: 'linear', // 'linear' | 'ring'
  V_rf: 120.0,         // RF amplitude [V]
  f_rf_kHz: 20.0,      // RF drive frequency Ω_rf / 2π [kHz]
  U_dc: 4.0,           // DC endcap (linear) or DC bias (ring) [V]
  r0_mm: 1.0,          // RF quadrupole radius r0 [mm]
  z0_mm: 2.0,          // DC endcap distance z0 [mm] (linear)
  kappa_geom: 0.80,    // Geometric efficiency κ_geom
  charge_e: 400,       // Net particle charge in elementary charges
  radius_nm: 75.0,     // Silica nanosphere radius [nm]
  density_kg_m3: 2200.0,
  pressure_mbar: 1e-5, // Background gas pressure [mbar]
  temperature_K: 300.0,
  E_stray_V_m: 0.0,    // Stray uniform DC field along x [V/m] -> excess micromotion
  voltage_noise_nV_rtHz: 38.0, // Electrode voltage noise √S_V [nV/√Hz]
  num_points: 320,
};

/**
 * Default number of RK4 steps over τ ∈ [0, π]: 160, and 160 per unit of the local angular
 * frequency √|a| once |a| > 1, so that each oscillation stays resolved deep in a hybrid trap.
 */
export function monodromySteps(a) {
  return Math.max(160, Math.ceil(160 * Math.sqrt(Math.abs(a))));
}

/**
 * Integrates y'' + (a + 2q cos(2τ)) y = 0 over τ ∈ [0, π] with fixed-step RK4 and returns the
 * Floquet monodromy trace Δ = y1(π) + y2'(π) and the number of zeros of y2 on (0, π), from its
 * Prüfer angle θ (s y2 = r sin θ, y2' = r cos θ, θ' = s cos²θ + (k/s) sin²θ, s = √max(|a|, 1)),
 * as levisim.physics.fields.electric._monodromy does.
 */
export function mathieuFloquet(a, q, steps = monodromySteps(a)) {
  const h = PI / steps;
  const s = Math.sqrt(Math.max(Math.abs(a), 1.0));
  // State: [y1, y1', y2, y2', θ]
  let y1 = 1.0, v1 = 0.0, y2 = 0.0, v2 = 1.0, th = 0.0;
  const dth = (k, t) => {
    const c = Math.cos(t), sn = Math.sin(t);
    return s * c * c + (k / s) * sn * sn;
  };
  for (let i = 0; i < steps; i++) {
    const t0 = i * h;
    const tm = t0 + 0.5 * h;
    const t1 = t0 + h;
    const k0 = a + 2.0 * q * Math.cos(2.0 * t0);
    const km = a + 2.0 * q * Math.cos(2.0 * tm);
    const k1 = a + 2.0 * q * Math.cos(2.0 * t1);

    // RK4 for pair (y1, v1)
    const a1y = v1, a1v = -k0 * y1;
    const a2y = v1 + 0.5 * h * a1v, a2v = -km * (y1 + 0.5 * h * a1y);
    const a3y = v1 + 0.5 * h * a2v, a3v = -km * (y1 + 0.5 * h * a2y);
    const a4y = v1 + h * a3v, a4v = -k1 * (y1 + h * a3y);
    y1 += (h / 6.0) * (a1y + 2 * a2y + 2 * a3y + a4y);
    v1 += (h / 6.0) * (a1v + 2 * a2v + 2 * a3v + a4v);

    // RK4 for pair (y2, v2)
    const b1y = v2, b1v = -k0 * y2;
    const b2y = v2 + 0.5 * h * b1v, b2v = -km * (y2 + 0.5 * h * b1y);
    const b3y = v2 + 0.5 * h * b2v, b3v = -km * (y2 + 0.5 * h * b2y);
    const b4y = v2 + h * b3v, b4v = -k1 * (y2 + h * b3y);
    y2 += (h / 6.0) * (b1y + 2 * b2y + 2 * b3y + b4y);
    v2 += (h / 6.0) * (b1v + 2 * b2v + 2 * b3v + b4v);

    // RK4 for the Prüfer angle θ of y2
    const c1 = dth(k0, th);
    const c2 = dth(km, th + 0.5 * h * c1);
    const c3 = dth(km, th + 0.5 * h * c2);
    const c4 = dth(k1, th + h * c3);
    th += (h / 6.0) * (c1 + 2 * c2 + 2 * c3 + c4);
  }
  return { trace: y1 + v2, zeros: Math.max(Math.ceil(th / PI) - 1, 0) };
}

/**
 * Computes the Floquet monodromy trace Δ = y1(π) + y2'(π) of
 * y'' + (a + 2q cos(2τ)) y = 0 over τ ∈ [0, π] using RK4 (`monodromySteps` steps).
 */
export function monodromyTrace(a, q, steps = monodromySteps(a)) {
  return mathieuFloquet(a, q, steps).trace;
}

/**
 * Whether the motion is stable in any stability region: |Δ| ≤ 2 (q = 0: a > 0).
 */
export function mathieuStable(a, q) {
  if (q === 0.0) return a > 0.0;
  return Math.abs(monodromyTrace(a, q)) <= 2.0;
}

/**
 * Index n of the stability region a_n(q) < a < b_(n+1)(q) holding (a, q), n < β < n + 1, from the
 * zeros of y2 on (0, π); null where unstable.
 */
export function mathieuStabilityBand(a, q) {
  if (q === 0.0) return a > 0.0 ? Math.ceil(Math.sqrt(a)) - 1 : null;
  const { trace, zeros } = mathieuFloquet(a, q);
  return Math.abs(trace) <= 2.0 ? zeros : null;
}

/**
 * Whether (a, q) lies in the FIRST stability region a_0(q) < a < b_1(q): |Δ| < 2 and no zeros of
 * y2 on (0, π). Stability itself is `mathieuStable` (the higher regions are stable too).
 */
export function mathieuFirstRegionStable(a, q) {
  // Pure DC harmonic oscillator (q == 0): y'' + a y = 0 is unconditionally stable for all a > 0
  if (q === 0.0) return a > 0.0;
  const { trace, zeros } = mathieuFloquet(a, q);
  return Math.abs(trace) < 2.0 && zeros === 0;
}

/**
 * Characteristic exponent β in whichever stability region n holds (a, q): β = n + arccos(Δ/2)/π for
 * even n and n + 1 - arccos(Δ/2)/π for odd n; NaN where unstable.
 */
export function mathieuCharacteristicExponent(a, q) {
  if (q === 0.0) return a > 0.0 ? Math.sqrt(a) : NaN;
  const { trace, zeros } = mathieuFloquet(a, q);
  if (Math.abs(trace) > 2.0) return NaN;
  const base = Math.acos(Math.max(-1.0, Math.min(1.0, trace * 0.5))) / PI;
  return zeros % 2 === 0 ? zeros + base : zeros + 1 - base;
}

export function mathieuFloquetMultiplier(a, q) {
  const tr = monodromyTrace(a, q);
  if (Math.abs(tr) <= 2.0) return 1.0;
  return Math.abs(tr) * 0.5 + Math.sqrt(Math.max(0.0, 0.25 * tr * tr - 1.0));
}

/**
 * Analytic approximations of the first Mathieu stability region boundaries a_0(q) and b_1(q)
 * for plotting the (q, a) stability diagram on the in-game monitor.
 */
// The boundaries depend on nothing but the number of points, so each curve is computed once
const boundaryCache = new Map();

export function mathieuStabilityBoundaries(numPts = 90) {
  if (boundaryCache.has(numPts)) {
    const kept = boundaryCache.get(numPts);
    return { q: kept.q.slice(), a0: kept.a0.slice(), b1: kept.b1.slice() };
  }
  const qs = [];
  const a0 = [];
  const b1 = [];
  for (let i = 0; i < numPts; i++) {
    const q = (1.05 * i) / (numPts - 1);
    qs.push(q);
    if (q === 0.0) {
      // Exact analytic endpoints at q = 0: a_0(0) = 0, b_1(0) = 1
      a0.push(0.0);
      b1.push(1.0);
      continue;
    }
    // Bisect monodromyTrace(a, q) = +2 for a_0(q) and = -2 for b_1(q)
    let lo = -0.6, hi = 0.05;
    for (let it = 0; it < 28; it++) {
      const mid = 0.5 * (lo + hi);
      if (monodromyTrace(mid, q, 32) > 2.0) lo = mid; else hi = mid;
    }
    a0.push(0.5 * (lo + hi));

    // Upper bracket stays strictly inside the first unstable tongue (b_1(q) < a < a_1(q)),
    // where tr(a, q) < -2 even for small q (a_1(q) ≈ 1 + q, b_1(q) ≈ 1 - q)
    lo = -0.4; hi = 1.0;
    for (let it = 0; it < 28; it++) {
      const mid = 0.5 * (lo + hi);
      if (monodromyTrace(mid, q, 32) > -2.0) lo = mid; else hi = mid;
    }
    b1.push(0.5 * (lo + hi));
  }
  boundaryCache.set(numPts, { q: qs, a0, b1 });
  return { q: qs.slice(), a0: a0.slice(), b1: b1.slice() };
}

/**
 * Exact Hill continued-fraction static DC response of y'' + (a + 2q cos 2τ) y = 1:
 * returns { c0, c1Amp } where y(τ) = c0 + 2 c1 cos(2τ) + ..., so x_eq = c0 * f0 and
 * first-harmonic excess micromotion amplitude is c1Amp * |f0| (f0 = 4 F_stray / (m Ω_rf²)).
 */
export function mathieuStaticResponse(a, q, depth = 8) {
  let r = 0.0;
  for (let n = depth; n >= 1; n--) {
    const denom = a - 4.0 * n * n + q * r;
    r = Math.abs(denom) > 1e-15 ? -q / denom : 0.0;
  }
  const denom0 = a + 2.0 * q * r;
  if (!(denom0 > 1e-15)) return { c0: 0.0, c1Amp: 0.0 };
  const c0 = 1.0 / denom0;
  return { c0, c1Amp: Math.abs(2.0 * r * c0) };
}

/**
 * Exact Hill continued-fraction Floquet sideband weights (C_{-2}/C_0)^2 and (C_{+2}/C_0)^2
 * at |ω - Ω_rf| (lower) and ω + Ω_rf (upper) for a stable Mathieu axis (a, q, β).
 */
export function mathieuSidebandWeights(a, q, beta, depth = 8) {
  if (!Number.isFinite(beta) || q === 0.0) {
    const w = (0.25 * q) ** 2;
    return { wMinus: w, wPlus: w };
  }
  const branch = sign => {
    let r = 0.0;
    for (let k = depth; k >= 1; k--) {
      const denom = (beta + 2.0 * sign * k) ** 2 - a - q * r;
      r = Math.abs(denom) > 1e-15 ? q / denom : 0.0;
    }
    return r * r;
  };
  return { wMinus: branch(-1), wPlus: branch(+1) };
}

/**
 * Computes Paul trap Mathieu parameters, exact Floquet stability, secular frequencies,
 * excess micromotion, and one-sided secular + micromotion sideband PSDs.
 */
export function computePaulSpectraJS(rawParams = {}) {
  const p = { ...DEFAULT_PAUL_PARAMS, ...rawParams };
  const isRing = p.trap_type === 'ring';
  const r = p.radius_nm * NM;
  const m = p.density_kg_m3 * (4.0 / 3.0) * PI * r * r * r;
  const Q = p.charge_e * E_CHARGE;
  const omegaRF = p.f_rf_kHz * KHZ;
  const r0 = p.r0_mm * MM;
  const z0 = (isRing ? p.r0_mm : p.z0_mm) * MM;
  const kG = p.kappa_geom;

  const rfGeom = isRing ? [1.0, 1.0, -2.0] : [1.0, -1.0, 0.0];
  const dcGeom = isRing ? [1.0, 1.0, -2.0] : [-0.5, -0.5, 1.0];

  const aArr = [0, 0, 0];
  const qArr = [0, 0, 0];
  const betaArr = [0, 0, 0];
  const omegaSec = [0, 0, 0];
  const stableAxes = [false, false, false];
  const floquetMult = [1, 1, 1];
  const growthRates = [0, 0, 0];

  for (let j = 0; j < 3; j++) {
    const aj = (4.0 * Q * kG * p.U_dc * dcGeom[j]) / (m * z0 * z0 * omegaRF * omegaRF);
    const qj = (2.0 * Q * kG * p.V_rf * rfGeom[j]) / (m * r0 * r0 * omegaRF * omegaRF);
    aArr[j] = aj;
    qArr[j] = qj;
    const isSt = mathieuStable(aj, qj);
    stableAxes[j] = isSt;
    if (isSt) {
      const beta = mathieuCharacteristicExponent(aj, qj);
      betaArr[j] = beta;
      omegaSec[j] = 0.5 * beta * omegaRF;
      floquetMult[j] = 1.0;
      growthRates[j] = 0.0;
    } else {
      betaArr[j] = NaN;
      // Fallback pseudopotential frequency for display if unstable
      const b2 = aj + 0.5 * qj * qj;
      omegaSec[j] = b2 > 0 ? 0.5 * Math.sqrt(b2) * omegaRF : 0.1 * omegaRF;
      const mult = mathieuFloquetMultiplier(aj, qj);
      floquetMult[j] = mult;
      growthRates[j] = Math.log(Math.max(1.0, mult)) * (omegaRF / HZ);
    }
  }

  const isStable = stableAxes[0] && stableAxes[1] && stableAxes[2];
  const maxGrowthRate = Math.max(...growthRates);

  // Gas damping (Epstein kinetic theory matching levisim Gas/Trap)
  const Pgas = p.pressure_mbar * MBAR;
  const Tgas = p.temperature_K;
  const vth = Math.sqrt((8.0 * KB * Tgas) / (PI * M_AIR));
  const GammaGas = (1.0 + PI / 8.0) * (1.0 / (p.density_kg_m3 * r)) * ((M_AIR * vth * Pgas) / (KB * Tgas));
  const GammaDisp = Math.max(GammaGas, 1.0 * HZ); // visual linewidth floor (decoupled from thermal noise)

  // Electrode voltage noise force PSD: S_F = Q^2 S_V / r0^2 (one-sided)
  // Thermal force PSD uses the unclamped physical gas damping GammaGas
  const Sv = Math.pow(p.voltage_noise_nV_rtHz * 1e-9, 2);
  const SfElec = (Q * Q * Sv) / (r0 * r0);
  const SfTh = 4.0 * m * KB * Tgas * GammaGas;
  const SfTot = SfTh + SfElec;

  // Excess micromotion from stray DC electric field along x using exact Hill static susceptibility χ(0)
  const f0Stray = (4.0 * Q * p.E_stray_V_m) / (m * omegaRF * omegaRF);
  const staticRespX = mathieuStaticResponse(aArr[0], qArr[0]);
  const xEqStray = staticRespX.c0 * f0Stray;
  const xMicromotionAmp = staticRespX.c1Amp * Math.abs(f0Stray);

  // Dynamic frequency grid spanning secular frequencies + first RF micromotion sidebands
  const fSecKHz = omegaSec.map(w => w / KHZ);
  // the window starts below the slowest secular line, however slow a weak trap makes it
  const slowest = Math.min(...fSecKHz.filter(f => f > 0), Infinity);
  const fMinKHz = Math.min(0.05, 0.3 * slowest);
  const fMaxKHz = Math.max(p.f_rf_kHz * 1.35, Math.max(...fSecKHz) * 2.2);
  // uniform grid plus points packed around each secular line and its two micromotion sidebands
  const resonances = [];
  for (let j = 0; j < 3; j++) {
    const fs = fSecKHz[j];
    if (!(fs > 0)) continue;
    resonances.push([fs, GammaDisp / KHZ]);
    resonances.push([Math.abs(p.f_rf_kHz - fs), GammaDisp / KHZ]);
    resonances.push([p.f_rf_kHz + fs, GammaDisp / KHZ]);
  }
  const f_kHz = resonanceGrid(fMinKHz, fMaxKHz, p.num_points, resonances);
  const N = f_kHz.length;
  const Sxx = new Array(N);
  const Syy = new Array(N);
  const Szz = new Array(N);
  const floor = 1e-26;

  const lorentz = (w, w0, g) => 1.0 / ((w0 * w0 - w * w) ** 2 + (w * g) ** 2);

  const sbWeights = [0, 1, 2].map(j => mathieuSidebandWeights(aArr[j], qArr[j], betaArr[j]));

  for (let i = 0; i < N; i++) {
    const w = f_kHz[i] * KHZ;
    const out = [0, 0, 0];
    for (let j = 0; j < 3; j++) {
      const w0 = omegaSec[j];
      const { wMinus, wPlus } = sbWeights[j];
      // Secular Lorentzian + exact Hill Floquet micromotion sidebands at Ω_rf ± Ω_j
      const sec = (SfTot / (m * m)) * lorentz(w, w0, GammaDisp);
      const sbWeight = w <= omegaRF ? wMinus : wPlus;
      const sbDiff = sbWeight * (SfTot / (m * m)) * lorentz(Math.abs(w - omegaRF), w0, GammaDisp);
      const sbSum = wPlus * (SfTot / (m * m)) * lorentz(w + omegaRF, w0, GammaDisp);
      let excessMM = 0.0;
      if (j === 0 && xMicromotionAmp > 0) {
        const bw = Math.max(GammaDisp * 2.0, 0.015 * omegaRF);
        excessMM = (xMicromotionAmp * xMicromotionAmp / bw) / (1.0 + ((w - omegaRF) / bw) ** 2);
      }
      out[j] = sec + sbDiff + sbSum + excessMM + floor;
    }
    Sxx[i] = out[0];
    Syy[i] = out[1];
    Szz[i] = out[2];
  }

  return {
    engine: 'js-paul',
    f_kHz,
    Sxx,
    Syy,
    Szz,
    boundaries: mathieuStabilityBoundaries(80),
    telemetry: {
      is_stable: isStable,
      stable_axes: stableAxes,
      max_growth_rate: maxGrowthRate,
      a: aArr,
      q: qArr,
      beta: betaArr.map(v => (Number.isFinite(v) ? v : null)),
      fx_kHz: fSecKHz[0],
      fy_kHz: fSecKHz[1],
      fz_kHz: fSecKHz[2],
      f_rf_kHz: p.f_rf_kHz,
      gamma_gas_Hz: GammaGas / HZ,
      mass_fg: m * 1e18,
      x_eq_stray_um: xEqStray * 1e6,
      x_micromotion_um: xMicromotionAmp * 1e6,
    },
  };
}
