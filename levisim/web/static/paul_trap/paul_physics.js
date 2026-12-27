/**
 * ES module port of levisim.physics.fields.electric.PaulTrap:
 *   - Linear and 3D Ring/Endcap quadrupole geometries
 *   - Mathieu parameters (a_j, q_j)
 *   - Floquet monodromy trace via RK4 (within about 1e-7 of scipy's DOP853)
 *   - Stability |Δ| ≤ 2 in every stability region, β unfolded into region n, and Floquet growth rates
 *   - Secular frequencies Ω_j = β_j Ω_rf / 2, with β refined to rounding on Hill's continued fraction
 *   - Displacement from the rf null, and the excess micromotion it drives, by a stray field and the weight
 *   - One-sided PSDs of the motion: the exact response of Hill's equation to the force noise, that is
 *     the secular lines with their micromotion sidebands, plus the excess-micromotion line at Ω_rf.
 */

import { resonanceGrid } from '../shared/frequency_grid.js';

export const PI = Math.PI;
export const E_CHARGE = 1.602176634e-19;
export const KB = 1.380649e-23;
export const M_AIR = 4.8e-26;
export const G_ACCEL = 9.80665;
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
  E_stray_V_m: 0.0,    // Stray uniform DC field along x [V/m]
  voltage_noise_nV_rtHz: 38.0, // Electrode voltage noise √S_V [nV/√Hz]
  num_points: 320,
};

/**
 * Default number of RK4 steps over τ ∈ [0, π]: 160, and 160 per unit of the largest local angular
 * frequency √(|a| + 2|q|) once that exceeds 1, so that each oscillation stays resolved at a large q
 * and deep in a hybrid trap.
 */
export function monodromySteps(a, q) {
  return Math.max(160, Math.ceil(160 * Math.sqrt(Math.abs(a) + 2.0 * Math.abs(q))));
}

/**
 * Integrates y'' + (a + 2q cos(2τ)) y = 0 over τ ∈ [0, π] with fixed-step RK4 and returns the
 * Floquet monodromy trace Δ = y1(π) + y2'(π) and the number of zeros of y2 on (0, π), from its
 * Prüfer angle θ (s y2 = r sin θ, y2' = r cos θ, θ' = s cos²θ + (k/s) sin²θ, s = √max(|a|, 1)),
 * as levisim.physics.fields.electric._monodromy does.
 */
export function mathieuFloquet(a, q, steps = monodromySteps(a, q)) {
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
export function monodromyTrace(a, q, steps = monodromySteps(a, q)) {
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
 * Hill's equation with damping, y'' + 2μ y' + (a + 2q cos 2τ) y = f, for a force of the frequency u (in
 * units of Ω_rf/2, like β). The rf field mixes frequencies, so that y has the components u + 2n, with
 *   D_n y_n + q (y_{n−1} + y_{n+1}) = f δ_{n0},   D_n = a − (u + 2n)² + 2iμ(u + 2n).
 * Returns f/y_0 = re + i·im, from the two continued fractions of the ratios y_n/y_{n∓1}, with
 * sum = Σ_n |y_n/y_0|² and first = Re y_1/y_0. Without damping re vanishes at u = β.
 */
export function hillFraction(a, q, u, mu = 0.0) {
  const depth = 6 + Math.ceil((u + Math.sqrt(Math.abs(a) + 2.0 * Math.abs(q))) / 2.0);
  let re = a - u * u, im = 2.0 * mu * u, sum = 1.0, first = 0.0;
  if (q === 0.0) return { re, im, sum, first };
  for (const sign of [1, -1]) {
    let rRe = 0.0, rIm = 0.0, tail = 0.0;   // y_n/y_{n∓1}, and Σ |y_m/y_n|² over the m beyond n
    for (let n = depth; n >= 1; n--) {
      const v = u + 2.0 * sign * n;
      const dRe = a - v * v + q * rRe;
      const dIm = 2.0 * mu * v + q * rIm;
      const d2 = dRe * dRe + dIm * dIm;
      rRe = (-q * dRe) / d2;
      rIm = (q * dIm) / d2;
      tail = (rRe * rRe + rIm * rIm) * (1.0 + tail);
    }
    re += q * rRe;
    im += q * rIm;
    sum += tail;
    if (sign === 1) first = rRe;
  }
  return { re, im, sum, first };
}

/**
 * Characteristic exponent β in whichever stability region n holds (a, q): β = n + arccos(Δ/2)/π for
 * even n and n + 1 - arccos(Δ/2)/π for odd n; NaN where unstable. One Newton step on `hillFraction`
 * takes it from the accuracy of the RK4 trace to rounding, as the lines in high vacuum need: they are
 * narrower than 1e-8 of their frequency.
 */
export function mathieuCharacteristicExponent(a, q) {
  if (q === 0.0) return a > 0.0 ? Math.sqrt(a) : NaN;
  const { trace, zeros } = mathieuFloquet(a, q);
  if (Math.abs(trace) > 2.0) return NaN;
  const base = Math.acos(Math.max(-1.0, Math.min(1.0, trace * 0.5))) / PI;
  const beta = zeros % 2 === 0 ? zeros + base : zeros + 1 - base;
  const h = 1e-5;
  const slope = (hillFraction(a, q, beta + h).re - hillFraction(a, q, beta - h).re) / (2.0 * h);
  const step = hillFraction(a, q, beta).re / slope;
  return Math.abs(step) < 1e-3 ? beta - step : beta;   // at the very edge of a region the slope is 0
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
 * Stationary motion of a stable axis under a constant force f in y'' + (a + 2q cos 2τ) y = f, per unit f:
 * the mean displacement c0 and the amplitude 2|c1| at Ω_rf of the excess micromotion that it drives
 * (f = 4F/(mΩ_rf²) for a force F).
 */
export function mathieuStaticResponse(a, q) {
  const { re, first } = hillFraction(a, q, 0.0);
  return { c0: 1.0 / re, c1Amp: Math.abs((2.0 * first) / re) };
}

/**
 * Why the trap loses its particle, for the warning sign: the unstable axes, what drives out the one that
 * grows fastest, and the change of the controls that helps; null for a stable trap. Below the first
 * region, a < a_0(q), the solution y2 has no zero: the static bias pushes the particle out more strongly
 * than the rf holds it. Everywhere else the rf itself feeds the motion.
 */
export function paulInstability({ a, q, stable_axes: stable }) {
  const unstable = [0, 1, 2].filter(j => !stable[j]);
  if (!unstable.length) return null;
  const growth = unstable.map(j => mathieuFloquetMultiplier(a[j], q[j]));
  const j = unstable[growth.indexOf(Math.max(...growth))];
  const { trace, zeros } = mathieuFloquet(a[j], q[j]);
  const axes = unstable.map(k => 'xyz'[k]).join(', ');
  if (q[j] === 0.0) return { axes, cause: 'bias', advice: `ONLY THE DC BIAS HOLDS ${'xyz'[j]}: MAKE U_dc POSITIVE` };
  if (trace > 2.0 && zeros === 0) {
    return { axes, cause: 'bias', advice: 'RAISE THE RF VOLTAGE, LOWER ITS FREQUENCY OR REDUCE |U_dc|' };
  }
  return { axes, cause: 'rf', advice: 'LOWER THE RF VOLTAGE OR RAISE ITS FREQUENCY' };
}

/**
 * Computes Paul trap Mathieu parameters, exact Floquet stability, secular frequencies, the displacement
 * and the excess micromotion of the static forces, and the one-sided PSDs of the motion. An unstable axis
 * has no secular frequency, no mean position and no stationary spectrum: they are null.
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
  const betaArr = [null, null, null];
  const fSecKHz = [null, null, null];
  const stableAxes = [false, false, false];
  const growthRates = [0, 0, 0];

  for (let j = 0; j < 3; j++) {
    const aj = (4.0 * Q * kG * p.U_dc * dcGeom[j]) / (m * z0 * z0 * omegaRF * omegaRF);
    const qj = (2.0 * Q * kG * p.V_rf * rfGeom[j]) / (m * r0 * r0 * omegaRF * omegaRF);
    aArr[j] = aj;
    qArr[j] = qj;
    const isSt = mathieuStable(aj, qj);
    stableAxes[j] = isSt;
    if (isSt) {
      betaArr[j] = mathieuCharacteristicExponent(aj, qj);
      fSecKHz[j] = 0.5 * betaArr[j] * p.f_rf_kHz;
    } else {
      growthRates[j] = Math.log(Math.max(1.0, mathieuFloquetMultiplier(aj, qj))) * (omegaRF / HZ);
    }
  }

  const isStable = stableAxes[0] && stableAxes[1] && stableAxes[2];
  const maxGrowthRate = Math.max(...growthRates);

  // Gas damping (Epstein kinetic theory matching levisim Gas/Trap)
  const Pgas = p.pressure_mbar * MBAR;
  const Tgas = p.temperature_K;
  const vth = Math.sqrt((8.0 * KB * Tgas) / (PI * M_AIR));
  const GammaGas = (1.0 + PI / 8.0) * (1.0 / (p.density_kg_m3 * r)) * ((M_AIR * vth * Pgas) / (KB * Tgas));

  // Electrode voltage noise force PSD: S_F = Q^2 S_V / r0^2 (one-sided)
  const Sv = Math.pow(p.voltage_noise_nV_rtHz * 1e-9, 2);
  const SfElec = (Q * Q * Sv) / (r0 * r0);
  const SfTh = 4.0 * m * KB * Tgas * GammaGas;
  const SfTot = SfTh + SfElec;

  // Static forces: the stray field along x, and the weight along the vertical, which is y in the linear
  // trap (rods horizontal) and the symmetry axis z in the ring trap. Each pushes the particle off the rf
  // null, where the rf field shakes it: excess micromotion.
  const vertical = isRing ? 2 : 1;
  const staticForce = [Q * p.E_stray_V_m, 0.0, 0.0];
  staticForce[vertical] = -m * G_ACCEL;
  const shift = [null, null, null];
  const micromotion = [null, null, null];
  for (let j = 0; j < 3; j++) {
    if (!stableAxes[j]) continue;
    const { c0, c1Amp } = mathieuStaticResponse(aArr[j], qArr[j]);
    const f0 = (4.0 * staticForce[j]) / (m * omegaRF * omegaRF);
    shift[j] = c0 * f0;
    micromotion[j] = c1Amp * Math.abs(f0);
  }

  // Dynamic frequency grid spanning secular frequencies + first RF micromotion sidebands
  // the window starts below the slowest secular line, however slow a weak trap makes it
  const stableF = fSecKHz.filter(f => f > 0);
  const fMinKHz = Math.min(0.05, 0.3 * Math.min(...stableF, Infinity));
  const fMaxKHz = Math.max(p.f_rf_kHz * 1.35, 2.2 * Math.max(...stableF, 0.0));
  // uniform grid plus points packed around each secular line and its two micromotion sidebands
  const resonances = [];
  for (const fs of stableF) {
    resonances.push([fs, GammaGas / KHZ]);
    resonances.push([Math.abs(p.f_rf_kHz - fs), GammaGas / KHZ]);
    resonances.push([p.f_rf_kHz + fs, GammaGas / KHZ]);
  }
  const f_kHz = resonanceGrid(fMinKHz, fMaxKHz, p.num_points, resonances);

  // S_x(ω) = (S_F/m²)·(4/Ω_rf²)²·Σ|y_n/f|²: noise at every ω + nΩ_rf moves the particle at ω. The excess
  // micromotion is a coherent line of area amplitude²/2 at Ω_rf, drawn 3 % of Ω_rf wide.
  const noise = (SfTot / (m * m)) * (4.0 / (omegaRF * omegaRF)) ** 2;
  const bw = Math.max(2.0 * GammaGas, 0.015 * omegaRF);
  const psd = j => (stableAxes[j] ? f_kHz.map(f => {
    const { re, im, sum } = hillFraction(aArr[j], qArr[j], (2.0 * f) / p.f_rf_kHz, GammaGas / omegaRF);
    const excess = (micromotion[j] ** 2 / bw) / (1.0 + ((f * KHZ - omegaRF) / bw) ** 2);
    return (noise * sum) / (re * re + im * im) + excess;
  }) : null);

  const um = x => (x === null ? null : x * 1e6);
  return {
    engine: 'js-paul',
    f_kHz,
    Sxx: psd(0),
    Syy: psd(1),
    Szz: psd(2),
    boundaries: mathieuStabilityBoundaries(80),
    telemetry: {
      is_stable: isStable,
      stable_axes: stableAxes,
      max_growth_rate: maxGrowthRate,
      a: aArr,
      q: qArr,
      beta: betaArr,
      fx_kHz: fSecKHz[0],
      fy_kHz: fSecKHz[1],
      fz_kHz: fSecKHz[2],
      f_rf_kHz: p.f_rf_kHz,
      gamma_gas_Hz: GammaGas / HZ,
      mass_fg: m * 1e18,
      x_eq_stray_um: um(shift[0]),
      x_micromotion_um: um(micromotion[0]),
      vertical_axis: 'xyz'[vertical],
      sag_um: um(shift[vertical]),
      sag_micromotion_um: um(micromotion[vertical]),
    },
  };
}
