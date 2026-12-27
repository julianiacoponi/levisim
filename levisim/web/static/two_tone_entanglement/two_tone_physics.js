/**
 * ES module port of levisim.multiphysics.two_tone and levisim.analysis.gaussian_states: the steady state of the x and y
 * motion of one particle that a red tone (amplitude c_-) and a blue tone (c_+) couple to a cavity, and its entanglement.
 *
 * Everything is written in the frame that rotates at ν = (Ω_x + Ω_y)/2, for the quadratures (X_c, P_c, X_x, P_x, X_y, P_y)
 * with X = b + b†, P = -i(b - b†) (vacuum: variance 1). Two models:
 *
 *   exact   all terms, including those that rotate at ±2ν (as two_tone_steady_state). The state repeats with the period
 *           π/ν; E_N, ν̃, the phonon numbers, the purity and the Duan ratio are averages over it. The read-outs use it.
 *   RWA     the rotating-wave approximation, without the terms at ±2ν (as two_tone_rwa_steady_state): a constant state
 *           from one linear equation, fast enough for a whole curve. It is good where κ is well below ν, and shows too
 *           much entanglement elsewhere.
 */

export const PI = Math.PI;
export const HBAR = 1.0545718176461565e-34;
export const KB = 1.380649e-23;
export const KHZ = 2.0 * PI * 1e3;
export const DEG = PI / 180.0;

// Deplano et al., Nat. Commun. 16, 4215 (2025), Table 1 baseline
export const DEPLANO2025 = {
  omega_x_kHz: 122.17,
  omega_y_kHz: 109.37,
  gx_kHz: 14.13,
  gy_kHz: 10.37,
  gamma_x_dec_kHz: 4.03,
  gamma_y_dec_kHz: 3.05,
  kappa_kHz: 57.0,
};

export const DEFAULT_TWO_TONE_PARAMS = {
  ratio: 0.45,            // G_+ / G_- drive ratio (unstable near >= 1)
  gamma_scale: 0.35,      // Heating rate multiplier (1.0 = Deplano 2025; <= 0.48 entangles when balanced)
  coupling_scale: 1.0,    // Coupling multiplier on g_x, g_y
  balanced: true,         // Replace g_x, g_y by RMS coupling so G_x = G_y
  beat_visibility: 0.0,   // Trap intensity beat visibility v in [0, 1]
  fixed_total_power: true,
  relative_phase_deg: 0.0,
  omega_x_kHz: DEPLANO2025.omega_x_kHz,
  omega_y_kHz: DEPLANO2025.omega_y_kHz,
  kappa_kHz: DEPLANO2025.kappa_kHz,
  num_sweep: 64,
};

/**
 * Solves a real dense N x N linear system M x = b via Gaussian elimination with partial pivoting.
 */
function solveLinearReal(n, M, b) {
  const A = Float64Array.from(M);
  const x = Float64Array.from(b);
  for (let col = 0; col < n; col++) {
    let piv = col;
    let maxV = Math.abs(A[col * n + col]);
    for (let r = col + 1; r < n; r++) {
      const v = Math.abs(A[r * n + col]);
      if (v > maxV) { maxV = v; piv = r; }
    }
    if (maxV < 1e-24) return null;
    if (piv !== col) {
      for (let c = col; c < n; c++) {
        const tmp = A[col * n + c]; A[col * n + c] = A[piv * n + c]; A[piv * n + c] = tmp;
      }
      const tb = x[col]; x[col] = x[piv]; x[piv] = tb;
    }
    const diag = A[col * n + col];
    for (let r = col + 1; r < n; r++) {
      const f = A[r * n + col] / diag;
      if (f === 0) continue;
      for (let c = col; c < n; c++) A[r * n + c] -= f * A[col * n + c];
      x[r] -= f * x[col];
    }
  }
  for (let r = n - 1; r >= 0; r--) {
    let sum = x[r];
    for (let c = r + 1; c < n; c++) sum -= A[r * n + c] * x[c];
    x[r] = sum / A[r * n + r];
  }
  return x;
}

const N = 6;                       // quadratures: cavity, x motion, y motion
const UPPER = [];                  // the 21 independent elements of a symmetric 6x6 matrix
for (let i = 0; i < N; i++) for (let j = i; j < N; j++) UPPER.push([i, j]);

/** C = A B for 6x6 matrices stored by rows. */
function multiply(A, B) {
  const C = new Float64Array(N * N);
  for (let i = 0; i < N; i++) {
    for (let k = 0; k < N; k++) {
      const a = A[i * N + k];
      if (a === 0) continue;
      for (let j = 0; j < N; j++) C[i * N + j] += a * B[k * N + j];
    }
  }
  return C;
}

/** Mᵀ. */
function transpose(M) {
  const T = new Float64Array(N * N);
  for (let i = 0; i < N; i++) for (let j = 0; j < N; j++) T[j * N + i] = M[i * N + j];
  return T;
}

/** A + f B, element by element. */
function plus(A, B, f = 1.0) {
  const C = new Float64Array(A.length);
  for (let i = 0; i < A.length; i++) C[i] = A[i] + f * B[i];
  return C;
}

/** A V + V Aᵀ, for a symmetric V. */
function anticommutator(A, V) {
  const M = multiply(A, V);
  return plus(M, transpose(M));
}

/** Φ V Φᵀ. */
function sandwich(Phi, V) {
  return multiply(multiply(Phi, V), transpose(Phi));
}

/**
 * The symmetric 6x6 matrix V with L(V) = -D, for a linear map L given as a function; null if there is none. The
 * second pass refines the solution: next to a motion that the cavity does not cool (Ω_x = Ω_y: 10⁷ phonons) the first
 * one leaves an error of about 0.1 in the variances of order 1.
 */
function solveSymmetric(L, D) {
  const n = UPPER.length;
  const M = new Float64Array(n * n);
  UPPER.forEach(([i, j], column) => {
    const unit = new Float64Array(N * N);
    unit[i * N + j] = unit[j * N + i] = 1.0;
    const image = L(unit);
    UPPER.forEach(([k, l], row) => { M[row * n + column] = image[k * N + l]; });
  });
  const V = new Float64Array(N * N);
  for (let pass = 0; pass < 2; pass++) {
    const image = L(V);
    const correction = solveLinearReal(n, M, UPPER.map(([k, l]) => -D[k * N + l] - image[k * N + l]));
    if (!correction) return null;
    UPPER.forEach(([i, j], index) => {
      V[i * N + j] += correction[index];
      V[j * N + i] = V[i * N + j];
    });
  }
  return V;
}

/** Lower-triangular Cholesky factor of a symmetric n x n matrix, null if it is not positive definite. */
function cholesky(V, n) {
  const L = new Float64Array(n * n);
  for (let i = 0; i < n; i++) {
    for (let j = 0; j <= i; j++) {
      let s = V[i * n + j];
      for (let k = 0; k < j; k++) s -= L[i * n + k] * L[j * n + k];
      if (i !== j) L[i * n + j] = s / L[j * n + j];
      else if (s > 1e-12) L[i * n + i] = Math.sqrt(s);
      else return null;
    }
  }
  return L;
}

/**
 * Entanglement of the two motions from the 6x6 covariance matrix: the smaller symplectic eigenvalue ν̃ of the partially
 * transposed state, E_N = max(0, -ln ν̃), the phonon numbers, the purity and the Duan ratio.
 */
function gaussianMeasures(V6) {
  const V = Float64Array.from({ length: 16 }, (_, index) => V6[(2 + Math.floor(index / 4)) * N + 2 + (index % 4)]);
  const L = cholesky(V, 4);
  const root = L[0] * L[5] * L[10] * L[15];           // √det V

  // With the momentum of y reversed, the eigenvalues ±iν̃ of the antisymmetric K = LᵀΩL follow without any
  // difference of large numbers: ν̃₊ ± ν̃₋ are the lengths of its self-dual and anti-self-dual parts, ν̃₊ν̃₋ = √det V
  const k = (i, j) => L[i] * L[4 + j] - L[4 + i] * L[j] - L[8 + i] * L[12 + j] + L[12 + i] * L[8 + j];
  const nuPlus = 0.5 * (Math.hypot(k(0, 1) + k(2, 3), k(0, 2) - k(1, 3), k(0, 3) + k(1, 2))
    + Math.hypot(k(0, 1) - k(2, 3), k(0, 2) + k(1, 3), k(0, 3) - k(1, 2)));
  const nuTilde = root / nuPlus;

  // Duan ratio (Var u + Var v) / (2(a² + a⁻²)), minimised over the local rotations and the weight a in closed form
  const trA = V[0] + V[5];
  const trB = V[10] + V[15];
  const corrMag = Math.hypot(V[2] - V[7], V[3] + V[6]);
  return {
    E_N: Math.max(0.0, -Math.log(nuTilde)),
    nu_tilde: nuTilde,
    nx: Math.max(0.0, 0.25 * (trA - 2.0)),
    ny: Math.max(0.0, 0.25 * (trB - 2.0)),
    purity: 1.0 / root,
    duan_ratio: 0.25 * (trA + trB - Math.hypot(trA - trB, 2.0 * corrMag)),
  };
}

/** Rates [rad/s] and tone amplitudes of a set of controls, as deplano2025_multitrap and two_tone_drive of levisim. */
function systemOf(p, ratio) {
  const Ox = p.omega_x_kHz * KHZ;
  const Oy = p.omega_y_kHz * KHZ;
  const nu = 0.5 * (Ox + Oy);
  const gx = DEPLANO2025.gx_kHz * KHZ * p.coupling_scale;
  const gy = DEPLANO2025.gy_kHz * KHZ * p.coupling_scale;
  const gRms = Math.sqrt(0.5 * (gx * gx + gy * gy));
  const Tbath = 300.0;
  const motion = (Omega, G, gammaDec_kHz) => {
    const heating = gammaDec_kHz * KHZ * p.gamma_scale;
    // damping by the same bath: the heating rate over the Bose-Einstein occupation at 300 K
    return { Omega, G, detuning: Omega - nu, heating, damping: heating * Math.expm1((HBAR * Omega) / (KB * Tbath)) };
  };
  const norm = p.fixed_total_power ? Math.sqrt(1.0 + ratio * ratio) : 1.0;
  const phi = p.relative_phase_deg * DEG;
  return {
    nu,
    kappa: p.kappa_kHz * KHZ,
    motions: [
      motion(Ox, p.balanced ? gRms : gx, DEPLANO2025.gamma_x_dec_kHz),
      motion(Oy, p.balanced ? gRms : gy, DEPLANO2025.gamma_y_dec_kHz),
    ],
    red: 1.0 / norm,
    blueRe: (ratio / norm) * Math.cos(phi),
    blueIm: (ratio / norm) * Math.sin(phi),
    beat: p.beat_visibility / ((1.0 + ratio * ratio) / (norm * norm)),    // visibility over c_-² + |c_+|²
  };
}

/** Writes "d(mode r)/dt = α b + β b†" of mode c into the drift matrix of the quadratures. */
function setBlock(A, r, c, alphaRe, alphaIm, betaRe, betaIm) {
  A[r * N + c] = alphaRe + betaRe;
  A[r * N + c + 1] = betaIm - alphaIm;
  A[(r + 1) * N + c] = alphaIm + betaIm;
  A[(r + 1) * N + c + 1] = alphaRe - betaRe;
}

/**
 * Drift matrix at the time t, or without the terms at ±2ν (t = null: the rotating-wave approximation).
 *
 * The cavity sees the motion as m b + q b†, with m = c_- + c_+ e^{-2iνt} and q = c_+ + c_- e^{2iνt}. The beat of the tones
 * modulates the trap stiffness by ε(t) = 2v Re(c_- c_+* e^{2iνt}) / (c_-² + |c_+|²).
 */
function driftMatrix(s, t) {
  const cos = t === null ? 0.0 : Math.cos(2.0 * s.nu * t);
  const sin = t === null ? 0.0 : Math.sin(2.0 * s.nu * t);
  const mRe = s.red + s.blueRe * cos + s.blueIm * sin;
  const mIm = s.blueIm * cos - s.blueRe * sin;
  const qRe = s.blueRe + s.red * cos;
  const qIm = s.blueIm + s.red * sin;
  const eps = 2.0 * s.beat * s.red * (s.blueRe * cos + s.blueIm * sin);
  // ε(t) e^{2iνt}, of which the rotating-wave approximation keeps the constant part
  const eRe = t === null ? s.beat * s.red * s.blueRe : eps * cos;
  const eIm = t === null ? s.beat * s.red * s.blueIm : eps * sin;

  const A = new Float64Array(N * N);
  setBlock(A, 0, 0, -0.5 * s.kappa, 0.0, 0.0, 0.0);
  s.motions.forEach((b, j) => {
    const r = 2 + 2 * j;
    setBlock(A, 0, r, -b.G * mIm, b.G * mRe, -b.G * qIm, b.G * qRe);       // i G (m b + q b†)
    setBlock(A, r, 0, b.G * mIm, b.G * mRe, -b.G * qIm, b.G * qRe);        // i G (m* a + q a†)
    setBlock(A, r, r, -0.5 * b.damping, -b.detuning - 0.5 * b.Omega * eps, 0.5 * b.Omega * eIm, -0.5 * b.Omega * eRe);
  });
  return A;
}

/** Diffusion matrix: vacuum noise at the cavity mirror, heating and damping of the two motions. */
function diffusionMatrix(s) {
  const D = new Float64Array(N * N);
  D[0] = D[N + 1] = s.kappa;
  s.motions.forEach((b, j) => {
    const r = 2 + 2 * j;
    D[r * N + r] = D[(r + 1) * N + r + 1] = 2.0 * b.heating + b.damping;
  });
  return D;
}

/** The rotating-wave steady state, A V + V Aᵀ + D = 0; it exists if and only if the solution is positive definite. */
export function solveTwoTonePointJS(p, ratioOverride = null) {
  const s = systemOf(p, ratioOverride !== null ? ratioOverride : p.ratio);
  const A = driftMatrix(s, null);
  const V = solveSymmetric(X => anticommutator(A, X), diffusionMatrix(s));
  if (!V || !cholesky(V, N)) {
    return { stable: false, E_N: 0.0, nu_tilde: 99.0, nx: 999.0, ny: 999.0, purity: 0.0, duan_ratio: 99.0 };
  }
  return { stable: true, ...gaussianMeasures(V) };
}

const SAMPLES = 8;   // times per period π/ν, i.e. the 16 per 2π/ν of the server

/** Time derivative of y = (Φ, W): dΦ/dt = AΦ and, for the symmetric W, dW/dt = AW + WAᵀ + D. */
function derivative(A, D, y, out) {
  const W = N * N;                 // where W starts in y
  for (let i = 0; i < N; i++) {
    for (let j = 0; j < N; j++) {
      let phi = 0.0;
      let w = D[i * N + j];
      for (let k = 0; k < N; k++) {
        phi += A[i * N + k] * y[k * N + j];
        w += A[i * N + k] * y[W + k * N + j] + A[j * N + k] * y[W + k * N + i];
      }
      out[i * N + j] = phi;
      out[W + i * N + j] = w;
    }
  }
}

/**
 * The exact periodic steady state, averaged over a period.
 *
 * V(t) = Φ V(0) Φᵀ + W, where the propagator Φ and the noise W follow from A(t) and D (4th-order Runge-Kutta). The state
 * repeats itself for the V(0) with V(0) = Φ V(0) Φᵀ + W after one period, which is positive definite if and only if
 * the drive is stable.
 */
export function solveTwoToneExactJS(p) {
  const s = systemOf(p, p.ratio);
  const D = diffusionMatrix(s);
  const period = PI / s.nu;
  const substeps = Math.ceil(10 + 0.25 * s.kappa * period);
  const h = period / (SAMPLES * substeps);

  const size = 2 * N * N;
  const y = new Float64Array(size);
  for (let i = 0; i < N; i++) y[i * N + i] = 1.0;
  const [k1, k2, k3, k4, stage] = Array.from({ length: 5 }, () => new Float64Array(size));
  const move = (slope, dt) => { for (let i = 0; i < size; i++) stage[i] = y[i] + dt * slope[i]; };
  const samples = [];
  let A = driftMatrix(s, 0.0);
  for (let n = 0; n < SAMPLES * substeps; n++) {
    if (n % substeps === 0) samples.push([y.slice(0, N * N), y.slice(N * N)]);
    const middle = driftMatrix(s, (n + 0.5) * h);
    const end = driftMatrix(s, (n + 1) * h);
    derivative(A, D, y, k1);
    move(k1, h / 2); derivative(middle, D, stage, k2);
    move(k2, h / 2); derivative(middle, D, stage, k3);
    move(k3, h); derivative(end, D, stage, k4);
    for (let i = 0; i < size; i++) y[i] += (h / 6) * (k1[i] + 2 * k2[i] + 2 * k3[i] + k4[i]);
    A = end;
  }

  const Phi = y.slice(0, N * N);
  const V0 = solveSymmetric(X => plus(sandwich(Phi, X), X, -1.0), y.slice(N * N));
  if (!V0 || !cholesky(V0, N)) return { stable: false };
  const states = samples.map(([F, W]) => gaussianMeasures(plus(sandwich(F, V0), W)));
  const mean = { stable: true };
  for (const key of Object.keys(states[0])) mean[key] = states.reduce((sum, m) => sum + m[key], 0.0) / SAMPLES;
  return mean;
}

/**
 * What takes the steady state away, and what helps; null if there is one. The beat of the tones modulates the trap at
 * 2ν, which drives each motion parametrically: at v = 0.4 this wins over the cooling from G_+/G_- = 0.13 on.
 */
export function twoToneInstability(p, telemetry) {
  if (telemetry.stable_floquet) return null;
  return p.ratio < 1.0 && p.beat_visibility > 0
    ? { cause: 'beat', advice: 'REDUCE THE INTENSITY BEAT OF THE TONES' }
    : { cause: 'blue tone', advice: 'KEEP THE BLUE TONE WEAKER THAN THE RED (G_+ < G_−)' };
}

/**
 * Analytic ideal logarithmic negativity matching levisim.multiphysics.two_tone.analytic_log_negativity.
 */
export function analyticLogNegativityJS(r, C, fixedTotalPower = true) {
  const nAdd = (fixedTotalPower ? Math.cosh(2.0 * r) : Math.cosh(r) ** 2) / Math.max(1e-12, C);
  const nuTilde = Math.exp(-2.0 * r) + 2.0 * nAdd;
  return { E_N: Math.max(0.0, -Math.log(nuTilde)), nu_tilde: nuTilde };
}

/**
 * Computes the current two-tone steady state + full sweep over G_+/G_- in [0.02, 0.94].
 */
export function computeTwoToneStateJS(rawParams = {}) {
  const p = { ...DEFAULT_TWO_TONE_PARAMS, ...rawParams };
  const Ox = p.omega_x_kHz * KHZ;
  const Oy = p.omega_y_kHz * KHZ;
  const kappa = p.kappa_kHz * KHZ;
  const gxRaw = DEPLANO2025.gx_kHz * KHZ * p.coupling_scale;
  const gyRaw = DEPLANO2025.gy_kHz * KHZ * p.coupling_scale;
  const meanG2 = 0.5 * (gxRaw * gxRaw + gyRaw * gyRaw);
  const meanHeat = 0.5 * (DEPLANO2025.gamma_x_dec_kHz + DEPLANO2025.gamma_y_dec_kHz) * KHZ * p.gamma_scale;
  const C_raw = (4.0 * meanG2) / (kappa * meanHeat);
  const lor = 1.0 / (1.0 + ((Ox - Oy) / kappa) ** 2);
  const cooperativity = C_raw * lor;

  const current = solveTwoTonePointJS(p);
  const exact = solveTwoToneExactJS(p);

  const count = Math.max(8, Math.round(p.num_sweep));
  const ratios = new Array(count);
  const E_N_rwa = new Array(count);          // null where the rotating-wave model has no steady state
  const E_N_analytic = new Array(count);
  const nu_rwa = new Array(count);
  const nu_analytic = new Array(count);

  for (let i = 0; i < count; i++) {
    const rat = 0.02 + (0.92 * i) / (count - 1);
    ratios[i] = rat;
    const pt = solveTwoTonePointJS(p, rat);
    E_N_rwa[i] = pt.stable ? pt.E_N : null;
    nu_rwa[i] = pt.stable ? Math.min(3.0, pt.nu_tilde) : null;
    const sqR = Math.atanh(Math.min(0.999, rat));
    const an = analyticLogNegativityJS(sqR, cooperativity, p.fixed_total_power);
    E_N_analytic[i] = an.E_N;
    nu_analytic[i] = Math.min(3.0, an.nu_tilde);
  }

  const entangledRwa = current.stable && current.E_N > 1e-6;
  const entangledExact = exact.stable && exact.E_N > 1e-6;
  const largerE_N = Math.max(current.E_N, exact.stable ? exact.E_N : 0.0);
  return {
    engine: 'js-two-tone',
    sweep: { ratios, E_N_rwa, E_N_analytic, nu_rwa, nu_analytic },
    telemetry: {
      stable: current.stable,
      is_entangled: entangledRwa,
      E_N: current.E_N,
      nu_tilde: current.nu_tilde,
      nx: current.nx,
      ny: current.ny,
      purity: current.purity,
      duan_ratio: current.duan_ratio,
      // the same quantities of the exact periodic state (null if it does not exist)
      stable_floquet: exact.stable,
      is_entangled_floquet: entangledExact,
      en_floquet: exact.stable ? exact.E_N : 0.0,
      nu_tilde_floquet: exact.stable ? exact.nu_tilde : null,
      nx_floquet: exact.stable ? exact.nx : null,
      ny_floquet: exact.stable ? exact.ny : null,
      purity_floquet: exact.stable ? exact.purity : null,
      duan_ratio_floquet: exact.stable ? exact.duan_ratio : null,
      rwa_valid: exact.stable === current.stable && entangledRwa === entangledExact
        && Math.abs(current.E_N - (exact.stable ? exact.E_N : 0.0)) <= Math.max(0.05, 0.2 * largerE_N),
      cooperativity,
      threshold_C: p.fixed_total_power ? 2.0 + 2.0 * Math.SQRT2 : 4.0,
      squeezing_r: p.ratio < 1.0 ? Math.atanh(p.ratio) : null,
      nu_bar_kHz: 0.5 * (p.omega_x_kHz + p.omega_y_kHz),
    },
  };
}
