/**
 * Exact ES module port of levisim.multiphysics.two_tone (two_tone_rwa_steady_state,
 * quantum_cooperativity, analytic_log_negativity) and levisim.analysis.gaussian_states
 * (partially_transposed_symplectic_eigenvalues, log_negativity, mean_phonon_numbers, purity).
 *
 * Solves the exact 6x6 continuous-time Lyapunov equation A_q V + V A_q^T + D_q = 0
 * in the frame rotating at ν = (Ω_x + Ω_y)/2 via exact 21x21 symmetric linear solve.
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

/**
 * Solves the 6x6 symmetric continuous Lyapunov equation A V + V A^T + D = 0
 * by mapping symmetric V (21 unknowns) to a 21x21 linear system.
 */
function solveLyapunov6x6(A, D) {
  const N = 6;
  const idxMap = [];
  const pairToIdx = Array.from({ length: N }, () => new Int32Array(N));
  for (let i = 0; i < N; i++) {
    for (let j = i; j < N; j++) {
      pairToIdx[i][j] = pairToIdx[j][i] = idxMap.length;
      idxMap.push([i, j]);
    }
  }
  const M = 21;
  const L = new Float64Array(M * M);
  const rhs = new Float64Array(M);

  for (let row = 0; row < M; row++) {
    const [i, j] = idxMap[row];
    rhs[row] = -D[i * N + j];
    for (let k = 0; k < N; k++) {
      // (A V)_{ij} = sum_k A_{ik} V_{kj}
      L[row * M + pairToIdx[k][j]] += A[i * N + k];
      // (V A^T)_{ij} = sum_k V_{ik} A_{jk}
      L[row * M + pairToIdx[i][k]] += A[j * N + k];
    }
  }
  const sol = solveLinearReal(M, L, rhs);
  if (!sol) return null;
  const V = new Float64Array(N * N);
  for (let row = 0; row < M; row++) {
    const [i, j] = idxMap[row];
    V[i * N + j] = V[j * N + i] = sol[row];
  }
  return V;
}

/**
 * Checks whether a 6x6 symmetric matrix V is positive definite (Sylvester's criterion via Cholesky).
 */
function isPositiveDefinite6x6(V) {
  const N = 6;
  const L = new Float64Array(N * N);
  for (let i = 0; i < N; i++) {
    for (let j = 0; j <= i; j++) {
      let s = V[i * N + j];
      for (let k = 0; k < j; k++) s -= L[i * N + k] * L[j * N + k];
      if (i === j) {
        if (!(s > 1e-12)) return false;
        L[i * N + j] = Math.sqrt(s);
      } else {
        L[i * N + j] = s / L[j * N + j];
      }
    }
  }
  return true;
}

/**
 * Computes exact 2-mode Gaussian entanglement measures from the 4x4 mechanical covariance matrix Vm
 * (vacuum = I_4, ordering [X1, P1, X2, P2]): ν̃_-, E_N, mean phonons (n_x, n_y), and purity.
 */
function gaussianMeasures4x4(V) {
  const det2 = (a, b, c, d) => a * d - b * c;
  const detA = det2(V[0], V[1], V[4], V[5]);
  const detB = det2(V[10], V[11], V[14], V[15]);
  const detC = det2(V[2], V[3], V[6], V[7]);

  // 4x4 determinant via 2x2 block cofactor expansion
  const m = (r, c) => V[r * 4 + c];
  const det3 = (r0, r1, r2, c0, c1, c2) =>
    m(r0, c0) * (m(r1, c1) * m(r2, c2) - m(r1, c2) * m(r2, c1))
    - m(r0, c1) * (m(r1, c0) * m(r2, c2) - m(r1, c2) * m(r2, c0))
    + m(r0, c2) * (m(r1, c0) * m(r2, c1) - m(r1, c1) * m(r2, c0));
  const detV =
    m(0, 0) * det3(1, 2, 3, 1, 2, 3)
    - m(0, 1) * det3(1, 2, 3, 0, 2, 3)
    + m(0, 2) * det3(1, 2, 3, 0, 1, 3)
    - m(0, 3) * det3(1, 2, 3, 0, 1, 2);

  const deltaTilde = detA + detB - 2.0 * detC;
  const disc = Math.max(0.0, deltaTilde * deltaTilde - 4.0 * detV);
  const nuMinSq = Math.max(1e-12, 0.5 * (deltaTilde - Math.sqrt(disc)));
  const nuTilde = Math.sqrt(nuMinSq);
  const E_N = Math.max(0.0, -Math.log(nuTilde));

  const nx = Math.max(0.0, 0.25 * (V[0] + V[5] - 2.0));
  const ny = Math.max(0.0, 0.25 * (V[10] + V[15] - 2.0));
  const purity = detV > 0 ? 1.0 / Math.sqrt(detV) : 0.0;
  // Exact optimised Duan witness: min_{θ1, θ2, a} (Var u + Var v) / (2(a^2 + a^-2))
  // Closed-form minimum over local rotations and weight a (< 1 certifies entanglement)
  const trA = V[0] + V[5];
  const trB = V[10] + V[15];
  const corrMag = Math.hypot(V[2] - V[7], V[3] + V[6]);
  const duanMin = 0.25 * (trA + trB - Math.hypot(trA - trB, 2.0 * corrMag));

  return { nu_tilde: nuTilde, E_N, nx, ny, purity, duan_ratio: duanMin };
}

/**
 * Solves a single operating point of the 2-tone RWA model (matching two_tone_rwa_steady_state).
 */
export function solveTwoTonePointJS(p, ratioOverride = null) {
  const ratio = ratioOverride !== null ? ratioOverride : p.ratio;
  const Ox = p.omega_x_kHz * KHZ;
  const Oy = p.omega_y_kHz * KHZ;
  const nu = 0.5 * (Ox + Oy);
  const dO = 0.5 * (Ox - Oy);
  const kappa = p.kappa_kHz * KHZ;

  const gxRaw = DEPLANO2025.gx_kHz * KHZ * p.coupling_scale;
  const gyRaw = DEPLANO2025.gy_kHz * KHZ * p.coupling_scale;
  const gRms = Math.sqrt(0.5 * (gxRaw * gxRaw + gyRaw * gyRaw));
  const gx = p.balanced ? gRms : gxRaw;
  const gy = p.balanced ? gRms : gyRaw;

  const heatX = DEPLANO2025.gamma_x_dec_kHz * KHZ * p.gamma_scale;
  const heatY = DEPLANO2025.gamma_y_dec_kHz * KHZ * p.gamma_scale;
  // Exact Bose-Einstein bath damping Γ_j = Γ_dec,j / n_BE(Ω_j, 300 K) matching deplano2025_multitrap
  const Tbath = 300.0;
  const nBeX = 1.0 / Math.expm1((HBAR * Ox) / (KB * Tbath));
  const nBeY = 1.0 / Math.expm1((HBAR * Oy) / (KB * Tbath));
  const gamX = heatX / nBeX;
  const gamY = heatY / nBeY;

  // Tone amplitudes: c_- = 1/sqrt(1 + r^2), c_+ = r * exp(i phi) / sqrt(1 + r^2) (fixed_total_power)
  const norm = p.fixed_total_power ? Math.sqrt(1.0 + ratio * ratio) : 1.0;
  const cm = 1.0 / norm;
  const phi = p.relative_phase_deg * DEG;
  const cpRe = (ratio / norm) * Math.cos(phi);
  const cpIm = (ratio / norm) * Math.sin(phi);
  const power = cm * cm + cpRe * cpRe + cpIm * cpIm;

  // Build 6x6 real quadrature drift A_q in ordering (X_c, P_c, X_x, P_x, X_y, P_y)
  // From d(a)/dt = -κ/2 a + i G (c_- b + c_+ b†), with X = b + b†, P = i(b† - b):
  // Let s_j = G_j (c_- + c_+), d_j = G_j (c_- - c_+)
  // Exact mapping from complex A (in a, a†, bx, bx†, by, by†) to real A_q = U A U^{-1}:
  // U_mode = [[1, 1], [-i, i]], U_mode^{-1} = 0.5 * [[1, i], [1, -i]]
  const N = 6;
  const Ar = new Float64Array(N * N);
  const Ai = new Float64Array(N * N);
  Ar[0 * N + 0] = -0.5 * kappa;
  Ar[1 * N + 1] = -0.5 * kappa;

  const modes = [
    { idx: 2, G: gx, det: dO, gam: gamX, Om: Ox },
    { idx: 4, G: gy, det: -dO, gam: gamY, Om: Oy },
  ];
  for (const mo of modes) {
    const ii = mo.idx;
    const G = mo.G;
    // Cavity row 0 (a): i*G*c_- on b, i*G*c_+ on b†
    Ar[0 * N + ii] = 0.0;              Ai[0 * N + ii] = G * cm;
    Ar[0 * N + ii + 1] = -G * cpIm;    Ai[0 * N + ii + 1] = G * cpRe;
    // Cavity row 1 (a†): -i*G*c_+* on b, -i*G*c_- on b†
    Ar[1 * N + ii] = -G * cpIm;        Ai[1 * N + ii] = -G * cpRe;
    Ar[1 * N + ii + 1] = 0.0;          Ai[1 * N + ii + 1] = -G * cm;

    // Mech row ii (b): i*G*c_- on a, i*G*c_+ on a†
    Ar[ii * N + 0] = 0.0;              Ai[ii * N + 0] = G * cm;
    Ar[ii * N + 1] = -G * cpIm;        Ai[ii * N + 1] = G * cpRe;
    Ar[ii * N + ii] = -0.5 * mo.gam;   Ai[ii * N + ii] = -mo.det;

    // Mech row ii+1 (b†): -i*G*c_+* on a, -i*G*c_- on a†
    Ar[(ii + 1) * N + 0] = -G * cpIm;  Ai[(ii + 1) * N + 0] = -G * cpRe;
    Ar[(ii + 1) * N + 1] = 0.0;        Ai[(ii + 1) * N + 1] = -G * cm;
    Ar[(ii + 1) * N + ii + 1] = -0.5 * mo.gam; Ai[(ii + 1) * N + ii + 1] = mo.det;

    if (p.beat_visibility > 0) {
      const sq = (mo.Om * p.beat_visibility) / (2.0 * power);
      // A[ii, ii+1] = -i * sq * cm * cp
      Ar[ii * N + ii + 1] = sq * cm * cpIm;
      Ai[ii * N + ii + 1] = -sq * cm * cpRe;
      // A[ii+1, ii] = +i * sq * cm * cp*
      Ar[(ii + 1) * N + ii] = sq * cm * cpIm;
      Ai[(ii + 1) * N + ii] = sq * cm * cpRe;
    }
  }

  // Transform A_q = Re(U A U^{-1}) where each 2x2 block of U is [[1, 1], [-i, i]]
  const Aq = new Float64Array(N * N);
  for (let br = 0; br < 3; br++) {
    for (let bc = 0; bc < 3; bc++) {
      const r0 = 2 * br, c0 = 2 * bc;
      const a00r = Ar[r0 * N + c0],     a00i = Ai[r0 * N + c0];
      const a01r = Ar[r0 * N + c0 + 1], a01i = Ai[r0 * N + c0 + 1];
      const a10r = Ar[(r0 + 1) * N + c0],     a10i = Ai[(r0 + 1) * N + c0];
      const a11r = Ar[(r0 + 1) * N + c0 + 1], a11i = Ai[(r0 + 1) * N + c0 + 1];

      // U_2 * A_2 * U_2^{-1} (all real by Hermitian symmetry of Langevin eqs!)
      Aq[r0 * N + c0]         = 0.5 * (a00r + a01r + a10r + a11r);
      Aq[r0 * N + c0 + 1]     = 0.5 * (-a00i + a01i - a10i + a11i);
      Aq[(r0 + 1) * N + c0]   = 0.5 * (a00i + a01i - a10i - a11i);
      Aq[(r0 + 1) * N + c0 + 1] = 0.5 * (a00r - a01r - a10r + a11r);
    }
  }

  // Quadrature diffusion matrix D_q = diag(κ, κ, 2*heatX, 2*heatX, 2*heatY, 2*heatY)
  const Dq = new Float64Array(N * N);
  Dq[0 * N + 0] = kappa;
  Dq[1 * N + 1] = kappa;
  Dq[2 * N + 2] = 2.0 * heatX + gamX;
  Dq[3 * N + 3] = 2.0 * heatX + gamX;
  Dq[4 * N + 4] = 2.0 * heatY + gamY;
  Dq[5 * N + 5] = 2.0 * heatY + gamY;

  // Stability is determined directly from the Lyapunov solution (no arbitrary ratio cutoff)
  const V = solveLyapunov6x6(Aq, Dq);
  if (!V || !isPositiveDefinite6x6(V)) {
    return { stable: false, E_N: 0.0, nu_tilde: 99.0, nx: 999.0, ny: 999.0, purity: 0.0, duan_ratio: 99.0 };
  }

  // Extract 4x4 mechanical submatrix V[2:6, 2:6]
  const Vm = new Float64Array(16);
  for (let i = 0; i < 4; i++) {
    for (let j = 0; j < 4; j++) Vm[i * 4 + j] = V[(i + 2) * N + (j + 2)];
  }
  const meas = gaussianMeasures4x4(Vm);
  return { stable: true, ...meas };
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

  const current = solveTwoTonePointJS(p, p.ratio);

  const N = Math.max(8, Math.round(p.num_sweep));
  const ratios = new Array(N);
  const E_N_rwa = new Array(N);
  const E_N_analytic = new Array(N);
  const nu_rwa = new Array(N);
  const nu_analytic = new Array(N);

  for (let i = 0; i < N; i++) {
    const rat = 0.02 + (0.92 * i) / (N - 1);
    ratios[i] = rat;
    const pt = solveTwoTonePointJS(p, rat);
    E_N_rwa[i] = pt.stable ? pt.E_N : 0.0;
    nu_rwa[i] = pt.stable ? Math.min(3.0, pt.nu_tilde) : 3.0;
    const sqR = Math.atanh(Math.min(0.999, rat));
    const an = analyticLogNegativityJS(sqR, cooperativity, p.fixed_total_power);
    E_N_analytic[i] = an.E_N;
    nu_analytic[i] = Math.min(3.0, an.nu_tilde);
  }

  return {
    engine: 'js-two-tone-rwa',
    sweep: { ratios, E_N_rwa, E_N_analytic, nu_rwa, nu_analytic },
    telemetry: {
      stable: current.stable,
      is_entangled: current.stable && current.E_N > 1e-6,
      E_N: current.E_N,
      nu_tilde: current.nu_tilde,
      nx: current.nx,
      ny: current.ny,
      purity: current.purity,
      duan_ratio: current.duan_ratio,
      cooperativity,
      threshold_C: p.fixed_total_power ? 2.0 + 2.0 * Math.SQRT2 : 4.0,
      squeezing_r: p.ratio < 1.0 ? Math.atanh(p.ratio) : null,
      nu_bar_kHz: 0.5 * (p.omega_x_kHz + p.omega_y_kHz),
    },
  };
}
