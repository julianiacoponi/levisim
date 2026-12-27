/**
 * Exact ES module port of levisim's multi-particle coherent-scattering cavity QLT:
 *   - levisim/physics/cavity.py (Cavity)
 *   - levisim/multiphysics/dimension.py (Dimension)
 *   - levisim/multiphysics/multitrap/base.py (MultiTrapBase)
 *   - levisim/multiphysics/multitrap/linear_amplifier_mixin.py (LinearAmplifierMixin)
 *
 * Implements the full (2Nd+2) x (2Nd+2) Linear Amplifier Model (LAM) solution (N particles, d axes each)
 * T(ω) = (-iωI - A)^{-1}, exact homodyne S_hh(ω), heterodyne S_het(ω),
 * hybridised position PSDs S_jj(ω), cross-spectrum S_x1y1(ω), and exact complex
 * drift-matrix eigenvalues λ via Hessenberg QR iteration for live stability detection.
 *
 * Cross-verified against Python levisim.multiphysics.multitrap.MultiTrap in
 * tests/test_web_cavity.py.
 */
import { resonanceGrid } from '../shared/frequency_grid.js';

export const PI = Math.PI;
export const HBAR = 1.0545718176461565e-34;
export const C = 299792458.0;
export const KB = 1.380649e-23;
export const EPS0 = 8.8541878188e-12;
export const M_AIR = 4.8e-26;

export const HZ = 2.0 * PI;
export const KHZ = 1e3 * HZ;
export const DEG = PI / 180.0;
export const CM = 1e-2;
export const UM = 1e-6;
export const NM = 1e-9;
export const MW = 1e-3;
export const MBAR = 100.0;

// Built-in physical tweezers from MultiTrapBase.setup_levitated_physics
const BUILTIN_WAISTS_UM = [
  [0.9276, 1.0679],
  [0.950, 1.050],
  [0.975, 1.025],
  [0.965, 1.015],
  [0.940, 1.020],
  [0.930, 1.010],
  [0.915, 1.055],
  [0.925, 1.045],
];
const BUILTIN_PHASES_DEG = [0, 30, 20, 30, 40, 50, 60, 70];

export const DEFAULT_CAVITY_PARAMS = {
  mode: 'physical', // 'physical' | 'comb'
  num_traps: 2,
  axes_per_trap: 2, // 1 = 1D (x), 2 = 2D (xy), 3 = 3D (xyz)
  delta_kHz: -450.0,
  finesse: 40000.0,
  L_cm: 0.96,
  waist_um: 61.0,
  theta_hom_deg: 45.0,
  theta_tw_deg: 45.0,
  phi_sw_pi: 0.5, // standing-wave phase Φ / π (0 = antinode, 0.5 = node)
  phi2_deg: 30.0, // relative phase of 2nd tweezer (54.4°..125.6° is unstable for 2×2!)
  phi_deg_list: null, // optional per-tweezer phases [φ1, φ2, ...] (degrees)
  tweezer_waists_um: null, // optional [wx0, wy0] (μm) for every tweezer, in place of the built-in waists
  theta_deg_list: null, // optional per-tweezer polarisation angles [θ1, θ2, ...] (degrees)
  auto_freq: false, // when true, dynamically tracks active mechanical frequencies on x-axis
  power_mW: 485.0,
  wavelength_nm: 1064.0,
  radius_nm: 60.1,
  density: 1850.0, // of the particles, kg/m³
  eps_r: 1.98,
  pressure_mbar: 1e-6,
  temperature_K: 300.0,
  photon_recoil: true,
  // Iacoponi 2026 mode-comb parameters (used when mode === 'comb')
  comb_mid_kHz: 300.0,
  comb_span_kHz: 100.0,
  comb_g_kHz: -40.0,
  f_min_kHz: 122.0,
  f_max_kHz: 166.0,
  num_points: 300, // of the uniform grid; every line gets points of its own besides (resonanceGrid)
  telemetry_only: false, // when true, no spectra (for the maps and missions, which ask for the telemetry only)
};

// ---------------------------------------------------------------------------
// Complex linear algebra helpers (dense flat arrays: re[i*n+j], im[i*n+j])
// ---------------------------------------------------------------------------

/**
 * Inverts a complex n x n matrix (Ar + i Ai) using partial-pivoting Gaussian elimination.
 * Writes result into (Tr, Ti) flat Float64Arrays of length n*n.
 */
function invertComplexMatrix(n, Ar, Ai, Tr, Ti) {
  const cols = 2 * n;
  const Mr = new Float64Array(n * cols);
  const Mi = new Float64Array(n * cols);
  // The rows are eliminated from the last to the first: a particle's rows hold zeros for the other particles, and
  // stay sparse as long as the light's two rows, which couple to every motion, come last.
  for (let i = 0; i < n; i++) {
    const rOff = (n - 1 - i) * cols;
    const aOff = i * n;
    for (let j = 0; j < n; j++) {
      Mr[rOff + (n - 1 - j)] = Ar[aOff + j];
      Mi[rOff + (n - 1 - j)] = Ai[aOff + j];
    }
    Mr[rOff + n + (n - 1 - i)] = 1.0;
  }

  for (let col = 0; col < n; col++) {
    let piv = col;
    let best = 0.0;
    for (let r = col; r < n; r++) {
      const idx = r * cols + col;
      const mag = Mr[idx] * Mr[idx] + Mi[idx] * Mi[idx];
      if (mag > best) {
        best = mag;
        piv = r;
      }
    }
    if (best < 1e-60) continue;

    if (piv !== col) {
      const cOff = col * cols;
      const pOff = piv * cols;
      for (let j = col; j < cols; j++) {
        let tmp = Mr[cOff + j]; Mr[cOff + j] = Mr[pOff + j]; Mr[pOff + j] = tmp;
        tmp = Mi[cOff + j]; Mi[cOff + j] = Mi[pOff + j]; Mi[pOff + j] = tmp;
      }
    }

    const cOff = col * cols;
    const pr = Mr[cOff + col];
    const pi = Mi[cOff + col];
    const invDen = 1.0 / (pr * pr + pi * pi);
    for (let j = col; j < cols; j++) {
      const a = Mr[cOff + j], b = Mi[cOff + j];
      Mr[cOff + j] = (a * pr + b * pi) * invDen;
      Mi[cOff + j] = (b * pr - a * pi) * invDen;
    }

    for (let r = 0; r < n; r++) {
      if (r === col) continue;
      const rOff = r * cols;
      const fr = Mr[rOff + col], fi = Mi[rOff + col];
      if (fr === 0.0 && fi === 0.0) continue;
      for (let j = col; j < cols; j++) {
        const cr = Mr[cOff + j], ci = Mi[cOff + j];
        Mr[rOff + j] -= fr * cr - fi * ci;
        Mi[rOff + j] -= fr * ci + fi * cr;
      }
    }
  }

  for (let i = 0; i < n; i++) {
    const rOff = (n - 1 - i) * cols;
    const tOff = i * n;
    for (let j = 0; j < n; j++) {
      Tr[tOff + j] = Mr[rOff + n + (n - 1 - j)];
      Ti[tOff + j] = Mi[rOff + n + (n - 1 - j)];
    }
  }
}

/**
 * Computes all complex eigenvalues of a general n x n complex matrix (Ar, Ai)
 * via similarity reduction to upper Hessenberg form (Householder reflections)
 * followed by Wilkinson-shifted complex QR iteration with deflation.
 *
 * Accurate to ~1e-11 relative error against numpy.linalg.eigvals for n <= 24.
 */
export function complexEigenvalues(n, ArIn, AiIn) {
  const Hr = new Float64Array(ArIn);
  const Hi = new Float64Array(AiIn);

  // 1. Scale matrix by max magnitude to keep QR well-conditioned across 10^6 rad/s frequencies
  let scale = 0.0;
  for (let i = 0; i < n * n; i++) {
    const m = Math.hypot(Hr[i], Hi[i]);
    if (m > scale) scale = m;
  }
  if (scale === 0.0) {
    return Array.from({ length: n }, () => ({ re: 0, im: 0 }));
  }
  const invScale = 1.0 / scale;
  for (let i = 0; i < n * n; i++) {
    Hr[i] *= invScale;
    Hi[i] *= invScale;
  }

  // 2. Reduction to upper Hessenberg form via complex Householder reflections
  const vr = new Float64Array(n);
  const vi = new Float64Array(n);
  for (let k = 0; k < n - 2; k++) {
    let norm2 = 0.0;
    for (let i = k + 1; i < n; i++) {
      const idx = i * n + k;
      norm2 += Hr[idx] * Hr[idx] + Hi[idx] * Hi[idx];
    }
    const norm = Math.sqrt(norm2);
    if (norm < 1e-15) continue;

    const x0r = Hr[(k + 1) * n + k];
    const x0i = Hi[(k + 1) * n + k];
    const x0abs = Math.hypot(x0r, x0i);
    // alpha = -exp(i arg(x0)) * norm
    const sr = x0abs > 0 ? x0r / x0abs : 1.0;
    const si = x0abs > 0 ? x0i / x0abs : 0.0;

    for (let i = k + 1; i < n; i++) {
      vr[i] = Hr[i * n + k];
      vi[i] = Hi[i * n + k];
    }
    vr[k + 1] += sr * norm;
    vi[k + 1] += si * norm;

    let vNorm2 = 0.0;
    for (let i = k + 1; i < n; i++) vNorm2 += vr[i] * vr[i] + vi[i] * vi[i];
    if (vNorm2 < 1e-30) continue;
    const beta = 2.0 / vNorm2;

    // Left multiply: H = (I - beta v v^H) H
    for (let j = k; j < n; j++) {
      let dr = 0.0, di = 0.0;
      for (let i = k + 1; i < n; i++) {
        // conj(v[i]) * H[i,j]
        const hr = Hr[i * n + j], hi = Hi[i * n + j];
        dr += vr[i] * hr + vi[i] * hi;
        di += vr[i] * hi - vi[i] * hr;
      }
      dr *= beta; di *= beta;
      for (let i = k + 1; i < n; i++) {
        Hr[i * n + j] -= vr[i] * dr - vi[i] * di;
        Hi[i * n + j] -= vr[i] * di + vi[i] * dr;
      }
    }

    // Right multiply: H = H (I - beta v v^H)
    for (let i = 0; i < n; i++) {
      let dr = 0.0, di = 0.0;
      for (let j = k + 1; j < n; j++) {
        // H[i,j] * v[j]
        const hr = Hr[i * n + j], hi = Hi[i * n + j];
        dr += hr * vr[j] - hi * vi[j];
        di += hr * vi[j] + hi * vr[j];
      }
      dr *= beta; di *= beta;
      for (let j = k + 1; j < n; j++) {
        // - d * conj(v[j])
        Hr[i * n + j] -= dr * vr[j] + di * vi[j];
        Hi[i * n + j] -= di * vr[j] - dr * vi[j];
      }
    }
    for (let i = k + 2; i < n; i++) {
      Hr[i * n + k] = 0.0;
      Hi[i * n + k] = 0.0;
    }
  }

  // 3. Shifted complex QR iteration with Givens rotations on upper Hessenberg H
  const eigs = [];
  const cs = new Float64Array(n);
  const snr = new Float64Array(n);
  const sni = new Float64Array(n);

  let m = n;
  let totalIter = 0;
  let subIter = 0;
  const maxTotal = 160 * n;

  while (m > 0 && totalIter < maxTotal) {
    totalIter++;
    if (m === 1) {
      eigs.push({ re: Hr[0] * scale, im: Hi[0] * scale });
      break;
    }

    // Check for deflation along subdiagonal
    let l = m - 1;
    while (l > 0) {
      const sub = Math.hypot(Hr[l * n + (l - 1)], Hi[l * n + (l - 1)]);
      const diagSum =
        Math.hypot(Hr[(l - 1) * n + (l - 1)], Hi[(l - 1) * n + (l - 1)]) +
        Math.hypot(Hr[l * n + l], Hi[l * n + l]);
      if (sub <= 1e-13 * Math.max(1e-12, diagSum)) {
        Hr[l * n + (l - 1)] = 0.0;
        Hi[l * n + (l - 1)] = 0.0;
        break;
      }
      l--;
    }

    if (l === m - 1) {
      eigs.push({ re: Hr[(m - 1) * n + (m - 1)] * scale, im: Hi[(m - 1) * n + (m - 1)] * scale });
      m--;
      subIter = 0;
      continue;
    }

    subIter++;
    // Wilkinson shift from trailing 2x2 block
    let shiftR, shiftI;
    if (subIter % 15 === 0) {
      // Exceptional shift to break any symmetry cycling
      shiftR = Hr[(m - 1) * n + (m - 1)] + 0.37;
      shiftI = Hi[(m - 1) * n + (m - 1)] + 0.61;
    } else {
      const aR = Hr[(m - 2) * n + (m - 2)], aI = Hi[(m - 2) * n + (m - 2)];
      const bR = Hr[(m - 2) * n + (m - 1)], bI = Hi[(m - 2) * n + (m - 1)];
      const cR = Hr[(m - 1) * n + (m - 2)], cI = Hi[(m - 1) * n + (m - 2)];
      const dR = Hr[(m - 1) * n + (m - 1)], dI = Hi[(m - 1) * n + (m - 1)];
      const trR = 0.5 * (aR + dR), trI = 0.5 * (aI + dI);
      const diffR = 0.5 * (aR - dR), diffI = 0.5 * (aI - dI);
      // disc = diff^2 + b*c
      const discR = (diffR * diffR - diffI * diffI) + (bR * cR - bI * cI);
      const discI = 2.0 * diffR * diffI + (bR * cI + bI * cR);
      const discMag = Math.hypot(discR, discI);
      const sqR = Math.sqrt(0.5 * (discMag + discR));
      const sqI = (discI >= 0 ? 1 : -1) * Math.sqrt(Math.max(0, 0.5 * (discMag - discR)));
      const e1R = trR + sqR, e1I = trI + sqI;
      const e2R = trR - sqR, e2I = trI - sqI;
      if (Math.hypot(e1R - dR, e1I - dI) <= Math.hypot(e2R - dR, e2I - dI)) {
        shiftR = e1R; shiftI = e1I;
      } else {
        shiftR = e2R; shiftI = e2I;
      }
    }

    // Shift H[l..m-1] by -shift * I
    for (let i = l; i < m; i++) {
      Hr[i * n + i] -= shiftR;
      Hi[i * n + i] -= shiftI;
    }

    // QR step via Givens rotations on rows i, i+1 (i = l..m-2)
    for (let i = l; i < m - 1; i++) {
      const ar = Hr[i * n + i], ai = Hi[i * n + i];
      const br = Hr[(i + 1) * n + i], bi = Hi[(i + 1) * n + i];
      const rMag = Math.hypot(ar, ai, br, bi);
      if (rMag < 1e-30) {
        cs[i] = 1.0; snr[i] = 0.0; sni[i] = 0.0;
        continue;
      }
      const aMag = Math.hypot(ar, ai);
      let cVal, srVal, siVal;
      if (aMag < 1e-30) {
        cVal = 0.0;
        const invB = 1.0 / Math.hypot(br, bi);
        srVal = br * invB;
        siVal = -bi * invB;
      } else {
        cVal = aMag / rMag;
        // s = (a/|a|) * conj(b) / rMag -> G = [[c, s], [-conj(s), c]] zeros b
        const ur = ar / aMag, ui = ai / aMag;
        const kr = (ur * br + ui * bi) / rMag;
        const ki = (ui * br - ur * bi) / rMag;
        srVal = kr;
        siVal = ki;
      }
      cs[i] = cVal;
      snr[i] = srVal;
      sni[i] = siVal;

      // Apply G on left to rows i, i+1 for columns j = i..m-1
      for (let j = i; j < m; j++) {
        const x1r = Hr[i * n + j], x1i = Hi[i * n + j];
        const x2r = Hr[(i + 1) * n + j], x2i = Hi[(i + 1) * n + j];
        // row i = c*x1 + s*x2
        Hr[i * n + j] = cVal * x1r + (srVal * x2r - siVal * x2i);
        Hi[i * n + j] = cVal * x1i + (srVal * x2i + siVal * x2r);
        // row i+1 = -conj(s)*x1 + c*x2
        Hr[(i + 1) * n + j] = -(srVal * x1r + siVal * x1i) + cVal * x2r;
        Hi[(i + 1) * n + j] = -(srVal * x1i - siVal * x1r) + cVal * x2i;
      }
      Hr[(i + 1) * n + i] = 0.0;
      Hi[(i + 1) * n + i] = 0.0;
    }

    // Apply G^H on right to columns i, i+1 for rows r = l..min(i+1, m-1)
    for (let i = l; i < m - 1; i++) {
      const cVal = cs[i], srVal = snr[i], siVal = sni[i];
      const rMax = Math.min(i + 1, m - 1);
      for (let r = l; r <= rMax; r++) {
        const y1r = Hr[r * n + i], y1i = Hi[r * n + i];
        const y2r = Hr[r * n + (i + 1)], y2i = Hi[r * n + (i + 1)];
        // col i = c*y1 + conj(s)*y2
        Hr[r * n + i] = cVal * y1r + (srVal * y2r + siVal * y2i);
        Hi[r * n + i] = cVal * y1i + (srVal * y2i - siVal * y2r);
        // col i+1 = -s*y1 + c*y2
        Hr[r * n + (i + 1)] = -(srVal * y1r - siVal * y1i) + cVal * y2r;
        Hi[r * n + (i + 1)] = -(srVal * y1i + siVal * y1r) + cVal * y2i;
      }
    }

    // Restore shift
    for (let i = l; i < m; i++) {
      Hr[i * n + i] += shiftR;
      Hi[i * n + i] += shiftI;
    }
  }

  // Fallback if any eigenvalue didn't deflate
  while (eigs.length < n) {
    const idx = m - 1;
    eigs.push({ re: Hr[idx * n + idx] * scale, im: Hi[idx * n + idx] * scale });
    m = Math.max(1, m - 1);
  }

  // Sort by decreasing real part (largest growth rate first, matching MultiTrap.drift_eigenvalues)
  eigs.sort((a, b) => b.re - a.re);
  return eigs;
}

/**
 * Angle [rad] from the tweezer's x axis to the line along which particle 1 moves in its x-like normal mode: the
 * eigenvector of the drift matrix (of unit length) with the largest weight on x1, whose operators are rows 2, 3 of the
 * matrix (y1: rows 4, 5). The line is the long axis of the ellipse that the mode draws in the x-y plane.
 */
function xLikeModeAngle(n, Dr, Di, eigs, OmegaX, OmegaY) {
  const xzpf = 1.0 / Math.sqrt(OmegaX), yzpf = 1.0 / Math.sqrt(OmegaY);   // up to a common factor
  const Ar = new Float64Array(n * n), Ai = new Float64Array(n * n);
  const Tr = new Float64Array(n * n), Ti = new Float64Array(n * n);
  let best = 0.0, angle = 0.0;
  for (const { re, im } of eigs) {
    if (!(im > 0.0)) continue;   // the other half are the complex conjugates
    // inverse iteration from the motion x1: v = (D - λ)⁻² e, with λ moved a little so that it can be inverted
    Ar.set(Dr);
    Ai.set(Di);
    for (let i = 0; i < n * n; i += n + 1) { Ar[i] -= re + 1e-10 * im; Ai[i] -= im; }
    invertComplexMatrix(n, Ar, Ai, Tr, Ti);
    const vr = new Float64Array(n), vi = new Float64Array(n);
    let norm2 = 0.0;
    for (let i = 0; i < n; i++) {
      for (let j = 0; j < n; j++) {
        vr[i] += Tr[i * n + j] * Tr[j * n + 3] - Ti[i * n + j] * Ti[j * n + 3];
        vi[i] += Tr[i * n + j] * Ti[j * n + 3] + Ti[i * n + j] * Tr[j * n + 3];
      }
      norm2 += vr[i] * vr[i] + vi[i] * vi[i];
    }
    const weight = (vr[2] * vr[2] + vi[2] * vi[2] + vr[3] * vr[3] + vi[3] * vi[3]) / norm2;
    if (weight <= best) continue;
    best = weight;
    const xr = xzpf * (vr[2] + vr[3]), xi = xzpf * (vi[2] + vi[3]);
    const yr = yzpf * (vr[4] + vr[5]), yi = yzpf * (vi[4] + vi[5]);
    angle = 0.5 * Math.atan2(2.0 * (xr * yr + xi * yi), xr * xr + xi * xi - yr * yr - yi * yi);
  }
  return angle;
}

/**
 * Builds the complete MultiTrap drift matrix A, noise weights, dimensions, and cavity state.
 */
export function buildCavitySystem(rawParams = {}) {
  const p = { ...DEFAULT_CAVITY_PARAMS, ...rawParams };
  const numTraps = Math.max(1, Math.min(8, Math.round(p.num_traps)));
  const axesPerTrap = Math.max(1, Math.min(3, Math.round(p.axes_per_trap || 2)));
  const axisNames = ['x', 'y', 'z'].slice(0, axesPerTrap);
  const numDims = numTraps * axesPerTrap;
  const numOps = 2 * numDims + 2;

  const Delta = p.delta_kHz * KHZ;
  const L = p.L_cm * CM;
  const Finesse = p.finesse;
  const wc = p.waist_um * UM;
  const kappa = (PI * C) / (Finesse * L);
  const Vc = (L * PI * wc * wc) / 4.0;
  const thetaHom = p.theta_hom_deg * DEG;

  const Pgas = p.pressure_mbar * MBAR;
  const Tgas = p.temperature_K;
  const vth = Math.sqrt((8.0 * KB * Tgas) / (PI * M_AIR));

  const dims = [];
  let A0 = 0.0, P0 = 0.0, nCav = 0.0;
  let DeltaEff = Delta;
  const pushedOut = new Set();   // axes along which the static cavity field pushes a particle out of its trap
  const lambda = p.wavelength_nm * NM;
  const kTw = (2.0 * PI) / lambda;
  const omegaTw = C * kTw;
  const omegaCav = omegaTw - Delta;
  const E0Cav = Math.sqrt((HBAR * omegaCav) / (2.0 * EPS0 * Vc));

  if (p.mode === 'comb') {
    // Exact Iacoponi 2026 equal-spacing mode comb (matching ΩModel('equal spacing') + shelf defaults)
    const rho = 2200.0;
    const r = 75.0 * NM;
    const m = rho * (4.0 / 3.0) * PI * r * r * r;
    const Gamma = (1.0 + PI / 8.0) * (1.0 / (rho * r)) * ((M_AIR * vth * Pgas) / (KB * Tgas));
    const omegaMid = p.comb_mid_kHz * KHZ;
    const omegaSpan = p.comb_span_kHz * KHZ;
    const gVal = p.comb_g_kHz * KHZ;

    const xyAxes = Math.min(2, axesPerTrap);
    const numXY = numTraps * xyAxes;
    const trapOx = new Float64Array(numTraps);
    for (let t = 0; t < numTraps; t++) {
      const xyIdxX = t * xyAxes;
      const fracX = numXY > 1 ? xyIdxX / (numXY - 1) - 0.5 : 0.0;
      trapOx[t] = omegaMid + fracX * omegaSpan;
    }

    for (let i = 0; i < numDims; i++) {
      const t = Math.floor(i / axesPerTrap);
      const trapIdx = t + 1;
      const axis = axisNames[i % axesPerTrap];
      let Omega;
      if (axis === 'z') {
        // Matches MultiTrap Ωz = Ωx / Ωz_to_Ωx_multiplier (default 10)
        Omega = trapOx[t] / 10.0;
      } else {
        const xyIdx = t * xyAxes + (axis === 'y' ? 1 : 0);
        const frac = numXY > 1 ? xyIdx / (numXY - 1) - 0.5 : 0.0;
        Omega = omegaMid + frac * omegaSpan;
      }
      const phiDeg = Array.isArray(p.phi_deg_list) && p.phi_deg_list[trapIdx - 1] !== undefined
        ? Number(p.phi_deg_list[trapIdx - 1])
        : (trapIdx === 2 ? p.phi2_deg : 0.0);
      const phi = phiDeg * DEG;
      const cPhase = axis === 'z' ? phi + PI / 2 : phi;
      const Gr = gVal * Math.cos(cPhase);
      const Gi = gVal * Math.sin(cPhase);
      const nExact = Tgas > 0 ? 1.0 / Math.expm1((HBAR * Omega) / (KB * Tgas)) : 0.0;
      const zpf = Math.sqrt(HBAR / (2.0 * m * Omega));
      dims.push({
        label: `${axis}${trapIdx}`,
        axis,
        trapIndex: trapIdx,
        Omega,
        Gamma,
        g: gVal,
        Gr,
        Gi,
        gxy: 0.0,
        gxz: 0.0,
        gyz: 0.0,
        nBath: nExact,
        Grec: 0.0,
        zpf,
        phi,
      });
    }
  } else {
    // Physical MultiTrap coherent-scattering system (levisim 1.0 defaults:
    // static_cavity_shifts=True, static_cavity_phases=True, cavity_dispersive_coupling=True,
    // cavity_envelope=True, cavity_effective_polarisability=True)
    const Power = p.power_mW * MW;
    const Phi = p.phi_sw_pi * PI;
    const rho = p.density;
    const epsr = p.eps_r;
    const sinPhi = Math.sin(Phi);
    const cosPhi = Math.cos(Phi);
    const cos2Phi = Math.cos(2.0 * Phi);
    const sin2Phi = Math.sin(2.0 * Phi);

    const traps = [];
    let wdTotalRe = 0.0;
    let wdTotalIm = 0.0;
    let dispersiveShift = 0.0;
    for (let t = 0; t < numTraps; t++) {
      const [wxUm, wyUm] = Array.isArray(p.tweezer_waists_um) && p.tweezer_waists_um.length === 2
        ? p.tweezer_waists_um.map(Number)
        : BUILTIN_WAISTS_UM[t % BUILTIN_WAISTS_UM.length];
      const wx0 = wxUm * UM;
      const wy0 = wyUm * UM;
      const w0 = Math.sqrt(wx0 * wy0);
      const zR = (PI * wx0 * wy0) / lambda;
      const E0tw = Math.sqrt((4.0 * Power) / (PI * w0 * w0 * EPS0 * C));
      const r = (p.radius_nm + 0.1 * t) * NM;
      const Vb = (4.0 / 3.0) * PI * r * r * r;
      const m = rho * Vb;
      const alpha0 = 3.0 * Vb * EPS0 * ((epsr - 1.0) / (epsr + 2.0));
      const rad = (kTw * kTw * kTw / (6.0 * PI * EPS0)) * alpha0;
      const radDen = 1.0 + rad * rad;
      const alphaRe = alpha0 / radDen;
      const alphaIm = (alpha0 * rad) / radDen;
      const Ox0 = Math.sqrt((alphaRe * E0tw * E0tw) / (wx0 * wx0 * m));
      const Oy0 = Math.sqrt((alphaRe * E0tw * E0tw) / (wy0 * wy0 * m));
      const Oz0 = Math.sqrt((alphaRe * E0tw * E0tw) / (2.0 * zR * zR * m));
      const Gth = (1.0 + PI / 8.0) * (1.0 / (rho * r)) * ((M_AIR * vth * Pgas) / (KB * Tgas));

      const thetaDeg = Array.isArray(p.theta_deg_list) && p.theta_deg_list[t] !== undefined
        ? Number(p.theta_deg_list[t])
        : p.theta_tw_deg;
      const thetaTw = thetaDeg * DEG;

      // cavity_effective_polarisability=True: use Re(alpha_eff) in drive & cavity dispersive terms
      const alphaPol = alphaRe;
      const Ed = 0.5 * alphaPol * E0tw * E0Cav;
      const wd = Ed / HBAR;
      const phiDeg = Array.isArray(p.phi_deg_list) && p.phi_deg_list[t] !== undefined
        ? Number(p.phi_deg_list[t])
        : (t === 0 ? 0.0 : (t === 1 ? p.phi2_deg : BUILTIN_PHASES_DEG[t % BUILTIN_PHASES_DEG.length]));
      const phiRad = phiDeg * DEG;
      const drive = wd * Math.sin(thetaTw) * cosPhi;
      wdTotalRe += drive * Math.cos(phiRad);
      wdTotalIm += drive * Math.sin(phiRad);
      // cavity_dispersive_coupling=True: cavity resonance pull delta_n * cos^2(Phi)
      const deltaDisp = (alphaPol * E0Cav * E0Cav) / HBAR;
      dispersiveShift += deltaDisp * cosPhi * cosPhi;
      traps.push({
        t: t + 1,
        m, r, wx0, wy0, alphaRe, alphaIm, alphaPol, E0tw, zR, Ox0, Oy0, Oz0, Gth, Ed, wd, deltaDisp,
        thetaTw, Phi,
        phi: phiRad,
      });
    }

    const DeltaEffLocal = Delta + dispersiveShift;
    const denom = DeltaEffLocal * DeltaEffLocal + 0.25 * kappa * kappa;
    const wr = wdTotalRe / denom;
    const wi = wdTotalIm / denom;
    const alphaR = wr * (-DeltaEffLocal) - wi * (0.5 * kappa);
    const alphaI = wr * (0.5 * kappa) + wi * (-DeltaEffLocal);
    A0 = 2.0 * alphaR;
    P0 = 2.0 * alphaI;
    nCav = alphaR * alphaR + alphaI * alphaI;
    DeltaEff = DeltaEffLocal;

    for (const tr of traps) {
      const sinTh = Math.sin(tr.thetaTw);
      const cosTh = Math.cos(tr.thetaTw);
      const kz = kTw - 1.0 / tr.zR;
      const wdSin = tr.wd * sinTh;
      const cosP = Math.cos(tr.phi), sinP = Math.sin(tr.phi);
      const alphaRn = alphaR * cosP + alphaI * sinP;
      const alphaIn = -alphaR * sinP + alphaI * cosP;
      const A0n = 2.0 * alphaRn;
      const P0n = 2.0 * alphaIn;
      const absAlphaSq = alphaRn * alphaRn + alphaIn * alphaIn;

      // static_cavity_shifts=True + cavity_envelope=True (static_cavity_hessian)
      const prefCS = tr.Ed * sinTh * A0n * cosPhi;
      const prefCav = 2.0 * tr.alphaPol * E0Cav * E0Cav * absAlphaSq * kTw * kTw * cos2Phi;
      const envCurv = prefCS + 2.0 * tr.alphaPol * E0Cav * E0Cav * absAlphaSq * cosPhi * cosPhi;
      const envPref = (2.0 / (wc * wc)) * envCurv;

      const Kxx = prefCS * (kTw * kTw * sinTh * sinTh + 2.0 / (tr.wx0 * tr.wx0))
        + prefCav * sinTh * sinTh
        + envPref * cosTh * cosTh;
      const Kyy = prefCS * (kTw * kTw * cosTh * cosTh + 2.0 / (tr.wy0 * tr.wy0))
        + prefCav * cosTh * cosTh
        + envPref * sinTh * sinTh;
      const Kzz = prefCS * (kz * kz + 1.0 / (tr.zR * tr.zR))
        + envPref;
      const Kxy = prefCav * sinTh * cosTh - envPref * sinTh * cosTh;

      const rx = 1.0 + Kxx / (tr.m * tr.Ox0 * tr.Ox0);
      const ry = 1.0 + Kyy / (tr.m * tr.Oy0 * tr.Oy0);
      const rz = 1.0 + Kzz / (tr.m * tr.Oz0 * tr.Oz0);
      const xStaticUnstable = !(rx > 0.0);
      const yStaticUnstable = !(ry > 0.0);
      const zStaticUnstable = !(rz > 0.0);
      if (xStaticUnstable) pushedOut.add('x');
      if (yStaticUnstable) pushedOut.add('y');
      if (zStaticUnstable) pushedOut.add('z');
      // (NaN without a restoring force, like every coupling of that motion)
      const Ox = tr.Ox0 * Math.sqrt(rx);
      const Oy = tr.Oy0 * Math.sqrt(ry);
      const Oz = tr.Oz0 * Math.sqrt(rz);

      const xzpf = Math.sqrt(HBAR / (2.0 * tr.m * Ox));
      const yzpf = Math.sqrt(HBAR / (2.0 * tr.m * Oy));
      const zzpf = Math.sqrt(HBAR / (2.0 * tr.m * Oz));

      let gx = -wdSin * kTw * xzpf * sinPhi * sinTh;
      let gy = -wdSin * kTw * yzpf * sinPhi * cosTh;
      const gz = wdSin * kz * zzpf * cosPhi;

      let Gxr = gx * cosP, Gxi = gx * sinP;
      let Gyr = gy * cosP, Gyi = gy * sinP;
      // cavity_dispersive_coupling=True: G_disp = -delta_n * kc * sin(2Phi) * d_j * zpf_j * alpha_bar
      const dispScale = -tr.deltaDisp * kTw * sin2Phi;
      const GdispXr = dispScale * sinTh * xzpf * alphaR;
      const GdispXi = dispScale * sinTh * xzpf * alphaI;
      if (Math.hypot(GdispXr, GdispXi) > Number.EPSILON * Math.abs(gx)) {
        Gxr += GdispXr;
        Gxi += GdispXi;
        const magX = Math.hypot(Gxr, Gxi);
        gx = gx !== 0.0 ? Math.sign(gx) * magX : magX;
      }
      const GdispYr = dispScale * cosTh * yzpf * alphaR;
      const GdispYi = dispScale * cosTh * yzpf * alphaI;
      if (Math.hypot(GdispYr, GdispYi) > Number.EPSILON * Math.abs(gy)) {
        Gyr += GdispYr;
        Gyi += GdispYi;
        const magY = Math.hypot(Gyr, Gyi);
        gy = gy !== 0.0 ? Math.sign(gy) * magY : magY;
      }

      const gxy = axesPerTrap >= 2
        ? -A0n * wdSin * (kTw * xzpf) * (kTw * yzpf) * sinTh * cosTh * cosPhi - (Kxy * xzpf * yzpf) / HBAR
        : 0.0;
      const gxz = axesPerTrap >= 3 ? -P0n * wdSin * (kTw * xzpf) * (kz * zzpf) * sinTh * sinPhi : 0.0;
      const gyz = axesPerTrap >= 3 ? -P0n * wdSin * (kTw * yzpf) * (kz * zzpf) * cosTh * sinPhi : 0.0;

      // Photon recoil uses |alpha_eff|^2 and scales with shifted 1/Omega (matching MultiTrapBase);
      // weights (2, 1, 2 + 5A²), A = 1 - 1/(k zR), of Tweezer.recoil_coefficients for a lossless bead
      const alphaAbs = Math.hypot(tr.alphaRe, tr.alphaIm);
      const recPref = (PI / (15.0 * HBAR * EPS0)) * ((alphaAbs * tr.E0tw) / (2.0 * PI)) ** 2 * (kTw ** 5);
      const GrecX = p.photon_recoil ? recPref * 2.0 * HBAR / (2.0 * tr.m * Ox) : 0.0;
      const GrecY = p.photon_recoil ? recPref * 1.0 * HBAR / (2.0 * tr.m * Oy) : 0.0;
      const GrecZ = p.photon_recoil ? recPref * (2.0 + 5.0 * (kz / kTw) ** 2) * HBAR / (2.0 * tr.m * Oz) : 0.0;

      const nx0 = Tgas > 0 ? 1.0 / Math.expm1((HBAR * Ox) / (KB * Tgas)) : 0.0;
      const ny0 = Tgas > 0 ? 1.0 / Math.expm1((HBAR * Oy) / (KB * Tgas)) : 0.0;
      const nz0 = Tgas > 0 ? 1.0 / Math.expm1((HBAR * Oz) / (KB * Tgas)) : 0.0;

      dims.push({
        label: `x${tr.t}`, axis: 'x', trapIndex: tr.t, Omega: Ox, Gamma: tr.Gth,
        g: gx, Gr: Gxr, Gi: Gxi, gxy, gxz, gyz, nBath: nx0, Grec: GrecX, zpf: xzpf, phi: tr.phi,
        staticUnstable: xStaticUnstable,
      });
      if (axesPerTrap >= 2) {
        dims.push({
          label: `y${tr.t}`, axis: 'y', trapIndex: tr.t, Omega: Oy, Gamma: tr.Gth,
          g: gy, Gr: Gyr, Gi: Gyi, gxy, gxz, gyz, nBath: ny0, Grec: GrecY, zpf: yzpf, phi: tr.phi,
          staticUnstable: yStaticUnstable,
        });
      }
      if (axesPerTrap >= 3) {
        // z couples to cavity phase quadrature: G_z = gz * exp(i * (phi + pi/2))
        dims.push({
          label: `z${tr.t}`, axis: 'z', trapIndex: tr.t, Omega: Oz, Gamma: tr.Gth,
          g: gz, Gr: -gz * sinP, Gi: gz * cosP, gxy, gxz, gyz, nBath: nz0, Grec: GrecZ, zpf: zzpf, phi: tr.phi,
          staticUnstable: zStaticUnstable,
        });
      }
    }
  }
  // An axis counts whether or not its motion is modelled: the particle is lost along it either way
  const staticUnstableAxes = ['x', 'y', 'z'].filter(axis => pushedOut.has(axis));

  // Assemble (2Nd+2) x (2Nd+2) complex drift matrix A matching LinearAmplifierMixin
  const Dr = new Float64Array(numOps * numOps);
  const Di = new Float64Array(numOps * numOps);
  const gam = new Float64Array(numOps);
  const qfac = new Float64Array(numOps);
  const cin = new Float64Array(numOps);

  gam[0] = kappa; gam[1] = kappa;
  cin[0] = Math.sqrt(Math.max(0.0, kappa)); cin[1] = cin[0];
  qfac[0] = 1.0; qfac[1] = 0.0;
  Dr[0 * numOps + 0] = -0.5 * kappa; Di[0 * numOps + 0] = DeltaEff;
  Dr[1 * numOps + 1] = -0.5 * kappa; Di[1 * numOps + 1] = -DeltaEff;

  for (let d = 0; d < numDims; d++) {
    const dim = dims[d];
    const ai = 2 + 2 * d;
    const ci = ai + 1;
    gam[ai] = dim.Gamma; gam[ci] = dim.Gamma;
    // Absorb Γ into the mechanical noise spectral weights directly so photon recoil diffusion
    // (Γ_rec) remains exact even at P_gas = 0 (Γ_bath = 0): D = Γ_bath (2 n_th + 1) + 2 Γ_rec.
    cin[ai] = 1.0; cin[ci] = 1.0;
    qfac[ai] = dim.Gamma * (dim.nBath + 1.0) + dim.Grec;
    qfac[ci] = dim.Gamma * dim.nBath + dim.Grec;

    // i*G = (-Gi) + i*(Gr); -i*G* = (-Gi) + i*(-Gr); i*G* = (Gi) + i*(Gr)
    const iGr = -dim.Gi, iGi = dim.Gr;
    const miGsr = -dim.Gi, miGsi = -dim.Gr;
    const iGsr = dim.Gi, iGsi = dim.Gr;

    // Light rows (a, a†) couple to b, b†
    Dr[0 * numOps + ai] = iGr;  Di[0 * numOps + ai] = iGi;
    Dr[0 * numOps + ci] = iGr;  Di[0 * numOps + ci] = iGi;
    Dr[1 * numOps + ai] = miGsr; Di[1 * numOps + ai] = miGsi;
    Dr[1 * numOps + ci] = miGsr; Di[1 * numOps + ci] = miGsi;

    // Annihilation operator b_jn row
    Dr[ai * numOps + 0] = iGsr;  Di[ai * numOps + 0] = iGsi;
    Dr[ai * numOps + 1] = iGr;   Di[ai * numOps + 1] = iGi;
    Dr[ai * numOps + ai] = -0.5 * dim.Gamma; Di[ai * numOps + ai] = -dim.Omega;

    // Creation operator b_jn† row
    Dr[ci * numOps + 0] = -iGsr; Di[ci * numOps + 0] = -iGsi;
    Dr[ci * numOps + 1] = -iGr;  Di[ci * numOps + 1] = -iGi;
    Dr[ci * numOps + ci] = -0.5 * dim.Gamma; Di[ci * numOps + ci] = dim.Omega;

    // Intra-particle mech-mech couplings (gxy, gxz, gyz) for any pair on the same trap
    for (let d2 = 0; d2 < numDims; d2++) {
      if (d2 === d || dims[d2].trapIndex !== dim.trapIndex) continue;
      const ax2 = dims[d2].axis;
      let gPair = 0.0;
      if ((dim.axis === 'x' && ax2 === 'y') || (dim.axis === 'y' && ax2 === 'x')) gPair = dim.gxy || 0.0;
      else if ((dim.axis === 'x' && ax2 === 'z') || (dim.axis === 'z' && ax2 === 'x')) gPair = dim.gxz || 0.0;
      else if ((dim.axis === 'y' && ax2 === 'z') || (dim.axis === 'z' && ax2 === 'y')) gPair = dim.gyz || 0.0;
      if (gPair !== 0.0) {
        const ai2 = 2 + 2 * d2;
        Di[ai * numOps + ai2] = gPair;
        Di[ai * numOps + (ai2 + 1)] = gPair;
        Di[ci * numOps + ai2] = -gPair;
        Di[ci * numOps + (ai2 + 1)] = -gPair;
      }
    }
  }

  // Exact drift-matrix eigenvalues and linear stability metrics (none if a modelled motion has no restoring force)
  const eigs = staticUnstableAxes.some(axis => axisNames.includes(axis)) ? [] : complexEigenvalues(numOps, Dr, Di);
  let maxAbsA = 0.0;
  for (let i = 0; i < numOps * numOps; i++) {
    const m = Math.hypot(Dr[i], Di[i]);
    if (m > maxAbsA) maxAbsA = m;
  }
  const stabTol = 1e-8 * maxAbsA;
  // a particle that is pushed out of its trap does not oscillate: the linearised model gives no rate for it
  const maxGrowthRate = staticUnstableAxes.length ? NaN : eigs[0].re;
  const isStable = maxGrowthRate <= stabTol;

  // Rotation Θ of the x-like normal mode of particle 1 away from the tweezer's x axis (Pontin 2023), from the drift
  // matrix, and the rotations that each of the two x1-y1 couplings alone would cause:
  // From H/ħ = Ω_x b_x† b_x + Ω_y b_y† b_y - g_tot (b_x + b_x†)(b_y + b_y†):
  // Eliminating the cavity at Ω̄ = (Ω_x + Ω_y)/2 gives effective dynamical coupling
  // g_dyn = Re[-i (-G_x* G_y / (κ/2 - i(Ω̄ + Δ_eff)) + G_x G_y* / (κ/2 - i(Ω̄ - Δ_eff)))]
  // (static limit -2 Re(G_x* G_y) Δ_eff / (Δ_eff² + κ²/4) > 0 for Δ_eff < 0),
  // which cancels the static coherent-scattering coupling g_xy < 0 at Φ_c ≈ 0.247π.
  let modeAngleDeg = 0.0;
  let dynAngleDeg = 0.0;
  let csAngleDeg = 0.0;
  if (axesPerTrap >= 2 && eigs.length) {
    const dx = dims[0], dy = dims[1];
    const dOmega = dx.Omega - dy.Omega;
    const wBar = 0.5 * (dx.Omega + dy.Omega);
    const halfK = 0.5 * kappa;
    const ar = dx.Gr * dy.Gr + dx.Gi * dy.Gi;
    const ai = dx.Gr * dy.Gi - dx.Gi * dy.Gr;
    const dm = wBar - DeltaEff;
    const dp = wBar + DeltaEff;
    const denM = halfK * halfK + dm * dm;
    const denP = halfK * halfK + dp * dp;
    const gDyn = ar * (dm / denM - dp / denP) - ai * halfK * (1.0 / denM + 1.0 / denP);
    // for two modes with a coupling g, tan 2Θ = -2g/(Ω_x - Ω_y): at most 45° for the x-like one, 0 without coupling
    const rotation = (g) => 0.5 * Math.atan2(-2.0 * g * (dOmega < 0.0 ? -1.0 : 1.0), Math.abs(dOmega)) / DEG;
    dynAngleDeg = rotation(gDyn);
    csAngleDeg = rotation(dx.gxy);
    modeAngleDeg = xLikeModeAngle(numOps, Dr, Di, eigs, dx.Omega, dy.Omega) / DEG;
  }

  return {
    params: p,
    numTraps,
    numDims,
    numOps,
    Delta,
    kappa,
    thetaHom,
    A0,
    P0,
    nCav,
    dims,
    Dr,
    Di,
    gam,
    qfac,
    cin,
    eigs,
    stabTol,
    maxGrowthRate,
    isStable,
    staticUnstableAxes,
    modeAngleDeg,
    dynAngleDeg,
    csAngleDeg,
  };
}


/* ---------------------------------------------------------------------------
 * Steady-state occupations: the covariance V of the quadratures solves
 * A V + V Aᵀ + D = 0 (levisim.multiphysics.covariance.steady_state_covariance),
 * with A the drift matrix in quadratures (x = b + b†, p = -i(b - b†)) and
 * D = diag(γ_k (2n_k + 1) + 2Γ_rec,k) on both quadratures of each mode. Solved by
 * the Bartels–Stewart method: a Schur form of A, then back-substitution.
 * --------------------------------------------------------------------------- */
function realMatMul(n, A, B) {
  const C = new Float64Array(n * n);
  for (let i = 0; i < n; i++) for (let k = 0; k < n; k++) {
    const a = A[i * n + k];
    if (a === 0) continue;
    for (let j = 0; j < n; j++) C[i * n + j] += a * B[k * n + j];
  }
  return C;
}
function realTranspose(n, A) {
  const T = new Float64Array(n * n);
  for (let i = 0; i < n; i++) for (let j = 0; j < n; j++) T[j * n + i] = A[i * n + j];
  return T;
}
function realInverse(n, A) {
  const M = new Float64Array(n * 2 * n);
  for (let i = 0; i < n; i++) { for (let j = 0; j < n; j++) M[i * 2 * n + j] = A[i * n + j]; M[i * 2 * n + n + i] = 1; }
  for (let c = 0; c < n; c++) {
    let piv = c, best = Math.abs(M[c * 2 * n + c]);
    for (let r = c + 1; r < n; r++) { const v = Math.abs(M[r * 2 * n + c]); if (v > best) { best = v; piv = r; } }
    if (best === 0) throw new Error('singular matrix');
    if (piv !== c) for (let j = 0; j < 2 * n; j++) { const t = M[c * 2 * n + j]; M[c * 2 * n + j] = M[piv * 2 * n + j]; M[piv * 2 * n + j] = t; }
    const d = M[c * 2 * n + c];
    for (let j = 0; j < 2 * n; j++) M[c * 2 * n + j] /= d;
    for (let r = 0; r < n; r++) {
      if (r === c) continue;
      const f = M[r * 2 * n + c];
      if (f === 0) continue;
      for (let j = 0; j < 2 * n; j++) M[r * 2 * n + j] -= f * M[c * 2 * n + j];
    }
  }
  const out = new Float64Array(n * n);
  for (let i = 0; i < n; i++) for (let j = 0; j < n; j++) out[i * n + j] = M[i * 2 * n + n + j];
  return out;
}

/** The drift matrix of `sys` in quadratures (real), and its diffusion matrix: { n, A, D } */
export function quadratureMatrices(sys) {
  const n = sys.numOps;
  const A = new Float64Array(n * n);
  // per pair: T = [[1, 1], [-i, i]], T⁻¹ = [[1/2, i/2], [1/2, -i/2]]; A_q = T A T⁻¹ (real)
  const tR = [[1, 1], [0, 0]], tI = [[0, 0], [-1, 1]];
  const uR = [[0.5, 0], [0.5, 0]], uI = [[0, 0.5], [0, -0.5]];
  for (let P = 0; P < n / 2; P++) for (let Q = 0; Q < n / 2; Q++) {
    // M = A_PQ (2x2 complex), then T M T⁻¹
    const mR = [[0, 0], [0, 0]], mI = [[0, 0], [0, 0]];
    for (let a = 0; a < 2; a++) for (let b = 0; b < 2; b++) {
      mR[a][b] = sys.Dr[(2 * P + a) * n + 2 * Q + b];
      mI[a][b] = sys.Di[(2 * P + a) * n + 2 * Q + b];
    }
    for (let a = 0; a < 2; a++) for (let b = 0; b < 2; b++) {
      let re = 0;
      for (let k = 0; k < 2; k++) for (let l = 0; l < 2; l++) {
        // (t[a][k] m[k][l] u[l][b]).re
        const xr = tR[a][k] * mR[k][l] - tI[a][k] * mI[k][l];
        const xi = tR[a][k] * mI[k][l] + tI[a][k] * mR[k][l];
        re += xr * uR[l][b] - xi * uI[l][b];
      }
      A[(2 * P + a) * n + 2 * Q + b] = re;
    }
  }
  const D = new Float64Array(n * n);
  for (let k = 0; k < n / 2; k++) {
    const c0 = sys.cin[2 * k], c1 = sys.cin[2 * k + 1];
    const dk = c0 * c0 * sys.qfac[2 * k] + c1 * c1 * sys.qfac[2 * k + 1];
    D[(2 * k) * n + 2 * k] = dk;
    D[(2 * k + 1) * n + 2 * k + 1] = dk;
  }
  return { n, A, D };
}

/**
 * Complex Schur decomposition A = Q T Q^H (unitary Q, upper-triangular T) via
 * Householder Hessenberg reduction and shifted complex QR with Givens rotations.
 */
function complexSchur(n, ArIn, AiIn) {
  const Hr = new Float64Array(ArIn);
  const Hi = new Float64Array(AiIn);
  const Qr = new Float64Array(n * n);
  const Qi = new Float64Array(n * n);
  for (let i = 0; i < n; i++) Qr[i * n + i] = 1.0;

  let scale = 0.0;
  for (let i = 0; i < n * n; i++) {
    const m = Math.hypot(Hr[i], Hi[i]);
    if (m > scale) scale = m;
  }
  if (scale === 0.0) {
    return { Qr, Qi, Tr: Hr, Ti: Hi };
  }
  const invScale = 1.0 / scale;
  for (let i = 0; i < n * n; i++) {
    Hr[i] *= invScale;
    Hi[i] *= invScale;
  }

  // 1. Householder Hessenberg reduction accumulating Q <- Q (I - beta v v^H)
  const vr = new Float64Array(n);
  const vi = new Float64Array(n);
  for (let k = 0; k < n - 2; k++) {
    let norm2 = 0.0;
    for (let i = k + 1; i < n; i++) {
      const idx = i * n + k;
      norm2 += Hr[idx] * Hr[idx] + Hi[idx] * Hi[idx];
    }
    const norm = Math.sqrt(norm2);
    if (norm < 1e-15) continue;

    const x0r = Hr[(k + 1) * n + k];
    const x0i = Hi[(k + 1) * n + k];
    const x0abs = Math.hypot(x0r, x0i);
    const sr = x0abs > 0 ? x0r / x0abs : 1.0;
    const si = x0abs > 0 ? x0i / x0abs : 0.0;

    for (let i = k + 1; i < n; i++) {
      vr[i] = Hr[i * n + k];
      vi[i] = Hi[i * n + k];
    }
    vr[k + 1] += sr * norm;
    vi[k + 1] += si * norm;

    let vNorm2 = 0.0;
    for (let i = k + 1; i < n; i++) vNorm2 += vr[i] * vr[i] + vi[i] * vi[i];
    if (vNorm2 < 1e-30) continue;
    const beta = 2.0 / vNorm2;

    // Left multiply H <- (I - beta v v^H) H
    for (let j = k; j < n; j++) {
      let dr = 0.0, di = 0.0;
      for (let i = k + 1; i < n; i++) {
        const hr = Hr[i * n + j], hi = Hi[i * n + j];
        dr += vr[i] * hr + vi[i] * hi;
        di += vr[i] * hi - vi[i] * hr;
      }
      dr *= beta; di *= beta;
      for (let i = k + 1; i < n; i++) {
        Hr[i * n + j] -= vr[i] * dr - vi[i] * di;
        Hi[i * n + j] -= vr[i] * di + vi[i] * dr;
      }
    }

    // Right multiply H <- H (I - beta v v^H)
    for (let i = 0; i < n; i++) {
      let dr = 0.0, di = 0.0;
      for (let j = k + 1; j < n; j++) {
        const hr = Hr[i * n + j], hi = Hi[i * n + j];
        dr += hr * vr[j] - hi * vi[j];
        di += hr * vi[j] + hi * vr[j];
      }
      dr *= beta; di *= beta;
      for (let j = k + 1; j < n; j++) {
        Hr[i * n + j] -= dr * vr[j] + di * vi[j];
        Hi[i * n + j] -= di * vr[j] - dr * vi[j];
      }
    }

    // Accumulate Q <- Q (I - beta v v^H)
    for (let i = 0; i < n; i++) {
      let dr = 0.0, di = 0.0;
      for (let j = k + 1; j < n; j++) {
        const qr = Qr[i * n + j], qi = Qi[i * n + j];
        dr += qr * vr[j] - qi * vi[j];
        di += qr * vi[j] + qi * vr[j];
      }
      dr *= beta; di *= beta;
      for (let j = k + 1; j < n; j++) {
        Qr[i * n + j] -= dr * vr[j] + di * vi[j];
        Qi[i * n + j] -= di * vr[j] - dr * vi[j];
      }
    }

    for (let i = k + 2; i < n; i++) {
      Hr[i * n + k] = 0.0;
      Hi[i * n + k] = 0.0;
    }
  }

  // 2. Shifted complex QR iteration accumulating unitary Q
  const cs = new Float64Array(n);
  const snr = new Float64Array(n);
  const sni = new Float64Array(n);
  let m = n;
  let totalIter = 0;
  let subIter = 0;
  const maxTotal = 160 * n;

  while (m > 1 && totalIter < maxTotal) {
    totalIter++;
    let l = m - 1;
    while (l > 0) {
      const sub = Math.hypot(Hr[l * n + (l - 1)], Hi[l * n + (l - 1)]);
      const diagSum =
        Math.hypot(Hr[(l - 1) * n + (l - 1)], Hi[(l - 1) * n + (l - 1)]) +
        Math.hypot(Hr[l * n + l], Hi[l * n + l]);
      if (sub <= 1e-14 * Math.max(1e-12, diagSum)) {
        Hr[l * n + (l - 1)] = 0.0;
        Hi[l * n + (l - 1)] = 0.0;
        break;
      }
      l--;
    }

    if (l === m - 1) {
      m--;
      subIter = 0;
      continue;
    }

    subIter++;
    let shiftR, shiftI;
    if (subIter % 15 === 0) {
      shiftR = Hr[(m - 1) * n + (m - 1)] + 0.37;
      shiftI = Hi[(m - 1) * n + (m - 1)] + 0.61;
    } else {
      const aR = Hr[(m - 2) * n + (m - 2)], aI = Hi[(m - 2) * n + (m - 2)];
      const bR = Hr[(m - 2) * n + (m - 1)], bI = Hi[(m - 2) * n + (m - 1)];
      const cR = Hr[(m - 1) * n + (m - 2)], cI = Hi[(m - 1) * n + (m - 2)];
      const dR = Hr[(m - 1) * n + (m - 1)], dI = Hi[(m - 1) * n + (m - 1)];
      const trR = 0.5 * (aR + dR), trI = 0.5 * (aI + dI);
      const diffR = 0.5 * (aR - dR), diffI = 0.5 * (aI - dI);
      const discR = (diffR * diffR - diffI * diffI) + (bR * cR - bI * cI);
      const discI = 2.0 * diffR * diffI + (bR * cI + bI * cR);
      const discMag = Math.hypot(discR, discI);
      const sqR = Math.sqrt(0.5 * (discMag + discR));
      const sqI = (discI >= 0 ? 1 : -1) * Math.sqrt(Math.max(0, 0.5 * (discMag - discR)));
      const e1R = trR + sqR, e1I = trI + sqI;
      const e2R = trR - sqR, e2I = trI - sqI;
      if (Math.hypot(e1R - dR, e1I - dI) <= Math.hypot(e2R - dR, e2I - dI)) {
        shiftR = e1R; shiftI = e1I;
      } else {
        shiftR = e2R; shiftI = e2I;
      }
    }

    for (let i = l; i < m; i++) {
      Hr[i * n + i] -= shiftR;
      Hi[i * n + i] -= shiftI;
    }

    for (let i = l; i < m - 1; i++) {
      const ar = Hr[i * n + i], ai = Hi[i * n + i];
      const br = Hr[(i + 1) * n + i], bi = Hi[(i + 1) * n + i];
      const rMag = Math.hypot(ar, ai, br, bi);
      if (rMag < 1e-30) {
        cs[i] = 1.0; snr[i] = 0.0; sni[i] = 0.0;
        continue;
      }
      const aMag = Math.hypot(ar, ai);
      let cVal, srVal, siVal;
      if (aMag < 1e-30) {
        cVal = 0.0;
        const invB = 1.0 / Math.hypot(br, bi);
        srVal = br * invB;
        siVal = -bi * invB;
      } else {
        cVal = aMag / rMag;
        const ur = ar / aMag, ui = ai / aMag;
        srVal = (ur * br + ui * bi) / rMag;
        siVal = (ui * br - ur * bi) / rMag;
      }
      cs[i] = cVal;
      snr[i] = srVal;
      sni[i] = siVal;

      // Apply G on left to rows i, i+1 across all remaining columns j = i..n-1
      for (let j = i; j < n; j++) {
        const x1r = Hr[i * n + j], x1i = Hi[i * n + j];
        const x2r = Hr[(i + 1) * n + j], x2i = Hi[(i + 1) * n + j];
        Hr[i * n + j] = cVal * x1r + (srVal * x2r - siVal * x2i);
        Hi[i * n + j] = cVal * x1i + (srVal * x2i + siVal * x2r);
        Hr[(i + 1) * n + j] = -(srVal * x1r + siVal * x1i) + cVal * x2r;
        Hi[(i + 1) * n + j] = -(srVal * x1i - siVal * x1r) + cVal * x2i;
      }
      Hr[(i + 1) * n + i] = 0.0;
      Hi[(i + 1) * n + i] = 0.0;
    }

    // Apply G^H on right to columns i, i+1 across rows 0..min(i+1, m-1) of H, and all rows of Q
    for (let i = l; i < m - 1; i++) {
      const cVal = cs[i], srVal = snr[i], siVal = sni[i];
      const rMax = Math.min(i + 1, m - 1);
      for (let r = 0; r <= rMax; r++) {
        const y1r = Hr[r * n + i], y1i = Hi[r * n + i];
        const y2r = Hr[r * n + (i + 1)], y2i = Hi[r * n + (i + 1)];
        Hr[r * n + i] = cVal * y1r + (srVal * y2r + siVal * y2i);
        Hi[r * n + i] = cVal * y1i + (srVal * y2i - siVal * y2r);
        Hr[r * n + (i + 1)] = -(srVal * y1r - siVal * y1i) + cVal * y2r;
        Hi[r * n + (i + 1)] = -(srVal * y1i + siVal * y1r) + cVal * y2i;
      }
      for (let r = 0; r < n; r++) {
        const y1r = Qr[r * n + i], y1i = Qi[r * n + i];
        const y2r = Qr[r * n + (i + 1)], y2i = Qi[r * n + (i + 1)];
        Qr[r * n + i] = cVal * y1r + (srVal * y2r + siVal * y2i);
        Qi[r * n + i] = cVal * y1i + (srVal * y2i - siVal * y2r);
        Qr[r * n + (i + 1)] = -(srVal * y1r - siVal * y1i) + cVal * y2r;
        Qi[r * n + (i + 1)] = -(srVal * y1i + siVal * y1r) + cVal * y2i;
      }
    }

    for (let i = l; i < m; i++) {
      Hr[i * n + i] += shiftR;
      Hi[i * n + i] += shiftI;
    }
  }

  for (let i = 0; i < n * n; i++) {
    Hr[i] *= scale;
    Hi[i] *= scale;
  }
  // Zero strictly lower triangle for exact triangular back-substitution
  for (let i = 1; i < n; i++) {
    for (let j = 0; j < i; j++) {
      Hr[i * n + j] = 0.0;
      Hi[i * n + j] = 0.0;
    }
  }
  return { Qr, Qi, Tr: Hr, Ti: Hi };
}

/** Solves A V + V Aᵀ + D = 0 for a stable real A via Bartels–Stewart (complex Schur). */
export function solveLyapunov(n, A, D, _shift) {
  const zeros = new Float64Array(n * n);
  const { Qr, Qi, Tr, Ti } = complexSchur(n, A, zeros);

  // Transform C = Q^H D Q (with real D): first M = D Q, then C = Q^H M
  const Mr = new Float64Array(n * n);
  const Mi = new Float64Array(n * n);
  for (let i = 0; i < n; i++) {
    for (let k = 0; k < n; k++) {
      const dik = D[i * n + k];
      if (dik === 0.0) continue;
      for (let j = 0; j < n; j++) {
        Mr[i * n + j] += dik * Qr[k * n + j];
        Mi[i * n + j] += dik * Qi[k * n + j];
      }
    }
  }
  const Cr = new Float64Array(n * n);
  const Ci = new Float64Array(n * n);
  for (let i = 0; i < n; i++) {
    for (let j = 0; j < n; j++) {
      let sr = 0.0, si = 0.0;
      for (let k = 0; k < n; k++) {
        // conj(Q[k, i]) * M[k, j]
        const qrk = Qr[k * n + i], qik = Qi[k * n + i];
        const mrk = Mr[k * n + j], mik = Mi[k * n + j];
        sr += qrk * mrk + qik * mik;
        si += qrk * mik - qik * mrk;
      }
      Cr[i * n + j] = sr;
      Ci[i * n + j] = si;
    }
  }

  // Solve T Y + Y T^H = -C by exact upper-triangular back-substitution
  const Yr = new Float64Array(n * n);
  const Yi = new Float64Array(n * n);
  for (let j = n - 1; j >= 0; j--) {
    const tjjR = Tr[j * n + j], tjjI = Ti[j * n + j];
    for (let i = n - 1; i >= 0; i--) {
      let rhsR = -Cr[i * n + j];
      let rhsI = -Ci[i * n + j];
      for (let k = i + 1; k < n; k++) {
        // - T[i, k] * Y[k, j]
        const tR = Tr[i * n + k], tI = Ti[i * n + k];
        const yR = Yr[k * n + j], yI = Yi[k * n + j];
        rhsR -= tR * yR - tI * yI;
        rhsI -= tR * yI + tI * yR;
      }
      for (let l = j + 1; l < n; l++) {
        // - Y[i, l] * conj(T[j, l])
        const yR = Yr[i * n + l], yI = Yi[i * n + l];
        const tR = Tr[j * n + l], tI = Ti[j * n + l];
        rhsR -= yR * tR + yI * tI;
        rhsI -= yI * tR - yR * tI;
      }
      // denom = T[i, i] + conj(T[j, j])
      const dR = Tr[i * n + i] + tjjR;
      const dI = Ti[i * n + i] - tjjI;
      const d2 = dR * dR + dI * dI;
      Yr[i * n + j] = (rhsR * dR + rhsI * dI) / d2;
      Yi[i * n + j] = (rhsI * dR - rhsR * dI) / d2;
    }
  }

  // Transform back V = Re(Q Y Q^H): first W = Q Y, then V = Re(W Q^H)
  const Wr = new Float64Array(n * n);
  const Wi = new Float64Array(n * n);
  for (let i = 0; i < n; i++) {
    for (let j = 0; j < n; j++) {
      let sr = 0.0, si = 0.0;
      for (let k = 0; k < n; k++) {
        const qR = Qr[i * n + k], qI = Qi[i * n + k];
        const yR = Yr[k * n + j], yI = Yi[k * n + j];
        sr += qR * yR - qI * yI;
        si += qR * yI + qI * yR;
      }
      Wr[i * n + j] = sr;
      Wi[i * n + j] = si;
    }
  }
  const V = new Float64Array(n * n);
  for (let i = 0; i < n; i++) {
    for (let j = i; j < n; j++) {
      let sr = 0.0;
      for (let k = 0; k < n; k++) {
        // Re(W[i, k] * conj(Q[j, k]))
        sr += Wr[i * n + k] * Qr[j * n + k] + Wi[i * n + k] * Qi[j * n + k];
      }
      V[i * n + j] = sr;
      V[j * n + i] = sr;
    }
  }
  return V;
}

/**
 * Mean phonon number of every motional dimension, and the cavity's photons, in the steady state
 * of a stable system ({ label: n }; null when unstable): n = (V_xx + V_pp)/4 − 1/2, as
 * levisim.analysis.gaussian_states.mean_phonon_numbers.
 */
export function steadyStateOccupations(sys) {
  if (!sys.isStable || sys.maxGrowthRate >= 0) return null;
  const { n, A, D } = quadratureMatrices(sys);
  // the shift: the geometric mean of the fastest and slowest decay rates
  const rates = sys.eigs.map(e => Math.hypot(e.re, e.im)).filter(r => r > 0);
  const lo = Math.max(1e-6, Math.min(...sys.eigs.map(e => Math.abs(e.re)).filter(r => r > 0)));
  const hi = Math.max(...rates);
  const V = solveLyapunov(n, A, D, Math.sqrt(lo * hi));
  const out = { cavity: (V[0] + V[n + 1]) / 4 - 0.5 };
  sys.dims.forEach((d, i) => {
    const k = i + 1;
    out[d.label] = (V[(2 * k) * n + 2 * k] + V[(2 * k + 1) * n + 2 * k + 1]) / 4 - 0.5;
  });
  return out;
}

/**
 * Computes live coherent-scattering cavity optical (S_hh, S_het) and motional
 * (S_x1x1, S_y1y1, ..., Re S_x1y1) spectra plus drift eigenvalues via exact LAM.
 * The spectra are empty arrays with `telemetry_only`, or when the static cavity field pushes a particle out of its trap
 * along a modelled axis.
 */
export function computeCavitySpectraJS(rawParams = {}) {
  const sys = buildCavitySystem(rawParams);
  const p = sys.params;
  let fMin = p.f_min_kHz;
  let fMax = p.f_max_kHz;
  if (p.auto_freq && sys.dims.length > 0) {
    const freqs = sys.dims.map(d => d.Omega / KHZ);
    const lo = Math.min(...freqs);
    const hi = Math.max(...freqs);
    const pad = Math.max(14.0, (hi - lo) * 0.22);
    fMin = Math.max(2.0, Math.floor(lo - pad));
    fMax = Math.ceil(hi + pad);
  }

  // Positive-frequency mechanical eigenvalues, for the stability inset
  const mechEigs = [];
  for (const ev of sys.eigs) {
    if (ev.im >= -1e-6 && Math.abs(ev.re) < 0.25 * sys.kappa) {
      mechEigs.push({ re: ev.re, im: ev.im / KHZ });
    }
  }

  // Each mode that oscillates gives a line at |Im λ|, which falls to half its height |Re λ| away from there
  const lines = mechEigs.map(e => [e.im, Math.abs(e.re) / KHZ]).filter(([f0, width]) => width < f0);
  const f_kHz = p.telemetry_only || !sys.eigs.length ? [] : resonanceGrid(fMin, fMax, p.num_points, lines);
  const N = f_kHz.length;
  const S_hh = new Array(N);
  const S_het = new Array(N);
  const S_x1y1_re = new Array(N);
  const S_pos = {};
  for (const dim of sys.dims) S_pos[dim.label] = new Array(N);

  const n = sys.numOps;
  const Ar = new Float64Array(n * n);
  const Ai = new Float64Array(n * n);
  const Tr = new Float64Array(n * n);
  const Ti = new Float64Array(n * n);

  const cosH = Math.cos(sys.thetaHom);
  const sinH = Math.sin(sys.thetaHom);
  const sk = Math.sqrt(sys.kappa);

  for (let idx = 0; idx < N; idx++) {
    const w = f_kHz[idx] * KHZ;

    // (-iωI - A)
    for (let r = 0; r < n; r++) {
      const off = r * n;
      for (let c = 0; c < n; c++) {
        Ar[off + c] = -sys.Dr[off + c];
        Ai[off + c] = -sys.Di[off + c] - (r === c ? w : 0.0);
      }
    }
    invertComplexMatrix(n, Ar, Ai, Tr, Ti);

    // Optical output spectra S_hh & S_het
    let shh = 0.0;
    let shet = 0.0;
    for (let j = 0; j < n; j++) {
      const c = sys.cin[j];
      const q = sys.qfac[j];
      const ar = Tr[0 * n + j] * c;
      const ai = Ti[0 * n + j] * c;
      const adr = Tr[1 * n + j] * c;
      const adi = Ti[1 * n + j] * c;

      const aor = -sk * ar + (j === 0 ? 1.0 : 0.0);
      const aoi = -sk * ai;
      const aodr = -sk * adr + (j === 1 ? 1.0 : 0.0);
      const aodi = -sk * adi;

      shet += q * (aor * aor + aoi * aoi);

      // h = (a_out + a_out†) cos θ + i(a_out - a_out†) sin θ
      const Aor = aor + aodr;
      const Aoi = aoi + aodi;
      const Por = -(aoi - aodi);
      const Poi = aor - aodr;
      const hr = Aor * cosH + Por * sinH;
      const hi = Aoi * cosH + Poi * sinH;
      shh += q * (hr * hr + hi * hi);
    }
    S_hh[idx] = shh;
    S_het[idx] = shet;

    // Position PSDs for every dimension & cross-spectrum Re S_x1y1
    for (let d = 0; d < sys.numDims; d++) {
      const aiRow = (2 + 2 * d) * n;
      const ciRow = (3 + 2 * d) * n;
      let psd = 0.0;
      for (let j = 0; j < n; j++) {
        const c = sys.cin[j];
        const qr = (Tr[aiRow + j] + Tr[ciRow + j]) * c;
        const qi = (Ti[aiRow + j] + Ti[ciRow + j]) * c;
        psd += sys.qfac[j] * (qr * qr + qi * qi);
      }
      S_pos[sys.dims[d].label][idx] = psd;
    }

    const hasX1Y1 = sys.numDims >= 2 && sys.dims[0].axis === 'x' && sys.dims[1].axis === 'y' && sys.dims[0].trapIndex === sys.dims[1].trapIndex;
    if (hasX1Y1) {
      let csdRe = 0.0;
      for (let j = 0; j < n; j++) {
        const c = sys.cin[j];
        const qxr = (Tr[2 * n + j] + Tr[3 * n + j]) * c;
        const qxi = (Ti[2 * n + j] + Ti[3 * n + j]) * c;
        const qyr = (Tr[4 * n + j] + Tr[5 * n + j]) * c;
        const qyi = (Ti[4 * n + j] + Ti[5 * n + j]) * c;
        csdRe += sys.qfac[j] * (qxr * qyr + qxi * qyi);
      }
      S_x1y1_re[idx] = csdRe;
    } else {
      S_x1y1_re[idx] = 0.0;
    }
  }

  const y1 = sys.dims.find(d => d.label === 'y1');
  const dimSummary = sys.dims.map(d => ({
    label: d.label,
    omega_kHz: d.staticUnstable ? 0.0 : d.Omega / KHZ,
    g_kHz: d.g / KHZ,
    gxy_kHz: d.gxy / KHZ,
    phi_deg: d.phi / DEG,
  }));

  return {
    engine: 'js-60fps',
    f_kHz,
    S_hh,
    S_het,
    S_pos,
    S_x1y1_re,
    eigenvalues: sys.eigs.map(e => ({ re: e.re, im_kHz: e.im / KHZ })),
    mech_eigenvalues: mechEigs,
    telemetry: {
      is_stable: sys.isStable,
      static_unstable: sys.staticUnstableAxes.length > 0,
      static_unstable_axes: sys.staticUnstableAxes,
      max_growth_rate: sys.maxGrowthRate,
      kappa_kHz: sys.kappa / KHZ,
      delta_kHz: sys.Delta / KHZ,
      n_cav: sys.nCav,
      gx1_kHz: sys.dims[0] ? sys.dims[0].g / KHZ : 0.0,
      gy1_kHz: y1 ? y1.g / KHZ : 0.0,
      gxy1_kHz: sys.dims[0] ? sys.dims[0].gxy / KHZ : 0.0,
      mode_angle_deg: sys.modeAngleDeg,
      dyn_angle_deg: sys.dynAngleDeg,
      cs_angle_deg: sys.csAngleDeg,
      dimensions: dimSummary,
      // steady-state phonon numbers (Lyapunov), for 1 to 4 traps; null when unstable or larger
      occupations: sys.numOps <= 26 ? steadyStateOccupations(sys) : null,
    },
  };
}
