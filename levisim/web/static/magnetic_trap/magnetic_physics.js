/**
 * ES module port of levisim.physics.fields.magnetic.MagneticTrap for the magnetic-trap web lab:
 * a diamagnetic sphere in a static field, with gravity -m g y_hat, the sphere's demagnetising
 * correction χ_eff = χ / (1 + χ/3), Epstein gas damping and eddy-current damping in conductors.
 *
 * Two field models:
 *
 *   'quadrupole'  B(x, y, z) = (b' x, -2 b' y, b' z) + (0, 0, B0): the axisymmetric linear quadrupole
 *                 of two opposed magnets (Simon and Geim, J. Appl. Phys. 87, 6200 (2000)). The
 *                 potential is harmonic, with Ω_y = 2 Ω_x = 2 Ω_z.
 *
 *   'multipole'   the pole-piece magneto-gravitational trap of Hsu et al., Sci. Rep. 6, 30125 (2016)
 *                 and Slezak et al., New J. Phys. 20, 063028 (2018): the scalar potential
 *                 Φ = Σ_l (a_l r0 / (l μ0)) (r/r0)^l Y_l with the quadrupole (2,-2), hexapole (3,1)
 *                 and octupole (4,-4) real solid harmonics, B = -μ0 ∇Φ (levisim's MultipoleField).
 *                 Gravity pulls the particle below the field zero, and the three frequencies at
 *                 that equilibrium differ: transverse x, vertical y and a weak axial z.
 *
 * Axes: x transverse, y vertical (up), z along the trap axis.
 */

import { resonanceGrid } from '../shared/frequency_grid.js';

export const PI = Math.PI;
export const MU0 = 1.25663706127e-6;   // CODATA 2022, as levisim.core.constants
export const G_ACCEL = 9.80665;
export const KB = 1.380649e-23;
export const M_AIR = 4.8e-26;
export const HZ = 2.0 * PI;
export const MM = 1e-3;
export const UM = 1e-6;
export const MBAR = 100.0;

// Aligned with levisim/physics/materials.py (PYROLYTIC_GRAPHITE, BISMUTH, DIAMOND, FUSED_SILICA).
// Pyrolytic graphite uses its full diagonal susceptibility tensor diag([-8.5e-5, -8.5e-5, -4.5e-4])
// (c-axis along z, matching PYROLYTIC_GRAPHITE.χ_m) and in-plane conductivity (2.0e5 S/m).
export const DIAMAGNETIC_MATERIALS = {
  graphite: { name: 'Pyrolytic Graphite', rho: 2200.0, chi_m: [-8.5e-5, -8.5e-5, -4.5e-4], sigma: 2.0e5 },
  bismuth:  { name: 'Bismuth',            rho: 9747.0, chi_m: -1.70e-4, sigma: 8.7e5 },
  diamond:  { name: 'Diamond',            rho: 3515.0, chi_m: -2.2e-5, sigma: 0.0 },
  silica:   { name: 'Fused Silica',       rho: 2201.0, chi_m: -1.128e-5, sigma: 0.0 },
};

/** Gradient at the field zero of the quadrupole term alone: G0 = QUAD_GRADIENT_FACTOR |a2| / r0. */
export const QUAD_GRADIENT_FACTOR = Math.sqrt(15.0 / PI) / 4.0;

export const DEFAULT_MAGNETIC_PARAMS = {
  material: 'graphite',  // 'graphite' | 'bismuth' | 'diamond' | 'silica'
  field_model: 'quadrupole',  // 'quadrupole' | 'multipole'
  b_grad_T_m: 380.0,     // quadrupole: b' [T/m]; multipole: gradient of the quadrupole term at the field zero [T/m]
  B0_T: 0.0,             // Axial bias field [T] (quadrupole model)
  gap_mm: 1.0,           // quadrupole: pole-piece half-gap [mm]; multipole: centre-to-pole distance r0 [mm]
  a3_over_a2: 0.0,       // multipole: hexapole (3,1) coefficient relative to the quadrupole (2,-2)
  a4_over_a2: 0.0,       // multipole: octupole (4,-4) coefficient relative to the quadrupole (2,-2)
  radius_um: 5.0,        // Particle radius [μm]
  rho_kg_m3: null,       // density override [kg/m³] (a paper's own value); null = the material's
  gravity_g: 1.0,        // Gravity multiplier (1.0 = Earth g, 0.0 = microgravity)
  pressure_mbar: 1e-4,   // Vacuum gas pressure [mbar]
  temperature_K: 300.0,
  shape_correction: true,
  eddy_damping: true,
  num_points: 300,
};

/* ---------------------------------------------------------------------------------------------
 * Polynomials in (x, y, z): enough algebra for an exact field, gradient and curvature
 * ------------------------------------------------------------------------------------------- */

class Poly {
  constructor(terms = null) { this.terms = terms || new Map(); }

  static mono(i, j, k, c = 1.0) { return new Poly(new Map([[`${i},${j},${k}`, c]])); }

  add(other, scale = 1.0) {
    const out = new Map(this.terms);
    for (const [key, c] of other.terms) out.set(key, (out.get(key) || 0.0) + scale * c);
    return new Poly(out);
  }

  scale(s) {
    const out = new Map();
    for (const [key, c] of this.terms) out.set(key, s * c);
    return new Poly(out);
  }

  mul(other) {
    const out = new Map();
    for (const [ka, ca] of this.terms) {
      const [a0, a1, a2] = ka.split(',').map(Number);
      for (const [kb, cb] of other.terms) {
        const [b0, b1, b2] = kb.split(',').map(Number);
        const key = `${a0 + b0},${a1 + b1},${a2 + b2}`;
        out.set(key, (out.get(key) || 0.0) + ca * cb);
      }
    }
    return new Poly(out);
  }

  d(axis) {
    const out = new Map();
    for (const [key, c] of this.terms) {
      const p = key.split(',').map(Number);
      if (p[axis] === 0) continue;
      const coefficient = c * p[axis];
      p[axis] -= 1;
      const k2 = p.join(',');
      out.set(k2, (out.get(k2) || 0.0) + coefficient);
    }
    return new Poly(out);
  }

  at(x, y, z) {
    if (x === 0 && z === 0) {
      // on the vertical axis only the pure powers of y are left: a dense polynomial, kept and
      // evaluated by Horner's rule (the equilibrium search and the margin scan stay on this axis)
      if (!this.axisCoefficients) {
        const coefficients = [];
        for (const [key, c] of this.terms) {
          const [i, j, k] = key.split(',').map(Number);
          if (i === 0 && k === 0) coefficients[j] = (coefficients[j] || 0.0) + c;
        }
        for (let j = 0; j < coefficients.length; j++) coefficients[j] = coefficients[j] || 0.0;
        this.axisCoefficients = coefficients;
      }
      let value = 0.0;
      for (let j = this.axisCoefficients.length - 1; j >= 0; j--) value = value * y + this.axisCoefficients[j];
      return value;
    }
    let sum = 0.0;
    for (const [key, c] of this.terms) {
      const [i, j, k] = key.split(',').map(Number);
      sum += c * Math.pow(x, i) * Math.pow(y, j) * Math.pow(z, k);
    }
    return sum;
  }
}

const X = Poly.mono(1, 0, 0);
const Y = Poly.mono(0, 1, 0);
const Z = Poly.mono(0, 0, 1);

/** Real solid harmonics r^l Y_lm of the three multipoles (levisim's `real_solid_harmonic`). */
const SOLID_HARMONICS = {
  // r² Y_2,-2 = ½ √(15/π) x y
  2: X.mul(Y).scale(0.5 * Math.sqrt(15.0 / PI)),
  // r³ Y_3,1 = ¼ √(21/2π) x (4 z² - x² - y²)
  3: X.mul(Z.mul(Z).scale(4.0).add(X.mul(X), -1.0).add(Y.mul(Y), -1.0)).scale(0.25 * Math.sqrt(21.0 / (2.0 * PI))),
  // r⁴ Y_4,-4 = ¾ √(35/π) x y (x² - y²)
  4: X.mul(Y).mul(X.mul(X).add(Y.mul(Y), -1.0)).scale(0.75 * Math.sqrt(35.0 / PI)),
};

/**
 * Magnetic potential polynomial U_mag(u) = Σ_j c_j B_j(u)² and its gradient / full 3x3 Hessian
 * for the three-multipole field in the scaled coordinate u = r / r0.
 */
function multipoleMagneticPotential(a2, a3, a4, cx, cy, cz) {
  const phi = SOLID_HARMONICS[2].scale(a2 / 2.0)
    .add(SOLID_HARMONICS[3], a3 / 3.0)
    .add(SOLID_HARMONICS[4], a4 / 4.0);
  const B = [0, 1, 2].map(axis => phi.d(axis).scale(-1.0));
  const B2 = B[0].mul(B[0]).add(B[1].mul(B[1])).add(B[2].mul(B[2]));
  const Umag = B[0].mul(B[0]).scale(cx)
    .add(B[1].mul(B[1]), cy)
    .add(B[2].mul(B[2]), cz);
  const grad = [0, 1, 2].map(axis => Umag.d(axis));
  const hessFull = [0, 1, 2].map(i => [0, 1, 2].map(j => grad[i].d(j)));
  const b2GradY = B2.d(1);
  return { B, B2, b2GradY, Umag, grad, hessFull };
}

/** Solves a 3x3 real linear system A x = b via Gaussian elimination with partial pivoting. */
function solve3x3(A, b) {
  const M = [
    [A[0][0], A[0][1], A[0][2], b[0]],
    [A[1][0], A[1][1], A[1][2], b[1]],
    [A[2][0], A[2][1], A[2][2], b[2]],
  ];
  for (let col = 0; col < 3; col++) {
    let piv = col;
    for (let r = col + 1; r < 3; r++) {
      if (Math.abs(M[r][col]) > Math.abs(M[piv][col])) piv = r;
    }
    if (Math.abs(M[piv][col]) < 1e-30) return null;
    if (piv !== col) { const t = M[col]; M[col] = M[piv]; M[piv] = t; }
    const d = M[col][col];
    for (let r = col + 1; r < 3; r++) {
      const f = M[r][col] / d;
      for (let c = col; c < 4; c++) M[r][c] -= f * M[col][c];
    }
  }
  const x = [0, 0, 0];
  for (let r = 2; r >= 0; r--) {
    let s = M[r][3];
    for (let c = r + 1; c < 3; c++) s -= M[r][c] * x[c];
    x[r] = s / M[r][r];
  }
  return x;
}

/** Count negative eigenvalues of a symmetric 3x3 matrix via Jacobi rotations. */
function countNegEigs3x3(H) {
  const A = [
    [H[0][0], 0.5 * (H[0][1] + H[1][0]), 0.5 * (H[0][2] + H[2][0])],
    [0.5 * (H[0][1] + H[1][0]), H[1][1], 0.5 * (H[1][2] + H[2][1])],
    [0.5 * (H[0][2] + H[2][0]), 0.5 * (H[1][2] + H[2][1]), H[2][2]],
  ];
  for (let it = 0; it < 24; it++) {
    let p = 0, q = 1, maxOff = Math.abs(A[0][1]);
    if (Math.abs(A[0][2]) > maxOff) { p = 0; q = 2; maxOff = Math.abs(A[0][2]); }
    if (Math.abs(A[1][2]) > maxOff) { p = 1; q = 2; maxOff = Math.abs(A[1][2]); }
    if (maxOff < 1e-24) break;
    const diff = A[q][q] - A[p][p];
    const t = Math.abs(A[p][q]) < 1e-30 * Math.abs(diff)
      ? A[p][q] / diff
      : (diff >= 0 ? 1 : -1) / (Math.abs(diff / (2 * A[p][q])) + Math.hypot(1, diff / (2 * A[p][q])));
    const c = 1 / Math.hypot(1, t), s = t * c;
    const app = A[p][p], aqq = A[q][q], apq = A[p][q];
    A[p][p] = app - t * apq;
    A[q][q] = aqq + t * apq;
    A[p][q] = A[q][p] = 0;
    const r = 3 - p - q;
    const arp = A[r][p], arq = A[r][q];
    A[r][p] = A[p][r] = c * arp - s * arq;
    A[r][q] = A[q][r] = s * arp + c * arq;
  }
  return (A[0][0] < 0 ? 1 : 0) + (A[1][1] < 0 ? 1 : 0) + (A[2][2] < 0 ? 1 : 0);
}

/**
 * 3D minimax escape barrier and saddle refinement on the cube [-1, +1]^3 around (0, uy, 0)
 * in scaled coordinates u = r / dGap (mirrors levisim.physics.fields.magnetic.find_escape_saddle).
 */
function findMultipoleEscapeBarrier(field, uy, weight, dGap, gridN = 21) {
  const half = (gridN - 1) >> 1;
  const stepU = 2.0 / (gridN - 1);
  const total = gridN * gridN * gridN;
  const U = new Float64Array(total);
  const uEq = field.Umag.at(0, uy, 0) + weight * (uy * dGap);

  for (let ix = 0; ix < gridN; ix++) {
    const ux = -1.0 + ix * stepU;
    const offX = ix * gridN * gridN;
    for (let iy = 0; iy < gridN; iy++) {
      const uyNode = uy - 1.0 + iy * stepU;
      const offXY = offX + iy * gridN;
      const gravY = weight * (uyNode * dGap);
      for (let iz = 0; iz < gridN; iz++) {
        const uz = -1.0 + iz * stepU;
        U[offXY + iz] = field.Umag.at(ux, uyNode, uz) + gravY;
      }
    }
  }

  // Dijkstra minimax over 6-connected neighbours from the centre to any face of the cube
  const dist = new Float64Array(total);
  dist.fill(Infinity);
  const visited = new Uint8Array(total);
  const peakNode = new Int32Array(total);
  const startIdx = (half * gridN + half) * gridN + half;
  dist[startIdx] = U[startIdx];
  peakNode[startIdx] = startIdx;

  // Binary min-heap storing [cost, nodeIdx] in parallel arrays
  const heapCost = [];
  const heapIdx = [];
  const push = (cost, idx) => {
    let i = heapCost.length;
    heapCost.push(cost);
    heapIdx.push(idx);
    while (i > 0) {
      const parent = (i - 1) >> 1;
      if (heapCost[parent] <= cost) break;
      heapCost[i] = heapCost[parent];
      heapIdx[i] = heapIdx[parent];
      i = parent;
    }
    heapCost[i] = cost;
    heapIdx[i] = idx;
  };
  const pop = () => {
    const cost = heapCost[0];
    const idx = heapIdx[0];
    const lastC = heapCost.pop();
    const lastI = heapIdx.pop();
    if (heapCost.length > 0) {
      let i = 0;
      const n = heapCost.length;
      while (true) {
        const l = 2 * i + 1, r = l + 1;
        let sm = i;
        if (l < n && heapCost[l] < lastC) sm = l;
        if (r < n && heapCost[r] < (sm === i ? lastC : heapCost[l])) sm = r;
        if (sm === i) break;
        heapCost[i] = heapCost[sm];
        heapIdx[i] = heapIdx[sm];
        i = sm;
      }
      heapCost[i] = lastC;
      heapIdx[i] = lastI;
    }
    return [cost, idx];
  };

  push(dist[startIdx], startIdx);
  let barrierLevel = Infinity;
  let saddleIdx = startIdx;
  const g2 = gridN * gridN;

  while (heapCost.length > 0) {
    const [cost, idx] = pop();
    if (visited[idx]) continue;
    visited[idx] = 1;

    const ix = Math.floor(idx / g2);
    const rem = idx - ix * g2;
    const iy = Math.floor(rem / gridN);
    const iz = rem - iy * gridN;

    if (ix === 0 || ix === gridN - 1 || iy === 0 || iy === gridN - 1 || iz === 0 || iz === gridN - 1) {
      barrierLevel = cost;
      saddleIdx = peakNode[idx];
      break;
    }

    const nbrs = [idx - g2, idx + g2, idx - gridN, idx + gridN, idx - 1, idx + 1];
    for (let k = 0; k < 6; k++) {
      const nb = nbrs[k];
      if (visited[nb]) continue;
      const nbCost = cost >= U[nb] ? cost : U[nb];
      if (nbCost < dist[nb]) {
        dist[nb] = nbCost;
        peakNode[nb] = U[nb] >= cost ? nb : peakNode[idx];
        push(nbCost, nb);
      }
    }
  }

  let barrierJ = Math.max(0.0, barrierLevel - uEq);

  // Refine interior grid saddle by 3D Newton's method on ∇U(u) = 0
  const six = Math.floor(saddleIdx / g2);
  const srem = saddleIdx - six * g2;
  const siy = Math.floor(srem / gridN);
  const siz = srem - siy * gridN;
  const onFace = six === 0 || six === gridN - 1 || siy === 0 || siy === gridN - 1 || siz === 0 || siz === gridN - 1;
  if (!onFace) {
    const ux0 = -1.0 + six * stepU;
    const uy0 = uy - 1.0 + siy * stepU;
    const uz0 = -1.0 + siz * stepU;
    let ux = ux0, uyCur = uy0, uz = uz0;
    let converged = false;
    for (let it = 0; it < 30; it++) {
      const g = [
        field.grad[0].at(ux, uyCur, uz),
        field.grad[1].at(ux, uyCur, uz) + weight * dGap,
        field.grad[2].at(ux, uyCur, uz),
      ];
      const H = [
        [field.hessFull[0][0].at(ux, uyCur, uz), field.hessFull[0][1].at(ux, uyCur, uz), field.hessFull[0][2].at(ux, uyCur, uz)],
        [field.hessFull[1][0].at(ux, uyCur, uz), field.hessFull[1][1].at(ux, uyCur, uz), field.hessFull[1][2].at(ux, uyCur, uz)],
        [field.hessFull[2][0].at(ux, uyCur, uz), field.hessFull[2][1].at(ux, uyCur, uz), field.hessFull[2][2].at(ux, uyCur, uz)],
      ];
      const step = solve3x3(H, [-g[0], -g[1], -g[2]]);
      if (!step) break;
      const nrm = Math.hypot(step[0], step[1], step[2]);
      if (!Number.isFinite(nrm)) break;
      const scale = nrm > 2.0 * stepU ? (2.0 * stepU) / nrm : 1.0;
      ux += step[0] * scale;
      uyCur += step[1] * scale;
      uz += step[2] * scale;
      if (nrm < 1e-12) { converged = true; break; }
    }
    if (converged && Math.hypot(ux - ux0, uyCur - uy0, uz - uz0) <= 3.0 * stepU) {
      const H = [
        [field.hessFull[0][0].at(ux, uyCur, uz), field.hessFull[0][1].at(ux, uyCur, uz), field.hessFull[0][2].at(ux, uyCur, uz)],
        [field.hessFull[1][0].at(ux, uyCur, uz), field.hessFull[1][1].at(ux, uyCur, uz), field.hessFull[1][2].at(ux, uyCur, uz)],
        [field.hessFull[2][0].at(ux, uyCur, uz), field.hessFull[2][1].at(ux, uyCur, uz), field.hessFull[2][2].at(ux, uyCur, uz)],
      ];
      if (countNegEigs3x3(H) === 1) {
        const uSaddle = field.Umag.at(ux, uyCur, uz) + weight * (uyCur * dGap);
        barrierJ = Math.max(0.0, uSaddle - uEq);
      }
    }
  }
  return barrierJ;
}

/** Resolution of the plotted spectra [Hz]: a line that is narrower is drawn this wide, with its true area. */
export const RESOLUTION_HZ = 0.05;

/**
 * One-sided position spectrum [m²/Hz] of a thermal oscillator, averaged over the resolution bandwidth B as a spectrum
 * analyser does: (1/B) ∫ S df over f ± B/2, with the integral in closed form. However narrow the line is, its area stays
 * k_B T/(m ω₀²) and its wings stay as they are; its height levels off at area / B. SF_m2 is the force spectrum over m².
 */
function resolvedSpectrum(w, w0, gamma, SF_m2) {
  const w1 = Math.sqrt(w0 * w0 - 0.25 * gamma * gamma);
  if (!(w1 > 0)) return SF_m2 / ((w0 * w0 - w * w) ** 2 + (w * gamma) ** 2);   // overdamped or not bound: no line
  const half = PI * RESOLUTION_HZ;        // B/2 in rad/s
  // over the band the integral changes by the angle, and the logarithm of the distance, as seen from the poles ±w1 + iΓ/2
  const angle = (a) => Math.atan2(gamma * half, a * a - half * half + 0.25 * gamma * gamma);
  const log = (a) => 0.5 * Math.log1p((4.0 * a * half) / ((a - half) ** 2 + 0.25 * gamma * gamma));
  const change = 0.5 * (angle(w - w1) + angle(w + w1)) - (gamma / (4.0 * w1)) * (log(w - w1) - log(w + w1));
  return (SF_m2 * change) / (2.0 * PI * RESOLUTION_HZ * gamma * w0 * w0);
}

/**
 * Why a sphere does not float free of the pole pieces, and what helps; null if it does. Force and weight both go as the
 * volume, so that the margin depends on the field and on |χ|/ρ, not on the size.
 */
export function levitationProblem(p, telemetry) {
  const t = telemetry;
  if (t.is_levitated) {
    return Math.abs(t.y_eq_um) + p.radius_um < 1e3 * p.gap_mm ? null : {
      state: 'TOUCHES THE POLE',
      cause: `SPHERE OF RADIUS ${p.radius_um.toFixed(1)} μm AT ${t.y_eq_um.toFixed(1)} μm TOUCHES THE POLE PIECE`,
      advice: 'TAKE A SMALLER SPHERE OR A STRONGER GRADIENT',
    };
  }
  if (t.levitation_margin !== null && t.levitation_margin < 1.0) {
    return {
      state: 'DROPPED',
      cause: `GRAVITY ESCAPE · Margin ${t.levitation_margin.toFixed(2)}× < 1`,
      advice: 'RAISE THE FIELD GRADIENT OR TAKE A MATERIAL WITH A LARGER |χ|/ρ',
    };
  }
  const open = ['x', 'y', 'z'].filter(axis => !(t[`f${axis}_Hz`] > 0)).join(', ');
  return {
    state: `OPEN ALONG ${open}`,
    cause: `NO STIFFNESS ALONG ${open} AT THE EQUILIBRIUM`,
    advice: 'ADD GRAVITY: THE FIELD CONFINES THIS AXIS ONLY BELOW ITS ZERO',
  };
}

/**
 * Computes the magneto-gravitational equilibrium, levitation margin, trap depth, the three
 * harmonic frequencies, damping rates, motional PSDs, and the vertical potential well U(y).
 */
export function computeMagneticSpectraJS(rawParams = {}) {
  const p = { ...DEFAULT_MAGNETIC_PARAMS, ...rawParams };
  const mat = DIAMAGNETIC_MATERIALS[p.material] || DIAMAGNETIC_MATERIALS.graphite;
  const rho = p.rho_kg_m3 > 0 ? p.rho_kg_m3 : mat.rho;
  const r = p.radius_um * UM;
  const V = (4.0 / 3.0) * PI * r * r * r;
  const m = rho * V;
  const chiVec = Array.isArray(mat.chi_m) ? mat.chi_m : [mat.chi_m, mat.chi_m, mat.chi_m];
  const chiEffVec = chiVec.map(ch => (p.shape_correction ? ch / (1.0 + ch / 3.0) : ch));
  const absChiX = Math.abs(chiEffVec[0]);
  const absChiY = Math.abs(chiEffVec[1]);
  const absChiZ = Math.abs(chiEffVec[2]);
  const chiEff = chiEffVec[0];

  const bp = Math.max(1e-3, p.b_grad_T_m);
  const gAcc = p.gravity_g * G_ACCEL;
  const dGap = p.gap_mm * MM;
  const multipole = p.field_model === 'multipole';

  let kx; let ky; let kz; let yEq; let levMargin; let isLevitated; let trapDepthJ;
  let gradEq = bp;          // field gradient that the particle sees at its equilibrium [T/m]
  let BEq = 0.0;            // field magnitude there [T]
  let potentialOf;          // U(y) on the vertical line through the equilibrium [J]
  let fieldOf;              // |B|(y) on that line [T]

  if (!multipole) {
    // Axisymmetric quadrupole: B = (bp*x, -2*bp*y, bp*z + B0)
    // U(x,y,z) = (V / 2 mu0) * (|chi_x| bp^2 x^2 + 4 |chi_y| bp^2 y^2 + |chi_z| (bp z + B0)^2) + m g y
    // Equilibrium is shifted by B0 to r_eq = (0, -m g / ky, -B0 / bp), where B_z = 0.
    kx = (V * absChiX / MU0) * bp * bp;
    ky = 4.0 * (V * absChiY / MU0) * bp * bp;
    kz = (V * absChiZ / MU0) * bp * bp;
    // the sphere hangs below the field zero, or rests on the lower pole piece if that is too far down
    const sag = (m * gAcc) / ky;
    isLevitated = sag < dGap;
    yEq = isLevitated ? -sag : -dGap;
    // Matches magnetic_trap_report: scan ±dGap around y_eq when levitated, or [-dGap, 0] when dropped
    levMargin = gAcc > 0
      ? (isLevitated ? 1.0 + (ky * dGap) / (m * gAcc) : (ky * dGap) / (m * gAcc))
      : null;
    // Exact escape barrier from r_eq out to ±dGap (minimum of separable harmonic walls)
    trapDepthJ = isLevitated ? 0.5 * Math.min(kx, ky, kz) * dGap * dGap : 0.0;
    gradEq = 2.0 * bp;
    // On the vertical line through equilibrium (0, y, z_eq = -B0 / bp), B_z = 0 so |B| = |2 bp y|
    BEq = Math.abs(2.0 * bp * yEq);
    potentialOf = (y) => 0.5 * ky * y * y + m * gAcc * y;
    fieldOf = (y) => Math.abs(2.0 * bp * y);
  } else {
    // Three multipoles about the trap centre, reference radius r0 = dGap. The sliders set the
    // quadrupole gradient at the field zero and r0; the hexapole and octupole keep their ratio to it.
    const a2 = -(bp * dGap) / QUAD_GRADIENT_FACTOR;
    const a3 = a2 * p.a3_over_a2;
    const a4 = a2 * p.a4_over_a2;
    const cx = (V * absChiX) / (2.0 * MU0);
    const cy = (V * absChiY) / (2.0 * MU0);
    const cz = (V * absChiZ) / (2.0 * MU0);
    const field = multipoleMagneticPotential(a2, a3, a4, cx, cy, cz);
    const weight = m * gAcc;

    // U is even in x and in z, so the equilibrium lies on the vertical axis: Newton's method in
    // u_y = y / r0 on dU/du_y = ∂U_mag/∂u_y + m g r0 = 0, started just below the field zero.
    let uy = gAcc > 0 ? -1.0 * UM / dGap : 0.0;
    let converged = gAcc === 0;
    for (let it = 0; it < 80 && gAcc > 0; it++) {
      const g1 = field.grad[1].at(0, uy, 0) + weight * dGap;
      const h1 = field.hessFull[1][1].at(0, uy, 0);
      if (!(h1 > 0)) break;
      const step = g1 / h1;
      uy -= step;
      if (!Number.isFinite(uy) || Math.abs(uy) > 4.0) break;
      if (Math.abs(step) < 1e-15) { converged = true; break; }
    }
    // The expansion describes the field between the pole pieces only. A root beyond the pole
    // distance (the octupole term always supplies one, far outside) is not a trapping point: the
    // particle then rests on the lower pole piece, and the trap is described at that point.
    const inGap = converged && Math.abs(uy) < 1.0;
    if (!inGap && gAcc > 0) uy = -1.0;
    yEq = uy * dGap;
    kx = field.hessFull[0][0].at(0, uy, 0) / (dGap * dGap);
    ky = field.hessFull[1][1].at(0, uy, 0) / (dGap * dGap);
    kz = field.hessFull[2][2].at(0, uy, 0) / (dGap * dGap);

    potentialOf = (y) => field.Umag.at(0, y / dGap, 0) + weight * y;
    fieldOf = (y) => Math.sqrt(Math.max(0.0, field.B2.at(0, y / dGap, 0)));
    BEq = fieldOf(yEq);
    // gradient of |B| along the vertical at the equilibrium: ∂|B|/∂y = ∂(B²)/∂y / (2 |B|)
    gradEq = BEq > 0 ? Math.abs(field.b2GradY.at(0, uy, 0)) / (2.0 * BEq * dGap) : bp;

    // Levitation margin, as in levisim's magnetic_trap_report: the largest upward magnetic force on
    // the vertical line through the equilibrium, within ± r0 of it (801 samples), over the weight.
    const uLo = inGap ? uy - 1.0 : -1.0;
    const uHi = inGap ? uy + 1.0 : 0.0;
    let maxUp = 0.0;
    for (let i = 0; i <= 800; i++) {
      const u = uLo + ((uHi - uLo) * i) / 800;
      const Fup = -field.grad[1].at(0, u, 0) / dGap;
      if (Fup > maxUp) maxUp = Fup;
    }
    levMargin = weight > 0 ? maxUp / weight : null;
    isLevitated = inGap && kx > 0 && ky > 0 && kz > 0;

    // 3D minimax escape barrier with index-1 saddle Newton refinement (matches find_escape_saddle)
    trapDepthJ = isLevitated ? findMultipoleEscapeBarrier(field, uy, weight, dGap, 29) : 0.0;
  }
  const trapDepthK = trapDepthJ / KB;

  const wx = kx > 0 ? Math.sqrt(kx / m) : 0.0;
  const wy = ky > 0 ? Math.sqrt(ky / m) : 0.0;
  const wz = kz > 0 ? Math.sqrt(kz / m) : 0.0;

  // Epstein gas damping + Eddy-current damping for conducting diamagnets
  // EddyCurrentDamping: Gamma = sigma r^2 J^T J / (10 rho) (Xiong et al. 2025 Eq. 4)
  const Pgas = p.pressure_mbar * MBAR;
  const Tgas = p.temperature_K;
  const vth = Math.sqrt((8.0 * KB * Tgas) / (PI * M_AIR));
  const GammaGas = (1.0 + PI / 8.0) * (1.0 / (rho * r)) * ((M_AIR * vth * Pgas) / (KB * Tgas));
  const eddyFactor = p.eddy_damping && mat.sigma > 0 ? (mat.sigma * r * r) / (10.0 * rho) : 0.0;
  const gradX = multipole ? gradEq : bp;
  const gradY = multipole ? gradEq : 2.0 * bp;
  const GammaEddyX = eddyFactor * gradX * gradX;
  const GammaEddyY = eddyFactor * gradY * gradY;
  const GammaEddyZ = multipole ? 0.0 : GammaEddyX;

  const Gx = GammaGas + GammaEddyX;
  const Gy = GammaGas + GammaEddyY;
  const Gz = GammaGas + GammaEddyZ;

  // Motional one-sided PSDs: from well below the lowest resonance to well above the highest
  const fxHz = wx / HZ, fyHz = wy / HZ, fzHz = wz / HZ;
  const positive = [fxHz, fyHz, fzHz].filter(f => f > 0);
  const fLow = positive.length ? Math.min(...positive) : 1.0;
  const fHigh = positive.length ? Math.max(...positive) : 10.0;
  // the window opens below the lowest line however low that is (a weak trap has lines well under 1 Hz)
  const fMinHz = multipole ? Math.max(1e-3, fLow * 0.15) : Math.max(1e-3, Math.min(Math.max(0.2, fxHz * 0.15), fxHz * 0.5));
  const fMaxHz = multipole ? Math.max(20.0, fHigh * 1.85) : Math.max(20.0, fyHz * 1.85);
  const width = (Gamma) => Math.max(Gamma / HZ, RESOLUTION_HZ);
  const f_Hz = resonanceGrid(fMinHz, fMaxHz, p.num_points, [[fxHz, width(Gx)], [fyHz, width(Gy)], [fzHz, width(Gz)]]);
  // fluctuation-dissipation: the one-sided force spectrum of a damping Γ is 4 m k_B T Γ
  const spectrum = (w0, Gamma) => f_Hz.map(f => resolvedSpectrum(f * HZ, w0, Gamma, (4.0 * KB * Tgas * Gamma) / m));
  const Sxx = spectrum(wx, Gx);
  const Syy = spectrum(wy, Gy);
  const Szz = spectrum(wz, Gz);

  // Vertical potential well U(y) - U(y_eq) in kelvin and the field |B|(y), over [-dGap, +dGap]
  const potN = 121;
  const y_mm = new Array(potN);
  const U_K = new Array(potN);
  const B_T = new Array(potN);
  const uMin = potentialOf(yEq);
  for (let i = 0; i < potN; i++) {
    const y = -dGap + (2.0 * dGap * i) / (potN - 1);
    y_mm[i] = y / MM;
    U_K[i] = (potentialOf(y) - uMin) / KB;
    B_T[i] = fieldOf(y);
  }

  return {
    engine: 'js-magnetic',
    f_Hz,
    Sxx,
    Syy,
    Szz,
    potential: { y_mm, U_K, B_T, y_eq_mm: yEq / MM },
    telemetry: {
      field_model: multipole ? 'multipole' : 'quadrupole',
      is_levitated: isLevitated,
      levitation_margin: levMargin,
      y_eq_um: yEq * 1e6,
      trap_depth_K: trapDepthK,
      fx_Hz: fxHz,
      fy_Hz: fyHz,
      fz_Hz: fzHz,
      B_eq_T: BEq,
      grad_eq_T_m: gradEq,
      gamma_gas_Hz: GammaGas / HZ,
      gamma_eddy_y_Hz: GammaEddyY / HZ,
      chi_eff: chiEff,
      mass_ng: m * 1e12,
      mass_kg: m,
      material_name: mat.name,
    },
  };
}
