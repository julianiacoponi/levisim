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
// For isotropic sphere modelling, pyrolytic graphite uses its c-axis susceptibility (-450e-6) and
// in-plane conductivity (2.0e5 S/m, upper bound per materials.py); diamond uses -2.2e-5 (Hsu 2016).
export const DIAMAGNETIC_MATERIALS = {
  graphite: { name: 'Pyrolytic Graphite', rho: 2200.0, chi_m: -4.5e-4, sigma: 2.0e5 },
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
 * |B|² and its derivatives for the three-multipole field, in the scaled coordinate u = r / r0:
 * B(u) = -Σ_l (a_l / l) ∇_u S_l(u), so that B is in tesla for a_l in tesla.
 */
function multipoleFieldSquared(a2, a3, a4) {
  const phi = SOLID_HARMONICS[2].scale(a2 / 2.0)
    .add(SOLID_HARMONICS[3], a3 / 3.0)
    .add(SOLID_HARMONICS[4], a4 / 4.0);
  const B = [0, 1, 2].map(axis => phi.d(axis).scale(-1.0));
  const B2 = B[0].mul(B[0]).add(B[1].mul(B[1])).add(B[2].mul(B[2]));
  const grad = [0, 1, 2].map(axis => B2.d(axis));
  const hess = [0, 1, 2].map(axis => grad[axis].d(axis));   // the diagonal is all that the y axis needs
  return { B, B2, grad, hess };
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
  const chiBare = mat.chi_m;
  const chiEff = p.shape_correction ? chiBare / (1.0 + chiBare / 3.0) : chiBare;
  const absChi = Math.abs(chiEff);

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
    // U(x,y,z) = (V |chi_eff| / 2 mu0) * (bp^2 x^2 + 4 bp^2 y^2 + (bp z + B0)^2) + m g y
    // Equilibrium is shifted by B0 to r_eq = (0, -m g / ky, -B0 / bp), where B_z = 0.
    // Stiffness: kx = kz = (V |chi_eff| / mu0) bp^2,  ky = 4 (V |chi_eff| / mu0) bp^2
    kx = (V * absChi / MU0) * bp * bp;
    ky = 4.0 * kx;
    kz = kx;
    yEq = -(m * gAcc) / ky; // negative = sagging downward below magnetic null
    isLevitated = Math.abs(yEq) < dGap;
    // Matches magnetic_trap_report: scan ±dGap around y_eq when levitated, or [-dGap, 0] when dropped
    levMargin = gAcc > 0
      ? (isLevitated ? 1.0 + (ky * dGap) / (m * gAcc) : (ky * dGap) / (m * gAcc))
      : 999.0;
    // 6-ray escape barrier from r_eq out to ±dGap along ±x, ±y, ±z (minimum is along horizontal x/z)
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
    const field = multipoleFieldSquared(a2, a3, a4);
    const c = (V * absChi) / (2.0 * MU0);       // U = c |B|² + m g y
    const weight = m * gAcc;

    // U is even in x and in z, so the equilibrium lies on the vertical axis: Newton's method in
    // u_y = y / r0 on dU/du_y = c ∂(B²)/∂u_y + m g r0 = 0, started just below the field zero.
    let uy = gAcc > 0 ? -1.0 * UM / dGap : 0.0;
    let converged = gAcc === 0;
    for (let it = 0; it < 80 && gAcc > 0; it++) {
      const g1 = c * field.grad[1].at(0, uy, 0) + weight * dGap;
      const h1 = c * field.hess[1].at(0, uy, 0);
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
    kx = (c * field.hess[0].at(0, uy, 0)) / (dGap * dGap);
    ky = (c * field.hess[1].at(0, uy, 0)) / (dGap * dGap);
    kz = (c * field.hess[2].at(0, uy, 0)) / (dGap * dGap);

    potentialOf = (y) => c * field.B2.at(0, y / dGap, 0) + weight * y;
    fieldOf = (y) => Math.sqrt(Math.max(0.0, field.B2.at(0, y / dGap, 0)));
    BEq = fieldOf(yEq);
    // gradient of |B| along the vertical at the equilibrium: ∂|B|/∂y = ∂(B²)/∂y / (2 |B|)
    gradEq = BEq > 0 ? Math.abs(field.grad[1].at(0, uy, 0)) / (2.0 * BEq * dGap) : bp;

    // Levitation margin, as in levisim's magnetic_trap_report: the largest upward magnetic force on
    // the vertical line through the equilibrium, within ± r0 of it (801 samples), over the weight.
    // Without an equilibrium in the gap the line runs from the lower pole piece to the field zero,
    // where the force is everywhere short of the weight, so the margin is then below one.
    const uLo = inGap ? uy - 1.0 : -1.0;
    const uHi = inGap ? uy + 1.0 : 0.0;
    let maxUp = 0.0;
    for (let i = 0; i <= 800; i++) {
      const u = uLo + ((uHi - uLo) * i) / 800;
      const Fup = (-c * field.grad[1].at(0, u, 0)) / dGap;
      if (Fup > maxUp) maxUp = Fup;
    }
    levMargin = weight > 0 ? maxUp / weight : 999.0;
    isLevitated = inGap && kx > 0 && ky > 0 && kz > 0;

    // Trap depth: the lowest barrier along the six axis rays from the equilibrium out to the pole
    // distance (an estimate from below where the potential is still rising there)
    trapDepthJ = 0.0;
    if (isLevitated) {
      const U0 = potentialOf(yEq);
      let lowest = Infinity;
      for (const [ex, ey, ez] of [[1, 0, 0], [-1, 0, 0], [0, 1, 0], [0, -1, 0], [0, 0, 1], [0, 0, -1]]) {
        let barrier = 0.0;
        for (let i = 1; i <= 399; i++) {
          const s = i / 399;
          const U = c * field.B2.at(ex * s, uy + ey * s, ez * s) + weight * (yEq + ey * s * dGap);
          if (U - U0 > barrier) barrier = U - U0;
        }
        if (barrier < lowest) lowest = barrier;
      }
      trapDepthJ = Math.max(0.0, lowest);
    }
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

  // Physical total damping sets the thermal force PSD (fluctuation-dissipation); the 0.05 Hz display
  // floor broadens only the plotted susceptibility width so UHV lines remain visible without inflating Sth.
  const GxPhys = GammaGas + GammaEddyX;
  const GyPhys = GammaGas + GammaEddyY;
  const GzPhys = GammaGas + GammaEddyZ;
  const Gx = Math.max(GxPhys, 0.05 * HZ);
  const Gy = Math.max(GyPhys, 0.05 * HZ);
  const Gz = Math.max(GzPhys, 0.05 * HZ);

  // Motional one-sided PSDs: from well below the lowest resonance to well above the highest
  const fxHz = wx / HZ, fyHz = wy / HZ, fzHz = wz / HZ;
  const positive = [fxHz, fyHz, fzHz].filter(f => f > 0);
  const fLow = positive.length ? Math.min(...positive) : 1.0;
  const fHigh = positive.length ? Math.max(...positive) : 10.0;
  // the window opens below the lowest line however low that is (a weak trap has lines well under 1 Hz)
  const fMinHz = multipole ? Math.max(1e-3, fLow * 0.15) : Math.max(1e-3, Math.min(Math.max(0.2, fxHz * 0.15), fxHz * 0.5));
  const fMaxHz = multipole ? Math.max(20.0, fHigh * 1.85) : Math.max(20.0, fyHz * 1.85);
  const f_Hz = resonanceGrid(fMinHz, fMaxHz, p.num_points, [[fxHz, Gx / HZ], [fyHz, Gy / HZ], [fzHz, Gz / HZ]]);
  const N = f_Hz.length;
  const Sxx = new Array(N);
  const Syy = new Array(N);
  const Szz = new Array(N);
  const floor = 1e-24;

  const SthX = 4.0 * m * KB * Tgas * GxPhys;
  const SthY = 4.0 * m * KB * Tgas * GyPhys;
  const SthZ = 4.0 * m * KB * Tgas * GzPhys;

  for (let i = 0; i < N; i++) {
    const w = f_Hz[i] * HZ;
    Sxx[i] = (SthX / (m * m)) / ((wx * wx - w * w) ** 2 + (w * Gx) ** 2) + floor;
    Syy[i] = (SthY / (m * m)) / ((wy * wy - w * w) ** 2 + (w * Gy) ** 2) + floor;
    Szz[i] = (SthZ / (m * m)) / ((wz * wz - w * w) ** 2 + (w * Gz) ** 2) + floor;
  }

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
