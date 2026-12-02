/**
 * Exact ES module port of levisim.physics.fields.magnetic.MagneticTrap
 * (Simon & Geim 2000; Hsu et al. 2016) with axisymmetric quadrupole field
 * B(x, y, z) = (b' x, -2 b' y, b' z) + (0, 0, B0), gravity -m g y_hat,
 * sphere demagnetising correction χ_eff = χ / (1 + χ/3), Epstein gas damping,
 * and conductor eddy-current damping.
 */

export const PI = Math.PI;
export const MU0 = 4.0e-7 * PI;
export const G_ACCEL = 9.80665;
export const KB = 1.380649e-23;
export const M_AIR = 4.8e-26;
export const HZ = 2.0 * PI;
export const MM = 1e-3;
export const UM = 1e-6;
export const MBAR = 100.0;

export const DIAMAGNETIC_MATERIALS = {
  graphite: { name: 'Pyrolytic Graphite', rho: 2260.0, chi_m: -4.5e-4, sigma: 2.5e5 },
  bismuth:  { name: 'Bismuth',            rho: 9780.0, chi_m: -1.66e-4, sigma: 8.6e5 },
  diamond:  { name: 'Diamond',            rho: 3515.0, chi_m: -2.2e-5, sigma: 0.0 },
  silica:   { name: 'Fused Silica',       rho: 2201.0, chi_m: -1.128e-5, sigma: 0.0 },
};

export const DEFAULT_MAGNETIC_PARAMS = {
  material: 'graphite',  // 'graphite' | 'bismuth' | 'diamond' | 'silica'
  b_grad_T_m: 380.0,     // Quadrupole field gradient b' [T/m]
  B0_T: 0.0,             // Axial bias field [T]
  gap_mm: 1.0,           // Pole-piece half-gap d_gap [mm]
  radius_um: 5.0,        // Particle radius [μm]
  gravity_g: 1.0,        // Gravity multiplier (1.0 = Earth g, 0.0 = microgravity)
  pressure_mbar: 1e-4,   // Vacuum gas pressure [mbar]
  temperature_K: 300.0,
  shape_correction: true,
  eddy_damping: true,
  num_points: 300,
};

/**
 * Computes exact magneto-gravitational equilibrium, levitation margin, trap depth,
 * 3D harmonic frequencies, damping rates, motional PSDs, and vertical potential well U(y).
 */
export function computeMagneticSpectraJS(rawParams = {}) {
  const p = { ...DEFAULT_MAGNETIC_PARAMS, ...rawParams };
  const mat = DIAMAGNETIC_MATERIALS[p.material] || DIAMAGNETIC_MATERIALS.graphite;
  const r = p.radius_um * UM;
  const V = (4.0 / 3.0) * PI * r * r * r;
  const m = mat.rho * V;
  const chiBare = mat.chi_m;
  const chiEff = p.shape_correction ? chiBare / (1.0 + chiBare / 3.0) : chiBare;
  const absChi = Math.abs(chiEff);

  const bp = Math.max(1e-3, p.b_grad_T_m);
  const gAcc = p.gravity_g * G_ACCEL;
  const dGap = p.gap_mm * MM;

  // Axisymmetric quadrupole: B = (bp*x, -2*bp*y, bp*z + B0)
  // U(x,y,z) = (V |chi_eff| / 2 mu0) * (bp^2 x^2 + 4 bp^2 y^2 + (bp z + B0)^2) + m g y
  // Stiffness: kx = kz = (V |chi_eff| / mu0) bp^2,  ky = 4 (V |chi_eff| / mu0) bp^2
  const kx = (V * absChi / MU0) * bp * bp;
  const ky = 4.0 * kx;
  const kz = kx;

  const wx = Math.sqrt(kx / m);
  const wy = Math.sqrt(ky / m);
  const wz = Math.sqrt(kz / m);

  const yEq = -(m * gAcc) / ky; // negative = sagging downward below magnetic null
  const levMargin = gAcc > 0 ? (ky * dGap) / (m * gAcc) : 999.0;
  const isLevitated = Math.abs(yEq) < dGap;
  const clearance = Math.max(0.0, dGap - Math.abs(yEq));
  const trapDepthJ = isLevitated ? 0.5 * ky * clearance * clearance : 0.0;
  const trapDepthK = trapDepthJ / KB;

  // Epstein gas damping + Eddy-current damping for conducting diamagnets
  const Pgas = p.pressure_mbar * MBAR;
  const Tgas = p.temperature_K;
  const vth = 500.0;
  const GammaGas = (1.0 + PI / 8.0) * (1.0 / (mat.rho * r)) * ((M_AIR * vth * Pgas) / (KB * Tgas));
  const eddyFactor = p.eddy_damping && mat.sigma > 0 ? (mat.sigma * r * r) / (5.0 * mat.rho) : 0.0;
  const GammaEddyX = eddyFactor * bp * bp;
  const GammaEddyY = eddyFactor * (2.0 * bp) * (2.0 * bp);
  const GammaEddyZ = GammaEddyX;

  const Gx = Math.max(GammaGas + GammaEddyX, 0.05 * HZ);
  const Gy = Math.max(GammaGas + GammaEddyY, 0.05 * HZ);
  const Gz = Math.max(GammaGas + GammaEddyZ, 0.05 * HZ);

  // Motional one-sided PSDs on dynamic frequency grid [0.5 Hz .. 2.6 * fy]
  const fxHz = wx / HZ, fyHz = wy / HZ, fzHz = wz / HZ;
  const fMinHz = Math.max(0.2, fxHz * 0.15);
  const fMaxHz = Math.max(20.0, fyHz * 1.85);
  const N = Math.max(64, Math.round(p.num_points));
  const f_Hz = new Array(N);
  const Sxx = new Array(N);
  const Syy = new Array(N);
  const Szz = new Array(N);
  const floor = 1e-24;

  const SthX = 4.0 * m * KB * Tgas * Gx;
  const SthY = 4.0 * m * KB * Tgas * Gy;
  const SthZ = 4.0 * m * KB * Tgas * Gz;

  for (let i = 0; i < N; i++) {
    const f = fMinHz + ((fMaxHz - fMinHz) * i) / (N - 1);
    const w = f * HZ;
    f_Hz[i] = f;
    Sxx[i] = (SthX / (m * m)) / ((wx * wx - w * w) ** 2 + (w * Gx) ** 2) + floor;
    Syy[i] = (SthY / (m * m)) / ((wy * wy - w * w) ** 2 + (w * Gy) ** 2) + floor;
    Szz[i] = (SthZ / (m * m)) / ((wz * wz - w * w) ** 2 + (w * Gz) ** 2) + floor;
  }

  // Vertical potential well U(y) - U_min (in micro-eV or Kelvin) over [-dGap, +dGap]
  const potN = 120;
  const y_mm = new Array(potN);
  const U_K = new Array(potN);
  const B_T = new Array(potN);
  const uMin = 0.5 * ky * yEq * yEq + m * gAcc * yEq;
  for (let i = 0; i < potN; i++) {
    const y = -dGap + (2.0 * dGap * i) / (potN - 1);
    y_mm[i] = y / MM;
    const uy = 0.5 * ky * y * y + m * gAcc * y;
    U_K[i] = (uy - uMin) / KB;
    B_T[i] = Math.hypot(2.0 * bp * y, p.B0_T);
  }

  return {
    engine: 'js-magnetic',
    f_Hz,
    Sxx,
    Syy,
    Szz,
    potential: { y_mm, U_K, B_T, y_eq_mm: yEq / MM },
    telemetry: {
      is_levitated: isLevitated,
      levitation_margin: levMargin,
      y_eq_um: yEq * 1e6,
      trap_depth_K: trapDepthK,
      fx_Hz: fxHz,
      fy_Hz: fyHz,
      fz_Hz: fzHz,
      gamma_gas_Hz: GammaGas / HZ,
      gamma_eddy_y_Hz: GammaEddyY / HZ,
      chi_eff: chiEff,
      mass_ng: m * 1e12,
      material_name: mat.name,
    },
  };
}
