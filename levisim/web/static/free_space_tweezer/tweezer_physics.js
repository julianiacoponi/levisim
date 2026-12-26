/**
 * Exact ES module port of levisim's free-space optical tweezer physics:
 *   - levisim/physics/tweezer.py (Tweezer)
 *   - levisim/physics/bead.py (Bead + SiO2_refractive_index_Malitson)
 *   - levisim/physics/gas.py (Gas)
 *   - levisim/physics/trap.py (Trap, including photon recoil z_eq_exact & Ωj_at_z_eq)
 *   - levisim/analysis/spectral_density_theory.py (SpectralDensityTheory)
 *
 * Cross-verified against Python levisim in tests/test_web_free_space.py.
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
export const UM = 1e-6;
export const NM = 1e-9;
export const MW = 1e-3;
export const MBAR = 100.0;

export const DEFAULT_TWEEZER_PARAMS = {
  power_mW: 485.0,
  wavelength_nm: 1064.0,
  wx0_um: 0.9276,
  wy0_um: 1.0679,
  radius_nm: 60.1,
  density: 1850.0,
  eps_r: 1.98,
  use_malitson: false,
  pressure_mbar: 4e-3,
  temperature_K: 300.0,
  gamma_fbx_kHz: 2.1,
  gamma_fby_kHz: 2.5,
  gamma_fbz_kHz: 0.2,
  beta: Math.SQRT2,
  psi_deg: 45.0,
  detection_floor: 1e-27,
  photon_recoil: false,
  f_min_kHz: 10.0,
  f_max_kHz: 220.0,
  num_points: 360,
};

/**
 * Malitson (1965) Sellmeier refractive index of fused silica (SiO2).
 * Valid for 0.21-3.71 μm.
 */
export function sio2RefractiveIndexMalitson(lambdaM) {
  const lamUm = lambdaM / UM;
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
 * Computes exact Trap derived quantities matching levisim.physics.trap.Trap.
 */
export function buildTrapPhysics(rawParams = {}) {
  const p = { ...DEFAULT_TWEEZER_PARAMS, ...rawParams };

  const Power = p.power_mW * MW;
  const lambda = p.wavelength_nm * NM;
  const wx0 = p.wx0_um * UM;
  const wy0 = p.wy0_um * UM;
  const k = (2.0 * PI) / lambda;
  const w0 = Math.sqrt(wx0 * wy0);
  const zR = (PI * w0 * w0) / lambda;
  const wz0 = Math.SQRT2 * zR;
  const E0sq = (4.0 * Power) / (PI * w0 * w0 * EPS0 * C);
  const E0 = Math.sqrt(E0sq);

  // Bead
  const r = p.radius_nm * NM;
  const rho = p.density;
  const V = (4.0 / 3.0) * PI * r * r * r;
  const m = rho * V;
  const epsr = p.use_malitson ? sio2RefractiveIndexMalitson(lambda) ** 2 : p.eps_r;
  const alpha0 = 3.0 * V * EPS0 * ((epsr - 1.0) / (epsr + 2.0));

  // Radiation-reaction effective polarisability: α_eff = α / (1 - i (k^3 / 6πε0) α)
  const radTerm = (k * k * k / (6.0 * PI * EPS0)) * alpha0;
  const radDen = 1.0 + radTerm * radTerm;
  const alphaRe = alpha0 / radDen;
  const alphaIm = (alpha0 * radTerm) / radDen;

  // Bare Gaussian focal harmonic frequencies
  const kx0 = (alphaRe * E0sq) / (wx0 * wx0);
  const ky0 = (alphaRe * E0sq) / (wy0 * wy0);
  const kz0 = (alphaRe * E0sq) / (wz0 * wz0);
  const Ox0 = Math.sqrt(kx0 / m);
  const Oy0 = Math.sqrt(ky0 / m);
  const Oz0 = Math.sqrt(kz0 / m);

  // Gaussian beam potential, force & scattering helpers (matching Trap.Utw, Trap.Ftwj & Trap.F_scattering)
  const wProf = z => Math.sqrt(1.0 + (z / zR) ** 2);
  const EampSq = (x, y, z) => {
    const wz = wProf(z);
    const ell = (x / (wx0 * wz)) ** 2 + (y / (wy0 * wz)) ** 2;
    return (E0sq / (wz * wz)) * Math.exp(-2.0 * ell);
  };
  const Utw = (x, y, z) => -0.25 * alphaRe * EampSq(x, y, z);
  const Ftwx = (x, y, z) => ((4.0 * x) / ((wx0 * wProf(z)) ** 2)) * Utw(x, y, z);
  const Ftwy = (x, y, z) => ((4.0 * y) / ((wy0 * wProf(z)) ** 2)) * Utw(x, y, z);
  const Ftwz = (x, y, z) => {
    const wz = wProf(z);
    const ell = (x / (wx0 * wz)) ** 2 + (y / (wy0 * wz)) ** 2;
    return ((4.0 * z) / ((wz0 * wz) ** 2)) * Utw(x, y, z) * (1.0 - 2.0 * ell);
  };
  const Fscat = (x, y, z) => {
    const phaseGrad = k - zR / (zR * zR + z * z);
    return 0.5 * alphaIm * EampSq(x, y, z) * phaseGrad;
  };

  // Linearised and exact on-axis photon-recoil equilibrium z_eq
  const zEqLinear = (alphaIm / alphaRe) * k * (zR * zR - zR / k);
  let trapped = true;
  let zEqExact = 0.0;
  let Ox = Ox0, Oy = Oy0, Oz = Oz0;

  if (p.photon_recoil) {
    // Exact closed-form quadratic for Ftwz(0, 0, z) + Fscat(0, 0, z) = 0 in u = z / zR:
    //   (alphaIm * k * zR) u^2 - alphaRe * u + alphaIm * (k * zR - 1) = 0
    // Smaller root u1 is the stable equilibrium; larger root u2 is the unstable escape barrier.
    const totalFz = z => Ftwz(0, 0, z) + Fscat(0, 0, z);
    const kzR = k * zR;
    if (alphaIm === 0.0) {
      zEqExact = 0.0;
    } else if (alphaRe <= 0.0) {
      trapped = false;
      zEqExact = null;
    } else {
      const aQuad = alphaIm * kzR;
      const cQuad = alphaIm * (kzR - 1.0);
      const disc = alphaRe * alphaRe - 4.0 * aQuad * cQuad;
      if (disc <= 0.0) {
        // Radiation pressure exceeds the maximum optical gradient force (axial blowout)
        trapped = false;
        zEqExact = null;
      } else {
        // Numerically stable Citardauq form for the smaller (stable) root u1
        const u1 = (2.0 * cQuad) / (alphaRe + Math.sqrt(disc));
        zEqExact = u1 * zR;
      }
    }

    if (trapped) {
      // Central-difference shifted harmonic frequencies at z_eq_exact (Trap.Ωj_at_z_eq)
      const h = 1e-4 * w0;
      const kxShift = -(Ftwx(h, 0, zEqExact) - Ftwx(-h, 0, zEqExact)) / (2.0 * h);
      const kyShift = -(Ftwy(0, h, zEqExact) - Ftwy(0, -h, zEqExact)) / (2.0 * h);
      const kzShift = -(totalFz(zEqExact + h) - totalFz(zEqExact - h)) / (2.0 * h);
      if (!(kxShift > 0 && kyShift > 0 && kzShift > 0)) {
        trapped = false;
        zEqExact = null;
        Ox = 0.0;
        Oy = 0.0;
        Oz = 0.0;
      } else {
        Ox = Math.sqrt(kxShift / m);
        Oy = Math.sqrt(kyShift / m);
        Oz = Math.sqrt(kzShift / m);
      }
    } else {
      Ox = 0.0;
      Oy = 0.0;
      Oz = 0.0;
    }
  }

  // Gas damping (Epstein drag, Cavalleri et al. 2010)
  const Pgas = p.pressure_mbar * MBAR;
  const Tgas = p.temperature_K;
  const vth = Math.sqrt((8.0 / PI) * KB * Tgas / M_AIR);
  const Gth = (1.0 + PI / 8.0) * (1.0 / (rho * r)) * ((M_AIR * vth * Pgas) / (KB * Tgas));

  const Gfbx = p.gamma_fbx_kHz * KHZ;
  const Gfby = p.gamma_fby_kHz * KHZ;
  const Gfbz = p.gamma_fbz_kHz * KHZ;
  const Gx = Gth + Gfbx;
  const Gy = Gth + Gfby;
  const Gz = Gth + Gfbz;

  // Thermal & directed force spectral densities
  const SthTwo = 2.0 * m * KB * Tgas * Gth; // two-sided [N^2/Hz]
  const fth = Math.sqrt(SthTwo);
  const beta = p.beta;
  const psi = p.psi_deg * DEG;
  const cosPsi = Math.cos(psi);
  const sinPsi = Math.sin(psi);

  // Photon recoil heating rates (Trap.photon_recoil_heating_rates, using |α_eff|^2)
  // and recoil force PSD (diagonal of Tweezer.noise, two-sided [N^2/Hz]), with the weights
  // (2, 1, 2 + 5A²), A = 1 - 1/(k zR), of Tweezer.recoil_coefficients for a lossless bead
  // One-sided imprecision SQL: G_xx^imp * G_FF^ba >= ħ^2 => G_xx^imp,SQL = x_zpf^2 / (2 Γ_rec)
  const alphaAbs = Math.hypot(alphaRe, alphaIm);
  const recForcePref = (PI * HBAR / (15.0 * EPS0)) * ((alphaAbs * E0) / (2.0 * PI)) ** 2 * (k ** 5);
  // the bead sits at z_eq, where the light is weaker than at the focus
  const recForceAtZeq = p.photon_recoil ? recForcePref / wProf(zEqExact || 0.0) ** 2 : 0.0;
  const A = 1.0 - 1.0 / (k * zR);
  const SrecTwoX = 2.0 * recForceAtZeq;
  const SrecTwoY = 1.0 * recForceAtZeq;
  const SrecTwoZ = (2.0 + 5.0 * A * A) * recForceAtZeq;
  const recX = (2.0 * recForcePref) / (2.0 * m * HBAR * Ox0);
  const xZpf = Math.sqrt(HBAR / (2.0 * m * Ox0));
  const sImpSqlX = recX > 0 ? (xZpf * xZpf) / (2.0 * recX) : 0.0;

  // One-sided (matching SpectralDensityTheory(one_sided=True) + 2 * Tweezer.noise when photon_recoil=true)
  const SthOne = 2.0 * SthTwo;
  const SdirOne = 2.0 * (beta * beta) * SthTwo;
  const Sffx = SthOne + SdirOne * cosPsi * cosPsi + 2.0 * SrecTwoX;
  const Sffy = SthOne + SdirOne * sinPsi * sinPsi + 2.0 * SrecTwoY;
  const Sffz = SthOne + 2.0 * SrecTwoZ;
  const Sfpsi = SdirOne * cosPsi * sinPsi;

  // Effective motional temperatures from equipartition (including recoil diffusion when photon_recoil=true)
  const TeffX = (SthTwo * (1.0 + beta * beta * cosPsi * cosPsi) + SrecTwoX) / (2.0 * m * KB * Gx);
  const TeffY = (SthTwo * (1.0 + beta * beta * sinPsi * sinPsi) + SrecTwoY) / (2.0 * m * KB * Gy);
  const TeffZ = (SthTwo + SrecTwoZ) / (2.0 * m * KB * Gz);

  // The energy that the bead needs to leave the trap, in units of k_B times the highest of the three
  // temperatures: the depth of the well or, with photon recoil, the lower barrier on the side to which the
  // light pushes. Uz is the potential of both forces on the beam axis, u = z / zR; they balance at two
  // points, the equilibrium u1 and the top of the barrier (1 - 1/kzR) / u1.
  const Uz = u => -0.25 * E0sq * (alphaRe / (1.0 + u * u) + alphaIm * ((2.0 * k * zR - 1.0) * Math.atan(u) - u / (1.0 + u * u)));
  const u1 = (p.photon_recoil && zEqExact) ? zEqExact / zR : 0.0;
  const escapeEnergy = u1 > 0 ? Uz((1.0 - 1.0 / (k * zR)) / u1) - Uz(u1) : 0.25 * alphaRe * E0sq;
  const depthKT = trapped ? escapeEnergy / (KB * Math.max(TeffX, TeffY, TeffZ)) : null;

  // Coherence γ_xy = |S_xy| / √(S_xx S_yy): the shared part of the forces on x and y, recoil included
  const gammaXY = Math.abs(Sfpsi) / Math.sqrt(Sffx * Sffy);

  return {
    params: p,
    trapped,
    m, r, V, rho, epsr, lambda, k, w0, wx0, wy0, wz0, zR, E0,
    alphaRe, alphaIm,
    Ox, Oy, Oz, Ox0, Oy0, Oz0,
    Gth, Gx, Gy, Gz,
    fth, SthTwo, SthOne, SdirOne, SrecTwoX, SrecTwoY, SrecTwoZ, Sffx, Sffy, Sffz, Sfpsi,
    TeffX, TeffY, TeffZ, depthKT, gammaXY,
    zEqLinear, zEqExact,
    xZpf, recX, sImpSqlX,
  };
}

/**
 * Evaluates full motional PSDs, co-/quad-spectra, and balanced optical detector spectra
 * on the requested frequency grid, with extra points on the three lines (see frequency_grid.js).
 */
export function computeTweezerSpectraJS(rawParams = {}) {
  const tr = buildTrapPhysics(rawParams);
  const p = tr.params;
  const lines = tr.trapped ? [[tr.Ox, tr.Gx], [tr.Oy, tr.Gy], [tr.Oz, tr.Gz]] : [];
  const f_kHz = resonanceGrid(p.f_min_kHz, p.f_max_kHz, p.num_points, lines.map(([O, G]) => [O / KHZ, G / KHZ]));
  const N = f_kHz.length;
  const floor = p.detection_floor;

  const Sxx = new Array(N);
  const Syy = new Array(N);
  const Szz = new Array(N);
  const Sxx_th = new Array(N);
  const Syy_th = new Array(N);
  const Cxy = new Array(N);
  const Qxy = new Array(N);
  const S_opt_x = new Array(N);
  const S_opt_y = new Array(N);
  const S_opt_z = new Array(N);

  const m2 = tr.m * tr.m;
  const Ox2 = tr.Ox * tr.Ox;
  const Oy2 = tr.Oy * tr.Oy;
  const Oz2 = tr.Oz * tr.Oz;

  for (let i = 0; i < N; i++) {
    if (!tr.trapped) {
      Sxx[i] = floor;
      Syy[i] = floor;
      Szz[i] = floor;
      Sxx_th[i] = 0.0;
      Syy_th[i] = 0.0;
      Cxy[i] = 0.0;
      Qxy[i] = 0.0;
      S_opt_x[i] = 1.0;
      S_opt_y[i] = 1.0;
      S_opt_z[i] = 1.0;
      continue;
    }
    const w = f_kHz[i] * KHZ;
    const w2 = w * w;

    const rx = Ox2 - w2, ix = tr.Gx * w;
    const ry = Oy2 - w2, iy = tr.Gy * w;
    const rz = Oz2 - w2, iz = tr.Gz * w;

    const dx = m2 * (rx * rx + ix * ix);
    const dy = m2 * (ry * ry + iy * iy);
    const dz = m2 * (rz * rz + iz * iz);

    const sxxPure = tr.Sffx / dx;
    const syyPure = tr.Sffy / dy;
    const szzPure = tr.Sffz / dz;

    Sxx[i] = sxxPure + floor;
    Syy[i] = syyPure + floor;
    Szz[i] = szzPure + floor;
    Sxx_th[i] = tr.SthOne / dx;
    Syy_th[i] = tr.SthOne / dy;

    // χxy(ω) = χx*(ω) χy(ω) = [(rx + i ix)(ry - i iy)] / (m^2 (rx^2+ix^2)(ry^2+iy^2))
    const denomXY = m2 * (rx * rx + ix * ix) * (ry * ry + iy * iy);
    const reChiXY = (rx * ry + ix * iy) / denomXY;
    const imChiXY = (ix * ry - rx * iy) / denomXY;
    Cxy[i] = reChiXY * tr.Sfpsi;
    Qxy[i] = -imChiXY * tr.Sfpsi;

    // Optical balanced forward-scattering detection spectra in shot-noise units (SNU)
    S_opt_x[i] = 1.0 + sxxPure / floor;
    S_opt_y[i] = 1.0 + syyPure / floor;
    S_opt_z[i] = 1.0 + szzPure / floor;
  }

  return {
    engine: 'js-60fps',
    f_kHz,
    Sxx, Syy, Szz,
    Sxx_th, Syy_th,
    Cxy, Qxy,
    S_opt_x, S_opt_y, S_opt_z,
    detection_floor: floor,
    telemetry: {
      trapped: tr.trapped,
      fx_kHz: tr.Ox / KHZ,
      fy_kHz: tr.Oy / KHZ,
      fz_kHz: tr.Oz / KHZ,
      gamma_th_Hz: tr.Gth / HZ,
      gamma_x_kHz: tr.Gx / KHZ,
      gamma_y_kHz: tr.Gy / KHZ,
      gamma_z_kHz: tr.Gz / KHZ,
      T_eff_x_K: tr.TeffX,
      T_eff_y_K: tr.TeffY,
      T_eff_z_K: tr.TeffZ,
      depth_kT: tr.depthKT,
      coherence_xy: tr.gammaXY,
      z_eq_nm: tr.trapped ? tr.zEqExact / NM : null,
      z_eq_linear_nm: tr.zEqLinear / NM,
      mass_fg: tr.m * 1e18,
      x_zpf_pm: tr.xZpf * 1e12,
      recoil_x_kHz: tr.recX / KHZ,
      S_imp_sql_x: tr.sImpSqlX,
    },
  };
}

/**
 * Generates realistic Bartlett-averaged noisy spectral points around the exact theory
 * (using exact Bendat-Piersol chi-squared / Wishart complex Gaussian statistics with `nd`
 * segments, matching SpectralDensityEstimate variance formulas!) for instant 60 FPS
 * simulated-trace overlay in static browser mode. The points are evenly spaced in frequency, as
 * the bins of an estimate are, however dense the grid of the theory is on the lines.
 */
export function generateSyntheticEstimate(spectra, numSegments = 40, seed = 2026) {
  // Deterministic Mulberry32 PRNG + Box-Muller normals
  let s = seed >>> 0;
  const rand = () => {
    s = (s + 0x6D2B79F5) >>> 0;
    let t = Math.imul(s ^ (s >>> 15), 1 | s);
    t = (t + Math.imul(t ^ (t >>> 7), 61 | t)) ^ t;
    return ((t ^ (t >>> 14)) >>> 0) / 4294967296;
  };
  const randn = () => {
    const u1 = Math.max(1e-12, rand());
    const u2 = rand();
    return Math.sqrt(-2.0 * Math.log(u1)) * Math.cos(2.0 * PI * u2);
  };

  const f = spectra.f_kHz;
  const spacing = (f[f.length - 1] - f[0]) / 120;
  const fOut = [], sxxOut = [], syyOut = [], cxyOut = [];

  for (let i = 0; i < f.length; i++) {
    if (f[i] < f[0] + fOut.length * spacing) continue;
    const Sxx = spectra.Sxx[i];
    const Syy = spectra.Syy[i];
    const Cxy = spectra.Cxy[i];
    const Qxy = spectra.Qxy[i];
    const sigX = Math.sqrt(Sxx / 2);
    const sigY = Math.sqrt(Syy / 2);
    // Complex coherence ρ = (Cxy - i Qxy) / sqrt(Sxx Syy)
    const den = Math.sqrt(Math.max(1e-80, Sxx * Syy));
    const rhoR = Math.max(-0.999, Math.min(0.999, Cxy / den));
    const rhoI = Math.max(-0.999, Math.min(0.999, -Qxy / den));
    const rho2 = Math.min(0.998, rhoR * rhoR + rhoI * rhoI);
    const orth = Math.sqrt(1.0 - rho2);

    let accXX = 0, accYY = 0, accC = 0;
    for (let seg = 0; seg < numSegments; seg++) {
      const z1r = randn(), z1i = randn();
      const z2r = randn(), z2i = randn();
      const xr = sigX * z1r, xi = sigX * z1i;
      // y = sigY * (rho* z1 + orth z2) so <x* y> = sigX sigY rho
      const yr = sigY * (rhoR * z1r + rhoI * z1i + orth * z2r);
      const yi = sigY * (rhoR * z1i - rhoI * z1r + orth * z2i);
      accXX += xr * xr + xi * xi;
      accYY += yr * yr + yi * yi;
      accC += xr * yr + xi * yi;
    }
    fOut.push(spectra.f_kHz[i]);
    sxxOut.push(accXX / numSegments);
    syyOut.push(accYY / numSegments);
    cxyOut.push(accC / numSegments);
  }
  return { f_kHz: fOut, Sxx: sxxOut, Syy: syyOut, Cxy: cxyOut };
}

/**
 * The bins of an estimate { f_kHz, Sxx, Syy, Cxy } on [fMin, fMax] as dots for a plot, at most about
 * 300 however fine the bins are: each dot is the average of the bins in an interval of a sixth of its
 * distance to the nearest of `lines` (frequencies in kHz), at most 1/140 of the window. So the bins
 * beside a line are all kept, the line is neither missed nor smeared, and the wings keep their level.
 */
export function thinnedEstimate(estimate, lines, fMin, fMax) {
  const inside = estimate.f_kHz.map((f, i) => [f, i]).filter(([f]) => f >= fMin && f <= fMax);
  const out = { f_kHz: [], Sxx: [], Syy: [], Cxy: [] };
  if (inside.length < 2) return out;
  const df = inside[1][0] - inside[0][0];
  const average = (values, bins) => bins.reduce((sum, [, i]) => sum + values[i], 0) / bins.length;
  for (let j = 0; j < inside.length;) {
    const distance = Math.min(...lines.map(f0 => Math.abs(inside[j][0] - f0)));
    const width = Math.min(distance / 6, (fMax - fMin) / 140);
    const bins = inside.slice(j, j + Math.max(1, Math.floor(width / df)));
    out.f_kHz.push(bins.reduce((sum, [f]) => sum + f, 0) / bins.length);
    for (const key of ['Sxx', 'Syy', 'Cxy']) out[key].push(average(estimate[key], bins));
    j += bins.length;
  }
  return out;
}

/**
 * In-place radix-2 Cooley-Tukey FFT (forward if inverse=false, inverse unscaled if inverse=true).
 */
function fftRadix2(re, im, inverse = false) {
  const n = re.length;
  for (let i = 1, j = 0; i < n; i++) {
    let bit = n >> 1;
    for (; j & bit; bit >>= 1) j ^= bit;
    j ^= bit;
    if (i < j) {
      let tmp = re[i]; re[i] = re[j]; re[j] = tmp;
      tmp = im[i]; im[i] = im[j]; im[j] = tmp;
    }
  }
  const sign = inverse ? 1 : -1;
  for (let len = 2; len <= n; len <<= 1) {
    const ang = (sign * 2 * PI) / len;
    const wRe = Math.cos(ang), wIm = Math.sin(ang);
    const half = len >> 1;
    for (let i = 0; i < n; i += len) {
      let curRe = 1, curIm = 0;
      for (let j = 0; j < half; j++) {
        const uRe = re[i + j], uIm = im[i + j];
        const vRe = re[i + j + half] * curRe - im[i + j + half] * curIm;
        const vIm = re[i + j + half] * curIm + im[i + j + half] * curRe;
        re[i + j] = uRe + vRe;
        im[i + j] = uIm + vIm;
        re[i + j + half] = uRe - vRe;
        im[i + j + half] = uIm - vIm;
        const nextRe = curRe * wRe - curIm * wIm;
        curIm = curRe * wIm + curIm * wRe;
        curRe = nextRe;
      }
    }
  }
}

/**
 * Exact arbitrary-length forward FFT (radix-2 fast path + Bluestein chirp-z for non-powers-of-2),
 * matching numpy.fft.fft to machine precision.
 */
export function fftExact(realInput) {
  const n = realInput.length;
  if ((n & (n - 1)) === 0) {
    const re = Float64Array.from(realInput);
    const im = new Float64Array(n);
    fftRadix2(re, im, false);
    return { re, im };
  }
  let m = 1;
  while (m < 2 * n - 1) m <<= 1;
  const cosT = new Float64Array(n);
  const sinT = new Float64Array(n);
  for (let k = 0; k < n; k++) {
    const ang = (PI * ((k * k) % (2 * n))) / n;
    cosT[k] = Math.cos(ang);
    sinT[k] = Math.sin(ang);
  }
  const aRe = new Float64Array(m), aIm = new Float64Array(m);
  const bRe = new Float64Array(m), bIm = new Float64Array(m);
  for (let k = 0; k < n; k++) {
    aRe[k] = realInput[k] * cosT[k];
    aIm[k] = -realInput[k] * sinT[k];
  }
  bRe[0] = 1;
  for (let k = 1; k < n; k++) {
    bRe[k] = bRe[m - k] = cosT[k];
    bIm[k] = bIm[m - k] = sinT[k];
  }
  fftRadix2(aRe, aIm, false);
  fftRadix2(bRe, bIm, false);
  for (let k = 0; k < m; k++) {
    const r = aRe[k] * bRe[k] - aIm[k] * bIm[k];
    const i = aRe[k] * bIm[k] + aIm[k] * bRe[k];
    aRe[k] = r; aIm[k] = i;
  }
  fftRadix2(aRe, aIm, true);
  const re = new Float64Array(n), im = new Float64Array(n);
  for (let k = 0; k < n; k++) {
    const ar = aRe[k] / m, ai = aIm[k] / m;
    re[k] = ar * cosT[k] + ai * sinT[k];
    im[k] = -ar * sinT[k] + ai * cosT[k];
  }
  return { re, im };
}

/**
 * Unit-mean-square normalised window matching SpectralDensityEstimate.make_window (fftbins=True).
 */
export function makeWindowJS(windowName, n) {
  const w = new Float64Array(n);
  const key = (windowName || 'rectangular').toLowerCase();
  if (key === 'rectangular' || key === 'boxcar' || key === 'none') {
    w.fill(1.0);
    return w;
  }
  for (let i = 0; i < n; i++) {
    const phi = (2 * PI * i) / n;
    if (key === 'hann') {
      w[i] = 0.5 - 0.5 * Math.cos(phi);
    } else if (key === 'hamming') {
      w[i] = 0.54 - 0.46 * Math.cos(phi);
    } else if (key === 'blackmanharris') {
      w[i] = 0.35875 - 0.48829 * Math.cos(phi) + 0.14128 * Math.cos(2 * phi) - 0.01168 * Math.cos(3 * phi);
    } else if (key === 'flattop') {
      w[i] = 0.21557895 - 0.41663158 * Math.cos(phi) + 0.277263158 * Math.cos(2 * phi)
        - 0.083578947 * Math.cos(3 * phi) + 0.006947368 * Math.cos(4 * phi);
    } else {
      w[i] = 1.0;
    }
  }
  let ms = 0;
  for (let i = 0; i < n; i++) ms += w[i] * w[i];
  const rms = Math.sqrt(ms / n);
  for (let i = 0; i < n; i++) w[i] /= rms;
  return w;
}

/* Small dense-matrix helpers for the exact discretisation below (row-major arrays of arrays). */
function matMul(A, B) {
  const n = A.length, m = B[0].length, k = B.length;
  const C = Array.from({ length: n }, () => new Array(m).fill(0));
  for (let i = 0; i < n; i++) for (let l = 0; l < k; l++) {
    const a = A[i][l];
    if (a === 0) continue;
    for (let j = 0; j < m; j++) C[i][j] += a * B[l][j];
  }
  return C;
}

/** Matrix exponential by scaling and squaring of a Taylor series (for small, well-scaled matrices). */
function matExp(M) {
  const n = M.length;
  let norm = 0;
  for (const row of M) norm = Math.max(norm, row.reduce((acc, v) => acc + Math.abs(v), 0));
  if (!Number.isFinite(norm)) {
    throw new Error('matExp: matrix contains non-finite entries');
  }
  const squarings = norm > 0 ? Math.max(0, Math.ceil(Math.log2(norm / 0.25))) : 0;
  const scale = 2 ** -squarings;
  const X = M.map(row => row.map(v => v * scale));
  let E = Array.from({ length: n }, (_, i) => Array.from({ length: n }, (_, j) => (i === j ? 1 : 0)));
  let term = E.map(row => row.slice());
  for (let k = 1; k <= 18; k++) {
    term = matMul(term, X).map(row => row.map(v => v / k));
    E = E.map((row, i) => row.map((v, j) => v + term[i][j]));
  }
  for (let s = 0; s < squarings; s++) E = matMul(E, E);
  return E;
}

/** Lower-triangular Cholesky factor of a symmetric positive semi-definite matrix. */
function cholesky(Q) {
  const n = Q.length;
  const L = Array.from({ length: n }, () => new Array(n).fill(0));
  for (let i = 0; i < n; i++) {
    for (let j = 0; j <= i; j++) {
      let sum = Q[i][j];
      for (let k = 0; k < j; k++) sum -= L[i][k] * L[j][k];
      if (i === j) L[i][i] = Math.sqrt(Math.max(sum, 0));
      else L[i][j] = L[j][j] > 0 ? sum / L[j][j] : 0;
    }
  }
  return L;
}

/** Standard normal numbers from a seed: Mulberry32 and Box-Muller (both outputs used). */
function normalNumbers(seed) {
  let s = (seed >>> 0) || 1;
  const rand = () => {
    s = (s + 0x6D2B79F5) >>> 0;
    let t = Math.imul(s ^ (s >>> 15), 1 | s);
    t = (t + Math.imul(t ^ (t >>> 7), 61 | t)) ^ t;
    return ((t ^ (t >>> 14)) >>> 0) / 4294967296;
  };
  let spare = null;
  return () => {
    if (spare !== null) { const v = spare; spare = null; return v; }
    const r = Math.sqrt(-2.0 * Math.log(Math.max(1e-12, rand())));
    const a = 2.0 * PI * rand();
    spare = r * Math.sin(a);
    return r * Math.cos(a);
  };
}

/**
 * A stochastic free-space Langevin time trace of (x, y), recorded in chunks so that the lab can
 * show it while it is being recorded. The motion of each axis is a damped oscillator driven by the
 * thermal force noise and by the directional (ψ, β) force noise, which is common to x and y. It is
 * stepped with the exact discretisation of that linear system at the sample interval (Van Loan's
 * method: one matrix exponential, once), so the trace has the trap's frequencies, damping and
 * variances at any sample rate, at one step per sample. The stored samples are what the detector gives:
 * the motion plus white noise of the one-sided density detection_floor, the floor of the spectra.
 *
 * Returns { x, y (Float64Array, metres), dt, fs_Hz, num_samples, trap, count, done, step(n), state() }:
 * step(n) adds up to n more samples and returns how many it added; state() is the current
 * (x, vx, y, vy) in m and m/s, without detection noise. initial_state, in the same form, replaces the
 * stationary start.
 */
export function createFreeSpaceTraceRecorder(rawParams = {}, {
  duration_s = 0.15,
  fs_Hz = 1_000_000,
  seed = 2026,
  initial_state = null,
} = {}) {
  const tr = buildTrapPhysics(rawParams);
  const p = tr.params;
  const dt = 1.0 / fs_Hz;
  const numSamples = Math.max(256, Math.round(duration_s * fs_Hz));
  const wx = tr.Ox, wy = tr.Oy;
  const gx = tr.Gx, gy = tr.Gy;
  if (!tr.trapped || !(wx > 0) || !(wy > 0)) {
    const rec = {
      x: new Float64Array(numSamples),
      y: new Float64Array(numSamples),
      dt,
      fs_Hz,
      duration_s: numSamples * dt,
      num_samples: numSamples,
      trap: tr,
      count: 0,
      done: false,
      step(n = numSamples) {
        const end = Math.min(numSamples, rec.count + Math.max(0, Math.floor(n)));
        const added = end - rec.count;
        rec.count = end;
        rec.done = end >= numSamples;
        return added;
      },
      state() {
        return [0, 0, 0, 0];
      },
    };
    return rec;
  }
  const beta = p.beta;
  const psi = (p.psi_deg * PI) / 180.0;
  const c = Math.cos(psi), sn = Math.sin(psi);
  // velocity diffusion of the thermal force, 2 kB T Γ_th / m (m² s⁻³), plus recoil diffusion when enabled
  const D = (2 * KB * p.temperature_K * tr.Gth) / tr.m;
  const DrecX = tr.SrecTwoX / (tr.m * tr.m);
  const DrecY = tr.SrecTwoY / (tr.m * tr.m);

  // state s = (x, vx/ωx, y, vy/ωy), scaled so that every entry of A·dt is of order one
  const A = [
    [0, wx, 0, 0],
    [-wx, -gx, 0, 0],
    [0, 0, 0, wy],
    [0, 0, -wy, -gy],
  ];
  const Q = [
    [0, 0, 0, 0],
    [0, (D * (1 + beta * beta * c * c) + DrecX) / (wx * wx), 0, (D * beta * beta * c * sn) / (wx * wy)],
    [0, 0, 0, 0],
    [0, (D * beta * beta * c * sn) / (wx * wy), 0, (D * (1 + beta * beta * sn * sn) + DrecY) / (wy * wy)],
  ];
  // Van Loan: exp([[-A, Q], [0, Aᵀ]] dt) = [[·, F⁻¹ Qd], [0, Fᵀ]]
  const M = Array.from({ length: 8 }, () => new Array(8).fill(0));
  for (let i = 0; i < 4; i++) for (let j = 0; j < 4; j++) {
    M[i][j] = -A[i][j] * dt;
    M[i][j + 4] = Q[i][j] * dt;
    M[i + 4][j + 4] = A[j][i] * dt;
  }
  const E = matExp(M);
  const F = Array.from({ length: 4 }, (_, i) => Array.from({ length: 4 }, (_, j) => E[j + 4][i + 4]));
  const E12 = Array.from({ length: 4 }, (_, i) => E[i].slice(4, 8));
  const Qd = matMul(F, E12);
  for (let i = 0; i < 4; i++) for (let j = 0; j < i; j++) { const v = 0.5 * (Qd[i][j] + Qd[j][i]); Qd[i][j] = v; Qd[j][i] = v; }
  const L = cholesky(Qd);

  const randn = normalNumbers(seed);
  // the detection noise has its own numbers, so that the floor does not change the motion
  const detectorNoise = normalNumbers(seed + 1);
  const detector_rms = Math.sqrt((p.detection_floor * fs_Hz) / 2);

  // start in the stationary state of each axis, at the trap's effective temperatures (without the x-y
  // correlation of the directed force, which builds up within a damping time)
  const sx = Math.sqrt((KB * tr.TeffX) / (tr.m * wx * wx));
  const sy = Math.sqrt((KB * tr.TeffY) / (tr.m * wy * wy));
  let st = [sx * randn(), sx * randn(), sy * randn(), sy * randn()];
  if (initial_state) st = [initial_state[0], initial_state[1] / wx, initial_state[2], initial_state[3] / wy];

  const rec = {
    x: new Float64Array(numSamples),
    y: new Float64Array(numSamples),
    dt,
    fs_Hz,
    duration_s: numSamples * dt,
    num_samples: numSamples,
    trap: tr,
    count: 0,
    done: false,
    step(n = numSamples) {
      const end = Math.min(numSamples, rec.count + Math.max(0, Math.floor(n)));
      for (let i = rec.count; i < end; i++) {
        rec.x[i] = st[0] + detector_rms * detectorNoise();
        rec.y[i] = st[2] + detector_rms * detectorNoise();
        const w0 = randn(), w1 = randn(), w2 = randn(), w3 = randn();
        const next = [0, 0, 0, 0];
        for (let r = 0; r < 4; r++) {
          next[r] = F[r][0] * st[0] + F[r][1] * st[1] + F[r][2] * st[2] + F[r][3] * st[3]
            + L[r][0] * w0 + L[r][1] * w1 + L[r][2] * w2 + L[r][3] * w3;
        }
        st = next;
      }
      const added = end - rec.count;
      rec.count = end;
      rec.done = end >= numSamples;
      return added;
    },
    state() {
      return [st[0], st[1] * wx, st[2], st[3] * wy];
    },
  };
  return rec;
}

/**
 * The lab's live (x, y) trace: a rolling window of len samples of createFreeSpaceTraceRecorder,
 * which is renewed, carrying the particle's state over, when its chunk ends or the parameters change.
 * An untrapped particle (no restoring force) shows a flat trace.
 *
 * Returns { t_ms, x_nm, y_nm (arrays of len), step(params, n) }: step adds n samples.
 */
export function createFreeSpaceLiveTrace({ len = 400, fs_Hz = 2_000_000, chunk_s = 0.05, seed = 2026 } = {}) {
  const live = {
    t_ms: Array.from({ length: len }, (_, i) => (i * 1e3) / fs_Hz),
    x_nm: new Array(len).fill(0),
    y_nm: new Array(len).fill(0),
    rec: null,
    key: null,
    step(params, n) {
      const key = JSON.stringify(params);
      for (let todo = n; todo > 0;) {
        if (key !== live.key || (live.rec && live.rec.done)) {
          const carry = live.rec ? live.rec.state() : null;
          const tr = buildTrapPhysics(params);
          live.key = key;
          live.rec = tr.Ox > 0 && tr.Oy > 0
            ? createFreeSpaceTraceRecorder(params, {
              duration_s: chunk_s, fs_Hz, seed: seed++,
              initial_state: carry && carry.every(Number.isFinite) ? carry : null,
            })
            : null;
        }
        const rec = live.rec;
        const start = rec ? rec.count : 0;
        const added = rec ? rec.step(Math.min(todo, len)) : Math.min(todo, len);
        live.x_nm.splice(0, added);
        live.y_nm.splice(0, added);
        for (let i = 0; i < added; i++) {
          live.x_nm.push(rec ? rec.x[start + i] / NM : 0);
          live.y_nm.push(rec ? rec.y[start + i] / NM : 0);
        }
        todo -= added;
      }
    },
  };
  return live;
}

/** The whole trace at once (see createFreeSpaceTraceRecorder). */
export function simulateFreeSpaceTraceJS(rawParams = {}, options = {}) {
  const rec = createFreeSpaceTraceRecorder(rawParams, options);
  rec.step(rec.num_samples);
  return rec;
}

/**
 * Exact JS port of levisim.analysis.SpectralDensityEstimate (Bartlett / Welch periodogram).
 * Supports num_segments, overlap [0..0.75], window, subtract_segment_mean,
 * num_segments_to_average, and one_sided, matching Python to machine precision.
 *
 * averaging_time_ms is the time that the averaged segments cover, in which samples shared by overlapping
 * segments count once. effective_averages is the number of independent segments with the same scatter,
 * so that a bin has the relative standard deviation 1/√effective_averages:
 * n / [1 + 2 Σ_j (1 - j/n) c_j²], with c_j = Σ_k w_k w_{k+jD} / Σ_k w_k² for a window w and segments that
 * start D samples apart (Welch, IEEE Trans. Audio Electroacoust. 15, 70 (1967)).
 */
export function estimateSpectralDensityJS(traceA, traceB, dt, {
  num_segments = 16,
  num_samples_per_segment = null,
  overlap = 0.0,
  window = 'rectangular',
  subtract_segment_mean = false,
  num_segments_to_average = null,
  one_sided = true,
} = {}) {
  const N = traceA.length;
  const ov = Math.max(0.0, Math.min(0.9, Number(overlap) || 0.0));
  const segLen = num_samples_per_segment
    ? Math.max(16, Math.min(N, Math.floor(num_samples_per_segment)))
    : Math.max(16, Math.floor(N / Math.max(1, Math.floor(num_segments))));
  const roundHalfToEven = x => {
    const f = Math.floor(x);
    const diff = x - f;
    if (Math.abs(diff - 0.5) < 1e-12) return (f % 2 === 0) ? f : f + 1;
    return Math.round(x);
  };
  const step = Math.max(1, roundHalfToEven(segLen * (1.0 - ov)));
  const totalSegs = ov > 0 ? Math.max(1, 1 + Math.floor((N - segLen) / step)) : Math.max(1, Math.floor(N / segLen));
  const nAvg = num_segments_to_average
    ? Math.max(1, Math.min(totalSegs, Math.floor(num_segments_to_average)))
    : totalSegs;

  const w = makeWindowJS(window, segLen);
  const segA = new Float64Array(segLen);
  const segB = new Float64Array(segLen);
  const accRe = new Float64Array(segLen);
  const accIm = new Float64Array(segLen);
  const sameTrace = traceA === traceB;

  for (let s = 0; s < nAvg; s++) {
    const start = s * step;
    let meanA = 0, meanB = 0;
    if (subtract_segment_mean) {
      for (let i = 0; i < segLen; i++) {
        meanA += traceA[start + i];
        meanB += traceB[start + i];
      }
      meanA /= segLen;
      meanB /= segLen;
    }
    for (let i = 0; i < segLen; i++) {
      segA[i] = (traceA[start + i] - meanA) * w[i];
      if (!sameTrace) segB[i] = (traceB[start + i] - meanB) * w[i];
    }
    const fA = fftExact(segA);
    const fB = sameTrace ? fA : fftExact(segB);
    for (let k = 0; k < segLen; k++) {
      // conj(fA) * fB
      accRe[k] += fA.re[k] * fB.re[k] + fA.im[k] * fB.im[k];
      accIm[k] += fA.re[k] * fB.im[k] - fA.im[k] * fB.re[k];
    }
  }

  const segTime = segLen * dt;
  const norm = (dt * dt) / (nAvg * segTime);   // every segment counts in full, also where they overlap
  const averagingTime = (segLen + (nAvg - 1) * step) * dt;
  let correlation = 1;
  for (let j = 1; j < nAvg && j * step < segLen; j++) {
    let c = 0;
    for (let k = 0; k + j * step < segLen; k++) c += (w[k] * w[k + j * step]) / segLen;
    correlation += 2 * (1 - j / nAvg) * c * c;
  }
  const df = 1.0 / segTime;
  // Number of non-negative frequency bins matching SpectralDensityEstimate: segLen // 2 + 1
  // Even segLen=2m -> [0, ..., m] (len m+1, Nyquist undoubled); odd segLen=2m+1 -> [0, ..., m] (len m+1)
  const nOne = Math.floor(segLen / 2) + 1;
  const nShift = Math.floor((segLen + 1) / 2);

  let freqHz, valRe, valIm;
  if (one_sided) {
    freqHz = new Float64Array(nOne);
    valRe = new Float64Array(nOne);
    valIm = new Float64Array(nOne);
    const hasNyq = segLen % 2 === 0;
    for (let k = 0; k < nOne; k++) {
      freqHz[k] = k * df;
      const mult = (k === 0 || (hasNyq && k === nOne - 1)) ? 1.0 : 2.0;
      valRe[k] = mult * norm * accRe[k];
      valIm[k] = mult * norm * accIm[k];
    }
  } else {
    freqHz = new Float64Array(segLen);
    valRe = new Float64Array(segLen);
    valIm = new Float64Array(segLen);
    // Exact np.fft.fftshift ordering for both even and odd segLen:
    // negative freqs [nShift .. segLen-1] first, then [0 .. nShift-1]
    for (let i = 0; i < segLen; i++) {
      const src = (i + nShift) % segLen;
      const kSigned = src < nShift ? src : src - segLen;
      freqHz[i] = kSigned * df;
      valRe[i] = norm * accRe[src];
      valIm[i] = norm * accIm[src];
    }
  }

  // Trapezoid area (variance estimate)
  let area = 0;
  for (let i = 0; i < freqHz.length - 1; i++) {
    area += 0.5 * (valRe[i] + valRe[i + 1]) * (freqHz[i + 1] - freqHz[i]);
  }

  return {
    freq_Hz: Array.from(freqHz),
    freq_kHz: Array.from(freqHz, f => f / 1e3),
    values_re: Array.from(valRe),
    values_im: Array.from(valIm),
    num_segments: totalSegs,
    num_segments_to_average: nAvg,
    num_samples_per_segment: segLen,
    segment_time_ms: segTime * 1e3,
    df_Hz: df,
    averaging_time_ms: averagingTime * 1e3,
    effective_averages: nAvg / correlation,
    measurement_bandwidth_Hz: 1.0 / averagingTime,
    overlap: ov,
    window,
    one_sided,
    area_m2: area,
    sigma_nm: Math.sqrt(Math.max(0, area)) * 1e9,
  };
}
