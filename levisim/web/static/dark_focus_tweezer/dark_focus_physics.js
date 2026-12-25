/**
 * Pure-JavaScript physics engine for the Structured Dark Focus Tweezer (DFT) web lab.
 *
 * The optical bottle beam superposes the Gaussian (l=0, p=0) and the Laguerre-Gauss (l=0, p=1) mode:
 *   F. Almeida et al., "Trapping Microparticles in a Structured Dark Focus",
 *   Phys. Rev. Lett. 131, 163601 (2023).
 * A sphere of lower index than its liquid (n_p < n_m) is pushed into the dark by the gradient force. It
 * feels the light averaged over its volume. The barrier, the thermal distribution of the coordinates and
 * the overdamped position spectra all follow from that potential.
 *
 * Mirrors levisim/physics/dark_focus.py function by function, on the same points and the same search grid,
 * so that both give the same numbers (`compute_dark_focus_state` in levisim/web/server.py, compared in
 * tests/test_web_dark_focus.py).
 */

const KB = 1.380649e-23;
const C_LIGHT = 299792458.0;

export const DEFAULT_DARK_FOCUS_PARAMS = {
  power_mW: 18.0,
  wavelength_nm: 780.0,
  na: 0.46,
  phase_deg: 180.0,
  gauss_weight: 0.50,
  radius_nm: 250.0,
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

const clip = (value, low, high) => Math.max(low, Math.min(high, value));

function linspace(start, end, n) {
  return Float64Array.from({ length: n }, (_, i) => start + ((end - start) * i) / (n - 1));
}

function dot(a, b) {
  let sum = 0;
  for (let i = 0; i < a.length; i++) sum += a[i] * b[i];
  return sum;
}

/** Linear interpolation of y(x), x ascending, at a point between its ends. */
function interpolate(at, x, y) {
  let i = 1;
  while (i < x.length - 1 && x[i] < at) i++;
  return y[i - 1] + ((y[i] - y[i - 1]) * (at - x[i - 1])) / (x[i] - x[i - 1]);
}

/** Largest slope of values given at equal steps: central differences, one-sided at the ends. */
function largestSlope(values, step) {
  const n = values.length;
  let best = Math.max(values[1] - values[0], values[n - 1] - values[n - 2]) / step;
  for (let i = 1; i < n - 1; i++) best = Math.max(best, (values[i + 1] - values[i - 1]) / (2 * step));
  return best;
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

const legendreRules = new Map();

/** Gauss-Legendre points (ascending) and weights on [-1, 1], by Newton's method. */
function gaussLegendre(n) {
  if (!legendreRules.has(n)) {
    const x = new Float64Array(n), weight = new Float64Array(n);
    for (let i = 0; i < n; i++) {
      let t = -Math.cos((Math.PI * (i + 0.75)) / (n + 0.5)), slope = 1;
      for (let step = 0; step < 20; step++) {
        let before = 1, legendre = t;
        for (let k = 2; k <= n; k++) {
          [before, legendre] = [legendre, ((2 * k - 1) * t * legendre - (k - 1) * before) / k];
        }
        slope = (n * (t * legendre - before)) / (t * t - 1);
        t -= legendre / slope;
        if (Math.abs(legendre / slope) < 1e-16) break;
      }
      x[i] = t;
      weight[i] = 2 / ((1 - t * t) * slope * slope);
    }
    legendreRules.set(n, { x, weight });
  }
  return legendreRules.get(n);
}

/**
 * Where a sphere of radius R samples the light: layers at the heights h, each with the same number of
 * points (a, b) across the beam (b2 = b²). `_unit_ball_rule` and `_nodes` in Python explain the choice.
 */
function sphereNodes(R, w0) {
  const size = R / w0 - 1e-9;
  const nHeight = 4 + Math.ceil(3 * size), nRadius = 1 + Math.ceil(2.5 * size), nAngle = 3 + Math.ceil(3 * size);
  const heights = gaussLegendre(nHeight), radii = gaussLegendre(nRadius);
  const n = nHeight * nRadius * nAngle;
  const nodes = { h: heights.x.map(h => R * h), perLayer: nRadius * nAngle, a: new Float64Array(n), b2: new Float64Array(n), weight: new Float64Array(n) };
  let at = 0;
  for (let i = 0; i < nHeight; i++) {
    const across = 1 - heights.x[i] * heights.x[i];
    for (let j = 0; j < nRadius; j++) {
      const radius = R * Math.sqrt((across * (1 + radii.x[j])) / 2);
      for (let k = 0; k < nAngle; k++, at++) {
        const angle = ((k + 0.5) * Math.PI) / nAngle;
        nodes.a[at] = radius * Math.cos(angle);
        nodes.b2[at] = (radius * Math.sin(angle)) ** 2;
        nodes.weight[at] = ((0.75 * heights.weight[i] * radii.weight[j]) / 2 / nAngle) * across;
      }
    }
  }
  return nodes;
}

/**
 * Evaluates the normalized bottle-beam intensity I(rho, z) / I0 at a single point.
 */
export function bottleIntensityNorm(rho, z, w0, zR, theta, wg, wlg) {
  const zeta = z / zR;
  const u = 1.0 / (1.0 + zeta * zeta);
  const xi2 = ((rho * rho) / (w0 * w0)) * u;
  const termLg = 1.0 - 2.0 * xi2;
  // cos(theta - 2 psi) with the Gouy phase psi = arctan(zeta)
  const cosPhase = Math.cos(theta) * (2.0 * u - 1.0) + 2.0 * Math.sin(theta) * zeta * u;
  const interf = wg * wg + wlg * wlg * termLg * termLg + 2.0 * wg * wlg * termLg * cosPhase;
  return u * Math.exp(-2.0 * xi2) * Math.max(0.0, interf);
}

/** The light averaged over a sphere of radius R in the bottle beam, in units of I0, and its derivatives. */
function averagedLight(w0, zR, theta, g, R) {
  const { h, perLayer, a, b2, weight } = sphereNodes(R, w0);
  const cosTheta = Math.cos(theta), sinTheta = Math.sin(theta), mix = 2 * Math.sqrt(g * (1 - g));

  function mean(rho, z) {
    let sum = 0;
    for (let i = 0, at = 0; i < h.length; i++) {
      const zeta = (z + h[i]) / zR, u = 1 / (1 + zeta * zeta), q = u / (w0 * w0);
      const interference = mix * (cosTheta * (2 * u - 1) + 2 * sinTheta * zeta * u);
      let layer = 0;
      for (const end = at + perLayer; at < end; at++) {
        const x = rho + a[at], xi = (x * x + b2[at]) * q, A = 1 - 2 * xi;
        layer += weight[at] * Math.exp(-2 * xi) * Math.max(0, g + (1 - g) * A * A + interference * A);
      }
      sum += u * layer;
    }
    return sum;
  }

  /**
   * The derivatives ∂^(n+m)(I/I0)/∂s^n∂z^m at one point as a function of s = rho² and z, for each [n, m] of
   * `orders`, m = 0, 1 or 2. `_intensity_derivatives` in Python explains the formula.
   */
  function pointDerivatives(s, z, orders) {
    const zeta = z / zR, u = 1 / (1 + zeta * zeta), q = u / (w0 * w0), xi = q * s, A = 1 - 2 * xi;
    const cos2psi = 2 * u - 1, sin2psi = 2 * zeta * u;
    const C = mix * (cosTheta * cos2psi + sinTheta * sin2psi), S = mix * (sinTheta * cos2psi - cosTheta * sin2psi);
    const M = g + (1 - g) * A * A + C * A, dM = -4 * (1 - g) * A - 2 * C, ddM = 8 * (1 - g);
    const decay = Math.exp(-2 * xi);
    const G = j => (-2) ** j * decay * (M - (j / 2) * dM + ((j * (j - 1)) / 8) * ddM);
    const H = j => (-2) ** j * decay * (A + j);
    const u1 = -2 * zeta * u, u2 = 8 * (zeta * u) ** 2 - 2 * u;
    const C1 = 2 * u * S, C2 = 2 * u * (u1 * S - 2 * u * C);
    return orders.map(([n, m]) => {
      let value = G(n);
      if (m > 0) {
        const slope = G(n + 1) * u1 * xi + H(n) * C1;
        value = m === 1
          ? (n + 1) * u1 * value + slope
          : (n + 1) * (n * u1 * u1 + u2) * value + 2 * (n + 1) * u1 * slope
            + G(n + 2) * (u1 * xi) ** 2 + 2 * H(n + 1) * u1 * xi * C1 + G(n + 1) * u2 * xi + H(n) * C2;
      }
      return (q ** n * u * value) / zR ** m;
    });
  }

  /** Averages over the sphere at (rho, z) of the terms that `combine(x, derivatives)` makes of each point. */
  function average(rho, z, orders, combine) {
    let sums = null;
    for (let i = 0, at = 0; i < h.length; i++) {
      for (const end = at + perLayer; at < end; at++) {
        const x = rho + a[at];
        const terms = combine(x, pointDerivatives(x * x + b2[at], z + h[i], orders));
        sums = sums || terms.map(() => 0);
        for (let k = 0; k < terms.length; k++) sums[k] += weight[at] * terms[k];
      }
    }
    return sums;
  }

  /** Gradient and Hessian of the averaged light: [∂rho, ∂z, ∂rho², ∂rho∂z, ∂z²]. */
  const derivatives = (rho, z) => average(rho, z, [[1, 0], [2, 0], [0, 1], [1, 1], [0, 2]],
    (x, [Is, Iss, Iz, Isz, Izz]) => [2 * x * Is, Iz, 2 * Is + 4 * x * x * Iss, 2 * x * Isz, Izz]);

  /** ∂⁴/∂rho⁴ and ∂⁴/∂rho²∂z² of the averaged light on the axis at height z. */
  const axisFourth = z => average(0, z, [[2, 0], [3, 0], [4, 0], [1, 2], [2, 2]],
    (x, [Iss, Isss, Issss, Iszz, Isszz]) => [12 * Iss + 48 * x * x * Isss + 16 * x ** 4 * Issss, 2 * Iszz + 4 * x * x * Isszz]);

  return { w0, zR, mean, derivatives, axisFourth };
}

/**
 * The lowest energy with which each point of a cylindrical grid (nR rows in rho, nZ columns in z) can be left
 * for good through the outer faces, diagonal steps included: `_escape_energy` in Python.
 */
function escapeEnergy(V, nR, nZ) {
  const escape = new Float64Array(V.length);
  escape.fill(Infinity);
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
  const seed = (idx) => {
    escape[idx] = V[idx];
    push(V[idx], idx);
  };
  for (let iz = 0; iz < nZ; iz++) seed((nR - 1) * nZ + iz);
  for (let ir = 0; ir < nR - 1; ir++) {
    seed(ir * nZ);
    seed((ir + 1) * nZ - 1);
  }
  while (hCost.length > 0) {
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
    if (cost > escape[idx]) continue;
    const ir = Math.floor(idx / nZ), iz = idx % nZ;
    for (let nr = Math.max(0, ir - 1); nr <= Math.min(nR - 1, ir + 1); nr++) {
      for (let nz = Math.max(0, iz - 1); nz <= Math.min(nZ - 1, iz + 1); nz++) {
        const next = nr * nZ + nz;
        if (next === idx) continue;
        const saddle = Math.max(cost, V[next]);
        if (saddle < escape[next]) {
          escape[next] = saddle;
          push(saddle, next);
        }
      }
    }
  }
  return escape;
}

/** The part of the mask (nR rows, nZ columns) that hangs together with the point `start`, diagonals included. */
function connected(mask, nR, nZ, start) {
  const part = new Uint8Array(mask.length), queue = [start];
  part[start] = 1;
  while (queue.length > 0) {
    const at = queue.pop(), ir = Math.floor(at / nZ), iz = at % nZ;
    for (let nr = Math.max(0, ir - 1); nr <= Math.min(nR - 1, ir + 1); nr++) {
      for (let nz = Math.max(0, iz - 1); nz <= Math.min(nZ - 1, iz + 1); nz++) {
        const next = nr * nZ + nz;
        if (mask[next] && !part[next]) { part[next] = 1; queue.push(next); }
      }
    }
  }
  return part;
}

const GRID_ROWS = 41, GRID_COLUMNS = 81;

/**
 * The deepest dark pocket of the averaged light, or null. The grid runs in rho/w(z) and in the Gouy phase:
 * there an open dark cone (pure LG mode) follows a line of the grid. A barrier that is a product of the grid
 * shrinks with its step, and is not accepted; nor is a pocket without a minimum in it.
 */
function deepestPocket(light) {
  const { w0, zR, mean } = light;
  const rho = new Float64Array(GRID_ROWS * GRID_COLUMNS), z = new Float64Array(GRID_COLUMNS), map = new Float64Array(rho.length);
  const coarse = [];
  for (let ir = 0; ir < GRID_ROWS; ir++) {
    for (let iz = 0; iz < GRID_COLUMNS; iz++) {
      const at = ir * GRID_COLUMNS + iz, psi = ((2 * iz - 80) * Math.PI) / 180;
      z[iz] = zR * Math.tan(psi);
      rho[at] = ((ir / (12 * Math.SQRT2)) * w0) / Math.cos(psi);
      map[at] = mean(rho[at], z[iz]);
      if (ir % 2 === 0 && iz % 2 === 0) coarse.push(map[at]);
    }
  }
  const escape = escapeEnergy(map, GRID_ROWS, GRID_COLUMNS);
  const deepest = escape.reduce((best, e, i) => Math.max(best, e - map[i]), 0);
  const coarseEscape = escapeEnergy(coarse, (GRID_ROWS + 1) / 2, (GRID_COLUMNS + 1) / 2);
  const coarseDeepest = coarseEscape.reduce((best, e, i) => Math.max(best, e - coarse[i]), 0);
  if (deepest <= 0 || deepest < 0.5 * coarseDeepest) return null;
  const index = escape.findIndex((e, i) => e - map[i] > deepest * (1 - 1e-9));        // the first of equals
  const minimum = polishMinimum(light, rho[index], z[index % GRID_COLUMNS]);
  if (!minimum) return null;
  const [rhoEq, zEq] = minimum, gridEscape = escape[index], pass = map.indexOf(gridEscape);
  const passLight = polishPass(light, rho[pass], z[pass % GRID_COLUMNS]);
  return {
    rho: rhoEq, z: zEq, lowest: mean(rhoEq, zEq), escape: passLight === null ? gridEscape : passLight, gridEscape,
    gridRho: rho, gridZ: z, gridLight: map, index,
  };
}

/**
 * The minimum of the averaged light next to a grid point, by Newton's method. null if there is none: then the
 * pocket was an open valley that only the points of the grid close.
 */
function polishMinimum(light, rho, z) {
  const { w0, zR } = light;
  let stepRho = 0, stepZ = 0;
  for (let step = 0; step < 16; step++) {
    const [Ir, Iz, Irr, Irz, Izz] = light.derivatives(rho, z);
    if (rho === 0) {
      if (Izz <= 0) return null;
      stepRho = 0;
      stepZ = Iz / Izz;
      if (Irr < -1e-8 / (w0 * w0) && Math.abs(stepZ) < 1e-10 * zR) {
        // the axis is a ridge, the minimum a ring closer to it than the next line of the grid
        rho = Math.sqrt((-6 * Irr) / light.axisFourth(z)[0]);
        continue;
      }
    } else {
      const det = Irr * Izz - Irz * Irz;
      if (Irr <= 0 || det <= 0) return null;
      stepRho = (Izz * Ir - Irz * Iz) / det;
      stepZ = (Irr * Iz - Irz * Ir) / det;
    }
    rho -= clip(stepRho, -w0 / 12, w0 / 12);
    z -= clip(stepZ, -zR / 20, zR / 20);
  }
  return Math.abs(stepRho) < 1e-6 * w0 && Math.abs(stepZ) < 1e-6 * zR ? [rho, z + 0] : null;
}

/**
 * The averaged light at the saddle next to a grid point, by Newton's method. null if there is none within three
 * steps of the search grid: the pass out of an open bottle can be a mere edge of that grid.
 */
function polishPass(light, rho, z) {
  const { w0, zR } = light;
  const place = () => {                                                                // in steps of the search grid
    const psi = Math.atan(z / zR);
    return [(12 * Math.SQRT2 * rho * Math.cos(psi)) / w0, (psi * 90) / Math.PI];
  };
  const start = place();
  let stepRho = 0, stepZ = 0;
  for (let step = 0; step < 24; step++) {
    const [Ir, Iz, Irr, Irz, Izz] = light.derivatives(rho, z);
    const det = rho === 0 ? Irr * Izz : Irr * Izz - Irz * Irz;
    if (det >= 0) return null;
    stepRho = rho === 0 ? 0 : (Izz * Ir - Irz * Iz) / det;
    stepZ = rho === 0 ? Iz / Izz : (Irr * Iz - Irz * Ir) / det;
    rho -= clip(stepRho, -w0 / 12, w0 / 12);
    z -= clip(stepZ, -zR / 20, zR / 20);
  }
  const end = place(), moved = Math.max(Math.abs(end[0] - start[0]), Math.abs(end[1] - start[1]));
  const converged = Math.abs(stepRho) < 1e-6 * w0 && Math.abs(stepZ) < 1e-6 * zR && moved < 3;
  return converged ? light.mean(rho, z) : null;
}

/**
 * The first maximum of values given at equal steps along a line, refined with a parabola: its place as a
 * fraction of the line, and its height. { fraction: 0 } if the values fall at once.
 */
function firstWall(values) {
  const last = values.length - 1;
  let i = 0;
  while (i < last && values[i + 1] >= values[i]) i++;
  if (i === 0 || i === last) return { fraction: i / last, height: values[i] };
  const before = values[i - 1], top = values[i], after = values[i + 1];
  const shift = (0.5 * (before - after)) / (before - 2 * top + after);
  return { fraction: (i + shift) / last, height: top - 0.25 * (before - after) * shift };
}

/** The walls on the two lines through the minimum: outwards at its height, above it and below it. */
function cutWalls(light, pocket) {
  const { w0, zR, mean } = light, steps = linspace(0, 1, 121);
  const width = 2.4 * w0 * Math.sqrt(1 + (pocket.z / zR) ** 2);
  const outwards = firstWall(steps.map(t => mean(pocket.rho + width * t, pocket.z)));
  const psi = Math.atan(pocket.z / zR);
  const along = (end) => {
    const height = t => zR * Math.tan(psi + (end - psi) * t);
    const wall = firstWall(steps.map(t => mean(pocket.rho, height(t))));
    return { at: height(wall.fraction), height: wall.height };
  };
  return {
    out: { at: pocket.rho + width * outwards.fraction, height: outwards.height },
    up: along(0.48 * Math.PI),
    down: along(-0.48 * Math.PI),
  };
}

/** n Gauss-Legendre points and weights on [start, end] in t, centre + width·sinh t: dense near the centre. */
function packedPoints(centre, start, end, width, n) {
  const rule = gaussLegendre(n);
  const t0 = Math.asinh((start - centre) / width), t1 = Math.asinh((end - centre) / width);
  const t = rule.x.map(x => (t0 + t1) / 2 + ((t1 - t0) / 2) * x);
  return { x: t.map(v => centre + width * Math.sinh(v)), weight: t.map((v, i) => ((rule.weight[i] * (t1 - t0)) / 2) * width * Math.cosh(v)) };
}

/**
 * The Boltzmann distribution in the pocket below its escape energy, over the volume 2πρ dρ dz:
 * `_thermal_averages` in Python. `scale` is the potential scale over k_BT.
 */
function thermalAverages(light, pocket, scale) {
  const escape = scale * (pocket.gridEscape - pocket.lowest), reach = Math.min(escape, 40);
  // the box of the grid cells that thermal motion can reach, with their neighbours
  const cells = connected(pocket.gridLight.map(v => (scale * (v - pocket.lowest) < reach ? 1 : 0)), GRID_ROWS, GRID_COLUMNS, pocket.index);
  let row0 = GRID_ROWS, row1 = 0, column0 = GRID_COLUMNS, column1 = 0;
  cells.forEach((inside, at) => {
    if (!inside) return;
    const ir = Math.floor(at / GRID_COLUMNS), iz = at % GRID_COLUMNS;
    row0 = Math.min(row0, ir); row1 = Math.max(row1, ir);
    column0 = Math.min(column0, iz); column1 = Math.max(column1, iz);
  });
  column0 = Math.max(column0 - 1, 0); column1 = Math.min(column1 + 1, GRID_COLUMNS - 1);
  let rhoMin = Infinity, rhoMax = 0;
  for (let iz = column0; iz <= column1; iz++) {
    rhoMin = Math.min(rhoMin, pocket.gridRho[Math.max(row0 - 1, 0) * GRID_COLUMNS + iz]);
    rhoMax = Math.max(rhoMax, pocket.gridRho[(row1 + 1) * GRID_COLUMNS + iz]);
  }

  // thermal widths: V = 1 k_BT on the axes, with the quartic term where the harmonic one is small
  const [, , Irr, , Izz] = light.derivatives(pocket.rho, pocket.z);
  const Irrrr = pocket.rho === 0 ? Math.max(0, light.axisFourth(pocket.z)[0]) : 0;
  const widthRho = Math.sqrt(2 / scale / (Irr / 2 + Math.sqrt((Irr * Irr) / 4 + Irrrr / 6 / scale)));
  const widthZ = Math.sqrt(2 / scale / Izz);
  const rho = packedPoints(pocket.rho, rhoMin, rhoMax, widthRho, 40);
  const z = packedPoints(pocket.z, pocket.gridZ[column0], pocket.gridZ[column1], widthZ, 48);

  const nR = rho.x.length, nZ = z.x.length, V = new Float64Array(nR * nZ);
  let lowest = 0;
  for (let i = 0; i < V.length; i++) {
    V[i] = scale * (light.mean(rho.x[Math.floor(i / nZ)], z.x[i % nZ]) - pocket.lowest);
    if (V[i] < V[lowest]) lowest = i;
  }
  const inside = connected(V.map(v => (v < escape ? 1 : 0)), nR, nZ, lowest);
  const densityRho = new Float64Array(nR), densityZ = new Float64Array(nZ);       // ∫e^{-V}dz and ∫e^{-V}ρdρ
  for (let i = 0; i < V.length; i++) {
    if (!inside[i]) continue;
    const ir = Math.floor(i / nZ), iz = i % nZ, density = Math.exp(-Math.max(V[i], 0));
    densityRho[ir] += density * z.weight[iz];
    densityZ[iz] += density * rho.x[ir] * rho.weight[ir];
  }
  const total = dot(densityZ, z.weight);
  const averageRho = f => rho.x.reduce((sum, r, i) => sum + f(r) * r * rho.weight[i] * densityRho[i], 0) / total;
  const averageZ = f => z.x.reduce((sum, h, i) => sum + f(h) * z.weight[i] * densityZ[i], 0) / total;
  const zMean = averageZ(h => h);
  return {
    x2: averageRho(r => r * r) / 2,
    x4: (3 * averageRho(r => r ** 4)) / 8,
    zVariance: averageZ(h => (h - zMean) ** 2),
    rho: rho.x, densityRho, z: z.x, densityZ: densityZ.map(p => p / total),
  };
}

/**
 * P(x) = ∫n(√(x² + y²))dy, normalised, of a density n given at the points rho: `_project_onto_x` in Python.
 */
function projectOntoX(x, rho, n) {
  const s = [0, ...rho.map(r => r * r)], density = [n[0], ...n];
  let norm = 0;
  for (let i = 1; i < s.length; i++) norm += 0.5 * (density[i] + density[i - 1]) * (s[i] - s[i - 1]);
  return Array.from(x, (at) => {
    let sum = 0;
    for (let i = 1; i < s.length; i++) {
      const slope = (density[i] - density[i - 1]) / (s[i] - s[i - 1]);
      const r0 = Math.sqrt(Math.max(s[i - 1] - at * at, 0)), r1 = Math.sqrt(Math.max(s[i] - at * at, 0));
      sum += 2 * ((density[i - 1] + slope * (at * at - s[i - 1])) * (r1 - r0) + (slope * (r1 ** 3 - r0 ** 3)) / 3);
    }
    return sum / (Math.PI * norm);
  });
}

/** Cross-section for radiation pressure of a transparent sphere in the Rayleigh-Gans approximation [m²]. */
function radiationPressureCrossSection(R, alpha, k) {
  const { x: cosine, weight } = gaussLegendre(64);
  const pattern = cosine.map((c) => {
    const x = 2 * k * R * Math.sqrt((1 - c) / 2);
    const form = x > 1e-2 ? (3 * (Math.sin(x) - x * Math.cos(x))) / x ** 3 : 1 - (x * x) / 10;
    return ((1 - c) * (1 + c * c) * form * form) / 2;
  });
  return 2 * Math.PI * k ** 4 * R ** 6 * alpha * alpha * dot(weight, pattern);
}

// The pockets of the last beams. Power, indices of equal zR, viscosity and temperature do not change the
// averaged light, so that a slider or a parameter map asks for the same pocket many times.
const pockets = new Map();

function rememberedPocket(w0, zR, theta, g, R) {
  const key = [w0, zR, theta, g, R].join();
  if (!pockets.has(key)) {
    if (pockets.size >= 48) pockets.delete(pockets.keys().next().value);
    const light = averagedLight(w0, zR, theta, g, R);
    const pocket = deepestPocket(light);
    pockets.set(key, { light, pocket, walls: pocket && cutWalls(light, pocket) });
  }
  return pockets.get(key);
}

/** Whether there is a pocket with a wall of more than a thousandth of I0; with a lower one the light is as good as open */
const isClosed = (pocket) => Boolean(pocket) && pocket.escape - pocket.lowest > 1e-3;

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

  const V_scale = -(2.0 * Math.PI * n_medium * R * R * R / C_LIGHT) * alpha * I0;
  const scale = V_scale / kBT;

  const wg = Math.sqrt(gauss_weight);
  const wlg = Math.sqrt(1.0 - gauss_weight);

  // The trap: the deepest pocket that the averaged light encloses, its barriers, and the cuts through it
  const beam = rememberedPocket(w0, zR, theta, gauss_weight, R), light = beam.light;
  const pocket = V_scale > 0.0 && beam.pocket && scale * (beam.pocket.escape - beam.pocket.lowest) >= 0.1 ? beam.pocket : null;
  const rhoEq = pocket ? pocket.rho : 0.0, zEq = pocket ? pocket.z : 0.0;
  const lowest = pocket ? pocket.lowest : light.mean(0.0, 0.0);
  const noWall = { at: 0.0, height: lowest };
  const walls = pocket ? beam.walls : { out: noWall, up: noWall, down: noWall };
  const lowerWall = walls.up.height <= walls.down.height ? walls.up : walls.down;
  const trap_depth_kT = pocket ? scale * (pocket.escape - pocket.lowest) : 0.0;
  const trapped = trap_depth_kT >= 3.0;

  const x_max = Math.max(1.85 * w0, 1.2 * walls.out.at);
  const z_max = Math.max(1.85 * zR, 1.2 * Math.abs(walls.up.at), 1.2 * Math.abs(walls.down.at));
  const x_m = Array.from(linspace(-x_max, x_max, num_grid));
  const z_m = Array.from(linspace(-z_max, z_max, num_grid));
  const V_x_kT = x_m.map(x => scale * (light.mean(Math.abs(x), zEq) - lowest));
  const V_z_kT = z_m.map(z => scale * (light.mean(rhoEq, z) - lowest));

  const gamma0 = 6.0 * Math.PI * eta * R;
  const D_th = kBT / gamma0;

  let pdf_x_um = new Array(num_grid).fill(0.0);
  let pdf_x_gauss_um = new Array(num_grid).fill(0.0);
  let pdf_z_um = new Array(num_grid).fill(0.0);
  let x_rms = w0, z_rms = zR, kurtosis_x = 0.0, k_eff_x = 0.0, fc_x_Hz = 0.0, fc_z_Hz = 0.0;
  let kx = null, kz = null, krz = null, kr = null, push = null, pushRatio = null;
  if (trapped) {
    // The distribution of the coordinates that a detector sees, and the harmonic trap of equal variance
    const thermal = thermalAverages(light, pocket, scale);
    x_rms = Math.sqrt(thermal.x2);
    z_rms = Math.sqrt(thermal.zVariance);
    kurtosis_x = thermal.x4 / (thermal.x2 * thermal.x2) - 3.0;
    k_eff_x = kBT / thermal.x2;
    fc_x_Hz = k_eff_x / (2.0 * Math.PI * gamma0);
    fc_z_Hz = kBT / thermal.zVariance / (2.0 * Math.PI * gamma0);
    pdf_x_um = projectOntoX(x_m, thermal.rho, thermal.densityRho).map(p => p * 1e-6);
    pdf_x_gauss_um = x_m.map(x => (Math.exp(-0.5 * (x / x_rms) ** 2) / (Math.sqrt(2.0 * Math.PI) * x_rms)) * 1e-6);
    // p(z) e^{V(z)} varies slowly between the points, p(z) itself may be narrower than the plotted grid
    const smooth = thermal.densityZ.map((p, i) => p * Math.exp(Math.min(scale * (light.mean(rhoEq, thermal.z[i]) - lowest), 700.0)));
    pdf_z_um = z_m.map((z, i) => (z < thermal.z[0] || z > thermal.z[thermal.z.length - 1]
      ? 0.0
      : interpolate(z, thermal.z, smooth) * Math.exp(-Math.max(V_z_kT[i], 0.0)) * 1e-6));

    // The expansion (kx/2) ρ² + (kz/2) z² - krz ρ²z² + (kr/4) ρ⁴ about a trap on the axis
    if (rhoEq === 0.0) {
      const [, , Irr, , Izz] = light.derivatives(0.0, zEq);
      const [Irrrr, Irrzz] = light.axisFourth(zEq);
      kx = V_scale * Irr;
      kz = V_scale * Izz;
      krz = (-V_scale / 4.0) * Irrzz;
      kr = (V_scale / 6.0) * Irrrr;
    }

    // Radiation pressure is not in the potential: its estimate over the largest force that pulls the sphere back
    push = (n_medium * radiationPressureCrossSection(R, alpha, (2.0 * Math.PI * n_medium) / lam) * I0 * lowest) / C_LIGHT;
    const line = linspace(zEq, walls.up.at, 61);
    pushRatio = push / largestSlope(line.map(z => V_scale * light.mean(rhoEq, z)), (walls.up.at - zEq) / 60);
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

  let status = 'DARK CORE OPEN (MODES UNBALANCED)';
  if (trapped) status = 'TRAPPED IN DARK FOCUS';
  else if (m >= 1.0) status = 'UNSTABLE (n_p >= n_m, ATTRACTIVE)';
  else if (gauss_weight < 0.08) status = 'TRAP LOST (PURE LG BRIGHT CORE)';
  else if (pocket || isClosed(beam.pocket)) status = 'WEAK BARRIER (< 3 kBT)';
  // the light would enclose a small sphere
  else if (isClosed(rememberedPocket(w0, zR, theta, gauss_weight, 0).pocket)) status = 'NO WALL (SPHERE TOO LARGE FOR THE BOTTLE)';
  else if (Math.cos(theta) > -Math.SQRT1_2) status = 'DARK CORE OPEN (PHASE DETUNED)';    // more than 45° away from π

  return {
    engine: 'js-60fps',
    f_Hz,
    Sxx,
    Szz,
    Sbg,
    x_um: x_m.map(x => x * 1e6),
    z_um: z_m.map(z => z * 1e6),
    I_x_norm: x_m.map(x => bottleIntensityNorm(Math.abs(x), zEq, w0, zR, theta, wg, wlg)),
    I_z_norm: z_m.map(z => bottleIntensityNorm(rhoEq, z, w0, zR, theta, wg, wlg)),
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
      dark_core_ratio: bottleIntensityNorm(rhoEq, zEq, w0, zR, theta, wg, wlg),
      mean_intensity_ratio: lowest,
      rho_eq_um: rhoEq * 1e6,
      z_eq_um: zEq * 1e6,
      barrier_2d_kT: trap_depth_kT,
      barrier_rho_kT: scale * (walls.out.height - lowest),
      barrier_z_kT: scale * (lowerWall.height - lowest),
      trap_depth_kT,
      fc_x_Hz,
      fc_z_Hz,
      x_rms_nm: x_rms * 1e9,
      z_rms_nm: z_rms * 1e9,
      kurtosis_x,
      kx_N_m: kx,
      kz_N_m: kz,
      krz_N_m3: krz,
      kr_N_m3: kr,
      k_eff_x_N_m: k_eff_x,
      gamma_Ns_m: gamma0,
      D_um2_s: D_th * 1e12,
      rho_bar_um: walls.out.at * 1e6,
      z_bar_um: Math.abs(lowerWall.at - zEq) * 1e6,
      scattering_force_N: push,
      scattering_ratio: pushRatio,
    },
  };
}
