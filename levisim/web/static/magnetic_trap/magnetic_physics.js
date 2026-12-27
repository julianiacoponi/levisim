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
// Pyrolytic graphite has a susceptibility and a conductivity for each axis, with the c axis (normal to its layers) along z.
export const DIAMAGNETIC_MATERIALS = {
  graphite: { name: 'Pyrolytic Graphite', rho: 2200.0, chi_m: [-8.5e-5, -8.5e-5, -4.5e-4], sigma: [2.0e5, 2.0e5, 200.0] },
  bismuth:  { name: 'Bismuth',            rho: 9747.0, chi_m: -1.70e-4, sigma: 8.7e5 },
  diamond:  { name: 'Diamond',            rho: 3515.0, chi_m: -2.2e-5, sigma: 0.0 },
  silica:   { name: 'Fused Silica',       rho: 2201.0, chi_m: -1.128e-5, sigma: 0.0 },
};

/**
 * Conductivity [S/m] of the eddy currents that a change of the field along x, y and z drives in a sphere. They flow around
 * that axis, through the two other directions in turn: 2σ_bσ_c/(σ_b + σ_c), as in levisim's EddyCurrentDamping.
 */
function circularConductivity(sigma) {
  const s = Array.isArray(sigma) ? sigma : [sigma, sigma, sigma];
  return s.map((_, i) => {
    const b = s[(i + 1) % 3], c = s[(i + 2) % 3];
    return b + c > 0 ? (2.0 * b * c) / (b + c) : 0.0;
  });
}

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

/** 1, x, x², … x⁶: the energy goes with the square of the field of an octupole */
function powers(x) {
  const out = [1.0];
  for (let n = 1; n <= 6; n++) out.push(out[n - 1] * x);
  return out;
}

/** c₀ + c₁ y + c₂ y² + … by Horner's rule */
function horner(coefficients, y) {
  let value = 0.0;
  for (let j = coefficients.length - 1; j >= 0; j--) value = value * y + coefficients[j];
  return value;
}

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

  /** The coefficients of 1, y, y², … that are left on the vertical line through (x, z) */
  along(x, z) {
    if (!this.exponents) {
      this.exponents = Int32Array.from([...this.terms.keys()].flatMap(key => key.split(',').map(Number)));
      this.coefficients = Float64Array.from(this.terms.values());
    }
    const { exponents, coefficients } = this;
    const xs = powers(x), zs = powers(z);
    const line = [0, 0, 0, 0, 0, 0, 0];
    for (let n = 0; n < coefficients.length; n++) {
      line[exponents[3 * n + 1]] += coefficients[n] * xs[exponents[3 * n]] * zs[exponents[3 * n + 2]];
    }
    return line;
  }

  at(x, y, z) { return horner(this.along(x, z), y); }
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

/** Eigenvalues, in ascending order, and eigenvectors of a symmetric 3x3 matrix, by Jacobi rotations. */
function eigen3(H) {
  const A = H.map(row => [...row]);
  const V = [[1, 0, 0], [0, 1, 0], [0, 0, 1]];
  for (let sweep = 0; sweep < 10; sweep++) {
    for (const [p, q] of [[0, 1], [0, 2], [1, 2]]) {
      if (A[p][q] === 0) continue;
      const theta = (A[q][q] - A[p][p]) / (2.0 * A[p][q]);
      const t = (theta >= 0 ? 1 : -1) / (Math.abs(theta) + Math.hypot(1.0, theta));
      const c = 1.0 / Math.hypot(1.0, t), s = t * c;
      for (let k = 0; k < 3; k++) [A[k][p], A[k][q]] = [c * A[k][p] - s * A[k][q], s * A[k][p] + c * A[k][q]];
      for (let k = 0; k < 3; k++) [A[p][k], A[q][k]] = [c * A[p][k] - s * A[q][k], s * A[p][k] + c * A[q][k]];
      for (let k = 0; k < 3; k++) [V[p][k], V[q][k]] = [c * V[p][k] - s * V[q][k], s * V[p][k] + c * V[q][k]];
    }
  }
  const order = [0, 1, 2].sort((i, j) => A[i][i] - A[j][j]);
  return { values: order.map(k => A[k][k]), vectors: order.map(k => V[k]) };
}

const dot = (a, b) => a[0] * b[0] + a[1] * b[1] + a[2] * b[2];
const shifted = (u, d, scale = 1.0) => [u[0] + scale * d[0], u[1] + scale * d[1], u[2] + scale * d[2]];
const distance = (a, b) => Math.hypot(a[0] - b[0], a[1] - b[1], a[2] - b[2]);
const nearest = (axis, x) => axis.reduce((best, value, i) => (Math.abs(value - x) < Math.abs(axis[best] - x) ? i : best), 0);

/**
 * The lowest energy [J], above that of the equilibrium (0, uy, 0), that the particle needs to leave the cube
 * |u_x|, |u_y|, |u_z| ≤ 1 (u = r / r0) between the pole pieces: the search of levisim's find_escape_saddle.
 *
 * 1. A grid of n nodes per axis, one of them at the equilibrium, is flooded from there: the level at which the water
 *    reaches a face, and the highest node on its way, which is near the lowest pass.
 * 2. The cheapest way out can end on a face where the energy still rises, often through a valley that is narrower than
 *    the grid. So the energy is minimised on the faces, and the lowest point counts from which a way that only goes
 *    downhill leads back.
 * 3. Or it leads over a saddle point. Steps up along the softest direction and down along the others find it from the
 *    node of the flood. A trap that is about to open has its pass closer to the equilibrium than the next node, so that
 *    the first crests on the lines through the equilibrium are starting points as well.
 *
 * The lowest of these is the barrier. If there is none, a finer grid is tried, and its level taken at last.
 */
function escapeBarrier(field, uy, weight, dGap, n = 41, previous = Infinity) {
  const home = [0.0, uy, 0.0];
  const uEq = field.Umag.at(...home) + weight * dGap * uy;
  const energy = (u) => field.Umag.at(...u) + weight * dGap * u[1] - uEq;
  const force = (u) => field.grad.map((slope, j) => -slope.at(...u) - (j === 1 ? weight * dGap : 0.0));
  const stiffness = (u) => field.hessFull.map(row => row.map(k => k.at(...u)));

  // the grid: U is even in x and in z, so that the quarter x, z ≥ 0 will do; `below` steps lead from the lower pole piece
  // to the equilibrium, the others from there to the upper one
  const half = (n + 1) / 2;
  const below = Math.min(n - 2, Math.max(1, Math.round(0.5 * (n - 1) * (uy + 1.0))));
  const even = Array.from({ length: half }, (_, i) => i / (half - 1));
  const vertical = Array.from({ length: n }, (_, i) => (i <= below
    ? -1.0 + ((uy + 1.0) * i) / below
    : uy + ((1.0 - uy) * (i - below)) / (n - 1 - below)));
  const axes = [even, vertical, even];
  const spacing = Math.max(even[1], vertical[1] - vertical[0], vertical[n - 1] - vertical[n - 2]);
  const at = (ix, iy, iz) => (ix * n + iy) * half + iz;
  const position = (node) => [even[Math.floor(node / (n * half))], vertical[Math.floor(node / half) % n], even[node % half]];
  const U = new Float64Array(half * n * half);
  even.forEach((x, ix) => even.forEach((z, iz) => {
    const line = field.Umag.along(x, z);
    vertical.forEach((y, iy) => { U[at(ix, iy, iz)] = horner(line, y) + weight * dGap * y - uEq; });
  }));

  // 1. the flood: `level[node]` is the height at which the water reaches a node, `top[node]` the highest node on its way
  const { level, top, exit } = flood(U, [half, n, half], at(0, below, 0));
  const limit = 1.1 * level[exit];       // a way between the nodes can miss a wall

  // One step downhill of at most half a grid spacing: (K + μ) d = F, with μ just large enough that the energy falls along
  // all of d. It is Newton's method near a minimum and steepest descent on steep ground. Held coordinates do not move.
  const downhill = (u, held = []) => {
    const F = force(u);
    const K = stiffness(u);
    const size = Math.abs(K[0][0]) + Math.abs(K[1][1]) + Math.abs(K[2][2]);
    for (const j of held) {
      F[j] = 0.0;
      for (let k = 0; k < 3; k++) K[j][k] = K[k][j] = j === k ? size : 0.0;
    }
    const { values, vectors } = eigen3(K);
    const mu = Math.max(0.0, Math.hypot(...F) / (0.5 * spacing) - values[0]) + 1e-12 * size;
    let d = [0.0, 0.0, 0.0];
    vectors.forEach((v, k) => { d = shifted(d, v, dot(v, F) / (values[k] + mu)); });
    return d;
  };

  // Where a way that only goes downhill leads from `start`, at the height E: 'in' to the equilibrium or to nodes that the
  // water reaches below `basin`, 'out' of the cube, or nowhere if it ends in another hollow.
  const wayDown = (start, E, basin) => {
    let u = start;
    for (let step = 0; step < 1000; step++) {
      u = [Math.abs(u[0]), u[1], Math.abs(u[2])];
      if (distance(u, home) < 1e-6) return 'in';
      const node = at(...axes.map((axis, j) => nearest(axis, u[j])));
      if (level[node] < basin) {
        const line = [1, 2, 3, 4, 5, 6, 7, 8].map(k => energy(shifted(u, shifted(position(node), u, -1.0), k / 8)));
        if (Math.max(...line) <= E) return 'in';
      }
      let d = downhill(u);
      while (energy(shifted(u, d)) > energy(u) && Math.hypot(...d) > 1e-8) d = d.map(x => 0.5 * x);
      if (Math.hypot(...d) <= 1e-8) return 'nowhere';
      u = shifted(u, d);
      if (u.some(x => Math.abs(x) > 1.0)) return 'out';
    }
    return 'nowhere';
  };

  // 2. the lowest point of the faces, below `limit`, that leads home
  const lowestExit = () => {
    const found = [];
    for (const [axis, end] of [[0, half - 1], [1, 0], [1, n - 1], [2, half - 1]]) {
      const [p, q] = [0, 1, 2].filter(j => j !== axis);
      const height = (i, j) => {
        const index = [end, end, end];
        index[p] = i;
        index[q] = j;
        return i in axes[p] && j in axes[q] ? U[at(...index)] : Infinity;
      };
      const starts = [];       // the nodes that are lower than their neighbours on the face
      for (let i = 0; i < axes[p].length; i++) {
        for (let j = 0; j < axes[q].length; j++) {
          if ([-1, 0, 1].every(a => [-1, 0, 1].every(b => height(i, j) <= height(i + a, j + b)))) starts.push([i, j]);
        }
      }
      starts.sort((a, b) => height(...a) - height(...b));
      for (const [i, j] of starts.slice(0, 12)) {
        // from a little beside the node, so that the symmetry of the field cannot hold it on a ridge
        let u = [0.0, 0.0, 0.0];
        u[axis] = axes[axis][end];
        u[p] = Math.min(1.0, axes[p][i] + 0.3 * spacing);
        u[q] = Math.min(1.0, axes[q][j] + 0.2 * spacing);
        for (let step = 0; step < 200; step++) {
          const F = force(u);
          const d = downhill(u, [0, 1, 2].filter(k => k === axis || (Math.abs(u[k]) === 1.0 && F[k] * u[k] > 0)));
          let scale = 1.0;
          let next = u;
          do {
            next = shifted(u, d, scale).map(x => Math.min(1.0, Math.max(-1.0, x)));
            scale *= 0.5;
          } while (energy(next) > energy(u) && scale > 1e-9);
          const moved = distance(next, u);
          if (energy(next) <= energy(u)) u = next;
          if (moved < 1e-10) break;
        }
        found.push([energy(u), u]);
      }
    }
    found.sort((a, b) => a[0] - b[0]);
    // the node at the exit itself, reached over a crest next to it, is not below it
    const best = found.find(([E, u]) => E <= limit && wayDown(u, E, E * (1.0 - 1e-9)) === 'in');
    return best ? best[0] : Infinity;
  };
  let barrier = lowestExit();

  // 3. the saddle point to which the steps lead from `start`, its energy, and its unstable direction
  const saddleFrom = (start) => {
    let u = start;
    for (let iteration = 0; iteration < 50; iteration++) {
      const F = force(u);
      const { values, vectors } = eigen3(stiffness(u));
      const stiffest = Math.max(...values.map(Math.abs));
      const flat = values.map(k => Math.abs(k) < 1e-9 * stiffest);     // no step along a direction without stiffness
      let d = [0.0, 0.0, 0.0];
      vectors.forEach((v, k) => { if (!flat[k]) d = shifted(d, v, ((k === 0 ? -1 : 1) * dot(v, F)) / Math.abs(values[k])); });
      const length = Math.hypot(...d);
      u = shifted(u, d, Math.min(1.0, (2.0 * spacing) / length));
      if (length > 1e-11) continue;
      const isSaddle = u.every(x => Math.abs(x) <= 1.0) && values.filter((k, i) => k < 0 && !flat[i]).length === 1;
      return isSaddle ? { u, E: energy(u), softest: values[0], direction: vectors[0] } : null;
    }
    return null;
  };
  // where the ways down on its two sides lead, for a saddle below the barrier found so far
  const sides = ({ u, E, softest, direction }) => {
    if (E >= barrier) return [];
    const basin = E + 0.5 * softest * spacing ** 2;       // a step of the grid can lead across the pass, but not that far below it
    const away = 0.1 * Math.min(spacing, distance(u, home));
    return [1, -1].map(side => wayDown(shifted(u, direction, side * away), E, basin));
  };
  // the steps start a little beside the node and the crests, where the symmetry of the field could hold them on a ridge
  const highest = position(top[exit]);
  const pass = saddleFrom(shifted(highest, [0.3, 0.2, 0.1], spacing));
  if (pass && distance(pass.u, highest) <= 3.0 * spacing && sides(pass).filter(end => end === 'in').length === 1) {
    barrier = pass.E;
  }
  for (const line of [[1, 0, 0], [0, 1, 0], [0, -1, 0], [0, 0, 1]]) {
    const toFace = 1.0 - line[1] * uy;
    const distances = Array.from({ length: 301 }, (_, i) => toFace * 10 ** (i / 75 - 4));
    const crest = distances.find(s => dot(force(shifted(home, line, s)), line) > 0);        // where the force turns outwards
    const beside = crest && saddleFrom(shifted(shifted(home, line, crest), [0.03, 0.02, 0.01], crest));
    if (beside && sides(beside).sort().join() === 'in,out') barrier = beside.E;
  }

  if (Number.isFinite(barrier)) return barrier;
  if (n > 160 || Math.abs(level[exit] - previous) <= 0.01 * level[exit]) return level[exit];
  return escapeBarrier(field, uy, weight, dGap, 2 * n - 1, level[exit]);
}

/**
 * Floods a grid of heights U with the given shape from the node `source`: the height at which the water reaches each node
 * (Dijkstra's algorithm with the maximum in place of the sum), the highest node on its way there, and the first node of
 * an outer face that it reaches. The first and the third axis begin at a plane of symmetry. The flood stops 10 % above
 * the height at which it reaches a face.
 */
function flood(U, [nx, ny, nz], source) {
  const level = new Float64Array(U.length).fill(Infinity);
  const top = new Int32Array(U.length);
  const done = new Uint8Array(U.length);
  const heights = [], nodes = [];          // a binary heap
  const push = (height, node) => {
    let i = heights.length;
    while (i > 0 && heights[(i - 1) >> 1] > height) {
      heights[i] = heights[(i - 1) >> 1];
      nodes[i] = nodes[(i - 1) >> 1];
      i = (i - 1) >> 1;
    }
    heights[i] = height;
    nodes[i] = node;
  };
  const pop = () => {
    const first = nodes[0];
    const height = heights.pop();
    const node = nodes.pop();
    const size = heights.length;
    for (let i = 0; size > 0;) {
      let child = 2 * i + 1;
      if (child + 1 < size && heights[child + 1] < heights[child]) child++;
      if (child >= size || heights[child] >= height) { heights[i] = height; nodes[i] = node; break; }
      heights[i] = heights[child];
      nodes[i] = nodes[child];
      i = child;
    }
    return first;
  };

  let exit = -1;
  level[source] = U[source];
  top[source] = source;
  push(level[source], source);
  while (heights.length > 0) {
    const node = pop();
    if (done[node]) continue;
    done[node] = 1;
    if (exit >= 0 && level[node] > 1.1 * level[exit]) break;
    const ix = Math.floor(node / (ny * nz)), iy = Math.floor(node / nz) % ny, iz = node % nz;
    if (exit < 0 && (ix === nx - 1 || iy === 0 || iy === ny - 1 || iz === nz - 1)) exit = node;
    const neighbours = [[ix > 0, -ny * nz], [ix < nx - 1, ny * nz], [iy > 0, -nz], [iy < ny - 1, nz],
      [iz > 0, -1], [iz < nz - 1, 1]];
    for (const [inside, step] of neighbours) {
      const next = node + step;
      if (!inside || done[next]) continue;
      const height = Math.max(level[node], U[next]);
      if (height < level[next]) {
        level[next] = height;
        top[next] = U[next] >= level[node] ? next : top[node];
        push(height, next);
      }
    }
  }
  return { level, top, exit };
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
    // the upward force grows down to the pole piece; the lowest way out of the cube is along one of the axes
    levMargin = gAcc > 0 ? (ky * dGap) / (m * gAcc) : null;
    trapDepthJ = isLevitated ? 0.5 * Math.min(kx * dGap ** 2, kz * dGap ** 2, ky * (dGap - sag) ** 2) : 0.0;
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

    // The expansion holds between the pole pieces. U is even in x and in z, so that the equilibrium lies on the vertical
    // axis: the first point below the field zero where the field carries the weight, found by bisection between two of
    // 801 points. The largest upward force at these points, over the weight, is the levitation margin.
    const lift = (u) => -field.grad[1].at(0, u, 0) / dGap;
    let largest = 0.0;
    let below = null;
    for (let i = 0; i <= 800; i++) {
      const u = 1.0 - i / 400;
      largest = Math.max(largest, lift(u));
      if (below === null && u <= 0 && lift(u) >= weight) below = u;
    }
    levMargin = weight > 0 ? largest / weight : null;
    const inGap = below !== null;
    let uy = -1.0;                       // the sphere rests on the lower pole piece
    if (inGap && weight === 0) uy = 0.0;
    else if (inGap) {
      let above = below + 1 / 400;
      for (let halving = 0; halving < 50; halving++) {
        uy = 0.5 * (below + above);
        if (lift(uy) >= weight) below = uy; else above = uy;
      }
    }
    yEq = uy * dGap;
    kx = field.hessFull[0][0].at(0, uy, 0) / (dGap * dGap);
    ky = field.hessFull[1][1].at(0, uy, 0) / (dGap * dGap);
    kz = field.hessFull[2][2].at(0, uy, 0) / (dGap * dGap);

    potentialOf = (y) => field.Umag.at(0, y / dGap, 0) + weight * y;
    fieldOf = (y) => Math.sqrt(Math.max(0.0, field.B2.at(0, y / dGap, 0)));
    BEq = fieldOf(yEq);
    // gradient of |B| along the vertical at the equilibrium: ∂|B|/∂y = ∂(B²)/∂y / (2 |B|)
    gradEq = BEq > 0 ? Math.abs(field.b2GradY.at(0, uy, 0)) / (2.0 * BEq * dGap) : bp;

    isLevitated = inGap && kx > 0 && ky > 0 && kz > 0;
    trapDepthJ = isLevitated ? escapeBarrier(field, uy, weight, dGap) : 0.0;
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
  // In the quadrupole a motion changes the field along itself; between the pole pieces a motion along x changes B_y,
  // one along y changes B_x and one along z nothing
  const eddyFactor = p.eddy_damping ? (r * r) / (10.0 * rho) : 0.0;
  const [sigmaX, sigmaY, sigmaZ] = circularConductivity(mat.sigma);
  const GammaEddyX = eddyFactor * (multipole ? sigmaY * gradEq ** 2 : sigmaX * bp ** 2);
  const GammaEddyY = eddyFactor * (multipole ? sigmaX * gradEq ** 2 : sigmaY * (2.0 * bp) ** 2);
  const GammaEddyZ = multipole ? 0.0 : eddyFactor * sigmaZ * bp ** 2;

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
