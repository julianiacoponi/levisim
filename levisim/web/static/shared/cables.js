/**
 * Cables and the ports they plug into, for the lab scenes and the lab room.
 *
 * A port is an empty Object3D on a device (a detector, the monitor, a feedthrough on the chamber,
 * a box on the cable-tray wall ...), at the outer end of its connector, with the direction in which
 * a cable leaves it: `userData.port` is its name (unique in a scene), `userData.portDir` the
 * direction in the parent's frame, `userData.portKind` the kind of connector. A cable runs from one
 * port to another: it leaves each one straight along the port's direction (under a plug), and in
 * between follows the given waypoints (rounding each corner), which lie on the table, on a shelf or along a wall.
 * The cable's group carries `userData.cable = { from, to, curve, radius, maxSpan, clipped, rigid }`
 * with the curve (see smoothPath) in world coordinates, so tests/test_web_cables.py can check that every cable
 * starts and ends on its ports, passes through nothing, and never hangs free for long.
 */
import * as THREE from 'three';

/** How far (scene units) a cable's end may be from its port. */
export const CABLE_END_TOLERANCE = 0.02;
/** Longest stretch (along the cable) a cable may hang with nothing under it. */
export const CABLE_MAX_FREE_SPAN = 2.0;

const Y_AXIS = new THREE.Vector3(0, 1, 0);
const vec = (p) => (p.isVector3 ? p.clone() : new THREE.Vector3(...p));

/** The plug on a cable's end, by connector kind: [sleeve radius, sleeve length, boot length]. */
const PLUGS = {
  bnc:    { sleeve: 0.068, length: 0.13, boot: 0.09, back: 0.04 },
  sma:    { sleeve: 0.034, length: 0.07, boot: 0.05, back: 0.02 },
  fc:     { sleeve: 0.042, length: 0.08, boot: 0.10, back: 0.02 },
  power:  { sleeve: 0.075, length: 0.16, boot: 0.06, back: 0.0 },
  hose:   { sleeve: 0.050, length: 0.10, boot: 0.0, back: 0.02 },
  flange: { sleeve: 0.0, length: 0.04, boot: 0.0, back: 0.0, flange: 1.7 },
  gland:  null,
};

/** How far a cable runs straight out of a port of each kind before it may bend. */
const LEADS = { bnc: 0.26, sma: 0.13, fc: 0.2, power: 0.26, hose: 0.18, flange: 0.14, gland: 0.12 };

/**
 * Adds a port named `name` to `parent`, at `position` (parent frame), a cable leaving it along
 * `direction`. Returns the port.
 */
export function addPort(parent, name, position, direction, { kind = 'bnc' } = {}) {
  const port = new THREE.Object3D();
  port.name = `port:${name}`;
  port.position.copy(vec(position));
  port.userData.port = name;
  port.userData.portKind = kind;
  port.userData.portDir = vec(direction).normalize();
  parent.add(port);
  return port;
}

/**
 * Adds a jack (a short stainless cylinder standing out of a panel at `base`, along `direction`)
 * and its port at the jack's tip. Returns the port.
 */
export function addJack(parent, material, name, base, direction, { length = 0.1, radius = 0.045, kind = 'bnc', segments = 12 } = {}) {
  const dir = vec(direction).normalize();
  const jack = new THREE.Mesh(new THREE.CylinderGeometry(radius, radius, length, segments), material);
  jack.name = `jack:${name}`;
  jack.quaternion.setFromUnitVectors(Y_AXIS, dir);
  jack.position.copy(vec(base)).addScaledVector(dir, length / 2);
  parent.add(jack);
  return addPort(parent, name, vec(base).addScaledVector(dir, length), dir, { kind });
}

/** The port's name, kind, position and direction in world coordinates (or of a plain {position, direction}). */
export function portFrame(port) {
  if (!port.isObject3D) {
    return { name: port.name, kind: port.kind ?? 'bnc', position: vec(port.position), direction: vec(port.direction).normalize() };
  }
  port.updateWorldMatrix(true, false);
  const position = new THREE.Vector3().setFromMatrixPosition(port.matrixWorld);
  const q = new THREE.Quaternion();
  if (port.parent) port.parent.getWorldQuaternion(q);
  const direction = port.userData.portDir.clone().applyQuaternion(q).normalize();
  return { name: port.userData.port, kind: port.userData.portKind, position, direction };
}

/** The cable's control points: out of `a` along its direction, through `via`, and into `b`. */
export function cablePoints(a, b, via = [], { lead = null } = {}) {
  const la = lead ?? LEADS[a.kind] ?? 0.2;
  const lb = lead ?? LEADS[b.kind] ?? 0.2;
  const out = (p, s) => p.position.clone().addScaledVector(p.direction, s);
  return [
    a.position.clone(), out(a, la * 0.5), out(a, la),
    ...via.map(vec),
    out(b, lb), out(b, lb * 0.5), b.position.clone(),
  ];
}

/**
 * Waypoints of a cable that leaves the sideways-pointing port `port` and falls to a surface at
 * height `surfaceY` (the table top is 0): it bows out by `reach` past the end of the port's lead
 * and comes to rest there. Returns [bend, touchdown], in that order away from the port (reverse
 * them for the cable's far end).
 */
export function dropFrom(port, surfaceY, { reach = 0.3, radius = 0.036, lead = null } = {}) {
  const f = portFrame(port);
  const l = lead ?? LEADS[f.kind] ?? 0.2;
  const d = f.direction.clone().setY(0);
  if (d.lengthSq() < 1e-6) d.set(1, 0, 0);
  d.normalize();
  const rest = surfaceY + radius + 0.003;
  const h = f.position.y - rest;
  return [
    f.position.clone().addScaledVector(d, l + reach * 0.8).setY(rest + h * 0.5),
    f.position.clone().addScaledVector(d, l + reach).setY(rest),
  ];
}

/** Height at which a cable of `radius` rests on a surface at `surfaceY`. */
export const restY = (surfaceY = 0, radius = 0.036) => surfaceY + radius + 0.003;

/**
 * A smooth path along the control points: straight to the middle of the first leg, then around each
 * corner on a quadratic Bezier from the middle of one leg to the middle of the next, and straight
 * into the last point. Unlike a Catmull-Rom spline it stays within the corners it rounds (inside the
 * hull of its points), so a cable laid on a surface never dips into it, and it leaves the first and
 * last points along the first and last legs.
 */
export function smoothPath(points) {
  const pts = points.map(vec).filter((p, i, all) => i === 0 || p.distanceToSquared(all[i - 1]) > 1e-10);
  const path = new THREE.CurvePath();
  const mid = (a, b) => a.clone().add(b).multiplyScalar(0.5);
  let m = mid(pts[0], pts[1]);
  path.add(new THREE.LineCurve3(pts[0].clone(), m));
  for (let i = 1; i < pts.length - 1; i++) {
    const next = mid(pts[i], pts[i + 1]);
    path.add(new THREE.QuadraticBezierCurve3(m, pts[i].clone(), next));
    m = next;
  }
  path.add(new THREE.LineCurve3(m, pts[pts.length - 1].clone()));
  return path;
}

/**
 * The rendered centre line of a smoothPath: each straight leg as one segment, each bend in steps of
 * at most `maxTurn` radians. Returns the points.
 */
export function samplePath(path, maxTurn = 0.16) {
  const pts = [];
  for (const c of path.curves) {
    let k = 1;
    if (c.isQuadraticBezierCurve3) {
      const a = c.v1.clone().sub(c.v0);
      const b = c.v2.clone().sub(c.v1);
      const turn = a.lengthSq() > 1e-12 && b.lengthSq() > 1e-12 ? a.angleTo(b) : 0;
      k = Math.max(1, Math.min(24, Math.ceil(turn / maxTurn)));
    }
    for (let i = pts.length ? 1 : 0; i <= k; i++) pts.push(c.getPoint(i / k));
  }
  return pts.filter((p, i, all) => i === 0 || p.distanceToSquared(all[i - 1]) > 1e-10);
}

/**
 * A polyline whose parameter runs evenly over its vertices (not its length), so that a TubeGeometry
 * of `points.length - 1` segments puts one ring at each vertex, the ring square to the bisector of
 * the two legs that meet there.
 */
class VertexCurve extends THREE.Curve {
  constructor(points) {
    super();
    this.points = points;
  }

  getPoint(t, target = new THREE.Vector3()) {
    const n = this.points.length - 1;
    const x = Math.min(n, Math.max(0, t * n));
    const i = Math.min(n - 1, Math.floor(x));
    return target.copy(this.points[i]).lerp(this.points[i + 1], x - i);
  }

  getPointAt(u, target) { return this.getPoint(u, target); }

  getTangent(t, target = new THREE.Vector3()) {
    const n = this.points.length - 1;
    const i = Math.round(Math.min(n, Math.max(0, t * n)));
    const leg = (j) => this.points[j + 1].clone().sub(this.points[j]).normalize();
    if (i === 0) return target.copy(leg(0));
    if (i === n) return target.copy(leg(n - 1));
    return target.copy(leg(i - 1)).add(leg(i)).normalize();
  }

  getTangentAt(u, target) { return this.getTangent(u, target); }
}

/** A path along straight legs between `points`, parametrised by length (for tests and placement). */
function polylinePath(points) {
  const path = new THREE.CurvePath();
  for (let i = 0; i + 1 < points.length; i++) path.add(new THREE.LineCurve3(points[i].clone(), points[i + 1].clone()));
  return path;
}

/** Cylinder from `p` along `dir`, from offset s0 to s1, radii r0 (at s0) and r1 (at s1). */
function segmentGeometry(p, dir, s0, s1, r0, r1, radial) {
  const geo = new THREE.CylinderGeometry(r1, r0, s1 - s0, radial);
  const m = new THREE.Matrix4().compose(
    p.clone().addScaledVector(dir, (s0 + s1) / 2),
    new THREE.Quaternion().setFromUnitVectors(Y_AXIS, dir),
    new THREE.Vector3(1, 1, 1),
  );
  return geo.applyMatrix4(m);
}

/** The plug on the cable's end at port `p`: { sleeve, boot } geometries (either may be null). */
function plugGeometries(p, radius, radial) {
  const spec = PLUGS[p.kind];
  if (!spec) return { sleeve: null, boot: null };
  const d = p.direction;
  if (spec.flange) {
    const r = radius * spec.flange;
    return { sleeve: segmentGeometry(p.position, d, 0, spec.length, r, r, radial), boot: null };
  }
  const sleeve = segmentGeometry(p.position, d, -spec.back, spec.length, spec.sleeve, spec.sleeve, radial);
  const boot = spec.boot > 0
    ? segmentGeometry(p.position, d, spec.length, spec.length + spec.boot, Math.min(spec.sleeve * 0.85, radius * 2), radius * 1.15, radial)
    : null;
  return { sleeve, boot };
}

/**
 * The geometry of a cable from port `from` to port `to` (Object3D ports or plain frames):
 * { curve, tube, sleeves: [geometry], boots: [geometry], meta } with everything in world
 * coordinates; `curve` is the tube's centre line (straight legs between the rings of the tube) and
 * `meta` is what the cable's userData.cable should hold.
 */
export function cableGeometries(from, to, {
  via = [], radius = 0.036, lead = null, radial = 10, maxTurn = 0.16,
  maxSpan = CABLE_MAX_FREE_SPAN, clipped = false, rigid = false,
} = {}) {
  const a = portFrame(from);
  const b = portFrame(to);
  const samples = samplePath(smoothPath(cablePoints(a, b, via, { lead })), maxTurn);
  const curve = polylinePath(samples);
  const tube = new THREE.TubeGeometry(new VertexCurve(samples), samples.length - 1, radius, radial, false);
  const sleeves = [];
  const boots = [];
  for (const p of [a, b]) {
    const { sleeve, boot } = plugGeometries(p, radius, Math.max(8, radial));
    if (sleeve) sleeves.push(sleeve);
    if (boot) boots.push(boot);
  }
  const meta = { from: a.name, to: b.name, curve, radius, maxSpan, clipped, rigid };
  return { curve, tube, sleeves, boots, meta };
}

/**
 * Cuts a TubeGeometry along its length into pieces whose bounding boxes are at most `maxExtent`
 * across (horizontally), each piece sharing its end ring with the next, so the cut is invisible.
 * Short boxes keep a long cable that crosses the table from looking, to a test of bounding boxes
 * (such as the robot guides' check for a clear spot), like a slab over everything in between.
 */
export function splitTube(tube, maxExtent = 1.0) {
  const { tubularSegments, radialSegments } = tube.parameters;
  const ring = radialSegments + 1;
  const pos = tube.attributes.position;
  const centre = (i) => {
    const c = new THREE.Vector3();
    for (let k = 0; k < radialSegments; k++) c.add(new THREE.Vector3().fromBufferAttribute(pos, i * ring + k));
    return c.divideScalar(radialSegments);
  };
  const cuts = [0];
  let box = new THREE.Box3().expandByPoint(centre(0));
  for (let i = 1; i <= tubularSegments; i++) {
    const c = centre(i);
    const grown = box.clone().expandByPoint(c);
    if (i - cuts[cuts.length - 1] > 1 && (grown.max.x - grown.min.x > maxExtent || grown.max.z - grown.min.z > maxExtent)) {
      cuts.push(i - 1);
      box = new THREE.Box3().expandByPoint(centre(i - 1)).expandByPoint(c);
    } else box = grown;
  }
  cuts.push(tubularSegments);
  const pieces = [];
  for (let p = 0; p + 1 < cuts.length; p++) {
    const [a, b] = [cuts[p], cuts[p + 1]];
    const geo = new THREE.BufferGeometry();
    for (const name of ['position', 'normal', 'uv']) {
      const src = tube.attributes[name];
      geo.setAttribute(name, new THREE.BufferAttribute(src.array.slice(a * ring * src.itemSize, (b + 1) * ring * src.itemSize), src.itemSize));
    }
    const index = [];
    for (let j = 0; j < b - a; j++) {
      for (let k = 1; k <= radialSegments; k++) {
        const v1 = ring * j + k - 1, v2 = ring * (j + 1) + k - 1, v3 = ring * (j + 1) + k, v4 = ring * j + k;
        index.push(v1, v2, v4, v2, v3, v4);
      }
    }
    geo.setIndex(index);
    pieces.push(geo);
  }
  tube.dispose();
  return pieces;
}

/**
 * A cable from port `from` to port `to`, as a group to add to the scene itself (its geometry is
 * in world coordinates): the tube in `material`, plug sleeves in `plugMaterial` and boots in the
 * cable's material.
 */
export function createCable(mats, from, to, {
  material = mats.cable, plugMaterial = mats.stainless, castShadow = true, ...options
} = {}) {
  const { tube, sleeves, boots, meta } = cableGeometries(from, to, options);
  const group = new THREE.Group();
  group.name = `cable:${meta.from}->${meta.to}`;
  group.userData.cable = meta;
  for (const piece of splitTube(tube)) {
    const mesh = new THREE.Mesh(piece, material);
    mesh.castShadow = castShadow;
    group.add(mesh);
  }
  for (const g of sleeves) group.add(new THREE.Mesh(g, plugMaterial));
  for (const g of boots) group.add(new THREE.Mesh(g, material));
  return group;
}
