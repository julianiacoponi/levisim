/**
 * Friendly robot lab workers for the levisim web labs: six optional set-dressing characters
 * that can stand on the optical table (top face at y = 0, about 17 x 9 units) or on the floor.
 *
 * Each builder returns a THREE.Group with its feet at y = 0, facing +z, and an animation hook
 * group.userData.tick(t) taking the time in seconds. The builders use only three.js core
 * (primitives, LatheGeometry, TubeGeometry, standard and physical materials) and stay well
 * under 6000 triangles each, so a lab can add one or two without noticing the cost.
 * They reach the labs only through the Robot guide option (ux/robot.js), one robot per lab.
 *
 *   createGoggleBot  'Freida'   tracked alignment rover in laser goggles and a lab coat
 *   createGantryBot  'Ali'      table-spanning gantry crane carrying a kinematic mirror mount
 *   createQuadrupoleBot 'Quentin'  a walking linear Paul trap: four golden rods, endcaps, a trapped particle
 *   createSpiderBot  'Magnus'   walking horseshoe magnet on post legs, a floating bead, field lines, a compass eye
 *   createTwinToneBot 'Anti & Stokes'  two-headed sideband twins (a red and a blue tone) on one body
 *   createNightOwlBot 'Nyx'   night owl on an optical post, bottle-beam eyes and SLM wings
 *
 * group.userData.state holds a few numbers that the tick reads, so that a guide can make a robot
 * perform its lab action (lower the hoist, turn up the rf, stop walking, fire the two tones, turn
 * the phase) without knowing how the robot is built. Every robot also has state.rotors (0 to 1):
 * a set of little drone rotors on arms that unfold out of its body and spin for a flight across the
 * room, and fold away again (hidden) when it lands.
 */
import * as THREE from 'three';

const UP = new THREE.Vector3(0, 1, 0);
const TAU = Math.PI * 2;

function std(color, metalness, roughness, extra = {}) {
  return new THREE.MeshStandardMaterial({ color, metalness, roughness, ...extra });
}

function glow(color, intensity = 2.0) {
  // Emissive parts are cloned per robot (they are made fresh here) so that one robot blinking
  // an LED does not blink the same LED on every other robot in the scene.
  return std(0x050608, 0.0, 0.6, { emissive: color, emissiveIntensity: intensity });
}

/**
 * Materials for the robots. Any of the lab's own optics materials (createOpticsMaterials) that
 * are passed in replace the defaults of the same name, so a robot matches the hardware on its
 * bench; everything else (plastic shells, LEDs, goggles) is robot-specific and made fresh.
 */
export function createRobotMaterials(mats = {}) {
  return {
    shell: std(0xeef1f4, 0.05, 0.38),
    coat: std(0xf6f6f1, 0.0, 0.85),
    trim: std(0x2f6fd6, 0.25, 0.4),
    yellow: std(0xf2b705, 0.2, 0.45),
    rubber: std(0x18191c, 0.0, 0.9),
    hole: std(0x030304, 0.0, 0.95),
    blade: std(0x2a2d33, 0.8, 0.35),
    mirror: std(0xf4f6f8, 1.0, 0.03),
    nickel: std(0xc9ced6, 0.95, 0.2),
    screen: std(0x05080c, 0.3, 0.22),
    paper: std(0xf2f0e6, 0.0, 0.7),
    anodized: mats.anodized ?? std(0x191d25, 0.68, 0.34),
    anodizedRing: mats.anodizedRing ?? std(0x28303d, 0.78, 0.26),
    anodizedRed: mats.anodizedRed ?? std(0x7f1d28, 0.76, 0.28),
    stainless: mats.stainless ?? std(0xd9e2ec, 0.94, 0.16),
    brass: mats.brass ?? std(0xd7a852, 0.93, 0.22),
    cable: mats.cable ?? std(0x12151a, 0.12, 0.68),
    goggle: new THREE.MeshPhysicalMaterial({
      color: 0xff7a1a, metalness: 0.0, roughness: 0.08, transmission: 0.5, transparent: true,
      opacity: 0.8, emissive: 0x4a1400, emissiveIntensity: 0.6, side: THREE.DoubleSide,
    }),
    glass: new THREE.MeshPhysicalMaterial({
      color: 0xeaf6ff, metalness: 0.0, roughness: 0.02, transmission: 0.95, transparent: true,
      opacity: 0.28, ior: 1.45, depthWrite: false,
    }),
    lens: new THREE.MeshPhysicalMaterial({ color: 0x1b2a4a, metalness: 0.2, roughness: 0.05, clearcoat: 1.0 }),
    amber: new THREE.MeshPhysicalMaterial({
      color: 0xffa31a, metalness: 0.0, roughness: 0.1, transmission: 0.6, transparent: true, opacity: 0.7,
      emissive: 0xff7a00, emissiveIntensity: 0.4,
    }),
    ledRed: glow(0xff2a3a, 2.5),
    ledGreen: glow(0x3dff7a, 2.0),
    ledCyan: glow(0x38e1ff, 2.2),
    ledWhite: glow(0xfff4dc, 1.6),
    ledAmber: glow(0xffa31a, 2.5),
    phosphor: glow(0xb6f03c, 0.55),
    bead: glow(0x9ffcff, 4.0),
  };
}

function add(parent, geometry, material, position = null, rotation = null, scale = null) {
  const mesh = new THREE.Mesh(geometry, material);
  if (position) mesh.position.set(...position);
  if (rotation) mesh.rotation.set(...rotation);
  if (scale) mesh.scale.set(...scale);
  mesh.castShadow = true;
  mesh.receiveShadow = true;
  parent.add(mesh);
  return mesh;
}

/** A cylinder from point a to point b, used for arms, legs and optical posts */
function rod(parent, a, b, radius, material, segments = 10) {
  const A = new THREE.Vector3(...a);
  const dir = new THREE.Vector3(...b).sub(A);
  const length = dir.length();
  const mesh = add(parent, new THREE.CylinderGeometry(radius, radius, length, segments), material);
  mesh.position.copy(A).addScaledVector(dir, 0.5);
  mesh.quaternion.setFromUnitVectors(UP, dir.normalize());
  return mesh;
}

function tube(parent, points, radius, material, tubularSegments = 32, radialSegments = 6) {
  const curve = new THREE.CatmullRomCurve3(points.map((p) => new THREE.Vector3(...p)));
  return add(parent, new THREE.TubeGeometry(curve, tubularSegments, radius, radialSegments, false), material);
}

/**
 * A horizontal arc of a torus (in the xz plane) centred on the direction `centre` (radians
 * from +z towards +x), for goggle rims and straps that wrap part of the way round a head.
 */
function arcTorus(radius, tubeRadius, arc, centre = 0) {
  const geo = new THREE.TorusGeometry(radius, tubeRadius, 6, 28, arc);
  geo.rotateZ(Math.PI / 2 - arc / 2 - centre);
  geo.rotateX(Math.PI / 2);
  return geo;
}

/** A BNC plug (nickel barrel, bayonet sleeve and black strain-relief boot) pointing along `dir` */
function bncPlug(parent, position, dir, m) {
  const g = new THREE.Group();
  g.position.set(...position);
  g.quaternion.setFromUnitVectors(UP, new THREE.Vector3(...dir).normalize());
  add(g, new THREE.CylinderGeometry(0.034, 0.042, 0.09, 10), m.rubber, [0, 0.045, 0]);
  add(g, new THREE.CylinderGeometry(0.046, 0.046, 0.07, 12), m.nickel, [0, 0.125, 0]);
  add(g, new THREE.CylinderGeometry(0.028, 0.028, 0.05, 10), m.nickel, [0, 0.185, 0]);
  parent.add(g);
  return g;
}

/** Number of triangles drawn for an object and its children */
export function countTriangles(object) {
  let total = 0;
  object.traverse((child) => {
    if (!child.isMesh) return;
    const geo = child.geometry;
    total += (geo.index ? geo.index.count : geo.attributes.position.count) / 3;
  });
  return total;
}

/**
 * Little drone rotors for a flight: `count` arms hinged on the body at height y, each with a motor
 * and a two-bladed propeller. Folded (state.rotors = 0) the arms hang down, shrunk into the body,
 * and are hidden; as state.rotors rises they swing out level and grow to full length, and the
 * propellers spin up once they are most of the way out. `pivots` lists [x, z, angle] for each arm
 * (angle in radians from +x towards +z); by default four arms at the diagonals, `r0` from the axis.
 */
function addRotors(group, m, { y, r0 = 0.3, len = 0.42, prop = 0.2, pivots = null } = {}) {
  const rig = new THREE.Group();
  rig.name = 'rotors';
  rig.position.y = y;
  group.add(rig);
  const list = pivots || [0, 1, 2, 3].map((k) => {
    const a = Math.PI / 4 + (k * Math.PI) / 2;
    return [r0 * Math.cos(a), r0 * Math.sin(a), a];
  });
  const blur = new THREE.MeshBasicMaterial({ color: 0xc8d2e0, transparent: true, opacity: 0, depthWrite: false, side: THREE.DoubleSide });
  const arms = [];
  for (const [x, z, a] of list) {
    const pivot = new THREE.Group();
    pivot.position.set(x, 0, z);
    pivot.rotation.y = -a;   // the arm's local +x points away from the body
    rig.add(pivot);
    const hinge = new THREE.Group();
    pivot.add(hinge);
    const arm = add(hinge, new THREE.CylinderGeometry(0.018, 0.022, len, 6), m.anodized, [len / 2, 0, 0], [0, 0, Math.PI / 2]);
    arm.castShadow = false;
    add(hinge, new THREE.CylinderGeometry(0.045, 0.05, 0.07, 8), m.stainless, [len, 0.02, 0]);
    const propeller = new THREE.Group();
    propeller.position.set(len, 0.065, 0);
    hinge.add(propeller);
    add(propeller, new THREE.BoxGeometry(2 * prop, 0.006, 0.04), m.rubber, [0, 0, 0], [0.12, 0, 0]);
    const disc = add(propeller, new THREE.CircleGeometry(prop, 16), blur, [0, 0.004, 0], [-Math.PI / 2, 0, 0]);
    disc.castShadow = false;
    arms.push({ hinge, propeller });
  }
  rig.visible = false;
  group.userData.rotorRig = rig;
  return { rig, arms, blur };
}

const smoothstep = (u) => { const v = Math.min(1, Math.max(0, u)); return v * v * (3 - 2 * v); };

function finish(group, name, height, tick, state = {}) {
  group.name = name;
  if (!('rotors' in state)) state.rotors = 0;
  group.userData.state = state;
  group.userData.robotName = name;
  group.userData.height = height;
  const rotors = group.userData.rotors;
  group.userData.tick = rotors ? (t) => {
    tick(t);
    // the rotors: out and level by state.rotors = 1, spinning once they are mostly out
    const u = Math.min(1, Math.max(0, state.rotors));
    rotors.rig.visible = u > 0.01;
    const spin = smoothstep((u - 0.6) / 0.4);
    for (const { hinge, propeller } of rotors.arms) {
      hinge.rotation.z = -1.45 * (1 - smoothstep(u));
      hinge.scale.setScalar(0.25 + 0.75 * smoothstep(u));
      propeller.rotation.y = spin * 47 * t;
    }
    rotors.blur.opacity = 0.28 * spin;
  } : tick;
  group.userData.tick(0);
  return group;
}

/**
 * 'Freida', the alignment rover: a tracked robot in a lab coat whose camera eye looks through a
 * pair of orange laser-safety goggles. One hand turns a tiny hex driver (for the adjusters of a
 * kinematic mirror), the other holds up an IR viewer card with the beam spot on it.
 * About 1.8 units tall. tick(t) pans the head, spins the driver, blinks the antenna LED and
 * pulses the camera eye.
 */
export function createGoggleBot(mats = {}) {
  const m = createRobotMaterials(mats);
  const g = new THREE.Group();

  // Rubber tracks on three road wheels a side
  for (const s of [-1, 1]) {
    const x = s * 0.42;
    add(g, new THREE.CapsuleGeometry(0.17, 0.62, 4, 12), m.rubber, [x, 0.17, 0], [Math.PI / 2, 0, 0], [0.66, 1, 1]);
    for (const z of [-0.31, 0, 0.31]) {
      add(g, new THREE.CylinderGeometry(0.12, 0.12, 0.03, 16), m.stainless, [s * 0.54, 0.17, z], [0, 0, Math.PI / 2]);
      add(g, new THREE.CylinderGeometry(0.045, 0.045, 0.04, 8), m.anodized, [s * 0.56, 0.17, z], [0, 0, Math.PI / 2]);
    }
    for (let i = 0; i < 7; i++) {
      add(g, new THREE.BoxGeometry(0.23, 0.026, 0.05), m.rubber, [x, 0.342, -0.33 + i * 0.11]);
    }
  }

  // Chassis with a levisim-blue stripe and two headlamps
  add(g, new THREE.BoxGeometry(0.6, 0.28, 0.8), m.shell, [0, 0.42, 0]);
  add(g, new THREE.BoxGeometry(0.62, 0.05, 0.82), m.trim, [0, 0.5, 0]);
  for (const s of [-1, 1]) {
    add(g, new THREE.CircleGeometry(0.045, 12), m.ledWhite, [s * 0.18, 0.4, 0.401]);
  }

  // Torso in a lab coat: blue shirt, red tie, buttons, a pocket with two pens and a name badge
  const coatProfile = [[0, 0.56], [0.3, 0.56], [0.31, 0.62], [0.29, 0.9], [0.24, 1.02], [0.12, 1.07], [0, 1.08]]
    .map(([r, y]) => new THREE.Vector2(r, y));
  add(g, new THREE.LatheGeometry(coatProfile, 20), m.coat);
  const vShape = new THREE.Shape([new THREE.Vector2(-0.09, 0.07), new THREE.Vector2(0.09, 0.07), new THREE.Vector2(0, -0.1)]);
  add(g, new THREE.ShapeGeometry(vShape), m.trim, [0, 0.95, 0.278], [-0.4, 0, 0]);
  add(g, new THREE.BoxGeometry(0.035, 0.13, 0.012), m.anodizedRed, [0, 0.93, 0.29], [-0.4, 0, 0]);
  for (const y of [0.64, 0.72, 0.8]) add(g, new THREE.SphereGeometry(0.016, 8, 6), m.anodized, [0, y, 0.305]);
  add(g, new THREE.BoxGeometry(0.12, 0.1, 0.014), m.paper, [0.15, 0.74, 0.29], [-0.05, 0.45, 0]);
  add(g, new THREE.CylinderGeometry(0.01, 0.01, 0.12, 6), m.trim, [0.13, 0.8, 0.29]);
  add(g, new THREE.CylinderGeometry(0.01, 0.01, 0.11, 6), m.anodizedRed, [0.17, 0.79, 0.28]);
  add(g, new THREE.BoxGeometry(0.1, 0.06, 0.012), m.trim, [-0.15, 0.86, 0.275], [-0.15, -0.45, 0]);

  // Neck and panning head; the camera eye sits behind the goggles, as a careful user's would
  add(g, new THREE.CylinderGeometry(0.07, 0.07, 0.12, 12), m.stainless, [0, 1.12, 0]);
  const head = new THREE.Group();
  head.position.y = 1.14;
  g.add(head);
  add(head, new THREE.SphereGeometry(0.27, 24, 16), m.shell, [0, 0.24, 0], null, [1.12, 0.92, 1]);
  for (const s of [-1, 1]) {
    add(head, new THREE.CylinderGeometry(0.075, 0.075, 0.06, 14), m.anodized, [s * 0.3, 0.24, 0], [0, 0, Math.PI / 2]);
  }
  add(head, new THREE.CylinderGeometry(0.09, 0.09, 0.1, 18), m.anodized, [0, 0.26, 0.235], [Math.PI / 2, 0, 0]);
  add(head, new THREE.CircleGeometry(0.072, 18), m.lens, [0, 0.26, 0.286]);
  const pupil = add(head, new THREE.CircleGeometry(0.03, 14), m.ledCyan, [0, 0.26, 0.288]);
  const visorArc = 2.5;
  add(head, new THREE.CylinderGeometry(0.3, 0.3, 0.15, 20, 1, true, -visorArc / 2, visorArc), m.goggle,
    [0, 0.26, 0], null, [1.12, 1, 1]);
  for (const dy of [-0.075, 0.075]) {
    add(head, arcTorus(0.3, 0.012, visorArc), m.anodized, [0, 0.26 + dy, 0], null, [1.12, 1, 1]);
  }
  add(head, arcTorus(0.296, 0.024, TAU - visorArc, Math.PI), m.rubber, [0, 0.26, 0], null, [1.12, 1, 1]);
  rod(head, [0.1, 0.44, -0.02], [0.15, 0.64, -0.04], 0.012, m.stainless, 6);
  const antennaLed = add(head, new THREE.SphereGeometry(0.035, 10, 8), m.ledRed, [0.152, 0.66, -0.04]);

  // Right arm: a hex driver for kinematic-mount adjusters
  const sR = [0.31, 0.92, 0.02], eR = [0.43, 0.72, 0.24], hR = [0.36, 0.7, 0.48];
  add(g, new THREE.SphereGeometry(0.07, 12, 8), m.stainless, sR);
  rod(g, sR, eR, 0.04, m.shell);
  add(g, new THREE.SphereGeometry(0.05, 10, 8), m.anodized, eR);
  rod(g, eR, hR, 0.035, m.shell);
  add(g, new THREE.SphereGeometry(0.052, 10, 8), m.anodized, hR);
  const driver = new THREE.Group();
  driver.position.set(...hR);
  const driverBase = new THREE.Quaternion().setFromUnitVectors(UP, new THREE.Vector3(0, -0.3, 1).normalize());
  add(driver, new THREE.CylinderGeometry(0.03, 0.026, 0.12, 6), m.anodizedRed, [0, 0.04, 0]);
  add(driver, new THREE.CylinderGeometry(0.009, 0.009, 0.16, 6), m.stainless, [0, 0.18, 0]);
  g.add(driver);

  // Left arm: an IR viewer card with a glowing beam spot
  const sL = [-0.31, 0.92, 0.02], eL = [-0.45, 0.78, 0.22], hL = [-0.38, 0.88, 0.42];
  add(g, new THREE.SphereGeometry(0.07, 12, 8), m.stainless, sL);
  rod(g, sL, eL, 0.04, m.shell);
  add(g, new THREE.SphereGeometry(0.05, 10, 8), m.anodized, eL);
  rod(g, eL, hL, 0.035, m.shell);
  add(g, new THREE.SphereGeometry(0.052, 10, 8), m.anodized, hL);
  const card = new THREE.Group();
  card.position.set(-0.38, 1.0, 0.46);
  card.rotation.set(-0.2, 0.35, 0.05);
  add(card, new THREE.BoxGeometry(0.22, 0.15, 0.008), m.anodized);
  add(card, new THREE.PlaneGeometry(0.16, 0.1), m.phosphor, [0, 0, 0.0045]);
  const spot = add(card, new THREE.CircleGeometry(0.022, 14), glow(0xfaffb0, 3.0), [0.01, 0.005, 0.005]);
  g.add(card);

  const spin = new THREE.Quaternion();
  // state.tweak (0 to 1) turns the driver faster and steadies the head on the job in hand;
  // state.thrust (0 to 1) fires the jets under her pack
  const state = { tweak: 0, thrust: 0 };
  // A parachute pack on her back, with the reel that winds the canopy back in after a landing
  add(g, new THREE.BoxGeometry(0.34, 0.3, 0.13), m.trim, [0, 0.84, -0.33]);
  add(g, new THREE.BoxGeometry(0.36, 0.08, 0.15), std(0xff7a1a, 0.0, 0.7), [0, 1.0, -0.33]);
  add(g, new THREE.CylinderGeometry(0.05, 0.05, 0.2, 10), m.stainless, [0, 0.84, -0.41], [0, 0, Math.PI / 2]);
  for (const s of [-1, 1]) add(g, new THREE.BoxGeometry(0.035, 0.36, 0.02), m.rubber, [s * 0.12, 0.86, -0.25]);
  g.userData.backpack = [0, 1.0, -0.36];   // where the canopy's lines start, and where it is reeled in
  g.userData.rotors = addRotors(g, m, { y: 1.08, r0: 0.3, len: 0.42 });

  // Two little jet thrusters under the chassis, between the tracks, for take-off and landing:
  // state.thrust (0 to 1) lights their flames, which flicker and grow with it
  const jets = [];
  const flameOuter = new THREE.MeshBasicMaterial({ color: 0xff8a2a, transparent: true, opacity: 0.85, blending: THREE.AdditiveBlending, depthWrite: false, toneMapped: false });
  const flameInner = new THREE.MeshBasicMaterial({ color: 0xfff2b0, transparent: true, opacity: 0.95, blending: THREE.AdditiveBlending, depthWrite: false, toneMapped: false });
  for (const s of [-1, 1]) {
    const x = 0, y = 0.24, z = s * 0.2;
    add(g, new THREE.CylinderGeometry(0.05, 0.07, 0.08, 14), m.stainless, [x, y + 0.02, z]);
    add(g, new THREE.CylinderGeometry(0.075, 0.05, 0.08, 14, 1, true), m.anodized, [x, y - 0.05, z]);
    const flame = new THREE.Group();
    flame.position.set(x, y - 0.09, z);
    const outer = new THREE.Mesh(new THREE.ConeGeometry(0.085, 0.55, 14, 1, true), flameOuter);
    outer.rotation.x = Math.PI;
    outer.position.y = -0.275;
    const inner = new THREE.Mesh(new THREE.ConeGeometry(0.045, 0.3, 12, 1, true), flameInner);
    inner.rotation.x = Math.PI;
    inner.position.y = -0.15;
    for (const f of [outer, inner]) { f.castShadow = false; f.name = 'jet-flame'; }
    flame.add(outer, inner);
    // unlit, the flames shrink to a point, so that they count in no measure of her size
    flame.visible = false;
    flame.scale.setScalar(1e-4);
    g.add(flame);
    jets.push(flame);
  }
  g.userData.jets = jets;
  return finish(g, 'Freida', 1.8, (t) => {
    const th = Math.min(1, Math.max(0, state.thrust));
    jets.forEach((flame, i) => {
      flame.visible = th > 0.02;
      if (!flame.visible) { flame.scale.setScalar(1e-4); return; }
      const flick = 0.82 + 0.18 * Math.sin(53 * t + 2.1 * i) * Math.sin(31 * t + i);
      flame.scale.set(0.7 + 0.3 * th, (0.35 + 0.9 * th) * flick, 0.7 + 0.3 * th);
    });
    head.rotation.y = 0.4 * Math.sin(0.7 * t) * (1 - 0.8 * state.tweak);
    spin.setFromAxisAngle(UP, (3.0 + 9.0 * state.tweak) * t);
    driver.quaternion.copy(driverBase).multiply(spin);
    antennaLed.material.emissiveIntensity = (t % 1.2) < 0.18 ? 4.0 : 0.25;
    pupil.material.emissiveIntensity = 1.6 + 0.8 * Math.sin(2.2 * t);
    spot.material.emissiveIntensity = 2.4 + 0.8 * Math.sin(5.0 * t);
  }, state);
}

/**
 * 'Ali', the alignment crane: a gantry on two post-and-holder legs with a yellow crossbeam,
 * a trolley with a screen face (in goggles), a telescopic hoist and a two-finger gripper
 * holding a kinematic mirror mount ready to drop into the beam path. A rotating amber beacon
 * marks it as moving machinery and a coiled cord follows the hoist.
 * About 2.5 units tall and 2.7 wide, sized to straddle part of the table.
 * tick(t) slides the trolley, raises and lowers the hoist, turns the beacon and blinks the eyes.
 */
export function createGantryBot(mats = {}) {
  const m = createRobotMaterials(mats);
  const g = new THREE.Group();

  for (const s of [-1, 1]) {
    const x = s * 1.15;
    add(g, new THREE.BoxGeometry(0.3, 0.05, 0.8), m.anodized, [x, 0.025, 0]);
    for (const dx of [-0.1, 0.1]) for (const dz of [-0.33, 0.33]) {
      add(g, new THREE.CylinderGeometry(0.035, 0.035, 0.03, 8), m.stainless, [x + dx, 0.065, dz]);
    }
    for (const z of [-0.25, 0.25]) {
      add(g, new THREE.CylinderGeometry(0.075, 0.075, 0.5, 14), m.anodized, [x, 0.3, z]);
      add(g, new THREE.CylinderGeometry(0.03, 0.03, 0.1, 8), m.brass, [x - s * 0.11, 0.45, z], [0, 0, Math.PI / 2]);
      add(g, new THREE.CylinderGeometry(0.045, 0.045, 1.6, 12), m.stainless, [x, 1.35, z]);
    }
    rod(g, [x, 1.2, -0.25], [x, 1.2, 0.25], 0.025, m.anodized, 8);
    add(g, new THREE.BoxGeometry(0.22, 0.12, 0.7), m.anodized, [x, 2.17, 0]);
  }

  // Crossbeam with hazard-striped ends and two running rails
  add(g, new THREE.BoxGeometry(2.7, 0.16, 0.2), m.yellow, [0, 2.31, 0]);
  for (const s of [-1, 1]) {
    add(g, new THREE.BoxGeometry(0.04, 0.17, 0.21), m.rubber, [s * 1.36, 2.31, 0]);
    for (let i = 0; i < 4; i++) {
      add(g, new THREE.BoxGeometry(0.035, 0.2, 0.004), m.rubber, [s * (1.25 - i * 0.08), 2.31, 0.102], [0, 0, s * Math.PI / 4]);
    }
  }
  for (const z of [-0.07, 0.07]) {
    add(g, new THREE.CylinderGeometry(0.016, 0.016, 2.5, 6), m.stainless, [0, 2.4, z], [0, 0, Math.PI / 2]);
  }

  // Beacon on the right end of the beam
  add(g, new THREE.CylinderGeometry(0.075, 0.075, 0.05, 14), m.anodized, [1.15, 2.415, 0]);
  add(g, new THREE.CylinderGeometry(0.065, 0.065, 0.08, 14), m.amber, [1.15, 2.48, 0]);
  add(g, new THREE.SphereGeometry(0.065, 14, 6, 0, TAU, 0, Math.PI / 2), m.amber, [1.15, 2.52, 0]);
  const reflector = new THREE.Group();
  reflector.position.set(1.15, 2.49, 0);
  add(reflector, new THREE.BoxGeometry(0.09, 0.07, 0.01), m.ledAmber);
  g.add(reflector);

  // Trolley riding on the beam
  const trolley = new THREE.Group();
  g.add(trolley);
  // the trolley is Ali's head: a deep box hanging under the beam, with a big screen face
  add(trolley, new THREE.BoxGeometry(0.7, 0.5, 0.4), m.shell, [0, 1.97, 0]);
  add(trolley, new THREE.BoxGeometry(0.71, 0.04, 0.41), m.trim, [0, 2.2, 0]);
  for (const z of [-0.135, 0.135]) add(trolley, new THREE.BoxGeometry(0.4, 0.26, 0.03), m.anodized, [0, 2.32, z]);
  for (const x of [-0.12, 0.12]) {
    add(trolley, new THREE.CylinderGeometry(0.045, 0.045, 0.06, 12), m.rubber, [x, 2.43, 0], [Math.PI / 2, 0, 0]);
    add(trolley, new THREE.CylinderGeometry(0.012, 0.012, 0.28, 6), m.stainless, [x, 2.43, 0], [Math.PI / 2, 0, 0]);
  }
  add(trolley, new THREE.BoxGeometry(0.6, 0.4, 0.012), m.screen, [0, 1.98, 0.201]);
  const eyes = [];
  for (const s of [-1, 1]) {
    eyes.push(add(trolley, new THREE.CapsuleGeometry(0.045, 0.075, 4, 10), m.ledCyan, [s * 0.14, 2.04, 0.212]));
  }
  const mouth = add(trolley, new THREE.TorusGeometry(0.09, 0.017, 5, 16, Math.PI), m.ledCyan, [0, 1.93, 0.212], [0, 0, Math.PI]);
  // an 'O' for a surprised face, hidden unless state.face asks for it
  const mouthO = add(trolley, new THREE.RingGeometry(0.03, 0.058, 16), m.ledCyan, [0, 1.91, 0.212]);
  mouthO.visible = false;
  for (const s of [-1, 1]) add(trolley, new THREE.BoxGeometry(0.04, 0.06, 0.24), m.rubber, [s * 0.36, 2.02, 0.08]);

  // Telescopic hoist: the outer tube hangs from the trolley, the inner tube and gripper move
  add(trolley, new THREE.CylinderGeometry(0.06, 0.06, 0.45, 14), m.anodized, [0, 1.7, 0]);
  const hoist = new THREE.Group();
  trolley.add(hoist);
  add(hoist, new THREE.CylinderGeometry(0.042, 0.042, 0.95, 12), m.stainless, [0, 0.475, 0]);
  add(hoist, new THREE.BoxGeometry(0.16, 0.08, 0.16), m.anodized, [0, -0.04, 0]);
  add(hoist, new THREE.BoxGeometry(0.5, 0.04, 0.08), m.anodized, [0, -0.08, 0]);
  for (const s of [-1, 1]) {
    add(hoist, new THREE.BoxGeometry(0.035, 0.32, 0.08), m.anodized, [s * 0.2, -0.24, 0]);
    add(hoist, new THREE.BoxGeometry(0.04, 0.06, 0.085), m.brass, [s * 0.2, -0.39, 0]);
  }
  const mount = new THREE.Group();
  mount.position.set(0, -0.27, 0);
  mount.rotation.y = 0.35;
  hoist.add(mount);
  add(mount, new THREE.BoxGeometry(0.36, 0.36, 0.05), m.anodized, [0, 0, -0.035]);
  add(mount, new THREE.BoxGeometry(0.34, 0.34, 0.04), m.anodized, [0, 0, 0.02]);
  add(mount, new THREE.CylinderGeometry(0.14, 0.14, 0.035, 20), m.stainless, [0, 0, 0.045], [Math.PI / 2, 0, 0]);
  add(mount, new THREE.CircleGeometry(0.12, 20), m.mirror, [0, 0, 0.064]);
  for (const [x, y] of [[0.13, 0.13], [-0.13, -0.13], [0.13, -0.13]]) {
    add(mount, new THREE.CylinderGeometry(0.03, 0.03, 0.09, 10), m.brass, [x, y, -0.1], [Math.PI / 2, 0, 0]);
  }

  // Coiled cord from trolley to wrist, stretched with the hoist
  const coil = new THREE.Group();
  coil.position.set(0.11, 0, 0);
  trolley.add(coil);
  const helix = [];
  for (let i = 0; i <= 96; i++) {
    const a = (i / 96) * 10 * TAU;
    helix.push([0.035 * Math.cos(a), -i / 96, 0.035 * Math.sin(a)]);
  }
  tube(coil, helix, 0.009, m.cable, 160, 5);

  let blinkPhase = 0;
  // state.lower (0 to 1) runs the hoist down to set the optic on the table and parks the trolley;
  // state.play (0 to 1) bounces the hoist on its coiled spring, and state.face (0 to 4) pulls a face:
  // 0 a smile, 1 a wink, 2 surprise, 3 a big grin, 4 a cheeky squint; at play, state.rail (-1 to 1)
  // runs the trolley along the beam
  const state = { lower: 0, play: 0, face: 0, rail: 0 };
  g.userData.rotors = addRotors(g, m, { y: 2.42, len: 0.5, prop: 0.24,
    pivots: [[1.3, 0, 0.6], [1.3, 0, -0.6], [-1.3, 0, Math.PI - 0.6], [-1.3, 0, Math.PI + 0.6]] });
  return finish(g, 'Ali', 2.5, (t) => {
    const idle = 1 - state.lower;
    trolley.position.x = 0.55 * Math.sin(0.35 * t) * idle;
    const play = Math.min(1, Math.max(0, state.play));
    trolley.position.x = trolley.position.x * (1 - play) + play * 0.62 * Math.max(-1, Math.min(1, state.rail || 0));
    // at play the hoist springs up and down on its cord, the gripper and its optic bouncing
    const boing = Math.abs(Math.sin(3.4 * t)) * Math.exp(-0.25 * ((3.4 * t / Math.PI) % 3));
    hoist.position.y = 1.2 + 0.14 * Math.sin(0.9 * t) * idle * (1 - play) - 0.68 * state.lower + play * (0.38 * boing - 0.12);
    coil.position.y = 1.9;
    coil.scale.y = 1.9 - hoist.position.y - 0.04;
    reflector.rotation.y = 4.0 * t;
    blinkPhase = t % 4.0;
    const open = blinkPhase > 3.85 ? 0.15 : 1.0;
    const face = play > 0.02 ? Math.round(state.face) % 5 : 0;
    eyes.forEach((eye, i) => {
      let sx = 1, sy = open;
      if (face === 1 && i === 0) sy = 0.15;               // a wink
      if (face === 2) { sx = 1.35; sy = 1.35 * open; }    // eyes wide
      if (face === 3) sy = 0.4;                           // grinning, eyes screwed up
      if (face === 4) sy = i ? 0.35 : 0.8;                // a cheeky squint
      eye.scale.set(sx, sy, 1);
    });
    mouth.visible = face !== 2;
    mouthO.visible = face === 2;
    mouth.scale.set(face === 3 ? 1.5 : 1, face === 3 ? 1.6 : 1, 1);
    mouth.rotation.z = Math.PI + (face === 1 ? 0.25 : face === 4 ? -0.3 : 0);
    mouthO.scale.set(1, 1 + 0.25 * Math.sin(9 * t) * (face === 2 ? 1 : 0), 1);
  }, state);
}

/**
 * 'Quentin', the quadrupole: a linear Paul trap that walks. His body is the trap itself, four
 * golden rods held between two white ceramic plates, with a golden needle endcap at each end and a
 * golden ring electrode round his middle like a belt; in the middle of it all floats his own
 * charged particle, glowing, swinging slowly in the secular motion with a nervous jiggle of
 * micromotion on top. His head is the rf drive: a box with a screen face whose smile is a sine wave
 * (the drive itself), a dial on the side for the amplitude, and a BNC connector on top as a hat.
 * His arms are two coax cables, with a BNC plug for each hand.
 * About 1.75 units tall. tick(t) swings and jiggles the particle, blinks his eyes and wobbles the
 * smile; state.rf (0 to 1) is the drive (the rods hum and glow, the smile grows, the dial turns,
 * the micromotion grows) and state.show (0 to 1) brightens the particle.
 */
export function createQuadrupoleBot(mats = {}) {
  const m = createRobotMaterials(mats);
  const gold = std(0xffc83d, 1.0, 0.22, { emissive: 0xff9a00, emissiveIntensity: 0.0 });
  const ceramic = std(0xf4f1ea, 0.0, 0.55);
  const navy = std(0x1f3554, 0.35, 0.4);
  const g = new THREE.Group();

  // Two stubby legs with rounded feet
  for (const s of [-1, 1]) {
    add(g, new THREE.CapsuleGeometry(0.075, 0.08, 4, 12), m.anodized, [s * 0.15, 0.075, 0.03], [Math.PI / 2, 0, 0], [1, 1.25, 0.7]);
    rod(g, [s * 0.14, 0.1, 0], [s * 0.12, 0.25, 0], 0.035, m.stainless, 8);
  }

  // The trap: base plate, four golden rods, top plate
  const plate = (y) => {
    add(g, new THREE.CylinderGeometry(0.34, 0.34, 0.06, 28), ceramic, [0, y, 0]);
    add(g, new THREE.TorusGeometry(0.34, 0.012, 4, 28), gold, [0, y, 0], [Math.PI / 2, 0, 0]);
  };
  plate(0.27);
  plate(1.23);
  for (const [x, z] of [[0.15, 0.15], [-0.15, 0.15], [0.15, -0.15], [-0.15, -0.15]]) {
    add(g, new THREE.CapsuleGeometry(0.048, 0.86, 3, 12), gold, [x, 0.75, z]);
  }
  // endcaps: golden needles on the axis, pointing in at the particle
  add(g, new THREE.ConeGeometry(0.035, 0.24, 10), gold, [0, 0.42, 0]);
  add(g, new THREE.ConeGeometry(0.035, 0.24, 10), gold, [0, 1.08, 0], [Math.PI, 0, 0]);
  // the ring electrode, worn as a belt
  add(g, new THREE.TorusGeometry(0.27, 0.022, 6, 28), gold, [0, 0.75, 0], [Math.PI / 2, 0, 0]);
  // the trapped particle, and a faint halo round it
  const bead = add(g, new THREE.SphereGeometry(0.04, 14, 10), m.bead, [0, 0.75, 0]);
  const halo = add(g, new THREE.SphereGeometry(0.095, 14, 10), std(0x9ffcff, 0, 1, {
    emissive: 0x38e1ff, emissiveIntensity: 0.6, transparent: true, opacity: 0.18, depthWrite: false }), [0, 0.75, 0]);
  halo.castShadow = false;

  // Head: the rf drive, a box with a screen face
  const head = new THREE.Group();
  head.position.y = 1.26;
  g.add(head);
  add(head, new THREE.BoxGeometry(0.58, 0.36, 0.4), navy, [0, 0.2, 0]);
  add(head, new THREE.BoxGeometry(0.6, 0.04, 0.42), gold, [0, 0.02, 0]);
  add(head, new THREE.BoxGeometry(0.48, 0.25, 0.012), m.screen, [0, 0.21, 0.201]);
  const eyes = [];
  for (const s of [-1, 1]) {
    eyes.push(add(head, new THREE.CapsuleGeometry(0.025, 0.04, 3, 8), m.ledCyan, [s * 0.11, 0.26, 0.21]));
  }
  // the smile is the drive: a few cycles of a sine wave
  const smilePts = [];
  for (let i = 0; i <= 40; i++) {
    const u = i / 40;
    smilePts.push(new THREE.Vector3(-0.15 + 0.3 * u, 0.025 * Math.sin(3 * 2 * Math.PI * u) - 0.03 * Math.sin(Math.PI * u), 0));
  }
  const smile = new THREE.Group();
  smile.position.set(0, 0.16, 0.21);
  head.add(smile);
  add(smile, new THREE.TubeGeometry(new THREE.CatmullRomCurve3(smilePts), 40, 0.008, 5, false), m.ledCyan);
  // the amplitude dial on his right, and its pointer
  const dial = new THREE.Group();
  dial.position.set(0.3, 0.2, 0.04);
  dial.rotation.z = Math.PI / 2;
  head.add(dial);
  add(dial, new THREE.CylinderGeometry(0.07, 0.07, 0.04, 18), m.anodized);
  const pointer = add(dial, new THREE.BoxGeometry(0.012, 0.045, 0.06), gold, [0, -0.025, 0]);
  pointer.geometry.translate(0, 0, 0.02);
  // a BNC connector for a hat, with an LED on a whip antenna
  bncPlug(head, [0, 0.38, -0.02], [0, 1, 0], m);
  rod(head, [0.16, 0.38, -0.1], [0.22, 0.62, -0.12], 0.009, m.stainless, 6);
  const tip = add(head, new THREE.SphereGeometry(0.028, 10, 8), m.ledAmber, [0.222, 0.64, -0.12]);

  // BNC jacks on the sides of his head, for his hands to plug into
  const jacks = [];
  for (const s of [-1, 1]) {
    add(head, new THREE.CylinderGeometry(0.036, 0.036, 0.03, 12), gold, [s * 0.3, 0.1, 0.12], [0, 0, Math.PI / 2]);
    // a spark that flashes as the plug clicks home
    const spark = new THREE.Group();
    spark.position.set(s * 0.33, 0.1, 0.12);
    for (const r of [0, Math.PI / 4, Math.PI / 2, 3 * Math.PI / 4]) {
      add(spark, new THREE.BoxGeometry(0.008, 0.16, 0.008), m.ledAmber, [0, 0, 0], [r, 0, 0]);
    }
    spark.visible = false;
    head.add(spark);
    jacks.push(spark);
  }

  // Arms: two coax cables from the plates out to BNC hands. The cable is redrawn as the hand moves
  // (state.plug: 0 hanging, 1 plugged into the jack on that side of his head), so it bends and sags
  // like a real cable instead of swinging stiffly
  const SEG = 28;
  const arms = [];
  for (const s of [-1, 1]) {
    const shoulder = new THREE.Vector3(s * 0.33, 1.18, 0);
    const hand0 = new THREE.Vector3(s * 0.45, 0.6, 0.2), dir0 = new THREE.Vector3(s * 0.15, -1, 0.35).normalize();
    // plugged: the plug's tip at the jack (head at rest), pointing in at the head
    const dir1 = new THREE.Vector3(-s, 0, 0);
    const hand1 = new THREE.Vector3(s * 0.33 + s * 0.21, 1.36, 0.12);
    const cable = add(g, new THREE.BufferGeometry(), m.cable);
    cable.userData.live = true;
    const plug = bncPlug(g, hand0.toArray(), dir0.toArray(), m);
    const cache = new Map();
    const pose = (k) => {
      // the hand rises in an arc out to the side and forward, turning the plug from down to inwards
      const a = Math.sin(Math.PI * k);
      const hand = hand0.clone().lerp(hand1, k).add(new THREE.Vector3(s * 0.2 * a, 0.06 * a, 0.12 * a));
      const dir = dir0.clone().lerp(dir1, k).add(new THREE.Vector3(0, -0.3 * a, 0)).normalize();
      return { hand, dir };
    };
    const cableAt = (k) => {
      const key = Math.round(k * 60);
      if (cache.has(key)) return cache.get(key);
      const { hand, dir } = pose(key / 60);
      // out of the shoulder downwards, a sag that grows with the slack, and into the back of the plug
      const p1 = shoulder.clone().add(new THREE.Vector3(s * 0.12, -0.16, 0.05));
      const p3 = hand.clone().addScaledVector(dir, -0.1);
      const slack = Math.max(0, 0.75 - shoulder.distanceTo(hand));
      const mid = p1.clone().lerp(p3, 0.5).add(new THREE.Vector3(s * 0.05, -0.55 * slack, 0.04));
      const curve = new THREE.CatmullRomCurve3([shoulder, p1, mid, p3, hand], false, 'centripetal');
      const geo = new THREE.TubeGeometry(curve, SEG, 0.024, 6, false);
      cache.set(key, geo);
      return geo;
    };
    const set = (k) => {
      cable.geometry = cableAt(k);
      const { hand, dir } = pose(Math.round(k * 60) / 60);
      plug.position.copy(hand);
      plug.quaternion.setFromUnitVectors(UP, dir);
    };
    set(0);
    arms.push({ set, side: s });
  }

  g.userData.rotors = addRotors(g, m, { y: 1.27, r0: 0.3, len: 0.42 });
  // state.plug (0 to 1) lifts his hands to the jacks on his head; state.shock (0 to 1) is the jolt when
  // they click in (eyes wide, mouth an O, sparks); state.lost (0 to 1) is how far his particle has got
  // away from him (out of the front of the trap, and back); state.sad (0 to 1) his frown
  const mouthO = add(head, new THREE.TorusGeometry(0.035, 0.009, 5, 16), m.ledCyan, [0, 0.14, 0.21]);
  mouthO.visible = false;
  const state = { rf: 0.4, show: 0, plug: 0, lost: 0, sad: 0, shock: 0 };
  const clamp01 = (v) => Math.min(1, Math.max(0, v));
  let lastPlug = -1;
  return finish(g, 'Quentin', 1.9, (t) => {
    const rf = Math.min(1, Math.max(0, state.rf));
    const plug = clamp01(state.plug), lost = clamp01(state.lost), sad = clamp01(state.sad), shock = clamp01(state.shock);
    // secular motion: a slow ellipse; micromotion: a fast jiggle that grows with the drive
    const jig = 0.006 + 0.016 * rf;
    bead.position.set(0.045 * Math.sin(1.9 * t) + jig * Math.sin(53 * t), 0.75 + 0.03 * Math.sin(1.3 * t + 0.7),
      0.035 * Math.cos(1.6 * t) + jig * Math.cos(53 * t + 0.4));
    // lost: out between the rods and away in front of him, wandering, then back home
    bead.position.x += lost * (0.42 + 0.06 * Math.sin(2.3 * t));
    bead.position.y += lost * (0.22 + 0.05 * Math.sin(3.1 * t));
    bead.position.z += lost * 0.55;
    halo.position.copy(bead.position);
    bead.material.emissiveIntensity = 3.2 + 6.0 * state.show + 1.2 * rf;
    gold.emissiveIntensity = 0.06 + 0.3 * rf * (0.75 + 0.25 * Math.sin(12 * t)) + 0.6 * shock;
    smile.visible = shock < 0.35;
    mouthO.visible = shock >= 0.35;
    mouthO.scale.set(1, 1.2 + 0.2 * Math.sin(30 * t), 1);
    smile.scale.set(1, (0.6 + 0.9 * rf) * (1 - 2 * sad), 1);
    smile.position.y = 0.16 - 0.02 * sad;
    dial.rotation.y = -2.2 + 3.6 * rf + 0.4 * shock * Math.sin(40 * t);
    // the jolt: a shake of the head, held still while plugged in
    head.rotation.y = 0.18 * Math.sin(0.6 * t) * (1 - sad) * (1 - plug);
    head.rotation.x = 0.28 * sad * (1 - plug);
    head.rotation.z = 0.1 * sad + 0.05 * shock * Math.sin(47 * t);
    head.position.y = 1.26 + 0.05 * shock;
    const blink = (t % 3.9) < 0.13 && shock < 0.1 ? 0.15 : 1;
    for (const e of eyes) e.scale.set(1 + 0.6 * shock, (blink * (1 - 0.45 * sad)) * (1 + 1.1 * shock), 1);
    for (const j of jacks) {
      j.visible = shock > 0.15 && Math.sin(60 * t + j.position.x * 9) > -0.2;
      j.rotation.x = 7 * t;
      j.scale.setScalar(0.6 + shock);
    }
    // the arms: the hands come up to the jacks, the last bit straight in (a click)
    if (plug !== lastPlug) {
      const k = plug < 0.85 ? (plug / 0.85) * 0.96 : 0.96 + 0.04 * ((plug - 0.85) / 0.15);
      for (const arm of arms) arm.set(k);
      lastPlug = plug;
    }
    tip.material.emissiveIntensity = (t % 1.6) < 0.2 ? 4 : 0.3;
  }, state);
}

/**
 * 'Magnus', the walking magnet: a horseshoe magnet standing open-end up on a round breadboard, its
 * north arm red and its south arm blue, with silver pole pieces facing each other across a gap in
 * which a diamagnetic bead floats. Field lines loop over the top like antennae, with iron filings
 * running along them, and his eye is a compass whose needle never quite settles. He walks on six
 * legs made of optical posts jointed by post clamps (red and blue, north and south), each on an M6
 * cap screw. About 1.9 units tall to the top of his field lines, 2.4 across the legs.
 * state.walk (0 to 1) is the stride; state.field (0 to 1) how strongly his field lines glow.
 */
export function createSpiderBot(mats = {}) {
  const m = createRobotMaterials(mats);
  const g = new THREE.Group();
  const rig = new THREE.Group();
  g.add(rig);
  const bodyY = 0.62;
  const north = std(0xd8262b, 0.25, 0.4);
  const south = std(0x2457d6, 0.25, 0.4);
  const field = new THREE.MeshStandardMaterial({ color: 0x3dff7a, emissive: 0x3dff7a, emissiveIntensity: 1.2, transparent: true, opacity: 0.75, roughness: 0.4 });
  const iron = std(0x2b2e33, 0.8, 0.45);
  const beadMat = new THREE.MeshStandardMaterial({ color: 0xe8fff0, emissive: 0x7dffb0, emissiveIntensity: 2.4, roughness: 0.3 });

  // The breadboard he stands on, with its tapped holes, over a rounded belly
  add(rig, new THREE.CylinderGeometry(0.48, 0.48, 0.07, 24), m.anodized, [0, bodyY, 0]);
  const holeGeo = new THREE.CircleGeometry(0.022, 6);
  for (let ix = -4; ix <= 4; ix++) for (let iz = -4; iz <= 4; iz++) {
    const x = ix * 0.1, z = iz * 0.1;
    if (x * x + z * z > 0.41 * 0.41) continue;
    if (Math.abs(x) < 0.36 && Math.abs(z) < 0.14) continue;   // under the magnet
    if (z > 0.3 && Math.abs(x) < 0.2) continue;
    add(rig, holeGeo, m.hole, [x, bodyY + 0.0355, z], [-Math.PI / 2, 0, 0]);
  }
  const bellyProfile = [[0, 0.33], [0.2, 0.37], [0.38, 0.48], [0.45, 0.585], [0, 0.585]].map(([r, y]) => new THREE.Vector2(r, y));
  add(rig, new THREE.LatheGeometry(bellyProfile, 20), m.shell);
  add(rig, new THREE.TorusGeometry(0.46, 0.018, 4, 20), m.trim, [0, 0.585, 0], [Math.PI / 2, 0, 0]);

  // The horseshoe magnet, open end up: a U of two arcs (north half red, south half blue), two arms
  const R = 0.27, r = 0.085, base = bodyY + 0.37, armTop = base + 0.36;
  add(rig, new THREE.CylinderGeometry(0.09, 0.12, base - R - bodyY - 0.03, 12), m.stainless, [0, (bodyY + base - R) / 2 + 0.02, 0]);
  add(rig, new THREE.TorusGeometry(R, r, 10, 12, Math.PI / 2), north, [0, base, 0], [0, 0, -Math.PI / 2]);
  add(rig, new THREE.TorusGeometry(R, r, 10, 12, Math.PI / 2), south, [0, base, 0], [0, 0, Math.PI]);
  add(rig, new THREE.CylinderGeometry(r, r, armTop - base, 12), north, [R, (base + armTop) / 2, 0]);
  add(rig, new THREE.CylinderGeometry(r, r, armTop - base, 12), south, [-R, (base + armTop) / 2, 0]);
  // white bands near the tips, as on a classroom magnet, and the silver pole pieces facing in
  for (const sx of [-1, 1]) {
    add(rig, new THREE.CylinderGeometry(r + 0.004, r + 0.004, 0.04, 12), m.coat, [sx * R, armTop - 0.08, 0]);
    add(rig, new THREE.CylinderGeometry(r, r, 0.05, 12), m.stainless, [sx * R, armTop + 0.025, 0]);
    add(rig, new THREE.BoxGeometry(0.09, 0.11, 0.13), m.stainless, [sx * (R - 0.1), armTop - 0.01, 0]);
  }
  // N and S, raised on the front of the arms
  const nPts = [[-0.03, -0.045], [-0.03, 0.045], [0.03, -0.045], [0.03, 0.045]];
  for (let k = 0; k < 3; k++) rod(rig, [R + nPts[k][0], base + 0.17 + nPts[k][1], r - 0.004], [R + nPts[k + 1][0], base + 0.17 + nPts[k + 1][1], r - 0.004], 0.008, m.coat, 4);
  // S: two loops, the upper one open to the right and the lower one open to the left
  const rho = 0.023, arcS = (250 * Math.PI) / 180;
  add(rig, new THREE.TorusGeometry(rho, 0.008, 4, 12, arcS), m.coat, [-R, base + 0.17 + rho, r - 0.004], [0, 0, (20 * Math.PI) / 180]);
  add(rig, new THREE.TorusGeometry(rho, 0.008, 4, 12, arcS), m.coat, [-R, base + 0.17 - rho, r - 0.004], [0, 0, (200 * Math.PI) / 180]);

  // The diamagnetic bead, floating in the gap between the pole pieces
  const beadY = armTop - 0.01;
  const bead = add(rig, new THREE.SphereGeometry(0.045, 14, 10), beadMat, [0, beadY, 0]);
  const halo = add(rig, new THREE.SphereGeometry(0.075, 12, 8), new THREE.MeshBasicMaterial({ color: 0x7dffb0, transparent: true, opacity: 0.22, depthWrite: false }), [0, beadY, 0]);

  // Field lines looping from the north pole over to the south pole, and iron filings running along them
  const lines = [];
  for (const [h, w] of [[0.32, 1.0], [0.55, 1.35], [0.8, 1.7]]) {
    const a = new THREE.Vector3(R, armTop + 0.05, 0), b = new THREE.Vector3(-R, armTop + 0.05, 0);
    const curve = new THREE.CubicBezierCurve3(a, new THREE.Vector3(R * w + 0.05, armTop + h, 0), new THREE.Vector3(-R * w - 0.05, armTop + h, 0), b);
    rig.add(Object.assign(new THREE.Mesh(new THREE.TubeGeometry(curve, 16, 0.009, 4, false), field), { name: 'field-line' }));
    lines.push(curve);
  }
  const filings = [];
  for (let k = 0; k < 12; k++) {
    const f = add(rig, new THREE.BoxGeometry(0.045, 0.011, 0.011), iron);
    f.userData = { line: lines[k % 3], phase: k / 12 };
    filings.push(f);
  }

  // The compass eye, on a short post at the front: a white dial in a brass bezel, a red and blue needle
  const eyeC = [0, 0.9, 0.42];
  rod(rig, [0, bodyY, 0.38], [0, 0.78, 0.4], 0.035, m.stainless, 10);
  add(rig, new THREE.CylinderGeometry(0.16, 0.16, 0.05, 28), m.brass, eyeC, [Math.PI / 2, 0, 0]);
  add(rig, new THREE.CircleGeometry(0.135, 28), m.paper, [eyeC[0], eyeC[1], eyeC[2] + 0.026]);
  for (let k = 0; k < 8; k++) {
    const a = (k / 8) * TAU;
    add(rig, new THREE.BoxGeometry(0.008, k % 2 ? 0.02 : 0.035, 0.002), m.trim, [0.115 * Math.sin(a), eyeC[1] + 0.115 * Math.cos(a), eyeC[2] + 0.028], [0, 0, -a]);
  }
  add(rig, new THREE.TorusGeometry(0.145, 0.014, 4, 28), m.brass, [eyeC[0], eyeC[1], eyeC[2] + 0.03]);
  add(rig, new THREE.CircleGeometry(0.14, 24), m.glass, [eyeC[0], eyeC[1], eyeC[2] + 0.04]);
  const needle = new THREE.Group();
  needle.position.set(eyeC[0], eyeC[1], eyeC[2] + 0.032);
  rig.add(needle);
  add(needle, new THREE.ConeGeometry(0.025, 0.11, 4), north, [0, 0.055, 0]);
  add(needle, new THREE.ConeGeometry(0.025, 0.11, 4), south, [0, -0.055, 0], [0, 0, Math.PI]);
  add(needle, new THREE.CylinderGeometry(0.016, 0.016, 0.012, 10), m.brass, [0, 0, 0.004], [Math.PI / 2, 0, 0]);

  // Six legs: optical-post femur and tibia, a post-clamp knee (red or blue), M6 cap-screw foot
  const legAngles = [50, 95, 140, -50, -95, -140].map((d) => (d * Math.PI) / 180);
  const legs = [];
  const hip = 0.44, knee = [0.42, 0.34], footTop = [0.7, 0.07 - bodyY];
  legAngles.forEach((phi, i) => {
    const leg = new THREE.Group();
    leg.position.set(hip * Math.sin(phi), bodyY, hip * Math.cos(phi));
    leg.userData.yaw = phi - Math.PI / 2;
    add(leg, new THREE.SphereGeometry(0.075, 10, 6), m.trim);
    rod(leg, [0, 0, 0], [knee[0], knee[1], 0], 0.048, m.stainless, 8);
    add(leg, new THREE.BoxGeometry(0.13, 0.13, 0.13), phi > 0 ? north : south, [knee[0], knee[1], 0], [0, 0, 0.3]);
    add(leg, new THREE.CylinderGeometry(0.018, 0.018, 0.08, 6), m.brass, [knee[0], knee[1], 0.09], [Math.PI / 2, 0, 0]);
    rod(leg, [knee[0], knee[1], 0], [footTop[0], footTop[1], 0], 0.042, m.stainless, 8);
    add(leg, new THREE.CylinderGeometry(0.075, 0.075, 0.07, 10), m.stainless, [footTop[0], footTop[1] - 0.035, 0]);
    add(leg, new THREE.CylinderGeometry(0.077, 0.077, 0.025, 10, 1, true), m.anodizedRing, [footTop[0], footTop[1] - 0.03, 0]);
    add(leg, new THREE.CylinderGeometry(0.03, 0.03, 0.1, 8), m.stainless, [footTop[0], footTop[1] - 0.12, 0]);
    for (let k = 0; k < 2; k++) {
      add(leg, new THREE.TorusGeometry(0.031, 0.006, 3, 8), m.stainless, [footTop[0], footTop[1] - 0.1 - 0.03 * k, 0], [Math.PI / 2, 0, 0]);
    }
    rig.add(leg);
    legs.push(leg);
  });

  // Levitation: glowing field lines that loop from his poles down to the surface below him and
  // back up, the same green as his own, which he rides on to travel (no rotors: he is a magnet).
  // state.lev (0 to 1) lights and fills them; state.levReach is how far below his feet the surface
  // is, in his own units (the loops stretch down to it)
  const levRig = new THREE.Group();
  levRig.name = 'levitation';
  const levMat = new THREE.MeshBasicMaterial({ color: 0x5dff96, transparent: true, opacity: 0, blending: THREE.AdditiveBlending, depthWrite: false, toneMapped: false });
  const levLoops = [];
  for (let k = 0; k < 4; k++) {
    const a = (k / 4) * TAU + Math.PI / 4;
    const loop = new THREE.Group();
    loop.rotation.y = a;
    // a unit loop: from the belly (y = 0) out and down to y = -1, and back in
    const curve = new THREE.CubicBezierCurve3(new THREE.Vector3(0.16, 0, 0), new THREE.Vector3(0.75, -0.1, 0), new THREE.Vector3(0.62, -1.0, 0), new THREE.Vector3(0.0, -1.0, 0));
    loop.add(new THREE.Mesh(new THREE.TubeGeometry(curve, 12, 0.016, 4, false), levMat));
    levRig.add(loop);
    levLoops.push(loop);
  }
  const padMat = new THREE.MeshBasicMaterial({ color: 0x5dff96, transparent: true, opacity: 0, blending: THREE.AdditiveBlending, depthWrite: false, toneMapped: false, side: THREE.DoubleSide });
  const pad = new THREE.Mesh(new THREE.RingGeometry(0.25, 0.62, 24), padMat);
  pad.rotation.x = -Math.PI / 2;
  pad.position.y = -1;
  levRig.add(pad);
  levRig.position.y = bodyY - 0.28;
  levRig.visible = false;
  levRig.scale.setScalar(1e-4);   // unlit, it shrinks to a point, so that it counts in no measure of his size
  g.add(levRig);
  g.userData.levitation = levRig;

  // state.walk (0 to 1) is the stride; at 0 Magnus stands on all six screws
  // state.splay (0 to 1) sticks his legs straight out of his body, as he does before a hover
  const state = { walk: 1, field: 0.6, lev: 0, levReach: 0, splay: 0 };
  g.userData.bead = bead;
  const pt = new THREE.Vector3(), ahead = new THREE.Vector3();
  return finish(g, 'Magnus', 1.9, (t) => {
    const w = 2.4;
    const sA = Math.sin(w * t) * state.walk;
    legs.forEach((leg, i) => {
      const inA = i === 0 || i === 2 || i === 4;
      const swing = inA ? sA : -sA;
      leg.rotation.y = leg.userData.yaw + 0.12 * state.walk * Math.cos(w * t) * (inA ? 1 : -1);
      leg.rotation.z = 0.2 * Math.max(0, swing) + 0.75 * Math.min(1, Math.max(0, state.splay));
    });
    rig.position.y = 0.015 * Math.abs(sA);
    // the bead bobs in its trap, the field lines pulse, the filings run from north to south
    const f = Math.min(1, Math.max(0, state.field));
    bead.position.y = beadY + 0.018 * Math.sin(3.1 * t);
    halo.position.y = bead.position.y;
    halo.material.opacity = 0.12 + 0.2 * f;
    field.emissiveIntensity = 0.5 + 1.6 * f * (0.8 + 0.2 * Math.sin(4 * t));
    for (const fl of filings) {
      const u = (fl.userData.phase + 0.12 * t) % 1;
      fl.userData.line.getPoint(u, pt);
      fl.userData.line.getPoint(Math.min(1, u + 0.02), ahead);
      fl.position.copy(pt);
      fl.rotation.set(0, 0, Math.atan2(ahead.y - pt.y, ahead.x - pt.x));
    }
    // the compass needle hunts round north and jitters while he walks
    needle.rotation.z = 0.35 * Math.sin(1.3 * t) + 0.25 * state.walk * Math.sin(9 * t);
    // levitating: the loops reach down to the surface, pulse, and turn slowly; his own field glows hard
    const lev = Math.min(1, Math.max(0, state.lev));
    levRig.visible = lev > 0.01;
    if (!levRig.visible) levRig.scale.setScalar(1e-4);
    else {
      const reach = Math.max(0.05, (bodyY - 0.28) + state.levReach);
      levRig.scale.set(1, reach, 1);
      levRig.rotation.y = 0.6 * t;
      levMat.opacity = lev * (0.55 + 0.3 * Math.sin(11 * t));
      padMat.opacity = lev * (0.35 + 0.25 * Math.sin(7 * t + 1));
      levLoops.forEach((loop, k) => { loop.scale.x = 1 + 0.12 * Math.sin(5 * t + k); });
      field.emissiveIntensity += 2.2 * lev;
      halo.material.opacity = Math.min(0.6, halo.material.opacity + 0.3 * lev);
    }
  }, state);
}

/**
 * 'Anti & Stokes', the sideband twins: one body on two wheels in a shared lab coat, with two heads.
 * Anti, the red head, is the red-detuned tone that scatters anti-Stokes light and cools (calm,
 * with a snowflake antenna); Stokes, the blue head, is the blue-detuned tone that scatters Stokes
 * light, squeezes and heats (excitable, with a flame). Between them a tiny two-mirror cavity holds
 * one glowing particle whose x and y motions trace a Lissajous figure, the two modes of the lab,
 * and the chest display shows a purple entanglement bar.
 * About 1.75 units tall. tick(t) moves the particle, turns the heads towards each other and
 * blinks; state.beams (0 to 1) fires the two tones at the particle and state.entangle (0 to 1)
 * fills the bar.
 */
export function createTwinToneBot(mats = {}) {
  const m = createRobotMaterials(mats);
  const redShell = std(0xc8323c, 0.15, 0.35);
  const blueShell = std(0x2f5fd6, 0.15, 0.35);
  const redBeam = glow(0xff2a3a, 0.0);
  const blueBeam = glow(0x3a6bff, 0.0);
  redBeam.transparent = true;
  blueBeam.transparent = true;
  const g = new THREE.Group();

  // Two wheels and an axle housing
  for (const s of [-1, 1]) {
    add(g, new THREE.CylinderGeometry(0.22, 0.22, 0.1, 20), m.rubber, [s * 0.36, 0.22, 0], [0, 0, Math.PI / 2]);
    add(g, new THREE.CylinderGeometry(0.12, 0.12, 0.11, 14), s < 0 ? redShell : blueShell, [s * 0.365, 0.22, 0], [0, 0, Math.PI / 2]);
    add(g, new THREE.CylinderGeometry(0.04, 0.04, 0.12, 8), m.stainless, [s * 0.375, 0.22, 0], [0, 0, Math.PI / 2]);
  }
  add(g, new THREE.BoxGeometry(0.56, 0.14, 0.3), m.anodized, [0, 0.28, 0]);
  const nLower = g.children.length;   // the wheels and the axle housing; the rest turns as the top half

  // The shared lab coat, a split red/blue belt, and the entanglement display on the chest
  const coatProfile = [[0, 0.32], [0.34, 0.32], [0.35, 0.38], [0.32, 0.84], [0.2, 0.93], [0, 0.94]]
    .map(([r, y]) => new THREE.Vector2(r, y));
  add(g, new THREE.LatheGeometry(coatProfile, 20), m.coat);
  add(g, new THREE.CylinderGeometry(0.352, 0.352, 0.05, 20, 1, true, 0, Math.PI), blueShell, [0, 0.45, 0]);
  add(g, new THREE.CylinderGeometry(0.352, 0.352, 0.05, 20, 1, true, Math.PI, Math.PI), redShell, [0, 0.45, 0]);
  add(g, new THREE.BoxGeometry(0.34, 0.2, 0.05), m.anodized, [0, 0.66, 0.31], [-0.06, 0, 0]);
  add(g, new THREE.BoxGeometry(0.3, 0.16, 0.01), m.screen, [0, 0.66, 0.337], [-0.06, 0, 0]);
  const bar = add(g, new THREE.BoxGeometry(0.24, 0.04, 0.006), glow(0xb04dff, 2.2), [-0.12, 0.69, 0.342], [-0.06, 0, 0]);
  bar.geometry.translate(0.12, 0, 0);
  for (let k = 0; k <= 4; k++) {
    add(g, new THREE.BoxGeometry(0.004, 0.025, 0.004), m.paper, [-0.12 + 0.06 * k, 0.64, 0.343], [-0.06, 0, 0]);
  }
  for (const y of [0.52, 0.58]) add(g, new THREE.SphereGeometry(0.015, 8, 6), m.anodized, [0, y, 0.33]);

  // Shoulder yoke and necks (from here to the cavity's beams, all on a swivel: see state.swap)
  const nSwivel = g.children.length;
  add(g, new THREE.BoxGeometry(0.78, 0.07, 0.2), m.stainless, [0, 0.96, 0]);
  const heads = [];
  for (const s of [-1, 1]) {
    rod(g, [s * 0.28, 0.98, 0], [s * 0.36, 1.2, 0], 0.035, s < 0 ? m.anodizedRed : m.trim, 8);
    const head = new THREE.Group();
    head.position.set(s * 0.38, 1.22, 0);
    g.add(head);
    heads.push(head);
    // the heads keep their tones' colours, red for Anti and blue for Stokes; the frost on Anti and
    // the fire on Stokes say who is cold and who is hot (yes, the cold one is red: it confuses everyone)
    const shell = s < 0 ? redShell : blueShell;
    add(head, new THREE.CapsuleGeometry(0.15, 0.06, 4, 14), shell, [0, 0.17, 0], [0, 0, Math.PI / 2], [1, 1.12, 1.05]);
    add(head, new THREE.BoxGeometry(0.22, 0.13, 0.02), m.screen, [0, 0.17, 0.152]);
    // a lens on the inner cheek, aimed at the particle between the heads
    add(head, new THREE.CylinderGeometry(0.04, 0.04, 0.06, 12), m.anodized, [-s * 0.19, 0.12, 0.03], [0, 0, Math.PI / 2]);
    add(head, new THREE.CircleGeometry(0.03, 12), s < 0 ? m.ledRed : glow(0x3a6bff, 2.2), [-s * 0.221, 0.12, 0.03], [0, -s * Math.PI / 2, 0]);
  }
  const [antiHead, stokesHead] = heads;
  // Anti: calm half-closed eyes and a level mouth, and a snowflake antenna (it cools)
  const antiEyes = [];
  for (const dx of [-0.05, 0.05]) {
    antiEyes.push(add(antiHead, new THREE.CapsuleGeometry(0.014, 0.04, 2, 6), m.ledCyan, [dx, 0.185, 0.163], [0, 0, Math.PI / 2]));
  }
  add(antiHead, new THREE.BoxGeometry(0.05, 0.01, 0.004), m.ledCyan, [0, 0.135, 0.163]);
  rod(antiHead, [0, 0.33, 0], [0, 0.42, 0], 0.01, m.stainless, 6);
  for (let k = 0; k < 3; k++) {
    add(antiHead, new THREE.BoxGeometry(0.09, 0.014, 0.014), glow(0x9fe8ff, 2.0), [0, 0.46, 0], [0, 0, (k * Math.PI) / 3]);
  }
  // Stokes: wide round eyes, an open smile, and a flame antenna (it heats)
  const stokesEyes = [];
  for (const dx of [-0.05, 0.05]) {
    stokesEyes.push(add(stokesHead, new THREE.SphereGeometry(0.026, 10, 8), m.ledCyan, [dx, 0.19, 0.16], null, [1, 1, 0.4]));
  }
  add(stokesHead, new THREE.TorusGeometry(0.03, 0.007, 4, 10, Math.PI), m.ledCyan, [0, 0.145, 0.163], [0, 0, Math.PI]);
  rod(stokesHead, [0, 0.33, 0], [0, 0.42, 0], 0.01, m.stainless, 6);
  // Stokes's fire: layered flickering tongues of flame (white-hot core, yellow, orange, red tips),
  // embers rising off them, and his head melting a little: drops that run down it and fall
  const fireMats = [0xfff4c2, 0xffd23a, 0xff8a1a, 0xff3b1a].map((c, i) => new THREE.MeshBasicMaterial({
    color: c, transparent: true, opacity: [0.95, 0.85, 0.75, 0.6][i], blending: THREE.AdditiveBlending, depthWrite: false, toneMapped: false }));
  const fire = new THREE.Group();
  fire.position.set(0, 0.42, 0);
  stokesHead.add(fire);
  const tongues = [];
  [[0, 0, 0.065, 0.3, 0], [0.045, 0.01, 0.045, 0.22, 1], [-0.045, -0.01, 0.045, 0.21, 1], [0.025, -0.04, 0.038, 0.18, 2],
    [-0.025, 0.04, 0.038, 0.19, 2], [0.06, -0.02, 0.028, 0.14, 3], [-0.06, 0.02, 0.028, 0.14, 3], [0, 0, 0.03, 0.16, 0]].forEach(([x, z, r, h, k], i) => {
    const tongue = new THREE.Mesh(new THREE.ConeGeometry(r, h, 8, 1, true), fireMats[i === 0 ? 2 : (i === 7 ? 0 : k)]);
    tongue.geometry.translate(0, h / 2, 0);
    tongue.position.set(x, 0, z);
    tongue.userData = { h, phase: i * 1.7, x, z };
    fire.add(tongue);
    tongues.push(tongue);
  });
  const flame = tongues[0];
  const embers = [];
  for (let k = 0; k < 6; k++) {
    const e = new THREE.Mesh(new THREE.SphereGeometry(0.008, 5, 4), fireMats[1]);
    e.userData.phase = k / 6;
    fire.add(e);
    embers.push(e);
  }
  const dripMat = new THREE.MeshStandardMaterial({ color: 0xffb02e, roughness: 0.2, metalness: 0.3, emissive: 0xff6a00, emissiveIntensity: 1.6 });
  const drips = [];
  for (let k = 0; k < 3; k++) {
    const d = add(stokesHead, new THREE.SphereGeometry(0.014, 8, 6), dripMat, [0, 0, 0], null, [1, 1.5, 1]);
    d.userData.phase = k / 3;
    d.userData.angle = -0.9 + 0.9 * k;
    drips.push(d);
  }

  // Anti's frost: an icy cap on his head, icicles under his chin, and cold mist sinking off him
  const ice = new THREE.MeshPhysicalMaterial({ color: 0xd6f3ff, roughness: 0.08, metalness: 0.0, transmission: 0.5, transparent: true, opacity: 0.85, emissive: 0x6fc8ff, emissiveIntensity: 0.35 });
  add(antiHead, new THREE.SphereGeometry(0.16, 16, 10, 0, TAU, 0, Math.PI * 0.42), ice, [0, 0.235, 0], null, [1.12, 0.9, 1.08]);
  for (let k = 0; k < 7; k++) {
    const x = -0.12 + 0.04 * k;
    const h = 0.035 + 0.03 * ((k * 5) % 3);
    add(antiHead, new THREE.ConeGeometry(0.011, h, 6), ice, [x, 0.04 - h / 2, 0.11 - 0.02 * Math.abs(k - 3) / 3], [Math.PI, 0, 0]);
  }
  for (const [x, y, z] of [[-0.14, 0.12, 0.12], [0.13, 0.2, 0.13], [0.02, 0.29, 0.14]]) {
    add(antiHead, new THREE.OctahedronGeometry(0.018), ice, [x, y, z]);
  }
  const mistMat = new THREE.MeshBasicMaterial({ color: 0xbfe9ff, transparent: true, opacity: 0.3, depthWrite: false, toneMapped: false });
  const mist = [];
  for (let k = 0; k < 5; k++) {
    const p = add(antiHead, new THREE.SphereGeometry(0.035, 8, 6), mistMat);
    p.userData.phase = k / 5;
    p.userData.x = -0.1 + 0.05 * k;
    mist.push(p);
  }

  // The tiny cavity between the heads, and its particle
  for (const s of [-1, 1]) {
    rod(g, [s * 0.13, 0.99, 0.05], [s * 0.13, 1.28, 0.05], 0.012, m.stainless, 6);
    add(g, new THREE.TorusGeometry(0.045, 0.012, 4, 14), m.anodized, [s * 0.13, 1.32, 0.05], [0, Math.PI / 2, 0]);
    add(g, new THREE.CircleGeometry(0.04, 14), m.mirror, [s * 0.122, 1.32, 0.05], [0, -s * Math.PI / 2, 0]);
  }
  const bead = add(g, new THREE.SphereGeometry(0.02, 12, 8), m.bead, [0, 1.32, 0.05]);
  const beadHome = new THREE.Vector3(0, 1.32, 0.05);
  const beams = [];
  for (const s of [-1, 1]) {
    const from = new THREE.Vector3(s * 0.161, 1.34, 0.08);
    const beam = rod(g, from.toArray(), beadHome.toArray(), 0.01, s < 0 ? redBeam : blueBeam, 6);
    beams.push(beam);
  }

  // the yoke, necks, heads, mirrors and beams on a swivel: state.swap (radians) carries the heads
  // round each other (each head turning back, so that it still faces forward); at π they have
  // swapped sides
  const swivel = new THREE.Group();
  swivel.name = 'swivel';
  for (const c of g.children.slice(nSwivel).filter(c => c !== bead)) swivel.add(c);
  g.add(swivel);
  // the top half (coat, heads, cavity) on a turntable of its own: state.spin (radians) turns it and
  // state.top (0 to 1) is its size, for the top half alone to vanish and reappear
  const upper = new THREE.Group();
  upper.name = 'top-half';
  for (const c of g.children.slice(nLower)) upper.add(c);
  g.add(upper);
  // (no rotors: they travel by quantum jumps: see ux/robot.js)
  const state = { beams: 0, entangle: 0.15, spin: 0, swap: 0, top: 1 };
  // each head answers to its own name when the pointer is over it (ux/robot.js)
  g.userData.heads = [
    { name: 'Anti', object: antiHead, colour: '#ff5a64', note: 'the red one: red-detuned, anti-Stokes, cools (and freezes)' },
    { name: 'Stokes', object: stokesHead, colour: '#6f9bff', note: 'the blue one: blue-detuned, Stokes, heats (and melts)' },
  ];
  return finish(g, 'Anti & Stokes', 1.75, (t) => {
    // the fire licks and flickers, embers rise and fade, and drops run down Stokes's head
    tongues.forEach((tg, i) => {
      const f = 0.75 + 0.25 * Math.sin(13 * t + tg.userData.phase) * Math.sin(7.3 * t + 2 * tg.userData.phase);
      tg.scale.set(0.9 + 0.15 * Math.sin(9 * t + i), f * (1 + 0.15 * Math.sin(17 * t + i)), 0.9 + 0.15 * Math.cos(11 * t + i));
      tg.rotation.z = 0.12 * Math.sin(5 * t + tg.userData.phase);
      tg.rotation.x = 0.1 * Math.sin(4.3 * t + 2 * tg.userData.phase);
    });
    embers.forEach((e) => {
      const u = (t * 0.7 + e.userData.phase) % 1;
      e.position.set(0.04 * Math.sin(9 * u + 6 * e.userData.phase), 0.08 + 0.3 * u, 0.03 * Math.cos(7 * u + 5 * e.userData.phase));
      e.scale.setScalar(1.2 * (1 - u));
    });
    drips.forEach((d) => {
      const u = (t * 0.45 + d.userData.phase) % 1;
      const a = d.userData.angle;
      // over the head's front to its chin, then falling
      const yHead = 0.3 - 0.28 * Math.min(1, u / 0.7);
      const fall = u > 0.7 ? (u - 0.7) / 0.3 : 0;
      d.position.set(0.16 * Math.sin(a) * 1.05, yHead - 0.25 * fall * fall, 0.155 * Math.cos(a) * 0.95 + 0.01);
      d.visible = u < 0.98;
    });
    mist.forEach((p) => {
      const u = (t * 0.25 + p.userData.phase) % 1;
      p.position.set(p.userData.x + 0.03 * Math.sin(3 * t + 7 * p.userData.phase), 0.06 - 0.45 * u, 0.12 + 0.05 * u);
      p.scale.setScalar(0.6 + 1.4 * u);
      p.material.opacity = 0.3;
      p.visible = true;
    });
    mistMat.opacity = 0.22;
    // two modes at nearby frequencies: the particle draws a slowly turning Lissajous figure
    bead.position.set(beadHome.x, beadHome.y + 0.018 * Math.sin(TAU * 0.9 * t), beadHome.z + 0.018 * Math.sin(TAU * 1.05 * t + 0.6));
    bead.material.emissiveIntensity = 4.0 + 6.0 * state.beams;
    antiHead.rotation.y = 0.25 + 0.08 * Math.sin(0.5 * t);
    stokesHead.rotation.y = -0.25 - 0.15 * Math.sin(1.3 * t);
    stokesHead.position.y = 1.22 + 0.012 * Math.abs(Math.sin(3.1 * t));
    const blinkA = (t % 5.0) < 0.15 ? 0.2 : 1;
    const blinkS = (t % 2.3) < 0.1 ? 0.15 : 1;
    for (const e of antiEyes) e.scale.y = blinkA;
    for (const e of stokesEyes) e.scale.y = blinkS;
    redBeam.emissiveIntensity = 3.0 * state.beams;
    blueBeam.emissiveIntensity = 3.0 * state.beams;
    redBeam.opacity = blueBeam.opacity = Math.min(1, state.beams * 1.5);
    for (const beam of beams) beam.visible = state.beams > 0.02;
    bar.scale.x = Math.max(0.02, Math.min(1, state.entangle));
    upper.rotation.y = state.spin;
    // it shrinks to, and grows from, the top of the wheel housing (y = 0.32)
    const top = Math.max(1e-3, state.top ?? 1);
    upper.scale.setScalar(top);
    upper.position.y = 0.32 * (1 - top);
    swivel.rotation.y = state.swap || 0;
    for (const h of heads) h.rotation.y = -(state.swap || 0);
  }, state);
}

/**
 * 'Nyx', the night owl of the dark-focus lab: a robot owl perched on an optical post, who prefers
 * the dark. Each eye is a little optical bottle seen end on: a bright crimson ring of 780 nm light
 * round a dark core, with a glass bead held in the middle, as in the lab. The wings are two
 * spatial light modulators whose phase gratings can be turned, a pair of laser goggles is pushed
 * up on the forehead, and a crimson bow tie finishes the look.
 * About 1.65 units tall. tick(t) blinks, swivels the head and ruffles the wings;
 * state.flap (0 to 1) beats the wings, state.turn (radians) turns the head, state.phase (0 to 1)
 * turns the wing gratings through half a turn, and state.core (0 to 1) is how bright the centre of
 * each eye is (0 when the phase is right and the core is dark).
 */
/** Nyx's perch, into `parent`: a post holder on its base, a post and a T-bar (0.7 tall). */
export function buildOwlPerch(parent, m) {
  add(parent, new THREE.CylinderGeometry(0.22, 0.24, 0.06, 20), m.anodized, [0, 0.03, 0]);
  add(parent, new THREE.CylinderGeometry(0.085, 0.085, 0.3, 14), m.anodized, [0, 0.21, 0]);
  add(parent, new THREE.CylinderGeometry(0.028, 0.028, 0.1, 8), m.brass, [0.1, 0.3, 0], [0, 0, Math.PI / 2]);
  add(parent, new THREE.CylinderGeometry(0.05, 0.05, 0.28, 12), m.stainless, [0, 0.5, 0]);
  add(parent, new THREE.CylinderGeometry(0.04, 0.04, 0.56, 12), m.stainless, [0, 0.66, 0], [0, 0, Math.PI / 2]);
  return parent;
}

export function createNightOwlBot(mats = {}) {
  const m = createRobotMaterials(mats);
  const navy = std(0x26304a, 0.35, 0.42);
  const navyLight = std(0x3a4868, 0.3, 0.45);
  const crimson = std(0xb0203c, 0.2, 0.4);
  const ring = glow(0xff2a4a, 2.6);
  const core = glow(0xff2a4a, 0.0);
  const g = new THREE.Group();

  // The perch: a post holder on its base, a post, and a T-bar to grip; a group of its own, which
  // stays behind when Nyx flies (on the bench a perch rises out of the table for him instead)
  const perch = new THREE.Group();
  perch.name = 'perch';
  g.add(perch);
  buildOwlPerch(perch, m);
  g.userData.perch = perch;
  // the talons, on the T-bar: they go with Nyx
  for (const s of [-1, 1]) {
    for (let k = -1; k <= 1; k++) {
      add(g, new THREE.ConeGeometry(0.022, 0.09, 6), m.brass, [s * 0.11 + 0.035 * k, 0.65, 0.05], [1.9, 0, 0.25 * k]);
    }
  }

  // Body: a navy egg with a white lab-coat front and a crimson bow tie
  const bodyProfile = [[0, 0.66], [0.16, 0.68], [0.27, 0.76], [0.31, 0.88], [0.29, 1.02], [0.22, 1.13], [0, 1.17]]
    .map(([r, y]) => new THREE.Vector2(r, y));
  add(g, new THREE.LatheGeometry(bodyProfile, 22), navy);
  add(g, new THREE.SphereGeometry(0.25, 18, 12), m.coat, [0, 0.9, 0.12], null, [0.84, 1.0, 0.8]);
  for (let k = 0; k < 4; k++) {
    add(g, new THREE.TorusGeometry(0.05, 0.011, 4, 10, Math.PI), navyLight, [0, 0.8 + 0.06 * k, 0.315 - 0.01 * Math.abs(k - 1.5)], [-0.15, 0, Math.PI]);
  }
  for (const s of [-1, 1]) {
    add(g, new THREE.ConeGeometry(0.05, 0.1, 8), crimson, [s * 0.05, 1.1, 0.25], [0, 0, -s * Math.PI / 2]);
  }
  add(g, new THREE.SphereGeometry(0.025, 8, 6), crimson, [0, 1.1, 0.255]);

  // Wings: two spatial light modulators on the shoulders, each with a turnable phase grating
  const wings = [];
  const gratings = [];
  for (const s of [-1, 1]) {
    const wing = new THREE.Group();
    wing.position.set(s * 0.27, 1.04, 0);
    g.add(wing);
    add(wing, new THREE.BoxGeometry(0.05, 0.46, 0.3), m.anodized, [s * 0.04, -0.2, 0], [0, 0, s * 0.12]);
    const grating = new THREE.Group();
    grating.position.set(s * 0.072, -0.21, 0);
    grating.rotation.z = s * 0.12;
    wing.add(grating);
    for (let k = -3; k <= 3; k++) {
      add(grating, new THREE.BoxGeometry(0.006, 0.05, 0.24), k % 2 ? m.paper : navyLight, [0, 0.055 * k, 0]);
    }
    add(wing, new THREE.SphereGeometry(0.018, 8, 6), m.ledRed, [s * 0.07, -0.02, 0.12]);
    wings.push(wing);
    gratings.push(grating);
  }

  // Head: a turnable navy sphere with bottle-beam eyes, a brass beak, ear tufts and goggles
  const head = new THREE.Group();
  head.position.y = 1.15;
  g.add(head);
  add(head, new THREE.SphereGeometry(0.27, 22, 16), navy, [0, 0.2, 0], null, [1.12, 0.95, 1]);
  add(head, new THREE.SphereGeometry(0.22, 18, 12), navyLight, [0, 0.19, 0.1], null, [1.2, 0.9, 0.7]);
  const eyes = [];
  for (const s of [-1, 1]) {
    const eye = new THREE.Group();
    eye.position.set(s * 0.115, 0.21, 0.245);
    eye.rotation.y = s * 0.28;
    head.add(eye);
    add(eye, new THREE.CircleGeometry(0.098, 20), m.screen);
    add(eye, new THREE.TorusGeometry(0.066, 0.02, 6, 22), ring, [0, 0, 0.006]);
    add(eye, new THREE.CircleGeometry(0.044, 16), core, [0, 0, 0.004]);
    add(eye, new THREE.SphereGeometry(0.016, 10, 8), m.bead, [0, 0, 0.014]);
    eyes.push(eye);
  }
  add(head, new THREE.ConeGeometry(0.04, 0.11, 8), m.brass, [0, 0.11, 0.29], [Math.PI / 2 + 0.5, 0, 0]);
  for (const s of [-1, 1]) {
    add(head, new THREE.ConeGeometry(0.075, 0.26, 8), navyLight, [s * 0.22, 0.47, 0.02], [0, 0, -s * 0.5]);
  }
  const visorArc = 2.2;
  add(head, new THREE.CylinderGeometry(0.255, 0.28, 0.085, 20, 1, true, -visorArc / 2, visorArc), m.goggle,
    [0, 0.37, -0.02], [-0.45, 0, 0], [1.1, 1, 1]);
  add(head, arcTorus(0.27, 0.014, Math.PI * 2 - visorArc, Math.PI), m.rubber, [0, 0.35, -0.04], [-0.45, 0, 0], [1.1, 1, 1]);

  // state.flap (0 to 1) beats the wings; state.spread (0 to 1) holds them out, as an owl glides
  // (no rotors: an owl flies on its wings)
  // state.beat is the wingbeat's angular frequency (rad/s) and state.lift (0 to 1) how high a beat
  // lifts the wings, for a slow, showy flap
  const state = { flap: 0, spread: 0, turn: 0, phase: 0, core: 0, beat: 9, lift: 0 };
  return finish(g, 'Nyx', 1.65, (t) => {
    head.rotation.y = state.turn + 0.18 * Math.sin(0.45 * t);
    head.rotation.z = 0.06 * Math.sin(0.7 * t + 1);
    const beat = state.flap * (0.9 + 0.75 * Math.min(1, Math.max(0, state.lift))) * (0.5 + 0.5 * Math.sin((state.beat || 9) * t));
    const spread = 1.25 * Math.min(1, Math.max(0, state.spread));
    wings.forEach((wing, i) => { wing.rotation.z = (i ? 1 : -1) * (Math.max(beat, spread) + 0.04 * Math.sin(1.3 * t)); });
    gratings.forEach((gr, i) => { gr.rotation.x = Math.PI * state.phase * (i ? 1 : -1); });
    const blink = (t % 3.7) < 0.14 ? 0.12 : 1;
    for (const eye of eyes) eye.scale.y = blink;
    core.emissiveIntensity = 3.0 * state.core;
    ring.emissiveIntensity = 2.2 + 0.6 * Math.sin(2.1 * t);
  }, state);
}

/** The builders by key, for a lab's options panel or a test that walks them all */
export const LAB_ROBOTS = {
  goggleBot: createGoggleBot,
  gantryBot: createGantryBot,
  quadBot: createQuadrupoleBot,
  spiderBot: createSpiderBot,
  twinToneBot: createTwinToneBot,
  nightOwlBot: createNightOwlBot,
};

/** The robot that guides each lab */
export const LAB_ROBOT_FOR = {
  free_space_tweezer: 'goggleBot',
  coherent_scattering_cavity: 'gantryBot',
  paul_trap: 'quadBot',
  magnetic_trap: 'spiderBot',
  two_tone_entanglement: 'twinToneBot',
  dark_focus_tweezer: 'nightOwlBot',
};
