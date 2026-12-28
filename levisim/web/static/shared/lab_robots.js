/**
 * Friendly robot lab workers for the levisim web labs: six optional set-dressing characters
 * that can stand on the optical table (top face at y = 0, about 17 x 9 units) or on the floor.
 *
 * Each builder returns a THREE.Group with its feet at y = 0, facing +z, and an animation hook
 * group.userData.tick(t) taking the time in seconds. The builders use only three.js core
 * (primitives, LatheGeometry, TubeGeometry, standard and physical materials) and use
 * shared finishes so the shelf can batch stationary parts.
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
 * the phase) without knowing how the robot is built. The tracker, optical
 * effects and articulated parts are driven by that same state.
 */
import * as THREE from 'three';
import { thermalEffects } from './twin_thermal.js';
import { quantumSparkle } from './quantum_jump.js';
import { plume } from './robot_flame.js';
import { RoundedBoxGeometry } from 'three/addons/geometries/RoundedBoxGeometry.js';

// Soft eyelids with a longer opening stroke. Offset each character's cycle.
function lid(t, period, phase) {
  const u = ((t + phase) % period) / 0.22;
  if (u >= 1) return 1;
  const x = u < .4 ? u/.4 : (1-u)/.6;
  return 1 - .88*x*x*(3-2*x);
}

function rim(parent, mat, r, wire, x,y,z, axis = 'z') {
  const rot = axis === 'x' ? [0,Math.PI/2,0] : axis === 'y' ? [Math.PI/2,0,0] : null;
  return add(parent,new THREE.TorusGeometry(r,wire,6,28),mat,[x,y,z],rot);
}

function bolt(parent, mat, x,y,z, r=.013) {
  return add(parent,new THREE.CylinderGeometry(r,r,.012,6),mat,[x,y,z],[Math.PI/2,0,0]);
}


// Enamel nameplates, with the same proportions and lettering as the rover.
function badge(parent, text, accent, width, x, y, z) {
  if (typeof document === 'undefined') return;
  const canvas = document.createElement('canvas');
  canvas.width = 512;
  canvas.height = 144;
  const ctx = canvas.getContext?.('2d');
  if (!ctx?.fillText) return;
  ctx.fillStyle = '#12263f';
  ctx.fillRect(0,0,512,144);
  ctx.fillStyle = accent;
  ctx.fillRect(0,0,24,144);
  ctx.fillStyle = 'white';
  ctx.textAlign = 'center';
  ctx.font = 'bold 104px sans-serif';
  ctx.fillText(text,268,110,430);
  const map = new THREE.CanvasTexture(canvas);
  map.colorSpace = THREE.SRGBColorSpace;
  add(parent,new THREE.PlaneGeometry(width,width*144/512),new THREE.MeshBasicMaterial({map}),[x,y,z]);
}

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
  let last = 0, angle = 0;
  group.userData.tick = rotors ? (t) => {
    tick(t);
    // the rotors: out and level by state.rotors = 1, spinning once they are mostly out
    const u = Math.min(1, Math.max(0, state.rotors));
    rotors.rig.visible = u > 0.01;
    const spin = smoothstep((u - 0.6) / 0.4);
    angle += spin * 47 * Math.max(0, Math.min(.05, t - last));
    last = t;
    for (const { hinge, propeller } of rotors.arms) {
      hinge.rotation.z = -1.45 * (1 - smoothstep(u));
      hinge.scale.setScalar(0.25 + 0.75 * smoothstep(u));
      propeller.rotation.y = angle;
    }
    rotors.blur.opacity = 0.28 * spin;
  } : tick;
  group.userData.tick(0);
  return group;
}

// Signed travel along a closed belt. The bottom run moves backwards at
// ground speed and a turn in place drives the two sides in opposite directions.
function buildTrack(parent, m, side) {
  const x = side * .42, radius = .158, run = .62;
  const half = run + Math.PI * radius;
  const links = 40;
  const pitch = 2 * half / links;
  add(parent, new THREE.CapsuleGeometry(.152,run,5,16),m.rubber,[x,.17,0],[Math.PI/2,0,0],[.7,1,1]);
  const wheels = [-.31,0,.31].map(z => {
    const wheel = new THREE.Group();
    wheel.position.set(side*.54,.17,z);
    wheel.name = 'road-wheel';
    parent.add(wheel);
    add(wheel,new THREE.CylinderGeometry(.12,.12,.03,20),m.stainless,null,[0,0,Math.PI/2]);
    add(wheel,new THREE.CylinderGeometry(.045,.045,.04,8),m.anodized,[side*.02,0,0],[0,0,Math.PI/2]);
    for (let i=0;i<5;i++) {
      const a = i*TAU/5;
      add(wheel,new THREE.CylinderGeometry(.012,.012,.008,8),i ? m.anodized : m.brass,
        [side*.019,.083*Math.sin(a),.083*Math.cos(a)],[0,0,Math.PI/2]);
    }
    return wheel;
  });
  const belt = new THREE.InstancedMesh(new RoundedBoxGeometry(.226,.021,.042,1,.004),std(0xffffff,.48,.42),links);
  belt.name = 'track-links';
  belt.instanceMatrix.setUsage(THREE.DynamicDrawUsage);
  belt.position.set(x,.17,0);
  parent.add(belt);
  const pose = new THREE.Matrix4();
  for (let j=0;j<links;j++) belt.setColorAt(j,new THREE.Color(j%10===0 ? 0xb07c35 : j%2 ? 0x273141 : 0x425066));
  let last;
  return (distance,yaw) => {
    const offset = distance - x*yaw;
    if (offset === last) return;
    last = offset;
    for (let j=0;j<links;j++) {
      const u = THREE.MathUtils.euclideanModulo(offset+j*pitch,2*half);
      const sign = u < half ? 1 : -1;
      const d = u % half;
      const a = Math.max(0,d-run)/radius;
      const z = Math.min(d,run)-run/2 + radius*Math.sin(a);
      pose.makeRotationX(a+(sign < 0 ? Math.PI : 0));
      pose.setPosition(0,sign*radius*Math.cos(a),sign*z);
      belt.setMatrixAt(j,pose);
    }
    belt.instanceMatrix.needsUpdate = true;
    for (const wheel of wheels) wheel.rotation.x = offset/.12;
  };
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

  const tracks = [-1, 1].map(side => buildTrack(g, m, side));

  // Chassis with a levisim-blue stripe and two headlamps
  add(g, new THREE.BoxGeometry(0.6, 0.28, 0.8), m.shell, [0, 0.42, 0]);
  add(g, new THREE.BoxGeometry(0.62, 0.05, 0.82), m.trim, [0, 0.5, 0]);
  for (const s of [-1, 1]) {
    add(g, new THREE.CircleGeometry(0.045, 12), m.ledWhite, [s * 0.18, 0.4, 0.401]);
  }

  // Torso in a lab coat: blue shirt, red tie, buttons, a pocket with two pens and a name badge
  const coatProfile = [[0, 0.56], [0.3, 0.56], [0.31, 0.62], [0.29, 0.9], [0.24, 1.02], [0.12, 1.07], [0, 1.08]]
    .map(([r, y]) => new THREE.Vector2(r, y));
  add(g, new THREE.LatheGeometry(coatProfile, 48), m.coat);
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

  // Two rigid links per arm. Solve the elbow from the wrist each frame
  // so the forward kinematics of the stylus end exactly on the screen.
  const arm = (side) => {
    const shoulder = new THREE.Vector3(side*.31,.92,.02);
    add(g,new THREE.SphereGeometry(.072,12,8),m.stainless,shoulder.toArray());
    const elbow = new THREE.Group();
    elbow.name = 'rover-elbow';
    g.add(elbow);
    add(elbow,new THREE.SphereGeometry(.061,12,8),m.anodized);
    rim(elbow,m.brass,.044,.008,side*.039,0,0,'x');
    const hand = new THREE.Group();
    hand.name = 'rover-wrist';
    g.add(hand);
    add(hand,new THREE.SphereGeometry(.053,12,8),m.nickel);
    const link = (length,radius) => {
      const joint = new THREE.Group();
      g.add(joint);
      add(joint,new THREE.CylinderGeometry(radius,radius,length,12),m.shell,[0,length*.5,0]);
      for(const y of [.23,.76]) rim(joint,m.trim,radius,.006,0,y*length,0,'y');
      add(joint,new THREE.CylinderGeometry(.009,.009,length,8),m.brass,[side*radius,length*.5,0]);
      const dir = new THREE.Vector3();
      return (from,to) => {
        joint.position.copy(from);
        joint.quaternion.setFromUnitVectors(UP,dir.subVectors(to,from).normalize());
      };
    };
    const a = .346, b = .382;
    const upper = link(a,.041), lower = link(b,.035);
    const axis = new THREE.Vector3(), bend = new THREE.Vector3();
    return wrist => {
      axis.subVectors(wrist,shoulder);
      const d = axis.length();
      axis.normalize();
      const along = (a*a-b*b+d*d)/(2*d);
      bend.set(side,-.87,0);
      bend.addScaledVector(axis,-bend.dot(axis)).normalize();
      elbow.position.copy(shoulder).addScaledVector(axis,along).addScaledVector(bend,Math.sqrt(Math.max(0,a*a-along*along)));
      hand.position.copy(wrist);
      upper(shoulder,elbow.position);
      lower(elbow.position,wrist);
    };
  };
  const displayArm = arm(-1), pointerArm = arm(1);
  const driver = new THREE.Group();
  driver.name = 'alignment-pointer';
  const driverBase = new THREE.Quaternion().setFromUnitVectors(UP,new THREE.Vector3(0,-.3,1).normalize());
  add(driver,new THREE.CylinderGeometry(.034,.026,.128,10),m.anodizedRed,[0,.04,0]);
  rim(driver,m.brass,.028,.006,0,.097,0,'y');
  add(driver,new THREE.CylinderGeometry(.009,.009,.15,6),m.stainless,[0,.177,0]);
  add(driver,new THREE.SphereGeometry(.013,10,8),m.ledAmber,[0,.26,0]);
  g.add(driver);
  const card = new THREE.Group();
  card.name = 'beam-profiler';
  add(card,new RoundedBoxGeometry(.346,.235,.039,2,.017),m.nickel);
  add(card,new RoundedBoxGeometry(.32,.213,.023,2,.011),m.screen,[0,0,.017]);
  const grid = new THREE.MeshBasicMaterial({color:0x176577});
  for(let i=-3;i<=3;i++) add(card,new THREE.BoxGeometry(.002,.186,.002),grid,[i*.044,0,.03]);
  for(let j=-2;j<=2;j++) add(card,new THREE.BoxGeometry(.292,.002,.002),grid,[0,j*.042,.03]);
  const reticle = glow(0x56eafb,.88);
  rim(card,reticle,.047,.003,0,0,.031);
  const spot = new THREE.Group();
  spot.name = 'beam-centroid';
  add(spot,new THREE.CircleGeometry(.014,18),m.ledWhite);
  const halo = glow(0xff5d21,1);
  rim(spot,halo,.022,.006,0,0,0);
  card.add(spot);
  g.add(card);
  const wrist = new THREE.Vector3(), goal = new THREE.Vector3(), direction = new THREE.Vector3();
  const pointing = new THREE.Quaternion();
  const spin = new THREE.Quaternion();
  let drive = 0, previous = 0;
  pupil.userData.blink = true;
  // state.tweak (0 to 1) turns the driver faster and steadies the head on the job in hand;
  // state.thrust (0 to 1) fires the jets under her pack
  const state = { tweak:0, thrust:0, drive:0, steer:0, clearance:0, present:0, point:0, align:0, scan:0 };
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
  const nozzleGlow = glow(0x5edaff,0);
  for (const side of [-1,1]) {
    const x = side*.175, z = .14;
    add(g,new THREE.CylinderGeometry(.062,.076,.09,18),m.stainless,[x,.25,z]);
    add(g,new THREE.CylinderGeometry(.058,.087,.078,20),m.anodized,[x,.176,z]);
    rim(g,m.nickel,.084,.008,x,.14,z,'y');
    rim(g,nozzleGlow,.075,.007,x,.135,z,'y');
    const jet = plume('EXHAUST', side*1.73);
    jet.position.set(x,.138,z);
    jet.rotation.x = Math.PI;
    g.add(jet);
    jets.push(jet);
  }
  g.userData.jets = jets;
  return finish(g, 'Freida', 1.8, (t) => {
    for (const track of tracks) track(state.drive,state.steer);
    const th = Math.min(1, Math.max(0, state.thrust));
    nozzleGlow.emissiveIntensity = .1 + 3.8*th;
    jets.forEach((jet,i) => {
      const pulse = .96 + .055*Math.sin(37*t+i) + .045*Math.sin(23*t+4*i);
      const length = Math.min(.13 + state.clearance, (.13+.64*th)*pulse);
      jet.userData.burn(t,th,.35+.08*th,length);
    });
    head.rotation.y = (.34*Math.sin(.7*t)+.065*Math.sin(1.9*t)) * (1-.8*state.tweak);
    head.rotation.x = .055*Math.sin(1.4*t+.3) + .11*state.tweak;
    const {present,point,align,scan} = state;
    const sway = .028*Math.sin(2.7*scan)*present;
    card.position.set(-.37+.245*present,1.005+.082*present+sway,.447+.056*present);
    card.rotation.set(-.22+.055*present,.34-.47*present,(.05+.04*Math.sin(1.1*t))*(1-present));
    wrist.set(0,-.126,0).applyQuaternion(card.quaternion).add(card.position);
    displayArm(wrist);
    const offset = 1-present*align;
    spot.position.set(offset*(.068*present*Math.cos(scan*2.7)+.033),
      offset*.047*present*Math.sin(scan*3.8),.034);
    halo.color.setHex(align>.92 && present>.8 ? 0x21ff85 : 0xff5d21);
    reticle.emissiveIntensity = .55+1.6*align*present;
    goal.copy(spot.position);
    goal.z += .028;
    goal.applyQuaternion(card.quaternion).add(card.position);
    direction.set(-1,.37,-.34).normalize();
    pointing.setFromUnitVectors(UP,direction);
    driver.position.set(.36+.069*present,.7+.126*present,.48+.032*present);
    driver.position.lerp(goal.addScaledVector(direction,-.26),point);
    pointerArm(driver.position);
    head.rotation.x += .41*present;
    head.rotation.y = head.rotation.y*(1-present) + present*(-.18+spot.position.x);
    pupil.scale.y = lid(t,4.8,.8);
    drive += (3 + 9 * state.tweak) * Math.max(0, Math.min(.05, t - previous));
    previous = t;
    spin.setFromAxisAngle(UP, drive);
    driver.quaternion.copy(driverBase).slerp(pointing,point).multiply(spin);
    antennaLed.material.emissiveIntensity = .25 + 3.75*Math.pow(.5+.5*Math.cos(TAU*t/1.2),12);
    pupil.material.emissiveIntensity = 1.6 + 0.8 * Math.sin(2.2 * t);
    halo.emissiveIntensity = 1+.47*Math.sin(5*t);
  }, state);
}

/**
 * 'Ali', the alignment crane: a gantry on two post-and-holder legs with a yellow crossbeam,
 * a trolley with a screen face, a telescopic hoist and a two-finger gripper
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
  add(g, new RoundedBoxGeometry(2.7,.16,.2,2,.018), m.yellow, [0, 2.31, 0]);
  for (const s of [-1, 1]) {
    add(g, new THREE.BoxGeometry(0.04, 0.17, 0.21), m.rubber, [s * 1.36, 2.31, 0]);
    for (let i = 0; i < 4; i++) {
      add(g, new THREE.BoxGeometry(0.035, 0.2, 0.004), m.rubber, [s * (1.25 - i * 0.08), 2.31, 0.102], [0, 0, s * Math.PI / 4]);
    }
  }
  for (const z of [-0.07, 0.07]) {
    add(g, new THREE.CylinderGeometry(0.016, 0.016, 2.5, 6), m.stainless, [0, 2.4, z], [0, 0, Math.PI / 2]);
  }

  // Engraved travel scale and a vernier pointer on the carriage.
  for (let i=-18;i<=18;i++) {
    const h = i%5 ? .025 : .058;
    add(g,new THREE.BoxGeometry(.009,h,.006),m.anodized,[i*.05,2.38-h/2,.101]);
  }
  badge(g,'ALI','#ffbe1a',.26,-.82,2.283,.105);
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
  add(trolley, new RoundedBoxGeometry(.7,.5,.4,2,.053), m.shell, [0, 1.97, 0]);
  add(trolley, new RoundedBoxGeometry(.71,.04,.41,2,.018), m.trim, [0, 2.2, 0]);
  for (const z of [-0.135, 0.135]) add(trolley, new THREE.BoxGeometry(0.4, 0.26, 0.03), m.anodized, [0, 2.32, z]);
  for (const x of [-0.12, 0.12]) {
    add(trolley, new THREE.CylinderGeometry(0.045, 0.045, 0.06, 12), m.rubber, [x, 2.43, 0], [Math.PI / 2, 0, 0]);
    add(trolley, new THREE.CylinderGeometry(0.012, 0.012, 0.28, 6), m.stainless, [x, 2.43, 0], [Math.PI / 2, 0, 0]);
  }
  add(trolley, new RoundedBoxGeometry(.6,.4,.012,1,.006), m.screen, [0, 1.98, 0.201]);
  // A little LED face that rides the trolley. The curved lids can close
  // independently into a wink, or together in a laughing expression.
  const cheeks = glow(0xff646e, 1.15);
  const eyes = [-1,1].map(side => {
    const eye = add(trolley, new THREE.CapsuleGeometry(.027,.042,4,14), m.ledCyan);
    const lidArc = add(trolley, new THREE.TorusGeometry(.033,.009,6,16,Math.PI), m.ledCyan);
    eye.userData.blink = lidArc.userData.blink = true;
    for (let i=-1; i<=1; i++) {
      add(trolley,new THREE.CapsuleGeometry(.005,.017,3,6),cheeks,
        [side*.211+i*.018,1.959,.211],[0,0,-.32]);
    }
    return { eye, lidArc, side };
  });
  const mouth = add(trolley,new THREE.TorusGeometry(.073,.012,8,24,Math.PI),m.ledCyan);
  const mouthO = add(trolley,new THREE.TorusGeometry(.03,.01,8,20),m.ledCyan);
  mouthO.visible = false;
  for (const s of [-1, 1]) add(trolley, new THREE.BoxGeometry(0.04, 0.06, 0.24), m.rubber, [s * 0.36, 2.02, 0.08]);

  add(trolley,new THREE.ConeGeometry(.035,.061,3),m.ledRed,[0,2.383,.157]);
  for (const side of [-1,1]) {
    for (let i=0;i<4;i++) add(trolley,new THREE.BoxGeometry(.018,.014,.19),m.anodized,[side*.349,1.82+i*.033,-.024]);
  }
  // Telescopic hoist: the outer tube hangs from the trolley, the inner tube and gripper move
  add(trolley, new THREE.CylinderGeometry(0.06, 0.06, 0.45, 14), m.anodized, [0, 1.7, 0]);
  const hoist = new THREE.Group();
  hoist.name = 'measuring-head';
  trolley.add(hoist);
  const piston = add(hoist,new THREE.CylinderGeometry(.042,.042,1,12),m.stainless);
  // Side-mounted triangulation scanner. The visible beam goes from the
  // red lens to the moving reticle, never through the centre of the hoist.
  const emitter = new THREE.Group();
  emitter.name = 'laser-aperture';
  emitter.position.set(.224,-.196,.066);
  hoist.add(emitter);
  add(emitter,new THREE.CylinderGeometry(.047,.04,.109,16),m.anodized,[0,-.013,0]);
  rim(emitter,m.brass,.041,.008,0,-.055,0,'y');
  const laser = new THREE.MeshBasicMaterial({color:0xff1426,toneMapped:false});
  add(emitter,new THREE.CylinderGeometry(.031,.031,.013,16),laser,[0,-.071,0]);
  const probe = new THREE.Group();
  probe.name = 'range-finder';
  trolley.add(probe);
  const ray = add(probe,new THREE.CylinderGeometry(.005,.005,1,6),laser);
  ray.name = 'scan-ray';
  ray.userData.live = true;
  const halo = new THREE.MeshBasicMaterial({color:0xff1837,transparent:true,opacity:.18,depthWrite:false});
  const scatter = add(ray,new THREE.CylinderGeometry(.017,.017,1,8),halo);
  scatter.userData.emitter = ray.userData.emitter = true;
  const target = new THREE.Group();
  target.name = 'laser-reticle';
  probe.add(target);
  target.position.y = .012;
  for (let i=0;i<4;i++) {
    const a = i*Math.PI/2;
    add(target,arcTorus(.118,.006,.99,a+Math.PI/4),laser);
    add(target,new THREE.BoxGeometry(.091,.006,.009),laser,
      [.11*Math.cos(a),0,.11*Math.sin(a)],[0,-a,0]);
  }
  add(target,new THREE.SphereGeometry(.023,12,8),laser);
  rim(target,halo,.04,.015,0,0,0,'y');
  const source = new THREE.Vector3(), aim = new THREE.Vector3();
  const down = new THREE.Vector3(0,-1,0);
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

  // Ali: graduated columns, double roller bearings and a fluted chuck.
  for (const side of [-1,1]) {
    const x = side*1.15;
    for (const z of [-.25,.25]) {
      for (const y of [.1,.49,.54,2.08]) rim(g,m.brass,y<.55?.076:.048,.009,x,y,z,'y');
    }
    for (let k=0;k<12;k++) add(g,new THREE.BoxGeometry(k%3?.038:.068,.009,.008),
      m.anodized,[x,.66+k*.115,.295]);
    for (const y of [1.79,2.15]) bolt(trolley,m.stainless,side*.315,y,.2);
    rim(trolley,m.brass,.042,.009,side*.12,2.37,.157);
    bolt(trolley,m.stainless,side*.12,2.37,.161,.023);
    for (let k=0;k<3;k++) add(hoist,new THREE.BoxGeometry(.04,.012,.009),m.yellow,[side*.2,-.16-k*.035,.043]);
    bolt(hoist,m.stainless,side*.2,-.08,.044,.02);
  }
  for (let k=0;k<5;k++) rim(trolley,k%2?m.stainless:m.trim,.061,.009,0,1.49+k*.03,0,'y');
  rim(mount,m.brass,.124,.007,0,0,.066);
  // state.lower (0 to 1) runs the hoist down to set the optic on the table and parks the trolley;
  // Seven expressions, timed to the hoist's swing during the hangar show.
  const state = { lower:0, play:0, face:0, rail:0, showTime:0, probe:0, reading:0, travel:0 };
  g.userData.rotors = addRotors(g, m, { y: 2.42, len: 0.5, prop: 0.24,
    pivots: [[1.3, 0, 0.6], [1.3, 0, -0.6], [-1.3, 0, Math.PI - 0.6], [-1.3, 0, Math.PI + 0.6]] });
  return finish(g, 'Ali', 2.5, (t) => {
    const idle = 1 - state.lower;
    trolley.position.x = 0.55 * Math.sin(0.35 * t) * idle;
    const play = Math.min(1, Math.max(0, state.play));
    trolley.position.x = trolley.position.x * (1 - play) + play * 0.62 * Math.max(-1, Math.min(1, state.rail || 0));
    const bounce = .5 + .5*state.travel;
    const measuring = state.probe*play;
    const reading = Math.max(play,state.lower)*state.reading;
    const parked = 1.2 + .14*Math.sin(.9*t)*idle - .68*state.lower;
    hoist.position.y = parked*(1-play) + play*(1.31 + .11*state.travel) - measuring;
    piston.scale.y = 1.85-hoist.position.y;
    piston.position.y = piston.scale.y/2;
    probe.visible = reading > .025;
    probe.scale.setScalar(probe.visible ? 1 : .0001);
    if (probe.visible) {
      const sweep = .3*Math.sin(state.showTime*11)*(1-reading);
      target.position.x = -.108+sweep;
      target.position.z = .24+.054*Math.cos(state.showTime*6)*(1-reading);
      target.scale.setScalar(1.38-.63*reading);
      source.copy(emitter.position);
      source.y += hoist.position.y;
      aim.subVectors(target.position,source);
      ray.scale.y = aim.length()-.077;
      aim.normalize();
      emitter.quaternion.setFromUnitVectors(down,aim);
      ray.position.copy(source).addScaledVector(aim,.077+.5*ray.scale.y);
      ray.quaternion.copy(emitter.quaternion);
      halo.opacity = .1+.22*reading;
    }
    coil.position.y = 1.9;
    coil.scale.y = 1.9 - hoist.position.y - 0.04;
    reflector.rotation.y = 4.0 * t;
    const open = lid(t,4,.15);
    const lead = .026*Math.cos(.35*t)*idle;
    mount.rotation.y = .35 + .08*Math.sin(.9*t)*idle*(1-reading) + .14*play*state.travel;
    hoist.rotation.z = lead * (.4 + .6*Math.sin(1.8*t)) * (1-play);
    trolley.rotation.z = -.009*Math.sin(.7*t)*idle;
    const face = Math.round(state.face) % 7;
    const beat = (state.showTime % 1.25) / 1.25;
    const emphasis = play * smoothstep(beat/.12) * smoothstep((1-beat)/.16);
    const surprise = face === 2 || face === 6;
    const joy = face === 3 || face === 5;
    const wink = face === 1 || face === 5;
    const glance = (1-play)*lead + play*.04*state.travel;
    const bob = play*(bounce-.5)*.042 - .025*reading;
    eyes.forEach(({ eye, lidArc, side }) => {
      const shut = (face === 3 || (wink && side < 0)) ? emphasis : 0;
      const squint = face === 4 && side > 0 ? emphasis : 0;
      const x = side*.117 + glance;
      const y = 2.024 + bob + emphasis*(face === 4 ? -.019*side : face === 6 ? .037 : 0);
      eye.position.set(x,y,.21);
      eye.scale.set(1 + .22*play*(1-bounce), open*(1-.68*squint)*(1-shut)*(1+.17*bob*20), 1);
      eye.visible = shut < .93;
      lidArc.position.set(x,y-.011,.213);
      lidArc.visible = shut > .3;
      lidArc.scale.set(shut,.77*shut,1);
    });
    cheeks.emissiveIntensity = .72 + (joy || wink ? 1.2*emphasis : .15*bounce*play);
    const round = surprise ? emphasis : 0;
    mouth.visible = round < .9;
    mouthO.visible = round > .1;
    mouth.position.set(glance*.45,1.944+bob*.6,.213);
    mouth.scale.set((1-round)*(1+(joy ? .3 : 0)*emphasis),.72+.32*emphasis,1);
    mouth.rotation.z = Math.PI + (wink ? .22 : face===4 ? -.32 : 0)*emphasis;
    mouthO.position.set(glance*.45,1.914+bob*.6,.213);
    mouthO.scale.set(round,round*(1+.32*bounce),1);
  }, state);
}

// Sweep a flexible cable along a continuously updated centreline. Retain a
// resting mesh and one dynamic buffer per arm, never a geometry per pose.
function flexibleCoax(parent, start, side, material) {
  const v = () => new THREE.Vector3();
  const end = v(), out = v(), tangent = v(), across = v(), normal = v();
  const exit = v();
  const back = v(), point = v(), prev = v(), next = v();
  const curve = new THREE.CubicBezierCurve3(start, exit, back, end);
  const segments = 28, sides = 8;
  const idle = new THREE.CylinderGeometry(.024,.024,1,sides,segments,true);
  const flex = idle.clone();
  for (const attr of [flex.attributes.position, flex.attributes.normal]) {
    attr.setUsage(THREE.DynamicDrawUsage);
  }
  const cable = add(parent, idle, material);
  cable.userData.live = true;
  cable.name = 'coax-cable';
  let resting = false;
  return (hand, dir, k) => {
    cable.geometry = k ? flex : idle;
    if (!k && resting) return;
    resting = !k;
    end.copy(hand);
    // Both end tangents are constrained. Vary their reach to preserve the
    // length of the coax as the loop changes from hanging to plugged in.
    const lift = smoothstep(k/.78);
    // Let the loop hang behind the wrist until the plug faces inward.
    const swing = Math.sin(Math.PI*lift);
    out.set(side*(.55-.2*lift+.5*swing), -1+.5*swing, -.52+.65*lift-.2*swing).normalize();
    const wristReach = .45+.35*lift+.15*swing;
    let lo = .04, hi = .95;
    for (let pass=0; pass<11; pass++) {
      const reach = (lo+hi)/2;
      exit.copy(start).addScaledVector(out,reach);
      back.copy(end).addScaledVector(dir,-reach*wristReach);
      let length = 0;
      prev.copy(start);
      for (let j=1; j<=14; j++) {
        curve.getPoint(j/14,point);
        length += prev.distanceTo(point);
        prev.copy(point);
      }
      if (length < .735) lo = reach;
      else hi = reach;
    }
    const geo = cable.geometry;
    const {position, normal: normals} = geo.attributes;
    across.set(0,0,1);
    for (let i=0; i<=segments; i++) {
      const u = i/segments;
      curve.getPoint(u,point);
      curve.getPoint(Math.max(0,u-.001),prev);
      curve.getPoint(Math.min(1,u+.001),next);
      tangent.subVectors(next,prev).normalize();
      normal.crossVectors(tangent,across).normalize();
      across.crossVectors(normal,tangent);
      for (let j=0; j<=sides; j++) {
        const a = -TAU*j/sides;
        const index = i*(sides+1)+j;
        next.copy(across).multiplyScalar(Math.cos(a)).addScaledVector(normal,Math.sin(a));
        normals.setXYZ(index,next.x,next.y,next.z);
        next.multiplyScalar(.024).add(point);
        position.setXYZ(index,next.x,next.y,next.z);
      }
    }
    position.needsUpdate = normals.needsUpdate = true;
    geo.computeBoundingBox();
    geo.computeBoundingSphere();
  };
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
    add(g, new THREE.CapsuleGeometry(.048,.86,5,28), gold, [x, 0.75, z]);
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
  // A sliding collar bridges the ceramic top plate and the tilting base.
  const neck = add(g, new THREE.CylinderGeometry(.098,.098,1,24), m.nickel);
  add(g, new THREE.CylinderGeometry(.14,.14,.02,28), navy, [0,1.27,0]);
  rim(g, gold, .132, .006, 0,1.28,0,'y');
  const head = new THREE.Group();
  head.name = 'rf-head';
  head.position.y = 1.26;
  g.add(head);
  add(head, new RoundedBoxGeometry(.58,.36,.4,2,.038), navy, [0, 0.2, 0]);
  add(head, new RoundedBoxGeometry(.6,.04,.42,2,.016), gold, [0, 0.02, 0]);
  add(head, new RoundedBoxGeometry(.48,.25,.012,2,.006), m.screen, [0, 0.21, 0.201]);
  const eyes = [];
  for (const s of [-1, 1]) {
    eyes.push(add(head, new THREE.CapsuleGeometry(0.025, 0.04, 3, 8), m.ledCyan, [s * 0.11, 0.26, 0.21]));
    eyes.at(-1).userData.blink = true;
  }
  add(head,new RoundedBoxGeometry(.5,.27,.014,2,.006),m.nickel,[0,.21,.197]);
  badge(head,'QUENTIN','#ffb800',.204,0,.057,.202);
  for (const side of [-1,1]) {
    for (const y of [.36,.383,1.117,1.14]) rim(g,m.nickel,.049,.005,.15*side,y,.15,'y');
    if (side>0) for (let i=0;i<3;i++) rim(head,m.nickel,.042,.005,0,.39+.016*i,-.02,'y');
    add(g,new RoundedBoxGeometry(.154,.038,.228,2,.016),navy,[side*.15,.019,.03]);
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
  dial.position.set(.3, .222, .012);
  dial.rotation.z = Math.PI / 2;
  head.add(dial);
  add(dial, new THREE.CylinderGeometry(0.07, 0.07, 0.04, 18), m.anodized);
  const pointer = add(dial, new THREE.BoxGeometry(0.012, 0.045, 0.06), gold, [0, -0.025, 0]);
  pointer.geometry.translate(0, 0, 0.02);
  // a BNC connector for a hat, with an LED on a whip antenna
  bncPlug(head, [0, 0.38, -0.02], [0, 1, 0], m);
  rod(head, [0.16, 0.38, -0.1], [0.22, 0.62, -0.12], 0.009, m.stainless, 6);
  const tip = add(head, new THREE.SphereGeometry(0.028, 10, 8), m.ledAmber, [0.222, 0.64, -0.12]);

  // The jack's local +Y axis points out of the head. Its open sleeve accepts
  // the entire nose of the plug before the nickel shoulders meet.
  const arms = [];
  for (const side of [-1, 1]) {
    const port = new THREE.Group();
    port.name = 'coax-socket';
    port.position.set(side * .29, .119, .125);
    port.rotation.z = -side * Math.PI / 2;
    head.add(port);
    const profile = [[.031,0],[.056,0],[.056,.011],[.046,.016],[.046,.053],
      [.049,.056],[.049,.062],[.032,.062],[.031,.059],[.031,0]];
    add(port, new THREE.LatheGeometry(profile.map(p => new THREE.Vector2(...p)), 32), m.nickel);
    add(port, new THREE.CircleGeometry(.031, 24), m.hole, [0,.002,0], [-Math.PI/2,0,0]);
    rim(port, gold, .04, .003, 0,.062,0,'y');
    rim(port, navy, .047, .003, 0,.023,0,'y');
    for (const z of [-.047,.047]) bolt(port, gold, 0,.04,z,.009);
    const spark = new THREE.Group();
    spark.position.y = .061;
    for (const r of [0, Math.PI/4, Math.PI/2, 3*Math.PI/4]) {
      add(spark, new THREE.BoxGeometry(.008,.008,.16), m.ledAmber, [0,0,0], [0,r,0]);
    }
    spark.visible = false;
    port.add(spark);

    const shoulder = new THREE.Vector3(side*.33,1.18,0);
    add(g, new THREE.CylinderGeometry(.043,.035,.048,16), navy, [side*.33,1.202,0]);
    rim(g, m.nickel, .035,.005, side*.33,1.183,0,'y');
    const home = new THREE.Vector3(side*.45,.60,.20);
    const down = new THREE.Vector3(side*.15,-1,.35).normalize();
    const plug = bncPlug(g, home.toArray(), down.toArray(), m);
    plug.name = 'coax-plug';
    for (let i=0; i<4; i++) rim(plug, m.anodizedRing, .046,.002, 0,.101+i*.012,0,'y');
    rim(plug, gold, .041,.004, 0,.158,0,'y');
    const wire = flexibleCoax(g, shoulder, side, m.cable);
    const inward = new THREE.Vector3();
    const direction = new THREE.Vector3();
    const hand = new THREE.Vector3();
    port.updateMatrix();
    const set = (k, shock, t) => {
      // Solve in the robot frame, so moving the model between the shelf
      // and portrait renderer can't displace the connection.
      const raise = smoothstep(k/.78);
      const insert = smoothstep((k-.78)/.22);
      inward.set(-side,0,0).applyQuaternion(head.quaternion);
      hand.copy(port.position).applyMatrix4(head.matrix)
        .addScaledVector(inward, -(.062 + .16 + .10*(1-insert)));
      hand.lerp(home, 1-raise);
      const swing = Math.sin(Math.PI*raise);
      hand.x += side*.16*swing;
      hand.z += .11*swing;
      // Roll the wrist forward on the way up. A planar turn folds the
      // cable back on itself halfway between the hanging and seated poses.
      direction.copy(down).lerp(inward, raise);
      direction.x -= side*.3*swing;
      direction.y += .55*swing;
      direction.z += swing;
      direction.normalize();
      plug.position.copy(hand);
      plug.quaternion.setFromUnitVectors(UP, direction);
      wire(hand, direction, k);
      spark.visible = insert > .97 && shock > .15 && Math.sin(60*t+side*3) > -.2;
      spark.rotation.y = 7*t;
      spark.scale.setScalar(.65 + shock);
    };
    arms.push(set);
  }

  // Four alternating RF lobes line up with the four trap rods. The small
  // travelling charges follow the field from the ceramic base to the return.
  const trap = new THREE.Group();
  trap.name = 'rf-levitation';
  g.add(trap);
  const polarities = [glow(0x20ddff,2),glow(0xa066ff,2)];
  const charges = [];
  for(let i=0;i<4;i++) {
    const a = (i+.5)*Math.PI/2;
    const field = polarities[i%2];
    const path = new THREE.CatmullRomCurve3(Array.from({length:29},(_,j) => {
      const u = j/28;
      const r = .212+.38*Math.sin(Math.PI*u);
      const angle = a+.14*Math.sin(2*Math.PI*u);
      return new THREE.Vector3(r*Math.cos(angle),.27-.248*u+.34*Math.sin(Math.PI*u)**2,r*Math.sin(angle));
    }));
    add(trap,new THREE.TubeGeometry(path,34,.009,6),field);
    const spark = add(trap,new THREE.SphereGeometry(.031,10,8),m.ledWhite);
    charges.push({path,spark});
    add(trap,arcTorus(.266,.014,1.35,a),field,[0,.012,0]);
  }
  const returning = new THREE.Group();
  trap.add(returning);
  rim(returning,polarities[0],.323,.009,0,0,0,'y');
  const arcs = new THREE.Group();
  trap.add(arcs);
  for (let i=0;i<4;i++) {
    const points = [];
    for(let j=0;j<=16;j++) {
      const u=j/16, a=i*Math.PI/2+.24*Math.sin(33*u)*Math.sin(Math.PI*u);
      const r=.266+.057*u+.041*Math.sin(49*u)*Math.sin(Math.PI*u);
      points.push([r*Math.sin(a),-u,r*Math.cos(a)]);
    }
    tube(arcs,points,.011,polarities[i%2],28);
  }
  trap.traverse(o => { if(o.isMesh) o.userData.emitter = true; });
  // state.plug (0 to 1) lifts his hands to the jacks on his head; state.shock (0 to 1) is the jolt when
  // they click in (eyes wide, mouth an O, sparks); state.lost (0 to 1) is how far his particle has got
  // away from him (out of the front of the trap, and back); state.sad (0 to 1) his frown
  const mouthO = add(head, new THREE.TorusGeometry(0.035, 0.009, 5, 16), m.ledCyan, [0, 0.14, 0.21]);
  mouthO.visible = false;
  const state = { charge:0, gap:0, rf: 0.4, show: 0, plug: 0, lost: 0, sad: 0, shock: 0 };
  const clamp01 = (v) => Math.min(1, Math.max(0, v));
  // Quentin: ceramic feedthroughs, RF dial graduations and heat sinks.
  for (const x of [-.15,.15]) for (const z of [-.15,.15]) {
    for (const y of [.32,1.18]) {
      add(g,new THREE.CylinderGeometry(.065,.065,.039,16),navy,[x,y,z]);
      rim(g,ceramic,.058,.009,x,y+(y<1?.019:-.019),z,'y');
    }
  }
  for (const side of [-1,1]) {
    for (const y of [.09,.32]) bolt(head,gold,.26*side,y,.2);
    for(let k=0;k<6;k++) add(head,new THREE.BoxGeometry(.012,.14,.01),m.screen,
      [.291*side,.2,-.16+.019*k]);
    for(let i=0;i<5;i++) {
      const a = (i+1)*.22*side;
      bolt(g,navy,.337*Math.sin(a),.269,.337*Math.cos(a),.009);
    }
  }
  rim(dial,gold,.068,.006,0,-.022,0,'y');
  for (let i=0;i<12;i++) add(dial,new THREE.BoxGeometry(.008,.005,.014),m.paper,
    [.055*Math.sin(i*TAU/12),-.023,.055*Math.cos(i*TAU/12)],[0,i*TAU/12,0]);
  return finish(g, 'Quentin', 1.9, (t) => {
    trap.visible = state.charge>.02;
    trap.scale.setScalar(trap.visible ? state.charge : .0001);
    // Expand beneath the feet only as fast as the surface falls away.
    trap.position.y = .27*(1-state.charge);
    if (trap.visible) {
      const depth = Math.min(.38,state.gap*.88);
      const phase = t*2.15;
      returning.position.y = .011-depth;
      arcs.position.y = .012;
      arcs.visible = depth>.02;
      arcs.scale.y = depth;
      arcs.rotation.y = phase+.055*Math.sin(31*phase);
      polarities[0].emissiveIntensity = 1.9+1.12*Math.sin(phase*7);
      polarities[1].emissiveIntensity = 3.8-polarities[0].emissiveIntensity;
      for(let i=0;i<4;i++) {
        const {path,spark} = charges[i];
        const u=(phase+i*.25)%1;
        path.getPoint(i%2 ? 1-u : u,spark.position);
      }
    }
    const rf = Math.min(1, Math.max(0, state.rf + state.charge*.6));
    const plug = clamp01(state.plug), lost = clamp01(state.lost), sad = clamp01(state.sad), shock = clamp01(state.shock);
    // secular motion: a slow ellipse; micromotion: a fast jiggle that grows with the drive
    const jig = .006+.016*rf+.009*state.show;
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
    // The head is free to move even while both plugs are seated.
    head.rotation.y = 0.18 * Math.sin(0.6 * t) * (1 - sad) * (1 - .55*plug);
    head.rotation.x = 0.16 * sad;
    head.rotation.z = 0.1 * sad + 0.05 * shock * Math.sin(47 * t);
    halo.scale.setScalar(1+.11*Math.sin(t*4.7)*rf);
    const blink = shock < .1 ? lid(t,3.9,.42) : 1;
    eyes.forEach((eye,i) => { eye.position.x = (i?.11:-.11)+.19*bead.position.x*(1-lost); });
    head.rotation.x += (.038+.024*Math.sin(t*1.9))*(1-plug);
    // Clear the lowest corner of the .6 x .42 base. Reserve the entire
    // roll excursion during the jolt so the collar doesn't chatter.
    const rise = .035 + .21*Math.sin(head.rotation.x) + .30*Math.sin(.1*sad) + .05*shock;
    head.position.y = 1.26 + rise;
    neck.scale.y = rise + .025;
    neck.position.y = 1.26 + neck.scale.y/2;
    for (const e of eyes) e.scale.set(1 + 0.6 * shock, (blink * (1 - 0.45 * sad)) * (1 + 1.1 * shock), 1);
    head.updateMatrix();
    for (const set of arms) set(plug, shock, t);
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
  rig.name = 'spider-body';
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
  rim(rig,m.nickel,.47,.008,0,bodyY+.035,0,'y');
  add(rig,new RoundedBoxGeometry(.24,.08,.025,2,.011),m.nickel,[0,.619,.482]);
  badge(rig,'MAGNUS','#4ec994',.219,0,.619,.496);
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
    add(rig, new RoundedBoxGeometry(.09,.11,.13,2,.012), m.stainless, [sx * (R - 0.1), armTop - 0.01, 0]);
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

  // The poles support an arched web. The fine strands bow between
  // radial supports and filings still travel from one pole to the other.
  const lines = [];
  const spokes = 8;
  const webNode = (i,f) => {
    const a = i*Math.PI/spokes;
    return new THREE.Vector3((R+.202*f*Math.sin(a))*Math.cos(a),
      armTop+.05+.567*f*Math.sin(a),-.052*Math.sin(a*f*Math.PI));
  };
  const filament = new THREE.MeshBasicMaterial({color:0x42ff93,transparent:true,
    opacity:.76,depthWrite:false,toneMapped:false});
  for(let i=1;i<spokes;i++) {
    const goal = webNode(i,1);
    rod(rig,[0,beadY,0],goal.toArray(),.0045,filament,5);
  }
  for(const f of [.28,.6,1]) {
    const nodes = [];
    for(let i=0;i<spokes;i++) {
      const start = webNode(i,f), end = webNode(i+1,f);
      const mid = start.clone().lerp(end,.5);
      mid.y -= .028*f;
      nodes.push(start,mid);
    }
    nodes.push(webNode(spokes,f));
    const curve = new THREE.CatmullRomCurve3(nodes,false,'catmullrom',.21);
    add(rig,new THREE.TubeGeometry(curve,48,.007,5),field);
    lines.push(curve);
  }
  const filings = [];
  for (let k = 0; k < 12; k++) {
    const f = add(rig, new THREE.BoxGeometry(0.045, 0.011, 0.011), iron);
    f.userData = { line: lines[k % 3], phase: k / 12 };
    filings.push(f);
  }

  // Enamel compass dial with a moving north pointer between the lenses.
  rod(rig,[0,bodyY,.38],[0,.78,.4],.035,m.stainless,10);
  const face = new THREE.Group();
  face.name = 'compass-face';
  face.position.set(0,.925,.446);
  face.scale.setScalar(1.32);
  rig.add(face);
  add(face,new THREE.CylinderGeometry(.16,.16,.05,36),m.brass,null,[Math.PI/2,0,0]);
  add(face,new THREE.CircleGeometry(.139,40),std(0x87b9ae,.29,.37),[0,0,.026]);
  rim(face,m.brass,.147,.014,0,0,.03);
  rim(face,m.stainless,.132,.004,0,0,.031);
  for(let j=0;j<32;j++) {
    const a = j*TAU/32;
    const r = j%4 ? .123 : .115;
    add(face,new THREE.BoxGeometry(j%4?.004:.008,j%4?.009:.022,.003),
      j===0?north:j===16?south:m.trim,[r*Math.sin(a),r*Math.cos(a),.029],[0,0,-a]);
  }
  // Eight optical eyes. Small peripheral lenses follow the big ones
  // with a slight delay, so a blink ripples out over the compass dial.
  const compassEyes = [];
  const onyx = new THREE.MeshPhysicalMaterial({color:0x02101b,roughness:.13,metalness:.28,clearcoat:1});
  const iris = glow(0x10ac82,.52);
  for(const side of [-1,1]) {
    for(const [x,y,r] of [[.046,.006,.029],[.089,.041,.013],[.059,.069,.015],[.027,.085,.011]]) {
      const eye = new THREE.Group();
      eye.name = 'compass-eye';
      eye.position.set(side*x,y,.035);
      face.add(eye);
      rim(eye,m.anodized,r,.003,0,0,0);
      add(eye,new THREE.SphereGeometry(r,16,12),onyx,null,null,[1,1,.68]);
      rim(eye,iris,r*.69,.0019,0,0,r*.47);
      add(eye,new THREE.CircleGeometry(r*.15,10),m.ledWhite,[-r*.29,r*.31,r*.65]);
      const primary = r>.02;
      if (primary) {
        eye.rotation.z = side*.24;
        // A sloping metal visor shades each of the two larger objectives.
        rod(face,[side*.019,.022,.053],[side*.075,.039,.049],.006,m.anodized,8);
      }
      compassEyes.push({eye,aspect:primary ? .78 : 1});
    }
    // Short, hooked mandibles flank the grille.
    const fang = new THREE.Group();
    fang.position.set(side*.062,-.058,.039);
    fang.rotation.z = -side*.43;
    face.add(fang);
    add(fang,new THREE.SphereGeometry(.014,10,8),m.brass);
    tube(fang,[[0,0,0],[.008*side,-.018,.01],[-.008*side,-.041,.018]],.007,m.anodized,9,6);
    add(fang,new THREE.ConeGeometry(.009,.034,7),m.nickel,[-side*.018,-.051,.018],[0,0,Math.PI-side*.8]);
  }
  for(let i=-2; i<=2; i++) {
    add(face,new THREE.BoxGeometry(.007,.018-.002*Math.abs(i),.006),
      m.screen,[i*.011,-.043-.001*i*i,.031]);
  }
  const needle = new THREE.Group();
  needle.name = 'north-pointer';
  needle.position.z = .044;
  face.add(needle);
  add(needle,new THREE.ConeGeometry(.011,.095,4),north,[0,.048,0],null,[1,1,.29]);
  add(needle,new THREE.ConeGeometry(.013,.031,4),south,[0,-.086,0],[0,0,Math.PI],[1,1,.28]);
  bolt(needle,m.brass,0,0,.003,.012);
  for (const side of [-1,1]) for (let j=0;j<8;j++)
    rim(rig,j===0||j===7?iron:m.brass,.087,.007,side*.27,1.04+j*.027,0,'y');

  // Six legs: optical-post femur and tibia, a post-clamp knee (red or blue), M6 cap-screw foot
  const legAngles = [50, 95, 140, -50, -95, -140].map((d) => (d * Math.PI) / 180);
  const legs = [];
  // Two rigid links per leg. Solve for the ankle instead of pitching
  // a fixed leg through the table. The foot stays level at contact.
  const hip = .44, thigh = Math.hypot(.42,.34), shin = Math.hypot(.28,bodyY+.27);
  const restHip = Math.atan2(.34,.42), restKnee = Math.atan2(-bodyY-.27,.28);
  const liftOrder = [0,.49,.25,.37,.13,.61];
  legAngles.forEach((phi,i) => {
    const leg = new THREE.Group(), knee = new THREE.Group(), ankle = new THREE.Group();
    leg.position.set(hip*Math.sin(phi),bodyY,hip*Math.cos(phi));
    leg.rotation.order = 'YXZ';
    leg.name = 'spider-hip';
    knee.name = 'spider-knee';
    ankle.name = 'spider-ankle';
    knee.position.set(.42,.34,0);
    ankle.position.set(.28,-bodyY-.27,0);
    rig.add(leg);
    leg.add(knee);
    knee.add(ankle);
    const paint = phi > 0 ? north : south;
    add(leg,new THREE.SphereGeometry(.075,10,6),m.trim);
    rod(leg,[0,0,0],[.42,.34,0],.048,m.stainless,10);
    add(knee,new RoundedBoxGeometry(.13,.13,.13,2,.021),paint,[0,0,0],[0,0,.3]);
    rim(knee,m.anodized,.052,.008,0,0,.07);
    bolt(knee,m.stainless,0,0,.076,.029);
    rod(knee,[0,0,0],[.28,-bodyY-.27,0],.042,m.stainless,10);
    // Each hose terminates in the rotating clamp, along with the piston.
    tube(leg,[[.015,.02,.04],[.21,.27,.056],[.42,.34,.045]],.012,paint,10,5);
    tube(knee,[[0,0,.045],[.09,-.10,.046],[.26,-.82,.035]],.012,paint,12,5);
    rod(knee,[.035,-.116,-.04],[.154,-.494,-.04],.029,m.anodizedRing,12);
    rod(knee,[.154,-.494,-.04],[.265,-.856,-.04],.016,m.nickel,10);
    add(ankle,new THREE.CylinderGeometry(.075,.075,.07,12),m.stainless,[0,-.035,0]);
    add(ankle,new THREE.CylinderGeometry(.077,.077,.025,12,1,true),m.anodizedRing,[0,-.03,0]);
    rim(ankle,m.brass,.061,.009,0,.006,0,'y');
    legs.push({leg,knee,ankle,yaw:phi-Math.PI/2});
  });

  // Levitation: glowing field lines that loop from his poles down to the surface below him and
  // back up, the same green as his own, which he rides on to travel (no rotors: he is a magnet).
  // state.lev (0 to 1) lights and fills them; state.levReach is how far below his feet the surface
  // is, in his own units (the loops stretch down to it)
  const levRig = new THREE.Group();
  levRig.name = 'levitation';
  // Keep the filaments green against bright walls. Only the pulse at the
  // base adds light to the surface underneath.
  const levMat = new THREE.MeshBasicMaterial({color:0x50ff94,transparent:true,opacity:0,
    fog:false,depthWrite:false,toneMapped:false});
  // Stretch the curved ribs and their scalloped cross-links, leaving the
  // imprint on the ground flat even several metres above the room floor.
  const web = new THREE.Group(), contact = new THREE.Group();
  contact.name = 'web-contact';
  levRig.add(web,contact);
  const strands = 10;
  const node = (i,t) => {
    const a = TAU*i/strands;
    const r = .15+.64*Math.sin(t*2.39);
    return new THREE.Vector3(r*Math.cos(a),-t,r*Math.sin(a));
  };
  for(let i=0;i<strands;i++) {
    const points = [0,.2,.4,.6,.8,1].map(t=>node(i,t));
    add(web,new THREE.TubeGeometry(new THREE.CatmullRomCurve3(points),20,.014,5),levMat);
    for(const t of [.2,.4,.6,.8,1]) {
      const a = node(i,t), b = node(i+1,t);
      const mid = a.clone().lerp(b,.5);
      mid.x *= .84;
      mid.z *= .84;
      mid.y += .08*t;
      add(web,new THREE.TubeGeometry(new THREE.QuadraticBezierCurve3(a,mid,b),8,.007,4),levMat);
    }
    const foot = node(i,1);
    rod(contact,[0,0,0],[foot.x,0,foot.z],.008,levMat,5);
  }
  const padMat = new THREE.MeshBasicMaterial({color:0x54ff9d,transparent:true,opacity:0,depthWrite:false,toneMapped:false,
    blending:THREE.AdditiveBlending,side:THREE.DoubleSide});
  const pad = add(contact,new THREE.RingGeometry(.28,.39,36),padMat,null,[-Math.PI/2,0,0]);
  rim(contact,levMat,.16,.01,0,0,0,'y');
  const emitterY = bodyY-.28;
  levRig.position.y = emitterY;
  levRig.visible = false;
  levRig.scale.setScalar(1e-4);   // unlit, it shrinks to a point, so that it counts in no measure of his size
  g.add(levRig);
  g.userData.levitation = levRig;

  // A turn is a sequence of alternating tripods, indexed by progress
  // rather than elapsed wall time. Reversing the sequence retraces it.
  const state = {walk:0, pivot:0, field:.6, lev:0, levReach:0, splay:0};
  const travelX = .245, travelZ = -.075;
  const stepCount = 10;
  const toe = new THREE.Vector3(), nextToe = new THREE.Vector3();
  function foothold(v,phi,step) {
    const progress = step<.6 ? 0 : step>stepCount-.6 ? 1 : smoothstep(step/stepCount);
    const angle = phi+state.pivot*progress;
    v.set(1.14*Math.sin(angle)+travelX*progress,.07,1.14*Math.cos(angle)+travelZ*progress);
  }
  g.userData.bead = bead;
  const pt = new THREE.Vector3(), ahead = new THREE.Vector3();
  return finish(g, 'Magnus', 1.9, (t) => {
    const walk = state.walk, progress = smoothstep(walk);
    const stride = walk*stepCount;
    const weight = Math.sin(Math.PI*progress);
    const yaw = state.pivot*progress;
    rig.rotation.y = yaw;
    rig.position.set(travelX*progress,.016*weight*Math.sin(TAU*stride),travelZ*progress);
    const sin = Math.sin(yaw), cos = Math.cos(yaw);
    legs.forEach(({leg,knee,ankle},i) => {
      const phase = i*2.39996;
      const phi = legAngles[i];
      const fold = smoothstep((state.splay-liftOrder[i])/.39);
      const curl = Math.sin(Math.PI*fold);
      let swivel = phi-Math.PI/2;
      let x = .7 - .09*curl - fold*(.034+.022*Math.sin(phase+2.6*t));
      let y = .07-bodyY + .052*curl + fold*(.34+.055*Math.sin(phase+2*t));
      if (walk>0) {
        const offset = (i%2)+.052*(i%3);
        const start = 2*Math.floor((stride-offset)/2)+offset;
        const swing = THREE.MathUtils.clamp((stride-start)/.84,0,1);
        // Foot targets live in the bench frame. Only the swinging foot
        // changes target. The other ankle solvers counter the body's turn.
        foothold(toe,phi,start-.58);
        foothold(nextToe,phi,start+1.42);
        toe.lerp(nextToe,smoothstep(swing)).sub(rig.position);
        const dx = cos*toe.x-sin*toe.z-leg.position.x;
        const dz = sin*toe.x+cos*toe.z-leg.position.z;
        x = Math.hypot(dx,dz);
        y = toe.y-bodyY+.135*Math.sin(Math.PI*swing)**2;
        swivel = Math.atan2(-dz,dx);
      }
      const bend = -Math.acos(THREE.MathUtils.clamp((x*x+y*y-thigh*thigh-shin*shin)/(2*thigh*shin),-1,1));
      const angle = Math.atan2(y,x)-Math.atan2(shin*Math.sin(bend),thigh+shin*Math.cos(bend));
      leg.rotation.y = swivel + .08*curl*Math.sign(swivel) + .065*fold*Math.sin(phase+1.6*t);
      leg.rotation.z = angle-restHip;
      knee.rotation.z = bend-(restKnee-restHip);
      ankle.rotation.z = -(leg.rotation.z+knee.rotation.z) + .33*fold;
    });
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
    needle.rotation.z = .17*Math.sin(1.3*t)+.038*Math.sin(3.9*t-.5)+.055*weight*Math.sin(9*t);
    for(let i=0;i<compassEyes.length;i++) {
      const {eye,aspect} = compassEyes[i];
      eye.scale.y = aspect*lid(t,3.8,.29-.035*(i%4));
    }
    iris.emissiveIntensity = .55+.72*state.lev+.22*Math.sin(3*t);
    filament.opacity = .58+.25*f;
    face.rotation.z = -.075*Math.sin(1.9*t)*state.lev;
    // levitating: the loops reach down to the surface, pulse, and turn slowly; his own field glows hard
    const lev = Math.min(1, Math.max(0, state.lev));
    levRig.visible = lev > 0.01;
    if (!levRig.visible) levRig.scale.setScalar(1e-4);
    else {
      // Counter the body's pitch so the bottom of the field stays horizontal.
      // Keep a small clearance above the lit surface to avoid z-fighting.
      const pitch = g.rotation.x;
      levRig.position.set(0,emitterY*Math.cos(pitch),-emitterY*Math.sin(pitch));
      levRig.rotation.set(-pitch,.6*t,0,'XYZ');
      const reach = emitterY + state.levReach - .014;
      const width = 1+.08*Math.sin(5*t);
      levRig.scale.set(width,1,width);
      web.scale.y = reach;
      contact.position.y = -reach;
      levMat.opacity = lev * (.73+.23*Math.sin(11*t));
      padMat.opacity = lev * (.35+.25*Math.sin(7*t+1));
      pad.scale.setScalar(1+.36*Math.sin(5*t));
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

  // A differential axle. The brass index lug makes the direction of roll legible.
  const wheels = [-1,1].map(side => {
    const wheel = new THREE.Group();
    wheel.name = 'photon-wheel';
    wheel.position.set(side*.36,.22,0);
    g.add(wheel);
    add(wheel,new THREE.CylinderGeometry(.22,.22,.1,32),m.rubber,null,[0,0,Math.PI/2]);
    add(wheel,new THREE.CylinderGeometry(.12,.12,.11,20),side<0 ? redShell : blueShell,
      [side*.005,0,0],[0,0,Math.PI/2]);
    add(wheel,new THREE.CylinderGeometry(.04,.04,.12,8),m.stainless,[side*.015,0,0],[0,0,Math.PI/2]);
    rim(wheel,m.stainless,.157,.012,side*.049,0,0,'x');
    rim(wheel,m.brass,.061,.008,side*.063,0,0,'x');
    for (let j=0;j<16;j++) {
      const a=j*TAU/16;
      add(wheel,new THREE.BoxGeometry(.012,.036,.018),j%8 ? m.anodizedRing : m.brass,
        [side*.052,.186*Math.cos(a),.186*Math.sin(a)],[a,0,0]);
      add(wheel,new THREE.BoxGeometry(.085,.01,.025),j%8 ? m.anodized : m.nickel,
        [0,.215*Math.cos(a),.215*Math.sin(a)],[a,0,0]);
    }
    return wheel;
  });
  add(g,new THREE.BoxGeometry(.56,.14,.3),m.anodized,[0,.28,0]);
  const nLower = g.children.length;   // the wheels and the axle housing; the rest turns as the top half

  // The shared lab coat, a split red/blue belt, and the entanglement display on the chest
  const coatProfile = [[0, 0.32], [0.34, 0.32], [0.35, 0.38], [0.32, 0.84], [0.2, 0.93], [0, 0.94]]
    .map(([r, y]) => new THREE.Vector2(r, y));
  add(g, new THREE.LatheGeometry(coatProfile, 48), m.coat);
  add(g, new THREE.CylinderGeometry(0.352, 0.352, 0.05, 20, 1, true, 0, Math.PI), blueShell, [0, 0.45, 0]);
  add(g, new THREE.CylinderGeometry(0.352, 0.352, 0.05, 20, 1, true, Math.PI, Math.PI), redShell, [0, 0.45, 0]);
  // A dark optical window with two fibre loops. Opposite pulses meet at
  // a faceted splitter. The lower bank still reads out entanglement.
  const pink = glow(0xff174a,1.3), cyan = glow(0x108fff,1.4);
  const windowFrame = new THREE.Group();
  windowFrame.name = 'entanglement-display';
  windowFrame.position.set(0,.672,.304);
  windowFrame.rotation.x = -.07;
  g.add(windowFrame);
  add(windowFrame,new RoundedBoxGeometry(.514,.315,.094,3,.046),m.nickel);
  add(windowFrame,new RoundedBoxGeometry(.482,.283,.052,3,.035),m.screen,[0,0,.03]);
  const pulses = [];
  for (const side of [-1,1]) {
    const light = side<0 ? pink : cyan;
    const orbit = new THREE.CatmullRomCurve3(Array.from({length:40},(_,i) => {
      const a = i*TAU/40;
      return new THREE.Vector3(side*(.098+.093*Math.cos(a)),.021+.075*Math.sin(a),
        .077+.016*side*Math.cos(a));
    }),true);
    add(windowFrame,new THREE.TubeGeometry(orbit,48,.012,8,true),m.anodizedRing);
    add(windowFrame,new THREE.TubeGeometry(orbit,48,.0065,6,true).translate(0,0,.009),light);
    const pulse = add(windowFrame,new THREE.SphereGeometry(.019,12,8),m.ledWhite);
    const packet = add(windowFrame,new THREE.SphereGeometry(.023,12,8),side<0 ? m.ledRed : m.ledCyan);
    packet.name='exchange-photon';
    packet.userData.live=true;
    const tail = new THREE.Group();
    windowFrame.add(tail);
    for(let i=0;i<5;i++) add(tail,new THREE.SphereGeometry(.011-.0015*i,8,6),side<0 ? m.ledRed : m.ledCyan,
      [0,-.021*(i+1),0]);
    pulses.push({pulse,orbit,packet,tail,side});
    // Jacketed feed lines run from the edge of the cavity to the shoulder.
    const wire = [[side*.223,.648,.302],[side*.31,.702,.23],[side*.316,.842,.127],[side*.27,.913,.05]];
    tube(g,wire,.019,m.anodized,18);
    tube(g,wire.map(([x,y,z])=>[x,y,z+.016]),.008,light,18);
    for(const y of [-.116,.116]) bolt(windowFrame,m.brass,side*.212,y,.058,.011);
    for(let i=0;i<5;i++) {
      const a=side*(1.09+.28*i);
      add(g,new THREE.BoxGeometry(.021,.164,.014),i%2 ? light : m.nickel,
        [.34*Math.sin(a),.661,.34*Math.cos(a)],[0,a,0]);
    }
  }
  const splitter = add(windowFrame,new THREE.OctahedronGeometry(.034),glow(0xb678ff,1),[0,.021,.108]);
  const bar = add(windowFrame,new THREE.BoxGeometry(.316,.012,.008),glow(0xb782ff,2),[-.158,-.093,.062]);
  bar.geometry.translate(.158,0,0);
  for(let i=0;i<13;i++) add(windowFrame,new THREE.BoxGeometry(.005,.015,.006),m.stainless,[-.158+i*.0263,-.115,.06]);
  rim(g,m.nickel,.347,.009,0,.413,0,'y');
  rim(g,m.nickel,.347,.009,0,.485,0,'y');
  rim(g,m.anodized,.318,.023,0,.835,0,'y');
  rim(g,m.brass,.271,.011,0,.885,0,'y');
  // Shoulder yoke and necks (from here to the cavity's beams, all on a swivel: see state.swap)
  const nSwivel = g.children.length;
  add(g, new RoundedBoxGeometry(.78,.07,.2,2,.022), m.stainless, [0, 0.96, 0]);
  const heads = [];
  for (const s of [-1, 1]) {
    rod(g, [s * 0.28, 0.98, 0], [s * 0.36, 1.2, 0], 0.035, s < 0 ? m.anodizedRed : m.trim, 8);
    const head = new THREE.Group();
    head.position.set(s * 0.38, 1.22, 0);
    g.add(head);
    heads.push(head);
    const pivot = s*.28;
    rim(g,m.brass,.044,.009,pivot,.964,.106);
    bolt(g,m.anodized,pivot,.964,.109,.025);
    for (let j=0;j<4;j++) rim(g,m.nickel,.036,.005,s*(.294+.014*j),1.02+.039*j,0,'y');
    badge(head,s<0?'ANTI':'STOKES',s<0?'#ff5542':'#42cdff',.119,0,.078,.137);
    // the heads keep their tones' colours, red for Anti and blue for Stokes; the frost on Anti and
    // the fire on Stokes say who is cold and who is hot (yes, the cold one is red: it confuses everyone)
    const shell = s < 0 ? redShell : blueShell;
    add(head, new THREE.CapsuleGeometry(.15,.06,8,28), shell, [0, 0.17, 0], [0, 0, Math.PI / 2], [1, 1.12, 1.05]);
    add(head, new RoundedBoxGeometry(.22,.13,.02,2,.009), m.screen, [0, 0.17, 0.152]);
    // Red and blue headsets with a shared silver brow and miniature cooling vents.
    add(head,new RoundedBoxGeometry(.255,.159,.02,2,.009),m.stainless,[0,.17,.139]);
    rim(head,m.stainless,.041,.006,-s*.219,.12,.03,'x');
    add(head,new THREE.CylinderGeometry(.072,.072,.046,18),m.anodized,[s*.183,.17,0],[0,0,Math.PI/2]);
    rim(head,m.stainless,.057,.007,s*.209,.17,0,'x');
    rim(head,s<0?m.ledRed:m.ledCyan,.038,.005,s*.21,.17,0,'x');
    for (let j=-2;j<=2;j++) add(head,new THREE.BoxGeometry(.011,.022,.014),m.screen,[j*.023,.073,.12]);
    // a lens on the inner cheek, aimed at the particle between the heads
    add(head, new THREE.CylinderGeometry(0.04, 0.04, 0.06, 12), m.anodized, [-s * 0.19, 0.12, 0.03], [0, 0, Math.PI / 2]);
    add(head, new THREE.CircleGeometry(0.03, 12), s < 0 ? m.ledRed : glow(0x3a6bff, 2.2), [-s * 0.221, 0.12, 0.03], [0, -s * Math.PI / 2, 0]);
  }
  const [antiHead, stokesHead] = heads;
  // Anti: calm half-closed eyes and a level mouth, and a snowflake antenna (it cools)
  const antiEyes = [];
  for (const dx of [-0.05, 0.05]) {
    antiEyes.push(add(antiHead, new THREE.CapsuleGeometry(0.014, 0.04, 2, 6), m.ledCyan, [dx, 0.185, 0.163], [0, 0, Math.PI / 2]));
    antiEyes.at(-1).userData.blink = true;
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
    stokesEyes.at(-1).userData.blink = true;
  }
  add(stokesHead, new THREE.TorusGeometry(0.03, 0.007, 4, 10, Math.PI), m.ledCyan, [0, 0.145, 0.163], [0, 0, Math.PI]);
  rod(stokesHead, [0, 0.33, 0], [0, 0.42, 0], 0.01, m.stainless, 6);
  // The heating side flares as the heads exchange places.
  const fire = plume('HEAT');
  fire.position.set(0,.405,0);
  stokesHead.add(fire);
  const burner = glow(0xff7025,2);
  rim(stokesHead,burner,.039,.009,0,.408,0,'y');
  const thermal = thermalEffects(antiHead,stokesHead);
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

  // The first half-spin carries the bridge. During the two short jumps
  // only the heads trade sockets. The emitter, yoke and chest stay put.
  const swivel = new THREE.Group(), bridge = new THREE.Group();
  swivel.name = 'swivel';
  bridge.name = 'cavity-bridge';
  for(const c of g.children.slice(nSwivel)) {
    if(heads.includes(c)) swivel.add(c);
    else if(c!==bead) bridge.add(c);
  }
  g.add(swivel,bridge);
  const upper = new THREE.Group();
  upper.name = 'top-half';
  for (const c of g.children.slice(nLower)) upper.add(c);
  g.add(upper);
  // (no rotors: they travel by quantum jumps: see ux/robot.js)
  const jumps = [-1,1].map(side=>quantumSparkle([side*.38,1.076,0],.326));
  g.add(...jumps);
  const state = { beams:0, entangle:.15, spin:0, swap:0, top:1, drive:0, steer:0, jump:0, exchange:0, pump:0 };
  // each head answers to its own name when the pointer is over it (ux/robot.js)
  g.userData.heads = [
    { name: 'Anti', object: antiHead, colour: '#ff5a64', note: 'the red one: red-detuned, anti-Stokes, cools (and freezes)' },
    { name: 'Stokes', object: stokesHead, colour: '#6f9bff', note: 'the blue one: blue-detuned, Stokes, heats (and melts)' },
  ];
  return finish(g, 'Anti & Stokes', 1.75, (t) => {
    for (const wheel of wheels) wheel.rotation.x = (state.drive-wheel.position.x*state.steer)/.22;
    const k = state.jump;
    for (const jump of jumps) jump.userData.set(k < .5 ? k*2 : Math.max(.001,k*2-1),k<.5);
    const pump = Math.max(state.beams,state.pump);
    const phase = (t*.65)%1;
    const exchange = state.exchange;
    const linked = Math.sin(Math.PI*exchange);
    for (const {pulse,orbit,packet,tail,side} of pulses) {
      orbit.getPoint(phase,pulse.position);
      pulse.position.z += .014;
      pulse.scale.setScalar(1-.8*linked);
      // The photon pair trades lobes, one over and one under the centre.
      const a = Math.PI*exchange;
      packet.position.set(side*.14*Math.cos(a),.018+side*.059*Math.sin(2*a),.114+side*.014*linked);
      packet.scale.setScalar(.52+.65*linked);
      tail.position.copy(packet.position);
      tail.rotation.z = Math.atan2(.14*side*Math.sin(a),.118*side*Math.cos(2*a));
      tail.scale.setScalar(Math.max(.001,linked*.67));
    }
    pink.color.setRGB(1-.99*exchange,.014+.16*exchange,.052+.948*exchange);
    cyan.color.setRGB(.01+.99*exchange,.174-.16*exchange,1-.948*exchange);
    splitter.rotation.y = 3*t;
    const coincidence = Math.pow(Math.sin(Math.PI*phase),24);
    splitter.material.emissiveIntensity = .7+4*coincidence;
    splitter.scale.setScalar(.78+.46*coincidence+linked);
    pink.emissiveIntensity = cyan.emissiveIntensity = .75+.5*pump+coincidence;
    const flare = .5+.5*Math.sin(6.7*t+.6*Math.sin(11*t));
    const heat = Math.max(linked,Math.abs(Math.sin(state.swap)));
    fire.userData.burn(t,1,.4+.06*heat,.365+.075*flare+.05*heat);
    burner.emissiveIntensity = 1.5+flare+heat;
    thermal(t,heat);
    // two modes at nearby frequencies: the particle draws a slowly turning Lissajous figure
    bead.position.set(beadHome.x, beadHome.y + 0.018 * Math.sin(TAU * 0.9 * t), beadHome.z + 0.018 * Math.sin(TAU * 1.05 * t + 0.6));
    bead.material.emissiveIntensity = 4.0 + 6.0 * state.beams;
    antiHead.rotation.y = 0.25 + 0.08 * Math.sin(0.5 * t);
    stokesHead.rotation.y = -0.25 - 0.15 * Math.sin(1.3 * t);
    stokesHead.position.y = 1.22 + 0.014 * Math.sin(3.1 * t)**2;
    antiHead.rotation.z = .075*Math.sin(t*1.3);
    stokesHead.rotation.z = -.085*Math.sin(t*1.3+.68);
    antiHead.position.y = 1.22+.009*Math.sin(t*2.3);
    const blinkA = lid(t,5,.32);
    const blinkS = lid(t,2.3,.75);
    for (const e of antiEyes) e.scale.y = blinkA;
    for (const e of stokesEyes) e.scale.y = blinkS;
    redBeam.emissiveIntensity = 3.0 * pump;
    blueBeam.emissiveIntensity = 3.0 * pump;
    redBeam.opacity = blueBeam.opacity = Math.min(1, pump * 1.5);
    for (const beam of beams) beam.visible = pump > 0.02;
    bar.scale.x = Math.max(0.02, Math.min(1, Math.max(state.entangle,state.pump*(.62+.35*coincidence))));
    upper.rotation.y = state.spin;
    bridge.rotation.y = .5*state.spin;
    swivel.rotation.y = state.swap;
    const headScale = Math.max(.001,state.top);
    for (const h of heads) {
      h.scale.setScalar(headScale);
      h.position.y += .17*(1-headScale);
      h.rotation.y -= state.swap;
    }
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
  rim(parent,m.nickel,.23,.006,0,.038,0,'y');
  for (let i=0;i<4;i++) rim(parent,m.brass,.085,.004,0,.23+.018*i,0,'y');
  add(parent,new RoundedBoxGeometry(.144,.052,.018,1,.007),m.nickel,[0,.159,.084]);
  badge(parent,'NYX','#ff3851',.131,0,.159,.094);
  return parent;
}

// Stamped scales. Each patch has a pressed centre rib, curved sides and a
// turned silver lip. Batch the rows per rigid body so no feather needs its
// own draw call. The surface function wraps the patch to the shell below.
function plumage(parent, build) {
  const positions = [], colors = [], indices = [];
  const sections = [0,.35,.62,.83,.93,1];
  const ribs = [-1,-.86,-.32,0,.32,.86,1];
  const n = ribs.length;
  const edge = new THREE.Color(0xa7bed8);
  build((tint, surface) => {
    const offset = positions.length/3;
    const metal = new THREE.Color(tint);
    sections.forEach((v,i) => {
      ribs.forEach((u,j) => {
        const relief = .012*v + .006*(1-u*u) + (u===0 ? .004 : 0) - (v===1 ? .002 : 0);
        const w = u * Math.sqrt(1 - .96*v**4);
        positions.push(...surface(w,v,relief));
        const shade = metal.clone().multiplyScalar((1-.26*Math.abs(u)) * (.45+.7*v));
        if (v===1 || Math.abs(u)===1) shade.lerp(edge,v===1 ? .6 : .16);
        colors.push(shade.r,shade.g,shade.b);
        if (i && j) {
          const k = offset + i*n + j;
          indices.push(k-n-1,k-1,k, k-n-1,k,k-n);
        }
      });
    });
  });
  const geo = new THREE.BufferGeometry();
  geo.setAttribute('position',new THREE.Float32BufferAttribute(positions,3));
  geo.setAttribute('color',new THREE.Float32BufferAttribute(colors,3));
  geo.setIndex(indices);
  geo.computeVertexNormals();
  const sheet = add(parent,geo,std(0xffffff,.57,.32,{ vertexColors:true, side:THREE.DoubleSide }));
  sheet.name = 'plumage';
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
  // Three articulated talons curl round each end of the perch.
  for (const side of [-1,1]) {
    for (let i=-1; i<=1; i++) {
      const x = side*.113+i*.042;
      add(g,new THREE.SphereGeometry(.023,10,7),m.nickel,[x,.711,.009]);
      tube(g,[[x,.715,.012],[x,.7,.048],[x,.658,.059],[x,.621,.032]],.013,m.brass,10,7);
      add(g,new THREE.ConeGeometry(.014,.046,8),m.anodized,[x,.614,.013],[-1.94,0,0]);
    }
  }

  // Staggered rows of silver breast feathers turn to blue-black around
  // the flanks. The tips stand proud of the row below, like scale mail.
  add(g,new THREE.SphereGeometry(1,36,24),navy,[0,.925,0],null,[.293,.245,.265]);
  plumage(g, feather => {
    for (let row=0; row<6; row++) {
      const count = [18,22,24,24,22,18][row];
      for (let i=0; i<count; i++) {
        const a = TAU*(i+(row%2)*.5)/count;
        const bib = Math.cos(a) > .48 + .048*row;
        const palette = bib ? [0x9db7cc,0xbbcbd9,0x829cb7] : [0x30415f,0x455775,0x202f4b];
        feather(palette[(row+i)%3],(u,v,relief) => {
          const phi = a + u*3.27/count;
          const y = 1.136-row*.063 - .104*v - .015*Math.cos(a);
          const width = Math.sqrt(Math.max(.04,1-((y-.925)/.245)**2));
          return [(.293*width+relief)*Math.sin(phi),y,(.265*width+relief)*Math.cos(phi)];
        });
      }
    }
  });
  // Small enamel bow and a captive brass fastener.
  for (const s of [-1,1]) {
    add(g,new THREE.ConeGeometry(.042,.091,12),crimson,[s*.047,1.078,.237],[0,0,s*Math.PI/2]);
  }
  bolt(g,m.brass,0,1.078,.273,.022);

  // Wings: two spatial light modulators on the shoulders, each with a turnable phase grating
  const wings = [];
  const gratings = [];
  for (const s of [-1, 1]) {
    const wing = new THREE.Group();
    wing.position.set(s * 0.27, 1.04, 0);
    g.add(wing);
    add(wing, new RoundedBoxGeometry(.05,.46,.3,2,.021), m.anodized, [s * 0.04, -0.2, 0], [0, 0, s * 0.12]);
    const grating = new THREE.Group();
    grating.position.set(s * 0.072, -0.21, 0);
    grating.rotation.z = s * 0.12;
    wing.add(grating);
    for (let k = -3; k <= 3; k++) {
      add(grating, new THREE.BoxGeometry(0.006, 0.05, 0.24), k % 2 ? m.paper : navyLight, [0, 0.055 * k, 0]);
    }
    add(wing, new THREE.SphereGeometry(0.018, 8, 6), m.ledRed, [s * 0.07, -0.02, 0.12]);
    // Rounded shoulder casings enclose the hinges above the feather roots.
    add(wing,new THREE.SphereGeometry(.097,20,12),navyLight,[s*.026,0,.067],null,[1,.9,1.48]);
    rim(wing,m.stainless,.039,.006,s*.048,.009,.199);
    // Tapered outer primaries frame the functional modulator instead of
    // covering its phase grating. The inner feathers fold against the bib.
    plumage(wing, feather => {
      for (let i=0; i<5; i++) {
        feather(i%2 ? 0x314569 : 0x18283f,(u,v,r) => [
          s*(.041+.054*v+r), .006-v*(.389+.031*i),
          .142-.062*i+.039*u-.082*v*v
        ]);
      }
      for (let row=0; row<3; row++) for (let i=0; i<3; i++) {
        feather([0x506480,0x2d4163,0x1c2f4b][row],(u,v,r) => {
          const a = (i-1)*.57+u*.31;
          const k = row*.087+v*(.155+.02*i);
          return [s*(.018+.056*k+.116*Math.sin(a)), .046-k+.026*Math.cos(a*2),
            .124+.061*Math.cos(a)+r-.114*k];
        });
      }
    });
    add(wing,new THREE.CylinderGeometry(.053,.053,.042,24),m.anodized,[s*.08,-.024,.074],[0,0,Math.PI/2]);
    rim(wing,m.brass,.044,.008,s*.103,-.024,.074,'x');
    bolt(wing,m.brass,s*.048,.009,.207,.018);
    wings.push(wing);
    gratings.push(grating);
  }

  // Wide facial discs with radiating metal vanes. The brow follows the
  // optics, leaving the red annulus and dark focal spot unobstructed.
  const neck = new THREE.Group();
  neck.name = 'owl-gimbal';
  neck.position.y = 1.354;
  neck.rotation.order = 'YXZ';
  g.add(neck);
  // A fixed-depth shell sits on the shoulders. The faceplate has its own
  // rotary bearing, so rolling the optics cannot extend or twist the neck.
  const shell = new THREE.Group();
  shell.name = 'owl-shell';
  neck.add(shell);
  add(shell,new THREE.SphereGeometry(.27,40,24),navy,null,null,[1.15,.94,1]);
  rim(shell,m.anodized,.226,.013,0,0,.131);
  rim(shell,m.brass,.215,.005,0,0,.149);
  const mask = new THREE.Group();
  mask.name = 'owl-faceplate';
  neck.add(mask);
  const head = new THREE.Group();
  mask.add(head);
  head.position.y = -.204;
  const tufts = [];
  for(const s of [-1,1]) {
    const ear = new THREE.Group();
    head.add(ear);
    ear.position.set(s*.174,.35,.102);
    tufts.push(ear);
    plumage(ear, feather => {
      for(let i=0;i<3;i++) feather([0x222f4f,0x455979,0x738caa][i],(u,v,r) => [
        s*(-.008+.023*i+.145*v+.062*u*(1-v)),
        .001+(.214-.044*i)*v-.036*u, -.008+.023*i-.175*v+r
      ]);
    });
  }
  for (const s of [-1,1]) {
    add(head,new THREE.SphereGeometry(.16,28,18),navyLight,[s*.128,.207,.147],null,[1,1.09,.65]);
  }
  plumage(head, feather => {
    for (const s of [-1,1]) {
      for (let i=-9; i<=9; i++) {
        const a = i*.215;
        feather(i%2 ? 0x7a90ad : 0xadbdd2,(u,v,r) => {
          const phi = a + u*.122;
          const radius = .104 + v*(.068+.022*Math.cos(a));
          return [s*(.119+radius*Math.cos(phi)),.212+radius*Math.sin(phi),
            .254-.075*v + r - .026*Math.cos(phi)];
        });
      }
      for (let i=0;i<3;i++) {
        feather([0x506786,0x2b3e5e,0x1e2b44][i],(u,v,r) => [
          s*(.007+v*(.204+.033*i)), .305+.017*i+.099*v+.022*u,
          .278-.17*v*v + r-.016*i
        ]);
      }
    }
  });
  const eyes = [];
  for (const s of [-1, 1]) {
    // The nested optical display blinks inside its rigid metal barrel.
    const barrel = new THREE.Group();
    barrel.position.set(s * .119, .21, .265);
    barrel.rotation.y = s * 0.28;
    head.add(barrel);
    rim(barrel,m.brass,.099,.009,0,0,.004);
    rim(barrel,m.stainless,.046,.004,0,0,.016);
    for (let j=0;j<8;j++) bolt(barrel,navy,.099*Math.sin(j*TAU/8),.099*Math.cos(j*TAU/8),.009,.005);
    const eye = new THREE.Group();
    barrel.add(eye);
    add(eye,new THREE.SphereGeometry(.009,8,6),m.ledWhite,[-.023,.021,.022]);
    add(eye, new THREE.CircleGeometry(.098,48), m.screen);
    add(eye, new THREE.TorusGeometry(.066,.019,10,48), ring, [0, 0, 0.006]);
    add(eye, new THREE.CircleGeometry(.044,40), core, [0, 0, 0.004]);
    add(eye, new THREE.SphereGeometry(0.016, 10, 8), m.bead, [0, 0, 0.014]);
    rim(barrel,m.anodizedRing,.112,.009,0,0,-.014);
    rim(barrel,m.nickel,.108,.004,0,0,-.004);
    eyes.push(eye);
  }
  // A short hooked bill with a polished upper ridge and dark lower mandible.
  const bill = new THREE.CatmullRomCurve3([
    new THREE.Vector3(0,.151,.241),new THREE.Vector3(0,.123,.304),
    new THREE.Vector3(0,.085,.321),new THREE.Vector3(0,.058,.311)
  ]);
  const billGeo = new THREE.TubeGeometry(bill,12,.036,8);
  const tip = new THREE.Vector3();
  const point = new THREE.Vector3();
  for (let i=0; i<=12; i++) {
    bill.getPointAt(i/12,tip);
    for (let j=0;j<=8;j++) {
      const index = i*9+j;
      point.fromBufferAttribute(billGeo.attributes.position,index).lerp(tip,(i/12)**1.45);
      billGeo.attributes.position.setXYZ(index,point.x,point.y,point.z);
    }
  }
  billGeo.computeVertexNormals();
  add(head,billGeo,m.brass);
  add(head,new THREE.ConeGeometry(.026,.085,8),m.anodized,[0,.096,.276],[2.5,0,0]);

  // state.flap (0 to 1) beats the wings; state.spread (0 to 1) holds them out, as an owl glides
  // (no rotors: an owl flies on its wings)
  const state = {flap:0,spread:0,turn:0,phase:0,core:0,lift:0,showTime:0,invert:0,preen:0,nod:0};
  return finish(g, 'Nyx', 1.65, (t) => {
    const {invert,preen,nod} = state;
    const idle = (1-invert)*(1-preen);
    const roll = Math.PI*invert;
    mask.rotation.z = roll;
    // At the bottom of the sweep each ear hinges forward over the bib.
    for(let i=0;i<tufts.length;i++) {
      const angle = roll+(i?-1:1)*.84;
      tufts[i].rotation.x = 1.65*smoothstep((.12-Math.cos(angle))/.79);
    }
    neck.rotation.y = state.turn+.12*Math.sin(.45*t)*idle+.82*preen+.15*nod;
    neck.rotation.z = .048*Math.sin(.7*t+1)*idle-.19*preen;
    neck.rotation.x = idle*(.055*Math.sin(t*.95+.7)+.025*Math.sin(2.8*t))+.36*preen+.27*nod;
    const phase = state.lift>0 ? (state.showTime-1.49)*2.12 : 9*t;
    const beat = state.flap*(.9+.68*state.lift)*(.5+.5*Math.cos(phase));
    const spread = 1.25 * Math.min(1, Math.max(0, state.spread));
    wings.forEach((wing, i) => { wing.rotation.z = (i ? 1 : -1) * (Math.max(beat, spread) + 0.04 * Math.sin(1.3 * t)); });
    gratings.forEach((gr, i) => { gr.rotation.x = Math.PI * state.phase * (i ? 1 : -1); });
    wings.forEach((wing,i) => {
      wing.rotation.x = .17*state.flap*Math.sin(phase) - (i ? .66*preen : 0);
      wing.rotation.y = (i?1:-1)*(.09*state.spread+.04*Math.sin(1.7*t));
      if(i) wing.rotation.z += .51*preen-.09*nod;
    });
    const blink = lid(t,3.7,.17)*(1-.8*nod);
    for (const eye of eyes) eye.scale.y = blink;
    // Demonstrate the phase change without washing out the dark central pupil.
    core.emissiveIntensity = .35 * state.core;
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
