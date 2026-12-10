/**
 * Reusable Thorlabs-inspired precision optomechanical equipment builders
 * for levisim Three.js optical bench scenes.
 */
import * as THREE from 'three';
import { RoundedBoxGeometry } from 'three/addons/geometries/RoundedBoxGeometry.js';
import { addJack } from './cables.js';
import { drawStickerSheet } from './schematics.js';
import { enableRichText } from './rich_text.js';

/**
 * Creates a beveled optical breadboard table with M6 hole grid on top.
 */
export function createOpticalTable(mats, width = 16.4, depth = 10.2, thickness = 0.56) {
  const geo = new RoundedBoxGeometry(width, thickness, depth, 3, 0.04);
  const mesh = new THREE.Mesh(geo, [
    mats.tableSide, mats.tableSide,
    mats.breadboard, mats.tableSide,
    mats.tableSide, mats.tableSide,
  ]);
  mesh.position.set(0, -thickness / 2, 0);
  mesh.receiveShadow = true;

  // Brushed stainless edge trim accent along front bevel
  const trim = new THREE.Mesh(
    new THREE.BoxGeometry(width - 0.1, 0.045, 0.04),
    mats.stainless
  );
  trim.position.set(0, -0.05, depth / 2 + 0.005);
  mesh.add(trim);

  // Four pneumatic isolator legs, a little in from the corners, standing on the floor, with a
  // tie frame between them near the bottom
  const legMat = mats.tableLeg || mats.anodized;
  const capMat = mats.anodizedRing || mats.anodized;
  const legs = new THREE.Group();
  const inX = width / 2 - 1.25;
  const inZ = depth / 2 - 1.05;
  const legTop = -thickness / 2;                     // underside of the top, in the table's frame
  const legBottom = FLOOR_Y + thickness / 2;         // the floor, in the table's frame
  const legSpan = legTop - legBottom;
  for (const [sx, sz] of [[-1, -1], [1, -1], [-1, 1], [1, 1]]) {
    const leg = new THREE.Group();
    leg.position.set(sx * inX, 0, sz * inZ);
    const body = new THREE.Mesh(new RoundedBoxGeometry(1.15, legSpan - 0.62, 1.15, 3, 0.05), legMat);
    body.position.y = legBottom + 0.16 + (legSpan - 0.62) / 2;
    body.castShadow = true;
    body.receiveShadow = true;
    leg.add(body);
    // isolator cap under the top (the pneumatic chamber) and a foot on the floor
    const cap = new THREE.Mesh(new THREE.CylinderGeometry(0.50, 0.56, 0.46, 32), capMat);
    cap.position.y = legTop - 0.23;
    cap.castShadow = true;
    leg.add(cap);
    const foot = new THREE.Mesh(new THREE.CylinderGeometry(0.62, 0.70, 0.16, 32), capMat);
    foot.position.y = legBottom + 0.08;
    foot.receiveShadow = true;
    leg.add(foot);
    legs.add(leg);
  }
  const barY = legBottom + 0.95;
  for (const [w, d, x, z] of [[2 * inX, 0.32, 0, -inZ], [2 * inX, 0.32, 0, inZ], [0.32, 2 * inZ, -inX, 0], [0.32, 2 * inZ, inX, 0]]) {
    const bar = new THREE.Mesh(new THREE.BoxGeometry(w, 0.32, d), legMat);
    bar.position.set(x, barY, z);
    bar.castShadow = true;
    legs.add(bar);
  }
  mesh.add(legs);
  mesh.userData.legs = legs;
  return mesh;
}

/** Height of the laboratory floor (the table top is at y = 0). */
export const FLOOR_Y = -4.2;

/**
 * Creates a Thorlabs-style pedestal base, post holder with brass locking thumbscrew,
 * and brushed stainless-steel optical post reaching up to `topY`.
 */
export function createPostAssembly(mats, x, z, topY) {
  const g = new THREE.Group();
  g.position.set(x, 0, z);

  const base = new THREE.Mesh(new THREE.CylinderGeometry(0.32, 0.37, 0.13, 32), mats.anodized);
  base.position.y = 0.065;
  base.castShadow = true;
  base.receiveShadow = true;
  g.add(base);

  const holderH = Math.max(0.32, Math.min(0.82, topY * 0.52));
  const holder = new THREE.Mesh(new THREE.CylinderGeometry(0.17, 0.17, holderH, 24), mats.anodized);
  holder.position.y = 0.13 + holderH / 2;
  holder.castShadow = true;
  g.add(holder);

  // Brass knurled locking thumbscrew
  const thumb = new THREE.Mesh(new THREE.CylinderGeometry(0.068, 0.068, 0.22, 20), mats.brass);
  thumb.rotation.z = Math.PI / 2;
  thumb.position.set(0.21, 0.13 + holderH * 0.72, 0);
  g.add(thumb);

  const postH = Math.max(0.22, topY - 0.13);
  const post = new THREE.Mesh(new THREE.CylinderGeometry(0.10, 0.10, postH, 24), mats.stainless);
  post.position.y = 0.13 + postH / 2;
  post.castShadow = true;
  g.add(post);

  return g;
}

/**
 * Creates a matte-black anodized 1064 nm trapping laser head with heatsink fins,
 * brushed front plate, power emission LED, and rotatable top power dial.
 */
export function createLaserHead(mats, pos, rotY = 0, { scale = 1.0, emitColor = 0xff3b52 } = {}) {
  const g = new THREE.Group();
  g.position.copy(pos);
  g.rotation.y = rotY;
  g.scale.setScalar(scale);
  // heights below are in the group's own (scaled) units; the base plate still sits on the table
  const beamY = pos.y / scale;

  // Base mounting plate bolted to breadboard
  const basePlate = new THREE.Mesh(new RoundedBoxGeometry(2.75, 0.16, 1.75, 2, 0.02), mats.anodizedRing);
  basePlate.position.y = -beamY + 0.08;
  basePlate.castShadow = true;
  basePlate.receiveShadow = true;
  g.add(basePlate);

  // Support riser
  const riserH = Math.max(0.1, beamY - 0.72);
  const riser = new THREE.Mesh(new THREE.BoxGeometry(2.2, riserH, 1.25), mats.anodized);
  riser.position.y = -beamY + 0.16 + riserH / 2;
  riser.castShadow = true;
  g.add(riser);

  // Main laser housing body
  const body = new THREE.Mesh(new RoundedBoxGeometry(2.55, 1.15, 1.42, 4, 0.06), mats.anodized);
  body.castShadow = true;
  g.add(body);

  // Top cooling fins
  for (let i = -4; i <= 4; i++) {
    const fin = new THREE.Mesh(new THREE.BoxGeometry(2.15, 0.05, 0.055), mats.anodizedRing);
    fin.position.set(-0.08, 0.59, i * 0.14);
    g.add(fin);
  }

  // Front stainless bezel & recessed laser output aperture (+X direction)
  const frontBezel = new THREE.Mesh(new RoundedBoxGeometry(0.10, 1.06, 1.32, 3, 0.03), mats.stainless);
  frontBezel.position.x = 1.26;
  g.add(frontBezel);

  const barrel = new THREE.Mesh(new THREE.CylinderGeometry(0.24, 0.28, 0.22, 32), mats.anodizedRing);
  barrel.rotation.z = Math.PI / 2;
  barrel.position.x = 1.36;
  g.add(barrel);

  const emitCore = new THREE.Mesh(
    new THREE.CircleGeometry(0.14, 24),
    new THREE.MeshBasicMaterial({ color: emitColor })
  );
  emitCore.rotation.y = Math.PI / 2;
  emitCore.position.x = 1.475;
  g.add(emitCore);

  // Green emission status LED
  const led = new THREE.Mesh(
    new THREE.SphereGeometry(0.048, 12, 12),
    new THREE.MeshBasicMaterial({ color: 0x22c55e })
  );
  led.position.set(1.32, -0.32, 0.44);
  g.add(led);

  // Interactive rotary power knob on top-front
  const knobGroup = new THREE.Group();
  knobGroup.position.set(0.88, 0.66, 0.34);
  const knobBody = new THREE.Mesh(new THREE.CylinderGeometry(0.16, 0.18, 0.16, 28), mats.brass);
  knobGroup.add(knobBody);
  const notch = new THREE.Mesh(new THREE.BoxGeometry(0.12, 0.04, 0.035), mats.anodized);
  notch.position.set(0.06, 0.085, 0);
  knobGroup.add(notch);
  g.add(knobGroup);

  g.userData.emitCore = emitCore;
  g.userData.powerKnob = knobGroup;
  // distance from the group origin to the output aperture, along the emission direction
  g.userData.apertureOffset = 1.475 * scale;
  return g;
}

/**
 * A laser head whose output aperture is at `aperture`, emitting along +X turned by `rotY`
 * (rotY = 0 emits towards +X). Returns the head; place a beam from `aperture` onwards.
 */
export function createLaserHeadAt(mats, aperture, rotY = 0, options = {}) {
  const scale = options.scale || 1.0;
  const back = 1.475 * scale;
  const pos = new THREE.Vector3(aperture.x - back * Math.cos(rotY), aperture.y, aperture.z + back * Math.sin(rotY));
  return createLaserHead(mats, pos, rotY, options);
}

/**
 * Creates a precision kinematic steering mirror mount with 3 brass micrometer adjusters
 * and a thick fused-silica dielectric mirror substrate.
 * The mirror reflective face points along local +Z.
 */
export function createKinematicMirror(mats, pos, rotY = 0, radius = 0.42) {
  const g = new THREE.Group();
  g.position.copy(pos);
  g.rotation.y = rotY;

  const backPlate = new THREE.Mesh(new RoundedBoxGeometry(radius * 2.25, radius * 2.25, 0.14, 2, 0.02), mats.anodizedRing);
  backPlate.position.z = -0.22;
  backPlate.castShadow = true;
  g.add(backPlate);

  const frontPlate = new THREE.Mesh(new RoundedBoxGeometry(radius * 2.15, radius * 2.15, 0.14, 2, 0.02), mats.anodized);
  frontPlate.position.z = 0.0;
  frontPlate.castShadow = true;
  g.add(frontPlate);

  // Fused silica mirror substrate + HR coated front face
  const glass = new THREE.Mesh(new THREE.CylinderGeometry(radius, radius, 0.18, 40), mats.fusedSilica);
  glass.rotation.x = Math.PI / 2;
  glass.position.z = 0.12;
  g.add(glass);

  const hrFace = new THREE.Mesh(new THREE.CircleGeometry(radius * 0.94, 40), mats.hrCoating);
  hrFace.position.z = 0.214;
  g.add(hrFace);

  // 3 fine-pitch brass micrometer screws protruding behind backPlate
  const off = radius * 0.78;
  [[off, off], [off, -off], [-off, off]].forEach(([mx, my]) => {
    const screw = new THREE.Mesh(new THREE.CylinderGeometry(0.068, 0.068, 0.34, 18), mats.brass);
    screw.rotation.x = Math.PI / 2;
    screw.position.set(mx, my, -0.38);
    g.add(screw);
  });

  return g;
}

/**
 * Creates a precision rotating waveplate mount (λ/2 or λ/4) whose inner ring
 * and radial indicator handle rotate around the beam axis (+X local).
 */
export function createWaveplateMount(mats, pos, rotY = 0, lensMat = null) {
  const g = new THREE.Group();
  g.position.copy(pos);
  g.rotation.y = rotY;

  // Outer stationary anodized frame
  const outerRing = new THREE.Mesh(new THREE.TorusGeometry(0.46, 0.075, 20, 48), mats.anodized);
  outerRing.rotation.y = Math.PI / 2;
  outerRing.castShadow = true;
  g.add(outerRing);

  // Rotatable inner degree-scale collar + knurled thumb lever
  const rotor = new THREE.Group();
  const innerRing = new THREE.Mesh(new THREE.TorusGeometry(0.39, 0.048, 16, 48), mats.anodizedRed);
  innerRing.rotation.y = Math.PI / 2;
  rotor.add(innerRing);

  const optic = new THREE.Mesh(
    new THREE.CylinderGeometry(0.36, 0.36, 0.06, 36),
    lensMat || mats.arLensViolet
  );
  optic.rotation.z = Math.PI / 2;
  rotor.add(optic);

  // Brass radial rotation lever tab (clearly shows waveplate orientation angle!)
  const lever = new THREE.Mesh(new THREE.CylinderGeometry(0.036, 0.044, 0.28, 14), mats.brass);
  lever.position.set(0, 0.52, 0);
  rotor.add(lever);

  g.add(rotor);
  g.userData.rotor = rotor;
  return g;
}

/**
 * Creates a crystal-clear N-BK7 Polarizing or 50:50 Beam Splitter Cube
 * with visible internal iridescent diagonal dielectric plane and clamping cap.
 */
export function createBeamSplitterCube(mats, pos, diagRotY = Math.PI / 4, size = 0.84) {
  const g = new THREE.Group();
  g.position.copy(pos);

  const cube = new THREE.Mesh(new RoundedBoxGeometry(size, size, size, 3, 0.02), mats.pbsGlass);
  g.add(cube);

  const diag = new THREE.Mesh(new THREE.PlaneGeometry(size * Math.SQRT2 * 0.96, size * 0.95), mats.pbsDiagonal);
  diag.rotation.y = diagRotY;
  g.add(diag);

  // Subtle metallic frame edge highlights & pedestal platform
  const platform = new THREE.Mesh(new RoundedBoxGeometry(size + 0.14, 0.14, size + 0.14, 2, 0.02), mats.anodized);
  platform.position.y = -size / 2 - 0.07;
  platform.castShadow = true;
  g.add(platform);

  // Top precision nylon/steel retaining cap thumbscrew
  const clampBar = new THREE.Mesh(new THREE.BoxGeometry(size * 0.82, 0.055, 0.16), mats.anodizedRing);
  clampBar.position.y = size / 2 + 0.03;
  g.add(clampBar);
  const topScrew = new THREE.Mesh(new THREE.CylinderGeometry(0.085, 0.085, 0.18, 20), mats.stainless);
  topScrew.position.y = size / 2 + 0.14;
  g.add(topScrew);

  return g;
}

/**
 * Creates a lathe-turned high-NA (0.77) aspheric objective/condenser lens barrel.
 * By default its optical axis points along +Y; pass axisDir to orient along any unit vector.
 */
export function createObjectiveBarrel(mats, pos, axisDir = new THREE.Vector3(0, 1, 0), scale = 1.0) {
  const g = new THREE.Group();
  g.position.copy(pos);
  g.quaternion.setFromUnitVectors(new THREE.Vector3(0, 1, 0), axisDir.clone().normalize());
  g.scale.setScalar(scale);

  const body = new THREE.Mesh(new THREE.CylinderGeometry(0.32, 0.36, 0.72, 36), mats.anodized);
  body.castShadow = true;
  g.add(body);

  const grip = new THREE.Mesh(new THREE.CylinderGeometry(0.38, 0.38, 0.14, 36), mats.anodizedRing);
  grip.position.y = -0.14;
  g.add(grip);

  const redStripe = new THREE.Mesh(new THREE.CylinderGeometry(0.345, 0.345, 0.04, 36), mats.anodizedRed);
  redStripe.position.y = 0.22;
  g.add(redStripe);

  const nose = new THREE.Mesh(new THREE.CylinderGeometry(0.23, 0.32, 0.17, 36), mats.anodized);
  nose.position.y = 0.44;
  g.add(nose);

  const lens = new THREE.Mesh(
    new THREE.SphereGeometry(0.21, 32, 16, 0, Math.PI * 2, 0, Math.PI * 0.42),
    mats.arLensViolet
  );
  lens.position.y = 0.39;
  g.add(lens);

  return g;
}

/**
 * Creates a balanced photodetector module with recessed stainless aperture and rear BNC port.
 * Aperture faces local -Z; the BNC output stands out of the back (+Z), or with output 'side' out of
 * the side (+X) near the back, with a port at its tip named `${name}:out` (g.userData.out) for the
 * cable to the monitor.
 */
export function createPhotodetector(mats, pos, rotY = 0, { name = 'photodetector', output = 'back' } = {}) {
  const g = new THREE.Group();
  g.name = name;
  g.position.copy(pos);
  g.rotation.y = rotY;

  const box = new THREE.Mesh(new RoundedBoxGeometry(0.64, 0.68, 0.80, 3, 0.03), mats.anodized);
  box.castShadow = true;
  g.add(box);

  const collar = new THREE.Mesh(new THREE.CylinderGeometry(0.19, 0.21, 0.09, 28), mats.stainless);
  collar.rotation.x = Math.PI / 2;
  collar.position.z = -0.42;
  g.add(collar);

  const photodiode = new THREE.Mesh(new THREE.CircleGeometry(0.13, 20), mats.arLensEmerald);
  photodiode.rotation.y = Math.PI;
  photodiode.position.z = -0.466;
  g.add(photodiode);

  g.userData.out = output === 'side'
    ? addJack(g, mats.stainless, `${name}:out`, [0.32, -0.1, 0.2], [1, 0, 0], { length: 0.12, radius: 0.055, segments: 16 })
    : addJack(g, mats.stainless, `${name}:out`, [0, 0, 0.38], [0, 0, 1], { length: 0.20, radius: 0.055, segments: 16 });

  const led = new THREE.Mesh(new THREE.SphereGeometry(0.035, 10, 10), new THREE.MeshBasicMaterial({ color: 0x38bdf8 }));
  led.position.set(0.22, 0.22, 0.41);
  g.add(led);

  return g;
}

/**
 * Creates a volumetric translucent laser beam segment (outer halo + bright inner core)
 * whose color and opacity can be updated live as laser power/wavelength change.
 */
export function createBeamSegment(p1, p2, {
  radius = 0.052,
  outerColor = 0xd90b24,
  coreColor = 0xff7585,
  opacity = 0.72,
} = {}) {
  const g = new THREE.Group();
  const dir = new THREE.Vector3().subVectors(p2, p1);
  const len = Math.max(1e-4, dir.length());

  const outerMat = new THREE.MeshBasicMaterial({
    color: outerColor,
    transparent: true,
    opacity,
    blending: THREE.AdditiveBlending,
    depthWrite: false,
  });
  const coreMat = new THREE.MeshBasicMaterial({
    color: coreColor,
    transparent: true,
    opacity: Math.min(0.95, opacity * 1.15),
    blending: THREE.AdditiveBlending,
    depthWrite: false,
  });

  const outer = new THREE.Mesh(new THREE.CylinderGeometry(radius, radius, len, 18, 1, true), outerMat);
  const core = new THREE.Mesh(new THREE.CylinderGeometry(radius * 0.40, radius * 0.40, len, 12, 1, true), coreMat);
  g.add(outer, core);

  g.position.copy(p1).add(p2).multiplyScalar(0.5);
  g.quaternion.setFromUnitVectors(new THREE.Vector3(0, 1, 0), dir.normalize());
  g.userData.outerMat = outerMat;
  g.userData.coreMat = coreMat;
  g.userData.baseOpacity = opacity;
  return g;
}

/**
 * Creates a machined cylindrical stainless-steel + crystal-sapphire UHV Vacuum Chamber
 * with ConFlat bolted flanges, optical port collars, and a clean `.setMode('full'|'cutaway'|'open')` API.
 */
export function createUHVChamber(mats, center, {
  radius = 1.65,
  height = 2.65,
  sidePorts = true,
  frontBezel = true,
} = {}) {
  const ch = new THREE.Group();
  ch.position.copy(center);

  // Bottom ConFlat flange bolted to optical breadboard
  const baseY = -center.y;
  const flangeBot = new THREE.Mesh(new THREE.CylinderGeometry(radius + 0.28, radius + 0.38, 0.28, 48), mats.stainless);
  flangeBot.position.y = baseY + 0.14;
  flangeBot.castShadow = true;
  flangeBot.receiveShadow = true;
  ch.add(flangeBot);

  // Removable upper shell group (top flange, bolts, struts, sapphire wall, viewports)
  const upperGroup = new THREE.Group();
  const topY = baseY + height;

  // The top flange is a ring round a glass porthole, so that the trap (and the angles drawn at it)
  // can be seen from above too: a sapphire window set just below the flange's top face, held by a
  // bolted bezel ring
  const rWin = Math.min(1.1, radius * 0.6);
  const flangeProfile = [[rWin, -0.12], [radius + 0.26, -0.12], [radius + 0.26, 0.12], [rWin, 0.12], [rWin, -0.12]]
    .map(([r, y]) => new THREE.Vector2(r, y));
  const flangeTop = new THREE.Mesh(new THREE.LatheGeometry(flangeProfile, 64), mats.stainless);
  flangeTop.position.y = topY;
  flangeTop.castShadow = true;
  flangeTop.name = 'chamber-top-flange';
  upperGroup.add(flangeTop);
  const porthole = new THREE.Group();
  porthole.name = 'chamber-porthole';
  const topWindow = new THREE.Mesh(new THREE.CylinderGeometry(rWin + 0.01, rWin + 0.01, 0.04, 64), mats.sapphireViewport);
  topWindow.position.y = topY + 0.06;
  topWindow.renderOrder = 6;
  topWindow.name = 'chamber-top-window';
  porthole.add(topWindow);
  const topBezel = new THREE.Mesh(new THREE.TorusGeometry(rWin + 0.05, 0.06, 14, 64), mats.stainless);
  topBezel.rotation.x = Math.PI / 2;
  topBezel.position.y = topY + 0.13;
  topBezel.castShadow = true;
  porthole.add(topBezel);
  for (let i = 0; i < 12; i++) {
    const a = (i / 12) * Math.PI * 2 + Math.PI / 12;
    const b = new THREE.Mesh(new THREE.CylinderGeometry(0.032, 0.032, 0.06, 6), mats.titanium);
    b.position.set(Math.cos(a) * (rWin + 0.05), topY + 0.2, Math.sin(a) * (rWin + 0.05));
    porthole.add(b);
  }
  upperGroup.add(porthole);

  // Top & bottom ConFlat hex bolts
  const numBolts = 16;
  for (let i = 0; i < numBolts; i++) {
    const a = (i / numBolts) * Math.PI * 2;
    const bx = Math.cos(a) * (radius + 0.12);
    const bz = Math.sin(a) * (radius + 0.12);
    const topBolt = new THREE.Mesh(new THREE.CylinderGeometry(0.055, 0.055, 0.08, 6), mats.titanium);
    topBolt.position.set(bx, topY + 0.15, bz);
    upperGroup.add(topBolt);

    const botBolt = new THREE.Mesh(new THREE.CylinderGeometry(0.055, 0.055, 0.08, 6), mats.titanium);
    botBolt.position.set(bx, baseY + 0.30, bz);
    ch.add(botBolt);
  }

  // 4 machined stainless tie-rods connecting flanges
  const strutH = height - 0.18;
  [Math.PI * 0.24, Math.PI * 0.76, Math.PI * 1.24, Math.PI * 1.76].forEach(ang => {
    const strut = new THREE.Mesh(new THREE.CylinderGeometry(0.095, 0.095, strutH, 20), mats.stainless);
    strut.position.set(Math.cos(ang) * (radius + 0.06), baseY + 0.14 + strutH / 2, Math.sin(ang) * (radius + 0.06));
    strut.castShadow = true;
    upperGroup.add(strut);
  });

  // Crystal-clear sapphire glass cylindrical sleeve (renderOrder keeps internal beams visible)
  const glassWall = new THREE.Mesh(
    new THREE.CylinderGeometry(radius - 0.02, radius - 0.02, strutH, 72, 1, true),
    mats.sapphireViewport
  );
  glassWall.position.y = baseY + 0.14 + strutH / 2;
  glassWall.renderOrder = 6;
  upperGroup.add(glassWall);

  // Side ConFlat optical viewport flanges along ±X
  if (sidePorts) {
    [-1, 1].forEach(side => {
      const portCollar = new THREE.Mesh(new THREE.TorusGeometry(0.68, 0.10, 18, 48), mats.stainless);
      portCollar.rotation.y = Math.PI / 2;
      portCollar.position.set(side * radius, 0, 0);
      upperGroup.add(portCollar);
    });
  }

  // Front circular sapphire viewport bezel ring with micro-bolts
  let frontBezelGroup = null;
  if (frontBezel) {
    frontBezelGroup = new THREE.Group();
    const rBez = Math.min(1.08, radius * 0.62);
    const ring = new THREE.Mesh(new THREE.TorusGeometry(rBez, 0.088, 18, 52), mats.stainless);
    ring.position.set(0, 0, radius - 0.01);
    frontBezelGroup.add(ring);
    for (let i = 0; i < 12; i++) {
      const a = (i / 12) * Math.PI * 2;
      const b = new THREE.Mesh(new THREE.CylinderGeometry(0.036, 0.036, 0.07, 6), mats.titanium);
      b.rotation.x = Math.PI / 2;
      b.position.set(Math.cos(a) * rBez, Math.sin(a) * rBez, radius + 0.07);
      frontBezelGroup.add(b);
    }
    upperGroup.add(frontBezelGroup);
  }

  // Side vacuum pressure gauge dial on back-left (also serves as diegetic gas pressure handle!)
  const gaugeGroup = new THREE.Group();
  gaugeGroup.position.set(-radius * 0.72, topY + 0.36, -radius * 0.55);
  const stem = new THREE.Mesh(new THREE.CylinderGeometry(0.07, 0.07, 0.45, 16), mats.stainless);
  stem.position.y = -0.18;
  gaugeGroup.add(stem);
  const dialBody = new THREE.Mesh(new THREE.CylinderGeometry(0.32, 0.32, 0.16, 32), mats.stainless);
  dialBody.rotation.x = Math.PI / 2;
  dialBody.position.y = 0.14;
  gaugeGroup.add(dialBody);
  const dialFace = new THREE.Mesh(
    new THREE.CircleGeometry(0.26, 32),
    new THREE.MeshBasicMaterial({ color: 0x0f172a })
  );
  dialFace.position.set(0, 0.14, 0.084);
  gaugeGroup.add(dialFace);
  const needle = new THREE.Mesh(
    new THREE.BoxGeometry(0.025, 0.20, 0.01),
    new THREE.MeshBasicMaterial({ color: 0x38bdf8 })
  );
  needle.position.set(0, 0.18, 0.09);
  gaugeGroup.add(needle);
  ch.add(gaugeGroup);

  ch.add(upperGroup);

  ch.userData.gaugeGroup = gaugeGroup;
  ch.userData.porthole = porthole;
  ch.userData.portholeRadius = rWin;
  ch.userData.radius = radius;
  ch.userData.baseY = baseY;
  ch.userData.gaugeNeedle = needle;
  ch.userData.setMode = (mode) => {
    if (mode === 'open') {
      upperGroup.visible = false;
      glassWall.visible = false;
    } else if (mode === 'cutaway') {
      upperGroup.visible = true;
      glassWall.visible = false;
      if (frontBezelGroup) frontBezelGroup.visible = false;
    } else {
      // 'full'
      upperGroup.visible = true;
      glassWall.visible = true;
      if (frontBezelGroup) frontBezelGroup.visible = true;
    }
  };

  return ch;
}

/**
 * Adds an electrical feedthrough to the bottom ConFlat flange of a chamber from createUHVChamber:
 * a small boss on the side of the flange, at `angle` (radians, from +X towards +Z, about the
 * chamber's axis), with a BNC jack pointing straight out and a port named `name` at its tip.
 * Returns the port.
 */
export function addChamberFeedthrough(mats, chamber, name, angle, { height = 0.14 } = {}) {
  const { radius, baseY } = chamber.userData;
  const dir = new THREE.Vector3(Math.cos(angle), 0, Math.sin(angle));
  // the flange's side runs from radius + 0.38 at its foot to radius + 0.28 at its top (0.28 up)
  const r = radius + 0.38 - 0.10 * (height / 0.28);
  const base = dir.clone().multiplyScalar(r - 0.02).setY(baseY + height);
  const boss = new THREE.Mesh(new THREE.CylinderGeometry(0.085, 0.085, 0.07, 16), mats.stainless);
  boss.quaternion.setFromUnitVectors(new THREE.Vector3(0, 1, 0), dir);
  boss.position.copy(base).addScaledVector(dir, 0.035);
  chamber.add(boss);
  return addJack(chamber, mats.stainless, name, base.clone().addScaledVector(dir, 0.07), dir, { length: 0.09, radius: 0.045 });
}

const MONO = 'ui-monospace, Menlo, monospace';
const SANS = 'Arial, Helvetica, sans-serif';

/** Draws `text` in at most `maxWidth`: shrunk to as little as 65 % of `size`, then squeezed. */
function fitText(ctx, text, x, y, maxWidth, { weight = 700, size = 20, family = SANS } = {}) {
  let s = size;
  ctx.font = `${weight} ${s}px ${family}`;
  while (s > Math.ceil(size * 0.65) && ctx.measureText(text).width > maxWidth) {
    s -= 1;
    ctx.font = `${weight} ${s}px ${family}`;
  }
  ctx.fillText(text, x, y, maxWidth);
  return s;
}

/**
 * Splits `text` into one line, or two at a space near its middle, at the largest size (down to 65 %
 * of `size`) at which it fits `maxWidth`; returns { lines, size }.
 */
function fitLines(ctx, text, maxWidth, { weight = 700, size = 20, family = SANS } = {}) {
  const fits = (str, s) => { ctx.font = `${weight} ${s}px ${family}`; return ctx.measureText(str).width <= maxWidth; };
  const minSize = Math.ceil(size * 0.65);
  for (let s = size; s >= minSize; s--) if (fits(text, s)) return { lines: [text], size: s };
  const spaces = [...text.matchAll(/ /g)].map(m => m.index);
  if (!spaces.length) return { lines: [text], size: minSize };
  const cut = spaces.reduce((best, i) => (Math.abs(i - text.length / 2) < Math.abs(best - text.length / 2) ? i : best), spaces[0]);
  const lines = [text.slice(0, cut), text.slice(cut + 1)];
  for (let s = size; s >= minSize; s--) if (lines.every(l => fits(l, s))) return { lines, size: s };
  return { lines, size: minSize };
}

/**
 * Creates a benchtop Caution / Instability Warning Sign with hazard stripes,
 * illuminated plaque, and a pulsing amber/crimson dome beacon that lights up
 * whenever a dynamical mode becomes linearly unstable (or escapes the trap).
 */
export function createWarningSign(mats, position = new THREE.Vector3(5.6, 0, 1.8), rotationY = -0.16, { scale = SIGN_SCALE } = {}) {
  const g = new THREE.Group();
  g.position.copy(position);
  g.rotation.y = rotationY;
  g.scale.setScalar(scale);

  // Heavy anodized pedestal base + post
  const base = new THREE.Mesh(new RoundedBoxGeometry(1.42, 0.10, 0.72, 3, 0.02), mats.anodizedRing);
  base.position.y = 0.05;
  // the sign is drawn larger than life to be read across the room; its pedestal grows only in width,
  // so that it still fits between the optics on the table (0.72 deep whatever the scale)
  base.scale.set(Math.min(1, 1.4 / scale), 1, 1 / scale);
  base.castShadow = true;
  base.receiveShadow = true;
  g.add(base);

  const post = new THREE.Mesh(new THREE.CylinderGeometry(0.06, 0.075, 0.78, 16), mats.stainless);
  post.position.set(0, 0.44, -0.05);
  post.castShadow = true;
  g.add(post);

  // Slanted warning plaque housing
  const housing = new THREE.Mesh(new RoundedBoxGeometry(1.52, 0.78, 0.12, 3, 0.02), mats.anodized);
  housing.position.set(0, 0.94, 0.0);
  housing.rotation.x = -0.18;
  housing.castShadow = true;
  g.add(housing);

  // Dynamic 512x256 canvas plaque texture
  const canvas = document.createElement('canvas');
  canvas.width = 512;
  canvas.height = 256;
  const ctx = enableRichText(canvas.getContext('2d'));
  const tex = new THREE.CanvasTexture(canvas);
  tex.colorSpace = THREE.SRGBColorSpace;
  tex.anisotropy = 8;

  const plaqueMat = new THREE.MeshStandardMaterial({
    map: tex,
    emissiveMap: tex,
    emissive: new THREE.Color(0xffffff),
    emissiveIntensity: 0.14,
    roughness: 0.42,
    metalness: 0.08,
  });
  const plaque = new THREE.Mesh(new THREE.PlaneGeometry(1.40, 0.68), plaqueMat);
  plaque.position.set(0, 0.94, 0.065);
  plaque.rotation.x = -0.18;
  g.add(plaque);

  // Beacon dome on top of plaque
  const domeCollar = new THREE.Mesh(new THREE.CylinderGeometry(0.14, 0.16, 0.08, 20), mats.anodizedRing);
  domeCollar.position.set(0, 1.36, -0.04);
  g.add(domeCollar);

  const domeMat = new THREE.MeshPhysicalMaterial({
    color: 0x334155,
    emissive: new THREE.Color(0x000000),
    emissiveIntensity: 0.0,
    roughness: 0.12,
    metalness: 0.0,
    transmission: 0.45,
    transparent: true,
    opacity: 0.88,
  });
  const dome = new THREE.Mesh(new THREE.SphereGeometry(0.125, 24, 16, 0, Math.PI * 2, 0, Math.PI * 0.62), domeMat);
  dome.position.set(0, 1.40, -0.04);
  g.add(dome);

  const beaconLight = new THREE.PointLight(0xff2a36, 0.0, 5.5, 1.8);
  beaconLight.position.set(0, 1.56, 0.12);
  g.add(beaconLight);

  let lastStateKey = '';
  const drawPlaque = (active, subtitle, hint = '') => {
    const key = `${hint}:${active ? 1 : 0}:${subtitle}`;
    if (key === lastStateKey) return;
    lastStateKey = key;

    ctx.fillStyle = active ? '#1a070b' : '#0f1722';
    ctx.fillRect(0, 0, 512, 256);

    // Hazard stripe border (amber/black when active, muted slate when stable)
    const stripeH = 26;
    ctx.save();
    for (const sy of [0, 256 - stripeH]) {
      ctx.beginPath();
      ctx.rect(0, sy, 512, stripeH);
      ctx.clip();
      ctx.fillStyle = active ? '#f59e0b' : '#1e293b';
      ctx.fillRect(0, sy, 512, stripeH);
      ctx.fillStyle = active ? '#111827' : '#0f172a';
      for (let x = -40; x < 560; x += 36) {
        ctx.beginPath();
        ctx.moveTo(x, sy);
        ctx.lineTo(x + 18, sy);
        ctx.lineTo(x + 6, sy + stripeH);
        ctx.lineTo(x - 12, sy + stripeH);
        ctx.closePath();
        ctx.fill();
      }
      ctx.restore();
      ctx.save();
    }
    ctx.restore();

    if (active) {
      // Warning triangle icon on left
      ctx.fillStyle = '#fbbf24';
      ctx.beginPath();
      ctx.moveTo(86, 62);
      ctx.lineTo(138, 152);
      ctx.lineTo(34, 152);
      ctx.closePath();
      ctx.fill();
      ctx.strokeStyle = '#ef4444';
      ctx.lineWidth = 4;
      ctx.stroke();

      ctx.fillStyle = '#111827';
      ctx.font = '900 58px Arial, Helvetica, sans-serif';
      ctx.textAlign = 'center';
      ctx.fillText('!', 86, 138);

      // every line is fitted to the column right of the triangle, so none is cut off
      ctx.textAlign = 'left';
      const left = 158;
      const width = 512 - left - 16;
      ctx.fillStyle = '#fca5a5';
      fitText(ctx, 'CAUTION: UNSTABLE', left, 100, width, { weight: 800, size: 32 });
      ctx.fillStyle = '#fef3c7';
      const sub = subtitle || 'Re λ > 0 · Mode Growing';
      const subLines = fitLines(ctx, sub, width, { weight: 700, size: 22, family: MONO });
      subLines.lines.forEach((line, i) => fitText(ctx, line, left, 138 + i * (subLines.size + 4), width, { weight: 700, size: subLines.size, family: MONO }));
      if (hint) {
        ctx.fillStyle = '#fb7185';
        fitText(ctx, hint, left, subLines.lines.length > 1 ? 202 : 184, width, { weight: 600, size: 16 });
      }
    } else {
      ctx.textAlign = 'center';
      ctx.fillStyle = '#34d399';
      fitText(ctx, 'INTERLOCK · STABLE', 256, 118, 470, { weight: 700, size: 30 });
      ctx.fillStyle = '#94a3b8';
      fitText(ctx, subtitle || 'All eigenmodes damped (Re λ < 0)', 256, 156, 470, { weight: 600, size: 20, family: MONO });
    }
    tex.needsUpdate = true;
  };

  drawPlaque(false, 'All eigenmodes damped (Re λ < 0)');

  // the telemetry screen: a dark readout panel below the plaque, on the post, which always shows the
  // lab's telemetry (setTelemetry), stable or not
  const telCanvas = document.createElement('canvas');
  telCanvas.width = 1024;
  telCanvas.height = 320;
  const telCtx = enableRichText(telCanvas.getContext('2d'));
  const telTex = new THREE.CanvasTexture(telCanvas);
  telTex.colorSpace = THREE.SRGBColorSpace;
  telTex.anisotropy = 8;
  const telBezel = new THREE.Mesh(new RoundedBoxGeometry(1.52, 0.50, 0.08, 3, 0.02), mats.anodized);
  telBezel.position.set(0, 0.34, 0.03);
  telBezel.rotation.x = -0.10;
  telBezel.castShadow = true;
  telBezel.name = 'telemetry-bezel';
  g.add(telBezel);
  const telMat = new THREE.MeshStandardMaterial({
    map: telTex, emissiveMap: telTex, emissive: new THREE.Color(0xffffff), emissiveIntensity: 0.22, roughness: 0.4, metalness: 0.05,
  });
  const telScreen = new THREE.Mesh(new THREE.PlaneGeometry(1.42, 0.44), telMat);
  telScreen.position.set(0, 0.34, 0.072);
  telScreen.rotation.x = -0.10;
  telScreen.name = 'telemetry-screen';
  g.add(telScreen);
  let lastTelKey = null;
  const TONES = { good: '#34d399', bad: '#f87171', warn: '#fbbf24' };
  const drawTelemetry = (rows) => {
    const key = JSON.stringify(rows);
    if (key === lastTelKey) return false;
    lastTelKey = key;
    const W = 1024, H = 320;
    telCtx.fillStyle = '#060b12';
    telCtx.fillRect(0, 0, W, H);
    telCtx.fillStyle = '#0e7490';
    telCtx.fillRect(0, 0, W, 34);
    telCtx.fillStyle = '#ecfeff';
    telCtx.textAlign = 'left';
    fitText(telCtx, 'TELEMETRY', 16, 25, 300, { weight: 800, size: 22 });
    if (!rows || !rows.length) {
      telCtx.fillStyle = '#64748b';
      telCtx.textAlign = 'center';
      fitText(telCtx, 'waiting for the lab…', W / 2, 190, W - 40, { weight: 600, size: 26, family: MONO });
      telTex.needsUpdate = true;
      return true;
    }
    const cols = rows.length > 9 ? 4 : (rows.length > 4 ? 3 : Math.max(1, rows.length));
    const nRows = Math.ceil(rows.length / cols);
    const cw = W / cols, top = 40, rh = (H - top - 4) / nRows;
    const kSize = Math.min(24, Math.floor(rh * 0.30)), vSize = Math.min(34, Math.floor(rh * 0.40));
    rows.forEach((r, i) => {
      const cx = (i % cols) * cw, cy = top + Math.floor(i / cols) * rh;
      telCtx.fillStyle = '#0f1722';
      telCtx.fillRect(cx + 5, cy + 3, cw - 10, rh - 6);
      telCtx.textAlign = 'left';
      telCtx.fillStyle = '#94a3b8';
      fitText(telCtx, r.k, cx + 14, cy + 6 + kSize, cw - 28, { weight: 600, size: kSize });
      telCtx.fillStyle = TONES[r.tone] || '#e2e8f0';
      fitText(telCtx, r.v, cx + 14, cy + rh - 12, cw - 28, { weight: 700, size: vSize, family: MONO });
    });
    telTex.needsUpdate = true;
    return true;
  };
  drawTelemetry([]);
  /** Shows `rows` ([{ k, v, tone? }], tone one of good, bad, warn) on the telemetry screen; true if it changed */
  g.userData.setTelemetry = (rows) => drawTelemetry(rows || []);
  g.userData.telemetryScreen = telScreen;

  // under studio light the plaque is lit by the room, so its own glow is turned down
  let glowScale = 1.0;
  g.userData.applyTheme = (mode) => { glowScale = mode === 'light' ? 0.35 : 1.0; telMat.emissiveIntensity = mode === 'light' ? 0.08 : 0.22; };

  // `hint` is the lab's advice for leaving the unstable region, shown under the reason
  g.userData.setWarning = (active, subtitle = '', tSec = 0, hint = '') => {
    drawPlaque(Boolean(active), subtitle, hint);
    if (active) {
      const pulse = 0.55 + 0.45 * Math.sin(tSec * 7.5);
      plaqueMat.emissiveIntensity = (0.72 + 0.38 * pulse) * glowScale;
      domeMat.color.setHex(0xff3344);
      domeMat.emissive.setHex(0xff1e2d);
      domeMat.emissiveIntensity = 1.6 + 1.8 * pulse;
      beaconLight.intensity = 1.6 + 2.2 * pulse;
    } else {
      plaqueMat.emissiveIntensity = 0.12 * glowScale;
      domeMat.color.setHex(0x1e3a32);
      domeMat.emissive.setHex(0x10b981);
      domeMat.emissiveIntensity = 0.25;
      beaconLight.intensity = 0.0;
    }
  };

  return g;
}

/**
 * Where the schematic sticker and the warning sign go: the sticker flat on the table at the front,
 * to the right of the experiment, and the sign standing just behind it.
 *
 * The "bench" camera never sees the true front-right corner of a table as wide as these: with the
 * controls drawer open the visible strip of the front edge ends near x = 4.4. `centreX` is therefore
 * chosen per lab so that the whole sticker is in view and clear of the hardware.
 */
/** The stability sign is drawn at twice its original size, to be read from across the room. */
export const SIGN_SCALE = 2.0;

export function frontRightPropLayout(tableDepth, { stickerWidth = 3.4, centreX = 2.7, signShiftX = 0, signRotationY = -0.10 } = {}) {
  const stickerDepth = stickerWidth * 0.625;
  const z = tableDepth / 2 - stickerDepth / 2 - 0.30;
  return {
    sticker: { position: new THREE.Vector3(centreX, 0.012, z), width: stickerWidth, depth: stickerDepth },
    // the sign's pedestal is 0.72 deep; it stands 0.30 behind the sticker's back edge
    sign: { position: new THREE.Vector3(centreX + signShiftX, 0, z - stickerDepth / 2 - 0.30 - 0.36), rotationY: signRotationY },
  };
}

/**
 * Creates a clickable laminated schematic sticker mounted flat on the optical table,
 * showing the experimental layout as a paper-style diagram (schematics.js). Clicking opens a
 * crisp 2D pop-out.
 */
/** Tint of the sticker's paper: full white under studio light, greyer in the darkroom. */
export const STICKER_PAPER = { light: 0xffffff, dark: 0x9aa0a8 };

export function createBenchSticker(mats, {
  position = new THREE.Vector3(5.6, 0.012, 3.65),
  width = 4.0,
  depth = 2.5,
  rotationY = 0,
  title = 'OPTICAL BENCH SCHEMATIC',
  drawSchematic = null,
  layoutOf = null,
} = {}) {
  const g = new THREE.Group();
  g.position.copy(position);
  g.rotation.y = rotationY;

  const canvas = document.createElement('canvas');
  canvas.width = 1024;
  canvas.height = 640;
  const ctx = enableRichText(canvas.getContext('2d'));

  const tex = new THREE.CanvasTexture(canvas);
  tex.colorSpace = THREE.SRGBColorSpace;
  tex.anisotropy = 16;

  // Thin laminated backing plate so the sticker looks physically adhered to the breadboard
  const plate = new THREE.Mesh(
    new THREE.BoxGeometry(width + 0.08, 0.014, depth + 0.08),
    mats.anodizedRing
  );
  plate.receiveShadow = true;
  g.add(plate);

  // Printed paper under a laminate: lit by the room like everything else, with no glow of its own.
  // (An emissive sheet read well in the darkroom but bloomed into a white patch.)
  const faceMat = new THREE.MeshStandardMaterial({
    map: tex,
    roughness: 0.55,
    metalness: 0.0,
    color: new THREE.Color(STICKER_PAPER.dark),
  });
  const face = new THREE.Mesh(new THREE.PlaneGeometry(width, depth), faceMat);
  face.rotation.x = -Math.PI / 2;
  face.position.y = 0.009;
  face.receiveShadow = true;
  g.add(face);

  // The schematic shows the layout only. It is drawn once, and again only when `layoutOf(state)`
  // (e.g. the number of trapped particles) changes, so the scenes' per-frame calls to redraw(state)
  // cost nothing otherwise; an open pop-out is told to copy the new sheet.
  let layoutKey;
  const draw = (state) => {
    drawStickerSheet(ctx, 1024, 640, title);
    if (typeof drawSchematic === 'function') drawSchematic(ctx, 1024, 640, state || {});
    tex.needsUpdate = true;
  };
  draw();
  g.userData.canvas = canvas;
  g.userData.redraw = (state) => {
    if (typeof layoutOf !== 'function' || !state) return;
    const key = JSON.stringify(layoutOf(state));
    if (key === layoutKey) return;
    layoutKey = key;
    draw(state);
    if (typeof document !== 'undefined') document.dispatchEvent(new CustomEvent('levisim:schematic-redrawn'));
  };
  g.userData.applyTheme = (mode) => { faceMat.color.setHex(mode === 'light' ? STICKER_PAPER.light : STICKER_PAPER.dark); };
  g.userData.copyToCanvas = (targetCanvas) => {
    if (!targetCanvas) return;
    targetCanvas.width = canvas.width;
    targetCanvas.height = canvas.height;
    enableRichText(targetCanvas.getContext('2d')).drawImage(canvas, 0, 0);
  };

  return g;
}
