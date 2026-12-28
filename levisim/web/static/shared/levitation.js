import * as THREE from 'three';
import { addDischarge } from './rf_discharge.js';

const UP = new THREE.Vector3(0,1,0);

const deflect = `
  uniform vec2 bend;
  uniform float bendEnd;
  vec3 deflect(vec3 p) {
    // Near a low shelf take the first few rings almost horizontally
    // over the lip, then let the column drop on the far side.
    float u = clamp(-p.y, 0., 1.);
    p.xz += bend * smoothstep(.02, max(.16, bendEnd), u);
    p.y += max(0., .16-bendEnd) * min(u/.16, (1.-u)/.84);
    return p;
  }`;

// The filaments and their impact share a clock. A crest moves down the
// column, hits the surface, then spreads out in a ring on that surface.
export function liftField(robot, electric) {
  const rig = new THREE.Group(), column = new THREE.Group(), contact = new THREE.Group();
  rig.name = electric ? 'rf-levitation' : 'levitation';
  column.name = 'lift-column';
  contact.name = electric ? 'rf-contact' : 'web-contact';
  const base = new THREE.Group();
  base.name = 'floor-field';
  base.add(column,contact);
  rig.add(base);
  robot.add(rig);
  robot.userData.levitation = rig;
  rig.visible = false;
  rig.scale.setScalar(.0001);

  const uniforms = {
    phase: {value:0}, power: {value:0},
    seconds: {value:0}, footprint: {value:0}, gap: {value:0},
    bend: {value:new THREE.Vector2()}, bendEnd: {value:1},
    strandRadius: {value:electric ? .026 : .01},
    tint: {value:new THREE.Color(electric ? 0x21deff : 0x50ff94)},
    alternate: {value:new THREE.Color(electric ? 0xa579ff : 0x50ff94)}
  };
  const beam = new THREE.ShaderMaterial({
    uniforms, transparent:true, depthWrite:false, toneMapped:false,
    vertexShader:`
      ${deflect}
      uniform float strandRadius;
      varying vec3 local;
      void main() {
        local = position;
        vec3 p = position;
        // Keep distant filaments legible in a wide or portrait view. Only
        // widen across the strand, leaving its vertical endpoints fixed.
        float scale = length(modelViewMatrix[0].xyz);
        float span = -modelViewMatrix[3].z / max(.001, projectionMatrix[1][1]*scale);
        p.xz += normal.xz * strandRadius * clamp(.08*span-1., 0., 1.5);
        p = deflect(p);
        gl_Position = projectionMatrix * modelViewMatrix * vec4(p,1.);
      }`,
    fragmentShader:`
      uniform vec3 tint, alternate;
      uniform float phase, power;
      varying vec3 local;
      void main() {
        float crest = pow(max(0.,cos(6.283185*(phase + local.y))),8.);
        vec3 hue = mix(tint,alternate,step(abs(local.z),abs(local.x)));
        gl_FragColor = vec4(mix(hue,vec3(1.),.68*crest),power*(.86+.14*crest));
        #include <colorspace_fragment>
      }`
  });
  const pressure = new THREE.ShaderMaterial({
    uniforms, transparent:true, depthWrite:false, toneMapped:false,
    vertexShader:`
      varying vec2 p;
      void main() {
        p = position.xy;
        gl_Position = projectionMatrix * modelViewMatrix * vec4(position,1.);
      }`,
    fragmentShader:`
      uniform vec3 tint, alternate;
      uniform float phase, power;
      varying vec2 p;
      void main() {
        float r = length(p);
        float wave = fract(phase);
        float width = .036 + .48*fwidth(r);
        float ring = (1.-smoothstep(0.,width,abs(r-wave))) * (1.-wave*wave);
        float hit = pow(1.-wave,3.);
        float glow = exp(-4.8*r*r);
        float fade = 1.-smoothstep(.76,1.,r);
        vec3 hue = mix(tint,alternate,smoothstep(-.13,.13,abs(p.x)-abs(p.y)));
        float light = .58*glow + .42*glow*glow*glow + .98*ring + .55*hit*glow;
        gl_FragColor = vec4(mix(hue,vec3(1.),.58*ring+.32*hit*glow),power*fade*min(1.,light));
        #include <colorspace_fragment>
      }`
  });
  const pool = new THREE.Mesh(new THREE.PlaneGeometry(2,2),pressure);
  pool.name = 'pressure-wave';
  pool.userData.emitter = true;
  pool.rotation.x = -Math.PI/2;
  contact.add(pool);
  if (electric) addDischarge(column,contact,beam,deflect);

  const lower = {root:base, column, contact, pool, uniforms};
  const inward = new THREE.Vector2();
  let upper;

  // Share the batched geometry and clock, but not the bend or power. Clone
  // before the lab adds picking references to the meshes' userData.
  rig.userData.prepareUpper = () => {
    const root = base.clone();
    const upperBeam = beam.clone();
    upperBeam.uniforms.phase = uniforms.phase;
    upperBeam.uniforms.seconds = uniforms.seconds;
    // The short projection must fit the exact width of its landing pad.
    upperBeam.uniforms.strandRadius.value = 0;
    root.traverse(o => {
      if (!o.isMesh) return;
      o.material = o.material === beam ? upperBeam : o.material.clone();
      o.material.uniforms = upperBeam.uniforms;
    });
    root.name = 'upper-field';
    root.visible = false;
    rig.add(root);
    upper = {root, column:root.getObjectByName(column.name), contact:root.getObjectByName(contact.name),
      pool:root.getObjectByName(pool.name), uniforms:upperBeam.uniforms};
  };

  function project(part, power, reach, width, clearance, shift=0, bendEnd=1) {
    const {root, column, contact, pool, uniforms} = part;
    root.visible = power > 0;
    uniforms.power.value = power;
    if (!root.visible) {
      root.scale.setScalar(.0001);
      return;
    }
    root.scale.set(width,1,width);
    const bend = uniforms.bend.value.copy(inward).multiplyScalar(shift/width);
    uniforms.bendEnd.value = bendEnd;
    column.scale.y = reach;
    contact.position.set(bend.x,-reach,bend.y);
    pool.scale.setScalar(Math.min(1.42,clearance/width));
    uniforms.footprint.value = pool.scale.x;
    uniforms.gap.value = reach;
  }

  function update(t, state, strength, height, spin, width) {
    rig.visible = strength>.01;
    if (!rig.visible) {
      rig.scale.setScalar(.0001);
      return;
    }
    // Cancel pitch and roll, leaving both impact rings parallel to the floor.
    rig.scale.setScalar(1);
    rig.quaternion.copy(robot.quaternion).invert();
    rig.position.set(0,height,0).applyQuaternion(rig.quaternion);
    const yaw = robot.rotation.y+spin;
    rig.rotateOnAxis(UP,yaw);
    uniforms.phase.value = (t*(electric ? 2.45 : 1.8))%1;
    uniforms.seconds.value = t;
    const reach = height+state.levReach-.012;
    const edge = state.levEdge;
    if (!edge) {
      if (upper) upper.root.visible = false;
      project(lower,strength,reach,width,2);
      return;
    }

    // Transfer power over one footprint. Never interpolate the contact height:
    // both rings must stay on their own surfaces, even when the guide banks.
    const band = edge.band ?? (electric ? .42 : .78);
    const mix = THREE.MathUtils.smoothstep(edge.inset,-band,band);
    const upperReach = height+edge.reach-.012;
    const upperWidth = width*(.4+.6*mix), floorWidth = width*(1-.6*mix);
    const inside = Math.max(edge.inset,upperWidth*(electric ? .43 : .61));
    const margin = floorWidth*(electric ? .60 : .88);
    const outside = Math.max(-edge.inset,margin);
    // Express the fixed edge normal in the spinning field's frame.
    const c = Math.cos(yaw), s = Math.sin(yaw);
    inward.set(c*edge.nx-s*edge.nz,s*edge.nx+c*edge.nz);
    // Unfold the elbow as the whole field moves clear of the edge.
    const bendEnd = THREE.MathUtils.clamp(.85*upperReach/reach + outside-margin,0,1);
    project(lower,strength*(1-mix),reach,floorWidth,outside,-outside-edge.inset,bendEnd);
    project(upper,strength*mix,upperReach,upperWidth,inside,inside-edge.inset);
  }
  return {rig,column,contact,beam,update};
}
