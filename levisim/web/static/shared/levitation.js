import * as THREE from 'three';

const UP = new THREE.Vector3(0,1,0);

// The filaments and their impact share a clock. A crest moves down the
// column, hits the surface, then spreads out in a ring on that surface.
export function liftField(robot, electric) {
  const rig = new THREE.Group(), column = new THREE.Group(), contact = new THREE.Group();
  rig.name = electric ? 'rf-levitation' : 'levitation';
  column.name = 'lift-column';
  contact.name = electric ? 'rf-contact' : 'web-contact';
  rig.add(column,contact);
  robot.add(rig);
  robot.userData.levitation = rig;
  rig.visible = false;
  rig.scale.setScalar(.0001);

  const uniforms = {
    phase: {value:0}, power: {value:0},
    tint: {value:new THREE.Color(electric ? 0x21deff : 0x50ff94)},
    alternate: {value:new THREE.Color(electric ? 0xa579ff : 0x50ff94)}
  };
  const beam = new THREE.ShaderMaterial({
    uniforms, transparent:true, depthWrite:false, toneMapped:false,
    vertexShader:`
      varying vec3 local;
      void main() {
        local = position;
        gl_Position = projectionMatrix * modelViewMatrix * vec4(position,1.);
      }`,
    fragmentShader:`
      uniform vec3 tint, alternate;
      uniform float phase, power;
      varying vec3 local;
      void main() {
        float crest = pow(max(0.,cos(6.283185*(phase + local.y))),8.);
        vec3 hue = mix(tint,alternate,step(abs(local.z),abs(local.x)));
        gl_FragColor = vec4(mix(hue,vec3(1.),.68*crest),power*(.72+.28*crest));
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
        float light = .48*glow + .98*ring + .55*hit*glow;
        gl_FragColor = vec4(mix(hue,vec3(1.),.58*ring+.32*hit*glow),power*fade*min(1.,light));
        #include <colorspace_fragment>
      }`
  });
  const pool = new THREE.Mesh(new THREE.PlaneGeometry(2,2),pressure);
  pool.name = 'pressure-wave';
  pool.userData.emitter = true;
  pool.rotation.x = -Math.PI/2;
  contact.add(pool);

  function update(t, state, strength, height, spin, width) {
    rig.visible = strength>.01;
    if (!rig.visible) {
      rig.scale.setScalar(.0001);
      return;
    }
    // Cancel pitch and roll. Only the column stretches, so the end ring
    // stays flat and full size even while the robot charges up or banks.
    rig.quaternion.copy(robot.quaternion).invert();
    rig.position.set(0,height,0).applyQuaternion(rig.quaternion);
    rig.rotateOnAxis(UP,robot.rotation.y+spin);
    // Keep the contact a hair above the surface to avoid depth flicker.
    const reach = height+state.levReach-.012;
    contact.position.y = -reach;
    column.scale.y = reach;
    const radius = Math.min(width,state.levRadius/(electric ? .42 : .60));
    rig.scale.set(radius,1,radius);
    pool.scale.setScalar(Math.min(1.42,state.levRadius/radius));
    uniforms.phase.value = (t*(electric ? 2.45 : 1.8))%1;
    uniforms.power.value = strength;
  }
  return {rig,column,contact,beam,update};
}
