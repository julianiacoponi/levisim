import * as THREE from 'three';

export const PULSE_HEIGHT = 4.85;

// Two photon colours, one draw per effect. The moving points are billboards
// in world units so the same effect works in a portrait and across a lab.
function photons(bridge) {
  const count = bridge ? 224 : 584;
  const geometry = new THREE.InstancedBufferGeometry();
  const quad = new THREE.PlaneGeometry(1,1);
  geometry.setIndex(quad.index);
  geometry.setAttribute('position',quad.attributes.position);
  geometry.setAttribute('indexInPair',new THREE.InstancedBufferAttribute(
    Float32Array.from({length:count},(_,i) => i),1));
  geometry.instanceCount = count;
  const uniforms = {
    phase: {value:0}, end: {value:new THREE.Vector3()}, inward: {value:0}
  };
  const material = new THREE.ShaderMaterial({
    uniforms, defines: bridge ? { TRANSFER: 1 } : {},
    transparent:true, depthWrite:false, toneMapped:false,
    vertexShader: `
      attribute float indexInPair;
      uniform float phase, inward;
      uniform vec3 end;
      varying vec2 uvp;
      varying vec3 tint;
      varying float strength;
      const float tau = 6.2831853;
      void main() {
        float i = floor(indexInPair*.5), side = mod(indexInPair,2.);
        float signX = side*2.-1., t = phase;
        float seed = fract(i*.618034);
        tint = mix(vec3(1.,.04,.23),vec3(.025,.55,1.),side);
        uvp = position.xy*2.;
        vec3 center;
        float size;
        #ifdef TRANSFER
          // The conjugate pulses follow the same lifted arc with opposite phase.
          float tail = i/112.;
          float u = clamp(1.05*t-.24*tail,0.,1.);
          u = u*u*u*(10.+u*(6.*u-15.));
          float a = u*tau*3.5;
          float width = .43*sin(3.141593*u)*signX;
          center = end*u + vec3(0.,${PULSE_HEIGHT}*sin(3.141593*u),0.);
          center += vec3(width*cos(a),width*sin(a),width*cos(a));
          strength = smoothstep(0.,.09,u)*(1.-smoothstep(.93,1.,u))*(1.-tail);
          size = .06+.42*pow(1.-tail,6.);
        #else
          float w = mix(t,1.-t,inward);
          float extent = smoothstep(0.,.79,w);
          float angle = tau*(i/108.+side*.5+.8*w);
          strength = smoothstep(0.,.13,w)*(1.-smoothstep(.58,1.,w));
          if(i<108.) {
            // A pair of helical wavefronts wind around the cavity.
            float f = i/108.;
            float a = angle+tau*f;
            float radius = (.17+.62*extent)*(.84+.13*sin(tau*f));
            center = vec3(radius*cos(a),.94+extent*(f-.5)*1.58,radius*sin(a));
            size = .065+.08*pow(.5+.5*cos(tau*(f-w*2.)),4.);
          } else if (i<204.) {
            float a = tau*(i-108.)/96.;
            float radius = (.12+.84*w)*(.97+.08*signX);
            center = vec3(radius*cos(a),.95+signX*extent*(.82+.08*sin(a*3.+tau*w)),radius*sin(a));
            size = .079;
          } else {
            // Fine spectral sparks and the white-hot centre of the jump.
            float a = tau*seed;
            float d = (.19+1.07*fract(i*.4274))*pow(w,.73);
            center = vec3(d*cos(a),.95+signX*(fract(i*.3647)-.5)*1.76*w,d*sin(a));
            size = .055+.15*pow(seed,4.);
            strength *= .72+.28*sin(23.*t+i);
            if(i>290.5) {
              center = vec3(0.,.95,.04);
              size = 1.65;
              strength = 1.-smoothstep(.01,.28,w);
              tint = vec3(.79,.48,1.);
            }
          }
        #endif
        vec4 mv = modelViewMatrix*vec4(center,1.);
        mv.xy += position.xy*size*length(modelViewMatrix[0].xyz);
        gl_Position = projectionMatrix*mv;
      }`,
    fragmentShader: `
      varying vec2 uvp;
      varying vec3 tint;
      varying float strength;
      void main() {
        float r = length(uvp);
        float core = exp(-24.*r*r);
        float flare = exp(-35.*min(abs(uvp.x),abs(uvp.y)))*(1.-smoothstep(.08,1.,r));
        float a = strength*(core+.46*exp(-5.*r*r)+.65*flare);
        gl_FragColor = vec4(mix(tint,vec3(1.),core),clamp(a,0.,1.));
        #include <colorspace_fragment>
      }`
  });
  const mesh = new THREE.Mesh(geometry,material);
  mesh.userData.emitter = true;
  mesh.frustumCulled = false;
  mesh.renderOrder = 4;
  return mesh;
}

export function quantumSparkle(pos,size=1,inward=false) {
  const mesh = photons(false);
  mesh.name = 'quantum-sparkle';
  mesh.position.set(...pos);
  mesh.userData.set = (t, collapse=inward) => {
    mesh.visible = t>0 && t<1;
    mesh.scale.setScalar(mesh.visible ? size : .0001);
    mesh.material.uniforms.inward.value = collapse ? 1 : 0;
    mesh.material.uniforms.phase.value = t;
  };
  mesh.userData.set(0);
  return mesh;
}

export function photonTransfer(from,to) {
  const mesh = photons(true);
  mesh.name = 'photon-transfer';
  mesh.position.fromArray(from.pos);
  mesh.position.y += .95*from.scale;
  const end = mesh.material.uniforms.end.value.fromArray(to.pos);
  end.y += .95*to.scale;
  end.sub(mesh.position);
  mesh.userData.set = t => {
    mesh.visible = t>0 && t<1;
    mesh.material.uniforms.phase.value = t;
  };
  mesh.userData.set(0);
  return mesh;
}
