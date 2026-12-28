import * as THREE from 'three';

const RETURN_RADIUS = .41;

// Build the four paths and their side branches once. A fork starts on an
// actual vertex of its parent, so both sample the same moving displacement.
function arcGeometry() {
  const positions = [], uv = [], channels = [], triangles = [];
  const steps = 32;
  function strand(pole, start, count, turn) {
    for (let j=0; j<=count; j++) {
      const t = (start+j)/steps, q = j/count;
      const r = .266 + (RETURN_RADIUS-.266)*t + .084*Math.sin(Math.PI*t);
      const angle = pole*Math.PI/2 + turn*q;
      const v = positions.length/3;
      for (const side of [-1,1]) {
        positions.push(r*Math.sin(angle),-t,r*Math.cos(angle));
        uv.push(side,turn ? q : 0);
        channels.push(pole,turn);
      }
      if (j) triangles.push(v-2,v-1,v,v,v-1,v+1);
    }
  }
  for (let i=0; i<4; i++) {
    strand(i,0,steps,0);
    strand(i,6+i,6,.94);
    strand(i,13-i,8,-1.15);
    strand(i,21+i,5,.82);
  }
  const geo = new THREE.BufferGeometry();
  geo.setAttribute('position',new THREE.Float32BufferAttribute(positions,3));
  geo.setAttribute('uv',new THREE.Float32BufferAttribute(uv,2));
  geo.setAttribute('channel',new THREE.Float32BufferAttribute(channels,2));
  geo.setIndex(triangles);
  return geo;
}

// Stagger the four poles so even a short shelf crossing gets a burst.
// The bolt tip, contact flash and sparks all use the same strike time.
const timing = `
  uniform float seconds;
  float strike(float pole) {
    return seconds*2.35 + .25*pole + .04*sin(8.*seconds+pole);
  }
  float hash(float x) { return fract(sin(x)*4375.37); }
`;

export function addDischarge(column, contact, beam, deflect) {
  const {uniforms} = beam;
  const ring = new THREE.Mesh(new THREE.TorusGeometry(RETURN_RADIUS,.017,6,28),beam);
  ring.rotation.x = Math.PI/2;
  contact.add(ring);

  function emitter(parent, name, geometry, vertexShader, fragmentShader) {
    const material = new THREE.ShaderMaterial({
      uniforms, vertexShader, fragmentShader, transparent:true, depthWrite:false,
      toneMapped:false, side:THREE.DoubleSide, forceSinglePass:true
    });
    const mesh = new THREE.Mesh(geometry,material);
    mesh.name = name;
    mesh.userData.emitter = true;
    parent.add(mesh);
  }

  emitter(column,'rf-arcs',arcGeometry(),`
    ${timing}
    ${deflect}
    uniform float footprint;
    attribute vec2 channel;
    varying vec4 bolt;
    varying float current;
    // Reroute the discharge in quick, eased steps, independently per pole.
    float noiseAt(float seed, float tick) {
      float n = floor(tick) + seed;
      return mix(hash(n),hash(n+1.),smoothstep(.38,1.,fract(tick)));
    }
    void main() {
      float u = -position.y, pole = channel.x, branch = channel.y;
      float tick = seconds*12. + pole*3.71;
      float seed = 59.*u + 17.*pole;
      float scale = length(modelViewMatrix[0].xyz);
      float stretch = length(modelViewMatrix[1].xyz)/max(.001,scale);
      float looseness = smoothstep(.04,2.4,stretch);
      vec3 p = position;
      vec2 radial = normalize(p.xz);
      float span = -modelViewMatrix[3].z/max(.001,projectionMatrix[1][1]*scale);
      // The tangent kinks while the tips stay pinned to the coil and ring.
      float loose = looseness*min(1.,5.*min(u,1.-u));
      vec2 jitter = vec2(noiseAt(seed,tick),noiseAt(seed+31.,tick))-.5;
      p.xz += loose*(.23*jitter.x*vec2(radial.y,-radial.x)+.075*jitter.y*radial);
      float fork = step(.01,abs(branch));
      // A fork can fan out in mid-air but must clear the shelf and desk.
      p.xz += radial*loose*.25*uv.y;
      float limit = clamp(footprint-.09,.51,.71);
      p.xz *= min(1.,limit/length(p.xz));
      p = deflect(p);
      float flash = noiseAt(13.*branch,tick);
      float brightness = mix(1.,looseness*smoothstep(.10,.74,flash),fork);
      float width = clamp(.0055*span,.068,.15)*(1.-.26*fork)*(1.-.67*uv.y);
      // Face each strip across the view, keeping the endpoints level.
      vec2 right = normalize(vec2(modelViewMatrix[0].x,modelViewMatrix[2].x)+vec2(.0001,0.));
      p.xz += right*uv.x*width;
      bolt = vec4(uv.x, u, mod(pole,2.), brightness*(1.-uv.y*uv.y));
      current = .76+.24*flash+.65*smoothstep(.83,1.,u)*(1.-smoothstep(0.,.26,fract(strike(pole))));
      gl_Position = projectionMatrix*modelViewMatrix*vec4(p,1.);
    }`,`
    uniform vec3 tint, alternate;
    uniform float phase, power;
    varying vec4 bolt;
    varying float current;
    void main() {
      float d = abs(bolt.x);
      float core = 1.-smoothstep(.04,.44,d);
      float pulse = pow(max(0.,cos(6.283185*(phase-bolt.y))),8.);
      vec3 hue = mix(tint,alternate,bolt.z);
      float heat = clamp(.48*core+.46*pulse+.65*(current-.85),0.,1.);
      float alpha = min(1.,current*(core+.72*(1.-d)*(1.-d)));
      gl_FragColor = vec4(mix(hue,vec3(1.),heat),power*bolt.w*alpha);
      #include <colorspace_fragment>
    }`);

  // A contact flash and five short ballistic streaks per pole, in one draw.
  // Local to the contact, so a tall column never stretches the sparks.
  const sparks = new THREE.InstancedBufferGeometry().copy(new THREE.PlaneGeometry(2,2));
  sparks.instanceCount = 24;
  emitter(contact,'rf-sparks',sparks,`
    ${timing}
    uniform float footprint, gap;
    varying vec2 point;
    varying float light, polarity;
    void main() {
      float id = float(gl_InstanceID);
      float pole = floor(id/6.), spark = mod(id,6.);
      float angle = pole*1.57079633;
      vec2 origin = ${RETURN_RADIUS}*vec2(sin(angle),cos(angle));
      float cycle = strike(pole);
      float age = fract(cycle);
      float seed = id*7.31+floor(cycle);
      float t = clamp(age/(.31+.16*hash(seed)),0.,1.);
      // On a narrow ledge send the sparks skimming back across the ring.
      // Clamping both ends to the footprint also bounds the path between them.
      float room = smoothstep(.43,1.2,footprint);
      float a = angle + 3.141593*(1.-room) + 4.8*(hash(seed+2.)-.5);
      vec2 end = origin + vec2(sin(a),cos(a))*(.35+.46*hash(seed+6.));
      end *= min(1.,(footprint-.02)/max(.001,length(end)));
      vec2 run = end-origin;
      float lift = min(.14+.32*hash(seed+8.),.65*gap);
      vec3 p = vec3(origin.x,0.,origin.y);
      float size = .135;
      light = 1.-smoothstep(0.,.33,age);
      vec2 axis = vec2(1.,0.);
      if (spark > 0.) {
        p += vec3(run.x*t,4.*lift*t*(1.-t),run.y*t);
        vec3 velocity = mat3(modelViewMatrix)*vec3(run.x,4.*lift*(1.-2.*t),run.y);
        axis = normalize(velocity.xy+vec2(.0001));
        size = .035*(1.-.45*t);
        light = 1.-t*t;
      }
      vec4 view = modelViewMatrix*vec4(p,1.);
      float scale = length(modelViewMatrix[0].xyz);
      float span = -view.z/max(.001,projectionMatrix[1][1]*scale);
      vec2 extent = vec2(spark>0. ? 3.9 : 1.,1.)*size*scale*clamp(.065*span,1.,2.);
      view.xy += mat2(axis,vec2(-axis.y,axis.x))*(position.xy*extent);
      gl_Position = projectionMatrix*view;
      point = position.xy;
      polarity = mod(pole,2.);
    }`,`
    uniform vec3 tint, alternate;
    uniform float power;
    varying vec2 point;
    varying float light, polarity;
    void main() {
      float r = length(point);
      vec3 hue = mix(tint,alternate,polarity);
      gl_FragColor = vec4(mix(hue,vec3(1.),1.-smoothstep(.1,.77,r)),
        power*light*(1.-smoothstep(.25,1.,r)));
      #include <colorspace_fragment>
    }`);
}
