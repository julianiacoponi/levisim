import * as THREE from 'three';

// One camera-facing sheet per emitter. Keep its long axis fixed to the nozzle
// as the robot turns, including when a portrait borrows it from the lab.
export function plume(kind, seed = 0) {
  const material = new THREE.ShaderMaterial({
    uniforms: { time: { value: seed }, power: { value: 1 } },
    defines: { [kind]: 1 },
    transparent: true, depthWrite: false, side: THREE.DoubleSide, toneMapped: false,
    vertexShader: `
      varying vec2 vUv;
      void main() {
        vUv = uv;
        vec4 p = modelViewMatrix * vec4(0., position.y, 0., 1.);
        vec2 axis = modelViewMatrix[1].xy;
        vec2 right = vec2(axis.y, -axis.x) / max(length(axis), .00001);
        p.xy += right * position.x * length(modelViewMatrix[0].xyz);
        gl_Position = projectionMatrix * p;
      }`,
    fragmentShader: `
      varying vec2 vUv;
      uniform float time, power;
      float hash(vec2 p) {
        vec3 a = fract(p.xyx * vec3(.1031,.103,.0973));
        a += dot(a, a.yzx + 33.33);
        return fract((a.x + a.y)*a.z);
      }
      float noise(vec2 p) {
        vec2 i = floor(p), f = fract(p);
        f = f*f*(3.-2.*f);
        return mix(mix(hash(i),hash(i+vec2(1,0)),f.x),
                   mix(hash(i+vec2(0,1)),hash(i+1.),f.x),f.y);
      }
      void main() {
        float x = 2.*vUv.x-1., y = vUv.y;
        #if defined(STEAM)
          // Expanding curls advected up from each warm vent.
          float age = time*1.6;
          float curl = noise(vec2(x*1.7,y*2.7-age));
          float d = x + (.13+.29*y)*sin(9.*y-2.2*age) + (curl-.5)*.8*y;
          vec2 flow = vec2(d*3.,y*4.-age);
          float billow = noise(flow+curl*1.7)*.67 + .24*noise(flow*2.33) + .09*noise(flow*5.2);
          float edge = 1.-smoothstep(.06,.27+.58*y,abs(d));
          float wisps = smoothstep(.27,.74,billow)*edge;
          vec3 color = mix(vec3(.41,.59,.78),vec3(.98,.98,1.),billow);
          float alpha = .67*wisps*smoothstep(.0,.11,y)*(1.-smoothstep(.34,1.,y));
        #elif defined(FROST)
          vec2 flow = vec2(3.2*x, 3.8*y-time*1.6);
          float drift = noise(flow*.75);
          float fog = noise(flow+drift) + .4*noise(flow*2.7-drift);
          float r = abs(x + y*(drift-.5));
          float edge = 1.-smoothstep(.15,.83,r);
          vec3 color = mix(vec3(.045,.38,.9),vec3(.72,1.,1.),fog*.72);
          float alpha = .7*edge*smoothstep(.22,1.,fog)*sin(3.14*y);
        #elif defined(EXHAUST)
          // Compressed blue throat, shock cells and a ragged amber plume.
          vec2 flow = vec2(x*3., y*5.-time*10.);
          float eddy = noise(flow) - .5 + .45*(noise(flow*2.7)-.5);
          float cell = .5+.5*cos(31.*y - 1.4*sin(time*8.));
          float r = abs(x + y*.22*eddy);
          float width = .44*(1.-.7*y) + .11*cell + .36*y*eddy;
          float heat = 1.-smoothstep(.0, max(.05,width), r);
          heat *= 1.-smoothstep(.3,1.,y+.19*eddy);
          float core = smoothstep(.45,1.04,heat+.24*cell-.26*y);
          vec3 edge = mix(vec3(.012,.065,.95),vec3(1.,.068,.002),smoothstep(.3,.68,y));
          vec3 color = mix(edge,vec3(.045,.64,1.),heat*heat);
          color = mix(color, vec3(1.,.99,.84),core);
          float alpha = heat*1.55 + .52*exp(-4.*r)*(1.-y);
        #else
          // Advect two scales of noise up the flame. The root stays pinned
          // to the antenna while separate tips curl and break away above it.
          vec2 flow = vec2(3.2*x,3.8*y-3.1*time);
          float curl = noise(flow*.68)-.5;
          float r = abs(x - y*(.25*sin(5.*time-8.*y)+.58*curl));
          float eddy = .72*noise(flow+curl)+.28*noise(2.6*flow);
          float edge = .27 + .24*sin(5.1*y) - .26*y + (.23+.48*y)*(eddy-.51);
          float fork = abs(x+.24+.17*sin(y*14.-time*6.));
          float heat = max(edge-r,.28+.26*eddy-fork-.52*y);
          heat = min(heat,.21+1.75*y-abs(x));
          float core = smoothstep(.02,.35,heat+.09-.66*y);
          vec3 color = mix(vec3(1.,.009,.001),vec3(1.,.32,.004),smoothstep(-.015,.25,heat));
          color = mix(color,vec3(1.,.99,.48),core);
          float alpha = smoothstep(-.065,.025,heat) + .35*exp(-3.*r-2.*y);
          alpha *= smoothstep(0.,.07,y);
        #endif
        #ifndef STEAM
        // Sparse glowing flecks advect in the same direction as the flow.
        vec2 cells = vec2(x*5., y*4.-time*3.4);
        float id = hash(floor(cells));
        vec2 delta = fract(cells)-vec2(.24+.5*id,.5);
        float ember = step(.8,id)*(1.-smoothstep(.025,.17,length(delta*vec2(1.,.45))));
        ember *= smoothstep(.23,.55,y)*(1.-smoothstep(.56,1.,abs(x)));
        #ifdef FROST
          color = mix(color,vec3(.75,1.,1.),ember);
        #else
          color = mix(color,vec3(1.,.55,.062),ember);
        #endif
        alpha = min(1.,alpha+ember)*(1.-smoothstep(.76,1.,y));
        #endif
        gl_FragColor = vec4(color, alpha * power);
        #include <colorspace_fragment>
      }`
  });
  material.forceSinglePass = true;
  const mesh = new THREE.Mesh(new THREE.PlaneGeometry(1,1).translate(0,.5,0),material);
  mesh.name = { EXHAUST: 'jet-flame', HEAT: 'stokes-flame', FROST: 'anti-mist', STEAM:'steam' }[kind];
  mesh.userData.emitter = true;
  mesh.renderOrder = 2;
  mesh.userData.burn = (t, power, width, length) => {
    mesh.visible = power > .01;
    mesh.scale.set(mesh.visible ? width : .0001, mesh.visible ? length : .0001, 1);
    material.uniforms.time.value = t + seed;
    material.uniforms.power.value = Math.sqrt(power);
  };
  return mesh;
}
