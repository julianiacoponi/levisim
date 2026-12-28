import * as THREE from 'three';
import { plume } from './robot_flame.js';

const TAU = Math.PI*2;
const clamp = x => Math.max(0,Math.min(1,x));

// One coloured mesh for a scalloped frost layer and all the faceted
// icicles. The vertex colours grade from dense snow to blue, clear tips.
function iceShell(head) {
  const pos = [], colors = [], indices = [];
  const ice = new THREE.Color(0x5ba9df), white = new THREE.Color(0xf1fdff);
  function vertex(x,y,z,shade) {
    pos.push(x,y,z);
    colors.push(...ice.clone().lerp(white,clamp(shade)).toArray());
  }
  function strip(start,cols,rows) {
    for(let i=0;i<rows;i++) for(let j=0;j<cols;j++) {
      const a = start+i*cols+j, b = start+i*cols+(j+1)%cols;
      indices.push(a,b,a+cols,b,b+cols,a+cols);
    }
  }
  const facets = 60;
  for(let i=0;i<=10;i++) for(let j=0;j<facets;j++) {
    const a=TAU*j/facets, f=i/10;
    const lip = .12*Math.sin(a*7)+.073*Math.cos(a*13)+.061*Math.sin(a*21);
    const b = f*(1.025 + lip + .23*Math.sin(a)**2);
    const rough = .003*Math.sin(1.7*i+3.1*j);
    vertex((.206+rough)*Math.sin(b)*Math.sin(a),.174+(.161+rough)*Math.cos(b),
      (.183+rough)*Math.sin(b)*Math.cos(a),
      .98-.55*f**3+.19*Math.sin(i+j*3)+.15*Math.cos(23*a));
  }
  strip(0,facets,10);
  // Prism ridges, irregular shoulders, slight lean and a narrow wet tip.
  function spike(x,y,z,r,h,seed) {
    const base=pos.length/3, sides=7, widths=[.72,1,.71,.46,.24,.036];
    for(let i=0;i<widths.length;i++) for(let j=0;j<sides;j++) {
      const u=i/5, a=TAU*j/sides+seed+.24*u;
      const radius=r*widths[i]*(1+.17*Math.sin(seed+4*j));
      vertex(x+radius*Math.cos(a)+u*.007*Math.sin(seed),y-u*h,z+radius*Math.sin(a)+u*.008,
        .75-.55*u+.26*Math.cos(3*a)+.17*Math.sin(14*u+seed));
    }
    strip(base,sides,5);
  }
  for(let i=0;i<11;i++) {
    const x=(i-5)*.026;
    spike(x,.086-.006*Math.cos(i),.112-.021*(x/.13)**2,.01+.006*Math.sin(i*2)**2,.064+.089*Math.cos(2.07*i)**2,i);
  }
  for(const s of [-1,1]) for(let i=0;i<6;i++) {
    const a=.74+i*.305;
    spike(s*.179*Math.sin(a),.255+.021*Math.sin(i*5),.156*Math.cos(a),
      .011+.006*Math.cos(6*i)**2,.04+.06*Math.sin(4*i+s)**2,i+.4*s);
  }
  const geo=new THREE.BufferGeometry();
  geo.setAttribute('position',new THREE.Float32BufferAttribute(pos,3));
  geo.setAttribute('color',new THREE.Float32BufferAttribute(colors,3));
  geo.setIndex(indices);
  const surface=geo.toNonIndexed();
  geo.dispose();
  surface.computeVertexNormals();
  const mesh=new THREE.Mesh(surface,new THREE.MeshPhysicalMaterial({
    vertexColors:true,metalness:.09,roughness:.22,clearcoat:1,clearcoatRoughness:.09,
    side:THREE.DoubleSide,transparent:true,opacity:.91,emissive:0x15426a,emissiveIntensity:.39
  }));
  mesh.name='frost-crystals';
  mesh.material.forceSinglePass=true;
  head.add(mesh);
}

function instances(parent,geometry,material,count,name) {
  const mesh = new THREE.InstancedMesh(geometry,material,count);
  mesh.name=name;
  mesh.instanceMatrix.setUsage(THREE.DynamicDrawUsage);
  mesh.frustumCulled=false;
  mesh.userData.emitter=true;
  parent.add(mesh);
  return mesh;
}

export function thermalEffects(cold,hot) {
  iceShell(cold);
  const frost=plume('FROST');
  frost.position.set(0,.041,.108);
  frost.rotation.x=Math.PI;
  cold.add(frost);
  const vents=[-1,1].map(s=>{
    const steam=plume('STEAM',s*1.77);
    steam.position.set(.13*s,.264,.039);
    steam.rotation.z=-s*.32;
    hot.add(steam);
    return steam;
  });
  const drops=instances(hot,new THREE.SphereGeometry(1,16,10),new THREE.MeshPhysicalMaterial({
    color:0x4ab3ee,roughness:.09,clearcoat:1,transparent:true,opacity:.81,
    emissive:0x196bac,emissiveIntensity:.42,depthWrite:false
  }),10,'condensation');
  const shines=instances(hot,new THREE.SphereGeometry(1,8,6),
    new THREE.MeshBasicMaterial({color:0xe6ffff}),drops.count,'water-glints');
  const crystals=instances(cold,new THREE.OctahedronGeometry(1),
    new THREE.MeshBasicMaterial({color:0xbeefff}),34,'rime');
  const matrix=new THREE.Matrix4();
  return (time,heat) => {
    const t=time%3600;
    for(let i=0;i<drops.count;i++) {
      // Bead, creep down the temple, gather under the rim, then fall.
      // Keep the drop outside the screen and follow the capsule contour.
      const u=(t*(.33+.045*(i%4))+i*.381966)%1;
      const side=i%2 ? 1 : -1;
      const v=clamp((u-.17)/.59);
      const a=.53+2.01*v**1.65;
      const az=.82+.48*Math.sin(Math.PI*v)+.19*Math.sin(i*3.1+v*5);
      const falling=clamp((u-.76)/.24);
      const x=side*(.033+.17*Math.sin(a)*Math.sin(az)+.017*falling);
      const y=.17+.155*Math.cos(a)-.264*falling*falling;
      const z=.018+.166*Math.sin(a)*Math.cos(az)+.036*falling;
      const radius=(.011+.008*Math.cos(7*i)**2)*Math.sqrt(clamp(u*3.6))*(1-falling**3);
      const length=radius*(.86+.68*v+.77*falling);
      drops.setMatrixAt(i,matrix.makeScale(radius,length,radius).setPosition(x,y,z));
      shines.setMatrixAt(i,matrix.makeScale(.29*radius,.31*length,.23*radius)
        .setPosition(x-.32*radius,y+.33*length,z+.84*radius));
    }
    drops.instanceMatrix.needsUpdate=shines.instanceMatrix.needsUpdate=true;
    for(let i=0;i<crystals.count;i++) {
      const a=i*2.39996, b=.32+.73*(i%7)/6;
      const r=.004+.008*Math.sin(2*t+i)**6;
      crystals.setMatrixAt(i,matrix.makeScale(r,1.43*r,r).setPosition(.204*Math.sin(b)*Math.sin(a),
        .177+.16*Math.cos(b),.184*Math.sin(b)*Math.cos(a)));
    }
    crystals.instanceMatrix.needsUpdate=true;
    frost.userData.burn(t,.84,.49,.315+.064*Math.sin(3*t));
    vents.forEach((v,i)=>v.userData.burn(t,.66+.26*heat,.275,.32+.1*Math.sin(t*3+i)**2+.09*heat));
  };
}
