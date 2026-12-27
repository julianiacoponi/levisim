import * as T from 'three';
import { RoundedBoxGeometry } from 'three/addons/geometries/RoundedBoxGeometry.js';

export function detailRover(bot) {
  const alloy = new T.MeshPhysicalMaterial({ color:0xb9cad9, metalness:.93, roughness:.25, anisotropy:.5 });
  const gold = new T.MeshStandardMaterial({ color:0xff952e, metalness:.65, roughness:.26 });
  const carbon = new T.MeshStandardMaterial({ color:0x222832, metalness:.45, roughness:.44 });
  const blue = new T.MeshBasicMaterial({ color:0x59dcff });
  const ceramic = new T.MeshPhysicalMaterial({ color:0xe1ebf2, clearcoat:.64, clearcoatRoughness:.17, roughness:.32 });
  const head = bot.children.find(c => c.isGroup && c.position.y === 1.14);
  function part(parent, geo, mat, x,y,z, ry=0) {
    const mesh = new T.Mesh(geo,mat);
    mesh.position.set(x,y,z);
    mesh.rotation.y = ry;
    mesh.castShadow = mesh.receiveShadow = true;
    parent.add(mesh);
    return mesh;
  }
  function ring(parent,r,t,mat,x,y,z,ry=0) {
    return part(parent,new T.TorusGeometry(r,t,8,48),mat,x,y,z,ry);
  }
  const box = (x,y,z,r) => new RoundedBoxGeometry(x,y,z,2,r);
  for (const mesh of bot.children) {
    if (mesh.geometry?.type === 'BoxGeometry' && mesh.position.y === .42) {
      mesh.geometry = box(.6,.28,.8,.046);
      mesh.material = ceramic;
    }
  }
  const dome = head.children[0];
  dome.geometry = new T.SphereGeometry(.27,64,40);
  dome.material = ceramic;
  const visor = head.children.find(m => m.material?.transmission === .5);
  Object.assign(visor.material,{ transmission:.24, opacity:.64, clearcoat:1, iridescence:.23, depthWrite:false });
  ring(head,.079,.009,gold,0,.26,.285);
  ring(head,.059,.004,alloy,0,.26,.289);
  ring(head,.042,.003,blue,0,.26,.291);
  part(head,new T.SphereGeometry(.012,12,8),blue,-.023,.283,.292);
  for (let i=-2;i<=2;i++)
    part(head,box(.012,.036,.012,.005),carbon,i*.026,.121,.238- i*i*.0014);
  for (const side of [-1,1]) {
    const yaw = side*Math.PI/2;
    ring(head,.067,.01,alloy,side*.331,.24,0,yaw);
    ring(head,.047,.005,blue,side*.334,.24,0,yaw);
    part(head,new T.CircleGeometry(.03,6),gold,side*.336,.24,0,yaw);
    ring(bot,.049,.008,alloy,side*.18,.4,.406);
    for (const z of [-.31,0,.31]) {
      ring(bot,.105,.009,carbon,side*.557,.17,z,yaw);
      ring(bot,.063,.007,gold,side*.559,.17,z,yaw);
      part(bot,new T.CircleGeometry(.023,6),alloy,side*.582,.17,z,yaw);
    }
    const elbow = side>0 ? [.43,.72,.24] : [-.45,.78,.22];
    const wrist = side>0 ? [.36,.7,.48] : [-.38,.88,.42];
    const route = [[side*.26,.93,-.04],[side*.46,.91,.08],elbow,wrist].map(v=>new T.Vector3(...v));
    part(bot,new T.TubeGeometry(new T.CatmullRomCurve3(route),24,.012,8),gold,side*.04,0,0);
    ring(bot,.052,.009,carbon,elbow[0]+side*.024,elbow[1],elbow[2],yaw);
  }
  for(let i=-3;i<=3;i++) part(bot,box(.012,.058,.012,.004),carbon,i*.024,.405,.402);
  if (typeof document === 'undefined') return;
  const canvas = document.createElement('canvas');
  if (!canvas?.getContext) return;
  canvas.width=512; canvas.height=160;
  const ctx=canvas.getContext('2d');
  if (!ctx?.fillText) return;
  ctx.fillStyle='#113b74'; ctx.fillRect(0,0,512,160);
  ctx.fillStyle='#ff9324'; ctx.fillRect(0,0,24,160);
  ctx.fillStyle='white'; ctx.font='bold 108px sans-serif'; ctx.fillText('FREIDA',50,120);
  const map=new T.CanvasTexture(canvas);
  map.colorSpace=T.SRGBColorSpace;
  part(bot,new T.PlaneGeometry(.18,.056),new T.MeshStandardMaterial({map}),-.148,.86,.291,-.45).rotation.x=-.15;
}
