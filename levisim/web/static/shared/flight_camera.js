import * as THREE from 'three';
import { PULSE_HEIGHT } from './quantum_jump.js';
import { BAY_FRACTION, outsideBay, travelPose } from './robot_shelf.js';

const clamp = x => Math.max(0, Math.min(1, x));
const ease = x => { x=clamp(x); return x*x*x*(10+x*(6*x-15)); };
const STEPS = 80;
const CLEARANCE = .36;

// Each uniform cubic B-spline span lies entirely inside its four control
// points' convex hull. Keep the whole span clear, including the near plane,
// even when a frame is skipped. Ease into any necessary rise over a few knots.
function clearEquipment(path, solids) {
  const box = new THREE.Box3();
  const floor = new Float32Array(path.length);
  for (let i=0; i<path.length-3; i++) {
    box.makeEmpty();
    for (let j=i; j<i+4; j++) box.expandByPoint(path[j]);
    box.expandByScalar(CLEARANCE);
    for (const {min,max} of solids) {
      if (max[0]<box.min.x || min[0]>box.max.x || max[2]<box.min.z ||
          min[2]>box.max.z || max[1]<box.min.y || min[1]>box.max.y) continue;
      for (let j=i; j<i+4; j++) floor[j] = Math.max(floor[j],max[1]+CLEARANCE+.01);
    }
  }
  const lift = new Float32Array(path.length);
  for (let i=0; i<path.length; i++) {
    const delta = floor[i]-path[i].y;
    if (delta<=0) continue;
    for (let j=Math.max(0,i-11); j<=Math.min(path.length-1,i+11); j++) {
      lift[j] = Math.max(lift[j],delta*(1-ease(Math.abs(i-j)/12)));
    }
  }
  for (let i=0; i<path.length; i++) path[i].y += lift[i];
}

function sample(points,u,out) {
  const t = clamp(u)*STEPS, i = Math.min(STEPS-1,Math.floor(t)), f = t-i;
  return out.copy(points[i]).multiplyScalar((1-f)**3/6)
    .addScaledVector(points[i+1],(4-6*f*f+3*f**3)/6)
    .addScaledVector(points[i+2],(1+3*f+3*f*f-3*f**3)/6)
    .addScaledVector(points[i+3],f**3/6);
}

/** Precompute the camera and focus together. Only two spline evaluations
 * remain per frame, with no damping history or per-frame collision sweep. */
export function planFlightCamera(tr,size,solids,position,target,aspect=1.6) {
  const {kind,from,to,route} = tr;
  const source = from.dock ? outsideBay(from) : from;
  const dest = to.dock ? outsideBay(to) : to;
  const eyes = [], aims = [];
  for(let i=-1;i<=STEPS+1;i++) {
    const u = clamp(i/STEPS);
    const p = travelPose(kind,from,to,u,route);
    const k = (u-(from.dock ? BAY_FRACTION : 0))/(from.dock || to.dock ? 1-BAY_FRACTION : 1);
    const bench = from.dock ? clamp(k) : 1-clamp(k);
    const focus = new THREE.Vector3(...p.pos);
    let scale = p.scale, extra = 0;
    if(kind==='apparate' && !p.inBay) {
      // The bot itself teleports. Follow the centre of the paired pulses
      // while it is absent, widening the view to include the trails.
      const transfer = ease((k-.315)/.35);
      focus.fromArray(source.pos).lerp(new THREE.Vector3(...dest.pos),transfer);
      extra = Math.sin(Math.PI*transfer);
      focus.y += PULSE_HEIGHT*extra;
      scale = THREE.MathUtils.lerp(source.scale,dest.scale,transfer);
    }
    const height = size.height*scale;
    const canopy = (p.canopy || 0)*scale;
    focus.y += .52*height+.62*canopy;
    const width = (size.x1-size.x0 + (p.spread||0))*scale;
    const distance = Math.max(3.65,3.8*height+4.4*canopy,2.7*width/Math.min(1.35,aspect))
      + 4.8*extra;
    const angle = -.39+.75*ease((bench-.55)/.43);
    const eye = new THREE.Vector3(Math.sin(angle),.285,Math.cos(angle))
      .multiplyScalar(distance).add(focus);
    // Blend in from the live orbit, including a departure from close-up.
    const blend = ease(u/(from.dock ? .32 : .235));
    eyes.push(eye.lerp(position,1-blend));
    aims.push(focus.lerp(target,1-blend));
  }
  clearEquipment(eyes,solids);
  return (u,eye,aim) => {
    sample(eyes,u,eye);
    sample(aims,u,aim);
  };
}
