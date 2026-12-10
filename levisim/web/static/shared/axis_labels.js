/**
 * Floating labels and angle arcs for arrows drawn in a 3D scene (the cavity lab's mode-orientation
 * arrows at the focus): a label is a sprite that always faces the camera, drawn on a canvas with
 * the labs' subscripts (T_{eff}, Θ_dyn); an arc marks the angle between two directions in the
 * horizontal plane, from the angle convention of an arrow turned by rotation.y = a, which points
 * along (cos a, 0, -sin a).
 */
import * as THREE from 'three';
import { enableRichText } from './rich_text.js';

/** The unit direction in the horizontal plane of an arrow turned by rotation.y = `a`. */
export function planeDirection(a, target = new THREE.Vector3()) {
  return target.set(Math.cos(a), 0, -Math.sin(a));
}

/**
 * A label that floats in the scene, always facing the camera and drawn over what is in front of it:
 * `text` (with subscripts as in rich_text.js) in `color` on a dark rounded tag, `height` world
 * units tall. label.userData.setText(text) redraws it when the text changes.
 */
export function createFloatingLabel(text, { color = '#e2e8f0', height = 0.1, name = 'floating-label' } = {}) {
  const canvas = typeof document !== 'undefined' && document.createElement ? document.createElement('canvas') : null;
  const W = 512, H = 112;
  if (canvas) { canvas.width = W; canvas.height = H; }
  const ctx = canvas && canvas.getContext ? enableRichText(canvas.getContext('2d')) : null;
  const tex = canvas ? new THREE.CanvasTexture(canvas) : null;
  if (tex) { tex.colorSpace = THREE.SRGBColorSpace; tex.anisotropy = 4; }
  const mat = new THREE.SpriteMaterial({ map: tex, transparent: true, depthTest: false, depthWrite: false, toneMapped: false });
  const sprite = new THREE.Sprite(mat);
  sprite.name = name;
  sprite.renderOrder = 20;
  sprite.center.set(0.5, 0.5);
  let current = null;
  const draw = (t) => {
    if (t === current) return false;
    current = t;
    sprite.userData.text = t;
    if (!ctx) return true;
    ctx.clearRect(0, 0, W, H);
    ctx.font = '700 56px Arial, Helvetica, sans-serif';
    const w = Math.min(W - 8, Math.max(80, ctx.measureText(t).width + 44));
    const x0 = (W - w) / 2;
    ctx.fillStyle = 'rgba(6, 11, 18, 0.78)';
    ctx.strokeStyle = color;
    ctx.lineWidth = 4;
    ctx.beginPath();
    if (ctx.roundRect) ctx.roundRect(x0, 10, w, H - 20, 26); else ctx.rect(x0, 10, w, H - 20);
    ctx.fill();
    ctx.stroke();
    ctx.fillStyle = color;
    ctx.textAlign = 'center';
    ctx.textBaseline = 'middle';
    ctx.fillText(t, W / 2, H / 2 + 2, W - 30);
    if (tex) tex.needsUpdate = true;
    return true;
  };
  draw(text);
  sprite.scale.set(height * W / H, height, 1);
  sprite.userData.setText = draw;
  return sprite;
}

/**
 * An arc in the horizontal plane at radius `radius`, from the direction of angle `a0` to that of
 * `a1` (the angles of arrows turned by rotation.y), as a thin tube in `color`, with a small
 * arrowhead at `a1`. arc.userData.set(a0, a1) moves it; it hides itself when the two are within
 * `minArc` of each other. arc.userData.mid(target) is the point halfway along it.
 */
export function createAngleArc({ radius = 0.5, color = 0x38bdf8, tube = 0.009, opacity = 0.95, minArc = 0.004, name = 'angle-arc' } = {}) {
  const group = new THREE.Group();
  group.name = name;
  const mat = new THREE.MeshBasicMaterial({ color, transparent: true, opacity, depthWrite: false, toneMapped: false });
  const holder = new THREE.Group();    // turned to the arc's first angle
  group.add(holder);
  let mesh = null;
  const head = new THREE.Mesh(new THREE.ConeGeometry(tube * 3.2, tube * 9, 10), mat);
  head.name = `${name}-head`;
  group.add(head);
  let state = { a0: 0, a1: 0 };
  const set = (a0, a1) => {
    state = { a0, a1 };
    const span = Math.abs(a1 - a0);
    group.visible = span >= minArc;
    if (!group.visible) return;
    if (mesh) { holder.remove(mesh); mesh.geometry.dispose(); }
    const geo = new THREE.TorusGeometry(radius, tube, 6, Math.max(6, Math.ceil(48 * span / Math.PI)), span);
    mesh = new THREE.Mesh(geo, mat);
    mesh.rotation.x = -Math.PI / 2;    // the torus's (x, y) plane laid in (x, -z): angle φ points along (cos φ, 0, -sin φ)
    holder.add(mesh);
    holder.rotation.y = Math.min(a0, a1);
    // the arrowhead at a1, along the arc's direction of travel there
    const end = planeDirection(a1).multiplyScalar(radius);
    head.position.copy(end);
    const sign = a1 >= a0 ? 1 : -1;
    const tangent = new THREE.Vector3(-Math.sin(a1), 0, -Math.cos(a1)).multiplyScalar(sign);
    head.quaternion.setFromUnitVectors(new THREE.Vector3(0, 1, 0), tangent);
  };
  set(0, 0);
  group.userData.set = set;
  group.userData.mid = (target = new THREE.Vector3()) => planeDirection((state.a0 + state.a1) / 2, target).multiplyScalar(radius);
  group.userData.material = mat;
  return group;
}

/** An angle in degrees as signed text with `digits` decimals ("+0.81°"). */
export function signedDegrees(deg, digits = 2) {
  const v = Number.isFinite(deg) ? deg : 0;
  return `${v >= 0 ? '+' : '−'}${Math.abs(v).toFixed(digits)}°`;
}
