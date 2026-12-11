"""Builds a web lab's 3D scene in node, for tests that ray-cast or probe it.

WebGL, the orbit controls and the bloom passes are stood in for, and every 2D canvas is a recorder
whose drawing calls are no-ops (its fillText strings are kept in ``window.__TEXTS__``). The page
address is the lab's (``/<lab>/``), as in the browser. Needs node and the ``three`` npm package
(LEVISIM_THREE_DIR, as for the offline server, or ./node_modules/three).
"""

import json
import os
import shutil
import subprocess
from pathlib import Path

from levisim.web.server import STATIC_DIR

NODE = shutil.which('node')


def three_dir():
    for candidate in (os.environ.get('LEVISIM_THREE_DIR'), Path(__file__).resolve().parents[1] / 'node_modules' / 'three'):
        if candidate and (Path(candidate) / 'build' / 'three.module.js').exists():
            return Path(candidate)
    return None


def available() -> bool:
    return NODE is not None and three_dir() is not None


_PRELUDE = r"""
import { register } from 'node:module';
const [THREE_URL, ADDONS, SCENE_URL, LAB] = process.argv.slice(-4);
const stub = (src) => 'data:text/javascript,' + encodeURIComponent(src);
const threeStub = stub(`export * from ${JSON.stringify(THREE_URL)};
  import * as T from ${JSON.stringify(THREE_URL)};
  export class WebGLRenderer { constructor() { this.domElement = globalThis.document.createElement('div'); this.shadowMap = {}; this.capabilities = { getMaxAnisotropy: () => 8 }; }
    setPixelRatio() {} setSize() {} render() {} setClearColor() {} dispose() {} getPixelRatio() { return 1; } }
  export class PMREMGenerator { fromScene() { return { texture: new T.Texture() }; } dispose() {} }`);
const orbitStub = stub(`import { Vector3, EventDispatcher } from 'three';
  export class OrbitControls extends EventDispatcher { constructor(c) { super(); this.object = c; this.target = new Vector3(); } update() { this.object.lookAt(this.target); } dispose() {} }`);
const postStub = stub(`export class EffectComposer { addPass() {} render() {} setSize() {} setPixelRatio() {} }
  export class RenderPass {} export class OutputPass {}
  export class UnrealBloomPass { constructor(r, s, rad, t) { this.strength = s; this.threshold = t; } }`);
register(stub(`export async function resolve(spec, ctx, next) {
  if (spec === 'three' && ctx.parentURL !== ${JSON.stringify(threeStub)}) return { url: ${JSON.stringify(threeStub)}, shortCircuit: true };
  if (spec === 'three') return { url: ${JSON.stringify(THREE_URL)}, shortCircuit: true };
  if (spec === 'three/addons/controls/OrbitControls.js') return { url: ${JSON.stringify(orbitStub)}, shortCircuit: true };
  if (spec.startsWith('three/addons/postprocessing/')) return { url: ${JSON.stringify(postStub)}, shortCircuit: true };
  if (spec.startsWith('three/addons/')) return { url: ${JSON.stringify(ADDONS)} + spec.slice(13), shortCircuit: true };
  return next(spec, ctx); }`));
const noop = () => {};
globalThis.__TEXTS__ = [];
const ctx2d = () => new Proxy({}, {
  get(t, k) {
    if (k in t) return t[k];
    if (k === 'fillText' || k === 'strokeText') return (s) => { globalThis.__TEXTS__.push(String(s)); };
    if (k === 'measureText') return (s) => ({ width: 7 * String(s).length, actualBoundingBoxAscent: 8, actualBoundingBoxDescent: 2 });
    if (k === 'createLinearGradient' || k === 'createRadialGradient' || k === 'createPattern') return () => ({ addColorStop: noop });
    if (k === 'getImageData' || k === 'createImageData') return (a, b, w, h) => { w = w ?? a; h = h ?? b; return { width: w, height: h, data: new Uint8ClampedArray(w * h * 4) }; };
    return noop;
  },
  set(t, k, v) { t[k] = v; return true; },
});
const element = (tag) => {
  const el = { tagName: tag, style: {}, width: 300, height: 150, clientWidth: 1440, clientHeight: 900, children: [],
    classList: { add: noop, remove: noop, toggle: noop, contains: () => false },
    addEventListener: noop, removeEventListener: noop, appendChild: noop, append: noop, remove: noop, setAttribute: noop,
    setPointerCapture: noop, releasePointerCapture: noop, querySelector: () => null, querySelectorAll: () => [],
    getBoundingClientRect: () => ({ left: 0, top: 0, width: 1440, height: 900, right: 1440, bottom: 900 }) };
  if (tag === 'canvas') { const c = ctx2d(); el.getContext = () => { c.canvas = el; return c; }; }
  return el;
};
globalThis.document = { createElement: element, createElementNS: (ns, t) => element(t), getElementById: () => null,
  querySelector: () => null, querySelectorAll: () => [], addEventListener: noop, dispatchEvent: noop, body: element('body') };
globalThis.window = globalThis;
globalThis.__EVENTS__ = [];
Object.assign(globalThis, { devicePixelRatio: 1, innerWidth: 1440, innerHeight: 900, addEventListener: noop, removeEventListener: noop,
  requestAnimationFrame: () => 0, cancelAnimationFrame: noop, dispatchEvent: (e) => { globalThis.__EVENTS__.push(e.type); return true; } });
Object.defineProperty(globalThis, 'location', { value: { pathname: LAB ? `/${LAB}/` : '/', search: '', hash: '' }, configurable: true, writable: true });
if (!globalThis.CustomEvent) globalThis.CustomEvent = class { constructor(t, o) { this.type = t; this.detail = o && o.detail; } };
const THREE = await import('three');
let app = null, bookmarks = null;
if (SCENE_URL !== '-') {
  const mod = await import(SCENE_URL);
  const Scene = Object.values(mod).find(v => typeof v === 'function' && /Scene$/.test(v.name));
  bookmarks = Object.entries(mod).find(([k]) => k.endsWith('_BOOKMARKS'))[1];
  app = new Scene(element('div'), element('div'), {});
  app.scene.updateMatrixWorld(true);
}
const out = {};
"""


def run(lab: str, probe: str, *, scene: bool = True, timeout: int = 180) -> dict:
    """Runs the JS `probe` after building `lab`'s scene (`app`, `bookmarks`, `THREE`); the probe fills `out`."""
    three = three_dir()
    if scene:
        scene_url = next((STATIC_DIR / lab).glob('*_scene.js')).as_uri()
    else:
        scene_url = '-'
    shared = (STATIC_DIR / 'shared').as_uri() + '/'
    script = _PRELUDE + f"const SHARED_DIR = {json.dumps(shared)};\n" + probe + "\nconsole.log(JSON.stringify(out));\nprocess.exit(0);\n"
    res = subprocess.run(
        [NODE, '--input-type=module', '-e', script, (three / 'build' / 'three.module.js').as_uri(),
         (three / 'examples' / 'jsm').as_uri() + '/', scene_url, lab],
        capture_output=True, text=True, timeout=timeout,
    )
    assert res.returncode == 0, res.stderr[-3000:]
    return json.loads(res.stdout.strip().splitlines()[-1])
