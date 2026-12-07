// Icons of the ComponentLibrary by Alexander Franzen (gwoptics.org/ComponentLibrary, CC BY-NC 3.0),
// loaded once and drawn onto the bench schematics. See componentlibrary/LICENSE.txt.

import { ICON_ASPECT, drawOpticsIcon } from './optics_icons.js';

export const COMPONENT_LIBRARY_CREDIT =
  'Optical components: ComponentLibrary by Alexander Franzen, CC BY-NC 3.0 (gwoptics.org/ComponentLibrary)';

// name -> [file, natural width, natural height]
export const ICONS = {
  laser: ['c-laser1.png', 514, 384],
  diodeGreen: ['c-diodegrn.png', 349, 195],
  mirror: ['b-mir.png', 89, 242],
  curvedMirror: ['b-mirc.png', 89, 242],
  cube: ['b-bsp.png', 195, 195],
  halfWave: ['b-wpyel.png', 42, 195],
  lens: ['b-lens2.png', 77, 195],
  photodiode: ['e-pd1.png', 136, 195],
  spectrumAnalyser: ['e-spekki.png', 561, 242],
  servo: ['e-servoleft.png', 275, 318],
  difference: ['e-diff.png', 242, 242],
  signalGenerator: ['e-frq1.png', 242, 242],
  hvAmplifier: ['e-hvampright.png', 275, 318],
  aom: ['c-aom.png', 356, 221],
};

const images = {};
let loading = null;

/** Loads every icon once; resolves when all have loaded or failed (a failed icon is not drawn). */
export function loadComponentIcons() {
  if (loading) return loading;
  const ImageCtor = globalThis.Image;
  if (typeof ImageCtor !== 'function') { loading = Promise.resolve(images); return loading; }
  loading = Promise.all(Object.entries(ICONS).map(([name, [file]]) => new Promise((resolve) => {
    const img = new ImageCtor();
    img.onload = () => { images[name] = img; resolve(); };
    img.onerror = () => resolve();
    img.src = new URL(`./componentlibrary/${file}`, import.meta.url).href;
  }))).then(() => images);
  return loading;
}

export function iconsReady() {
  return Object.keys(images).length > 0;
}

/**
 * Draws an icon centred at (cx, cy). Give its height `h` (or width `w`); the other side follows
 * from the icon's own proportions. `deg` turns it clockwise, `flip` mirrors it left to right
 * before turning. Returns the drawn size, or null while the icon is not loaded.
 */
// Which icons the schematics draw: 'componentlibrary' (the PNGs above), or one of levisim's own
// drawn sets, 'shaded' or 'flat' (optics_icons.js)
let iconSet = 'componentlibrary';
export const ICON_SETS = ['componentlibrary', 'shaded', 'flat'];
export function useIconSet(name) {
  if (ICON_SETS.includes(name)) iconSet = name;
  return iconSet;
}
export function currentIconSet() {
  return iconSet;
}

export function icon(ctx, name, cx, cy, { h = null, w = null, deg = 0, flip = false, tint = undefined } = {}) {
  if (iconSet !== 'componentlibrary') {
    const aspect = ICON_ASPECT[name];
    if (!aspect) return null;
    const height = h || (w ? w / aspect : 100);
    const width = w || height * aspect;
    ctx.save();
    ctx.translate(cx, cy);
    if (deg) ctx.rotate((deg * Math.PI) / 180);
    if (flip) ctx.scale(-1, 1);
    drawOpticsIcon(ctx, iconSet, name, width, height, tint ? { tint } : {});
    ctx.restore();
    return { width, height };
  }
  const spec = ICONS[name];
  const img = images[name];
  if (!spec || !img) return null;
  const aspect = spec[1] / spec[2];
  const height = h || (w ? w / aspect : spec[2]);
  const width = w || height * aspect;
  ctx.save();
  ctx.translate(cx, cy);
  if (deg) ctx.rotate((deg * Math.PI) / 180);
  if (flip) ctx.scale(-1, 1);
  ctx.drawImage(img, -width / 2, -height / 2, width, height);
  ctx.restore();
  return { width, height };
}
