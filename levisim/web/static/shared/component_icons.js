// Draws the optics icons of the bench schematics (optics_icons.js: levisim's own canvas drawings),
// placed, sized and turned as the schematics ask.

import { ICON_ASPECT, drawOpticsIcon } from './optics_icons.js';

/**
 * Draws an icon centred at (cx, cy). Give its height `h` (or width `w`, or both); a missing side
 * follows from the icon's own proportions. `deg` turns it clockwise, `flip` mirrors it left to
 * right before turning; other options (`tint`, and `n`, `pitch` of the tweezer array) go to the
 * icon. Returns the drawn size, or null for an unknown icon.
 */
export function icon(ctx, name, cx, cy, { h = null, w = null, deg = 0, flip = false, ...options } = {}) {
  const aspect = ICON_ASPECT[name];
  if (!aspect) return null;
  const height = h || (w ? w / aspect : 100);
  const width = w || height * aspect;
  ctx.save();
  ctx.translate(cx, cy);
  if (deg) ctx.rotate((deg * Math.PI) / 180);
  if (flip) ctx.scale(-1, 1);
  drawOpticsIcon(ctx, name, width, height, options);
  ctx.restore();
  return { width, height };
}
