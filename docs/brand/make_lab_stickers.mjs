// Draws each lab robot's round sticker (drawBotBadge in levisim/web/static/shared/levibots_brand.js)
// to docs/_static/brand/stickers/<lab>.png, for the labs table of the README.
//
//   npm install --no-save @napi-rs/canvas && node docs/brand/make_lab_stickers.mjs
import { writeFileSync, mkdirSync } from 'node:fs';
import { createRequire } from 'node:module';
import { fileURLToPath, pathToFileURL } from 'node:url';
import path from 'node:path';

const here = path.dirname(fileURLToPath(import.meta.url));
const require = createRequire(path.join(process.cwd(), 'noop.js'));
const { createCanvas } = require('@napi-rs/canvas');
globalThis.Image = class {};            // levibots_brand.js preloads its logo for the labs; not needed here
const brand = await import(pathToFileURL(path.join(here, '../../levisim/web/static/shared/levibots_brand.js')).href);

const SIZE = 144, out = path.join(here, '../_static/brand/stickers');
mkdirSync(out, { recursive: true });
for (const lab of Object.keys(brand.LEVIBOT_CARDS)) {
  const canvas = createCanvas(SIZE, SIZE), ctx = canvas.getContext('2d');
  ctx.translate(SIZE / 2, SIZE / 2 - SIZE * 0.03);
  brand.drawBotBadge(ctx, lab, SIZE * 0.44);
  writeFileSync(path.join(out, `${lab}.png`), canvas.toBuffer('image/png'));
}
console.log(`${Object.keys(brand.LEVIBOT_CARDS).length} stickers written to ${out}`);
