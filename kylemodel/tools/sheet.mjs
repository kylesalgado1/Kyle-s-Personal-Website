// Contact sheet: node tools/sheet.mjs out.png tileH img1[:x,y,w,h] img2 ...  (optional crop per image)
import { createRequire } from 'node:module';
import { dirname, join } from 'node:path';
import { fileURLToPath } from 'node:url';
const require = createRequire(import.meta.url);
const ROOT = join(dirname(fileURLToPath(import.meta.url)), '..');
const sharp = require('sharp');   // kylemodel's own node_modules
const [out, tileH, ...items] = process.argv.slice(2);
const H = +tileH;
const tiles = [];
for (const it of items) {
  const [p, crop] = it.split(':');
  let s = sharp(p).flatten({ background: '#3a3036' });
  if (crop) { const [x, y, w, h] = crop.split(',').map(Number); s = s.extract({ left: x, top: y, width: w, height: h }); }
  const buf = await s.resize({ height: H }).png().toBuffer();
  const m = await sharp(buf).metadata();
  tiles.push({ buf, w: m.width });
}
const W = tiles.reduce((a, t) => a + t.w + 4, 0);
let x = 0; const comp = [];
for (const t of tiles) { comp.push({ input: t.buf, left: x, top: 0 }); x += t.w + 4; }
await sharp({ create: { width: W, height: H, channels: 3, background: '#111' } }).composite(comp).png().toFile(out);
console.log('wrote', out, W, 'x', H);
