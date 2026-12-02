// Draw reference/landmarks.json over the photo (or any same-size render) to check alignment.
// usage: node tools/draw_landmarks.mjs [image.png] [out.png] [x y w h scale]
import { readFileSync } from 'node:fs';
import { createRequire } from 'node:module';
import { fileURLToPath } from 'node:url';
import { dirname, join } from 'node:path';

const require = createRequire(import.meta.url);
const ROOT = join(dirname(fileURLToPath(import.meta.url)), '..');
const sharp = require('sharp');   // kylemodel's own node_modules

const [img = join(ROOT, 'reference', 'kyle-reference.png'), out = join(ROOT, 'reference', 'overlay.png'), ...crop] = process.argv.slice(2);
const L = JSON.parse(readFileSync(join(ROOT, 'reference', 'landmarks.json'), 'utf8'));
const meta = await sharp(img).metadata();
const sx = meta.width / L.image.width, sy = meta.height / L.image.height;

const isPt = (v) => Array.isArray(v) && v.length === 2 && typeof v[0] === 'number';
const isLine = (v) => Array.isArray(v) && v.length > 2 && v.every(isPt);
const colors = { eye_R: '#00ff66', eye_L: '#00ff66', nose: '#ffcc00', mouth: '#ff3366', chin: '#ffcc00', face_outline: '#00e5ff',
  ear_R: '#ff8800', ear_L: '#ff8800', neck: '#bb88ff', bangs_edge: '#ffffff', hair_outline: '#ff00ff', hoodie: '#66aaff', marks: '#ff0000' };
let svg = `<svg xmlns="http://www.w3.org/2000/svg" width="${meta.width}" height="${meta.height}">`;
const P = ([x, y]) => `${(x * sx).toFixed(1)},${(y * sy).toFixed(1)}`;
for (const [group, obj] of Object.entries(L)) {
  if (!colors[group]) continue;
  const c = colors[group];
  const walk = (o) => {
    for (const [k, v] of Object.entries(o)) {
      if (isLine(v)) svg += `<polyline points="${v.map(P).join(' ')}" fill="none" stroke="${c}" stroke-width="1" stroke-opacity="0.9"/>`;
      else if (isPt(v)) svg += `<circle cx="${v[0] * sx}" cy="${v[1] * sy}" r="${k.includes('iris_center') ? 1.2 : 1.6}" fill="${c}"/>`;
      else if (v && typeof v === 'object' && !Array.isArray(v)) walk(v);
    }
  };
  walk(obj);
  for (const e of ['eye_R', 'eye_L']) if (group === e) svg += `<circle cx="${obj.iris_center[0] * sx}" cy="${obj.iris_center[1] * sy}" r="${obj.iris_radius * sx}" fill="none" stroke="#ffff00" stroke-width="0.7"/>`;
}
svg += '</svg>';
let pipe = sharp(img).composite([{ input: Buffer.from(svg), top: 0, left: 0 }]);
if (crop.length === 5) {
  const [x, y, w, h, s] = crop.map(Number);
  const buf = await pipe.png().toBuffer();
  pipe = sharp(buf).extract({ left: Math.round(x * sx), top: Math.round(y * sy), width: Math.round(w * sx), height: Math.round(h * sy) })
    .resize(Math.round(w * s), Math.round(h * s), { kernel: 'lanczos3' });
}
await pipe.png().toFile(out);
console.log('wrote', out);
