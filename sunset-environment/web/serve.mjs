// Minimal static server for the viewer (serves the sunset-environment folder).
// Usage: npm run serve  ->  http://localhost:5178/web/
import { createServer } from 'node:http';
import { readFile, stat, writeFile } from 'node:fs/promises';
import { extname, join, normalize, resolve } from 'node:path';
import { fileURLToPath } from 'node:url';

const ROOT = resolve(fileURLToPath(new URL('..', import.meta.url)));
const PORT = Number(process.env.PORT || 5178);
const TYPES = {
  '.html': 'text/html; charset=utf-8', '.js': 'text/javascript; charset=utf-8', '.mjs': 'text/javascript; charset=utf-8',
  '.json': 'application/json', '.glb': 'model/gltf-binary', '.gltf': 'model/gltf+json', '.wasm': 'application/wasm',
  '.png': 'image/png', '.jpg': 'image/jpeg', '.webp': 'image/webp', '.hdr': 'application/octet-stream', '.css': 'text/css',
};

createServer(async (req, res) => {
  // Dev-only: the viewer's ?capture mode POSTs its canvas here as PNG; it can write this one file only.
  if (req.method === 'POST' && req.url === '/__capture') {
    const chunks = [];
    for await (const c of req) chunks.push(c);
    const png = Buffer.concat(chunks);
    if (png.subarray(0, 8).toString('hex') !== '89504e470d0a1a0a') { res.writeHead(400).end('PNG only'); return; }
    await writeFile(join(ROOT, 'previews', 'browser-threejs.png'), png);
    res.writeHead(204).end();
    return;
  }
  try {
    let path = decodeURIComponent(new URL(req.url, 'http://x').pathname);
    // redirect (not rewrite): the page's relative URLs (./main.js, ../node_modules) need the /web/ base
    if (path === '/' || path === '/web') { res.writeHead(302, { Location: '/web/' }).end(); return; }
    let file = normalize(join(ROOT, path));
    if (!file.startsWith(ROOT)) { res.writeHead(403).end(); return; }
    if ((await stat(file)).isDirectory()) file = join(file, 'index.html');
    const body = await readFile(file);
    res.writeHead(200, { 'Content-Type': TYPES[extname(file)] || 'application/octet-stream', 'Cache-Control': 'no-cache' });
    res.end(body);
  } catch {
    res.writeHead(404).end('Not found');
  }
}).listen(PORT, () => console.log(`Sunset viewer: http://localhost:${PORT}/web/`));
