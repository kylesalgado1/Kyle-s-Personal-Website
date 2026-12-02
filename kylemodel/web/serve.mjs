// Dev server for the Kyle viewer. Static files from the website root, so both
// /kylemodel/... and /sunset-environment/... resolve; no caching; loopback only.
//   npm run serve            -> http://localhost:5180/kylemodel/web/
//   PORT=5190 npm run serve  (HOST=0.0.0.0 to reach it from a phone on the LAN)
// Dev-only: POST /__capture?name=<[a-z0-9-]+> with a PNG body writes
// kylemodel/previews/<name>.png (the viewer's ?capture=<name> mode) and nothing else.
import { createServer } from 'node:http';
import { createReadStream } from 'node:fs';
import { mkdir, rename, stat, writeFile } from 'node:fs/promises';
import { extname, join, normalize, resolve, sep } from 'node:path';
import { fileURLToPath } from 'node:url';

const ROOT = resolve(fileURLToPath(new URL('../..', import.meta.url)));     // KyleInteractiveWebsite/
const PREVIEWS = join(ROOT, 'kylemodel', 'previews');
const PORT = Number(process.env.PORT || 5180);
const HOSTS = process.env.HOST ? [process.env.HOST] : ['127.0.0.1', '::1'];
const MAX_CAPTURE = 64 * 1024 * 1024;
const PNG_SIG = '89504e470d0a1a0a';
const TYPES = {
  '.html': 'text/html; charset=utf-8', '.js': 'text/javascript; charset=utf-8', '.mjs': 'text/javascript; charset=utf-8',
  '.json': 'application/json; charset=utf-8', '.css': 'text/css; charset=utf-8', '.map': 'application/json; charset=utf-8',
  '.glb': 'model/gltf-binary', '.gltf': 'model/gltf+json', '.bin': 'application/octet-stream', '.wasm': 'application/wasm',
  '.png': 'image/png', '.jpg': 'image/jpeg', '.jpeg': 'image/jpeg', '.webp': 'image/webp', '.ktx2': 'image/ktx2',
  '.hdr': 'application/octet-stream', '.svg': 'image/svg+xml', '.gif': 'image/gif', '.pdf': 'application/pdf', '.txt': 'text/plain; charset=utf-8', '.md': 'text/plain; charset=utf-8',
};
const NO_CACHE = { 'Cache-Control': 'no-cache, no-store, must-revalidate', Pragma: 'no-cache', Expires: '0' };

function send(res, code, body = '', headers = {}) {
  res.writeHead(code, { 'Content-Type': 'text/plain; charset=utf-8', ...NO_CACHE, ...headers });
  res.end(body);
}

async function capture(req, res, url) {
  const name = url.searchParams.get('name') || '';
  if (!/^[a-z0-9-]{1,64}$/.test(name)) return send(res, 400, 'name must match [a-z0-9-]+');
  const chunks = [];
  let size = 0;
  for await (const c of req) {
    size += c.length;
    if (size > MAX_CAPTURE) return send(res, 413, 'too large');
    chunks.push(c);
  }
  const png = Buffer.concat(chunks);
  if (png.length < 33 || png.subarray(0, 8).toString('hex') !== PNG_SIG) return send(res, 400, 'PNG only');
  await mkdir(PREVIEWS, { recursive: true });
  const file = join(PREVIEWS, `${name}.png`);
  const tmp = join(PREVIEWS, `.${name}.${process.pid}.tmp`);
  await writeFile(tmp, png);
  await rename(tmp, file);
  const w = png.readUInt32BE(16), h = png.readUInt32BE(20);
  console.log(`capture: kylemodel/previews/${name}.png (${w}x${h}, ${(png.length / 1024).toFixed(0)} KB)`);
  send(res, 200, JSON.stringify({ path: `kylemodel/previews/${name}.png`, width: w, height: h, bytes: png.length }),
    { 'Content-Type': 'application/json; charset=utf-8' });
}

async function handler(req, res) {
  let url;
  try { url = new URL(req.url, 'http://localhost'); } catch { return send(res, 400, 'bad url'); }
  if (url.pathname === '/__capture') {
    if (req.method !== 'POST') return send(res, 405, 'POST only', { Allow: 'POST' });
    return capture(req, res, url).catch((e) => { console.error(e); send(res, 500, 'capture failed'); });
  }
  if (req.method !== 'GET' && req.method !== 'HEAD') return send(res, 405, 'GET only', { Allow: 'GET, HEAD' });
  let path;
  try { path = decodeURIComponent(url.pathname); } catch { return send(res, 400, 'bad path'); }
  if (path === '/' || path === '/kylemodel' || path === '/kylemodel/') return send(res, 302, '', { Location: '/kylemodel/web/' + url.search });
  if (path.includes('\0') || path.split('/').some((seg) => seg.startsWith('.'))) return send(res, 404, 'Not found');
  let file = normalize(join(ROOT, path));
  if (file !== ROOT && !file.startsWith(ROOT + sep)) return send(res, 403, 'Forbidden');
  try {
    let st = await stat(file);
    if (st.isDirectory()) {
      // redirect (not rewrite): the page's relative URLs (./main.js, ../node_modules/...) need the trailing slash
      if (!path.endsWith('/')) return send(res, 301, '', { Location: path + '/' + url.search });
      file = join(file, 'index.html');
      st = await stat(file);
    }
    res.writeHead(200, {
      'Content-Type': TYPES[extname(file).toLowerCase()] || 'application/octet-stream',
      'Content-Length': st.size, ...NO_CACHE,
    });
    if (req.method === 'HEAD') return res.end();
    createReadStream(file).on('error', () => res.destroy()).pipe(res);
  } catch {
    send(res, 404, 'Not found');
  }
}

let listening = 0;
for (const host of HOSTS) {
  const server = createServer(handler);
  server.on('error', (e) => {
    if (host === '::1' && (e.code === 'EADDRNOTAVAIL' || e.code === 'EAFNOSUPPORT')) return;   // no IPv6 loopback: fine
    console.error(`serve: ${host}:${PORT}: ${e.message}`);
    process.exitCode = 1;
  });
  server.listen(PORT, host, () => {
    if (listening++ === 0) console.log(`Kyle viewer: http://localhost:${PORT}/kylemodel/web/  (root ${ROOT})`);
  });
}
