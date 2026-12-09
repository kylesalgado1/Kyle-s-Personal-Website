#!/usr/bin/env node
// Production build for Cloudflare Workers Static Assets.  `npm run build`  ->  dist/
//
// Copies ONLY the files the live site loads, at the same relative paths they have in the repository, so every
// existing URL and relative reference keeps resolving (kylemodel/web/index.html pulls ../node_modules/three,
// ../kylemodel.glb, ../textures/..., ../../sunset-environment/...glb exactly as it does under web/serve.mjs):
//
//   dist/kylemodel/web/            the viewer (HTML, JS, hair_band.png, strands/, the content/ files content.js names)
//   dist/kylemodel/kylemodel.glb   Kyle
//   dist/kylemodel/textures/       the one equirect the ?noenv backdrop uses
//   dist/kylemodel/node_modules/three/...   three.js: only the modules the viewer's import graph reaches
//   dist/sunset-environment/       the desktop + phone environment GLBs
//   dist/_redirects, _headers      "/" -> the portfolio; cache + security headers
//   dist/_split.json               only when a file is over the 25 MiB limit (see below)
//
// Nothing here needs Blender: the GLBs and textures are the already-generated files. Nothing is rewritten: every file
// is a byte-for-byte copy, except a file over Cloudflare's 25 MiB per-asset limit (sunset-environment.glb, 35.7 MiB),
// which is cut into <=20 MiB parts that deploy/worker.js streams back together at the ORIGINAL url with the original
// bytes. Dev-only things (serve.mjs and its /__capture endpoint, previews, .blend files, sources, tests, reference
// photos, node_modules other than the three.js modules above, .git, _ws, turntable, ...) are never listed here, so
// they cannot leak in.
//
// Deterministic: dist/ is deleted first, files are processed in sorted order, nothing carries a timestamp, and the build
// prints a tree hash (same inputs -> same hash). Hard-fails (non-zero exit) on: a missing required input (it names
// each, and says what to do), a three.js that differs from kylemodel/package-lock.json, a runtime reference in the
// shipped code that dist/ cannot satisfy, or any asset still >= 25 MiB.
import { createHash } from 'node:crypto';
import {
  closeSync, copyFileSync, existsSync, mkdirSync, openSync, readdirSync, readFileSync, readSync, rmSync, statSync, writeFileSync,
} from 'node:fs';
import { dirname, join, posix, relative, resolve, sep } from 'node:path';
import { fileURLToPath } from 'node:url';

const ROOT = resolve(dirname(fileURLToPath(import.meta.url)), '..');
const DIST = join(ROOT, 'dist');
const MiB = 1024 * 1024;
const ASSET_LIMIT = 25 * MiB;      // Cloudflare Workers Static Assets: max size of one asset (wrangler refuses >= this + 1 byte)
const SPLIT_ABOVE = ASSET_LIMIT;   // a file bigger than the limit is served from parts
const PART_SIZE = 20 * MiB;        // part size: comfortably under the limit
const WEB = 'kylemodel/web';       // the site's entry directory: GET /kylemodel/web/

// a failed or half-finished build must never leave a deployable dist/ behind (npm run deploy builds first, and this
// guarantees a failure leaves nothing to upload)
if (DIST !== join(ROOT, 'dist')) throw new Error('refusing to clean an unexpected directory');
rmSync(DIST, { recursive: true, force: true });

const errors = [];
const warnings = [];
const fail = (m) => errors.push(m);
const toPosix = (p) => p.split(sep).join('/');
const sha256 = (buf) => createHash('sha256').update(buf).digest('hex');
const fmt = (n) => (n >= MiB ? (n / MiB).toFixed(2) + ' MiB' : (n / 1024).toFixed(1) + ' KiB');
const abs = (rel) => join(ROOT, ...rel.split('/'));

function fileSha256(path) {
  const h = createHash('sha256'), fd = openSync(path, 'r'), buf = Buffer.alloc(8 * MiB);
  try { for (let n; (n = readSync(fd, buf, 0, buf.length, null)) > 0;) h.update(buf.subarray(0, n)); } finally { closeSync(fd); }
  return h.digest('hex');
}

// ------------------------------------------------------------------------------------------------ what ships
/** plan: dest path (posix, relative to dist/ == relative to the repo root) -> { src, optional } */
const plan = new Map();
function add(rel, { optional = false, hint = '' } = {}) {
  if (plan.has(rel)) return;
  if (!existsSync(abs(rel)) || !statSync(abs(rel)).isFile()) {
    if (optional) warnings.push(`optional ${rel} is missing (${hint || 'skipped'})`);
    else fail(`missing required file ${rel}${hint ? ' - ' + hint : ''}`);
    return;
  }
  plan.set(rel, { src: abs(rel) });
}
const listFiles = (relDir) => readdirSync(abs(relDir), { withFileTypes: true })
  .filter((d) => d.isFile() && !d.name.startsWith('.')).map((d) => d.name).sort();

// the viewer itself: its modules, pages and the one image it loads by URL; never serve.mjs (dev server + /__capture) or *.md
for (const f of listFiles(WEB)) if (/\.(js|html|png)$/.test(f)) add(`${WEB}/${f}`);
for (const f of listFiles(`${WEB}/strands`)) if (/\.(json|bin)$/.test(f)) add(`${WEB}/strands/${f}`);

// The GLBs are gitignored (*.glb in .gitignore): a Cloudflare build from a fresh git checkout does not have them unless
// they were committed (see deploy/README.md). Missing ones are named so the cause is obvious.
const GLB_HINT = '*.glb is gitignored: run the build on the machine that has the generated file, or commit it (deploy/README.md)';
add('kylemodel/kylemodel.glb', { hint: GLB_HINT });
add('sunset-environment/sunset-environment.glb', { hint: GLB_HINT });
add('sunset-environment/sunset-environment.phone.glb', { hint: GLB_HINT });
add(`${WEB}/placeholder.glb`, { optional: true, hint: 'only the fallback shown when kylemodel.glb is missing' });
add('kylemodel/textures/env_sky_light_equirect.png');   // main.js NOENV_SKY (the ?noenv backdrop)

// content/: exactly the files the site's own code names ('content/<file>' in content.js etc.), so a stray draft image or
// README in that folder is not published, and a typo'd name fails the build instead of shipping a broken image.
/** source with its // and /* *\/ comments removed (string-aware), so a path mentioned in a comment is not a reference */
function stripComments(src) {
  let out = '', q = null;
  for (let i = 0; i < src.length; i++) {
    const c = src[i], n = src[i + 1];
    if (q) { out += c; if (c === '\\') out += src[++i] ?? ''; else if (c === q) q = null; continue; }
    if (c === '"' || c === "'" || c === '`') { q = c; out += c; continue; }
    if (c === '/' && n === '/') { while (i < src.length && src[i] !== '\n') i++; out += '\n'; continue; }
    if (c === '/' && n === '*') { i = src.indexOf('*/', i + 2); if (i < 0) break; i++; continue; }
    out += c;
  }
  return out;
}
const contentRefs = new Set();
for (const f of listFiles(WEB).filter((n) => n.endsWith('.js') || n.endsWith('.html'))) {
  const text = stripComments(readFileSync(abs(`${WEB}/${f}`), 'utf8'));
  for (const m of text.matchAll(/(['"`])content\/([^'"`]+)\1/g)) {
    if (m[2].includes('${')) warnings.push(`${WEB}/${f}: 'content/${m[2]}' is built at run time: it cannot be checked or shipped by the build`);
    else contentRefs.add(m[2]);
  }
}
for (const f of [...contentRefs].sort()) add(`${WEB}/content/${f}`, { hint: `named in the site's code but not in ${WEB}/content/` });

// ------------------------------------------------------------------------------------------------ three.js
const THREE_DIR = 'kylemodel/node_modules/three';
const imports = (text) => {
  const out = new Set();
  for (const m of text.matchAll(/(?:^|[;\s}])(?:import|export)\s[^'"`;]*?\sfrom\s*['"]([^'"]+)['"]/g)) out.add(m[1]);
  for (const m of text.matchAll(/(?:^|[;\s}])import\s*['"]([^'"]+)['"]/g)) out.add(m[1]);
  for (const m of text.matchAll(/\bimport\(\s*['"]([^'"]+)['"]\s*\)/g)) out.add(m[1]);
  return [...out];
};

// the import map is the page's own: parse it rather than copy its values here
const indexHtml = existsSync(abs(`${WEB}/index.html`)) ? readFileSync(abs(`${WEB}/index.html`), 'utf8') : '';
let importMap = {};
try { importMap = JSON.parse(/<script type="importmap">([\s\S]*?)<\/script>/.exec(indexHtml)?.[1] || '{}').imports || {}; } catch { fail('index.html: the import map does not parse'); }
/** bare specifier -> repo-relative path (posix) through the page's import map; null when the map has no entry */
function mapBare(spec) {
  for (const [k, v] of Object.entries(importMap)) {
    if (k.endsWith('/') ? spec.startsWith(k) : spec === k) return posix.normalize(posix.join(WEB, v + (k.endsWith('/') ? spec.slice(k.length) : '')));
  }
  return null;
}

// the pinned version must be the one installed: `npm ci --prefix kylemodel` (Cloudflare adds --omit=dev) guarantees it
try {
  const installed = JSON.parse(readFileSync(abs(`${THREE_DIR}/package.json`), 'utf8')).version;
  const locked = JSON.parse(readFileSync(abs('kylemodel/package-lock.json'), 'utf8')).packages['node_modules/three'].version;
  if (installed !== locked) fail(`three ${installed} is installed but kylemodel/package-lock.json pins ${locked}: run  npm ci --prefix kylemodel`);
} catch { fail(`three.js is not installed (${THREE_DIR}): run  npm ci --prefix kylemodel  first`); }

if (!errors.length) {
  const queue = [], seen = new Set();
  const enqueue = (rel) => { if (!seen.has(rel)) { seen.add(rel); queue.push(rel); } };
  for (const [rel] of [...plan]) if (rel.startsWith(`${WEB}/`) && rel.endsWith('.js')) {
    for (const spec of imports(readFileSync(abs(rel), 'utf8'))) {
      if (spec.startsWith('.') || spec.startsWith('/') || /^https?:/.test(spec)) continue;
      const target = mapBare(spec);
      if (!target) fail(`${rel}: bare import '${spec}' is not in the page's import map`);
      else if (target.startsWith(THREE_DIR + '/')) enqueue(target);
    }
  }
  while (queue.length) {
    const rel = queue.shift();
    add(rel, { hint: 'imported (directly or transitively) by the viewer' });
    if (!plan.has(rel)) continue;
    for (const spec of imports(readFileSync(abs(rel), 'utf8'))) if (spec.startsWith('.')) enqueue(posix.normalize(posix.join(posix.dirname(rel), spec)));
  }
  add(`${THREE_DIR}/LICENSE`);   // MIT: keep the notice with the shipped copy
}

if (errors.length) done();

// ------------------------------------------------------------------------------------------------ build dist/
mkdirSync(DIST, { recursive: true });

const manifest = [];   // { path, size, sha256, parts? } (what the site's URL space holds; a split file is one entry)
const splits = {};
const MIME = { '.glb': 'model/gltf-binary' };
for (const rel of [...plan.keys()].sort()) {
  const { src } = plan.get(rel);
  const size = statSync(src).size;
  const dest = join(DIST, ...rel.split('/'));
  mkdirSync(dirname(dest), { recursive: true });
  const digest = fileSha256(src);
  if (size <= SPLIT_ABOVE) {
    copyFileSync(src, dest);
    manifest.push({ path: rel, size, sha256: digest });
    continue;
  }
  // over the per-asset limit: byte-for-byte parts, reassembled by deploy/worker.js at this same url
  const parts = [], fd = openSync(src, 'r');
  try {
    for (let off = 0, i = 0; off < size; off += PART_SIZE, i++) {
      const len = Math.min(PART_SIZE, size - off), buf = Buffer.alloc(len);
      if (readSync(fd, buf, 0, len, off) !== len) throw new Error(`short read of ${rel}`);
      const partRel = `${rel}.part-${String(i).padStart(3, '0')}`;
      writeFileSync(join(DIST, ...partRel.split('/')), buf);
      parts.push({ path: '/' + partRel, size: len, sha256: sha256(buf) });
    }
  } finally { closeSync(fd); }
  const ext = rel.slice(rel.lastIndexOf('.'));
  splits['/' + rel] = { size, sha256: digest, type: MIME[ext] || 'application/octet-stream', parts };
  manifest.push({ path: rel, size, sha256: digest, parts: parts.length });
}
if (Object.keys(splits).length) writeFileSync(join(DIST, '_split.json'), JSON.stringify({ version: 1, files: splits }, null, 2) + '\n');

// the domain root loads the portfolio. A redirect (not a rewrite) because the page's relative URLs (./main.js,
// ../node_modules/three/..., ../../sunset-environment/...) need the /kylemodel/web/ base, as under web/serve.mjs.
writeFileSync(join(DIST, '_redirects'), [
  '# the domain root opens the interactive portfolio (same targets as the dev server: web/serve.mjs)',
  '/ /kylemodel/web/ 302',
  '/kylemodel /kylemodel/web/ 302',
  '/kylemodel/ /kylemodel/web/ 302',
  '',
].join('\n'));
// Security headers only. Caching stays Cloudflare's default (every file revalidates with its ETag), so a deploy is picked
// up at once and the JS can never run against a stale model. (A split file's headers come from deploy/worker.js.)
writeFileSync(join(DIST, '_headers'), [
  '/*',
  '  X-Content-Type-Options: nosniff',
  '  Referrer-Policy: strict-origin-when-cross-origin',
  '',
].join('\n'));

// ------------------------------------------------------------------------------------------------ verify dist/
// 1. every file Cloudflare will be asked to hold is under the limit
const all = [];
(function walk(dir) {
  for (const d of readdirSync(dir, { withFileTypes: true }).sort((a, b) => (a.name < b.name ? -1 : 1))) {
    const p = join(dir, d.name);
    if (d.isDirectory()) walk(p); else all.push({ rel: toPosix(relative(DIST, p)), size: statSync(p).size, path: p });
  }
})(DIST);
for (const f of all) if (f.size > ASSET_LIMIT) fail(`dist/${f.rel} is ${fmt(f.size)}: over Cloudflare's 25 MiB per-asset limit`);
for (const f of all) if (/(^|\/)(\.|serve\.mjs|__capture)/.test(f.rel) || /\.(blend1?|py|npz|md|log|map)$/.test(f.rel)) fail(`dist/${f.rel} is dev-only and must not ship`);

// 2. every runtime reference in the shipped code resolves inside dist/ (the dev-server tree and dist/ have the same layout)
const inDist = (rel) => plan.has(rel) || Boolean(splits['/' + rel]);
for (const rel of [...plan.keys()].filter((r) => r.startsWith(`${WEB}/`) && /\.(js|html)$/.test(r))) {
  const raw = readFileSync(abs(rel), 'utf8'), text = rel.endsWith('.js') ? stripComments(raw) : raw, base = posix.dirname(rel);
  const resolveRel = (spec, from) => posix.normalize(posix.join(from, spec.split(/[?#]/)[0]));
  for (const spec of imports(text)) {
    if (spec.startsWith('./') || spec.startsWith('../')) { const t = resolveRel(spec, base); if (!inDist(t)) fail(`${rel}: import '${spec}' -> ${t} is not in dist/`); }
  }
  // string literals naming a file: './x.png', '../kylemodel.glb', 'content/x.webp', new URL('./strands/', import.meta.url)
  for (const m of text.matchAll(/(['"`])((?:\.{1,2}\/|content\/)[^'"`]*?\.(?:glb|gltf|png|jpe?g|gif|webp|avif|svg|bin|json|wasm|js|mjs|html|css|ktx2|hdr|pdf|mp4|webm|woff2?|ttf))\1/g)) {
    const spec = m[2];
    if (spec.includes('${')) continue;   // a computed path: reported (as a warning) by the content scan above where it is a content/ path
    let t = resolveRel(spec, spec.startsWith('content/') ? WEB : base);
    try { t = decodeURIComponent(t); } catch { /* keep the raw path */ }
    if (!inDist(t)) fail(`${rel}: references '${spec}' -> ${t}, which is not in dist/`);
  }
  for (const m of text.matchAll(/\b(?:href|src)=["'](\.{1,2}\/[^"']+)["']/g)) {
    const t = resolveRel(m[1], base);
    if (!inDist(t) && !inDist(t.replace(/\/$/, '') + '/index.html') && !plan.has(`${t}index.html`)) fail(`${rel}: ${m[0]} -> ${t} is not in dist/`);
  }
}
for (const [spec, target] of Object.entries(importMap)) {
  const t = posix.normalize(posix.join(WEB, target));
  if (!spec.endsWith('/') && !inDist(t)) fail(`index.html import map: '${spec}' -> ${t} is not in dist/`);
}
// the page's own files + the entry points that must exist
for (const rel of [`${WEB}/index.html`, `${WEB}/resume.html`, `${WEB}/main.js`, `${WEB}/loader.js`]) if (!inDist(rel)) fail(`${rel} is not in dist/`);
// the strand data header names its binaries
try {
  const hdr = JSON.parse(readFileSync(join(DIST, ...`${WEB}/strands/strands.json`.split('/')), 'utf8'));
  for (const name of ['strands.bin', hdr.volume?.file].filter(Boolean)) if (!inDist(`${WEB}/strands/${name}`)) fail(`strands.json names ${name}, which is not in dist/`);
} catch (e) { fail(`strands.json: ${e.message}`); }

// ------------------------------------------------------------------------------------------------ report
function done() {
  for (const w of warnings) console.warn(`warning: ${w}`);
  if (errors.length) {
    rmSync(DIST, { recursive: true, force: true });
    console.error(`\nbuild FAILED (${errors.length}), dist/ removed:`);
    for (const e of errors) console.error(`  - ${e}`);
    process.exit(1);
  }
}
done();

const treeHash = sha256(manifest.map((f) => `${f.path}\0${f.sha256}`).join('\n') + '\n' + all.filter((f) => f.rel.startsWith('_')).map((f) => `${f.rel}\0${fileSha256(f.path)}`).join('\n'));
console.log(`dist/ built from ${plan.size} files -> ${all.length} deployed assets\n`);
for (const f of manifest) {
  const note = f.parts ? `  (split into ${f.parts} parts, served whole at this URL by deploy/worker.js)` : '';
  console.log(`${fmt(f.size).padStart(11)}  ${f.path}${note}`);
}
const total = all.reduce((s, f) => s + f.size, 0), biggest = all.reduce((a, f) => (f.size > a.size ? f : a), all[0]);
console.log(`\n${all.length} assets, ${fmt(total)} total; largest asset ${fmt(biggest.size)} (${biggest.rel}); limit ${fmt(ASSET_LIMIT)} per asset`);
console.log(`tree sha256 ${treeHash}`);
