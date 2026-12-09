#!/usr/bin/env node
// The site's GLB models live in Cloudflare R2, not in git (*.glb is gitignored) and not in dist/ (the desktop
// environment is 35.7 MiB, over the 25 MiB static-asset limit). This script keeps the two in step, repeatably:
//
//   npm run assets:sync            hash the local GLBs; upload new/changed ones to R2 (remote); rewrite deploy/assets.json
//   npm run assets:sync -- --local same, into wrangler's LOCAL R2 simulator (for `npm run preview`)
//   npm run assets:verify          check that every file named in deploy/assets.json is in R2 (CI runs this before deploying)
//   npm run assets:verify -- --local
//
// deploy/assets.json (committed, small) maps each public URL path to an immutable R2 key that contains the file's
// sha256: `glb/<sha256[0..16]>/<name>`. A changed model gets a NEW key, so a deploy and an upload can never disagree
// and old deploys keep working. Uploads are byte-for-byte (no re-encoding): visual quality is whatever the GLB is.
// Each upload writes the model first and a tiny `.ok` marker last, so "marker exists" means "upload finished" and the
// existence check is a few bytes, not a 37 MB download. Old keys are never deleted automatically.
import { createHash } from 'node:crypto';
import { closeSync, existsSync, openSync, readFileSync, readSync, statSync, writeFileSync, mkdtempSync, rmSync } from 'node:fs';
import { execFileSync } from 'node:child_process';
import { tmpdir } from 'node:os';
import { basename, dirname, join, resolve } from 'node:path';
import { fileURLToPath } from 'node:url';

const ROOT = resolve(dirname(fileURLToPath(import.meta.url)), '..');
const MANIFEST = join(ROOT, 'deploy', 'assets.json');
const WRANGLER = join(ROOT, 'node_modules', 'wrangler', 'bin', 'wrangler.js');
const BUCKET = 'kyle-site-assets';
const BINDING = 'MODELS';
// public URL path (relative to the site root, as the viewer requests it) <- local source file; optional ones are skipped when absent
const SOURCES = {
  '/kylemodel/kylemodel.glb': { src: 'kylemodel/kylemodel.glb' },
  '/sunset-environment/sunset-environment.glb': { src: 'sunset-environment/sunset-environment.glb' },
  '/sunset-environment/sunset-environment.phone.glb': { src: 'sunset-environment/sunset-environment.phone.glb' },
  '/kylemodel/web/placeholder.glb': { src: 'kylemodel/web/placeholder.glb', optional: true },
};
const TYPE = 'model/gltf-binary';

const [cmd, ...flags] = process.argv.slice(2);
const where = flags.includes('--local') ? '--local' : '--remote';
if (!['sync', 'verify'].includes(cmd) || flags.some((f) => !['--local', '--remote'].includes(f))) {
  console.error('usage: node deploy/assets.mjs <sync|verify> [--local|--remote]');
  process.exit(2);
}

const wrangler = (args, opts = {}) => execFileSync(process.execPath, [WRANGLER, ...args], { cwd: ROOT, stdio: opts.quiet ? ['ignore', 'pipe', 'pipe'] : 'inherit', encoding: 'utf8' });
function sha256File(p) {
  const h = createHash('sha256'), fd = openSync(p, 'r'), buf = Buffer.alloc(8 << 20);
  try { for (let n; (n = readSync(fd, buf, 0, buf.length, null)) > 0;) h.update(buf.subarray(0, n)); } finally { closeSync(fd); }
  return h.digest('hex');
}
const MiB = 1048576;
const loadManifest = () => (existsSync(MANIFEST) ? JSON.parse(readFileSync(MANIFEST, 'utf8')) : { bucket: BUCKET, binding: BINDING, files: {} });

let lastError = '';
/** is `<key>/.ok` in the bucket? (a few bytes downloaded) */
function uploaded(key) {
  const tmp = mkdtempSync(join(tmpdir(), 'r2ok-'));
  try { wrangler(['r2', 'object', 'get', `${BUCKET}/${key}/.ok`, where, '--file', join(tmp, 'ok')], { quiet: true }); return true; } catch (err) {
    // keep wrangler's own reason (not found / no permission / bad token): `verify` prints it, so a CI failure says why
    if (!lastError) lastError = String(err.stderr || err.stdout || err.message || err).trim();   // the first failure, whole
    return false;
  } finally { rmSync(tmp, { recursive: true, force: true }); }
}

if (cmd === 'sync') {
  const manifest = loadManifest();
  const next = {};
  for (const [url, { src, optional }] of Object.entries(SOURCES)) {
    const path = join(ROOT, src);
    if (!existsSync(path)) {
      if (manifest.files[url]) { console.warn(`${src} is not here: keeping its manifest entry (${manifest.files[url].key})`); next[url] = manifest.files[url]; }
      else if (!optional) { console.error(`missing ${src}: generate it with the Blender pipeline first`); process.exit(1); }
      continue;
    }
    const sha256 = sha256File(path), size = statSync(path).size, key = `glb/${sha256.slice(0, 16)}/${basename(src)}`;
    next[url] = { key, sha256, size, type: TYPE };
    if (uploaded(key)) { console.log(`ok       ${url}  ${(size / MiB).toFixed(2)} MiB  (already in R2 as ${key})`); continue; }
    console.log(`upload   ${url}  ${(size / MiB).toFixed(2)} MiB -> ${BUCKET}/${key}`);
    wrangler(['r2', 'object', 'put', `${BUCKET}/${key}`, where, '--file', path, '--content-type', TYPE, '--force']);
    const tmp = mkdtempSync(join(tmpdir(), 'r2ok-')); writeFileSync(join(tmp, 'ok'), sha256 + '\n');
    try { wrangler(['r2', 'object', 'put', `${BUCKET}/${key}/.ok`, where, '--file', join(tmp, 'ok'), '--content-type', 'text/plain', '--force']); } finally { rmSync(tmp, { recursive: true, force: true }); }
  }
  // the manifest records what the CODE should load; only a remote sync changes it (a --local sync leaves the committed file alone unless it is new)
  const out = JSON.stringify({ bucket: BUCKET, binding: BINDING, files: Object.fromEntries(Object.entries(next).sort()) }, null, 2) + '\n';
  if (where === '--remote' || !existsSync(MANIFEST)) { if (!existsSync(MANIFEST) || readFileSync(MANIFEST, 'utf8') !== out) { writeFileSync(MANIFEST, out); console.log('updated deploy/assets.json: commit it'); } }
  else if (readFileSync(MANIFEST, 'utf8') !== out) console.warn('local models differ from deploy/assets.json: run  npm run assets:sync  (remote) before deploying');
} else {
  const manifest = loadManifest();
  const missing = Object.entries(manifest.files).filter(([, f]) => !uploaded(f.key));
  const n = Object.keys(manifest.files).length;
  if (!n) { console.error('deploy/assets.json lists no files: run  npm run assets:sync'); process.exit(1); }
  if (missing.length) {
    for (const [url, f] of missing) console.error(`NOT in R2 (${where.slice(2)}): ${url} -> ${f.key}`);
    if (lastError) console.error(`wrangler said (first failing check):\n${lastError}`);
    process.exit(1);
  }
  console.log(`all ${n} models in deploy/assets.json are in R2 (${where.slice(2)})`);
}
