// The phone build of the environment (2026-12-05, iPhone mode): a lighter copy of sunset-environment.glb for phones.
//   node tools/phone.mjs [in.glb] [out.glb]          (npm run phone)
// Defaults: sunset-environment.glb -> sunset-environment.phone.glb. The viewer (kylemodel/web/main.js, PHONE) loads it on
// phones and falls back to the full file if it is missing. `npm run optimize` runs this after it (postoptimize, which gets
// none of optimize's arguments), so the two stay in step;
// the phone file records the full file's sha256 in asset.extras.phone_build.
//
// Why: the full file is 37 MB to download and ~350 MB of GPU textures with mipmaps; iOS Safari reloads a tab that uses
// too much memory, and a phone on cellular waits for every MB. What changes (and only that):
//  1. Textures at half resolution (2048 -> 1024, 1024 -> 512, hills_macro 4096x2048 -> 2048x1024). The sky (sky_dome,
//     sky_detail) keeps full resolution: it is the sharp, screen-filling part behind Kyle. On a phone the scenery behind
//     him is a few hundred device pixels across, so the halved ground / house / tree textures read about the same.
//  2. The far trees' foliage cards (Trees far 03-05, alpha-tested quads) thinned to KEEP_FAR of the cards, the kept ones
//     scaled by 1/sqrt(KEEP_FAR) about their centre: the crowns keep their coverage and outline, with fewer, larger leaves.
//  3. The far houses and the far trees' bark simplified (meshopt, SIMPLIFY): stopped by an absolute error in metres, not a
//     ratio, with borders locked, so a lone quad (a lit window, a door, trim) is never deleted, only redundant edges
//     inside a surface are collapsed. The build fails if any simplified primitive loses more than AREA_TOL of its area.
// Node, mesh, material and texture order, names and extras are untouched (the viewer keys its draw order on glTF node /
// material indices and patches materials by name: main.js setDrawKeys, env_real.js, sky_anim.js, sky_tint.js), so this is
// not dedup'd, joined, flattened or pruned. Morph targets (the wind) only exist on near / mid meshes, which are untouched.
import { NodeIO } from '@gltf-transform/core';
import { ALL_EXTENSIONS } from '@gltf-transform/extensions';
import {
  compactPrimitive, dequantize, meshopt, quantize, reorder, simplifyPrimitive, textureCompress, weldPrimitive,
} from '@gltf-transform/functions';
import { MeshoptDecoder, MeshoptEncoder, MeshoptSimplifier } from 'meshoptimizer';
import sharp from 'sharp';
import { readFileSync, renameSync, statSync } from 'node:fs';
import { resolve } from 'node:path';
import { createHash } from 'node:crypto';

const [input = 'sunset-environment.glb', output = 'sunset-environment.phone.glb'] = process.argv.slice(2);
if (resolve(output) === resolve(input) || !/\.phone\.glb$/.test(output)) {
  console.error(`phone build: the output must be a separate *.phone.glb (got ${output}): not written`);
  process.exit(1);
}

const KEEP_FAR = 0.45;                                      // share of the far trees' foliage cards kept
const FAR_FOLIAGE = /^Trees far \d+$/;                      // meshes whose MASK (foliage) primitive is thinned
const SIMPLIFY = [                                          // meshopt simplify, as far as `metres` of world-space error allows
  { mesh: /^Houses far$/, metres: 0.08 },
  { mesh: /^Trees far \d+$/, opaqueOnly: true, metres: 0.05 },
];
const AREA_TOL = 0.02;                                      // the most surface area a simplified primitive may lose
const SKY = /^(sky_dome|sky_detail)$/;                      // full resolution

await Promise.all([MeshoptDecoder.ready, MeshoptEncoder.ready, MeshoptSimplifier.ready]);
const io = new NodeIO()
  .registerExtensions(ALL_EXTENSIONS)
  .registerDependencies({ 'meshopt.decoder': MeshoptDecoder, 'meshopt.encoder': MeshoptEncoder });
const doc = await io.read(input);
const root = doc.getRoot();
const before = snapshot();

// ---- 1. textures: half size, same format (WebP), same quality as tools/optimize.mjs used for each role
for (const tex of root.listTextures()) {
  if (SKY.test(tex.getName())) continue;
  const [w, h] = tex.getSize();
  const name = tex.getName().replace(/[.*+?^${}()|[\]\\]/g, '\\$&');
  const normal = root.listMaterials().some((m) => m.getNormalTexture() === tex);
  await doc.transform(textureCompress({
    encoder: sharp, targetFormat: 'webp', effort: 80, pattern: new RegExp(`^${name}$`),
    resize: [Math.max(256, w >> 1), Math.max(256, h >> 1)], quality: normal ? 90 : (name.startsWith('hills') ? 94 : 86),
  }));
}

// ---- geometry needs float positions to edit
await doc.transform(dequantize());

// ---- 2. far foliage: fewer, larger cards
let cardsIn = 0, cardsOut = 0;
for (const mesh of root.listMeshes()) {
  if (!FAR_FOLIAGE.test(mesh.getName())) continue;
  for (const prim of mesh.listPrimitives()) {
    if (prim.getMaterial()?.getAlphaMode() !== 'MASK' || prim.listTargets().length) continue;
    const r = thinCards(prim, KEEP_FAR);
    cardsIn += r.in; cardsOut += r.out;
  }
}

// ---- 3. simplify the far houses and far bark
let simpIn = 0, simpOut = 0;
for (const s of SIMPLIFY) for (const mesh of root.listMeshes()) {
  if (!s.mesh.test(mesh.getName())) continue;
  // world scale of the mesh's largest instance: meshopt's error is relative to the mesh's own extent
  const world = Math.max(0, ...mesh.listParents().filter((p) => p.propertyType === 'Node').map((n) => {
    const m = n.getWorldMatrix(); return Math.max(Math.hypot(m[0], m[1], m[2]), Math.hypot(m[4], m[5], m[6]), Math.hypot(m[8], m[9], m[10]));
  }));
  if (!world) continue;
  for (const prim of mesh.listPrimitives()) {
    if (prim.listTargets().length) continue;
    if (s.opaqueOnly && prim.getMaterial()?.getAlphaMode() !== 'OPAQUE') continue;
    const a0 = area(prim), t0 = prim.getIndices().getCount() / 3;
    weldPrimitive(prim);
    const extent = MeshoptSimplifier.getScale(prim.getAttribute('POSITION').getArray(), 3);
    simplifyPrimitive(prim, { simplifier: MeshoptSimplifier, ratio: 0, error: s.metres / (extent * world), lockBorder: true });
    const a1 = area(prim), t1 = prim.getIndices().getCount() / 3;
    if (a1 < a0 * (1 - AREA_TOL)) {
      console.error(`phone build: simplifying ${mesh.getName()} / ${prim.getMaterial()?.getName()} lost ${((1 - a1 / a0) * 100).toFixed(1)} % of its area: not written`);
      process.exit(1);
    }
    simpIn += t0; simpOut += t1;
  }
}

await doc.transform(
  reorder({ encoder: MeshoptEncoder, target: 'performance' }),
  quantize({ quantizePosition: 16, quantizeNormal: 8, quantizeTexcoord: 14, quantizeColor: 8, quantizeGeneric: 12 }),
  meshopt({ encoder: MeshoptEncoder, level: 'high' }),
);

// ---- the contract: the same nodes / meshes / materials / textures, in the same order, with the same names
const after = snapshot();
for (const k of Object.keys(before)) {
  if (JSON.stringify(before[k]) !== JSON.stringify(after[k])) { console.error(`phone build changed the ${k} list: not written`); process.exit(1); }
}
// which full file this was built from (asset.extras.phone_build): `npm run optimize` rebuilds both, and a stale phone file
// shows up as a hash that is not the full file's
const asset = root.getAsset();
asset.extras = { ...(asset.extras || {}), phone_build: { source: input.split('/').pop(), bytes: statSync(input).size,
  sha256: createHash('sha256').update(readFileSync(input)).digest('hex') } };
const tmp = `${output}.${process.pid}.tmp.glb`;
await io.write(tmp, doc);
renameSync(tmp, output);

let tris = 0;
for (const m of root.listMeshes()) for (const p of m.listPrimitives()) tris += (p.getIndices()?.getCount() ?? p.getAttribute('POSITION').getCount()) / 3;
const mb = (f) => (statSync(f).size / 1e6).toFixed(2);
console.log(`phone build: ${input} (${mb(input)} MB) -> ${output} (${mb(output)} MB), ${Math.round(tris)} triangles; far foliage cards ${cardsIn} -> ${cardsOut}; simplified ${simpIn} -> ${simpOut} triangles`);
for (const t of root.listTextures()) console.log(`  ${t.getName()} ${t.getSize().join('x')} ${(t.getImage().byteLength / 1024).toFixed(0)} KB`);

function snapshot() {
  return {
    nodes: root.listNodes().map((n) => [n.getName(), n.getMesh()?.getName() ?? null, JSON.stringify(n.getExtras())]),
    meshes: root.listMeshes().map((m) => [m.getName(), m.listPrimitives().length, m.listPrimitives().map((p) => p.getMaterial()?.getName()), JSON.stringify(m.getExtras())]),
    materials: root.listMaterials().map((m) => [m.getName(), m.getAlphaMode()]),
    textures: root.listTextures().map((t) => t.getName()),
  };
}

/** Total triangle area of an indexed primitive (its own units). */
function area(prim) {
  const P = prim.getAttribute('POSITION').getArray(), I = prim.getIndices().getArray();
  let s = 0;
  for (let t = 0; t < I.length; t += 3) {
    const a = 3 * I[t], b = 3 * I[t + 1], c = 3 * I[t + 2];
    const ux = P[b] - P[a], uy = P[b + 1] - P[a + 1], uz = P[b + 2] - P[a + 2];
    const vx = P[c] - P[a], vy = P[c + 1] - P[a + 1], vz = P[c + 2] - P[a + 2];
    s += Math.hypot(uy * vz - uz * vy, uz * vx - ux * vz, ux * vy - uy * vx) / 2;
  }
  return s;
}

/** Keep `keep` of the primitive's cards (connected sets of triangles), scaled by 1/sqrt(keep) about their centre. */
function thinCards(prim, keep) {
  const pos = prim.getAttribute('POSITION'), idx = prim.getIndices();
  const P = pos.getArray(), I = idx.getArray();
  const nv = pos.getCount(), parent = new Int32Array(nv).map((_, i) => i);
  const find = (a) => { while (parent[a] !== a) { parent[a] = parent[parent[a]]; a = parent[a]; } return a; };
  for (let t = 0; t < I.length; t += 3) {
    const a = find(I[t]), b = find(I[t + 1]), c = find(I[t + 2]);
    parent[b] = a; parent[find(c)] = a;
  }
  // per card: centroid of its vertices, and a deterministic keep decision (hash of its smallest vertex index)
  const sum = new Map();
  for (let v = 0; v < nv; v++) {
    const r = find(v); let s = sum.get(r);
    if (!s) { s = { x: 0, y: 0, z: 0, n: 0, min: v }; sum.set(r, s); }
    s.x += P[3 * v]; s.y += P[3 * v + 1]; s.z += P[3 * v + 2]; s.n++;
  }
  const scale = 1 / Math.sqrt(keep);
  const kept = new Set();
  for (const [r, s] of sum) {
    const h = (Math.imul(s.min + 1, 2654435761) >>> 0) / 4294967296;
    if (h < keep) kept.add(r);
  }
  for (let v = 0; v < nv; v++) {
    const r = find(v); if (!kept.has(r)) continue;
    const s = sum.get(r), cx = s.x / s.n, cy = s.y / s.n, cz = s.z / s.n;
    P[3 * v] = cx + (P[3 * v] - cx) * scale; P[3 * v + 1] = cy + (P[3 * v + 1] - cy) * scale; P[3 * v + 2] = cz + (P[3 * v + 2] - cz) * scale;
  }
  pos.setArray(P);
  const out = [];
  for (let t = 0; t < I.length; t += 3) if (kept.has(find(I[t]))) out.push(I[t], I[t + 1], I[t + 2]);
  idx.setArray(new Uint32Array(out));
  compactPrimitive(prim);
  return { in: sum.size, out: kept.size };
}
