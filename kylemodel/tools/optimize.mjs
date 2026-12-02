// Optimize the raw Blender export of the character for the web.
//   node tools/optimize.mjs [in.glb] [out.glb]          (npm run optimize)
// Defaults: build/kylemodel.raw.glb -> kylemodel.glb (paths relative to kylemodel/). The build
// (src/build_character.py) writes to build/kylemodel.glb and moves it into place after its checks.
//
// Steps:
// 1. dedup (names kept: the viewer finds materials/objects by name) + prune (keeps attributes, leaf
//    nodes and anything carrying extras), weld (bitwise-identical vertices only; glTF-Transform 4.5
//    hashes morph-target attributes too, so blink targets survive).
// 2. Morph-target NORMAL deltas shorter than MORPH_NORMAL_EPS are zeroed: Blender exports a normal
//    delta for every vertex whose smoothed normal moved by float noise (about 93 % of the entries),
//    and the targets are written as sparse accessors, which EXT_meshopt_compression does not compress.
// 3. The web contract (scene extras 'web_contract', written by build_character): each material in
//    web_contract.alpha_cutoff gets that glTF alphaCutoff (the viewer's value, so a consumer that skips
//    KyleCharacter.prepare still cuts the hair cards where the site does). A material the GLB does not
//    have (a --skip build) is skipped; one that is not MASK is an error.
// 4. WebP textures, <= 2048 px. Colour-like slots lossy q90. Normal maps never go through lossy WebP:
//    its 4:2:0 chroma subsampling turns a per-pixel normal map's x/z detail into 4-18 deg errors (mean;
//    the braided cord's 17.6 deg). They use near-lossless WebP instead (libwebp preprocessing: each
//    channel moves by a bounded amount, then lossless coding): level NORMAL_NL_TILING for the tiling
//    fabric normals and the hair-card normal map (NORMAL_LOSSY_NAMES; fleece, tee, cord: max 6 deg),
//    level 80 for the others (eyes: max 0.8 deg).
// 5. meshopt compression (EXT_meshopt_compression, required; it reorders and quantizes first:
//    positions 16 bit, normals 8 bit octahedral, UVs 14 bit, weights 8 bit). Skins, morph targets
//    (+ their targetNames) and extras are kept. three.js: GLTFLoader.setMeshoptDecoder(MeshoptDecoder).
//
// The output is written only when the contract holds: the optimized GLB is serialized in memory,
// read back (meshopt-decoded) and compared with the input (morph targets, joints, extras, KM_
// nodes, materials, vertex and triangle counts); only then is it written to <out>.<pid>.tmp.glb and
// renamed over <out>. On a contract change or any error nothing is written and the exit code is 1.
import { NodeIO } from '@gltf-transform/core';
import { ALL_EXTENSIONS, EXTMeshoptCompression } from '@gltf-transform/extensions';
import { dedup, prune, quantize, reorder, textureCompress, weld } from '@gltf-transform/functions';
import { MeshoptDecoder, MeshoptEncoder } from 'meshoptimizer';
import { renameSync, rmSync, statSync, writeFileSync } from 'node:fs';
import { createRequire } from 'node:module';
import { dirname, join, resolve } from 'node:path';
import { fileURLToPath } from 'node:url';
import { gzipSync } from 'node:zlib';

const ROOT = resolve(dirname(fileURLToPath(import.meta.url)), '..');
// glTF-Transform's ndarray-pixels brings its own sharp (0.35, nested); loading our top-level sharp
// (0.34, the version sunset-environment pins) as well puts two libvips builds in one process
// (objc duplicate-class warnings, possible crashes). Use the nested instance when it exists.
const require = createRequire(import.meta.url);
let sharp;
try { sharp = createRequire(require.resolve('ndarray-pixels'))('sharp'); } catch { sharp = require('sharp'); }
const [input = join(ROOT, 'build', 'kylemodel.raw.glb'), output = join(ROOT, 'kylemodel.glb')] = process.argv.slice(2);

const MORPH_NORMAL_EPS = 1e-3;          // |delta n| below this is float noise (0.06 deg)
// Normal maps encoded at NORMAL_NL_TILING (matched by texture name: hoodie_normal, hoodie_tee_normal,
// hoodie_cord_normal, any later hoodie_*normal, hair_normal). Level 20 = each channel within +-8/255.
const NORMAL_LOSSY_NAMES = /^(hoodie_.*normal|hair_normal)$/;
const NORMAL_OTHER_NAMES = /^(?!(hoodie_.*normal|hair_normal)$).+$/;   // every other (named) normal map
const NORMAL_NL_TILING = 20;
const NORMAL_NL_OTHER = 80;

await MeshoptDecoder.ready;
await MeshoptEncoder.ready;
const io = new NodeIO()
  .registerExtensions(ALL_EXTENSIONS)
  .registerDependencies({ 'meshopt.decoder': MeshoptDecoder, 'meshopt.encoder': MeshoptEncoder });

const doc = await io.read(input);
const root = doc.getRoot();

// ---------------------------------------------------------------- what must survive
function contract(d) {
  const r = d.getRoot();
  const morphs = {};
  const geometry = {};
  for (const mesh of r.listMeshes()) {
    const names = mesh.getExtras()?.targetNames;
    if (Array.isArray(names) && names.length) morphs[mesh.getName()] = names.join(',');
    let tris = 0, verts = 0;
    for (const p of mesh.listPrimitives()) {
      const idx = p.getIndices(); const pos = p.getAttribute('POSITION');
      verts += pos ? pos.getCount() : 0;
      tris += idx ? idx.getCount() / 3 : (pos ? pos.getCount() / 3 : 0);
    }
    geometry[mesh.getName()] = `${Math.round(tris)} tris`;
  }
  const extras = [];
  for (const scene of r.listScenes()) {
    if (Object.keys(scene.getExtras()).length) extras.push(`scene:${JSON.stringify(scene.getExtras())}`);
    for (const node of scene.listChildren()) {
      if (Object.keys(node.getExtras()).length) extras.push(`${node.getName()}:${JSON.stringify(node.getExtras())}`);
    }
  }
  return {
    morphs,
    geometry,
    skins: r.listSkins().map((s) => `${s.getName() || 'skin'}(${s.listJoints().length} joints)`),
    joints: [...new Set(r.listSkins().flatMap((s) => s.listJoints().map((j) => j.getName())))].sort(),
    extras,
    nodes: r.listNodes().map((n) => n.getName()).filter((n) => /^KM_/.test(n)).sort(),
    materials: r.listMaterials().map((m) => m.getName()).sort(),
  };
}
const before = contract(doc);
const vertsBeforeWeld = {};
for (const mesh of root.listMeshes()) {
  vertsBeforeWeld[mesh.getName()] = mesh.listPrimitives().reduce((n, p) => n + (p.getAttribute('POSITION')?.getCount() || 0), 0);
}

// ---------------------------------------------------------------- 1. transforms
await doc.transform(
  dedup({ keepUniqueNames: true }),
  prune({ keepAttributes: true, keepLeaves: true, keepExtras: true, keepSolidTextures: true }),
  weld(),
);

// ---------------------------------------------------------------- 2a. no normal deltas on the arc correctives
// blink_*_mid (weighted 4w(1-w)) moves the half-closed lid back onto its arc. Blender exports the normals of the rest
// pose plus that corrective alone, a pose the face never takes: with the round-3 lid band (the pretarsal skin between
// the margin and the crease stretches 5-10x) they tilted the half-closed lid toward the sky, a bright, noisy flash
// mid-blink (band luminance 1.19 x the lid skin above at w 0.5, 0.82 at w 1; zeroed: 0.76-0.83 at every w). Without
// them the shading normal at w 0.5 is the blend of the open and the closed normal.
let midNormalsZeroed = 0;
for (const mesh of root.listMeshes()) {
  const names = mesh.getExtras()?.targetNames || [];
  for (const prim of mesh.listPrimitives()) prim.listTargets().forEach((t, i) => {
    const a = t.getAttribute('NORMAL');
    if (!a || !/_mid$/.test(names[i] || '')) return;
    const zero = [0, 0, 0];
    for (let j = 0, n = a.getCount(); j < n; j++) a.setElement(j, zero);
    midNormalsZeroed++;
  });
}

// ---------------------------------------------------------------- 2. morph-normal noise (after weld: welding is unchanged)
// (a target that still moves most normals afterwards - the lash cards turn with the lid - is written dense:
// meshopt compresses a dense accessor, not a sparse one)
let normalKept = 0, normalZeroed = 0;
for (const mesh of root.listMeshes()) for (const prim of mesh.listPrimitives()) for (const t of prim.listTargets()) {
  const a = t.getAttribute('NORMAL');
  if (!a) continue;
  const el = [0, 0, 0];
  const zero = [0, 0, 0];
  let kept = 0;
  for (let i = 0, n = a.getCount(); i < n; i++) {
    a.getElement(i, el);
    const len = Math.hypot(el[0], el[1], el[2]);
    if (len === 0) continue;
    if (len < MORPH_NORMAL_EPS) { a.setElement(i, zero); normalZeroed++; } else { kept++; normalKept++; }
  }
  if (a.getSparse() && kept > a.getCount() / 3) a.setSparse(false);
}

// ---------------------------------------------------------------- 3. the web contract's alpha cut-offs
const webContract = root.listScenes().map((s) => s.getExtras()?.web_contract).find((c) => c && typeof c === 'object');
const cutoffLines = [];
const cutoffsSet = {};
for (const [name, cut] of Object.entries(webContract?.alpha_cutoff || {})) {
  const mat = root.listMaterials().find((m) => m.getName() === name);
  if (!mat) { cutoffLines.push(`${name}: not in this GLB (skipped)`); continue; }
  if (mat.getAlphaMode() !== 'MASK') throw new Error(`web_contract.alpha_cutoff: material "${name}" is ${mat.getAlphaMode()}, not MASK`);
  if (!(typeof cut === 'number' && cut > 0 && cut < 1)) throw new Error(`web_contract.alpha_cutoff.${name} = ${cut}: not in (0, 1)`);
  cutoffLines.push(`${name} ${mat.getAlphaCutoff()} -> ${cut}`);
  mat.setAlphaCutoff(cut);
  cutoffsSet[name] = cut;
}

// ---------------------------------------------------------------- 4. textures
// The passes are mutually exclusive (by slot and, for the normal maps, by name: an embedded texture's URI is
// empty, and textureCompress skips a texture only when neither its name nor its URI matches), so no texture
// is encoded twice.
await doc.transform(
  textureCompress({ encoder: sharp, targetFormat: 'webp', slots: /^normalTexture$/, pattern: NORMAL_LOSSY_NAMES, nearLossless: true, quality: NORMAL_NL_TILING, effort: 80, resize: [2048, 2048] }),
  textureCompress({ encoder: sharp, targetFormat: 'webp', slots: /^normalTexture$/, pattern: NORMAL_OTHER_NAMES, nearLossless: true, quality: NORMAL_NL_OTHER, effort: 80, resize: [2048, 2048] }),
  textureCompress({ encoder: sharp, targetFormat: 'webp', slots: /^(?!normalTexture$).*$/, quality: 90, effort: 80, resize: [2048, 2048] }),
);

const unencoded = root.listTextures().filter((t) => t.getMimeType() !== 'image/webp').map((t) => t.getName() || '(unnamed)');
if (unencoded.length) throw new Error(`textures not encoded to WebP (unnamed, or matched by no pass): ${unencoded.join(', ')}`);

// ---------------------------------------------------------------- 5. meshopt
// = glTF-Transform's meshopt({ level: 'high' }) (reorder, quantize, EXT_meshopt_compression with
// filters), except that morph-target NORMAL/TANGENT deltas stay float: quantize() stores them as
// normalized ints and clamps them to [-1, 1], but a closing eyelid's normals turn by 60-80 deg
// (deltas up to ~1.2). Float deltas are still meshopt-encoded (filter NONE) and mostly zeros.
const QUANT = /^(POSITION|TEXCOORD|JOINTS|WEIGHTS|COLOR)(_\d+)?$/;
let wideNormals = 0;
for (const mesh of root.listMeshes()) for (const prim of mesh.listPrimitives()) for (const t of prim.listTargets()) {
  for (const sem of ['NORMAL', 'TANGENT']) {
    const a = t.getAttribute(sem);
    if (a && (Math.min(...a.getMin([])) < -1 || Math.max(...a.getMax([])) > 1)) wideNormals++;
  }
}
await doc.transform(
  reorder({ encoder: MeshoptEncoder, target: 'size' }),
  quantize({ pattern: QUANT, patternTargets: QUANT, quantizePosition: 16, quantizeNormal: 8, quantizeTexcoord: 14, quantizeColor: 8, quantizeWeight: 8, quantizeGeneric: 12 }),
);
doc.createExtension(EXTMeshoptCompression).setRequired(true)
  .setEncoderOptions({ method: EXTMeshoptCompression.EncoderMethod.FILTER });

// ---------------------------------------------------------------- serialize, check, then write
const bytes = await io.writeBinary(doc);
const back = await io.readBinary(bytes);                 // what a loader gets back from these bytes
const after = contract(back);
const problems = [];
// (quantize() gives each skinned mesh its own copy of the skin, with corrected inverse bind
// matrices, so the skin count may grow; the joint set must not change.)
for (const key of ['morphs', 'geometry', 'joints', 'extras', 'nodes', 'materials']) {
  const a = JSON.stringify(before[key]), b = JSON.stringify(after[key]);
  if (a !== b) problems.push(`${key} changed: ${a} -> ${b}`);
}
for (const [name, cut] of Object.entries(cutoffsSet)) {
  const m = back.getRoot().listMaterials().find((x) => x.getName() === name);
  if (!m || Math.abs(m.getAlphaCutoff() - cut) > 1e-6) problems.push(`material ${name}: alphaCutoff ${m?.getAlphaCutoff()} != web_contract ${cut}`);
}
if (problems.length) {
  console.error(`CONTRACT CHANGED (${output} NOT written):\n  ` + problems.join('\n  '));
  process.exit(1);
}
const tmp = `${output}.${process.pid}.tmp.glb`;           // ends in .glb: a binary file
try {
  writeFileSync(tmp, bytes);
  renameSync(tmp, output);
} catch (err) {
  rmSync(tmp, { force: true });
  throw err;
}

// ---------------------------------------------------------------- report
let tris = 0, verts = 0;
const meshLines = [];
for (const mesh of root.listMeshes()) {
  let mt = 0, mv = 0;
  for (const p of mesh.listPrimitives()) {
    const idx = p.getIndices(); const pos = p.getAttribute('POSITION');
    mv += pos ? pos.getCount() : 0;
    mt += idx ? idx.getCount() / 3 : (pos ? pos.getCount() / 3 : 0);
  }
  tris += mt; verts += mv;
  const targets = mesh.getExtras()?.targetNames;
  meshLines.push(`  ${mesh.getName()}: ${Math.round(mt)} tris, ${mv} verts (${vertsBeforeWeld[mesh.getName()]} before weld)${targets ? `, morphs ${targets.join('/')}` : ''}`);
}
let texBytes = 0;
const texLines = root.listTextures().map((t) => {
  const size = t.getSize(); const nb = t.getImage()?.byteLength || 0; texBytes += nb;
  return `  ${t.getName() || t.getURI() || '(texture)'} ${t.getMimeType()} ${size ? size.join('x') : '?'} ${(nb / 1024).toFixed(0)} KB`;
});
const inB = statSync(input).size, outB = statSync(output).size;
const gz = gzipSync(bytes, { level: 9 }).length;
const mb = (b) => (b / 1e6).toFixed(2) + ' MB';
console.log(`optimized ${input} (${mb(inB)}) -> ${output} (${mb(outB)}, gzip -9 ${mb(gz)})`);
console.log(`meshes ${root.listMeshes().length}, triangles ${Math.round(tris)}, vertices ${verts}`);
for (const l of meshLines) console.log(l);
console.log(`morph-target normal deltas: ${normalKept} kept, ${normalZeroed} below ${MORPH_NORMAL_EPS} zeroed; arc correctives without normal deltas: ${midNormalsZeroed}`);
console.log(`materials ${after.materials.join(', ')}`);
console.log(`alpha cut-offs from web_contract: ${cutoffLines.join(', ') || (webContract ? 'none listed' : 'no web_contract in the scene extras')}`);
console.log(`textures ${root.listTextures().length} (${mb(texBytes)}); normal maps near-lossless WebP, level ${NORMAL_NL_TILING} for ${NORMAL_LOSSY_NAMES}, ${NORMAL_NL_OTHER} otherwise`);
for (const l of texLines) console.log(l);
console.log(`skins ${after.skins.length} (${[...new Set(after.skins)].join(', ') || 'none'}); joints ${after.joints.join(' ')}`);
if (wideNormals) console.log(`morph normal/tangent targets with deltas beyond +-1 (kept as float): ${wideNormals}`);
console.log(`extras ${after.extras.map((e) => e.slice(0, e.indexOf(':'))).join(', ') || 'none'}`);
console.log(`extensions ${root.listExtensionsUsed().map((e) => e.extensionName + (e.isRequired() ? '*' : '')).join(', ')}`);
console.log('contract kept (read back from the written bytes): morphs, triangles, joints, extras, KM_ nodes, materials');
