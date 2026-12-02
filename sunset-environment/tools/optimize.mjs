// Optimize the raw Blender export for the web.
//   node tools/optimize.mjs [in.glb] [out.glb]
// Defaults: build/sunset-environment.raw.glb -> sunset-environment.glb
//
// Steps: dedup + prune, sparse morph targets, WebP textures with size caps per
// role (sky keeps full resolution), 16-bit quantization and meshopt
// compression (EXT_meshopt_compression + KHR_mesh_quantization).
// three.js needs GLTFLoader.setMeshoptDecoder(MeshoptDecoder) to load it.
import { NodeIO } from '@gltf-transform/core';
import { ALL_EXTENSIONS } from '@gltf-transform/extensions';
import {
  dedup, prune, sparse, textureCompress, meshopt, reorder, quantize, weld,
} from '@gltf-transform/functions';
import { MeshoptDecoder, MeshoptEncoder } from 'meshoptimizer';
import sharp from 'sharp';
import { statSync } from 'node:fs';

const [input = 'build/sunset-environment.raw.glb', output = 'sunset-environment.glb'] = process.argv.slice(2);

await MeshoptDecoder.ready;
await MeshoptEncoder.ready;
const io = new NodeIO()
  .registerExtensions(ALL_EXTENSIONS)
  .registerDependencies({ 'meshopt.decoder': MeshoptDecoder, 'meshopt.encoder': MeshoptEncoder });

const doc = await io.read(input);
const root = doc.getRoot();

await doc.transform(dedup(), prune({ keepAttributes: true }), sparse({ ratio: 1 / 3 }));

// WebP everywhere; resolution caps per role. The sky (dome + v4 detail inset) and the painted hills are the
// two unique, screen-filling textures and keep full resolution.
const BIG = /^(sky_dome|sky_detail|hills_macro)/;   // v4: + the high-resolution sky inset
const passes = [
  { pattern: BIG, resize: [4096, 4096], quality: 94 },
  { slots: /^normalTexture$/, resize: [1024, 1024], quality: 90 },
  // (positive name list: textureCompress skips only if BOTH name and URI fail, and URIs are empty)
  { pattern: /^(ground_|house_|tree_|prop_)/, slots: /^(baseColorTexture|emissiveTexture)$/, resize: [2048, 2048], quality: 86 },
  { slots: /^(occlusionTexture|metallicRoughnessTexture)$/, resize: [1024, 1024], quality: 88 },
];
for (const p of passes) {
  await doc.transform(textureCompress({ encoder: sharp, targetFormat: 'webp', effort: 80, ...p }));
}

await doc.transform(
  reorder({ encoder: MeshoptEncoder, target: 'performance' }),
  quantize({ quantizePosition: 16, quantizeNormal: 10, quantizeTexcoord: 14, quantizeColor: 8, quantizeGeneric: 12 }),
  meshopt({ encoder: MeshoptEncoder, level: 'high' }),
);

await io.write(output, doc);

// Report
let tris = 0, verts = 0;
for (const mesh of root.listMeshes()) for (const p of mesh.listPrimitives()) {
  const idx = p.getIndices(); const pos = p.getAttribute('POSITION');
  verts += pos ? pos.getCount() : 0;
  tris += idx ? idx.getCount() / 3 : (pos ? pos.getCount() / 3 : 0);
}
let texBytes = 0;
const texReport = root.listTextures().map((t) => {
  const size = t.getSize(); texBytes += t.getImage()?.byteLength || 0;
  return `${t.getName() || t.getURI()} ${size ? size.join('x') : '?'} ${(t.getImage()?.byteLength / 1024).toFixed(0)}KB`;
});
const mb = (statSync(input).size / 1e6).toFixed(2), mb2 = (statSync(output).size / 1e6).toFixed(2);
console.log(`optimized ${input} (${mb} MB) -> ${output} (${mb2} MB)`);
console.log(`meshes ${root.listMeshes().length}, primitives ${root.listMeshes().reduce((a, m) => a + m.listPrimitives().length, 0)}, triangles ${Math.round(tris)}, vertices ${verts}`);
console.log(`materials ${root.listMaterials().length}, textures ${root.listTextures().length} (${(texBytes / 1e6).toFixed(2)} MB)`);
for (const line of texReport) console.log('  ' + line);
console.log(`animations ${root.listAnimations().map((a) => `${a.getName()}(${a.listChannels().length}ch)`).join(', ')}`);
