// Report triangles and decoded bytes per mesh group:  node tools/mesh_report.mjs sunset-environment.glb
import { NodeIO } from '@gltf-transform/core';
import { ALL_EXTENSIONS } from '@gltf-transform/extensions';
import { MeshoptDecoder } from 'meshoptimizer';
await MeshoptDecoder.ready;
const io = new NodeIO().registerExtensions(ALL_EXTENSIONS).registerDependencies({ 'meshopt.decoder': MeshoptDecoder });
const doc = await io.read(process.argv[2]);
const rows = [];
for (const m of doc.getRoot().listMeshes()) {
  let bytes = 0, tris = 0;
  for (const p of m.listPrimitives()) {
    p.listAttributes().forEach((a) => bytes += a.getArray().byteLength);
    p.listTargets().forEach((t) => t.listAttributes().forEach((a) => bytes += a.getArray().byteLength));
    if (p.getIndices()) { bytes += p.getIndices().getArray().byteLength; tris += p.getIndices().getCount() / 3; }
  }
  rows.push([m.getName(), Math.round(tris), (bytes / 1e6).toFixed(2)]);
}
const group = {};
for (const [n, t, b] of rows) { const k = n.replace(/ (near|mid|far).*$/, '').replace(/ \d+$/, ''); group[k] = group[k] || [0, 0]; group[k][0] += t; group[k][1] += +b; }
for (const [k, [t, b]] of Object.entries(group).sort((a, b) => b[1][1] - a[1][1])) console.log(k.padEnd(28), String(t).padStart(8), 'tris', b.toFixed(2).padStart(7), 'MB (decoded, quantized)');
