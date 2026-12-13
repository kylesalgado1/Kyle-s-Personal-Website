import assert from 'node:assert/strict';
import test from 'node:test';
import * as THREE from 'three';
import { prepareHills } from '../web/hills.js';
import { plantGrass } from '../web/grass.js';
import { SUN_DIRECTION } from '../web/sunset.js';
import { LightSlot, SkyTint, hueChroma } from '../web/sky_tint.js';

function field(width, depth, segments) {
  const geometry = new THREE.PlaneGeometry(width, depth, segments, segments).rotateX(-Math.PI / 2);
  return new THREE.Mesh(geometry, new THREE.MeshStandardMaterial());
}

test('hill normals are unit length and the crest shelters only its lee side', () => {
  const mesh = field(600, 600, 30);
  const { position } = mesh.geometry.attributes;
  for (let i = 0; i < position.count; i++) {
    position.setY(i, 90 * Math.exp(-((position.getZ(i) / 65) ** 2)));
  }
  const original = position.array.slice();
  mesh.position.z = -960;
  mesh.updateMatrixWorld();
  prepareHills(mesh, new THREE.Vector3(0, 0.18, -1).normalize());
  const { hillNormal, hillRelief } = mesh.geometry.attributes;
  const n = new THREE.Vector3();
  for (let i = 0; i < position.count; i++) {
    n.fromBufferAttribute(hillNormal, i);
    assert.ok(n.y > 0 && Math.abs(n.length() - 1) < 1e-5);
    assert.equal(hillRelief.getX(i), 0, 'no height change where houses stand');
    const sky = hillRelief.getY(i);
    assert.ok(sky >= 0 && sky <= 1);
    if (Math.abs(position.getX(i)) < 80) {
      if (position.getZ(i) > 150) assert.ok(sky < 0.1);
      if (position.getZ(i) < -150) assert.ok(sky > 0.9);
    }
  }
  assert.deepEqual(position.array, original);
});

test('wild oats are rooted on the sloped lot, repeatable and cheaper on phones', () => {
  const mesh = field(6, 6, 5);
  mesh.position.set(0, 2, -9);
  mesh.rotation.x = Math.atan(0.1);
  mesh.updateMatrixWorld();
  const grow = phone => plantGrass(mesh, phone, () => {});
  const full = grow(false), reduced = grow(true);
  assert.ok(full.isInstancedMesh && full.count > 0);
  assert.ok(reduced.count < full.count && reduced.geometry.index.count < full.geometry.index.count);
  assert.deepEqual(full.instanceMatrix.array, grow(false).instanceMatrix.array);
  const matrix = new THREE.Matrix4(), root = new THREE.Vector3();
  for (let i = 0; i < full.count; i++) {
    full.getMatrixAt(i, matrix);
    root.setFromMatrixPosition(matrix);
    assert.ok(Math.abs(root.y - (2 - 0.1 * (root.z + 9))) < 1e-5);
  }
});

test('Golden hour keeps the original portrait probe and restores it after a picker transition', () => {
  const rgb = [0.594, 0.234, 0.366];
  const tint = new SkyTint({ anchor: { rgb, ...hueChroma(rgb) }, applySky() {} });
  const original = { texture: {}, scale: 1 };
  let current = original.texture;
  const subject = tint.addLight(new LightSlot({
    name: 'subject', original, sunsetStrength: 0,
    build: () => ({ texture: {}, dispose() {} }),
    apply: texture => { current = texture; },
  }));
  tint.set('golden', { instant: true });
  assert.equal(subject.stats.rebuilds, 0);
  tint.set('lavender', { instant: true });
  assert.notEqual(current, original.texture);
  tint.set('golden');
  for (let i = 0; i < 240; i++) tint.update(1 / 60);
  assert.equal(tint.moving, false);
  assert.equal(current, original.texture);
  assert.equal(tint.current.sunset, 1);
  assert.ok(SUN_DIRECTION.x < 0 && SUN_DIRECTION.z < 0 && SUN_DIRECTION.y > 0);
});
