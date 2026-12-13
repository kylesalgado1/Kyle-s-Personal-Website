import assert from 'node:assert/strict';
import test from 'node:test';
import * as THREE from 'three';
import { createNeighborhood } from '../web/neighborhood.js';
import { MOON_DIRECTION } from '../web/sunset.js';

function tree() {
  const geometry = new THREE.BufferGeometry();
  geometry.setAttribute('position', new THREE.Float32BufferAttribute([0, 0, -15], 3));
  const mesh = new THREE.Mesh(geometry, new THREE.MeshStandardMaterial());
  mesh.name = 'Trees_mid_04_1';
  mesh.material.name = 'Bark';
  mesh.scale.setScalar(2);
  mesh.position.x = 3;
  return mesh;
}

function contacts(root, sun = new THREE.Vector3(-0.6, 0.18, -0.8)) {
  const shader = { ...THREE.ShaderLib.standard, uniforms: {} };
  createNeighborhood(root, sun).patch(shader, 'ground');
  return shader.uniforms.kmrContact.value.image;
}

// Evaluate the shader's world-space lookup at the nearest texel.
function sample({ data, width, height }, x, z, channel = 0) {
  const u = Math.floor(width * (0.5 + x / (-2 * z)));
  const v = Math.floor(height * (Math.log2(-z) - 1) / 8);
  return data[2 * (v * width + u) + channel];
}

test('the higher moon casts a shorter penumbra on the opposite side of the tree', () => {
  const map = contacts(tree());
  const x = 3 - 2.6 * MOON_DIRECTION.x;
  const z = -30 - 2.6 * MOON_DIRECTION.z;
  assert.ok(sample(map, x, z, 1) > 0);
  assert.equal(sample(map, x, z, 0), 0);
  assert.equal(sample(map, 6 - x, z, 1), 0);
  assert.equal(sample(map, 3 - 4 * MOON_DIRECTION.x, -30 - 4 * MOON_DIRECTION.z, 1), 0);
});

test('contact stays at the transformed root and the penumbra points away from the sun', () => {
  for (const side of [-1, 1]) {
    const sun = new THREE.Vector3(side * 0.6, 0.18, -0.8);
    const map = contacts(tree(), sun);
    const centre = sample(map, 3, -30);
    const tail = sample(map, 3 - 2.4 * sun.x, -30 - 2.4 * sun.z);
    assert.ok(centre > tail && tail > 0);
    assert.equal(sample(map, 3 + 2.4 * sun.x, -30 - 2.4 * sun.z), 0);
    assert.equal(sample(map, 3 + 2.4 * sun.x, -30 + 2.4 * sun.z), 0);
    assert.equal(sample(map, 0, -15), 0);
  }
});

test('overlapping stems do not compound the shade', () => {
  const root = new THREE.Group().add(tree());
  const single = contacts(root);
  root.add(tree());
  assert.deepEqual(contacts(root).data, single.data);
});

test('far LOD and out-of-range geometry leave the contact map empty', () => {
  const far = tree(), beyond = tree();
  far.name = 'Trees_far_04_1';
  beyond.position.z = -450;
  const map = contacts(new THREE.Group().add(far, beyond));
  assert.equal(map.data.some(Boolean), false);
});
