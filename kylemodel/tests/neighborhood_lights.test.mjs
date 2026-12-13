import assert from 'node:assert/strict';
import test from 'node:test';
import * as THREE from 'three';
import { createEnvRealism } from '../web/env_real.js';

function mesh(name, geometry) {
  const material = new THREE.MeshStandardMaterial();
  material.name = name;
  return new THREE.Mesh(geometry, material);
}

function shaderFor(mesh) {
  const shader = { ...THREE.ShaderLib.standard, uniforms: {} };
  mesh.material.onBeforeCompile(shader);
  return shader;
}

test('lens, road and grass share transformed lamp positions and daylight disables scattering', () => {
  const root = new THREE.Group();
  root.position.set(3, 0, -4);
  const lamp = mesh('Prop metal', new THREE.PlaneGeometry(0.25, 0.1).rotateX(Math.PI / 2));
  lamp.scale.setScalar(2);
  lamp.position.set(8, 5, -40);
  const cap = mesh('Prop metal', new THREE.PlaneGeometry(0.5, 0.2).rotateX(-Math.PI / 2));
  const road = mesh('Ground asphalt', new THREE.PlaneGeometry());
  const grass = mesh('Ground dry grass', new THREE.PlaneGeometry());
  root.add(lamp, cap, road, grass);
  const night = { value: 0 };
  const scene = createEnvRealism(root, { night });
  const glow = root.getObjectByName('Streetlight scattering');
  assert.ok(glow && glow.material.depthTest && !glow.material.depthWrite);
  assert.equal(glow.material.visible, false);
  assert.equal(glow.material.uniforms.kmrNight, night);
  const expected = new THREE.Vector3(11, 5, -44);
  for (const surface of [road, grass, lamp]) {
    const { uniforms } = shaderFor(surface);
    assert.equal(uniforms.kmrNight, night);
    assert.deepEqual(uniforms.kmrLamps.value, [expected]);
    const { x, y } = uniforms.kmrLampBand.value;
    assert.ok(x < expected.z && y > expected.z && y < 0);
  }
  const center = new THREE.Vector3().fromBufferAttribute(glow.geometry.attributes.position, 0);
  assert.ok(glow.localToWorld(center).distanceTo(expected) < 0.04);
  for (const value of [0.1, 1, 0.5, 0]) {
    night.value = value;
    scene.setLighting(0, 0);
    assert.equal(glow.material.visible, value > 0);
  }
  scene.set(false);
  assert.equal(glow.visible, false);
});

// A batch of windows with separately indexed upper and lower panes.
// UVs store local metres (the V axis flips during export).
function row(reversed) {
  const positions = [], uvs = [], indices = [];
  for (let i = 0; i < 40; i++) {
    for (const bottom of [0.75, 1.35]) {
      const start = positions.length / 3;
      for (const [u, h] of [[0, 0], [1, 0], [1, 0.6], [0, 0.6]]) {
        positions.push(3 * i + u, bottom + h, -145);
        uvs.push(u, 1 - bottom - h);
      }
      for (const j of [0, 1, 2, 0, 2, 3]) indices.push(j + start);
    }
  }
  const g = new THREE.BufferGeometry().setIndex(reversed ? indices.reverse() : indices);
  g.setAttribute('position', new THREE.Float32BufferAttribute(positions, 3));
  g.setAttribute('uv', new THREE.Float32BufferAttribute(uvs, 2));
  g.computeVertexNormals();
  return mesh('House window glass', g);
}

test('room selection is stable across triangle order and both panes receive one light', () => {
  const a = row(false), b = row(true);
  const dark = row(false);
  dark.position.y = -0.6;
  const solar = row(false);
  solar.rotation.x = Math.PI / 3;
  const porch = mesh('House window lit', new THREE.PlaneGeometry(0.17, 0.3));
  createEnvRealism(new THREE.Group().add(a, b, solar, porch, dark));
  const rooms = a.geometry.attributes.kmrRoom;
  assert.deepEqual(rooms.array, b.geometry.attributes.kmrRoom.array);
  const brightness = new Set();
  for (let i = 0; i < rooms.count; i += 8) {
    brightness.add(rooms.getX(i));
    for (let j = i; j < i + 8; j++) {
      assert.equal(rooms.getX(j), rooms.getX(i));
      assert.equal(rooms.getY(j), rooms.getY(i));
    }
  }
  assert.ok(brightness.has(0) && brightness.size > 3);
  assert.ok(!dark.geometry.attributes.kmrRoom.array.some(Boolean));
  assert.ok(!solar.geometry.attributes.kmrRoom.array.some(Boolean));
  assert.ok(porch.geometry.attributes.kmrRoom.getX(0) > 0);
});
