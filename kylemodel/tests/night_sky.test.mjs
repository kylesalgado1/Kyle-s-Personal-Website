import assert from 'node:assert/strict';
import test from 'node:test';
import * as THREE from 'three';
import { createAnimatedSky } from '../web/sky_anim.js';
import {
  gradeLinear, lerpParams, luminance, makeParams, makeTintUniforms, measureSkyAnchor,
  patchSkyMaterial, swatchColors, writeTintUniforms,
} from '../web/sky_tint.js';
import { MOON_DIRECTION } from '../web/sunset.js';

const anchor = measureSkyAnchor();
const black = makeParams('#000000', anchor);

test('black opens the same moonlit sky from the picker and URL, independent of the sunset texture', () => {
  for (const choice of ['#000', '000000', 'black', 'night']) {
    assert.deepEqual(makeParams(choice, anchor), black);
  }
  assert.equal(black.night, 1);
  const sky = [5, 11, 18, 90].map(degrees => gradeLinear(anchor.rgb, black, 1, degrees));
  for (const [r, g, b] of sky) assert.ok(0 < r && r < g && g < b && b < 0.06);
  for (let i = 1; i < sky.length; i++) assert.ok(luminance(sky[i]) < luminance(sky[i - 1]));
  assert.deepEqual(gradeLinear([1, 0.3, 0.1], black), sky[1]);
  assert.equal(new Set(swatchColors(anchor, black)).size, 3);
});

test('exposure falls continuously into night and leaves the daytime colour grade intact', () => {
  const golden = makeParams('golden', anchor);
  let previous = Infinity;
  for (let step = 0; step <= 100; step++) {
    const p = lerpParams(golden, black, step / 100);
    const value = luminance(gradeLinear(anchor.rgb, p));
    assert.ok(value < previous);
    assert.ok(Math.abs(luminance(gradeLinear(anchor.rgb, p, 0)) - luminance(anchor.rgb)) < 1e-6);
    previous = value;
  }
});

test('static and animated sky materials share the moon direction and update without recompiling', () => {
  for (const animated of [false, true]) {
    const dome = new THREE.Mesh(new THREE.SphereGeometry(), new THREE.MeshBasicMaterial());
    if (animated) createAnimatedSky(dome, null);
    const uniforms = makeTintUniforms();
    patchSkyMaterial(dome.material, uniforms);
    const shader = { ...THREE.ShaderLib.basic, uniforms: {} };
    dome.material.onBeforeCompile(shader);
    assert.equal(shader.uniforms.uSkyMoon.value, MOON_DIRECTION);
    assert.equal(shader.vertexShader.match(/varying vec3 vSkyW;/g)?.length, 1);
    assert.ok(shader.fragmentShader.includes('outgoingLight = kmSkyTint( outgoingLight )'));
    const version = dome.material.version;
    for (const colour of ['golden', 'night', 'original']) {
      const p = makeParams(colour, anchor);
      writeTintUniforms(uniforms, p);
      assert.equal(shader.uniforms.kmTintN.value.x, p.night);
      assert.equal(dome.material.version, version);
    }
  }
});
