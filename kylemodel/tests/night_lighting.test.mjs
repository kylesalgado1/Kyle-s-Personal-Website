import assert from 'node:assert/strict';
import test from 'node:test';
import * as THREE from 'three';
import { createEnvRealism } from '../web/env_real.js';
import { installPortraitLight } from '../web/portrait_light.js';
import { LIGHT, LightSlot, SkyTint, measureSkyAnchor, skyPaleness } from '../web/sky_tint.js';
import { daylight, MOON_DIRECTION } from '../web/sunset.js';

function surface(name, geometry = new THREE.PlaneGeometry()) {
  const material = new THREE.MeshStandardMaterial({ name });
  return new THREE.Mesh(geometry, material);
}

function compile(material) {
  const shader = { ...THREE.ShaderLib.standard, uniforms: {} };
  material.onBeforeCompile(shader);
  return shader;
}

test('the projection correction is confined to the portrait atlases and respects the hybrid cut', () => {
  const skin = surface('Skin'), shell = surface('Hair shell'), eye = surface('Eye');
  const root = new THREE.Group().add(skin, shell, eye);
  const uniforms = { night: { value: 0 }, portraitGain: { value: new THREE.Vector3(1, 1, 1) } };
  shell.material.onBeforeCompile = shader => {
    shader.fragmentShader = shader.fragmentShader.replace('#include <map_fragment>',
      '#include <map_fragment>\ndiffuseColor.a *= hybridKeep;');
  };
  installPortraitLight(root, { ...uniforms, photoAtlas: true });
  const head = compile(skin.material), hair = compile(shell.material), eyeShader = compile(eye.material);
  for (const shader of [head, hair, eyeShader]) {
    assert.equal(shader.uniforms.kmPortraitNight, uniforms.night);
    assert.equal(shader.uniforms.kmPortraitGain, uniforms.portraitGain);
  }
  for (const shader of [head, hair]) {
    assert.match(shader.fragmentShader, /penumbra/);
    assert.doesNotMatch(shader.fragmentShader, /texture2D\(\s*map,/);
  }
  assert.doesNotMatch(head.fragmentShader, /diffuseColor.a = max/);
  assert.match(hair.fragmentShader, /diffuseColor.a = max[\s\S]*hybridKeep[\s\S]*<alphatest_fragment>/);
  assert.doesNotMatch(eyeShader.fragmentShader, /penumbra/);
  const custom = surface('Skin');
  installPortraitLight(custom, { ...uniforms, photoAtlas: false });
  assert.doesNotMatch(compile(custom.material).fragmentShader, /penumbra/);
});

test('both light gains follow the sky in the same frame, even during a reversal, without probe renders', () => {
  const road = surface('Ground asphalt');
  const real = createEnvRealism(new THREE.Group().add(road));
  const portraitGain = { value: new THREE.Vector3(1, 1, 1) };
  const sky = new SkyTint({
    anchor: measureSkyAnchor(),
    applySky(p) {
      real.night.value = p.night;
      real.setLighting(skyPaleness(p), 0.8);
    },
  });
  const portrait = sky.addLight(new LightSlot({ gain: portraitGain, nightBalance: LIGHT.nightKyle, sunsetStrength: 0 }));
  const scenery = sky.addLight(new LightSlot({ gain: real.gain, nightBalance: LIGHT.nightScene, ref: LIGHT.refScene }));
  assert.equal(compile(road.material).uniforms.kmrSkyGain, real.gain);
  sky.set('golden', { instant: true });
  const initial = real.gain.value.clone();
  sky.set('black');
  for (let i = 0; i < 30; i++) {
    sky.update(1 / 60);
    const p = sky.current;
    assert.ok(p.night > 0 && p.night < 1);
    assert.equal(real.night.value, p.night);
    assert.equal(real.sun.value, daylight(p.night) * (1 - 0.75 * skyPaleness(p)));
    assert.deepEqual(real.gain.value.toArray(), scenery.stats.tint);
    assert.deepEqual(portraitGain.value.toArray(), portrait.stats.tint);
    assert.ok(portraitGain.value.x < 1 && portraitGain.value.z > portraitGain.value.x);
    if (i === 13) sky.set('golden');
  }
  sky.set('night');
  sky.settle();
  assert.equal(real.sun.value, 0);
  assert.deepEqual(real.gain.value.toArray(), LIGHT.nightScene);
  assert.deepEqual(portraitGain.value.toArray(), LIGHT.nightKyle);
  sky.set('golden');
  sky.settle();
  assert.deepEqual(real.gain.value, initial);
  assert.deepEqual(portraitGain.value.toArray(), [1, 1, 1]);
  assert.equal(portrait.stats.rebuilds + scenery.stats.rebuilds, 0);
});

test('the ridge shelters different slopes from the low sun and the moon', () => {
  const hill = surface('Hills far', new THREE.PlaneGeometry(700, 700, 42, 42).rotateX(-Math.PI / 2));
  const p = hill.geometry.attributes.position;
  for (let i = 0; i < p.count; i++) p.setY(i, 170 * Math.exp(-((p.getX(i) / 50) ** 2)));
  createEnvRealism(new THREE.Group().add(hill));
  const sky = hill.geometry.attributes.hillRelief;
  assert.ok(MOON_DIRECTION.x > 0 && MOON_DIRECTION.y > 0);
  let sunlit = 0, moonlit = 0;
  for (let i = 0; i < p.count; i++) {
    const sun = sky.getY(i), moon = sky.getZ(i);
    assert.ok(moon >= 0 && moon <= 1);
    if (p.getX(i) < 0 && sun > 0.8 && moon < 0.2) sunlit++;
    if (p.getX(i) > 0 && moon > 0.8 && sun < 0.2) moonlit++;
  }
  assert.ok(sunlit > 0 && moonlit > 0);
});
