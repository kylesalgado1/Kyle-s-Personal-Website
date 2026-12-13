import test from 'node:test';
import assert from 'node:assert/strict';
import * as THREE from 'three';
import {
  gradeLinear, hueChroma, lerpParams, LIGHT, LightSlot, luminance, makeParams, makeTintUniforms,
  measureSkyAnchor, sameParams, SkyTint, swatchColors, writeTintUniforms,
} from '../web/sky_tint.js';
import { createEnvRealism } from '../web/env_real.js';

const anchor = measureSkyAnchor();

test('clear and cloudy daylight can each take any palette or custom color', () => {
  const clear = makeParams('clear', anchor);
  assert.equal(clear?.weather, 'clear');
  assert.equal(clear.clear, 1);
  assert.equal(clear.overcast, 0);
  const natural = gradeLinear(anchor.rgb, clear, 1, 30);
  assert.ok(natural[2] > 2 * natural[0]);
  for (const weather of ['cloudy', 'clear']) {
    const pick = color => makeParams({ weather, color }, anchor);
    assert.deepEqual(pick(null), makeParams(weather, anchor));
    const swatches = new Set();
    for (const color of ['original', 'lavender', 'twilight', 'golden', 'coral', 'peach', 'aurora', '#000000', '#ffffff', '#ed8736']) {
      const p = pick(color);
      assert.equal(p.dayColor, color);
      assert.equal(p.weather, weather);
      assert.equal(p.night, 0);
      assert.equal(p.sunset, 0);
      swatches.add(swatchColors(anchor, p).join());
    }
    assert.equal(swatches.size, 10);
    const warm = gradeLinear(anchor.rgb, pick('#df6019'));
    const cool = gradeLinear(anchor.rgb, pick('#2854ed'));
    assert.ok(warm[0] > warm[2] && cool[2] > cool[0]);
  }
  assert.equal(makeParams('#000', anchor).night, 1);
  assert.equal(makeParams({ weather: 'rain' }, anchor), null);
  assert.equal(makeParams({ weather: 'clear', color: 'invalid' }, anchor), null);
});

test('changing Day weather retains color and light through mid-transition reversals', () => {
  const uniforms = makeTintUniforms();
  const tint = new SkyTint({ anchor, applySky: p => writeTintUniforms(uniforms, p) });
  const gain = { value: new THREE.Vector3() };
  const slot = tint.addLight(new LightSlot({ gain, dayBalance: LIGHT.dayKyle }));
  tint.set('day', { instant: true });
  const neutral = gain.value.clone();
  const color = '#ee9370';
  tint.set({ weather: 'cloudy', color }, { instant: true });
  assert.notDeepEqual(gain.value, neutral);
  const original = gain.value.clone();
  for (const weather of ['clear', 'cloudy', 'clear']) {
    tint.set({ weather, color });
    for (let i = 0; i < 12; i++) {
      tint.update(1 / 60);
      assert.ok(Math.abs(uniforms.kmTintN.value.z - 1) < 1e-6);
      assert.equal(tint.current.night, 0);
      assert.equal(tint.current.dayColor, color);
      assert.ok(uniforms.kmDayTint.value.x > uniforms.kmDayTint.value.z);
    }
  }
  tint.settle();
  assert.equal(uniforms.kmDayTint.value.w, 0);
  tint.set({ weather: 'cloudy', color });
  tint.settle();
  assert.deepEqual(gain.value, original);
  assert.equal(uniforms.kmDayTint.value.w, 1);
  assert.equal(slot.stats.rebuilds, 0);
});

test('overcast daylight stays neutral from the horizon to directly overhead', () => {
  const day = makeParams('day', anchor);
  for (const elevation of [0, 4, 11, 22, 45, 90]) {
    const color = gradeLinear(anchor.rgb, day, 1, elevation);
    assert.ok(hueChroma(color).chroma < 0.012, `blue cast at ${elevation} degrees`);
  }
});

test('cloudy daylight has a bright horizon and is distinct from picking a neutral sky', () => {
  const day = makeParams('day', anchor);
  assert.equal(day?.id, 'day');
  assert.deepEqual(day, makeParams('cloudy', anchor));
  assert.equal(day.night, 0);
  assert.equal(day.overcast, 1);
  assert.ok(!sameParams(day, { ...day, overcast: 0 }));
  assert.equal(new Set(swatchColors(anchor, day)).size, 3);
  const [low, high] = [4, 22].map(h => gradeLinear(anchor.rgb, day, 1, h));
  assert.ok(luminance(low) > luminance(high));
  assert.ok(low[0] > 0.3 && high[2] > high[0]);
  assert.ok(Math.abs(luminance(gradeLinear(anchor.rgb, day, 0)) - luminance(anchor.rgb)) < 1e-6);
});

test('direct Day to Night fades either sky without showing the sunset between them', () => {
  const night = makeParams('night', anchor);
  const uniforms = makeTintUniforms();
  for (const weather of ['cloudy', 'clear']) {
    let last = Infinity;
    const day = makeParams(weather, anchor);
    for (let i = 0; i <= 40; i++) {
      const p = lerpParams(day, night, i / 40);
      writeTintUniforms(uniforms, p);
      const sky = uniforms.kmTintN.value;
      assert.equal(sky.x, i / 40);
      if (i < 40) {
        assert.ok(Math.abs(sky.z - 1) < 1e-6);
        assert.equal(uniforms.kmDayTint.value.w, weather === 'cloudy' ? 1 : 0);
      }
      const brightness = luminance(gradeLinear(anchor.rgb, p));
      assert.ok(brightness < last);
      last = brightness;
    }
  }
});

test('the portrait, terrain and cloud lighting settle together after a change of direction', () => {
  const mesh = new THREE.Mesh(new THREE.PlaneGeometry(), new THREE.MeshStandardMaterial({ name: 'Ground asphalt' }));
  const real = createEnvRealism(new THREE.Group().add(mesh));
  const portrait = { value: new THREE.Vector3() };
  const tint = new SkyTint({ anchor, applySky(p) {
    real.night.value = p.night;
    real.setLighting(0, 0.8, p.overcast, p.clear);
  } });
  const subject = tint.addLight(new LightSlot({ gain: portrait, dayBalance: LIGHT.dayKyle, nightBalance: LIGHT.nightKyle, sunsetStrength: 0 }));
  const scene = tint.addLight(new LightSlot({ gain: real.gain, dayBalance: LIGHT.dayScene, nightBalance: LIGHT.nightScene }));
  tint.set('golden', { instant: true });
  const sunset = real.gain.value.clone();
  tint.set('day');
  for (let i = 0; i < 15; i++) tint.update(1 / 60);
  assert.ok(tint.current.overcast > 0 && tint.current.overcast < 1);
  tint.set('night');
  for (let i = 0; i < 10; i++) tint.update(1 / 60);
  tint.set('cloudy');
  for (let i = 0; i < 240; i++) tint.update(1 / 60);
  assert.equal(tint.moving, false);
  assert.equal(real.overcast.value, 1);
  assert.equal(real.night.value, 0);
  assert.equal(real.sun.value, 0);
  assert.deepEqual(real.gain.value.toArray(), LIGHT.dayScene);
  assert.deepEqual(portrait.value.toArray(), LIGHT.dayKyle);
  assert.ok(portrait.value.z > portrait.value.x);
  tint.set({ weather: 'clear', color: 'golden' });
  tint.settle();
  assert.equal(real.clear.value, 1);
  assert.equal(real.overcast.value, 0);
  assert.equal(real.sun.value, 0); // no low evening sun when using the golden swatch
  assert.equal(real.night.value, 0);
  tint.set('golden');
  tint.settle();
  assert.equal(real.clear.value, 0);
  assert.equal(real.overcast.value, 0);
  assert.deepEqual(real.gain.value, sunset);
  assert.deepEqual(portrait.value.toArray(), [1, 1, 1]);
  assert.equal(subject.stats.rebuilds + scene.stats.rebuilds, 0);
});
