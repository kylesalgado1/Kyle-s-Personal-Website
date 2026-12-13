import test from 'node:test';
import assert from 'node:assert/strict';
import { createSunsetPreference } from '../web/sky_color_ui.js';

function browser() {
  const saved = new Map();
  return { saved, localStorage: {
    getItem: key => saved.get(key) ?? null,
    setItem: (key, id) => saved.set(key, id),
    removeItem: key => saved.delete(key),
  } };
}

test('Sunset saves presets and custom colors locally, and reset clears the preference', () => {
  const host = browser();
  const sunset = createSunsetPreference(host);
  assert.equal(sunset.color, 'golden');
  for (const color of ['lavender', 'original', '#53b9cd']) {
    sunset.select(color);
    assert.equal(sunset.color, color);
    assert.equal(createSunsetPreference(host).color, color);
  }
  sunset.select('golden');
  assert.equal(host.saved.size, 0);
  assert.equal(createSunsetPreference(host).color, 'golden');
});

test('other modes and explicit links do not replace the saved Sunset color', () => {
  const host = browser();
  const sunset = createSunsetPreference(host);
  sunset.select('coral');
  for (const id of ['day', 'cloudy', 'clear', 'night', '#000000', 'unknown', null]) {
    sunset.select(id);
    assert.equal(sunset.color, 'coral');
  }
  sunset.select('peach', { save: false });
  assert.equal(sunset.color, 'peach');
  assert.equal(createSunsetPreference(host).color, 'coral');
  const [key] = host.saved.keys();
  for (const invalid of ['invalid', 'null', '{"color":"night"}', '{"color":"#000000"}', '{"color":"not-a-preset"}']) {
    host.saved.set(key, invalid);
    assert.equal(createSunsetPreference(host).color, 'golden');
  }
});

test('blocked storage leaves Sunset selection and reset available in this tab', () => {
  const sunset = createSunsetPreference({ get localStorage() { throw new Error('disabled'); } });
  sunset.select('#c181b6');
  assert.equal(sunset.color, '#c181b6');
  sunset.select('golden');
  assert.equal(sunset.color, 'golden');
});
