import * as THREE from 'three';

// Match the WNW afterglow in layout.py, low over the ridge. +X is right,
// +Y is up and the camera looks towards -Z in the exported landscape.
export const SUN = { az: -39, el: 10 };

export function lightDirection({ az, el }) {
  const a = THREE.MathUtils.degToRad(az), e = THREE.MathUtils.degToRad(el);
  return new THREE.Vector3(Math.sin(a) * Math.cos(e), Math.sin(e), -Math.cos(a) * Math.cos(e));
}

export const SUN_DIRECTION = lightDirection(SUN);
// Clear day's higher sun keeps the evening azimuth, so the same projected
// contacts still point away from it. It stays above the camera's arc.
export const CLEAR_DIRECTION = lightDirection({ az: SUN.az, el: 52 });
// The moon stays outside the camera's arc, above the right-hand ridge.
export const MOON_DIRECTION = lightDirection({ az: 49, el: 28 });

// Match the sky fade in linear light. A small fraction of the sky probe
// remains at night for diffuse fill and reflections on glass and metal.
export function daylight(night) {
  return (1 - night) ** 2;
}

// Feed the same direction into the standard material's diffuse and specular
// responses, including any roughness or normal maps. No extra shadow pass.
export const MOON_LIGHT = /* glsl */`
  IncidentLight moon;
  moon.direction = mat3(viewMatrix) * vec3(${MOON_DIRECTION.toArray().join(', ')});
  moon.color = moonIrradiance;
  moon.visible = true;
  RE_Direct(moon, geometryPosition, geometryNormal, geometryViewDir, geometryClearcoatNormal, material, reflectedLight);
`;
