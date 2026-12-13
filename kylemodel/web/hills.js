import * as THREE from 'three';
import { MOON_DIRECTION } from './sunset.js';
import { DAY_CLOUDS } from './sky_anim.js';

// Work on the indexed, camera-centred grid once. Its radial spacing at the
// crest is ~120 m, but adjacent spokes are only 13 m apart. Use area-weighted
// normals and a soft horizon, so no individual sliver can cast a black streak.
export function prepareHills(mesh, sun) {
  const { geometry, matrixWorld } = mesh;
  const { position } = geometry.attributes;
  if (!geometry.index || !position) return;
  const world = new THREE.Float32BufferAttribute(new Float32Array(position.count * 3), 3);
  // Displacement and the two static horizon tests share one attribute.
  const relief = new THREE.Float32BufferAttribute(new Float32Array(position.count * 3), 3);
  const p = new THREE.Vector3();
  const verticalScale = matrixWorld.elements[5]; // the export uses uniform, positive scale
  for (let i = 0; i < position.count; i++) {
    p.fromBufferAttribute(position, i).applyMatrix4(matrixWorld);
    // Broad, interleaved spurs only on the open slopes. Leave the lower
    // subdivision, both band joins and the planted tree line in place.
    const open = THREE.MathUtils.smoothstep(-p.z, 1820, 2160) * THREE.MathUtils.smoothstep(p.y, 75, 145);
    const fold = Math.sin(p.x / 108 + p.z / 235) + 0.47 * Math.sin(p.x / 51 - p.z / 148);
    // Bring the second range up behind the shoulders of the main ridge.
    // Fade to zero inside the edge of the macro texture and its mesh seam.
    const ridge = 137 + 82 * THREE.MathUtils.smoothstep(-p.x, 650, 1920)
      + 28 * Math.sin(p.x / 207) + 11 * Math.cos(p.x / 71) + 4 * fold;
    const back = THREE.MathUtils.smoothstep(-p.z, 3100, 3860)
      * (1 - THREE.MathUtils.smoothstep(-p.z, 3860, 4290))
      * (1 - THREE.MathUtils.smoothstep(Math.abs(p.x), 2490, 2890));
    const dy = open * (3.2 * fold + 0.85 * Math.sin(p.x / 23 + fold)) + ridge * back;
    world.setXYZ(i, p.x, p.y + dy, p.z);
    relief.setX(i, dy / verticalScale);
  }

  const surface = new THREE.BufferGeometry().setAttribute('position', world).setIndex(geometry.index);
  surface.computeVertexNormals();
  const normal = surface.attributes.normal;
  // One ring of smoothing reduces changes across a triangle diagonal without
  // ironing out the smaller folds. Work in floats, never the GLB's packed i8.
  const smooth = normal.clone();
  const add = (i, j) => {
    const a = smooth.array, b = normal.array;
    for (let k = 0; k < 3; k++) a[3 * i + k] += 0.18 * b[3 * j + k];
  };
  const index = geometry.index.array;
  for (let t = 0; t < index.length; t += 3) {
    const a = index[t], b = index[t + 1], c = index[t + 2];
    add(a, b); add(b, c); add(c, a);
  }
  const toLocal = new THREE.Matrix3().setFromMatrix4(matrixWorld).transpose();
  for (let i = 0; i < position.count; i++) {
    p.fromBufferAttribute(smooth, i);
    if (p.y < 0) p.negate();
    if (!p.lengthSq()) p.y = 1;
    p.applyMatrix3(toLocal).normalize();
    smooth.setXYZ(i, p.x, p.y, p.z);
  }
  horizon(world, relief, sun, 1);
  horizon(world, relief, MOON_DIRECTION, 2);
  geometry.setAttribute('hillNormal', smooth);
  geometry.setAttribute('hillRelief', relief);
}

// Bin the actual displaced heights perpendicular to the evening rays. Scan
// from the sun towards the valley, propagating the highest intervening crest.
// The bins cover the whole 5.6 km radius. This costs no per-frame shadow pass.
function horizon(world, relief, sun, channel) {
  const count = 256, cell = 48;
  const heights = new Float32Array(count * count).fill(-Infinity);
  const len = Math.hypot(sun.x, sun.z);
  const sx = sun.x / len, sz = sun.z / len, slope = sun.y / len;
  const bins = new Uint32Array(world.count);
  for (let i = 0; i < world.count; i++) {
    const x = world.getX(i), z = world.getZ(i), along = x * sx + z * sz;
    const u = Math.floor((x * sz - z * sx) / cell) + count / 2;
    const v = Math.floor(along / cell) + count / 2;
    const j = u + v * count;
    heights[j] = Math.max(heights[j], world.getY(i) - slope * along);
    bins[i] = j;
  }
  for (let j = heights.length - count - 1; j >= 0; j--) heights[j] = Math.max(heights[j], heights[j + count]);
  for (let i = 0; i < world.count; i++) {
    const y = world.getY(i) - slope * (world.getX(i) * sx + world.getZ(i) * sz);
    let visible = 0;
    for (let k = -2; k <= 2; k++) {
      // A wide luminous sky above the ridge softens the geometric terminator.
      const obstruction = (heights[bins[i] + count + k] ?? -Infinity) - y;
      visible += (3 - Math.abs(k)) * (1 - THREE.MathUtils.smoothstep(obstruction, -8, 33));
    }
    relief.setComponent(i, channel, visible / 9);
  }
}

export function patchHills(shader, clouds) {
  if (clouds) {
    Object.assign(shader.uniforms, clouds);
    shader.fragmentShader = '#define KM_CLOUD_SHADOWS\n' + DAY_CLOUDS + shader.fragmentShader;
  }
  shader.vertexShader = `
    attribute vec3 hillNormal;
    attribute vec3 hillRelief;
    uniform float kmrOn;
    varying vec2 hillSky;
  ` + shader.vertexShader
    .replace('#include <beginnormal_vertex>', '#include <beginnormal_vertex>\nobjectNormal = mix(objectNormal, hillNormal, kmrOn);')
    .replace('#include <begin_vertex>', '#include <begin_vertex>\ntransformed.y += hillRelief.x * kmrOn; hillSky = hillRelief.yz;');
  shader.fragmentShader = 'varying vec2 hillSky;\n' + shader.fragmentShader
    .replace('#include <roughnessmap_fragment>', /* glsl */`
    #include <roughnessmap_fragment>
    #ifdef USE_MAP
    if ( kmrOn > 0.5 ) {
      // The original texture contains both vegetation and a high-contrast
      // light bake. Keep fine drainage and oak detail, rebuild the broad
      // colour from grass, earth and scrub instead of re-lighting shadows.
      vec3 tex = sampledDiffuseColor.rgb;
      float l = kmrLum( tex );
      float mean = kmrLum( texture2D( map, vMapUv, 2.8 ).rgb );
      float grain = clamp( ( l - mean ) / ( mean + 0.035 ), -0.55, 0.52 );
      vec2 p = kmrWorld.xz;
      float grass = kmrFbm( mat2( 0.86, 0.51, -0.51, 0.86 ) * p / vec2( 125.0, 215.0 ) );
      float streak = kmrNoise( p * vec2( 0.075, 0.026 ) + grass * 4.0 );
      float seed = kmrNoise( p * 0.27 ) * kmrVis( 4.0, length( kmrWorld - cameraPosition ) );
      float earth = smoothstep( 0.1, 0.8, grass - 0.23 * streak );
      float scrub = ( 1.0 - smoothstep( 0.017, 0.038, l ) ) * smoothstep( -0.65, 0.38, streak + 0.35 * seed );
      vec3 pasture = mix( vec3( 0.28, 0.183, 0.087 ), vec3( 0.19, 0.128, 0.074 ), earth );
      pasture = mix( pasture, vec3( 0.082, 0.081, 0.041 ), 0.72 * scrub );
      pasture *= 1.0 + 0.24 * grain + 0.095 * streak + 0.085 * seed;
      // Preserve the irrigated lots below the woodland. Bound the contribution
      // of painted shade and retain the sky picker's existing pale-sky lift.
      float open = smoothstep( 1200.0, 2020.0, -kmrWorld.z );
      vec3 albedo = mix( diffuseColor.rgb, pasture, 0.92 + 0.08 * kmrLift.x );
      diffuseColor.rgb = mix( diffuseColor.rgb, albedo, open );
      roughnessFactor = mix( roughnessFactor, 0.88 + 0.08 * earth + 0.035 * streak, open );
    }
    #endif
    `)
    .replace('#include <opaque_fragment>', /* glsl */`
    if ( kmrOn > 0.5 ) {
      vec3 n = transformNormalByInverseViewMatrix( normal, viewMatrix );
      float facing = dot( n, kmrKey );
      float open = smoothstep( 1200.0, 2020.0, -kmrWorld.z );
      float crest = smoothstep( 85.0, 240.0, kmrWorld.y );
      float wrap = smoothstep( -0.14, 0.29, facing );
      float exposure = mix( 0.20, 1.0, hillSky.x ) * wrap;
      // Cool diffuse sky in the folds, transmitted gold at exposed crests.
      vec3 bounce = mix( vec3( 0.68, 0.78, 1.05 ) + 0.15 * hillSky.x, vec3( 0.62, 0.84, 1.13 ), kmrNight );
      // In daytime, use the horizons on both sides of each fold as a soft
      // measure of visible sky. Clear sun already lights each slope directly.
      float openSky = 0.5 * (hillSky.x + hillSky.y);
      bounce = mix(bounce, vec3(0.78 + 0.14 * openSky + 0.12 * crest), kmrDay);
      #ifdef KM_CLOUD_SHADOWS
        if (kmrOvercast > 0.0 && open > 0.0) {
          // The hills use the broad cloud shapes a kilometre above the valley.
          // Keep their daylight response independent of the sky's colour.
          vec3 bank = kmrWorld + (1050.0 - kmrWorld.y) * skyDayLight;
          float cover = smoothstep(-0.65, 1.2, skyDayBanks(normalize(bank), 3).x + 0.48);
          vec3 light = mix(vec3(1.34, 1.26, 1.14), vec3(0.76, 0.82, 0.92), cover);
          bounce *= mix(vec3(1.0), light, kmrOvercast);
        }
      #endif
      vec3 direct = vec3( 1.48, 0.98, 0.42 ) * kmrSun * exposure * ( 0.85 + 0.54 * crest );
      outgoingLight *= mix( vec3( 1.0 ), bounce + direct, open );
    }
    #include <opaque_fragment>
    `);
}
