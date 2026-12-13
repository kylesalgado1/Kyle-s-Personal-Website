// Environment realism (2026-12-04): runtime patches of the sunset environment's SCENERY materials (never the sky dome, the
// sky inset or the character), so the scene reads more like the reference photo. Nothing in the GLB or under
// sunset-environment/ changes; the materials are matched by name and patched in place (onBeforeCompile, chained after any
// earlier patch, programs keyed apart per group).
//
// Every group has the same parameter set (G below; neutral values = the original look), all uniforms, so tuning never
// recompiles:
//  albedo:  gain, sat, contrast (about pivot, log space), soft (mix toward a blurrier mip of the base map: less 1-2 px
//           shimmer), lines (lift thin dark lines of the base map toward its blurred value: painted cracks), macro / micro
//           (world-space value + hue breakup at metres / centimetres), speck (dark chip shadows), stripe (courses / boards
//           along world height or x), cracks (ridged dark lines), tracks (darker bands along the road's lanes)
//  lit:     shape (brighter up-facing / key-facing, from the shading normal), tint (sky-light colour on walls: vertical
//           faces), refl (a sky reflection by Fresnel: windows), lit (gain + saturation of the shaded colour)
//
//   const real = createEnvRealism(env.gltf.scene, { params });   // patches
//   real.P (live parameters) ... real.sync(); real.set(false) shows the original (the shaders skip every term)
// main.js: on in the live view; ?noreal off; never under ?capture unless ?real (the calibration stills stay bit for bit).
import * as THREE from 'three';
import { SUN, lightDirection, MOON_LIGHT, CLEAR_DIRECTION } from './sunset.js';
import { prepareHills, patchHills } from './hills.js';
import { createNeighborhood } from './neighborhood.js';
import { plantGrass } from './grass.js';

/** Material name -> group. */
export const MATERIAL_GROUPS = {
  'Ground dirt': 'ground', 'Ground dry grass': 'ground', 'Ground cover': 'cover', 'Ground rock': 'rock',
  'Ground asphalt': 'road', 'Ground concrete': 'curb', 'Road paint': 'paint',
  'Hills far': 'hills', 'Wild oats': 'straw',
  'House stucco': 'walls', 'House siding': 'walls', 'House concrete': 'walls', 'House trim': 'trim',
  'House roof tile': 'tile', 'House roof shingle': 'shingle',
  'House window glass': 'glass', 'House window lit': 'lit', 'House door': 'props', 'House garage door': 'props', 'House metal': 'props',
  'Foliage': 'foliage', 'Bark': 'bark',
  'Prop metal': 'metal', 'Prop wood': 'fence',
};

export const G = (o = {}) => ({
  gain: [1, 1, 1], sat: 1, contrast: 1, pivot: 0.18,
  soft: [0, 1.5, 0, 0],      // x: share of the blurred base map, y: its mip bias, z: fade-in distance (m, 0 = everywhere)
  lines: [0, 2.5, 0, 0],     // x: how much of a texel's darkness below its blurred value (mip bias y) is lifted
  macro: [0, 30, 0, 0],      // x: amplitude (log brightness), y: wavelength (m), z: hue amplitude (warm/cool), w: fade distance (m, 0 = all)
  micro: [0, 0.25, 0, 0],    // x: amplitude (log), y: wavelength (m), z: fade distance (m)
  speck: [0, 0.08, 0.7, 0],  // x: darkening, y: size (m), z: threshold (0-1, higher = sparser), w: fade distance (m)
  stripe: [0, 0.1, 0, 0],    // x: darkening of the line, y: period (m), z: axis (0 world height, 1 world x), w: line width share
  cracks: [0, 0.6, 0.04, 0], // x: darkening, y: scale (m), z: width, w: fade distance (m)
  tracks: [0, 0, 1.8, 0.8],  // x: darkening, y: road centre line (world z, m), z: lane centre offset (m), w: wheel path offset (m)
  cavity: [0, 0.08, 0.45, 0], // x: depth of the darkening of dark texels (gaps between straw / chips), y-z: luminance ramp, w: fade (m)
  occl: [0, 0, 0, 0],        // x: extra power of the baked vertex-colour AO (its luminance): deeper crown interiors, eaves
  crown: [1, 1, 0, 0],       // lit, by the world normal's height: x gain facing down, y facing up, z warm share on the lit side
  base: [0, 0, 0.1, 0],      // x: darkening below world height y + z (gutter grime), fading over z
  ravine: [0, 0.02, 0.08, 0.3], // speck gate from the base map's darkness: x weight, y-z linear luminance ramp (dark -> light), w floor
  far: [0, 0, 1, 1],         // x-y: distance ramp (m), z: saturation at the far end, w: gain at the far end (far roofs muted)
  shape: [0, 0, 0, 0],       // x: up-facing (log gain per unit world normal y), y: toward the key, z: key wrap, w: warm direct light
  tint: [1, 1, 1, 0],        // rgb: sky-light tint on vertical faces, w: strength
  refl: [0, 0, 0, 0],        // rgb: gain on the mirrored sky (the environment map, so it follows ?skytint), w: strength (x Fresnel)
  lit: [1, 1, 1, 1],         // rgb: gain of the shaded colour, w: its saturation
  lift: [0, 5, 0.14, 0],     // painted shadows lifted (2026-12-12): x amount (0-1) of the way from the base map's broad shade
                             // (its mip at bias y: whole slopes, not scrub dots) up to z (linear luminance); the texel keeps its
                             // detail (one gain per area). main.js drives the hills' x from the sky: a pale / white sky
  ...o,
});

/** Neutral parameters: the original look (apart from the patch's own floating-point noise). */
export function neutralParams() {
  return {
    key: { ...SUN },  // the key direction for `shape`: azimuth from the camera's view (deg, + right), elevation (deg)
    ground: G(), cover: G(), rock: G(), road: G(), curb: G(), paint: G(), hills: G(), straw: G(),
    walls: G(), trim: G(), tile: G(), shingle: G(), glass: G(), lit: G(), props: G(), foliage: G(), bark: G(), fence: G(),
    shrubs: G(), shrubBark: G(), metal: G(),
  };
}

// Material responses under the live sky probe and low evening key.
const LOOK = {
  // Dry annual grasses over compacted soil. Texture detail fades before it aliases.
  ground: { sat: 0.84, gain: [0.97, 1.01, 1.06], macro: [0.33, 3.7, 0.11, 120], micro: [0.12, 0.09, 25, 0], cavity: [0.25, 0.1, 0.5, 60], shape: [0, 0, 0, 0.28] },
  cover: { sat: 0.98, macro: [0.21, 5, 0.08, 200], cavity: [0.2, 0.08, 0.4, 60], shape: [0, 0, 0, 0.36] },
  // Cool aggregate, worn wheel paths and gutters. The road ribbon curves along X.
  road: { gain: [0.85, 0.95, 1.08], sat: 0.78, macro: [0.14, 7, 0, 300], micro: [0.15, 0.16, 90, 0], cracks: [0.33, 0.75, 0.045, 78], tracks: [0.14, 38, 1.8, 0.8], refl: [0.30, 0.46, 0.64, 0.035], pbr: { roughness: 0.83 } },
  curb: { gain: [0.94, 0.96, 1.02], macro: [0.18, 3, 0, 150], base: [0.32, -2.0, 0.12, 0], micro: [0.12, 0.12, 85, 0], shape: [0, 0, 0, 0.48], pbr: { roughness: 0.91 } },
  paint: { gain: [0.85, 0.84, 0.82], sat: 0.8, macro: [0.3, 1.5, 0, 100] },
  hills: { sat: 0.9 },
  straw: { shape: [0, 0, 0, 0.45], sat: 0.85 },
  walls: { gain: [1.05, 1.08, 1.1], tint: [0.87, 0.98, 1.1, 1], shape: [0, 0.14, 1, 0.52], macro: [0.13, 25, 0.07, 0], occl: [0.2, 0, 0, 0] },
  trim: { tint: [0.92, 0.98, 1.04, 1], occl: [0.25, 0, 0, 0], shape: [0, 0, 0, 0.45] },
  tile: { sat: 1.02, gain: [1.0, 0.98, 0.96], stripe: [0.23, 0.12, 0, 0.25], macro: [0.23, 18, 0.075, 0], occl: [0.28, 0, 0, 0], far: [250, 900, 0.53, 0.95], shape: [0, 0.16, 0.5, 0.54], pbr: { roughness: 0.79 } },
  shingle: { stripe: [0.19, 0.09, 0, 0.3], macro: [0.18, 17, 0.04, 0], occl: [0.32, 0, 0, 0], shape: [0, 0.19, 0.4, 0.55], pbr: { roughness: 0.88 } },
  glass: { refl: [0.7, 0.86, 1.05, 1.55], lit: [0.95, 1.0, 1.12, 0.86], pbr: { roughness: 0.14 } },
  foliage: { occl: [0.18, 0, 0, 0], crown: [0.93, 1.28, 0.32, 0], sat: 0.96, gain: [1.04, 1.1, 1.04], macro: [0.2, 3.5, 0.08, 0], shape: [0, 0.18, 0.5, 0.66] },
  bark: { gain: [1.0, 0.97, 0.9], shape: [0, 0, 0, 0.38] },
  // The lot's shrubs share the trees' atlas.
  shrubs: { sat: 1.0, gain: [0.95, 0.98, 0.88], crown: [0.85, 1.14, 0.28, 0], shape: [0, 0, 0, 0.62], pbr: { alphaTest: 0.45 } },
  // fence boards that vary; a dark metal street light with a sheen
  fence: { stripe: [0.06, 0.14, 1, 0.12], macro: [0.15, 4, 0, 0], occl: [0.5, 0, 0, 0] },
  metal: { gain: [0.6, 0.6, 0.62], pbr: { metalness: 0.7, roughness: 0.35 } },
};

/** The shipped parameters (a fresh copy). */
export function defaultParams() {
  const p = neutralParams();
  for (const [g, v] of Object.entries(LOOK)) p[g] = G(JSON.parse(JSON.stringify(v)));
  return p;
}

const VEC = ['soft', 'lines', 'macro', 'micro', 'speck', 'stripe', 'cracks', 'tracks', 'cavity', 'occl', 'crown', 'base', 'ravine', 'far', 'shape', 'tint', 'refl', 'lit', 'lift'];
const uname = (k) => 'kmr' + k[0].toUpperCase() + k.slice(1);

const PARS = /* glsl */`
#define KM_NIGHT_SCENE
uniform float kmrNight, kmrOvercast, kmrClear;
uniform vec3 kmrSkyGain;
uniform vec3 kmrGain; uniform vec4 kmrGrade; uniform float kmrOn; uniform vec3 kmrKey; uniform float kmrSun;
${VEC.map((k) => `uniform vec4 ${uname(k)};`).join(' ')}
varying vec3 kmrWorld;
float kmrHash( vec2 p ) { vec3 q = fract( vec3( p.xyx ) * 0.1031 ); q += dot( q, q.yzx + 33.33 ); return fract( ( q.x + q.y ) * q.z ); }
float kmrNoise( vec2 p ) {
  vec2 i = floor( p ), f = fract( p ); vec2 u = f * f * ( 3.0 - 2.0 * f );
  return mix( mix( kmrHash( i ), kmrHash( i + vec2( 1, 0 ) ), u.x ), mix( kmrHash( i + vec2( 0, 1 ) ), kmrHash( i + vec2( 1, 1 ) ), u.x ), u.y ) * 2.0 - 1.0;
}
float kmrFbm( vec2 p ) { return 0.6 * kmrNoise( p ) + 0.3 * kmrNoise( p * 2.13 + 17.1 ) + 0.1 * kmrNoise( p * 4.37 - 5.3 ); }
float kmrLum( vec3 c ) { return dot( c, vec3( 0.2126, 0.7152, 0.0722 ) ); }
vec3 kmrSat( vec3 c, float s ) { float l = kmrLum( c ); return max( mix( vec3( l ), c, s ), 0.0 ); }
// a pattern's visibility given its feature size in world metres and its distance: fades out before it aliases
float kmrVis( float size, float dist ) { return 1.0 - smoothstep( 1.0, 3.0, fwidth( dist ) / max( size, 1e-4 ) ); }
`;

const ALBEDO = /* glsl */`
if ( kmrOn > 0.5 ) {
  float dist = length( kmrWorld - cameraPosition );
  vec3 c = diffuseColor.rgb;
#ifdef USE_MAP
  if ( kmrSoft.x > 0.0 || kmrLines.x > 0.0 ) {
    vec3 t0 = max( sampledDiffuseColor.rgb, vec3( 1e-3 ) );
    vec3 t = t0;
    if ( kmrLines.x > 0.0 ) {
      vec3 tb = texture2D( map, vMapUv, kmrLines.y ).rgb;
      t = mix( t, max( t, tb ), kmrLines.x );
    }
    if ( kmrSoft.x > 0.0 ) {
      float f = kmrSoft.z > 0.0 ? smoothstep( 0.0, kmrSoft.z, dist ) : 1.0;
      t = mix( t, texture2D( map, vMapUv, kmrSoft.y ).rgb, kmrSoft.x * f );
    }
    c *= t / t0;
  }
#endif
#ifdef USE_MAP
  if ( kmrLift.x > 0.0 ) {
    float lb = max( kmrLum( texture2D( map, vMapUv, kmrLift.y ).rgb ), 1e-3 );
    c *= ( lb + kmrLift.x * max( kmrLift.z - lb, 0.0 ) ) / lb;
  }
  if ( kmrCavity.x > 0.0 ) {
    float fade = kmrCavity.w > 0.0 ? 1.0 - smoothstep( 0.4 * kmrCavity.w, kmrCavity.w, dist ) : 1.0;
    float tl = kmrLum( sampledDiffuseColor.rgb );
    c *= mix( 1.0 - kmrCavity.x * fade, 1.0, smoothstep( kmrCavity.y, kmrCavity.z, tl ) );
  }
#endif
#if defined( USE_COLOR ) || defined( USE_COLOR_ALPHA )
  if ( kmrOccl.x > 0.0 ) c *= pow( clamp( kmrLum( vColor.rgb ), 0.02, 1.0 ), kmrOccl.x );
#endif
  if ( kmrBase.x > 0.0 ) c *= 1.0 - kmrBase.x * ( 1.0 - smoothstep( kmrBase.y, kmrBase.y + kmrBase.z, kmrWorld.y ) );
  c *= kmrGain;
  c = kmrSat( c, kmrGrade.x );
  float l = max( kmrLum( c ), 1e-4 );
  c *= pow( l / kmrGrade.z, kmrGrade.y - 1.0 );
  if ( kmrMacro.x > 0.0 ) {
    float fade = kmrMacro.w > 0.0 ? 1.0 - smoothstep( 0.5 * kmrMacro.w, kmrMacro.w, dist ) : 1.0;
    vec2 p = kmrWorld.xz / kmrMacro.y;
    c *= exp( kmrMacro.x * fade * kmrFbm( p ) );
    c *= 1.0 + kmrMacro.z * fade * kmrFbm( p * 0.73 + 41.0 ) * vec3( 1.0, 0.0, -1.0 );
  }
  if ( kmrMicro.x > 0.0 ) {
    float fade = ( 1.0 - smoothstep( 0.4 * kmrMicro.z, kmrMicro.z, dist ) ) * kmrVis( kmrMicro.y * 0.3, dist );
    vec2 p = kmrWorld.xz / kmrMicro.y;
    float n = 0.55 * kmrNoise( p ) + 0.3 * kmrNoise( p * 2.71 + 3.3 ) + 0.15 * kmrNoise( p * 6.1 - 9.7 );
    c *= exp( kmrMicro.x * fade * n );
  }
  if ( kmrSpeck.x > 0.0 ) {
    float fade = ( kmrSpeck.w > 0.0 ? 1.0 - smoothstep( 0.4 * kmrSpeck.w, kmrSpeck.w, dist ) : 1.0 ) * kmrVis( kmrSpeck.y, dist );
    float n = 0.5 + 0.5 * ( 0.7 * kmrNoise( kmrWorld.xz / kmrSpeck.y ) + 0.3 * kmrNoise( kmrWorld.xz / kmrSpeck.y * 2.3 + 7.0 ) );
    float s = smoothstep( kmrSpeck.z, kmrSpeck.z + 0.12, n );
#ifdef USE_MAP
    if ( kmrRavine.x > 0.0 ) s *= mix( 1.0, max( kmrRavine.w, 1.0 - smoothstep( kmrRavine.y, kmrRavine.z, kmrLum( sampledDiffuseColor.rgb ) ) ), kmrRavine.x );
#endif
    c *= 1.0 - kmrSpeck.x * fade * s;
  }
  if ( kmrStripe.x > 0.0 ) {
    float u = ( kmrStripe.z > 0.5 ? kmrWorld.x : kmrWorld.y ) / kmrStripe.y;
    float fw = max( fwidth( u ), 1e-5 );
    float vis = 1.0 - smoothstep( 0.25, 0.6, fw );                  // fade before the lines alias
    float d = abs( fract( u ) - 0.5 ) * 2.0;                        // 0 mid-period, 1 at the line
    float line = smoothstep( 1.0 - kmrStripe.w - fw, 1.0 - kmrStripe.w + fw, d );
    float jit = kmrHash( vec2( floor( u ), floor( ( kmrStripe.z > 0.5 ? kmrWorld.z : kmrWorld.x ) * 2.0 ) ) ) - 0.5;
    c *= ( 1.0 - kmrStripe.x * line * vis ) * ( 1.0 + 0.5 * kmrStripe.x * jit * vis );
  }
  if ( kmrCracks.x > 0.0 ) {
    float fade = ( kmrCracks.w > 0.0 ? 1.0 - smoothstep( 0.4 * kmrCracks.w, kmrCracks.w, dist ) : 1.0 ) * kmrVis( kmrCracks.z * kmrCracks.y * 3.0, dist );
    vec2 p = kmrWorld.xz / kmrCracks.y;
    float r = abs( kmrNoise( p + 0.3 * vec2( kmrNoise( p * 0.5 + 3.1 ), kmrNoise( p * 0.5 - 7.7 ) ) ) );
    float gate = smoothstep( 0.1, 0.4, kmrNoise( p * 0.21 + 11.0 ) );   // cracks only in patches
    c *= 1.0 - kmrCracks.x * fade * gate * ( 1.0 - smoothstep( 0.0, kmrCracks.z, r ) );
  }
  if ( kmrTracks.x > 0.0 ) {
    // Follow the curve in terrain.py road_center_y, with world Z reversed.
    float curve = 3.0 * sin( kmrWorld.x / 140.0 ) + 0.9 * sin( kmrWorld.x / 47.0 + 1.3 ) + 0.02 * kmrWorld.x;
    float d = abs( abs( abs( -kmrWorld.z - kmrTracks.y - curve ) - kmrTracks.z ) - kmrTracks.w );
    float band = 1.0 - smoothstep( 0.12, 0.42, d );
    float wear = 0.6 + 0.4 * kmrNoise( kmrWorld.xz * vec2( 0.08, 0.5 ) );
    c *= 1.0 - kmrTracks.x * band * wear;
  }
  if ( kmrFar.y > kmrFar.x ) {
    float f = smoothstep( kmrFar.x, kmrFar.y, dist );
    c = kmrSat( c, mix( 1.0, kmrFar.z, f ) ) * mix( 1.0, kmrFar.w, f );
  }
  diffuseColor.rgb = c;
}
`;

// Adjust incoming light before Three evaluates occlusion. A thick cloud
// deck lights the sky hemisphere evenly. Clear weather trades some diffuse
// light for direct sunlight, with cooler skylight in the shade.
function skyLight(group) {
  const visibility = group === 'hills' ? 'mix(0.08, 1.0, hillSky.y)' : '1.0';
  return /* glsl */`
  float kmrDay = min(1.0, kmrOvercast + kmrClear);
  float kmrDusk = max(0.0, 1.0 - kmrNight - kmrDay);
  if (kmrOn > 0.5) totalEmissiveRadiance *= kmrDusk;
  #ifdef USE_ENVMAP
    if (kmrDay > 0.0 && kmrOn > 0.5) {
      float skyView = 0.5 + 0.5 * transformNormalByInverseViewMatrix(geometryNormal, viewMatrix).y;
      vec3 dome = mix(vec3(0.57), vec3(0.31, 0.39, 0.50), kmrClear / kmrDay);
      vec3 diffuseSky = mix(vec3(0.11, 0.09, 0.07), dome, skyView);
      iblIrradiance = mix(iblIrradiance, PI * envMapIntensity * diffuseSky, 0.82 * kmrDay);
      radiance = kmrSat(radiance, 1.0 - 0.85 * kmrDay);
    }
  #endif
  iblIrradiance *= kmrSkyGain;
  radiance *= kmrSkyGain;
  if (kmrClear > 0.0 && kmrOn > 0.5) {
    IncidentLight highSun;
    highSun.direction = mat3(viewMatrix) * vec3(${CLEAR_DIRECTION.toArray().join(', ')});
    // Clear already supplies one factor of daylight. Match the sky's
    // squared fade to night so the ground never stays brighter than the sky.
    highSun.color = vec3(2.48, 2.33, 2.12) * kmrClear * (1.0 - kmrNight);
    highSun.visible = true;
    RE_Direct(highSun, geometryPosition, geometryNormal, geometryViewDir, geometryClearcoatNormal, material, reflectedLight);
  }
  if (kmrNight > 0.0 && kmrOn > 0.5) {
    vec3 moonIrradiance = vec3(0.108, 0.174, 0.295) * kmrNight * ${visibility};
    ${MOON_LIGHT}
  }`;
}

const LIT = /* glsl */`
if ( kmrOn > 0.5 ) {
  vec3 nW = normalize( ( vec4( normal, 0.0 ) * viewMatrix ).xyz );     // world normal (the shading normal, maps included)
  if ( kmrShape.x != 0.0 || kmrShape.y != 0.0 ) {
    float k = clamp( ( dot( nW, kmrKey ) + kmrShape.z ) / ( 1.0 + kmrShape.z ), 0.0, 1.0 );
    outgoingLight *= exp( kmrShape.x * nW.y + kmrShape.y * ( k - 0.5 ) * kmrDusk );
  }
  if ( kmrCrown.x != 1.0 || kmrCrown.y != 1.0 || kmrCrown.z > 0.0 ) {
    float up = smoothstep( -0.35, 0.85, nW.y );
    outgoingLight *= mix( kmrCrown.x, kmrCrown.y, up );
    outgoingLight = mix( outgoingLight, outgoingLight * vec3( 1.10, 1.04, 0.80 ), kmrCrown.z * up * kmrDusk );
  }
  // A broad lobe from the same low sun as the terrain. Retain the sky
  // probe's indirect light on the opposite side and under the eaves.
  if ( kmrShape.w > 0.0 ) {
    float sun = max( 0.0, dot( nW, kmrKey ) );
    outgoingLight *= 1.0 + vec3( 1.22, 0.74, 0.36 ) * kmrSun * kmrShape.w * sun;
  }
  if ( kmrTint.w > 0.0 ) outgoingLight *= mix( vec3( 1.0 ), kmrTint.rgb, kmrTint.w * ( 1.0 - abs( nW.y ) ) );
  if ( kmrRefl.w > 0.0 ) {
    float nv = saturate( abs( dot( normalize( vViewPosition ), normal ) ) );
    float fres = 0.04 + 0.96 * pow( 1.0 - nv, 5.0 );
    // the sky this surface mirrors (follows ?skytint and the live sky light); rgb is a gain on it. Without an
    // environment map, rgb stands for that sky's colour.
    #ifdef USE_ENVMAP
      vec3 reflectedSky = getIBLRadiance( normalize( vViewPosition ), normal, 0.12 );
      if (kmrDay > 0.0) reflectedSky = kmrSat(reflectedSky, 1.0 - 0.85 * kmrDay);
      vec3 sky = kmrRefl.rgb * reflectedSky;
    #else
      vec3 sky = kmrRefl.rgb;
    #endif
    outgoingLight += sky * kmrRefl.w * fres * kmrSkyGain;
  }
  outgoingLight = kmrSat( outgoingLight * kmrLit.rgb, kmrLit.w );
}
`;

function makeUniforms() {
  const u = {
    kmrGain: { value: new THREE.Vector3(1, 1, 1) }, kmrGrade: { value: new THREE.Vector4(1, 1, 0.18, 0) },
    kmrOn: { value: 1 }, kmrKey: { value: new THREE.Vector3(0, 0, -1) },
  };
  for (const k of VEC) u[uname(k)] = { value: new THREE.Vector4() };
  return u;
}

function writeUniforms(u, g, on) {
  u.kmrGain.value.set(...g.gain);
  u.kmrGrade.value.set(g.sat, g.contrast, g.pivot, 0);
  for (const k of VEC) u[uname(k)].value.set(...(g[k] || G()[k]));
  u.kmrOn.value = on ? 1 : 0;
}

// Add a rotated second scale to break up the repeated ground tiles. Grain,
// soil exposure and surface roughness stay fixed to the land as the view turns.
const SOIL = /* glsl */`
#ifdef USE_MAP
if ( kmrOn > 0.5 ) {
  vec2 p = kmrWorld.xz;
  float patches = kmrFbm( p * vec2( 0.46, 0.75 ) );
  vec2 offset = mat2( 0.81, 0.59, -0.59, 0.81 ) * vMapUv * 1.73 + 0.34;
  vec3 sample2 = texture2D( map, offset ).rgb;
  float weight = smoothstep( -0.5, 0.5, patches );
  vec3 base = max( sampledDiffuseColor.rgb, vec3( 0.015 ) );
  diffuseColor.rgb *= mix( vec3( 1.0 ), clamp( sample2 / base, 0.4, 2.8 ), 0.16 + 0.51 * weight );
  diffuseColor.rgb *= mix( vec3( 1.16, 1.12, 0.95 ), vec3( 0.78, 0.81, 0.85 ), weight );
  roughnessFactor = mix( 0.94, 0.79, weight ) + 0.035 * kmrNoise( p * 6.0 );
}
#endif
`;

// A soft film shoulder and a little indirect fill in the deepest shade.
// Apply in linear light to scenery only, before the lens target can clip.
const FILM = /* glsl */`
if ( kmrOn > 0.5 ) {
  vec3 highlight = max( outgoingLight - 0.52, vec3( 0.0 ) );
  outgoingLight += highlight / ( 1.0 + 2.1 * highlight ) - highlight;
  outgoingLight += vec3( 0.0022, 0.0026, 0.0032 ) * (1.0 - 0.73 * kmrNight) / ( 1.0 + 18.0 * kmrLum( outgoingLight ) );
}
`;

function patch(m, u, group, neighborhood, clouds) {
  const prev = m.onBeforeCompile;
  const prevKey = m.customProgramCacheKey;
  const ownPrev = prev && prev !== THREE.Material.prototype.onBeforeCompile;
  m.onBeforeCompile = (shader, r) => {
    if (ownPrev) prev.call(m, shader, r);
    Object.assign(shader.uniforms, u);
    // Dry straw and the outer leaves transmit grazing sunlight. Keep the
    // undersides and dense parts of each crown shaded by their vertex AO.
    const plants = ['straw', 'cover', 'foliage', 'shrubs'].includes(group);
    const transmission = plants ? /* glsl */`
      if ( kmrOn > 0.5 ) {
        vec3 viewRay = normalize( kmrWorld - cameraPosition );
        vec3 upNormal = transformNormalByInverseViewMatrix( normal, viewMatrix );
        float through = pow( saturate( dot( viewRay, kmrKey ) ), 4.0 );
        float top = smoothstep( -0.25, 0.8, upNormal.y );
        outgoingLight += diffuseColor.rgb * vec3( 0.32, 0.16, 0.05 ) * through * top * kmrSun;
      }
    ` : '';
    shader.vertexShader = shader.vertexShader
      .replace('#include <common>', '#include <common>\nvarying vec3 kmrWorld;')
      .replace('#include <worldpos_vertex>', `#include <worldpos_vertex>
        #ifdef USE_INSTANCING
          kmrWorld = ( modelMatrix * instanceMatrix * vec4( transformed, 1.0 ) ).xyz;
        #else
          kmrWorld = ( modelMatrix * vec4( transformed, 1.0 ) ).xyz;
        #endif`);
    shader.fragmentShader = shader.fragmentShader
      .replace('#include <common>', '#include <common>\n' + PARS)
      .replace('#include <color_fragment>', '#include <color_fragment>\n' + ALBEDO)
      .replace('#include <lights_physical_fragment>', `
        // Reduce the sunset colour baked into the terrain and roofs.
        if (kmrNight > 0.0) diffuseColor.rgb = kmrSat(diffuseColor.rgb, 1.0 - 0.41 * kmrNight * kmrOn);
        #include <lights_physical_fragment>`)
      .replace('#include <lights_fragment_maps>', '#include <lights_fragment_maps>\n' + skyLight(group))
      .replace('#include <opaque_fragment>', LIT + transmission + '#include <opaque_fragment>');
    if (group === 'hills') patchHills(shader, clouds);
    if (group === 'straw') shader.fragmentShader = shader.fragmentShader
      .replace('#include <normal_fragment_begin>', '#include <normal_fragment_begin>\nnormal *= faceDirection;');
    if (group === 'ground') shader.fragmentShader = shader.fragmentShader
      .replace('#include <roughnessmap_fragment>', '#include <roughnessmap_fragment>\n' + SOIL);
    neighborhood.patch(shader, group);
    shader.fragmentShader = shader.fragmentShader.replace('#include <opaque_fragment>', FILM + '#include <opaque_fragment>');
  };
  m.customProgramCacheKey = () => `${prevKey ? prevKey.call(m) : ''}|kmr5-${group}${clouds ? '-clouds' : ''}`;
  m.needsUpdate = true;
}

// meshes whose shared material gets a copy of its own (own group): the lot's near shrubs share 'Foliage' / 'Bark' with
// every tree
export const MESH_GROUPS = [
  { mesh: /^Shrubs_near/, material: 'Foliage', group: 'shrubs' },
  { mesh: /^Shrubs_near/, material: 'Bark', group: 'shrubBark' },
];
// material properties set directly (not uniforms) per group, restored by set(false): { metalness, roughness, alphaTest }
const PBR_KEYS = ['metalness', 'roughness', 'alphaTest'];

export function createEnvRealism(root, { params = null, enabled = true, phone = false, night = { value: 0 }, cloudUniforms = null } = {}) {
  const P = params || defaultParams();
  const slots = new Map();      // group -> uniforms (shared by the group's materials)
  const patched = [];
  const byGroup = new Map();    // group -> materials
  const clones = new Map();     // 'group' -> the cloned material
  const key = lightDirection(P.key || SUN);
  const sun = { value: 1 };
  const overcast = { value: 0 };
  const clear = { value: 0 };
  const gain = { value: new THREE.Vector3(1, 1, 1) };
  const neighborhood = createNeighborhood(root, key, night);
  const meshes = [];
  root.traverse((o) => { if (o.isMesh) meshes.push(o); });
  const lot = meshes.find(o => /^Vacant_lot_ground/.test(o.name) && o.material?.name === 'Ground dirt');
  const grass = lot && plantGrass(lot, phone, neighborhood.stamp);
  if (grass) { root.add(grass); meshes.push(grass); }
  for (const o of meshes) {
    if (Array.isArray(o.material)) continue;
    if (o.material?.name === 'Hills far') prepareHills(o, key);
    const rule = MESH_GROUPS.find((r) => r.mesh.test(o.name) && o.material?.name === r.material);
    if (!rule) continue;
    if (!clones.has(rule.group)) {
      const c = o.material.clone();
      c.userData = { ...o.material.userData, kmrGroup: rule.group };
      clones.set(rule.group, c);
    }
    o.material = clones.get(rule.group);
  }
  for (const o of meshes) {
    for (const m of Array.isArray(o.material) ? o.material : [o.material]) {
      const group = m && (m.userData.kmrGroup || MATERIAL_GROUPS[m.name]);
      if (!group || m.userData.kmr) continue;
      if (!slots.has(group)) slots.set(group, { ...makeUniforms(), kmrSun: sun, kmrNight: night, kmrOvercast: overcast, kmrClear: clear, kmrSkyGain: gain });
      m.userData.kmr = group;
      m.userData.kmrPbr = Object.fromEntries(PBR_KEYS.map((k) => [k, m[k]]));
      patch(m, slots.get(group), group, neighborhood, group === 'hills' ? cloudUniforms : null);
      patched.push(`${m.name} (${group})`);
      if (!byGroup.has(group)) byGroup.set(group, []);
      byGroup.get(group).push(m);
    }
  }
  const api = {
    P, patched, enabled, sun, night, overcast, clear, gain,
    setLighting(pale, hillLift, cloud = 0, sunny = 0) {
      overcast.value = cloud;
      clear.value = sunny;
      // Keep the low sun off throughout a direct transition from Day to Night.
      const day = Math.min(1, cloud + sunny);
      const dusk = Math.max(0, 1 - night.value - day);
      sun.value = dusk * (1 - night.value) * (1 - 0.75 * pale);
      if (neighborhood.glow) neighborhood.glow.material.visible = night.value > 0;
      // Only the hills need their baked-shadow compensation adjusted.
      P.hills.lift[0] = hillLift * (pale + (1 - pale) * day);
      const hills = slots.get('hills');
      if (hills) hills.kmrLift.value.x = P.hills.lift[0];
    },
    sync() {
      if (grass) grass.visible = api.enabled;
      if (neighborhood.glow) neighborhood.glow.visible = api.enabled;
      key.copy(lightDirection(P.key || SUN));
      for (const [g, u] of slots) { writeUniforms(u, G(P[g] || {}), api.enabled); u.kmrKey.value.copy(key); }
      for (const [g, mats] of byGroup) {
        const pbr = api.enabled ? P[g]?.pbr || {} : {};
        for (const m of mats) {
          for (const k of PBR_KEYS) {
            const v = k in pbr ? pbr[k] : m.userData.kmrPbr[k];
            if (m[k] !== v) { if (k === 'alphaTest' && (m[k] > 0) !== (v > 0)) m.needsUpdate = true; m[k] = v; }
          }
        }
      }
    },
    set(on) { api.enabled = !!on; api.sync(); },
  };
  api.sync();
  return api;
}
