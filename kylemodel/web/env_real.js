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

/** Material name -> group. */
export const MATERIAL_GROUPS = {
  'Ground dirt': 'ground', 'Ground dry grass': 'ground', 'Ground cover': 'cover', 'Ground rock': 'rock',
  'Ground asphalt': 'road', 'Ground concrete': 'curb', 'Road paint': 'paint',
  'Hills far': 'hills',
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
  shape: [0, 0, 0, 0],       // x: up-facing (log gain per unit world normal y), y: toward the key, z: key wrap
  tint: [1, 1, 1, 0],        // rgb: sky-light tint on vertical faces, w: strength
  refl: [0, 0, 0, 0],        // rgb: gain on the mirrored sky (the environment map, so it follows ?skytint), w: strength (x Fresnel)
  lit: [1, 1, 1, 1],         // rgb: gain of the shaded colour, w: its saturation
  ...o,
});

/** Neutral parameters: the original look (apart from the patch's own floating-point noise). */
export function neutralParams() {
  return {
    key: { az: 0, el: 10 },  // the key direction for `shape`: azimuth from the camera's view (deg, + right), elevation (deg)
    ground: G(), cover: G(), rock: G(), road: G(), curb: G(), paint: G(), hills: G(),
    walls: G(), trim: G(), tile: G(), shingle: G(), glass: G(), lit: G(), props: G(), foliage: G(), bark: G(), fence: G(),
    shrubs: G(), shrubBark: G(), metal: G(),
  };
}

// The shipped look (2026-12-04), tuned against the reference photo (photo framing, region statistics: build/verify/envreal/
// tools/measure.py) and by eye at the desktop, menu and phone views; the review findings it answers are in the comments.
const LOOK = {
  // near lot: mid-scale patches of bare soil vs straw, dark gaps between straw and chips, a little greyer (photo: beige-grey)
  ground: { sat: 0.9, gain: [1.0, 0.97, 0.95], soft: [0.3, 1.5, 0, 0], macro: [0.38, 3, 0.1, 120], micro: [0.1, 0.06, 25, 0], cavity: [0.3, 0.1, 0.5, 60], speck: [0.2, 0.08, 0.75, 25] },
  cover: { sat: 1.05, macro: [0.24, 5, 0.08, 200], cavity: [0.2, 0.08, 0.4, 60] },
  // road: cooler, flatter asphalt with patches, sealed cracks and a faint sky sheen; darker, dirtier curb and worn paint
  road: { gain: [0.96, 0.98, 1.03], sat: 0.8, macro: [0.1, 10, 0, 300], cracks: [0.4, 0.5, 0.03, 40], refl: [0.33, 0.46, 0.6, 0.025] },
  curb: { gain: [0.82, 0.82, 0.85], macro: [0.2, 3, 0, 150], base: [0.3, -2.0, 0.1, 0] },
  paint: { gain: [0.85, 0.84, 0.82], sat: 0.8, macro: [0.3, 1.5, 0, 100] },
  // hills: the painted gully strokes softened, dark scrub dots, fine mottling
  hills: { gain: [1.06, 1.05, 1.08], lines: [0.6, 2.5, 0, 0], speck: [0.5, 10, 0.7, 0], ravine: [1, 0.05, 0.1, 0.25], micro: [0.06, 1.6, 600, 0] },
  // houses: cool sky light on the walls (the photo's stucco is B > R), deeper eaves and corners, house-to-house variation,
  // tile courses and saturated terracotta, windows that reflect the sky
  walls: { gain: [1.04, 1.05, 1.04], tint: [0.93, 0.98, 1.04, 1], lit: [1, 1, 1, 1.15], shape: [0, 0.4, 1, 0], macro: [0.1, 45, 0.1, 0], occl: [0.35, 0, 0, 0] },
  trim: { tint: [0.93, 0.98, 1.04, 1], occl: [0.4, 0, 0, 0] },
  tile: { sat: 1.16, gain: [1.0, 0.97, 0.94], lit: [1, 1, 1, 1.1], stripe: [0.25, 0.1, 0, 0.25], macro: [0.2, 20, 0.05, 0], occl: [0.4, 0, 0, 0], far: [250, 900, 0.45, 0.92] },
  shingle: { stripe: [0.18, 0.07, 0, 0.3], macro: [0.12, 20, 0, 0], occl: [0.4, 0, 0, 0] },
  glass: { refl: [0.4, 0.34, 0.44, 0.8], lit: [0.85, 0.85, 0.85, 1] },
  // trees: sky-lit olive tops, darker undersides and interiors, per-cluster variation
  foliage: { occl: [0.25, 0, 0, 0], crown: [0.95, 1.35, 0.6, 0], sat: 1.02, contrast: 1.1, gain: [1.06, 1.06, 0.92], macro: [0.12, 2.5, 0.06, 0] },
  bark: { gain: [1.0, 0.97, 0.9] },
  // the lot's shrubs: live olive scrub, fewer holes
  shrubs: { sat: 1.0, gain: [0.95, 0.98, 0.88], crown: [0.75, 1.05, 0.3, 0], pbr: { alphaTest: 0.45 } },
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

const VEC = ['soft', 'lines', 'macro', 'micro', 'speck', 'stripe', 'cracks', 'tracks', 'cavity', 'occl', 'crown', 'base', 'ravine', 'far', 'shape', 'tint', 'refl', 'lit'];
const uname = (k) => 'kmr' + k[0].toUpperCase() + k.slice(1);

const PARS = /* glsl */`
uniform vec3 kmrGain; uniform vec4 kmrGrade; uniform float kmrOn; uniform vec3 kmrKey;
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
    float fw = fwidth( u );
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
    // the road runs along world x: lanes at centre +- tracks.z, wheel paths at lane +- tracks.w
    float d = abs( abs( abs( kmrWorld.z - kmrTracks.y ) - kmrTracks.z ) - kmrTracks.w );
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

const LIT = /* glsl */`
if ( kmrOn > 0.5 ) {
  vec3 nW = normalize( ( vec4( normal, 0.0 ) * viewMatrix ).xyz );     // world normal (the shading normal, maps included)
  if ( kmrShape.x != 0.0 || kmrShape.y != 0.0 ) {
    float k = clamp( ( dot( nW, kmrKey ) + kmrShape.z ) / ( 1.0 + kmrShape.z ), 0.0, 1.0 );
    outgoingLight *= exp( kmrShape.x * nW.y + kmrShape.y * ( k - 0.5 ) );
  }
  if ( kmrCrown.x != 1.0 || kmrCrown.y != 1.0 || kmrCrown.z > 0.0 ) {
    float up = smoothstep( -0.35, 0.85, nW.y );
    outgoingLight *= mix( kmrCrown.x, kmrCrown.y, up );
    outgoingLight = mix( outgoingLight, outgoingLight * vec3( 1.10, 1.04, 0.80 ), kmrCrown.z * up );
  }
  if ( kmrTint.w > 0.0 ) outgoingLight *= mix( vec3( 1.0 ), kmrTint.rgb, kmrTint.w * ( 1.0 - abs( nW.y ) ) );
  if ( kmrRefl.w > 0.0 ) {
    float nv = abs( dot( normalize( vViewPosition ), normal ) );   // vViewPosition: from the surface to the camera
    float fres = 0.04 + 0.96 * pow( 1.0 - nv, 5.0 );
    // the sky this surface mirrors (follows ?skytint and the live sky light); rgb is a gain on it. Without an
    // environment map, rgb stands for that sky's colour.
    #ifdef USE_ENVMAP
      vec3 sky = kmrRefl.rgb * getIBLRadiance( normalize( vViewPosition ), normal, 0.12 );
    #else
      vec3 sky = kmrRefl.rgb;
    #endif
    outgoingLight += sky * kmrRefl.w * fres;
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

function patch(m, u, group) {
  const prev = m.onBeforeCompile;
  const prevKey = m.customProgramCacheKey;
  const ownPrev = prev && prev !== THREE.Material.prototype.onBeforeCompile;
  m.onBeforeCompile = (shader, r) => {
    if (ownPrev) prev.call(m, shader, r);
    Object.assign(shader.uniforms, u);
    shader.vertexShader = shader.vertexShader
      .replace('#include <common>', '#include <common>\nvarying vec3 kmrWorld;')
      .replace('#include <worldpos_vertex>', '#include <worldpos_vertex>\nkmrWorld = ( modelMatrix * vec4( transformed, 1.0 ) ).xyz;');
    shader.fragmentShader = shader.fragmentShader
      .replace('#include <common>', '#include <common>\n' + PARS)
      .replace('#include <color_fragment>', '#include <color_fragment>\n' + ALBEDO)
      .replace('#include <opaque_fragment>', LIT + '#include <opaque_fragment>');
  };
  m.customProgramCacheKey = () => `${prevKey ? prevKey.call(m) : ''}|kmr2-${group}`;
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

export function createEnvRealism(root, { params = null, enabled = true } = {}) {
  const P = params || defaultParams();
  const slots = new Map();      // group -> uniforms (shared by the group's materials)
  const patched = [];
  const byGroup = new Map();    // group -> materials
  const clones = new Map();     // 'group' -> the cloned material
  const key = new THREE.Vector3(0, 0, -1);
  const meshes = [];
  root.traverse((o) => { if (o.isMesh) meshes.push(o); });
  for (const o of meshes) {
    if (Array.isArray(o.material)) continue;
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
      if (!slots.has(group)) slots.set(group, makeUniforms());
      m.userData.kmr = group;
      m.userData.kmrPbr = Object.fromEntries(PBR_KEYS.map((k) => [k, m[k]]));
      patch(m, slots.get(group), group);
      patched.push(`${m.name} (${group})`);
      if (!byGroup.has(group)) byGroup.set(group, []);
      byGroup.get(group).push(m);
    }
  }
  const api = {
    P, patched, enabled,
    sync() {
      const az = (P.key?.az ?? 0) * Math.PI / 180, el = (P.key?.el ?? 20) * Math.PI / 180;
      // the camera looks down world -Z from the lot; + azimuth to the right (+X)
      key.set(Math.sin(az) * Math.cos(el), Math.sin(el), -Math.cos(az) * Math.cos(el)).normalize();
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
