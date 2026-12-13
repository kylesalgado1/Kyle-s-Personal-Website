// Sunset environment for the Kyle viewer.
//
// COPIED from sunset-environment/web/main.js (the v4 viewer, read 2026-11-27) and wrapped in a
// module; the GLSL, the numbers and the fallbacks are unchanged except for the kylemodel changes
// listed below. The environment GLB may be v4 or a later v5 (another session keeps working on it):
// everything is read from the sky dome's extras (environment_gain, earth_shadow, zenith_gain,
// ground_srgb, haze_*, lens_*) with main.js's fallbacks, so both load. If main.js changes, re-copy
// it and RE-APPLY the kylemodel changes below. Never modify anything under sunset-environment/
// from this project.
//
// kylemodel changes to the copy (re-apply after a re-copy):
//  1. makeLens: subject-aware softness (round-2 fi-3). The lens's optical softness (lens_soften)
//     softened the character's face on top of the photo's own (his textures are the photo: the eyes
//     kept about half their fine detail), so it is reduced on the subject like a portrait lens:
//     sceneRT gets a DepthTexture (three.js resolves the MSAA
//     depth into it), and LENS_FRAG mixes the 3x3 soft taps with the centre tap by
//     k = mix(subjectSoften / lens_soften, 1, smoothstep(radius, radius + ramp, |view depth -
//     subject depth|)): the subject keeps `subjectSoften` (same units as lens_soften: mixing a
//     delta into the kernel scales its variance linearly), scenery more than radius + ramp in front
//     of or behind it keeps the environment's full soften. lens.setSubject(worldPoint, { soften,
//     radius, ramp }) turns it on (main.js: SUBJECT_SOFTEN, ?subjectsoften=); without a subject,
//     and wherever k = 1, the output is bit-identical to the original. Chromatic aberration, veil,
//     vignette and grain are unchanged and apply to the whole frame, subject included.
//  4. makeLens: subject-aware veiling glare (round 3). The veil mixes each pixel 4.5 % toward a wide blur of the
//     frame, which lifts dark detail; on Kyle, whose textures are the photo (its own camera's glare is already in
//     them), it lifted the lash line and pupils by ~14 sRGB levels (pupils L4 -> L10-12) over the photo's. The
//     subject keeps `veil` x the veil (setSubject option, same depth band and ramp as the softness; main.js
//     SUBJECT_VEIL, ?subjectveil=); 1, or no subject, gives the original output bit for bit.
//  2. loadEnvironment option `attach` (default true = as before): with false, the scene mutations
//     (scene.add, scene.environment, scene.fog, scene.environmentIntensity) wait for env.attach(),
//     so main.js can show the character first and swap the environment in when it arrives
//     (round-2 fi-8). The haze shader chunks are still installed at load, before any material is
//     compiled with fog.
//  3. Loaded-environment methods warmUp(camera, also, { budgetMs }) and textures() (round 3): main.js
//     warms the environment up before attach() while the character shows alone, so its first frame
//     does not freeze the page (~420 ms on an M5 Pro: ~320 ms of texture uploads, ~110 ms of mesh
//     buffers, shader compiles). warmUp() compiles its materials (and `also`'s, e.g. the character's,
//     which attach() gives the haze) in the background (KHR_parallel_shader_compile), for how render()
//     will draw them: its fog and light, into the lens target; its step() uploads the textures, then
//     the buffers of the meshes the camera sees (each drawn once into a zero-size scissor), a few per
//     call. Nothing it does changes what is drawn.
//
//  6. makeLens (round 9): the scene target has 8 MSAA samples where renderer.capabilities.maxSamples allows (else 4):
//     the hair's alpha-to-coverage edges crawled while Kyle turned (slow turn: pixels jumping > 24 levels between
//     frames 25.6 -> 3.9 per frame; frame +0.4 ms at 1842x1128). (Tried and dropped: taking the subject share as the
//     minimum over the lens kernel's neighbourhood instead of the pixel's own resolved depth: no change in the crawl.)
//  7. LENS_FRAG rimShare + setSubject option `rim` (round 9): a rim of `rim` CSS px along the subject's outline takes
//     the scenery's softness (the max away share of its neighbourhood, ramped over three rings), so the hair's outline
//     stops crawling while Kyle turns; the face and the hair inside the rim are unchanged. rim 0 (the default) = the
//     original lens. main.js: SUBJECT_BAND.rim, ?subjectrim=.
//
//  5. loadEnvironment option `sky` (default off = as before): { stars, clouds, wisps, galaxy, shoot, time } turns on the
//     animated sky (sky_anim.js): the dome's and the inset's materials are patched in place (onBeforeCompile) so the baked
//     clouds drift and evolve and a star field / Milky Way is added on top; textures, the lighting probe and the GLB are
//     untouched. update(dt) advances the sky clock, setTime(t) sets it; env.sky exposes the uniforms.
//
//  8. loadEnvironment option `tint` (round 10, default off = as before): the sky's colour can be changed (sky_tint.js; main.js
//     shows the picker). The dome's and inset's materials get kmSkyTint after everything else they do (chained after the
//     animated sky). SkyTint updates haze, sky intensity and material gains together. The probe builder remains
//     available for unpatched scenery. Plain calibration captures keep the original materials.
//
//   const env = await loadEnvironment(renderer, scene, url, { haze, lens, onProgress, attach, sky, tint });
//   // each frame: env.update(dt); env.render(scene, camera)   (lens post when the GLB has lens_*)
//   // capture:    env.setTime(0); env.lens?.resize(1)
//   // subject:    env.lens?.setSubject(new THREE.Vector3(...), { soften: 0.3, veil: 0.3 })
import * as THREE from 'three';
import { GLTFLoader } from 'three/addons/loaders/GLTFLoader.js';
import { MeshoptDecoder } from 'three/addons/libs/meshopt_decoder.module.js';
import { createAnimatedSky } from './sky_anim.js';
import { SUN_DIRECTION, daylight } from './sunset.js';
import { makeTintUniforms, writeTintUniforms, patchSkyMaterial, measureSkyAnchor, gradeLinear, LightSlot, SkyTint, LIGHT } from './sky_tint.js';

export const ENV_URL_DEFAULT = '../../sunset-environment/sunset-environment.glb';

// ------------------------------------------------------------------ haze (copied)
// Haze identical to Blender's "Aerial haze" (mixed in linear light by camera
// distance). Stock three.js Fog uses a smoothstep on view depth and mixes after
// sRGB encoding, which is much weaker at these distances.
const FOG_PARS_VERTEX = /* glsl */`
#ifdef USE_FOG
	varying float vFogDepth;
	varying float vFogHeight;
	varying float vFogSun;
#endif
`;
const FOG_VERTEX = /* glsl */`
#ifdef USE_FOG
	vFogDepth = length( mvPosition.xyz );
	vFogHeight = ( modelMatrix * vec4( transformed, 1.0 ) ).y;   // world height (Blender Z)
	vFogSun = dot( transformDirectionByInverseViewMatrix( mvPosition.xyz, viewMatrix ), vec3( ${SUN_DIRECTION.toArray().join(', ')} ) );
#endif
`;
const FOG_PARS_FRAGMENT = /* glsl */`
#ifdef USE_FOG
	uniform vec3 fogColor;
	varying float vFogDepth;
	varying float vFogHeight;
	varying float vFogSun;
	#ifdef FOG_EXP2
		uniform float fogDensity;
	#else
		uniform float fogNear;
		uniform float fogFar;
	#endif
#endif
`;
// v3 GLBs: haze = max * (1 - exp(-(d - near) / scale)); fogNear = near, fogFar = scale.
// v4 GLBs (haze_hscale): times g(z) = (1 - exp(-u)) / u, u = max(z - z0, 0) / hscale, the mean
// density along the ray of a haze layer that thins with height (valley haze, clearer hilltops).
// (v2 GLBs without haze_scale: linear fog between fogNear and fogFar.)
export function hazeFragment(hazeMax, hscale, z0 = 0, valley = null) {
  let factor = hazeMax === undefined
    ? 'clamp( ( vFogDepth - fogNear ) / ( fogFar - fogNear ), 0.0, 1.0 )'
    : `${hazeMax.toFixed(5)} * ( 1.0 - exp( - max( vFogDepth - fogNear, 0.0 ) / fogFar ) )`;
  if (hazeMax !== undefined && hscale) {
    factor += ` * hazeHeight( max( ( vFogHeight - ${z0.toFixed(3)} ) / ${hscale.toFixed(3)}, 1e-3 ) )`;
  }
  // Cooler skylight between the houses. Add a thinner high-altitude layer
  // above the valley, brightest looking into the low sun. null keeps the
  // original calibration and leaves the portrait outside both layers.
  let valleyMix = '', valleyColor = '';
  if (valley && hazeMax !== undefined) {
    const f = (v) => Number(v).toFixed(4);
    valleyMix = `
      float distanceMix = smoothstep( ${f(valley.d0)}, ${f(valley.d1)}, vFogDepth );
      float sunward = pow( clamp( vFogSun, 0.0, 1.0 ), 8.0 );
      #ifdef KM_NIGHT_SCENE
        sunward *= max(0.0, 1.0 - kmrNight - kmrOvercast - kmrClear);
        // Cooler air in the distance under a low cloud ceiling.
        fogFactor += kmrOvercast * 0.075 * smoothstep( 240.0, 2400.0, vFogDepth );
        // Nighttime inversion. A little more haze in the valley between
        // roofs, fading above the tree line and clear of the foreground.
        fogFactor += kmrNight * 0.22 * smoothstep( 100.0, 1400.0, vFogDepth )
                   * ( 1.0 - smoothstep( 30.0, 200.0, vFogHeight ) );
      #endif
      fogFactor *= mix( ${f(valley.min)}, 1.0, distanceMix );
      float highAir = 1.0 - exp( -max( vFogDepth - fogNear, 0.0 ) * 0.000032 );
      float distant = smoothstep( 3050.0, 4400.0, vFogDepth );
      fogFactor += ( 1.0 - fogFactor ) * ( highAir * ( 0.75 + 0.48 * sunward ) + 0.31 * distant );`;
    const [r, g, b] = valley.cool || [1, 1, 1];
    valleyColor = `
      float hazeLuma = dot( fogLinearColor, vec3(0.2126, 0.7152, 0.0722) );
      fogLinearColor = mix( fogLinearColor, vec3( hazeLuma ), 0.42 - 0.16 * sunward );
      fogLinearColor *= mix( vec3( ${f(r)}, ${f(g)}, ${f(b)} ), vec3( 1.0 ), distanceMix );
      float sceneLuma = dot( fogLinearScene, vec3(0.2126, 0.7152, 0.0722) );
      fogLinearScene = mix( fogLinearScene, vec3( sceneLuma ), 0.18 * distanceMix );`;
  }
  return /* glsl */`
#ifdef USE_FOG
	#define hazeHeight( u ) ( ( 1.0 - exp( - ( u ) ) ) / ( u ) )
	float fogFactor = ${factor};
	${valleyMix}
	// the fragment colour and three.js's fogColor uniform are both in the pass's output space:
	// sRGB on screen, linear in a render target (the lens path)
	bool fogOutLinear = linearToOutputTexel( vec4( 0.5 ) ).r < 0.6;
	vec3 fogLinearScene = fogOutLinear ? gl_FragColor.rgb : sRGBTransferEOTF( vec4( gl_FragColor.rgb, 1.0 ) ).rgb;
	vec3 fogLinearColor = fogOutLinear ? fogColor : sRGBTransferEOTF( vec4( fogColor, 1.0 ) ).rgb;
	${valleyColor}
	vec3 fogMixed = mix( fogLinearScene, fogLinearColor, fogFactor );
	gl_FragColor.rgb = fogOutLinear ? fogMixed : sRGBTransferOETF( vec4( fogMixed, 1.0 ) ).rgb;
#endif
`;
}

/** Install the haze chunks (main.js does this at module load). Must run before any material compiles. */
export function installHazeChunks(hazeMax, hscale, z0 = 0) {
  THREE.ShaderChunk.fog_pars_vertex = FOG_PARS_VERTEX;
  THREE.ShaderChunk.fog_vertex = FOG_VERTEX;
  THREE.ShaderChunk.fog_pars_fragment = FOG_PARS_FRAGMENT;
  THREE.ShaderChunk.fog_fragment = hazeFragment(hazeMax, hscale, z0);
}

// ------------------------------------------------------------------ lens (v4, copied)
// The same phone-camera look as Blender's compositor (src/post.py), in linear light after the haze:
// optical softness (a small binomial-like blur, before everything else), lateral chromatic aberration, veiling glare (a 4.5% mix with a wide Gaussian blur of the frame),
// vignette, and photon-like grain (animated here, static in the Blender stills). The numbers ship
// in the sky dome's extras (lens_*). ?nolens renders straight to the screen.
const FS_VERT = /* glsl */`
  varying vec2 vUv;
  void main() { vUv = uv; gl_Position = vec4( position.xy, 0.0, 1.0 ); }`;
const BLUR_FRAG = /* glsl */`
  uniform sampler2D src; uniform vec2 texel; uniform vec2 dir; uniform float sigma;
  varying vec2 vUv;
  void main() {
    vec3 acc = texture2D( src, vUv ).rgb; float wsum = 1.0;
    for ( int i = 1; i <= 48; i ++ ) {
      float x = float( i );
      if ( x > 3.0 * sigma ) break;
      float w = exp( - 0.5 * x * x / ( sigma * sigma ) );
      acc += w * ( texture2D( src, vUv + dir * texel * x ).rgb + texture2D( src, vUv - dir * texel * x ).rgb );
      wsum += 2.0 * w;
    }
    gl_FragColor = vec4( acc / wsum, 1.0 );
  }`;
const LENS_FRAG = /* glsl */`
  #include <packing>
  uniform sampler2D tScene, tVeil, tDepth; uniform vec2 res;
  uniform float ca, veil, vignette, grain, chroma, seed;
  uniform vec2 softTap;     // x: side weight w, y: tap offset t (device px) of the 3-tap bilinear softness kernel
  // kylemodel: subject-aware softness. clip: the scene camera's near, far. subject: x = the subject's view
  // depth (m), y = |depth - x| up to which the subject's softness holds, z = |depth - x| from which the full
  // softness holds, w = subject softness / full softness (>= 1: no subject, the original uniform softness)
  uniform vec2 clip; uniform vec4 subject;
  uniform float subjectVeil;   // kylemodel: share of the veil the subject keeps (1 = the original lens)
  // kylemodel change 11 (environment realism): scenery-only clarity, a phone pipeline's local tone mapping. The pixel's
  // luminance against the veil's wide blur (tVeil, sigma ~1 % of the width), raised to clarity.x, clamped to
  // [clarity.y, clarity.z]; never on the sky (cleared depth), faded out within clarity.w px of it (no halos along the
  // skyline), and off on the subject (the away share). clarity.x = 0: the original lens.
  uniform vec4 clarity;
  uniform vec3 clarityNear;   // view depth (m) from which clarity fades in (x) to full (y), keeping share z nearer; x >= y: everywhere
  // kylemodel change 12 (environment realism): the share of the veil the SCENERY keeps (1 = the original lens). The veil mixes
  // 4.5 % toward a frame blur that is about half sky, which lifted every dark in the suburb by ~0.013 linear; the sky (cleared
  // depth) keeps the full veil, bit for bit, and Kyle keeps subjectVeil.
  uniform float sceneVeil;
  varying vec2 vUv;
  float hash( vec3 p ) { p = fract( p * 0.1031 ); p += dot( p, p.zyx + 31.32 ); return fract( ( p.x + p.y ) * p.z ); }
  // how far this pixel is from the subject: 0 on it, 1 from the full-lens distance on (and everywhere without a
  // subject, or when the subject keeps the full softness and veil: the original lens, bit for bit)
  float awayAt( vec2 uv ) {
    float z = - perspectiveDepthToViewZ( texture2D( tDepth, uv ).x, clip.x, clip.y );
    return smoothstep( subject.y, subject.z, abs( z - subject.x ) );
  }
  float awayShare() {
    if ( subject.w >= 1.0 && subjectVeil >= 1.0 ) return 1.0;
    return awayAt( vUv );
  }
  // kylemodel change 7 (round 9): the subject's outline rim takes the scenery's softness. A subject pixel within
  // subjectRim px of the scenery gets the largest away share of its neighbourhood (rings at 1, 2 and 3 x subjectRim / 3
  // px, weighted 1, 0.7, 0.4: a ramp, no line where it ends). The hair's alpha-to-coverage outline crawled when Kyle
  // turned (slow turn, outline band: pixels jumping > 12 levels between frames 30.6 per frame at his softness 0.25, 1.6 at
  // the scenery's 0.8); the face and the hair inside the rim keep his softness bit for bit. Softness only: the veil
  // keeps the pixel's own share. subjectRim 0 = off (the original lens).
  uniform float subjectRim;
  float rimShare( float a ) {
    if ( subjectRim <= 0.0 || a >= 1.0 ) return a;
    float m = a;
    for ( int r = 1; r <= 3; r ++ ) {
      vec2 o = float( r ) * subjectRim / 3.0 / res;
      float w = r == 1 ? 1.0 : ( r == 2 ? 0.7 : 0.4 ), n = 0.0;
      for ( int j = -1; j <= 1; j ++ ) for ( int i = -1; i <= 1; i ++ )
        if ( i != 0 || j != 0 ) n = max( n, awayAt( vUv + vec2( float( i ), float( j ) ) * o ) );
      m = max( m, w * n );
    }
    return m;
  }
  // separable 3x3 bilinear taps: weights (w, 1 - 2w, w) at offsets (-t, 0, +t) per axis, mixed with the
  // centre tap by k (variance k times the full kernel's)
  vec3 soft( vec2 uv, float k ) {
    if ( softTap.x <= 0.0 ) return texture2D( tScene, uv ).rgb;
    vec2 o = softTap.y / res;
    vec3 wv = vec3( softTap.x, 1.0 - 2.0 * softTap.x, softTap.x );
    vec3 acc = vec3( 0.0 );
    for ( int j = 0; j < 3; j ++ ) for ( int i = 0; i < 3; i ++ )
      acc += wv[ i ] * wv[ j ] * texture2D( tScene, uv + vec2( float( i - 1 ), float( j - 1 ) ) * o ).rgb;
    if ( k >= 1.0 ) return acc;
    return mix( texture2D( tScene, uv ).rgb, acc, k );
  }
  void main() {
    vec2 c = vUv - 0.5;
    float a = awayShare();
    float ar = subject.w < 1.0 ? rimShare( a ) : a;                            // kylemodel change 7: the outline rim
    float k = ar >= 1.0 ? 1.0 : mix( min( subject.w, 1.0 ), 1.0, ar );         // share of the full softness
    float vk = a >= 1.0 ? 1.0 : mix( min( subjectVeil, 1.0 ), 1.0, a );        // share of the full veil
    vec3 col = vec3( soft( 0.5 + c / ( 1.0 + ca ), k ).r, soft( vUv, k ).g, soft( 0.5 + c / ( 1.0 - ca ), k ).b );
    if ( clarity.x > 0.0 && texture2D( tDepth, vUv ).x < 1.0 && a > 0.0 ) {
      float skyN = 0.0;
      for ( int i = 0; i < 12; i ++ ) {
        float an = float( i ) * 0.5235988 + ( i >= 6 ? 0.2617994 : 0.0 );
        vec2 o = vec2( cos( an ), sin( an ) ) * clarity.w * ( i >= 6 ? 1.0 : 0.5 ) / res;
        skyN += texture2D( tDepth, vUv + o ).x >= 1.0 ? 1.0 : 0.0;
      }
      float m = a * ( 1.0 - smoothstep( 0.0, 3.0, skyN ) );
      if ( clarityNear.y > clarityNear.x ) m *= mix( clarityNear.z, 1.0, smoothstep( clarityNear.x, clarityNear.y, - perspectiveDepthToViewZ( texture2D( tDepth, vUv ).x, clip.x, clip.y ) ) );
      vec3 lw = vec3( 0.2126, 0.7152, 0.0722 );
      float Ls = dot( col, lw ), Lb = dot( texture2D( tVeil, vUv ).rgb, lw );
      col *= mix( 1.0, clamp( pow( max( Ls, 1e-5 ) / max( Lb, 1e-4 ), clarity.x ), clarity.y, clarity.z ), m );
    }
    if ( sceneVeil < 1.0 && texture2D( tDepth, vUv ).x < 1.0 ) vk *= mix( 1.0, sceneVeil, a );
    col = mix( col, texture2D( tVeil, vUv ).rgb, veil * vk );
    float asp = res.y / res.x;
    vec2 u = vec2( 2.0 * c.x, 2.0 * c.y * asp );
    col *= 1.0 - vignette * dot( u, u ) / ( 1.0 + asp * asp );
    float amp = grain * sqrt( max( dot( col, vec3( 0.2126, 0.7152, 0.0722 ) ), 0.0 ) );
    vec3 q = vec3( gl_FragCoord.xy, seed );
    float nl = 2.0 * hash( q ) - 1.0;
    vec3 nc = 2.0 * vec3( hash( q + 17.0 ), hash( q + 41.0 ), hash( q + 73.0 ) ) - 1.0;
    gl_FragColor = vec4( col + amp * ( nl + chroma * nc ), 1.0 );
    #include <colorspace_fragment>
  }`;

// kylemodel change 9 (environment realism, 2026-12-04): the photo's portrait-mode defocus. A gather pass between the scene
// target and the lens: each pixel's circle of confusion grows with view depth behind the subject,
// coc(z) = amount * clamp(1 - z0 / z, 0, 1)^gamma device px, z0 = subject + start (amount from an angle, so every framing and
// pixel ratio gets the same optical blur; the lot and the road stay in focus, as in the photo: measured there, the far road
// edge is as sharp as the render's; 0.00025-0.0003 rad keeps the midground's fine detail near the photo's own level,
// where 0.0008 halved it and read softer than the phone did). Taps on a golden-angle disc; a tap reaches the pixel when its
// own coc covers the distance, and a tap BEHIND the pixel can reach at most as far as the pixel's own coc (the sharp
// subject never takes background colour: Kyle's pixels stay as they were). The sky (cleared depth: the dome and inset
// write none) is never blurred: a sky pixel only takes scenery taps that reach it (the skyline's soft edge), so the sky
// away from the skyline, its clouds and stars, comes out bit for bit; a scenery pixel may take sky taps up to its own coc.
const DOF_FRAG = /* glsl */`
  #include <packing>
  uniform sampler2D tScene, tDepth; uniform vec2 res, clip;
  uniform vec4 dof;           // x: coc at infinity (device px), y: view depth where the blur starts (m), z: ramp exponent, w: max tap radius (px)
  varying vec2 vUv;
  float viewZ( float d ) { return - perspectiveDepthToViewZ( d, clip.x, clip.y ); }
  float cocAt( float z ) { return dof.x * pow( clamp( 1.0 - dof.y / z, 0.0, 1.0 ), dof.z ); }
  void main() {
    vec4 c0 = texture2D( tScene, vUv );
    float d0 = texture2D( tDepth, vUv ).x;
    bool sky0 = d0 >= 1.0;
    float z0 = sky0 ? 1e9 : viewZ( d0 );
    float coc0 = sky0 ? 0.0 : cocAt( z0 );
    vec3 acc = c0.rgb; float wsum = 1.0;
    float R = dof.w;
    for ( int i = 0; i < TAPS; i ++ ) {
      float fi = float( i ) + 0.5;
      float r = R * sqrt( fi / float( TAPS ) );
      float a = fi * 2.39996323;
      vec2 uv = vUv + vec2( cos( a ), sin( a ) ) * r / res;
      float d = texture2D( tDepth, uv ).x;
      bool sky = d >= 1.0;
      if ( sky && sky0 ) continue;                       // the sky never blurs itself
      float reach;
      if ( sky ) reach = coc0;                           // sky behind scenery: up to the scenery pixel's own coc
      else {
        float z = viewZ( d ), coc = cocAt( z );
        reach = z > z0 + 0.05 ? min( coc, coc0 ) : coc; // a tap behind the pixel: at most the pixel's own blur
      }
      // the tap counts once the coc reaches it, over a 1 px edge; a pixel whose coc does not reach the tap's distance takes
      // nothing from it (an in-focus pixel, coc 0, comes out as it was)
      float w = clamp( reach - r + 0.5, 0.0, 1.0 ) * clamp( 2.0 * reach, 0.0, 1.0 );
      if ( w <= 0.0 ) continue;
      acc += w * texture2D( tScene, uv ).rgb; wsum += w;
    }
    gl_FragColor = vec4( acc / wsum, c0.a );
  }`;

// Softness: Blender mixes a 3x3 binomial blur ([1 2 1] / 4 per axis, variance 0.5 px^2) in at min(s, 1)
// and a second pass at s - 1, i.e. variance 0.5 s px^2 per axis. Here: 3 bilinear taps per axis,
// weights (w, 1 - 2w, w) at offsets (-t, 0, +t), whose variance is 2 w (t^2 + f (1 - f)), f = frac(t)
// (bilinear filtering spreads a tap). It is matched to 0.5 s dpr^2 (same softness in CSS px on HiDPI
// screens); at s = 1, dpr = 1: w = 0.25, t = 1, exactly Blender's kernel. w <= 0.3 keeps it single-peaked.
function softKernel(s, dpr) {
  if (!(s > 0)) return new THREE.Vector2(0, 0);
  const w = Math.min(0.25 * s, 0.3);
  const target = (0.5 * s * dpr * dpr) / (2 * w);
  const g = (t) => { const f = t - Math.floor(t); return t * t + f * (1 - f); };
  let lo = 0, hi = 4;
  for (let k = 0; k < 40; k++) { const m = 0.5 * (lo + hi); if (g(m) < target) lo = m; else hi = m; }
  return new THREE.Vector2(w, 0.5 * (lo + hi));
}

/** Lens post from the dome extras (main.js makeLens, with the renderer passed in). */
export function makeLens(renderer, ud) {
  const p = {
    soften: ud.lens_soften ?? 0,
    ca: ud.lens_ca ?? 0, veil: ud.lens_veil ?? 0, radius: ud.lens_veil_radius ?? 0.03,
    vignette: ud.lens_vignette ?? 0, grain: ud.lens_grain ?? 0, chroma: ud.lens_grain_chroma ?? 0,
  };
  const floatOk = renderer.extensions.has('EXT_color_buffer_float');
  // scene: MSAA (alpha-to-coverage foliage), 8-bit sRGB storage like the screen; kylemodel: + the resolved
  // depth, for the subject-aware softness. kylemodel change 6 (round 9): 8 samples where the GPU has them (the hair
  // shell and cards are alpha-to-coverage cut-outs: 9 coverage levels instead of 5, half the edge crawl while Kyle
  // turns), else 4 as before.
  const samples = (renderer.capabilities.maxSamples ?? 4) >= 8 ? 8 : 4;
  const sceneRT = new THREE.WebGLRenderTarget(1, 1, { samples, colorSpace: THREE.SRGBColorSpace, depthTexture: new THREE.DepthTexture(1, 1) });
  const blurOpts = { type: floatOk ? THREE.HalfFloatType : THREE.UnsignedByteType, depthBuffer: false };
  const blurA = new THREE.WebGLRenderTarget(1, 1, blurOpts);
  const blurB = new THREE.WebGLRenderTarget(1, 1, blurOpts);
  const quadCam = new THREE.OrthographicCamera(-1, 1, 1, -1, 0, 1);
  const quad = new THREE.Mesh(new THREE.PlaneGeometry(2, 2));
  quad.frustumCulled = false;
  const fsScene = new THREE.Scene(); fsScene.add(quad);
  const blurMat = new THREE.ShaderMaterial({
    uniforms: { src: { value: null }, texel: { value: new THREE.Vector2() }, dir: { value: new THREE.Vector2() }, sigma: { value: 1 } },
    vertexShader: FS_VERT, fragmentShader: BLUR_FRAG, depthTest: false, depthWrite: false,
  });
  const lensMat = new THREE.ShaderMaterial({
    uniforms: {
      tScene: { value: sceneRT.texture }, tVeil: { value: blurB.texture }, res: { value: new THREE.Vector2() },
      ca: { value: p.ca }, veil: { value: p.veil }, vignette: { value: p.vignette },
      grain: { value: p.grain }, chroma: { value: p.chroma }, seed: { value: 0 },
      softTap: { value: new THREE.Vector2() },
      tDepth: { value: sceneRT.depthTexture }, clip: { value: new THREE.Vector2(0.1, 1000) },
      subject: { value: new THREE.Vector4(0, 0, 0, 1) }, subjectVeil: { value: 1 },
      subjectRim: { value: 0 },        // kylemodel change 7: outline rim width, device px (0 = off)
      clarity: { value: new THREE.Vector4(0, 0.8, 1.25, 24) },   // kylemodel change 11 (x = 0: off)
      clarityNear: { value: new THREE.Vector3(0, 0, 0) },
      sceneVeil: { value: 1 },         // kylemodel change 12 (1 = the original veil on the scenery)
    },
    vertexShader: FS_VERT, fragmentShader: LENS_FRAG, depthTest: false, depthWrite: false,
  });
  // kylemodel change 9: the portrait defocus (setDof); off = the lens reads the scene target as before
  const dofRT = new THREE.WebGLRenderTarget(1, 1, { colorSpace: THREE.SRGBColorSpace, depthBuffer: false });
  const dofMat = new THREE.ShaderMaterial({
    defines: { TAPS: 32 },
    uniforms: {
      tScene: { value: sceneRT.texture }, tDepth: { value: sceneRT.depthTexture }, res: { value: new THREE.Vector2() },
      clip: { value: new THREE.Vector2(0.1, 1000) }, dof: { value: new THREE.Vector4() },
    },
    vertexShader: FS_VERT, fragmentShader: DOF_FRAG, depthTest: false, depthWrite: false,
  });
  let dof = null;
  /** Portrait defocus (change 9): `angle` (rad) the coc radius at infinity; no blur up to `start` m behind the subject (view
   *  depth; the subject's depth defaults to 1.5 m without one), then the thin-lens-like ramp with exponent `gamma`; the coc
   *  is capped at `maxFrac` of the frame's short side; `taps` (8-64). setDof(null) turns it off. */
  function setDof(opts) {
    if (!opts) { dof = null; lensMat.uniforms.tScene.value = sceneRT.texture; return; }
    dof = { angle: 0.0003, start: 30, gamma: 1.3, taps: 16, maxFrac: 0.0016, ...opts };
    const taps = Math.max(8, Math.min(64, Math.round(dof.taps)));
    if (dofMat.defines.TAPS !== taps) { dofMat.defines.TAPS = taps; dofMat.needsUpdate = true; }
    lensMat.uniforms.tScene.value = dofRT.texture;
  }
  // kylemodel: the subject (a world point at the middle of the character) and its softness; null = off
  let subject = null;
  const subjectView = new THREE.Vector3();
  /** Subject-aware softness and veil (see the header): `point` (world) is the subject's middle, `soften` its
   *  softness (lens_soften units; at most the full softness), `veil` the share of the veiling glare it keeps (0-1),
   *  `radius` / `ramp` (m) the view-depth band around it that keeps them and the ramp to the full lens, `rim` (CSS px,
   *  0 = off) the width of the outline rim that takes the scenery's softness (change 7).
   *  setSubject(null) restores the uniform lens. */
  function setSubject(point, { soften = 0, veil = 1, radius = 0.35, ramp = 0.9, rim = 0 } = {}) {
    subject = point ? { point: point.clone(), soften: Math.max(0, +soften || 0), veil: Math.min(1, Math.max(0, Number.isFinite(+veil) ? +veil : 1)),
      radius: Math.max(0, radius), ramp: Math.max(1e-3, ramp), rim: Math.min(8, Math.max(0, +rim || 0)) } : null;
    const u = lensMat.uniforms.subject.value;
    const softRatio = subject && p.soften > 0 ? Math.min(1, subject.soften / p.soften) : 1;
    const veilShare = subject && p.veil > 0 ? subject.veil : 1;
    if (!subject || (softRatio >= 1 && veilShare >= 1)) u.set(0, 0, 0, 1);
    else u.set(0, subject.radius, subject.radius + subject.ramp, softRatio);
    lensMat.uniforms.subjectVeil.value = subject ? veilShare : 1;
    updateRim();
  }
  function updateRim() { lensMat.uniforms.subjectRim.value = subject ? subject.rim * renderer.getPixelRatio() : 0; }
  // kylemodel change 11: scenery clarity (see LENS_FRAG). The sky fade radius is `fade` x the veil blur's sigma.
  let clarity = null;
  function setClarity(opts) {
    clarity = opts ? { strength: 0.25, lo: 0.8, hi: 1.25, fade: 2, near: [0, 0, 0], ...opts } : null;
    updateClarity();
  }
  function updateClarity() {
    const u = lensMat.uniforms.clarity.value;
    if (!clarity) { u.x = 0; return; }
    lensMat.uniforms.clarityNear.value.set(clarity.near[0], clarity.near[1], clarity.near[2] ?? 0);
    u.set(clarity.strength, clarity.lo, clarity.hi, clarity.fade * blurMat.uniforms.sigma.value * 4);
  }
  const size = new THREE.Vector2();
  // screenDpr: the display's pixel ratio (for the canvas-upscale compensation); capture passes 1
  function resize(screenDpr = window.devicePixelRatio || 1) {
    renderer.getDrawingBufferSize(size);
    sceneRT.setSize(size.x, size.y);
    dofRT.setSize(size.x, size.y);
    dofMat.uniforms.res.value.copy(size);
    const qw = Math.max(1, Math.round(size.x / 4)), qh = Math.max(1, Math.round(size.y / 4));
    blurA.setSize(qw, qh); blurB.setSize(qw, qh);
    lensMat.uniforms.res.value.copy(size);
    // Blender: Gaussian of radius VEIL_RADIUS * width (sigma = radius / 3), here at quarter resolution
    blurMat.uniforms.sigma.value = Math.max(0.5, (p.radius * size.x) / 3 / 4);
    // when the browser upscales the canvas (devicePixelRatio above the 1.5 cap), that upscale already
    // softens: scale the strength down by the ratio
    const pr = renderer.getPixelRatio();
    lensMat.uniforms.softTap.value.copy(softKernel(p.soften * Math.min(1, pr / screenDpr), pr));
    updateRim();
    updateClarity();
  }
  function pass(mat, target) {
    quad.material = mat;
    renderer.setRenderTarget(target);
    renderer.render(fsScene, quadCam);
  }
  let frame = 0;
  function render(sceneToDraw, cam) {
    renderer.setRenderTarget(sceneRT);
    renderer.render(sceneToDraw, cam);
    if (subject) {     // kylemodel: the subject's view depth from this frame's camera (render() updated its matrices)
      lensMat.uniforms.clip.value.set(cam.near, cam.far);
      lensMat.uniforms.subject.value.x = -subjectView.copy(subject.point).applyMatrix4(cam.matrixWorldInverse).z;
    }
    if (dof) {         // kylemodel change 9: the portrait defocus, into dofRT (the lens reads it)
      const pxPerRad = 0.5 * size.y * cam.projectionMatrix.elements[5] * (cam.view?.enabled ? cam.view.fullHeight / cam.view.height : 1);
      const subjZ = subject ? -subjectView.copy(subject.point).applyMatrix4(cam.matrixWorldInverse).z : 1.5;
      // capped at maxFrac of the frame's short side: a tall phone frame packs more pixels per degree, and its small
      // houses lost too much detail at the full optical blur (blind judges, round 1)
      const coc = Math.min(dof.angle * pxPerRad, (dof.maxFrac ?? Infinity) * Math.min(size.x, size.y));
      dofMat.uniforms.clip.value.set(cam.near, cam.far);
      dofMat.uniforms.dof.value.set(coc, subjZ + dof.start, dof.gamma, Math.ceil(coc + 1));
      pass(dofMat, dofRT);
    }
    const u = blurMat.uniforms;
    u.texel.value.set(1 / blurA.width, 1 / blurA.height);
    u.src.value = sceneRT.texture; u.dir.value.set(1, 0); pass(blurMat, blurA);   // downsample + blur x
    u.src.value = blurA.texture; u.dir.value.set(0, 1); pass(blurMat, blurB);     // blur y
    lensMat.uniforms.seed.value = (frame++ % 997) + 0.5;
    pass(lensMat, null);
  }
  resize();
  return {
    render, resize, setSubject, setDof, setClarity, params: p,
    /** kylemodel change 12: the share of the veiling glare the scenery keeps (the sky keeps all of it; 1 = original). */
    setSceneVeil: (v) => { lensMat.uniforms.sceneVeil.value = Math.min(1, Math.max(0, Number.isFinite(+v) ? +v : 1)); }, uniforms: lensMat.uniforms, targets: { sceneRT, blurA, blurB, dofRT },
    get dof() { return dof ? { ...dof } : null; },
    get clarity() { return clarity ? { ...clarity } : null; },
    get subject() { return subject ? { ...subject, point: subject.point.clone() } : null; },
  };
}

// ------------------------------------------------------------------ loader
/**
 * Load the sunset environment into `scene` and light it like sunset-environment/web/main.js:
 * PMREM image-based light rendered from the sky dome (light balance, Earth's shadow, zenith gain,
 * straw ground), the height-thinned aerial haze, the lens post, foliage alpha-to-coverage and
 * anisotropy, and the looping wind clips. Sets scene.environment / scene.fog /
 * scene.environmentIntensity. The GLB's own camera (the website hero view) is returned, not used.
 * kylemodel: with { attach: false } the scene is left untouched until env.attach() (see the header).
 *
 * @returns {Promise<{gltf, dome, camera, lens, mixer, extras, info, attached, attach(), update(dt), render(scene, camera), setTime(t)}>}
 */
export async function loadEnvironment(renderer, scene, url = ENV_URL_DEFAULT, { haze = true, lens: lensOn = true, onProgress, attach: attachNow = true, sky: skyOpt = null, tint: tintOn = false, hazeValley = null, onLighting } = {}) {
  installHazeChunks();    // main.js installs these at module load, before anything compiles
  const loader = new GLTFLoader().setMeshoptDecoder(MeshoptDecoder);
  const gltf = await loader.loadAsync(url, onProgress);
  // kylemodel: what the original applies to the scene at once, applied by attach()
  const sceneState = { environment: null, fog: null, environmentIntensity: null };
  let dome = null;
  let detail = null;
  let makeIBL = null;
  let buildProbe = null;           // kylemodel change 8: the probe at a gain, as a PMREM render target (one generator kept)
  gltf.scene.traverse((o) => {
    if (!o.isMesh) return;
    const label = `${o.name} ${o.parent?.name || ''}`;
    if (/sky[_ ]dome/i.test(label)) {
      dome = o;
      o.material.depthWrite = false;
      o.material.fog = false;
      o.renderOrder = -1;
      o.frustumCulled = false;
    } else if (/sky[_ ]detail/i.test(label)) {
      // v4: high-resolution sky patch over the viewable band, drawn just after the dome
      detail = o;
      o.material.depthWrite = false;
      o.material.fog = false;
      o.renderOrder = -0.5;
      o.frustumCulled = false;
      if (o.material.map) o.material.map.anisotropy = Math.min(4, renderer.capabilities.getMaxAnisotropy());
    } else {
      o.frustumCulled = true;
      // alpha-tested foliage/cover: keep crisp, anti-aliased cut-outs
      if (o.material.alphaTest > 0) {
        o.material.alphaToCoverage = true;
        // Mipmapped alpha erodes thin cards at a distance (see-through crowns, thinned
        // straw); a lower cut-off keeps the coverage Cycles shows.
        if (o.material.name === 'Foliage') o.material.alphaTest = 0.32;
        if (o.material.name === 'Ground cover') o.material.alphaTest = 0.3;
      }
      // Ground seen at grazing angles (lot, road, field) smears without anisotropic filtering.
      for (const key of ['map', 'normalMap']) {
        const tex = o.material[key];
        if (tex) tex.anisotropy = Math.min(8, renderer.capabilities.getMaxAnisotropy());
      }
    }
  });
  if (dome) {
    // Image-based lighting from the dome itself (works with its custom UV mapping).
    // Lighting-only version of the sky, identical to Blender's world: the per-channel
    // "Light balance" gain, and the Earth's-shadow band behind the viewer (the visible
    // dome mirrors the sunset side, but the real sky opposite the afterglow is cool).
    const skyScene = new THREE.Scene();
    const ud = dome.userData;
    const v3 = (a, d) => new THREE.Vector3(...(a || d));
    const es = ud.earth_shadow || [[0.26, 0.29, 0.44], [0.45, 0.42, 0.52]];
    const domeMat = new THREE.ShaderMaterial({
      side: THREE.DoubleSide,
      uniforms: {
        map: { value: dome.material.map },
        gain: { value: v3(ud.environment_gain, [1, 1, 1]) },
        c0: { value: v3(es[0]) }, c1: { value: v3(es[1]) },
        zenith: { value: v3(ud.zenith_gain, [1, 1, 1]) },
      },
      vertexShader: /* glsl */`
        varying vec2 vUv; varying vec3 vDir;
        void main() {
          vUv = uv;
          vec4 wp = modelMatrix * vec4(position, 1.0);
          vDir = wp.xyz;
          gl_Position = projectionMatrix * viewMatrix * wp;
        }`,
      fragmentShader: /* glsl */`
        uniform sampler2D map; uniform vec3 gain, c0, c1, zenith;
        varying vec2 vUv; varying vec3 vDir;
        void main() {
          vec3 d = normalize(vDir);
          float az = degrees(atan(d.x, -d.z));          // 0 = view direction (Blender +Y)
          float el = degrees(asin(clamp(d.y, -1.0, 1.0)));
          vec3 f = mix(c0, c1, smoothstep(5.0, 8.0, el));
          f = mix(f, vec3(1.0), smoothstep(18.0, 45.0, el));
          vec3 g = mix(vec3(1.0), f, smoothstep(80.0, 150.0, abs(az)));
          g *= mix(vec3(1.0), zenith, smoothstep(25.0, 60.0, el));
          gl_FragColor = vec4(texture2D(map, vUv).rgb * g * gain, 1.0);
        }`,
    });
    const domeCopy = new THREE.Mesh(dome.geometry, domeMat);
    dome.updateWorldMatrix(true, false);
    domeCopy.applyMatrix4(dome.matrixWorld);
    skyScene.add(domeCopy);
    // Lower hemisphere: the lit straw ground (lot, field, dry hills) as Cycles sees it from
    // canopies and walls. A darker mauve here made web foliage ~9 levels bluer than Cycles.
    const ground = new THREE.Mesh(new THREE.CircleGeometry(5000, 48),
      new THREE.MeshBasicMaterial({ color: new THREE.Color().setRGB(ud.ground_srgb?.[0] ?? 0.34, ud.ground_srgb?.[1] ?? 0.26, ud.ground_srgb?.[2] ?? 0.2, THREE.SRGBColorSpace) }));
    ground.rotation.x = -Math.PI / 2; ground.position.y = -2;
    skyScene.add(ground);
    const pmrem = new THREE.PMREMGenerator(renderer);
    sceneState.environment = pmrem.fromScene(skyScene, 0, 0.5, 20000).texture;
    if (!tintOn) pmrem.dispose();     // kylemodel change 8: with the tint it is kept for buildProbe (its programs stay compiled)
    // kylemodel: the same sky probe at another per-channel gain (the character's "subject light")
    const baseGain = domeMat.uniforms.gain.value.clone();
    const baseGround = ground.material.color.clone();
    makeIBL = (mult = [1, 1, 1]) => {
      domeMat.uniforms.gain.value.set(baseGain.x * mult[0], baseGain.y * mult[1], baseGain.z * mult[2]);
      ground.material.color.setRGB(baseGround.r * mult[0], baseGround.g * mult[1], baseGround.b * mult[2]);
      const gen = new THREE.PMREMGenerator(renderer);
      const tex = gen.fromScene(skyScene, 0, 0.5, 20000).texture;
      gen.dispose();
      domeMat.uniforms.gain.value.copy(baseGain);
      ground.material.color.copy(baseGround);
      return tex;
    };
    if (tintOn) {
      // kylemodel change 8: makeIBL with one generator kept for the tint's rebuilds (the one that made the scene's light
      // above: its programs and source target stay, so the first colour pick compiles nothing)
      const gen = pmrem;
      buildProbe = (mult) => {
        domeMat.uniforms.gain.value.set(baseGain.x * mult[0], baseGain.y * mult[1], baseGain.z * mult[2]);
        ground.material.color.setRGB(baseGround.r * mult[0], baseGround.g * mult[1], baseGround.b * mult[2]);
        try {
          return gen.fromScene(skyScene, 0, 0.5, 20000);
        } finally {
          domeMat.uniforms.gain.value.copy(baseGain);
          ground.material.color.copy(baseGround);
        }
      };
    }
  }
  // Distance haze, same numbers as Blender's "Aerial haze" compositor group.
  const hz = dome?.userData || {};
  let hazeOn = false;
  if (hz.haze_far && haze) {
    const [r, g, b] = hz.haze_color_srgb;
    const color = new THREE.Color().setRGB(r, g, b, THREE.SRGBColorSpace);
    if (hz.haze_scale) {   // set before the first frame compiles any material
      THREE.ShaderChunk.fog_fragment = hazeFragment(hz.haze_max, hz.haze_hscale, hz.haze_z0 ?? 0, hazeValley);   // change 10: hazeValley
      sceneState.fog = new THREE.Fog(color, hz.haze_near, hz.haze_scale);
    } else {
      sceneState.fog = new THREE.Fog(color, hz.haze_near, hz.haze_far);
    }
    hazeOn = true;
  }
  if (hz.environment_intensity) sceneState.environmentIntensity = hz.environment_intensity;
  const lens = hz.lens_veil !== undefined && lensOn ? makeLens(renderer, hz) : null;
  const camera = gltf.cameras[0] || null;
  // kylemodel: the animated sky (after the lighting probe above, which reads the dome's texture, not its material)
  const sky = skyOpt && dome ? createAnimatedSky(dome, detail, skyOpt === true ? {} : skyOpt) : null;

  let mixer = null;
  if (gltf.animations.length) {
    mixer = new THREE.AnimationMixer(gltf.scene);
    for (const clip of gltf.animations) mixer.clipAction(clip).play();
  }
  const info = {
    url, version: hz.haze_hscale !== undefined ? 'v4+' : 'v3-',
    dome: dome?.name || null, ibl: !!dome, haze: hazeOn, lens: !!lens, sky: !!sky,
    clips: gltf.animations.map((a) => a.name), extras: { ...hz },
  };
  let attached = false;
  /** Put the environment into the scene (the original's scene mutations, in its order); idempotent. */
  function attach() {
    if (attached) return;
    attached = true;
    scene.add(gltf.scene);
    if (sceneState.environment) scene.environment = sceneState.environment;
    if (sceneState.fog) scene.fog = sceneState.fog;
    if (sceneState.environmentIntensity) scene.environmentIntensity = sceneState.environmentIntensity;
  }
  if (attachNow) attach();

  // kylemodel change 8: the sky's colour (sky_tint.js). The visible sky's materials are patched after the animated sky's; the
  // SkyTint writes uniforms and haze together. main.js adds Kyle's light as another slot.
  let tint = null;
  if (tintOn && dome && buildProbe) {
    const anchor = measureSkyAnchor(detail || dome);
    const skyUniforms = makeTintUniforms();
    for (const m of [dome.material, detail?.material]) if (m) patchSkyMaterial(m, skyUniforms);
    const fogBase = sceneState.fog ? sceneState.fog.color.clone() : null;     // linear
    const fogNight = new THREE.Color(0x293852);
    const fogCloudy = new THREE.Color(0xb6c9db);
    const fogClear = new THREE.Color(0xabc9e7);
    const fogTint = new THREE.Color();
    const baseIntensity = sceneState.environmentIntensity ?? scene.environmentIntensity ?? 1;
    const controller = new SkyTint({
      anchor,
      applySky: (p) => {
        writeTintUniforms(skyUniforms, p);
        const night = p.night ?? 0;
        const ambient = daylight(night);
        const dayShare = skyUniforms.kmTintN.value.z;
        sky?.uniforms.uTwilight.value.set(p.sunset ?? 0, night, p.overcast ?? 0, p.clear ?? 0);
        // Fade the entire indirect sky contribution, including reflections.
        sceneState.environmentIntensity = baseIntensity * (0.041 + (0.959 + 0.68 * dayShare) * ambient);
        if (attached) scene.environmentIntensity = sceneState.environmentIntensity;
        if (fogBase) {
          const c = p.on ? gradeLinear([fogBase.r, fogBase.g, fogBase.b], p, 0) : [fogBase.r, fogBase.g, fogBase.b];
          // Scatter a small share of the selected sky colour in the valley.
          const skyLight = skyUniforms.kmDayTint.value;
          fogTint.copy(fogClear).lerp(fogCloudy, skyLight.w);
          fogTint.r *= 1 + 0.28 * (skyLight.x - 1);
          fogTint.g *= 1 + 0.28 * (skyLight.y - 1);
          fogTint.b *= 1 + 0.28 * (skyLight.z - 1);
          sceneState.fog.color.setRGB(c[0], c[1], c[2]).lerp(fogTint, dayShare).lerp(fogNight, 1 - ambient);
        }
        onLighting?.(p);
      },
    });
    const sceneSlot = sceneState.environment ? controller.addLight(new LightSlot({
      name: 'scenery', ref: LIGHT.refScene, sunsetStrength: 0.48, dayStrength: 0.24,
      nightBalance: LIGHT.nightScene, dayBalance: LIGHT.dayScene,
      original: { texture: sceneState.environment, scale: baseIntensity },
      build: buildProbe,
      apply: (tex) => {
        sceneState.environment = tex;
        if (attached) scene.environment = tex;
      },
    })) : null;
    tint = { tint: controller, anchor, buildProbe, sceneSlot, skyUniforms };
  }

  /** kylemodel (round 3): get the environment ready to draw before attach(), a slice at a time, so that its first
   *  frame does not freeze the page. Its shaders, and those of `also` (objects already in the scene that attach()
   *  puts in its haze: the character), compile in the background (KHR_parallel_shader_compile) as render() will
   *  draw them: the environment's fog and light, into the lens target (or the canvas). step() uploads its textures
   *  (renderer.initTexture), then, once the shaders are in, its meshes' buffers: each mesh is drawn once with the
   *  camera into a zero-size scissor of that same target (nothing is drawn; what the camera sees uploads, as in a
   *  first frame). The call that starts the compiles uploads nothing; then at least one item per call, up to
   *  budgetMs. step() returns true when everything is in; nothing it does changes a frame. */
  function warmUp(cam, also = [], { budgetMs = 4, compileTimeoutMs = 4000 } = {}) {
    const t0 = performance.now();
    const stage = new THREE.Scene();            // the light and haze attach() gives the scene (attach() moves gltf.scene)
    stage.fog = sceneState.fog;
    stage.environment = sceneState.environment;
    if (sceneState.environmentIntensity) stage.environmentIntensity = sceneState.environmentIntensity;
    if (!attached) stage.add(gltf.scene);
    const out = lens ? lens.targets.sceneRT : null;        // the output colour space is part of a program
    let compiled = false;
    const compileDone = () => { compiled = true; };
    const prev = renderer.getRenderTarget();
    try {
      renderer.setRenderTarget(out);
      Promise.all([gltf.scene, ...also].map((o) => renderer.compileAsync(o, cam, stage))).then(compileDone, compileDone);
    } catch (err) {
      compileDone();
      console.warn(`environment: shaders not precompiled (${err?.message || err})`);
    } finally {
      renderer.setRenderTarget(prev);
    }
    setTimeout(compileDone, compileTimeoutMs);  // never wait on it for long: the first frame compiles what is left
    const tex = textures();
    const meshes = [];
    gltf.scene.traverse((o) => { if (o.isMesh) meshes.push(o); });
    const LAYER = 31, wcam = cam.clone();
    wcam.layers.set(LAYER);
    const stats = { textures: tex.length, meshes: meshes.length, ms: null };
    let first = true;                           // the frame that started the compiles uploads nothing
    function drawOnce(m) {
      const autoClear = renderer.autoClear, prevTarget = renderer.getRenderTarget();
      const scissor = new THREE.Vector4(), scissorTest = renderer.getScissorTest();
      const rtScissor = out ? out.scissor.clone() : null, rtScissorTest = out ? out.scissorTest : false;
      m.layers.enable(LAYER);
      renderer.autoClear = false;
      if (out) { out.scissor.set(0, 0, 0, 0); out.scissorTest = true; } else { renderer.getScissor(scissor); renderer.setScissor(0, 0, 0, 0); renderer.setScissorTest(true); }
      try {
        renderer.setRenderTarget(out);
        renderer.render(attached ? scene : stage, wcam);
      } finally {
        m.layers.disable(LAYER);
        renderer.autoClear = autoClear;
        if (out) { out.scissor.copy(rtScissor); out.scissorTest = rtScissorTest; } else { renderer.setScissor(scissor); renderer.setScissorTest(scissorTest); }
        renderer.setRenderTarget(prevTarget);
      }
    }
    return {
      stats,
      /** (loading screen) items still to upload; stats.textures + stats.meshes at the start */
      get left() { return tex.length + meshes.length; },
      step() {
        if (stats.ms !== null) return true;
        if (first) { first = false; return false; }
        const ts = performance.now();
        do {
          if (tex.length) renderer.initTexture(tex.shift());
          else if (!compiled) return false;              // the meshes wait for their shaders
          else if (meshes.length) drawOnce(meshes.shift());
          if (!tex.length && !meshes.length) { stats.ms = Math.round(performance.now() - t0); return true; }
        } while (performance.now() - ts < budgetMs);
        return false;
      },
    };
  }
  /** kylemodel: every texture the environment's materials use (to upload ahead of attach()). */
  function textures() {
    const out = new Set();
    gltf.scene.traverse((o) => {
      if (!o.isMesh) return;
      for (const m of Array.isArray(o.material) ? o.material : [o.material]) {
        if (!m) continue;
        for (const v of Object.values(m)) if (v?.isTexture) out.add(v);
        if (m.uniforms) for (const u of Object.values(m.uniforms)) if (u?.value?.isTexture) out.add(u.value);
      }
    });
    return [...out];
  }
  info.tint = !!tint;
  return {
    gltf, dome, camera, lens, mixer, sky, tint, extras: hz, info, attach, warmUp, textures,
    get attached() { return attached; },
    /** PMREM of the environment's (untinted) sky light x a per-channel multiplier (null without a dome). */
    makeIBL: (mult) => (makeIBL ? makeIBL(mult) : null),
    update(dt) { mixer?.update(dt); sky?.update(dt); tint?.tint.update(dt); },
    setTime(t) { mixer?.setTime(t); sky?.setTime(t); },
    render(sceneToDraw, cam) {
      if (lens) lens.render(sceneToDraw, cam); else { renderer.setRenderTarget(null); renderer.render(sceneToDraw, cam); }
    },
  };
}
