// Kyle's sky shadows (2026-12-04, web port stage B: the live shadow pass). LIVE ONLY: main.js imports this module
// dynamically, never under ?capture unless ?shadows is given, and not at all with ?noshadows.
//
//   import { KyleShadows, shadowTier } from './kyle_shadows.js';
//   const ks = new KyleShadows({ character, renderer, photo, tier }).install();  // after prepareCharacter (+ breeze, strands)
//   ks.update();             // each frame, after the pose, before the render (re-renders the pose's maps only when it moved)
//                            // live, a new pose atlas fades in over P.blendFrames frames (no pop); the next waits for it
//   ks.update(true);         // force (stills: harnesses pose, then force)
//   ks.addCaster(obj, { makeDepthMaterial: () => material, visible: () => bool })   // extra casters (the strand hair)
//   ks.strength = 0..1 (the whole pass); ks.absolute = 0..1 (variant B); ks.debug = 0..; ks.enabled; ks.dispose()
//
// Why: Kyle is lit by an image-based light only (no occlusion, no shadow maps), and his skin / hair / fleece textures are
// the photo, so they already carry the photo's shading. An absolute occlusion term would darken them twice. This module
// multiplies only his INDIRECT light (three's reflectedLight.indirectDiffuse / indirectSpecular, after aomap_fragment) by
//   ratio = V(current pose) / V(rest pose)
// where V is the sky visibility of the fragment: depth maps of Kyle's own geometry from N directions sampled from the
// subject light (the sky dome x ENV_LIGHT_GAIN, weighted k-means: build/verify/port/shadows/skydirs.mjs), cosine weighted,
// 2x2 bilinear-compare taps with a receiver-plane depth bias (analytic plane slope per ortho light), plus the ground's
// share (never occluded: the bust is open at the hem). The rest-pose visibility is looked up at the fragment's REST
// position (its skinned position under a snapshot of the rest pose's bone matrices, the same skinning code) in maps
// rendered once in the rest pose. |Vc - Vr| below a dead zone counts as no change, so at rest the ratio is exactly 1 (the
// rest stills are byte-identical) and only the CHANGE of occlusion as the head turns shows.
// The face (Skin above the jaw line, in front of the ears) is masked to 1; Eye and Lashes are not receivers. (Fix pass:) all
// of Skin (neck, jaw, ears, scalp) may only darken in the live views (SHADOWS.skin.rel, min(1, ratio)): shadows show on the
// hair, the strands, the clothes and the neck; Skin takes variant B only from SHADOWS.skin.from deg (orbit / ?inspect views).
//
// Variant B (absolute occlusion on what the photo never saw): on texels the photo did not see at rest (normal turned away
// from the photo camera, or hidden from it in a rest depth tile rendered from the photo camera with the GLB's own hair),
// the ratio is blended toward an absolute term: lift + (1 - lift) Vc on skin (neck sides / back, scalp, the back of the
// ears), and min(1, Vc / bakedAO) on the fleece and tee (their COLOR_0 already holds the build's Cycles AO: only the
// occlusion beyond it darkens). It fades in with the angle between the current view ray and the photo camera's, measured
// in the HEAD's frame for head-skinned materials and in the CHEST's frame for the clothes (b.from..b.to deg): 0 at the
// photo framing, the desk / phone framings and the look-around (the camera never moves), ramping in for large turns and
// the ?inspect orbit.
//
// Cost control: the current pose's atlas is re-rendered only when a body bone moved more than poseEps (bone matrices x a
// lever), the rest atlas once (again when the casters change). Tiers: 'high' 8 directions x 512 px tiles, 'low' (coarse
// pointer / phones) 5 directions x 384 px, the pose threshold doubled.
//
// Ears: the hair shell carries the photo's ear (and the forehead skin) where it lies over them; as a caster it would shade
// the ear as if hair covered it. The shell casts only where its texel is hair-dark (linear luminance < shellHairLum) and
// outside the ear ellipsoids.
// Stage A / B logs: build/verify/port/shadows/STATUS.md.
import * as THREE from 'three';

// sky lobes (three.js world, unit) and their share of the upper hemisphere's flux: skydirs.mjs 8 / 5
const DIRS8 = [
  [0.4041, 0.9132, 0.0523, 0.1476], [-0.2326, 0.8842, -0.4052, 0.1455], [-0.4078, 0.803, 0.4346, 0.1396],
  [0.5049, 0.3948, -0.7676, 0.1331], [-0.9412, 0.3379, 0.0059, 0.1159], [-0.4405, 0.2934, -0.8485, 0.1109],
  [0.192, 0.519, 0.8329, 0.104], [0.9437, 0.321, 0.0799, 0.1034],
];
const DIRS5 = [
  [-0.1348, 0.9845, 0.1119, 0.2232], [-0.2209, 0.4994, -0.8377, 0.2188], [0.7811, 0.5127, -0.3565, 0.2156],
  [-0.8974, 0.4315, 0.0924, 0.1725], [0.3672, 0.59, 0.7191, 0.1699],
];
// the ground's light (its flux is 0.1675 of the sky's): three lobes 40 deg below the horizon (front, and 120 deg either
// side), occluded by the hoodie / shoulders for the neck and under the chin; the low tier keeps it unoccluded (P.ground)
const GROUND3 = [
  [0.0000, -0.6428, 0.7660, 0.0558], [0.6634, -0.6428, -0.3830, 0.0558], [-0.6634, -0.6428, -0.3830, 0.0558],
];
export const SHADOW_TIERS = {
  high: { dirs: [...DIRS8, ...GROUND3], ground: 0, tile: 512, poseEps: 0.0004 },
  low: { dirs: DIRS5, tile: 384, poseEps: 0.0008 },
};

export const SHADOWS = {
  ground: 0.1675,                 // the ground's flux / the sky's (0.1435 of the whole sphere), never occluded
  center: [0.0, 1.53, 0.0],       // the maps' centre (character model space, m) and half extent
  radius: 0.36,
  depth: 1.2,                     // light cameras sit this far from the centre (near/far span 2x)
  pcf: 0.006,                     // PCF tap offset (m) at the receiver: 2x2 bilinear-compare taps at +-pcf/2
  bias: 0.003,                    // depth bias (m)
  offset: 0.004,                  // normal offset (m)
  hairOffset: 0.015,              // hair cards: normal offset (m), no cosine weighting (their normals are not surfaces)
  eps: 0.10,                      // ratio = (Vc + eps) / (Vr + eps): no blow-up where the rest view is fully occluded
  gainMax: 1.5,
  dead: 0.004,                    // |Vc - Vr| below this is no change (rest-lookup round-off at depth edges)
  lever: 0.2,                     // pose signature: bone rotation x this (m) + translation, vs poseEps (m)
  blendFrames: 4,                 // live: a new pose atlas fades in over this many frames (no pop when it replaces the last);
                                  // the next one waits for the fade (at most one atlas render per blendFrames frames)
  // the face mask (character model space): Skin above the jaw line and in front of the ears is left exactly as built
  jaw: { y: 1.545, z: 0.090, slope: 0.5, soft: 0.012 },   // line y = jaw.y + slope * (jaw.z - z); 1 at and above it
  front: { z: -0.015, soft: 0.020 },                      // 1 in front of z (behind the ears: ear centre z -0.003)
  ear: { c: [0.088, 1.632, -0.003], r: [0.026, 0.036, 0.032], inflate: 1.10 },
  fringeZ: 0.045,                 // debug regions: hair in front of this (rest z) is the fringe
  photoBias: 0.0008,              // variant B: depth bias of the photo tile (window depth; ~0.31 per m at 1.4 m)
  shellHairLum: 0.045,            // the shell casts where its texel's linear luminance is below this (hair, not ear / skin)
  shellEarInflate: 1.25,          // ... and outside the ear ellipsoids x this
  // variant B: fade in by the view angle (deg) from the photo direction, in the head's / chest's frame
  b: { from: 12, to: 40, lift: 0.15, aoEps: 0.05, seenLo: 0.0, seenHi: 0.35, seenSpread: 2.5, neck: 0.7 },   // seenSpread: photo-tile texels; neck: see GLSL_F_APPLY
  // (fix pass 2026-12-04) the photo-textured Skin (neck, jaw, ears, scalp): its texture holds the photo's own shading (the jaw's
  // shadow on the throat, the creases). The relative term lifted that baked jaw shadow as the head turned (a pale band over
  // the throat, the creases brought out) and changed the jaw contour's shading at every live pose. rel: the share of the
  // relative term Skin takes, darkening only (min(1, ratio)); 0 = Skin keeps today's shading wherever the live view goes
  // (the face rule; 1 brings the neck's darkening back as the one-parameter decision). from: variant B's start (deg) in the
  // head's frame (Skin is its only variant-B material there), past the live range (head turns +-18 give ~19 deg there).
  // (final 2026-12-04) rel 1: the neck / under-jaw darkens as the head turns or dips (darken only: no pale band, no lifted
  // creases); the face itself stays masked to 1, so forehead / eyes / nose / mouth are unchanged at every pose.
  skin: { rel: 1, from: 28 },
};

const REGION = { face: 1, neck: 2, ear: 3, scalp: 4, fleece: 5, tee: 6, cords: 7, hair: 8, fringe: 9, eye: 10 };
const MATERIAL_REGION = {
  Skin: REGION.neck, 'Hoodie fleece': REGION.fleece, Tee: REGION.tee, Drawstring: REGION.cords, Metal: REGION.cords,
  Hair: REGION.hair, 'Hair shell': REGION.hair, 'Hair cap': REGION.hair, Eye: REGION.eye,
};
// variant B mode per region: 1 absolute (lifted), 2 absolute over the baked vertex AO
const B_MODE = { [REGION.neck]: 1, [REGION.fleece]: 2, [REGION.tee]: 2 };
const HEAD_FRAME = new Set([REGION.neck, REGION.hair, REGION.eye]);
const NOT_CASTERS = ['Lashes'];
const GLB_HAIR = ['Hair', 'Hair shell', 'Hair cap'];
const SIG_BONES = ['root', 'spine', 'chest', 'neck', 'head', 'jaw', 'shoulderL', 'shoulderR', 'upperArmL', 'upperArmR'];

/** 'high' | 'low' | 'off' for this device (URL override first: ?shadows=high|low). */
export function shadowTier(renderer, override = null) {
  if (override === 'high' || override === 'low' || override === 'off') return override;
  if (!renderer.capabilities.isWebGL2) return 'off';
  const coarse = typeof matchMedia === 'function' && matchMedia('(pointer: coarse)').matches;
  const small = Math.min(screen?.width || 9999, screen?.height || 9999) < 600;
  return coarse || small ? 'low' : 'high';
}

const maxDiff = (a, b) => { let m = 0; for (let i = 0; i < a.length; i++) m = Math.max(m, Math.abs(a[i] - b[i])); return m; };

function replaceOrThrow(src, anchor, text, what) {
  if (!src.includes(anchor)) throw new Error(`kyle_shadows: anchor ${anchor} missing in ${what}`);
  return src.replace(anchor, text);
}

function glslVertPars() {
  return /* glsl */`
uniform highp sampler2D kmShRestBones;
varying vec3 vKmShCur;
varying vec3 vKmShRest;
varying vec3 vKmShNc;
varying vec3 vKmShNr;
#ifdef USE_SKINNING
mat4 kmShRB( const in float i ) {
	int size = textureSize( kmShRestBones, 0 ).x;
	int j = int( i ) * 4;
	int x = j % size;
	int y = j / size;
	vec4 v1 = texelFetch( kmShRestBones, ivec2( x, y ), 0 );
	vec4 v2 = texelFetch( kmShRestBones, ivec2( x + 1, y ), 0 );
	vec4 v3 = texelFetch( kmShRestBones, ivec2( x + 2, y ), 0 );
	vec4 v4 = texelFetch( kmShRestBones, ivec2( x + 3, y ), 0 );
	return mat4( v1, v2, v3, v4 );
}
#endif
`;
}

// the rest position: the same skinning as three's skinning_vertex, with the rest pose's bone matrices
const GLSL_V_REST = /* glsl */`
#ifdef USE_SKINNING
	mat4 kmShX = kmShRB( skinIndex.x );
	mat4 kmShY = kmShRB( skinIndex.y );
	mat4 kmShZ = kmShRB( skinIndex.z );
	mat4 kmShW = kmShRB( skinIndex.w );
	vec4 kmShSV = bindMatrix * vec4( kmShPre, 1.0 );
	vec4 kmShSk = vec4( 0.0 );
	kmShSk += kmShX * kmShSV * skinWeight.x;
	kmShSk += kmShY * kmShSV * skinWeight.y;
	kmShSk += kmShZ * kmShSV * skinWeight.z;
	kmShSk += kmShW * kmShSV * skinWeight.w;
	vec3 kmShRT = ( bindMatrixInverse * kmShSk ).xyz;
	mat4 kmShSM = mat4( 0.0 );
	kmShSM += skinWeight.x * kmShX;
	kmShSM += skinWeight.y * kmShY;
	kmShSM += skinWeight.z * kmShZ;
	kmShSM += skinWeight.w * kmShW;
	kmShSM = bindMatrixInverse * kmShSM * bindMatrix;
	vec3 kmShRN = ( kmShSM * vec4( kmShN0, 0.0 ) ).xyz;
#else
	vec3 kmShRT = kmShPre;
	vec3 kmShRN = kmShN0;
#endif
	vKmShRest = ( modelMatrix * vec4( kmShRT, 1.0 ) ).xyz;
	vKmShCur = ( modelMatrix * vec4( transformed, 1.0 ) ).xyz;
	vKmShNr = mat3( modelMatrix ) * kmShRN;
	vKmShNc = mat3( modelMatrix ) * objectNormal;
`;

function glslFragPars(n) {
  return /* glsl */`
#define KM_SH_N ${n}
varying vec3 vKmShCur;
varying vec3 vKmShRest;
varying vec3 vKmShNc;
varying vec3 vKmShNr;
uniform int kmShDebug;
uniform vec4 kmShM;              // region id, cosine weighting (0/1), normal offset (m), variant-B mode (0 / 1 abs / 2 over AO)
uniform float kmShFade;          // variant B's view-angle fade x absolute (set per draw)
uniform mat4 kmShRootInv;
uniform vec4 kmShJaw;            // y, z, slope, soft
uniform vec4 kmShFront;          // z, soft
uniform vec4 kmShEarC;           // centre xyz, inflate
uniform vec4 kmShEarR;           // radii xyz, fringe z
#ifdef KM_SH_HAIRFACE
uniform float kmShHairLum;
#endif
#ifdef KM_SH_RECEIVE
uniform sampler2DShadow kmShCurMap;
uniform sampler2DShadow kmShPrevMap;   // the pose atlas fading out (live), weight 1 - kmShBlend
uniform float kmShBlend;
uniform sampler2DShadow kmShRestMap;
uniform mat4 kmShVP[ KM_SH_N + 1 ];   // + the photo camera's tile (rest atlas only)
uniform vec4 kmShTile[ KM_SH_N + 1 ];
uniform vec4 kmShDirW[ KM_SH_N ];
uniform vec4 kmShP;              // eps, gainMax, strength, dead zone
uniform vec4 kmShQ;              // pcf step (tile uv), depth bias (depth units), ground share, photo-tile bias
uniform vec3 kmShPhotoPos;
uniform vec4 kmShB;              // lift, AO eps, seen lo, seen hi
uniform vec4 kmShB2;             // x: share of the absolute term on the photo-seen neck, y: SHADOWS.skin.rel
uniform vec3 kmShQ2;             // ortho half extent R (m), 2R / depth range, photo-tile tap spacing (uv)

// 2x2 bilinear compare taps at +-r/2; g: the receiver plane's depth slope per tile uv (receiver-plane bias, so the taps on a
// tilted surface do not shadow it)
float kmShPCF( sampler2DShadow S, vec4 tile, vec2 st, float z, vec2 g ) {
	float r = kmShQ.x * 0.5;
	vec2 lo = vec2( kmShQ.x ), hi = vec2( 1.0 - kmShQ.x );
	vec2 o0 = vec2( -r, -r ), o1 = vec2( r, -r ), o2 = vec2( -r, r ), o3 = vec2( r, r );
	float acc = textureLod( S, vec3( tile.xy + clamp( st + o0, lo, hi ) * tile.zw, z + dot( o0, g ) ), 0.0 );
	acc += textureLod( S, vec3( tile.xy + clamp( st + o1, lo, hi ) * tile.zw, z + dot( o1, g ) ), 0.0 );
	acc += textureLod( S, vec3( tile.xy + clamp( st + o2, lo, hi ) * tile.zw, z + dot( o2, g ) ), 0.0 );
	acc += textureLod( S, vec3( tile.xy + clamp( st + o3, lo, hi ) * tile.zw, z + dot( o3, g ) ), 0.0 );
	return acc * 0.25;
}

// sky visibility (0..1) of point P with normal N in the atlas S
float kmShVis( sampler2DShadow S, vec3 P, vec3 N ) {
	float acc = 0.0, tot = 0.0;
	for ( int i = 0; i < KM_SH_N; i ++ ) {
		vec3 L = kmShDirW[ i ].xyz;
		float c = dot( N, L );
		float w = kmShDirW[ i ].w * mix( 1.0, max( c, 0.0 ), kmShM.y );
		if ( w > 0.0 ) {
			mat4 M = kmShVP[ i ];
			vec3 Q = P + ( N + L ) * kmShM.z;
			vec3 s = ( M * vec4( Q, 1.0 ) ).xyz * 0.5 + 0.5;
			float v = 1.0;
			if ( all( greaterThan( s, vec3( 0.0 ) ) ) && all( lessThan( s, vec3( 1.0 ) ) ) ) {
				// ortho light: rows 0, 1 of VP are right / R and up / R; depth slope of the plane N per tile uv
				vec2 nru = vec2( dot( N, vec3( M[ 0 ][ 0 ], M[ 1 ][ 0 ], M[ 2 ][ 0 ] ) ), dot( N, vec3( M[ 0 ][ 1 ], M[ 1 ][ 1 ], M[ 2 ][ 1 ] ) ) );
				vec2 g = nru * kmShQ2.x / ( c >= 0.0 ? max( c, 0.25 ) : min( c, -0.25 ) ) * kmShQ2.y;
				v = kmShPCF( S, kmShTile[ i ], s.xy, s.z - kmShQ.y, g );
			}
			acc += w * v;
			tot += w;
		}
	}
	float gw = kmShQ.z * mix( 1.0, 0.5 * ( 1.0 - N.y ), kmShM.y );
	return ( acc + gw ) / max( tot + gw, 1e-6 );
}

// how much the photo saw this point at rest: facing its camera and not hidden in the rest photo tile, the tile's compare
// averaged over 3x3 taps kmShQ2.z apart (a few mm), so a hair silhouette or fold edge seen from the photo is a ramp on the
// receiver, not a line
float kmShSeen( vec3 P, vec3 N ) {
	float facing = smoothstep( kmShB.z, kmShB.w, dot( N, normalize( kmShPhotoPos - P ) ) );
	if ( facing <= 0.0 ) return 0.0;
	vec4 h = kmShVP[ KM_SH_N ] * vec4( P + N * 0.004, 1.0 );
	vec3 s = h.xyz / h.w * 0.5 + 0.5;
	if ( any( lessThanEqual( s, vec3( 0.0 ) ) ) || any( greaterThanEqual( s, vec3( 1.0 ) ) ) ) return facing;
	vec4 t = kmShTile[ KM_SH_N ];
	float d = kmShQ2.z, z = s.z - kmShQ.w, v = 0.0;
	for ( int x = -1; x <= 1; x ++ ) {
		for ( int y = -1; y <= 1; y ++ ) {
			v += textureLod( kmShRestMap, vec3( t.xy + clamp( s.xy + vec2( float( x ), float( y ) ) * d, 0.0, 1.0 ) * t.zw, z ), 0.0 );
		}
	}
	return facing * v / 9.0;
}
#endif

// 1 on the face (left exactly as built), 0 elsewhere; model-space rest position
float kmShEar( vec3 q ) {
	vec3 d = ( vec3( abs( q.x ), q.y, q.z ) - kmShEarC.xyz ) / ( kmShEarR.xyz * kmShEarC.w );
	return 1.0 - smoothstep( 0.85, 1.0, length( d ) );
}
float kmShFaceMask( vec3 q ) {
	float line = kmShJaw.x + kmShJaw.z * ( kmShJaw.y - q.z );
	float jaw = smoothstep( line - kmShJaw.w, line, q.y );
	float front = smoothstep( kmShFront.x - kmShFront.y, kmShFront.x, q.z );
	return jaw * front * ( 1.0 - kmShEar( q ) );
}
float kmShRegionId( vec3 q ) {
	int r = int( kmShM.x + 0.5 );
	if ( r == ${REGION.neck} ) {
		if ( kmShEar( q ) > 0.5 ) return ${REGION.ear}.0;
		if ( kmShFaceMask( q ) >= 0.999 ) return ${REGION.face}.0;
		float line = kmShJaw.x + kmShJaw.z * ( kmShJaw.y - q.z );
		return q.y < line ? ${REGION.neck}.0 : ${REGION.scalp}.0;
	}
	if ( r == ${REGION.hair} && q.z > kmShEarR.w ) return ${REGION.fringe}.0;
	return float( r );
}
vec3 kmShRegionColor( float id ) {
	int r = int( id + 0.5 );
	if ( r == ${REGION.face} ) return vec3( 1.0, 0.0, 0.0 );
	if ( r == ${REGION.neck} ) return vec3( 0.0, 1.0, 0.0 );
	if ( r == ${REGION.ear} ) return vec3( 0.0, 0.0, 1.0 );
	if ( r == ${REGION.scalp} ) return vec3( 0.0, 0.5, 0.0 );
	if ( r == ${REGION.fleece} ) return vec3( 1.0, 1.0, 0.0 );
	if ( r == ${REGION.tee} ) return vec3( 0.0, 1.0, 1.0 );
	if ( r == ${REGION.cords} ) return vec3( 1.0, 0.0, 1.0 );
	if ( r == ${REGION.hair} ) return vec3( 1.0, 1.0, 1.0 );
	if ( r == ${REGION.fringe} ) return vec3( 1.0, 0.5, 0.0 );
	return vec3( 0.5 );
}
`;
}

const GLSL_F_APPLY = /* glsl */`
	float kmShF = 1.0;
	float kmShVc = 1.0, kmShVr = 1.0, kmShSyn = 0.0;
	vec3 kmShQm = ( kmShRootInv * vec4( vKmShRest, 1.0 ) ).xyz;
	float kmShFace = kmShM.x == ${REGION.neck}.0 ? kmShFaceMask( kmShQm ) : 0.0;
#ifdef KM_SH_HAIRFACE
	// the GLB hair carries the photo's skin where it lies over the forehead / temples (the shell in front views): those
	// texels are the face too, left as built (hair-dark texels keep their shading)
	kmShFace = kmShFaceMask( kmShQm ) * smoothstep( 0.5 * kmShHairLum, kmShHairLum, dot( diffuseColor.rgb, vec3( 0.2126, 0.7152, 0.0722 ) ) );
#endif
#ifdef KM_SH_RECEIVE
	// (fix pass) Skin outside variant B with rel 0: exactly as built (no lookups)
	bool kmShSkin = kmShM.x == ${REGION.neck}.0;
	if ( kmShP.z > 0.0 && kmShFace < 1.0 && !( kmShSkin && kmShB2.y <= 0.0 && kmShFade <= 0.0 ) ) {
		vec3 kmShNcn = normalize( vKmShNc ) * faceDirection;
		vec3 kmShNrn = normalize( vKmShNr ) * faceDirection;
		kmShVc = kmShVis( kmShCurMap, vKmShCur, kmShNcn );
		if ( kmShBlend < 1.0 ) kmShVc = mix( kmShVis( kmShPrevMap, vKmShCur, kmShNcn ), kmShVc, kmShBlend );
		kmShVr = kmShVis( kmShRestMap, vKmShRest, kmShNrn );
		// dead zone: the rest lookup is the same skinning with a snapshot of the rest bones (equal to < 1 um), but the compare
		// taps' sub-texel weights can still differ by a quantum at depth edges
		float kmShD = kmShVc - kmShVr;
		kmShD = sign( kmShD ) * max( abs( kmShD ) - kmShP.w, 0.0 );
		float ratio = kmShD == 0.0 ? 1.0 : clamp( ( kmShVr + kmShD + kmShP.x ) / ( kmShVr + kmShP.x ), 0.0, kmShP.y );
		if ( kmShSkin ) ratio = mix( 1.0, min( ratio, 1.0 ), kmShB2.y );    // (fix pass) SHADOWS.skin.rel
		if ( kmShM.w > 0.0 && kmShFade > 0.0 ) {
			kmShSyn = 1.0 - kmShSeen( vKmShRest, kmShNrn );
			if ( kmShM.x == ${REGION.neck}.0 ) {
				// the neck below the jaw line: the photo saw its front at a grazing angle and lit (its key, no hood or chin
				// shading as it turns): a share of the absolute term there too in side views (Cycles: profile neck darker than the face)
				float line = kmShJaw.x + kmShJaw.z * ( kmShJaw.y - kmShQm.z );
				float neckW = kmShB2.x * ( 1.0 - kmShEar( kmShQm ) ) * ( 1.0 - smoothstep( line - kmShJaw.w, line, kmShQm.y ) );
				kmShSyn = max( kmShSyn, neckW );
			}
			if ( kmShSyn > 0.0 ) {
				float kmShAbs = kmShB.x + ( 1.0 - kmShB.x ) * kmShVc;
				if ( kmShM.w > 1.5 ) {
				#if defined( USE_COLOR ) || defined( USE_COLOR_ALPHA )
					float kmShAO = dot( vColor.rgb, vec3( 0.3333 ) );
				#else
					float kmShAO = 1.0;
				#endif
					kmShAbs = min( 1.0, ( kmShVc + kmShB.y ) / ( kmShAO + kmShB.y ) );
				}
				ratio = mix( ratio, kmShAbs, kmShSyn * kmShFade );
			}
		}
		float f = kmShFace > 0.0 ? mix( ratio, 1.0, kmShFace ) : ratio;
		f = kmShP.z >= 1.0 ? f : mix( 1.0, f, kmShP.z );
		if ( f == f && f >= 0.0 && f < 100.0 ) kmShF = f;     // NaN / inf guard
	}
	if ( kmShF != 1.0 ) {
		reflectedLight.indirectDiffuse *= kmShF;
		reflectedLight.indirectSpecular *= kmShF;
	#if defined( USE_CLEARCOAT )
		clearcoatSpecularIndirect *= kmShF;
	#endif
	#if defined( USE_SHEEN )
		sheenSpecularIndirect *= kmShF;
	#endif
	}
#endif
`;

// debug outputs (after the colour-space conversion: into a float target they are the raw numbers)
const GLSL_F_DEBUG = /* glsl */`
	if ( kmShDebug == 1 ) gl_FragColor = vec4( kmShF, kmShVc, kmShVr, 1.0 );
	else if ( kmShDebug == 2 ) gl_FragColor = vec4( kmShRegionId( kmShQm ) / 16.0, kmShFace, kmShSyn, 1.0 );
	else if ( kmShDebug == 3 ) gl_FragColor.rgb = mix( gl_FragColor.rgb, kmShRegionColor( kmShRegionId( kmShQm ) ), 0.45 );
	else if ( kmShDebug == 4 ) { float d = ( kmShF - 1.0 ) * 4.0; gl_FragColor.rgb = vec3( 0.5 + max( d, 0.0 ), 0.5 - 0.5 * abs( d ), 0.5 + max( -d, 0.0 ) ); }
	else if ( kmShDebug == 5 ) gl_FragColor.rgb = vec3( kmShVc );
	else if ( kmShDebug == 6 ) gl_FragColor.rgb = vec3( kmShSyn );
#ifdef KM_SH_RECEIVE
	else if ( kmShDebug == 8 ) gl_FragColor = vec4( kmShSeen( vKmShRest, normalize( vKmShNr ) * faceDirection ), kmShFade, 0.0, 1.0 );
#endif
	else if ( kmShDebug == 7 ) gl_FragColor = vec4( length( vKmShCur - vKmShRest ) * 1e6, length( vKmShNc - vKmShNr ) * 1e6, length( vKmShNc ), 1.0 );
`;

// the shell's caster mask: hair-dark texels outside the ears only (model position in the head's rest frame). The hybrid
// hair's cut is NOT here: hair_strands.js patchDepth adds the drawn hair's own cut code (setHairCut).
const GLSL_HAIRDEPTH_V = /* glsl */`
varying vec3 vKmShM;
uniform mat4 kmShRootInv;
uniform mat4 kmShHeadInv;        // model space: the head's current pose -> its rest pose
`;
const GLSL_HAIRDEPTH_F = /* glsl */`
varying vec3 vKmShM;
uniform float kmShHairLum;
uniform vec4 kmShEarC;
uniform vec4 kmShEarR;
`;

export class KyleShadows {
  /**
   * @param {object} o
   * @param {object} o.character  KyleCharacter (root, rest, bones)
   * @param {THREE.WebGLRenderer} o.renderer
   * @param {object} [o.photo]    { camPos: Vector3, quat: Quaternion, vfov (rad), aspect } (variant B's photo tile and fade)
   * @param {string} [o.tier]     'high' | 'low' (SHADOW_TIERS)
   * @param {object} [o.params]   overrides of SHADOWS (and of the tier's dirs / tile / poseEps)
   * @param {object} [o.hairCut]  the hybrid hair (setHairCut) applied before the first rest render (fix pass: no second compile)
   */
  constructor({ character, renderer, photo = null, tier = 'high', params = {}, hairCut = null }) {
    this.ch = character;
    this.root = character.root;
    this.renderer = renderer;
    this.photo = photo;
    this.tier = SHADOW_TIERS[tier] ? tier : 'high';
    this._params = params;
    this.P = { ...SHADOWS, ...SHADOW_TIERS[this.tier], ...params, b: { ...SHADOWS.b, ...(params.b || {}) }, skin: { ...SHADOWS.skin, ...(params.skin || {}) } };
    this.installed = false;
    this._enabled = true;
    this._strength = 1;
    this.absolute = 1;
    const n = this.P.dirs.length;
    this.n = n;
    this.u = {
      kmShDebug: { value: 0 },
      kmShRootInv: { value: new THREE.Matrix4() },
      kmShJaw: { value: new THREE.Vector4() }, kmShFront: { value: new THREE.Vector4() },
      kmShEarC: { value: new THREE.Vector4() }, kmShEarR: { value: new THREE.Vector4() },
      kmShCurMap: { value: null }, kmShRestMap: { value: null }, kmShPrevMap: { value: null }, kmShBlend: { value: 1 },
      kmShVP: { value: Array.from({ length: n + 1 }, () => new THREE.Matrix4()) },
      kmShTile: { value: Array.from({ length: n + 1 }, () => new THREE.Vector4()) },
      kmShDirW: { value: Array.from({ length: n }, () => new THREE.Vector4()) },
      kmShP: { value: new THREE.Vector4(0.1, 1.5, 1, 0.004) },
      kmShQ: { value: new THREE.Vector4() },
      kmShPhotoPos: { value: new THREE.Vector3() },
      kmShB: { value: new THREE.Vector4() },
      kmShB2: { value: new THREE.Vector4() },
      kmShQ2: { value: new THREE.Vector3() },
      kmShHairLum: { value: this.P.shellHairLum },
      kmShHeadInv: { value: new THREE.Matrix4() },
      kmShShellEarC: { value: new THREE.Vector4() },
    };
    this.hairCut = null;
    this._hairCut0 = hairCut;
    this._tiny = null;     // (fix pass) at tier 'off': a 1x1 depth target bound to the samplers, the atlases freed
    this.meshes = [];      // GLB meshes: { mesh, mat, depth, region, uniforms }
    this.casters = [];     // extra casters: { object, makeDepthMaterial, visible, depth }
    this.restBones = new Map();   // skeleton -> DataTexture
    this.stats = { cur: 0, rest: 0, frames: 0, ms: 0 };
    this._inPass = false;
    this._sig = null; this._sigRendered = null; this._casterSig = '';
    this._v = { a: new THREE.Vector3(), b: new THREE.Vector3(), q: new THREE.Quaternion() };
  }

  get strength() { return this._strength; }
  set strength(v) { this._strength = Math.max(0, Math.min(1, +v || 0)); this.u.kmShP.value.z = this._enabled ? this._strength : 0; }
  get debug() { return this.u.kmShDebug.value; }
  set debug(v) { this.u.kmShDebug.value = v | 0; }
  get enabled() { return this._enabled; }
  /** Off: the materials keep their programs (no recompile), the pass does nothing (strength 0 in the shader). */
  set enabled(v) {
    this._enabled = !!v;
    this.u.kmShP.value.z = this._enabled ? this._strength : 0;
    if (this._enabled) { this._sigRendered = null; if (this._tiny) this._restoreAtlases(); }   // re-rendered at the next update
  }

  /** (fix pass) Off: the three atlases freed (47 MB on high), a 1x1 cleared depth target bound to every shadow sampler. */
  _freeAtlases() {
    if (!this.installed || this._tiny) return;
    const dt = new THREE.DepthTexture(1, 1, THREE.UnsignedIntType);
    dt.minFilter = dt.magFilter = THREE.NearestFilter; dt.compareFunction = THREE.LessEqualCompare;
    const t = new THREE.WebGLRenderTarget(1, 1, { format: THREE.RedFormat, depthBuffer: true, depthTexture: dt, generateMipmaps: false });
    const r = this.renderer, prev = r.getRenderTarget();
    r.setRenderTarget(t); r.clear(true, true, false); r.setRenderTarget(prev);
    const u = this.u;
    u.kmShCurMap.value = u.kmShPrevMap.value = u.kmShRestMap.value = dt;
    u.kmShBlend.value = 1;
    for (const a of [this.cur, this.cur2, this.rest]) a.dispose();
    this._tiny = t;
    this._sigRendered = null;
  }

  /** Back on after _freeAtlases (the same tier): the rest atlas re-rendered (three re-allocates the targets) and bound. */
  _restoreAtlases() {
    const t = this._tiny;
    if (!t) return;
    this._tiny = null;
    this._withRestPose(() => this._renderRest());
    const u = this.u;
    u.kmShCurMap.value = u.kmShPrevMap.value = u.kmShRestMap.value = this.rest.depthTexture;
    u.kmShBlend.value = 1;
    this._casterSig = this._casterSignature();
    t.dispose();
  }

  install() {
    if (this.installed) return this;
    this.installed = true;
    const P = this.P, n = this.n;
    this.root.updateMatrixWorld(true);
    this.cols = Math.ceil(Math.sqrt(n + 1));
    this.rows = Math.ceil((n + 1) / this.cols);
    this.cur = this._atlas();
    this.cur2 = this._atlas();     // live: the pose atlases alternate, the last one fades out (kmShPrevMap)
    this.rest = this._atlas();
    // every shadow sampler must hold a rendered depth texture (an unallocated one fails the draw: INVALID_OPERATION, Kyle
    // vanishes): the rest atlas is rendered below, before any draw; the pose atlases are bound only once rendered
    this.u.kmShCurMap.value = this.rest.depthTexture;
    this.u.kmShPrevMap.value = this.rest.depthTexture;
    this.u.kmShRestMap.value = this.rest.depthTexture;
    this.cams = P.dirs.map(() => new THREE.OrthographicCamera(-P.radius, P.radius, P.radius, -P.radius, 0.01, 2 * P.depth));
    if (this.photo) {
      const ph = this.photo;
      this.photoCam = new THREE.PerspectiveCamera(ph.vfov / (Math.PI / 180), ph.aspect, 0.5, 3.0);
      this.photoCam.position.copy(ph.camPos);
      this.photoCam.quaternion.copy(ph.quat);
    }
    this.sigBones = SIG_BONES.map((k) => (k === 'root' ? this.root : this.ch.bones?.[k])).filter(Boolean);
    this._sig = new Float32Array(this.sigBones.length * 12);
    this.retune();
    this.root.traverse((o) => {
      if (!o.isMesh) return;
      const m = o.material;
      if (!m || Array.isArray(m)) return;
      const caster = !NOT_CASTERS.includes(m.name);
      const depth = caster ? this._glbDepth(m) : null;
      const region = MATERIAL_REGION[m.name] ?? 0;
      this.meshes.push({ mesh: o, mat: m, depth, region, hair: GLB_HAIR.includes(m.name) });
    });
    this._known = new Set(this.meshes.map((e) => e.mesh));
    if (this._hairCut0) { this.setHairCut(this._hairCut0); this._hairCut0 = null; }
    // the rest pose (as character.freeze() / resetPose() leave it): rest bone matrices, frames for the fade, the rest atlas
    this._withRestPose(() => {
      for (const { mesh } of this.meshes) {
        if (!mesh.isSkinnedMesh || this.restBones.has(mesh.skeleton)) continue;
        const sk = mesh.skeleton;
        sk.update();
        if (!sk.boneTexture) sk.computeBoneTexture();
        const size = sk.boneTexture.image.width;
        const t = new THREE.DataTexture(new Float32Array(sk.boneMatrices), size, size, THREE.RGBAFormat, THREE.FloatType);
        t.needsUpdate = true;
        this.restBones.set(sk, t);
      }
      const head = this.ch.bones?.head;
      this._headRestInv = head ? new THREE.Matrix4().copy(this.root.matrixWorld).invert().multiply(head.matrixWorld).invert() : null;
      this.frames = {};
      for (const [key, bone] of [['head', this.ch.bones?.head], ['body', this.ch.bones?.chest]]) {
        if (!bone) continue;
        const pos = bone.getWorldPosition(new THREE.Vector3());
        const q = bone.getWorldQuaternion(new THREE.Quaternion());
        const d0 = this.photo ? pos.clone().sub(this.photo.camPos).normalize() : null;
        this.frames[key] = { bone, qRest: q, d0 };
      }
      this._renderRest();
      this._restSig = Float32Array.from(this._fillSig());
    });
    this._casterSig = this._casterSignature();
    for (const e of this.meshes) if (e.region) this._patch(e);
    this.update(true);
    return this;
  }

  /**
   * Another shadow caster (e.g. the strand hair): drawn with makeDepthMaterial()'s material into both atlases (the rest
   * atlas posed at rest: the object must take its pose from the scene graph at draw time). visible(): cast or not.
   * Idempotent per object. Returns a function that removes it.
   */
  addCaster(object, { makeDepthMaterial, visible = null } = {}) {
    if (!object || typeof makeDepthMaterial !== 'function') throw new Error('addCaster(object, { makeDepthMaterial })');
    let c = this.casters.find((x) => x.object === object);
    if (!c) { c = { object }; this.casters.push(c); }
    c.makeDepthMaterial = makeDepthMaterial; c.visible = visible; c.depth?.dispose?.();
    c.depth = makeDepthMaterial();
    // compiled in the background (KHR_parallel_shader_compile); the caster joins the atlases once its program is in, so
    // a caster added in the live view causes no hitch (the rest atlas is re-rendered at the next update after that)
    c.ready = false;
    const done = () => { c.ready = true; this._casterSig = null; };
    if (this.installed) {
      const prev = object.material, prevVis = object.visible;
      object.material = c.depth; object.visible = true;
      const r = this.renderer, prevRT = r.getRenderTarget();
      r.setRenderTarget(this.cur);        // the atlas's output colour space is part of the program
      try { r.compileAsync(object, this.cams[0]).then(done, done); } catch { done(); }
      r.setRenderTarget(prevRT);
      object.material = prev; object.visible = prevVis;
    } else done();
    return () => this.removeCaster(object);
  }

  removeCaster(object) {
    const i = this.casters.findIndex((x) => x.object === object);
    if (i < 0) return;
    this.casters[i].depth?.dispose?.();
    this.casters.splice(i, 1);
    this._casterSig = null;
  }

  /** The hybrid hair (hair_strands.js HairStrands with its hybrid cut): the GLB's hair depth materials get the drawn hair's
   *  own cut code and uniform objects (hs.patchDepth), so the hair casts exactly where it is drawn. The atlases are rendered
   *  with the mix and the view takeover quantised to 1/20 (both the rest and the pose atlas: the ratio stays 1 at rest);
   *  a change of either re-renders the rest atlas. */
  setHairCut(hs) {
    this.hairCut = hs && hs.hb && typeof hs.patchDepth === 'function' ? hs : null;
    if (this.hairCut) {
      for (const e of this.meshes) {
        const kind = { Hair: 'cards', 'Hair shell': 'shell', 'Hair cap': 'cap' }[e.mat.name];
        if (kind && e.depth) this.hairCut.patchDepth(e.depth, e.mesh, kind);
      }
    }
    this._casterSig = null;
  }

  /** The hybrid's mix and view takeover as the atlases draw them (quantised: see setHairCut). */
  _cutQ() {
    const hb = this.hairCut?.hb;
    if (!hb) return null;
    const q = (v) => Math.round(v * 20) / 20;
    // the mix: its end states only (fix pass: the 0.8 s ramp re-rendered the rest atlas ~20 times; the casters now switch
    // once, half way)
    // + the seam (the ear zones' cut, per side; fix pass: a function of the view, its end states only: a glance to 18 deg
    // and back re-renders the rest atlas twice; the ear zone's own shadow is small)
    const q4 = (v) => Math.round(v), S = hb.kmHySeam?.value;
    return { c: Math.round(hb.kmHyC.value.w), t: q(hb.kmHyAz.value.w), s: S ? q4(S.x) : 0, s2: S ? q4(S.w) : 0 };
  }

  /** P changed (retune from the console): uniforms and light cameras; rerender: the rest atlas too. */
  retune(rerender = false) {
    const P = this.P, u = this.u, n = this.n;
    const rootW = this.root.matrixWorld;
    u.kmShRootInv.value.copy(rootW).invert();
    u.kmShJaw.value.set(P.jaw.y, P.jaw.z, P.jaw.slope, P.jaw.soft);
    u.kmShFront.value.set(P.front.z, P.front.soft, 0, 0);
    u.kmShEarC.value.set(...P.ear.c, P.ear.inflate);
    u.kmShEarR.value.set(...P.ear.r, P.fringeZ);
    u.kmShP.value.x = P.eps; u.kmShP.value.y = P.gainMax; u.kmShP.value.w = P.dead;
    u.kmShB.value.set(P.b.lift, P.b.aoEps, P.b.seenLo, P.b.seenHi);
    u.kmShB2.value.set(P.b.neck, P.skin.rel, 0, 0);
    u.kmShHairLum.value = P.shellHairLum;
    u.kmShShellEarC.value.set(...P.ear.c, P.shellEarInflate);
    const range = 2 * P.depth - 0.01;
    u.kmShQ.value.set(P.pcf / (2 * P.radius), P.bias / range, P.ground, P.photoBias);
    u.kmShQ2.value.set(P.radius, 2 * P.radius / range, P.b.seenSpread / P.tile);
    const C = new THREE.Vector3(...P.center).applyMatrix4(rootW);
    const tw = 1 / this.cols, th = 1 / this.rows;
    for (let i = 0; i <= n; i++) u.kmShTile.value[i].set((i % this.cols) * tw, Math.floor(i / this.cols) * th, tw, th);
    P.dirs.forEach((d, i) => {
      const L = new THREE.Vector3(d[0], d[1], d[2]).normalize();
      u.kmShDirW.value[i].set(L.x, L.y, L.z, d[3]);
      const c = this.cams[i];
      c.left = -P.radius; c.right = P.radius; c.top = P.radius; c.bottom = -P.radius; c.far = 2 * P.depth;
      c.up.set(0, Math.abs(L.y) > 0.95 ? 0 : 1, Math.abs(L.y) > 0.95 ? 1 : 0);
      c.position.copy(C).addScaledVector(L, P.depth);
      c.lookAt(C);
      c.updateProjectionMatrix(); c.updateMatrixWorld(true);
      u.kmShVP.value[i].multiplyMatrices(c.projectionMatrix, c.matrixWorldInverse);
    });
    if (this.photoCam) {
      this.photoCam.updateProjectionMatrix(); this.photoCam.updateMatrixWorld(true);
      u.kmShVP.value[n].multiplyMatrices(this.photoCam.projectionMatrix, this.photoCam.matrixWorldInverse);
      u.kmShPhotoPos.value.copy(this.photoCam.position);
    }
    if (rerender && this.installed) { this._withRestPose(() => this._renderRest()); this._sigRendered = null; }
  }

  /** Each frame after the pose: the rest atlas if the casters changed, the pose's atlas if a body bone moved. */
  update(force = false, rest = false) {
    if (!this.installed || !this._enabled || this.strength <= 0) return false;
    const sig = this._casterSignature();
    // rest: re-render the rest atlas too (stills, polish H4/H6: the casters' live state when it was last drawn, e.g. the
    // breeze in the strands, is not in the signature)
    if (sig !== this._casterSig || rest) {
      this._casterSig = sig;
      this._withRestPose(() => this._renderRest());
      force = true;
    }
    this.root.updateMatrixWorld();
    const s = this._fillSig();
    // exactly the rest pose (stills, the frozen idle): the rest atlas serves as the current one, so the ratio is 1 bit for bit
    // (a re-render of the same pose is not: the strands' sub-texel ribbons rasterise differently for 1e-8 m of round-off)
    const u = this.u, live = !force && this.P.blendFrames > 1;
    if (live && u.kmShBlend.value < 1) {        // a fade in progress: finish it before anything replaces the shown atlas
      u.kmShBlend.value = Math.min(1, u.kmShBlend.value + 1 / this.P.blendFrames);
      return false;
    }
    if (force) u.kmShBlend.value = 1;
    const shown = u.kmShCurMap.value;
    const show = (tex) => {                     // live: fade from the shown atlas to tex; forced (stills): at once
      if (live && shown !== tex) { u.kmShPrevMap.value = shown; u.kmShBlend.value = 1 / this.P.blendFrames; }
      u.kmShCurMap.value = tex;
    };
    if (this._restSig && maxDiff(s, this._restSig) < 1e-6) {
      // exactly the rest pose (a freeze / capture from the live view): at once, no fade (the shown atlas belongs to a pose
      // the geometry has left; fix pass)
      u.kmShBlend.value = 1; u.kmShCurMap.value = this.rest.depthTexture;
      this._sigRendered = null;
      return false;
    }
    if (!force && this._sigRendered && shown !== this.rest.depthTexture && maxDiff(s, this._sigRendered) <= this.P.poseEps) return false;
    // render into the pose atlas that is not shown (the shown one may be fading out next)
    const rt = live && shown === this.cur.depthTexture ? this.cur2 : this.cur;
    this._render(rt, false);
    // a jump (far beyond the idle's frame-to-frame motion): no fade from an atlas of a pose the geometry has left (fix pass)
    if (live && this._sigRendered && maxDiff(s, this._sigRendered) > 25 * this.P.poseEps) { u.kmShBlend.value = 1; u.kmShCurMap.value = rt.depthTexture; }
    else show(rt.depthTexture);
    this._sigRendered = Float32Array.from(s);
    this.stats.cur++;
    return true;
  }

  /** The pose signature: the body bones' world matrices (rotation x lever, m; translation, m). */
  _fillSig() {
    const s = this._sig, L = this.P.lever;
    let k = 0;
    for (const b of this.sigBones) {
      const e = b.matrixWorld.elements;
      s[k++] = e[0] * L; s[k++] = e[1] * L; s[k++] = e[2] * L; s[k++] = e[4] * L; s[k++] = e[5] * L; s[k++] = e[6] * L;
      s[k++] = e[8] * L; s[k++] = e[9] * L; s[k++] = e[10] * L; s[k++] = e[12]; s[k++] = e[13]; s[k++] = e[14];
    }
    return s;
  }

  _casterSignature() {
    const q = this._cutQ();
    let s = q ? `${q.c}/${q.t}/${q.s}/${q.s2}` : '-';
    for (const e of this.meshes) s += e.mesh.visible ? '1' : '0';
    for (const c of this.casters) {
      const on = c.ready && c.object.visible && (c.visible ? !!c.visible() : true);
      const dr = c.object.geometry?.drawRange;
      s += `|${c.object.id}:${on ? 1 : 0}:${dr ? dr.count : ''}`;
    }
    return s;
  }

  _atlas() {
    const P = this.P, W = this.cols * P.tile, H = this.rows * P.tile;
    const dt = new THREE.DepthTexture(W, H, THREE.UnsignedIntType);
    dt.minFilter = dt.magFilter = THREE.LinearFilter;
    dt.compareFunction = THREE.LessEqualCompare;
    return new THREE.WebGLRenderTarget(W, H, { format: THREE.RedFormat, depthBuffer: true, depthTexture: dt, generateMipmaps: false });
  }

  _glbDepth(m) {
    const shell = m.name === 'Hair shell', hairKind = { Hair: 'cards', 'Hair shell': 'shell', 'Hair cap': 'cap' }[m.name];
    const depth = new THREE.MeshDepthMaterial({
      side: THREE.DoubleSide, map: m.alphaTest > 0 || shell ? m.map : null,
      alphaTest: m.alphaTest > 0 ? m.alphaTest : (shell ? 0.5 : 0),
    });
    depth.colorWrite = false;
    if (!hairKind) return depth;
    // the GLB's hair: the hybrid hair's cut (setHairCut: where the strands replace it, it casts no more), and the shell casts
    // only where it is hair (its texture also carries the photo's ears and forehead skin where it lies over them)
    const u = this.u;
    depth.onBeforeCompile = (shader) => {
      Object.assign(shader.uniforms, {
        kmShRootInv: u.kmShRootInv, kmShHeadInv: u.kmShHeadInv, kmShHairLum: u.kmShHairLum, kmShEarC: u.kmShShellEarC,
        kmShEarR: u.kmShEarR,
      });
      let vs = shader.vertexShader, fs = shader.fragmentShader;
      vs = replaceOrThrow(vs, 'void main() {', GLSL_HAIRDEPTH_V + '\nvoid main() {', 'hair depth vs');
      vs = replaceOrThrow(vs, '#include <project_vertex>',
        '#include <project_vertex>\n\tvKmShM = ( kmShHeadInv * kmShRootInv * modelMatrix * vec4( transformed, 1.0 ) ).xyz;', 'hair depth vs');
      fs = replaceOrThrow(fs, 'void main() {', GLSL_HAIRDEPTH_F + '\nvoid main() {', 'hair depth fs');
      fs = replaceOrThrow(fs, '#include <alphatest_fragment>', `#include <alphatest_fragment>
${shell ? `	if ( dot( diffuseColor.rgb, vec3( 0.2126, 0.7152, 0.0722 ) ) > kmShHairLum ) discard;
	{
		vec3 d = ( vec3( abs( vKmShM.x ), vKmShM.y, vKmShM.z ) - kmShEarC.xyz ) / ( kmShEarR.xyz * kmShEarC.w );
		if ( length( d ) < 1.0 ) discard;
	}` : ''}`, 'hair depth fs');
      shader.vertexShader = vs; shader.fragmentShader = fs;
    };
    // vKmShM is in the head's rest frame (kmShHeadInv, set per atlas render), so the same texels cast in both atlases
    depth.customProgramCacheKey = () => `km-shadows3-${hairKind}`;
    return depth;
  }


  _withRestPose(fn) {
    const ch = this.ch, saved = [];
    for (const [o, r] of ch.rest) { saved.push([o, o.quaternion.clone(), o.position.clone(), o.scale.clone()]); o.quaternion.copy(r.q); o.position.copy(r.p); o.scale.copy(r.s); }
    const morphs = [];
    this.root.traverse((o) => { if (o.morphTargetInfluences) { morphs.push([o, o.morphTargetInfluences.slice()]); o.morphTargetInfluences.fill(0); } });
    this.root.updateMatrixWorld(true);
    try { fn(); } finally {
      for (const [o, q, p, s] of saved) { o.quaternion.copy(q); o.position.copy(p); o.scale.copy(s); }
      for (const [o, inf] of morphs) for (let i = 0; i < inf.length; i++) o.morphTargetInfluences[i] = inf[i];
      this.root.updateMatrixWorld(true);
      for (const { mesh } of this.meshes) if (mesh.isSkinnedMesh) mesh.skeleton.update();
    }
  }

  _renderRest() {
    this._render(this.rest, true);
    this.stats.rest++;
  }

  /**
   * Draw the casters into the atlas: GLB meshes with their depth materials (Lashes hidden), the extra casters with theirs,
   * anything else under the root hidden. withPhoto: + the photo camera's tile, drawn with the GLB's own meshes only (the
   * shell, cards and cap shown even when hidden: what the photo saw does not change when the strands replace them).
   */
  _render(rt, withPhoto) {
    const r = this.renderer, n = this.n, T = this.P.tile;
    const prevRT = r.getRenderTarget(), prevAuto = r.autoClear, prevXR = r.xr.enabled;
    const prevClear = r.getClearColor(this._prevClear ??= new THREE.Color()), prevAlpha = r.getClearAlpha();
    const state = [];      // [object, material, visible]
    let cutSaved = null;
    const keep = (o) => state.push([o, o.material, o.visible]);
    this._inPass = true;
    try {
      for (const e of this.meshes) {
        keep(e.mesh);
        if (e.depth) e.mesh.material = e.depth; else e.mesh.visible = false;
      }
      const extra = new Set();
      for (const c of this.casters) {
        keep(c.object); extra.add(c.object);
        const on = c.ready && c.object.visible && (c.visible ? !!c.visible() : true);
        if (on) c.object.material = c.depth; else c.object.visible = false;
      }
      this.root.traverse((o) => {
        if ((o.isMesh || o.isLine || o.isPoints) && !this._known.has(o) && !extra.has(o) && o.visible) { keep(o); o.visible = false; }
      });
      const head = this.ch.bones?.head, hi = this.u.kmShHeadInv.value;
      if (head && this._headRestInv) hi.copy(this.root.matrixWorld).invert().multiply(head.matrixWorld).multiply(this._headRestInv).invert();
      else hi.identity();
      const hb = this.hairCut?.hb, q = this._cutQ();
      if (q) {
        cutSaved = [hb.kmHyC.value.w, hb.kmHyAz.value.w, hb.kmHySeam?.value.x, hb.kmHySeam?.value.w];
        hb.kmHyC.value.w = q.c; hb.kmHyAz.value.w = q.t; if (hb.kmHySeam) { hb.kmHySeam.value.x = q.s; hb.kmHySeam.value.w = q.s2; }
      }
      r.xr.enabled = false;
      r.autoClear = true;
      r.setClearColor(0x000000, 1);
      const draw = (i, cam) => {
        const x = (i % this.cols) * T, y = Math.floor(i / this.cols) * T;
        rt.viewport.set(x, y, T, T); rt.scissor.set(x, y, T, T); rt.scissorTest = true;
        r.setRenderTarget(rt);
        r.render(this.root, cam);
      };
      for (let i = 0; i < n; i++) draw(i, this.cams[i]);
      if (withPhoto && this.photoCam) {
        for (const e of this.meshes) if (e.hair && e.depth) e.mesh.visible = true;
        for (const c of this.casters) c.object.visible = false;
        const hb = this.hairCut?.hb, cw = hb?.kmHyC.value.w;
        if (hb) hb.kmHyC.value.w = 0;       // what the photo saw: today's hair, uncut
        draw(n, this.photoCam);
        if (hb) hb.kmHyC.value.w = cw;
      }
    } finally {
      for (let i = state.length - 1; i >= 0; i--) { const [o, m, v] = state[i]; o.material = m; o.visible = v; }
      if (cutSaved) {
        const hb = this.hairCut.hb; hb.kmHyC.value.w = cutSaved[0]; hb.kmHyAz.value.w = cutSaved[1];
        if (hb.kmHySeam) { hb.kmHySeam.value.x = cutSaved[2]; hb.kmHySeam.value.w = cutSaved[3]; }
      }
      this._inPass = false;
      r.setRenderTarget(prevRT);
      r.autoClear = prevAuto; r.xr.enabled = prevXR;
      r.setClearColor(prevClear, prevAlpha);
    }
  }

  /** Variant B's fade for a draw with `camera` (the view ray to the head / chest in that bone's rest frame vs the photo's). */
  _fade(frame, camera) {
    const f = this.frames?.[frame];
    if (!f || !f.d0 || this.absolute <= 0) return 0;
    const { a, b, q } = this._v;
    f.bone.getWorldPosition(a);
    b.setFromMatrixPosition(camera.matrixWorld);
    a.sub(b).normalize();                                          // view ray, world
    f.bone.getWorldQuaternion(q).invert().premultiply(f.qRest);    // current -> rest: qRest * qCur^-1
    a.applyQuaternion(q);
    const ang = Math.acos(Math.max(-1, Math.min(1, a.dot(f.d0)))) / (Math.PI / 180);
    const B = this.P.b, from = frame === 'head' ? this.P.skin.from : B.from;   // (fix pass) Skin: past the live range
    const t = Math.max(0, Math.min(1, (ang - from) / (B.to - from)));
    return t * t * (3 - 2 * t) * this.absolute;
  }

  _patch(e) {
    const m = e.mat;
    if (m.userData.kmShadows) return;
    m.userData.kmShadows = true;
    const receive = e.region !== REGION.eye;
    const hair = e.region === REGION.hair;
    const restBones = e.mesh.isSkinnedMesh ? this.restBones.get(e.mesh.skeleton) : null;
    const uniforms = {
      ...this.u,
      kmShRestBones: { value: restBones },
      kmShFade: { value: 0 },
      kmShM: { value: new THREE.Vector4(e.region, hair ? 0 : 1, hair ? this.P.hairOffset : this.P.offset, B_MODE[e.region] ?? 0) },
    };
    e.uniforms = uniforms;
    // variant B's fade, per draw, from the camera that draws (stills and the orbit use their own cameras)
    if (B_MODE[e.region]) {
      const frame = HEAD_FRAME.has(e.region) ? 'head' : 'body';
      const prevOBR = e.mesh.onBeforeRender;
      e.mesh.onBeforeRender = (renderer, scene, camera, ...rest) => {
        prevOBR?.call(e.mesh, renderer, scene, camera, ...rest);
        if (!this._inPass) uniforms.kmShFade.value = this._fade(frame, camera);
      };
    }
    const defs = (receive ? '#define KM_SH_RECEIVE\n' : '') + (hair ? '#define KM_SH_HAIRFACE\n' : '');
    const prev = m.onBeforeCompile;
    const prevKey = m.customProgramCacheKey;
    m.onBeforeCompile = (shader, r) => {
      if (prev && prev !== THREE.Material.prototype.onBeforeCompile) prev.call(m, shader, r);
      Object.assign(shader.uniforms, uniforms);
      const fragPars = glslFragPars(this.n);       // (polish H6) at compile time: setTier() changes KM_SH_N
      let vs = shader.vertexShader, fs = shader.fragmentShader;
      vs = replaceOrThrow(vs, 'void main() {', glslVertPars() + '\nvoid main() {', m.name);
      vs = replaceOrThrow(vs, '#include <skinnormal_vertex>', 'vec3 kmShN0 = objectNormal;\n#include <skinnormal_vertex>', m.name);
      vs = replaceOrThrow(vs, '#include <skinning_vertex>', 'vec3 kmShPre = transformed;\n#include <skinning_vertex>\n' + GLSL_V_REST, m.name);
      fs = replaceOrThrow(fs, 'void main() {', fragPars + '\nvoid main() {', m.name);
      fs = replaceOrThrow(fs, '#include <aomap_fragment>', '#include <aomap_fragment>\n' + GLSL_F_APPLY, m.name);
      fs = replaceOrThrow(fs, '#include <dithering_fragment>', '#include <dithering_fragment>\n' + GLSL_F_DEBUG, m.name);
      shader.vertexShader = defs + vs;
      shader.fragmentShader = defs + fs;
    };
    m.customProgramCacheKey = () => `${prevKey.call(m)}|km-shadows2-${this.n}-${receive ? 'r' : 'd'}${hair ? 'h' : ''}`;
    m.needsUpdate = true;
  }

  /**
   * (polish H6) Another tier at run time: 'high' | 'low' re-sizes the atlases and light cameras and recompiles the receiving
   * materials once (KM_SH_N is in their program key); 'off' only disables the pass (no recompile). Returns the tier.
   */
  setTier(tier) {
    if (tier === 'off') { this.enabled = false; this.tier = 'off'; this._freeAtlases(); return this.tier; }
    if (!SHADOW_TIERS[tier]) return this.tier;
    if (tier === this.tier) { if (!this._enabled) this.enabled = true; return this.tier; }
    const params = this._params || {};
    this.tier = tier;
    this.P = { ...SHADOWS, ...SHADOW_TIERS[tier], ...params, b: { ...SHADOWS.b, ...(params.b || {}) }, skin: { ...SHADOWS.skin, ...(params.skin || {}) } };
    const n = this.P.dirs.length, u = this.u;
    this.n = n;
    u.kmShVP.value = Array.from({ length: n + 1 }, () => new THREE.Matrix4());
    u.kmShTile.value = Array.from({ length: n + 1 }, () => new THREE.Vector4());
    u.kmShDirW.value = Array.from({ length: n }, () => new THREE.Vector4());
    if (this.installed) {
      const old = [this.cur, this.cur2, this.rest];
      if (this._tiny) { old.push(this._tiny); this._tiny = null; }
      this.cols = Math.ceil(Math.sqrt(n + 1));
      this.rows = Math.ceil((n + 1) / this.cols);
      this.cur = this._atlas(); this.cur2 = this._atlas(); this.rest = this._atlas();
      const P = this.P;
      this.cams = P.dirs.map(() => new THREE.OrthographicCamera(-P.radius, P.radius, P.radius, -P.radius, 0.01, 2 * P.depth));
      this.retune();
      this._withRestPose(() => this._renderRest());     // before any draw samples the new atlas (see install)
      u.kmShCurMap.value = u.kmShPrevMap.value = u.kmShRestMap.value = this.rest.depthTexture;
      u.kmShBlend.value = 1;
      this._sigRendered = null;
      for (const o of old) o.dispose();
      for (const e of this.meshes) if (e.region) e.mat.needsUpdate = true;
      this._enabled = true; this.enabled = true;
      this.update(true);
    } else this._enabled = true;
    return this.tier;
  }

  dispose() {
    this.cur?.dispose(); this.cur2?.dispose(); this.rest?.dispose(); this._tiny?.dispose();
    for (const t of this.restBones.values()) t.dispose();
    for (const e of this.meshes) e.depth?.dispose();
    for (const c of this.casters) c.depth?.dispose?.();
  }
}
