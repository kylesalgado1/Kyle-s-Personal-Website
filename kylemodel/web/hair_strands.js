// Hair strands (round 12, 2026-12-02: "make the back of my hair not choppy, realistic like the model hair on top").
//
// The top and the front of Kyle's hair are the photo, projected onto the hair shell (KM_HairShell). The hair the photo
// does not show well (behind and below the ears down to the hood, and the back of the head) was synthesized in the
// build: lock bands with sine waves and scalloped lock ends cut into the alpha. At the live framing that read as wavy
// clay ridges with a bubbly outline behind Kyle's right ear, and as a flat slab behind his left ear (there the camera sees
// the shell's inner side, which carries one band colour). Measured in round 12 with flat ID / unlit / lit-grey renders:
// the ridges are in the TEXTURE (the lit-grey geometry is smooth), the scallops in its alpha.
//
// This module re-renders that zone as hair at runtime, a fragment-shader patch on the shell's own material (nothing in the
// GLB changes; like breeze.js it is a pure function of each point's REST position, so it rides on the head bones and on the
// breeze):
//   colour   the texture's own colour, low-passed (its lock pattern and waves averaged away: the mean hair colour and the
//            shading the build baked stay), times soft clumps (~3.5 mm) and streaks (~1.4 and ~0.6 mm; smooth noise: hard
//            partings read as ribs) and thin strands: three layers of lines (one per 0.3-0.9 mm, 0.05-0.1 mm thick, each
//            present over its own stretches, bending a little differently so they cross at shallow angles). All run down
//            the meridians from the top of the head and are spaced by arc length around its vertical axis. Lines are drawn
//            at their true thickness against the pixel footprint (thinner than a pixel: fainter, never wider; several in a
//            pixel: the layer's mean, per-strand presence and brightness included), octaves finer than ~1.5 px fade out.
//            The pattern's mean is divided out, each octave at its own fade (no darkening where fine octaves fade).
//            Detail (hairstats.py, across-strand log high-pass, 2x photo framing): the left band ~11 % under the photo's
//            top hair, the right band and below the ears 13-25 % under (the right band's original texture is as flat:
//            its light). The lower hair comes out darker than the build's texture, in line with the photo's medians
//            there. Sub-pixel steadiness (halfshift.py, half-pixel view shifts): at 1x the strands crawl no more than the
//            build's texture did, at 2x up to ~10 % more in the bands.
//   sheen    a faint anisotropic (Kajiya-Kay) highlight along the strands from the sky above, strand-modulated, scaled by
//            the light the shell receives (kept very weak: the IBL's radiance against dark-hair albedo turns any stronger
//            sheen into plastic blobs).
//   ends     near the shell's alpha edge the cut varies per strand group (each ends at its own length), so the hem and the
//            outline become tapered, fibrous ends instead of smooth scallops; and where the shell turns away from the view
//            (|N.V| small) the strand groups thin out at their own levels, so the silhouette is soft rather than a cut edge.
//            Both only remove coverage (never draw past the build's outline), with thresholds scaled by the zone weight
//            (no step at the zone's rim).
// Zone (rest model space, m): below the ear tops (zone.y) and behind the ears' fronts (zone.z); the back of the head
// behind the ears (back.z) below the crown (back.y); and the band the build synthesized along the side outline from the
// temples down (hair_band.png, projected through the photo's camera); never the shell over the ears (an ellipsoid each).
// The photo's hair (fringe, side curtains in front of the ears, the top) is untouched.
//
// (Round 12b, N1) The lock over the top of Kyle's left ear: in the photo, the dark hair behind that ear lies on the front
// curtain's lowest lock, ~4.5 cm in front of the ear along the photo's rays. In the photo's view the two line up, but
// as the head turns the lock slides over the ear as a black block. That lock is taken away, tip first, once the view
// leaves the photo's (STRANDS.lock). Theta, the angle between the live view ray and the photo's ray at the point, is 0
// at rest, because the live camera sits at the photo's camera.
// Live, a switch (update()) removes the lock above 3.4 deg and brings it back below 2.9 (the idle sway reaches 2.7),
// over ~0.3 s; it never hangs half removed. Measured (n1_shots.mjs / n1stats.py, one page load, lock off -> on):
//   - rest and small turns: identical (no lens: 0 px).
//   - yaw -17.5: dark pixels over the ear top 139 -> 66.
//   - changes stay inside the ear box.
//   - half-pixel steadiness unchanged.
// The rebuild's ear-patch fixes (r9b) failed the photo-framing gate; this one leaves the photo's view untouched.
//
//   const hs = new HairStrands(gltf, { photoCam: { camPos, quat, vfov, aspect } }).install();   // after prepareCharacter
//   (photoCam, the photo's camera: projects hair_band.png and places the N1 lock; without it both are left out)
//   hs.enabled = false / true;  hs.debug = 0 | 1 (zone weight) | 2 (strand pattern) | 3 (ends: blurred alpha, cut, outline)
//     | 4 (N1 lock: r selection, g removal, b band);  hs.lock = false / true;  hs.update(dt, camera) each frame (the
//   lock's switch);  hs.lockAuto = false, hs.lockS = -1 (by the angle alone) | 0..1 (set): stills
// main.js: on in the live view; ?nostrands off; ?nolock keeps the N1 lock as built; under ?capture only with ?strands
// (the calibration stills stay bit for bit).
//
// (2026-12-04, web port) The hybrid hair (HYBRID below, with strand_hair.js): at the front the photo's hair (this
// shell, the cards, the cap) stays exactly as it is; at the sides and the back the real strands (strand_hair.js) take
// over. The cut is one model-space weight W(rest position) (GLSL_HB_W, shared verbatim with the strands): the azimuth
// about the head's vertical axis, 0 in front, ramping to 1 just in front of the ears. The shell is kept where W is below
// a per-lock-group level (HYBRID.shell: ragged, strand-like ends, alpha-tested through its own alpha-to-coverage), the
// cards and the cap where W is below HYBRID.cards / HYBRID.cap; each strand point where W is above the strand's own random
// level (HYBRID.strand, below the shell's range: the strands reach in under the shell's edge, so the seam has no hole).
// The weight is scaled by a mix (0 = today's hair, 1 = the hybrid; main.js ramps it in when the strands arrive).
// new HairStrands(gltf, { ..., hybrid: true }) installs the cut (its own program key); without it the shaders are exactly
// today's. hs.hybrid = 0..1 (the mix); hs.debug = 5 (the weight: red W, green kept).
import * as THREE from 'three';

// (2026-12-04, web port) the hybrid hair's cut (see the header)
export const HYBRID = {
  centre: [0.006, 1.668, -0.004],   // the azimuth's vertical axis (rest model space, m; the head's centre as STRANDS.head)
  az: [62, 64],                     // the sides: deg from the front where W = 0.5, Kyle's right (x < 0), his left (x > 0)
  width: 9,                         // deg: W ramps 0 -> 1 over az +- width
  // the top (rest y from top[0], fully from top[1], m): front / back by z instead (strands behind z = top[2] (rel. to the
  // centre) +- top[3]): the top's rim against the sky in the photo (its outline over the head, ~1 cm in front of the
  // vertex) stays the photo's; azimuth is singular on the axis
  top: [1.705, 1.735, -0.025, 0.012],
  // the ears (mirrored in x; STRANDS.ear x inflate): the shell lying over them carries the photo's ears: kept. (A tighter
  // ellipsoid, c z +9 mm, radii 24/34/22 mm x0.95, shrank the shell tab above the ears at +-18 deg yaw but changed the rest
  // photo's ears more: earR mean 1.9 -> 5.1. Not taken.)
  ear: { c: [0.088, 1.632, -0.003], r: [0.026, 0.036, 0.032], inflate: 1.2 },
  shell: [0.40, 0.95],              // the shell is kept where W < its lock group's level in this range
  rag: [0.0025, 0.030, 0.0008, 0.012],   // the lock groups of the shell's edge (width across, length along the hair; m), finer ones
  cards: 0.55, cap: 0.60,           // the cards and the cap are kept where W is below these
  strand: [0.03, 0.38],             // a strand point is kept where W is above the strand's own level in this range
  // the view takeover: beyond the live view's angles (theta, the angle between the view and the photo's view in the head's
  // frame; the live view stays below ~live deg: head turns +-18 deg, sway, the look target) the strands take over the front
  // too (the shell's front is a sheet, seen from the side a flat flap), fully from view[1] deg (?inspect, orbit stills)
  view: [28, 40],
  // (r15 review) ...the cut runs ahead of the takeover: W's floor is min(1, takeover x viewPhoto[i]) for x: the shell, y: the
  // cards and the cap, z: the strands (their cut, the fringe's width / coverage, strand_hair.js) and the skin's painted-hair
  // lift (the lighting / lift / crown terms keep the takeover's own pace). Half way through the takeover (orbit 33-36,
  // 323-327) the shell's leftover lock groups stood as dark strips over the temple, a tab beside the eye and wavy cards,
  // over ~5 deg; the strands alone were clean. (1, 1, 1: as before)
  viewPhoto: [3.0, 2.0, 3.5],
  // (r15 polish) the opened near ear (the seam's yaw ramp below; side: [Kyle's right, his left]): there the strands are kept off
  // the ear (strand_hair.js earKeep), so the shell's ragged lock-group ends no longer had strands behind them: their slivers
  // drew as dotted lines of ear / scalp skin along and just inside the photo hair's lower edge (yaw -12..-25). Inside the ear
  // zone (the inflated ear ellipsoid, fully to zone[0] x its size, none from zone[1]) the shell's level range goes to one
  // level (`level`: a clean cut, the photo hair's own edge; 0.5 left a straight cut with bristles under it, 0.95 a dark block
  // behind the ear at -12; zone 1.2-1.5 let the dots back). Live view only (fades out over the takeover's first 0.1); the
  // drawn shell only (fa > 0): in the shadow pass's depth it moved the temple's shadow (forehead box +-1 at yaw -18)
  earEdge: { side: [1, 0], level: 0.7, zone: [1.5, 2.0] },
  // (polish 2026-12-04, H1) the side seam. back: the side ramp's half width behind az (deg; in front it stays `width`).
  // seam (fix pass 2026-12-04: was one hysteresis switch for both ears at 2.9 / 3.4 deg, which the idle sway and the
  // pointer look-around crossed all the time: both ear tops snapped): per side and stateless. The ear zone of the side
  // turned toward the camera (at 12-18 deg the shell there breaks into shards / a dark block over that ear) dissolves into
  // the strands by smoothstep(ramp, yaw) of the view's yaw in the head's frame (deg; pitch does not drive it); the other
  // side's ear zone stays the photo's (opening it put a skin knob and a bristle tuft at that temple / ear front).
  // At rest and in the look-around (+-6 deg + sway) both stay the photo's.
  back: 20,
  seam: { ramp: [8, 14], earShare: 1.0 },
  // lift: the strands under and just behind the shell's kept sides / top are pushed out to the shell's outer surface (an
  // azimuth x elevation envelope of the opaque shell texels the hybrid keeps, built at install, spread a little past its
  // edge) less margin (m) less the strands' outer radius there (pct percentile), at most max (m); none in front (ramps in over az + az[0] .. az + az[1], deg about the side's az:
  // the fringe's strand ends in the shell's alpha must not show through); off under the view takeover
  lift: { margin: 0.003, max: 0.035, az: [-14, -4], cover: [0.04, 0.35], passes: 4, pct: 0.99, on: 1 },
  // the head texture's painted hair (the photo's fringe strokes on the forehead, the smudges at the temples beside the eyes):
  // under the view takeover only (the shell covers them in every live view), a texel darker than the local skin (the mean
  // of its ring neighbours brighter than robust x the rings' mean; radius ring[0..2] in UV) is lifted toward it inside these
  // zones (rest model space, mirrored in x). (r15: not toward the brightest neighbour: that is the lid / eye-corner highlight,
  // it left a pale patch beside the eye and ring echoes in the side views)
  skin: {
    temple: { c: [0.066, 1.668, 0.054], r: [0.028, 0.044, 0.040] },   // (polish H3: was c y 1.672 z 0.058, r 22/34/30 mm)
    foreheadY: [1.684, 1.694], foreheadZ: [0.030, 0.050],
    brow: { c: [0.032, 1.686, 0.086], r: [0.032, 0.010, 0.022] },   // kept (the eyebrows are dark too)
    ring: [0.012, 0.024, 0.045], ratio: [0.92, 0.72],              // lifted fully below ratio[1] x the local skin
                                                                   // (polish H3: + the 0.045 ring, for the wide forehead strokes)
    robust: 0.85,                                                  // the skin taps: brighter than this x the rings' mean (r15)
  },
};
// the weight (rest model space); kmHyC.w is the mix
export const GLSL_HB_W = /* glsl */`
uniform vec4 kmHyC;      // xyz: the axis' point, w: the mix (0 today's hair, 1 the hybrid)
uniform vec4 kmHyAz;     // x: Kyle's right az (deg), y: his left, z: the ramp's half width (deg), w: the view takeover (0..1)
uniform vec4 kmHbTop;    // y from, y full (m), the front / back plane's z (rel.), its ramp's half width (m)
uniform vec4 kmHbEarC;   // the ear (mirrored), w: inflate
uniform vec4 kmHbEarR;
uniform vec4 kmHySeam;   // x: Kyle's right ear zone open (0 the photo's, 1 strands), y: the ear zone's share, z: the side ramp's back half width (deg), w: his left
float kmHbW( vec3 r ) {
  vec3 d = r - kmHyC.xyz;
  float az = degrees( atan( abs( d.x ), d.z ) );
  float a0 = mix( kmHyAz.x, kmHyAz.y, smoothstep( -0.01, 0.01, d.x ) );
  float side = smoothstep( a0 - ( az < a0 ? kmHyAz.z : kmHySeam.z ), a0 + ( az < a0 ? kmHyAz.z : kmHySeam.z ), az );
  float back = 1.0 - smoothstep( kmHbTop.z - kmHbTop.w, kmHbTop.z + kmHbTop.w, d.z );
  float w = mix( side, back, smoothstep( kmHbTop.x, kmHbTop.y, r.y ) );
  float ear = length( ( vec3( abs( r.x ), r.yz ) - kmHbEarC.xyz ) / ( kmHbEarR.xyz * kmHbEarC.w ) );
  w *= mix( smoothstep( 0.85, 1.0, ear ), 1.0, ( d.x < 0.0 ? kmHySeam.x : kmHySeam.w ) * kmHySeam.y );
  return max( w, kmHyAz.w ) * kmHyC.w;
}
`;
// (polish 2026-12-04) the shell's ragged edge, shared by the drawn shell and the shadow pass's shell depth (one place): E > 0
// is cut. fa: the pixel footprint across the strands (m) for the finer octave's fade (0: full detail, e.g. the depth pass).
// Needs GLSL_HB_W before it.
export const GLSL_HB_EDGE = /* glsl */`
uniform vec4 kmHbCut;    // shell level range (x, y), cards level, cap level
uniform vec4 kmHbRag;    // lock groups: width, length; finer: width, length (m)
uniform vec4 kmHbHead;   // the strand frame: centre x, z, radius, centre y (STRANDS.head)
float kmHbHash( vec2 p ) { vec3 q = fract( vec3( p.xyx ) * 0.1031 ); q += dot( q, q.yzx + 33.33 ); return fract( ( q.x + q.y ) * q.z ); }
float kmHbNoise( vec2 p ) {
  vec2 i = floor( p ), f = fract( p ); f = f * f * ( 3.0 - 2.0 * f );
  return mix( mix( kmHbHash( i ), kmHbHash( i + vec2( 1.0, 0.0 ) ), f.x ), mix( kmHbHash( i + vec2( 0.0, 1.0 ) ), kmHbHash( i + vec2( 1.0, 1.0 ) ), f.x ), f.y );
}
vec2 kmHbSpace( vec3 r ) {
  vec3 d = r - vec3( kmHbHead.x, kmHbHead.w, kmHbHead.y );
  return vec2( atan( d.x, d.z ), -acos( clamp( d.y / max( length( d ), 1e-5 ), -1.0, 1.0 ) ) ) * kmHbHead.z;
}
uniform vec4 kmHbFlat;   // (r15 polish) HYBRID.earEdge: side right, left, level
uniform vec2 kmHbFlat2;  // its zone (the inflated ear ellipsoid's size)
float kmHbShellE( vec3 r, float w, float fa ) {
  vec2 s = kmHbSpace( r );
  float g = 0.75 * kmHbNoise( vec2( s.x / kmHbRag.x, s.y / kmHbRag.y ) + vec2( 13.0, 71.0 ) )
          + 0.25 * ( fa > 0.0 ? mix( 0.5, kmHbNoise( vec2( s.x / kmHbRag.z, s.y / kmHbRag.w ) + vec2( 3.0, 29.0 ) ), smoothstep( 1.5, 3.0, kmHbRag.z / fa ) )
                              : kmHbNoise( vec2( s.x / kmHbRag.z, s.y / kmHbRag.w ) + vec2( 3.0, 29.0 ) ) );
  float lv = mix( kmHbCut.x, kmHbCut.y, g );
  {   // (r15 polish) the opened near ear: one level (HYBRID.earEdge; a branch: the views with the ear zone closed keep their
      // bits; drawn only: fa 0 is the shadow pass)
    float f = ( r.x < kmHyC.x ? kmHySeam.x * kmHbFlat.x : kmHySeam.w * kmHbFlat.y ) * kmHySeam.y;
    if ( f > 0.0 && fa > 0.0 ) {
      float ed = length( ( vec3( abs( r.x ), r.yz ) - kmHbEarC.xyz ) / ( kmHbEarR.xyz * kmHbEarC.w ) );
      f *= ( 1.0 - smoothstep( kmHbFlat2.x, kmHbFlat2.y, ed ) ) * ( 1.0 - smoothstep( 0.0, 0.1, kmHyAz.w ) );
      lv = mix( lv, kmHbFlat.z, f );
    }
  }
  return w - lv;
}
`;
function earEdgeSet(u, P) {
  const e = P.earEdge || { side: [0, 0], level: 0.7, zone: [1, 1.5] };
  u.kmHbFlat.value.set(e.side[0], e.side[1], e.level, 0); u.kmHbFlat2.value.set(e.zone[0], e.zone[1]);
}
/** The hybrid's shared uniforms (one set: the shell, cards, cap, the strands and the shadow pass's hair depth materials read
 *  the same objects; kyle_shadows.js setHairCut(hs) uses hs.patchDepth). */
export function hybridUniforms(P = HYBRID) {
  const C = { value: new THREE.Vector4(...P.centre, 0) }, Az = { value: new THREE.Vector4(P.az[0], P.az[1], P.width, 0) };
  const U = {
    kmHyC: C, kmHyAz: Az,
    kmHbTop: { value: new THREE.Vector4(...P.top) },
    kmHbEarC: { value: new THREE.Vector4(...P.ear.c, P.ear.inflate) }, kmHbEarR: { value: new THREE.Vector4(...P.ear.r, 0) },
    kmHbCut: { value: new THREE.Vector4(P.shell[0], P.shell[1], P.cards, P.cap) },
    kmHbTk: { value: new THREE.Vector3(...(P.viewPhoto || [1, 1, 1])) },
    kmHbFlat: { value: new THREE.Vector4() }, kmHbFlat2: { value: new THREE.Vector2() },
    kmHbRag: { value: new THREE.Vector4(...P.rag) },
    kmHbHead: { value: new THREE.Vector4(STRANDS.head.cx, STRANDS.head.cz, STRANDS.head.r, STRANDS.head.cy) },
    kmHySeam: { value: new THREE.Vector4(0, P.seam.earShare, P.back, 0) },
    kmHbEnv: { value: null },                       // the shell's envelope (HairStrands._envelope), RG: R x cover, cover
    kmHbLift: { value: new THREE.Vector4(P.lift.margin, P.lift.max, P.lift.az[0], P.lift.az[1]) },
    kmHbLift2: { value: new THREE.Vector4(P.lift.cover[0], P.lift.cover[1], 0, 0) },
    kmHbLiftOn: { value: 0 },                       // P.lift.on once the envelope is built
  };
  earEdgeSet(U, P);
  return U;
}
// (polish H1) the strands' lift to the shell's envelope near the seam (strand_hair.js; GLSL_HB_W before it): rest-space offset
export const GLSL_HB_LIFT = /* glsl */`
uniform sampler2D kmHbEnv;     // RG: lift (m) x cover, cover (strand_hair.js liftMap)
uniform vec4 kmHbLift;
uniform vec4 kmHbLift2;
uniform float kmHbLiftOn;
vec3 kmHbLiftV( vec3 p ) {
  if ( kmHbLiftOn <= 0.0 ) return vec3( 0.0 );
  vec3 d = p - kmHyC.xyz;
  float r = max( length( d ), 1e-5 );
  float az = degrees( atan( d.x, d.z ) ), el = degrees( asin( clamp( d.y / r, -1.0, 1.0 ) ) );
  vec2 e = texture( kmHbEnv, vec2( ( az + 180.0 ) / 360.0, ( el + 60.0 ) / 150.0 ) ).rg;
  float gap = clamp( e.x / max( e.y, 1e-4 ), 0.0, kmHbLift.y ) * smoothstep( kmHbLift2.x, kmHbLift2.y, e.y );
  float a0 = mix( kmHyAz.x, kmHyAz.y, smoothstep( -0.01, 0.01, d.x ) );
  float wl = smoothstep( a0 + kmHbLift.z, a0 + kmHbLift.w, abs( az ) );
  return d / r * gap * wl * ( 1.0 - kmHyAz.w ) * kmHyC.w * kmHbLiftOn;
}
`;

/** The hybrid's weight W (GLSL_HB_W) on the CPU at mix 1, no view takeover, the seam switch on: rest model space. */
export function hbWeight(r, P = HYBRID) {
  const ss = (a, b, x) => { const t = Math.min(1, Math.max(0, (x - a) / (b - a))); return t * t * (3 - 2 * t); };
  const dx = r.x - P.centre[0], dz = r.z - P.centre[2];
  const az = Math.atan2(Math.abs(dx), dz) * 180 / Math.PI;
  const a0 = P.az[0] + (P.az[1] - P.az[0]) * ss(-0.01, 0.01, dx), h = az < a0 ? P.width : P.back;
  const side = ss(a0 - h, a0 + h, az);
  const back = 1 - ss(P.top[2] - P.top[3], P.top[2] + P.top[3], dz);
  let w = side + (back - side) * ss(P.top[0], P.top[1], r.y);
  const e = P.ear, I = e.inflate;
  const ear = Math.hypot((Math.abs(r.x) - e.c[0]) / (e.r[0] * I), (r.y - e.c[1]) / (e.r[1] * I), (r.z - e.c[2]) / (e.r[2] * I));
  w *= ss(0.85, 1, ear) + (1 - ss(0.85, 1, ear)) * P.seam.earShare;
  return w;
}

export const STRANDS = {
  // the zone (rest model space, m): y fades in below zone.y[1] .. zone.y[0]; z fades out from zone.z[0] to zone.z[1]
  zone: { y: [1.655, 1.690], z: [0.000, 0.030] },
  // the back of the head (unseen by the photo): z behind back.z[1] .. back.z[0], below back.y[1] .. back.y[0] (the crown keeps its look)
  back: { z: [-0.060, -0.030], y: [1.715, 1.750] },
  // the strands' frame: the head's centre and radius (m); across = azimuth about the vertical axis x r, along = the
  // meridian angle from the top x r (the hair falls away from the crown: no smear where the back turns horizontal)
  head: { cx: 0.006, cy: 1.668, cz: -0.004, r: 0.095 },
  // the band the build synthesized along the side outline (hair_band.png: 1 - photo_trust in the photo's framing,
  // from build/verify/r12/tools/make_band_map.py; temple to below the ears on both sides): its weight x band
  band: 1.0,
  // the ears (mirrored in x): the shell lying over them carries the photo's ear, kept as built (ellipsoid centre, radii)
  ear: { c: [0.088, 1.632, -0.003], r: [0.026, 0.036, 0.032] },
  // soft clumps (smooth, no hard partings: those read as ribs): width, length (m), log-albedo contrast
  clump: [0.0035, 0.050], clumpContrast: 0.70,
  // streaks in the hair between the strands, two octaves: width, length (m), log-albedo contrast
  streak: [0.0014, 0.030, 0.60], streak2: [0.0006, 0.020, 0.40],
  // the strands bend gently and irregularly (no regular wave): drift amplitude, its length along and width across (m)
  bend: [0.0020, 0.050, 0.012],
  // three layers of strands: spacing, thickness, length of a stretch, brightness (m; the photo's top hair at the live
  // framing: a lighter 1-px strand every few px over a dark base)
  lines: [[0.00045, 0.00007, 0.035, 0.8], [0.00030, 0.00005, 0.025, 0.6], [0.00090, 0.00010, 0.050, 1.0]],
  lineGain: 0.7,                                    // a strand's albedo over the hair between: x (1 + lineGain)
  gain: 0.85,                                       // x the low-pass colour (after the pattern's mean is put back)
  lowpassLod: 6.0,                                  // mip level of the texture's colour (its lock pattern averages away)
  sheen: { gain: 0.004, power: 60, shift: 0.08, dir: [0, 1, 0.45] },
  // ends: each strand group (width x len, m) ends where the shell's alpha at mip `lod` falls below its own level in
  // band[0]..band[1] (the lock scallops fray into strand ends; coverage is only removed, never added)
  ends: { lod: 3.5, band: [0.35, 0.90], width: 0.0011, len: 0.030 },
  // the outline: where the shell turns away (|N.V| below each strand group's level in graze[0]..graze[1]) the strands
  // thin out, so the hair's silhouette is soft and fibrous instead of a cut edge
  graze: [0.02, 0.12],
  // (round 12b, N1) the lock over the top of Kyle's left ear: the photo's dark hair behind the ear sits on the front
  // curtain's lowest lock, ~4.5 cm in front of the ear along the photo's rays. It lines up in the photo's view; as the
  // head turns it slides over the ear as a black block. It is taken away, tip first, once the view leaves the photo's
  // (theta: the angle between the live view ray and the photo's ray, 0 at rest; ~ the head's turn in degrees).
  // Selection, in the photo's pixels (rows counted down; photoH: the photo's height, its width from the aspect): cols
  // fade in / out, rows fade in (v = row + the ragged offset; from 750: the hair mass above stays whole), and the point
  // at least gap (m) in front of `depth` (its distance from the photo's camera); the left side only (x > head.cx).
  // Live (update() each frame): a switch on theta at one vertex of the lock, removed above flip[1], back below flip[0]
  // (between them it keeps its state: either look is right there; the idle sway stays below ~2.7 deg), eased over
  // `ease` s, so the lock never hangs half removed (an angle ramp alone did, for 1-2 s, when Kyle's look settled near
  // 4 deg). Without update() (stills): by the angle alone, over theta[0]..theta[1]. The cut runs from tip[1] up to
  // tip[0]; rag: the hem's lock groups and strands (width, amplitude; px). The ear-top band the lock hid (its build fill
  // a grey sliver with a dark outline) takes the hair colour as it goes (band: x, rows, gap fades as above; linear albedo).
  lock: {
    on: true, photoH: 1448, cols: [734, 740, 766, 772], rows: [750, 758], depth: 1.4168, gap: [0.012, 0.022],
    tip: [756, 780], flip: [2.9, 3.4], ease: 0.12, theta: [2.9, 4.1], rag: [8, 8, 2, 3],
    band: { cols: [741, 744, 755, 758], rows: [752, 756, 776, 780], gap: [-0.002, 0.001, 0.010, 0.013], colour: [0.0070, 0.0041, 0.0052] },
  },
};

const GLSL_V_PARS = /* glsl */`
uniform vec4 kmHsDeq;
uniform mat4 kmHsPhotoVP;
varying vec3 vKmHsRest;
varying vec3 vKmHsT;
varying vec3 vKmHsPh;
uniform vec3 kmHsPhotoCam;
varying float vKmHsTh;
`;
// after <project_vertex>: theta, the angle (deg) between the view ray and the photo's ray at the point (the photo's ray
// from the rest point, skinned with the head; 0 at rest, since the live camera sits at the photo's camera)
const GLSL_V_THETA = /* glsl */`
{
  vec3 kmHsDph = ( kmHsPhotoCam - vKmHsRest ) / kmHsDeq.w;
#ifdef USE_SKINNING
  kmHsDph = ( skinMatrix * vec4( kmHsDph, 0.0 ) ).xyz;
#endif
  vec3 kmHsA = normalize( mat3( modelViewMatrix ) * kmHsDph ), kmHsB = normalize( -mvPosition.xyz );
  vKmHsTh = degrees( atan( length( cross( kmHsA, kmHsB ) ), dot( kmHsA, kmHsB ) ) );
}
`;
const GLSL_F_PARS = /* glsl */`
uniform float kmHsOn, kmHsDebug;
uniform vec4 kmHsZone, kmHsBack, kmHsHead, kmHsEarC, kmHsEarR;
uniform vec4 kmHsC, kmHsBend, kmHsLn0, kmHsLn1, kmHsLn2;
uniform vec4 kmHsK;     // ln E[exp(contrast x u)] of the clump and streak octaves at full contrast (u: one octave, -1..1)
uniform vec4 kmHsSheen, kmHsSheenDir, kmHsEnds, kmHsEnds2;
varying vec3 vKmHsRest;
varying vec3 vKmHsT;
uniform vec4 kmHsSt, kmHsSt2;
uniform sampler2D kmHsBandMap;
uniform float kmHsBand;
varying vec3 vKmHsPh;
uniform vec3 kmHsPhotoCam;
varying float vKmHsTh;
uniform vec4 kmHsLk, kmHsLkC, kmHsLkR, kmHsLkG, kmHsLkT, kmHsLkRag, kmHsLkBC, kmHsLkBR, kmHsLkBG, kmHsLkBCol;
float kmHsHash( vec2 p ) { vec3 q = fract( vec3( p.xyx ) * 0.1031 ); q += dot( q, q.yzx + 33.33 ); return fract( ( q.x + q.y ) * q.z ); }
// value noise in [0, 1] (four hashes, smooth)
float kmHsNoise( vec2 p ) {
  vec2 i = floor( p ), f = fract( p ); f = f * f * ( 3.0 - 2.0 * f );
  return mix( mix( kmHsHash( i ), kmHsHash( i + vec2( 1.0, 0.0 ) ), f.x ), mix( kmHsHash( i + vec2( 0.0, 1.0 ) ), kmHsHash( i + vec2( 1.0, 1.0 ) ), f.x ), f.y );
}
// 1D value noise along t for the integer id k (one value per cell, smooth between)
float kmHsNoise1( float k, float t ) {
  float i = floor( t ), f = fract( t ); f = f * f * ( 3.0 - 2.0 * f );
  return mix( kmHsHash( vec2( k, i ) ), kmHsHash( vec2( k, i + 1.0 ) ), f );
}
float kmHsZoneW( vec3 r ) {
  float low = ( 1.0 - smoothstep( kmHsZone.x, kmHsZone.y, r.y ) ) * ( 1.0 - smoothstep( kmHsZone.z, kmHsZone.w, r.z ) );
  float back = ( 1.0 - smoothstep( kmHsBack.x, kmHsBack.y, r.z ) ) * ( 1.0 - smoothstep( kmHsBack.z, kmHsBack.w, r.y ) );
  // the build's band (where it projects in the photo's framing)
  vec2 ph = vKmHsPh.xy / max( vKmHsPh.z, 1e-4 ) * 0.5 + 0.5;
  float band = vKmHsPh.z > 0.0 && ph == clamp( ph, 0.0, 1.0 ) ? kmHsBand * texture2D( kmHsBandMap, ph ).r : 0.0;
  float ear = length( ( vec3( abs( r.x ), r.yz ) - kmHsEarC.xyz ) / kmHsEarR.xyz );
  return max( max( low, back ), band ) * smoothstep( 0.8, 1.0, ear );
}
// strand space (m): x = arc length around the head's vertical axis (across the strands), y = minus the arc length down
// the meridian from the top (along them; decreasing downward, as height)
vec2 kmHsSpace( vec3 r ) {
  vec3 d = r - vec3( kmHsHead.x, kmHsHead.w, kmHsHead.y );
  return vec2( atan( d.x, d.z ), -acos( clamp( d.y / max( length( d ), 1e-5 ), -1.0, 1.0 ) ) ) * kmHsHead.z;
}
// one layer of strands: a line per cell of width ln.x (at a random offset), ln.y thick, present over stretches of ~ln.z,
// brightness ~ln.w; drawn at its true thickness against the pixel footprint fa (fainter when thinner than a pixel), and
// where several fall in one pixel, the layer's mean (coverage ln.y / ln.x, presence its mean kmHsC.w, brightness 1): the
// per-strand presence and brightness would alias there as much as the lines themselves
float kmHsLines( float a, float y, vec4 ln, float fa, float seed ) {
  float c = floor( a / ln.x );
  float d = abs( a - ( c + 0.2 + 0.6 * kmHsHash( vec2( c, seed ) ) ) * ln.x );
  float w = max( ln.y, fa );
  float cov = ( ln.y / w ) * ( 1.0 - smoothstep( 0.0, w, d ) );
  float pres = smoothstep( 0.25, 0.6, kmHsNoise1( c + seed * 113.0, y / ln.z + 9.0 * kmHsHash( vec2( c, seed + 3.0 ) ) ) );
  float v = cov * pres * ( 0.5 + kmHsHash( vec2( c, seed + 7.0 ) ) );
  return ln.w * mix( v, ( ln.y / ln.x ) * kmHsC.w, smoothstep( 0.1, 0.25, fa / ln.x ) );
}
// the strand pattern: x = log-albedo offset of the clumps, y = the strands (0 between, ~0.1-0.4 on one), z = the end cut level
vec3 kmHsPattern( vec2 s, float fa ) {
  // a gentle, irregular bend shared by neighbouring strands (b2: how the layers differ)
  vec2 bq = vec2( s.x / kmHsBend.z, s.y / kmHsBend.y );
  float b1 = kmHsNoise( bq + vec2( 7.0, 3.0 ) ) - 0.5, b2 = kmHsNoise( bq * 1.7 + vec2( 19.0, 5.0 ) ) - 0.5;
  float a = s.x + kmHsBend.x * 2.0 * b1;
  // soft clumps (uneven width), two octaves of streaks; each fades out below ~1.5 px across
  float clump = kmHsNoise( vec2( a / kmHsC.x + 0.8 * ( kmHsNoise( vec2( a / ( 2.3 * kmHsC.x ), s.y / kmHsC.y ) + vec2( 41.0, 9.0 ) ) - 0.5 ), s.y / kmHsC.y ) + vec2( 3.0, 17.0 ) );
  float st = kmHsNoise( vec2( a / kmHsSt.x, s.y / kmHsSt.y ) + vec2( 31.0, 0.0 ) );
  float st2 = kmHsNoise( vec2( a / kmHsSt2.x, s.y / kmHsSt2.y ) + vec2( 57.0, 23.0 ) );
  float wC = smoothstep( 1.0, 2.5, kmHsC.x / fa ), wS = smoothstep( 1.0, 2.5, kmHsSt.x / fa ), wS2 = smoothstep( 1.0, 2.5, kmHsSt2.x / fa );
  // each octave's mean brightness is taken out at its own fade (exp(la) averages 1 at any footprint; a fixed correction
  // made the hair darker wherever the fine octaves fade: far, foreshortened, small screens)
  float la = wC * kmHsC.z * ( clump - 0.5 ) * 2.0 + wS * kmHsSt.z * ( st - 0.5 ) * 2.0 + wS2 * kmHsSt2.z * ( st2 - 0.5 ) * 2.0
           - ( kmHsK.x * wC * wC + kmHsK.y * wS * wS + kmHsK.z * wS2 * wS2 );
  // the strands: three layers, each bent a little differently (they cross at shallow angles); lit ones on the crests
  float ln = kmHsLines( a, s.y, kmHsLn0, fa, 1.0 )
           + kmHsLines( a + 0.35 * kmHsBend.x * b2, s.y, kmHsLn1, fa, 2.0 )
           + kmHsLines( a - 0.25 * kmHsBend.x * b2 + 0.0002, s.y, kmHsLn2, fa, 3.0 );
  ln = min( ln * mix( 0.6, 1.4, clump ), 1.0 );
  // where each strand group ends: groups with their own level, slowly varying along the hair
  float cut = kmHsNoise( vec2( a / kmHsEnds2.x, s.y / kmHsEnds2.y ) + vec2( 5.0, 51.0 ) );
  cut = mix( 0.5, cut, smoothstep( 1.0, 2.5, kmHsEnds2.x / fa ) );
  return vec3( la, ln, cut );
}
`;
// after <map_fragment>: colour and ends
const GLSL_F_MAP = /* glsl */`
float kmHsWz = 0.0; vec3 kmHsPat = vec3( 0.0 );
#ifdef USE_MAP
if ( kmHsOn > 0.5 ) {
  kmHsWz = kmHsZoneW( vKmHsRest );
  if ( kmHsWz > 0.002 ) {
    vec2 s = kmHsSpace( vKmHsRest );
    float fa = max( fwidth( s.x ), 1e-7 );
    kmHsPat = kmHsPattern( s, fa );
    // the texture's colour, low-passed (its lock bands and waves average away; its transparent texels are black, so the
    // average is divided by the averaged alpha), times the strand pattern, its mean kept
    vec4 low = textureLod( map, vMapUv, kmHsEnds.w );
    // (no brighter than the build's brightest plausible hair albedo: the ear's colour must not bleed in)
    vec3 hair = min( low.rgb / max( low.a, 0.2 ), vec3( 0.075, 0.055, 0.060 ) ) * exp( kmHsPat.x ) * ( 1.0 + kmHsBend.w * kmHsPat.y ) * kmHsSheen.w;
    diffuseColor.rgb = mix( diffuseColor.rgb, hair * diffuse, kmHsWz );
    // ends: each strand group ends at its own level of the shell's blurred alpha (the lock scallops fray into strands)
    float aBlur = textureLod( map, vMapUv, kmHsEnds.x ).a;
    float thr = mix( kmHsEnds.y, kmHsEnds.z, kmHsPat.z ) * kmHsWz;     // (thresholds grow with the zone weight: no step at its rim)
    float keep = smoothstep( thr - 0.05, thr + 0.05, aBlur );
    // the outline: strands thin out where the shell turns away from the view
    vec3 kmN = normalize( vNormal ) * ( gl_FrontFacing ? 1.0 : -1.0 );
    float ndv = abs( dot( kmN, normalize( vViewPosition ) ) );
    float thrG = mix( kmHsEnds2.z, kmHsEnds2.w, 1.0 - kmHsPat.z ) * kmHsWz;   // (smooth in the cut level: no aliasing)
    float keepG = smoothstep( thrG - 0.03, thrG + 0.03, ndv );
    diffuseColor.a *= mix( 1.0, keep * keepG, smoothstep( 0.0, 0.15, kmHsWz ) );
    if ( kmHsDebug > 0.5 ) {
      if ( kmHsDebug < 1.5 ) diffuseColor.rgb = vec3( kmHsWz, 0.0, 1.0 - kmHsWz ) * 0.05;
      else if ( kmHsDebug < 2.5 ) diffuseColor.rgb = vec3( 0.02 * exp( kmHsPat.x ) * ( 1.0 + kmHsBend.w * kmHsPat.y ) );
      else if ( kmHsDebug < 3.5 ) diffuseColor.rgb = vec3( aBlur * 0.05, keep * 0.05, keepG * 0.05 );
    }
  }
  // (round 12b, N1) the lock over the left ear's top, taken away tip first as the view leaves the photo's (a moving
  // cut at a fixed 0.5 contour, not a fade: alpha-to-coverage keeps cuts crisp and would dither a fade)
  if ( kmHsLk.x > 0.5 ) {
    vec2 kmLkPx = ( vKmHsPh.xy / max( vKmHsPh.z, 1e-4 ) * vec2( 0.5, -0.5 ) + 0.5 ) * kmHsLk.zw;   // photo px, rows down
    float kmLkFa = max( fwidth( kmLkPx.x ), 1e-3 );
    float kmLkF = kmHsLk.y >= 0.0 ? kmHsLk.y * smoothstep( kmHsLkT.z, kmHsLkT.w, vKmHsTh ) : smoothstep( kmHsLkT.x, kmHsLkT.y, vKmHsTh );
    float kmLkSel = 0.0, kmLkB = 0.0;
    if ( kmLkF > 0.0 && vKmHsPh.z > 0.0 && vKmHsRest.x > kmHsHead.x ) {
      float fr = kmHsLkG.z - length( vKmHsRest - kmHsPhotoCam );        // how far in front of the ear (m)
      float wx = smoothstep( kmHsLkC.x, kmHsLkC.y, kmLkPx.x ) * ( 1.0 - smoothstep( kmHsLkC.z, kmHsLkC.w, kmLkPx.x ) );
      // the hem: lock groups and strands, a function of the column only (one monotone cut per column: no islands)
      float rag = kmHsLkRag.y * ( 2.0 * kmHsNoise1( 17.0, kmLkPx.x / kmHsLkRag.x ) - 1.0 )
                + kmHsLkRag.w * ( 2.0 * kmHsNoise1( 29.0, kmLkPx.x / kmHsLkRag.z ) - 1.0 ) * smoothstep( 1.0, 2.5, kmHsLkRag.z / kmLkFa );
      float v = kmLkPx.y + rag;
      float t = clamp( ( v - kmHsLkR.z ) / ( kmHsLkR.w - kmHsLkR.z ), 0.0, 1.0 );   // 1 at the tip
      float fro = 1.0 - 1.3 * kmLkF;
      kmLkSel = wx * smoothstep( kmHsLkR.x, kmHsLkR.y, v ) * smoothstep( kmHsLkG.x, kmHsLkG.y, fr );
      diffuseColor.a *= 1.0 - smoothstep( 0.46, 0.54, kmLkSel * smoothstep( fro, fro + 0.3, t ) );
      // the ear-top band the lock hid takes the hair's colour
      kmLkB = smoothstep( kmHsLkBC.x, kmHsLkBC.y, kmLkPx.x ) * ( 1.0 - smoothstep( kmHsLkBC.z, kmHsLkBC.w, kmLkPx.x ) )
            * smoothstep( kmHsLkBR.x, kmHsLkBR.y, kmLkPx.y ) * ( 1.0 - smoothstep( kmHsLkBR.z, kmHsLkBR.w, kmLkPx.y ) )
            * smoothstep( kmHsLkBG.x, kmHsLkBG.y, fr ) * ( 1.0 - smoothstep( kmHsLkBG.z, kmHsLkBG.w, fr ) ) * kmHsLkBCol.w;
      diffuseColor.rgb = mix( diffuseColor.rgb, kmHsLkBCol.rgb * diffuse, kmLkB * kmLkF );
    }
    if ( kmHsDebug > 3.5 && kmHsDebug < 4.5 ) diffuseColor.rgb = vec3( kmLkSel, kmLkF, kmLkB ) * 0.05;
  }
}
#endif
`;
// before <opaque_fragment>: the sheen (Kajiya-Kay along the strands, light from the sky above)
// (web port, the hybrid) after GLSL_F_MAP: the shell is kept where W is below its lock group's level (ragged, strand-like
// ends; antialiased over a pixel through the shell's own alpha-to-coverage)
const GLSL_F_HB = /* glsl */`
if ( kmHyC.w > 0.0 ) {
  float kmHbw = kmHbWP( vKmHsRest, kmHbTk.x );
  // two octaves of lock groups; the finer one fades out below ~2 px across (no pixel noise on the edge)
  float kmHbFa = max( fwidth( kmHbSpace( vKmHsRest ).x ), 1e-7 );
  float kmHbE = kmHbShellE( vKmHsRest, kmHbw, kmHbFa );
  float kmHbFw = max( fwidth( kmHbE ), 1e-4 );
  float kmHbKeep = kmHbw > 0.0 ? 1.0 - smoothstep( -kmHbFw, kmHbFw, kmHbE ) : 1.0;
  diffuseColor.a *= kmHbKeep;
  if ( kmHsDebug > 4.5 && kmHsDebug < 5.5 ) diffuseColor.rgb = vec3( kmHbw, kmHbKeep, 0.0 ) * 0.05;
}
`;
// (r15 review) the photo's hair (the shell, the cards, the cap): W with its own floor under the view takeover (HYBRID.viewPhoto);
// a branch on the takeover: the live views (no takeover) keep their bits
const GLSL_HB_WP = /* glsl */`
uniform vec3 kmHbTk;
float kmHbWP( vec3 r, float k ) {
  float w = kmHbW( r );
  if ( kmHyAz.w > 0.0 ) w = max( w, min( 1.0, kmHyAz.w * k ) * kmHyC.w );
  return w;
}
`;
// (web port, the hybrid) the cards and the cap: kept where W is below a level (kmHbLevel)
const GLSL_HB_CUT_V = /* glsl */`
uniform vec4 kmHbDeq;
varying vec3 vKmHbRest;
`;
const GLSL_HB_CUT_F = /* glsl */`
varying vec3 vKmHbRest;
uniform float kmHbLevel;
`;
// (web port, the hybrid) the skin under the takeover: the painted hair lifted toward the skin around it (HYBRID.skin)
const GLSL_HB_SKIN_F = /* glsl */`
uniform vec4 kmHySkT;      // temple ellipsoid centre (mirrored x), w: forehead y from
uniform vec4 kmHySkTR;     // its radii, w: forehead y full
uniform vec4 kmHySkB;      // brow ellipsoid centre, w: forehead z from
uniform vec4 kmHySkBR;     // its radii, w: forehead z full
uniform vec4 kmHySkP;      // ring radii (UV), ratio full, ratio none
uniform vec4 kmHySkP2;     // x: the third ring's radius (UV), y: the skin taps' cut (x the rings' mean)
uniform vec3 kmHbTk;       // (r15 review) z: the pace of the cut under the takeover (HYBRID.viewPhoto)
`;
const GLSL_HB_SKIN = /* glsl */`
#ifdef USE_MAP
{
  float kmT = min( 1.0, kmHyAz.w * kmHbTk.z ) * kmHyC.w;     // (r15 review: at the strands' pace, HYBRID.viewPhoto)
  if ( kmT > 0.0 ) {
    vec3 kq = vec3( abs( vKmHbRest.x ), vKmHbRest.yz );
    float kzt = 1.0 - smoothstep( 0.8, 1.0, length( ( kq - kmHySkT.xyz ) / kmHySkTR.xyz ) );
    float kzf = smoothstep( kmHySkT.w, kmHySkTR.w, kq.y ) * smoothstep( kmHySkB.w, kmHySkBR.w, kq.z );
    float kbr = 1.0 - smoothstep( 0.8, 1.0, length( ( kq - kmHySkB.xyz ) / kmHySkBR.xyz ) );
    float kz = max( kzt, kzf ) * ( 1.0 - kbr ) * kmT;
    if ( kz > 0.0 ) {
      vec3 klw = vec3( 0.2126, 0.7152, 0.0722 );
      vec3 kcs[24]; float kls[24]; float kmu = 0.0;
      for ( int i = 0; i < 24; i ++ ) {
        float kang = float( i ) * 0.3926991 + ( i >= 8 && i < 16 ? 0.19634954 : 0.0 ) + ( i >= 16 ? 0.0981748 : 0.0 );
        vec2 ko = vec2( cos( kang ), sin( kang ) ) * ( i >= 16 ? kmHySkP2.x : i >= 8 ? kmHySkP.y : kmHySkP.x );
        kcs[i] = texture2D( map, vMapUv + ko ).rgb; kls[i] = dot( kcs[i], klw ); kmu += kls[i];
      }
      // the local skin: the mean of the ring taps brighter than kmHySkP2.y x the rings' mean (the hair taps left out);
      // not the brightest tap (r15: that is the lid / eye-corner / nose-side highlight, it left a pale patch and ring echoes)
      kmu *= kmHySkP2.y / 24.0;
      vec3 kbest = vec3( 0.0 ); float kn = 0.0;
      for ( int i = 0; i < 24; i ++ ) { float kw = step( kmu, kls[i] ); kbest += kcs[i] * kw; kn += kw; }
      kbest /= max( kn, 1.0 ); float kLb = dot( kbest, klw );
      float kr = dot( sampledDiffuseColor.rgb, klw ) / max( kLb, 1e-4 );
      float ka = kz * ( 1.0 - smoothstep( kmHySkP.w, kmHySkP.z, kr ) );
      diffuseColor.rgb = mix( diffuseColor.rgb, diffuseColor.rgb / max( sampledDiffuseColor.rgb, vec3( 1e-4 ) ) * kbest, ka );
    }
  }
}
#endif
`;

const GLSL_F_SHEEN = /* glsl */`
#ifdef USE_MAP
if ( kmHsOn > 0.5 && kmHsWz > 0.002 && kmHsDebug < 0.5 ) {
  vec3 Tv = normalize( vKmHsT );
  vec3 Nv = normalize( normal );
  Tv = normalize( Tv - Nv * dot( Nv, Tv ) + 1e-5 );
  vec3 Lv = normalize( ( viewMatrix * vec4( kmHsSheenDir.xyz, 0.0 ) ).xyz );
  vec3 Vv = normalize( vViewPosition );
  vec3 Hh = normalize( Lv + Vv );
  float th = dot( Tv + Nv * kmHsSheen.z, Hh );
  float kk = pow( max( 1.0 - th * th, 0.0 ), 0.5 * kmHsSheen.y );
  float lum = dot( reflectedLight.indirectDiffuse / max( diffuseColor.rgb, vec3( 1e-4 ) ), vec3( 0.2126, 0.7152, 0.0722 ) );
  outgoingLight += kmHsWz * kmHsSheen.x * kk * ( 0.7 + 0.6 * clamp( 4.0 * kmHsPat.y, 0.0, 1.0 ) ) * lum * mix( vec3( 1.0 ), diffuseColor.rgb / max( dot( diffuseColor.rgb, vec3( 0.333 ) ), 1e-4 ), 0.35 );
}
#endif
`;

export class HairStrands {
  /** @param {{scene: THREE.Object3D}|THREE.Object3D} gltf  the character (bones at rest) */
  /** @param {{camPos: THREE.Vector3, quat: THREE.Quaternion, vfov: number, aspect: number}|null} photoCam  the photo's
   *  camera in world space (vfov in radians), for the build's band; null: no band */
  constructor(gltf, { params = STRANDS, photoCam = null, lock = true, hybrid = false } = {}) {
    this.root = gltf.scene || gltf;
    this.P = params;
    // (web port) the hybrid's cut: its uniforms (shared with strand_hair.js) and the cards / cap it also cuts
    this.hb = hybrid ? hybridUniforms(HYBRID) : null;
    this.hbMeshes = [];
    this.mesh = null;
    this.installed = false;
    const P = params;
    this.u = {
      kmHsOn: { value: 1 }, kmHsDebug: { value: 0 },
      kmHsZone: { value: new THREE.Vector4(P.zone.y[0], P.zone.y[1], P.zone.z[0], P.zone.z[1]) },
      kmHsBack: { value: new THREE.Vector4(P.back.z[0], P.back.z[1], P.back.y[0], P.back.y[1]) },
      kmHsHead: { value: new THREE.Vector4(P.head.cx, P.head.cz, P.head.r, P.head.cy) },
      kmHsEarC: { value: new THREE.Vector4(...P.ear.c, 0) }, kmHsEarR: { value: new THREE.Vector4(...P.ear.r, 0) },
      kmHsBand: { value: photoCam ? P.band : 0 }, kmHsBandMap: { value: null },
      kmHsC: { value: new THREE.Vector4(P.clump[0], P.clump[1], P.clumpContrast, presMean()) },
      kmHsBend: { value: new THREE.Vector4(P.bend[0], P.bend[1], P.bend[2], P.lineGain) },
      kmHsLn0: { value: new THREE.Vector4(...P.lines[0]) }, kmHsLn1: { value: new THREE.Vector4(...P.lines[1]) },
      kmHsLn2: { value: new THREE.Vector4(...P.lines[2]) },
      kmHsSt: { value: new THREE.Vector4(...P.streak, 0) }, kmHsSt2: { value: new THREE.Vector4(...P.streak2, 0) },
      kmHsK: { value: new THREE.Vector4(...octaveLogMeans(P), 0) },
      kmHsSheen: { value: new THREE.Vector4(P.sheen.gain, P.sheen.power, P.sheen.shift, 1) },
      kmHsSheenDir: { value: new THREE.Vector4(...new THREE.Vector3(...P.sheen.dir).normalize().toArray(), 0) },
      kmHsEnds: { value: new THREE.Vector4(P.ends.lod, P.ends.band[0], P.ends.band[1], P.lowpassLod) },
      kmHsEnds2: { value: new THREE.Vector4(P.ends.width, P.ends.len, P.graze[0], P.graze[1]) },
      kmHsPhotoCam: { value: new THREE.Vector3() },
      kmHsLk: { value: new THREE.Vector4() }, kmHsLkC: { value: new THREE.Vector4() }, kmHsLkR: { value: new THREE.Vector4() },
      kmHsLkG: { value: new THREE.Vector4() }, kmHsLkT: { value: new THREE.Vector4() }, kmHsLkRag: { value: new THREE.Vector4() },
      kmHsLkBC: { value: new THREE.Vector4() }, kmHsLkBR: { value: new THREE.Vector4() }, kmHsLkBG: { value: new THREE.Vector4() },
      kmHsLkBCol: { value: new THREE.Vector4() },
    };
    this.u.kmHsSheen.value.w = P.gain * meanFix(P);
    this.lockS = -1;                 // (N1) the lock's removal: -1 by the view angle alone; 0..1 set (update() sets it)
    this.lockAuto = true;            // update() drives lockS (harness stills turn it off and set lockS themselves)
    this.lockCount = 0; this.lockRep = null; this._lk = null;
    this.root.updateMatrixWorld(true);
    const rootInv = this.root.matrixWorld.clone().invert();
    // rest space -> the photo's clip space (the band map is in the photo's framing)
    this.photoVP = new THREE.Matrix4();
    if (photoCam) {
      const cam = new THREE.PerspectiveCamera(photoCam.vfov * 180 / Math.PI, photoCam.aspect, 0.05, 100);
      cam.position.copy(photoCam.camPos); cam.quaternion.copy(photoCam.quat); cam.updateMatrixWorld(true); cam.updateProjectionMatrix();
      this.photoVP.multiplyMatrices(cam.projectionMatrix, cam.matrixWorldInverse).multiply(this.root.matrixWorld);
      const tex = new THREE.TextureLoader().load(new URL('./hair_band.png', import.meta.url).href, undefined, undefined,
        () => { console.warn('HairStrands: hair_band.png did not load: the side band keeps the build\'s look'); });
      tex.colorSpace = THREE.NoColorSpace;
      tex.wrapS = tex.wrapT = THREE.ClampToEdgeWrapping;
      this.u.kmHsBandMap.value = tex;
    }
    this.root.traverse((o) => {
      if (o.isMesh && o.name === 'KM_HairShell' && !this.mesh) {
        const deq = restTransform(o, rootInv);
        if (deq) { this.mesh = o; this.deq = deq; }
      }
      if (this.hb && o.isMesh && o.name === 'KM_Head' && !this.hbSkin) {
        const deq = restTransform(o, rootInv);
        if (deq) this.hbSkin = { mesh: o, deq };
      }
      if (this.hb && o.isMesh && (o.name === 'KM_Hair' || o.name === 'KM_HairCap')) {
        const deq = restTransform(o, rootInv);
        if (deq) this.hbMeshes.push({ mesh: o, deq, kind: o.name === 'KM_Hair' ? 'cards' : 'cap' });
        else console.warn(`HairStrands: ${o.name} has no uniform rest transform: not cut for the hybrid hair`);
      }
    });
    if (!this.mesh) console.warn('HairStrands: no KM_HairShell with a uniform rest transform: the hair stays as built');
    // (N1) the lock: the photo's camera in rest space, and a check that the selection finds the lock in this GLB
    this.lockOk = false;
    if (photoCam && this.mesh) {
      this.u.kmHsPhotoCam.value.copy(photoCam.camPos).applyMatrix4(rootInv);
      this.photoSize = [P.lock.photoH * photoCam.aspect, P.lock.photoH];
      const { n, rep } = this.countLock();
      this.lockCount = n;
      this.lockOk = this.lockCount >= 30 && this.lockCount <= 160;
      if (!this.lockOk) console.warn(`HairStrands: the left-ear lock selection found ${this.lockCount} vertices (expected ~50-110): left as built`);
      else {
        // the switch's vertex (the one nearest the lock's centre) and a point 1 cm from it toward the photo's camera
        const p0 = new THREE.Vector3().fromBufferAttribute(this.mesh.geometry.attributes.position, rep);
        const rest = p0.clone().multiplyScalar(this.deq.w).add(new THREE.Vector3(this.deq.x, this.deq.y, this.deq.z));
        const p1 = this.u.kmHsPhotoCam.value.clone().sub(rest).normalize().multiplyScalar(0.01 / this.deq.w).add(p0);
        this.lockRep = { i: rep, p0, p1, a: new THREE.Vector3(), b: new THREE.Vector3(), c: new THREE.Vector3() };
      }
    }
    this.lockUniforms();
    this.lock = lock;
    // (web port, the hybrid) the view takeover's vertex: the shell's vertex nearest the fringe's front, and a point 1 cm
    // from it toward the photo's camera
    this.viewRep = null; this.viewS = -1; this.theta = 0; this.seamS = null; this.seamYaw = 0;
    if (this.hb && this.mesh && photoCam) {
      const pos = this.mesh.geometry.attributes.position, d = this.deq, q = new THREE.Vector3(), want = new THREE.Vector3(0.006, 1.70, 0.10);
      let best = Infinity, rep = -1;
      for (let i = 0; i < pos.count; i++) {
        q.fromBufferAttribute(pos, i).multiplyScalar(d.w).add(new THREE.Vector3(d.x, d.y, d.z));
        const e = q.distanceTo(want);
        if (e < best) { best = e; rep = i; }
      }
      const p0 = new THREE.Vector3().fromBufferAttribute(pos, rep);
      const rest = p0.clone().multiplyScalar(d.w).add(new THREE.Vector3(d.x, d.y, d.z));
      const p1 = this.u.kmHsPhotoCam.value.clone().sub(rest).normalize().multiplyScalar(0.01 / d.w).add(p0);
      this.viewRep = { i: rep, p0, p1, a: new THREE.Vector3(), b: new THREE.Vector3(), c: new THREE.Vector3(), mm: best * 1000 };
    }
    this._seam = null;
    if (this.hb && this.mesh) {
      try { this._envelope(); } catch (err) { console.warn(`HairStrands: no shell envelope (${err.message}): the strands are not lifted`); }
    }
  }

  /** (polish H1) The shell's outer envelope about HYBRID.centre: per (azimuth, elevation) bin (5 deg; az -180..180, el
   *  -60..90) the largest radius of its opaque texels the hybrid keeps (alpha >= 0.5 at 10 points on every triangle; W below
   *  HYBRID.shell[1] at mix 1, no takeover, seam on). strand_hair.js liftMap makes the lift field from it (GLSL_HB_LIFT). */
  _envelope() {
    const m = this.mesh, g = m.geometry, pos = g.attributes.position, uv = g.attributes.uv, img = m.material?.map?.image;
    if (!uv || !img) throw new Error('no uv / map');
    const S = 256, cv = typeof OffscreenCanvas === 'function' ? new OffscreenCanvas(S, S) : Object.assign(document.createElement('canvas'), { width: S, height: S });
    const cx = cv.getContext('2d', { willReadFrequently: true });
    cx.drawImage(img, 0, 0, S, S);
    const A = cx.getImageData(0, 0, S, S).data, flipY = m.material.map.flipY;
    const NA = 72, NE = 30, R = new Float32Array(NA * NE), d = this.deq, c = HYBRID.centre;
    const idx = g.index ? g.index.array : null, nt = idx ? idx.length / 3 : pos.count / 3;
    const P = [new THREE.Vector3(), new THREE.Vector3(), new THREE.Vector3()], U = [new THREE.Vector2(), new THREE.Vector2(), new THREE.Vector2()];
    const q = new THREE.Vector3(), t = new THREE.Vector2();
    const B = [[1, 0, 0], [0, 1, 0], [0, 0, 1], [1 / 3, 1 / 3, 1 / 3], [0.5, 0.5, 0], [0, 0.5, 0.5], [0.5, 0, 0.5], [2 / 3, 1 / 6, 1 / 6], [1 / 6, 2 / 3, 1 / 6], [1 / 6, 1 / 6, 2 / 3]];
    for (let f = 0; f < nt; f++) {
      for (let k = 0; k < 3; k++) {
        const i = idx ? idx[f * 3 + k] : f * 3 + k;
        P[k].fromBufferAttribute(pos, i).multiplyScalar(d.w); P[k].x += d.x; P[k].y += d.y; P[k].z += d.z;
        U[k].fromBufferAttribute(uv, i);
      }
      for (const [a, b, e] of B) {
        t.set(U[0].x * a + U[1].x * b + U[2].x * e, U[0].y * a + U[1].y * b + U[2].y * e);
        const px = Math.min(S - 1, Math.max(0, Math.floor((t.x - Math.floor(t.x)) * S)));
        const tv = t.y - Math.floor(t.y), py = Math.min(S - 1, Math.max(0, Math.floor((flipY ? 1 - tv : tv) * S)));
        if (A[(py * S + px) * 4 + 3] < 128) continue;
        q.set(P[0].x * a + P[1].x * b + P[2].x * e, P[0].y * a + P[1].y * b + P[2].y * e, P[0].z * a + P[1].z * b + P[2].z * e);
        if (hbWeight(q) >= HYBRID.shell[1]) continue;      // only the shell the hybrid keeps (mix 1, no takeover, turned)
        q.set(P[0].x * a + P[1].x * b + P[2].x * e - c[0], P[0].y * a + P[1].y * b + P[2].y * e - c[1], P[0].z * a + P[1].z * b + P[2].z * e - c[2]);
        const r = q.length(), az = Math.atan2(q.x, q.z) * 180 / Math.PI, el = Math.asin(Math.max(-1, Math.min(1, q.y / r))) * 180 / Math.PI;
        const ia = Math.min(NA - 1, Math.floor((az + 180) / 5)), ie = Math.floor((el + 60) / 5);
        if (ie < 0 || ie >= NE) continue;
        if (r > R[ie * NA + ia]) R[ie * NA + ia] = r;
      }
    }
    // the strands (strand_hair.js liftMap) turn this into the lift field (their own outer envelope against it)
    this.envelope = { NA, NE, R, centre: c.slice() };
    this.hb.kmHbEnv.shell = this.envelope;
  }

  get enabled() { return this.u.kmHsOn.value > 0.5; }
  set enabled(v) { this.u.kmHsOn.value = v ? 1 : 0; }
  get debug() { return this.u.kmHsDebug.value; }
  /** 0 off, 1 zone weight, 2 strand pattern, 3 ends, 4 the N1 lock (r selection, g removal, b band), 5 the hybrid's cut
   *  (r W, g kept) */
  set debug(v) { this.u.kmHsDebug.value = +v || 0; }
  /** (N1) the left-ear lock's removal on / off (on only where the install check found the lock) */
  get lock() { return this.u.kmHsLk.value.x > 0.5; }
  set lock(v) { this._lockWant = !!v; this.u.kmHsLk.value.x = v && this.lockOk && this.P.lock.on ? 1 : 0; }
  get lockS() { return this.u.kmHsLk.value.y; }
  set lockS(v) { this.u.kmHsLk.value.y = v; }

  /** (N1) Each frame, after the pose and the camera: the lock's switch (see STRANDS.lock). The bones' world matrices are
   *  the last drawn frame's (a frame late: the switch has a margin of half a degree). */
  update(dt, camera) {
    this._seamStep(camera);
    const R = this.lockRep;
    if (!R || !this.lockAuto || !this.lock || !camera) return;
    const th = this.lockTheta(camera.getWorldPosition(R.c)), [off, on] = this.P.lock.flip;
    if (!this._lk) this._lk = { t: th > on ? 1 : 0, s: th > on ? 1 : 0, th };
    const k = this._lk;
    k.th = th;
    if (th > on) k.t = 1; else if (th < off) k.t = 0;
    k.s += (k.t - k.s) * (1 - Math.exp(-Math.max(+dt || 0, 0) / Math.max(this.P.lock.ease, 1e-3)));
    this.lockS = k.s;
  }

  /** (fix pass) The seam (HYBRID.seam): a function of the view only (no state, no ease). The view's yaw in the head's frame
   *  (deg, signed: + = the camera toward Kyle's left of the photo's ray at the fringe) opens the ear zone on the side turned
   *  toward the camera: his left (kmHySeam.w) for + yaw, his right (kmHySeam.x) for - yaw. */
  _seamStep(camera) {
    if (!this.hb || !this.viewRep || !camera) return;
    if (Array.isArray(this.seamS)) { this.hb.kmHySeam.value.x = this.seamS[0]; this.hb.kmHySeam.value.w = this.seamS[1]; return; }   // (tests) set
    const y = this.viewYaw(camera), [a, b] = HYBRID.seam.ramp;
    const ss = (x) => { const t = Math.min(1, Math.max(0, (x - a) / (b - a))); return t * t * (3 - 2 * t); };
    this.seamYaw = y;
    this.hb.kmHySeam.value.x = ss(-y);
    this.hb.kmHySeam.value.w = ss(y);
  }

  /** (fix pass) The view's signed yaw (deg) at the fringe in the head's frame: the angle about the head's vertical axis
   *  between the photo's ray (skinned with the head) and the ray to the camera; + = the camera on Kyle's left (+x). */
  viewYaw(camera) {
    const R = this.viewRep, m = this.mesh;
    if (!R) return 0;
    if (!R.px) {        // the head's +x and +y (model) at the rep vertex, as rest-space offsets of 1 cm
      const s = 0.01 / this.deq.w;
      R.px = R.p0.clone().add(new THREE.Vector3(s, 0, 0)); R.py = R.p0.clone().add(new THREE.Vector3(0, s, 0));
      R.e = [new THREE.Vector3(), new THREE.Vector3(), new THREE.Vector3(), new THREE.Vector3(), new THREE.Vector3()];
    }
    const [a, x, yv, ray, v] = R.e;
    m.applyBoneTransform(R.i, a.copy(R.p0)).applyMatrix4(m.matrixWorld);
    m.applyBoneTransform(R.i, x.copy(R.px)).applyMatrix4(m.matrixWorld).sub(a).normalize();
    m.applyBoneTransform(R.i, yv.copy(R.py)).applyMatrix4(m.matrixWorld).sub(a).normalize();
    m.applyBoneTransform(R.i, ray.copy(R.p1)).applyMatrix4(m.matrixWorld).sub(a).normalize();
    camera.getWorldPosition(v).sub(a).normalize();
    // both rays in the head's horizontal plane (normal yv); the signed angle about yv (+z toward +x is + about +y)
    ray.addScaledVector(yv, -ray.dot(yv)); v.addScaledVector(yv, -v.dot(yv));
    return Math.atan2(x.crossVectors(ray, v).dot(yv), ray.dot(v)) * 180 / Math.PI;
  }

  /** The angle (deg) at the lock between the photo's ray (skinned with the head) and the ray to `camPos` (world). */
  lockTheta(camPos) { return this._theta(this.lockRep, camPos); }

  /** (web port, the hybrid) The view takeover for the camera about to draw (main.js drawScene; never the shadow pass's light
   *  cameras): theta at the front of the fringe -> kmHyAz.w = smoothstep(HYBRID.view, theta). hs.viewS >= 0 sets it. */
  setView(camera) {
    if (!this.hb || !this.viewRep) return;
    this._seamStep(camera);       // (fix pass) the seam for this view too (stateless)
    let v = this.viewS;
    if (!(v >= 0)) {
      this.theta = this._theta(this.viewRep, camera.getWorldPosition(this.viewRep.c));
      const [a, b] = HYBRID.view, t = Math.min(1, Math.max(0, (this.theta - a) / (b - a)));
      v = t * t * (3 - 2 * t);
    }
    this.hb.kmHyAz.value.w = v;
  }

  _theta(R, camPos) {
    const m = this.mesh;
    m.applyBoneTransform(R.i, R.a.copy(R.p0)).applyMatrix4(m.matrixWorld);
    m.applyBoneTransform(R.i, R.b.copy(R.p1)).applyMatrix4(m.matrixWorld);
    R.b.sub(R.a).normalize();
    const v = R.a.sub(camPos).negate().normalize();     // (R.a: now the point -> the camera)
    const cr = v.y * R.b.z - v.z * R.b.y, cg = v.z * R.b.x - v.x * R.b.z, cb = v.x * R.b.y - v.y * R.b.x;
    return Math.atan2(Math.hypot(cr, cg, cb), v.dot(R.b)) * 180 / Math.PI;
  }

  /** Shell vertices the lock selection takes (its photo window, the row fade-in without the hem's rag, the depth gap),
   *  and the one nearest their centre. */
  countLock() {
    const L = this.P.lock, pos = this.mesh.geometry.attributes.position, d = this.deq, cam = this.u.kmHsPhotoCam.value;
    const [W, H] = this.photoSize, ss = (a, b, x) => { const t = Math.min(1, Math.max(0, (x - a) / (b - a))); return t * t * (3 - 2 * t); };
    const r = new THREE.Vector3(), c = new THREE.Vector4(), cen = new THREE.Vector3(), sel = [];
    let n = 0;
    for (let i = 0; i < pos.count; i++) {
      r.fromBufferAttribute(pos, i).multiplyScalar(d.w).add(new THREE.Vector3(d.x, d.y, d.z));
      if (r.x <= this.P.head.cx) continue;
      c.set(r.x, r.y, r.z, 1).applyMatrix4(this.photoVP);
      if (c.w <= 0) continue;
      const px = (c.x / c.w * 0.5 + 0.5) * W, py = (0.5 - c.y / c.w * 0.5) * H;
      const s = ss(L.cols[0], L.cols[1], px) * (1 - ss(L.cols[2], L.cols[3], px)) * ss(L.rows[0], L.rows[1], py)
        * ss(L.gap[0], L.gap[1], L.depth - r.distanceTo(cam));
      if (s > 0.5) { n++; sel.push(i); cen.add(r); }
    }
    if (!n) return { n, rep: -1 };
    cen.divideScalar(n);
    let rep = sel[0], best = Infinity;
    for (const i of sel) {
      const q = r.fromBufferAttribute(pos, i).multiplyScalar(d.w).add(new THREE.Vector3(d.x, d.y, d.z)).distanceTo(cen);
      if (q < best) { best = q; rep = i; }
    }
    return { n, rep };
  }

  lockUniforms() {
    const L = this.P.lock, u = this.u, B = L.band;
    u.kmHsLk.value.set(u.kmHsLk.value.x, this.lockS ?? -1, ...(this.photoSize || [1, 1]));
    u.kmHsLkC.value.set(...L.cols);
    u.kmHsLkR.value.set(L.rows[0], L.rows[1], L.tip[0], L.tip[1]);
    u.kmHsLkG.value.set(L.gap[0], L.gap[1], L.depth, 0);
    u.kmHsLkT.value.set(L.theta[0], L.theta[1], 1.0, 2.0);      // (zw: no removal within 1-2 deg of the photo's view, even when set)
    u.kmHsLkRag.value.set(...L.rag);
    u.kmHsLkBC.value.set(...B.cols); u.kmHsLkBR.value.set(...B.rows); u.kmHsLkBG.value.set(...B.gap);
    u.kmHsLkBCol.value.set(...B.colour, 1);
  }

  /** Patch the shell's material (once; chained after any earlier patch such as the breeze's). */
  install() {
    if (this.installed || !this.mesh) return this;
    this.installed = true;
    const m = this.mesh.material;
    if (!m || m.userData.kmStrands) return this;
    m.userData.kmStrands = true;
    const uniforms = { ...this.u, kmHsDeq: { value: this.deq.clone() }, kmHsPhotoVP: { value: this.photoVP }, ...(this.hb || {}) };
    const hb = !!this.hb;
    const prev = m.onBeforeCompile;
    const prevKey = m.customProgramCacheKey;
    m.onBeforeCompile = (shader, r) => {
      if (prev && prev !== THREE.Material.prototype.onBeforeCompile) prev.call(m, shader, r);
      Object.assign(shader.uniforms, uniforms);
      shader.vertexShader = shader.vertexShader
        .replace('void main() {', GLSL_V_PARS + '\nvoid main() {')
        .replace('#include <begin_vertex>', '#include <begin_vertex>\n\tvKmHsRest = kmHsDeq.w * position + kmHsDeq.xyz;\n'
          + '\tvKmHsPh = ( kmHsPhotoVP * vec4( vKmHsRest, 1.0 ) ).xyw;')
        // the strands' direction (rest up, along the hair's fall) in view space, skinned with the head
        .replace('#include <defaultnormal_vertex>', '#include <defaultnormal_vertex>\n\tvec3 kmHsUp = vec3( 0.0, 1.0, 0.0 );\n'
          + '#ifdef USE_SKINNING\n\tkmHsUp = ( skinMatrix * vec4( kmHsUp, 0.0 ) ).xyz;\n#endif\n\tvKmHsT = normalize( mat3( modelViewMatrix ) * kmHsUp );')
        .replace('#include <project_vertex>', '#include <project_vertex>\n' + GLSL_V_THETA);
      shader.fragmentShader = shader.fragmentShader
        .replace('void main() {', GLSL_F_PARS + (hb ? GLSL_HB_W + GLSL_HB_WP + GLSL_HB_EDGE : '') + '\nvoid main() {')
        .replace('#include <map_fragment>', '#include <map_fragment>\n' + GLSL_F_MAP + (hb ? GLSL_F_HB : ''))
        .replace('#include <opaque_fragment>', GLSL_F_SHEEN + '\n#include <opaque_fragment>');
    };
    // (the hybrid's cut has its own key: without it the program is today's)
    m.customProgramCacheKey = () => `${prevKey.call(m)}|km-strands14${hb ? '|km-hb1' : ''}`;
    m.needsUpdate = true;
    for (const h of this.hbMeshes) this._patchCut(h);
    if (this.hbSkin) this._patchSkin(this.hbSkin);
    return this;
  }

  /** (web port, the hybrid) The cards / the cap: kept where W is below HYBRID.cards / HYBRID.cap (alpha for the cards, through
   *  their alpha-to-coverage; a discard for the opaque cap). */
  _patchCut({ mesh, deq, kind }) {
    for (const m of Array.isArray(mesh.material) ? mesh.material : [mesh.material]) {
      if (!m || m.userData.kmHbCut) continue;
      m.userData.kmHbCut = kind;
      const cut = this.hb.kmHbCut.value;
      const level = Object.defineProperty({}, 'value', { get: () => (kind === 'cards' ? cut.z : cut.w), enumerable: true });
      const uniforms = { ...this.hb, kmHbDeq: { value: deq.clone() }, kmHbLevel: level };
      const prev = m.onBeforeCompile, prevKey = m.customProgramCacheKey;
      m.onBeforeCompile = (shader, r) => {
        if (prev && prev !== THREE.Material.prototype.onBeforeCompile) prev.call(m, shader, r);
        Object.assign(shader.uniforms, uniforms);
        shader.vertexShader = shader.vertexShader
          .replace('void main() {', GLSL_HB_CUT_V + '\nvoid main() {')
          .replace('#include <begin_vertex>', '#include <begin_vertex>\n\tvKmHbRest = kmHbDeq.w * position + kmHbDeq.xyz;');
        const body = kind === 'cards'
          ? '#include <map_fragment>\n{ float kmHbE = kmHbWP( vKmHbRest, kmHbTk.y ) - kmHbLevel; float kmHbFw = max( fwidth( kmHbE ), 1e-4 );\n'
            + '  diffuseColor.a *= 1.0 - smoothstep( -kmHbFw, kmHbFw, kmHbE ); }'
          : '#include <map_fragment>\nif ( kmHbWP( vKmHbRest, kmHbTk.y ) > kmHbLevel ) discard;';
        shader.fragmentShader = shader.fragmentShader
          .replace('void main() {', GLSL_HB_W + GLSL_HB_WP + GLSL_HB_CUT_F + '\nvoid main() {')
          .replace('#include <map_fragment>', body);
      };
      m.customProgramCacheKey = () => `${prevKey.call(m)}|km-hb1-${kind}`;
      m.needsUpdate = true;
    }
  }

  /** (polish 2026-12-04) The shadow pass's depth material of a GLB hair mesh (kyle_shadows.js): the SAME cut as the drawn
   *  hair (GLSL_HB_W / GLSL_HB_EDGE, the same uniform objects; hard-thresholded, no fwidth), so the hair casts exactly where it
   *  is drawn. Chained after the material's own patch; kind 'shell' | 'cards' | 'cap'. Returns false if the mesh is not cut. */
  patchDepth(material, mesh, kind) {
    if (!this.hb) return false;
    let deq = null;
    if (kind === 'shell' && mesh === this.mesh) deq = this.deq;
    else { const h = this.hbMeshes.find((x) => x.mesh === mesh); if (h) deq = h.deq; }
    if (!deq || material.userData.kmHbDepth) return false;
    material.userData.kmHbDepth = kind;
    const cut = this.hb.kmHbCut.value;
    const level = Object.defineProperty({}, 'value', { get: () => (kind === 'cards' ? cut.z : cut.w), enumerable: true });
    const uniforms = { ...this.hb, kmHbDeq: { value: deq.clone() }, kmHbLevel: level };
    const prev = material.onBeforeCompile, prevKey = material.customProgramCacheKey;
    material.onBeforeCompile = (shader, r) => {
      if (prev && prev !== THREE.Material.prototype.onBeforeCompile) prev.call(material, shader, r);
      Object.assign(shader.uniforms, uniforms);
      shader.vertexShader = shader.vertexShader
        .replace('void main() {', GLSL_HB_CUT_V + '\nvoid main() {')
        .replace('#include <begin_vertex>', '#include <begin_vertex>\n\tvKmHbRest = kmHbDeq.w * position + kmHbDeq.xyz;' + this._liftGLSL(kind));
      const test = kind === 'shell'
        ? 'if ( kmHyC.w > 0.0 ) { float kmHbw = kmHbWP( vKmHbRest, kmHbTk.x ); if ( kmHbw > 0.0 && kmHbShellE( vKmHbRest, kmHbw, 0.0 ) > 0.0 ) discard; }'
        : 'if ( kmHbWP( vKmHbRest, kmHbTk.y ) > kmHbLevel ) discard;';
      shader.fragmentShader = shader.fragmentShader
        .replace('void main() {', GLSL_HB_W + GLSL_HB_WP + GLSL_HB_EDGE + GLSL_HB_CUT_F + '\nvoid main() {')
        .replace('#include <alphatest_fragment>', '#include <alphatest_fragment>\n' + test);
    };
    material.customProgramCacheKey = () => `${prevKey.call(material)}|km-hbd1-${kind}`;
    material.needsUpdate = true;
    return true;
  }

  /** (polish) vertex displacement of the GLB hair in the hybrid (none yet; the shell's patch and its depth share this). */
  _liftGLSL() { return ''; }

  /** (polish 2026-12-04, H4) Stills: the N1 lock's switch and the view takeover as a function of this pose and `camera`
   *  only (the lock by the switch's midpoint, no ease, no history). The bones' matrices are refreshed first. */
  settle(camera) {
    if (this.mesh?.skeleton) { this.root.updateMatrixWorld(true); this.mesh.skeleton.update(); }
    const R = this.lockRep;
    if (R && this.lockAuto && this.lock && camera) {
      const th = this.lockTheta(camera.getWorldPosition(R.c)), [off, on] = this.P.lock.flip, s = th > 0.5 * (off + on) ? 1 : 0;
      this._lk = { t: s, s, th };
      this.lockS = s;
    }
    if (camera) this.setView(camera);
  }

  /** (web port) the skin's painted hair under the view takeover (HYBRID.skin; fragment only, off unless kmHyAz.w > 0). */
  _patchSkin({ mesh, deq }) {
    const m = mesh.material;
    if (!m || Array.isArray(m) || !m.map || m.userData.kmHySkin) return;
    m.userData.kmHySkin = true;
    const K = HYBRID.skin;
    const uniforms = {
      kmHyC: this.hb.kmHyC, kmHyAz: this.hb.kmHyAz, kmHbTk: this.hb.kmHbTk, kmHbDeq: { value: deq.clone() },
      kmHySkT: { value: new THREE.Vector4(...K.temple.c, K.foreheadY[0]) }, kmHySkTR: { value: new THREE.Vector4(...K.temple.r, K.foreheadY[1]) },
      kmHySkB: { value: new THREE.Vector4(...K.brow.c, K.foreheadZ[0]) }, kmHySkBR: { value: new THREE.Vector4(...K.brow.r, K.foreheadZ[1]) },
      kmHySkP: { value: new THREE.Vector4(K.ring[0], K.ring[1], K.ratio[0], K.ratio[1]) },
      kmHySkP2: { value: new THREE.Vector4(K.ring[2] ?? K.ring[1], K.robust ?? 0.85, 0, 0) },
    };
    this.hbSkinU = uniforms;
    const prev = m.onBeforeCompile, prevKey = m.customProgramCacheKey;
    m.onBeforeCompile = (shader, r) => {
      if (prev && prev !== THREE.Material.prototype.onBeforeCompile) prev.call(m, shader, r);
      Object.assign(shader.uniforms, uniforms);
      shader.vertexShader = shader.vertexShader
        .replace('void main() {', GLSL_HB_CUT_V + '\nvoid main() {')
        .replace('#include <begin_vertex>', '#include <begin_vertex>\n\tvKmHbRest = kmHbDeq.w * position + kmHbDeq.xyz;');
      shader.fragmentShader = shader.fragmentShader
        .replace('void main() {', 'uniform vec4 kmHyC;\nuniform vec4 kmHyAz;\nvarying vec3 vKmHbRest;\n' + GLSL_HB_SKIN_F + '\nvoid main() {')
        .replace('#include <map_fragment>', '#include <map_fragment>\n' + GLSL_HB_SKIN);
    };
    m.customProgramCacheKey = () => `${prevKey.call(m)}|km-hb2-skin`;
    m.needsUpdate = true;
  }

  /** (web port) the hybrid's mix: 0 today's hair, 1 the hybrid (strands at the sides and back); null without the cut */
  get hybrid() { return this.hb ? this.hb.kmHyC.value.w : null; }
  set hybrid(v) { if (this.hb) this.hb.kmHyC.value.w = Math.min(1, Math.max(0, +v || 0)); }

  /** After live changes to STRANDS (this.P): push them into the uniforms. */
  retune() {
    const P = this.P, u = this.u;
    u.kmHsZone.value.set(P.zone.y[0], P.zone.y[1], P.zone.z[0], P.zone.z[1]);
    u.kmHsBack.value.set(P.back.z[0], P.back.z[1], P.back.y[0], P.back.y[1]);
    u.kmHsHead.value.set(P.head.cx, P.head.cz, P.head.r, P.head.cy);
    u.kmHsEarC.value.set(...P.ear.c, 0); u.kmHsEarR.value.set(...P.ear.r, 0);
    if (u.kmHsBandMap.value) u.kmHsBand.value = P.band;
    u.kmHsC.value.set(P.clump[0], P.clump[1], P.clumpContrast, presMean());
    u.kmHsBend.value.set(P.bend[0], P.bend[1], P.bend[2], P.lineGain);
    u.kmHsLn0.value.set(...P.lines[0]); u.kmHsLn1.value.set(...P.lines[1]); u.kmHsLn2.value.set(...P.lines[2]);
    u.kmHsSt.value.set(...P.streak, 0); u.kmHsSt2.value.set(...P.streak2, 0);
    u.kmHsK.value.set(...octaveLogMeans(P), 0);
    u.kmHsSheen.value.set(P.sheen.gain, P.sheen.power, P.sheen.shift, P.gain * meanFix(P));
    u.kmHsSheenDir.value.set(...new THREE.Vector3(...P.sheen.dir).normalize().toArray(), 0);
    u.kmHsEnds.value.set(P.ends.lod, P.ends.band[0], P.ends.band[1], P.lowpassLod);
    u.kmHsEnds2.value.set(P.ends.width, P.ends.len, P.graze[0], P.graze[1]);
    this.lockUniforms(); this.lock = this._lockWant;
    if (this.hb) {        // (web port) the hybrid's cut from HYBRID
      const H = HYBRID, u2 = this.hb;
      u2.kmHyC.value.set(...H.centre, u2.kmHyC.value.w); u2.kmHyAz.value.set(H.az[0], H.az[1], H.width, u2.kmHyAz.value.w);
      u2.kmHbTop.value.set(...H.top); u2.kmHbEarC.value.set(...H.ear.c, H.ear.inflate); u2.kmHbEarR.value.set(...H.ear.r, 0);
      u2.kmHbCut.value.set(H.shell[0], H.shell[1], H.cards, H.cap); u2.kmHbRag.value.set(...H.rag);
      if (u2.kmHbTk) u2.kmHbTk.value.set(...(H.viewPhoto || [1, 1, 1]));
      if (u2.kmHbFlat) earEdgeSet(u2, H);
      u2.kmHySeam.value.set(u2.kmHySeam.value.x, H.seam.earShare, H.back, u2.kmHySeam.value.w);
      u2.kmHbLift.value.set(H.lift.margin, H.lift.max, H.lift.az[0], H.lift.az[1]);
      u2.kmHbLift2.value.set(H.lift.cover[0], H.lift.cover[1], 0, 0);
      if (u2.kmHbEnv.value) u2.kmHbLiftOn.value = H.lift.on;      // (strand_hair.js liftMap: rebuild it for new lift params)
    }
  }
}

/** The mean presence of a strand (the shader's smoothstep(0.25, 0.6, 1D value noise)), sampled on the CPU. */
let PRES_MEAN = null;
function presMean() {
  if (PRES_MEAN !== null) return PRES_MEAN;
  let s = 0x2545f491, acc = 0;
  const rnd = () => { s = (Math.imul(s, 1664525) + 1013904223) >>> 0; return s / 4294967296; };
  const ss = (f) => f * f * (3 - 2 * f);
  const N = 20000;
  for (let i = 0; i < N; i++) { const w = ss(rnd()), n = rnd() * (1 - w) + rnd() * w; acc += ss(Math.min(1, Math.max(0, (n - 0.25) / 0.35))); }
  return (PRES_MEAN = acc / N);
}

/** ln E[exp(c x 2 (n - 0.5))] for the clump and the two streak octaves (n: the shader's 2D value noise, uniform knots,
 *  smoothstep interpolation; sampled on the CPU): the shader subtracts each, scaled by its fade weight squared. */
function octaveLogMeans(P) {
  let s = 0x6d2b79f5;
  const rnd = () => { s = (Math.imul(s, 1664525) + 1013904223) >>> 0; return s / 4294967296; };
  const ss = (f) => f * f * (3 - 2 * f);
  const N = 40000, ns = new Float64Array(N);
  for (let i = 0; i < N; i++) { const wx = ss(rnd()), wy = ss(rnd());
    ns[i] = (rnd() * (1 - wx) + rnd() * wx) * (1 - wy) + (rnd() * (1 - wx) + rnd() * wx) * wy; }
  return [P.clumpContrast, P.streak[2], P.streak2[2]].map((c) => {
    let acc = 0; for (let i = 0; i < N; i++) acc += Math.exp(c * (ns[i] - 0.5) * 2);
    return Math.log(acc / N);
  });
}

/** 1 / the pattern's mean albedo factor (clumps x strands, with each octave's own mean taken out as the shader does:
 *  what is left is the strands and their correlation with the clumps), so the hair keeps the low-pass colour's mean:
 *  sampled on the CPU with the shader's marginals (a strand layer's mean coverage is its thickness / spacing at any
 *  footprint). */
function meanFix(P) {
  let s = 0x2545f491, acc = 0;
  const rnd = () => { s = (Math.imul(s, 1664525) + 1013904223) >>> 0; return s / 4294967296; };
  const ss = (f) => f * f * (3 - 2 * f);
  const vn2 = () => { const wx = ss(rnd()), wy = ss(rnd());
    return (rnd() * (1 - wx) + rnd() * wx) * (1 - wy) + (rnd() * (1 - wx) + rnd() * wx) * wy; };
  const N = 20000;
  const pres = presMean(), kSum = octaveLogMeans(P).reduce((a, b) => a + b, 0);
  const lineMean = P.lines.reduce((m, [W, t, , amp]) => m + (t / W) * pres * amp, 0);
  for (let i = 0; i < N; i++) {
    const clump = vn2();
    const la = P.clumpContrast * (clump - 0.5) * 2 + P.streak[2] * (vn2() - 0.5) * 2 + P.streak2[2] * (vn2() - 0.5) * 2 - kSum;
    const ln = Math.min(lineMean * (0.6 + 0.8 * clump), 1);
    acc += Math.exp(la) * (1 + P.lineGain * ln);
  }
  return N / acc;
}

/** The mesh's quantization (rest position in the character's model space = w * position + xyz), as breeze.js. */
function restTransform(mesh, rootInv) {
  let M;
  if (mesh.isSkinnedMesh && mesh.skeleton?.bones.length) {
    const sk = mesh.skeleton;
    M = new THREE.Matrix4().multiplyMatrices(rootInv, sk.bones[0].matrixWorld).multiply(sk.boneInverses[0]).multiply(mesh.bindMatrix);
  } else {
    M = new THREE.Matrix4().multiplyMatrices(rootInv, mesh.matrixWorld);
  }
  const e = M.elements, s = e[0];
  const off = Math.max(Math.abs(e[1]), Math.abs(e[2]), Math.abs(e[4]), Math.abs(e[6]), Math.abs(e[8]), Math.abs(e[9]));
  if (!(s > 0) || Math.abs(e[5] - s) > 1e-5 * s || Math.abs(e[10] - s) > 1e-5 * s || off > 1e-5 * s) return null;
  return new THREE.Vector4(e[12], e[13], e[14], s);
}
