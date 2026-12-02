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
import * as THREE from 'three';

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
  constructor(gltf, { params = STRANDS, photoCam = null, lock = true } = {}) {
    this.root = gltf.scene || gltf;
    this.P = params;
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
  }

  get enabled() { return this.u.kmHsOn.value > 0.5; }
  set enabled(v) { this.u.kmHsOn.value = v ? 1 : 0; }
  get debug() { return this.u.kmHsDebug.value; }
  /** 0 off, 1 zone weight, 2 strand pattern, 3 ends, 4 the N1 lock (r selection, g removal, b band) */
  set debug(v) { this.u.kmHsDebug.value = +v || 0; }
  /** (N1) the left-ear lock's removal on / off (on only where the install check found the lock) */
  get lock() { return this.u.kmHsLk.value.x > 0.5; }
  set lock(v) { this._lockWant = !!v; this.u.kmHsLk.value.x = v && this.lockOk && this.P.lock.on ? 1 : 0; }
  get lockS() { return this.u.kmHsLk.value.y; }
  set lockS(v) { this.u.kmHsLk.value.y = v; }

  /** (N1) Each frame, after the pose and the camera: the lock's switch (see STRANDS.lock). The bones' world matrices are
   *  the last drawn frame's (a frame late: the switch has a margin of half a degree). */
  update(dt, camera) {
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

  /** The angle (deg) at the lock between the photo's ray (skinned with the head) and the ray to `camPos` (world). */
  lockTheta(camPos) {
    const R = this.lockRep, m = this.mesh;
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
    const uniforms = { ...this.u, kmHsDeq: { value: this.deq.clone() }, kmHsPhotoVP: { value: this.photoVP } };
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
        .replace('void main() {', GLSL_F_PARS + '\nvoid main() {')
        .replace('#include <map_fragment>', '#include <map_fragment>\n' + GLSL_F_MAP)
        .replace('#include <opaque_fragment>', GLSL_F_SHEEN + '\n#include <opaque_fragment>');
    };
    m.customProgramCacheKey = () => `${prevKey.call(m)}|km-strands14`;
    m.needsUpdate = true;
    return this;
  }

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
