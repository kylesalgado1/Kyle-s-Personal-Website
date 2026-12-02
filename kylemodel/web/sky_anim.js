// Animated sky for the Kyle viewer: the pink sky with live clouds, stars and a Milky Way.
//
// The environment GLB carries its sky as two baked meshes (the dome and the high-resolution inset over the
// viewable band). This module leaves both textures exactly as they are and patches their MeshBasicMaterials
// (onBeforeCompile). Nothing in the GLB, the lighting probe (the PMREM is made from the unpatched dome) or the
// character changes; without the patch (?nosky, ?capture) the sky is the original bit for bit.
//
//   clouds   Round 12 (2026-12-02, "clouds that flow naturally, not a fixed sky image"): the clouds are made live, not
//            taken from the photo. Rounds 8-9 moved and evolved the photo's own clouds; at 0-1 px/s that still read as a
//            still picture. Now only the photo's LIGHT is kept: at start the inset's texture is read once (CPU, ~50 ms)
//            into broad local statistics (Gaussian, sigma uSigmaDeg ~5 deg): the mean colour (the sunset glow and its
//            hue across the sky), the luminance spread and the colour-vs-luminance line (violet gaps -> pink / orange lit
//            cloud), plus the photo's own z-score distribution (17 quantiles). Per pixel a cloud field on a horizontal
//            deck (perspective: clouds shrink and crowd toward the horizon, and nearer ones move faster) is
//            - carried by the wind (uCWind, deck units / s: ~3-10 px/s at the default view, a gentle time-lapse),
//            - shaped by domain-warped value-noise octaves, stretched along the bands (uCld.y) like the photo's
//              altocumulus streaks, billowed in the cloudlet octaves (uCld2.y),
//            - evolving: each octave's noise moves through time (a tilted time axis: no global beat), finer octaves
//              faster (lifetimes ~ size^(2/3)), so clouds form, thin out, split and merge as they travel,
//            - matched to the photo's distribution: the field's z (its mean / std from the noise texture's own
//              statistics) -> normal CDF -> the photo's z quantiles, so cloud cover, gap depth and the brightest cores
//              match the photo's; colour = mean + colour line x (spread x z),
//            - octaves finer than ~2-5 px average out (no shimmer near the horizon).
//            A slow light field (lit parts a little more orange or rose, +-1 % brightness) drifts with the clouds and the
//            horizon colour wanders a little warmer / cooler. The clouds fade into the baked inset over its last ~2.5
//            deg (beyond the camera's range).
//   stars    Hash-placed stars with scintillation, three magnitude layers, a Milky Way band (glow, dust lanes,
//            dense faint stars), an occasional shooting star and a slow satellite (?shoot=); scintillation is
//            stronger low in the sky and a few stars flash briefly. They are world-fixed (az / el cells), sized
//            from the pixel footprint (fwidth) so they stay ~2 px and do not shimmer when the view turns,
//            fade out towards the horizon glow, and hide behind bright cloud (the sky itself is not darkened).
//   wisps    Faint high streaks on a higher, faster layer with a different heading; they form and fade.
//
// Every new field is a function of the world view direction or of the cloud deck. The clouds live in the inset only (the
// camera never sees past it); the dome draws the stars outside the inset and returns at once under it (the opaque inset
// covers it): no seam, and no sky pixel is shaded twice.
//
// const sky = createAnimatedSky(dome, detail, { stars: 1, clouds: 1, wisps: 1 });
// URL gains (read by main.js): ?stars= ?clouds= ?wisps= ?galaxy= ?shoot= ?skytime=; read here: ?wind= (cloud speed, 1 =
// default, 0 = the clouds stay put but still evolve), ?flow= (how fast they change shape; 0 = frozen shapes), ?cover=
// (-2..2: less / more cloud). The shader's value noise comes from a 256^2 seeded random texture made at start (no
// download). The sky is a closed-form function of uTime: setTime() jumps anywhere. uDebug (1 the cloud field g, 2 the
// matched z, 5 dome under the inset in magenta) is for tuning.
// each frame: sky.update(dt)        sky.setTime(t)        sky.uniforms.*  (live tuning; after changing uCld2.y/z: sky.retune())
import * as THREE from 'three';

const DEG = Math.PI / 180;

const FRAG_FUNCS = /* glsl */`
uniform float uTime, uLight, uLightTint, uLightTau, uHue, uFlow, uWisps, uStars, uGalaxy, uShoot, uLod, uDebug;
uniform vec2 uWispWind;
uniform vec4 uRect;
uniform sampler2D uSkyNoise;
#ifdef SKY_CLOUDS
uniform sampler2D uStat1, uStat2;
uniform vec2 uStatScale;
uniform float uZq[17];
uniform vec4 uCld, uCld2, uCld3, uOctM;
uniform vec4 uGNorm, uMix;
uniform vec4 uCore, uCore2;
uniform vec2 uCWind;
#endif
float gScint = 1.0;
uniform vec3 uGalN, uGalP;
varying vec3 vSkyW;

float skyHash13( vec3 p ) { p = fract( p * 0.1031 ); p += dot( p, p.zyx + 31.32 ); return fract( ( p.x + p.y ) * p.z ); }
vec3 skyHash33( vec3 p ) { p = fract( p * vec3( 0.1031, 0.1030, 0.0973 ) ); p += dot( p, p.yxz + 33.33 ); return fract( ( p.xxy + p.yxx ) * p.zyx ); }
// value noise from a small random texture (256^2, the G channel is the R channel shifted by (37, 17) = the next z layer):
// one bilinear fetch with the smoothstepped fraction as the sub-texel position instead of eight hashes
float skyNoise3( vec3 p ) {
  vec3 i = floor( p ), f = fract( p ); f = f * f * ( 3.0 - 2.0 * f );
  vec2 rg = textureLod( uSkyNoise, ( i.xy + vec2( 37.0, 17.0 ) * i.z + f.xy + 0.5 ) * ( 1.0 / 256.0 ), 0.0 ).xy;
  return mix( rg.x, rg.y, f.z );
}
float skyFbm( vec3 p ) {
  float a = 0.5, s = 0.0;
  for ( int i = 0; i < 3; i ++ ) { s += a * skyNoise3( p ); p = p * 2.03 + vec3( 1.7, 9.2, 3.1 ); a *= 0.5; }
  return s * 1.071;
}
float skyLum( vec3 c ) { return dot( c, vec3( 0.2126, 0.7152, 0.0722 ) ); }

// azimuth (0 = view direction, -z) and elevation, radians
vec2 skyAE( vec3 d ) { return vec2( atan( d.x, - d.z ), asin( clamp( d.y, -1.0, 1.0 ) ) ); }

// the cloud deck: a direction -> its point on a horizontal plane at height 1
vec2 skyDeck( vec3 d ) { return d.xz / max( d.y, 0.03 ); }

// evolving value noise in [0, 1] at time coordinate s: the time axis is tilted through the noise lattice, so lattice
// crossings come at different moments in different places (no global beat)
float skyEvoN( vec2 q, float s ) {
  return skyNoise3( q.x * vec3( 0.9020, -0.1394, -0.4087 ) + q.y * vec3( 0.0, 0.9464, -0.3229 ) + s * vec3( 0.4318, 0.2912, 0.8536 ) );
}
float skyEvo( vec2 q, float s ) { return ( skyEvoN( q, s ) - 0.5 ) * 5.5; }

// one star layer: a square lattice in (azimuth x 0.97, elevation) rotated by a per-layer angle (so no rows or columns line up
// with the horizon or between layers), one star per cell at most, placed in the middle 40 % of its cell so a pixel only ever needs
// its own cell. World-fixed: the view turning moves the stars with the sky.
vec3 skyStarLayer( vec2 ae, float cell, float prob, float sizeRad, float pxAng, float lo, float hi, float seed, bool wide ) {
  float th = 0.9 * seed + 0.3;
  vec2 u = mat2( cos( th ), - sin( th ), sin( th ), cos( th ) ) * vec2( ae.x * 0.97, ae.y );
  vec2 cid = floor( u / cell );
  float sigma = max( sizeRad, 0.72 * pxAng );
  float j0 = wide ? 0.06 : 0.3, span = wide ? 0.88 : 0.4;
  // wide (the dense layer): the 2x2 cells nearest the pixel, stars anywhere in their cell (no lattice to see; a star's footprint
  // is far smaller than half a cell, so these four hold every star that reaches the pixel); otherwise the pixel's own cell only
  vec2 start = wide ? step( 0.5, fract( u / cell ) ) - 1.0 : vec2( 0.0 );
  float nI = wide ? 1.0 : 0.0;
  vec3 sum = vec3( 0.0 );
  for ( float cj = 0.0; cj <= nI; cj += 1.0 ) for ( float ci = 0.0; ci <= nI; ci += 1.0 ) {
    vec2 id = cid + start + vec2( ci, cj );
    vec3 h = skyHash33( vec3( id, seed ) );
    if ( h.x > prob ) continue;
    vec3 h2 = skyHash33( vec3( id.yx, seed + 11.0 ) );
    vec2 dv = u - ( id + j0 + span * h.yz ) * cell;
    float g = exp( -0.5 * dot( dv, dv ) / ( sigma * sigma ) ) * min( 1.0, ( sizeRad * sizeRad ) / ( sigma * sigma ) + 0.18 );
    float mag = lo + ( hi - lo ) * pow( h2.x, 3.0 );
    // scintillation: two beating sinusoids per star (own rate and phase), stronger for the faint ones and low in the sky
    // (gScint), plus a rare brief flash
    float tw = 1.0 + gScint * ( ( 0.30 - 0.12 * mag ) * sin( uTime * ( 2.3 + 4.0 * h2.y ) + 40.0 * h2.z )
                   + 0.14 * sin( uTime * ( 6.1 + 5.0 * h2.z ) + 17.0 * h2.y ) );
    tw *= 1.0 + 0.5 * gScint * pow( max( sin( uTime * ( 0.35 + 0.5 * h.z ) + 60.0 * h.y ), 0.0 ), 24.0 ) * step( 0.6, h2.x );
    vec3 tint = mix( vec3( 0.80, 0.88, 1.0 ), vec3( 1.0, 0.88, 0.78 ), h2.y );
    sum += tint * ( g * mag * max( tw, 0.2 ) );
  }
  return sum;
}

// the Milky Way: x = glow, y = dust lane share, z = star density
vec3 skyGalaxy( vec3 d ) {
  float b = asin( clamp( dot( d, uGalN ), -1.0, 1.0 ) );
  if ( abs( b ) > 0.62 ) return vec3( 0.0 );                    // outside the band (the halo is 0.24 wide: exp(-6.7) there)
  float core = exp( - ( b * b ) / ( 0.095 * 0.095 ) );
  float halo = exp( - ( b * b ) / ( 0.24 * 0.24 ) );
  float along = 0.65 + 0.35 * exp( - pow( acos( clamp( dot( d, uGalP ), -1.0, 1.0 ) ) / 0.55, 2.0 ) );
  float st = skyFbm( d * 8.0 + 3.0 );
  // dust lanes: long and thin along the band (not round blobs)
  float dust = smoothstep( 0.54, 0.74, skyFbm( vec3( acos( clamp( dot( d, uGalP ), -1.0, 1.0 ) ) * 5.0, b * 22.0, 11.0 ) ) ) * exp( - ( b * b ) / ( 0.16 * 0.16 ) );
  float glow = ( core * ( 0.25 + 1.3 * st * st ) + 0.22 * halo * st ) * along * ( 1.0 - 0.85 * dust );
  return vec3( glow, dust, ( core * ( 0.35 + 0.9 * st ) + 0.15 * halo ) * along * ( 1.0 - 0.7 * dust ) );
}

// shooting star: one every ~20 s, 0.9 s long, in the lower sky
float skyMeteor( vec2 ae, float pxAng ) {
  const float EP = 21.0, DUR = 0.9;
  float k = floor( uTime / EP );
  vec3 h = skyHash33( vec3( k, 5.0, 2.0 ) );
  float q = ( uTime - k * EP - ( 3.0 + 12.0 * h.x ) ) / DUR;
  if ( q < 0.0 || q > 1.0 ) return 0.0;
  vec3 g = skyHash33( vec3( k, 9.0, 4.0 ) );
  vec2 s0 = vec2( ( -28.0 + 56.0 * h.y ) * 0.017453, ( 11.0 + 9.0 * h.z ) * 0.017453 );
  float ang = ( 12.0 + 50.0 * g.x ) * 0.017453;                           // heading: 12..62 deg below the horizontal, either way
  vec2 dir = vec2( ( g.y > 0.5 ? 1.0 : -1.0 ) * cos( ang ), - sin( ang ) );
  float len = 0.26, tail = 0.09;
  vec2 head = s0 + dir * len * q;
  vec2 pa = vec2( ( ae.x - head.x ) * cos( ae.y ), ae.y - head.y );
  float along = dot( pa, - dir );                         // distance behind the head
  float across = length( pa + dir * along );
  float w = max( 0.0009, 0.8 * pxAng );
  float body = smoothstep( -0.002, 0.0, along ) * ( 1.0 - smoothstep( 0.0, tail, along ) ) * exp( -0.5 * across * across / ( w * w ) );
  return body * sin( 3.14159 * q ) * ( 1.0 - 0.55 * ( along / tail ) );
}

// a satellite: a steady dot gliding slowly across the lower sky, one every ~85 s (30 s crossing), with faint glints
float skySatellite( vec2 ae, float pxAng ) {
  const float EP = 85.0, DUR = 34.0;
  float k = floor( uTime / EP );
  vec3 h = skyHash33( vec3( k, 13.0, 7.0 ) );
  float q = ( uTime - k * EP - ( 4.0 + 40.0 * h.x ) ) / DUR;
  if ( q < 0.0 || q > 1.0 ) return 0.0;
  vec2 s0 = vec2( ( -34.0 + 68.0 * h.y ) * 0.017453, ( 9.0 + 12.0 * h.z ) * 0.017453 );
  float hd = ( h.y > 0.5 ? -1.0 : 1.0 );
  vec2 head = s0 + vec2( hd * 0.40 * q, ( h.z - 0.5 ) * 0.10 * q );
  vec2 pa = vec2( ( ae.x - head.x ) * cos( ae.y ), ae.y - head.y );
  float w = max( 0.0007, 0.75 * pxAng );
  float glint = 1.0 + 0.25 * sin( uTime * 1.7 + 30.0 * h.x ) * sin( uTime * 0.53 );
  return exp( -0.5 * dot( pa, pa ) / ( w * w ) ) * smoothstep( 0.0, 0.12, q ) * ( 1.0 - smoothstep( 0.88, 1.0, q ) ) * glint;
}
#ifdef SKY_CLOUDS
// value noise in [0, 1] evolving with s: time runs along the lattice's third axis, which the deck's own axes are tilted into,
// so the moments a lattice plane is crossed differ from place to place (no sky-wide beat) and time adds no drift of its own
float skyCloudN( vec2 q, float s ) {
  return skyNoise3( vec3( q.x * 0.9020 - q.y * 0.1394, q.x * 0.0861 + q.y * 0.9464, s - 0.4087 * q.x - 0.3229 * q.y ) );
}
// the photo's z at quantile u (17 entries over u = 0..1)
float skyZq( float u ) {
  float x = clamp( u, 0.0, 1.0 ) * 16.0;
  int i = min( int( x ), 15 );
  return mix( uZq[ i ], uZq[ i + 1 ], x - float( i ) );
}
// the cloud field at deck point p (fw: its screen footprint, fwidth): about N(0, 1), + = more cloud
float skyCloudG( vec2 p, vec2 fw ) {
  vec2 q = p - uCWind * uTime;                              // carried by the wind
  float s = uTime * uCld2.x * uFlow;
  // a slow warp that travels with the clouds: bands bend, shear and stretch, cells drift apart and together
  vec2 qw = q * uCld.x * 0.4;
  q += ( uCld.z / uCld.x ) * vec2( skyCloudN( qw + vec2( 3.1, 7.7 ), 0.55 * s ) - 0.5, skyCloudN( qw + vec2( 17.3, 2.9 ), 0.55 * s + 5.0 ) - 0.5 );
  // along / across the bands (uCld2.w: their heading on the deck; + turns their right end toward the camera, so on screen
  // they rise to the right like the photo's); each octave is stretched along them, the fine ones much more (streaks)
  vec2 a = vec2( cos( uCld2.w ), sin( uCld2.w ) );
  vec2 qa = vec2( dot( q, a ), dot( q, vec2( - a.y, a.x ) ) ) * uCld.x;
  vec2 fa = vec2( abs( dot( fw, abs( a ) ) ), abs( dot( fw, abs( vec2( - a.y, a.x ) ) ) ) ) * uCld.x;   // footprint, same axes
  // coarse octaves (0-1, plain): where the cloud banks and the clear gaps are; fine octaves (2-6, billowed): the
  // cloudlets, puffs and streaks inside them
  float cs = 0.0, fs = 0.0, amp = 1.0, f = 1.0, ts = s;
  mat2 R = mat2( 1.0, 0.0, 0.0, 1.0 );
  for ( int i = 0; i < 7; i ++ ) {
    float an = mix( uCld3.x, uCld.y, smoothstep( 0.0, 3.0, float( i ) ) );
    vec2 x = R * ( vec2( qa.x * an, qa.y ) * f ) + vec2( 13.7, 5.3 ) * float( i );
    float n = skyCloudN( x, ts + 7.0 * float( i ) );
    float m = uOctM.x;
    if ( i >= 2 ) { n = mix( n, 1.0 - abs( 2.0 * n - 1.0 ), uCld2.y ); m = uOctM.y; }
    // octaves whose cells are only a few pixels across average out (no shimmer toward the horizon); the cells are
    // stretched, so their narrow side (across the bands) decides
    float cellPx = 1.0 / max( f * max( fa.y, fa.x * an ), 1e-6 );
    float v = amp * mix( m, n, smoothstep( uCld3.y, uCld3.z, cellPx ) );
    if ( i < 2 ) cs += v; else fs += v;
    R = mat2( 0.80, -0.60, 0.60, 0.80 ) * R;
    f *= 2.03; amp = i == 1 ? 1.0 : amp * ( i < 1 ? uCld3.w : uCld2.z ); ts *= 1.6;   // finer cells live shorter (~ size^(2/3))
  }
  float C = ( cs - uGNorm.x ) / uGNorm.y, T = ( fs - uGNorm.z ) / uGNorm.w;
  // clear sky is smooth, cloud is textured: the cloudlets' contrast grows with the bank's
  return ( C + T * ( uMix.x + uMix.y * smoothstep( uMix.w, 1.2, C ) ) ) / uMix.z;
}
#endif

vec3 skyShade( vec3 orig ) {
  vec3 d = normalize( vSkyW - cameraPosition );
  vec2 ae = skyAE( d );
  float elDeg = ae.y * 57.29578, azDeg = ae.x * 57.29578;
  float pxAng = 0.5 * ( length( dFdx( d ) ) + length( dFdy( d ) ) );
  vec2 p = skyDeck( d );
  vec3 col = orig;
  // the light the stars' cloud test compares with: a ~4-5 deg box on both meshes (as in round 8)
  vec3 muStar = diffuse * textureLod( map, vMapUv, uLod ).rgb;

#ifndef SKY_CLOUDS
#ifdef SKY_UNDER_INSET
  // the dome: under the inset (opaque, drawn after it) nothing of this pixel is seen
  if ( azDeg > uRect.x + 0.3 && azDeg < uRect.y - 0.3 && elDeg > uRect.z + 0.3 && elDeg < uRect.w - 0.3 ) return uDebug > 4.5 && uDebug < 5.5 ? vec3( 1.0, 0.0, 1.0 ) : orig;
#endif
#else
  // the live clouds replace the photo's, fading into the baked inset over its last ~2.5 deg (beyond the camera's range)
  float env = smoothstep( uRect.x + 0.3, uRect.x + 2.8, azDeg ) * ( 1.0 - smoothstep( uRect.y - 2.8, uRect.y - 0.3, azDeg ) )
            * smoothstep( uRect.z + 0.3, uRect.z + 2.8, elDeg ) * ( 1.0 - smoothstep( uRect.w - 2.8, uRect.w - 0.3, elDeg ) );
  if ( env > 0.0 ) {
    // the photo's light here (broad: the sunset glow and its hue across the sky, not its clouds)
    vec4 s1 = textureLod( uStat1, vMapUv * uStatScale, 0.0 );
    vec3 mu = s1.rgb, bx = textureLod( uStat2, vMapUv * uStatScale, 0.0 ).rgb;
    float sd = max( s1.a, 0.003 );
    float g = skyCloudG( p, fwidth( p ) ) + uCld.w;
    // the field's normal quantile -> the photo's own z at that quantile: the photo's cover, gaps and brightest cores
    float z = skyZq( 0.5 + 0.5 * tanh( 0.7978846 * ( g + 0.044715 * g * g * g ) ) );
    // the brightest cores take the photo's own core hue (its brightest texels' colour residual: orange on the pink line),
    // more in some clouds than others (a slow field carried with them)
    vec2 pk = ( p - uCWind * uTime ) * 2.3;
    float core = smoothstep( 0.9, 2.2, z ) * uCore.w * ( 0.55 + 0.9 * skyCloudN( pk + vec2( 41.0, 7.0 ), uTime * uCld2.x * uFlow * 0.8 ) );
    vec3 cc = max( mu + bx * ( sd * z ) + uCore.xyz * ( sd * core ), vec3( 0.0 ) );
    // light: lit cloud turns a little more orange or rose in patches that drift with the clouds (luminance kept), +-1 % in
    // brightness; the horizon colour wanders a little warmer / cooler over minutes
    vec2 pc = p - uCWind * uTime;
    float lit = smoothstep( 0.35, 0.8, skyLum( mu ) ) * smoothstep( -0.5, 1.5, z );
    float nl = skyEvo( pc * 1.4 + vec2( 9.1, 4.4 ), uTime / uLightTau );
    cc *= 1.0 + nl * ( uLight * ( 0.7 + 0.6 * lit ) + uLightTint * lit * vec3( 1.0, -0.197, -1.0 ) );
    float hue = uHue * ( 0.6 * sin( uTime * 0.031 ) + 0.4 * sin( uTime * 0.0187 ) );
    cc *= vec3( 1.0 + 0.85 * hue, 1.0, 1.0 - hue );
    // some clouds glow a more vivid coral, others a duller pink (the photo's saturation varies at the same brightness):
    // chroma x (1 +- uCore2.x) over cloud-sized patches carried with them, mostly on the lit parts; luminance kept
    float sv = ( skyCloudN( pk * 0.6 + vec2( 5.0, 23.0 ), uTime * uCld2.x * uFlow * 0.6 ) - 0.5 ) * 2.6;
    float Lc = skyLum( cc );
    cc = max( vec3( Lc ) + ( cc - vec3( Lc ) ) * ( 1.0 + uCore2.x * clamp( sv, -1.0, 1.0 ) * ( 0.4 + 0.6 * smoothstep( -0.6, 1.2, z ) ) ), vec3( 0.0 ) );
    col = mix( orig, cc, env );
    if ( uDebug > 0.5 && uDebug < 1.5 ) col = vec3( 0.5 + 0.2 * g );
    else if ( uDebug > 1.5 && uDebug < 2.5 ) col = vec3( 0.5 + 0.2 * z );
  }
#endif
  // ---- high wisps: streaks on a higher, faster layer with its own heading; they bend, and form and fade (threshold on a slowly
  // evolving coverage); faded in over the first ~20 s so the sky starts as the photo
  float wispFade = smoothstep( 3.0, 9.0, elDeg ) * ( 1.0 - smoothstep( 30.0, 40.0, elDeg ) ) * ( 1.0 - exp( - uTime / 20.0 ) );
  if ( uWisps > 0.0 && wispFade > 0.003 ) {
    vec2 wdir = normalize( uWispWind + vec2( 1e-6, 0.0 ) );
    vec2 pw = p - uTime * uWispWind;
    vec2 pa = vec2( dot( pw, wdir ), dot( pw, vec2( - wdir.y, wdir.x ) ) );
    pa.y += 0.8 * ( skyNoise3( vec3( pa.x * 0.55, pa.y * 1.3, 5.0 + uTime * 0.006 * uFlow ) ) - 0.5 );   // streaks bend and wander
    float n = skyFbm( vec3( pa.x * 0.9, pa.y * 7.0, 3.0 + uTime * 0.009 * uFlow ) );
    float th = 0.60 - 0.025 * uFlow * skyEvo( pa * vec2( 0.35, 1.2 ), uTime / 45.0 );
    float a = smoothstep( th - 0.14, th + 0.14, n ) * 0.28 * uWisps * wispFade;
    col = mix( col, col * 1.32 + vec3( 0.045, 0.02, 0.04 ), a );
  }

  // ---- stars, galaxy, shooting star, satellite: world-fixed, hidden by bright cloud
  if ( uStars > 0.0 ) {
    float ratio = skyLum( col ) / max( skyLum( muStar ), 1e-3 );
    float clear = 1.0 - smoothstep( 0.92, 1.30, ratio );
    float horizon = smoothstep( 3.0, 15.0, elDeg );
    float vis = clear * horizon * mix( 0.85, 1.0, smoothstep( 8.0, 22.0, elDeg ) ) * uStars;
    if ( vis > 0.004 ) {
      gScint = 1.0 + 1.1 * ( 1.0 - smoothstep( 4.0, 22.0, elDeg ) );      // stars low in the sky scintillate harder
      vec3 gal = skyGalaxy( d );
      vec3 stars = skyStarLayer( ae, 0.0227, 0.36, 0.00075, pxAng, 0.55, 1.7, 1.0, false )          // 1.3 deg cells: the bright ones
                 + skyStarLayer( ae, 0.0098, 0.20 + 0.45 * gal.z, 0.00060, pxAng, 0.16, 0.8, 2.0, false )         // 0.56 deg cells
                 + skyStarLayer( ae, 0.0049, clamp( 0.015 + 1.3 * gal.z, 0.0, 0.92 ), 0.00050, pxAng, 0.14, 0.6, 3.0, true );   // 0.28 deg: dense in the band
      vec3 gcol = gal.x > 0.002 ? mix( vec3( 1.0, 0.66, 0.92 ), vec3( 0.62, 0.62, 1.0 ), skyFbm( d * 5.0 + 2.0 ) ) * gal.x * 0.34 * uGalaxy : vec3( 0.0 );
      float met = skyMeteor( ae, pxAng ) * uShoot;
      float sat = skySatellite( ae, pxAng ) * uShoot;
      col += ( stars + gcol * ( 1.0 - 0.5 * gal.y ) + vec3( 1.0, 0.95, 0.92 ) * met * 2.2 + vec3( 1.0, 0.97, 0.9 ) * sat * 0.9 ) * vis;
    }
  }
  return col;
}
`;

/**
 * Patch one sky mesh's material. `clouds`: the inset with its statistics (live clouds); otherwise stars only. `underInset`:
 * the dome, with a patched inset drawn over it (it skips the pixels the inset covers).
 */
function patchMaterial(mat, shared, clouds, inset, underInset = false) {
  const uniforms = {
    ...shared,
    uLod: { value: inset ? 7.6 : 6.8 },        // ~4 deg box: the light under the stars' cloud test
  };
  mat.onBeforeCompile = (shader) => {
    Object.assign(shader.uniforms, uniforms);
    shader.vertexShader = shader.vertexShader
      .replace('#include <common>', '#include <common>\nvarying vec3 vSkyW;')
      .replace('#include <project_vertex>', '#include <project_vertex>\nvSkyW = ( modelMatrix * vec4( transformed, 1.0 ) ).xyz;');
    shader.fragmentShader = shader.fragmentShader
      .replace('#include <map_pars_fragment>', `#include <map_pars_fragment>\n${clouds ? '#define SKY_CLOUDS\n' : ''}${underInset ? '#define SKY_UNDER_INSET\n' : ''}${FRAG_FUNCS}`)
      .replace('#include <map_fragment>', '#include <map_fragment>\n#ifdef USE_MAP\n  diffuseColor.rgb = skyShade( diffuseColor.rgb );\n#endif');
  };
  mat.customProgramCacheKey = () => `kmAnimatedSky12:${clouds ? 'clouds' : 'stars'}:${inset ? 'inset' : 'dome'}:${underInset ? 'under' : 'all'}`;
  mat.needsUpdate = true;
}

/** 256^2 random texture for the shader's value noise: R random, G = R shifted by (37, 17) (the next z layer). Seeded: same every run. */
function makeNoiseTexture() {
  const N = 256, r = new Uint8Array(N * N);
  let a = 0x9e3779b9;
  for (let i = 0; i < r.length; i++) { a = (Math.imul(a, 1664525) + 1013904223) >>> 0; r[i] = a >>> 24; }
  const d = new Uint8Array(N * N * 4);
  for (let y = 0; y < N; y++) for (let x = 0; x < N; x++) {
    const o = (y * N + x) * 4;
    d[o] = r[y * N + x]; d[o + 1] = r[((y + 17) & 255) * N + ((x + 37) & 255)]; d[o + 2] = 0; d[o + 3] = 255;
  }
  const t = new THREE.DataTexture(d, N, N, THREE.RGBAFormat, THREE.UnsignedByteType);
  t.wrapS = t.wrapT = THREE.RepeatWrapping;
  t.minFilter = t.magFilter = THREE.LinearFilter;
  t.generateMipmaps = false;
  t.needsUpdate = true;
  t.userData.values = r;
  return t;
}

/** The CPU twin of the shader's skyNoise3 (same random values, same lattice): for the cloud field's normalisation. */
function cpuNoise(r) {
  const R = (x, y) => r[((y & 255) << 8) | (x & 255)];
  const bil = (x, y, fx, fy) => {
    const a = R(x, y), b = R(x + 1, y), c = R(x, y + 1), d = R(x + 1, y + 1);
    return (a + (b - a) * fx) * (1 - fy) + (c + (d - c) * fx) * fy;
  };
  const ss = (f) => f * f * (3 - 2 * f);
  const noise3 = (x, y, z) => {
    const ix = Math.floor(x), iy = Math.floor(y), iz = Math.floor(z);
    const fx = ss(x - ix), fy = ss(y - iy), fz = ss(z - iz);
    const X = ix + 37 * iz, Y = iy + 17 * iz;
    const a = bil(X, Y, fx, fy), b = bil(X + 37, Y + 17, fx, fy);   // G = R shifted by (37, 17)
    return (a + (b - a) * fz) / 255;
  };
  return { noise3 };
}

/**
 * The cloud field's normalisation: the mean of one octave of the shader's value noise, plain and billowed (share `billow`),
 * the mean / std of the coarse sum (octaves 0-1, plain, the second x `gain0`) and of the fine sum (octaves 2-6, billowed,
 * gains `gain`^k), from the noise texture's own values at random points (octaves at different places of the texture are
 * close to independent), and the std of the shader's combination C + T (lam + kap smoothstep(gate, 1.2, C)).
 */
function cloudNorm(noise, billow, gain, gain0, lam, kap, gate) {
  let a1 = 0, a2 = 0, b1 = 0, b2 = 0, s = 0x1234567;
  const rnd = () => { s = (Math.imul(s, 1664525) + 1013904223) >>> 0; return s / 4294967296; };
  const N = 40000;
  for (let i = 0; i < N; i++) {
    const n = noise.noise3(rnd() * 256, rnd() * 256, rnd() * 64);
    const m = n + (1 - Math.abs(2 * n - 1) - n) * billow;
    a1 += n; a2 += n * n; b1 += m; b2 += m * m;
  }
  const mA = a1 / N, vA = a2 / N - mA * mA, mB = b1 / N, vB = b2 / N - mB * mB;
  const cm = mA * (1 + gain0), cv = vA * (1 + gain0 * gain0);
  let fm = 0, fv = 0, a = 1;
  for (let i = 2; i < 7; i++) { fm += a * mB; fv += a * a * vB; a *= gain; }
  // the combination's std (C, T ~ N(0, 1), independent)
  const ss = (x) => { const t = Math.min(1, Math.max(0, (x - gate) / (1.2 - gate))); return t * t * (3 - 2 * t); };
  let g2 = 0;
  for (let i = 0; i < 4000; i++) {
    const C = -4 + 8 * (i + 0.5) / 4000, w = Math.exp(-0.5 * C * C) / Math.sqrt(2 * Math.PI) * (8 / 4000);
    const k = lam + kap * ss(C);
    g2 += w * (C * C + k * k);
  }
  return {
    octM: new THREE.Vector4(mA, mB, 0, 0),
    norm: new THREE.Vector4(cm, Math.sqrt(Math.max(cv, 1e-9)), fm, Math.sqrt(Math.max(fv, 1e-9))),
    mix: new THREE.Vector4(lam, kap, Math.sqrt(g2), gate),
  };
}

/**
 * Broad local statistics of a sky texture (CPU, once): 16x16-texel blocks of linear colour, L^2 and colour x L, Gaussian-
 * blurred (sigma in texels of the full texture), then per block: stat1 = (mean r, g, b, std of L), stat2 = (d colour / d L, 0);
 * with `region` ([x0, x1, y0, y1] texels, the viewed part) also the quantiles of the texels' z (luminance against those
 * statistics) at u = 0.003, 1/16, ..., 0.997 (17) and the brightest texels' (z > 1.3) mean colour residual per unit of spread
 * (coreTint: their own hue, orange where the colour line runs pink). Returns null when the image cannot be read.
 */
function makeStats(map, sigmaTexels, region = null) {
  const img = map?.image;
  const W = img?.width | 0, H = img?.height | 0;
  if (!W || !H) return null;
  const t0 = performance.now();
  let px;
  try {
    const cv = typeof OffscreenCanvas !== 'undefined' ? new OffscreenCanvas(W, H) : Object.assign(document.createElement('canvas'), { width: W, height: H });
    const ctx = cv.getContext('2d', { willReadFrequently: true });
    ctx.drawImage(img, 0, 0);
    px = ctx.getImageData(0, 0, W, H).data;
  } catch (err) {
    console.warn(`sky: cannot read the sky texture (${err?.message || err}); the clouds stay as baked`);
    return null;
  }
  const lut = new Float32Array(256);
  for (let i = 0; i < 256; i++) { const c = i / 255; lut[i] = c <= 0.04045 ? c / 12.92 : ((c + 0.055) / 1.055) ** 2.4; }
  const B = 16, w = Math.ceil(W / B), h = Math.ceil(H / B), NC = 7;
  const acc = new Float64Array(w * h * NC), cnt = new Float64Array(w * h);
  for (let y = 0; y < H; y++) {
    const by = (y / B) | 0, row = y * W * 4;
    for (let x = 0; x < W; x++) {
      const o = row + x * 4;
      const r = lut[px[o]], g = lut[px[o + 1]], b = lut[px[o + 2]];
      const L = 0.2126 * r + 0.7152 * g + 0.0722 * b;
      const k = (by * w + ((x / B) | 0)), a = k * NC;
      acc[a] += r; acc[a + 1] += g; acc[a + 2] += b; acc[a + 3] += L * L; acc[a + 4] += r * L; acc[a + 5] += g * L; acc[a + 6] += b * L;
      cnt[k]++;
    }
  }
  for (let k = 0; k < w * h; k++) for (let c = 0; c < NC; c++) acc[k * NC + c] /= cnt[k];
  // separable Gaussian, clamped at the borders
  const s = sigmaTexels / B, R = Math.ceil(3 * s), ker = [];
  for (let i = -R; i <= R; i++) ker.push(Math.exp(-0.5 * (i / s) ** 2));
  const blur = (src, horiz) => {
    const out = new Float64Array(src.length);
    for (let y = 0; y < h; y++) for (let x = 0; x < w; x++) {
      let ws = 0; const o = (y * w + x) * NC;
      for (let i = -R; i <= R; i++) {
        const xx = horiz ? Math.min(w - 1, Math.max(0, x + i)) : x, yy = horiz ? y : Math.min(h - 1, Math.max(0, y + i));
        const kw = ker[i + R], q = (yy * w + xx) * NC;
        for (let c = 0; c < NC; c++) out[o + c] += kw * src[q + c];
        ws += kw;
      }
      for (let c = 0; c < NC; c++) out[o + c] /= ws;
    }
    return out;
  };
  const m = blur(blur(acc, true), false);
  const s1 = new Float32Array(w * h * 4), s2 = new Float32Array(w * h * 4);
  const muLb = new Float64Array(w * h), sdb = new Float64Array(w * h);
  for (let k = 0; k < w * h; k++) {
    const a = k * NC, r = m[a], g = m[a + 1], b = m[a + 2];
    const muL = 0.2126 * r + 0.7152 * g + 0.0722 * b;
    const v = Math.max(m[a + 3] - muL * muL, 1e-6);
    s1.set([r, g, b, Math.sqrt(v)], k * 4);
    const cl = (x) => Math.min(6, Math.max(-3, x));
    s2.set([cl((m[a + 4] - r * muL) / v), cl((m[a + 5] - g * muL) / v), cl((m[a + 6] - b * muL) / v), 0], k * 4);
    muLb[k] = muL; sdb[k] = Math.sqrt(v);
  }
  // the z quantiles over the viewed part of the texture (every 3rd texel), as the shader computes z
  let zq = null, coreTint = null;
  if (region) {
    const zs = [], core = [0, 0, 0, 0];
    const [x0, x1, y0, y1] = region.map((v, i) => Math.round(Math.min(Math.max(v, 0), i < 2 ? W : H)));
    const at = (arr, j0, j1, i0, i1, fx, fy) => (arr[j0 * w + i0] * (1 - fx) + arr[j0 * w + i1] * fx) * (1 - fy) + (arr[j1 * w + i0] * (1 - fx) + arr[j1 * w + i1] * fx) * fy;
    for (let y = y0; y < y1; y += 3) {
      const gy = Math.min(Math.max((y + 0.5) / B - 0.5, 0), h - 1), j0 = Math.floor(gy), j1 = Math.min(j0 + 1, h - 1), fy = gy - j0;
      for (let x = x0; x < x1; x += 3) {
        const gx = Math.min(Math.max((x + 0.5) / B - 0.5, 0), w - 1), i0 = Math.floor(gx), i1 = Math.min(i0 + 1, w - 1), fx = gx - i0;
        const o = (y * W + x) * 4, r = lut[px[o]], g = lut[px[o + 1]], b = lut[px[o + 2]];
        const L = 0.2126 * r + 0.7152 * g + 0.0722 * b;
        const mu = at(muLb, j0, j1, i0, i1, fx, fy), sd = Math.max(at(sdb, j0, j1, i0, i1, fx, fy), 0.003), z = (L - mu) / sd;
        zs.push(z);
        if (z > 1.3) {
          // the colour the broad colour line does not explain, per unit of local spread (the cores' own hue)
          const k = (Math.min(Math.max(Math.round(gy), 0), h - 1) * w + Math.min(Math.max(Math.round(gx), 0), w - 1)) * 4;
          core[0] += (r - s1[k] - s2[k] * (L - mu)) / sd; core[1] += (g - s1[k + 1] - s2[k + 1] * (L - mu)) / sd;
          core[2] += (b - s1[k + 2] - s2[k + 2] * (L - mu)) / sd; core[3]++;
        }
      }
    }
    if (zs.length > 100) {
      const zsorted = Float64Array.from(zs).sort();
      zq = new Float32Array(17);
      for (let i = 0; i <= 16; i++) {
        const u = Math.min(0.997, Math.max(0.003, i / 16));
        zq[i] = zsorted[Math.min(zsorted.length - 1, Math.round(u * (zsorted.length - 1)))];
      }
    }
    if (core[3] > 50) coreTint = new THREE.Vector3(core[0] / core[3], core[1] / core[3], core[2] / core[3]);
  }
  const tex = (data) => {
    // half floats: linearly filterable everywhere WebGL2 runs (32-bit float filtering is an extension)
    const hd = new Uint16Array(data.length);
    for (let i = 0; i < data.length; i++) hd[i] = THREE.DataUtils.toHalfFloat(data[i]);
    const t = new THREE.DataTexture(hd, w, h, THREE.RGBAFormat, THREE.HalfFloatType);
    t.minFilter = t.magFilter = THREE.LinearFilter;
    t.wrapS = t.wrapT = THREE.ClampToEdgeWrapping;
    t.generateMipmaps = false;
    t.needsUpdate = true;
    return t;
  };
  return { stat1: tex(s1), stat2: tex(s2), scale: new THREE.Vector2(W / (B * w), H / (B * h)), zq, coreTint, ms: performance.now() - t0 };
}

/**
 * The angular rectangle a mesh covers, seen from the origin: rect = [azMin, azMax, elMin, elMax] in degrees (az 0 = -z, + toward
 * +x), and its map's uv as an affine function of (az, el) in radians (least squares over the vertices; exact for the inset, whose
 * uvs are linear in az and el): uv = (A.xy . ae, A.zw . ae) + B, err = the largest residual in texels.
 */
function meshMapping(mesh) {
  const pos = mesh?.geometry?.attributes?.position, uvA = mesh?.geometry?.attributes?.uv;
  if (!pos) return null;
  mesh.updateMatrixWorld(true);
  const map = mesh.material?.map;
  if (map?.matrixAutoUpdate) map.updateMatrix();
  const v = new THREE.Vector3(), t = new THREE.Vector2(), rect = [Infinity, -Infinity, Infinity, -Infinity];
  const N = new Float64Array(9), Ru = new Float64Array(3), Rv = new Float64Array(3), pts = [];
  for (let i = 0; i < pos.count; i++) {
    v.fromBufferAttribute(pos, i).applyMatrix4(mesh.matrixWorld);
    const az = Math.atan2(v.x, -v.z), el = Math.asin(v.y / v.length());
    rect[0] = Math.min(rect[0], az / DEG); rect[1] = Math.max(rect[1], az / DEG); rect[2] = Math.min(rect[2], el / DEG); rect[3] = Math.max(rect[3], el / DEG);
    if (!uvA) continue;
    t.fromBufferAttribute(uvA, i); if (map) t.applyMatrix3(map.matrix);
    const x = [az, el, 1];
    for (let a = 0; a < 3; a++) { Ru[a] += x[a] * t.x; Rv[a] += x[a] * t.y; for (let b = 0; b < 3; b++) N[a * 3 + b] += x[a] * x[b]; }
    pts.push(az, el, t.x, t.y);
  }
  let fit = null;
  if (uvA) {
    const m = new THREE.Matrix3().set(...N).invert().elements;   // symmetric: row / column order does not matter
    const solve = (R) => [0, 1, 2].map((a) => m[a] * R[0] + m[a + 3] * R[1] + m[a + 6] * R[2]);
    const cu = solve(Ru), cv = solve(Rv);
    const W = map?.image?.width || 1, H = map?.image?.height || 1;
    let err = 0;
    for (let i = 0; i < pts.length; i += 4) {
      err = Math.max(err, Math.abs(cu[0] * pts[i] + cu[1] * pts[i + 1] + cu[2] - pts[i + 2]) * W, Math.abs(cv[0] * pts[i] + cv[1] * pts[i + 1] + cv[2] - pts[i + 3]) * H);
    }
    fit = { A: new THREE.Vector4(cu[0], cu[1], cv[0], cv[1]), B: new THREE.Vector2(cu[2], cv[2]), err };
  }
  return { rect, fit };
}

/** A great circle through (az0, el0) (degrees) tilted by `tilt` degrees from the horizontal: [normal, centre] (three.js axes). */
function bandBasis(az0, el0, tilt) {
  const a = az0 * DEG, e = el0 * DEG, t = tilt * DEG;
  const P = new THREE.Vector3(Math.sin(a) * Math.cos(e), Math.sin(e), -Math.cos(a) * Math.cos(e));
  const E = new THREE.Vector3(Math.cos(a), 0, Math.sin(a));
  const N = new THREE.Vector3(-Math.sin(a) * Math.sin(e), Math.cos(e), Math.cos(a) * Math.sin(e));
  const T = E.multiplyScalar(Math.cos(t)).add(N.multiplyScalar(Math.sin(t)));
  return [new THREE.Vector3().crossVectors(P, T).normalize(), P];
}

function urlGain(name) {
  if (typeof location === 'undefined') return undefined;
  const raw = new URLSearchParams(location.search).get(name);
  const v = raw === null || raw.trim() === '' ? NaN : Number(raw);
  return Number.isFinite(v) ? Math.min(4, Math.max(0, v)) : undefined;
}

/**
 * @param {THREE.Mesh} dome   the sky dome mesh (its material is patched, not replaced)
 * @param {THREE.Mesh|null} detail  the sky inset mesh
 * @param {{stars?:number, clouds?:number, wisps?:number, galaxy?:number, shoot?:number, flow?:number, wind?:number, cover?:number, time?:number}} [opt] gains (1 = default look)
 */
export function createAnimatedSky(dome, detail, opt = {}) {
  const reduced = typeof matchMedia === 'function' && matchMedia('(prefers-reduced-motion: reduce)').matches;
  const [galN, galP] = bandBasis(-6, 13, 21);
  const clouds = opt.clouds ?? 1;
  const slow = reduced ? 0.35 : 1;
  // ?wind= scales the cloud speed, ?flow= how fast they change shape, ?cover= shifts the cloud cover (-2..2; read here,
  // not in main.js, so the viewer needs no change)
  const windGain = opt.wind ?? urlGain('wind') ?? 1;
  const flow = (opt.flow ?? urlGain('flow') ?? 1) * slow;
  const coverRaw = typeof location !== 'undefined' ? Number(new URLSearchParams(location.search).get('cover')) : NaN;
  const cover = opt.cover ?? (Number.isFinite(coverRaw) ? Math.min(2, Math.max(-2, coverRaw)) : 0);
  // the wind: 0.018 deck units (cloud-deck heights) / s, 15 deg off the view's right toward the camera: ~3 px/s near the
  // horizon to ~10 px/s at the top of the default view (1331 px wide; nearer clouds cross faster), a gentle time-lapse of
  // real dusk clouds (round 12 measured 2-4.5 px/s median at 0.0135 with skyflow.py; rounds 8-9: 0-1 px/s)
  const V = 0.018 * clouds * slow * windGain;
  const cWind = new THREE.Vector2(Math.cos(15 * DEG), Math.sin(15 * DEG)).multiplyScalar(V);
  const wispWind = new THREE.Vector2(Math.cos(-14 * DEG), Math.sin(-14 * DEG)).multiplyScalar(1.4 * V + 0.003 * slow * (clouds > 0 ? 1 : 0));
  const mapping = meshMapping(detail);
  const rect = mapping?.rect || [-48, 48, -1.5, 31];
  const map = detail?.material?.map;
  // the texels of the viewed part (az +-35 deg, el 4-26 deg), for the z quantiles
  let region = null;
  if (mapping?.fit && mapping.fit.err < 1.5 && map?.image) {
    const { A, B } = mapping.fit, xs = [], ys = [];
    for (const az of [-35 * DEG, 35 * DEG]) for (const el of [4 * DEG, 26 * DEG]) { xs.push((A.x * az + A.y * el + B.x) * map.image.width); ys.push((A.z * az + A.w * el + B.y) * map.image.height); }
    region = [Math.min(...xs), Math.max(...xs), Math.min(...ys), Math.max(...ys)];
  } else if (map?.image) region = [0, map.image.width, 0, map.image.height];
  // the photo's light: broad statistics (sigma 5 deg: the glow and its hue, not the photo's cloud banks, which would stay put)
  const SIGMA_DEG = 5;
  const texPerDeg = map?.image ? map.image.width / Math.max(1, rect[1] - rect[0]) : 1;
  const stats = map && clouds > 0 ? makeStats(map, SIGMA_DEG * texPerDeg, region) : null;
  const noiseTex = makeNoiseTexture();
  const noise = cpuNoise(noiseTex.userData.values);
  // x: base frequency (per deck unit), y: the fine octaves' scale along the bands (< 1: streaks), z: warp (base cells), w: cover
  const cld = new THREE.Vector4(1.1, 0.5, 0.7, cover);
  // x: shape-change rate of the base octave (noise cells / s), y: billow share of the cloudlet octaves, z: the fine octaves'
  // gain, w: the bands' heading on the deck (rad; 40 deg on the deck rises ~12 deg to the right on screen)
  const cld2 = new THREE.Vector4(1 / 45, 0.75, 0.75, 40 * DEG);
  // x: the coarse octaves' scale along the bands, y / z: cells narrower than this many px fade out / are in full, w: the
  // second coarse octave's gain
  const cld3 = new THREE.Vector4(0.55, 0.8, 1.8, 0.55);
  // the fine octaves' contrast: lam everywhere + kap in the banks (clear sky smooth, cloud textured)
  // (gate: the bank level, in C's std, from which the texture grows)
  const MIX = { lam: 0.05, kap: 1.3, gate: -0.25 };
  const norm = cloudNorm(noise, cld2.y, cld2.z, cld3.w, MIX.lam, MIX.kap, MIX.gate);
  const shared = {
    uTime: { value: opt.time ?? 0 },
    uCWind: { value: cWind },
    uWispWind: { value: wispWind },
    uCld: { value: cld }, uCld2: { value: cld2 }, uCld3: { value: cld3 },
    uOctM: { value: norm.octM }, uGNorm: { value: norm.norm }, uMix: { value: norm.mix },
    uCore: { value: new THREE.Vector4(...(stats?.coreTint ? stats.coreTint.toArray() : [0, 0, 0]), 1) },
    uCore2: { value: new THREE.Vector4(0.28, 0, 0, 0) },   // x: the clouds' chroma variation
    uZq: { value: stats?.zq ?? new Float32Array([-1.6, -1.3, -1.1, -0.9, -0.7, -0.5, -0.35, -0.2, -0.05, 0.1, 0.25, 0.42, 0.6, 0.82, 1.1, 1.5, 2.4]) },
    uLight: { value: 0.01 * Math.min(flow, 1) }, uLightTint: { value: 0.035 * Math.min(flow, 1) }, uLightTau: { value: 80 / slow },
    uHue: { value: 0.015 * Math.min(flow, 1) },
    uFlow: { value: flow },
    uRect: { value: new THREE.Vector4(...rect) },
    uSkyNoise: { value: noiseTex },
    uStat1: { value: stats?.stat1 ?? null }, uStat2: { value: stats?.stat2 ?? null },
    uStatScale: { value: stats?.scale ?? new THREE.Vector2(1, 1) },
    uWisps: { value: opt.wisps ?? 1 },
    uStars: { value: opt.stars ?? 1 },
    uGalaxy: { value: opt.galaxy ?? 1 },
    uShoot: { value: reduced ? 0 : (opt.shoot ?? 1) },      // reduced motion: no shooting stars, slower and gentler clouds
    uGalN: { value: galN }, uGalP: { value: galP },
    uDebug: { value: 0 },
  };
  const state = { time: opt.time ?? 0, statsMs: stats ? +stats.ms.toFixed(1) : null, rect, zq: stats?.zq ? Array.from(stats.zq, (v) => +v.toFixed(3)) : null, coreTint: stats?.coreTint?.toArray().map((v) => +v.toFixed(4)) ?? null };

  const patched = [];
  if (dome?.material) { patchMaterial(dome.material, shared, false, false, !!detail?.material && !!mapping); patched.push(dome.material); }
  if (detail?.material) { patchMaterial(detail.material, shared, !!stats, true); patched.push(detail.material); }

  return {
    uniforms: shared, patched, state,
    /** Advance the sky clock (seconds). */
    update(dt) { state.time += dt; shared.uTime.value = state.time; },
    setTime(t) { state.time = t; shared.uTime.value = t; },
    /** After live changes to uCld2.y / z, uCld3.w or uMix.x / y / w: renormalise the cloud field. */
    retune() {
      const m = shared.uMix.value, n = cloudNorm(noise, cld2.y, cld2.z, cld3.w, m.x, m.y, m.w);
      shared.uOctM.value.copy(n.octM); shared.uGNorm.value.copy(n.norm); m.copy(n.mix);
    },
    get time() { return state.time; },
  };
}
