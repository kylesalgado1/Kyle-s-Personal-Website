// Sky colour for the Kyle viewer. The palette keeps the sunset's brightness.
// Day and Night replace its illumination on the sky, portrait and scenery.
//
// The grade (GLSL kmSkyTint and its JS twin gradeLinear) works per colour in linear light, in OKLab:
//   - the colour's hue is measured against the sky's own mean hue (the anchor, measured from the sky texture at start); the
//     anchor goes to the target hue and every other hue keeps `keep` of its offset from the anchor (1 = a rigid rotation,
//     which turns the orange horizon green for far targets; 0 = one flat hue). Offsets beyond ~100 deg ramp back to a rigid
//     rotation so that the map stays continuous where the offset wraps (no seam between two nearly equal colours);
//   - its chroma is scaled by `chroma`;
//   - its luminance Y (Rec. 709, linear) is put back exactly: "same brightness" per pixel;
//   - out of gamut (a bright horizon cannot be a saturated blue at the same luminance), the colour moves toward the grey of
//     the same luminance until it fits: chroma is given up, never luminance, and nothing clips.
//   Identity: hue = anchor, keep = 1, chroma = 1 (and the shader skips the grade while `on` is 0: bit for bit the original).
//
// At night a direction-dependent atmosphere replaces the photographed sunset. The same cloud deck
// still moves in front of the stars. Its optical coverage and moon-facing edges come from sky_anim.js.
import * as THREE from 'three';
import { CLEAR_DIRECTION, daylight, MOON_DIRECTION } from './sunset.js';

const DEG = Math.PI / 180;
const TAU = 2 * Math.PI;
const LUM = [0.2126, 0.7152, 0.0722];

// OKLab lightness thresholds and linear radiance shared by the sky and its picker swatches.
export const NIGHT = {
  from: 0.42, full: 0.1,
  zenith: [0.00085, 0.00155, 0.0043],
  air: [0.018, 0.034, 0.072],
  city: [0.045, 0.029, 0.015],
  moon: [0.004, 0.007, 0.013],
};

// The clear sky and the unbroken marine layer share one horizon model.
const DAY = {
  clear: [0.038, 0.225, 0.595], clearHorizon: [0.67, 0.80, 0.94],
  cloud: [0.475, 0.4835, 0.495], cloudHorizon: [0.70, 0.715, 0.725],
  contrast: [0.67, 0.663, 0.65],
  glow: [0.20, 0.18, 0.135],
};

// Both weather weights are absolute, so a direct Day to Night transition
// uses Day for the entire non-night portion without a flash of sunset.
function dayShare(p) {
  const available = 1 - (p.night ?? 0);
  return available > 0 ? clamp01(((p.overcast ?? 0) + (p.clear ?? 0)) / available) : 0;
}
function cloudShare(p) {
  const day = (p.overcast ?? 0) + (p.clear ?? 0);
  return day > 0 ? clamp01((p.overcast ?? 0) / day) : 0;
}

// Day colors are linear RGB premultiplied by dayMix. Reset fades smoothly
// to the current weather's natural color, even during a weather change.
function dayPalette(p) {
  const clouds = cloudShare(p), mix = p.dayMix ?? 0;
  const color = [p.dayR ?? 0, p.dayG ?? 0, p.dayB ?? 0];
  // A longer path through clear air washes out the color at the horizon.
  const haze = (0.32 - 0.13 * clouds) * mix + (0.1 + 0.1 * clouds) * luminance(color);
  const blend = (a, b) => (a + (b - a) * clouds) * (1 - mix);
  const top = color.map((v, i) => blend(DAY.clear[i], DAY.cloud[i]) + v * (0.62 + 0.38 * clouds));
  const horizon = color.map((v, i) => blend(DAY.clearHorizon[i], DAY.cloudHorizon[i]) + 0.58 * v + haze);
  // Preserve texture in both bright and dark tints without clipping the cloud tops.
  const contrast = color.map((v, i) => DAY.contrast[i] * (1 - mix) + Math.min(1.55 * v, 1.52 * (mix - v), 0.65 * mix));
  return { top, horizon, contrast, clouds };
}

// The ambient light picks up the selected hue, with no exposure change for
// a grey pick. Black in the Day picker is charcoal, not a time change.
function dayLightTint(p) {
  if (!p.dayMix) return [1, 1, 1];
  const rgb = [p.dayR, p.dayG, p.dayB];
  const y = luminance(rgb);
  return rgb.map(v => 1 + Math.max(-0.7, Math.min(1.3, (v - y) / (y + 0.12))) * p.dayMix);
}

// ------------------------------------------------------------------ GLSL
/** Uniform declarations and kmSkyTint( vec3 linear ) -> vec3 linear (see the header). */
export const TINT_GLSL = /* glsl */`
uniform vec4 kmTintA;    // x: on (0 / 1), y: anchor hue, z: target hue (rad), w: share of each hue's offset from the anchor kept
uniform float kmTintC;   // chroma scale
uniform vec3 kmTintN;    // night, reciprocal baked sky luminance, share of Day
uniform vec4 kmDayTint;  // ambient RGB gain and cloud fraction within Day
uniform vec3 kmDayTop, kmDayHorizon, kmDayContrast;
#ifndef KM_SKY_STARS
varying vec3 vSkyW;
uniform vec3 uSkyMoon;
#endif
vec3 kmOklab( vec3 c ) {
  vec3 lms = vec3( dot( c, vec3( 0.4122214708, 0.5363325363, 0.0514459929 ) ),
                   dot( c, vec3( 0.2119034982, 0.6806995451, 0.1073969566 ) ),
                   dot( c, vec3( 0.0883024619, 0.2817188376, 0.6299787005 ) ) );
  lms = sign( lms ) * pow( abs( lms ), vec3( 1.0 / 3.0 ) );
  return vec3( dot( lms, vec3( 0.2104542553, 0.7936177850, -0.0040720468 ) ),
               dot( lms, vec3( 1.9779984951, -2.4285922050, 0.4505937099 ) ),
               dot( lms, vec3( 0.0259040371, 0.7827717662, -0.8086757660 ) ) );
}
vec3 kmOklabToLinear( vec3 lab ) {
  vec3 lms = vec3( dot( lab, vec3( 1.0, 0.3963377774, 0.2158037573 ) ),
                   dot( lab, vec3( 1.0, -0.1055613458, -0.0638541728 ) ),
                   dot( lab, vec3( 1.0, -0.0894841775, -1.2914855480 ) ) );
  lms = lms * lms * lms;
  return vec3( dot( lms, vec3( 4.0767416621, -3.3077115913, 0.2309699292 ) ),
               dot( lms, vec3( -1.2684380046, 2.6097574011, -0.3413193965 ) ),
               dot( lms, vec3( -0.0041960863, -0.7034186147, 1.7076147010 ) ) );
}
vec3 kmSkyGrade( vec3 c ) {
  const vec3 LUMW = vec3( 0.2126, 0.7152, 0.0722 );
  vec3 p = max( c, vec3( 0.0 ) );
  float Y = dot( p, LUMW );
  if ( Y <= 1e-7 ) return c;
  vec3 lab = kmOklab( p );
  float C = length( lab.yz );
  if ( C < 1e-6 ) return c;
  float d = atan( lab.z, lab.y ) - kmTintA.y;
  d -= 6.2831853 * floor( ( d + 3.14159265 ) / 6.2831853 );          // offset from the anchor, [-pi, pi)
  float keep = mix( kmTintA.w, 1.0, smoothstep( 1.75, 3.14159265, abs( d ) ) );
  float h = kmTintA.z + keep * d;
  vec3 o = kmOklabToLinear( vec3( lab.x, C * kmTintC * cos( h ), C * kmTintC * sin( h ) ) );
  float Y2 = dot( o, LUMW );
  o = Y2 > 1e-7 ? o * ( Y / Y2 ) : vec3( Y );                         // the pixel's own luminance, exactly
  float cap = max( 1.0, max( max( p.r, p.g ), p.b ) );               // the display's range (or the input's, if brighter)
  float hi = max( max( o.r, o.g ), o.b ), lo = min( min( o.r, o.g ), o.b ), t = 1.0;
  if ( hi > cap ) t = min( t, ( cap - Y ) / max( hi - Y, 1e-7 ) );
  if ( lo < 0.0 ) t = min( t, Y / max( Y - lo, 1e-7 ) );
  return mix( vec3( Y ), o, clamp( t, 0.0, 1.0 ) );                  // toward the grey of the same luminance: Y is kept
}
vec3 kmDaySky( vec3 c, vec3 d ) {
  float height = max( d.y, 0.0 );
  float air = exp( -6.5 * height );
  vec3 sky = mix( kmDayTop, kmDayHorizon, air );
  if ( kmDayTint.w < 1.0 ) {
    float sun = max( dot( d, vec3( ${CLEAR_DIRECTION.toArray()} ) ), 0.0 );
    sky += ( 1.0 - kmDayTint.w ) * ( 1.0 - air ) * pow( sun, 8.0 ) * vec3( ${DAY.glow} );
  }
  if ( kmDayTint.w <= 0.0 ) return sky;
  // The animated sky supplies optical depth and lighting across each bank.
  // For static captures retain the photographed texture's cloud detail.
  float ratio = dot( c, vec3( 0.2126, 0.7152, 0.0722 ) ) * kmTintN.y;
  vec2 field = ( ratio - 1.0 ) * vec2( 3.0, 0.32 );
  #ifdef KM_SKY_STARS
    field = mix( field, kmDayCloud.xy, kmDayCloud.z );
  #endif
  // Vary transmission through continuous cloud. Soft limits retain texture
  // even at the brightest and darkest parts of the moving layer.
  float density = field.x;
  float depth = 0.5 * density * inversesqrt( 1.0 + density * density );
  float edge = clamp( field.y, -0.14, 0.20 );
  return sky + kmDayTint.w * ( 1.0 - air ) * kmDayContrast * ( edge - depth );
}
vec3 kmSkyTint( vec3 c ) {
  if ( kmTintA.x < 0.5 ) return c;
  vec3 day = vec3( 0.0 );
  if ( kmTintN.x < 1.0 ) {
    if ( kmTintN.z < 1.0 ) {
      day = kmSkyGrade( c );
      #ifdef KM_SKY_STARS
        day = skyAfterglow( day );
      #endif
    }
    if ( kmTintN.z > 0.0 ) {
      day = mix( day, kmDaySky( c, normalize( vSkyW - cameraPosition ) ), kmTintN.z );
    }
  }
  if ( kmTintN.x <= 0.0 ) return day;
  vec3 d = normalize( vSkyW - cameraPosition );
  float h = max( d.y, 0.0 );
  // Shorter scale height for warm light scattered just above the valley.
  float air = exp( -8.9 * h );
  float city = exp( -19.0 * h ) * ( 1.0 + 0.27 * sin( 11.0 * d.x ) );
  float moon = pow( max( dot( d, uSkyMoon ), 0.0 ), 10.0 );
  vec3 clear = vec3( ${NIGHT.zenith} ) + air * vec3( ${NIGHT.air} )
             + city * vec3( ${NIGHT.city} ) + moon * vec3( ${NIGHT.moon} );
  #ifndef KM_SKY_STARS
    // Static sky: use the baked luminance to approximate thin cloud cover.
    float ratio = dot( c, vec3( 0.2126, 0.7152, 0.0722 ) ) * kmTintN.y;
    vec2 kmSkyCloud = vec2( 0.65 * smoothstep( 0.65, 1.6, ratio ), 0.0 );
    vec3 kmSkyStars = vec3( 0.0 );
  #endif
  // Shield the deep sky under dense banks. Thin edges scatter the off-camera
  // moonlight while the base of the cloud picks up light from the valley.
  float rim = smoothstep( -0.065, 0.145, kmSkyCloud.y );
  vec3 cloud = 0.30 * clear + vec3( 0.0016, 0.0024, 0.0040 )
             + vec3( 0.012, 0.018, 0.027 ) * rim * ( 0.75 + moon )
             + vec3( 0.025, 0.016, 0.009 ) * city;
  // At grazing elevations the distant cloud deck disappears into haze.
  // Keep the stars' full occlusion behind the haze and the clouds.
  float contrast = smoothstep( 0.068, 0.175, h );
  vec3 night = mix( clear, cloud, kmSkyCloud.x * contrast ) + kmSkyStars;
  float daylight = 1.0 - kmTintN.x;
  return mix( night, day, daylight * daylight );
}
`;

// ------------------------------------------------------------------ JS twin
export const srgbToLinear = (c) => (c <= 0.04045 ? c / 12.92 : ((c + 0.055) / 1.055) ** 2.4);
export const linearToSrgb = (c) => (c <= 0.0031308 ? 12.92 * c : 1.055 * c ** (1 / 2.4) - 0.055);
export const luminance = (c) => LUM[0] * c[0] + LUM[1] * c[1] + LUM[2] * c[2];

export function oklab([r, g, b]) {
  const l = Math.cbrt(0.4122214708 * r + 0.5363325363 * g + 0.0514459929 * b);
  const m = Math.cbrt(0.2119034982 * r + 0.6806995451 * g + 0.1073969566 * b);
  const s = Math.cbrt(0.0883024619 * r + 0.2817188376 * g + 0.6299787005 * b);
  return [
    0.2104542553 * l + 0.7936177850 * m - 0.0040720468 * s,
    1.9779984951 * l - 2.4285922050 * m + 0.4505937099 * s,
    0.0259040371 * l + 0.7827717662 * m - 0.8086757660 * s,
  ];
}

export function oklabToLinear([L, a, b]) {
  const l = (L + 0.3963377774 * a + 0.2158037573 * b) ** 3;
  const m = (L - 0.1055613458 * a - 0.0638541728 * b) ** 3;
  const s = (L - 0.0894841775 * a - 1.2914855480 * b) ** 3;
  return [
    4.0767416621 * l - 3.3077115913 * m + 0.2309699292 * s,
    -1.2684380046 * l + 2.6097574011 * m - 0.3413193965 * s,
    -0.0041960863 * l - 0.7034186147 * m + 1.7076147010 * s,
  ];
}

/** Hue (degrees, 0-360) and chroma of a linear colour in OKLab. */
export function hueChroma(rgb) {
  const [, a, b] = oklab(rgb.map((x) => Math.max(0, x)));
  return { hue: ((Math.atan2(b, a) / DEG) % 360 + 360) % 360, chroma: Math.hypot(a, b) };
}

/**
 * Mean atmosphere at the given elevation in degrees. Pass 0 for the
 * brightness-preserving palette grade used on UI elements and light probes.
 */
export function gradeLinear(c, p, atmosphere = 1, elevation = 11) {
  if (!p || !p.on) return c.slice();
  const o = gradeColor(c, p);
  const n = (p.night ?? 0) * atmosphere;
  const amount = dayShare(p) * atmosphere;
  if (!(n > 0 || amount > 0)) return o;
  const h = Math.max(Math.sin(elevation * DEG), 0);
  if (amount > 0) {
    const haze = Math.exp(-6.5 * h);
    const { top, horizon, clouds } = dayPalette(p);
    const sun = Math.max(0, h * CLEAR_DIRECTION.y - Math.cos(elevation * DEG) * CLEAR_DIRECTION.z);
    const glow = (1 - clouds) * (1 - haze) * sun ** 8;
    for (let i = 0; i < 3; i++) {
      const sky = top[i] + haze * (horizon[i] - top[i]) + DAY.glow[i] * glow;
      o[i] += amount * (sky - o[i]);
    }
  }
  if (!(n > 0)) return o;
  const air = Math.exp(-8.9 * h), city = Math.exp(-19 * h);
  const moon = Math.max(h * MOON_DIRECTION.y - Math.cos(elevation * DEG) * MOON_DIRECTION.z, 0) ** 10;
  const day = daylight(n);
  return o.map((v, i) => day * v + (1 - day) *
    (NIGHT.zenith[i] + air * NIGHT.air[i] + city * NIGHT.city[i] + moon * NIGHT.moon[i]));
}

/** The hue and chroma grade alone (kmSkyGrade): luminance kept. */
function gradeColor(c, p) {
  const q = c.map((x) => Math.max(0, x));
  const Y = luminance(q);
  if (Y <= 1e-7) return c.slice();
  const [L, a, b] = oklab(q);
  const C = Math.hypot(a, b);
  if (C < 1e-6) return c.slice();
  let d = Math.atan2(b, a) - p.anchor * DEG;
  d -= TAU * Math.floor((d + Math.PI) / TAU);
  const ss = (e0, e1, x) => { const t = Math.min(1, Math.max(0, (x - e0) / (e1 - e0))); return t * t * (3 - 2 * t); };
  const keep = p.keep + (1 - p.keep) * ss(1.75, Math.PI, Math.abs(d));
  const h = p.hue * DEG + keep * d;
  let o = oklabToLinear([L, C * p.chroma * Math.cos(h), C * p.chroma * Math.sin(h)]);
  const Y2 = luminance(o);
  o = Y2 > 1e-7 ? o.map((x) => x * (Y / Y2)) : [Y, Y, Y];
  const cap = Math.max(1, ...q);
  const hi = Math.max(...o), lo = Math.min(...o);
  let t = 1;
  if (hi > cap) t = Math.min(t, (cap - Y) / Math.max(hi - Y, 1e-7));
  if (lo < 0) t = Math.min(t, Y / Math.max(Y - lo, 1e-7));
  t = Math.min(1, Math.max(0, t));
  return o.map((x) => Y + (x - Y) * t);
}

// ------------------------------------------------------------------ parameters
// The looks offered (hue: the target OKLCh hue in degrees for the sky's mean colour; keep: the share of the sky's own hue
// spread kept around it, so a sunset keeps its warm horizon and cool top; chroma: x the sky's chroma). The pink sky is about
// hue 352, chroma 0.10 (OKLab) at the photo framing.
export const SKY_TINT_PRESETS = [
  { id: 'original', name: 'Sunset pink', identity: true },
  { id: 'lavender', name: 'Lavender', hue: 305, keep: 0.55, chroma: 0.8 },
  { id: 'twilight', name: 'Twilight blue', hue: 262, keep: 0.5, chroma: 0.85 },
  { id: 'peach', name: 'Peach', hue: 50, keep: 0.55, chroma: 0.85 },
  { id: 'golden', name: 'Golden hour', hue: 57, keep: 0.73, chroma: 0.94, sunset: 1 },
  { id: 'coral', name: 'Coral', hue: 26, keep: 0.6, chroma: 1.05 },
  { id: 'aurora', name: 'Aurora teal', hue: 192, keep: 0.45, chroma: 0.75 },
];
// a custom colour: its hue, and its chroma relative to the sky's within these limits (a picker's vivid colours would
// otherwise turn the sky neon); greys (no hue) keep the sky's hue and wash it out toward grey
export const CUSTOM = { keep: 0.55, chromaMin: 0.15, chromaMax: 1.5, greyChroma: 0.02 };
// A fallback anchor (the pink sky's mean colour at the photo framing, linear) for a sky texture that cannot be read.
const ANCHOR_FALLBACK = [0.594, 0.234, 0.366];
const REF_Y_FALLBACK = LUM[0] * ANCHOR_FALLBACK[0] + LUM[1] * ANCHOR_FALLBACK[1] + LUM[2] * ANCHOR_FALLBACK[2];
const refYOf = (anchor) => (anchor?.rgb ? luminance(anchor.rgb) : REF_Y_FALLBACK);

/** The identity parameters for an anchor (the grade is off). */
export function identityParams(anchor) {
  return { on: false, anchor: anchor.hue, hue: anchor.hue, keep: 1, chroma: 1, night: 0, refY: refYOf(anchor), id: 'original' };
}

// A Day color is independent of both the weather and the time of day.
// Use the sunset palette's graded anchor for a preset. Compress custom RGB
// into a daylight range with room for the cloud highlights and shadows.
function dayParams(weather, color, anchor) {
  if (weather !== 'clear' && weather !== 'cloudy') return null;
  const p = { ...identityParams(anchor), on: true, id: 'day', weather, dayColor: null, chroma: 0,
    sunset: 0, clear: +(weather === 'clear'), overcast: +(weather === 'cloudy') };
  if (color == null) return p;
  if (typeof color !== 'string') return null;
  const id = color.trim().toLowerCase();
  const preset = SKY_TINT_PRESETS.find(item => item.id === id);
  const hex = parseHex(id);
  if (!preset && !hex) return null;
  const tint = makeParams(preset ?? id, anchor);
  const rgb = hex ? hex.map(srgbToLinear) : gradeLinear(anchor.rgb, tint, 0);
  const y = luminance(rgb);
  const [dayR, dayG, dayB] = hex ? rgb.map(v => 0.042 + 0.68 * v + 0.12 * y) : rgb;
  return { ...p, dayColor: tint.id, hue: tint.hue, keep: tint.keep, chroma: tint.chroma,
    dayMix: 1, dayR, dayG, dayB };
}

/**
 * Tint parameters for a preset id, a preset object or a colour ('#b9a3e3', 'b9a3e3', '#abc'); null when not understood.
 * The colour's hue and chroma set the sky's; its lightness only counts when dark (NIGHT.from and below): then the sky
 * darkens toward a moonlit sky (`night`), with black giving full night.
 */
export function makeParams(spec, anchor) {
  if (spec && typeof spec === 'object' && !Array.isArray(spec)) {
    if (spec.weather != null) return dayParams(spec.weather, spec.color ?? spec.dayColor, anchor);
    if (spec.identity) return identityParams(anchor);
    if (Number.isFinite(spec.hue)) {
      return { on: true, anchor: anchor.hue, hue: ((spec.hue % 360) + 360) % 360, keep: clamp01(spec.keep ?? CUSTOM.keep), chroma: Math.max(0, spec.chroma ?? 1), night: clamp01(spec.night ?? 0), sunset: clamp01(spec.sunset ?? 0), refY: refYOf(anchor), id: spec.id ?? null };
    }
    return null;
  }
  if (typeof spec !== 'string') return null;
  const s = spec.trim().toLowerCase();
  if (s === 'day' || s === 'cloudy' || s === 'clear') return dayParams(s === 'day' ? 'cloudy' : s, null, anchor);
  const preset = SKY_TINT_PRESETS.find((x) => x.id === s);
  if (preset) return makeParams(preset, anchor);
  const rgb = parseHex(s === 'black' || s === 'night' ? '#000' : s);
  if (!rgb) return null;
  const lin = rgb.map(srgbToLinear);
  const { hue, chroma } = hueChroma(lin);
  const ratio = anchor.chroma > 1e-4 ? chroma / anchor.chroma : 1;
  const night = nightOf(oklab(lin)[0]);
  const base = { on: true, anchor: anchor.hue, night, refY: refYOf(anchor), id: `#${toHex(rgb.map((x) => x * 255))}` };
  if (chroma < CUSTOM.greyChroma) {
    // no usable hue (grey, white, black): keep the sky's hue, take the colour's (low) saturation; a dark grey goes on down
    // to none as the moonlit atmosphere takes over.
    return { ...base, hue: anchor.hue, keep: 1, chroma: Math.max(CUSTOM.chromaMin * (1 - night), Math.min(1, ratio)) };
  }
  return { ...base, hue, keep: CUSTOM.keep, chroma: Math.min(CUSTOM.chromaMax, Math.max(CUSTOM.chromaMin, ratio)) };
}

/** The night (0..1) of a picked colour's OKLab lightness L: none above NIGHT.from, full at NIGHT.full and below. */
export function nightOf(L) {
  const t = Math.min(1, Math.max(0, (NIGHT.from - L) / (NIGHT.from - NIGHT.full)));
  return t * t * (3 - 2 * t);
}

/**
 * How pale (washed out toward white / grey) the sky of parameters `p` is, 0..1: 1 for a grey or white pick (chroma at the
 * custom minimum), 0 from about half the sky's own chroma up (every preset, the original), and 0 at night.
 */
export function skyPaleness(p) {
  if (!p?.on) return 0;
  const t = Math.min(1, Math.max(0, (p.chroma - CUSTOM.chromaMin) / (0.55 - CUSTOM.chromaMin)));
  return (1 - t * t * (3 - 2 * t)) * (1 - Math.min(1, Math.max(0, p.night ?? 0)));
}

// One list for interpolation, comparison and the spring. All optional
// linear channels are zero outside their own time of day.
const CHANNELS = ['keep', 'chroma', 'night', 'sunset', 'overcast', 'clear', 'dayMix', 'dayR', 'dayG', 'dayB'];
function transitionParams(target, hue) {
  const p = { on: true, anchor: target.anchor, id: target.id, refY: target.refY, hue: ((hue % 360) + 360) % 360 };
  if (target.weather) { p.weather = target.weather; p.dayColor = target.dayColor; }
  return p;
}

/** Parameters between a and b (t 0..1): the target hue along the shorter arc, other channels linearly. */
export function lerpParams(a, b, t) {
  if (t <= 0) return { ...a };
  if (t >= 1) return { ...b };
  let dh = (b.hue - a.hue) % 360;
  if (dh > 180) dh -= 360; else if (dh < -180) dh += 360;
  const p = transitionParams(b, a.hue + dh * t);
  p.on = a.on || b.on;
  for (const key of CHANNELS) p[key] = (a[key] ?? 0) + ((b[key] ?? 0) - (a[key] ?? 0)) * t;
  return p;
}

/** Do two parameter sets give the same picture? */
export function sameParams(a, b) {
  if (!a || !b) return a === b;
  if (!a.on && !b.on) return true;
  return a.on === b.on && Math.abs(a.hue - b.hue) < 1e-4
    && CHANNELS.every(key => Math.abs((a[key] ?? 0) - (b[key] ?? 0)) < 1e-5);
}

/** The uniforms kmSkyTint reads (one object per material family; write with writeTintUniforms). */
export function makeTintUniforms() {
  return {
    kmTintA: { value: new THREE.Vector4(0, 0, 0, 1) }, kmTintC: { value: 1 },
    kmTintN: { value: new THREE.Vector3(0, 1 / REF_Y_FALLBACK, 0) },
    kmDayTint: { value: new THREE.Vector4(1, 1, 1, 0) },
    kmDayTop: { value: new THREE.Vector3() }, kmDayHorizon: { value: new THREE.Vector3() },
    kmDayContrast: { value: new THREE.Vector3() },
  };
}

export function writeTintUniforms(u, p) {
  u.kmTintA.value.set(p?.on ? 1 : 0, (p?.anchor ?? 0) * DEG, (p?.hue ?? 0) * DEG, p?.keep ?? 1);
  u.kmTintC.value = p?.chroma ?? 1;
  const day = p?.on ? dayShare(p) : 0;
  u.kmTintN.value.set(p?.on ? clamp01(p.night ?? 0) : 0, 1 / Math.max(p?.refY ?? REF_Y_FALLBACK, 1e-4), day);
  if (day > 0) {
    const { top, horizon, contrast, clouds } = dayPalette(p);
    u.kmDayTint.value.set(...dayLightTint(p), clouds);
    u.kmDayTop.value.fromArray(top);
    u.kmDayHorizon.value.fromArray(horizon);
    u.kmDayContrast.value.fromArray(contrast);
  } else u.kmDayTint.value.set(1, 1, 1, 0);
}

/**
 * Patch a sky MeshBasicMaterial so its final colour goes through kmSkyTint (after everything the material does, including
 * sky_anim's clouds and stars: it is chained after any onBeforeCompile already installed, and keys its programs apart).
 */
export function patchSkyMaterial(mat, uniforms) {
  const prev = mat.onBeforeCompile;
  const prevKey = mat.customProgramCacheKey;
  const ownPrev = prev && prev !== THREE.Material.prototype.onBeforeCompile;
  const ownKey = prevKey && prevKey !== THREE.Material.prototype.customProgramCacheKey;
  mat.onBeforeCompile = (shader, renderer) => {
    if (ownPrev) prev.call(mat, shader, renderer);
    Object.assign(shader.uniforms, uniforms);
    if (!shader.fragmentShader.includes('#include <opaque_fragment>')) {
      console.warn('sky tint: the sky material has no opaque_fragment chunk: the sky keeps its colour');
      return;
    }
    // A static sky needs the same ray as the animated sky for the horizon.
    if (!shader.fragmentShader.includes('#define KM_SKY_STARS')) {
      shader.uniforms.uSkyMoon = { value: MOON_DIRECTION };
      shader.vertexShader = shader.vertexShader
        .replace('#include <common>', '#include <common>\nvarying vec3 vSkyW;')
        .replace('#include <project_vertex>', '#include <project_vertex>\nvSkyW = ( modelMatrix * vec4( transformed, 1.0 ) ).xyz;');
    }
    shader.fragmentShader = shader.fragmentShader
      .replace('#include <fog_pars_fragment>', `#include <fog_pars_fragment>\n${TINT_GLSL}`)
      .replace('#include <opaque_fragment>', 'outgoingLight = kmSkyTint( outgoingLight );\n#include <opaque_fragment>');
  };
  mat.customProgramCacheKey = () => `${ownKey ? prevKey.call(mat) : 'kmSky'}|kmSkyTint5`;
  mat.needsUpdate = true;
}

// ------------------------------------------------------------------ the sky's own colour
/**
 * The anchor: the mean colour (linear) of the sky texture the camera sees (the inset; else the dome), its OKLab hue and
 * chroma, and three elevation bands (low, mid, top) for the swatches. Reads the texture once through a small canvas.
 */
export function measureSkyAnchor(mesh) {
  const fallback = () => {
    const hc = hueChroma(ANCHOR_FALLBACK);
    return { rgb: ANCHOR_FALLBACK.slice(), ...hc, bands: [ANCHOR_FALLBACK, ANCHOR_FALLBACK, ANCHOR_FALLBACK].map((x) => x.slice()), measured: false };
  };
  const img = mesh?.material?.map?.image;
  const W0 = img?.width | 0, H0 = img?.height | 0;
  if (!W0 || !H0) return fallback();
  let px, W, H;
  try {
    W = Math.min(512, W0); H = Math.max(1, Math.round((H0 / W0) * W));
    const cv = typeof OffscreenCanvas !== 'undefined' ? new OffscreenCanvas(W, H) : Object.assign(document.createElement('canvas'), { width: W, height: H });
    const ctx = cv.getContext('2d', { willReadFrequently: true });
    ctx.drawImage(img, 0, 0, W, H);
    px = ctx.getImageData(0, 0, W, H).data;
  } catch (err) {
    console.warn(`sky tint: cannot read the sky texture (${err?.message || err}); using the default anchor`);
    return fallback();
  }
  // which image rows are high in the sky: the sign of the covariance of elevation and v over the mesh's vertices
  let upIsLowRow = true;
  const pos = mesh.geometry?.attributes?.position, uv = mesh.geometry?.attributes?.uv;
  if (pos && uv) {
    mesh.updateMatrixWorld(true);
    const v = new THREE.Vector3();
    let n = 0, se = 0, sv = 0, sev = 0;
    for (let i = 0; i < pos.count; i++) {
      v.fromBufferAttribute(pos, i).applyMatrix4(mesh.matrixWorld);
      const el = Math.asin(Math.max(-1, Math.min(1, v.y / Math.max(v.length(), 1e-9)))), tv = uv.getY(i);
      n++; se += el; sv += tv; sev += el * tv;
    }
    if (n > 1) upIsLowRow = (sev / n - (se / n) * (sv / n)) < 0;   // glTF: image row 0 = v 0
  }
  const lut = new Float32Array(256);
  for (let i = 0; i < 256; i++) lut[i] = srgbToLinear(i / 255);
  const sum = [0, 0, 0], bands = [[0, 0, 0], [0, 0, 0], [0, 0, 0]], cnt = [0, 0, 0];
  for (let y = 0; y < H; y++) {
    const third = Math.min(2, Math.floor((y / H) * 3));
    const band = upIsLowRow ? 2 - third : third;                       // 0 low, 1 mid, 2 top
    for (let x = 0; x < W; x++) {
      const o = (y * W + x) * 4, c = [lut[px[o]], lut[px[o + 1]], lut[px[o + 2]]];
      for (let k = 0; k < 3; k++) { sum[k] += c[k]; bands[band][k] += c[k]; }
      cnt[band]++;
    }
  }
  const N = W * H, rgb = sum.map((s) => s / N);
  return { rgb, ...hueChroma(rgb), bands: bands.map((b, i) => b.map((s) => s / Math.max(1, cnt[i]))), measured: true };
}

// ------------------------------------------------------------------ the light
// Kyle's calibrated light is white although the sky is pink: the phone's white balance (and the probe's per-channel gains,
// G x 2.14) took the pink out. The plain ratio "new sky / pink sky" is therefore the wrong light for a far hue: blue / pink is
// cyan-green (a blue sky has more green than a pink one at the same luminance), and it turned his skin olive (measured: hue
// 124-138 deg, face 0.75-0.79x as bright under the twilight / teal looks). Instead the light takes the NEW sky's own hue, as
// a tint of the white light: OKLab (1, c cos h, c sin h) with h = the graded sky's mean hue and c = LIGHT.k x the smaller of
// (how far the sky's mean colour moved, its new chroma): no tint at the identity, little for a nearby look (peach, coral),
// little for a washed-out (grey) sky. The tint multiplies the untinted light (the probe's gain: exact, the light keeps its
// own directional colour), and is scaled so a reference colour keeps its luminance (Kyle: his cheeks; the scenery: the
// straw field): the face stays as bright as before, whatever the colour.
// Chosen by looking at the photo framing (build/verify/r10/faces*.png): at k 0.6 lavender barely showed on him; at ~1 the
// blue / lavender looks read as the sky's light, but warm looks pushed the (already warm) skin orange and the teal one made
// it sickly green. Hence the hue weights: green-teal tints at ~0.55, warm ones at ~0.85 (`hueWeight`).
export const LIGHT = {
  k: 0.9,                                        // tint chroma per unit of the sky's colour change (OKLab), at strength 1
  maxChroma: 0.07,                               // the tint's chroma at most (OKLab), before the hue weight
  refKyle: [0.533, 0.165, 0.120],                // linear: the cheeks under the untinted light (sRGB 193 113 98)
  refScene: [0.074, 0.045, 0.033],               // linear: the straw field (sRGB 77 60 51)
  // The portrait has a separate fill. Scene intensity also falls with the sky.
  nightKyle: [0.283, 0.505, 0.665],
  nightScene: [0.47, 0.82, 1.35],
  dayKyle: [0.86, 1.16, 1.30],
  dayScene: [0.96, 1.0, 1.04],
};

/**
 * The light's tint (linear, per channel) for sky parameters `p`: [1, 1, 1] at the identity. `strength` scales the tint's
 * chroma (0 = the untinted light); `ref` is the colour whose luminance the tint keeps.
 */
export function lightTint(anchor, p, strength = 1, ref = LIGHT.refKyle) {
  if (!p?.on || !(strength > 0)) return [1, 1, 1];
  const [, a0, b0] = oklab(anchor.rgb);
  const [, a1, b1] = oklab(gradeLinear(anchor.rgb, p, 0).map((x) => Math.max(0, x)));   // its hue: without the night grade
  const moved = Math.hypot(a1 - a0, b1 - b0), c1 = Math.hypot(a1, b1);
  const h = Math.atan2(b1, a1);
  // the cap grows with strength above 1 (else ?tintkyle= 1.5-2 changed nothing for the capped looks); a sky that kept its hue
  // (a grey, washed-out or more vivid pink pick) gives no tint: the hue gate reaches 1 at 25 deg (every preset is 34+ away)
  const hueMoved = Math.abs((((h / DEG - anchor.hue) % 360) + 540) % 360 - 180);
  const gate = Math.min(1, hueMoved / 25) ** 2 * (3 - 2 * Math.min(1, hueMoved / 25));
  // Fade out the picker's hue as moonlight takes over, including near-black colours.
  const day = 1 - Math.min(1, Math.max(0, p.night ?? 0));
  const c = Math.min(LIGHT.maxChroma * Math.max(1, strength), LIGHT.k * strength * Math.min(moved, c1)) * hueWeight(h / DEG) * gate * day;
  if (!(c > 1e-5)) return [1, 1, 1];
  const t = oklabToLinear([1, c * Math.cos(h), c * Math.sin(h)]).map((x) => Math.max(x, 1e-4));
  const s = luminance(ref) / Math.max(luminance(ref.map((x, i) => x * t[i])), 1e-6);
  return t.map((x) => x * s);
}

/** How much of the tint skin takes well, by the tint's OKLab hue (degrees): less for green-teal (~165) and warm (~60) light. */
export function hueWeight(hDeg) {
  const d = (x, c) => { let e = ((x - c) % 360 + 540) % 360 - 180; return e; };
  return 1 - 0.45 * Math.exp(-((d(hDeg, 165) / 45) ** 2)) - 0.15 * Math.exp(-((d(hDeg, 60) / 35) ** 2));
}

/** CSS colours of a parameter set: the graded sky bands (low, mid, top) as sRGB hex. */
export function swatchColors(anchor, p) {
  const elevation = [5, 11, 18];
  return anchor.bands.map((b, i) => `#${toHex(gradeLinear(b, p, 1, elevation[i]).map((x) => Math.round(Math.min(1, Math.max(0, linearToSrgb(x))) * 255)))}`);
}

/** An sRGB colour (0-255) through the sky's hue and chroma grade `p` (not its night), as sRGB 0-255 (unrounded): page colours that follow the sky. */
export function gradeSrgb(rgb255, p) {
  if (!p?.on) return rgb255.slice();
  // the page's colours take the sky's hue only: a night sky must not turn the menu's light text dark
  return gradeLinear(rgb255.map((v) => srgbToLinear(v / 255)), p, 0).map((x) => Math.min(1, Math.max(0, linearToSrgb(x))) * 255);
}

/**
 * One light that follows the sky: its untinted light was made at the probe gain `mult` (`original`: { texture, scale }, kept
 * and restored as it was at the identity, never disposed); `build(mult)` renders the probe at another gain (a PMREM render
 * target), `apply(texture, scale)` puts a light in. Where the shader has a gain uniform, apply it after sampling
 * the filtered map. Filtering is linear, so changing the tint needs no extra render targets.
 */
export class LightSlot {
  constructor({ name, build, apply, mult = [1, 1, 1], original, ref = LIGHT.refKyle, strength = 1,
    sunsetStrength = 1, dayStrength = 0.115, gain, nightBalance = [1, 1, 1], dayBalance = [1, 1, 1] }) {
    Object.assign(this, { name, build, apply, mult, original, ref, strength, sunsetStrength, dayStrength, gain, nightBalance, dayBalance });
    this.tint = [1, 1, 1];      // the tint of the light in use
    this.owned = null;          // the render target in use that this slot built
    this.stats = { rebuilds: 0, tint: [1, 1, 1] };
  }

  /** A new untinted light (the owner relit itself at gain `mult`): drop what this slot built. */
  reset(original, mult = this.mult) {
    this.release();
    Object.assign(this, { original, mult, tint: [1, 1, 1] });
    this.gain?.value.setScalar(1);
  }

  /** Bring the light to the sky's parameters `p`. */
  step(anchor, p) {
    const strength = this.strength * (1 + (this.sunsetStrength - 1) * (p.sunset ?? 0));
    const amount = dayShare(p);
    const t = amount === 1 ? [1, 1, 1] : lightTint(anchor, p, strength, this.ref);
    if (amount > 0) {
      const tint = dayLightTint(p);
      // Keep the face neutral enough to preserve the photographed skin.
      const weight = this.dayStrength * strength;
      for (let i = 0; i < 3; i++) {
        const gain = this.dayBalance[i] * (1 + (tint[i] - 1) * weight);
        t[i] = t[i] * (1 - amount) + gain * amount;
      }
    }
    if (this.gain) {
      const day = daylight(p.night ?? 0);
      const color = t.map((c, i) => day * c + (1 - day) * this.nightBalance[i]);
      this.gain.value.fromArray(color);
      const changed = color.some((c, i) => this.tint[i] !== c);
      this.stats.tint = this.tint = color;
      return changed;
    }
    if (t.every((x) => x === 1)) {                     // the identity: the original light, as it was (checked first: a
      const restore = this.owned !== null || this.tint.some((x) => x !== 1);   // rebuild a hair away from it must not stay)
      if (restore) { this.apply(this.original.texture, this.original.scale); this.release(); }
      this.tint = t;
      this.stats.tint = t;
      return restore;
    }
    if (t.every((x, i) => Math.abs(x - this.tint[i]) < 1e-4)) return false;
    let rt;
    try { rt = this.build(this.mult.map((m, i) => m * t[i])); } catch (err) {
      console.warn(`sky tint: ${this.name} light not rebuilt (${err?.message || err})`);
      return false;
    }
    this.apply(rt.texture, this.original.scale);
    this.release();
    this.owned = rt;
    this.tint = t;
    this.stats.rebuilds++;
    this.stats.tint = t;
    return true;
  }

  release() { if (this.owned) { this.owned.dispose(); this.owned = null; } }
}

/**
 * The sky colour state: the current parameters follow the target through a critically damped spring per parameter (target
 * hue along the shorter arc, keep, chroma): a pick starts gently, ~99 % there after `duration` s, and a new target while
 * moving (dragging the custom colour) keeps the velocity instead of restarting from rest. Written each update to the visible
 * sky (`applySky`) and to both light gains. Unpatched materials fall back to one probe rebuild per frame.
 */
const SPRING_RATE = 6.6;          // omega x duration: (1 + 6.6) e^-6.6 = 1 % of the way left at `duration`
const REST = { hue: 0.05, val: 1e-4, vHue: 0.5, vVal: 1e-3 };   // close enough to snap to the target (deg, -, deg/s, 1/s)

export class SkyTint {
  constructor({ anchor, applySky, duration = 1.4 }) {
    this.anchor = anchor;
    this.applySky = applySky;
    this.duration = duration;
    this.identity = identityParams(anchor);
    this.current = { ...this.identity };
    this.target = { ...this.identity };
    this.vel = new Array(1 + CHANNELS.length).fill(0); // hue followed by linear channels
    this.omega = SPRING_RATE / duration;
    this.moving = false;
    this.turn = 0;
    this.slots = [];
    this.listeners = new Set();
    applySky(this.current);
  }

  addLight(slot) { this.slots.push(slot); slot.step(this.anchor, this.current); return slot; }

  /** Move to a preset id / colour / parameter object. `instant`: no transition. Returns the parameters, or null. */
  set(spec, { instant = false, duration } = {}) {
    const p = spec?.kmParams ? spec : makeParams(spec, this.anchor);
    if (!p) return null;
    p.kmParams = true;
    const same = sameParams(p, this.target);
    this.target = p;
    if (instant) {
      this.snap();
    } else if (!same || this.moving) {
      this.omega = SPRING_RATE / Math.max(duration ?? this.duration, 1e-3);
      if (!same) this.moving = true;
    }
    for (const f of this.listeners) f(this.target);
    return p;
  }

  onChange(f) { this.listeners.add(f); return () => this.listeners.delete(f); }

  /** Bring every light to the current parameters again (after a slot's reset()). */
  relight() { for (const s of this.slots) s.step(this.anchor, this.current); }

  /** Straight to the target: the sky and every light. */
  snap() {
    this.current = { ...this.target };
    this.vel.fill(0);
    this.moving = false;
    this.applySky(this.current);
    this.relight();
  }

  update(dt) {
    if (!this.moving || !(dt > 0)) return;
    const c = this.current, g = this.target, w = this.omega, ex = Math.exp(-w * dt);
    const e = [((c.hue - g.hue) % 360 + 540) % 360 - 180];
    for (const key of CHANNELS) e.push((c[key] ?? 0) - (g[key] ?? 0));
    for (let i = 0; i < e.length; i++) {           // exact step of x'' = -2w x' - w^2 (x - target) for a fixed target
      const k = (this.vel[i] + w * e[i]) * dt;
      e[i] = (e[i] + k) * ex;
      this.vel[i] = (this.vel[i] - w * k) * ex;
    }
    if (e.every((v, i) => Math.abs(v) < (i ? REST.val : REST.hue) && Math.abs(this.vel[i]) < (i ? REST.vVal : REST.vHue))) {
      this.snap();
      return;
    }
    this.current = transitionParams(g, g.hue + e[0]);
    for (let i = 0; i < CHANNELS.length; i++) {
      const key = CHANNELS[i], value = (g[key] ?? 0) + e[i + 1];
      this.current[key] = key === 'chroma' ? Math.max(0, value) : clamp01(value);
    }
    this.applySky(this.current);
    const n = this.slots.length;
    for (const slot of this.slots) if (slot.gain) slot.step(this.anchor, this.current);
    for (let j = 0; j < n; j++) {
      const s = this.slots[this.turn++ % n];
      if (!s.gain && s.step(this.anchor, this.current)) break;
    }
  }

  /** Jump to the end of the transition (the lights are rebuilt synchronously): for captures and harnesses. */
  settle() {
    if (this.moving) this.snap();
    return true;
  }
}

// ------------------------------------------------------------------ helpers
function clamp01(x) { return Math.min(1, Math.max(0, +x || 0)); }

function parseHex(s) {
  const m = /^#?([0-9a-f]{3}|[0-9a-f]{6})$/.exec(s);
  if (!m) return null;
  let h = m[1];
  if (h.length === 3) h = h.split('').map((c) => c + c).join('');
  return [0, 2, 4].map((i) => parseInt(h.slice(i, i + 2), 16) / 255);
}

/** 'rrggbb' of a colour given as 0-255 values. */
function toHex(rgb255) {
  return rgb255.map((v) => Math.min(255, Math.max(0, Math.round(v))).toString(16).padStart(2, '0')).join('');
}
