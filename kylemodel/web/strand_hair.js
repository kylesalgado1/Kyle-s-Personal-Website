// Strand hair (2026-12-04, web port): the turntable's strand groom drawn as real strands in the browser, as the hybrid
// hair's sides and back (the front stays the photo's hair: hair_strands.js HYBRID).
//
// Data: web/strands/strands.json + strands.bin + strands_vol.bin, written by
// turntable/build/webhair/src/export_web_strands.py from the turntable groom (turntable/src/groom.py) grown on the
// website's own (unrefined) KM_Head. ~32k strands x 12 points in the GLB's model frame, ordered so that any prefix is
// spatially even (a phone draws a prefix), plus per point a baked sky visibility (the IBL has no occlusion) and a neck
// share, per strand a tone and how many real strands it stands for.
//
// Drawing: camera-facing ribbons expanded in the vertex shader (two vertices per point, an index buffer). Opaque, no
// alpha-to-coverage: a ribbon is drawn at its true width, at least P.minPx device px; a strand point thinner than that is
// drawn at minPx with the probability its true width / minPx (each strand compares against its own random level, so a
// strand ends where it gets thin enough: tapering, randomly long tips), else its ribbon collapses there. So partial
// coverage comes from the MSAA samples the geometry covers, never from alpha-to-coverage's dither (stage A's halftone
// dots on the nape and tips), and overlapping strands add up by themselves. Each point follows the 'head' bone, or the
// 'neck' bone by its neck share, as a rigid offset from the bones' rest pose; and the breeze (breeze.js, the same
// displacement as the shell's, a function of the rest position). The hybrid's weight W (hair_strands.js GLSL_HB_W, the
// same uniforms as the shell's cut) drops the points in front: a point is kept where W is above its strand's own level
// (HYBRID.strand), its ribbon tapering to that point. Shading: dark albedo x baked visibility x Kyle's own IBL (the
// envMap and envMapIntensity of his materials, with the same sky gain and moon direction), plus a weak sheen.
// The mesh is a child of the character's root (the shadow pass draws that root). KyleCharacter.prepare would give its
// ShaderMaterial an envMap (a recompile): main.js installs it once the environment's swap (prepare's second run) is over.
//
//   const data = StrandHair.fetch();        // start the download (any time, e.g. before the GLB is in)
//   const S = StrandHair.fromData(gltf, await data, { character, hybrid: hairStrands.hb, breeze });
//   S.install();             // under the character's root, visible
//   S.setCount(n);           // draw the first n strands (n < all: the width per strand grows to keep the density)
//   S.debug = 0..5;          // 0 shaded, 1 flat white (coverage), 2 visibility, 3 neck share, 4 hair normal, 5 the hybrid's W
//   S.enabled = false;       // hide
//   shadows.addCaster(S.caster, { makeDepthMaterial: () => S.makeDepthMaterial() });   // a prefix of the strands as caster
//   S.hull.visible = false;  // the depth hull off (the lens then treats thin tips over the scenery as scenery)
import * as THREE from 'three';
import { MOON_DIRECTION } from './sunset.js';
import { GLSL_HB_W, GLSL_HB_LIFT, HYBRID } from './hair_strands.js';

const DATA_URL = new URL('./strands/', import.meta.url);

export const STRAND_HAIR = {
  minPx: 0.75,                    // narrowest ribbon (device px); thinner strand points are drawn this wide, a share of them
  albedo: [0.0105, 0.0064, 0.0089], // linear; calibrated at the photo framing so the mean over the photo's hair matches today's
                                  // site (build/verify/port/hair/calib.py; lens veil 0.0024/0.0010/0.0008 and the sheen
                                  // 0.003 taken off first); tone spreads it by toneSpread
  toneSpread: 0.35,
  aoFloor: 0.10,                  // visibility never darkens below this share (multiple scattering inside the hair)
  aoPow: 0.8,
  neutral: 0.6,                   // share of the light's chroma removed (the env light's green gain turns dark hair grey-green)
  // (r15) the live view only ((1 - view takeover) x hybrid mix; side / orbit views keep the look above, Cycles-matched):
  // the photo's hair beside the strands carries its own occlusion and the photo's key light (from Kyle's right) in its
  // texture, and takes the light's full chroma. The strands' baked visibility (0.2-0.5 at the seam) and neutral made them
  // 2.4-2.7x darker on his right, 1.3x on his left, and cooler (b/g 1.21 vs the shell's 1.09). In the live view the
  // diffuse visibility goes this share of the way to 1 ([Kyle's right, left], ramp +-2 cm about the hybrid axis; the
  // sheen keeps its own), and neutral is liveNeutral (notes: build/verify/port/r15/colour/NOTES.md).
  liveVis: [1.0, 0.4],
  // (r15 review) ...by height: below rest y liveLow.y[1] the share goes to liveLow.vis [right, left] (fully by y[0], m; his
  // right 1 -> 0.6, his left 0.4 -> 0.45): the nape under the ears is in the head's shadow in the photo too (the whole right
  // side at liveVis lit it like the key-lit top, 1.6x his left). Nape / top photo hair (G) rest 0.66 / 0.61, right / left 1.08
  liveLow: { vis: [0.6, 0.45], y: [1.59, 1.63] },
  liveNeutral: 0,
  // (r15 review) ...and the diffuse x liveTint (rgb): the strands' green ran ~5 % under the photo's hair beside them under every
  // sky tint (seam r/g, b/g: original 1.56 / 1.15 vs 1.49 / 1.08, twilight 1.22 / 1.70 vs 1.17 / 1.56, coral 2.48 / 1.08 vs
  // 2.36 / 1.02: a magenta cast); a neutral share instead moved the tints apart
  liveTint: [1.0, 1.05, 1.0],
  sheen: 0.002,                   // specular share of the sheen (IBL, rough); the photo's hair is ~0.01 linear: keep it small
  sheenRough: 0.35,
  tipFade: 0.12,                  // the last share of a strand thins (fewer of them reach the very tip)
  // (r15) side views only (x the takeover): the crown's outermost points stood out of the hair as loose wires on the sky
  // (orbit 45-315). Each point's excess over the envelope (the radius percentile `pct` about head_centre per cell of a
  // grid x grid octahedral map of the upper hemisphere, cells with >= minN points, bilinear; x smoothstep(el) of its
  // elevation, deg) is baked into kmTan.w (mm / scale) at load; the vertex shader pulls the point in to the envelope,
  // keeping the share `keep` of its excess (1 = off). sideMinPx: the narrowest ribbon there (minPx in the live views;
  // wider = fewer sub-pixel edges over the skin: the fringe tips shimmered while the camera moved)
  // (r15 review: pct 0.9 -> 0.95 and one 3x3 blur pass of the envelope: the whole dome sat ~4 px (2 mm) inside the old
  // outline with corners between cells (a faceted top at pr2); now ~3 px, round, the wires still gone)
  stray: { grid: 64, minN: 20, pct: 0.95, el: [20, 35], keep: 0, scale: 8, blur: 1 },
  sideMinPx: 1.25,
  // (r15 polish) ...but not on the crown where it faces the view (above elevation sideMinCrown.el[0..1], deg about the hybrid
  // axis' centre, and |hair normal . view| above facing[0..1]): there the fewer, wider ribbons opened the sparse whorl into a
  // dark slit (orbit 90 pr 1: luminance p5 0.0053 at v0 -> 0.0036; now 0.0052). The crown's silhouette keeps the width (its
  // shimmer unchanged: build/verify/port/r15/polish/b-shimmer2.txt); the fringe and the sides are below the elevation
  sideMinCrown: { el: [15, 25], facing: [0.3, 0.5] },
  tauGain: 0.0,                   // stage A's column coverage (march through strands_vol.bin): 0 = off (opaque strands add up)
  // (polish H2) the fringe under the view takeover (side / orbit views; never live): Cycles draws it as a dense, soft mass,
  // ours read as a see-through comb. Front strands (|azimuth| below fringeAz[0], fading out by fringeAz[1], deg about
  // HYBRID.centre) get fringeWidth x their width and the column coverage (the march through strands_vol.bin) with fringeTau,
  // both x the takeover
  fringeWidth: 2.2, fringeTau: 4.0, fringeAz: [80, 110],
  // (r15, the far cheek's dark bits) turning away opens a gap between the far cheek and the photo's lock: the front strands
  // there (W below far[0..1]) lie under the hair the photo kept and have little baked sky; on the side turned away (the
  // seam's yaw ramp: 0 at rest and in the look-around), off under the view takeover, their visibility is lifted by far[2]
  far: [0.3, 0.6, 1.0],
  // (r15 review, item 6) the near ear (the seam's yaw ramp opens its zone, hair_strands.js HYBRID.seam): the strands keep the
  // share earKeep[0] (Kyle's right; [1] his left) of the ear's protection (the shell's is gone there) in front of rest z
  // earKeep[2..3] (m; the hair behind the ear stays): on his right the strands hanging over the ear's top drew as a dark
  // bristly fringe on the ear at yaw -12..-25 where the photo's hair ends in a clean edge. (His left: the photo's hair covers
  // that ear's top, the strands there carry it: 0.) Live view only (fades out over the takeover's first 0.1)
  earKeep: [1.0, 0.0, -0.012, 0.004],
  // (r15) ...but not to the tip: the column coverage fades out over t in [fringeTip[0], 1] and the width gain over
  // [fringeTip[1], 1] (the coverage override drew every strand to its last point at full width: a blunt comb edge).
  // t is quantised (12 points: ..., 0.82, 0.91, 1): 0.9 frees the last point only (each strand ends in a wedge);
  // 0.85 also thins a third of the second-to-last (sparser). Never exactly 1 (smoothstep(1, 1, t) is undefined)
  fringeTip: [0.9, 0.6],
  hullPx: 1.6,                    // depth hull (device px, 0 = off): see the hull below
  casterStrands: 4096,            // the shadow caster draws this prefix (wider per strand: the same coverage), 12 depth passes
};

const VERT = /* glsl */ `
uniform vec3 kmLo;
uniform vec3 kmSize;
uniform mat4 kmBoneHead;
uniform mat4 kmBoneNeck;
uniform vec3 kmStrHeadC;
uniform vec2 kmRadius;
uniform float kmWidthGain;
uniform float kmMinPx;
uniform float kmViewH;
uniform float kmTipFade;
uniform vec2 kmFringeTip;         // (r15) t where the fringe's column coverage (x) and width gain (y) start to fade out to the tip
#ifdef KM_HULL
uniform float kmHullPx;
#endif
#ifdef KM_TAU
uniform highp sampler3D kmVol;     // R: extinction of the full groom (log-encoded), G: opaque (head / hood / tee)
uniform vec3 kmVolLo;
uniform vec3 kmVolSize;
uniform vec2 kmVolEnc;            // sigma0, log1p(smax / s0)
uniform float kmVolStep;
uniform float kmTauGain;
#endif
#ifdef KM_HB
${GLSL_HB_W}
${GLSL_HB_LIFT}
uniform vec2 kmHbStr;            // the strands' own levels: a point is kept where W > mix(x, y, random)
uniform vec4 kmLive;              // (r15) live view: visibility share Kyle's right / left, neutral, side ramp half width (m)
uniform vec4 kmLive2;             // (r15 review) the share below: right / left, its rest y ramp (fully below x, liveVis above y)
uniform vec2 kmStray;             // (r15) x: the share of its excess a crown point keeps, y: mm per unit of kmTan.w
uniform float kmSideMinPx;        // (r15) the narrowest ribbon under the view takeover (device px)
uniform vec4 kmSideMinCr;         // (r15 polish) the crown keeps minPx: elevation ramp (deg), facing ramp (|N.V|)
uniform vec4 kmFringe;            // width gain, tau gain, az from, az to (deg)
uniform vec3 kmFar;               // (r15) the far cheek: W from, W to, visibility lift
uniform vec3 kmHbTk;              // (r15 review) z: the cut's pace under the takeover (hair_strands.js HYBRID.viewPhoto)
uniform vec4 kmEarProt;           // (r15 review) the near ear's protection the strands keep when the seam opens it: right, left, z ramp
#endif
#ifdef KM_BREEZE
KM_BREEZE_GLSL
#endif
attribute vec4 kmTan;     // xyz tangent (model), w the point's excess over the crown's envelope (r15: x P.stray.scale mm)
attribute vec4 kmPt;      // ao(sqrt), neck share, t along strand, side
attribute vec4 kmStr;     // tone, width/255 (x 255 / 32 = real strands per strand), random (the hybrid), random (coverage)
#ifndef KM_DEPTH
varying float vAo;
varying float vTone;
varying float vNeck;
varying float vW;
varying float vKmFar;
varying vec3 vN;
varying vec3 vT;
varying vec3 vV;
varying vec2 vKmLive;     // (r15) x: the live view (1 - takeover) x mix, y: x the visibility share of this side
#endif
void main() {
  vec3 p = kmLo + position * kmSize;
  float wn = kmPt.y;
  mat4 B = kmBoneHead * (1.0 - wn) + kmBoneNeck * wn;
  vec3 pd = p;
#ifdef KM_BREEZE
  pd += kmBreeze( p );
#endif
#ifdef KM_HB
  pd += kmHbLiftV( p );     // (polish H1) near the seam: out to the shell's surface
  // (r15) side views: crown points standing out of the hair's envelope pulled in to it (they drew as loose wires on the sky).
  // A branch, not a multiply by 0: the plain form changed the live views' bits (y +-6 / +-18, compiler).
  if ( kmHyAz.w * kmHyC.w > 0.0 ) pd -= normalize( p - kmStrHeadC ) * ( kmTan.w * kmStray.y * ( 1.0 - kmStray.x ) * 0.001 * kmHyAz.w * kmHyC.w );
#endif
  vec3 pm = (B * vec4(pd, 1.0)).xyz;
  vec4 pw = modelMatrix * vec4(pm, 1.0);
  vec4 pv = viewMatrix * pw;
  vec3 tw = normalize(mat3(modelMatrix) * (mat3(B) * kmTan.xyz));
  vec3 tv = mat3(viewMatrix) * tw;
  bool ortho = projectionMatrix[3][3] > 0.5;
  vec3 side = cross(tv, ortho ? vec3(0.0, 0.0, -1.0) : normalize(pv.xyz));
  float sl = length(side);
  side = sl > 1e-4 ? side / sl : vec3(1.0, 0.0, 0.0);
  float t = kmPt.z;
  float r = mix(kmRadius.x, kmRadius.y, pow(t, 1.5));
  float wTrue = 2.0 * r * (kmStr.y * 255.0 / 32.0) * kmWidthGain;
  float fr = 0.0;
#ifdef KM_HB
  {   // (polish H2) the fringe under the takeover
    vec3 dq = p - kmHyC.xyz;
    fr = (1.0 - smoothstep(kmFringe.z, kmFringe.w, degrees(atan(abs(dq.x), dq.z)))) * min(1.0, kmHyAz.w * kmHbTk.z) * kmHyC.w;
    wTrue *= 1.0 + (kmFringe.x - 1.0) * fr * (1.0 - smoothstep(kmFringeTip.y, 1.0, t));
  }
#endif
  float pxPerM = 0.5 * kmViewH * projectionMatrix[1][1] / (ortho ? 1.0 : max(-pv.z, 1e-4));
  // this point's true width (px), thinned at the tip and by the hybrid's cut (the strand tapers into its end)
  float wPx = wTrue * pxPerM * (1.0 - smoothstep(1.0 - kmTipFade, 1.0, t) * 0.85);
  float w = 1.0;
#ifdef KM_HB
  w = kmHbW(p);
  {   // (r15 review) the opened near ear: the strands over it keep (part of) its protection; live view only
    vec3 dq = p - kmHyC.xyz;
    float sopen = (dq.x < 0.0 ? kmHySeam.x : kmHySeam.w) * kmHySeam.y;
    float k = (dq.x < 0.0 ? kmEarProt.x : kmEarProt.y) * (1.0 - smoothstep(0.0, 0.1, kmHyAz.w))
            * smoothstep(kmEarProt.z, kmEarProt.w, p.z - kmHbEarC.z);
    if (sopen * k > 0.0) {   // kmHbW's ear term mix(s, 1, open) becomes mix(s, 1, open x (1 - k)) (replaced, not multiplied)
      float se = smoothstep(0.85, 1.0, length((vec3(abs(p.x), p.yz) - kmHbEarC.xyz) / (kmHbEarR.xyz * kmHbEarC.w)));
      w *= mix(se, 1.0, sopen * (1.0 - k)) / max(mix(se, 1.0, sopen), 1e-4);
    }
  }
  if (kmHyAz.w > 0.0) w = max(w, min(1.0, kmHyAz.w * kmHbTk.z) * kmHyC.w);   // (r15 review) the cut's pace (HYBRID.viewPhoto)
  float lvl = mix(kmHbStr.x, kmHbStr.y, kmStr.z);
  wPx *= smoothstep(lvl, lvl + 0.08, w);
#endif
  float mpx = kmMinPx;
#ifdef KM_HB
  if (kmHyAz.w * kmHyC.w > 0.0) {   // (r15) side views; (r15 polish) not on the crown where it faces the view
    vec3 dq = p - kmHyC.xyz;
    float el = degrees(asin(clamp(dq.y / max(length(dq), 1e-5), -1.0, 1.0)));
    vec3 ng = normalize(mat3(modelMatrix) * (mat3(B) * (p - kmStrHeadC)));
    float cr = smoothstep(kmSideMinCr.x, kmSideMinCr.y, el) * smoothstep(kmSideMinCr.z, kmSideMinCr.w, abs(dot(ng, normalize(cameraPosition - pw.xyz))));
    mpx = mix(kmMinPx, kmSideMinPx, kmHyAz.w * kmHyC.w * (1.0 - cr));
  }
#endif
  float drawPx = max(wPx, mpx);
  // thinner than minPx: drawn minPx wide where its share wPx / minPx is above the strand's own level, else collapsed
  float on = step(0.002 + 0.996 * kmStr.w, wPx / drawPx);
#if defined( KM_TAU ) && ! defined( KM_DEPTH )
  float tauG = kmTauGain;
#ifdef KM_HB
  tauG = max(tauG, kmFringe.y * fr);
#endif
  if (tauG > 0.0) {      // (stage A) the hair behind this point along the view ray carries it
    vec3 dw = normalize(pw.xyz - cameraPosition);
    vec3 dr = normalize(transpose(mat3(modelMatrix) * mat3(B)) * dw);
    float tau = 0.0;
    for (int i = 0; i < 16; i++) {
      vec3 q = p + dr * (0.5 * kmVolStep + float(i) * kmVolStep);
      vec2 v = texture(kmVol, (q - kmVolLo) / kmVolSize).rg;
      if (v.g > 0.5) break;
      tau += kmVolEnc.x * (exp(v.r * kmVolEnc.y) - 1.0) * kmVolStep;
    }
    on = max(on, step(0.002 + 0.996 * kmStr.w, (1.0 - exp(-tau * tauG)) * (1.0 - fr * smoothstep(kmFringeTip.x, 1.0, t))) * step(1e-6, wPx));
  }
#endif
#ifdef KM_HULL
  drawPx = max(drawPx, kmHullPx);
#endif
  pv.xyz += side * (kmPt.w * 2.0 - 1.0) * 0.5 * on * drawPx / pxPerM;
#ifndef KM_DEPTH
  vec3 nm = mat3(B) * (p - kmStrHeadC);
  vec3 nw = normalize(mat3(modelMatrix) * nm);
  nw = nw - tw * dot(nw, tw);
  vN = length(nw) > 1e-3 ? normalize(nw) : normalize(mat3(modelMatrix) * nm);
  vT = tw;
  vV = cameraPosition - pw.xyz;
  vAo = kmPt.x * kmPt.x;
  vTone = kmStr.x;
  vNeck = wn;
  vW = w;
  vKmFar = 0.0;
#ifdef KM_HB
  // (r15) the side turned away: his right (x < 0) opens with the view's + yaw (kmHySeam.w), his left with - yaw
  // (w carries the takeover's floor: the front strands the takeover starts drawing have W = the takeover, below far[0..1];
  // so the lift is off as soon as the takeover starts, not faded with it)
  vKmFar = mix(kmHySeam.w, kmHySeam.x, smoothstep(-0.01, 0.01, p.x - kmHyC.x)) * (1.0 - smoothstep(kmFar.x, kmFar.y, w))
         * (1.0 - smoothstep(0.0, 0.05, kmHyAz.w)) * kmHyC.w;
#endif
#ifdef KM_HB
  vKmLive.x = (1.0 - kmHyAz.w) * kmHyC.w;
  float lsd = smoothstep(-kmLive.w, kmLive.w, p.x - kmHyC.x);
  vKmLive.y = vKmLive.x * mix(mix(kmLive2.x, kmLive2.y, lsd), mix(kmLive.x, kmLive.y, lsd), smoothstep(kmLive2.z, kmLive2.w, p.y));
#else
  vKmLive = vec2(0.0);
#endif
#endif
  gl_Position = projectionMatrix * pv;
}`;

const FRAG = /* glsl */ `
uniform samplerCube kmEnv;
uniform float kmEnvOn;
uniform float kmEnvScale;
uniform float kmPortraitNight;
uniform vec3 kmPortraitGain;
uniform vec3 kmAlbedo;
uniform float kmToneSpread;
uniform float kmAoFloor;
uniform float kmAoPow;
uniform float kmNeutral;
uniform vec4 kmLive;
uniform vec3 kmLiveTint;
uniform float kmSheen;
uniform float kmSheenRough;
uniform int kmDebug;
uniform vec3 kmFar;
varying float vKmFar;
varying float vAo;
varying float vTone;
varying float vNeck;
varying float vW;
varying vec3 vN;
varying vec3 vT;
varying vec3 vV;
varying vec2 vKmLive;
float kmLum(vec3 c) { return dot(c, vec3(0.2126, 0.7152, 0.0722)); }
vec3 kmNeutralise(vec3 c) { float l = kmLum(c); return mix(c, vec3(l), mix(kmNeutral, kmLive.z, vKmLive.x)); }
void main() {
  vec3 col;
  if (kmDebug == 1) col = vec3(1.0);
  else if (kmDebug == 2) col = vec3(vAo);
  else if (kmDebug == 3) col = vec3(vNeck, 0.2, 1.0 - vNeck);
  else if (kmDebug == 4) col = normalize(vN) * 0.5 + 0.5;
  else if (kmDebug == 5) col = vec3(vW, 0.0, 1.0 - vW) * 0.05;
  else {
    vec3 n = normalize(vN);
    vec3 V = normalize(vV);
    float vis = mix(kmAoFloor, 1.0, pow(clamp(vAo, 0.0, 1.0), kmAoPow));
    vis = mix(vis, 1.0, vKmFar * kmFar.z);     // (r15) the far cheek's gap: lit like the photo's hair beside it
    vec3 irr = kmEnvOn > 0.5 ? textureLod(kmEnv, n, KM_ENV_MAX_LOD).rgb * kmEnvScale : vec3(1.0);
    vec3 alb = kmAlbedo * (1.0 + kmToneSpread * (vTone - 0.5) * 2.0);
    col = alb * kmNeutralise(irr * kmPortraitGain) * mix(vis, 1.0, vKmLive.y);   // (r15) live view: diffuse only (the sheen keeps vis)
    col *= mix(vec3(1.0), kmLiveTint, vKmLive.x);               // (r15 review) live view: the photo hair's chroma
    // sheen: the IBL in the mirror direction about the hair normal, rough
    vec3 R = reflect(-V, n);
    float r = kmSheenRough;
    float lod = KM_ENV_MAX_LOD * r * (2.0 - r);
    vec3 spec = kmEnvOn > 0.5 ? textureLod(kmEnv, R, lod).rgb * kmEnvScale : vec3(1.0);
    // (no grazing Fresnel boost: a fibre is not a smooth surface - it lit the side hair x6)
    col += kmNeutralise(spec * kmPortraitGain) * kmSheen * sqrt(vis) * sqrt(1.0 - abs(dot(normalize(vT), V)) * 0.5);
    if (kmPortraitNight > 0.0) {
      float moon = max(0.0, dot(n, vec3(${MOON_DIRECTION.toArray().join(', ')})));
      col += alb * kmPortraitNight * vec3(0.11, 0.18, 0.28) * moon * sqrt(vis);
    }
  }
  gl_FragColor = vec4(col, 1.0);
  #include <colorspace_fragment>
}`;

// the shadow pass: depth only (packed into RGBA as three's MeshDepthMaterial does, for a colour-target atlas)
const DEPTH_FRAG = /* glsl */ `
#include <packing>
void main() { gl_FragColor = packDepthToRGBA( gl_FragCoord.z ); }`;

/** (r15) Each point's excess (mm, >= 0) over the hair's envelope (STRAND_HAIR.stray): the o.pct radius percentile about C
 *  (head_centre) per cell of an o.grid x o.grid octahedral map of the upper hemisphere (no pole: cells of similar size; cells
 *  with fewer than o.minN points left out), bilinear between cell centres, x smoothstep(o.el) of the point's elevation (deg).
 *  Points below C: 0. P(i, c): point i's coordinate c (rest model space, m). ~40 ms for the 393k points (M5 Pro, node).
 *  The envelope comes from all npts points; the excess is returned for the first nOut (the built prefix) only. */
function strayExcess(P, npts, C, o, nOut = npts) {
  const G = o.grid, bins = Array.from({ length: G * G }, () => []);
  const r = new Float32Array(npts), U = new Float32Array(npts), V = new Float32Array(npts), el = new Float32Array(npts).fill(-90);
  for (let i = 0; i < npts; i++) {
    const x = P(i, 0) - C[0], y = P(i, 1) - C[1], z = P(i, 2) - C[2];
    r[i] = Math.hypot(x, y, z);
    if (!(y > 0)) continue;
    el[i] = Math.asin(Math.min(1, y / r[i])) * 180 / Math.PI;
    const s = Math.abs(x) + y + Math.abs(z);
    U[i] = (x / s * 0.5 + 0.5) * G; V[i] = (z / s * 0.5 + 0.5) * G;
    bins[Math.min(G - 1, Math.floor(V[i])) * G + Math.min(G - 1, Math.floor(U[i]))].push(r[i]);
  }
  const env = new Float32Array(G * G);
  for (let b = 0; b < G * G; b++) {
    const a = bins[b];
    if (a.length < o.minN) continue;
    a.sort((u, v) => u - v);
    env[b] = a[Math.floor(o.pct * (a.length - 1))];
  }
  // (r15 review) o.blur passes of a 3x3 mean over the valid cells (a smoother dome: corners between cells read as facets)
  for (let pass = 0; pass < (o.blur || 0); pass++) {
    const e2 = env.slice();
    for (let j = 0; j < G; j++) for (let i = 0; i < G; i++) {
      if (!(env[j * G + i] > 0)) continue;
      let s = 0, n = 0;
      for (let b = -1; b <= 1; b++) for (let a = -1; a <= 1; a++) {
        const ii = i + a, jj = j + b;
        if (ii < 0 || jj < 0 || ii >= G || jj >= G || !(env[jj * G + ii] > 0)) continue;
        s += env[jj * G + ii]; n++;
      }
      e2[j * G + i] = s / n;
    }
    env.set(e2);
  }
  const ex = new Float32Array(nOut), [e0, e1] = o.el;
  for (let i = 0; i < nOut; i++) {
    const t = Math.min(1, Math.max(0, (el[i] - e0) / (e1 - e0))), g = t * t * (3 - 2 * t);
    if (g <= 0) continue;
    const u = U[i] - 0.5, v = V[i] - 0.5, i0 = Math.floor(u), j0 = Math.floor(v), fu = u - i0, fv = v - j0;
    let s = 0, w = 0;
    for (let a = 0; a < 2; a++) for (let b = 0; b < 2; b++) {
      const ii = i0 + a, jj = j0 + b;
      if (ii < 0 || jj < 0 || ii >= G || jj >= G || !(env[jj * G + ii] > 0)) continue;
      const wt = (a ? fu : 1 - fu) * (b ? fv : 1 - fv);
      s += wt * env[jj * G + ii]; w += wt;
    }
    if (w > 1e-3) ex[i] = Math.max(0, (r[i] - s / w) * 1000) * g;
  }
  return ex;
}

export class StrandHair {
  /** Start the download: { hdr, bin, vol } (array buffers). Call as early as possible (it needs nothing else). */
  static fetch(opts = {}) {
    const base = opts.url ? new URL(opts.url, location.href) : DATA_URL;
    const get = (name, kind) => fetch(new URL(name, base)).then((r) => { if (!r.ok) throw new Error(name + ' ' + r.status); return r[kind](); });
    return get('strands.json', 'json').then(async (hdr) => {
      // (fix pass) the volume is optional: only the side-view fringe's column march reads it (a failed download keeps the hair)
      const [bin, vol] = await Promise.all([get('strands.bin', 'arrayBuffer'), get(hdr.volume.file, 'arrayBuffer').catch(() => null)]);
      return { hdr, bin, vol };
    });
  }

  /** Build the mesh from fetched data (not added yet). opts.count: build only that prefix of the strands (a phone's draw
   *  count: memory and main-thread time; setCount can then go no higher). */
  static fromData(gltf, data, opts = {}) {
    return new StrandHair(gltf, data.hdr, data.bin, { ...opts, vol: data.vol });
  }

  /** Fetch the exported strands and build the mesh (not added yet). */
  static async load(gltf, opts = {}) {
    return StrandHair.fromData(gltf, await StrandHair.fetch(opts), opts);
  }

  constructor(gltf, hdr, bin, opts = {}) {
    this.root = gltf.scene || gltf;
    this.character = opts.character || null;
    this.hdr = hdr;
    this.P = { ...STRAND_HAIR, ...(opts.params || {}) };
    this.debug = 0;
    this.enabled = true;
    const N = hdr.strands, NP = hdr.points_per_strand, NPT = N * NP;
    // (fix pass) only the strands that will be drawn (the export order makes any prefix spatially even)
    const NB = Math.max(1, Math.min(N, Math.round(opts.count) || N)), NBT = NB * NP;
    if (bin.byteLength !== hdr.bytes) throw new Error(`strands.bin is ${bin.byteLength} B, header says ${hdr.bytes}`);
    let off = 0;
    const take = (Type, n) => { const a = new Type(bin, off, n); off += n * Type.BYTES_PER_ELEMENT; return a; };
    const pos = take(Uint16Array, NPT * 3), ao = take(Uint8Array, NPT), wn = take(Uint8Array, NPT);
    const tone = take(Uint8Array, N), width = take(Uint8Array, N);
    this.N = N; this.NP = NP; this.built = NB;
    // two vertices per point (the ribbon's sides)
    const V = NBT * 2;
    const vpos = new Uint16Array(V * 3), vtan = new Int8Array(V * 4), vpt = new Uint8Array(V * 4), vstr = new Uint8Array(V * 4);
    const lo = hdr.bbox[0], hi = hdr.bbox[1], size = [hi[0] - lo[0], hi[1] - lo[1], hi[2] - lo[2]];
    const P = (i, c) => lo[c] + (pos[i * 3 + c] / 65535) * size[c];
    let rnd = 0x9e3779b9;
    const rand = () => { rnd ^= rnd << 13; rnd ^= rnd >>> 17; rnd ^= rnd << 5; return (rnd >>> 0) / 4294967296; };
    this.lengths = new Float32Array(NB);
    // (r15) each point's excess over the crown's envelope -> kmTan.w (the envelope from all strands: the field is the same
    // whatever prefix is built; the excess for the built prefix only). Only the hybrid reads it (KM_HB): skipped without it
    const ST = this.P.stray, ex = opts.hybrid ? strayExcess(P, NPT, hdr.head_centre, ST, NBT) : null;
    for (let s = 0; s < NB; s++) {
      const r8 = Math.floor(rand() * 255), c8 = Math.floor(rand() * 255);
      let L = 0;
      for (let j = 0; j < NP; j++) {
        const i = s * NP + j;
        const a = s * NP + Math.max(j - 1, 0), b = s * NP + Math.min(j + 1, NP - 1);
        let tx = P(b, 0) - P(a, 0), ty = P(b, 1) - P(a, 1), tz = P(b, 2) - P(a, 2);
        const tl = Math.hypot(tx, ty, tz) || 1;
        tx /= tl; ty /= tl; tz /= tl;
        if (j > 0) L += Math.hypot(P(i, 0) - P(i - 1, 0), P(i, 1) - P(i - 1, 1), P(i, 2) - P(i - 1, 2));
        for (let side = 0; side < 2; side++) {
          const v = i * 2 + side;
          vpos[v * 3] = pos[i * 3]; vpos[v * 3 + 1] = pos[i * 3 + 1]; vpos[v * 3 + 2] = pos[i * 3 + 2];
          vtan[v * 4] = Math.round(tx * 127); vtan[v * 4 + 1] = Math.round(ty * 127); vtan[v * 4 + 2] = Math.round(tz * 127);
          vtan[v * 4 + 3] = ex ? Math.round(Math.min(1, ex[i] / ST.scale) * 127) : 0;
          vpt[v * 4] = ao[i]; vpt[v * 4 + 1] = wn[i]; vpt[v * 4 + 2] = Math.round((j / (NP - 1)) * 255); vpt[v * 4 + 3] = side * 255;
          vstr[v * 4] = tone[s]; vstr[v * 4 + 1] = width[s]; vstr[v * 4 + 2] = r8; vstr[v * 4 + 3] = c8;
        }
      }
      this.lengths[s] = L;
    }
    const idx = new Uint32Array(NB * (NP - 1) * 6);
    let k = 0;
    for (let s = 0; s < NB; s++) {
      for (let j = 0; j < NP - 1; j++) {
        const v0 = (s * NP + j) * 2;
        idx[k++] = v0; idx[k++] = v0 + 1; idx[k++] = v0 + 2;
        idx[k++] = v0 + 1; idx[k++] = v0 + 3; idx[k++] = v0 + 2;
      }
    }
    const g = new THREE.BufferGeometry();
    g.setAttribute('position', new THREE.BufferAttribute(vpos, 3, true));
    g.setAttribute('kmTan', new THREE.BufferAttribute(vtan, 4, true));
    g.setAttribute('kmPt', new THREE.BufferAttribute(vpt, 4, true));
    g.setAttribute('kmStr', new THREE.BufferAttribute(vstr, 4, true));
    g.setIndex(new THREE.BufferAttribute(idx, 1));
    // (fix pass) the JS copies go once they are on the GPU (nothing reads them back; the geometry is never updated)
    for (const a of [...Object.values(g.attributes), g.index]) a.onUpload(function () { this.array = null; });
    const c = new THREE.Vector3((lo[0] + hi[0]) / 2, (lo[1] + hi[1]) / 2, (lo[2] + hi[2]) / 2);
    g.boundingSphere = new THREE.Sphere(c, 0.5 * Math.hypot(...size) + 0.05);
    g.boundingBox = new THREE.Box3(new THREE.Vector3(...lo), new THREE.Vector3(...hi));
    this.geometry = g;
    this.indexPerStrand = (NP - 1) * 6;
    this.uniforms = {
      kmLo: { value: new THREE.Vector3(...lo) }, kmSize: { value: new THREE.Vector3(...size) },
      kmBoneHead: { value: new THREE.Matrix4() }, kmBoneNeck: { value: new THREE.Matrix4() },
      kmStrHeadC: { value: new THREE.Vector3(...hdr.head_centre) },
      kmRadius: { value: new THREE.Vector2(...hdr.radius_m) },
      kmWidthGain: { value: 1 }, kmMinPx: { value: this.P.minPx }, kmViewH: { value: 1000 }, kmTipFade: { value: this.P.tipFade },
      kmStray: { value: new THREE.Vector2(this.P.stray.keep, this.P.stray.scale) }, kmSideMinPx: { value: this.P.sideMinPx }, kmSideMinCr: { value: new THREE.Vector4(...this.P.sideMinCrown.el, ...this.P.sideMinCrown.facing) },
      kmEnv: { value: null }, kmEnvOn: { value: 0 }, kmEnvScale: { value: 1 },
      kmPortraitNight: opts.night || { value: 0 },
      kmPortraitGain: opts.portraitGain || { value: new THREE.Vector3(1, 1, 1) },
      kmAlbedo: { value: new THREE.Vector3(...this.P.albedo) }, kmToneSpread: { value: this.P.toneSpread },
      kmAoFloor: { value: this.P.aoFloor }, kmAoPow: { value: this.P.aoPow }, kmNeutral: { value: this.P.neutral },
      kmLive: { value: new THREE.Vector4(...this.P.liveVis, this.P.liveNeutral, 0.02) },
      kmLive2: { value: new THREE.Vector4(...this.P.liveLow.vis, ...this.P.liveLow.y) },
      kmLiveTint: { value: new THREE.Vector3(...this.P.liveTint) },
      kmSheen: { value: this.P.sheen }, kmSheenRough: { value: this.P.sheenRough }, kmDebug: { value: 0 },
      kmHbStr: { value: new THREE.Vector2(...HYBRID.strand) }, kmHullPx: { value: this.P.hullPx },
      kmFringe: { value: new THREE.Vector4(this.P.fringeWidth, this.P.fringeTau, ...this.P.fringeAz) },
      kmFringeTip: { value: new THREE.Vector2(...this.P.fringeTip) },
      kmFar: { value: new THREE.Vector3(...this.P.far) }, kmEarProt: { value: new THREE.Vector4(...this.P.earKeep) },
    };
    this._casterGain = { value: 1 };
    const V3 = hdr.volume, hasVol = !!opts.vol && opts.vol.byteLength === V3.bytes, dims = hasVol ? V3.dims : [1, 1, 1];
    if (!hasVol) { console.warn('strand hair: no strands_vol.bin (the side-view fringe is drawn without its column coverage)'); this.P.fringeTau = 0; this.P.tauGain = 0; }
    const vt = new THREE.Data3DTexture(hasVol ? new Uint8Array(opts.vol) : new Uint8Array(2), dims[0], dims[1], dims[2]);
    vt.format = THREE.RGFormat; vt.type = THREE.UnsignedByteType;
    vt.minFilter = vt.magFilter = THREE.LinearFilter; vt.unpackAlignment = 1;
    vt.wrapS = vt.wrapT = vt.wrapR = THREE.ClampToEdgeWrapping;
    vt.needsUpdate = true;
    this.volume = vt;
    Object.assign(this.uniforms, {
      kmVol: { value: vt }, kmVolLo: { value: new THREE.Vector3(...V3.lo) },
      kmVolSize: { value: new THREE.Vector3(dims[0] * V3.voxel, dims[1] * V3.voxel, dims[2] * V3.voxel) },
      kmVolEnc: { value: new THREE.Vector2(V3.sigma0, Math.log1p(V3.sigma_max / V3.sigma0)) },
      kmVolStep: { value: 0.005 }, kmTauGain: { value: this.P.tauGain },
    });
    // the hybrid's cut (hair_strands.js: the same uniform objects as the shell's) and the breeze (breeze.js)
    this.hybrid = opts.hybrid || null;
    if (this.hybrid) Object.assign(this.uniforms, this.hybrid);
    this.breeze = null;
    if (opts.breeze?.hairShader) {
      this.breeze = opts.breeze.hairShader();
      Object.assign(this.uniforms, this.breeze.uniforms);
    }
    if (this.hybrid?.kmHbEnv?.shell) {
      // (all strands: the field is the same whatever prefix is built)
      try { this.liftMap(P, NPT); } catch (err) { console.warn(`strand hair: no lift map (${err.message})`); }
    }
    this.material = this._material(0);
    this.mesh = new THREE.Mesh(g, this.material);
    this.mesh.name = 'KM_WebStrands';
    this.mesh.frustumCulled = false;
    this.mesh.onBeforeRender = (renderer, scene, camera) => this._beforeRender(renderer, camera);
    // The depth hull: the same ribbons at least hullPx wide, depth only, drawn after everything else (transparent queue,
    // last). The lens (environment.js: DoF, clarity, scene veil, subject rim) reads the MSAA target's RESOLVED depth, one
    // sample per pixel: a strand tip covering part of a pixel over the ground mostly reads as ground there, so its pixel was
    // blurred / toned as scenery (the pale streaks along the nape and tips). The hull writes the hair's depth into every
    // sample of the pixels the strands cross (the colour stays as the MSAA resolve made it). Not a shadow caster (the shadow
    // pass hides meshes it does not know). Off: P.hullPx = 0 before install, or S.hull.visible = false.
    this.hullMaterial = new THREE.ShaderMaterial({
      name: 'Strand hair depth hull', uniforms: this.uniforms, vertexShader: this._vert(), fragmentShader: DEPTH_FRAG,
      defines: this._defines({ KM_DEPTH: '', KM_HULL: '' }), side: THREE.DoubleSide,
    });
    this.hullMaterial.transparent = true; this.hullMaterial.colorWrite = false;
    this.hullMaterial.depthWrite = true; this.hullMaterial.depthTest = true;
    this.hull = new THREE.Mesh(g, this.hullMaterial);
    this.hull.name = 'KM_WebStrandsHull';
    this.hull.frustumCulled = false;
    this.hull.renderOrder = 1e9;
    this.count = NB;
    if (NB < N) this.uniforms.kmWidthGain.value = N / NB;
    this._vp = new THREE.Vector4();
  }

  /** (polish H1) The lift field near the seam (hair_strands.js GLSL_HB_LIFT, HYBRID.lift): per (azimuth, elevation) bin of the
   *  shell's envelope (hair_strands.js _envelope: the shell the hybrid keeps), shell radius - margin - the strands' outer
   *  radius there (their L.pct percentile), >= 0; spread past the shell's edge by a normalised convolution (azimuth wraps).
   *  Every strand point in a bin moves out by the same amount: the hair keeps its layers (and its baked visibility). */
  liftMap(P, npts) {
    const hb = this.hybrid, E = hb.kmHbEnv.shell, { NA, NE, R } = E, c = E.centre, L = HYBRID.lift;
    const bins = Array.from({ length: NA * NE }, () => []);
    for (let i = 0; i < npts; i++) {
      const x = P(i, 0) - c[0], y = P(i, 1) - c[1], z = P(i, 2) - c[2], r = Math.hypot(x, y, z);
      const az = Math.atan2(x, z) * 180 / Math.PI, el = Math.asin(Math.max(-1, Math.min(1, y / r))) * 180 / Math.PI;
      const ia = Math.min(NA - 1, Math.floor((az + 180) / 5)), ie = Math.floor((el + 60) / 5);
      if (ie >= 0 && ie < NE) bins[ie * NA + ia].push(r);
    }
    let num = new Float32Array(NA * NE), den = new Float32Array(NA * NE);
    for (let i = 0; i < NA * NE; i++) {
      if (!(R[i] > 0)) continue;
      const b = bins[i];
      let lift = 0;
      if (b.length >= 8) { b.sort((u, v) => u - v); lift = Math.max(0, R[i] - L.margin - b[Math.floor(L.pct * (b.length - 1))]); }
      num[i] = Math.min(lift, L.max); den[i] = 1;
    }
    const own = Float32Array.from(num), has = Float32Array.from(den);
    for (let it = 0; it < L.passes; it++) {
      for (const [dx, dy] of [[1, 0], [0, 1]]) {
        const n2 = new Float32Array(NA * NE), d2 = new Float32Array(NA * NE);
        for (let y = 0; y < NE; y++) for (let x = 0; x < NA; x++) {
          let sn = 0, sd = 0;
          for (const [o, w] of [[-1, 0.25], [0, 0.5], [1, 0.25]]) {
            const xx = (x + dx * o + NA) % NA, yy = y + dy * o;
            if (yy < 0 || yy >= NE) continue;
            sn += w * num[yy * NA + xx]; sd += w * den[yy * NA + xx];
          }
          n2[y * NA + x] = sn; d2[y * NA + x] = sd;
        }
        num = n2; den = d2;
      }
    }
    // never more than a bin's own lift (the spread mixes in larger neighbours: strands would stand out of the kept shell)
    for (let i = 0; i < NA * NE; i++) if (has[i] && den[i] > 0 && num[i] / den[i] > own[i]) num[i] = own[i] * den[i];
    const data = new Uint16Array(NA * NE * 2);
    for (let i = 0; i < NA * NE; i++) { data[i * 2] = THREE.DataUtils.toHalfFloat(num[i]); data[i * 2 + 1] = THREE.DataUtils.toHalfFloat(den[i]); }
    const tex = new THREE.DataTexture(data, NA, NE, THREE.RGFormat, THREE.HalfFloatType);
    tex.wrapS = THREE.RepeatWrapping; tex.wrapT = THREE.ClampToEdgeWrapping;
    tex.minFilter = tex.magFilter = THREE.LinearFilter;
    tex.needsUpdate = true;
    hb.kmHbEnv.value?.dispose?.();
    hb.kmHbEnv.value = tex;
    hb.kmHbLiftOn.value = L.on;
    this.lift = { NA, NE, num, den };
  }

  _defines(extra = {}) {
    const d = { ...extra };
    if (this.hybrid) d.KM_HB = '';
    if (this.breeze) d.KM_BREEZE = '';
    if (this.P.tauGain > 0 || (this.hybrid && this.P.fringeTau > 0)) d.KM_TAU = '';
    return d;
  }

  _vert() { return this.breeze ? VERT.replace('KM_BREEZE_GLSL', this.breeze.glsl) : VERT.replace('KM_BREEZE_GLSL', ''); }

  _material(maxLod) {
    const m = new THREE.ShaderMaterial({
      name: 'Strand hair', uniforms: this.uniforms, vertexShader: this._vert(), fragmentShader: FRAG,
      defines: this._defines({ KM_ENV_MAX_LOD: maxLod.toFixed(1) }), side: THREE.DoubleSide,
    });
    m.transparent = false;
    m.depthWrite = true;
    this._maxLod = maxLod;
    return m;
  }

  /** The shadow pass's material (kyle_shadows.js addCaster): the same ribbons (the same uniforms: pose, breeze, the hybrid's
   *  cut), expanded toward whatever camera draws them (perspective or orthographic), at least minPx wide in that target.
   *  Drawn on S.caster (the first casterStrands strands, each standing for N / casterStrands: kmWidthGain of its own). */
  makeDepthMaterial() {
    const m = new THREE.ShaderMaterial({
      name: 'Strand hair depth', uniforms: { ...this.uniforms, kmWidthGain: this._casterGain }, vertexShader: this._vert(),
      fragmentShader: DEPTH_FRAG, defines: this._defines({ KM_DEPTH: '' }), side: THREE.DoubleSide,
    });
    return m;
  }

  /** The shadow caster object (kyle_shadows.js addCaster(S.caster, { makeDepthMaterial })): a prefix of the strands (the same
   *  GPU buffers, its own draw range) under the root. Its own material is invisible (three skips it in every other pass, no
   *  cost); the shadow pass swaps in the depth material. Measured (M5 Pro, headless, head moving, the atlases redrawn
   *  every frame): with the 4096 prefix the strands cost the same with shadows on as off (within ~0.1 ms). */
  get caster() {
    if (this._caster) return this._caster;
    const g = new THREE.BufferGeometry();
    for (const [k, a] of Object.entries(this.geometry.attributes)) g.setAttribute(k, a);
    g.setIndex(this.geometry.index);
    g.boundingSphere = this.geometry.boundingSphere; g.boundingBox = this.geometry.boundingBox;
    const c = new THREE.Mesh(g, new THREE.MeshBasicMaterial({ visible: false }));
    c.name = 'KM_WebStrandsCaster';
    c.frustumCulled = false;
    c.onBeforeRender = (renderer, scene, camera) => this._beforeRender(renderer, camera);
    this._caster = c;
    this._casterRange();
    if (this.installed) this.mesh.parent.add(c);
    return c;
  }

  _casterRange() {
    const n = Math.max(1, Math.min(this.count, this.P.casterStrands | 0 || this.count));
    this._caster?.geometry.setDrawRange(0, n * this.indexPerStrand);
    this._casterGain.value = this.N / n;
  }

  /** The bones' rest pose (model space), captured with the character's rest transforms applied for a moment. */
  _captureRest() {
    const bones = this.character?.bones || {};
    const find = (n) => bones[n] || this.root.getObjectByName(n);
    this.bHead = find('head'); this.bNeck = find('neck');
    if (!this.bHead || !this.bNeck) throw new Error('strand hair: head / neck bone missing');
    const saved = [];
    if (this.character?.rest) {
      for (const [o, r] of this.character.rest) {
        saved.push([o, o.quaternion.clone(), o.position.clone(), o.scale.clone()]);
        o.quaternion.copy(r.q); o.position.copy(r.p); o.scale.copy(r.s);
      }
    }
    this.root.updateMatrixWorld(true);
    const rootInv = this.root.matrixWorld.clone().invert();
    this.restInvHead = rootInv.clone().multiply(this.bHead.matrixWorld).invert();
    this.restInvNeck = rootInv.clone().multiply(this.bNeck.matrixWorld).invert();
    this.restModel = {
      head: new THREE.Vector3().setFromMatrixPosition(rootInv.clone().multiply(this.bHead.matrixWorld)),
      neck: new THREE.Vector3().setFromMatrixPosition(rootInv.clone().multiply(this.bNeck.matrixWorld)),
    };
    for (const [o, q, p, s] of saved) { o.quaternion.copy(q); o.position.copy(p); o.scale.copy(s); }
    this.root.updateMatrixWorld(true);
  }

  /** Model-space positions of named bones (rest), to check the export frame against header.bones_rest. */
  checkFrame() {
    const out = {};
    const rootInv = this.root.matrixWorld.clone().invert();
    for (const [name, ref] of Object.entries(this.hdr.bones_rest || {})) {
      const o = this.character?.bones?.[{ 'eye.L': 'eyeL', 'eye.R': 'eyeR' }[name] || name] || this.root.getObjectByName(name)
        || this.root.getObjectByName(THREE.PropertyBinding.sanitizeNodeName(name));
      if (!o) { out[name] = 'missing'; continue; }
      const p = new THREE.Vector3().setFromMatrixPosition(rootInv.clone().multiply(o.matrixWorld));
      out[name] = { glb: p.toArray().map((v) => +v.toFixed(5)), export: ref, mm: +(p.distanceTo(new THREE.Vector3(...ref)) * 1000).toFixed(2) };
    }
    return out;
  }

  /** Under the character's root (model space). */
  install(parent = this.root) {
    if (this.installed) return this;
    this._captureRest();
    // the light's mip count is known now (compile once, not again at the first frame)
    const env = this._env()?.envMap, lod = env?.mipmaps?.length ? env.mipmaps.length - 1 : 0;
    if (lod !== this._maxLod) { this.material.defines.KM_ENV_MAX_LOD = lod.toFixed(1); this._maxLod = lod; this.material.needsUpdate = true; }
    parent.add(this.mesh);
    parent.add(this.hull);
    if (this._caster) parent.add(this._caster);
    this.mesh.updateMatrixWorld(true);
    this.hull.updateMatrixWorld(true);
    this.installed = true;
    return this;
  }

  setCount(n) {
    this.count = Math.max(1, Math.min(this.built, Math.round(n)));
    this.geometry.setDrawRange(0, this.count * this.indexPerStrand);
    this.uniforms.kmWidthGain.value = this.N / this.count;
    this._casterRange();
    return this;
  }

  /** Kyle's light: the envMap (and its intensity) of one of his own materials (the sky tint swaps them). */
  _env() {
    if (!this._envSrc || !this._envSrc.envMap) {
      let found = null;
      this.root.traverse((o) => {
        if (found || !o.isMesh || o === this.mesh) return;
        for (const m of Array.isArray(o.material) ? o.material : [o.material]) if (!found && m?.envMap) { found = m; }
      });
      this._envSrc = found;
    }
    return this._envSrc;
  }

  _beforeRender(renderer, camera) {
    const u = this.uniforms;
    // bones: model-space delta from the rest pose (matrices are fresh: the renderer updated them before drawing)
    const rootInv = this._m0 ||= new THREE.Matrix4();
    rootInv.copy(this.root.matrixWorld).invert();
    u.kmBoneHead.value.multiplyMatrices(rootInv, this.bHead.matrixWorld).multiply(this.restInvHead);
    u.kmBoneNeck.value.multiplyMatrices(rootInv, this.bNeck.matrixWorld).multiply(this.restInvNeck);
    renderer.getCurrentViewport(this._vp);
    u.kmViewH.value = this._vp.w;
    u.kmDebug.value = this.debug | 0;
    const src = this._env(), env = src?.envMap || null;
    u.kmEnv.value = env;
    u.kmEnvOn.value = env ? 1 : 0;
    u.kmEnvScale.value = src ? src.envMapIntensity ?? 1 : 1;
    const lod = env?.mipmaps?.length ? env.mipmaps.length - 1 : 0;
    if (lod !== this._maxLod) {                           // first frame with the light (or a map of another size)
      this.material.defines.KM_ENV_MAX_LOD = lod.toFixed(1);
      this._maxLod = lod;
      this.material.needsUpdate = true;
    }
    const P = this.P;
    u.kmMinPx.value = P.minPx; u.kmTipFade.value = P.tipFade; u.kmHullPx.value = P.hullPx;
    u.kmStray.value.x = P.stray.keep;     // (r15; the excess in kmTan.w is baked at load: grid / pct / el / scale need a reload)
    u.kmSideMinPx.value = P.sideMinPx; u.kmSideMinCr.value.set(...P.sideMinCrown.el, ...P.sideMinCrown.facing);
    // (the hull's visibility is set by the enabled setter only: this also runs as the shadow caster's onBeforeRender, inside
    // the shadow pass, which hides the meshes it does not know, the hull among them, for all of its tiles)
    u.kmAlbedo.value.set(...P.albedo); u.kmToneSpread.value = P.toneSpread;
    u.kmAoFloor.value = P.aoFloor; u.kmAoPow.value = P.aoPow; u.kmNeutral.value = P.neutral;
    u.kmLive.value.set(P.liveVis[0], P.liveVis[1], P.liveNeutral, 0.02);
    u.kmLive2.value.set(P.liveLow.vis[0], P.liveLow.vis[1], P.liveLow.y[0], P.liveLow.y[1]);
    u.kmLiveTint.value.set(...P.liveTint);
    u.kmSheen.value = P.sheen; u.kmSheenRough.value = P.sheenRough; u.kmTauGain.value = P.tauGain;
    u.kmFringe.value.set(P.fringeWidth, P.fringeTau, P.fringeAz[0], P.fringeAz[1]);
    u.kmFar.value.set(P.far[0], P.far[1], P.far[2]); u.kmEarProt.value.set(...P.earKeep);
    u.kmFringeTip.value.set(P.fringeTip[0], P.fringeTip[1]);
  }

  get enabled() { return this._enabled; }
  set enabled(v) {
    this._enabled = !!v;
    if (this.mesh) this.mesh.visible = this._enabled;
    if (this.hull) this.hull.visible = this._enabled && this.P.hullPx > 0;
  }

  dispose() {
    this.mesh?.parent?.remove(this.mesh);
    this.hull?.parent?.remove(this.hull);
    this._caster?.parent?.remove(this._caster);
    this.hullMaterial?.dispose();
    this.geometry?.dispose();
    this.volume?.dispose();
    this.material?.dispose();
    this.installed = false;
  }
}
