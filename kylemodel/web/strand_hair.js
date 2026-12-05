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
// envMap and envMapIntensity of his materials, read every frame: the sky-tint light swaps them), plus a weak sheen.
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
import { GLSL_HB_W, HYBRID } from './hair_strands.js';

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
  sheen: 0.002,                   // specular share of the sheen (IBL, rough); the photo's hair is ~0.01 linear: keep it small
  sheenRough: 0.35,
  tipFade: 0.12,                  // the last share of a strand thins (fewer of them reach the very tip)
  tauGain: 0.0,                   // stage A's column coverage (march through strands_vol.bin): 0 = off (opaque strands add up)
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
uniform vec2 kmHbStr;             // the strands' own levels: a point is kept where W > mix(x, y, random)
#endif
#ifdef KM_BREEZE
KM_BREEZE_GLSL
#endif
attribute vec4 kmTan;     // xyz tangent (model), w unused
attribute vec4 kmPt;      // ao(sqrt), neck share, t along strand, side
attribute vec4 kmStr;     // tone, width/255 (x 255 / 32 = real strands per strand), random (the hybrid), random (coverage)
#ifndef KM_DEPTH
varying float vAo;
varying float vTone;
varying float vNeck;
varying float vW;
varying vec3 vN;
varying vec3 vT;
varying vec3 vV;
#endif
void main() {
  vec3 p = kmLo + position * kmSize;
  float wn = kmPt.y;
  mat4 B = kmBoneHead * (1.0 - wn) + kmBoneNeck * wn;
  vec3 pd = p;
#ifdef KM_BREEZE
  pd += kmBreeze( p );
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
  float pxPerM = 0.5 * kmViewH * projectionMatrix[1][1] / (ortho ? 1.0 : max(-pv.z, 1e-4));
  // this point's true width (px), thinned at the tip and by the hybrid's cut (the strand tapers into its end)
  float wPx = wTrue * pxPerM * (1.0 - smoothstep(1.0 - kmTipFade, 1.0, t) * 0.85);
  float w = 1.0;
#ifdef KM_HB
  w = kmHbW(p);
  float lvl = mix(kmHbStr.x, kmHbStr.y, kmStr.z);
  wPx *= smoothstep(lvl, lvl + 0.08, w);
#endif
  float drawPx = max(wPx, kmMinPx);
  // thinner than minPx: drawn minPx wide where its share wPx / minPx is above the strand's own level, else collapsed
  float on = step(0.002 + 0.996 * kmStr.w, wPx / drawPx);
#if defined( KM_TAU ) && ! defined( KM_DEPTH )
  if (kmTauGain > 0.0) {      // (stage A) the hair behind this point along the view ray carries it
    vec3 dw = normalize(pw.xyz - cameraPosition);
    vec3 dr = normalize(transpose(mat3(modelMatrix) * mat3(B)) * dw);
    float tau = 0.0;
    for (int i = 0; i < 16; i++) {
      vec3 q = p + dr * (0.5 * kmVolStep + float(i) * kmVolStep);
      vec2 v = texture(kmVol, (q - kmVolLo) / kmVolSize).rg;
      if (v.g > 0.5) break;
      tau += kmVolEnc.x * (exp(v.r * kmVolEnc.y) - 1.0) * kmVolStep;
    }
    on = max(on, step(0.002 + 0.996 * kmStr.w, 1.0 - exp(-tau * kmTauGain)) * step(1e-6, wPx));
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
#endif
  gl_Position = projectionMatrix * pv;
}`;

const FRAG = /* glsl */ `
uniform samplerCube kmEnv;
uniform float kmEnvOn;
uniform float kmEnvScale;
uniform vec3 kmAlbedo;
uniform float kmToneSpread;
uniform float kmAoFloor;
uniform float kmAoPow;
uniform float kmNeutral;
uniform float kmSheen;
uniform float kmSheenRough;
uniform int kmDebug;
varying float vAo;
varying float vTone;
varying float vNeck;
varying float vW;
varying vec3 vN;
varying vec3 vT;
varying vec3 vV;
float kmLum(vec3 c) { return dot(c, vec3(0.2126, 0.7152, 0.0722)); }
vec3 kmNeutralise(vec3 c) { float l = kmLum(c); return mix(c, vec3(l), kmNeutral); }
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
    vec3 irr = kmEnvOn > 0.5 ? textureLod(kmEnv, n, KM_ENV_MAX_LOD).rgb * kmEnvScale : vec3(1.0);
    vec3 alb = kmAlbedo * (1.0 + kmToneSpread * (vTone - 0.5) * 2.0);
    col = alb * kmNeutralise(irr) * vis;
    // sheen: the IBL in the mirror direction about the hair normal, rough
    vec3 R = reflect(-V, n);
    float r = kmSheenRough;
    float lod = KM_ENV_MAX_LOD * r * (2.0 - r);
    vec3 spec = kmEnvOn > 0.5 ? textureLod(kmEnv, R, lod).rgb * kmEnvScale : vec3(1.0);
    // (no grazing Fresnel boost: a fibre is not a smooth surface - it lit the side hair x6)
    col += kmNeutralise(spec) * kmSheen * sqrt(vis) * sqrt(1.0 - abs(dot(normalize(vT), V)) * 0.5);
  }
  gl_FragColor = vec4(col, 1.0);
  #include <colorspace_fragment>
}`;

// the shadow pass: depth only (packed into RGBA as three's MeshDepthMaterial does, for a colour-target atlas)
const DEPTH_FRAG = /* glsl */ `
#include <packing>
void main() { gl_FragColor = packDepthToRGBA( gl_FragCoord.z ); }`;

export class StrandHair {
  /** Start the download: { hdr, bin, vol } (array buffers). Call as early as possible (it needs nothing else). */
  static fetch(opts = {}) {
    const base = opts.url ? new URL(opts.url, location.href) : DATA_URL;
    const get = (name, kind) => fetch(new URL(name, base)).then((r) => { if (!r.ok) throw new Error(name + ' ' + r.status); return r[kind](); });
    return get('strands.json', 'json').then(async (hdr) => {
      const [bin, vol] = await Promise.all([get('strands.bin', 'arrayBuffer'), get(hdr.volume.file, 'arrayBuffer')]);
      return { hdr, bin, vol };
    });
  }

  /** Build the mesh from fetched data (not added yet). */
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
    if (bin.byteLength !== hdr.bytes) throw new Error(`strands.bin is ${bin.byteLength} B, header says ${hdr.bytes}`);
    let off = 0;
    const take = (Type, n) => { const a = new Type(bin, off, n); off += n * Type.BYTES_PER_ELEMENT; return a; };
    const pos = take(Uint16Array, NPT * 3), ao = take(Uint8Array, NPT), wn = take(Uint8Array, NPT);
    const tone = take(Uint8Array, N), width = take(Uint8Array, N);
    this.N = N; this.NP = NP;
    // two vertices per point (the ribbon's sides)
    const V = NPT * 2;
    const vpos = new Uint16Array(V * 3), vtan = new Int8Array(V * 4), vpt = new Uint8Array(V * 4), vstr = new Uint8Array(V * 4);
    const lo = hdr.bbox[0], hi = hdr.bbox[1], size = [hi[0] - lo[0], hi[1] - lo[1], hi[2] - lo[2]];
    const P = (i, c) => lo[c] + (pos[i * 3 + c] / 65535) * size[c];
    let rnd = 0x9e3779b9;
    const rand = () => { rnd ^= rnd << 13; rnd ^= rnd >>> 17; rnd ^= rnd << 5; return (rnd >>> 0) / 4294967296; };
    this.lengths = new Float32Array(N);
    for (let s = 0; s < N; s++) {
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
          vpt[v * 4] = ao[i]; vpt[v * 4 + 1] = wn[i]; vpt[v * 4 + 2] = Math.round((j / (NP - 1)) * 255); vpt[v * 4 + 3] = side * 255;
          vstr[v * 4] = tone[s]; vstr[v * 4 + 1] = width[s]; vstr[v * 4 + 2] = r8; vstr[v * 4 + 3] = c8;
        }
      }
      this.lengths[s] = L;
    }
    const idx = new Uint32Array(N * (NP - 1) * 6);
    let k = 0;
    for (let s = 0; s < N; s++) {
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
      kmEnv: { value: null }, kmEnvOn: { value: 0 }, kmEnvScale: { value: 1 },
      kmAlbedo: { value: new THREE.Vector3(...this.P.albedo) }, kmToneSpread: { value: this.P.toneSpread },
      kmAoFloor: { value: this.P.aoFloor }, kmAoPow: { value: this.P.aoPow }, kmNeutral: { value: this.P.neutral },
      kmSheen: { value: this.P.sheen }, kmSheenRough: { value: this.P.sheenRough }, kmDebug: { value: 0 },
      kmHbStr: { value: new THREE.Vector2(...HYBRID.strand) }, kmHullPx: { value: this.P.hullPx },
    };
    this._casterGain = { value: 1 };
    const V3 = hdr.volume, dims = V3.dims;
    if (!opts.vol || opts.vol.byteLength !== V3.bytes) throw new Error('strands_vol.bin size');
    const vt = new THREE.Data3DTexture(new Uint8Array(opts.vol), dims[0], dims[1], dims[2]);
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
    this.count = N;
    this._vp = new THREE.Vector4();
  }

  _defines(extra = {}) {
    const d = { ...extra };
    if (this.hybrid) d.KM_HB = '';
    if (this.breeze) d.KM_BREEZE = '';
    if (this.P.tauGain > 0) d.KM_TAU = '';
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
    this.count = Math.max(1, Math.min(this.N, Math.round(n)));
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
    // (the hull's visibility is set by the enabled setter only: this also runs as the shadow caster's onBeforeRender, inside
    // the shadow pass, which hides the meshes it does not know, the hull among them, for all of its tiles)
    u.kmAlbedo.value.set(...P.albedo); u.kmToneSpread.value = P.toneSpread;
    u.kmAoFloor.value = P.aoFloor; u.kmAoPow.value = P.aoPow; u.kmNeutral.value = P.neutral;
    u.kmSheen.value = P.sheen; u.kmSheenRough.value = P.sheenRough; u.kmTauGain.value = P.tauGain;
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
