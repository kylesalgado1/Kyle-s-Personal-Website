// Breeze (round 11, 2026-12-02: "light wind to make my hair blow lightly and also the strings on my sweater").
//
// A light, gusty breeze moves Kyle's hair and the hoodie's drawstrings. It is a vertex-shader displacement on the
// character's own materials (nothing in the GLB changes), a pure function of each vertex's REST position and of
// absolute time, so
//   * the hair's three layers (KM_HairShell, the cards KM_Hair, the dark volume KM_HairCap) move as one: coincident
//     points get the same displacement and the layers never separate;
//   * the drawstrings (KM_Cords) and the aglets on their ends (KM_Metal) move as one, and the eyelets (also KM_Metal,
//     at the cords' tops) stay where they are;
//   * it is frame-rate independent (the gust and flutter signals are smooth noise / sines of time; the cords' swing is
//     a sub-stepped follower);
//   * it is applied before skinning, so it rides on the head and chest bones (the head's turns carry the hair).
//
// Hair: displacement = w(p) x (lean + flutter). w grows downward from the hairline (roots and the top of the head still,
// the fringe's tips, the side and back ends free), and less near the ears (the ear patches and the sheet behind
// Kyle's right ear sit close to the skin), on the side curtains framing the face (faceKeep) and on the ends resting on
// the hood (hoodKeep). lean = the wind vector x gust strength through an underdamped follower (a
// gust bends the hair over, it springs back a little); flutter = three travelling waves over the rest position (locks
// a few cm apart move differently). Along a head-sized ellipsoid's normal the hair moves in only as far as it lies
// outside the ellipsoid (inMargin, inMax: the scalp layer never goes in) and out by outKeep of the push.
// Drawstrings: a pendulum per cord from its eyelet (sideways swing, a lagging lower half, and a small lift off the
// chest that never pushes into the fleece).
//
//   const breeze = new Breeze(gltf, { strength });    // right after new KyleCharacter (the bones must be at rest)
//   breeze.install();                                  // patches the materials (before their first compile ideally)
//   // each frame: breeze.update(dt);   breeze.freeze() / unfreeze(); breeze.strength = 0..3
//
// main.js: ?breeze=<gain> (default 1, 0..3), ?nobreeze; not under ?capture (the calibration stills stay bit for bit:
// checked, a ?capture with this code matches the one before it byte for byte). On screen at the photo framing (1448 px):
// the visible hair moves 1.0 px median / 3.2 px p90 in a median gust, 1.7 / 4.7 px in a full one (sides up to ~6-8 px);
// cords 2.7 mm median, ~9 mm max at the aglet (build/verify/r11/tools/breeze_check.mjs stats(), flow.py).
// Tune the look in BREEZE below.
// (2026-12-04, web port) The strand hair (strand_hair.js) takes the same displacement: Breeze.hairShader() gives the GLSL
// (kmBreeze(rest position) -> model-space metres) and this breeze's live uniforms, so a strand point and the shell over it
// move as one.
import * as THREE from 'three';
import { Follower } from './character.js';

export const BREEZE = {
  // the wind: toward +X (Kyle's left = screen right) wandering +-azWander rad around it, a little upward
  az: 0.0, azWander: 0.35, azPeriod: 13, up: 0.15, depth: 0.55,
  // gusts: slow swell (period s) and quicker puffs, mapped to 0..1 (a lull never stops it completely)
  gustPeriod: 7.0, puffPeriod: 2.3, gustBias: 0.0, puffGain: 0.25, floor: 0.12,
  // hair (metres at full weight): lean in a full gust, flutter amplitude (grows with the gust), its speed
  hair: {
    lean: 0.0050, flutter: 0.0012, flutterSpeed: 1.0,
    follow: { w: 3.6, zeta: 0.45 },          // the lean's spring (rad/s, damping)
    // the weight grows downward from rootY (the hairline and the parting stay still) to 1 at tipY (model space, m): the
    // fringe's tips, the side curtains' and the back's ends swing, the top of the head does not (weighted by the
    // distance from the crown instead, the fringe's roots at the front hairline slid and bared skin at the parting)
    rootY: 1.765, tipY: 1.630, freePow: 1.2,
    ears: [[0.088, 1.630, -0.004], [-0.080, 1.630, -0.004]], earRadius: 0.030, earKeep: 0.35,
    head: { centre: [0.006, 1.668, -0.004], radii: [0.088, 0.105, 0.108] },   // the "into the head" ellipsoid
    // the share of the motion OFF the head (along that ellipsoid's normal) that is kept, and how far hair lying outside
    // the ellipsoid may move IN (its gap to it less inMargin, at most inMax, m): the silhouette moves both ways (cut to
    // 0.25 out and 0 in, the hair moved < 1 px at the photo framing in a median gust), the scalp layer never goes in
    outKeep: 0.7, inMargin: 0.002, inMax: 0.003,
    // the side curtains framing the face (in front of the ears: z from faceZ; beside the eyes: |x| from faceX; below the
    // brows: y below faceY) keep this share of the motion: moved off the temples they bared the head's painted hairline
    // under them, a thin light seam beside the curtain's edge
    faceZ: [0.010, 0.035], faceX: [0.040, 0.060], faceY: [1.700, 1.730], faceKeep: 0.25,
    // the ends resting on the hood (below hoodY[1], fading to hoodKeep at hoodY[0]; the hood's rim under the ears is at
    // ~1.535-1.545) keep less of the motion: moved over it, the hem showed its dark notches at the hood junction
    hoodY: [1.540, 1.580], hoodKeep: 0.3,
  },
  // drawstrings: lateral tip swing (m) per unit of drive, the swing's spring, the lagging lower half, lift off the chest
  cord: { swing: 0.0042, follow: { tau1: 0.04, w: 6.5, zeta: 0.22 }, lag: { tau1: 0.12, w: 4.2, zeta: 0.35 }, lagShare: 0.35,
    lift: 0.0016, puff: 0.45, puffPeriod: 1.1, shape: 1.5 },
};

const HAIR_MESHES = ['KM_HairShell', 'KM_Hair', 'KM_HairCap'];
const CORD_MESHES = ['KM_Cords', 'KM_Metal'];

// smooth value noise of time (C2, unit-ish rms), like character.js's: lattice knots hashed from (index, key)
function hashKnot(i, key) {
  let h = Math.imul(i | 0, 0x27d4eb2d) ^ Math.imul(key | 0, 0x165667b1);
  h = Math.imul(h ^ (h >>> 15), 0x85ebca6b); h = Math.imul(h ^ (h >>> 13), 0xc2b2ae35); h ^= h >>> 16;
  return ((h >>> 0) / 4294967296 * 2 - 1) * Math.sqrt(3);
}
const smoother = (s) => s * s * s * (s * (s * 6 - 15) + 10);
function valueNoise(t, key) {
  const i = Math.floor(t), f = t - i;
  const a = hashKnot(i, key), b = hashKnot(i + 1, key);
  return a + (b - a) * smoother(f);
}
function noise(t, period, key) {
  return (valueNoise(t / period, key) + 0.5 * valueNoise(t / (period / 2.3) + 7.3, key + 99)) * 0.75;
}

const GLSL_COMMON = /* glsl */`
uniform vec4 kmDeq;        // rest position (m, model space) = kmDeq.w * position + kmDeq.xyz (the GLB's quantization)
uniform float kmBreezeOn;  // 0: no displacement at all
`;
const GLSL_HAIR = GLSL_COMMON + /* glsl */`
uniform vec4 kmLean;       // xyz: lean (m) at full weight; w: flutter amplitude (m)
uniform vec4 kmFlut;       // x: flutter phase clock (rad), y: wind direction x, z: wind direction z
uniform vec3 kmFree;       // tip y, root y (m, model space), power
uniform vec4 kmEarL; uniform vec4 kmEarR;   // xyz: ear centre, w: radius
uniform float kmEarKeep;
uniform vec3 kmHeadC; uniform vec3 kmHeadR;
uniform vec3 kmOut;        // x: share of the outward motion kept, y: inward margin (m), z: most inward (m)
uniform vec4 kmFace;       // z from, z to, |x| from, |x| to (m, model space)
uniform vec3 kmFaceY;      // y from, y to, the share of the motion kept
uniform vec3 kmHood;       // y (fully kept below), y (free above), the share kept at the hood
vec3 kmBreeze( vec3 p ) {
  float w = pow( 1.0 - smoothstep( kmFree.x, kmFree.y, p.y ), kmFree.z );
  float e = max( exp( -dot( p - kmEarL.xyz, p - kmEarL.xyz ) / ( kmEarL.w * kmEarL.w ) ),
                 exp( -dot( p - kmEarR.xyz, p - kmEarR.xyz ) / ( kmEarR.w * kmEarR.w ) ) );
  w *= 1.0 - ( 1.0 - kmEarKeep ) * e;
  float fc = smoothstep( kmFace.x, kmFace.y, p.z ) * smoothstep( kmFace.z, kmFace.w, abs( p.x - kmHeadC.x ) )
           * ( 1.0 - smoothstep( kmFaceY.x, kmFaceY.y, p.y ) );
  w *= 1.0 - ( 1.0 - kmFaceY.z ) * fc;
  w *= mix( kmHood.z, 1.0, smoothstep( kmHood.x, kmHood.y, p.y ) );
  float t = kmFlut.x;
  // travelling waves along the wind (and across it): neighbouring locks a few cm apart move out of step
  vec2 wd = vec2( kmFlut.y, kmFlut.z );
  float along = dot( p.xz, wd );
  vec3 f = vec3(
    0.60 * sin( 70.0 * along + 23.0 * p.y - 1.00 * t + 0.4 ) + 0.30 * sin( 41.0 * p.z - 57.0 * p.y - 1.63 * t + 2.1 ),
    0.45 * sin( 52.0 * along - 31.0 * p.x + 37.0 * p.y - 1.31 * t + 1.7 ),
    0.40 * sin( -45.0 * p.x + 39.0 * p.y + 61.0 * along - 1.47 * t + 2.9 ) );
  vec3 d = w * ( kmLean.xyz + kmLean.w * f );
  // never into the head: inward (along the head ellipsoid's normal) only as far as the hair lies outside it (less a
  // margin, capped); outward scaled by kmOut.x
  vec3 q = ( p - kmHeadC ) / kmHeadR;
  vec3 n = normalize( q / kmHeadR );
  float allow = clamp( ( length( q ) - 1.0 ) * 0.1 - kmOut.y, 0.0, kmOut.z );
  float dn = dot( d, n );
  d -= n * ( dn < 0.0 ? dn - max( dn, -allow ) : ( 1.0 - kmOut.x ) * dn );
  return d * kmBreezeOn;
}
`;
const GLSL_CORD = GLSL_COMMON + /* glsl */`
uniform vec4 kmCordR;      // Kyle's right cord (x < 0): top y, bottom y, tip swing (m), lagging swing (m)
uniform vec4 kmCordL;      // Kyle's left cord (x > 0)
uniform vec3 kmCordLift;   // x: lift off the chest (m) at the tip, y: shape power, z: lag share
vec3 kmBreeze( vec3 p ) {
  vec4 c = p.x < 0.0 ? kmCordR : kmCordL;
  float s = clamp( ( c.x - p.y ) / max( c.x - c.y, 1e-3 ), 0.0, 1.0 );
  float a = pow( s, kmCordLift.y );
  float b = pow( s, 3.0 );
  vec3 d = vec3( c.z * a + ( c.w - c.z ) * kmCordLift.z * b, 0.0, kmCordLift.x * s * s );
  d.y = -0.5 * d.x * d.x / max( c.x - c.y, 1e-3 );     // a pendulum's tip rises a little as it swings out
  return d * kmBreezeOn;
}
`;

export class Breeze {
  /**
   * @param {{scene: THREE.Object3D}|THREE.Object3D} gltf  the character (bones at rest: construct before its first update)
   * @param {{strength?: number, seed?: number}} [opts]
   */
  constructor(gltf, { strength = 1, seed = 0 } = {}) {
    this.root = gltf.scene || gltf;
    this.strength = strength;
    this.time = 0;
    this.frozen = false;
    this.key = (seed ^ 0x2c1b3c6d) | 0;
    this.meshes = { hair: [], cord: [] };
    this.installed = false;
    const P = BREEZE;
    this.u = {
      kmBreezeOn: { value: 1 },
      kmLean: { value: new THREE.Vector4() }, kmFlut: { value: new THREE.Vector4() },
      kmFree: { value: new THREE.Vector3(P.hair.tipY, P.hair.rootY, P.hair.freePow) },
      kmEarL: { value: new THREE.Vector4(...P.hair.ears[0], P.hair.earRadius) },
      kmEarR: { value: new THREE.Vector4(...P.hair.ears[1], P.hair.earRadius) },
      kmEarKeep: { value: P.hair.earKeep },
      kmHeadC: { value: new THREE.Vector3(...P.hair.head.centre) }, kmHeadR: { value: new THREE.Vector3(...P.hair.head.radii) },
      kmOut: { value: new THREE.Vector3(P.hair.outKeep, P.hair.inMargin, P.hair.inMax) },
      kmFace: { value: new THREE.Vector4(P.hair.faceZ[0], P.hair.faceZ[1], P.hair.faceX[0], P.hair.faceX[1]) },
      kmFaceY: { value: new THREE.Vector3(P.hair.faceY[0], P.hair.faceY[1], P.hair.faceKeep) },
      kmHood: { value: new THREE.Vector3(P.hair.hoodY[0], P.hair.hoodY[1], P.hair.hoodKeep) },
      kmCordR: { value: new THREE.Vector4() }, kmCordL: { value: new THREE.Vector4() },
      kmCordLift: { value: new THREE.Vector3(0, P.cord.shape, P.cord.lagShare) },
    };
    const F = P.hair.follow, CF = P.cord.follow, CL = P.cord.lag;
    this.f = {
      lean: [0, 1, 2].map(() => new Follower(0, F.w, F.zeta)),
      cord: [new Follower(CF.tau1, CF.w, CF.zeta), new Follower(CF.tau1, CF.w * 0.93, CF.zeta)],
      lag: [new Follower(CL.tau1, CL.w, CL.zeta), new Follower(CL.tau1, CL.w * 0.95, CL.zeta)],
    };
    this.cordSpan = { R: null, L: null };
    this.root.updateMatrixWorld(true);
    const rootInv = this.root.matrixWorld.clone().invert();
    this.root.traverse((o) => {
      const kind = HAIR_MESHES.includes(o.name) ? 'hair' : CORD_MESHES.includes(o.name) ? 'cord' : null;
      if (!kind || !o.isMesh) return;
      const deq = restTransform(o, rootInv);
      if (!deq) return;
      this.meshes[kind].push({ mesh: o, deq });
      if (o.name === 'KM_Cords') this._measureCords(o, deq);
    });
  }

  /** Top / bottom (rest y, m) of each drawstring, from KM_Cords (x < 0: Kyle's right). */
  _measureCords(mesh, deq) {
    const p = mesh.geometry.attributes.position, v = new THREE.Vector3();
    const span = { R: [-Infinity, Infinity], L: [-Infinity, Infinity] };
    for (let i = 0; i < p.count; i++) {
      v.fromBufferAttribute(p, i).multiplyScalar(deq.w).add(deq);
      const s = span[v.x < 0 ? 'R' : 'L'];
      s[0] = Math.max(s[0], v.y); s[1] = Math.min(s[1], v.y);
    }
    // the eyelet holds the top ~8 mm still; the aglet below the cord's end swings with its tip
    for (const k of ['R', 'L']) if (Number.isFinite(span[k][0])) this.cordSpan[k] = [span[k][0] - 0.008, span[k][1] - 0.012];
  }

  /** Patch the hair and drawstring materials (once). */
  install() {
    if (this.installed) return this;
    this.installed = true;
    for (const kind of ['hair', 'cord']) {
      for (const { mesh, deq } of this.meshes[kind]) {
        const mats = Array.isArray(mesh.material) ? mesh.material : [mesh.material];
        for (const m of mats) this._patch(m, kind, deq);
      }
    }
    return this;
  }

  _patch(m, kind, deq) {
    if (!m || m.userData.kmBreeze) return;
    m.userData.kmBreeze = kind;
    const uniforms = { ...this.u, kmDeq: { value: deq.clone() } };
    const prev = m.onBeforeCompile;
    const prevKey = m.customProgramCacheKey;
    m.onBeforeCompile = (shader, r) => {
      if (prev && prev !== THREE.Material.prototype.onBeforeCompile) prev.call(m, shader, r);
      Object.assign(shader.uniforms, uniforms);
      shader.vertexShader = shader.vertexShader
        .replace('void main() {', (kind === 'hair' ? GLSL_HAIR : GLSL_CORD) + '\nvoid main() {')
        .replace('#include <begin_vertex>', '#include <begin_vertex>\n\ttransformed += kmBreeze( kmDeq.w * position + kmDeq.xyz ) / kmDeq.w;');
    };
    m.customProgramCacheKey = () => `${prevKey.call(m)}|km-breeze-${kind}`;
    m.needsUpdate = true;
  }

  /** (web port) The hair's displacement for other hair geometry (strand_hair.js): { glsl, uniforms } (the same uniform
   *  objects: they follow update() / freeze()); glsl declares kmDeq, which such geometry may leave unused. */
  hairShader() {
    return { glsl: GLSL_HAIR, uniforms: { ...this.u, kmDeq: { value: new THREE.Vector4(0, 0, 0, 1) } } };
  }

  freeze() { this.frozen = true; this.u.kmBreezeOn.value = 0; }
  unfreeze() { this.frozen = false; this.u.kmBreezeOn.value = 1; }

  /** Advance the breeze by dt seconds. */
  update(dt) {
    if (this.frozen || !(dt > 0)) return;
    dt = Math.min(dt, 0.05);
    this.time += dt;
    const t = this.time, P = BREEZE, k = this.key, s = Math.max(0, this.strength);
    // gust strength 0..1: a slow swell plus quicker puffs, a floor so the air never stands quite still
    const swell = 0.5 + 0.5 * Math.tanh(1.25 * noise(t, P.gustPeriod, k) + P.gustBias);
    const puff = Math.max(0, noise(t, P.puffPeriod, k + 11)) * P.puffGain;
    const g = Math.min(1, P.floor + (1 - P.floor) * Math.min(1, swell + puff));
    const az = P.az + P.azWander * noise(t, P.azPeriod, k + 23);
    const dir = new THREE.Vector3(Math.cos(az), P.up, P.depth * Math.sin(az)).normalize();
    this.gust = g;
    // hair: the lean follows the gust through a spring
    const H = P.hair, lean = [dir.x, dir.y, dir.z].map((c, i) => this.f.lean[i].step(c * g * H.lean * s, dt));
    this.u.kmLean.value.set(lean[0], lean[1], lean[2], H.flutter * (0.35 + 0.65 * g) * s);
    // flutter clock: runs faster in a gust (its phase is integrated, so a change of speed never jumps)
    this._phase = (this._phase ?? 0) + dt * 2 * Math.PI * H.flutterSpeed * (0.7 + 0.6 * g);
    const hd = Math.hypot(dir.x, dir.z) || 1;
    this.u.kmFlut.value.set(this._phase, dir.x / hd, dir.z / hd, 0);
    // drawstrings: each a pendulum driven by the sideways wind and its own puffs; the lower half lags
    const C = P.cord;
    ['R', 'L'].forEach((side, i) => {
      const span = this.cordSpan[side];
      const u = this.u[`kmCord${side}`].value;
      if (!span) { u.set(0, -1, 0, 0); return; }
      const drive = (dir.x * g + C.puff * noise(t, C.puffPeriod, k + 41 + i * 17)) * C.swing * s;
      const tip = this.f.cord[i].step(drive, dt);
      const lag = this.f.lag[i].step(tip, dt);
      u.set(span[0], span[1], tip, lag);
    });
    this.u.kmCordLift.value.x = C.lift * g * s;
  }

  getState() {
    const L = this.u.kmLean.value;
    return { time: this.time, gust: this.gust ?? 0, strength: this.strength, frozen: this.frozen,
      leanMM: [L.x, L.y, L.z].map((v) => +(v * 1000).toFixed(2)), flutterMM: +(L.w * 1000).toFixed(2),
      cordTipMM: { R: +(this.u.kmCordR.value.z * 1000).toFixed(2), L: +(this.u.kmCordL.value.z * 1000).toFixed(2) },
      meshes: Object.fromEntries(Object.entries(this.meshes).map(([k, v]) => [k, v.map((m) => m.mesh.name)])) };
  }
}

/** The mesh's quantization (rest position in the character's model space = w * position + xyz), from its skin at rest;
 *  null when it is not a uniform scale + offset. */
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
  if (!(s > 0) || Math.abs(e[5] - s) > 1e-5 * s || Math.abs(e[10] - s) > 1e-5 * s || off > 1e-5 * s) {
    console.warn(`Breeze: ${mesh.name} is not a uniform scale + offset in model space: left still`);
    return null;
  }
  return new THREE.Vector4(e[12], e[13], e[14], s);
}
