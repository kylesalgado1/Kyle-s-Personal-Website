// KyleCharacter: binds the character GLB by name and runs a procedural idle (breathing, blinking,
// fixational eye movements, occasional glances, a tiny head sway, whole-body postural sway), plus a
// clamped look-at stub for the later interactions. Depends on three only.
//
//   const gltf = await new GLTFLoader().setMeshoptDecoder(MeshoptDecoder).loadAsync(url);
//   await KyleCharacter.prepare(gltf, { renderer, makeIBL: env.makeIBL, environmentGain });   // materials + light (required)
//   const kyle = new KyleCharacter(gltf, { restGazeTarget: photoCameraWorldPosition });
//   // each frame: kyle.update(dt)
//   kyle.blink(); kyle.setBreathing({ rate: 14, depth: 1.2 }); kyle.setLookTarget(vec3 | null);
//   kyle.getState(); kyle.freeze() / kyle.unfreeze()
//
// The GLB is not fully self-describing: its colours are calibrated under the "subject light" and its
// alpha cut-outs need settings glTF cannot carry. KyleCharacter.prepare() (prepareCharacter below)
// applies both; see its comment. GLBs that carry the scene extras `web_contract` name it there.
//
// Motion (round 8, 2026-12-01: "when the model moves it should look smooth and realistic"). Every motion layer is C1/C2
// continuous and a function of absolute time, so the result is the same at 30, 60 or 120 fps (sub-stepped followers,
// scheduled events start between frames, noise is lattice noise of time, not a per-frame random walk):
//   * params.attend: gaze/head moves. Eyes = quintic (min-jerk from the current position AND velocity) over
//     eyeDur[0] + eyeDur[1] x deg s; head plan = quintic over headDur[0] + headDur[1] x deg s starting eyeLag s later,
//     through a lightly damped filter (headW, headZeta: small settle); neck {tau1,w,zeta} and chest {...} follow the head
//     as slower filters (stagger); head local = plan - neck - chest, so the eyes (gaze - head) land exactly.
//     classes {small, medium} + smallSpanDeg / mediumYawDeg / mediumPitchDeg / targets (large) set the size mix,
//     headShareMin..headShare (headFromDeg..headToDeg) how much of a shift the head takes, rollPerYaw / rollPerVel the
//     head tilt that comes with a turn, neckPitchShare the neck extension on looking up, eyeYawMaxDeg / eyePitchMaxDeg
//     a soft (tanh) saturation of the eye-in-head angle (no hard clamp).
//   * params.sway.drift {yawDeg,pitchDeg,rollDeg,period}: continuous low-amplitude head drift (smooth noise) on top
//     of the slow sine sway; the eyes keep the gaze (VOR). params.posture.noisePeriod: postural noise period (s).
//   * params.look {headLag,headW,eyeLag,eyeW}: followers for setLookTarget (position, velocity continuous).
//   * blinks are quintic-eased with a smooth union; the lid-follow offset uses a smooth max. update() clamps dt to 0.05 s.
//   * main.js: LOOK {lag, w}: the pointer look-around goes through the same follower (critically damped, 3rd order).
//
// Contract (kylemodel/src/common.py): deform bones root, spine, chest, neck, head, jaw, eye.L,
// eye.R, shoulder.L, shoulder.R, upper_arm.L, upper_arm.R; morph targets blink_L / blink_R on
// KM_Head (and optionally KM_Lashes / any other mesh with the same names). Everything is
// looked up by name and every piece is optional: a missing bone or morph just does nothing.
//
// Frames: all motion is authored in the character's model space (the GLB scene root, three.js
// axes: +X = Kyle's left, +Y up, +Z = the way he faces) and converted into each bone's rest
// frame, so it does not depend on how the exporter oriented the bones. Signs: pitch > 0 nods
// down, yaw > 0 turns toward Kyle's left, roll > 0 tilts the top toward Kyle's right.
import * as THREE from 'three';

export const BONES = {
  root: 'root', spine: 'spine', chest: 'chest', neck: 'neck', head: 'head', jaw: 'jaw',
  eyeL: 'eye.L', eyeR: 'eye.R', shoulderL: 'shoulder.L', shoulderR: 'shoulder.R',
  upperArmL: 'upper_arm.L', upperArmR: 'upper_arm.R',
};
export const MORPHS = {
  blinkL: ['blink_L', 'blink.L', 'Blink_L', 'blinkLeft', 'eyeBlinkLeft', 'eyeBlink_L'],
  blinkR: ['blink_R', 'blink.R', 'Blink_R', 'blinkRight', 'eyeBlinkRight', 'eyeBlink_R'],
  // arc correctives: a morph moves in a straight line, so halfway the lid would cut through the cornea;
  // these put it back on its arc and are weighted 4w(1-w) from the blink weight w
  blinkLMid: ['blink_L_mid'],
  blinkRMid: ['blink_R_mid'],
};
// material names (common.py MAT_*)
export const MATERIALS = { hair: 'Hair', hairShell: 'Hair shell', lashes: 'Lashes', eye: 'Eye' };
// Blender eye_mid (corneal-apex midpoint, character frame) in three.js model axes; used only
// when the GLB has no eye bones.
const EYE_MID_FALLBACK = new THREE.Vector3(0.0081, 1.6577, 0.088);
// upper-lid rotation about the eyeball centre at full blink (degrees), if the blink morph cannot be measured
const LID_TRAVEL_FALLBACK_DEG = 35;

const DEG = Math.PI / 180;
const clamp = (v, a, b) => Math.min(b, Math.max(a, v));
const smooth = (s) => s * s * (3 - 2 * s);
const wrapPi = (a) => Math.atan2(Math.sin(a), Math.cos(a));
const smoother = (s) => { s = clamp(s, 0, 1); return s * s * s * (s * (s * 6 - 15) + 10); };      // C2 (zero velocity and acceleration at both ends)

// Saturation that is C1: the identity inside +-knot*max, a tanh shoulder up to +-max (replaces hard clamps, which stop
// a moving signal dead: a velocity discontinuity).
function softClamp(x, max, knot = 0.65) {
  const k = max * knot, a = Math.abs(x);
  return a <= k ? x : Math.sign(x) * (k + (max - k) * Math.tanh((a - k) / (max - k)));
}

// Smooth noise, a pure function of absolute time (frame-rate independent, C2): value noise on a lattice of
// unit-variance random knots with quintic interpolation; two octaves, normalised to ~unit rms.
function hashKnot(i, key) {
  let h = Math.imul(i | 0, 0x27d4eb2d) ^ Math.imul(key | 0, 0x165667b1);
  h = Math.imul(h ^ (h >>> 15), 0x85ebca6b); h = Math.imul(h ^ (h >>> 13), 0xc2b2ae35); h ^= h >>> 16;
  return ((h >>> 0) / 4294967296 * 2 - 1) * Math.sqrt(3);
}
function valueNoise(t, key) {
  const i = Math.floor(t), f = t - i, s = smoother(f);
  const a = hashKnot(i, key), b = hashKnot(i + 1, key);
  return a + (b - a) * s;
}
const NOISE_RMS = (() => {       // rms of valueNoise, measured once (deterministic)
  let s = 0; const n = 4000;
  for (let k = 0; k < n; k++) { const v = valueNoise(k * 0.0737, 12345); s += v * v; }
  return Math.sqrt(s / n);
})();
/** Unit-rms smooth noise with a characteristic period `period` s (two octaves: period and period/2.3). */
function smoothNoise(t, period, key) {
  return (valueNoise(t / period, key) + 0.5 * valueNoise(t / (period / 2.3) + 7.3, key + 99)) / (NOISE_RMS * Math.sqrt(1.25));
}

// Quintic move to a goal from the CURRENT position, velocity and acceleration (to rest at the goal): the minimum-jerk
// bell when starting at rest, and C2 when a move is retargeted mid-flight. `delay` starts it later (until then the
// previous move goes on). Exact in time: evaluate at any t.
class Quintic {
  constructor(x = 0) { this.reset(x); }
  /** [x, v, a] at time t (units, units/s, units/s^2). */
  at(t) {
    if (this.prev && t < this.t0) return this.prev.at(t);
    if (this.prev) this.prev = null;
    const u = (t - this.t0) / this.T;
    if (u >= 1) return [this.x1, 0, 0];
    const c = this.c;
    if (u <= 0) return [c[0], c[1] / this.T, 2 * c[2] / (this.T * this.T)];
    return [c[0] + u * (c[1] + u * (c[2] + u * (c[3] + u * (c[4] + u * c[5])))),
      (c[1] + u * (2 * c[2] + u * (3 * c[3] + u * (4 * c[4] + u * 5 * c[5])))) / this.T,
      (2 * c[2] + u * (6 * c[3] + u * (12 * c[4] + u * 20 * c[5]))) / (this.T * this.T)];
  }
  /** Retarget: the new move starts at tNow + delay from where the current one is then (position, velocity AND acceleration). */
  retarget(tNow, x1, T, delay = 0) {
    const t0 = tNow + delay;
    const [x0, v0, a0] = this.at(t0);
    const prev = Object.assign(Object.create(Quintic.prototype), this);       // the move being replaced (still runs until t0)
    const d = x1 - x0, v = v0 * T, a = a0 * T * T;
    const A = d - v - a / 2, B = -v - a, C = -a;
    this.c = [x0, v, a / 2, 10 * A - 4 * B + C / 2, -15 * A + 7 * B - C, 6 * A - 3 * B + C / 2];
    this.x1 = x1; this.t0 = t0; this.T = T;
    this.prev = delay > 0 ? prev : null;
  }
  reset(x = 0) { this.x1 = x; this.t0 = -1e9; this.T = 1; this.c = [x, 0, 0, 0, 0, 0]; this.prev = null; }
}

// Third-order follower: a first-order lag (tau1; 0 = none) feeding an underdamped / critically damped second-order
// system (w rad/s, zeta). The output x and its velocity v stay continuous (and acceleration too, with the lag) when the
// input jumps or the parameters change; integrated in fixed sub-steps, so the result does not depend on the frame
// rate. A step input gives a bell-shaped velocity; zeta < 1 leaves a small decaying settle.
const substeps = (dt) => Math.max(1, Math.ceil(dt * 480 - 1e-6));
export class Follower {
  constructor(tau1, w, zeta) { this.tau1 = tau1; this.w = w; this.zeta = zeta; this.x1 = 0; this.x = 0; this.v = 0; }
  /** One sub-step of length h with input u. */
  once(u, h) {
    this.x1 += (u - this.x1) * (this.tau1 > 0 ? 1 - Math.exp(-h / this.tau1) : 1);
    this.v += (this.w * this.w * (this.x1 - this.x) - 2 * this.zeta * this.w * this.v) * h;
    this.x += this.v * h;
    return this.x;
  }
  /** Advance dt with a constant input (sub-stepped). */
  step(u, dt) {
    const n = substeps(dt), h = dt / n;
    for (let i = 0; i < n; i++) this.once(u, h);
    return this.x;
  }
  reset() { this.x1 = this.x = this.v = 0; }
}

function mulberry32(seed) {
  let a = seed >>> 0;
  return () => {
    a = (a + 0x6d2b79f5) | 0;
    let t = Math.imul(a ^ (a >>> 15), 1 | a);
    t = (t + Math.imul(t ^ (t >>> 7), 61 | t)) ^ t;
    return ((t ^ (t >>> 14)) >>> 0) / 4294967296;
  };
}

// Breath value 0..1 over one cycle (phase 0..1): eased inhale, passive exhale that falls fast
// and settles slowly (cos of a warped time, C1 at both ends), then an end-expiratory pause.
function breathCurve(p, inhaleEnd, exhaleEnd) {
  if (p < inhaleEnd) return 0.5 - 0.5 * Math.cos((Math.PI * p) / inhaleEnd);
  if (p < exhaleEnd) return 0.5 + 0.5 * Math.cos(Math.PI * Math.pow((p - inhaleEnd) / (exhaleEnd - inhaleEnd), 0.75));
  return 0;
}

// Lid closure 0..1, t seconds after this eye's blink started: eased close, short hold, slower
// eased opening that lifts early and settles late (quintic ease: continuous velocity and acceleration).
function blinkCurve(t, e) {
  if (t <= 0) return 0;
  if (t < e.close) return smoother(t / e.close);
  t -= e.close;
  if (t < e.hold) return 1;
  t -= e.hold;
  if (t < e.open) { const x = t / e.open; return 1 - smoother(x + 0.3 * x * (1 - x)); }     // lifts early, settles late (C2 at both ends)
  return 0;
}

// Saccade: the step response of an under-damped second-order system (exact, so any dt is stable).
// Returns the fraction of the jump still to go, 1 at t = 0 (zero velocity) -> 0, crossing 0 at the
// rise time and overshooting slightly before it settles.
function saccadeResidual(t, s) {
  if (t <= 0) return 1;
  const e = Math.exp(-s.zeta * s.wn * t), wd = s.wn * Math.sqrt(1 - s.zeta * s.zeta);
  return e * (Math.cos(wd * t) + (s.zeta / Math.sqrt(1 - s.zeta * s.zeta)) * Math.sin(wd * t));
}

export class KyleCharacter {
  /**
   * @param {{scene: THREE.Object3D}|THREE.Object3D} gltf  GLTFLoader result (or its scene)
   * @param {{restGazeTarget?: THREE.Vector3, seed?: number}} [opts]
   *   restGazeTarget: world point the eyes look at in the rest pose (the photo camera); the
   *   look-at stub measures its angles from there.
   */
  constructor(gltf, opts = {}) {
    this.gltf = gltf;
    this.root = gltf.scene || gltf;
    const seed = Number.isFinite(+opts.seed) && opts.seed !== null ? +opts.seed : Math.floor(Math.random() * 2 ** 32);
    this.rng = mulberry32(seed);
    // own streams for the postural sway and the glances' choices (direction, size, timing); a glance's saccades and
    // blinks still draw from the main stream, so a seed's blink / saccade sequence differs from round 2's after the
    // first glance
    this.rngPosture = mulberry32(seed ^ 0x5bd1e995);
    this.rngGlance = mulberry32(seed ^ 0x27d4eb2d);
    this.rngAttend = mulberry32(seed ^ 0x9e3779b9);
    this.seed = seed >>> 0;
    this._key = (this.seed ^ 0x51ed270b) | 0;       // lattice key of the smooth noises
    this.params = {
      breath: {
        rate: 13.5, depth: 1, rateJitter: 0.07, depthJitter: 0.15, sighChance: 0.07, sighGain: 1.6,
        inhaleEnd: [0.36, 0.44], exhaleEnd: 0.86,
        chestSide: 0.010, chestForward: 0.014, chestExtensionDeg: 0.35, shoulderRise: 0.0035,
        // the bust (chest and everything above it: neck, head, shoulders, arms) rises this much (m) at a full
        // breath, so the head rides with it; the shoulders' rise comes on top
        bustLift: 0.0012,
        neckCounter: 0.7,   // the neck undoes this share of the chest's extension (the head tips back the rest)
        armsHang: true,     // the upper arms keep their rest orientation: the shoulder rise lifts them, never swings them out
      },
      blink: {
        // gap between spontaneous blinks: gapMin + Gamma(gapShape) with mean gapMean, at most gapMax (right-skewed:
        // mostly 2-5 s, sometimes 8-10 s)
        gapMin: 0.8, gapMean: 4.0, gapShape: 2, gapMax: 11,
        close: [0.10, 0.12], hold: [0.015, 0.04], open: [0.16, 0.20],
        doubleChance: 0.15, offset: [0.008, 0.012],
        withSaccade: 0.2,       // chance that a saccade of >= saccadeBlinkDeg brings a blink with it
        saccadeBlinkDeg: 1.0,
        shiftDuring: 0.3,       // chance that a spontaneous blink carries a small gaze shift (made while the lids are shut)
        withLookShift: 0.5,     // chance of a blink when setLookTarget moves the gaze by more than lookShiftDeg
        lookShiftDeg: 8,
      },
      gaze: {
        saccades: true,
        // fixational saccades around the rest gaze: amplitude 0.5-2 deg, every 1-4 s (1 + Gamma(2) s, mean 2.4 s),
        // rise time 30-60 ms (grows with the amplitude), ~8 % overshoot
        spreadDeg: [1.0, 0.6], ampDeg: [0.5, 2.0], gapMin: 1.0, gapMean: 2.4, gapMax: 6,
        riseMs: [30, 60], riseMsPerDeg: 12, overshoot: 0.08,
        driftDeg: 0.1, driftTau: 1.5,      // slow drift: Ornstein-Uhlenbeck, rms degrees, time constant
        // lid-follow: the upper lids ride down with the eyes (fraction of the eye's downward pitch), so
        // looking down never shows sclera above the iris
        lidFollow: 1.0, lidFollowMax: 0.6,
      },
      // occasional glances: gapMin-gapMax s after the last one returned (8-20 s between onsets) the gaze jumps ampDeg
      // away (mostly sideways, more often down than up: the direction's elevation is elevDeg x [-upShare, 1]) and
      // returns after hold s; fixational saccades go on around the glance point. The head turns headShare of the
      // way (the eyes compensate: VOR). A blink comes with the jump out with blinkOut probability, with the return
      // with blinkBack. Paused while a look target is set.
      glance: { enabled: false, gapMin: 6.5, gapMax: 17.5, ampDeg: [3, 6], elevDeg: 40, upShare: 0.5, hold: [0.9, 2.8], headShare: 0.12, headTau: 0.35, blinkOut: 0.4, blinkBack: 0.15 },
      // (round 7, 2026-12-01: the user asked for visible, natural motion) The glances above are subsumed by the
      // attention layer below, so they are off by default; the head sway is larger (the eyes still hold the gaze: VOR).
      // (round 8) plus a continuous drift of the head (smooth noise, a pure function of time): it never holds dead still
      sway: { yawDeg: 1.1, pitchDeg: 0.8, rollDeg: 0.8, vor: true, drift: { yawDeg: 0.5, pitchDeg: 0.4, rollDeg: 0.3, period: 3.4 } },
      // Attention: Kyle takes in the scenery (round 8: rewritten for smooth, human motion). Every so often the gaze goes
      // to a point around him (degrees from the camera direction; yaw > 0 toward Kyle's left = screen right, pitch < 0
      // up). Most moves are small (eyes, little head), some medium, few large. The eyes lead (a quintic gaze move:
      // eyeDur[0] + eyeDur[1] x amplitude s); the head plan follows eyeLag s later as a quintic whose duration grows with
      // the amplitude (headDur[0] + headDur[1] x deg: main sequence, peak speed grows with the turn) through a lightly
      // damped filter (headW, headZeta: a small settle). The head takes a share of the gaze move that grows with its size
      // (headShareMin at headFromDeg to headShare at headToDeg); neck and chest follow the head as slower filters (staggered
      // onset, never in step); the head's local rotation is the plan minus theirs, so the head in space is the plan and
      // the eyes (gaze - head) land on the target exactly. Couplings: a turn tilts the head (rollPerYaw, rollPerVel s) and
      // looking up extends the neck (neckPitchShare). Every move starts from the current position and velocity.
      // Paused while a look target is set; zero in resetPose (captures are unchanged).
      attend: {
        enabled: true, first: [2.5, 4.5], gapAway: [0.6, 1.6], gapCamera: [2.0, 5.0], hold: [1.8, 4.2], camHold: [2.5, 6.0],
        returnChance: 0.7, jitterDeg: 3,
        // move size classes (share of away moves): small [yawDeg, pitchDeg] spans, then medium, then the large target list
        classes: { small: 0.5, medium: 0.32 }, smallSpanDeg: [13, 6, -1.5], mediumYawDeg: [14, 24], mediumPitchDeg: [-9, 3],
        smallHold: [1.3, 3.0],
        headShare: 0.62, headShareMin: 0.12, headFromDeg: 6, headToDeg: 30,
        headYawMaxDeg: 18, headPitchMaxDeg: [10, 7],   // up, down
        eyeYawMaxDeg: 32, eyePitchMaxDeg: 21, neckShare: 0.25, chestShare: 0.16, neckPitchShare: 0.3,
        eyeDur: [0.10, 0.0035], eyeLag: [0.02, 0.03], headDur: [0.40, 0.010], headJitter: 0.15, headW: 16, headZeta: 0.6,
        neck: { tau1: 0.05, w: 13, zeta: 0.9 }, chest: { tau1: 0.11, w: 8.5, zeta: 1.0 },
        rollPerYaw: 0.1, rollPerVel: 0.012,
        blinkChance: 0.55, blinkMinDeg: 9,
        targets: [[-24, -2], [26, 0], [-16, -9], [18, -10], [2, -12], [-30, 3], [32, 2], [-9, 6], [10, -5]],
      },
      // whole-body postural sway (an inverted pendulum about the ankles: the root bone, on the floor, leans):
      // rms displacement at eye height, fore-aft (ap) and side to side (ml), in mm; two incommensurate sines per
      // axis plus low-pass noise (two first-order stages, ~0.1-0.3 Hz)
      // (round 8: the noise is a smooth function of time with characteristic period noisePeriod s, not a per-frame random walk)
      posture: { apMM: 6.0, mlMM: 7.0, periods: { ap: [7.3, 11.9], ml: [9.7, 15.1] }, weights: [1, 0.6, 0.85], noisePeriod: 4.0 },
      // look-at stub: the targets pass through third-order followers (head: lag headLag s then w, zeta; eyes: eyeW)
      look: { headShare: 0.35, headYawDeg: 12, headPitchDeg: 8, eyeYawDeg: 18, eyePitchDeg: 12, headLag: 0.12, headW: 8, eyeLag: 0.02, eyeW: 32 },
    };
    this.time = 0;
    this.paused = false;
    this.lookTarget = null;

    this._q = new THREE.Quaternion(); this._q2 = new THREE.Quaternion(); this._q3 = new THREE.Quaternion(); this._q4 = new THREE.Quaternion();
    this._q5 = new THREE.Quaternion(); this._q6 = new THREE.Quaternion();
    this._e = new THREE.Euler(0, 0, 0, 'YXZ');
    this._v = new THREE.Vector3(); this._s = new THREE.Vector3();

    this.root.updateMatrixWorld(true);
    this._bind();
    this._measure(opts.restGazeTarget);

    const r = this.rng;
    this.breath = { phase: r() * 0.3, period: 60 / this.params.breath.rate, amp: this.params.breath.depth, inhaleEnd: 0.4, value: 0, cycles: 0 };
    this.blinkState = { next: 0.8 + r() * 2.2, events: [], L: 0, R: 0, count: 0, lastStart: -10, lidOffset: 0 };
    this.look = { headYaw: 0, headPitch: 0, eyeYaw: 0, eyePitch: 0 };
    const LP = this.params.look;
    this._lookF = { hy: new Follower(LP.headLag, LP.headW, 1), hp: new Follower(LP.headLag, LP.headW, 1), ey: new Follower(LP.eyeLag, LP.eyeW, 1), ep: new Follower(LP.eyeLag, LP.eyeW, 1) };
    this.sway = { yaw: 0, pitch: 0, roll: 0, ph: [r(), r(), r(), r(), r(), r()].map((x) => x * 2 * Math.PI) };
    // fixational gaze offset (radians, added to the look offset): saccade position + drift (fixational saccades go
    // around this.glance.target: the rest gaze, or a glance point)
    this.gaze = { yaw: 0, pitch: 0, from: [0, 0], to: [0, 0], t0: -1, sac: null, next: 0.6 + r() * 1.5, coupled: false, drift: [0, 0], count: 0 };
    const rg = this.rngGlance;
    this.glance = { active: false, target: [0, 0], until: 0, next: 3 + rg() * 9, head: [0, 0], count: 0, blinks: 0 };
    // attention layer: G = gaze offset from the camera direction (eyes), H = the head's orientation in space (radians
    // [yaw, pitch]; = neck + chest + head local); qG / qH the planned moves, f* the followers (see params.attend)
    const ra = this.rngAttend, A0 = this.params.attend, AF = A0;
    this.attend = {
      G: [0, 0], H: [0, 0], Hv: [0, 0], neck: [0, 0], chest: 0, roll: 0,
      qG: [new Quintic(), new Quintic()], qH: [new Quintic(), new Quintic()],
      fH: [new Follower(0, AF.headW, AF.headZeta), new Follower(0, AF.headW, AF.headZeta)],
      fN: [new Follower(AF.neck.tau1, AF.neck.w, AF.neck.zeta), new Follower(AF.neck.tau1, AF.neck.w, AF.neck.zeta)],
      fC: new Follower(AF.chest.tau1, AF.chest.w, AF.chest.zeta),
      away: false, next: A0.first[0] + (A0.first[1] - A0.first[0]) * ra(), count: 0, last: -1, size: 'home',
    };
    // posture: lean (radians) about the root (phases of the two sines per axis; the noise is a function of time)
    const rp = this.rngPosture;
    this.posture = { pitch: 0, roll: 0, ap: 0, ml: 0, ph: [rp(), rp(), rp(), rp()].map((x) => x * 2 * Math.PI) };
  }

  // ---------------------------------------------------------------- web contract (materials + light)
  /** See prepareCharacter (below). */
  static prepare(gltf, opts) { return prepareCharacter(gltf, opts); }

  // ---------------------------------------------------------------- binding
  _bind() {
    const rootQInv = this.root.getWorldQuaternion(new THREE.Quaternion()).invert();
    const byName = new Map();
    this.root.traverse((o) => {
      for (const n of [o.userData?.name, o.name]) {
        if (!n) continue;
        const prev = byName.get(n);
        if (!prev || (o.isBone && !prev.isBone)) byName.set(n, o);
      }
    });
    this.rest = new Map();
    const capture = (o) => {
      if (this.rest.has(o)) return;
      const wq = rootQInv.clone().multiply(o.getWorldQuaternion(new THREE.Quaternion()));
      this.rest.set(o, { q: o.quaternion.clone(), p: o.position.clone(), s: o.scale.clone(), wq, wqInv: wq.clone().invert() });
    };
    this.bones = {};
    this.missing = [];
    for (const [key, name] of Object.entries(BONES)) {
      const o = byName.get(name) || byName.get(THREE.PropertyBinding.sanitizeNodeName(name));
      if (o) { this.bones[key] = o; capture(o); } else this.missing.push(name);
    }
    // bust lift: model +Y in the frame of the chest's parent (where the chest's position lives)
    this.bustUp = null;
    const chestParent = this.bones.chest?.parent;
    if (chestParent && chestParent !== this.root.parent) {
      const pq = rootQInv.clone().multiply(chestParent.getWorldQuaternion(new THREE.Quaternion()));
      const ps = chestParent.getWorldScale(new THREE.Vector3()).divide(this.root.getWorldScale(new THREE.Vector3()));
      this.bustUp = new THREE.Vector3(0, 1, 0).applyQuaternion(pq.invert()).divide(ps);
    }
    // direct children of the chest get counter-scaled while it expands (neck, head, arms keep their shape)
    this.chestChildren = [];
    if (this.bones.chest) {
      for (const ch of this.bones.chest.children) {
        capture(ch);
        const m = new THREE.Matrix3().setFromMatrix4(new THREE.Matrix4().makeRotationFromQuaternion(ch.quaternion));
        this.chestChildren.push({ obj: ch, m: m.elements.slice() });
      }
    }
    this.morphs = { blinkL: [], blinkR: [], blinkLMid: [], blinkRMid: [] };
    // the eyes' occlusion map is painted on the eyeball (lid shadow at rest): fade it as the gaze leaves rest
    this.eyeMaterials = [];
    this.root.traverse((o) => {
      if (!o.isMesh) return;
      for (const m of Array.isArray(o.material) ? o.material : [o.material]) {
        if (m && m.name === MATERIALS.eye && m.aoMap && !this.eyeMaterials.includes(m)) { this.eyeMaterials.push(m); m.userData.kmAoRest ??= m.aoMapIntensity; }
      }
    });
    this.root.traverse((o) => {
      if (!o.morphTargetDictionary || !o.morphTargetInfluences) return;
      for (const key of Object.keys(this.morphs)) {
        for (const n of MORPHS[key]) {
          const i = o.morphTargetDictionary[n];
          if (i !== undefined) { this.morphs[key].push({ mesh: o, index: i }); break; }
        }
      }
    });
    if (!this.morphs.blinkL.length) this.missing.push('morph blink_L');
    if (!this.morphs.blinkR.length) this.missing.push('morph blink_R');
  }

  /** Model-space positions of a bound object (relative to the GLB root). */
  _modelPos(o, target = new THREE.Vector3()) {
    return this.root.worldToLocal(o.getWorldPosition(target));
  }

  _measure(restGazeTarget) {
    const b = this.bones;
    // eye midpoint (model space): the eye bones' heads are the eyeball centres
    if (b.eyeL && b.eyeR) this.eyeMid = this._modelPos(b.eyeL).add(this._modelPos(b.eyeR)).multiplyScalar(0.5);
    else this.eyeMid = EYE_MID_FALLBACK.clone();
    // postural sway pivot: the root bone (on the floor between the feet)
    this.rootHeight = b.root ? this._modelPos(b.root).y : 0;
    // shoulders: lever length to the arm joint and which way is "out"
    this.shoulder = {};
    for (const side of ['L', 'R']) {
      const sh = b[`shoulder${side}`], arm = b[`upperArm${side}`];
      if (!sh) continue;
      const d = arm ? this._modelPos(arm).sub(this._modelPos(sh)) : new THREE.Vector3(side === 'L' ? 0.145 : -0.145, 0, 0);
      this.shoulder[side] = {
        length: Math.max(0.05, Math.hypot(d.x, d.y)), sign: Math.sign(d.x) || (side === 'L' ? 1 : -1),
        // the arm hangs from the shoulder: undo the chest's and shoulder's rotations on it (see _apply)
        arm: arm && arm.parent === sh ? arm : null, underChest: !!b.chest && sh.parent === b.chest,
      };
    }
    // chest: which local axes point sideways / forward (bone axis conventions vary by exporter)
    this.chestAxes = null;
    if (b.chest) {
      const wq = this.rest.get(b.chest).wq;
      const dirs = ['x', 'y', 'z'].map((k) => new THREE.Vector3(k === 'x' ? 1 : 0, k === 'y' ? 1 : 0, k === 'z' ? 1 : 0).applyQuaternion(wq));
      const side = [0, 1, 2].reduce((best, i) => (Math.abs(dirs[i].x) > Math.abs(dirs[best].x) ? i : best), 0);
      const rest2 = [0, 1, 2].filter((i) => i !== side);
      const fwd = Math.abs(dirs[rest2[0]].z) >= Math.abs(dirs[rest2[1]].z) ? rest2[0] : rest2[1];
      this.chestAxes = { side, fwd };
    }
    // rest gaze (the eyes look at restGazeTarget, e.g. the photo camera, in the rest pose)
    this.restYaw = 0; this.restPitch = 0;
    if (restGazeTarget) {
      const d = this.root.worldToLocal(restGazeTarget.clone()).sub(this.eyeMid);
      this.restYaw = Math.atan2(d.x, d.z);
      this.restPitch = Math.atan2(-d.y, Math.hypot(d.x, d.z));
    }
    this.lidTravelDeg = this._measureLidTravel();
  }

  /** How far (degrees about the eyeball centre) the blink morph turns the upper lid at the iris column:
   *  the largest displacement of blink_L / blink_R on the biggest blink mesh (KM_Head). Calibrates the
   *  lid-follow; falls back to LID_TRAVEL_FALLBACK_DEG. */
  _measureLidTravel() {
    const out = [];
    for (const side of ['L', 'R']) {
      const eye = this.bones[`eye${side}`];
      const list = this.morphs[`blink${side}`].filter((m) => m.mesh.geometry?.morphAttributes?.position?.[m.index]);
      if (!eye || !list.length) continue;
      const { mesh, index } = list.reduce((a, m) => (m.mesh.geometry.attributes.position.count > a.mesh.geometry.attributes.position.count ? m : a));
      try {
        const D = mesh.geometry.morphAttributes.position[index];
        let best = -1, bi = -1;
        for (let i = 0; i < D.count; i++) {
          const l = D.getX(i) ** 2 + D.getY(i) ** 2 + D.getZ(i) ** 2;
          if (l > best) { best = l; bi = i; }
        }
        const infl = mesh.morphTargetInfluences, saved = infl.slice();
        const pos = (w) => {
          infl.fill(0); infl[index] = w;
          const p = mesh.getVertexPosition(bi, new THREE.Vector3()).applyMatrix4(mesh.matrixWorld);
          return this.root.worldToLocal(p);
        };
        if (mesh.isSkinnedMesh) mesh.skeleton.update();
        const c = this._modelPos(eye), p0 = pos(0).sub(c), p1 = pos(1).sub(c);
        for (let k = 0; k < infl.length; k++) infl[k] = saved[k];
        const deg = Math.abs(wrapPi(Math.atan2(p1.y, p1.z) - Math.atan2(p0.y, p0.z))) / DEG;
        if (deg > 15 && deg < 80) out.push(deg);
      } catch { /* keep the fallback */ }
    }
    return out.length ? out.reduce((a, b) => a + b) / out.length : LID_TRAVEL_FALLBACK_DEG;
  }

  // ---------------------------------------------------------------- public API
  /** Advance the idle by dt seconds and pose the rig. */
  update(dt) {
    if (this.paused || !(dt > 0)) return;
    dt = Math.min(dt, 0.05);       // a long frame (tab switch, GC hitch) slows the idle for a frame instead of jumping it
    this.time += dt;
    // the blink and saccade countdowns tick first: whatever a layer schedules during this frame is measured from the end of it
    // (not decremented again), so event times do not depend on the order of the layers or on the frame length
    this.blinkState.next -= dt;
    if (this.params.gaze.saccades) this.gaze.next -= dt;
    this._updateBreath(dt);
    this._updateGlance(dt);
    this._updateAttend(dt);
    this._updateGaze(dt);
    this._updateBlink(dt);
    this._updateSway();
    this._updatePosture();
    this._updateLook(dt);
    this._apply();
  }

  /** Blink now (both eyes, ~10 ms apart). */
  blink() {
    this._startBlink(this.time, false);
    this.blinkState.next = this._blinkGap();
    return true;
  }

  /** rate: breaths per minute (default 13.5, jittered +-7 % per cycle); depth: amplitude multiplier (1). Applies from the next breath. */
  setBreathing({ rate, depth } = {}) {
    if (rate !== undefined) this.params.breath.rate = clamp(+rate, 3, 40);
    if (depth !== undefined) this.params.breath.depth = clamp(+depth, 0, 3);
  }

  /** World-space point to glance at (head turns ~35 % of the way, eyes the rest, both clamped), or null to look back at the rest target.
   *  A large gaze shift sometimes brings a blink with it, as it does in people. */
  setLookTarget(target) {
    const before = this._gazeAngles(this.lookTarget);
    this.lookTarget = target ? new THREE.Vector3().copy(target) : null;
    const after = this._gazeAngles(this.lookTarget);
    const P = this.params.blink;
    if (!this.paused && Math.hypot(after[0] - before[0], after[1] - before[1]) > P.lookShiftDeg * DEG
      && !this.blinkState.events.length && this.rng() < P.withLookShift) this.blink();
  }

  /** Eye midpoint in world space (orbit target, look-at origin). */
  getEyeMid(target = new THREE.Vector3()) {
    return this.root.localToWorld(target.copy(this.eyeMid));
  }

  getState() {
    const b = this.breath, s = this.blinkState, g = this.gaze;
    return {
      time: this.time, paused: this.paused,
      breath: { phase: b.phase, value: b.value, period: b.period, rate: this.params.breath.rate, depth: this.params.breath.depth, cycles: b.cycles },
      blink: { L: s.L, R: s.R, blinking: s.events.length > 0, nextIn: s.next, count: s.count, lidOffset: s.lidOffset },
      look: { target: this.lookTarget ? this.lookTarget.toArray() : null, ...this.look },
      gaze: { yawDeg: g.yaw / DEG, pitchDeg: g.pitch / DEG, saccades: g.count, nextIn: g.next, lidTravelDeg: this.lidTravelDeg },
      glance: { active: this.glance.active, targetDeg: this.glance.target.map((a) => a / DEG), headDeg: this.glance.head.map((a) => a / DEG), nextIn: this.glance.next, count: this.glance.count, blinks: this.glance.blinks },
      attend: { away: this.attend.away, gazeDeg: this.attend.G.map((a) => a / DEG), headDeg: this.attend.H.map((a) => a / DEG), nextIn: this.attend.next - this.time, count: this.attend.count },
      sway: { yaw: this.sway.yaw, pitch: this.sway.pitch, roll: this.sway.roll },
      posture: { apMM: this.posture.ap * 1000, mlMM: this.posture.ml * 1000, pitchDeg: this.posture.pitch / DEG, rollDeg: this.posture.roll / DEG },
      bound: { bones: Object.keys(this.bones), blinkMeshes: this.morphs.blinkL.map((m) => m.mesh.name), missing: this.missing.slice() },
    };
  }

  /** Stop the idle in the rest pose (eyes open and at the rest gaze, breath at rest). */
  freeze() { this.paused = true; this.resetPose(); }
  unfreeze() { this.paused = false; }

  /** Rest pose: bones back to their loaded transforms, blink morphs at 0, the posture and glance offsets that
   *  _apply() poses at 0 (the next update() recomputes them). */
  resetPose() {
    for (const [o, r] of this.rest) { o.quaternion.copy(r.q); o.position.copy(r.p); o.scale.copy(r.s); }
    for (const list of Object.values(this.morphs)) for (const m of list) m.mesh.morphTargetInfluences[m.index] = 0;
    this.blinkState.L = this.blinkState.R = this.blinkState.lidOffset = 0;
    this.breath.value = 0;
    this.posture.pitch = this.posture.roll = this.posture.ap = this.posture.ml = 0;
    this.glance.head[0] = this.glance.head[1] = 0;
    const at = this.attend;
    at.G = [0, 0]; at.H = [0, 0]; at.Hv = [0, 0]; at.neck = [0, 0]; at.chest = 0; at.roll = 0; at.away = false; at.size = 'home';
    for (let i = 0; i < 2; i++) { at.qG[i].reset(); at.qH[i].reset(); at.fH[i].reset(); at.fN[i].reset(); }
    at.fC.reset();
    this.look.headYaw = this.look.headPitch = this.look.eyeYaw = this.look.eyePitch = 0;
    for (const f of Object.values(this._lookF)) f.reset();
    this.gaze.drift = [0, 0]; this.sway.yaw = this.sway.pitch = this.sway.roll = 0;
    for (const m of this.eyeMaterials) m.aoMapIntensity = m.userData.kmAoRest ?? 1;     // the painted lid shadow at the rest gaze
  }

  // ---------------------------------------------------------------- idle
  _range([a, b]) { return a + (b - a) * this.rng(); }

  // Gamma(shape k, scale theta) for integer k: a sum of k exponentials
  _gamma(k, theta) {
    let s = 0;
    for (let i = 0; i < k; i++) s -= Math.log(Math.max(this.rng(), 1e-12));
    return s * theta;
  }

  _blinkGap() {
    const P = this.params.blink, k = Math.max(1, Math.round(P.gapShape));
    return Math.min(P.gapMax, P.gapMin + this._gamma(k, Math.max(0.05, P.gapMean - P.gapMin) / k));
  }

  _saccadeGap() {
    const G = this.params.gaze;
    return Math.min(G.gapMax, G.gapMin + this._gamma(2, Math.max(0.05, G.gapMean - G.gapMin) / 2));
  }

  _updateBreath(dt) {
    const B = this.breath, P = this.params.breath;
    B.phase += dt / B.period;
    while (B.phase >= 1) {        // new cycle: the value is 0 here, so changes are seamless
      B.phase -= 1;
      B.cycles++;
      B.period = 60 / (P.rate * (1 + P.rateJitter * (2 * this.rng() - 1)));
      B.amp = P.depth * (1 + P.depthJitter * (2 * this.rng() - 1)) * (this.rng() < P.sighChance ? P.sighGain : 1);
      B.inhaleEnd = this._range(P.inhaleEnd);
    }
    B.value = breathCurve(B.phase, B.inhaleEnd, P.exhaleEnd) * B.amp;
  }

  _startBlink(t0, isSecond) {
    const P = this.params.blink;
    const e = { start: t0, close: this._range(P.close), hold: this._range(P.hold), open: this._range(P.open), offL: 0, offR: 0 };
    const off = this._range(P.offset);
    if (this.rng() < 0.5) e.offL = off; else e.offR = off;
    e.end = t0 + off + e.close + e.hold + e.open;
    this.blinkState.events.push(e);
    this.blinkState.count++;
    if (!isSecond) this.blinkState.lastStart = t0;
    if (!isSecond && this.rng() < P.doubleChance) {
      // the second blink starts while the lids are still opening
      this._startBlink(t0 + e.close + e.hold + e.open * 0.55 + 0.02 + 0.04 * this.rng(), true);
    }
    return e;
  }

  _updateBlink(dt) {
    const S = this.blinkState, P = this.params.blink;
    if (S.next <= 0) {
      // events start at their scheduled instant (between frames), and the next gap is measured from it: the sequence does not drift with the frame rate
      const ts = this.time + S.next, carry = S.next;
      const e = this._startBlink(ts, false);
      S.next = this._blinkGap() + carry;
      // some blinks carry a small gaze shift, made while the lids are shut (not right after another saccade)
      const g = this.gaze;
      if (this.params.gaze.saccades && this.rng() < P.shiftDuring && g.next - carry > e.close && ts - g.t0 > 0.3) {
        g.next = e.close * 0.7 + carry;
        g.coupled = true;
      }
    }
    let L = 1, R = 1;       // overlapping blinks combine as 1 - prod(1 - c): smooth (a max() has a kink)
    for (const e of S.events) {
      L *= 1 - blinkCurve(this.time - e.start - e.offL, e);
      R *= 1 - blinkCurve(this.time - e.start - e.offR, e);
    }
    S.events = S.events.filter((e) => e.end > this.time);
    S.L = 1 - L; S.R = 1 - R;
  }

  /** A saccade: to `target` (radians, a glance's jump or return; its blink chance `blinkChance`), or a
   *  fixational one to a new point around the fixation centre (the rest gaze, or the glance point). */
  _startSaccade(target = null, blinkChance = null, tStart = this.time) {
    const G = this.params.gaze, g = this.gaze;
    const sx = G.spreadDeg[0] * DEG, sy = G.spreadDeg[1] * DEG, cur = g.to;
    const [aMin, aMax] = G.ampDeg;
    const centre = this.glance.target;
    let to = target;
    // a new fixation point inside the ellipse around the centre, 0.5-2 deg away from the current one
    for (let k = 0; k < 16 && !to; k++) {
      const ang = 2 * Math.PI * this.rng(), rad = Math.sqrt(this.rng());
      const c = [centre[0] + sx * rad * Math.cos(ang), centre[1] + sy * rad * Math.sin(ang)];
      const amp = Math.hypot(c[0] - cur[0], c[1] - cur[1]) / DEG;
      if (amp >= aMin && amp <= aMax) to = c;
    }
    if (!to) {      // (only with unusual params) step toward the centre
      const amp = this._range([aMin, aMax]) * DEG, d = Math.hypot(cur[0] - centre[0], cur[1] - centre[1]);
      const ang = d > 1e-6 ? Math.atan2(centre[1] - cur[1], centre[0] - cur[0]) : 2 * Math.PI * this.rng();
      to = [cur[0] + amp * Math.cos(ang), cur[1] + amp * Math.sin(ang)];
    }
    const amp = Math.hypot(to[0] - cur[0], to[1] - cur[1]) / DEG;
    // rise time grows with the amplitude (main sequence); damping from the overshoot
    const rise = clamp(G.riseMs[0] + G.riseMsPerDeg * (amp - aMin), G.riseMs[0], G.riseMs[1]) / 1000;
    const lnO = Math.log(clamp(G.overshoot, 0.001, 0.5));
    const zeta = -lnO / Math.sqrt(Math.PI * Math.PI + lnO * lnO);
    const wd = (Math.PI - Math.acos(zeta)) / rise;
    const sac = { zeta, wn: wd / Math.sqrt(1 - zeta * zeta) };
    sac.settle = rise + 5 / (zeta * sac.wn);
    // start from where the saccade part of the gaze is now (a saccade may interrupt the previous one's settling)
    g.from = [g.yaw - g.drift[0], g.pitch - g.drift[1]];
    g.to = to;
    g.t0 = tStart;
    g.sac = sac;
    g.count++;
    const coupled = g.coupled;
    g.coupled = false;
    g.next = this._saccadeGap() + (tStart - this.time);
    // some larger saccades bring a blink with them (glances: their own chance)
    const S = this.blinkState, P = this.params.blink;
    const rb = blinkChance === null ? this.rng() : this.rngGlance();      // always drawn (same stream order at any frame rate)
    if (!coupled && amp >= P.saccadeBlinkDeg && !S.events.some((e) => e.end > tStart) && tStart - S.lastStart > 1.5
      && rb < (blinkChance === null ? P.withSaccade : blinkChance)) {
      this._startBlink(tStart, false);
      S.next = this._blinkGap() + (tStart - this.time);
      if (blinkChance !== null) this.glance.blinks++;
    }
  }

  // ---------------------------------------------------------------- glances
  /** A point near `c` (radians) inside half the fixational ellipse: where a glance lands. */
  _near(c) {
    const G = this.params.gaze, r = this.rngGlance;
    const ang = 2 * Math.PI * r(), rad = 0.5 * Math.sqrt(r());
    return [c[0] + G.spreadDeg[0] * DEG * rad * Math.cos(ang), c[1] + G.spreadDeg[1] * DEG * rad * Math.sin(ang)];
  }

  _startGlance() {
    const GL = this.params.glance, gl = this.glance, r = this.rngGlance;
    const amp = (GL.ampDeg[0] + (GL.ampDeg[1] - GL.ampDeg[0]) * r()) * DEG;
    const elev = (-GL.upShare + (1 + GL.upShare) * r()) * GL.elevDeg * DEG;      // > 0: below the rest gaze
    const side = r() < 0.5 ? -1 : 1;
    gl.target = [side * amp * Math.cos(elev), amp * Math.sin(elev)];
    gl.active = true;
    gl.until = this.time + GL.hold[0] + (GL.hold[1] - GL.hold[0]) * r();
    gl.count++;
    this._startSaccade(this._near(gl.target), GL.blinkOut);
  }

  _endGlance() {
    const GL = this.params.glance, gl = this.glance, r = this.rngGlance;
    gl.active = false;
    gl.target = [0, 0];
    gl.next = GL.gapMin + (GL.gapMax - GL.gapMin) * r();
    this._startSaccade(this._near(gl.target), GL.blinkBack);
  }

  _updateGlance(dt) {
    const GL = this.params.glance, gl = this.glance;
    const on = GL.enabled && this.params.gaze.saccades && !this.lookTarget;
    // a glance's jump or return waits until the last saccade has landed (0.2 s after its start)
    const settled = this.time - this.gaze.t0 >= 0.2;
    if (gl.active && (!on || (this.time >= gl.until && settled))) this._endGlance();
    if (on && !gl.active) {
      gl.next -= dt;
      if (gl.next <= 0 && settled) this._startGlance();
    }
    // the head turns its share of the way (first-order lag); the eyes compensate it (_apply, VOR)
    const k = 1 - Math.exp(-dt / Math.max(GL.headTau, 1e-3));
    gl.head[0] += (gl.target[0] * GL.headShare - gl.head[0]) * k;
    gl.head[1] += (gl.target[1] * GL.headShare - gl.head[1]) * k;
  }

  // ---------------------------------------------------------------- attention (looking around at the scenery)
  /** Begin a gaze move to goal (radians [yaw, pitch] from the camera direction): the eyes now, the head plan a beat
   *  later; both start from the current position and velocity. Returns the time until the move is complete. */
  _attendMove(goal, t = this.time) {
    const P = this.params.attend, at = this.attend, r = this.rngAttend;
    const gAmp = Math.hypot(goal[0] - at.G[0], goal[1] - at.G[1]) / DEG;
    const gDur = P.eyeDur[0] + P.eyeDur[1] * gAmp;
    // the head takes a share that grows with the size of the gaze shift (small ones are the eyes' business)
    const mag = Math.hypot(goal[0], goal[1]) / DEG;
    const f = P.headShareMin + (P.headShare - P.headShareMin) * smoother((mag - P.headFromDeg) / (P.headToDeg - P.headFromDeg));
    const ht = [clamp(goal[0] * f, -P.headYawMaxDeg * DEG, P.headYawMaxDeg * DEG),
      clamp(goal[1] * f, -P.headPitchMaxDeg[0] * DEG, P.headPitchMaxDeg[1] * DEG)];
    const hAmp = Math.hypot(ht[0] - at.qH[0].x1, ht[1] - at.qH[1].x1) / DEG;
    const jit = 1 + P.headJitter * (2 * r() - 1);
    const hDur = (P.headDur[0] + P.headDur[1] * hAmp) * jit;
    const lag = P.eyeLag[0] + P.eyeLag[1] * r();
    for (let i = 0; i < 2; i++) {
      at.qG[i].retarget(t, goal[i], gDur);
      at.qH[i].retarget(t, ht[i], hDur, lag);
    }
    at.count++;
    const S = this.blinkState;
    const rb = r();       // always drawn: the attention stream must not depend on what the blink stream happens to be doing
    if (gAmp >= P.blinkMinDeg && !S.events.some((e) => e.end > t) && t - S.lastStart > 1.2 && rb < P.blinkChance) {
      this._startBlink(t + 0.05, false);
      S.next = this._blinkGap() + (t - this.time);
    }
    return Math.max(gDur, lag + hDur + 0.25);
  }

  _updateAttend(dt) {
    const P = this.params.attend, at = this.attend, r = this.rngAttend, t = this.time;
    const on = P.enabled && !this.lookTarget;
    const range = ([a, b]) => a + (b - a) * r();
    if (on) {
      if (t >= at.next) {
        const ts = at.next;            // the scheduled instant: moves start there (between frames), so timing does not depend on the frame rate
        if (!at.away || r() >= P.returnChance) {
          // a new point to take in: mostly small shifts near the camera, sometimes medium, rarely a large turn
          const u = r(), j = P.jitterDeg;
          let goal, hold = range(P.hold);
          if (u < P.classes.small) {
            const sp = P.smallSpanDeg;
            goal = [(2 * r() - 1) * sp[0] * DEG, ((2 * r() - 1) * sp[1] + sp[2]) * DEG];
            if (Math.abs(goal[0]) < 4 * DEG) goal[0] += Math.sign(goal[0] || 1) * 4 * DEG;      // a real shift, not a twitch
            at.size = 'small'; hold = range(P.smallHold);
          } else if (u < P.classes.small + P.classes.medium) {
            goal = [(r() < 0.5 ? -1 : 1) * range(P.mediumYawDeg) * DEG, range(P.mediumPitchDeg) * DEG];
            at.size = 'medium';
          } else {
            let k = Math.floor(r() * P.targets.length);
            if (k === at.last) k = (k + 1) % P.targets.length;     // not the same point twice in a row
            at.last = k;
            const tg = P.targets[k];
            goal = [(tg[0] + (2 * r() - 1) * j) * DEG, (tg[1] + (2 * r() - 1) * j * 0.6) * DEG];
            at.size = 'large';
          }
          at.away = true;
          at.next = ts + this._attendMove(goal, ts) + hold;
        } else {
          at.away = false; at.size = 'home';
          at.next = ts + this._attendMove([0, 0], ts) + range(P.camHold);
        }
      }
    } else if (at.away) {
      // a look target (or a disabled layer) takes over: the move back to the camera starts from where the gaze is now
      at.away = false; at.size = 'home';
      this._attendMove([0, 0]);
    }
    if (!on) at.next = Math.max(at.next, t + 1.5);       // the schedule resumes 1.5 s after the layer is back on
    for (let i = 0; i < 2; i++) {      // (follower parameters are tunable at run time)
      at.fH[i].w = P.headW; at.fH[i].zeta = P.headZeta;
      for (const [f, q] of [[at.fN[i], P.neck]]) { f.tau1 = q.tau1; f.w = q.w; f.zeta = q.zeta; }
    }
    at.fC.tau1 = P.chest.tau1; at.fC.w = P.chest.w; at.fC.zeta = P.chest.zeta;
    // the head in space = the plan through a lightly damped filter; neck and chest follow the head with their own lags
    // (distal-to-proximal stagger). The chain is integrated in fixed sub-steps with the plan sampled at each one, so
    // the result does not depend on the frame rate.
    const n = substeps(dt), h = dt / n;
    for (let k = 0; k < n; k++) {
      const ts = t - dt + (k + 1) * h;
      for (let i = 0; i < 2; i++) {
        at.fH[i].once(at.qH[i].at(ts)[0], h);
        at.fN[i].once((i ? P.neckPitchShare : P.neckShare) * at.fH[i].x, h);
      }
      at.fC.once(P.chestShare * at.fH[0].x, h);
    }
    for (let i = 0; i < 2; i++) {
      at.G[i] = at.qG[i].at(t)[0];
      at.H[i] = at.fH[i].x; at.Hv[i] = at.fH[i].v; at.neck[i] = at.fN[i].x;
    }
    at.chest = at.fC.x;
    // a turn tilts the head toward the side it turns to, and a little more while it is moving
    at.roll = -(P.rollPerYaw * at.H[0] + P.rollPerVel * at.Hv[0]);
  }

  // ---------------------------------------------------------------- postural sway
  _updatePosture() {
    const P = this.params.posture, ps = this.posture, t = this.time, tau = 2 * Math.PI;
    const [w1, w2, w3] = P.weights;
    const norm = Math.sqrt((w1 * w1 + w2 * w2) / 2 + w3 * w3) || 1;
    const axis = (i, periods, rmsMM) => {
      // two incommensurate sines + smooth noise (a function of time only: no per-frame randomness)
      const v = w1 * Math.sin(tau * t / periods[0] + ps.ph[2 * i]) + w2 * Math.sin(tau * t / periods[1] + ps.ph[2 * i + 1])
        + w3 * smoothNoise(t, P.noisePeriod, this._key + 17 * (i + 1));
      return (rmsMM / 1000) * v / norm;
    };
    ps.ap = axis(0, P.periods.ap, P.apMM);      // m at eye height, > 0 forward (toward the camera)
    ps.ml = axis(1, P.periods.ml, P.mlMM);      // > 0 toward Kyle's left
    const h = Math.max(0.5, this.eyeMid.y - this.rootHeight);
    ps.pitch = Math.atan(ps.ap / h);            // > 0: the top leans forward
    ps.roll = -Math.atan(ps.ml / h);            // roll > 0 tilts the top toward Kyle's right
  }

  _updateGaze(dt) {
    const G = this.params.gaze, g = this.gaze;
    if (G.saccades) {
      if (g.next <= 0) this._startSaccade(null, null, this.time + g.next);
    } else {
      g.to = [0, 0]; g.from = [0, 0]; g.sac = null;
    }
    let y = g.to[0], p = g.to[1];
    if (g.sac) {
      const t = this.time - g.t0;
      if (t < g.sac.settle) {
        const h = saccadeResidual(t, g.sac);
        y += (g.from[0] - g.to[0]) * h;
        p += (g.from[1] - g.to[1]) * h;
      } else g.sac = null;
    }
    // slow drift (smooth noise of time, characteristic period ~ 2 driftTau; a function of time only): pitch drifts less than yaw
    const sd = (G.saccades ? G.driftDeg : 0) * DEG, per = Math.max(G.driftTau, 0.1) * 2;
    g.drift[0] = sd * smoothNoise(this.time, per, this._key + 5);
    g.drift[1] = 0.7 * sd * smoothNoise(this.time, per, this._key + 6);
    g.yaw = y + g.drift[0];
    g.pitch = p + g.drift[1];
  }

  _updateSway() {
    const t = this.time, P = this.params.sway, ph = this.sway.ph, tau = 2 * Math.PI, D = P.drift;
    const dr = (k, deg) => (D ? deg * DEG * smoothNoise(t, D.period, this._key + 31 + k) : 0);
    this.sway.yaw = P.yawDeg * DEG * (0.6 * Math.sin(tau * t / 9.7 + ph[0]) + 0.4 * Math.sin(tau * t / 15.3 + ph[1])) + dr(0, D?.yawDeg);
    this.sway.pitch = P.pitchDeg * DEG * (0.6 * Math.sin(tau * t / 11.9 + ph[2]) + 0.4 * Math.sin(tau * t / 7.1 + ph[3])) + dr(1, D?.pitchDeg);
    this.sway.roll = P.rollDeg * DEG * (0.6 * Math.sin(tau * t / 13.3 + ph[4]) + 0.4 * Math.sin(tau * t / 8.3 + ph[5])) + dr(2, D?.rollDeg);
  }

  /** Yaw / pitch (radians, from the rest gaze) of a world target as seen from the eyes; [0, 0] for null. */
  _gazeAngles(target) {
    if (!target) return [0, 0];
    const d = this.root.worldToLocal(this._v.copy(target)).sub(this.eyeMid);
    return [wrapPi(Math.atan2(d.x, d.z) - this.restYaw), Math.atan2(-d.y, Math.hypot(d.x, d.z)) - this.restPitch];
  }

  _updateLook(dt) {
    const L = this.params.look;
    const [yaw, pitch] = this._gazeAngles(this.lookTarget);
    const hy = clamp(yaw * L.headShare, -L.headYawDeg * DEG, L.headYawDeg * DEG);
    const hp = clamp(pitch * L.headShare, -L.headPitchDeg * DEG, L.headPitchDeg * DEG);
    const ey = clamp(yaw - hy, -L.eyeYawDeg * DEG, L.eyeYawDeg * DEG);
    const ep = clamp(pitch - hp, -L.eyePitchDeg * DEG, L.eyePitchDeg * DEG);
    const f = this._lookF, st = this.look;
    for (const k of ['hy', 'hp']) { f[k].tau1 = L.headLag; f[k].w = L.headW; }      // (tunable at run time)
    for (const k of ['ey', 'ep']) { f[k].tau1 = L.eyeLag; f[k].w = L.eyeW; }
    st.headYaw = f.hy.step(hy, dt); st.headPitch = f.hp.step(hp, dt);
    st.eyeYaw = f.ey.step(ey, dt); st.eyePitch = f.ep.step(ep, dt);
  }

  // ---------------------------------------------------------------- posing
  /** Set a bone to rest * (model-space rotation qModel, expressed in the bone's rest frame). */
  _rotateQ(o, qModel) {
    const r = this.rest.get(o);
    this._q2.copy(r.wqInv).multiply(qModel).multiply(r.wq);
    o.quaternion.copy(r.q).multiply(this._q2);
  }

  _rotate(o, pitch, yaw, roll) {
    this._e.set(pitch, yaw, roll, 'YXZ');
    this._rotateQ(o, this._q.setFromEuler(this._e));
  }

  _apply() {
    const b = this.bones, P = this.params.breath, v = this.breath.value, ps = this.posture;
    // postural sway: the whole body leans about the root (the ankles)
    if (b.root) this._rotate(b.root, ps.pitch, 0, ps.roll);
    const ext = P.chestExtensionDeg * DEG * v;
    // attention: the head's share of the gaze turn is spread over chest, neck and head
    const AP = this.params.attend, at = this.attend;
    // (round 8: the neck and chest are followers of the head, so they lag it; the head's local rotation is what is left of
    // the planned head orientation H, so H is exact in space and the eyes can subtract it)
    const chestYaw = at.chest, neckYaw = at.neck[0], neckPitch = at.neck[1];
    const headYawA = at.H[0] - chestYaw - neckYaw, headPitchA = at.H[1] - neckPitch;
    if (b.chest) {
      this._rotate(b.chest, -ext, chestYaw, 0);       // extension: the top of the chest tips back a fraction of a degree
      this._scaleChest(1 + P.chestSide * v, 1 + P.chestForward * v);
      // the bust rises with the breath (neck, head, shoulders and arms ride on the chest)
      if (this.bustUp) b.chest.position.copy(this.rest.get(b.chest).p).addScaledVector(this.bustUp, P.bustLift * v);
    }
    for (const side of ['L', 'R']) {
      const sh = b[`shoulder${side}`], g = this.shoulder[side];
      if (!sh || !g) continue;
      // the shoulder girdle rises: the bone turns about its inner end (sternoclavicular joint), lifting the outer end
      const roll = g.sign * Math.atan((P.shoulderRise * v) / g.length);
      this._rotate(sh, 0, 0, roll);
      if (g.arm && P.armsHang) {
        // The arm hangs from the shoulder joint: it rises with it but keeps its rest orientation, instead of
        // swinging out about the sternum. Its model-space rotation is that of its parents (chest extension x
        // shoulder roll, as composed by _rotateQ) undone.
        this._e.set(0, 0, roll, 'YXZ');
        const qNet = this._q5.setFromEuler(this._e);
        if (g.underChest) { this._e.set(-ext, 0, 0, 'YXZ'); qNet.premultiply(this._q6.setFromEuler(this._e)); }
        this._rotateQ(g.arm, qNet.invert());
      }
    }
    if (b.neck) this._rotate(b.neck, ext * P.neckCounter + neckPitch, neckYaw, 0);   // undoes most of the chest extension
    const sw = this.sway, lk = this.look, gz = this.gaze, gh = this.glance.head;
    if (b.head) this._rotate(b.head, sw.pitch + lk.headPitch + gh[1] + headPitchA, sw.yaw + lk.headYaw + gh[0] + headYawA, sw.roll + at.roll);
    // eyes: the look offset plus the fixational saccades / drift / glances, minus the head's idle rotation (sway,
    // the glance's head share, the body's lean, the breath's tip: vestibulo-ocular reflex, the gaze stays put)
    // (attention: the eyes' share of the gaze move = gaze - head, so the net gaze lands on the target)
    const eyePitch = lk.eyePitch + gz.pitch + softClamp(at.G[1] - at.H[1], AP.eyePitchMaxDeg * DEG);
    const eyeYaw = lk.eyeYaw + gz.yaw + softClamp(at.G[0] - at.H[0], AP.eyeYawMaxDeg * DEG);
    this._e.set(eyePitch, eyeYaw, 0, 'YXZ');
    const qLook = this._q3.setFromEuler(this._e);
    const qEye = this._q4;
    const vor = this.params.sway.vor;
    const compPitch = sw.pitch + gh[1] + ps.pitch - (1 - P.neckCounter) * ext;
    if (vor) {
      this._e.set(compPitch, sw.yaw + gh[0], sw.roll + ps.roll + at.roll, 'YXZ');
      qEye.setFromEuler(this._e).invert().premultiply(qLook);
    } else qEye.copy(qLook);
    if (b.eyeL) this._rotateQ(b.eyeL, qEye);
    if (b.eyeR) this._rotateQ(b.eyeR, qEye);
    // lid-follow: looking down, the upper lids come down with the eyes (a closure offset on the blink weight,
    // in proportion to the lid's own travel), so no sclera shows above the iris; the blink still closes fully
    const G = this.params.gaze;
    const dn = (eyePitch - (vor ? compPitch : 0)) / DEG, kw = 0.6;       // smooth max(0, x): no kink in the lid at level gaze
    const down = Math.max(0, 0.5 * (dn + Math.sqrt(dn * dn + kw * kw)) - 0.5 * kw);
    const lid = clamp((G.lidFollow * down) / this.lidTravelDeg, 0, G.lidFollowMax);
    this.blinkState.lidOffset = lid;
    const wL = lid + (1 - lid) * this.blinkState.L, wR = lid + (1 - lid) * this.blinkState.R;
    for (const m of this.morphs.blinkL) m.mesh.morphTargetInfluences[m.index] = wL;
    for (const m of this.morphs.blinkR) m.mesh.morphTargetInfluences[m.index] = wR;
    for (const m of this.morphs.blinkLMid) m.mesh.morphTargetInfluences[m.index] = 4 * wL * (1 - wL);
    for (const m of this.morphs.blinkRMid) m.mesh.morphTargetInfluences[m.index] = 4 * wR * (1 - wR);
    if (this.eyeMaterials.length) {
      // the painted lid shadow follows the deliberate look only: fixational movements and the idle glances (up to
      // ~7 deg) stay within its margin (fading it there brightened the sclera visibly at each glance)
      const off = Math.hypot(lk.eyeYaw, lk.eyePitch) / DEG;          // degrees away from the rest gaze
      const ao = clamp(1 - off / 10, 0.25, 1);
      for (const m of this.eyeMaterials) m.aoMapIntensity = (m.userData.kmAoRest ?? 1) * ao;
    }
  }

  _scaleChest(side, fwd) {
    const c = this.bones.chest, ax = this.chestAxes;
    if (!ax) return;
    const s = [1, 1, 1];
    s[ax.side] = side; s[ax.fwd] = fwd;
    c.scale.copy(this.rest.get(c).s).multiply(this._s.set(s[0], s[1], s[2]));
    // children: scale by diag(R^T S^-1 R), R = child's rest rotation in the chest frame (shear < 0.1 %)
    for (const { obj, m } of this.chestChildren) {
      const d = [0, 1, 2].map((i) => m[i * 3] ** 2 / s[0] + m[i * 3 + 1] ** 2 / s[1] + m[i * 3 + 2] ** 2 / s[2]);
      obj.scale.copy(this.rest.get(obj).s).multiply(this._s.set(d[0], d[1], d[2]));
    }
  }
}

// ==================================================================== web contract
/** First value of an extras key on the GLB: scene extras, then the shallowest node carrying it. Values
 *  stored as JSON strings (Blender custom properties set from json.dumps) are parsed. */
export function readExtra(gltf, key) {
  const root = gltf.scene || gltf;
  let found = root.userData?.[key];
  if (found === undefined) {
    let depth = Infinity;
    root.traverse((o) => {
      if (o.userData?.[key] === undefined) return;
      let d = 0; for (let p = o; p && p !== root; p = p.parent) d++;
      if (d < depth) { depth = d; found = o.userData[key]; }
    });
  }
  if (typeof found === 'string') {
    try { found = JSON.parse(found); } catch { console.warn(`KyleCharacter: extras ${key} is not JSON: ${found}`); found = undefined; }
  }
  return found ?? undefined;
}

// The environment light balance the character was calibrated under (common.ENV_LIGHT_GAIN), for a GLB without
// env_light_gain extras (the ?noenv sky snapshot's gain).
export const LIGHT_FALLBACK = { env_light_gain: [1.2, 2.14, 1.3] };
// Alpha cut-off overrides for MASK materials (never raised above the GLB's own cut-off). Mip-mapped strand
// alpha erodes thin hair at 0.5 (stringy, see-through fringe); like the environment's foliage, a lower
// cut-off keeps the coverage the Cycles renders show. The calibrated hair look depends on this value.
export const ALPHA_CUTOFF = { [MATERIALS.hair]: 0.3 };
// MASK materials made of strands much thinner than a pixel at the viewing distance (lashes): rendered as
// coverage, not cut out (see coverageGLSL).
export const COVERAGE_MATERIALS = [MATERIALS.lashes];

// Lashes are clumps of 0.08-0.11 mm strands on ~1 mm cards (an atlas slot each, head.py lash_texture): at the
// photo framing a card spans ~2 px and its slot is minified ~30x, so the mip-mapped alpha is the strands'
// coverage of each pixel (0.0-0.6), which an alpha test (0.35-0.5) discards entirely. Here the minified alpha is
// used as coverage (alpha-blended, so it needs no MSAA), and up close (texture magnified) the strands keep a
// crisp, anti-aliased edge at the glTF cut-off.
// Coverage blends like light (a camera pixel half covered by a black strand gets half the light) only in linear
// light: the lens path draws into an sRGB render target, which blends in linear. Straight to the canvas (?nolens,
// ?noenv, the early frame before the environment) the blend acts on sRGB-encoded values, where the same coverage
// darkens far more (measured: a lash transmission of 0.42 in the lens path read 0.23 on the canvas, so the lashes
// looked like eyeliner there when they were right in the lens view). There the coverage is converted so that both
// paths agree: 1 - (1 - a)^(1/2.2), exact for a near-black strand.
function coverageGLSL(cut) {
  return /* glsl */`
  #ifdef USE_MAP
    vec2 kmTexel = vMapUv * vec2( textureSize( map, 0 ) );
    float kmLod = 0.5 * log2( max( max( dot( dFdx( kmTexel ), dFdx( kmTexel ) ), dot( dFdy( kmTexel ), dFdy( kmTexel ) ) ), 1e-8 ) );
  #else
    float kmLod = 1.0;
  #endif
    float kmEdge = clamp( ( diffuseColor.a - ${cut.toFixed(4)} ) / max( fwidth( diffuseColor.a ), 1e-4 ) + 0.5, 0.0, 1.0 );
    diffuseColor.a = mix( kmEdge, diffuseColor.a, smoothstep( -0.5, 0.5, kmLod ) );
    if ( linearToOutputTexel( vec4( 0.5 ) ).r > 0.6 ) diffuseColor.a = 1.0 - pow( max( 1.0 - diffuseColor.a, 0.0 ), 1.0 / 2.2 );
    if ( diffuseColor.a < 0.004 ) discard;`;
}

function setupCoverage(m) {
  const cut = m.alphaTest > 0 ? m.alphaTest : 0.5;
  m.userData.kmCoverage = { cut };
  m.alphaTest = 0;
  m.alphaToCoverage = false;
  m.transparent = true;       // the only blended character material: drawn after the opaque pass, nothing to sort against
  m.depthWrite = false;
  m.forceSinglePass = true;   // a thin card: no back/front ordering needed
  const prev = m.onBeforeCompile;
  m.onBeforeCompile = (shader, r) => {
    if (prev && prev !== THREE.Material.prototype.onBeforeCompile) prev.call(m, shader, r);
    shader.fragmentShader = shader.fragmentShader.replace('#include <alphatest_fragment>', coverageGLSL(cut));
  };
  m.customProgramCacheKey = () => `km-coverage-${cut}`;
}

/** Diffuse radiance of a white, camera-facing (+Z model) Lambertian surface under an IBL (three.js's own
 *  irradiance, so it checks exactly what the materials receive). null if float targets are unavailable. */
function measureFrontIrradiance(renderer, ibl, facing) {
  if (!renderer || !ibl || !renderer.extensions.has('EXT_color_buffer_float')) return null;
  const scene = new THREE.Scene();
  const mat = new THREE.MeshPhysicalMaterial({ color: 0xffffff, roughness: 1, metalness: 0, specularIntensity: 0, envMap: ibl });
  const quad = new THREE.Mesh(new THREE.PlaneGeometry(1, 1), mat);
  quad.lookAt(facing);
  scene.add(quad);
  const cam = new THREE.PerspectiveCamera(20, 1, 0.1, 10);
  cam.position.copy(facing).multiplyScalar(3);
  cam.lookAt(0, 0, 0);
  const rt = new THREE.WebGLRenderTarget(4, 4, { type: THREE.FloatType, depthBuffer: false });
  const prevTarget = renderer.getRenderTarget();
  const buf = new Float32Array(4 * 4 * 4);
  try {
    renderer.setRenderTarget(rt);
    renderer.render(scene, cam);
    renderer.readRenderTargetPixels(rt, 1, 1, 1, 1, buf);
  } finally {
    renderer.setRenderTarget(prevTarget);
    rt.dispose(); mat.dispose(); quad.geometry.dispose();
  }
  return [buf[0], buf[1], buf[2]];
}

/**
 * Make a loaded character GLB render as calibrated. Call once, after loading and before the first frame.
 *
 * 1. Subject light (kylemodel README, "Lighting convention"): every character material gets its own
 *    environment map, the environment's sky light x the GLB's `subject_gain` (extras), so that a surface
 *    facing the camera receives irradiance 1, as the phone exposed Kyle; the scenery keeps the environment's
 *    light. The character was calibrated under the environment light balance `env_light_gain` (extras): if
 *    the loaded environment applies another gain (`environmentGain`, its dome's `environment_gain`), the
 *    multiplier is corrected by env_light_gain / environmentGain (with a console warning). The resulting
 *    light is then measured (a white camera-facing surface must read 1 +- 4 %); any other change of the
 *    environment's light (sky texture, Earth's shadow, zenith, ground) is reported with a warning.
 * 2. Alpha: glTF MASK materials get alpha-to-coverage (anti-aliased cut-outs on the MSAA canvas / lens
 *    target), the hair cards a lower cut-off (web_contract.alpha_cutoff, else ALPHA_CUTOFF; a no-op once the
 *    GLB's material carries it), and the lashes are drawn as coverage (coverageGLSL), not cut out: the
 *    materials the GLB's scene extras `web_contract` list as `coverage_materials`, else COVERAGE_MATERIALS.
 * 3. Anisotropic filtering on colour and normal maps.
 *
 * May be called again (e.g. when the environment replaces its sky snapshot): only the light changes.
 *
 * @param {{scene: THREE.Object3D}} gltf  GLTFLoader result
 * @param {object} opts
 * @param {THREE.WebGLRenderer} opts.renderer
 * @param {(mult: number[]) => (THREE.Texture | Promise<THREE.Texture>)} opts.makeIBL
 *   PMREM texture of the environment's sky light x a per-channel multiplier (environment.js `makeIBL`; for a
 *   scene without the environment, the same sky snapshot, see main.js noEnvLighting)
 * @param {number[]} [opts.environmentGain]  light gain the loaded environment applies to its sky (unknown: assumed
 *   to be the calibration's)
 * @param {number} [opts.anisotropy=8]
 * @param {boolean} [opts.checkLight=true]  measure the subject light (one 4x4 render)
 * @param {Object<string, number>} [opts.alphaCutoff]  cut-off overrides by material name (default: the GLB's
 *   web_contract.alpha_cutoff, else ALPHA_CUTOFF; never raised above the material's own cut-off)
 * @param {string[]} [opts.coverageMaterials]  MASK materials drawn as coverage instead (default: the GLB's
 *   web_contract.coverage_materials, else COVERAGE_MATERIALS; pass [] to cut the lashes out too, e.g. with
 *   alphaCutoff { Lashes: 0.02 }: the whole card then shows as a solid band)
 * @returns {Promise<{subjectGain: number[], calibrated: boolean, envLightGain: number[], environmentGain: number[],
 *   multiplier: number[], frontIrradiance: number[]|null, ibl: THREE.Texture, materials: number, warnings: string[],
 *   contract: object|null, coverageMaterials: string[], alphaCutoff: Object<string, number>}>}
 *   calibrated: the GLB declares subject_gain (otherwise it is lit by the environment's own light, unchecked);
 *   contract: the GLB's web_contract extras (null when it has none)
 */
export async function prepareCharacter(gltf, {
  renderer, makeIBL, environmentGain, anisotropy = 8, checkLight = true,
  alphaCutoff: cutoffOpt, coverageMaterials: coverageOpt,
} = {}) {
  const root = gltf.scene || gltf;
  const warnings = [];
  const warn = (msg) => { warnings.push(msg); console.warn(`KyleCharacter: ${msg}`); };
  // the GLB's web contract (scene extras web_contract: {prepare, subject_light, coverage_materials, alpha_cutoff});
  // what it lacks comes from the constants above; explicit options win over both
  const contract = readExtra(gltf, 'web_contract') ?? null;
  const isNames = (a) => Array.isArray(a) && a.every((x) => typeof x === 'string');
  const isCutoffs = (o) => !!o && typeof o === 'object' && !Array.isArray(o) && Object.values(o).every((x) => typeof x === 'number' && x > 0 && x < 1);
  let contractCoverage = null, contractCutoff = null;
  if (contract !== null) {
    if (typeof contract !== 'object' || Array.isArray(contract)) warn(`extras web_contract is not an object (${JSON.stringify(contract)}): ignored`);
    else {
      if (contract.coverage_materials !== undefined) {
        if (isNames(contract.coverage_materials)) contractCoverage = contract.coverage_materials.slice();
        else warn(`web_contract.coverage_materials is not a list of material names: using ${JSON.stringify(COVERAGE_MATERIALS)}`);
      }
      if (contract.alpha_cutoff !== undefined) {
        if (isCutoffs(contract.alpha_cutoff)) contractCutoff = { ...contract.alpha_cutoff };
        else warn(`web_contract.alpha_cutoff is not {material: cut-off in (0, 1)}: using ${JSON.stringify(ALPHA_CUTOFF)}`);
      }
    }
  }
  const coverageMaterials = isNames(coverageOpt) ? coverageOpt : (contractCoverage ?? COVERAGE_MATERIALS);
  const alphaCutoff = isCutoffs(cutoffOpt) ? cutoffOpt : (contractCutoff ?? ALPHA_CUTOFF);
  const vec3 = (v, fb) => (Array.isArray(v) && v.length >= 3 && v.every((x) => Number.isFinite(+x) && +x > 0) ? v.slice(0, 3).map(Number) : fb);
  const fmt = (v) => `[${v.map((x) => x.toFixed(3)).join(', ')}]`;
  // A GLB without subject_gain (e.g. web/placeholder.glb) is not calibrated under the subject light: it gets the
  // environment's own light (gain 1), no correction and no light check, as before prepare() existed.
  const declared = vec3(readExtra(gltf, 'subject_gain'), null);
  const sg = declared || [1, 1, 1];
  const envGain = vec3(environmentGain, null);
  const calibratedUnder = declared && vec3(readExtra(gltf, 'env_light_gain'), null);
  const envLightGain = calibratedUnder || envGain || LIGHT_FALLBACK.env_light_gain;
  const eg = envGain || envLightGain;
  const multiplier = sg.map((g, i) => (g * envLightGain[i]) / eg[i]);
  if (calibratedUnder && envGain && envGain.some((g, i) => Math.abs(g / envLightGain[i] - 1) > 0.005)) {
    warn(`the environment's light gain ${fmt(envGain)} differs from the one the character was calibrated under `
      + `${fmt(envLightGain)}; the subject light is corrected by their ratio`);
  }

  // 1. subject light
  let ibl = null, n = 0;
  if (makeIBL) ibl = await makeIBL(multiplier);
  if (!ibl) warn('no environment light to build the subject light from: the character will render unlit by its calibration');
  // 2. alpha, 3. anisotropy (each material once; the Eye material is shared by both eyes)
  const maxAniso = renderer ? renderer.capabilities.getMaxAnisotropy() : 1;
  const seen = new Set();
  root.traverse((o) => {
    if (!o.isMesh) return;
    for (const m of Array.isArray(o.material) ? o.material : [o.material]) {
      if (!m) continue;
      if (ibl) { m.envMap = ibl; m.envMapIntensity = 1; }
      n++;
      if (seen.has(m)) continue;
      seen.add(m);
      if (m.alphaTest > 0) {
        if (coverageMaterials.includes(m.name)) setupCoverage(m);
        else {
          m.alphaToCoverage = true;
          if (alphaCutoff[m.name] !== undefined) m.alphaTest = Math.min(m.alphaTest, alphaCutoff[m.name]);
        }
      }
      for (const key of ['map', 'normalMap']) if (m[key]) m[key].anisotropy = Math.min(anisotropy, maxAniso);
      m.needsUpdate = true;
    }
  });

  // the light check: a white surface facing the camera must receive irradiance 1 under the subject light
  let frontIrradiance = null;
  if (checkLight && declared && ibl && renderer) {
    try {
      const facing = new THREE.Vector3(0, 0, 1).applyQuaternion(root.getWorldQuaternion(new THREE.Quaternion()));
      frontIrradiance = measureFrontIrradiance(renderer, ibl, facing);
    } catch (err) { warn(`subject light check failed (${err.message})`); }
    if (frontIrradiance && frontIrradiance.some((e) => !(Math.abs(e - 1) <= 0.04))) {
      warn(`the subject light gives a camera-facing surface irradiance ${fmt(frontIrradiance)}, not 1 (+-4 %): the `
        + 'environment\'s sky light is not the one the character was calibrated under; colours will be off');
    }
  }
  return {
    subjectGain: sg, calibrated: !!declared, envLightGain, environmentGain: eg, multiplier, frontIrradiance, ibl, materials: n, warnings,
    contract: contract !== null && typeof contract === 'object' && !Array.isArray(contract) ? contract : null,
    coverageMaterials: coverageMaterials.slice(), alphaCutoff: { ...alphaCutoff },
  };
}
