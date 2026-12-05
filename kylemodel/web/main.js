// Kyle viewer: the 3D likeness of Kyle standing in the sunset environment, at the spot and
// through the camera of the reference photo, with a procedural idle (breathing, blinks, small eye movements,
// occasional glances, postural sway).
//
// URL parameters:
//   (none)          environment + character at photo_origin_world, the photo camera (0.8 deg pitch), subtle
//                   pointer look-around (+-6 deg yaw, +-2.5 deg pitch; drag on touch screens), the environment's lens
//   ?noenv          character only, lit by textures/env_sky_light_equirect.png x the GLB's env_light_gain, dark mauve backdrop
//   ?inspect        OrbitControls around the eyes (with or without the environment)
//   ?capture=<name> photo framing at 1086x1448, pixel ratio 1, idle frozen (eyes open at the rest gaze, breath at rest), POSTed to the
//                   dev server (web/serve.mjs) which writes kylemodel/previews/<name>.png; + ?alpha (with ?noenv): transparent
//   ?model=<url>    character GLB (default ../kylemodel.glb; while that is missing the live view falls back to
//                   ./placeholder.glb (npm run placeholder) with a status note; ?capture never falls back, it fails)
//   ?env=<url>      environment GLB (default ../../sunset-environment/sunset-environment.glb)
//   ?debug          fps / draw calls / triangles     ?nolens ?nohaze   as in the environment viewer
//   ?seed=<n>       deterministic idle (blink/breath/sway randomness)
//   ?skytint=<id|hex>  (round 10) the sky's colour at start (SKY_TINT_ARG below; also with ?capture); ?tintkyle= ?tintscene=
//                   (0-2, default 1) how strongly the light on Kyle / on the scenery takes the new sky's hue (SKY_TINT_LIGHT)
//   ?subjectsoften=<s>  the lens's optical softness on Kyle (default SUBJECT_SOFTEN below; lens_soften units)
//   ?subjectveil=<v>    the share of the lens's veiling glare Kyle keeps (default SUBJECT_VEIL below; 0-1)
//   ?subjectrim=<px>    the rim of Kyle's outline that takes the scenery's softness (default SUBJECT_RIM below; CSS px, 0 = off)
//   ?breeze=<gain>  (round 11) the light breeze in Kyle's hair and the hoodie's drawstrings (breeze.js), 0-3, default 1;
//                   ?nobreeze turns it off; never under ?capture (the calibration stills stay bit for bit)
//   ?nostrands      (round 12) the hair behind / below the ears and at the back as the build made it (hair_strands.js
//                   off); under ?capture the strands are off unless ?strands is given
//   ?nolock         (round 12b) keep the lock over Kyle's left ear as built when the head turns (hair_strands.js's N1
//                   lock removal off: the photo's dark hair behind the ear then slides over the ear as a black block)
//   ?envdelay=<ms> ?modeldelay=<ms>   (testing) start that download later, to try the progressive load locally
//   ?noloader       (2026-12-02) no loading screen (loader.js; also off under ?capture and ?inspect); ?nowebgl shows its
//                   no-WebGL fallback
//   ?noui           (2026-12-02) no portfolio UI (portfolio_ui.js: the title, the 3D menu, the sections from content.js);
//                   never under ?capture or ?inspect. #menu, #portfolio, #experience, #education, #info open that view
//                   once loaded. ?noglance: Kyle does not glance at the hovered menu entry
//   ?nostrandhair   (web port 2026-12-04) today's hair exactly (no strand_hair.js, no hybrid cut); never under ?capture unless ?strandhair; ?strandphone / ?strandfull: the 12k phone prefix / all strands
//   ?strandhairdelay=<ms>  (web port 2026-12-04, test) the strands arrive that much later; ?strandhairfail: their download fails (today's hair stays)
//   ?phone ?nophone ?phonefps=<n>  (2026-12-05) phone mode on / off / its frame cap (phone.js; default on for phones)
//   ?noshadows      (web port 2026-12-04) no sky shadows on Kyle (kyle_shadows.js not even loaded); never under ?capture unless ?shadows; ?shadows=high|low|off: tier (default low on phones, off on software renderers, else high; off does not load the module either); a live view that stays slow after the reveal steps the shadows down high -> low -> off, then the strands to the phone prefix (polish H6, fix pass; see shadowGov), unless ?noshadowauto (a given tier keeps the shadow steps out)
//
// Loading (live): Kyle shows as soon as kylemodel.glb is in, lit by the environment's sky snapshot (as ?noenv)
// on the ?noenv backdrop; when the environment GLB arrives, it warms up while Kyle's idle goes on (shaders compile
// in the background, textures and mesh buffers upload a few per frame: envInfo.warm), then the subject light is
// rebuilt from it and the environment fades in (the last early frame, as an overlay, fades out). If the
// environment fails, Kyle stays under the sky snapshot: envInfo.mode 'sky-fallback', 'environment failed: ...' on
// the status line.
// The loading screen (loader.js, index.html) covers all of this in the live view: it follows the downloads and the warm-up
// (LOADER below), the environment then swaps in without the early-frame overlay, and the screen fades into the scene a few
// frames after everything is in (checkReveal). If the environment is slow, the screen lets go once Kyle has been drawing
// for a while (loader.js MAX_WAIT) and the load goes on as described above.
// ?capture waits for both and fails (no PNG) if either fails. window.__kyle: ready (true once the final light
// is in), captured (path; null when a capture or load failed), error (the failure message), envState, step(dt)
// (one live frame by hand, for harnesses when requestAnimationFrame is paused), render(camera) (a draw through
// the viewer's pipeline), subjectSoften, subjectVeil.
//
// Framing: portrait screens get the photo's 65 mm framing (vertical FOV 30.96 deg; narrow phones crop the
// sides, centred on the bust). Landscape screens widen toward 16:9 to show more of the sunset, never letting
// the frame's bottom edge (look-around included) drop below Blender z = 1.10 m (common.VISIBLE_MIN_Z) on the
// bust, sleeves included.
//
// The character's materials and light are set up by KyleCharacter.prepare (character.js): the GLB needs it.
import * as THREE from 'three';
import { GLTFLoader } from 'three/addons/loaders/GLTFLoader.js';
import { MeshoptDecoder } from 'three/addons/libs/meshopt_decoder.module.js';
import { OrbitControls } from 'three/addons/controls/OrbitControls.js';
import { ENV_URL_DEFAULT, loadEnvironment } from './environment.js';
import { KyleCharacter, Follower, LIGHT_FALLBACK, readExtra } from './character.js';
import { LightSlot, SKY_TINT_PRESETS, gradeSrgb } from './sky_tint.js';
import { createSkyColorUI } from './sky_color_ui.js';
import { Breeze } from './breeze.js';
import { HairStrands } from './hair_strands.js';
import { createEnvRealism, defaultParams as realDefaults } from './env_real.js';
import { phoneMode, FrameCap } from './phone.js';

const params = new URLSearchParams(location.search);
const NOENV = params.has('noenv');
const INSPECT = params.has('inspect');
const DEBUG = params.has('debug');
const CAPTURE = params.has('capture') ? (params.get('capture') || 'browser-capture') : null;
const ALPHA = params.has('alpha') && NOENV;
const MODEL_DEFAULT = '../kylemodel.glb';
// the placeholder shown while kylemodel.glb is missing (npm run placeholder writes it next to the viewer)
const PLACEHOLDERS = ['./placeholder.glb'];
const MODEL = params.get('model') || MODEL_DEFAULT;
// ---- phone (2026-12-05) ----
// Phone mode (phone.js): still scenery, a slow sky, Kyle's idle, 30 fps, the light environment file. null: off (desktop as before).
const PHONE = phoneMode(params, { capture: CAPTURE !== null, inspect: INSPECT });
const PHONE_ENV = PHONE && !params.has('env') && !NOENV ? PHONE.envUrl : null;     // falls back to ENV_URL_DEFAULT if missing
// ---- end phone ----
const ENV_URL = params.get('env') || PHONE_ENV || ENV_URL_DEFAULT;
const NOENV_SKY = '../textures/env_sky_light_equirect.png';
// The animated sky (sky_anim.js): drifting clouds, twinkling stars, a Milky Way band. On live; off with ?nosky; off under
// ?capture (the calibration stills keep the baked sky, bit for bit) unless ?sky is given. Tuning: ?stars= ?clouds= ?wisps=
// ?galaxy= ?shoot= (gains, 0 = off, default 1) and ?skytime= (start the sky clock there, seconds).
const SKY = (params.has('nosky') || (CAPTURE !== null && !params.has('sky'))) ? null : {
  stars: numParam('stars', 1, 0, 4), clouds: numParam('clouds', 1, 0, 4), wisps: numParam('wisps', 1, 0, 4),
  galaxy: numParam('galaxy', 1, 0, 4), shoot: numParam('shoot', 1, 0, 4), time: numParam('skytime', 0, 0, 1e6),
};
// (round 10) The sky's colour (sky_tint.js, environment.js change 8): the picker (bottom right, live view with the
// environment) recolours the sky at the same brightness, and the light on Kyle and the scenery follows it. ?skytint=<preset id
// or colour> starts with that colour (lavender, twilight, peach, golden, coral, aurora, original; or a hex like b9a3e3),
// also under ?capture; ?capture without it leaves every material unpatched (the calibration stills, bit for bit).
const SKY_TINT_ARG = params.get('skytint');
const SKY_TINT_ON = !NOENV && (CAPTURE === null || SKY_TINT_ARG !== null);
// How strongly the lights take the new sky's hue (sky_tint.lightTint: a tint of the calibrated white light in the new sky's
// hue, its chroma growing with how far the sky moved; Kyle's face keeps its brightness). 0 = the original light, 1 = the
// default, up to 2. Integrator: tune here or with ?tintkyle= ?tintscene=.
const SKY_TINT_LIGHT = { subject: numParam('tintkyle', 1, 0, 2), scene: numParam('tintscene', 1, 0, 2) };
const SEED = params.has('seed') ? Number(params.get('seed')) : undefined;
// (round 11) The breeze (breeze.js): a light, gusty wind in the hair and the drawstrings, live only. Gain 0 = off.
const BREEZE_GAIN = (CAPTURE !== null || params.has('nobreeze')) ? 0 : numParam('breeze', PHONE ? PHONE.breeze : 1, 0, 3);
// (round 12) Hair strands (hair_strands.js): the lower and back hair re-rendered as fine strands, live only by default.
const STRANDS_ON = !params.has('nostrands') && (CAPTURE === null || params.has('strands'));
// ---- shadows (web port 2026-12-04) ----
// Sky shadows on Kyle (kyle_shadows.js): occlusion of his indirect light, rest-normalised (the face as built), live only.
const SHADOWS_ON = !params.has('noshadows') && (CAPTURE === null || params.has('shadows'));
const SHADOWS_TIER = ['high', 'low', 'off'].includes(params.get('shadows')) ? params.get('shadows') : null;
let shadows = null;
// (fix pass) the module starts downloading with the page (it used to wait for kylemodel.glb: a round trip before Kyle's
// first frame); ?shadows=off never loads it
const shadowsModule = SHADOWS_ON && SHADOWS_TIER !== 'off' ? import('./kyle_shadows.js') : null;
shadowsModule?.catch(() => {});      // (reported in setupShadows)
const shadowCasters = new Map();     // extra casters (the strand hair): object -> { makeDepthMaterial, visible }
/** Another shadow caster (idempotent; either order with the shadows' set-up). */
function addShadowCaster(object, opts) {
  shadowCasters.set(object, opts);
  try { shadows?.addCaster(object, opts); } catch (err) { console.warn(`Kyle viewer: shadow caster not added (${errMsg(err)})`); }
}
async function setupShadows() {
  if (!shadowsModule) return;
  try {
    const { KyleShadows, shadowTier } = await shadowsModule;
    // (fix pass) a software renderer (SwiftShader, llvmpipe: blocklisted drivers, VMs) starts with the shadows off
    const tier = SOFTWARE_GL && !SHADOWS_TIER ? 'off' : shadowTier(renderer, SHADOWS_TIER);
    if (tier === 'off') return;
    shadows = new KyleShadows({
      character, renderer, tier,
      photo: { camPos: photo.camPos, quat: baseQuat, vfov: photo.vfov, aspect: photo.width / photo.height },
      hairCut: strands?.hb ? strands : null,       // the hybrid hair: the GLB's hair casts where it is drawn (its own cut code)
    }).install();
    for (const [object, opts] of shadowCasters) shadows.addCaster(object, opts);
  } catch (err) { console.warn(`Kyle viewer: shadows off (${errMsg(err)})`); shadows = null; }
}
/** (polish H6, fix pass) Safety for slow devices: after the reveal, a live view that stays slow (>= 75% of its frames over
 *  `limit` ms for `window` s of frame time) steps down: the shadows high -> low -> off (fix pass: high goes straight to off
 *  when the frames are very slow, over `veryslow` ms on average: no recompile on a device that is already struggling), then
 *  the strand hair to its phone prefix; `grace` s after each step (new atlases). Hidden tabs are not counted; a single frame
 *  over 100 ms is a hitch (a resumed tab, a compile) and is skipped, but `longRun` of them in a row are the steady rate (a
 *  software renderer draws every frame that slowly) and count as slow. An explicit ?shadows=... tier keeps the shadows'
 *  steps out (?strandfull the strands' step); ?noshadowauto turns all of it off. Harnesses: __kyle.shadowGovernor (fake: ms
 *  per frame instead of the measured time; log: the steps). */
const shadowGov = {
  on: !params.has('noshadowauto'), shadowSteps: SHADOWS_TIER === null, strandStep: !params.has('strandfull'),
  limit: PHONE ? PHONE.govLimit : 20, veryslow: PHONE ? 2 * PHONE.govLimit : 60, window: 2.0, grace: 2.0, longRun: 3, fake: null,
  slow: 0, n: 0, sum: 0, long: 0, wait: 1.0, log: [],
};
function governNext() {
  const g = shadowGov;
  if (g.shadowSteps && shadows && shadows.enabled && shadows.tier !== 'off') return 'shadows';
  if (g.strandStep && strandHair && strandHair.count > (strandHair.hdr.phone_prefix || strandHair.count)) return 'strands';
  if (PHONE && phonePR.step < PHONE.pixelRatioSteps.length) return 'resolution';     // ---- phone (2026-12-05) ----
  return null;
}
function governShadows(rawDt) {
  const g = shadowGov;
  if (!g.on || !governNext()) return;
  const revealed = !LOADER?.covering && !!character && !load.swap && !load.warm && load.env !== 'loading' && load.env !== 'ready';
  if (!revealed || document.hidden) { g.slow = g.n = g.sum = g.long = 0; return; }
  const ms = g.fake ?? rawDt * 1000;
  if (!(ms > 0)) return;
  if (ms > 100) { if (++g.long < g.longRun) return; } else g.long = 0;    // a hitch, unless it keeps happening
  if (g.wait > 0) { g.wait -= ms / 1000; return; }   // the first second after the reveal / a step: compiles, new atlases
  g.n++; g.sum += ms; if (ms > g.limit) g.slow++;
  if (g.sum < g.window * 1000) return;
  const frac = g.slow / g.n, mean = g.sum / g.n;
  g.slow = g.n = g.sum = 0;
  if (frac < 0.75) return;
  const what = governNext();
  if (what === 'shadows') {
    const from = shadows.tier, to = from === 'high' && mean < g.veryslow ? 'low' : 'off';
    try { shadows.setTier(to); } catch (err) { console.warn(`Kyle viewer: shadows off (${errMsg(err)})`); shadows.enabled = false; shadows.tier = 'off'; }
    g.log.push({ from, to: shadows.tier, mean: +mean.toFixed(1), slow: +frac.toFixed(2), t: +(performance.now() / 1000).toFixed(1) });
  } else if (what === 'strands') {
    const from = strandHair.count;
    strandHair.setCount(strandHair.hdr.phone_prefix);
    g.log.push({ from: `strands ${from}`, to: `strands ${strandHair.count}`, mean: +mean.toFixed(1), slow: +frac.toFixed(2), t: +(performance.now() / 1000).toFixed(1) });
  } else if (what === 'resolution') {                       // ---- phone (2026-12-05): a lower pixel ratio ----
    const from = renderer.getPixelRatio();
    phonePR.cap = PHONE.pixelRatioSteps[phonePR.step++];
    phonePR.dirty = true;                                   // applied before the next frame's draw (setSize clears the canvas)
    g.log.push({ from: `pixel ratio ${from.toFixed(2)}`, to: `pixel ratio ${pixelRatioFor().toFixed(2)}`, mean: +mean.toFixed(1), slow: +frac.toFixed(2), t: +(performance.now() / 1000).toFixed(1) });
  }
  g.wait = g.grace;
}
// ---- end shadows ----
// ---- hair (web port 2026-12-04) ----
// The hybrid hair (strand_hair.js + hair_strands.js HYBRID): today's photo hair at the front, the turntable's strands at the
// sides and the back. Live only: ?nostrandhair (or ?capture without ?strandhair) leaves today's hair and shaders exactly.
// The strands download once kylemodel.glb is in (fix pass: not alongside it, which slowed Kyle's first frame; not on the
// loading screen's critical path); today's hair shows until they are in and installed (after the environment's swap), then
// the cut ramps in over STRAND_HAIR_RAMP s, instantly while the loading screen covers: the screen waits for the install
// (checkReveal, at most STRAND_HAIR_HOLD s, and only once the data is in). A failed download leaves today's hair. Phones
// (coarse pointer or a small screen), weak GPUs and software renderers build and draw only the 12k prefix.
const STRAND_HAIR_ON = !params.has('nostrandhair') && (CAPTURE === null || params.has('strandhair'));
const STRAND_HAIR_PHONE = params.has('strandphone') || (!params.has('strandfull') && typeof matchMedia === 'function'
  && (matchMedia('(pointer: coarse)').matches || Math.min(screen?.width || 9999, screen?.height || 9999) < 600));
const STRAND_HAIR_RAMP = 0.8;
const STRAND_HAIR_DELAY = numParam('strandhairdelay', 0, 0, 120000);     // (tests: a late or failed download)
const STRAND_HAIR_HOLD = 1.5;            // s the loading screen may wait for the strands' install once their data is in
const strandHairModule = STRAND_HAIR_ON ? import('./strand_hair.js') : null;
strandHairModule?.catch(() => {});
let strandHairFetch = null, strandHairArrived = false;
/** Start the strands' download (once kylemodel.glb is in). */
function startStrandHairFetch() {
  if (!strandHairModule || strandHairFetch) return;
  strandHairFetch = strandHairModule.then((m) => m.StrandHair.fetch(params.has('strandhairfail') ? { url: './strands-missing/' } : {})
    .then(async (data) => { if (STRAND_HAIR_DELAY) await delay(STRAND_HAIR_DELAY); strandHairArrived = true; return { m, data }; }));
  strandHairFetch.catch(() => {});      // (reported where it is used)
}
let strandHair = null, strandHairState = STRAND_HAIR_ON ? 'loading' : 'off', strandHairReady = null;
// (fix pass) waits checked every frame (and every 100 ms, for ?capture, which has no frame loop): the install starts in the
// first frame its condition holds instead of up to 50 ms later
const frameWaits = [];
function untilFrame(cond) {
  if (cond()) return Promise.resolve();
  return new Promise((resolve) => {
    const w = { cond, resolve, t: setInterval(() => { if (w.cond()) runFrameWait(w); }, 100) };
    frameWaits.push(w);
  });
}
function runFrameWait(w) { const i = frameWaits.indexOf(w); if (i >= 0) frameWaits.splice(i, 1); clearInterval(w.t); w.resolve(); }
function runFrameWaits() { for (const w of frameWaits.slice()) if (w.cond()) runFrameWait(w); }
const strandHairMix = { s: 0, target: 0 };
/** Build the strands once downloaded; install them once the environment's swap is over (KyleCharacter.prepare would touch
 *  their material); the shadow pass gets them as a caster. Resolves when installed (or failed: today's hair stays). */
async function setupStrandHair() {
  try {
    const { m, data } = await strandHairFetch;
    strandHairFetch = null;        // (fix pass) the raw download is not kept for the page's life
    // a weak GPU (fewer than 4 MSAA samples or small textures: older phones / integrated parts) or a software renderer draws
    // the prefix too; fix pass: only the prefix is built (memory, main-thread time)
    const caps = renderer.capabilities;
    const phone = STRAND_HAIR_PHONE || (!params.has('strandfull') && (SOFTWARE_GL || caps.maxSamples < 4 || caps.maxTextureSize < 8192));
    const count = phone ? (data.hdr.phone_prefix || data.hdr.strands) : data.hdr.strands;
    const S = m.StrandHair.fromData(charGltf, data, { character, hybrid: strands.hb, breeze, count });
    S.setCount(count);
    // after the shadows' set-up (it lists the root's meshes as the GLB's: __kyle.character is set right after it)
    await untilFrame(() => !!window.__kyle.character && load.env !== 'loading' && load.env !== 'ready' && !load.swap?.busy && !load.warm);
    S.install();
    S.mesh.userData.kmDrawKey = DRAW_BASE.character + 9.5e5;     // after the character's own meshes, before the scenery
    S.material.userData.kmDrawKey = DRAW_BASE.character + 9.5e5;
    try { await Promise.all([S.mesh, S.hull].map((o) => renderer.compileAsync(o, camera, scene))); } catch { /* compiled at its first draw */ }
    addShadowCaster(S.caster, { makeDepthMaterial: () => S.makeDepthMaterial(), visible: () => S.enabled && strandHairMix.s > 0 });
    strandHair = S;
    strandHairState = 'on';
    strandHairMix.target = 1;
    if (CAPTURE !== null || LOADER?.covering || !window.__kyle.ready) strandHairMix.s = 1;    // nobody sees the swap
    else console.info?.('Kyle viewer: strand hair installed after the reveal: it ramps in');
    stepStrandHair(0);
  } catch (err) {
    console.warn(`Kyle viewer: strand hair off, today's hair stays (${errMsg(err)})`);
    strandHairState = 'failed';
    strandHairMix.s = strandHairMix.target = 0;
    if (strands) strands.hybrid = 0;
  }
}
/** Each frame: the hybrid's mix toward its target (the shell's cut and the strands together). */
function stepStrandHair(dt) {
  if (!strands?.hb) return;
  const m = strandHairMix;
  if (m.s !== m.target) m.s = m.target > m.s ? Math.min(m.target, m.s + dt / STRAND_HAIR_RAMP) : Math.max(m.target, m.s - dt / STRAND_HAIR_RAMP);
  const e = m.s * m.s * (3 - 2 * m.s);
  strands.hybrid = e;
  if (strandHair) strandHair.enabled = e > 0;
}
/** (polish H4) Stills: the hair (the mix at its target, the N1 lock and the view takeover for `cam`) and the shadow atlases as
 *  a function of the current pose and view only, whatever was drawn before. Harnesses: pose, settle(cam), then render. */
function settleStill(cam = camera) {
  character?.root.updateMatrixWorld(true);
  if (strandHairState === 'on') { strandHairMix.s = strandHairMix.target; stepStrandHair(0); }
  strands?.settle?.(cam);
  shadows?.update(true, true);
}
// ---- end hair ----
// (2026-12-04) Environment realism (env_real.js + environment.js change 9): the scenery's materials graded and broken up
// toward the reference photo, and the photo's portrait-mode background defocus. The sky and Kyle are untouched. Live only:
// ?noreal turns both off, ?nodof only the defocus; never under ?capture unless ?real (the calibration stills, bit for bit).
const REAL_ON = !NOENV && !params.has('noreal') && (CAPTURE === null || params.has('real'));
const DOF_ON = REAL_ON && !params.has('nodof');
// ?dof=<rad>: 0.00025 matches the photo's midground sharpness (high-pass detail of the houses, measured at the photo framing);
// 0.0003 keeps a little falloff so the far town never reads crisper than the near ground (blind rounds 4-5: judges
// preferred 0.0004 on the desk view and 0.00025 on the phone and photo views)
const DOF = { angle: numParam('dof', 0.0003, 0, 0.02), start: 30, gamma: 1.3, taps: 16, maxFrac: 0.0016 };
const SCENE_VEIL = numParam('sceneveil', 0.4, 0, 1);       // environment.js change 12: the veil's share on the scenery
// the scenery's local contrast (environment.js change 11) and the thinner valley haze (change 10)
const CLARITY = { strength: numParam('clarity', 0.25, 0, 1), lo: 0.8, hi: 1.25, fade: 2, near: [12, 35, 0.2] };   // near: 20 % up to 12 m, full from 35 m (the near lot not crunchy)
const HAZE_VALLEY = REAL_ON && !params.has('novalley') ? { min: 0.45, d0: 900, d1: 1700, cool: [0.92, 0.97, 1.04] } : null;
// (2026-12-02) The portfolio UI (portfolio_ui.js + the user's content.js): live view only.
const UI_ON = CAPTURE === null && !INSPECT && !params.has('noui');
// (2026-12-02) The loading screen (loader.js): null when it is off (?capture, ?inspect, ?noloader) or did not run.
const LOADER = window.__kyleLoader || null;
LOADER?.expect({ env: !NOENV });
// drawn frames, once everything is in, before the screen fades (the first environment frame's leftover compiles)
const REVEAL_FRAMES = 3;
/** A numeric URL parameter, clamped; `fallback` when absent, empty or not a number. */
function numParam(key, fallback, lo = -Infinity, hi = Infinity) {
  const raw = params.get(key);
  const v = raw === null || raw.trim() === '' ? NaN : Number(raw);
  return Number.isFinite(v) ? Math.min(hi, Math.max(lo, v)) : fallback;
}
// The lens's optical softness on Kyle, in the environment's lens_soften units (Blender's compositor softness:
// variance 0.5 s px^2 per axis, in CSS px). The environment softens its scenery at lens_soften (0.8); on Kyle,
// whose textures already carry the photo's own softness, that left the eyes about half the photo's fine detail
// (Laplacian std at the photo framing: eyes 0.62/0.56 of the photo's, crown 0.41, fringe 0.51). At 0.25 (lens
// grain included): eyes 0.95/0.83, nose 0.82, lips 1.12, crown 0.49, fringe 0.62 (the last two are capped by the
// textures: 0.52 / 0.56 without any lens). The lens keeps this much on him (environment.js, setSubject);
// 0.8 = the old uniform look. Integrator: tune here or with ?subjectsoften=.
const SUBJECT_SOFTEN = numParam('subjectsoften', 0.25, 0, 4);
// The share of the lens's veiling glare (a 4.5 % mix toward a wide blur of the frame) Kyle keeps. The veil lifts
// dark detail; Kyle's textures are the photo, whose own camera glare is already in them, so on him the full veil
// lifted the lash line and pupils ~14 sRGB levels over the photo's (pupils L4 -> L10-12). Upper lash line, darkest
// linear value per third (outer / middle / inner) over the photo's, Kyle's right eye: 1.17 / 1.45 / 2.00 at 1, 1.02 /
// 1.10 / 1.93 at 0.25, 0.97 / 0.97 / 1.90 at 0 (left eye 1.69 / 2.18 / 1.27 -> 1.50 / 1.59 / 1.05; the rest is the
// softness on a 1-2 px line); region means move <= 3 levels (eyes box +3/+2/+1 -> 0/+1/+1) and the hair's edge against
// the sky looks the same. 1 = the old look (bit for bit).
const SUBJECT_VEIL = numParam('subjectveil', 0, 0, 1);
// The view-depth band around the bust's middle (1.40 m from the camera) that keeps SUBJECT_SOFTEN (the bust is
// within +-0.35 m of it), and the ramp to the scenery's full softness, reached 2.65 m from the camera: the nearest
// scenery any framing shows (look-around included) is the ground 3.0 m away at 16:9 and 4:3, 3.5 m on a phone,
// 2.5 m in the bottom corners at 21:9 (96 % of the full softness there).
const SUBJECT_BAND = { radius: 0.35, ramp: 0.9, below: 0.2 };   // below: the band's middle, below the eyes (m)
// (round 9) The rim of Kyle's outline that takes the scenery's softness, CSS px (environment.js change 7): his hair's
// outline crawled against the sky while he turned (alpha-to-coverage edges at his low softness); the face and the hair
// inside the rim keep SUBJECT_SOFTEN. 0 = off. Integrator: tune here or with ?subjectrim=.
const SUBJECT_RIM = numParam('subjectrim', 2, 0, 8);
const ENV_DELAY = numParam('envdelay', 0, 0, 120000), MODEL_DELAY = numParam('modeldelay', 0, 0, 120000);
// Pixel ratio (never above the display's): 2 while the canvas stays within maxPx (phones, where the face fills the
// screen: 390x844 at 2 is 1.3 Mpx), then sqrt(maxPx / CSS px^2), so the canvas holds maxPx, down to 1.5 (from 667k CSS
// px^2: a 1440x810 window at 1.5 is 2.6 Mpx). Continuous: a step from 2 to 1.5 at 375k CSS px^2 gave the large phones
// (412x915, 430x932) fewer pixels than a 390x844 one (0.85-0.90 Mpx against 1.32); now 1.99 / 1.93 (1.5 Mpx).
const PIXEL_RATIO = { small: 2, large: 1.5, maxPx: 1.5e6 };

// The contract numbers (kylemodel/src/common.py); the GLB's root extras override them.
const FALLBACK = {
  photo_origin_world: [0.010, 1.400, 0.0],
  photo_camera: { location: [0, 0, 1.62], pitch_deg: 0.8, lens_mm: 65, sensor_mm: 36, sensor_fit: 'VERTICAL', width: 1086, height: 1448 },
};
// ?noenv: the environment's straw ground under its sky snapshot, and the backdrop (the sky's light gain is the
// GLB's env_light_gain, the balance the character was calibrated under)
const NOENV_LIGHT = { ground_srgb: [0.30, 0.23, 0.18], backdrop: '#3a2c38' };
// (round 8) the camera's look-around follows the pointer through a third-order follower (a lag of `lag` s, then a critically
// damped second-order system of natural frequency `w` rad/s): position, velocity and acceleration stay continuous when the
// pointer jumps (leaves and re-enters the window, a touch starts), and it is exact in time, whatever the frame rate.
const LOOK = { yawDeg: 6, pitchDeg: 2.5, lag: 0.12, w: 5.5 };
// minZ: lowest point any framing may show (common.VISIBLE_MIN_Z); halfWidth: half the bust's width at the frame
// bottom (arms included), used for the depth of its far side when the look-around yaws; backDepth: how far
// behind the character's root plane the bust's outline can sit there (the sleeves' outer side; measured on the
// skinned hoodie at z 1.06-1.18 m: Kyle's left sleeve, |x| 0.27-0.28 m, 53-74 mm behind; his right one, |x| 0.30 m,
// 8-28 mm). Checked by rendering the frame's bottom row at 4:3, 3:2, 16:9, 21:9, 1:1 and 390x844 with the
// look-around at every extreme: lowest point on the character 1.113 m (16:9 and wider), so ~13 mm of margin.
const FRAME = { minZ: 1.10, halfWidth: 0.30, backDepth: 0.075, wideAspect: 16 / 9 };
// (2026-12-02) The menu's camera shift: a horizontal lens shift (camera.setViewOffset), so Kyle moves to the left of the
// frame and the menu has the right. The camera itself stays at the photo's camera (hair_strands.js's band and its N1 lock
// assume it does) and the frame's bottom edge keeps its height, so FRAME's limit holds. kyleX: where Kyle's centre lands
// (share of the width), ramping in over fromAspect..fullAspect (portrait screens keep him centred; the menu goes on his
// hoodie: portfolio_ui.js switches layout at 19/20 = 0.95, keep the two together); w: the follower's rate (critically damped, ~1.5 s to settle). lookWhileReading: the look-around's range while a
// section is open. glanceDepth: Kyle glances at the point of the hovered entry's ray this far (share of his distance) from
// the camera, i.e. as if the menu floated between him and the viewer (~10-14 deg of gaze: eyes most of it, head a little).
const SHIFT = { kyleX: 0.29, fromAspect: 0.95, fullAspect: 0.98, lag: 0.04, w: 3.4, lookWhileReading: 0.35, glanceDepth: 0.4 };
const DEG = Math.PI / 180;

const status = document.getElementById('status');
const setStatus = (text) => { if (status) status.textContent = text; };
// a page opened in a hidden or not-yet-laid-out frame reports 0x0: keep every buffer at least 1 px
const viewW = () => Math.max(1, innerWidth), viewH = () => Math.max(1, innerHeight);
// (phone, 2026-12-05) the governor's last step on a phone: a pixel-ratio cap (PHONE.pixelRatioSteps), Infinity = none
const phonePR = { step: 0, cap: Infinity, dirty: false };
function pixelRatioFor(w = viewW(), h = viewH()) {
  const dpr = window.devicePixelRatio || 1;
  const budget = Math.sqrt(PIXEL_RATIO.maxPx / (w * h));
  return Math.min(dpr, phonePR.cap, Math.max(PIXEL_RATIO.large, Math.min(PIXEL_RATIO.small, budget)));
}
const delay = (ms) => new Promise((resolve) => { setTimeout(resolve, ms); });
/** A readable message for any rejection (image loaders reject with a DOM Event, which has no message). */
const errMsg = (err) => err?.message || (err?.type === 'error' ? `${err.target?.src || err.target?.currentSrc || 'a resource'} did not load` : String(err));
const b2t = ([x, y, z]) => new THREE.Vector3(x, z, -y);          // Blender Z-up -> three.js Y-up
const smoothstep = (a, b, x) => { const t = Math.min(1, Math.max(0, (x - a) / (b - a))); return t * t * (3 - 2 * t); };

// ---------------------------------------------------------------- renderer, scene, camera
const renderer = new THREE.WebGLRenderer({
  antialias: true, powerPreference: 'high-performance',
  alpha: ALPHA, preserveDrawingBuffer: CAPTURE !== null,
});
renderer.info.autoReset = false;                     // ?debug counts the whole frame (scene + lens passes)
// (web port fix pass) a software renderer (Chrome's SwiftShader, Mesa's llvmpipe / softpipe, Windows' basic render driver: a
// blocklisted driver, a VM, no GPU): the strand hair and the shadows start at their cheapest (phone prefix, shadows off).
// Read only when either is on (?capture alone touches nothing new).
const SOFTWARE_GL = (STRAND_HAIR_ON || SHADOWS_ON) && (() => {
  try {
    const gl = renderer.getContext(), ext = gl.getExtension('WEBGL_debug_renderer_info');
    return /swiftshader|llvmpipe|softpipe|software|basic render/i.test(String(gl.getParameter(ext ? ext.UNMASKED_RENDERER_WEBGL : gl.RENDERER)));
  } catch { return false; }
})();
renderer.setPixelRatio(pixelRatioFor());
renderer.setSize(viewW(), viewH());
renderer.outputColorSpace = THREE.SRGBColorSpace;
renderer.toneMapping = THREE.NoToneMapping;          // = Blender "Standard" view transform
// Deterministic draw order. three.js sorts opaque objects by material id, then depth, then object id, and
// GLTFLoader creates materials and objects in the order their textures finish decoding: overlapping ground cover in
// the environment came out in either order between page loads (10 px of ground by up to 3 levels in 1 of 4
// captures of the original viewer). Each loaded GLB's materials and meshes are keyed by their glTF material /
// node index instead (scene-graph order for anything without one): a fixed order, which differs from the old
// usual one at ~190 px of scenery by up to 5 levels. The character draws first (nearest: early depth rejection
// of the scenery behind him, as when its smaller GLB was parsed first).
const DRAW_BASE = { character: 1e6, environment: 2e6 };
function setDrawKeys(gltf, base) {
  const assoc = gltf.parser?.associations;
  const index = (x, kind) => { const a = assoc?.get(x); return a && Number.isInteger(a[kind]) ? a[kind] : null; };
  let n = 0;
  gltf.scene.traverse((o) => {
    if (!o.isMesh) return;
    n++;
    const node = index(o, 'nodes') ?? index(o.parent, 'nodes');
    o.userData.kmDrawKey = base + (node !== null ? node * 64 + (o.parent?.children.indexOf(o) ?? 0) % 64 : 9e5 + n);
    for (const m of Array.isArray(o.material) ? o.material : [o.material]) {
      if (!m || m.userData.kmDrawKey !== undefined) continue;
      const mi = index(m, 'materials');
      m.userData.kmDrawKey = base + (mi !== null ? mi : 9e5 + n);
    }
  });
}
const drawKey = (x) => x?.userData?.kmDrawKey ?? 1e7 + (x?.id ?? 0);
renderer.setOpaqueSort((a, b) => (a.groupOrder - b.groupOrder) || (a.renderOrder - b.renderOrder)       // three's painterSortStable,
  || (drawKey(a.material) - drawKey(b.material)) || ((a.materialVariant ?? 0) - (b.materialVariant ?? 0))  // with the keys for the ids
  || (a.z - b.z) || (drawKey(a.object) - drawKey(b.object)));
if (ALPHA) renderer.setClearColor(0x000000, 0);
document.body.appendChild(renderer.domElement);

const scene = new THREE.Scene();
const camera = new THREE.PerspectiveCamera(31, viewW() / viewH(), 0.3, NOENV ? 200 : 15000);
scene.add(camera);
const timer = new THREE.Timer();
timer.connect(document);           // no giant delta after the tab was hidden

const photo = {};          // photo camera + placement, filled from the GLB extras (or FALLBACK)
const baseQuat = new THREE.Quaternion();
const look = { x: 0, y: 0, tx: 0, ty: 0 };
let frameInfo = null;
let env = null, character = null, charGltf = null, controls = null, breeze = null, strands = null, envReal = null;
// (round 10) the sky's colour: Kyle's untinted subject light (prepareCharacter's), the light slot that follows the sky, set-up
let subjectLight = null, subjectSlot = null, skyTintSetup = null;
// envInfo.mode: 'environment' (requested; loaded once it is in the scene), 'noenv', or 'sky-fallback' (the
// environment failed: the character stays under its sky snapshot); light: what lights the character
const envInfo = { mode: NOENV ? 'noenv' : 'environment', url: NOENV ? NOENV_SKY : ENV_URL, loaded: false, light: null };
const progress = { env: NOENV ? 1 : 0, model: 0 };
// load state: env 'off' (?noenv) | 'loading' | 'ready' (downloaded, not yet in the scene) | 'attached' | 'failed'
const load = {
  env: NOENV ? 'off' : 'loading', pending: null, modelIn: false,
  sticky: null,     // a final status (load error, capture result): progress events never overwrite it
  notes: [],        // placeholder / environment-failure notes, kept on the status line
  debug: '',        // ?debug line
  earlyLight: null, // the sky snapshot's PMREM target while the environment is on its way (disposed after the swap)
  warm: null,       // the downloaded environment warming up before the swap: { w (its warmUp stepper), ready }
  swap: null,       // the environment swap in progress: { busy, overlay, wait }
};

function showProgress() {
  if (load.sticky !== null) { setStatus(load.sticky); return; }
  const pct = (x) => `${Math.round(x * 100)}%`;
  const parts = [];
  if (DEBUG && load.debug) parts.push(load.debug);
  if (LOADER?.covering) { /* the loading screen shows the progress */ } else if (!load.modelIn) parts.push(`Loading… ${load.env === 'loading' ? `environment ${pct(progress.env)} · ` : ''}model ${pct(progress.model)}`);
  else if (load.env === 'loading' || load.env === 'ready') parts.push(`Loading… environment ${pct(progress.env)}`);
  parts.push(...load.notes);
  setStatus(parts.join(' · '));
}
const onProgress = (key) => (e) => {
  LOADER?.bytes(key, e.loaded, e.total);
  if (e.total) { progress[key] = e.loaded / e.total; showProgress(); }
};
LOADER?.onReveal(() => showProgress());

function setupPhoto(gltf) {
  const origin = readExtra(gltf, 'photo_origin_world') || FALLBACK.photo_origin_world;
  const cam = { ...FALLBACK.photo_camera, ...(readExtra(gltf, 'photo_camera') || {}) };
  photo.origin = b2t(origin);                                   // where the character's root stands
  photo.camPos = b2t(cam.location);
  photo.pitch = cam.pitch_deg * DEG;                            // looks along Blender +Y (three -Z), pitched up
  photo.width = cam.width; photo.height = cam.height;
  const half = cam.sensor_mm / 2 / cam.lens_mm;                 // tan(half FOV) along the fitted sensor axis
  photo.vfov = cam.sensor_fit === 'HORIZONTAL'
    ? 2 * Math.atan(half / (cam.width / cam.height))
    : 2 * Math.atan(half);
  photo.depth = Math.abs(photo.camPos.z - photo.origin.z);     // horizontal distance to the character (~1.40 m)
  photo.source = { origin, camera: cam };
  baseQuat.setFromEuler(new THREE.Euler(photo.pitch, 0, 0, 'YXZ'));
  camera.position.copy(photo.camPos);
  camera.quaternion.copy(baseQuat);
}

/** Vertical FOV and look-around range for a viewport aspect (see the header). */
function framing(aspect) {
  const lookPitch = LOOK.pitchDeg * DEG, lookYaw = LOOK.yawDeg * DEG;
  // Every ray on the frame's bottom edge drops tan(pitch - vfov/2) per metre of forward distance (any column).
  // The bust's bottom outline (|x| <= halfWidth, up to backDepth behind the root plane) is furthest forward on
  // its far side when the look-around yaws fully: (depth + backDepth) cos(yaw) + halfWidth sin(yaw). With the
  // pitch fully down too, the bottom edge must still be above minZ there.
  const bust = photo.depth + FRAME.backDepth;
  const depth = bust * Math.cos(lookYaw) + FRAME.halfWidth * Math.sin(lookYaw);
  const minElev = Math.atan((FRAME.minZ - photo.camPos.y) / depth);
  const maxV = 2 * (photo.pitch - lookPitch - minElev);
  let vfov = photo.vfov;
  if (aspect > 1) vfov = photo.vfov + (maxV - photo.vfov) * smoothstep(1, FRAME.wideAspect, aspect);
  vfov = Math.min(vfov, maxV);
  const hfov = 2 * Math.atan(Math.tan(vfov / 2) * aspect);
  const yawRange = Math.min(lookYaw, 0.2 * hfov), pitchRange = Math.min(lookPitch, 0.1 * vfov);
  const worstDepth = bust * Math.cos(yawRange) + FRAME.halfWidth * Math.sin(yawRange);
  return {
    aspect, vfov, hfov, lookYaw: yawRange, lookPitch: pitchRange,
    bottomZ: photo.camPos.y + worstDepth * Math.tan(photo.pitch - pitchRange - vfov / 2),   // lowest frame bottom on the bust
  };
}

function onResize() {
  if (CAPTURE !== null) return;
  const aspect = viewW() / viewH();
  camera.aspect = aspect;
  shift.applied = null;             // the shift's share depends on the aspect: re-applied next frame
  if (photo.camPos) {
    frameInfo = framing(aspect);
    if (!INSPECT) camera.fov = frameInfo.vfov / DEG;
  }
  camera.updateProjectionMatrix();
  renderer.setPixelRatio(pixelRatioFor());
  renderer.setSize(viewW(), viewH());
  env?.lens?.resize();
}
addEventListener('resize', onResize);

// ---------------------------------------------------------------- look-around (copied from the environment viewer)
addEventListener('pointermove', (e) => {
  if (e.pointerType === 'touch') return;
  look.tx = THREE.MathUtils.clamp((e.clientX / viewW()) * 2 - 1, -1, 1);
  look.ty = THREE.MathUtils.clamp((e.clientY / viewH()) * 2 - 1, -1, 1);
});
let drag = null;
// a touch on the UI (the menu, a section's panel) is not a drag of the scene
addEventListener('pointerdown', (e) => { if (e.pointerType === 'touch' && e.target === renderer.domElement) drag = { x: e.clientX, y: e.clientY, tx: look.tx, ty: look.ty }; });
addEventListener('pointerup', () => { drag = null; });
addEventListener('pointermove', (e) => {
  if (!drag) return;
  look.tx = THREE.MathUtils.clamp(drag.tx - (e.clientX - drag.x) / (viewW() * 0.5), -1, 1);
  look.ty = THREE.MathUtils.clamp(drag.ty - (e.clientY - drag.y) / (viewH() * 0.5), -1, 1);
});
const qYaw = new THREE.Quaternion(), qPitch = new THREE.Quaternion();
const UP = new THREE.Vector3(0, 1, 0), RIGHT = new THREE.Vector3(1, 0, 0);
const lookF = { x: new Follower(LOOK.lag, LOOK.w, 1), y: new Follower(LOOK.lag, LOOK.w, 1) };
let lookScale = 1;                   // (2026-12-02) SHIFT.lookWhileReading while a section is open
function steer(dt) {
  for (const f of [lookF.x, lookF.y]) { f.tau1 = LOOK.lag; f.w = LOOK.w; }
  const still = PHONE ? 0 : 1;                                // ---- phone (2026-12-05): no look-around, the scenery stays still ----
  look.x = lookF.x.step(look.tx * lookScale * still, dt);
  look.y = lookF.y.step(look.ty * lookScale * still, dt);
  qYaw.setFromAxisAngle(UP, -look.x * frameInfo.lookYaw);
  qPitch.setFromAxisAngle(RIGHT, -look.y * frameInfo.lookPitch);
  camera.quaternion.copy(qYaw).multiply(baseQuat).multiply(qPitch);
}

// ---------------------------------------------------------------- the menu's camera shift (2026-12-02)
const shiftF = new Follower(SHIFT.lag, SHIFT.w, 1);
const shift = { target: 0, frac: 0, applied: null };
/** The share of the width the frame moves at the full shift, for a viewport aspect (0 on portrait screens). */
const shiftShare = (aspect) => (0.5 - SHIFT.kyleX) * smoothstep(SHIFT.fromAspect, SHIFT.fullAspect, aspect);
function applyShift(dt) {
  const s = shiftF.step(shift.target, dt);
  const f = shift.target === 0 && Math.abs(s) < 1e-4 ? 0 : s * shiftShare(camera.aspect);
  const key = Math.round(f * 1e6);
  if (key === shift.applied) return;
  shift.applied = key;
  shift.frac = f;
  // ratios only (fullWidth = aspect, fullHeight = 1): setViewOffset sets camera.aspect to fullWidth / fullHeight
  if (key === 0) camera.clearViewOffset();
  else camera.setViewOffset(camera.aspect, 1, f * camera.aspect, 0, camera.aspect, 1);
}

/** Kyle glances toward a screen rectangle (a hovered menu entry), or back at the viewer (null). */
const glanceRay = new THREE.Vector3(), glanceEye = new THREE.Vector3();
function glanceAt(rect) {
  if (!character || params.has('noglance')) return;
  if (!rect) { character.setLookTarget(null); return; }
  glanceRay.set(((rect.left + rect.width / 2) / viewW()) * 2 - 1, 1 - ((rect.top + rect.height / 2) / viewH()) * 2, 0.5)
    .unproject(camera).sub(camera.position).normalize();
  const d = character.getEyeMid(glanceEye).distanceTo(camera.position) * SHIFT.glanceDepth;
  character.setLookTarget(glanceEye.copy(camera.position).addScaledVector(glanceRay, d));
}

// resolves once the camera may shift: Kyle is in and the environment's fade-in overlay (a still of the centred
// frame) is gone, or there is no environment to wait for
let stableResolve = null;
const stable = new Promise((resolve) => { stableResolve = resolve; });
function checkStable() {
  // (not the final light: if relighting after the swap failed, the scene keeps its earlier light and the menu still works)
  if (!stableResolve || !character || load.swap || load.env === 'loading' || load.env === 'ready') return;
  stableResolve();
  stableResolve = null;
}

/** The loading screen fades once Kyle is in and the environment is in (or failed, or off), with nothing left to warm up or
 *  swap, after REVEAL_FRAMES drawn frames of that (the environment-first path compiles in its first frame). */
let revealFrames = 0, revealHold = 0;
/** (fix pass) The strands' data is in but their install (after the environment's swap) or their shadow caster's program is
 *  not: the screen waits, at most STRAND_HAIR_HOLD s from the moment everything else is ready (a late or failed download,
 *  ?strandhairdelay / ?strandhairfail, never holds it: the data is not in). */
function strandHairHolds() {
  if (!strandHairReady || !strandHairArrived) return false;
  const pending = strandHairState === 'loading' || (strandHairState === 'on' && !!shadows?.casters.some((c) => !c.ready));
  if (!pending) return false;
  revealHold ||= performance.now();
  return performance.now() - revealHold < STRAND_HAIR_HOLD * 1000;
}
function checkReveal() {
  const settled = !!character && !load.swap && !load.warm && load.env !== 'loading' && load.env !== 'ready' && !strandHairHolds();
  revealFrames = settled ? revealFrames + 1 : 0;
  if (revealFrames >= REVEAL_FRAMES && !renderer.getContext().isContextLost()) LOADER.done();
}
// a lost graphics context while the screen still covers (a phone out of memory during the uploads): the fallback, not a
// fade into a dead canvas
renderer.domElement.addEventListener('webglcontextlost', () => {
  if (LOADER?.covering) LOADER.fail('error', 'The graphics context was lost (the device may be low on memory).');
  else if (CAPTURE === null) contextLostLive();
});
// (phone round, 2026-12-05) after the reveal, a lost context (iOS drops it for a page left in the background, or under memory
// pressure) cannot be rebuilt in place: the light probes, the shadow atlases and the strand hair's buffers live only on the
// GPU. The page stops drawing and reloads once it is visible again (the URL hash brings back the open section; the files
// come from the cache), or at once when the context comes back while it is shown. The at-once reload happens at most once
// a minute: a device that loses the context again right after it keeps the last frame (the menu and the sections still
// work) instead of looping, and reloads only when the user comes back to the tab.
let contextLost = false;
const CONTEXT_RELOAD_KEY = 'kyle-context-reload';
function contextLostLive() {
  if (contextLost) return;
  contextLost = true;
  renderer.setAnimationLoop(null);
  let last = 0;
  try { last = Number(sessionStorage.getItem(CONTEXT_RELOAD_KEY)) || 0; } catch { /* storage off: no reload loop guard */ }
  const reloadWhenShown = () => {
    if (document.hidden) return;
    try { sessionStorage.setItem(CONTEXT_RELOAD_KEY, String(Date.now())); } catch { /* reload anyway */ }
    location.reload();
  };
  addEventListener('visibilitychange', reloadWhenShown);      // the user coming back to the tab: never a loop
  addEventListener('pageshow', reloadWhenShown);
  if (Date.now() - last < 60_000) { console.warn('graphics context lost again soon after a reload: keeping the last frame'); return; }
  renderer.domElement.addEventListener('webglcontextrestored', reloadWhenShown);
  if (!document.hidden) setTimeout(reloadWhenShown, 1500);
}

let ui = null, uiTint = null;
/** The portfolio UI's colours follow the sky's (its current parameters: every frame of a transition, any picker or ?skytint). */
function tintUI() {
  const p = env?.tint?.tint.current;
  if (!ui?.tint || !p || p === uiTint) return;
  uiTint = p;
  ui.tint(p.on ? (c) => gradeSrgb(c, p) : null);
}
/** The portfolio UI, with the user's content.js. A mistake in content.js never stops the scene: the status line says so. */
async function setupUI() {
  let content = {};
  try { content = (await import('./content.js')).default || {}; } catch (err) {
    console.error(err);
    load.notes.push(`content.js has an error: ${errMsg(err)}`);
    showProgress();
  }
  try {
    const { createPortfolioUI } = await import('./portfolio_ui.js');
    ui = createPortfolioUI({
      content, before: status,
      hooks: {
        setShift: (on) => { shift.target = on ? 1 : 0; },
        setReading: (on) => { lookScale = on ? SHIFT.lookWhileReading : 1; },
        glance: glanceAt,
        stable,
      },
    });
  } catch (err) {
    console.error(err);
    load.notes.push(`menu: ${errMsg(err)}`);
    showProgress();
  }
}

// ---------------------------------------------------------------- lighting without the environment
/** The environment's sky light without the environment: its snapshot (sky dome x Earth's shadow x zenith lift)
 *  x baseGain (the environment light balance, the GLB's env_light_gain) x mult. Sets scene.environment and the
 *  backdrop; returns the PMREM texture. */
async function noEnvLighting(mult, baseGain) {
  const tex = await new THREE.TextureLoader().loadAsync(NOENV_SKY);
  tex.colorSpace = THREE.SRGBColorSpace;
  tex.generateMipmaps = false;                 // no mip seam where atan wraps
  tex.minFilter = THREE.LinearFilter;
  // Blender equirect (u = 0.25 + az / 2pi, az 0 = Blender +Y, positive toward +X; v = 0.5 + el / pi) is,
  // after the Y-up conversion, exactly three.js's equirect convention: u = atan(z, x) / 2pi + 0.5.
  const sky = new THREE.Mesh(new THREE.SphereGeometry(10000, 64, 32), new THREE.ShaderMaterial({
    side: THREE.BackSide, depthWrite: false,
    uniforms: { map: { value: tex }, gain: { value: new THREE.Vector3(...baseGain.map((g, i) => g * mult[i])) } },
    vertexShader: /* glsl */`
      varying vec3 vDir;
      void main() { vec4 wp = modelMatrix * vec4(position, 1.0); vDir = wp.xyz; gl_Position = projectionMatrix * viewMatrix * wp; }`,
    fragmentShader: /* glsl */`
      uniform sampler2D map; uniform vec3 gain; varying vec3 vDir;
      void main() {
        vec3 d = normalize(vDir);
        vec2 uv = vec2(atan(d.z, d.x) * 0.15915494 + 0.5, asin(clamp(d.y, -1.0, 1.0)) * 0.31830989 + 0.5);
        gl_FragColor = vec4(texture2D(map, uv).rgb * gain, 1.0);
      }`,
  }));
  const skyScene = new THREE.Scene();
  skyScene.add(sky);
  // the environment's straw ground under the sky (its PMREM does the same)
  const [r, g, b] = NOENV_LIGHT.ground_srgb;
  const groundColor = new THREE.Color().setRGB(r, g, b, THREE.SRGBColorSpace);
  groundColor.setRGB(groundColor.r * mult[0], groundColor.g * mult[1], groundColor.b * mult[2]);
  const ground = new THREE.Mesh(new THREE.CircleGeometry(5000, 48), new THREE.MeshBasicMaterial({ color: groundColor }));
  ground.rotation.x = -Math.PI / 2; ground.position.y = -2;
  skyScene.add(ground);
  const pmrem = new THREE.PMREMGenerator(renderer);
  const target = pmrem.fromScene(skyScene, 0, 0.5, 20000);
  const ibl = target.texture;
  scene.environment = ibl;
  pmrem.dispose();
  tex.dispose();
  // the probe scene is done with: free its GPU buffers and programs (they stayed allocated)
  for (const m of [sky, ground]) { m.geometry.dispose(); m.material.dispose(); }
  scene.background = ALPHA ? null : new THREE.Color(NOENV_LIGHT.backdrop);
  // ?noenv: this is the requested light (loaded); otherwise it stands in until the environment is in (or for it,
  // when it failed), and the snapshot is disposed when the environment's light replaces it
  if (NOENV) envInfo.loaded = true;
  else { load.earlyLight?.dispose(); load.earlyLight = target; }
  Object.assign(envInfo, { light: 'sky snapshot', ibl: true, gain: baseGain, ground_srgb: NOENV_LIGHT.ground_srgb, backdrop: ALPHA ? 'transparent' : NOENV_LIGHT.backdrop });
  return ibl;
}

// ---------------------------------------------------------------- loading
async function loadCharacterGltf() {
  const loader = new GLTFLoader().setMeshoptDecoder(MeshoptDecoder);
  try {
    return { gltf: await loader.loadAsync(MODEL, onProgress('model')), url: MODEL, fallback: false };
  } catch (err) {
    // an explicit ?model, and every capture, must fail loudly rather than show the placeholder
    if (params.get('model') || CAPTURE !== null) throw err;
    for (const url of PLACEHOLDERS) {
      try {
        const gltf = await loader.loadAsync(url, onProgress('model'));
        console.warn(`Kyle viewer: ${MODEL} did not load (${errMsg(err)}); showing ${url}`);
        return { gltf, url, fallback: true };
      } catch { /* the next placeholder location */ }
    }
    throw err;
  }
}

/** Materials and light (KyleCharacter.prepare: the subject light from the loaded environment, or from its sky
 *  snapshot without it; alpha set-up), then the character at the photo's spot. Called again when the
 *  environment replaces the sky snapshot (prepare() is idempotent apart from the light). */
async function prepareCharacter(gltf) {
  const extra = readExtra(gltf, 'env_light_gain');
  const envLightGain = Array.isArray(extra) && extra.length >= 3 && extra.every((x) => +x > 0) ? extra.map(Number) : LIGHT_FALLBACK.env_light_gain;
  const dome = !!env?.dome;
  const prep = await KyleCharacter.prepare(gltf, {
    renderer,
    makeIBL: async (mult) => (dome ? env.makeIBL(mult) : null) || noEnvLighting(mult, envLightGain),
    // the gain environment.js applies to the dome (its default when the extras lack it); the sky snapshot
    // without the environment is at the calibration's gain
    environmentGain: dome ? (env.extras?.environment_gain || [1, 1, 1]) : envLightGain,
  });
  if (dome) envInfo.light = 'environment';
  subjectLight = prep.ibl;
  if (subjectSlot) {     // (round 10) relit while the sky's colour follows: from the new untinted light
    subjectSlot.reset({ texture: prep.ibl, scale: 1 }, prep.multiplier);
    env?.tint?.tint.relight();
  }
  Object.assign(envInfo, {
    subjectGain: prep.subjectGain, subjectMultiplier: prep.multiplier, subjectFront: prep.frontIrradiance,
    envLightGain: prep.envLightGain, subjectMaterials: prep.materials, lightWarnings: prep.warnings,
    webContract: prep.contract ?? null,
  });
  if (gltf.scene.parent !== scene) {
    gltf.scene.position.copy(photo.origin);
    scene.add(gltf.scene);
    gltf.scene.updateMatrixWorld(true);
  }
  return prep;
}

/** The lens keeps SUBJECT_SOFTEN and SUBJECT_VEIL on Kyle (a view-depth band around his bust), the full lens on the scenery. */
function updateLensSubject() {
  if (!env?.lens?.setSubject || !character) return;
  const middle = character.getEyeMid(new THREE.Vector3());
  middle.set(photo.origin.x, middle.y - SUBJECT_BAND.below, photo.origin.z);
  env.lens.setSubject(middle, { soften: SUBJECT_SOFTEN, veil: SUBJECT_VEIL, radius: SUBJECT_BAND.radius, ramp: SUBJECT_BAND.ramp, rim: SUBJECT_RIM });
  envInfo.subjectSoften = SUBJECT_SOFTEN;
  envInfo.subjectRim = SUBJECT_RIM;
  envInfo.subjectVeil = SUBJECT_VEIL;
}

/** (2026-12-04) The environment-realism patches, before the warm-up compiles anything (env_real.js, environment.js change 9). */
// ---- phone (2026-12-05) ----
/** Phone mode: the sky (dome, then its detail inset) draws after the opaque scenery and Kyle, so its procedural clouds and
 *  stars are shaded only where the sky shows (it writes no depth and keeps its depth test: the same picture). */
function phoneEnvironment(e) {
  if (!PHONE) return;
  e.gltf.scene.traverse((o) => {
    if (!o.isMesh) return;
    if (o === e.dome) o.renderOrder = 1e6;
    else if (/sky[_ ]detail/i.test(`${o.name} ${o.parent?.name || ''}`)) o.renderOrder = 1e6 + 0.5;
  });
}
// ---- end phone ----
function setupRealism(e) {
  if (!REAL_ON) return;
  try {
    envReal = createEnvRealism(e.gltf.scene, { params: realDefaults() });
    if (DOF_ON && !PHONE) e.lens?.setDof(DOF);          // phone: off (at most ~1 device px of blur there; ~a third of the frame)
    if (CLARITY.strength > 0) e.lens?.setClarity(CLARITY);
    e.lens?.setSceneVeil?.(SCENE_VEIL);
  } catch (err) { console.warn(`Kyle viewer: environment realism off (${errMsg(err)})`); }
}

/** The downloaded environment into the scene (its sky replaces the backdrop). The caller relights the character. */
function attachEnvironment(e) {
  env = e;
  setDrawKeys(e.gltf, DRAW_BASE.environment);
  e.attach();
  scene.background = null;
  for (const k of ['gain', 'ground_srgb', 'backdrop']) delete envInfo[k];
  Object.assign(envInfo, e.info, { mode: 'environment', url: envInfo.url, loaded: true });
  load.env = 'attached';
  load.pending = null;
  progress.env = 1;
  updateLensSubject();
  onResize();              // the lens targets at the current size
}

/** Live: the environment arrived while Kyle shows under the sky snapshot. Before the swap it warms up a slice per
 *  frame (environment.js warmUp: its shaders, and the character's variants for its haze and the lens target,
 *  compile in the background; its textures and mesh buffers upload a few per frame), so the idle keeps going:
 *  all in the first environment frame, they froze the page for ~420 ms on an M5 Pro (~320 ms of texture uploads,
 *  the largest 51 ms; ~110 ms of mesh buffers, 58 MB; shader compiles); warmed up, that frame took 9-20 ms and no
 *  warm-up frame more than ~90 ms. To go back to the plain swap: return { w: null, ready: true } here. */
const WARM = { budgetMs: 4 };
function startWarm(e) {
  let w = null;
  try { w = e.warmUp?.(camera, [charGltf.scene], { budgetMs: WARM.budgetMs }) ?? null; } catch (err) {
    console.warn(`Kyle viewer: environment not warmed up (${errMsg(err)})`);
  }
  return { w, ready: !w };
}

/** One frame's share of the warm-up (after the frame is drawn); ready once everything is in (the swap is next). */
function stepWarm() {
  const warm = load.warm;
  if (!warm || warm.ready) return;
  try { warm.ready = warm.w.step(); } catch (err) {
    console.warn(`Kyle viewer: environment warm-up stopped (${errMsg(err)})`);
    warm.ready = true;
  }
  if (LOADER) {
    const total = (warm.w.stats?.textures ?? 0) + (warm.w.stats?.meshes ?? 0);
    LOADER.warm(warm.ready ? total : total - (warm.w.left ?? total), total);
  }
  if (warm.ready) envInfo.warm = warm.w?.stats ?? null;
}

/** Live: the environment arrived while Kyle shows under the sky snapshot. Called right after a frame was drawn:
 *  that frame becomes an overlay that fades out once the environment's first frames are up (it also hides the
 *  shader compile of the first environment frame). */
function swapInEnvironment() {
  // under the loading screen nobody sees the early frame: no overlay (it would cross-fade a still of Kyle on the backdrop)
  let overlay = null;
  if (!LOADER?.covering) {
    const src = renderer.domElement;
    overlay = document.createElement('canvas');
    overlay.className = 'km-fade';
    overlay.width = src.width; overlay.height = src.height;
    overlay.getContext('2d')?.drawImage(src, 0, 0);
    document.body.insertBefore(overlay, status);
  }
  load.swap = { busy: true, overlay, wait: 2 };
  const early = load.earlyLight;
  attachEnvironment(load.pending);
  prepareCharacter(charGltf).then(() => {
    // the sky snapshot's PMREM target is free once the environment's light replaced it (it stayed allocated,
    // ~6 MB of GPU memory); without a dome the light is a new snapshot, and noEnvLighting freed the old one
    if (early && load.earlyLight === early) { early.dispose(); load.earlyLight = null; }
    load.swap.busy = false;
    markReady();
    showProgress();
  }).catch((err) => {       // the light could not be rebuilt: keep what there is, say so
    console.error(err);
    load.swap.busy = false;
    load.notes.push(`subject light: ${errMsg(err)}`);
    showProgress();
  });
}

function stepSwapFade() {
  const sw = load.swap;
  if (!sw || sw.busy || sw.wait < 0) return;
  if (sw.wait-- > 0) return;                       // the environment's first frames (and shader compiles) first
  const { overlay } = sw;
  if (!overlay) { load.swap = null; return; }      // swapped under the loading screen
  let gone = false;
  const remove = () => { if (!gone) { gone = true; overlay.remove(); load.swap = null; } };
  overlay.addEventListener('transitionend', remove, { once: true });
  setTimeout(remove, 2500);
  overlay.style.opacity = '0';
}

/** The environment failed. Live: Kyle stays under its sky snapshot; ?capture: the capture fails (start). */
function environmentFailed(err) {
  LOADER?.complete('env');
  load.env = 'failed';
  load.pending = null;
  envInfo.error = errMsg(err);
  if (CAPTURE !== null) return;
  console.warn(`Kyle viewer: environment failed (${errMsg(err)}); using its sky snapshot only`);
  envInfo.mode = 'sky-fallback';
  load.notes.push(`environment failed: ${errMsg(err)}`);
  if (character) markReady();
  showProgress();
}

function markReady() {
  if (window.__kyle.ready) return;
  window.__kyle.ready = true;
  if (env?.tint && character) skyTintSetup ??= setupSkyTint();
}

// ---------------------------------------------------------------- the sky's colour (round 10)
/** Kyle's light: every character material's environment map and its brightness scale (what prepareCharacter set, or a
 *  tinted rebuild). The same map object keeps every program; a new one of the same size reuses the compiled ones. */
function setCharacterLight(texture, scale) {
  charGltf.scene.traverse((o) => {
    if (!o.isMesh) return;
    for (const m of Array.isArray(o.material) ? o.material : [o.material]) {
      if (!m || !('envMap' in m)) continue;
      m.envMap = texture;
      m.envMapIntensity = scale;
    }
  });
}

/** Once the environment's light is in: Kyle's light follows the sky's colour (a LightSlot next to the scenery's), the
 *  ?skytint colour is applied at once, and the live view gets the picker. Resolves when the start colour is fully lit. */
async function setupSkyTint() {
  const t = env.tint;
  if (t.sceneSlot) { t.sceneSlot.strength = SKY_TINT_LIGHT.scene; t.tint.relight(); }
  subjectSlot = t.tint.addLight(new LightSlot({
    name: 'kyle', strength: SKY_TINT_LIGHT.subject, mult: envInfo.subjectMultiplier,
    original: { texture: subjectLight, scale: 1 },
    build: t.buildProbe, apply: setCharacterLight,
  }));
  envInfo.skyTint = { anchor: { hue: +t.anchor.hue.toFixed(1), chroma: +t.anchor.chroma.toFixed(4), measured: t.anchor.measured }, light: SKY_TINT_LIGHT };
  if (SKY_TINT_ARG !== null && !t.tint.set(SKY_TINT_ARG, { instant: true })) {
    console.warn(`Kyle viewer: ?skytint=${SKY_TINT_ARG} is not a preset or a colour`);
  }
  if (CAPTURE === null && !INSPECT) {
    try { createSkyColorUI({ tint: t.tint, anchor: t.anchor, presets: SKY_TINT_PRESETS, before: status }); } catch (err) {
      console.warn(`Kyle viewer: no sky colour picker (${errMsg(err)})`);
    }
  }
}

// three.js always creates its WebGL context with an alpha channel, and alpha-to-coverage fragments (the hair cards
// and shell, the environment's foliage) write their alpha into the samples they cover: drawn straight to the canvas
// (?nolens, ?noenv, the early frame), those edges kept alpha down to ~0.47 (80,499 px at the photo framing), which
// the page composites with its own background and a capture's PNG un-premultiplies (brighter, harder-looking hair
// edges: the no-lens fringe measured 0.73 of the photo's Laplacian detail instead of 0.56). The lens's last pass
// writes alpha 1; without it, this pass sets the canvas's alpha to 1 and keeps its colour (?alpha keeps the
// transparency it asks for).
function makeOpaquePass() {
  const mesh = new THREE.Mesh(new THREE.PlaneGeometry(2, 2), new THREE.ShaderMaterial({
    vertexShader: 'void main() { gl_Position = vec4( position.xy, 0.0, 1.0 ); }',
    fragmentShader: 'void main() { gl_FragColor = vec4( 0.0, 0.0, 0.0, 1.0 ); }',
    blending: THREE.CustomBlending,
    blendEquation: THREE.AddEquation, blendSrc: THREE.ZeroFactor, blendDst: THREE.OneFactor,              // colour: kept
    blendEquationAlpha: THREE.AddEquation, blendSrcAlpha: THREE.OneFactor, blendDstAlpha: THREE.ZeroFactor, // alpha: 1
    depthTest: false, depthWrite: false,
  }));
  mesh.frustumCulled = false;
  const opaqueScene = new THREE.Scene();
  opaqueScene.add(mesh);
  const quadCam = new THREE.OrthographicCamera(-1, 1, 1, -1, 0, 1);
  return () => {
    const autoClear = renderer.autoClear;
    renderer.autoClear = false;
    renderer.setRenderTarget(null);
    renderer.render(opaqueScene, quadCam);
    renderer.autoClear = autoClear;
  };
}
// made on first use: only the no-lens paths need it
let opaqueCanvas = null;

/** Draw the scene the viewer's way (the lens when there is one, else straight to the canvas, made opaque). */
function drawScene(cam = camera) {
  strands?.setView?.(cam);           // ---- hair (web port 2026-12-04): the hybrid's view takeover for this camera ----
  if (env) env.render(scene, cam);
  else { renderer.setRenderTarget(null); renderer.render(scene, cam); }
  if (!ALPHA && !env?.lens) (opaqueCanvas ??= makeOpaquePass())();
}

function renderFrame() {
  if (!renderer.domElement.width || !renderer.domElement.height) return;
  renderer.info.reset();
  drawScene(camera);
}

/** A capture failed: no PNG, captured = null, error = message, and the status says so (for good in ?capture). */
function captureFailed(msg) {
  window.__kyle.captured = null;
  window.__kyle.error = msg;
  if (CAPTURE !== null) { load.sticky = msg; showProgress(); } else setStatus(msg);
  return false;
}

async function capture(name) {
  if (!/^[a-z0-9-]+$/.test(String(name))) return captureFailed(`capture name must match [a-z0-9-]+ (got "${name}")`);
  character?.freeze();
  breeze?.freeze();                  // (live only: under ?capture there is no breeze at all)
  env?.setTime(0);
  renderer.setPixelRatio(1);
  renderer.setSize(photo.width, photo.height, false);
  camera.clearViewOffset();          // the photo framing: no menu shift (applyShift puts it back in the live view)
  shift.applied = null;
  camera.aspect = photo.width / photo.height;
  camera.fov = photo.vfov / DEG;
  camera.updateProjectionMatrix();
  camera.position.copy(photo.camPos);
  camera.quaternion.copy(baseQuat);
  camera.updateMatrixWorld();
  env?.lens?.resize(1);              // a 1:1 PNG: no display upscale to compensate for
  // (fix pass) the hair and the shadow atlases for this pose and view (only when either is on: ?capture alone stays as it was)
  if (strandHairState === 'on' || shadows) settleStill(camera);
  renderFrame();
  const blob = await new Promise((resolve) => renderer.domElement.toBlob(resolve, 'image/png'));
  let res;
  try { res = await fetch(`/__capture?name=${encodeURIComponent(name)}`, { method: 'POST', body: blob }); } catch (err) { res = { ok: false, status: err.message }; }
  const ok = !!res.ok;
  if (ok) {
    window.__kyle.captured = `kylemodel/previews/${name}.png`;
    window.__kyle.error = null;
    if (CAPTURE !== null) { load.sticky = `captured kylemodel/previews/${name}.png`; showProgress(); }
    else setStatus(`captured kylemodel/previews/${name}.png`);
  } else captureFailed(`capture failed (${res.status})`);
  if (CAPTURE === null) {            // called from the console in live mode: back to the live view
    renderer.setPixelRatio(pixelRatioFor());
    onResize();
    character?.unfreeze();
    breeze?.unfreeze();
  }
  return ok;
}

async function start() {
  showProgress();
  let envPromise = null;
  if (!NOENV) {
    const envOpts = {
      haze: !params.has('nohaze'), lens: !params.has('nolens'), onProgress: onProgress('env'), attach: false,
      sky: SKY, tint: SKY_TINT_ON, hazeValley: HAZE_VALLEY,
    };
    envPromise = delay(ENV_DELAY).then(() => loadEnvironment(renderer, scene, ENV_URL, envOpts));
    // ---- phone (2026-12-05): the phone file missing (not built, not deployed): the full environment instead ----
    if (PHONE_ENV) {
      envPromise = envPromise.catch((err) => {
        console.warn(`Kyle viewer: ${PHONE_ENV} did not load (${errMsg(err)}): the full environment instead`);
        envInfo.url = ENV_URL_DEFAULT;
        return loadEnvironment(renderer, scene, ENV_URL_DEFAULT, envOpts);
      });
    }
    envPromise.then((e) => { phoneEnvironment(e); setupRealism(e); load.pending = e; load.env = 'ready'; progress.env = 1; LOADER?.complete('env'); showProgress(); }, environmentFailed);
  }
  const charResult = await delay(MODEL_DELAY).then(loadCharacterGltf);
  if (!charResult.fallback) startStrandHairFetch();      // ---- hair (web port 2026-12-04): after the GLB (fix pass) ----
  load.modelIn = true;
  progress.model = 1;
  LOADER?.complete('model');
  if (charResult.fallback) load.notes.push('kylemodel.glb not found: showing the placeholder');
  if (DEBUG) load.debug = `loaded ${charResult.url}`;
  charGltf = charResult.gltf;
  setDrawKeys(charGltf, DRAW_BASE.character);
  setupPhoto(charGltf);

  if (CAPTURE !== null && envPromise) {
    // a capture is the photo framing in the environment, or nothing: it never falls back to the sky snapshot
    let e;
    try { e = await envPromise; } catch (err) { throw new Error(`environment failed (${errMsg(err)}): no capture`); }
    setupRealism(e);
    attachEnvironment(e);
  } else if (load.env === 'ready') attachEnvironment(load.pending);   // it came first: no early frame
  try {
    await prepareCharacter(charGltf);   // under the environment's light, or its sky snapshot until it arrives
  } catch (err) {
    // live, environment still on its way: without its sky snapshot (missing texture) there is no early frame;
    // wait for the environment instead (if that fails too, both errors end in 'Load error')
    if (CAPTURE !== null || !envPromise || env) throw err;
    console.warn(`Kyle viewer: no early frame (${errMsg(err)}); waiting for the environment`);
    attachEnvironment(await envPromise);
    await prepareCharacter(charGltf);
  }
  character = new KyleCharacter(charGltf, { restGazeTarget: photo.camPos, seed: SEED });
  // the breeze reads the hair's and the cords' rest positions from the bones: before the idle's first update
  if (BREEZE_GAIN > 0 && !charResult.fallback) breeze = new Breeze(charGltf, { strength: BREEZE_GAIN, seed: SEED ?? 0 }).install();
  // the strands read the hair shell's rest transform the same way (bones at rest)
  // ---- hair (web port 2026-12-04): the shell's patch also carries the hybrid's cut (STRAND_HAIR_ON; ?nostrands then only
  // turns the round-12 pattern and the N1 lock off) ----
  if ((STRANDS_ON || STRAND_HAIR_ON) && !charResult.fallback) {
    strands = new HairStrands(charGltf, {
      photoCam: { camPos: photo.camPos, quat: baseQuat, vfov: photo.vfov, aspect: photo.width / photo.height },
      lock: !params.has('nolock'), hybrid: STRAND_HAIR_ON,
    }).install();
    strands.enabled = STRANDS_ON;
  }
  if (STRAND_HAIR_ON && strands?.hb) strandHairReady = setupStrandHair();
  else if (STRAND_HAIR_ON) strandHairState = 'failed';
  // ---- end hair ----
  // ---- shadows (web port 2026-12-04) ----
  // after the materials' other patches, before the first frame and the environment's warm-up (both then compile the
  // patched programs; the depth atlases' programs compile here, under the loading screen)
  if (SHADOWS_ON && !charResult.fallback) await setupShadows();
  // ---- end shadows ----
  Object.assign(window.__kyle, { character, gltf: charGltf, model: charResult.url, photo });
  updateLensSubject();

  if (INSPECT) {
    camera.near = 0.02;
    controls = new OrbitControls(camera, renderer.domElement);
    controls.target.copy(character.getEyeMid());
    controls.enableDamping = true;
    controls.dampingFactor = 0.08;
    controls.minDistance = 0.12;
    controls.maxDistance = NOENV ? 8 : 60;
    camera.fov = photo.vfov / DEG;
    controls.update();
  }
  onResize();
  if (load.env !== 'loading' && load.env !== 'ready') markReady();
  showProgress();
  if (UI_ON) setupUI();
  if (CAPTURE !== null) {                                      // a still frame: no animation loop
    if (skyTintSetup) await skyTintSetup;                      // ?skytint: the sky and the lights in that colour first
    if (strandHairReady) await strandHairReady;                // ---- hair (web port 2026-12-04): ?strandhair ----
    await capture(CAPTURE);
    return;
  }

  let frames = 0, acc = 0, kyleDrawn = false;
  /** One frame of the live view: idle, camera, draw, then the environment swap / fade. */
  const frame = (dt) => {
    if (frameWaits.length) runFrameWaits();                   // ---- hair (fix pass): the strands' install ----
    if (PHONE) { env?.sky?.update(dt * PHONE.skyRate); env?.tint?.tint.update(dt); }   // ---- phone: still scenery (no wind), slow sky ----
    else env?.update(dt);
    character.update(dt);
    breeze?.update(dt);
    if (controls) {
      // keep the near plane proportional to the orbit distance (close-ups without z-fighting far away)
      camera.near = THREE.MathUtils.clamp(camera.position.distanceTo(controls.target) * 0.05, 0.005, 0.3);
      camera.updateProjectionMatrix();
      controls.update();
    } else {
      steer(dt);
      if (UI_ON) applyShift(dt);
    }
    strands?.update(dt, camera);                               // (round 12b) the left-ear lock's switch
    stepStrandHair(dt);                                        // ---- hair (web port 2026-12-04): the hybrid's mix ----
    if (shadows) strands?.setView?.(camera);                   // (the shadow atlases cast the hair as this view draws it)
    shadows?.update();                                         // ---- shadows (web port 2026-12-04): the pose's maps if it moved ----
    renderFrame();
    if (!kyleDrawn) { kyleDrawn = true; LOADER?.kyle(); }      // the loading screen: Kyle is on screen (under it)
    if (load.env === 'ready' && !load.swap) {
      load.warm ??= startWarm(load.pending);
      if (load.warm.ready) { load.warm = null; swapInEnvironment(); }   // after the draw: the overlay copies this frame
      else stepWarm();
    }
    stepSwapFade();
    if (LOADER?.covering) checkReveal();
    if (UI_ON) { checkStable(); ui?.update(look.x, look.y); tintUI(); }
    if (DEBUG) {
      frames++; acc += dt;
      if (acc > 1) {
        const i = renderer.info.render;
        load.debug = `${Math.round(frames / acc)} fps · ${i.calls} draws · ${(i.triangles / 1000).toFixed(0)}k tris · vfov ${(camera.fov).toFixed(1)}°`;
        showProgress();
        frames = 0; acc = 0;
      }
    }
  };
  // harnesses: step the live view by hand when the page's requestAnimationFrame is paused (hidden tab)
  window.__kyle.step = (dt = 1 / 60) => frame(Math.min(Math.max(+dt || 0, 0), 0.1));
  // ---- phone (2026-12-05): frames at PHONE.fps; none while a section's sheet covers the screen (portrait) ----
  const cap = PHONE ? new FrameCap(PHONE.fps) : null;
  let drawn = false;                                           // a frame drawn since the last resize (setSize clears the canvas)
  if (cap) addEventListener('resize', () => { drawn = false; });
  const covered = () => PHONE && UI_ON && !!ui && drawn && !LOADER?.covering && camera.aspect < SHIFT.fromAspect
    && ui.state !== 'title' && ui.state !== 'menu' && !load.swap && !load.warm && load.env !== 'ready'
    && strandHairMix.s === strandHairMix.target && !env?.tint?.tint?.moving;       // a sky colour on its way: keep drawing
  renderer.setAnimationLoop((now) => {
    if (cap) {
      if (document.hidden || covered()) { cap.reset(); timer.update(now); return; }
      if (!cap.tick(now)) return;
      if (phonePR.dirty) { phonePR.dirty = false; onResize(); }
      drawn = true;
    }
    timer.update(now);
    const raw = timer.getDelta();
    frame(Math.min(raw, 0.1));
    if (shadows || strandHair) governShadows(raw);             // ---- shadows (polish H6, fix pass): steps down when slow ----
  });
}

window.__kyle = {
  THREE, renderer, scene, camera, envInfo, character: null, ready: false,
  get env() { return env; }, get framing() { return frameInfo; }, get controls() { return controls; },
  get envState() { return load.env; },      // 'off' | 'loading' | 'ready' (downloaded, swapped in at the next frame) | 'attached' | 'failed'
  framingFor: (aspect) => (photo.camPos ? framing(aspect) : null),      // checks: the framing at any aspect
  baseQuat,
  subjectSoften: SUBJECT_SOFTEN, subjectVeil: SUBJECT_VEIL,
  // (round 10) the sky's colour: set('lavender' | '#b9a3e3' | params, { instant, duration }), settle(), params, target, slots
  get skyTint() {
    const t = env?.tint?.tint;
    return t ? {
      set: (spec, opts) => t.set(spec, opts), settle: (ms) => t.settle(ms), presets: SKY_TINT_PRESETS.map((p) => p.id),
      get params() { return { ...t.current }; }, get target() { return { ...t.target }; }, anchor: env.tint.anchor,
      slots: t.slots, setup: skyTintSetup,
    } : null;
  },
  capture: (name) => capture(name),
  get breeze() { return breeze; },          // (round 11) breeze.js: strength, freeze(), unfreeze(), getState()
  get strands() { return strands; },        // (round 12) hair_strands.js: enabled, debug, P (STRANDS) + retune()
  // ---- hair (web port 2026-12-04) ----
  get strandHair() { return strandHair; },  // strand_hair.js: enabled, debug, P (STRAND_HAIR), setCount(n), makeDepthMaterial()
  get strandHairState() { return { state: strandHairState, mix: strandHairMix.s, phone: !!strandHair && strandHair.count < strandHair.N, count: strandHair?.count ?? null }; },
  strandHairReady: () => strandHairReady,
  setStrandHairMix: (v) => { strandHairMix.s = strandHairMix.target = Math.min(1, Math.max(0, +v || 0)); stepStrandHair(0); },   // harnesses
  settle: (cam) => settleStill(cam),        // (polish H4) stills: hair + shadows as a function of pose and view only
  // ---- end hair ----
  get real() { return envReal; },           // (2026-12-04) env_real.js: P (params), sync(), set(on); the defocus: env.lens.setDof
  // ---- shadows (web port 2026-12-04) ----
  get shadows() { return shadows; },        // kyle_shadows.js: update(force), strength, absolute, enabled, debug, P + retune(), stats
  shadowGovernor: shadowGov,                // (polish H6) on, limit, window, grace, fake (ms per frame), log
  softwareGL: () => SOFTWARE_GL,            // (fix pass) the renderer string read as a software renderer
  addShadowCaster: (object, opts) => addShadowCaster(object, opts),   // { makeDepthMaterial, visible }
  // ---- end shadows ----
  get ui() { return ui; },                  // (2026-12-02) portfolio_ui.js: state, go('title' | 'menu' | 'portfolio' | ...)
  get shift() { return { ...shift, share: shiftShare(camera.aspect) }; },   // the menu's camera shift
  // harnesses: draw with any camera through the viewer's pipeline (lens, or the opaque canvas: see makeOpaquePass)
  render: (cam = camera) => drawScene(cam),
};
start().catch((err) => {
  console.error(err);
  const msg = errMsg(err);
  window.__kyle.captured = null;
  window.__kyle.error = msg;
  load.sticky = `Load error: ${msg}`;
  showProgress();
  LOADER?.fail('error', msg);
});
