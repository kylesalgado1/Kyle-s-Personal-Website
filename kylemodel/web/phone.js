// Phone mode (2026-12-05, iPhone round): the same site, made to run smoothly on a phone.
//
// The user's brief: on the phone, stop the background movement and keep a little, gentle movement on the sky and on Kyle.
// So on a phone the scene is a still photograph that breathes:
//   * the scenery is still: no wind in the trees and ground cover (the environment's wind clips are not advanced) and no
//     look-around (the camera stays at the photo's camera; dragging does not move it);
//   * the sky drifts slowly (its clock at SKY_RATE) and Kyle keeps his idle (breathing, blinks, small eye movements,
//     glances) with a lighter breeze in the hair (BREEZE);
//   * since everything that still moves is slow, the frame rate is capped at FPS: half an iPhone's GPU work at 60 Hz,
//     a cooler phone and a longer battery, and every frame on time instead of a 60 fps target the phone keeps missing;
//   * the scenery comes from sunset-environment.phone.glb (sunset-environment/tools/phone.mjs: textures at half size,
//     far trees' foliage thinned, far houses simplified; 25.4 MB instead of 37 MB, ~2.5x less texture memory: iOS Safari
//     reloads a tab that uses too much). Kyle is drawn exactly as on the desktop. If that file is missing the full one loads;
//   * while a section's sheet covers the screen (portrait), nothing is drawn: the canvas keeps its last frame behind the
//     glass, so the sheet scrolls without the GPU re-blurring a changing frame under it.
//
// On: a phone (coarse pointer and a screen under 600 px on its short side), never under ?capture or ?inspect.
// ?phone forces it on (a desktop browser, to try it), ?nophone forces it off. ?phonefps=<n> (10-120) another cap.
// Off: nothing in the viewer changes (desktop and tablets are as before, bit for bit).

/** The phone settings, or null when phone mode is off. */
export function phoneMode(params, { capture = false, inspect = false } = {}) {
  if (capture || inspect || params.has('nophone')) return null;
  const forced = params.has('phone');
  const coarse = typeof matchMedia === 'function' && matchMedia('(pointer: coarse)').matches;
  const short = Math.min(screen?.width || 9999, screen?.height || 9999);
  if (!forced && !(coarse && short < 600)) return null;
  const fps = Number(params.get('phonefps'));
  return {
    envUrl: '../../sunset-environment/sunset-environment.phone.glb',
    fps: Number.isFinite(fps) && fps >= 10 && fps <= 120 ? fps : FPS,
    skyRate: SKY_RATE,
    breeze: BREEZE,
    // the safety governor (main.js shadowGov): at the cap every frame takes ~1000 / fps ms, so "slow" means missing the cap
    govLimit: 1000 / (Number.isFinite(fps) && fps >= 10 && fps <= 120 ? fps : FPS) + 8,
    // its last step, after the shadows and the strand hair: a lower pixel ratio (the canvas is upscaled by the browser)
    pixelRatioSteps: [1.6, 1.35],
  };
}

const FPS = 30;          // the frame-rate cap
const SKY_RATE = 0.5;    // the sky's clock: clouds drift at half the desktop's speed
const BREEZE = 0.6;      // the breeze in the hair, x the desktop's

/** A frame limiter for setAnimationLoop: tick(now) is true when a frame is due (dt in .dt, seconds since the last one).
 *  A frame is due once at least 1/fps s minus a quarter of a display interval has passed, so a 60 Hz display draws every
 *  2nd vsync and a 120 Hz one every 4th, without drifting to every 3rd / 5th on jitter. */
export class FrameCap {
  constructor(fps) { this.min = 1000 / fps; this.last = null; this.dt = 0; this.vsync = 1000 / 60; this.prev = null; }
  tick(now) {
    if (this.prev !== null) { const d = now - this.prev; if (d > 4 && d < 40) this.vsync += (d - this.vsync) * 0.05; }
    this.prev = now;
    if (this.last === null) { this.last = now; this.dt = 0; return true; }
    const since = now - this.last;
    if (since < this.min - this.vsync * 0.25) return false;
    this.last = now; this.dt = since / 1000;
    return true;
  }
  /** after a pause (a covered screen, a hidden tab): the next frame is due at once and steps a short dt */
  reset() { this.last = null; this.prev = null; }
}
