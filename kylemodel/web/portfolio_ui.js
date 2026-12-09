// The portfolio UI (2026-12-02): a title over the sky ("Kyle Salgado / Computer Science Student"); clicking it shifts the
// camera (main.js: a lens shift, the camera stays at the photo's camera) so Kyle stands on the left, and a 3D menu of
// translucent, perspective-tilted panels (Portfolio, Experience, Education, Info) flies in on the right. A menu entry opens
// a glass panel with that section, filled from content.js (the user's fill-in template; images in web/content/).
//
// DOM + CSS 3D, not three.js meshes: crisp text, real links and focus, and none of the scene's lens / haze / sky tint on it.
// It still reads as part of the scene: the stack tilts and slides a little with the camera's look-around (update()).
//
// States: 'title' -> 'menu' -> a section id. Esc / Back goes one level up; the URL hash follows (#menu, #portfolio, ...),
// so a reload lands on the same view and the browser's Back button works.
//
//   const ui = createPortfolioUI({ content, before: statusEl, hooks: { setShift, setReading, glance, stable } });
//   each frame: ui.update(lookX, lookY)          // the camera's look-around, -1..1
//
// hooks.setShift(bool): the camera shift on / off.  hooks.setReading(bool): a section is open (main.js calms the
// look-around).  hooks.glance(DOMRect | null): Kyle glances toward a hovered menu entry (null: back to the viewer).
// hooks.stable: a promise that resolves once the camera may shift (the environment's fade-in is over).

const SECTIONS = ['portfolio', 'experience', 'education', 'info'];
const DEFAULT_LABELS = { portfolio: 'Portfolio', experience: 'Experience', education: 'Education', info: 'Info' };
// widths of the menu panels (share of the stack's width), like the staggered stack of the reference
const WIDTHS = [1, 0.9, 0.78, 0.86, 0.72, 0.82];

// The UI's colours (sRGB 0-255), all made for the pink sky. They live in CSS variables (--kp-<name>: "r g b") so the UI can
// follow the sky's colour: main.js passes the sky's grade (sky_tint.js gradeSrgb) to ui.tint() whenever the sky's colour
// moves, and each of these goes through the same hue remap as the sky, at its own brightness (the original sky: these, exactly).
const PALETTE = {
  pink: [244, 184, 228], lilac: [206, 164, 230],              // the menu panels' glass
  'pink-hi': [252, 206, 240], 'lilac-hi': [222, 186, 244],    // ... hovered
  glow: [255, 236, 248], rose: [255, 209, 236], text: [251, 238, 247],   // light tints: borders, chips, the section's text
  shade: [120, 50, 110], 'shade-2': [60, 20, 60], ink: [90, 30, 80], drop: [70, 20, 70],   // text and drop shadows
  badge: [46, 24, 48], panel: [58, 30, 62], 'panel-2': [34, 18, 40], deep: [20, 6, 26], night: [16, 6, 20],   // dark glass
};
const DEFAULT_ACCENT = '#ffd1ec';
// the title's call to action: "Tap" on touch screens (phone round, 2026-12-05)
const TOUCH = typeof matchMedia === 'function' && matchMedia('(hover: none) and (pointer: coarse)').matches;
/** content.js's hint (default "Click to explore"), with a leading "Click" read as "Tap" on touch screens */
const hintText = (h) => { const t = h || 'Click to explore'; return TOUCH ? t.replace(/^click\b/i, (m) => (m[0] === 'c' ? 'tap' : 'Tap')) : t; };
const PALETTE_VARS = Object.entries(PALETTE).map(([k, c]) => `--kp-${k}: ${c.join(' ')};`).join(' ');

const CSS = `
.kp { position: fixed; inset: 0; z-index: 2; pointer-events: none; color: #fff;
  font-family: var(--kp-font, "Avenir Next", ui-rounded, "SF Pro Rounded", "Segoe UI Variable Display", "Segoe UI", system-ui, sans-serif);
  -webkit-tap-highlight-color: transparent; --kp-accent: ${DEFAULT_ACCENT}; --lx: 0; --ly: 0; ${PALETTE_VARS} }
.kp :where(button) { font: inherit; color: inherit; }
.kp :where(a) { color: inherit; }
.kp :focus-visible { outline: 2px solid var(--kp-accent); outline-offset: 3px; }
.kp [inert] { pointer-events: none !important; }

/* ------------------------------------------------ title */
.kp-title { position: absolute; left: 50%; top: max(5vh, 22px); transform: translateX(-50%); width: max-content; max-width: 94vw; pointer-events: auto; cursor: pointer;
  background: none; border: 0; padding: 10px 26px 14px; text-align: center; perspective: 700px; opacity: 0;
  transition: opacity .9s ease .2s; }
.kp.kp-in .kp-title { opacity: 1; }
.kp-title-in { display: block; transform-style: preserve-3d; transition: transform .7s cubic-bezier(.2,.8,.2,1), opacity .5s ease, filter .5s ease;
  transform: rotateY(calc(var(--lx) * -7deg)) rotateX(calc(var(--ly) * 6deg)); }
.kp-name { display: block; font-size: clamp(34px, 6.4vw, 88px); line-height: 1; font-weight: 800; letter-spacing: .02em;
  text-shadow: 0 2px 0 rgb(var(--kp-shade) / .35), 0 6px 26px rgb(var(--kp-shade-2) / .45); transform: translateZ(30px); }
.kp-tag { display: block; margin-top: .55em; font-size: clamp(13px, 1.5vw, 20px); font-weight: 600; letter-spacing: .32em; text-transform: uppercase;
  opacity: .92; text-shadow: 0 2px 12px rgb(var(--kp-shade-2) / .55); transform: translateZ(14px); }
.kp-hint { display: inline-flex; align-items: center; gap: .5em; margin-top: 1.3em; padding: .45em 1.1em; border-radius: 999px; font-size: clamp(12px, 1.1vw, 14px);
  font-weight: 600; letter-spacing: .12em; text-transform: uppercase; background: rgb(var(--kp-glow) / .16); border: 1px solid rgba(255, 255, 255, .32);
  -webkit-backdrop-filter: blur(8px); backdrop-filter: blur(8px); transition: background .25s ease, transform .25s ease; }
.kp-hint::after { content: "›"; font-size: 1.35em; line-height: .8; animation: kp-nudge 1.6s ease-in-out infinite; }
.kp-title:hover .kp-hint, .kp-title:focus-visible .kp-hint { background: rgb(var(--kp-glow) / .3); transform: translateY(-1px); }
.kp-title:hover .kp-title-in { transform: rotateY(calc(var(--lx) * -7deg)) rotateX(calc(var(--ly) * 6deg)) translateZ(18px); }
@keyframes kp-nudge { 0%, 100% { transform: translateX(0); } 50% { transform: translateX(4px); } }
.kp[data-state]:not([data-state="title"]) .kp-title { pointer-events: none; }
.kp[data-state]:not([data-state="title"]) .kp-title-in { opacity: 0; filter: blur(6px);
  transform: translateZ(-260px) translateY(-30px) rotateX(18deg); }

/* ------------------------------------------------ badge (top left, back to the title) */
.kp-badge { position: absolute; left: max(18px, env(safe-area-inset-left, 0px)); top: max(14px, env(safe-area-inset-top, 0px)); pointer-events: auto; cursor: pointer;
  display: flex; flex-direction: column; align-items: flex-start; padding: 8px 14px 9px; border-radius: 14px 18px 14px 20px;
  background: rgb(var(--kp-badge) / .22); border: 1px solid rgb(var(--kp-glow) / .25); -webkit-backdrop-filter: blur(10px); backdrop-filter: blur(10px);
  opacity: 0; transform: translateY(-10px); transition: opacity .5s ease, transform .5s ease, background .2s ease; text-align: left; }
.kp-badge b { font-size: 16px; letter-spacing: .03em; }
.kp-badge span { font-size: 10.5px; letter-spacing: .22em; text-transform: uppercase; opacity: .85; margin-top: 2px; }
.kp-badge:hover { background: rgb(var(--kp-badge) / .38); }
.kp[data-state]:not([data-state="title"]) .kp-badge { opacity: 1; transform: none; transition-delay: .5s, .5s, 0s; }
.kp[data-state="title"] .kp-badge { pointer-events: none; }

/* ------------------------------------------------ résumé link (top right, always there: the plain page opens in a new tab) */
.kp-resume { position: absolute; right: max(18px, env(safe-area-inset-right, 0px)); top: max(14px, env(safe-area-inset-top, 0px)); pointer-events: auto; cursor: pointer;
  display: inline-flex; align-items: center; gap: .5em; padding: 9px 16px 10px; border-radius: 18px 14px 20px 14px; text-decoration: none;
  font-size: 13px; font-weight: 700; letter-spacing: .14em; text-transform: uppercase; line-height: 1.2; color: #fff;
  background: rgb(var(--kp-badge) / .3); border: 1px solid rgb(var(--kp-glow) / .3); -webkit-backdrop-filter: blur(10px); backdrop-filter: blur(10px);
  box-shadow: 0 6px 20px rgb(var(--kp-deep) / .25), inset 0 1px 0 rgba(255, 255, 255, .16);
  opacity: 0; transform: translateY(-10px); animation: kp-resume-in .6s ease 1.2s forwards; transition: background .2s ease, transform .2s ease; }
.kp-resume svg { width: 14px; height: 14px; flex: none; opacity: .85; }
.kp-resume:hover { background: rgb(var(--kp-badge) / .5); transform: translateY(-1px); }
@keyframes kp-resume-in { to { opacity: 1; transform: none; } }
/* a section panel on a wide screen starts below it */
.kp[data-state="section"] .kp-panel { top: max(calc(4vh + 44px), 66px); }

/* ------------------------------------------------ the 3D menu */
.kp-menu { position: absolute; left: 57%; top: 52%; width: min(420px, 35vw); transform: translateY(-50%); perspective: 720px; perspective-origin: 0% 50%; }
.kp-stack { list-style: none; margin: 0; padding: 0; display: flex; flex-direction: column; gap: clamp(12px, 2.2vh, 22px); transform-style: preserve-3d;
  transform: translateX(calc(var(--lx) * -16px)) translateY(calc(var(--ly) * -8px)) rotateY(calc(-30deg - var(--lx) * 6deg)) rotateX(calc(var(--ly) * 4deg)); }
.kp-stack li { transform-style: preserve-3d; }
.kp-item { --w: 1; --i: 0; display: block; width: calc(var(--w) * 100%); min-width: 9em; pointer-events: auto; cursor: pointer; text-align: left;
  padding: .62em 1.15em .66em 1.05em; font-size: clamp(20px, min(2.7vw, 5.4vh), 38px); font-weight: 800; letter-spacing: .025em; line-height: 1.05;
  color: #fff; text-shadow: 0 2px 10px rgb(var(--kp-ink) / .35);
  background: linear-gradient(100deg, rgb(var(--kp-pink) / .62), rgb(var(--kp-lilac) / .5));
  border: 1px solid rgba(255, 255, 255, .42); border-radius: 12px 26px 14px 22px;
  box-shadow: 0 10px 30px rgb(var(--kp-drop) / .22), inset 0 1px 0 rgba(255, 255, 255, .35);
  -webkit-backdrop-filter: blur(7px) saturate(1.2); backdrop-filter: blur(7px) saturate(1.2);
  opacity: 0; transform: translateX(120px) translateZ(-240px) rotateY(-35deg);
  transition: transform .55s cubic-bezier(.2, .85, .25, 1) calc(var(--i) * 70ms), opacity .4s ease calc(var(--i) * 70ms),
    background .2s ease, box-shadow .2s ease; }
.kp-item small { display: block; margin-top: .3em; font-size: .36em; font-weight: 600; letter-spacing: .22em; text-transform: uppercase; opacity: .78; }
.kp[data-state="menu"] .kp-item { opacity: 1; transform: none; }
.kp[data-state="menu"] .kp-item:hover, .kp[data-state="menu"] .kp-item:focus-visible { transform: translateZ(46px) translateX(-10px);
  background: linear-gradient(100deg, rgb(var(--kp-pink-hi) / .8), rgb(var(--kp-lilac-hi) / .68)); box-shadow: 0 18px 40px rgb(var(--kp-drop) / .32), 0 0 0 1px rgba(255, 255, 255, .5),
  inset 0 1px 0 rgba(255, 255, 255, .5); transition-delay: 0s; }
.kp[data-state="menu"] .kp-item:active { transform: translateZ(20px) translateX(-4px); }
.kp:not([data-state="menu"]) .kp-item { pointer-events: none; transition-delay: calc((3 - var(--i)) * 40ms); }

/* ------------------------------------------------ the section panel */
.kp-panel { position: absolute; z-index: 1; right: max(3vw, 18px); top: max(4vh, 18px); bottom: 70px; width: min(660px, 50vw); pointer-events: auto;
  display: flex; flex-direction: column; border-radius: 18px 28px 18px 26px; overflow: hidden;
  background: linear-gradient(160deg, rgb(var(--kp-panel) / .62), rgb(var(--kp-panel-2) / .7)); border: 1px solid rgb(var(--kp-glow) / .28);
  box-shadow: 0 24px 70px rgb(var(--kp-deep) / .5), inset 0 1px 0 rgba(255, 255, 255, .18);
  -webkit-backdrop-filter: blur(18px) saturate(1.25); backdrop-filter: blur(18px) saturate(1.25);
  opacity: 0; transform: perspective(1200px) translateX(60px) rotateY(-14deg); transform-origin: 100% 50%;
  transition: opacity .35s ease, transform .5s cubic-bezier(.2, .85, .25, 1), visibility 0s linear .5s; visibility: hidden; }
.kp[data-state="section"] .kp-panel { opacity: 1; transform: perspective(1200px) rotateY(calc(var(--lx) * -1.5deg)); visibility: visible; transition-delay: 0s; }
.kp-head { display: flex; align-items: center; gap: 8px; padding: 10px 12px 10px 14px; border-bottom: 1px solid rgb(var(--kp-glow) / .14); }
.kp-close { flex: none; cursor: pointer; border: 1px solid rgb(var(--kp-glow) / .28); background: rgb(var(--kp-glow) / .1); border-radius: 999px;
  height: 34px; padding: 0 14px; font-size: 13px; font-weight: 650; letter-spacing: .04em; transition: background .2s ease; }
.kp-close { width: 34px; padding: 0; font-size: 19px; line-height: 1; margin-left: auto; }
.kp-close:hover { background: rgb(var(--kp-glow) / .24); }
.kp-tabs { display: flex; gap: 4px; min-width: 0; overflow-x: auto; scrollbar-width: none; }
.kp-tabs::-webkit-scrollbar { display: none; }
.kp-tab { flex: none; cursor: pointer; border: 0; background: none; padding: 7px 11px; border-radius: 999px; font-size: 13px; font-weight: 650; opacity: .72; transition: background .2s, opacity .2s; }
.kp-tab:hover { opacity: 1; background: rgb(var(--kp-glow) / .1); }
.kp-tab[aria-current="page"] { opacity: 1; background: rgb(var(--kp-glow) / .2); box-shadow: inset 0 0 0 1px rgb(var(--kp-glow) / .3); }
.kp-body { flex: 1; overflow: hidden auto; overflow-wrap: anywhere; overscroll-behavior: contain; padding: 22px 26px 30px; font: 15px/1.6 system-ui, -apple-system, "Segoe UI", sans-serif; color: rgb(var(--kp-text));
  scrollbar-width: thin; scrollbar-color: rgb(var(--kp-glow) / .35) transparent; }
.kp-body h2 { margin: 0 0 6px; font-family: var(--kp-font, "Avenir Next", ui-rounded, "SF Pro Rounded", "Segoe UI", system-ui, sans-serif);
  font-size: 34px; line-height: 1.1; font-weight: 800; letter-spacing: .02em; color: #fff; outline: none; }
.kp-intro { margin: 0 0 20px; opacity: .85; }
.kp-list { display: grid; gap: 16px; }
.kp-card { border-radius: 16px; background: rgb(var(--kp-glow) / .07); border: 1px solid rgb(var(--kp-glow) / .14); overflow: hidden; }
.kp-card-body { padding: 16px 18px 18px; }
.kp-card h3 { margin: 0; font-size: 19px; line-height: 1.25; color: #fff; }
.kp-sub { margin: 2px 0 0; font-size: 13.5px; opacity: .78; }
.kp-row { display: flex; gap: 14px; align-items: flex-start; }
.kp-row > .kp-main { flex: 1; min-width: 0; }
.kp-dates { margin: 3px 0 0; font-size: 12.5px; font-weight: 600; letter-spacing: .04em; color: var(--kp-accent); opacity: .9; }
.kp-card :where(p) { margin: 10px 0 0; }
.kp-card ul { margin: 10px 0 0; padding-left: 1.15em; }
.kp-card li { margin: 3px 0; }
.kp-label { margin: 14px 0 6px; font-size: 11px; font-weight: 700; letter-spacing: .18em; text-transform: uppercase; opacity: .65; }
.kp-chips { display: flex; flex-wrap: wrap; gap: 6px; margin-top: 12px; }
.kp-label + .kp-chips { margin-top: 0; }
.kp-chip { font-size: 12px; font-weight: 600; padding: 3px 10px; border-radius: 999px; background: rgb(var(--kp-rose) / .14); border: 1px solid rgb(var(--kp-rose) / .3); color: var(--kp-accent); }
.kp-links { display: flex; flex-wrap: wrap; gap: 8px; margin-top: 14px; }
.kp-link { display: inline-flex; align-items: center; gap: 6px; padding: 6px 13px; border-radius: 999px; font-size: 13px; font-weight: 650; text-decoration: none;
  background: rgb(var(--kp-glow) / .14); border: 1px solid rgb(var(--kp-glow) / .3); transition: background .2s ease; }
.kp-link::after { content: "↗"; font-size: .9em; opacity: .8; }
.kp-link:hover { background: rgb(var(--kp-glow) / .28); }
.kp-cover { display: block; width: 100%; aspect-ratio: 16 / 10; padding: 0; border: 0; cursor: zoom-in; background: rgba(0, 0, 0, .15); }
.kp-cover img, .kp-cover .kp-missing { width: 100%; height: 100%; object-fit: cover; display: block; }
.kp-thumbs { display: flex; gap: 8px; margin-top: 12px; flex-wrap: wrap; }
.kp-thumb { width: 84px; aspect-ratio: 16 / 10; padding: 0; border: 1px solid rgb(var(--kp-glow) / .2); border-radius: 8px; overflow: hidden; cursor: zoom-in; background: none; }
.kp-thumb img, .kp-thumb .kp-missing { width: 100%; height: 100%; object-fit: cover; display: block; font-size: 9px; }
.kp-logo { flex: none; width: 48px; height: 48px; border-radius: 12px; overflow: hidden; background: rgba(255, 255, 255, .1); }
.kp-logo img, .kp-logo .kp-missing { width: 100%; height: 100%; object-fit: cover; display: block; font-size: 8px; }
.kp-missing { display: grid; place-items: center; text-align: center; padding: 6px; box-sizing: border-box; font: 600 12px/1.3 system-ui, sans-serif;
  color: rgb(var(--kp-glow) / .8); border: 2px dashed rgb(var(--kp-glow) / .4); background: rgb(var(--kp-glow) / .06); word-break: break-all; }
.kp-about { display: flex; gap: 20px; align-items: flex-start; margin-bottom: 8px; }
.kp-photo { flex: none; width: 150px; aspect-ratio: 4 / 5; border-radius: 16px 22px 16px 20px; overflow: hidden; border: 1px solid rgb(var(--kp-glow) / .25); padding: 0; cursor: zoom-in; background: none; }
.kp-photo img, .kp-photo .kp-missing { width: 100%; height: 100%; object-fit: cover; display: block; }
.kp-about h3 { margin: 0 0 4px; font-size: 22px; color: #fff; }
.kp-about p { margin: 8px 0 0; }
.kp-details { display: grid; grid-template-columns: max-content 1fr; gap: 6px 16px; margin: 16px 0 0; }
.kp-details dt { font-size: 12px; font-weight: 700; letter-spacing: .12em; text-transform: uppercase; opacity: .65; padding-top: 2px; }
.kp-details dd { margin: 0; }
.kp-empty { opacity: .7; font-style: italic; }

/* ------------------------------------------------ lightbox */
.kp-lbroot { z-index: 10; }
.kp-lightbox { position: fixed; inset: 0; z-index: 10; display: grid; place-items: center; background: rgb(var(--kp-night) / .78); pointer-events: auto;
  -webkit-backdrop-filter: blur(6px); backdrop-filter: blur(6px); }
.kp-lightbox[hidden] { display: none; }
.kp-lightbox figure { margin: 0; max-width: 92vw; max-height: 88vh; display: flex; flex-direction: column; align-items: center; gap: 10px; }
.kp-lightbox img, .kp-lightbox .kp-missing { max-width: 92vw; max-height: 80vh; border-radius: 12px; box-shadow: 0 20px 60px rgba(0, 0, 0, .5); }
.kp-lightbox .kp-missing { width: min(560px, 80vw); aspect-ratio: 16 / 10; }
.kp-lightbox figcaption { font: 13px system-ui, sans-serif; opacity: .8; }
.kp-lb-btn { position: absolute; top: 50%; width: 46px; height: 46px; margin-top: -23px; border-radius: 50%; cursor: pointer; font-size: 24px;
  background: rgb(var(--kp-glow) / .16); border: 1px solid rgb(var(--kp-glow) / .3); }
.kp-lb-btn:hover { background: rgb(var(--kp-glow) / .3); }
.kp-lb-prev { left: 3vw; } .kp-lb-next { right: 3vw; }
.kp-lb-close { top: 3vh; right: 3vw; margin: 0; }

/* ------------------------------------------------ portrait screens and phones: Kyle stays centred, the menu sits on
   his hoodie, a section is a full-screen sheet */
@media (max-aspect-ratio: 19/20) {
  .kp-title { top: max(4vh, 18px, calc(env(safe-area-inset-top, 0px) + 10px)); width: 100%; padding: 8px 12px; }
  .kp-name { font-size: clamp(32px, 10vw, 64px); }
  .kp-menu { left: 50%; top: auto; bottom: calc(68px + env(safe-area-inset-bottom, 0px)); width: min(70vw, 380px); transform: translateX(-50%); perspective-origin: 0% 100%; }
  .kp-stack { gap: 8px; transform: translateX(calc(var(--lx) * -10px)) rotateY(calc(-16deg - var(--lx) * 4deg)) rotateX(calc(var(--ly) * 3deg)); }
  .kp-item { font-size: clamp(18px, 5vw, 26px); padding: .5em 1em .54em .95em; }
  .kp-panel { left: max(8px, env(safe-area-inset-left, 0px)); right: max(8px, env(safe-area-inset-right, 0px));
    top: max(8px, env(safe-area-inset-top, 0px)); bottom: max(8px, env(safe-area-inset-bottom, 0px)); width: auto; z-index: 3; border-radius: 18px; }
  .kp[data-state="section"]:not([data-state="title"]) .kp-badge { opacity: 0; pointer-events: none; }
  .kp[data-state="section"] .kp-resume { display: none; }
  .kp[data-state="section"] .kp-panel { top: max(8px, env(safe-area-inset-top, 0px)); }
  /* the centred title and the badge use the whole top edge of a portrait screen: the button moves to the bottom-left corner,
     level with the sky button */
  .kp-resume { top: auto; right: auto; left: max(14px, env(safe-area-inset-left, 0px)); bottom: calc(14px + env(safe-area-inset-bottom, 0px));
    padding: 10px 15px 11px; font-size: 12px; letter-spacing: .12em; transform: translateY(10px); }
  .kp-body { padding: 18px 18px 72px; }      /* the last line scrolls clear of the sky button */
  .kp-tab { padding: 7px 8px; font-size: 12.5px; }
  .kp-head { padding: 8px 8px 8px 10px; }
  .kp-about { flex-direction: column; }
}
@media (max-width: 720px) and (min-aspect-ratio: 19/20) {
  .kp-panel { width: auto; left: 40vw; }
}
/* (phone round, 2026-12-05) touch screens: thumb-sized targets (44 px, Apple's minimum), no double-tap zoom on the UI, and
   no hover lift that sticks after a tap */
@media (pointer: coarse) {
  .kp :where(button, a) { touch-action: manipulation; }
  .kp-close { width: 44px; height: 44px; font-size: 22px; }
  .kp-tab { padding-top: 11px; padding-bottom: 11px; }   /* taller only: the portrait tabs keep their narrow sides */
  .kp-link { padding: 10px 15px; }
  .kp-badge { padding: 10px 16px 11px; }
  .kp-resume { padding: 12px 16px 13px; }
  .kp-lb-btn { width: 52px; height: 52px; margin-top: -26px; }
  .kp-lb-close { margin: 0; top: max(3vh, calc(env(safe-area-inset-top, 0px) + 8px)); right: max(3vw, calc(env(safe-area-inset-right, 0px) + 8px)); }
  .kp-lb-prev { left: max(3vw, env(safe-area-inset-left, 0px)); } .kp-lb-next { right: max(3vw, env(safe-area-inset-right, 0px)); }
}
@media (hover: none) {
  .kp-title:hover .kp-title-in { transform: rotateY(calc(var(--lx) * -7deg)) rotateX(calc(var(--ly) * 6deg)); }
  .kp[data-state="menu"] .kp-item:hover:not(:focus-visible) { transform: none; background: linear-gradient(100deg, rgb(var(--kp-pink) / .62), rgb(var(--kp-lilac) / .5));
    box-shadow: 0 10px 30px rgb(var(--kp-drop) / .22), inset 0 1px 0 rgba(255, 255, 255, .35); }
  .kp[data-state="menu"] .kp-item:hover:active:not(:focus-visible) { transform: translateZ(20px) translateX(-4px); }   /* the press stays */
}
/* phones in landscape (touch screens only: a short desktop window keeps the desktop layout): a short screen; the menu and
   the panel keep clear of the notch side, the panel's last line scrolls clear of the sky button */
@media (max-height: 500px) and (min-aspect-ratio: 19/20) and (pointer: coarse) {
  .kp-title { top: max(3vh, 10px); }
  .kp-name { font-size: clamp(28px, 6vw, 48px); }
  .kp[data-state="section"] .kp-panel { top: max(10px, env(safe-area-inset-top, 0px)); bottom: max(10px, env(safe-area-inset-bottom, 0px)); right: max(12px, env(safe-area-inset-right, 0px)); }
  .kp[data-state="section"] .kp-resume { display: none; }
  .kp-resume { right: max(12px, env(safe-area-inset-right, 0px)); }
  .kp-body { padding: 16px 18px 72px; }
  .kp-body h2 { font-size: 26px; }
  .kp-menu { width: min(300px, 30vw); top: 54%; }
  .kp-stack { gap: 8px; }
  .kp-item { font-size: clamp(16px, 2.4vw, 22px); padding: .5em 1em .54em .95em; }
}
@media (prefers-reduced-motion: reduce) {
  .kp *, .kp *::after { transition-duration: .01s !important; transition-delay: 0s !important; animation: none !important; }
  .kp-resume { opacity: 1; transform: none; }
}
`;

/** [r, g, b] (0-255) of '#rgb' / '#rrggbb', else null. */
function hexRgb(s) {
  const m = /^#([0-9a-f]{3}|[0-9a-f]{6})$/i.exec(s.trim());
  if (!m) return null;
  const h = m[1].length === 3 ? m[1].replace(/./g, (c) => c + c) : m[1];
  return [0, 2, 4].map((i) => parseInt(h.slice(i, i + 2), 16));
}

/** Element helper: el('div', 'cls', { attr }, ...children); strings become text (never HTML). */
function el(tag, cls, attrs = {}, ...kids) {
  const e = document.createElement(tag);
  if (cls) e.className = cls;
  for (const [k, v] of Object.entries(attrs)) {
    if (v === undefined || v === null || v === false) continue;
    if (k === 'text') e.textContent = v;
    else e.setAttribute(k, v === true ? '' : v);
  }
  for (const k of kids.flat(Infinity)) if (k !== null && k !== undefined && k !== '') e.append(k);
  return e;
}
const str = (x) => (typeof x === 'string' ? x.trim() : (typeof x === 'number' ? String(x) : ''));
const arr = (x) => (Array.isArray(x) ? x : []);
/** A safe href: http(s), mailto, tel, a relative path, or nothing (no javascript: / data: links). */
function safeUrl(u) {
  const s = str(u);
  if (!s) return '';
  if (/^(https?:|mailto:|tel:)/i.test(s)) return s;
  if (/^[a-z][a-z0-9+.-]*:/i.test(s)) return '';
  return s;
}
/** An image, or a dashed box naming the file when it does not load (null for an empty path). */
function img(src, alt = '') {
  const s = str(src);
  if (!s) return null;
  const missing = () => el('div', 'kp-missing', { text: `Missing image: ${s}` });
  const i = el('img', '', { src: s, alt, loading: 'lazy', decoding: 'async' });
  i.addEventListener('error', () => i.replaceWith(missing()), { once: true });
  return i;
}
function chips(list, label = '') {
  const items = arr(list).map(str).filter(Boolean);
  if (!items.length) return null;
  const box = el('div', 'kp-chips', {}, items.map((t) => el('span', 'kp-chip', { text: t })));
  return label ? [el('div', 'kp-label', { text: label }), box] : box;
}
function bullets(list) {
  const items = arr(list).map(str).filter(Boolean);
  return items.length ? el('ul', '', {}, items.map((t) => el('li', '', { text: t }))) : null;
}
function links(list) {
  const items = arr(list).map((l) => ({ label: str(l?.label) || str(l?.url), url: safeUrl(l?.url) })).filter((l) => l.url);
  if (!items.length) return null;
  return el('div', 'kp-links', {}, items.map((l) => {
    const external = !/^(mailto|tel):/i.test(l.url);       // new tab for pages and files (a resume PDF): the scene stays open
    return el('a', 'kp-link', { href: l.url, text: l.label, target: external ? '_blank' : null, rel: external ? 'noopener noreferrer' : null });
  }));
}
const para = (t, cls = '') => (str(t) ? el('p', cls, { text: str(t) }) : null);
// (2026-12-02) shared with the plain page (resume.js): the same safe element and link helpers
export { el, str, arr, safeUrl };

export function createPortfolioUI({ content = {}, before = null, hooks = {} } = {}) {
  const style = el('style');
  style.textContent = CSS;
  document.head.appendChild(style);
  const reduced = typeof matchMedia === 'function' && matchMedia('(prefers-reduced-motion: reduce)').matches;

  const T = content.title || {};
  const labels = { ...DEFAULT_LABELS };
  const order = [];
  for (const m of arr(content.menu)) {
    const id = str(m?.id).toLowerCase();
    if (!SECTIONS.includes(id) || order.includes(id)) continue;
    order.push(id);
    if (str(m.label)) labels[id] = str(m.label);
  }
  if (!order.length) order.push(...SECTIONS);

  const root = el('div', 'kp', { 'data-state': 'title' });
  const theme = content.theme || {};
  if (str(theme.accent)) root.style.setProperty('--kp-accent', str(theme.accent));
  if (str(theme.font)) root.style.setProperty('--kp-font', str(theme.font));

  // ---- title
  const name = str(T.name) || 'Kyle Salgado', tagline = str(T.tagline);
  const hint = el('span', 'kp-hint', { text: hintText(str(T.hint)) });
  const title = el('button', 'kp-title', { type: 'button', 'aria-label': `${name}${tagline ? `, ${tagline}` : ''}: open the menu` },
    el('span', 'kp-title-in', {}, el('span', 'kp-name', { text: name }), tagline ? el('span', 'kp-tag', { text: tagline }) : null, hint));
  const badge = el('button', 'kp-badge', { type: 'button', 'aria-label': 'Back to the title' },
    el('b', '', { text: name }), tagline ? el('span', '', { text: tagline }) : null);

  const resume = el('a', 'kp-resume', { href: 'resume.html', target: '_blank', rel: 'noopener', 'aria-label': 'Résumé (opens in a new tab)' },
    el('span', '', { text: 'Résumé' }));

  // ---- menu
  const items = {};
  const stack = el('ul', 'kp-stack');
  order.forEach((id, i) => {
    const b = el('button', 'kp-item', { type: 'button', 'data-id': id }, labels[id]);
    b.style.setProperty('--w', WIDTHS[i % WIDTHS.length]);
    b.style.setProperty('--i', i);
    items[id] = b;
    stack.append(el('li', '', {}, b));
  });
  const menu = el('nav', 'kp-menu', { 'aria-label': 'Sections' }, stack);

  // ---- panel
  const tabs = el('div', 'kp-tabs', { role: 'navigation', 'aria-label': 'Sections' });
  const tabBtns = {};
  for (const id of order) {
    tabBtns[id] = el('button', 'kp-tab', { type: 'button', 'data-id': id, text: labels[id] });
    tabs.append(tabBtns[id]);
  }
  const close = el('button', 'kp-close', { type: 'button', 'aria-label': 'Close (back to the menu)', title: 'Back to the menu', text: '×' });
  const body = el('div', 'kp-body');
  const panel = el('section', 'kp-panel', { 'aria-label': 'Section' }, el('div', 'kp-head', {}, tabs, close), body);

  // ---- lightbox
  const lbFig = el('figure');
  const lbPrev = el('button', 'kp-lb-btn kp-lb-prev', { type: 'button', 'aria-label': 'Previous image', text: '‹' });
  const lbNext = el('button', 'kp-lb-btn kp-lb-next', { type: 'button', 'aria-label': 'Next image', text: '›' });
  const lbClose = el('button', 'kp-lb-btn kp-lb-close', { type: 'button', 'aria-label': 'Close image', text: '×' });
  const lightbox = el('div', 'kp-lightbox', { role: 'dialog', 'aria-modal': 'true', 'aria-label': 'Image' }, lbFig, lbPrev, lbNext, lbClose);
  lightbox.hidden = true;
  const lb = { list: [], i: 0, caption: '', returnTo: null };
  function showLb() {
    const src = lb.list[lb.i];
    lbFig.replaceChildren(img(src, lb.caption) || el('div', 'kp-missing', { text: 'No image' }),
      el('figcaption', '', { text: lb.list.length > 1 ? `${lb.caption} · ${lb.i + 1} / ${lb.list.length}` : lb.caption }));
    lbPrev.hidden = lbNext.hidden = lb.list.length < 2;
  }
  function openLb(list, i, caption, from) {
    lb.list = list; lb.i = i; lb.caption = caption; lb.returnTo = from;
    showLb();
    lightbox.hidden = false;
    lbClose.focus({ preventScroll: true });
  }
  function closeLb() {
    if (lightbox.hidden) return false;
    lightbox.hidden = true;
    lbFig.replaceChildren();
    lb.returnTo?.focus?.({ preventScroll: true });
    return true;
  }
  const stepLb = (d) => { if (lb.list.length > 1) { lb.i = (lb.i + d + lb.list.length) % lb.list.length; showLb(); } };
  lbPrev.addEventListener('click', () => stepLb(-1));
  lbNext.addEventListener('click', () => stepLb(1));
  lbClose.addEventListener('click', closeLb);
  lightbox.addEventListener('click', (e) => { if (e.target === lightbox) closeLb(); });

  /** A button holding an image that opens the lightbox on the gallery `list` at `i`. */
  function zoomable(cls, list, i, caption) {
    const pic = img(list[i], caption);
    if (!pic) return null;
    const b = el('button', cls, { type: 'button', 'aria-label': `Enlarge image: ${caption}` }, pic);
    b.addEventListener('click', () => openLb(list, i, caption, b));
    return b;
  }

  // ---- section renderers (every field optional; empty ones are left out)
  const R = {
    portfolio(c = {}) {
      const projects = arr(c.projects);
      return [para(c.intro, 'kp-intro'), projects.length ? el('div', 'kp-list', {}, projects.map((p) => {
        const imgs = arr(p?.images).map(str).filter(Boolean);
        const t = str(p?.title) || 'Untitled project';
        const sub = [str(p?.subtitle), str(p?.dates)].filter(Boolean).join(' · ');
        return el('article', 'kp-card', {},
          imgs.length ? zoomable('kp-cover', imgs, 0, t) : null,
          el('div', 'kp-card-body', {},
            el('h3', '', { text: t }), sub ? el('p', 'kp-sub', { text: sub }) : null,
            para(p?.description), bullets(p?.highlights), chips(p?.tags),
            imgs.length > 1 ? el('div', 'kp-thumbs', {}, imgs.slice(1).map((_, k) => zoomable('kp-thumb', imgs, k + 1, t))) : null,
            links(p?.links)));
      })) : el('p', 'kp-empty', { text: 'No projects yet: add them in content.js (portfolio.projects).' })];
    },
    experience(c = {}) {
      return timeline(c.intro, arr(c.jobs), (j) => ({
        head: str(j?.role), sub: [str(j?.organization), str(j?.location)].filter(Boolean).join(' · '),
        extra: [bullets(j?.points), chips(j?.tags), links(j?.links)],
      }), 'No experience yet: add it in content.js (experience.jobs).');
    },
    education(c = {}) {
      return timeline(c.intro, arr(c.schools), (s) => ({
        head: str(s?.school), sub: [str(s?.degree), str(s?.location)].filter(Boolean).join(' · '),
        extra: [str(s?.gpa) ? el('p', 'kp-sub', { text: str(s.gpa) }) : null, bullets(s?.points), chips(s?.coursework, 'Coursework'), links(s?.links)],
      }), 'No schools yet: add them in content.js (education.schools).');
    },
    info(c = {}) {
      const photo = str(c.photo) ? zoomable('kp-photo', [str(c.photo)], 0, name) : null;
      const details = arr(c.details).filter((d) => str(d?.label) || str(d?.value));
      return [
        el('div', 'kp-about', {}, photo, el('div', '', {}, str(c.headline) ? el('h3', '', { text: str(c.headline) }) : null, arr(c.about).map((t) => para(t)))),
        details.length ? el('dl', 'kp-details', {}, details.map((d) => {
          const u = safeUrl(d.url);
          const ext = !/^(mailto|tel):/i.test(u);
          return [el('dt', '', { text: str(d.label) }),
            el('dd', '', {}, u ? el('a', '', { href: u, text: str(d.value) || u, target: ext ? '_blank' : null, rel: ext ? 'noopener noreferrer' : null }) : str(d.value))];
        })) : null,
        arr(c.skills).map((g) => chips(g?.items, str(g?.group))),
        links(c.links),
      ];
    },
  };
  function timeline(intro, list, fields, emptyText) {
    if (!list.length) return [para(intro, 'kp-intro'), el('p', 'kp-empty', { text: emptyText })];
    return [para(intro, 'kp-intro'), el('div', 'kp-list', {}, list.map((x) => {
      const f = fields(x);
      const logo = img(x?.logo, f.head);
      return el('article', 'kp-card', {}, el('div', 'kp-card-body', {},
        el('div', 'kp-row', {}, logo ? el('div', 'kp-logo', {}, logo) : null,
          el('div', 'kp-main', {}, el('h3', '', { text: f.head || '—' }), f.sub ? el('p', 'kp-sub', { text: f.sub }) : null,
            str(x?.dates) ? el('p', 'kp-dates', { text: str(x.dates) }) : null)),
        f.extra));
    }))];
  }
  function renderSection(id) {
    const h = el('h2', '', { text: labels[id], tabindex: '-1' });
    let parts;
    try { parts = R[id](content[id] || {}); } catch (err) {
      console.error(err);
      parts = [el('p', 'kp-empty', { text: `This section could not be shown (${err.message}). Check content.js.` })];
    }
    body.replaceChildren(h, ...[parts].flat(Infinity).filter(Boolean));
    body.scrollTop = 0;
    panel.setAttribute('aria-label', labels[id]);
    for (const [k, b] of Object.entries(tabBtns)) {
      if (k === id) b.setAttribute('aria-current', 'page'); else b.removeAttribute('aria-current');
    }
    return h;
  }

  root.append(title, badge, resume, menu, panel);
  // the lightbox in its own layer above everything (the sky picker included)
  const lbRoot = el('div', 'kp kp-lbroot', {}, lightbox);
  if (str(theme.accent)) lbRoot.style.setProperty('--kp-accent', str(theme.accent));
  // the accent as a colour the sky's grade can take (a hex colour; another CSS colour stays as it is)
  const accentRgb = hexRgb(str(theme.accent) || DEFAULT_ACCENT);
  const at = before && before.parentNode === document.body ? before : null;
  document.body.insertBefore(root, at);
  document.body.insertBefore(lbRoot, at);

  // ---------------------------------------------------------------- state
  let state = 'title', section = null, stable = false, pending = null;
  const groups = { title: [title], menu: [menu], section: [panel] };
  function setInert(s) {
    for (const [k, els] of Object.entries(groups)) for (const e of els) e.inert = k !== s;
    badge.inert = s === 'title';
  }
  setInert('title');

  /** Go to 'title', 'menu' or a section id. push: add a history entry (user navigation) or replace it. */
  function go(target, { push = true, focus = true } = {}) {
    if (target !== 'title' && target !== 'menu' && !order.includes(target)) target = 'title';
    if (target !== 'title' && !stable) {           // wait for the environment's fade-in before the camera moves
      pending = { target, push, focus };
      hint.textContent = 'One moment…';
      return;
    }
    pending = null;
    const prevSection = section;
    const kind = target === 'title' || target === 'menu' ? target : 'section';
    state = target;
    section = kind === 'section' ? target : null;
    root.dataset.state = kind;
    setInert(kind);
    closeLb();
    hooks.setShift?.(kind !== 'title');
    hooks.setReading?.(kind === 'section');
    if (kind !== 'menu') glance(null, 0);
    const hash = kind === 'title' ? '' : `#${target}`;
    if (location.hash !== hash) {
      const url = location.pathname + location.search + hash;
      if (push) history.pushState({ kp: target }, '', url); else history.replaceState({ kp: target }, '', url);
    }
    if (kind === 'section') {
      const h = renderSection(target);
      if (focus) h.focus({ preventScroll: true });
    } else if (focus) {
      if (kind === 'menu') (items[prevSection] || items[order[0]]).focus({ preventScroll: true });
      else title.focus({ preventScroll: true });
    }
  }
  const fromHash = () => {
    let h = '';
    try { h = decodeURIComponent(location.hash.slice(1)).toLowerCase(); } catch { /* a malformed %-sequence: the title */ }
    return h === 'menu' || order.includes(h) ? h : 'title';
  };

  // Kyle's glance toward the hovered entry (debounced: a quick sweep over the stack does not jerk his eyes around). It lets
  // go after GLANCE_HOLD ms, so his own idle (glances, looking around: off while a look target is set) comes back.
  const GLANCE_HOLD = 2800;
  let glanceTimer = 0, releaseTimer = 0;
  function glance(target, delay = 140) {
    clearTimeout(glanceTimer);
    clearTimeout(releaseTimer);
    glanceTimer = setTimeout(() => {
      const on = target && state === 'menu';
      hooks.glance?.(on ? target.getBoundingClientRect() : null);
      if (on) releaseTimer = setTimeout(() => hooks.glance?.(null), GLANCE_HOLD);
    }, delay);
  }

  // ---------------------------------------------------------------- events
  title.addEventListener('click', () => go('menu'));
  badge.addEventListener('click', () => go('title'));
  for (const id of order) {
    items[id].addEventListener('click', () => go(id));
    items[id].addEventListener('pointerenter', () => glance(items[id]));
    items[id].addEventListener('focus', () => { if (items[id].matches(':focus-visible')) glance(items[id]); });
    tabBtns[id].addEventListener('click', () => { if (state !== id) go(id, { push: false }); });
  }
  stack.addEventListener('pointerleave', () => glance(null, 400));
  stack.addEventListener('focusout', (e) => { if (!stack.contains(e.relatedTarget)) glance(null, 400); });
  close.addEventListener('click', () => go('menu'));
  stack.addEventListener('keydown', (e) => {
    if (e.key !== 'ArrowDown' && e.key !== 'ArrowUp') return;
    const i = order.indexOf(document.activeElement?.dataset?.id);
    const n = (i < 0 ? 0 : i + (e.key === 'ArrowDown' ? 1 : -1) + order.length) % order.length;
    items[order[n]].focus();
    e.preventDefault();
  });
  addEventListener('keydown', (e) => {
    if (!lightbox.hidden) {
      if (e.key === 'Escape') closeLb();
      else if (e.key === 'ArrowLeft') stepLb(-1);
      else if (e.key === 'ArrowRight') stepLb(1);
      else return;
      e.preventDefault();
      return;
    }
    if (e.key === 'Escape' && state !== 'title' && !e.defaultPrevented) { go(section ? 'menu' : 'title'); e.preventDefault(); }
  });
  addEventListener('popstate', () => { const t = fromHash(); if (t !== state) go(t, { push: false }); });

  requestAnimationFrame(() => root.classList.add('kp-in'));
  Promise.resolve(hooks.stable).then(() => {
    stable = true;
    hint.textContent = hintText(str(T.hint));
    if (pending) go(pending.target, { push: pending.push, focus: pending.focus });
  });
  const initial = fromHash();
  if (initial !== 'title') go(initial, { push: false, focus: false });

  let lx = NaN, ly = NaN, tintKey = '';
  return {
    root,
    get state() { return state; },
    go: (t) => go(t),
    /** Each frame: the camera's look-around (-1..1), for the menu's tilt. */
    update(x, y) {
      if (reduced) return;
      if (Math.abs(x - lx) < 5e-4 && Math.abs(y - ly) < 5e-4) return;
      lx = x; ly = y;
      root.style.setProperty('--lx', x.toFixed(4));
      root.style.setProperty('--ly', y.toFixed(4));
    },
    /** Follow the sky's colour: `grade` maps an sRGB colour (0-255) to the sky's graded one; null: the original colours. */
    tint(grade) {
      const vars = Object.entries(PALETTE).map(([k, c]) => [`--kp-${k}`, (grade ? grade(c) : c).map(Math.round).join(' ')]);
      if (accentRgb) vars.push(['--kp-accent', `rgb(${(grade ? grade(accentRgb) : accentRgb).map(Math.round).join(' ')})`]);
      const key = vars.map((v) => v[1]).join(',');
      if (key === tintKey) return;
      tintKey = key;
      for (const r of [root, lbRoot]) for (const [k, v] of vars) r.style.setProperty(k, v);
    },
  };
}
