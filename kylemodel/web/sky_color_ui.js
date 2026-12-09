// The sky colour picker (round 10): a round button at the bottom right showing the current sky; it opens a small panel of
// looks (sky_tint.js SKY_TINT_PRESETS) and a custom colour. Each swatch is that look's own sky (the graded low / mid / top
// bands of the real sky texture, at their real brightness). Picking one moves the sky there over ~1.4 s; the light on Kyle
// and the scenery follows (SkyTint). The panel keeps its pointer events to itself, so the camera's look-around (window
// listeners in main.js) does not react to it.
import { makeParams, swatchColors } from './sky_tint.js';
import { createColorPicker } from './color_picker.js';

// with a mouse (the same query in the CSS below) the custom swatch opens the page's own picker (color_picker.js: Grid,
// Spectrum, Sliders); on a touch screen it opens the phone's native one, as before
const FINE_POINTER = '(hover: hover) and (pointer: fine)';

const CSS = `
.km-sky { position: fixed; z-index: 4; right: calc(14px + env(safe-area-inset-right, 0px)); bottom: calc(12px + env(safe-area-inset-bottom, 0px));
  display: flex; flex-direction: column; align-items: flex-end; gap: 10px; font: 12px/1.35 system-ui, -apple-system, sans-serif; color: #f3dcea;
  opacity: 0; transition: opacity .6s ease; -webkit-tap-highlight-color: transparent;
  pointer-events: none; }   /* the box around the closed panel lets the scene's look-around through; its parts opt in below */
.km-sky-toggle, .km-sky-panel:not([hidden]) { pointer-events: auto; }
.km-sky.km-in { opacity: 1; }
.km-sky button { font: inherit; color: inherit; }
.km-sky-toggle { width: 44px; height: 44px; padding: 0; border-radius: 50%; cursor: pointer; display: grid; place-items: center;
  background: rgba(34, 22, 34, .42); border: 1px solid rgba(255, 236, 248, .28); box-shadow: 0 4px 18px rgba(20, 8, 24, .35);
  -webkit-backdrop-filter: blur(10px) saturate(1.2); backdrop-filter: blur(10px) saturate(1.2); transition: transform .2s ease, background .2s ease; }
.km-sky-toggle:hover { background: rgba(48, 32, 48, .55); transform: translateY(-1px); }
.km-sky-toggle:focus-visible { outline: 2px solid #fff; outline-offset: 2px; }
/* the keyboard focus sits outside the selection ring (which ends 4 px out), dashed: both stay visible on the chosen swatch */
.km-sky-sw:focus-visible { outline: 2px dashed #fff; outline-offset: 6px; }
.km-sky-dot { width: 26px; height: 26px; border-radius: 50%; box-shadow: inset 0 0 0 1px rgba(255, 255, 255, .35); background: var(--sky); transition: background .4s ease; }
.km-sky-panel { padding: 12px 14px 11px; border-radius: 16px; background: rgba(30, 20, 32, .5); border: 1px solid rgba(255, 236, 248, .2);
  box-shadow: 0 10px 34px rgba(16, 6, 20, .4); -webkit-backdrop-filter: blur(14px) saturate(1.25); backdrop-filter: blur(14px) saturate(1.25);
  transform-origin: bottom right; transition: opacity .18s ease, transform .18s ease; }
.km-sky-panel[hidden] { display: block; visibility: hidden; opacity: 0; transform: translateY(6px) scale(.97); pointer-events: none; }
.km-sky-head { display: flex; justify-content: space-between; align-items: baseline; gap: 12px; margin: 0 0 9px; }
.km-sky-title { font-weight: 600; letter-spacing: .02em; }
.km-sky-name { opacity: .8; white-space: nowrap; }
.km-sky-grid { display: grid; grid-template-columns: repeat(4, 34px); gap: 10px; }
.km-sky-sw, .km-sky-custom { position: relative; width: 34px; height: 34px; padding: 0; border-radius: 50%; cursor: pointer; border: 0;
  background: var(--sky); box-shadow: inset 0 0 0 1px rgba(255, 255, 255, .3); transition: transform .15s ease, box-shadow .15s ease; }
.km-sky-sw:hover, .km-sky-cwrap:hover .km-sky-custom { transform: scale(1.08); }
.km-sky-sw[aria-checked="true"] { box-shadow: inset 0 0 0 1px rgba(255, 255, 255, .3), 0 0 0 2px rgba(30, 20, 32, .9), 0 0 0 4px #fff; }
.km-sky-cwrap { position: relative; width: 34px; height: 34px; }
.km-sky-custom { background: var(--sky, conic-gradient(from 200deg, #ff8fb0, #ffc48a, #f5e98a, #9fe0b0, #8ad0f5, #a59cf5, #e59cf0, #ff8fb0)); }
/* the native colour input, invisible, over the custom swatch: a tap or click lands on the input itself, the one way iOS
   Safari opens its colour picker (there showPicker() / click() from the swatch button open nothing, and throw nothing).
   The swatch button under it is the radio's keyboard stop: Enter / Space there open the picker with showPicker(). */
.km-sky-cwrap input { position: absolute; inset: 0; z-index: 1; width: 100%; height: 100%; margin: 0; opacity: 0; cursor: pointer;
  border: 0; padding: 0; border-radius: 50%; -webkit-appearance: none; appearance: none; }
/* with a mouse the swatch button takes the click and opens the page's own picker (color_picker.js) */
@media ${FINE_POINTER} { .km-sky-cwrap input { pointer-events: none; } }
/* the picker opens above the panel; in a short window (it would run off the top) beside it, to the left */
@media (max-height: 640px) and (min-width: 640px) { .km-sky .km-cp { position: absolute; right: calc(100% + 10px); bottom: 0; } }
/* short and narrow too (a small window, a big zoom): from the top right corner, over the panel, scrolling if it must */
@media (max-height: 640px) and (max-width: 639.98px) { .km-sky .km-cp { position: fixed; top: 12px; right: 14px; } }
.km-sky-plus { position: absolute; inset: 0; display: grid; place-items: center; font-size: 18px; font-weight: 300; color: #fff;
  text-shadow: 0 1px 3px rgba(0, 0, 0, .45); pointer-events: none; }
.km-sky-note { margin: 9px 0 0; opacity: .62; font-size: 11px; }
@media (prefers-reduced-motion: reduce) { .km-sky, .km-sky * { transition: none !important; } }
`;

/**
 * @param {object} o
 * @param {import('./sky_tint.js').SkyTint} o.tint
 * @param {object} o.anchor   the sky's measured colour (sky_tint.measureSkyAnchor)
 * @param {object[]} o.presets
 * @param {Element} [o.before]  insert before this element (else appended to the body)
 */
export function createSkyColorUI({ tint, anchor, presets, before = null }) {
  const reduced = typeof matchMedia === 'function' && matchMedia('(prefers-reduced-motion: reduce)').matches;
  const DUR = reduced ? 0.25 : 1.4;
  const style = document.createElement('style');
  style.textContent = CSS;
  document.head.appendChild(style);

  const el = (tag, cls, attrs = {}) => {
    const e = document.createElement(tag);
    if (cls) e.className = cls;
    for (const [k, v] of Object.entries(attrs)) e.setAttribute(k, v);
    return e;
  };
  const gradient = (cols) => `linear-gradient(to top, ${cols[0]} 0%, ${cols[1]} 55%, ${cols[2]} 100%)`;
  const skyOf = (p) => gradient(swatchColors(anchor, p));

  const root = el('div', 'km-sky');
  const panel = el('div', 'km-sky-panel', { id: 'km-sky-panel', role: 'dialog', 'aria-label': 'Sky color' });
  panel.hidden = true;
  const head = el('div', 'km-sky-head');
  const title = el('span', 'km-sky-title');
  title.textContent = 'Sky color';
  const name = el('span', 'km-sky-name', { 'aria-live': 'polite' });
  head.append(title, name);
  const grid = el('div', 'km-sky-grid', { role: 'radiogroup', 'aria-label': 'Sky color' });

  const items = presets.map((preset) => {
    const p = makeParams(preset, anchor);
    const b = el('button', 'km-sky-sw', { type: 'button', role: 'radio', 'aria-checked': 'false', 'aria-label': preset.name, title: preset.name, tabindex: '-1' });
    b.style.setProperty('--sky', skyOf(p));
    b.addEventListener('click', () => { picker.close(); pick(preset.id); });
    grid.appendChild(b);
    return { id: preset.id, name: preset.name, button: b };
  });

  // custom colour: the last radio of the group, a rainbow swatch (it shows the custom sky once one is picked) that opens the
  // native colour input lying under it
  const cwrap = el('span', 'km-sky-cwrap');
  const custom = el('button', 'km-sky-sw km-sky-custom', { type: 'button', role: 'radio', 'aria-checked': 'false', 'aria-label': 'Custom color', title: 'Custom color', tabindex: '-1' });
  const plus = el('span', 'km-sky-plus', { 'aria-hidden': 'true' });
  plus.textContent = '+';
  custom.appendChild(plus);
  const input = el('input', '', { type: 'color', value: '#b9a3e3', tabindex: '-1', 'aria-hidden': 'true' });
  cwrap.append(custom, input);
  grid.appendChild(cwrap);
  const fine = typeof matchMedia === 'function' ? matchMedia(FINE_POINTER) : { matches: false };
  const currentHex = () => (/^#[0-9a-f]{6}$/.test(tint.target?.id ?? '') ? tint.target.id : input.value);
  const picker = createColorPicker({
    onInput: (hex) => pick(hex, 0.35),   // while dragging: follow quickly
    onChange: (hex) => pick(hex),
    onClose: () => custom.focus({ preventScroll: true }),
  });
  custom.addEventListener('click', () => {
    if (fine.matches) {
      if (picker.isOpen) picker.close(); else picker.open(currentHex());
      return;
    }
    try { if (typeof input.showPicker === 'function') { input.showPicker(); return; } } catch { /* not allowed here: click() */ }
    input.click();
  });
  input.addEventListener('input', () => pick(input.value, 0.35));   // while dragging in the picker: follow quickly
  input.addEventListener('change', () => pick(input.value));
  // a tap / click focuses the input, which is not one of the arrow keys' stops: hand the focus back to the swatch button
  // (with a ring only when a keyboard is in use) once the picker is done
  input.addEventListener('change', () => { if (document.activeElement === input) custom.focus({ preventScroll: true }); });

  const note = el('p', 'km-sky-note');
  note.textContent = 'Same brightness. The light on Kyle follows the sky.';
  panel.append(head, grid, note);

  const toggle = el('button', 'km-sky-toggle', { type: 'button', 'aria-label': 'Sky color', 'aria-expanded': 'false', 'aria-controls': 'km-sky-panel', title: 'Sky color' });
  const dot = el('span', 'km-sky-dot', { 'aria-hidden': 'true' });
  toggle.appendChild(dot);
  root.append(picker.root, panel, toggle);
  if (before?.parentNode) before.parentNode.insertBefore(root, before); else document.body.appendChild(root);

  // the camera's look-around listens on the window: keep the panel's pointer events here
  for (const type of ['pointerdown', 'pointermove', 'pointerup', 'pointercancel', 'wheel']) {
    root.addEventListener(type, (e) => e.stopPropagation());
  }

  function pick(spec, duration = DUR) {
    tint.set(spec, { duration });
  }

  function sync(target) {
    const id = target?.on === false ? 'original' : target?.id;     // a tint without a preset id is a custom one
    const preset = items.find((x) => x.id === id);
    for (const it of items) {
      const on = it === preset;
      it.button.setAttribute('aria-checked', on ? 'true' : 'false');
      it.button.tabIndex = on ? 0 : -1;
    }
    const isCustom = !preset;
    const hex = typeof id === 'string' && /^#[0-9a-f]{6}$/.test(id) ? id : null;
    custom.setAttribute('aria-checked', isCustom ? 'true' : 'false');
    custom.tabIndex = isCustom ? 0 : -1;
    custom.setAttribute('aria-label', isCustom && hex ? `Custom color, ${hex}` : 'Custom color');
    if (isCustom) {
      custom.style.setProperty('--sky', skyOf(target));
      if (hex) { input.value = hex; picker.setColor(hex); }
    }
    name.textContent = preset ? preset.name : 'Custom';
    dot.style.setProperty('--sky', skyOf(target));
  }
  tint.onChange(sync);
  sync(tint.target);

  // open / close
  let open = false;
  function setOpen(v, { focus = true } = {}) {
    open = v;
    panel.hidden = !v;
    if (!v) picker.close();
    toggle.setAttribute('aria-expanded', v ? 'true' : 'false');
    if (v && focus) (items.find((x) => x.button.tabIndex === 0)?.button ?? custom).focus({ preventScroll: true });
  }
  toggle.addEventListener('click', () => setOpen(!open));
  document.addEventListener('keydown', (e) => {
    if (e.key === 'Escape' && picker.isOpen) { e.preventDefault(); picker.close(); custom.focus({ preventScroll: true }); return; }
    if (e.key === 'Escape' && open) { e.preventDefault(); setOpen(false); toggle.focus({ preventScroll: true }); }   // consumed: the portfolio UI leaves it
  });
  document.addEventListener('pointerdown', (e) => { if (open && !root.contains(e.target)) setOpen(false, { focus: false }); });

  // arrow keys move through the looks in one ring (the radio group pattern: Right / Down next, Left / Up previous, wrapping)
  // and pick them; the custom swatch is the last stop and only takes focus (Enter / Space opens the colour picker)
  grid.addEventListener('keydown', (e) => {
    const stops = [...items.map((x) => x.button), custom];
    const i = stops.indexOf(document.activeElement);
    if (i < 0) return;
    const step = { ArrowRight: 1, ArrowDown: 1, ArrowLeft: -1, ArrowUp: -1 }[e.key];
    if (!step) return;
    e.preventDefault();
    const j = (i + step + stops.length) % stops.length;
    stops[j].focus({ preventScroll: true });
    if (j < items.length) { picker.close(); pick(items[j].id); }
  });

  requestAnimationFrame(() => root.classList.add('km-in'));
  return { root, setOpen, sync };
}
