// The sky colour picker (round 10): a round button at the bottom right showing the current sky; it opens a small panel of
// looks (sky_tint.js SKY_TINT_PRESETS) and a custom colour. Each swatch is that look's own sky (the graded low / mid / top
// bands of the real sky texture, at their real brightness). Picking one moves the sky there over ~1.4 s; the light on Kyle
// and the scenery follows (SkyTint). The panel keeps its pointer events to itself, so the camera's look-around (window
// listeners in main.js) does not react to it.
import { gradeLinear, luminance, makeParams, SKY_TINT_PRESETS, swatchColors } from './sky_tint.js';
import { createColorPicker } from './color_picker.js';

// with a mouse (the same query in the CSS below) the custom swatch opens the page's own picker (color_picker.js: Grid,
// Spectrum, Sliders); on a touch screen it opens the phone's native one, as before
const FINE_POINTER = '(hover: hover) and (pointer: fine)';

const DEFAULT_SUNSET = 'original';
const SUNSET_KEY = 'kyle.sky.sunset';
const isSunset = id => SKY_TINT_PRESETS.some(p => p.id === id)
  || (typeof id === 'string' && id !== '#000000' && /^#[0-9a-f]{6}$/.test(id));

// Keep the chosen preset or hex value so the sky can be rebuilt against the
// current device's sky texture. Night and Day have their own selections.
export function createSunsetPreference(host = globalThis) {
  let color = DEFAULT_SUNSET;
  try {
    const saved = JSON.parse(host.localStorage.getItem(SUNSET_KEY));
    if (isSunset(saved?.color)) color = saved.color;
  } catch { /* Storage may be unavailable in private browsing. */ }
  return {
    get color() { return color; },
    select(id, { save = true, bands } = {}) {
      if (!isSunset(id)) return;
      color = id;
      if (!save) return;
      try {
        if (color === DEFAULT_SUNSET) host.localStorage.removeItem(SUNSET_KEY);
        // index.html can paint these three preview colors before WebGL loads.
        else host.localStorage.setItem(SUNSET_KEY, JSON.stringify({ color, bands }));
      } catch { /* Keep the in-memory choice if storage is blocked or full. */ }
    },
  };
}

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
  box-sizing: border-box; width: 196px; max-width: calc(100vw - 28px - env(safe-area-inset-right));
  max-height: calc(100vh - 78px - env(safe-area-inset-top) - env(safe-area-inset-bottom)); overflow: auto;
  box-shadow: 0 10px 34px rgba(16, 6, 20, .4); -webkit-backdrop-filter: blur(14px) saturate(1.25); backdrop-filter: blur(14px) saturate(1.25);
  transform-origin: bottom right; transition: opacity .18s ease, transform .18s ease; }
.km-sky-panel[hidden] { display: block; visibility: hidden; opacity: 0; transform: translateY(6px) scale(.97); pointer-events: none; }
.km-sky-head { display: flex; align-items: center; gap: 5px; min-height: 24px; margin: 0 0 9px; }
.km-sky-title { font-weight: 600; letter-spacing: .02em; white-space: nowrap; }
.km-sky-name { margin-left: auto; opacity: .8; white-space: nowrap; overflow: hidden; text-overflow: ellipsis; }
.km-sky-reset { flex: none; width: 24px; height: 24px; padding: 0; border-radius: 50%; border: 0;
  cursor: pointer; background: rgba(255, 236, 248, .12); }
.km-sky-reset:hover { background: rgba(255, 236, 248, .22); }
.km-sky-reset::before { content: ''; display: block; margin: auto; width: 15px; height: 15px; background: currentColor;
  mask: url("data:image/svg+xml,%3Csvg xmlns='http://www.w3.org/2000/svg' viewBox='0 0 16 16' fill='none' stroke='black' stroke-width='1.6' stroke-linecap='round' stroke-linejoin='round'%3E%3Cpath d='M2 2.5v4h4M2 6.5A6 6 0 1 1 3 11'/%3E%3C/svg%3E") center / contain no-repeat; }
.km-sky-grid { display: grid; grid-template-columns: repeat(4, minmax(0, 1fr)); gap: 10px; }
.km-sky-sw, .km-sky-cwrap { position: relative; width: 100%; aspect-ratio: 1; }
.km-sky-sw { padding: 0; border-radius: 50%; cursor: pointer; border: 0;
  background: var(--sky); box-shadow: inset 0 0 0 1px rgba(255, 255, 255, .3); transition: transform .15s ease, box-shadow .15s ease; }
.km-sky-sw:hover, .km-sky-cwrap:hover .km-sky-custom { transform: scale(1.08); }
.km-sky-sw[aria-checked="true"] { box-shadow: inset 0 0 0 1px rgba(255, 255, 255, .3), 0 0 0 2px rgba(30, 20, 32, .9), 0 0 0 4px #fff; }
.km-sky-custom { display: block; background: var(--sky, conic-gradient(from 200deg, #ff8fb0, #ffc48a, #f5e98a, #9fe0b0, #8ad0f5, #a59cf5, #e59cf0, #ff8fb0)); }
/* the native colour input, invisible, over the custom swatch: a tap or click lands on the input itself, the one way iOS
   Safari opens its colour picker (there showPicker() / click() from the swatch button open nothing, and throw nothing).
   The swatch button under it is the radio's keyboard stop: Enter / Space there open the picker with showPicker(). */
.km-sky-cwrap input { position: absolute; inset: 0; z-index: 1; width: 100%; height: 100%; margin: 0; opacity: 0; cursor: pointer;
  border: 0; padding: 0; border-radius: 50%; -webkit-appearance: none; appearance: none; }
/* with a mouse the swatch button takes the click and opens the page's own picker (color_picker.js) */
@media ${FINE_POINTER} { .km-sky-cwrap input { pointer-events: none; } }
/* the picker opens above the panel; in a short window (it would run off the top) beside it, to the left */
@media (max-height: 700px) and (min-width: 540px) { .km-sky .km-cp { position: absolute; right: calc(100% + 10px); bottom: 0; } }
/* short and narrow too (a small window, a big zoom): from the top right corner, over the panel, scrolling if it must */
@media (max-height: 700px) and (max-width: 539.98px) { .km-sky .km-cp { position: fixed; top: 12px; right: 14px; } }
.km-sky-plus { position: absolute; inset: 0; display: grid; place-items: center; font-size: 18px; font-weight: 300; color: #fff;
  text-shadow: 0 1px 3px rgba(0, 0, 0, .45); pointer-events: none; }
.km-sky-modes { display: grid; grid-template-columns: 1.2fr 1fr 1fr; gap: 8px; margin-top: 12px; }
.km-sky-modes button, .km-sky-weather button { min-height: 32px; padding: 0; font-weight: 500; cursor: pointer; }
.km-sky-modes button { border-radius: 11px; background: var(--sky); border: 1px solid rgba(255,255,255,.28); color: #211621; }
.km-sky-modes .km-sky-night, .km-sky-modes .km-sky-dark { color: #f2f5ff; }
.km-sky-modes button:hover { border-color: white; }
.km-sky-modes button[aria-pressed="true"] { box-shadow: 0 0 0 1px rgba(30, 20, 32, .9), 0 0 0 3px #fff; }
.km-sky-weather:not([hidden]) { display: grid; grid-template-columns: 1fr 1fr; gap: 2px; margin-bottom: 12px;
  padding: 2px; border-radius: 10px; background: rgba(255, 236, 248, .1); }
.km-sky-weather button { background: transparent; border: 0; border-radius: 8px; display: flex; align-items: center;
  justify-content: center; gap: 5px; opacity: .86; transition: background .15s ease, opacity .15s ease; }
.km-sky-weather button:hover { opacity: 1; }
.km-sky-weather button[aria-pressed="true"] { background: rgba(255, 236, 248, .9); color: #2a1a2a; opacity: 1; }
.km-sky-clear::before { content: ''; width: 15px; height: 15px; background: currentColor;
  mask: url("data:image/svg+xml,%3Csvg xmlns='http://www.w3.org/2000/svg' viewBox='0 0 16 16'%3E%3Ccircle cx='8' cy='8' r='3.7'/%3E%3Cpath stroke='black' stroke-width='1.35' stroke-linecap='round' d='M8 1v1.4M8 13.6V15M1 8h1.4M13.6 8H15M3 3l1 1M12 12l1 1M3 13l1-1M12 4l1-1'/%3E%3C/svg%3E") center / contain no-repeat; }
.km-sky-cloudy::before { content: ''; width: 16px; height: 12px; background: currentColor;
  mask: url("data:image/svg+xml,%3Csvg xmlns='http://www.w3.org/2000/svg' viewBox='0 0 16 12'%3E%3Cpath d='M4 11a3.5 3.5 0 0 1-.4-7A4.5 4.5 0 0 1 12.4 5a3 3 0 1 1 .1 6Z'/%3E%3C/svg%3E") center / contain no-repeat; }
.km-sky-modes button:focus-visible, .km-sky-weather button:focus-visible, .km-sky-reset:focus-visible {
  outline: 2px dashed white; outline-offset: 4px; }
@media (prefers-reduced-motion: reduce) { .km-sky, .km-sky * { transition: none !important; } }
`;

/**
 * @param {object} o
 * @param {import('./sky_tint.js').SkyTint} o.tint
 * @param {object} o.anchor   the sky's measured colour (sky_tint.measureSkyAnchor)
 * @param {object[]} o.presets
 * @param {ReturnType<typeof createSunsetPreference>} [o.sunsetPreference]
 * @param {Element} [o.before]  insert before this element (else appended to the body)
 */
export function createSkyColorUI({ tint, anchor, presets, sunsetPreference = createSunsetPreference(), before = null }) {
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
  const reset = el('button', 'km-sky-reset', { type: 'button', 'aria-label': 'Reset sky color', title: 'Reset sky color' });
  head.append(title, name, reset);
  const grid = el('div', 'km-sky-grid', { role: 'radiogroup', 'aria-label': 'Sky color' });

  const items = presets.map((preset) => {
    const b = el('button', 'km-sky-sw', { type: 'button', role: 'radio', 'aria-checked': 'false', 'aria-label': preset.name, title: preset.name, tabindex: '-1' });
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
  const picker = createColorPicker({
    onInput: (hex) => pick(hex, { preview: true }),
    onChange: (hex) => pick(hex),
    onClose: () => custom.focus({ preventScroll: true }),
  });
  custom.addEventListener('click', () => {
    if (fine.matches) {
      if (picker.isOpen) picker.close(); else picker.open(input.value);
      return;
    }
    try { if (typeof input.showPicker === 'function') { input.showPicker(); return; } } catch { /* not allowed here: click() */ }
    input.click();
  });
  input.addEventListener('input', () => pick(input.value, { preview: true }));
  input.addEventListener('change', () => pick(input.value));
  // a tap / click focuses the input, which is not one of the arrow keys' stops: hand the focus back to the swatch button
  // (with a ring only when a keyboard is in use) once the picker is done
  input.addEventListener('change', () => { if (document.activeElement === input) custom.focus({ preventScroll: true }); });

  // Keep weather and colour together across time-of-day changes. A palette
  // choice in Day changes only its colour, even during a weather transition.
  let daylight = { weather: 'cloudy', color: null };
  // Explicit sky links set the initial selection without overwriting a preference.
  sunsetPreference.select(tint.target.id, { save: false });
  const modes = el('div', 'km-sky-modes', { role: 'group', 'aria-label': 'Time of day' });
  const weather = el('div', 'km-sky-weather', { role: 'group', 'aria-label': 'Day sky' });
  function choice(group, id, label, spec, preview) {
    const button = el('button', `km-sky-${id}`, { type: 'button' });
    button.textContent = label;
    if (preview) button.style.setProperty('--sky', skyOf(makeParams(preview, anchor)));
    button.addEventListener('click', () => { picker.close(); tint.set(spec(), { duration: DUR }); });
    group.appendChild(button);
    return button;
  }
  const sunset = choice(modes, 'sunset', 'Sunset', () => sunsetPreference.color);
  const day = choice(modes, 'day', 'Day', () => daylight, 'day');
  const night = choice(modes, 'night', 'Night', () => 'night', 'night');
  const clear = choice(weather, 'clear', 'Clear', () => ({ ...daylight, weather: 'clear' }));
  const cloudy = choice(weather, 'cloudy', 'Cloudy', () => ({ ...daylight, weather: 'cloudy' }));
  for (const group of [modes, weather]) {
    group.addEventListener('keydown', (e) => {
      const step = { ArrowLeft: -1, ArrowRight: 1 }[e.key];
      if (!step) return;
      e.preventDefault();
      const buttons = Array.from(group.children);
      const next = buttons[(buttons.indexOf(e.target) + step + buttons.length) % buttons.length];
      next.focus();
      next.click();
    });
  }
  reset.addEventListener('click', () => {
    picker.close();
    const sky = tint.target.weather;
    pick(sky ? null : DEFAULT_SUNSET);
    const focus = sky ? (sky === 'clear' ? clear : cloudy) : sunset;
    focus.focus({ preventScroll: true });
  });
  panel.append(head, weather, grid, modes);

  const toggle = el('button', 'km-sky-toggle', { type: 'button', 'aria-label': 'Sky color', 'aria-expanded': 'false', 'aria-controls': 'km-sky-panel', title: 'Sky color' });
  const dot = el('span', 'km-sky-dot', { 'aria-hidden': 'true' });
  toggle.appendChild(dot);
  root.append(picker.root, panel, toggle);
  if (before?.parentNode) before.parentNode.insertBefore(root, before); else document.body.appendChild(root);

  // the camera's look-around listens on the window: keep the panel's pointer events here
  for (const type of ['pointerdown', 'pointermove', 'pointerup', 'pointercancel', 'wheel']) {
    root.addEventListener(type, (e) => e.stopPropagation());
  }

  function pick(color, { preview = false } = {}) {
    const sky = tint.target.weather;
    const picked = tint.set(sky ? { weather: sky, color } : color, { duration: preview ? 0.35 : DUR });
    // Dragging updates the sky immediately. Write only the committed color.
    if (!sky && !preview && picked) sunsetPreference.select(picked.id, { bands: swatchColors(anchor, picked) });
  }

  function showPreview(button, params, preview = skyOf(params)) {
    button.style.setProperty('--sky', preview);
    button.classList.toggle('km-sky-dark', luminance(gradeLinear(anchor.rgb, params)) < 0.2);
  }

  let previewWeather, sunsetPreview;
  function sync(target) {
    const sky = target.weather ?? null;
    const isDay = !!sky;
    const id = isDay ? target.dayColor : target.on === false ? 'original' : target.id;
    const isNight = !isDay && id === '#000000';
    const preview = skyOf(target);
    if (isDay) {
      daylight = { weather: sky, color: id };
      showPreview(day, target, preview);
    }
    if (!isDay && !isNight) {
      showPreview(sunset, target, preview);
      sunsetPreview = id;
    } else if (sunsetPreview !== sunsetPreference.color) {
      showPreview(sunset, makeParams(sunsetPreference.color, anchor));
      sunsetPreview = sunsetPreference.color;
    }
    weather.hidden = !isDay;
    reset.hidden = isDay ? !id : isNight || id === DEFAULT_SUNSET;
    clear.setAttribute('aria-pressed', String(sky === 'clear'));
    cloudy.setAttribute('aria-pressed', String(sky === 'cloudy'));
    day.setAttribute('aria-pressed', String(isDay));
    sunset.setAttribute('aria-pressed', String(!isDay && !isNight));
    night.setAttribute('aria-pressed', String(isNight));
    const preset = items.find((x) => x.id === id);
    for (const it of items) {
      if (previewWeather !== sky) {
        const spec = isDay ? { weather: sky, color: it.id } : it.id;
        it.button.style.setProperty('--sky', skyOf(makeParams(spec, anchor)));
      }
      const on = it === preset;
      it.button.setAttribute('aria-checked', on ? 'true' : 'false');
      // Natural daylight has no tint selected. Keep one tab stop in the palette.
      it.button.tabIndex = on || (isDay && !id && it === items[0]) ? 0 : -1;
    }
    previewWeather = sky;
    const hex = typeof id === 'string' && /^#[0-9a-f]{6}$/.test(id) ? id : null;
    const isCustom = !preset && (!isDay || !!hex);
    custom.setAttribute('aria-checked', isCustom ? 'true' : 'false');
    custom.tabIndex = isCustom ? 0 : -1;
    custom.setAttribute('aria-label', isCustom && hex ? `Custom color, ${hex}` : 'Custom color');
    if (isCustom) {
      custom.style.setProperty('--sky', preview);
      if (hex) { input.value = hex; picker.setColor(hex); }
    } else custom.style.removeProperty('--sky');
    const natural = sky === 'clear' ? 'Clear day' : 'Cloudy day';
    name.textContent = preset?.name ?? (isNight ? 'Night' : isCustom ? 'Custom' : natural);
    dot.style.setProperty('--sky', preview);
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
    if (v && focus) panel.querySelector('[aria-checked="true"], [aria-pressed="true"]').focus({ preventScroll: true });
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
