// The custom sky colour picker for the computer (2026-12-09): the browser's own colour box is small and different in
// every browser, so with a mouse the custom swatch opens this one instead, with three ways to choose a colour:
//   Grid      a fixed palette: a grey row, then 12 hues in 9 shades (made in OKLCH, so each row reads as one lightness)
//   Spectrum  hue across, light (top) to dark (bottom), full colour in the middle; drag or use the arrow keys
//   Sliders   red / green / blue, and the hex code
// Phones keep the native picker (sky_color_ui.js: iOS's own sheet has the same three views).
// It reports colours as lowercase "#rrggbb": onInput while a colour is being chosen (dragging; at most once a frame) and
// onChange once it is chosen. setColor() from outside does not report back.
import { oklabToLinear, linearToSrgb } from './sky_tint.js';

const CSS = `
.km-cp { width: 292px; box-sizing: border-box; padding: 11px 14px 13px; border-radius: 16px; color: #f3dcea;
  background: rgba(30, 20, 32, .62); border: 1px solid rgba(255, 236, 248, .2); box-shadow: 0 10px 34px rgba(16, 6, 20, .45);
  -webkit-backdrop-filter: blur(16px) saturate(1.25); backdrop-filter: blur(16px) saturate(1.25);
  transform-origin: bottom right; transition: opacity .18s ease, transform .18s ease; pointer-events: auto;
  max-width: calc(100vw - 28px); max-height: calc(100vh - 24px); overflow: auto; }
.km-cp[hidden] { display: block; visibility: hidden; opacity: 0; transform: translateY(6px) scale(.97); pointer-events: none; }
.km-cp-head { display: grid; grid-template-columns: 28px 1fr 28px; align-items: center; margin: 0 0 9px; }
.km-cp-title { grid-column: 2; text-align: center; font-weight: 600; letter-spacing: .02em; }
.km-cp-close { grid-column: 3; width: 28px; height: 28px; padding: 0; border-radius: 50%; border: 0; cursor: pointer; display: grid;
  place-items: center; background: rgba(255, 236, 248, .12); color: inherit; font-size: 17px; line-height: 1; }
.km-cp-close:hover { background: rgba(255, 236, 248, .22); }
.km-cp-tabs { display: grid; grid-template-columns: repeat(3, 1fr); gap: 2px; padding: 2px; margin: 0 0 11px; border-radius: 9px;
  background: rgba(255, 236, 248, .1); }
.km-cp-tab { padding: 5px 0; border: 0; border-radius: 7px; cursor: pointer; background: transparent; color: inherit; opacity: .75;
  transition: background .15s ease, opacity .15s ease; }
.km-cp-tab:hover { opacity: 1; }
.km-cp-tab[aria-selected="true"] { background: rgba(255, 236, 248, .9); color: #2a1a2a; opacity: 1; font-weight: 600; }
.km-cp :focus-visible { outline: 2px solid #fff; outline-offset: 2px; }
.km-cp-view[hidden] { display: none; }
.km-cp-grid { display: grid; grid-template-columns: repeat(12, 1fr); width: 264px; height: 220px; border-radius: 10px; overflow: hidden; }
.km-cp-cell { position: relative; padding: 0; border: 0; margin: 0; cursor: pointer; background: var(--c); }
.km-cp-cell[aria-checked="true"] { z-index: 1; box-shadow: inset 0 0 0 2px #fff, 0 0 0 1px rgba(0, 0, 0, .35); }
.km-cp .km-cp-cell:focus-visible { z-index: 2; outline: 2px dashed #fff; outline-offset: -1px; box-shadow: 0 0 0 2px rgba(0, 0, 0, .5); }
.km-cp-spec { position: relative; width: 264px; height: 220px; border-radius: 10px; cursor: crosshair; touch-action: none;
  outline-offset: 2px; }
.km-cp-spec canvas { display: block; width: 264px; height: 220px; border-radius: 10px; }
.km-cp-mark { position: absolute; left: 0; top: 0; width: 18px; height: 18px; margin: -9px 0 0 -9px; border-radius: 50%;
  box-sizing: border-box; border: 2.5px solid #fff; box-shadow: 0 0 0 1px rgba(0, 0, 0, .35), 0 1px 4px rgba(0, 0, 0, .4);
  background: var(--c); pointer-events: none; }
.km-cp-sliders { display: grid; gap: 12px; width: 264px; min-height: 220px; align-content: start; padding-top: 4px; box-sizing: border-box; }
.km-cp-row { display: grid; grid-template-columns: 14px 1fr 34px; align-items: center; gap: 10px; }
.km-cp-row label { font-weight: 600; opacity: .85; }
.km-cp-row output { text-align: right; font-variant-numeric: tabular-nums; opacity: .9; }
.km-cp-range { -webkit-appearance: none; appearance: none; width: 100%; height: 22px; margin: 0; border-radius: 11px; cursor: pointer;
  background: var(--track); box-shadow: inset 0 0 0 1px rgba(255, 255, 255, .25); }
.km-cp-range::-webkit-slider-thumb { -webkit-appearance: none; appearance: none; width: 20px; height: 20px; border-radius: 50%;
  background: #fff; border: 0; box-shadow: 0 0 0 1px rgba(0, 0, 0, .25), 0 1px 4px rgba(0, 0, 0, .4); }
.km-cp-range::-moz-range-thumb { width: 20px; height: 20px; border-radius: 50%; background: #fff; border: 0;
  box-shadow: 0 0 0 1px rgba(0, 0, 0, .25), 0 1px 4px rgba(0, 0, 0, .4); }
.km-cp-range::-moz-range-track { background: transparent; }
.km-cp-hexrow { display: flex; align-items: center; justify-content: flex-end; gap: 10px; margin-top: 4px; }
.km-cp-hexrow label { opacity: .85; }
.km-cp-hex { width: 92px; box-sizing: border-box; padding: 5px 8px; border-radius: 7px; border: 1px solid rgba(255, 236, 248, .25);
  background: rgba(0, 0, 0, .22); color: inherit; font: inherit; font-variant-numeric: tabular-nums; text-transform: uppercase; }
.km-cp-hex[aria-invalid="true"] { border-color: #ff9aa8; }
.km-cp-foot { display: flex; align-items: center; gap: 12px; margin-top: 12px; }
.km-cp-swatch { width: 46px; height: 32px; border-radius: 9px; background: var(--c); box-shadow: inset 0 0 0 1px rgba(255, 255, 255, .3); }
.km-cp-code { font-variant-numeric: tabular-nums; letter-spacing: .04em; opacity: .9; }
@media (prefers-reduced-motion: reduce) { .km-cp, .km-cp * { transition: none !important; } }
`;

// ------------------------------------------------------------------ colour maths (sRGB 0-255 unless named otherwise)
const clamp = (x, a, b) => Math.min(b, Math.max(a, x));
const hex2 = (v) => Math.round(clamp(v, 0, 255)).toString(16).padStart(2, '0');
const toHex = ([r, g, b]) => `#${hex2(r)}${hex2(g)}${hex2(b)}`;
export function parseHex(s) {
  const m = /^#?([0-9a-f]{3}|[0-9a-f]{6})$/i.exec(String(s ?? '').trim());
  if (!m) return null;
  const h = m[1].length === 3 ? m[1].replace(/./g, '$&$&') : m[1];
  return [0, 2, 4].map((i) => parseInt(h.slice(i, i + 2), 16));
}
const normHex = (s) => { const rgb = parseHex(s); return rgb ? toHex(rgb) : null; };

/** HSL (h degrees, s and l 0..1) to sRGB 0-255. */
function hslToRgb(h, s, l) {
  const k = (n) => (n + h / 30) % 12;
  const a = s * Math.min(l, 1 - l);
  const f = (n) => l - a * Math.max(-1, Math.min(k(n) - 3, 9 - k(n), 1));
  return [f(0) * 255, f(8) * 255, f(4) * 255];
}
/** sRGB 0-255 to HSL (h degrees, s and l 0..1); h is null for a grey. */
function rgbToHsl([r, g, b]) {
  r /= 255; g /= 255; b /= 255;
  const max = Math.max(r, g, b), min = Math.min(r, g, b), d = max - min, l = (max + min) / 2;
  if (d < 1e-6) return { h: null, s: 0, l };
  const s = d / (1 - Math.abs(2 * l - 1));
  const h = max === r ? ((g - b) / d) % 6 : max === g ? (b - r) / d + 2 : (r - g) / d + 4;
  return { h: (h * 60 + 360) % 360, s, l };
}

/** OKLCH to sRGB 0-255, chroma reduced until the colour is inside sRGB (the hue and lightness stay). */
function oklch(L, C, hDeg) {
  const lin = (c) => oklabToLinear([L, c * Math.cos(hDeg * Math.PI / 180), c * Math.sin(hDeg * Math.PI / 180)]);
  const inside = (rgb) => rgb.every((x) => x >= -1e-4 && x <= 1 + 1e-4);
  let lo = 0, hi = C;
  if (!inside(lin(hi))) {
    for (let i = 0; i < 24; i++) { const mid = (lo + hi) / 2; if (inside(lin(mid))) lo = mid; else hi = mid; }
    hi = lo;
  }
  return lin(hi).map((x) => linearToSrgb(clamp(x, 0, 1)) * 255);
}

// the grid: a grey row (white to black, even steps of OKLab lightness), then 12 hues (OKLCH degrees, rainbow order from
// cyan as the phone's grid has it) in 9 shades, darkest first; the middle shades are the most colourful
const HUES = [
  ['Cyan', 215], ['Blue', 252], ['Indigo', 280], ['Violet', 305], ['Magenta', 335], ['Red', 25],
  ['Orange', 48], ['Amber', 68], ['Gold', 88], ['Yellow', 105], ['Lime', 125], ['Green', 145],
];
const SHADES = [0.3, 0.39, 0.48, 0.57, 0.66, 0.75, 0.83, 0.9, 0.955];
function gridColors() {
  const rows = [];
  rows.push(Array.from({ length: 12 }, (_, i) => {
    const L = 1 - i / 11;
    const v = linearToSrgb(clamp(L ** 3, 0, 1)) * 255;   // OKLab lightness of a grey is the cube root of its linear value
    return { hex: toHex([v, v, v]), name: i === 0 ? 'White' : i === 11 ? 'Black' : `Grey ${i}` };
  }));
  SHADES.forEach((L, j) => {
    const want = 0.24 * (1 - ((L - 0.62) / 0.42) ** 2);   // colourful in the middle, soft toward black and white
    rows.push(HUES.map(([name, h]) => ({ hex: toHex(oklch(L, Math.max(0.02, want), h)), name: `${name}, shade ${j + 1} of 9` })));
  });
  return rows;
}

const SPEC_W = 264, SPEC_H = 220;

/**
 * @param {object} o
 * @param {(hex: string) => void} o.onInput    while choosing (at most once a frame)
 * @param {(hex: string) => void} o.onChange   when a colour is chosen
 * @param {() => void} [o.onClose]             the picker closed itself (its close button, Escape)
 */
export function createColorPicker({ onInput, onChange, onClose = () => {} }) {
  if (!document.getElementById('km-cp-style')) {
    const style = document.createElement('style');
    style.id = 'km-cp-style';
    style.textContent = CSS;
    document.head.appendChild(style);
  }
  const el = (tag, cls, attrs = {}) => {
    const e = document.createElement(tag);
    if (cls) e.className = cls;
    for (const [k, v] of Object.entries(attrs)) e.setAttribute(k, v);
    return e;
  };

  let hex = '#b9a3e3';            // the colour shown
  let rgb = parseHex(hex);
  let specHue = 0, specL = 0.5;   // the spectrum's own position (a grey keeps the hue it had)

  const root = el('div', 'km-cp', { id: 'km-cp', role: 'dialog', 'aria-label': 'Custom sky color' });
  root.hidden = true;

  // ---- header
  const head = el('div', 'km-cp-head');
  const title = el('span', 'km-cp-title');
  title.textContent = 'Colors';
  const close = el('button', 'km-cp-close', { type: 'button', 'aria-label': 'Close', title: 'Close' });
  close.textContent = '×';
  head.append(title, close);

  // ---- tabs
  const TABS = [['grid', 'Grid'], ['spectrum', 'Spectrum'], ['sliders', 'Sliders']];
  const tabList = el('div', 'km-cp-tabs', { role: 'tablist', 'aria-label': 'Ways to choose a color' });
  const tabs = {}, views = {};
  for (const [id, label] of TABS) {
    const t = el('button', 'km-cp-tab', { type: 'button', role: 'tab', id: `km-cp-tab-${id}`, 'aria-controls': `km-cp-view-${id}` });
    t.textContent = label;
    t.addEventListener('click', () => showTab(id, true));
    tabList.appendChild(t);
    tabs[id] = t;
    views[id] = el('div', 'km-cp-view', { role: 'tabpanel', id: `km-cp-view-${id}`, 'aria-labelledby': `km-cp-tab-${id}` });
  }
  tabList.addEventListener('keydown', (e) => {
    const step = { ArrowRight: 1, ArrowLeft: -1 }[e.key];
    if (!step) return;
    e.preventDefault();
    const ids = TABS.map((x) => x[0]);
    showTab(ids[(ids.indexOf(current) + step + ids.length) % ids.length], true);
  });
  let current = 'grid';
  function showTab(id, focusTab = false) {
    current = id;
    for (const [k] of TABS) {
      const on = k === id;
      tabs[k].setAttribute('aria-selected', on ? 'true' : 'false');
      tabs[k].tabIndex = on ? 0 : -1;
      views[k].hidden = !on;
    }
    if (id === 'spectrum') drawSpectrum();
    if (focusTab) tabs[id].focus({ preventScroll: true });
  }

  // ---- Grid
  const rows = gridColors();
  const grid = el('div', 'km-cp-grid', { role: 'radiogroup', 'aria-label': 'Color grid' });
  const cells = [];
  rows.forEach((row, r) => row.forEach((c, k) => {
    const b = el('button', 'km-cp-cell', { type: 'button', role: 'radio', 'aria-checked': 'false', 'aria-label': c.name, title: c.hex.toUpperCase(), tabindex: '-1' });
    b.style.setProperty('--c', c.hex);
    b.addEventListener('click', () => {
      b.focus({ preventScroll: true });   // Safari and Firefox do not focus a clicked button: the arrow keys go on from here
      choose(parseHex(c.hex), 'grid', true);
    });
    grid.appendChild(b);
    cells.push({ hex: c.hex, r, k, b });
  }));
  grid.addEventListener('keydown', (e) => {
    const i = cells.findIndex((c) => c.b === document.activeElement);
    if (i < 0) return;
    const d = { ArrowRight: [0, 1], ArrowLeft: [0, -1], ArrowDown: [1, 0], ArrowUp: [-1, 0] }[e.key];
    if (!d) return;
    e.preventDefault();
    const r = clamp(cells[i].r + d[0], 0, rows.length - 1), k = clamp(cells[i].k + d[1], 0, 11);
    const next = cells[r * 12 + k];
    for (const c of cells) c.b.tabIndex = c === next ? 0 : -1;
    next.b.focus({ preventScroll: true });
    choose(parseHex(next.hex), 'grid', true);
  });
  views.grid.appendChild(grid);

  // ---- Spectrum
  const spec = el('div', 'km-cp-spec', { role: 'slider', tabindex: '0', 'aria-label': 'Color spectrum: hue left to right, light to dark top to bottom',
    'aria-valuemin': '0', 'aria-valuemax': '360' });
  const canvas = el('canvas');
  const mark = el('span', 'km-cp-mark', { 'aria-hidden': 'true' });
  spec.append(canvas, mark);
  views.spectrum.appendChild(spec);
  let drawnScale = 0;
  function drawSpectrum() {
    const s = Math.min(3, Math.max(1, window.devicePixelRatio || 1));
    if (drawnScale === s) return;
    drawnScale = s;
    canvas.width = Math.round(SPEC_W * s);
    canvas.height = Math.round(SPEC_H * s);
    const g = canvas.getContext('2d');
    const across = g.createLinearGradient(0, 0, canvas.width, 0);
    for (let h = 0; h <= 360; h += 30) across.addColorStop(h / 360, `hsl(${h % 360} 100% 50%)`);
    g.fillStyle = across;
    g.fillRect(0, 0, canvas.width, canvas.height);
    // HSL at full saturation: white over the top half, black over the bottom half (both blends are linear in sRGB, which
    // is how the canvas mixes, so each point is exactly hsl(hue, 100%, light))
    const down = g.createLinearGradient(0, 0, 0, canvas.height);
    down.addColorStop(0, 'rgba(255,255,255,1)');
    down.addColorStop(0.5, 'rgba(255,255,255,0)');
    down.addColorStop(0.5, 'rgba(0,0,0,0)');
    down.addColorStop(1, 'rgba(0,0,0,1)');
    g.fillStyle = down;
    g.fillRect(0, 0, canvas.width, canvas.height);
  }
  const specRgb = () => hslToRgb(specHue, 1, specL);
  function placeMark() {
    mark.style.transform = `translate(${(specHue / 360) * SPEC_W}px, ${(1 - specL) * SPEC_H}px)`;
    mark.style.setProperty('--c', hex);
    spec.setAttribute('aria-valuenow', String(Math.round(specHue)));
    spec.setAttribute('aria-valuetext', `hue ${Math.round(specHue)} degrees, light ${Math.round(specL * 100)} percent`);
  }
  function specAt(e) {
    const r = spec.getBoundingClientRect();
    specHue = Math.min(359.9, clamp((e.clientX - r.left) / r.width, 0, 1) * 360);   // the right edge is red again, as the left
    specL = 1 - clamp((e.clientY - r.top) / r.height, 0, 1);
  }
  let dragId = null;
  spec.addEventListener('pointerdown', (e) => {
    if (e.button !== 0) return;
    e.preventDefault();
    spec.focus({ preventScroll: true });
    dragId = e.pointerId;
    spec.setPointerCapture(e.pointerId);
    specAt(e);
    choose(specRgb(), 'spectrum', false);
  });
  spec.addEventListener('pointermove', (e) => {
    if (e.pointerId !== dragId) return;
    specAt(e);
    choose(specRgb(), 'spectrum', false);
  });
  const endDrag = (e) => {
    if (e.pointerId !== dragId) return;
    dragId = null;
    commit();
  };
  spec.addEventListener('pointerup', endDrag);
  spec.addEventListener('pointercancel', endDrag);
  spec.addEventListener('lostpointercapture', endDrag);
  spec.addEventListener('keydown', (e) => {
    const big = e.shiftKey ? 5 : 1;
    const d = { ArrowRight: [2, 0], ArrowLeft: [-2, 0], ArrowUp: [0, 0.01], ArrowDown: [0, -0.01] }[e.key];
    if (!d) return;
    e.preventDefault();
    specHue = (specHue + d[0] * big + 360) % 360;
    specL = clamp(specL + d[1] * big, 0, 1);
    choose(specRgb(), 'spectrum', false);
  });
  spec.addEventListener('keyup', (e) => { if (e.key.startsWith('Arrow')) commit(); });

  // ---- Sliders
  const sliders = el('div', 'km-cp-sliders');
  const CH = [['R', 'Red'], ['G', 'Green'], ['B', 'Blue']];
  const ranges = CH.map(([short, long], i) => {
    const row = el('div', 'km-cp-row');
    const id = `km-cp-${short.toLowerCase()}`;
    const label = el('label', '', { for: id, title: long });
    label.textContent = short;
    const range = el('input', 'km-cp-range', { type: 'range', id, min: '0', max: '255', step: '1', 'aria-label': long });
    const out = el('output', '', { for: id });
    range.addEventListener('input', () => {
      const next = rgb.slice();
      next[i] = +range.value;
      choose(next, 'sliders', false);
    });
    range.addEventListener('change', () => commit());
    row.append(label, range, out);
    sliders.appendChild(row);
    return { range, out };
  });
  const hexRow = el('div', 'km-cp-hexrow');
  const hexLabel = el('label', '', { for: 'km-cp-hex' });
  hexLabel.textContent = 'Hex color';
  const hexIn = el('input', 'km-cp-hex', { id: 'km-cp-hex', type: 'text', maxlength: '7', spellcheck: 'false', autocomplete: 'off', inputmode: 'text' });
  hexRow.append(hexLabel, hexIn);
  sliders.appendChild(hexRow);
  hexIn.addEventListener('input', () => {
    const v = parseHex(hexIn.value);
    hexIn.setAttribute('aria-invalid', v || hexIn.value.trim() === '' ? 'false' : 'true');
    if (v && /^#?[0-9a-f]{6}$/i.test(hexIn.value.trim())) choose(v, 'hex', false);
  });
  const applyHex = () => {
    const v = parseHex(hexIn.value);
    if (v) choose(v, 'hex', true); else { hexIn.value = hex.toUpperCase(); hexIn.setAttribute('aria-invalid', 'false'); }
  };
  hexIn.addEventListener('change', applyHex);
  hexIn.addEventListener('keydown', (e) => { if (e.key === 'Enter') { e.preventDefault(); applyHex(); } });
  views.sliders.appendChild(sliders);

  // ---- footer: the chosen colour
  const foot = el('div', 'km-cp-foot');
  const swatch = el('span', 'km-cp-swatch', { 'aria-hidden': 'true' });
  const code = el('span', 'km-cp-code', { 'aria-live': 'polite' });
  foot.append(swatch, code);

  root.append(head, tabList, ...TABS.map(([id]) => views[id]), foot);

  // ---- state
  let raf = 0, pending = null, dirty = false;
  function emitInput() {
    raf = 0;
    if (pending) onInput(pending);
    pending = null;
  }
  /** A colour chosen in the picker (`from` says which view, so that view keeps its own position). */
  function choose(next, from, final) {
    rgb = next.map((x) => Math.round(clamp(x, 0, 255)));
    hex = toHex(rgb);
    render(from);
    if (final) { cancelAnimationFrame(raf); raf = 0; pending = null; dirty = false; onChange(hex); return; }
    dirty = true;
    pending = hex;
    if (!raf) raf = requestAnimationFrame(emitInput);
  }
  function commit() {
    if (!dirty) return;
    dirty = false;
    cancelAnimationFrame(raf); raf = 0; pending = null;
    onChange(hex);
  }
  function render(from = null) {
    if (from !== 'spectrum') {
      const hsl = rgbToHsl(rgb);
      if (hsl.h !== null) specHue = hsl.h;
      specL = hsl.l;
    }
    placeMark();
    for (const c of cells) c.b.setAttribute('aria-checked', c.hex === hex ? 'true' : 'false');
    const on = cells.find((c) => c.hex === hex);
    if (on) for (const c of cells) c.b.tabIndex = c === on ? 0 : -1;   // the grid's one tab stop is the chosen cell
    if (!cells.some((c) => c.b.tabIndex === 0)) cells[0].b.tabIndex = 0;
    ranges.forEach(({ range, out }, i) => {
      if (from !== 'sliders' || document.activeElement !== range) range.value = String(rgb[i]);
      out.textContent = String(rgb[i]);
      const lo = rgb.slice(), hi = rgb.slice();
      lo[i] = 0; hi[i] = 255;
      range.style.setProperty('--track', `linear-gradient(to right, ${toHex(lo)}, ${toHex(hi)})`);
      range.setAttribute('aria-valuetext', `${CH[i][1]} ${rgb[i]}`);
    });
    if (from !== 'hex') { hexIn.value = hex.toUpperCase(); hexIn.setAttribute('aria-invalid', 'false'); }
    swatch.style.setProperty('--c', hex);
    code.textContent = hex.toUpperCase();
  }

  close.addEventListener('click', () => { api.close(); onClose(); });
  root.addEventListener('keydown', (e) => {
    if (e.key !== 'Escape') return;
    e.preventDefault();
    e.stopPropagation();   // the sky panel and the portfolio stay as they are: only the picker closes
    api.close();
    onClose();
  });

  showTab('grid');
  render();

  const api = {
    root,
    get isOpen() { return !root.hidden; },
    /** Show a colour chosen elsewhere (no onInput / onChange); the same colour again changes nothing. */
    setColor(value) {
      const h = normHex(value);
      if (!h || h === hex) return;
      rgb = parseHex(h);
      hex = h;
      render();
    },
    open(value, { focus = true } = {}) {
      if (value) api.setColor(value);
      root.hidden = false;
      if (current === 'spectrum') drawSpectrum();
      if (focus) {
        const target = current === 'grid' ? (cells.find((c) => c.b.tabIndex === 0)?.b ?? tabs.grid)
          : current === 'spectrum' ? spec : ranges[0].range;
        target.focus({ preventScroll: true });
      }
    },
    close() {
      if (root.hidden) return;
      commit();
      root.hidden = true;
    },
  };
  return api;
}
