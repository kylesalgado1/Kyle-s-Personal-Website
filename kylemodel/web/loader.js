// The loading screen (2026-12-02). A classic script (not a module) at the end of index.html: the screen itself is static
// markup and CSS there, so the name, the tagline and the sunset backdrop paint at once, before three.js is fetched. This
// script then:
//   * checks for WebGL 2 (three.js r187 needs it); without it the screen says so and points to the plain version
//     (resume.html), and the 3D viewer is never loaded. ?nowebgl fakes that, for testing.
//   * loads the viewer (import('./main.js')); a viewer that fails to load or start shows the same fallback, with Try again.
//   * fills the progress bar from the viewer's real progress (main.js calls window.__kyleLoader): the two downloads by
//     bytes (the environment is ~37 MB, Kyle ~3 MB), then the environment's warm-up (textures and meshes uploading), then a
//     few drawn frames. Without a Content-Length (a compressed deploy) the bytes count against the expected sizes.
//   * fades into the scene once it is complete (main.js calls done()), or, if the environment is slow, once Kyle has been
//     drawing for a while and MAX_WAIT has passed: the scene then finishes loading as before (the status line, bottom left).
//   * names and tagline follow content.js (title.name / title.tagline / theme.font) once it loads.
// Off (window.__kyleLoader = null, the viewer loads directly) under ?capture, ?inspect and ?noloader: index.html's
// head script sets the kl-off class before the first paint.
(function () {
  'use strict';
  var html = document.documentElement;
  var root = document.getElementById('kl');
  var params = new URLSearchParams(location.search);
  var OFF = !root || html.classList.contains('kl-off');

  function loadViewer(onFail) {
    return import('./main.js').catch(function (err) {
      console.error(err);
      if (onFail) onFail(err);
    });
  }

  if (OFF) {
    window.__kyleLoader = null;
    if (root) root.remove();
    loadViewer(null);
    return;
  }

  // ---------------------------------------------------------------- tuning
  var MAX_WAIT = 20000;        // ms the page was visible: past it, a slow environment no longer holds the screen once Kyle shows
  var KYLE_SETTLE = 1500;      // ... and Kyle has been drawing this long (ms; main.js calls kyle() after his first drawn frame)
  var STALL = 25000;           // ms without any progress before the screen says it is slow (and stresses the skip link)
  var HOLD_FULL = 250;         // ms the full bar shows before the fade
  var FADE = 1100;             // ms, as .kl's transition (index.html)
  var EXPECT = { model: 3.0e6, env: 37.4e6 };         // bytes, when the server does not say
  var SHARE = { download: 0.86, warm: 0.11 };          // of the bar: downloads, the environment's warm-up; the rest: first frames
  var reduced = typeof matchMedia === 'function' && matchMedia('(prefers-reduced-motion: reduce)').matches;
  var now = function () { return performance.now(); };

  var $ = function (sel) { return root.querySelector(sel); };
  var bar = $('.kl-bar'), fill = $('.kl-fill'), load = $('.kl-load'), text = $('.kl-text'), live = $('.kl-sr');

  // ---------------------------------------------------------------- the page under the screen: out of the tab order
  // (body children are inert while the screen covers them, including the ones the viewer adds later: the menu, the sky picker)
  var inerted = [];
  function inertOther(n) {
    if (n === root || n.nodeType !== 1 || n.tagName === 'SCRIPT' || n.tagName === 'STYLE' || n.inert) return;
    n.inert = true;
    inerted.push(n);
  }
  Array.prototype.forEach.call(document.body.children, inertOther);
  var observer = new MutationObserver(function (list) {
    list.forEach(function (m) { Array.prototype.forEach.call(m.addedNodes, inertOther); });
  });
  observer.observe(document.body, { childList: true });

  // ---------------------------------------------------------------- state
  var st = {
    env: true,                                         // main.js expect(): is there an environment to wait for
    bytes: { model: { l: 0, t: 0, done: false }, env: { l: 0, t: 0, done: false } },
    any: false,                                        // any progress yet (the bar leaves its sweep)
    warm: null,                                        // 0..1 once the environment warms up
    kyleAt: 0,                                         // when Kyle started drawing
    last: now(),                                       // last progress
    shown: 0,                                          // the bar as drawn (eases toward the target, never back)
    covering: true, failed: false, slow: false,
    reveal: [],
  };
  // time the page was visible (a tab opened in the background does not count: its frames do not run, so nothing was shown)
  var visible = { ms: 0, at: now() };

  function target() {
    if (st.warm !== null) return SHARE.download + SHARE.warm * st.warm;
    var keys = st.env ? ['model', 'env'] : ['model'];
    var have = 0, want = 0;
    keys.forEach(function (k) {
      var b = st.bytes[k], total = b.t || EXPECT[k];
      want += total;
      have += b.done ? total : Math.min(b.l, b.t ? b.t : total * 0.97);
    });
    return want ? SHARE.download * have / want : 0;
  }
  function stage() {
    if (st.warm !== null || (st.bytes.model.done && (!st.env || st.bytes.env.done))) return 'Setting the scene…';
    if (!st.bytes.model.done) return st.any ? 'Loading Kyle…' : 'Loading…';
    return html.classList.contains('kl-day') ? 'Loading the sky…' : 'Loading the sunset…';
  }
  var lastStage = '';
  function announce(s) { if (s !== lastStage) { lastStage = s; live.textContent = s; } }

  function touched() {
    st.last = now();
    if (!st.any) { st.any = true; load.classList.remove('kl-indet'); }
    if (st.slow) { st.slow = false; lastStage = ''; root.classList.remove('kl-slow'); }
  }

  // ---------------------------------------------------------------- drawing (rAF while covering)
  var prevT = now();
  function draw() {
    if (!st.covering || st.failed) return;
    var t = now(), dt = Math.min(0.1, (t - prevT) / 1000);
    prevT = t;
    var goal = Math.min(1, target());
    if (goal > st.shown) st.shown += (goal - st.shown) * (reduced ? 1 : 1 - Math.exp(-dt * 7));
    if (st.any) {
      fill.style.transform = 'scaleX(' + st.shown.toFixed(4) + ')';
      var pct = Math.floor(st.shown * 100);
      bar.setAttribute('aria-valuenow', String(pct));
      var s = stage();
      text.textContent = st.slow ? 'Still loading — taking longer than usual · ' + pct + '%' : s + ' ' + pct + '%';
      if (!st.slow) announce(s);           // (the stall message stays until progress resumes)
    }
    requestAnimationFrame(draw);
  }
  requestAnimationFrame(draw);

  // the slow cases, on a timer (rAF stops in a background tab)
  var watch = setInterval(function () {
    if (!st.covering || st.failed) { clearInterval(watch); return; }
    var t = now();
    if (!document.hidden) visible.ms += t - visible.at;
    visible.at = t;
    if (document.hidden) return;
    // (only while the environment is still downloading: its warm-up is local work that ends, and letting go during it would
    // show Kyle on the bare backdrop just before the environment swaps in)
    if (st.kyleAt && st.env && !st.bytes.env.done && visible.ms > MAX_WAIT && t - st.kyleAt > KYLE_SETTLE) { done(); return; }
    if (!st.slow && t - st.last > STALL) {
      st.slow = true;
      root.classList.add('kl-slow');
      text.textContent = 'Still loading — taking longer than usual';
      announce('Still loading, taking longer than usual. The résumé link skips the 3D.');
    }
  }, 250);

  // ---------------------------------------------------------------- reveal / fail
  function done() {
    if (!st.covering || st.failed) return;
    st.covering = false;
    clearInterval(watch);
    fill.style.transition = 'transform .25s ease';
    fill.style.transform = 'scaleX(1)';
    load.classList.remove('kl-indet');
    bar.setAttribute('aria-valuenow', '100');
    observer.disconnect();
    inerted.forEach(function (n) { n.inert = false; });
    inerted.length = 0;
    st.reveal.forEach(function (fn) { try { fn(); } catch (err) { console.error(err); } });
    alignTitle();
    setTimeout(function () {
      if (root.contains(document.activeElement)) document.activeElement.blur();
      root.classList.add('kl-out');
      var gone = false;
      var remove = function () { if (!gone) { gone = true; root.remove(); } };
      root.addEventListener('transitionend', function (e) { if (e.target === root) remove(); });
      setTimeout(remove, (reduced ? 250 : FADE) + 400);
    }, reduced ? 0 : HOLD_FULL);
  }

  /** Lay the name exactly over the menu's title underneath (portfolio_ui.js), so the fade shows no jump: the two boxes match,
   *  but their 3D depth scales about each box's centre and the boxes differ in height below the tagline (~1 px). */
  function alignTitle() {
    var kp = document.querySelector('.kp[data-state="title"] .kp-name');
    var mine = $('.kl-name');
    if (!kp || !mine) return;
    var a = kp.getBoundingClientRect(), b = mine.getBoundingClientRect();
    var dx = a.left - b.left, dy = a.top - b.top;
    if (Math.abs(dx) < 12 && Math.abs(dy) < 12) $('.kl-title-in').style.translate = dx.toFixed(2) + 'px ' + dy.toFixed(2) + 'px';
  }

  var FAIL = {
    webgl: { title: 'This device can\'t show the 3D scene', text: 'This browser doesn\'t support the 3D graphics the site uses. Everything is on the plain version too.', retry: false },
    error: { title: 'The 3D scene didn\'t load', text: 'Try again, or read everything on the plain version.', retry: true },
  };
  function fail(kind, detail) {
    if (st.failed || !st.covering) return;
    st.failed = true;
    clearInterval(watch);
    var f = FAIL[kind] || FAIL.error;
    $('.kl-fail-title').textContent = f.title;
    $('.kl-fail-text').textContent = f.text;
    $('.kl-fail-detail').textContent = detail ? String(detail).slice(0, 200) : '';
    var retry = $('.kl-retry');
    retry.hidden = !f.retry;
    root.classList.add('kl-failed');
    $('.kl-btn-main').focus();                            // (scrolled into view on a short screen)
  }
  $('.kl-retry').addEventListener('click', function () { location.reload(); });

  // ---------------------------------------------------------------- the viewer's side (main.js)
  window.__kyleLoader = {
    /** true while the screen covers the scene (main.js: no early-frame overlay for the environment swap) */
    get covering() { return st.covering && !st.failed; },
    /** which downloads the bar waits for */
    expect: function (o) { st.env = !(o && o.env === false); },
    /** a download's progress (bytes; total 0 when the server does not say) */
    bytes: function (key, loaded, total) {
      var b = st.bytes[key];
      if (!b) return;
      b.l = Math.max(b.l, +loaded || 0);
      if (+total > 0) b.t = +total;
      touched();
    },
    /** a download finished (or failed: either way the bar stops waiting for it) */
    complete: function (key) { if (st.bytes[key]) { st.bytes[key].done = true; touched(); } },
    /** the environment's warm-up: items uploaded of total */
    warm: function (n, total) { st.warm = total > 0 ? Math.min(1, Math.max(0, n / total)) : 1; touched(); },
    /** Kyle is drawing (under the screen) */
    kyle: function () { if (!st.kyleAt) st.kyleAt = now(); touched(); },
    /** the scene is complete: fade into it */
    done: done,
    /** the viewer could not start: kind 'webgl' | 'error' */
    fail: fail,
    /** called once when the screen starts to fade */
    onReveal: function (fn) { if (typeof fn === 'function') st.reveal.push(fn); },
  };

  // ---------------------------------------------------------------- title text from content.js (the defaults are in index.html)
  import('./content.js').then(function (m) {
    var c = (m && m.default) || {};
    var t = c.title || {};
    var s = function (x) { return typeof x === 'string' ? x.trim() : ''; };
    if (s(t.name)) $('.kl-name').textContent = s(t.name);
    if (typeof t.tagline === 'string') $('.kl-tag').textContent = s(t.tagline);
    if (c.theme && s(c.theme.font)) root.style.setProperty('--kp-font', s(c.theme.font));
  }).catch(function () { /* content.js has an error: the viewer's status line says so; the defaults stay */ });

  // ---------------------------------------------------------------- start
  function hasWebGL2() {
    if (params.has('nowebgl')) return false;
    try {
      var c = document.createElement('canvas');
      var gl = c.getContext('webgl2');
      if (!gl) return false;
      var lose = gl.getExtension('WEBGL_lose_context');
      if (lose) lose.loseContext();
      return true;
    } catch (err) { return false; }
  }
  if (!hasWebGL2()) { fail('webgl'); return; }
  loadViewer(function (err) { fail('error', err && err.message); });
})();
