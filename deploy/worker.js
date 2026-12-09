// Cloudflare Worker for the static-assets deploy (wrangler.jsonc: "main", the ASSETS binding and the MODELS R2 binding).
//
// Every request that matches a file in dist/ is answered by Workers Static Assets directly, without running this code.
// This Worker only sees requests that match no asset. The GLB models are not in dist/ (they are gitignored and the
// desktop environment is over the 25 MiB static-asset limit): they live in R2 under immutable, content-hashed keys
// listed in deploy/assets.json (deploy/assets.mjs uploads them). Here each model is served from R2 at its ORIGINAL url,
// byte for byte, with Content-Length, ETag and conditional (304) support, so the page, the loader's byte-accurate
// progress bar and GLTFLoader need no change. Anything else falls through to the assets binding's own 404 (no SPA
// fallback on purpose: a missing model must stay a 404, which main.js relies on to fall back to the placeholder).
import manifest from './assets.json';

// The portfolio page is served at the domain root "/" (no redirect, so the address bar stays "kylesalgado.com"). The page
// lives at /kylemodel/web/ and everything it loads is relative to that folder (./main.js, ../node_modules/three, ../kylemodel.glb,
// content/...), so the HTML is sent with <base href="/kylemodel/web/"> and every URL resolves exactly as before.
// One side effect of <base>: Safari and Firefox resolve an SVG paint reference like fill="url(#id)" against it, which would break
// the loading screen's hills, so those two references are made absolute (the document's own URL + #id).
async function serveRoot(request, env, url) {
  const res = await env.ASSETS.fetch(new URL('/kylemodel/web/', url));
  if (!res.ok) return res;
  const self = (url.pathname + url.search).replace(/[()'"\s]/g, (c) => encodeURIComponent(c));
  const headers = new Headers(res.headers);
  headers.delete('Content-Length'); headers.delete('ETag');
  headers.set('Cache-Control', 'public, max-age=0, must-revalidate');
  return new HTMLRewriter()
    .on('head', { element(el) { el.prepend('<base href="/kylemodel/web/">', { html: true }); } })
    .on('path', { element(el) { const f = el.getAttribute('fill'); if (f && f.startsWith('url(#')) el.setAttribute('fill', 'url(' + self + f.slice(4)); } })
    .transform(new Response(request.method === 'HEAD' ? null : res.body, { status: 200, headers }));
}

export default {
  async fetch(request, env) {
    if (request.method !== 'GET' && request.method !== 'HEAD') return env.ASSETS.fetch(request);   // the assets binding answers 405/404
    let path;
    try { path = decodeURIComponent(new URL(request.url).pathname); } catch { return new Response('bad path', { status: 400 }); }
    if (path === '/') return serveRoot(request, env, new URL(request.url));
    const entry = manifest.files[path];
    if (!entry) return env.ASSETS.fetch(request);

    const headers = new Headers();
    const base = (obj) => {
      obj.writeHttpMetadata(headers);
      headers.set('Content-Type', entry.type);
      headers.set('ETag', obj.httpEtag);
      headers.set('Accept-Ranges', 'none');   // always the whole file: three.js's loader rejects a 206, and a model is never read in parts
      headers.set('Cache-Control', 'public, max-age=0, must-revalidate');   // what the static assets send: revalidate by ETag
      headers.set('X-Content-Type-Options', 'nosniff');
    };

    try {
      if (request.method === 'HEAD') {
        const head = await env.MODELS.head(entry.key);
        if (!head) return new Response('model missing from R2', { status: 404 });
        base(head);
        headers.set('Content-Length', String(head.size));
        return new Response(null, { status: 200, headers });
      }
      const obj = await env.MODELS.get(entry.key, { onlyIf: request.headers });
      if (!obj) return new Response('model missing from R2', { status: 404 });
      base(obj);
      if (!('body' in obj)) return new Response(null, { status: obj.size === undefined ? 412 : 304, headers });   // If-None-Match / If-Match failed
      headers.set('Content-Length', String(obj.size));
      return new Response(obj.body, { status: 200, headers });
    } catch (err) {
      console.error('R2 read failed:', path, err && err.message);
      return new Response('model unavailable', { status: 502 });
    }
  },
};
