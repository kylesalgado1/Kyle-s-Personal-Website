// Cloudflare Worker for the static-assets deploy (wrangler.jsonc: "main" + the ASSETS binding).
//
// Every request that matches a file in dist/ is answered by Workers Static Assets directly, without running this code.
// This Worker only sees requests that match no asset. Its one job: a file over Cloudflare's 25 MiB per-asset limit
// (sunset-environment/sunset-environment.glb, 35.7 MiB) is deployed as <=20 MiB byte-exact parts listed in /_split.json
// (deploy/build-dist.mjs); here the parts are streamed back together at the file's ORIGINAL url with the original
// Content-Length, so the page, the loader's byte-accurate progress bar and GLTFLoader need no change.
// Anything else falls through to the assets binding's own 404 (dist/ has no SPA fallback on purpose: a missing
// asset must stay a 404, which main.js relies on to fall back to the placeholder model).

let manifestPromise = null;

function loadManifest(env, url) {
  if (!manifestPromise) {
    manifestPromise = env.ASSETS.fetch(new URL('/_split.json', url))
      .then((r) => { if (!r.ok) throw new Error(`/_split.json ${r.status}`); return r.json(); })
      .catch(() => { manifestPromise = null; return { files: {} }; });
  }
  return manifestPromise;
}

export default {
  async fetch(request, env, ctx) {
    const url = new URL(request.url);
    if (request.method !== 'GET' && request.method !== 'HEAD') return env.ASSETS.fetch(request);   // static site: the assets binding answers 405/404
    let path;
    try { path = decodeURIComponent(url.pathname); } catch { return new Response('bad path', { status: 400 }); }
    const file = (await loadManifest(env, url)).files?.[path];
    if (!file) return env.ASSETS.fetch(request);

    const etag = `"${file.sha256.slice(0, 32)}"`;
    const headers = {
      'Content-Type': file.type,
      'Content-Length': String(file.size),
      ETag: etag,
      'Cache-Control': 'public, max-age=0, must-revalidate',   // what the static assets send: revalidate by ETag
      'X-Content-Type-Options': 'nosniff',
    };
    const inm = request.headers.get('If-None-Match');
    if (inm && inm.split(',').some((t) => t.trim().replace(/^W\//, '') === etag)) {
      return new Response(null, { status: 304, headers: { ETag: etag, 'Cache-Control': headers['Cache-Control'] } });
    }
    if (request.method === 'HEAD') return new Response(null, { status: 200, headers });

    const { readable, writable } = new FixedLengthStream(file.size);
    ctx.waitUntil((async () => {
      try {
        for (const part of file.parts) {
          const r = await env.ASSETS.fetch(new URL(part.path, url));
          if (!r.ok || !r.body) throw new Error(`${part.path}: ${r.status}`);
          await r.body.pipeTo(writable, { preventClose: true });
        }
        await writable.close();
      } catch (err) {
        console.error('split asset stream failed:', path, err && err.message);
        await writable.abort(err).catch(() => {});
      }
    })());
    return new Response(readable, { status: 200, headers });
  },
};
