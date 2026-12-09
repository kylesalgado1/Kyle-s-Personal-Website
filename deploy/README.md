# Deploying to Cloudflare (Workers Static Assets)

The repo root is the project root. `npm run build` writes `dist/`; Cloudflare serves `dist/`; the domain root (`/`)
redirects to the portfolio at `/kylemodel/web/` (same as the dev server). Local development is unchanged
(`npm run serve --prefix kylemodel` -> http://localhost:5180/kylemodel/web/).

## Cloudflare settings (Workers Builds, git-connected)

| Setting | Value |
|---|---|
| Root directory | `/` (the repo root, where `wrangler.jsonc` and `package.json` are) |
| Build command | `npm ci --prefix kylemodel --omit=dev --ignore-scripts && npm ci && npm run build` |
| Deploy command | `npx wrangler deploy` |

The build needs no Blender and no network beyond `npm ci`. It copies the already-generated files.
(`--omit=dev` is the Cloudflare-only form: it skips gltf-transform/sharp, which only the Blender pipeline needs. On your own
machine use plain `npm ci --prefix kylemodel`, or nothing at all if `kylemodel/node_modules` is already there; `--omit=dev`
there would delete the dev tools `npm run optimize` uses.)

## IMPORTANT: the GLBs are not in git

`.gitignore` has `*.glb`, so a fresh checkout has none of the four runtime models, and the build **fails on purpose**,
naming each missing file. Pick one:

1. **Deploy from this machine** (no repo change; the models are already here):
   ```bash
   npm install && npx wrangler login && npm run deploy      # `deploy` builds first, so dist/ is never stale
   ```
2. **Commit the models** so the git-connected build works (66 MB added to the repo history, permanently; each file is
   under GitHub's 100 MB limit). `git add -f` is needed because they are ignored:
   ```bash
   git add -f kylemodel/kylemodel.glb kylemodel/web/placeholder.glb \
     sunset-environment/sunset-environment.glb sunset-environment/sunset-environment.phone.glb
   ```
   Regenerate-then-recommit them whenever the Blender pipeline produces new ones.

## What `npm run build` does (`deploy/build-dist.mjs`)

* Cleans and rebuilds `dist/`; only listed files are copied, at their repo-relative paths, byte for byte. So the page's
  `../node_modules/three/...`, `../kylemodel.glb`, `../textures/...`, `../../sunset-environment/...` references resolve
  exactly as under `web/serve.mjs`.
* Ships: `kylemodel/web/` (HTML, JS, `hair_band.png`, `strands/`, `placeholder.glb`, and only the `content/` files
  `content.js` names), `kylemodel/kylemodel.glb`, `kylemodel/textures/env_sky_light_equirect.png`, the two environment
  GLBs, and the three.js modules the viewer's import graph reaches (crawled from the code, not hard-coded).
* A failed build deletes `dist/` (nothing stale to upload); `npm run deploy` and `deploy:dry` build first.
* Never ships: `serve.mjs` and its `/__capture` endpoint, Blender files, Python/node build tools, tests, READMEs,
  `previews/`, `build/`, `calibration/`, `reference/` (private photos), `_ws/`, `turntable/`, other `node_modules`, `.git`.
* Fails (non-zero exit) on: a missing required input, a three.js that differs from `kylemodel/package-lock.json`, a
  runtime reference in the shipped code that `dist/` cannot satisfy, any asset over 25 MiB, any dev-only file in `dist/`.
* Prints a size table and a tree hash; the same inputs always give the same hash.

### The one file over 25 MiB

`sunset-environment.glb` is 35.66 MiB; Cloudflare's per-asset limit is 25 MiB. It is cut into two byte-exact parts
(`sunset-environment.glb.part-000/001`) and `deploy/worker.js` streams them back together at the **original URL** with the
original `Content-Length` (so the loading bar and `GLTFLoader` need no change). Every file that exists in `dist/` is a plain static asset
(the Worker is not invoked); the Worker only sees requests that match no file, answers that one URL, and passes every
other (404s, wrong methods) straight to the assets binding. If that GLB is ever re-optimised below 25 MiB the build serves it directly and
the Worker becomes a pass-through. The phone GLB is 24.25 MiB, under the limit by <1 MiB: if it grows, the build splits it
automatically too.

## Test it locally (production-like)

```bash
npm install && npm run build && npm run preview   # wrangler dev on http://127.0.0.1:8787/  (/ redirects to the portfolio)
npm run deploy:dry                                # validates dist/ against Cloudflare's limits without uploading
```

## After the first real deploy

Check the reassembled model survived the edge byte for byte (expected sha256 of the desktop environment):

```bash
curl -s https://<your-domain>/sunset-environment/sunset-environment.glb | shasum -a 256
# c368705c0a259db3946f01c9696cd80817281fb07ca26a43feb41ba7782792fe  (changes if that GLB is regenerated)
```

## Notes

* `_headers`: `nosniff` + a referrer policy only. Caching is Cloudflare's default: every file revalidates by ETag, so a
  deploy is picked up at once and new JS never runs against an old model (the JS reads calibration from the GLB).
* `not_found_handling` is `none`: a missing file is a real 404 (the viewer relies on that to fall back to the placeholder).
* `/kylemodel/web/index.html` and `/kylemodel/web/resume.html` redirect (307) to `/kylemodel/web/` and `/kylemodel/web/resume`
  (Cloudflare's clean-URL handling); both pages work.
* The viewer's `?capture` mode (a dev tool that POSTs screenshots to the dev server) is client code that stays in
  `main.js`; in production there is no endpoint, so a `?capture` URL simply reports a failed save.
* Custom domain: add it in the Cloudflare dashboard (Workers & Pages -> the worker -> Settings -> Domains & Routes).
